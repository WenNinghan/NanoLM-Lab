"""Minimal modern Decoder-only Transformer (Pre-RMSNorm, RoPE, SwiGLU, KV Cache).

All tensor shape contracts are annotated explicitly at each step.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from nanolm.config import ModelConfig


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (no mean subtraction, no bias)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [..., dim] -> normalize in fp32 for stability -> cast back & scale
        x_fp32 = x.float()
        inv_rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_fp32 * inv_rms).to(x.dtype) * self.weight.to(x.dtype)


def precompute_rope_freqs(
    head_dim: int,
    max_seq_len: int,
    theta: float = 10000.0,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute cosine and sine tables of shape [max_seq_len, head_dim // 2] in fp32."""
    half = head_dim // 2
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
    )
    pos = torch.arange(max_seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # [max_seq_len, half]
    assert freqs.shape == (max_seq_len, half)
    return torch.cos(freqs), torch.sin(freqs)


def _rotate_tensor(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, d_h], cos/sin: [1, 1, T, d_h // 2]
    half = x.shape[-1] // 2
    x_f = x.float()
    cos_f = cos.float()
    sin_f = sin.float()
    x1 = x_f[..., :half]
    x2 = x_f[..., half:]
    rotated = torch.cat((x1 * cos_f - x2 * sin_f, x1 * sin_f + x2 * cos_f), dim=-1)
    return rotated.to(x.dtype)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary position embeddings to Q and K (leaving V untouched)."""
    if cos.ndim == 2:
        cos = cos.unsqueeze(0).unsqueeze(0)  # [1, 1, T, d_h // 2]
        sin = sin.unsqueeze(0).unsqueeze(0)
    elif cos.ndim == 3:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    return _rotate_tensor(q, cos, sin), _rotate_tensor(k, cos, sin)


class KVCache:
    """Pre-allocated KV cache supporting both eager slicing and static CUDA Graph updates."""

    def __init__(
        self,
        max_batch: int,
        n_layer: int,
        n_head: int,
        max_seq_len: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        self.max_batch = max_batch
        self.max_seq_len = max_seq_len
        shape = (max_batch, n_head, max_seq_len, head_dim)
        self.k_caches = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(n_layer)]
        self.v_caches = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(n_layer)]

    def reset(self) -> None:
        for k_buf, v_buf in zip(self.k_caches, self.v_caches):
            k_buf.zero_()
            v_buf.zero_()

    def update(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        start_pos: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Eager dynamic-slice update: k, v have shape [B, H, T_q, d_h]."""
        bsz, _h, t_q, _dh = k.shape
        if start_pos < 0:
            raise ValueError(f"start_pos must be non-negative, got {start_pos}")
        if bsz > self.max_batch:
            raise ValueError(f"Batch size exceeds KV cache capacity: {bsz} > {self.max_batch}")
        end_pos = start_pos + t_q
        if end_pos > self.max_seq_len:
            raise ValueError(f"KV cache overflow: end_pos={end_pos} > max_seq_len={self.max_seq_len}")
        self.k_caches[layer_idx][:bsz, :, start_pos:end_pos, :] = k
        self.v_caches[layer_idx][:bsz, :, start_pos:end_pos, :] = v
        return (
            self.k_caches[layer_idx][:bsz, :, :end_pos, :],
            self.v_caches[layer_idx][:bsz, :, :end_pos, :],
        )

    def update_graph_static(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        cache_pos_tensor: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Static-shape single-token update safe for CUDA Graph capture & replay."""
        bsz = k.shape[0]
        if bsz > self.max_batch:
            raise ValueError(f"Batch size exceeds KV cache capacity: {bsz} > {self.max_batch}")
        self.k_caches[layer_idx][:bsz].index_copy_(2, cache_pos_tensor, k)
        self.v_caches[layer_idx][:bsz].index_copy_(2, cache_pos_tensor, v)
        return self.k_caches[layer_idx][:bsz], self.v_caches[layer_idx][:bsz]


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with RoPE and optional KV Cache."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.n_head = cfg.n_head
        self.head_dim = cfg.head_dim
        self.use_fused_projections = cfg.use_fused_projections
        if self.use_fused_projections:
            self.w_qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        else:
            self.w_q = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            self.w_k = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            self.w_v = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.w_o = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.register_buffer(
            "pos_arange",
            torch.arange(cfg.max_seq_len, dtype=torch.int64),
            persistent=False,
        )

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: KVCache | None = None,
        layer_idx: int = 0,
        start_pos: int = 0,
        cache_pos_tensor: torch.Tensor | None = None,
        return_entropy: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, float]:
        bsz, seq_len, d_model = x.shape

        # [B, T, D] -> [B, T, H, d_h] -> [B, H, T, d_h]
        if self.use_fused_projections:
            qkv = self.w_qkv(x).view(bsz, seq_len, 3, self.n_head, self.head_dim)
            q, k, v = qkv.unbind(dim=2)
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
        else:
            q = self.w_q(x).view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)
            k = self.w_k(x).view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)
            v = self.w_v(x).view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)

        q, k = apply_rope(q, k, cos, sin)

        if return_entropy:
            if kv_cache is not None or cache_pos_tensor is not None or start_pos != 0:
                raise ValueError(
                    "return_entropy=True is only supported for full-sequence forward without KV cache."
                )
            # Explicit attention map in fp32 to compute Shannon entropy probe
            scale = 1.0 / math.sqrt(self.head_dim)
            scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
            mask = torch.triu(
                torch.ones((seq_len, seq_len), dtype=torch.bool, device=x.device), diagonal=1
            )
            scores = scores.masked_fill(mask, float("-inf"))
            probs = F.softmax(scores, dim=-1)
            entropy = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1).mean().item()
            y = torch.matmul(probs.to(v.dtype), v)
            y = y.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
            return self.w_o(y), entropy

        if kv_cache is None:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        elif cache_pos_tensor is not None:
            if seq_len != 1:
                raise ValueError(
                    f"Static CUDA Graph decode requires seq_len=1, got seq_len={seq_len}"
                )
            # Static CUDA Graph single-token decode path: fixed shapes across all steps
            k_full, v_full = kv_cache.update_graph_static(layer_idx, k, v, cache_pos_tensor)
            valid_mask = (self.pos_arange <= cache_pos_tensor).view(1, 1, 1, -1)
            y = F.scaled_dot_product_attention(q, k_full, v_full, attn_mask=valid_mask)
        else:
            # Eager KV cache path
            k_ctx, v_ctx = kv_cache.update(layer_idx, k, v, start_pos)
            if seq_len == 1:
                # Single query attends to all valid past+current keys [0..start_pos]
                y = F.scaled_dot_product_attention(q, k_ctx, v_ctx, is_causal=False)
            elif start_pos == 0:
                y = F.scaled_dot_product_attention(q, k_ctx, v_ctx, is_causal=True)
            else:
                total_len = start_pos + seq_len
                q_pos = torch.arange(start_pos, total_len, device=x.device)[:, None]
                k_pos = torch.arange(total_len, device=x.device)[None, :]
                y = F.scaled_dot_product_attention(q, k_ctx, v_ctx, attn_mask=(q_pos >= k_pos))

        # [B, H, T, d_h] -> [B, T, H, d_h] -> contiguous [B, T, D]
        y = y.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        return self.w_o(y)


class SwiGLU(nn.Module):
    """Bias-free SwiGLU feed-forward block: w_down(silu(w_gate(x)) * w_up(x))."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.use_fused_projections = cfg.use_fused_projections
        if self.use_fused_projections:
            self.w_gate_up = nn.Linear(cfg.d_model, 2 * cfg.d_ff, bias=False)
        else:
            self.w_gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
            self.w_up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_fused_projections:
            gate, up = self.w_gate_up(x).chunk(2, dim=-1)
            return self.w_down(F.silu(gate) * up)
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class TransformerBlock(nn.Module):
    """Pre-Norm Transformer decoder block with residual connections."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.norm_attn = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.attn = CausalSelfAttention(cfg)
        self.norm_mlp = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.mlp = SwiGLU(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: KVCache | None = None,
        layer_idx: int = 0,
        start_pos: int = 0,
        cache_pos_tensor: torch.Tensor | None = None,
        return_entropy: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, float]:
        if return_entropy:
            attn_out, ent = self.attn(
                self.norm_attn(x), cos, sin, return_entropy=True
            )
            x = x + attn_out
            x = x + self.mlp(self.norm_mlp(x))
            return x, ent
        x = x + self.attn(
            self.norm_attn(x),
            cos,
            sin,
            kv_cache=kv_cache,
            layer_idx=layer_idx,
            start_pos=start_pos,
            cache_pos_tensor=cache_pos_tensor,
        )
        x = x + self.mlp(self.norm_mlp(x))
        return x


class NanoLM(nn.Module):
    """Decoder-only Transformer language model."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layer)])
        self.norm_f = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        cos, sin = precompute_rope_freqs(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self._init_weights()
        if cfg.tie_weights:
            self.lm_head.weight = self.tok_emb.weight

    def _apply(self, fn, recurse: bool = True):
        """Preserve exact fp32 RoPE cos/sin buffers across dtype casts (e.g., .to(bf16))."""
        orig_cos = self.rope_cos
        orig_sin = self.rope_sin
        super()._apply(fn, recurse=recurse)
        target_device = self.rope_cos.device
        if self.rope_cos.dtype != torch.float32:
            if orig_cos.is_meta and not self.rope_cos.is_meta:
                cos_new, sin_new = precompute_rope_freqs(
                    self.cfg.head_dim, self.cfg.max_seq_len, self.cfg.rope_theta, device=target_device
                )
                self.rope_cos = cos_new
                self.rope_sin = sin_new
            else:
                self.rope_cos = orig_cos.to(device=target_device, dtype=torch.float32)
                self.rope_sin = orig_sin.to(device=target_device, dtype=torch.float32)
        elif self.rope_sin.dtype != torch.float32:
            self.rope_sin = orig_sin.to(device=target_device, dtype=torch.float32)
        return self

    def _init_weights(self) -> None:
        res_std = 0.02 / math.sqrt(2.0 * self.cfg.n_layer)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        if not self.cfg.tie_weights:
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)
        for block in self.blocks:
            if self.cfg.use_fused_projections:
                nn.init.normal_(block.attn.w_qkv.weight, mean=0.0, std=0.02)
                nn.init.normal_(block.mlp.w_gate_up.weight, mean=0.0, std=0.02)
            else:
                nn.init.normal_(block.attn.w_q.weight, mean=0.0, std=0.02)
                nn.init.normal_(block.attn.w_k.weight, mean=0.0, std=0.02)
                nn.init.normal_(block.attn.w_v.weight, mean=0.0, std=0.02)
                nn.init.normal_(block.mlp.w_gate.weight, mean=0.0, std=0.02)
                nn.init.normal_(block.mlp.w_up.weight, mean=0.0, std=0.02)
            nn.init.normal_(block.attn.w_o.weight, mean=0.0, std=res_std)
            nn.init.normal_(block.mlp.w_down.weight, mean=0.0, std=res_std)

    @torch.no_grad()
    def to_fused_copy(self) -> "NanoLM":
        """Create an inference-equivalent copy with fused QKV and Gate+Up projections."""
        if self.cfg.use_fused_projections:
            return self
        fused_cfg = ModelConfig(
            vocab_size=self.cfg.vocab_size,
            d_model=self.cfg.d_model,
            n_layer=self.cfg.n_layer,
            n_head=self.cfg.n_head,
            d_ff=self.cfg.d_ff,
            max_seq_len=self.cfg.max_seq_len,
            norm_eps=self.cfg.norm_eps,
            rope_theta=self.cfg.rope_theta,
            tie_weights=self.cfg.tie_weights,
            use_fused_projections=True,
        )
        device = self.tok_emb.weight.device
        dtype = self.tok_emb.weight.dtype
        fused = NanoLM(fused_cfg).to(device=device, dtype=dtype)
        fused.tok_emb.weight.copy_(self.tok_emb.weight)
        fused.norm_f.weight.copy_(self.norm_f.weight)
        if not self.cfg.tie_weights:
            fused.lm_head.weight.copy_(self.lm_head.weight)
        for src_blk, dst_blk in zip(self.blocks, fused.blocks):
            dst_blk.norm_attn.weight.copy_(src_blk.norm_attn.weight)
            dst_blk.norm_mlp.weight.copy_(src_blk.norm_mlp.weight)
            dst_blk.attn.w_qkv.weight.copy_(
                torch.cat(
                    [src_blk.attn.w_q.weight, src_blk.attn.w_k.weight, src_blk.attn.w_v.weight],
                    dim=0,
                )
            )
            dst_blk.attn.w_o.weight.copy_(src_blk.attn.w_o.weight)
            dst_blk.mlp.w_gate_up.weight.copy_(
                torch.cat([src_blk.mlp.w_gate.weight, src_blk.mlp.w_up.weight], dim=0)
            )
            dst_blk.mlp.w_down.weight.copy_(src_blk.mlp.w_down.weight)
        return fused

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        kv_cache: KVCache | None = None,
        start_pos: int = 0,
        cache_pos_tensor: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        bsz, seq_len = idx.shape
        if start_pos < 0:
            raise ValueError(f"start_pos must be non-negative, got {start_pos}")
        if start_pos + seq_len > self.cfg.max_seq_len:
            raise ValueError(
                f"Sequence exceeds max_seq_len: {start_pos + seq_len} > {self.cfg.max_seq_len}"
            )

        if cache_pos_tensor is not None:
            cos = self.rope_cos[cache_pos_tensor]  # [1, d_h // 2]
            sin = self.rope_sin[cache_pos_tensor]
        else:
            cos = self.rope_cos[start_pos : start_pos + seq_len]
            sin = self.rope_sin[start_pos : start_pos + seq_len]

        x = self.tok_emb(idx)  # [B, T, D]
        for layer_idx, block in enumerate(self.blocks):
            x = block(
                x,
                cos,
                sin,
                kv_cache=kv_cache,
                layer_idx=layer_idx,
                start_pos=start_pos,
                cache_pos_tensor=cache_pos_tensor,
            )
        x = self.norm_f(x)
        logits = self.lm_head(x)  # [B, T, V]

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

    @torch.no_grad()
    def forward_with_entropy(self, idx: torch.Tensor) -> float:
        """Diagnostic forward returning mean causal attention Shannon entropy (nats)."""
        _bsz, seq_len = idx.shape
        if seq_len > self.cfg.max_seq_len:
            raise ValueError(f"Sequence exceeds max_seq_len: {seq_len} > {self.cfg.max_seq_len}")
        cos = self.rope_cos[:seq_len]
        sin = self.rope_sin[:seq_len]
        x = self.tok_emb(idx)
        entropies: list[float] = []
        for block in self.blocks:
            x, ent = block(x, cos, sin, return_entropy=True)
            entropies.append(ent)
        return sum(entropies) / max(len(entropies), 1)

    def count_parameters(self, non_embedding: bool = False) -> int:
        """Exact count of unique trainable parameters (deduplicating tied weights)."""
        seen: set[int] = set()
        total = 0
        for p in self.parameters():
            if not p.requires_grad:
                continue
            ptr = p.data_ptr()
            if ptr not in seen:
                seen.add(ptr)
                total += p.numel()
        if non_embedding and self.tok_emb.weight.data_ptr() in seen:
            total -= self.tok_emb.weight.numel()
        return total
