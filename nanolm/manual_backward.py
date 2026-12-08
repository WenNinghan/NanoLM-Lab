"""Manual forward + backward implementations without PyTorch autograd.

Operates on raw tensors with `requires_grad=False`, verified in float64 against
`torch.autograd` to `< 1e-6` error in `tests/test_day1.py`.
"""

from __future__ import annotations

import math

import torch


def cross_entropy_fwd_bwd(
    logits: torch.Tensor,
    targets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean cross-entropy loss and gradient dL/d(logits) = (probs - one_hot) / N."""
    if logits.ndim != 2:
        raise ValueError(f"logits must be 2D [N, V], got shape {tuple(logits.shape)}")
    if targets.ndim != 1 or targets.shape[0] != logits.shape[0]:
        raise ValueError(
            f"targets must be 1D [N] matching logits batch {logits.shape[0]}, got shape {tuple(targets.shape)}"
        )
    n = logits.shape[0]
    if n <= 0:
        raise ValueError("logits batch dimension N must be positive.")
    row_idx = torch.arange(n, device=logits.device)

    z_max = logits.max(dim=-1, keepdim=True).values
    shifted = logits - z_max
    exp_z = torch.exp(shifted)
    sum_exp = exp_z.sum(dim=-1, keepdim=True)
    probs = exp_z / sum_exp
    log_probs = shifted - torch.log(sum_exp)

    loss = -log_probs[row_idx, targets].mean()

    d_logits = probs.clone()
    d_logits[row_idx, targets] -= 1.0
    d_logits = d_logits / float(n)
    return loss, d_logits


def rmsnorm_fwd_bwd(
    x: torch.Tensor,
    weight: torch.Tensor,
    d_out: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """RMSNorm forward and coordinate-coupled backward pass."""
    inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    x_norm = x * inv_rms
    out = x_norm * weight

    reduce_dims = tuple(range(x.ndim - 1))
    d_weight = (d_out * x_norm).sum(dim=reduce_dims) if reduce_dims else (d_out * x_norm).clone()

    d_x_norm = d_out * weight
    # Second term couples coordinates through rms(x) in the denominator
    dot_mean = (d_x_norm * x_norm).mean(dim=-1, keepdim=True)
    d_x = inv_rms * (d_x_norm - x_norm * dot_mean)
    return out, d_x, d_weight


def linear_fwd_bwd(
    x: torch.Tensor,
    weight: torch.Tensor,
    d_out: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bias-free linear layer forward (`x @ weight.T`) and backward pass."""
    out = x @ weight.T
    d_x = d_out @ weight
    x_2d = x.reshape(-1, x.shape[-1])
    d_out_2d = d_out.reshape(-1, d_out.shape[-1])
    d_weight = d_out_2d.T @ x_2d
    return out, d_x, d_weight


def attention_head_fwd_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    d_out: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-head causal scaled dot-product attention forward and backward pass."""
    _bsz, seq_len, head_dim = q.shape
    scale = 1.0 / math.sqrt(head_dim)

    scores = (q @ k.transpose(-2, -1)) * scale
    mask = torch.triu(torch.ones((seq_len, seq_len), dtype=torch.bool, device=q.device), diagonal=1)
    scores_masked = scores.masked_fill(mask, float("-inf"))

    # Stable manual softmax along last dimension
    s_max = scores_masked.max(dim=-1, keepdim=True).values
    exp_s = torch.exp(scores_masked - s_max)
    probs = exp_s / exp_s.sum(dim=-1, keepdim=True)

    out = probs @ v

    # Backward: out = probs @ v
    d_probs = d_out @ v.transpose(-2, -1)
    d_v = probs.transpose(-2, -1) @ d_out

    # Backward through softmax Jacobian: probs * (d_probs - sum(d_probs * probs))
    dot = (d_probs * probs).sum(dim=-1, keepdim=True)
    d_scores = (probs * (d_probs - dot)).masked_fill(mask, 0.0)

    d_q = (d_scores @ k) * scale
    d_k = (d_scores.transpose(-2, -1) @ q) * scale
    return out, d_q, d_k, d_v
