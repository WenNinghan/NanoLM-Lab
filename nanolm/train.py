"""Shared training, LR scheduling, AdamW grouping, EMA, and diagnostic probe utilities."""

from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Iterator, Literal

import torch
import torch.nn as nn

from data.dataset import MemmapShardDataset
from nanolm.model import NanoLM

ScheduleType = Literal["cosine", "wsd", "constant"]


def build_adamw_optimizer(
    model: NanoLM,
    lr: float = 6e-4,
    weight_decay: float = 0.1,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    fused: bool = True,
) -> torch.optim.AdamW:
    """Create AdamW with decoupled weight decay on unique 2D weights only (1D norm/bias -> 0)."""
    seen: set[int] = set()
    decay_params: list[torch.nn.Parameter] = []
    nodecay_params: list[torch.nn.Parameter] = []

    for p in model.parameters():
        if not p.requires_grad:
            continue
        ptr = p.data_ptr()
        if ptr in seen:
            continue
        seen.add(ptr)
        if p.ndim >= 2:
            decay_params.append(p)
        else:
            nodecay_params.append(p)

    groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]
    use_fused = fused and next(model.parameters()).is_cuda
    return torch.optim.AdamW(groups, lr=lr, betas=betas, eps=eps, fused=use_fused)


def get_lr(
    step: int,
    total_steps: int,
    warmup_steps: int,
    peak_lr: float,
    min_lr: float,
    schedule_type: ScheduleType = "cosine",
    decay_start_step: int | None = None,
) -> float:
    """Compute learning rate at optimizer step `step` (0-indexed)."""
    if warmup_steps > 0 and step < warmup_steps:
        return peak_lr * float(step + 1) / float(warmup_steps)

    if schedule_type == "constant":
        return peak_lr

    if schedule_type == "cosine":
        if total_steps <= warmup_steps:
            return peak_lr
        progress = min(1.0, max(0.0, (step - warmup_steps) / float(total_steps - warmup_steps)))
        coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr + coeff * (peak_lr - min_lr)

    if schedule_type == "wsd":
        start = int(0.8 * total_steps) if decay_start_step is None else decay_start_step
        if step < start:
            return peak_lr
        if total_steps <= start:
            return min_lr
        progress = min(1.0, max(0.0, (step - start) / float(total_steps - start)))
        coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr + coeff * (peak_lr - min_lr)

    raise ValueError(f"Unknown schedule_type: {schedule_type}")


def get_trunk_params(model: NanoLM) -> list[torch.nn.Parameter]:
    """Return unique 2D weight matrices excluding embedding / tied lm_head."""
    emb_ptr = model.tok_emb.weight.data_ptr()
    seen: set[int] = {emb_ptr}
    trunk: list[torch.nn.Parameter] = []
    for p in model.parameters():
        if not p.requires_grad or p.ndim < 2:
            continue
        ptr = p.data_ptr()
        if ptr not in seen:
            seen.add(ptr)
            trunk.append(p)
    return trunk


def snapshot_trunk(model: NanoLM) -> list[torch.Tensor]:
    """Snapshot fp32 copies of 2D trunk parameters on CPU/GPU for relative update tracking."""
    return [p.detach().float().clone() for p in get_trunk_params(model)]


@torch.no_grad()
def compute_probes(
    model: NanoLM,
    optimizer: torch.optim.Optimizer,
    prev_trunk_snapshot: list[torch.Tensor] | None,
    probe_idx: torch.Tensor,
) -> dict[str, float]:
    """Compute internal training-dynamics probes without mutating training mode."""
    trunk_params = get_trunk_params(model)
    w_sq_sum = 0.0
    diff_sq_sum = 0.0
    v_sq_sum = 0.0
    v_sum = 0.0
    v_elems = 0

    for i, p in enumerate(trunk_params):
        pf = p.detach().float()
        w_sq_sum += float(pf.pow(2).sum().item())
        if prev_trunk_snapshot is not None:
            diff_sq_sum += float((pf - prev_trunk_snapshot[i]).pow(2).sum().item())
        state = optimizer.state.get(p)
        if state and "exp_avg_sq" in state:
            v = state["exp_avg_sq"].detach().float()
            v_sq_sum += float(v.pow(2).sum().item())
            v_sum += float(v.sum().item())
            v_elems += v.numel()

    trunk_norm = math.sqrt(max(w_sq_sum, 0.0))
    rel_update = (
        math.sqrt(max(diff_sq_sum, 0.0)) / max(trunk_norm, 1e-12)
        if prev_trunk_snapshot is not None
        else 0.0
    )
    adam_v_rms = math.sqrt(v_sq_sum / v_elems) if v_elems > 0 else 0.0
    adam_v_sqrt_mean = math.sqrt(v_sum / v_elems) if v_elems > 0 else 0.0

    was_training = model.training
    model.eval()
    attn_entropy = model.forward_with_entropy(probe_idx)
    if was_training:
        model.train()

    return {
        "trunk_weight_norm": round(trunk_norm, 6),
        "rel_update_norm": round(rel_update, 8),
        "adam_v_rms": adam_v_rms,
        "adam_v_sqrt_mean": adam_v_sqrt_mean,
        "attn_entropy": round(attn_entropy, 6),
    }


class ExponentialMovingAverage:
    """Shadow EMA weights over unique model parameters."""

    def __init__(self, model: nn.Module, decay: float = 0.99) -> None:
        self.decay = decay
        self.active = False
        self.shadows: dict[int, torch.Tensor] = {}
        self.reset_from(model)

    @torch.no_grad()
    def reset_from(self, model: nn.Module) -> None:
        seen: set[int] = set()
        self.shadows.clear()
        for p in model.parameters():
            ptr = p.data_ptr()
            if ptr not in seen:
                seen.add(ptr)
                self.shadows[ptr] = p.detach().float().clone()

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        seen: set[int] = set()
        for p in model.parameters():
            ptr = p.data_ptr()
            if ptr not in seen:
                seen.add(ptr)
                self.shadows[ptr].mul_(d).add_(p.detach().float(), alpha=1.0 - d)

    @contextmanager
    def apply_shadow(self, model: nn.Module) -> Iterator[None]:
        backups: dict[int, torch.Tensor] = {}
        seen: set[int] = set()
        with torch.no_grad():
            for p in model.parameters():
                ptr = p.data_ptr()
                if ptr not in seen:
                    seen.add(ptr)
                    backups[ptr] = p.detach().clone()
                    p.copy_(self.shadows[ptr].to(dtype=p.dtype))
        try:
            yield
        finally:
            seen.clear()
            with torch.no_grad():
                for p in model.parameters():
                    ptr = p.data_ptr()
                    if ptr not in seen:
                        seen.add(ptr)
                        p.copy_(backups[ptr])


@torch.no_grad()
def evaluate_shard(
    model: NanoLM,
    dataset: MemmapShardDataset,
    batch_size: int,
    device: torch.device,
    max_blocks: int | None = None,
    bytes_per_token: float | None = None,
    use_bf16: bool = True,
) -> dict[str, float]:
    """Compute exact token-averaged cross-entropy loss (nats), perplexity, and optional BPB."""
    was_training = model.training
    model.eval()

    n_eval = len(dataset) if max_blocks is None else min(len(dataset), max_blocks)
    total_nll = 0.0
    total_tokens = 0

    for start in range(0, n_eval, batch_size):
        end = min(start + batch_size, n_eval)
        xs = []
        ys = []
        for idx in range(start, end):
            x, y = dataset.get_block(idx)
            xs.append(x)
            ys.append(y)
        xb = torch.stack(xs, dim=0).to(device, non_blocking=True)
        yb = torch.stack(ys, dim=0).to(device, non_blocking=True)

        if use_bf16 and device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _logits, loss = model(xb, yb)
        else:
            _logits, loss = model(xb, yb)

        assert loss is not None
        toks = yb.numel()
        total_nll += float(loss.item()) * toks
        total_tokens += toks

    if was_training:
        model.train()

    avg_loss = total_nll / max(total_tokens, 1)
    res: dict[str, float] = {
        "loss": avg_loss,
        "ppl": math.exp(min(avg_loss, 20.0)),
        "tokens": float(total_tokens),
    }
    if bytes_per_token is not None and bytes_per_token > 0:
        res["bpb"] = avg_loss / (math.log(2.0) * bytes_per_token)
    return res
