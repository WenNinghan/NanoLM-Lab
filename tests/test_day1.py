"""Day 1 automated verification suite for NanoLM-Lab.

Tests (100% self-contained without requiring prebuilt disk shards):
1. `test_multiset_schedule_exact_token_invariance`
2. `test_rmsnorm_forward`
3. `test_rope_relative_invariance`
4. `test_causal_attention_zero_future_leak`
5. `test_nanolm_step0_loss_and_param_count`
6. `test_manual_backward_vs_autograd`
7. `test_manual_backward_edge_cases`
"""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from data.dataset import ExactMultisetSchedule, MemmapShardDataset
from nanolm.config import ModelConfig
from nanolm.manual_backward import (
    attention_head_fwd_bwd,
    cross_entropy_fwd_bwd,
    linear_fwd_bwd,
    rmsnorm_fwd_bwd,
)
from nanolm.model import (
    CausalSelfAttention,
    NanoLM,
    RMSNorm,
    apply_rope,
    precompute_rope_freqs,
)


def _write_synthetic_shard(path: Path, n_tokens: int, low: int, high: int, seed: int) -> Path:
    rng = np.random.default_rng(seed)
    arr = rng.integers(low, high, size=n_tokens, dtype=np.uint16)
    arr.tofile(path)
    return path


def test_multiset_schedule_exact_token_invariance(tmp_path: Path) -> None:
    """Verify uniform, target_last, target_first, and target_blend see the exact same token multiset."""
    seq_len = 64
    gen_bin = _write_synthetic_shard(tmp_path / "general_train.bin", seq_len * 200 + 1, 10, 4000, seed=101)
    tgt_bin = _write_synthetic_shard(tmp_path / "target_train.bin", seq_len * 60 + 1, 4000, 8000, seed=202)

    with MemmapShardDataset(gen_bin, seq_len=seq_len) as gen_ds, MemmapShardDataset(
        tgt_bin, seq_len=seq_len
    ) as tgt_ds:
        n_gen = min(len(gen_ds), 160)
        n_tgt = min(len(tgt_ds), 40)

        schedules = {
            mode: ExactMultisetSchedule(
                n_general_avail=len(gen_ds),
                n_target_avail=len(tgt_ds),
                n_general_blocks=n_gen,
                n_target_blocks=n_tgt,
                mode=mode,  # type: ignore[arg-type]
                data_seed=42,
                order_seed=137,
            )
            for mode in ("uniform", "target_last", "target_first", "target_blend")
        }

        # 1. Exact block-ID multiset invariance across all 4 orderings
        ref_blocks = Counter(schedules["uniform"].all_ordered_blocks())
        for mode, sched in schedules.items():
            assert Counter(sched.all_ordered_blocks()) == ref_blocks, (
                f"Block multiset mismatch in mode={mode}"
            )

        # 2. Exact target-token multiset invariance across batches
        token_counters: dict[str, Counter[int]] = {}
        for mode, sched in schedules.items():
            cnt: Counter[int] = Counter()
            for _x, y, _dom in sched.iter_batches(gen_ds, tgt_ds, batch_size=8, drop_last=False):
                cnt.update(y.reshape(-1).tolist())
            token_counters[mode] = cnt
        assert token_counters["uniform"] == token_counters["target_last"]
        assert token_counters["uniform"] == token_counters["target_first"]
        assert token_counters["uniform"] == token_counters["target_blend"]

        # 3. Structural ordering checks
        last_blocks = schedules["target_last"].all_ordered_blocks()
        t_sw_last = schedules["target_last"].t_switch_block
        assert t_sw_last == n_gen
        assert all(d == "general" for d, _ in last_blocks[:t_sw_last])
        assert all(d == "target" for d, _ in last_blocks[t_sw_last:])

        first_blocks = schedules["target_first"].all_ordered_blocks()
        t_sw_first = schedules["target_first"].t_switch_block
        assert t_sw_first == n_tgt
        assert all(d == "target" for d, _ in first_blocks[:t_sw_first])
        assert all(d == "general" for d, _ in first_blocks[t_sw_first:])

        blend_blocks = schedules["target_blend"].all_ordered_blocks()
        t_sw_blend = schedules["target_blend"].t_switch_block
        assert t_sw_blend == n_gen
        stage2_targets = sum(1 for d, _ in blend_blocks[t_sw_blend:] if d == "target")
        assert stage2_targets == n_tgt // 2

        uni_blocks = schedules["uniform"].all_ordered_blocks()
        mid = len(uni_blocks) // 2
        assert any(d == "target" for d, _ in uni_blocks[:mid])
        assert any(d == "target" for d, _ in uni_blocks[mid:])


def test_rmsnorm_forward() -> None:
    torch.manual_seed(0)
    dim = 32
    norm = RMSNorm(dim=dim, eps=1e-6)
    with torch.no_grad():
        norm.weight.copy_(torch.randn(dim))

    x = torch.randn(2, 5, dim, dtype=torch.float32) * 3.0 + 1.5
    out = norm(x)
    assert out.shape == x.shape
    assert out.dtype == x.dtype

    rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    expected = (x / rms) * norm.weight
    torch.testing.assert_close(out, expected, atol=1e-5, rtol=1e-5)


def test_rope_relative_invariance() -> None:
    torch.manual_seed(1)
    head_dim = 16
    max_seq_len = 64
    cos, sin = precompute_rope_freqs(head_dim=head_dim, max_seq_len=max_seq_len, theta=10000.0)
    assert cos.shape in ((max_seq_len, head_dim // 2), (max_seq_len, head_dim))
    assert cos.shape == sin.shape

    q_vec = torch.randn(head_dim)
    k_vec = torch.randn(head_dim)
    q = torch.zeros(1, 1, max_seq_len, head_dim)
    k = torch.zeros(1, 1, max_seq_len, head_dim)
    for pos in range(max_seq_len):
        q[0, 0, pos] = q_vec
        k[0, 0, pos] = k_vec

    q_rot, k_rot = apply_rope(q, k, cos, sin)
    assert q_rot.shape == q.shape and k_rot.shape == k.shape

    # Inner product between rotated q[m] and k[n] must depend only on (m - n)
    dot_10_4 = torch.dot(q_rot[0, 0, 10], k_rot[0, 0, 4])
    dot_25_19 = torch.dot(q_rot[0, 0, 25], k_rot[0, 0, 19])
    dot_10_5 = torch.dot(q_rot[0, 0, 10], k_rot[0, 0, 5])

    torch.testing.assert_close(dot_10_4, dot_25_19, atol=1e-5, rtol=1e-5)
    assert torch.abs(dot_10_4 - dot_10_5) > 1e-2, "RoPE failed to distinguish different relative offsets"


def test_causal_attention_zero_future_leak() -> None:
    torch.manual_seed(2)
    cfg = ModelConfig(vocab_size=128, d_model=64, n_layer=2, n_head=4, d_ff=128, max_seq_len=32)
    attn = CausalSelfAttention(cfg).eval()
    cos, sin = precompute_rope_freqs(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)

    t_probe = 12
    x1 = torch.randn(2, 24, cfg.d_model)
    x2 = x1.clone()
    x2[:, t_probe:, :] = torch.randn(2, 24 - t_probe, cfg.d_model) * 10.0

    with torch.no_grad():
        y1 = attn(x1, cos[:24], sin[:24])
        y2 = attn(x2, cos[:24], sin[:24])

    torch.testing.assert_close(y1[:, :t_probe, :], y2[:, :t_probe, :], atol=1e-5, rtol=1e-5)
    assert torch.max(torch.abs(y1[:, t_probe:, :] - y2[:, t_probe:, :])) > 1e-2


def test_nanolm_step0_loss_and_param_count() -> None:
    torch.manual_seed(42)
    cfg = ModelConfig()
    model = NanoLM(cfg).eval()

    if cfg.tie_weights:
        assert model.tok_emb.weight.data_ptr() == model.lm_head.weight.data_ptr(), (
            "Expected tok_emb.weight and lm_head.weight to share underlying storage."
        )

    # Check unique parameter count against architectural formula
    expected_unique = sum(p.numel() for p in set(model.parameters()))
    assert model.count_parameters(non_embedding=False) == expected_unique
    assert model.count_parameters(non_embedding=True) == expected_unique - cfg.vocab_size * cfg.d_model

    idx = torch.randint(0, cfg.vocab_size, (4, 64))
    targets = torch.randint(0, cfg.vocab_size, (4, 64))
    with torch.no_grad():
        logits, loss = model(idx, targets)

    assert logits.shape == (4, 64, cfg.vocab_size)
    assert loss is not None and loss.ndim == 0
    expected_step0 = math.log(cfg.vocab_size)
    assert abs(loss.item() - expected_step0) < 0.25, (
        f"Step-0 loss {loss.item():.4f} far from ln(V)={expected_step0:.4f}; check init scale."
    )


def test_manual_backward_vs_autograd() -> None:
    torch.manual_seed(123)
    dtype = torch.float64

    # 1. Cross-Entropy
    logits_raw = torch.randn(12, 37, dtype=dtype)
    targets = torch.randint(0, 37, (12,), dtype=torch.int64)
    loss_man, d_logits_man = cross_entropy_fwd_bwd(logits_raw.clone(), targets)

    logits_ag = logits_raw.clone().detach().requires_grad_(True)
    loss_ag = F.cross_entropy(logits_ag, targets)
    loss_ag.backward()
    torch.testing.assert_close(loss_man, loss_ag, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(d_logits_man, logits_ag.grad, atol=1e-6, rtol=1e-6)

    # 2. RMSNorm
    x_rn = torch.randn(2, 5, 16, dtype=dtype)
    w_rn = torch.randn(16, dtype=dtype)
    dout_rn = torch.randn(2, 5, 16, dtype=dtype)
    out_man, dx_man, dw_man = rmsnorm_fwd_bwd(x_rn.clone(), w_rn.clone(), dout_rn.clone(), eps=1e-6)

    x_ag = x_rn.clone().detach().requires_grad_(True)
    w_ag = w_rn.clone().detach().requires_grad_(True)
    rms = torch.sqrt(x_ag.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    out_ag = (x_ag / rms) * w_ag
    out_ag.backward(dout_rn)
    torch.testing.assert_close(out_man, out_ag, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(dx_man, x_ag.grad, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(dw_man, w_ag.grad, atol=1e-6, rtol=1e-6)

    # 3. Linear
    x_lin = torch.randn(2, 5, 12, dtype=dtype)
    w_lin = torch.randn(20, 12, dtype=dtype)
    dout_lin = torch.randn(2, 5, 20, dtype=dtype)
    out_l_man, dx_l_man, dw_l_man = linear_fwd_bwd(x_lin.clone(), w_lin.clone(), dout_lin.clone())

    x_l_ag = x_lin.clone().detach().requires_grad_(True)
    w_l_ag = w_lin.clone().detach().requires_grad_(True)
    out_l_ag = x_l_ag @ w_l_ag.T
    out_l_ag.backward(dout_lin)
    torch.testing.assert_close(out_l_man, out_l_ag, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(dx_l_man, x_l_ag.grad, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(dw_l_man, w_l_ag.grad, atol=1e-6, rtol=1e-6)

    # 4. Single-head causal scaled dot-product attention
    B, T, d_h = 2, 7, 8
    q_raw = torch.randn(B, T, d_h, dtype=dtype)
    k_raw = torch.randn(B, T, d_h, dtype=dtype)
    v_raw = torch.randn(B, T, d_h, dtype=dtype)
    dout_att = torch.randn(B, T, d_h, dtype=dtype)
    out_a_man, dq_man, dk_man, dv_man = attention_head_fwd_bwd(
        q_raw.clone(), k_raw.clone(), v_raw.clone(), dout_att.clone()
    )

    q_ag = q_raw.clone().detach().requires_grad_(True)
    k_ag = k_raw.clone().detach().requires_grad_(True)
    v_ag = v_raw.clone().detach().requires_grad_(True)
    scores = (q_ag @ k_ag.transpose(-2, -1)) / math.sqrt(d_h)
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(mask, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    out_a_ag = probs @ v_ag
    out_a_ag.backward(dout_att)
    torch.testing.assert_close(out_a_man, out_a_ag, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(dq_man, q_ag.grad, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(dk_man, k_ag.grad, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(dv_man, v_ag.grad, atol=1e-6, rtol=1e-6)


def test_manual_backward_edge_cases() -> None:
    """Verify 1D RMSNorm preserves vector d_weight shape and CE validates dimensions."""
    torch.manual_seed(99)
    x_1d = torch.randn(16, dtype=torch.float64)
    w_1d = torch.randn(16, dtype=torch.float64)
    dout_1d = torch.randn(16, dtype=torch.float64)
    out_m, dx_m, dw_m = rmsnorm_fwd_bwd(x_1d.clone(), w_1d.clone(), dout_1d.clone(), eps=1e-6)
    assert dw_m.shape == (16,)

    x_ag = x_1d.clone().detach().requires_grad_(True)
    w_ag = w_1d.clone().detach().requires_grad_(True)
    out_ag = (x_ag / torch.sqrt(x_ag.pow(2).mean(dim=-1, keepdim=True) + 1e-6)) * w_ag
    out_ag.backward(dout_1d)
    torch.testing.assert_close(out_m, out_ag, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(dx_m, x_ag.grad, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(dw_m, w_ag.grad, atol=1e-6, rtol=1e-6)

    with pytest.raises(ValueError, match="2D"):
        cross_entropy_fwd_bwd(torch.randn(2, 3, 10), torch.zeros(2, 3, dtype=torch.int64))
    with pytest.raises(ValueError, match="positive"):
        cross_entropy_fwd_bwd(torch.empty(0, 10), torch.empty(0, dtype=torch.int64))
