"""Comprehensive unit tests for nanolm.train, model edge cases, data, systems, and dynamics."""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

import nanolm
from data.dataset import ExactMultisetSchedule, MemmapShardDataset
from data.prepare_data import (
    BOS_ID,
    EOS_ID,
    PAD_ID,
    encode_stream_to_bin,
    iter_smoke_documents,
    train_bytelevel_bpe,
)
from dynamics.run_matrix import multiset_fingerprint, should_log_probe
from dynamics.summarize_matrix import student_t_two_sided_p, two_sample_t_test
from nanolm.config import ModelConfig
from nanolm.model import CausalSelfAttention, KVCache, NanoLM, precompute_rope_freqs
from nanolm.train import (
    ExponentialMovingAverage,
    build_adamw_optimizer,
    compute_probes,
    evaluate_shard,
    get_lr,
    get_trunk_params,
    snapshot_trunk,
)
from scripts.generate_figures import compute_pareto_frontier
from scripts.run_task_a import calc_analytical_flops_per_token
from systems.benchmark_inference import (
    Int8WeightOnlyLinear,
    compute_decode_bandwidth_metrics,
    convert_to_unfused_int8,
)


def _tiny_cfg(tie_weights: bool = True, max_seq_len: int = 32) -> ModelConfig:
    return ModelConfig(
        vocab_size=64,
        d_model=32,
        n_layer=2,
        n_head=4,
        d_ff=64,
        max_seq_len=max_seq_len,
        tie_weights=tie_weights,
    )


def test_top_level_package_exports() -> None:
    for sym in (
        "ModelConfig",
        "NanoLM",
        "KVCache",
        "RMSNorm",
        "CausalSelfAttention",
        "SwiGLU",
        "TransformerBlock",
        "apply_rope",
        "precompute_rope_freqs",
    ):
        assert hasattr(nanolm, sym)


def test_model_config_validation() -> None:
    with pytest.raises(ValueError, match="divisible"):
        ModelConfig(d_model=30, n_head=4)
    with pytest.raises(ValueError, match="even"):
        ModelConfig(d_model=28, n_head=4)


def test_rope_fp32_preserved_after_bf16_and_fp16_casts() -> None:
    """H6 regression test: model.to(bf16/fp16) must preserve exact fp32 RoPE tables."""
    cfg = ModelConfig(vocab_size=64, d_model=32, n_layer=2, n_head=4, d_ff=64, max_seq_len=512)
    ref_cos, ref_sin = precompute_rope_freqs(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)

    model = NanoLM(cfg).to(dtype=torch.bfloat16)
    assert model.tok_emb.weight.dtype == torch.bfloat16
    assert model.rope_cos.dtype == torch.float32
    assert model.rope_sin.dtype == torch.float32
    assert float((model.rope_cos - ref_cos).abs().max().item()) == 0.0
    assert float((model.rope_sin - ref_sin).abs().max().item()) == 0.0

    # Also survives a subsequent .half() cast
    model.half()
    assert model.tok_emb.weight.dtype == torch.float16
    assert model.rope_cos.dtype == torch.float32
    assert model.rope_sin.dtype == torch.float32
    assert float((model.rope_cos - ref_cos).abs().max().item()) == 0.0


def test_model_edge_cases_untied_frozen_noncontiguous_and_entropy() -> None:
    torch.manual_seed(11)
    # 1. Untied weights
    cfg_u = _tiny_cfg(tie_weights=False, max_seq_len=32)
    m_u = NanoLM(cfg_u)
    assert m_u.tok_emb.weight.data_ptr() != m_u.lm_head.weight.data_ptr()
    total_u = m_u.count_parameters(non_embedding=False)
    non_emb_u = m_u.count_parameters(non_embedding=True)
    assert total_u - non_emb_u == cfg_u.vocab_size * cfg_u.d_model

    # 2. Frozen tok_emb must not be double-subtracted
    cfg_t = _tiny_cfg(tie_weights=True, max_seq_len=32)
    m_t = NanoLM(cfg_t)
    m_t.tok_emb.weight.requires_grad_(False)
    assert m_t.count_parameters(non_embedding=False) == m_t.count_parameters(non_embedding=True)

    # 3. Non-contiguous targets work via reshape(-1)
    m_u.eval()
    raw = torch.randint(0, cfg_u.vocab_size, (4, 16))
    idx = raw[:, ::2]  # non-contiguous [4, 8]
    targets = raw[:, 1::2]  # non-contiguous [4, 8]
    assert not targets.is_contiguous()
    logits, loss = m_u(idx, targets)
    assert logits.shape == (4, 8, cfg_u.vocab_size)
    assert loss is not None and torch.isfinite(loss)

    # 4. forward_with_entropy valid & overflow
    ent = m_u.forward_with_entropy(idx)
    assert ent >= 0.0
    with pytest.raises(ValueError, match="max_seq_len"):
        m_u.forward_with_entropy(torch.randint(0, cfg_u.vocab_size, (1, 33)))


def test_kv_cache_multitoken_incremental_and_bounds() -> None:
    """Verify multi-token incremental decode (start_pos > 0, seq_len > 1) and error bounds."""
    torch.manual_seed(5)
    cfg = _tiny_cfg(max_seq_len=32)
    model = NanoLM(cfg).eval()
    seq = torch.randint(0, cfg.vocab_size, (2, 18), dtype=torch.int64)

    with torch.no_grad():
        full_logits, _ = model(seq)

        cache = KVCache(2, cfg.n_layer, cfg.n_head, cfg.max_seq_len, cfg.head_dim, torch.float32, seq.device)
        lg1, _ = model(seq[:, :8], kv_cache=cache, start_pos=0)
        lg2, _ = model(seq[:, 8:14], kv_cache=cache, start_pos=8)
        lg3, _ = model(seq[:, 14:], kv_cache=cache, start_pos=14)
        inc_logits = torch.cat([lg1, lg2, lg3], dim=1)

    torch.testing.assert_close(inc_logits, full_logits, atol=1e-4, rtol=1e-4)

    # Bounds checks on KVCache and CausalSelfAttention
    dummy_k = torch.zeros(2, cfg.n_head, 1, cfg.head_dim)
    with pytest.raises(ValueError, match="non-negative"):
        cache.update(0, dummy_k, dummy_k, start_pos=-1)
    with pytest.raises(ValueError, match="Batch size"):
        cache.update(0, torch.zeros(3, cfg.n_head, 1, cfg.head_dim), torch.zeros(3, cfg.n_head, 1, cfg.head_dim), 0)
    with pytest.raises(ValueError, match="overflow"):
        cache.update(0, dummy_k, dummy_k, start_pos=cfg.max_seq_len)

    attn = CausalSelfAttention(cfg)
    cos, sin = precompute_rope_freqs(cfg.head_dim, cfg.max_seq_len)
    with pytest.raises(ValueError, match="return_entropy"):
        attn(torch.randn(2, 4, cfg.d_model), cos[:4], sin[:4], kv_cache=cache, return_entropy=True)
    with pytest.raises(ValueError, match="seq_len=1"):
        attn(
            torch.randn(2, 2, cfg.d_model),
            cos[:2],
            sin[:2],
            kv_cache=cache,
            cache_pos_tensor=torch.tensor([0]),
        )


def test_build_adamw_optimizer_and_trunk_params() -> None:
    cfg_t = _tiny_cfg(tie_weights=True)
    m_t = NanoLM(cfg_t)
    opt_t = build_adamw_optimizer(m_t, lr=1e-3, weight_decay=0.1, fused=False)
    decay_group, nodecay_group = opt_t.param_groups
    assert decay_group["weight_decay"] == pytest.approx(0.1)
    assert nodecay_group["weight_decay"] == pytest.approx(0.0)
    all_opt_ptrs = [p.data_ptr() for pg in opt_t.param_groups for p in pg["params"]]
    assert len(all_opt_ptrs) == len(set(all_opt_ptrs))
    assert all(p.ndim >= 2 for p in decay_group["params"])
    assert all(p.ndim < 2 for p in nodecay_group["params"])

    # Untied model: get_trunk_params must exclude BOTH tok_emb and lm_head
    cfg_u = _tiny_cfg(tie_weights=False)
    m_u = NanoLM(cfg_u)
    trunk_ptrs = {p.data_ptr() for p in get_trunk_params(m_u)}
    assert m_u.tok_emb.weight.data_ptr() not in trunk_ptrs
    assert m_u.lm_head.weight.data_ptr() not in trunk_ptrs
    assert len(trunk_ptrs) == cfg_u.n_layer * 7  # 4 attn + 3 mlp 2D matrices per block


def test_get_lr_schedules() -> None:
    # Linear warmup
    assert get_lr(0, 100, 10, 1e-3, 1e-4, "cosine") == pytest.approx(1e-4)
    assert get_lr(9, 100, 10, 1e-3, 1e-4, "cosine") == pytest.approx(1e-3)
    # Constant after warmup
    assert get_lr(50, 100, 10, 1e-3, 1e-4, "constant") == pytest.approx(1e-3)
    assert get_lr(99, 100, 10, 1e-3, 1e-4, "constant") == pytest.approx(1e-3)
    # Cosine midpoint and end
    assert get_lr(10, 100, 10, 1e-3, 1e-4, "cosine") == pytest.approx(1e-3)
    assert get_lr(55, 100, 10, 1e-3, 1e-4, "cosine") == pytest.approx(5.5e-4)
    assert get_lr(100, 100, 10, 1e-3, 1e-4, "cosine") == pytest.approx(1e-4)
    # WSD with default (80%) and custom decay_start_step
    assert get_lr(79, 100, 10, 1e-3, 1e-4, "wsd") == pytest.approx(1e-3)
    assert get_lr(90, 100, 10, 1e-3, 1e-4, "wsd") == pytest.approx(5.5e-4)
    assert get_lr(85, 100, 10, 1e-3, 1e-4, "wsd", decay_start_step=90) == pytest.approx(1e-3)
    assert get_lr(95, 100, 10, 1e-3, 1e-4, "wsd", decay_start_step=90) == pytest.approx(5.5e-4)
    with pytest.raises(ValueError, match="Unknown schedule_type"):
        get_lr(10, 100, 10, 1e-3, 1e-4, "linear")  # type: ignore[arg-type]


def test_ema_numerical_update_apply_and_dtype_move_resilience() -> None:
    """M3 regression test: EMA keyed by param name survives .to(dtype=bf16) without KeyError."""
    torch.manual_seed(3)
    model = NanoLM(_tiny_cfg())
    ema = ExponentialMovingAverage(model, decay=0.9)
    init_w = model.blocks[0].attn.w_q.weight.detach().clone()

    with torch.no_grad():
        model.blocks[0].attn.w_q.weight.add_(1.0)
    ema.update(model)
    expected = 0.9 * init_w + 0.1 * (init_w + 1.0)
    torch.testing.assert_close(ema.shadows["blocks.0.attn.w_q.weight"], expected, atol=1e-5, rtol=1e-5)

    # Change parameter storage pointers via dtype conversion -> must NOT raise KeyError
    model.to(dtype=torch.bfloat16)
    ema.update(model)
    saved_before = model.blocks[0].attn.w_q.weight.detach().clone()
    with ema.apply_shadow(model):
        assert model.blocks[0].attn.w_q.weight.dtype == torch.bfloat16
        torch.testing.assert_close(
            model.blocks[0].attn.w_q.weight.float(),
            ema.shadows["blocks.0.attn.w_q.weight"].to(torch.bfloat16).float(),
            atol=1e-3,
            rtol=1e-3,
        )
    # Restored exactly on context exit
    torch.testing.assert_close(model.blocks[0].attn.w_q.weight, saved_before)


def test_compute_probes_and_evaluate_shard(tmp_path: Path) -> None:
    torch.manual_seed(13)
    cfg = _tiny_cfg(max_seq_len=16)
    model = NanoLM(cfg).train()
    opt = build_adamw_optimizer(model, lr=1e-3, weight_decay=0.1, betas=(0.9, 0.95), fused=False)

    idx = torch.randint(0, cfg.vocab_size, (4, 16))
    tgt = torch.randint(0, cfg.vocab_size, (4, 16))
    prev_snap = snapshot_trunk(model)
    opt.zero_grad()
    _lg, loss = model(idx, tgt)
    assert loss is not None
    loss.backward()
    opt.step()

    probes = compute_probes(model, opt, prev_snap, idx[:2])
    assert model.training  # mode preserved
    assert probes["trunk_weight_norm"] > 0.0
    assert probes["rel_update_norm"] > 0.0
    assert probes["adam_v_rms"] > 0.0
    # At step=1 with beta2=0.95, bias-corrected v_hat = v / 0.05 = 20 * v
    assert probes["adam_v_hat_rms"] == pytest.approx(probes["adam_v_rms"] / 0.05, rel=1e-4)
    assert probes["adam_sqrt_v_mean"] > 0.0
    assert probes["attn_entropy"] >= 0.0

    # evaluate_shard accuracy + zero-block error guard
    arr = np.arange(16 * 5 + 1, dtype=np.uint16) % cfg.vocab_size
    bin_path = tmp_path / "val.bin"
    arr.tofile(bin_path)
    with MemmapShardDataset(bin_path, seq_len=16) as ds:
        res = evaluate_shard(model, ds, batch_size=2, device=torch.device("cpu"), max_blocks=4, bytes_per_token=4.0, use_bf16=False)
        assert model.training
        assert res["tokens"] == 4 * 16
        assert res["bpb"] == pytest.approx(res["loss"] / (math.log(2.0) * 4.0), rel=1e-6)
        assert res["ppl"] == pytest.approx(math.exp(res["loss"]), rel=1e-6)
        with pytest.raises(ValueError, match="max_blocks"):
            evaluate_shard(model, ds, batch_size=2, device=torch.device("cpu"), max_blocks=0, use_bf16=False)


def test_target_blend_small_target_blocks_and_memmap_close(tmp_path: Path) -> None:
    """M4 regression test: target_blend avoids [:-0] bug for n_target_blocks in {0, 1, 2, 3}."""
    for n_tgt in (0, 1, 2, 3, 10):
        sched = ExactMultisetSchedule(
            n_general_avail=20,
            n_target_avail=20,
            n_general_blocks=8,
            n_target_blocks=n_tgt,
            mode="target_blend",
            data_seed=42,
            order_seed=7,
        )
        blocks = sched.all_ordered_blocks()
        assert len(blocks) == 8 + n_tgt
        assert sched.t_switch_block == 8
        assert sum(1 for d, _ in blocks if d == "general") == 8
        assert sum(1 for d, _ in blocks if d == "target") == n_tgt
        stage2 = blocks[sched.t_switch_block :]
        assert len(stage2) == n_tgt
        assert sum(1 for d, _ in stage2 if d == "target") == n_tgt // 2

    # MemmapShardDataset.close() releases file handle so overwrite/unlink works on Windows
    p = tmp_path / "ephemeral.bin"
    np.arange(33, dtype=np.uint16).tofile(p)
    ds = MemmapShardDataset(p, seq_len=16)
    assert len(ds) == 2
    ds.close()
    p.unlink()
    assert not p.exists()


def test_bpe_training_and_encode_stream_to_bin(tmp_path: Path) -> None:
    gen_docs = list(iter_smoke_documents("general", num_docs=40, seed=1))
    tgt_docs = list(iter_smoke_documents("target", num_docs=40, seed=2))
    tok_path = tmp_path / "tokenizer.json"
    tok = train_bytelevel_bpe(gen_docs, tgt_docs, vocab_size=512, out_tokenizer_path=tok_path)
    assert tok.token_to_id("<|bos|>") == BOS_ID
    assert tok.token_to_id("<|eos|>") == EOS_ID
    assert tok.token_to_id("<|pad|>") == PAD_ID

    out_bin = tmp_path / "cap.bin"
    stats = encode_stream_to_bin(gen_docs, tok, out_bin, max_tokens=200, batch_docs=8)
    assert stats["tokens"] == 200
    assert stats["utf8_bytes"] > 0
    assert stats["docs"] >= 1
    loaded = np.fromfile(out_bin, dtype=np.uint16)
    assert loaded.size == 200


def test_int8_linear_and_decode_bandwidth_metrics() -> None:
    torch.manual_seed(21)
    lin = nn.Linear(32, 48, bias=False)
    q_lin = Int8WeightOnlyLinear(lin)
    x = torch.randn(2, 4, 32)
    y_ref = lin(x)
    y_q = q_lin(x)
    assert y_q.shape == y_ref.shape
    rel_err = float((y_q - y_ref).abs().max() / y_ref.abs().max().clamp_min(1e-6))
    assert rel_err < 0.05

    cfg = _tiny_cfg()
    model = NanoLM(cfg)
    convert_to_unfused_int8(model)
    for block in model.blocks:
        for attr in ("w_q", "w_k", "w_v", "w_o"):
            assert isinstance(getattr(block.attn, attr), Int8WeightOnlyLinear)
        for attr in ("w_gate", "w_up", "w_down"):
            assert isinstance(getattr(block.mlp, attr), Int8WeightOnlyLinear)

    # H2 bandwidth formula check: Graph reads max_seq_len=256 slots vs Eager ctx_len+1=129 slots
    cfg17 = ModelConfig(vocab_size=8192, d_model=384, n_layer=8, n_head=6, d_ff=1024, max_seq_len=256)
    active_w = 17_308_032 * 2
    bw = compute_decode_bandwidth_metrics(
        cfg=cfg17, bsz=16, ctx_len=128, active_weight_bytes=active_w, eager_ms=8.0, graph_ms=1.0
    )
    assert bw["graph_kv_bytes"] == 2 * 16 * 8 * 6 * 256 * 64 * 2
    assert bw["eager_kv_bytes"] == 2 * 16 * 8 * 6 * 129 * 64 * 2
    assert bw["graph_hw_bw_gbs"] == bw["graph_implied_bw_gbs"]
    assert bw["graph_hw_bw_gbs"] > bw["graph_algo_bw_gbs"]


def test_analytical_flops_pareto_fingerprint_and_t_test() -> None:
    # Dynamic n_total in calc_analytical_flops_per_token
    for tie in (True, False):
        cfg = _tiny_cfg(tie_weights=tie)
        m = NanoLM(cfg)
        info = calc_analytical_flops_per_token(cfg)
        assert int(info["n_params_total"]) == m.count_parameters(non_embedding=False)
        assert info["six_n_approx_flops_per_tok"] == pytest.approx(6.0 * m.count_parameters())

    # H4 dynamic Pareto frontier
    pts = {
        "Target-First + WSD": (4.33063, 4.32734),
        "Uniform + WSD": (4.37524, 2.63193),
        "Uniform + Const": (4.46010, 2.71438),
        "Target-Blend + WSD": (4.41297, 2.59641),
        "Target-Last + WSD": (5.35459, 2.58727),
        "DelayWSD(920)": (5.60772, 2.48849),
        "Last + Const": (5.83432, 2.50797),
    }
    front = compute_pareto_frontier(pts)
    assert front == [
        "Target-First + WSD",
        "Uniform + WSD",
        "Target-Blend + WSD",
        "Target-Last + WSD",
        "DelayWSD(920)",
    ]
    assert "Last + Const" not in front
    assert "Uniform + Const" not in front

    # multiset_fingerprint & should_log_probe
    a = [("general", 1), ("target", 2), ("general", 3)]
    b = [("target", 2), ("general", 3), ("general", 1)]
    assert multiset_fingerprint(a) == multiset_fingerprint(b)
    assert all(should_log_probe(s) for s in (20, 201, 202, 203, 800, 801, 802, 803, 805))

    # Exact Student-t p-value verification against analytical closed forms for df=2 and df=3
    t2 = -3.189
    expected_p2 = 1.0 - abs(t2) / math.sqrt(t2 * t2 + 2.0)
    assert student_t_two_sided_p(t2, 2.0) == pytest.approx(expected_p2, abs=1e-9)

    t3 = -4.833
    expected_p3 = 1.0 - (2.0 / math.pi) * (abs(t3) * math.sqrt(3.0) / (t3 * t3 + 3.0) + math.atan(abs(t3) / math.sqrt(3.0)))
    assert student_t_two_sided_p(t3, 3.0) == pytest.approx(expected_p3, abs=1e-9)

    # Exact Target-Blend (n=1) vs Uniform+WSD (n=3) check
    res = two_sample_t_test([2.59641], [2.62091, 2.63604, 2.63883], equal_var=True)
    assert res["df"] == pytest.approx(2.0)
    assert res["p_value"] > 0.05
