"""Task A Inference Optimization Lab: KV Cache scaling + Overhead-to-Bandwidth Crossover.

Experiments:
1. KV Cache vs Full Recomputation across context lengths [128, 256, 512, 1024] (batch=1, bf16)
2. Model scale sweep [17M, 56M, 132M, 269M] at batch=1 & batch=16:
   - Eager bf16
   - Static CUDA Graph bf16
   - Eager Unfused Weight-Only INT8 (measuring dequantization overhead vs bandwidth savings)
   Plus Prefill (B=16, T=256) TFLOPS contrast.
"""

from __future__ import annotations

import json
import math
import statistics
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from nanolm.config import ModelConfig
from nanolm.model import KVCache, NanoLM

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SYSTEMS_DIR = PROJECT_ROOT / "systems"
DOCS_DIR = PROJECT_ROOT / "docs"


class Int8WeightOnlyLinear(nn.Module):
    """Unfused per-output-channel INT8 weight-only linear layer (dequantizes to x.dtype on the fly)."""

    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        with torch.no_grad():
            w = linear.weight.detach().float()
            abs_max = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-8)
            scale = (abs_max / 127.0).to(torch.bfloat16)
            w_q = torch.clamp(torch.round(w / scale.float()), -127, 127).to(torch.int8)
        self.register_buffer("w_q", w_q)
        self.register_buffer("scale", scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_deq = self.w_q.to(x.dtype) * self.scale.to(x.dtype)
        return F.linear(x, w_deq)


def convert_to_unfused_int8(model: NanoLM) -> NanoLM:
    """Replace block Linear projections with unfused INT8 weight-only modules."""
    for block in model.blocks:
        for attr in ("w_q", "w_k", "w_v", "w_o"):
            setattr(block.attn, attr, Int8WeightOnlyLinear(getattr(block.attn, attr)))
        for attr in ("w_gate", "w_up", "w_down"):
            setattr(block.mlp, attr, Int8WeightOnlyLinear(getattr(block.mlp, attr)))
    return model


def time_cuda_fn(fn, warmup: int = 50, iters: int = 200) -> float:
    """Return median elapsed milliseconds per call via CUDA events."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times: list[float] = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return float(statistics.median(times))


@torch.no_grad()
def exp1_kv_cache_scaling(device: torch.device) -> list[dict[str, float | int]]:
    print("\n=== Experiment 1: KV Cache vs Full Recomputation Scaling ===")
    cfg = ModelConfig(vocab_size=8192, d_model=384, n_layer=8, n_head=6, d_ff=1024, max_seq_len=1024)
    model = NanoLM(cfg).to(device=device, dtype=torch.bfloat16).eval()

    gen_steps = 64
    prompt_lengths = [64, 192, 448, 960]  # final lengths: 128, 256, 512, 1024
    results: list[dict[str, float | int]] = []

    for p_len in prompt_lengths:
        prompt = torch.randint(0, cfg.vocab_size, (1, p_len), device=device, dtype=torch.int64)

        # Warmup once
        cache_w = KVCache(1, cfg.n_layer, cfg.n_head, cfg.max_seq_len, cfg.head_dim, torch.bfloat16, device)
        logits, _ = model(prompt, kv_cache=cache_w, start_pos=0)
        tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        _ = model(tok, kv_cache=cache_w, start_pos=p_len)
        torch.cuda.synchronize()
        del cache_w

        # 1. Full Recomputation (no KV cache)
        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        seq = prompt.clone()
        for _ in range(gen_steps):
            lg, _ = model(seq)
            nxt = lg[:, -1, :].argmax(dim=-1, keepdim=True)
            seq = torch.cat([seq, nxt], dim=1)
        torch.cuda.synchronize()
        full_ms = (time.perf_counter() - t0) * 1000.0
        full_peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

        # 2. Eager KV Cache
        torch.cuda.reset_peak_memory_stats(device)
        cache = KVCache(1, cfg.n_layer, cfg.n_head, cfg.max_seq_len, cfg.head_dim, torch.bfloat16, device)
        t1 = time.perf_counter()
        lg, _ = model(prompt, kv_cache=cache, start_pos=0)
        tok = lg[:, -1, :].argmax(dim=-1, keepdim=True)
        for s in range(1, gen_steps):
            lg, _ = model(tok, kv_cache=cache, start_pos=p_len + s - 1)
            tok = lg[:, -1, :].argmax(dim=-1, keepdim=True)
        torch.cuda.synchronize()
        kv_ms = (time.perf_counter() - t1) * 1000.0
        kv_peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

        speedup = full_ms / kv_ms
        row = {
            "prompt_len": p_len,
            "total_len": p_len + gen_steps,
            "gen_tokens": gen_steps,
            "full_recompute_total_ms": round(full_ms, 2),
            "full_recompute_ms_per_tok": round(full_ms / gen_steps, 3),
            "kv_cache_total_ms": round(kv_ms, 2),
            "kv_cache_ms_per_tok": round(kv_ms / gen_steps, 3),
            "speedup": round(speedup, 2),
            "full_peak_vram_mb": round(full_peak_mb, 2),
            "kv_peak_vram_mb": round(kv_peak_mb, 2),
        }
        results.append(row)
        print(
            f"[total_len={p_len+gen_steps:4d}] Full={row['full_recompute_ms_per_tok']:6.3f} ms/tok | "
            f"KV={row['kv_cache_ms_per_tok']:5.3f} ms/tok | Speedup={speedup:5.2f}x"
        )
        del cache
        torch.cuda.empty_cache()

    del model
    torch.cuda.empty_cache()
    return results


@torch.no_grad()
def exp2_scale_crossover(device: torch.device, hw_baseline: dict) -> list[dict[str, object]]:
    print("\n=== Experiment 2: Launch-Overhead vs DRAM-Bandwidth Crossover (17M..269M) ===")
    scale_specs = [
        ("17M", ModelConfig(vocab_size=8192, d_model=384, n_layer=8, n_head=6, d_ff=1024, max_seq_len=256)),
        ("56M", ModelConfig(vocab_size=8192, d_model=640, n_layer=12, n_head=10, d_ff=1792, max_seq_len=256)),
        ("132M", ModelConfig(vocab_size=8192, d_model=896, n_layer=16, n_head=14, d_ff=2432, max_seq_len=256)),
        ("269M", ModelConfig(vocab_size=8192, d_model=1152, n_layer=20, n_head=18, d_ff=3072, max_seq_len=256)),
    ]

    ctx_len = 128
    sustained_tflops = float(hw_baseline["sustained_bf16_tflops"])
    rows: list[dict[str, object]] = []

    for label, cfg in scale_specs:
        torch.manual_seed(42)
        model = NanoLM(cfg).to(device=device, dtype=torch.bfloat16).eval()
        n_params = model.count_parameters(non_embedding=False)
        n_trunk_params = model.count_parameters(non_embedding=True)
        weight_mb_bf16 = (n_params * 2) / (1024 ** 2)
        # Active weight bytes touched in single-token decode (excluding unused embedding rows, including lm_head)
        active_weight_bytes = (n_trunk_params + cfg.vocab_size * cfg.d_model) * 2

        # Prefill compute benchmark (B=16, T=256)
        prefill_x = torch.randint(0, cfg.vocab_size, (16, 256), device=device, dtype=torch.int64)
        prefill_ms = time_cuda_fn(lambda: model(prefill_x), warmup=10, iters=40)
        d, l, m, v, t = cfg.d_model, cfg.n_layer, cfg.d_ff, cfg.vocab_size, 256
        fwd_flops_per_tok = 2.0 * (l * (4 * d * d + 3 * d * m) + d * v) + 2.0 * l * d * t
        prefill_flops = 16 * 256 * fwd_flops_per_tok
        prefill_tflops = prefill_flops / (prefill_ms * 1e-3) / 1e12
        del prefill_x
        torch.cuda.empty_cache()

        batch_results: dict[str, dict[str, float]] = {}
        for bsz in (1, 16):
            prompt = torch.randint(0, cfg.vocab_size, (bsz, ctx_len), device=device, dtype=torch.int64)
            tok = torch.randint(0, cfg.vocab_size, (bsz, 1), device=device, dtype=torch.int64)
            pos_tensor = torch.tensor([ctx_len], device=device, dtype=torch.int64)

            # A. Eager bf16
            cache_eager = KVCache(bsz, cfg.n_layer, cfg.n_head, cfg.max_seq_len, cfg.head_dim, torch.bfloat16, device)
            model(prompt, kv_cache=cache_eager, start_pos=0)
            eager_ms = time_cuda_fn(
                lambda: model(tok, kv_cache=cache_eager, start_pos=ctx_len),
                warmup=40,
                iters=150,
            )
            del cache_eager
            torch.cuda.empty_cache()

            # B. Static CUDA Graph bf16
            cache_graph = KVCache(bsz, cfg.n_layer, cfg.n_head, cfg.max_seq_len, cfg.head_dim, torch.bfloat16, device)
            model(prompt, kv_cache=cache_graph, start_pos=0)
            static_tok = tok.clone()
            static_pos = pos_tensor.clone()

            s_w = torch.cuda.Stream()
            s_w.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s_w):
                for _ in range(3):
                    model(static_tok, kv_cache=cache_graph, cache_pos_tensor=static_pos)
            torch.cuda.current_stream().wait_stream(s_w)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                _out, _ = model(static_tok, kv_cache=cache_graph, cache_pos_tensor=static_pos)

            graph_ms = time_cuda_fn(lambda: g.replay(), warmup=40, iters=150)
            del g, cache_graph, static_tok, static_pos, prompt, tok, pos_tensor
            torch.cuda.empty_cache()

            kv_bytes_read = 2 * bsz * cfg.n_layer * cfg.n_head * (ctx_len + 1) * cfg.head_dim * 2
            total_bytes_per_step = active_weight_bytes + kv_bytes_read
            eager_bw_gbs = total_bytes_per_step / (eager_ms * 1e-3) / 1e9
            graph_bw_gbs = total_bytes_per_step / (graph_ms * 1e-3) / 1e9

            batch_results[f"b{bsz}"] = {
                "eager_ms": round(eager_ms, 4),
                "graph_ms": round(graph_ms, 4),
                "graph_speedup": round(eager_ms / graph_ms, 2),
                "eager_tok_s": round(bsz / (eager_ms * 1e-3), 1),
                "graph_tok_s": round(bsz / (graph_ms * 1e-3), 1),
                "eager_implied_bw_gbs": round(eager_bw_gbs, 2),
                "graph_implied_bw_gbs": round(graph_bw_gbs, 2),
            }

        # C. Eager Unfused Weight-Only INT8 (batch=1 & batch=16)
        int8_model = convert_to_unfused_int8(model)
        for bsz in (1, 16):
            prompt = torch.randint(0, cfg.vocab_size, (bsz, ctx_len), device=device, dtype=torch.int64)
            tok = torch.randint(0, cfg.vocab_size, (bsz, 1), device=device, dtype=torch.int64)
            cache_int8 = KVCache(bsz, cfg.n_layer, cfg.n_head, cfg.max_seq_len, cfg.head_dim, torch.bfloat16, device)
            int8_model(prompt, kv_cache=cache_int8, start_pos=0)
            int8_ms = time_cuda_fn(
                lambda: int8_model(tok, kv_cache=cache_int8, start_pos=ctx_len),
                warmup=30,
                iters=120,
            )
            batch_results[f"b{bsz}"]["unfused_int8_eager_ms"] = round(int8_ms, 4)
            batch_results[f"b{bsz}"]["unfused_int8_vs_bf16_eager"] = round(
                batch_results[f"b{bsz}"]["eager_ms"] / int8_ms, 2
            )
            del cache_int8, prompt, tok
            torch.cuda.empty_cache()

        del model, int8_model
        torch.cuda.empty_cache()

        entry = {
            "label": label,
            "n_params": n_params,
            "weight_mb_bf16": round(weight_mb_bf16, 2),
            "prefill_b16_t256_ms": round(prefill_ms, 2),
            "prefill_achieved_tflops": round(prefill_tflops, 2),
            "prefill_compute_util": round(prefill_tflops / sustained_tflops, 3),
            **batch_results,
        }
        rows.append(entry)
        b1 = batch_results["b1"]
        b16 = batch_results["b16"]
        print(
            f"[{label:4s} | {weight_mb_bf16:6.1f} MB] "
            f"Prefill={prefill_tflops:5.2f} TFLOPS ({entry['prefill_compute_util']*100:4.1f}%) | "
            f"B=1 Eager={b1['eager_ms']:.3f}ms Graph={b1['graph_ms']:.3f}ms ({b1['graph_speedup']}x, "
            f"{b1['graph_implied_bw_gbs']:.1f} GB/s) INT8={b1['unfused_int8_eager_ms']:.3f}ms | "
            f"B=16 Graph={b16['graph_ms']:.3f}ms ({b16['graph_implied_bw_gbs']:.1f} GB/s)"
        )

    return rows


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for benchmark_inference.py")
    device = torch.device("cuda", 0)
    hw_baseline = json.loads((DOCS_DIR / "hardware_baseline.json").read_text(encoding="utf-8"))

    exp1 = exp1_kv_cache_scaling(device)
    exp2 = exp2_scale_crossover(device, hw_baseline)

    SYSTEMS_DIR.mkdir(parents=True, exist_ok=True)
    out = {"hardware_baseline": hw_baseline, "exp1_kv_cache_scaling": exp1, "exp2_scale_crossover": exp2}
    out_path = SYSTEMS_DIR / "results_inference.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved inference benchmark results to {out_path}")


if __name__ == "__main__":
    main()
