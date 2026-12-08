"""Benchmark Unfused vs Fused QKV+SwiGLU Projections + Static-SDPA CUDA Graph Decode.

Quantifies launch-overhead reduction and true read-only DRAM roofline utilization across
17.3M -> 328.0M parameter scales on a single consumer 6GB GPU (RTX 4050 Laptop).
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import torch

from nanolm.config import ModelConfig
from nanolm.model import KVCache, NanoLM
from scripts.hw_check import query_gpu_telemetry
from systems.benchmark_inference import (
    compute_decode_bandwidth_metrics,
    time_cuda_fn,
    time_cuda_fn_with_l2_flush,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SYSTEMS_DIR = PROJECT_ROOT / "systems"
DOCS_DIR = PROJECT_ROOT / "docs"


@torch.no_grad()
def _bench_model_decode(
    model: NanoLM,
    cfg: ModelConfig,
    device: torch.device,
    bsz: int,
    ctx_len: int,
    active_weight_bytes: int,
    flush_src: torch.Tensor,
    flush_dst: torch.Tensor,
) -> dict[str, float | int]:
    prompt = torch.randint(0, cfg.vocab_size, (bsz, ctx_len), device=device, dtype=torch.int64)
    tok = torch.randint(0, cfg.vocab_size, (bsz, 1), device=device, dtype=torch.int64)
    pos_tensor = torch.tensor([ctx_len], device=device, dtype=torch.int64)

    # Eager bf16
    cache_eager = KVCache(bsz, cfg.n_layer, cfg.n_head, cfg.max_seq_len, cfg.head_dim, torch.bfloat16, device)
    model(prompt, kv_cache=cache_eager, start_pos=0)
    eager_ms = time_cuda_fn(
        lambda: model(tok, kv_cache=cache_eager, start_pos=ctx_len),
        warmup=30,
        iters=100,
    )
    del cache_eager
    torch.cuda.empty_cache()

    # Static CUDA Graph + static-mask SDPA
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

    graph_ms = time_cuda_fn(lambda: g.replay(), warmup=30, iters=120)
    graph_ms_l2_flush = time_cuda_fn_with_l2_flush(
        lambda: g.replay(), flush_src=flush_src, flush_dst=flush_dst, warmup=10, iters=40
    )
    del g, cache_graph, static_tok, static_pos, prompt, tok, pos_tensor
    torch.cuda.empty_cache()

    bw = compute_decode_bandwidth_metrics(
        cfg=cfg,
        bsz=bsz,
        ctx_len=ctx_len,
        active_weight_bytes=active_weight_bytes,
        eager_ms=eager_ms,
        graph_ms=graph_ms,
        graph_ms_l2_flush=graph_ms_l2_flush,
    )
    return {
        "eager_ms": round(eager_ms, 4),
        "graph_ms": round(graph_ms, 4),
        "graph_speedup": round(eager_ms / graph_ms, 2),
        "eager_tok_s": round(bsz / (eager_ms * 1e-3), 1),
        "graph_tok_s": round(bsz / (graph_ms * 1e-3), 1),
        **bw,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Unfused vs Fused QKV+SwiGLU + Static-SDPA CUDA Graph.")
    parser.add_argument("--ctx-len", type=int, default=128)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for benchmark_fusion.py")
    device = torch.device("cuda", 0)
    hw_baseline = json.loads((DOCS_DIR / "hardware_baseline.json").read_text(encoding="utf-8"))
    read_ceiling_gbs = float(hw_baseline.get("empirical_read_bw_gbs", hw_baseline["empirical_dram_bw_gbs"]))

    scale_specs = [
        ("17.3M", ModelConfig(vocab_size=8192, d_model=384, n_layer=8, n_head=6, d_ff=1024, max_seq_len=256)),
        ("66.2M", ModelConfig(vocab_size=8192, d_model=640, n_layer=12, n_head=10, d_ff=1792, max_seq_len=256)),
        ("163.3M", ModelConfig(vocab_size=8192, d_model=896, n_layer=16, n_head=14, d_ff=2432, max_seq_len=256)),
        ("328.0M", ModelConfig(vocab_size=8192, d_model=1152, n_layer=20, n_head=18, d_ff=3072, max_seq_len=256)),
    ]

    flush_elems = (64 * 1024 * 1024) // 2
    flush_src = torch.empty(flush_elems, device=device, dtype=torch.bfloat16).fill_(1.0)
    flush_dst = torch.empty_like(flush_src)

    rows: list[dict[str, object]] = []
    print(f"\n=== Unfused vs Fused QKV+SwiGLU + Static-SDPA CUDA Graph (Read Roofline = {read_ceiling_gbs:.2f} GB/s) ===")
    for label, cfg in scale_specs:
        torch.manual_seed(42)
        unfused = NanoLM(cfg).to(device=device, dtype=torch.bfloat16).eval()
        fused = unfused.to_fused_copy().eval()

        n_params = unfused.count_parameters(non_embedding=False)
        n_trunk = unfused.count_parameters(non_embedding=True)
        active_weight_bytes = (n_trunk + cfg.vocab_size * cfg.d_model) * 2

        entry: dict[str, object] = {
            "label": label,
            "n_params": n_params,
            "weight_mb_bf16": round(n_params * 2 / 1e6, 2),
        }
        for bsz in (1, 16):
            u_res = _bench_model_decode(unfused, cfg, device, bsz, args.ctx_len, active_weight_bytes, flush_src, flush_dst)
            f_res = _bench_model_decode(fused, cfg, device, bsz, args.ctx_len, active_weight_bytes, flush_src, flush_dst)
            f_res["read_roofline_util_pct"] = round(float(f_res["graph_hw_bw_gbs"]) / read_ceiling_gbs * 100.0, 1)
            f_res["eager_fusion_speedup"] = round(float(u_res["eager_ms"]) / float(f_res["eager_ms"]), 2)
            f_res["graph_fusion_speedup"] = round(float(u_res["graph_ms"]) / float(f_res["graph_ms"]), 2)
            entry[f"b{bsz}_unfused"] = u_res
            entry[f"b{bsz}_fused"] = f_res

        entry["telemetry"] = query_gpu_telemetry()
        rows.append(entry)
        b1f = entry["b1_fused"]
        b16f = entry["b16_fused"]
        print(
            f"[{label:6s}] B=1 Eager {entry['b1_unfused']['eager_ms']:.3f}->{b1f['eager_ms']:.3f}ms "
            f"({b1f['eager_fusion_speedup']}x) | Graph {entry['b1_unfused']['graph_ms']:.3f}->{b1f['graph_ms']:.3f}ms "
            f"({b1f['graph_fusion_speedup']}x, {b1f['graph_hw_bw_gbs']:.1f} GB/s = {b1f['read_roofline_util_pct']}% read ceiling) | "
            f"B=16 Graph {b16f['graph_ms']:.3f}ms ({b16f['graph_hw_bw_gbs']:.1f} GB/s = {b16f['read_roofline_util_pct']}%)"
        )
        del unfused, fused
        torch.cuda.empty_cache()

    del flush_src, flush_dst
    torch.cuda.empty_cache()

    out = {
        "hardware_baseline": hw_baseline,
        "read_roofline_gbs": read_ceiling_gbs,
        "fusion_sweep": rows,
    }
    out_path = SYSTEMS_DIR / "results_fusion.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved fusion benchmark results to {out_path}")


if __name__ == "__main__":
    main()
