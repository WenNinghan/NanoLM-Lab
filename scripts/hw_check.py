"""Empirical GPU baseline benchmark for RTX 4050 Laptop (bf16 GEMM + DRAM copy)."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import torch


def benchmark_cuda_op(fn, warmup: int = 50, iters: int = 200) -> list[float]:
    """Run CUDA-event timed iterations and return per-iter elapsed milliseconds."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    timings_ms: list[float] = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        timings_ms.append(start.elapsed_time(end))
    return timings_ms


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for hw_check.py, but torch.cuda.is_available() is False.")

    device = torch.device("cuda", 0)
    props = torch.cuda.get_device_properties(device)
    l2_bytes = int(getattr(props, "L2_cache_size", 0))
    bf16_supported = bool(torch.cuda.is_bf16_supported())

    # 1. Sustained bf16 GEMM benchmark (4096 x 4096)
    n = 4096
    a_gemm = torch.randn((n, n), device=device, dtype=torch.bfloat16)
    b_gemm = torch.randn((n, n), device=device, dtype=torch.bfloat16)
    gemm_ms = benchmark_cuda_op(lambda: torch.matmul(a_gemm, b_gemm), warmup=50, iters=200)
    gemm_median_ms = statistics.median(gemm_ms)
    gemm_flops = 2.0 * (n ** 3)
    sustained_bf16_tflops = gemm_flops / (gemm_median_ms * 1e-3) / 1e12

    del a_gemm, b_gemm
    torch.cuda.empty_cache()

    # 2. Sustained DRAM bandwidth benchmark (128 MB bf16 read+write copy)
    copy_bytes = 128 * 1024 * 1024
    num_elems = copy_bytes // 2  # bf16 = 2 bytes
    src = torch.randn(num_elems, device=device, dtype=torch.bfloat16)
    dst = torch.empty_like(src)
    copy_ms = benchmark_cuda_op(lambda: dst.copy_(src), warmup=50, iters=200)
    copy_median_ms = statistics.median(copy_ms)
    # copy_ reads src (128 MB) and writes dst (128 MB) -> 2 * copy_bytes transferred
    dram_bw_gbs = (2.0 * copy_bytes) / (copy_median_ms * 1e-3) / 1e9

    ridge_point_flops_per_byte = (sustained_bf16_tflops * 1e12) / (dram_bw_gbs * 1e9)

    baseline = {
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "device_name": props.name,
        "compute_capability": f"{props.major}.{props.minor}",
        "sm_count": int(props.multi_processor_count),
        "total_vram_gb": round(props.total_memory / (1024 ** 3), 3),
        "l2_cache_bytes": l2_bytes,
        "l2_cache_mb": round(l2_bytes / (1024 ** 2), 3),
        "bf16_supported": bf16_supported,
        "gemm_shape": [n, n],
        "gemm_median_ms": round(gemm_median_ms, 4),
        "sustained_bf16_tflops": round(sustained_bf16_tflops, 3),
        "copy_buffer_mb": 128,
        "copy_median_ms": round(copy_median_ms, 4),
        "empirical_dram_bw_gbs": round(dram_bw_gbs, 2),
        "ridge_point_flops_per_byte": round(ridge_point_flops_per_byte, 2),
    }

    out_path = Path(__file__).resolve().parent.parent / "docs" / "hardware_baseline.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(baseline, indent=2), encoding="utf-8")

    print("=" * 60)
    print("NanoLM-Lab Empirical Hardware Baseline")
    print("=" * 60)
    for k, v in baseline.items():
        print(f"{k:30s}: {v}")
    print("=" * 60)
    print(f"Saved baseline JSON to: {out_path}")


if __name__ == "__main__":
    main()
