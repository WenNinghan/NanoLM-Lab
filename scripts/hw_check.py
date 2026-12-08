"""Empirical GPU roofline baseline for RTX 4050 Laptop (bf16 GEMM + Read-Only & Copy DRAM BW + Telemetry)."""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
from pathlib import Path

import torch


def query_gpu_telemetry() -> dict[str, float | int | str]:
    """Query live GPU graphics/memory clocks, power draw, and temperature via nvidia-smi."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=clocks.current.graphics,clocks.current.memory,power.draw,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=5,
            text=True,
        ).strip()
        first = out.splitlines()[0].split(",")
        if len(first) >= 4:
            return {
                "sm_clock_mhz": int(float(first[0].strip())),
                "mem_clock_mhz": int(float(first[1].strip())),
                "power_draw_w": round(float(first[2].strip()), 2),
                "temp_c": int(float(first[3].strip())),
            }
    except Exception:
        pass
    return {}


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
    parser = argparse.ArgumentParser(description="Measure GPU bf16 GEMM and read-only / copy DRAM roofline.")
    parser.add_argument("--gemm-n", type=int, default=4096, help="Square GEMM size (default: 4096)")
    parser.add_argument("--buffer-mib", type=int, default=256, help="Streaming buffer size in MiB (default: 256)")
    parser.add_argument("--iters", type=int, default=150, help="Timed iterations per benchmark (default: 150)")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for hw_check.py, but torch.cuda.is_available() is False.")

    device = torch.device("cuda", 0)
    props = torch.cuda.get_device_properties(device)
    l2_bytes = int(getattr(props, "L2_cache_size", 0))
    bf16_supported = bool(torch.cuda.is_bf16_supported())

    # 1. Sustained bf16 GEMM benchmark (compute ceiling)
    n = args.gemm_n
    a_gemm = torch.randn((n, n), device=device, dtype=torch.bfloat16)
    b_gemm = torch.randn((n, n), device=device, dtype=torch.bfloat16)
    gemm_ms = benchmark_cuda_op(lambda: torch.matmul(a_gemm, b_gemm), warmup=40, iters=args.iters)
    gemm_telemetry = query_gpu_telemetry()
    gemm_median_ms = statistics.median(gemm_ms)
    gemm_flops = 2.0 * (n ** 3)
    sustained_bf16_tflops = gemm_flops / (gemm_median_ms * 1e-3) / 1e12

    del a_gemm, b_gemm
    torch.cuda.empty_cache()

    # 2. Sustained DRAM Read+Write Copy bandwidth (256 MiB > 10x L2)
    buf_bytes = args.buffer_mib * 1024 * 1024
    num_elems = buf_bytes // 2  # bf16 = 2 bytes
    src = torch.randn(num_elems, device=device, dtype=torch.bfloat16)
    dst = torch.empty_like(src)
    copy_ms = benchmark_cuda_op(lambda: dst.copy_(src), warmup=40, iters=args.iters)
    copy_median_ms = statistics.median(copy_ms)
    copy_bw_gbs = (2.0 * buf_bytes) / (copy_median_ms * 1e-3) / 1e9

    del dst
    torch.cuda.empty_cache()

    # 3. Sustained DRAM Read-Only Streaming bandwidth (true decode ceiling: reads weights/KV with negligible writes)
    # Use fp32/bf16 reduction (torch.sum) over 256 MiB (> 10x L2) to avoid GDDR6 read/write bus turnaround penalty.
    read_ms = benchmark_cuda_op(lambda: torch.sum(src, dtype=torch.float32), warmup=40, iters=args.iters)
    mem_telemetry = query_gpu_telemetry()
    read_median_ms = statistics.median(read_ms)
    read_bw_gbs = buf_bytes / (read_median_ms * 1e-3) / 1e9

    copy_ridge = (sustained_bf16_tflops * 1e12) / (copy_bw_gbs * 1e9)
    read_ridge = (sustained_bf16_tflops * 1e12) / (read_bw_gbs * 1e9)

    baseline = {
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "device_name": props.name,
        "compute_capability": f"{props.major}.{props.minor}",
        "sm_count": int(props.multi_processor_count),
        "total_vram_gb": round(props.total_memory / (1024 ** 3), 3),
        "l2_cache_bytes": l2_bytes,
        "l2_cache_mib": round(l2_bytes / (1024 ** 2), 3),
        "l2_cache_mb": round(l2_bytes / 1e6, 3),
        "bf16_supported": bf16_supported,
        "gemm_shape": [n, n],
        "gemm_median_ms": round(gemm_median_ms, 4),
        "sustained_bf16_tflops": round(sustained_bf16_tflops, 3),
        "copy_buffer_bytes": buf_bytes,
        "copy_buffer_mib": args.buffer_mib,
        "copy_buffer_mb": round(buf_bytes / 1e6, 2),
        "copy_median_ms": round(copy_median_ms, 4),
        "empirical_copy_bw_gbs": round(copy_bw_gbs, 2),
        "read_median_ms": round(read_median_ms, 4),
        "empirical_read_bw_gbs": round(read_bw_gbs, 2),
        # Backward-compatible field points to read-only streaming ceiling (relevant to weight-streaming decode)
        "empirical_dram_bw_gbs": round(read_bw_gbs, 2),
        "copy_ridge_point_flops_per_byte": round(copy_ridge, 2),
        "read_ridge_point_flops_per_byte": round(read_ridge, 2),
        "ridge_point_flops_per_byte": round(read_ridge, 2),
        "telemetry_gemm": gemm_telemetry,
        "telemetry_mem": mem_telemetry,
    }

    out_path = Path(__file__).resolve().parent.parent / "docs" / "hardware_baseline.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(baseline, indent=2) + "\n", encoding="utf-8")

    print("=" * 64)
    print("NanoLM-Lab Empirical Hardware Roofline Baseline (Read vs Copy)")
    print("=" * 64)
    for k, v in baseline.items():
        print(f"{k:32s}: {v}")
    print("=" * 64)
    print(f"Saved baseline JSON to: {out_path}")


if __name__ == "__main__":
    main()
