"""Follow-up KV Cache scaling at batch_size=16 on NanoLM-17M.

Tests whether increasing batch size from 1 to 16 raises per-step GPU compute above
the ~7.5 ms Python/WDDM kernel dispatch floor, exposing the O(T^2) -> O(T) KV Cache speedup.
Uses bidirectional warmup and 5-trial median timing to eliminate cold-start jitter.
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

import torch

from nanolm.config import ModelConfig
from nanolm.model import KVCache, NanoLM

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SYSTEMS_DIR = PROJECT_ROOT / "systems"


@torch.no_grad()
def main(trials: int = 5) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for followup_kv_b16.py")
    device = torch.device("cuda", 0)
    cfg = ModelConfig(vocab_size=8192, d_model=384, n_layer=8, n_head=6, d_ff=1024, max_seq_len=1024)
    model = NanoLM(cfg).to(device=device, dtype=torch.bfloat16).eval()

    bsz = 16
    gen_steps = 64
    warmup_steps = 8
    prompt_lengths = [64, 192, 448, 960]  # final lengths: 128, 256, 512, 1024
    rows: list[dict[str, float | int]] = []

    # Global CUDA/kernel/clock warmup before timing the first context length
    init_prompt = torch.randint(0, cfg.vocab_size, (bsz, 64), device=device, dtype=torch.int64)
    init_cache = KVCache(bsz, cfg.n_layer, cfg.n_head, cfg.max_seq_len, cfg.head_dim, torch.bfloat16, device)
    for _ in range(2):
        _lg, _ = model(init_prompt)
        _lg, _ = model(init_prompt, kv_cache=init_cache, start_pos=0)
        _tok = _lg[:, -1, :].argmax(dim=-1, keepdim=True)
        for s in range(1, 8):
            _lg, _ = model(_tok, kv_cache=init_cache, start_pos=64 + s - 1)
        init_cache.reset()
    torch.cuda.synchronize()
    del init_prompt, init_cache

    print(f"=== Follow-up: KV Cache vs Full Recompute at batch_size={bsz}, bf16 ({trials}-trial median) ===")
    for p_len in prompt_lengths:
        prompt = torch.randint(0, cfg.vocab_size, (bsz, p_len), device=device, dtype=torch.int64)

        # Bidirectional warmup: warm up BOTH Full Recomputation and KV Cache code paths
        seq_w = prompt.clone()
        for _ in range(warmup_steps):
            lg, _ = model(seq_w)
            nxt = lg[:, -1, :].argmax(dim=-1, keepdim=True)
            seq_w = torch.cat([seq_w, nxt], dim=1)
        cache_w = KVCache(bsz, cfg.n_layer, cfg.n_head, cfg.max_seq_len, cfg.head_dim, torch.bfloat16, device)
        lg, _ = model(prompt, kv_cache=cache_w, start_pos=0)
        tok = lg[:, -1, :].argmax(dim=-1, keepdim=True)
        for s in range(1, warmup_steps):
            lg, _ = model(tok, kv_cache=cache_w, start_pos=p_len + s - 1)
            tok = lg[:, -1, :].argmax(dim=-1, keepdim=True)
        torch.cuda.synchronize()
        del cache_w, seq_w

        full_times_ms: list[float] = []
        kv_times_ms: list[float] = []
        full_peak_bytes = 0
        kv_peak_bytes = 0

        for _trial in range(trials):
            # Full Recomputation (no KV cache)
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            seq = prompt.clone()
            for _ in range(gen_steps):
                lg, _ = model(seq)
                nxt = lg[:, -1, :].argmax(dim=-1, keepdim=True)
                seq = torch.cat([seq, nxt], dim=1)
            torch.cuda.synchronize()
            full_times_ms.append((time.perf_counter() - t0) * 1000.0)
            full_peak_bytes = max(full_peak_bytes, int(torch.cuda.max_memory_allocated(device)))
            del seq

            # Eager KV Cache
            torch.cuda.reset_peak_memory_stats(device)
            cache = KVCache(bsz, cfg.n_layer, cfg.n_head, cfg.max_seq_len, cfg.head_dim, torch.bfloat16, device)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            lg, _ = model(prompt, kv_cache=cache, start_pos=0)
            tok = lg[:, -1, :].argmax(dim=-1, keepdim=True)
            for s in range(1, gen_steps):
                lg, _ = model(tok, kv_cache=cache, start_pos=p_len + s - 1)
                tok = lg[:, -1, :].argmax(dim=-1, keepdim=True)
            torch.cuda.synchronize()
            kv_times_ms.append((time.perf_counter() - t1) * 1000.0)
            kv_peak_bytes = max(kv_peak_bytes, int(torch.cuda.max_memory_allocated(device)))
            del cache

        full_ms = float(statistics.median(full_times_ms))
        kv_ms = float(statistics.median(kv_times_ms))
        speedup = full_ms / kv_ms
        row = {
            "batch_size": bsz,
            "prompt_len": p_len,
            "total_len": p_len + gen_steps,
            "gen_tokens": gen_steps,
            "trials": trials,
            "full_recompute_total_ms": round(full_ms, 2),
            "full_recompute_ms_per_step": round(full_ms / gen_steps, 3),
            "full_tok_s": round((bsz * gen_steps) / (full_ms * 1e-3), 1),
            "kv_cache_total_ms": round(kv_ms, 2),
            "kv_cache_ms_per_step": round(kv_ms / gen_steps, 3),
            "kv_tok_s": round((bsz * gen_steps) / (kv_ms * 1e-3), 1),
            "speedup": round(speedup, 2),
            "full_peak_vram_mib": round(full_peak_bytes / (1024 ** 2), 2),
            "kv_peak_vram_mib": round(kv_peak_bytes / (1024 ** 2), 2),
            "full_peak_vram_mb": round(full_peak_bytes / 1e6, 2),
            "kv_peak_vram_mb": round(kv_peak_bytes / 1e6, 2),
        }
        rows.append(row)
        print(
            f"[total_len={p_len + gen_steps:4d}] Full={row['full_recompute_ms_per_step']:6.2f} ms/step ({row['full_tok_s']:7.1f} tok/s) | "
            f"KV={row['kv_cache_ms_per_step']:5.2f} ms/step ({row['kv_tok_s']:7.1f} tok/s) | Speedup={speedup:5.2f}x"
        )
        torch.cuda.empty_cache()

    out_path = SYSTEMS_DIR / "results_kv_b16.json"
    out_path.write_text(json.dumps({"batch_size": bsz, "trials": trials, "results": rows}, indent=2), encoding="utf-8")
    print(f"Saved B=16 KV scaling results to {out_path}")


if __name__ == "__main__":
    main()
