"""Follow-up KV Cache scaling at batch_size=16 on NanoLM-17M.

Tests whether increasing batch size from 1 to 16 raises per-step GPU compute above
the ~7.5 ms Python/WDDM kernel dispatch floor, exposing the O(T^2) -> O(T) KV Cache speedup.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from nanolm.config import ModelConfig
from nanolm.model import KVCache, NanoLM

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SYSTEMS_DIR = PROJECT_ROOT / "systems"


@torch.no_grad()
def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for followup_kv_b16.py")
    device = torch.device("cuda", 0)
    cfg = ModelConfig(vocab_size=8192, d_model=384, n_layer=8, n_head=6, d_ff=1024, max_seq_len=1024)
    model = NanoLM(cfg).to(device=device, dtype=torch.bfloat16).eval()

    bsz = 16
    gen_steps = 64
    prompt_lengths = [64, 192, 448, 960]  # final lengths: 128, 256, 512, 1024
    rows: list[dict[str, float | int]] = []

    print(f"=== Follow-up: KV Cache vs Full Recompute at batch_size={bsz}, bf16 ===")
    for p_len in prompt_lengths:
        prompt = torch.randint(0, cfg.vocab_size, (bsz, p_len), device=device, dtype=torch.int64)

        # Warmup
        cache_w = KVCache(bsz, cfg.n_layer, cfg.n_head, cfg.max_seq_len, cfg.head_dim, torch.bfloat16, device)
        lg, _ = model(prompt, kv_cache=cache_w, start_pos=0)
        tok = lg[:, -1, :].argmax(dim=-1, keepdim=True)
        _ = model(tok, kv_cache=cache_w, start_pos=p_len)
        torch.cuda.synchronize()
        del cache_w

        # Full Recomputation (no KV cache)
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

        # Eager KV Cache
        torch.cuda.reset_peak_memory_stats(device)
        cache = KVCache(bsz, cfg.n_layer, cfg.n_head, cfg.max_seq_len, cfg.head_dim, torch.bfloat16, device)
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
            "batch_size": bsz,
            "prompt_len": p_len,
            "total_len": p_len + gen_steps,
            "gen_tokens": gen_steps,
            "full_recompute_total_ms": round(full_ms, 2),
            "full_recompute_ms_per_step": round(full_ms / gen_steps, 3),
            "full_tok_s": round((bsz * gen_steps) / (full_ms * 1e-3), 1),
            "kv_cache_total_ms": round(kv_ms, 2),
            "kv_cache_ms_per_step": round(kv_ms / gen_steps, 3),
            "kv_tok_s": round((bsz * gen_steps) / (kv_ms * 1e-3), 1),
            "speedup": round(speedup, 2),
            "full_peak_vram_mb": round(full_peak_mb, 2),
            "kv_peak_vram_mb": round(kv_peak_mb, 2),
        }
        rows.append(row)
        print(
            f"[total_len={p_len+gen_steps:4d}] Full={row['full_recompute_ms_per_step']:6.2f} ms/step ({row['full_tok_s']:7.1f} tok/s) | "
            f"KV={row['kv_cache_ms_per_step']:5.2f} ms/step ({row['kv_tok_s']:7.1f} tok/s) | Speedup={speedup:5.2f}x"
        )
        del cache
        torch.cuda.empty_cache()

    out_path = SYSTEMS_DIR / "results_kv_b16.json"
    out_path.write_text(json.dumps({"batch_size": bsz, "results": rows}, indent=2), encoding="utf-8")
    print(f"Saved B=16 KV scaling results to {out_path}")


if __name__ == "__main__":
    main()
