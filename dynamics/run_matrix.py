"""Task B Phase B1: 8-run strictly controlled matrix on Two-Distribution Exact Multiset.

Invariants across all 8 runs:
- Model: NanoLM-17M (17,308,032 params, V=8192)
- Data multiset: exact 51,200 general blocks + 12,800 target blocks (T=256, 16,384,000 tokens total),
  selected once by `data_seed=2026`, verified identical across all modes before training.
- Batching: micro_batch=32, grad_accum=2 -> 64 blocks (16,384 tok/step), 1,000 optimizer steps.
- Optimizer: AdamW (peak_lr=6e-4, warmup=60, betas=(0.9, 0.95), wd=0.1 on 2D / 0.0 on 1D, clip=1.0).
- EMA: shadow weights (decay=0.99) active on steps [800..1000] across ALL runs.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections import Counter
from pathlib import Path

import torch

from data.dataset import ExactMultisetSchedule, MemmapShardDataset
from nanolm.config import ModelConfig
from nanolm.model import NanoLM
from nanolm.train import (
    ExponentialMovingAverage,
    build_adamw_optimizer,
    compute_probes,
    evaluate_shard,
    get_lr,
    snapshot_trunk,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"
DYNAMICS_DIR = PROJECT_ROOT / "dynamics"
RESULTS_PATH = DYNAMICS_DIR / "results_matrix.json"

DATA_SEED = 2026
N_GENERAL_BLOCKS = 51_200  # 80% -> 13,107,200 tokens
N_TARGET_BLOCKS = 12_800   # 20% ->  3,276,800 tokens
TOTAL_STEPS = 1000
MICRO_BATCH = 32
GRAD_ACCUM = 2
BLOCKS_PER_STEP = MICRO_BATCH * GRAD_ACCUM  # 64
WARMUP_STEPS = 60
PEAK_LR = 6e-4
MIN_LR = 3e-5
DECAY_START_STEP = 800
EMA_DECAY = 0.99
VAL_TRAJ_STEPS = {0, 200, 400, 600, 750, 800, 820, 850, 900, 950, 1000}
VAL_FINAL_BLOCKS = 5760  # 5760 * 256 = 1,474,560 tokens per domain

RUN_SPECS = [
    {"name": "uniform_wsd_s42", "mode": "uniform", "schedule": "wsd", "seed": 42},
    {"name": "uniform_wsd_s137", "mode": "uniform", "schedule": "wsd", "seed": 137},
    {"name": "uniform_wsd_s2026", "mode": "uniform", "schedule": "wsd", "seed": 2026},
    {"name": "target_last_wsd_s42", "mode": "target_last", "schedule": "wsd", "seed": 42},
    {"name": "target_last_wsd_s137", "mode": "target_last", "schedule": "wsd", "seed": 137},
    {"name": "uniform_const_s42", "mode": "uniform", "schedule": "constant", "seed": 42},
    {"name": "target_last_const_s42", "mode": "target_last", "schedule": "constant", "seed": 42},
    {"name": "target_first_wsd_s42", "mode": "target_first", "schedule": "wsd", "seed": 42},
]


def multiset_fingerprint(blocks: list[tuple[str, int]]) -> str:
    """Order-invariant SHA-256 fingerprint of the sorted block multiset."""
    counts = sorted(Counter(blocks).items())
    payload = json.dumps(counts, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def should_log_probe(step_num: int) -> bool:
    """Log every 20 steps, every 5 steps around transitions, plus immediate post-switch steps."""
    if step_num % 20 == 0:
        return True
    if step_num in (201, 202, 203, 801, 802, 803):
        return True
    if (190 <= step_num <= 230 or 790 <= step_num <= 840) and step_num % 5 == 0:
        return True
    return False


def build_probe_batch(
    gen_val_ds: MemmapShardDataset,
    tgt_val_ds: MemmapShardDataset,
    device: torch.device,
) -> torch.Tensor:
    xs = [gen_val_ds.get_block(i)[0] for i in range(8)] + [
        tgt_val_ds.get_block(i)[0] for i in range(8)
    ]
    return torch.stack(xs, dim=0).to(device)


def run_single_experiment(
    spec: dict,
    cfg: ModelConfig,
    gen_train_ds: MemmapShardDataset,
    tgt_train_ds: MemmapShardDataset,
    gen_val_ds: MemmapShardDataset,
    tgt_val_ds: MemmapShardDataset,
    gen_bpt: float,
    tgt_bpt: float,
    probe_idx: torch.Tensor,
    expected_fp: str,
    device: torch.device,
) -> dict[str, object]:
    name = spec["name"]
    mode = spec["mode"]
    sched_type = spec["schedule"]
    seed = int(spec["seed"])

    print(f"\n{'=' * 72}")
    print(f"Starting Run: {name} (mode={mode}, schedule={sched_type}, seed={seed})")
    print(f"{'=' * 72}")

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    schedule = ExactMultisetSchedule(
        n_general_avail=len(gen_train_ds),
        n_target_avail=len(tgt_train_ds),
        n_general_blocks=N_GENERAL_BLOCKS,
        n_target_blocks=N_TARGET_BLOCKS,
        mode=mode,
        data_seed=DATA_SEED,
        order_seed=seed,
    )
    fp = multiset_fingerprint(schedule.all_ordered_blocks())
    assert fp == expected_fp, f"Multiset fingerprint mismatch for {name}: {fp} != {expected_fp}"
    ordered_blocks = schedule.all_ordered_blocks()
    assert len(ordered_blocks) == TOTAL_STEPS * BLOCKS_PER_STEP

    model = NanoLM(cfg).to(device)
    optimizer = build_adamw_optimizer(model, lr=PEAK_LR, weight_decay=0.1, betas=(0.9, 0.95))
    ema = ExponentialMovingAverage(model, decay=EMA_DECAY)

    val_trajectory: list[dict[str, object]] = []
    probe_trajectory: list[dict[str, object]] = []

    # Step 0 validation
    g0 = evaluate_shard(model, gen_val_ds, batch_size=32, device=device, max_blocks=2048, bytes_per_token=gen_bpt)
    t0_val = evaluate_shard(model, tgt_val_ds, batch_size=32, device=device, max_blocks=2048, bytes_per_token=tgt_bpt)
    val_trajectory.append({
        "step": 0,
        "gen_loss": round(g0["loss"], 5),
        "gen_bpb": round(g0["bpb"], 5),
        "tgt_loss": round(t0_val["loss"], 5),
        "tgt_bpb": round(t0_val["bpb"], 5),
    })

    cursor = 0
    total_tokens = 0
    eval_wall_s = 0.0
    probe_wall_s = 0.0
    torch.cuda.synchronize()
    wall_start = time.perf_counter()

    for step in range(TOTAL_STEPS):
        cur_step = step + 1
        if step == DECAY_START_STEP:
            ema.reset_from(model)
            ema.active = True

        lr = get_lr(
            step=step,
            total_steps=TOTAL_STEPS,
            warmup_steps=WARMUP_STEPS,
            peak_lr=PEAK_LR,
            min_lr=MIN_LR,
            schedule_type=sched_type,
            decay_start_step=DECAY_START_STEP,
        )
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        target_frac = 0.0
        for _acc in range(GRAD_ACCUM):
            chunk = ordered_blocks[cursor : cursor + MICRO_BATCH]
            cursor += MICRO_BATCH
            xs, ys = [], []
            for dom, bid in chunk:
                ds = gen_train_ds if dom == "general" else tgt_train_ds
                x, y = ds.get_block(bid)
                xs.append(x)
                ys.append(y)
                if dom == "target":
                    target_frac += 1.0
            xb = torch.stack(xs, dim=0).to(device, non_blocking=True)
            yb = torch.stack(ys, dim=0).to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _logits, loss = model(xb, yb)
            assert loss is not None
            (loss / float(GRAD_ACCUM)).backward()
            step_loss += float(loss.item()) / float(GRAD_ACCUM)
            total_tokens += yb.numel()
        target_frac /= float(BLOCKS_PER_STEP)

        log_probe = should_log_probe(cur_step)
        prev_snap = None
        if log_probe:
            torch.cuda.synchronize()
            t_p0 = time.perf_counter()
            prev_snap = snapshot_trunk(model)
            torch.cuda.synchronize()
            probe_wall_s += time.perf_counter() - t_p0

        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        optimizer.step()
        if ema.active:
            ema.update(model)

        if log_probe:
            torch.cuda.synchronize()
            t_p1 = time.perf_counter()
            probes = compute_probes(model, optimizer, prev_snap, probe_idx)
            torch.cuda.synchronize()
            probe_wall_s += time.perf_counter() - t_p1
            probe_trajectory.append({
                "step": cur_step,
                "lr": round(lr, 7),
                "train_loss": round(step_loss, 5),
                "grad_norm": round(grad_norm, 5),
                "target_frac": round(target_frac, 4),
                **probes,
            })

        if cur_step in VAL_TRAJ_STEPS:
            torch.cuda.synchronize()
            t_ev = time.perf_counter()
            gv = evaluate_shard(model, gen_val_ds, batch_size=32, device=device, max_blocks=2048, bytes_per_token=gen_bpt)
            tv = evaluate_shard(model, tgt_val_ds, batch_size=32, device=device, max_blocks=2048, bytes_per_token=tgt_bpt)
            torch.cuda.synchronize()
            eval_wall_s += time.perf_counter() - t_ev
            val_trajectory.append({
                "step": cur_step,
                "gen_loss": round(gv["loss"], 5),
                "gen_bpb": round(gv["bpb"], 5),
                "tgt_loss": round(tv["loss"], 5),
                "tgt_bpb": round(tv["bpb"], 5),
            })
            print(
                f"  [step {cur_step:4d} | lr={lr:.2e} | tgt%={target_frac*100:4.0f}] "
                f"gen_val={gv['loss']:.4f} | tgt_val={tv['loss']:.4f}"
            )

    torch.cuda.synchronize()
    total_wall_s = time.perf_counter() - wall_start
    train_wall_s = max(total_wall_s - eval_wall_s - probe_wall_s, 1e-6)

    # High-precision final evaluation (raw vs EMA) on 5,760 blocks = 1,474,560 tokens per domain
    final_raw_gen = evaluate_shard(
        model, gen_val_ds, batch_size=32, device=device, max_blocks=VAL_FINAL_BLOCKS, bytes_per_token=gen_bpt
    )
    final_raw_tgt = evaluate_shard(
        model, tgt_val_ds, batch_size=32, device=device, max_blocks=VAL_FINAL_BLOCKS, bytes_per_token=tgt_bpt
    )
    with ema.apply_shadow(model):
        final_ema_gen = evaluate_shard(
            model, gen_val_ds, batch_size=32, device=device, max_blocks=VAL_FINAL_BLOCKS, bytes_per_token=gen_bpt
        )
        final_ema_tgt = evaluate_shard(
            model, tgt_val_ds, batch_size=32, device=device, max_blocks=VAL_FINAL_BLOCKS, bytes_per_token=tgt_bpt
        )

    del model, optimizer, ema
    torch.cuda.empty_cache()

    result = {
        "name": name,
        "mode": mode,
        "schedule": sched_type,
        "seed": seed,
        "multiset_sha256": fp,
        "wall_seconds": round(train_wall_s, 2),
        "train_wall_seconds": round(train_wall_s, 2),
        "eval_wall_seconds": round(eval_wall_s, 2),
        "probe_wall_seconds": round(probe_wall_s, 2),
        "total_wall_seconds": round(total_wall_s, 2),
        "tokens_per_sec": round(total_tokens / train_wall_s, 1),
        "final_raw": {
            "gen_loss": round(final_raw_gen["loss"], 5),
            "gen_bpb": round(final_raw_gen["bpb"], 5),
            "gen_ppl": round(final_raw_gen["ppl"], 2),
            "tgt_loss": round(final_raw_tgt["loss"], 5),
            "tgt_bpb": round(final_raw_tgt["bpb"], 5),
            "tgt_ppl": round(final_raw_tgt["ppl"], 2),
        },
        "final_ema": {
            "gen_loss": round(final_ema_gen["loss"], 5),
            "gen_bpb": round(final_ema_gen["bpb"], 5),
            "gen_ppl": round(final_ema_gen["ppl"], 2),
            "tgt_loss": round(final_ema_tgt["loss"], 5),
            "tgt_bpb": round(final_ema_tgt["bpb"], 5),
            "tgt_ppl": round(final_ema_tgt["ppl"], 2),
        },
        "val_trajectory": val_trajectory,
        "probe_trajectory": probe_trajectory,
    }
    print(
        f"  DONE {name} in {train_wall_s:.1f}s train / {total_wall_s:.1f}s total ({total_tokens / train_wall_s:,.0f} tok/s) | "
        f"RAW(gen={result['final_raw']['gen_loss']:.4f}, tgt={result['final_raw']['tgt_loss']:.4f}) | "
        f"EMA(gen={result['final_ema']['gen_loss']:.4f}, tgt={result['final_ema']['tgt_loss']:.4f})"
    )
    return result


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for run_matrix.py")
    device = torch.device("cuda", 0)
    torch.set_float32_matmul_precision("high")

    meta = json.loads((DATA_DIR / "meta.json").read_text(encoding="utf-8"))
    cfg = ModelConfig(vocab_size=int(meta["actual_vocab_size"]))

    gen_train_ds = MemmapShardDataset(DATA_DIR / "general_train.bin", seq_len=cfg.max_seq_len)
    tgt_train_ds = MemmapShardDataset(DATA_DIR / "target_train.bin", seq_len=cfg.max_seq_len)
    gen_val_ds = MemmapShardDataset(DATA_DIR / "general_val.bin", seq_len=cfg.max_seq_len)
    tgt_val_ds = MemmapShardDataset(DATA_DIR / "target_val.bin", seq_len=cfg.max_seq_len)

    gen_bpt = meta["splits"]["general_val"]["utf8_bytes"] / meta["splits"]["general_val"]["tokens"]
    tgt_bpt = meta["splits"]["target_val"]["utf8_bytes"] / meta["splits"]["target_val"]["tokens"]

    # Verify exact multiset invariance BEFORE launching runs
    ref_fp = multiset_fingerprint(
        ExactMultisetSchedule(
            len(gen_train_ds), len(tgt_train_ds), N_GENERAL_BLOCKS, N_TARGET_BLOCKS, "uniform", DATA_SEED, 42
        ).all_ordered_blocks()
    )
    for m in ("target_last", "target_first"):
        fp_m = multiset_fingerprint(
            ExactMultisetSchedule(
                len(gen_train_ds), len(tgt_train_ds), N_GENERAL_BLOCKS, N_TARGET_BLOCKS, m, DATA_SEED, 42
            ).all_ordered_blocks()
        )
        assert fp_m == ref_fp, f"Schedule invariance check failed for {m}"
    print(f"[verified] Exact multiset SHA-256 across all modes: {ref_fp[:16]}...")

    probe_idx = build_probe_batch(gen_val_ds, tgt_val_ds, device)

    DYNAMICS_DIR.mkdir(parents=True, exist_ok=True)
    if RESULTS_PATH.exists():
        saved = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
        runs_by_name = {r["name"]: r for r in saved.get("runs", [])}
    else:
        runs_by_name = {}

    for spec in RUN_SPECS:
        if spec["name"] in runs_by_name:
            print(f"[skip] Already completed: {spec['name']}")
            continue
        res = run_single_experiment(
            spec=spec,
            cfg=cfg,
            gen_train_ds=gen_train_ds,
            tgt_train_ds=tgt_train_ds,
            gen_val_ds=gen_val_ds,
            tgt_val_ds=tgt_val_ds,
            gen_bpt=gen_bpt,
            tgt_bpt=tgt_bpt,
            probe_idx=probe_idx,
            expected_fp=ref_fp,
            device=device,
        )
        runs_by_name[spec["name"]] = res
        ordered_runs = [runs_by_name[s["name"]] for s in RUN_SPECS if s["name"] in runs_by_name]
        payload = {
            "invariants": {
                "data_seed": DATA_SEED,
                "n_general_blocks": N_GENERAL_BLOCKS,
                "n_target_blocks": N_TARGET_BLOCKS,
                "seq_len": cfg.max_seq_len,
                "total_tokens": (N_GENERAL_BLOCKS + N_TARGET_BLOCKS) * cfg.max_seq_len,
                "total_steps": TOTAL_STEPS,
                "blocks_per_step": BLOCKS_PER_STEP,
                "decay_start_step": DECAY_START_STEP,
                "ema_decay": EMA_DECAY,
                "val_final_blocks": VAL_FINAL_BLOCKS,
                "multiset_sha256": ref_fp,
            },
            "runs": ordered_runs,
        }
        RESULTS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"  [checkpointed] Saved {len(ordered_runs)}/{len(RUN_SPECS)} runs to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
