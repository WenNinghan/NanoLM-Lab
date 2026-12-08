"""Task B Phase B2: Three-layer diagnostic follow-up experiments.

Preserves the exact same token multiset SHA-256 (`34585faa1fe9a88b...`) as Phase B1.
Tracks BOTH `ema_800` ([800..1000], decay=0.99) and `ema_late_950` ([950..1000], decay=0.95)
across 3 diagnostic runs:
1. `target_last_const_s137`       (2nd seed confirmation + late EMA test)
2. `target_last_delayed_wsd_s42`  (LR kept at 6e-4 through [800..920), decay [920..1000])
3. `target_blend_wsd_s42`         (same multiset: upsample Target 12.5% -> 50% at step 800)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from data.dataset import ExactMultisetSchedule, MemmapShardDataset
from dynamics.run_matrix import (
    BLOCKS_PER_STEP,
    DATA_DIR,
    DATA_SEED,
    DYNAMICS_DIR,
    GRAD_ACCUM,
    MICRO_BATCH,
    MIN_LR,
    N_GENERAL_BLOCKS,
    N_TARGET_BLOCKS,
    PEAK_LR,
    TOTAL_STEPS,
    VAL_FINAL_BLOCKS,
    VAL_TRAJ_STEPS,
    WARMUP_STEPS,
    build_probe_batch,
    multiset_fingerprint,
    should_log_probe,
)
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

RESULTS_B2_PATH = DYNAMICS_DIR / "results_phase_b2.json"

B2_SPECS = [
    {
        "name": "target_last_const_s137",
        "mode": "target_last",
        "schedule": "constant",
        "decay_start_step": 800,
        "seed": 137,
    },
    {
        "name": "target_last_delayed_wsd_s42",
        "mode": "target_last",
        "schedule": "wsd",
        "decay_start_step": 920,
        "seed": 42,
    },
    {
        "name": "target_blend_wsd_s42",
        "mode": "target_blend",
        "schedule": "wsd",
        "decay_start_step": 800,
        "seed": 42,
    },
]


def run_b2_experiment(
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
    decay_start_step = int(spec["decay_start_step"])
    seed = int(spec["seed"])

    print(f"\n{'=' * 72}")
    print(f"Starting Phase B2 Run: {name} (mode={mode}, schedule={sched_type}, decay_start={decay_start_step}, seed={seed})")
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

    model = NanoLM(cfg).to(device)
    optimizer = build_adamw_optimizer(model, lr=PEAK_LR, weight_decay=0.1, betas=(0.9, 0.95))
    ema_800 = ExponentialMovingAverage(model, decay=0.99)
    ema_950 = ExponentialMovingAverage(model, decay=0.95)

    val_trajectory: list[dict[str, object]] = []
    probe_trajectory: list[dict[str, object]] = []

    g0 = evaluate_shard(model, gen_val_ds, batch_size=32, device=device, max_blocks=2048, bytes_per_token=gen_bpt)
    t0_val = evaluate_shard(model, tgt_val_ds, batch_size=32, device=device, max_blocks=2048, bytes_per_token=tgt_bpt)
    val_trajectory.append({
        "step": 0,
        "gen_loss": round(g0["loss"], 5),
        "gen_bpb": round(g0["bpb"], 5),
        "tgt_loss": round(t0_val["loss"], 5),
        "tgt_bpb": round(t0_val["bpb"], 5),
    })

    traj_steps = set(VAL_TRAJ_STEPS) | {920}
    cursor = 0
    total_tokens = 0
    eval_wall_s = 0.0
    probe_wall_s = 0.0
    torch.cuda.synchronize()
    wall_start = time.perf_counter()

    for step in range(TOTAL_STEPS):
        cur_step = step + 1
        if step == 800:
            ema_800.reset_from(model)
            ema_800.active = True
        if step == 950:
            ema_950.reset_from(model)
            ema_950.active = True

        lr = get_lr(
            step=step,
            total_steps=TOTAL_STEPS,
            warmup_steps=WARMUP_STEPS,
            peak_lr=PEAK_LR,
            min_lr=MIN_LR,
            schedule_type=sched_type,
            decay_start_step=decay_start_step,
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

        log_probe = should_log_probe(cur_step) or (910 <= cur_step <= 960 and cur_step % 10 == 0)
        prev_snap = None
        if log_probe:
            torch.cuda.synchronize()
            t_p0 = time.perf_counter()
            prev_snap = snapshot_trunk(model)
            torch.cuda.synchronize()
            probe_wall_s += time.perf_counter() - t_p0

        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        optimizer.step()
        if ema_800.active:
            ema_800.update(model)
        if ema_950.active:
            ema_950.update(model)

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

        if cur_step in traj_steps:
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

    final_raw_gen = evaluate_shard(model, gen_val_ds, batch_size=32, device=device, max_blocks=VAL_FINAL_BLOCKS, bytes_per_token=gen_bpt)
    final_raw_tgt = evaluate_shard(model, tgt_val_ds, batch_size=32, device=device, max_blocks=VAL_FINAL_BLOCKS, bytes_per_token=tgt_bpt)

    with ema_800.apply_shadow(model):
        final_ema800_gen = evaluate_shard(model, gen_val_ds, batch_size=32, device=device, max_blocks=VAL_FINAL_BLOCKS, bytes_per_token=gen_bpt)
        final_ema800_tgt = evaluate_shard(model, tgt_val_ds, batch_size=32, device=device, max_blocks=VAL_FINAL_BLOCKS, bytes_per_token=tgt_bpt)

    with ema_950.apply_shadow(model):
        final_ema950_gen = evaluate_shard(model, gen_val_ds, batch_size=32, device=device, max_blocks=VAL_FINAL_BLOCKS, bytes_per_token=gen_bpt)
        final_ema950_tgt = evaluate_shard(model, tgt_val_ds, batch_size=32, device=device, max_blocks=VAL_FINAL_BLOCKS, bytes_per_token=tgt_bpt)

    del model, optimizer, ema_800, ema_950
    torch.cuda.empty_cache()

    def pack(g_res: dict[str, float], t_res: dict[str, float]) -> dict[str, float]:
        return {
            "gen_loss": round(g_res["loss"], 5),
            "gen_bpb": round(g_res["bpb"], 5),
            "gen_ppl": round(g_res["ppl"], 2),
            "tgt_loss": round(t_res["loss"], 5),
            "tgt_bpb": round(t_res["bpb"], 5),
            "tgt_ppl": round(t_res["ppl"], 2),
        }

    result = {
        "name": name,
        "mode": mode,
        "schedule": sched_type,
        "decay_start_step": decay_start_step,
        "seed": seed,
        "multiset_sha256": fp,
        "wall_seconds": round(train_wall_s, 2),
        "train_wall_seconds": round(train_wall_s, 2),
        "eval_wall_seconds": round(eval_wall_s, 2),
        "probe_wall_seconds": round(probe_wall_s, 2),
        "total_wall_seconds": round(total_wall_s, 2),
        "tokens_per_sec": round(total_tokens / train_wall_s, 1),
        "final_raw": pack(final_raw_gen, final_raw_tgt),
        "final_ema_800": pack(final_ema800_gen, final_ema800_tgt),
        "final_ema_950": pack(final_ema950_gen, final_ema950_tgt),
        "val_trajectory": val_trajectory,
        "probe_trajectory": probe_trajectory,
    }
    print(
        f"  DONE {name} in {train_wall_s:.1f}s train / {total_wall_s:.1f}s total ({total_tokens / train_wall_s:,.0f} tok/s) | "
        f"RAW(gen={result['final_raw']['gen_loss']:.4f}, tgt={result['final_raw']['tgt_loss']:.4f}) | "
        f"EMA800(gen={result['final_ema_800']['gen_loss']:.4f}, tgt={result['final_ema_800']['tgt_loss']:.4f}) | "
        f"EMA950(gen={result['final_ema_950']['gen_loss']:.4f}, tgt={result['final_ema_950']['tgt_loss']:.4f})"
    )
    return result


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for run_phase_b2.py")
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

    ref_fp = multiset_fingerprint(
        ExactMultisetSchedule(
            len(gen_train_ds), len(tgt_train_ds), N_GENERAL_BLOCKS, N_TARGET_BLOCKS, "uniform", DATA_SEED, 42
        ).all_ordered_blocks()
    )
    blend_fp = multiset_fingerprint(
        ExactMultisetSchedule(
            len(gen_train_ds), len(tgt_train_ds), N_GENERAL_BLOCKS, N_TARGET_BLOCKS, "target_blend", DATA_SEED, 42
        ).all_ordered_blocks()
    )
    assert blend_fp == ref_fp, "target_blend failed multiset invariance!"
    print(f"[verified] Phase B2 multiset SHA-256 matches Phase B1: {ref_fp[:16]}...")

    probe_idx = build_probe_batch(gen_val_ds, tgt_val_ds, device)

    DYNAMICS_DIR.mkdir(parents=True, exist_ok=True)
    if RESULTS_B2_PATH.exists():
        saved = json.loads(RESULTS_B2_PATH.read_text(encoding="utf-8"))
        runs_by_name = {r["name"]: r for r in saved.get("runs", [])}
    else:
        runs_by_name = {}

    for spec in B2_SPECS:
        if spec["name"] in runs_by_name:
            print(f"[skip] Already completed: {spec['name']}")
            continue
        res = run_b2_experiment(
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
        ordered = [runs_by_name[s["name"]] for s in B2_SPECS if s["name"] in runs_by_name]
        payload = {"multiset_sha256": ref_fp, "runs": ordered}
        RESULTS_B2_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"  [checkpointed] Saved {len(ordered)}/{len(B2_SPECS)} B2 runs to {RESULTS_B2_PATH}")


if __name__ == "__main__":
    main()
