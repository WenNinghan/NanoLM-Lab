"""Print summary statistics and transition probes from dynamics/results_matrix.json."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

RESULTS_PATH = Path(__file__).resolve().parent / "results_matrix.json"


def main() -> None:
    d = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    runs = {r["name"]: r for r in d["runs"]}

    print("=== FINAL RESULTS TABLE (5,760 blocks = 1,474,560 tokens/domain) ===")
    for r in d["runs"]:
        fr, fe = r["final_raw"], r["final_ema"]
        print(
            f"{r['name']:24s} | RAW: gen={fr['gen_loss']:.5f} ({fr['gen_bpb']:.5f} bpb), "
            f"tgt={fr['tgt_loss']:.5f} ({fr['tgt_bpb']:.5f} bpb) | "
            f"EMA: gen={fe['gen_loss']:.5f}, tgt={fe['tgt_loss']:.5f}"
        )

    uni_tgt = [runs[f"uniform_wsd_s{s}"]["final_raw"]["tgt_loss"] for s in (42, 137, 2026)]
    uni_gen = [runs[f"uniform_wsd_s{s}"]["final_raw"]["gen_loss"] for s in (42, 137, 2026)]
    print(
        f"\nUniform+WSD 3-seed: gen={statistics.mean(uni_gen):.5f} +/- {statistics.stdev(uni_gen):.5f} | "
        f"tgt={statistics.mean(uni_tgt):.5f} +/- {statistics.stdev(uni_tgt):.5f}"
    )

    tl_tgt = [runs[f"target_last_wsd_s{s}"]["final_raw"]["tgt_loss"] for s in (42, 137)]
    tl_gen = [runs[f"target_last_wsd_s{s}"]["final_raw"]["gen_loss"] for s in (42, 137)]
    print(
        f"TargetLast+WSD 2-seed: gen={statistics.mean(tl_gen):.5f} "
        f"(diff {statistics.mean(tl_gen) - statistics.mean(uni_gen):+.5f}) | "
        f"tgt={statistics.mean(tl_tgt):.5f} "
        f"(diff {statistics.mean(tl_tgt) - statistics.mean(uni_tgt):+.5f})"
    )

    print("\n=== PROBES AROUND SWITCH STEP 800 ===")
    for name in ("uniform_wsd_s42", "target_last_wsd_s42", "target_last_const_s42"):
        print(f"\n-- {name} --")
        for p in runs[name]["probe_trajectory"]:
            if 780 <= p["step"] <= 840 or p["step"] in (200, 600, 900, 1000):
                print(
                    f"step={p['step']:4d} lr={p['lr']:.2e} train={p['train_loss']:.4f} "
                    f"grad={p['grad_norm']:.4f} w_norm={p['trunk_weight_norm']:.2f} "
                    f"rel_upd={p['rel_update_norm']:.6f} v_rms={p['adam_v_rms']:.2e} "
                    f"v_sqrt={p['adam_v_sqrt_mean']:.2e} ent={p['attn_entropy']:.4f}"
                )


if __name__ == "__main__":
    main()
