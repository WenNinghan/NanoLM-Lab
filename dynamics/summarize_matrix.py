"""Print summary statistics, exact two-sample t-tests, and probes from Phase B1 & B2 results."""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

DYNAMICS_DIR = Path(__file__).resolve().parent
RESULTS_B1_PATH = DYNAMICS_DIR / "results_matrix.json"
RESULTS_B2_PATH = DYNAMICS_DIR / "results_phase_b2.json"


def _betacf(a: float, b: float, x: float) -> float:
    """Lentz continued fraction for regularized incomplete beta I_x(a, b)."""
    max_iter = 200
    eps = 3.0e-12
    fpmin = 1.0e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def regularized_incomplete_beta(x: float, a: float, b: float) -> float:
    """Compute regularized incomplete beta function I_x(a, b) for x in [0, 1]."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_two_sided_p(t_stat: float, df: float) -> float:
    """Exact two-sided Student-t p-value for statistic t_stat and degrees of freedom df > 0."""
    if df <= 0.0:
        raise ValueError(f"df must be positive, got {df}")
    if math.isnan(t_stat):
        raise ValueError("t_stat cannot be NaN")
    x = df / (df + t_stat * t_stat)
    return float(regularized_incomplete_beta(x, 0.5 * df, 0.5))


def two_sample_t_test(
    sample_a: list[float],
    sample_b: list[float],
    equal_var: bool = True,
) -> dict[str, float]:
    """Compute pooled (or Welch) two-sample t-test, supporting n_a=1 vs n_b>=2 (pooled)."""
    na, nb = len(sample_a), len(sample_b)
    if na < 1 or nb < 1 or (na + nb) < 3:
        raise ValueError(f"Need at least 3 total observations, got n_a={na}, n_b={nb}")
    mean_a = statistics.mean(sample_a)
    mean_b = statistics.mean(sample_b)
    diff = mean_a - mean_b

    if equal_var or na == 1 or nb == 1:
        ss_a = sum((v - mean_a) ** 2 for v in sample_a)
        ss_b = sum((v - mean_b) ** 2 for v in sample_b)
        df = float(na + nb - 2)
        s2_pool = (ss_a + ss_b) / df
        se = math.sqrt(s2_pool * (1.0 / na + 1.0 / nb))
    else:
        va = statistics.variance(sample_a)
        vb = statistics.variance(sample_b)
        se2 = va / na + vb / nb
        se = math.sqrt(se2)
        denom = (va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1)
        df = (se2 ** 2) / denom if denom > 0 else float(na + nb - 2)

    t_stat = diff / se if se > 0 else (math.copysign(math.inf, diff) if diff != 0 else 0.0)
    p_val = 0.0 if math.isinf(t_stat) else student_t_two_sided_p(t_stat, df)
    return {
        "diff": diff,
        "se": se,
        "t_stat": t_stat,
        "df": df,
        "p_value": p_val,
    }


def main() -> None:
    d1 = json.loads(RESULTS_B1_PATH.read_text(encoding="utf-8"))
    b1_runs = d1["runs"]
    b2_runs = []
    if RESULTS_B2_PATH.exists():
        d2 = json.loads(RESULTS_B2_PATH.read_text(encoding="utf-8"))
        b2_runs = d2.get("runs", [])

    all_runs = b1_runs + b2_runs
    runs = {r["name"]: r for r in all_runs}

    print("=== PHASE B1 FINAL RESULTS (5,760 blocks = 1,474,560 tokens/domain) ===")
    for r in b1_runs:
        fr, fe = r["final_raw"], r["final_ema"]
        print(
            f"{r['name']:28s} | RAW: gen={fr['gen_loss']:.5f} ({fr['gen_bpb']:.5f} bpb), "
            f"tgt={fr['tgt_loss']:.5f} ({fr['tgt_bpb']:.5f} bpb) | "
            f"EMA800: gen={fe['gen_loss']:.5f}, tgt={fe['tgt_loss']:.5f}"
        )

    if b2_runs:
        print("\n=== PHASE B2 DIAGNOSTIC RESULTS (5,760 blocks = 1,474,560 tokens/domain) ===")
        for r in b2_runs:
            fr, fe8, fe95 = r["final_raw"], r["final_ema_800"], r["final_ema_950"]
            print(
                f"{r['name']:28s} | RAW: gen={fr['gen_loss']:.5f} ({fr['gen_bpb']:.5f} bpb), "
                f"tgt={fr['tgt_loss']:.5f} ({fr['tgt_bpb']:.5f} bpb) | "
                f"EMA800: tgt={fe8['tgt_loss']:.5f} | EMA950: tgt={fe95['tgt_loss']:.5f}"
            )

    uni_tgt = [runs[f"uniform_wsd_s{s}"]["final_raw"]["tgt_loss"] for s in (42, 137, 2026)]
    uni_gen = [runs[f"uniform_wsd_s{s}"]["final_raw"]["gen_loss"] for s in (42, 137, 2026)]
    tl_wsd_tgt = [runs[f"target_last_wsd_s{s}"]["final_raw"]["tgt_loss"] for s in (42, 137)]
    tl_wsd_gen = [runs[f"target_last_wsd_s{s}"]["final_raw"]["gen_loss"] for s in (42, 137)]

    print(
        f"\nUniform+WSD (n=3):     gen={statistics.mean(uni_gen):.5f} +/- {statistics.stdev(uni_gen):.5f} | "
        f"tgt={statistics.mean(uni_tgt):.5f} +/- {statistics.stdev(uni_tgt):.5f}"
    )
    print(
        f"TargetLast+WSD (n=2):  gen={statistics.mean(tl_wsd_gen):.5f} +/- {statistics.stdev(tl_wsd_gen):.5f} | "
        f"tgt={statistics.mean(tl_wsd_tgt):.5f} +/- {statistics.stdev(tl_wsd_tgt):.5f}"
    )

    tl_const_names = [n for n in ("target_last_const_s42", "target_last_const_s137") if n in runs]
    tl_const_tgt = [runs[n]["final_raw"]["tgt_loss"] for n in tl_const_names]
    tl_const_gen = [runs[n]["final_raw"]["gen_loss"] for n in tl_const_names]
    if len(tl_const_tgt) >= 2:
        print(
            f"TargetLast+Const (n={len(tl_const_tgt)}): gen={statistics.mean(tl_const_gen):.5f} +/- {statistics.stdev(tl_const_gen):.5f} | "
            f"tgt={statistics.mean(tl_const_tgt):.5f} +/- {statistics.stdev(tl_const_tgt):.5f}"
        )

    print("\n=== EXACT TWO-SAMPLE T-TESTS (Val_Target RAW) ===")
    comparisons = [
        ("TargetLast+WSD(n=2) vs Uniform+WSD(n=3) [pooled]", tl_wsd_tgt, uni_tgt, True),
        ("TargetLast+WSD(n=2) vs Uniform+WSD(n=3) [Welch]", tl_wsd_tgt, uni_tgt, False),
    ]
    if len(tl_const_tgt) >= 2:
        comparisons.extend([
            ("TargetLast+Const(n=2) vs TargetLast+WSD(n=2) [pooled]", tl_const_tgt, tl_wsd_tgt, True),
            ("TargetLast+Const(n=2) vs TargetLast+WSD(n=2) [Welch]", tl_const_tgt, tl_wsd_tgt, False),
        ])
    if "target_blend_wsd_s42" in runs:
        blend_tgt = [runs["target_blend_wsd_s42"]["final_raw"]["tgt_loss"]]
        comparisons.append(("TargetBlend(n=1) vs Uniform+WSD(n=3) [pooled]", blend_tgt, uni_tgt, True))
    if "target_last_delayed_wsd_s42" in runs:
        delay_tgt = [runs["target_last_delayed_wsd_s42"]["final_raw"]["tgt_loss"]]
        comparisons.append(("DelayedWSD920(n=1) vs Uniform+WSD(n=3) [pooled]", delay_tgt, uni_tgt, True))
        comparisons.append(("DelayedWSD920(n=1) vs TargetLast+WSD(n=2) [pooled]", delay_tgt, tl_wsd_tgt, True))

    for label, a, b, eq_var in comparisons:
        res = two_sample_t_test(a, b, equal_var=eq_var)
        sig = "p < 0.05" if res["p_value"] < 0.05 else "n.s. (p >= 0.05)"
        print(
            f"  {label:56s}: diff={res['diff']:+.5f}, t({res['df']:.2f})={res['t_stat']:+.3f}, "
            f"p={res['p_value']:.4f} [{sig}]"
        )

    # Honest EMA recovery ratios for Uniform+Const vs 3-seed Uniform+WSD
    uc = runs["uniform_const_s42"]
    tgt_rec = (uc["final_raw"]["tgt_loss"] - uc["final_ema"]["tgt_loss"]) / (
        uc["final_raw"]["tgt_loss"] - statistics.mean(uni_tgt)
    )
    gen_rec = (uc["final_raw"]["gen_loss"] - uc["final_ema"]["gen_loss"]) / (
        uc["final_raw"]["gen_loss"] - statistics.mean(uni_gen)
    )
    print(
        f"\nUniform+Const EMA[800..1000] recovery vs 3-seed Uniform+WSD: "
        f"Val_Target={tgt_rec * 100:.2f}% | Val_General={gen_rec * 100:.2f}%"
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
