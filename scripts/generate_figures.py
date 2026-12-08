"""Render print-native WRM/JoH-style 600-DPI editorial figures for NanoLM-Lab."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nanolm import editorial_style as es

DOCS_DIR = ROOT / "docs"
SYS_DIR = ROOT / "systems"
DYN_DIR = ROOT / "dynamics"
ASSETS_DIR = ROOT / "assets"


def compute_pareto_frontier(points: dict[str, tuple[float, float]]) -> list[str]:
    """Compute exact non-dominated minimization Pareto frontier ordered by ascending x.

    A point (x_j, y_j) is dominated if there exists (x_i, y_i) with
    x_i <= x_j, y_i <= y_j, and at least one strict inequality.
    """
    ordered = sorted(points.items(), key=lambda kv: (kv[1][0], kv[1][1]))
    frontier: list[str] = []
    best_y = float("inf")
    prev_x: float | None = None
    for label, (x, y) in ordered:
        if y < best_y - 1e-12:
            if prev_x is not None and abs(x - prev_x) <= 1e-12:
                # Same x with strictly smaller y dominates the previous point at that x
                frontier[-1] = label
            else:
                frontier.append(label)
            best_y = y
            prev_x = x
    return frontier


def _mirror_target(mirror_dir: Path | None, name: str) -> Path | None:
    return (mirror_dir / name) if mirror_dir is not None else None


def build_task_a_figure(mirror_dir: Path | None = None) -> None:
    d = json.loads((DOCS_DIR / "task_a_train_results.json").read_text(encoding="utf-8"))
    r2 = d["rung2"]
    hist = d["rung4"]["val_history"]

    es.apply_editorial_rc()
    fig = plt.figure(figsize=(194.0 * es.MM, 84.0 * es.MM))
    ax_a = fig.add_axes([0.072, 0.175, 0.365, 0.690])
    ax_b = fig.add_axes([0.545, 0.175, 0.350, 0.690])

    # (a) Single-batch overfit
    es.style_panel_tinted(ax_a)
    es.add_panel_header(ax_a, "a", r"Single-batch overfit ($8 \times 128$, bf16)", x_title=0.105, y=1.035)
    steps_r2 = r2["checkpoints_steps"]
    losses_r2 = r2["losses"]
    ax_a.plot(steps_r2, losses_r2, "-o", color=es.C_BURGUNDY, lw=1.9, markersize=4.5, label="Loss trajectory")
    ax_a.axhline(0.02, color=es.REF_LINE, ls="--", lw=1.1, label="Pass threshold (0.02)")

    plateau_idx = steps_r2.index(50) if 50 in steps_r2 else min(2, len(steps_r2) - 1)
    plateau_step = steps_r2[plateau_idx]
    plateau_loss = losses_r2[plateau_idx]
    ax_a.annotate(
        f"Unigram plateau (~{plateau_loss:.1f})",
        xy=(plateau_step, plateau_loss),
        xytext=(78, 6.35),
        fontsize=9.0,
        color=es.INK,
        arrowprops={"arrowstyle": "->", "color": es.REF_LINE, "lw": 0.9},
    )
    ax_a.annotate(
        f"Final = {losses_r2[-1]:.4f}",
        xy=(steps_r2[-1], losses_r2[-1]),
        xytext=(142, 1.55),
        fontsize=9.0,
        color=es.C_BURGUNDY,
        arrowprops={"arrowstyle": "->", "color": es.C_BURGUNDY, "lw": 0.9},
    )
    ax_a.set_xlim(-10, 265)
    ax_a.set_ylim(-0.45, 9.65)
    ax_a.set_xlabel("Optimizer step")
    ax_a.set_ylabel("Cross-entropy loss (nats)")
    ax_a.legend(loc="upper right", fontsize=9.0, handlelength=1.5)

    # (b) TinyStories 1,200-step baseline
    es.style_panel_tinted(ax_b)
    es.add_panel_header(ax_b, "b", "TinyStories pretraining (19.66M tok)", x_title=0.115, y=1.035)
    v_steps = [h["step"] for h in hist]
    v_losses = [h.get("val_loss", h.get("loss")) for h in hist]
    t_steps = [h["step"] for h in hist if "train_loss" in h]
    t_losses = [h["train_loss"] for h in hist if "train_loss" in h]
    final_full = d["rung4"]["final_full_val"]
    bpt = final_full["loss"] / (np.log(2.0) * final_full["bpb"])

    ax_b.plot(t_steps, t_losses, "--s", color=es.C_SLATE, lw=1.4, markersize=3.6, label="Train snapshot")
    ax_b.plot(v_steps, v_losses, "-o", color=es.C_TEAL, lw=2.0, markersize=4.2, label="Val loss (524k tok)")
    ax_b.axhline(
        final_full["loss"],
        color=es.C_CHARCOAL,
        ls=":",
        lw=1.1,
        label=f"Full val = {final_full['loss']:.3f} ({final_full['bpb']:.3f} BPB)",
    )
    ax_b.set_xlim(-40, 1250)
    ax_b.set_ylim(1.75, 4.30)
    ax_b.set_xlabel("Optimizer step (16,384 tok/step)")
    ax_b.set_ylabel("Cross-entropy loss (nats)")
    ax_b.legend(loc="upper right", fontsize=9.0, handlelength=1.4)

    ax_b_r = ax_b.twinx()
    es.style_twin_right_axis(ax_b_r, color=es.C_TEAL)
    bpb_lo = 1.75 / (np.log(2.0) * bpt)
    bpb_hi = 4.30 / (np.log(2.0) * bpt)
    ax_b_r.set_ylim(bpb_lo, bpb_hi)
    ax_b_r.set_yticks([0.7, 0.9, 1.1, 1.3, 1.5])
    ax_b_r.set_ylabel("Bits per byte (BPB)", color=es.C_TEAL)

    name = "task_a_pretraining_and_sanity.png"
    es.save_editorial_png(fig, ASSETS_DIR / name, _mirror_target(mirror_dir, name))


def build_inference_figure(mirror_dir: Path | None = None) -> None:
    inf = json.loads((SYS_DIR / "results_inference.json").read_text(encoding="utf-8"))
    b16_kv = json.loads((SYS_DIR / "results_kv_b16.json").read_text(encoding="utf-8"))

    es.apply_editorial_rc()
    fig = plt.figure(figsize=(194.0 * es.MM, 94.0 * es.MM))
    ax_a = fig.add_axes([0.068, 0.165, 0.365, 0.625])
    ax_b = fig.add_axes([0.538, 0.165, 0.365, 0.625])

    # (a) KV Cache speedup at B=1 vs B=16
    es.style_panel_tinted(ax_a)
    es.add_panel_header(ax_a, "a", "KV cache speedup (17.3M, bf16)", x_title=0.108, y=1.035)

    lens_b1 = [r["total_len"] for r in inf["exp1_kv_cache_scaling"]]
    sp_b1 = [r["speedup"] for r in inf["exp1_kv_cache_scaling"]]
    lens_b16 = [r["total_len"] for r in b16_kv["results"]]
    sp_b16 = [r["speedup"] for r in b16_kv["results"]]

    ax_a.plot(lens_b1, sp_b1, "--s", color=es.C_BURGUNDY, lw=1.8, markersize=4.5, label=r"$B=1$ Eager (launch bound)")
    ax_a.plot(lens_b16, sp_b16, "-o", color=es.C_TEAL, lw=2.1, markersize=4.8, label=r"$B=16$ Eager (compute exposed)")
    ax_a.axhline(1.0, color=es.REF_LINE, ls=":", lw=1.0)

    offsets_b16 = [(4, 12), (8, 9), (-12, 10), (-14, 8)]
    for (x, y), (dx, dy) in zip(zip(lens_b16, sp_b16), offsets_b16):
        ax_a.annotate(f"{y:.2f}x", (x, y), textcoords="offset points", xytext=(dx, dy),
                      ha="center", fontsize=9.0, color=es.C_TEAL)
    offsets_b1 = [(0, -14), (0, -14), (0, -14), (0, -14)]
    for (x, y), (dx, dy) in zip(zip(lens_b1, sp_b1), offsets_b1):
        ax_a.annotate(f"{y:.2f}x", (x, y), textcoords="offset points", xytext=(dx, dy),
                      ha="center", fontsize=9.0, color=es.C_BURGUNDY)

    max_sp = max(max(sp_b16), max(sp_b1))
    ax_a.set_xticks(lens_b16)
    ax_a.set_xlim(60, 1100)
    ax_a.set_ylim(-2.4, max(26.5, max_sp * 1.18))
    ax_a.set_xlabel("Total sequence length (prompt + 64 tokens)")
    ax_a.set_ylabel("Speedup (full / KV cache)")
    ax_a.legend(loc="upper left", fontsize=9.0, handlelength=1.5)

    # (b) Overhead -> DRAM BW crossover
    es.style_panel_tinted(ax_b)
    es.add_panel_header(ax_b, "b", r"Decode crossover ($B=1$, L2 = 24 MiB)", x_title=0.108, y=1.035)

    scales = inf["exp2_scale_crossover"]
    x_pos = np.arange(len(scales))
    eager_bw = [s["b1"]["eager_implied_bw_gbs"] for s in scales]
    graph_bw = [s["b1"].get("graph_hw_bw_gbs", s["b1"]["graph_implied_bw_gbs"]) for s in scales]
    eager_ms = [s["b1"]["eager_ms"] for s in scales]
    int8_ms = [s["b1"]["unfused_int8_eager_ms"] for s in scales]
    graph_ms = [s["b1"]["graph_ms"] for s in scales]
    dram_ceil = inf["hardware_baseline"]["empirical_dram_bw_gbs"]

    bar_w = 0.28
    h_b1 = ax_b.bar(x_pos - bar_w / 2, eager_bw, width=bar_w, color=es.C_SLATE, alpha=0.85, label="Eager BW")
    h_b2 = ax_b.bar(x_pos + bar_w / 2, graph_bw, width=bar_w, color=es.C_TEAL, alpha=0.92, label="Graph HW BW")
    h_l0 = ax_b.axhline(dram_ceil, color=es.C_CHARCOAL, ls="--", lw=1.2, label=f"DRAM peak ({dram_ceil:.1f})")

    ax_b.set_xticks(x_pos)
    ax_b.set_xticklabels([f"{s['n_params']/1e6:.1f}M\n({s['weight_mb_bf16']:.0f} MB)" for s in scales])
    ax_b.set_ylim(0, max(148.0, max(graph_bw) * 1.25))
    ax_b.set_ylabel("Hardware bandwidth (GB/s)")
    ax_b.set_xlabel("Model size (bf16 decimal MB)")

    ax_b_r = ax_b.twinx()
    es.style_twin_right_axis(ax_b_r, color=es.C_BLUE)
    (h_l1,) = ax_b_r.plot(x_pos, int8_ms, "--^", color=es.C_BRONZE, lw=1.5, markersize=4.5, label="Unfused INT8 ms")
    (h_l2,) = ax_b_r.plot(x_pos, eager_ms, ":s", color=es.C_BURGUNDY, lw=1.6, markersize=4.2, label="Eager ms/tok")
    (h_l3,) = ax_b_r.plot(x_pos, graph_ms, "-o", color=es.C_BLUE, lw=1.9, markersize=4.5, label="Graph ms/tok")
    ax_b_r.set_ylim(0, max(26.0, max(int8_ms) * 1.15))
    ax_b_r.set_ylabel("Decode latency (ms/tok)", color=es.C_BLUE)

    # Frameless 3-col figure legend cleanly above panel (b) header
    handles = [h_b1, h_b2, h_l0, h_l3, h_l2, h_l1]
    labels = [h.get_label() for h in handles]
    fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(0.945, 0.995),
               ncol=3, fontsize=9.0, columnspacing=0.9, handlelength=1.4, frameon=False)

    name = "inference_kv_cache_and_roofline.png"
    es.save_editorial_png(fig, ASSETS_DIR / name, _mirror_target(mirror_dir, name))


def build_task_b_trajectories(mirror_dir: Path | None = None) -> None:
    b1 = json.loads((DYN_DIR / "results_matrix.json").read_text(encoding="utf-8"))
    b2 = json.loads((DYN_DIR / "results_phase_b2.json").read_text(encoding="utf-8"))
    runs = {r["name"]: r for r in (b1["runs"] + b2["runs"])}

    es.apply_editorial_rc()
    fig = plt.figure(figsize=(194.0 * es.MM, 94.0 * es.MM))
    ax_a = fig.add_axes([0.070, 0.145, 0.405, 0.640])
    ax_b = fig.add_axes([0.560, 0.145, 0.405, 0.640])

    uni_runs = [runs[f"uniform_wsd_s{s}"] for s in (42, 137, 2026)]
    steps = [pt["step"] for pt in uni_runs[0]["val_trajectory"]]
    uni_tgt = np.array([[pt["tgt_loss"] for pt in r["val_trajectory"]] for r in uni_runs])
    uni_gen = np.array([[pt["gen_loss"] for pt in r["val_trajectory"]] for r in uni_runs])

    curve_specs = [
        ("target_last_wsd_s42", "Target-Last + WSD(800)", es.C_BURGUNDY, "-", "o"),
        ("target_last_const_s42", "Target-Last + Const", es.C_BRONZE, "--", "s"),
        ("target_last_delayed_wsd_s42", "Target-Last + DelayWSD(920)", es.C_PLUM, "-.", "^"),
        ("target_blend_wsd_s42", "Target-Blend (12.5->50%) + WSD", es.C_TEAL, "-", "D"),
        ("target_first_wsd_s42", "Target-First + WSD", es.C_BLUE, ":", "v"),
    ]

    legend_handles = []
    for ax, mat, key, tag, title, ylim, tx_pos in [
        (ax_a, uni_tgt, "tgt_loss", "a", "Target domain (TinyStories)", (2.25, 6.35), (780, 2.40)),
        (ax_b, uni_gen, "gen_loss", "b", "General domain (FineWeb-Edu)", (4.10, 8.35), (780, 7.35)),
    ]:
        es.style_panel_tinted(ax)
        es.add_panel_header(ax, tag, title, x_title=0.095, y=1.035)
        (h_u,) = ax.plot(steps, mat.mean(axis=0), lw=2.1, color=es.C_CHARCOAL, label="Uniform + WSD (3-seed)")
        ax.fill_between(steps, mat.min(axis=0), mat.max(axis=0), color=es.GAP_SHADE, alpha=0.75)
        if tag == "a":
            legend_handles.append(h_u)
        for rname, label, color, ls, mk in curve_specs:
            traj = runs[rname]["val_trajectory"]
            xs = [pt["step"] for pt in traj]
            ys = [pt[key] for pt in traj]
            (h_c,) = ax.plot(xs, ys, ls=ls, marker=mk, markersize=3.8, lw=1.8, color=color, label=label)
            if tag == "a":
                legend_handles.append(h_c)
        ax.axvline(800, color=es.REF_LINE, ls=":", lw=1.1)
        ax.text(tx_pos[0], tx_pos[1], r"$t_{\mathrm{switch}}=800$", fontsize=9.0, color=es.REF_LINE, ha="right")
        ax.set_xlim(-30, 1035)
        ax.set_ylim(*ylim)
        ax.set_xlabel("Optimizer step (16.38M tokens total)")
        ax.set_ylabel("Validation loss (nats)")

    fig.legend(
        legend_handles,
        [h.get_label() for h in legend_handles],
        loc="upper center",
        bbox_to_anchor=(0.52, 0.992),
        ncol=3,
        fontsize=9.0,
        columnspacing=1.2,
        handlelength=1.8,
        frameon=False,
    )

    name = "task_b_loss_trajectories.png"
    es.save_editorial_png(fig, ASSETS_DIR / name, _mirror_target(mirror_dir, name))


def build_pareto_and_ema_figure(mirror_dir: Path | None = None) -> None:
    b1 = json.loads((DYN_DIR / "results_matrix.json").read_text(encoding="utf-8"))
    b2 = json.loads((DYN_DIR / "results_phase_b2.json").read_text(encoding="utf-8"))
    runs = {r["name"]: r for r in (b1["runs"] + b2["runs"])}

    es.apply_editorial_rc()
    fig = plt.figure(figsize=(194.0 * es.MM, 96.0 * es.MM))
    ax_a = fig.add_axes([0.072, 0.155, 0.390, 0.655])
    ax_b = fig.add_axes([0.675, 0.155, 0.295, 0.655])

    # (a) Dual-domain Pareto frontier (true non-dominated front computed dynamically)
    es.style_panel_tinted(ax_a)
    es.add_panel_header(ax_a, "a", "Dual-domain trade-off (step 1000)", x_title=0.102, y=1.035)

    groups = [
        ("Target-First + WSD", ["target_first_wsd_s42"], es.C_BLUE, "v", (16, -4), "left"),
        ("Uniform + WSD", ["uniform_wsd_s42", "uniform_wsd_s137", "uniform_wsd_s2026"], es.C_CHARCOAL, "o", (-2, 92), "left"),
        ("Uniform + Const", ["uniform_const_s42"], es.C_SLATE, "s", (18, 24), "left"),
        ("Target-Blend + WSD", ["target_blend_wsd_s42"], es.C_TEAL, "D", (-2, -36), "left"),
        ("Target-Last + WSD", ["target_last_wsd_s42", "target_last_wsd_s137"], es.C_BURGUNDY, "o", (-18, 74), "center"),
        ("DelayWSD(920)", ["target_last_delayed_wsd_s42"], es.C_PLUM, "^", (-12, -30), "center"),
        ("Last + Const", ["target_last_const_s42", "target_last_const_s137"], es.C_BRONZE, "s", (0, 44), "center"),
    ]
    pts: dict[str, tuple[float, float]] = {}
    for label, names, color, mk, offset, ha_val in groups:
        xs = [runs[n]["final_raw"]["gen_loss"] for n in names]
        ys = [runs[n]["final_raw"]["tgt_loss"] for n in names]
        mx, my = statistics.mean(xs), statistics.mean(ys)
        pts[label] = (mx, my)
        if len(names) > 1:
            ax_a.scatter(xs, ys, color=color, alpha=0.35, s=30, marker=mk, zorder=4)
        ax_a.scatter([mx], [my], color=color, s=64, marker=mk, zorder=6)
        ax_a.annotate(
            f"{label}\n({mx:.2f}, {my:.3f})",
            (mx, my),
            textcoords="offset points",
            xytext=offset,
            ha=ha_val,
            fontsize=9.0,
            color=color,
            arrowprops={"arrowstyle": "-", "color": color, "alpha": 0.55, "lw": 0.8},
        )

    frontier_keys = compute_pareto_frontier(pts)
    fx = [pts[k][0] for k in frontier_keys]
    fy = [pts[k][1] for k in frontier_keys]
    ax_a.plot(fx, fy, color=es.C_TEAL, lw=1.3, ls="--", alpha=0.85, zorder=3)
    ax_a.set_xlim(4.15, 6.20)
    ax_a.set_ylim(2.02, 4.65)
    ax_a.set_xlabel(r"$\mathrm{Val}_{\mathrm{General}}$ loss (nats, lower is better)")
    ax_a.set_ylabel(r"$\mathrm{Val}_{\mathrm{Target}}$ loss (nats, lower is better)")

    # (b) Horizontal dumbbell EMA bias audit (explicit seed labels)
    es.style_panel_horizontal(ax_b)
    es.add_panel_header(ax_b, "b", "Iterate averaging audit", x_title=0.135, y=1.035)

    rows = [
        ("Uniform + WSD (s42)", runs["uniform_wsd_s42"]["final_raw"]["tgt_loss"], runs["uniform_wsd_s42"]["final_ema"]["tgt_loss"], None),
        ("Uniform + Const (s42)", runs["uniform_const_s42"]["final_raw"]["tgt_loss"], runs["uniform_const_s42"]["final_ema"]["tgt_loss"], None),
        ("Target-Last + WSD (s42)", runs["target_last_wsd_s42"]["final_raw"]["tgt_loss"], runs["target_last_wsd_s42"]["final_ema"]["tgt_loss"], None),
        ("Target-Last + Const (s137)", runs["target_last_const_s137"]["final_raw"]["tgt_loss"], runs["target_last_const_s137"]["final_ema_800"]["tgt_loss"], runs["target_last_const_s137"]["final_ema_950"]["tgt_loss"]),
        ("DelayWSD(920) (s42)", runs["target_last_delayed_wsd_s42"]["final_raw"]["tgt_loss"], runs["target_last_delayed_wsd_s42"]["final_ema_800"]["tgt_loss"], runs["target_last_delayed_wsd_s42"]["final_ema_950"]["tgt_loss"]),
        ("Target-Blend + WSD (s42)", runs["target_blend_wsd_s42"]["final_raw"]["tgt_loss"], runs["target_blend_wsd_s42"]["final_ema_800"]["tgt_loss"], runs["target_blend_wsd_s42"]["final_ema_950"]["tgt_loss"]),
    ]
    rows_rev = list(reversed(rows))
    yi = np.arange(len(rows_rev))

    for i, (r_lbl, v_raw, v_e800, v_e950) in enumerate(rows_rev):
        bg = es.HERO_WASH if r_lbl.startswith("Target-Last + Const") else (es.ROW_STRIPE if i % 2 == 1 else "white")
        ax_b.axhspan(i - 0.42, i + 0.42, color=bg, zorder=0)
        vals = [v for v in (v_raw, v_e800, v_e950) if v is not None]
        ax_b.plot([min(vals), max(vals)], [i, i], color=es.SPINE, lw=1.4, zorder=2)

    h1 = ax_b.scatter([r[1] for r in rows_rev], yi, color=es.C_CHARCOAL, marker="o", s=42, zorder=5, label="RAW")
    h2 = ax_b.scatter([r[2] for r in rows_rev], yi, color=es.C_BRONZE, marker="s", s=42, zorder=5, label="EMA [800..1000]")
    y950 = [i for i, r in enumerate(rows_rev) if r[3] is not None]
    v950 = [r[3] for r in rows_rev if r[3] is not None]
    h3 = ax_b.scatter(v950, y950, color=es.C_TEAL, marker="D", s=44, zorder=6, label="Late EMA [950..1000]")

    ax_b.set_yticks(yi)
    ax_b.set_yticklabels([r[0] for r in rows_rev], fontsize=9.0)
    ax_b.set_xlim(2.42, 2.79)
    ax_b.set_xticks([2.45, 2.55, 2.65, 2.75])
    ax_b.set_xlabel(r"Final $\mathrm{Val}_{\mathrm{Target}}$ loss (nats)")

    fig.legend(
        [h1, h2, h3],
        ["RAW", "EMA [800..1000]", "Late EMA [950..1000]"],
        loc="upper right",
        bbox_to_anchor=(0.985, 0.992),
        ncol=2,
        fontsize=9.0,
        columnspacing=0.9,
        handletextpad=0.35,
        frameon=False,
    )

    name = "task_b_pareto_and_ema_audit.png"
    es.save_editorial_png(fig, ASSETS_DIR / name, _mirror_target(mirror_dir, name))


def build_transition_probes_figure(mirror_dir: Path | None = None) -> None:
    b1 = json.loads((DYN_DIR / "results_matrix.json").read_text(encoding="utf-8"))
    b2 = json.loads((DYN_DIR / "results_phase_b2.json").read_text(encoding="utf-8"))
    runs = {r["name"]: r for r in (b1["runs"] + b2["runs"])}

    es.apply_editorial_rc()
    fig = plt.figure(figsize=(194.0 * es.MM, 126.0 * es.MM))
    axes = [
        fig.add_axes([0.080, 0.520, 0.390, 0.315]),
        fig.add_axes([0.580, 0.520, 0.390, 0.315]),
        fig.add_axes([0.080, 0.100, 0.390, 0.315]),
        fig.add_axes([0.580, 0.100, 0.390, 0.315]),
    ]

    run_styles = [
        ("uniform_wsd_s42", "Uniform + WSD", es.C_CHARCOAL, "-"),
        ("target_last_wsd_s42", "Target-Last + WSD(800)", es.C_BURGUNDY, "-"),
        ("target_last_const_s42", "Target-Last + Const", es.C_BRONZE, "--"),
        ("target_blend_wsd_s42", "Target-Blend + WSD", es.C_TEAL, "-."),
    ]
    panels = [
        ("a", "grad_norm", "Pre-clip gradient norm", r"$||g||_2$", 1.0),
        ("b", "adam_v_rms", r"AdamW 2nd-moment RMS ($\times 10^{-8}$)", r"$v_{\mathrm{rms}} \times 10^8$", 1e8),
        ("c", "rel_update_norm", r"Relative step ($\times 10^{-3}$)", r"$||\Delta W||_F / ||W||_F \times 10^3$", 1e3),
        ("d", "attn_entropy", "Mean causal attention entropy", "Entropy (nats)", 1.0),
    ]

    handles = []
    for idx, (tag, key, title, ylabel, scale) in enumerate(panels):
        ax = axes[idx]
        es.style_panel_tinted(ax)
        es.add_panel_header(ax, tag, title, x_title=0.095, y=1.04)
        for rname, label, color, ls in run_styles:
            pts = [p for p in runs[rname]["probe_trajectory"] if 740 <= p["step"] <= 900]
            xs = [p["step"] for p in pts]
            ys = [p[key] * scale for p in pts]
            (h,) = ax.plot(xs, ys, ls=ls, lw=1.7, marker="o", markersize=2.8, color=color, label=label)
            if idx == 0:
                handles.append(h)
        ax.axvline(800, color=es.REF_LINE, ls=":", lw=1.1)
        ax.set_xlim(736, 904)
        ax.set_ylabel(ylabel)
        if idx >= 2:
            ax.set_xlabel("Optimizer step (zoom: 740–900)")

    fig.legend(
        handles,
        [h.get_label() for h in handles],
        loc="upper center",
        bbox_to_anchor=(0.52, 0.992),
        ncol=4,
        fontsize=9.0,
        columnspacing=1.0,
        handlelength=1.6,
        frameon=False,
    )

    name = "task_b_transition_probes.png"
    es.save_editorial_png(fig, ASSETS_DIR / name, _mirror_target(mirror_dir, name))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate all 5 600-DPI editorial PNG figures.")
    parser.add_argument(
        "--mirror-dir",
        type=Path,
        default=None,
        help="Optional directory to mirror generated PNG figures into.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    if args.mirror_dir is not None:
        args.mirror_dir.mkdir(parents=True, exist_ok=True)
    build_task_a_figure(args.mirror_dir)
    build_inference_figure(args.mirror_dir)
    build_task_b_trajectories(args.mirror_dir)
    build_pareto_and_ema_figure(args.mirror_dir)
    build_transition_probes_figure(args.mirror_dir)


if __name__ == "__main__":
    main()
