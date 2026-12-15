#!/usr/bin/env python3
"""Generate Paper #3 v1.1 figures dynamically from raw JSON result artifacts.

Run with:
  /usr/bin/python3 -B make_charts_v1_1.py --results-dir <results_dir> --r2r-dir <r2r_dir>
or via env vars R2R_RESULTS_DIR and R2R_REPO_DIR.

Every plotted accuracy, truncation count, Fisher p-value, token/time stat, and
VRAM bar is computed directly from the raw JSON artifacts.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "grid.color": "#e2e8f0",
    "grid.linewidth": 0.7,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def fisher_2sided(a: int, b: int, c: int, d: int) -> float:
    r1, r2 = a + b, c + d
    c1, n = a + c, a + b + c + d
    def p(x: int) -> float:
        return math.comb(r1, x) * math.comb(r2, c1 - x) / math.comb(n, c1)
    p0 = p(a)
    lo, hi = max(0, c1 - r2), min(r1, c1)
    return sum(p(x) for x in range(lo, hi + 1) if p(x) <= p0 + 1e-12)


def fmt_p(pv: float) -> str:
    return f"{pv:.1e}" if pv < 0.001 else f"{pv:.4f}" if pv < 0.01 else f"{pv:.3f}"


def _load_first(base: Path, names: tuple[str, ...]):
    for n in names:
        p = base / n
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"None of {names} found under {base}")


def load_all(results_dir: Path, r2r_dir: Path):
    c4a = _load_first(results_dir, ("v1_1_c4a_3container_unclamped_controls.json", "camping_c4a_paper3_v11_unclamped.json"))
    c4b = _load_first(results_dir, ("v1_1_c4b_3container_crossfamily.json", "camping_c4b_paper3_v11_crossfamily.json"))
    c9 = _load_first(results_dir, ("v1_1_c9_3container_baseline_archive.json", "camping_c9_paper3_p0_archive.json"))
    c10 = _load_first(results_dir, ("v1_1_c10_zero_swap_4x32k_and_prefix_cache.json", "camping_c10_zero_vram_upgrades.json"))
    smoke = _load_first(results_dir, ("v1_1_new_models_vram_smoke.json", "camping_new_models_smoke.json"))
    v10_on = _load_first(r2r_dir, ("results_competency_matrix.json", "v1_0_results_competency_matrix_on.json"))
    v10_off = _load_first(r2r_dir, ("results_competency_matrix_nothink.json", "v1_0_results_competency_matrix_off.json"))
    v10_32k = _load_first(r2r_dir, ("results_thinking_32k_recovery.json", "v1_0_results_thinking_32k_recovery.json"))
    return c4a, c4b, c9, c10, smoke, v10_on, v10_off, v10_32k


def make_fig2_crossfamily(c4b, smoke, fig_dir: Path):
    """Fig 2: Opposite Cross-Family Budget/Effort Curves with non-overlapping pooled labels."""
    trials = c4b["trials"]
    tiers = ["R0", "R1", "R2", "R3"]
    g4_vram = smoke["checks"]["gemma4_1slot_64k"]["vram_mib"] / 1024.0
    go_vram = smoke["checks"]["gptoss_1slot_64k"]["vram_mib"] / 1024.0

    def stats_by_arm(model_key, arms):
        ov_pct, ov_pass, ov_n, ov_tr, ov_empty = [], [], [], [], []
        per_tier = {t: [] for t in tiers}
        for arm in arms:
            sub = [x for x in trials if x["model"] == model_key and x["arm"] == arm]
            p = sum(1 for x in sub if x["passed"])
            ov_pass.append(p)
            ov_n.append(len(sub))
            ov_pct.append(100.0 * p / len(sub))
            ov_tr.append(sum(1 for x in sub if x["finish_reason"] == "length"))
            ov_empty.append(sum(1 for x in sub if not (x.get("solution_py") or "").strip()))
            for t in tiers:
                ts = [x for x in sub if x["tier"] == t]
                per_tier[t].append(100.0 * sum(1 for x in ts if x["passed"]) / len(ts))
        return ov_pct, ov_pass, ov_n, ov_tr, ov_empty, per_tier

    g4_ov, g4_p, g4_n, g4_tr, _, g4_pt = stats_by_arm("gemma4-26b-a4b", ["off_4k", "on_8k", "on_32k"])
    go_ov, go_p, go_n, go_tr, go_emp, go_pt = stats_by_arm("gpt-oss-20b", ["effort_low_8k", "effort_med_16k", "effort_high_32k"])

    p_g4_dip = fisher_2sided(g4_p[0], g4_n[0] - g4_p[0], g4_p[1], g4_n[1] - g4_p[1])
    p_g4_rec = fisher_2sided(g4_p[1], g4_n[1] - g4_p[1], g4_p[2], g4_n[2] - g4_p[2])
    p_go_col = fisher_2sided(go_p[1], go_n[1] - go_p[1], go_p[2], go_n[2] - go_p[2])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.75), sharey=True)
    x = np.arange(3)
    w = 0.17
    tier_colors = {"R0": "#0ea5e9", "R1": "#6366f1", "R2": "#10b981", "R3": "#f59e0b"}
    pooled_color = "#1e293b"

    # Place pooled callout boxes cleanly ABOVE all bar tops (y=108..112) with crisp arrows to markers!
    for ax, title, labels, ov, n_arr, tr, pt, callout, box_ys in [
        (
            ax1,
            f"A. Google Gemma 4 26B-A4B ({g4_vram:.2f} GiB VRAM): 8K U-Valley",
            ["OFF\n(4K cap)", "ON\n(8K cap)", "ON\n(32K cap)"],
            g4_ov,
            g4_n,
            g4_tr,
            g4_pt,
            f"8K cap dip: {g4_tr[1]}/{g4_n[1]} trunc (p={fmt_p(p_g4_dip)})\n32K recovery: {g4_tr[2]}/{g4_n[2]} trunc (p={fmt_p(p_g4_rec)})",
            [107.0, 91.0, 107.0],
        ),
        (
            ax2,
            f"B. OpenAI gpt-oss-20b ({go_vram:.2f} GiB VRAM): Effort Inverted-U",
            ["effort=low\n(8K cap)", "effort=medium\n(16K cap)", "effort=high\n(32K cap)"],
            go_ov,
            go_n,
            go_tr,
            go_pt,
            f"high/32K collapse: {go_tr[2]}/{go_n[2]} trunc ({go_emp[2]} empty)\np={fmt_p(p_go_col)} vs medium (runaway/Harmony bug)",
            [107.0, 107.0, 42.0],
        ),
    ]:
        for idx, t in enumerate(tiers):
            offset = (idx - 1.5) * w
            ax.bar(x + offset, pt[t], width=w * 0.92, color=tier_colors[t], alpha=0.80, label=t, zorder=2)

        ax.plot(x, ov, color=pooled_color, marker="o", markersize=8.0, linewidth=2.5, label="Pooled R0-R3 (n=36)", zorder=5)
        for i, (val, trunc_n, nn, by) in enumerate(zip(ov, tr, n_arr, box_ys)):
            ax.annotate(
                f"{val:.1f}%\n({trunc_n}/{nn} trunc)",
                xy=(x[i], val),
                xytext=(x[i], by),
                ha="center",
                va="bottom",
                fontsize=7.9,
                fontweight="bold",
                color=pooled_color,
                arrowprops=dict(arrowstyle="-|>", color=pooled_color, lw=1.0, shrinkA=2, shrinkB=5),
                bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=pooled_color, alpha=0.96, lw=0.9),
                zorder=6,
            )

        ax.set_title(title, pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.8)
        ax.set_ylim(0, 146)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.grid(axis="y", linestyle="--", alpha=0.65, zorder=1)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        ax.text(
            0.50,
            0.985,
            callout,
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=7.7,
            color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#f8fafc", edgecolor="#94a3b8", lw=0.8),
            zorder=7,
        )

    ax1.set_ylabel("3-Container Pass Rate (%)")
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=8.8, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(
        f"Cross-Family Hardened 3-Container Validation (C4b, n={len(trials)}, 3 seeds x 3 reps/cell): Opposite Budget/Effort Curves",
        fontsize=11.1,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0.06, 1, 0.94])
    for ext in ("png", "svg"):
        fig.savefig(fig_dir / f"fig2_crossfamily_budget_curves.{ext}", dpi=300)
    plt.close(fig)


def make_fig3_c9_and_unclamped(c4a, c9, v10_on, v10_off, fig_dir: Path):
    """Fig 3: (A) Coupled Sampler+Effort Lift on Bonsai; (B) 10-Seed R0 & 16K-Expanded R3 OFF."""
    c9_vals = list(c9["trials"].values())
    tids = ["r0_port_normalizer", "r1_ledger_runbook", "r2_incident_forensics", "r3_modular_knapsack_riddle"]
    tlabels = ["R0\nStrict", "R1\nStateful", "R2\nForensics", "R3\nKnapsack"]

    def count_pct(arr):
        p = sum(1 for x in arr if x["passed"])
        return p, len(arr), 100.0 * p / len(arr)

    v10_bon_on = [count_pct([x for x in v10_on["trials"] if x["model"] == "bonsai-2.5-27b" and x["family"] == tid and x["spec_mode"] == "ste100"]) for tid in tids]
    v10_bon_off = [count_pct([x for x in v10_off["trials"] if x["model"] == "bonsai-2.5-27b" and x["family"] == tid and x["spec_mode"] == "ste100"]) for tid in tids]
    c9_bon_on = [count_pct([x for x in c9_vals if x["model"] == "bonsai-2.5-27b" and x["arm"] == "ON_8K" and x["task_id"] == tid]) for tid in tids]
    c9_bon_off = [count_pct([x for x in c9_vals if x["model"] == "bonsai-2.5-27b" and x["arm"] == "OFF_4K" and x["task_id"] == tid]) for tid in tids]

    p_r0 = fisher_2sided(v10_bon_on[0][0], v10_bon_on[0][1] - v10_bon_on[0][0], c9_bon_on[0][0], c9_bon_on[0][1] - c9_bon_on[0][0])
    p_r1 = fisher_2sided(v10_bon_on[1][0], v10_bon_on[1][1] - v10_bon_on[1][0], c9_bon_on[1][0], c9_bon_on[1][1] - c9_bon_on[1][0])
    p_r2 = fisher_2sided(v10_bon_on[2][0], v10_bon_on[2][1] - v10_bon_on[2][0], c9_bon_on[2][0], c9_bon_on[2][1] - c9_bon_on[2][0])
    d_r0 = c9_bon_on[0][2] - v10_bon_on[0][2]
    d_r1 = c9_bon_on[1][2] - v10_bon_on[1][2]
    d_r2 = c9_bon_on[2][2] - v10_bon_on[2][2]

    models = ["bonsai-2.5-27b", "qwen3.8-27b-q4", "qwen4-35b-a3b"]
    mlabels = ["Bonsai 2.5\n(5.80 GiB disk)", "Qwen3.8 Q4\n(16.45 GiB disk)", "Qwen4 MoE*\n(29.84 GiB disk)"]
    r3_off4 = [count_pct([x for x in v10_off["trials"] if x["model"] == m and x["family"] == "r3_modular_knapsack_riddle" and x["spec_mode"] == "ste100"]) for m in models]
    r3_off16 = [count_pct([x for x in c4a["trials"] if x["model"] == m and x["arm"] == "off_16k" and x["tier"] == "R3"]) for m in models]
    r3_q4_trunc = sum(1 for x in c4a["trials"] if x["model"] == "qwen4-35b-a3b" and x["arm"] == "off_16k" and x["tier"] == "R3" and x["finish_reason"] == "length")
    p_q4_r3 = fisher_2sided(r3_off4[2][0], r3_off4[2][1] - r3_off4[2][0], r3_off16[2][0], r3_off16[2][1] - r3_off16[2][0])
    d_q4_r3 = r3_off16[2][2] - r3_off4[2][2]
    r0_10seed = [
        count_pct(
            [x for x in v10_off["trials"] if x["model"] == m and x["family"] == "r0_port_normalizer" and x["spec_mode"] == "ste100"]
            + [x for x in c4a["trials"] if x["model"] == m and x["arm"] == "off_4k_ext" and x["tier"] == "R0"]
        )
        for m in models
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.65), sharey=True)

    # Panel A
    x = np.arange(4)
    w = 0.205
    b1 = ax1.bar(x - 1.5 * w, [v[2] for v in v10_bon_off], w * 0.94, label="v1.0 OFF 4K (pen=1.5, 2C)", color="#94a3b8")
    b2 = ax1.bar(x - 0.5 * w, [v[2] for v in c9_bon_off], w * 0.94, label="C9 OFF 4K (pen=0.0, 3C)", color="#38bdf8")
    b3 = ax1.bar(x + 0.5 * w, [v[2] for v in v10_bon_on], w * 0.94, label="v1.0 ON 8K (unb., 2C)", color="#fca5a5")
    b4 = ax1.bar(x + 1.5 * w, [v[2] for v in c9_bon_on], w * 0.94, label="C9 ON 8K (coupled eff=med, 3C)", color="#059669")

    for bidx, bars in enumerate((b1, b2, b3, b4)):
        for tidx, bar in enumerate(bars):
            h = bar.get_height()
            y_off = 2.0 if not (tidx == 1 and bidx == 1) else 7.8
            ax1.text(bar.get_x() + bar.get_width() / 2, h + y_off, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold")

    ax1.set_title("A. Bonsai 2.5 (5.80 GiB): Coupled Sampler+Effort Lift (n=15)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(tlabels)
    ax1.set_ylabel("Pass Rate (%)")
    ax1.set_ylim(0, 134)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.grid(axis="y", linestyle="--", alpha=0.65)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=7.5, frameon=False)
    ax1.text(
        0.50,
        0.985,
        f"Coupled C9 ON 8K lift vs v1.0 (uncorr. Fisher):\n"
        f"R0 +{d_r0:.0f}pp (p={fmt_p(p_r0)}) | R1 +{d_r1:.0f}pp (p={fmt_p(p_r1)}) | R2 +{d_r2:.0f}pp (p={fmt_p(p_r2)})",
        transform=ax1.transAxes,
        fontsize=7.0,
        fontweight="bold",
        color="#065f46",
        ha="center",
        va="top",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#ecfdf5", edgecolor="#10b981", lw=0.8),
    )

    # Panel B
    x2 = np.arange(3)
    w2 = 0.25
    p1 = ax2.bar(x2 - w2, [v[2] for v in r0_10seed], w2 * 0.94, label="R0 OFF 4K (10 seeds, 3x2C+7x3C, n=50)", color="#1d4ed8")
    p2 = ax2.bar(x2, [v[2] for v in r3_off4], w2 * 0.94, label="R3 OFF 4K (v1.0 2C cap, n=15)", color="#cbd5e1", edgecolor="#64748b")
    p3 = ax2.bar(x2 + w2, [v[2] for v in r3_off16], w2 * 0.94, label="R3 OFF 16K-slot (C4a 3C, n=15)", color="#f59e0b")

    for bars in (p1, p2, p3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 2.0, f"{h:.1f}%" if h not in (0, 100) else f"{h:.0f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    # Place annotation cleanly ABOVE the Qwen4 orange bar with vertical arrow, zero bar crossings!
    q4_h = r3_off16[2][2]
    ax2.annotate(
        f"4K -> 16K-slot:\n+{d_q4_r3:.1f}pp (p={fmt_p(p_q4_r3)})\n{r3_q4_trunc}/{r3_off16[2][1]} still 16K-capped",
        xy=(2 + w2, q4_h + 10.5),
        xytext=(2 + w2 + 0.09, 102.0),
        arrowprops=dict(arrowstyle="-|>", color="#b45309", lw=1.3),
        fontsize=7.2,
        fontweight="bold",
        color="#92400e",
        ha="center",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#fffbeb", edgecolor="#f59e0b", lw=0.8),
    )

    ax2.set_xlim(-0.55, 2.90)
    ax2.set_title("B. 10-Seed R0 Repeatability & 16K-Expanded R3 OFF")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(mlabels)
    ax2.grid(axis="y", linestyle="--", alpha=0.65)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=1, fontsize=7.5, frameon=False)

    fig.suptitle(
        f"Hardened 3-Container Archive (C9, n={len(c9_vals)}) & Expanded Controls (C4a, n={len(c4a['trials'])}): Verbatim solution.py Archived",
        fontsize=11.0,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0.05, 1, 0.935])
    for ext in ("png", "svg"):
        fig.savefig(fig_dir / f"fig3_3container_archive_and_sampler_lift.{ext}", dpi=300)
    plt.close(fig)


def make_fig4_vram_and_c10(c10, smoke, v10_on, v10_32k, fig_dir: Path):
    """Fig 4: (A) Dynamic Whole-GPU Post-Load RTX 3090 VRAM Ladder; (B) C10 T1.1 & L-10."""
    vram_bon_1x40 = v10_32k["vram_mib"]["bonsai-2.5-27b"] / 1024.0
    vram_bon_5x16 = v10_on["summary"]["vram_mib"]["bonsai-2.5-27b"] / 1024.0
    vram_q38_2x16 = v10_on["summary"]["vram_mib"]["qwen3.8-27b-q4"] / 1024.0
    vram_q4_2x16 = v10_on["summary"]["vram_mib"]["qwen4-35b-a3b"] / 1024.0
    vram_gptoss = smoke["checks"]["gptoss_1slot_64k"]["vram_mib"] / 1024.0
    vram_gemma4 = smoke["checks"]["gemma4_1slot_64k"]["vram_mib"] / 1024.0
    vram_bon_4x32 = c10["vram_4x32k_131k_q8_mtp3_mib"] / 1024.0

    configs = [
        ("Bonsai 2.5\n1x40K (v1.0)", vram_bon_1x40, "#34d399"),
        ("gpt-oss-20b\n1x64K MXFP4", vram_gptoss, "#6366f1"),
        ("Bonsai 2.5\n5x16K (main)", vram_bon_5x16, "#10b981"),
        ("Bonsai 2.5\n4x32K (C10 live)", vram_bon_4x32, "#047857"),
        ("Gemma 4 26B\n1x64K Q4", vram_gemma4, "#0ea5e9"),
        ("Qwen3.8 27B\n2x16K Q4", vram_q38_2x16, "#f59e0b"),
        ("Qwen4 35B*\n2x16K mmap", vram_q4_2x16, "#ef4444"),
    ]

    t11 = c10["t11_fixed_chunk_prefix_cache"]
    shift_w = t11["shifting_uncached"]["total_wall_s"]
    fixed_w = t11["immutable_fixed_cached"]["total_wall_s"]
    shift_tok = t11["shifting_uncached"]["uncached_prefill_tokens"] / 1000.0
    fixed_tok = t11["immutable_fixed_cached"]["uncached_prefill_tokens"] / 1000.0
    reuse_pct = t11["immutable_fixed_cached"]["kv_reuse_pct"]
    speedup = shift_w / fixed_w
    l10 = c10["l10_zero_swap_escalation_ladder"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.55), gridspec_kw={"width_ratios": [1.24, 1.0]})

    y = np.arange(len(configs))
    vals = [c[1] for c in configs]
    cols = [c[2] for c in configs]
    bars = ax1.barh(y, vals, color=cols, height=0.62, edgecolor="#1e293b", linewidth=0.5, zorder=2)
    ax1.axvline(24.0, color="#dc2626", linestyle="--", linewidth=1.6, label="RTX 3090 Cap (24.0 GiB)", zorder=3)
    for bar, v in zip(bars, vals):
        if v > 19.5:
            ax1.text(v - 0.35, bar.get_y() + bar.get_height() / 2, f"{v:.2f} GiB", va="center", ha="right", fontsize=8.1, fontweight="bold", color="white", zorder=5)
        else:
            ax1.text(v + 0.30, bar.get_y() + bar.get_height() / 2, f"{v:.2f} GiB", va="center", ha="left", fontsize=8.1, fontweight="bold", color="#0f172a", zorder=5)

    ax1.set_yticks(y)
    ax1.set_yticklabels([c[0] for c in configs], fontsize=8.3)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 25.8)
    ax1.set_xlabel("Whole-GPU Post-Load VRAM (GiB, nvidia-smi)")
    ax1.set_title("A. 5-Model RTX 3090 Post-Load VRAM (JSON-Sourced)")
    ax1.grid(axis="x", linestyle="--", alpha=0.65, zorder=1)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    # Place legend cleanly LEFT of the 24.0 GiB dashed line in empty space above gpt-oss/Bonsai!
    ax1.legend(loc="upper center", bbox_to_anchor=(0.66, 0.99), fontsize=7.8, framealpha=0.95)

    # Panel B
    x2 = np.arange(2)
    w2 = 0.34
    ax2_twin = ax2.twinx()

    b_wall = ax2.bar(x2 - w2 / 2, [shift_w, fixed_w], width=w2, color=["#94a3b8", "#059669"], zorder=2)
    b_tok = ax2_twin.bar(x2 + w2 / 2, [shift_tok, fixed_tok], width=w2, color=["#cbd5e1", "#0ea5e9"], edgecolor="#334155", linewidth=0.5, zorder=2)

    # Proxy patches using the active teal/blue bar colors so legend matches active treatment bars cleanly
    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor="#059669", label="12-Turn Wall Time (s) [grey=baseline]"),
        Patch(facecolor="#0ea5e9", edgecolor="#334155", linewidth=0.5, label="Uncached Prefill (K tok) [grey=baseline]"),
    ]

    for bar, v in zip(b_wall, [shift_w, fixed_w]):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f}s", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#065f46")
    for bar, v in zip(b_tok, [shift_tok, fixed_tok]):
        ax2_twin.text(bar.get_x() + bar.get_width() / 2, v + 1.8, f"{v:.1f}K", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#0369a1")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(["Shifting + No Cache\n(cache_prompt=False)", f"Fixed Prefix + Cache\n(KV reuse={reuse_pct:.1f}%)"], fontsize=8.5)
    ax2.set_ylabel("12-Turn Total Wall Time (s)", color="#065f46")
    ax2_twin.set_ylabel("Uncached Prefill Tokens (K)", color="#0369a1")
    ax2.set_ylim(0, 88)
    ax2_twin.set_ylim(0, 117)
    ax2.set_title("B. C10 Prefix-Cache Gain & Zero-Swap 4x32K Pilot")
    ax2.grid(axis="y", linestyle="--", alpha=0.55, zorder=1)
    ax2.spines["top"].set_visible(False)
    ax2_twin.spines["top"].set_visible(False)

    ax2.text(
        0.50,
        0.97,
        f"T1.1 Combined Gain: {speedup:.2f}x wall ({shift_tok/fixed_tok:.2f}x less prefill)\n"
        f"L-10 Test-Gated 4x32K Pilot (R0-R2, n={l10['total']}, 0 reloads):\n"
        f"Tier-0 OFF {l10['tier0_off_passed']}/{l10['total']} -> Tier-1 ON 24K -> {l10['final_passed']}/{l10['total']} ({l10['total_wall_s']:.1f}s)",
        transform=ax2.transAxes,
        ha="center",
        va="top",
        fontsize=7.4,
        color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#ecfdf5", edgecolor="#10b981", lw=0.9),
        zorder=6,
    )
    ax2.legend(handles=legend_handles, loc="center right", fontsize=7.1, framealpha=0.95, bbox_to_anchor=(0.99, 0.47))

    fig.suptitle(
        f"Single-RTX-3090 Deployment Envelope: Post-Load VRAM Ladder, Zero-Swap Pilot, and {reuse_pct:.1f}% KV Reuse",
        fontsize=11.0,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    for ext in ("png", "svg"):
        fig.savefig(fig_dir / f"fig4_zero_swap_vram_and_prefix_cache.{ext}", dpi=300)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate Paper #3 v1.1 figures dynamically from raw JSONs.")
    ap.add_argument("--results-dir", type=Path, default=Path(os.environ.get("R2R_RESULTS_DIR", str(HERE.parent.parent / "contextqlite-paper" / "results"))))
    ap.add_argument("--r2r-dir", type=Path, default=Path(os.environ.get("R2R_REPO_DIR", str(HERE.parent.parent / "riddle-to-runbook"))))
    ap.add_argument("--fig-dir", type=Path, default=HERE / "figures")
    args = ap.parse_args()
    args.fig_dir.mkdir(parents=True, exist_ok=True)
    c4a, c4b, c9, c10, smoke, v10_on, v10_off, v10_32k = load_all(args.results_dir, args.r2r_dir)
    make_fig2_crossfamily(c4b, smoke, args.fig_dir)
    make_fig3_c9_and_unclamped(c4a, c9, v10_on, v10_off, args.fig_dir)
    make_fig4_vram_and_c10(c10, smoke, v10_on, v10_32k, args.fig_dir)
    print("PAPER #3 v1.1 FINAL CHARTS GENERATED CLEANLY ->", args.fig_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
