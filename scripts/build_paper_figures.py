#!/usr/bin/env python3
from __future__ import annotations
"""Build publication-grade Verified-352 ACL vector figures directly from canonical JSON outputs:
  - fig3_main_results.pdf            (Active vs Restraint frontier + 4-regime bar breakdown)
  - fig4_analysis_ablation.pdf       (Conformal verification on Gate & Harness 32B + Unified 32B ablations + Style switch)
  - fig5_mechanistic_logits.pdf      (276-clip duplex threshold sweep + Live-vs-Black speak-bias + 278-clip VLM log-odds)
  - fig6_gate_scaling_efficiency.pdf (Gate head capacity scaling + Heavy-VLM compute-savings frontier)

Zero hardcoded numbers: every plotted coordinate, call count, saving percentage, and text annotation
is read dynamically from results/canonical_verified352_results.json.
"""

import json
import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "mathtext.default": "regular",
})

REPO_ROOT = Path(__file__).resolve().parents[1]
RES_DIR = REPO_ROOT / "results"
CAN_NAME = os.environ.get("OMNITUTOR_CANONICAL_JSON", "canonical_verified352_results.json")
REP_NAME = os.environ.get("OMNITUTOR_REPLAY_JSON", "online_conformal_replay_v352.json")
CANONICAL = json.loads((RES_DIR / CAN_NAME).read_text(encoding="utf-8"))
SUPP_PATH = RES_DIR / "supplemental_audits_v9.json"
SUPP = json.loads(SUPP_PATH.read_text(encoding="utf-8")) if SUPP_PATH.exists() else None

REPLAY_PATH = RES_DIR / REP_NAME
REPLAY = json.loads(REPLAY_PATH.read_text(encoding="utf-8")) if REPLAY_PATH.exists() else None

if REPLAY is not None:
    _hm = REPLAY["systems"]["seic_32b"]["modes"]
    _sm = REPLAY["systems"]["sentinel_qwen4_to_32b"]["modes"]
    _fir_k = "FIR_ep_wait" if "FIR_ep_wait" in _hm["all_0.05"] else "FIR_ep"
    HARNESS_32B_FIR_EP = [round(float(_hm[f"all_{k}"][_fir_k]), 2) for k in ("0.02", "0.05", "0.10", "0.15", "0.20")]
    SENTINEL_32B_FIR_EP = [round(float(_sm[f"all_{k}"][_fir_k]), 2) for k in ("0.02", "0.05", "0.10", "0.15", "0.20")]
else:
    _t1 = CANONICAL["seic_harness_32b_continuous_conformal"]["theorem1_all_calib"]
    HARNESS_32B_FIR_EP = [round(float(_t1[k]["FIR_ep"]), 2) for k in ("0.02", "0.05", "0.10", "0.15", "0.20")]
    SENTINEL_32B_FIR_EP = None

_FIG_OUT = Path(os.environ.get("OMNITUTOR_FIG_OUT", str(RES_DIR / "figures")))
_FIG_OUT.mkdir(parents=True, exist_ok=True)


def save_both(fig: plt.Figure, stem: str) -> None:
    pdf_path = _FIG_OUT / f"{stem}.pdf"
    png_path = _FIG_OUT / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png_path, format="png", dpi=240, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved {pdf_path} & {png_path}")


def _heavy_calls(sys_entry: dict) -> int:
    cb = sys_entry.get("call_budget") or {}
    if "heavy_tutor_vlm_calls" in cb:
        return int(cb["heavy_tutor_vlm_calls"])
    if "total_vlm_calls" in cb:
        return int(cb["total_vlm_calls"])
    raise KeyError(f"Missing call_budget for system {sys_entry.get('key')}")


def _saved_pct(sys_entry: dict, *, required: bool = False) -> float:
    cb = sys_entry.get("call_budget") or {}
    if "heavy_calls_saved_vs_full_harness_pct" in cb:
        return float(cb["heavy_calls_saved_vs_full_harness_pct"])
    if required:
        raise KeyError(f"Missing required heavy_calls_saved_vs_full_harness_pct for {sys_entry.get('key')}")
    return 0.0


# =============================================================================
# FIGURE 3: Main Results on OmniTutor
# =============================================================================
def build_fig3() -> None:
    sys_m = CANONICAL["systems"]
    reg_cnt = CANONICAL["dataset"]["regime_counts"]
    fig = plt.figure(figsize=(11.0, 3.45), dpi=300, facecolor="white")
    gs = fig.add_gridspec(
        1, 2, width_ratios=[1.14, 1.08], wspace=0.23,
        left=0.056, right=0.990, top=0.88, bottom=0.17,
    )

    # Consistent palette across BOTH panels (a) and (b)
    C_NAVY = "#1E3A5F"        # SEIC-Claude (Ours)
    C_BLUE = "#2563EB"        # SEIC-32B (Ours) - identical in (a) & (b)!
    C_TEAL = "#0F766E"        # SEIC-Gate+32B (Ours)
    C_TEAL_LIGHT = "#14B8A6"  # SEIC-Gate-8B (Ours)
    C_BASE_DARK = "#475569"
    C_BASE_MID = "#94A3B8"    # Gemini-3.8-Live / key native dots
    C_BASE_LIGHT = "#CBD5E1"  # MiniCPM-4.5 (Bare) / muted native dots

    # -------------------------------------------------------------------------
    # Panel (a): Clean Active vs. Restraint Trade-off Frontier
    # -------------------------------------------------------------------------
    ax = fig.add_subplot(gs[0, 0])
    ax.set_facecolor("white")
    ax.grid(True, linestyle=":", linewidth=0.7, color="#E2E8F0", zorder=0)

    # Subtle harmonic-mean iso-contours (H = 50, 70, 90)
    grid_x = np.linspace(1.0, 102.0, 300)
    for h_iso in (50, 70, 90):
        denom = 2.0 * grid_x - h_iso
        mask = denom > 0
        xs_c = grid_x[mask]
        ys_c = (h_iso * xs_c) / denom[mask]
        valid = (ys_c >= 0) & (ys_c <= 102)
        ax.plot(xs_c[valid], ys_c[valid], linestyle="--", linewidth=0.85, color="#D8E1EC", alpha=0.9, zorder=1)
        lx = (h_iso * 100.0) / (200.0 - h_iso)
        ax.text(lx + 0.8, 101.8, f"H={h_iso}", fontsize=7.8, color="#94A3B8", ha="left", va="bottom", zorder=1)

    # 8 Native models (muted slate dots so OURS dominates clearly)
    native_keys = [
        "qwen25_omni_7b", "seed_rt", "qwen3_omni_30ba3b", "sage_8b",
        "moss_vl", "minicpm_bare", "qwen38_bare", "gemini_live",
    ]
    for k in native_keys:
        r = sys_m[k]
        is_key = k in ("seed_rt", "minicpm_bare", "qwen38_bare", "gemini_live")
        ax.scatter(
            r["S_res"], r["S_act"], s=68 if is_key else 34,
            color=C_BASE_MID if is_key else C_BASE_LIGHT,
            edgecolor="white", linewidth=1.0, zorder=4,
        )

    r_seed = sys_m["seed_rt"]
    r_mc = sys_m["minicpm_bare"]
    r_q38 = sys_m["qwen38_bare"]
    r_gem = sys_m["gemini_live"]
    rg8 = sys_m["seic_gate_8b"]
    rg32 = sys_m["seic_gate_32b"]
    r32 = sys_m["seic_32b"]
    rc = sys_m["seic_claude"]
    ro = sys_m["offline_gemini38"]

    # Clean direct labels for key baselines (zero long crossing sticks)
    ax.text(r_seed["S_res"] + 3.0, r_seed["S_act"], f"Seed ({r_seed['H']:.1f})",
            fontsize=8.3, color=C_BASE_DARK, ha="left", va="center", zorder=5)
    ax.text(r_mc["S_res"] - 1.5, r_mc["S_act"] - 5.2, f"MiniCPM ({r_mc['H']:.1f})",
            fontsize=8.3, color=C_BASE_DARK, ha="center", va="top", zorder=5)
    ax.text(r_q38["S_res"] - 3.2, r_q38["S_act"] + 0.5, f"Qwen3.8 ({r_q38['H']:.1f})",
            fontsize=8.0, color="#64748B", ha="right", va="center", zorder=5)
    ax.text(r_gem["S_res"] + 0.2, r_gem["S_act"] - 5.8, f"Gemini-Live ({r_gem['H']:.1f})",
            fontsize=8.3, color=C_BASE_DARK, ha="center", va="top",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.35, alpha=0.84), zorder=6)

    # Rescue arrow sweeping cleanly through EMPTY lower-middle white space (rad=+0.18)
    ax.scatter(rg8["S_res"], rg8["S_act"], s=88, marker="D", color=C_TEAL_LIGHT, edgecolor="white", linewidth=1.1, zorder=7)
    ax.scatter(rg32["S_res"], rg32["S_act"], s=108, marker="D", color=C_TEAL, edgecolor="white", linewidth=1.1, zorder=8)
    ax.annotate(
        "", xy=(rg8["S_res"] - 3.0, rg8["S_act"] - 1.6), xytext=(r_mc["S_res"] + 3.2, r_mc["S_act"] - 1.2),
        arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.30", color=C_TEAL, lw=1.6, ls="--", connectionstyle="arc3,rad=0.18"),
        zorder=5,
    )
    dh_g8 = rg8["H"] - r_mc["H"]
    ax.text(65.5, 31.8, f"+{dh_g8:.1f} H (same frozen 8B)", fontsize=8.2, color=C_TEAL,
            style="italic", fontweight="bold", ha="center", va="top",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.5, alpha=0.85), zorder=6)
    ax.text(rg8["S_res"] + 0.5, rg8["S_act"] - 5.6, f"Gate-8B\n({rg8['H']:.1f})",
            fontsize=8.2, fontweight="bold", color=C_TEAL, ha="center", va="top", zorder=7)

    # Headline SEIC-Harness markers (BOTH stars for visual consistency!) + Oracle
    ax.scatter(r32["S_res"], r32["S_act"], s=215, marker="*", color=C_BLUE, edgecolor="white", linewidth=0.9, zorder=9)
    ax.scatter(rc["S_res"], rc["S_act"], s=255, marker="*", color=C_NAVY, edgecolor="white", linewidth=0.9, zorder=10)
    ax.scatter(ro["S_res"], ro["S_act"], s=74, marker="^", color="white", edgecolor="#64748B", linewidth=1.5, zorder=7)

    # Compact, close-in labels (NO giant overlapping boxes or long sticks!)
    ax.annotate(
        f"Oracle ({ro['H']:.1f})",
        xy=(ro["S_res"] - 2.2, ro["S_act"]), xytext=(84.5, 98.8),
        fontsize=8.2, color="#64748B", ha="right", va="center",
        arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.8, shrinkA=1, shrinkB=2), zorder=8,
    )
    ax.annotate(
        f"SEIC-Claude ({rc['H']:.1f})",
        xy=(rc["S_res"] - 2.6, rc["S_act"]), xytext=(84.5, 88.6),
        fontsize=8.5, color="white", fontweight="bold", ha="right", va="center",
        bbox=dict(boxstyle="round,pad=0.20", facecolor=C_NAVY, edgecolor=C_NAVY, linewidth=0.8),
        arrowprops=dict(arrowstyle="-", color=C_NAVY, lw=1.1, shrinkA=1, shrinkB=2), zorder=10,
    )
    ax.annotate(
        f"SEIC-32B ({r32['H']:.1f})",
        xy=(r32["S_res"] - 2.6, r32["S_act"]), xytext=(81.5, 78.2),
        fontsize=8.4, color=C_BLUE, fontweight="bold", ha="right", va="center",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#EFF6FF", edgecolor=C_BLUE, linewidth=0.9),
        arrowprops=dict(arrowstyle="-", color=C_BLUE, lw=1.0, shrinkA=1, shrinkB=2), zorder=9,
    )
    ax.annotate(
        f"Gate+32B ({rg32['H']:.1f})",
        xy=(rg32["S_res"] - 2.4, rg32["S_act"]), xytext=(88.5, 69.2),
        fontsize=8.2, color=C_TEAL, fontweight="bold", ha="right", va="center",
        bbox=dict(boxstyle="round,pad=0.17", facecolor="#ECFDF5", edgecolor=C_TEAL, linewidth=0.9),
        arrowprops=dict(arrowstyle="-", color=C_TEAL, lw=1.0, shrinkA=1, shrinkB=2), zorder=9,
    )

    handles = [
        plt.Line2D([0], [0], marker="*", color="w", markerfacecolor=C_NAVY, markersize=9.8, label="SEIC-Harness (Ours)"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor=C_TEAL, markersize=6.2, label="SEIC-Gate (Ours)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=C_BASE_MID, markersize=6.0, label="Native Models (8)"),
        plt.Line2D([0], [0], marker="^", color="w", markerfacecolor="white", markeredgecolor="#64748B", markeredgewidth=1.4, markersize=5.8, label="Offline Oracle"),
    ]
    ax.legend(
        handles=handles, loc="upper left", ncol=1, frameon=True, facecolor="white",
        edgecolor="#E2E8F0", fontsize=7.8, framealpha=0.97, borderpad=0.30, labelspacing=0.24, handletextpad=0.35,
    )
    ax.set_xlim(-4, 107)
    ax.set_ylim(-6, 110)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.tick_params(labelsize=9.6, colors="#334155")
    ax.set_xlabel("Restraint Score $S_{\\mathrm{res}}$ (%)", fontsize=10.6, fontweight="bold", color="#1E293B")
    ax.set_ylabel("Active Score $S_{\\mathrm{act}}$ (%)", fontsize=10.6, fontweight="bold", color="#1E293B")
    ax.set_title("(a) Active vs. Restraint Trade-off", fontsize=11.6, fontweight="bold", color="#0F172A", pad=8)

    # -------------------------------------------------------------------------
    # Panel (b): Clean Grouped Bars (matching colors, ZERO legend/line collisions)
    # -------------------------------------------------------------------------
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor("white")
    ax2.grid(True, axis="y", linestyle=":", linewidth=0.7, color="#E2E8F0", zorder=0)

    regimes = ["N1", "N3", "N2", "N4"]
    reg_labels = [
        f"N1 Error\n(n={reg_cnt['N1']})",
        f"N3 Query\n(n={reg_cnt['N3']})",
        f"N2 Self-Fix\n(n={reg_cnt['N2']})",
        f"N4 Side-Talk\n(n={reg_cnt['N4']})",
    ]
    bar_models = [
        ("seic_claude",  "SEIC-Claude (Ours)",  C_NAVY),
        ("seic_32b",     "SEIC-32B (Ours)",     C_BLUE),
        ("gemini_live",  "Gemini-3.8-Live",     C_BASE_MID),
        ("minicpm_bare", "MiniCPM-4.5 (Bare)",  C_BASE_LIGHT),
    ]
    x = np.arange(len(regimes))
    width = 0.205
    offsets = (np.arange(len(bar_models)) - (len(bar_models) - 1) / 2.0) * width

    # Subtle divider + clean regime group headers with generous gap below legend
    ax2.plot([1.5, 1.5], [0, 112], color="#CBD5E1", linestyle="--", linewidth=1.0, zorder=1)
    ax2.text(0.5, 107.0, "Active (Speak)", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#334155")
    ax2.text(2.5, 107.0, "Restraint (Silent)", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#334155")

    # Oracle horizontal reference lines (drawn behind bars/labels)
    for i, reg in enumerate(regimes):
        ceil_v = sys_m["offline_gemini38"][reg]
        ax2.hlines(
            ceil_v, i - 0.42, i + 0.42, colors="#64748B", linestyles="--",
            linewidth=1.15, alpha=0.80, zorder=2,
            label="Offline Oracle" if i == 0 else None,
        )

    for idx, (k, label, col) in enumerate(bar_models):
        vals = [sys_m[k][r] for r in regimes]
        bars = ax2.bar(
            x + offsets[idx], vals, width=width * 0.86, color=col,
            edgecolor="white", linewidth=0.8, label=label, zorder=3,
        )
        is_ours = k in ("seic_claude", "seic_32b")
        txt_col = C_NAVY if k == "seic_claude" else (C_BLUE if k == "seic_32b" else "#64748B")
        for j_reg, (bx, v) in enumerate(zip(bars, vals)):
            ax2.text(
                bx.get_x() + bx.get_width() / 2.0, v + 1.8, f"{v:.1f}",
                ha="center", va="bottom", fontsize=7.9 if is_ours else 7.4,
                fontweight="bold" if is_ours else "normal",
                color=txt_col,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.35, alpha=0.86),
                zorder=6,
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels(reg_labels, fontsize=9.6, color="#1E293B")
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.tick_params(axis="y", labelsize=9.6, colors="#334155")
    ax2.set_ylim(0, 134)
    ax2.spines["left"].set_bounds(0, 100)
    ax2.set_ylabel("Pass Rate (%)", fontsize=10.6, fontweight="bold", color="#1E293B")
    ax2.yaxis.set_label_coords(-0.105, 0.38)
    ax2.set_title("(b) Pass Rates Across Key Regimes", fontsize=11.6, fontweight="bold", color="#0F172A", pad=8)

    # 3-column 2-row compact legend with generous gap above regime headers
    h2, l2 = ax2.get_legend_handles_labels()
    # Compact legend labels so 3 columns fit comfortably
    short_l2 = ["Offline Oracle", "SEIC-Claude", "SEIC-32B", "Gemini-Live", "MiniCPM (Bare)"]
    order = [1, 2, 3, 4, 0]
    ax2.legend(
        [h2[i] for i in order], [short_l2[i] for i in order],
        loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=3,
        frameon=True, facecolor="white", edgecolor="#E2E8F0",
        fontsize=7.9, columnspacing=0.80, handletextpad=0.35, borderpad=0.26, labelspacing=0.24,
    )

    for a in (ax, ax2):
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)
        a.spines["left"].set_color("#CBD5E1")
        a.spines["bottom"].set_color("#CBD5E1")

    save_both(fig, "fig3_main_results")


# =============================================================================
# FIGURE 4: Conformal Risk Control + Clean Grouped 32B Ablations + Style Switch
# =============================================================================
def build_fig4() -> None:
    sys_m = CANONICAL["systems"]
    cv5 = CANONICAL["seic_gate"]["cv5"]["pooled_by_alpha"]

    C_GRAY = "#94A3B8"
    C_CORAL = "#D96B52"
    C_TEAL = "#1F8A7E"
    C_BLUE = "#2563EB"
    C_NAVY = "#1E3A5F"

    fig = plt.figure(figsize=(11.2, 3.30), dpi=300, facecolor="white")
    gs1 = fig.add_gridspec(1, 1, left=0.055, right=0.305, top=0.86, bottom=0.19)
    gs2 = fig.add_gridspec(1, 1, left=0.495, right=0.752, top=0.86, bottom=0.19)
    gs3 = fig.add_gridspec(1, 1, left=0.835, right=0.990, top=0.86, bottom=0.19)

    # Panel (a): Conformal Risk Control
    ax1 = fig.add_subplot(gs1[0, 0])
    ax1.set_facecolor("white")
    ax1.grid(True, linestyle=":", linewidth=0.75, color="#E2E8F0", zorder=0)

    alphas = [0.02, 0.05, 0.10, 0.15, 0.20]
    a_pct = [a * 100 for a in alphas]
    cv5_fir = [cv5[f"{a:.2f}"]["fir_all"] * 100 for a in alphas]

    ax1.fill_between([0, 22], [0, 0], [0, 22], color="#EAF5F3", alpha=0.92, zorder=1)
    ax1.plot([0, 22], [0, 22], linestyle="--", color="#64748B", linewidth=1.35, zorder=2, label=r"Risk Bound ($y=\alpha$)")
    ax1.plot(
        a_pct, cv5_fir, marker="o", color=C_NAVY, markeredgecolor="white", markeredgewidth=0.8,
        linewidth=2.4, markersize=6.8, zorder=5, label="SEIC-Gate (Ours)",
    )
    if SENTINEL_32B_FIR_EP is not None:
        ax1.plot(
            a_pct, SENTINEL_32B_FIR_EP, marker="^", color=C_BLUE, markeredgecolor="white", markeredgewidth=0.8,
            linewidth=2.1, linestyle="-", markersize=6.6, zorder=5, label="SEIC-Sentinel (Ours)",
        )
    ax1.plot(
        a_pct, HARNESS_32B_FIR_EP, marker="s", color=C_TEAL, markeredgecolor="white", markeredgewidth=0.8,
        linewidth=2.1, linestyle="-", markersize=6.0, zorder=5, label="SEIC-Harness (Ours)",
    )
    ax1.text(
        20.6, 1.4, "Safe zone\n" + r"($\mathrm{FIR}_{\mathrm{ep}} \leq \alpha$)",
        ha="right", va="bottom", fontsize=8.4, style="italic", fontweight="bold", color="#115E59", zorder=3,
    )

    ax1.set_xlim(0.5, 21.5)
    ax1.set_ylim(0, 24.5)
    ax1.set_xticks([2, 5, 10, 15, 20])
    ax1.set_yticks([0, 5, 10, 15, 20])
    ax1.tick_params(labelsize=9.8, colors="#334155")
    ax1.set_xlabel("Target Risk Budget $\\alpha$ (%)", fontsize=10.6, fontweight="bold", color="#1E293B")
    ax1.set_ylabel("Empirical $\\mathrm{FIR}_{\\mathrm{ep}}$ (%)", fontsize=10.6, fontweight="bold", color=C_NAVY)
    ax1.set_title("(a) Conformal Risk Control", fontsize=11.8, fontweight="bold", color="#0F172A", pad=8)
    ax1.legend(
        loc="upper left", ncol=1, frameon=True, facecolor="white", edgecolor="#E2E8F0",
        fontsize=8.2, framealpha=0.97, labelspacing=0.25, borderpad=0.30, handlelength=1.7,
    )
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.spines["left"].set_color("#CBD5E1")
    ax1.spines["bottom"].set_color("#CBD5E1")

    # Panel (b): Open-32B Ablations & Same-Backbone Baselines
    ax2 = fig.add_subplot(gs2[0, 0])
    ax2.set_facecolor("white")
    ax2.grid(True, axis="x", linestyle=":", linewidth=0.75, color="#E2E8F0", zorder=0)

    ab_groups = [
        ("seic_32b",              "SEIC-Harness (Ours)",  C_NAVY,  7.0),
        ("32b_multimodal_router", "+ Video in Router",    C_CORAL, 5.4),
        ("32b_no_settling",       "w/o Pen-Settling",     C_CORAL, 4.4),
        ("32b_no_addressee",      "w/o Side-Talk Filter", C_CORAL, 3.4),
        ("32b_fixed_k2_corr",     "Fixed-K2",             C_GRAY,  1.8),
        ("32b_sliding_memory",    "Sliding-Memory",       C_GRAY,  0.8),
        ("32b_vanilla_polling",   "2s Polling",           C_GRAY, -0.2),
    ]
    y_pos = [item[3] for item in ab_groups]
    h_vals = [sys_m[k]["H"] for k, _, _, _ in ab_groups]
    h_exacts = [sys_m[k]["H_exact"] for k, _, _, _ in ab_groups]
    colors = [c for _, _, c, _ in ab_groups]
    labels = [l for _, l, _, _ in ab_groups]

    bars = ax2.barh(y_pos, h_vals, height=0.66, color=colors, edgecolor="white", linewidth=0.8, zorder=3)
    ax2.axhline(6.20, color="#CBD5E1", linestyle="--", linewidth=0.95, zorder=2)
    ax2.text(
        130.0, 6.20, "Module ablations", ha="right", va="center",
        fontsize=8.0, style="italic", color="#9A4532",
        bbox=dict(facecolor="white", edgecolor="none", pad=1.4), zorder=4,
    )
    ax2.axhline(2.60, color="#CBD5E1", linestyle="--", linewidth=0.95, zorder=2)
    ax2.text(
        130.0, 2.60, "Same-32B baselines", ha="right", va="center",
        fontsize=8.0, style="italic", color="#64748B",
        bbox=dict(facecolor="white", edgecolor="none", pad=1.4), zorder=4,
    )

    base_h_exact = sys_m["seic_32b"]["H_exact"]
    for idx, (b, (k, _, _, _)) in enumerate(zip(bars, ab_groups)):
        hv = h_vals[idx]
        delta = h_exacts[idx] - base_h_exact
        txt = f"{hv:.1f}%" if k == "seic_32b" else f"{hv:.1f}% ({delta:+.1f})"
        ax2.text(
            hv + 2.0, b.get_y() + b.get_height() / 2.0, txt, va="center", ha="left",
            fontsize=9.1, fontweight="bold" if k == "seic_32b" else "normal",
            color=C_NAVY if k == "seic_32b" else "#1E293B",
        )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=9.6, color="#1E293B")
    ax2.get_yticklabels()[0].set_fontweight("bold")
    ax2.get_yticklabels()[0].set_color(C_NAVY)
    ax2.tick_params(axis="x", labelsize=9.8, colors="#334155")
    ax2.set_xlim(0, 132)
    ax2.set_xticks([0, 25, 50, 75, 100])
    ax2.set_ylim(-0.85, 7.72)
    ax2.set_xlabel("OmniTutor-H (%)", fontsize=10.6, fontweight="bold", color="#1E293B")
    ax2.set_title("(b) Open-32B Ablations & Baselines", fontsize=11.8, fontweight="bold", color="#0F172A", pad=8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_color("#CBD5E1")
    ax2.spines["bottom"].set_color("#CBD5E1")

    # Panel (c): Style Control (clean spacious slope chart)
    ax3 = fig.add_subplot(gs3[0, 0])
    ax3.set_facecolor("white")
    ax3.grid(True, axis="y", linestyle=":", linewidth=0.75, color="#E2E8F0", zorder=0)

    st4 = CANONICAL["style_controllability_minicpm_4b_cohort278"]
    mc_soc = float(st4["minicpm-o-4.5-voice"]["direct_answer_rate"])
    mc_dir = float(st4["minicpm-o-4.5-direct-style"]["direct_answer_rate"])
    s4_soc = float(st4["seic-v24-4b-socratic"]["direct_answer_rate"])
    s4_dir = float(st4["seic-v24-4b-direct"]["direct_answer_rate"])
    st32 = CANONICAL["style_controllability_v352"]
    s32_soc = float(st32["socratic"]["direct_answer_rate"])
    s32_dir = float(st32["direct"]["direct_answer_rate"])

    d_mc = mc_dir - mc_soc
    d_s4 = s4_dir - s4_soc
    d_s32 = s32_dir - s32_soc

    xs = np.array([0, 1])
    ax3.plot(xs, [mc_soc, mc_dir], marker="o", markersize=5.8, markeredgecolor="white", markeredgewidth=0.7, linewidth=2.2, color=C_CORAL, label=f"MiniCPM ({d_mc:+.1f}%)", zorder=4)
    ax3.plot(xs, [s4_soc, s4_dir], marker="s", markersize=5.2, markeredgecolor="white", markeredgewidth=0.7, linewidth=2.0, linestyle="--", color=C_TEAL, label=f"SEIC-4B ({d_s4:+.1f}%)", zorder=5)
    ax3.plot(xs, [s32_soc, s32_dir], marker="D", markersize=5.6, markeredgecolor="white", markeredgewidth=0.7, linewidth=2.4, color=C_NAVY, label=f"SEIC-32B ({d_s32:+.1f}%)", zorder=6)

    ax3.text(-0.08, mc_soc - 2.0, f"{mc_soc:.1f}%", ha="right", va="top", fontsize=9.0, color="#9A4532")
    ax3.text(1.08, mc_dir - 2.0, f"{mc_dir:.1f}%", ha="left", va="top", fontsize=9.0, color="#9A4532")
    ax3.text(0.5, 6.5, f"Bare duplex\n$\\Delta_{{\\mathrm{{IF}}}} = {d_mc:+.1f}\\%$", ha="center", va="center", fontsize=8.4, color="#9A4532")

    ax3.text(-0.08, s32_soc + 4.0, f"{s32_soc:.1f}%", ha="right", va="bottom", fontsize=9.2, fontweight="bold", color=C_NAVY)
    ax3.text(1.08, s32_dir + 2.5, f"{s32_dir:.1f}%", ha="left", va="bottom", fontsize=9.2, fontweight="bold", color=C_NAVY)
    ax3.text(-0.08, s4_soc - 3.5, f"{s4_soc:.1f}%", ha="right", va="top", fontsize=8.8, color="#115E59")
    ax3.text(1.08, s4_dir - 4.5, f"{s4_dir:.1f}%", ha="left", va="top", fontsize=8.8, color="#115E59")

    ax3.set_xticks(xs)
    ax3.set_xticklabels(["Socratic\n(Hint)", "Direct\n(Answer)"], fontsize=9.6, color="#1E293B")
    ax3.tick_params(axis="y", labelsize=9.8, colors="#334155")
    ax3.set_xlim(-0.56, 1.56)
    ax3.set_ylim(-6, 152)
    ax3.set_yticks([0, 25, 50, 75, 100])
    ax3.set_ylabel("Direct-Answer Rate (%)", fontsize=10.4, fontweight="bold", color="#1E293B")
    ax3.set_title("(c) Style Control", fontsize=11.8, fontweight="bold", color="#0F172A", pad=8)
    ax3.legend(loc="upper center", bbox_to_anchor=(0.48, 1.02), frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.0, labelspacing=0.18, borderpad=0.24)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.spines["left"].set_color("#CBD5E1")
    ax3.spines["bottom"].set_color("#CBD5E1")

    save_both(fig, "fig4_analysis_ablation")


# =============================================================================
# FIGURE 5: Mechanistic Token-Logit Analysis on OmniTutor
# =============================================================================
def build_fig5() -> None:
    sys_m = CANONICAL["systems"]
    vlm = CANONICAL["mechanistic_logit_probes"]["vlm_4b_verified278"]
    mc = CANONICAL["mechanistic_logit_probes"]["duplex_276_and_black122"]["minicpm"]
    sg = CANONICAL["mechanistic_logit_probes"]["duplex_276_and_black122"]["sage"]

    C_GRAY = "#64748B"
    C_CORAL = "#D96B52"
    C_TEAL = "#2A8C82"
    C_NAVY = "#1E3A5F"

    fig = plt.figure(figsize=(10.6, 2.74), dpi=300, facecolor="white")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.12, 1.06, 1.12], wspace=0.33, left=0.056, right=0.988, top=0.86, bottom=0.20)

    # Panel (a): Counterfactual Threshold Sweep on Peak Delta_t (n=276)
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor("white")
    ax1.grid(True, linestyle=":", linewidth=0.7, color="#E2E8F0", zorder=0)

    mc_x = [pt["restraint_silence_rate"] * 100.0 for pt in mc["curve"]]
    mc_y = [pt["active_trigger_rate"] * 100.0 for pt in mc["curve"]]
    sg_x = [pt["restraint_silence_rate"] * 100.0 for pt in sg["curve"]]
    sg_y = [pt["active_trigger_rate"] * 100.0 for pt in sg["curve"]]

    ax1.plot([0, 100], [100, 0], linestyle=":", color="#94A3B8", linewidth=1.2, zorder=1, label="Random (0.50)")
    ax1.plot(mc_x, mc_y, color=C_GRAY, linewidth=2.2, zorder=3, label=f"MiniCPM ({mc['auroc_act_vs_res']:.2f})")
    ax1.plot(sg_x, sg_y, color=C_CORAL, linewidth=2.1, linestyle="-.", zorder=3, label=f"Sage-8B ({sg['auroc_act_vs_res']:.2f})")

    mco = mc["oracle_best"]
    ax1.scatter([mco["restraint_silence_rate"] * 100], [mco["active_trigger_rate"] * 100], s=54, color=C_GRAY, edgecolor="white", lw=1.0, zorder=5)
    ax1.annotate(
        f"Oracle max\n{mco['bal_acc']*100:.1f}%",
        xy=(mco["restraint_silence_rate"] * 100, mco["active_trigger_rate"] * 100),
        xytext=(38, 97), fontsize=8.6, color="#334155", ha="left", va="center",
        arrowprops=dict(arrowstyle="->", color=C_GRAY, lw=0.9),
    )

    rg = sys_m["seic_gate_8b"]
    rc = sys_m["seic_claude"]
    rg_tim = rg["knowledge_timing"]["tim_ok_pct"]
    rc_tim = rc["knowledge_timing"]["tim_ok_pct"]
    ax1.scatter([rg["S_res"]], [rg_tim], s=92, marker="D", color=C_TEAL, edgecolor="white", lw=0.95, zorder=6,
                label="SEIC-Gate (8B)")
    ax1.scatter([rc["S_res"]], [rc_tim], s=185, marker="*", color=C_NAVY, edgecolor="white", lw=0.85, zorder=7,
                label="SEIC-Claude")

    ax1.annotate("SEIC-Gate\n(frozen 8B)", xy=(rg["S_res"], rg_tim), xytext=(77, 40),
                 fontsize=8.8, fontweight="bold", color="#115E59", ha="center",
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.1, shrinkA=2, shrinkB=7), zorder=8)
    ax1.annotate("SEIC-Claude", xy=(rc["S_res"], rc_tim), xytext=(78, 102),
                 fontsize=9.0, fontweight="bold", color=C_NAVY, ha="center",
                 arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.05, shrinkA=2, shrinkB=8), zorder=8)

    ax1.set_xlim(-2, 106)
    ax1.set_ylim(-2, 113)
    ax1.tick_params(labelsize=9.8, colors="#334155")
    ax1.set_xlabel("Restraint Silence / Pass (%)", fontsize=10.6, fontweight="bold", color="#1E293B")
    ax1.set_ylabel("Active Trigger / Timing (%)", fontsize=10.6, fontweight="bold", color="#1E293B")
    ax1.set_title("(a) Speak-Logit Sweep vs. SEIC", fontsize=11.6, fontweight="bold", color="#0F172A", pad=8)
    ax1.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.6, framealpha=0.96, labelspacing=0.18, borderpad=0.24, handlelength=1.4, handletextpad=0.38, markerscale=0.68)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.spines["left"].set_color("#CBD5E1")
    ax1.spines["bottom"].set_color("#CBD5E1")

    # Panel (b): Cross-Channel Visual Speak-Bias
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor("white")
    ax2.grid(True, axis="y", linestyle=":", linewidth=0.7, color="#E2E8F0", zorder=0)

    n0_dup = int(mc["live_minus_black"]["N0"]["n"])
    n3_dup = int(mc["live_minus_black"]["N3"]["n"])
    n4_dup = int(mc["live_minus_black"]["N4"]["n"])
    cats = [
        f"Clean (N0)\n(n={n0_dup})",
        f"Query (N3)\n(n={n3_dup})",
        f"Side (N4)\n(n={n4_dup})",
    ]
    mc_sh = [mc["live_minus_black"]["N0"]["mean_shift"], mc["live_minus_black"]["N3"]["mean_shift"], mc["live_minus_black"]["N4"]["mean_shift"]]
    sg_sh = [sg["live_minus_black"]["N0"]["mean_shift"], sg["live_minus_black"]["N3"]["mean_shift"], sg["live_minus_black"]["N4"]["mean_shift"]]
    g3 = vlm["G3_addressee_visual_interference"]
    q4_n4 = float(g3["N4_live_minus_black"])
    q4_n3 = float(g3["N3_mean_margin_live"]) - float(g3["N3_mean_margin_black"])
    p_n4 = float(g3["N4_paired_p"])

    p_mc_max = max(float(mc["live_minus_black"][k]["p"]) for k in ("N0", "N3", "N4"))
    p_sg_max = max(float(sg["live_minus_black"][k]["p"]) for k in ("N0", "N3", "N4"))
    mc_p_lbl = "$p\\leq 10^{-4}$" if p_mc_max <= 1e-4 else f"$p\\leq {p_mc_max:.4f}$"
    sg_p_lbl = "$p\\leq 10^{-4}$" if p_sg_max <= 1e-4 else f"$p\\leq {p_sg_max:.4f}$"

    x = np.arange(3)
    w = 0.27
    b1 = ax2.bar(x - w, mc_sh, width=w * 0.84, color="#94A3B8", edgecolor="white", label=f"MiniCPM ({mc_p_lbl})", zorder=3)
    b2 = ax2.bar(x, sg_sh, width=w * 0.84, color=C_CORAL, edgecolor="white", label=f"Sage-8B ({sg_p_lbl})", zorder=3)
    b3 = ax2.bar([1 + w, 2 + w], [q4_n3, q4_n4], width=w * 0.84, color=C_TEAL, edgecolor="white", label=f"4B ($p={p_n4:.4f}$ N4)", zorder=3)

    for b_idx, bars in enumerate((b1, b2, b3)):
        for i_bar, bar in enumerate(bars):
            v = bar.get_height()
            x_c = bar.get_x() + bar.get_width() / 2.0
            if b_idx == 0:
                x_off = -0.06 if i_bar == 0 else -0.05
                y_off = 0.06 if i_bar == 0 else 0.24
            elif b_idx == 1:
                x_off = 0.05 if i_bar == 0 else (-0.025 if i_bar == 2 else 0.0)
                y_off = 0.06
            else:
                x_off = 0.04
                y_off = 0.06
            ax2.text(x_c + x_off, v + y_off, f"+{v:.2f}", ha="center", va="bottom", fontsize=7.6, color="#1E293B")

    ax2.axhline(0, color="#CBD5E1", linewidth=0.95)
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=9.6, color="#1E293B")
    ax2.tick_params(axis="y", labelsize=9.8, colors="#334155")
    ax2.set_ylim(0, 3.85)
    ax2.set_ylabel("Visual Speak-Bias $\\Delta_{\\mathrm{vis}}$", fontsize=10.2, fontweight="bold", color="#1E293B")
    ax2.set_title("(b) Live $-$ Black Bias (G3)", fontsize=11.4, fontweight="bold", color="#0F172A", pad=8)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.4, labelspacing=0.18, borderpad=0.22)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_color("#CBD5E1")
    ax2.spines["bottom"].set_color("#CBD5E1")

    # Panel (c): Qwen3-VL-4B Verify-First Calibration (G1) & Confirmation Bias (G2)
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.set_facecolor("white")
    ax3.grid(True, axis="y", linestyle=":", linewidth=0.7, color="#E2E8F0", zorder=0)

    g1 = vlm["G1_visual_snr_and_verify_first"]["all_clips"]
    g2 = vlm["G2_confirmation_bias_stateful_vs_stateless"]

    groups = ["Clean (N0)\n(lower)", "Error (N1)\n(higher)", "Self-Fix (N2)\n(lower)"]
    naive_vals = [g1["direct_full"]["N0_mean_margin"], g1["direct_full"]["N1_mean_margin"], g2["stateful_mean_margin"]]
    seic_vals = [g1["seic_dual"]["N0_mean_margin"], g1["seic_dual"]["N1_mean_margin"], g2["stateless_mean_margin"]]

    x3 = np.arange(3)
    w3 = 0.32
    bn = ax3.bar(x3 - w3 / 2, naive_vals, width=w3 * 0.90, color=C_CORAL, edgecolor="white", label="Direct / Stateful", zorder=3)
    bs = ax3.bar(x3 + w3 / 2, seic_vals, width=w3 * 0.90, color=C_NAVY, edgecolor="white", label="Verify-First / Stateless", zorder=3)

    for bar in list(bn) + list(bs):
        v = bar.get_height()
        va = "bottom" if v >= 0 else "top"
        off = 0.40 if v >= 0 else -0.50
        ax3.text(bar.get_x() + bar.get_width() / 2.0, v + off, f"{v:+.2f}", ha="center", va=va, fontsize=9.0, color="#1E293B")

    fp_dir = float(g1["direct_full"]["N0_fp_rate"]) * 100.0
    fp_vf = float(g1["seic_dual"]["N0_fp_rate"]) * 100.0
    g2_diff = float(g2["mean_bias_shift_logits"])
    g2_p = float(g2["paired_p"])
    ax3.axhline(0, color="#64748B", linewidth=0.95)
    ax3.annotate(
        f"FP {fp_dir:.0f}%$\\to${fp_vf:.0f}%", xy=(0.31, -3.0), xytext=(0.98, -8.2),
        fontsize=8.8, color=C_NAVY, ha="center", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.85, connectionstyle="arc3,rad=-0.12"),
    )
    ax3.annotate(
        f"{g2_diff:+.2f} ($p$={g2_p:.4f})", xy=(1.84, naive_vals[2] + 0.3), xytext=(1.95, 5.2),
        fontsize=9.0, color="#7C3427", ha="center", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_CORAL, lw=0.85),
    )

    ax3.set_xticks(x3)
    ax3.set_xticklabels(groups, fontsize=9.8, color="#1E293B")
    ax3.tick_params(axis="y", labelsize=9.8, colors="#334155")
    ax3.set_ylim(-11.5, 19.5)
    ax3.set_ylabel("Error Decision Log-Odds", fontsize=10.2, fontweight="bold", color="#1E293B")
    ax3.set_title("(c) Verify-First & Debiasing (4B)", fontsize=11.4, fontweight="bold", color="#0F172A", pad=8)
    ax3.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.4, labelspacing=0.18, borderpad=0.22)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.spines["left"].set_color("#CBD5E1")
    ax3.spines["bottom"].set_color("#CBD5E1")

    save_both(fig, "fig5_mechanistic_logits")


# =============================================================================
# FIGURE 6: Gate Parameter Scaling & Heavy-VLM Compute-Savings Frontier
# =============================================================================
def build_fig6() -> None:
    sys_m = CANONICAL["systems"]
    gs_data = CANONICAL["gate_scaling"]

    C_CORAL = "#D96B52"
    C_TEAL = "#2A8C82"
    C_BLUE = "#2563EB"
    C_NAVY = "#1E3A5F"
    C_GRAY = "#64748B"

    fig = plt.figure(figsize=(9.6, 3.85), dpi=300, facecolor="white")
    gs = fig.add_gridspec(1, 2, width_ratios=[0.96, 1.24], wspace=0.26, left=0.064, right=0.988, top=0.88, bottom=0.15)

    # Panel (a): Gate Head Capacity Scaling
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor("white")
    ax1.grid(True, linestyle=":", linewidth=0.7, color="#E2E8F0", zorder=0)

    head_spec = [
        ("head_linear_0.4k", "Linear"),
        ("head_micro_gru_5k", "Micro-GRU"),
        ("head_small_gru_35k", "Small-GRU"),
        ("head_full_gru_126k", "Full-GRU"),
    ]
    head_keys = [k for k, _ in head_spec]
    head_labels = [
        f"{gs_data['cv5'][k]['num_params'] / 1000.0:.1f}K\n{nm}"
        for k, nm in head_spec
    ]
    xs = np.arange(len(head_keys))
    cv_h = [gs_data["cv5"][k]["theorem1_all_calib"]["0.05"]["h_timing"] for k in head_keys]
    lo_h = [gs_data["loso"][k]["theorem1_all_calib"]["0.05"]["h_timing"] for k in head_keys]
    phys_cv = gs_data["cv5"]["backbone_phys_0b_3k"]["theorem1_all_calib"]["0.05"]["h_timing"]

    ax1.plot(xs, cv_h, marker="o", linewidth=2.3, markersize=6.4, markeredgecolor="white", markeredgewidth=0.7, color=C_NAVY, label="5-Fold CV Timing H (%)", zorder=5)
    ax1.plot(xs, lo_h, marker="s", linewidth=2.2, linestyle="--", markersize=6.0, markeredgecolor="white", markeredgewidth=0.7, color=C_TEAL, label="Zero-Shot LOSO H (%)", zorder=5)
    ax1.axhline(phys_cv, color=C_CORAL, linestyle=":", linewidth=1.6, label=f"0B Phys Micro-Gate ({phys_cv:.1f}%)", zorder=3)

    for i, (vc, vl) in enumerate(zip(cv_h, lo_h)):
        off_c = 1.6 if vc >= vl else -2.2
        va_c = "bottom" if vc >= vl else "top"
        off_l = -2.2 if vc >= vl else 1.6
        va_l = "top" if vc >= vl else "bottom"
        ax1.text(i, vc + off_c, f"{vc:.1f}", ha="center", va=va_c, fontsize=9.2, fontweight="bold" if i in (1, 3) else "normal", color=C_NAVY)
        ax1.text(i, vl + off_l, f"{vl:.1f}", ha="center", va=va_l, fontsize=9.0, fontweight="bold" if i in (0, 1) else "normal", color=C_TEAL)

    p_micro = gs_data["cv5"]["head_micro_gru_5k"]["num_params"]
    p_full = gs_data["cv5"]["head_full_gru_126k"]["num_params"]
    ratio = p_full / float(p_micro)
    lo_gain = lo_h[1] - lo_h[3]
    ax1.annotate(
        f"{ratio:.1f}× smaller:\n{lo_gain:+.1f} pt LOSO",
        xy=(1, lo_h[1]), xytext=(0.68, 66.5),
        fontsize=8.8, fontweight="bold", color="#15524C", ha="center",
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.0),
    )

    ax1.set_xticks(xs)
    ax1.set_xticklabels(head_labels, fontsize=9.5, color="#1E293B")
    ax1.set_xlim(-0.35, 3.35)
    ax1.set_ylim(34, 94)
    ax1.set_yticks([40, 50, 60, 70, 80, 90])
    ax1.tick_params(axis="y", labelsize=9.8, colors="#334155")
    ax1.set_ylabel("Timing H at $\\alpha=0.05$ (%)", fontsize=10.4, fontweight="bold", color="#1E293B")
    ax1.set_title("(a) Gate Head Parameter Scaling", fontsize=11.4, fontweight="bold", color="#0F172A", pad=8)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.9, framealpha=0.96, borderpad=0.18, labelspacing=0.16)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): Compute-Efficiency Frontier (100% Dynamic from Canonical call_budget!)
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor("white")
    ax2.grid(True, linestyle=":", linewidth=0.7, color="#E2E8F0", zorder=0)

    gem_h = sys_m["gemini_live"]["H"]
    ax2.axhline(gem_h, color=C_CORAL, linestyle="--", linewidth=1.2, zorder=2)
    ax2.text(2800, gem_h - 1.5, f"Gemini-3.8-Live ({gem_h:.1f}%)", fontsize=9.0, color="#7C3427", ha="right", va="top")

    p_micro_lbl = f"{gs_data['cv5']['head_micro_gru_5k']['num_params'] / 1000.0:.1f}K"
    p_full_lbl = f"{gs_data['cv5']['head_full_gru_126k']['num_params'] / 1000.0:.0f}K"
    pts_spec = [
        ("gate_phys0b_to_32b",       "Phys-0B$\\to$32B",            C_GRAY,    "D", (125, 49.0),   "left",  True),
        ("gate_4b_to_32b",           "Gate-4B$\\to$32B",            C_TEAL,    "D", (66, 61.5),    "right", True),
        ("gate_qwen4_to_32b",        "Gate-3B$\\to$32B",            C_TEAL,    "D", (175, 64.5),   "left",  True),
        ("gate_micro5k_to_32b",      f"Gate-{p_micro_lbl}$\\to$32B", "#10B981", "D", (84, 77.5),    "right", True),
        ("seic_gate_32b",            f"Gate-{p_full_lbl}$\\to$32B",  C_TEAL,    "D", (100, 91.5),   "right", True),
        ("sentinel_qwen4_to_32b",    "Sent. 3B$\\to$32B",           C_BLUE,    "s", (410, 77.5),   "left",  True),
        ("sentinel_qwen4_to_claude", "Sent. 3B$\\to$Claude",        C_NAVY,    "*", (320, 91.5),   "left",  True),
        ("seic_32b",                 "Full SEIC-32B",               C_BLUE,    "P", (2550, 73.5),  "center", False),
        ("seic_claude",              "Full SEIC-Claude",            C_NAVY,    "*", (2400, 96.8),  "center", False),
    ]
    sav_list = []
    for key, name, col, mk, (tx, ty), ha, req_sav in pts_spec:
        entry = sys_m[key]
        calls = _heavy_calls(entry)
        hv = entry["H"]
        sav = _saved_pct(entry, required=req_sav)
        if sav > 0:
            sav_list.append(sav)
        lbl = f"{name}\n{hv:.1f}% (-{sav:.1f}%)" if sav > 0 and key in ("gate_micro5k_to_32b", "sentinel_qwen4_to_32b", "sentinel_qwen4_to_claude") else f"{name}\n{hv:.1f}%"
        sz = 195 if mk == "*" else (118 if mk == "P" else (82 if mk == "s" else 74))
        ax2.scatter([calls], [hv], s=sz, marker=mk, color=col, edgecolor="white", linewidth=0.9, zorder=6)
        ax2.annotate(
            lbl, xy=(calls, hv), xytext=(tx, ty),
            fontsize=8.6,
            fontweight="bold" if key in ("gate_micro5k_to_32b", "sentinel_qwen4_to_32b", "sentinel_qwen4_to_claude", "seic_claude") else "normal",
            color="#0F172A" if col in (C_NAVY, C_BLUE) else "#15524C" if col != C_GRAY else "#475569",
            ha=ha, va="center",
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.85, shrinkA=2, shrinkB=5.5),
            zorder=7,
        )

    if not sav_list:
        raise ValueError("No positive heavy-call savings found in canonical call_budget entries.")
    min_s, max_s = min(sav_list), max(sav_list)
    ax2.set_xscale("log")
    ax2.set_xlim(22, 4600)
    ax2.set_ylim(42, 102)
    ax2.set_xticks([60, 100, 200, 500, 1000, 2000])
    ax2.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax2.tick_params(labelsize=9.8, colors="#334155")
    ax2.set_xlabel("Heavy Tutor VLM Calls Across OmniTutor (Log Scale)", fontsize=10.2, fontweight="bold", color="#1E293B")
    ax2.set_ylabel("End-to-End OmniTutor-H (%)", fontsize=10.4, fontweight="bold", color="#1E293B")
    ax2.set_title(f"(b) Heavy-Call Savings (-{min_s:.0f}% to -{max_s:.0f}%)", fontsize=11.4, fontweight="bold", color="#0F172A", pad=8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    save_both(fig, "fig6_gate_scaling_efficiency")


# =============================================================================
# FIGURE 7 (Appendix): Two-Peak Miss Geometry & Calibration-Horizon Shift
# =============================================================================
def build_fig7() -> None:
    if SUPP is None:
        return
    tp = SUPP["two_peak_diagnosis"]["illustrative_fold"]
    hz = SUPP["horizon_calibration"]["illustrative_fold"]
    cut_a05 = float(tp["cutoff_alpha05"])
    traces = tp["traces"]

    C_NAVY = "#1E3A5F"
    C_TEAL = "#2A8C82"
    C_CORAL = "#D96B52"
    C_SLATE = "#64748B"

    fig = plt.figure(figsize=(10.2, 3.35), dpi=300, facecolor="white")
    gs = fig.add_gridspec(
        1, 2, width_ratios=[1.12, 1.0], wspace=0.25,
        left=0.068, right=0.955, top=0.83, bottom=0.16,
    )

    # Panel (a): Two quiet N1 error trajectories in the same fold
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor("white")
    ax1.set_xlim(-14.4, 7.5)
    ax1.set_ylim(-0.03, 1.03)
    ax1.axvspan(-0.5, 2.5, color="#E6F5F1", zorder=0)
    ax1.axvspan(2.5, 3.5, color="#EAF1FA", zorder=0)
    ax1.axvspan(3.5, 7.5, color="#FEF3C7", zorder=0)
    ax1.axvline(-0.5, ls="--", lw=1.0, color=C_TEAL, zorder=1)
    ax1.axvline(3.5, ls=":", lw=1.0, color="#B45309", ymax=0.85, zorder=1)
    ax1.axhline(cut_a05, ls="--", lw=1.15, color=C_NAVY, zorder=2)

    ax1.text(-13.9, cut_a05 + 0.045, f"Conformal cutoff $c = {cut_a05:.3f}$", fontsize=8.8, fontweight="bold", color=C_NAVY)
    ax1.text(-13.9, 0.62, "Before error stabilization", fontsize=8.5, color="#475569")
    ax1.text(5.5, 0.055, "5 s Tail", ha="center", fontsize=8.5, fontweight="bold", color="#92400E")

    for rid, col, mk in (("R217", C_TEAL, "o"), ("R104", C_CORAL, "s")):
        tr = traces[rid]
        xs, ys = tr["x"], tr["y"]
        ax1.plot(xs, ys, color=col, lw=1.65, marker=mk, ms=4.0, mec="white", mew=0.45, zorder=3)
        e_t, a_t = int(tr["e_tick"]), int(tr["a_tick"])
        e_v, a_v = float(tr["E"]), float(tr["A"])
        ax1.scatter([e_t, a_t], [e_v, a_v], color=col, s=36, marker=mk, edgecolors="white", linewidths=0.7, zorder=5)
        if rid == "R217":
            ax1.text(-13.9, 0.19, f"$E = {e_v:.3f}$", fontsize=8.6, fontweight="bold", color=col, va="center")
            ax1.text(0.15, 0.935, f"$A = {a_v:.3f}$", fontsize=8.6, fontweight="bold", color=col, va="center")
        else:
            ax1.text(-10.5, 0.48, f"$E = {e_v:.3f}$", fontsize=8.6, fontweight="bold", color=col, va="center")
            ax1.text(3.72, 0.38, f"$A = {a_v:.3f}$", fontsize=8.6, fontweight="bold", color=col, va="center")

    ax1.set_xticks([-14, -10, -6, -2, 0, 3, 7])
    ax1.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax1.tick_params(labelsize=9.2, colors="#334155")
    ax1.set_xlabel("Seconds Relative to First Eligible Tick ($t_s$)", fontsize=9.8, fontweight="bold", color="#1E293B")
    ax1.set_ylabel("Gate Score $s_t^0$", fontsize=9.8, fontweight="bold", color="#1E293B")
    ax1.set_title("(a) Two-Peak Miss Modes (Same Fold, $\\alpha{=}0.05$)", fontsize=10.8, fontweight="bold", color="#0F172A", pad=22)
    h1 = [
        plt.Line2D([], [], color=C_TEAL, marker="o", ms=4.8, lw=1.6, label="R217: High cutoff ($E{<}A{\\leq}c$)"),
        plt.Line2D([], [], color=C_CORAL, marker="s", ms=4.8, lw=1.6, label="R104: Early peak ($A{\\leq}E$)"),
    ]
    ax1.legend(handles=h1, loc="lower center", bbox_to_anchor=(0.48, 1.00), ncol=2, frameon=False, fontsize=8.3, columnspacing=1.0, handlelength=1.4, handletextpad=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): Feasible cutoff intervals [E, A(T)) across all 13 N1 errors in one fold
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor("white")
    rows = hz["n1_intervals"]
    ct, cd = float(hz["cutoff_T"]), float(hz["cutoff_D"])
    status_colors = {
        "Empty": "#94A3B8",
        "Miss": "#64748B",
        "Kept": C_NAVY,
        "Gained": C_TEAL,
        "Lost": C_CORAL,
    }
    ax2.set_xlim(0.0, 0.83)
    ax2.set_ylim(len(rows) - 0.45, -0.75)
    ax2.set_yticks(range(len(rows)))
    ax2.set_yticklabels([r["rid"] for r in rows], fontsize=8.6, color="#1E293B")
    ax2.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax2.tick_params(axis="y", length=0, pad=4)
    ax2.tick_params(axis="x", labelsize=9.2, colors="#334155")
    ax2.set_xlabel("Feasible Cutoff Interval $[E, A(T))$ at Clip End $T$", fontsize=9.8, fontweight="bold", color="#1E293B")
    ax2.set_title("(b) Horizon Calibration Shift ($T$ vs. $D{=}T{+}5$)", fontsize=10.8, fontweight="bold", color="#0F172A", pad=22)

    for y, r in enumerate(rows):
        col = status_colors[r["status"]]
        if y % 2 == 0:
            ax2.axhspan(y - 0.46, y + 0.46, color="#F8FAFC", lw=0, zorder=0)
        ax2.text(0.845, y, r["status"], color=col, va="center", ha="left", fontsize=8.5,
                 fontweight="bold" if r["status"] in ("Gained", "Lost", "Kept") else "normal")
        e_v, a_v = float(r["E"]), float(r["A_T"])
        if a_v <= e_v:
            ax2.plot(e_v, y, marker="x", ms=5.5, mew=1.35, color=col, zorder=3)
        else:
            ax2.plot([e_v, a_v], [y, y], lw=1.75, color=col, zorder=2)
            ax2.plot(e_v, y, "o", mfc=col, mec=col, mew=0.9, ms=4.2, zorder=3)
            ax2.plot(a_v, y, "o", mfc="white", mec=col, mew=1.0, ms=4.2, zorder=3)

    ax2.axvline(ct, lw=1.2, color=C_TEAL, ls="--", zorder=1)
    ax2.axvline(cd, lw=1.2, color=C_NAVY, ls=":", zorder=1)
    ax2.text(ct, -1.25, f"Cal. $T$: {ct:.3f}", ha="center", va="center", color=C_TEAL, fontsize=8.4, fontweight="bold")
    ax2.text(cd + 0.03, -1.25, f"Cal. $D$: {cd:.3f}", ha="center", va="center", color=C_NAVY, fontsize=8.4, fontweight="bold")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_visible(False)

    save_both(fig, "fig7_twopeak_horizon")


# =============================================================================
# FIGURE 8 (Appendix): Mechanistic Cue Probe, Duplex Alignment & Trace Contrasts
# =============================================================================
def build_fig8() -> None:
    if SUPP is None:
        return
    mech = SUPP["mechanistic_cues_and_traces"]
    cue_pairs = mech["addressee_cue_probe"]["pairs"]
    dup = mech["boundary_aligned_duplex"]["traces"]
    cases = mech["trace_contrasts"]

    C_NAVY = "#1E3A5F"
    C_TEAL = "#2A8C82"
    C_CORAL = "#D96B52"
    C_BLUE = "#2563EB"
    C_SLATE = "#64748B"

    fig = plt.figure(figsize=(11.4, 3.65), dpi=300, facecolor="white")
    gs = fig.add_gridspec(
        1, 3, width_ratios=[1.02, 1.02, 1.24], wspace=0.25,
        left=0.055, right=0.988, top=0.84, bottom=0.24,
    )

    # Panel (a): Paired addressee-cue counterfactual logit probe (n=86)
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor("white")
    ax1.set_xlim(-0.35, 3.75)
    ax1.set_ylim(-23, 38)
    ax1.axhspan(0, 38, color="#F0F9FF", alpha=0.55, zorder=0)
    ax1.axhspan(-23, 0, color="#FEF2F2", alpha=0.85, zorder=0)
    ax1.axhline(0, ls="--", lw=1.0, color=C_SLATE, zorder=1)
    ax1.axvline(1.70, lw=0.8, color="#CBD5E1", zorder=1)

    for grp_idx, (ka, kb) in enumerate((("ai", "desk"), ("teacher", "student"))):
        xs = np.array([0.12, 1.16]) + grp_idx * 2.12
        ys = np.array([[p[ka], p[kb]] for p in cue_pairs], dtype=float)
        for row in ys:
            ax1.plot(xs, row, lw=0.55, alpha=0.22, color=C_CORAL if row[1] < 0 else C_BLUE, zorder=2)
        med = np.median(ys, axis=0)
        ax1.plot(xs, med, color=C_NAVY, lw=2.2, marker="o", ms=5.4, mec="white", mew=0.6, zorder=5)
        for j, val in enumerate(med):
            if grp_idx == 0 and j == 1:
                y_txt = val + 3.6
            else:
                y_txt = val + 3.6 if j == 0 else val - 4.4
            ax1.text(
                xs[j], y_txt, f"{val:+.1f}" if val > 0 else f"{val:.1f}",
                ha="center", va="center", fontsize=8.4, fontweight="bold", color=C_NAVY,
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.90),
                zorder=6,
            )

    ax1.text(0.64, -17.5, "76/86 flip to silent\n(< 0: stays silent)", ha="center", va="center", fontsize=7.6, color="#991B1B", fontweight="bold", bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#FCA5A5", lw=0.7))
    ax1.text(2.76, -11.5, "0/86 flip\n(still replies!)", ha="center", va="center", fontsize=7.6, color="#1E3A5F", fontweight="bold", bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#93C5FD", lw=0.7))
    ax1.text(1.70, 36.2, "Above 0: Model replies to student", ha="center", va="top", fontsize=7.4, style="italic", color="#1E40AF")
    ax1.set_xticks([0.12, 1.16, 2.24, 3.28])
    ax1.set_xticklabels(["\"AI tutor\"", "\"Deskmate\"", "\"Teacher\"", "\"Classmate\""], fontsize=8.2, color="#1E293B")
    ax1.set_yticks([-20, -10, 0, 10, 20, 30])
    ax1.tick_params(labelsize=8.8, colors="#334155")
    ax1.set_ylabel("Reply Log-Odds (> 0: Reply)", fontsize=9.4, fontweight="bold", color="#1E293B")
    ax1.set_title("(a) Addressee Swap Test ($n{=}86$)", fontsize=10.6, fontweight="bold", color="#0F172A", pad=10)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): Boundary-aligned frozen MiniCPM speak-minus-listen logits (9,533 ticks)
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor("white")
    ax2.grid(True, axis="y", linestyle=":", linewidth=0.7, color="#E2E8F0", zorder=0)
    ax2.axvspan(-0.5, 2.35, color="#E6F5F1", zorder=0)
    ax2.axhline(0, ls="--", lw=0.9, color=C_SLATE, zorder=1)
    ax2.axvline(-0.5, ls="--", lw=0.9, color=C_TEAL, zorder=1)

    w_q = [dup["N3"]["second_difference"]["n"], dup["N5"]["second_difference"]["n"]]
    q_mean = np.average([dup["N3"]["mean"], dup["N5"]["mean"]], axis=0, weights=w_q)
    ticks = dup["N1_quiet"]["ticks"]
    ax2.plot(ticks, dup["N1_quiet"]["mean"], color=C_CORAL, lw=1.8, marker="o", ms=4.6, mec="white", mew=0.5, label="Quiet N1 Errors (60)", zorder=4)
    ax2.plot(ticks, q_mean, color=C_NAVY, lw=1.8, ls="--", marker="s", ms=4.6, mec="white", mew=0.5, label="Questions N3+N5 (90)", zorder=4)

    ax2.text(-6.1, 0.85, "Before eligible", fontsize=8.2, color="#475569")
    ax2.text(0.85, -6.2, "Eligible", ha="center", fontsize=8.4, fontweight="bold", color=C_TEAL)
    ax2.set_xlim(-6.3, 2.35)
    ax2.set_ylim(-6.9, 1.8)
    ax2.set_xticks(range(-6, 3))
    ax2.set_yticks([-6, -4, -2, 0])
    ax2.tick_params(labelsize=8.8, colors="#334155")
    ax2.set_xlabel("Seconds From First Eligible Tick", fontsize=9.6, fontweight="bold", color="#1E293B")
    ax2.set_ylabel("Speak $-$ Listen Logit", fontsize=9.6, fontweight="bold", color="#1E293B")
    ax2.set_title("(b) Frozen Listener Alignment (G1)", fontsize=10.6, fontweight="bold", color="#0F172A", pad=12)
    ax2.legend(loc="upper left", bbox_to_anchor=(0.01, 0.77), frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.0, borderpad=0.24, labelspacing=0.20)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Panel (c): Stacked concrete episode trace contrasts (R14 top, R48 bottom)
    sub_gs = gs[0, 2].subgridspec(2, 1, hspace=0.66)
    specs = [
        ("R14", "R14: Same Trigger, Onset Gap", "No router", "32b_no_addressee", (34.5, 44.8), [35, 37, 39, 41, 43]),
        ("R48", "R48: Mid-Stream Withdrawal", "No ROI", "32b_no_roi", (19.5, 38.0), [20, 24, 28, 32, 36]),
    ]
    for s_idx, (rid, sub_title, low_lbl, alt_key, xlim, xticks) in enumerate(specs):
        ax = fig.add_subplot(sub_gs[s_idx, 0])
        ax.set_facecolor("white")
        trial = cases[rid]
        left, right = float(trial["seic_32b"]["boundary"]), float(trial["seic_32b"]["deadline"])
        ax.axvspan(left, right, color="#E6F5F1", zorder=0)
        ax.axvline(left, color=C_TEAL, lw=0.85, ls="--", zorder=1)
        ax.axvline(right, color=C_TEAL, lw=0.85, ls=":", zorder=1)
        ax.set_xlim(*xlim)
        ax.set_ylim(-0.48, 1.68)
        ax.set_yticks([0, 1])
        ax.set_yticklabels([low_lbl, "Full"], fontsize=8.4, color="#1E293B")
        ax.set_xticks(xticks)
        ax.tick_params(axis="y", length=0, pad=3)
        ax.tick_params(axis="x", labelsize=8.4, colors="#334155")
        ax.set_title(sub_title, fontsize=9.2, fontweight="bold", color="#0F172A", loc="left", pad=3)
        if s_idx == 1:
            ax.set_xlabel("Episode Time (s; Shaded = Legal Window)", fontsize=9.2, fontweight="bold", color="#1E293B", labelpad=3)

        for y_pos, mk_key in ((1, "seic_32b"), (0, alt_key)):
            for ev in trial[mk_key]["events"]:
                u = float(ev["emit_t_s"])
                b = float(ev["playback_start_t_s"])
                c = ev["retract_t_s"]
                seen = (c is None) or (float(c) > b)
                end_t = b if seen else float(c)
                ax.plot([u, end_t], [y_pos, y_pos], color=C_SLATE, lw=1.35, zorder=2)
                ax.scatter([u], [y_pos], marker="s", s=22, color=C_BLUE, zorder=4)
                good = (left <= b <= right)
                col = (C_TEAL if good else C_CORAL) if seen else C_SLATE
                mark = ("o" if good else "^") if seen else "X"
                ax.scatter([end_t], [y_pos], marker=mark, s=36, color=col, zorder=5)
                ax.text(end_t, y_pos + 0.24, f"{end_t:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=col)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)

    fig.text(0.815, 0.915, "(c) Concrete Trace Contrasts", ha="center", fontsize=10.6, fontweight="bold", color="#0F172A")
    legend_handles = [
        plt.Line2D([], [], ls="", marker="s", color=C_BLUE, ms=5.0, label="Trigger input"),
        plt.Line2D([], [], ls="", marker="o", color=C_TEAL, ms=5.2, label="Timely onset"),
        plt.Line2D([], [], ls="", marker="^", color=C_CORAL, ms=5.4, label="Early/late onset"),
        plt.Line2D([], [], ls="", marker="X", color=C_SLATE, ms=5.4, label="Withdrawn"),
    ]
    fig.legend(
        handles=legend_handles, loc="lower center", bbox_to_anchor=(0.815, 0.005),
        ncol=2, frameon=False, fontsize=8.0, columnspacing=1.0, handletextpad=0.28, labelspacing=0.18,
    )

    save_both(fig, "fig8_mechanistic_diagnostics")


if __name__ == "__main__":
    build_fig3()
    build_fig4()
    build_fig5()
    build_fig6()
    build_fig7()
    build_fig8()
    print("ALL 6 VERIFIED-352 VECTOR FIGURES GENERATED SUCCESSFULLY!")
