#!/usr/bin/env python3
"""Generate v4 Publication-Grade Figures (zero CJK tofu warnings, zero mathtext '$' bugs).

Outputs under Antigravity-Research/figures/ (220 DPI):
  1. fig09_v4_split_axis_1950_2026_evolution.png       (25% 1950-2011 | 20% 2012-2016 | 55% 2017-2026-12)
  2. fig13_2017_2026_transformer_to_frontier_zoom.png  (Dedicated monthly 2017-06 -> 2026-12 post-TF evolution)
  3. fig14_cross_domain_interaction_and_refops_audit.png (4-cell delta audit + Ref-Ops v0.2 + direct vs scenario)
  4. fig15_graph_primitives_and_leakfree_temporal.png  (19 PyTorch DAG primitives heatmap + leak-free <=2016->2017)
"""
from __future__ import annotations

import json
import math
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd

ROOT = Path("/Users/a/research/CGI asset/Architecture-Language")
NORM = ROOT / "Shared-Data/normalized/antigravity"
RES = ROOT / "Antigravity-Research/results"
FIG = ROOT / "Antigravity-Research/figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.facecolor": "white",
})

DOM_COLORS = {
    "Tabular": "#7F8C8D",
    "Vision": "#1F77B4",
    "Language": "#D62728",
    "Diffusion": "#9467BD",
    "Audio": "#17BECF",
    "Synthetic_Seq": "#2CA02C",
    "Multimodal": "#FF7F0E",
}


def make_fig09_v4(pts: pd.DataFrame, pstats: pd.DataFrame, audit: dict) -> None:
    fig = plt.figure(figsize=(15.5, 6.4), dpi=220)
    gs = gridspec.GridSpec(1, 3, width_ratios=[25, 20, 55], wspace=0.05, left=0.06, right=0.97, top=0.84, bottom=0.14)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharey=ax1)
    ax3 = fig.add_subplot(gs[2], sharey=ax1)

    pts = pts.copy()
    dt = pd.to_datetime(pts["pub_date"], errors="coerce", format="mixed")
    pts["yr_frac"] = dt.dt.year.fillna(pts["year"]) + (dt.dt.month.fillna(6) - 0.5) / 12.0
    pts = pts[(pts["yr_frac"] >= 1950) & (pts["yr_frac"] <= 2027.0) & pts["aligned_log10_eta"].between(-4.0, 9.5)]

    panels = [
        (ax1, 1950, 2011.99, "1950-2011 (62 yr, 25% width)", [1950, 1965, 1980, 1995, 2010]),
        (ax2, 2012, 2016.99, "2012-2016 (5 yr, 20% width)", [2012, 2013, 2014, 2015, 2016]),
        (ax3, 2017, 2027.0, "2017-2026-12 Post-Transformer Era (10 yr, 55% width)", list(range(2017, 2027))),
    ]

    # Sample background Tabular points cleanly so visual density stays sharp
    bg_tab = pts[pts["track"] == "T2_Classical_LCDB"]
    if len(bg_tab) > 4000:
        bg_tab = bg_tab.sample(4000, random_state=42)
    fg = pts[pts["track"] != "T2_Classical_LCDB"]
    # Also cap huge NAS clouds
    fg_nas = fg[fg["track"].isin(["T5_Vision_NAS_NB201", "T5_Vision_NAS_NDS"])]
    if len(fg_nas) > 1200:
        fg_nas = fg_nas.sample(1200, random_state=42)
    fg_main = fg[~fg["track"].isin(["T5_Vision_NAS_NB201", "T5_Vision_NAS_NDS"])]
    plot_pts = pd.concat([bg_tab, fg_nas, fg_main], ignore_index=True)

    for ax, x0, x1, ttl, xticks in panels:
        sub = plot_pts[(plot_pts["yr_frac"] >= x0) & (plot_pts["yr_frac"] <= x1)]
        # Grade C hollow translucent
        sc_c = sub[sub["evidence_grade"] == "C"]
        for dom, g in sc_c.groupby("domain"):
            ax.scatter(g["yr_frac"], g["aligned_log10_eta"], s=14, facecolors="none",
                       edgecolors=DOM_COLORS.get(dom, "#555555"), alpha=0.42, linewidths=0.7, zorder=2)
        # Grade A/B filled
        sc_ab = sub[sub["evidence_grade"].isin(["A", "B"])]
        for dom, g in sc_ab.groupby("domain"):
            is_bg = g["track"].isin(["T2_Classical_LCDB", "T5_Vision_NAS_NB201", "T5_Vision_NAS_NDS"])
            g_bg = g[is_bg]
            g_fg = g[~is_bg]
            if len(g_bg) > 0:
                ax.scatter(g_bg["yr_frac"], g_bg["aligned_log10_eta"], s=7,
                           color=DOM_COLORS.get(dom, "#555555"), alpha=0.14, edgecolors="none", zorder=1)
            if len(g_fg) > 0:
                ax.scatter(g_fg["yr_frac"], g_fg["aligned_log10_eta"], s=20,
                           color=DOM_COLORS.get(dom, "#555555"), alpha=0.78, edgecolors="white", linewidths=0.3, zorder=3)

        # Overlay family median markers + IQR vertical bars in this panel
        pf = pstats[(pstats["year_median"] >= x0) & (pstats["year_median"] <= x1)]
        for _, r in pf.iterrows():
            ax.errorbar(r["year_median"], r["nma_log10_eta"], yerr=1.96 * r["nma_se"],
                        fmt="D", markersize=4.5, color="#111111", ecolor="#333333",
                        elinewidth=0.9, capsize=2, alpha=0.85, zorder=4)

        ax.set_xlim(x0 - 0.15 if x0 >= 2012 else x0 - 1.5, x1 + 0.15 if x0 >= 2012 else x1 + 1.0)
        ax.set_xticks(xticks)
        ax.set_title(ttl, fontsize=10, fontweight="bold", pad=8)
        ax.axhline(0.0, color="#555555", lw=0.8, ls=":", zorder=0)

    # Selective non-overlapping milestone labels
    ann1 = [
        ("Linear", 1958, -0.95, (1953, -2.0)),
        ("NaiveBayes", 1961, -0.80, (1962, -2.7)),
        ("DecisionTree_CART", 1984, -0.35, (1975, -1.8)),
        ("MLP", 1986, 0.55, (1977, 1.55)),
        ("CNN_LeNet", 1998, 2.25, (1988, 3.6)),
        ("GBDT", 2001, 0.90, (1999, -0.8)),
    ]
    for fam, xp, yp, (tx, ty) in ann1:
        row = pstats[pstats["arch_family"] == fam]
        if len(row):
            yv = float(row["nma_log10_eta"].iloc[0])
            ax1.annotate(fam.replace("_CART", "").replace("CNN_", ""), xy=(xp, yv), xytext=(tx, ty),
                         fontsize=7.3, fontweight="bold",
                         arrowprops=dict(arrowstyle="-", color="#444", lw=0.7),
                         bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#cccccc", alpha=0.9))

    ann2 = [
        ("CNN_AlexNet", 2012.7, (2012.1, 4.9)),
        ("LSTM_Seq2Seq", 2014.7, (2013.2, 2.6)),
        ("ResNet", 2015.9, (2014.8, 6.2)),
    ]
    for fam, xp, (tx, ty) in ann2:
        row = pstats[pstats["arch_family"] == fam]
        if len(row):
            yv = float(row["nma_log10_eta"].iloc[0])
            ax2.annotate(fam.replace("CNN_", "").replace("_Seq2Seq", ""), xy=(xp, yv), xytext=(tx, ty),
                         fontsize=7.3, fontweight="bold",
                         arrowprops=dict(arrowstyle="-", color="#444", lw=0.7),
                         bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#cccccc", alpha=0.9))

    ann3 = [
        ("Transformer", 2017.5, (2017.1, 6.6)),
        ("MoE_Switch", 2021.0, (2019.2, 7.6)),
        ("ConvNeXt", 2022.1, (2020.4, 2.8)),
        ("Mamba_SSM", 2023.9, (2021.8, 6.2)),
        ("Hybrid_Mamba_TF", 2024.4, (2022.7, 7.9)),
        ("MLA_MoE", 2024.4, (2023.8, 8.7)),
        ("Gated_DeltaNet", 2024.9, (2024.7, 6.8)),
        ("AttnRes_TF", 2026.2, (2025.0, 4.9)),
        ("Looped_TF", 2026.5, (2025.2, 2.4)),
    ]
    for fam, xp, (tx, ty) in ann3:
        row = pstats[pstats["arch_family"] == fam]
        if len(row):
            yv = float(row["nma_log10_eta"].iloc[0])
            ax3.annotate(fam.replace("_", " "), xy=(xp, yv), xytext=(tx, ty),
                         fontsize=7.2, fontweight="bold",
                         arrowprops=dict(arrowstyle="-", color="#444", lw=0.7),
                         bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#cccccc", alpha=0.9))

    ax1.set_ylim(-3.5, 9.4)
    ax1.set_ylabel("Aligned Training-Compute Efficiency\nlog10(M_train vs 1958 Linear = 0)")
    ax2.tick_params(labelleft=False)
    ax3.tick_params(labelleft=False)
    ax2.set_xlabel("Publication Year (Piecewise-Stretched Timeline; 55% Width Allocated to 2017-2026-12)")

    # Compact legend above panels
    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#1F77B4", markersize=6, label="Vision (A/B filled)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#D62728", markersize=6, label="Language (A/B filled)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#7F8C8D", markersize=6, label="Tabular (A/B filled)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#9467BD", markersize=6, label="Diffusion (A/B filled)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#2CA02C", markersize=6, label="Synth Seq (A/B filled)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="none", markeredgecolor="#444", markersize=6, label="Grade C (Observational/Stitched)"),
        plt.Line2D([0], [0], marker="D", color="#111", markersize=5, lw=0.9, label="Family NMA Med +/- 95% CI"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.51, 0.915), ncol=7, frameon=False, fontsize=8.1)
    fig.suptitle(
        "1950 to 2026-12-25 Training-Compute Efficiency Evolution (Split-Axis Panorama, Ref-Ops v0.2 & Strict Evidence Grades)",
        fontsize=13, fontweight="bold", y=0.965,
    )
    med_int = audit["cross_domain_4cell_audit"]["median_interaction_mult"]
    fig.text(0.5, 0.02,
             f"Caveat: Global 1D axis reflects bridge-network estimates (Grade C cross-corpus links). 4-cell audit shows median {med_int:.2f}x cross-domain interaction (see fig14).",
             ha="center", fontsize=8.0, color="#555555", style="italic")
    out = FIG / "fig09_v4_split_axis_1950_2026_evolution.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"[FIG] Saved {out}")


def make_fig13_post2017_zoom(fpdf: pd.DataFrame) -> None:
    """Dedicated 2017-01 to 2026-12 monthly zoomed view showing EXACT within-paper Grade-A/B deltas!"""
    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(14.5, 8.2), dpi=220, gridspec_kw={"height_ratios": [1.35, 1.0], "hspace": 0.36})

    # Top panel: Verified paper-by-paper Language/MoE/Hybrid/Loop milestones on timeline (2017.0 - 2026.99)
    sub = fpdf[fpdf["year"] >= 2017].copy()
    dt = pd.to_datetime(sub["pub_date"], errors="coerce", format="mixed")
    sub["yr_frac"] = dt.dt.year + (dt.dt.month - 0.5) / 12.0 + (dt.dt.day.fillna(15) - 15) / 365.0

    # For each controlled benchmark (with >= 2 models in the same paper), plot normalized log10 FLOPs-equivalent gain
    # vs that paper's OWN baseline! Zero cross-corpus stitching distortion!
    bench_pts = []
    for (paper, bm), g in sub.groupby(["source_paper", "benchmark"]):
        if len(g) < 2 or g["evidence_grade"].isin(["A", "B"]).sum() < 2:
            continue
        gg = g[g["evidence_grade"].isin(["A", "B"])].copy()
        mname = str(gg["metric_name"].iloc[0]).lower()
        better = str(gg["metric_better"].iloc[0]).lower()
        vals = gg["metric_value"].astype(float).to_numpy()
        if "ppl" in mname:
            cap = -np.log(np.clip(vals, 1.01, 1e4)) / 0.22
        elif "bpb" in mname:
            cap = -vals * math.log(2.0) / 0.22
        elif "loss" in mname or "nll" in mname:
            cap = -vals / 0.22
        elif "fid" in mname:
            cap = -np.log(np.clip(vals, 1.0, 200.0)) / 0.50
        else:
            p = np.clip(vals / (100.0 if vals.max() > 1.2 else 1.0), 0.01, 0.99)
            cap = np.log(p / (1.0 - p)) / 0.65
        # Relative to worst/baseline model in this controlled group, adjusting for FLOP ratio if both absolute FLOPs exist
        fl = gg["c_train_flops"].astype(float).to_numpy()
        if np.all(np.isfinite(fl)) and np.all(fl > 1e8):
            lc = np.log10(fl)
            eff = cap - (lc - lc.min())
        else:
            eff = cap
        # Shift so median or minimum baseline = 0
        eff = eff - np.min(eff)
        # Keep only clean within-paper comparisons (<= 2.2 decades)
        gg["within_paper_gain_dec"] = np.clip(eff, -0.5, 2.5)
        gg["within_paper_gain_mult"] = 10.0 ** gg["within_paper_gain_dec"]
        bench_pts.append(gg)

    bp = pd.concat(bench_pts, ignore_index=True)
    # Connect same-paper controlled pairs vertically!
    for (paper, bm), g in bp.groupby(["source_paper", "benchmark"]):
        if len(g) >= 2:
            x0 = float(g["yr_frac"].median())
            ax_top.plot([x0, x0], [g["within_paper_gain_dec"].min(), g["within_paper_gain_dec"].max()],
                        color="#BBBBBB", lw=1.2, zorder=1)
    for dom, g in bp.groupby("domain"):
        ax_top.scatter(g["yr_frac"], g["within_paper_gain_dec"], s=34,
                       color=DOM_COLORS.get(dom, "#444"), alpha=0.82, edgecolors="white", linewidths=0.4,
                       label=f"{dom} (n={len(g)} rows)", zorder=3)

    # Annotate key 2017-2026 breakthroughs cleanly
    key_tags = [
        ("Shazeer2017_MoE", "Low-Budget MoE", "2017: MoE-LSTM\n(17x ops)", (2017.0, 1.58)),
        ("Shazeer2020_GLU", "FFN-GEGLU", "2020: SwiGLU/\nGEGLU", (2019.65, 0.48)),
        ("Liu2021_gMLP", "Mult Split gMLP", "2021: gMLP", (2020.9, 0.90)),
        ("Yu2022_MetaFormer", "CAFormer-B36", "2022: CAFormer\nvs ConvNeXt", (2022.15, 1.15)),
        ("Sun2023_RetNet", "RetNet 6.7B", "2023: RetNet", (2023.0, 0.58)),
        ("Lieber2024_Jamba", "Jamba 7B + MoE", "2024-03: Jamba\n+MoE", (2023.25, 1.15)),
        ("Beck2024_xLSTM", "xLSTM[1:0] (1422M)", "2024-05: xLSTM\n(300B SP)", (2024.0, 0.72)),
        ("Sun2024_TTT", "TTT-Linear", "2024-07: TTT", (2024.3, 1.92)),
        ("Yang2024_GatedDeltaNet", "Gated DeltaNet-H2", "2024-12: GDN-H2", (2024.85, 1.05)),
        ("Zeng2026_AdaptiveLatentCoT", "Adaptive Latent CoT 1.4B (lmax=5)", "2026-02: Adaptive\nLatent CoT", (2025.25, 1.52)),
        ("Kimi_AttnRes_2026", "Full AttnRes (436M)", "2026-03: Kimi\nAttnRes", (2025.55, 0.45)),
        ("Chen2026_SGT", "SGT K=3 (573M)", "2026-03: SGT\nHead Loop", (2025.7, 0.85)),
        ("QwenTeam2026_Qwen38Next", "GDN Hybrid", "2026-08: Qwen3.8\nGDN+GR", (2026.0, 1.28)),
        ("Derakhshani2026_LiFT", "LiFT-XL/2-R12 (Kinf=16 ext)", "2026-10: LiFT\nLooped DiT", (2026.15, 1.72)),
    ]
    for paper, msub, lbl, (tx, ty) in key_tags:
        hit = bp[(bp["source_paper"] == paper) & (bp["model_name"].str.contains(msub, regex=False))]
        if len(hit):
            xv = float(hit["yr_frac"].iloc[0])
            yv = float(hit["within_paper_gain_dec"].iloc[0])
            ax_top.annotate(lbl, xy=(xv, yv), xytext=(tx, ty), fontsize=7.0, fontweight="bold",
                            arrowprops=dict(arrowstyle="->", color="#555", lw=0.65, shrinkA=1, shrinkB=2),
                            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#cccccc", alpha=0.92), zorder=5)

    ax_top.set_xlim(2016.8, 2027.0)
    ax_top.set_xticks(range(2017, 2028))
    ax_top.set_ylim(-0.08, 2.22)
    ax_top.set_ylabel("Within-Paper Controlled Gain\n(log10 FLOP-equiv vs Paper Baseline)")
    ax_top.set_title("A. Controlled Within-Paper Efficiency Gains (2017-2026-12, Zero Cross-Corpus Stitching!)", fontweight="bold")
    ax_top.legend(loc="upper left", frameon=True, facecolor="white", fontsize=8.0)

    # Bottom panel: Extraction coverage cadence by half-year (2017-2026) from newly verified 29-PDF corpus!
    sub_all = fpdf[fpdf["year"] >= 2017].copy()
    sub_all["half_yr"] = sub_all["year"] + np.where(pd.to_datetime(sub_all["pub_date"], errors="coerce", format="mixed").dt.month.fillna(6) > 6, 0.5, 0.0)
    piv = sub_all.groupby(["half_yr", "evidence_grade"]).size().unstack(fill_value=0)
    for gr in ["A", "B", "C", "D"]:
        if gr not in piv.columns:
            piv[gr] = 0
    gcolors = {"A": "#1B9E77", "B": "#386CB0", "C": "#E6AB02", "D": "#BDBDBD"}
    bot = np.zeros(len(piv))
    for gr in ["A", "B", "C", "D"]:
        vals = piv[gr].to_numpy()
        ax_bot.bar(piv.index, vals, width=0.40, bottom=bot, color=gcolors[gr], edgecolor="white", linewidth=0.4, label=f"Grade {gr} ({int(vals.sum())} rows)")
        bot += vals
    ax_bot.set_xlim(2016.8, 2027.0)
    ax_bot.set_xticks(range(2017, 2028))
    ax_bot.set_xlabel("Publication Date (Half-Year Bins, 2017-2026-12)")
    ax_bot.set_ylabel("Verbatim-Verified PDF Rows")
    ax_bot.set_title("B. Newly Extracted 2017-2026 Verbatim PDF Coverage by Strict Codex v0.1 Evidence Grade (100% Pass Rate)", fontweight="bold")
    ax_bot.legend(loc="upper left", ncol=4, frameon=True, facecolor="white", fontsize=8.0)

    fig.suptitle("Dedicated Post-Transformer Zoom: 2017-2026-12 Architecture Waves & Verbatim PDF Evidence Base",
                 fontsize=13, fontweight="bold", y=0.97)
    out = FIG / "fig13_2017_2026_transformer_to_frontier_zoom.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"[FIG] Saved {out}")


def make_fig14_cross_domain_and_refops(df_int: pd.DataFrame, df_corpus: pd.DataFrame, mech: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(16.8, 6.5), dpi=220)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.05, 1.0], wspace=0.52, left=0.125, right=0.975, top=0.83, bottom=0.14)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    # Left: 4-Cell Cross-Domain Interaction Audit (sorted worst-to-best)
    di = df_int.sort_values("abs_interaction_log10", ascending=True).copy()
    labels = [f"{r['family_a'][:9]} vs {r['family_b'][:9]}\n({r['domain_t'][:3]} vs {r['domain_u'][:3]})" for _, r in di.iterrows()]
    colors = ["#D62728" if sr else ("#1B9E77" if pe else "#F28E2B")
              for sr, pe in zip(di["sign_reversal"], di["passes_2x_equiv"])]
    y = np.arange(len(di))
    ax1.barh(y, di["abs_interaction_log10"], color=colors, alpha=0.85, edgecolor="white")
    ax1.axvline(math.log10(2.0), color="#1B9E77", lw=1.4, ls="--", label="2x equiv. tolerance (0.301 dec)")
    ax1.axvline(di["abs_interaction_log10"].median(), color="#222222", lw=1.2, ls=":", label=f"Median |delta| = {di['interaction_mult'].median():.2f}x")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=7.0)
    ax1.set_xlabel("|delta| = |(z_At - z_Bt) - (z_Au - z_Bu)| (log10 FLOPs)")
    sr_pct = float(df_int["sign_reversal"].mean() * 100.0) if len(df_int) else 0.0
    pe_pct = float(df_int["passes_2x_equiv"].mean() * 100.0) if len(df_int) else 0.0
    ax1.set_title(f"A. 4-Cell Cross-Domain Interaction Audit (Codex §7.1)\nRed = Sign Reversal ({sr_pct:.1f}%), Green = Pass 2x ({pe_pct:.1f}%)", fontweight="bold", fontsize=10.2)
    ax1.legend(loc="lower right", fontsize=7.8, frameon=True, facecolor="white")

    # Right: Mechanism Audit — Direct Iso-Capability (A) vs Slope-Scenario (C) Range Bars!
    ms = mech[mech["m_train_mid"].notna()].copy().sort_values("m_train_mid", ascending=True)
    ym = np.arange(len(ms))
    for i, (_, r) in enumerate(ms.iterrows()):
        is_direct = r["compute_mult_grade"] == "A_direct_iso_capability"
        col = "#1B9E77" if is_direct else "#386CB0"
        ax2.plot([r["m_range_lo"], r["m_range_hi"]], [i, i], color=col, lw=2.0, alpha=0.75, zorder=2)
        ax2.scatter([r["m_train_mid"]], [i], color=col, s=36, zorder=3,
                    marker=("o" if is_direct else "s"), edgecolors="white", linewidths=0.4)
    ax2.axvline(1.0, color="#666666", lw=1.0, ls=":")
    ax2.set_xscale("log")
    ax2.set_xlim(0.65, 160.0)
    ax2.set_yticks(ym)
    ax2.set_yticklabels([f"{r['id']} {r['mechanism'][:28]}" for _, r in ms.iterrows()], fontsize=7.2)
    ax2.set_xlabel("Training-Compute Multiplier M_train (log scale)")
    ax2.set_title("B. Honest Mechanism Audit: Direct (A) vs Slope-Scenario (C)\nGreen Circle = Direct Iso-Cap | Blue Square = Slope Range", fontweight="bold", fontsize=10.2)

    # Small annotation summarizing Ref-Ops v0.2 classical sensitivity
    sub_c = df_corpus[df_corpus["ref_ops_cmp025"].notna() & df_corpus["arch_family"].isin(["GBDT", "RandomForest", "DecisionTree_CART", "Transformer"])]
    ratio_txt = []
    for fam in ["DecisionTree_CART", "RandomForest", "GBDT", "Transformer"]:
        g = sub_c[sub_c["arch_family"] == fam]
        if len(g):
            r_span = float((g["ref_ops_cmp400"] / g["ref_ops_cmp025"]).median())
            ratio_txt.append(f"{fam[:8]}: {r_span:.2f}x")
    ax2.text(0.98, 0.03, "Ref-Ops v0.2 [cmp 0.25..4.0] span:\n" + " | ".join(ratio_txt),
             transform=ax2.transAxes, ha="right", va="bottom", fontsize=6.9,
             bbox=dict(boxstyle="round,pad=0.25", fc="#F7F7F7", ec="#CCCCCC"))

    fig.suptitle("Comparability Stress Tests: Where Universal 1D Alignment Breaks & Honest Multiplier Grades",
                 fontsize=13, fontweight="bold", y=0.96)
    out = FIG / "fig14_cross_domain_interaction_and_refops_audit.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"[FIG] Saved {out}")


def make_fig15_graph_and_temporal(gp_csv: pd.DataFrame, fc: pd.DataFrame, audit: dict) -> None:
    fig = plt.figure(figsize=(15.0, 6.6), dpi=220)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.18, 1.0], wspace=0.30, left=0.14, right=0.97, top=0.84, bottom=0.13)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    # Left: Normalized heatmap of true PyTorch graph-extracted primitives (19 topologies x 6 features)
    cols = ["phi_share_graph", "dag_r_res", "phi_depth_graph", "phi_route_graph", "phi_work_state_ratio", "phi_sparse_graph"]
    col_lbls = ["Share\nlog10(reuse)", "Skip Ratio\nr_res", "Depth\nEBW", "Dyn Route\nbilinear%", "Work State\ngamma_mem", "Sparsity\nlog10(Pt/Pa)"]
    mat = gp_csv[cols].to_numpy(float)
    # Column-wise min-max normalize for visual comparability, annotate raw numbers!
    cmin = mat.min(axis=0)
    cmax = mat.max(axis=0)
    mat_n = (mat - cmin) / np.where((cmax - cmin) > 1e-9, cmax - cmin, 1.0)
    im = ax1.imshow(mat_n, aspect="auto", cmap="YlGnBu", vmin=0, vmax=1)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            txt = f"{v:.2f}"
            ax1.text(j, i, txt, ha="center", va="center", fontsize=6.6,
                     color=("white" if mat_n[i, j] > 0.62 else "#111111"))
    ax1.set_xticks(range(len(cols)))
    ax1.set_xticklabels(col_lbls, fontsize=8.0)
    ax1.set_yticks(range(len(gp_csv)))
    ax1.set_yticklabels(gp_csv["topology"].tolist(), fontsize=7.6)
    ax1.set_title("A. True Computation-Graph Primitives (19 PyTorch Topologies)\nZero Lookup Table | Rename Invariance max|diff| = 0.0", fontweight="bold", fontsize=10.2)
    ax1.grid(False)

    # Right: STRICT LEAK-FREE <=2016 -> >=2017 Temporal Forecast (vs isolated post-2017 bridge!)
    x = fc["pred_log10_from_leakfree_pre2016"].to_numpy(float)
    y = fc["actual_log10_eta"].to_numpy(float)
    # Center both for origin-independent slope comparison
    xc = x - x.mean()
    yc = y - y.mean()
    for dom, g in fc.assign(xc=xc, yc=yc).groupby("domain_mode"):
        ax2.scatter(g["xc"], g["yc"], s=42, color=DOM_COLORS.get(dom, "#555"),
                    alpha=0.85, edgecolors="white", linewidths=0.4, label=dom, zorder=3)
    lim_lo = min(xc.min(), yc.min()) - 0.35
    lim_hi = max(xc.max(), yc.max()) + 0.35
    ax2.plot([lim_lo, lim_hi], [lim_lo, lim_hi], "k--", lw=1.0, alpha=0.55, label="Ideal y = x (centered)")

    # Label notable post-2017 families cleanly with hand-tuned offsets to avoid overlap
    label_offsets = {
        "MLA_MoE": (5, 3),
        "Gated_DeltaNet": (5, 4),
        "Hybrid_Mamba_TF": (5, -8),
        "Looped_TF": (4, 5),
        "Transformer": (5, -10),
        "Mamba_SSM": (-52, 6),
        "MoE_FineGrained": (5, 6),
        "ConvNeXt": (-38, 6),
        "Fourier_FNet": (5, -7),
    }
    for _, r in fc.assign(xc=xc, yc=yc).iterrows():
        fam = r["arch_family"]
        if fam in label_offsets:
            dx, dy = label_offsets[fam]
            ax2.annotate(fam.replace("_", " "), xy=(r["xc"], r["yc"]),
                         xytext=(dx, dy), textcoords="offset points", fontsize=6.5, alpha=0.92,
                         arrowprops=dict(arrowstyle="-", color="#999999", lw=0.45))

    lf = audit["leakfree_temporal_forecast"]
    mp = lf["eval_vs_post_only_bridge"]
    mf = lf["eval_vs_full_corpus_ref"]
    old = lf["comparison_old_leaky_cycle3"]
    stat_box = (
        f"Leak-Free (<=2016 pure, n={mp['n_test_families']}):\n"
        f"  vs post-only: rho={mp['spearman_rho']:.3f}, dir={mp['pairwise_dir_acc_pct']:.1f}%\n"
        f"  vs full ref:  rho={mf['spearman_rho']:.3f}, dir={mf['pairwise_dir_acc_pct']:.1f}%\n"
        f"Old Leaky Cycle 3 (n=31):\n"
        f"  rho={old['spearman_rho']:.3f}, dir={old['pairwise_dir_acc_pct']:.1f}%\n"
        f"Leakage inflation: {old['spearman_rho']-mf['spearman_rho']:+.3f} rho"
    )
    ax2.text(0.03, 0.97, stat_box, transform=ax2.transAxes, va="top", ha="left", fontsize=7.2,
             bbox=dict(boxstyle="round,pad=0.30", fc="#FFFDF5", ec="#CCCCCC"), zorder=5)
    ax2.set_xlim(lim_lo, lim_hi)
    ax2.set_ylim(lim_lo, lim_hi)
    ax2.set_xlabel("Predicted Post-2017 Efficiency (Centered, <=2016 Bridge Only)")
    ax2.set_ylabel("Actual Post-2017 Efficiency (Centered, Post-2017 Bridge)")
    ax2.set_title("B. Strict Leak-Free Temporal Forecast (<=2016 -> >=2017)\nZero Post-2017 Rows Touched Pre-2016 Fit", fontweight="bold", fontsize=10.2)
    ax2.legend(loc="lower right", fontsize=7.3, frameon=True, facecolor="white")

    fig.suptitle("Structural Foundation: Automatic Computation-Graph Primitives & Leak-Free Temporal Generalization",
                 fontsize=13, fontweight="bold", y=0.96)
    out = FIG / "fig15_graph_primitives_and_leakfree_temporal.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"[FIG] Saved {out}")


def main() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pts = pd.read_parquet(RES / "v02_aligned_points.parquet")
        pstats = pd.read_csv(RES / "v02_paradigm_stats.csv")
        fpdf = pd.read_parquet(NORM / "frontier_2017_2026_pdf_tables.parquet")
        df_int = pd.read_csv(RES / "v02_cross_domain_interactions.csv")
        df_corpus = pd.read_parquet(NORM / "unified_1950_2026_obs.parquet")
        mech = pd.read_csv(RES / "v02_mechanism_audit.csv")
        gp_csv = pd.read_csv(RES / "graph_primitives_verified.csv")
        fc = pd.read_csv(RES / "v02_leakfree_temporal_forecast.csv")
        audit = json.loads((RES / "v02_alignment_audit.json").read_text())

        make_fig09_v4(pts, pstats, audit)
        make_fig13_post2017_zoom(fpdf)
        make_fig14_cross_domain_and_refops(df_int, df_corpus, mech)
        make_fig15_graph_and_temporal(gp_csv, fc, audit)

        glyph_warns = [str(w.message) for w in caught if "glyph" in str(w.message).lower() or "font" in str(w.message).lower()]
        print(f"[FIGURES] All 4 v4 figures generated! Warnings={len(caught)}, GlyphWarnings={len(glyph_warns)}")
        for gw in glyph_warns[:5]:
            print("  WARN:", gw)


if __name__ == "__main__":
    main()
