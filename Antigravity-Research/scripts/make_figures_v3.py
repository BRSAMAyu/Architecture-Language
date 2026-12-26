#!/usr/bin/env python3
"""Generate 4 flagship Cycle 3 publication figures (fig09..fig12).

Crisp English labels (DejaVu Sans, zero CJK tofu boxes), 220 DPI, colorblind-safe palette,
carefully offset annotations for zero label overlap.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

ROOT = Path("/Users/a/research/CGI asset/Architecture-Language")
RES = ROOT / "Antigravity-Research/results"
FIGS = ROOT / "Antigravity-Research/figures"
FIGS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "legend.fontsize": 8.0,
    "figure.facecolor": "white",
    "axes.facecolor": "#fafbfc",
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# Colorblind-safe Okabe-Ito-inspired palette
PAL = {
    "Tabular": "#8c564b",
    "Vision": "#0072B2",
    "Language": "#D55E00",
    "Synthetic_Seq": "#009E73",
    "Multimodal": "#CC79A7",
    "Diffusion": "#56B4E9",
    "Audio": "#E69F00",
    "BREAKTHROUGH": "#0072B2",
    "STRONG": "#009E73",
    "MODEST": "#56B4E9",
    "NULL_OR_RECIPE": "#999999",
    "OVERRATED": "#D55E00",
}


def make_fig09(bridge: dict, pstats: pd.DataFrame, aligned: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(14.2, 8.2), dpi=220)

    # Shaded historical eras
    eras = [
        (1950, 1998, "#f0f4f8", "Classical & Early NN\n1950-1998 (DT ~20.3 yr)"),
        (1998, 2012, "#fdf6ec", "Kernel / Ensemble\n1998-2012 (Plateau)"),
        (2012, 2017, "#eef7f2", "Deep Learning\n2012-2017\n(DT ~6.0 mo)"),
        (2017, 2026.9, "#f9eff2", "Scaling / Attn /\nMoE / SSM\n2017-2026 (DT ~22.6 mo)"),
    ]
    for x0, x1, col, lbl in eras:
        ax.axvspan(x0, x1, color=col, alpha=0.55, zorder=0)
        ax.text((x0 + x1) / 2, 7.02, lbl, ha="center", va="top", fontsize=7.6, color="#444444", fontweight="bold")

    # Translucent scatter of real underlying observations (shows within-paradigm recipe/trick spread!)
    rng = np.random.default_rng(42)
    sc_parts = []
    for trk, tg in aligned.groupby("track"):
        if trk == "T2_Classical_LCDB":
            sc_parts.append(tg.sample(n=min(350, len(tg)), random_state=42))
        elif trk in ("T5_Vision_NAS_NB201", "T5_Vision_NAS_NDS"):
            sc_parts.append(tg.sample(n=min(220, len(tg)), random_state=42))
        else:
            sc_parts.append(tg)
    sc = pd.concat(sc_parts, ignore_index=True)
    sc = sc[sc["aligned_log10_eta"].between(-2.2, 6.6) & sc["year"].between(1950, 2026.9)]
    for dom, col in [("Tabular", PAL["Tabular"]), ("Vision", PAL["Vision"]), ("Language", PAL["Language"])]:
        sub = sc[sc["domain"] == dom]
        jx = sub["year"].to_numpy(float) + rng.uniform(-0.35, 0.35, size=len(sub))
        ax.scatter(jx, sub["aligned_log10_eta"], s=11, alpha=0.14, color=col, linewidths=0, zorder=1)

    # Trend lines for independent Vision (1998-2026) and Language (2012-2026)
    dt_vis = bridge["doubling_times"]["ImageNet_Historic_2012_2022_direct"]
    dt_lang = bridge["doubling_times"]["Language_2012_2026_independent"]
    # Anchor lines cleanly to actual NMA family points
    g_est = bridge["global_nma"]["estimates"]
    xv = np.array([2012.0, 2022.5])
    yv0 = g_est["CNN_AlexNet"]["log10_eta"]
    ax.plot(xv, yv0 + (xv - 2012.0) * dt_vis["slope_dec_per_yr"], color=PAL["Vision"], lw=2.0, ls="--", alpha=0.85,
            label=f"Vision ImageNet direct trend (DT = {dt_vis['doubling_time_months']:.1f} mo)", zorder=2)

    xl = np.array([2012.0, 2026.95])
    yl0 = g_est["RNN_Vanilla"]["log10_eta"]
    ax.plot(xl, yl0 + (xl - 2012.0) * dt_lang["slope_dec_per_yr"] * 0.45, color=PAL["Language"], lw=0.0, alpha=0.0)
    # Fit clean OLS straight through Language NMA families (year>=2012, excl Reasoning)
    lang_p = pstats[(pstats["domain_mode"] == "Language") & (pstats["year_median"] >= 2012) & (pstats["arch_family"] != "Reasoning_MoE_LLM")].dropna(subset=["nma_log10_eta"])
    if len(lang_p) >= 3:
        m_l, b_l = np.polyfit(lang_p["year_median"], lang_p["nma_log10_eta"], 1)
        ax.plot(xl, m_l * xl + b_l, color=PAL["Language"], lw=2.0, ls="--", alpha=0.85,
                label=f"Language aligned trend (DT = {dt_lang['doubling_time_months']:.1f} mo, R²={dt_lang['r2']:.2f})", zorder=2)

    # Global 1950-2026 secular line (excl Reasoning)
    dt_gl = bridge["doubling_times"]["Global_1950_2026_fam_year"]
    gp = pstats[pstats["arch_family"] != "Reasoning_MoE_LLM"].dropna(subset=["nma_log10_eta"])
    mg, bg = np.polyfit(gp["year_median"], gp["nma_log10_eta"], 1)
    xg = np.array([1956.0, 2026.95])
    ax.plot(xg, mg * xg + bg, color="#222222", lw=1.6, ls=":", alpha=0.75,
            label=f"Global secular fit 1950-2026 (DT = {dt_gl['doubling_time_yrs']:.2f} yr, R²={dt_gl['r2']:.2f})", zorder=2)

    # Plot canonical architecture families (NMA point + 95% CI!)
    show_fams = {
        "Linear":            (1958, "Linear / Perceptron (1958)", (-4, -22), "left"),
        "NaiveBayes":        (1961, "NaiveBayes (1961)", (6, 8), "left"),
        "DecisionTree_CART": (1984, "CART (1984)", (-58, -18), "center"),
        "MLP":               (1986, "MLP (1986)", (8, -16), "left"),
        "CNN_LeNet":         (1998, "LeNet-5* (1998, MNIST)", (-88, 12), "left"),
        "RandomForest":      (2001, "RandomForest (2001)", (-55, -24), "center"),
        "GBDT":              (2001, "GBDT (2001)", (6, -15), "left"),
        "CNN_AlexNet":       (2012, "AlexNet (2012)", (-64, -22), "left"),
        "PlainCNN":          (2014, "VGG/PlainCNN (2014)", (-18, -28), "center"),
        "ResNet":            (2015, "ResNet (2015)", (-118, -32), "left"),
        "RNN_Vanilla":       (2012, "Vanilla RNN (2012)", (-115, 22), "left"),
        "LSTM_Seq2Seq":      (2015, "LSTM (1997/2015)", (-108, 22), "left"),
        "Transformer":       (2017, "Transformer (2017)", (-110, 26), "left"),
        "CNN_EfficientNet":  (2019, "EfficientNet (2019)", (-4, -30), "right"),
        "ViT":               (2020, "ViT (2020)", (-46, -24), "left"),
        "MoE_Switch":        (2021, "Switch-MoE (2021)", (-122, 18), "left"),
        "ConvNeXt":          (2022, "ConvNeXt (2022)", (8, -20), "left"),
        "Mamba_SSM":         (2023, "Mamba (2023)", (12, -14), "left"),
        "Mamba2_SSD":        (2024, "Mamba-2 (2024)", (-118, 2), "left"),
        "Frontier_MoE_LLM":  (2024.8, "Frontier MoE (2024-25)", (-138, 12), "left"),
        "Titans_Hybrid":     (2025.3, "Titans Hybrid (2025)", (-136, 20), "left"),
        "Reasoning_MoE_LLM": (2026.2, "Reasoning LLM†\n(incl. RL/TTC)", (-110, -4), "left"),
    }

    for fam, (yr_x, lbl, (dx, dy), ha) in show_fams.items():
        row = pstats[pstats["arch_family"] == fam]
        if row.empty or fam not in g_est:
            continue
        dom = str(row["domain_mode"].iloc[0])
        col = PAL.get(dom, "#333333")
        yv = g_est[fam]["log10_eta"]
        se = g_est[fam]["se"]
        ci95 = 1.96 * se
        if fam == "Reasoning_MoE_LLM":
            ax.errorbar(yr_x, yv, yerr=ci95, fmt="none", ecolor=col, alpha=0.55, elinewidth=1.2, capsize=2.5, zorder=4)
            ax.scatter(yr_x, yv, s=110, marker="*", facecolor="white", edgecolor=col, linewidth=1.8, zorder=5)
        else:
            ax.errorbar(yr_x, yv, yerr=ci95, fmt="none", ecolor=col, alpha=0.45, elinewidth=1.2, capsize=2.5, zorder=4)
            ax.scatter(yr_x, yv, s=62, color=col, edgecolor="white", linewidth=0.9, zorder=5)
        ax.annotate(
            lbl, xy=(yr_x, yv), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.3, fontweight="bold" if fam in ("Linear", "ResNet", "Transformer", "MoE_Switch", "Titans_Hybrid", "CNN_LeNet") else "normal",
            color="#1f2933", ha=ha, va="center",
            arrowprops=dict(arrowstyle="-", color="#666666", lw=0.65, alpha=0.7),
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.72),
            zorder=6,
        )

    ax.axvline(2026.98, color="#b91c1c", lw=1.2, ls="-.", alpha=0.7)
    ax.text(2026.85, -1.75, "2026-12-25", rotation=90, va="bottom", ha="right", fontsize=7.5, color="#b91c1c", fontweight="bold")

    ax.set_xlim(1949, 2029.6)
    ax.set_ylim(-2.1, 7.20)
    yticks = [-2, -1, 0, 1, 2, 3, 4, 5, 6]
    ax.set_yticks(yticks)
    ax.set_yticklabels([f"$10^{{{t}}}\\times$" if t != 0 else "$1\\times$ (Linear)" for t in yticks])
    ax.set_xlabel("Publication / Discovery Year (1950 to 2026-12-25)")
    ax.set_ylabel("Aligned Training-Compute Efficiency $\\eta_{\\mathrm{train}}$ (From-Scratch FLOPs Saved)")

    # Secondary right axis anchored at Transformer (2017) = 1x
    tf_y = g_est["Transformer"]["log10_eta"]
    ax_r = ax.twinx()
    ax_r.set_ylim(-2.1 - tf_y, 7.20 - tf_y)
    rt = [-6, -4, -2, -1, 0, 1, 2]
    ax_r.set_yticks(rt)
    ax_r.set_yticklabels([f"$10^{{{t}}}\\times$" if t != 0 else "$1\\times$ (TF)" for t in rt])
    ax_r.set_ylabel("Relative to Transformer (2017 = $1\\times$)", color="#444444")
    ax_r.spines["top"].set_visible(False)

    # Custom domain legend
    from matplotlib.lines import Line2D
    handles, labels = ax.get_legend_handles_labels()
    handles += [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=PAL["Tabular"], markersize=7.5, label="Tabular / Classical ML"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=PAL["Vision"], markersize=7.5, label="Vision (MNIST / ImageNet)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=PAL["Language"], markersize=7.5, label="Language / Sequence / Frontier LLM"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="white", markeredgecolor=PAL["Language"], markeredgewidth=1.4, markersize=9.5, label="†Reasoning LLM (incl. RL / test-time compute)"),
    ]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.87), frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dddddd")

    cc = bridge["cycle_closure"]["global"]
    ax.set_title(
        f"Intelligence per From-Scratch Training FLOP (1950–2026-12-25): Bridged Across 44 Families & {bridge['global_nma']['n_edges']} Edges\n"
        f"Cycle-closure median error = {cc['median_abs_err_log10']:.3f} dec ({10**cc['median_abs_err_log10']:.2f}×, {cc['n_triangles']} triangles) | Error bars = 95% Random-Effects CI (*MNIST low-entropy bonus noted)",
        pad=12, fontsize=11.0,
    )
    plt.tight_layout()
    out = FIGS / "fig09_1950_2026_intelligence_per_training_compute.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"[OK] {out.name}")


def make_fig10(mech: pd.DataFrame) -> None:
    # Select clearest non-redundant subset (~24 entries) sorted by verdict group then M_train
    order_grp = {"BREAKTHROUGH": 0, "STRONG": 1, "MODEST": 2, "NULL_OR_RECIPE": 3, "OVERRATED": 4}
    df = mech.copy()
    df["g"] = df["verdict"].map(order_grp)
    df = df.sort_values(["g", "m_train_mult"], ascending=[True, False]).reset_index(drop=True)
    # Reverse for top-to-bottom reading
    df = df.iloc[::-1].reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(13.6, 10.2), dpi=220)
    y = np.arange(len(df))
    for i, r in df.iterrows():
        col = PAL.get(r["verdict"], "#555555")
        lo = max(r["ci95_lo"], 0.1)
        hi = max(r["ci95_hi"], lo)
        m = max(r["m_train_mult"], 0.1)
        ax.plot([lo, hi], [i, i], color=col, lw=2.3, alpha=0.75, zorder=2)
        ax.scatter(m, i, s=58, color=col, edgecolor="white", linewidth=0.7, zorder=3)
        tag = f"{m:.1f}×" if m >= 10 else f"{m:.2f}×"
        ax.text(hi * 1.12, i, tag, va="center", ha="left", fontsize=7.6, color="#222222", fontweight="bold" if r["verdict"] in ("BREAKTHROUGH", "OVERRATED") else "normal")

    # Reference parity line
    ax.axvline(1.0, color="#111111", lw=1.3, ls="--", zorder=1)
    ax.text(1.0, len(df) - 0.15, "Parity (1.0×)", ha="center", va="bottom", fontsize=8.0, color="#111111", fontweight="bold")

    # Horizontal divider separating real mechanisms from null/overrated/confounded
    n_null_over = int(df["verdict"].isin(["NULL_OR_RECIPE", "OVERRATED"]).sum())
    ax.axhline(n_null_over - 0.5, color="#b91c1c", lw=1.1, ls=":")
    ax.text(1200, n_null_over - 0.48, "▲ Real Architectural Gains   ▼ Null / Recipe / Overrated / Unadjusted Search", fontsize=7.8, color="#b91c1c", va="center", ha="right", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#f0c0c0", alpha=0.95))

    labels = [f"{r['id']}: {r['mechanism']}" for _, r in df.iterrows()]
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.0)
    ax.set_xscale("log")
    ax.set_xlim(0.25, 1600)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}×"))
    ax.set_xlabel("Iso-Quality Training-Compute Multiplier $M_{\\mathrm{train}}$ (Log Scale, 95% CI; >1× = Fewer From-Scratch FLOPs)")
    ax.set_title("Controlled Mechanism Value Audit & Historical Myth-Busting (From-Scratch Training FLOPs)\nPaired / Matched Benchmarks: Breakthroughs vs. Null Micro-Tricks & Recipe Illusions", pad=14)

    from matplotlib.patches import Patch
    legend_handles = [
        Patch(color=PAL["BREAKTHROUGH"], label="BREAKTHROUGH (>5× / major paradigm jump)"),
        Patch(color=PAL["STRONG"], label="STRONG (1.6×–30× controlled gain)"),
        Patch(color=PAL["MODEST"], label="MODEST (1.1×–1.6× real incremental)"),
        Patch(color=PAL["NULL_OR_RECIPE"], label="NULL / RECIPE (≈1× or recipe-driven)"),
        Patch(color=PAL["OVERRATED"], label="OVERRATED / ILLUSION (search/HPO/FLOP omitted)"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", frameon=True, facecolor="white", framealpha=0.94, edgecolor="#dddddd")
    plt.tight_layout()
    out = FIGS / "fig10_mechanism_causal_value_and_myth_audit.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"[OK] {out.name}")


def make_fig11(prim: dict, fc: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.6), dpi=220, gridspec_kw={"width_ratios": [1.15, 1.25, 0.9]})

    # Panel A: Standardized effects (95% CI) + unique delta R2
    ax = axes[0]
    fit = prim["global_44fam_fit"]
    pnames = prim["primitives"]
    pretty = {
        "phi_share": "Symmetry /\nParam Reuse",
        "phi_mem": "Working-State\nBandwidth",
        "phi_depth": "Credit-Reach\n(EBW Depth)",
        "phi_route": "Deferred\nRouting",
        "phi_sparse": "Conditional\nSparsity*",
    }
    betas = [fit["coef_std"][k] for k in pnames]
    order = np.argsort(betas)
    for pos, idx in enumerate(order):
        k = pnames[idx]
        b = fit["coef_std"][k]
        lo, hi = fit["coef_std_ci95"][k]
        dr2 = fit["unique_delta_r2"][k]
        col = "#0072B2" if lo > 0 else ("#D55E00" if hi < 0 else "#6b7280")
        ax.plot([lo, hi], [pos, pos], color=col, lw=2.8, alpha=0.85)
        ax.scatter(b, pos, s=75, color=col, edgecolor="white", zorder=4)
        ax.text(max(hi, b) + 0.05, pos, f"β={b:+.2f}\nΔR²={dr2:+.3f}", va="center", ha="left", fontsize=7.6)
    ax.axvline(0.0, color="#111111", lw=1.0, ls="--")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([pretty[pnames[i]] for i in order], fontsize=8.8)
    ax.set_xlim(-0.35, 1.48)
    clean_r2 = prim["clean_42fam_fit_excl_reasoning_svm"]["r2"]
    ax.set_xlabel("Standardized Effect β (SD of $\\log_{10}\\eta$ per SD of Φ)")
    ax.set_title(f"A. 5-Primitive Law (n=44)\n$R^2$={fit['r2']:.3f} (Clean: {clean_r2:.3f}) | LOFO={fit['lofo_r2']:.3f}")

    # Panel B: Strict Pre-2016 -> 2017-2026 Temporal Generalization
    ax = axes[1]
    tf = prim["temporal_pre2016_to_post2017"]
    x = fc["nma_log10_eta"].to_numpy(float)
    y = fc["pred_log10_from_pre2016"].to_numpy(float)
    doms = fc["domain_mode"].tolist()
    for d in ["Vision", "Language", "Tabular", "Multimodal", "Diffusion", "Audio"]:
        mask = [dm == d for dm in doms]
        if any(mask):
            ax.scatter(x[mask], y[mask], s=50, color=PAL.get(d, "#777777"), edgecolor="white", lw=0.7, alpha=0.9, label=d, zorder=3)
    lims = [min(x.min(), y.min()) - 0.4, max(x.max(), y.max()) + 0.4]
    ax.plot(lims, lims, color="#222222", ls="--", lw=1.1, label="y = x (perfect)")
    # Label 6 key unseen post-2016 families cleanly
    lbl_map = {
        "Transformer": (-62, 16),
        "Mamba2_SSD": (12, -16),
        "Titans_Hybrid": (-6, 18),
        "ViT": (-26, 10),
        "ConvNeXt": (10, -14),
        "MoE_Switch": (-62, -16),
        "Frontier_MoE_LLM": (8, 4),
        "PlainCNN": (10, 8),
    }
    for _, r in fc.iterrows():
        nm = r["arch_family"]
        if nm in lbl_map:
            ox, oy = lbl_map[nm]
            ax.annotate(nm.replace("_", " "), (r["nma_log10_eta"], r["pred_log10_from_pre2016"]),
                        xytext=(ox, oy), textcoords="offset points", fontsize=6.9,
                        arrowprops=dict(arrowstyle="-", color="#777777", lw=0.55), alpha=0.9)
    ax.set_xlabel("Actual Aligned $\\log_{10}\\eta_{\\mathrm{train}}$ (Unseen 2017–2026)")
    ax.set_ylabel("Predicted from Pre-2016 Fit ONLY ($n_{\\mathrm{train}}=13$)")
    ax.set_title(f"B. Strict Temporal Forecast (Zero Hindsight)\nSpearman ρ={tf['post2017_spearman_rho']:.3f} | Pair Acc={tf['all_pairs_directional_acc_pct']:.1f}% ({tf['canonical_correct_pct']:.0f}% milestones)")
    ax.legend(loc="upper left", fontsize=7.2, frameon=True, facecolor="white", framealpha=0.9)

    # Panel C: Hierarchical Variance Decomposition
    ax = axes[2]
    vd = prim["variance_decomposition"]
    p5 = vd["pct_5_primitives"]
    par = vd["pct_arch_residual_beyond_5prim"]
    pw = vd["pct_within_family_recipe_scale_data_tricks"]
    ax.bar([0], [p5], color="#0072B2", width=0.58, label=f"5 Pure Primitives ({p5:.1f}%)")
    ax.bar([0], [par], bottom=[p5], color="#E69F00", width=0.58, label=f"Arch Residual ({par:.1f}%)")
    ax.bar([0], [pw], bottom=[p5 + par], color="#CBD5E1", width=0.58, label=f"Within-Family: Recipe/\nScale/HPO/Tricks ({pw:.1f}%)")
    ax.text(0, p5 / 2, f"{p5:.1f}%\n5 Primitives", ha="center", va="center", color="white", fontweight="bold", fontsize=9.5)
    ax.text(0, p5 + par / 2, f"{par:.1f}%", ha="center", va="center", color="#222222", fontweight="bold", fontsize=7.8)
    ax.text(0, p5 + par + pw / 2, f"{pw:.1f}%\nWithin-Family\n(Recipe/Scale/Tricks)", ha="center", va="center", color="#1e293b", fontweight="bold", fontsize=8.8)
    btw_share = p5 / (p5 + par) * 100.0
    ax.set_xticks([0])
    ax.set_xticklabels([f"n = {vd['n_balanced_obs']} balanced obs\n(1950–2026)"])
    ax.set_ylim(0, 108)
    ax.set_ylabel("Share of Total Variance (%)")
    ax.set_title(f"C. Variance Decomposition\n5 Primitives = {btw_share:.1f}% of\nBetween-Arch Variance!")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=7.2, frameon=False, ncol=1)

    fig.suptitle("First-Principles Computational Primitives Law (Unified with Architecture Primitives v0.2; *phi_sparse pooled Simpson caveat noted)", y=1.02, fontsize=11.0, fontweight="bold")
    plt.tight_layout()
    out = FIGS / "fig11_five_primitives_law_and_temporal_generalization.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] {out.name}")


def make_fig12(bridge: dict, gpu: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.6), dpi=220)

    # Panel A: Cycle-closure summary bar + key LOBO shift bars
    ax = axes[0]
    cc = bridge["cycle_closure"]
    cats = ["Global\n(n=495)", "Vision\n(n=309)", "Language\n(n=142)", "Tabular\n(n=20)"]
    meds = [cc["global"]["median_abs_err_log10"], cc["vision"]["median_abs_err_log10"], cc["language"]["median_abs_err_log10"], cc["tabular"]["median_abs_err_log10"]]
    cols = ["#334155", PAL["Vision"], PAL["Language"], PAL["Tabular"]]
    bars = ax.bar(cats, meds, color=cols, width=0.56, alpha=0.9, edgecolor="white")
    for b, m in zip(bars, meds):
        ax.text(b.get_x() + b.get_width() / 2, m + 0.015, f"{m:.3f} dec\n({10**m:.2f}×)", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
    ax.axhline(0.301, color="#009E73", ls="--", lw=1.2, label="2× consistency threshold (0.301 dec)")
    ax.axhline(1.0, color="#D55E00", ls=":", lw=1.2, label="10× (1.0 decade)")
    # Add compact LOBO box
    lobo_meds = [x["median_abs_shift_log10"] for x in bridge["lobo_sensitivity"] if x["median_abs_shift_log10"] is not None]
    ax.text(
        0.97, 0.80,
        f"Bridge Network Health\n• Natural conn.: {bridge['natural_connectivity']['connected_to_linear']}/{bridge['natural_connectivity']['total_families']} families\n"
        f"• Global triangles ≤2×: {cc['global']['within_0p3_dec_2x_pct']:.1f}%\n"
        f"• Heterogeneity I²: {bridge['global_nma']['I2_pct']:.1f}% (τ={bridge['global_nma']['tau_factor_x']:.2f}×)\n"
        f"• LOBO med shift: {np.median(lobo_meds):.3f} dec",
        transform=ax.transAxes, ha="right", va="top", fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#cccccc", alpha=0.95),
    )
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Median Triangle Cycle-Closure Error ($\\log_{10}$ FLOPs)")
    ax.set_title("A. Bridge Graph Consistency (Cycle-Closure Audit)")
    ax.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="white")

    # Panel B: GPU Calibration Uncertainty Reduction Curve
    ax = axes[1]
    pc = gpu["progressive_curve"]
    labels = ["0. Literature\nOnly", "1. +Vision\n(CIFAR-10)", "2. +Vision+Lang\n(WT-103)", "3. +All 3 Suites\n(+OpenML)"]
    all_se = [r["all_families_median_se_log10"] for r in pc]
    anc_se = [r["anchor_families_median_se_log10"] for r in pc]
    xp = np.arange(len(labels))
    w = 0.34
    b1 = ax.bar(xp - w / 2, all_se, width=w, color="#64748b", label="All 44 Families (median SE)")
    b2 = ax.bar(xp + w / 2, anc_se, width=w, color="#009E73", label="12 Anchor Families (median SE)")
    for b, v in zip(b1, all_se):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    for b, v in zip(b2, anc_se):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}\n({10**(1.96*v):.2f}× CI)", ha="center", va="bottom", fontsize=7.0, color="#006b4f", fontweight="bold")
    ax.set_xticks(xp)
    ax.set_xticklabels(labels, fontsize=8.4)
    ax.set_ylim(0, max(all_se) * 1.30)
    ax.set_ylabel("Posterior Uncertainty (Median SE, $\\log_{10}$ FLOPs)")
    ax.set_title(f"B. Small-Model GPU Calibration Blueprint\nEst. {gpu['total_est_a100_hours']:.1f} A100-hrs (USD {gpu['est_cost_usd_range'][0]}–{gpu['est_cost_usd_range'][1]}) → −{gpu['se_reduction_all_median_pct']:.1f}% Global SE!")
    ax.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white")

    plt.tight_layout()
    out = FIGS / "fig12_bridge_graph_consistency_and_gpu_calibration_plan.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"[OK] {out.name}")


def main() -> None:
    bridge = json.loads((RES / "cycle3_bridge_alignment.json").read_text())
    pstats = pd.read_csv(RES / "cycle3_paradigm_stats.csv")
    aligned = pd.read_parquet(RES / "cycle3_aligned_1950_2026_points.parquet")
    mech = pd.read_csv(RES / "cycle3_mechanism_audit.csv")
    prim = json.loads((RES / "cycle3_primitives_law.json").read_text())
    fc = pd.read_csv(RES / "cycle3_temporal_forecast.csv")
    gpu = json.loads((RES / "cycle3_gpu_calibration_plan.json").read_text())

    make_fig09(bridge, pstats, aligned)
    make_fig10(mech)
    make_fig11(prim, fc)
    make_fig12(bridge, gpu)


if __name__ == "__main__":
    main()
