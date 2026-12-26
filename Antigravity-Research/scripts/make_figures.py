#!/usr/bin/env python3
"""Generate 5 publication-grade figures for Cycle 1 Independent Findings."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path("/Users/a/research/CGI asset/Architecture-Language")
NORM = ROOT / "Shared-Data/normalized/antigravity"
RES = ROOT / "Antigravity-Research/results"
FIG = ROOT / "Antigravity-Research/figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 180,
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def fig01_database_coverage() -> None:
    audit = json.loads((RES / "data_audit_summary.json").read_text())
    panel = pd.read_parquet(ROOT / "Antigravity-Research/data/modeling_panel.parquet")
    lit_path = NORM / "literature_index.parquet"

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # Left: Observations by regime (log scale)
    reg_counts = panel.groupby("regime").size().sort_values(ascending=True)
    colors = plt.cm.viridis(np.linspace(0.2, 0.85, len(reg_counts)))
    axes[0].barh(reg_counts.index, reg_counts.values, color=colors)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Modeling Panel Observations (log scale)")
    axes[0].set_title("A. Multi-Paradigm Modeling Panel\n(n = {:,})".format(len(panel)))
    for i, v in enumerate(reg_counts.values):
        axes[0].text(v * 1.15, i, f"{v:,}", va="center", fontsize=8)

    # Middle: Modality share (unique datasets + rows)
    mod_stats = panel.groupby("modality").agg(rows=("record_id", "size"), fam=("family_group", "nunique"))
    mod_stats = mod_stats.sort_values("rows", ascending=False)
    axes[1].bar(mod_stats.index, mod_stats["rows"], color="#2b6cb0")
    axes[1].set_yscale("log")
    axes[1].set_ylabel("Observations (log scale)")
    axes[1].set_title("B. Modality Coverage (7 Modalities)")
    axes[1].tick_params(axis="x", rotation=30)
    for i, (m, r) in enumerate(mod_stats.iterrows()):
        axes[1].text(i, r["rows"] * 1.25, f"{int(r['fam'])} fam", ha="center", fontsize=8)

    # Right: Historical timeline (Epoch AI + literature index if ready)
    if lit_path.exists():
        lit = pd.read_parquet(lit_path)
        yrs = lit["year"].dropna()
        yrs = yrs[(yrs >= 1950) & (yrs <= 2026)]
        axes[2].hist(yrs, bins=np.arange(1950, 2030, 5), color="#c05621", edgecolor="white", alpha=0.88)
        axes[2].set_title(f"C. Literature Index Timeline\n(n = {len(lit):,} dedup papers, 1943–2026)")
    else:
        epoch = pd.read_parquet(NORM / "epoch_models_obs.parquet")
        yrs = pd.to_datetime(epoch["Publication date"], errors="coerce").dt.year.dropna()
        yrs = yrs[(yrs >= 1950) & (yrs <= 2026)]
        axes[2].hist(yrs, bins=np.arange(1950, 2030, 5), color="#c05621", edgecolor="white", alpha=0.88)
        axes[2].set_title(f"C. Epoch AI Models Timeline\n(n = {len(yrs):,} dated models)")
    axes[2].set_xlabel("Publication Year")
    axes[2].set_ylabel("Count per 5-year Bin")

    fig.tight_layout()
    fig.savefig(FIG / "fig01_historical_database_coverage.png", bbox_inches="tight")
    plt.close(fig)


def fig02_noise_floor() -> None:
    nf = pd.read_csv(RES / "noise_floor_audit.csv")
    fl = pd.read_csv(RES / "flop_convention_audit.csv")

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))

    # Left: Raw CV% vs Implied M_eff noise floor% against 1% Goal E line
    nf_p = nf.dropna(subset=["median_cv_pct"]).copy()
    labels = nf_p["dataset_regime"].str.replace("_", " ").str.slice(0, 32)
    y = np.arange(len(nf_p))
    h = 0.36
    axes[0].barh(y - h / 2, nf_p["median_cv_pct"].clip(lower=0.005), h, label="Raw metric median CV (%)", color="#3182ce")
    meff_vals = nf_p["implied_meff_noise_median_pct"].fillna(0.0).clip(lower=0.005)
    axes[0].barh(y + h / 2, meff_vals, h, label="Implied M_eff floor (%)", color="#e53e3e")
    axes[0].axvline(1.0, color="#1a202c", linestyle="--", linewidth=1.8, label="Goal E target (1%)")
    axes[0].set_xscale("log")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=8.5)
    axes[0].set_xlabel("Relative Dispersion / Noise Floor (%, log scale)")
    axes[0].set_title("A. Empirical Observability Floors vs. 1% Target")
    axes[0].legend(fontsize=8, loc="lower right")

    # Right: LLM FLOP Convention Spread (|6N_tot - exact_with_attn| / exact)
    axes[1].barh(fl["model_config"], fl["diff_6Ntot_vs_exact_pct"], color="#805ad5", alpha=0.88, label="|6N_tot - Exact| / Exact (%)")
    axes[1].barh(fl["model_config"], fl["attn_share_pct"], color="#dd6b20", alpha=0.55, label="Quadratic attn share (%)")
    axes[1].axvline(1.0, color="#1a202c", linestyle="--", linewidth=1.8, label="Goal E target (1%)")
    axes[1].set_xlabel("Percentage of Exact Training FLOPs (%)")
    axes[1].set_title("B. FLOP-Accounting Convention Discrepancy\n(6ND vs. Exact Non-Embed + Attention)")
    axes[1].tick_params(axis="y", labelsize=8.5)
    axes[1].legend(fontsize=8, loc="lower right")

    fig.tight_layout()
    fig.savefig(FIG / "fig02_observability_noise_floor_vs_1pct.png", bbox_inches="tight")
    plt.close(fig)


def fig03_ood_error_ladder() -> None:
    mdf = pd.read_csv(RES / "ood_validation_metrics.csv")
    ridge = mdf[mdf["model"] == "Ridge_Mechanistic"].copy()

    target_suites = [
        ("NB201_LODO_raw", "NB201 LODO (err)"),
        ("NDS_LOFO_raw", "NDS LOFO (err)"),
        ("timm_LOFO_raw", "timm LOFO (err)"),
        ("LCDB_LODO_raw", "LCDB LODO (err)"),
        ("Titans_LOFO_raw", "Titans LOFO (err)"),
        ("Unified_LOPO_raw", "Unified LOPO (err)"),
        ("Unified_LOFO_raw", "Unified LOFO (err)"),
        ("Unified_LOMO_raw", "Unified LOMO (err)"),
    ]
    levels = ["L0", "L1", "L2", "L3", "L4"]
    mat = np.full((len(target_suites), len(levels)), np.nan)
    for i, (sq, _) in enumerate(target_suites):
        for j, lv in enumerate(levels):
            hit = ridge[(ridge["suite"] == sq) & (ridge["level"] == lv)]
            if len(hit):
                mat[i, j] = float(hit["mdape_pct"].iloc[0])

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4))

    # Left: Heatmap of MdAPE (%) across suite x Level 0..4
    im = axes[0].imshow(np.log10(np.clip(mat, 0.5, 500)), cmap="YlOrRd", aspect="auto")
    axes[0].set_xticks(range(len(levels)))
    axes[0].set_xticklabels(levels)
    axes[0].set_yticks(range(len(target_suites)))
    axes[0].set_yticklabels([lbl for _, lbl in target_suites], fontsize=9)
    axes[0].set_title("A. OOD Median APE (%) — Ridge Mechanistic\n(Levels 0 → 4, log color scale)")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if np.isfinite(mat[i, j]):
                txt_col = "white" if mat[i, j] > 45 else "black"
                axes[0].text(j, i, f"{mat[i, j]:.1f}%", ha="center", va="center", fontsize=8, color=txt_col, fontweight="bold")
    fig.colorbar(im, ax=axes[0], label="log10(MdAPE %)")

    # Right: Model family comparison on key L4 suites
    cmp_suites = ["NB201_LODO_raw", "NDS_LOFO_raw", "timm_LOFO_raw", "LCDB_LODO_raw", "Unified_LOFO_raw", "Unified_LOMO_raw"]
    cmp_labels = ["NB201\nLODO", "NDS\nLOFO", "timm\nLOFO", "LCDB\nLODO", "Unified\nLOFO", "Unified\nLOMO"]
    models = ["ClosedForm_OLS", "Ridge_Mechanistic", "Interp_Poly2_Ridge", "HGB_Diagnostic"]
    x = np.arange(len(cmp_suites))
    w = 0.2
    pal = ["#4a5568", "#2b6cb0", "#38a169", "#d69e2e"]
    for k, mname in enumerate(models):
        vals = []
        for sq in cmp_suites:
            hit = mdf[(mdf["suite"] == sq) & (mdf["level"] == "L4") & (mdf["model"] == mname)]
            vals.append(float(hit["mdape_pct"].iloc[0]) if len(hit) else np.nan)
        axes[1].bar(x + (k - 1.5) * w, vals, w, label=mname, color=pal[k])
    axes[1].axhline(1.0, color="red", linestyle="--", linewidth=1.6, label="Goal E (1%)")
    axes[1].set_yscale("log")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(cmp_labels, fontsize=8.5)
    axes[1].set_ylabel("MdAPE (%, log scale)")
    axes[1].set_title("B. Model Class Comparison at Level 4 (OOD)")
    axes[1].legend(fontsize=7.5, loc="upper left")

    fig.tight_layout()
    fig.savefig(FIG / "fig03_level0_to_level4_ood_error_ladder.png", bbox_inches="tight")
    plt.close(fig)


def fig04_mechanistic_laws() -> None:
    panel = pd.read_parquet(ROOT / "Antigravity-Research/data/modeling_panel.parquet")
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))

    # A: NB201 CIFAR-100: Compute vs Error colored by conv3x3 count (H3)
    nb = panel[(panel["regime"] == "NB201") & (panel["dataset_group"] == "nb201_cifar100") & (panel["raw_err_01"] < 0.85)].sample(n=min(4000, 10000), random_state=42)
    sc = axes[0, 0].scatter(nb["log_compute_fwd_flops"], nb["raw_err_01"] * 100, c=nb["r_res"], cmap="coolwarm", s=8, alpha=0.55)
    axes[0, 0].set_xlabel("log10(Forward FLOPs)")
    axes[0, 0].set_ylabel("Test Top-1 Error (%)")
    axes[0, 0].set_title("A. NB201 CIFAR-100: FLOPs vs Error\n(color = skip highway ratio R_res)")
    fig.colorbar(sc, ax=axes[0, 0], label="R_res")

    # B: timm ImageNet: Forward FLOPs vs Top-1 Error by architecture family
    tm = panel[panel["regime"] == "timm_ImageNet"].copy()
    for fam in ["PlainCNN", "ResNet_CNN", "DenseNet", "MobileEffNet", "ConvNeXt", "Swin", "ViT"]:
        sub = tm[tm["family_group"] == fam]
        if len(sub):
            axes[0, 1].scatter(sub["log_compute_fwd_flops"], sub["raw_err_01"] * 100, s=16, alpha=0.65, label=fam)
    axes[0, 1].set_xlabel("log10(Forward FLOPs)")
    axes[0, 1].set_ylabel("ImageNet Top-1 Error (%)")
    axes[0, 1].set_title("B. timm ImageNet: Paradigm Frontiers")
    axes[0, 1].legend(fontsize=7.5, ncol=2)

    # C: Titans controlled iso-params/tokens: kappa_adapt vs WikiText CE loss (H4)
    tt = panel[(panel["regime"] == "Paper_Language") & (panel["dataset_group"].str.contains("wikitext_ppl"))].copy()
    if len(tt):
        for ds in sorted(tt["dataset_group"].unique()):
            sub = tt[tt["dataset_group"] == ds]
            lbl = ds.replace("Titans_", "").replace("_wikitext_ppl", "")
            axes[1, 0].scatter(sub["kappa_adapt"], sub["raw_target"], s=55, alpha=0.85, label=lbl)
        axes[1, 0].set_xlabel("Content-Adaptive Routing Fraction κ_adapt")
        axes[1, 0].set_ylabel("WikiText CE Loss (nats = ln PPL)")
        axes[1, 0].set_title("C. Controlled Sequence Models (Titans Table 1)\n(Matched Params & Tokens)")
        axes[1, 0].legend(fontsize=8)

    # D: LCDB classical ML mean error across train sizes by family
    lc = panel[(panel["regime"] == "LCDB") & panel["raw_err_01"].notna()].copy()
    lc["sz_bin"] = np.round(lc["log_train_size"] * 2) / 2
    for fam in ["NaiveBayes", "Linear", "DecisionTree", "KNN", "SVM_Kernel", "RandomForest", "MLP_TabDL", "ExtraTrees"]:
        sub = lc[lc["family_group"] == fam].groupby("sz_bin")["raw_err_01"].median()
        if len(sub) >= 3:
            axes[1, 1].plot(sub.index, sub.values * 100, marker="o", markersize=4, label=fam)
    axes[1, 1].set_xlabel("log10(Training Samples)")
    axes[1, 1].set_ylabel("Median Test Error (%) across 248 Tasks")
    axes[1, 1].set_title("D. LCDB Classical ML Scaling Curves\n(1.95M Raw Fold Trials Aggregated)")
    axes[1, 1].legend(fontsize=7.5, ncol=2)

    fig.tight_layout()
    fig.savefig(FIG / "fig04_mechanistic_laws_cross_paradigm.png", bbox_inches="tight")
    plt.close(fig)


def fig05_error_budget_and_ablation() -> None:
    va = pd.read_csv(RES / "variable_audit.csv")
    ce = pd.read_csv(RES / "counterexamples.csv")
    eb = json.loads((RES / "error_budget.json").read_text())

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6))

    # Left: Top helpful & harmful variables by leave-one-out delta MdAPE
    va_s = pd.concat([va.head(10), va.tail(6)]).drop_duplicates("feature").sort_values("delta_mdape_when_dropped")
    cols = ["#38a169" if v > 0 else "#e53e3e" for v in va_s["delta_mdape_when_dropped"]]
    axes[0].barh(va_s["feature"], va_s["delta_mdape_when_dropped"], color=cols)
    axes[0].axvline(0.0, color="#1a202c", linewidth=1.0)
    axes[0].set_xlabel("Δ LOFO MdAPE when Variable Dropped (pct pts; >0 = helpful)")
    axes[0].set_title("A. Leave-One-Variable-Out OOD Audit\n(Top Helpful & Redundant/Harmful Features)")
    axes[0].tick_params(axis="y", labelsize=8)

    # Right: Summary error budget bar chart comparing noise floors vs observed OOD error
    obs = eb.get("observed_ood_mdape_pct", {})
    items = [
        ("Goal E Target", 1.0, "#2f855a"),
        ("OLMo 1xC rerun\nloss CV", 0.015, "#319795"),
        ("NDS reruns\nraw err CV", 2.56, "#3182ce"),
        ("NB201 LODO\nraw err (L3)", obs.get("NB201_LODO_raw_L3", np.nan), "#2b6cb0"),
        ("timm LOFO\nraw err (L4)", obs.get("timm_LOFO_raw_L4", np.nan), "#805ad5"),
        ("LCDB LODO\nraw err (L4)", obs.get("LCDB_LODO_raw_L4", np.nan), "#d69e2e"),
        ("Unified LOFO\nraw err (L4)", obs.get("Unified_LOFO_raw_L4", np.nan), "#dd6b20"),
        ("Unified LOMO\nraw err (L4)", obs.get("Unified_LOMO_raw_L4", np.nan), "#e53e3e"),
        ("NDS LOFO\nM_eff (L4)", obs.get("NDS_LOFO_meff_L4", np.nan), "#9b2c2c"),
    ]
    labels = [x[0] for x in items if np.isfinite(x[1])]
    vals = [max(x[1], 0.01) for x in items if np.isfinite(x[1])]
    clrs = [x[2] for x in items if np.isfinite(x[1])]
    y = np.arange(len(labels))
    axes[1].barh(y, vals, color=clrs)
    axes[1].axvline(1.0, color="red", linestyle="--", linewidth=1.6)
    axes[1].set_xscale("log")
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(labels, fontsize=8.5)
    axes[1].set_xlabel("Relative Error / MdAPE (%, log scale)")
    axes[1].set_title("B. Error Budget: Noise Floor vs. OOD Prediction Error")
    for i, v in enumerate(vals):
        axes[1].text(v * 1.15, i, f"{v:.2f}%", va="center", fontsize=8)

    fig.tight_layout()
    fig.savefig(FIG / "fig05_error_budget_and_counterexamples.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    fig01_database_coverage()
    fig02_noise_floor()
    fig03_ood_error_ladder()
    fig04_mechanistic_laws()
    fig05_error_budget_and_ablation()
    print(f"[DONE] Saved 5 figures to {FIG}")


if __name__ == "__main__":
    main()
