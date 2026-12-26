#!/usr/bin/env python3
"""Generate Cycle 2 publication figures: fig06, fig07, fig08."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path("/Users/a/research/CGI asset/Architecture-Language")
RES = ROOT / "Antigravity-Research/results"
BDIR = ROOT / "Antigravity-Research/experiments/blind_holdout"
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


def fig06_theory_v1_breakthrough() -> None:
    s = json.loads((RES / "theory_v1_summary.json").read_text())
    cmp = s["cycle1_vs_cycle2_comparison"]

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))

    # Left: Cycle 1 v0.1 vs Cycle 2 Theory v1.0 MdAPE comparison
    labels = ["Unified\nLOMO", "Unified\nLOPO", "Unified\nLOFO", "NB201\nLODO", "LCDB\nLODO", "SeqMoE v2\nLOPO", "SeqMoE v2\nLOFO"]
    v01 = [
        cmp["Unified_LOMO_raw_v01_vs_Anchored_LOMO_v1"]["v01_mdape_pct"],
        cmp["Unified_LOPO_raw_v01_vs_Anchored_LOPO_v1"]["v01_mdape_pct"],
        cmp["Unified_LOFO_raw_v01_vs_Anchored_LOFO_v1"]["v01_mdape_pct"],
        cmp["NB201_LODO_raw_v01_vs_EBW_Anchored_v1"]["v01_mdape_pct"],
        cmp["LCDB_LODO_raw_v01_vs_Anchored_v1"]["v01_mdape_pct"],
        np.nan,
        np.nan,
    ]
    v10 = [
        cmp["Unified_LOMO_raw_v01_vs_Anchored_LOMO_v1"]["v1_mdape_pct"],
        cmp["Unified_LOPO_raw_v01_vs_Anchored_LOPO_v1"]["v1_mdape_pct"],
        cmp["Unified_LOFO_raw_v01_vs_Anchored_LOFO_v1"]["v1_mdape_pct"],
        cmp["NB201_LODO_raw_v01_vs_EBW_Anchored_v1"]["v1_mdape_pct"],
        cmp["LCDB_LODO_raw_v01_vs_Anchored_v1"]["v1_mdape_pct"],
        cmp["SeqMoE_v2_LOPO_5Term_mdape_pct"],
        cmp["SeqMoE_v2_LOFO_5Term_mdape_pct"],
    ]
    x = np.arange(len(labels))
    w = 0.36
    axes[0].bar(x[:5] - w / 2, v01[:5], w, label="Cycle 1 v0.1 (unanchored)", color="#a0aec0")
    axes[0].bar(x + np.where(x < 5, w / 2, 0.0), v10, w, label="Cycle 2 v1.0 (5-Term EBW Anchored)", color="#2b6cb0")
    axes[0].axhline(1.0, color="#e53e3e", linestyle="--", linewidth=1.6, label="Goal E (1%)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8.5)
    axes[0].set_ylabel("Out-of-Sample MdAPE (%)")
    axes[0].set_title("A. Cycle 1 → Cycle 2 Theory v1.0 Error Reduction")
    for i, val in enumerate(v10):
        px = i + (w / 2 if i < 5 else 0.0)
        axes[0].text(px, val + 1.8, f"{val:.1f}%", ha="center", fontsize=7.8, fontweight="bold", color="#1a365d")
    axes[0].legend(fontsize=8)

    # Right: Theoretical EBW inverted-U curve across R_res for L=4, 12, 24
    r = np.linspace(0.0, 0.99, 200)
    lam_g, beta_L = 0.08, 0.25
    for L, col in [(4, "#38a169"), (12, "#2b6cb0"), (24, "#c05621")]:
        ln_ebw = np.log(0.05 + 0.5 * (1.0 - r ** 2)) - lam_g * L * (1.0 - r) + beta_L * np.log1p(L)
        axes[1].plot(r, np.exp(ln_ebw), linewidth=2.2, color=col, label=f"Depth L_eff = {L}")
    axes[1].set_xlabel("Residual / Skip Highway Ratio R_res")
    axes[1].set_ylabel("Expressive-Credit Bandwidth EBW (a.u.)")
    axes[1].set_title("B. Closed-Form EBW Law: Inverted-U Tradeoff\n(Plain Depth Collapse vs. Pure-Skip Collapse)")
    axes[1].legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(FIG / "fig06_theory_v1_anchored_breakthrough.png", bbox_inches="tight")
    plt.close(fig)


def fig07_mps_causal_lab() -> None:
    d = json.loads((RES / "mps_isoflop_results.json").read_text())
    agg = pd.DataFrame(d["summary_table"])

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.9))

    # A: E1_EBW inverted-U across R_res for L=2,6,12
    e1 = agg[agg["exp"] == "E1_EBW"].copy()
    for L, col, mk in [(2, "#38a169", "o"), (6, "#2b6cb0", "s"), (12, "#c05621", "^")]:
        sub = e1[e1["L"] == L].sort_values("r_res")
        axes[0].errorbar(sub["r_res"], sub["ce_mean"], yerr=sub["ce_std"], marker=mk, linewidth=2.0, capsize=3, color=col, label=f"L={int(L)}")
    axes[0].axhline(np.log(64), color="gray", linestyle=":", linewidth=1.2, label="Uniform ln(64)=4.16")
    axes[0].set_xlabel("Residual Highway Ratio R_res")
    axes[0].set_ylabel("Test Cross-Entropy Loss (nats)")
    axes[0].set_title("A. E1: Exact Iso-FLOP EBW Inverted-U\n(L=2,6,12; 3 seeds; CV 0.00–0.53%)")
    axes[0].legend(fontsize=8)

    # B: E2_SeqMech exact empirical M_eff vs kappa_adapt (honest short-budget reversal!)
    e2 = agg[agg["exp"] == "E2_SeqMech"].copy()
    t1 = agg[agg["name"] == "Trans_1.0C"].copy()
    e2b = pd.concat([e2, t1], ignore_index=True).sort_values("kappa_adapt")
    axes[1].bar(e2b["name"].str.replace("_", "\n"), e2b["empirical_meff"], color=["#2f855a", "#3182ce", "#6b46c1", "#805ad5", "#dd6b20", "#e53e3e"])
    axes[1].axhline(1.0, color="#1a202c", linestyle="--", linewidth=1.2)
    axes[1].set_ylabel("Empirical M_eff vs. Transformer Ladder")
    axes[1].set_title("B. E2: Short-Budget Inductive-Bias Reversal\n(2.2e11 FLOPs: Static TCN 2.22× > Trans 1.16×)")
    axes[1].tick_params(axis="x", labelsize=7.5)
    for i, (_, r) in enumerate(e2b.iterrows()):
        axes[1].text(i, r["empirical_meff"] + 0.05, f"{r['empirical_meff']:.2f}×", ha="center", fontsize=8)

    # C: E3_MoE sparsity s_act vs CE loss & M_eff
    e3 = agg[agg["exp"] == "E3_MoE"].sort_values("s_act", ascending=False)
    x = np.arange(len(e3))
    axes[2].errorbar(x, e3["ce_mean"], yerr=e3["ce_std"], marker="D", markersize=7, linewidth=2.2, capsize=4, color="#2b6cb0")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels([f"{r['name']}\n(s={r['s_act']:.2f})" for _, r in e3.iterrows()], fontsize=8.5)
    axes[2].set_ylabel("Test Cross-Entropy Loss (nats, lower better)")
    axes[2].set_title("C. E3: Conditional Sparsity (MoE)\n(Iso-Active-FLOP, 3 seeds)")
    for i, (_, r) in enumerate(e3.iterrows()):
        axes[2].text(i, r["ce_mean"] - 0.018, f"{r['empirical_meff']:.2f}× M_eff", ha="center", fontsize=8, color="#2b6cb0", fontweight="bold")

    fig.tight_layout()
    fig.savefig(FIG / "fig07_mps_isoflop_causal_lab.png", bbox_inches="tight")
    plt.close(fig)


def fig08_blind_test() -> None:
    bt = json.loads((BDIR / "blind_test_scored.json").read_text())
    df = pd.DataFrame(bt["rows"]).sort_values("ape_pct")

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.9))

    # Left: Actual vs Locked Predicted rel_err with 90% PI bars
    y = np.arange(len(df))
    labels = [f"{r['arxiv_id']}\n({r['short_name'][:22]})" for _, r in df.iterrows()]
    err_lo = df["pred_rel_err"] - df["pi90_lo"]
    err_hi = df["pi90_hi"] - df["pred_rel_err"]
    axes[0].errorbar(df["pred_rel_err"], y, xerr=[err_lo, err_hi], fmt="o", color="#2b6cb0", capsize=4, markersize=7, label="Locked Blind Pred ± 90% PI")
    axes[0].scatter(df["actual_rel_err"], y, marker="X", s=95, color="#e53e3e", zorder=5, label="Unsealed Actual Ratio")
    axes[0].axvline(1.0, color="gray", linestyle="--", linewidth=1.2)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=8)
    axes[0].set_xlabel("Relative Error Ratio  Q(target) / Q(baseline)")
    axes[0].set_title(f"A. SHA-256 Locked Dec-2026 Blind Test\n(PI90 Coverage = {bt['pi90_coverage_pct']:.1f}%, 5/6 papers)")
    axes[0].legend(fontsize=8, loc="upper left")

    # Right: APE (%) per paper against 1%, 5%, 10% lines
    clrs = ["#2f855a" if v <= 5 else ("#d69e2e" if v <= 10 else ("#dd6b20" if d != "IN_DOMAIN" else "#e53e3e")) for v, d in zip(df["ape_pct"], df["domain_status"])]
    axes[1].barh(y, df["ape_pct"], color=clrs)
    axes[1].axvline(1.0, color="#2f855a", linestyle="--", linewidth=1.3, label="1% Goal E")
    axes[1].axvline(10.0, color="#d69e2e", linestyle=":", linewidth=1.5, label="10% threshold")
    axes[1].set_yticks(y)
    axes[1].set_yticklabels([r["arxiv_id"] for _, r in df.iterrows()], fontsize=8.5)
    axes[1].set_xlabel("Absolute Percentage Error (%)")
    axes[1].set_title(f"B. Blind APE by Paper (MdAPE = {bt['mdape_pct']:.2f}%)")
    for i, (_, r) in enumerate(df.iterrows()):
        tag = " [OOD]" if r["domain_status"] != "IN_DOMAIN" else ""
        axes[1].text(r["ape_pct"] + 0.8, i, f"{r['ape_pct']:.1f}%{tag}", va="center", fontsize=8)
    axes[1].legend(fontsize=8, loc="lower right")

    fig.tight_layout()
    fig.savefig(FIG / "fig08_prospective_blind_test.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    fig06_theory_v1_breakthrough()
    fig07_mps_causal_lab()
    fig08_blind_test()
    print(f"[DONE] Saved fig06, fig07, fig08 to {FIG}")


if __name__ == "__main__":
    main()
