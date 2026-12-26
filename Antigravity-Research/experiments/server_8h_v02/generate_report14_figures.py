#!/usr/bin/env python3
"""Generate publication-grade 220 DPI figures (fig16..fig20) for Report 14.

Reads strictly from verified JSON outputs:
  - results/unified_isoflop_report.json
  - results/w4a_shortcut_counterfactual_audit.json (+ w3a, w2b)
  - results/w5a_bijective_counterfactual_audit.json (when sealed)
  - results/unified_efficiency_law_audit.json
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIG_DIR = HERE.parent.parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Clean typography & CJK-safe fallback
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.unicode_minus": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "#fafafa",
    "grid.color": "#dddddd",
    "grid.linewidth": 0.7,
    "axes.grid": True,
    "font.size": 9.5,
})


def _load(name: str) -> dict:
    p = RESULTS / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def fig16_w512_isoflop_vs_exposure_and_ablation(uni: dict) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4), dpi=220)
    rows = [r for r in uni["w512_base_lr1e3"] if r["at_1.98e+14_F"] is not None and r["at_25.5M_B"] is not None]

    # Panel A: Equal-FLOP (@1.98e14 F) vs Equal-Exposure (@25.5M B) scatter
    ax = axes[0]
    xs = [r["at_1.98e+14_F"] for r in rows]
    ys = [r["at_25.5M_B"] for r in rows]
    colors = ["#1f77b4" if r["model_id"] in (16, 29, 46, 45) else ("#d62728" if r["model_id"] in (11, 20) else "#555555") for r in rows]
    ax.scatter(xs, ys, s=75, c=colors, zorder=4, edgecolor="white", linewidth=0.8)
    offsets = {
        16: (-0.01, -0.020), 46: (0.015, -0.005), 29: (0.015, 0.006), 45: (0.015, 0.004),
        47: (-0.01, 0.012), 24: (0.012, -0.012), 49: (0.015, 0.006), 23: (0.015, 0.008),
        17: (0.015, -0.012), 20: (-0.11, -0.010), 25: (-0.06, 0.014), 22: (0.014, 0.008),
        21: (0.014, 0.003), 13: (0.012, -0.014), 15: (-0.065, 0.012), 41: (-0.13, 0.010),
        18: (-0.18, -0.016),
    }
    for r in rows:
        dx, dy = offsets.get(r["model_id"], (0.014, 0.006))
        ax.text(r["at_1.98e+14_F"] + dx, r["at_25.5M_B"] + dy, f"{r['model_id']} {r['model'].replace('Transformer-', 'TF-')}", fontsize=6.6)
    ax.set_xlabel("Equal-FLOP NLL @ 1.98e14 F (bit/B ↓)")
    ax.set_ylabel("Equal-Exposure NLL @ 25.5M B (bit/B ↓)")
    ax.set_title("A. Compute vs Sample Efficiency Separation\n(W512 base, lr=1e-3, 3 seeds)")
    ax.axvline(2.10, ls="--", lw=0.9, color="#888888", alpha=0.7)
    ax.axhline(2.10, ls="--", lw=0.9, color="#888888", alpha=0.7)

    # Panel B: Single-variable TF Ablations + Modern Synergy (@4.00e14 F, lr=1e-3)
    ax = axes[1]
    order_ids = [25, 22, 21, 15, 13, 20, 41, 23, 24, 17, 45, 29, 46, 16]
    rmap = {r["model_id"]: r for r in uni["w512_base_lr1e3"]}
    sub = [rmap[m] for m in order_ids if m in rmap and rmap[m]["at_4.00e+14_F"] is not None]
    labels = [f"{r['model_id']} {r['model'].replace('Transformer-', 'TF-')}" for r in sub]
    vals = [r["at_4.00e+14_F"] for r in sub]
    sds = [r["sd_4.00e+14_F"] or 0.0 for r in sub]
    base_v = rmap[13]["at_4.00e+14_F"]
    bcols = ["#2ca02c" if v < base_v - 0.02 else ("#d62728" if v > base_v + 0.02 else "#7f7f7f") for v in vals]
    y_pos = np.arange(len(sub))
    ax.barh(y_pos, vals, xerr=sds, color=bcols, alpha=0.88, height=0.68, capsize=2.5)
    ax.axvline(base_v, color="#111111", ls="--", lw=1.1, label=f"13 TF-4H ({base_v:.3f})")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=7.8)
    ax.set_xlim(1.85, 2.25)
    ax.set_xlabel("NLL @ 4.00e14 F (bit/B ↓)")
    ax.set_title("B. Single-Variable Ablations & Synergy\n(vs 13 TF-4H baseline, 3 seeds)")
    ax.legend(fontsize=7.5, loc="lower right")

    # Panel C: W5B SlowDecay real-language paired controls (if available) else W512 1e-3 vs 3e-3
    ax = axes[2]
    w5b = uni.get("w5b_slow_decay_real_language_pairs", [])
    if w5b:
        lbls = [f"{r['task']}\n{r['base_id']}→{r['sd_id']}\n@{r['lr']}" for r in w5b]
        deltas = [r["delta_sd_minus_base"] for r in w5b]
        pcols = ["#2ca02c" if d < -0.005 else ("#d62728" if d > 0.005 else "#7f7f7f") for d in deltas]
        ax.bar(np.arange(len(w5b)), deltas, color=pcols, alpha=0.88, width=0.62)
        ax.axhline(0.0, color="#111111", lw=1.0)
        ax.set_xticks(np.arange(len(w5b)))
        ax.set_xticklabels(lbls, fontsize=7.2)
        ax.set_ylabel("Δ NLL = SlowDecay − FastInit (bit/B ↓ better)")
        ax.set_title("C. W5B Real-Language SlowDecay Control\n(Paired same task/LR/budget)")
    else:
        lr_w = [r for r in uni["lr_u_curve_11_vs_13"]["W512"]]
        for mid, col, lbl in [(11, "#d62728", "11 LSTM (end 1.98e14 F)"), (13, "#1f77b4", "13 TF-4H (end 4.00e14 F)")]:
            pts = sorted([r for r in lr_w if r["model_id"] == mid], key=lambda x: float(x["lr"]))
            ax.plot([float(p["lr"]) for p in pts], [p["endpoint"] for p in pts], "o-", color=col, lw=2, label=lbl)
        ax.set_xscale("log")
        ax.set_xlabel("Learning Rate (log scale)")
        ax.set_ylabel("Endpoint NLL (bit/B ↓)")
        ax.set_title("C. Closed 4-LR U-Curves on W512")
        ax.legend(fontsize=7.5)

    fig.suptitle("Fig 16 — W512 Equal-FLOP vs Exposure Separation, TF Ablation Synergy & Controls", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    out = FIG_DIR / "fig16_w512_isoflop_vs_exposure_and_ablation_synergy.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out


def fig17_chinchilla_and_w2048(uni: dict) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=220)
    sc_order = ["base", "med", "large"]
    sc_x = {"base": 0, "med": 1, "large": 2}
    ch = uni["chinchilla_512mib_dedup"]

    # Panel A: Chinchilla 2.00e15 F U-curves (deduplicated best verified LR per (model, scale))
    ax = axes[0]
    palette = {11: "#d62728", 13: "#1f77b4", 16: "#2ca02c", 29: "#9467bd", 45: "#ff7f0e"}
    names = {11: "11 LSTM", 13: "13 TF-4H", 16: "16 Mamba-2", 29: "29 SSM-Attn", 45: "45 Modern-TF"}
    for mid in (11, 29, 16, 45, 13):
        xs, ys, es = [], [], []
        for sc in sc_order:
            cands = [r for r in ch if r["model_id"] == mid and r["scale"] == sc and r["mean_F_end"] >= 1.9e15]
            if not cands:
                continue
            best = min(cands, key=lambda r: r["endpoint_bits"])
            xs.append(sc_x[sc])
            ys.append(best["endpoint_bits"])
            es.append(best["endpoint_sd"] or 0.0)
        if xs:
            ax.errorbar(xs, ys, yerr=es, fmt="o-", color=palette[mid], lw=2.0, capsize=3, label=names[mid])
    # Overlay 46 Modern-MoE med best
    m46 = [r for r in ch if r["model_id"] == 46 and r["scale"] == "med"]
    if m46:
        b46 = min(m46, key=lambda r: r["endpoint_bits"])
        ax.scatter([1], [b46["endpoint_bits"]], s=100, marker="*", color="#111111", zorder=6, label=f"46 Modern-MoE med ({b46['endpoint_bits']:.3f})")
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["base\n(~1-2M P)", "med\n(~4-12M P)", "large\n(~9-26M P)"])
    ax.set_ylabel("NLL @ 2.00e15 F, 512 MiB (bit/B ↓)")
    ax.set_title("A. Chinchilla Iso-FLOP Envelopes\n(Deduplicated, best verified LR per scale)")
    ax.legend(fontsize=7.3, loc="upper left")

    # Panel B: W2048 Long-Context Scaling (4.00e14 F, lr=3e-3)
    ax = axes[1]
    w2k = [r for r in uni["w2048_context_scaling"] if r["lr"] == "0.003"]
    w2k.sort(key=lambda r: r["endpoint_bits"])
    lbls = [f"{r['model_id']} {r['model'].replace('Transformer-', 'TF-')}\n({r['mean_exp_end']/1e6:.0f}M B)" for r in w2k]
    vals = [r["endpoint_bits"] for r in w2k]
    sds = [r["endpoint_sd"] or 0.0 for r in w2k]
    cols = ["#d62728" if v > 3.0 else ("#2ca02c" if v < 2.0 else "#1f77b4") for v in vals]
    yp = np.arange(len(w2k))
    ax.barh(yp, vals, xerr=sds, color=cols, alpha=0.88, height=0.62, capsize=3)
    ax.set_yticks(yp)
    ax.set_yticklabels(lbls, fontsize=7.6)
    ax.set_xlabel("Endpoint NLL @ 4.00e14 F (bit/B ↓)")
    ax.set_title("B. W2048 Long-Context Scaling (lr=3e-3)\n(RoPE/LSTM/TCN/GDN vs abs-pos TF-4H)")
    for i, v in enumerate(vals):
        ax.text(v + 0.04, i, f"{v:.3f}", va="center", fontsize=7.5)
    ax.set_xlim(1.5, max(vals) + 0.45)

    # Panel C: W4C WN 1/4-corpus null-control (max exposure <= 0.25x corpus)
    ax = axes[2]
    wn = uni["wn_quarter_corpus_null_control"]
    if wn:
        x = np.arange(len(wn))
        w = 0.35
        ax.bar(x - w / 2, [r["w512_end_bits"] for r in wn], w, yerr=[r["w512_sd"] or 0 for r in wn], label="W512 (512 MiB)", color="#1f77b4", capsize=2.5)
        ax.bar(x + w / 2, [r["wn_end_bits"] for r in wn], w, yerr=[r["wn_sd"] or 0 for r in wn], label="WN (128 MiB, rep≤0.25×)", color="#ff7f0e", capsize=2.5)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{r['model_id']} {r['model'].replace('Transformer-', 'TF-')}" for r in wn], fontsize=7.8)
        ax.set_ylim(1.80, 2.20)
        ax.set_ylabel("Endpoint NLL @ lr=1e-3 (bit/B ↓)")
        ax.set_title("C. W4C WN Corpus-Size Null Control\n(≤0.25× unique bytes → zero repetition)")
        ax.legend(fontsize=7.5)

    fig.suptitle("Fig 17 — Chinchilla 3-Seed Iso-FLOP Envelopes, W2048 Context Collapse & WN Control", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    out = FIG_DIR / "fig17_chinchilla_3seed_envelopes_and_w2048_context.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out


def fig18_wm_retraction_and_bijective_kv(w4_cf: dict, w5_cf: dict) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.5), dpi=220)

    # Panel A: W4A BoV* Shortcut Retraction (0 / 128 genuine; 0 / 248 total w/ W3A+W2B)
    ax = axes[0]
    ks = [1, 2, 4, 8]
    bov = []
    m43, m42, m11, m16, m27 = [], [], [], [], []
    smap = {(r["task"], r["model_id"], r["scale"]): r for r in w4_cf.get("summary", [])}
    for k in ks:
        tk = f"S_mem_k{k}"
        bov.append(smap[(tk, 43, "base")]["mean_bov_nll"])
        m43.append(smap[(tk, 43, "base")]["mean_nll_orig"])
        m42.append(smap[(tk, 42, "base")]["mean_nll_orig"])
        m11.append(smap[(tk, 11, "base")]["mean_nll_orig"])
        m16.append(smap[(tk, 16, "base")]["mean_nll_orig"])
        m27.append(smap[(tk, 27, "base")]["mean_nll_orig"])
    ax.plot(ks, bov, "k--", lw=2.2, label="Exact BoV* Oracle (ignores Q & K)")
    ax.plot(ks, m43, "o-", color="#1f77b4", lw=1.9, label="43 TF-1L-4H (Q_FLIP ≤ 0.2%)")
    ax.plot(ks, m42, "s--", color="#2ca02c", lw=1.6, label="42 Attn-SSM-Rev (Q_FLIP ≤ 0.1%)")
    ax.plot(ks, m11, "^-", color="#d62728", lw=1.8, label="11 LSTM")
    ax.plot(ks, m16, "v:", color="#9467bd", lw=1.6, label="16 Mamba-2 (fast decay)")
    ax.plot(ks, m27, "d:", color="#8c564b", lw=1.6, label="27 Gated-DeltaNet (fast decay)")
    ax.axhline(4.0, color="#999999", ls=":", lw=1.0, label="L0 = 4.000 bit (uniform)")
    ax.set_xticks(ks)
    ax.set_xlabel("Number of KV pairs K (L=128, with replacement)")
    ax.set_ylabel("Test NLL (bit ↓)")
    ax.set_title("A. RETRACTED: W4A Shortcut Proof (0/248 Genuine)\n(ΔQSWAP & ΔKSHUF ≈ 0.000 bit across all ckpts)")
    ax.legend(fontsize=7.3, loc="lower right")

    # Panel B: W5A Zero-Shortcut Bijective KV Binding (BoV* == log2(K) exact!)
    ax = axes[1]
    s5 = [r for r in w5_cf.get("summary", []) if r["lr"] == "0.003"]
    if s5:
        models_order = [43, 11, 16, 47, 27, 48, 29, 49, 42, 50, 13, 44]
        tasks = ["S_mem_bij4", "S_mem_bij8", "S_mem_bij16"]
        m_map = {(r["task"], r["model_id"]): r for r in s5}
        mat = np.zeros((len(models_order), len(tasks)))
        ann = [["" for _ in tasks] for _ in models_order]
        mlbls = []
        for i, mid in enumerate(models_order):
            name = next((r["model"] for r in s5 if r["model_id"] == mid), str(mid))
            if mid == 29:
                name = "SSM-2L*"
            elif mid == 49:
                name = "SSM-2L-SD*"
            mlbls.append(f"{mid} {name}")
            for j, tk in enumerate(tasks):
                r = m_map.get((tk, mid))
                if r:
                    mat[i, j] = r["mean_abs_gain_vs_L0"]
                    mark = "★" if r["n_genuine_pass"] > 0 else ""
                    ann[i][j] = f"{r['mean_abs_gain_vs_L0']:+.2f}b\nQ:{r['mean_q_flip']*100:.0f}%{mark}"
                else:
                    mat[i, j] = np.nan
                    ann[i][j] = "n/a"
        im = ax.imshow(mat, aspect="auto", cmap="RdYlGn", vmin=-0.1, vmax=1.8)
        ax.set_xticks(np.arange(len(tasks)))
        ax.set_xticklabels(["bij4\n(L0=BoV*=2.0b)", "bij8\n(L0=BoV*=3.0b)", "bij16\n(L0=BoV*=4.0b)"], fontsize=8.5)
        ax.set_yticks(np.arange(len(mlbls)))
        ax.set_yticklabels(mlbls, fontsize=8.0)
        for i in range(len(models_order)):
            for j in range(len(tasks)):
                ax.text(j, i, ann[i][j], ha="center", va="center", fontsize=6.8, color="#111111")
        plt.colorbar(im, ax=ax, label="Gain vs L0 = BoV* (bits ↑)")
        ax.grid(False)
        ax.set_title("B. W5A Bijective KV & SlowDecay Control (lr=3e-3)\n(★=Genuine pass; *29/49 are 2L SSM+pos on MEM_TASKS)")
    else:
        ax.text(0.5, 0.5, "Pending Wave 5A Counterfactual Audit", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("B. W5A Bijective KV (Pending)")

    fig.suptitle("Fig 18 — Working-Memory Shortcut Retraction vs Zero-Shortcut Bijective KV & SlowDecay", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    out = FIG_DIR / "fig18_working_memory_shortcut_retraction_and_bijective_kv.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out


def fig19_cross_domain_and_cpu(uni: dict) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=220)

    # Panel A: Vision Paradigm Ladder (V, lr=1e-3, @2.42e13 F)
    ax = axes[0]
    vis = sorted(uni["vision_paradigm_ladder_lr1e3"], key=lambda r: r["at_2.42e13_F"])
    lbls = [f"{r['model_id']} {r['model'].replace('Transformer-', 'TF-')}" for r in vis]
    vals = [r["at_2.42e13_F"] * 100.0 for r in vis]
    cols = ["#2ca02c" if v < 37 else ("#1f77b4" if v < 44 else "#d62728") for v in vals]
    y = np.arange(len(vis))
    ax.barh(y, vals, color=cols, alpha=0.88, height=0.65)
    ax.set_yticks(y)
    ax.set_yticklabels(lbls, fontsize=8.0)
    ax.set_xlabel("Test Error Rate @ 2.42e13 F (% ↓)")
    ax.set_title("A. Vision Paradigm Ladder (CIFAR-10)\n(Exact equal-FLOP, lr=1e-3, 3 seeds)")
    for i, v in enumerate(vals):
        ax.text(v + 0.5, i, f"{v:.1f}%", va="center", fontsize=7.5)
    ax.set_xlim(0, 68)

    # Panel B: W2B Non-Memory Synthetic Worlds (@2.52e9 F, abs_gain_vs_L0)
    ax = axes[1]
    w2b = uni["w2b_nonmem_exact_isoflop"]
    tks = ["S_loc_v2", "S_het_v2", "S_mix_tau05"]
    x = np.arange(len(tks))
    w = 0.25
    for idx, (mid, mn, col) in enumerate([(6, "6 MLP", "#2ca02c"), (13, "13 TF-4H", "#1f77b4"), (8, "8 ResNet20", "#d62728")]):
        ys = []
        for tk in tks:
            hit = next((r for r in w2b.get(tk, []) if r["model_id"] == mid), None)
            ys.append(hit["abs_gain_vs_L0"] if hit else 0.0)
        ax.bar(x + (idx - 1) * w, ys, w, label=mn, color=col, alpha=0.88)
    ax.axhline(0.0, color="#111111", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(["S_loc_v2\n(local XOR)", "S_het_v2\n(pos-specific)", "S_mix_tau05\n(50/50 mix)"])
    ax.set_ylabel("Abs Gain vs L0=1.0 bit @ 2.52e9 F (bit ↑)")
    ax.set_title("B. Synthetic Inductive-Bias Worlds\n(Exact equal-FLOP, 4 worlds each)")
    ax.legend(fontsize=7.5)

    # Panel C: CPU O Ref-Ops v0.2 snapshot (best error vs Ref-Ops range)
    ax = axes[2]
    cpu_o = uni.get("cpu_o_refops_summary", [])
    if cpu_o:
        for r in cpu_o:
            ax.plot([r["ref_ops_min"], r["ref_ops_max"]], [r["err_best"] * 100, r["err_best"] * 100], "o-", lw=2.2, label=f"{r['model_id']} {r['model']}")
        ax.set_xscale("log")
        ax.set_xlabel("CPU Ref-Ops v0.2 (float + cmp)")
        ax.set_ylabel("Best Test Error on O (8×8 digits, % ↓)")
        ax.set_title("C. Classical CPU Learners on Task O\n(Ref-Ops v0.2 scale span)")
        ax.legend(fontsize=7.2, loc="upper right")

    fig.suptitle("Fig 19 — Cross-Domain Paradigm Ladders: Vision, Synthetic Inductive Bias & CPU Classics", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    out = FIG_DIR / "fig19_cross_domain_paradigm_ladders_and_cpu_refops.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out


def fig20_zero_lookup_law_and_error_budget(law: dict) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.3), dpi=220)
    smap = {s["suite"]: s for s in law["suites"]}

    # Panel A: W512 @1.98e14 F LOFO — L0 pure graph ratios vs baselines
    ax = axes[0]
    s198 = smap["W512_base_1.98e14F_LOFO"]
    m_keep = ["B0_intercept", "B1_params_only", "B1_c_unit_only", "L0_pure_graph_ratios", "L2_graph_plus_c_unit"]
    mmap = {m["model"]: m for m in s198["metrics"]}
    x = np.arange(len(m_keep))
    meds = [mmap[k]["median_rel_err_pct"] for k in m_keep]
    rhos = [mmap[k]["spearman_rho"] for k in m_keep]
    cols = ["#7f7f7f", "#d62728", "#ff7f0e", "#2ca02c", "#1f77b4"]
    ax.bar(x, meds, color=cols, alpha=0.88, width=0.62)
    ax.axhline(1.0, color="#111111", ls="--", lw=1.1, label="Goal E (1%)")
    ax.set_xticks(x)
    ax.set_xticklabels(["B0\nint.", "B1\nlog P", "B1\nc_byte", "L0\ngraph", "L2\ng+c"], fontsize=7.8)
    ax.set_ylabel("LOFO Median Rel Error (% ↓)")
    ax.set_title("A. W512 @1.98e14 F Strict LOFO\n(Zero-lookup, rename diff=0.0)")
    for i, (md, rh) in enumerate(zip(meds, rhos)):
        ax.text(i, md + 0.5, f"{md:.1f}%\nρ={rh:.2f}", ha="center", va="bottom", fontsize=7.0)
    ax.set_ylim(0, max(meds) + 5.0)
    ax.legend(fontsize=7.5)

    # Panel B: Linear Compute-Cost Goal E gap — Grouped LOFO vs Random 5-fold CV
    ax = axes[1]
    sge = smap["GoalE_C_W512_2.20bit_LOFO"]
    keys = ["B0_intercept", "B1_params_only", "B1_c_unit_only", "L2b_c_unit_plus_params", "L1_graph_plus_params"]
    gmap = {m["model"]: m for m in sge["metrics"]}
    rmap = {m["model"].replace("__rand5", ""): m for m in sge["random_5fold_contrast"]}
    x = np.arange(len(keys))
    w = 0.36
    ax.bar(x - w / 2, [gmap[k]["median_rel_err_pct"] for k in keys], w, label="Strict LOFO (unseen family)", color="#d62728", alpha=0.88)
    ax.bar(x + w / 2, [rmap[k]["median_rel_err_pct"] for k in keys], w, label="Random 5-fold (optimistic!)", color="#1f77b4", alpha=0.88)
    ax.axhline(1.0, color="#111111", ls="--", lw=1.1, label="Goal E (1%)")
    ax.set_xticks(x)
    ax.set_xticklabels(["B0", "log P", "c_byte", "c+P", "graph+P"], fontsize=7.8)
    ax.set_ylabel("Linear Cost |Ĉ−C|/C Median (% ↓)")
    ax.set_title("B. Goal E Linear Cost C(W512, 2.20b)\n(LOFO vs Random-Split Optimism Gap)")
    ax.legend(fontsize=7.2)

    # Panel C: Quantitative Error Floor vs Observed LOFO across suites
    ax = axes[2]
    eb = law["error_budget_floor"]
    cats = ["Goal E\nTarget", "W512 Seed\nCV (med)", "W512 Seed\nCV (P90)", "V Seed\nCV (med)", "W512@1.98e14\nL0 LOFO", "C(2.20b)\nL2b LOFO"]
    evs = [
        1.0,
        eb["w512_endpoint_seed_cv_median_pct"],
        eb["w512_endpoint_seed_cv_p90_pct"],
        eb["vision_endpoint_seed_cv_median_pct"],
        mmap["L0_pure_graph_ratios"]["median_rel_err_pct"],
        gmap["L2b_c_unit_plus_params"]["median_rel_err_pct"],
    ]
    ecols = ["#111111", "#2ca02c", "#98df8a", "#ffbb78", "#1f77b4", "#d62728"]
    x = np.arange(len(cats))
    ax.bar(x, evs, color=ecols, alpha=0.9, width=0.62)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=7.2)
    ax.set_ylabel("Relative Error (%, log scale)")
    ax.set_title("C. Quantitative Error Budget vs 1% Target\n(Irreducible seed noise vs structural gap)")
    for i, v in enumerate(evs):
        ax.text(i, v * 1.18, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.2)
    ax.set_ylim(0.25, 160)

    fig.suptitle("Fig 20 — Zero-Lookup Pre-Training Structural Law (LOFO/LOTO) & Goal E Error Budget", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    out = FIG_DIR / "fig20_zero_lookup_law_lofo_loto_and_error_budget.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    uni = _load("unified_isoflop_report.json")
    w4_cf = _load("w4a_shortcut_counterfactual_audit.json")
    w5_cf = _load("w5a_bijective_counterfactual_audit.json")
    law = _load("unified_efficiency_law_audit.json")
    outs = [
        fig16_w512_isoflop_vs_exposure_and_ablation(uni),
        fig17_chinchilla_and_w2048(uni),
        fig18_wm_retraction_and_bijective_kv(w4_cf, w5_cf),
        fig19_cross_domain_and_cpu(uni),
        fig20_zero_lookup_law_and_error_budget(law),
    ]
    for p in outs:
        print(f"Saved {p} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
