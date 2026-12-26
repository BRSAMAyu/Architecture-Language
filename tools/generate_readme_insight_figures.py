#!/usr/bin/env python3
"""Generate 4 editorial-grade, story-first visual insight infographics for README.md / README_ZH.md.

Design goals: Distill / Epoch-AI clarity, generous whitespace, high-contrast typography,
100% grounded in verified repository data (Antigravity + Codex + GPT), 220 DPI, 0 warnings.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#ffffff",
})

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "docs" / "assets"
OUT.mkdir(parents=True, exist_ok=True)


def _card(ax, x, y, w, h, fc="#f8fafc", ec="#cbd5e1", lw=1.2, r=0.02, z=1):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z,
    )
    ax.add_patch(patch)
    return patch


def make_insight_01() -> Path:
    """76 Years of AI Progress: Decoupling What Used to Be Hard-Bound."""
    fig, ax = plt.subplots(figsize=(15.5, 7.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Header
    ax.text(0.5, 0.945, "76 Years of AI Progress (1950–2026): Decoupling What Used to Be Hard-Bound",
            ha="center", va="center", fontsize=17, fontweight="bold", color="#0f172a")
    ax.text(0.5, 0.898, "Stop memorizing model names. Every major leap released one rigid constraint — letting a new capability scale independently.",
            ha="center", va="center", fontsize=10.8, color="#475569")

    # Timeline spine
    ax.plot([0.05, 0.95], [0.685, 0.685], color="#cbd5e1", lw=4, zorder=1, solid_capstyle="round")
    era_colors = ["#64748b", "#2563eb", "#7c3aed", "#0f766e"]
    eras = [
        ("ERA 1 · 1950s–1980s", "Hand-Crafted &\nLinear / Local",
         "FREED:\nAutomatic weight updates\nfrom data (Perceptron, SVM,\nTrees, Backprop)",
         "HIDDEN COST:\nInput features pre-compressed\nby humans before learning;\nlost distinctions stay lost.",
         "Linear = 1× Anchor"),
        ("ERA 2 · 1980s–2016", "Hard Symmetry\nSharing (CNN / RNN)",
         "FREED:\nShared rules across space\n& time (CNN, LSTM, ResNet\nresidual preservation)",
         "HIDDEN COST:\nCompression happens BEFORE\nthe query arrives; brittle\nwhen geometry shifts (V→VP).",
         "ResNet20: −32.5 pp on VP"),
        ("ERA 3 · 2017–2023", "Deferred Retrieval\n(Transformer)",
         "FREED:\nRaw history saved in KV;\nirreversible merge deferred\nuntil query arrives + attention",
         "HIDDEN COST:\n6 rigid bindings left behind:\nBPE, PosEmb, O(T²) KV, 1:1 FFN,\n1-stream skip, fixed depth L.",
         "C4: 80.5% gap at start"),
        ("ERA 4 · 2024–2026", "Systematic Unbinding\n(Frontier Decoupling)",
         "FREED:\nSparse capacity (MoE/Mem),\nDelta fast weights (GDN/RWKV7),\nmHC streams, H-Net, Loops",
         "OPEN CHALLENGE:\nUnify Read (when to merge),\nWrite (when to split) &\nScale (access cost exponent p).",
         "GDN-MoE leads W6B/W2048"),
    ]
    xs = [0.035, 0.275, 0.515, 0.755]
    cw = 0.215
    for i, ((yr, title, freed, cost, tag), x, col) in enumerate(zip(eras, xs, era_colors)):
        cx = x + cw / 2
        # Node on spine
        ax.scatter([cx], [0.685], s=320, color=col, edgecolor="white", linewidth=2.5, zorder=4)
        ax.text(cx, 0.685, str(i + 1), ha="center", va="center", fontsize=11, fontweight="bold", color="white", zorder=5)
        ax.text(cx, 0.745, yr, ha="center", va="center", fontsize=9.2, fontweight="bold", color=col)
        ax.text(cx, 0.805, title, ha="center", va="center", fontsize=11.0, fontweight="bold", color="#0f172a", linespacing=1.18)

        # Card
        _card(ax, x, 0.295, cw, 0.345, fc="#f8fafc", ec=col, lw=1.6, r=0.018)
        _card(ax, x + 0.012, 0.485, cw - 0.024, 0.140, fc="#ffffff", ec="#e2e8f0", lw=0.9, r=0.010, z=2)
        ax.text(x + 0.022, 0.555, freed, ha="left", va="center", fontsize=8.3, color="#0f172a", linespacing=1.35, zorder=3)
        _card(ax, x + 0.012, 0.355, cw - 0.024, 0.118, fc="#fff7ed", ec="#fed7aa", lw=0.9, r=0.010, z=2)
        ax.text(x + 0.022, 0.414, cost, ha="left", va="center", fontsize=7.9, color="#7c2d12", linespacing=1.32, zorder=3)
        # Bottom pill
        _card(ax, x + 0.020, 0.308, cw - 0.040, 0.036, fc=col, ec=col, lw=0.5, r=0.009, z=2)
        ax.text(cx, 0.326, tag, ha="center", va="center", fontsize=7.8, color="white", fontweight="bold", zorder=3)

        if i < 3:
            ax.annotate("", xy=(xs[i + 1] - 0.005, 0.47), xytext=(x + cw + 0.005, 0.47),
                        arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.5", color="#94a3b8", lw=2.0))

    # Bottom takeaway strip: 6 bindings being broken right now
    _card(ax, 0.035, 0.06, 0.935, 0.185, fc="#0f172a", ec="#0f172a", lw=1.0, r=0.018)
    ax.text(0.5, 0.205, "2024–2026 FRONTIER UNLOCK: SIX TRANSFORMER DEFAULTS BEING UNBOUND ONE BY ONE",
            ha="center", va="center", fontsize=9.8, fontweight="bold", color="#38bdf8")
    pills = [
        ("Fixed BPE", "→ Entropy Chunking\n(BLT / H-Net)"),
        ("Abs / Static Pos", "→ Equivariant Decay\n(GDN / RoPE-sparse)"),
        ("Full O(T²) Attn", "→ 3:1 Delta + Sparse\n(GDN-SD / RWKV-7 / QSA)"),
        ("Dense 1:1 FFN", "→ Decoupled Capacity\n(MoE / Mem Layers / N-gram)"),
        ("1-Stream Residual", "→ Multi-Stream Manifold\n(mHC / Gated Residual)"),
        ("Fixed Depth L", "→ Adaptive Loops\n(OperLoop / LiFT / CoT)"),
    ]
    pw = 0.140
    gap = 0.013
    sx = 0.052
    for j, (old, new) in enumerate(pills):
        px = sx + j * (pw + gap)
        _card(ax, px, 0.082, pw, 0.095, fc="#1e293b", ec="#334155", lw=1.0, r=0.010, z=2)
        ax.text(px + pw / 2, 0.151, old, ha="center", va="center", fontsize=7.6, color="#fca5a5", fontweight="bold", zorder=3)
        ax.text(px + pw / 2, 0.111, new, ha="center", va="center", fontsize=7.2, color="#e2e8f0", linespacing=1.25, zorder=3)

    ax.text(0.5, 0.022, "Synthesized from 72,016 aligned historical obs (1950–2026), 31 frontier papers, 1,070+ controlled GPU runs (Antigravity), Scaling-Mechanisms (Codex) & GPT Review.",
            ha="center", va="center", fontsize=7.8, color="#64748b")

    fig.tight_layout(pad=0.6)
    out = OUT / "insight_01_76yr_decoupling_map.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out


def make_insight_02() -> Path:
    """6 Popular Architecture Myths — Tested & Broken (visual mini-plot scorecard)."""
    fig, axes = plt.subplots(2, 3, figsize=(15.6, 8.2))
    fig.subplots_adjust(hspace=0.52, wspace=0.28, top=0.84, bottom=0.08, left=0.055, right=0.97)

    fig.text(0.5, 0.945, "6 Popular Architecture Myths — Tested & Broken by Controlled Data",
             ha="center", va="center", fontsize=17, fontweight="bold", color="#0f172a")
    fig.text(0.5, 0.903, "Before designing the next architecture, eliminate the six intuitions that our cross-checked experiments directly falsify.",
             ha="center", va="center", fontsize=10.6, color="#475569")

    # 1. Myth 1: Universal winner & 1% task-blind law (100% exact Fig 21 regrets)
    ax = axes[0, 0]
    cats = ["W512\n(LM)", "W2048\n(Long)", "VP\n(Perm)", "S_hier_d3\n(3-Parity)"]
    gdn_moe = [0.00, 0.07, 0.76, 0.98]
    modern_tf = [0.20, 0.24, 0.27, 0.94]
    x = np.arange(len(cats))
    ax.bar(x - 0.19, gdn_moe, 0.36, color="#0f766e", label="GDN-MoE-Hybrid")
    ax.bar(x + 0.19, modern_tf, 0.36, color="#2563eb", label="Modern-TF")
    ax.text(0.50, 0.74, "Meanwhile MLP / Mixer:\nhier_d3 = 0.00, VP = 0.00–0.04!", transform=ax.transAxes,
            ha="center", fontsize=6.6, color="#92400e", bbox=dict(boxstyle="round,pad=0.18", fc="#fef3c7", ec="#fcd34d"))
    ax.set_xticks(x); ax.set_xticklabels(cats, fontsize=7.6)
    ax.set_ylim(0, 1.25); ax.set_ylabel("Regret (0=best, 1=worst)", fontsize=8.0)
    ax.set_title("Myth 1: One Static Winner Everywhere\nREALITY: Every model hits 0.73–1.00 worst-axis regret", fontsize=8.8, fontweight="bold", color="#991b1b", pad=7)
    ax.legend(fontsize=6.8, loc="upper left", frameon=True)
    ax.text(0.98, 0.94, "FALSE", transform=ax.transAxes, ha="right", va="top", fontsize=7.2, fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.22", fc="#dc2626", ec="none"))
    ax.grid(axis="y", alpha=0.25, ls="--")

    # 2. Myth 2: Transformer won solely by steeper slope
    ax = axes[0, 1]
    bars = ax.bar(["Start Gap\n(Fixed Drop)", "Added Slope\n(1e16→8e16)"], [79.3, 20.7], color=["#2563eb", "#94a3b8"], width=0.52)
    for b, v in zip(bars, [79.3, 20.7]):
        ax.text(b.get_x() + b.get_width()/2, v + 2.5, f"{v:.1f}%", ha="center", fontsize=9.5, fontweight="bold", color="#0f172a")
    ax.set_ylim(0, 108); ax.set_ylabel("Share of C4 β Gap", fontsize=8.0)
    ax.set_title("Myth 2: TF Won Only via Steeper Slope\nREALITY: 79.3% (F) / 63.9% (F6) from start gap", fontsize=8.8, fontweight="bold", color="#991b1b", pad=7)
    ax.text(0.73, 0.56, "TTT: 18/32 pts have\nHIGHER iso-scale loss\nyet LOWER target FLOPs!", transform=ax.transAxes,
            ha="center", fontsize=6.7, color="#1e3a8a", bbox=dict(boxstyle="round,pad=0.22", fc="#eff6ff", ec="#bfdbfe"))
    ax.text(0.98, 0.94, "MISLEADING", transform=ax.transAxes, ha="right", va="top", fontsize=6.7, fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.22", fc="#d97706", ec="none"))
    ax.grid(axis="y", alpha=0.25, ls="--")

    # 3. Myth 3: More paths = smarter (NAS-Bench-101)
    ax = axes[0, 2]
    eps = ["4 ep", "12 ep", "36 ep", "108 ep"]
    vals = [4.44, 7.37, 3.09, 1.35]
    bars = ax.bar(eps, vals, color="#dc2626", alpha=0.88, width=0.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width()/2, v + 0.25, f"+{v:.2f} pp", ha="center", fontsize=8.2, fontweight="bold", color="#991b1b")
    ax.set_ylim(0, 9.6); ax.set_ylabel("Extra Error Rate (More Paths)", fontsize=8.0)
    ax.set_title("Myth 3: More Paths = Better Efficiency\nREALITY: 11,901 NB101 pairs, 94.5% WORSE", fontsize=8.8, fontweight="bold", color="#991b1b", pad=7)
    ax.text(0.98, 0.94, "REVERSED", transform=ax.transAxes, ha="right", va="top", fontsize=7.0, fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.22", fc="#dc2626", ec="none"))
    ax.grid(axis="y", alpha=0.25, ls="--")

    # 4. Myth 4: MoE at equal active FLOPs is a free lunch
    ax = axes[1, 0]
    labels = ["Modern-TF\n(Dense)", "Modern-MoE\n(Sparse)", "GDN-Attn\n(Dense)", "GDN-MoE\n(Sparse)"]
    taxes = [0.0171, 0.0252, 0.0202, 0.0300]
    cols = ["#64748b", "#dc2626", "#0f766e", "#dc2626"]
    bars = ax.bar(labels, taxes, color=cols, width=0.58)
    for b, v in zip(bars, taxes):
        ax.text(b.get_x() + b.get_width()/2, v + 0.001, f"+{v:.4f}", ha="center", fontsize=7.6, fontweight="bold")
    ax.set_ylim(0, 0.041); ax.set_ylabel("8× Repetition Tax (bit/B)", fontsize=8.0)
    ax.set_title("Myth 4: Sparse MoE Is Always Free Capacity\nREALITY: +47–49% 8× tax & 0/4 Vision reversal", fontsize=8.8, fontweight="bold", color="#991b1b", pad=7)
    ax.text(0.5, 0.80, "Vision GDN-Hybrid: balanced 6.9–7.7/8\nexperts yet loses 4/4 at endpoint (-0.234b)!", transform=ax.transAxes,
            ha="center", fontsize=6.7, color="#991b1b", bbox=dict(boxstyle="round,pad=0.20", fc="#fef2f2", ec="#fecaca"))
    ax.text(0.98, 0.94, "FALSE", transform=ax.transAxes, ha="right", va="top", fontsize=7.2, fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.22", fc="#dc2626", ec="none"))
    ax.grid(axis="y", alpha=0.25, ls="--")

    # 5. Myth 5: Init is just engineering tuning
    ax = axes[1, 1]
    lbl5 = ["Fast-Decay\nInit (0/48)", "Slow-Decay\nGDN-SD (bij)", "Slow-Decay\nGDN-SD (W512)"]
    init_v = [0.000, 0.235, 0.235]
    fin_v = [0.000, 0.146, 0.000]
    x5 = np.arange(3)
    ax.bar(x5 - 0.17, init_v, 0.32, color="#2563eb", label="Init ret125")
    ax.bar(x5 + 0.17, fin_v, 0.32, color="#059669", label="Final ret125")
    ax.set_xticks(x5); ax.set_xticklabels(lbl5, fontsize=7.5)
    ax.set_ylim(0, 0.34); ax.set_ylabel("Memory Retention @ Δt=125", fontsize=8.0)
    ax.set_title("Myth 5: Architecture Alone Sets Capacity\nREALITY: 0/48 trapped vs bidirectional adaptation", fontsize=8.8, fontweight="bold", color="#991b1b", pad=7)
    ax.text(0.03, 0.09, "TRAPPED\n0→0", fontsize=7.0, fontweight="bold", color="#991b1b", ha="center")
    ax.text(0.87, 0.24, "Auto-forgets\n→ 0.000\nβ: 0.50→0.85", fontsize=6.4, color="#065f46", ha="center", transform=ax.transAxes,
            bbox=dict(boxstyle="round,pad=0.16", fc="#ecfdf5", ec="#a7f3d0"))
    ax.legend(fontsize=6.9, loc="upper left", frameon=True)
    ax.text(0.98, 0.94, "FALSE", transform=ax.transAxes, ha="right", va="top", fontsize=7.2, fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.22", fc="#dc2626", ec="none"))
    ax.grid(axis="y", alpha=0.25, ls="--")

    # 6. Myth 6: Stacking tweaks multiplies scaling exponents
    ax = axes[1, 2]
    b6 = ax.bar(["RoPE\nAlone", "SwiGLU\nAlone", "Additive\nExpect", "Actual\nCombined"],
                [0.0809, 0.0703, 0.1512, 0.1267],
                color=["#64748b", "#64748b", "#cbd5e1", "#0f766e"], width=0.56)
    for b, v in zip(b6, [0.0809, 0.0703, 0.1512, 0.1267]):
        ax.text(b.get_x() + b.get_width()/2, v + 0.004, f"-{v:.4f}", ha="center", fontsize=7.6, fontweight="bold")
    ax.set_ylim(0, 0.225); ax.set_ylabel("W512 Loss Improvement (bit/B)", fontsize=8.0)
    ax.set_title("Myth 6: Tweaks Stack Additively\nREALITY: Sub-additive overlap (+0.0245b) & γ bottleneck", fontsize=8.8, fontweight="bold", color="#991b1b", pad=7)
    ax.text(0.36, 0.85, "Bottleneck law γ = ab/(a+b):\n+35% on 1 axis → only ~+4% overall!", transform=ax.transAxes,
            ha="center", va="center", fontsize=6.6, color="#0f766e", bbox=dict(boxstyle="round,pad=0.20", fc="#f0fdfa", ec="#99f6e4"))
    ax.text(0.98, 0.94, "RETRACTED", transform=ax.transAxes, ha="right", va="top", fontsize=6.6, fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.22", fc="#dc2626", ec="none"))
    ax.grid(axis="y", alpha=0.25, ls="--")

    for ax in axes.ravel():
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.text(0.5, 0.018, "Evidence: Antigravity Wave 6 (260/260 GPU, W6_CPU_DYNAMICS 280 runs), Codex NAS-Bench-101 (11,901 pairs) & Scaling-Mechanisms, GPT C4/TTT audit.",
             ha="center", va="center", fontsize=8.0, color="#64748b")

    out = OUT / "insight_02_six_myths_vs_reality.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out


def make_insight_03() -> Path:
    """The Core Tension of Scaling: Read (Merge Timing) × Write (Gradient Coherence) × Scale (Access Exponent)."""
    fig = plt.figure(figsize=(15.8, 6.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.05, 1.15], wspace=0.20, left=0.03, right=0.97, top=0.80, bottom=0.10)

    fig.text(0.5, 0.935, "First Principles of How Architectures Scale: Read  ×  Write  ×  Access Cost",
             ha="center", va="center", fontsize=16.8, fontweight="bold", color="#0f172a")
    fig.text(0.5, 0.875, "Three independent tracks (Antigravity × Codex × GPT) converge on one unified tension: keep distinctions alive, share rules safely, retrieve cheaply.",
             ha="center", va="center", fontsize=10.3, color="#475569")

    # Pillar 1: READ — Merge Timing
    ax1 = fig.add_subplot(gs[0])
    ax1.set_xlim(0, 1); ax1.set_ylim(0, 1); ax1.axis("off")
    _card(ax1, 0.01, 0.02, 0.98, 0.95, fc="#eff6ff", ec="#3b82f6", lw=1.8, r=0.025)
    ax1.text(0.5, 0.90, "1. READ · Merge Timing", ha="center", va="center", fontsize=12.5, fontweight="bold", color="#1e3a8a")
    ax1.text(0.5, 0.83, "Never destroy distinctions BEFORE\nthe query Q arrives!", ha="center", va="center", fontsize=8.8, color="#1d4ed8", fontweight="bold")
    # Bad flow: Early merge
    _card(ax1, 0.06, 0.56, 0.88, 0.21, fc="#fef2f2", ec="#fca5a5", lw=1.0, r=0.015, z=2)
    ax1.text(0.5, 0.72, "✗ EARLY MERGE (Information Destroyed)", ha="center", fontsize=7.9, fontweight="bold", color="#991b1b", zorder=3)
    ax1.text(0.5, 0.625, "x₁, x₂, x₃  ──►  Z (compressed)  ──►  Q arrives\nNo compute after Z can recover lost I(Y; X | Z, Q)!",
             ha="center", va="center", fontsize=7.7, color="#7f1d1d", linespacing=1.45, zorder=3)
    # Good flow: Deferred re-read
    _card(ax1, 0.06, 0.30, 0.88, 0.22, fc="#f0fdf4", ec="#86efac", lw=1.0, r=0.015, z=2)
    ax1.text(0.5, 0.47, "✓ DEFERRED RE-READ (Evidence Intact)", ha="center", fontsize=7.9, fontweight="bold", color="#166534", zorder=3)
    ax1.text(0.5, 0.375, "Cheap summary  ──►  Q asks  ──►  Sparse block read\nSharper memory enables simpler, more general rules!",
             ha="center", va="center", fontsize=7.7, color="#14532d", linespacing=1.45, zorder=3)
    _card(ax1, 0.06, 0.07, 0.88, 0.18, fc="#1e3a8a", ec="#1e3a8a", lw=0.5, r=0.014, z=2)
    ax1.text(0.5, 0.16, "L − H(Y|X,Q) = I(Y;X|Z,Q) + E[KL(p || q)]\nProof: Codex E27 + Wave 6 S_hier_d3 & V→VP",
             ha="center", va="center", fontsize=7.8, color="white", fontweight="bold", linespacing=1.45, zorder=3)

    # Pillar 2: WRITE — Gradient Coherence
    ax2 = fig.add_subplot(gs[1])
    ax2.set_xlim(0, 1); ax2.set_ylim(0, 1); ax2.axis("off")
    _card(ax2, 0.01, 0.02, 0.98, 0.95, fc="#f0fdfa", ec="#0f766e", lw=1.8, r=0.025)
    ax2.text(0.5, 0.90, "2. WRITE · Gradient Coherence", ha="center", va="center", fontsize=12.5, fontweight="bold", color="#115e59")
    ax2.text(0.5, 0.83, "Share where updates agree; split ONLY\non reproducible gradient conflict!", ha="center", va="center", fontsize=8.8, color="#0f766e", fontweight="bold")
    # Same direction -> share
    _card(ax2, 0.06, 0.56, 0.88, 0.21, fc="#ecfdf5", ec="#6ee7b7", lw=1.0, r=0.015, z=2)
    ax2.text(0.5, 0.72, "✓ COMPATIBLE (g₁ · g₂ > 0) → SHARE W", ha="center", fontsize=7.8, fontweight="bold", color="#065f46", zorder=3)
    ax2.annotate("", xy=(0.48, 0.635), xytext=(0.24, 0.60), arrowprops=dict(arrowstyle="-|>", color="#059669", lw=2.3), zorder=4)
    ax2.annotate("", xy=(0.48, 0.648), xytext=(0.24, 0.67), arrowprops=dict(arrowstyle="-|>", color="#0d9488", lw=2.3), zorder=4)
    ax2.text(0.71, 0.635, "1 experience\nteaches many\nfuture cases!", ha="center", va="center", fontsize=7.4, color="#064e3b", zorder=3)
    # Conflict -> split W +/- D
    _card(ax2, 0.06, 0.30, 0.88, 0.22, fc="#fff7ed", ec="#fdba74", lw=1.0, r=0.015, z=2)
    ax2.text(0.5, 0.47, "⚡ CONFLICT (g₁ · g₂ < 0) → SPLIT W ± D", ha="center", fontsize=7.8, fontweight="bold", color="#9a3412", zorder=3)
    ax2.annotate("", xy=(0.20, 0.39), xytext=(0.40, 0.39), arrowprops=dict(arrowstyle="-|>", color="#dc2626", lw=2.3), zorder=4)
    ax2.annotate("", xy=(0.60, 0.39), xytext=(0.40, 0.39), arrowprops=dict(arrowstyle="-|>", color="#2563eb", lw=2.3), zorder=4)
    ax2.text(0.80, 0.39, "D₀ = 0\n(zero shock\nat birth!)", ha="center", va="center", fontsize=7.2, color="#7c2d12", zorder=3)
    _card(ax2, 0.06, 0.07, 0.88, 0.18, fc="#115e59", ec="#115e59", lw=0.5, r=0.014, z=2)
    ax2.text(0.5, 0.16, "Cross-batch gate: ⟨g₁ᵁ − g₂ᵁ, P(g₁ⱽ − g₂ⱽ)⟩ > 0\nEliminates noise; load balance ≠ compatibility!",
             ha="center", va="center", fontsize=7.5, color="white", fontweight="bold", linespacing=1.45, zorder=3)

    # Pillar 3: SCALE — Exact solvable Zipf Scaling Exponent curve
    ax3 = fig.add_subplot(gs[2])
    p_vals = np.linspace(0.0, 1.2, 120)
    s = 2.0
    g_ideal = (s - 1.0) / (s + p_vals)
    # With routing error exponent r=0.25 vs r=0.75 (m=min(s-1,r), b=(s-1)/s)
    def g_err(p, r):
        m = min(s - 1.0, r); b = (s - 1.0) / s
        return 1.0 / (p / m + 1.0 / b)
    ax3.plot(p_vals, g_ideal, color="#0f766e", lw=2.8, label="Exact access: γ∞ = (s−1)/(s+p)")
    ax3.plot(p_vals, g_err(p_vals, 0.75), color="#2563eb", lw=2.2, ls="--", label="Sparse index (r=0.75, safe)")
    ax3.plot(p_vals, g_err(p_vals, 0.25), color="#dc2626", lw=2.2, ls=":", label="Bad routing (r=0.25, WORSE!)")
    # Highlight key points at s=2
    ax3.scatter([0.0, 0.5, 1.0], [0.5, 0.4, 1/3], color="#0f766e", s=58, zorder=5)
    ax3.scatter([0.5], [0.25], color="#dc2626", marker="X", s=85, zorder=5)
    ax3.annotate("O(1) ideal\nγ∞ = 0.500", xy=(0.0, 0.5), xytext=(0.08, 0.515), fontsize=7.6, fontweight="bold", color="#0f766e")
    ax3.annotate("O(√K)\nγ∞ = 0.400", xy=(0.5, 0.4), xytext=(0.55, 0.425), fontsize=7.4, fontweight="bold", color="#0f766e")
    ax3.annotate("Linear scan\nγ∞ = 0.333", xy=(1.0, 1/3), xytext=(0.82, 0.37), fontsize=7.4, fontweight="bold", color="#0f766e")
    ax3.annotate("p=0.5, r=0.25\nγ∞ drops to 0.250!", xy=(0.5, 0.25), xytext=(0.55, 0.175),
                 fontsize=7.3, fontweight="bold", color="#991b1b",
                 arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.2))
    ax3.set_xlim(-0.04, 1.18); ax3.set_ylim(0.12, 0.56)
    ax3.set_xlabel("Access Cost Exponent p  (Cost per sample ∝ Kᵖ)", fontsize=9.0, fontweight="bold")
    ax3.set_ylabel("Asymptotic Scaling Exponent γ∞ (s = 2)", fontsize=9.0, fontweight="bold")
    ax3.set_title("3. SCALE · Access Cost vs Routing Error", fontsize=12.0, fontweight="bold", color="#0f172a", pad=10)
    ax3.legend(fontsize=7.5, loc="lower left", frameon=True)
    ax3.grid(alpha=0.25, ls="--")
    ax3.spines["top"].set_visible(False); ax3.spines["right"].set_visible(False)

    fig.text(0.5, 0.025, "Sources: Codex Scaling-Mechanisms (solvable Zipf theorem + cross-batch S), GPT Review (W ± D differential parameter), Antigravity Report 17 & Wave 6.",
             ha="center", va="center", fontsize=8.0, color="#64748b")

    out = OUT / "insight_03_read_write_first_principles.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out


def make_insight_04() -> Path:
    """Deconstructing Transformer's 6 Defaults -> Unified Post-Transformer Blueprint."""
    fig, ax = plt.subplots(figsize=(15.5, 7.6))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    ax.text(0.5, 0.945, "Beyond Transformer: Replacing 6 Rigid Defaults with First-Principles Modules",
            ha="center", va="center", fontsize=16.8, fontweight="bold", color="#0f172a")
    ax.text(0.5, 0.898, "A testable design blueprint unifying Antigravity A-FSLM, Codex Deferred Re-Read × Conflict Split, and GPT W ± D Free-Degree Growth.",
            ha="center", va="center", fontsize=10.3, color="#475569")

    # Column Headers
    _card(ax, 0.04, 0.785, 0.36, 0.068, fc="#fef2f2", ec="#ef4444", lw=1.4, r=0.012)
    ax.text(0.22, 0.819, "2017 TRANSFORMER (6 Rigid Defaults)", ha="center", va="center", fontsize=10.4, fontweight="bold", color="#991b1b")
    _card(ax, 0.45, 0.785, 0.51, 0.068, fc="#f0fdfa", ec="#0f766e", lw=1.6, r=0.012)
    ax.text(0.705, 0.819, "NEXT-GEN POST-TRANSFORMER BLUEPRINT (Testable P1–P4)", ha="center", va="center", fontsize=10.4, fontweight="bold", color="#115e59")

    rows = [
        ("1. Input Layer",
         "Fixed BPE / 4×4 hard patches\nSpends equal FLOPs on noise & signal",
         "Entropy-Driven Dynamic Chunking  (BLT / H-Net)\nAllocates fine resolution only where entropy/surprise spikes",
         "#6366f1"),
        ("2. Residual Bus",
         "Single narrow stream: x + F(x)\nEarly irreversible mixing & norm dilution",
         "K-Stream Manifold Residual  (mHC / Sinkhorn-Knopp, K=4)\nKeeps raw details orthogonal; enforces spectral norm ≤ 1",
         "#2563eb"),
        ("3. Context Mixer",
         "Full O(T²) Softmax + static Abs/RoPE\nMemory grows linearly; TC⁰ state ceiling",
         "3:1 Slow-Decay High-Rank Fast Weights  (GDN-SD / DeltaProduct)\n+ Demand-Triggered Sparse Block Re-Read  (MLA / QSA fallback)",
         "#0f766e"),
        ("4. Slow Memory",
         "Dense FFN (1:1 capacity ↔ FLOPs)\nLoad-balanced MoE ignores grad conflict",
         "Off-Backbone Sparse Factual Table  (Memory Layers / N-gram)\n+ Conflict-Driven Parameter Split  (W ± D only on cross-batch conflict)",
         "#d97706"),
        ("5. Depth & Compute",
         "Uniform fixed depth L for every token\nNaive weight-tying underperforms on LM",
         "Continuous-Depth Optimization Loop  (OperLoop / LiFT)\nExplicit descent coordinate + entropy-triggered early exit",
         "#7c3aed"),
    ]

    ys = [0.640, 0.500, 0.360, 0.220, 0.080]
    rh = 0.112
    for (stage, old_t, new_t, col), y in zip(rows, ys):
        # Stage badge
        _card(ax, 0.04, y, 0.105, rh, fc=col, ec=col, lw=0.8, r=0.012, z=2)
        ax.text(0.0925, y + rh / 2, stage, ha="center", va="center", fontsize=8.4, color="white", fontweight="bold", zorder=3)
        # Old card
        _card(ax, 0.152, y, 0.248, rh, fc="#ffffff", ec="#fca5a5", lw=1.1, r=0.012, z=2)
        ax.text(0.276, y + rh / 2, old_t, ha="center", va="center", fontsize=7.9, color="#7f1d1d", linespacing=1.42, zorder=3)
        # Arrow
        ax.annotate("", xy=(0.448, y + rh / 2), xytext=(0.404, y + rh / 2),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.5", color=col, lw=2.4))
        # New card
        _card(ax, 0.45, y, 0.51, rh, fc="#f8fafc", ec=col, lw=1.5, r=0.012, z=2)
        ax.text(0.470, y + rh / 2, new_t, ha="left", va="center", fontsize=8.3, color="#0f172a", linespacing=1.45, fontweight="bold", zorder=3)

    # Vertical spine inside right blueprint showing flow
    for i in range(4):
        ax.annotate("", xy=(0.705, ys[i + 1] + rh + 0.002), xytext=(0.705, ys[i] - 0.002),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.35", color="#94a3b8", lw=1.6))

    ax.text(0.5, 0.025, "IMPORTANT: This blueprint is a falsifiable research proposal (Experiments P1–P4), NOT a proven 100B-scale frontier law. See Report 17 & CONTRIBUTING.md.",
            ha="center", va="center", fontsize=8.0, color="#64748b", style="italic")

    fig.tight_layout(pad=0.6)
    out = OUT / "insight_04_nextgen_architecture_blueprint.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    outs = [make_insight_01(), make_insight_02(), make_insight_03(), make_insight_04()]
    for p in outs:
        print(f"SAVED {p.relative_to(REPO)} ({p.stat().st_size // 1024} KiB)")


if __name__ == "__main__":
    main()
