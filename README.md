<div align="center">

# Architecture-Language

### **What Actually Makes Intelligence Scale? — 76 Years of ML (1950–2026) Under One Controlled Lens**

**[English](README.md) · [简体中文](README_ZH.md)**

[![License: MIT / CC-BY-4.0](https://img.shields.io/badge/License-MIT%20%2F%20CC--BY--4.0-0f766e.svg)](LICENSE)
[![Unit Tests: 40/40 Passing](https://img.shields.io/badge/Tests-40%2F40%20Passing-16a34a.svg)](CONTRIBUTING.md)
[![3-Agent Audit](https://img.shields.io/badge/Adversarial%20Audit-Antigravity%20%C3%97%20Codex%20%C3%97%20GPT-2563eb.svg)](#-three-independent-research-tracks-one-shared-truth)
[![Data Scale](https://img.shields.io/badge/Scale-72K%20Obs%20%C2%B7%201%2C070%2B%20GPU%20Runs%20%C2%B7%205.08M%20NB101-7c3aed.svg)](DATA_ATTRIBUTION.md)
[![Timeline](https://img.shields.io/badge/Span-1950--2026-334155.svg)](#visual-highlights)

*An open, reproducible, adversarially cross-checked research repository asking the first-principles question behind Transformer, SSM, GDN, MoE, Looped, and Post-Transformer architectures.*

</div>

---

> ### **The Core Thesis**
>
> **Seventy-six years of AI progress is not a mystery sequence of clever operators.**  
> It is the progressive **decoupling of previously bound computational degrees of freedom** — learning to **keep meaningful distinctions accessible before irreversible merging**, **maximize shared updates across experiences that follow the same rule**, **split parameters only where reproducible gradient conflict persists**, and **keep per-decision access cost growing slower than total stored capacity**.

This repository brings together **three independent research tracks** (**Antigravity**, **Codex**, and **GPT**) that audited, falsified, and cross-checked each other across **72,016 aligned historical observations (1950–2026)**, **1,070+ controlled dual-RTX-4090 GPU training trajectories (Waves 1–6)**, **1,352 CPU mechanism/universality fits**, **5.08M NAS-Bench-101 records**, **86 zero-lookup PyTorch computation-graph topologies**, and **31+ dissected 2017–2026 frontier mechanisms**.

*We do not hide failed hypotheses or cherry-pick leaderboards — we publish our own retractions right next to our breakthroughs.*

---

## ⚡ 6 Shattered Myths (What the Evidence Actually Shows)

| Common Industry Myth | Empirical Reality | Proof & Artifact |
|---|---|---|
| **1. "One universal architecture wins everywhere (with a 1% task-blind law)."** | **Falsified.** Every frontier model hits `0.73–1.00` worst-axis regret across our 7-axis matrix. `Modern-TF / GDN-MoE-Hybrid` collapse on distant 3-way parity (`S_hier_d3`: `0/4` CF sensitivity), while `MLP / MLP-Mixer / ConvNeXt` nail the `5%` Bayes floor; on fixed-permuted vision (`VP`), `6 MLP` beats every modern Transformer/Hybrid/ResNet. Cost-inversion amplifies `1.35%` loss error into **`34%–43%`** FLOP error. | [Report 16](Antigravity-Research/reports/16-cycle6-wave6-empirical-synthesis-and-codex-reconciliation-zh.md) · [`fig21`](Antigravity-Research/figures/fig21_7axis_input_agnostic_universality_heatmap.png) · [`Scaling-Mechanisms`](Scaling-Mechanisms/README.md) |
| **2. "Transformer won purely on a steeper scaling slope."** | **Misleading.** On raw C4 curves (`10^16 → 8×10^16 F`), **`80.5%`** of Transformer's log-FLOP advantage over LSTM exists at the start of the window; holding the start gap fixed reproduces **`79.3%`** (`63.9%` alt FLOPs) of the local `β` gap. Moreover, **price (`P`) and learning quality (`Q`) often diverge**: in `18 / 32` matched TTT points, the faster model has *higher* iso-scale loss yet *lower* target-matched FLOPs! | [`GPT Review`](External-Reviews/GPT-Scaling-Review/SYNTHESIS_REPORT_ZH.md) · [`Scaling-Mechanisms`](Scaling-Mechanisms/README.md) |
| **3. "More computational paths & denser wiring mean higher intelligence."** | **Reversed.** Across **`11,901` matched NAS-Bench-101 groups (`44,676` nets)** controlling params, FLOPs, ops, width, degree, and max depth, **more input-to-output paths yield `+1.35 to +7.37 pp` higher error** (`94.5%` direction across `201` skeleton classes). **When** raw evidence merges matters more than path count. | [`跨来源标定.md`](Neural-Efficiency/跨来源标定.md) |
| **4. "Sparse MoE at equal active FLOPs is a free lunch."** | **Falsified under data scarcity & vision.** At `8×` multi-epoch repetition (`lr=1e-3`, exact FLOP match), **MoE pays `+47%–49%` higher repetition tax** than identical dense backbones (`Modern-MoE +0.0252 vs +0.0171`; `GDN-MoE +0.0300 vs +0.0202`). Across `4/4` vision `GDN-Hybrid` pairs, sparse **wins at half-budget yet loses at endpoint (`-0.2342 bit`)** despite balanced routing (`6.89–7.69 / 8` effective experts)! | [`fig23`](Antigravity-Research/figures/fig23_multi_epoch_repetition_tax_1x_2x_8x.png) · [`wave_matches.csv`](Scaling-Mechanisms/results/wave_matches.csv) |
| **5. "Architecture determines capacity; initialization is mere tuning."** | **Falsified.** Expressive ≠ reachable. Fast-decay `Mamba-2 / GDN / SSM-Attn` are trapped at `ret125 = 0.000 → 0.000` in **`0 / 48` runs** (irreversible absorbing saddle). Changing *only* gate init (`48 GDN-SD`) unlocks `bij16` binding **and** lets the model learn to forget faster on `W512` (`β: 0.50 → 0.85`). On ResNet, augmentation alone widens relative efficiency `1.245× → 2.324×`. | [`fig24`](Antigravity-Research/figures/fig24_asymmetric_memory_saddle_and_spectral_dynamics.png) · [`Report14独立复核.md`](Neural-Efficiency/Report14独立复核.md) |
| **6. "Stacking winning tweaks multiplies scaling gains."** | **Overstated.** `RoPE (-0.0809)` + `SwiGLU (-0.0703)` yield `-0.1267` (sub-additive overlap `+0.0245 bit`, **retracted** our earlier synergy claim). Under two-axis scaling `γ = ab/(a+b)`, improving one axis by `+35%` while the other softens lifts the overall exponent by only **`~4%`**. | [`DATA-CORRECTIONS.md`](Antigravity-Research/collaboration/DATA-CORRECTIONS.md) · [`Scaling-Mechanisms`](Scaling-Mechanisms/README.md) |

---

## 📊 Visual Highlights

<table>
  <tr>
    <td width="50%">
      <img src="Antigravity-Research/figures/fig09_v4_split_axis_1950_2026_evolution.png" alt="1950–2026 Intelligence per Training Compute Evolution" />
      <p align="center"><sub><b>Fig 09 (v4)</b> — 1950–2026 aligned training-compute efficiency evolution (split-axis: classical era → Transformer & frontier acceleration).</sub></p>
    </td>
    <td width="50%">
      <img src="Antigravity-Research/figures/fig21_7axis_input_agnostic_universality_heatmap.png" alt="7-Axis Input-Agnostic Universality Heatmap" />
      <p align="center"><sub><b>Fig 21</b> — Wave 6 7-axis normalized regret matrix, <code>V → VP</code> spatial-bias drop, and <code>S_hier_d3</code> 3-way parity counterfactual sensitivity (<code>15/56</code>).</sub></p>
    </td>
  </tr>
  <tr>
    <td width="50%">
      <img src="Antigravity-Research/figures/fig22_frontier_chinchilla_5x_scale_and_w2048_hybrids.png" alt="Frontier 5x Scaling and W2048 Ranking" />
      <p align="center"><sub><b>Fig 22</b> — <code>W6B</code> 5× scaling (<code>2.00e15 F</code>): <code>52 GDN-MoE-Hybrid</code> leads non-LSTM models at both <code>med (1.7092)</code> &amp; <code>large (1.8110)</code>; <code>48 GDN-SD (1.8130)</code> flips past <code>46 Modern-MoE (1.9702)</code>!</sub></p>
    </td>
    <td width="50%">
      <img src="Antigravity-Research/figures/fig23_multi_epoch_repetition_tax_1x_2x_8x.png" alt="Multi-Epoch Repetition Tax 1x vs 2x vs 8x" />
      <p align="center"><sub><b>Fig 23</b> — <code>W6C</code> repetition tax (<code>lr=1e-3</code> &amp; FLOPs matched): <code>2×</code> ≈ 0, while <code>8×</code> exposes <code>MoE +47–49%</code> tax and <code>Mamba-2 (+0.0333)</code> vs <code>GDN-SD (+0.0162)</code>.</sub></p>
    </td>
  </tr>
</table>

<details>
<summary><b>Click to view more figures: Memory-Gate Saddle, Spectral Convergence &amp; Hardened Law v2 (<code>fig24</code>, <code>fig25</code>)</b></summary>

<p align="center">
  <img src="Antigravity-Research/figures/fig24_asymmetric_memory_saddle_and_spectral_dynamics.png" width="96%" alt="Memory-Gate Saddle and Spectral Convergence" /><br/>
  <sub><b>Fig 24</b> — Asymmetric absorbing saddle (<code>0/48</code> fast-decay escapes), heavy-tail spectral convergence (<code>α → 2.0</code>) vs SSM norm blow-up (<code>3.5–5.1×</code>), and live probe sign flip (<code>output_eff_rank</code>: <code>V ρ=+0.71*</code> vs <code>VP ρ=-0.49*</code>).</sub>
</p>
<p align="center">
  <img src="Antigravity-Research/figures/fig25_zero_lookup_law_v2_hardened_and_codex_reconciliation.png" width="96%" alt="Hardened Zero-Lookup Law v2" /><br/>
  <sub><b>Fig 25</b> — Zero-lookup Law v2 (86 topologies, <code>rename_diff = 0.0</code>, <code>log(y)</code> link, <code>clip_z = 3.0</code>) across fine vs merged <code>Broad_Transformer</code> LOFO &amp; <code>C(2.20 bit)</code> <code>1.414×</code> label-quantization floor.</sub>
</p>

</details>

---

## 🧠 Five Unified First-Principles Laws (3-Track Convergence)

1. **Information Accessibility & Merge-Timing Law**  
   $L - H(Y\mid X,Q) = I(Y;X\mid Z,Q) + \mathbb{E}\,D_{\mathrm{KL}}(p\|q)$. Whatever distinction is lost inside bottleneck $Z$ before query $Q$ arrives can never be recovered by downstream depth or compute. *Counterintuitively: sharper memory enables simpler, more general rules.*
2. **Two-Timescale Decoupling & Mesa-Optimization Law**  
   Slow factual knowledge belongs in low-access-exponent sparse stores (MoE / memory layers / N-gram tables). Fast context binding behaves as online optimization ($S_t = \alpha_t S_{t-1}(I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top$) — **selective erasure beats additive decay** (`GDN-SD` shows `1,499×` stronger key-coupling than `Mamba-2-SD` and half the `8×` repetition tax).
3. **Selective Sharing & Reproducible Gradient-Conflict Law**  
   First-order transfer from sample $i$ to unseen sample $j$ is $\eta\,g_j^\top P g_i$. Maximize parameter sharing where updates agree; **only split degrees of freedom where *cross-batch independent* gradients show reproducible conflict** ($S = w_1w_2(\hat g_1^U - \hat g_2^U)^\top P(\hat g_1^V - \hat g_2^V)$ / $W \pm D$). Load balance ≠ learning compatibility!
4. **Reachability Saddle & Manifold Stability Law**  
   Initialization and topological conservation are **first-class architectural variables**: fast-decay init locks recurrences in absorbing saddles (`0/48` escapes), while unconstrained mixing causes norm blow-up. Healthy training drives spectra toward the heavy-tail optimum ($\alpha \approx 2.0$).
5. **Two-Axis Bottleneck & Cost-Bill Law**  
   $$\gamma = \frac{ab}{a+b}, \qquad \gamma_\infty = \frac{s-1}{s+p}, \qquad G = P \times Q, \qquad \kappa' = \kappa - \frac{\ln(h_1/h_0)}{\ln(C_1/C_0)}$$
   A mechanism improves long-horizon scaling only if it lowers access exponent $p$ **without** letting routing/retrieval error decay too slowly — and its overhead ratio $h_1/h_0$ must not quietly outpace its learning gain $Q$.

---

## 🏗️ Three Independent Research Tracks, One Shared Truth

| Track | Primary Focus & Unique Assets | Key Audit Catches & Public Self-Corrections |
|---|---|---|
| **Antigravity** (`Antigravity-Research/`) | `72,016`-row 1950–2026 corpus, `1,070+` dual-4090 GPU runs (Waves 1–6), `104` CUDA counterfactuals, `86` zero-lookup PyTorch graph topologies, `A-FSLM` blueprint | Retracted `W2B/W3A/W4A` (`0/248` `BoV*` shortcut), `eva/eval` regex leak (`ρ: 0.709 → 0.118`), `RoPE+SwiGLU` synergy (`+0.0245` overlap), and `v1` linear extrapolation (`LSTM -2.9604`) |
| **Codex** (`Neural-Efficiency/`, `Unified-Study/`, `Design-Evidence/`, `Scaling-Mechanisms/`, etc.) | `NAS-Bench-101` (`423,624` archs / `5.08M` records), `26,802` controlled trainings, `E22/E27` interventions, `76` scaling comparisons, solvable Zipf scaling theorem $\gamma_\infty=(s-1)/(s+p)$ | Caught Primary Wave 1 WAL omission (`B2-VP-09-3911`), `W3C tiny-16/29` `d_state=32` drift (`-6.17%`), `4.78%` survivorship (`17/23`), `1.414×` `C(2.20)` label floor, & Wave 6 vision MoE reversal |
| **GPT** (`External-Reviews/GPT-Scaling-Review/`) | Independent audit of commit `435d1fe` (`276` files, `34` SQLite shards), C4 start-gap counterfactual, equal-target $\kappa$, FineWeb equal-loss capability fingerprints, `W ± D` free-degree growth | Demonstrated `79.3%` (`63.9%`) of C4 local `β` gap stems from start advantage; proved `Untied-Grow` task-gain rank stability (`ρ = 0.960`, `192/264`, same-corpus caveat noted) |

---

## 🧭 5-Minute Role-Based Reading Map

| Who You Are | Start Here (Recommended Order) |
|---|---|
| **Advisor / PI / Lab Member** | 1. [Report 17 — Post-Transformer First Principles & `A-FSLM` Blueprint](Antigravity-Research/reports/17-post-transformer-first-principles-and-nextgen-architecture-blueprint-zh.md) · 2. [`Scaling-Mechanisms`](Scaling-Mechanisms/README.md) · 3. [`GPT Review`](External-Reviews/GPT-Scaling-Review/SYNTHESIS_REPORT_ZH.md) |
| **Architecture Designer** | 1. Use the **5-Question Pre-Training Checklist** below · 2. [Report 16 — Wave 6 Synthesis](Antigravity-Research/reports/16-cycle6-wave6-empirical-synthesis-and-codex-reconciliation-zh.md) · 3. [P1–P5 Open Problems](CONTRIBUTING.md#c-tackle-one-of-our-open-high-leverage-research-problems-p1p5) |
| **Scaling-Law / Empirical Researcher** | 1. [`Report14独立复核.md`](Neural-Efficiency/Report14独立复核.md) & [`跨来源标定.md`](Neural-Efficiency/跨来源标定.md) · 2. [`CROSS-VALIDATION.md`](Antigravity-Research/collaboration/CROSS-VALIDATION.md) · 3. [`DATA-CORRECTIONS.md`](Antigravity-Research/collaboration/DATA-CORRECTIONS.md) |
| **Open-Source Contributor** | 1. [`CONTRIBUTING.md`](CONTRIBUTING.md) · 2. [`DATA_ATTRIBUTION.md`](DATA_ATTRIBUTION.md) · 3. Open an Issue using our [Counterexample](.github/ISSUE_TEMPLATE/falsification-counterexample.md) or [Arch Audit](.github/ISSUE_TEMPLATE/new-architecture-audit.md) templates |

### The 5-Question Pre-Training Checklist (Before Writing a Single Training Loop)
1. **Merge Timing**: Does the architecture irreversibly mix distinctions before the query arrives?
2. **Read/Write Split**: Do new parameters raise active matrix FLOPs, or only low-exponent slow memory? Does fast state support selective erasure?
3. **Gradient Coherence**: When routing/splitting updates, are separated samples *actually* in reproducible gradient conflict — or merely load-balanced?
4. **Reachability**: At `step 0`, is the long-range Jacobian reachable (no fast-decay saddle) and the spectral norm controlled?
5. **Scaling Bill**: Does the gain compound with scale/context, or does an uncounted overhead ratio $h_1/h_0$ eat it alive?

---

## 🔭 Next-Gen Post-Transformer Direction

Synthesizing all three tracks points directly beyond "patching Transformer" toward a unified **Deferred Re-Read + Conflict-Driven Multi-Stream Machine**:
- **Input**: Entropy-driven dynamic chunking (`H-Net` / `BLT`) — remove hidden tokenizer & hard-patch biases (`V→VP` proof).
- **Backbone**: Manifold-constrained multi-stream residual (`mHC`, `K=4`, Sinkhorn-Knopp) — preserve orthogonal raw channels while keeping spectral norm $\le 1$.
- **Context**: `3:1` high-rank slow-decay fast weights (`GDN-SD` / `DeltaProduct`) + **demand-triggered sparse block re-read** (`MLA/QSA` fallback).
- **Long-Term Memory**: Static factual tables off-backbone + **conflict-driven parameter growth** ($W \pm D$ only where independent gradients disagree *after* re-reading sufficient evidence).
- **Depth**: Explicit gradient-descent continuous-depth looping (`OperLoop` / `LiFT`) with entropy-triggered compute allocation.

---

## 🚀 Quick Start & Reproduction

```bash
git clone https://github.com/BRSAMAyu/Architecture-Language.git
cd Architecture-Language
python3 -m pip install numpy scipy pandas pyarrow torch matplotlib scikit-learn

# 1. Run all 40 Antigravity unit tests (incl. Cycle 1/2 SHA-256 freezes & zero-lookup v2 graph extractor)
cd Antigravity-Research && python3 -m unittest \
  calculator/test_calculator.py \
  calculator/test_calculator_v1.py \
  scripts/test_arch_features.py \
  scripts/test_cycle3_alignment.py \
  scripts/test_v02_database_and_graph.py \
  scripts/test_graph_primitives_v2.py \
  experiments/server_8h_v02/test_server_8h_v02.py

# 2. Run GPT independent sensitivity checks (no GPU needed)
cd ../External-Reviews/GPT-Scaling-Review && python3 check.py

# 3. Rebuild Antigravity SQLite DB & verify SHA-256 manifest from Shared-Data/normalized/ (~26 MB)
cd ../../Antigravity-Research && python3 scripts/sync_v02_sqlite.py && python3 scripts/rebuild_manifest.py
```

### Repository Map
```text
Architecture-Language/
├── Antigravity-Research/   # Reports 01–17, fig01–fig25, zero-lookup graph v2, Wave 1–6 SQLite/curves/probes
├── Shared-Data/            # Normalized cross-paradigm Parquet tables (~26 MB), schemas & SHA-256 manifest
├── Scaling-Mechanisms/     # Codex: 76 scaling comparisons, Zipf theorem, Wave 6 MoE reversal & read/write theory
├── Neural-Efficiency/      # Codex: Report 14 audit, NAS-Bench-101 (423K archs), E22/E27 interventions
├── Unified-Study/          # Codex: Unified protocols, cross-check CSV/Parquet tables & figures
├── Design-Evidence/        # Codex: C4, FineWeb/Edu, TTT, Chinchilla, & literature indices
├── External-Reviews/       # GPT independent audit package (analyse.py, check.py, 24 CSVs & bilingual report)
├── Empirical-Atlas/ · Structure-Test/ · Transfer-Scale/ · Training-History/ · Server-8h/ · ATG-v02-review/
├── DATA_ATTRIBUTION.md · CONTRIBUTING.md · CITATION.cff · LICENSE · README_ZH.md
```

---

## ⚠️ Honest Limitations (Read Before Citing!)

1. **Goal E (`≤ 1%` compute-multiplier prediction) is NOT achieved.** Under hardened zero-lookup Law v2 (`86` topologies, `log(y)`, `clip_z = 3.0`), `C5+W6 W512 1.98e14 F` (`n=21/27`) hits **`5.23%`** fine-family / **`8.28%`** merged-`Broad_Transformer` LOFO loss error, while linear target cost `C(2.20 bit)` remains **`34.26%–36.34%`** (`0.0%` within `1%`, `1.414×` checkpoint spacing floor).
2. **Scale boundary**: Dual-4090 Wave 1–6 runs are **1M–15M parameter byte-level mechanistic experiments**. They reliably reveal saddles, merge timing, inductive reversals, and repetition-tax signs — they must **not** be extrapolated verbatim as 100B-scale absolute scores.
3. **Dataset scope**: Raw weights, bulk per-sample dumps, and third-party paper PDFs (~`33.4 GiB`) are excluded via `.gitignore`; see [`DATA_ATTRIBUTION.md`](DATA_ATTRIBUTION.md) for the 4-tier policy and upstream licenses.

---

## 🤝 Contributing & Citation

We warmly welcome falsifications, counterexamples, new architecture audits, and targeted P1–P5 prototypes. Please read [`CONTRIBUTING.md`](CONTRIBUTING.md) before opening a PR or Issue.

Licensed under **MIT** (code) and **CC-BY-4.0** (reports, figures & curated metadata). Click **"Cite this repository"** in the GitHub sidebar or see [`CITATION.cff`](CITATION.cff).
