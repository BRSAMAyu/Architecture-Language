<div align="center">

# how-architectures-scale

### **What Actually Makes Intelligence Scale? — 76 Years of ML (1950–2026) Under One Controlled Lens**

**[English](README.md) · [简体中文](README_ZH.md) · [🔎 Live Model Explorer](https://brsamayu.github.io/how-architectures-scale/) · [📂 CSV Catalogs](docs/catalog/)**

[![License: MIT / CC-BY-4.0](https://img.shields.io/badge/License-MIT%20%2F%20CC--BY--4.0-0f766e.svg)](LICENSE)
[![Unit Tests: 40/40 Passing](https://img.shields.io/badge/Tests-40%2F40%20Passing-16a34a.svg)](CONTRIBUTING.md)
[![3-Agent Audit](https://img.shields.io/badge/Adversarial%20Audit-Antigravity%20%C3%97%20Codex%20%C3%97%20GPT-2563eb.svg)](#-three-independent-research-tracks-one-shared-truth)
[![Data Scale](https://img.shields.io/badge/Scale-72K%20Obs%20%C2%B7%201%2C070%2B%20GPU%20Runs%20%C2%B7%205.08M%20NB101-7c3aed.svg)](DATA_ATTRIBUTION.md)
[![Interactive Explorer](https://img.shields.io/badge/Explorer-GitHub%20Pages%20Live-0ea5e9.svg)](https://brsamayu.github.io/how-architectures-scale/)

*You can understand the entire project — every myth broken, every first-principles law, and the Post-Transformer blueprint — **just by reading this page**.*

</div>

---

> ### **The Core Thesis**
>
> **Seventy-six years of AI progress is not a mystery sequence of clever operators.**  
> It is the progressive **decoupling of previously bound computational degrees of freedom** — learning to **keep meaningful distinctions accessible before irreversible merging**, **maximize shared updates across experiences that follow the same rule**, **split parameters only where reproducible gradient conflict persists**, and **keep per-decision access cost growing slower than total stored capacity**.

This open repository unites **three independent research tracks** (**Antigravity**, **Codex**, and **GPT**) that audited, falsified, and cross-checked each other across **72,016 aligned historical observations (1950–2026)**, **1,070+ controlled dual-RTX-4090 GPU trajectories (Waves 1–6)**, **1,352 CPU mechanism/universality fits**, **5.08M NAS-Bench-101 records**, **86 zero-lookup PyTorch graph topologies**, and **31 dissected 2017–2026 frontier mechanisms**.

---

## 🔎 Search Any Architecture Instantly (Zero Setup)

Want to look up **`GDN-MoE-Hybrid`**, **`ResNet`**, **`Mamba-2`**, **`RWKV-7`**, or compare 3 models side-by-side without downloading or configuring a database?

- **🌐 Online Interactive Model Explorer (GitHub Pages)**: **[brsamayu.github.io/how-architectures-scale](https://brsamayu.github.io/how-architectures-scale/)** — Bilingual (EN / 中文) instant search, sortable tables, click-to-inspect structural signatures & blind spots, 3-model comparator, and visual data-audit pipeline.
- **📄 Natively Searchable CSV Catalogs on GitHub**: [`controlled_4090_benchmarks.csv`](docs/catalog/controlled_4090_benchmarks.csv) · [`arch_families_1950_2026.csv`](docs/catalog/arch_families_1950_2026.csv) · [`frontier_mechanisms_2017_2026.csv`](docs/catalog/frontier_mechanisms_2017_2026.csv)
- **💻 Zero-Dependency Local CLI**:
  ```bash
  python3 tools/query_arch.py "GDN-MoE"
  python3 tools/query_arch.py --compare "GDN-MoE-Hybrid" "Modern-MoE" "GDN-SD"
  ```

---

## 1. Visual Story: Understanding 76 Years of AI in 4 Diagrams

> *Every diagram below is directly visible (no clicking required). Read the four panels top-to-bottom for the complete mental model.*

### Diagram 1 — The Big Picture: 76 Years of Decoupling Rigid Constraints
<p align="center"><img src="docs/assets/insight_01_76yr_decoupling_map.png" width="100%" alt="76 Years of AI Progress: Decoupling Rigid Constraints" /></p>

Instead of memorizing dozens of model names (CNN, RNN, Transformer, Mamba, MoE), track **which rigid coupling each era released**: Era 1 automated weights from data; Era 2 shared rules across space/time (fast learning, but compressed *before* the query arrived); Era 3 (Transformer) deferred compression into a queryable KV buffer — leaving **6 rigid bindings behind**; Era 4 (2024–2026) is systematically unbinding all six.

---

### Diagram 2 — 6 Popular Architecture Myths, Tested & Broken
<p align="center"><img src="docs/assets/insight_02_six_myths_vs_reality.png" width="100%" alt="6 Popular Architecture Myths Tested and Broken" /></p>

Before designing a new model, eliminate the six intuitions that controlled evidence directly falsifies:

| Myth | Reality (Exact Evidence) | Source |
|---|---|---|
| **1. One universal winner & 1% task-blind law** | Every frontier model hits `0.73–1.00` worst-axis regret across our 7-axis matrix. `GDN-MoE-Hybrid` & `Modern-TF` fail distant 3-way parity (`S_hier_d3`: `0/4` CF sensitivity), while `MLP / Mixer / ConvNeXt` nail the `5%` Bayes floor; on permuted vision (`VP`), `6 MLP` beats every modern Transformer/Hybrid/ResNet. Cost inversion turns `1.35%` loss error into **`34%–43%`** FLOP error. | [Report 16](Antigravity-Research/reports/16-cycle6-wave6-empirical-synthesis-and-codex-reconciliation-zh.md) · [`Scaling-Mechanisms`](Scaling-Mechanisms/README.md) |
| **2. Transformer won purely by steeper slope** | On C4 (`10^16 → 8×10^16 F`), **`80.5%`** of Transformer's log-FLOP edge exists at the start of the window; holding the start gap fixed reproduces **`79.3%`** (`63.9%` alt FLOPs) of the local `β` gap. In **`18 / 32`** matched TTT points, the faster model has *higher* iso-scale loss yet *lower* target-matched FLOPs! | [`GPT Review`](External-Reviews/GPT-Scaling-Review/SYNTHESIS_REPORT_ZH.md) · [`Scaling-Mechanisms`](Scaling-Mechanisms/README.md) |
| **3. More paths = better efficiency** | Across **`11,901` matched NAS-Bench-101 groups (`44,676` nets)** controlling params, FLOPs, ops, width, degree & depth, more input-to-output paths cause **`+1.35 to +7.37 pp` higher error** (`94.5%` direction across `201` skeleton classes). | [`跨来源标定.md`](Neural-Efficiency/跨来源标定.md) |
| **4. Sparse MoE is a free capacity lunch** | Under `8×` repetition (`lr=1e-3`, exact FLOP match), **MoE pays `+47%–49%` higher repetition tax** than identical dense backbones (`Modern-MoE +0.0252 vs +0.0171`; `GDN-MoE +0.0300 vs +0.0202`). On `4/4` vision `GDN-Hybrid` pairs, sparse wins at half-budget yet **loses at endpoint (`-0.2342 bit`)** despite balanced routing (`6.89–7.69 / 8` experts)! | [`wave_matches.csv`](Scaling-Mechanisms/results/wave_matches.csv) · [`fig23`](Antigravity-Research/figures/fig23_multi_epoch_repetition_tax_1x_2x_8x.png) |
| **5. Init is just engineering tuning** | Expressive ≠ reachable. Fast-decay `Mamba-2 / GDN / SSM-Attn` are trapped at `ret125 = 0.000 → 0.000` in **`0 / 48` runs**. Changing *only* init (`48 GDN-SD`) cracks `bij16` **and** auto-learns to forget on `W512` (`β: 0.50 → 0.85`). Augmentation alone widens ResNet's edge `1.245× → 2.324×`. | [`Report14独立复核.md`](Neural-Efficiency/Report14独立复核.md) · [`fig24`](Antigravity-Research/figures/fig24_asymmetric_memory_saddle_and_spectral_dynamics.png) |
| **6. Winning tweaks stack additively** | `RoPE (-0.0809)` + `SwiGLU (-0.0703)` yield `-0.1267` (sub-additive overlap `+0.0245 bit`; old synergy claim **retracted**). Under two-axis scaling `γ = ab/(a+b)`, boosting one axis `+35%` raises the overall exponent by only **`~4%`**. | [`DATA-CORRECTIONS.md`](Antigravity-Research/collaboration/DATA-CORRECTIONS.md) · [`Scaling-Mechanisms`](Scaling-Mechanisms/README.md) |

---

### Diagram 3 — The Five First-Principles Laws (Read × Write × Scale)
<p align="center"><img src="docs/assets/insight_03_read_write_first_principles.png" width="100%" alt="First Principles of Scaling: Read x Write x Access Cost" /></p>

All three independent tracks converge on **five compact physical laws**:

1. **Information Accessibility & Merge-Timing Law** — Whatever distinction is lost inside bottleneck `Z` before query `Q` arrives can never be recovered by downstream depth or compute. *Sharper memory enables simpler, more general rules.*

```math
L - H(Y \mid X, Q) = I(Y; X \mid Z, Q) + \mathbb{E}\,D_{\mathrm{KL}}\!\left(p(Y \mid Z, Q) \,\|\, q(Y \mid Z, Q)\right)
```

2. **Two-Timescale Decoupling & Mesa-Optimization Law** — Keep slow factual knowledge in low-access-exponent sparse stores (MoE / Memory Layers / N-gram tables). Treat fast context state as online optimization with **selective erasure**, which beats additive decay (`GDN-SD` shows `1,499×` stronger key-coupling than `Mamba-2-SD` and half the `8×` repetition tax):

```math
S_t = \alpha_t S_{t-1}\left(I - \beta_t k_t k_t^\top\right) + \beta_t v_t k_t^\top
```

3. **Selective Sharing & Reproducible Gradient-Conflict Law** — Load balance ≠ learning compatibility! Maximize parameter sharing where updates align, and split degrees of freedom (`W ± D`, initialized `D = 0`) **only** where *cross-batch independent* gradients show reproducible conflict:

```math
S = w_1 w_2 \left(\hat g_1^U - \hat g_2^U\right)^\top P \left(\hat g_1^V - \hat g_2^V\right)
```

4. **Reachability Saddle & Manifold Stability Law** — Initialization and spectral conservation are first-class architectural variables. Fast-decay init traps recurrences (`0/48` escapes), whereas healthy training drives weight spectra toward the heavy-tail optimum (`α ≈ 2.0`) and keeps multi-stream mixing norm-bounded (`ρ ≤ 1`).

5. **Two-Axis Bottleneck & Cost-Bill Law** — A mechanism improves long-horizon scaling only if it lowers access exponent `p` **without** letting routing error decay too slowly (`r > p` required in the Zipf model), and its overhead ratio `h₁/h₀` does not eat away its learning gain `Q`:

```math
\gamma = \frac{ab}{a+b}, \qquad \gamma_\infty = \frac{s - 1}{s + p}, \qquad G = P \times Q, \qquad \kappa' = \kappa - \frac{\ln(h_1 / h_0)}{\ln(C_1 / C_0)}
```

---

### Diagram 4 — Beyond Transformer: Unified Post-Transformer Blueprint
<p align="center"><img src="docs/assets/insight_04_nextgen_architecture_blueprint.png" width="100%" alt="Next-Gen Post-Transformer Unified Blueprint" /></p>

### The 5-Question Pre-Training Checklist (Before Writing a Single Training Loop)
1. **Merge Timing**: Does the model irreversibly mix distinctions before the query arrives?
2. **Read/Write Split**: Do new params raise active matrix FLOPs, or only low-exponent slow memory? Does fast state support selective erasure?
3. **Gradient Coherence**: Are routed/split samples in *reproducible gradient conflict* — or merely load-balanced?
4. **Reachability**: At `step 0`, is the long-range Jacobian reachable (no fast-decay saddle) and spectral norm bounded?
5. **Scaling Bill**: Does the gain compound with scale/context, or does an uncounted overhead `h₁/h₀` eat it alive?

---

## 2. Core Empirical Evidence (All Key Plots Visible)

<table>
  <tr>
    <td width="50%">
      <img src="Antigravity-Research/figures/fig09_v4_split_axis_1950_2026_evolution.png" alt="1950-2026 Intelligence per Compute Evolution" />
      <p align="center"><sub><b>Fig 09 (v4)</b> — 1950–2026 aligned training-compute efficiency (split axis: classical era → Transformer &amp; frontier acceleration).</sub></p>
    </td>
    <td width="50%">
      <img src="Antigravity-Research/figures/fig21_7axis_input_agnostic_universality_heatmap.png" alt="7-Axis Universality Matrix" />
      <p align="center"><sub><b>Fig 21</b> — Wave 6 7-axis normalized regret matrix, <code>V → VP</code> spatial drop &amp; <code>S_hier_d3</code> 3-way parity sensitivity (<code>15/56</code>).</sub></p>
    </td>
  </tr>
  <tr>
    <td width="50%">
      <img src="Antigravity-Research/figures/fig22_frontier_chinchilla_5x_scale_and_w2048_hybrids.png" alt="W6B 5x Scaling and W2048" />
      <p align="center"><sub><b>Fig 22</b> — <code>W6B</code> 5× scaling (<code>2.00e15 F</code>): <code>52 GDN-MoE-Hybrid</code> leads non-LSTM models (<code>med 1.7092 / large 1.8110</code>); <code>48 GDN-SD (1.8130)</code> flips past <code>46 Modern-MoE (1.9702)</code>.</sub></p>
    </td>
    <td width="50%">
      <img src="Antigravity-Research/figures/fig23_multi_epoch_repetition_tax_1x_2x_8x.png" alt="W6C Multi-Epoch Repetition Tax" />
      <p align="center"><sub><b>Fig 23</b> — <code>W6C</code> repetition tax (<code>lr=1e-3</code> &amp; FLOPs matched): <code>2× ≈ 0</code>; <code>8×</code> reveals <code>MoE +47–49%</code> tax &amp; <code>Mamba-2 (+0.0333)</code> vs <code>GDN-SD (+0.0162)</code>.</sub></p>
    </td>
  </tr>
</table>

<details>
<summary><b>Click to expand additional technical plots (<code>fig24</code> Saddle &amp; Spectral Dynamics · <code>fig25</code> Hardened Law v2 · <code>fig13</code> 2017–2026 Frontier Zoom)</b></summary>

<p align="center">
  <img src="Antigravity-Research/figures/fig24_asymmetric_memory_saddle_and_spectral_dynamics.png" width="96%" alt="Memory-Gate Saddle and Spectral Convergence" /><br/>
  <sub><b>Fig 24</b> — Fast-decay absorbing saddle (<code>0/48</code> escapes), spectral exponent convergence (<code>α → 2.0</code>) vs SSM norm blow-up (<code>3.5–5.1×</code>), and live probe sign flip (<code>V ρ=+0.71*</code> vs <code>VP ρ=-0.49*</code>).</sub>
</p>
<p align="center">
  <img src="Antigravity-Research/figures/fig25_zero_lookup_law_v2_hardened_and_codex_reconciliation.png" width="96%" alt="Hardened Zero-Lookup Law v2" /><br/>
  <sub><b>Fig 25</b> — Hardened zero-lookup Law v2 (86 topologies, <code>rename_diff = 0.0</code>, <code>log(y)</code>, <code>clip_z = 3.0</code>) across fine vs merged <code>Broad_Transformer</code> LOFO &amp; <code>C(2.20 bit)</code> <code>1.414×</code> label floor.</sub>
</p>
<p align="center">
  <img src="Antigravity-Research/figures/fig13_2017_2026_transformer_to_frontier_zoom.png" width="96%" alt="2017-2026 Transformer to Frontier Zoom" /><br/>
  <sub><b>Fig 13</b> — High-resolution zoom of post-2017 architecture progress (29 verbatim PDF-verified papers, 372/372 exact checks).</sub>
</p>

</details>

---

## 3. Three Independent Research Tracks, One Shared Truth

| Track | Primary Focus & Unique Assets | Key Audit Catches & Public Self-Corrections |
|---|---|---|
| **Antigravity** (`Antigravity-Research/`) | `72,016`-row 1950–2026 corpus, `1,070+` dual-4090 GPU runs (Waves 1–6), `104` CUDA counterfactuals, `86` zero-lookup PyTorch graph topologies, `A-FSLM` blueprint | Retracted `W2B/W3A/W4A` (`0/248` `BoV*` shortcut), `eva/eval` regex leak (`ρ: 0.709 → 0.118`), `RoPE+SwiGLU` synergy (`+0.0245` overlap), and `v1` linear extrapolation (`LSTM -2.9604`) |
| **Codex** (`Neural-Efficiency/`, `Scaling-Mechanisms/`, `Unified-Study/`, `Design-Evidence/`) | `NAS-Bench-101` (`423,624` archs / `5.08M` records), `26,802` controlled trainings, `E22/E27` interventions, `76` scaling comparisons, solvable Zipf theorem | Caught Primary Wave 1 WAL omission (`B2-VP-09-3911`), `W3C tiny-16/29` `d_state=32` drift (`-6.17%`), `4.78%` survivorship (`17/23`), `1.414×` `C(2.20)` label floor, & Wave 6 vision MoE reversal |
| **GPT** (`External-Reviews/GPT-Scaling-Review/`) | Independent audit of commit `435d1fe` (`276` files, `34` SQLite shards), C4 start-gap counterfactual, equal-target `κ`, FineWeb equal-loss fingerprints, `W ± D` growth | Proved `79.3%` (`63.9%`) of C4 local `β` gap stems from start advantage; found `Untied-Grow` cross-corpus rank stability (`ρ = 0.960`, `192/264`, same-corpus caveat noted) |

---

## 4. 5-Minute Role-Based Reading Map & Repository Structure

| Who You Are | Start Here |
|---|---|
| **Advisor / PI / Lab Member** | [Report 17 — Post-Transformer Blueprint](Antigravity-Research/reports/17-post-transformer-first-principles-and-nextgen-architecture-blueprint-zh.md) · [`Scaling-Mechanisms`](Scaling-Mechanisms/README.md) · [`GPT Review`](External-Reviews/GPT-Scaling-Review/SYNTHESIS_REPORT_ZH.md) |
| **Architecture Designer** | [Live Explorer](https://brsamayu.github.io/how-architectures-scale/) · [Report 16 — Wave 6 Synthesis](Antigravity-Research/reports/16-cycle6-wave6-empirical-synthesis-and-codex-reconciliation-zh.md) · [Open Problems P1–P5](CONTRIBUTING.md#c-tackle-one-of-our-open-high-leverage-research-problems-p1p5) |
| **Empirical / Scaling Researcher** | [`Report14独立复核.md`](Neural-Efficiency/Report14独立复核.md) · [`跨来源标定.md`](Neural-Efficiency/跨来源标定.md) · [`CROSS-VALIDATION.md`](Antigravity-Research/collaboration/CROSS-VALIDATION.md) · [`DATA-CORRECTIONS.md`](Antigravity-Research/collaboration/DATA-CORRECTIONS.md) |
| **Contributor** | [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`DATA_ATTRIBUTION.md`](DATA_ATTRIBUTION.md) · [Counterexample Issue](.github/ISSUE_TEMPLATE/falsification-counterexample.md) |

```text
how-architectures-scale/
├── docs/                       # GitHub Pages Interactive Explorer (index.html), 4 infographics, explorer_data.json & CSV catalogs
├── tools/                      # query_arch.py CLI, build_explorer_data.py, generate_readme_insight_figures.py
├── Antigravity-Research/       # Reports 01–17, fig01–fig25, zero-lookup graph v2, Wave 1–6 SQLite/curves/probes
├── Shared-Data/                # Normalized cross-paradigm Parquet tables (~26 MB), schemas & SHA-256 manifest
├── Scaling-Mechanisms/         # Codex: 76 scaling comparisons, Zipf theorem, Wave 6 MoE reversal & read/write theory
├── Neural-Efficiency/          # Codex: Report 14 audit, NAS-Bench-101 (423K archs), E22/E27 interventions
├── Unified-Study/ · Design-Evidence/ · Empirical-Atlas/ · Structure-Test/ · Transfer-Scale/ · Training-History/ · Server-8h/ · ATG-v02-review/
├── External-Reviews/           # GPT independent audit package (analyse.py, check.py, 24 CSVs & bilingual report)
├── 单位训练算力智能度量规范-v0.1.{md,html} · 架构元语-v0.2-交互与合并.md · 神经网络架构元语规范-v0.1.md
│                               # (Early v0.1/v0.2 spec drafts — preserved at root so Codex Server-8h links stay valid)
└── README.md · README_ZH.md · CONTRIBUTING.md · DATA_ATTRIBUTION.md · CITATION.cff · LICENSE
```

---

## 5. Quick Reproduction

```bash
git clone https://github.com/BRSAMAyu/how-architectures-scale.git
cd how-architectures-scale
python3 -m pip install numpy scipy pandas pyarrow torch matplotlib scikit-learn

# 1. Instant offline model query / comparison (zero extra deps)
python3 tools/query_arch.py "GDN-MoE"
python3 tools/query_arch.py --compare "GDN-MoE-Hybrid" "Modern-MoE" "GDN-SD"

# 2. Run all 40 Antigravity unit tests (incl. Cycle 1/2 SHA-256 freezes & zero-lookup graph v2)
cd Antigravity-Research && python3 -m unittest \
  calculator/test_calculator.py calculator/test_calculator_v1.py \
  scripts/test_arch_features.py scripts/test_cycle3_alignment.py \
  scripts/test_v02_database_and_graph.py scripts/test_graph_primitives_v2.py \
  experiments/server_8h_v02/test_server_8h_v02.py

# 3. Run GPT independent sensitivity checks (no GPU required)
cd ../External-Reviews/GPT-Scaling-Review && python3 check.py
```

---

## ⚠️ Honest Limitations (Read Before Citing!)

1. **Goal E (`≤ 1%` compute-multiplier prediction) is NOT achieved.** Hardened zero-lookup Law v2 (`86` topologies, `log(y)`, `clip_z = 3.0`) yields **`5.23%`** fine-family / **`8.28%`** merged-`Broad_Transformer` loss error on `C5+W6 W512 1.98e14 F (n=21/27)`, while linear cost `C(2.20 bit)` remains **`34.26%–36.34%`** (`0.0%` within `1%`, `1.414×` checkpoint spacing floor).
2. **Scale boundary**: Dual-4090 Wave 1–6 runs are **1M–15M parameter byte-level mechanistic benchmarks**. They reliably expose saddles, merge timing, inductive reversals, and repetition-tax signs — not 100B-scale absolute scores.
3. **Excluded bulk artifacts**: Raw weights, per-sample dumps, and third-party paper PDFs (~`33.4 GiB`) are excluded via `.gitignore`; see [`DATA_ATTRIBUTION.md`](DATA_ATTRIBUTION.md).

---

## 🤝 Contributing & Citation

We welcome falsifications, counterexamples, new architecture audits, and **P1–P5** prototypes — see [`CONTRIBUTING.md`](CONTRIBUTING.md).  
Dual-licensed under **MIT** (code) and **CC-BY-4.0** (reports, figures & curated metadata). Cite via **"Cite this repository"** or [`CITATION.cff`](CITATION.cff).
