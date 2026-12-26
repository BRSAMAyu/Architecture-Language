# 08 — Independent Out-of-Sample Validation Report (Cycle 1, v0.1)

*All metrics computed strictly out-of-sample with grouped splits (zero random row splits). Reference curves, scalers, imputers, and 90% conformal residual bands are fitted strictly inside each training fold. Model names, authors, organizations, years, and target values are forbidden from feature matrices.*

## 1. Main OOD Results — Unanchored Task-Blind Panel (`Ridge_Mechanistic`, `ood_validation_metrics.csv`)

| Validation Suite | Target | L0 MdAPE | L4 MdAPE | L4 P90 | L4 ≤1% | L4 ≤10% | L4 $R^2_{\log}$ | Best Model @ L4 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Titans LOFO** (`n=39`) | `raw_err` | 1.68% | **1.61%** | 4.31% | **33.3%** | **100.0%** | **0.627** | Ridge (`1.6%`) |
| **NB201 LOFO** (`n=8,000`) | `raw_err` | 9.52% | **8.25%** | 21.22% | 6.6% | 57.9% | **0.653** | Poly2 (`6.2%`) |
| **timm LOFO** (`n=1,266`) | `raw_err` | 10.52% | **9.06%** | 23.41% | 6.2% | 54.7% | 0.313 | OLS (`7.4%`) |
| **NDS LOFO** (`n=8,000`) | `raw_err` | 13.01% | 15.01% | 45.29% | 3.4% | 35.3% | -0.011 | HGB (`10.2%`) |
| **OpenCLIP LOFO** (`n=1,216`) | `raw_err` | 58.40% | 36.12% | 190.24% | 2.1% | 16.1% | -0.007 | Ridge/OLS (`36.1%`) |
| **GraphGym LODO** (`n=7,828`) | `raw_err` | 44.65% | 38.92% | 164.61% | 1.2% | 12.6% | 0.285 | HGB (`32.1%`) |
| **Unified LOFO** (`n=25,522`) | `raw_err` | 60.82% | **40.68%** | 191.21% | 1.2% | 12.0% | -0.029 | HGB (`30.0%`) |
| **LCDB LODO** (`n=10,000`) | `raw_err` | 51.10% | **42.47%** | 197.86% | 1.0% | 11.1% | 0.279 | HGB (`36.4%`) |
| **LCDB LOFO** (`n=10,000`) | `raw_err` | 56.85% | 44.35% | 183.20% | 1.0% | 10.1% | 0.245 | HGB (`28.1%`) |
| **NB201 LODO** (`n=12,000`) | `raw_err` | 270.84% | 57.68% | 92.74% | 0.0% | 1.2% | -2.790 | Ridge/OLS (`57.7%`) |
| **Unified LOPO** (`n=25,522`) | `raw_err` | 81.33% | 72.11% | 153.32% | 0.8% | 7.2% | -1.622 | Poly2 (`69.0%`) |
| **FT-Trans LODO** (`n=85`) | `raw_err` | 55.43% | 88.90% | 1231.52% | 0.0% | 0.0% | -2.704 | HGB (`79.4%`) |
| **Unified LOMO** (`n=25,522`) | `raw_err` | 93.30% | 99.52% | 2869.48% | 0.1% | 0.9% | -5.413 | Poly2 (`79.7%`) |
| **timm LOFO** (`n=1,266`) | `meff` | 64.95% | 60.36% | 215.32% | 0.9% | 7.2% | -0.272 | — |
| **NDS LOFO** (`n=8,000`) | `meff` | 80.50% | 86.59% | 2028.82% | 0.3% | 3.6% | -0.287 | — |
| **LCDB LOFO** (`n=10,000`) | `msample` | 98.75% | 99.97% | 10098.35% | 0.3% | 2.5% | -0.014 | — |
| **Unified LOMO** (`n=25,522`) | `fano_eff` | 86.79% | 96.21% | 1922.79% | 0.4% | 5.2% | -1.725 | — |
| **NB201 LODO** (`n=12,000`) | `meff` | 99.92% | 132.66% | 3.77M% | 0.1% | 0.7% | -0.350 | — |
| **Unified LOMO** (`n=25,522`) | `meff` | 100.00% | 100.00% | 100.00% | 0.0% | 1.1% | -22.207 | — |

## 2. Temporal & Cross-Paradigm Extrapolation (`Ridge_Mechanistic`)

| Split | L0 MdAPE | L4 MdAPE | L4 P90 | L4 ≤1% | L4 $R^2_{\log}$ |
|---|---:|---:|---:|---:|---:|
| Pre-2017 → Post-2017 | 88.82% | 93.45% | 99.30% | 0.5% | -8.819 |
| Pre-2021 → Post-2021 | 485.22% | 90.85% | 194.97% | 0.7% | -9.552 |
| Classical ML → Deep Learning | 85.60% | 92.88% | 99.63% | 0.9% | -9.617 |
| Deep Learning → Classical ML | 99.06% | 471.50% | 3203.63% | 0.2% | -3.072 |

**Critical negative finding**: Linear/Ridge models trained exclusively on classical ML or pre-2017/pre-2021 architectures fail severely to extrapolate to unseen paradigms or modalities (`R²_log < -1`). This confirms genuine structural regime shifts rather than a single global linear trend.

## 3. Single-Baseline Reference-Anchored OOD Results (`anchored_ood_metrics.csv`)

Anchoring each task $\mathcal{T}$ solely to ONE canonical baseline architecture $A_{\text{ref}}(\mathcal{T})$ (never seeing target $A$'s outcome) dramatically reduces cross-task error:

| Anchored Suite | Target | Best Level (Ridge) | MdAPE | P90 | ≤1% | ≤5% | ≤10% | $R^2_{\log}$ |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **Titans LOFO vs Transformer++** (`n=36`) | `rel_err` | **L4** | **1.24%** | **3.69%** | **47.2%** | **100.0%** | **100.0%** | **0.506** |
| **Titans PPL LOFO vs Transformer++** (`n=72`) | `rel_loss` | **L0** | **1.63%** | **4.71%** | **27.8%** | **91.7%** | **100.0%** | **0.558** |
| **FT-Trans LODO vs MLP** (`n=85`) | `rel_err` | **L0** | **5.00%** | 19.48% | **22.4%** | 49.4% | **76.5%** | -0.040 |
| **LCDB LODO vs Linear** (`n=19,997`) | `rel_err` | **L0** | **20.32%** | 71.82% | 2.9% | 14.1% | 27.9% | 0.091 |
| **NB201 NonDeg LODO** (`n=41,148`) | `rel_err` | **L3** | **21.36%** | 89.92% | 3.1% | 14.3% | 27.5% | — |
| **NB201 LODO** (`n=44,425`) | `rel_err` | **L3** | **22.45%** | 89.95% | 2.8% | 13.7% | 26.5% | — |
| **OpenCLIP LOFO vs ViT-B** (`n=455`) | `rel_err` | **L0** | **24.50%** | 44.35% | 1.8% | 8.4% | 17.8% | -0.383 |
| **GraphGym LODO** (`n=7,824`) | `rel_err` | **L0** | **36.12%** | 168.31% | 0.9% | 5.2% | 11.5% | -0.008 |

*(Note: L4 task-constant features over-extrapolated on NB201's 3-dataset anchored LODO where only 2 training datasets exist, pushing MdAPE from 22.5% to 64.4% — confirming that L4 requires many diverse training tasks.)*

## 4. Quantitative Error Budget & Gap to 1% Goal E

| Regime | Goal E Target | Measured Noise Floor | Observed OOD MdAPE | Gap to 1% | Dominant Bottleneck |
|---|---:|---:|---:|---:|---|
| Controlled Sequence (Titans anchored `rel_err`) | 1.0% | ~0.02%–0.9% (OLMo loss/M_eff) | **1.24%** | **+0.24 pp** | Small sample (`n=36`), missing exact attention/SSM FLOPs |
| Controlled Vision LOFO (`NB201 Poly2`) | 1.0% | ~5.8% iso-PF topology CV | **6.2%** | +5.2 pp | Cell-topology interaction nonlinearities |
| Macro Vision LOFO (`timm OLS`) | 1.0% | ~2.6% NDS rerun CV | **7.4%** | +6.4 pp | Unobserved pretraining data & recipe differences |
| Controlled Tabular LODO (`FT-Trans anchored`) | 1.0% | — | **5.00%** | +4.0 pp | Missing exact FLOPs & feature-interaction alignment |
| Classical Tabular LODO (`LCDB anchored`) | 1.0% | **10.55%** fold CV (`100.5%` $M_{\text{sample}}$) | **20.32%** | +19.3 pp | Subsampling fold variance + unobserved dataset signal-to-noise |
| Unanchored Cross-Modality (`Unified LOMO`) | 1.0% | **10.8%–55.7%** FLOP conv + task floors | **79.7%–99.5%** | +79–99 pp | Unidentifiable task Bayes floor $\epsilon_0(\mathcal{T})$ |

See [fig03_level0_to_level4_ood_error_ladder.png](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/figures/fig03_level0_to_level4_ood_error_ladder.png) and [fig05_error_budget_and_counterexamples.png](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/figures/fig05_error_budget_and_counterexamples.png).
