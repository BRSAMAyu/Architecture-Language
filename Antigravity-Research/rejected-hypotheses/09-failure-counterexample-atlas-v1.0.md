# 09 — Failure, Rejected Hypotheses & Counterexample Atlas (v1.0, Cycle 2)

*Supersedes [09-failure-counterexample-atlas.md](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/rejected-hypotheses/09-failure-counterexample-atlas.md) (Cycle 1 v0.1 remains untouched and SHA-256 frozen in `results/cycle1_independent_freeze.json`).*

This atlas preserves every falsified hypothesis, sign reversal, blind-test miss, extreme outlier, and confounding failure discovered across Cycles 1 and 2.

## 1. Falsified & Rejected Hypotheses Summary

| ID / Hypothesis | Verdict | Decisive Evidence |
|---|---|---|
| **H1: Universal task-blind 1% compute-multiplier law** | **FALSIFIED** | Unanchored `Unified LOMO` v0.1 = `99.52%` MdAPE; even Anchored `V1_Unified_Anchored_LOMO` = `26.50%` ($R^2_{\log} = -0.328$). Independently corroborated by Codex MAD Text vs DNA LP lower bound (`47.35%`). |
| **Linear monotonic residual depth law** | **FALSIFIED → REPLACED BY EBW** | Shallow NB201 `r(r_res, log_err) = +0.469` opposes deep plain-network collapse; replaced by inverted-U $\text{EBW}$ Law confirmed causally in MPS E1. |
| **Monotonic universal advantage of content-adaptive routing (`κ_adapt`)** | **FALSIFIED (regime-bounded)** | `SeqMoE_v2` matched large-budget LM shows `r = -0.654` (adaptive wins), but MPS E2 short-budget lab shows **`r = +0.926` (static local TCN wins!)**. |
| **28 pruned raw representation variables** | **PRUNED** | Exact collinearity (up to `r = 1.000`), era sign flips, or negative ΔMdAPE in Cycle 1 LOFO ablation (`results/variable_audit.csv`). |

## 2. Five Major Cycle 2 Counterexamples & Blind-Test Failures

### C1 — MPS E2 Short-Budget Inductive-Bias Reversal (Causal Lab)
- **Source**: `experiments/mps_isoflop_lab.py` → `results/mps_isoflop_results.json` (`2.19–2.21e11` FLOPs, 3 seeds each, seed CV `0.14%–0.70%`).
- **Observed ranking** (exact iso-FLOP synthetic sequence task, lower CE is better):
  - `Static_TCN` (`κ = 0.00`): **`3.4852`** (empirical $M_{\text{eff}} = \mathbf{2.22\times}$)
  - `Static_RetNet` (`κ = 0.35`): `3.5647` ($1.48\times$)
  - `Gated_LinAttn` (`κ = 0.82`): `3.5771` ($1.37\times$)
  - `Gated_GRU` (`κ = 0.65`): `3.5881` ($1.30\times$)
  - `Transformer` (`κ = 0.95`): `3.6119` ($1.16\times$)
  - `Hybrid_ConvAttn` (`κ = 0.88`): `3.6147` ($1.14\times$)
- **Correlation**: `r(κ_adapt, CE) = +0.926` — **exact opposite sign** to `SeqMoE_v2` (`r = -0.654`)!
- **Why it breaks Theory v1.0**: Theory v1.0 assigns a fixed negative weight `w_2 = -0.1134` to `Δκ_adapt`. Under scarce compute budgets on locally structured sequences, fixed local priors learn faster than flexible pairwise routing.

### C2 — `Firefly` Spiking SSM (`2612.36394`) — Blind-Test Miss Outside PI90
- **Source**: `experiments/blind_holdout/blind_test_scored.json` (PTB error rate, p.6 Table).
- **Prediction**: `1.0351` (`PI90 = [0.9608, 1.1151]`, `TARGET_WORSE_THAN_REF`, `IN_DOMAIN`, Mahalanobis `0.67`).
- **Actual**: **`0.7083`** (**`46.14%` APE**, **outside PI90**, direction wrong!).
- **Diagnosis**: Calculator v1.0's $\Delta\Phi$ vector treats a multiplier-free spiking SSM like a slightly lower-`κ_adapt` (`0.45` vs `0.70`) continuous SSM at `0.5×` FLOPs. It cannot represent **binary/spike arithmetic, temporal membrane integration dynamics, or surrogate-gradient regularization** (nor unobserved PTB baseline tuning/regularization gaps). **Action**: Flag spiking/binary/neuromorphic operators as mandatory **ABSTAIN**.

### C3 — `Mamba-oil` (`2612.41051`) — Blind-Test OOD Miss (Correctly Flagged!)
- **Source**: `experiments/blind_holdout/blind_test_scored.json` (M4D `1 - mIoU`, p.12 Table 3).
- **Prediction**: `1.1200` (`PI90 = [0.7812, 1.6058]`, `TARGET_WORSE_THAN_REF`, **`OUT_OF_DOMAIN_HIGH_RISK`**, Mahalanobis **`9.14` > p95 `3.42`**).
- **Actual**: **`0.7848`** (**`42.72%` APE**, inside wide PI90, direction wrong!).
- **Diagnosis**: Positive validation of the applicability-domain detector — `Δln γ_mem = +2.99` and `Δκ_adapt = +0.75` pushed Mahalanobis distance far past `p99 = 4.15`. Scientific lesson: when adding prototype attention + ConvSSM + domain-specific oil-spill priors over a pure CNN U-Net, cross-family Vision head weights (trained largely on natural-image ViT/CNN ratios) mis-predict the sign of gain.

### C4 — `Basil 1B` vs `SDAR-1.7B` (`2612.37545`) — Confounded Synthetic-Data / Looping Comparison
- **Source**: `experiments/blind_holdout/blind_test_scored.json` (p.19 Table 13, 4-task reasoning mean err: GSM8K, MATH500, MBPP, HumanEval).
- **Locked pre-results inputs**: `Basil 1B` (`2e21` FLOPs, 89B tok, looped block-diffusion) vs `SDAR-1.7B` (`1e23` FLOPs — **`50×` more compute**, `-1.70` decades gap, risk warning emitted!).
- **Prediction**: `1.0609` (`PI90 = [0.9848, 1.1428]`, `TARGET_WORSE_THAN_REF`).
- **Actual**: **`0.9980`** (`6.30%` APE, inside PI90, direction wrong!).
- **Diagnosis**: Despite a **50× compute disadvantage**, Basil 1B virtually tied SDAR-1.7B on reasoning benchmarks. Why? **Severe unobserved confounders** invisible to $\Phi(A)$: looped parameter-tied depth reuse, curated synthetic reasoning data, and post-training/RL recipe differences. Even a `6.30%` error-ratio score masks a **massive `~50×` empirical $M_{\text{eff}}$ discrepancy**!

### C5 — `V1_NDS_LOFO` P90 Tail Explosion (`1,142.6%`)
- **Source**: `results/theory_v1_ood_metrics.json` (`V1_NDS_LOFO`, `n = 6,000`, 8 family groups).
- **Observed**: `FiveTerm_EBW_Law` achieves a respectable **median** `12.86%` MdAPE, yet explodes in the tail: **`P90 = 1,142.6%`**, **`P95 = 1,685.4%`**, **`Max = 2,554.7%`**, **`R²_log = -8.761`** (whereas `Diff_Ridge_6feat` stays bounded at `P90 = 28.85%`, `Max = 93.35%`, `R²_log = +0.069`).
- **Diagnosis**: Unbounded exponential extrapolation of the global `EBW` nonlinear parameter vector (`ebw_params = [0, -0.365, 0.085, 4.468]`) when an unseen NDS architecture family (`Vanilla`/`ResNeXt`/`NASNet`) exhibits an extreme aspect ratio $\alpha_{\text{aspect}}$ outside the calibration range. **Action for v1.1**: Clip/saturate $\Delta\ln\text{EBW}$ and quadratic aspect-ratio penalties during cross-family extrapolation, and mandate `OUT_OF_DOMAIN_HIGH_RISK` checks on individual term magnitudes (`|Δln EBW|`).

## 3. Cycle 1 Structural Tail Failures (Preserved from `results/counterexamples.csv`)
- **NB201 degenerate zero-op cells** (`1,524` rows, error ≥ 85%): disconnected DAGs predict `~3.87%` error under global curve models → `95.7%` APE (`nb201:cifar10:12426` etc.).
- **Pooled curve $M_{\text{eff}}$ inversion explosion**: `NB201_LODO_meff` (`19,383,767%` APE) and `NDS_LOFO_meff` (`626,929,763%` APE) caused by flat/unanchored pooled curve inversion; fixed conceptually by Reference-Anchored efficiency.
- **PlainCNN `timm` VGG vs modern ViT/ConvNeXt** (`timm_LOFO_raw` `76.6%–79.5%` APE on `vgg11–19`): missing residual/normalization credit-assignment stability in Cycle 1 linear baselines.
- **Classical tabular extreme low-error datasets** (`lcdb:1236` Perceptron `0.00236` vs pred `0.390`, `16,415%` APE): near-Bayes-zero linearly separable tasks destroy multiplicative relative-error metrics.
- **Cross-examination counterexamples (read-only from Codex)**: `MAD` Text vs DNA reversal (`47.35%` LP lower bound), `MetaFormer` Identity vs PoolFormer (`2.2–3.4 pp` gap with identical `S=0`), and `TTT` schedule change compressing multiplier from `4.25–6.66×` down to `1.18–1.25×`.
