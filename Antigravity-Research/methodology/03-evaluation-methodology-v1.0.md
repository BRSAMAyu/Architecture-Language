# 03 — Universal Evaluation Methodology (v1.0, Cycle 2)

*Supersedes [03-evaluation-methodology.md](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/methodology/03-evaluation-methodology.md) (Cycle 1 v0.1 remains untouched and SHA-256 frozen in `results/cycle1_independent_freeze.json`).*

## 1. Separated Efficiency Observables

We strictly distinguish the following quantities rather than collapsing them into a single leaderboard metric:

1. **Standard-protocol relative error ratio** $Q_{\text{rel}}(A, A_{\text{ref}} \mid \mathcal{T}, C) = Q(A, \mathcal{T}, C) / Q(A_{\text{ref}}, \mathcal{T}, C_{\text{ref}})$ — primary low-noise observable for cross-paper, cross-modality, and prospective blind scoring.
2. **Local iso-quality compute multiplier** $M_{\text{eff}}(A \to A_{\text{ref}} \mid \mathcal{T}) = \left(Q / Q_{\text{ref}}\right)^{1/\gamma}$ where $\gamma = \partial \ln Q / \partial \ln C$ is the local scaling slope on task $\mathcal{T}$.
3. **Sample efficiency ratio** $M_{\text{sample}}$ — measured separately when compute FLOPs are unrecorded (e.g., classical tabular learners in `LCDB 0.1.0`).
4. **Pareto frontier / HPO-budgeted efficiency** — separating hyperparameter search cost from single-run training FLOPs (`NDS lr-wd` sweep exhibits `118.90%` CV vs `2.56%` seed-rerun CV).
5. **Lifecycle efficiency** — separating pretraining FLOPs from inference/active FLOPs (`s_act`) and post-training recipes.

Hardware wall-clock time, GPU SKU, throughput, and dollar cost are **never** used as intelligence efficiency; they serve solely for FLOP accounting audit and confounder detection.

## 2. Theorem 1 — Reference-Anchored Bayes-Floor Cancellation

Model observed test error (or continuous NLL / excess risk) as:
$$\ln Q(A, \mathcal{T}, C) = \underbrace{\ln Q_0(\mathcal{T})}_{\text{Unobserved task Bayes floor}} + g_{\text{int}}(\Phi(A), C) + g_{\text{align}}(\Phi(A), \Psi(\mathcal{D}_{\mathcal{T}})) + \delta_{O,H,R}$$

Because $\ln Q_0(\mathcal{T})$ varies over 2+ orders of magnitude across unseen datasets and modalities, unanchored prediction of $\ln Q(A, \mathcal{T}, C)$ from $\Phi(A)$ alone is **statistically unidentifiable**. Anchoring to one canonical baseline $A_{\text{ref}}(\mathcal{T})$ evaluated under the same protocol algebraically cancels $\ln Q_0(\mathcal{T})$:
$$\ln \frac{Q(A, \mathcal{T}, C)}{Q(A_{\text{ref}}, \mathcal{T}, C_{\text{ref}})} = \Delta g_{\text{int}}(A, A_{\text{ref}}) + \Delta g_{\text{align}}(A, A_{\text{ref}} \mid \Psi(\mathcal{D}_{\mathcal{T}})) + \Delta \delta_{O,H,R}$$

This formulation guarantees the exact physical identity:
$$\widehat{Q}_{\text{rel}}(A, A) \equiv 1.000 \quad (\forall A)$$
and empirical invariance to arbitrary string labels (`label`, `model_name`, `author`, `venue`).

**Empirical payoff (Cycle 1 v0.1 → Cycle 2 v1.0, strict grouped OOD):**
- `Unified LOMO` (6 modalities): `99.52%` → **`26.50%`**
- `Unified LOPO` (12 papers): `72.11%` → **`24.73%`**
- `Unified LOFO` (41 families): `40.68%` → **`22.19%`**
- `NB201 LODO`: `57.68%` → **`9.40%`**
- `LCDB LODO`: `42.47%` → **`21.63%`**

## 3. Theorem 2 — Slope-Amplification Uncertainty Bound (1% Precision Threshold)

Propagating first-order uncertainty through $M_{\text{eff}} = (Q / Q_{\text{ref}})^{1/\gamma}$ yields:
$$\frac{\sigma(M_{\text{eff}})}{M_{\text{eff}}} \approx \sqrt{\left(\frac{\sigma(\ln Q)}{|\gamma|}\right)^2 + \left(\frac{\sigma(C)}{C}\right)^2}$$

**Necessary conditions for Goal E ($|\widehat{M}_{\text{eff}} - M_{\text{eff}}|/M_{\text{eff}} \le 1\%$):**
1. **Compute accounting precision**: $\sigma(C)/C \ll 1\%$. Yet LLM `6ND` vs exact non-embedding + quadratic attention FLOPs differs by **`10.8%` median** and **`55.7%` max** at 32K context.
2. **Quality prediction precision**: $\sigma(\ln Q) \ll 0.01 \cdot |\gamma|$. In continuous language scaling ($|\gamma| \approx 0.05\text{–}0.06$), 1% on $M_{\text{eff}}$ demands **$< 0.05\%\text{–}0.06\%$** prediction error on NLL!

**Critical reporting discipline**: Relative error ratio errors (e.g., `1.92%–12.55%` on Dec-2026 blind holdout) **must never be equated** to compute-multiplier ($M_{\text{eff}}$) errors without dividing by $|\gamma|$ (typically $1/|\gamma| \approx 6\times\text{–}20\times$).

## 4. Compute Accounting & Provenance Tiers

Every observation carries an explicit provenance tag:
- `reported_exact` (Grade A): exact published FLOPs or raw benchmark archive.
- `macs_2x` (Grade A/B): archive MACs multiplied by `2.0` (e.g., `NDS`, `timm` GMACs).
- `chinchilla_6nd` vs `exact_with_attn` (Grade B/C): audited separately (`results/flop_convention_audit.csv`).
- `analytical_complexity_estimate` (Grade C): analytical estimates where archives omit FLOPs (e.g., `LCDB 0.1.0`).
- `svg_digitized` (Grade C): digitized figures (e.g., `Chinchilla`).

## 5. Strict Grouped Validation & Anti-Leakage Protocol

Random row splits are **prohibited**. All validation suites isolate correlation units:
- **LOPO** (Leave-One-Paper-Out)
- **LOFO** (Leave-One-Architecture-Family-Out)
- **LODO** (Leave-One-Dataset-Out)
- **LOMO** (Leave-One-Modality-Out)
- **Prospective Blind Lock**: Methods-only sanitization (results pages excluded, `%` and outcome-verb clauses masked) → SHA-256 lock (`blind_predictions_locked.json`) → unseal and score (`blind_test_scored.json`).
- **Diagnostic vs Training-Free Separation**: `Diff_HGB_Diagnostic` serves strictly as an empirical ceiling diagnostic, never as the scientific law.
- **Full Error Distribution Reported**: MAPE, MdAPE, P90, P95, Max, `≤1%`, `≤5%`, `≤10%`, 90% PI coverage, $R^2_{\log}$, and abstain rate.

## 6. Applicability Domain & Abstention Policy

Calculator v1.0 computes Mahalanobis distance on the normalized $\Delta\Phi$ vector relative to the calibration distribution (`p95 = 3.42`, `p99 = 4.15`). When `mahalanobis > p95`, predictions emit `OUT_OF_DOMAIN_HIGH_RISK` (e.g., `2612.41051` Mamba-oil, `d = 9.14`, error `42.72%`). Based on Cycle 2 blind-test evidence (`2612.36394` Firefly SNN error `46.14%`), non-differentiable spiking/binary operators and heavy domain physical priors are additionally flagged for mandatory abstention.
