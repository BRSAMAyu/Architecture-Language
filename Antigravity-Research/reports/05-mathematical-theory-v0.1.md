# 05 — Independent Mathematical Theory & Pre-Training Representation (v0.1, Cycle 1 Freeze)

*Status: Frozen independently prior to reading Codex's theoretical files or performing Cycle 2 cross-examination.*

## 1. Core Theoretical Conclusion from Cycle 1
**A task-blind universal architecture-only 1% efficiency law does not hold across heterogeneous tasks or modalities.**

In our Cycle 1 evidence, predicting raw error rate or unanchored $M_{\text{eff}}$ on an unseen dataset/modality from architecture descriptors $\Phi(A)$ alone yields **57.7%–270.8% MdAPE** on `NB201_LODO_raw`, **93.3%–99.5% MdAPE** on `Unified_LOMO_raw`, and **100.0% MdAPE** on `Unified_LOMO_meff` (`R²_log < 0`).

### Why? Identifiability Decomposition
For any learner $A$, dataset/task $\mathcal{T}$, and compute budget $C$, observed test error splits structurally into:
$$\ln \epsilon(A, \mathcal{T}, C) = \underbrace{\ln \epsilon_0(\mathcal{T})}_{\text{Task Bayes floor / intrinsic entropy}} + \underbrace{g_{\text{int}}\big(\Phi(A), C\big)}_{\text{Intrinsic scaling & mechanism}} + \underbrace{g_{\text{align}}\big(\Phi(A), \Psi(\mathcal{D}_{\mathcal{T}})\big)}_{\text{Inductive-bias alignment}} + \underbrace{\delta_{O,H,R}}_{\text{Recipe / HPO / seed noise}}$$

- When $\epsilon_0(\mathcal{T})$ is **unobserved** (task-blind LODO/LOMO), no function of $\Phi(A)$ alone can identify it — creating catastrophic scale offsets (e.g., CIFAR-10 ~6% error vs ImageNet16-120 ~55% error at identical cell topology!).
- When $\mathcal{T}$ is **anchored to a single canonical baseline $A_{\text{ref}}$** (requiring ZERO knowledge of target architecture $A$):
  $$\ln \frac{\epsilon(A, \mathcal{T}, C)}{\epsilon(A_{\text{ref}}, \mathcal{T}, C_{\text{ref}})} \approx \Big[g_{\text{int}}(\Phi(A), C) - g_{\text{int}}(\Phi(A_{\text{ref}}), C_{\text{ref}})\Big] + \Big[g_{\text{align}}(\Phi(A), \Psi(\mathcal{D}_{\mathcal{T}})) - g_{\text{align}}(\Phi(A_{\text{ref}}), \Psi(\mathcal{D}_{\mathcal{T}}))\Big]$$
  the unidentifiable Bayes floor $\ln \epsilon_0(\mathcal{T})$ **cancels out algebraically**.

Empirical confirmation of this cancellation in Cycle 1 (`results/anchored_ood_metrics.csv`):
- **NB201 LODO** (unseen dataset): `270.8%` (L0 raw) / `57.7%` (L4 raw) → **`22.5%` (L3 anchored)** / **`21.4%` (non-degenerate L3 anchored)**.
- **LCDB LODO** (248 tabular datasets): `51.1%` (L0 raw) / `42.5%` (L4 raw) → **`20.3%` (L0 anchored vs Linear)**.
- **FT-Transformer LODO** (11 tabular datasets): `55.4%` (L0 raw) / `88.9%` (L4 raw) → **`5.0%` (L0 anchored vs MLP, 76.5% within 10%!)**.
- **Titans LOFO** (unseen sequence/hybrid family): **`1.24%` (L4 anchored vs Transformer++, 47.2% within 1%, 100% within 10%, $R^2_{\log} = 0.51$!)**.
- **OpenCLIP LOFO** (unseen ViT scale): `36.1%` (L4 raw) → **`24.5%` (L0 anchored vs ViT-B)**.

## 2. Five-Axis Architecture Representation $\Phi(A)$ & Variable Audit Results

Our pre-registered representation spans:
1. **Routing Topology** ($d_{\text{mix}}, \kappa_{\text{adapt}}, \rho_{\text{share}}$)
2. **Working-State Memory Geometry** ($B_{\text{state}}, \gamma_{\text{mem}}$)
3. **Algebraic & Compositional Structure** ($L_{\text{eff}}, R_{\text{res}}, \chi_{\text{op}}, \alpha_{\text{aspect}}$)
4. **Compute & Sparsity Economics** ($s_{\text{act}}, \rho_{\text{comp}}, f_{\text{mix}}$)
5. **Task Structural Descriptors & Alignment** ($\Psi(\mathcal{D})$, Level 4 only).

### Leave-One-Variable-Out OOD Audit (`results/variable_audit.csv`, Balanced Unified LOFO)
- **Top Core Predictors** (dropping hurts LOFO MdAPE most):
  1. `log_context_len` (L3): `+4.52 pp`, era sign-stable (`True`)
  2. `task_log_n_features` (L4): `+2.12 pp`, era sign-stable (`True`)
  3. `log_width` (L1): `+0.81 pp`
  4. `task_class_entropy` (L4): `+0.67 pp`
  5. `alpha_aspect` (L0): `+0.55 pp`
  6. `is_kernel_nonparam` (L0): `+0.47 pp`
  7. `log_l_eff` (L1): `+0.43 pp`, era sign-stable (`True`)
  8. `has_normalization` (L2): `+0.31 pp`
  9. `mod_vision` (L4): `+0.26 pp`
  10. `upd_nonparam_instance` (L2): `+0.23 pp`
- **Redundant / Harmful Candidates Flagged for Pruning in Theory v1.0**:
  - `task_minority_ratio` (`-1.69 pp`), `task_log_n_classes` (`-1.49 pp`, collinear with `task_class_entropy`), `is_recurrent_state` (`-1.36 pp`), `task_log_dimensionality` (`-1.31 pp`), `mod_multimodal` (`-1.22 pp`), `task_autocorrelation` (`-1.20 pp`), `chi_op` (`-1.14 pp`, collinear `r=0.856`), `kappa_adapt` (`-0.86 pp`, collinear `r=0.866` — note: **locally strong inside controlled sequence models `r = -0.480`**, but confounded globally by modality!).

## 3. Verdicts on Pre-Registered Hypotheses H01–H06 (`results/hypothesis_verdicts.json`)

| Hypothesis | Verdict | Evidence |
|---|---|---|
| **H1**: Universal arch-only 1% law | **FALSIFIED** | Unified LOMO L0 MdAPE = `93.30%`, LOFO L0 = `60.82%` (vs 1% target). |
| **H2**: Inductive-alignment factorization | **SUPPORTED** | LCDB LODO L0→L4: `51.10% → 42.47%` (`16.9%` rel); Unified LOFO L0→L4: `60.82% → 40.68%` (`33.1%` rel). |
| **H3**: Residual credit assignment (NB201) | **PARTIALLY_SUPPORTED** | On NB201 CIFAR-100: `r(n_conv3, log_err) = -0.528`, `r(r_res, log_err) = +0.469` (skip-heavy cells lose expressive capacity because NB201 is shallow 15-cell!), while LODO absolute error fails without anchoring. |
| **H4**: Working-state bottleneck (Sequence) | **SUPPORTED** | Titans Table 1 CE loss: `r(kappa_adapt, loss) = -0.480`, `r(gamma_mem, loss) = -0.322`; LOFO raw `1.60%`–`1.68%`, anchored **`1.24%`**. |
| **H5**: Conditional sparsity decoupling | **PARTIALLY_SUPPORTED** | LCDB `r(log_s_act, log_err) = +0.047` (correct sign, weak univariate effect; strong controlled MoE tables queued for Cycle 2). |
| **H6**: Observational 1% floor bound | **SUPPORTED** | 7/9 empirical regimes exceed 1% implied $M_{\text{eff}}$ noise floor; LLM FLOP convention spread median `10.8%` (max `55.7%`). |

## 4. Path Forward for Cycle 2 (Theory v1.0)
1. **Formalize the Reference-Anchored Relative Efficiency Law** (predicting $\ln(\epsilon/\epsilon_{\text{ref}})$ and *local* $M_{\text{eff}}$ around matched baselines rather than unanchored cross-task absolutes).
2. **Resolve the `kappa_adapt` Simpson's paradox**: strong *within* iso-compute sequence models (`r = -0.480`) yet globally redundant across modalities due to confounding with modality baselines — model via within-modality centering!
3. **Conduct controlled local PyTorch MPS iso-FLOP experiments** isolating depth/residual/gating/state effects at sub-1% controlled seed noise (since OLMo proved controlled continuous-loss regimes CAN break below 1%!).
4. **Execute true Prospective Blind Test** on the 14 quarantined Dec-2026 PDFs before cross-examining Codex.

See [fig04_mechanistic_laws_cross_paradigm.png](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/figures/fig04_mechanistic_laws_cross_paradigm.png).
