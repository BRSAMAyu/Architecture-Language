# 09 — Failure, Falsified Hypothesis & Counterexample Atlas (Cycle 1, v0.1)

Documenting failures is mandatory for scientific integrity. Every rejected hypothesis, harmful variable, and catastrophic OOD residual below is derived strictly from computed Cycle 1 artifacts.

## 1. Falsified & Partially Falsified Hypotheses
- **H1 — Universal Architecture-Only 1% Law: FALSIFIED.**
  - Evidence: `Unified_LOMO_raw` L0 MdAPE = `93.30%`, `Unified_LOFO_raw` L0 MdAPE = `60.82%`, `Unified_LOMO_meff` = `100.00%`.
  - Root cause: Task Bayes floors $\epsilon_0(\mathcal{T})$ vary over 2+ orders of magnitude across tasks and modalities; $\Phi(A)$ alone cannot identify task entropy.
- **Temporal & Cross-Paradigm Zero-Shot Extrapolation: FAILED.**
  - `Pre-2017 → Post-2017` (`93.45%`), `Pre-2021 → Post-2021` (`90.85%`), `Classical → DL` (`92.88%`), `DL → Classical` (`471.50%`), all with $R^2_{\log} < -3$.
  - Root cause: Linear models fit in one paradigm (e.g. non-residual shallow trees) assign catastrophic extrapolation weights to novel coordinates (e.g. deep residual attention with massive context lengths).
- **Unanchored Cross-Dataset $M_{\text{eff}}$ via Pooled Reference Curve: FAILED.**
  - `NB201_LODO_meff` produced `P90 = 3,772,163%` at L4 because inverting a pooled reference curve fitted on CIFAR-100 + ImageNet16-120 onto CIFAR-10 amplifies a gentle negative slope into multi-decade FLOP extrapolation errors.
  - Mitigation verified: Single-baseline **Reference-Anchored Relative Efficiency** eliminates pooled curve inversion and drops `NB201_LODO` from `270.8%` to `22.5%` (non-degenerate `21.4%`).
- **H3 Partial Failure (`r_res` sign reversal in NB201)**:
  - Expected positive skip highway effect, yet observed `r(r_res, log_err) = +0.469` (higher skip-only path fraction correlates with *worse* error!) alongside `r(n_conv3, log_err) = -0.528`.
  - Physical diagnosis: NB201 cells are relatively shallow (15 cells total, not 1000-layer plain networks). Thus extreme `r_res ≈ 1` signals **zero-compute degenerate bypass DAGs** (skip/pool replacing convolutions), NOT improved gradient propagation! In deeper networks (NDS `Vanilla` vs `ResNet`), residual connections help. Therefore `r_res` is **non-monotonic / inverted-U** and must not be modeled linearly without interacting with `l_eff` and active conv FLOPs.
- **H5 Partial Failure (Weak global `log_s_act` effect in LCDB)**:
  - `r(log_s_act, log_err) = +0.047` — directionally consistent (lower active fraction = slightly better error) but tiny because LCDB lacks large sparse MoE models; proper test requires Cycle 2 fine-grained MoE scaling table extraction (`2402.07871`, DeepSeek-V2/V3).

## 2. Variables Flagged for Pruning / Redesign (`results/variable_audit.csv`)
Dropping each variable individually in balanced Unified LOFO improved (reduced) MdAPE for:
- `task_minority_ratio` (`-1.69 pp`): noisy/sparse across non-tabular modalities (imputed to 0).
- `task_log_n_classes` (`-1.49 pp`): collinear with `task_class_entropy` (`r=0.797`).
- `is_recurrent_state` (`-1.36 pp`): tiny sample share in balanced panel; overfits family identity.
- `task_log_dimensionality` (`-1.31 pp`): sign-stable but hurt extrapolation across modalities.
- `mod_multimodal` (`-1.22 pp`): sparse modality indicator causing variance.
- `task_autocorrelation` (`-1.20 pp`): LCDB-only descriptor, missing in vision/language.
- `chi_op` (`-1.14 pp`): high collinearity (`r=0.856`) with primitive indicators.
- `kappa_adapt` (`-0.86 pp` globally, **Simpson's paradox!**): globally collinear (`r=0.866`) and confounded across modalities, yet **strongly beneficial inside controlled iso-compute sequence models (`r = -0.480` in Titans)**. Must be evaluated *within-modality* in Theory v1.0.

## 3. Worst OOD Counterexample Patterns (`results/counterexamples.csv`)
- **NB201 degenerate zero-op / pure-skip DAGs** (`err ≈ 0.90` on CIFAR-10, vs predicted `~0.08–0.15` when training on deeper datasets or unanchored).
- **Calculator v0.1 domain-shift warnings on Language/Diffusion/Graph**: On `calculator/examples/`, `mamba2_760m`, `transformer_760m`, `dit_xl2`, and `gnn_graphgym` predict high raw error rates (`0.948–0.995`) under the global pooled model (`err_rate_01` mixed across heterogeneous tasks where Language Titans averages `~0.50` error while Vision CIFAR-10 averages `~0.06`!). This directly demonstrates why **Calculator v1.0 (Cycle 2) must replace the pooled absolute error head with modality-specific, reference-anchored relative efficiency heads**!
- **FT-Transformer L4 over-extrapolation**: With only 11 datasets and 40+ features, Ridge L4 degraded from `55.4%` (L0) to `88.9%` (L4) (`P90 = 1,231%`) — textbook high-$p$/low-$n$ failure under LODO.
- **Polynomial degree-2 explosion on NB201 LODO**: `Interp_Poly2_Ridge` jumped from `57.7%` (Ridge) to **`637.7%`** under dataset shift, confirming quadratic feature extrapolation is unsafe across unseen task scales.
