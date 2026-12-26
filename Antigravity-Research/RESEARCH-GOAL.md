# Research Goal — Operational Specification (Goals A–E)

## Core Scientific Question
Can we predict the compute efficiency (intelligence gained per unit compute) of an unseen machine learning architecture purely from its pre-training mathematical structure, computation graph, learning rule, compute budget, and minimal necessary task descriptors — without training the target model or reading its reported results?

We do **not** presuppose a universal 1% law exists. Its existence, domain of validity, and achievable precision floor are empirical and mathematical questions.

## Operational Goals

- **Goal A — Systematic Global Database**: Build a traceable, versioned, deduplicated, expandable database spanning classical ML (1943+) through modern deep learning, sequence/SSM, MoE, diffusion, multimodal, GNN, RL, and tabular DL. Distinguish raw records, deduplicated records, independent experiments, independent models, independent papers, and clustered effective sample size $N_{\text{eff}}$.
- **Goal B — Reliable Comparability & Efficiency Observables**: Separate distinct targets rather than collapsing them:
  1. Dimensionless compute-multiplier efficiency $M_{\text{eff}}(A \mid C, \mathcal{T}) = C_{\text{ref}}(Q(A,C)) / C$.
  2. Iso-compute reducible loss / excess risk $\Delta L = L - L_\infty$.
  3. Fano mutual-information efficiency $\eta_{\text{Fano}}$.
  4. Iso-information sample efficiency $M_{\text{sample}}(A \mid D, \mathcal{T}) = D_{\text{ref}}(Q(A,D)) / D$.
  5. Stochastic frontier (HPO-controlled) efficiency vs average-protocol efficiency.
  6. Lifecycle amortized efficiency $\eta_{\text{life}}(A; C_{\text{train}}, N_{\text{infer}})$.
- **Goal C — Underlying Laws**: Derive and test minimal pre-training structural variables against 10 audit criteria (computable pre-training, non-redundant, cross-paradigm evidence, OOD predictive gain, counterexample testing, invariance to relabeling, etc.).
- **Goal D — Training-Free Prediction System**: Produce Levels 0–4 predictors, formal evaluation scale, executable calculator with applicability-domain checks and uncertainty intervals, and a practical manual (Cycle 2).
- **Goal E — 1% Out-of-Sample Error Target**:
  $$\frac{|\widehat{\eta} - \eta|}{\eta} \le 1\%$$
  Under strict grouped OOD validation (**LOPO**, **LOFO**, **LODO**, **LOMO**, **LOEO**, **Temporal Forecasting**, and Cycle 2 **Prospective Blind Holdout**). Report full distributions: **MAPE, MdAPE, P90, P95, Max, `<=1%`, `<=5%`, `<=10%`, 90% PI empirical coverage, and abstain rate** on both raw performance metrics and dimensionless $M_{\text{eff}}$. Do not game metrics by narrowing domains, averaging away outliers, or leaking model names/years/authors/results.

## Falsification & Honesty Standards
- Record every failed hypothesis and worst counterexample in `rejected-hypotheses/`.
- Never disguise derived, interpolated, or analytically estimated FLOPs as directly measured values; tag every observation with `extraction_method` and `quality_grade`.
- Quantify irreducible observational noise floors (seed variance, fold variance, HPO variance, FLOP-accounting convention spread) directly from raw multi-seed/multi-fold datasets.
