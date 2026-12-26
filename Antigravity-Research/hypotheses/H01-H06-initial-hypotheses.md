# Pre-Registered Falsifiable Hypotheses (H01–H06, Cycle 1)

*Locked BEFORE running Cycle 1 statistical fits or predictive models. Every hypothesis specifies its exact falsification criterion.*

## H1 — Universal Architecture-Only Sufficiency (Strict Null)
- **Statement**: Level 0–1 structural descriptors $\Phi(A)$ alone predict dimensionless compute-multiplier efficiency $M_{\text{eff}}$ across heterogeneous paradigms, datasets, and modalities with $\text{MdAPE} \le 1\%$ under strict grouped OOD validation (LOFO, LODO, LOMO).
- **Falsification Criterion**: Falsified if $\text{MdAPE} > 1\%$ on any strict OOD suite (expected to fail sharply across modalities, testing whether architecture efficiency is intrinsic vs task-relational).

## H2 — Inductive-Alignment Factorization Law
- **Statement**: Cross-paradigm efficiency decomposes approximately into an intrinsic mechanism term plus a task-architecture alignment term:
  $$\log M_{\text{eff}}(A, \mathcal{D}, C) \approx g_{\text{int}}(\Phi(A), C) + g_{\text{align}}(\Phi(A), \Psi(\mathcal{D}))$$
- **Testable Prediction**: Adding Level 4 task structural descriptors $\Psi(\mathcal{D})$ and explicit inductive-bias alignment terms significantly reduces OOD error (by $\ge 25\%$ relative MdAPE reduction) relative to Level 0–1 on cross-dataset/cross-paradigm panels (especially LCDB 219 datasets & multi-modality panel).
- **Falsification Criterion**: Falsified if Level 4 yields $< 10\%$ OOD improvement or degrades LOFO/LOMO generalization due to spurious overfitting.

## H3 — Residual Credit Assignment & Compositional Depth Tradeoff
- **Statement**: On deep vision DAGs (NAS-Bench-201) and macro design spaces (NDS, timm), efficiency is non-monotonic in effective compositional depth $L_{\text{eff}}$ and residual transmission $R_{\text{res}}$: plain deep paths ($R_{\text{res}} \approx 0$) suffer credit-assignment decay, while degenerate skip-dominated DAGs ($f_{\text{mix}} \approx 0$, low active FLOPs/params) lose expressive capacity.
- **Testable Prediction**: Within NB201 (15,625 DAGs × 3 datasets), a parsimonious model using `(r_res, l_eff, rho_comp, f_mix, log_params_active)` predicts test accuracy/error accurately under LODO (train on 2 datasets, predict the 3rd) and shows a positive-then-saturating effect of $R_{\text{res}}$ and active conv share.
- **Falsification Criterion**: Falsified if $R_{\text{res}}$ and $L_{\text{eff}}$ coefficients have inconsistent signs across CIFAR-10, CIFAR-100, and ImageNet16-120 or fail to improve LODO over scale-only (`log_params`, `log_flops`) baselines.

## H4 — Working-State Bottleneck Law in Sequence Architectures
- **Statement**: Across sequence architectures (RNN/LSTM, S4/Mamba/Mamba-2, RWKV, RetNet, GLA, DeltaNet, Transformer), compute efficiency relative to standard attention depends systematically on finite-state compression $\gamma_{\text{mem}}$, dynamic selectivity/gating $\kappa_{\text{adapt}}$, and compute budget $C$.
- **Testable Prediction**: At iso-FLOP budget, models with higher $\kappa_{\text{adapt}}$ (selective gating / attention / delta rule) outperform static fixed-filter linear/recurrent baselines on language modeling perplexity; at very long context/high FLOPs, $\gamma_{\text{mem}}$ trades memory cost against recall fidelity.
- **Falsification Criterion**: Falsified if $\kappa_{\text{adapt}}$ and $\gamma_{\text{mem}}$ show zero or negative correlation with iso-FLOP efficiency across independent papers.

## H5 — Conditional Sparsity & Parameter-Compute Decoupling Law
- **Statement**: Decoupling total stored parameter capacity $N_{\text{total}}$ from active per-input compute $N_{\text{active}}$ (via sparse MoE routing, hierarchical tree partitioning, or spatial/temporal parameter sharing) raises $M_{\text{eff}}$ systematically as a function of $\log(1/s_{\text{act}})$ and $\rho_{\text{share}}$, modulated by data scale $D$ (to prevent overfitting).
- **Testable Prediction**: On controlled MoE vs Dense papers and tabular Tree/GBDT vs MLP benchmarks, $s_{\text{act}} < 1$ and $\rho_{\text{share}} > 0$ yield positive marginal effects on $M_{\text{eff}}$ at sufficient $D$.
- **Falsification Criterion**: Falsified if sparse/shared models show no consistent iso-FLOP efficiency gain after controlling for $N_{\text{active}}$ and $C_{\text{train}}$.

## H6 — Observational 1% Precision Floor Bound
- **Statement**: Due to irreducible seed/fold variance ($\sigma_Q$), finite scaling-slope amplification ($\sigma_Q / |dQ/d\ln C|$), HPO/recipe spread, and FLOP-accounting convention uncertainty ($\sigma_C/C$), raw observational benchmarks impose a quantifiable floor $> 1\%$ on predicting $M_{\text{eff}}$ — whereas tightly controlled multi-seed averages yield a much lower floor that directly tests the theoretical ceiling on raw error/loss prediction.
- **Testable Prediction**: Measured seed-to-seed / fold-to-fold relative spread on $M_{\text{eff}}$ exceeds $1\%$ in NB201, NDS, and LCDB; measured FLOP convention spread in LLM archives exceeds $5\%$.
- **Falsification Criterion**: Falsified if directly measured single-seed/fold $M_{\text{eff}}$ dispersion is $\le 1\%$ across all three major raw archives.
