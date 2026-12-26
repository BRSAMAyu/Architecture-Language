# 05 — Mathematical Theory v1.0: Reference-Anchored 5-Term Physical Architecture Law

*Cycle 2 Independent Freeze (`results/cycle2_v1_independent_freeze.json`, locked prior to Codex cross-examination).*

## 1. Fundamental Answer: Does a Universal 1% Intelligence-per-Compute Law Exist?

**No task-blind, modality-agnostic 1% law holds across arbitrary learning problems.** However, a **compact, falsifiable, reference-anchored physical law** governs relative efficiency *within* matched task/budget regimes and cuts cross-modality OOD error nearly 4× (from `99.52%` down to `26.50%`), reaching **`1.92%–6.30%`** on unseen Dec-2026 mainstream sequence/SSM papers and **`3.14%–4.25%`** in controlled multi-paper sequence/MoE validation.

## 2. Three Foundational Laws / Theorems

### Theorem 1 — Bayes-Floor Identifiability & Reference-Anchored Cancellation
Write test error (or continuous NLL / excess risk) as:
$$\ln Q(A, \mathcal{T}, C) = \underbrace{\ln Q_0(\mathcal{T})}_{\text{Unobserved task Bayes floor}} + g_{\text{int}}(\Phi(A), C) + g_{\text{align}}(\Phi(A), \Psi(\mathcal{D}_{\mathcal{T}})) + \delta_{O,H,R}$$
When predicting $Q$ (or unanchored $M_{\text{eff}}$) on an unseen dataset/modality $\mathcal{T}$, $\ln Q_0(\mathcal{T})$ varies across 2+ orders of magnitude and is **strictly unidentifiable** from $\Phi(A)$ alone. Anchoring to a single canonical baseline $A_{\text{ref}}(\mathcal{T})$ cancels $\ln Q_0(\mathcal{T})$ algebraically:
$$\ln\frac{Q(A, \mathcal{T}, C)}{Q(A_{\text{ref}}, \mathcal{T}, C_{\text{ref}})} = \Delta g_{\text{int}}(A, A_{\text{ref}}) + \Delta g_{\text{align}}(A, A_{\text{ref}} \mid \Psi(\mathcal{D}_{\mathcal{T}})) + \Delta \delta_{O,H,R}$$
Guarantees the exact physical identity $f(A, A) \equiv 1.000$.

### Theorem 2 — Slope-Amplification Uncertainty Bound (1% Precision Threshold)
For dimensionless compute-multiplier efficiency $M_{\text{eff}} = C_{\text{ref}}(Q)/C$ with local scaling slope $\gamma = \partial \ln Q / \partial \ln C$:
$$\frac{\sigma(M_{\text{eff}})}{M_{\text{eff}}} \approx \sqrt{\left(\frac{\sigma(\ln Q)}{|\gamma|}\right)^2 + \left(\frac{\sigma(C)}{C}\right)^2}$$
**Consequence for Goal E ($\le 1\%$):** Achieving $1\%$ error on $M_{\text{eff}}$ requires *simultaneously*:
1. Compute accounting uncertainty $\sigma(C)/C \ll 1\%$ (yet real LLM `6ND` vs exact-attention spread is **`10.8%` median, `55.7%` max**!);
2. Raw loss/error uncertainty $\sigma(\ln Q) \ll 0.01 \cdot |\gamma|$ (for Language $|\gamma| \approx 0.06$, this demands **$< 0.06\%$** prediction error on NLL!).

Only tightly controlled continuous-loss experiments (**OLMo 1×C reruns: `0.015%` CV → `0.88%` $M_{\text{eff}}$ floor**; **our PyTorch MPS lab: `0.358%` median seed CV, down to `0.00%–0.16%`**) approach the observability threshold needed to test sub-1% physics.

### Law 3 — Expressive-Credit Bandwidth ($\text{EBW}$) Inverted-U Tradeoff
Resolving the Cycle 1 `r_res` sign reversal (NB201 shallow skip-collapse vs. NDS deep plain-network vanishing gradients), we define:
$$\ln \text{EBW}(L_{\text{eff}}, R_{\text{res}}, f_{\text{comp}}, \alpha_{\text{aspect}}) = \ln\!\big(\epsilon_b + f_{\text{comp}}(1 - R_{\text{res}}^2)\big) - \lambda_g L_{\text{eff}}(1 - R_{\text{res}}) + \beta_L \ln(1 + L_{\text{eff}}) - \lambda_a(\alpha_{\text{aspect}} - \alpha^*)^2$$
- As $R_{\text{res}} \to 1$ (pure skip bypass): expressive compute collapses via $\ln(\epsilon_b + f_{\text{comp}}(1 - R_{\text{res}}^2))$.
- As $R_{\text{res}} \to 0$ with large $L_{\text{eff}}$ (plain deep network): credit assignment collapses via $-\lambda_g L_{\text{eff}}(1 - R_{\text{res}})$.
- **Confirmed causally in MPS Experiment E1 (exact iso-FLOP `2.22e11`, 3 seeds)**: at `L=6`, `r_res=0.0` (`4.1596`, collapsed to uniform `ln(64)=4.1589`), `r_res=0.3` (`4.1595`, collapsed), **`r_res=0.85` (`3.6407`, optimal!)**, `r_res=1.0` bypass (`3.9650`, degraded). Identical inverted-U at `L=12` (`4.1604 → 3.8437 → 4.1001`).

## 3. The 5-Term Reference-Anchored Equation (Theory v1.0)
$$\ln\frac{Q(A, \mathcal{T})}{Q(A_{\text{ref}}, \mathcal{T})} = w_1 \Delta\ln\text{EBW} + w_2 \Delta\kappa_{\text{adapt}} + w_3 \Delta\ln(\gamma_{\text{mem}} + 0.05) + w_4 \Delta\log_{10}\!\left(\frac{1}{s_{\text{act}}}\right) + w_5 \Delta\log_{10}C + w_6 \Delta\mathcal{A}_{\text{align}}$$

**Simpson's paradox resolution (`SeqMoE_v2`, 155 rows, 5 independent papers):**
- `r(Δκ_adapt, ln rel_err) = -0.654` (content-adaptive routing strongly reduces error within matched-budget language models!)
- `r(Δln γ_mem, ln rel_err) = -0.569` (larger working-state retention reduces error!)
- `r(Δlog10(1/s_act), ln rel_err) = -0.226` (conditional sparsity decoupling improves efficiency at iso-active-FLOPs!)

Global fitted Cycle 2 weights (`results/calculator_model_v1.0.json`, balanced `n = 8,298` across 6 modalities):
- `d_ln_EBW`: `+0.1823`, `d_kappa_adapt`: `-0.1134`, `d_ln_gamma_mem`: `-0.0087`, `d_log10_sparsity`: `-0.1610`, `d_log10_compute`: `-0.1227`, `d_inductive_align`: `+0.1265`.

## 4. Boundary Condition Discovered in Cycle 2 (Short-Budget Inductive-Bias Reversal)
In our controlled MPS E2 experiment at low compute budget (`2.20e11` FLOPs, ~51–90 steps), **`Static_TCN` (`3.4852`, empirical $M_{\text{eff}} = 2.22\times$)** decisively beat **`Transformer` (`3.6119`, $1.16\times$)** and **`Gated_GRU` (`3.5881`, $1.30\times$)**, reversing the sign of $\kappa_{\text{adapt}}$ (`r = +0.926`). **Physical interpretation:** $\kappa_{\text{adapt}}$ carries a compute-threshold crossover — under scarce compute on locally structured data, fixed local inductive biases beat flexible dynamic routing until enough FLOPs/tokens exist to learn routing weights!

## 5. Formal Domain of Validity
- **Valid & predictive (`1.9%–9.4%` MdAPE)**: Same-modality, continuous-optimization, reference-anchored comparisons among mainstream sequence/MoE/vision-DAG architectures (`SeqMoE_v2`, `NB201`, mainstream Dec-2026 LLM/SSM papers).
- **Directional only (`15%–27%` MdAPE)**: Cross-modality LOMO (`26.50%`, $R^2_{\log} = -0.328$), OpenCLIP (`15.56%`), LCDB classical tabular (`21.63%`), GraphGym GNN (`37.55%`).
- **Out-of-scope / abstain**: Non-differentiable spiking/binary neuromorphic architectures (`Firefly`), heavy domain-specific physical priors (`Mamba-oil`), post-training/RLHF-dominated recipes, and systems-only throughput tricks.
