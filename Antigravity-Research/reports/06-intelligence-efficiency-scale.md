# 06 — Standardized Intelligence Efficiency Scale (v1.0)

A reproducible, paper-to-score evaluation scale derived from Theory v1.0. Executable implementation: [ice_calculator_v1.py](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/calculator/ice_calculator_v1.py).

## 1. Six Pre-Training Scale Coordinates (Extracted Strictly Before Reading Results)

| Coordinate | Symbol | Definition | Range / Units |
|---|---|---|---|
| **1. Expressive-Credit Bandwidth** | $\Delta\ln\text{EBW}$ | $\ln\text{EBW}(A) - \ln\text{EBW}(A_{\text{ref}})$ using `(L_eff, R_res, f_mix, alpha_aspect)` | Dimensionless ($\in [-4, +4]$) |
| **2. Adaptive Routing Delta** | $\Delta\kappa_{\text{adapt}}$ | Fraction of mixing weights conditioned on input ($\kappa(A) - \kappa(A_{\text{ref}})$) | $[-1, +1]$ |
| **3. Working-State Retention** | $\Delta\ln\gamma_{\text{mem}}$ | $\ln(\gamma_{\text{mem}}(A)+0.05) - \ln(\gamma_{\text{mem}}(A_{\text{ref}})+0.05)$, where $\gamma_{\text{mem}} = \frac{\ln(1+B_{\text{state}})}{\ln(1+Td)}$ | Dimensionless |
| **4. Conditional Sparsity Gain** | $\Delta\log_{10}(1/s_{\text{act}})$ | $\log_{10}(N_{\text{total}}/N_{\text{active}}) - \log_{10}(N_{\text{total,ref}}/N_{\text{active,ref}})$ | Decades |
| **5. Compute Budget Delta** | $\Delta\log_{10} C$ | $\log_{10}(C_{\text{train}}(A)/C_{\text{train}}(A_{\text{ref}}))$ (same FLOP convention on both!) | Decades |
| **6. Inductive-Bias Alignment** | $\Delta\mathcal{A}_{\text{align}}$ | $\Delta(\rho_{\text{share}}\cdot\mathbb{I}_{\text{spatial}} + \mathbb{I}_{\text{partition}}\cdot\mathbb{I}_{\text{tabular}} + \mathbb{I}_{\text{attn}}\cdot\mathbb{I}_{\text{seq/mm}})$ | Dimensionless |

## 2. Scale Outputs & Modality Scaling Slopes ($\gamma_{\text{mod}}$)

1. **Predicted Relative Error Ratio**: $\widehat{\rho}_{Q} = \widehat{Q(A)/Q(A_{\text{ref}})} = \exp\!\big(\sum_k w_k \Delta x_k\big)$ (lower = target better; `1.000` = parity).
2. **Local Implied Compute Multiplier**:
   $$\widehat{M}_{\text{eff}} = \widehat{\rho}_Q^{\,1/\gamma_{\text{mod}}}$$
   Reference modality scaling slopes ($\gamma_{\text{mod}} = \partial \ln Q / \partial \ln C$):
   - Language: `-0.06` | Graph: `-0.10` | Tabular: `-0.12` | Vision: `-0.14` | Multimodal: `-0.15` | Audio: `-0.15` | Diffusion: `-0.22`.
3. **90% Conformal Prediction Interval**: $[\widehat{\rho}_Q e^{-q_{90}}, \; \widehat{\rho}_Q e^{+q_{90}}]$.
4. **Applicability Domain Bands** (Mahalanobis distance $d_M(\Delta x)$ on global covariance):
   - `IN_DOMAIN`: $d_M \le p_{95}$ — emit point estimate + 90% PI.
   - `EXTRAPOLATION_MODERATE`: $p_{95} < d_M \le p_{99}$ — emit interval with extrapolation warning.
   - `OUT_OF_DOMAIN_HIGH_RISK`: $d_M > p_{99}$ — **treat as directional only or abstain** (validated on `Mamba-oil` blind test).

## 3. Efficiency Tier Classification (for Anchored Comparisons vs. Canonical Baseline)

| Tier | Implied $\widehat{M}_{\text{eff}}$ | Practical Meaning |
|---|---|---|
| **S — Breakthrough** | $\ge 3.0\times$ | Achieves baseline quality with $\le 1/3$ training FLOPs |
| **A — Strong Gain** | $1.5\times – 3.0\times$ | Clear architectural compute advantage (exceeds typical FLOP spread) |
| **B — Marginal / Incremental** | $1.10\times – 1.50\times$ | Comparable to recipe/HPO/FLOP-accounting uncertainty — demand multi-seed proof |
| **C — Parity** | $0.91\times – 1.10\times$ | Indistinguishable from baseline under real-world observational noise |
| **D — Regressive** | $< 0.91\times$ | Higher compute needed than canonical baseline (may still win on latency/memory) |

## 4. Forbidden Inputs Checklist (Zero Leakage Standard)
Never feed into the scale: model name, paper title, author/institution, publication year, target test/val/train score, target-tuned hyperparameters, post-training weight statistics, wall-clock runtime, or GPU price.
