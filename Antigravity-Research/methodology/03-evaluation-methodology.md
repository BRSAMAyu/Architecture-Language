# 03 — Evaluation Methodology & Comparability Framework (v0.1, Pre-Registered)

*Status: Written prior to fitting any predictive model in Cycle 1. Independence firewall active.*

## 1. Fundamental Comparability Problem

Observed performance $P$ of a machine learning model is a joint function of architecture, data, compute, optimization, hyperparameters, scale, stochasticity, and researcher/environment factors:
$$P = F(A, D, C, O, H, S, R, E, \ldots)$$

Because raw metrics (accuracy, top-1 error, cross-entropy loss, perplexity, BPB, FID-50k) are non-linearly bounded and task-specific, **comparing raw accuracies across eras or modalities confounds architecture efficiency with task difficulty and metric curvature**. Equally, treating wall-clock time, GPU SKU, throughput, or dollar price as intelligence efficiency confounds hardware engineering with mathematical learning efficiency.

## 2. Six Distinct Efficiency Observables (Kept Strictly Separate)

We explicitly separate and never collapse the following observables:

### 2.1 Primary Dimensionless Target — Scale-Aware Compute-Multiplier Efficiency $M_{\text{eff}}$
Given a task $\mathcal{T}$ and a strictly monotonic reference scaling frontier $Q_{\text{ref}}(C \mid \mathcal{T})$ fitted **exclusively on the training fold's reference family** (never using test-fold data):
$$M_{\text{eff}}(A \mid C, \mathcal{T}) = \frac{C_{\text{ref}}\big(Q(A, C)\big)}{C}$$
where $C_{\text{ref}} = Q_{\text{ref}}^{-1}$ is the compute required by the reference architecture to reach the exact same generalization quality $Q(A, C)$.
- Interpretation: $M_{\text{eff}} = 2.0$ means architecture $A$ achieves the reference's quality using $2\times$ less compute.
- Scale invariance: invariant under any strictly monotonic reparameterization of $Q$ (error ↔ accuracy ↔ log-odds ↔ PPL ↔ CE loss), making it dimensionless and comparable across paradigms when anchored to each task's canonical baseline.
- Slope vs intercept decomposition:
  $$\log M_{\text{eff}}(A, C) = \log M_0(A) + \Delta\gamma(A)\,\log(C / C_0)$$
  distinguishing constant-factor speedups ($\log M_0$) from scaling-exponent shifts ($\Delta\gamma$).
- Identifiability guard: Observations where $Q(A,C)$ lies outside the monotonic domain of $Q_{\text{ref}}$ or in saturated noise regimes are explicitly flagged (`meff_clipped` / `meff_outside_domain`) rather than silently extrapolated.

### 2.2 Secondary Target 1 — Reducible Excess Risk Ratio $\eta_{\text{iso-C}}$
At matched compute $C$ on task $\mathcal{T}$ with empirical best-achievable floor $L_\infty(\mathcal{T})$:
$$\Delta L(A, C) = L(A, C) - L_\infty(\mathcal{T}), \qquad \eta_{\text{iso-C}}(A, C) = \frac{\Delta L_{\text{ref}}(C)}{\Delta L(A, C)}$$
Avoids inverting a noisy scaling curve when slope $|dQ/d\log C|$ is flat (which amplifies $\Delta Q$ noise into huge $M_{\text{eff}}$ error via $\delta M_{\text{eff}}/M_{\text{eff}} \approx |\delta Q| / |dQ/d\log C|$!).

### 2.3 Secondary Target 2 — Fano Mutual-Information Efficiency $\eta_{\text{Fano}}$
For $K$-class classification with test error $\epsilon$ and prior class entropy $H_0 = \log_2 K$ (or empirical `ClassEntropy` from OpenML meta-features):
$$I_{\text{Fano}}(\epsilon; K, H_0) = \max\!\Big(0,\; H_0 - h_2(\epsilon) - \epsilon \log_2(K-1)\Big)$$
where $h_2(\epsilon) = -\epsilon\log_2\epsilon - (1-\epsilon)\log_2(1-\epsilon)$. Normalized against compute order:
$$\eta_{\text{Fano}} = \frac{I_{\text{Fano}}}{\max(\log_{10} C,\, 1)}$$
Provides an information-theoretic lower bound on acquired task mutual information per decade of compute (bits/decade).

### 2.4 Secondary Target 3 — Iso-Information Sample Efficiency $M_{\text{sample}}$
In regimes where raw training sample count $n_{\text{train}}$ (or unique tokens $D$) is exact while FLOPs are analytically estimated (e.g., LCDB 0.1.0, TabZilla, Pythia checkpoints, Chinchilla):
$$M_{\text{sample}}(A \mid n, \mathcal{T}) = \frac{D_{\text{ref}}\big(Q(A, n)\big)}{n}$$
Separates **statistical sample efficiency** from **computational complexity efficiency** ($C = C(A, n)$).

### 2.5 Secondary Target 4 — HPO-Controlled Stochastic Frontier vs Average Protocol
Within matched design spaces carrying hyperparameter sweeps (NDS, timm recipes, literature ablations):
- Average-protocol efficiency: conditional mean $\mathbb{E}[\log M_{\text{eff}} \mid A, C, \mathcal{T}]$.
- Stochastic frontier efficiency: conditional 90th-percentile quantile $Q_{0.90}(\log M_{\text{eff}} \mid A, C, \mathcal{T})$ or best-recipe subset, bounding hyperparameter suboptimality bias.

### 2.6 Secondary Target 5 — Lifecycle Amortized Efficiency $\eta_{\text{life}}$
Incorporating training FLOPs $C_{\text{train}}$ and total lifetime inference queries $N_{\text{infer}}$:
$$C_{\text{life}}(A; N_{\text{infer}}) = C_{\text{train}}(A) + N_{\text{infer}} \cdot C_{\text{fwd}}(A)$$
Crucial for distinguishing sparse MoE, linear-state SSMs, and tree ensembles from dense quadratic-attention models.

## 3. Noise-Floor Propagation Law (Why 1% Error May or May Not Be Observable)

For any efficiency observable $M_{\text{eff}} = C_{\text{ref}}(Q)/C$, first-order error propagation gives:
$$\frac{\sigma(M_{\text{eff}})}{M_{\text{eff}}} \approx \sqrt{\left(\frac{\sigma_Q}{\big|\frac{dQ}{d\ln C}\big|}\right)^2 + \left(\frac{\sigma_C}{C}\right)^2}$$
**Critical consequence**: Even when raw accuracy noise $\sigma_Q$ is small (e.g. $0.2\%$ on ImageNet/CIFAR), if the scaling slope $|dQ/d\ln C|$ is gentle (e.g. $0.02$ per e-fold of compute), the **irreducible experimental noise floor on $M_{\text{eff}}$ is $0.2\% / 0.02 = 10\%$**, plus any FLOP-accounting convention spread $\sigma_C/C$ ($\sim 10\%\text{–}30\%$ between $6ND$ and exact attention/embedding accounting).

We therefore **must** measure $\sigma_Q$, $|dQ/d\ln C|$, and $\sigma_C/C$ directly from raw multi-seed/multi-fold datasets (`audit_data.py`) and evaluate Goal E ($\le 1\%$) separately on:
1. Raw test loss / error / accuracy metrics, AND
2. Dimensionless $M_{\text{eff}}$ / $M_{\text{sample}}$ efficiency multipliers.

## 4. Causal & Statistical Identification Strategy

| Method | What It Identifies | Key Assumption | Failure Mode / Unidentifiable Bias |
|---|---|---|---|
| **Exact Matched Comparisons** (NB201, controlled paper tables) | Architecture effect within fixed dataset, optimizer, seed & epochs | Equal HPO optimality across compared architectures | Author-favored tuning budget on proposed method |
| **Hierarchical Mixed-Effects / Fixed-Effects** | Within-dataset, within-paper structural slopes $(\beta_\Phi)$ | Additive log-scale separation + no unmeasured interaction with recipe | Dataset×architecture interaction shifts slopes across modalities |
| **Quantile / Stochastic Frontier** | Upper efficiency envelope (suppressing failed/under-tuned runs) | Extreme runs reflect near-optimal tuning rather than lucky seeds | Overfitting to outlier seeds or data leakage |
| **Variance Decomposition (ANOVA / ICC)** | Fraction of variance from architecture vs dataset vs HPO vs seed | Orthogonal or nested random-effects structure | Non-additive confounding between era, scale & team |
| **Measurement-Error Sensitivity** | Attenuation bias from FLOP estimation uncertainty | Classical zero-mean log-FLOP error | Systematic convention bias (e.g. omitting attention FLOPs in long-context models) |

## 5. Strict Leakage & Grouping Protocol
- **Forbidden features (Levels 0–4)**: model name, paper title, author, organization, publication year, dataset name string (in LODO/LOMO), post-training weight statistics, target performance, or optimal hyperparameters selected on target test results.
- **In-fold fitting**: reference curves $Q_{\text{ref}}$, scalers, imputers, and conformal residual quantiles are fitted strictly inside each training fold.
- **Validation splits**:
  - **LOPO** (Leave-One-Paper-Out)
  - **LOFO** (Leave-One-Architecture-Family-Out)
  - **LODO** (Leave-One-Dataset-Out)
  - **LOMO** (Leave-One-Modality-Out)
  - **LOEO / Temporal Forecasting** (pre-2017→post-2017, pre-2021→post-2021, Classical→DL & DL→Classical)
  - **Prospective Blind Holdout** (quarantined 2025–2026 PDFs, executed in Cycle 2).
