# 04 — Architecture Representation Framework (v1.0, Cycle 2)

*Supersedes [04-architecture-representation.md](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/mathematical-theory/04-architecture-representation.md) (Cycle 1 v0.1 remains untouched and SHA-256 frozen in `results/cycle1_independent_freeze.json`).*

## 1. Design Principles (Pre-Training Calculability & Invariance)

Every candidate descriptor in $\Phi(A)$ must satisfy:
1. **Strictly pre-training calculable** from architectural equations, graph topology, and planned compute budget (zero post-training weights, loss curves, or benchmark names).
2. **Label-invariant** (invariant to architecture name, authors, venue, or publication year).
3. **Cross-paradigm defined** across classical ML, GNNs, CNNs, ViTs, Transformers, SSMs, MoEs, and Diffusion models.
4. **Parsimonious & non-redundant** — audited via collinearity, era sign-stability (pre-2018 vs post-2018), and LOFO drop-one ablation (`results/variable_audit.csv`).

## 2. Cycle 1 Variable Audit & Pruning Summary (`results/variable_audit.csv`, 53 Candidates)

Out of **53** initial features evaluated on the unified Cycle 1 panel (LOFO baseline MdAPE = `40.81%`), **12** scored `KEEP_CORE`, **13** scored `KEEP_SUPPORT`, and **28** scored `PRUNE_OR_REDUNDANT` (collinearity up to `1.000`, era sign flips, or negative ΔMdAPE when dropped).

| Audit Status | Count | Representative Variables (LOFO ΔMdAPE when dropped) | Key Reason |
|---|---:|---|---|
| **`KEEP_CORE`** | 12 | `log_context_len` (`+4.52 pp`), `task_log_n_features` (`+2.12 pp`), `log_width` (`+0.81 pp`), `task_class_entropy` (`+0.67 pp`), `alpha_aspect` (`+0.55 pp`), `is_kernel_nonparam` (`+0.47 pp`), `log_l_eff` (`+0.43 pp`), `has_normalization` (`+0.31 pp`), `mod_vision` (`+0.26 pp`), `upd_nonparam_instance` (`+0.23 pp`), `gamma_mem` (`+0.13 pp`), `mod_language` (`+0.11 pp`) | Positive unique OOD contribution |
| **`KEEP_SUPPORT`** | 13 | `r_res` (`+0.09 pp`), `align_attn_seq_or_mm` (`+0.05 pp`), `is_additive_partition` (`+0.03 pp`), `rho_share` (`-0.01 pp`), `log_compute_fwd_flops` (`-0.01 pp`), `log_params_active` (`-0.03 pp`) | Theoretically meaningful / regime-specific; several exact duplicates (`r = 1.0`) collapsed |
| **`PRUNE_OR_REDUNDANT`** | 28 | `is_pairwise_attention` (`r=0.995` w/ `gamma_mem`, `-0.13 pp`), `log_state_cap` (`r=0.989`, `-0.31 pp`), `kappa_adapt` (raw pooled `-0.86 pp`, *era sign flip!*), `chi_op` (`-1.14 pp`), `task_minority_ratio` (`-1.69 pp`) | Severe collinearity or Simpson's paradox across regimes |

**Critical scientific nuance on pruning**: Raw pooled `kappa_adapt` and `log_s_act` looked redundant/inverted under *unanchored* cross-modality pooling (Simpson's paradox + Bayes-floor confounding). Once converted to **reference-anchored within-regime deltas** (`SeqMoE_v2`, 155 rows across 5 papers), both became clean, sign-consistent physical signals (`r(Δκ_adapt, ln rel_err) = -0.654`, `r(Δlog10(1/s_act), ln rel_err) = -0.226`) and were retained in Theory v1.0!

## 3. Closed-Form Minimal Representation (Theory v1.0 — 5 Physical Deltas + Alignment)

Given target architecture $A$ and reference baseline $A_{\text{ref}}$ on the same task $\mathcal{T}$, compute:

### (1) Expressive-Credit Bandwidth (`ln EBW`) — Closed-Form Structural Invariant
$$\ln \text{EBW}(L_{\text{eff}}, R_{\text{res}}, f_{\text{comp}}, \alpha_{\text{aspect}}) = \ln\!\big(\epsilon_b + f_{\text{comp}}(1 - R_{\text{res}}^2)\big) - \lambda_g L_{\text{eff}}(1 - R_{\text{res}}) + \beta_L \ln(1 + L_{\text{eff}}) - \lambda_a(\alpha_{\text{aspect}} - \alpha^*)^2$$
- Simultaneously captures **skip-bypass collapse** ($R_{\text{res}} \to 1 \Rightarrow$ active transformation term collapses to $\epsilon_b$) and **plain-network vanishing-gradient collapse** ($R_{\text{res}} \to 0, L_{\text{eff}} \gg 1 \Rightarrow$ linear penalty $-\lambda_g L_{\text{eff}}$).
- Implementation details (`calculator/ice_calculator_v1.py`): $\epsilon_b = 0.05$ is **fixed**, $f_{\text{comp}} = \operatorname{clip}(f_{\text{mix}}, 0.05, 1.0)$, and the aspect-ratio residual is clipped to $\operatorname{clip}(\alpha_{\text{aspect}} - \alpha^*, -6.0, 6.0)$.
- Global fitted Cycle 2 parameters (`results/theory_v1_summary.json`): `ebw_params = [λ_g, β_L, λ_a, α*] = [0.0, -0.3651, 0.0850, 4.4680]`.

### (2) Content-Adaptive Routing (`κ_adapt ∈ [0, 1]`)
Degree to which mixing/aggregation weights depend dynamically on input content (`0.0` static conv/TCN/MLP, `0.35` static decay RetNet, `0.65` gated recurrence GRU, `0.75–0.82` selective SSM/GLA, `0.95` softmax pairwise attention).

### (3) Working-State Retention Ratio (`ln(γ_mem + 0.05)`)
Dimensionless ratio of recurrent/KV working-state capacity to context-width scale (`B_state / (T · d)` bounded/transformed), distinguishing O(1) compressed-state SSMs from full-history KV caches.

### (4) Conditional Sparsity Decoupling (`log10(1 / s_act)`)
Where $s_{\text{act}} = P_{\text{active}} / P_{\text{total}} \in (0, 1]$ measures parameter decoupling per forward token (dense = `0.0`, top-2/8 MoE `s = 0.25` $\Rightarrow$ `0.602`).

### (5) Compute Scale (`log10 C`) & Structural Inductive Alignment (`A_align`)
Budget difference $\Delta \log_{10} C_{\text{train}}$ plus coarse mechanism-to-modality compatibility ($\mathcal{A}_{\text{align}}$).

## 4. Known Missing Dimensions Identified in Cycle 2
The 5-term vector does **not yet encode**:
1. **Arithmetic precision / spike-event discreteness** (explains `Firefly` `2612.36394` blind miss `46.14%`).
2. **Domain-specific physical operator priors** (explains `Mamba-oil` `2612.41051` blind OOD miss `42.72%`).
3. **Training-budget × inductive-bias crossover** ($\kappa_{\text{adapt}}$ flips sign between short-budget MPS E2 `r = +0.926` and large-scale `SeqMoE_v2` `r = -0.654`).
4. **Looping / parameter-tied depth reuse & post-training/data-quality multipliers** (relevant to `Basil 1B` `2612.37545` where 50× smaller compute matched SDAR-1.7B).
