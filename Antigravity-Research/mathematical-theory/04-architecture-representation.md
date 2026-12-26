# 04 — First-Principles Architecture Representation Framework $\Phi(A)$ (v0.1)

*Status: Pre-registered before fitting Cycle 1 predictive models. Every variable is computable purely from pre-training equations, computation graph, and allowed level metadata — zero model names, authors, years, or trained weights.*

## Design Principle
Human architecture labels (`Transformer`, `ResNet`, `Mamba`, `XGBoost`, `SVM`, `DiT`) are historical names, not mathematical coordinates. We represent any learning machine $A$ along **five orthogonal first-principles axes**:

$$\Phi(A) = \Big(\underbrace{\Phi_{\text{route}}}_{\text{Axis 1}},\; \underbrace{\Phi_{\text{mem}}}_{\text{Axis 2}},\; \underbrace{\Phi_{\text{alg}}}_{\text{Axis 3}},\; \underbrace{\Phi_{\text{econ}}}_{\text{Axis 4}} \;\Big|\; \underbrace{\Psi(\mathcal{D})}_{\text{Axis 5: L4 only}}\Big)$$

---

## Axis 1 — Information Access & Routing Topology ($\Phi_{\text{route}}$)
1. **Effective Mixing Path Length $d_{\text{mix}}$** (log-transformed $\log_2(1 + d_{\text{mix}})$): minimum number of sequential mixing hops required for an arbitrary input element/feature to influence an arbitrary output element ($d_{\text{mix}} = 1$ for global self-attention, dense MLP, kernel SVM, exact nearest neighbors; $d_{\text{mix}} \approx W/k$ for local CNNs; $d_{\text{mix}} = T$ for causal unrolled RNN/SSM without global skip; $d_{\text{mix}} \approx \text{depth}_{\text{tree}}$ for axis-aligned splits over features).
2. **Content-Adaptive / Dynamic Routing Fraction $\kappa_{\text{adapt}} \in [0, 1]$**: fraction of mixing/selection weights computed as a function of the input data rather than fixed statically at initialization (0 = fixed linear/conv/MLP-Mixer/fixed kernel; 0.3–0.5 = SE/gated-conv/GLU/gated-SSM/decision tree split gating; 0.7–1.0 = softmax attention, dynamic MoE top-$k$ routing, kNN adaptive retrieval, content-dependent state-space transition).
3. **Equivariance & Parameter-Sharing Compression $\rho_{\text{share}}$**:
   $$\rho_{\text{share}} = \log_{10}\!\left(\frac{N_{\text{unrolled}}}{N_{\text{active}}}\right)$$
   Measures how many equivalent unshared dense connections share a single active learned parameter (high for CNNs over spatial grids, RNNs/SSMs over time, GNNs over nodes, weight-tied Transformers; ~0 for unshared dense MLPs, linear models, and tabular lookup tables).

## Axis 2 — Working-State & Memory Geometry ($\Phi_{\text{mem}}$)
4. **Dynamic State Capacity $B_{\text{state}}$** ($\log_{10}(1 + B_{\text{state}})$): effective dimension/slots of dynamic per-example working state maintained across sequence/spatial positions (KV cache $2 L d_{\text{kv}} T$ for full attention; recurrent matrix/vector state $L d_{\text{state}}$ for SSM/RWKV/RetNet/Linear-Attention; $0$ for single-shot non-sequential feedforward/tree models).
5. **Memory-to-Context Ratio $\gamma_{\text{mem}} \in [0, 1]$**:
   $$\gamma_{\text{mem}} = \frac{\log(1 + B_{\text{state}})}{\log(1 + T \cdot d_{\text{model}})}$$
   Captures whether the working state scales linearly with context ($\gamma_{\text{mem}} \to 1$, lossless/non-compressive KV access) or compresses history into fixed-size memory ($\gamma_{\text{mem}} < 1$, lossy finite-state compression).

## Axis 3 — Algebraic & Compositional Structure ($\Phi_{\text{alg}}$)
6. **Effective Compositional Depth $L_{\text{eff}}$** ($\log(1 + L_{\text{eff}})$): expected nonlinear operator compositions along gradient/forward paths between input and output (accounting for DAG skip edges in NB201, residual stages in ResNet/ConvNeXt/ViT, boosting rounds / tree depth in GBDT/RF, and layer count in Transformers/SSMs).
7. **Residual / Highway Transmission Ratio $R_{\text{res}} \in [0, 1]$**: fraction of active forward/gradient paths carrying an identity/additive highway (or boosted additive residual) without passing through destructive multiplicative bottlenecks ($R_{\text{res}} = 0$ for plain VGG/MLP/single tree; high for ResNet, DenseNet, Transformer Pre-LN, GBDT additive boosting).
8. **Operator Interaction Order $\chi_{\text{op}}$**: algebraic interaction degree of the core primitive operator:
   - `1.0`: additive/linear (Linear/Logistic, Naive Bayes, Ridge, Perceptron)
   - `1.5`: axis-aligned piecewise-constant partitioning (Decision Tree, Random Forest, Extra Trees, GBDT)
   - `2.0`: smooth affine + unary nonlinearity / local kernel (MLP, CNN, RBF/Poly SVM, kNN)
   - `2.5`: gated / multiplicative bilinear interaction (GLU, SwiGLU, LSTM/GRU, Gated SSM/Mamba, SE-Net)
   - `3.0`: pairwise relational / tri-linear QKV attention or graph message passing (Transformer, ViT, GAT, GPS, DiT)
   - *Note*: we also encode clean binary indicators for core mathematical primitives (`is_additive_partition`, `is_kernel_nonparam`, `is_multiplicative_gate`, `is_pairwise_attention`, `is_recurrent_state`) so linear models can verify whether the ordinal scalar $\chi_{\text{op}}$ passes invariance/non-redundancy checks.
9. **Width-to-Depth Aspect Ratio $\alpha_{\text{aspect}}$**: $\log(W / \max(L_{\text{eff}}, 1))$ (or effective leaf/feature ratio for trees).

## Axis 4 — Compute Allocation & Sparsity Economics ($\Phi_{\text{econ}}$)
10. **Active Parameter Fraction $s_{\text{act}} = N_{\text{active}} / N_{\text{total}} \in (0, 1]$** ($\log_{10} s_{\text{act}}$): distinguishes dense ($s_{\text{act}} = 1$) from sparse MoE, conditional routing, and single-path trees.
11. **Compute Intensity per Active Parameter $\rho_{\text{comp}}$**:
    $$\rho_{\text{comp}} = \log_{10}\!\left(\frac{\text{FLOPs}_{\text{fwd}}}{2 \cdot \max(N_{\text{active}}, 1)}\right)$$
    Measures reuse of each active parameter per forward pass (high for deep conv/sequence/attention; $\sim 0$ for dense tabular MLP/linear; $< 0$ for lookup/tree routing).
12. **Mixing-vs-Pointwise Compute Share $f_{\text{mix}} = \text{FLOPs}_{\text{mix}} / \text{FLOPs}_{\text{fwd}} \in [0, 1]$**: fraction of compute spent moving/mixing information across tokens/pixels/nodes vs pointwise channel transformation.

## Information Hierarchy (Prediction Levels 0–4)

| Level | Permitted Inputs | Strict Exclusions |
|---|---|---|
| **Level 0** | Scale-free structural ratios only: `log_d_mix`, `kappa_adapt`, `rho_share`, `gamma_mem`, `l_eff_ratio`, `r_res`, `chi_op`, `alpha_aspect`, `log_s_act`, `rho_comp`, `f_mix` | No $N$, no $C$, no $D$, no optimizer, no task features |
| **Level 1** | Level 0 + scale coordinates: `log_params_total`, `log_params_active`, `log_l_eff`, `log_width`, `log_state_cap` | No training algorithm, no compute budget, no task stats |
| **Level 2** | Level 1 + learning-rule/mechanism descriptors: `update_rule_class` (closed-form/greedy-split/SGD-first-order/second-order/nonparam-instance), `is_ensemble`, `has_normalization`, `has_dropout_or_wd_reg` | No target-tuned hyperparams, no compute budget, no task stats |
| **Level 3** | Level 2 + prescribed compute/input budgets: `log_compute_train_flops`, `log_compute_fwd_flops`, `log_train_size`, `log_context_len` | No target dataset stats |
| **Level 4** | Level 3 + pre-training task structural descriptors $\Psi(\mathcal{D})$: modality geometry (`is_spatial_grid`, `is_sequential`, `is_tabular`, `is_graph`, `is_multimodal`, `is_generative`), OpenML task stats (`log_n_features`, `log_dimensionality`, `class_entropy`, `n_classes_log`, `minority_ratio`, `attr_entropy`, `autocorrelation`, `max_mutual_info`, `mean_skewness`, `mean_kurtosis`, `n_samples_total_log`), and explicit alignment interactions ($\rho_{\text{share}} \times \text{is\_spatial}$, $\text{is\_partition} \times \text{is\_tabular}$, $\gamma_{\text{mem}} \times \text{is\_sequential}$) | Never task name ID, never target performance |

## Ten-Criterion Variable Audit Plan
In Step 5 (`run_modeling_and_validation.py`), every variable above is tested on:
1. Pre-training mathematical definability
2. Computability without running target training
3. Standalone correlation / partial explanatory power
4. Collinearity / VIF redundancy check against remaining variables
5. Cross-paradigm coverage (present in $\ge 2$ regimes)
6. Leave-one-out OOD error delta (does dropping it hurt LOFO/LODO/LOMO?)
7. Existence of falsifying counterexamples
8. Derivability from more primitive variables
9. Era stability (does sign flip across pre/post 2017 or pre/post 2021?)
10. Invariance to arbitrary label/permutation renaming (`test_arch_features.py`).
