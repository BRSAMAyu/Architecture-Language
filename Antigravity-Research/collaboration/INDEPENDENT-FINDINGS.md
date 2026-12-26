# Independent Findings (Cycles 1 & 2 — Frozen Prior to Reading Codex Theory)

All findings below were cryptographically locked before opening Codex's theoretical/analytical files:
- Cycle 1 lock: [cycle1_independent_freeze.json](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/results/cycle1_independent_freeze.json) (`15` artifacts, `codex_theory_files_read: false`)
- Cycle 2 lock: [cycle2_v1_independent_freeze.json](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/results/cycle2_v1_independent_freeze.json) (`6` artifacts, `codex_theory_files_read: false`, `blind_results_unsealed: false`)

## Headline Independent Findings

1. **No universal, task-blind 1% compute-multiplier law exists**:
   - Unanchored Cycle 1 `Unified LOMO` (`99.52%` MdAPE) and even Reference-Anchored Cycle 2 `V1_Unified_Anchored_LOMO` (`26.50%`, `R²_log = -0.328`) fail Goal E decisively.
2. **Slope-Amplification Uncertainty Bound & Observability Audit**:
   - $\sigma(M_{\text{eff}})/M_{\text{eff}} \approx \sqrt{(\sigma(\ln Q)/|\gamma|)^2 + (\sigma(C)/C)^2}$.
   - **7 of 9** public observational regimes exceed a `1%` implied $M_{\text{eff}}$ floor (`17.4%`–`1,170.2%`). Only `OLMo 1×C` exact reruns (`0.015%` loss CV / `0.88%` $M_{\text{eff}}$ floor) sit below `1%`.
   - Real LLM `6ND` vs exact-attention FLOP conventions diverge by **`10.8%` median** and **`55.7%` max** at 32K context.
3. **Reference-Anchored 5-Term EBW Law beats HGB diagnostic ceiling on 4/10 OOD suites**:
   - `SeqMoE_v2 LOPO` (`155` rows, `5` papers): **`4.25%`** MdAPE vs HGB `4.54%` (`94.8%` ≤10%); `LOFO`: **`3.14%`** (HGB `2.26%`).
   - `NB201 LODO`: `57.68%` → **`9.40%`** (HGB `8.82%`).
   - `OpenCLIP LOFO`: `36.12%` → **`15.56%`** vs HGB `27.08%`.
   - `LCDB LODO`: `42.47%` → **`21.63%`** vs HGB `21.79%`.
   - `Unified Anchored LOMO`: `99.52%` → **`26.50%`** vs HGB `28.02%`.
   - Tail caveat: `V1_NDS_LOFO` P90 exploded to `1,142.6%` (`R²_log = -8.761`) from unbounded aspect-ratio extrapolation.
4. **Causal MPS Iso-FLOP Lab (`66` runs, median seed CV `0.358%`)**:
   - **EBW inverted-U confirmed causally**: `L=6` exact iso-FLOP (`2.22e11`): `r_res=0.0` (`4.1596`, collapsed), `r_res=0.3` (`4.1595`, collapsed), **`r_res=0.85` (`3.6407`, `0.99×`)**, `r_res=1.0` bypass (`3.9650`, `0.21×`). Same inverted-U at `L=12` (`4.1604 → 3.8437 → 4.1001`).
   - **Short-budget inductive-bias reversal**: `Static_TCN` (`3.4852`, `2.22×`) > `Static_RetNet` (`3.5647`, `1.48×`) > `Gated_LinAttn` (`3.5771`) > `Gated_GRU` (`3.5881`) > `Transformer` (`3.6119`, `1.16×`) ≈ `Hybrid_ConvAttn` (`3.6147`); `r(κ, CE) = +0.926` (exact opposite sign to `SeqMoE_v2` `r = -0.654`!).
   - **Conditional sparsity (`MoE`)**: `MoE 2/8 s=0.25` (`3.5786`, `1.27×`) outperforms `Dense s=1.0` (`3.6119`, `1.16×`) and `MoE 2/4` (`3.6142`, `1.06×`).
5. **Prospective Blind Test (Dec-2026 arXiv PDFs, `6` eligible / `8` out-of-scope)**:
   - Overall **MdAPE `12.55%`**, **MAPE `19.68%`**, **PI90 coverage `83.3%` (5/6)**, Dir acc `33.3%`.
   - Strong mainstream Language/SSM accuracy: `SERESA` `1.92%`, `FloMoT` `2.23%`, `Basil 1B` `6.30%` (note: `50×` compute gap `2e21` vs `1e23` confounded by looping/synthetic data!).
   - Principled failure boundaries: `ConvT3` `18.79%`, `Mamba-oil` `42.72%` (correctly flagged `OUT_OF_DOMAIN_HIGH_RISK`, `d=9.14`), `Firefly` spiking SSM `46.14%` (outside PI90 — mandates SNN abstention).

For post-freeze comparison against Codex, see [CROSS-VALIDATION.md](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/collaboration/CROSS-VALIDATION.md) and [DISAGREEMENTS.md](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/collaboration/DISAGREEMENTS.md).
