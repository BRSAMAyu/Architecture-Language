# 02 — Data Quality, Provenance & Observability Noise-Floor Audit (Cycle 2, v1.0)

## 1. Empirical Observability Noise Floors vs. Goal E (1%)

Using our first-order error propagation law:
$$\frac{\sigma(M_{\text{eff}})}{M_{\text{eff}}} \approx \sqrt{\left(\frac{\sigma_Q}{\big|dQ / d\ln C\big|}\right)^2 + \left(\frac{\sigma_C}{C}\right)^2}$$
we measured experimental variability directly from raw repeated runs, CV folds, iso-param-flop duplicates (`results/noise_floor_audit.csv`), and our controlled PyTorch MPS multi-seed lab (`results/mps_isoflop_results.json`):

| Dataset / Regime | Variation Source | Raw Metric | Median CV (%) | P90 CV (%) | Local Slope $\|dQ/d\ln C\|$ | Implied $M_{\text{eff}}$ Floor Median (%) |
|---|---|---|---:|---:|---:|---:|
| **OLMo Ladder 1×C reruns** (`n=5` pairs) | Identical run rerun | `c4_ce_loss` | **0.015%** | **0.020%** | 0.050 | **0.88%** |
| **Antigravity MPS Iso-FLOP Lab** (`n=22×3` seeds) | Controlled multi-seed | `ce_loss` | **0.358%** | **0.779%** | 0.055 (`ln`) | ~6.5% (`E1 L6 r=0.85`: CV `0.159%`, `L6 r=0.0/0.3` collapsed: `0.002%–0.003%`, `Trans 4C`: `0.047%`) |
| **GraphGym GNN multi-seed** | Reported seed std | `val_accuracy` | 2.03% | 14.94% | — | 3.54% (loss CV) |
| **Pythia v1 zero-shot eval** | Finite eval stderr | `zeroshot_acc` | 2.51% | 7.26% | — | — |
| **NDS CIFAR-10 exact reruns** | Random seed rerun | `best_top1_err` | 2.56% | 3.48% | — | **19.88%** |
| **NB201 CIFAR-10** iso-(P,F) | Topology at exact iso-PF | `test_top1_err` | 10.21% | 35.15% | — | **17.43%** |
| **NB201 CIFAR-100** iso-(P,F) | Topology at exact iso-PF | `test_top1_err` | 5.78% | 15.06% | — | **29.76%** |
| **NB201 ImageNet16-120** iso-(P,F) | Topology at exact iso-PF | `test_top1_err` | 5.51% | 7.53% | — | **66.83%** |
| **LCDB 0.1.0 outer×inner CV** | Subsampling CV folds | `test_err_rate` | 10.55% | 37.30% | — | **100.49%** |
| **NDS CIFAR-10 `lr-wd` HPO sweep** | HPO recipe + arch bin | `best_top1_err` | **118.90%** | **132.73%** | — | **1,170.16%** |

### Key OLMo Exact Rerun Pairs (Cleanest Observability Regime)
- `190M-1xC`: `3.6010` vs `3.5999` (`|Δ| = 0.00105`, `0.029%`)
- `370M-1xC`: `3.3943` vs `3.3948` (`|Δ| = 0.00059`, `0.017%`)
- `760M-1xC`: `3.2020` vs `3.2011` (`|Δ| = 0.00091`, `0.029%`)
- `1B-1xC`: `3.0631` vs `3.0635` (`|Δ| = 0.015%`)
- `3B-1xC`: `2.8743` vs `2.8737` (`|Δ| = 0.022%`)

**Takeaway**: **7 of 9** public observational regimes exhibit an implied $M_{\text{eff}}$ noise floor far above 1% (17%–1,170%). **Only tightly controlled continuous-loss scaling reruns (OLMo 1×C: `0.015%` loss CV / `0.88%` $M_{\text{eff}}$ floor) sit below 1%.** Our local PyTorch MPS synthetic lab achieves **`0.358%` median seed CV (`0.779%` P90, down to `0.047%` at `Trans_4.0C`)**, clean enough to resolve causal mechanism rankings (`0.01–0.52` nat gaps) at >10σ significance, yet still confirms via the slope-amplification law (`|γ| = 0.0547`) that even `0.36%` CE noise amplifies to **`~6.5%`** in implied $M_{\text{eff}}$!

## 2. LLM FLOP-Accounting Convention Audit (`results/flop_convention_audit.csv`)
Comparing the ubiquitous `6ND` approximation (`6 * N_total * D`) against exact non-embedding + quadratic attention accounting (`6 * N_nonembed * D + 12 * L * T * d * D`) across Pythia (70M–12B), Titans (340M/760M at 4K), and 7B (8K/32K):
- **Median absolute convention discrepancy**: **10.8%**
- **Maximum discrepancy (7B at 32K context)**: **55.7%**

Consequently, any heterogeneous LLM corpus mixing `6ND` papers with exact-FLOP papers carries a systematic compute uncertainty of **~11%–56%**, independent of modeling quality.

See [fig02_observability_noise_floor_vs_1pct.png](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/figures/fig02_observability_noise_floor_vs_1pct.png).

## 3. Source Anomalies & Independent Corrections Logged
1. **NDS `flops` unit is MACs**: NDS JSON files store MACs under the key `'flops'`; multiplied by `2.0` during normalization to standardize to FLOPs.
2. **NDS `ResNet_reruns.json` & `Vanilla_reruns.json` are dicts** (`{'top': [...], 'mid': [...]}`), unlike the other 32 list-shaped JSON files.
3. **NDS `rng1/rng2/rng3` zero-variance artifact**: All 5,000 matched `(space, params_total, compute_fwd_flops)` groups in `ResNet_rng1/2/3` yielded `NaN` std when grouped directly on `(space, params, flops)` — needs deeper inspection in Cycle 2 (likely identical logged values or rounding). `ResNet_reruns` / `Vanilla_reruns` cleanly provided exact seed rerun variance (2.56% CV).
4. **NB201 degenerate cells**: **1,524** cell-dataset rows have test error ≥ 85% (disconnected/zero-op DAGs). Kept explicitly and separately evaluated in non-degenerate (`active_edges >= 4`) anchored checks.
5. **NB201 NASLib pickle lacks per-seed arrays**: `nb201_all.pickle` stores averaged floats per `(arch, dataset)` rather than individual seeds.
6. **LCDB 0.1.0 lacks FLOPs**: Records wall-clock `traintime` (hardware-dependent), NOT FLOPs. Raw `size_train` is grade A; analytical complexity FLOP estimates are strictly labeled `C_compute_est`.
7. **Epoch AI missing compute**: **61.8%** of `all_ai_models.csv` rows lack `Training compute (FLOP)` (1,432 of 3,746 populated).
8. **timm GMACs join key**: `results-imagenet.csv` model tags include recipe suffixes (e.g. `.mim_in22k_ft_in1k`) whereas `benchmark-infer-*.csv` uses base names; joining on base name matched **1,556 / 1,556 (100%)** models (with resolution-scaled GMACs flagged when `img_size != infer_img_size`).
9. **TabZilla Bokeh 3.2 HTML decode**: Aggregated 3,281 results reside in `tabzilla-browser.html` using Bokeh 3.2 `array.data` base64 encoding (not `array.bytes`), cleanly decoded in `build_unified_db.py`.
