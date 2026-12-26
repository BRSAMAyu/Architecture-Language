# Antigravity Research Log

Chronological execution log for the Universal Intelligence Compute Efficiency research programme.

## 2026-12-26 — Cycle 1 Initialization
- **Action**: Surveyed `Architecture-Language/` directory layout, installed Python libraries, CLI tools, and public API reachability without reading Codex's theoretical/analytical files.
- **Environment notes**:
  - Python 3.13.5; available: `numpy`, `scipy`, `pandas`, `sklearn`, `torch` 2.14.0 (MPS available), `sympy`, `pyarrow`, `matplotlib`, `seaborn`, `pypdf`, `fitz` (PyMuPDF), `pdfplumber`, `requests`, `sqlite3`, `tqdm`, `yaml`, `bs4`, `lxml`. Missing: `statsmodels`, `duckdb`, `openml`.
  - Reachable APIs: OpenAlex (`200`), arXiv (`200`), OpenML REST (`200`), Crossref (`200`), Zenodo (`200`), direct GitHub archive zips (`200`), `raw.githubusercontent.com` (`200`).
  - Blocked/limited: `api.github.com` (`403` rate limit), `huggingface.co` (timeout/`000`), `api.semanticscholar.org` (`429`), `api2.openreview.net` (`403`), Figshare `ndownloader` (`202`/`403`).
- **Existing raw assets detected (read-only)**:
  - `Empirical-Atlas/sources/`: `nb201_all.pickle`, `nds.zip`, 29 primary PDFs.
  - `Structure-Test/sources/`: 17 primary PDFs (some overlapping).
  - `Transfer-Scale/raw/`: `lcdb-0.1.0.tar.gz`, `models.zip`, `bench.zip`, `analyzing-chinchilla.zip`, `olmo.zip`, `llm-benchmark-efficiency.zip`, `robotic-manipulation-compute.zip`, `benchmark-stitching.zip`, `results-imagenet*.csv`, `benchmark-infer-*.csv`, `model_metadata-in1k.csv`, proceedings bibliographies.
- **Independence firewall active**: Only primary raw archives/CSVs/PDFs and manifests are accessed in Cycle 1.
- **Next step**: Collect complementary OpenAlex 1943–2026 literature index, complementary benchmark repos (TabZilla, Pythia, LCBench, GraphGym, TabRepo, MLPerf v4.0, OpenML-CC18, OpenCLIP check), missing paradigm arXiv PDFs, quarantined 2025–2026 blind-holdout PDFs, and controlled PDF tables.

## 2026-12-26 — Cycle 1 Complete & Independently Frozen
- **Data collected & unified**:
  - Literature index: `16,621` deduplicated papers (`1947–2026`, Crossref `10,096` + arXiv `6,525`; fallback after OpenAlex HTTP 429).
  - Primary PDFs: `30` new landmark PDFs downloaded + text extracted; `14` Dec-2026 arXiv PDFs quarantined unread for Cycle 2 Prospective Blind Test.
  - Controlled PDF tables extracted (`paper_controlled_tables.parquet`): `283` exact rows from Titans (`117`), DiT/SiT (`19`), FT-Transformer (`137`), Conformer (`10`).
  - Complementary benchmarks: OpenCLIP Scaling (`1,312`), GraphGym GNN (`7,828`), TabZilla (`3,281` decoded from Bokeh 3.2 HTML + PyMFE), TabArena (`2,408`), Pythia v1 (`6,554`), OpenML-CC18 meta-features (`72 × 110`).
  - Core raw archives independently parsed: NB201 (`46,875`), NDS (`200,391`), LCDB 0.1.0 (`1,953,371` raw trials → `72,224` summary + `285,982` fold noise), timm (`1,556`, 100% GMACs base-name matched), Chinchilla (`245`), OLMo (`30` incl. 5 exact reruns), Epoch AI (`3,746`).
  - Unified DB: `universal_ice.sqlite` (`130.2 MB`), `modeling_panel.parquet` (`158,027 × 83`), Shared-Data manifest (`251` entries, `350.0 MB`).
- **Key findings (pre-Codex freeze)**:
  - **H1 FALSIFIED** (universal task-blind 1% law fails: LOMO L0 `93.30%`, LOFO L0 `60.82%`).
  - **H2 SUPPORTED** (inductive alignment drops Unified LOFO `60.82% → 40.68%`, `33.1%` rel).
  - **H3 PARTIALLY_SUPPORTED** (NB201 `r(n_conv3, log_err) = -0.528`, `r(r_res, log_err) = +0.469` — inverted-U skip-collapse discovery).
  - **H4 SUPPORTED** (Titans `r(kappa_adapt, loss) = -0.480`, `r(gamma_mem, loss) = -0.322`; raw LOFO `1.61%`, anchored **`1.24%`** with `47.2%` ≤1% and `100%` ≤10%).
  - **H5 PARTIALLY_SUPPORTED** (LCDB `r(log_s_act, log_err) = +0.047`; MoE tables queued for Cycle 2).
  - **H6 SUPPORTED** (7/9 empirical regimes exceed 1% $M_{\text{eff}}$ noise floor; LLM FLOP convention spread median `10.8%`, max `55.7%`; OLMo 1×C reruns = `0.015%` loss CV / `0.88%` $M_{\text{eff}}$ floor).
- **Artifacts frozen**: `results/cycle1_independent_freeze.json` (15 SHA-256 locked artifacts; `codex_theory_files_read: false`).
- **Next step**: Hand back to planning model for Cycle 2 (Theory v1.0, MoE/RL extraction, local PyTorch MPS controlled experiments, Prospective Blind Test on 14 sealed PDFs, Section 13 Cross-Validation vs Codex, final Chinese manual).

## 2026-12-26 — Cycle 2 Complete, Independently Frozen, Blind-Scored & Cross-Examined vs. Codex
- **Data expanded**:
  - `paper_controlled_tables_v2.parquet`: **`347` rows** (`9` papers, `65` unique models; `+64` rows from Mamba-2 `33`, GLA `24`, Switch Transformer `5`, DeepSeek-V3 `2`).
  - Local PyTorch MPS causal lab (`experiments/mps_isoflop_lab.py`): **`66` runs** (`22` configs × `3` seeds, `213.0s`, median seed CV **`0.358%`**, P90 **`0.779%`**).
- **Theory v1.0 & Calculator v1.0** (`results/calculator_model_v1.0.json`, `calculator/ice_calculator_v1.py`):
  - Closed-form 5-Term EBW reference-anchored law; exact physical identity `f(A,A) = 1.0`.
  - `SeqMoE_v2` (`155` rows, `5` papers): Simpson's paradox resolved (`r(Δκ_adapt, ln rel_err) = -0.654`, `r(Δln γ_mem) = -0.569`, `r(Δlog10(1/s_act)) = -0.226`); **LOPO `4.25%`**, **LOFO `3.14%`** (beat HGB on LOPO `4.54%`).
  - `NB201 LODO`: `57.68%` → **`9.40%`**; `OpenCLIP LOFO`: `36.12%` → **`15.56%`** (beat HGB `27.08%`); `LCDB LODO`: `42.47%` → **`21.63%`** (beat HGB `21.79%`); `Unified Anchored LOMO`: `99.52%` → **`26.50%`** (`R²_log = -0.328`, beat HGB `28.02%`).
  - Tail caveat: `V1_NDS_LOFO` P90 exploded to `1,142.6%` (`R²_log = -8.761`) from unbounded aspect-ratio extrapolation.
- **Causal MPS Iso-FLOP findings**:
  - **E1_EBW** inverted-U confirmed causally (`L=6`: `r=0.0` `4.1596`, `r=0.3` `4.1595`, **`r=0.85` `3.6407`**, `r=1.0` `3.9650`; `L=12`: `4.1604 → 3.8437 → 4.1001`).
  - **E2_SeqMech** short-budget reversal: `Static_TCN` (`3.4852`, `2.22×`) > `Static_RetNet` (`3.5647`, `1.48×`) > `Gated_LinAttn` (`3.5771`) > `Gated_GRU` (`3.5881`) > `Transformer` (`3.6119`) ≈ `Hybrid_ConvAttn` (`3.6147`); `r(κ, CE) = +0.926`.
  - **E3_MoE** iso-active-FLOPs: `Dense s=1.0` (`3.6119`, `1.16×`) vs `MoE 2/4` (`3.6142`, `1.06×`) vs **`MoE 2/8` (`3.5786`, `1.27×`)**.
- **Prospective Blind Test (14 quarantined Dec-2026 PDFs)**:
  - Pre-results SHA-256 locked (`d0623ceb0b780b27...`), `codex_theory_files_read: false`, `blind_results_unsealed: false` at freeze time (`results/cycle2_v1_independent_freeze.json`).
  - Scored `6` eligible (`8` out-of-scope, abstain rate `57.1%` out of 14): **MdAPE `12.55%`**, **MAPE `19.68%`**, `≤1%=0%`, `≤5%=33.3%`, `≤10%=50.0%`, **PI90 coverage `83.3%` (5/6)**, Dir acc `33.3%`.
  - Mainstream Language/SSM hits: `2612.39043` SERESA (`1.92%`), `2612.40371` FloMoT (`2.23%`), `2612.37545` Basil 1B (`6.30%`, 50× compute confounding!). Misses: `2612.38631` ConvT3 (`18.79%`), `2612.41051` Mamba-oil (`42.72%`, correctly flagged `OUT_OF_DOMAIN_HIGH_RISK`, `d=9.14`), `2612.36394` Firefly spiking SSM (`46.14%`, outside PI90).
- **Section 13 Cross-Examination with Codex (read-only)**:
  - Written strictly after both cryptographic freezes: `collaboration/CROSS-VALIDATION.md` & `collaboration/DISAGREEMENTS.md`.
  - Key convergence: no task-blind universal 1% compute-multiplier law; slope-amplification bound; `6ND` discrepancy; training-recipe dominance; ranking reversals. Key divergence: `S` vs `(κ_adapt, γ_mem)`, error-ratio vs `R_{A,B}` primary target, EBW vs path sum `U`.
- **Deliverables updated/versioned**:
  - New versioned docs preserving frozen Cycle 1 hashes: `methodology/03-evaluation-methodology-v1.0.md`, `mathematical-theory/04-architecture-representation-v1.0.md`, `rejected-hypotheses/09-failure-counterexample-atlas-v1.0.md`.
  - Updated: `reports/01-database-summary.md`, `reports/02-data-quality-audit.md`, `research-state.json`, `collaboration/{DATA-CONTRIBUTIONS,INDEPENDENT-FINDINGS,HANDOFF}.md`, plus `reports/{05-v1.0,06,08-v1.0,10-zh}.md` and `figures/fig06–fig08.png`.
- **Goal E status**: **NOT achieved** (no universal 1% `M_eff` prediction law exists under current observables/theory). Next high-value action: controlled cross-budget × synthetic-task-structure grid to identify `g_align(Φ(A), Ψ(D))` and clip EBW extrapolation tails in Calculator v1.1.

## 2026-12-26 — Cycle 3 Complete: 1950–2026-12-25 Training-FLOP Alignment, 5 Primitives Law, Mechanism Audit & GPU Calibration Blueprint
- **Corpus expanded & cleaned** (`unified_1950_2026_obs.parquet`, `classic_mechanism_tables.parquet`):
  - Downloaded `ho2024_lm_algorithmic_progress.csv` (`157,833 B`, `408` rows, `2012–2023`).
  - Extracted **`123`** verbatim PDF-verified classic/controlled rows (LeCun 1998 Fig.9 visually read, ResNet, Vaswani T2/T3 MHA/PosEmb, Hernandez 2020, ConvNeXt Fig.2, ViT T2, Fine-Grained MoE `2402.07871` Eq.9/T2, Mamba T3, Griffin T1).
  - Consolidated 10 strictly from-scratch training-FLOP tracks: **`71,644` dedup rows** (**`68,549` w/ train FLOPs**, `2,940` lazy k-NN cleanly excluded), **`2,483` unique models**, **`334` benchmarks**, **`47` arch families**, spanning **`1950` → `2026-12-25`**. Fixed 6 regex substring collisions (`Amoeba≠MoE`, `eval≠EVA`, `GLaM≠GLA`, `ResMLP/gMLP≠1986 MLP`, `FT-T≠MLP`, `DiT/ADM/Conformer` separated).
- **Random-Effects Bridge Network Meta-Analysis (`run_unified_bridge_alignment.py`)**:
  - **`44/44` families naturally connected** to `Linear (1958 = 1×)` via `553` edges (`I² = 85.2%`, `τ = 3.23×`).
  - **Cycle-closure consistency (`495` triangles)**: median **`0.095 dec (1.24×)`**, `65.5% ≤ 2×`; Vision **`0.000 dec`**, Language **`0.125 dec`**, Tabular **`0.385 dec`**.
  - **LOBO median shift**: **`0.011 dec`** (top leverage bridges: `ImageNet-1K_Historic` `0.791`, `MNIST` `0.662`, `PTB` `0.615`).
  - **Doubling times**: Global `1950–2026` **`4.40 yr`** (`R²=0.454`); `1950–1998` `20.3 yr`; `2012–2017` **`6.0 mo`** (`R²=0.624`); `2017–2026` **`22.6 mo`** (`R²=0.275`); ImageNet direct **`14.1 mo`** (Hernandez **`16.1 mo`**, `R²=0.968`); Language `2012–2026` **`12.9 mo`** (`R²=0.594`).
  - **GPU calibration blueprint**: `12` anchors × `3` shared benchmarks × `3` seeds = **`12.0 A100-hrs ($18–$36)`** → **`−63.0%`** global median SE (`0.346 → 0.128 dec`; anchors `95% CI: 4.47× → 1.62×`).
- **5-Primitive Law & Strict Temporal Generalization (`analyze_computational_primitives.py`)**:
  - Unified with `架构元语-v0.2` (zero model names, zero years, zero modality biases): `R² = 0.823` (`LOFO = 0.658`, `ρ = 0.852`); clean 42-fam **`R² = 0.869`** (`LOFO = 0.713`, `ρ = 0.879`); all VIF `< 3.8`. Dominant primitive: `phi_share` (`β = +0.777`, `uniq ΔR² = +0.313`).
  - Strict Pre-2016 (`n=13`) → Unseen 2017–2026 (`n=31`): **Spearman `ρ = 0.709` (`p=8.07e-6`)**, **all-pairs directional acc `76.2%` (`343/450`)**, **`7/10`** landmark transitions correct.
  - Variance decomposition (`n=2,503`): 5 Primitives **`40.9%`**, Arch-Residual **`2.7%`**, Within-Family Recipe/Scale/Tricks **`56.3%`** ⇒ 5 primitives capture **`93.7%`** of between-architecture variance!
- **Controlled Mechanism Value Audit (`audit_mechanisms_and_myths.py`, 32 audits)**:
  - Quantified `2D Conv Sharing` `490.7×`, `Deferred-Merge Attention` `20.9×–83.8×`, `Fine-Grained MoE` `18.8×–24.2×`, `Switch MoE` `3.31×` (direct zero-slope match), `Residual Highway` `5.36×` / MPS E1 `11.42×` (vs 18L `1.03×`), `Titans / GDN-H2` `4.98× / 4.89×` (empirical WikiText slope `0.34 ln/dec`), `LSTM vs RNN` `4.65×`, `Mamba vs Pythia-6.9B` `3.97×`, `MHA h=8 vs h=1` `2.14×` (vs `h=32` `0.83×`), vs `ReLU→GELU` `1.00×`, `Pos-Emb` `1.00×`, `Patchify` `1.09×`, `FT-Trans vs GBDT` `0.89×`, `NB201 micro-NAS` FLOP-adj `11.29×` (<<0.1× incl. search), `NDS lr-wd` HPO illusion `12.7×`.
- **New deliverables**: `fig09`–`fig12` (visually audited via image inspection), `reports/11-1950-2026-aligned-training-efficiency-evolution-zh.md`, `reports/12-computational-primitives-and-mechanism-audit-zh.md`, `scripts/test_cycle3_alignment.py`.

## 2026-12-26 — Cycle 4 Complete (All Non-GPU Work): Verbatim PDF Database, True Graph Primitives & v0.2 Strict Audit
- **Server status**: SeetaCloud 2× RTX 4090 kept **STRICTLY PAUSED** (zero SSH, zero GPU training executed).
- **Master PDF catalog & 29-paper verbatim extraction**:
  - `pdf_corpus_catalog.{parquet,csv}`: `97` non-blind PDFs scanned → **`93` unique SHA-256** (`4` exact duplicates logged, `1` scanned `adaline.pdf`, **`47/93`** extracted: `29` frontier v4, `9` v2, `9` classic).
  - `frontier_2017_2026_pdf_tables.parquet`: **`372 / 372 (100.0%)` PyMuPDF verbatim-verified** across `29` papers (2014–2026, incl. `9× 2026` frontier papers, `12× 2024–2025`, `8× 2014–2023`), `0` page offsets, raw table grades `A:217 / B:112 / C:24 / D:19`.
- **Unified corpus v0.2 & regex hygiene (`build_aligned_historical_corpus.py`)**:
  - Upgraded `unified_1950_2026_obs.parquet`: **`72,016` dedup rows** (`68,866` w/ train FLOPs & `Ref-Ops v0.2`), **`2,851` models**, **`390` benchmarks**, **`59` families**, `1950–2026-12-25`, Codex §7.1 grades `A:6,497 / B:61,102 / C:1,267 / D:3,150`.
  - Fixed critical regex collisions caught in review: `eva` vs `eval` (which had routed 2013/2015 PTB Language models into `ViT`!), Language `DARTS`/`ENAS` (`CNN_NAS → LSTM_Seq2Seq`), Language `genCNN`/`TrellisNet`/`TaLK` (`CNN_LeNet → CNN_Seq`), and `NesT-B` (`Transformer → Vision_Transformer`).
  - Legacy family priors explicitly tagged `primitive_source="expert_prior_family_table"`.
- **Codex `v0.1` §7.2 remediations & honest audit findings**:
  - **4-cell cross-domain audit (`run_v02_alignment_and_audits.py`)**: `9` tests (`7` unique pairs), median $|\delta|=\mathbf{3.40\times}$ (`0.531 dec`), P90 `11.29×`, sign reversal **`11.1%`**, `2×` pass **`22.2%`**.
  - **Strict leak-free `<=2016 → >=2017` forecast** (`run_bridge_on_subset`, zero post-2017 rows in fit, zero `ViT` leak): `n_train=14` (`2,755` edges), `n_test=41` (`705` post-only edges); vs post-only bridge **`ρ=0.118 (p=0.463, dir=53.9%, rmse_c=0.910 dec)`**, vs full ref **`ρ=0.147 (p=0.358, dir=54.8%)`** — exposing **`+0.561 ρ / +21.5 pp`** combined inflation in old Cycle 3 (`ρ=0.709, 76.2%`)!
  - **Mechanism audit v0.2 (`audit_mechanisms_v02.py`)**: `24` rows split strictly into `12` `A_direct_iso_capability` + `12` `C_slope_scenario` (MHA `h=8 vs h=1` fixed to direct `-0.1046 bit/tok` vs scenario `2.14× [1.46×..4.56×]`).
  - **True computation-graph primitive extractor (`graph_primitive_extractor.py`)**: `19` PyTorch topologies (CPU pre-training trace, zero lookup tables, zero name inspection), **`7/7` checks passed** (`rename_invariance_max_abs_diff = 0.0`).
- **Deliverables**: `methodology/metric-spec-v0.2-proposal-zh.md`, `reports/13-2017-2026-frontier-pdf-audit-and-v02-alignment-zh.md`, `fig09_v4`, `fig13`, `fig14`, `fig15` (`220 DPI`, 0 warnings), `scripts/test_v02_database_and_graph.py`, updated SQLite DB & SHA-256 manifest.
- **Next action**: Await user review and freeze approval of `v0.2` specification and `Server-8h v0.2` pre-launch package before unpausing the 2× RTX 4090 server.

## 2026-12-26 — Server-8h v0.2 (Codex-Based Revised Plan & Pre-Launch Package Complete, Zero GPU Used)
- **Scope**: Strictly read-only on Codex `Server-8h/`; built self-contained executable package under `Antigravity-Research/experiments/server_8h_v02/` implementing all 6 revisions.
- **Key upgrades**:
  1. Raised `V/VP` cap `3e14 → 1.2e15` FLOPs; front-loaded `A0_LR` (`16` runs at `3e-4, 3e-3`, reusing `1e-3`).
  2. Upgraded `W` to `WikiText-103` `T=512` (`W512`, `cap_F=4e14`) + retained `W128` (`12` runs) for context-length reversal.
  3. Built **3 orthogonal exact-Bayes worlds** (`worlds_v02.py`): `S_loc`, `S_het` (CNN-sharing reversal), `S_mem` (`L=128, V=48`, 256-rule KV retrieval).
  4. Added `41 AttnRes-TF`; promoted `27 Gated-DeltaNet`, `29 SSM-Attention`, `41 AttnRes-TF` to `B1` (`24` runs); demoted `19 Adaptive-depth` to `C1`.
  5. Bimodal barrier-free scheduler (`plan_v02.py`): `176/176` primary GPU runs (`331/331` total) in `344.53/344.73 min` (`1.25×` margin, `4×` micro-concurrency), plus `B3 W_Med` (`12` runs, `9.37M–21.68M` params).
  6. Chunked zstd Parquet `archive_v02.sql` + `archive_store_v02.py` + `models_v02.py` + `flop_accounting_v02.py` + `prepare_datasets.py` + `runner_v02.py`.
- **Offline verification**: **`33/33` FLOP reconciliation gates passed** (`32` at `0.000%`, `AttnRes-TF` at `0.267%`; fixed CPU unfused RNN double-count via pre/post dispatch-delta hook), `LOCAL SMOKE` `12` runs / `248` blobs / `0` FK errors, exact param-weighted storage **`31.87 GB` (`39.84 GB` w/ +25% headroom)**, pause/resume exact equivalence, strictly read-only rescore (`DB SHA-256` unchanged).

## 2026-12-26 (Cycle 5 — Server-8h v0.2 Dual RTX 4090 8h Campaign Synthesis)
- **Scale & status**: `816` sealed GPU (`809` unique after deduplicating `7` cross-wave overlaps) + `252` CPU classic = **`1,068` sealed records** (`0` queue failures; `4` historical BF16 MoE crashes archived; `1` final run `W5B-W2048-48` running safely on GPU 1 with `11.41 GiB` free disk). `13` independent Codex 6.3 Astra audits completed (Iteration 14 hit workspace out-of-credits).
- **Retractions**: Permanently retracted `W2B/W3A/W4A` "64-bit KV binding" (`0/248` passed 4-way counterfactual audit; exploited `BoV*` shortcut). Documented `29/49` `MEM_TASKS` `n_layers=2` instantiation (`[SSM,SSM]+pos`, `0` Attn), `SlowDecay` FP32 `cumsum/diff` delta on `47/49/50` (vs pure init-only `48 GDN-SD`), `W4A K=1 LSTM` `0.02965b` BF16 re-eval diff, and `W4C WN` zero-repetition corpus-size null-control caveat.
- **Breakthroughs**: `W5A` zero-shortcut bijective KV (`164/164` audited): **`27/164` genuine passes** (`48 GDN-SD` **`13/16`** incl. `bij16 1/4`; `47 Mamba-2-SD` `8/16`; `49 SSM-2L-SD*` `5/16`; `44 TF-2L-RoPE` `1/16`; all others `0/100`). `W5B` exact-budget `W512` real-language control: `SlowDecay` hurts `16→47` (`+0.0453/+0.0996 bit/B`) and `29→49` (`+0.0520/+0.1301 bit/B`), whereas **Delta-rule `27→48 GDN-SD` slightly improves (`-0.0187/-0.0082 bit/B`)**. `46 Modern-MoE` set `W_Med` record **`1.7308 bit/B`** (`2.00e15 F`, `lr=1.5e-3`).
- **Zero-lookup structural law (`56` topologies, `rename_diff = 0.00e+00`)**: `W512 @ 1.98e14 F` LOFO `L0_pure_graph_ratios` RMSE `0.1776`, med `4.78%`, `ρ = +0.6962`, `PairAcc = 75.7%` (vs `B1_params` `ρ = -0.757`). `phi_depth`: `ρ = -0.7321 (p=0.0008)` all `W512`, **`ρ = -0.6992 (p=0.0078)` strictly within `Transformer`**, **`ρ = -0.6930 (p=0.0263)` on `Vision V`** (counterexample: `41 AttnRes-TF`). Goal E `1%` **NOT met**: `GoalE_C_W512_2.20bit_LOFO` med **`33.87%`** (`Rand5 30.82%`); seed CV floor `W512` `0.375%` (P90 `1.11%`), `V` `1.868%`; `W512+W2048` LOTO fails due to missing RoPE/pos invariance.
- **Deliverables**: `reports/14-dual-4090-8h-campaign-v02-synthesis-zh.md`, `figures/fig16–fig20` (`220 DPI`, visually inspected), `results/{unified_isoflop_report,unified_efficiency_law_audit,w4a_shortcut_counterfactual_audit,w5a_bijective_counterfactual_audit}.{json,md}`, `archives/wave{2,3,4,5}_complete_snapshot/`.
- **Final 11:56 CST sign-off**: `W5B-W2048-48-1709-lr0p003` (`GDN-SD`) sealed (`steps=4096, stop=exposure_cap, F=3.389e14, end=2.0526 bit/B` vs `27 GDN` `2.0286` at `4.00e14 F`). Campaign **`817/817 GPU (810 dedup) + 252/252 CPU = 1,069/1,069 (100.0%)`**, `0` failures, `0` active GPU processes (`0%/0%`, `1 MiB/1 MiB`, `11.41 GiB` free disk), `57` law topologies (`rename_diff=0.0`).

## 2026-12-26 — Cycle 6 / Wave 6 Complete (`260/260` GPU, `0` Failed) & Codex Report 14 Reconciliation
- **Server status**: SeetaCloud 2× RTX 4090 **`0% / 0%` idle, `0` active processes, `9.7 GiB` free** on `/root/autodl-tmp` (safe to release).
- **Scale & atomic export**: **`260/260` sealed Wave 6 GPU runs** (`curve_rows=8,540`, `probe_runs=260`), exported atomically via `sqlite3.Connection.backup()` (`export_wave6_atomic.py`, `30 MiB` snapshot, SHA-256 `11/11` verified, `bad=0, miss=0`) + `628` `W6_CPU_UNIVERSAL` + `280` `W6_CPU_DYNAMICS` (`278` ok, `2` expected `W3C tiny-16/29` `d_state=32` drifts) + `192` CPU extra scaling/emergence runs.
- **Independent GitHub private repo**: `BRSAMAyu/Architecture-Language` (`isPrivate: true`, Commit #1 `435d1fe`, `1,301` files / `311.78 MB` uncompressed, `.git` `184 MB`, isolated from parent `CGI asset`).
- **Counterfactual audits (`104/104` CUDA)**:
  - `S_mem_bij{4,8,16}` (`51..54`): **`13/48`** strict joint passes (`bij4`: `52=4/4 [Qflip=1.000]`, `51=3/4`, `53=2/4`, `54=0/4`; `bij8`: `51=3/4`, `52=1/4`; `bij16`: `0/16`, `48 GDN-SD` remains sole `1/4`).
  - `S_hier_d3` (`14` models): strict final-NLL gate **`1/56`** (`MLP 1/4`, due to 32-epoch logit sharpening over `5%` Bayes noise); 3-way active-coord sensitivity gate (`minAct >= 0.50 bit`, `maxIrrel <= 0.05 bit`) **`15/56`** (`MLP 4/4 [+6.82b]`, `ConvNeXt 4/4 [+7.32b]`, `MLP-Mixer 4/4 [+7.20b]`, `LSTM 2/4`, `Mamba-2-SD 1/4`; ALL causal Transformers/Hybrids/GDN-SD/ResNet20 = `0/4`).
- **Flagship Wave 6 results**:
  - `W6B` Frontier Chinchilla (`2.00e15 F`): `med` **`52 GDN-MoE-Hybrid = 1.7092`** (`sd=0.0010, n=2`) > `46 Modern-MoE (1.7308)` > `51 GDN-Attn-Hybrid (1.7543)` > `48 GDN-SD (1.8059)`; `large` **`52 = 1.8110` & `48 GDN-SD = 1.8130` & `51 = 1.8327`** beat **`46 Modern-MoE (1.9702)` by `0.138–0.159 bit/B`** (`11 LSTM`: `med 1.6669 / large 1.7766`).
  - `W2048` (`4.00e14 F`, raised `exp_cap=134.2M`): **`52 = 1.9231`** > `14 TCN (1.9454)` > `51 = 1.9828` > `48 = 2.0225` > `46 = 2.1639` > `45 = 2.2210` > `53 = 2.2302` > `54 = 2.3143`.
  - `W6C` Repetition Tax (strictly `lr=0.001` & endpoint-F matched, `0.0000` rebound): `2×` tax `≈0` (`-0.0050 ~ +0.0088`); `8×` tax shows **MoE pays `+47%–49%` higher tax** (`46 +0.0252 vs 45 +0.0171`, `52 +0.0300 vs 51 +0.0202`), `16 Mamba-2` highest (`+0.0333`, `2.06×` `48 GDN-SD +0.0162`), `54 Looped-Modern-TF` lowest modern (`+0.0131`).
  - `W6_CPU_DYNAMICS` & rich probes: `0/48` fast-decay escape (`ret125 = 0.000 -> 0.000`), bidirectional `48 GDN-SD`, spectral `α -> 2.0` vs `Mamba` Frobenius norm blow-up (`3.48×–5.14×`), `output_eff_rank` sign flip (`V: ρ=+0.714*` vs `VP: ρ=-0.488*`).
- **Hardened Zero-Lookup Law v2 (`86` topologies, `rename_diff = 0.00e+00`, `log(y)`, `clip_z=3.0`)**: Eliminated negative NLL extrapolation; `C5+W6 W512 1.98e14 F (n=21/27)` `family 5.23% (ρ=+0.779)` / `merged_family 8.28% (ρ=+0.247)`; `C5+W6 5.94e13 F (n=27/27)` `17.44%–20.49%`; `C(2.20 bit)` `34.26%–36.34%` (`≤1%=0%`, `1.414×` quantization floor); `S_hier_d3` `v2_full` `merged_family 53.71% → 18.37% (ρ: -0.612 → +0.437)`; `S_mem_bij` `v2_horizon+erase` `RMSE=0.1167, ρ=+0.800`.
- **Deliverables**: `reports/16-cycle6-wave6-empirical-synthesis-and-codex-reconciliation-zh.md`, `reports/17-post-transformer-first-principles-and-nextgen-architecture-blueprint-zh.md`, `figures/fig21–fig25` (`220 DPI`, visually inspected), `results/{wave6_universality_and_dynamics,unified_efficiency_law_v2_audit}.{json,md}`, `results/architecture_pattern_diagnostic_cards.json`, `archives/wave6_complete_snapshot/`.
