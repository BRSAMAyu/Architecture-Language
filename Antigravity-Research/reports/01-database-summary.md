# 01 — Global Model & Experiment Database Summary (Cycle 2, v1.0)

*Namespace: `antigravity` | Built independently from immutable primary raw archives, public APIs, extracted primary PDF tables, and local PyTorch MPS controlled experiments. Zero Codex theoretical/analytical files read prior to Cycle 1 & Cycle 2 cryptographic freezes.*

## 1. Headline Totals (Strict Separation of Raw vs Deduplicated vs Effective Sample Size)

| Metric | Value | Notes |
|---|---|---|
| Raw records incl. LCDB fold trials & Epoch AI | **2,227,880** | Includes 1,953,371 LCDB outer×inner CV trials |
| Deduplicated empirical observations (Cycle 1 core) | **342,987** | After LCDB per-`(task, learner, size_train)` aggregation |
| Expanded controlled PDF tables v2 (`paper_controlled_tables_v2.parquet`) | **347 rows** | **9 papers, 65 unique models** (+64 Cycle 2 rows over v1 `283`) |
| Local PyTorch MPS causal lab (`mps_isoflop_results.json`) | **66 runs** | **22 configs × 3 seeds**, exact iso-FLOP synthetic sequence tasks (`213.0s`) |
| Prospective blind holdout (`blind_holdout/`) | **14 PDFs** | Dec-2026 arXiv: `6` eligible arch-vs-baseline scored, `8` out-of-scope |
| Unified modeling panel (`modeling_panel.parquet`) | **158,027 × 83** | 13 regimes, 7 modalities (NDS strat-sampled to 22,406) |
| Deduplicated literature index (`literature_index.parquet`) | **16,621** | Crossref (`10,096`) + arXiv (`6,525`), spanning **1947–2026** |
| Newly downloaded primary PDFs | **30** | Missing paradigms (Diffusion, SSL, Multimodal, Tabular DL, GNN, MoE, SSM/TTT, Audio, RL) |
| Shared-Data manifest (`manifest.csv`) | **252 entries** | **350.1 MB** hashed with SHA-256 (Cycle 2 rebuilt) |
| SQLite unified database (`universal_ice.sqlite`) | **130.2 MB** | 14 normalized tables + `_table_registry` |
| Modalities covered (7) | Audio, Diffusion, Graph, Language, Multimodal, Tabular, Vision | |

## 2. Regime-by-Regime Empirical Inventory & Effective Sample Size ($N_{\text{eff}}$)

| Regime | Rows | Unique Models / Configs | Datasets / Tasks | Modality | Provenance Grade | Conservative $N_{\text{eff}}$ |
|---|---:|---:|---:|---|---|---:|
| **NAS-Bench-201** (`nb201_obs`) | 46,875 | 15,625 DAGs | 3 | Vision | A (raw archive exact) | 1,185 (ICC=0.5) |
| **NDS** (`nds_obs`) | 200,391 | 199,946 | 2 | Vision | A (raw archive exact) | 1,355 (ICC=0.5) |
| **LCDB 0.1.0** (`lcdb_summary`) | 72,224 (1,953,371 raw) | 20 learners | 248 | Tabular | A (raw acc) / C (est FLOPs) | 4,367 task×learner (215 Kish) |
| **GraphGym** (`graphgym_obs`) | 7,828 | 4,291 configs | 15 | Graph | A (raw archive exact) | 513 (ICC=0.5) |
| **Pythia v1** (`pythia_obs`) | 6,554 | 21 runs | 8 | Language | A (raw checkpoint JSON) | — |
| **TabZilla** (`tabzilla_obs`) | 3,281 | 22 learners | 176 | Tabular | B (Bokeh 3.2 CDS exact) | 3,281 task×alg |
| **TabArena** (`tabarena_obs`) | 2,408 | 19 methods | 193 | Tabular | A (golden CSV) | — |
| **timm ImageNet** (`timm_imagenet_obs`) | 1,556 | 1,266 | 1 (+ OOD suites) | Vision | B (1,556/1,556 GMACs matched) | — |
| **OpenCLIP Scaling** (`openclip_scaling_obs`) | 1,312 | 5 archs | 41 | Multimodal | A (raw CSV exact) | 205 arch×ds |
| **Paper Controlled Tables** (`paper_controlled_tables`) | 283 | 47 | 26 | Language/Diffusion/Tabular/Audio | B (PDF table exact) | 71 model×scale |
| **Chinchilla SVG** (`chinchilla_obs`) | 245 | — | 1 | Language | C (SVG approx) | — |
| **OLMo Ladder** (`olmo_ladder_obs`) | 30 | 30 runs (incl. 5 reruns) | 1 | Language | A (raw ladder CSV) | — |
| **Epoch AI Models** (`epoch_models_obs`) | 3,746 | 3,746 | Multi | Multi | C (1,432 w/ FLOPs; 2,390 w/ params) | — |

Complementary metadata contributed to Shared-Data:
- **OpenML-CC18 meta-features** (`openml_cc18_tasks.parquet`): 72 datasets × 110 pre-training statistical descriptors.
- **TabZilla PyMFE meta-features** (`tabzilla_metafeatures.parquet`): 1,830 rows × 18 key descriptors.

## 3. Controlled PDF Tables (`paper_controlled_tables_v2.parquet` — 347 Rows, 9 Papers, 65 Unique Models)
**Cycle 1 v1 (`283` rows, `5` papers):**
- **FT-Transformer (`arxiv:2106.11959`)**: **137 rows** across 13 tabular models (DL + XGBoost/CatBoost) × 11 datasets (Tables 1–2 & 4, pp.6–8).
- **Titans (`arxiv:2501.00663`)**: **117 rows** across 15 sequence/hybrid architectures at 3 matched budgets (Table 1, p.13).
- **SiT (`arxiv:2401.08740`)**: **12 rows** & **DiT (`arxiv:2212.09748`)**: **7 rows** (ImageNet 256×256 FID-50K; combined `19` rows).
- **Conformer (`arxiv:2005.08100`)**: **10 rows** (LibriSpeech WER ablations, Table 3, p.4).

**Cycle 2 v2 additions (`+64` rows, `4` new papers — `scripts/extract_cycle2_tables.py`):**
- **Mamba-2 (`arxiv:2405.21060`)**: **33 rows** (Table 1, p.29).
- **GLA (`arxiv:2312.06635`)**: **24 rows** (Table 2, p.7).
- **Switch Transformer (`arxiv:2101.03961`)**: **5 rows** (Table 1, p.9).
- **DeepSeek-V3 (`arxiv:2412.19437`)**: **2 rows** (p.26).

## 3.1 Controlled Local PyTorch MPS Iso-FLOP Causal Lab (`mps_isoflop_results.json`)
- **66 multi-seed runs** (22 configs × 3 seeds `[0, 1, 2]`, Apple MPS backend, `213.0s` wall time):
  - `E0_Ladder` (`5` configs): scaling curve `ln CE = 2.7208 - 0.0547 ln C`.
  - `E1_EBW` (`9` configs): exact iso-FLOP residual sweep (`r_res ∈ {0.0, 0.3, 0.85, 1.0}` across `L ∈ {2, 6, 12}`).
  - `E2_SeqMech` (`5` configs): `Static_TCN`, `Static_RetNet`, `Gated_LinAttn`, `Gated_GRU`, `Hybrid_ConvAttn` vs `Transformer`.
  - `E3_MoE` (`3` configs): `Dense s=1.0`, `MoE 2/4`, `MoE 2/8` iso-active-FLOP comparison.

## 4. Literature Index Coverage (`1947–2026`, `n = 16,621`)
OpenAlex returned HTTP 429 (shared IP daily budget exhausted until 05:15 UTC), so the index was collected cleanly via **Crossref REST API** (`10,096` deduplicated DOI works spanning early cybernetics/perceptrons through modern ML) + **arXiv API** (`6,525` deduplicated papers across SSM/Mamba/RWKV, scaling laws, ViT, MoE, diffusion/flow matching, SSL/JEPA, TTT/ODE, GNN, tabular DL, NAS, RL, multimodal/audio, classical kernels/trees, and neuro-symbolic).

See [fig01_historical_database_coverage.png](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/figures/fig01_historical_database_coverage.png).

## 5. Known Coverage Gaps Logged for Cycle 2
- **NAS-Bench-101** (522 MB TFRecord at GCS, reachable HTTP 200) — deferred to optional Cycle 2 expansion.
- **LCBench** raw JSON learning curves (Figshare `ndownloader` returned 202/403; repo README fetched).
- **Reinforcement Learning / World Models** structured iso-FLOP tables (MuZero & board-game scaling PDFs downloaded; tables pending extraction in Cycle 2).
- **Pre-1980 empirical raw benchmark results** (literature indexed; structured benchmark tables rare before late 1980s).
- **Fine-grained MoE / DeepSeek-V2/V3 / RetNet / GLA** full scaling tables (PDFs downloaded; remaining tables queued for Cycle 2 extraction).
