# Data Attribution & Curation Policy / 数据溯源与分层策略

This repository excludes raw third-party paper PDFs, large binary weights, and bulk serialized archives while preserving normalized summaries, reproducible analysis scripts, and SHA-256 provenance manifests. All upstream datasets remain under their respective original licenses.

---

## 1. Upstream Public Benchmarks & Datasets

| Dataset / Benchmark | Domain | Upstream Source / Citation | License / Terms | How Used in Repo |
|---|---|---|---|---|
| **NAS-Bench-101** | Vision | Google Research (`1902.09635`) | Apache-2.0 | `Neural-Efficiency/` (`423,624` archs, `5.08M` records; raw TFRecord excluded) |
| **NAS-Bench-201 / NASLib** | Vision | Dong & Yang (`2001.00326`) | MIT | `Shared-Data/normalized/antigravity/nb201_obs.parquet` (`46,875` rows) |
| **NDS** | Vision | Radosavovic et al. (`1905.13214`) | MIT | `nds_obs.parquet` (`200,391` rows; MACs standardized `×2.0`) |
| **LCDB 0.1.0** | Tabular | Mohr et al. (`2206.04029`) | BSD-3-Clause | `lcdb_summary.parquet` (`72,224` rows from `1.95M` trials) |
| **GraphGym** | Graph | You et al. (`2011.08843`) | MIT | `graphgym_obs.parquet` (`7,828` rows) |
| **TabZilla** | Tabular | McElfresh et al. (`2305.02997`) | MIT | `tabzilla_obs.parquet` (`3,281` rows) |
| **TabArena** | Tabular | Erickson et al. | Apache-2.0 | `tabarena_obs.parquet` (`2,408` rows) |
| **OpenCLIP Scaling** | Multimodal | Cherti et al. (`2212.07143`) | MIT | `openclip_scaling_obs.parquet` (`1,312` rows) |
| **Epoch AI Models** | Multi | Epoch AI Public Data | CC-BY | `epoch_models_obs.parquet` (`3,746` rows) |
| **Ho et al. (2024)** | Language | Algorithmic Progress (`2403.05812`) | Upstream public | Historical LM progress alignment (`2012–2023`) |
| **Gundlach et al. (C4)** | Language | `Experimental_Progress` (`2511.21622`) | Upstream public | `Design-Evidence/results/C4.parquet` (`51` curves, `9,810` checkpoints) |
| **Chen et al. (FineWeb)** | Language | `scaling-exponents` (`2609.19107`) | Upstream public | `Design-Evidence/`, `Scaling-Mechanisms/`, `External-Reviews/GPT-Scaling-Review/` |
| **OLMo Ladder** | Language | AllenAI `OLMo-ladder` | Apache-2.0 | `olmo_ladder_obs.parquet` & `Scaling-Mechanisms/` |
| **Chinchilla** | Language | Hoffmann et al. (`2203.15556`) | Upstream digitized | `chinchilla_obs.parquet` (`245` rows, Grade C) |
| **Pythia v1** | Language | EleutherAI Pythia (`2304.01373`) | Apache-2.0 | `pythia_obs.parquet` (`6,554` rows) |
| **timm** | Vision | Hugging Face `pytorch-image-models` | Apache-2.0 | `timm_imagenet_obs.parquet` (`1,556` rows) |
| **WikiText-103 / CIFAR-10** | Lang / Vis | Salesforce / Krizhevsky | CC-BY-SA / Public | Controlled dual-4090 server benchmarks (Waves 1–6) |

---

## 2. Four-Tier Repository Curation Policy

| Tier | Contents | Size | Git Status |
|---|---|---:|---|
| **Tier 1 (Core Open Assets)** | All code, tests, calculators, specs, reports (`01–17`), Codex reports/tables (`Neural-Efficiency`, `Unified-Study`, `Design-Evidence`, `Scaling-Mechanisms`, etc.), GPT review package, figures (`fig01–fig25`), normalized Parquets, Wave 1–6 SQLite metadata/curves/probes, SHA-256 manifests | **~346 MB** | **Tracked on GitHub** (all files `< 15 MB`) |
| **Tier 2 (Copyrighted / Raw Third-Party PDFs & Downloads)** | `Shared-Data/raw/`, `Design-Evidence/{raw,pdf}/`, `Scaling-Mechanisms/raw/`, `Empirical-Atlas/sources/`, `Structure-Test/sources/`, `Transfer-Scale/raw/`, `Training-History/raw/`, `sealed_pdfs/` | ~1.3 GiB | Excluded via `.gitignore` (URLs & SHA-256 indexed) |
| **Tier 3 (Rebuildable Local Databases & Archives)** | `universal_ice.sqlite` (`148 MB`), `study.duckdb` (`911 MB`), `design.duckdb` (`46 MB`), `scaling.duckdb` (`18 MB`), `index.sqlite` (`67 MB`), `*.zip`, `*.tar.gz`, `nasbench_full.tfrecord` (`1.9 GiB`) | ~3.6 GiB | Excluded via `.gitignore` (rebuild scripts provided) |
| **Tier 4 (Bulk Raw Binary Weights & Per-Sample Outputs)** | `primary_180_sample_outputs/` (`11 GiB`), `primary_intermediate_weights_offload/` (`4.5 GiB`), `Neural-Efficiency/data/`, `Unified-Study/data/` | ~28.5 GiB | Excluded via `.gitignore` (curves & hashes preserved in Tier 1) |

## 3. Verifying Integrity & Rebuilding Local SQLite

```bash
# Run all 40 Antigravity unit tests (includes Cycle 1 & Cycle 2 SHA-256 freeze checks)
cd Antigravity-Research && python3 -m unittest \
  calculator/test_calculator.py \
  calculator/test_calculator_v1.py \
  scripts/test_arch_features.py \
  scripts/test_cycle3_alignment.py \
  scripts/test_v02_database_and_graph.py \
  scripts/test_graph_primitives_v2.py \
  experiments/server_8h_v02/test_server_8h_v02.py

# Rebuild Antigravity SQLite from Shared-Data/normalized/ (~26 MB)
python3 scripts/sync_v02_sqlite.py
python3 scripts/rebuild_manifest.py
```

If you are an upstream dataset author and notice an attribution error or license concern, please open a GitHub Issue immediately and we will update or remove the affected record promptly.
