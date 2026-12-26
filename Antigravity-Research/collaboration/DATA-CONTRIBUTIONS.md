# Data Contributions (Antigravity → Shared-Data)

All raw files, normalized Parquet tables, metadata schemas, and SHA-256 manifests contributed by Antigravity live exclusively inside the `antigravity` namespace:
- `Shared-Data/raw/antigravity/`
- `Shared-Data/normalized/antigravity/`
- `Shared-Data/metadata/antigravity/SCHEMA.md`
- `Shared-Data/manifests/antigravity/manifest.csv`

## 1. Normalized Datasets Contributed (`Shared-Data/normalized/antigravity/`)

| File | Rows / Shape | Modality | Provenance & Notes |
|---|---:|---|---|
| `literature_index.parquet` | **16,621** | Multi (`1947–2026`) | Crossref (`10,096`) + arXiv (`6,525`) deduplicated |
| `nb201_obs.parquet` | **46,875** | Vision | `15,625` DAGs × `3` datasets (parsed from NASLib pickle) |
| `nds_obs.parquet` | **200,391** | Vision | `24` spaces, `34` JSON files; MACs standardized `×2.0` to FLOPs |
| `lcdb_summary.parquet` | **72,224** | Tabular | Streamed from `1,953,371` raw trials (`248` tasks × `20` learners) |
| `lcdb_fold_noise.parquet` | **285,982** | Tabular | Outer×inner CV fold variance audit table |
| `lcdb_tasks.parquet` | **248** | Tabular | Task index table |
| `openml_cc18_tasks.parquet` | **72 × 110** | Tabular | Pre-training statistical dataset descriptors |
| `graphgym_obs.parquet` | **7,828** | Graph | `4,291` GNN configs × `15` datasets × `5` design grids |
| `tabzilla_obs.parquet` | **3,281** | Tabular | `22` learners × `176` datasets (decoded from Bokeh 3.2 CDS HTML) |
| `tabzilla_metafeatures.parquet` | **1,830 × 18** | Tabular | PyMFE dataset descriptors |
| `tabarena_obs.parquet` | **2,408** | Tabular | `19` methods × `193` datasets (golden CSV) |
| `timm_imagenet_obs.parquet` | **1,556** | Vision | `1,556/1,556` GMACs base-name joined |
| `openclip_scaling_obs.parquet` | **1,312** | Multimodal | `5` archs × `41` datasets |
| `pythia_obs.parquet` | **6,554** | Language | `21` runs × `8` zero-shot tasks across checkpoints |
| `chinchilla_obs.parquet` | **245** | Language | SVG digitized (`Grade C`) |
| `olmo_ladder_obs.parquet` | **30** | Language | Includes `5` exact `1×C` rerun pairs (`0.015%` loss CV) |
| `epoch_models_obs.parquet` | **3,746** | Multi | `1,432` w/ FLOPs, `2,390` w/ params |
| `paper_controlled_tables.parquet` (v1) | **283** | Lang/Diff/Tab/Audio | Titans (`117`), FT-Trans (`137`), DiT/SiT (`19`), Conformer (`10`) |
| **`paper_controlled_tables_v2.parquet` (v2)** | **347** | Lang/MoE/Diff/Tab/Audio | v1 + **Mamba-2 (`33`), GLA (`24`), Switch (`5`), DeepSeek-V3 (`2`)** — `9` papers, `65` unique models |
| **`classic_mechanism_tables.parquet` (Cycle 3)** | **123** | Vision/Lang/MoE | Verbatim PDF tables: LeCun 1998 Fig.9, ResNet, Vaswani T2/T3, Hernandez 2020, ConvNeXt, ViT, Fine-Grained MoE `2402.07871`, Mamba T3, Griffin T1 |
| **`unified_1950_2026_obs.parquet` (Cycle 4 / v0.2)** | **72,016** | Multi (`1950–2026-12-25`) | `68,866` w/ train FLOPs & `Ref-Ops v0.2` (`cmp025`/`cmp400`), `2,851` models, `390` benchmarks, `59` families, strict `evidence_grade` (`A:6497 / B:61102 / C:1267 / D:3150`), explicit `primitive_source="expert_prior_family_table"` |
| **`pdf_corpus_catalog.parquet` (Cycle 4)** | **93 unique** | Multi (non-blind) | SHA-256 deduplicated catalog of `97` PDFs on disk (`4` exact duplicates logged, `1` scanned `adaline.pdf`, `47/93` extracted) + `literature/pdf_corpus_catalog.csv` |
| **`frontier_2017_2026_pdf_tables.parquet` (Cycle 4)** | **372** | Lang/Vis/Diff/Seq (`2014–2026`) | `29` newly extracted papers (`9× 2026`, `12× 2024–2025`, `8× 2014–2023`); **`372/372 (100.0%)` PyMuPDF verbatim-verified**, `0` page offsets |

## 2. Independent Experimental & Blind-Test Assets (`Antigravity-Research/`)
- **Controlled PyTorch MPS iso-FLOP multi-seed lab**: `results/mps_isoflop_results.{csv,json}` (`66` runs, `22` configs × `3` seeds, median CV `0.358%`).
- **30 newly downloaded missing-paradigm primary PDFs** + extracted text (`Shared-Data/raw/antigravity/papers/`).
- **14 quarantined Dec-2026 arXiv PDFs** + sanitized methods-only text + SHA-256 locked predictions + scored table (`experiments/blind_holdout/`).
- **Unified SQLite DB**: `Antigravity-Research/data/universal_ice.sqlite` (synced with Cycle 4 / v0.2 tables via `scripts/sync_v02_sqlite.py`).
- **Cycle 4 / v0.2 Audit & Graph-Extractor Results (`Antigravity-Research/results/`)**: `graph_primitives_verified.{json,csv}` (19 PyTorch topologies, 7/7 checks), `v02_alignment_audit.json`, `v02_cross_domain_interactions.csv`, `v02_leakfree_temporal_forecast.csv`, `v02_mechanism_audit.{csv,json}`, `v02_paradigm_stats.csv`, `frontier_pdf_extraction_audit.json`, `cycle4_corpus_summary.json`.

## 3. Cycle 5 / Server-8h v0.2 Dual RTX 4090 Grade-A Campaign Assets (`experiments/server_8h_v02/`)
- **Total sealed trajectories**: **`816` GPU (`809` unique after deduplicating `7` overlaps) + `252` CPU classic (`1,068` total; `1` remaining `W5B-W2048-48` running safely on GPU 1 at synthesis time)**.
- **Local verified snapshots (`archives/`)**:
  - `primary_180_metadata/` + SHA-256 verified `primary_180_sample_outputs/` (`11.258 GB`, `8,110/8,110` files)
  - `wave2_complete_snapshot/` (`134/134`), `wave3_complete_snapshot/` (`157/157`, `17 MB`), `wave4_complete_snapshot/` (`167/167`, `18 MB`), `wave5_complete_snapshot/` (`178/179`, `22 MB`)
- **Audit & synthesis outputs (`results/`)**:
  - `w2b_smem_counterfactual_audit.json` (`0/24`), `w3a_smem_counterfactual_audit.json` (`0/96`), `w4a_shortcut_counterfactual_audit.{json,md}` (`0/128`), `w5a_bijective_counterfactual_audit.{json,md}` (`27/164` genuine passes)
  - `chinchilla_lr_manifest_audit.json` (`59` records, `55` unique 5-tuples, verified `manifest.lr`)
  - `unified_isoflop_report.{json,md}` (v2, global dedup `816 → 809`, exact equal-FLOP vs equal-exposure & `W5B` exact-budget pairs)
  - `unified_efficiency_law_audit.{json,md}` (`56` zero-lookup topologies, `rename_diff = 0.0`, `LOFO / LOSO / LOTO`, `Rand5` contrast, within-TF Spearman, Goal E `1%` error budget)
- **Codex 6.3 Astra Live Audits (`live_sync/checkin_*/codex_astra_review.md`)**: `13` completed independent read-only reviews.
- **Report 14 & Figures**: `reports/14-dual-4090-8h-campaign-v02-synthesis-zh.md` + `figures/fig16–fig20` (`220 DPI`).

## 4. Cycle 6 / Wave 6 Complete Assets (`experiments/server_8h_v02/`)
- **Total Wave 6 sealed runs**: **`260/260` GPU (`0` failed, `8,540` curve rows, `260` rich `_probe_summary_v03` telemetry traces)** + **`628` CPU universal** + **`280` CPU dynamics forensics** (`2` expected `W3C tiny-16/29` `d_state=32` drifts) + **`192` CPU extra scaling/emergence**.
- **Atomic WAL-merged snapshot (`archives/wave6_complete_snapshot/`, `30 MiB`, SHA-256 `11/11` verified)**: `archive_w6_gpu{0a,0b,0c,1a,1b,1c}.sqlite`, `wave6_curves.csv`, `wave6_manifests.json`, `wave6_rich_probes.json`, `w6_counterfactual_audit.json` (`48` `S_mem_bij*` + `56` `S_hier_d3`), `w6_cpu_*.json`, `queue_state.json`, `export_manifest.json`.
- **Literature matrices & Blueprints**: `literature/mechanistic_efficiency_literature_matrix.csv` (`32` papers), `literature/post_transformer_frontier_anatomy_2017_2026.csv` (`31` mechanisms).
- **Analysis & Hardened Law v2 (`results/`)**: `wave6_universality_and_dynamics.{json,md}`, `unified_efficiency_law_v2_audit.{json,md}` (`86` topologies, `rename_diff=0.0`), `architecture_pattern_diagnostic_cards.json`.
- **Reports & Figures**: Reports `15`, `16`, `17` + `figures/fig21–fig25` (`220 DPI`, visually audited).
- **Private GitHub Mirror**: `https://github.com/BRSAMAyu/Architecture-Language` (isolated from parent `CGI asset` repo).

Codex may freely read any file above for cross-validation while preserving its own namespaces. See `Shared-Data/manifests/antigravity/manifest.csv` for full SHA-256 hashes (rebuilt at Cycle 6 close).
