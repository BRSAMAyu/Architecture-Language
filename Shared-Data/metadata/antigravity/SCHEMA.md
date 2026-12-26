# Canonical Schema — `Shared-Data/normalized/antigravity` & `universal_ice.sqlite`

Version: `0.2.0` | Owner: Antigravity | Namespace: `antigravity`

Every table enforces immutable provenance, explicit distinction between directly reported measurements and derived/estimated values, and strict separation of pre-training architecture descriptors from experimental outcomes.

## Core Tables

### 1. `papers`
| Column | Type | Notes |
|---|---|---|
| `paper_id` | TEXT PK | Stable ID (`oa:<id>`, `arxiv:<id>`, `doi:<norm>`, `src:<slug>`) |
| `doi` | TEXT | Normalized lowercase DOI (nullable) |
| `arxiv_id` | TEXT | Base arXiv ID without version (nullable) |
| `openalex_id` | TEXT | OpenAlex work ID (nullable) |
| `title` | TEXT | Paper title |
| `authors` | TEXT | Semicolon-delimited author names |
| `institution` | TEXT | First/primary affiliation when available |
| `publication_date` | TEXT | ISO `YYYY-MM-DD` or `YYYY` |
| `year` | INT | Publication year |
| `venue` | TEXT | Journal/conference/preprint venue |
| `paradigm_tags` | TEXT | Pipe-delimited ML paradigm tags |
| `cited_by_count` | INT | Citation count at retrieval time |
| `source_url` | TEXT | Canonical URL |
| `retrieval_date` | TEXT | ISO date |
| `source_namespace` | TEXT | `antigravity` |

### 2. `models`
| Column | Type | Notes |
|---|---|---|
| `model_id` | TEXT PK | Stable deterministic ID (`<family>:<arch_slug>:<config_hash>`) |
| `paper_id` | TEXT FK | Originating paper/source |
| `model_name` | TEXT | Human label (FORBIDDEN as predictor feature) |
| `model_family` | TEXT | Coarse paradigm/family (used ONLY for LOFO grouping, never as feature) |
| `parent_architecture` | TEXT | Base family (nullable) |
| `paradigm` | TEXT | Classical / EarlyNN / Vision / Sequence / MoE / GNN / Diffusion / Multimodal / RL / TabularDL |
| `modality` | TEXT | Tabular / Vision / Language / Multimodal / Audio / Graph / Control |
| `year` | INT | Release/publication year (used ONLY for Temporal/LOEO splits, never as feature) |

### 3. `architectures` (STRICTLY Pre-Training Mathematical Descriptors $\Phi(A)$)
| Column | Type | Notes |
|---|---|---|
| `model_id` | TEXT PK/FK | Linked to `models` |
| `operator_types` | TEXT | Canonical operator primitives |
| `depth_nominal` | REAL | Nominal layer/cell depth |
| `width_nominal` | REAL | Representative hidden/channel width |
| `params_total` | REAL | Total parameters (nullable for non-parametric) |
| `params_active` | REAL | Active parameters per input/token |
| `state_capacity` | REAL | Dynamic working-state capacity $B_{\text{state}}$ |
| `context_length` | REAL | Sequence/spatial context size $T$ |
| `d_mix` | REAL | Effective mixing path length |
| `kappa_adapt` | REAL | Content-adaptive/dynamic routing fraction $\in [0,1]$ |
| `rho_share` | REAL | $\log_{10}(N_{\text{unrolled}}/N_{\text{active}})$ |
| `gamma_mem` | REAL | $\log(1+B_{\text{state}})/\log(1+Td)$ |
| `l_eff` | REAL | Effective compositional depth |
| `r_res` | REAL | Residual/skip transmission ratio $\in [0,1]$ |
| `chi_op` | REAL | Operator interaction order descriptor |
| `alpha_aspect` | REAL | $\log(W / L_{\text{eff}})$ |
| `s_act` | REAL | Active parameter fraction $N_{\text{active}} / N_{\text{total}}$ |
| `rho_comp` | REAL | Compute intensity per active param $\text{FLOPs}_{\text{fwd}} / (2 N_{\text{active}})$ |
| `f_mix` | REAL | Mixing-vs-pointwise FLOP share $\in [0,1]$ |
| `arch_spec_json` | TEXT | Raw graph/equation metadata |
| `extraction_method` | TEXT | `graph_exact` / `equation_exact` / `metadata_derived` / `analytical_complexity` |

### 4. `experiments`
| Column | Type | Notes |
|---|---|---|
| `experiment_id` | TEXT PK | Stable ID |
| `source_id` | TEXT | Archive/paper identifier |
| `paper_id` | TEXT FK | Source paper |
| `dataset` | TEXT | Task/dataset name |
| `modality` | TEXT | Task modality |
| `metric_name` | TEXT | `acc`, `err`, `top1`, `top1_err`, `ce_loss`, `bpb`, `ppl`, `fid50k`, `zeroshot_acc`, etc. |
| `metric_better` | TEXT | `higher` or `lower` |
| `train_samples` | REAL | Number of training samples/tokens (nullable) |
| `unique_samples` | REAL | Unique samples/tokens (nullable) |
| `optimizer` | TEXT | Optimizer name when known |
| `epochs_or_steps` | REAL | Training budget in epochs/steps |
| `lr` | REAL | Learning rate when reported |
| `weight_decay` | REAL | Weight decay when reported |
| `control_level` | TEXT | `iso_recipe_multi_seed` / `controlled_ablation` / `matched_benchmark` / `observational` |
| `research_group_id` | TEXT | Source/group cluster ID for grouping |

### 5. `observations`
| Column | Type | Notes |
|---|---|---|
| `record_id` | TEXT PK | Deterministic hash ID |
| `experiment_id` | TEXT FK | Linked to `experiments` |
| `model_id` | TEXT FK | Linked to `models` |
| `seed_or_fold` | TEXT | Random seed / CV fold / checkpoint tag |
| `metric_value` | REAL | Raw reported/measured target value |
| `train_size` | REAL | Samples/tokens used at this observation |
| `compute_train_flops` | REAL | Training FLOPs (nullable if unavailable) |
| `compute_fwd_flops` | REAL | Single forward-pass FLOPs (nullable) |
| `compute_infer_macs` | REAL | Inference MACs (nullable) |
| `compute_estimation_method` | TEXT | `reported_exact` / `macs_2x` / `chinchilla_6nd` / `exact_transformer_flops` / `analytical_complexity_estimate` / `unknown` |
| `compute_uncertainty_pct` | REAL | Estimated relative uncertainty (%) |
| `extraction_method` | TEXT | `raw_archive_exact` / `paper_table_exact` / `digitized_approx` / `api_metadata` / `derived_estimate` |
| `quality_grade` | TEXT | `A` (controlled raw archive multi-seed/exact FLOPs), `B` (published table exact), `C` (observational or analytical compute est), `D` (digitized/missing key controls) |
| `potential_confounders` | TEXT | Pipe-delimited confound flags |
| `source_url` | TEXT | Source URL |
| `source_locator` | TEXT | File path / table / page |
| `content_sha256` | TEXT | Raw source file SHA-256 |
| `retrieval_date` | TEXT | ISO date |

### 6. `compute_audits`
Documents FLOP convention checks, hardware-vs-compute confounds (e.g., MLPerf), and convention sensitivity intervals (`6ND` vs `exact_attn` vs `embed_excl`).

### 7. `provenance_manifests`
Mirrors `Shared-Data/manifests/antigravity/manifest.csv`: `file_path,kind,source_url,sha256,size_bytes,retrieval_date,license_or_terms,notes`.

### 8. `corrections`
Independent audit log of source anomalies, missing values, clipped curves, or discrepancies against raw files (never overwriting upstream raw files).

## Cycle 4 / v0.2 Additions (`schema_version = 0.2.0`)

### 9. `pdf_corpus_catalog` (`pdf_corpus_catalog.parquet` / `literature/pdf_corpus_catalog.csv`)
SHA-256 deduplicated master catalog of all non-blind PDFs on disk (`97` scanned files → **`93` unique SHA-256**, excluding `blind_holdout/sealed_pdfs/`):
- Keys & metadata: `pdf_id`, `arxiv_id`, `stem`, `canonical_rel_path`, `duplicate_count`, `duplicate_paths`, `sha256`, `size_bytes`, `n_pages`, `title`, `pub_year`, `pub_month`
- Content & status audit: `table_caption_count`, `flop_mention_pages`, `total_text_chars`, `is_scanned_low_text`, `extraction_status` (`extracted_frontier_v4` / `extracted_v2` / `extracted_classic` / `catalog_only`), `evidence_grade_potential`, `source_namespace`

### 10. `frontier_2017_2026_pdf_tables` (`frontier_2017_2026_pdf_tables.parquet`)
Verbatim-verified extraction of `29` landmark & 2014–2026 frontier PDFs (**`372 / 372 (100.0%)` passed PyMuPDF page-text check, `0` page offsets**):
- Identity & source proof: `source_paper`, `arxiv_id`, `pdf_rel`, `pdf_sha256`, `page_num`, `page_table`, `year`, `pub_date`
- Experiment & metric: `domain`, `benchmark`, `model_name`, `arch_family`, `paradigm`, `mechanism_tags`, `params_total`, `params_active`, `train_tokens`, `c_train_flops`, `c_train_method`, `metric_name`, `metric_value`, **`metric_verbatim`** (literal substring matched on `page_num`), `metric_better`, **`evidence_grade`** (`A`/`B`/`C`/`D` per Codex `v0.1` §7.1), `control_group`, `notes`, `retrieval_date`

### 11. `unified_1950_2026_obs` v0.2 Columns (`unified_1950_2026_obs.parquet`)
Upgraded to `72,016` dedup rows (`68,866` with training FLOPs & `Ref-Ops v0.2`, `2,851` models, `390` benchmarks, `59` families, `1950–2026-12-25`):
- `evidence_grade`: strict Codex `v0.1` §7.1 grading (`A: 6,497`, `B: 61,102`, `C: 1,267`, `D: 3,150`)
- `ref_ops_v02`, `ref_ops_cmp025`, `ref_ops_cmp400`: `Ref-Ops v0.2` unified training-cost axis with `cmp:FLOP` sensitivity bounds `[0.25, 1.0, 4.0]`
- `primitive_source` & `expert_prior_phi_*` (`share`, `depth`, `route`, `mem`, `sparse`): explicit provenance labeling (`"expert_prior_family_table"`) distinguishing legacy family priors from true PyTorch graph-extracted features in `graph_primitives_verified.{json,csv}`
