# Antigravity Research — Universal Intelligence Compute Efficiency

Independent research track investigating whether a mathematically principled, statistically valid, and out-of-sample predictive law governs **Intelligence per Compute** across machine learning history (1943–2026), model paradigms, and information modalities.

## Status & Independence Governance (Cycle 3 Complete — 1950–2026-12-25 Aligned)

- **Read-only boundary**: `../Empirical-Atlas/`, `../Structure-Test/`, `../Transfer-Scale/`, and top-level `.md` specification files belong to Codex's parallel research track and are **strictly read-only**.
- **Pre-freeze independence verified**: Both Cycle 1 ([cycle1_independent_freeze.json](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/results/cycle1_independent_freeze.json), 15 SHA-256 locked artifacts) and Cycle 2 ([cycle2_v1_independent_freeze.json](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/results/cycle2_v1_independent_freeze.json), 6 SHA-256 locked artifacts including Dec-2026 blind predictions) were cryptographically locked with **`codex_theory_files_read: false`** (and `blind_results_unsealed: false` for Cycle 2).
- **Post-freeze cross-examination**: Read-only Section 13 comparison against Codex completed in [CROSS-VALIDATION.md](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/collaboration/CROSS-VALIDATION.md) and [DISAGREEMENTS.md](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/collaboration/DISAGREEMENTS.md).
- **Frozen v0.1 files preserved**: Cycle 1 v0.1 artifacts (`03`, `04`, `05`, `08`, `09`) remain untouched; Cycle 2 updates live in versioned `v1.0` documents.

## Deliverables (01–10)

| # | Deliverable | Path |
|---|---|---|
| 01 | Global Model & Experiment Database | [01-database-summary.md](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/reports/01-database-summary.md) + `data/universal_ice.sqlite` + `../Shared-Data/normalized/antigravity/` |
| 02 | Data Quality & Noise-Floor Audit | [02-data-quality-audit.md](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/reports/02-data-quality-audit.md) |
| 03 | Universal Evaluation Methodology (v1.0) | [03-evaluation-methodology-v1.0.md](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/methodology/03-evaluation-methodology-v1.0.md) |
| 04 | Architecture Representation Framework (v1.0) | [04-architecture-representation-v1.0.md](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/mathematical-theory/04-architecture-representation-v1.0.md) |
| 05 | Mathematical Theory (v1.0) | [05-mathematical-theory-v1.0.md](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/reports/05-mathematical-theory-v1.0.md) |
| 06 | Standardized Intelligence Efficiency Scale | [06-intelligence-efficiency-scale.md](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/reports/06-intelligence-efficiency-scale.md) |
| 07 | Prediction Calculator (v1.0) | [ice_calculator_v1.py](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/calculator/ice_calculator_v1.py) + `results/calculator_model_v1.0.json` |
| 08 | Independent Validation Report (v1.0) | [08-independent-validation-v1.0.md](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/reports/08-independent-validation-v1.0.md) |
| 09 | Failure & Counterexample Atlas (v1.0) | [09-failure-counterexample-atlas-v1.0.md](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/rejected-hypotheses/09-failure-counterexample-atlas-v1.0.md) |
| 10 | Practical Chinese Research Manual | [10-practical-research-manual-zh.md](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/reports/10-practical-research-manual-zh.md) |
| 11 | **1950–2026 Aligned Training Efficiency & GPU Calibration (ZH)** | [11-1950-2026-aligned-training-efficiency-evolution-zh.md](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/reports/11-1950-2026-aligned-training-efficiency-evolution-zh.md) |
| 12 | **5 Computational Primitives Law & Mechanism Audit (ZH)** | [12-computational-primitives-and-mechanism-audit-zh.md](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/reports/12-computational-primitives-and-mechanism-audit-zh.md) |

## Directory Map

```text
Antigravity-Research/
├── README.md, RESEARCH-GOAL.md, RESEARCH-LOG.md, research-state.json
├── literature/              # Literature summaries & landmark timeline
├── data/                    # Unified SQLite DB (universal_ice.sqlite) & modeling panel
├── scripts/                 # Collection, parsing, audit, modeling, blind test, figures
├── methodology/             # Evaluation methodology (frozen v0.1 + v1.0)
├── hypotheses/              # Pre-registered falsifiable hypotheses (H01-H06)
├── experiments/
│   ├── mps_isoflop_lab.py   # Controlled PyTorch MPS iso-FLOP multi-seed lab (66 runs)
│   └── blind_holdout/       # 14 Dec-2026 PDFs (sanitized methods, SHA-256 lock, scores)
├── statistical-analysis/    # Noise-floor, ablations, error budget artifacts
├── mathematical-theory/     # Pre-training Phi(A) representation (frozen v0.1 + v1.0)
├── results/                 # Metrics JSON/CSV & Cycle 1/2 cryptographic freeze manifests
├── figures/                 # 12 publication figures (fig01..fig12)
├── calculator/              # ice_calculator.py (v0.1), ice_calculator_v1.py, unit tests
├── reports/                 # Reports 01, 02, 05 (v0.1/v1.0), 06, 08 (v0.1/v1.0), 10-zh
├── rejected-hypotheses/     # Counterexample atlas (frozen v0.1 + v1.0)
└── collaboration/           # DATA-{CONTRIBUTIONS,GAPS,CORRECTIONS}, INDEPENDENT-FINDINGS,
                             # CROSS-VALIDATION, DISAGREEMENTS, HANDOFF
```

Shared immutable raw artifacts, normalized Parquet tables, schemas, and SHA-256 manifest (`252` entries, `350.1 MB`) reside in `../Shared-Data/{raw,normalized,metadata,manifests}/antigravity/`.

## Reproducibility Pipeline (Cycles 1 & 2)

Run sequentially from `/Users/a/research/CGI asset/Architecture-Language`:

```bash
# Cycle 1 — Data collection, unified DB, audit, features, v0.1 validation & figures
python3 Antigravity-Research/scripts/collect_literature_crossref_arxiv.py
python3 Antigravity-Research/scripts/collect_complementary_benchmarks.py
python3 Antigravity-Research/scripts/collect_arxiv_papers.py
python3 Antigravity-Research/scripts/extract_controlled_tables.py
python3 Antigravity-Research/scripts/build_unified_db.py
python3 Antigravity-Research/scripts/audit_data.py
python3 Antigravity-Research/scripts/extract_arch_features.py
python3 Antigravity-Research/scripts/run_modeling_and_validation.py
python3 Antigravity-Research/scripts/eval_anchored_efficiency.py
python3 Antigravity-Research/scripts/make_figures.py

# Cycle 2 — Expanded v2 tables, Theory v1.0, MPS causal lab, locked blind test & figures
python3 Antigravity-Research/scripts/extract_cycle2_tables.py
python3 Antigravity-Research/scripts/run_theory_v1.py
python3 Antigravity-Research/experiments/mps_isoflop_lab.py
python3 Antigravity-Research/scripts/run_blind_stage_a.py
python3 Antigravity-Research/scripts/run_blind_stage_b.py
python3 Antigravity-Research/scripts/make_figures_v2.py
python3 Antigravity-Research/scripts/rebuild_manifest.py

# Cycle 3 — 1950-2026-12-25 Training-FLOP Alignment, 5 Primitives Law & Mechanism Audit
python3 Antigravity-Research/scripts/extract_classic_mechanism_tables.py
python3 Antigravity-Research/scripts/build_aligned_historical_corpus.py
python3 Antigravity-Research/scripts/run_unified_bridge_alignment.py
python3 Antigravity-Research/scripts/analyze_computational_primitives.py
python3 Antigravity-Research/scripts/audit_mechanisms_and_myths.py
python3 Antigravity-Research/scripts/make_figures_v3.py
python3 Antigravity-Research/scripts/rebuild_manifest.py

# Unit test suite (14 tests)
python3 -m unittest \
  Antigravity-Research/scripts/test_arch_features.py \
  Antigravity-Research/calculator/test_calculator.py \
  Antigravity-Research/calculator/test_calculator_v1.py \
  Antigravity-Research/scripts/test_cycle3_alignment.py
```
