# Data Gaps & Unreachable Sources (Cycle 2 Status)

Tracks public benchmarks, APIs, literature, and experimental variables not yet collected or structurally missing, along with exact HTTP/access errors encountered cleanly without bypassing restrictions.

## 1. API & Endpoint Access Constraints (No Bypasses Attempted)
- `api.github.com`: HTTP 403 rate limit exceeded → mitigated cleanly via direct GitHub branch archive zips and `raw.githubusercontent.com`.
- `huggingface.co`: timeout / HTTP 000 from this environment.
- `api.semanticscholar.org`: HTTP 429 rate limited.
- `api2.openreview.net`: HTTP 403.
- Figshare `ndownloader` (file `21188598`, LCBench raw JSON curves probe): HTTP 202/403 (repository README fetched only).
- OpenAlex API: HTTP 429 (shared IP daily budget exhausted until 05:15 UTC) → mitigated cleanly via **Crossref REST API (`10,096`) + arXiv API (`6,525`)**, yielding **`16,621`** deduplicated papers spanning `1947–2026`.

## 2. Dataset-Level & Historical Coverage Gaps
- **NAS-Bench-101** (`522 MB` TFRecord at GCS, reachable HTTP 200): deferred to optional Cycle 3 expansion.
- **LCBench raw learning curves**: unavailable via Figshare `ndownloader` (`202/403`).
- **Reinforcement Learning / World Models controlled iso-FLOP tables**: MuZero and board-game scaling PDFs are downloaded in `Shared-Data/raw/antigravity/papers/`, structured scaling tables queued for Cycle 3 extraction.
- **Epoch AI `all_ai_models.csv` missing compute**: **`2,314 / 3,746` (`61.8%`)** entries lack `Training compute (FLOP)` (`1,432` populated; `2,390` have parameters).
- **LCDB 0.1.0 missing compute FLOPs**: records hardware-dependent wall-clock `traintime` rather than FLOPs (analytical complexity estimates are tagged Grade C `analytical_complexity_estimate`).
- **NB201 NASLib pickle lacks per-seed trajectories**: `nb201_all.pickle` stores averaged floats per `(arch, dataset)` rather than individual seed runs.
- **Pre-1980 raw empirical benchmark tables**: historical literature is indexed back to `1947`, but machine-readable controlled benchmark tables are rare before the late 1980s.

## 3. Structural & Experimental Blind Spots Identified in Cycle 2
- **Spiking / binary / neuromorphic operators**: unrepresented in the 5-term continuous vector (exposed by `Firefly` `2612.36394` blind miss `46.14%`, outside PI90).
- **Domain-specific physical priors**: e.g., SAR variance/wavelet priors (`Mamba-oil` `2612.41051`, `42.72%`, flagged `OUT_OF_DOMAIN_HIGH_RISK`).
- **Synthetic-data, looping, and RLHF/post-training multipliers**: unmeasured in public architecture tables (`Basil 1B` `2612.37545` matched SDAR-1.7B despite a `50×` compute gap: `2e21` vs `1e23` FLOPs).
- **Missing HPO budgets, failed runs & multi-seed variances**: public benchmarks rarely publish search cost $K$, discarded runs, or exact rerun variance (except `OLMo 1×C`, `NDS reruns`, `GraphGym`, and our `MPS` lab).
- **Unified synthetic task-structure × compute-budget grid**: needed in the 2× RTX 4090 Grade-A run to identify $g_{\text{align}}(\Phi(A), \Psi(\mathcal{D}))$ across correlation length $\xi$, retrieval distance $\Delta$, interaction order $k$, SNR, and FLOP budget $C$.

## 4. Cycle 4 Non-Blind PDF Corpus & Extractor Gaps
- **`Training-History/raw/adaline.pdf`**: scanned image PDF with zero embedded OCR text (`is_scanned_low_text=True`); requires OCR or manual visual transcription if tabulated metrics are needed.
- **`Empirical-Atlas/sources/zip89.pdf`** (LeCun 1989): single-model report (`1%` error / `9%` reject) with no multi-architecture controlled comparison table.
- **`Empirical-Atlas/sources/2305.13048.pdf`** (RWKV) & **`Structure-Test/sources/2403.17844.pdf`** (MAD): primary Pile/NLP and synthetic scaling evaluations are presented as plots rather than verbatim numeric tables (RWKV Table 4 cites external LRA literature); left unextracted to obey the strict verbatim-only policy.
- **`FT-Transformer` tabular bridge (`T2_FTTrans_TabBridge`, `137` rows)**: lacks exact training FLOPs (`evidence_grade = D`, excluded from FLOP-aligned bridges).
- **`graph_primitive_extractor.py` elementwise gating nuance**: `phi_route_graph` currently measures bilinear activation×activation (`matmul`/`SDPA`) dynamic routing (`Transformer=1.0`, `GatedDelta=1.0`, `Hybrid=0.84`), so elementwise selective scan gating (`SSM_Mamba2_4L`) registers `0.00` on that axis and warrants a dedicated elementwise-gating primitive axis in `v0.3`.
