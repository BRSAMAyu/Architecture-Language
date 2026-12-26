# Contributing / 协作与贡献指南

Welcome! Whether you are a lab member, advisor, architecture researcher, or open-source contributor, this guide gets you productive in **under 5 minutes**.

欢迎你！无论你是导师、组员、架构研究者还是开源社区贡献者，都可以按本指南在 **5 分钟内** 跑通验证并提交高质量贡献。

---

## 1. Quick Start / 快速上手

```bash
git clone https://github.com/BRSAMAyu/how-architectures-scale.git
cd how-architectures-scale

# Minimal dependencies for analysis, tests, and zero-lookup graph extraction
python3 -m pip install numpy scipy pandas pyarrow torch matplotlib scikit-learn

# 1) Verify all 40 Antigravity unit tests (incl. Cycle 1/2 SHA-256 freezes & graph v2)
cd Antigravity-Research && python3 -m unittest \
  calculator/test_calculator.py \
  calculator/test_calculator_v1.py \
  scripts/test_arch_features.py \
  scripts/test_cycle3_alignment.py \
  scripts/test_v02_database_and_graph.py \
  scripts/test_graph_primitives_v2.py \
  experiments/server_8h_v02/test_server_8h_v02.py

# 2) Run GPT independent sensitivity checks (no GPU required)
cd ../External-Reviews/GPT-Scaling-Review && python3 check.py
```

---

## 2. How to Contribute / 你可以直接参与的 4 类贡献

### A. Add a New Architecture to Zero-Lookup Primitive Extraction
- Implement your module in a standalone script or test fixture (never rely on class/module names!).
- Run `Antigravity-Research/scripts/graph_primitive_extractor_v2.py` and verify **exact rename invariance (`rename_max_abs_diff == 0.0`)**.
- Use the **5-Question Pre-Training Checklist** in [`README.md`](README.md) and submit via the **New Architecture Audit** issue template.

### B. Submit a Falsification or Counterexample (Highest Value!)
- **Negative results and counterexamples are first-class citizens here.** We actively publish our own retractions (`0/248` `W2B/W3A/W4A` shortcut retraction, `RoPE+SwiGLU` sub-additivity, `4.78%` survivorship fix).
- Open an issue using the **Falsification / Counterexample** template with: exact model/task/budget, reproduction script or source table/page, and which claim/law it challenges.
- Before querying large tables locally, try the [Live Interactive Explorer](https://brsamayu.github.io/how-architectures-scale/) or `python3 tools/query_arch.py`.

### C. Tackle One of Our Open High-Leverage Research Problems (P1–P5)
| ID | Open Problem | Key Scientific Question |
|---|---|---|
| **P1** | `mHC` Multi-Stream vs `Pre-LN` vs `AttnRes` | Does Sinkhorn-constrained 4-stream residual delay irreversible merging without norm blow-up at equal FLOPs? |
| **P2** | Rank-$r$ `DeltaProduct-SD` on `S_mem_bij16` & $S_5$ | Does raising fast-weight transition rank break the `bij16` bottleneck (`GDN-SD 1/4`) with zero `W512` natural-language tax? |
| **P3** | `OperLoop / LiFT` Continuous-Depth Looping | Can explicit gradient-descent depth coordinates + entropy-triggered early exit beat static depth & naive weight-tied looping? |
| **P4** | **Deferred Block Re-Read + Conflict-Driven Split** | Jointly test `W ± D` ($S = w_1w_2\langle \hat g_1^U - \hat g_2^U, P(\hat g_1^V - \hat g_2^V)\rangle$) *after* ruling out missing-evidence reads! |
| **P5** | Prospective Blind Predictions on New Papers | Lock SHA-256 predictions *before* reading new arXiv experiment tables (`10.8` protocol). |

### D. Improve Documentation, Benchmarks, or Reproducibility
- Fix broken links, add English translations of Chinese reports, or contribute additional controlled PDF table extractions (strictly verbatim-verified with page/table citations).

---

## 3. Scientific Discipline & PR Rules / 科研纪律与提交规范

1. **Zero Data Leakage**: Never mix target test scores, optimal target HPO, or model-name/year lookups into predictive features.
2. **Preserve Historical Freezes & Independent Namespaces**:
   - Do **not** modify Cycle 1 (`15` files) or Cycle 2 (`6` files) SHA-256 frozen artifacts.
   - Keep independent research tracks clearly separated; never silently overwrite another researcher's results—add a new correction/audit record instead.
3. **No Bulk Binaries / No Copyrighted PDFs / No Secrets**: Keep every committed file `< 50 MB`, never commit `*.pt`, `*.ckpt`, `*.duckdb`, third-party PDFs, SSH keys, or credentials.
4. **Honest Reporting**: Always report median, P90, tail failures, `≤1%` coverage, abstentions, and `FLOP` accounting conventions (`6ND` vs exact matmul+attention).

---

## 4. Citation / 引用

If your work builds on this repo, please see [`CITATION.cff`](CITATION.cff) or use the **"Cite this repository"** button on GitHub.
