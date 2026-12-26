# 报告 13：2017–2026 前沿 PDF 逐字核验数据库、真计算图元语提取与 v0.2 严格对齐审计

**日期**：2026-12-26　·　**范围**：全部非训练阶段工作（2× RTX 4090 服务器保持暂停，所有 Codex 原始目录严格只读，Cycle 1/2 冻结文件未触碰）。

---

## 一、主 PDF 语料目录与 29 篇论文逐字核验提取

### 1.1 非盲测 PDF 总目录（SHA-256 去重）
- 由 [build_pdf_corpus_catalog.py](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/scripts/build_pdf_corpus_catalog.py) 生成 [pdf_corpus_catalog.parquet](file:///Users/a/research/CGI%20asset/Architecture-Language/Shared-Data/normalized/antigravity/pdf_corpus_catalog.parquet) 与 [pdf_corpus_catalog.csv](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/literature/pdf_corpus_catalog.csv)。
- 扫描范围：`Shared-Data/raw/antigravity/papers/`、`Empirical-Atlas/sources/`、`Structure-Test/sources/`、`Training-History/raw/`、`Transfer-Scale/raw/`（排除隔离盲测 `blind_holdout/sealed_pdfs/`）。
- 规模：**97 份文件 → 93 份 SHA-256 唯一 PDF**（4 份跨目录完全重复副本已登记），仅 1 份为扫描无文本 PDF（`adaline.pdf`）。
- 提取覆盖率：**47 / 93 份已结构化提取**（`extracted_frontier_v4`: **29**，`extracted_v2`: **9**，`extracted_classic`: **9**），其余 46 份已建索引待后续扩展。

### 1.2 新增 29 篇（2014–2026）逐字校验表
- 脚本：[extract_frontier_2017_2026_pdfs.py](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/scripts/extract_frontier_2017_2026_pdfs.py)
- 产出：[frontier_2017_2026_pdf_tables.parquet](file:///Users/a/research/CGI%20asset/Architecture-Language/Shared-Data/normalized/antigravity/frontier_2017_2026_pdf_tables.parquet) 与 [frontier_pdf_extraction_audit.json](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/results/frontier_pdf_extraction_audit.json)
- **硬核逐字校验结果：`372 / 372 (100.0%)` 通过，自动页码偏移调整数为 `0`**（每一行 `metric_verbatim` 均在对应 PDF 的标注页码内逐字匹配）。
- 严格 Codex §7.1 证据分级：`A: 217`、`B: 112`、`C: 24`、`D: 19`。
- 覆盖三个关键波次：
  1. **2026 前沿波次（9 篇）**：`Kimi AttnRes (2603.15031)`、`Adaptive Latent CoT (2602.08220)`、`Sparse Growing Transformer (2603.23998)`、`LRT (2605.26797)`、`Qwen3.8-Next (2608.30320)`、`Depth-for-Time (2609.21605)`、`OperLoop (2609.37379)`、`LiFT (2610.05538)`、`ArchSpace (2611.17332)`。
  2. **2024–2025 SSM / 混合 / MoE / 线性 RNN 波次（12 篇）**：`Mixtral`、`BlackMamba`、`Jamba`、`DeepSeek-V2`、`xLSTM`、`Zamba`、`NVIDIA Mamba-2-Hybrid 8B`、`TTT`、`minGRU/minLSTM`、`Gated DeltaNet`、`Nemotron-H`、`Small LM Trade-offs`。
  3. **2014–2023 里程碑与控制消融（8 篇）**：`Zaremba2014 PTB`、`Shazeer2017 MoE`、`EfficientNet`、`SwiGLU/GEGLU`、`FNet`、`gMLP`、`MetaFormer Baselines`、`RetNet`。

---

## 二、统一 1950–2026-12-25 数据库 v0.2 升级

由 [build_aligned_historical_corpus.py](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/scripts/build_aligned_historical_corpus.py) 更新 [unified_1950_2026_obs.parquet](file:///Users/a/research/CGI%20asset/Architecture-Language/Shared-Data/normalized/antigravity/unified_1950_2026_obs.parquet)（汇总见 [cycle4_corpus_summary.json](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/results/cycle4_corpus_summary.json)）：
- **72,016 条去重观测记录**（68,866 条含训练 FLOPs 与 `Ref-Ops v0.2` 敏感性三列）
- **2,851 个唯一模型 · 390 个基准 · 59 个规范架构家族** · 时间跨度 `1950` → `2026-12-25`
- 严格证据分级：`A: 6,497` | `B: 61,102` | `C: 1,267` | `D: 3,150`
- 旧 `ARCH_PRIMITIVES` 已显式标注 `primitive_source = "expert_prior_family_table"`（新增 `expert_prior_phi_*` 别名），杜绝伪装成计算图提取。

---

## 三、四项关键方法学审计结果（回应 Codex `v0.1` §7.2）

### 3.1 分层对齐与四格跨域交互检验（[run_v02_alignment_and_audits.py](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/scripts/run_v02_alignment_and_audits.py)）
- 域内 A+B 严格对齐：
  - `Vision_AB`: 15 家族 / 107 边 / $I^2 = 66.0\%$ / $\tau = 2.22\times$
  - `Language_AB`: 33 家族 / 487 边 / $I^2 = 69.9\%$ / $\tau = 2.31\times$
  - `Tabular_AB`: 6 家族 / 2,730 边 / $I^2 = 68.7\%$ / $\tau = 18.25\times$
  - `Seq_Synthetic_AB`: 5 家族 / 10 边 / $I^2 = 0.0\%$ / $\tau = 1.00\times$
- **四格跨域交互检验**（[v02_cross_domain_interactions.csv](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/results/v02_cross_domain_interactions.csv)）：
  - 在修复 `eva`/`eval`、语言域 `DARTS`/`ENAS`、`genCNN`/`TrellisNet`/`TaLK` 与 `NesT-B` 正则误归类后（`Language` 域中 `ViT` 与 `CNN_NAS` 归零），共有 **`9` 组跨领域四格测试（`7` 对共享家族）**：**中位交互幅度 `3.40×`（`0.531 dec`），P90 为 `11.29×`（`1.030 dec`），符号反转率 `11.1%`（`1/9`），仅 `22.2%`（`2/9`）通过 `2×` 等效容差**。
  - **科学含义**：即使清除了全部伪跨领域标签碰撞，真实共享家族在不同模态间的相对效率仍普遍相差 `3×–11×` 且存在符号反转，直接定量证实 Codex `v0.1` §7.1 的警告——统计桥接图连通绝不等于跨领域真对齐，后续必须靠 2×4090 的受控四格交叉实验才能建立可辩护的跨领域标定。

### 3.2 严格零泄漏时间盲测（`year <= 2016` → `year >= 2017`）
- 旧 Cycle 3（存在全图桥接泄漏，n=31）：$\rho = 0.709$，方向准确率 `76.2%`。
- **v0.2 零泄漏纯子集桥接**（`run_bridge_on_subset` 仅使用 `<=2016` 的 `14` 个家族 / `2,755` 边训练，`ViT` 已彻底移除；测试 `41` 个 `>=2017` 家族，post-2017 独立桥接 `705` 边）：
  - 相对全库参考：$\rho = \mathbf{0.147}$（$p = 0.358$），方向准确率 **`54.8%`**（诚实揭示旧版桥接泄漏 + `eva`/`eval` 碰撞合并虚高达 **`+0.561 ρ / +21.5 pp`**）；
  - 相对完全隔离的 post-2017 独立桥接：$\rho = \mathbf{0.118}$（$p = 0.463$），方向准确率 **`53.9%`**，中心化 RMSE **`0.910 dec`**。
- 核心结论：扣除全图桥接泄漏及伪 `ViT` 碰撞后，仅靠 2016 年前 14 个家族拟合的 5 原语线性回归**尚不具备跨领域统计显著的 2017–2026 全局排序外推力**（`fig15` Panel B 可直观看到 Vision 蓝点与 Language 红点之间的系统性域偏置，以及 `phi_sparse` 在古典表格树模型上的负权重误迁移）。这为下一阶段开展同协议 A 级受控 2×4090 实验提供了最强动机。

### 3.3 诚实机制审计（24 项，[v02_mechanism_audit.csv](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/results/v02_mechanism_audit.csv)）
- 严格拆分为 **`12` 项直接等能力倍数（A 级）** 与 **`12` 项斜率情景换算（C 级区间）**。
- 代表性直接 A 级发现：
  - `Transformer-Base vs GNMT+RL Ens`：$\ge 54.5\times$（直接下界）
  - `Fine-Grained MoE (2402.07871)`：`20.5×`
  - `Shazeer2017 Sparsely-Gated MoE (LM1B)`：$\ge 17.0\times$ ops/step
  - `MPS E1 ResNet Highway (3-seed)`：`11.42×`
  - `Adaptive Latent CoT 1.4B vs PonderLM2`：$\ge 2.34\times$ FLOPs
  - `CAFormer-B36 vs ConvNeXt-L`：`1.48×` MACs
  - `Kimi AttnRes (2603.15031)`：`1.25×`（论文缩放曲线实测）
  - `DeepSeek-V2 MLA vs MHA`：$\ge 1.16\times$ active params 且 KV -96%
  - `Sparse Growing Transformer (SGT)`：`1.14×` vs Block Loop
  - `LiFT-XL/2 vs DiT-XL/2`：`1.00×`（同训练深度劣于稠密，依赖测试期深度外推反转）
  - `Small-LM RoPE vs Learned`：`0.96×`（小规模短上下文负迁移反例）
- 已纠偏 `MHA h=8 vs h=1`：`direct = -0.1046 bit/token`（A 级），`2.14×` 标为 `C_slope_scenario [1.46×, 4.56×]`。

### 3.4 零查表真计算图元语提取（[graph_primitive_extractor.py](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/scripts/graph_primitive_extractor.py)）
- 19 个可执行 PyTorch 拓扑，CPU 小尺寸前向+反向追踪（零训练），全部 **7/7 验证通过**：
  - 改名不变性：`max_abs_diff = 0.0`（27 项特征全部完全一致）；
  - `PlainCNN_8L` vs `ResNetStack_8L`：参数同为 `73,984`，FLOPs 同为 `2.26e8`，`r_res` 区分出 `0.00` vs `0.80`；
  - `Dense TF` vs `Looped TF (R=4)`：`phi_share_graph` `1.80` vs `2.41`（`max_module_calls`: `1` vs `4`）；
  - `Dense TF` vs `SparseMoE (8E top-2)`：`phi_sparse_graph` `0.00` vs `0.53`（真实稀疏分发追踪）；
  - 工作记忆切面严格排序：`TF (32,768) > Hybrid (14,348) > SSM (8,208) > RNN (128)`；
  - 注意力子空间切分：`h=1 → 1.000`、`h=8 → 0.125`、`h=16 → 0.0625`；
  - `AttnRes_4L` vs `Dense TF`：最短路径 `5` vs `8`（`r_res: 0.965` vs `0.913`）。

---

## 四、四张 v4 出版级可视化图表（均经 `read_file` 目视验收，零告警）
1. [fig09_v4_split_axis_1950_2026_evolution.png](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/figures/fig09_v4_split_axis_1950_2026_evolution.png)：三段拉伸全景（`1950–2011` 25% | `2012–2016` 20% | `2017–2026-12` 55%），区分实心 A/B 与空心 C。
2. [fig13_2017_2026_transformer_to_frontier_zoom.png](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/figures/fig13_2017_2026_transformer_to_frontier_zoom.png)：`2017–2026-12` 专属放大图（论文内受控增益连线 + 逐半年逐字校验覆盖率柱状图）。
3. [fig14_cross_domain_interaction_and_refops_audit.png](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/figures/fig14_cross_domain_interaction_and_refops_audit.png)：四格跨域交互 $|\delta|$ 审计 + 直接 A 级与斜率情景 C 级机制对比 + `Ref-Ops v0.2` 敏感性跨度。
4. [fig15_graph_primitives_and_leakfree_temporal.png](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/figures/fig15_graph_primitives_and_leakfree_temporal.png)：19 拓扑真计算图元语热图 + 严格零泄漏 `<=2016 → >=2017` 时间盲测散点图。
