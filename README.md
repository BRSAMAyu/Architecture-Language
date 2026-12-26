# Architecture-Language — Universal Intelligence Compute Efficiency Research

独立私有研究仓库，汇集 **Antigravity** 与 **Codex** 双方围绕“单位训练算力智能（Intelligence per Compute）”与“后 Transformer 第一性原理架构设计”的全部可复现代码、实验分析、报告、图表、归一化数据表与审计记录。

> 本仓库已与上层 `CGI asset` Git 仓库完全隔离。所有 Codex 只读目录均保持原貌、未作修改。

## 推荐阅读顺序（4 个核心入口）

1. **后 Transformer 第一性原理与下一代架构蓝图**
   - `Antigravity-Research/reports/17-post-transformer-first-principles-and-nextgen-architecture-blueprint-zh.md`
2. **Codex 独立复核、统一研究与设计证据**
   - `Neural-Efficiency/Report14独立复核.md`
   - `Neural-Efficiency/跨来源标定.md`
   - `Unified-Study/README.md`
   - `Design-Evidence/allinone.md`
3. **Antigravity 综合实验与文献审查**
   - `Antigravity-Research/reports/14-dual-4090-8h-campaign-v02-synthesis-zh.md`
   - `Antigravity-Research/reports/15-critical-literature-review-mechanisms-and-compute-efficiency-zh.md`
   - （Wave 6 `260/260` 完成后将补充 `Report 16` 与 `fig21–fig25`）
4. **跨研究者对账、纠错与共识边界**
   - `Antigravity-Research/collaboration/CROSS-VALIDATION.md`
   - `Antigravity-Research/collaboration/DATA-CORRECTIONS.md`
   - `Antigravity-Research/collaboration/DISAGREEMENTS.md`

## 顶层目录地图

| 命名空间 | 目录 | 内容定位 |
|---|---|---|
| **Antigravity** | `Antigravity-Research/` | 报告 `01–17`、图表、零查表图元语提取器、预测计算器、Wave 1–5 归档 SQLite 与 Wave 6 CPU 结果、协作文档 |
| **Shared-Data** | `Shared-Data/` | 共享归一化 Parquet 表（`normalized/`，`~26 MB`）、元数据 Schema 与 SHA-256 清单（`manifests/`） |
| **Codex** | `Neural-Efficiency/` | Report 14 独立复核、跨来源标定、NB101/NDS 对照实验代码与结果 |
| **Codex** | `Unified-Study/` | 统一研究代码、协议文档、结果 CSV/Parquet 与图表 |
| **Codex** | `Design-Evidence/` | 架构设计证据文献索引、分析代码与汇总结果 |
| **Codex** | `Empirical-Atlas/` | 实证图谱报告、脚本、分析表与图表 |
| **Codex** | `Structure-Test/` | 结构检验报告、脚本与结果 |
| **Codex** | `Transfer-Scale/` | 迁移与规模缩放分析报告、脚本与压缩 CSV 表 |
| **Codex** | `Training-History/` | 训练历史实验脚本、结果表与图表 |
| **Codex** | `Server-8h/` | 双 4090 首轮八小时实验方案与归档表结构 |
| **Codex** | `ATG-v02-review/` | 对 Antigravity v0.2 方案的独立终审与复算脚本 |
| **联合规范** | `单位训练算力智能度量规范-v0.1.{md,html}`、`架构元语-v0.2-交互与合并.md`、`神经网络架构元语规范-v0.1.md` | 度量规范与架构元语早期基准文档 |

## 数据分层与 Git 纳管策略

为兼顾**完整科学可复现性**与 **GitHub 仓库体积安全**（无单文件 > 50 MB）：

- **已纳入 Git 追踪（~312 MB）**：
  - 全部代码、测试、计算器、规范、报告、图表、文献矩阵、协作记录与 SHA-256 校验清单；
  - `Shared-Data/normalized/` 与各目录汇总 CSV/Parquet/JSON 结果表；
  - Antigravity Wave 1–5 封存 SQLite 元数据与学习曲线、Wave 6 CPU 预览结果。
- **通过 `.gitignore` 排除的原始/大体积二进制数据（~33.4 GiB）**：
  - Antigravity 原始逐样本输出与中间 BF16 权重离线备份：`primary_180_sample_outputs/`、`primary_intermediate_weights_offload/`、`smoke_out/`、`live_sync/`、`sealed_pdfs/`；
  - 可重建的本地数据库与下载缓存：`Antigravity-Research/data/universal_ice.sqlite`、`Shared-Data/raw/`；
  - Codex 大体积原始数据与 DuckDB/SQLite/压缩包：`Neural-Efficiency/data/`、`Unified-Study/data/`、`Unified-Study/study.duckdb`、`Design-Evidence/{raw,pdf,design.duckdb}`、`Empirical-Atlas/sources/`、`Structure-Test/sources/`、`Transfer-Scale/{raw,index.sqlite}`、`Training-History/raw/`；
  - 全部 `*.zip`、`*.tar.gz`、`*.tgz`、`*.tfrecord`、`*.pt`、`*.pth`、`*.ckpt`、`*.bin` 以及失效远程符号链接与密钥凭证。

### 重建本地数据库与校验

```bash
# 运行 Antigravity v0.2 数据库与零查表计算图元语测试（含 Cycle 1/2 SHA-256 冻结校验）
python3 -m unittest Antigravity-Research/scripts/test_v02_database_and_graph.py

# 从 Shared-Data/normalized/ 重建 Antigravity SQLite 数据库
python3 Antigravity-Research/scripts/build_sqlite_and_manifest.py
```

### 数据溯源说明

- `Shared-Data/manifests/antigravity/manifest.csv` 记录 Antigravity 侧全量文件 SHA-256 与大小；
- 各 Codex 目录下 `SHA256SUMS` 记录对应原始数据与结果校验哈希；
- 被排除的公开原始语料与论文 URL 均已登记在 `Antigravity-Research/literature/pdf_corpus_catalog.csv` 及各目录索引文件中。
