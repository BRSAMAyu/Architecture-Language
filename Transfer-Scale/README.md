# 架构效率研究 · 第三轮

优先打开 [离线报告](index.html)，或阅读 [Markdown 正文](report.md) 与 [新论文评价手册](method.md)。[公开检索全表](检索全表.md) 保留检索器的排序和无关返回。材料为截至 2026 年 12 月 25 日 UTC 的采集快照。部分出版日期是资料库的名义日期。

## 用途与目录

- [模型资料库](data/models.csv.gz) 保留 Epoch AI 全部模型主表，包括论文、任务、机构、训练集、参数、硬件、估算方法、置信标记和原始注释。新增 decade 的 0 表示日期缺失。op 仅保留报告或运算计数类，strict 再要求上游 Confident。此标记不能担保复现。模型名不一定唯一。
- [文献索引](data/bibliography.csv.gz) 由 ACL Anthology、NeurIPS、ICML、JMLR 公开目录构成。按非空链接去重，不能排除不同链接的重复论文、前言与附录。部分作者、日期、URL 缺失，保留 TeX 字符。[筛选候选](data/candidates.csv) 按标题关键词命中，规则在 literature.py。另有 [检索表](data/search.csv) 与 [来源记录](data/manifest.csv)。saved 仅表示获取到文件。未将全文检索或论文结论当作数值观测。
- [基准原档](data/benchmark_data.zip) 和 [整理表](data/evaluations.csv.gz) 含 88 个原始评测 CSV。以 file、source_row 对应原表，首行列头计作 1。official_value 为按元数据指定列抽取的原量纲数字，需另乘 [基准定义](data/bench_meta.csv.gz) 中的 scale。没有映射则留空。mean_score 与多个评分器的最优值不可互换。drift.py 按注册的字段和量纲归一，避免一对多关联。版本表含缺失及重复键。
- [传统机器学习](data/lc_trials.csv.gz) 取 LCDB 0.1.0 的 accuracy 文件，去掉秒数。原始任务 ID、学习器、样本量、两种划分编号和训练、验证、测试分数都可追踪。[学习曲线](data/lc_curves.csv.gz) 是全部观测的分组汇总。[任务信息](data/lcdb_tasks.csv.gz) 只有 219 个 ID 的辅助目录，未作完整覆盖假设。general.py 另取相同的前五个内层编号、五个外层编号，不以总重复数加权。
- [视觉库](data/timm.csv.gz) 按基础模型名、分辨率连接 timm 结果及 profile。参数量偏差不超过 1% 且 GMAC 有效标为 match。只读运算量和形状，不用硬件吞吐。行间共享权重与图像。history 与 robotics 分别保留历史 ImageNet 汇编和机器人模型表。
- [OLMo](data/ladder.csv.gz) 汇总作者的 41 个 CSV，run 是文件名，不保证相互独立。使用名称含 xC 的 30 个文件末点。F 为源码 src/ladder/ladder.py 所列每 token 训练 FLOPs。N、F 在 ladder.py 中逐项保存，D 取运行日志。chinchilla 为 Epoch AI 从论文图 4 恢复的坐标。
- [序列曲线](data/seq.csv) 沿用第二轮公开资料。K 表示上下文的 1024 倍数，非调参次数。density 至 log_density 是旧列，本轮从 [映射](data/mapping.csv) 重建。来源见 [上轮清单](data/previous_sources.csv)、[上轮筛选](data/screen.tsv) 与 [初轮来源](data/sources.csv)。另保留跨年代 [初轮指标](data/catalog.csv) 及 TTT 图点。上游表格复原脚本在同级目录 Structure-Test 和 Empirical-Atlas。本包默认直接从整理表运行。
- results/ 下的 CSV 按正文与手册解释，pred 是 5 种公式、3 种留出规则的逐对预测。不完整时间折不补零。vision_predictions 中 i、j 是 vision_targets 中从 0 开始的行号。估计值以自然对数保存，误差列 0.01 表示 1%。脚本只适合研究。

## 复算和查询

用 Python 3.14 的环境完成。中文图使用苹方、黑体或 Noto Sans CJK SC。解压保留目录结构，在目录中执行以下命令。默认不联网。

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
python assess.py paper.json
```

index_db.py 也可单独重建 SQLite 索引。大表 lc_trials 不重复装入数据库，使用 lc_curves。核验结果写入 logs/verify.txt。正文为人工撰写，数据改变后应重新审核。使用 Pandoc 可以通过 python build.py 重新生成离线报告。

```sql
SELECT year, title, url FROM bibliography
WHERE lower(title) LIKE '%learning curve%' ORDER BY year;
SELECT Model, Domain, "Publication date", "Training compute (FLOP)", Confidence, Link
FROM models WHERE lower(Model) LIKE '%lstm%' ORDER BY "Publication date";
```

采集脚本保留以便审计。重新采集时应使用独立目录。fetch.py 根据 urls 清单用 curl 下载，失败项可由 manifest 查阅。LCDB 使用 pip download --no-deps --no-binary=:all: lcdb==0.1.0 获取源档。prep.py、archive.py、literature.py 分别生成传统学习、模型与评测库、文献索引。原始下载缓存留在工作区 raw/，便携包不含整批论文、外部仓库和可再生成的 SQLite。网站更新后不要以新数据覆盖旧校验值。

## 出处

[Epoch AI · Data on AI models](https://epoch.ai/data/ai-models) 和 [Capabilities & benchmarking](https://epoch.ai/benchmarks) 按 CC BY 4.0 署名，已做选列、整理及衍生分析，详见 credits/。另见 [LCDB](https://github.com/fmohr/lcdb)、[timm](https://github.com/huggingface/pytorch-image-models/tree/main/results)、[OLMo ladder](https://github.com/allenai/OLMo-ladder)、[Chinchilla 复核](https://github.com/epoch-research/analyzing-chinchilla)、[视觉历史](https://github.com/Besiroglu/computer_vision_data)、[机器人档案](https://github.com/epoch-research/robotic-manipulation-compute)。书目来源为 [ACL](https://aclanthology.org/)、[NeurIPS](https://proceedings.neurips.cc/)、[PMLR](https://proceedings.mlr.press/)、[JMLR](https://www.jmlr.org/papers/)。原始材料权利归各来源。
