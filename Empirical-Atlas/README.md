# 模型架构与算力效率实证资料

优先打开 [离线阅读与检索页](index.html)，也可直接读 [Markdown 正文](report.md)。页面内嵌三幅图、论文长表和 Books3 比较工具。访问外部论文需要联网。相对路径的 CSV 与文档链接需要保留解压后的目录结构。

## 数据字典

| 文件 | 行的含义和使用要点 |
|---|---|
| [catalog.csv](data/catalog.csv) | 一篇论文的表或图中，一个模型、任务、指标的数值。source 是论文编号，table 是定位，comparison 是本项目分组，better 是改善方向，nominal_M 是论文规模或参数量的百万单位，work 与 work_unit 必须联用。conditions 记录条件与限制。模型简写仅在组内有效 |
| [sources.csv](data/sources.csv) | 32 份论文和 3 份数据或说明文件的地址、原始文件 SHA-256、PDF 转文本版 SHA-256。29 篇有指标进入长表，另 2 篇是架构库论文，1 篇为 Kaplan 等的图 7 |
| [nds.csv.gz](data/nds.csv.gz) | 每条原始作业记录。space、subgroup、index 可定位原始文件与位置。job 为作业号，arch_id 由规范化网络配置散列而得。相同作业在不同文件可重复。error 是末轮测试错误率，min_error 是最优轮，不混用。MACs 为 NDS 口径的单次前向乘加数 |
| [nb201.csv.gz](data/nb201.csv.gz) | 一个单元的一项评价。id 的六个字符依次对应 01、02、12、03、13、23 边。a、b、s、p、z 分别为 1×1 卷积、3×3 卷积、恒等、平均池化、空边。bag 是排序后的算子清单。MFLOPs、params_M、acc、loss 沿用 NASLib 缓存值。主分析排除 cifar10-valid |
| [ttt_points.csv](data/ttt_points.csv) 和 [ttt_curves.csv](data/ttt_curves.csv) | 从 PDF 矢量图恢复，pdf_x、pdf_y 是图点坐标，scale_order 是图中规模顺序。后一个文件增加名义规模与论文表 3 中能直接对应的 token 数。TF-ft、Mamba 未沿用该表 token 字段。带 -T 的 TTT 表示 Transformer 骨架 |
| [analysis](analysis) | nds 开头为残差比较与噪音，width_depth 为深宽，search_budget 为成功概率分箱。nb 开头为单元比较，position 是零起始的边号。iso_quality 与 iso_compute 为插值，observed_costs 是相邻未达标、最低已达标与三次插值，strong_baseline 按各个目标取 TF 日程较优值。vit_threshold 仅计预训练。slim 为同语料四档模型，contrasts 为各组逐项胜负 |

control 字段中 training 表示有论文给出的训练总量，matched 表示作者声明有相匹配的运算量，forward 表示前向比较，interaction 表示交互，protocol 表示同论文常规对照，context 表示背景。分类针对证据用途，均不保证消除了所有混杂。缺失值不得用零补全。曲线值保留多位数字供复算，解释时须考虑读图精度。

## 复算

在本目录运行。原环境为 Python 3.14.2、Poppler 26.01.0。图表使用 macOS 黑体，其他系统需提供 Noto Sans CJK SC。重跑会更新本目录中的派生表和图。无需训练神经网络。

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
```

默认从包内已整理的数据开始，无需抓取原始文件。若要从已缓存的原始文件或从源站检查提取流程，需 curl 和 pdftotext。仅使用与清单散列一致的版本。打包文件不含原始论文、nds.zip 和 NASLib pickle。

```sh
python reproduce.py --raw
```

catalog.py 包含人工抄录、模型简称和部分表格按行抽取，行号绑定本次 PDF 与 Poppler 输出。全文重新转录仍需人工查阅来源。digitize.py 检查每个图点与矢量线段、刻度是否对应。prepare.py 仅读取散列已核验的公开数据，使用受限反序列化器。若上游改版造成校验失败，默认流程仍可使用。原始 PDF 提取时 Poppler 有交叉引用重建和字体提示，本次两轮文本散列一致。自动校验不能替代对手录数值的独立复核。

analysis.py 生成配对和折外预测，compare.py、detail.py、search_budget.py 和 curves.py 生成子组分析，plots.py 作图，verify.py 检查样本数、主键、配对、倍数和图。日志在 analysis 目录。Markdown 为人工撰写的分析，数据改变后需要重新核对正文。

有 Pandoc 和 Node.js 时可重建并检查阅读页。

```sh
python build.py
node check.js
```

check.js 用模拟的页面控件运行内嵌脚本，检查筛选、分页与 144 种成本口径组合。它不检查具体浏览器的视觉排版。资料用于研究复核，原论文、数据和代码的许可沿用各自来源。
