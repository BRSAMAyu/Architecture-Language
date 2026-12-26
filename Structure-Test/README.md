# 架构与学习效率，第二轮实证研究

[阅读页](index.html)内嵌正文、图、调参机会计算器与结构量演示。也可直接阅读 [Markdown](report.md)。保留解压后的目录结构即可访问链接的数据表。报告和表内引用的论文需联网查看。

## 复算

参考环境为 Python 3.14.2、Poppler 26.01.0、macOS 黑体。其他系统需要安装 Noto Sans CJK SC 才能显示中文图。脚本重写本目录内的派生表和图，正文需要人工核对。

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
```

默认使用包中已提取的干净表，包括首轮归档中的 NDS、NAS-Bench-201 与 TTT 曲线。若要从公开论文重做第二轮 PDF 提取，使用以下命令。需要 curl、pdftotext 和清单中相同版本的 PDF。若上游改版，优先使用包中表。两个 PDF 提取时 Poppler 报字体类型警告，输出散列和关键表行已核对。人工选取的表项、图序及模型映射仍可能出错。

```sh
python reproduce.py --sources
python build.py
node check.js
```

后两行可选，分别用 Pandoc 重建离线阅读页，用 Node.js 模拟页面控件检查 350 种搜索设置及 81 个结构预设组合。这里没有自动验证浏览器排版。

## 资料和计算路径

- [筛选记录](data/screen.tsv)给出 22 篇论文的用途与排除理由。[输入清单](data/manifest.csv)标出下载地址和散列。extract 表示第二轮重新读取的 PDF，read 仅供查阅，atlas 表示上一轮整理的输入表，其散列对应本地表。初次检索和补充检索覆盖同算力训练、状态空间与循环模型、视觉混合器、调参、深度复用及动态计算，非预注册系统综述。资料包不重分发论文 PDF。
- archspace.py 从 2611.17332 的图例、标记与表 12、16 提取数据。data/arch_sweeps.csv 内 delta 是相对组最优的估计差值，clipped 表示色标顶端或邻近位置，loss_est 为近似损失。Q、O 对应 Qwen3.5 和 OLMo3 参考实现。图中 x 位置对应批量，y 对应按层数变化的学习率网格。颜色按 RGB 最近值映射回图例 280 行。排除截断可能产生选择偏差，因此还报告完整组。results/recipe_pairs.csv 为两边共同网格。anova 为按训练预算与层数分组的平方和。tuned 为每个规模给定调参机会后的期望损失。
- more.py 读取 Griffin、MAD 的 PDF 曲线坐标，保存近似值。MetaFormer 为对表 3 的手动转录。cases.py 保存补充案例，原文单位及任务见 report.md。depth_time 表内训练成本为论文显示的相对索引，不能换算为绝对 FLOPs。growing 的 Block 为 Block Loop，adaptive 的 Our 指该论文作者的方法。data/nds.csv.gz 中同一个 job 可能重复，不累计行数作独立样本。
- compare.py 定义结构特征、共同目标与逐篇留出。results/scored.csv 的 K 为上下文长度的 1024 倍数，stratum 为深度组或全规模。iso.csv 的 quant 为从重叠上端向下的对数插值分位数，log_gain 是 log₂(成本 B / 成本 A)，为正即 A 更省。density 为逐层 S，pooled 为先合并再除，rank 为平均 log₂(1+r)，slots 为平均 log₂m。对每个家族的规模列表进行不依赖损失的等权平均。MAD 的 TF 采用头维 64，另测 128。TTT 论文的 Mamba 取典型 16 维状态。结构打分使用满窗口，不按所有位置逐项计费。
- audit.py 自动调用 compare.py，再估计同信息量、有限搜索机会、其他基线、家族留出以及训练方式变化。family_holdout 将 MQA 与 TF 归一，将 TTT 两版本归一，其他保留原签名。训练集中排除与测试签名重合的整对记录。这里的签名仍不能隔绝所有共享模块。sensitivity 的子集重做拟合，stress 比较计算口径。extra.py 提供架构映射扰动和无放回抽样的精确成功概率。固定 K 的成功率按共同网格计算，不得解释成重新训练时的成功率。
- bounds.py 从原有点列计算目标成本区间及方向。A_fail、A_hit 为 A 的最后一个未达标预算和第一个达标预算。interval_fit 的 compatible 及 null_compatible 分别检验留出预测和恒等预测是否落入可行区间。
- vision.py 使用 NASLib 的 eval_acc1es。仅纳入无空边且有卷积的单元，按有序标识 id，按无序算子清单 bag 分组。每个训练集只见两个任务的其他清单。第一轮可能已参考这些任务选特征，属于回顾性检验。task_bound 采用三任务均超过阈值的交集，task_transfer 每项在该任务内部过滤。绝对分差 0.000001 个百分点以内视为同分。
- verify.py 做主键关系、样本量、数值与图像检查。首轮大表从原始数据到中间文件的过程见上一轮归档，本包可直接从三张中间表起跑。每次重跑的脚本日志写入 results/。原始资料权利归各自来源。
