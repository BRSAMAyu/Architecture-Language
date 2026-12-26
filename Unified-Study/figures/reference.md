本图用于审查大型语言模型端点和同协议比较。查阅原 fig09_v4_split_axis_1950_2026_evolution.png、Epoch 逐模型评测与论文原表后，选择本目录 reference.png 的左右分栏配色，避免把零散跨协议的点拟成增长线。生成参考图所用提示如下。

Visual style reference only for a careful two-panel scientific figure in landscape 1.85:1, white canvas, premium journal typography, restrained blue-green, dark navy and amber. A wide left panel with a restrained log training compute vs benchmark scatter, tiny circular marks, soft grid, only a few leader labels and discrete size legend, no fitted line. Right panel narrow dot contrast plot on a symmetric horizontal axis showing model ordering changes under paired budgets, two rows of legend space. Align plotting frames and captions. Editorial scientific illustration only. No illustrative data or labels will be used as evidence, no numbers, no spurious data labels, no uncertainties, no decorations. Title "Training compute and evidence".

只借用层级、蓝绿琥珀三色与版式。禁止把参考图中的任何坐标和误差当成数据。

选择第一版参考图。最终 A 改用颜色区分规模、空实区分估算来源，保留原始数值的群聚。B 改为同一任务上两项相对差的配对点，不虚构置信区间。数据为 results/gpqa_all.csv 和 results/protocol_drift.csv。脚本 src/fig.py 生成 SVG、PDF 和 PNG。第一轮 1230px 预览发现指数缺字且标注遮点，已改数学排版和引线位置。第二轮 1050px 核查通过，散点相近的版本仍可能重叠，保留真实坐标。读数请查版本表。

配图 targets 再次核查已选的同一双栏参考图。给研究者的要点是各行能比较训练预算节省比例，任务阈值不同，不能跨行作绝对能力排名。保留左宽右窄、点标和顶部横线。以年份配对代替散点云，左图给出有来源的实际预算，右图共用倍数轴，不加虚拟精度条。图源见 results/targets.csv 和 src/targets.py。
targets 第一版已按 1040 px 检查。两列对齐，无裁切、重叠或缺字。横轴均为对数，右侧按每一行的两个原始预算直接相除。两项约 5.09 的结果来自独立计算，两个 4.98 共用同一对模型，不应独立计数。
