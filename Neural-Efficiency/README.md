# 神经网络的单位训练算力效率 · 独立实证

[第五波独立审查](Report14独立复核.md) · [新实验与跨来源结果](跨来源标定.md)

[阅读当前结果](研究记录.md)　|　[任务分工](COORDINATION.md)　|　[NDS 与本机配对图](results/cifar.png)

**复算**　在本目录，使用 Python 3.12+、NumPy、SciPy、pandas、Matplotlib、PyTorch。只读脚本不执行训练。先运行 src/anchor.py、src/controls.py、src/predict.py、src/figure.py。原始 NDS 文件与来源清单位于 ../Empirical-Atlas/sources 及 ../Empirical-Atlas/data。独立实验读取 data/eXX 下的归档。运行 src/evaluate.py、src/cost.py、src/followup.py、src/contrast06.py、src/paired04.py、src/textstats.py。先生成基础结果再运行后续比较。多轮 GPU 实验未结束时不将不完整种子作为完整条件。

**数据字典**　data/nds100.npz 包含 job、error_pct（每行 100 个逐轮测试错误率百分点）及来源压缩包哈希。data/nds_index.csv.gz 的 row 是从零开始的矩阵行号。results/nds_pairs.csv.gz 保留两侧模型编号、参数、训练成本代理与达标轮次。results/forecast.csv 为防止宽深组合泄漏的分组外推。results/eXX_meta.csv.gz 保存结构、种子、步成本和样本顺序哈希。curve 表中 val、test 为 bit/标签，ve、te 为错误率比例。E04 输出中的 error 为比例，e04_pairs 的 gap 为百分点。首达表的 prev_grid_F 是前一观测预算，不能当作未知连续曲线的严格下界。交互的区间均为种子级百分位区间，不代表跨任务置信区间。未达到的对照保留缺失值。

**复用**　protocol*.md 保留各项设计及后续修订的动机。src/experiment.py、residual.py、projected.py、cifar.py、subset.py、accelerated.py、bridge.py、text.py、letters.py 分别为 E01–E09。src/frozen_zoo.py 复制自 ATG 已有模型定义并固定版本。src/mirror.py 只用已认证 SSH 读取已完成的不可变记录与哈希，不保存凭据。训练包只在特定实验目录中运行，不能将训练启动脚本当作分析依赖。没有清除任何远端唯一记录。启动脚本用于追溯当时命令，不能在未知资源分配下盲目重启。

**局限**　CPU 分支保存逐步损失、梯度摘要、最终权重和逐样本终点预测。未保存每步完整优化器状态，不支持任意中间步精确恢复。E04、E07 包含分段恢复点。CIFAR 独立训练资料的原始哈希与 ATG 的 V 数据一致。E04 用 check04.py 另以 BF16 原始评估精度重算，precision.json 保存重评分结果。其余 CPU 切分来自 Training-History。E01 在 8×8 Fashion、OptDigits 上使用局部 2×2 块，PenDigits 分成八个时间位置，每位置包含坐标对，随机打乱是预先固定的单一置换。

E08 和 E09 采用 Training-History 的 Shakespeare 数据，8 个字符预测下一个。E10 使用 WikiText-103 中的 8 字符任务，E11 对照 8×8×3 的 CIFAR-10 和相同字符协议。E12、E13 为冻结权重探针。src/stop.py 按验证集重算选择结果，src/bridge_results.py 检查 E07 跨来源记录，src/letterstats.py 统计 E09。src/initial.py 依赖 E12 及完整停止规则结果。目录 E01 在服务器上命名为 results，本地保存在 data/e01。原始 NPZ/PT 归档只在哈希匹配后纳入镜像清单。请勿混用 ATG 公开训练与复现实验的算力账。

**续算**　src/matched.py 复算 E10/E11 相同预算上限和测试上下文去重。src/transport_analysis.py 处理 E13，src/bytescore.py、src/decompose.py 按顺序处理 ATG 封存的 W512 测试曲线。src/analyze14.py、src/analyze15.py、src/analyze16.py 为统一混合模块、顺序干预和截断反向。E14–16 的 ref 是训练操作代理，mm 为矩阵 FLOPs。按每训练样本计，长度 8、宽度 h、输入维度 d、类别 k。输入线性投影计 4×8dh，后续混合、前馈和全位置读出计 6×(M+32h²+8hk)。混合 M 依次为线性位置 64h、3 核卷积 24h²、RNN 16h²、LSTM 64h²、注意力 32h²+128h。标量操作与更新分别保留 elem 和 update。归一化、激活、softmax 和 AdamW 均按公开在 src/operators.py 中的固定费率折算。模型自带的位置嵌入单独学习。随机种子用作配对索引。E14–16 保存终点权重、最终逐目标预测和损失、检查点的平均验证和测试损失、逐步训练损失和首尾层梯度范数。未保存中途所有逐样本预测。

**版本**　../ATG-v02-review/ATG-v0.2-独立终审.md 审的是原始启动包。data/atg/snapshot/server_8h_v02 是本轮运行期间另存的版本。现有 runner 已将优化器项改为每步一次，live_analyze 对 W 使用 nll_bits 且只取 sealed 的 self 测试。两份文件不能混作同一版本。本工作在该导出上独立读取 nll_bits，核对每步成本与曝光记录。不能据此为旧版的全部指标或当前版本全部计数作保证。

**干预与复核**　src/rank14.py、src/score14.py 分别给出曝光敏感性和目标达标积分。src/ceiling.py 计算逐轨迹精度上限并检查学习率反转。src/atg_audit.py 针对固定快照做预算复核。src/analyze17.py 到 src/analyze20.py 按数字顺序复算，E19 需要 data/e19.tgz。src/panels.py 需要相邻目录 Training-History。src/bridge_summary.py 在 E07 的 48 条全部齐备时执行。src/seal.py 写入逐批收据及 SHA256SUMS，逐条对照已镜像的训练记录。E12、E13、E19 计数为测量组合数或复核的既有训练记录数，不与训练相加。文件名带 next 的启动脚本为历史记录，其中 E16 的等待锁曾在 E15 真正开始前释放，运行时暂停本组 E16 工作进程并在 E15 结束后继续。未重开或丢弃相应训练。E18 及以后必须同时通过上批文件数和进程锁。此说明用于复现本次排程，复算结果不需要启动训练。

**验收**　[逐批收据](results/receipt.csv)、[遥测采样](results/utilization.csv)、[分析与源文件校验表](SHA256SUMS)。src/final01.py 增补 CIFAR 七档和初始梯度诊断，src/bridge_summary.py 依赖 src/bridge_results.py，src/analyze21.py 校验所有平移评估与原始权重归档的关联。src/analyze20.py 对应只修改直接反向路径的 E20。源程序按批次单独保存。可在本目录执行 `shasum -a 256 -c SHA256SUMS` 复核收据和派生文件。训练归档的散列逐文件位于 data/eXX/checksums.json，收据列出这些清单本身的哈希。E12、E13、E19 的原始测量分别在三个 tgz 包里。仅运行分析时不要启动任何 next 或 start 脚本。

## 第五波复核与后续独立实验

先读 [Report 14 独立复核](Report14独立复核.md) 与 [跨来源标定](跨来源标定.md)。此处为独立研究目录。旧版收据保存在 SHA256SUMS-v1，适用于追加导航前的快照。

- 首波恢复的原始输入是 data/r14_fix/original 中的主库、WAL 和 remote.sha。依次运行 src/audit_receipts.py、src/recover14.py、src/r14_match.py、src/tiny14.py、src/review14.py、src/r14_identity.py。指标和清单小文件已存入 data/r14_fix/blobs。src/r14_match.py 另会访问相邻 ATG 目录的原始样本归档。运行时不要打开或改写 original 下的 SQLite 文件。src/recover14.py 在临时副本上合并。恢复库与报告均不覆盖 ATG。
- E22 至 E24 从 src/replication_floor.py、src/window24.py、src/uncertainty24.py 开始，随后是 src/factorial_results.py 与 src/predict23.py。src/response.py 须在对应数据环境运行，复算不需要重新测量。E22 有两个实际运行版本，前两条完成记录用 factorial_v1.py。随后配额不足发生在另一任务开始阶段，修改内存分配并跳过已完成项，保存两版哈希。
- E25 原件 data/nb101/nasbench_full.tfrecord 的 SHA-256 为 3d64db8180fb1b0207212f9032205064312b6907a3bbc81eabea10db2f5c7e9c。用 protobuf 与已保存的 metrics.desc，依次运行 src/nb_read.py、src/nb_cost.py、src/nb_effect.py、src/nb_route.py。full.npz 的 score 轴顺序依次为图、日程、重复、初始/中段/末尾、训练/验证/测试准确率。counts.csv.gz 的 mat 为每训练样本的矩阵 FLOPs 代理，mac 为每次前向 MAC。nb_effects.csv 的 gain 为少路径减多路径或短链减长链的错误率百分点。文档表格为易读，使用相反方向。
- E27 运行 src/analyze27.py。E26 与 E28 由 src/collect_pending.py 在本轮等候已完成的记录，分别调用 src/confirm26.py 与 src/predict28.py，最多检查 62 轮。只有完整且通过哈希校验的结果才可纳入。监测日志 data/receipt26.log 可能随运行变化。上述分析脚本均从此目录运行。服务器上的训练启动脚本仅用于核对，不能作为复算命令。

src/depth14.py 复算图深度的条件关联。src/seal_progress.py 逐项核对新批次收据，生成本次 SHA256SUMS。持续写入的日志与不完整批次不进固定快照。多数逐样本内容以批次哈希索引或运行数据库中的内容地址记录，避免重复写入。
