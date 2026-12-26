# 架构进步复算包

数据源为 BRSAMAyu/Architecture-Language 的 435d1fe7cce28c5af61757def89a21faa2b901e0 版本。本包只包含新计算的结果和复核脚本。运行脚本需要有权访问该仓库的本地副本。全部数字都可直接在 results 下查阅。没有训练步骤，无需 GPU。

在解压目录运行以下命令。推荐 Python 3.11 或 3.12。

```bash
python -m pip install pandas numpy scipy pyarrow
python analyse.py /path/to/Architecture-Language
python check.py
```

脚本核对读取的 Git 文件标识并重新生成 results。inputs.tsv 无表头，四列为本次索引、仓库相对路径、字节数、Git blob ID。部分行是报告参考表，未作为拟合输入。SQLite 采用只读模式。结果按原协议保留各自单位。只在观测之间插值，空格或 NaN 指无支持。以下清单解释输出的使用边界。

* history、dates、shards、frontier_ties 对应历史覆盖、目录、归档分片和相同名义成本的成品跨度。不能合计为实验数。sealed 按 run_id 去重，评估按分片联接。
* C4_frontier、C4_target、C4_scale、C4_windows、target_elasticity 是预算、目标、有限区间指数和分段敏感性。omit=0 为全宽度集合，其他值为排除的宽度。confirm 或 n=2 取连续两次评估中较差的损失，成本计至第二次。F 是作者 profiler 账，F6 是近似。C4_scale 删宽度时要求最优记录的最大实际预算至少在高预算的 90% 处。第一条达标记录按记录成本排序，多个同成本点的选择可影响曝光拆分。
* ladders、gap_counterfactual、gap_forecast 是损失差、保持起点差的反事实和大预算留出。gap_counterfactual 的 E 网格仅用于敏感性，各语料下界不能混用。share 为反事实指数差除以观测指数差，接近零的分母会产生极大值。gap_forecast 在候选点的实际 FLOPs 查询完整基线，早期训练值仅在不超过 10¹⁹ 的双方实测支撑内取用。预测损失的简单线性趋势与论文的共同下界幂律是不同假说。
* recurrence 的 linear 为指定预算下对 ln C 插值，best 为该上限内最低实测值，二者不等价。data 与 decay 两组存在重合，后者原表有舍入。
* openclip 是 35 个下游指标的首尾正确率。gain 和 per_doubling 乘 100 才是百分点。ttt 的单位是 bit/token，图读点只作近似分析。xLSTM_proxy 只展示按 6ND 且在该分组选项内择优的结果，候选数、长度计费和实际训练量不同。
* transfer、transfer_tasks、transfer_robust、task_summary、task_by_corpus、task_forecast、other_variants 依次记录两种倍率、匹配后任务差、稳健性、按任务汇总、跨语料预测和其他变体对照。正数表示候选答案 NLL 较低。六档基准点为 depth 10、12、14、16、18、20。through 与 after_incl 是 Vanilla 名义深度，分别含上、下边界。早期三档与较大三档按基准点划分，插值可能复用邻近的候选规模，不能作为完全独立的盲测。nll 是基线本身的难度，对其仅看相关。equal_val 是同预训练验证损失，equal_C 是同算力。
* local_read 由 E30 与 E32 原始逐配置记录统计。hit 是原协议达标，avg_first_capped 是 firstF 字段在失败时以 256 步矩阵成本封顶后的均值。该列与按第二次确认计费的仓库主估计有区别，报告只使用 hit。三个实验的不可达计数按原 three_gates 汇总。

数据记录含同一训练的多个检查点、同研究组变体、相关指标及重复跨度。这里的方向数与误差均为描述性统计。不存在对 1950–2026 全体系统或新架构的无条件效率预测。
