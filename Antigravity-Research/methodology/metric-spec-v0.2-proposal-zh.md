# 单位训练算力智能度量规范 v0.2（合并建议稿 · 供与 Codex 双向核对）

**版本**：`v0.2-proposal`　·　**日期**：2026-12-26　·　**状态**：非训练阶段全部准备完毕，待用户拍板冻结后启动 2× RTX 4090 A 级实测。

> 本规范在不推翻 Codex [《单位训练算力智能度量规范 v0.1》](file:///Users/a/research/CGI%20asset/Architecture-Language/%E5%8D%95%E4%BD%8D%E8%AE%AD%E7%BB%83%E7%AE%97%E5%8A%9B%E6%99%BA%E8%83%BD%E5%BA%A6%E9%87%8F%E8%A7%84%E8%8C%83-v0.1.md) 严谨骨架（后验等价类、A/B/C/D 证据分级、Fubini 对偶思想、四格跨域交互检验、极小极大精度界）的前提下，针对 **4 处实测与数学漏洞** 进行精确升级，并如实修复我方 Cycle 3 中被 Codex §7.2 指出的全部 4 处实现缺陷。

---

## 一、对 Codex `v0.1` 的双向审计摘要

### 1.1 我方完全接受并已在本轮修复的 4 项 Codex §7.2 批评
1. **斜率换算倍数 ≠ 直接实测倍数**（§7.2 #1）：已新建 [audit_mechanisms_v02.py](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/scripts/audit_mechanisms_v02.py)，将 Vaswani 表 3(A) 的 `MHA h=8 vs h=1` 拆分为 `direct_metric_delta = -0.1046 bit/token`（A 级直接事实）与 `compute_mult_grade = C_slope_scenario`（斜率 0.22 情景 `2.14×`，范围 `[1.46× @0.44, 4.56× @0.11]`）。
2. **桥接连通 ≠ 跨域真对齐**（§7.2 #2）：已在 [run_v02_alignment_and_audits.py](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/scripts/run_v02_alignment_and_audits.py) 中实装 Codex §7.1 四格交互检验 $\delta=(z_{At}-z_{Bt})-(z_{Au}-z_{Bu})$，并按 `evidence_grade` 分层求解。修正 `eva`/`eval` 与语言域 `DARTS`/`ENAS` 正则误归类后，在 **`9` 组跨域四格检验（`7` 对共享家族）**中，中位 $|\delta|$ 为 **`3.40×`**（P90 为 **`11.29×`**），符号反转率 **`11.1%` (`1/9`)**，仅 **`22.2%` (`2/9`)** 通过 `2×` 等效容差。
3. **查表先验 ≠ 计算图自动提取**（§7.2 #3）：已编写零名称、零查表的 [graph_primitive_extractor.py](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/scripts/graph_primitive_extractor.py)，在 19 个可执行 PyTorch 拓扑上通过改名不变性（`max|diff| = 0.0`）及 7 项拓扑区分测试；旧 `ARCH_PRIMITIVES` 已在主库中显式重命名并标注 `primitive_source = "expert_prior_family_table"`。
4. **pre-2016 时间折桥接泄漏与正则碰撞双重清除**（§7.2 #4）：已改为纯函数 `run_bridge_on_subset(df_sub)`，确保 `year <= 2016` 训练折零接触任何 2017 年后数据，并修复了 `eva`/`eval` 正则误将 2013/2015 PTB 文本模型归入 `ViT` 造成的伪提前泄漏。彻底清除两者后，相对全库参考 $\rho: 0.709 \to \mathbf{0.147}$（$p=0.358$，方向准确率 `54.8%`），相对完全隔离的 post-2017 桥接 $\rho = \mathbf{0.118}$（$p=0.463$，方向准确率 `53.9%`），揭示旧版合并虚高达 **`+0.561 ρ / +21.5 pp`**。

### 1.2 对 Codex `v0.1` 的 4 处实质性修正
1. **§4.4 窗口删失导致排名反转**：原表 $[1,2,4,8]$ 上 B (`62.5`) > A (`50.0`)；仅将窗口下扩 3 档至 $[0.125,\dots,8]$（假设 A 在 `0.125` 已达低目标），立刻翻转为 **A (`50.0`) > B (`35.71`)**；上扩至 `64` 则 B 领先从 `0.5` 档暴涨至 `2.0` 档。根源是将 $C=\infty$（不可达硬上限）强行定价为虚拟档 $c_{\max}2^h$。
2. **硬阶跃 $Z_{Atkj}=\mathbf{1}\{L\le d\}$ 导致未决麻痹**：在 $m=8,h=1$ 网格上，每行只要 1 格置信带跨阈值，未决宽度即达 `12.5` 分，恰好淹没 `2×` 真实算力提速。
3. **线性阈值 $\rho_k\in\{0.25,0.50,0.75,0.90\}$ 压缩前沿分辨率**：2017 年后模型主要在 $s\in[0.80,0.98]$ 竞争，需改用有上限截断的对数残差目标档 $1-2^{-k}$。
4. **单一状态边界 $I(E;S_{\text{train}})$ 对序列与优化机制失明**：现代网络权重容量 $b_G(S_{\text{param}})$ 远大于任务 $R_{E,T}$，无法区分 Plain vs ResNet 或 Transformer vs Mamba；必须拆分出**工作记忆边界** $I(X_{<t};H_{\text{work}})$ 并接入优化/有效自由度项。

---

## 二、v0.2 冻结主度量：同源双输出体系

从同一批密集预算学习曲线 $L_{A,t}(c)$ 中同时输出两类量，绝不混用：

1. **宏观全景双维分（消除窗口反转与未决麻痹）**
   - **可达覆盖率** $R_A^{\text{reach}}(c_{\max}) = \sum_{t,k} w_t v_{tk}\,\mathbf{1}\{\min_{c\le c_{\max}} L_{A,t}(c)\le d_{tk}\}$：单独呈现「能不能解」（暴露 $C=\infty$ 表达上限）。
   - **连续对数预算曲线下面积**
     $$\text{AUC}_A = \sum_{t} w_t \cdot \frac{1}{\log_2(c_{t,\max}/c_{t,\min})} \int_{\log_2 c_{t,\min}}^{\log_2 c_{t,\max}} \operatorname{clip}\!\big(s_{A,t}(2^x),\,0,\,1\big)\,dx$$
     目标难度权重采用截断对数残差档 $1-2^{-k}\ (k=1,\dots,6:\ 0.50, 0.75, 0.875, 0.9375, 0.96875, 0.984375)$，仅作为难度档位而非 bit。
2. **精测与 1% 验收轴（满足 Codex §8 极小极大界）**
   - 在曲线穿越指定阈值 $d_{tk}$ 的局部区间加密检查点，确保包络比 $u/l \le 1.0202$（最坏相对误差 $\le 1\%$），报告精确达标成本区间 $C_A(t,d)\in[l,u]$ 与成对倍数 $M_{A:B}(t,d)=C_B/C_A$。
   - 若无法达成 $u/l \le 1.0202$，只报告区间，绝不宣称通过 1% 验收。

---

## 三、冻结跨范式算力协议：`Ref-Ops v0.2`

- **神经网络**：精确 `FlopCounterMode`（含前向+反向+重算+稀疏路由实际激活分支）。实测非浮点元素级/比较操作开销 $<2\%$，故 `Ref-Ops v0.2` 与精确 FLOPs 高度一致。
- **传统机器学习（树/随机森林/GBDT/朴素贝叶斯）**：将从零训练操作拆分为浮点部分 $F$ 与比较/排序/计数部分 $K$，主轴取 $1:1$（`ref_ops_v02 = F + 1.0 * K`），**强制同步报告** `cmp:FLOP = 0.25` 与 `4.0` 敏感性带；惰性学习（k-NN）单列测试期代价，不计入参数训练 FLOPs。
- **额外资源账**：显存/KV 读写字节、工作记忆元素数、总参数/激活参数、调参总搜索预算 $C_{\text{all}}$ 独立列报。

---

## 四、双边界信息论 + 三支柱风险方程 + 自动图提取

将 Codex §9.1 的合并-读出分解与 §9.2 的偏差-方差反转统一进同一训练前分析框架：

$$
L_A(C) - L_{\Theta E}
= \underbrace{\Delta_{\text{cap}}(G, T)}_{\substack{\text{参数容量 }I(E;S_{\text{train}})\\ \text{工作记忆 }I(X_{<t};H_{\text{work}})\\ \text{及共享偏差 }\tau^2}}
+ \underbrace{\Delta_{\text{stat}}(G, T, N)}_{\text{有效自由度 }d_{\text{eff}}(G)/N}
+ \underbrace{\Delta_{\text{opt}}(G, U, C)}_{\text{DAG 路径 }L_{\max}, r_{\text{res}}\text{ 与条件数}}
$$

训练前结构特征统一由 [graph_primitive_extractor.py](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/scripts/graph_primitive_extractor.py) 直接从可执行计算图与 `autograd DAG` 读取：
- `phi_share_graph` = $\log_{10}(\text{有效权重复用次数})$（同时捕获空间卷积共享与循环权重绑定）；
- `dag_r_res` & `phi_depth_graph` = 输入 `x` 至输出 `out` 的最长/最短路径比；
- `phi_route_graph` = 动态激活×激活双线性混合占总混合 FLOPs 比例；
- `phi_work_state_ratio` = 跨序列切面工作记忆元素数的对数归一化容量；
- `phi_sparse_graph` = $\log_{10}(P_{\text{total}}/P_{\text{active}})$（真实稀疏分发追踪）；
- `attn_subspace_rank_ratio` = $1 / H$（注意力子空间切分粒度）。

**硬验收标准**：除 1% 成本预测目标外，**机制方向反转命中率**（如共享有利/有害反转、短预算 TCN vs 长预算 Transformer 反转、纯 SSM vs Hybrid 检索反转）作为并列硬验收指标。

---

## 五、就绪待启动：2× RTX 4090 A 级机制基准与双峰执行包（`Server-8h v0.2`，当前暂停）

> **当前状态**：SeetaCloud 2× RTX 4090 服务器保持**完全暂停**。基于 Codex `Server-8h` 完成 6 项核心修订并已通过 10/10 离线门禁的完整可执行包见 **[experiments/server_8h_v02/README.md](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/experiments/server_8h_v02/README.md)**（`41` 模型含 `41 AttnRes-TF`、`176` 主力 GPU 轨迹 + `12` CPU、`3` 个正交精确贝叶斯世界 `S_loc/S_het/S_mem`、分片 Parquet `archive_v02.sql`、精确存储预估 `39.84 GB`）。

- **18–20 个标志性机制（1958–2026，同一从零训练协议）**：
  - 经典与早期：Perceptron/Linear、NaiveBayes、CART/GBDT、RBF/SVM、MLP
  - 视觉与空间：LeNet-5、AlexNet、PlainCNN-34 vs ResNet-34、ConvNeXt、ViT/DeiT、CAFormer
  - 序列/混合/稀疏/循环：Vanilla RNN、LSTM、Transformer（`h=1,8,16` & SwiGLU）、RetNet/RWKV-style、Mamba-2-style、Gated DeltaNet-style、3:1 Hybrid SSM+Attn、Sparse MoE (`8E top-2`)、Looped Transformer (`R=4`)、AttnRes Transformer
- **5 类可控合成世界（可精确计算 $L_0, L_E, R_{E,T}$）+ 3 个真实锚定任务**：
  1. 局部平移共享世界（低/高异质度 $\tau^2$ 双对照，检验 §9.2 反转）
  2. 条件键值检索世界（变化距离与属性数 $n$，检验 $b_{\text{work}} < R_{\text{query}}$ 下界）
  3. 异质分段切分世界（树/MoE 优势区）
  4. 层级组合/深度信用分配世界（Plain vs ResNet vs AttnRes）
  5. 动态状态更新世界（Delta 规则 vs 固定衰减 vs Full Attn）
  6. 真实锚点：`CIFAR-10/100`、`WikiText-103 / FineWeb-Edu 子集`、`OpenML-CC18 代表子集`
- **四格跨域标定矩阵**：选取代表性架构在合成/真实、视觉/语言/表格之间交叉复测，实测 $\delta=(z_{At}-z_{Bt})-(z_{Au}-z_{Bu})$，并与历史 B/C 级曲线误差预算闭环。
- **密集检查点策略**：在预设目标阈值 $1-2^{-k}$ 穿越带内将 FLOPs 检查点间隔加密至 $\le 2\%\text{–}5\%$，同时提供连续 AUC 与精测 $C_A(t,d)$。
