# 报告 15：单位算力智能与模型机制分析文献批判性综述及方法论定位

- **日期**：2026-12-26（Cycle 6 / Phase 2）
- **配套结构化数据库**：[mechanistic_efficiency_literature_matrix.csv](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/literature/mechanistic_efficiency_literature_matrix.csv)（`32` 篇核验文献：18 篇本地 PDF 原文核查 + 14 篇权威公开文献检索核验，零虚构数据）
- **核心问题**：其他研究者是如何比较模型架构差异、单位算力智能与内部机制的？为什么以“跑 Benchmark”和“事后拟合 Power Law”为主流范式的既有工作，无法直接回答“新架构在训练前如何预测其效率与适用数据模式”？我们这套受控因果实验与零查表计算图元语体系的独特科学价值是什么？

---

## 一、六大相关研究传统的全景梳理

| 研究传统 | 代表文献 | 核心测量对象 | 主要贡献 | 根本盲区 |
|---|---|---|---|---|
| **1. 算力最优缩放律** | Kaplan (2020), Chinchilla (2022), Muennighoff (2023), ViT-Shape (2023), Fine-Grained MoE (2024), Holistic MoE (2025) | 交叉熵损失 $L(N,D,C)$ | 确立 $N,D,C$ 幂律分配与重复数据阈值（$\sim 4$ epochs） | **只描述固定家族内部**；依赖事后拟合，不能跨范式（CNN/RNN/SSM/GDN/TF）零训练预测新架构 |
| **2. 算法进步元分析** | Hernandez & Brown (2020), Ho et al. / Epoch AI (2024) | 达标历史 FLOP 降幅（倍增/减半时间） | 量化 2012–2019 ImageNet **`44×`**（16 月倍增）、2012–2023 LM **8 个月减半**（CI: 5–14 月） | **严重混杂**：将架构、优化器、数据增强、调参预算与年代红利混在一起；无法剥离单一机制的因果贡献 |
| **3. 设计空间与 NAS 分布** | NDS (2019), NAS-Bench-201 (2020), MetaFormer (2022), SLM Trade-offs (2025), ArchSpace (2026) | 架构族误差分布 (EDF) / 受控小模型消融 | 强调比较“分布”而非单点 SOTA；证明宏架构（残差/LN/MLP）重要性 | 局限于单一模态（ImageNet/CIFAR/短文本）或狭小 CNN cell；缺乏跨范式通用图元语 |
| **4. 合成机制探针** | LRA (2020), Zoology/MQAR (2023), MAD (2024), RULER (2024) | 联想召回、复制、压缩、多跳追踪 | Zoology 发现 AR 解释约 **82%** PPL 差距、混合架构弥合 **97.4%**；MAD 用 6 个小合成任务筛选 >500 次运行并指导 StripedHyena | **缺乏反事实捷径审计与严格等 FLOP 核算**：正如我们 Cycle 5 在 `W2B/W3A/W4A` 上抓到并撤回的 `BoV*` 捷径（`0/248`），未经反事实门控的合成高分极可能是统计伪捷径 |
| **5. 内部机制与优化动力学** | Induction Heads (2022), Grokking DFT (2023), Edge of Stability (2021), $\mu$P (2022), Spectral Scaling s43 (2025) | 回路涌现、Hessian 锐度、谱容量、学习率转移 | 证明外部“涌现跳变”源自连续内部电路形成；`s43` 证明**同一架构换优化器容量幂律完全不同** | 高度依赖单个玩具任务或固定 Transformer；很少将锐度/梯度 SNR/秩/门控衰减直接映射为跨架构 $C_A(T,d)$ 效率定律 |
| **6. 压缩、MDL 与输入无关通用主义** | Blier & Ollivier (2018), LM Is Compression (2024), Perceiver (2021), No Free Lunch (1996) | 预序码长 (bit)、无损压缩比、跨模态通用注意力 | 从信息论统一“预测=压缩”；Perceiver 证明低偏置跨模态瓶颈可行；NFL 明确**对全分布平均时不存在免费午餐** | 信息论研究多评估预训练冻结模型或忽略训练 FLOP；未定量刻画真实结构化分布簇上的**通用性 vs 归纳偏置前沿** |

---

## 二、对主流 Benchmark 与既有论文范式的六大尖锐批判

1. **混杂配方与“冠军对比稻草人”偏差**：绝大多数新架构论文（含多项前沿 SSM/混合/MoE 报告）在不同学习率、数据混合比例、词表或实现细节下与旧基线比较。我们 Cycle 4 的零泄漏历史盲测已经给出铁证：跨越 2016→2017+ 的历史拼接跨领域桥接 Spearman 仅 **$\rho=0.118$（$p=0.463$）**，四格跨域交互中位幅度高达 **`3.40×`（`0.531 dec`）**，证明单纯堆砌异构论文表格无法识别架构本质效率。
2. **“等 Token 数”与“等训练 FLOPs”的长期混淆**：如 `Modern-MoE` 与 `LSTM`/`Transformer`/`GDN` 的单位字节算力成本 `c_byte` 相差数倍。固定 token 预算实质上在奖励高 `c_byte` 架构（隐藏了算力成本），而固定 FLOP 预算又会自动改变曝光字节数 $E=C/c_{\text{byte}}$。**不把二者同时拆开汇报，就永远无法区分“每字节学得更快”与“每次运算更便宜”。**
3. **未审计的合成任务捷径**：LRA、MQAR 与早期联想召回基准很少系统运行 `QSWAP` / `KSHUF` / `BoV*` 反事实门控。我们在 Cycle 5 亲手证明：哪怕看起来完全合理的 `S_mem_k{1..8}` 任务，也会被模型以 `Q_FLIP ≤ 0.4%` 的值多重集统计捷径彻底攻破（`0/248`），只有双射无放回 `S_mem_bij{4,8,16}`（`BoV* == log2(K)` 精确成立）配合严格联合门控，才真正测出了 `GDN-SD`（`13/16`）与 `Mamba-2-SD`（`8/16`）的本质差异。
4. **“按家族查表”的伪元语与 DAG 假深度陷阱**：现有架构综述（如 ArchSpace 2026）与部分设计空间分析仍依赖人工标签（“是否 RoPE”、“是否 MoE”、“是否残差”）。这些标签对全新命名变体完全失效。更隐蔽的是，我们在 Cycle 5 中发现 `41 AttnRes-TF`（Kimi arXiv:2603.15031）虽然原始 autograd DAG 最长路径达 `167`，实际 `W512` 性能却大幅落后（`2.4849`）——因为跨层 softmax 加权聚合制造了“假深度膨胀”，却没有增加任何序列化 2D 参数变换深度！
5. **忽略优化器-初始化耦合导致的“伪架构结论”**：`s43`（Spectral Scaling Laws）与我们 Cycle 5 的 `W5A/W5B` 共同揭示了一个被严重低估的真相：**架构表达能力 ≠ 梯度可达能力**。快衰减 `27 GDN` 与 `48 GDN-SD` 拥有 100% 相同的参数量、FLOPs 和计算图拓扑，仅改变一个标量门控偏置（使初始化 `125` 步保留率跨越 14 个数量级），`bij4/8/16` 绑定通过率就从 **`0/16` 飙升至 `13/16`**！不测量初始化雅可比视界与训练中梯度/门控动力学，就会把“鞍点陷阱”误判为“架构无能”。
6. **忽视“目标无关/跨模态普适性”的系统评估**：语言学界测 WikiText/Pile，视觉界测 ImageNet，表格界测 TabZilla（且常用 wall-clock 时间而非硬件无关的 `Ref-Ops` 浮点+比较算力拆分）。没有任何单一传统在**同一套无量纲比特与达标 FLOP 坐标下**同时回答：*哪一种计算机制最接近“输入无关的通用智能学习器”，它的最坏情况后悔值（worst-case regret）是多少？*

---

## 三、我们的研究方案相对于既有工作的独特科学价值

| 维度 | 主流 Benchmark / 缩放律论文 | 我们的受控因果研究协议（v0.2 → Wave 6） |
|---|---|---|
| **核心度量** | 固定算力/固定 token 的单一排行榜分数或 PPL | 统一达标训练成本 $C_A(T,d)$、$\Delta_{\text{experience}}$ 与等 FLOP / 等曝光双视角解耦 |
| **算力口径** | 常见 `6ND` 近似或 GPU 小时/吞吐量 | 三路 FLOP 对账门控（`<2%`，Wave 6 全员 **`0.000%`**）+ 经典模型 `Ref-Ops v0.2` 浮点/比较拆分 `[0.25, 1.0, 4.0]` |
| **反事实卫生** | 几乎不做任务捷径/因果干预审计 | 强制 `BoV*`、`QSWAP/KSHUF/DSHUF`、`S_hier_d3` 1/2 阶零互信息校验；**发现捷径立即全盘撤回** |
| **特征提取** | 人工架构名查表 / 事后拟合系数 | **零训练、零查表、改名精确不变（`max_abs_diff = 0.0`）**的计算图 + 雅可比视界 + 平移等变 + 选择性擦除探针（Primitives v2） |
| **机制诊断** | 只看最终 loss 或事后权重观察 | 同步采集训练中 `block_eff_ranks`、`layer_cos_drift`、`grad_snr`、`sharpness_rayleigh`、`ret125(step)` 与重量谱指数 $\hat\alpha$ |
| **科学目标** | 刷新 SOTA 或拟合家族内经验公式 | **预测未见架构的效率及其匹配/失配的数据模式**，并检验通向“输入无关通用智能”的物理边界 |

---

## 四、直接指向 Cycle 6 / Wave 6 的三大关键理论检验

综合上述 32 篇文献与 Cycle 5 证据，我们在 Wave 6 同时推进三个最具信息价值的检验：
1. **“输入无关终极架构” vs “No-Free-Lunch 归纳偏置前沿”**：在完全正交的 7 类数据模式（`W512`, `W2048`, `V`, `VP`, `S_mem_bij{4,8,16}`, `S_hier_d3`, `S_loc/S_het/S_mix` + 经典 CPU 基线）下，定量测量 `Modern-TF`、`Modern-MoE`、`GDN-SD`、`GDN-Attn-Hybrid`、`GDN-MoE-Hybrid`、`SSM-Attn-2L-Fix-SD`、`Looped-Modern-TF` 的**几何平均效率与最坏情况后悔值**，以及从 `V` 到 `VP` 破坏空间结构后的性能坍塌幅度。
2. **“假深度 / 选择性擦除 / 平移等变 / 梯度视界”能否实现真正的零训练跨任务预测**：用通过 `5/5` 单元门控的 [graph_primitive_extractor_v2.py](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/scripts/graph_primitive_extractor_v2.py) 检验四大突破点：`41 AttnRes-TF` 误差修正、`W512 ↔ W2048` LOTO 修复、`V ↔ VP` 预测，以及 `GDN-SD` vs `Mamba-2-SD`（`phi_key_coupling_mag` 相差 **`1,499×`**）与 `SlowDecay` 视界（跨越 **`14.5` 个数量级**）的物理判别。
3. **优化动力学与多轮重复数据税（Muennighoff 2023 跨范式扩展）**：通过 `WN_rep4`（`8×` 重复）和 `WN_rep16`（`2×` 重复）检验稀疏 MoE、权重共享 Looped TF、Dense TF、LSTM、Mamba-2、GDN-SD 与混合架构的数据重复退化率；并用 `W6_CPU_DYNAMICS` 检验快衰减模型是否永久困于梯度消失鞍点。
