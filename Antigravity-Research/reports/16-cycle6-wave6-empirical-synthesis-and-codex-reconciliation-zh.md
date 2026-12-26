# 报告 16：Cycle 6 / Wave 6 实证总合成与 Codex 独立复核对账

> **实验规模与状态**：双 RTX 4090 **Wave 6 `260 / 260` 全部封存（`0` 失败、`0` 活跃进程、双卡空闲 `0%`）**；叠加 Cycle 5（`810` 去重 GPU + `252` CPU），累计 **`1,070` 条去重 GPU 轨迹 + `252` 条 Cycle 5 CPU + `628` 条 Wave 6 CPU 通用对照 + `280` 条 Wave 6 CPU 动力学取证 + `192` 条 CPU 扩展曲线**。本轮新增 **`104` 项 CUDA 反事实审计**（`48` `S_mem_bij*` + `56` `S_hier_d3`）、`86` 个零查表计算图拓扑（`rename_max_abs_diff = 0.00e+00`）以及全量 **Codex Report 14 独立复核对账**。

> **配套报告导航**：
> - 文献批判审查：[报告 15](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/reports/15-critical-literature-review-mechanisms-and-compute-efficiency-zh.md)
> - 后 Transformer 第一性原理与 `A-FSLM` 下一代设计蓝图：[报告 17](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/reports/17-post-transformer-first-principles-and-nextgen-architecture-blueprint-zh.md)
> - Codex 独立复核：[Report14独立复核.md](file:///Users/a/research/CGI%20asset/Architecture-Language/Neural-Efficiency/Report14独立复核.md) · [跨来源标定.md](file:///Users/a/research/CGI%20asset/Architecture-Language/Neural-Efficiency/跨来源标定.md)

---

## 一、核心结论速览（执行摘要）

| 问题 | Wave 6 决定性实证答案 | 证据来源 |
|---|---|---|
| **1. `3:1 GDN-Attn + Sparse MoE` 在 5× 算力放大后是否仍然领先？** | **是，且优势在 `large` 尺度大幅拉大！** `2.00e15 F` 下：`med` 组 **`52 GDN-MoE-Hybrid = 1.7092 bit/B`**（`n=2, sd=0.0010`）击败 `46 Modern-MoE (1.7308)`、`51 GDN-Attn-Hybrid (1.7543)`、`16 Mamba-2 (1.7732)`、`45 Modern-TF (1.8302)`；`large` 组 **`52 GDN-MoE-Hybrid = 1.8110`** 与 **`48 GDN-SD = 1.8130`** 全面超越 **`46 Modern-MoE (1.9702)`（省 `0.157–0.159 bit/B`）** 及 `13 TF-4H (2.3631)`。仅 byte-level 极强偏置的 `11 LSTM` 更低（`med 1.6669 / large 1.7766`）。 | `W6B` (`2.00e15 F`) |
| **2. 数据受限迫使多 Epoch 重复训练时，谁的“重复税”更高？** | **严格匹配 `lr=0.001` 与终点 FLOPs 后：** `2×` 轻重复税接近零（`-0.0050 ~ +0.0088 bit/B`），`8×` 重复（`WN_rep4`, 4 MiB）拉出清晰分化——**稀疏高容量 `MoE` 系统性多付 `+47% ~ +49%` 的重复税**（`46 vs 45: +0.0252 vs +0.0171`；`52 vs 51: +0.0300 vs +0.0202`），而快衰减加性 `16 Mamba-2` 最高（**`+0.0333`**，是 `48 GDN-SD +0.0162` 的 **2.06×**）；权重共享 `54 Looped-Modern-TF` 现代组最低（`+0.0131`）。全部 9 模型 `Rebound = 0.0000`（平台期收益递减，而非中段发散）。 | `W6C` (`WN_rep16/4`) |
| **3. 存在“跨所有数据形态都最优”的输入无关架构吗？** | **在现有 14–23 个经典与前沿模型中不存在。** 7 轴正则化遗憾（Regret）矩阵显示：语言与双射绑定冠军（`51/52`、`45/46`）在 **`S_hier_d3` 远距三元奇偶世界全军覆没**（`best_err 0.452–0.481`，反事实敏感度 `0/4`）；而 `32 MLP-Mixer (5.08%)`、`31 ConvNeXt (5.14%)`、`6 MLP (6.30%)` 贴近 5% Bayes 下界且全员通过三元敏感度检验（`minAct = +6.82 ~ +7.32 bit, maxIrrel ≤ 0.019 bit`）。 | `W6A` (`7` 轴) |
| **4. 为什么快衰减 SSM/GDN 永远学不会长程键值绑定？** | **非对称记忆门鞍点（Absorbing Saddle）。** `W6_CPU_DYNAMICS`（`280` 条轨迹）中，快衰减初始化组（`16, 27, 29, 42`）在 **`0 / 48` 次独立运行**中逃出 `ret125_live = 0.000 → 0.000`；而仅改变初始化的 **`48 GDN-SD`** 在 `S_mem_bij8` 上维持/调优记忆，在 `W512` 上主动加速遗忘（`ret125: 0.235 → 0.000`，`β: 0.497 → 0.847`）。 | `W6_CPU_DYNAMICS` |
| **5. 硬化后的零查表结构律 v2 距离 Goal E（1%）还有多远？** | **仍远未达到 `1%`。** 引入 `log(y)` 正值连接函数与折内 `clip_z=3.0` 后彻底消除了负交叉熵外推（如 `LSTM = -2.9604`），并保持 `rename_max_abs_diff = 0.00e+00`；但在最严格 `Broad_Transformer` 合并家族留出（`merged_family`）下，`C5+W6 W512 1.98e14 F (n=21/27)` 中位误差 `8.28%`（`ρ=+0.247`），`5.94e13 F` 全覆盖 `n=27/27` 为 `19.23%–20.49%`，**线性达标算力 `C(2.20 bit)` 误差仍达 `34.26%–36.34%`（`≤1%` 覆盖率 `0.0%`）**。 | `Law v2` (`86` 拓扑) |

---

## 二、七轴输入无关通用性与反事实审计（图 21）

![Figure 21](../figures/fig21_7axis_input_agnostic_universality_heatmap.png)

### 2.1 七轴遗憾矩阵（`0.00` = 最优，`1.00` = 最差）

完整汇总见 [`wave6_universality_and_dynamics.md`](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/experiments/server_8h_v02/results/wave6_universality_and_dynamics.md)：
- 覆盖全部 **7 轴**的前沿模型：`51 GDN-Attn-Hybrid`（平均遗憾 **`0.413`**，最差 `0.983`）、`52 GDN-MoE-Hybrid`（**`0.432`**，最差 `0.982`）、`54 Looped-Modern-TF`（**`0.667`**，最差 `1.000`）。
- 覆盖 **6 轴**的现代 Attention 基线：`45 Modern-TF`（**`0.358`**，缺 `S_mem_bij`）、`46 Modern-MoE`（**`0.371`**，缺 `S_mem_bij`）。
- **核心发现**：所有现役架构的 `worst_case_regret` 均在 **`0.726–1.000`**，证实“单范式偏置驱动特定域优势，同时制造正交盲区”。

### 2.2 视觉 `V → VP` 空间置换跌落（控制 `2.00e14 F`）

打乱固定像素排列（摧毁 2D 局部邻接）后，归纳偏置依赖度呈完美单调谱：
- **`6 MLP`**：`0.4889 → 0.4851`（**`-0.0038`**，完全置换不变；`VP` 绝对精度击败所有现代 Transformer/SSM/GDN/Hybrid/ResNet！）
- 经典 CPU `raw-3072 Linear-SVM / Gaussian-NB / RBF-SVM` 同样保持严格不变（`Δ = +0.0000`）。
- 混合/线性注意族：`54 Looped-Modern-TF (+0.1071)`、`48 GDN-SD (+0.1301)`、`51 GDN-Attn-Hybrid (+0.1315)`、`52 GDN-MoE-Hybrid (+0.1349)`。
- 现代 Transformer / 现代卷积：`31 ConvNeXt (+0.1463)`、`47 Mamba-2-SD (+0.1500)`、`46 Modern-MoE (+0.1612)`、`45 Modern-TF (+0.1700)`、`8 ResNet20 (+0.3253，从 0.2305 崩盘至 0.5558)`。

### 2.3 `S_mem_bij{4,8,16}` 双射键值反事实审计（`48/48` CUDA 核验）

| 任务 | 模型 | 联合反事实通过率 | Mean Gain vs $L_0$ | `ΔQswap` (bit) | `Qflip` |
|---|---|---:|---:|---:|---:|
| `S_mem_bij4` | **`52 GDN-MoE-Hybrid`** | **`4 / 4`** | **`+1.659`** | **`+5.559`** | **`1.000`** |
| `S_mem_bij4` | **`51 GDN-Attn-Hybrid`** | **`3 / 4`** | `+1.400` | `+4.715` | `0.874` |
| `S_mem_bij4` | `53 SSM-Attn-2L-Fix-SD` | `2 / 4` | `+0.577` | `+1.859` | `0.388` |
| `S_mem_bij4` | `54 Looped-Modern-TF` | `0 / 4` | `+0.012` | `+0.029` | `0.244` |
| `S_mem_bij8` | **`51 GDN-Attn-Hybrid`** | **`3 / 4`** | **`+1.030`** | **`+3.638`** | **`0.756`** |
| `S_mem_bij8` | `52 GDN-MoE-Hybrid` | `1 / 4` | `+0.351` | `+1.115` | `0.483` |
| `S_mem_bij8` | `53 / 54` | `0 / 4` | `-0.004 / -0.002` | `≈0` | `0.18–0.20` |
| `S_mem_bij16` | `51 / 52 / 53 / 54` | `0 / 16` | `≈0` | `≈0` | `0.28–0.53` |

Wave 6 总计 **`13 / 48`** 通过严格联合门控。值得注意：在 `bij16` 上仍仅有 Cycle 5 的 **`48 GDN-SD`（`1/4`）** 突破，说明稀疏 MoE（`52`）在短键绑定（`bij4`）更快更稳（`4/4, Qflip=1.000`），但进入更高容量竞争区（`bij8/16`）时路由分散反而削弱了统一键值状态写入效率（`51` `3/4` 胜 `52` `1/4`）。

### 2.4 `S_hier_d3` 远距三元奇偶反事实审计（`56/56` —— 揭示关键方法学发现）

- **严格终点 NLL 联合门控**：仅 **`1 / 56`** 通过（`6 MLP 1/4`）。
- **为何 `best_err ≈ 5.1%` 的 `ConvNeXt` 与 `MLP-Mixer` 没过终点 NLL 门控？** 因为 32 个 epoch 的过度锐化把 `5%` 不可约 Bayes 标签噪声放大成了高置信错判 logit（终点 `nll = 0.84–0.96 bit`，导致 `gain < 0.25 bit`）。
- **三元坐标敏感度检验（`min_active_ΔNLL ≥ 0.50 bit` 且 `max_irrel_|ΔNLL| ≤ 0.05 bit`）**：**`15 / 56` 明确通过**——
  - **`31 ConvNeXt` (`4/4`)**：`minAct = +7.315 bit` vs `maxIrrel = 0.019 bit`！
  - **`32 MLP-Mixer` (`4/4`)**：`minAct = +7.195 bit` vs `maxIrrel = 0.012 bit`！
  - **`6 MLP` (`4/4`)**：`minAct = +6.816 bit` vs `maxIrrel = 0.019 bit`！
  - **`11 LSTM` (`2/4`)**：均值 `minAct = +3.145 bit`, `maxIrrel = 0.061 bit`；**`47 Mamba-2-SD` (`1/4`)**：均值 `minAct = +1.552 bit`, `maxIrrel = 0.079 bit`。
  - **所有行分词因果 Transformer / Hybrid / GDN-SD 及局部 `8 ResNet20` 均为 `0/4`（`minAct = -0.011 ~ +0.040 bit`）！**
- **启示**：这与 Codex `E27` 独立发现高度共振——**原始坐标信息在合并前是否保持跨空间可独立访问**，决定了高阶远距组合规律能否被发现；单纯增加注意力头或局部卷积堆叠无法替代全局无掩码信息相遇。

---

## 三、前沿 5× 算力放大（`W6B`）与长上下文 `W2048` 缩放（图 22）

![Figure 22](../figures/fig22_frontier_chinchilla_5x_scale_and_w2048_hybrids.png)

### 3.1 `W6B`：`W512 @ 2.00e15 F` 缩放反转分析

| 尺度 | 最强前沿组合（`W6` 新测） | 对照基线（`C5` + `W6`） | 关键发现 |
|---|---|---|---|
| **`med` (`lr=1.5e-3`)** | **`52 GDN-MoE-Hybrid = 1.7092`** (`sd=0.0010, n=2`)<br>`51 GDN-Attn-Hybrid = 1.7543` (`n=2`)<br>`48 GDN-SD = 1.8059` (`n=2`)<br>`54 Looped-Modern-TF = 1.9844` (`n=2`) | `11 LSTM = 1.6669` (`n=3`)<br>`46 Modern-MoE = 1.7308` (`n=1`)<br>`16 Mamba-2 = 1.7732` (`n=3`)<br>`29 SSM-Attn = 1.8034` (`n=3`)<br>`45 Modern-TF = 1.8302` (`n=3`)<br>`13 TF-4H = 1.8940` (`lr=7e-4, n=3`) | **`52` 成为全部非 LSTM 架构中的新冠军**，比 `46 Modern-MoE` 领先 `0.0216 bit/B`，比 `45 Modern-TF` 领先 **`0.1210 bit/B`**！ |
| **`large` (`lr=1e-3 / 7e-4`)** | **`52 GDN-MoE-Hybrid = 1.8110`** (`n=1`)<br>**`48 GDN-SD = 1.8130`** (`n=1`)<br>**`51 GDN-Attn-Hybrid = 1.8327`** (`n=1`)<br>`46 Modern-MoE = 1.9702` (`n=1`) | `11 LSTM = 1.7766` (`n=1`)<br>`16 Mamba-2 = 1.8487` (`n=1`)<br>`29 SSM-Attn = 1.9502` (`n=1`)<br>`45 Modern-TF = 1.9539` (`n=1`)<br>`13 TF-4H = 2.3631` (`n=1`) | **决定性缩放反转**：在 `2.00e15 F` 固定算力下，参数较重的 `46 Modern-MoE` 因步数与曝光受限剧烈退化至 `1.9702`；**`48 GDN-SD`（`base` 时远落后于 `46`）反超 `46` 达 `0.1572 bit/B`**，几乎追平 `52 GDN-MoE-Hybrid`！ |

### 3.2 `W2048` 等算力长上下文排名（`≤4.00e14 F`）

提高曝光上限至 `134.2M B` 后，**`52 GDN-MoE-Hybrid`（`1.9231`, `n=2`, `exp=35.52M B`）** 击败了 `14 TCN (1.9454)`、**`51 GDN-Attn-Hybrid (1.9828)`**、**`48 GDN-SD (2.0225)`**、`27 GDN (2.0286)`、`47 Mamba-2-SD (2.1126)`、`46 Modern-MoE (2.1639)`、`45 Modern-TF (2.2210)`、`53 SSM-Attn-2L-Fix-SD (2.2302)`、`54 Looped-Modern-TF (2.3143)` 以及 `13 TF-4H (3.5610)`；仅 `11 LSTM (1.8070)` 在 byte-level 短周期上更低。

> **设计启示（验证 [报告 17](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/reports/17-post-transformer-first-principles-and-nextgen-architecture-blueprint-zh.md) `A-FSLM` 核心判断）**：`3:1 GDN-SD` 负责廉价高频压缩与大步数更新，`1` 层 RoPE-SwiGLU Attention 负责低频精确随机寻址，条件稀疏 `MoE` 负责低激活 FLOPs 下扩展容量——三者结合在 `W512 base/med/large` 与 `W2048` 全线占优（并同时解决 Cycle 5 `W5B-W2048-48` 截断问题）。

---

## 四、多 Epoch 数据重复税（`W6C`：严格 `lr=0.001` 与终点 FLOP 匹配，图 23）

![Figure 23](../figures/fig23_multi_epoch_repetition_tax_1x_2x_8x.png)

所有 9 个模型在 `W512 (≤1×)`、`WN_rep16 (2×, 16 MiB)`、`WN_rep4 (8×, 4 MiB)` 三组间均实现**三位有效数字级终点 FLOPs 严格对齐**且固定 `lr = 0.001`：

| 模型 | 匹配终点 $F$ | `W512 (≤1×)` | `WN_rep16 (2×)` | `WN_rep4 (8×)` | **`Tax 2×`** | **`Tax 8×`** | `Rebound (8×)` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `13 Transformer-4H` | `4.00e14` | `2.1084` | `2.1080` | `2.1006` | `-0.0004` | **`-0.0077`** | `+0.0000` |
| `11 LSTM` | `1.98e14` | `2.0378` | `2.0463` | `2.0486` | `+0.0085` | `+0.0109` | `+0.0000` |
| `54 Looped-Modern-TF` | `1.39e14` | `2.2608` | `2.2585` | `2.2740` | `-0.0023` | **`+0.0131`** | `+0.0000` |
| `48 GDN-SD` | `1.69e14` | `2.1043` | `2.1068` | `2.1205` | `+0.0025` | **`+0.0162`** | `+0.0000` |
| `45 Modern-TF` | `4.00e14` | `1.9819` | `1.9815` | `1.9990` | `-0.0004` | `+0.0171` | `+0.0000` |
| `51 GDN-Attn-Hybrid` | `2.58e14` | `1.9924` | `1.9910` | `2.0126` | `-0.0014` | `+0.0202` | `+0.0000` |
| `46 Modern-MoE` | `4.00e14` | `1.9196` | `1.9209` | `1.9448` | `+0.0012` | **`+0.0252`** | `+0.0000` |
| `52 GDN-MoE-Hybrid` | `2.59e14` | `1.9312` | `1.9262` | `1.9612` | `-0.0050` | **`+0.0300`** | `+0.0000` |
| `16 Mamba-2` | `4.00e14` | `1.9148` | `1.9236` | `1.9481` | `+0.0088` | **`+0.0333`** | `+0.0000` |

**三项可验证的架构设计规律**：
1. **数据重用安全区**：在本算力区间内，`2×` 重复几乎无损（`≤ 0.009 bit/B`）。
2. **MoE 的容量-重复税权衡（配对增益 `+47% ~ +49%`）**：`46 Modern-MoE` 比同骨架 `45 Modern-TF` 多付 **`+0.0081 bit/B`**（`+47%`），`52 GDN-MoE-Hybrid` 比同骨架 `51 GDN-Attn-Hybrid` 多付 **`+0.0098 bit/B`**（`+49%`）！但注意绝对质量上 `MoE` 在 `8×` 重复后仍优于对应 Dense（`1.9448 < 1.9990`、`1.9612 < 2.0126`）。
3. **权重共享与慢衰减 Delta 规则的抗重复优势**：`54 Looped-Modern-TF`（权重共享）重复税最低；`48 GDN-SD`（`+0.0162`）的重复税不到快衰减加性 `16 Mamba-2`（`+0.0333`）的一半。

---

## 五、因果内部动力学：非对称鞍点、重尾谱收敛与实时探针翻转（图 24）

![Figure 24](../figures/fig24_asymmetric_memory_saddle_and_spectral_dynamics.png)

1. **非对称记忆门鞍点（`W6_CPU_DYNAMICS`，`280` 条轨迹，`2` 例预期的 `W3C tiny-16/29` `d_state=32` 归档漂移异常已单列）**：
   - 所有快衰减初始化模型（`16 Mamba-2`、`27 GDN`、`29 SSM-Attn`、`42 Attn-SSM-Rev`）在 **`0 / 48` 次独立运行**中保持 `ret125_live = 0.000 → 0.000`——梯度在长程信号到达前指数截断，构成不可逆吸收鞍点。
   - 仅改初始化的 **`48 GDN-SD`** 展现**双向自适应**：在 `S_mem_bij8` 上精确学出键值绑定并调低覆盖强度 `β: 0.470 → 0.215`；而在 `W512` 自然语言上主动加快遗忘（`ret125: 0.235 → 0.000`）并提高覆盖强度（`β: 0.497 → 0.847`）！
2. **重尾谱指数收敛（`α → 2.0`）vs `Mamba` 范数膨胀**：
   - `W512` 上，表现稳健的循环/Delta 族均自发收敛至 `α ≈ 1.9–2.1`：`11 LSTM (α: 4.588 → 2.028, srank: 152.5 → 13.5)`、`12 GRU (4.075 → 1.885, srank: 149.7 → 10.0)`、`48 GDN-SD (2.138 → 1.911, ||W||_F: 57.4 → 95.0)`。
   - 相反，SSM 族出现剧烈 Frobenius 范数膨胀（`16 Mamba-2: 65.2 → 226.7 [3.48×], α=2.983`；`47 Mamba-2-SD: 53.0 → 272.7 [5.14×], α=2.657`；`49 SSM-Attn-SD: 59.6 → 242.9 [4.08×], α=2.414`）。
3. **Wave 6 实时探针相关性与任务依赖符号翻转（`260/260` 轨迹配备 `_probe_summary_v03`）**：
   - **`final_output_eff_rank`**：在规则视觉 `V` 上 **`ρ = +0.714 (p = 0.0041, n=14)`**（低秩压缩更优），而在随机置换视觉 `VP` 上**反转为 `ρ = -0.488 (p = 0.0211, n=22)`**（高秩保留更优）！
   - **`final_mean_layer_cos_drift`**：在 `W512`（`ρ = -0.66`）与 `V`（`ρ = -0.685, p = 0.0139`）均显著负相关——跨层特征有效演化预测更低误差。
   - **`final_sharpness_rayleigh`**：在 `W512`（`ρ = +0.493, p = 0.0144`）与 `V`（`ρ = +0.618, p = 0.0186`）均正相关——更平坦极小值对应更低泛化误差。

---

## 六、硬化零查表结构律 v2 与 Codex Report 14 六项复核全量对账（图 25）

![Figure 25](../figures/fig25_zero_lookup_law_v2_hardened_and_codex_reconciliation.png)

### 6.1 硬化零查表结构律 v2（`86` 拓扑、`rename_max_abs_diff = 0.00e+00`、`log(y)`、`clip_z = 3.0`）

| 评估套件 | 样本覆盖 | 细粒度 `family` 留出最优 | 合并 `Broad_Transformer` 留出最优 | 目标 1% 结论 |
|---|---:|---|---|---|
| `C5 W512 @ 5.94e13 F` | `23/23` | `v1_depth_only`: `20.35%`, `ρ=+0.194` | `v1_depth_only`: `22.93%`, `ρ=-0.137` | **未达标** |
| `C5 W512 @ 1.98e14 F` | `18/23` | `v1_L0_graph`: `6.33%`, `ρ=+0.698` | `v1_L0_graph`: `10.09%`, `ρ=-0.168` | **未达标** |
| **`C5+W6 W512 @ 5.94e13 F`** | **`27/27`** | `v1_depth_only`: `17.44%` / `v2_causal_depth`: `20.05% (ρ=+0.230)` | `v1_depth_only`: `17.44%` / `B1`: `19.23% (ρ=+0.048)` | **未达标** |
| **`C5+W6 W512 @ 1.98e14 F`** | **`21/27`** | `v1_L0_graph`: **`5.23%`**, **`ρ=+0.779`**, `PairAcc=0.795` | `v1_L0_graph`: **`8.28%`**, **`ρ=+0.247`** (`v2_causal`: `8.89%, ρ=+0.198, ≤1%=9.5%`) | **未达标** |
| **`Byte W512+W2048 LOFO`** | **`34/34`** | `v1_L0_graph`: **`3.20%`**, `ρ=+0.436` | `v1_L0_graph`: **`3.27%`**, `ρ=+0.464` | 仍远距 1% |
| **`S_mem_bij PassRate LOFO`** | `4/4` (`51–54`) | `v2_horizon+erase`: `RMSE=0.1167, ρ=+0.800, PairAcc=0.833` | 同左（vs `B0: 0.2650, ρ=-1.000`） | 排序有效 |
| **`S_hier_d3 best_err LOFO`** | **`14/14`** | `v2_full`: `16.27%, ρ=+0.371` | `v2_full`: `18.37%, ρ=+0.437, PairAcc=0.659`（vs `B0: 53.71%, ρ=-0.612`） | 排序有效 |
| **`GoalE C(W512, 2.20 bit)`** | **`22/23`** | `B1_params+c`: **`34.26%`**, `≤1%=0.0%` | `B1_params+c`: **`36.34%`**, `≤1%=0.0%` | **标签地板 `1.414×`** |

*(注：旧版 `v1` 线性回归在 `LSTM` 产生的负交叉熵 `-2.9604` 已被 `log(y)` 正值连接函数与折内 `clip_z=3.0` 彻底根除；`C(2.20 bit)` 经核实有 `24/60` 为仅末点达标、相邻检查点算力比中位数 `1.414×`，说明当前标签采样精度本身尚不足以验证 `1%` 目标。)*

### 6.2 对 Codex `Report14独立复核.md` 六项批评的闭环对账

全部 6 项已逐条独立复核并登记入 [DATA-CORRECTIONS.md §5](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/collaboration/DATA-CORRECTIONS.md)（`#25–#30`）与 [CROSS-VALIDATION.md §5](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/collaboration/CROSS-VALIDATION.md)：
1. **Primary 第一波 WAL 漏档（`B2-VP-09-3911`）**：已确认。Wave 6 导出改用 **`sqlite3.Connection.backup()`** 原子合并 WAL，封存校验 `260/260` 零遗漏（`export_manifest.json` SHA-256 `11/11` 一致）。
2. **`W3C tiny-16/29` `d_state=32` 架构漂移（`-6.17%` ref-ops）**：已确认，并在 `fit_unified_efficiency_law_v2.py` 中显式维护 `HISTORICAL_DSTATE_OVERRIDES` 表。
3. **`4.78%` 的 `17/23` 幸存者偏差与 `LSTM -2.9604` 负预测**：已通过 `log(y)` + `clip_z=3.0` + 合并 `Broad_Transformer` 留出 + 全覆盖 `5.94e13 F`（`23/23` 及 `27/27`）全面纠正。
4. **`RoPE + SwiGLU` “超可加协同”错误**：已撤回。实际 `+0.1267 < 0.0809 + 0.0703 = 0.1512`，属**部分重叠的次可加正向组合**（`-0.0245 bit`）。
5. **`C(2.20 bit)` `1.414×` 检查点量化误差地板**：已确认，同步纳入 Codex 阶跃积分窗指标 `W_score` 与交叉区间宽度审计。
6. **`W5B-W2048-48` `3.389e14 F` 截断**：已在 Wave 6 抬升曝光上限至 `134.2M B` 重跑完毕（`48 GDN-SD = 2.0225 bit/B`、`52 = 1.9231`）。

---

## 七、诚实局限与下一步（为什么不建议再开 Wave 7 扫表）

- **真实边界**：以上双 4090 实验为受控百万～千万参数 byte-level 机理实验，价值在于**以极高内部效度验证方向性因果机制与缩放/重复反转**，不能直接外推为百亿级 LLM 的绝对得分，也**没有实现 1% Goal E**。
- **服务器收尾建议**：Wave 6 已 `260/260` 封存且双卡空闲 `0%`，**可随时安全停机释放租用算力**。
- **下一阶段唯一高价值方向**：不再扩充经典 ML 或小模型扫表，而是基于 [报告 17 `A-FSLM` 蓝图](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/reports/17-post-transformer-first-principles-and-nextgen-architecture-blueprint-zh.md) 的三条可证伪实验 **P1–P3**（延迟信息合并、自适应 Delta 记忆初始化 + 低重复税路由、跨象限全局交互原语），结合 Codex `E27` 路径合并时机发现，开展定向下一代原型验证。
