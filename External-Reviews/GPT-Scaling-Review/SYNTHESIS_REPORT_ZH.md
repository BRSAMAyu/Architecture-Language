# GPT Independent Review — Scaling Factor, Equal-Target Efficiency & Conflict-Driven Free-Degree Growth

> **Source Snapshot**: Audited commit `435d1fe7cce28c5af61757def89a21faa2b901e0` of [`BRSAMAyu/Architecture-Language`](../../README.md) (`276` files, `~128 MB`, `34` SQLite shards from Waves 1–5, zero new GPU runs).  
> **Reproducible Package**: [`README.md`](README.md) · [`analyse.py`](analyse.py) · [`check.py`](check.py) · [`inputs.tsv`](inputs.tsv) · [`results/`](results/)

## English Executive Summary

This independent audit re-examined the repository's historical curves, Wave 1–5 SQLite archives, C4 raw trajectories (`51` curves, `9,810` checkpoints), OpenCLIP scaling grids, Chen et al. (`2609.19107`) multi-scale recurrence/growth experiments, and FineWeb/FineWeb-Edu downstream transfer tables (`22` tasks). Its four headline conclusions:

1. **Decoupling History**: 76 years of AI progress can be framed as progressively decoupling previously bound degrees of freedom (search, representation, spatial/temporal sharing, gating, residual preservation, deferred retrieval, sparse capacity, fast weights, depth, and adaptive test-time compute).
2. **Start-Gap vs. Scaling Exponent**: On C4 (`10^16 → 8×10^16 F`, assumed `E = 1.9`), Transformer lifts local $\beta$ over LSTM (`0.0698 → 0.0912`), **yet holding the initial loss advantage fixed while matching LSTM's absolute drop reproduces `79.3%` (`63.9%` under alternate FLOP accounting) of the exponent gap**. Target-matched efficiency ratio $\kappa = 1 - \ln[C_A(y_2)/C_A(y_1)] / \ln[C_B(y_2)/C_B(y_1)]$ avoids guessing $E$.
3. **Equal-Pretraining-Loss Capability Fingerprints**: Matching FineWeb and FineWeb-Edu models at identical pretraining validation loss, `Untied-Grow` outperforms vanilla Transformers on **`192 / 264`** readings (`12/12` budget groups), with **cross-corpus task-gain rank correlation $\rho_{\mathrm{Spearman}} = 0.960$** (`0.924` relative; `0.780 / 0.735` small-to-large). *Note: same-team/same-corpus family, so treat as strong directional evidence, not universal law.*
4. **Conflict-Driven Free-Degree Growth**: Rather than hard-coding fixed capacity splits, introduce a zero-initialized differential parameter $W_1 = W + D,\; W_2 = W - D$ ($D_0 = 0$) and retain the split only when cross-batch independent gradients confirm $\Delta L_{\mathrm{extra}} \approx \frac{\eta}{4}\langle g_1 - g_2,\, h_1 - h_2\rangle > 0$.

---

## 中文完整归纳（8 节核心洞见归档）

### 一、过去 76 年 AI 到底在进步什么？——不断解除相互绑定的自由度

AI 发展史很大程度上是人类不断释放原本必须付出巨大代价才能增长的自由度的历史：
- 早期搜索/学习（经验跨问题复用）→ Backprop（中间表征可学习）→ CNN（规则跨空间共享）→ RNN（规则跨时间共享）→ LSTM（保留/遗忘/写入解耦）→ ResNet（保留旧表示与学习新修正并存）→ Transformer（信息保存与未来读取分离）→ MoE（存储容量快于活跃算力增长）→ TTT / Fast Weights（推理期可写临时状态）→ Looped Models（执行深度与参数量解耦）→ Reasoning Models（按题分配动态计算量）。
- 本质都在回答同一问题：**哪些东西应该共享、哪些应该独立？哪些应该保存、哪些应该重算？**

### 二、将 Scaling Factor 设为研究核心，并区分基础效率与扩展效率

对 $L(C) = E + A(C/C_0)^{-\beta}$，区间局部扩展指数为：
$$\beta_{[C_1, C_2]} = \frac{\ln\frac{L(C_1)-E}{L(C_2)-E}}{\ln\frac{C_2}{C_1}}$$

基于仓库 [`Design-Evidence/results/C4.parquet`](../../Design-Evidence/results/C4.parquet)（`51` 条曲线、`9,810` 条检查点，`10^16 → 8×10^16 FLOPs`，假设 `E = 1.9`）的复算结果（见 [`results/C4_frontier.csv`](results/C4_frontier.csv)、[`results/C4_scale.csv`](results/C4_scale.csv)）：

| 模型 | 初始 Loss | 最终 Loss | 消除剩余损失 | Scaling Factor $\beta$ | 删一宽度范围 |
|---|---:|---:|---:|---:|---:|
| 双层 LSTM | `5.4722` | `5.0753` | `11.11%` | `0.0566` | — |
| 单层 LSTM | `5.2326` | `4.7821` | `13.52%` | `0.0698` | `0.0570–0.0737` |
| 复古 Transformer | `4.7366` | `4.2525` | `17.07%` | `0.0900` | `0.0841–0.1002` |
| 现代 Transformer | `4.6291` | `4.1578` | `17.27%` | `0.0912` | `0.0878–0.0924` |

**重要发现**：从 LSTM → 早期 Transformer 的范式跃迁远大于早期 → 现代 Transformer 的局部微调（后两者删一宽度区间显著重叠）。

### 三、起点优势反事实分解（有限窗口内 $A$ 与 $\beta$ 并不完全独立）

算力增至 `8×` 后，LSTM 绝对降损 `0.4505`，现代 Transformer 为 `0.4713`（仅差 `0.0208`）。假设 Transformer 保留初始优势但追加算力的绝对降损与 LSTM 完全相同，其局部指数仍为 **`0.08676`**（实际 `0.09117` vs LSTM `0.06984`），即**仅保持初始绝对损失优势即可重现窗口内 `79.3%` 的指数差**（另一种 FLOP 口径下为 **`63.9%`**；见 [`results/C4_windows.csv`](results/C4_windows.csv)、[`results/gap_counterfactual.csv`](results/gap_counterfactual.csv)）。

### 四、无须估计下界 $E$ 的等目标算力倍率与 $\kappa$

$$\kappa = 1 - \frac{\ln[C_A(y_2)/C_A(y_1)]}{\ln[C_B(y_2)/C_B(y_1)]}$$

在 C4 同一组实测数据上（[`results/C4_target.csv`](results/C4_target.csv)）：
- 目标 Loss `5.3 → 5.0`：Transformer 效率倍率从 `8.53×` 快速升至 `14.51×`（**`κ = 0.354`**）；
- 目标 Loss `5.0 → 4.8`：倍率在 `14.51× → 15.42× → 14.64×` 基本持平（**`κ = 0.011`**）；
- 全程 `5.3 → 4.8`：**`κ = 0.233`**。
这再次警示：**不能把有限区间的指数外推为永恒常数**（如 Gundlach 等人 3,360× 估算在改变指数差假设后范围跨越 `485×–35,860×`）。

### 五、决定 Scaling Factor 的四条机制假说

1. **新增计算能否复用已有计算成果（ResNet 案例）**：ImageNet 18 层时 Plain `27.94%` vs ResNet `27.88%` 几乎相同；34 层时 Plain 退步至 `28.54%`，ResNet 降至 `25.03%`。$x_{l+1} = x_l + F_l(x_l)$ 让新增计算专注尚未解决的残差。
2. **独立知识容量与计算深度解耦（Chen et al. 2026 循环/数据重复复算）**：`7×10^18 FLOPs` 下（[`results/recurrence.csv`](results/recurrence.csv)）：新鲜数据时执行 `6× (3.2129)` 劣于 `3× (3.1823)`；但 `1 亿数据重复 10×` 时执行 `6× (3.3821)` 显著优于 `1× (3.5016)`。
3. **剩余可学习规律的加权分解（OpenCLIP `80/105` 组合）**：对 $R(C) = \sum_i w_i R_i(C)$ 恒有 $\beta_{\mathrm{total}}(C) = \sum_i \frac{w_i R_i(C)}{R(C)}\beta_i(C)$。同一 `ViT-L/14` 从 `80M → 400M → 2B` 数据池，每翻倍 FLOPs 回报从 `~0.00 → 0.61 → 0.82 pp`（[`results/openclip.csv`](results/openclip.csv)）。
4. **等预训练损失下的下游“能力指纹”（FineWeb vs FineWeb-Edu）**：对齐验证损失后，`Untied-Grow` 在 **`192 / 264`** 读数（`12/12` 预算组）胜过 Vanilla；22 项任务（Dyck `+0.4830`、SQuAD `+0.2768`、Jeopardy `+0.2566`、重复/复制 `+0.1892`、语言识别 `-0.1013`）跨语料收益排序 **`ρ_Spearman = 0.960`**（相对 `0.924`；小→大 `0.780`，反方向 `0.735`；见 [`results/transfer_tasks.csv`](results/transfer_tasks.csv)、[`results/task_forecast.csv`](results/task_forecast.csv)）。*边界提示：两套语料同源、同团队、同任务集，尚非跨领域普适规律。*

### 六、统一视角下的 Attention 与 FFN

两者均可抽象为加权读出 $y_i = \sum_j a(x_i, k_j) v_j$：差异在于被访问对象是**持久参数（跨样本训练形成）**还是**当前输入产生的状态（上下文内临时形成）**，以及访问成本如何随参数/上下文规模增长。

### 七、候选设计构造：由梯度冲突驱动的自由度分裂（$W \pm D$）

令父规则分裂为 $W_1 = W + D,\; W_2 = W - D$（初始 $D = 0$，函数恒等）。等权下 $\nabla_W L = (g_1+g_2)/2$ 学习共性，$\nabla_D L = (g_1-g_2)/2$ 接收冲突信号。利用**另一批独立数据**梯度 $(h_1, h_2)$ 估计留出验证收益：
$$\Delta L_{\mathrm{extra}} \approx \frac{\eta}{4}\langle g_1 - g_2,\; h_1 - h_2\rangle$$
与 Codex `Scaling-Mechanisms/` 中基于交叉批次 $S = w_1 w_2 (\hat g_1^U - \hat g_2^U)^\top P (\hat g_1^V - \hat g_2^V)$ 的建议**独立高度收敛**！

### 八、与 Antigravity / Codex 的联合边界声明

- 本复算包仅覆盖 commit `435d1fe`（Wave 1–5）；Wave 6（`260/260`）后续结果由 [Antigravity Report 16](../../Antigravity-Research/reports/16-cycle6-wave6-empirical-synthesis-and-codex-reconciliation-zh.md) 与 [Codex `Scaling-Mechanisms`](../../Scaling-Mechanisms/README.md) 独立完成。
- 不存在跨 1950–2026 全部系统或未知架构的 1% 无条件算力倍率预测公式。
- 原交付中的交互式 `Architecture_Progress.html` 未随本 zip 附带；如需归档或通过 GitHub Pages 在线展示，可在后续单独补充。
