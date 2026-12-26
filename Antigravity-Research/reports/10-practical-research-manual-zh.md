# 单位算力智能架构评估实用研究手册 (v1.0)

> **定位**：本手册是一份可独立使用的实战操作指南。你无需阅读全部历史研究日志，只要手头有一篇**全新的机器学习模型论文**（最好尚未阅读其实验结果表），即可按本手册完成：算力与可观测性审计 → 架构数学结构提取 → 5 项物理量表计算 → 预测相对效率与局部算力倍数 → 评估适用域与外推风险。

**配套可执行工具**：[ice_calculator_v1.py](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/calculator/ice_calculator_v1.py) ｜ **模型参数**：[calculator_model_v1.0.json](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/results/calculator_model_v1.0.json)

---

## 一、先立规矩：绝对禁止与 1% 精度警告

1. **防泄漏红线（严格隔离）**：
   - 在锁定预测前，**严禁**将以下信息作为输入：模型名称、论文标题、作者/机构、发表年份、目标模型训练/验证/测试得分、根据目标结果调优的超参数、训练后权重统计、运行秒数或 GPU 单价。
2. **关于 1% 误差目标的诚实边界**：
   - 本研究通过历史大数据与独立交叉验证得出核心定理（**斜率放大定理**）：
     $$\frac{\sigma(M_{\text{eff}})}{M_{\text{eff}}} \approx \sqrt{\left(\frac{\sigma(\ln Q)}{|\gamma|}\right)^2 + \left(\frac{\sigma(C)}{C}\right)^2}$$
   - 在真实 LLM 中，仅“用 `6ND` 还是含二次注意力的精确 FLOPs”就会造成 **10.8% 中位偏差（32K 上下文下高达 55.7%）**；且在平缓标度曲线（语言 $|\gamma| \approx 0.06$）上，损失的小误差会被放大约 **16 倍**。
   - **结论**：拿到一篇新论文时，先判断它是否处于**连续损失、同模态、同配方/严格等 FLOP** 的可预测区间；**切勿将单点估算当作精确到 ±1% 的物理测量**。

---

## 二、标准六步评估流程（Paper → Scale → Prediction）

### Step 1：固定参考基线与审计协议（防止“苹果比橘子”）
从论文 Methods / Setup 中明确：
- **目标模型 $A$** 与 **同一个任务/语料上的规范参考基线 $A_{\text{ref}}$**（如语言模型对 `Transformer++`/`Mamba-2`，视觉对 `ResNet`/`ConvS5`，表格对 `Linear`/`MLP`）。
- **核查 5 项公平性**：① 同数据集与分词器？② 同独特样本/总曝光量？③ 同推理预算？④ 同等超参搜索机会？⑤ 同 FLOP 计费口径（**`6N_active·D` vs 精确矩阵乘+注意力 `12LTdD`，1 MAC = 2 FLOPs**）？
- 若存在**外挂教师蒸馏、跨领域合成数据、强化学习后训练、极端二值/脉冲硬件先验**，在记录中标注 `HIGH_CONFOUND_RISK`。

### Step 2：提取 5 轴前向物理坐标 $\Phi(A)$ 与 $\Phi(A_{\text{ref}})$

只读模型结构图、公式与配置表，提取以下字段（JSON 格式）：

| 字段名 | 含义与快速提取规则 | 典型参考值 |
|---|---|---|
| `depth_nominal` | 名义层数/块数 | `12 / 24 / 28 / 50` |
| `l_eff` | 有效组合深度（无残差取 `depth`；残差/Pre-LN 取 `0.6 × depth`；GBDT 取 `tree_depth + ln(1+n_trees)`） | `14.4` (24L Trans) |
| `width_nominal` | 隐藏维度 / 主干通道数 | `768 / 1536 / 2048` |
| `params_total` | 总参数量（含稀疏专家） | `7.6e8 / 4.67e10` |
| `params_active` | 每 token / 每样本激活参数量（稠密模型等于 `params_total`） | `7.6e8 / 1.29e10` |
| `state_capacity` | 动态工作状态维度 $B_{\text{state}}$：全注意力 `2·L·d·T`；SSM/线性注意力 `L·d·d_state`；纯前馈/CNN/树 `0` | `3.0e8` (Trans 760M) |
| `context_length` | 序列长度 / token 数 / 表格特征数 $T$ | `2048 / 4096 / 196` |
| `r_res` | 残差/直通公路比率 $\in [0, 1]$：纯串行 VGG/MLP=`0`；ResNet=`0.85`；Pre-LN Trans/SSM=`0.92`；纯跳过旁路=`1.0` | `0.85–0.92` |
| `f_mix` | 信息混合算子 FLOP 占比 $\in [0, 1]$：3×3 CNN≈`0.65`；ConvNeXt≈`0.15`；Transformer≈`0.35`；Mamba≈`0.28` | `0.28–0.65` |
| `kappa_adapt` | 内容自适应路由占比 $\in [0, 1]$：静态卷积/MLP=`0`；静态衰减 RetNet=`0.40`；GRU/Mamba/GLA=`0.65–0.75`；全注意力/动态 MoE=`0.92–0.95` | `0.0–0.95` |
| `rho_share` | 参数共享压缩度 $\log_{10}(N_{\text{unrolled}}/N_{\text{active}})$：全连接/表格=`0`；CNN≈`2.5–3.0`；序列≈$\log_{10} T$ | `0–3.6` |
| `compute_train_flops` | 总训练 FLOPs（必须与基线同口径） | `1.37e20` |
| `primitives` | 原语标记：`additive_partition`, `kernel_nonparam`, `multiplicative_gate`, `pairwise_attention`, `recurrent_state` | `{0, 1}` |

### Step 3：计算 6 个参考差分物理量（核心量表）
本框架的核心优势是**代数消去未知任务 Bayes 下界**（并保证 $f(A, A) \equiv 1.000$）：
1. **表达-信用带宽** $\ln \text{EBW}$：
   $$\ln\text{EBW} = \ln\!\big(0.05 + f_{\text{comp}}(1-R_{\text{res}}^2)\big) - \lambda_g L_{\text{eff}}(1-R_{\text{res}}) + \beta_L \ln(1+L_{\text{eff}}) - \lambda_a(\alpha-\alpha^*)^2$$
   同时惩罚**纯跳过坍缩**（$R_{\text{res}}\to 1$）与**深层无残差梯度消失**（$R_{\text{res}}\to 0, L_{\text{eff}}\gg 1$）。
2. $\Delta\ln\text{EBW} = \ln\text{EBW}(A) - \ln\text{EBW}(A_{\text{ref}})$
3. $\Delta\kappa_{\text{adapt}} = \kappa_{\text{adapt}}(A) - \kappa_{\text{adapt}}(A_{\text{ref}})$
4. $\Delta\ln\gamma_{\text{mem}} = \ln(\gamma_{\text{mem}}(A)+0.05) - \ln(\gamma_{\text{mem}}(A_{\text{ref}})+0.05)$，其中 $\gamma_{\text{mem}} = \frac{\ln(1+B_{\text{state}})}{\ln(1+Td)}$
5. $\Delta\log_{10}(1/s_{\text{act}}) = \log_{10}(N_{\text{total}}/N_{\text{active}}) - \log_{10}(N_{\text{total,ref}}/N_{\text{active,ref}})$
6. $\Delta\log_{10}C = \log_{10}(C_A / C_{\text{ref}})$ 及 $\Delta\mathcal{A}_{\text{align}}$（归纳偏置与模态匹配度差值）。

### Step 4：调用计算器得到预测值、算力倍数与 90% 预测区间

```bash
python3 "Antigravity-Research/calculator/ice_calculator_v1.py" \
  --target my_new_paper_target.json \
  --ref my_new_paper_baseline.json \
  --ref-err 0.357
```

输出解读：
- `predicted_rel_err_ratio`（$\widehat{\rho}_Q = \widehat{Q/Q_{\text{ref}}}$）：`< 1.0` 表示新架构预计误差更低、效率更高。
- `implied_local_meff_vs_ref`（$\widehat{M}_{\text{eff}} = \widehat{\rho}_Q^{\,1/\gamma_{\text{mod}}}$）：按模态典型标度斜率折算的局部算力倍数（`S≥3×` 突破、`A: 1.5–3×` 显著、`B: 1.1–1.5×` 边际、`C: 0.91–1.1×` 等效、`D: <0.91×` 退步）。
- `pi90_rel_err_ratio`：90% 共形预测区间。

### Step 5：适用域（Mahalanobis 距离）与弃权判定
- **`IN_DOMAIN`**（$d_M \le p_{95}$）：可报告点预测与 90% 区间（如主流 Transformer/SSM/MoE/CNN 对比）。
- **`EXTRAPOLATION_MODERATE`**（$p_{95} < d_M \le p_{99}$）：重点看区间宽度，不可只报点值。
- **`OUT_OF_DOMAIN_HIGH_RISK`**（$d_M > p_{99}$）：**必须发出高风险预警或弃权（仅输出临界条件：$A$ 单步成本是 $B$ 的 $k$ 倍，则需把达标曝光量压低至 $1/k$ 以下才能胜出）**。

### Step 6：开封实验结果并诚实复盘
将实际结果与锁定预测对照，记录 APE（`100 * |pred - actual| / actual`）、是否落入 90% PI、方向是否正确；若出现重大偏差（>20%），按顺序排查：① FLOP 口径错位 ② 配方/搜索不对称 ③ 合成数据/蒸馏混杂 ④ 物理先验或硬件约束 ⑤ 理论遗漏变量。

---

## 三、三个真实论文实战算例（全部来自已验证数据）

### 算例 1（主流语言模型，成功）：`2612.39043` SERESA vs Mamba-2 1.3B（Dec-2026 盲测）
- **机制差异**：SERESA 将 Mamba-2 中大多数短程 SSD 头限制为局部递推（`f_mix` `0.30 → 0.25`，状态略减，计算略省，选择性略升）。
- **锁定盲测输出**（`IN_DOMAIN`）：预测相对损失比 **`0.982`**，90% PI `[0.911, 1.057]`。
- **开封实测**（p.7 Table 1, Pile/Wiki/C4 对数 PPL 均值）：实际 **`1.001`**（几乎无损！）。
- **评分**：**APE = `1.92%`**，落入 90% PI ✓（接近 1% 目标！）。

### 算例 2（连续扩散语言模型，成功）：`2612.40371` FloMoT vs Qwen3-0.6B（Dec-2026 盲测）
- **机制差异**：双流连续扩散 Transformer（参数 2×、估算训练算力 2×，同 Qwen3 架构原语）。
- **锁定盲测输出**（`IN_DOMAIN`）：预测相对错误率比 **`0.984`**，90% PI `[0.913, 1.060]`，方向 `TARGET_BETTER_THAN_REF`。
- **开封实测**（p.2 Fig.1, GSM8K + HumanEval 平均错误率）：`0.3436 / 0.3569 =` **`0.963`**。
- **评分**：**APE = `2.23%`**，方向正确 ✓，落入 90% PI ✓！

### 算例 3（域外/反例警示）：`2612.36394` Firefly 脉冲 SSM 与 `2612.41051` Mamba-oil
- **`Mamba-oil` vs U-Net**：因输入加入 SAR 局部方差物理通道、小波分支及原型注意力，计算器**正确触发 `OUT_OF_DOMAIN_HIGH_RISK`**，预测 `1.120`，实测 `0.785`（APE `42.7%`，仍被宽区间覆盖）。**教训**：强领域物理先验超出通用结构向量表征范围，必须标红预警！
- **`Firefly` 脉冲 SSM vs Mamba（PTB 医学信号）**：预测 `1.035`（认为削减门控与精度会略微变差），实测 **`0.708`**（APE **`46.1%`**，未落入 PI90！）。**教训**：小样本医学信号任务中，脉冲二值残差流可能起到强烈的隐式正则化作用——在遇到非连续/脉冲/极端低精度算子时，必须弃权或补充任务正则化变量！

---

## 四、常见误用排查清单（Checklist）

- [ ] 是否误把 `6ND` 与“含二次注意力精确 FLOPs”混用？（偏差可达 11%–56%）
- [ ] 是否误把 wall-clock 秒数、吞吐量或 GPU 租金当成智能效率？
- [ ] 是否在未锚定基线的情况下直接比较两个不同任务的绝对准确率？
- [ ] 是否忽视了**短预算反转效应**（如本实验室 MPS E2：极低算力下静态局部 TCN 胜过全注意力 Transformer）？
- [ ] 是否在没有验证集调参记录和多种子方差时轻信论文的“微弱领先（<1%）”？
- [ ] 是否将同一篇论文的多点曲线或衍生型号误算成多个独立样本？
- [ ] 是否在使用 `ice_calculator_v1.py` 之前锁存了预测文件及其 SHA-256 哈希？

---

## 五、一页速查：当前理论（v1.0）核心实证成绩

- 跨 5 篇独立论文的序列/MoE 留论文验证（`SeqMoE_v2 LOPO`）：**`4.25%` MdAPE**（94.8% ≤10%，击败 HGB `4.54%`）。
- 留家族验证（`SeqMoE_v2 LOFO`）：**`3.14%` MdAPE**（20.6% ≤1%，96.8% ≤10%）。
- 视觉 DAG 留数据集（`NB201 EBW LODO`）：**`9.40%` MdAPE**（较 Cycle 1 未锚定 `57.68%` 降 6×）。
- 跨 6 模态留一模态（`Unified Anchored LOMO`）：**`26.50%` MdAPE**（较 Cycle 1 未锚定 `99.52%` 降 3.76×）。
- SHA-256 锁定 Dec-2026 前瞻盲测（6 篇）：**`12.55%` MdAPE**，**90% PI 覆盖率 `83.3%`**（主流语言/SSM 3 篇误差 **`1.92%–6.30%`**）。
- 自建 PyTorch MPS 精确等 FLOP 多随机种子实验（66 组，中位种子 CV **`0.358%`**）：因果验证 $\text{EBW}$ 倒 U 定律与稀疏 MoE（`s=0.25` 胜稠密）并发现短预算 TCN 反转反例。
