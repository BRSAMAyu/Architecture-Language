# 报告 14｜双 RTX 4090 八小时受控基准实验总报告（Server-8h v0.2：全量对齐、捷径撤回、双射 KV 突破与零查表结构律评估）

> **日期**：2026-12-26（北京时间 `03:51–11:56 CST` 全量完赛定稿：**`817 / 817` GPU + `252 / 252` CPU = `1,069 / 1,069`（`100.0%`）**；SeetaCloud 双卡已归零空闲，无任何残留训练进程）
> **硬件**：SeetaCloud `2 × NVIDIA RTX 4090`（`24 GiB` each）+ CPU 经典学习器队列
> **独立审计**：Codex 6.3 Astra（`high` reasoning effort，只读模式）完成 **`13` 轮**全程半小时独立审查（第 14 轮因 OpenAI 工作区额度耗尽终止，见 §1.4）
> **方法与隔离原则**：严格遵循只读隔离协议（未修改任何 Codex 目录、盲测隔离区或 Cycle 1/2 SHA-256 冻结文件）；**全部撤回、失败、重叠与负结果原样保留**。

---

## 执行摘要（TL;DR）

本轮双卡实验共封存 **`817` 条 GPU 轨迹（去重后 `810` 条唯一轨迹）+ `252` 条 CPU 经典模型轨迹 = `1,069` 条记录（`100.0%` 完赛）**（队列最终登记失败 **`0`**；历史 `4` 次 BF16 MoE `index_add_` 崩溃均保留于 `failed_history.jsonl` 并已重跑封存）。核心科学结论如下：

1. **彻底撤回伪信号**：对 `W2B / W3A / W4A` 全部 **`248` 个**工作记忆检查点执行四路反事实审计（`ORIG/QSWAP/KSHUF/DSHUF`），真正键值绑定通过率 **`0 / 248`**（注意力模型紧贴 `BoV*` 词袋oracle，`Q_FLIP ≤ 0.4%`）。正式永久撤回此前“64-bit 键值绑定 / 工作记忆相变”表述。
2. **零捷径双射 KV 绑定真突破（`W5A`, `164/164` 全量审计）**：构造 `BoV* == L0` 精确无捷径的 `S_mem_bij{4,8,16}` 后，联合门控通过率从 `0/248` 跃升至 **`27 / 164`**，揭示清晰的容量阶梯——**`48 GDN-SD`（纯初始化修复）`13/16`（唯一攻克 `bij16` 的模型）** > `47 Mamba-2-SD` `8/16` > `49 SSM-2L-SD*` `5/16` > `44 TF-2L-RoPE` `1/16` > 其余 8 个模型 **`0/100`**。
3. **揭示“长程精确绑定 vs 自然语言近程压缩”的结构权衡（`W5B`）**：在 `W512` 真实文本（精确 `4.00e14 F`）上，`SlowDecay` 使 **`16→47 Mamba-2`** 劣化 **`+0.0453 ~ +0.0996 bit/B`**、**`29→49 SSM-Attn`** 劣化 **`+0.0520 ~ +0.1301 bit/B`**；而依靠 **Delta 规则主动覆写** 的 **`27→48 GDN-SD`**（纯初始化差异，零代码变更）反而略优 **`-0.0187 ~ -0.0082 bit/B`**。
4. **严格分离等算力（FLOP）与等暴露（Bytes）效率**：`W512` 同预算单变量消融中 **`46 Modern-MoE`（`W_Med`, `lr=1.5e-3`）创 `1.7308 bit/B` 新记录**；`W2048`（`lr=3e-3`）排序为 `11 LSTM (1.8070) > 14 TCN (1.9454) > 27 GDN (2.0286) > 48 GDN-SD (2.0526*, 3.39e14 F/67.1M B 触达暴露上限) > 47 Mamba-2-SD (2.1126) > 49 SSM-Attn-SD (2.2185) > 45 Modern-TF (2.2210) >> 13 TF-4H (3.5610)`。
5. **零查表计算图结构律与诚实 Goal E（1%）差距**：在 `57` 个拓扑（改名不变性 **`max_abs_diff = 0.00e+00`**）上，**`phi_depth` / `dag_r_res` / `log_dag_lmax`** 在全体 `W512 @ 1.98e14 F`（`n=17`, **`ρ = -0.7321, p = 0.0008`**）、**严格 `Transformer` 族内**（`n=13`, **`ρ = -0.6992, p = 0.0078`**）以及跨模态 **`Vision V @ 2.42e13 F`**（`n=10`, **`ρ = -0.6930, p = 0.0263`**）上同号显著；但 `41 AttnRes-TF` 构成关键反例。**Goal E 线性算力成本 `1%` 目标明确未达成**：`GoalE_C_W512_2.20bit_LOFO` 最佳中位误差为 **`33.87%`**（`Rand5` 为 `30.82%`），而种子噪声底线已达 `W512` 中位 **`0.375%`（P90 `1.11%`）**、`V` 中位 **`1.868%`**；跨上下文 `W512+W2048 LOTO` 仍失效（缺少位置编码不变性特征）。

---

## 一、实验总账、协议审计与诚实边界

### 1.1 五波次封存与本地归档总账

| 波次 / 协议 | 封存 GPU | 封存 CPU | 目标 | 登记失败 | 本地快照归档 |
|---|---:|---:|---:|---:|---|
| Primary (`server_8h_v02`) | `180` | `252` | `180+252` | `0`（历史 4 次 BF16 MoE 异常已重跑） | [primary_180_metadata](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/experiments/server_8h_v02/archives/primary_180_metadata) + `11.258 GB` SHA-256 核验 `sample_outputs` |
| Wave 2 (`wave2_v02`) | `134` | `0` | `134` | `0` | [wave2_complete_snapshot](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/experiments/server_8h_v02/archives/wave2_complete_snapshot) |
| Wave 3 (`wave3_v02`) | `157` | `0` | `157` | `0` | [wave3_complete_snapshot](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/experiments/server_8h_v02/archives/wave3_complete_snapshot)（`17 MB`） |
| Wave 4 (`wave4_v02`) | `167` | `0` | `167` | `0` | [wave4_complete_snapshot](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/experiments/server_8h_v02/archives/wave4_complete_snapshot)（`18 MB`） |
| Wave 5 (`wave5_v02`) | **`179`** | `0` | `179` | `0` | [wave5_complete_snapshot](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/experiments/server_8h_v02/archives/wave5_complete_snapshot)（`179/179` 全量封存） |
| **合计** | **`817`（去重 `810`）** | **`252`** | **`817+252`** | **`0`** | 全量 SQLite + Parquet + manifest + 曲线已备份；双卡 `0%/0%` 空闲 |

- **协议增量说明（`176 → 180`）**：Primary 实际比 README 初版 `176` 条增加了 `V` 任务上 `11 LSTM` 与 `13 TF-4H` 的 `4` 条 LR 校准。
- **曝光完整性**：全部 `817` 条 GPU 曲线缺失 `exposure` 为 **`0`**（Primary 含 `89` 条 `parquet_exact` 精确回填 + `91` 条直接记录；Waves 2–5 全部为 `eval_metrics_exact`）。
- **磁盘安全**：通过 `compact_bytes`（`60×` 压缩）、SHA-256 核验离线回收 Primary `sample_outputs`（`11.258 GB`）、软链迁移已封存 `resume_bundle` 以及 Waves 3–5 的 `weights_cadence=sparse` + `drop_resume_on_seal`，`/root/autodl-tmp` 余量始终保持在 **`11.41–13+ GiB`**（`>=11 GB` 警戒线与 `8 GB` 停机线均未越界；仅 Wave 3 中期曾触发 `7.95 GB` 安全停机保护并无损恢复）。

### 1.2 FLOP 核算链与声明边界

- **CUDA 全量前向对账（`preflight_cuda_full.json`）**：`43/43` 通过，最大相对误差 **`0.2064%`**（远低于 `2%` 门控）。
- **真实训练步校准（`preflight_cuda_full_step.json`, `B=32, T=512`）**：`10/10` 通过；CPU FP32 小形状实测 `bwd/fwd` 矩阵 FLOP 比值 **`1.9924–2.0256`**；Primary 对应 `36` 条轨迹、`1,459` 个评估点逐点吻合 `actual_f = step * F_step`。
- **Waves 2C / 3 / 4 / 5 CUDA 预检**：分别为 **`10/10`、`23/23`、`9/9`、`14/14`** 全部通过。
- **明确限定**：现行训练 FLOP 公式 `3*F_mat + 2*F_scalar + 12*P_active` 属于**经过实测校准的统一解析训练成本口径**，并非 CUDA 反向内核与 AdamW 逐算子硬件计数器实测；`bwd/fwd` 系数源自小形状 CPU 测量，`12*P_active` 为解析估算。

### 1.3 全局跨波次去重清单（`817 → 810`，`7` 组重复全部剔除）

在 [unified_isoflop_analysis.py](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/experiments/server_8h_v02/unified_isoflop_analysis.py) v2 中按七元组 `(task_canon, model_id, scale, seed, world, lr, cap_f)` 全局去重（将 `W_Med` 归并至 `W512` 同一字节流），共剔除 **`7` 组**同条件复跑（保留作复现性证据，不计为独立种子）：

| 保留记录 | 剔除重复 | `kept_end` | `dropped_end` | `|diff|` |
|---|---|---:|---:|---:|
| `wave3:W3B-W_Med-med-16-1709-lr2em3` | `wave3:W3C-W512-med-16-1709-lr2em3-chinch` | `1.771891` | `1.771891` | `0.000000` |
| `wave3:W3B-W_Med-med-29-1709-lr2em3` | `wave3:W3C-W512-med-29-1709-lr2em3-chinch` | `1.781202` | `1.773033` | `0.008169` |
| `wave3:W3B-W_Med-med-13-1709-lr2em3` | `wave3:W3C-W512-med-13-1709-lr2em3-chinch` | `2.161513` | `2.101271` | **`0.060242`** |
| `primary180:B3-W_Med-13-1709-lr7em4` | `wave4:W4B-W512-med-13-1709-lr0p0007-chinch` | `1.910669` | `1.915428` | `0.004760` |
| `primary180:B3-W_Med-13-2713-lr7em4` | `wave4:W4B-W512-med-13-2713-lr0p0007-chinch` | `1.895769` | `1.885985` | `0.009785` |
| `wave3:W3C-W512-med-45-1709-lr2em3-chinch` | `wave4:W4B-W_Med-med-45-1709-lr0p0015` | `1.842596` | `1.842653` | `0.000057` |
| `primary180:B3-W_Med-13-3911-lr7em4` | `wave4:W4B-W512-med-13-3911-lr0p0007-chinch` | `1.875663` | `1.882254` | `0.006591` |

> **附带发现**：`med-13` 在高 `lr=1.5e-3` 下同配置 BF16 复跑波动达 `0.060 bit/B`（`~2.8%`），直接印证了高 LR 非确定性是 1% 预测目标的实质性误差源之一；另已通过 [chinchilla_lr_manifest_audit.json](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/experiments/server_8h_v02/results/chinchilla_lr_manifest_audit.json) 确认 `W3C` 命名中的 `lr2em3` 实际 `manifest.lr == 0.0015`（纯标签格式化四舍五入）。

### 1.4 撤回、纠偏与外部审计状态台账

| 项目 | 处置与诚实说明 |
|---|---|
| `W2B / W3A / W4A` “KV 绑定与相变” | **永久撤回**（`0 / 248` 通过四路反事实审计，详见 §4.1） |
| Primary `A3` 与 `W2B` `Δ_experience` | 揭露伪信号：Primary `A3` 中 `21/23` 对 `Δ>0` 但 `0/23` 击败 `L0`；`W2B` 终点 `34/36` 对 `Δ>0` 中仍有 `17/36` 负绝对增益；`frac_50` 命中 `0/36` 精确（均标注 `nearest_prior_obs`） |
| `29 / 49` 在 `MEM_TASKS` 的层拓扑误标 | 代码实测：`n_layers=2` 时 `29/49` 实例化为 **`[SelectiveSSMBlock, SelectiveSSMBlock] + pos_emb`（`0` 层注意力）**；`42/50` 为 `[TransformerBlock, SelectiveSSMBlock] + pos_emb`（故 `49 vs 50` 实为第 0 层 `SSM-SD → Attn` 替换消融，而非混合顺序反转；在 `W512/W_Med/W2048` 上确为镜像混合架构） |
| `SlowDecay` 代码差异透明化 | `48 GDN-SD vs 27 GDN` 为**纯初始化差异**（WY 扫描本就 FP32）；`47/49/50` 相对 `16/29/42` 除偏置初始化（`dt_proj.bias=-4.0, w×0.25`）外，还在 `cumsum/diff` 改用了 FP32 与 `clamp(-40)` 以防止 BF16 下溢 |
| `W4A K=1 LSTM` 重评估差异 | `128` 个检查点中 `126` 个差异 `≤ 0.00077 bit`；仅 `2` 条低熵 `K=1 LSTM`（`w0: +0.02965`、`w3: +0.00251`）因 125 步递归放大了已保存 BF16 权重与训练态 FP32 的量化差 |
| `W4C WN` 语料缩减对照 | `WN`（`128 MiB`）仍大于 `4.00e14 F` 消耗的 `25.5M–33.5M B`（重复率 `≤ 0.25×`），故实为**零重复下的小语料稳定性零对照**，而非多轮重复税实验 |
| `live_analyze.py` 跨规模合并 Bug | Codex #11 发现 `task_model_summary` 缺 `scale` 合并了 `tiny` 与 `base`；**已修复并部署** |
| Codex 6.3 Astra 第 14 轮 | 完成 **13 轮**独立审查后，第 14 轮返回 `Your workspace is out of credits`；未触碰任何凭证，保留 [codex_stdout.log](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/experiments/server_8h_v02/live_sync/checkin_20261226T024140Z/codex_stdout.log) 备查 |

---

## 二、`W512` 等算力 vs 等暴露分离、消融协同与 `W5B` 权衡反转

![Fig 16 — W512 Equal-FLOP vs Exposure Separation, TF Ablation Synergy & Controls](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/figures/fig16_w512_isoflop_vs_exposure_and_ablation_synergy.png)

*图 16（[fig16_w512_isoflop_vs_exposure_and_ablation_synergy.png](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/figures/fig16_w512_isoflop_vs_exposure_and_ablation_synergy.png)）：左，等 FLOP（`@1.98e14 F`）与等暴露（`@25.5M B`）效率分离；中，单变量 TF 消融与现代协同；右，`W5B` 精确同预算 `SlowDecay` 真实语言对照。*

### 2.1 等算力与等暴露效率的实质性分离（`W512 base, lr=1e-3, 3 seeds`）

- 完整数据见 [unified_isoflop_report.md](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/experiments/server_8h_v02/results/unified_isoflop_report.md)。
- 在早期等算力 **`1.14e14 F`**：`12 GRU (2.0787) > 16 Mamba-2 (2.0878) > 14 TCN (2.0901) > 27 GDN (2.1692) > 46 Modern-MoE (2.1936) > 29 SSM-Attn (2.1962) > 11 LSTM (2.2167) > 45 Modern-TF (2.2756) >> 13 TF-4H (3.1080)`。
- 在 **`4.00e14 F`** 单变量消融（基线 `13 TF-4H = 2.1086`）：**`24 RoPE (2.0277, -0.081)`**、**`23 SwiGLU (2.0383, -0.070)`**、**`17 MoE-2of8 (2.0099, -0.099)`**、`41 AttnRes-TF (2.0794)`、`20 MQA (2.0947)`、`15 TF-1H (2.1136)`、`21 GQA (2.1226)`、`22 Latent-KV (2.1445)`、`25 Post-LN (2.1707)`、`18 Tied-TF (2.2884)`。
- **叠加协同**：**`45 Modern-TF (RoPE+SwiGLU) = 1.9819`**（超可加协同：`-0.127` vs `-0.081/-0.070`），**`46 Modern-MoE = 1.9197`**（`1e-3` 下几乎追平 `16 Mamba-2` `1.9149`）；在 **`W_Med`（`2.00e15 F`, `lr=1.5e-3`）** 上，`46 Modern-MoE` 更以 **`1.7308 bit/B`** 刷新全场最佳（对比 `16 Mamba-2` `1.7732`、`29 SSM-Attn` `1.8034`、`45 Modern-TF` `1.8302`、`13 TF-4H` `1.8940 @ 7e-4`）。
- **无删失达标率提示**：`C(2.00b)` 在 `lr=1e-3` 下仅 `16 Mamba-2`、`46 Modern-MoE`、`29 SSM-Attn`、`45 Modern-TF` 实现 **`3/3`** 达标（`17 MoE` 为 `1/3`），其余全部为 **`0/3`**（右删失）。

### 2.2 `W5B` 精确同预算 `SlowDecay` 真实语言对照（关键架构分化）

| 配对（精确同 `task / scale / lr / cap_f`） | LR | 基线均值 (`n`) | `SlowDecay` 均值 (`n`) | `Δ = SD − Base` | 解释 |
|---|---:|---:|---:|---:|---|
| `16 Mamba-2 → 47 Mamba-2-SD` (`W512`, `4.00e14 F`) | `3e-3` | `1.9025` (`1`) | `1.9478` (`3`) | **`+0.0453`** | 慢衰减模糊近程统计（显著劣化） |
| `16 Mamba-2 → 47 Mamba-2-SD` (`W512`, `4.00e14 F`) | `1e-3` | `1.9148` (`3`) | `2.0144` (`1`) | **`+0.0996`** | 同上（更严重） |
| `29 SSM-Attn → 49 SSM-Attn-SD` (`W512`, `4.00e14 F`) | `3e-3` | `1.9235` (`1`) | `1.9755` (`3`) | **`+0.0520`** | 同上（显著劣化） |
| `29 SSM-Attn → 49 SSM-Attn-SD` (`W512`, `4.00e14 F`) | `1e-3` | `1.9489` (`3`) | `2.0790` (`1`) | **`+0.1301`** | 同上（更严重） |
| **`27 Gated-DeltaNet → 48 GDN-SD`** (`W512`, `1.69e14 F`, **纯初始化**) | `3e-3` | `2.0915` (`1`) | **`2.0728`** (`3`) | **`-0.0187`** | **Delta 主动覆写免除慢衰减税！** |
| **`27 Gated-DeltaNet → 48 GDN-SD`** (`W512`, `1.69e14 F`, **纯初始化**) | `1e-3` | `2.1125` (`3`) | **`2.1043`** (`1`) | **`-0.0082`** | 同上（零劣化且略优） |
| `27 Gated-DeltaNet → 48 GDN-SD` (`W2048`, **纯初始化**, 注意暴露截断) | `3e-3` | `2.0286` (`2`, `4.00e14 F`) | `2.0526` (`1`, `3.39e14 F`) | `+0.0240` | `48` 触达 `exposure_cap=67.1M B` 早停（`@13.4M B`: `2.3126 vs 2.2640`） |

> 机制解释：秩 1 标量衰减 SSM（`Mamba-2`）慢衰减时会将远古 token 持续叠加进有限近程表示，造成自然语言预测税；而 **Delta 规则（`Gated-DeltaNet`）通过误差项 $(v_t - \alpha_t S_{t-1} k_t) k_t^\top$ 主动覆写旧键值**，因而同时享有长程精确检索能力（`W5A 13/16`）与零近程自然语言税！

---

## 三、Chinchilla 3 种子等算力包络线、`W2048` 长上下文崩塌与 `WN` 对照

![Fig 17 — Chinchilla 3-Seed Iso-FLOP Envelopes, W2048 Context Collapse & WN Control](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/figures/fig17_chinchilla_3seed_envelopes_and_w2048_context.png)

*图 17（[fig17_chinchilla_3seed_envelopes_and_w2048_context.png](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/figures/fig17_chinchilla_3seed_envelopes_and_w2048_context.png)）：左，`512 MiB` 流式语料去重后 Chinchilla 包络线；中，`W2048` 长上下文排名；右，`W4C WN` 语料缩减零对照。*

- **Chinchilla `2.00e15 F` 去重结果**（严格区分 `scale` 与 `lr`）：
  - `11 LSTM` 呈现经典 U 型包络：**`med (1.6669±0.0041, 87.7M B)`** < `base (1.6840±0.0045, 339.0M B)` < `large (1.7766, 39.4M B)`。
  - `29 SSM-Attn`：`base (1.7203±0.0045)` < `med (1.8034±0.0199 @ 1.5e-3)` < `large (1.9502)`。
  - `16 Mamba-2`：`med (1.7732±0.0017 @ 1.5e-3)` ≈ `base (1.7750±0.0053)` < `large (1.8487)`。
  - `45 Modern-TF`：`base (1.7830±0.0018)` < `med (1.8302±0.0169 @ 1.5e-3)` < `large (1.9539)`。
  - `13 TF-4H`：`base (1.7950±0.0450)` < `med (1.8940±0.0176 @ 7e-4)` < `large (2.3631)`。
  - `46 Modern-MoE med`（单种子最优 `lr=1.5e-3`）：**`1.7308`**（`7e-4` 3 种子为 `1.7852±0.0234`）。
- **`W2048` 长上下文缩放（`lr=3e-3`）**：
  - `11 LSTM (1.8070, 67.8M B)` > `14 TCN (1.9454, 117.7M B)` > `27 GDN (2.0286, 79.2M B)` > `48 GDN-SD (2.0526*, 67.1M B / 3.39e14 F)` > `47 Mamba-2-SD (2.1126, 13.7M B)` > `49 SSM-Attn-SD (2.2185, 13.6M B)` > `45 Modern-TF (2.2210, 13.4M B)` >> **`13 TF-4H (3.5610, 13.4M B)`**（`*48` 触达 `exposure_cap=67.1M B` 早停，未满 `4.00e14 F`）。
  - `45` 与 `13` 严格执行完全相同的 `818` 步 / `13.4M B`，证明 `13 TF-4H` 的 `-1.340 bit/B` 崩塌源于**绝对位置编码在 `5.06×` 低暴露下的严重欠训练**。
- **`W4C WN`（`128 MiB` 语料缩减零对照）**：`11/13/16/46` 与 `W512` 差值分别为 `-0.0030 / -0.0195 / +0.0011 / -0.0021 bit/B`（最大暴露仅 `0.190×–0.250×` 语料，验证零重复稳定性，不代表多轮重复暴露税）。

---

## 四、工作记忆：`W4A` 捷径彻底撤回 vs `W5A` 零捷径双射 KV 绑定突破

![Fig 18 — Working-Memory Shortcut Retraction vs Zero-Shortcut Bijective KV & SlowDecay](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/figures/fig18_working_memory_shortcut_retraction_and_bijective_kv.png)

*图 18（[fig18_working_memory_shortcut_retraction_and_bijective_kv.png](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/figures/fig18_working_memory_shortcut_retraction_and_bijective_kv.png)）：左，`W4A` `BoV*` 词袋捷径证伪（`0/248` 通过）；右，`W5A` 零捷径双射 KV 与 `SlowDecay` 联合门控热图（`lr=3e-3`，`27/164` 总通过含 `lr=1e-3`）。*

### 4.1 撤回：`W2B / W3A / W4A`（`0 / 248` 通过真键值绑定门控）

详见 [w4a_shortcut_counterfactual_audit.md](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/experiments/server_8h_v02/results/w4a_shortcut_counterfactual_audit.md)：在 `S_mem_v2` / `S_mem_k{1,2,4,8}`（有放回采样）上，精确 `BoV*` 词袋参考（完全忽略 `query_key` 与键）即可复现全部注意力模型表现，`W2B (0/24)`、`W3A (0/96)`、`W4A (0/128)` 最大正向 `ΔQSWAP` 仅 `0.0079 bit`、最大 `ΔKSHUF` 仅 `0.0060 bit`、`Q_FLIP ≤ 0.4%`。

### 4.2 突破：`W5A` 全量 `164 / 164` 零捷径双射 KV（`27 / 164` 通过）

详见 [w5a_bijective_counterfactual_audit.md](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/experiments/server_8h_v02/results/w5a_bijective_counterfactual_audit.md)。每序列无放回排列使 `BoV* == L0` 精确成立（`0.000000` 捷径比特），且 `query` 直置读出位 `127`。实现贝叶斯下界核验（`n=1,024` 留出集，零泄漏）：`bij4 = 0.3332 bit`（理论 `0.3656`），`bij8 = 0.3858 bit`（理论 `0.4268`），`bij16 = 0.5160 bit`（理论 `0.4817`）。

| 模型 | `bij4` (`3e-3` / `1e-3`) | `bij8` (`3e-3` / `1e-3`) | `bij16` (`3e-3`) | 合计真通过 |
|---|---:|---:|---:|---:|
| **`48 GDN-SD`**（纯初始化差异） | **`4/4` (`0.350`) / `2/2` (`0.340`)** | **`4/4` (`1.118`) / `2/2` (`0.381`)** | **`1/4` (`3.518`)** | **`13 / 16`** |
| `47 Mamba-2-SD` | **`4/4` (`0.337`) / `2/2` (`0.342`)** | `0/4` (`3.001`) / **`2/2` (`0.370`)** | `0/4` (`4.002`) | `8 / 16` |
| `49 SSM-2L-SD*`（`2L SSM+pos`） | `2/4` (`1.191`) / **`2/2` (`0.342`)** | `0/4` (`3.001`) / `1/2` (`1.724`) | `0/4` (`4.004`) | `5 / 16` |
| `44 TF-2L-RoPE` | `0/4` (`2.001`) / `1/2` (`1.185`) | `0/4` / `0/2` | `0/4` | `1 / 16` |
| `50 Attn-SSM-Rev-SD`（`[Attn, SSM-SD]`） | `0/4` (`1.999`) | `0/4` (`3.001`) | `0/4` (`4.004`) | `0 / 12` |
| `13 TF-4H` / `43 TF-1L` / `11 LSTM` / 全部快衰减基线 | `0 / 30` | `0 / 30` | `0 / 28` | **`0 / 88`** |

- 阳性样本特异性极强：`Q_FLIP` 为 **`85.6%–100.0%`**、`ΔQSWAP` 为 **`+1.671 ~ +6.990 bit`**、`ΔKSHUF` 为 **`+1.545 ~ +6.011 bit`**，而无关干扰词打乱 `|ΔDSHUF| ≤ 0.003 bit`。
- 严格同条件比较提示：在 `bij4` 与 `bij8` 上**初始记忆保持（`ret125: 0.000 → 0.225–0.325`）**是可学习性的决定性开关；在 `bij16`（95 干扰词）上仅 **`48 GDN-SD`** 出现 `1/4` 突破（部分能力，准确率 `17.19%` vs 随机 `6.25%`），不得夸大为普遍攻克 `bij16`。

---

## 五、跨模态范式阶梯（视觉 `V`、合成世界 `S_*` 与经典 CPU `O`）

![Fig 19 — Cross-Domain Paradigm Ladders: Vision, Synthetic Inductive Bias & CPU Classics](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/figures/fig19_cross_domain_paradigm_ladders_and_cpu_refops.png)

*图 19（[fig19_cross_domain_paradigm_ladders_and_cpu_refops.png](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/figures/fig19_cross_domain_paradigm_ladders_and_cpu_refops.png)）：左，CIFAR-10 等 FLOP 阶梯；中，非记忆合成归纳偏置世界；右，任务 `O` 经典 CPU 学习器 `Ref-Ops v0.2` 范围。*

- **视觉 `V`（CIFAR-10, `lr=1e-3`, 精确等 FLOP `@2.42e13 F`, 3 seeds）**：`34 AlexNet (27.8%) > 31 ConvNeXt (36.3%) > 7 Plain20 (39.4%) > 8 ResNet20 (39.7%) > 32 MLP-Mixer (41.2%) > 33 LeNet (42.7%) > 11 LSTM (44.0%) > 6 MLP (48.9%) > 13 TF-4H (57.0%) > 9 ViT-small (57.5%)`。在更高预算 **`4.97e14 F`** 时，`7 Plain20 (21.3%) > 8 ResNet20 (23.2%) > 13 TF-4H (31.5%) > 11 LSTM (35.3%) > 9 ViT (36.7%)`（`13` 反超 `11`）。
- **合成归纳偏置世界（`W2B`, `@2.52e9 F`, 4 世界）**：`6 MLP` 在 `S_loc_v2 (+0.445b)`、`S_het_v2 (+0.478b)`、`S_mix_tau05 (+0.108b)` 上均遥遥领先 `13 TF-4H` 与 `8 ResNet20`（注：低 FLOP 下 `ResNet20` 仅得 `640` 样本暴露，`MLP` 为 `16,384`——凸显等 FLOP 与等暴露的巨大差异）。
- **经典 CPU `O`（`8×8` 手写数字，`Ref-Ops v0.2`）**：`38 RBF-SVM (2.56%)`、`37 Random-Forest (2.73%)`、`4 Histogram-GBDT (3.17%)`、`2 Linear-SVM (7.29%)`、`1 Perceptron (8.12%)`、`3 CART (14.66%)`、`39 Gaussian-NB (17.11%)`。

---

## 六、零查表计算图结构律（`LOFO / LOSO / LOTO`）与 Goal E `1%` 误差预算

![Fig 20 — Zero-Lookup Pre-Training Structural Law (LOFO/LOTO) & Goal E Error Budget](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/figures/fig20_zero_lookup_law_lofo_loto_and_error_budget.png)

*图 20（[fig20_zero_lookup_law_lofo_loto_and_error_budget.png](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/figures/fig20_zero_lookup_law_lofo_loto_and_error_budget.png)）：左，`W512 @ 1.98e14 F` 严格 `LOFO`；中，线性算力成本 `C(W512, 2.20b)` 的 `LOFO vs Rand5` 乐观偏差；右，对数尺度下的误差预算分解 vs `1%` 目标。*

### 6.1 零查表验证与跨模态单原语相关性

完整结果见 [unified_efficiency_law_audit.md](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/experiments/server_8h_v02/results/unified_efficiency_law_audit.md)（`57` 个拓扑，**改名不变性 `max_abs_diff = 0.00e+00`**）：

| 验证切分 | 最佳零查表特征集 | `n` | RMSE | 中位误差 | P90 | `≤1%` 覆盖 | `ρ` | `PairAcc` | `Rand5` 中位 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`W512 @ 1.98e14 F` (`LOFO`)** | `L0_pure_graph_ratios` | `17/17` | **`0.1776`** | **`4.78%`** | `10.28%` | `5.9%` | **`+0.6962`** | **`75.7%`** | `5.01%` |
| `W512 @ 1.98e14 F` (`LOFO` 基线) | `B1_params_only` | `17/17` | `0.5883` | `13.74%` | `20.18%` | `5.9%` | `-0.7569` | `17.6%` | `9.53%` |
| **`GoalE C(W512, 2.20b)` (`LOFO`)** | `L2b_c_unit_plus_params` | `22/23` | `0.8645` | **`33.87%`** | `78.44%` | `0.0%` | `+0.4120` | `67.5%` | `30.82%` |
| `GoalE C(W512, 2.15b)` (`LOFO`) | `L2b_c_unit_plus_params` | `21/23` | `0.8142` | `38.81%` | `92.68%` | `0.0%` | `+0.3047` | `63.3%` | `34.88%` |
| `Chinchilla 4.00e14 F` (`LOFO`) | `L1_graph_plus_params` | `21/21` | `0.4561` | `10.93%` | `28.75%` | `0.0%` | `+0.6273` | `71.9%` | `12.50%` |
| `Chinchilla 4.00e14 F` (`LOSO`) | `L2_graph_plus_c_unit` | `21/21` | `0.4750` | `15.62%` | `31.60%` | `4.8%` | `+0.6649` | `74.3%` | `12.88%` |
| `Byte W512+W2048` (`LOTO`) | `B1_c_unit_only`（图特征失效） | `24/24` | `0.3644` | `11.15%` | `21.77%` | `4.2%` | `+0.5487` | `69.9%` | `6.16%` |
| `Vision V @ 2.42e13 F` (`LOFO`) | `B1_params_only`（多特征过拟合爆炸） | `10/10` | `0.1131` | `5.48%` | `36.89%` | `10.0%` | `-0.3598` | `40.0%` | `5.64%` |

- **单原语跨模态一致性与族内验证**：
  - 全体 `W512 @ 1.98e14 F`（`n=17`）：**`phi_depth` `ρ = -0.7321`（`p = 0.0008`）**、`dag_r_res / log_dag_lmax` **`ρ = -0.7276`（`p = 0.0009`）**、`ret125_init` **`ρ = +0.5928`（`p = 0.0121`）**。
  - **严格 `Transformer` 族内（`n=13`）**：**`phi_depth` `ρ = -0.6992`（`p = 0.0078`）**——排除了“仅区分 `TF vs 非 TF`”的伪相关！
  - **严格非 TF 族内（`n=4`: `16, 29, 47, 49`）**：`ret125_init` **`ρ = +1.0000`**。
  - **跨模态视觉 `V @ 2.42e13 F`（`n=10`）**：**`phi_depth` `ρ = -0.6930`（`p = 0.0263`）**（与语言同号同量级！）。
  - **关键反例（`41 AttnRes-TF`）**：拥有全场最高 `lmax = 167`（`phi_depth = -1.1709`），但 `@1.98e14 F` 仅得 **`2.4849 bit/B`**，揭示 `autograd DAG` 中 softmax 跨层聚合会虚增边数却不等价于真正的串行组合算子深度。

### 6.2 对 Goal E（`1%` 预测误差目标）的诚实裁决

- **结论：当前明确无法达到 `1%` 样本外线性算力预测精度**（最佳实践距离目标仍差 **`~34×`**，且 `Vision` `n=9` 高维 Ridge 出现数值爆炸）。
- **定量误差预算**：
  1. **不可约种子与 BF16 波动底线**：`W512` 终点种子 CV 中位 **`0.375%`**（P90 **`1.11%`**），`V` 终点种子 CV 中位 **`1.868%`**（已超过 `1%`），`med-13` 高 LR 复跑差达 `0.060 bit/B`（`2.8%`）。
  2. **缺失的关键结构原语**：当前 `__torch_dispatch__` 提取器尚未编码 **位置编码外推不变性（`RoPE` vs 绝对位置，导致 `W512+W2048 LOTO` 失败）**、**真正的串行算子复合深度（区分 `AttnRes` softmax 边）**、以及 **状态覆写规则 vs 标量衰减（区分 `GDN` 与 `Mamba-2` 的 `W5B` 权衡）**。
  3. **小样本与高维特征过拟合**：在 `n=9..22`、`4–8` 架构族下拟合 `5–6` 个特征仍受外推方差支配，必须转向更大规模同协议族库与更少更底层的第一性原理不变量。

---

## 七、可复现交付物与下一步行动

- 核心脚本与结果均位于 [server_8h_v02](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/experiments/server_8h_v02)：
  - [unified_isoflop_analysis.py](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/experiments/server_8h_v02/unified_isoflop_analysis.py) → [unified_isoflop_report.json](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/experiments/server_8h_v02/results/unified_isoflop_report.json) / [.md](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/experiments/server_8h_v02/results/unified_isoflop_report.md)
  - [fit_unified_efficiency_law.py](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/experiments/server_8h_v02/fit_unified_efficiency_law.py) → [unified_efficiency_law_audit.json](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/experiments/server_8h_v02/results/unified_efficiency_law_audit.json) / [.md](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/experiments/server_8h_v02/results/unified_efficiency_law_audit.md)
  - [audit_mem_counterfactual.py](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/experiments/server_8h_v02/audit_mem_counterfactual.py) → [w4a_shortcut_counterfactual_audit.md](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/experiments/server_8h_v02/results/w4a_shortcut_counterfactual_audit.md) / [w5a_bijective_counterfactual_audit.md](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/experiments/server_8h_v02/results/w5a_bijective_counterfactual_audit.md)
  - [generate_report14_figures.py](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/experiments/server_8h_v02/generate_report14_figures.py) → `fig16–fig20`（全部 `220 DPI`，已逐张目视核验）。
- **下一阶段最有信息价值的 3 个实验方向**：
  1. **补齐结构原语 V2**：在图提取器中直接从张量变换识别 *Delta-rule 覆写 vs 加法累积*、*相对旋转不变性（RoPE）* 及 *剔除聚合权点的串行算子深度*，重测 `W512+W2048 LOTO` 与 `41 AttnRes-TF`。
  2. **扩展 `GDN-SD` 真实语言多尺度 Chinchilla 与 `bij16` 预算扫描**：验证 `GDN-SD` 在 `W_Med / W2048 / 2.00e15 F` 下是否持续维持“长记忆强 + 无自然语言税”双优势。
  3. **真实多轮重复暴露实验（`WN_rep`）与 CUDA 逐项反向/优化器内核计量**：将 `WN` 语料进一步缩至 `8–16 MiB` 以实测 `2×–8×` 重复暴露税，并闭合 `bwd/AdamW` CUDA 硬件计数。
