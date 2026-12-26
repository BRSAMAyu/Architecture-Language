# 双 RTX 4090 首轮八小时实验方案 · v0.2（基于 Codex `Server-8h` 修订与开跑前就绪版）

**版本**：`v0.2` · **日期**：2026-12-26 · **服务器状态**：SeetaCloud 2× RTX 4090 **保持暂停**（本轮未连接、未消耗任何 GPU 机时）。  
**本包性质**：基于 Codex 只读原方案 [Server-8h/README.md](file:///Users/a/research/CGI%20asset/Architecture-Language/Server-8h/README.md) 完成 **6 项科学/工程核心修订**，并已补齐**全部本地离线可执行代码、数据校验器、3 口径 FLOP 审计器、分片 Parquet 归档库及 10 项开跑前自动化门禁**（Codex 原目录零修改）。

**相关文件**：[models_v02.csv](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/experiments/server_8h_v02/models_v02.csv) · [matrix_v02.csv](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/experiments/server_8h_v02/matrix_v02.csv) · [plan_v02.py](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/experiments/server_8h_v02/plan_v02.py) · [worlds_v02.py](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/experiments/server_8h_v02/worlds_v02.py) · [models_v02.py](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/experiments/server_8h_v02/models_v02.py) · [flop_accounting_v02.py](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/experiments/server_8h_v02/flop_accounting_v02.py) · [archive_v02.sql](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/experiments/server_8h_v02/archive_v02.sql) · [archive_store_v02.py](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/experiments/server_8h_v02/archive_store_v02.py) · [prepare_datasets.py](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/experiments/server_8h_v02/prepare_datasets.py) · [runner_v02.py](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/experiments/server_8h_v02/runner_v02.py) · [test_server_8h_v02.py](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/experiments/server_8h_v02/test_server_8h_v02.py)

---

## 零、相对 Codex 原版 `Server-8h` 的 6 项核心修订总表

| # | 章节 | Codex 原版问题（已定量核验） | v0.2 修订方案 |
|---|---|---|---|
| **1** | §4/§5 | `V` 上限 `3e14` 导致 `ViT/TF-4H` 仅跑 `9.3` 轮截断；3-LR 敏感性压到最后 | `V/VP` 提至 **`1.2e15` FLOPs**（约 `37` 轮）；新增 **`A0_LR`（`16` 条）前移 3 档 LR 校准**（`3e-4, 3e-3`，直接复用 `A1/B1` 的 `1e-3`） |
| **2** | §3/§4 | `W` 用 `T=128` 字节（`14 TCN` 感受野恰好 `128` 全覆盖）且 `WikiText-2` 仅 `10.9 MB` | 主语料升级为 **`WikiText-103` raw**（`≥200 MB` 唯一字节），主上下文提至 **`W512`（`T=512`, `cap_F=4e14`）**，并在 `B2` 保留 **`W128`（`12` 条）**专门测短→长上下文反转 |
| **3** | §3/§5 | 单一 `S_loc` 世界在 `n=64` 即达贝叶斯噪声底 `0.4690`，且偏向 CNN、`Softmax` 理论增益恒 `0` | 扩充为 **3 个正交精确贝叶斯世界**：`S_loc`（`n_tr=256`，`Softmax` 仅留 1 对 sanity）、**`S_het`**（位置特异，检验 §9.2 CNN 共享失效反转）、**`S_mem`**（`L=128, V=48` 键值检索，256 假设，检验 $b_{\text{work}}<R_{\text{query}}$） |
| **4** | §1/§2 | 高风险 `19 Adaptive-depth` 占 `B1`，而 `27 Gated DeltaNet`、`29 Hybrid` 被压到 `C3`，漏了 `Kimi AttnRes` | 型号扩至 **41 项**（保留 `01–40` 原编号，新增 **`41 AttnRes-TF`**）；`19` 降入 `C1`，将 **`27`、`29`、`41` 提入首轮 `B1`**；每条启动前自动接入零查表 [graph_primitive_extractor.py](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/scripts/graph_primitive_extractor.py) |
| **5** | §6 | 全部任务等长模拟掩盖极端双峰（`O`/`S_*` 单条仅几秒）；缺中规模档与跨尺度检验 | 实施**双峰无屏障调度器**（`micro` 槽位 `4` 路并发清空 `O/S_*` + `macro` 独占整卡）；新增 **`B3 W_Med`（`12` 条，`9.37M–21.68M` 参数）**检验小→中模型倍率稳健性 |
| **6** | §7/§8 | 原 `archive.sql` 逐 step 写 `blob` 会触发 `600k+` 碎文件与 `fsync` 风暴；无 CUDA 执行器代码 | 改为 **分片 zstd `Parquet` `event_segment`** + **BF16 交付权重** + **验证预警阈值带 `1.02×` 加密** + **保留 `init + latest/final` FP32 恢复包**；已写完可运行全套 PyTorch 代码并通过 **10/10 离线门禁** |

---

## 1　总共测什么（41 项模型与机制清单）

保留 Codex `01–40` 原编号，新增 `41 AttnRes-TF`（Kimi 2026 深度注意力残差）：

| 批次 | 编号与方法 | 数量 | 主要科学比较 |
|---|---|---:|---|
| CPU | `01 Perceptron`、`02 Linear-SVM`、`03 CART`、`04 Histogram-GBDT` | 4 | 经典学习器与小网络共用 `O` 切分（`Ref-Ops v0.2` 双口径） |
| A（核心） | `05 Softmax`、`06 MLP`、`07 Plain20`、`08 ResNet20`、`09 ViT-small`、`10 Elman-RNN`、`11 LSTM`、`12 GRU`、`13 Transformer-4H` | 9 | 线性、MLP、局部共享、残差、全局混合、循环与门控 |
| B（前沿机制） | `14 TCN`、`15 Transformer-1H`、`16 Mamba-2`、`17 MoE-2of8`（真稀疏分发）、`18 Tied-Transformer`、**`27 Gated-DeltaNet`**、**`29 SSM-Attention (3:1 Hybrid)`**、**`41 AttnRes-TF`** | 8 | 上下文窗口、单/多头、选择性扫描、稀疏容量、权重复用、Delta 状态规则、混合架构、深度残差注意力 |
| **首轮核心总计** | **CPU 4 + GPU 17** | **21** | **覆盖 1958–2026 关键计算元语（另含 `W_Med` 中规模 4 骨干）** |
| C1–C3（余量扩展） | `19 Adaptive-depth`、`20 MQA`、`21 GQA`、`22 Latent-KV`、`23 SwiGLU`、`24 RoPE`、`25 Post-LN`、`26 TTT-Linear`、`28 RWKV`、`31 ConvNeXt`、`32 MLP-Mixer`、`33 LeNet`、`34 AlexNet` | 13 | 单变量拆解现代 Transformer 变体与更多视觉/序列基线 |
| 专项与备用 CPU | `30 Diffusion-LM`、`35 I-JEPA`、`36 World-model`、`37 RF`、`38 RBF-SVM`、`39 GNB`、`40 k-NN` | 7 | 独立目标/评估或 `cpu_extra_v02.csv`（240 条备用条件） |

---

## 2　首轮实际运行矩阵（`matrix_v02.csv`，`343` 行）

| 批次 | 任务与条件 | GPU 条数 | 累计主力 GPU | 算力上限合计 (`cap_F`) | 回答的问题 |
|---|---|---:|---:|---:|---|
| `A1` | `O`（`05–13`），`V`（`06,07,08,09,11,13`），`W512`（`10–13`），种子 `1709` | 19 | 19 | `8.809e15` | 主比较完整曲线骨架 |
| `A0_LR` | `V`（`07,08,09`）+ `W512`（`10,11,13,16,18`）× `{3e-4, 3e-3}` | 16 | 35 | `1.120e16` | 前移 3 档 LR 校准（复用 `1e-3`） |
| `A2` | 同 `A1`，种子 `2713, 3911` | 38 | 73 | `1.762e16` | 3 种子方向一致性 |
| `A3` | `S_loc`（`06,08,13`×4 + `05`×2）、`S_het`（`06,08,13`×4）、`S_mem`（`14,11,16,27,13`×4） | 46 (micro) | 119 | `5.300e13` | 3 个正交世界 $\Delta_{\text{experience}}$ 与共享/记忆双反转 |
| `B1` | `W512` 上 `14,15,16,17,18,27,29,41` × 3 种子 | 24 | 143 | `9.600e15` | 8 项前沿机制对照 |
| `B2` | `VP`（`06,08,09`×3）+ `W128`（`14,11,16,13`×3） | 21 | 164 | `1.320e16` | 空间置换反转 + 短/长上下文反转 |
| `B3` | `W_Med`（`T=512`, `d=384, L=6`: `13,16,17,29`×3） | 12 | **176** | `2.400e16` | `9.37M–21.68M` 中规模倍率稳健性 |
| `C1–C7` | 余量池（`19–28`、`31–34`、额外合成世界对、`WN`、`5101/6211`） | 155 | — | `4.290e16` | 主力完成后无缝顺延 |
| `CPU` | `O` 上 `01–04` × `{512, 1536, 3072}` | 12 CPU | — | — | 经典基线 + `cpu_extra_v02.csv`（240 条） |

---

## 3　数据与隔离测试协议

- **`O`（OptDigits）**：复用只读 [optdigits.npz](file:///Users/a/research/CGI%20asset/Architecture-Language/Training-History/data/optdigits.npz)（已校验 SHA-256 `4bda60fc04f1b1d884fe77fe4939f12e39879b4bccbcf60acdb83a7f437ea6f3`）。
- **`V` / `VP`（CIFAR-10）**：种子 `702` 分层切分（45k/5k/10k），仅用训练集均值方差，无裁剪/翻转/Mixup；`VP` 用 PCG64 种子 `708` 的 1024 项空间置换（`vp_perm_708.npy`），已通过零训练 MLP 列重排等价校验。
- **`W512` / `W128` / `W_Med`（WikiText-103 raw）**：字节级（词表 `256` + `BOS=256`），训练与评估均按固定长度切块重置状态，`>40B` 跨集重复行审计在 `prepare_datasets.py --fetch-real` 内置。
- **3 个正交合成世界（`worlds_v02.py`，正式根种子需在运行前 `commit_formal_root` 承诺 SHA-256）**：
  - `S_loc`（8×8 相邻边 XOR，224 规则，10% 噪声，噪声底 `0.4690 bit`）
  - `S_het`（64 位置特异规则，128 规则，10% 噪声，预期 `MLP > ResNet20` 复现 Codex §9.2 反转）
  - `S_mem`（`L=128, V=48`，16 组 `(key, val)` 经 94 个干扰 token 后查询，256 世界假设 `(offset, shift)`，5% 噪声，理论底 `0.4817 bit`，均匀基准 `4.0000 bit`）

---

## 4　训练配方与核算规范

- **统一优化器（与 Codex §4.2 一致）**：AdamW `beta=(0.9, 0.999), eps=1e-8`，矩阵权重衰减 `0.01`（bias/norm 不衰减），梯度裁剪 `1.0`，前 `32` 步线性预热后恒定学习率。CUDA 下 BF16 混合精度 + FP32 主权重/损失/优化器状态。
- **关键模型实现核验**：
  - `16 Mamba-2`：纯 PyTorch 并行因果衰减双线性状态扫描（零 Triton 黑盒漏计，跨 CPU/MPS/CUDA 一致）；
  - `17 MoE-2of8`：**真实稀疏专家分发**（按 `torch.where(topk_idx == e)` 只 Gather 命中 token 执行 `expert_e`，记录真实负载与辅助均衡损失 `0.01`）；
  - `27 Gated-DeltaNet`：严格因果 $S_t = \alpha_t S_{t-1} + \beta_t (v_t - \alpha_t S_{t-1} k_t) k_t^\top$；
  - `41 AttnRes-TF`：每层以可学习伪查询 `w_l` 对 `[h_0, ..., h_{l-1}]` 做深度维 Softmax 聚合；
  - **全部 12 项字节序列模型均已通过严格因果泄漏测试（改变未来 `t≥16` token，前缀输出最大差 `<1e-4`）**。
- **3 口径 FLOP 对账（`flop_accounting_v02.py`，强制 `<2%` 门禁）**：
  1. `dispatch_step_flops`（`TorchDispatchMode` 实测，且自动检测 cuDNN 融合 RNN 是否绕过 `aten.mm` 避免双计/漏计）；
  2. `analytical_step_flops`（模块级真实形状与真实 MoE 路由 token 数求和）；
  3. `extract_model_graph_primitives`（直接调用零查表真计算图提取器）。

---

## 5　评价体系与 `Ref-Ops v0.2`

- 沿用 Codex 修订后主轴：达标训练成本 $C_A(T,d) = \inf\{C: L_{A,T}(C) \le d\}$ 与对数效率差 $e_{A:B} = \log_2(C_B/C_A)$，同时并列预测增益 $g$、训练增益 $g^{\text{train}}$、跨世界经验贡献 $\Delta_{\text{experience}} = \frac{1}{2}(L_{A\to B}+L_{B\to A}-L_{A\to A}-L_{B\to B})$、可达覆盖率 $R^{\text{reach}}$ 及连续对数预算 `AUC`。
- CPU 经典模型严格拆分浮点运算与比较/排序/计数运算，主轴 `cmp:FLOP=1`，同步保存 `0.25` / `4.0` 敏感性带；`k-NN` 标为惰性学习不计训练 FLOPs。
- 阈值预设沿用 `O/V/VP/W*/S_*`，封存后通过 `rescore_readonly`（SQLite `mode=ro` URI）可在**零写入、零重训**下复算任意新阈值与区间。

---

## 6　双峰调度与 8 小时离线容量模拟（`bimodal_demo_simulation.json`）

按 450 分钟主窗口、**`1.25×` 安全余量**、微任务（`O/S_*`）每卡 **`4` 路并发**（含 `1.15×` 并发降速折算）模拟：
- **主力 `176 / 176` 全部完成，甚至可覆盖全队列 `331 / 331`（含全部 `C1–C7`）**；
- 预测双卡结束时间：**`GPU0 = 344.53 min`、`GPU1 = 344.73 min`**（距 450 min 仍余超 105 分钟缓冲区，不含首次真实测速偏差）。

*(注：真实步耗时待开机后按前 10+50 步校准写入 `timing.csv`，再用 `plan_v02.py --times timing.csv` 动态重算。)*

---

## 7　分片归档与存储精确预估（`archive_v02.sql` + `archive_store_v02.py`）

- 将原版逐 step `blob` 改为 **`event_segment`**（每 `256` 步或 2 分钟写入 1 个 zstd 压缩 `Parquet` 分片，彻底消除 `600k+` 碎文件与 `fsync` 风暴）。
- **基于 `preflight_report.json` 真实参数量的 176 条主力轨迹存储精确预估**：
  - BF16 交付权重（`20–45` 份/条，含阈值带 `1.02×` 加密）：**`22.76 GB`**
  - FP32 恢复包（滚动保留 `init + latest/final`）：**`8.18 GB`**
  - zstd Parquet 分片日志与探针：**`0.93 GB`**
  - **小计：`31.87 GB`** · **含 +25% 余量总计：`39.84 GB`**（可稳妥装入 50 GB+ 持久化数据盘）。

---

## 8　本地开跑前预检实测结果与开机一键清单

### 8.1 本地离线预检结果（零 GPU 计费，全部通过）
- **33 组模型×任务 3 口径 FLOP 对账（[preflight_report.json](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/experiments/server_8h_v02/preflight_report.json)）**：**`33 / 33` 全部通过 `<2%` 门禁**（其中 **32 组精确误差 `0.000%`**，`W128-41 AttnRes-TF` 误差 `0.267%`）。
  - 参数量范围：`O` `650–101.6k` · `S_mem` `38.3k–111.9k` · `V` `269.7k–1.84M` · `W128/W512` `329.6k–3.68M`（`MoE-2of8` 激活 `1.90M`）· `W_Med` `9.37M–21.68M`（`MoE-2of8` 激活 `11.04M`）。
- **本地全链路冒烟（[smoke_summary.json](file:///Users/a/research/CGI%20asset/Architecture-Language/Antigravity-Research/experiments/server_8h_v02/smoke_out/smoke_summary.json)）**：`12` 条端到端轨迹（覆盖 `O`、`S_loc`、`S_het`、`S_mem`、`V`、`VP`、`W128-MoE`、`W128-AttnRes` 及 4 项 CPU 经典）全部 `sealed`，归档库校验 **`248` blobs、`fk_errors = 0`、`corrupt = []`、`ok = true`**。
- **10 项开跑前自动化门禁（`test_server_8h_v02.py`）**：
  1. 双峰排程无重叠且 `176/176` 主力入窗 ✓
  2. 3 个正交合成世界精确贝叶斯后验与 $\Delta_{\text{experience}}$ 恒等式 ✓
  3. 全部主力模型前向/反向有限梯度、严格因果隔离与 `<2%` FLOP 对账 ✓
  4. `VP` 空间置换可逆性 & 零训练 MLP 列重排等价 ✓
  5. `17 MoE-2of8` 真实稀疏分发 (`sum(loads) == B·T·2`, 非全量稠密) ✓
  6. `archive_v02.sql` 硬件无关 `run_id`、单领租约、分片单调、封存不可变 ✓
  7. `O-08 ResNet20` 连续 6 步 vs 第 3 步暂停并恢复，**最终 `actual_f`、`error_rate` 与 `nll_bits` 精确等价** ✓
  8. 封存后 `rescore_readonly` **DB SHA-256 零变动**并复算新阈值穿越区间 ✓
  9. 4 项 CPU 经典模型真实拟合与 `Ref-Ops v0.2` 核算（`k-NN` 返回 `None`）✓
  10. 精确存储预估 `39.84 GB < 40 GB` + Cycle 1/2 冻结 SHA-256 完好 ✓

### 8.2 待你审阅拍板后的开机一键执行步骤
> 当前服务器仍处于**暂停状态**。获你确认后执行：
```bash
# 1. 上传代码包与 optdigits.npz/pendigits.npz 到持久数据盘（检查 >= 50 GB 空闲）
python3 runner_v02.py --mode preflight --out-json preflight_cuda.json

# 2. 准备正式数据（随机生成正式根种子并先落盘 SHA-256 承诺！）
python3 prepare_datasets.py --prepare-worlds ./data/worlds --formal-root <SEALED_INT> --n-pairs 6
python3 prepare_datasets.py --fetch-real ./data

# 3. 测前 10+50 步耗时填 timing.csv，复核双峰排程
python3 plan_v02.py --times timing.csv --minutes 450 --margin 1.25 --output plan_live.csv

# 4. 双卡独立拉起（不等待另一张卡）+ 后台 CPU 经典队列
python3 runner_v02.py --mode gpu-worker --device cuda:0 --phases A1,A0_LR,A2,A3,B1,B2,B3 --data-dir ./data --out-dir ./run_live &
python3 runner_v02.py --mode cpu-worker --phases CPU --data-dir ./data --out-dir ./run_live &
```
*(若在 `runner_v02.py` 正式并行多进程运行前需启用双卡同时争抢同一 SQLite 队列，建议为每张卡配独立子队列分片或单写协调进程，避免多进程写锁竞争。)*
