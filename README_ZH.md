<div align="center">

# Architecture-Language

### **到底是什么让智能持续扩展？—— 统一视角下的 76 年 AI 架构演进（1950–2026）**

**[English](README.md) · [简体中文](README_ZH.md)**

[![License: MIT / CC-BY-4.0](https://img.shields.io/badge/License-MIT%20%2F%20CC--BY--4.0-0f766e.svg)](LICENSE)
[![Unit Tests: 40/40 Passing](https://img.shields.io/badge/Tests-40%2F40%20Passing-16a34a.svg)](CONTRIBUTING.md)
[![3-Agent Audit](https://img.shields.io/badge/三方独立审查-Antigravity%20%C3%97%20Codex%20%C3%97%20GPT-2563eb.svg)](#-三条独立研究线交叉互审)
[![Data Scale](https://img.shields.io/badge/Scale-72K%20Obs%20%C2%B7%201%2C070%2B%20GPU%20Runs%20%C2%B7%205.08M%20NB101-7c3aed.svg)](DATA_ATTRIBUTION.md)
[![Timeline](https://img.shields.io/badge/Span-1950--2026-334155.svg)](#-核心可视化一览)

*一个公开、可复现、经过三方对抗式互审的科学研究仓库：穿透 Transformer、SSM、GDN、MoE、Looped 与后 Transformer 的繁杂表象，追问单位训练算力智能与 Scaling Factor 的第一性原理。*

</div>

---

> ### **核心总判断**
>
> **七十六年 AI 架构演进史，从来不是一串“发明神秘新算子”的偶然故事。**  
> 它的本质是人类不断**解除原本相互绑定的自由度**——学会在**不可逆合并之前保留有意义的区别**、让**服从同一规律的不同经验尽量共享更新**、**只在存在可重复的梯度冲突处分裂新自由度**，并让**每次决策的访问成本增长慢于总存储容量**。

本仓库整合了 **Antigravity、Codex、GPT 三条独立研究线** 的交叉核验成果，覆盖 **`72,016` 条 1950–2026 对齐历史观测**、**`1,070+` 条双 RTX 4090 受控 GPU 训练轨迹（Waves 1–6，含 Wave 6 `260/260` 全部封存）**、**`1,352` 条 CPU 机制与动力学实验**、**`508` 万条 NAS-Bench-101 记录**、**`86` 个零查表 PyTorch 计算图拓扑** 与 **`31+` 项 2017–2026 前沿机制解剖**。

*我们不藏着失败假说，也不靠挑榜制造假象——我们把自己的撤回记录与突破结论并排公开。*

---

## ⚡ 被硬证据打碎的 6 个常见成见

| 行业常见成见 | 实验与推导揭示的真相 | 证据与直达链接 |
|---|---|---|
| **1. “存在通吃所有数据形态的终极静态架构，或与任务无关的 1% 算力公式”** | **已证伪。** 7 轴矩阵中所有前沿架构的最差轴遗憾均在 `0.73–1.00`：语言/键值绑定王者（`Modern-TF / GDN-MoE`）在远距三元奇偶 `S_hier_d3` 全军覆没（`0/4` 反事实敏感度），而 `MLP / MLP-Mixer / ConvNeXt` 贴近 `5%` Bayes 下界；固定像素置换 `VP` 上 `6 MLP` 击败一切现代模型。反推算力把 `1.35%` 损失误差放大为 **`34%–43%`**。 | [报告 16](Antigravity-Research/reports/16-cycle6-wave6-empirical-synthesis-and-codex-reconciliation-zh.md) · [`fig21`](Antigravity-Research/figures/fig21_7axis_input_agnostic_universality_heatmap.png) · [`Scaling-Mechanisms`](Scaling-Mechanisms/README.md) |
| **2. “Transformer 全靠更强的 Scaling 斜率取胜”** | **不完整。** 在 C4（`10^16 → 8×10^16 F`）上，Transformer 相对 LSTM 的对数算力优势有 **`80.5%`** 在起点就已存在；保持起点优势即可重现 **`79.3%`**（换口径 `63.9%`）的局部指数差。而且**价格项 `P` 与学习质量项 `Q` 常相反**：TTT 32 个配档点中有 `18` 次同档损失更差、但达标总算力更省！ | [`GPT 复核报告`](External-Reviews/GPT-Scaling-Review/SYNTHESIS_REPORT_ZH.md) · [`Scaling-Mechanisms`](Scaling-Mechanisms/README.md) |
| **3. “计算路径越多、连边越密，智能效率越高”** | **方向相反。** 在 NAS-Bench-101 **`11,901` 组严格控制对照（`44,676` 个网络）** 中，路径更多的网络错误率平均高出 **`+1.35 ~ +7.37 pp`**（`94.5%` 拓扑类同向）。**原始信息何时合并**比路径数量重要得多。 | [`跨来源标定.md`](Neural-Efficiency/跨来源标定.md) |
| **4. “等活跃 FLOPs 下用 MoE 做大总参数是免费午餐”** | **在数据重复与视觉上被证伪。** 严格匹配 `lr=1e-3` 与终点 FLOPs 的 `8×` 重复（`W6C`）下，**MoE 比同骨架 Dense 多付 `+47%–49%` 重复税**（`46 vs 45: +0.0252 vs +0.0171`；`52 vs 51: +0.0300 vs +0.0202`）。且视觉 `GDN-Hybrid` `4/4` 对呈**半程全胜、终点全反输（`-0.2342 bit`）**，尽管有效专家高达 **`6.89–7.69 / 8`**！ | [`fig23`](Antigravity-Research/figures/fig23_multi_epoch_repetition_tax_1x_2x_8x.png) · [`wave_matches.csv`](Scaling-Mechanisms/results/wave_matches.csv) |
| **5. “架构决定上限，初始化只是工程调参”** | **已证伪。** 可表达 ≠ 梯度走得到。快衰减 `Mamba-2 / GDN / SSM-Attn` 在 **`0 / 48` 次运行**中困死于 `ret125 = 0.000 → 0.000` 吸收鞍点；只改初始化（`48 GDN-SD`）既能攻破 `bij16`，又能于 `W512` 学会加速遗忘（`β: 0.50 → 0.85`）。ResNet 仅靠数据增强就把优势从 `1.245×` 扩到 `2.324×`。 | [`fig24`](Antigravity-Research/figures/fig24_asymmetric_memory_saddle_and_spectral_dynamics.png) · [`Report14独立复核.md`](Neural-Efficiency/Report14独立复核.md) |
| **6. “小改进叠加就能让扩展指数线性增长”** | **被高估。** `RoPE (-0.0809)` 与 `SwiGLU (-0.0703)` 合用为 `-0.1267`（存在 **`+0.0245 bit` 次可加自重叠**，我方已公开撤回旧表述）。双轴瓶颈公式 $\gamma = ab/(a+b)$ 下，单轴快 `35%` 仅让总指数提升约 **`4%`**。 | [`DATA-CORRECTIONS.md`](Antigravity-Research/collaboration/DATA-CORRECTIONS.md) · [`Scaling-Mechanisms`](Scaling-Mechanisms/README.md) |

---

## 📊 核心可视化一览

<table>
  <tr>
    <td width="50%">
      <img src="Antigravity-Research/figures/fig09_v4_split_axis_1950_2026_evolution.png" alt="1950–2026 单位训练算力演进" />
      <p align="center"><sub><b>图 09（v4）</b>：1950–2026 对齐训练算力演进（分轴放大经典时代 → Transformer 与前沿加速期）。</sub></p>
    </td>
    <td width="50%">
      <img src="Antigravity-Research/figures/fig21_7axis_input_agnostic_universality_heatmap.png" alt="7 轴输入无关通用性热力图" />
      <p align="center"><sub><b>图 21</b>：Wave 6 七轴正则化遗憾矩阵、<code>V → VP</code> 置换跌落及 <code>S_hier_d3</code> 三元敏感度审计（<code>15/56</code>）。</sub></p>
    </td>
  </tr>
  <tr>
    <td width="50%">
      <img src="Antigravity-Research/figures/fig22_frontier_chinchilla_5x_scale_and_w2048_hybrids.png" alt="W6B 5倍放大与 W2048 长上下文" />
      <p align="center"><sub><b>图 22</b>：<code>W6B</code> 5× 放大（<code>2.00e15 F</code>）：<code>52 GDN-MoE-Hybrid</code> 领跑非 LSTM 组（<code>med 1.7092 / large 1.8110</code>）；<code>48 GDN-SD (1.8130)</code> 反超 <code>46 Modern-MoE (1.9702)</code>！</sub></p>
    </td>
    <td width="50%">
      <img src="Antigravity-Research/figures/fig23_multi_epoch_repetition_tax_1x_2x_8x.png" alt="多 Epoch 数据重复税" />
      <p align="center"><sub><b>图 23</b>：<code>W6C</code> 多 Epoch 重复税（严格 <code>lr=1e-3</code> 与终点 FLOP 匹配）：<code>2× ≈ 0</code>，<code>8×</code> 暴露 <code>MoE +47–49%</code> 税及 <code>Mamba-2 (+0.0333) vs GDN-SD (+0.0162)</code>。</sub></p>
    </td>
  </tr>
</table>

<details>
<summary><b>展开查看更多图表：记忆门鞍点、谱收敛与硬化 Law v2（<code>fig24</code>、<code>fig25</code>）</b></summary>

<p align="center">
  <img src="Antigravity-Research/figures/fig24_asymmetric_memory_saddle_and_spectral_dynamics.png" width="96%" alt="记忆门鞍点与谱收敛" /><br/>
  <sub><b>图 24</b>：快衰减不可逆吸收鞍点（<code>0/48</code> 逃逸）、重尾谱指数收敛（<code>α → 2.0</code>）vs SSM 范数膨胀（<code>3.5–5.1×</code>）及实时探针符号翻转（<code>output_eff_rank</code>：<code>V ρ=+0.71*</code> vs <code>VP ρ=-0.49*</code>）。</sub>
</p>
<p align="center">
  <img src="Antigravity-Research/figures/fig25_zero_lookup_law_v2_hardened_and_codex_reconciliation.png" width="96%" alt="硬化零查表结构律 v2" /><br/>
  <sub><b>图 25</b>：硬化零查表 Law v2（86 拓扑、<code>rename_diff = 0.0</code>、<code>log(y)</code>、<code>clip_z = 3.0</code>）在细粒度/合并家族留出下的表现与 <code>C(2.20 bit)</code> <code>1.414×</code> 标签地板。</sub>
</p>

</details>

---

## 🧠 穿透表象的 5 条第一性原理（三方收敛）

1. **信息截面与合并时机律**：$L - H(Y\mid X,Q) = I(Y;X\mid Z,Q) + \mathbb{E}\,D_{\mathrm{KL}}(p\|q)$。问题到来前在截面 $Z$ 中丢失的区别，后面堆再多深度也救不回来。**记忆越具体，规律反而越通用。**
2. **双时间尺度解耦与在线优化本质**：慢知识交给低访问指数的稀疏记忆（MoE / Memory Layers / N-gram）；快状态等价于局部在线优化（$S_t = \alpha_t S_{t-1}(I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top$），**误差校正覆写胜过单纯加法衰减**（`GDN-SD` 键耦合度是 `Mamba-2-SD` 的 `1,499×`，`8×` 重复税减半）。
3. **选择性共享与梯度冲突律**：一阶跨样本迁移为 $\eta\,g_j^\top P g_i$。**负载均衡 ≠ 学习兼容**——应当尽量共享同向更新，只在**跨批次独立验证**出现持续冲突处分裂自由度（$S = w_1w_2(\hat g_1^U - \hat g_2^U)^\top P(\hat g_1^V - \hat g_2^V)$ / $W \pm D$）。
4. **梯度可达性与流形稳定律**：初始化与谱守恒是一等架构变量。快衰减初值锁死吸收鞍点（`0/48`），健康训练收敛至重尾最优谱指数 $\alpha \approx 2.0$，多流残差需双随机流形约束（`mHC`）防爆炸。
5. **双轴瓶颈与成本账单律**：
   $$\gamma = \frac{ab}{a+b}, \qquad \gamma_\infty = \frac{s-1}{s+p}, \qquad G = P \times Q, \qquad \kappa' = \kappa - \frac{\ln(h_1/h_0)}{\ln(C_1/C_0)}$$
   稀疏/索引只有在不引入过慢衰减的选择错误、且额外开销比 $h_1/h_0$ 不吃掉学习收益 $Q$ 时，才能真正抬高 Scaling 指数。

---

## 🏗️ 三条独立研究线交叉互审

| 研究线 | 独家数据与方法 | 彼此纠偏与公开撤回（科研公信力） |
|---|---|---|
| **Antigravity** (`Antigravity-Research/`) | `72,016` 条历史库、双 4090 `1,070+` GPU 轨迹（Waves 1–6）、`104` 项 CUDA 反事实、`86` 个零查表图拓扑、`A-FSLM` 蓝图 | 主动撤回 `W2B/W3A/W4A`（`0/248` 捷径）、修复 `eva/eval` 正则泄漏（`ρ: 0.709→0.118`）、撤回 `RoPE+SwiGLU` 超可加、根除负交叉熵外推 |
| **Codex** (`Neural-Efficiency/`、`Scaling-Mechanisms/`、`Unified-Study/`、`Design-Evidence/` 等) | `NAS-Bench-101`（`423,624` 架构 / `508` 万记录）、`26,802` 次控制训练、`E22/E27` 干预、`76` 组扩展对照、可解长尾定理 $\gamma_\infty=(s-1)/(s+p)$ | 抓出 Wave 1 WAL 漏档、`W3C tiny-16/29` `d_state=32` 漂移、`4.78%` 幸存者偏差、`1.414×` 检查点量化地板，并发现 Wave 6 视觉 MoE 终点反转 |
| **GPT** (`External-Reviews/GPT-Scaling-Review/`) | 独立复核 `435d1fe`（`276` 文件、`34` SQLite 分片），C4 起点反事实、等目标 $\kappa$、FineWeb 等损失能力指纹、`W ± D` 冲突分裂 | 证明 C4 窗口 `79.3%`（`63.9%`）指数差源于起点优势；发现 `Untied-Grow` 跨语料任务收益排序相关性 **`ρ = 0.960`**（`192/264`，标注同源限制） |

---

## 🧭 5 分钟分角色导读地图

| 你是谁 | 建议阅读顺序 |
|---|---|
| **导师 / 课题组长 / 组员** | 1. [报告 17：后 Transformer 第一性原理与 `A-FSLM` 蓝图](Antigravity-Research/reports/17-post-transformer-first-principles-and-nextgen-architecture-blueprint-zh.md) · 2. [`Scaling-Mechanisms`](Scaling-Mechanisms/README.md) · 3. [`GPT 复核报告`](External-Reviews/GPT-Scaling-Review/SYNTHESIS_REPORT_ZH.md) |
| **模型架构设计者** | 1. 用下方 **“训练前五问自检表”** 拷问灵感 · 2. [报告 16：Wave 6 收官总合成](Antigravity-Research/reports/16-cycle6-wave6-empirical-synthesis-and-codex-reconciliation-zh.md) · 3. [开放难题 P1–P5](CONTRIBUTING.md#c-tackle-one-of-our-open-high-leverage-research-problems-p1p5) |
| **Scaling Law / 实证研究者** | 1. [`Report14独立复核.md`](Neural-Efficiency/Report14独立复核.md) & [`跨来源标定.md`](Neural-Efficiency/跨来源标定.md) · 2. [`CROSS-VALIDATION.md`](Antigravity-Research/collaboration/CROSS-VALIDATION.md) · 3. [`DATA-CORRECTIONS.md`](Antigravity-Research/collaboration/DATA-CORRECTIONS.md) |
| **开源贡献者** | 1. [`CONTRIBUTING.md`](CONTRIBUTING.md) · 2. [`DATA_ATTRIBUTION.md`](DATA_ATTRIBUTION.md) · 3. 用 [反例证伪](.github/ISSUE_TEMPLATE/falsification-counterexample.md) 或 [新架构审计](.github/ISSUE_TEMPLATE/new-architecture-audit.md) 模板提 Issue |

### 训练前五问自检表（写代码前先排雷）
1. **合并时机**：在问题到来之前，有没有悄悄把未来需要区分的细节不可逆地混掉？
2. **读写解耦**：新增参数是在拉高活跃矩阵 FLOPs，还是增加低访问指数的慢记忆？快状态能否选择性擦除？
3. **梯度相干**：分开路由/分裂参数时，依据的是独立验证的梯度冲突，还是单纯表面负载均衡？
4. **梯度可达**：第 0 步初始化是否避开了快衰减吸收鞍点与谱范数爆炸？
5. **扩展账单**：收益随规模放大是增长还是萎缩？额外维护开销 $h_1/h_0$ 会不会吃干学习增益？

---

## 🚀 快速复现与运行

```bash
git clone https://github.com/BRSAMAyu/Architecture-Language.git
cd Architecture-Language
python3 -m pip install numpy scipy pandas pyarrow torch matplotlib scikit-learn

# 1. 运行 Antigravity 全量 40 项单元测试（含 Cycle 1/2 SHA-256 冻结与零查表图 v2）
cd Antigravity-Research && python3 -m unittest \
  calculator/test_calculator.py \
  calculator/test_calculator_v1.py \
  scripts/test_arch_features.py \
  scripts/test_cycle3_alignment.py \
  scripts/test_v02_database_and_graph.py \
  scripts/test_graph_primitives_v2.py \
  experiments/server_8h_v02/test_server_8h_v02.py

# 2. 运行 GPT 独立敏感性复算（无需 GPU）
cd ../External-Reviews/GPT-Scaling-Review && python3 check.py

# 3. 从 Shared-Data/normalized/ (~26 MB) 重建 Antigravity SQLite 并刷新校验清单
cd ../../Antigravity-Research && python3 scripts/sync_v02_sqlite.py && python3 scripts/rebuild_manifest.py
```

---

## ⚠️ 诚实边界声明（引用前必读）

1. **Goal E（`≤ 1%` 算力倍率预测）尚未实现。** 硬化零查表 Law v2（`86` 拓扑、`log(y)`、`clip_z = 3.0`）在 `C5+W6 W512 1.98e14 F (n=21/27)` 上细粒度/合并家族留出误差分别为 **`5.23%` / `8.28%`**，而线性达标算力 `C(2.20 bit)` 仍达 **`34.26%–36.34%`**（`≤1%` 覆盖率 `0.0%`，`1.414×` 检查点间距地板）。
2. **尺度边界**：双 4090 实验为百万～千万参数 byte-level 机理实验，价值在于可靠揭示**鞍点、合并时机、方向反转与重复税规律**，不可直接外推为百亿/千亿级绝对分数。
3. **数据分层**：原始权重、逐样本大输出与第三方版权论文 PDF（约 `33.4 GiB`）已通过 `.gitignore` 排除，详见 [`DATA_ATTRIBUTION.md`](DATA_ATTRIBUTION.md)。

---

## 🤝 参与协作与引用

非常欢迎提交反例证伪、新架构审计、跨语种文档改进或针对 **P1–P5** 的最小原型实验！请先阅读 [`CONTRIBUTING.md`](CONTRIBUTING.md)。

本项目代码采用 **MIT** 许可，原创报告/图表/元语规范与整理数据采用 **CC-BY-4.0** 许可。引用请点击 GitHub 右侧 **“Cite this repository”** 或参阅 [`CITATION.cff`](CITATION.cff)。
