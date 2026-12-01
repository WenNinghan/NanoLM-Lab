# NanoLM-Lab: 9 天从零语言模型、推理系统剖析与训练动力学实验路线图

> **定位声明**：这是一份从零实现小型 Decoder-only 语言模型、手写反向传播与推理性能剖析、并在严格受控条件（同词表、同初始化、严格相同 token 多重集）下探究“多阶段数据顺序 × WSD 学习率退火”训练动力学的个人学习与实验记录。所有结论均限定在本实验的参数规模与 token 预算下，不作无边界外推。

---

## 1. 工作约定（最大化个人能力提升）

1. **核心代码先手写，AI 只做 Review 与基建**：`nanolm/model.py`、`nanolm/manual_backward.py`、`nanolm/train.py`、KV Cache 与核心实验探针全部由你本人先写；数据下载、绘图、批跑调度与自动化测试由 AI 协助完成。
2. **手写一次完整 Backward**：不使用 `autograd`，在 `float64` 下手写 `CrossEntropy`、`RMSNorm`、`Linear` 与单头 `CausalAttention` 的前向与反向传播，并用数值/autograd 梯度检验打通（误差 `< 1e-6`）。
3. **先算后测（Predict-Then-Measure）**：参数量、每 token FLOPs、激活显存、第 0 步初始 loss、decode 延迟全部先手算写进日志，再跑脚本对照并定位偏差原因。
4. **真实 Debug 与故障注入严格分离**：真实踩坑按统一格式记入 `docs/debug_forensics.md`；主动练习用的故障注入（如拿掉 `1/sqrt(d_h)`、拿掉因果 mask、破坏 `transpose`）单独记入 `docs/fault_drills.md`，绝不混为一谈。
5. **先写数值预测，再跑实验**：每次实验前必须在 `LAB_LOG.md` 填好“预期与判断依据”，跑完如实填写结果与误差分析；负面结果和错误假设原样保留。
6. **每日 15 分钟闭卷问答**：每天结束前脱离 AI 口头复盘当天核心机制与代码契约，暴露出的薄弱点次日优先补课。
7. **GitHub 打磨限时**：仅在 Day 9 最后半天整理仓库与 README；核心权重永远是 **理解深度 > 实验严谨性 > 仓库包装**。

---

## 2. 参考模型规格与硬件基线

### 2.1 参考模型：`NanoLM-17M`
- **词表**：`vocab_size (V) = 8192`（Byte-level BPE，在 50% FineWeb-Edu + 50% TinyStories 上训练；保留特殊 token `<|bos|>=0`, `<|eos|>=1`, `<|pad|>=2`）
- **结构超参**：`d_model (D) = 384`，`n_layer (L) = 8`，`n_head (H) = 6`，`head_dim (d_h) = 64`，`d_ff (M) = 1024`，`max_seq_len (T) = 256`
- **模块细节**：
  - Pre-`RMSNorm`（`eps=1e-6`）
  - `RoPE`（`theta=10000.0`）
  - 无 bias 的 `Q / K / V / O` Causal Self-Attention
  - 无 bias 的 `SwiGLU`（`W_gate, W_up, W_down`）
  - 末层 `RMSNorm` + 词嵌入权重绑定（`tok_emb.weight == lm_head.weight`）
  - 残差投影矩阵（`W_o`, `W_down`）初始化按 `1 / sqrt(2 * L)` 缩放
- **精度方案**：RTX 4050 Ada `bf16` 自动混合精度前向/反向 + `fp32` 主权重与 AdamW 状态。

### 2.2 本机硬件实测基线（参见 `docs/hardware_baseline.json`）
- **GPU**：NVIDIA GeForce RTX 4050 Laptop GPU (`SM=20`, Compute Capability `8.9`, `5.997 GB` VRAM, **`24.0 MB` L2 Cache**)
- **实测持续 `bf16` 算力（4096×4096 GEMM）**：`21.48 TFLOPS`
- **实测显存带宽（128 MB `bf16` copy）**：`127.66 GB/s`
- **实测 Roofline 拐点（Ridge Point）**：`168.26 FLOPs/byte`

---

## 3. 九天日程总览

| 天数 | 核心目标 | 关键交付与过关标准 |
|---|---|---|
| **Day 1** | 架构推导、手写模型与手写反向传播 | 完成 `docs/day1_worksheet.md`；独立写出 `nanolm/model.py` 与 `nanolm/manual_backward.py`；通过 `pytest tests/test_day1.py` 全套检验（Step-0 loss `≈ ln(8192)`、无未来泄漏、RoPE 相对位置不变性、`float64` 手写梯度误差 `< 1e-6`）；15 分钟闭卷问答。 |
| **Day 2** | 训练循环、四级验证、实测 MFU 与真实排障 | 跑通 `--mode full` 双分布数据准备；手写 `nanolm/train.py`（AdamW 2D/1D 分组、warmup+cosine/WSD、梯度累积与裁剪）；完成四级验证（Step-0、单 Batch 过拟合 `< 0.01`、故障注入演练、全量基线训练 + MFU 与显存对账）；记录真实 Bug 至 `docs/debug_forensics.md`。 |
| **Day 3** | 任务 A 系统实验：KV Cache 与 Overhead→Bandwidth 拐点剖析 | 在 Attention 中手写 `KVCache`（含 `start_pos` RoPE 偏移），与全量重算贪心输出逐 token 一致；先预登记延迟公式，再扫描 `17M / 60M / 150M / 300M` 随机权重模型在 `batch=1` vs `batch=16`、Eager vs `torch.cuda.CUDAGraph` 下的 decode 延迟，定位 L2/启动开销受限到 DRAM 带宽受限的真实拐点（选做：20 行未融合 PyTorch INT8 实测反向验证反量化开销）。 |
| **Day 4** | 任务 B 立项：零先验预测 → 文献校准 → 3 种子噪声基准 | 确定核心问题：*在严格相同 token 多重集（80% FineWeb-Edu 通用域 + 20% TinyStories 目标域）下，目标域出现位置（`Uniform` / `Target-Last` / `Target-First`）与末期退火（`WSD` vs `Constant LR`）如何交互影响 `Val_Target` 与 `Val_General`？* 先在 `LAB_LOG.md` 写下预测，再调研 2 小时文献，最后用 3 个种子（`42, 137, 2026`）测出 `Uniform + WSD` 基线在 `>= 2M` 验证 token 上的随机波动标准差 `σ_seed`。 |
| **Day 5–6** | 任务 B 主实验矩阵与内部探针 | 在完全相同 token 多重集上运行 5 组对照：`{Uniform, Target-Last} × {WSD, Constant LR}` + `{Target-First + WSD}`，核心对比组跑多种子；同步记录 `Val_Target`、`Val_General`、`||W||_F`、`||ΔW|| / ||W||`、分层梯度范数、分布切换点 `t_switch` 前后 AdamW `v_t` 滞后及 Attention 熵。 |
| **Day 7–8** | 反常结果追查（测量 → 混杂变量 → 假设修正） | 按三层漏斗排查预期冲突（例如 `<|eos|>` 文档拼接跨篇串扰、Constant LR 下的 EMA 权重平均对照、分布切换瞬间的 AdamW `beta2` 二阶矩失配、以及可选的第二模型尺度 ~8M / ~35M 验证）。 |
| **Day 9** | 技术报告、脱离 AI 模拟答辩与仓库收尾 | 完成 `docs/technical_report.md`（明确写清负结果、方法局限与仍未知的边界问题）；完成脱离 AI 模拟技术评审与现场改代码演练；按开源合规清单整理 README。 |

---

## 4. 开源合规与诚信清单

- [x] **零外部题目/机密泄露**：仓库仅包含自主设计实现、公开语料处理脚本与受控实验分析。
- [x] **坦诚标注 AI 协作**：在 README 明确说明学习与工程辅助边界（开发、排障与制图中使用了 AI 辅助，全部核心模块与实验指标均经实测验证）。
- [x] **不提交原始数据集**：只提交下载与处理脚本；在 README 中注明 `roneneldan/TinyStories` 与 `karpathy/fineweb-edu-100b-shuffle` 的来源与原许可证。
- [x] **边界化表述结论**：所有结论严格限定在当前参数规模（`17.3M`）与 token 预算下，不夸大成通用大模型规律。
- [x] **保留真实错误与负结果**：保留预测偏差记录、失败实验与排查过程，拒绝事后美化的“完美叙事”。
