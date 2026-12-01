# NanoLM-Lab

从零使用纯 PyTorch 实现并验证一个 **17.3M** 现代 Decoder-only 语言模型（Pre-RMSNorm + RoPE + Causal Self-Attention + SwiGLU + Weight Tying），配套无 `autograd` 手写反向传播校验、KV Cache / CUDA Graphs 推理屋顶线（Roofline）剖析，以及在**严格相同训练 Token 多重集**下探究“**数据分布顺序 × WSD 学习率退火**”交互机制的 11 组受控动力学实验。

> **定位与边界说明**：本仓库是一份系统性的工程实现记录与小规模受控动力学实验报告。全部实验基于单张 **RTX 4050 Laptop (6 GB VRAM)**、模型规模 **`17.3M`**（及推理对比扫描至 `328.0M`）、训练预算 **`16.38M–19.66M` tokens**，结论严格限定在本实验尺度与设置下，不作无边界大模型外推。代码实现、测试编排与论文级绘图过程使用了 AI 辅助，全部数据、日志与反常排查均来自本机实测。

---

## 1. 模型底座、手写反向传播与 TinyStories 基线

- **参考架构 (`NanoLM-17M`)**：`vocab_size = 8192`（50% FineWeb-Edu + 50% TinyStories 混合语料自训 ByteLevel BPE）、`d_model = 384`、`n_layer = 8`、`n_head = 6`（`d_h = 64`）、`d_ff = 1024`、`max_seq_len = 256`；残差投影 `w_o` / `w_down` 按 $0.02 / \sqrt{2L}$ 缩放初始化，嵌入层与输出头权重绑定。精确去重参数量 **`17,308,032`**（非嵌入参数 **`14,162,304`**）。
- **无 `autograd` 梯度验证**：[`nanolm/manual_backward.py`](nanolm/manual_backward.py) 纯张量手写 `CrossEntropy`、`RMSNorm`（含分母坐标耦合项）、`Linear` 与单头因果注意力前向/反向，在 `float64` 下与 PyTorch `autograd` 对齐至 `< 1e-6`（[`tests/test_day1.py`](tests/test_day1.py) 6/6 全过）。
- **本机硬件实测上限**（[`docs/hardware_baseline.json`](docs/hardware_baseline.json)）：NVIDIA GeForce RTX 4050 Laptop GPU（20 SMs，6.0 GB VRAM，**`24.0 MB` L2 Cache**），实测持续 `bf16` 算力 **`21.48 TFLOPS`**、显存拷贝带宽 **`127.66 GB/s`**、Roofline 拐点 `168.26 FLOPs/byte`。
- **TinyStories 基准训练**（1,200 步 / `19.66M` tokens，[`docs/task_a_train_results.json`](docs/task_a_train_results.json)）：
  - Step-0 验证集 Loss = `9.07295`（vs 理论值 $\ln(8192) = 9.01091$）；`B=32, T=256, bf16` 单步峰值显存 `2,235.89 MB`。
  - 实测吞吐 **`47,668 tok/s`**（总耗时 `412.5 s`），持续算力利用率 **MFU = `24.08%`**；全量 `target_val`（`1,499,904` tokens）最终 **`loss = 2.08545`**（**`0.75033 BPB`**、**`PPL = 8.05`**）。

![Task A pretraining and single-batch overfit](assets/task_a_pretraining_and_sanity.png)

---

## 2. 推理系统剖析：Eager 调度墙、KV Cache 与 Roofline 拐点

在自回归生成中，实测揭示了一个常见直觉误区——**在小模型单并发下，Eager PyTorch 开启 KV Cache 几乎没有加速**：

| 批大小 `B` | 上下文总长 `T=128` | `T=256` | `T=512` | `T=1024` | 瓶颈归因 |
| --- | ---: | ---: | ---: | ---: | --- |
| `B = 1` (Eager `bf16`) | `0.99×` (`8.095 ms`) | `0.85×` (`8.992 ms`) | `1.11×` (`8.115 ms`) | `0.78×` (`9.206 ms`) | ~91% 耗时为 ~160 个小 kernel 的 CPU/WDDM 发射墙 |
| `B = 16` (Eager `bf16`) | `0.98×` (`9.428 ms`) | **`2.06×`** (`7.690 ms`) | **`5.15×`** (`7.895 ms`) | **`22.55×`** (`9.190 ms`) | GPU 计算突破 `~7.5 ms` 发射墙，全量重算退化为 `207.2 ms` |

跨模型尺度（`17.3M` → `328.0M`）扫描验证了从**调度开销受限 → L2/小矩阵受限 → DRAM 带宽受限**的真实跃迁（[`systems/results_inference.json`](systems/results_inference.json)）：

| 模型规模 (`bf16` 体积) | Prefill (`B=16, T=256`) | `B=1` Eager `bf16` | `B=1` CUDA Graph `bf16` | CUDA Graph 表观带宽 | `B=1` 未融合 INT8 Eager |
| --- | ---: | ---: | ---: | ---: | ---: |
| `17.3M` (`33.0 MB`) | `9.40 TFLOPS` (43.8%) | `7.905 ms` | `0.716 ms` (**`11.04×`**) | `50.6 GB/s` | `9.924 ms` (`0.80×`) |
| `66.2M` (`126.3 MB`) | `10.73 TFLOPS` (49.9%) | `12.474 ms` | `1.861 ms` (**`6.70×`**) | `73.3 GB/s` | `13.847 ms` (`0.90×`) |
| `163.3M` (`311.6 MB`) | `10.92 TFLOPS` (50.8%) | `15.312 ms` | `3.653 ms` (**`4.19×`**) | `91.5 GB/s` | `17.328 ms` (`0.88×`) |
| `328.0M` (`625.6 MB`) | `11.40 TFLOPS` (53.1%) | `18.402 ms` | `6.621 ms` (**`2.78×`**) | **`100.9 GB/s`** | `22.894 ms` (`0.80×`) |

![KV cache scaling and decode crossover](assets/inference_kv_cache_and_roofline.png)

---

## 3. 受控预训练动力学：严格多重集下的数据顺序 × WSD 退火

所有 11 组实验共享**完全一致的训练 Token 多重集**（`51,200` 个 FineWeb-Edu 通用块 + `12,800` 个 TinyStories 目标块 = `16,384,000` tokens，块多重集 `SHA-256 = 34585faa1fe9a88b...`），在每域 `1,474,560` tokens 上评估。3 种子基线（`Uniform + WSD`, seeds `42/137/2026`）给出随机噪声尺度 `σ_gen = 0.00573`、`σ_tgt = 0.00965 nats`。

| 实验设定（严格同多重集） | RAW `Val_General` | RAW `Val_Target` (`BPB`) | `EMA[800..1000]` `Val_Target` | `Late EMA[950..1000]` `Val_Target` |
| --- | ---: | ---: | ---: | ---: |
| `Uniform + WSD(800)` (3 seeds) | `4.37524 ± 0.00573` | `2.63193 ± 0.00965` (`0.947`) | `2.64567` | — |
| `Uniform + Const` (s42) | `4.46010` | `2.71438` (`0.977`) | **`2.64177`** | — |
| `Target-First + WSD(800)` (s42) | **`4.33063`** | `4.32734` (`1.557`) | `4.30679` | — |
| `Target-Last + WSD(800)` (2 seeds) | `5.35459 ± 0.01418` | `2.58727 ± 0.01101` (`0.931`) | `2.74747` (`+0.160`) | — |
| `Target-Last + Const` (2 seeds) | `5.83432 ± 0.02336` | **`2.50797 ± 0.00155`** (`0.902`) | `2.64381` (s137) | **`2.45732`** (`0.884`, s137) |
| `Target-Last + DelayedWSD(920)` (s42) | `5.60772` | **`2.48849`** (`0.895`) | `2.66680` | `2.49620` |
| **`Target-Blend (12.5%→50%) + WSD`** (s42) | **`4.41297`** (`+0.038`) | **`2.59641`** (`0.934`, `-3.7σ`) | `2.65358` | `2.60063` |

### 核心发现（完整排查见 [`docs/technical_report.md`](docs/technical_report.md)）
1. **平稳 vs 非平稳机制分岔**：在平稳 `Uniform` 下，`Constant LR + EMA[800..1000]` 几乎完整追平 `WSD`；但在分布切换的 `Target-Last` 下，**不退火的 `Constant LR` 反超 `WSD(800)` 达 `8.2σ`**，因为第 800 步立即退火将新分布上的有效学习率积分 $\int \eta\,dt$ 砍半、提前冻结了跨盆地迁移。
2. **三层诊断验证**：
   - **测量窗口污染**：`EMA[800..1000, 0.99]` 混入 $0.99^{200}=13.4\%$ 的旧盆地及迁移瞬态；仅平均迁移结束后最后 50 步的 **`Late EMA[950..1000, 0.95]` 取得全场最低 `2.45732 nats`**。
   - **延迟退火设计**：保留 `[800..920)` 全额学习率再退火的 `DelayedWSD(920)` 取得 RAW `2.48849 nats`，优于 `WSD(800)`（`-11σ`）和 RAW `Const`。
   - **混合 Pareto 最优**：保持相同总 token 多重集，阶段 2 上采样至 `50% Target + 50% General` 的 `Target-Blend + WSD`，在获得同等目标域收益（`2.596`）的同时**消除了 `96.1%` 的通用域遗忘**（`+0.979 → +0.038 nats`）。
3. **跨分布优化器状态冲击**：第 800 步切入目标域后 5–15 步内，梯度范数跳升 `2.15×`、注意力熵出现尖峰、AdamW 二阶矩 $v_{\mathrm{rms}}$ 翻倍（`4.65e-8 → 1.03e-7`）。

![Dual-domain validation loss trajectories](assets/task_b_loss_trajectories.png)
![Pareto trade-off and iterate averaging audit](assets/task_b_pareto_and_ema_audit.png)
![Mechanistic probes across step-800 shift](assets/task_b_transition_probes.png)

---

## 仓库结构

```text
NanoLM-Lab/
├── nanolm/
│   ├── config.py             # NanoLM-17M 与多尺度缩放配置
│   ├── model.py              # RMSNorm, RoPE, KVCache (Eager + CUDA Graph), Attention, SwiGLU
│   ├── manual_backward.py    # 无 autograd 手写前向/反向传播 (float64 校验 < 1e-6)
│   ├── train.py              # AdamW 参数分组去重、Cosine/WSD/Const 调度、EMA 与动力学探针
│   └── editorial_style.py    # 600-DPI 刊物级排版与像素级非重叠 QA Gate
├── data/
│   ├── prepare_data.py       # FineWeb-Edu + TinyStories 流式下载、自训 8192 BPE 与 uint16 编码
│   └── dataset.py            # MemmapShardDataset 与 ExactMultisetSchedule
├── systems/
│   ├── benchmark_inference.py # KV Cache 缩放、17.3M..328.0M CUDA Graph 与未融合 INT8 剖析
│   └── followup_kv_b16.py    # B=16 突破调度墙后的 KV Cache 补测
├── dynamics/
│   ├── run_matrix.py         # Phase B1：8 组严格多重集主对照矩阵
│   ├── run_phase_b2.py       # Phase B2：3 组三层诊断验证实验
│   └── summarize_matrix.py   # 统计表与切换点探针汇总
├── tests/
│   ├── test_day1.py          # 6 项核心模块、多重集不变性与手写梯度单元测试
│   └── test_kv_cache.py      # 2 项 Eager KVCache 与静态 CUDA Graph 解码对齐测试
├── scripts/
│   ├── hw_check.py           # RTX 4050 bf16 GEMM / DRAM 带宽 / L2 Cache 实测
│   ├── run_task_a.py         # 四级训练验证与 TinyStories 1,200 步基线训练
│   └── generate_figures.py   # 生成全部 5 张 600-DPI PNG 并运行 QA 校验
├── assets/                   # 5 张 600-DPI 成果图
└── docs/
    ├── day1_worksheet.md     # 张量契约、参数/FLOPs/显存手算账单与数学推导
    ├── walkthrough.md        # 端到端架构与系统原理精讲
    ├── debug_forensics.md    # 4 次真实排障与反常分析档案
    ├── fault_drills.md       # 主动故障注入对照演练（与真实 Bug 严格隔离）
    ├── technical_report.md   # 任务 B 完整技术报告（含假设、反转、排查与仍未知问题）
    └── review_prep.md        # 15 道技术深挖问答 + 5 道现场代码改造速查
```

---

## 快速复现

```powershell
# 1. 运行全部单元测试 (8 passed)
.\scripts\run_py.ps1 -m pytest

# 2. 冒烟数据准备（无需联网下载）
.\scripts\run_py.ps1 data\prepare_data.py --mode smoke

# 3. 下载完整双分布语料并自训 ByteLevel BPE (V=8192)
.\scripts\run_py.ps1 data\prepare_data.py --mode full --vocab-size 8192 --general-tokens 20000000 --target-tokens 20000000 --val-tokens 1500000

# 4. 复现硬件基线、Task A、推理系统剖析、Task B 矩阵与 600-DPI 图表
.\scripts\run_py.ps1 scripts\hw_check.py
.\scripts\run_py.ps1 scripts\run_task_a.py
.\scripts\run_py.ps1 systems\benchmark_inference.py
.\scripts\run_py.ps1 systems\followup_kv_b16.py
.\scripts\run_py.ps1 dynamics\run_matrix.py
.\scripts\run_py.ps1 dynamics\run_phase_b2.py
.\scripts\run_py.ps1 scripts\generate_figures.py
```

## 数据来源与许可证

- 目标域语料：[`roneneldan/TinyStories`](https://huggingface.co/datasets/roneneldan/TinyStories)（CDLA-Sharing-1.0）。
- 通用域语料：[`karpathy/fineweb-edu-100b-shuffle`](https://huggingface.co/datasets/karpathy/fineweb-edu-100b-shuffle)（ODC-By-1.0）。
- 本仓库代码遵循 [MIT License](LICENSE) 开源，不随仓提交任何数据集分片或模型权重。
