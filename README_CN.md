# NanoLM-Lab

<p align="center">
  <a href="https://github.com/WenNinghan/NanoLM-Lab/actions/workflows/ci.yml"><img src="https://github.com/WenNinghan/NanoLM-Lab/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch 2.4+">
  <img src="https://img.shields.io/badge/License-MIT-green" alt="MIT License">
</p>

<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong>
</p>

从零使用纯 PyTorch 实现并验证一个 **17.3M** 现代 Decoder-only 语言模型（Pre-RMSNorm + RoPE + Causal Self-Attention + SwiGLU + Weight Tying），配套无 `autograd` 手写反向传播校验、**只读 vs 拷贝显存 Roofline 剖析**、**融合 QKV/SwiGLU + 静态掩码 SDPA CUDA Graph 推理加速**，以及在**严格相同训练 Token 多重集**下探究“**数据分布顺序 × WSD 学习率退火**”交互机制的 11 组受控动力学实验。

> **定位与边界说明**：本仓库是一份系统性的工程实现记录与小规模受控动力学实验报告。全部实验基于单张 **RTX 4050 Laptop (6 GB VRAM)**、模型规模 **`17.3M`**（及推理对比扫描至 `328.0M`）、训练预算 **`16.38M–19.66M` tokens**，结论严格限定在本实验尺度与设置下，不作无边界大模型外推。代码实现、测试编排与论文级绘图过程使用了 AI 辅助，全部数据、日志与反常排查均来自本机实测。

---

## 1. 模型底座、手写反向传播与 TinyStories 基线

- **参考架构 (`NanoLM-17M`)**：`vocab_size = 8192`（50% FineWeb-Edu + 50% TinyStories 混合语料自训 ByteLevel BPE）、`d_model = 384`、`n_layer = 8`、`n_head = 6`（`d_h = 64`）、`d_ff = 1024`、`max_seq_len = 256`；残差投影 `w_o` / `w_down` 按 $0.02 / \sqrt{2L}$ 缩放初始化，嵌入层与输出头权重绑定，RoPE `cos`/`sin` 查表缓冲在 `.to(bf16)` 下强制保持精确 `fp32`。支持可选融合投影（`use_fused_projections=True` 与 `model.to_fused_copy()` 权重无损转换）。精确去重参数量 **`17,308,032`**（非嵌入参数 **`14,162,304`**）。
- **无 `autograd` 梯度验证**：[`nanolm/manual_backward.py`](nanolm/manual_backward.py) 纯张量手写 `CrossEntropy`、`RMSNorm`（含分母坐标耦合项与 1D 兼容）、`Linear` 与单头因果注意力前向/反向，在 `float64` 下与 PyTorch `autograd` 对齐至 `< 1e-6`（[`tests/test_day1.py`](tests/test_day1.py) 与 [`tests/test_train.py`](tests/test_train.py) 自包含全通过）。
- **本机硬件实测上限与双口径 Roofline**（[`docs/hardware_baseline.json`](docs/hardware_baseline.json)，256 MiB 缓冲 + `nvidia-smi` 实时遥测）：
  - NVIDIA GeForce RTX 4050 Laptop GPU（20 SMs，6.0 GB VRAM，**`24.0 MiB` L2 Cache**，`torch 2.7.1+cu126`），核心频率 `2790–2805 MHz`、显存频率 `8201 MHz`、功耗 `50.8–65.0 W`、温度 `55–65 °C`。
  - 持续 `bf16` 算力 **`21.011 TFLOPS`**；显存拷贝带宽（`256 MiB` `dst.copy_(src)`，读写各半）**`122.37 GB/s`**（拐点 `171.71 FLOPs/byte`）；**只读流式带宽**（`256 MiB` `torch.sum(src)`）**`140.22 GB/s`**（比拷贝带宽高 **`+14.6%`**，只读 Roofline 拐点 **`149.84 FLOPs/byte`**）。
- **TinyStories 基准训练**（1,200 步 / `19.66M` tokens，[`docs/task_a_train_results.json`](docs/task_a_train_results.json)）：
  - Step-0 验证集 Loss = `9.07295`（vs 理论值 $\ln(8192) = 9.01091$）；`B=32, T=256, bf16` 单步峰值显存 `2,235.89 MiB`。
  - 含中途评测与生成在内的端到端总耗时 `412.5 s`（端到端吞吐 **`47,668 tok/s`**，表观 **MFU = `24.08%`**；注：该归档运行计时包含约 `~53.7 s` 中途验证与采样开销，扣除后纯训练步吞吐约 `~54.8k tok/s` / 纯训练 **MFU ≈ `27.7%`**；现版 `scripts/run_task_a.py` 与 `dynamics/run_*.py` 已将纯训练耗时与验证/生成/探针耗时解耦记录）。
  - 全量 `target_val`（`1,499,904` tokens）最终 **`loss = 2.08545`**（**`0.75033 BPB`**、**`PPL = 8.05`**）。

![Task A pretraining and single-batch overfit](assets/task_a_pretraining_and_sanity.png)

---

## 2. 推理系统剖析：Eager 调度墙、KV Cache 与只读 Roofline

### 2.1 Eager 调度墙、KV Cache 拐点与未融合 INT8

在自回归生成中，双向预热 + 5 轮中位数实测（[`systems/results_inference.json`](systems/results_inference.json) 与 [`systems/results_kv_b16.json`](systems/results_kv_b16.json)）揭示了一个常见直觉误区——**在小模型单并发下，Eager PyTorch 开启 KV Cache 几乎没有加速**：

| 批大小 `B`（5 轮中位数） | 上下文总长 `T=128` | `T=256` | `T=512` | `T=1024` | 瓶颈归因 |
| --- | ---: | ---: | ---: | ---: | --- |
| `B = 1` (Eager `bf16`) | `0.87×` (`10.335 ms`) | `1.00×` (`8.234 ms`) | `0.90×` (`9.808 ms`) | `0.86×` (`9.810 ms`) | 约 `8–10 ms` 的 Python/WDDM 小 kernel CPU 发射墙完全掩盖 GPU 算力节省 |
| `B = 16` (Eager `bf16`) | `0.90×` (`16.135 ms`) | `1.00×` (`15.685 ms`) | **`2.08×`** (`17.992 ms`) | **`18.43×`** (`19.297 ms`) | 增大批大小后全量重算退化至 `355.6 ms/step`，KV Cache 暴露 $O(T^2) \to O(T)$ 收益 |

跨模型尺度基准扫描（[`systems/results_inference.json`](systems/results_inference.json)，`17.3M → 328.0M`，按十进制 MB 计权重体积以与 GB/s 口径统一；静态 CUDA Graph 带宽按实际读取的 `max_seq_len = 256` 全长 KV 槽位核算硬件访存带宽，并与有效算法带宽区分）：

| 模型规模 (`bf16` 体积) | Prefill (`B=16, T=256`) | `B=1` Eager `bf16` | `B=1` CUDA Graph `bf16` | `B=1` Graph 硬件带宽 (L2 冲刷) | `B=16` Graph 硬件/算法带宽 | `B=1` 未融合 INT8 Eager |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `17.3M` (`34.6 MB` / `33.0 MiB`) | `12.29 TFLOPS` (57.2%) | `9.270 ms` | `0.895 ms` (**`10.35×`**) | `42.2 GB/s` (`45.5`) | `77.2` / `54.5 GB/s` | `11.180 ms` (`0.83×`) |
| `66.2M` (`132.4 MB` / `126.3 MiB`) | `12.98 TFLOPS` (60.4%) | `14.075 ms` | `1.975 ms` (**`7.13×`**) | `71.0 GB/s` (`87.6`) | `109.4` / `83.0 GB/s` | `17.096 ms` (`0.82×`) |
| `163.3M` (`326.7 MB` / `311.6 MiB`) | `13.09 TFLOPS` (60.9%) | `16.714 ms` | `3.067 ms` (**`5.45×`**) | `111.3 GB/s` (`102.3`) | `131.7` / `104.3 GB/s` | `22.738 ms` (`0.74×`) |
| `328.0M` (`656.0 MB` / `625.6 MiB`) | `13.57 TFLOPS` (63.2%) | `22.464 ms` | `5.204 ms` (**`4.32×`**) | **`130.6 GB/s`** (`129.8`) | **`142.9`** / `117.0 GB/s` | `29.031 ms` (`0.77×`) |

> **体系结构洞察**：① 早期用拷贝带宽（`127.66 GB/s`）作 Roofline 时，`328.0M B=16` 的 `142.9 GB/s` 看似“超过显存上限”。v2.0 增补的只读流式基准（**`140.22 GB/s`** vs 拷贝 **`122.37 GB/s`**，`+14.6%`）直接解开了这一表观悖论——自回归解码以只读权重/KV 为主，不受 GDDR6 读写切换开销拖累；② `142.9` vs `117.0 GB/s` 量化了静态图满长填充在 `ctx=128/256` 下产生的 `22.1%` 冗余 KV 访存代价；③ 未融合 PyTorch INT8 在四个尺度上全部慢于 Eager `bf16`（`0.74×–0.83×`），证实缺少融合反量化算子时 INT8 无法突破带宽墙。

### 2.2 v2.0 融合 QKV/SwiGLU 投影 + 静态掩码 SDPA CUDA Graph 剖析

v2.0 在 [`nanolm/model.py`](nanolm/model.py) 中实现了无损权重融合（`w_qkv` 合并 `W_q/W_k/W_v`、`w_gate_up` 合并 SwiGLU 门控/上投影，`to_fused_copy()` 在 `float32` 下严格对齐至 `1e-5`），并将静态 CUDA Graph 解码注意力升级为**静态布尔掩码 `F.scaled_dot_product_attention`**。以下为 [`systems/benchmark_fusion.py`](systems/benchmark_fusion.py) 在 RTX 4050 Laptop 上的同机实测（[`systems/results_fusion.json`](systems/results_fusion.json)，对照只读上限 **`140.22 GB/s`**）：

| 模型规模 (`d_model / L / d_ff`) | `B=1` Eager (未融合 → 融合) | `B=1` Graph (未融合 → 融合) | `B=1` 融合吞吐 / 只读 Roofline | `B=16` Graph 融合延迟 & 吞吐 | `B=16` 融合硬件带宽 (只读 Roofline) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `17.3M` (`384 / 8 / 1024`) | `8.453 → 7.536 ms` (**`1.12×`**) | `0.778 → 0.660 ms` (**`1.18×`**) | **`1,515.2 tok/s`** (`57.22 GB/s`, `40.8%`) | `1.066 ms` (**`15,016.8 tok/s`**) | `79.73 GB/s` (`56.9%`) |
| `66.2M` (`640 / 12 / 1792`) | `12.505 → 14.552 ms` (`0.86×`*) | `1.938 → 2.816 ms` (`0.69×`*) | `355.2 tok/s` (`49.82 GB/s`, `35.5%`) | `2.905 ms` (`5,507.6 tok/s`) | `88.89 GB/s` (`63.4%`) |
| `163.3M` (`896 / 16 / 2432`) | `16.365 → 14.887 ms` (**`1.10×`**) | `3.973 → 3.806 ms` (**`1.04×`**) | `262.7 tok/s` (`89.69 GB/s`, `64.0%`) | `5.505 ms` (`2,906.7 tok/s`) | `102.02 GB/s` (`72.8%`) |
| `328.0M` (`1152 / 20 / 3072`) | `31.854 → 21.986 ms` (**`1.45×`**) | `6.912 → 6.525 ms` (**`1.06×`**) | `153.2 tok/s` (`104.14 GB/s`, `74.3%`) | `9.564 ms` (`1,673.0 tok/s`) | **`108.06 GB/s`** (**`77.1%`**) |

> **诚实反常记录（`*` `66.2M` 的 `M=1` 融合回退）**：在 `17.3M`、`163.3M`、`328.0M` 三个尺度上，融合 QKV + SwiGLU 稳定带来 `1.10×–1.45×` Eager 加速与 `1.04×–1.18×` CUDA Graph 加速（`17.3M` 单路解码突破 `1,515 tok/s`）；唯独 `66.2M`（`d=640, 2·d_ff=3584`）在 `B=1`（`M=1` GEMV）下出现 `0.69×` 回退——这是 20-SM Ada 架构上 cuBLASLt 针对 `(N=3584, K=640)` 形状触发次优 wave-quantization 分块启发式的真实硬件效应。当批大小增至 `B=16` 时该回退完全消失（`2.905` vs `2.899 ms`，且 L2 冲刷下融合版反超：`86.47` vs `80.34 GB/s`）。

![KV cache scaling and decode crossover](assets/inference_kv_cache_and_roofline.png)

---

## 3. 受控预训练动力学：严格多重集下的数据顺序 × WSD 退火

所有 11 组实验共享**完全一致的训练 Token 多重集**（`51,200` 个 FineWeb-Edu 通用块 + `12,800` 个 TinyStories 目标块 = `16,384,000` tokens，块多重集 `SHA-256 = 34585faa1fe9a88b...`），在每域 `1,474,560` tokens 上评估。3 种子基线（`Uniform + WSD`, seeds `42/137/2026`）给出随机噪声尺度 `σ_gen = 0.00573`、`σ_tgt = 0.00965 nats`。

> **数据防泄漏与计时口径注记**：① 现版 [`data/prepare_data.py`](data/prepare_data.py) 已修复早期 BPE 训练抽样源（现严格仅从训练分片 `fw_shard1_pq` + `ts_train_pq` 训练词表，确保 `general_val` 与 `target_val` 均零分词器泄漏，且默认 CLI 参数对齐 `20M / 20M / 1.5M`）；下表 11 组归档实验共享同一词表与验证集，相对排序不受影响，但 `Val_General` 绝对值受早期词表压缩率轻微偏置（约 `+1.57%` bytes/tok）；② 归档 Phase B1/B2 耗时包含中途验证与探针，现版脚本已解耦记录纯训练步时间。

| 实验设定（严格同多重集） | RAW `Val_General` | RAW `Val_Target` (`BPB`) | `EMA[800..1000]` `Val_Target` | `Late EMA[950..1000]` `Val_Target` |
| --- | ---: | ---: | ---: | ---: |
| `Uniform + WSD(800)` (3 seeds) | `4.37524 ± 0.00573` | `2.63193 ± 0.00965` (`0.947`) | `2.64567` | — |
| `Uniform + Const` (s42) | `4.46010` | `2.71438` (`0.977`) | **`2.64177`** (追回 `88.1%`) | — |
| `Target-First + WSD(800)` (s42) | **`4.33063`** | `4.32734` (`1.557`) | `4.30679` | — |
| `Target-Last + WSD(800)` (2 seeds) | `5.35459 ± 0.01418` | `2.58727 ± 0.01101` (`0.931`, $p=0.0169$) | `2.74747` (`+0.160`) | — |
| `Target-Last + Const` (2 seeds) | `5.83432 ± 0.02336` | **`2.50796 ± 0.00155`** (`0.902`, $p=0.0097$ vs WSD) | `2.64381` (s137) | **`2.45732`** (`0.884`, s137) |
| `Target-Last + DelayedWSD(920)` (s42) | `5.60772` | **`2.48849`** (`0.895`, $p=0.0060$ vs Uni) | `2.66680` | `2.49620` |
| **`Target-Blend (12.5%→50%) + WSD`** (s42) | **`4.41297`** (`+0.038`) | `2.59641` (`0.934`, $p=0.0859$, n.s.) | `2.65358` | `2.60063` |

### 核心发现与严格统计检验（完整排查见 [`docs/technical_report.md`](docs/technical_report.md)，可由 `dynamics/summarize_matrix.py` 一键复核）
1. **平稳 vs 非平稳机制分岔**：在平稳 `Uniform` 下，`Constant LR + EMA[800..1000]` 在 `Val_Target` 上追回 **`88.1%`**（`2.71438 → 2.64177` vs `2.63193`）、在 `Val_General` 上追回 **`101.3%`**（`4.46010 → 4.37414` vs `4.37524`）的 `WSD` 收益；但在分布切换的 `Target-Last` 下，**不退火的 `Constant LR` 反超 `WSD(800)` 达 `-0.07931 nats`（pooled two-sample $t(2) = -10.088$, $p = 0.0097$；Welch $t(1.04) = -10.088$, $p = 0.0579$）**，因为第 800 步立即退火将新分布上的有效学习率积分 $\int \eta\,dt$ 砍半、提前冻结了跨盆地迁移。
2. **三层诊断验证**：
   - **测量窗口污染**：`EMA[800..1000, 0.99]` 混入 $0.99^{200}=13.4\%$ 的旧盆地及迁移瞬态；仅平均迁移结束后最后 50 步的 **`Late EMA[950..1000, 0.95]` 取得全场最低 `2.45732 nats`**。
   - **延迟退火设计**：保留 `[800..920)` 全额学习率再退火的 `DelayedWSD(920)` 取得 RAW `2.48849 nats`，显著优于 `Uniform + WSD`（pooled $t(2) = -12.879$, $p = 0.0060$），点估计优于 `Target-Last + WSD`（`-0.09878 nats`，单种子 $t(1) = -7.326, p = 0.0864$）和 RAW `Const`，在双域图上严格支配 `Last + Const`。
   - **混合 Pareto 折中（含诚实统计边界）**：保持相同总 token 多重集，阶段 2 上采样至 `50% Target + 50% General` 的 `Target-Blend + WSD`，相比 `Target-Last + WSD` **消除了 `96.1%` 的通用域遗忘**（`+0.979 → +0.038 nats`）并位于动态非支配 Pareto 前沿；但其相对 `Uniform + WSD` 的 `-0.03552 nats` 目标域改善目前仅为单种子（$n=1$ vs $n=3$，pooled $t(2) = -3.189$, **$p = 0.0859 > 0.05$，尚未达到 5% 统计显著**），需补齐多种子复现确认。
3. **跨分布优化器状态冲击**：第 800 步切入目标域后 5–15 步内，梯度范数跳升 `2.15×`（`0.6146 → 1.3231`）、注意力熵出现尖峰（`3.207 → 3.341`），AdamW 二阶矩 $v_{\mathrm{rms}}$ 翻倍（`target_last_wsd_s42`: `4.65e-8 → 9.55e-8`；`target_last_const_s42`: `4.58e-8 → 1.03e-7`）。

![Dual-domain validation loss trajectories](assets/task_b_loss_trajectories.png)
![Pareto trade-off and iterate averaging audit](assets/task_b_pareto_and_ema_audit.png)
![Mechanistic probes across step-800 shift](assets/task_b_transition_probes.png)

---

## 仓库结构

```text
NanoLM-Lab/
├── .github/workflows/ci.yml  # GitHub Actions CPU 单元测试流水线
├── nanolm/
│   ├── __init__.py           # 顶层导出 ModelConfig, NanoLM, KVCache, RMSNorm 等核心类
│   ├── config.py             # NanoLM-17M 与多尺度缩放配置（含 use_fused_projections）
│   ├── model.py              # RMSNorm, fp32-guarded RoPE, 融合 QKV/SwiGLU, 静态掩码 SDPA CUDA Graph
│   ├── manual_backward.py    # 无 autograd 手写前向/反向传播 (float64 校验 < 1e-6)
│   ├── train.py              # AdamW 参数分组去重、Cosine/WSD/Const 调度、名称键 EMA 与动力学探针
│   └── editorial_style.py    # 600-DPI 刊物级排版与像素级非重叠 QA Gate
├── data/
│   ├── prepare_data.py       # FineWeb-Edu + TinyStories 流式下载、仅训练分片自训 8192 BPE 与 uint16 编码
│   └── dataset.py            # 支持上下文管理的 MemmapShardDataset 与 ExactMultisetSchedule
├── systems/
│   ├── benchmark_inference.py # 双向热身 + 5 轮中位数 KV Cache 缩放、17.3M..328.0M CUDA Graph 与 INT8 剖析
│   ├── benchmark_fusion.py    # v2.0 未融合 vs 融合 QKV/SwiGLU + 静态掩码 SDPA Roofline 对比基准
│   ├── followup_kv_b16.py     # B=16 突破调度墙后的 KV Cache 5 轮中位数补测
│   └── results_fusion.json    # RTX 4050 Laptop 实测融合推理数据与 nvidia-smi 遥测
├── dynamics/
│   ├── run_matrix.py         # Phase B1：8 组严格多重集主对照矩阵（解耦纯训练计时）
│   ├── run_phase_b2.py       # Phase B2：3 组三层诊断验证实验（解耦纯训练计时）
│   └── summarize_matrix.py   # Phase B1/B2 统计表、精确双样本 t 检验与切换点探针汇总
├── tests/
│   ├── test_day1.py          # 自包含（tmp_path）核心模块、多重集不变性与手写梯度单元测试
│   ├── test_kv_cache.py      # Eager KVCache、融合投影等价性与静态 CUDA Graph 解码对齐测试
│   └── test_train.py         # train.py、RoPE bf16 防护、INT8、带宽公式、Pareto 与 t 检验单测
├── scripts/
│   ├── hw_check.py           # RTX 4050 bf16 GEMM / 拷贝与只读 DRAM 带宽 / L2 Cache + nvidia-smi 遥测
│   ├── run_task_a.py         # 四级训练验证与 TinyStories 1,200 步基线训练
│   └── generate_figures.py   # 动态 Pareto 前沿与全部 5 张 600-DPI PNG 生成及 QA 校验
├── assets/                   # 5 张 600-DPI 成果图
└── docs/
    ├── hardware_baseline.json # 本机 GPU 实测基线（含只读/拷贝双带宽与功耗/频率遥测）
    ├── day1_worksheet.md     # 张量契约、参数/FLOPs/显存手算账单与数学推导
    ├── walkthrough.md        # 端到端架构与系统原理精讲
    ├── debug_forensics.md    # 4 次真实排障与反常分析档案
    ├── fault_drills.md       # 主动故障注入对照演练（与真实 Bug 严格隔离）
    ├── technical_report.md   # 任务 B 完整技术报告（含假设、反转、排查与仍未知问题）
    └── review_prep.md        # 15 道技术深挖问答 + 5 道现场代码改造速查
```

---

## 快速复现

```bash
# 1. 安装（可编辑模式 + 测试依赖）并直接运行自包含单元测试（无需预先下载或生成数据）
pip install -e ".[dev]"
pytest -q

# 2. 冒烟数据准备（无需联网下载）
python data/prepare_data.py --mode smoke

# 3. 下载完整双分布语料并从训练分片自训 ByteLevel BPE (默认 V=8192, 20M/20M/1.5M)
python data/prepare_data.py --mode full

# 4. 复现硬件基线（只读+拷贝双 Roofline）、Task A、融合推理系统剖析、Task B 矩阵与 600-DPI 图表
python scripts/hw_check.py
python scripts/run_task_a.py
python systems/benchmark_inference.py
python systems/benchmark_fusion.py
python systems/followup_kv_b16.py
python dynamics/run_matrix.py
python dynamics/run_phase_b2.py
python dynamics/summarize_matrix.py
python scripts/generate_figures.py
```

> Windows 用户亦可使用便携包装脚本 `.\scripts\run_py.ps1`（支持通过 `$env:NANOLM_PYTHON` 与 `$env:NANOLM_CACHE_ROOT` 自定义解释器与缓存目录）。

## 数据来源与许可证

- 目标域语料：[`roneneldan/TinyStories`](https://huggingface.co/datasets/roneneldan/TinyStories)（CDLA-Sharing-1.0）。
- 通用域语料：[`karpathy/fineweb-edu-100b-shuffle`](https://huggingface.co/datasets/karpathy/fineweb-edu-100b-shuffle)（ODC-By-1.0）。
- 本仓库代码遵循 [MIT License](LICENSE) 开源，不随仓提交任何数据集分片或模型权重。
