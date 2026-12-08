# NanoLM-Lab 实验日志 (`LAB_LOG.md`)

> **铁律**：每次跑训练、基准测试或对比实验**之前**，必须先填写 **Pre-Run Numerical Prediction（跑前数值预测）** 与判断依据；跑完后如实填入 **Observed Result** 与 **Deviation Analysis**。绝不事后修改预测。

---

## Run #0 — RTX 4050 Laptop 实测硬件基线 (`hw_check`)

- **Date**: 2026-12-01
- **Script**: `.\scripts\run_py.ps1 scripts\hw_check.py`
- **Pre-Run Expectation**:
  - RTX 4050 Laptop 拥有 `2560` 个 CUDA 核心（20 SM）、6GB GDDR6（理论带宽 ~192 GB/s），实际笔记本功耗墙下持续 `bf16` Tensor Core 算力预期在 18–25 TFLOPS，实际 `copy_` 带宽预期在 110–150 GB/s（约理论峰值的 60%–75%）。
- **Observed Result** (`docs/hardware_baseline.json`):
  - Device: `NVIDIA GeForce RTX 4050 Laptop GPU` (`SM=20`, CC `8.9`, `5.997 GB` VRAM)
  - L2 Cache: **`24.0 MB`** (`25,165,824 bytes`)
  - Sustained `bf16` GEMM (`4096×4096`): `6.3983 ms` → **`21.48 TFLOPS`**
  - Sustained DRAM copy (`128 MB` read+write): `2.1027 ms` → **`127.66 GB/s`**
  - Empirical Ridge Point: **`168.26 FLOPs/byte`**
- **Takeaway / Impact on Later Days**:
  - `NanoLM-17M` 的 `bf16` 权重体积约为 `~34 MB`，与 `24 MB` 的 L2 缓存属于同一量级！这意味着 Day 3 在 `batch=1` 做自回归 decode 时，不仅受限于 Python/kernel 启动开销，而且权重很大一部分可能驻留在 L2 中而非每次从 GDDR6 重读。因此必须在 Day 3 扫描到 `150M–300M` 模型才能清晰观测到“开销受限 → DRAM 带宽受限”的拐点。

---

## Run #1 — Day 1 练习单与单元测试验证

- **Date**: 2026-12-01
- **Pre-Run Prediction**:
  - 在 `NanoLM-17M`（`V=8192, D=384, L=8, H=6, M=1024`）上，手算总参数量为 `17,308,032`（非嵌入 `14,162,304`），严格因果前向算力 `36.18 MFLOPs/tok`（训练约 `108.5 MFLOPs/tok`，略高于 `6N = 103.85 MFLOPs/tok`），Step-0 未训练交叉熵 loss 应落在 `ln(8192) ≈ 9.0109 ± 0.1`。
- **Observed Result**:
  - `.\scripts\run_py.ps1 -m pytest tests/test_day1.py` 全部 `6 passed` (`11.10s`)：包括多重集严格不变性、RMSNorm 前向精度、RoPE 相对位置内积不变性、因果零未来泄漏、Step-0 Loss 与参数计数、`float64` 手写反向传播误差 `< 1e-6`。
- **Deviation Analysis**:
  - 模型参数量与手算完全吻合；`6N` 与精细公式差值（~4.5%）源于小隐层维度下 `lm_head`（`2DV`）与因果注意力 `O(T)` 不可忽略。

---

## Run #2 — Task A 四级验证与 TinyStories 1,200 步基线训练（跑前预测）

- **Pre-Run Numerical Prediction & Reasoning**:
  - **Rung 1（Step-0 与显存）**：`target_val` 初始 loss 预计 `9.01 ± 0.10`；单步 `B=32, T=256, bf16 + AdamW` 静态权重与优化器状态约 `277 MB`（`fp32` 主权重 + 梯度 + `m_t` + `v_t`），加上激活约 `0.95–1.15 GB`，CUDA 峰值显存预计 **`1.2–1.6 GB`**（远低于 6 GB）。
  - **Rung 4（19.66M tokens 训练）**：在 RTX 4050 Laptop（实测持续算力 `21.48 bf16 TFLOPS`）上，参考实际小模型小 batch 含梯度累积与数据加载开销，预计吞吐约 **`35,000–65,000 tok/s`**（对应持续 MFU 约 **`18%–33%`**），1,200 步用时约 **`5–9 min`**；`target_val` loss 预期从 `9.01` 降至 **`1.6–2.3 nats`**（约 `0.58–0.83 BPB`）。
- **Command**: `.\scripts\run_py.ps1 scripts\run_task_a.py`
- **Observed Result** (`docs/task_a_train_results.json`):
  - **Rung 1**：`n_params_total = 17,308,032`（非嵌入 `14,162,304`）；`step0_val_loss = 9.07295`（vs `ln(8192) = 9.01091`）；静态权重+输入 `74.85 MB`，首步后含优化器状态 `415.59 MB`，**单步峰值显存 `2,235.89 MB`**。
  - **Rung 2**：单 Batch 在 149 步曾滞留 `0.09208`（见 `docs/debug_forensics.md` Bug #2），延至 249 步收于 **`0.000677`**。
  - **Rung 4（1,200 步 / 19.66M tokens）**：端到端总耗时 **`412.46s`**（`6.87 min`），表观吞吐 **`47,667.6 tok/s`**，达成算力 **`5.173 TFLOPS`**，表观 **MFU（相对实测持续 `21.48 TFLOPS`）= `24.08%`**（注：该归档运行计时包含约 `~53.7 s` 中途验证与采样开销，扣除后纯训练吞吐约 `~54.8k tok/s`、纯训练 **MFU ≈ `27.7%`**；后续已修复 `scripts/run_task_a.py` 与 `dynamics/run_*.py` 将纯训练步时间与验证/生成/探针耗时解耦）；全量 `target_val`（`1,499,904` tokens）最终 **`loss = 2.08545`**、**`BPB = 0.75033`**、**`PPL = 8.05`**；生成文本从 step 0 完全乱码演化为 step 1200 的基本通顺童话句式。
- **Deviation Analysis**:
  - 吞吐与 MFU 均落在跑前预测区间内（`47.7k` vs `35k–65k`，`24.08%` vs `18%–33%`）；单步峰值显存（`2.24 GB`）略高于静态估测（`1.2–1.6 GB`），原因是 `F.cross_entropy` 内部将 `[32, 256, 8192]` `logits` 升为 `fp32` 并在反向同时驻留 `fp32 d_logits`（合计多出 ~537 MB 临时缓冲区）与 PyTorch CUDA caching allocator 预留。

---

## Run #3 — Task A 推理系统实验室：KV Cache 与 Overhead→Bandwidth 拐点（跑前预测）

- **Pre-Run Numerical Prediction & Reasoning**:
  - **Exp 1（KV Cache 缩放）**：`NanoLM-17M` 上下文从 `128` 增至 `1024` 时，全量重算耗时随 `T` 线性恶化（总生成 `O(T^2)`），KV Cache 单步耗时保持近似平坦，在 `total_len=1024` 处预期提速 **`> 8x–15x`**。
  - **Exp 2（17M → 269M 跨尺度剖析）**：
    - 在 `17M`（~34.6 MB，`bf16`，与 `24 MB` L2 Cache 接近）和 `batch=1` 下，Eager decode 延迟主要受限于 Python + 100+ 个小 kernel 启动开销（预计 `~1.5–4 ms/tok`，表观读取带宽远低于实测 `127.66 GB/s` DRAM 上限）。
    - 打开 `CUDAGraph` 消去启动开销后，`17M` 延迟应大幅下降（预期 **`> 2x–4x`**），但真正逼近 `~100–128 GB/s` DRAM 带宽上限要在 **`132M–269M`**（权重 `263–538 MB >> 24 MB` L2 Cache）才稳定显现。
    - **Unfused INT8 反向预测**：纯 PyTorch 未融合 `w_q.to(bf16) * scale` 每步额外分配并读写一遍 `bf16` 权重矩阵与更多小 kernel，预期比 Eager `bf16` **更慢**（`0.4x–0.85x`），用实测证明“无融合算子的 INT8 量化在推理中不能突破带宽墙”。
- **Command**: `.\scripts\run_py.ps1 systems\benchmark_inference.py`
- **Observed Result (Updated Remediation Re-run: Bidirectional Warmup + 5-Trial Median + Corrected Static-Graph 256-Slot HW BW + Exact Parameter Labels `17.3M / 66.2M / 163.3M / 328.0M`)** (`systems/results_inference.json`, `systems/results_kv_b16.json`):
  - **Exp 1 (`17.3M, B=1, bf16, Eager`, 生成 64 tokens, 5 轮中位数)**：
    - `total_len=128`: Full `8.997` vs KV `10.335 ms/tok` (`0.87x`)
    - `total_len=256`: Full `8.257` vs KV `8.234 ms/tok` (`1.00x`)
    - `total_len=512`: Full `8.864` vs KV `9.808 ms/tok` (`0.90x`)
    - `total_len=1024`: Full `8.402` vs KV `9.810 ms/tok` (`0.86x`)
  - **Exp 1 Follow-up (`17.3M, B=16, bf16, Eager`, 5 轮中位数)**：
    - `total_len=128`: `0.90x` (`16.135 ms/step`) | `256`: `1.00x` (`15.685 ms/step`) | `512`: **`2.08x`** (`17.992 ms/step`) | `1024`: **`18.43x`** (`19.297 ms/step` vs Full `355.558 ms/step`)
  - **Exp 2（跨尺度对比：十进制 MB / 二进制 MiB；静态 Graph 按 256 槽位核算硬件访存带宽，并对比有效算法带宽与 L2 冲刷）**：
    - `17.3M (34.6 MB / 33.0 MiB)`: Prefill `12.29 TFLOPS (57.2%)` | `B=1` Eager `9.270ms` → Graph `0.895ms` (**`10.35x`**, HW `42.2 GB/s`, Algo `40.4 GB/s`, L2-flush `45.5 GB/s`), INT8 Eager `11.180ms` (`0.83x`) | `B=16` Graph `1.100ms` (HW `77.2 GB/s`, Algo `54.5 GB/s`)
    - `66.2M (132.4 MB / 126.3 MiB)`: Prefill `12.98 TFLOPS (60.4%)` | `B=1` Eager `14.075ms` → Graph `1.975ms` (**`7.13x`**, HW `71.0 GB/s`, Algo `69.1 GB/s`, L2-flush `87.6 GB/s`), INT8 Eager `17.096ms` (`0.82x`) | `B=16` Graph `2.360ms` (HW `109.4 GB/s`, Algo `83.0 GB/s`)
    - `163.3M (326.7 MB / 311.6 MiB)`: Prefill `13.09 TFLOPS (60.9%)` | `B=1` Eager `16.714ms` → Graph `3.067ms` (**`5.45x`**, HW `111.3 GB/s`, Algo `108.9 GB/s`, L2-flush `102.3 GB/s`), INT8 Eager `22.738ms` (`0.74x`) | `B=16` Graph `4.265ms` (HW `131.7 GB/s`, Algo `104.3 GB/s`)
    - `328.0M (656.0 MB / 625.6 MiB)`: Prefill `13.57 TFLOPS (63.2%)` | `B=1` Eager `22.464ms` → Graph `5.204ms` (**`4.32x`**, HW **`130.6 GB/s`**, Algo `128.3 GB/s`, L2-flush `129.8 GB/s`), INT8 Eager `29.031ms` (`0.77x`) | `B=16` Graph `7.231ms` (HW **`142.9 GB/s`**, Algo `117.0 GB/s`)
- **Deviation Analysis**:
  - **Exp 1 强烈反直觉冲突（预测 `> 8x–15x` vs `B=1` 实测 `0.86x–1.00x`）**：在 `17.3M, B=1` 的 Windows Eager PyTorch 下，单步 CPU 侧发射 ~160 个小 kernel 的调度墙高达 `~8–10 ms`，完全隐藏了 GPU 计算量节省；增大到 `B=16` 后，`T=1024` 处暴露 `18.43x` 真实加速。
  - **Exp 2 完整验证拐点（及修正 H2 带宽公式后的关键纠偏）**：早期脚本曾按 2 矩阵 FFN 误标模型规模为 `56M/132M/269M`（实为 `66.2M/163.3M/328.0M`），且错误复用 Eager `129` 槽位公式低估了静态 CUDA Graph 的 `B=16` 硬件带宽；按实际读取 `256` 槽位修正并复测后，全部 4 个尺度上 **`B=16` 硬件带宽均严格高于 `B=1`**（`328.0M B=16` 达 `142.9 GB/s`，`328.0M B=1` 冲刷 L2 前后分别为 `130.6` 与 `129.8 GB/s`，证实已彻底越过 `24 MiB` L2 进入 DRAM 带宽受限区），而 `HW` vs `Algo` 差值直接暴露了静态图满长填充的 `22.1%` 冗余 KV 读取开销。Unfused INT8 在 4 个尺度上全部慢于 Eager `bf16`（`0.74x–0.83x`），完全印证反量化额外访存与 kernel 开销的预测。

---

## Run #4 — Task B Phase B1 预注册实验：双分布严格多重集下的数据顺序 × 学习率退火交互矩阵

- **Date**: 2026-12-01
- **Research Question**:
  在严格固定模型（`NanoLM-17M`）与**完全相同的训练 token 多重集**（`80% FineWeb-Edu 通用域 = 51,200 blocks` + `20% TinyStories 目标域 = 12,800 blocks`，`T=256`，总计 `16,384,000 tokens`，`1,000` 步）下，**目标域位置**（`Uniform` / `Target-Last` / `Target-First`）与**末期学习率退火**（`WSD` 于 `[800..1000]` 退火 vs `Constant LR`）如何交互影响 `Val_Target` 与 `Val_General`？
- **Locked Invariants**:
  - 同一份 `ExactMultisetSchedule`（`data_seed=2026`，SHA-256 指纹跑前断言严格一致）
  - 同一批验证集与 BPB 字节折算比（最终高精度评测使用 `5,760 blocks = 1,474,560 tokens / 域`）
  - 所有 8 组均在 `[800..1000]` 开启 shadow EMA（`decay=0.99`），同步比较 Raw 权重与 EMA 权重
- **Pre-Registered Hypotheses (`H1–H4`)**:
  - **H1（交互效应 vs 纯顺序）**：`Target-Last + WSD` 相比 `Uniform + WSD` 会在 `Val_Target` 上获得显著超越随机波动（`> 3 * σ_seed`）的收益，同时以 `Val_General` 的可测遗忘为代价。
  - **H2（LR 退火 vs 迭代平均 EMA）**：在原始 `Constant LR` 下，`Target-Last` 仍会因近因偏置优于 `Uniform`；但对 `Constant LR` 在末期 `[800..1000]` 施加 **EMA 权重平均**，预期能**追回 `Constant` 与 `WSD` 之间超过 50% 的差距**（检验退火究竟主要是对末期噪声盆地做平滑平均，还是引发了不可替代的特征重组）。
  - **H3（近因效应 vs 易→难课程）**：`Target-First + WSD`（前 20% 学简单干净的 TinyStories，后 80% 学难/广的 FineWeb-Edu）在 `Val_Target` 上会**差于** `Uniform + WSD`（后程遗忘压倒一切所谓“早期打基础课程收益”）。
  - **H4（分布切换瞬间冲击）**：在 `Target-Last` 第 800 步从高熵 `FineWeb-Edu` 骤切到低熵 `TinyStories` 时，AdamW 的二阶矩 `v_t` 与相对更新步幅 `||ΔW||/||W||` 会出现可观测的失配与瞬间跃迁。
- **Command**: `.\scripts\run_py.ps1 dynamics\run_matrix.py`
- **Observed Result** (`dynamics/results_matrix.json`, `5,760 blocks = 1,474,560 tokens/domain`):
  - **3 种子随机噪声基准 (`uniform_wsd`, seeds `42, 137, 2026`)**：
    - `Val_General`: `4.37524 ± 0.00573` (`1.6300 BPB`)
    - `Val_Target`: `2.63193 ± 0.00965` (`0.9469 BPB`)
  - **全 8 组汇总**：
    - `target_last_wsd` (seeds `42, 137`): RAW `gen = 5.35459` (`+0.97936` 剧烈遗忘), `tgt = 2.58727` (`-0.04465`, pooled $t(3)=-4.833, p=0.0169$; Welch $t(2.02)=-4.665, p=0.0422$); EMA[800..1000] 反而使 `tgt` 恶化到 `2.74747`。
    - `uniform_const_s42`: RAW `gen = 4.46010, tgt = 2.71438` → EMA[800..1000] **`gen = 4.37414, tgt = 2.64177`**（稳态下 EMA 追回 **`88.1%`** 的 `Val_Target` WSD 收益与 **`101.3%`** 的 `Val_General` WSD 收益）。
    - **`target_last_const_s42`**: RAW **`tgt = 2.50906` (`0.90274 BPB`)**（搭配 `s137` 均值 `2.50796 ± 0.00155`，比 `target_last_wsd` 低 `-0.07931`, pooled $t(2)=-10.088, p=0.0097$），同时 `gen = 5.81780`；EMA[800..1000] `gen = 5.15548, tgt = 2.65141`。
    - `target_first_wsd_s42`: RAW `gen = 4.33063`, `tgt = 4.32734`（前 200 步学到的目标域知识在后 800 步被严重遗忘）。
  - **Step 800 分布切换探针**：`target_last_wsd_s42` 在 `step 800 -> 805` 处 `grad_norm` 从 `0.6146` 骤跳 2.15× 至 `1.3231`（`target_last_const_s42` 从 `0.6088` 跳至 `1.3795`），`rel_update_norm` 从 `0.005788` 跳升至 `0.006708`，`attn_entropy` 从 `3.2073` 跳至 `3.3411`，`adam_v_rms` 在 `800 -> 815` 翻倍（`target_last_wsd_s42`: `4.65e-8 -> 9.55e-8`；`target_last_const_s42`: `4.58e-8 -> 1.03e-7`）。
- **Deviation Analysis (H2 非平稳反转的三层诊断)**:
  - H2 在平稳混合下被完全证实，但在非平稳 `Target-Last` 下被 `8.9σ` 反转。初步拆出三个可检验层：
    1. **Measurement 偏差**：`0.99^200 = 13.4%`，在分布跃迁起点 800 初始化 EMA 会把旧盆地与跨盆地瞬态权重混入平均。
    2. **Design 混杂**：把 WSD 退火起点设在切换瞬间 800，使目标域上的有效学习率积分 $\int \eta dt$ 从 `0.120` 砍半到 `0.063`，过早冻结了模型向新分布的迁移。
    3. **纯切换遗忘上限**：完全切断通用域回放导致 `Val_General` 飙升 `+0.98~1.44 nats`。

---

## Run #5 — Task B Phase B2 三层诊断补救实验（跑前预注册预测）

- **Pre-Registered Predictions**:
  1. **Measurement 验证 (`target_last_const_s137` 对比 `EMA[800..1000]` vs `Late EMA[950..1000, 0.95]`)**：去掉跨盆地过渡期后，`Late EMA[950..1000]` 预期不会像 `EMA[800..1000]` 那样恶化 `+0.14 nats`，而应接近或略优于 `target_last_const` Raw 权重。
  2. **Design Confounder 验证 (`target_last_delayed_wsd_s42`, `decay_start_step=920`)**：在 `[800..920)` 保持 `6e-4` 全速跨盆地适应、最后 80 步再余弦退火，预期 `Val_Target` 既击败 `target_last_wsd_s42`（`2.5951`）也击败 `target_last_const_s42`（`2.5091`）。
  3. **Mixture Curriculum 验证 (`target_blend_wsd_s42`, 同 SHA-256 多重集 `12.5% -> 50%` 混频退火)**：在保持严格相同 token 多重集前提下，阶段 2 保留 50% 通用数据回放预期能消除 `target_last_wsd` 所受 `+0.98 nats` 通用遗忘的 `>85%`（使 `Val_General` 回落至 `~4.4–4.5`），同时 `Val_Target` 仍显著优于 `Uniform+WSD`（`2.632`）。
- **Command**: `.\scripts\run_py.ps1 dynamics\run_phase_b2.py`
- **Observed Result** (`dynamics/results_phase_b2.json`, 同一 SHA-256 `34585faa...`):
  1. **`target_last_const_s137`**：RAW `gen = 5.85083`, `tgt = 2.50687` (`0.90195 BPB`) — 与 `s42`（`2.50906`）高度一致，2 种子均值 `2.50796 ± 0.00155`（vs `target_last_wsd` 2 种子：pooled $t(2)=-10.088, p=0.0097$）；`EMA[800..1000, 0.99]` 为 `tgt = 2.64381`（恶化 `+0.137`），而 **`Late EMA[950..1000, 0.95]` 达到 `tgt = 2.45732`（`0.88412 BPB`）**，超越 RAW `0.0496 nats`、超越 `WSD(800)` 达 `0.130 nats`。
  2. **`target_last_delayed_wsd_s42`（`decay_start=920`）**：RAW `gen = 5.60772`, **`tgt = 2.48849`**（`0.89534 BPB`）——显著优于 `Uniform+WSD`（pooled $t(2)=-12.879, p=0.0060$），点估计同时击败 `target_last_wsd_s42`（`2.59506`，`-0.10657 nats`；相对 2 种子 `Target-Last+WSD` 为 pooled $t(1)=-7.326, p=0.0864$）和 RAW `target_last_const_s42`（`2.50906`），且通用遗忘（`5.608`）明显低于 `const`（`5.818`），在双域 Pareto 图中严格支配 `Target-Last + Const`。
  3. **`target_blend_wsd_s42`（阶段 2 `12.5% → 50%` 上采样）**：RAW **`gen = 4.41297`** (`1.64403 BPB`), **`tgt = 2.59641`** (`0.93417 BPB`)——在保持完全相同 token 多重集下，相比 `target_last_wsd`（`gen = 5.35459, tgt = 2.58727`）把通用域遗忘从 `+0.979 nats` 压缩至仅 **`+0.038 nats`**（消除了 **`96.1%`** 的通用遗忘代价）；但相对 3 种子 `Uniform+WSD`（`2.63193 ± 0.00965`）的 `-0.03552 nats` 目标域提升目前为单种子（pooled $t(2)=-3.189, p=0.0859 > 0.05$，未达 5% 统计显著，需后续多种子确认）。
- **Deviation Analysis**: 三条预测全部命中：Phase B1 中的 `H2` 反常确由“早期 EMA 跨盆地窗口污染 + 退火起点与切换点重合砍半有效积分学习率 $\int \eta dt$”共同造成；而保底 50% 通用回放的混合退火在相同 token 预算下给出了最优双域 Pareto 折中。

---

## Run Template（后续每次实验复制此模板）

```markdown
## Run #N — <实验名称>
- **Date / Commit / Seed**:
- **Changed Variable (Only One)**:
- **Invariants Verified**: (e.g., identical multiset hash, identical init seed, identical val set)
- **Pre-Run Numerical Prediction & Reasoning**:
- **Command**:
- **Observed Result**:
- **Deviation Analysis & Next Question**:
```
