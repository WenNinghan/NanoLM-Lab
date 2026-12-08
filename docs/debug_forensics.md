# 真实排障档案 (`docs/debug_forensics.md`)

> **严格边界声明**：
> 本文件**仅记录开发与实验过程中真实意外遇到的问题**。
> 主动开展的“故障注入练习”统一单独记录在 `docs/fault_drills.md`，**绝对禁止把人为注入的练习包装成真实 Bug**。

---

### Bug #1：`huggingface_hub` 导入期绑定 `HF_ENDPOINT` 与 Windows 系统代理交互导致的下载回退
- **发现阶段**：Day 2 准备全量数据集（`data/prepare_data.py --mode full`）前代码自检与实跑。
- **报错或异常现象**：在函数内部修改 `os.environ["HF_ENDPOINT"]` 不会刷新已导入的 `huggingface_hub` 内部默认端点；且设置了 `NO_PROXY` 后，直连 `hf-mirror.com` 仍因 Windows 系统注册表代理（`127.0.0.1:7897`）及 Xet/LFS 分流而报错 `An error happened while trying to locate the file on the Hub`。
- **最初猜想**：`huggingface_hub` 每次调用 `hf_hub_download` 时会实时读取环境变量 `HF_ENDPOINT`。
- **排查过程**：
  1. 用 `inspect.signature(huggingface_hub.hf_hub_download)` 检查参数，确认其提供显式 `endpoint` 形参且内部默认常量在 import 时固定。
  2. 在 `download_parquet_with_fallback` 中改为显式传入 `endpoint="https://hf-mirror.com"` 并在失败时恢复代理环境变量显式切换 `endpoint="https://huggingface.co"`。
- **根因定位**：`huggingface_hub.constants.ENDPOINT` 在模块导入时绑定；Windows 环境下 `requests` 同时受系统代理设置影响。
- **修复方案与结果**：显式传递 `endpoint` 参数并保留双端点回退逻辑，4 个 Parquet 分片（TinyStories + FineWeb-Edu）均通过官方 Hub 代理通路顺利下载完成。

---

### Bug #2：Rung 2 单 Batch 过拟合在 150 步滞留于 `0.0921`（未达 `< 0.02` 门槛）
- **发现阶段**：Task A Rung 2 单 Batch 过拟合验收（`scripts/run_task_a.py`）。
- **报错或异常现象**：在 `B=8, T=128, bf16, lr=1e-3, wd=0.0` 下训练 150 步，`AssertionError: Single-batch overfit failed! final_loss=0.0921`。
- **最初猜想（两个竞争假说）**：
  - 假说 A：`bf16` 在交叉熵与小梯度更新时遇到尾数精度下溢（underflow floor），卡在 `~0.09` 无法继续下降；
  - 假说 B：未加 warmup 与梯度裁剪下，`lr=1e-3` 在前 25–50 步过冲滞留于 `~5.0` 的一元词频熵平台，150 步尚未走完悬崖下降期。
- **张量级 / 数值探针排查过程**：在同一固定 Batch 上并行对照 3 组 250 步消融：
  1. `bf16, lr=1e-3`：`{0: 9.1347, 25: 5.00656, 50: 4.99255, 100: 3.31031, 149: 0.09208, 199: 0.00225, 249: 0.00068}`
  2. `fp32, lr=1e-3`：`{0: 9.13483, 25: 5.00924, 50: 4.99788, 100: 3.49670, 149: 0.20202, 199: 0.00422, 249: 0.01642}`
  3. `bf16, lr=5e-4`：`{0: 9.1347, 25: 4.88579, 50: 4.20885, 100: 0.51689, 149: 0.01556, 199: 0.01727, 249: 0.00371}`
- **根因定位**：**假说 A 被证伪**（纯 `fp32` 在第 149 步反而更高 `0.20202`，且 `bf16` 到 249 步能降到 `0.00068`）；**假说 B 成立**——`lr=1e-3` 无 warmup 时早期在 `~5.0` 一元熵平台滞留至第 ~100 步，将 `lr` 减半到 `5e-4` 后第 149 步已降至 `0.01556`，而 `lr=1e-3` 再往后多走 50 步即迅速跌破 `0.0023`。
- **修复方案与结果**：在 `scripts/run_task_a.py` 将 Rung 2 预算扩展至 `250` 步（保持 `lr=1e-3` 不变以验证同一条轨迹确实收敛至 `< 0.001`），同时确认正式训练必须保留线性 `warmup` 与梯度裁剪。

---

### Bug / Anomaly #3：Task A 推理 `17M, B=1, Eager` 下 KV Cache 相对全量重算完全不加速（`0.78x–1.11x`）
- **发现阶段**：Task A Inference Optimization Exp 1（`systems/benchmark_inference.py`）。
- **报错或异常现象**：在 `total_len = 128, 256, 512, 1024` 上，打开 KV Cache 的单 token 平均耗时为 `8.095, 8.992, 8.115, 9.206 ms/tok`，相对全量重算（`8.045, 7.669, 9.047, 7.200 ms/tok`）加速比仅 `0.99x, 0.85x, 1.11x, 0.78x`（实测反而略慢）。
- **最初猜想**：怀疑 `KVCache` 实现有 bug 仍在重算全序列，或者 `T <= 1024` 在 `17M` 下 GPU 算力过小被 CPU/WDDM kernel 启动墙彻底掩盖。
- **张量级 / 系统探针排查过程**：
  1. `tests/test_kv_cache.py` 已校验 `KVCache` 单步输入仅为 `[B, 1]`，且输出 logits 与全量重算逐位一致，排除了“未走缓存仍在重算”的可能。
  2. Exp 2 对比 `17M, B=1` 的 `Eager` vs `CUDAGraph`：延迟从 `7.905 ms` 骤降 **`11.04x` 至 `0.716 ms`**，证实 `~91%` 的 Eager 耗时是 CPU/Windows WDDM 发射 ~160 个小 kernel 的调度墙。
  3. 追加验证 `systems/followup_kv_b16.py`（仅把 `batch_size` 从 `1` 提高到 `16`，将每步 GPU 计算量放大 16 倍以冲破 `~7.5 ms` 发射墙）：在 `total_len = 128, 256, 512, 1024` 上加速比依次跃升为 **`0.98x → 2.06x → 5.15x → 22.55x`**（`207.24 ms/step` 降至 `9.19 ms/step`）。
- **根因定位**：`NanoLM-17M, B=1` 下即便是 `T=1024` 全量重算也仅 ~`37 GFLOPs`（GPU 计算 `< 3 ms`），完全被隐藏在 Python 异步发射约 `7.5 ms` 的 CPU 调度队列内；而 Eager KV Cache 的索引切片分支略微拉长了 Python 侧调度开销，故在 `B=1` Eager 下无法体现加速。
- **验证结论**：KV Cache 在小模型单并发下的收益必须配合 `CUDAGraph` / 算子融合，或在较大 `batch` / 较大模型下才突破调度墙显性化。（注：在后续审计加固中将 Exp 1 与 `followup_kv_b16.py` 升级为双向预热 + 5 轮中位数复测后，该现象稳定复现：`B=1` 仍为 `0.86x–1.00x`，`B=16` 随长度单调攀升至 `0.90x → 1.00x → 2.08x → 18.43x`。）

---

### Bug / Measurement Anomaly #4：Task B 中 `EMA[800..1000, 0.99]` 在非平稳分布切换后反而恶化目标域指标（`+0.14~+0.16 nats`）
- **发现阶段**：Task B Phase B1 `target_last_wsd` / `target_last_const` 指标对比。
- **报错或异常现象**：在平稳 `Uniform` 模式下，`EMA[800..1000, 0.99]` 让 `Constant LR` 的 `tgt_loss` 从 `2.71438` 降到 `2.64177`（几乎完美追平 `WSD`）；但在 `Target-Last` 模式下，同一套 EMA 却让 `target_last_wsd_s42` 从 `2.59506` 退化到 `2.75556`（`+0.1605`），让 `target_last_const_s42` 从 `2.50906` 退化到 `2.65141`（`+0.1424`）。
- **最初猜想（是否模型代码 EMA 写入逻辑有 Bug？）**：检查 `ExponentialMovingAverage.apply_shadow()` 确认权重替换/恢复在平稳组完全正常，因此不是实现 Bug，而是**测量窗口设计与分布瞬态冲突**。
- **数学分析与二次验证 (`Phase B2`)**：
  1. 指数衰减因子 `0.99` 跑 `200` 步后，初始步（`step=800`，彼时模型刚离开 FineWeb-Edu 盆地，`tgt_loss = 4.91`）仍残留 $0.99^{200} \approx 13.4\%$ 的权重占比；且 `[800..900]` 期间权重沿陡峭跨盆地轨道剧烈漂移，强行把早期的权重轨迹平均进来等价于把模型往 FineWeb 盆地回拽。
  2. 在 `dynamics/run_phase_b2.py` 增加 `EMA[950..1000, 0.95]`（仅平均迁移基本完成后的最后 50 步，`0.95^50 ≈ 7.7%` 落在 `tgt_loss = 2.61` 处）：在 `target_last_const_s137` 上，**`EMA[800..1000]` 仍为 `2.64381`（比 RAW `2.50687` 差），而 `EMA[950..1000]` 一举降至 `2.45732`（比 RAW 更优 `-0.0496 nats`）**。
- **根因定位**：这是标准的**Measurement 窗口偏差**——当分布发生阶跃切换时，必须先让优化器完成跨盆地迁移再开启权重平均（同理在 `WSD` 退火设计上也需要延迟 `decay_start_step`）。
