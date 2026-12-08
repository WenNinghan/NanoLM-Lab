# 技术深挖问答与代码改造速查 (`docs/review_prep.md`)

> 涵盖本仓库全部关键设计取舍、实测数值依据与 5 项常见代码扩展实现要点。

---

## 一、15 道高频深挖追问与精准回答要点（基于本仓库实测代码与数字）

1. **Q：你的 `NanoLM-17M` 精确参数量是多少？如果去掉 Weight Tying 变多少？**
   - 答：总参数 **`17,308,032`**，其中绑定词表 `tok_emb` 为 `8192 × 384 = 3,145,728`（18.2%），8 层主体 + 末层 RMSNorm（`384`）合计 **`14,162,304`**。若取消 Weight Tying，`lm_head` 会新增 `3,145,728` 参数，总量变为 `20,453,760`。
2. **Q：为什么要自己训 `V=8192` 的 BPE，而不是直接套用 GPT-2 的 `50,257`？**
   - 答：`50,257 × 384 = 19.3M` 会让词表比整个主干还大；且 `[B=32, T=256, 50257]` 的 `fp32` 交叉熵输出及梯度缓冲会多吃掉数 GB 显存，在 6GB 显卡上效率极低。`8192` 既能用 `uint16` 存储，又让 82% 参数留在 Transformer 计算层。
3. **Q：多头注意力 `Q` 从 `[B, T, D]` 切分时，如果把 `.view(B, T, H, d_h).transpose(1, 2)` 错写成直接 `.view(B, H, T, d_h)` 会报 shape error 吗？**
   - 答：**不会报错，会静默训坏！** 因为两种切法输出都是 `[B, H, T, d_h]`，后续矩阵乘维度完全合法；但直接 `.view(B, H, T, d_h)` 会把一个 token 的 384 维特征拆成连续时间片段拼接，导致不同时间步、不同特征维跨头串味。
4. **Q：多头合并时为什么 `transpose(1, 2)` 后面必须跟 `.contiguous()` 再 `.view(B, T, D)`？**
   - 答：`transpose` 只修改张量的 `stride` 元数据而不重排物理内存，此时张量非内存连续（non-contiguous）；`view()` 要求目标合并维度在内存中连续排列，否则抛 `RuntimeError`。
5. **Q：RoPE 旋转了 `Q, K`，为什么不旋转 `V`？如果也旋转了 `V` 会怎样？**
   - 答：RoPE 的目的只是把相对位置 $(m-n)$ 注入点积注意力权重 $\langle R_m q, R_n k \rangle$ 中；$V$ 是被聚合的内容向量，如果对 $V$ 施加位置依赖旋转，输出就不再是纯粹的内容加权和，而是随绝对位置不断旋转的向量，`W_o` 和后续残差流会极难对齐语义。
6. **Q：`RMSNorm` 内部为什么要先 `.float()` 再算 `rsqrt`？为什么不用 `LayerNorm`？**
   - 答：`bf16` 只有 7 位尾数，沿 `D=384` 累加平方和容易损失精度甚至在极端缩放时溢出；转 `fp32` 算均值和 `rsqrt` 开销极小却稳得多。`RMSNorm` 省略了减均值和平移偏置 `beta`，减少一次全局规约且参数只有 `gamma`。
7. **Q：残差层输出投影 `w_o` 和 `w_down` 为什么要乘 `1 / sqrt(2 * n_layer)`？**
   - 答：8 个 Block 共有 16 个残差支路相加；若每支路输出方差与主干相当，过 $2L$ 个残差后主干方差将膨胀到 $(1+2L)$ 倍。按 `1/sqrt(2L)` 缩放出支路初始化标准差，可维持前向激活方差在各层近似守恒。
8. **Q：为什么选 `bf16` 混合精度而不是 `fp16`？为什么不用 `GradScaler`？**
   - 答：RTX 4050 (Ada 8.9) 原生支持 `bf16` Tensor Cores；`bf16` 保留与 `fp32` 相同的 8 位指数（动态范围 $\pm 3.4 \times 10^{38}$），极少发生梯度下溢/上溢，因此无需 `fp16`（5 位指数）必备的 `GradScaler`。主权重和 AdamW `m_t, v_t` 仍保持 `fp32` 以承接微小梯度更新。
9. **Q：你在 Rung 1 测到 `B=32, T=256` 单步训练峰值显存是 `2235.89 MB`，而静态权重+优化器才 `~415 MB`，多出来的 1.8 GB 去哪了？**
   - 答：主要是前向激活（8 层 SwiGLU 3 路中间激活 + Attention/Norm 输入约 `~0.8–0.9 GB`）以及最后一层 `logits: [32, 256, 8192]` 在 `F.cross_entropy` 内部升 `fp32`（`268 MB`）及反向保留的 `fp32` 梯度张量（`268 MB`），外加 PyTorch CUDA caching allocator 的块对齐预留。
10. **Q：你在 `build_adamw_optimizer` 里做了哪两件关键工程保护？**
    - 答：① 用 `p.data_ptr()` 去重，保证绑定的 `tok_emb.weight` 与 `lm_head.weight` 不会重复入组（否则会触发两倍更新及双份 AdamW 状态）；② `ndim >= 2` 矩阵施加强解耦 `wd=0.1`，`ndim < 2` 的 `RMSNorm.weight` 设 `wd=0.0`，防止把尺度因子压缩向 0。
11. **Q：实测训练吞吐 `47.7k tok/s`，对应 `24.08%` MFU，为什么不是 80%？**
    - 答：我们的 MFU 分母用的是本机 RTX 4050 实测持续 `bf16` 算力 `21.48 TFLOPS`。首先，归档 `412.5 s` 端到端耗时包含约 `~53.7 s` 的中途验证与生成采样开销（扣除后纯训练吞吐约 `~54.8k tok/s`、纯训练 **MFU ≈ `27.7%`**；现版脚本已解耦计时）。其次，`NanoLM-17M` 宽度仅 `D=384`，在 `B=32, T=256` 下单核 GEMM 尺寸较小，叠加 8 层 RMSNorm / RoPE / 梯度累积与数据搬运，算力利用率落在小模型的典型区间（~28%）。（反观 `B=16, T=256` 纯前向大模型 `328M` 时利用率升至 `63.2%`。）
12. **Q：为什么你的 `17.3M, B=1, Eager` 实验里 KV Cache 几乎没有加速（`0.86x–1.00x`），而 `B=16, T=1024` 一下子加速 `18.43x`？**
    - 答：CUDA Graph 实验一锤定音：`17.3M, B=1` Eager 耗时 `9.270 ms`，开 CUDA Graph 后骤降至 `0.895 ms`（`10.35x`），证明 ~90% 耗时是 Windows WDDM + Python 发射 ~160 个小 kernel 的 CPU 调度墙。`B=1` 时哪怕全量重算 `T=1024` 也只算 `~37 GFLOPs`（GPU 不到 3 ms），完全躲在 `~8–10 ms` CPU 发射队列后面；切到 `B=16` 把算力乘以 16 后，全量重算立刻暴露出 `355.6 ms/step` 的 `O(T^2)` 瓶颈，KV Cache 稳定在 `19.3 ms/step` 实现 `18.43x` 加速。
13. **Q：你的 `17.3M → 66.2M → 163.3M → 328.0M` 推理硬件带宽分别跑出了 `42.2 → 71.0 → 111.3 → 130.6 GB/s`（`B=1`）与 `77.2 → 109.4 → 131.7 → 142.9 GB/s`（`B=16`），为什么小模型没跑满 DRAM 峰值？**
    - 答：本机实测 `L2 Cache = 24.0 MiB`，而 `17.3M` 模型仅 `34.6 MB`（`33.0 MiB`），瓶颈主要是极小矩阵（`384×384`）在 20 个 SM 上的尾效应与 CUDA Graph 内部同步开销；当模型增大到 `328.0M`（`656.0 MB >> 24 MiB` L2），每次权重读取都必须穿透 L2 走 GDDR6（冲刷 L2 前后 `B=1` 几乎不变：`130.6` vs `129.8 GB/s`），且静态 CUDA Graph 在 `B=16` 下按实际读取 `256` 槽位核算硬件带宽达 `142.9 GB/s`（相比按有效 `129` 槽位算的算法带宽 `117.0 GB/s`，多出的 `22.1%` 即为静态图满长填充的冗余 KV 访存）。
14. **Q：在任务 B 中，“严格控制 token 多重集不变”到底防住了什么实验污染？**
    - 答：如果不锁定多重集，不同顺序/混合方案采样到的样本集合不同，甚至多跑了某个域的高频简单文本，就无法区分“是看到了不同的数据”还是“仅仅改变了数据顺序与学习率退火的配合”。我们用 `data_seed=2026` 先抽好固定 block 集合、跑前断言所有条件的多重集 SHA-256 为同一哈希（`34585faa1fe9a88b...`），彻底封死采样差异。
15. **Q：任务 B 中发现的最大反直觉冲突是什么？你如何拆解定位的？**
    - 答：在平稳 `Uniform` 分布下，`Constant LR + EMA[800..1000]` 追回了 `WSD` **`88.1%`** 的 `Val_Target` 收益（及 `101.3%` 的 `Val_General` 收益）；但在 `Target-Last` 非平稳切换下，**`Constant LR` 反过来显著击败了 `WSD`（`2.50796` vs `2.58727`，pooled $t(2)=-10.088, p=0.0097$），且早期 `EMA[800..1000]` 反而恶化了 `Val_Target`**。参见 [`technical_report.md`](technical_report.md) 的三层排障与 Phase B2 验证结果。

---

## 二、现场改代码实战演练（5 道高频题速查做法）

1. **把 Multi-Head Attention (`H=6, H_kv=6`) 改成 GQA (`H=6, H_kv=2`)**：
   - `w_k`, `w_v` 输出维度改为 `n_kv_head * head_dim`（即 `2 * 64 = 128`）。
   - `k, v` reshape 为 `[B, T, n_kv_head, d_h].transpose(1, 2)`，施加 RoPE（`apply_rope` 仍对 `k` 生效）。
   - 若使用 `F.scaled_dot_product_attention(..., enable_gqa=True)`（PyTorch 2.5+ 原生支持，本机 2.7.1 可用）可直接传入；或者手动 `repeat_interleave(n_head // n_kv_head, dim=1)` 扩回 `H=6`（KV Cache 仍只需按 `n_kv_head=2` 存储，省 3 倍 KV 显存！）。
2. **把 Pre-Norm 改成 Post-Norm**：
   - `TransformerBlock.forward` 从 `x = x + attn(norm_attn(x))` 改为 `x = norm_attn(x + attn(x))`（MLP 同理），并观察深层初始化不稳或去掉末层 `norm_f`。
3. **按序列位置 `pos ∈ [0, T)` 拆开统计验证集 Loss `L(pos)`**：
   - 评估循环中将 `F.cross_entropy(..., reduction="none").view(B, T)` 按 `dim=0` 累加到 `pos_nll[T]` 上，最后除以总序列数，即可画出序列首部 vs 尾部 loss 曲线。
4. **在 `Target-Last` 切换点 `step=800` 清空 AdamW 二阶矩 `exp_avg_sq`（或同时清 `exp_avg`）**：
   - 在训练循环 `if step == 800:` 分支里遍历 `optimizer.state.values()` 执行 `state["exp_avg_sq"].zero_()`（注意保留或同步处理 `state["step"]`，避免 bias correction `1 - beta2^step` 失配，或直接重建 `optimizer` 并重新做短 warmup）。
5. **把 `WSD` 余弦退火改成线性退火（Linear Cooldown）**：
   - `nanolm/train.py::get_lr` 中把 `coeff = 0.5 * (1.0 + math.cos(math.pi * progress))` 改为 `coeff = 1.0 - progress`。
