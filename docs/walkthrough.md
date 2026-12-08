# 从零理解 NanoLM-17M 全链路架构与系统原理 (`docs/walkthrough.md`)

> 本文档按执行流串起本仓库全部核心代码，逐段对应到可运行的符号与张量形状。

---

## 1. 数据流与词表：`data/prepare_data.py` & `data/dataset.py`

1. **为什么不用 GPT-2 的 `50,257` 词表而自己训 `V = 8192`？**
   - 当隐藏维度 `D = 384` 时，`50,257 × 384 = 19.3M` 参数光词表就会吃掉小模型大部分参数，同时 `[B=32, T=256, 50257]` 的 `logits` 在 `fp32` 交叉熵下需要 `~1.65 GB` 额外激活显存。
   - 在 50% FineWeb-Edu + 50% TinyStories 上训练 `ByteLevel BPE (V=8192)`（保留 `<|bos|>=0, <|eos|>=1, <|pad|>=2`），嵌入层只占 `3,145,728` 参数（全模型的 `18.2%`），其余 `81.8%`（`14,162,304` 参数）集中在 Transformer 主干。
2. **序列切块与 Next-Token Shift（`MemmapShardDataset`）**：
   - 语料以 `uint16` 扁平存储（每篇文档末尾接 `<|eos|>=1`）。
   - 第 `i` 个块切取 `[i*T, i*T + T + 1)` 的 `T+1` 个 token：`x = chunk[:-1]`、`y = chunk[1:]`。这样相邻块的所有被预测标签 `y` 严格覆盖流中每个 token 恰好一次，无重叠无遗漏。
3. **跨条件严格多重集不变量（`ExactMultisetSchedule`）**：
   - 第 1 步仅用 `data_seed=2026` 抽取固定 `51,200` 个通用块和 `12,800` 个目标块。
   - 第 2 步才按 `mode ∈ {uniform, target_last, target_first, target_blend}` 重排块顺序，保证所有实验组训练的 token 多重集 SHA-256 指纹完全一致（`34585faa1fe9a88b...`）。

---

## 2. 模型前向链路：`nanolm/model.py`（总计约 410 行）

### 2.1 Embedding 与权重绑定 (`NanoLM.__init__` & `forward`)
- `self.tok_emb(idx)` 将 `int64[B, T]` 查表映射为 `[B, T, D]`（`D=384`）。
- 残差投影矩阵 `w_o` 与 `w_down` 在 `_init_weights` 中按 `0.02 / sqrt(2 * n_layer)` 初始化，防止 `L=8` 层残差累加导致激活方差随深度线性膨胀。
- 初始化完成后执行 `self.lm_head.weight = self.tok_emb.weight`，确保共享同一底层内存（`data_ptr()` 相同）。

### 2.2 Pre-RMSNorm (`RMSNorm`)
- 公式：$\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{D}\sum x_j^2 + \epsilon}} \odot \gamma$（$\epsilon = 10^{-6}$）。
- 实现中先转 `x.float()` 计算 `rsqrt` 再转回 `x.dtype` 乘 `weight.to(x.dtype)`，兼顾 `bf16` 速度与方差归约数值稳定性。

### 2.3 RoPE 与 `Q/K/V` 投影 (`precompute_rope_freqs`, `apply_rope`, `CausalSelfAttention`)
- **多头拆分契约**：`self.w_q(x)` 输出 `[B, T, D]` 后，**必须**先 `.view(B, T, H, d_h)` 再 `.transpose(1, 2)` 得到 `[B, H, T, d_h]`（`H=6, d_h=64`）。若直接 `.view(B, H, T, d_h)`，会把每个 token 的隐向量沿时间维错位切碎。
- **RoPE 旋转**：预计算 $\theta_i = 10000^{-2i/d_h}$ 对应的 `[max_seq_len, d_h // 2]` 余弦正弦表。`apply_rope` 把特征对 `(x1, x2)` 在 `fp32` 下旋转角度 `m * theta_i`：**只旋转 `Q` 和 `K`，不旋转 `V`**。由此内积 $\langle R_m q, R_n k \rangle$ 仅依赖相对距离 $(m - n)$。
- **注意力与缩放**：训练路径走 `F.scaled_dot_product_attention(q, k, v, is_causal=True)`（等价于先算 $QK^T / \sqrt{d_h}$，对未来位置填 $-\infty$ 后做 softmax 再乘 $V$）。多头输出需 `.transpose(1, 2).contiguous().view(B, T, D)` 再过 `w_o`。

### 2.4 SwiGLU 前馈网络 (`SwiGLU`)
- 无 bias 三矩阵：$\text{SwiGLU}(x) = W_{\text{down}}(\text{SiLU}(W_{\text{gate}} x) \odot W_{\text{up}} x)$，中间维度 $M = 1024 \approx \frac{8}{3} D$，使 3 矩阵参数量 $3DM$ 与传统 2 矩阵 $2 \cdot D \cdot 4D$ 近似持平，同时引入平滑门控。

### 2.5 Logits → CrossEntropy (`NanoLM.forward`)
- 经 8 层 `TransformerBlock` 与末层 `norm_f` 后，复用 `lm_head`（权重即 `tok_emb.weight`）投影成 `logits: [B, T, V]`。
- `F.cross_entropy(logits.reshape(-1, V), targets.reshape(-1))` 在一个前向里并行计算全部 `B * T` 个位置的 next-token 对数似然损失。

---

## 3. 不用 Autograd 的手写反向传播：`nanolm/manual_backward.py`

1. **`cross_entropy_fwd_bwd`**：利用减去行最大值的稳定 LogSumExp 求概率 `probs`，梯度直接是 `(probs - one_hot(targets)) / N`。
2. **`rmsnorm_fwd_bwd`**：$\nabla_x$ 不仅有直接缩放项 `inv_rms * d_x_norm`，还必须减去通过分母 $\text{rms}(x)$ 耦合全维度的投影项 `-inv_rms * x_norm * mean(d_x_norm * x_norm)`。
3. **`linear_fwd_bwd`**：`out = x @ W.T` 对应 `d_x = d_out @ W` 与 `d_W = d_out_2d.T @ x_2d`。
4. **`attention_head_fwd_bwd`**：先按 $O=PV$ 回传得到 `d_probs` 与 `d_V`，再过 Softmax 雅可比 `d_scores = probs * (d_probs - sum(d_probs * probs))`（上三角置零），最后线性回传得 `d_Q, d_K`（记得乘缩放因子 $1/\sqrt{d_h}$）。

---

## 4. 优化器、混合精度与 KV Cache 系统路径

1. **AdamW 参数分组 (`nanolm/train.py::build_adamw_optimizer`)**：
   - 先用 `p.data_ptr()` 去重（防止绑定权重被加入优化器两次导致双倍更新与显存翻倍）。
   - `ndim >= 2` 权重矩阵施加强解耦权重衰减 `wd=0.1`；`ndim < 2`（`RMSNorm.weight`）`wd=0.0`。
   - 训练使用 `bf16` 自动混合精度前向/反向 + `fp32` 主权重与 AdamW 一/二阶矩（$4 + 4 + 4 + 4 = 16\text{ bytes/param}$）。
2. **Eager KV Cache 与静态 CUDA Graph 解码 (`KVCache`, `CausalSelfAttention`)**：
   - **Eager 坑点避让**：单步解码 `T_q = 1` 而历史缓存长度为 `start_pos + 1` 时，`F.scaled_dot_product_attention(..., is_causal=True)` 会按左上角对齐把 `q[0]` 误遮蔽到只看 `k[0]`！必须显式传 `is_causal=False`（当 `T_q==1`）或构造 `q_pos >= k_pos` 掩码（当 `T_q > 1, start_pos > 0`）。
   - **CUDA Graph 静态化**：不能使用动态切片 `[:end_pos]`，必须用预分配的固定缓冲 + `index_copy_(2, cache_pos_tensor, k)` 原地写入，并用预注册的 `pos_arange <= cache_pos_tensor` 生成静态 `[max_seq_len]` 掩码，配合 `torch.cuda.CUDAGraph` 消去 `~7.5 ms` CPU/WDDM kernel 启动墙。
