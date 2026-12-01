# Day 1 练习单（完整参考答案版）：从 Token 到 Loss 的张量契约、算力账单与梯度手推

> **说明**：本文件保留完整推导结果与核算口径，作为后续脱离 AI 技术评审与代码复习的核心参考卡片。

---

## 固定符号约定 (`NanoLM-17M`)

- Batch size: $B$（显存核算时取 $B = 32$）
- Sequence length: $T = 256$
- Vocab size: $V = 8192$
- Hidden dim: $D = 384$
- Layers: $L = 8$
- Attention heads: $H = 6$，每头维度 $d_h = D / H = 64$
- SwiGLU 中间维度: $M = 1024$（无 bias，含 $W_{\text{gate}}, W_{\text{up}}, W_{\text{down}}$ 三个线性矩阵）
- 词嵌入与输出头权重共享（Weight Tying）：`tok_emb.weight` 与 `lm_head.weight` 指向同一块 `[V, D]` 存储。

---

## 一、前向传播每一步的张量形状（完整契约）

| 步骤 | 操作说明 | 输入张量形状 | 权重张量形状 | 输出张量形状与关键实现细节 |
|---|---|---|---|---|
| 0 | 序列构造 `x, y` | `chunk: int64[B, T+1]` | 无 | `x = chunk[:, :-1]`, `y = chunk[:, 1:]`，均为 `int64[B, T]` |
| 1 | `tok_emb(x)` 查表 | `x: int64[B, T]` | `W_emb: [V, D]` | `[B, T, D]`（`fp32` 主权重下为 `fp32`，`autocast` 内保持 `fp32` 或转为 `bf16`） |
| 2 | Pre-Attention `RMSNorm` | `[B, T, D]` | `gamma_1: [D]` | `[B, T, D]`（内部先转 `fp32` 求均方根 `rsqrt(mean(x^2)+eps)`，再转回 `x.dtype` 乘 `gamma_1`） |
| 3 | `W_q, W_k, W_v` 线性投影 | `[B, T, D]` | 各 `[D, D]` | `Q, K, V: [B, T, D]`（无 bias） |
| 4 | 多头拆分（Split Heads） | `Q, K, V: [B, T, D]` | 无 | 先 `.view(B, T, H, d_h)` 再 `.transpose(1, 2)` → **`[B, H, T, d_h]`**（绝不可直接 `.view(B, H, T, d_h)`，否则会把同一 token 的向量切碎跨时间错位！） |
| 5 | 施加 `RoPE` 旋转位置编码 | `Q, K: [B, H, T, d_h]` | `cos, sin: [T, d_h // 2]` | **只旋转 `Q` 和 `K`，不旋转 `V`**；在 `fp32` 下旋转后再转回原精度，输出 `[B, H, T, d_h]` |
| 6 | 注意力打分与缩放 | `Q, K: [B, H, T, d_h]` | 无 | `scores = (Q @ K^T) / sqrt(d_h)` → `[B, H, T, T]`（必须除以 `sqrt(d_h)=8`） |
| 7 | 因果 Mask + `Softmax` | `scores: [B, H, T, T]` | `causal_mask: bool[T, T]` | `probs: [B, H, T, T]`；上三角（`j > i`）填 `-inf`，训练态优先走 `F.scaled_dot_product_attention(..., is_causal=True)` |
| 8 | 加权聚合 `probs @ V` | `probs: [B, H, T, T]`, `V: [B, H, T, d_h]` | 无 | `[B, H, T, d_h]` |
| 9 | 多头合并 + `W_o` 投影 + 残差 | `[B, H, T, d_h]` | `W_o: [D, D]` | `.transpose(1, 2).contiguous().view(B, T, D)` → `W_o` 投影 `[B, T, D]` → `+ x`；必须 `.contiguous()` 因为 `transpose` 只改 stride 不重排内存，`view` 要求内存连续 |
| 10 | Pre-MLP `RMSNorm` | `[B, T, D]` | `gamma_2: [D]` | `[B, T, D]` |
| 11 | `SwiGLU` 门控与上投影 | `[B, T, D]` | `W_gate: [M, D]`, `W_up: [M, D]` | `silu(W_gate(x)) * W_up(x)` → **`[B, T, M]`** |
| 12 | `W_down` 下投影 + 残差 | `[B, T, M]` | `W_down: [D, M]` | `W_down(...) + x` → `[B, T, D]` |
| 13 | 经 `L=8` 层后 Final `RMSNorm` | `[B, T, D]` | `gamma_f: [D]` | `[B, T, D]` |
| 14 | `lm_head`（与 `W_emb` 绑定） | `[B, T, D]` | `W_emb: [V, D]` | `logits: [B, T, V]`（`F.linear(h, W_emb)` 等价于 `h @ W_emb.T`） |
| 15 | 交叉熵损失 `CrossEntropyLoss` | `logits: [B, T, V]`, `targets: [B, T]` | 无 | `logits.view(B*T, V)` 与 `targets.view(B*T)`；step 0 约等于 `ln(8192) ≈ 9.0109` |

---

## 二、参数量、FLOPs 与显存账单（精确核算）

| 核算项目 | 计算式 | 精确结果 |
|---|---|---|
| **1. Embedding 参数量**（含 Weight Tying） | $V \times D = 8192 \times 384$ | **`3,145,728`** (~3.15M) |
| **2. 单层 Attention 参数量** | $4 D^2 + D = 4 \times 384^2 + 384 = 589,824 + 384$ | **`590,208`** |
| **3. 单层 SwiGLU MLP 参数量** | $3 D M + D = 3 \times 384 \times 1024 + 384 = 1,179,648 + 384$ | **`1,180,032`** |
| **4. 全模型总参数量 $N_{\text{total}}$** | $3,145,728 + 8 \times (590,208 + 1,180,032) + 384$ | **`17,308,032`** (~17.31M) |
| **5. 非 Embedding 参数量 $N_{\text{non-emb}}$** | $N_{\text{total}} - 3,145,728$ | **`14,162,304`** (~14.16M) |
| **6. 前向计算量（FLOPs / token）** | 线性层：$2 \times [8(4D^2+3DM) + DV] = 28,311,552 + 6,291,456 = 34,603,008$<br>因果注意力（前缀平均长度 $T/2$）：$2 L \cdot (2 D \cdot \frac{T}{2}) = 2 L D T = 1,572,864$（若按稠密 $T^2$ 算为 $3,145,728$） | **`36.18 MFLOPs / tok`**（严格因果）<br>（稠密矩阵计法：`37.75 MFLOPs / tok`） |
| **7. 训练总算力估算（FLOPs / token）** | $\text{Fwd+Bwd} \approx 3 \times \text{Fwd} \approx 3 \times 36.18\text{M} = 108.53\text{M}$<br>对比 `6 * N_total` 经验公式：$6 \times 17,308,032 = 103.85\text{M}$ | **`108.5–113.3 MFLOPs / tok`**<br>（`6N` 略低估，因小 $D$ 下注意力 $O(T)$ 项与 `lm_head` 占比不可忽略） |
| **8. 权重 + 梯度 + AdamW 状态显存** | `fp32` 主权重 + `fp32` 梯度 + `fp32` $m_t$ + `fp32` $v_t$ = $16\text{ bytes/param} \times 17,308,032$ | **`276.9 MB`**（`264.1 MiB`） |
| **9. 单步前向激活显存估算**（`B=32, T=256, bf16`） | 1. `logits`（`[32,256,8192]` `bf16`/`fp32`）：`134.2 MB`（`fp32` 算 loss 为 `268.4 MB`）<br>2. 8 层 SwiGLU 中间态（`~3*B*T*M` `bf16`）：`~402.7 MB`<br>3. 8 层 Norm/QKV/投影输入（`~7*B*T*D` `bf16`）：`~352.3 MB` | **`~0.9–1.05 GB`**（含 SDPA 临时状态，总峰值远低于 `6.0 GB` 显存上限） |

---

## 三、四个核心机制手推题（标准推导）

1. **Cross-Entropy 对 Logits 的梯度**：
   $$L = -z_y + \log \sum_{j=1}^V e^{z_j}$$
   对任意 $i$ 求偏导：
   $$\frac{\partial L}{\partial z_i} = -\mathbb{I}[i=y] + \frac{e^{z_i}}{\sum_{j=1}^V e^{z_j}} = p_i - \mathbb{I}[i=y]$$
   当批内共有 $N$ 个 token 求平均时，除以 $N$ 即 $\frac{p_i - \mathbb{I}[i=y]}{N}$。计算 `logsumexp` 时减去 $m = \max_j z_j$，因为 $\log \sum_j e^{z_j} = m + \log \sum_j e^{z_j - m}$，可保证所有指数项都在 $(0, 1]$ 内，彻底防止 `exp` 上溢成 `inf` 以及全负大数下溢成 `0`（`log(0) = -inf`）。

2. **Attention 缩放因子 $\frac{1}{\sqrt{d_h}}$ 缺失的梯度后果**：
   - 若 $q_k, k_k \sim \mathcal{N}(0, 1)$ 独立，则点积 $\sum_{r=1}^{d_h} q_r k_r$ 的方差为 $d_h$。在 $d_h = 64$ 时标准差为 **$\sqrt{64} = 8$**（常见分数跨度 $\pm 15\sim 24$）。
   - 点积幅度过大时，$e^{s_j}$ 的比值呈指数爆炸，`softmax` 概率向量 $p$ 迅速饱和为近似 one-hot（某个位置 $p_{j^*} \approx 1$，其余 $\approx 0$）。
   - Softmax 的雅可比矩阵为 $J = \text{diag}(p) - p p^T$。当 $p \to e_{j^*}$ 时，$J \to 0$，于是回传到 `scores = Q K^T` 的梯度 $\frac{\partial L}{\partial s} = J \frac{\partial L}{\partial p} \approx 0$，**导致 $Q, K$ 权重在 step 0 梯度几乎消失**；而输出为 $O = P V$，**$\frac{\partial L}{\partial V} = P^T \frac{\partial L}{\partial O}$ 并不经过 $J$**，哪怕 $P$ 是 one-hot，$V$ 依然能收到正常的非零梯度。

3. **RMSNorm 反向传播中的坐标耦合**：
   令 $r = \text{rms}(x) = \left(\frac{1}{D}\sum_{j=1}^D x_j^2 + \epsilon\right)^{1/2}$，$\hat{x}_i = \frac{x_i}{r}$，$y_i = \gamma_i \hat{x}_i$。
   因为每个 $x_i$ 既通过分子进入 $\hat{x}_i$，又通过分母 $r$ 影响**所有**坐标 $j=1\dots D$ 的 $\hat{x}_j$，由链式法则（令 $g_j = \frac{\partial L}{\partial y_j} \gamma_j = \frac{\partial L}{\partial \hat{x}_j}$）：
   $$\frac{\partial r^{-1}}{\partial x_i} = -\frac{1}{D} r^{-3} x_i$$
   $$\frac{\partial L}{\partial x_i} = \frac{g_i}{r} + \sum_{j=1}^D g_j x_j \left(-\frac{1}{D} r^{-3} x_i\right) = \frac{1}{r}\left(g_i - \frac{1}{D}\left(\sum_{j=1}^D g_j \hat{x}_j\right)\hat{x}_i\right)$$
   该第二项正是减去沿单位方向 $\hat{x}$ 的投影分量，在 `nanolm/manual_backward.py` 中对应 `inv_rms * (d_x_norm - x_norm * mean(d_x_norm * x_norm))`。

4. **AdamW 的偏差修正与 1D 参数豁免**：
   - 在 $t=1$ 且 $m_0 = 0, v_0 = 0$ 时，$m_1 = (1-\beta_1) g_1$，$v_1 = (1-\beta_2) g_1^2$。若不做偏差修正，$\frac{m_1}{\sqrt{v_1}} = \frac{1-\beta_1}{\sqrt{1-\beta_2}} \operatorname{sign}(g_1) = \frac{0.1}{\sqrt{0.001}} \approx 3.16$ 倍于正确归一化方向（若不修正反而在不同 $\beta$ 下比例失真，而修正后 $\frac{\hat{m}_1}{\sqrt{\hat{v}_1}} = \operatorname{sign}(g_1)$ 精准回到单位步长；且在极小 $\beta$ 或前期动量估计中 $m_t, v_t$ 本身都被系统性地向 0 收缩）。
   - `RMSNorm` 的 `gamma` 与 `bias` 等 1D 参数直接控制激活尺度（而非矩阵线性子空间方向），对它们施加 `weight_decay` 会把缩放因子往 0 拽、压低表达动态范围且容易破坏归一化稳定点，因此实践中将 `ndim >= 2` 矩阵归入衰减组、`ndim < 2` 归入零衰减组（同时注意去重 tied 权重）。
