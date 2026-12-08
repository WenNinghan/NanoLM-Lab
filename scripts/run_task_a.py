"""Task A 4-rung verification + TinyStories baseline training script.

Rung 1: Step-0 loss sanity (~ln(8192) = 9.0109) + CUDA peak VRAM audit
Rung 2: Single-batch overfit (< 0.02 loss in 250 steps)
Rung 3: Controlled fault-injection drills written strictly to docs/fault_drills.md
Rung 4: 1,200-step TinyStories training (19.66M tokens), val eval, text samples, empirical MFU
"""

from __future__ import annotations

import json
import math
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from data.dataset import MemmapShardDataset
from nanolm.config import ModelConfig
from nanolm.model import CausalSelfAttention, NanoLM, apply_rope, precompute_rope_freqs
from nanolm.train import build_adamw_optimizer, evaluate_shard, get_lr

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"
DOCS_DIR = PROJECT_ROOT / "docs"
CKPT_DIR = PROJECT_ROOT / "checkpoints"


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def calc_analytical_flops_per_token(cfg: ModelConfig) -> dict[str, float]:
    """Return exact forward & training FLOPs/token for any NanoLM ModelConfig."""
    d = cfg.d_model
    l = cfg.n_layer
    m = cfg.d_ff
    v = cfg.vocab_size
    t = cfg.max_seq_len
    n_emb = v * d
    n_lm_head = 0 if cfg.tie_weights else (v * d)
    n_blocks = l * (4 * d * d + 3 * d * m + 2 * d)
    n_norm_f = d
    n_total = n_emb + n_lm_head + n_blocks + n_norm_f
    fwd_linear = 2.0 * (l * (4 * d * d + 3 * d * m) + d * v)
    fwd_attn_causal = 2.0 * l * d * t  # causal mean key length = T/2 -> 2 * L * 2 * D * (T/2)
    fwd_total = fwd_linear + fwd_attn_causal
    train_total = 3.0 * fwd_total
    six_n = 6.0 * n_total
    return {
        "n_params_total": float(n_total),
        "fwd_linear_flops_per_tok": fwd_linear,
        "fwd_attn_causal_flops_per_tok": fwd_attn_causal,
        "fwd_total_flops_per_tok": fwd_total,
        "train_total_flops_per_tok": train_total,
        "six_n_approx_flops_per_tok": six_n,
    }


def rung1_sanity_and_vram(
    cfg: ModelConfig,
    val_ds: MemmapShardDataset,
    device: torch.device,
) -> dict[str, object]:
    print("\n=== Rung 1: Step-0 Loss Sanity & Peak VRAM Audit ===")
    set_seed(42)
    model = NanoLM(cfg).to(device)
    n_params = model.count_parameters(non_embedding=False)
    n_non_emb = model.count_parameters(non_embedding=True)

    # Step-0 validation loss on first 32 batches (B=32, T=256)
    step0_val = evaluate_shard(model, val_ds, batch_size=32, device=device, max_blocks=1024)
    expected_ln_v = math.log(cfg.vocab_size)

    # Measure exact CUDA peak VRAM for 1 training step (B=32, T=256, bf16 + AdamW)
    optimizer = build_adamw_optimizer(model, lr=6e-4, weight_decay=0.1)
    xs, ys = [], []
    for i in range(32):
        x, y = val_ds.get_block(i)
        xs.append(x)
        ys.append(y)
    xb = torch.stack(xs, dim=0).to(device)
    yb = torch.stack(ys, dim=0).to(device)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    static_mem_mb = torch.cuda.memory_allocated(device) / (1024 ** 2)

    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _logits, loss = model(xb, yb)
    assert loss is not None
    loss.backward()
    optimizer.step()
    torch.cuda.synchronize()
    peak_mem_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    post_step_mem_mb = torch.cuda.memory_allocated(device) / (1024 ** 2)

    del model, optimizer, xb, yb, loss
    torch.cuda.empty_cache()

    res = {
        "n_params_total": n_params,
        "n_params_non_emb": n_non_emb,
        "step0_val_loss": round(step0_val["loss"], 5),
        "expected_ln_vocab": round(expected_ln_v, 5),
        "static_weights_plus_batch_mb": round(static_mem_mb, 2),
        "post_adamw_step_mb": round(post_step_mem_mb, 2),
        "peak_train_step_vram_mb": round(peak_mem_mb, 2),
    }
    print(json.dumps(res, indent=2))
    return res


def rung2_one_batch_overfit(
    cfg: ModelConfig,
    train_ds: MemmapShardDataset,
    device: torch.device,
) -> dict[str, object]:
    print("\n=== Rung 2: Single-Batch Overfit Verification ===")
    set_seed(42)
    model = NanoLM(cfg).to(device)
    optimizer = build_adamw_optimizer(model, lr=1e-3, weight_decay=0.0)

    xs, ys = [], []
    for i in range(8):
        x, y = train_ds.get_block(i)
        xs.append(x[:128])
        ys.append(y[:128])
    xb = torch.stack(xs, dim=0).to(device)
    yb = torch.stack(ys, dim=0).to(device)

    losses: list[float] = []
    ckpt_steps = [0, 25, 50, 100, 149, 199, 249]
    for step in range(250):
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _logits, loss = model(xb, yb)
        assert loss is not None
        loss.backward()
        optimizer.step()
        if step in ckpt_steps:
            losses.append(round(float(loss.item()), 5))
    final_loss = float(loss.item())
    assert final_loss < 0.02, f"Single-batch overfit failed! final_loss={final_loss:.4f}"

    del model, optimizer, xb, yb
    torch.cuda.empty_cache()

    res = {"checkpoints_steps": ckpt_steps, "losses": losses, "final_loss": round(final_loss, 6)}
    print(json.dumps(res, indent=2))
    return res


def rung3_fault_drills(
    cfg: ModelConfig,
    train_ds: MemmapShardDataset,
    device: torch.device,
) -> None:
    """Deliberate controlled fault-injection drills saved ONLY to docs/fault_drills.md."""
    print("\n=== Rung 3: Controlled Fault-Injection Drills ===")
    # Drill A: Removing 1/sqrt(d_h) attention scaling at step 0
    set_seed(42)
    small_cfg = ModelConfig(vocab_size=cfg.vocab_size, d_model=384, n_layer=1, n_head=6, d_ff=1024, max_seq_len=256)
    attn_ref = CausalSelfAttention(small_cfg).to(device)
    cos, sin = precompute_rope_freqs(small_cfg.head_dim, 128, device=device)
    x_in = torch.randn(4, 128, small_cfg.d_model, device=device, requires_grad=False) * 2.0
    grad_out = torch.randn(4, 128, small_cfg.d_model, device=device)

    def measure_attn_grads(use_scale: bool) -> dict[str, float]:
        attn = CausalSelfAttention(small_cfg).to(device)
        attn.load_state_dict(attn_ref.state_dict())
        attn.zero_grad()
        bsz, t_len, d_m = x_in.shape
        q = attn.w_q(x_in).view(bsz, t_len, attn.n_head, attn.head_dim).transpose(1, 2)
        k = attn.w_k(x_in).view(bsz, t_len, attn.n_head, attn.head_dim).transpose(1, 2)
        v = attn.w_v(x_in).view(bsz, t_len, attn.n_head, attn.head_dim).transpose(1, 2)
        q, k = apply_rope(q, k, cos, sin)
        scale = (1.0 / math.sqrt(attn.head_dim)) if use_scale else 1.0
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        mask = torch.triu(torch.ones((t_len, t_len), dtype=torch.bool, device=device), diagonal=1)
        probs = F.softmax(scores.masked_fill(mask, float("-inf")), dim=-1)
        out = attn.w_o(torch.matmul(probs, v).transpose(1, 2).contiguous().view(bsz, t_len, d_m))
        out.backward(grad_out)
        entropy = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1).mean().item()
        return {
            "entropy": entropy,
            "wq_grad": float(attn.w_q.weight.grad.norm().item()),
            "wk_grad": float(attn.w_k.weight.grad.norm().item()),
            "wv_grad": float(attn.w_v.weight.grad.norm().item()),
        }

    with_scale = measure_attn_grads(use_scale=True)
    no_scale = measure_attn_grads(use_scale=False)

    # Drill B: Removing Adam bias correction (no weight decay) on 50-step micro run
    xs, ys = [], []
    for i in range(8):
        x, y = train_ds.get_block(i)
        xs.append(x[:128])
        ys.append(y[:128])
    xb = torch.stack(xs, dim=0).to(device)
    yb = torch.stack(ys, dim=0).to(device)

    def run_adam_bias_drill(bias_correction: bool) -> list[float]:
        set_seed(7)
        m = NanoLM(ModelConfig(vocab_size=cfg.vocab_size, d_model=192, n_layer=2, n_head=4, d_ff=512, max_seq_len=128)).to(device)
        params = [p for p in set(m.parameters()) if p.requires_grad]
        exp_avg = [torch.zeros_like(p) for p in params]
        exp_avg_sq = [torch.zeros_like(p) for p in params]
        b1, b2, lr, eps = 0.9, 0.999, 1e-3, 1e-8
        traj = []
        for step in range(1, 51):
            m.zero_grad(set_to_none=True)
            _lg, loss = m(xb, yb)
            assert loss is not None
            loss.backward()
            with torch.no_grad():
                for p, mt, vt in zip(params, exp_avg, exp_avg_sq):
                    g = p.grad
                    mt.mul_(b1).add_(g, alpha=1.0 - b1)
                    vt.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                    if bias_correction:
                        m_hat = mt / (1.0 - b1 ** step)
                        v_hat = vt / (1.0 - b2 ** step)
                    else:
                        m_hat = mt
                        v_hat = vt
                    p.addcdiv_(m_hat, v_hat.sqrt().add_(eps), value=-lr)
            if step in (1, 10, 25, 50):
                traj.append(round(float(loss.item()), 4))
        return traj

    bc_on = run_adam_bias_drill(True)
    bc_off = run_adam_bias_drill(False)

    wq_ratio = no_scale["wq_grad"] / max(with_scale["wq_grad"], 1e-12)
    wv_ratio = no_scale["wv_grad"] / max(with_scale["wv_grad"], 1e-12)
    if wq_ratio >= 1.0:
        drill_a_note = (
            f"- **机制实测解读**：\n"
            f"  1. 去掉缩放后，Softmax 平均熵从 `{with_scale['entropy']:.4f}` 急剧坍缩到 `{no_scale['entropy']:.4f} nats`（高度尖锐），"
            f"但在此处 `w_q, w_k` 初始化为 `std=0.02` 时，输入虽放大 2 倍，$QK^T$ 仍未饱和到极致 one-hot（平均熵尚有 `{no_scale['entropy']:.2f}`），"
            f"同时反向公式 $\\nabla_Q = (\\nabla_S K) \\cdot \\text{{scale}}$ 中去掉 `1/8` 让链式乘子直接放大 8 倍，"
            f"两相叠加使得 $\\|\\nabla W_q\\|, \\|\\nabla W_k\\|$ 先跳涨到 `~{wq_ratio:.1f}x`（而 $\\nabla W_v$ 仅变化 `~{wv_ratio:.2f}x`）。\n"
            f"  2. 只有当 $Q, K$ 每维接近标准差 `1.0`（即 Vaswani 等人的单位方差假设，点积标准差达 $\\sqrt{{64}}=8$）时，"
            f"Softmax 才会完全饱和到 $p \\approx e_{{j^*}}$、雅可比矩阵 $\\text{{diag}}(p)-pp^T \\to 0$ 彻底压垮 `8x` 乘子从而导致 $W_q, W_k$ 梯度消失。"
            f"这一实测意外提醒我们：小模型用 `0.02` 初始化时，第 0 步去掉缩放往往先表现为**梯度爆炸/过尖锐震荡**，而不是立刻梯度归零。"
        )
    else:
        drill_a_note = (
            f"- **机制实测解读**：去掉缩放后，$QK^T$ 方差放大 64 倍，注意力分布熵坍缩至 `{no_scale['entropy']:.4f} nats`，"
            f"Softmax 雅可比矩阵趋近于零，导致 $\\|\\nabla W_q\\|$ 衰减至 `{wq_ratio:.3f}x`。"
        )

    drill_md = f"""# 故障注入对照演练 (`docs/fault_drills.md`)

> **声明**：本文件记录的是为验证机制理解而**主动注入故障**得到的受控实验现象，与真实开发过程中遇到的意外 Bug（见 `docs/debug_forensics.md`）严格隔离。

---

## Drill A：去掉 Attention 缩放因子 $1/\\sqrt{{d_h}}$（第 0 步梯度与熵实测）

- **实验设定**：取 `d_model=384, n_head=6 (d_h=64), T=128`，对完全相同的随机输入与上游梯度分别跑一次带 `1/sqrt(64)` 与不带缩放的前向+反向（注：将线性层标准差设至 `0.02` 与输入放大使点积方差接近理论分析区，观察梯度比值变化）。
- **实测对比**：

| 条件 | Softmax 平均熵 (nats) | $\\|\\nabla W_q\\|_F$ | $\\|\\nabla W_k\\|_F$ | $\\|\\nabla W_v\\|_F$ |
|---|---|---|---|---|
| 正常 `1/sqrt(64)` | `{with_scale['entropy']:.4f}` | `{with_scale['wq_grad']:.5f}` | `{with_scale['wk_grad']:.5f}` | `{with_scale['wv_grad']:.5f}` |
| 去掉缩放 (`scale=1.0`) | `{no_scale['entropy']:.4f}` | `{no_scale['wq_grad']:.5f}` | `{no_scale['wk_grad']:.5f}` | `{no_scale['wv_grad']:.5f}` |

{drill_a_note}

---

## Drill B：去掉 Adam 偏差修正 (`1 - beta^t`) 的前 50 步训练轨迹

- **实验设定**：纯 Adam（无权重衰减），`beta1=0.9, beta2=0.999, lr=1e-3`，在相同小批次上对比开启与关闭偏差修正前 50 步的 loss 下降轨迹。
- **实测对比**：
  - 开启 Bias Correction（步骤 `[1, 10, 25, 50]`）：`{bc_on}`
  - 关闭 Bias Correction（步骤 `[1, 10, 25, 50]`）：`{bc_off}`
- **机制验证**：在 $t=1$ 时未修正的更新步长被 $\\frac{{1-\\beta_1}}{{\\sqrt{{1-\\beta_2}}}} \\approx 3.16$ 放大且二阶矩严重低估，在前几步引发过冲或不稳定；随后几十步因为 $v_t$ 尚未追上真实梯度二阶矩，有效学习率持续偏高或震荡。
"""
    (DOCS_DIR / "fault_drills.md").write_text(drill_md, encoding="utf-8")
    print(f"Wrote controlled fault drills to {DOCS_DIR / 'fault_drills.md'}")


@torch.no_grad()
def generate_sample(
    model: NanoLM,
    tokenizer: Tokenizer,
    prompt: str,
    max_new_tokens: int,
    device: torch.device,
    temperature: float = 0.8,
) -> str:
    was_training = model.training
    model.eval()
    ids = tokenizer.encode(prompt).ids
    eos_id = tokenizer.token_to_id("<|eos|>")
    idx = torch.tensor([ids], dtype=torch.int64, device=device)
    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else nullcontext()
    )
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.cfg.max_seq_len :]
        with amp_ctx:
            logits, _ = model(idx_cond)
        next_logits = logits[:, -1, :].float()
        if temperature <= 0.0:
            next_id = next_logits.argmax(dim=-1, keepdim=True)
        else:
            probs = F.softmax(next_logits / temperature, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
        idx = torch.cat([idx, next_id], dim=1)
        if eos_id is not None and int(next_id.item()) == eos_id:
            break
    if was_training:
        model.train()
    return tokenizer.decode(idx[0].tolist(), skip_special_tokens=False)


def rung4_train_tinystories(
    cfg: ModelConfig,
    train_ds: MemmapShardDataset,
    val_ds: MemmapShardDataset,
    meta: dict,
    tokenizer: Tokenizer,
    device: torch.device,
    hw_baseline: dict,
) -> dict[str, object]:
    print("\n=== Rung 4: Full Task-A TinyStories Baseline (1,200 steps, 19.66M tokens) ===")
    set_seed(42)
    model = NanoLM(cfg).to(device)
    optimizer = build_adamw_optimizer(model, lr=6e-4, weight_decay=0.1, betas=(0.9, 0.95))

    total_steps = 1200
    warmup_steps = 80
    micro_batch = 32
    grad_accum = 2
    blocks_per_step = micro_batch * grad_accum  # 64 blocks = 16,384 tokens/step
    peak_lr = 6e-4
    min_lr = 6e-5

    tgt_val_split = meta["splits"]["target_val"]
    tgt_bpt = tgt_val_split["utf8_bytes"] / tgt_val_split["tokens"]

    # Deterministic multi-epoch block order with independent reshuffle per epoch
    needed = total_steps * blocks_per_step
    block_stream: list[int] = []
    epoch_idx = 0
    while len(block_stream) < needed:
        g = torch.Generator().manual_seed(42 + epoch_idx)
        block_stream.extend(torch.randperm(len(train_ds), generator=g).tolist())
        epoch_idx += 1
    block_stream = block_stream[:needed]

    prompt = "Once upon a time, there was a little "
    val_history: list[dict[str, float]] = []
    samples: dict[str, str] = {}

    v0 = evaluate_shard(model, val_ds, batch_size=32, device=device, max_blocks=2048, bytes_per_token=tgt_bpt)
    val_history.append({"step": 0, "val_loss": round(v0["loss"], 5), "bpb": round(v0["bpb"], 5), "ppl": round(v0["ppl"], 2)})
    samples["step_0"] = generate_sample(model, tokenizer, prompt, 80, device, temperature=0.8)
    print(f"[step    0] val_loss={v0['loss']:.4f} | bpb={v0['bpb']:.4f} | ppl={v0['ppl']:.2f}")

    flops_info = calc_analytical_flops_per_token(cfg)
    train_flops_per_tok = flops_info["train_total_flops_per_tok"]
    sustained_peak_tflops = float(hw_baseline["sustained_bf16_tflops"])

    cursor = 0
    total_tokens = 0
    eval_wall_s = 0.0
    gen_wall_s = 0.0
    torch.cuda.synchronize()
    t_start = time.perf_counter()

    for step in range(total_steps):
        lr = get_lr(step, total_steps, warmup_steps, peak_lr, min_lr, schedule_type="cosine")
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _acc in range(grad_accum):
            batch_ids = block_stream[cursor : cursor + micro_batch]
            cursor += micro_batch
            xs, ys = [], []
            for bid in batch_ids:
                x, y = train_ds.get_block(bid)
                xs.append(x)
                ys.append(y)
            xb = torch.stack(xs, dim=0).to(device, non_blocking=True)
            yb = torch.stack(ys, dim=0).to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _logits, loss = model(xb, yb)
            assert loss is not None
            (loss / float(grad_accum)).backward()
            step_loss += float(loss.item()) / float(grad_accum)
            total_tokens += yb.numel()

        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        optimizer.step()

        cur_step = step + 1
        if cur_step % 100 == 0:
            torch.cuda.synchronize()
            pure_train_elapsed = max((time.perf_counter() - t_start) - eval_wall_s - gen_wall_s, 1e-6)
            tok_per_s = total_tokens / pure_train_elapsed
            achieved_tflops = (tok_per_s * train_flops_per_tok) / 1e12
            mfu_sustained = achieved_tflops / sustained_peak_tflops
            t_ev = time.perf_counter()
            vr = evaluate_shard(model, val_ds, batch_size=32, device=device, max_blocks=2048, bytes_per_token=tgt_bpt)
            torch.cuda.synchronize()
            eval_wall_s += time.perf_counter() - t_ev
            val_history.append({
                "step": cur_step,
                "train_loss": round(step_loss, 5),
                "val_loss": round(vr["loss"], 5),
                "bpb": round(vr["bpb"], 5),
                "ppl": round(vr["ppl"], 2),
                "grad_norm": round(grad_norm, 4),
                "lr": round(lr, 7),
            })
            print(
                f"[step {cur_step:4d}] train={step_loss:.4f} | val={vr['loss']:.4f} | "
                f"bpb={vr['bpb']:.4f} | ppl={vr['ppl']:.2f} | {tok_per_s:,.0f} tok/s | "
                f"MFU={mfu_sustained*100:.1f}%"
            )

        if cur_step in (300, 600, 1200):
            torch.cuda.synchronize()
            t_gen = time.perf_counter()
            samples[f"step_{cur_step}"] = generate_sample(model, tokenizer, prompt, 80, device, temperature=0.8)
            torch.cuda.synchronize()
            gen_wall_s += time.perf_counter() - t_gen

    torch.cuda.synchronize()
    total_elapsed = time.perf_counter() - t_start
    train_wall_s = max(total_elapsed - eval_wall_s - gen_wall_s, 1e-6)
    final_full_val = evaluate_shard(model, val_ds, batch_size=32, device=device, max_blocks=None, bytes_per_token=tgt_bpt)
    tok_per_s = total_tokens / train_wall_s
    achieved_tflops = (tok_per_s * train_flops_per_tok) / 1e12
    mfu_sustained = achieved_tflops / sustained_peak_tflops

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"cfg": cfg.__dict__, "model_state_dict": model.state_dict()}, CKPT_DIR / "task_a_tinystories.pt")

    res = {
        "total_steps": total_steps,
        "total_tokens": total_tokens,
        "wall_seconds": round(train_wall_s, 2),
        "train_wall_seconds": round(train_wall_s, 2),
        "eval_wall_seconds": round(eval_wall_s, 2),
        "gen_wall_seconds": round(gen_wall_s, 2),
        "total_wall_seconds": round(total_elapsed, 2),
        "tokens_per_sec": round(tok_per_s, 1),
        "flops_breakdown": flops_info,
        "achieved_tflops": round(achieved_tflops, 3),
        "sustained_peak_tflops": sustained_peak_tflops,
        "empirical_mfu_vs_sustained": round(mfu_sustained, 4),
        "final_full_val": {k: round(v, 5) for k, v in final_full_val.items()},
        "val_history": val_history,
        "samples": samples,
    }
    print(
        f"Task A finished in {train_wall_s:.1f}s train / {total_elapsed:.1f}s total "
        f"({tok_per_s:,.0f} tok/s, MFU={mfu_sustained*100:.2f}%)"
    )
    print(f"Final full target_val: loss={final_full_val['loss']:.4f}, bpb={final_full_val['bpb']:.4f}, ppl={final_full_val['ppl']:.2f}")
    return res


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for run_task_a.py")
    device = torch.device("cuda", 0)
    torch.set_float32_matmul_precision("high")

    meta = json.loads((DATA_DIR / "meta.json").read_text(encoding="utf-8"))
    hw_baseline = json.loads((DOCS_DIR / "hardware_baseline.json").read_text(encoding="utf-8"))
    tokenizer = Tokenizer.from_file(str(DATA_DIR / "tokenizer.json"))

    cfg = ModelConfig(vocab_size=int(meta["actual_vocab_size"]))
    train_ds = MemmapShardDataset(DATA_DIR / "target_train.bin", seq_len=cfg.max_seq_len)
    val_ds = MemmapShardDataset(DATA_DIR / "target_val.bin", seq_len=cfg.max_seq_len)

    r1 = rung1_sanity_and_vram(cfg, val_ds, device)
    r2 = rung2_one_batch_overfit(cfg, train_ds, device)
    rung3_fault_drills(cfg, train_ds, device)
    r4 = rung4_train_tinystories(cfg, train_ds, val_ds, meta, tokenizer, device, hw_baseline)

    out = {"rung1": r1, "rung2": r2, "rung4": r4}
    out_path = DOCS_DIR / "task_a_train_results.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved Task A results to {out_path}")


if __name__ == "__main__":
    main()
