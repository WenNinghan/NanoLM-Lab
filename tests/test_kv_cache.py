"""Day 3 verification tests for Eager KVCache and Static CUDA Graph decode."""

from __future__ import annotations

import pytest
import torch

from nanolm.config import ModelConfig
from nanolm.model import KVCache, NanoLM


def test_kv_cache_matches_full_recomputation() -> None:
    torch.manual_seed(7)
    cfg = ModelConfig(vocab_size=256, d_model=64, n_layer=3, n_head=4, d_ff=128, max_seq_len=64)
    model = NanoLM(cfg).eval()

    prompt = torch.randint(0, cfg.vocab_size, (2, 16), dtype=torch.int64)
    steps = 24

    # 1. Ground truth: full recomputation at every step
    seq_full = prompt.clone()
    logits_full_list = []
    with torch.no_grad():
        logits_0, _ = model(seq_full)
        logits_full_list.append(logits_0[:, -1, :])
        next_tok = logits_0[:, -1, :].argmax(dim=-1, keepdim=True)
        seq_full = torch.cat([seq_full, next_tok], dim=1)
        for _ in range(steps - 1):
            logits_t, _ = model(seq_full)
            logits_full_list.append(logits_t[:, -1, :])
            next_tok = logits_t[:, -1, :].argmax(dim=-1, keepdim=True)
            seq_full = torch.cat([seq_full, next_tok], dim=1)

    # 2. Eager KVCache prefill + step-by-step decode
    cache = KVCache(
        max_batch=2,
        n_layer=cfg.n_layer,
        n_head=cfg.n_head,
        max_seq_len=cfg.max_seq_len,
        head_dim=cfg.head_dim,
        dtype=torch.float32,
        device=prompt.device,
    )
    seq_cached = prompt.clone()
    logits_cached_list = []
    with torch.no_grad():
        logits_0, _ = model(seq_cached, kv_cache=cache, start_pos=0)
        logits_cached_list.append(logits_0[:, -1, :])
        cur_tok = logits_0[:, -1, :].argmax(dim=-1, keepdim=True)
        seq_cached = torch.cat([seq_cached, cur_tok], dim=1)

        pos = prompt.shape[1]
        for _ in range(steps - 1):
            logits_t, _ = model(cur_tok, kv_cache=cache, start_pos=pos)
            logits_cached_list.append(logits_t[:, -1, :])
            cur_tok = logits_t[:, -1, :].argmax(dim=-1, keepdim=True)
            seq_cached = torch.cat([seq_cached, cur_tok], dim=1)
            pos += 1

    assert torch.equal(seq_full, seq_cached), "Greedy token sequences diverged!"
    torch.testing.assert_close(
        torch.stack(logits_cached_list, dim=1),
        torch.stack(logits_full_list, dim=1),
        atol=1e-4,
        rtol=1e-4,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for CUDAGraph test")
def test_cuda_graph_static_decode_matches_eager() -> None:
    torch.manual_seed(19)
    device = torch.device("cuda", 0)
    dtype = torch.bfloat16
    cfg = ModelConfig(vocab_size=256, d_model=128, n_layer=2, n_head=4, d_ff=256, max_seq_len=64)
    model = NanoLM(cfg).to(device=device, dtype=dtype).eval()

    prompt = torch.randint(0, cfg.vocab_size, (2, 16), device=device, dtype=torch.int64)
    decode_steps = 12

    # Eager reference
    eager_cache = KVCache(2, cfg.n_layer, cfg.n_head, cfg.max_seq_len, cfg.head_dim, dtype, device)
    eager_logits = []
    with torch.no_grad():
        logits, _ = model(prompt, kv_cache=eager_cache, start_pos=0)
        tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        for s in range(decode_steps):
            logits_t, _ = model(tok, kv_cache=eager_cache, start_pos=16 + s)
            eager_logits.append(logits_t[:, -1, :].clone())
            tok = logits_t[:, -1, :].argmax(dim=-1, keepdim=True)

    # Static CUDAGraph decode
    graph_cache = KVCache(2, cfg.n_layer, cfg.n_head, cfg.max_seq_len, cfg.head_dim, dtype, device)
    static_tok = torch.zeros((2, 1), device=device, dtype=torch.int64)
    static_pos = torch.zeros((1,), device=device, dtype=torch.int64)

    with torch.no_grad():
        logits, _ = model(prompt, kv_cache=graph_cache, start_pos=0)
        first_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)

        # Warmup static graph path at dummy pos before capture, then reset & prefill cleanly
        static_tok.copy_(first_tok)
        static_pos.fill_(16)
        s_warmup = torch.cuda.Stream()
        s_warmup.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s_warmup):
            for _ in range(3):
                _out, _ = model(static_tok, kv_cache=graph_cache, cache_pos_tensor=static_pos)
        torch.cuda.current_stream().wait_stream(s_warmup)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            static_logits, _ = model(static_tok, kv_cache=graph_cache, cache_pos_tensor=static_pos)

        # Re-prefill clean cache before replaying the captured graph
        graph_cache.reset()
        logits, _ = model(prompt, kv_cache=graph_cache, start_pos=0)
        tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        graph_logits = []
        for s in range(decode_steps):
            static_tok.copy_(tok)
            static_pos.fill_(16 + s)
            g.replay()
            graph_logits.append(static_logits[:, -1, :].clone())
            tok = static_logits[:, -1, :].argmax(dim=-1, keepdim=True)

    torch.testing.assert_close(
        torch.stack(graph_logits, dim=1),
        torch.stack(eager_logits, dim=1),
        atol=5e-3,
        rtol=5e-3,
    )
