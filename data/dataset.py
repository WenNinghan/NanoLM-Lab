"""Memory-mapped shard reader and exact-multiset two-distribution scheduler."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, Literal

import numpy as np
import torch

ScheduleMode = Literal["uniform", "target_last", "target_first", "target_blend"]


class MemmapShardDataset:
    """Slice non-overlapping (seq_len + 1) blocks from a flat uint16 .bin token file.

    Block i spans indices [i * seq_len, i * seq_len + seq_len + 1), producing:
      x = chunk[:-1]  (shape [seq_len])
      y = chunk[1:]   (shape [seq_len])
    so every target token y across consecutive blocks is predicted strictly once.
    """

    def __init__(self, bin_path: str | Path, seq_len: int) -> None:
        self.bin_path = Path(bin_path)
        if not self.bin_path.exists():
            raise FileNotFoundError(f"Shard binary not found: {self.bin_path}")
        if seq_len <= 0:
            raise ValueError(f"seq_len must be positive, got {seq_len}")
        self.seq_len = int(seq_len)
        self.tokens = np.memmap(self.bin_path, dtype=np.uint16, mode="r")
        if self.tokens.size < self.seq_len + 1:
            raise ValueError(
                f"Shard {self.bin_path} has only {self.tokens.size} tokens; "
                f"need at least seq_len + 1 = {self.seq_len + 1}."
            )
        self.n_blocks = (int(self.tokens.size) - 1) // self.seq_len

    def __len__(self) -> int:
        return self.n_blocks

    def close(self) -> None:
        """Explicitly release underlying memory-mapped file handle (important on Windows)."""
        mmap_obj = getattr(self.tokens, "_mmap", None)
        if mmap_obj is not None:
            mmap_obj.close()

    def __enter__(self) -> MemmapShardDataset:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def get_block(self, block_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if not (0 <= block_idx < self.n_blocks):
            raise IndexError(f"block_idx {block_idx} out of range [0, {self.n_blocks})")
        start = block_idx * self.seq_len
        chunk = np.asarray(self.tokens[start : start + self.seq_len + 1], dtype=np.int64)
        x = torch.from_numpy(chunk[:-1])
        y = torch.from_numpy(chunk[1:])
        return x, y


class ExactMultisetSchedule:
    """Deterministic schedule guaranteeing the exact same multiset of tokens across orderings.

    Given `n_general_blocks` and `n_target_blocks`:
    1. `data_seed` selects the exact fixed subset of general block IDs and target block IDs ONCE.
    2. `order_seed` shuffles within/across domains according to `mode`:
       - "uniform": permutes the union of selected general + target blocks uniformly.
       - "target_last": shuffles general blocks first, then shuffles target blocks (`t_switch = n_general_blocks`).
       - "target_first": shuffles target blocks first, then shuffles general blocks (`t_switch = n_target_blocks`).
    Every mode yields the exact same multiset of `(domain, block_idx)` pairs.
    """

    def __init__(
        self,
        n_general_avail: int,
        n_target_avail: int,
        n_general_blocks: int,
        n_target_blocks: int,
        mode: ScheduleMode = "uniform",
        data_seed: int = 42,
        order_seed: int = 42,
    ) -> None:
        if n_general_blocks < 0 or n_target_blocks < 0:
            raise ValueError(
                f"Block counts must be non-negative, got general={n_general_blocks}, target={n_target_blocks}."
            )
        if n_general_blocks > n_general_avail:
            raise ValueError(
                f"Requested {n_general_blocks} general blocks, only {n_general_avail} available."
            )
        if n_target_blocks > n_target_avail:
            raise ValueError(
                f"Requested {n_target_blocks} target blocks, only {n_target_avail} available."
            )
        if mode not in ("uniform", "target_last", "target_first", "target_blend"):
            raise ValueError(f"Unsupported schedule mode: {mode}")

        self.mode = mode
        self.data_seed = int(data_seed)
        self.order_seed = int(order_seed)
        self.n_general_blocks = int(n_general_blocks)
        self.n_target_blocks = int(n_target_blocks)

        # Step 1: Select exact multiset using ONLY data_seed (independent of mode or order_seed)
        rng_data = np.random.default_rng(self.data_seed)
        general_ids = rng_data.choice(n_general_avail, size=self.n_general_blocks, replace=False)
        target_ids = rng_data.choice(n_target_avail, size=self.n_target_blocks, replace=False)

        general_tagged: list[tuple[str, int]] = [("general", int(i)) for i in general_ids]
        target_tagged: list[tuple[str, int]] = [("target", int(i)) for i in target_ids]

        # Step 2: Permute order according to mode using order_seed
        rng_order = np.random.default_rng(self.order_seed)
        if mode == "uniform":
            combined = general_tagged + target_tagged
            perm = rng_order.permutation(len(combined))
            self._ordered = [combined[idx] for idx in perm]
            self.t_switch_block: int | None = None
        elif mode == "target_last":
            g_perm = rng_order.permutation(len(general_tagged))
            t_perm = rng_order.permutation(len(target_tagged))
            self._ordered = [general_tagged[i] for i in g_perm] + [
                target_tagged[i] for i in t_perm
            ]
            self.t_switch_block = len(general_tagged)
        elif mode == "target_first":
            t_perm = rng_order.permutation(len(target_tagged))
            g_perm = rng_order.permutation(len(general_tagged))
            self._ordered = [target_tagged[i] for i in t_perm] + [
                general_tagged[i] for i in g_perm
            ]
            self.t_switch_block = len(target_tagged)
        else:  # target_blend: upsample target to 50% in last len(target_tagged) blocks
            g_perm = rng_order.permutation(len(general_tagged))
            t_perm = rng_order.permutation(len(target_tagged))
            g_shuf = [general_tagged[i] for i in g_perm]
            t_shuf = [target_tagged[i] for i in t_perm]

            n_s2_tgt = len(t_shuf) // 2
            n_s2_gen = len(t_shuf) - n_s2_tgt
            if n_s2_gen > len(g_shuf):
                raise ValueError("Not enough general blocks for 50/50 stage-2 target_blend.")
            g_split = len(g_shuf) - n_s2_gen
            t_split = len(t_shuf) - n_s2_tgt
            stage1 = g_shuf[:g_split] + t_shuf[:t_split]
            stage2 = g_shuf[g_split:] + t_shuf[t_split:]
            s1_perm = rng_order.permutation(len(stage1))
            s2_perm = rng_order.permutation(len(stage2))
            self._ordered = [stage1[i] for i in s1_perm] + [stage2[i] for i in s2_perm]
            self.t_switch_block = len(stage1)

    def __len__(self) -> int:
        return len(self._ordered)

    def all_ordered_blocks(self) -> list[tuple[str, int]]:
        """Return the complete ordered sequence of (domain, block_idx) pairs."""
        return list(self._ordered)

    def iter_batches(
        self,
        general_ds: MemmapShardDataset,
        target_ds: MemmapShardDataset,
        batch_size: int,
        drop_last: bool = True,
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor, list[str]]]:
        """Yield (x[B, T], y[B, T], domains[B]) along the deterministic schedule."""
        xs: list[torch.Tensor] = []
        ys: list[torch.Tensor] = []
        domains: list[str] = []

        for domain, idx in self._ordered:
            ds = general_ds if domain == "general" else target_ds
            x, y = ds.get_block(idx)
            xs.append(x)
            ys.append(y)
            domains.append(domain)
            if len(xs) == batch_size:
                yield torch.stack(xs, dim=0), torch.stack(ys, dim=0), list(domains)
                xs.clear()
                ys.clear()
                domains.clear()

        if xs and not drop_last:
            yield torch.stack(xs, dim=0), torch.stack(ys, dim=0), list(domains)
