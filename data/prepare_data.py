"""Prepare two-distribution (FineWeb-Edu general + TinyStories target) token shards.

Usage:
  .\\scripts\\run_py.ps1 data\\prepare_data.py --mode smoke
  .\\scripts\\run_py.ps1 data\\prepare_data.py --mode full --vocab-size 8192
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIAL_TOKENS = ["<|bos|>", "<|eos|>", "<|pad|>"]
BOS_ID = 0
EOS_ID = 1
PAD_ID = 2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CACHE_DIR = Path("D:/AntigravityWork/.cache/huggingface/hub")


def iter_smoke_documents(domain: str, num_docs: int, seed: int) -> Iterator[str]:
    """Generate deterministic, stylistically distinct synthetic texts for smoke tests."""
    rng = random.Random(seed)
    if domain == "general":
        topics = [
            "thermodynamics",
            "photosynthesis",
            "plate tectonics",
            "electromagnetism",
            "cellular respiration",
            "continental drift",
            "orbital mechanics",
            "acid-base equilibrium",
            "fluid dynamics",
            "crystallography",
        ]
        verbs = ["governs", "stabilizes", "accelerates", "constrains", "transforms", "balances"]
        nouns = ["energy transfer", "thermal gradients", "molecular lattices", "boundary layers", "conservation laws"]
        for i in range(num_docs):
            t1, t2 = rng.sample(topics, 2)
            v1, v2 = rng.sample(verbs, 2)
            n1, n2 = rng.sample(nouns, 2)
            ratio = rng.randint(2, 95)
            yield (
                f"Section {i + 1}: Principles of {t1.title()}. "
                f"In physical and biological systems, {t1} {v1} {n1} across measurable scales. "
                f"Empirical observations show that {t2} concurrently {v2} {n2} by roughly {ratio} percent "
                f"when boundary conditions remain stationary over extended intervals. "
                f"Consequently, quantitative models couple local conservation equations with macro-scale transport terms."
            )
    elif domain == "target":
        names = ["Lily", "Sam", "Milo", "Nora", "Ben", "Pip"]
        objects = ["blue kite", "wooden boat", "red lantern", "brass key", "painted drum", "tiny compass"]
        places = ["quiet garden", "sunny meadow", "oak tree", "brook", "hilltop", "cozy attic"]
        for i in range(num_docs):
            who = rng.choice(names)
            friend = rng.choice([n for n in names if n != who])
            obj = rng.choice(objects)
            place = rng.choice(places)
            yield (
                f"Once upon a time, {who} found a {obj} near the {place}. "
                f"{who} smiled and ran to show {friend}. "
                f'"Look what I discovered," said {who}. '
                f"Together they played until the sky turned warm orange, promised to keep the {obj} safe, "
                f"and walked home happily before supper. (Story #{i + 1})"
            )
    else:
        raise ValueError(f"Unknown smoke domain: {domain}")


def download_parquet_with_fallback(repo_id: str, filename: str, cache_dir: Path) -> Path:
    """Download a parquet shard via hf-mirror directly first, falling back to default proxy."""
    from huggingface_hub import hf_hub_download

    cache_dir.mkdir(parents=True, exist_ok=True)
    saved_env = {
        k: os.environ.get(k)
        for k in ("HF_ENDPOINT", "NO_PROXY", "no_proxy", "HTTP_PROXY", "HTTPS_PROXY")
    }

    try:
        # Attempt 1: direct connection to hf-mirror.com bypassing local proxy if desired
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        os.environ["NO_PROXY"] = "hf-mirror.com,cdn-lfs.hf-mirror.com,huggingface.co"
        try:
            path_str = hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                repo_type="dataset",
                cache_dir=str(cache_dir),
                endpoint="https://hf-mirror.com",
            )
            return Path(path_str)
        except Exception as err_direct:
            print(f"[warn] Direct hf-mirror download failed for {repo_id}/{filename}: {err_direct}")
            # Attempt 2: restore proxy settings and try official endpoint
            for k, v in saved_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
            os.environ["HF_ENDPOINT"] = "https://huggingface.co"
            path_str = hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                repo_type="dataset",
                cache_dir=str(cache_dir),
                endpoint="https://huggingface.co",
            )
            return Path(path_str)
    finally:
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def iter_parquet_texts(parquet_paths: list[Path], batch_size: int = 1024) -> Iterator[str]:
    """Stream 'text' rows from one or more parquet files using PyArrow."""
    import pyarrow.parquet as pq

    for p in parquet_paths:
        pf = pq.ParquetFile(p)
        for batch in pf.iter_batches(batch_size=batch_size, columns=["text"]):
            col = batch.column("text")
            for item in col.to_pylist():
                if item and isinstance(item, str):
                    text = item.strip()
                    if text:
                        yield text


def collect_char_budget(texts: Iterable[str], max_chars: int) -> list[str]:
    """Collect documents up to a character budget."""
    collected: list[str] = []
    total = 0
    for txt in texts:
        collected.append(txt)
        total += len(txt)
        if total >= max_chars:
            break
    return collected


def train_bytelevel_bpe(
    general_texts: list[str],
    target_texts: list[str],
    vocab_size: int,
    out_tokenizer_path: Path,
) -> Tokenizer:
    """Train a ByteLevel BPE tokenizer on a 50/50 balanced corpus of both distributions."""
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )

    def balanced_iterator() -> Iterator[str]:
        n = max(len(general_texts), len(target_texts))
        for i in range(n):
            if i < len(general_texts):
                yield general_texts[i]
            if i < len(target_texts):
                yield target_texts[i]

    tokenizer.train_from_iterator(balanced_iterator(), trainer=trainer)
    assert tokenizer.token_to_id("<|bos|>") == BOS_ID, "BOS token ID mismatch"
    assert tokenizer.token_to_id("<|eos|>") == EOS_ID, "EOS token ID mismatch"
    assert tokenizer.token_to_id("<|pad|>") == PAD_ID, "PAD token ID mismatch"

    out_tokenizer_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(out_tokenizer_path))
    return tokenizer


def encode_stream_to_bin(
    texts: Iterable[str],
    tokenizer: Tokenizer,
    out_bin_path: Path,
    max_tokens: int,
    batch_docs: int = 256,
) -> dict[str, int]:
    """Encode documents into a flat uint16 .bin file separated by <|eos|>, stopping at max_tokens."""
    if tokenizer.get_vocab_size() > 65535:
        raise ValueError("Vocab size exceeds uint16 capacity (65535).")

    out_bin_path.parent.mkdir(parents=True, exist_ok=True)
    token_chunks: list[np.ndarray] = []
    total_tokens = 0
    total_utf8_bytes = 0
    total_docs = 0

    buf: list[str] = []

    def flush_buffer(docs: list[str]) -> bool:
        nonlocal total_tokens, total_utf8_bytes, total_docs
        encodings = tokenizer.encode_batch(docs)
        for doc, enc in zip(docs, encodings):
            ids = enc.ids + [EOS_ID]
            remaining = max_tokens - total_tokens
            if remaining <= 0:
                return True
            if len(ids) > remaining:
                # Truncate cleanly only when closing the budget cap
                arr = np.asarray(ids[:remaining], dtype=np.uint16)
                ratio = remaining / max(len(ids), 1)
                total_utf8_bytes += int(round(len(doc.encode("utf-8")) * ratio))
                token_chunks.append(arr)
                total_tokens += len(arr)
                total_docs += 1
                return True
            arr = np.asarray(ids, dtype=np.uint16)
            token_chunks.append(arr)
            total_tokens += len(arr)
            total_utf8_bytes += len(doc.encode("utf-8"))
            total_docs += 1
        return False

    reached_cap = False
    for text in texts:
        buf.append(text)
        if len(buf) >= batch_docs:
            reached_cap = flush_buffer(buf)
            buf.clear()
            if reached_cap:
                break

    if not reached_cap and buf:
        flush_buffer(buf)
        buf.clear()

    flat = np.concatenate(token_chunks) if token_chunks else np.empty((0,), dtype=np.uint16)
    flat.tofile(out_bin_path)
    return {
        "tokens": int(flat.size),
        "utf8_bytes": int(total_utf8_bytes),
        "docs": int(total_docs),
    }


def prepare_smoke(args: argparse.Namespace) -> None:
    out_dir = PROJECT_ROOT / "data" / "smoke"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Cap smoke sizes so smoke setup finishes in ~1-2 seconds while honoring explicit smaller overrides
    gen_train_cap = min(args.general_tokens, 40_000)
    tgt_train_cap = min(args.target_tokens, 16_000)
    val_cap = min(args.val_tokens, 8_000)

    gen_train_docs = list(iter_smoke_documents("general", num_docs=900, seed=101))
    gen_val_docs = list(iter_smoke_documents("general", num_docs=200, seed=102))
    tgt_train_docs = list(iter_smoke_documents("target", num_docs=400, seed=201))
    tgt_val_docs = list(iter_smoke_documents("target", num_docs=200, seed=202))

    tokenizer = train_bytelevel_bpe(
        general_texts=gen_train_docs[:300],
        target_texts=tgt_train_docs[:300],
        vocab_size=args.vocab_size,
        out_tokenizer_path=out_dir / "tokenizer.json",
    )

    stats = {
        "mode": "smoke",
        "requested_vocab_size": int(args.vocab_size),
        "actual_vocab_size": int(tokenizer.get_vocab_size()),
        "special_tokens": {"bos": BOS_ID, "eos": EOS_ID, "pad": PAD_ID},
        "splits": {
            "general_train": encode_stream_to_bin(
                gen_train_docs, tokenizer, out_dir / "general_train.bin", max_tokens=gen_train_cap
            ),
            "general_val": encode_stream_to_bin(
                gen_val_docs, tokenizer, out_dir / "general_val.bin", max_tokens=val_cap
            ),
            "target_train": encode_stream_to_bin(
                tgt_train_docs, tokenizer, out_dir / "target_train.bin", max_tokens=tgt_train_cap
            ),
            "target_val": encode_stream_to_bin(
                tgt_val_docs, tokenizer, out_dir / "target_val.bin", max_tokens=val_cap
            ),
        },
    }
    (out_dir / "meta.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"[smoke] Wrote shards and meta.json to {out_dir}")
    print(json.dumps(stats, indent=2))


def prepare_full(args: argparse.Namespace) -> None:
    out_dir = PROJECT_ROOT / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(os.environ.get("HF_HUB_CACHE", str(DEFAULT_CACHE_DIR)))

    print("[full] Fetching TinyStories & FineWeb-Edu parquet shards...")
    ts_train_pq = download_parquet_with_fallback(
        "roneneldan/TinyStories",
        "data/train-00000-of-00004-2d5a1467fff1081b.parquet",
        cache_dir,
    )
    ts_val_pq = download_parquet_with_fallback(
        "roneneldan/TinyStories",
        "data/validation-00000-of-00001-869c898b519ad725.parquet",
        cache_dir,
    )
    fw_shard0_pq = download_parquet_with_fallback(
        "karpathy/fineweb-edu-100b-shuffle",
        "shard_00000.parquet",
        cache_dir,
    )
    fw_shard1_pq = download_parquet_with_fallback(
        "karpathy/fineweb-edu-100b-shuffle",
        "shard_00001.parquet",
        cache_dir,
    )

    # Balanced ~50 MB character budget per distribution for BPE training
    tok_char_budget = 50_000_000
    print("[full] Collecting balanced 50/50 corpus for ByteLevel BPE training...")
    fw_tok_texts = collect_char_budget(iter_parquet_texts([fw_shard0_pq]), tok_char_budget)
    ts_tok_texts = collect_char_budget(iter_parquet_texts([ts_train_pq]), tok_char_budget)

    tokenizer = train_bytelevel_bpe(
        general_texts=fw_tok_texts,
        target_texts=ts_tok_texts,
        vocab_size=args.vocab_size,
        out_tokenizer_path=out_dir / "tokenizer.json",
    )
    del fw_tok_texts, ts_tok_texts

    # Hold out FineWeb-Edu val cleanly from shard_00000 head, train from shard_00001 (+ remainder if needed)
    # Note: encoding general_val from shard_00000 tail or dedicated shard ensures zero train/val overlap.
    # Here shard_00000 is dedicated to general_val (first val_tokens), and shard_00001 is dedicated to general_train!
    print("[full] Encoding general_val from FineWeb-Edu shard_00000...")
    gen_val_stats = encode_stream_to_bin(
        iter_parquet_texts([fw_shard0_pq]),
        tokenizer,
        out_dir / "general_val.bin",
        max_tokens=args.val_tokens,
    )
    print("[full] Encoding general_train from FineWeb-Edu shard_00001...")
    gen_train_stats = encode_stream_to_bin(
        iter_parquet_texts([fw_shard1_pq]),
        tokenizer,
        out_dir / "general_train.bin",
        max_tokens=args.general_tokens,
    )
    print("[full] Encoding target_val from TinyStories validation split...")
    tgt_val_stats = encode_stream_to_bin(
        iter_parquet_texts([ts_val_pq]),
        tokenizer,
        out_dir / "target_val.bin",
        max_tokens=args.val_tokens,
    )
    print("[full] Encoding target_train from TinyStories train-00000...")
    tgt_train_stats = encode_stream_to_bin(
        iter_parquet_texts([ts_train_pq]),
        tokenizer,
        out_dir / "target_train.bin",
        max_tokens=args.target_tokens,
    )

    stats = {
        "mode": "full",
        "sources": {
            "general": "karpathy/fineweb-edu-100b-shuffle (val=shard_00000, train=shard_00001)",
            "target": "roneneldan/TinyStories (val=validation-00000, train=train-00000)",
        },
        "requested_vocab_size": int(args.vocab_size),
        "actual_vocab_size": int(tokenizer.get_vocab_size()),
        "special_tokens": {"bos": BOS_ID, "eos": EOS_ID, "pad": PAD_ID},
        "splits": {
            "general_train": gen_train_stats,
            "general_val": gen_val_stats,
            "target_train": tgt_train_stats,
            "target_val": tgt_val_stats,
        },
    }
    (out_dir / "meta.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"[full] Wrote processed shards and meta.json to {out_dir}")
    print(json.dumps(stats, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare general + target binary token shards.")
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--general-tokens", type=int, default=50_000_000)
    parser.add_argument("--target-tokens", type=int, default=15_000_000)
    parser.add_argument("--val-tokens", type=int, default=2_000_000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "smoke":
        prepare_smoke(args)
    else:
        prepare_full(args)


if __name__ == "__main__":
    main()
