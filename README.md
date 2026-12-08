# NanoLM-Lab

<p align="center">
  <a href="https://github.com/WenNinghan/NanoLM-Lab/actions/workflows/ci.yml"><img src="https://github.com/WenNinghan/NanoLM-Lab/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch 2.4+">
  <img src="https://img.shields.io/badge/CUDA_Graphs-Fused_QKV%2BSwiGLU-76B900?logo=nvidia&logoColor=white" alt="CUDA Graphs">
  <img src="https://img.shields.io/badge/License-MIT-green" alt="MIT License">
</p>

<p align="center">
  <strong>English</strong> · <a href="README_CN.md">简体中文</a>
</p>

**From-scratch modern Decoder-only LLM pretraining, autograd-free manual backprop, Read-vs-Copy DRAM Roofline forensics, Fused QKV/SwiGLU static-SDPA CUDA Graphs, and 11 exact-multiset WSD cooldown dynamics experiments — all measured end-to-end on a single 6 GB laptop GPU (RTX 4050 Laptop).**

> **Scope & Integrity Statement**: Every table, plot, anomaly trace, and JSON log in this repository comes from real runs on a single **NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM)** across **`17.3M`** training (`16.38M–19.66M` tokens) and **`17.3M → 328.0M`** inference sweeps. Conclusions are strictly bounded to this scale and hardware regime — no hand-wavy extrapolation to frontier models.

### Key Highlights
- **Autograd-free backprop verified to `< 1e-6` in `float64`**: pure-tensor forward & backward for `CrossEntropy`, `RMSNorm` (including coupled denominator Jacobian), `Linear`, and causal self-attention ([`nanolm/manual_backward.py`](nanolm/manual_backward.py)).
- **Read-Only vs Copy Roofline resolution**: measuring a `256 MiB` read-only reduction (`140.22 GB/s`) alongside a `256 MiB` read+write copy (`122.37 GB/s`, `+14.6%` gap) resolves the classic illusion where read-dominated decode appears to exceed copy-measured DRAM bandwidth.
- **Fused QKV + SwiGLU + Static-Mask SDPA CUDA Graphs**: up to **`1.45×`** Eager and **`1.18×`** Graph decode speedups (`1,515.2 tok/s` at `17.3M B=1`; `15,016.8 tok/s` at `17.3M B=16`; `77.1%` read-roofline utilization at `328.0M B=16`), plus an honest forensic trace of a `66.2M M=1` cuBLASLt wave-quantization dip (`0.69×`).
- **Exact-Multiset WSD × Data-Order Bifurcation**: across 11 runs sharing the exact same token block multiset (`SHA-256 = 34585faa1fe9a88b...`), `Constant LR + EMA` recovers **`88.1%–101.3%`** of WSD gains on stationary data, yet **immediate WSD cooldown at a distribution shift loses to `Constant LR` by `0.079 nats` ($p = 0.0097$)** — resolved by `DelayedWSD(920)` (`2.48849 nats`) and `Late EMA[950..1000]` (`2.45732 nats`).

---

## 1. Architecture, Manual Backprop & TinyStories Baseline

- **Reference Model (`NanoLM-17M`)**: Pre-RMSNorm + `fp32`-guarded RoPE + Causal Self-Attention + SwiGLU + tied embeddings (`vocab_size = 8192` custom ByteLevel BPE trained on 50% FineWeb-Edu + 50% TinyStories, `d_model = 384`, `n_layer = 8`, `n_head = 6`, `d_ff = 1024`, `max_seq_len = 256`, residual projections scaled by $0.02 / \sqrt{2L}$). Exact deduplicated parameters: **`17,308,032`** (**`14,162,304`** non-embedding). Supports lossless weight fusion via `ModelConfig(use_fused_projections=True)` or `model.to_fused_copy()`.
- **Autograd-Free Gradient Audit**: [`nanolm/manual_backward.py`](nanolm/manual_backward.py) matches PyTorch `autograd` within `< 1e-6` in `float64` across all core layers (verified in [`tests/test_day1.py`](tests/test_day1.py) & [`tests/test_train.py`](tests/test_train.py), runnable on CPU in CI without downloading datasets).
- **Measured Hardware Ceiling & Dual Roofline** ([`docs/hardware_baseline.json`](docs/hardware_baseline.json), `torch 2.7.1+cu126`, live `nvidia-smi` telemetry):
  - **GPU**: NVIDIA GeForce RTX 4050 Laptop (20 SMs, `6.0 GB` VRAM, **`24.0 MiB` L2 cache**; clocked at `2790–2805 MHz` SM / `8201 MHz` Mem, `50.8–65.0 W`, `55–65 °C`).
  - **Sustained `bf16` GEMM** (`4096×4096`): **`21.011 TFLOPS`**.
  - **Copy Bandwidth** (`256 MiB` `dst.copy_(src)`, read+write): **`122.37 GB/s`** (ridge point `171.71 FLOPs/byte`).
  - **Read-Only Streaming Bandwidth** (`256 MiB` `torch.sum(src)`): **`140.22 GB/s`** (**`+14.6%`** over copy; read ridge point **`149.84 FLOPs/byte`**).
- **TinyStories Pretraining Baseline** (1,200 steps / `19.66M` tokens, [`docs/task_a_train_results.json`](docs/task_a_train_results.json)):
  - Step-0 validation loss = `9.07295` (vs theoretical $\ln(8192) = 9.01091$); peak VRAM `2,235.89 MiB` at `B=32, T=256, bf16`.
  - End-to-end wall time `412.5 s` (`47,668 tok/s`, apparent MFU `24.08%`, which includes `~53.7 s` of mid-run eval & generation; excluding eval, pure-step throughput is `~54.8k tok/s`, pure-train **MFU ≈ `27.7%`**; current `scripts/run_task_a.py` and `dynamics/run_*.py` log pure-step time separately).
  - Full `target_val` (`1,499,904` tokens): final **`loss = 2.08545`** (**`0.75033 BPB`**, **`PPL = 8.05`**).

![Task A pretraining and single-batch overfit](assets/task_a_pretraining_and_sanity.png)

---

## 2. Inference Systems Forensics: Launch Wall, KV Cache & Read Roofline

### 2.1 Eager Launch Wall, KV-Cache Crossover & Unfused INT8

Bidirectional-warmup, 5-trial median benchmarks ([`systems/results_inference.json`](systems/results_inference.json) & [`systems/results_kv_b16.json`](systems/results_kv_b16.json)) expose a common systems trap: **at `B=1` on small models, enabling KV Cache in Eager PyTorch yields zero speedup**:

| Batch `B` (5-trial median) | Context `T=128` | `T=256` | `T=512` | `T=1024` | Bottleneck Attribution |
| --- | ---: | ---: | ---: | ---: | --- |
| `B = 1` (Eager `bf16`) | `0.87×` (`10.335 ms`) | `1.00×` (`8.234 ms`) | `0.90×` (`9.808 ms`) | `0.86×` (`9.810 ms`) | `~8–10 ms` Python/WDDM small-kernel CPU dispatch wall completely hides GPU FLOP savings |
| `B = 16` (Eager `bf16`) | `0.90×` (`16.135 ms`) | `1.00×` (`15.685 ms`) | **`2.08×`** (`17.992 ms`) | **`18.43×`** (`19.297 ms`) | Full recomputation blows up to `355.6 ms/step`, exposing the true $O(T^2) \to O(T)$ KV gain |

Baseline scale sweep across `17.3M → 328.0M` ([`systems/results_inference.json`](systems/results_inference.json), decimal MB for direct GB/s accounting; static CUDA Graph hardware BW accounts for all `max_seq_len=256` KV slots actually read vs effective algorithmic BW for `129` active tokens):

| Model Scale (`bf16` size) | Prefill (`B=16, T=256`) | `B=1` Eager `bf16` | `B=1` CUDA Graph `bf16` | `B=1` Graph HW BW (L2 flush) | `B=16` Graph HW / Algo BW | `B=1` Unfused INT8 Eager |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `17.3M` (`34.6 MB`) | `12.29 TFLOPS` (57.2%) | `9.270 ms` | `0.895 ms` (**`10.35×`**) | `42.2 GB/s` (`45.5`) | `77.2` / `54.5 GB/s` | `11.180 ms` (`0.83×`) |
| `66.2M` (`132.4 MB`) | `12.98 TFLOPS` (60.4%) | `14.075 ms` | `1.975 ms` (**`7.13×`**) | `71.0 GB/s` (`87.6`) | `109.4` / `83.0 GB/s` | `17.096 ms` (`0.82×`) |
| `163.3M` (`326.7 MB`) | `13.09 TFLOPS` (60.9%) | `16.714 ms` | `3.067 ms` (**`5.45×`**) | `111.3 GB/s` (`102.3`) | `131.7` / `104.3 GB/s` | `22.738 ms` (`0.74×`) |
| `328.0M` (`656.0 MB`) | `13.57 TFLOPS` (63.2%) | `22.464 ms` | `5.204 ms` (**`4.32×`**) | **`130.6 GB/s`** (`129.8`) | **`142.9`** / `117.0 GB/s` | `29.031 ms` (`0.77×`) |

> **Architectural Takeaways**:
> 1. **Why `142.9 GB/s` beat the earlier `127.66 GB/s` copy line**: GDDR6 copy (`read+write`) pays bus turnaround overhead, whereas autoregressive decode is overwhelmingly **read-only**. Re-anchoring the roofline to our measured `256 MiB` read-only ceiling (**`140.22 GB/s`** vs `122.37 GB/s` copy) resolves the apparent violation cleanly, while `142.9` vs `117.0 GB/s` quantifies the exact **`22.1%`** redundant KV traffic paid by static-shape padding at `ctx=128/256`.
> 2. **Unfused INT8 is slower than `bf16` everywhere (`0.74×–0.83×`)**: without fused dequantize-in-register GEMV kernels, writing dequantized weights back through memory/extra launches destroys any bandwidth benefit.

### 2.2 Fused QKV/SwiGLU + Static-Mask SDPA CUDA Graph (`v2.0`)

In [`nanolm/model.py`](nanolm/model.py), we fuse `W_q/W_k/W_v` into a single `w_qkv` projection and SwiGLU's `w_gate/w_up` into `w_gate_up` (exact equivalence verified to `1e-5` in [`tests/test_kv_cache.py`](tests/test_kv_cache.py)) and upgrade static CUDA Graph decode attention to static-mask `F.scaled_dot_product_attention`. Live results from [`systems/benchmark_fusion.py`](systems/benchmark_fusion.py) ([`systems/results_fusion.json`](systems/results_fusion.json), measured against the **`140.22 GB/s`** read ceiling):

| Scale (`d_model / L / d_ff`) | `B=1` Eager (Unfused → Fused) | `B=1` Graph (Unfused → Fused) | `B=1` Fused Speed & Read Util | `B=16` Fused Graph Latency & Speed | `B=16` Fused HW BW (Read Roofline) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `17.3M` (`384 / 8 / 1024`) | `8.453 → 7.536 ms` (**`1.12×`**) | `0.778 → 0.660 ms` (**`1.18×`**) | **`1,515.2 tok/s`** (`57.22 GB/s`, `40.8%`) | `1.066 ms` (**`15,016.8 tok/s`**) | `79.73 GB/s` (`56.9%`) |
| `66.2M` (`640 / 12 / 1792`) | `12.505 → 14.552 ms` (`0.86×`*) | `1.938 → 2.816 ms` (`0.69×`*) | `355.2 tok/s` (`49.82 GB/s`, `35.5%`) | `2.905 ms` (`5,507.6 tok/s`) | `88.89 GB/s` (`63.4%`) |
| `163.3M` (`896 / 16 / 2432`) | `16.365 → 14.887 ms` (**`1.10×`**) | `3.973 → 3.806 ms` (**`1.04×`**) | `262.7 tok/s` (`89.69 GB/s`, `64.0%`) | `5.505 ms` (`2,906.7 tok/s`) | `102.02 GB/s` (`72.8%`) |
| `328.0M` (`1152 / 20 / 3072`) | `31.854 → 21.986 ms` (**`1.45×`**) | `6.912 → 6.525 ms` (**`1.06×`**) | `153.2 tok/s` (`104.14 GB/s`, `74.3%`) | `9.564 ms` (`1,673.0 tok/s`) | **`108.06 GB/s`** (**`77.1%`**) |

> **Honest Hardware Anomaly (`*` `66.2M` `M=1` dip)**: Fusion improves `17.3M`, `163.3M`, and `328.0M` consistently (`1.10×–1.45×` Eager, `1.04×–1.18×` Graph). At `66.2M` (`d=640, 2·d_ff=3584`), however, `M=1` GEMV drops to `0.69×` due to a cuBLASLt wave-quantization tiling heuristic on 20-SM Ada for `(N=3584, K=640)`. At `B=16`, the regression vanishes completely (`2.905` vs `2.899 ms`, and under L2 flush the fused model pulls ahead at `86.47` vs `80.34 GB/s`).

![KV cache scaling and decode crossover](assets/inference_kv_cache_and_roofline.png)

---

## 3. Controlled Pretraining Dynamics: Exact-Multiset Data Order × WSD

All 11 runs consume the **exact same training token multiset** (`51,200` FineWeb-Edu blocks + `12,800` TinyStories blocks = `16,384,000` tokens, block multiset `SHA-256 = 34585faa1fe9a88b...`) and are evaluated on `1,474,560` tokens per domain. A 3-seed baseline (`Uniform + WSD`, seeds `42/137/2026`) establishes the run-to-run noise floor: `σ_gen = 0.00573`, `σ_tgt = 0.00965 nats`.

> **Tokenizer Leakage & Timing Note**: Current [`data/prepare_data.py`](data/prepare_data.py) strictly trains BPE only on training shards (`fw_shard1_pq` + `ts_train_pq`, zero leakage into either validation split). The 11 archived runs below share one tokenizer and identical validation sets — relative rankings and paired deltas are unaffected, though absolute `Val_General` reflects a minor early BPE compression offset (`~+1.57%` bytes/tok).

| Regime (Identical Token Multiset) | RAW `Val_General` | RAW `Val_Target` (`BPB`) | `EMA[800..1000]` `Val_Target` | `Late EMA[950..1000]` `Val_Target` |
| --- | ---: | ---: | ---: | ---: |
| `Uniform + WSD(800)` (3 seeds) | `4.37524 ± 0.00573` | `2.63193 ± 0.00965` (`0.947`) | `2.64567` | — |
| `Uniform + Const` (s42) | `4.46010` | `2.71438` (`0.977`) | **`2.64177`** (`88.1%` recovered) | — |
| `Target-First + WSD(800)` (s42) | **`4.33063`** | `4.32734` (`1.557`) | `4.30679` | — |
| `Target-Last + WSD(800)` (2 seeds) | `5.35459 ± 0.01418` | `2.58727 ± 0.01101` (`0.931`, $p=0.0169$) | `2.74747` (`+0.160`) | — |
| `Target-Last + Const` (2 seeds) | `5.83432 ± 0.02336` | **`2.50796 ± 0.00155`** (`0.902`, $p=0.0097$ vs WSD) | `2.64381` (s137) | **`2.45732`** (`0.884`, s137) |
| `Target-Last + DelayedWSD(920)` (s42) | `5.60772` | **`2.48849`** (`0.895`, $p=0.0060$ vs Uni) | `2.66680` | `2.49620` |
| **`Target-Blend (12.5%→50%) + WSD`** (s42) | **`4.41297`** (`+0.038`) | `2.59641` (`0.934`, $p=0.0859$, n.s.) | `2.65358` | `2.60063` |

### Core Mechanistic Findings (Full Report: [`docs/technical_report.md`](docs/technical_report.md), reproducible via `dynamics/summarize_matrix.py`)
1. **Stationary vs Non-Stationary Bifurcation**: On stationary `Uniform` data, `Constant LR + EMA[800..1000]` recovers **`88.1%`** of WSD's gain on `Val_Target` (`2.71438 → 2.64177` vs `2.63193`) and **`101.3%`** on `Val_General` (`4.46010 → 4.37414` vs `4.37524`). Under the step-800 domain switch (`Target-Last`), however, **`Constant LR` beats `WSD(800)` by `-0.07931 nats` (pooled $t(2) = -10.088, p = 0.0097$; Welch $t(1.04) = -10.088, p = 0.0579$)** because decaying LR immediately at the shift halves $\int \eta\,dt$ on the new distribution and freezes cross-basin migration.
2. **Three-Way Diagnostic Resolution**:
   - **Window contamination**: `EMA[800..1000, 0.99]` mixes in $0.99^{200} = 13.4\%$ pre-shift weights; averaging only the post-migration tail (`Late EMA[950..1000, 0.95]`) achieves the overall lowest **`2.45732 nats`**.
   - **Delayed cooldown**: keeping full LR across `[800..920)` before decaying (`DelayedWSD(920)`) reaches RAW **`2.48849 nats`** ($p = 0.0060$ vs `Uniform + WSD`) and strictly Pareto-dominates `Target-Last + Const` across both domains.
   - **Blended Pareto trade-off (with honest statistical caveat)**: upsampling to `50% Target + 50% General` in stage 2 (`Target-Blend + WSD`) eliminates **`96.1%`** of general-domain forgetting (`+0.979 → +0.038 nats`) on the Pareto frontier, though its `-0.03552 nats` target gain over `Uniform + WSD` is currently single-seed ($n=1$ vs $n=3$, pooled $t(2) = -3.189$, **$p = 0.0859 > 0.05$**) and awaits multi-seed confirmation.
3. **Optimizer State Shock Across the Shift**: Within 5–15 steps after step 800, gradient norm spikes **`2.15×`** (`0.6146 → 1.3231`), attention entropy jumps (`3.207 → 3.341`), and AdamW second-moment $v_{\mathrm{rms}}$ doubles (`4.65e-8 → 9.55e-8` in WSD; `4.58e-8 → 1.03e-7` in Const).

![Dual-domain validation loss trajectories](assets/task_b_loss_trajectories.png)
![Pareto trade-off and iterate averaging audit](assets/task_b_pareto_and_ema_audit.png)
![Mechanistic probes across step-800 shift](assets/task_b_transition_probes.png)

---

## Repository Layout

```text
NanoLM-Lab/
├── .github/workflows/ci.yml   # GitHub Actions CPU unit-test workflow
├── nanolm/
│   ├── config.py              # NanoLM-17M & scaling configs (with use_fused_projections)
│   ├── model.py               # RMSNorm, fp32-guarded RoPE, Fused QKV/SwiGLU, Static-SDPA CUDA Graph
│   ├── manual_backward.py     # Autograd-free forward/backward verified < 1e-6 in float64
│   ├── train.py               # Deduplicated AdamW groups, Cosine/WSD/Const, EMA & dynamics probes
│   └── editorial_style.py     # 600-DPI figure typography & pixel-overlap QA gate
├── data/
│   ├── prepare_data.py        # FineWeb-Edu + TinyStories streaming, train-only BPE & uint16 shards
│   └── dataset.py             # MemmapShardDataset & ExactMultisetSchedule
├── systems/
│   ├── benchmark_inference.py # KV-Cache scaling, 17.3M..328.0M CUDA Graph & unfused INT8 audit
│   ├── benchmark_fusion.py    # Unfused vs Fused QKV/SwiGLU + Static-SDPA vs Read-Only Roofline
│   ├── followup_kv_b16.py     # B=16 post-launch-wall KV-Cache crossover benchmark
│   └── results_fusion.json    # Raw RTX 4050 fusion numbers & nvidia-smi telemetry
├── dynamics/
│   ├── run_matrix.py          # Phase B1: 8-run exact-multiset main matrix
│   ├── run_phase_b2.py        # Phase B2: 3-run diagnostic resolution
│   └── summarize_matrix.py    # Exact t-tests, Pareto frontier & transition probe aggregator
├── tests/                     # 24 unit tests (CPU-safe CI + CUDA Graph equivalence tests)
├── scripts/
│   ├── hw_check.py            # bf16 GEMM, Read-Only vs Copy DRAM BW, L2 Cache & nvidia-smi telemetry
│   ├── run_task_a.py          # 4-stage sanity checks + TinyStories 1,200-step baseline
│   └── generate_figures.py    # All 5 publication-grade 600-DPI PNGs
└── docs/                      # Worksheets, debug forensics, fault drills, full report & review prep
```

---

## Quickstart

```bash
# 1. Install in editable mode and run self-contained tests (no dataset download required)
pip install -e ".[dev]"
pytest -q

# 2. Offline smoke data check
python data/prepare_data.py --mode smoke

# 3. Stream FineWeb-Edu + TinyStories and train train-only ByteLevel BPE (V=8192)
python data/prepare_data.py --mode full

# 4. Reproduce hardware roofline, Task A, inference fusion, Task B matrix & 600-DPI figures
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

> Windows users can also run via `.\scripts\run_py.ps1` (supports `$env:NANOLM_PYTHON` and `$env:NANOLM_CACHE_ROOT`).

## Data Sources & License

- Target corpus: [`roneneldan/TinyStories`](https://huggingface.co/datasets/roneneldan/TinyStories) (CDLA-Sharing-1.0).
- General corpus: [`karpathy/fineweb-edu-100b-shuffle`](https://huggingface.co/datasets/karpathy/fineweb-edu-100b-shuffle) (ODC-By-1.0).
- Code is released under the [MIT License](LICENSE). No dataset shards or model checkpoints are committed.
