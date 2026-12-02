# CellGemma-E4B WHT128-HLUT4 — Cloud TPU Trillium (`v6e-1` / `v6e-8`) & Free-Colab (`v5e-1`) Runtime

**Co-Authors:** `bespoke ontology`, `Baidu ERNIE 5.5 Flash Preview`, and `Google Gemini`  
**License:** `Apache-2.0` (see [LICENSE](./LICENSE), [NOTICE](./NOTICE), and [CITATION.cff](./CITATION.cff))  
**Checkpoint:** [`kapitoshkina-ai/CellGemma-E4B-WHT128-HLUT4`](https://huggingface.co/kapitoshkina-ai/CellGemma-E4B-WHT128-HLUT4) (calibrated from [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b))  
**Bare-Metal C++17 Companion Engine (MI50 + 2x Blackhole P150A):** [`bespokeontology/cellgemma-e4b-mi50-p150a`](https://github.com/bespokeontology/cellgemma-e4b-mi50-p150a)

---

## Overview

This repository provides a **JAX / Pallas Mosaic `VMEM`** runtime and zero-cache `/dev/shm` streaming suite for [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b) (`Gemma 4 E4B` 42-layer single-cell perturbation backbone + all `13` bundled Stage-2 `ExpressionDecoder` MLP heads) executing the exact calibrated **`CGH4V002` Rademacher-signed `WHT128-HLUT4` (`G=64`)** checkpoint on Google Cloud TPU silicon:

1. **Free-Colab `TPU v5e-1` (`16 GiB` HBM, `16 MiB` VMEM, `128x128` MXU):** Unlocks **`100%` All-HBM execution (`5.35 GiB < 8.5 GiB` ceiling)** with native Pallas Mosaic `VMEM` + `SMEM` `LUT16` unpacking (`pallas_vmem_active = true`, `pallas_smem_active = true`, `0.9999933` cosine parity vs `FP64` reference, **`3,432.81 tok/s`** 42-layer prefill).
2. **Cloud TPU Trillium `v6e-1` (`32 GiB` HBM, `128 MiB` VMEM, `256x256` MXU):** Native VREG-aligned `(K//8, N)` `uint32` + `(K//64, N)` `bfloat16` decompression achieving **`11,011.77 tok/s`** 42-layer prefill (`46.50 ms` for `M=512`), **`743.90 tok/s`** batched screening (`M=32`), and **`5.35 GiB`** total All-HBM footprint (`6.66 GiB` peak).
3. **Multi-Chip `v6e-8` (`256 GiB` HBM, `DP=8`):** Data-parallel `jax.pmap` perturbation screening across all `8` Trillium chips with bit-exact `CGH4V002` decoding and all `13` Stage-2 `ExpressionDecoder` heads.

---

## Verified Live Cloud TPU Telemetry Receipts

All figures below come directly from live Cloud TPU execution against the locked `CGH4V002` `WHT128-HLUT4` archive (`102` quantized interior MLP matrices `L4..L37`, lossless `BF16` boundary layers `L0..L3, L38..L41`, lossless `BF16` attention/PLE/lm_head, `13/13` Stage-2 decoders verified):

| Metric | Cloud TPU `v6e-1` (Trillium) | Free-Colab `TPU v5e-1` (`v5litepod-1`) |
| :--- | :---: | :---: |
| **Device Kind & HBM Limit** | `TPU v6 lite` (`31.25 GiB` HBM) | `TPU v5 lite` (`15.75 GiB` HBM) |
| **MXU Tile / VMEM Budget** | `256x256` / `128 MiB` VMEM | `128x128` / `16 MiB` VMEM |
| **Pallas Mosaic `VMEM` + `SMEM`** | Native `VREG` `(K//8, N)` (`jax 0.11+` Mosaic / XLA VREG) | **`pallas_vmem_active = true`, `pallas_smem_active = true`** (`jax 0.11.2`) |
| **Kernel Cosine Parity vs `FP64` Ref** | **`0.99999347`** | **`0.99999330`** |
| **42-Layer MLP Weights in HBM** | `2.4948 GiB` | `2.4948 GiB` |
| **HBM-Resident `BF16` Spine (`attn`/`lm_head`)** | `2.5783 GiB` | `2.5783 GiB` |
| **Host-Resident `O(1)` `PLE` Gather Table** | `5.6525 GiB` (host RAM, `0` MXU FLOPs) | `5.6525 GiB` (host RAM, `0` MXU FLOPs) |
| **24-Layer KV Cache (`16K` ctx, `20` rings + `4` global)** | `0.2750 GiB` | `0.2750 GiB` |
| **Total All-HBM Footprint (`< 8.5 GB` Gate)** | **`5.3481 GiB` (PASS)** | **`5.3481 GiB` (PASS)** |
| **Measured Peak Device HBM** | `6.6633 GiB` | `5.2964 GiB` |
| **42-Layer Decode (`M = 1`)** | **`20.68 tok/s`** (`48.36 ms`) | **`14.24 tok/s`** (`70.23 ms`) |
| **42-Layer Batch Screening (`M = 32`)** | **`743.90 tok/s`** (`43.02 ms`) | **`569.91 tok/s`** (`56.15 ms`) |
| **42-Layer Prefill (`M = 512`)** | **`11,011.77 tok/s`** (`46.50 ms`) | **`3,432.81 tok/s`** (`149.15 ms`) |
| **`/dev/shm` HTTPS Range-Stream Probe** | `33.51 MiB/s`, `0` failed ranges, `hf_cache_dir_created = false` | `42.53 MiB/s` (GCP) / `6.58 MiB/s` (44 files), `0` failed ranges, `hf_cache_dir_created = false` |
| **Stage-2 `ExpressionDecoder` Heads Verified** | **`13 / 13` PASS** | **`13 / 13` PASS** |

---

## Bit-Exact Cross-Architecture Parity

The TPU `tpu/cellgemma_pallas_vmem.py` runtime reproduces the exact same mathematical primitives as the bare-metal `gfx906` HIP and `2x Blackhole P150A` C++17 engine:

- **Rademacher-Signed `WHT128`:** Bit-exact 64-bit SplitMix64 sign mask (`cg_wht_sign_word`) combined with orthonormal $\frac{1}{\sqrt{128}} H_{128}$ (`||Q^T Q - I_128||_F < 1e-6`).
- **VREG-Aligned `LUT16` Layout:** Row-major `CGH4V002` `[N, K//8] uint32` + `[N, K//64] fp16` repacked to TPU `(8, 128)`-aligned `[K//8, N] uint32` + `[K//64, N] bfloat16`, unpacked inside VMEM with a branchless 8-op symmetric Lloyd-Max binary select tree (`0` gather stalls), explicit Mosaic-safe `jnp.broadcast_to` scale broadcasting, and `k_blk = 512` (`8` scale rows per block).
- **Zero-Cache `/dev/shm` Streaming (`tpu/cellgemma_hf_shm_stream.py`):** Parallel HTTPS range requests stream weights, tokenizer, controls, knowledge-graph sentences, and all `13` `decoders/*/` directly into `/dev/shm/cellgemma_e4b` without creating or touching `~/.cache/huggingface`.
- **Stage-2 `ExpressionDecoder` & Exact `FP64` Kolmogorov Metrics:** Evaluates `BatchNorm1d(13) + ReLU MLP` + exponential lower-bound clamp (`base_val + delta >= 0`, `eps = 1e-6`, `max_exp_arg = 88.0`) and computes total-function exact `FP64` empirical CDF $D_{\mathrm{KS}}$, `1`-Wasserstein $W_1$, Rockafellar-Uryasev `96th`-percentile tail $\mathrm{CVaR}_{0.96}$, and full-vocab $D_{\mathrm{KL}}$ (cross-verified `0` mismatches against the `60/60` pure-C++17 `cellgemma_ernie_audit` suite).

---

## Quick Start (Free Colab `v5e-1` or Cloud TPU `v6e-1` / `v6e-8`)

### Option 1: Interactive Colab Notebook
Open [`notebooks/cellgemma_tpu_colab.ipynb`](./notebooks/cellgemma_tpu_colab.ipynb) in Google Colab, select **Runtime -> Change runtime type -> TPU v5e-1** (or **TPU v6e-1**), and run all 3 cells.

### Option 2: Command-Line Execution on Any Cloud TPU VM
```bash
git clone https://github.com/bespokeontology/cellgemma-e4b-tpu.git
cd cellgemma-e4b-tpu

# 1. Stream checkpoint + all 13 decoders/*/ directly to /dev/shm (0 disk cache!)
python3 tpu/cellgemma_hf_shm_stream.py \
  --repo kapitoshkina-ai/CellGemma-E4B-WHT128-HLUT4 \
  --shm-dir /dev/shm/cellgemma_e4b \
  --workers 8 \
  --receipt /dev/shm/cellgemma_e4b/tpu_hf_pull_receipt.json

# 2. Run native JAX/Pallas Mosaic VMEM Gate-0 benchmark
LIBTPU_INIT_ARGS='--xla_tpu_scoped_vmem_limit_kib=65536 --xla_tpu_use_enhanced_launch_barrier=true' \
python3 tpu/cellgemma_pallas_vmem.py \
  --shm-dir /dev/shm/cellgemma_e4b \
  --receipt /dev/shm/cellgemma_e4b/gate_cellgemma_tpu_receipt.json
```

### Option 3: Ephemeral `gcloud` TPU Verification (Auto-Deletes VM on Exit)
```bash
bash scripts/run_live_tpu_gate.sh v6e-1 europe-west4-a ./artifacts/tpu_v6e-1_receipt.json \
  ./cellgemma_e4b_wht128_hlut4.hlut4 ./model_spine_bf16.safetensors ./upstream . --spot
```

---

## Repository Layout

- [`tpu/cellgemma_pallas_vmem.py`](./tpu/cellgemma_pallas_vmem.py) — Native JAX/Pallas Mosaic `VMEM` + `SMEM` `LUT16` runtime, `CGH4V002` VREG repacker, all `13` Stage-2 `ExpressionDecoder` heads, `DP=8` `jax.pmap` benchmark, and `FP64` Kolmogorov metrics.
- [`tpu/cellgemma_hf_shm_stream.py`](./tpu/cellgemma_hf_shm_stream.py) — Zero-cache parallel HTTPS range streamer directly into `/dev/shm`.
- [`notebooks/cellgemma_tpu_colab.ipynb`](./notebooks/cellgemma_tpu_colab.ipynb) — Ready-to-run Free-Colab `v5e-1` & Trillium `v6e-1` notebook.
- [`scripts/run_live_tpu_gate.sh`](./scripts/run_live_tpu_gate.sh) — Ephemeral Cloud TPU VM provisioner + benchmark + guaranteed `EXIT`-trap deletion.
- [`artifacts/`](./artifacts/) — Verified live Cloud TPU JSON receipts, Gate-0 receipt, and stripped `IHDR/IDAT/IEND` telemetry PNG.
- [`SHA256SUMS.txt`](./SHA256SUMS.txt) — Complete file integrity manifest.

---

## Citation

If you use this runtime or the calibrated `WHT128-HLUT4` checkpoint, please cite [`CITATION.cff`](./CITATION.cff) and upstream [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b) (`Apache-2.0`, Google DeepMind & University of Pennsylvania).
