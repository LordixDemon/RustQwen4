# RustQwen4

High-performance pure-Rust + custom CUDA (`sm_89` RTX 4090) inference engine for **Qwen4-35B-A3B** supporting single-GPU and dual-GPU tensor parallelism, native `NVFP4` & GGUF K/I-quant kernels, Multi-Token Prediction (MTP) speculative decoding, native Vision (`mmproj-BF16`), `256K` (`Q8_KV`) context, Prefix Caching, and an OpenAI-compatible HTTP server with a LAN Web Studio.

## Key Capabilities

- **Full Qwen4-35B-A3B Architecture:** 40 layers (30 Gated DeltaNet recurrent layers + 10 QSA sparse full-attention layers), 256-expert MoE (top-8 + shared expert), Hyper-Connections (4× residual streams), and Per-Layer Embeddings (`PLE`) streamed from host RAM `mmap` with asynchronous page-cache pre-warming.
- **Native Custom CUDA Kernels (`cuda/`):**
  - `NVFP4` (FP4 E2M1 + per-16 FP8 E4M3 block scales) fused 9-slot MoE & dense GEMV kernels (`gemv_nvfp4.cu`).
  - Native `__dp4a` GGUF K-Quant & I-Quant kernels: `Q4_K`, `Q5_K`, `Q6_K` SOA repack, `IQ4_NL`, `IQ4_XS` with register `__byte_perm` (`PRMT`) LUT, plus fused `Q6_K` Hyper-Connection kernel (`gemv_kquant.cu`).
  - `Q8_0` SOA & `BF16` GEMV, fused Hyper-Connection / PLE dilated conv1d (`hc_ple_kernels.cu`), and Gated DeltaNet recurrent kernels (`deltanet_kernels.cu`).
  - **Per-head `Q8_KV` (`int8` + FP16 scale) KV Cache + `BF16` QSA Pool Cache + 128-slot Ring Raw Cache** (`attention_kernels.cu`): fits full **262,144 (`256K`) context + 256/256 experts + MTP + BF16 Vision** on a **single 24 GiB RTX 4090** while keeping GPU 1 completely free.
  - **2-GPU PCIe BAR1 P2P AllReduce inside CUDA Graphs** (`p2p_comm.cu`, `~19.6 us` per AllReduce, zero host sync).
  - **Zero-Copy Pinned DDR5 (`cudaHostAllocMapped`)** support for `token_embd`, MoE overflow, and BF16 ViT Vision weights on 1-GPU deployments while keeping CUDA Graphs active.
- **MTP Speculative Decoding (`blk.40` embedded GGUF or NVFP4/Q8_0 sidecar):** O(1) VRAM rollback for DeltaNet/PLE states, exact speculative rejection sampling for stochastic generation (`T > 0`), and GPU Top-32 warp-shuffle logits extraction.
- **Native Vision (`mmproj-BF16.gguf`):** 27-layer ViT encoder (`vision_kernels.cu`), 3D IMRoPE (`[11, 11, 10, 0]`), `rope_delta` post-image decode compatibility with CUDA Graphs, and FNV-1a image embedding caching.
- **Prefix Cache (VRAM + Host RAM Archive):** Checkpoint snapshots of KV, DeltaNet states, PLE history, and QSA ring buffers with automatic LRU archival in DDR5 RAM (up to 16.9× faster TTFT on long-context follow-ups).
- **OpenAI API & LAN Web Studio (`web/`):** `/v1/chat/completions` (SSE streaming, multimodal `image_url`, `<think>` reasoning split), `/v1/models`, `/api/status`, `/api/benchmarks`, live GPU telemetry, chat playground with image paste/drag-and-drop.

## Verified Benchmarks

Measured on NVIDIA RTX 4090 (24 GiB GDDR6X, CUDA Graphs enabled):

| Configuration | GPUs | Context | Prefill (`pp128`) | Decode (`tg128`) | Latency | MTP Accept | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| **Full NVFP4 + MTP-Q8_0** | 2× 4090 | 256K | 2,406 tok/s | **535.4 tok/s** | 1.87 ms/tok | 82.3% | Peak 2-GPU single-stream throughput |
| **Full NVFP4 + MTP-NVFP4** | 2× 4090 | 256K | 2,406 tok/s | **533.1 tok/s** | 1.88 ms/tok | 82.3% | 9.9 GiB/GPU weights |
| **Unsloth `UD-Q4_K_XL` + MTP-Q8_0** | 2× 4090 | 256K | 1,945 tok/s | **453.2 tok/s** | 2.21 ms/tok | 71.3% | Native K-Quant (`KLD 0.0375`) |
| **Full NVFP4 + MTP-NVFP4 (`Q8_KV` + Vision)** | **1× 4090** | **256K** | **2,195 tok/s** | **403.1 tok/s** | **2.48 ms/tok** | **80.6%** | **256/256 VRAM · GPU 1 100% free** |
| **Unsloth `UD-IQ4_XS` + embedded `blk.40` MTP** | **1× 4090** | **256K** | **1,535 tok/s** | **349.5 tok/s** | **2.86 ms/tok** | **83.3%** | **256/256 VRAM · 95.2% of BF16 · GPU 1 free** |
| **Full NVFP4 (pure decode, no MTP)** | 1× 4090 | 256K | 2,257 tok/s | 265.4 tok/s | 3.77 ms/tok | — | Pure single-token decode |

## Requirements

- Linux x86_64 with NVIDIA CUDA Toolkit (`nvcc`, `cudart`, `cublas`, `cublasLt`)
- Rust toolchain (edition 2024)
- NVIDIA GPU (`sm_89` RTX 4090 default; override via `CUDA_ARCH=sm_86`, `sm_90`, etc.)

## Build & Test

```bash
cargo build --release
cargo test --release
```

To target a different CUDA compute capability:

```bash
CUDA_ARCH=sm_90 cargo build --release
```

## Quick Start

### 1. Run OpenAI API + LAN Web Studio

```bash
# Single RTX 4090: 256K Q8_KV + Vision + MTP + Prefix Cache (leaves GPU 1 free)
CUDA_VISIBLE_DEVICES=0 ./target/release/qwen4-engine serve \
  --model ./models/qwen4-35b-a3b-uncensored/nvfp4/Qwen4-35B-A3B-Uncensored-from-BF16.nvfp4 \
  --mtp ./models/qwen4-35b-a3b-uncensored/nvfp4/mtp-MoE-from-BF16.nvfp4 \
  --mmproj ./models/qwen4-35b-a3b-uncensored/q8_0/mmproj-Qwen4-35B-A3B-Uncensored-BF16.gguf \
  --gpus 1 --max-seq 262144 --mtp-draft 2 --bind 0.0.0.0:8890
```

Or use the included profile launcher script (`QWEN4_MODELS_DIR` defaults to `./models`):

```bash
QWEN4_MODELS_DIR=/path/to/models QWEN4_PROFILE=nvfp4_1gpu ./scripts/lan_server.sh start
# Profiles: nvfp4_1gpu, ud_iq4_xs_1gpu, ud_iq4_xs_q8mtp_1gpu, ud_q4_k_xl_1gpu, ud_q4_k_xl, nvfp4_uncensored
```

### 2. Benchmark & Quantize

```bash
# Benchmark 1x or 2x GPU
./target/release/qwen4-engine bench --model /path/to/model.gguf --gpus 1 --max-seq 262144 --cuda-graphs --mtp-draft 2

# Convert BF16/Q8_0 GGUF to native NVFP4 container on GPU
./target/release/qwen4-engine quantize-nvfp4 --input /path/to/model.gguf --output /path/to/model.nvfp4
```

### 3. OpenAI-Compatible API Example

```bash
curl http://localhost:8890/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"Write a lock-free ring buffer in Rust."}],"max_tokens":512,"temperature":0.7}'
```

## Project Layout

```text
├── build.rs              # Compiles CUDA sm_89 kernels into static libqwen4_cuda.a
├── cuda/                 # Custom CUDA kernels (NVFP4, K/I-quant, Q8_0, BF16, Q8_KV QSA, DeltaNet, HC/PLE, P2P, ViT)
├── src/                  # Pure-Rust runtime (engine, weights, gguf, nvfp4_file, vision, ple_table, server, tests)
├── web/                  # Embedded LAN Web Studio UI (index.html, app.js, styles.css)
└── scripts/lan_server.sh # Multi-profile server launcher
```
