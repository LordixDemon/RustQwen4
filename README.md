# RustQwen4

High-performance pure-Rust + custom CUDA (`sm_89` RTX 4090) inference engine for **Qwen4-35B-A3B** on **Linux and Windows**, supporting single-GPU and dual-GPU tensor parallelism, native `NVFP4` & GGUF K/I-quant kernels, Multi-Token Prediction (MTP) speculative decoding, native Vision (`mmproj-BF16`), **`384K+` (`393,216`–`1M`)** context via automatic Zero-Copy DDR5 QSA KV + 1-layer VRAM prefill staging, 6-level reasoning effort (`off`–`ultra`), OpenAI `tools`/`tool_calls` streaming, Prefix Caching, and an OpenAI-compatible HTTP server with a live LAN Web Studio.

## Key Capabilities

- **Full Qwen4-35B-A3B Architecture:** 40 layers (30 Gated DeltaNet recurrent layers + 10 QSA sparse full-attention layers), 256-expert MoE (top-8 + shared expert), Hyper-Connections (4× residual streams), and Per-Layer Embeddings (`PLE`) streamed from host RAM `mmap` with asynchronous page-cache pre-warming.
- **Native Custom CUDA Kernels (`cuda/`):**
  - `NVFP4` (FP4 E2M1 + per-16 FP8 E4M3 block scales) fused 9-slot MoE, grouped Tensor-Core-ready prefill, & dense GEMV kernels (`gemv_nvfp4.cu`).
  - Native `__dp4a` GGUF K-Quant & I-Quant kernels: `Q4_K`, `Q5_K`, `Q6_K` SOA repack, `IQ4_NL`, `IQ4_XS` with register `__byte_perm` (`PRMT`) LUT, plus fused `Q6_K` Hyper-Connection kernel (`gemv_kquant.cu`).
  - `Q8_0` SOA & `BF16` GEMV, fused Hyper-Connection / PLE dilated conv1d (`hc_ple_kernels.cu`), and Gated DeltaNet recurrent kernels (`deltanet_kernels.cu`).
  - **8-Head GQA-Grouped SMEM FlashAttention + Exact >2K QSA Indexer (`attention_kernels.cu`):**
    - Both `prefill` and Split-KV `decode` group all 8 query heads sharing a KV head into one CTA (`TILE=8` in `4 KiB` shared memory), cutting KV/PCIe reads **8×** while preserving bit-exact FP32 + fused `Q8_1` output parity.
    - Exact 1-thread-per-pool QSA scoring up to `n_pools <= 2048` and interleaved warp-striped Top-4/thread candidate selection above `8K` tokens.
  - **Automatic Hybrid VRAM / Zero-Copy DDR5 QSA KV (`256K`–`384K`–`1M` context):**
    - On 2× GPU or high-VRAM rigs (or `<= 128K`–`256K` when all experts fit), KV stays 100% in VRAM.
    - When a large `--max-seq` (e.g. **`393,216` / `384K`** or `512K+`) on a single 24 GiB GPU would otherwise evict MoE experts, the engine automatically places `Q8_KV` in Zero-Copy pinned DDR5 (`4.16 GiB` RAM at `384K`) while keeping **256/256 experts (`18.30 GiB`) + QSA pool indexer (`0.26 GiB`) + a shared 1-layer VRAM prefill staging buffer (`0.38 GiB`)** in VRAM—preserving full `1,008 GB/s` GDDR6X prefill speed, CUDA Graphs, embedded MTP, and Vision with `~1.7–2.1 GiB` free VRAM headroom on Windows WDDM.
  - **2-GPU PCIe BAR1 P2P AllReduce inside CUDA Graphs** (`p2p_comm.cu`, `~19.6 us` per AllReduce, zero host sync).
  - **Zero-Copy Pinned DDR5 (`cudaHostAllocMapped`)** support for `token_embd`, MoE overflow, KV cache, and BF16 ViT Vision weights on 1-GPU deployments while keeping CUDA Graphs active.
- **MTP Speculative Decoding (`blk.40` embedded GGUF/NVFP4 or sidecar):** O(1) VRAM rollback for DeltaNet/PLE states, `kv_only` fast path for MTP KV sync, exact speculative rejection sampling (`T > 0`), and GPU Top-32 warp-shuffle logits extraction.
- **6-Level Reasoning Effort (`off | low | high | xhigh | max | ultra`) & Anti-Loop Protection:**
  - Native Qwen4 prompt template (`Reasoning effort is set to <off|low|high|xhigh>.`) for `off`–`xhigh`.
  - Engine-native s1 Budget Forcing for `max` (1 self-verification pass) and `ultra` (3 passes + `2048`-token floor standalone; tool-aware `1` pass + `256`-token floor + `12288` cap for multi-step coding agents).
  - O(1) Cyrillic/Latin bitset matching against the active `<think>` trace (matches continuation language to the model's actual thinking trace), `presence_penalty = 0.5` in thinking mode, and a fast token-ID n-gram repetition loop detector that cleanly auto-closes `</think>` if a loop ever starts.
- **Native Vision (`mmproj-BF16.gguf`):** 27-layer ViT encoder (`vision_kernels.cu`), 3D IMRoPE (`[11, 11, 10, 0]`), `rope_delta` post-image decode compatibility with CUDA Graphs, and FNV-1a image embedding caching.
- **Prefix Cache (VRAM + Host RAM Archive):** Checkpoint snapshots of KV (supporting both VRAM and Zero-Copy DDR5 KV), DeltaNet states, PLE history, and QSA ring buffers with automatic LRU archival in DDR5 RAM (sub-second TTFT on `53K+` follow-ups and session switches).
- **OpenAI API, Coding Agent Tool Calls & LAN Web Studio (`web/`):**
  - `/v1/chat/completions` with tag-safe SSE streaming (`delta.reasoning_content`, `delta.content`, `delta.tool_calls`, `finish_reason: "tool_calls"`), OpenAI `tools` / `role: "tool"` / `role: "developer"`, `reasoning_effort`, multimodal `image_url`, explicit `context_length_exceeded` & `max_tokens` bounds clamping.
  - `/v1/models`, `/api/status`, `/api/benchmarks`, live GPU telemetry (updates every 1 s even while busy on 1-GPU setups; protects BAR1 P2P spinlocks on 2-GPU setups), cross-platform LAN IP detection (Linux + Windows), and interactive Web Studio chat with reasoning-effort selector & image paste/drag-and-drop.

## Verified Benchmarks

Measured on NVIDIA RTX 4090 (24 GiB GDDR6X, CUDA Graphs enabled):

| Configuration | Platform / GPUs | Context | Prefill | Decode | Latency | MTP Accept | Notes |
|---|---|---:|---:|---:|---:|---:|---|
| **Full NVFP4 + MTP-Q8_0** | Linux · 2× 4090 | 256K | 2,406 tok/s (`pp128`) | **535.4 tok/s** | 1.87 ms/tok | 82.3% | Peak 2-GPU single-stream throughput |
| **Full NVFP4 + MTP-NVFP4** | Linux · 2× 4090 | 256K | 2,406 tok/s (`pp128`) | **533.1 tok/s** | 1.88 ms/tok | 82.3% | 9.9 GiB/GPU weights |
| **Unsloth `UD-Q4_K_XL` + MTP-Q8_0** | Linux · 2× 4090 | 256K | 1,945 tok/s (`pp128`) | **453.2 tok/s** | 2.21 ms/tok | 71.3% | Native K-Quant (`KLD 0.0375`) |
| **Unbound v1.2 `NVFP4` + embedded `blk.40` MTP (`ultra` + `tools`)** | **Win11 · 1× 4090** | **384K** | **2,812.6 tok/s** (`53K` cold) | **409.8 tok/s** (short) / **299.7 tok/s** (`53K`) | 2.44–3.34 ms/tok | 77–95% | **256/256 VRAM · Zero-Copy DDR5 KV + 0.38 GiB VRAM stage · 100% 53K needle recall** |
| **Unbound v1.2 `NVFP4` (`53K` Prefix Cache / RAM Snapshot restore)** | **Win11 · 1× 4090** | **384K** | **0.30–0.40 s TTFT** (`99.9%` hit) | **280–286 tok/s** | 3.50 ms/tok | 96–100% | Instant multi-turn & session switch at 53K tokens |
| **Full NVFP4 + MTP-NVFP4 (`Q8_KV` + Vision)** | Linux · 1× 4090 | 256K | 2,195 tok/s (`pp128`) | **403.1 tok/s** | 2.48 ms/tok | 80.6% | 256/256 VRAM · GPU 1 100% free |
| **Unsloth `UD-IQ4_XS` + embedded `blk.40` MTP** | Linux · 1× 4090 | 256K | 1,535 tok/s (`pp128`) | **349.5 tok/s** | 2.86 ms/tok | 83.3% | 256/256 VRAM · 95.2% of BF16 · GPU 1 free |
| **Full NVFP4 (pure decode, no MTP)** | Linux · 1× 4090 | 256K | 2,257 tok/s (`pp128`) | 265.4 tok/s | 3.77 ms/tok | — | Pure single-token decode |

## Requirements

- **OS:** Linux x86_64 or Windows 10/11 x64 (MSVC toolchain)
- **CUDA:** NVIDIA CUDA Toolkit (`nvcc`, `cudart`, `cublas`, `cublasLt`; verified with CUDA 12.x / 13.x)
- **Rust:** Rust toolchain (edition 2024)
- **GPU:** NVIDIA GPU (`sm_89` RTX 4090 default; override via `CUDA_ARCH=sm_86`, `sm_90`, etc.)

## Build & Test

```bash
cargo build --release
cargo test --release
```

To target a different CUDA compute capability:

```bash
# Linux / bash
CUDA_ARCH=sm_90 cargo build --release

# Windows PowerShell
$env:CUDA_ARCH = "sm_90"; cargo build --release
```

## Quick Start

### 1. Download & Quantize Models (Optional Helpers)

```bash
# Download Unbound v1.2 Q8_0 (coding + uncensored) & Vision mmproj
python scripts/download_unbound.py

# Or download SC117 surgical abliterated UD-Q8_K_XL
python scripts/download_sc117.py

# Convert Q8_0 / BF16 GGUF (with embedded blk.40 MTP) to native NVFP4 on GPU (~35s on RTX 4090)
./target/release/qwen4-engine quantize-nvfp4 \
  --input ./models/unbound-v1.2-q8/Qwen4-35B-A3B-Unbound-Q8_0-00001-of-00002.gguf \
  --output ./models/unbound-v1.2-q8/Qwen4-35B-A3B-Unbound-v1.2.nvfp4
```

### 2. Run OpenAI API + LAN Web Studio

**Windows (PowerShell — 1× RTX 4090, 384K context, Zero-Copy DDR5 KV + VRAM stage):**

```powershell
# Start detached in background (default max_seq=393216 / 384K)
.\scripts\lan_server.ps1 -Action start -Profile unbound_nvfp4_1gpu

# Override context window (e.g. 512K) or check status/logs/stop
.\scripts\lan_server.ps1 -Action start -Profile unbound_nvfp4_1gpu -MaxSeq 524288
.\scripts\lan_server.ps1 -Action status
.\scripts\lan_server.ps1 -Action logs
.\scripts\lan_server.ps1 -Action stop
```

**Linux (`bash` — 1× or 2× GPU):**

```bash
# 1x RTX 4090 (384K Unbound v1.2 NVFP4 + embedded MTP + Vision)
QWEN4_MODELS_DIR=/path/to/models QWEN4_PROFILE=unbound_nvfp4_1gpu ./scripts/lan_server.sh start

# Or run the binary directly
CUDA_VISIBLE_DEVICES=0 ./target/release/qwen4-engine serve \
  --model ./models/unbound-v1.2-q8/Qwen4-35B-A3B-Unbound-v1.2.nvfp4 \
  --mmproj ./models/unbound-v1.2-q8/mmproj-BF16.gguf \
  --gpus 1 --max-seq 393216 --mtp-draft 2 --bind 0.0.0.0:8890
```

Available launcher profiles (`lan_server.sh` & `lan_server.ps1`):
- **Unbound v1.2 (coding + uncensored):** `unbound_nvfp4_1gpu` (`unbound`, `coder` — `384K` default), `unbound_nvfp4_2gpu`, `unbound_q8_2gpu`, `unbound_q8_1gpu`
- **SC117 (surgical abliterated):** `sc117_nvfp4_1gpu` (`sc117`), `sc117_nvfp4_2gpu`, `sc117_ud_q8_2gpu`, `sc117_ud_q8_1gpu`
- **Unsloth / BF16-NVFP4:** `nvfp4_1gpu`, `ud_iq4_xs_1gpu`, `ud_iq4_xs_q8mtp_1gpu`, `ud_q4_k_xl_1gpu`, `ud_q4_k_xl`, `nvfp4_uncensored`

Live telemetry & Web Studio are served on `http://127.0.0.1:8890` (and your machine's LAN IP, e.g. `http://<lan-ip>:8890`, with raw JSON telemetry at `/api/status`).

### 3. Benchmark

```bash
./target/release/qwen4-engine bench --model /path/to/model.nvfp4 --gpus 1 --max-seq 393216 --cuda-graphs --mtp-draft 2
```

### 4. OpenAI-Compatible API Example (Reasoning Effort + Streaming + Tools)

```bash
curl http://localhost:8890/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-unbound-v1.2-ultra",
    "reasoning_effort": "ultra",
    "stream": true,
    "messages": [{"role": "user", "content": "Write a lock-free ring buffer in Rust."}],
    "max_tokens": 4096
  }'
```

Supported `reasoning_effort` values: `off`, `low`, `high`, `xhigh`, `max`, `ultra` (optional per-request overrides: `thinking_passes`, `min_thinking_tokens`, `max_thinking_tokens`, `preserve_thinking`).

## Project Layout

```text
├── build.rs                    # Compiles CUDA sm_89 kernels (Linux + Windows MSVC) into static qwen4_cuda lib
├── cuda/                       # Custom CUDA kernels (NVFP4, K/I-quant, Q8_0, BF16, GQA-8 Q8_KV QSA, DeltaNet, HC/PLE, P2P, ViT)
├── src/                        # Pure-Rust runtime (engine, weights, gguf, nvfp4_file, vision, ple_table, sampler, tokenizer, server, tests)
├── web/                        # Embedded LAN Web Studio UI (index.html, app.js, styles.css)
└── scripts/
    ├── lan_server.sh           # Linux multi-profile server launcher
    ├── lan_server.ps1          # Windows PowerShell multi-profile server launcher
    ├── download_unbound.py     # Unbound v1.2 Q8_0 + mmproj downloader (with NTFS PLE shard hardlink reuse)
    └── download_sc117.py       # SC117 UD-Q8_K_XL + MTP + mmproj downloader
```
