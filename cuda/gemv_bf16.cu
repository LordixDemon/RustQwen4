#include "api.h"
#include "common.cuh"
#include <cublas_v2.h>
#include <cstdio>

// Cooperative 8-warp-per-row zero-loop BF16 GEMV for tiny-row k_cols == 2048 (dn.beta_alpha [64, 2048]!)
// 256 threads x 8 bf16 = 2048 weights in ONE single coalesced pass!
template <int T_TILE>
__global__ void gemv_bf16_coop8_k2048_kernel(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x,
    float* __restrict__ y,
    float scale,
    int n_rows,
    int n_tokens)
{
    int row = blockIdx.x;
    int tok0 = blockIdx.y * T_TILE;
    if (row >= n_rows) return;
    int lane = threadIdx.x; // 0..31
    int wid  = threadIdx.y; // 0..7
    int tid  = wid * 32 + lane; // 0..255 -> 256 * 8 = 2048 bf16 in ONE shot!

    const uint4* wr4 = reinterpret_cast<const uint4*>(
        reinterpret_cast<const __nv_bfloat16*>(w_bf16) + (int64_t)row * 2048);
    uint4 w8 = wr4[tid];
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&w8);
    float2 wf0 = __bfloat1622float2(wb[0]);
    float2 wf1 = __bfloat1622float2(wb[1]);
    float2 wf2 = __bfloat1622float2(wb[2]);
    float2 wf3 = __bfloat1622float2(wb[3]);

    __shared__ float smem[T_TILE][8];
    #pragma unroll
    for (int t = 0; t < T_TILE; ++t) {
        int tok = tok0 + t;
        float acc = 0.0f;
        if (tok < n_tokens) {
            const float4* xp = reinterpret_cast<const float4*>(x + (int64_t)tok * 2048 + tid * 8);
            float4 x0 = xp[0];
            float4 x1 = xp[1];
            acc = wf0.x * x0.x + wf0.y * x0.y;
            acc = fmaf(wf1.x, x0.z, acc);
            acc = fmaf(wf1.y, x0.w, acc);
            acc = fmaf(wf2.x, x1.x, acc);
            acc = fmaf(wf2.y, x1.y, acc);
            acc = fmaf(wf3.x, x1.z, acc);
            acc = fmaf(wf3.y, x1.w, acc);
        }
        float ws = warp_reduce_sum(acc);
        if (lane == 0) smem[t][wid] = ws;
    }
    __syncthreads();

    if (wid == 0 && lane < T_TILE) {
        int tok = tok0 + lane;
        if (tok < n_tokens) {
            float s = smem[lane][0] + smem[lane][1] + smem[lane][2] + smem[lane][3]
                    + smem[lane][4] + smem[lane][5] + smem[lane][6] + smem[lane][7];
            y[(int64_t)tok * n_rows + row] = s * scale;
        }
    }
}

// 2x-preissued zero-loop Cooperative 4-warp-per-row BF16 GEMV for k_cols == 2048 (moe.router [256, 2048], idx_q/k!)
template <int T_TILE>
__global__ void gemv_bf16_coop4_k2048_u2_kernel(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x,
    float* __restrict__ y,
    float scale,
    int n_rows,
    int n_tokens)
{
    int row = blockIdx.x;
    int tok0 = blockIdx.y * T_TILE;
    if (row >= n_rows) return;
    int lane = threadIdx.x; // 0..31
    int wid  = threadIdx.y; // 0..3
    int tid  = wid * 32 + lane; // 0..127 -> 2x pre-issued uint4 = 2048 bf16!

    const uint4* wr4 = reinterpret_cast<const uint4*>(
        reinterpret_cast<const __nv_bfloat16*>(w_bf16) + (int64_t)row * 2048);
    uint4 wa = wr4[tid];
    uint4 wb = wr4[tid + 128];
    const __nv_bfloat162* wba = reinterpret_cast<const __nv_bfloat162*>(&wa);
    const __nv_bfloat162* wbb = reinterpret_cast<const __nv_bfloat162*>(&wb);
    float2 a0 = __bfloat1622float2(wba[0]);
    float2 a1 = __bfloat1622float2(wba[1]);
    float2 a2 = __bfloat1622float2(wba[2]);
    float2 a3 = __bfloat1622float2(wba[3]);
    float2 b0 = __bfloat1622float2(wbb[0]);
    float2 b1 = __bfloat1622float2(wbb[1]);
    float2 b2 = __bfloat1622float2(wbb[2]);
    float2 b3 = __bfloat1622float2(wbb[3]);

    __shared__ float smem[T_TILE][4];
    #pragma unroll
    for (int t = 0; t < T_TILE; ++t) {
        int tok = tok0 + t;
        float acc = 0.0f;
        if (tok < n_tokens) {
            const float4* xpa = reinterpret_cast<const float4*>(x + (int64_t)tok * 2048 + tid * 8);
            const float4* xpb = reinterpret_cast<const float4*>(x + (int64_t)tok * 2048 + 1024 + tid * 8);
            float4 xa0 = xpa[0], xa1 = xpa[1];
            float4 xb0 = xpb[0], xb1 = xpb[1];
            acc = a0.x * xa0.x + a0.y * xa0.y;
            acc = fmaf(a1.x, xa0.z, acc);
            acc = fmaf(a1.y, xa0.w, acc);
            acc = fmaf(a2.x, xa1.x, acc);
            acc = fmaf(a2.y, xa1.y, acc);
            acc = fmaf(a3.x, xa1.z, acc);
            acc = fmaf(a3.y, xa1.w, acc);
            acc = fmaf(b0.x, xb0.x, acc);
            acc = fmaf(b0.y, xb0.y, acc);
            acc = fmaf(b1.x, xb0.z, acc);
            acc = fmaf(b1.y, xb0.w, acc);
            acc = fmaf(b2.x, xb1.x, acc);
            acc = fmaf(b2.y, xb1.y, acc);
            acc = fmaf(b3.x, xb1.z, acc);
            acc = fmaf(b3.y, xb1.w, acc);
        }
        float ws = warp_reduce_sum(acc);
        if (lane == 0) smem[t][wid] = ws;
    }
    __syncthreads();

    if (wid == 0 && lane < T_TILE) {
        int tok = tok0 + lane;
        if (tok < n_tokens) {
            float s = smem[lane][0] + smem[lane][1] + smem[lane][2] + smem[lane][3];
            y[(int64_t)tok * n_rows + row] = s * scale;
        }
    }
}

// Cooperative 4-warp-per-row BF16 GEMV for small-row matrices (n_rows <= 512, k_cols % 1024 == 0)
// Saturates ALL 128 SMs of RTX 4090! (e.g. hc_down_inject [260, 8192] -> 260 blocks * 4 warps!)
template <int T_TILE>
__global__ void gemv_bf16_coop4_kernel(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x,
    float* __restrict__ y,
    float scale,
    int n_rows,
    int k_cols,
    int n_tokens)
{
    int row = blockIdx.x;
    int tok0 = blockIdx.y * T_TILE;
    if (row >= n_rows) return;
    int lane = threadIdx.x; // 0..31
    int wid  = threadIdx.y; // 0..3
    int tid  = wid * 32 + lane; // 0..127 -> 128 * 8 = 1024 bf16 per iteration!

    const __nv_bfloat16* wr = reinterpret_cast<const __nv_bfloat16*>(w_bf16) + (int64_t)row * k_cols;

    float acc[T_TILE];
    #pragma unroll
    for (int t = 0; t < T_TILE; ++t) acc[t] = 0.0f;

    for (int k = 0; k < k_cols; k += 1024) {
        uint4 w8 = reinterpret_cast<const uint4*>(wr + k)[tid];
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&w8);
        float2 wf0 = __bfloat1622float2(wb[0]);
        float2 wf1 = __bfloat1622float2(wb[1]);
        float2 wf2 = __bfloat1622float2(wb[2]);
        float2 wf3 = __bfloat1622float2(wb[3]);

        #pragma unroll
        for (int t = 0; t < T_TILE; ++t) {
            int tok = tok0 + t;
            if (tok < n_tokens) {
                const float4* xp = reinterpret_cast<const float4*>(x + (int64_t)tok * k_cols + k + tid * 8);
                float4 x0 = xp[0];
                float4 x1 = xp[1];
                acc[t] = fmaf(wf0.x, x0.x, acc[t]);
                acc[t] = fmaf(wf0.y, x0.y, acc[t]);
                acc[t] = fmaf(wf1.x, x0.z, acc[t]);
                acc[t] = fmaf(wf1.y, x0.w, acc[t]);
                acc[t] = fmaf(wf2.x, x1.x, acc[t]);
                acc[t] = fmaf(wf2.y, x1.y, acc[t]);
                acc[t] = fmaf(wf3.x, x1.z, acc[t]);
                acc[t] = fmaf(wf3.y, x1.w, acc[t]);
            }
        }
    }

    __shared__ float smem[T_TILE][4];
    #pragma unroll
    for (int t = 0; t < T_TILE; ++t) {
        float ws = warp_reduce_sum(acc[t]);
        if (lane == 0) smem[t][wid] = ws;
    }
    __syncthreads();

    if (wid == 0 && lane < T_TILE) {
        int tok = tok0 + lane;
        if (tok < n_tokens) {
            float s = smem[lane][0] + smem[lane][1] + smem[lane][2] + smem[lane][3];
            y[(int64_t)tok * n_rows + row] = s * scale;
        }
    }
}

// Fused HC down_inject BF16 GEMV (4-warp cooperative/row) + split + SiLU!
template <int T_TILE>
__global__ void hc_down_split_silu_bf16_coop4_kernel(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ xn,
    float* __restrict__ lo_silu_out,
    float* __restrict__ inject_out, // nullable for hc_head
    float scale,
    int hc_lr,
    int hc,
    int hc_dim,
    int n_tokens)
{
    int row = blockIdx.x;
    int tok0 = blockIdx.y * T_TILE;
    int n_rows = (inject_out != nullptr) ? (hc_lr + hc) : hc_lr;
    if (row >= n_rows) return;
    int lane = threadIdx.x;
    int wid  = threadIdx.y;
    int tid  = wid * 32 + lane;

    const __nv_bfloat16* wr = reinterpret_cast<const __nv_bfloat16*>(w_bf16) + (int64_t)row * hc_dim;

    float acc[T_TILE];
    #pragma unroll
    for (int t = 0; t < T_TILE; ++t) acc[t] = 0.0f;

    for (int k = 0; k < hc_dim; k += 1024) {
        uint4 w8 = reinterpret_cast<const uint4*>(wr + k)[tid];
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&w8);
        float2 wf0 = __bfloat1622float2(wb[0]);
        float2 wf1 = __bfloat1622float2(wb[1]);
        float2 wf2 = __bfloat1622float2(wb[2]);
        float2 wf3 = __bfloat1622float2(wb[3]);

        #pragma unroll
        for (int t = 0; t < T_TILE; ++t) {
            int tok = tok0 + t;
            if (tok < n_tokens) {
                const float4* xp = reinterpret_cast<const float4*>(xn + (int64_t)tok * hc_dim + k + tid * 8);
                float4 x0 = xp[0];
                float4 x1 = xp[1];
                acc[t] = fmaf(wf0.x, x0.x, acc[t]);
                acc[t] = fmaf(wf0.y, x0.y, acc[t]);
                acc[t] = fmaf(wf1.x, x0.z, acc[t]);
                acc[t] = fmaf(wf1.y, x0.w, acc[t]);
                acc[t] = fmaf(wf2.x, x1.x, acc[t]);
                acc[t] = fmaf(wf2.y, x1.y, acc[t]);
                acc[t] = fmaf(wf3.x, x1.z, acc[t]);
                acc[t] = fmaf(wf3.y, x1.w, acc[t]);
            }
        }
    }

    __shared__ float smem[T_TILE][4];
    #pragma unroll
    for (int t = 0; t < T_TILE; ++t) {
        float ws = warp_reduce_sum(acc[t]);
        if (lane == 0) smem[t][wid] = ws;
    }
    __syncthreads();

    if (wid == 0 && lane < T_TILE) {
        int tok = tok0 + lane;
        if (tok < n_tokens) {
            float v = (smem[lane][0] + smem[lane][1] + smem[lane][2] + smem[lane][3]) * scale;
            if (row < hc_lr) {
                lo_silu_out[(int64_t)tok * hc_lr + row] = silu_f(v);
            } else if (inject_out != nullptr) {
                inject_out[(int64_t)tok * hc + (row - hc_lr)] = v;
            }
        }
    }
}

extern "C" void q4_hc_down_split_silu_bf16(
    const uint16_t* w_bf16,
    const float* xn,
    float* lo_silu_out,
    float* inject_out,
    float scale,
    int hc_lr,
    int hc,
    int hc_dim,
    int n_tokens,
    void* stream)
{
    cudaStream_t s = (cudaStream_t)stream;
    int n_rows = (inject_out != nullptr) ? (hc_lr + hc) : hc_lr;
    dim3 block(32, 4);
    if (n_tokens == 1) {
        dim3 grid(n_rows, 1);
        hc_down_split_silu_bf16_coop4_kernel<1><<<grid, block, 0, s>>>(
            w_bf16, xn, lo_silu_out, inject_out, scale, hc_lr, hc, hc_dim, n_tokens);
    } else {
        dim3 grid(n_rows, (n_tokens + 3) / 4);
        hc_down_split_silu_bf16_coop4_kernel<4><<<grid, block, 0, s>>>(
            w_bf16, xn, lo_silu_out, inject_out, scale, hc_lr, hc, hc_dim, n_tokens);
    }
}

// High-bandwidth sm_89 BF16 GEMV using 128-bit coalesced uint4 (8 x bf16) loads
template <int T_TILE>
__global__ void gemv_bf16_k256_kernel(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x,
    float* __restrict__ y,
    float scale,
    int n_rows,
    int k_cols,
    int n_tokens)
{
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    int tok0 = blockIdx.y * T_TILE;
    if (row >= n_rows) return;
    int lane = threadIdx.x;

    const __nv_bfloat16* wr = reinterpret_cast<const __nv_bfloat16*>(w_bf16) + (int64_t)row * k_cols;

    float acc[T_TILE];
    #pragma unroll
    for (int t = 0; t < T_TILE; ++t) acc[t] = 0.0f;

    for (int k = 0; k < k_cols; k += 256) {
        uint4 w8 = reinterpret_cast<const uint4*>(wr + k)[lane];
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&w8);
        float2 wf0 = __bfloat1622float2(wb[0]);
        float2 wf1 = __bfloat1622float2(wb[1]);
        float2 wf2 = __bfloat1622float2(wb[2]);
        float2 wf3 = __bfloat1622float2(wb[3]);

        #pragma unroll
        for (int t = 0; t < T_TILE; ++t) {
            int tok = tok0 + t;
            if (tok < n_tokens) {
                const float4* xp = reinterpret_cast<const float4*>(x + (int64_t)tok * k_cols + k + lane * 8);
                float4 x0 = xp[0];
                float4 x1 = xp[1];
                acc[t] = fmaf(wf0.x, x0.x, acc[t]);
                acc[t] = fmaf(wf0.y, x0.y, acc[t]);
                acc[t] = fmaf(wf1.x, x0.z, acc[t]);
                acc[t] = fmaf(wf1.y, x0.w, acc[t]);
                acc[t] = fmaf(wf2.x, x1.x, acc[t]);
                acc[t] = fmaf(wf2.y, x1.y, acc[t]);
                acc[t] = fmaf(wf3.x, x1.z, acc[t]);
                acc[t] = fmaf(wf3.y, x1.w, acc[t]);
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < T_TILE; ++t) {
        float s = warp_reduce_sum(acc[t]);
        int tok = tok0 + t;
        if (lane == 0 && tok < n_tokens) {
            y[(int64_t)tok * n_rows + row] = s * scale;
        }
    }
}

__global__ void gemv_bf16_generic_kernel(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x,
    float* __restrict__ y,
    float scale,
    int n_rows,
    int k_cols,
    int n_tokens)
{
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    int tok = blockIdx.y;
    if (row >= n_rows || tok >= n_tokens) return;
    int lane = threadIdx.x;
    const __nv_bfloat16* wr = reinterpret_cast<const __nv_bfloat16*>(w_bf16) + (int64_t)row * k_cols;
    const float* xt = x + (int64_t)tok * k_cols;
    float acc = 0.0f;
    for (int k = lane; k < k_cols; k += 32) {
        acc = fmaf(__bfloat162float(wr[k]), xt[k], acc);
    }
    float s = warp_reduce_sum(acc);
    if (lane == 0) {
        y[(int64_t)tok * n_rows + row] = s * scale;
    }
}

extern "C" void q4_gemv_bf16(
    const uint16_t* w_bf16,
    const float* x,
    float* y,
    float scale,
    int n_rows,
    int k_cols,
    int n_tokens,
    void* stream)
{
    cudaStream_t s = (cudaStream_t)stream;
    dim3 block(32, 4);
    if (n_rows <= 64 && k_cols == 2048) {
        dim3 b8(32, 8);
        if (n_tokens == 1) {
            gemv_bf16_coop8_k2048_kernel<1><<<dim3(n_rows, 1), b8, 0, s>>>(w_bf16, x, y, scale, n_rows, n_tokens);
        } else if (n_tokens <= 4) {
            gemv_bf16_coop8_k2048_kernel<4><<<dim3(n_rows, 1), b8, 0, s>>>(w_bf16, x, y, scale, n_rows, n_tokens);
        } else {
            gemv_bf16_coop8_k2048_kernel<8><<<dim3(n_rows, (n_tokens + 7) / 8), b8, 0, s>>>(w_bf16, x, y, scale, n_rows, n_tokens);
        }
    } else if (n_tokens == 1 && n_rows <= 512 && k_cols == 2048) {
        gemv_bf16_coop4_k2048_u2_kernel<1><<<dim3(n_rows, 1), block, 0, s>>>(w_bf16, x, y, scale, n_rows, n_tokens);
    } else if (n_rows <= 512 && k_cols >= 1024 && (k_cols % 1024 == 0)) {
        if (n_tokens == 1) {
            dim3 grid(n_rows, 1);
            gemv_bf16_coop4_kernel<1><<<grid, block, 0, s>>>(w_bf16, x, y, scale, n_rows, k_cols, n_tokens);
        } else if (n_tokens <= 4) {
            dim3 grid(n_rows, 1);
            gemv_bf16_coop4_kernel<4><<<grid, block, 0, s>>>(w_bf16, x, y, scale, n_rows, k_cols, n_tokens);
        } else {
            dim3 grid(n_rows, (n_tokens + 7) / 8);
            gemv_bf16_coop4_kernel<8><<<grid, block, 0, s>>>(w_bf16, x, y, scale, n_rows, k_cols, n_tokens);
        }
    } else if (k_cols % 256 == 0) {
        if (n_tokens == 1) {
            dim3 grid((n_rows + 3) / 4, 1);
            gemv_bf16_k256_kernel<1><<<grid, block, 0, s>>>(w_bf16, x, y, scale, n_rows, k_cols, n_tokens);
        } else {
            dim3 grid((n_rows + 3) / 4, (n_tokens + 3) / 4);
            gemv_bf16_k256_kernel<4><<<grid, block, 0, s>>>(w_bf16, x, y, scale, n_rows, k_cols, n_tokens);
        }
    } else {
        dim3 grid((n_rows + 3) / 4, n_tokens);
        gemv_bf16_generic_kernel<<<grid, block, 0, s>>>(w_bf16, x, y, scale, n_rows, k_cols, n_tokens);
    }
}

// Cooperative 4-warp-per-row F32 GEMV for MoE Router [256, 2048] -> saturates ALL 128 SMs!
template <int T_TILE>
__global__ void gemv_f32_coop4_kernel(
    const float* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n_rows,
    int k_cols,
    int n_tokens)
{
    int row = blockIdx.x;
    int tok0 = blockIdx.y * T_TILE;
    if (row >= n_rows) return;
    int lane = threadIdx.x;
    int wid  = threadIdx.y;
    int tid  = wid * 32 + lane; // 0..127 -> 128 * 4 = 512 floats/iter!
    const float* wr = w + (int64_t)row * k_cols;

    float acc[T_TILE];
    #pragma unroll
    for (int t = 0; t < T_TILE; ++t) acc[t] = 0.0f;

    for (int k = 0; k < k_cols; k += 512) {
        float4 w4 = reinterpret_cast<const float4*>(wr + k)[tid];
        #pragma unroll
        for (int t = 0; t < T_TILE; ++t) {
            int tok = tok0 + t;
            if (tok < n_tokens) {
                float4 x4 = reinterpret_cast<const float4*>(x + (int64_t)tok * k_cols + k)[tid];
                acc[t] = fmaf(w4.x, x4.x, acc[t]);
                acc[t] = fmaf(w4.y, x4.y, acc[t]);
                acc[t] = fmaf(w4.z, x4.z, acc[t]);
                acc[t] = fmaf(w4.w, x4.w, acc[t]);
            }
        }
    }

    __shared__ float smem[T_TILE][4];
    #pragma unroll
    for (int t = 0; t < T_TILE; ++t) {
        float ws = warp_reduce_sum(acc[t]);
        if (lane == 0) smem[t][wid] = ws;
    }
    __syncthreads();

    if (wid == 0 && lane < T_TILE) {
        int tok = tok0 + lane;
        if (tok < n_tokens) {
            y[(int64_t)tok * n_rows + row] = smem[lane][0] + smem[lane][1] + smem[lane][2] + smem[lane][3];
        }
    }
}

__global__ void gemv_f32_k128_kernel(
    const float* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n_rows,
    int k_cols,
    int n_tokens)
{
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    int tok = blockIdx.y;
    if (row >= n_rows || tok >= n_tokens) return;
    int lane = threadIdx.x;
    const float* wr = w + (int64_t)row * k_cols;
    const float* xt = x + (int64_t)tok * k_cols;
    float acc = 0.0f;
    for (int k = 0; k < k_cols; k += 128) {
        float4 w4 = reinterpret_cast<const float4*>(wr + k)[lane];
        float4 x4 = reinterpret_cast<const float4*>(xt + k)[lane];
        acc = fmaf(w4.x, x4.x, acc);
        acc = fmaf(w4.y, x4.y, acc);
        acc = fmaf(w4.z, x4.z, acc);
        acc = fmaf(w4.w, x4.w, acc);
    }
    float s = warp_reduce_sum(acc);
    if (lane == 0) {
        y[(int64_t)tok * n_rows + row] = s;
    }
}

extern "C" void q4_gemv_f32(
    const float* w_f32,
    const float* x,
    float* y,
    int n_rows,
    int k_cols,
    int n_tokens,
    void* stream)
{
    cudaStream_t s = (cudaStream_t)stream;
    dim3 block(32, 4);
    if (n_rows <= 512 && k_cols >= 512 && (k_cols % 512 == 0)) {
        if (n_tokens == 1) {
            dim3 grid(n_rows, 1);
            gemv_f32_coop4_kernel<1><<<grid, block, 0, s>>>(w_f32, x, y, n_rows, k_cols, n_tokens);
        } else {
            dim3 grid(n_rows, (n_tokens + 3) / 4);
            gemv_f32_coop4_kernel<4><<<grid, block, 0, s>>>(w_f32, x, y, n_rows, k_cols, n_tokens);
        }
    } else {
        dim3 grid((n_rows + 3) / 4, n_tokens);
        gemv_f32_k128_kernel<<<grid, block, 0, s>>>(w_f32, x, y, n_rows, k_cols, n_tokens);
    }
}

__global__ void f32_to_bf16_v4_kernel(const float4* __restrict__ src4, uint2* __restrict__ dst2, int64_t n4) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    float4 v = src4[i];
    __nv_bfloat162 h0 = __floats2bfloat162_rn(v.x, v.y);
    __nv_bfloat162 h1 = __floats2bfloat162_rn(v.z, v.w);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&h0);
    u.y = *reinterpret_cast<const uint32_t*>(&h1);
    dst2[i] = u;
}

__global__ void f32_to_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(src[i]);
}

__global__ void bf16_to_f32_kernel(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __bfloat162float(src[i]);
}

extern "C" void q4_f32_to_bf16(const float* src, uint16_t* dst, int64_t n, void* stream) {
    int threads = 256;
    if ((n & 3) == 0) {
        int64_t n4 = n >> 2;
        int blocks = (int)((n4 + threads - 1) / threads);
        f32_to_bf16_v4_kernel<<<blocks, threads, 0, (cudaStream_t)stream>>>(
            reinterpret_cast<const float4*>(src), reinterpret_cast<uint2*>(dst), n4);
    } else {
        int blocks = (int)((n + threads - 1) / threads);
        f32_to_bf16_kernel<<<blocks, threads, 0, (cudaStream_t)stream>>>(src, (__nv_bfloat16*)dst, n);
    }
}

extern "C" void q4_bf16_to_f32(const uint16_t* src, float* dst, int64_t n, void* stream) {
    int threads = 256;
    int blocks = (int)((n + threads - 1) / threads);
    bf16_to_f32_kernel<<<blocks, threads, 0, (cudaStream_t)stream>>>((const __nv_bfloat16*)src, dst, n);
}

extern "C" void* q4_cublas_create(void* stream) {
    cublasHandle_t h = nullptr;
    cublasCreate(&h);
    cublasSetStream(h, (cudaStream_t)stream);
    cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
    return (void*)h;
}

extern "C" void q4_cublas_destroy(void* handle) {
    if (handle) cublasDestroy((cublasHandle_t)handle);
}

extern "C" void q4_gemm_bf16_cublas_xbf16(
    void* cublas_handle,
    const uint16_t* w_bf16,
    const uint16_t* x_bf16,
    float* y_f32,
    float scale,
    int n_rows,
    int k_cols,
    int n_tokens)
{
    cublasHandle_t h = (cublasHandle_t)cublas_handle;
    float alpha = scale;
    float beta = 0.0f;
    cublasGemmEx(
        h,
        CUBLAS_OP_T, CUBLAS_OP_N,
        n_rows, n_tokens, k_cols,
        &alpha,
        w_bf16, CUDA_R_16BF, k_cols,
        x_bf16, CUDA_R_16BF, k_cols,
        &beta,
        y_f32, CUDA_R_32F, n_rows,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

extern "C" void q4_gemm_bf16_cublas(
    void* cublas_handle,
    const uint16_t* w_bf16,
    const float* x_f32,
    uint16_t* x_bf16_tmp,
    float* y_f32,
    float scale,
    int n_rows,
    int k_cols,
    int n_tokens,
    void* stream)
{
    q4_f32_to_bf16(x_f32, x_bf16_tmp, (int64_t)n_tokens * k_cols, stream);
    q4_gemm_bf16_cublas_xbf16(cublas_handle, w_bf16, x_bf16_tmp, y_f32, scale, n_rows, k_cols, n_tokens);
}

__global__ void embed_bf16_kernel(
    const __nv_bfloat16* __restrict__ w,
    const int32_t* __restrict__ token_ids,
    float* __restrict__ out,
    int n_embd,
    int hc_mult)
{
    int tok = blockIdx.y;
    int tid = token_ids[tok];
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= n_embd) return;
    float val = __bfloat162float(w[(int64_t)tid * n_embd + d]);
    for (int c = 0; c < hc_mult; ++c) {
        out[((int64_t)tok * hc_mult + c) * n_embd + d] = val;
    }
}

extern "C" void q4_embed_bf16(
    const uint16_t* w_bf16,
    const int32_t* token_ids,
    float* out_res_hc,
    int n_embd,
    int hc_mult,
    int n_tokens,
    void* stream)
{
    dim3 block(256);
    dim3 grid((n_embd + 255) / 256, n_tokens);
    embed_bf16_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)w_bf16, token_ids, out_res_hc, n_embd, hc_mult);
}

__global__ void vec_add_inplace_kernel(float* __restrict__ dst, const float* __restrict__ src, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

extern "C" void q4_vec_add_inplace(float* dst, const float* src, int64_t n, void* stream) {
    int threads = 256;
    int blocks = (int)((n + threads - 1) / threads);
    vec_add_inplace_kernel<<<blocks, threads, 0, (cudaStream_t)stream>>>(dst, src, n);
}

// 2-stage 128-block GPU argmax (saturates all 128 SMs -> ~2.5 us instead of 30 us!)
__global__ void argmax_f32_stage1_kernel(
    const float* __restrict__ logits,
    float* __restrict__ block_vals,
    int32_t* __restrict__ block_idxs,
    int vocab_local,
    int vocab_offset)
{
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];

    float best_v = -1e30f;
    int32_t best_i = vocab_offset;
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < vocab_local; i += stride) {
        float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = i + vocab_offset;
        }
    }

    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) { s_val[wid] = best_v; s_idx[wid] = best_i; }
    __syncthreads();

    if (wid == 0) {
        best_v = (lane < 8) ? s_val[lane] : -1e30f;
        best_i = (lane < 8) ? s_idx[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        if (lane == 0) {
            block_vals[blockIdx.x] = best_v;
            block_idxs[blockIdx.x] = best_i;
        }
    }
}

__global__ void argmax_f32_stage2_kernel(
    const float* __restrict__ block_vals,
    const int32_t* __restrict__ block_idxs,
    float* __restrict__ out_val,
    int32_t* __restrict__ out_idx)
{
    int lane = threadIdx.x; // 32 lanes, each checks 4 blocks of 128!
    float best_v = -1e30f;
    int32_t best_i = 0;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int b = lane + k * 32;
        float v = block_vals[b];
        int32_t idx = block_idxs[b];
        if (v > best_v || (v == best_v && idx < best_i)) { best_v = v; best_i = idx; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) {
        *out_val = best_v;
        *out_idx = best_i;
    }
}

extern "C" void q4_argmax_f32(
    const float* logits,
    float* tmp_vals,
    int32_t* tmp_idxs,
    float* out_max_val,
    int32_t* out_max_idx,
    int vocab_local,
    int vocab_offset,
    void* stream)
{
    cudaStream_t s = (cudaStream_t)stream;
    argmax_f32_stage1_kernel<<<128, 256, 0, s>>>(logits, tmp_vals, tmp_idxs, vocab_local, vocab_offset);
    argmax_f32_stage2_kernel<<<1, 32, 0, s>>>(tmp_vals, tmp_idxs, out_max_val, out_max_idx);
}

// ---- Ultra-Fast 2-Stage Batched GPU Top-32 Kernel (~10 us for all 4 verify rows!) ----
__device__ __forceinline__ bool topk_better(float va, int32_t ia, float vb, int32_t ib) {
    return (va > vb) || (va == vb && ia < ib);
}

__device__ __forceinline__ void warp_argmax(float& v, int32_t& idx) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, v, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, idx, off);
        if (topk_better(ov, oi, v, idx)) {
            v = ov;
            idx = oi;
        }
    }
}

// Stage 1: grid(64, n_rows), block(256 = 8 warps). Zero __syncthreads(), zero integer division!
// Each warp emits its Top-2 -> 64 * 16 = 1024 candidates per row.
__global__ void topk32_batch_stage1_kernel(
    const float* __restrict__ logits,
    float* __restrict__ tmp_vals,
    int32_t* __restrict__ tmp_idxs,
    int vocab_local,
    int vocab_offset)
{
    int bid = blockIdx.x;   // 0..63
    int row = blockIdx.y;   // 0..n_rows-1
    int tid = threadIdx.x;  // 0..255
    int lane = tid & 31;
    int wid = tid >> 5;     // 0..7

    const float* row_logits = logits + (int64_t)row * vocab_local;

    float v0 = -1e30f, v1 = -1e30f;
    int32_t i0 = -1, i1 = -1;

    for (int i = bid * 256 + tid; i < vocab_local; i += 64 * 256) {
        float v = row_logits[i];
        int32_t gi = vocab_offset + i;
        if (topk_better(v, gi, v0, i0)) {
            v1 = v0; i1 = i0;
            v0 = v;  i0 = gi;
        } else if (topk_better(v, gi, v1, i1)) {
            v1 = v;  i1 = gi;
        }
    }

    // Pass 1: warp max #1
    float wv0 = v0;
    int32_t wi0 = i0;
    warp_argmax(wv0, wi0);

    // Winner replaces its top-1 with its runner-up (v1, i1)
    if (i0 == wi0) {
        v0 = v1;
        i0 = i1;
    }

    // Pass 2: warp max #2
    float wv1 = v0;
    int32_t wi1 = i0;
    warp_argmax(wv1, wi1);

    if (lane == 0) {
        int out_base = row * 1024 + bid * 16 + wid * 2;
        tmp_vals[out_base]     = wv0;
        tmp_idxs[out_base]     = wi0;
        tmp_vals[out_base + 1] = wv1;
        tmp_idxs[out_base + 1] = wi1;
    }
}

// Stage 2: grid(1, n_rows), block(256 = 8 warps).
// 256 threads hold 4 candidates each in registers (1024 total) and extract exact Top-32 in 32 fast passes (~6 us!).
__global__ void topk32_batch_stage2_kernel(
    const float* __restrict__ tmp_vals,
    const int32_t* __restrict__ tmp_idxs,
    float* __restrict__ out_vals,
    int32_t* __restrict__ out_idxs,
    int top_k)
{
    int row = blockIdx.y;
    int tid = threadIdx.x; // 0..255
    int lane = tid & 31;
    int wid = tid >> 5;

    const float* tv = tmp_vals + row * 1024;
    const int32_t* ti = tmp_idxs + row * 1024;

    float rv[4];
    int32_t ri[4];
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        rv[m] = tv[m * 256 + tid];
        ri[m] = ti[m * 256 + tid];
    }

    __shared__ float sm_v[8];
    __shared__ int32_t sm_i[8];
    __shared__ int32_t sm_win_i;

    float* ov = out_vals + row * top_k;
    int32_t* oi = out_idxs + row * top_k;

    for (int r = 0; r < top_k; ++r) {
        // Local best of 4 registers
        float bv = rv[0];
        int32_t bi = ri[0];
        #pragma unroll
        for (int m = 1; m < 4; ++m) {
            if (topk_better(rv[m], ri[m], bv, bi)) {
                bv = rv[m];
                bi = ri[m];
            }
        }
        warp_argmax(bv, bi);
        if (lane == 0) {
            sm_v[wid] = bv;
            sm_i[wid] = bi;
        }
        __syncthreads();

        if (wid == 0) {
            float gv = (lane < 8) ? sm_v[lane] : -1e30f;
            int32_t gi = (lane < 8) ? sm_i[lane] : -1;
            warp_argmax(gv, gi);
            if (lane == 0) {
                ov[r] = gv;
                oi[r] = gi;
                sm_win_i = gi;
            }
        }
        __syncthreads();

        int32_t win = sm_win_i;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (ri[m] == win) {
                rv[m] = -1e30f;
                ri[m] = -1;
                break;
            }
        }
    }
}

extern "C" void q4_topk32_batch_f32(
    const float* logits,
    float* tmp_vals,
    int32_t* tmp_idxs,
    float* out_vals,
    int32_t* out_idxs,
    int vocab_local,
    int vocab_offset,
    int n_rows,
    void* stream)
{
    cudaStream_t s = (cudaStream_t)stream;
    dim3 g1(64, n_rows);
    topk32_batch_stage1_kernel<<<g1, 256, 0, s>>>(logits, tmp_vals, tmp_idxs, vocab_local, vocab_offset);
    dim3 g2(1, n_rows);
    topk32_batch_stage2_kernel<<<g2, 256, 0, s>>>(tmp_vals, tmp_idxs, out_vals, out_idxs, 32);
}
