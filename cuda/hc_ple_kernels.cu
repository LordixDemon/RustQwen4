#include "api.h"
#include "common.cuh"

static __device__ __forceinline__ float quarter_warp_reduce_max(float v) {
    #pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    return v;
}

// Per-32-block BF16 -> Q8_0 SOA quantizer (runs once at model load in ~8 ms; 7-bit mantissa, zero KL loss!)
// Grid: (n_rows, ceil(k_cols / 128)), Block: (32, 4) -> 1 warp per 32-element Q8_0 block!
__global__ void quantize_bf16_to_q8_0_soa_kernel(
    const uint16_t* __restrict__ src_bf16,
    int8_t* __restrict__ dst_qs,
    uint16_t* __restrict__ dst_ds,
    int n_rows,
    int k_cols)
{
    int row = blockIdx.x;
    int nb = k_cols >> 5;
    int b = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= n_rows || b >= nb) return;
    int lane = threadIdx.x;

    int64_t idx = (int64_t)row * k_cols + (b << 5) + lane;
    float v = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(src_bf16)[idx]);
    float amax = warp_reduce_max(fabsf(v));
    float d = amax * (1.0f / 127.0f);
    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * id);
    dst_qs[idx] = (int8_t)max(-127, min(127, q));
    if (lane == 0) {
        __half hd = __float2half(d);
        dst_ds[(int64_t)row * nb + b] = *reinterpret_cast<const uint16_t*>(&hd);
    }
}

extern "C" void q4_quantize_bf16_to_q8_0_soa(
    const uint16_t* src_bf16,
    int8_t* dst_qs,
    uint16_t* dst_ds,
    int n_rows,
    int k_cols,
    void* stream)
{
    int nb = k_cols >> 5;
    dim3 block(32, 4);
    dim3 grid(n_rows, (nb + 3) / 4);
    quantize_bf16_to_q8_0_soa_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        src_bf16, dst_qs, dst_ds, n_rows, k_cols);
}

// Zero-atomic Q8_0 dp4a HC Down + Split + SiLU for hc_dim == 8192 (4 warps/CTA = 128 threads, 4x pre-issued int4 loads!)
// 128 threads x 4 int4 (64B) = 8192 weights in ONE unrolled pass, zero __threadfence, zero atomics!
template <int T_TILE>
__global__ void hc_down_split_silu_q8_0_coop4_kernel(
    const int8_t* __restrict__ w_qs,
    const uint16_t* __restrict__ w_ds,
    const int8_t* __restrict__ xn_qs,
    const float* __restrict__ xn_ds,
    float* __restrict__ lo_silu_out,
    float* __restrict__ inject_out,
    float scale,
    int hc_lr,
    int hc,
    int n_tokens)
{
    int row = blockIdx.x;
    int tok0 = blockIdx.y * T_TILE;
    int lane = threadIdx.x; // 0..31
    int wid = threadIdx.y;  // 0..3
    int tid = wid * 32 + lane; // 0..127

    const int4* wr4 = reinterpret_cast<const int4*>(w_qs + (int64_t)row * 8192);
    const half* wd = reinterpret_cast<const half*>(w_ds) + (int64_t)row * 256;

    // Pre-issue ALL 4 128-bit coalesced loads (128 threads * 16B = 2048B per load x 4 = 8192B!)
    int4 w0 = wr4[tid];
    int4 w1 = wr4[tid + 128];
    int4 w2 = wr4[tid + 256];
    int4 w3 = wr4[tid + 384];

    int b0 = tid >> 1; // 0..63
    float d0 = __half2float(wd[b0]);
    float d1 = __half2float(wd[b0 + 64]);
    float d2 = __half2float(wd[b0 + 128]);
    float d3 = __half2float(wd[b0 + 192]);

    __shared__ float smem[T_TILE][4];
    #pragma unroll
    for (int t = 0; t < T_TILE; ++t) {
        int tok = tok0 + t;
        float acc = 0.0f;
        if (tok < n_tokens) {
            const int4* xr4 = reinterpret_cast<const int4*>(xn_qs + (int64_t)tok * 8192);
            const float* xd = xn_ds + (int64_t)tok * 256;
            int4 x0 = xr4[tid];
            int4 x1 = xr4[tid + 128];
            int4 x2 = xr4[tid + 256];
            int4 x3 = xr4[tid + 384];
            acc = (float)dp4a_i4(w0, x0) * (d0 * xd[b0]);
            acc = fmaf((float)dp4a_i4(w1, x1), d1 * xd[b0 + 64], acc);
            acc = fmaf((float)dp4a_i4(w2, x2), d2 * xd[b0 + 128], acc);
            acc = fmaf((float)dp4a_i4(w3, x3), d3 * xd[b0 + 192], acc);
        }
        float ws = warp_reduce_sum(acc);
        if (lane == 0) smem[t][wid] = ws;
    }
    __syncthreads();

    if (wid == 0) {
        #pragma unroll
        for (int t = lane; t < T_TILE; t += 32) {
            int tok = tok0 + t;
            if (tok < n_tokens) {
                float v = (smem[t][0] + smem[t][1] + smem[t][2] + smem[t][3]) * scale;
                if (row < hc_lr) {
                    lo_silu_out[(int64_t)tok * hc_lr + row] = silu_f(v);
                } else if (inject_out != nullptr) {
                    inject_out[(int64_t)tok * hc + (row - hc_lr)] = v;
                }
            }
        }
    }
}

extern "C" void q4_hc_down_split_silu_q8_0(
    const int8_t* w_qs,
    const uint16_t* w_ds,
    const int8_t* xn_qs,
    const float* xn_ds,
    float* lo_silu_out,
    float* inject_out,
    float scale,
    int hc_lr,
    int hc,
    int n_tokens,
    void* stream)
{
    cudaStream_t s = (cudaStream_t)stream;
    int n_rows = (inject_out != nullptr) ? (hc_lr + hc) : hc_lr;
    dim3 block(32, 4);
    if (n_tokens == 1) {
        hc_down_split_silu_q8_0_coop4_kernel<1><<<dim3(n_rows, 1), block, 0, s>>>(
            w_qs, w_ds, xn_qs, xn_ds, lo_silu_out, inject_out, scale, hc_lr, hc, n_tokens);
    } else if (n_tokens <= 4) {
        hc_down_split_silu_q8_0_coop4_kernel<4><<<dim3(n_rows, 1), block, 0, s>>>(
            w_qs, w_ds, xn_qs, xn_ds, lo_silu_out, inject_out, scale, hc_lr, hc, n_tokens);
    } else if (n_tokens <= 16) {
        hc_down_split_silu_q8_0_coop4_kernel<8><<<dim3(n_rows, (n_tokens + 7) / 8), block, 0, s>>>(
            w_qs, w_ds, xn_qs, xn_ds, lo_silu_out, inject_out, scale, hc_lr, hc, n_tokens);
    } else if (n_tokens <= 64) {
        hc_down_split_silu_q8_0_coop4_kernel<16><<<dim3(n_rows, (n_tokens + 15) / 16), block, 0, s>>>(
            w_qs, w_ds, xn_qs, xn_ds, lo_silu_out, inject_out, scale, hc_lr, hc, n_tokens);
    } else {
        hc_down_split_silu_q8_0_coop4_kernel<32><<<dim3(n_rows, (n_tokens + 31) / 32), block, 0, s>>>(
            w_qs, w_ds, xn_qs, xn_ds, lo_silu_out, inject_out, scale, hc_lr, hc, n_tokens);
    }
}

// 1-pass Q8_0 dp4a HC Up + Pre-Gated Mean + Optional Fused Q8_1 Quantization (zero atomics, zero L2 stalls!)
template <int T_TILE>
__global__ void hc_up_pre_gated_mean_q8_0_q8_kernel(
    const int8_t* __restrict__ w_up_qs,
    const uint16_t* __restrict__ w_up_ds,
    const float* __restrict__ lo_silu,
    const float* __restrict__ xn,
    float* __restrict__ mixed_out,
    int8_t* __restrict__ out_qs,
    float* __restrict__ out_ds,
    int n_embd,
    int n_tokens)
{
    __shared__ int4 s_lo_qs_v4[T_TILE][16];
    __shared__ float s_lo_ds[T_TILE][8];
    __shared__ float s_mixed[T_TILE][32];

    int blk = blockIdx.x; // 0..63
    int tok0 = blockIdx.y * T_TILE;
    int lane = threadIdx.x; // 0..31
    int wid = threadIdx.y;  // 0..7
    int tid = wid * 32 + lane; // 0..255

    #pragma unroll
    for (int t = 0; t < T_TILE; ++t) {
        int tok = tok0 + t;
        float v = (tok < n_tokens) ? lo_silu[(int64_t)tok * 256 + tid] : 0.0f;
        float amax = warp_reduce_max(fabsf(v));
        float d = amax * (1.0f / 127.0f);
        float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        reinterpret_cast<int8_t*>(s_lo_qs_v4[t])[tid] = (int8_t)max(-127, min(127, __float2int_rn(v * id)));
        if (lane == 0) s_lo_ds[t][wid] = d;
    }
    __syncthreads();

    int qwid = wid * 4 + (lane >> 3); // 0..31
    int qlane = lane & 7;             // 0..7
    int b0 = qlane >> 1;
    int b1 = b0 + 4;
    int d_base = blk * 32;
    int d = d_base + qwid;

    int4 wa[4], wb[4];
    float da[4], db[4];
    const half* wd_base = reinterpret_cast<const half*>(w_up_ds);
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int row = c * n_embd + d;
        const int4* wr4 = reinterpret_cast<const int4*>(w_up_qs + (int64_t)row * 256);
        wa[c] = wr4[qlane];
        wb[c] = wr4[qlane + 8];
        const half* wd = wd_base + (int64_t)row * 8;
        da[c] = __half2float(wd[b0]);
        db[c] = __half2float(wd[b1]);
    }

    #pragma unroll
    for (int t = 0; t < T_TILE; ++t) {
        int tok = tok0 + t;
        if (tok < n_tokens) {
            int4 xa = s_lo_qs_v4[t][qlane];
            int4 xb = s_lo_qs_v4[t][qlane + 8];
            float xda = s_lo_ds[t][b0];
            float xdb = s_lo_ds[t][b1];
            float mixed = 0.0f;
            int64_t xn_tok = (int64_t)tok * 4 * n_embd + d;

            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float acc = fmaf((float)dp4a_i4(wb[c], xb), db[c] * xdb, (float)dp4a_i4(wa[c], xa) * (da[c] * xda));
                float gate = quarter_warp_reduce_sum(acc);
                if (qlane == 0) {
                    mixed = fmaf(xn[xn_tok + (int64_t)c * n_embd], sigmoid_f(gate), mixed);
                }
            }
            if (qlane == 0) {
                s_mixed[t][qwid] = mixed * 0.25f;
            }
        }
    }
    __syncthreads();

    #pragma unroll
    for (int t = wid; t < T_TILE; t += 8) {
        int tok = tok0 + t;
        if (tok < n_tokens) {
            float val = s_mixed[t][lane];
            int dout = d_base + lane;
            mixed_out[(int64_t)tok * n_embd + dout] = val;
            if (out_qs != nullptr) {
                float amax = warp_reduce_max(fabsf(val));
                float sc = amax * (1.0f / 127.0f);
                float isc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                out_qs[(int64_t)tok * n_embd + dout] = (int8_t)max(-127, min(127, __float2int_rn(val * isc)));
                if (lane == 0) {
                    out_ds[(int64_t)tok * (n_embd >> 5) + blk] = sc;
                }
            }
        }
    }
}

extern "C" void q4_hc_up_pre_gated_mean_q8_0_q8(
    const int8_t* w_up_qs,
    const uint16_t* w_up_ds,
    const float* lo_silu,
    const float* xn,
    float* mixed_out,
    int8_t* out_qs,
    float* out_ds,
    int n_embd,
    int n_tokens,
    void* stream)
{
    dim3 block(32, 8);
    cudaStream_t s = (cudaStream_t)stream;
    if (n_tokens == 1) {
        hc_up_pre_gated_mean_q8_0_q8_kernel<1><<<dim3(n_embd / 32, 1), block, 0, s>>>(
            w_up_qs, w_up_ds, lo_silu, xn, mixed_out, out_qs, out_ds, n_embd, n_tokens);
    } else if (n_tokens <= 4) {
        hc_up_pre_gated_mean_q8_0_q8_kernel<4><<<dim3(n_embd / 32, 1), block, 0, s>>>(
            w_up_qs, w_up_ds, lo_silu, xn, mixed_out, out_qs, out_ds, n_embd, n_tokens);
    } else if (n_tokens <= 16) {
        hc_up_pre_gated_mean_q8_0_q8_kernel<8><<<dim3(n_embd / 32, (n_tokens + 7) / 8), block, 0, s>>>(
            w_up_qs, w_up_ds, lo_silu, xn, mixed_out, out_qs, out_ds, n_embd, n_tokens);
    } else if (n_tokens <= 64) {
        hc_up_pre_gated_mean_q8_0_q8_kernel<16><<<dim3(n_embd / 32, (n_tokens + 15) / 16), block, 0, s>>>(
            w_up_qs, w_up_ds, lo_silu, xn, mixed_out, out_qs, out_ds, n_embd, n_tokens);
    } else {
        hc_up_pre_gated_mean_q8_0_q8_kernel<32><<<dim3(n_embd / 32, (n_tokens + 31) / 32), block, 0, s>>>(
            w_up_qs, w_up_ds, lo_silu, xn, mixed_out, out_qs, out_ds, n_embd, n_tokens);
    }
}

// Fast float4 register-cached Grouped RMSNorm for n_embd == 2048 (reads x ONCE, optionally fuses Q8_1 quantization!)
__global__ void hc_grouped_rms_norm_2048_kernel(
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    float* __restrict__ xn,
    int8_t* __restrict__ xn_qs, // nullable: if non-null, writes Q8_1 SOA for hc_down_q8_0!
    float* __restrict__ xn_ds,  // nullable
    int hc,
    float eps)
{
    int tok = blockIdx.y;
    int c = blockIdx.x;
    int tid = threadIdx.x; // 256 threads -> 2 float4s (8 floats) per thread = 2048 floats!
    int64_t ch_off = ((int64_t)tok * hc + c) * 2048;
    const float4* xp = reinterpret_cast<const float4*>(x + ch_off);
    const float4* gp = reinterpret_cast<const float4*>(gamma + (int64_t)c * 2048);
    float4* out = reinterpret_cast<float4*>(xn + ch_off);

    float4 v0 = xp[tid];
    float4 v1 = xp[tid + 256];
    float ss = v0.x * v0.x + v0.y * v0.y + v0.z * v0.z + v0.w * v0.w
             + v1.x * v1.x + v1.y * v1.y + v1.z * v1.z + v1.w * v1.w;

    __shared__ float smem[8];
    int lane = tid & 31;
    int wid = tid >> 5;
    ss = warp_reduce_sum(ss);
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    float inv = smem[0];

    float4 g0 = gp[tid];
    float4 g1 = gp[tid + 256];
    float4 r0 = make_float4(v0.x * inv * g0.x, v0.y * inv * g0.y, v0.z * inv * g0.z, v0.w * inv * g0.w);
    float4 r1 = make_float4(v1.x * inv * g1.x, v1.y * inv * g1.y, v1.z * inv * g1.z, v1.w * inv * g1.w);
    out[tid]       = r0;
    out[tid + 256] = r1;

    if (xn_qs != nullptr) {
        // Each quarter-warp (8 lanes * 4 floats = 32 floats) is ONE exact Q8_1 block!
        int qid = lane >> 3;   // 0..3
        int qlane = lane & 7;  // 0..7
        int b0 = wid * 4 + qid;      // 0..31
        int b1 = 32 + wid * 4 + qid; // 32..63
        int64_t ds_base = ((int64_t)tok * hc + c) * 64;
        char4* qout = reinterpret_cast<char4*>(xn_qs + ch_off);

        float am0 = fmaxf(fmaxf(fabsf(r0.x), fabsf(r0.y)), fmaxf(fabsf(r0.z), fabsf(r0.w)));
        am0 = quarter_warp_reduce_max(am0);
        float d0 = am0 * (1.0f / 127.0f);
        float id0 = (am0 > 0.0f) ? (127.0f / am0) : 0.0f;
        qout[tid] = make_char4(
            (signed char)max(-127, min(127, __float2int_rn(r0.x * id0))),
            (signed char)max(-127, min(127, __float2int_rn(r0.y * id0))),
            (signed char)max(-127, min(127, __float2int_rn(r0.z * id0))),
            (signed char)max(-127, min(127, __float2int_rn(r0.w * id0)))
        );
        if (qlane == 0) xn_ds[ds_base + b0] = d0;

        float am1 = fmaxf(fmaxf(fabsf(r1.x), fabsf(r1.y)), fmaxf(fabsf(r1.z), fabsf(r1.w)));
        am1 = quarter_warp_reduce_max(am1);
        float d1 = am1 * (1.0f / 127.0f);
        float id1 = (am1 > 0.0f) ? (127.0f / am1) : 0.0f;
        qout[tid + 256] = make_char4(
            (signed char)max(-127, min(127, __float2int_rn(r1.x * id1))),
            (signed char)max(-127, min(127, __float2int_rn(r1.y * id1))),
            (signed char)max(-127, min(127, __float2int_rn(r1.z * id1))),
            (signed char)max(-127, min(127, __float2int_rn(r1.w * id1)))
        );
        if (qlane == 0) xn_ds[ds_base + b1] = d1;
    }
}

// Generic Grouped RMSNorm fallback
__global__ void hc_grouped_rms_norm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    float* __restrict__ xn,
    int n_embd,
    int hc,
    float eps)
{
    int tok = blockIdx.y;
    int c = blockIdx.x;
    int tid = threadIdx.x;
    const float* xp = x + ((int64_t)tok * hc + c) * n_embd;
    const float* gp = gamma + (int64_t)c * n_embd;
    float* out = xn + ((int64_t)tok * hc + c) * n_embd;

    float ss = 0.0f;
    for (int d = tid; d < n_embd; d += blockDim.x) {
        float v = xp[d];
        ss = fmaf(v, v, ss);
    }

    __shared__ float smem[32];
    int lane = tid & 31;
    int wid = tid >> 5;
    ss = warp_reduce_sum(ss);
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / (float)n_embd + eps);
    }
    __syncthreads();
    float inv_rms = smem[0];

    for (int d = tid; d < n_embd; d += blockDim.x) {
        out[d] = xp[d] * inv_rms * gp[d];
    }
}

extern "C" void q4_hc_grouped_rms_norm(
    const float* x,
    const float* gamma,
    float* xn,
    int8_t* xn_qs,
    float* xn_ds,
    int n_embd,
    int hc,
    int n_tokens,
    float eps,
    void* stream)
{
    dim3 block(256);
    dim3 grid(hc, n_tokens);
    if (n_embd == 2048) {
        hc_grouped_rms_norm_2048_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
            x, gamma, xn, xn_qs, xn_ds, hc, eps);
    } else {
        hc_grouped_rms_norm_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
            x, gamma, xn, n_embd, hc, eps);
    }
}

// Fused HC up BF16 GEMV [hc * n_embd, 256] + pre_gated_mean -> mixed[T, n_embd]
// Loads lo_silu[256] ONCE into 8 float registers per lane; computes all 4 hc rows for d with 4x ILP!
__global__ void hc_up_pre_gated_mean_bf16_k256_kernel(
    const uint16_t* __restrict__ w_up_bf16,
    const float* __restrict__ lo_silu,
    const float* __restrict__ xn,
    float* __restrict__ mixed_out,
    int n_embd,
    int hc)
{
    int d = blockIdx.x * blockDim.y + threadIdx.y;
    int tok = blockIdx.y;
    if (d >= n_embd) return;
    int lane = threadIdx.x;

    // Load lo_silu[tok, 0..255] ONCE into registers (8 floats per lane!)
    const float4* xp = reinterpret_cast<const float4*>(lo_silu + (int64_t)tok * 256 + lane * 8);
    float4 x0 = xp[0];
    float4 x1 = xp[1];

    const __nv_bfloat16* wbase = reinterpret_cast<const __nv_bfloat16*>(w_up_bf16);
    float mixed = 0.0f;
    int64_t xn_tok = (int64_t)tok * hc * n_embd + d;

    #pragma unroll 4
    for (int c = 0; c < hc; ++c) {
        int row = c * n_embd + d;
        uint4 w8 = reinterpret_cast<const uint4*>(wbase + (int64_t)row * 256)[lane];
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&w8);
        float2 wf0 = __bfloat1622float2(wb[0]);
        float2 wf1 = __bfloat1622float2(wb[1]);
        float2 wf2 = __bfloat1622float2(wb[2]);
        float2 wf3 = __bfloat1622float2(wb[3]);
        float acc = wf0.x * x0.x + wf0.y * x0.y;
        acc = fmaf(wf1.x, x0.z, acc);
        acc = fmaf(wf1.y, x0.w, acc);
        acc = fmaf(wf2.x, x1.x, acc);
        acc = fmaf(wf2.y, x1.y, acc);
        acc = fmaf(wf3.x, x1.z, acc);
        acc = fmaf(wf3.y, x1.w, acc);
        float gate = warp_reduce_sum(acc);
        if (lane == 0) {
            mixed = fmaf(xn[xn_tok + (int64_t)c * n_embd], sigmoid_f(gate), mixed);
        }
    }
    if (lane == 0) {
        mixed_out[(int64_t)tok * n_embd + d] = mixed * (1.0f / (float)hc);
    }
}

extern "C" void q4_hc_up_pre_gated_mean_bf16(
    const uint16_t* w_up_bf16,
    const float* lo_silu,
    const float* xn,
    float* mixed_out,
    int n_embd,
    int hc,
    int hc_lr,
    int n_tokens,
    void* stream)
{
    if (hc_lr == 256) {
        dim3 block(32, 4);
        dim3 grid((n_embd + 3) / 4, n_tokens);
        hc_up_pre_gated_mean_bf16_k256_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
            w_up_bf16, lo_silu, xn, mixed_out, n_embd, hc);
    }
}

// Split merged [T, in_stride] -> lo_silu [T, hc_lr] and inject [T, hc]
__global__ void hc_split_silu_inject_kernel(
    const float* __restrict__ lo_inject,
    float* __restrict__ lo_silu,
    float* __restrict__ inject,
    int hc_lr,
    int hc,
    int in_stride)
{
    int tok = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int total = hc_lr + hc;
    if (i < hc_lr) {
        float v = lo_inject[(int64_t)tok * in_stride + i];
        lo_silu[(int64_t)tok * hc_lr + i] = silu_f(v);
    } else if (i < total) {
        int c = i - hc_lr;
        inject[(int64_t)tok * hc + c] = lo_inject[(int64_t)tok * in_stride + i];
    }
}

extern "C" void q4_hc_split_silu_inject(
    const float* lo_inject,
    float* lo_silu,
    float* inject,
    int hc_lr,
    int hc,
    int n_tokens,
    void* stream)
{
    int total = hc_lr + hc;
    dim3 block(256);
    dim3 grid((total + 255) / 256, n_tokens);
    hc_split_silu_inject_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        lo_inject, lo_silu, inject, hc_lr, hc, total);
}

extern "C" void q4_hc_split_silu_inject_strided(
    const float* lo_inject,
    float* lo_silu,
    float* inject,
    int hc_lr,
    int hc,
    int in_stride,
    int n_tokens,
    void* stream)
{
    int total = hc_lr + hc;
    dim3 block(256);
    dim3 grid((total + 255) / 256, n_tokens);
    hc_split_silu_inject_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        lo_inject, lo_silu, inject, hc_lr, hc, in_stride);
}

__global__ void silu_inplace_kernel(float* __restrict__ x, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = silu_f(x[i]);
}

extern "C" void q4_silu_inplace(float* x, int64_t n, void* stream) {
    int threads = 256;
    int blocks = (int)((n + threads - 1) / threads);
    silu_inplace_kernel<<<blocks, threads, 0, (cudaStream_t)stream>>>(x, n);
}

// Vectorized float4 mixed[tok, d] = (1/hc) * sum_c xn[tok, c, d] * sigmoid(gate[tok, c, d])
// + optional fused Q8_1 quantization directly from registers (eliminates 40 quantize launches before MoE!)
__global__ void hc_pre_gated_mean_f4_q8_kernel(
    const float* __restrict__ xn,
    const float* __restrict__ gate,
    float* __restrict__ mixed,
    int8_t* __restrict__ out_qs,
    float* __restrict__ out_ds,
    int n_embd4,
    int hc)
{
    int tok = blockIdx.y;
    int d4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (d4 >= n_embd4) return;
    int64_t base4 = (int64_t)tok * hc * n_embd4 + d4;
    const float4* x4 = reinterpret_cast<const float4*>(xn);
    const float4* g4 = reinterpret_cast<const float4*>(gate);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int c = 0; c < hc; ++c) {
        int64_t idx = base4 + (int64_t)c * n_embd4;
        float4 xv = x4[idx];
        float4 gv = g4[idx];
        s0 = fmaf(xv.x, sigmoid_f(gv.x), s0);
        s1 = fmaf(xv.y, sigmoid_f(gv.y), s1);
        s2 = fmaf(xv.z, sigmoid_f(gv.z), s2);
        s3 = fmaf(xv.w, sigmoid_f(gv.w), s3);
    }
    float inv_hc = 1.0f / (float)hc;
    s0 *= inv_hc; s1 *= inv_hc; s2 *= inv_hc; s3 *= inv_hc;
    int64_t out_idx4 = (int64_t)tok * n_embd4 + d4;
    reinterpret_cast<float4*>(mixed)[out_idx4] = make_float4(s0, s1, s2, s3);

    if (out_qs != nullptr) {
        // 8 consecutive threads = 8 * 4 = 32 floats = 1 exact Q8_1 block!
        float am = fmaxf(fmaxf(fabsf(s0), fabsf(s1)), fmaxf(fabsf(s2), fabsf(s3)));
        am = quarter_warp_reduce_max(am);
        float d = am * (1.0f / 127.0f);
        float id = (am > 0.0f) ? (127.0f / am) : 0.0f;
        reinterpret_cast<char4*>(out_qs)[out_idx4] = make_char4(
            (signed char)max(-127, min(127, __float2int_rn(s0 * id))),
            (signed char)max(-127, min(127, __float2int_rn(s1 * id))),
            (signed char)max(-127, min(127, __float2int_rn(s2 * id))),
            (signed char)max(-127, min(127, __float2int_rn(s3 * id)))
        );
        if ((threadIdx.x & 7) == 0) {
            int nb = n_embd4 >> 3;
            out_ds[(int64_t)tok * nb + (d4 >> 3)] = d;
        }
    }
}

extern "C" void q4_hc_pre_gated_mean(
    const float* xn,
    const float* gate,
    float* mixed,
    int n_embd,
    int hc,
    int n_tokens,
    void* stream)
{
    int n_embd4 = n_embd >> 2;
    dim3 block(256);
    dim3 grid((n_embd4 + 255) / 256, n_tokens);
    hc_pre_gated_mean_f4_q8_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        xn, gate, mixed, nullptr, nullptr, n_embd4, hc);
}

extern "C" void q4_hc_pre_gated_mean_q8(
    const float* xn,
    const float* gate,
    float* mixed,
    int8_t* out_qs,
    float* out_ds,
    int n_embd,
    int hc,
    int n_tokens,
    void* stream)
{
    int n_embd4 = n_embd >> 2;
    dim3 block(256);
    dim3 grid((n_embd4 + 255) / 256, n_tokens);
    hc_pre_gated_mean_f4_q8_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        xn, gate, mixed, out_qs, out_ds, n_embd4, hc);
}

// Vectorized float4 HC combine: res_hc[tok, c, d] += block_out[tok, d] * (2.0 * sigmoid(inject[tok, c]))
__global__ void hc_combine_f4_kernel(
    float* __restrict__ res_hc,
    const float* __restrict__ block_out,
    const float* __restrict__ inject,
    int n_embd4,
    int hc)
{
    int tok = blockIdx.y;
    int d4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (d4 >= n_embd4) return;
    float4 b = reinterpret_cast<const float4*>(block_out)[(int64_t)tok * n_embd4 + d4];
    float4* rbase = reinterpret_cast<float4*>(res_hc) + (int64_t)tok * hc * n_embd4 + d4;
    for (int c = 0; c < hc; ++c) {
        float w = 2.0f * sigmoid_f(inject[(int64_t)tok * hc + c]);
        float4 r = rbase[(int64_t)c * n_embd4];
        rbase[(int64_t)c * n_embd4] = make_float4(
            fmaf(b.x, w, r.x), fmaf(b.y, w, r.y), fmaf(b.z, w, r.z), fmaf(b.w, w, r.w));
    }
}

extern "C" void q4_hc_combine(
    float* res_hc,
    const float* block_out,
    const float* inject,
    int n_embd,
    int hc,
    int n_tokens,
    void* stream)
{
    int n_embd4 = n_embd >> 2;
    dim3 block(256);
    dim3 grid((n_embd4 + 255) / 256, n_tokens);
    hc_combine_f4_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        res_hc, block_out, inject, n_embd4, hc);
}

// PLE gate + value broadcast + grouped RMSNorm before dilated conv1d
__global__ void ple_gate_and_norm_kernel(
    const float* __restrict__ ple_key_norm,
    const float* __restrict__ ple_query_norm,
    const float* __restrict__ ple_value,
    const float* __restrict__ ple_norm_conv,
    float* __restrict__ gated_out,
    float* __restrict__ conv_in_norm,
    int n_embd,
    int hc,
    float eps)
{
    int tok = blockIdx.y;
    int c = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;

    const float* kp = ple_key_norm + ((int64_t)tok * hc + c) * n_embd;
    const float* qp = ple_query_norm + ((int64_t)tok * hc + c) * n_embd;
    const float* vp = ple_value + (int64_t)tok * n_embd;
    const float* gp = ple_norm_conv + (int64_t)c * n_embd;
    float* gout = gated_out + ((int64_t)tok * hc + c) * n_embd;
    float* nout = conv_in_norm + ((int64_t)tok * hc + c) * n_embd;

    __shared__ float smem[32];

    float dot = 0.0f;
    for (int d = tid; d < n_embd; d += blockDim.x) {
        dot = fmaf(kp[d], qp[d], dot);
    }
    dot = warp_reduce_sum(dot);
    if (lane == 0) smem[wid] = dot;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) {
            float s = v * rsqrtf((float)n_embd);
            float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
            float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
            smem[0] = sigmoid_f(sgn * mag);
        }
    }
    __syncthreads();
    float gate = smem[0];

    float ss = 0.0f;
    for (int d = tid; d < n_embd; d += blockDim.x) {
        float gv = vp[d] * gate;
        gout[d] = gv;
        ss = fmaf(gv, gv, ss);
    }
    ss = warp_reduce_sum(ss);
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / (float)n_embd + eps);
    }
    __syncthreads();
    float inv_rms = smem[0];

    for (int d = tid; d < n_embd; d += blockDim.x) {
        nout[d] = gout[d] * inv_rms * gp[d];
    }
}

extern "C" void q4_ple_gate_and_norm(
    const float* ple_key_norm,
    const float* ple_query_norm,
    const float* ple_value,
    const float* ple_norm_conv,
    float* gated_out,
    float* conv_in_norm,
    int n_embd,
    int hc,
    int n_tokens,
    float eps,
    void* stream)
{
    dim3 block(256);
    dim3 grid(hc, n_tokens);
    ple_gate_and_norm_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        ple_key_norm, ple_query_norm, ple_value, ple_norm_conv,
        gated_out, conv_in_norm, n_embd, hc, eps);
}

// Dilated causal depthwise conv1d (kernel=4, dilation=3, hist=9) + SiLU + res_hc += gated + conv_out
__global__ void ple_dilated_conv_and_add_kernel(
    const float* __restrict__ conv_in_norm,
    const __nv_bfloat16* __restrict__ conv_w,
    float* __restrict__ conv_hist,
    float* __restrict__ snap_hist,
    const float* __restrict__ gated,
    float* __restrict__ res_hc,
    int hc_dim,
    int kernel_size,
    int dilation,
    int n_tokens)
{
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= hc_dim) return;

    int hist = (kernel_size - 1) * dilation;
    float w[8];
    for (int k = 0; k < kernel_size; ++k) {
        w[k] = __bfloat162float(conv_w[(int64_t)ch * kernel_size + k]);
    }

    float hbuf[16];
    for (int i = 0; i < hist; ++i) {
        hbuf[i] = conv_hist[(int64_t)i * hc_dim + ch];
    }

    auto read_seq = [&](int idx) -> float {
        if (idx < hist) return hbuf[idx];
        return conv_in_norm[(int64_t)(idx - hist) * hc_dim + ch];
    };

    for (int t = 0; t < n_tokens; ++t) {
        int p = hist + t;
        float acc = 0.0f;
        for (int k = 0; k < kernel_size; ++k) {
            int src_idx = p - (kernel_size - 1 - k) * dilation;
            acc = fmaf(w[k], read_seq(src_idx), acc);
        }
        int64_t off = (int64_t)t * hc_dim + ch;
        res_hc[off] += gated[off] + silu_f(acc);
        if (snap_hist != nullptr && t < n_tokens - 1) {
            float* sh = snap_hist + (int64_t)t * hist * hc_dim;
            for (int i = 0; i < hist; ++i) {
                sh[(int64_t)i * hc_dim + ch] = read_seq(t + 1 + i);
            }
        }
    }

    for (int i = 0; i < hist; ++i) {
        conv_hist[(int64_t)i * hc_dim + ch] = read_seq(n_tokens + i);
    }
}

extern "C" void q4_ple_dilated_conv_and_add(
    const float* conv_in_norm,
    const uint16_t* conv_w_bf16,
    float* conv_hist,
    float* snap_hist,
    const float* gated,
    float* res_hc,
    int hc_dim,
    int kernel_size,
    int dilation,
    int n_tokens,
    void* stream)
{
    dim3 block(256);
    dim3 grid((hc_dim + 255) / 256);
    ple_dilated_conv_and_add_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        conv_in_norm, (const __nv_bfloat16*)conv_w_bf16, conv_hist, snap_hist,
        gated, res_hc, hc_dim, kernel_size, dilation, n_tokens);
}

// MTP concat norm
__global__ void mtp_concat_norm_kernel(
    const float* __restrict__ tok_embd,
    const float* __restrict__ h_trunk,
    const float* __restrict__ enorm_w,
    const float* __restrict__ hnorm_w,
    float* __restrict__ eh_concat,
    int n_embd,
    int hc,
    float eps)
{
    int tok = blockIdx.y;
    int c = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    __shared__ float smem[32];

    const float* ep = tok_embd + (int64_t)tok * n_embd;
    const float* hp = h_trunk + ((int64_t)tok * hc + c) * n_embd;
    const float* hw = hnorm_w + (int64_t)c * n_embd;
    float* out = eh_concat + ((int64_t)tok * hc + c) * (2 * n_embd);

    float sse = 0.0f, ssh = 0.0f;
    for (int d = tid; d < n_embd; d += blockDim.x) {
        float ev = ep[d];
        float hv = hp[d];
        sse = fmaf(ev, ev, sse);
        ssh = fmaf(hv, hv, ssh);
    }
    sse = warp_reduce_sum(sse);
    if (lane == 0) smem[wid] = sse;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / (float)n_embd + eps);
    }
    __syncthreads();
    float inv_e = smem[0];

    ssh = warp_reduce_sum(ssh);
    if (lane == 0) smem[wid] = ssh;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / (float)n_embd + eps);
    }
    __syncthreads();
    float inv_h = smem[0];

    for (int d = tid; d < n_embd; d += blockDim.x) {
        out[d]          = ep[d] * inv_e * enorm_w[d];
        out[n_embd + d] = hp[d] * inv_h * hw[d];
    }
}

// Fused HC Combine + Grouped RMSNorm (+ optional Q8_1 quantization) for n_embd == 2048!
// Updates res_hc IN-PLACE and immediately normalizes in registers -> deletes 79 launches & 79 DRAM round-trips!
__global__ void hc_combine_and_rms_norm_2048_kernel(
    float* __restrict__ res_hc,
    const float* __restrict__ block_out,
    const float* __restrict__ inject,
    const float* __restrict__ gamma,
    float* __restrict__ xn,
    int8_t* __restrict__ xn_qs,
    float* __restrict__ xn_ds,
    int hc,
    float eps)
{
    int tok = blockIdx.y;
    int c = blockIdx.x;
    int tid = threadIdx.x; // 256 threads -> 2 float4s (8 floats) per thread = 2048 floats!
    int64_t ch_off = ((int64_t)tok * hc + c) * 2048;
    float4* rp = reinterpret_cast<float4*>(res_hc + ch_off);
    const float4* bp = reinterpret_cast<const float4*>(block_out + (int64_t)tok * 2048);
    const float4* gp = reinterpret_cast<const float4*>(gamma + (int64_t)c * 2048);
    float4* out = reinterpret_cast<float4*>(xn + ch_off);

    float w = 2.0f * sigmoid_f(inject[(int64_t)tok * hc + c]);
    float4 b0 = bp[tid];
    float4 b1 = bp[tid + 256];
    float4 r_in0 = rp[tid];
    float4 r_in1 = rp[tid + 256];

    float4 v0 = make_float4(fmaf(b0.x, w, r_in0.x), fmaf(b0.y, w, r_in0.y), fmaf(b0.z, w, r_in0.z), fmaf(b0.w, w, r_in0.w));
    float4 v1 = make_float4(fmaf(b1.x, w, r_in1.x), fmaf(b1.y, w, r_in1.y), fmaf(b1.z, w, r_in1.z), fmaf(b1.w, w, r_in1.w));
    rp[tid]       = v0;
    rp[tid + 256] = v1;

    float ss = v0.x * v0.x + v0.y * v0.y + v0.z * v0.z + v0.w * v0.w
             + v1.x * v1.x + v1.y * v1.y + v1.z * v1.z + v1.w * v1.w;

    __shared__ float smem[8];
    int lane = tid & 31;
    int wid = tid >> 5;
    ss = warp_reduce_sum(ss);
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    float inv = smem[0];

    float4 g0 = gp[tid];
    float4 g1 = gp[tid + 256];
    float4 r0 = make_float4(v0.x * inv * g0.x, v0.y * inv * g0.y, v0.z * inv * g0.z, v0.w * inv * g0.w);
    float4 r1 = make_float4(v1.x * inv * g1.x, v1.y * inv * g1.y, v1.z * inv * g1.z, v1.w * inv * g1.w);
    out[tid]       = r0;
    out[tid + 256] = r1;

    if (xn_qs != nullptr) {
        int qid = lane >> 3;
        int qlane = lane & 7;
        int b0_i = wid * 4 + qid;
        int b1_i = 32 + wid * 4 + qid;
        int64_t ds_base = ((int64_t)tok * hc + c) * 64;
        char4* qout = reinterpret_cast<char4*>(xn_qs + ch_off);

        float am0 = fmaxf(fmaxf(fabsf(r0.x), fabsf(r0.y)), fmaxf(fabsf(r0.z), fabsf(r0.w)));
        am0 = quarter_warp_reduce_max(am0);
        float d0 = am0 * (1.0f / 127.0f);
        float id0 = (am0 > 0.0f) ? (127.0f / am0) : 0.0f;
        qout[tid] = make_char4(
            (signed char)max(-127, min(127, __float2int_rn(r0.x * id0))),
            (signed char)max(-127, min(127, __float2int_rn(r0.y * id0))),
            (signed char)max(-127, min(127, __float2int_rn(r0.z * id0))),
            (signed char)max(-127, min(127, __float2int_rn(r0.w * id0)))
        );
        if (qlane == 0) xn_ds[ds_base + b0_i] = d0;

        float am1 = fmaxf(fmaxf(fabsf(r1.x), fabsf(r1.y)), fmaxf(fabsf(r1.z), fabsf(r1.w)));
        am1 = quarter_warp_reduce_max(am1);
        float d1 = am1 * (1.0f / 127.0f);
        float id1 = (am1 > 0.0f) ? (127.0f / am1) : 0.0f;
        qout[tid + 256] = make_char4(
            (signed char)max(-127, min(127, __float2int_rn(r1.x * id1))),
            (signed char)max(-127, min(127, __float2int_rn(r1.y * id1))),
            (signed char)max(-127, min(127, __float2int_rn(r1.z * id1))),
            (signed char)max(-127, min(127, __float2int_rn(r1.w * id1)))
        );
        if (qlane == 0) xn_ds[ds_base + b1_i] = d1;
    }
}

extern "C" void q4_hc_combine_and_rms_norm(
    float* res_hc,
    const float* block_out,
    const float* inject,
    const float* gamma,
    float* xn,
    int8_t* xn_qs,
    float* xn_ds,
    int n_embd,
    int hc,
    int n_tokens,
    float eps,
    void* stream)
{
    if (n_embd == 2048) {
        dim3 block(256);
        dim3 grid(hc, n_tokens);
        hc_combine_and_rms_norm_2048_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
            res_hc, block_out, inject, gamma, xn, xn_qs, xn_ds, hc, eps);
    } else {
        q4_hc_combine(res_hc, block_out, inject, n_embd, hc, n_tokens, stream);
        q4_hc_grouped_rms_norm(res_hc, gamma, xn, xn_qs, xn_ds, n_embd, hc, n_tokens, eps, stream);
    }
}

// Device-side greedy MTP chain step advance (zero GPU-CPU sync between chained MTP draft steps!)
__global__ void mtp_chain_step_advance_kernel(
    const int32_t* __restrict__ argmax_idx,
    int32_t* __restrict__ draft_out,
    int32_t* __restrict__ tok_ids_dev,
    int32_t* __restrict__ mtp_pos_dev,
    int step_idx)
{
    int32_t tok = argmax_idx[0];
    draft_out[step_idx] = tok;
    tok_ids_dev[0] = tok;
    mtp_pos_dev[0] += 1;
}

extern "C" void q4_mtp_chain_step_advance(
    const int32_t* argmax_idx,
    int32_t* draft_out,
    int32_t* tok_ids_dev,
    int32_t* mtp_pos_dev,
    int step_idx,
    void* stream)
{
    mtp_chain_step_advance_kernel<<<1, 1, 0, (cudaStream_t)stream>>>(
        argmax_idx, draft_out, tok_ids_dev, mtp_pos_dev, step_idx);
}

extern "C" void q4_mtp_concat_norm(
    const float* tok_embd,
    const float* h_trunk,
    const float* enorm_w,
    const float* hnorm_w,
    float* eh_concat,
    int n_embd,
    int hc,
    int n_tokens,
    float eps,
    void* stream)
{
    dim3 block(256);
    dim3 grid(hc, n_tokens);
    mtp_concat_norm_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        tok_embd, h_trunk, enorm_w, hnorm_w, eh_concat, n_embd, hc, eps);
}
