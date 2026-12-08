#include "api.h"
#include "common.cuh"

// ============================================================================
// Native sm_89 CUDA K-Quant (Q4_K, Q5_K, Q6_K) & IQ4_NL Kernels
// Zero-branch hardware __dp4a INT8 dot products against pre-quantized Q8_1
// ============================================================================

__device__ __constant__ int8_t KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

// Repack raw GGML Q6_K (210B/block, 2B-aligned) -> 100% aligned SOA (0 extra VRAM bytes!)
__global__ void repack_q6_k_to_soa_kernel(
    const uint8_t* __restrict__ raw,
    uint8_t* __restrict__ dst_ql,
    uint8_t* __restrict__ dst_qh,
    int8_t* __restrict__ dst_scales,
    uint16_t* __restrict__ dst_d,
    int64_t total_blocks)
{
    int64_t b = (int64_t)blockIdx.x * blockDim.y + threadIdx.y;
    if (b >= total_blocks) return;
    int lane = threadIdx.x; // 0..31
    const uint8_t* p = raw + b * 210LL;

    // 128B ql (4 bytes per lane)
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int idx = lane + i * 32;
        dst_ql[b * 128LL + idx] = p[idx];
    }
    // 64B qh (2 bytes per lane)
    dst_qh[b * 64LL + lane]      = p[128 + lane];
    dst_qh[b * 64LL + lane + 32] = p[160 + lane];
    // 16B scales
    if (lane < 16) {
        dst_scales[b * 16LL + lane] = (int8_t)p[192 + lane];
    }
    // 2B f16 d
    if (lane == 0) {
        dst_d[b] = (uint16_t)p[208] | ((uint16_t)p[209] << 8);
    }
}

extern "C" void q4_repack_q6_k_to_soa(
    const void* raw_q6_k,
    uint8_t* dst_ql,
    uint8_t* dst_qh,
    int8_t* dst_scales,
    uint16_t* dst_d,
    int64_t n_rows,
    int64_t k_cols,
    void* stream)
{
    int64_t total_blocks = n_rows * (k_cols / 256);
    dim3 block(32, 8);
    int64_t offset = 0;
    const int64_t max_blocks_per_launch = 65535LL * 8LL;
    while (offset < total_blocks) {
        int64_t count = total_blocks - offset;
        if (count > max_blocks_per_launch) count = max_blocks_per_launch;
        dim3 grid((unsigned)((count + 7) / 8));
        repack_q6_k_to_soa_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
            (const uint8_t*)raw_q6_k + offset * 210LL,
            dst_ql + offset * 128LL,
            dst_qh + offset * 64LL,
            dst_scales + offset * 16LL,
            dst_d + offset,
            count);
        offset += count;
    }
}

// ============================================================================
// Device inline warp-lockstep super-block dot helpers (1 warp = 256 elements)
// ============================================================================

__device__ __forceinline__ void get_scale_min_k4_dev(int j, const uint8_t* sc_p, int& sc, int& m) {
    if (j < 4) {
        sc = sc_p[j] & 63;
        m  = sc_p[j + 4] & 63;
    } else {
        sc = (sc_p[j + 4] & 0x0F) | ((sc_p[j - 4] >> 6) << 4);
        m  = (sc_p[j + 4] >> 4)   | ((sc_p[j]     >> 6) << 4);
    }
}

__device__ __forceinline__ float dot_q4_k_q8_1_lane(
    const uint8_t* __restrict__ blk,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xd,
    int lane)
{
    const int j     = lane >> 2;
    const int chunk = lane & 3;
    const int pair  = j >> 1;
    const int is_hi = j & 1;

    const uint16_t* hdr = reinterpret_cast<const uint16_t*>(blk);
    float d    = __half2float(__ushort_as_half(hdr[0]));
    float dmin = __half2float(__ushort_as_half(hdr[1]));
    int sc, m;
    get_scale_min_k4_dev(j, blk + 4, sc, m);

    uint2 q2 = *reinterpret_cast<const uint2*>(blk + 16 + pair * 32 + chunk * 8);
    uint32_t v0 = is_hi ? ((q2.x >> 4) & 0x0F0F0F0Fu) : (q2.x & 0x0F0F0F0Fu);
    uint32_t v1 = is_hi ? ((q2.y >> 4) & 0x0F0F0F0Fu) : (q2.y & 0x0F0F0F0Fu);

    int2 x2 = *reinterpret_cast<const int2*>(xq + j * 32 + chunk * 8);
    int dot = __dp4a((int)v0, x2.x, __dp4a((int)v1, x2.y, 0));
    int sx  = __dp4a(0x01010101, x2.x, __dp4a(0x01010101, x2.y, 0));
    return xd[j] * (d * (float)sc * (float)dot - dmin * (float)m * (float)sx);
}

__device__ __forceinline__ float dot_q5_k_q8_1_lane(
    const uint8_t* __restrict__ blk,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xd,
    int lane)
{
    const int j     = lane >> 2;
    const int chunk = lane & 3;
    const int pair  = j >> 1;
    const int is_hi = j & 1;

    const uint16_t* hdr = reinterpret_cast<const uint16_t*>(blk);
    float d    = __half2float(__ushort_as_half(hdr[0]));
    float dmin = __half2float(__ushort_as_half(hdr[1]));
    int sc, m;
    get_scale_min_k4_dev(j, blk + 4, sc, m);

    uint2 h2 = *reinterpret_cast<const uint2*>(blk + 16 + chunk * 8);
    uint2 q2 = *reinterpret_cast<const uint2*>(blk + 48 + pair * 32 + chunk * 8);
    uint32_t v0 = (is_hi ? ((q2.x >> 4) & 0x0F0F0F0Fu) : (q2.x & 0x0F0F0F0Fu))
                | (((h2.x >> j) & 0x01010101u) << 4);
    uint32_t v1 = (is_hi ? ((q2.y >> 4) & 0x0F0F0F0Fu) : (q2.y & 0x0F0F0F0Fu))
                | (((h2.y >> j) & 0x01010101u) << 4);

    int2 x2 = *reinterpret_cast<const int2*>(xq + j * 32 + chunk * 8);
    int dot = __dp4a((int)v0, x2.x, __dp4a((int)v1, x2.y, 0));
    int sx  = __dp4a(0x01010101, x2.x, __dp4a(0x01010101, x2.y, 0));
    return xd[j] * (d * (float)sc * (float)dot - dmin * (float)m * (float)sx);
}

__device__ __forceinline__ float dot_q6_k_q8_1_lane(
    const uint8_t* __restrict__ ql_b,
    const uint8_t* __restrict__ qh_b,
    const int8_t* __restrict__ sc_b,
    uint16_t d_u16,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xd,
    int lane)
{
    const int half  = lane >> 4;
    const int group = (lane >> 2) & 3;
    const int chunk = lane & 3;
    const int is    = chunk >> 1;

    float d  = __half2float(__ushort_as_half(d_u16));
    float sc = (float)sc_b[half * 8 + group * 2 + is];

    uint2 ql2 = *reinterpret_cast<const uint2*>(ql_b + half * 64 + (group & 1) * 32 + chunk * 8);
    uint2 qh2 = *reinterpret_cast<const uint2*>(qh_b + half * 32 + chunk * 8);

    const int sh_ql = (group >= 2) ? 4 : 0;
    const int sh_qh = group * 2;
    uint32_t u0 = ((ql2.x >> sh_ql) & 0x0F0F0F0Fu) | (((qh2.x >> sh_qh) & 0x03030303u) << 4);
    uint32_t u1 = ((ql2.y >> sh_ql) & 0x0F0F0F0Fu) | (((qh2.y >> sh_qh) & 0x03030303u) << 4);

    int2 x2 = *reinterpret_cast<const int2*>(xq + half * 128 + group * 32 + chunk * 8);
    int dot = __dp4a((int)u0, x2.x, __dp4a((int)u1, x2.y, 0));
    int sx  = __dp4a(0x01010101, x2.x, __dp4a(0x01010101, x2.y, 0));
    float dx = xd[half * 4 + group];
    return (d * sc * dx) * (float)(dot - 32 * sx);
}

// ============================================================================
// 1. Dense GEMV: Q4_K / Q5_K / Q6_K (tiled T_TILE=1 and T_TILE=4 for MTP!)
// ============================================================================

template <int T_TILE, int KIND> // KIND: 4=Q4_K, 5=Q5_K
__global__ void gemv_q45_k_kernel(
    const uint8_t* __restrict__ w_raw,
    const int8_t* __restrict__ x_qs,
    const float* __restrict__ x_ds,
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
    constexpr int BLK_B = (KIND == 4) ? 144 : 176;
    int nsb = k_cols >> 8;
    int nb32 = k_cols >> 5;
    const uint8_t* w_row = w_raw + (int64_t)row * nsb * BLK_B;

    float acc[T_TILE];
    #pragma unroll
    for (int t = 0; t < T_TILE; ++t) acc[t] = 0.0f;

    const int j     = lane >> 2;
    const int chunk = lane & 3;
    const int pair  = j >> 1;
    const int is_hi = j & 1;

    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = w_row + sb * BLK_B;
        const uint16_t* hdr = reinterpret_cast<const uint16_t*>(blk);
        float d    = __half2float(__ushort_as_half(hdr[0]));
        float dmin = __half2float(__ushort_as_half(hdr[1]));
        int sc, m;
        get_scale_min_k4_dev(j, blk + 4, sc, m);
        float d_sc = d * (float)sc;
        float dm_m = dmin * (float)m;

        uint32_t v0, v1;
        if constexpr (KIND == 4) {
            uint2 q2 = *reinterpret_cast<const uint2*>(blk + 16 + pair * 32 + chunk * 8);
            v0 = is_hi ? ((q2.x >> 4) & 0x0F0F0F0Fu) : (q2.x & 0x0F0F0F0Fu);
            v1 = is_hi ? ((q2.y >> 4) & 0x0F0F0F0Fu) : (q2.y & 0x0F0F0F0Fu);
        } else {
            uint2 h2 = *reinterpret_cast<const uint2*>(blk + 16 + chunk * 8);
            uint2 q2 = *reinterpret_cast<const uint2*>(blk + 48 + pair * 32 + chunk * 8);
            v0 = (is_hi ? ((q2.x >> 4) & 0x0F0F0F0Fu) : (q2.x & 0x0F0F0F0Fu)) | (((h2.x >> j) & 0x01010101u) << 4);
            v1 = (is_hi ? ((q2.y >> 4) & 0x0F0F0F0Fu) : (q2.y & 0x0F0F0F0Fu)) | (((h2.y >> j) & 0x01010101u) << 4);
        }

        #pragma unroll
        for (int t = 0; t < T_TILE; ++t) {
            int tok = tok0 + t;
            if (tok < n_tokens) {
                int2 x2 = *reinterpret_cast<const int2*>(x_qs + (int64_t)tok * k_cols + sb * 256 + j * 32 + chunk * 8);
                int dot = __dp4a((int)v0, x2.x, __dp4a((int)v1, x2.y, 0));
                int sx  = __dp4a(0x01010101, x2.x, __dp4a(0x01010101, x2.y, 0));
                float dx = x_ds[(int64_t)tok * nb32 + sb * 8 + j];
                acc[t] += dx * (d_sc * (float)dot - dm_m * (float)sx);
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < T_TILE; ++t) {
        int tok = tok0 + t;
        if (tok < n_tokens) {
            float s = warp_reduce_sum(acc[t]);
            if (lane == 0) {
                y[(int64_t)tok * n_rows + row] = scale * s;
            }
        }
    }
}

template <int T_TILE>
__global__ void gemv_q6_k_kernel(
    const uint8_t* __restrict__ w_ql,
    const uint8_t* __restrict__ w_qh,
    const int8_t* __restrict__ w_scales,
    const uint16_t* __restrict__ w_d,
    const int8_t* __restrict__ x_qs,
    const float* __restrict__ x_ds,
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
    int nsb = k_cols >> 8;
    int nb32 = k_cols >> 5;
    int64_t sb_row = (int64_t)row * nsb;

    float acc[T_TILE];
    #pragma unroll
    for (int t = 0; t < T_TILE; ++t) acc[t] = 0.0f;

    const int half  = lane >> 4;
    const int group = (lane >> 2) & 3;
    const int chunk = lane & 3;
    const int is    = chunk >> 1;
    const int sh_ql = (group >= 2) ? 4 : 0;
    const int sh_qh = group * 2;
    const int ql_off = half * 64 + (group & 1) * 32 + chunk * 8;
    const int qh_off = half * 32 + chunk * 8;
    const int sc_off = half * 8 + group * 2 + is;
    const int x_off  = half * 128 + group * 32 + chunk * 8;
    const int xd_off = half * 4 + group;

    for (int sb = 0; sb < nsb; ++sb) {
        int64_t bi = sb_row + sb;
        float d_sc = __half2float(__ushort_as_half(w_d[bi])) * (float)w_scales[bi * 16LL + sc_off];
        uint2 ql2 = *reinterpret_cast<const uint2*>(w_ql + bi * 128LL + ql_off);
        uint2 qh2 = *reinterpret_cast<const uint2*>(w_qh + bi * 64LL + qh_off);
        uint32_t u0 = ((ql2.x >> sh_ql) & 0x0F0F0F0Fu) | (((qh2.x >> sh_qh) & 0x03030303u) << 4);
        uint32_t u1 = ((ql2.y >> sh_ql) & 0x0F0F0F0Fu) | (((qh2.y >> sh_qh) & 0x03030303u) << 4);

        #pragma unroll
        for (int t = 0; t < T_TILE; ++t) {
            int tok = tok0 + t;
            if (tok < n_tokens) {
                int2 x2 = *reinterpret_cast<const int2*>(x_qs + (int64_t)tok * k_cols + sb * 256 + x_off);
                int dot = __dp4a((int)u0, x2.x, __dp4a((int)u1, x2.y, 0));
                int sx  = __dp4a(0x01010101, x2.x, __dp4a(0x01010101, x2.y, 0));
                float dx = x_ds[(int64_t)tok * nb32 + sb * 8 + xd_off];
                acc[t] += (d_sc * dx) * (float)(dot - 32 * sx);
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < T_TILE; ++t) {
        int tok = tok0 + t;
        if (tok < n_tokens) {
            float s = warp_reduce_sum(acc[t]);
            if (lane == 0) {
                y[(int64_t)tok * n_rows + row] = scale * s;
            }
        }
    }
}

extern "C" void q4_gemv_q4_k(
    const uint8_t* w_raw, const int8_t* x_qs, const float* x_ds,
    float* y, float scale, int n_rows, int k_cols, int n_tokens, void* stream)
{
    dim3 block(32, 4);
    if (n_tokens == 1) {
        dim3 grid((n_rows + 3) / 4, 1);
        gemv_q45_k_kernel<1, 4><<<grid, block, 0, (cudaStream_t)stream>>>(
            w_raw, x_qs, x_ds, y, scale, n_rows, k_cols, n_tokens);
    } else {
        dim3 grid((n_rows + 3) / 4, (n_tokens + 3) / 4);
        gemv_q45_k_kernel<4, 4><<<grid, block, 0, (cudaStream_t)stream>>>(
            w_raw, x_qs, x_ds, y, scale, n_rows, k_cols, n_tokens);
    }
}

extern "C" void q4_gemv_q5_k(
    const uint8_t* w_raw, const int8_t* x_qs, const float* x_ds,
    float* y, float scale, int n_rows, int k_cols, int n_tokens, void* stream)
{
    dim3 block(32, 4);
    if (n_tokens == 1) {
        dim3 grid((n_rows + 3) / 4, 1);
        gemv_q45_k_kernel<1, 5><<<grid, block, 0, (cudaStream_t)stream>>>(
            w_raw, x_qs, x_ds, y, scale, n_rows, k_cols, n_tokens);
    } else {
        dim3 grid((n_rows + 3) / 4, (n_tokens + 3) / 4);
        gemv_q45_k_kernel<4, 5><<<grid, block, 0, (cudaStream_t)stream>>>(
            w_raw, x_qs, x_ds, y, scale, n_rows, k_cols, n_tokens);
    }
}

extern "C" void q4_gemv_q6_k(
    const uint8_t* w_ql, const uint8_t* w_qh, const int8_t* w_scales, const uint16_t* w_d,
    const int8_t* x_qs, const float* x_ds,
    float* y, float scale, int n_rows, int k_cols, int n_tokens, void* stream)
{
    dim3 block(32, 4);
    if (n_tokens == 1) {
        dim3 grid((n_rows + 3) / 4, 1);
        gemv_q6_k_kernel<1><<<grid, block, 0, (cudaStream_t)stream>>>(
            w_ql, w_qh, w_scales, w_d, x_qs, x_ds, y, scale, n_rows, k_cols, n_tokens);
    } else {
        dim3 grid((n_rows + 3) / 4, (n_tokens + 3) / 4);
        gemv_q6_k_kernel<4><<<grid, block, 0, (cudaStream_t)stream>>>(
            w_ql, w_qh, w_scales, w_d, x_qs, x_ds, y, scale, n_rows, k_cols, n_tokens);
    }
}

// ============================================================================
// 2. Token Embedding Lookup: IQ4_NL (18B per 32-elem block)
// ============================================================================

__global__ void embed_iq4_nl_kernel(
    const uint8_t* __restrict__ w_raw,
    const int32_t* __restrict__ token_ids,
    float* __restrict__ out,
    int n_embd,
    int hc_mult)
{
    int tok = blockIdx.y;
    int tid = token_ids[tok];
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= n_embd) return;

    int nb = n_embd >> 5;
    int blk_idx = d >> 5;
    int sub = d & 31;
    const uint8_t* bp = w_raw + ((int64_t)tid * nb + blk_idx) * 18LL;
    uint16_t d_u16 = (uint16_t)bp[0] | ((uint16_t)bp[1] << 8);
    float scale = __half2float(__ushort_as_half(d_u16));
    uint8_t byte = bp[2 + (sub & 15)];
    int idx4 = (sub < 16) ? (byte & 0x0F) : (byte >> 4);
    float val = scale * (float)KVALUES_IQ4NL[idx4];

    for (int c = 0; c < hc_mult; ++c) {
        out[((int64_t)tok * hc_mult + c) * n_embd + d] = val;
    }
}

extern "C" void q4_embed_iq4_nl(
    const uint8_t* w_raw,
    const int32_t* token_ids,
    float* out_res_hc,
    int n_embd,
    int hc_mult,
    int n_tokens,
    void* stream)
{
    dim3 block(256);
    dim3 grid((n_embd + 255) / 256, n_tokens);
    embed_iq4_nl_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        w_raw, token_ids, out_res_hc, n_embd, hc_mult);
}

// ============================================================================
// 3. Fused MoE Gate + Up + SwiGLU: Q4_K / Q5_K / Q6_K
// ============================================================================

template <int KIND> // 4=Q4_K, 5=Q5_K
__global__ void moe_gate_up_swiglu_q45_k_kernel(
    const uint8_t* __restrict__ gate_raw,
    const uint8_t* __restrict__ up_raw,
    const uint8_t* __restrict__ gate_ov,
    const uint8_t* __restrict__ up_ov,
    const int8_t* __restrict__ x_qs,
    const float* __restrict__ x_ds,
    const int32_t* __restrict__ topk_ids,
    float* __restrict__ inter_out,
    int gpu_expert_limit,
    int hidden,
    int inter_local,
    int top_k)
{
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    int slot = blockIdx.y;
    int tok = blockIdx.z;
    if (row >= inter_local) return;

    int eid = topk_ids[(int64_t)tok * top_k + slot];
    if (eid < 0) return;
    bool on_gpu = (eid < gpu_expert_limit);
    if (!on_gpu && (gate_ov == nullptr || up_ov == nullptr)) return;
    int leid = on_gpu ? eid : (eid - gpu_expert_limit);

    int lane = threadIdx.x;
    constexpr int BLK_B = (KIND == 4) ? 144 : 176;
    int nsb = hidden >> 8;
    int nb32 = hidden >> 5;
    int64_t row_off = ((int64_t)leid * inter_local + row) * nsb * BLK_B;

    const uint8_t* g_row = (on_gpu ? gate_raw : gate_ov) + row_off;
    const uint8_t* u_row = (on_gpu ? up_raw   : up_ov)   + row_off;
    const int8_t* xq_base = x_qs + (int64_t)tok * hidden;
    const float*  xd_base = x_ds + (int64_t)tok * nb32;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int sb = 0; sb < nsb; ++sb) {
        const int8_t* xq = xq_base + sb * 256;
        const float*  xd = xd_base + sb * 8;
        if constexpr (KIND == 4) {
            acc_g += dot_q4_k_q8_1_lane(g_row + sb * BLK_B, xq, xd, lane);
            acc_u += dot_q4_k_q8_1_lane(u_row + sb * BLK_B, xq, xd, lane);
        } else {
            acc_g += dot_q5_k_q8_1_lane(g_row + sb * BLK_B, xq, xd, lane);
            acc_u += dot_q5_k_q8_1_lane(u_row + sb * BLK_B, xq, xd, lane);
        }
    }
    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    if (lane == 0) {
        inter_out[((int64_t)tok * top_k + slot) * inter_local + row] = silu_f(acc_g) * acc_u;
    }
}

__global__ void moe_gate_up_swiglu_q6_k_kernel(
    const uint8_t* __restrict__ g_ql, const uint8_t* __restrict__ g_qh,
    const int8_t* __restrict__ g_sc, const uint16_t* __restrict__ g_d,
    const uint8_t* __restrict__ u_ql, const uint8_t* __restrict__ u_qh,
    const int8_t* __restrict__ u_sc, const uint16_t* __restrict__ u_d,
    const uint8_t* __restrict__ go_ql, const uint8_t* __restrict__ go_qh,
    const int8_t* __restrict__ go_sc, const uint16_t* __restrict__ go_d,
    const uint8_t* __restrict__ uo_ql, const uint8_t* __restrict__ uo_qh,
    const int8_t* __restrict__ uo_sc, const uint16_t* __restrict__ uo_d,
    const int8_t* __restrict__ x_qs,
    const float* __restrict__ x_ds,
    const int32_t* __restrict__ topk_ids,
    float* __restrict__ inter_out,
    int gpu_expert_limit,
    int hidden,
    int inter_local,
    int top_k)
{
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    int slot = blockIdx.y;
    int tok = blockIdx.z;
    if (row >= inter_local) return;

    int eid = topk_ids[(int64_t)tok * top_k + slot];
    if (eid < 0) return;
    bool on_gpu = (eid < gpu_expert_limit);
    if (!on_gpu && (go_ql == nullptr || uo_ql == nullptr)) return;
    int leid = on_gpu ? eid : (eid - gpu_expert_limit);

    const uint8_t*  p_gql = on_gpu ? g_ql : go_ql;
    const uint8_t*  p_gqh = on_gpu ? g_qh : go_qh;
    const int8_t*   p_gsc = on_gpu ? g_sc : go_sc;
    const uint16_t* p_gd  = on_gpu ? g_d  : go_d;
    const uint8_t*  p_uql = on_gpu ? u_ql : uo_ql;
    const uint8_t*  p_uqh = on_gpu ? u_qh : uo_qh;
    const int8_t*   p_usc = on_gpu ? u_sc : uo_sc;
    const uint16_t* p_ud  = on_gpu ? u_d  : uo_d;

    int lane = threadIdx.x;
    int nsb = hidden >> 8;
    int nb32 = hidden >> 5;
    int64_t sb_row = ((int64_t)leid * inter_local + row) * nsb;

    const int8_t* xq_base = x_qs + (int64_t)tok * hidden;
    const float*  xd_base = x_ds + (int64_t)tok * nb32;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int sb = 0; sb < nsb; ++sb) {
        int64_t bi = sb_row + sb;
        const int8_t* xq = xq_base + sb * 256;
        const float*  xd = xd_base + sb * 8;
        acc_g += dot_q6_k_q8_1_lane(p_gql + bi * 128LL, p_gqh + bi * 64LL, p_gsc + bi * 16LL, p_gd[bi], xq, xd, lane);
        acc_u += dot_q6_k_q8_1_lane(p_uql + bi * 128LL, p_uqh + bi * 64LL, p_usc + bi * 16LL, p_ud[bi], xq, xd, lane);
    }
    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    if (lane == 0) {
        inter_out[((int64_t)tok * top_k + slot) * inter_local + row] = silu_f(acc_g) * acc_u;
    }
}

extern "C" void q4_moe_gate_up_swiglu_q4_k(
    const uint8_t* gate_raw, const uint8_t* up_raw,
    const uint8_t* gate_ov, const uint8_t* up_ov,
    const int8_t* x_qs, const float* x_ds,
    const int32_t* topk_ids, float* inter_out,
    int gpu_expert_limit, int hidden, int inter_local, int top_k, int n_tokens, void* stream)
{
    dim3 block(32, 4);
    dim3 grid((inter_local + 3) / 4, top_k, n_tokens);
    moe_gate_up_swiglu_q45_k_kernel<4><<<grid, block, 0, (cudaStream_t)stream>>>(
        gate_raw, up_raw, gate_ov, up_ov, x_qs, x_ds, topk_ids, inter_out,
        gpu_expert_limit, hidden, inter_local, top_k);
}

extern "C" void q4_moe_gate_up_swiglu_q5_k(
    const uint8_t* gate_raw, const uint8_t* up_raw,
    const uint8_t* gate_ov, const uint8_t* up_ov,
    const int8_t* x_qs, const float* x_ds,
    const int32_t* topk_ids, float* inter_out,
    int gpu_expert_limit, int hidden, int inter_local, int top_k, int n_tokens, void* stream)
{
    dim3 block(32, 4);
    dim3 grid((inter_local + 3) / 4, top_k, n_tokens);
    moe_gate_up_swiglu_q45_k_kernel<5><<<grid, block, 0, (cudaStream_t)stream>>>(
        gate_raw, up_raw, gate_ov, up_ov, x_qs, x_ds, topk_ids, inter_out,
        gpu_expert_limit, hidden, inter_local, top_k);
}

extern "C" void q4_moe_gate_up_swiglu_q6_k(
    const uint8_t* g_ql, const uint8_t* g_qh, const int8_t* g_sc, const uint16_t* g_d,
    const uint8_t* u_ql, const uint8_t* u_qh, const int8_t* u_sc, const uint16_t* u_d,
    const uint8_t* go_ql, const uint8_t* go_qh, const int8_t* go_sc, const uint16_t* go_d,
    const uint8_t* uo_ql, const uint8_t* uo_qh, const int8_t* uo_sc, const uint16_t* uo_d,
    const int8_t* x_qs, const float* x_ds,
    const int32_t* topk_ids, float* inter_out,
    int gpu_expert_limit, int hidden, int inter_local, int top_k, int n_tokens, void* stream)
{
    dim3 block(32, 4);
    dim3 grid((inter_local + 3) / 4, top_k, n_tokens);
    moe_gate_up_swiglu_q6_k_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        g_ql, g_qh, g_sc, g_d, u_ql, u_qh, u_sc, u_d,
        go_ql, go_qh, go_sc, go_d, uo_ql, uo_qh, uo_sc, uo_d,
        x_qs, x_ds, topk_ids, inter_out,
        gpu_expert_limit, hidden, inter_local, top_k);
}

// ============================================================================
// 4. Fused MoE Down + WeightedSum across top_k slots: Q4_K / Q5_K / Q6_K
// ============================================================================

template <int KIND> // 4=Q4_K, 5=Q5_K
__global__ void moe_down_weighted_sum_q45_k_kernel(
    const uint8_t* __restrict__ down_raw,
    const uint8_t* __restrict__ down_ov,
    const int8_t* __restrict__ inter_qs,
    const float* __restrict__ inter_ds,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    float* __restrict__ moe_out,
    int gpu_expert_limit,
    int hidden,
    int inter_local,
    int top_k)
{
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    int tok = blockIdx.y;
    if (row >= hidden) return;
    int lane = threadIdx.x;
    constexpr int BLK_B = (KIND == 4) ? 144 : 176;
    int nsb = inter_local >> 8;
    int nb32 = inter_local >> 5;

    float lane_total = 0.0f;
    for (int slot = 0; slot < top_k; ++slot) {
        int eid = topk_ids[(int64_t)tok * top_k + slot];
        if (eid < 0) continue;
        bool on_gpu = (eid < gpu_expert_limit);
        if (!on_gpu && down_ov == nullptr) continue;
        int leid = on_gpu ? eid : (eid - gpu_expert_limit);
        float rw = topk_weights[(int64_t)tok * top_k + slot];

        const uint8_t* d_row = (on_gpu ? down_raw : down_ov) + ((int64_t)leid * hidden + row) * nsb * BLK_B;
        const int8_t* iq_base = inter_qs + ((int64_t)tok * top_k + slot) * inter_local;
        const float*  id_base = inter_ds + ((int64_t)tok * top_k + slot) * nb32;

        float slot_acc = 0.0f;
        for (int sb = 0; sb < nsb; ++sb) {
            if constexpr (KIND == 4) {
                slot_acc += dot_q4_k_q8_1_lane(d_row + sb * BLK_B, iq_base + sb * 256, id_base + sb * 8, lane);
            } else {
                slot_acc += dot_q5_k_q8_1_lane(d_row + sb * BLK_B, iq_base + sb * 256, id_base + sb * 8, lane);
            }
        }
        lane_total = fmaf(rw, slot_acc, lane_total);
    }

    float total = warp_reduce_sum(lane_total);
    if (lane == 0) {
        moe_out[(int64_t)tok * hidden + row] = total;
    }
}

__global__ void moe_down_weighted_sum_q6_k_kernel(
    const uint8_t* __restrict__ d_ql,
    const uint8_t* __restrict__ d_qh,
    const int8_t* __restrict__ d_sc,
    const uint16_t* __restrict__ d_d,
    const uint8_t* __restrict__ do_ql,
    const uint8_t* __restrict__ do_qh,
    const int8_t* __restrict__ do_sc,
    const uint16_t* __restrict__ do_d,
    const int8_t* __restrict__ inter_qs,
    const float* __restrict__ inter_ds,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    float* __restrict__ moe_out,
    int gpu_expert_limit,
    int hidden,
    int inter_local,
    int top_k)
{
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    int tok = blockIdx.y;
    if (row >= hidden) return;
    int lane = threadIdx.x;
    int nsb = inter_local >> 8;
    int nb32 = inter_local >> 5;

    float lane_total = 0.0f;
    for (int slot = 0; slot < top_k; ++slot) {
        int eid = topk_ids[(int64_t)tok * top_k + slot];
        if (eid < 0) continue;
        bool on_gpu = (eid < gpu_expert_limit);
        if (!on_gpu && do_ql == nullptr) continue;
        int leid = on_gpu ? eid : (eid - gpu_expert_limit);
        float rw = topk_weights[(int64_t)tok * top_k + slot];

        const uint8_t*  p_ql = on_gpu ? d_ql : do_ql;
        const uint8_t*  p_qh = on_gpu ? d_qh : do_qh;
        const int8_t*   p_sc = on_gpu ? d_sc : do_sc;
        const uint16_t* p_d  = on_gpu ? d_d  : do_d;

        int64_t sb_row = ((int64_t)leid * hidden + row) * nsb;
        const int8_t* iq_base = inter_qs + ((int64_t)tok * top_k + slot) * inter_local;
        const float*  id_base = inter_ds + ((int64_t)tok * top_k + slot) * nb32;

        float slot_acc = 0.0f;
        for (int sb = 0; sb < nsb; ++sb) {
            int64_t bi = sb_row + sb;
            slot_acc += dot_q6_k_q8_1_lane(
                p_ql + bi * 128LL, p_qh + bi * 64LL, p_sc + bi * 16LL, p_d[bi],
                iq_base + sb * 256, id_base + sb * 8, lane);
        }
        lane_total = fmaf(rw, slot_acc, lane_total);
    }

    float total = warp_reduce_sum(lane_total);
    if (lane == 0) {
        moe_out[(int64_t)tok * hidden + row] = total;
    }
}

extern "C" void q4_moe_down_weighted_sum_q4_k(
    const uint8_t* down_raw, const uint8_t* down_ov,
    const int8_t* inter_qs, const float* inter_ds,
    const int32_t* topk_ids, const float* topk_weights, float* moe_out,
    int gpu_expert_limit, int hidden, int inter_local, int top_k, int n_tokens, void* stream)
{
    dim3 block(32, 4);
    dim3 grid((hidden + 3) / 4, n_tokens);
    moe_down_weighted_sum_q45_k_kernel<4><<<grid, block, 0, (cudaStream_t)stream>>>(
        down_raw, down_ov, inter_qs, inter_ds, topk_ids, topk_weights, moe_out,
        gpu_expert_limit, hidden, inter_local, top_k);
}

extern "C" void q4_moe_down_weighted_sum_q5_k(
    const uint8_t* down_raw, const uint8_t* down_ov,
    const int8_t* inter_qs, const float* inter_ds,
    const int32_t* topk_ids, const float* topk_weights, float* moe_out,
    int gpu_expert_limit, int hidden, int inter_local, int top_k, int n_tokens, void* stream)
{
    dim3 block(32, 4);
    dim3 grid((hidden + 3) / 4, n_tokens);
    moe_down_weighted_sum_q45_k_kernel<5><<<grid, block, 0, (cudaStream_t)stream>>>(
        down_raw, down_ov, inter_qs, inter_ds, topk_ids, topk_weights, moe_out,
        gpu_expert_limit, hidden, inter_local, top_k);
}

extern "C" void q4_moe_down_weighted_sum_q6_k(
    const uint8_t* d_ql, const uint8_t* d_qh, const int8_t* d_sc, const uint16_t* d_d,
    const uint8_t* do_ql, const uint8_t* do_qh, const int8_t* do_sc, const uint16_t* do_d,
    const int8_t* inter_qs, const float* inter_ds,
    const int32_t* topk_ids, const float* topk_weights, float* moe_out,
    int gpu_expert_limit, int hidden, int inter_local, int top_k, int n_tokens, void* stream)
{
    dim3 block(32, 4);
    dim3 grid((hidden + 3) / 4, n_tokens);
    moe_down_weighted_sum_q6_k_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        d_ql, d_qh, d_sc, d_d, do_ql, do_qh, do_sc, do_d,
        inter_qs, inter_ds, topk_ids, topk_weights, moe_out,
        gpu_expert_limit, hidden, inter_local, top_k);
}

// ============================================================================
// 5. Shared Expert Gate+Up+SwiGLU & Down+GatedAdd for Q5_K (embedded blk.40 MTP!)
// ============================================================================

template <int KIND> // 4=Q4_K, 5=Q5_K
__global__ void shexp_gate_up_swiglu_q45_k_kernel(
    const uint8_t* __restrict__ g_raw,
    const uint8_t* __restrict__ u_raw,
    const int8_t* __restrict__ x_qs,
    const float* __restrict__ x_ds,
    float* __restrict__ inter_out,
    int hidden,
    int sh_local)
{
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    int tok = blockIdx.y;
    if (row >= sh_local) return;
    int lane = threadIdx.x;
    constexpr int BLK_B = (KIND == 4) ? 144 : 176;
    int nsb = hidden >> 8;
    int nb32 = hidden >> 5;
    const uint8_t* gr = g_raw + (int64_t)row * nsb * BLK_B;
    const uint8_t* ur = u_raw + (int64_t)row * nsb * BLK_B;
    const int8_t* xq = x_qs + (int64_t)tok * hidden;
    const float*  xd = x_ds + (int64_t)tok * nb32;

    float ag = 0.0f, au = 0.0f;
    for (int sb = 0; sb < nsb; ++sb) {
        if constexpr (KIND == 4) {
            ag += dot_q4_k_q8_1_lane(gr + sb * BLK_B, xq + sb * 256, xd + sb * 8, lane);
            au += dot_q4_k_q8_1_lane(ur + sb * BLK_B, xq + sb * 256, xd + sb * 8, lane);
        } else {
            ag += dot_q5_k_q8_1_lane(gr + sb * BLK_B, xq + sb * 256, xd + sb * 8, lane);
            au += dot_q5_k_q8_1_lane(ur + sb * BLK_B, xq + sb * 256, xd + sb * 8, lane);
        }
    }
    ag = warp_reduce_sum(ag);
    au = warp_reduce_sum(au);
    if (lane == 0) {
        inter_out[(int64_t)tok * sh_local + row] = silu_f(ag) * au;
    }
}

template <int KIND> // 4=Q4_K, 5=Q5_K
__global__ void shexp_down_gated_add_q45_k_kernel(
    const uint8_t* __restrict__ d_raw,
    const int8_t* __restrict__ inter_qs,
    const float* __restrict__ inter_ds,
    const float* __restrict__ gate_scalar,
    float* __restrict__ out_accum,
    int hidden,
    int sh_local)
{
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    int tok = blockIdx.y;
    if (row >= hidden) return;
    int lane = threadIdx.x;
    constexpr int BLK_B = (KIND == 4) ? 144 : 176;
    int nsb = sh_local >> 8;
    int nb32 = sh_local >> 5;
    const uint8_t* dr = d_raw + (int64_t)row * nsb * BLK_B;
    const int8_t* iq = inter_qs + (int64_t)tok * sh_local;
    const float*  id = inter_ds + (int64_t)tok * nb32;

    float acc = 0.0f;
    for (int sb = 0; sb < nsb; ++sb) {
        if constexpr (KIND == 4) {
            acc += dot_q4_k_q8_1_lane(dr + sb * BLK_B, iq + sb * 256, id + sb * 8, lane);
        } else {
            acc += dot_q5_k_q8_1_lane(dr + sb * BLK_B, iq + sb * 256, id + sb * 8, lane);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        out_accum[(int64_t)tok * hidden + row] += gate_scalar[tok] * acc;
    }
}

extern "C" void q4_shexp_gate_up_swiglu_q4_k(
    const uint8_t* g_raw, const uint8_t* u_raw,
    const int8_t* x_qs, const float* x_ds,
    float* inter_out, int hidden, int sh_local, int n_tokens, void* stream)
{
    dim3 block(32, 4);
    dim3 grid((sh_local + 3) / 4, n_tokens);
    shexp_gate_up_swiglu_q45_k_kernel<4><<<grid, block, 0, (cudaStream_t)stream>>>(
        g_raw, u_raw, x_qs, x_ds, inter_out, hidden, sh_local);
}

extern "C" void q4_shexp_gate_up_swiglu_q5_k(
    const uint8_t* g_raw, const uint8_t* u_raw,
    const int8_t* x_qs, const float* x_ds,
    float* inter_out, int hidden, int sh_local, int n_tokens, void* stream)
{
    dim3 block(32, 4);
    dim3 grid((sh_local + 3) / 4, n_tokens);
    shexp_gate_up_swiglu_q45_k_kernel<5><<<grid, block, 0, (cudaStream_t)stream>>>(
        g_raw, u_raw, x_qs, x_ds, inter_out, hidden, sh_local);
}

extern "C" void q4_shexp_down_gated_add_q4_k(
    const uint8_t* d_raw, const int8_t* inter_qs, const float* inter_ds,
    const float* gate_scalar, float* out_accum, int hidden, int sh_local, int n_tokens, void* stream)
{
    dim3 block(32, 4);
    dim3 grid((hidden + 3) / 4, n_tokens);
    shexp_down_gated_add_q45_k_kernel<4><<<grid, block, 0, (cudaStream_t)stream>>>(
        d_raw, inter_qs, inter_ds, gate_scalar, out_accum, hidden, sh_local);
}

extern "C" void q4_shexp_down_gated_add_q5_k(
    const uint8_t* d_raw, const int8_t* inter_qs, const float* inter_ds,
    const float* gate_scalar, float* out_accum, int hidden, int sh_local, int n_tokens, void* stream)
{
    dim3 block(32, 4);
    dim3 grid((hidden + 3) / 4, n_tokens);
    shexp_down_gated_add_q45_k_kernel<5><<<grid, block, 0, (cudaStream_t)stream>>>(
        d_raw, inter_qs, inter_ds, gate_scalar, out_accum, hidden, sh_local);
}

// ============================================================================
// 6. Native IQ4_XS (136B per 256-elem super-block, 4.25 bpw) __dp4a MoE Kernels
// ============================================================================

// Zero-memory pure-register SM_89 PRMT (__byte_perm) 16-entry IQ4_NL LUT:
// Eliminates 16-way __constant__ cache warp serialization completely!
__device__ __forceinline__ int pack_iq4nl_4_fast(uint32_t raw, int is_hi) {
    uint32_t nibs = is_hi ? (raw >> 4) : raw;
    uint32_t n = nibs & 0x07070707u;
    uint32_t sel = (n | (n >> 4)) & 0x00FF00FFu;
    sel |= (sel >> 8);
    uint32_t lo = __byte_perm(0xBFAD9881u, 0xF6EADDCFu, sel);
    uint32_t hi = __byte_perm(0x26190D01u, 0x71594535u, sel);
    uint32_t mask = ((nibs >> 3) & 0x01010101u) * 0xFFu;
    return (int)((lo & ~mask) | (hi & mask));
}

__device__ __forceinline__ float dot_iq4_xs_q8_1_lane(
    const uint8_t* __restrict__ blk,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xd,
    int lane)
{
    const int ib    = lane >> 2;      // 0..7 sub-block of 32 elems
    const int chunk = lane & 3;       // 0..3 (8 elems per lane)
    const int is_hi = chunk >> 1;     // 0: elems 0..15 (low nibbles), 1: elems 16..31 (high nibbles)
    const int q_off = (chunk & 1) * 8;

    // Single 64-bit load for {d (u16), scales_h (u16), scales_l[4] (u32)}
    uint2 hdr = *reinterpret_cast<const uint2*>(blk);
    float d = __half2float(__ushort_as_half((uint16_t)(hdr.x & 0xFFFFu)));
    uint32_t scales_h = hdr.x >> 16;
    int ls = (int)(((hdr.y >> (4 * ib)) & 0x0Fu) | (((scales_h >> (2 * ib)) & 3u) << 4));
    float dl = d * (float)(ls - 32);

    uint2 q2 = *reinterpret_cast<const uint2*>(blk + 8 + ib * 16 + q_off);
    int w0 = pack_iq4nl_4_fast(q2.x, is_hi);
    int w1 = pack_iq4nl_4_fast(q2.y, is_hi);

    int2 x2 = *reinterpret_cast<const int2*>(xq + ib * 32 + chunk * 8);
    int dot = __dp4a(w0, x2.x, __dp4a(w1, x2.y, 0));
    return (dl * xd[ib]) * (float)dot;
}

__global__ void moe_gate_up_swiglu_iq4_xs_kernel(
    const uint8_t* __restrict__ gate_raw,
    const uint8_t* __restrict__ up_raw,
    const uint8_t* __restrict__ gate_ov,
    const uint8_t* __restrict__ up_ov,
    const int8_t* __restrict__ x_qs,
    const float* __restrict__ x_ds,
    const int32_t* __restrict__ topk_ids,
    float* __restrict__ inter_out,
    int gpu_expert_limit,
    int hidden,
    int inter_local,
    int top_k)
{
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    int slot = blockIdx.y;
    int tok = blockIdx.z;
    if (row >= inter_local) return;

    int eid = topk_ids[(int64_t)tok * top_k + slot];
    if (eid < 0) return;
    bool on_gpu = (eid < gpu_expert_limit);
    if (!on_gpu && (gate_ov == nullptr || up_ov == nullptr)) return;
    int leid = on_gpu ? eid : (eid - gpu_expert_limit);

    int lane = threadIdx.x;
    int nsb = hidden >> 8;
    int nb32 = hidden >> 5;
    int64_t row_off = ((int64_t)leid * inter_local + row) * nsb * 136LL;

    const uint8_t* g_row = (on_gpu ? gate_raw : gate_ov) + row_off;
    const uint8_t* u_row = (on_gpu ? up_raw   : up_ov)   + row_off;
    const int8_t* xq_base = x_qs + (int64_t)tok * hidden;
    const float*  xd_base = x_ds + (int64_t)tok * nb32;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int sb = 0; sb < nsb; ++sb) {
        const int8_t* xq = xq_base + sb * 256;
        const float*  xd = xd_base + sb * 8;
        acc_g += dot_iq4_xs_q8_1_lane(g_row + sb * 136, xq, xd, lane);
        acc_u += dot_iq4_xs_q8_1_lane(u_row + sb * 136, xq, xd, lane);
    }
    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    if (lane == 0) {
        inter_out[((int64_t)tok * top_k + slot) * inter_local + row] = silu_f(acc_g) * acc_u;
    }
}

__global__ void moe_down_weighted_sum_iq4_xs_kernel(
    const uint8_t* __restrict__ down_raw,
    const uint8_t* __restrict__ down_ov,
    const int8_t* __restrict__ inter_qs,
    const float* __restrict__ inter_ds,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    float* __restrict__ moe_out,
    int gpu_expert_limit,
    int hidden,
    int inter_local,
    int top_k)
{
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    int tok = blockIdx.y;
    if (row >= hidden) return;
    int lane = threadIdx.x;
    int nsb = inter_local >> 8;
    int nb32 = inter_local >> 5;

    float lane_total = 0.0f;
    for (int slot = 0; slot < top_k; ++slot) {
        int eid = topk_ids[(int64_t)tok * top_k + slot];
        if (eid < 0) continue;
        bool on_gpu = (eid < gpu_expert_limit);
        if (!on_gpu && down_ov == nullptr) continue;
        int leid = on_gpu ? eid : (eid - gpu_expert_limit);
        float rw = topk_weights[(int64_t)tok * top_k + slot];

        const uint8_t* d_row = (on_gpu ? down_raw : down_ov) + ((int64_t)leid * hidden + row) * nsb * 136LL;
        const int8_t* iq_base = inter_qs + ((int64_t)tok * top_k + slot) * inter_local;
        const float*  id_base = inter_ds + ((int64_t)tok * top_k + slot) * nb32;

        float slot_acc = 0.0f;
        for (int sb = 0; sb < nsb; ++sb) {
            slot_acc += dot_iq4_xs_q8_1_lane(d_row + sb * 136, iq_base + sb * 256, id_base + sb * 8, lane);
        }
        lane_total = fmaf(rw, slot_acc, lane_total);
    }

    float total = warp_reduce_sum(lane_total);
    if (lane == 0) {
        moe_out[(int64_t)tok * hidden + row] = total;
    }
}

extern "C" void q4_moe_gate_up_swiglu_iq4_xs(
    const uint8_t* gate_raw, const uint8_t* up_raw,
    const uint8_t* gate_ov, const uint8_t* up_ov,
    const int8_t* x_qs, const float* x_ds,
    const int32_t* topk_ids, float* inter_out,
    int gpu_expert_limit, int hidden, int inter_local, int top_k, int n_tokens, void* stream)
{
    dim3 block(32, 4);
    dim3 grid((inter_local + 3) / 4, top_k, n_tokens);
    moe_gate_up_swiglu_iq4_xs_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        gate_raw, up_raw, gate_ov, up_ov, x_qs, x_ds, topk_ids, inter_out,
        gpu_expert_limit, hidden, inter_local, top_k);
}

extern "C" void q4_moe_down_weighted_sum_iq4_xs(
    const uint8_t* down_raw, const uint8_t* down_ov,
    const int8_t* inter_qs, const float* inter_ds,
    const int32_t* topk_ids, const float* topk_weights, float* moe_out,
    int gpu_expert_limit, int hidden, int inter_local, int top_k, int n_tokens, void* stream)
{
    dim3 block(32, 4);
    dim3 grid((hidden + 3) / 4, n_tokens);
    moe_down_weighted_sum_iq4_xs_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        down_raw, down_ov, inter_qs, inter_ds, topk_ids, topk_weights, moe_out,
        gpu_expert_limit, hidden, inter_local, top_k);
}

__global__ void embed_q5_k_kernel(
    const uint8_t* __restrict__ w_raw,
    const int32_t* __restrict__ token_ids,
    float* __restrict__ out,
    int n_embd,
    int hc_mult)
{
    int tok = blockIdx.y;
    int tid = token_ids[tok];
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= n_embd) return;

    int nsb = n_embd >> 8;
    int sb  = d >> 8;
    int off = d & 255;
    int j   = off >> 5;
    int pair = j >> 1;
    int is_hi = j & 1;
    int l   = off & 31;

    const uint8_t* blk = w_raw + ((int64_t)tid * nsb + sb) * 176LL;
    const uint16_t* hdr = reinterpret_cast<const uint16_t*>(blk);
    float dv   = __half2float(__ushort_as_half(hdr[0]));
    float dmin = __half2float(__ushort_as_half(hdr[1]));
    int sc, m;
    get_scale_min_k4_dev(j, blk + 4, sc, m);
    uint8_t ql = blk[48 + pair * 32 + l];
    int q4 = is_hi ? (ql >> 4) : (ql & 0x0F);
    int h  = (blk[16 + l] & (1u << j)) ? 16 : 0;
    float val = dv * (float)sc * (float)(q4 + h) - dmin * (float)m;

    for (int c = 0; c < hc_mult; ++c) {
        out[((int64_t)tok * hc_mult + c) * n_embd + d] = val;
    }
}

extern "C" void q4_embed_q5_k(
    const uint8_t* w_raw,
    const int32_t* token_ids,
    float* out_res_hc,
    int n_embd,
    int hc_mult,
    int n_tokens,
    void* stream)
{
    dim3 block(256);
    dim3 grid((n_embd + 255) / 256, n_tokens);
    embed_q5_k_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        w_raw, token_ids, out_res_hc, n_embd, hc_mult);
}

// ============================================================================
// 7. Fused Hyper-Connection Up + Pre-Gated Mean + Optional Q8_1 Emit (Q6_K SOA)
// Eliminates 240 extra launches + hc_gate roundtrip/token on Q6_K HC models (UD-IQ4_XS)
// ============================================================================

template <int T_TILE>
__global__ void hc_up_pre_gated_mean_q6_k_q8_kernel(
    const uint8_t* __restrict__ w_ql,
    const uint8_t* __restrict__ w_qh,
    const int8_t* __restrict__ w_scales,
    const uint16_t* __restrict__ w_d,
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

    int blk  = blockIdx.x;          // 0..(n_embd/32 - 1)
    int tok0 = blockIdx.y * T_TILE;
    int lane = threadIdx.x;         // 0..31
    int wid  = threadIdx.y;         // 0..7
    int tid  = wid * 32 + lane;     // 0..255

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

    const int half   = lane >> 4;
    const int group  = (lane >> 2) & 3;
    const int chunk  = lane & 3;
    const int is     = chunk >> 1;
    const int sh_ql  = (group >= 2) ? 4 : 0;
    const int sh_qh  = group * 2;
    const int ql_off = half * 64 + (group & 1) * 32 + chunk * 8;
    const int qh_off = half * 32 + chunk * 8;
    const int sc_off = half * 8 + group * 2 + is;
    const int x_off  = half * 128 + group * 32 + chunk * 8;
    const int xd_off = half * 4 + group;

    int2 x_tok[T_TILE];
    float xd_tok[T_TILE];
    #pragma unroll
    for (int t = 0; t < T_TILE; ++t) {
        const int8_t* xq_s = reinterpret_cast<const int8_t*>(s_lo_qs_v4[t]);
        x_tok[t] = *reinterpret_cast<const int2*>(xq_s + x_off);
        xd_tok[t] = s_lo_ds[t][xd_off];
    }

    int d_base = blk * 32;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int d_idx = wid * 4 + k;
        int d = d_base + d_idx;
        float mixed[T_TILE];
        #pragma unroll
        for (int t = 0; t < T_TILE; ++t) mixed[t] = 0.0f;

        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int64_t bi = (int64_t)c * n_embd + d;
            float d_sc = __half2float(__ushort_as_half(w_d[bi])) * (float)w_scales[bi * 16LL + sc_off];
            uint2 ql2 = *reinterpret_cast<const uint2*>(w_ql + bi * 128LL + ql_off);
            uint2 qh2 = *reinterpret_cast<const uint2*>(w_qh + bi * 64LL + qh_off);
            uint32_t u0 = ((ql2.x >> sh_ql) & 0x0F0F0F0Fu) | (((qh2.x >> sh_qh) & 0x03030303u) << 4);
            uint32_t u1 = ((ql2.y >> sh_ql) & 0x0F0F0F0Fu) | (((qh2.y >> sh_qh) & 0x03030303u) << 4);

            #pragma unroll
            for (int t = 0; t < T_TILE; ++t) {
                int tok = tok0 + t;
                if (tok < n_tokens) {
                    int dot = __dp4a((int)u0, x_tok[t].x, __dp4a((int)u1, x_tok[t].y, 0));
                    int sx  = __dp4a(0x01010101, x_tok[t].x, __dp4a(0x01010101, x_tok[t].y, 0));
                    float acc = (d_sc * xd_tok[t]) * (float)(dot - 32 * sx);
                    float gate = warp_reduce_sum(acc);
                    if (lane == 0) {
                        mixed[t] = fmaf(xn[((int64_t)tok * 4 + c) * n_embd + d], sigmoid_f(gate), mixed[t]);
                    }
                }
            }
        }
        if (lane == 0) {
            #pragma unroll
            for (int t = 0; t < T_TILE; ++t) {
                s_mixed[t][d_idx] = mixed[t] * 0.25f;
            }
        }
    }
    __syncthreads();

    if (wid < T_TILE) {
        int tok = tok0 + wid;
        if (tok < n_tokens) {
            float val = s_mixed[wid][lane];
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

extern "C" void q4_hc_up_pre_gated_mean_q6_k_q8(
    const uint8_t* w_ql,
    const uint8_t* w_qh,
    const int8_t* w_scales,
    const uint16_t* w_d,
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
        hc_up_pre_gated_mean_q6_k_q8_kernel<1><<<dim3(n_embd / 32, 1), block, 0, s>>>(
            w_ql, w_qh, w_scales, w_d, lo_silu, xn, mixed_out, out_qs, out_ds, n_embd, n_tokens);
    } else {
        hc_up_pre_gated_mean_q6_k_q8_kernel<4><<<dim3(n_embd / 32, (n_tokens + 3) / 4), block, 0, s>>>(
            w_ql, w_qh, w_scales, w_d, lo_silu, xn, mixed_out, out_qs, out_ds, n_embd, n_tokens);
    }
}
