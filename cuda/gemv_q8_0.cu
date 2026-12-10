#include "api.h"
#include "common.cuh"

// Repack raw GGML Q8_0 (34B blocks) -> 16-byte aligned SOA (int8_t* qs + uint16_t* ds)
__global__ void repack_q8_0_to_soa_kernel(
    const uint8_t* __restrict__ raw,
    int8_t* __restrict__ dst_qs,
    uint16_t* __restrict__ dst_ds,
    int64_t total_blocks)
{
    int64_t b = (int64_t)blockIdx.x * blockDim.y + threadIdx.y;
    if (b >= total_blocks) return;
    int lane = threadIdx.x;
    const uint8_t* p = raw + b * 34LL;
    if (lane == 0) {
        uint16_t d = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
        dst_ds[b] = d;
    }
    dst_qs[b * 32LL + lane] = (int8_t)p[2 + lane];
}

extern "C" void q4_repack_q8_0_to_soa(
    const void* raw_q8_0,
    int8_t* dst_qs,
    uint16_t* dst_ds,
    int64_t n_rows,
    int64_t k_cols,
    void* stream)
{
    int64_t total_blocks = n_rows * (k_cols / 32);
    dim3 block(32, 8);
    int64_t offset = 0;
    const int64_t max_blocks_per_launch = 65535LL * 8LL;
    while (offset < total_blocks) {
        int64_t count = total_blocks - offset;
        if (count > max_blocks_per_launch) count = max_blocks_per_launch;
        dim3 grid((unsigned)((count + 7) / 8));
        repack_q8_0_to_soa_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
            (const uint8_t*)raw_q8_0 + offset * 34LL,
            dst_qs + offset * 32LL,
            dst_ds + offset,
            count);
        offset += count;
    }
}

// Quantize F32 [n_tokens, k_cols] -> Q8_1 SOA (int8_t* qs, float* ds)
__global__ void quantize_f32_to_q8_1_kernel(
    const float* __restrict__ x,
    int8_t* __restrict__ dst_qs,
    float* __restrict__ dst_ds,
    int n_blocks_per_tok,
    int k_cols)
{
    int tok = blockIdx.y;
    int b = blockIdx.x * blockDim.y + threadIdx.y;
    if (b >= n_blocks_per_tok) return;
    int lane = threadIdx.x;
    int64_t base = (int64_t)tok * k_cols + b * 32;
    float v = x[base + lane];
    float amax = warp_reduce_max(fabsf(v));
    float d = amax * (1.0f / 127.0f);
    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * id);
    q = max(-127, min(127, q));
    dst_qs[base + lane] = (int8_t)q;
    if (lane == 0) {
        dst_ds[(int64_t)tok * n_blocks_per_tok + b] = d;
    }
}

extern "C" void q4_quantize_f32_to_q8_1(
    const float* x,
    int8_t* dst_qs,
    float* dst_ds,
    int n_tokens,
    int k_cols,
    void* stream)
{
    int nb = k_cols / 32;
    dim3 block(32, 4);
    dim3 grid((nb + 3) / 4, n_tokens);
    quantize_f32_to_q8_1_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        x, dst_qs, dst_ds, nb, k_cols);
}

// Cooperative 2-warp-per-row Q8_0 GEMV for small-row matrices (n_rows <= 512, k_cols % 1024 == 0)
// Saturates all 128 SMs on wk/wv [256, 2048]!
template <int T_TILE, bool ACCUM>
__global__ void gemv_q8_0_coop2_k1024_kernel(
    const int8_t* __restrict__ w_qs,
    const uint16_t* __restrict__ w_ds,
    const int8_t* __restrict__ x_qs,
    const float* __restrict__ x_ds,
    float* __restrict__ y,
    float scale,
    int n_rows,
    int k_cols,
    int n_tokens)
{
    int row = blockIdx.x;
    int tok0 = blockIdx.y * T_TILE;
    if (row >= n_rows) return;
    int lane = threadIdx.x;
    int wid  = threadIdx.y; // 0..1
    int tid  = wid * 32 + lane; // 0..63 -> 64 * 16 = 1024 int8 per iter!
    int nb = k_cols >> 5;

    const int8_t* wr = w_qs + (int64_t)row * k_cols;
    const uint16_t* wd = w_ds + (int64_t)row * nb;

    float acc[T_TILE];
    #pragma unroll
    for (int t = 0; t < T_TILE; ++t) acc[t] = 0.0f;

    for (int k = 0; k < k_cols; k += 1024) {
        int4 w4 = reinterpret_cast<const int4*>(wr + k)[tid];
        int b = (k >> 5) + (tid >> 1);
        float dw = __half2float(__ushort_as_half(wd[b]));

        #pragma unroll
        for (int t = 0; t < T_TILE; ++t) {
            int tok = tok0 + t;
            if (tok < n_tokens) {
                int4 x4 = reinterpret_cast<const int4*>(x_qs + (int64_t)tok * k_cols + k)[tid];
                float dx = x_ds[(int64_t)tok * nb + b];
                acc[t] += (dw * dx) * (float)dp4a_i4(w4, x4);
            }
        }
    }

    __shared__ float smem[T_TILE][2];
    #pragma unroll
    for (int t = 0; t < T_TILE; ++t) {
        float ws = warp_reduce_sum(acc[t]);
        if (lane == 0) smem[t][wid] = ws;
    }
    __syncthreads();

    if (wid == 0 && lane < T_TILE) {
        int tok = tok0 + lane;
        if (tok < n_tokens) {
            float s = smem[lane][0] + smem[lane][1];
            int64_t idx = (int64_t)tok * n_rows + row;
            if constexpr (ACCUM) {
                y[idx] += scale * s;
            } else {
                y[idx] = s;
            }
        }
    }
}

// High-bandwidth sm_89 Q8_0 SOA GEMV using 128-bit coalesced int4 loads + __dp4a
template <int T_TILE, bool ACCUM>
__global__ void gemv_q8_0_k512_kernel(
    const int8_t* __restrict__ w_qs,
    const uint16_t* __restrict__ w_ds,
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
    int nb = k_cols >> 5;
    const int8_t* wr = w_qs + (int64_t)row * k_cols;
    const uint16_t* wd = w_ds + (int64_t)row * nb;

    float acc[T_TILE];
    #pragma unroll
    for (int t = 0; t < T_TILE; ++t) acc[t] = 0.0f;

    for (int k = 0; k < k_cols; k += 512) {
        int4 w4 = reinterpret_cast<const int4*>(wr + k)[lane];
        int b = (k >> 5) + (lane >> 1);
        float dw = __half2float(__ushort_as_half(wd[b]));

        #pragma unroll
        for (int t = 0; t < T_TILE; ++t) {
            int tok = tok0 + t;
            if (tok < n_tokens) {
                int4 x4 = reinterpret_cast<const int4*>(x_qs + (int64_t)tok * k_cols + k)[lane];
                float dx = x_ds[(int64_t)tok * nb + b];
                int sumi = dp4a_i4(w4, x4);
                acc[t] += (dw * dx) * (float)sumi;
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < T_TILE; ++t) {
        float s = warp_reduce_sum(acc[t]);
        int tok = tok0 + t;
        if (lane == 0 && tok < n_tokens) {
            int64_t idx = (int64_t)tok * n_rows + row;
            if constexpr (ACCUM) {
                y[idx] += scale * s;
            } else {
                y[idx] = s;
            }
        }
    }
}

template <int T_TILE, bool ACCUM>
__global__ void gemv_q8_0_k256_kernel(
    const int8_t* __restrict__ w_qs,
    const uint16_t* __restrict__ w_ds,
    const int8_t* __restrict__ x_qs,
    const float* __restrict__ x_ds,
    float* __restrict__ y,
    float scale,
    int n_rows,
    int k_cols,
    int n_tokens)
{
    int half_id = threadIdx.x >> 4;
    int hlane = threadIdx.x & 15;
    int row = (blockIdx.x * blockDim.y + threadIdx.y) * 2 + half_id;
    int tok0 = blockIdx.y * T_TILE;
    if (row >= n_rows) return;

    int nb = k_cols >> 5;
    const int8_t* wr = w_qs + (int64_t)row * k_cols;
    const uint16_t* wd = w_ds + (int64_t)row * nb;

    float acc[T_TILE];
    #pragma unroll
    for (int t = 0; t < T_TILE; ++t) acc[t] = 0.0f;

    for (int k = 0; k < k_cols; k += 256) {
        int4 w4 = reinterpret_cast<const int4*>(wr + k)[hlane];
        int b = (k >> 5) + (hlane >> 1);
        float dw = __half2float(__ushort_as_half(wd[b]));

        #pragma unroll
        for (int t = 0; t < T_TILE; ++t) {
            int tok = tok0 + t;
            if (tok < n_tokens) {
                int4 x4 = reinterpret_cast<const int4*>(x_qs + (int64_t)tok * k_cols + k)[hlane];
                float dx = x_ds[(int64_t)tok * nb + b];
                int sumi = dp4a_i4(w4, x4);
                acc[t] += (dw * dx) * (float)sumi;
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < T_TILE; ++t) {
        float s = half_warp_reduce_sum(acc[t]);
        int tok = tok0 + t;
        if (hlane == 0 && tok < n_tokens) {
            int64_t idx = (int64_t)tok * n_rows + row;
            if constexpr (ACCUM) {
                y[idx] += scale * s;
            } else {
                y[idx] = s;
            }
        }
    }
}

template <bool ACCUM>
static void launch_gemv_q8_0(
    const int8_t* w_qs, const uint16_t* w_ds,
    const int8_t* x_qs, const float* x_ds,
    float* y, float scale,
    int n_rows, int k_cols, int n_tokens, void* stream)
{
    cudaStream_t s = (cudaStream_t)stream;
    if (n_rows <= 512 && k_cols >= 1024 && (k_cols % 1024 == 0)) {
        dim3 block(32, 2);
        if (n_tokens == 1) {
            dim3 grid(n_rows, 1);
            gemv_q8_0_coop2_k1024_kernel<1, ACCUM><<<grid, block, 0, s>>>(
                w_qs, w_ds, x_qs, x_ds, y, scale, n_rows, k_cols, n_tokens);
        } else {
            dim3 grid(n_rows, (n_tokens + 3) / 4);
            gemv_q8_0_coop2_k1024_kernel<4, ACCUM><<<grid, block, 0, s>>>(
                w_qs, w_ds, x_qs, x_ds, y, scale, n_rows, k_cols, n_tokens);
        }
    } else if (k_cols % 512 == 0) {
        dim3 block(32, 4);
        if (n_tokens == 1) {
            dim3 grid((n_rows + 3) / 4, 1);
            gemv_q8_0_k512_kernel<1, ACCUM><<<grid, block, 0, s>>>(
                w_qs, w_ds, x_qs, x_ds, y, scale, n_rows, k_cols, n_tokens);
        } else {
            dim3 grid((n_rows + 3) / 4, (n_tokens + 3) / 4);
            gemv_q8_0_k512_kernel<4, ACCUM><<<grid, block, 0, s>>>(
                w_qs, w_ds, x_qs, x_ds, y, scale, n_rows, k_cols, n_tokens);
        }
    } else {
        dim3 block(32, 4);
        if (n_tokens == 1) {
            dim3 grid((n_rows + 7) / 8, 1);
            gemv_q8_0_k256_kernel<1, ACCUM><<<grid, block, 0, s>>>(
                w_qs, w_ds, x_qs, x_ds, y, scale, n_rows, k_cols, n_tokens);
        } else {
            dim3 grid((n_rows + 7) / 8, (n_tokens + 3) / 4);
            gemv_q8_0_k256_kernel<4, ACCUM><<<grid, block, 0, s>>>(
                w_qs, w_ds, x_qs, x_ds, y, scale, n_rows, k_cols, n_tokens);
        }
    }
}

extern "C" void q4_gemv_q8_0(
    const int8_t* w_qs, const uint16_t* w_ds,
    const int8_t* x_qs, const float* x_ds,
    float* y, int n_rows, int k_cols, int n_tokens, void* stream)
{
    launch_gemv_q8_0<false>(w_qs, w_ds, x_qs, x_ds, y, 1.0f, n_rows, k_cols, n_tokens, stream);
}

extern "C" void q4_gemv_q8_0_add(
    const int8_t* w_qs, const uint16_t* w_ds,
    const int8_t* x_qs, const float* x_ds,
    float* y, float scale, int n_rows, int k_cols, int n_tokens, void* stream)
{
    launch_gemv_q8_0<true>(w_qs, w_ds, x_qs, x_ds, y, scale, n_rows, k_cols, n_tokens, stream);
}

// Vectorized 900+ GB/s Q8_0 SOA -> BF16 dequant (1 int4 = 16 int8 -> 2 uint4 = 16 bf16 per thread!)
__global__ void dequant_q8_0_to_bf16_v4_kernel(
    const int4* __restrict__ w_qs4,
    const uint16_t* __restrict__ w_ds,
    uint4* __restrict__ dst_u4,
    int64_t total_half_blocks)
{
    int64_t hb = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (hb >= total_half_blocks) return;

    int4 q16 = w_qs4[hb];
    float d = __half2float(__ushort_as_half(w_ds[hb >> 1]));

    auto pack4 = [d](int32_t w) -> uint2 {
        int8_t b0 = (int8_t)(w & 0xFF);
        int8_t b1 = (int8_t)((w >> 8) & 0xFF);
        int8_t b2 = (int8_t)((w >> 16) & 0xFF);
        int8_t b3 = (int8_t)(w >> 24);
        __nv_bfloat162 h0 = __floats2bfloat162_rn((float)b0 * d, (float)b1 * d);
        __nv_bfloat162 h1 = __floats2bfloat162_rn((float)b2 * d, (float)b3 * d);
        uint2 u;
        u.x = *reinterpret_cast<const uint32_t*>(&h0);
        u.y = *reinterpret_cast<const uint32_t*>(&h1);
        return u;
    };

    uint2 p0 = pack4(q16.x);
    uint2 p1 = pack4(q16.y);
    uint2 p2 = pack4(q16.z);
    uint2 p3 = pack4(q16.w);
    dst_u4[hb * 2LL + 0] = make_uint4(p0.x, p0.y, p1.x, p1.y);
    dst_u4[hb * 2LL + 1] = make_uint4(p2.x, p2.y, p3.x, p3.y);
}

extern "C" void q4_dequant_q8_0_to_bf16(
    const int8_t* w_qs,
    const uint16_t* w_ds,
    uint16_t* dst_bf16,
    int64_t n_rows,
    int64_t k_cols,
    void* stream)
{
    int64_t total_half_blocks = (n_rows * k_cols) >> 4; // 16 elements per thread
    int threads = 256;
    int64_t max_hb = 65535LL * threads;
    int64_t off = 0;
    while (off < total_half_blocks) {
        int64_t count = total_half_blocks - off;
        if (count > max_hb) count = max_hb;
        int blocks = (int)((count + threads - 1) / threads);
        dequant_q8_0_to_bf16_v4_kernel<<<blocks, threads, 0, (cudaStream_t)stream>>>(
            reinterpret_cast<const int4*>(w_qs) + off,
            w_ds + (off >> 1),
            reinterpret_cast<uint4*>(dst_bf16) + off * 2LL,
            count);
        off += count;
    }
}

__global__ void embed_q8_0_kernel(
    const int8_t* __restrict__ w_qs,
    const uint16_t* __restrict__ w_ds,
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
    float scale = __half2float(__ushort_as_half(w_ds[(int64_t)tid * nb + (d >> 5)]));
    float val = (float)w_qs[(int64_t)tid * n_embd + d] * scale;
    for (int c = 0; c < hc_mult; ++c) {
        out[((int64_t)tok * hc_mult + c) * n_embd + d] = val;
    }
}

extern "C" void q4_embed_q8_0(
    const int8_t* w_qs,
    const uint16_t* w_ds,
    const int32_t* token_ids,
    float* out_res_hc,
    int n_embd,
    int hc_mult,
    int n_tokens,
    void* stream)
{
    dim3 block(256);
    dim3 grid((n_embd + 255) / 256, n_tokens);
    embed_q8_0_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        w_qs, w_ds, token_ids, out_res_hc, n_embd, hc_mult);
}
