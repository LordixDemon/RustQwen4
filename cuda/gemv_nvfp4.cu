#include "api.h"
#include "common.cuh"
#include <cuda_fp8.h>

// ---- Native sm_89 Ada Lovelace NVFP4 (FP4 E2M1 + per-16 FP8 E4M3 scale + per-tensor FP32 scale) ----
// Ultra-fast 3-instruction PRMT E2M1 -> exact signed int8x4 + 330 TOPS hardware __dp4a!

static __device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t raw) {
    return __half2float(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)raw, __NV_E4M3));
}

// Vectorized 2x FP8 E4M3 -> float2 (single hardware cvt + half2->float2, 2x fewer scale instructions!)
static __device__ __forceinline__ float2 fp8x2_e4m3_to_f32x2(uint16_t raw2) {
    __half2_raw hr2 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)raw2, __NV_E4M3);
    __half2 h2 = hr2;
    return __half22float2(h2);
}

static __device__ __forceinline__ uint8_t f32_to_fp8_e4m3(float v) {
    return (uint8_t)__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
}

// Convert 4 E2M1 nibbles (low 16 bits of nib4) -> 4 exact signed int8 (2 * E2M1 in {-12..+12})
// packed in one int32_t using ONLY 3 PRMT instructions (zero memory, zero branches, zero conflicts)!
static __device__ __forceinline__ int32_t e2m1_4_to_i8x4(uint32_t nib4) {
    uint32_t mag_sel = nib4 & 0x7777u;
    uint32_t pos = __byte_perm(0x03020100u, 0x0C080604u, mag_sel);
    uint32_t neg = __byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, mag_sel);
    uint32_t sgn_sel = 0x3210u | ((nib4 & 0x8888u) >> 1);
    return (int32_t)__byte_perm(pos, neg, sgn_sel);
}

// Unpack 16 E2M1 nibbles (2 uint32_t words) -> int4 (16 signed int8s)
static __device__ __forceinline__ int4 unpack16_e2m1_to_i8(uint32_t w0, uint32_t w1) {
    int4 out;
    out.x = e2m1_4_to_i8x4(w0);
    out.y = e2m1_4_to_i8x4(w0 >> 16);
    out.z = e2m1_4_to_i8x4(w1);
    out.w = e2m1_4_to_i8x4(w1 >> 16);
    return out;
}

static __device__ __forceinline__ float e2m1_nib_to_f32_scalar(uint32_t nib) {
    uint32_t mag2 = __byte_perm(0x03020100u, 0x0C080604u, nib & 7u);
    float v = 0.5f * __int2float_rn((int)mag2);
    uint32_t bits = __float_as_uint(v) ^ ((nib & 8u) << 28);
    return __uint_as_float(bits);
}

static __device__ __forceinline__ uint32_t f32_to_e2m1_nib(float v) {
    uint32_t sign = (v < 0.0f) ? 8u : 0u;
    float a = fabsf(v);
    uint32_t mag;
    if      (a < 0.25f) mag = 0u;
    else if (a < 0.75f) mag = 1u;
    else if (a < 1.25f) mag = 2u;
    else if (a < 1.75f) mag = 3u;
    else if (a < 2.50f) mag = 4u;
    else if (a < 3.50f) mag = 5u;
    else if (a < 5.00f) mag = 6u;
    else                mag = 7u;
    return sign | mag;
}

static __device__ __forceinline__ float half_warp_reduce_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

static __device__ __forceinline__ void atomic_max_positive_f32(uint32_t* addr, float val) {
    uint32_t bits = __float_as_uint(val);
    atomicMax(addr, bits);
}

// ============================================================================
// GPU Quantizers: BF16 -> NVFP4 and Q8_0 (raw 34B blocks) -> NVFP4
// ============================================================================

__global__ void find_amax_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    uint32_t* __restrict__ out_amax_bits,
    int64_t n)
{
    float amax = 0.0f;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        amax = fmaxf(amax, fabsf(__bfloat162float(src[i])));
    }
    amax = warp_reduce_max(amax);
    __shared__ float smem[8];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    if (lane == 0) smem[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_max(v);
        if (lane == 0) atomic_max_positive_f32(out_amax_bits, v);
    }
}

__global__ void finalize_tensor_scale_kernel(const uint32_t* __restrict__ amax_bits, float* __restrict__ out_tscale) {
    float amax = __uint_as_float(*amax_bits);
    float ts = amax / (6.0f * 448.0f);
    *out_tscale = (ts > 1e-12f) ? ts : 1e-12f;
}

__global__ void quantize_bf16_to_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_qs,
    uint8_t* __restrict__ dst_scales,
    const float* __restrict__ tensor_scale_ptr,
    int64_t total_blocks16)
{
    int half_id = threadIdx.x >> 4;
    int hlane = threadIdx.x & 15;
    int64_t blk = ((int64_t)blockIdx.x * blockDim.y + threadIdx.y) * 2 + half_id;
    if (blk >= total_blocks16) return;

    float tscale = *tensor_scale_ptr;
    float v = __bfloat162float(src[blk * 16LL + hlane]);
    float bamax = half_warp_reduce_max(fabsf(v));

    float s_norm = (bamax / 6.0f) / tscale;
    uint8_t s_fp8 = f32_to_fp8_e4m3(fminf(s_norm, 448.0f));
    float eff_scale = fp8_e4m3_to_f32(s_fp8) * tscale;

    uint32_t q = (eff_scale > 0.0f) ? f32_to_e2m1_nib(v / eff_scale) : 0u;
    uint32_t q_odd = __shfl_down_sync(0xffffffffu, q, 1);

    if ((hlane & 1) == 0) {
        dst_qs[blk * 8LL + (hlane >> 1)] = (uint8_t)(q | (q_odd << 4));
    }
    if (hlane == 0) {
        dst_scales[blk] = s_fp8;
    }
}

extern "C" void q4_quantize_bf16_to_nvfp4(
    const uint16_t* src_bf16,
    uint8_t* dst_qs,
    uint8_t* dst_scales,
    float* out_tensor_scale_dev,
    uint32_t* scratch_u32_dev,
    int64_t n_rows,
    int64_t k_cols,
    void* stream)
{
    cudaStream_t s = (cudaStream_t)stream;
    int64_t n = n_rows * k_cols;
    cudaMemsetAsync(scratch_u32_dev, 0, sizeof(uint32_t), s);
    int grid_a = (int)((n + 255) / 256);
    if (grid_a > 512) grid_a = 512;
    find_amax_bf16_kernel<<<grid_a, 256, 0, s>>>((const __nv_bfloat16*)src_bf16, scratch_u32_dev, n);
    finalize_tensor_scale_kernel<<<1, 1, 0, s>>>(scratch_u32_dev, out_tensor_scale_dev);

    int64_t total_blocks16 = n / 16;
    dim3 block(32, 8);
    int64_t offset = 0;
    const int64_t max_blk = 65535LL * 16LL;
    while (offset < total_blocks16) {
        int64_t cnt = total_blocks16 - offset;
        if (cnt > max_blk) cnt = max_blk;
        dim3 grid((unsigned)((cnt + 15) / 16));
        quantize_bf16_to_nvfp4_kernel<<<grid, block, 0, s>>>(
            (const __nv_bfloat16*)src_bf16 + offset * 16LL,
            dst_qs + offset * 8LL,
            dst_scales + offset,
            out_tensor_scale_dev,
            cnt);
        offset += cnt;
    }
}

__global__ void find_amax_q8_0_raw_kernel(
    const uint8_t* __restrict__ raw,
    uint32_t* __restrict__ out_amax_bits,
    int64_t total_blocks32)
{
    float amax = 0.0f;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t b = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; b < total_blocks32; b += stride) {
        const uint8_t* p = raw + b * 34LL;
        uint16_t dh = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
        float d = fabsf(__half2float(__ushort_as_half(dh)));
        int mq = 0;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            int q = (int)(int8_t)p[2 + i];
            int aq = (q < 0) ? -q : q;
            if (aq > mq) mq = aq;
        }
        amax = fmaxf(amax, d * (float)mq);
    }
    amax = warp_reduce_max(amax);
    __shared__ float smem[8];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    if (lane == 0) smem[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_max(v);
        if (lane == 0) atomic_max_positive_f32(out_amax_bits, v);
    }
}

__global__ void quantize_q8_0_raw_to_nvfp4_kernel(
    const uint8_t* __restrict__ raw,
    uint8_t* __restrict__ dst_qs,
    uint8_t* __restrict__ dst_scales,
    const float* __restrict__ tensor_scale_ptr,
    int64_t total_blocks32)
{
    int64_t b32 = (int64_t)blockIdx.x * blockDim.y + threadIdx.y;
    if (b32 >= total_blocks32) return;
    int lane = threadIdx.x;
    int half_id = lane >> 4;
    int hlane = lane & 15;

    const uint8_t* p = raw + b32 * 34LL;
    uint16_t dh = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
    float d = __half2float(__ushort_as_half(dh));
    float v = (float)(int8_t)p[2 + lane] * d;

    float tscale = *tensor_scale_ptr;
    float bamax = half_warp_reduce_max(fabsf(v));
    float s_norm = (bamax / 6.0f) / tscale;
    uint8_t s_fp8 = f32_to_fp8_e4m3(fminf(s_norm, 448.0f));
    float eff_scale = fp8_e4m3_to_f32(s_fp8) * tscale;

    uint32_t q = (eff_scale > 0.0f) ? f32_to_e2m1_nib(v / eff_scale) : 0u;
    uint32_t q_odd = __shfl_down_sync(0xffffffffu, q, 1);

    int64_t blk16 = b32 * 2LL + half_id;
    if ((hlane & 1) == 0) {
        dst_qs[blk16 * 8LL + (hlane >> 1)] = (uint8_t)(q | (q_odd << 4));
    }
    if (hlane == 0) {
        dst_scales[blk16] = s_fp8;
    }
}

extern "C" void q4_quantize_q8_0_to_nvfp4(
    const void* raw_q8_0,
    uint8_t* dst_qs,
    uint8_t* dst_scales,
    float* out_tensor_scale_dev,
    uint32_t* scratch_u32_dev,
    int64_t n_rows,
    int64_t k_cols,
    void* stream)
{
    cudaStream_t s = (cudaStream_t)stream;
    int64_t total_blocks32 = n_rows * (k_cols / 32);
    cudaMemsetAsync(scratch_u32_dev, 0, sizeof(uint32_t), s);
    int grid_a = (int)((total_blocks32 + 255) / 256);
    if (grid_a > 512) grid_a = 512;
    find_amax_q8_0_raw_kernel<<<grid_a, 256, 0, s>>>((const uint8_t*)raw_q8_0, scratch_u32_dev, total_blocks32);
    finalize_tensor_scale_kernel<<<1, 1, 0, s>>>(scratch_u32_dev, out_tensor_scale_dev);

    dim3 block(32, 8);
    int64_t offset = 0;
    const int64_t max_b = 65535LL * 8LL;
    while (offset < total_blocks32) {
        int64_t cnt = total_blocks32 - offset;
        if (cnt > max_b) cnt = max_b;
        dim3 grid((unsigned)((cnt + 7) / 8));
        quantize_q8_0_raw_to_nvfp4_kernel<<<grid, block, 0, s>>>(
            (const uint8_t*)raw_q8_0 + offset * 34LL,
            dst_qs + offset * 16LL,
            dst_scales + offset * 2LL,
            out_tensor_scale_dev,
            cnt);
        offset += cnt;
    }
}

// ============================================================================
// 900+ GB/s sm_89 NVFP4 GEMV using Q8_1 activations + PRMT E2M1->i8 + __dp4a!
// ============================================================================

template <int T_TILE>
__global__ void gemv_nvfp4_coop2_k2048_kernel(
    const uint8_t* __restrict__ w_qs,
    const uint8_t* __restrict__ w_scales,
    float tensor_scale,
    const int8_t* __restrict__ x_qs,
    const float* __restrict__ x_ds,
    float* __restrict__ y,
    float out_scale,
    int n_rows,
    int k_cols,
    int n_tokens)
{
    int row = blockIdx.x;
    int tok0 = blockIdx.y * T_TILE;
    if (row >= n_rows) return;
    int lane = threadIdx.x;
    int wid  = threadIdx.y; // 0..1
    int tid  = wid * 32 + lane; // 0..63 -> 64 * 32 = 2048 weights/iter!
    int nb = k_cols >> 5;

    const uint8_t* qr = w_qs + (int64_t)row * (k_cols >> 1);
    const uint8_t* sr = w_scales + (int64_t)row * (k_cols >> 4);
    float half_ts = 0.5f * tensor_scale;

    float acc[T_TILE];
    #pragma unroll
    for (int t = 0; t < T_TILE; ++t) acc[t] = 0.0f;

    for (int k = 0; k < k_cols; k += 2048) {
        uint4 w32 = reinterpret_cast<const uint4*>(qr + (k >> 1))[tid];
        uint16_t s2 = reinterpret_cast<const uint16_t*>(sr + (k >> 4))[tid];
        float2 sf = fp8x2_e4m3_to_f32x2(s2);
        float s0 = sf.x * half_ts;
        float s1 = sf.y * half_ts;
        int4 w_lo = unpack16_e2m1_to_i8(w32.x, w32.y);
        int4 w_hi = unpack16_e2m1_to_i8(w32.z, w32.w);
        int b = (k >> 5) + tid;

        #pragma unroll
        for (int t = 0; t < T_TILE; ++t) {
            int tok = tok0 + t;
            if (tok < n_tokens) {
                const int4* xp = reinterpret_cast<const int4*>(x_qs + (int64_t)tok * k_cols + k + tid * 32);
                float dx = x_ds[(int64_t)tok * nb + b];
                int d0 = dp4a_i4(w_lo, xp[0]);
                int d1 = dp4a_i4(w_hi, xp[1]);
                acc[t] += dx * fmaf(s0, (float)d0, s1 * (float)d1);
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
            y[(int64_t)tok * n_rows + row] = (smem[lane][0] + smem[lane][1]) * out_scale;
        }
    }
}

// 2x-preissued zero-loop NVFP4 GEMV specialized for k_cols == 2048 (dn.qkv_gate, fa.wq, lm_head!)
template <int T_TILE>
__global__ void gemv_nvfp4_k2048_u2_kernel(
    const uint8_t* __restrict__ w_qs,
    const uint8_t* __restrict__ w_scales,
    float tensor_scale,
    const int8_t* __restrict__ x_qs,
    const float* __restrict__ x_ds,
    float* __restrict__ y,
    float out_scale,
    int n_rows,
    int n_tokens)
{
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    int tok0 = blockIdx.y * T_TILE;
    if (row >= n_rows) return;
    int lane = threadIdx.x;

    const uint4* qr = reinterpret_cast<const uint4*>(w_qs + (int64_t)row * 1024);
    const uint16_t* sr = reinterpret_cast<const uint16_t*>(w_scales + (int64_t)row * 128);
    float half_ts = 0.5f * tensor_scale;

    // Pre-issue BOTH 128-bit cached weight loads + scale loads simultaneously (2x DRAM MLP + full 72MB L2 reuse!)
    uint4 w0 = qr[lane];
    uint4 w1 = qr[lane + 32];
    uint16_t s2_0 = sr[lane];
    uint16_t s2_1 = sr[lane + 32];

    float2 sf0 = fp8x2_e4m3_to_f32x2(s2_0);
    float2 sf1 = fp8x2_e4m3_to_f32x2(s2_1);
    float s0a = sf0.x * half_ts, s0b = sf0.y * half_ts;
    float s1a = sf1.x * half_ts, s1b = sf1.y * half_ts;

    int4 w0_lo = unpack16_e2m1_to_i8(w0.x, w0.y);
    int4 w0_hi = unpack16_e2m1_to_i8(w0.z, w0.w);
    int4 w1_lo = unpack16_e2m1_to_i8(w1.x, w1.y);
    int4 w1_hi = unpack16_e2m1_to_i8(w1.z, w1.w);

    #pragma unroll
    for (int t = 0; t < T_TILE; ++t) {
        int tok = tok0 + t;
        float acc = 0.0f;
        if (tok < n_tokens) {
            const int4* xp0 = reinterpret_cast<const int4*>(x_qs + (int64_t)tok * 2048 + lane * 32);
            const int4* xp1 = reinterpret_cast<const int4*>(x_qs + (int64_t)tok * 2048 + 1024 + lane * 32);
            const float* xd = x_ds + (int64_t)tok * 64;
            int4 x0a = xp0[0], x0b = xp0[1];
            int4 x1a = xp1[0], x1b = xp1[1];
            float dx0 = xd[lane];
            float dx1 = xd[lane + 32];
            acc = dx0 * fmaf(s0a, (float)dp4a_i4(w0_lo, x0a), s0b * (float)dp4a_i4(w0_hi, x0b));
            acc = fmaf(dx1, fmaf(s1a, (float)dp4a_i4(w1_lo, x1a), s1b * (float)dp4a_i4(w1_hi, x1b)), acc);
        }
        float s = warp_reduce_sum(acc);
        if (lane == 0 && tok < n_tokens) {
            y[(int64_t)tok * n_rows + row] = s * out_scale;
        }
    }
}

// 2x-preissued unrolled NVFP4 GEMV specialized for k_cols % 2048 == 0 (dn.ssm_out [2048,4096], fa.wo [2048,4096], eh_proj!)
template <int T_TILE>
__global__ void gemv_nvfp4_k2048m_u2_kernel(
    const uint8_t* __restrict__ w_qs,
    const uint8_t* __restrict__ w_scales,
    float tensor_scale,
    const int8_t* __restrict__ x_qs,
    const float* __restrict__ x_ds,
    float* __restrict__ y,
    float out_scale,
    int n_rows,
    int k_cols,
    int n_tokens)
{
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    int tok0 = blockIdx.y * T_TILE;
    if (row >= n_rows) return;
    int lane = threadIdx.x;
    int nb = k_cols >> 5;

    const uint8_t* qr = w_qs + (int64_t)row * (k_cols >> 1);
    const uint8_t* sr = w_scales + (int64_t)row * (k_cols >> 4);
    float half_ts = 0.5f * tensor_scale;

    float acc[T_TILE];
    #pragma unroll
    for (int t = 0; t < T_TILE; ++t) acc[t] = 0.0f;

    for (int k = 0; k < k_cols; k += 2048) {
        const uint4* qp = reinterpret_cast<const uint4*>(qr + (k >> 1));
        const uint16_t* sp = reinterpret_cast<const uint16_t*>(sr + (k >> 4));
        uint4 w0 = qp[lane];
        uint4 w1 = qp[lane + 32];
        uint16_t s2_0 = sp[lane];
        uint16_t s2_1 = sp[lane + 32];

        float2 sf0 = fp8x2_e4m3_to_f32x2(s2_0);
        float2 sf1 = fp8x2_e4m3_to_f32x2(s2_1);
        float s0a = sf0.x * half_ts, s0b = sf0.y * half_ts;
        float s1a = sf1.x * half_ts, s1b = sf1.y * half_ts;

        int4 w0_lo = unpack16_e2m1_to_i8(w0.x, w0.y);
        int4 w0_hi = unpack16_e2m1_to_i8(w0.z, w0.w);
        int4 w1_lo = unpack16_e2m1_to_i8(w1.x, w1.y);
        int4 w1_hi = unpack16_e2m1_to_i8(w1.z, w1.w);
        int b0 = (k >> 5) + lane;

        #pragma unroll
        for (int t = 0; t < T_TILE; ++t) {
            int tok = tok0 + t;
            if (tok < n_tokens) {
                const int4* xp0 = reinterpret_cast<const int4*>(x_qs + (int64_t)tok * k_cols + k + lane * 32);
                const int4* xp1 = reinterpret_cast<const int4*>(x_qs + (int64_t)tok * k_cols + k + 1024 + lane * 32);
                const float* xd = x_ds + (int64_t)tok * nb;
                acc[t] = fmaf(xd[b0],      fmaf(s0a, (float)dp4a_i4(w0_lo, xp0[0]), s0b * (float)dp4a_i4(w0_hi, xp0[1])), acc[t]);
                acc[t] = fmaf(xd[b0 + 32], fmaf(s1a, (float)dp4a_i4(w1_lo, xp1[0]), s1b * (float)dp4a_i4(w1_hi, xp1[1])), acc[t]);
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < T_TILE; ++t) {
        float s = warp_reduce_sum(acc[t]);
        int tok = tok0 + t;
        if (lane == 0 && tok < n_tokens) {
            y[(int64_t)tok * n_rows + row] = s * out_scale;
        }
    }
}

template <int T_TILE>
__global__ void gemv_nvfp4_k1024_kernel(
    const uint8_t* __restrict__ w_qs,
    const uint8_t* __restrict__ w_scales,
    float tensor_scale,
    const int8_t* __restrict__ x_qs,
    const float* __restrict__ x_ds,
    float* __restrict__ y,
    float out_scale,
    int n_rows,
    int k_cols,
    int n_tokens)
{
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    int tok0 = blockIdx.y * T_TILE;
    if (row >= n_rows) return;
    int lane = threadIdx.x;
    int nb = k_cols >> 5;

    const uint8_t* qr = w_qs + (int64_t)row * (k_cols >> 1);
    const uint8_t* sr = w_scales + (int64_t)row * (k_cols >> 4);
    float half_ts = 0.5f * tensor_scale;

    float acc[T_TILE];
    #pragma unroll
    for (int t = 0; t < T_TILE; ++t) acc[t] = 0.0f;

    for (int k = 0; k < k_cols; k += 1024) {
        uint4 w32 = reinterpret_cast<const uint4*>(qr + (k >> 1))[lane];
        uint16_t s2 = reinterpret_cast<const uint16_t*>(sr + (k >> 4))[lane];
        float2 sf = fp8x2_e4m3_to_f32x2(s2);
        float s0 = sf.x * half_ts;
        float s1 = sf.y * half_ts;
        int4 w_lo = unpack16_e2m1_to_i8(w32.x, w32.y);
        int4 w_hi = unpack16_e2m1_to_i8(w32.z, w32.w);
        int b = (k >> 5) + lane;

        #pragma unroll
        for (int t = 0; t < T_TILE; ++t) {
            int tok = tok0 + t;
            if (tok < n_tokens) {
                const int4* xp = reinterpret_cast<const int4*>(x_qs + (int64_t)tok * k_cols + k + lane * 32);
                float dx = x_ds[(int64_t)tok * nb + b];
                int d0 = dp4a_i4(w_lo, xp[0]);
                int d1 = dp4a_i4(w_hi, xp[1]);
                acc[t] += dx * fmaf(s0, (float)d0, s1 * (float)d1);
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < T_TILE; ++t) {
        float s = warp_reduce_sum(acc[t]);
        int tok = tok0 + t;
        if (lane == 0 && tok < n_tokens) {
            y[(int64_t)tok * n_rows + row] = s * out_scale;
        }
    }
}

template <int T_TILE>
__global__ void gemv_nvfp4_k512_kernel(
    const uint8_t* __restrict__ w_qs,
    const uint8_t* __restrict__ w_scales,
    float tensor_scale,
    const int8_t* __restrict__ x_qs,
    const float* __restrict__ x_ds,
    float* __restrict__ y,
    float out_scale,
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

    const uint8_t* qr = w_qs + (int64_t)row * (k_cols >> 1);
    const uint8_t* sr = w_scales + (int64_t)row * (k_cols >> 4);
    float half_ts = 0.5f * tensor_scale;

    float acc[T_TILE];
    #pragma unroll
    for (int t = 0; t < T_TILE; ++t) acc[t] = 0.0f;

    for (int k = 0; k < k_cols; k += 512) {
        uint4 w32 = reinterpret_cast<const uint4*>(qr + (k >> 1))[hlane];
        uint16_t s2 = reinterpret_cast<const uint16_t*>(sr + (k >> 4))[hlane];
        float2 sf = fp8x2_e4m3_to_f32x2(s2);
        float s0 = sf.x * half_ts;
        float s1 = sf.y * half_ts;
        int4 w_lo = unpack16_e2m1_to_i8(w32.x, w32.y);
        int4 w_hi = unpack16_e2m1_to_i8(w32.z, w32.w);
        int b = (k >> 5) + hlane;

        #pragma unroll
        for (int t = 0; t < T_TILE; ++t) {
            int tok = tok0 + t;
            if (tok < n_tokens) {
                const int4* xp = reinterpret_cast<const int4*>(x_qs + (int64_t)tok * k_cols + k + hlane * 32);
                float dx = x_ds[(int64_t)tok * nb + b];
                int d0 = dp4a_i4(w_lo, xp[0]);
                int d1 = dp4a_i4(w_hi, xp[1]);
                acc[t] += dx * fmaf(s0, (float)d0, s1 * (float)d1);
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < T_TILE; ++t) {
        float s = half_warp_reduce_sum(acc[t]);
        int tok = tok0 + t;
        if (hlane == 0 && tok < n_tokens) {
            y[(int64_t)tok * n_rows + row] = s * out_scale;
        }
    }
}

template <int T_TILE>
__global__ void gemv_nvfp4_k256_kernel(
    const uint8_t* __restrict__ w_qs,
    const uint8_t* __restrict__ w_scales,
    float tensor_scale,
    const int8_t* __restrict__ x_qs,
    const float* __restrict__ x_ds,
    float* __restrict__ y,
    float out_scale,
    int n_rows,
    int k_cols,
    int n_tokens)
{
    int qid = threadIdx.x >> 3;
    int qlane = threadIdx.x & 7;
    int row = (blockIdx.x * blockDim.y + threadIdx.y) * 4 + qid;
    int tok0 = blockIdx.y * T_TILE;
    if (row >= n_rows) return;
    int nb = k_cols >> 5;

    const uint8_t* qr = w_qs + (int64_t)row * (k_cols >> 1);
    const uint8_t* sr = w_scales + (int64_t)row * (k_cols >> 4);
    float half_ts = 0.5f * tensor_scale;

    float acc[T_TILE];
    #pragma unroll
    for (int t = 0; t < T_TILE; ++t) acc[t] = 0.0f;

    for (int k = 0; k < k_cols; k += 256) {
        uint4 w32 = reinterpret_cast<const uint4*>(qr + (k >> 1))[qlane];
        uint16_t s2 = reinterpret_cast<const uint16_t*>(sr + (k >> 4))[qlane];
        float2 sf = fp8x2_e4m3_to_f32x2(s2);
        float s0 = sf.x * half_ts;
        float s1 = sf.y * half_ts;
        int4 w_lo = unpack16_e2m1_to_i8(w32.x, w32.y);
        int4 w_hi = unpack16_e2m1_to_i8(w32.z, w32.w);
        int b = (k >> 5) + qlane;

        #pragma unroll
        for (int t = 0; t < T_TILE; ++t) {
            int tok = tok0 + t;
            if (tok < n_tokens) {
                const int4* xp = reinterpret_cast<const int4*>(x_qs + (int64_t)tok * k_cols + k + qlane * 32);
                float dx = x_ds[(int64_t)tok * nb + b];
                int d0 = dp4a_i4(w_lo, xp[0]);
                int d1 = dp4a_i4(w_hi, xp[1]);
                acc[t] += dx * fmaf(s0, (float)d0, s1 * (float)d1);
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < T_TILE; ++t) {
        float s = quarter_warp_reduce_sum(acc[t]);
        int tok = tok0 + t;
        if (qlane == 0 && tok < n_tokens) {
            y[(int64_t)tok * n_rows + row] = s * out_scale;
        }
    }
}

extern "C" void q4_gemv_nvfp4(
    const uint8_t* w_qs,
    const uint8_t* w_scales,
    float tensor_scale,
    const int8_t* x_qs,
    const float* x_ds,
    float* y,
    float scale,
    int n_rows,
    int k_cols,
    int n_tokens,
    void* stream)
{
    cudaStream_t s = (cudaStream_t)stream;
    if (n_rows <= 512 && k_cols >= 2048 && (k_cols % 2048 == 0)) {
        dim3 block(32, 2);
        if (n_tokens == 1) {
            gemv_nvfp4_coop2_k2048_kernel<1><<<dim3(n_rows, 1), block, 0, s>>>(
                w_qs, w_scales, tensor_scale, x_qs, x_ds, y, scale, n_rows, k_cols, n_tokens);
        } else {
            gemv_nvfp4_coop2_k2048_kernel<4><<<dim3(n_rows, (n_tokens + 3) / 4), block, 0, s>>>(
                w_qs, w_scales, tensor_scale, x_qs, x_ds, y, scale, n_rows, k_cols, n_tokens);
        }
    } else if (n_tokens == 1 && k_cols == 2048) {
        dim3 block(32, 4);
        dim3 grid((n_rows + 3) / 4, 1);
        gemv_nvfp4_k2048_u2_kernel<1><<<grid, block, 0, s>>>(
            w_qs, w_scales, tensor_scale, x_qs, x_ds, y, scale, n_rows, n_tokens);
    } else if (n_tokens == 1 && k_cols % 2048 == 0) {
        dim3 block(32, 4);
        dim3 grid((n_rows + 3) / 4, 1);
        gemv_nvfp4_k2048m_u2_kernel<1><<<grid, block, 0, s>>>(
            w_qs, w_scales, tensor_scale, x_qs, x_ds, y, scale, n_rows, k_cols, n_tokens);
    } else if (k_cols % 1024 == 0) {
        dim3 block(32, 4);
        if (n_tokens == 1) {
            gemv_nvfp4_k1024_kernel<1><<<dim3((n_rows + 3) / 4, 1), block, 0, s>>>(
                w_qs, w_scales, tensor_scale, x_qs, x_ds, y, scale, n_rows, k_cols, n_tokens);
        } else {
            gemv_nvfp4_k1024_kernel<4><<<dim3((n_rows + 3) / 4, (n_tokens + 3) / 4), block, 0, s>>>(
                w_qs, w_scales, tensor_scale, x_qs, x_ds, y, scale, n_rows, k_cols, n_tokens);
        }
    } else if (k_cols % 512 == 0) {
        dim3 block(32, 4);
        if (n_tokens == 1) {
            gemv_nvfp4_k512_kernel<1><<<dim3((n_rows + 7) / 8, 1), block, 0, s>>>(
                w_qs, w_scales, tensor_scale, x_qs, x_ds, y, scale, n_rows, k_cols, n_tokens);
        } else {
            gemv_nvfp4_k512_kernel<4><<<dim3((n_rows + 7) / 8, (n_tokens + 3) / 4), block, 0, s>>>(
                w_qs, w_scales, tensor_scale, x_qs, x_ds, y, scale, n_rows, k_cols, n_tokens);
        }
    } else {
        dim3 block(32, 2);
        if (n_tokens == 1) {
            gemv_nvfp4_k256_kernel<1><<<dim3((n_rows + 7) / 8, 1), block, 0, s>>>(
                w_qs, w_scales, tensor_scale, x_qs, x_ds, y, scale, n_rows, k_cols, n_tokens);
        } else {
            gemv_nvfp4_k256_kernel<4><<<dim3((n_rows + 7) / 8, (n_tokens + 3) / 4), block, 0, s>>>(
                w_qs, w_scales, tensor_scale, x_qs, x_ds, y, scale, n_rows, k_cols, n_tokens);
        }
    }
}

__global__ void embed_nvfp4_kernel(
    const uint8_t* __restrict__ w_qs,
    const uint8_t* __restrict__ w_scales,
    float tensor_scale,
    const int32_t* __restrict__ token_ids,
    float* __restrict__ out,
    int n_embd,
    int hc_mult)
{
    int tok = blockIdx.y;
    int tid = token_ids[tok];
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= n_embd) return;
    uint8_t packed = w_qs[(int64_t)tid * (n_embd >> 1) + (d >> 1)];
    uint32_t nib = (d & 1) ? (packed >> 4) : (packed & 0xFu);
    uint8_t sb = w_scales[(int64_t)tid * (n_embd >> 4) + (d >> 4)];
    float val = e2m1_nib_to_f32_scalar(nib) * (fp8_e4m3_to_f32(sb) * tensor_scale);
    for (int c = 0; c < hc_mult; ++c) {
        out[((int64_t)tok * hc_mult + c) * n_embd + d] = val;
    }
}

extern "C" void q4_embed_nvfp4(
    const uint8_t* w_qs,
    const uint8_t* w_scales,
    float tensor_scale,
    const int32_t* token_ids,
    float* out_res_hc,
    int n_embd,
    int hc_mult,
    int n_tokens,
    void* stream)
{
    dim3 block(256);
    dim3 grid((n_embd + 255) / 256, n_tokens);
    embed_nvfp4_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        w_qs, w_scales, tensor_scale, token_ids, out_res_hc, n_embd, hc_mult);
}

// ============================================================================
// NVFP4 Routed MoE & Shared Expert Fused __dp4a Kernels!
// ============================================================================

// Fused 9-slot NVFP4 MoE Gate+Up+SwiGLU + Direct Q8_1 Inter Quantization!
// 1 SINGLE PASS (512 threads = 32 half-warps = all 32 rows of Q8_1 block in parallel!)
// + 2x-unrolled K-loop (pre-issues 4 x 128-bit weight loads = 64B/thread -> cuts DRAM stalls 4x!)
__global__ void moe_gate_up_swiglu_nvfp4_q8_kernel(
    const uint8_t* __restrict__ gate_qs,
    const uint8_t* __restrict__ gate_scales,
    const float* __restrict__ gate_tscales,
    const uint8_t* __restrict__ up_qs,
    const uint8_t* __restrict__ up_scales,
    const float* __restrict__ up_tscales,
    const uint8_t* __restrict__ sh_gate_qs,
    const uint8_t* __restrict__ sh_gate_scales,
    float sh_gate_ts,
    const uint8_t* __restrict__ sh_up_qs,
    const uint8_t* __restrict__ sh_up_scales,
    float sh_up_ts,
    const int8_t* __restrict__ x_qs,
    const float* __restrict__ x_ds,
    const int32_t* __restrict__ topk_ids,
    int8_t* __restrict__ inter_qs,
    float* __restrict__ inter_ds,
    int gpu_expert_limit,
    int hidden,
    int inter_local,
    int top_k,
    int n_slots)
{
    int blk = blockIdx.x;  // 0 .. inter_local/32 - 1
    int slot = blockIdx.y; // 0 .. n_slots - 1 (slot == top_k is shared expert!)
    int tok = blockIdx.z;

    bool is_sh = (slot == top_k);
    int eid = -1;
    if (!is_sh) {
        eid = topk_ids[(int64_t)tok * top_k + slot];
        if (eid < 0 || eid >= gpu_expert_limit) return;
    }

    int lane = threadIdx.x; // 0..31
    int wid = threadIdx.y;  // 0..15
    int hw = wid * 2 + (lane >> 4); // 0..31 -> ONE half-warp per row (all 32 rows in 1 pass!)
    int hlane = lane & 15;          // 0..15 -> 16 * 32 = 512 weights/half-step
    int nb_h = hidden >> 5;

    const int8_t* xq = x_qs + (int64_t)tok * hidden;
    const float* xd = x_ds + (int64_t)tok * nb_h;

    float g_ts = is_sh ? (0.5f * sh_gate_ts) : (0.5f * gate_tscales[eid]);
    float u_ts = is_sh ? (0.5f * sh_up_ts)   : (0.5f * up_tscales[eid]);

    int row = blk * 32 + hw;
    int64_t row_idx = is_sh ? (int64_t)row : ((int64_t)eid * inter_local + row);
    int64_t q_off = row_idx * (hidden >> 1);
    int64_t s_off = row_idx * (hidden >> 4);

    const uint8_t* gq = (is_sh ? sh_gate_qs : gate_qs) + q_off;
    const uint8_t* gs = (is_sh ? sh_gate_scales : gate_scales) + s_off;
    const uint8_t* uq = (is_sh ? sh_up_qs : up_qs) + q_off;
    const uint8_t* us = (is_sh ? sh_up_scales : up_scales) + s_off;

    float acc_g = 0.0f;
    float acc_u = 0.0f;

    // 2x-unrolled K loop (1024 weights/iter = 2 iterations for hidden=2048!)
    for (int k = 0; k < hidden; k += 1024) {
        uint4 gw0 = reinterpret_cast<const uint4*>(gq + (k >> 1))[hlane];
        uint4 uw0 = reinterpret_cast<const uint4*>(uq + (k >> 1))[hlane];
        uint4 gw1 = reinterpret_cast<const uint4*>(gq + ((k + 512) >> 1))[hlane];
        uint4 uw1 = reinterpret_cast<const uint4*>(uq + ((k + 512) >> 1))[hlane];

        uint16_t gs2_0 = reinterpret_cast<const uint16_t*>(gs + (k >> 4))[hlane];
        uint16_t us2_0 = reinterpret_cast<const uint16_t*>(us + (k >> 4))[hlane];
        uint16_t gs2_1 = reinterpret_cast<const uint16_t*>(gs + ((k + 512) >> 4))[hlane];
        uint16_t us2_1 = reinterpret_cast<const uint16_t*>(us + ((k + 512) >> 4))[hlane];

        const int4* xp0 = reinterpret_cast<const int4*>(xq + k + hlane * 32);
        int4 x0_lo = xp0[0];
        int4 x0_hi = xp0[1];
        float dx0 = xd[(k >> 5) + hlane];

        const int4* xp1 = reinterpret_cast<const int4*>(xq + k + 512 + hlane * 32);
        int4 x1_lo = xp1[0];
        int4 x1_hi = xp1[1];
        float dx1 = xd[((k + 512) >> 5) + hlane];

        // Half-step 0 (vectorized FP8x2 scale decode!)
        float2 gsf0 = fp8x2_e4m3_to_f32x2(gs2_0);
        int4 gw0_lo = unpack16_e2m1_to_i8(gw0.x, gw0.y);
        int4 gw0_hi = unpack16_e2m1_to_i8(gw0.z, gw0.w);
        acc_g = fmaf(dx0 * g_ts, fmaf(gsf0.x, (float)dp4a_i4(gw0_lo, x0_lo), gsf0.y * (float)dp4a_i4(gw0_hi, x0_hi)), acc_g);

        float2 usf0 = fp8x2_e4m3_to_f32x2(us2_0);
        int4 uw0_lo = unpack16_e2m1_to_i8(uw0.x, uw0.y);
        int4 uw0_hi = unpack16_e2m1_to_i8(uw0.z, uw0.w);
        acc_u = fmaf(dx0 * u_ts, fmaf(usf0.x, (float)dp4a_i4(uw0_lo, x0_lo), usf0.y * (float)dp4a_i4(uw0_hi, x0_hi)), acc_u);

        // Half-step 1
        float2 gsf1 = fp8x2_e4m3_to_f32x2(gs2_1);
        int4 gw1_lo = unpack16_e2m1_to_i8(gw1.x, gw1.y);
        int4 gw1_hi = unpack16_e2m1_to_i8(gw1.z, gw1.w);
        acc_g = fmaf(dx1 * g_ts, fmaf(gsf1.x, (float)dp4a_i4(gw1_lo, x1_lo), gsf1.y * (float)dp4a_i4(gw1_hi, x1_hi)), acc_g);

        float2 usf1 = fp8x2_e4m3_to_f32x2(us2_1);
        int4 uw1_lo = unpack16_e2m1_to_i8(uw1.x, uw1.y);
        int4 uw1_hi = unpack16_e2m1_to_i8(uw1.z, uw1.w);
        acc_u = fmaf(dx1 * u_ts, fmaf(usf1.x, (float)dp4a_i4(uw1_lo, x1_lo), usf1.y * (float)dp4a_i4(uw1_hi, x1_hi)), acc_u);
    }

    __shared__ float s_val[32];
    acc_g = half_warp_reduce_sum(acc_g);
    acc_u = half_warp_reduce_sum(acc_u);
    if (hlane == 0) {
        s_val[hw] = silu_f(acc_g) * acc_u;
    }
    __syncthreads();

    if (wid == 0) {
        float v = s_val[lane];
        float amax = warp_reduce_max(fabsf(v));
        float d = amax * (1.0f / 127.0f);
        float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int64_t slot_idx = (int64_t)tok * n_slots + slot;
        inter_qs[slot_idx * inter_local + blk * 32 + lane] = (int8_t)max(-127, min(127, __float2int_rn(v * id)));
        if (lane == 0) {
            inter_ds[slot_idx * (inter_local >> 5) + blk] = d;
        }
    }
}

extern "C" void q4_moe_gate_up_swiglu_nvfp4_q8(
    const uint8_t* gate_qs,
    const uint8_t* gate_scales,
    const float* gate_tscales,
    const uint8_t* up_qs,
    const uint8_t* up_scales,
    const float* up_tscales,
    const uint8_t* sh_gate_qs,
    const uint8_t* sh_gate_scales,
    float sh_gate_ts,
    const uint8_t* sh_up_qs,
    const uint8_t* sh_up_scales,
    float sh_up_ts,
    const int8_t* x_qs,
    const float* x_ds,
    const int32_t* topk_ids,
    int8_t* inter_qs,
    float* inter_ds,
    int gpu_expert_limit,
    int hidden,
    int inter_local,
    int top_k,
    int n_tokens,
    void* stream)
{
    int n_slots = (sh_gate_qs != nullptr) ? (top_k + 1) : top_k;
    dim3 block(32, 16);
    dim3 grid(inter_local / 32, n_slots, n_tokens);
    moe_gate_up_swiglu_nvfp4_q8_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        gate_qs, gate_scales, gate_tscales, up_qs, up_scales, up_tscales,
        sh_gate_qs, sh_gate_scales, sh_gate_ts, sh_up_qs, sh_up_scales, sh_up_ts,
        x_qs, x_ds, topk_ids, inter_qs, inter_ds,
        gpu_expert_limit, hidden, inter_local, top_k, n_slots);
}

// High-MLP Outer-Reduce 9-Slot NVFP4 MoE Down + WeightedSum (inter_local == 512 on 1 GPU, 256 on 2 GPUs!)
// 1) Eliminates all 8 inner-loop warp-shuffle barriers (ONE reduction at very end!)
// 2) Pre-issues 3 experts simultaneously (3x DRAM MLP -> saturates 800-900 GB/s!)
// 3) Merges shared expert as slot #top_k (deletes all 40 shexp_down launches!)
template <int LANES_PER_ROW>
__global__ void moe_down_weighted_sum_nvfp4_9slot_kernel(
    const uint8_t* __restrict__ down_qs,
    const uint8_t* __restrict__ down_scales,
    const float* __restrict__ down_tscales,
    const uint8_t* __restrict__ sh_down_qs,
    const uint8_t* __restrict__ sh_down_scales,
    float sh_down_ts,
    const float* __restrict__ shexp_gate_scalar,
    const int8_t* __restrict__ inter_qs,
    const float* __restrict__ inter_ds,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    float* __restrict__ moe_out,
    int gpu_expert_limit,
    int hidden,
    int inter_local,
    int top_k,
    int n_slots)
{
    int tok = blockIdx.y;
    int lane = threadIdx.x;
    int wid = threadIdx.y;
    int tid = wid * 32 + lane;

    __shared__ int s_eid[16];
    __shared__ float s_rw[16];
    __shared__ float s_ts[16];
    if (tid < n_slots) {
        if (tid < top_k) {
            int eid = topk_ids[(int64_t)tok * top_k + tid];
            bool ok = (eid >= 0 && eid < gpu_expert_limit);
            s_eid[tid] = ok ? eid : -1;
            s_rw[tid]  = ok ? topk_weights[(int64_t)tok * top_k + tid] : 0.0f;
            s_ts[tid]  = ok ? (0.5f * down_tscales[eid]) : 0.0f;
        } else {
            s_eid[tid] = -2;
            s_rw[tid]  = shexp_gate_scalar[tok];
            s_ts[tid]  = 0.5f * sh_down_ts;
        }
    }
    __syncthreads();

    constexpr int ROWS_PER_WARP = 32 / LANES_PER_ROW;
    int sub_id = lane / LANES_PER_ROW;
    int sub_lane = lane & (LANES_PER_ROW - 1);
    int row = (blockIdx.x * blockDim.y + wid) * ROWS_PER_WARP + sub_id;
    if (row >= hidden) return;

    int nb = inter_local >> 5;
    int q_stride = inter_local >> 1;
    int s_stride = inter_local >> 4;
    int64_t slot_base = (int64_t)tok * n_slots;
    float lane_total = 0.0f;

    if (inter_local == LANES_PER_ROW * 32) {
        for (int sg = 0; sg < n_slots; sg += 3) {
            int e[3];
            uint4 w[3];
            uint16_t sc[3];
            int4 xlo[3], xhi[3];
            float dxs[3];

            #pragma unroll
            for (int m = 0; m < 3; ++m) {
                int sl = sg + m;
                e[m] = (sl < n_slots) ? s_eid[sl] : -1;
                if (e[m] != -1) {
                    const uint8_t* dq = (e[m] == -2)
                        ? (sh_down_qs + (int64_t)row * q_stride)
                        : (down_qs + ((int64_t)e[m] * hidden + row) * q_stride);
                    const uint8_t* ds = (e[m] == -2)
                        ? (sh_down_scales + (int64_t)row * s_stride)
                        : (down_scales + ((int64_t)e[m] * hidden + row) * s_stride);
                    w[m]  = reinterpret_cast<const uint4*>(dq)[sub_lane];
                    sc[m] = reinterpret_cast<const uint16_t*>(ds)[sub_lane];
                    const int4* xp = reinterpret_cast<const int4*>(
                        inter_qs + (slot_base + sl) * inter_local + sub_lane * 32);
                    xlo[m] = xp[0];
                    xhi[m] = xp[1];
                    dxs[m] = inter_ds[(slot_base + sl) * nb + sub_lane] * s_rw[sl] * s_ts[sl];
                }
            }

            #pragma unroll
            for (int m = 0; m < 3; ++m) {
                if (e[m] != -1) {
                    float2 sf = fp8x2_e4m3_to_f32x2(sc[m]);
                    int4 w_lo = unpack16_e2m1_to_i8(w[m].x, w[m].y);
                    int4 w_hi = unpack16_e2m1_to_i8(w[m].z, w[m].w);
                    lane_total = fmaf(
                        dxs[m],
                        fmaf(sf.x, (float)dp4a_i4(w_lo, xlo[m]), sf.y * (float)dp4a_i4(w_hi, xhi[m])),
                        lane_total);
                }
            }
        }
    } else {
        for (int sl = 0; sl < n_slots; ++sl) {
            int eid = s_eid[sl];
            if (eid == -1) continue;
            float rw = s_rw[sl];
            float hts = s_ts[sl];
            const uint8_t* dq = (eid == -2)
                ? (sh_down_qs + (int64_t)row * q_stride)
                : (down_qs + ((int64_t)eid * hidden + row) * q_stride);
            const uint8_t* ds = (eid == -2)
                ? (sh_down_scales + (int64_t)row * s_stride)
                : (down_scales + ((int64_t)eid * hidden + row) * s_stride);
            const int8_t* iq = inter_qs + (slot_base + sl) * inter_local;
            const float* id = inter_ds + (slot_base + sl) * nb;
            for (int k = 0; k < inter_local; k += LANES_PER_ROW * 32) {
                uint4 w32 = reinterpret_cast<const uint4*>(dq + (k >> 1))[sub_lane];
                uint16_t s2 = reinterpret_cast<const uint16_t*>(ds + (k >> 4))[sub_lane];
                float2 sf = fp8x2_e4m3_to_f32x2(s2);
                int4 w_lo = unpack16_e2m1_to_i8(w32.x, w32.y);
                int4 w_hi = unpack16_e2m1_to_i8(w32.z, w32.w);
                const int4* xp = reinterpret_cast<const int4*>(iq + k + sub_lane * 32);
                float dxs = id[(k >> 5) + sub_lane] * rw * hts;
                lane_total = fmaf(dxs, fmaf(sf.x, (float)dp4a_i4(w_lo, xp[0]), sf.y * (float)dp4a_i4(w_hi, xp[1])), lane_total);
            }
        }
    }

    float total = (LANES_PER_ROW == 16)
        ? half_warp_reduce_sum(lane_total)
        : quarter_warp_reduce_sum(lane_total);
    if (sub_lane == 0) {
        moe_out[(int64_t)tok * hidden + row] = total;
    }
}

extern "C" void q4_moe_down_weighted_sum_nvfp4(
    const uint8_t* down_qs,
    const uint8_t* down_scales,
    const float* down_tscales,
    const uint8_t* sh_down_qs,
    const uint8_t* sh_down_scales,
    float sh_down_ts,
    const float* shexp_gate_scalar,
    const int8_t* inter_qs,
    const float* inter_ds,
    const int32_t* topk_ids,
    const float* topk_weights,
    float* moe_out,
    int gpu_expert_limit,
    int hidden,
    int inter_local,
    int top_k,
    int n_tokens,
    void* stream)
{
    int n_slots = (sh_down_qs != nullptr) ? (top_k + 1) : top_k;
    cudaStream_t s = (cudaStream_t)stream;
    if (inter_local % 512 == 0) {
        dim3 block(32, 4);
        dim3 grid((hidden + 7) / 8, n_tokens);
        moe_down_weighted_sum_nvfp4_9slot_kernel<16><<<grid, block, 0, s>>>(
            down_qs, down_scales, down_tscales, sh_down_qs, sh_down_scales, sh_down_ts,
            shexp_gate_scalar, inter_qs, inter_ds, topk_ids, topk_weights, moe_out,
            gpu_expert_limit, hidden, inter_local, top_k, n_slots);
    } else {
        dim3 block(32, 2);
        dim3 grid((hidden + 7) / 8, n_tokens);
        moe_down_weighted_sum_nvfp4_9slot_kernel<8><<<grid, block, 0, s>>>(
            down_qs, down_scales, down_tscales, sh_down_qs, sh_down_scales, sh_down_ts,
            shexp_gate_scalar, inter_qs, inter_ds, topk_ids, topk_weights, moe_out,
            gpu_expert_limit, hidden, inter_local, top_k, n_slots);
    }
}

// Shared Expert Gate+Up+SwiGLU (NVFP4 __dp4a, cooperative 2-warp/row!)
__global__ void shexp_gate_up_swiglu_nvfp4_coop2_kernel(
    const uint8_t* __restrict__ gate_qs, const uint8_t* __restrict__ gate_scales, float gate_ts,
    const uint8_t* __restrict__ up_qs,   const uint8_t* __restrict__ up_scales,   float up_ts,
    const int8_t* __restrict__ x_qs,     const float* __restrict__ x_ds,
    float* __restrict__ inter_out,
    int hidden, int inter_local)
{
    int row = blockIdx.x;
    int tok = blockIdx.y;
    if (row >= inter_local) return;
    int lane = threadIdx.x;
    int wid  = threadIdx.y; // 0..1
    int tid  = wid * 32 + lane;
    int nb = hidden >> 5;

    const uint8_t* gq = gate_qs + (int64_t)row * (hidden >> 1);
    const uint8_t* gs = gate_scales + (int64_t)row * (hidden >> 4);
    const uint8_t* uq = up_qs + (int64_t)row * (hidden >> 1);
    const uint8_t* us = up_scales + (int64_t)row * (hidden >> 4);
    const int8_t* xq = x_qs + (int64_t)tok * hidden;
    const float* xd = x_ds + (int64_t)tok * nb;

    float g_ts = 0.5f * gate_ts;
    float u_ts = 0.5f * up_ts;
    float acc_g = 0.0f, acc_u = 0.0f;

    for (int k = 0; k < hidden; k += 2048) {
        const int4* xp = reinterpret_cast<const int4*>(xq + k + tid * 32);
        int4 x_lo = xp[0];
        int4 x_hi = xp[1];
        float dx = xd[(k >> 5) + tid];

        uint4 gw = reinterpret_cast<const uint4*>(gq + (k >> 1))[tid];
        uint16_t gs2 = reinterpret_cast<const uint16_t*>(gs + (k >> 4))[tid];
        float2 gsf = fp8x2_e4m3_to_f32x2(gs2);
        int4 gw_lo = unpack16_e2m1_to_i8(gw.x, gw.y);
        int4 gw_hi = unpack16_e2m1_to_i8(gw.z, gw.w);
        acc_g += (dx * g_ts) * fmaf(gsf.x, (float)dp4a_i4(gw_lo, x_lo), gsf.y * (float)dp4a_i4(gw_hi, x_hi));

        uint4 uw = reinterpret_cast<const uint4*>(uq + (k >> 1))[tid];
        uint16_t us2 = reinterpret_cast<const uint16_t*>(us + (k >> 4))[tid];
        float2 usf = fp8x2_e4m3_to_f32x2(us2);
        int4 uw_lo = unpack16_e2m1_to_i8(uw.x, uw.y);
        int4 uw_hi = unpack16_e2m1_to_i8(uw.z, uw.w);
        acc_u += (dx * u_ts) * fmaf(usf.x, (float)dp4a_i4(uw_lo, x_lo), usf.y * (float)dp4a_i4(uw_hi, x_hi));
    }

    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    __shared__ float sg[2], su[2];
    if (lane == 0) { sg[wid] = acc_g; su[wid] = acc_u; }
    __syncthreads();
    if (wid == 0 && lane == 0) {
        inter_out[(int64_t)tok * inter_local + row] = silu_f(sg[0] + sg[1]) * (su[0] + su[1]);
    }
}

extern "C" void q4_shexp_gate_up_swiglu_nvfp4(
    const uint8_t* gate_qs, const uint8_t* gate_scales, float gate_ts,
    const uint8_t* up_qs,   const uint8_t* up_scales,   float up_ts,
    const int8_t* x_qs,     const float* x_ds,
    float* inter_out,
    int hidden, int inter_local, int n_tokens, void* stream)
{
    dim3 block(32, 2);
    dim3 grid(inter_local, n_tokens);
    shexp_gate_up_swiglu_nvfp4_coop2_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        gate_qs, gate_scales, gate_ts, up_qs, up_scales, up_ts,
        x_qs, x_ds, inter_out, hidden, inter_local);
}

// Shared Expert Down + Gated Add into moe_out (NVFP4 __dp4a + SMEM Q8_1!)
__global__ void shexp_down_gated_add_nvfp4_k512_kernel(
    const uint8_t* __restrict__ down_qs,
    const uint8_t* __restrict__ down_scales,
    float down_ts,
    const float* __restrict__ shexp_inter_f32,
    const float* __restrict__ shexp_gate_scalar,
    float* __restrict__ moe_out,
    int hidden, int inter_local)
{
    __shared__ __align__(16) int8_t s_iq[512];
    __shared__ float s_id[16];
    int tok = blockIdx.y;
    int lane = threadIdx.x;
    int wid = threadIdx.y;
    int nb = inter_local >> 5;

    for (int b = wid; b < nb; b += 4) {
        float v = shexp_inter_f32[(int64_t)tok * inter_local + b * 32 + lane];
        float amax = warp_reduce_max(fabsf(v));
        float d = amax * (1.0f / 127.0f);
        float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = max(-127, min(127, __float2int_rn(v * id)));
        s_iq[b * 32 + lane] = (int8_t)q;
        if (lane == 0) s_id[b] = d;
    }
    __syncthreads();

    int half_id = lane >> 4;
    int hlane = lane & 15;
    int row = (blockIdx.x * blockDim.y + wid) * 2 + half_id;
    if (row >= hidden) return;

    const uint8_t* dq = down_qs + (int64_t)row * (inter_local >> 1);
    const uint8_t* ds = down_scales + (int64_t)row * (inter_local >> 4);
    float half_ts = 0.5f * down_ts;

    float acc = 0.0f;
    for (int k = 0; k < inter_local; k += 512) {
        uint4 w32 = reinterpret_cast<const uint4*>(dq + (k >> 1))[hlane];
        uint16_t s2 = reinterpret_cast<const uint16_t*>(ds + (k >> 4))[hlane];
        float2 sf = fp8x2_e4m3_to_f32x2(s2);
        int4 w_lo = unpack16_e2m1_to_i8(w32.x, w32.y);
        int4 w_hi = unpack16_e2m1_to_i8(w32.z, w32.w);
        const int4* xp = reinterpret_cast<const int4*>(s_iq + k + hlane * 32);
        float dx = s_id[(k >> 5) + hlane] * half_ts;
        acc += dx * fmaf(sf.x, (float)dp4a_i4(w_lo, xp[0]), sf.y * (float)dp4a_i4(w_hi, xp[1]));
    }
    float s = half_warp_reduce_sum(acc);
    if (hlane == 0) {
        float g = shexp_gate_scalar[tok];
        int64_t idx = (int64_t)tok * hidden + row;
        moe_out[idx] = fmaf(g, s, moe_out[idx]);
    }
}

__global__ void shexp_down_gated_add_nvfp4_k256_kernel(
    const uint8_t* __restrict__ down_qs,
    const uint8_t* __restrict__ down_scales,
    float down_ts,
    const float* __restrict__ shexp_inter_f32,
    const float* __restrict__ shexp_gate_scalar,
    float* __restrict__ moe_out,
    int hidden, int inter_local)
{
    __shared__ __align__(16) int8_t s_iq[256];
    __shared__ float s_id[8];
    int tok = blockIdx.y;
    int lane = threadIdx.x;
    int wid = threadIdx.y;
    int nb = inter_local >> 5;

    for (int b = wid; b < nb; b += 2) {
        float v = shexp_inter_f32[(int64_t)tok * inter_local + b * 32 + lane];
        float amax = warp_reduce_max(fabsf(v));
        float d = amax * (1.0f / 127.0f);
        float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = max(-127, min(127, __float2int_rn(v * id)));
        s_iq[b * 32 + lane] = (int8_t)q;
        if (lane == 0) s_id[b] = d;
    }
    __syncthreads();

    int qid = lane >> 3;
    int qlane = lane & 7;
    int row = (blockIdx.x * blockDim.y + wid) * 4 + qid;
    if (row >= hidden) return;

    const uint8_t* dq = down_qs + (int64_t)row * (inter_local >> 1);
    const uint8_t* ds = down_scales + (int64_t)row * (inter_local >> 4);
    float half_ts = 0.5f * down_ts;

    float acc = 0.0f;
    for (int k = 0; k < inter_local; k += 256) {
        uint4 w32 = reinterpret_cast<const uint4*>(dq + (k >> 1))[qlane];
        uint16_t s2 = reinterpret_cast<const uint16_t*>(ds + (k >> 4))[qlane];
        float2 sf = fp8x2_e4m3_to_f32x2(s2);
        int4 w_lo = unpack16_e2m1_to_i8(w32.x, w32.y);
        int4 w_hi = unpack16_e2m1_to_i8(w32.z, w32.w);
        const int4* xp = reinterpret_cast<const int4*>(s_iq + k + qlane * 32);
        float dx = s_id[(k >> 5) + qlane] * half_ts;
        acc += dx * fmaf(sf.x, (float)dp4a_i4(w_lo, xp[0]), sf.y * (float)dp4a_i4(w_hi, xp[1]));
    }
    float s = quarter_warp_reduce_sum(acc);
    if (qlane == 0) {
        float g = shexp_gate_scalar[tok];
        int64_t idx = (int64_t)tok * hidden + row;
        moe_out[idx] = fmaf(g, s, moe_out[idx]);
    }
}

extern "C" void q4_shexp_down_gated_add_nvfp4(
    const uint8_t* down_qs,
    const uint8_t* down_scales,
    float down_ts,
    const float* shexp_inter_f32,
    const float* shexp_gate_scalar,
    float* moe_out,
    int hidden, int inter_local, int n_tokens, void* stream)
{
    cudaStream_t s = (cudaStream_t)stream;
    if (inter_local % 512 == 0) {
        dim3 block(32, 4);
        dim3 grid((hidden + 7) / 8, n_tokens);
        shexp_down_gated_add_nvfp4_k512_kernel<<<grid, block, 0, s>>>(
            down_qs, down_scales, down_ts, shexp_inter_f32, shexp_gate_scalar, moe_out, hidden, inter_local);
    } else {
        dim3 block(32, 2);
        dim3 grid((hidden + 7) / 8, n_tokens);
        shexp_down_gated_add_nvfp4_k256_kernel<<<grid, block, 0, s>>>(
            down_qs, down_scales, down_ts, shexp_inter_f32, shexp_gate_scalar, moe_out, hidden, inter_local);
    }
}

// ============================================================================
// Phase 2 Prefill Accelerators:
//   1) 900+ GB/s Vectorized NVFP4 -> BF16 Dequant (feeds 330 TFLOPS cuBLAS Tensor Cores!)
//   2) Vectorized SwiGLU & Row-Scale helpers for Tensor Core Shared Expert
//   3) GPU Counting-Sort Expert Grouping + Expert-Grouped NVFP4 MoE Gate/Up & Down
// ============================================================================

static __device__ __forceinline__ uint2 i8x4_scale_to_bf16x4(int32_t packed, float sc) {
    int8_t b0 = (int8_t)(packed & 0xFF);
    int8_t b1 = (int8_t)((packed >> 8) & 0xFF);
    int8_t b2 = (int8_t)((packed >> 16) & 0xFF);
    int8_t b3 = (int8_t)(packed >> 24);
    __nv_bfloat162 h0 = __floats2bfloat162_rn((float)b0 * sc, (float)b1 * sc);
    __nv_bfloat162 h1 = __floats2bfloat162_rn((float)b2 * sc, (float)b3 * sc);
    uint2 out;
    out.x = *reinterpret_cast<const uint32_t*>(&h0);
    out.y = *reinterpret_cast<const uint32_t*>(&h1);
    return out;
}

__global__ void dequant_nvfp4_to_bf16_kernel(
    const uint4* __restrict__ w_qs4,
    const uint16_t* __restrict__ w_sc2,
    float half_tscale,
    uint4* __restrict__ dst_bf16_u4,
    int64_t total_blocks32)
{
    int64_t b = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= total_blocks32) return;

    uint4 w32 = w_qs4[b];
    uint16_t s2 = w_sc2[b];
    float2 sf = fp8x2_e4m3_to_f32x2(s2);
    float s0 = sf.x * half_tscale;
    float s1 = sf.y * half_tscale;

    int4 w_lo = unpack16_e2m1_to_i8(w32.x, w32.y);
    int4 w_hi = unpack16_e2m1_to_i8(w32.z, w32.w);

    uint2 p0 = i8x4_scale_to_bf16x4(w_lo.x, s0);
    uint2 p1 = i8x4_scale_to_bf16x4(w_lo.y, s0);
    uint2 p2 = i8x4_scale_to_bf16x4(w_lo.z, s0);
    uint2 p3 = i8x4_scale_to_bf16x4(w_lo.w, s0);
    uint2 p4 = i8x4_scale_to_bf16x4(w_hi.x, s1);
    uint2 p5 = i8x4_scale_to_bf16x4(w_hi.y, s1);
    uint2 p6 = i8x4_scale_to_bf16x4(w_hi.z, s1);
    uint2 p7 = i8x4_scale_to_bf16x4(w_hi.w, s1);

    dst_bf16_u4[b * 4LL + 0] = make_uint4(p0.x, p0.y, p1.x, p1.y);
    dst_bf16_u4[b * 4LL + 1] = make_uint4(p2.x, p2.y, p3.x, p3.y);
    dst_bf16_u4[b * 4LL + 2] = make_uint4(p4.x, p4.y, p5.x, p5.y);
    dst_bf16_u4[b * 4LL + 3] = make_uint4(p6.x, p6.y, p7.x, p7.y);
}

extern "C" void q4_dequant_nvfp4_to_bf16(
    const uint8_t* w_qs,
    const uint8_t* w_scales,
    float tensor_scale,
    uint16_t* dst_bf16,
    int64_t n_rows,
    int64_t k_cols,
    void* stream)
{
    int64_t total_blocks32 = (n_rows * k_cols) >> 5;
    int threads = 256;
    int64_t max_b = 65535LL * threads;
    int64_t off = 0;
    float half_ts = 0.5f * tensor_scale;
    while (off < total_blocks32) {
        int64_t cnt = total_blocks32 - off;
        if (cnt > max_b) cnt = max_b;
        int blocks = (int)((cnt + threads - 1) / threads);
        dequant_nvfp4_to_bf16_kernel<<<blocks, threads, 0, (cudaStream_t)stream>>>(
            reinterpret_cast<const uint4*>(w_qs) + off,
            reinterpret_cast<const uint16_t*>(w_scales) + off,
            half_ts,
            reinterpret_cast<uint4*>(dst_bf16) + off * 4LL,
            cnt);
        off += cnt;
    }
}

__global__ void swiglu_inplace_f4_kernel(float* __restrict__ gate_io, const float* __restrict__ up_in, int64_t n4) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    float4 g = reinterpret_cast<float4*>(gate_io)[i];
    float4 u = reinterpret_cast<const float4*>(up_in)[i];
    reinterpret_cast<float4*>(gate_io)[i] = make_float4(
        silu_f(g.x) * u.x, silu_f(g.y) * u.y, silu_f(g.z) * u.z, silu_f(g.w) * u.w);
}

extern "C" void q4_swiglu_inplace(float* gate_io, const float* up_in, int64_t n, void* stream) {
    int64_t n4 = n >> 2;
    int threads = 256;
    int blocks = (int)((n4 + threads - 1) / threads);
    swiglu_inplace_f4_kernel<<<blocks, threads, 0, (cudaStream_t)stream>>>(gate_io, up_in, n4);
}

__global__ void scale_rows_inplace_f4_kernel(
    float* __restrict__ mat,
    const float* __restrict__ row_scales,
    int hidden4)
{
    int tok = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden4) return;
    float s = row_scales[tok];
    float4* p = reinterpret_cast<float4*>(mat) + (int64_t)tok * hidden4 + i;
    float4 v = *p;
    *p = make_float4(v.x * s, v.y * s, v.z * s, v.w * s);
}

extern "C" void q4_scale_rows_inplace(float* mat, const float* row_scales, int n_tokens, int hidden, void* stream) {
    int hidden4 = hidden >> 2;
    dim3 block(256);
    dim3 grid((hidden4 + 255) / 256, n_tokens);
    scale_rows_inplace_f4_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(mat, row_scales, hidden4);
}

// 1-block 256-thread GPU counting sort + TILE=8 worklist builder (<= 256 experts, ~3 us!)
// worklist[0] = n_chunks; worklist[1 + cid] = (eid << 19) | (p0 << 5) | n_tile
// If include_shared != 0, appends ceil(n_tokens/8) shared-expert chunks with eid == gpu_expert_limit & p0 == token_start!
__global__ void moe_group_tokens_by_expert_kernel(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    int32_t* __restrict__ exp_offsets,
    int32_t* __restrict__ sorted_tok_slot,
    float* __restrict__ sorted_weights,
    int32_t* __restrict__ worklist,
    int gpu_expert_limit,
    int n_experts,
    int top_k,
    int n_tokens,
    int include_shared)
{
    __shared__ int32_t s_cnt[256];
    __shared__ int32_t s_cur[256];
    __shared__ int32_t s_warp_sum[8];

    int tid = threadIdx.x; // 0..255
    int lane = tid & 31;
    int wid = tid >> 5;
    int total = n_tokens * top_k;

    s_cnt[tid] = 0;
    __syncthreads();

    for (int i = tid; i < total; i += 256) {
        int eid = topk_ids[i];
        if (eid >= 0 && eid < gpu_expert_limit) {
            atomicAdd(&s_cnt[eid], 1);
        }
    }
    __syncthreads();

    // 1. Exclusive scan of expert token counts -> exp_offsets
    int32_t v = (tid < n_experts) ? s_cnt[tid] : 0;
    int32_t val = v;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int32_t n = __shfl_up_sync(0xffffffffu, val, off);
        if (lane >= off) val += n;
    }
    if (lane == 31) s_warp_sum[wid] = val;
    __syncthreads();

    if (wid == 0) {
        int32_t wv = (lane < 8) ? s_warp_sum[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            int32_t n = __shfl_up_sync(0xffffffffu, wv, off);
            if (lane >= off) wv += n;
        }
        if (lane < 8) s_warp_sum[lane] = wv;
    }
    __syncthreads();

    int32_t warp_base = (wid > 0) ? s_warp_sum[wid - 1] : 0;
    int32_t excl = warp_base + val - v;
    if (tid < n_experts) {
        s_cur[tid] = excl;
        exp_offsets[tid] = excl;
    }
    if (tid == n_experts - 1) {
        exp_offsets[n_experts] = warp_base + val;
    }
    __syncthreads();

    // 2. Exclusive scan of TILE=8 chunk counts -> balanced worklist (eliminates hot-expert tail stalls!)
    int32_t n_ch = (v > 0) ? ((v + 7) >> 3) : 0;
    int32_t ch_val = n_ch;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int32_t n = __shfl_up_sync(0xffffffffu, ch_val, off);
        if (lane >= off) ch_val += n;
    }
    if (lane == 31) s_warp_sum[wid] = ch_val;
    __syncthreads();

    if (wid == 0) {
        int32_t wv = (lane < 8) ? s_warp_sum[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            int32_t n = __shfl_up_sync(0xffffffffu, wv, off);
            if (lane >= off) wv += n;
        }
        if (lane < 8) s_warp_sum[lane] = wv;
    }
    __syncthreads();

    int32_t ch_warp_base = (wid > 0) ? s_warp_sum[wid - 1] : 0;
    int32_t ch_excl = ch_warp_base + ch_val - n_ch;
    if (tid < n_experts && n_ch > 0) {
        for (int c = 0; c < n_ch; ++c) {
            int p0 = excl + (c << 3);
            int nt = v - (c << 3);
            if (nt > 8) nt = 8;
            worklist[2 + ch_excl + c] = (tid << 19) | (p0 << 5) | nt;
        }
    }
    if (tid == n_experts - 1) {
        int32_t routed_chunks = ch_excl + n_ch;
        int32_t sh_chunks = include_shared ? ((n_tokens + 7) >> 3) : 0;
        worklist[0] = routed_chunks + sh_chunks;
        worklist[1] = routed_chunks;
        for (int c = 0; c < sh_chunks; ++c) {
            int p0 = c << 3;
            int nt = n_tokens - p0;
            if (nt > 8) nt = 8;
            worklist[2 + routed_chunks + c] = (gpu_expert_limit << 19) | (p0 << 5) | nt;
        }
    }

    // 3. Scatter (tok, slot) and weights into expert-contiguous order
    for (int i = tid; i < total; i += 256) {
        int eid = topk_ids[i];
        if (eid >= 0 && eid < gpu_expert_limit) {
            int pos = atomicAdd(&s_cur[eid], 1);
            int tok = i / top_k;
            int sl = i % top_k;
            sorted_tok_slot[pos] = (tok << 4) | sl;
            sorted_weights[pos] = topk_weights[i];
        }
    }
}

extern "C" void q4_moe_group_tokens_by_expert(
    const int32_t* topk_ids,
    const float* topk_weights,
    int32_t* exp_offsets,
    int32_t* sorted_tok_slot,
    float* sorted_weights,
    int32_t* worklist,
    int gpu_expert_limit,
    int n_experts,
    int top_k,
    int n_tokens,
    int include_shared,
    void* stream)
{
    moe_group_tokens_by_expert_kernel<<<1, 256, 0, (cudaStream_t)stream>>>(
        topk_ids, topk_weights, exp_offsets, sorted_tok_slot, sorted_weights, worklist,
        gpu_expert_limit, n_experts, top_k, n_tokens, include_shared);
}

// Worklist-Balanced + SMEM-Cached + 2x-Occupancy (<=64 regs!) NVFP4 MoE Gate+Up+SwiGLU + Q8_1 Quantization
// Handles BOTH routed experts (eid < gpu_expert_limit) AND optional shared expert (eid == gpu_expert_limit) in 1 launch!
__global__ void __launch_bounds__(512, 2) moe_gate_up_swiglu_nvfp4_grouped_kernel(
    const uint8_t* __restrict__ gate_qs,
    const uint8_t* __restrict__ gate_scales,
    const float* __restrict__ gate_tscales,
    const uint8_t* __restrict__ up_qs,
    const uint8_t* __restrict__ up_scales,
    const float* __restrict__ up_tscales,
    const uint8_t* __restrict__ sh_gate_qs,
    const uint8_t* __restrict__ sh_gate_scales,
    float sh_gate_ts,
    const uint8_t* __restrict__ sh_up_qs,
    const uint8_t* __restrict__ sh_up_scales,
    float sh_up_ts,
    const int8_t* __restrict__ x_qs,
    const float* __restrict__ x_ds,
    const int32_t* __restrict__ worklist,
    const int32_t* __restrict__ sorted_tok_slot,
    int8_t* __restrict__ inter_qs,
    float* __restrict__ inter_ds,
    int gpu_expert_limit,
    int hidden,
    int inter_local,
    int top_k,
    int n_slots)
{
    int cid = blockIdx.y;
    if (cid >= worklist[0]) return;
    uint32_t desc = (uint32_t)worklist[2 + cid];
    int eid    = (int)(desc >> 19);
    int p0     = (int)((desc >> 5) & 0x3FFFu);
    int n_tile = (int)(desc & 0x1Fu);
    bool is_sh = (eid == gpu_expert_limit);

    int blk = blockIdx.x; // 0 .. inter_local/32 - 1
    int lane = threadIdx.x; // 0..31
    int wid = threadIdx.y;  // 0..15
    int tid = wid * 32 + lane; // 0..511
    int hw = wid * 2 + (lane >> 4); // 0..31 -> 1 half-warp per row
    int hlane = lane & 15;          // 0..15 -> 512 weights per step
    int nb_h = hidden >> 5;

    constexpr int TILE = 8;
    __shared__ int s_tok[TILE];
    __shared__ int s_slot[TILE];
    __shared__ __align__(16) int8_t s_xq[TILE][512]; // 4 KB: ALL 8 tokens x 512B loaded in 1 uint2/thread!
    __shared__ float s_xd[TILE][16];                 // 512 B
    __shared__ float s_val[TILE][32];                // 1 KB

    if (tid < n_tile) {
        if (is_sh) {
            s_tok[tid] = p0 + tid;
            s_slot[tid] = top_k;
        } else {
            int packed = sorted_tok_slot[p0 + tid];
            s_tok[tid] = packed >> 4;
            s_slot[tid] = packed & 15;
        }
    }
    __syncthreads();

    float g_ts = is_sh ? (0.5f * sh_gate_ts) : (0.5f * gate_tscales[eid]);
    float u_ts = is_sh ? (0.5f * sh_up_ts)   : (0.5f * up_tscales[eid]);

    int row = blk * 32 + hw;
    int64_t row_idx = is_sh ? (int64_t)row : ((int64_t)eid * inter_local + row);
    const uint8_t* gq = (is_sh ? sh_gate_qs     : gate_qs)     + row_idx * (hidden >> 1);
    const uint8_t* gs = (is_sh ? sh_gate_scales : gate_scales) + row_idx * (hidden >> 4);
    const uint8_t* uq = (is_sh ? sh_up_qs       : up_qs)       + row_idx * (hidden >> 1);
    const uint8_t* us = (is_sh ? sh_up_scales   : up_scales)   + row_idx * (hidden >> 4);

    float acc_g[TILE];
    float acc_u[TILE];
    #pragma unroll
    for (int m = 0; m < TILE; ++m) {
        acc_g[m] = 0.0f;
        acc_u[m] = 0.0f;
    }

    int tm_load = tid >> 6;         // 0..7
    int off8_load = (tid & 63) << 3; // 0..504
    int dm_load = tid >> 4;         // 0..7 when tid < 128
    int sb_load = tid & 15;

    for (int k = 0; k < hidden; k += 512) {
        // Pre-issue DRAM weight loads simultaneously with cooperative SMEM activation fill!
        uint4 gw = reinterpret_cast<const uint4*>(gq + (k >> 1))[hlane];
        uint4 uw = reinterpret_cast<const uint4*>(uq + (k >> 1))[hlane];
        uint16_t gs2 = reinterpret_cast<const uint16_t*>(gs + (k >> 4))[hlane];
        uint16_t us2 = reinterpret_cast<const uint16_t*>(us + (k >> 4))[hlane];

        if (tm_load < n_tile) {
            *reinterpret_cast<uint2*>(&s_xq[tm_load][off8_load]) =
                *reinterpret_cast<const uint2*>(x_qs + (int64_t)s_tok[tm_load] * hidden + k + off8_load);
        }
        if (tid < (n_tile << 4)) {
            s_xd[dm_load][sb_load] = x_ds[(int64_t)s_tok[dm_load] * nb_h + (k >> 5) + sb_load];
        }
        __syncthreads();

        // Pass 1: Gate (sequential unpack halves live weight registers -> <=64 regs -> 2 blocks/SM!)
        {
            float2 gsf = fp8x2_e4m3_to_f32x2(gs2);
            int4 gw_lo = unpack16_e2m1_to_i8(gw.x, gw.y);
            int4 gw_hi = unpack16_e2m1_to_i8(gw.z, gw.w);
            #pragma unroll
            for (int m = 0; m < TILE; ++m) {
                if (m < n_tile) {
                    const int4* xp = reinterpret_cast<const int4*>(&s_xq[m][hlane << 5]);
                    float dx = s_xd[m][hlane];
                    acc_g[m] = fmaf(dx * g_ts, fmaf(gsf.x, (float)dp4a_i4(gw_lo, xp[0]), gsf.y * (float)dp4a_i4(gw_hi, xp[1])), acc_g[m]);
                }
            }
        }
        // Pass 2: Up (reuses unpack registers!)
        {
            float2 usf = fp8x2_e4m3_to_f32x2(us2);
            int4 uw_lo = unpack16_e2m1_to_i8(uw.x, uw.y);
            int4 uw_hi = unpack16_e2m1_to_i8(uw.z, uw.w);
            #pragma unroll
            for (int m = 0; m < TILE; ++m) {
                if (m < n_tile) {
                    const int4* xp = reinterpret_cast<const int4*>(&s_xq[m][hlane << 5]);
                    float dx = s_xd[m][hlane];
                    acc_u[m] = fmaf(dx * u_ts, fmaf(usf.x, (float)dp4a_i4(uw_lo, xp[0]), usf.y * (float)dp4a_i4(uw_hi, xp[1])), acc_u[m]);
                }
            }
        }
        if (k + 512 < hidden) __syncthreads();
    }

    #pragma unroll
    for (int m = 0; m < TILE; ++m) {
        if (m < n_tile) {
            float gv = half_warp_reduce_sum(acc_g[m]);
            float uv = half_warp_reduce_sum(acc_u[m]);
            if (hlane == 0) {
                s_val[m][hw] = silu_f(gv) * uv;
            }
        }
    }
    __syncthreads();

    if (wid < n_tile) {
        float v = s_val[wid][lane];
        float amax = warp_reduce_max(fabsf(v));
        float d = amax * (1.0f / 127.0f);
        float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int64_t slot_idx = (int64_t)s_tok[wid] * n_slots + s_slot[wid];
        inter_qs[slot_idx * inter_local + blk * 32 + lane] = (int8_t)max(-127, min(127, __float2int_rn(v * id)));
        if (lane == 0) {
            inter_ds[slot_idx * (inter_local >> 5) + blk] = d;
        }
    }
}

extern "C" void q4_moe_gate_up_swiglu_nvfp4_grouped(
    const uint8_t* gate_qs,
    const uint8_t* gate_scales,
    const float* gate_tscales,
    const uint8_t* up_qs,
    const uint8_t* up_scales,
    const float* up_tscales,
    const uint8_t* sh_gate_qs,
    const uint8_t* sh_gate_scales,
    float sh_gate_ts,
    const uint8_t* sh_up_qs,
    const uint8_t* sh_up_scales,
    float sh_up_ts,
    const int8_t* x_qs,
    const float* x_ds,
    const int32_t* worklist,
    const int32_t* sorted_tok_slot,
    int8_t* inter_qs,
    float* inter_ds,
    int gpu_expert_limit,
    int hidden,
    int inter_local,
    int top_k,
    int n_tokens,
    void* stream)
{
    int has_sh = (sh_gate_qs != nullptr) ? 1 : 0;
    int n_slots = top_k + has_sh;
    int max_chunks = gpu_expert_limit + (n_tokens * top_k) / 8 + (has_sh ? ((n_tokens + 7) / 8) : 0);
    dim3 block(32, 16);
    dim3 grid(inter_local / 32, max_chunks);
    moe_gate_up_swiglu_nvfp4_grouped_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        gate_qs, gate_scales, gate_tscales, up_qs, up_scales, up_tscales,
        sh_gate_qs, sh_gate_scales, sh_gate_ts, sh_up_qs, sh_up_scales, sh_up_ts,
        x_qs, x_ds, worklist, sorted_tok_slot, inter_qs, inter_ds,
        gpu_expert_limit, hidden, inter_local, top_k, n_slots);
}

// Fast Shared-Expert NVFP4 Down + Gate-Scale WRITE (initializes moe_out directly -> zero cuBLAS, zero atomics, zero memset!)
template <int LANES_PER_ROW>
__global__ void shexp_down_nvfp4_q8_grouped_kernel(
    const uint8_t* __restrict__ sh_down_qs,
    const uint8_t* __restrict__ sh_down_scales,
    float sh_down_ts,
    const float* __restrict__ shexp_gate_scalar,
    const int8_t* __restrict__ inter_qs,
    const float* __restrict__ inter_ds,
    float* __restrict__ moe_out,
    int hidden,
    int inter_local,
    int top_k,
    int n_slots,
    int n_tokens)
{
    int tok_base = blockIdx.y * 16;
    if (tok_base >= n_tokens) return;
    int tok_end = tok_base + 16;
    if (tok_end > n_tokens) tok_end = n_tokens;

    int lane = threadIdx.x;
    int wid = threadIdx.y;
    int tid = wid * 32 + lane;

    constexpr int ROWS_PER_WARP = 32 / LANES_PER_ROW;
    constexpr int FAST_K = LANES_PER_ROW * 32;
    constexpr int TILE = 8;

    int sub_id = lane / LANES_PER_ROW;
    int sub_lane = lane & (LANES_PER_ROW - 1);
    int row = (blockIdx.x * blockDim.y + wid) * ROWS_PER_WARP + sub_id;

    int q_stride = inter_local >> 1;
    int s_stride = inter_local >> 4;
    float hts = 0.5f * sh_down_ts;

    __shared__ float s_rw[TILE];
    __shared__ __align__(16) int8_t s_iq[TILE][FAST_K];
    __shared__ float s_id[TILE][LANES_PER_ROW];

    if (inter_local == FAST_K) {
        float s0 = 0.0f, s1 = 0.0f;
        int4 w_lo = make_int4(0, 0, 0, 0), w_hi = make_int4(0, 0, 0, 0);
        if (row < hidden) {
            const uint8_t* dq = sh_down_qs + (int64_t)row * q_stride;
            const uint8_t* ds = sh_down_scales + (int64_t)row * s_stride;
            uint4 w32 = reinterpret_cast<const uint4*>(dq)[sub_lane];
            uint16_t s2 = reinterpret_cast<const uint16_t*>(ds)[sub_lane];
            float2 sf = fp8x2_e4m3_to_f32x2(s2);
            s0 = sf.x * hts;
            s1 = sf.y * hts;
            w_lo = unpack16_e2m1_to_i8(w32.x, w32.y);
            w_hi = unpack16_e2m1_to_i8(w32.z, w32.w);
        }

        constexpr int V4_PER_TOK = FAST_K >> 4;
        int tm = tid / V4_PER_TOK;
        int off16 = (tid % V4_PER_TOK) << 4;
        int dm = tid / LANES_PER_ROW;
        int sb = tid % LANES_PER_ROW;

        for (int p0 = tok_base; p0 < tok_end; p0 += TILE) {
            int n_tile = tok_end - p0;
            if (n_tile > TILE) n_tile = TILE;
            if (tid < n_tile) {
                s_rw[tid] = shexp_gate_scalar[p0 + tid];
            }
            if (tm < n_tile) {
                int64_t slot_idx = (int64_t)(p0 + tm) * n_slots + top_k;
                *reinterpret_cast<uint4*>(&s_iq[tm][off16]) =
                    *reinterpret_cast<const uint4*>(inter_qs + slot_idx * FAST_K + off16);
            }
            if (tid < n_tile * LANES_PER_ROW) {
                int64_t slot_idx = (int64_t)(p0 + dm) * n_slots + top_k;
                s_id[dm][sb] = inter_ds[slot_idx * LANES_PER_ROW + sb];
            }
            __syncthreads();

            if (row < hidden) {
                #pragma unroll
                for (int m = 0; m < TILE; ++m) {
                    if (m < n_tile) {
                        const int4* xp = reinterpret_cast<const int4*>(&s_iq[m][sub_lane << 5]);
                        float dx = s_id[m][sub_lane];
                        float part = dx * fmaf(s0, (float)dp4a_i4(w_lo, xp[0]), s1 * (float)dp4a_i4(w_hi, xp[1]));
                        float total = (LANES_PER_ROW == 16)
                            ? half_warp_reduce_sum(part)
                            : quarter_warp_reduce_sum(part);
                        if (sub_lane == 0) {
                            moe_out[(int64_t)(p0 + m) * hidden + row] = total * s_rw[m];
                        }
                    }
                }
            }
            if (p0 + TILE < tok_end) __syncthreads();
        }
    } else {
        if (row >= hidden) return;
        int nb = inter_local >> 5;
        const uint8_t* dq = sh_down_qs + (int64_t)row * q_stride;
        const uint8_t* ds = sh_down_scales + (int64_t)row * s_stride;
        for (int tok = tok_base; tok < tok_end; ++tok) {
            int64_t slot_idx = (int64_t)tok * n_slots + top_k;
            float acc = 0.0f;
            for (int k = 0; k < inter_local; k += FAST_K) {
                uint4 w32 = reinterpret_cast<const uint4*>(dq + (k >> 1))[sub_lane];
                uint16_t s2 = reinterpret_cast<const uint16_t*>(ds + (k >> 4))[sub_lane];
                float2 sf = fp8x2_e4m3_to_f32x2(s2);
                int4 w_lo = unpack16_e2m1_to_i8(w32.x, w32.y);
                int4 w_hi = unpack16_e2m1_to_i8(w32.z, w32.w);
                const int4* xp = reinterpret_cast<const int4*>(inter_qs + slot_idx * inter_local + k + (sub_lane << 5));
                float dx = inter_ds[slot_idx * nb + (k >> 5) + sub_lane];
                acc = fmaf(dx * hts, fmaf(sf.x, (float)dp4a_i4(w_lo, xp[0]), sf.y * (float)dp4a_i4(w_hi, xp[1])), acc);
            }
            float total = (LANES_PER_ROW == 16) ? half_warp_reduce_sum(acc) : quarter_warp_reduce_sum(acc);
            if (sub_lane == 0) {
                moe_out[(int64_t)tok * hidden + row] = total * shexp_gate_scalar[tok];
            }
        }
    }
}

extern "C" void q4_shexp_down_nvfp4_q8_grouped(
    const uint8_t* sh_down_qs,
    const uint8_t* sh_down_scales,
    float sh_down_ts,
    const float* shexp_gate_scalar,
    const int8_t* inter_qs,
    const float* inter_ds,
    float* moe_out,
    int hidden,
    int inter_local,
    int top_k,
    int n_slots,
    int n_tokens,
    void* stream)
{
    cudaStream_t s = (cudaStream_t)stream;
    int ty = (n_tokens + 15) / 16;
    if (inter_local % 512 == 0) {
        dim3 block(32, 8);
        dim3 grid((hidden + 15) / 16, ty);
        shexp_down_nvfp4_q8_grouped_kernel<16><<<grid, block, 0, s>>>(
            sh_down_qs, sh_down_scales, sh_down_ts, shexp_gate_scalar,
            inter_qs, inter_ds, moe_out, hidden, inter_local, top_k, n_slots, n_tokens);
    } else {
        dim3 block(32, 4);
        dim3 grid((hidden + 15) / 16, ty);
        shexp_down_nvfp4_q8_grouped_kernel<8><<<grid, block, 0, s>>>(
            sh_down_qs, sh_down_scales, sh_down_ts, shexp_gate_scalar,
            inter_qs, inter_ds, moe_out, hidden, inter_local, top_k, n_slots, n_tokens);
    }
}

// Worklist-Balanced + SMEM-Cached NVFP4 MoE Down + Weighted atomicAdd (zero hot-expert tail stall, 16 rows/CTA!)
template <int LANES_PER_ROW>
__global__ void moe_down_nvfp4_grouped_add_kernel(
    const uint8_t* __restrict__ down_qs,
    const uint8_t* __restrict__ down_scales,
    const float* __restrict__ down_tscales,
    const int8_t* __restrict__ inter_qs,
    const float* __restrict__ inter_ds,
    const int32_t* __restrict__ worklist,
    const int32_t* __restrict__ sorted_tok_slot,
    const float* __restrict__ sorted_weights,
    float* __restrict__ moe_out,
    int hidden,
    int inter_local,
    int n_slots)
{
    int cid = blockIdx.y;
    if (cid >= worklist[1]) return;
    uint32_t desc = (uint32_t)worklist[2 + cid];
    int eid    = (int)(desc >> 19);
    int p0     = (int)((desc >> 5) & 0x3FFFu);
    int n_tile = (int)(desc & 0x1Fu);

    int lane = threadIdx.x;
    int wid = threadIdx.y;
    int tid = wid * 32 + lane;

    constexpr int ROWS_PER_WARP = 32 / LANES_PER_ROW;
    constexpr int FAST_K = LANES_PER_ROW * 32; // 512 (1 GPU) or 256 (2 GPUs)
    constexpr int TILE = 8;

    int sub_id = lane / LANES_PER_ROW;
    int sub_lane = lane & (LANES_PER_ROW - 1);
    int row = (blockIdx.x * blockDim.y + wid) * ROWS_PER_WARP + sub_id;

    int nb = inter_local >> 5;
    int q_stride = inter_local >> 1;
    int s_stride = inter_local >> 4;
    float hts = 0.5f * down_tscales[eid];

    __shared__ int s_tok[TILE];
    __shared__ int s_slot[TILE];
    __shared__ float s_rw[TILE];
    __shared__ __align__(16) int8_t s_iq[TILE][FAST_K];
    __shared__ float s_id[TILE][LANES_PER_ROW];

    if (tid < n_tile) {
        int packed = sorted_tok_slot[p0 + tid];
        s_tok[tid] = packed >> 4;
        s_slot[tid] = packed & 15;
        s_rw[tid] = sorted_weights[p0 + tid];
    }
    __syncthreads();

    if (inter_local == FAST_K) {
        // Pre-issue DRAM weight load simultaneously with 1-instruction uint4 SMEM fill!
        uint4 w32 = make_uint4(0, 0, 0, 0);
        uint16_t s2 = 0;
        if (row < hidden) {
            const uint8_t* dq = down_qs + ((int64_t)eid * hidden + row) * q_stride;
            const uint8_t* ds = down_scales + ((int64_t)eid * hidden + row) * s_stride;
            w32 = reinterpret_cast<const uint4*>(dq)[sub_lane];
            s2  = reinterpret_cast<const uint16_t*>(ds)[sub_lane];
        }

        constexpr int V4_PER_TOK = FAST_K >> 4; // 32 (1 GPU) or 16 (2 GPUs)
        int tm = tid / V4_PER_TOK;
        int off16 = (tid % V4_PER_TOK) << 4;
        if (tm < n_tile) {
            int64_t slot_idx = (int64_t)s_tok[tm] * n_slots + s_slot[tm];
            *reinterpret_cast<uint4*>(&s_iq[tm][off16]) =
                *reinterpret_cast<const uint4*>(inter_qs + slot_idx * FAST_K + off16);
        }
        if (tid < n_tile * LANES_PER_ROW) {
            int dm = tid / LANES_PER_ROW;
            int sb = tid % LANES_PER_ROW;
            int64_t slot_idx = (int64_t)s_tok[dm] * n_slots + s_slot[dm];
            s_id[dm][sb] = inter_ds[slot_idx * LANES_PER_ROW + sb];
        }
        __syncthreads();

        if (row >= hidden) return;

        float2 sf = fp8x2_e4m3_to_f32x2(s2);
        float s0 = sf.x * hts;
        float s1 = sf.y * hts;
        int4 w_lo = unpack16_e2m1_to_i8(w32.x, w32.y);
        int4 w_hi = unpack16_e2m1_to_i8(w32.z, w32.w);

        #pragma unroll
        for (int m = 0; m < TILE; ++m) {
            if (m < n_tile) {
                const int4* xp = reinterpret_cast<const int4*>(&s_iq[m][sub_lane << 5]);
                float dx = s_id[m][sub_lane];
                float part = dx * fmaf(s0, (float)dp4a_i4(w_lo, xp[0]), s1 * (float)dp4a_i4(w_hi, xp[1]));
                float total = (LANES_PER_ROW == 16)
                    ? half_warp_reduce_sum(part)
                    : quarter_warp_reduce_sum(part);
                if (sub_lane == 0) {
                    atomicAdd(&moe_out[(int64_t)s_tok[m] * hidden + row], total * s_rw[m]);
                }
            }
        }
    } else {
        if (row >= hidden) return;
        const uint8_t* dq = down_qs + ((int64_t)eid * hidden + row) * q_stride;
        const uint8_t* ds = down_scales + ((int64_t)eid * hidden + row) * s_stride;

        float acc[TILE];
        #pragma unroll
        for (int m = 0; m < TILE; ++m) acc[m] = 0.0f;

        for (int k = 0; k < inter_local; k += FAST_K) {
            uint4 w32 = reinterpret_cast<const uint4*>(dq + (k >> 1))[sub_lane];
            uint16_t s2 = reinterpret_cast<const uint16_t*>(ds + (k >> 4))[sub_lane];
            float2 sf = fp8x2_e4m3_to_f32x2(s2);
            float s0 = sf.x * hts;
            float s1 = sf.y * hts;
            int4 w_lo = unpack16_e2m1_to_i8(w32.x, w32.y);
            int4 w_hi = unpack16_e2m1_to_i8(w32.z, w32.w);
            int b = (k >> 5) + sub_lane;

            #pragma unroll
            for (int m = 0; m < TILE; ++m) {
                if (m < n_tile) {
                    int64_t slot_idx = (int64_t)s_tok[m] * n_slots + s_slot[m];
                    const int4* xp = reinterpret_cast<const int4*>(inter_qs + slot_idx * inter_local + k + (sub_lane << 5));
                    float dx = inter_ds[slot_idx * nb + b];
                    acc[m] = fmaf(dx, fmaf(s0, (float)dp4a_i4(w_lo, xp[0]), s1 * (float)dp4a_i4(w_hi, xp[1])), acc[m]);
                }
            }
        }

        #pragma unroll
        for (int m = 0; m < TILE; ++m) {
            if (m < n_tile) {
                float total = (LANES_PER_ROW == 16)
                    ? half_warp_reduce_sum(acc[m])
                    : quarter_warp_reduce_sum(acc[m]);
                if (sub_lane == 0) {
                    atomicAdd(&moe_out[(int64_t)s_tok[m] * hidden + row], total * s_rw[m]);
                }
            }
        }
    }
}

extern "C" void q4_moe_down_nvfp4_grouped_add(
    const uint8_t* down_qs,
    const uint8_t* down_scales,
    const float* down_tscales,
    const int8_t* inter_qs,
    const float* inter_ds,
    const int32_t* worklist,
    const int32_t* sorted_tok_slot,
    const float* sorted_weights,
    float* moe_out,
    int gpu_expert_limit,
    int hidden,
    int inter_local,
    int top_k,
    int n_slots,
    int n_tokens,
    void* stream)
{
    cudaStream_t s = (cudaStream_t)stream;
    int max_routed_chunks = gpu_expert_limit + (n_tokens * top_k) / 8;
    if (inter_local % 512 == 0) {
        dim3 block(32, 8);
        dim3 grid((hidden + 15) / 16, max_routed_chunks);
        moe_down_nvfp4_grouped_add_kernel<16><<<grid, block, 0, s>>>(
            down_qs, down_scales, down_tscales, inter_qs, inter_ds,
            worklist, sorted_tok_slot, sorted_weights, moe_out,
            hidden, inter_local, n_slots);
    } else {
        dim3 block(32, 4);
        dim3 grid((hidden + 15) / 16, max_routed_chunks);
        moe_down_nvfp4_grouped_add_kernel<8><<<grid, block, 0, s>>>(
            down_qs, down_scales, down_tscales, inter_qs, inter_ds,
            worklist, sorted_tok_slot, sorted_weights, moe_out,
            hidden, inter_local, n_slots);
    }
}
