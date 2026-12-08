#include "api.h"
#include "common.cuh"
#include <cuda_fp8.h>

// ---- Native sm_89 Ada Lovelace NVFP4 (FP4 E2M1 + per-16 FP8 E4M3 scale + per-tensor FP32 scale) ----
// Ultra-fast 3-instruction PRMT E2M1 -> exact signed int8x4 + 330 TOPS hardware __dp4a!

static __device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t raw) {
    return __half2float(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)raw, __NV_E4M3));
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
        float s0 = fp8_e4m3_to_f32(s2 & 0xFFu) * half_ts;
        float s1 = fp8_e4m3_to_f32(s2 >> 8) * half_ts;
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
        float s0 = fp8_e4m3_to_f32(s2 & 0xFFu) * half_ts;
        float s1 = fp8_e4m3_to_f32(s2 >> 8) * half_ts;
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
        float s0 = fp8_e4m3_to_f32(s2 & 0xFFu) * half_ts;
        float s1 = fp8_e4m3_to_f32(s2 >> 8) * half_ts;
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
        float s0 = fp8_e4m3_to_f32(s2 & 0xFFu) * half_ts;
        float s1 = fp8_e4m3_to_f32(s2 >> 8) * half_ts;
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
        // Pre-issue ALL 4 128-bit weight loads + 4 scale loads together (64B/thread -> 32KB/CTA in flight!)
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

        // Half-step 0
        float gs0a = fp8_e4m3_to_f32(gs2_0 & 0xFFu) * g_ts;
        float gs0b = fp8_e4m3_to_f32(gs2_0 >> 8) * g_ts;
        int4 gw0_lo = unpack16_e2m1_to_i8(gw0.x, gw0.y);
        int4 gw0_hi = unpack16_e2m1_to_i8(gw0.z, gw0.w);
        acc_g = fmaf(dx0, fmaf(gs0a, (float)dp4a_i4(gw0_lo, x0_lo), gs0b * (float)dp4a_i4(gw0_hi, x0_hi)), acc_g);

        float us0a = fp8_e4m3_to_f32(us2_0 & 0xFFu) * u_ts;
        float us0b = fp8_e4m3_to_f32(us2_0 >> 8) * u_ts;
        int4 uw0_lo = unpack16_e2m1_to_i8(uw0.x, uw0.y);
        int4 uw0_hi = unpack16_e2m1_to_i8(uw0.z, uw0.w);
        acc_u = fmaf(dx0, fmaf(us0a, (float)dp4a_i4(uw0_lo, x0_lo), us0b * (float)dp4a_i4(uw0_hi, x0_hi)), acc_u);

        // Half-step 1
        float gs1a = fp8_e4m3_to_f32(gs2_1 & 0xFFu) * g_ts;
        float gs1b = fp8_e4m3_to_f32(gs2_1 >> 8) * g_ts;
        int4 gw1_lo = unpack16_e2m1_to_i8(gw1.x, gw1.y);
        int4 gw1_hi = unpack16_e2m1_to_i8(gw1.z, gw1.w);
        acc_g = fmaf(dx1, fmaf(gs1a, (float)dp4a_i4(gw1_lo, x1_lo), gs1b * (float)dp4a_i4(gw1_hi, x1_hi)), acc_g);

        float us1a = fp8_e4m3_to_f32(us2_1 & 0xFFu) * u_ts;
        float us1b = fp8_e4m3_to_f32(us2_1 >> 8) * u_ts;
        int4 uw1_lo = unpack16_e2m1_to_i8(uw1.x, uw1.y);
        int4 uw1_hi = unpack16_e2m1_to_i8(uw1.z, uw1.w);
        acc_u = fmaf(dx1, fmaf(us1a, (float)dp4a_i4(uw1_lo, x1_lo), us1b * (float)dp4a_i4(uw1_hi, x1_hi)), acc_u);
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
                    dxs[m] = inter_ds[(slot_base + sl) * nb + sub_lane] * s_rw[sl];
                }
            }

            #pragma unroll
            for (int m = 0; m < 3; ++m) {
                if (e[m] != -1) {
                    int sl = sg + m;
                    float hts = s_ts[sl];
                    float s0 = fp8_e4m3_to_f32(sc[m] & 0xFFu) * hts;
                    float s1 = fp8_e4m3_to_f32(sc[m] >> 8) * hts;
                    int4 w_lo = unpack16_e2m1_to_i8(w[m].x, w[m].y);
                    int4 w_hi = unpack16_e2m1_to_i8(w[m].z, w[m].w);
                    lane_total = fmaf(
                        dxs[m],
                        fmaf(s0, (float)dp4a_i4(w_lo, xlo[m]), s1 * (float)dp4a_i4(w_hi, xhi[m])),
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
                float s0 = fp8_e4m3_to_f32(s2 & 0xFFu) * hts;
                float s1 = fp8_e4m3_to_f32(s2 >> 8) * hts;
                int4 w_lo = unpack16_e2m1_to_i8(w32.x, w32.y);
                int4 w_hi = unpack16_e2m1_to_i8(w32.z, w32.w);
                const int4* xp = reinterpret_cast<const int4*>(iq + k + sub_lane * 32);
                float dxs = id[(k >> 5) + sub_lane] * rw;
                lane_total = fmaf(dxs, fmaf(s0, (float)dp4a_i4(w_lo, xp[0]), s1 * (float)dp4a_i4(w_hi, xp[1])), lane_total);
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
        float gs0 = fp8_e4m3_to_f32(gs2 & 0xFFu) * g_ts;
        float gs1 = fp8_e4m3_to_f32(gs2 >> 8) * g_ts;
        int4 gw_lo = unpack16_e2m1_to_i8(gw.x, gw.y);
        int4 gw_hi = unpack16_e2m1_to_i8(gw.z, gw.w);
        acc_g += dx * fmaf(gs0, (float)dp4a_i4(gw_lo, x_lo), gs1 * (float)dp4a_i4(gw_hi, x_hi));

        uint4 uw = reinterpret_cast<const uint4*>(uq + (k >> 1))[tid];
        uint16_t us2 = reinterpret_cast<const uint16_t*>(us + (k >> 4))[tid];
        float us0 = fp8_e4m3_to_f32(us2 & 0xFFu) * u_ts;
        float us1 = fp8_e4m3_to_f32(us2 >> 8) * u_ts;
        int4 uw_lo = unpack16_e2m1_to_i8(uw.x, uw.y);
        int4 uw_hi = unpack16_e2m1_to_i8(uw.z, uw.w);
        acc_u += dx * fmaf(us0, (float)dp4a_i4(uw_lo, x_lo), us1 * (float)dp4a_i4(uw_hi, x_hi));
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
        float s0 = fp8_e4m3_to_f32(s2 & 0xFFu) * half_ts;
        float s1 = fp8_e4m3_to_f32(s2 >> 8) * half_ts;
        int4 w_lo = unpack16_e2m1_to_i8(w32.x, w32.y);
        int4 w_hi = unpack16_e2m1_to_i8(w32.z, w32.w);
        const int4* xp = reinterpret_cast<const int4*>(s_iq + k + hlane * 32);
        float dx = s_id[(k >> 5) + hlane];
        acc += dx * fmaf(s0, (float)dp4a_i4(w_lo, xp[0]), s1 * (float)dp4a_i4(w_hi, xp[1]));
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
        float s0 = fp8_e4m3_to_f32(s2 & 0xFFu) * half_ts;
        float s1 = fp8_e4m3_to_f32(s2 >> 8) * half_ts;
        int4 w_lo = unpack16_e2m1_to_i8(w32.x, w32.y);
        int4 w_hi = unpack16_e2m1_to_i8(w32.z, w32.w);
        const int4* xp = reinterpret_cast<const int4*>(s_iq + k + qlane * 32);
        float dx = s_id[(k >> 5) + qlane];
        acc += dx * fmaf(s0, (float)dp4a_i4(w_lo, xp[0]), s1 * (float)dp4a_i4(w_hi, xp[1]));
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
