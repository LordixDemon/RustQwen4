#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

#define WARP_SIZE 32

// Raw GGML Q8_0 block (34 bytes on disk / CPU)
#ifdef _MSC_VER
#pragma pack(push, 1)
struct block_q8_0_raw {
    uint16_t d_bits; // IEEE fp16
    int8_t qs[32];
};
#pragma pack(pop)
#else
struct __attribute__((packed)) block_q8_0_raw {
    uint16_t d_bits; // IEEE fp16
    int8_t qs[32];
};
#endif

static_assert(sizeof(block_q8_0_raw) == 34, "block_q8_0_raw must be 34 bytes");

// SOA Q8_0 matrix on GPU: 100% 16-byte aligned qs + contiguous fp16 scales
// Matrix logical shape: [N_rows, K_cols] (GGML ne[0] = K_cols, ne[1] = N_rows)
struct Q8SoaPtr {
    const int8_t* qs;  // [N_rows * K_cols]
    const half*   ds;  // [N_rows * (K_cols / 32)]
};

// Quantized activation vector for __dp4a GEMV/GEMM
// For token t, block b: x_q[t * K + 32*b .. +31], x_d[t * (K/32) + b]
struct Q8ActPtr {
    int8_t* qs;
    float*  ds;
};

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float half_warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float quarter_warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    return v;
}

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_f(float x) {
    // numerically stable softplus: log(1 + exp(x))
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ int dp4a_i4(int4 a, int4 b) {
    int s = 0;
    s = __dp4a(a.x, b.x, s);
    s = __dp4a(a.y, b.y, s);
    s = __dp4a(a.z, b.z, s);
    s = __dp4a(a.w, b.w, s);
    return s;
}
