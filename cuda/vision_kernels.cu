#include "api.h"
#include "common.cuh"

// ---- Standard LayerNorm for ViT: [N, D] (D = 1152) ----
__global__ void vit_layernorm_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ y,
    int d_dim,
    float eps)
{
    int row = blockIdx.x;
    int tid = threadIdx.x; // 256 threads
    int lane = tid & 31;
    int wid = tid >> 5;

    const float* xr = x + (int64_t)row * d_dim;
    float* yr = y + (int64_t)row * d_dim;

    float sum = 0.0f;
    for (int i = tid; i < d_dim; i += blockDim.x) {
        sum += xr[i];
    }
    sum = warp_reduce_sum(sum);
    __shared__ float sm[8];
    if (lane == 0) sm[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) sm[0] = v / (float)d_dim;
    }
    __syncthreads();
    float mean = sm[0];

    float var = 0.0f;
    for (int i = tid; i < d_dim; i += blockDim.x) {
        float diff = xr[i] - mean;
        var += diff * diff;
    }
    var = warp_reduce_sum(var);
    if (lane == 0) sm[wid] = var;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) sm[0] = rsqrtf(v / (float)d_dim + eps);
    }
    __syncthreads();
    float inv_std = sm[0];

    for (int i = tid; i < d_dim; i += blockDim.x) {
        yr[i] = (xr[i] - mean) * inv_std * w[i] + b[i];
    }
}

extern "C" void q4_vit_layernorm_f32(
    const float* x,
    const float* w,
    const float* b,
    float* y,
    int n_rows,
    int d_dim,
    float eps,
    void* stream)
{
    vit_layernorm_f32_kernel<<<n_rows, 256, 0, (cudaStream_t)stream>>>(x, w, b, y, d_dim, eps);
}

// ---- Row-wise Bias Add (and optional Residual Add) ----
__global__ void vit_add_bias_f32_kernel(
    float* __restrict__ x,
    const float* __restrict__ b,
    int d_dim)
{
    int row = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < d_dim) {
        x[(int64_t)row * d_dim + col] += b[col];
    }
}

extern "C" void q4_vit_add_bias_f32(
    float* x,
    const float* b,
    int n_rows,
    int d_dim,
    void* stream)
{
    dim3 block(256);
    dim3 grid((d_dim + 255) / 256, n_rows);
    vit_add_bias_f32_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(x, b, d_dim);
}

__global__ void vit_add_bias_residual_f32_kernel(
    float* __restrict__ dst_residual,
    const float* __restrict__ src,
    const float* __restrict__ b,
    int d_dim)
{
    int row = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < d_dim) {
        int64_t off = (int64_t)row * d_dim + col;
        dst_residual[off] += src[off] + b[col];
    }
}

extern "C" void q4_vit_add_bias_residual_f32(
    float* dst_residual,
    const float* src,
    const float* b,
    int n_rows,
    int d_dim,
    void* stream)
{
    dim3 block(256);
    dim3 grid((d_dim + 255) / 256, n_rows);
    vit_add_bias_residual_f32_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(dst_residual, src, b, d_dim);
}

// ---- Exact ggml_gelu (tanh approximation) in-place ----
__global__ void vit_gelu_f32_kernel(float* __restrict__ x, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        constexpr float SQRT_2_OVER_PI = 0.7978845608028654f;
        constexpr float COEF = 0.044715f;
        float inner = SQRT_2_OVER_PI * (v + COEF * v * v * v);
        x[i] = 0.5f * v * (1.0f + tanhf(inner));
    }
}

extern "C" void q4_vit_gelu_f32(float* x, int64_t n, void* stream) {
    int threads = 256;
    int blocks = (int)((n + threads - 1) / threads);
    vit_gelu_f32_kernel<<<blocks, threads, 0, (cudaStream_t)stream>>>(x, n);
}

// ---- Qwen3-VL 2D Vision RoPE on Q & K inside packed [N, 3 * n_embd] ----
// Exact match to llama.cpp GGML_ROPE_TYPE_VISION:
// d_head=72, n_dims=36, sections=[18, 18], theta=10000.0
// j in 0..17 -> pos_y[tok], freq = 10000^(-2*j/36)
// j in 18..35 -> pos_x[tok], freq = 10000^(-2*(j-18)/36)
// rotates pair (j, j + 36)
__global__ void vit_rope_2d_qkv_kernel(
    float* __restrict__ qkv,
    const int32_t* __restrict__ pos_y,
    const int32_t* __restrict__ pos_x,
    int n_pos,
    int n_heads,
    int d_head,
    float rope_theta)
{
    int tok = blockIdx.y;
    int h = blockIdx.x;
    int j = threadIdx.x; // 0..(d_head/2 - 1), e.g., 0..35
    int half = d_head >> 1; // 36
    int qtr = half >> 1;    // 18
    if (j >= half) return;

    int p_val = (j < qtr) ? pos_y[tok] : pos_x[tok];
    int sec_idx = (j < qtr) ? j : (j - qtr);
    float theta = (float)p_val * powf(rope_theta, -2.0f * (float)sec_idx / (float)half);
    float s, c;
    __sincosf(theta, &s, &c);

    int n_embd = n_heads * d_head;
    int64_t q_base = (int64_t)tok * (3 * n_embd) + h * d_head;
    int64_t k_base = q_base + n_embd;

    float q0 = qkv[q_base + j];
    float q1 = qkv[q_base + j + half];
    qkv[q_base + j]        = q0 * c - q1 * s;
    qkv[q_base + j + half] = q0 * s + q1 * c;

    float k0 = qkv[k_base + j];
    float k1 = qkv[k_base + j + half];
    qkv[k_base + j]        = k0 * c - k1 * s;
    qkv[k_base + j + half] = k0 * s + k1 * c;
}

extern "C" void q4_vit_rope_2d_qkv(
    float* qkv,
    const int32_t* pos_y,
    const int32_t* pos_x,
    int n_pos,
    int n_heads,
    int d_head,
    float rope_theta,
    void* stream)
{
    dim3 grid(n_heads, n_pos);
    int half = d_head / 2;
    vit_rope_2d_qkv_kernel<<<grid, half, 0, (cudaStream_t)stream>>>(
        qkv, pos_y, pos_x, n_pos, n_heads, d_head, rope_theta);
}

// ---- Full Bidirectional ViT FlashAttention for d_head=72 (n_heads=16) ----
// Input: qkv [N, 3 * 1152] (Q at +0, K at +1152, V at +2304)
// Output: out [N, 1152]
// Grid(n_heads, n_pos), Block(32, 4) = 4 warps cooperating over all K positions 0..n_pos
__global__ void vit_flash_attn_d72_kernel(
    const float* __restrict__ qkv,
    float* __restrict__ out,
    int n_pos,
    int n_heads,
    int d_head)
{
    constexpr int N_WARPS = 4;
    int h = blockIdx.x;
    int q_tok = blockIdx.y;
    int lane = threadIdx.x; // 0..31
    int wid = threadIdx.y;  // 0..3

    int n_embd = n_heads * d_head;
    int stride = 3 * n_embd;
    float scale = rsqrtf((float)d_head);

    const float* q_ptr = qkv + (int64_t)q_tok * stride + h * d_head;
    // Each lane covers up to 3 dims: d0=lane, d1=lane+32, d2=lane+64 (< d_head=72)
    int d0 = lane;
    int d1 = lane + 32;
    int d2 = lane + 64;
    float q0 = (d0 < d_head) ? q_ptr[d0] : 0.0f;
    float q1 = (d1 < d_head) ? q_ptr[d1] : 0.0f;
    float q2 = (d2 < d_head) ? q_ptr[d2] : 0.0f;

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f;
    float m_val = -1e30f;
    float l_val = 0.0f;

    for (int k_tok = wid; k_tok < n_pos; k_tok += N_WARPS) {
        const float* k_ptr = qkv + (int64_t)k_tok * stride + n_embd + h * d_head;
        const float* v_ptr = k_ptr + n_embd;

        float dot = 0.0f;
        if (d0 < d_head) dot = fmaf(q0, k_ptr[d0], dot);
        if (d1 < d_head) dot = fmaf(q1, k_ptr[d1], dot);
        if (d2 < d_head) dot = fmaf(q2, k_ptr[d2], dot);
        float score = warp_reduce_sum(dot) * scale;

        float m_new = fmaxf(m_val, score);
        float alpha = expf(m_val - m_new);
        float pw = expf(score - m_new);
        l_val = l_val * alpha + pw;
        if (d0 < d_head) o0 = fmaf(pw, v_ptr[d0], o0 * alpha);
        if (d1 < d_head) o1 = fmaf(pw, v_ptr[d1], o1 * alpha);
        if (d2 < d_head) o2 = fmaf(pw, v_ptr[d2], o2 * alpha);
        m_val = m_new;
    }

    __shared__ float sm_m[N_WARPS];
    __shared__ float sm_l[N_WARPS];
    __shared__ float sm_o[N_WARPS][96];

    if (lane == 0) {
        sm_m[wid] = m_val;
        sm_l[wid] = l_val;
    }
    if (d0 < d_head) sm_o[wid][d0] = o0;
    if (d1 < d_head) sm_o[wid][d1] = o1;
    if (d2 < d_head) sm_o[wid][d2] = o2;
    __syncthreads();

    int tid = wid * 32 + lane;
    if (tid < d_head) {
        float gm = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
        float tl = 0.0f;
        float to = 0.0f;
        #pragma unroll
        for (int w = 0; w < N_WARPS; ++w) {
            if (sm_l[w] > 0.0f) {
                float f = expf(sm_m[w] - gm);
                tl += sm_l[w] * f;
                to = fmaf(sm_o[w][tid], f, to);
            }
        }
        out[(int64_t)q_tok * n_embd + h * d_head + tid] = (tl > 0.0f) ? (to / tl) : 0.0f;
    }
}

extern "C" void q4_vit_flash_attn_d72(
    const float* qkv,
    float* out,
    int n_pos,
    int n_heads,
    int d_head,
    void* stream)
{
    dim3 block(32, 4);
    dim3 grid(n_heads, n_pos);
    vit_flash_attn_d72_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        qkv, out, n_pos, n_heads, d_head);
}

// ---- Override specific visual token rows inside LLM res_hc [T, hc_mult, n_embd] ----
// emb_override: [T, n_embd], mask[t] != 0 means replace token t across all hc_mult streams
__global__ void embed_override_hc_f32_kernel(
    float* __restrict__ out_res_hc,
    const float* __restrict__ emb_override,
    const int32_t* __restrict__ mask,
    int n_embd,
    int hc_mult)
{
    int tok = blockIdx.y;
    if (mask[tok] == 0) return;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= n_embd) return;
    float v = emb_override[(int64_t)tok * n_embd + d];
    for (int c = 0; c < hc_mult; ++c) {
        out_res_hc[((int64_t)tok * hc_mult + c) * n_embd + d] = v;
    }
}

extern "C" void q4_embed_override_hc_f32(
    float* out_res_hc,
    const float* emb_override,
    const int32_t* mask,
    int n_embd,
    int hc_mult,
    int n_tokens,
    void* stream)
{
    dim3 block(256);
    dim3 grid((n_embd + 255) / 256, n_tokens);
    embed_override_hc_f32_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        out_res_hc, emb_override, mask, n_embd, hc_mult);
}
