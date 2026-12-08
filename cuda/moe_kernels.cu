#include "api.h"
#include "common.cuh"

// Fused 2-warp register-resident MoE Router Top-K + Shared-Expert Gate!
// Warp 0: Softmax -> Top-K -> Renorm across up to 256 experts in registers (ZERO __syncthreads!)
// Warp 1: sigmoid(dot(cur_x, shexp_gate_w)) in parallel for FREE!
__global__ void moe_router_topk_and_shexp_gate_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ cur_x,
    const float* __restrict__ shexp_gate_w,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    float* __restrict__ shexp_gate_out,
    int n_experts,
    int top_k,
    int hidden)
{
    int tok = blockIdx.x;
    int tid = threadIdx.x; // 64 threads = 2 warps
    int lane = tid & 31;
    int wid = tid >> 5;

    if (wid == 0) {
        const float* lt = logits + (int64_t)tok * n_experts;
        float v[8];
        float lmax = -1e30f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int idx = lane + i * 32;
            float x = (idx < n_experts) ? lt[idx] : -1e30f;
            v[i] = x;
            lmax = fmaxf(lmax, x);
        }
        float max_logit = warp_reduce_max(lmax);

        float sum_e = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int idx = lane + i * 32;
            float e = (idx < n_experts) ? __expf(v[i] - max_logit) : 0.0f;
            v[i] = e;
            sum_e += e;
        }
        float inv_s = 1.0f / warp_reduce_sum(sum_e);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] = ((lane + i * 32) < n_experts) ? (v[i] * inv_s) : -1e30f;
        }

        int32_t my_id = 0;
        float my_w = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            float bv = -1e30f;
            int32_t bi = 999999;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int idx = lane + i * 32;
                if (v[i] > bv || (v[i] == bv && idx < bi)) {
                    bv = v[i];
                    bi = idx;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == k) {
                my_id = bi;
                my_w = bv;
            }
            if ((bi & 31) == lane) {
                int slot_i = bi >> 5;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (i == slot_i) v[i] = -1e30f;
                }
            }
        }

        float wsum = warp_reduce_sum((lane < top_k) ? my_w : 0.0f);
        float inv_w = (wsum > 0.0f) ? (1.0f / wsum) : 1.0f;
        if (lane < top_k) {
            topk_ids[(int64_t)tok * top_k + lane] = my_id;
            topk_weights[(int64_t)tok * top_k + lane] = my_w * inv_w;
        }
    } else if (shexp_gate_w != nullptr && shexp_gate_out != nullptr) {
        const float4* x4 = reinterpret_cast<const float4*>(cur_x + (int64_t)tok * hidden);
        const float4* w4 = reinterpret_cast<const float4*>(shexp_gate_w);
        int h4 = hidden >> 2;
        float dot = 0.0f;
        for (int i = lane; i < h4; i += 32) {
            float4 a = x4[i];
            float4 b = w4[i];
            dot = fmaf(a.x, b.x, dot);
            dot = fmaf(a.y, b.y, dot);
            dot = fmaf(a.z, b.z, dot);
            dot = fmaf(a.w, b.w, dot);
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0) {
            shexp_gate_out[tok] = sigmoid_f(dot);
        }
    }
}

extern "C" void q4_moe_router_topk_and_shexp_gate(
    const float* logits,
    const float* cur_x,
    const float* shexp_gate_w,
    int32_t* topk_ids,
    float* topk_weights,
    float* shexp_gate_out,
    int n_experts,
    int top_k,
    int hidden,
    int n_tokens,
    void* stream)
{
    moe_router_topk_and_shexp_gate_kernel<<<n_tokens, 64, 0, (cudaStream_t)stream>>>(
        logits, cur_x, shexp_gate_w, topk_ids, topk_weights, shexp_gate_out,
        n_experts, top_k, hidden);
}

__global__ void moe_gate_up_swiglu_q8_0_kernel(
    const int8_t* __restrict__ gate_qs,
    const uint16_t* __restrict__ gate_ds,
    const int8_t* __restrict__ up_qs,
    const uint16_t* __restrict__ up_ds,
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
    if (eid < 0 || eid >= gpu_expert_limit) return;

    int lane = threadIdx.x;
    int nb = hidden >> 5;
    int64_t exp_q_off = ((int64_t)eid * inter_local + row) * hidden;
    int64_t exp_d_off = ((int64_t)eid * inter_local + row) * nb;

    const int8_t* gq = gate_qs + exp_q_off;
    const uint16_t* gd = gate_ds + exp_d_off;
    const int8_t* uq = up_qs + exp_q_off;
    const uint16_t* ud = up_ds + exp_d_off;
    const int8_t* xq = x_qs + (int64_t)tok * hidden;
    const float* xd = x_ds + (int64_t)tok * nb;

    float acc_g = 0.0f;
    float acc_u = 0.0f;

    for (int k = 0; k < hidden; k += 512) {
        int4 x4 = reinterpret_cast<const int4*>(xq + k)[lane];
        int4 g4 = reinterpret_cast<const int4*>(gq + k)[lane];
        int4 u4 = reinterpret_cast<const int4*>(uq + k)[lane];
        int b = (k >> 5) + (lane >> 1);
        float dx = xd[b];
        float dg = __half2float(__ushort_as_half(gd[b])) * dx;
        float du = __half2float(__ushort_as_half(ud[b])) * dx;
        acc_g += dg * (float)dp4a_i4(g4, x4);
        acc_u += du * (float)dp4a_i4(u4, x4);
    }

    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    if (lane == 0) {
        inter_out[((int64_t)tok * top_k + slot) * inter_local + row] = silu_f(acc_g) * acc_u;
    }
}

extern "C" void q4_moe_gate_up_swiglu_q8_0(
    const int8_t* gate_qs,
    const uint16_t* gate_ds,
    const int8_t* up_qs,
    const uint16_t* up_ds,
    const int8_t* x_qs,
    const float* x_ds,
    const int32_t* topk_ids,
    float* inter_out,
    int gpu_expert_limit,
    int hidden,
    int inter_local,
    int top_k,
    int n_tokens,
    void* stream)
{
    dim3 block(32, 4);
    dim3 grid((inter_local + 3) / 4, top_k, n_tokens);
    moe_gate_up_swiglu_q8_0_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        gate_qs, gate_ds, up_qs, up_ds, x_qs, x_ds, topk_ids, inter_out,
        gpu_expert_limit, hidden, inter_local, top_k);
}

// High-occupancy L1-cached Q8_0 MoE Down + WeightedSum (inter quantized ONCE to Q8_1!)
__global__ void moe_down_weighted_sum_q8_0_k512_kernel(
    const int8_t* __restrict__ down_qs,
    const uint16_t* __restrict__ down_ds,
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
    int nb = inter_local >> 5;

    float lane_total = 0.0f;
    for (int slot = 0; slot < top_k; ++slot) {
        int eid = topk_ids[(int64_t)tok * top_k + slot];
        if (eid < 0 || eid >= gpu_expert_limit) continue;
        float rw = topk_weights[(int64_t)tok * top_k + slot];

        const int8_t* dq = down_qs + ((int64_t)eid * hidden + row) * inter_local;
        const uint16_t* dd = down_ds + ((int64_t)eid * hidden + row) * nb;
        const int8_t* iq = inter_qs + ((int64_t)tok * top_k + slot) * inter_local;
        const float* id = inter_ds + ((int64_t)tok * top_k + slot) * nb;

        for (int k = 0; k < inter_local; k += 512) {
            int4 w4 = reinterpret_cast<const int4*>(dq + k)[lane];
            int4 x4 = reinterpret_cast<const int4*>(iq + k)[lane];
            int b = (k >> 5) + (lane >> 1);
            float dw = __half2float(__ushort_as_half(dd[b]));
            lane_total = fmaf(rw * (dw * id[b]), (float)dp4a_i4(w4, x4), lane_total);
        }
    }
    float total = warp_reduce_sum(lane_total);
    if (lane == 0) {
        moe_out[(int64_t)tok * hidden + row] = total;
    }
}

__global__ void moe_down_weighted_sum_q8_0_k256_kernel(
    const int8_t* __restrict__ down_qs,
    const uint16_t* __restrict__ down_ds,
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
    int half_id = threadIdx.x >> 4;
    int hlane = threadIdx.x & 15;
    int row = (blockIdx.x * blockDim.y + threadIdx.y) * 2 + half_id;
    int tok = blockIdx.y;
    if (row >= hidden) return;
    int nb = inter_local >> 5;

    float lane_total = 0.0f;
    for (int slot = 0; slot < top_k; ++slot) {
        int eid = topk_ids[(int64_t)tok * top_k + slot];
        if (eid < 0 || eid >= gpu_expert_limit) continue;
        float rw = topk_weights[(int64_t)tok * top_k + slot];

        const int8_t* dq = down_qs + ((int64_t)eid * hidden + row) * inter_local;
        const uint16_t* dd = down_ds + ((int64_t)eid * hidden + row) * nb;
        const int8_t* iq = inter_qs + ((int64_t)tok * top_k + slot) * inter_local;
        const float* id = inter_ds + ((int64_t)tok * top_k + slot) * nb;

        for (int k = 0; k < inter_local; k += 256) {
            int4 w4 = reinterpret_cast<const int4*>(dq + k)[hlane];
            int4 x4 = reinterpret_cast<const int4*>(iq + k)[hlane];
            int b = (k >> 5) + (hlane >> 1);
            float dw = __half2float(__ushort_as_half(dd[b]));
            lane_total = fmaf(rw * (dw * id[b]), (float)dp4a_i4(w4, x4), lane_total);
        }
    }
    float total = half_warp_reduce_sum(lane_total);
    if (hlane == 0) {
        moe_out[(int64_t)tok * hidden + row] = total;
    }
}

extern "C" void q4_moe_down_weighted_sum_q8_0(
    const int8_t* down_qs,
    const uint16_t* down_ds,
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
    cudaStream_t s = (cudaStream_t)stream;
    dim3 block(32, 4);
    if (inter_local % 512 == 0) {
        dim3 grid((hidden + 3) / 4, n_tokens);
        moe_down_weighted_sum_q8_0_k512_kernel<<<grid, block, 0, s>>>(
            down_qs, down_ds, inter_qs, inter_ds, topk_ids, topk_weights, moe_out,
            gpu_expert_limit, hidden, inter_local, top_k);
    } else {
        dim3 grid((hidden + 7) / 8, n_tokens);
        moe_down_weighted_sum_q8_0_k256_kernel<<<grid, block, 0, s>>>(
            down_qs, down_ds, inter_qs, inter_ds, topk_ids, topk_weights, moe_out,
            gpu_expert_limit, hidden, inter_local, top_k);
    }
}

__global__ void moe_gate_up_swiglu_bf16_kernel(
    const uint16_t* __restrict__ gate_bf16,
    const uint16_t* __restrict__ up_bf16,
    const float* __restrict__ x,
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
    if (eid < 0 || eid >= gpu_expert_limit) return;

    int lane = threadIdx.x;
    const __nv_bfloat16* gr = reinterpret_cast<const __nv_bfloat16*>(gate_bf16) + ((int64_t)eid * inter_local + row) * hidden;
    const __nv_bfloat16* ur = reinterpret_cast<const __nv_bfloat16*>(up_bf16) + ((int64_t)eid * inter_local + row) * hidden;
    const float* xt = x + (int64_t)tok * hidden;

    float acc_g = 0.0f, acc_u = 0.0f;
    for (int k = 0; k < hidden; k += 256) {
        const float4* xp = reinterpret_cast<const float4*>(xt + k + lane * 8);
        float4 x0 = xp[0], x1 = xp[1];
        uint4 g8 = reinterpret_cast<const uint4*>(gr + k)[lane];
        const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&g8);
        float2 gf0 = __bfloat1622float2(gb[0]), gf1 = __bfloat1622float2(gb[1]);
        float2 gf2 = __bfloat1622float2(gb[2]), gf3 = __bfloat1622float2(gb[3]);
        acc_g = fmaf(gf0.x, x0.x, acc_g); acc_g = fmaf(gf0.y, x0.y, acc_g);
        acc_g = fmaf(gf1.x, x0.z, acc_g); acc_g = fmaf(gf1.y, x0.w, acc_g);
        acc_g = fmaf(gf2.x, x1.x, acc_g); acc_g = fmaf(gf2.y, x1.y, acc_g);
        acc_g = fmaf(gf3.x, x1.z, acc_g); acc_g = fmaf(gf3.y, x1.w, acc_g);

        uint4 u8 = reinterpret_cast<const uint4*>(ur + k)[lane];
        const __nv_bfloat162* ub = reinterpret_cast<const __nv_bfloat162*>(&u8);
        float2 uf0 = __bfloat1622float2(ub[0]), uf1 = __bfloat1622float2(ub[1]);
        float2 uf2 = __bfloat1622float2(ub[2]), uf3 = __bfloat1622float2(ub[3]);
        acc_u = fmaf(uf0.x, x0.x, acc_u); acc_u = fmaf(uf0.y, x0.y, acc_u);
        acc_u = fmaf(uf1.x, x0.z, acc_u); acc_u = fmaf(uf1.y, x0.w, acc_u);
        acc_u = fmaf(uf2.x, x1.x, acc_u); acc_u = fmaf(uf2.y, x1.y, acc_u);
        acc_u = fmaf(uf3.x, x1.z, acc_u); acc_u = fmaf(uf3.y, x1.w, acc_u);
    }
    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    if (lane == 0) {
        inter_out[((int64_t)tok * top_k + slot) * inter_local + row] = silu_f(acc_g) * acc_u;
    }
}

extern "C" void q4_moe_gate_up_swiglu_bf16(
    const uint16_t* gate_bf16,
    const uint16_t* up_bf16,
    const float* x,
    const int32_t* topk_ids,
    float* inter_out,
    int gpu_expert_limit,
    int hidden,
    int inter_local,
    int top_k,
    int n_tokens,
    void* stream)
{
    dim3 block(32, 4);
    dim3 grid((inter_local + 3) / 4, top_k, n_tokens);
    moe_gate_up_swiglu_bf16_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        gate_bf16, up_bf16, x, topk_ids, inter_out, gpu_expert_limit, hidden, inter_local, top_k);
}

__global__ void moe_down_weighted_sum_bf16_kernel(
    const uint16_t* __restrict__ down_bf16,
    const float* __restrict__ inter,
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

    float total = 0.0f;
    for (int slot = 0; slot < top_k; ++slot) {
        int eid = topk_ids[(int64_t)tok * top_k + slot];
        if (eid < 0 || eid >= gpu_expert_limit) continue;
        float rw = topk_weights[(int64_t)tok * top_k + slot];

        const __nv_bfloat16* dr = reinterpret_cast<const __nv_bfloat16*>(down_bf16) + ((int64_t)eid * hidden + row) * inter_local;
        const float* it = inter + ((int64_t)tok * top_k + slot) * inter_local;

        float acc = 0.0f;
        for (int k = 0; k < inter_local; k += 256) {
            uint4 w8 = reinterpret_cast<const uint4*>(dr + k)[lane];
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&w8);
            float2 wf0 = __bfloat1622float2(wb[0]), wf1 = __bfloat1622float2(wb[1]);
            float2 wf2 = __bfloat1622float2(wb[2]), wf3 = __bfloat1622float2(wb[3]);
            const float4* xp = reinterpret_cast<const float4*>(it + k + lane * 8);
            float4 x0 = xp[0], x1 = xp[1];
            acc = fmaf(wf0.x, x0.x, acc); acc = fmaf(wf0.y, x0.y, acc);
            acc = fmaf(wf1.x, x0.z, acc); acc = fmaf(wf1.y, x0.w, acc);
            acc = fmaf(wf2.x, x1.x, acc); acc = fmaf(wf2.y, x1.y, acc);
            acc = fmaf(wf3.x, x1.z, acc); acc = fmaf(wf3.y, x1.w, acc);
        }
        total = fmaf(rw, warp_reduce_sum(acc), total);
    }
    if (lane == 0) {
        moe_out[(int64_t)tok * hidden + row] = total;
    }
}

extern "C" void q4_moe_down_weighted_sum_bf16(
    const uint16_t* down_bf16,
    const float* inter,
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
    dim3 block(32, 4);
    dim3 grid((hidden + 3) / 4, n_tokens);
    moe_down_weighted_sum_bf16_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        down_bf16, inter, topk_ids, topk_weights, moe_out, gpu_expert_limit, hidden, inter_local, top_k);
}

// Cooperative 2-warp-per-row Shared Expert Gate+Up+SwiGLU (256..512 blocks -> saturates ALL 128 SMs!)
__global__ void shexp_gate_up_swiglu_q8_0_coop2_kernel(
    const int8_t* __restrict__ gate_qs, const uint16_t* __restrict__ gate_ds,
    const int8_t* __restrict__ up_qs,   const uint16_t* __restrict__ up_ds,
    const int8_t* __restrict__ x_qs,    const float* __restrict__ x_ds,
    float* __restrict__ inter_out,
    int hidden, int inter_local)
{
    int row = blockIdx.x;
    int tok = blockIdx.y;
    if (row >= inter_local) return;
    int lane = threadIdx.x;
    int wid  = threadIdx.y; // 0..1
    int tid  = wid * 32 + lane; // 0..63 -> 1024 int8/iter!
    int nb = hidden >> 5;
    const int8_t* gq = gate_qs + (int64_t)row * hidden;
    const uint16_t* gd = gate_ds + (int64_t)row * nb;
    const int8_t* uq = up_qs + (int64_t)row * hidden;
    const uint16_t* ud = up_ds + (int64_t)row * nb;
    const int8_t* xq = x_qs + (int64_t)tok * hidden;
    const float* xd = x_ds + (int64_t)tok * nb;

    float acc_g = 0.0f, acc_u = 0.0f;
    for (int k = 0; k < hidden; k += 1024) {
        int4 x4 = reinterpret_cast<const int4*>(xq + k)[tid];
        int4 g4 = reinterpret_cast<const int4*>(gq + k)[tid];
        int4 u4 = reinterpret_cast<const int4*>(uq + k)[tid];
        int b = (k >> 5) + (tid >> 1);
        float dx = xd[b];
        acc_g += (__half2float(__ushort_as_half(gd[b])) * dx) * (float)dp4a_i4(g4, x4);
        acc_u += (__half2float(__ushort_as_half(ud[b])) * dx) * (float)dp4a_i4(u4, x4);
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

extern "C" void q4_shexp_gate_up_swiglu_q8_0(
    const int8_t* gate_qs, const uint16_t* gate_ds,
    const int8_t* up_qs,   const uint16_t* up_ds,
    const int8_t* x_qs,    const float* x_ds,
    float* inter_out,
    int hidden, int inter_local, int n_tokens, void* stream)
{
    dim3 block(32, 2);
    dim3 grid(inter_local, n_tokens);
    shexp_gate_up_swiglu_q8_0_coop2_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        gate_qs, gate_ds, up_qs, up_ds, x_qs, x_ds, inter_out, hidden, inter_local);
}

__global__ void shexp_gate_up_swiglu_bf16_coop2_kernel(
    const uint16_t* __restrict__ gate_bf16,
    const uint16_t* __restrict__ up_bf16,
    const float* __restrict__ x,
    float* __restrict__ inter_out,
    int hidden, int inter_local)
{
    int row = blockIdx.x;
    int tok = blockIdx.y;
    if (row >= inter_local) return;
    int lane = threadIdx.x;
    int wid  = threadIdx.y; // 0..1
    int tid  = wid * 32 + lane; // 0..63 -> 512 bf16/iter!
    const __nv_bfloat16* gr = reinterpret_cast<const __nv_bfloat16*>(gate_bf16) + (int64_t)row * hidden;
    const __nv_bfloat16* ur = reinterpret_cast<const __nv_bfloat16*>(up_bf16) + (int64_t)row * hidden;
    const float* xt = x + (int64_t)tok * hidden;

    float acc_g = 0.0f, acc_u = 0.0f;
    for (int k = 0; k < hidden; k += 512) {
        const float4* xp = reinterpret_cast<const float4*>(xt + k + tid * 8);
        float4 x0 = xp[0], x1 = xp[1];
        uint4 g8 = reinterpret_cast<const uint4*>(gr + k)[tid];
        const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&g8);
        float2 gf0 = __bfloat1622float2(gb[0]), gf1 = __bfloat1622float2(gb[1]);
        float2 gf2 = __bfloat1622float2(gb[2]), gf3 = __bfloat1622float2(gb[3]);
        acc_g = fmaf(gf0.x, x0.x, acc_g); acc_g = fmaf(gf0.y, x0.y, acc_g);
        acc_g = fmaf(gf1.x, x0.z, acc_g); acc_g = fmaf(gf1.y, x0.w, acc_g);
        acc_g = fmaf(gf2.x, x1.x, acc_g); acc_g = fmaf(gf2.y, x1.y, acc_g);
        acc_g = fmaf(gf3.x, x1.z, acc_g); acc_g = fmaf(gf3.y, x1.w, acc_g);

        uint4 u8 = reinterpret_cast<const uint4*>(ur + k)[tid];
        const __nv_bfloat162* ub = reinterpret_cast<const __nv_bfloat162*>(&u8);
        float2 uf0 = __bfloat1622float2(ub[0]), uf1 = __bfloat1622float2(ub[1]);
        float2 uf2 = __bfloat1622float2(ub[2]), uf3 = __bfloat1622float2(ub[3]);
        acc_u = fmaf(uf0.x, x0.x, acc_u); acc_u = fmaf(uf0.y, x0.y, acc_u);
        acc_u = fmaf(uf1.x, x0.z, acc_u); acc_u = fmaf(uf1.y, x0.w, acc_u);
        acc_u = fmaf(uf2.x, x1.x, acc_u); acc_u = fmaf(uf2.y, x1.y, acc_u);
        acc_u = fmaf(uf3.x, x1.z, acc_u); acc_u = fmaf(uf3.y, x1.w, acc_u);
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

extern "C" void q4_shexp_gate_up_swiglu_bf16(
    const uint16_t* gate_bf16,
    const uint16_t* up_bf16,
    const float* x,
    float* inter_out,
    int hidden, int inter_local, int n_tokens, void* stream)
{
    dim3 block(32, 2);
    dim3 grid(inter_local, n_tokens);
    shexp_gate_up_swiglu_bf16_coop2_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        gate_bf16, up_bf16, x, inter_out, hidden, inter_local);
}

// Fused shared-memory Q8_1 quantize of shexp_inter + shexp_down + gated add into moe_out!
__global__ void shexp_down_gated_add_q8_0_k512_kernel(
    const int8_t* __restrict__ down_qs,
    const uint16_t* __restrict__ down_ds,
    const float* __restrict__ shexp_inter_f32,
    const float* __restrict__ shexp_gate_scalar,
    float* __restrict__ moe_out,
    int hidden,
    int inter_local)
{
    __shared__ __align__(16) int8_t s_iq[512];
    __shared__ float s_id[16];
    int tok = blockIdx.y;
    int lane = threadIdx.x;
    int wid = threadIdx.y; // 0..3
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

    int row = blockIdx.x * blockDim.y + wid;
    if (row >= hidden) return;
    const int8_t* dq = down_qs + (int64_t)row * inter_local;
    const uint16_t* dd = down_ds + (int64_t)row * nb;

    float acc = 0.0f;
    for (int k = 0; k < inter_local; k += 512) {
        int4 w4 = reinterpret_cast<const int4*>(dq + k)[lane];
        int4 x4 = reinterpret_cast<const int4*>(s_iq + k)[lane];
        int b = (k >> 5) + (lane >> 1);
        float dw = __half2float(__ushort_as_half(dd[b]));
        acc += (dw * s_id[b]) * (float)dp4a_i4(w4, x4);
    }
    float s = warp_reduce_sum(acc);
    if (lane == 0) {
        float g = shexp_gate_scalar[tok];
        int64_t idx = (int64_t)tok * hidden + row;
        moe_out[idx] = fmaf(g, s, moe_out[idx]);
    }
}

__global__ void shexp_down_gated_add_q8_0_k256_kernel(
    const int8_t* __restrict__ down_qs,
    const uint16_t* __restrict__ down_ds,
    const float* __restrict__ shexp_inter_f32,
    const float* __restrict__ shexp_gate_scalar,
    float* __restrict__ moe_out,
    int hidden,
    int inter_local)
{
    __shared__ __align__(16) int8_t s_iq[256];
    __shared__ float s_id[8];
    int tok = blockIdx.y;
    int lane = threadIdx.x;
    int wid = threadIdx.y; // 0..3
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
    const int8_t* dq = down_qs + (int64_t)row * inter_local;
    const uint16_t* dd = down_ds + (int64_t)row * nb;

    float acc = 0.0f;
    for (int k = 0; k < inter_local; k += 256) {
        int4 w4 = reinterpret_cast<const int4*>(dq + k)[hlane];
        int4 x4 = reinterpret_cast<const int4*>(s_iq + k)[hlane];
        int b = (k >> 5) + (hlane >> 1);
        float dw = __half2float(__ushort_as_half(dd[b]));
        acc += (dw * s_id[b]) * (float)dp4a_i4(w4, x4);
    }
    float s = half_warp_reduce_sum(acc);
    if (hlane == 0) {
        float g = shexp_gate_scalar[tok];
        int64_t idx = (int64_t)tok * hidden + row;
        moe_out[idx] = fmaf(g, s, moe_out[idx]);
    }
}

extern "C" void q4_shexp_down_gated_add_q8_0(
    const int8_t* down_qs,
    const uint16_t* down_ds,
    const float* shexp_inter_f32,
    const float* shexp_gate_scalar,
    float* moe_out,
    int hidden,
    int inter_local,
    int n_tokens,
    void* stream)
{
    cudaStream_t s = (cudaStream_t)stream;
    dim3 block(32, 4);
    if (inter_local % 512 == 0) {
        dim3 grid((hidden + 3) / 4, n_tokens);
        shexp_down_gated_add_q8_0_k512_kernel<<<grid, block, 0, s>>>(
            down_qs, down_ds, shexp_inter_f32, shexp_gate_scalar, moe_out, hidden, inter_local);
    } else {
        dim3 grid((hidden + 7) / 8, n_tokens);
        shexp_down_gated_add_q8_0_k256_kernel<<<grid, block, 0, s>>>(
            down_qs, down_ds, shexp_inter_f32, shexp_gate_scalar, moe_out, hidden, inter_local);
    }
}

__global__ void shexp_down_gated_add_bf16_kernel(
    const uint16_t* __restrict__ down_bf16,
    const float* __restrict__ shexp_inter_f32,
    const float* __restrict__ shexp_gate_scalar,
    float* __restrict__ moe_out,
    int hidden,
    int inter_local)
{
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    int tok = blockIdx.y;
    if (row >= hidden) return;
    int lane = threadIdx.x;
    const __nv_bfloat16* dr = reinterpret_cast<const __nv_bfloat16*>(down_bf16) + (int64_t)row * inter_local;
    const float* it = shexp_inter_f32 + (int64_t)tok * inter_local;

    float acc = 0.0f;
    for (int k = 0; k < inter_local; k += 256) {
        uint4 w8 = reinterpret_cast<const uint4*>(dr + k)[lane];
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&w8);
        float2 wf0 = __bfloat1622float2(wb[0]), wf1 = __bfloat1622float2(wb[1]);
        float2 wf2 = __bfloat1622float2(wb[2]), wf3 = __bfloat1622float2(wb[3]);
        const float4* xp = reinterpret_cast<const float4*>(it + k + lane * 8);
        float4 x0 = xp[0], x1 = xp[1];
        acc = fmaf(wf0.x, x0.x, acc); acc = fmaf(wf0.y, x0.y, acc);
        acc = fmaf(wf1.x, x0.z, acc); acc = fmaf(wf1.y, x0.w, acc);
        acc = fmaf(wf2.x, x1.x, acc); acc = fmaf(wf2.y, x1.y, acc);
        acc = fmaf(wf3.x, x1.z, acc); acc = fmaf(wf3.y, x1.w, acc);
    }
    float s = warp_reduce_sum(acc);
    if (lane == 0) {
        float g = shexp_gate_scalar[tok];
        int64_t idx = (int64_t)tok * hidden + row;
        moe_out[idx] = fmaf(g, s, moe_out[idx]);
    }
}

extern "C" void q4_shexp_down_gated_add_bf16(
    const uint16_t* down_bf16,
    const float* shexp_inter_f32,
    const float* shexp_gate_scalar,
    float* moe_out,
    int hidden,
    int inter_local,
    int n_tokens,
    void* stream)
{
    dim3 block(32, 4);
    dim3 grid((hidden + 3) / 4, n_tokens);
    shexp_down_gated_add_bf16_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        down_bf16, shexp_inter_f32, shexp_gate_scalar, moe_out, hidden, inter_local);
}

