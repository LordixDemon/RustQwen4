#include "api.h"
#include "common.cuh"

// De-interleave Q+gate ([T, n_heads, 2, head_dim]), apply Q RMSNorm + NeoX half-split IMRoPE (n_rot=64)
// Exact Qwen4 Interleaved M-RoPE [11, 11, 10, 0] helper
__device__ __forceinline__ int imrope_select_pos(
    const int32_t* __restrict__ pos_dev,
    const int32_t* __restrict__ mrope_pos_tyx,
    const int32_t* __restrict__ rope_delta_dev,
    int tok,
    int d)
{
    if (mrope_pos_tyx != nullptr) {
        int axis = (d % 3 == 1 && d < 33) ? 1 : ((d % 3 == 2 && d < 30) ? 2 : 0);
        return mrope_pos_tyx[tok * 3 + axis];
    }
    int delta = (rope_delta_dev != nullptr) ? *rope_delta_dev : 0;
    return (*pos_dev + tok) + delta;
}

__global__ void attn_q_norm_rope_kernel(
    const float* __restrict__ q_gate_raw,
    const float* __restrict__ q_norm_w,
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    const int32_t* __restrict__ pos_dev,
    const int32_t* __restrict__ mrope_pos_tyx,
    const int32_t* __restrict__ rope_delta_dev,
    int n_heads,
    int head_dim,
    int n_rot,
    float rope_theta,
    float eps)
{
    int tok = blockIdx.y;
    int h = blockIdx.x;
    int d = threadIdx.x; // blockDim.x == head_dim (256)
    int lane = d & 31;
    int wid = d >> 5;

    __shared__ float smem[32];
    __shared__ float s_q[256];

    int64_t raw_base = ((int64_t)tok * n_heads + h) * (2 * head_dim);
    float qv = q_gate_raw[raw_base + d];
    float gv = q_gate_raw[raw_base + head_dim + d];

    int64_t out_base = ((int64_t)tok * n_heads + h) * head_dim;
    gate_out[out_base + d] = gv;

    float ss = warp_reduce_sum(qv * qv);
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / (float)head_dim + eps);
    }
    __syncthreads();

    s_q[d] = qv * smem[0] * q_norm_w[d];
    __syncthreads();

    int half_rot = n_rot >> 1;
    if (d < half_rot) {
        int rpos = imrope_select_pos(pos_dev, mrope_pos_tyx, rope_delta_dev, tok, d);
        float theta = (float)rpos * powf(rope_theta, -2.0f * (float)d / (float)n_rot);
        float c, s;
        __sincosf(theta, &s, &c);
        float x0 = s_q[d];
        float x1 = s_q[d + half_rot];
        q_out[out_base + d]            = x0 * c - x1 * s;
        q_out[out_base + d + half_rot] = x0 * s + x1 * c;
    } else if (d >= n_rot) {
        q_out[out_base + d] = s_q[d];
    }
}

// K RMSNorm + NeoX half-split IMRoPE + store K & V directly to per-head symmetric Q8_KV (int8 + FP16 scale)
__global__ void attn_kv_norm_rope_store_kernel(
    const float* __restrict__ k_raw,
    const float* __restrict__ v_raw,
    const float* __restrict__ k_norm_w,
    int8_t* __restrict__ k_cache,
    int8_t* __restrict__ v_cache,
    uint16_t* __restrict__ k_scales,
    uint16_t* __restrict__ v_scales,
    const int32_t* __restrict__ pos_dev,
    const int32_t* __restrict__ mrope_pos_tyx,
    const int32_t* __restrict__ rope_delta_dev,
    int n_kv_heads,
    int head_dim,
    int n_rot,
    float rope_theta,
    float eps)
{
    int tok = blockIdx.y;
    int h = blockIdx.x;
    int d = threadIdx.x; // 256
    int lane = d & 31;
    int wid = d >> 5;
    int n_warps = blockDim.x >> 5;

    __shared__ float smem[32];
    __shared__ float s_k[256];

    int pos = *pos_dev + tok;
    int64_t in_base = ((int64_t)tok * n_kv_heads + h) * head_dim;
    int64_t scale_idx = (int64_t)pos * n_kv_heads + h;
    int64_t kv_base = scale_idx * head_dim;

    // 1. Quantize V head to symmetric int8 + FP16 scale
    float vv = v_raw[in_base + d];
    float vamax = warp_reduce_max(fabsf(vv));
    if (lane == 0) smem[wid] = vamax;
    __syncthreads();
    if (wid == 0) {
        float m = (lane < n_warps) ? smem[lane] : 0.0f;
        m = warp_reduce_max(m);
        if (lane == 0) smem[0] = m;
    }
    __syncthreads();
    float v_max = smem[0];
    float v_sc = v_max * (1.0f / 127.0f);
    float v_isc = (v_max > 0.0f) ? (127.0f / v_max) : 0.0f;
    v_cache[kv_base + d] = (int8_t)max(-127, min(127, __float2int_rn(vv * v_isc)));
    if (d == 0) v_scales[scale_idx] = __half_as_ushort(__float2half(v_sc));
    __syncthreads();

    // 2. K RMSNorm + NeoX half-split IMRoPE
    float kv = k_raw[in_base + d];
    float ss = warp_reduce_sum(kv * kv);
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < n_warps) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / (float)head_dim + eps);
    }
    __syncthreads();

    s_k[d] = kv * smem[0] * k_norm_w[d];
    __syncthreads();

    int half_rot = n_rot >> 1;
    if (d < half_rot) {
        int rpos = imrope_select_pos(pos_dev, mrope_pos_tyx, rope_delta_dev, tok, d);
        float theta = (float)rpos * powf(rope_theta, -2.0f * (float)d / (float)n_rot);
        float c, s;
        __sincosf(theta, &s, &c);
        float x0 = s_k[d];
        float x1 = s_k[d + half_rot];
        s_k[d]            = x0 * c - x1 * s;
        s_k[d + half_rot] = x0 * s + x1 * c;
    }
    __syncthreads();

    // 3. Quantize rotated K head to symmetric int8 + FP16 scale
    float kf = s_k[d];
    float kamax = warp_reduce_max(fabsf(kf));
    if (lane == 0) smem[wid] = kamax;
    __syncthreads();
    if (wid == 0) {
        float m = (lane < n_warps) ? smem[lane] : 0.0f;
        m = warp_reduce_max(m);
        if (lane == 0) smem[0] = m;
    }
    __syncthreads();
    float k_max = smem[0];
    float k_sc = k_max * (1.0f / 127.0f);
    float k_isc = (k_max > 0.0f) ? (127.0f / k_max) : 0.0f;
    k_cache[kv_base + d] = (int8_t)max(-127, min(127, __float2int_rn(kf * k_isc)));
    if (d == 0) k_scales[scale_idx] = __half_as_ushort(__float2half(k_sc));
}

extern "C" void q4_attn_qk_norm_rope_kv_store(
    const float* q_gate_raw,
    const float* k_raw,
    const float* v_raw,
    const float* q_norm_w,
    const float* k_norm_w,
    float* q_out,
    float* gate_out,
    int8_t* k_cache_q8,
    int8_t* v_cache_q8,
    uint16_t* k_scales_f16,
    uint16_t* v_scales_f16,
    const int32_t* pos_dev,
    const int32_t* mrope_pos_tyx,
    const int32_t* rope_delta_dev,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int n_rot,
    float rope_theta,
    float eps,
    int n_tokens,
    void* stream)
{
    cudaStream_t s = (cudaStream_t)stream;
    dim3 q_grid(n_heads, n_tokens);
    attn_q_norm_rope_kernel<<<q_grid, head_dim, 0, s>>>(
        q_gate_raw, q_norm_w, q_out, gate_out, pos_dev, mrope_pos_tyx, rope_delta_dev,
        n_heads, head_dim, n_rot, rope_theta, eps);

    dim3 kv_grid(n_kv_heads, n_tokens);
    attn_kv_norm_rope_store_kernel<<<kv_grid, head_dim, 0, s>>>(
        k_raw, v_raw, k_norm_w,
        k_cache_q8, v_cache_q8, k_scales_f16, v_scales_f16,
        pos_dev, mrope_pos_tyx, rope_delta_dev,
        n_kv_heads, head_dim, n_rot, rope_theta, eps);
}

// ---- QSA Sparse Indexer (512-slot ring raw cache + BF16 pool cache; supports MAX_BATCH=256!) ----
constexpr int QSA_RAW_RING_MASK = 511;

__global__ void qsa_store_k_kernel(
    const float* __restrict__ idx_k_raw,
    float* __restrict__ idx_k_raw_cache,
    const int32_t* __restrict__ pos_dev,
    int idx_dim)
{
    int tok = blockIdx.x;
    int d = threadIdx.x; // idx_dim = 128
    int pos = *pos_dev + tok;
    idx_k_raw_cache[(int64_t)(pos & QSA_RAW_RING_MASK) * idx_dim + d] = idx_k_raw[(int64_t)tok * idx_dim + d];
}

__global__ void qsa_build_new_pools_kernel(
    const float* __restrict__ idx_k_raw_cache,
    const float* __restrict__ idx_k_norm_w,
    __nv_bfloat16* __restrict__ idx_k_pool_cache,
    const int32_t* __restrict__ pos_dev,
    int idx_dim,
    int n_rot,
    float rope_theta,
    float eps,
    int compress_ratio,
    int n_tokens)
{
    int pos0 = *pos_dev;
    int first_pool = pos0 / compress_ratio;
    int last_pos = pos0 + n_tokens - 1;
    int b = first_pool + blockIdx.x;
    int block_end = b * compress_ratio + compress_ratio - 1;
    if (block_end > last_pos) return;

    int d = threadIdx.x; // 128
    int lane = d & 31;
    int wid = d >> 5;
    __shared__ float smem[32];
    __shared__ float s_k[128];

    float mean = 0.0f;
    int block_start = b * compress_ratio;
    for (int i = 0; i < compress_ratio; ++i) {
        mean += idx_k_raw_cache[(int64_t)((block_start + i) & QSA_RAW_RING_MASK) * idx_dim + d];
    }
    mean *= (1.0f / (float)compress_ratio);

    float ss = warp_reduce_sum(mean * mean);
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / (float)idx_dim + eps);
    }
    __syncthreads();

    s_k[d] = mean * smem[0] * idx_k_norm_w[d];
    __syncthreads();

    int half_rot = n_rot >> 1;
    __nv_bfloat16* dst = idx_k_pool_cache + (int64_t)b * idx_dim;
    if (d < half_rot) {
        float theta = (float)block_start * powf(rope_theta, -2.0f * (float)d / (float)n_rot);
        float c, s;
        __sincosf(theta, &s, &c);
        float x0 = s_k[d];
        float x1 = s_k[d + half_rot];
        dst[d]            = __float2bfloat16(x0 * c - x1 * s);
        dst[d + half_rot] = __float2bfloat16(x0 * s + x1 * c);
    } else if (d >= n_rot) {
        dst[d] = __float2bfloat16(s_k[d]);
    }
}

__device__ __forceinline__ void qsa_warp_argmax(float& v, int32_t& id) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, v, off);
        int32_t oid = __shfl_xor_sync(0xffffffffu, id, off);
        if (ov > v || (ov == v && oid < id)) {
            v = ov;
            id = oid;
        }
    }
}

// Stage 1: Normalize + RoPE indexer Q in-place (grid=n_tokens, block=128)
__global__ void qsa_prep_q_inplace_kernel(
    float* __restrict__ idx_q,
    const float* __restrict__ idx_q_norm_w,
    const int32_t* __restrict__ pos_dev,
    int n_idx_h,
    int idx_dim,
    int n_rot,
    float rope_theta,
    float eps,
    int compress_ratio,
    int top_k_budget)
{
    int tok = blockIdx.x;
    int cur_pos = *pos_dev + tok;
    int n_pools = (cur_pos + 1) / compress_ratio;
    int max_top_pools = top_k_budget / compress_ratio;
    if (n_pools <= max_top_pools) return;

    int tid = threadIdx.x; // 0..127 (idx_dim=128)
    int lane = tid & 31;
    int wid = tid >> 5;
    __shared__ float s_red[8];
    __shared__ float s_q[128];

    int half_rot = n_rot >> 1;
    for (int h = 0; h < n_idx_h; ++h) {
        float* qp = idx_q + ((int64_t)tok * n_idx_h + h) * idx_dim;
        float qv = (tid < idx_dim) ? qp[tid] : 0.0f;
        float ss = warp_reduce_sum(qv * qv);
        if (lane == 0) s_red[wid] = ss;
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 4) ? s_red[lane] : 0.0f;
            v = warp_reduce_sum(v);
            if (lane == 0) s_red[0] = rsqrtf(v / (float)idx_dim + eps);
        }
        __syncthreads();
        if (tid < idx_dim) {
            s_q[tid] = qv * s_red[0] * idx_q_norm_w[tid];
        }
        __syncthreads();
        if (tid < half_rot) {
            float theta = (float)cur_pos * powf(rope_theta, -2.0f * (float)tid / (float)n_rot);
            float c, s;
            __sincosf(theta, &s, &c);
            float x0 = s_q[tid];
            float x1 = s_q[tid + half_rot];
            qp[tid]            = x0 * c - x1 * s;
            qp[tid + half_rot] = x0 * s + x1 * c;
        } else if (tid >= n_rot && tid < idx_dim) {
            qp[tid] = s_q[tid];
        }
        __syncthreads();
    }
}

// Stage 2: 32-CTA Multi-SM pool scoring (grid(32, n_tokens), block(256 = 8 warps))
// - For n_pools <= 2048 (contexts 2K..8K): 100% exact 1-thread-per-pool scoring (zero dropped pools!).
// - For n_pools > 2048 (contexts 8K..262K): interleaved warp striping + Top-4/thread -> 2048 guaranteed-valid candidates!
__global__ void qsa_score_pools_split_kernel(
    const float* __restrict__ idx_q_normed,
    const __nv_bfloat16* __restrict__ idx_k_pool_cache,
    float* __restrict__ cand_scores,
    int32_t* __restrict__ cand_ids,
    const int32_t* __restrict__ pos_dev,
    int n_idx_h,
    int idx_dim,
    int compress_ratio,
    int top_k_budget)
{
    int bid = blockIdx.x;  // 0..31
    int tok = blockIdx.y;  // 0..n_tokens-1
    int cur_pos = *pos_dev + tok;
    int n_pools = (cur_pos + 1) / compress_ratio;
    int max_top_pools = top_k_budget / compress_ratio;
    if (n_pools <= max_top_pools) return;

    int tid = threadIdx.x; // 0..255
    int lane = tid & 31;
    int wid = tid >> 5;    // 0..7

    if (n_pools <= 2048) {
        int idx = bid * 256 + tid;
        if (idx >= 2048) return;
        __shared__ float s_q[4][128];
        const float* q_tok = idx_q_normed + (int64_t)tok * n_idx_h * idx_dim;
        for (int j = tid; j < n_idx_h * idx_dim; j += 256) {
            s_q[j / idx_dim][j % idx_dim] = q_tok[j];
        }
        __syncthreads();

        int out_slot = tok * 2048 + idx;
        if (idx < n_pools) {
            const __nv_bfloat16* kp = idx_k_pool_cache + (int64_t)idx * idx_dim;
            float score = 0.0f;
            for (int h = 0; h < n_idx_h; ++h) {
                float dot = 0.0f;
                for (int d = 0; d < idx_dim; d += 4) {
                    uint2 kb = reinterpret_cast<const uint2*>(kp + d)[0];
                    const __nv_bfloat162* kb2 = reinterpret_cast<const __nv_bfloat162*>(&kb);
                    float2 kv0 = __bfloat1622float2(kb2[0]);
                    float2 kv1 = __bfloat1622float2(kb2[1]);
                    float4 qv = reinterpret_cast<const float4*>(&s_q[h][d])[0];
                    dot = fmaf(kv0.x, qv.x, dot);
                    dot = fmaf(kv0.y, qv.y, dot);
                    dot = fmaf(kv1.x, qv.z, dot);
                    dot = fmaf(kv1.y, qv.w, dot);
                }
                if (dot > 0.0f) score += dot;
            }
            cand_scores[out_slot] = score * rsqrtf((float)idx_dim);
            cand_ids[out_slot] = idx;
        } else {
            cand_scores[out_slot] = -1e30f;
            cand_ids[out_slot] = -1;
        }
        return;
    }

    __shared__ float s_q[4][128];
    const float* q_tok = idx_q_normed + (int64_t)tok * n_idx_h * idx_dim;
    for (int idx = tid; idx < n_idx_h * idx_dim; idx += 256) {
        s_q[idx / idx_dim][idx % idx_dim] = q_tok[idx];
    }
    __syncthreads();

    // Keep per-thread Top-4 across interleaved warp striping so clustered hot pools
    // (e.g. system prompt or recent tail) spread evenly across all 256 warps!
    float sv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    int32_t si[4] = {-1, -1, -1, -1};
    float inv_sqrt_d = rsqrtf((float)idx_dim);
    int global_warp = bid * 8 + wid; // 0..255

    for (int b = global_warp + lane * 256; b < n_pools; b += 32 * 256) {
        const __nv_bfloat16* kp = idx_k_pool_cache + (int64_t)b * idx_dim;
        float score = 0.0f;
        for (int h = 0; h < n_idx_h; ++h) {
            float dot = 0.0f;
            for (int d = 0; d < idx_dim; d += 4) {
                uint2 kb = reinterpret_cast<const uint2*>(kp + d)[0];
                const __nv_bfloat162* kb2 = reinterpret_cast<const __nv_bfloat162*>(&kb);
                float2 kv0 = __bfloat1622float2(kb2[0]);
                float2 kv1 = __bfloat1622float2(kb2[1]);
                float4 qv = reinterpret_cast<const float4*>(&s_q[h][d])[0];
                dot = fmaf(kv0.x, qv.x, dot);
                dot = fmaf(kv0.y, qv.y, dot);
                dot = fmaf(kv1.x, qv.z, dot);
                dot = fmaf(kv1.y, qv.w, dot);
            }
            if (dot > 0.0f) score += dot;
        }
        score *= inv_sqrt_d;
        if (score > sv[3]) {
            int pos = 3;
            while (pos > 0 && score > sv[pos - 1]) {
                sv[pos] = sv[pos - 1];
                si[pos] = si[pos - 1];
                --pos;
            }
            sv[pos] = score;
            si[pos] = b;
        }
    }

    // Each of 8 warps emits its Top-8 -> 8*8 = 64 per CTA -> 32*64 = 2048 guaranteed-valid candidates
    int out_base = tok * 2048 + bid * 64 + wid * 8;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float wv = sv[0];
        int32_t wi = si[0];
        qsa_warp_argmax(wv, wi);
        if (lane == 0) {
            cand_scores[out_base + r] = wv;
            cand_ids[out_base + r] = wi;
        }
        if (si[0] == wi && wi >= 0) {
            sv[0] = sv[1]; si[0] = si[1];
            sv[1] = sv[2]; si[1] = si[2];
            sv[2] = sv[3]; si[2] = si[3];
            sv[3] = -1e30f; si[3] = -1;
        }
    }
}

// Stage 3: Select top-512 pools from 2048 candidates (O(1) ~5 us regardless of context length!)
__global__ void qsa_select_from_cands_kernel(
    const float* __restrict__ g_cand_scores,
    const int32_t* __restrict__ g_cand_ids,
    int32_t* __restrict__ top_pool_ids,
    int32_t* __restrict__ n_sel_pools_dev,
    const int32_t* __restrict__ pos_dev,
    int compress_ratio,
    int top_k_budget)
{
    int tok = blockIdx.x;
    int cur_pos = *pos_dev + tok;
    int n_pools = (cur_pos + 1) / compress_ratio;
    int max_top_pools = top_k_budget / compress_ratio; // 512

    if (n_pools <= max_top_pools) {
        if (threadIdx.x == 0) n_sel_pools_dev[tok] = 0;
        return;
    }

    int tid = threadIdx.x; // 256 threads
    int lane = tid & 31;
    int wid = tid >> 5;

    __shared__ float cand_score[2048];
    __shared__ int32_t cand_id[2048];
    __shared__ float s_red[32];
    __shared__ float s_lo, s_hi;
    __shared__ uint32_t s_cnt;

    const float* cs_in = g_cand_scores + tok * 2048;
    const int32_t* ci_in = g_cand_ids + tok * 2048;

    float lmax = -1e30f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int idx = tid * 8 + k;
        float sc = cs_in[idx];
        cand_score[idx] = sc;
        cand_id[idx] = ci_in[idx];
        lmax = fmaxf(lmax, sc);
    }

    lmax = warp_reduce_max(lmax);
    if (lane == 0) s_red[wid] = lmax;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s_red[lane] : -1e30f;
        v = warp_reduce_max(v);
        if (lane == 0) { s_hi = v + 1e-4f; s_lo = -1e-4f; }
    }
    __syncthreads();

    for (int iter = 0; iter < 24; ++iter) {
        float mid = 0.5f * (s_lo + s_hi);
        int c = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (cand_score[tid * 8 + k] >= mid && cand_id[tid * 8 + k] >= 0) c++;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) c += __shfl_xor_sync(0xffffffffu, c, off);
        if (lane == 0) s_red[wid] = (float)c;
        __syncthreads();
        if (tid == 0) {
            int tot = 0;
            for (int w = 0; w < 8; ++w) tot += (int)s_red[w];
            if (tot >= max_top_pools) s_lo = mid;
            else s_hi = mid;
        }
        __syncthreads();
    }

    if (tid == 0) s_cnt = 0;
    __syncthreads();
    float hi_thr = s_hi;
    float lo_thr = s_lo;
    int32_t* out_ids = top_pool_ids + (int64_t)tok * max_top_pools;

    // Pass 1: strictly above s_hi (guaranteed < max_top_pools by binary search invariant)
    for (int k = 0; k < 8; ++k) {
        float sc = cand_score[tid * 8 + k];
        int32_t id = cand_id[tid * 8 + k];
        if (id >= 0 && sc > hi_thr) {
            uint32_t slot = atomicAdd(&s_cnt, 1u);
            if ((int)slot < max_top_pools) out_ids[slot] = id;
        }
    }
    __syncthreads();
    // Pass 2: tie band [s_lo, s_hi] (guaranteed count(>= s_lo) >= max_top_pools)
    for (int k = 0; k < 8; ++k) {
        float sc = cand_score[tid * 8 + k];
        int32_t id = cand_id[tid * 8 + k];
        if (id >= 0 && sc <= hi_thr && sc >= lo_thr) {
            uint32_t slot = atomicAdd(&s_cnt, 1u);
            if ((int)slot < max_top_pools) out_ids[slot] = id;
        }
    }
    __syncthreads();
    // Pass 3: defensive fallback (never leave any output slot uninitialized)
    if ((int)s_cnt < max_top_pools) {
        for (int k = 0; k < 8; ++k) {
            float sc = cand_score[tid * 8 + k];
            int32_t id = cand_id[tid * 8 + k];
            if (id >= 0 && sc < lo_thr) {
                uint32_t slot = atomicAdd(&s_cnt, 1u);
                if ((int)slot < max_top_pools) out_ids[slot] = id;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        int filled = (int)s_cnt;
        if (filled > max_top_pools) filled = max_top_pools;
        n_sel_pools_dev[tok] = filled;
    }
}

// Fused QSA Stage 0: store_k + build_new_pools + prep_q_inplace in ONE launch (deletes 22 launches/pass!)
// Safe whenever n_tokens <= 120 (ring capacity 128 - compress_ratio 4 = 124 -> zero wrap hazard!)
__global__ void qsa_update_and_prep_q_fused_kernel(
    float* __restrict__ idx_q,
    const float* __restrict__ idx_k_raw,
    const float* __restrict__ idx_q_norm_w,
    const float* __restrict__ idx_k_norm_w,
    float* __restrict__ idx_k_raw_cache,
    __nv_bfloat16* __restrict__ idx_k_pool_cache,
    const int32_t* __restrict__ pos_dev,
    int n_idx_h,
    int idx_dim,
    int n_rot,
    float rope_theta,
    float eps,
    int compress_ratio,
    int top_k_budget,
    int n_tokens,
    int max_new_pools)
{
    int bid = blockIdx.x;
    int d = threadIdx.x; // idx_dim = 128
    int pos0 = *pos_dev;

    if (bid < n_tokens) {
        // Part 1: Store K into 128-slot ring buffer
        int pos = pos0 + bid;
        idx_k_raw_cache[(int64_t)(pos & QSA_RAW_RING_MASK) * idx_dim + d] = idx_k_raw[(int64_t)bid * idx_dim + d];
        return;
    }

    if (bid < n_tokens + max_new_pools) {
        // Part 2: Build completed pools directly from idx_k_raw (for >= pos0) and ring cache (for < pos0)!
        int p_idx = bid - n_tokens;
        int first_pool = pos0 / compress_ratio;
        int last_pos = pos0 + n_tokens - 1;
        int b = first_pool + p_idx;
        int block_end = b * compress_ratio + compress_ratio - 1;
        if (block_end > last_pos) return;

        int lane = d & 31;
        int wid = d >> 5;
        __shared__ float smem[8];
        __shared__ float s_k[128];

        float mean = 0.0f;
        int block_start = b * compress_ratio;
        for (int i = 0; i < compress_ratio; ++i) {
            int sp = block_start + i;
            if (sp >= pos0) {
                mean += idx_k_raw[(int64_t)(sp - pos0) * idx_dim + d];
            } else {
                mean += idx_k_raw_cache[(int64_t)(sp & QSA_RAW_RING_MASK) * idx_dim + d];
            }
        }
        mean *= (1.0f / (float)compress_ratio);

        float ss = warp_reduce_sum(mean * mean);
        if (lane == 0) smem[wid] = ss;
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 4) ? smem[lane] : 0.0f;
            v = warp_reduce_sum(v);
            if (lane == 0) smem[0] = rsqrtf(v / (float)idx_dim + eps);
        }
        __syncthreads();

        s_k[d] = mean * smem[0] * idx_k_norm_w[d];
        __syncthreads();

        int half_rot = n_rot >> 1;
        __nv_bfloat16* dst = idx_k_pool_cache + (int64_t)b * idx_dim;
        if (d < half_rot) {
            float theta = (float)block_start * powf(rope_theta, -2.0f * (float)d / (float)n_rot);
            float c, s;
            __sincosf(theta, &s, &c);
            float x0 = s_k[d];
            float x1 = s_k[d + half_rot];
            dst[d]            = __float2bfloat16(x0 * c - x1 * s);
            dst[d + half_rot] = __float2bfloat16(x0 * s + x1 * c);
        } else if (d >= n_rot) {
            dst[d] = __float2bfloat16(s_k[d]);
        }
        return;
    }

    // Part 3: Normalize + RoPE indexer Q in-place (skips immediately when n_pools <= max_top_pools!)
    int tok = bid - (n_tokens + max_new_pools);
    int cur_pos = pos0 + tok;
    int n_pools = (cur_pos + 1) / compress_ratio;
    int max_top_pools = top_k_budget / compress_ratio;
    if (n_pools <= max_top_pools) return;

    int lane = d & 31;
    int wid = d >> 5;
    __shared__ float s_red[8];
    __shared__ float s_q[128];

    int half_rot = n_rot >> 1;
    for (int h = 0; h < n_idx_h; ++h) {
        float* qp = idx_q + ((int64_t)tok * n_idx_h + h) * idx_dim;
        float qv = qp[d];
        float ss = warp_reduce_sum(qv * qv);
        if (lane == 0) s_red[wid] = ss;
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 4) ? s_red[lane] : 0.0f;
            v = warp_reduce_sum(v);
            if (lane == 0) s_red[0] = rsqrtf(v / (float)idx_dim + eps);
        }
        __syncthreads();
        s_q[d] = qv * s_red[0] * idx_q_norm_w[d];
        __syncthreads();
        if (d < half_rot) {
            float theta = (float)cur_pos * powf(rope_theta, -2.0f * (float)d / (float)n_rot);
            float c, s;
            __sincosf(theta, &s, &c);
            float x0 = s_q[d];
            float x1 = s_q[d + half_rot];
            qp[d]            = x0 * c - x1 * s;
            qp[d + half_rot] = x0 * s + x1 * c;
        } else if (d >= n_rot) {
            qp[d] = s_q[d];
        }
        __syncthreads();
    }
}

extern "C" void q4_qsa_indexer_update_and_select(
    float* idx_q_buf,
    const float* idx_k_raw,
    const float* idx_q_norm_w,
    const float* idx_k_norm_w,
    float* idx_k_raw_cache,
    uint16_t* idx_k_pool_cache_bf16,
    int32_t* top_pool_ids,
    int32_t* n_sel_pools_dev,
    float* qsa_cand_scores,
    int32_t* qsa_cand_ids,
    const int32_t* pos_dev,
    int n_idx_h,
    int idx_dim,
    int n_rot,
    float rope_theta,
    float eps,
    int compress_ratio,
    int top_k_budget,
    int n_tokens,
    void* stream)
{
    cudaStream_t s = (cudaStream_t)stream;
    int max_new_pools = (n_tokens / compress_ratio) + 2;
    if (n_tokens <= 504 && idx_dim == 128) {
        int total_blocks = 2 * n_tokens + max_new_pools;
        qsa_update_and_prep_q_fused_kernel<<<total_blocks, idx_dim, 0, s>>>(
            idx_q_buf, idx_k_raw, idx_q_norm_w, idx_k_norm_w,
            idx_k_raw_cache, (__nv_bfloat16*)idx_k_pool_cache_bf16,
            pos_dev, n_idx_h, idx_dim, n_rot, rope_theta, eps,
            compress_ratio, top_k_budget, n_tokens, max_new_pools);
    } else {
        qsa_store_k_kernel<<<n_tokens, idx_dim, 0, s>>>(
            idx_k_raw, idx_k_raw_cache, pos_dev, idx_dim);

        qsa_build_new_pools_kernel<<<max_new_pools, idx_dim, 0, s>>>(
            idx_k_raw_cache, idx_k_norm_w, (__nv_bfloat16*)idx_k_pool_cache_bf16,
            pos_dev, idx_dim, n_rot, rope_theta, eps, compress_ratio, n_tokens);

        qsa_prep_q_inplace_kernel<<<n_tokens, idx_dim, 0, s>>>(
            idx_q_buf, idx_q_norm_w, pos_dev,
            n_idx_h, idx_dim, n_rot, rope_theta, eps, compress_ratio, top_k_budget);
    }

    dim3 g_score(32, n_tokens);
    qsa_score_pools_split_kernel<<<g_score, 256, 0, s>>>(
        idx_q_buf, (const __nv_bfloat16*)idx_k_pool_cache_bf16, qsa_cand_scores, qsa_cand_ids,
        pos_dev, n_idx_h, idx_dim, compress_ratio, top_k_budget);

    qsa_select_from_cands_kernel<<<n_tokens, 256, 0, s>>>(
        qsa_cand_scores, qsa_cand_ids, top_pool_ids, n_sel_pools_dev,
        pos_dev, compress_ratio, top_k_budget);
}

// ---- Multi-Warp FlashDecoding GQA Attention (head_dim=256) + Fused Sigmoid Output Gate ----
__global__ void gqa_flash_attn_gate_d256_kernel(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const int8_t* __restrict__ k_cache,
    const int8_t* __restrict__ v_cache,
    const uint16_t* __restrict__ k_scales,
    const uint16_t* __restrict__ v_scales,
    const int32_t* __restrict__ top_pool_ids,
    const int32_t* __restrict__ pos_dev,
    float* __restrict__ attn_out,
    int8_t* __restrict__ out_qs,
    float* __restrict__ out_ds,
    int n_heads,
    int n_kv_heads,
    int compress_ratio,
    int top_k_budget)
{
    constexpr int D = 256;
    constexpr int N_WARPS = 8;

    int tok = blockIdx.y;
    int h = blockIdx.x;
    int kvh = h / (n_heads / n_kv_heads);
    int cur_pos = *pos_dev + tok;
    int lane = threadIdx.x; // 0..31
    int wid = threadIdx.y;  // 0..7

    const float* q_ptr = q + ((int64_t)tok * n_heads + h) * D;
    const float* g_ptr = gate + ((int64_t)tok * n_heads + h) * D;
    float* o_ptr = attn_out + ((int64_t)tok * n_heads + h) * D;

    float q_reg[8];
    const float4* q4 = reinterpret_cast<const float4*>(q_ptr + lane * 8);
    float4 qa = q4[0], qb = q4[1];
    q_reg[0] = qa.x; q_reg[1] = qa.y; q_reg[2] = qa.z; q_reg[3] = qa.w;
    q_reg[4] = qb.x; q_reg[5] = qb.y; q_reg[6] = qb.z; q_reg[7] = qb.w;

    float o_reg[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float m_val = -1e30f;
    float l_val = 0.0f;
    const float scale = rsqrtf((float)D);

    int n_complete_pools = (cur_pos + 1) / compress_ratio;
    int max_top_pools = top_k_budget / compress_ratio;
    bool use_qsa = (top_pool_ids != nullptr) && (n_complete_pools > max_top_pools);

    int total_steps = use_qsa
        ? (max_top_pools * compress_ratio + ((cur_pos + 1) - n_complete_pools * compress_ratio))
        : (cur_pos + 1);
    int tail_start = n_complete_pools * compress_ratio;
    const int32_t* my_pools = use_qsa ? (top_pool_ids + (int64_t)tok * max_top_pools) : nullptr;

    for (int step = wid; step < total_steps; step += N_WARPS) {
        int p;
        if (!use_qsa) {
            p = step;
        } else if (step < max_top_pools * compress_ratio) {
            int pidx = step / compress_ratio;
            int rem = step % compress_ratio;
            p = my_pools[pidx] * compress_ratio + rem;
        } else {
            p = tail_start + (step - max_top_pools * compress_ratio);
        }

        int64_t scale_idx = (int64_t)p * n_kv_heads + kvh;
        int64_t kv_off = scale_idx * D + lane * 8;
        float k_sc = __half2float(__ushort_as_half(k_scales[scale_idx]));
        uint2 k8 = *reinterpret_cast<const uint2*>(k_cache + kv_off);
        const char4* kb = reinterpret_cast<const char4*>(&k8);

        float dot = 0.0f;
        dot = fmaf(q_reg[0], (float)kb[0].x, dot); dot = fmaf(q_reg[1], (float)kb[0].y, dot);
        dot = fmaf(q_reg[2], (float)kb[0].z, dot); dot = fmaf(q_reg[3], (float)kb[0].w, dot);
        dot = fmaf(q_reg[4], (float)kb[1].x, dot); dot = fmaf(q_reg[5], (float)kb[1].y, dot);
        dot = fmaf(q_reg[6], (float)kb[1].z, dot); dot = fmaf(q_reg[7], (float)kb[1].w, dot);
        float score = warp_reduce_sum(dot) * (scale * k_sc);

        float v_sc = __half2float(__ushort_as_half(v_scales[scale_idx]));
        uint2 v8 = *reinterpret_cast<const uint2*>(v_cache + kv_off);
        const char4* vb = reinterpret_cast<const char4*>(&v8);

        float m_new = fmaxf(m_val, score);
        float alpha = expf(m_val - m_new);
        float pw = expf(score - m_new);
        l_val = l_val * alpha + pw;

        float pw_v = pw * v_sc;
        o_reg[0] = fmaf(pw_v, (float)vb[0].x, o_reg[0] * alpha);
        o_reg[1] = fmaf(pw_v, (float)vb[0].y, o_reg[1] * alpha);
        o_reg[2] = fmaf(pw_v, (float)vb[0].z, o_reg[2] * alpha);
        o_reg[3] = fmaf(pw_v, (float)vb[0].w, o_reg[3] * alpha);
        o_reg[4] = fmaf(pw_v, (float)vb[1].x, o_reg[4] * alpha);
        o_reg[5] = fmaf(pw_v, (float)vb[1].y, o_reg[5] * alpha);
        o_reg[6] = fmaf(pw_v, (float)vb[1].z, o_reg[6] * alpha);
        o_reg[7] = fmaf(pw_v, (float)vb[1].w, o_reg[7] * alpha);
        m_val = m_new;
    }

    __shared__ float sm_m[N_WARPS];
    __shared__ float sm_l[N_WARPS];
    __shared__ float sm_o[N_WARPS][D];

    if (lane == 0) {
        sm_m[wid] = m_val;
        sm_l[wid] = l_val;
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        sm_o[wid][lane * 8 + j] = o_reg[j];
    }
    __syncthreads();

    int d = wid * 32 + lane;
    float global_m = -1e30f;
    #pragma unroll
    for (int w = 0; w < N_WARPS; ++w) {
        global_m = fmaxf(global_m, sm_m[w]);
    }
    float total_l = 0.0f;
    float total_o = 0.0f;
    #pragma unroll
    for (int w = 0; w < N_WARPS; ++w) {
        if (sm_l[w] > 0.0f) {
            float factor = expf(sm_m[w] - global_m);
            total_l += sm_l[w] * factor;
            total_o = fmaf(sm_o[w][d], factor, total_o);
        }
    }
    float out_val = (total_l > 0.0f) ? (total_o / total_l) : 0.0f;
    float gated_val = out_val * sigmoid_f(g_ptr[d]);
    o_ptr[d] = gated_val;
    if (out_qs != nullptr) {
        int64_t out_off = ((int64_t)tok * n_heads + h) * D + d;
        float amax = warp_reduce_max(fabsf(gated_val));
        float sc = amax * (1.0f / 127.0f);
        float isc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        out_qs[out_off] = (int8_t)max(-127, min(127, __float2int_rn(gated_val * isc)));
        if (lane == 0) {
            out_ds[((int64_t)tok * n_heads + h) * 8 + wid] = sc;
        }
    }
}

constexpr int GQA_N_SPLITS = 16;

// Split-KV FlashDecoding stage 1: grid(n_heads, 16, n_tokens) saturates all 128 SMs on 2x4090
__global__ void gqa_flash_attn_splitkv_part_d256_kernel(
    const float* __restrict__ q,
    const int8_t* __restrict__ k_cache,
    const int8_t* __restrict__ v_cache,
    const uint16_t* __restrict__ k_scales,
    const uint16_t* __restrict__ v_scales,
    const int32_t* __restrict__ top_pool_ids,
    const int32_t* __restrict__ pos_dev,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    float* __restrict__ partial_o,
    int n_heads,
    int n_kv_heads,
    int compress_ratio,
    int top_k_budget)
{
    constexpr int D = 256;
    constexpr int N_WARPS = 4;

    int h = blockIdx.x;
    int sp = blockIdx.y;
    int tok = blockIdx.z;
    int kvh = h / (n_heads / n_kv_heads);
    int cur_pos = *pos_dev + tok;
    int lane = threadIdx.x; // 0..31
    int wid = threadIdx.y;  // 0..3
    int slot = (tok * n_heads + h) * GQA_N_SPLITS + sp;

    int n_complete_pools = (cur_pos + 1) / compress_ratio;
    int max_top_pools = top_k_budget / compress_ratio;
    bool use_qsa = (top_pool_ids != nullptr) && (n_complete_pools > max_top_pools);

    int total_steps = use_qsa
        ? (max_top_pools * compress_ratio + ((cur_pos + 1) - n_complete_pools * compress_ratio))
        : (cur_pos + 1);

    int chunk = (total_steps + GQA_N_SPLITS - 1) / GQA_N_SPLITS;
    int s_beg = sp * chunk;
    int s_end = s_beg + chunk;
    if (s_end > total_steps) s_end = total_steps;

    if (s_beg >= s_end) {
        if (wid == 0 && lane == 0) {
            partial_m[slot] = -1e30f;
            partial_l[slot] = 0.0f;
        }
        return;
    }

    const float* q_ptr = q + ((int64_t)tok * n_heads + h) * D;
    float q_reg[8];
    const float4* q4 = reinterpret_cast<const float4*>(q_ptr + lane * 8);
    float4 qa = q4[0], qb = q4[1];
    q_reg[0] = qa.x; q_reg[1] = qa.y; q_reg[2] = qa.z; q_reg[3] = qa.w;
    q_reg[4] = qb.x; q_reg[5] = qb.y; q_reg[6] = qb.z; q_reg[7] = qb.w;

    float o_reg[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float m_val = -1e30f;
    float l_val = 0.0f;
    const float scale = rsqrtf((float)D);

    int tail_start = n_complete_pools * compress_ratio;
    const int32_t* my_pools = use_qsa ? (top_pool_ids + (int64_t)tok * max_top_pools) : nullptr;

    for (int step = s_beg + wid; step < s_end; step += N_WARPS) {
        int p;
        if (!use_qsa) {
            p = step;
        } else if (step < max_top_pools * compress_ratio) {
            int pidx = step / compress_ratio;
            int rem = step % compress_ratio;
            p = my_pools[pidx] * compress_ratio + rem;
        } else {
            p = tail_start + (step - max_top_pools * compress_ratio);
        }

        int64_t scale_idx = (int64_t)p * n_kv_heads + kvh;
        int64_t kv_off = scale_idx * D + lane * 8;
        float k_sc = __half2float(__ushort_as_half(k_scales[scale_idx]));
        uint2 k8 = *reinterpret_cast<const uint2*>(k_cache + kv_off);
        const char4* kb = reinterpret_cast<const char4*>(&k8);

        float dot = 0.0f;
        dot = fmaf(q_reg[0], (float)kb[0].x, dot); dot = fmaf(q_reg[1], (float)kb[0].y, dot);
        dot = fmaf(q_reg[2], (float)kb[0].z, dot); dot = fmaf(q_reg[3], (float)kb[0].w, dot);
        dot = fmaf(q_reg[4], (float)kb[1].x, dot); dot = fmaf(q_reg[5], (float)kb[1].y, dot);
        dot = fmaf(q_reg[6], (float)kb[1].z, dot); dot = fmaf(q_reg[7], (float)kb[1].w, dot);
        float score = warp_reduce_sum(dot) * (scale * k_sc);

        float v_sc = __half2float(__ushort_as_half(v_scales[scale_idx]));
        uint2 v8 = *reinterpret_cast<const uint2*>(v_cache + kv_off);
        const char4* vb = reinterpret_cast<const char4*>(&v8);

        float m_new = fmaxf(m_val, score);
        float alpha = expf(m_val - m_new);
        float pw = expf(score - m_new);
        l_val = l_val * alpha + pw;

        float pw_v = pw * v_sc;
        o_reg[0] = fmaf(pw_v, (float)vb[0].x, o_reg[0] * alpha);
        o_reg[1] = fmaf(pw_v, (float)vb[0].y, o_reg[1] * alpha);
        o_reg[2] = fmaf(pw_v, (float)vb[0].z, o_reg[2] * alpha);
        o_reg[3] = fmaf(pw_v, (float)vb[0].w, o_reg[3] * alpha);
        o_reg[4] = fmaf(pw_v, (float)vb[1].x, o_reg[4] * alpha);
        o_reg[5] = fmaf(pw_v, (float)vb[1].y, o_reg[5] * alpha);
        o_reg[6] = fmaf(pw_v, (float)vb[1].z, o_reg[6] * alpha);
        o_reg[7] = fmaf(pw_v, (float)vb[1].w, o_reg[7] * alpha);
        m_val = m_new;
    }

    __shared__ float sm_m[N_WARPS];
    __shared__ float sm_l[N_WARPS];
    __shared__ float sm_o[N_WARPS][D];

    if (lane == 0) {
        sm_m[wid] = m_val;
        sm_l[wid] = l_val;
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        sm_o[wid][lane * 8 + j] = o_reg[j];
    }
    __syncthreads();

    float global_m = -1e30f;
    #pragma unroll
    for (int w = 0; w < N_WARPS; ++w) {
        global_m = fmaxf(global_m, sm_m[w]);
    }

    float total_l = 0.0f;
    float w_factor[N_WARPS];
    #pragma unroll
    for (int w = 0; w < N_WARPS; ++w) {
        if (sm_l[w] > 0.0f) {
            float f = expf(sm_m[w] - global_m);
            w_factor[w] = f;
            total_l += sm_l[w] * f;
        } else {
            w_factor[w] = 0.0f;
        }
    }

    if (wid == 0 && lane == 0) {
        partial_m[slot] = global_m;
        partial_l[slot] = total_l;
    }

    float* dst_o = partial_o + (int64_t)slot * D;
    int tid = wid * 32 + lane;
    #pragma unroll
    for (int d = tid; d < D; d += 128) {
        float acc = 0.0f;
        #pragma unroll
        for (int w = 0; w < N_WARPS; ++w) {
            acc = fmaf(sm_o[w][d], w_factor[w], acc);
        }
        dst_o[d] = acc;
    }
}

// Split-KV FlashDecoding stage 2: combine 16 splits + apply sigmoid output gate
__global__ void gqa_flash_attn_splitkv_combine_d256_kernel(
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const float* __restrict__ partial_o,
    const float* __restrict__ gate,
    float* __restrict__ attn_out,
    int8_t* __restrict__ out_qs,
    float* __restrict__ out_ds,
    int n_heads)
{
    constexpr int D = 256;
    int h = blockIdx.x;
    int tok = blockIdx.y;
    int d = threadIdx.x; // 0..255
    int lane = d & 31;
    int wid = d >> 5;
    int base_slot = (tok * n_heads + h) * GQA_N_SPLITS;

    __shared__ float sm_m[GQA_N_SPLITS];
    __shared__ float sm_l[GQA_N_SPLITS];
    if (d < GQA_N_SPLITS) {
        sm_m[d] = partial_m[base_slot + d];
        sm_l[d] = partial_l[base_slot + d];
    }
    __syncthreads();

    float global_m = -1e30f;
    #pragma unroll
    for (int sp = 0; sp < GQA_N_SPLITS; ++sp) {
        global_m = fmaxf(global_m, sm_m[sp]);
    }

    float total_l = 0.0f;
    float total_o = 0.0f;
    #pragma unroll
    for (int sp = 0; sp < GQA_N_SPLITS; ++sp) {
        if (sm_l[sp] > 0.0f) {
            float factor = expf(sm_m[sp] - global_m);
            total_l += sm_l[sp] * factor;
            total_o = fmaf(partial_o[(int64_t)(base_slot + sp) * D + d], factor, total_o);
        }
    }

    int64_t out_off = ((int64_t)tok * n_heads + h) * D + d;
    float out_val = (total_l > 0.0f) ? (total_o / total_l) : 0.0f;
    float gated_val = out_val * sigmoid_f(gate[out_off]);
    attn_out[out_off] = gated_val;
    if (out_qs != nullptr) {
        float amax = warp_reduce_max(fabsf(gated_val));
        float sc = amax * (1.0f / 127.0f);
        float isc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        out_qs[out_off] = (int8_t)max(-127, min(127, __float2int_rn(gated_val * isc)));
        if (lane == 0) {
            out_ds[((int64_t)tok * n_heads + h) * 8 + wid] = sc;
        }
    }
}

// ---- 8-Head GQA-Grouped FlashDecoding (head_dim=256, G=8): 8x fewer KV/PCIe reads! ----
// Each block processes all 8 query heads sharing one KV head (warp wid = head kvh*8 + wid),
// cooperatively staging TILE=8 KV tokens into 4 KiB SMEM once and reusing them across all 8 heads.
__global__ void gqa_flash_attn_gate_gqa8_d256_kernel(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const int8_t* __restrict__ k_cache,
    const int8_t* __restrict__ v_cache,
    const uint16_t* __restrict__ k_scales,
    const uint16_t* __restrict__ v_scales,
    const int32_t* __restrict__ top_pool_ids,
    const int32_t* __restrict__ pos_dev,
    float* __restrict__ attn_out,
    int8_t* __restrict__ out_qs,
    float* __restrict__ out_ds,
    int n_heads,
    int n_kv_heads,
    int compress_ratio,
    int top_k_budget)
{
    constexpr int D = 256;
    constexpr int TILE = 8;

    int kvh = blockIdx.x;
    int tok = blockIdx.y;
    int lane = threadIdx.x; // 0..31
    int wid = threadIdx.y;  // 0..7 (one warp per GQA query head)
    int h = kvh * 8 + wid;
    int cur_pos = *pos_dev + tok;

    const float* q_ptr = q + ((int64_t)tok * n_heads + h) * D;
    const float* g_ptr = gate + ((int64_t)tok * n_heads + h) * D;
    float* o_ptr = attn_out + ((int64_t)tok * n_heads + h) * D;

    float q_reg[8];
    const float4* q4 = reinterpret_cast<const float4*>(q_ptr + lane * 8);
    float4 qa = q4[0], qb = q4[1];
    q_reg[0] = qa.x; q_reg[1] = qa.y; q_reg[2] = qa.z; q_reg[3] = qa.w;
    q_reg[4] = qb.x; q_reg[5] = qb.y; q_reg[6] = qb.z; q_reg[7] = qb.w;

    float o_reg[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float m_val = -1e30f;
    float l_val = 0.0f;
    const float scale = rsqrtf((float)D);

    int n_complete_pools = (cur_pos + 1) / compress_ratio;
    int max_top_pools = top_k_budget / compress_ratio;
    bool use_qsa = (top_pool_ids != nullptr) && (n_complete_pools > max_top_pools);

    int total_steps = use_qsa
        ? (max_top_pools * compress_ratio + ((cur_pos + 1) - n_complete_pools * compress_ratio))
        : (cur_pos + 1);
    int tail_start = n_complete_pools * compress_ratio;
    const int32_t* my_pools = use_qsa ? (top_pool_ids + (int64_t)tok * max_top_pools) : nullptr;

    __shared__ uint2 sm_k[TILE][32];
    __shared__ uint2 sm_v[TILE][32];
    __shared__ float sm_ks[TILE];
    __shared__ float sm_vs[TILE];

    for (int base = 0; base < total_steps; base += TILE) {
        int n_tile = min(TILE, total_steps - base);
        if (wid < n_tile) {
            int step = base + wid;
            int p;
            if (!use_qsa) {
                p = step;
            } else if (step < max_top_pools * compress_ratio) {
                int pidx = step / compress_ratio;
                int rem = step % compress_ratio;
                p = my_pools[pidx] * compress_ratio + rem;
            } else {
                p = tail_start + (step - max_top_pools * compress_ratio);
            }
            int64_t scale_idx = (int64_t)p * n_kv_heads + kvh;
            int64_t kv_off = scale_idx * D + lane * 8;
            sm_k[wid][lane] = *reinterpret_cast<const uint2*>(k_cache + kv_off);
            sm_v[wid][lane] = *reinterpret_cast<const uint2*>(v_cache + kv_off);
            if (lane == 0) {
                sm_ks[wid] = __half2float(__ushort_as_half(k_scales[scale_idx])) * scale;
                sm_vs[wid] = __half2float(__ushort_as_half(v_scales[scale_idx]));
            }
        }
        __syncthreads();

        for (int t = 0; t < n_tile; ++t) {
            uint2 k8 = sm_k[t][lane];
            const char4* kb = reinterpret_cast<const char4*>(&k8);
            float dot = 0.0f;
            dot = fmaf(q_reg[0], (float)kb[0].x, dot); dot = fmaf(q_reg[1], (float)kb[0].y, dot);
            dot = fmaf(q_reg[2], (float)kb[0].z, dot); dot = fmaf(q_reg[3], (float)kb[0].w, dot);
            dot = fmaf(q_reg[4], (float)kb[1].x, dot); dot = fmaf(q_reg[5], (float)kb[1].y, dot);
            dot = fmaf(q_reg[6], (float)kb[1].z, dot); dot = fmaf(q_reg[7], (float)kb[1].w, dot);
            float score = warp_reduce_sum(dot) * sm_ks[t];

            uint2 v8 = sm_v[t][lane];
            const char4* vb = reinterpret_cast<const char4*>(&v8);
            float m_new = fmaxf(m_val, score);
            float alpha = expf(m_val - m_new);
            float pw = expf(score - m_new);
            l_val = l_val * alpha + pw;

            float pw_v = pw * sm_vs[t];
            o_reg[0] = fmaf(pw_v, (float)vb[0].x, o_reg[0] * alpha);
            o_reg[1] = fmaf(pw_v, (float)vb[0].y, o_reg[1] * alpha);
            o_reg[2] = fmaf(pw_v, (float)vb[0].z, o_reg[2] * alpha);
            o_reg[3] = fmaf(pw_v, (float)vb[0].w, o_reg[3] * alpha);
            o_reg[4] = fmaf(pw_v, (float)vb[1].x, o_reg[4] * alpha);
            o_reg[5] = fmaf(pw_v, (float)vb[1].y, o_reg[5] * alpha);
            o_reg[6] = fmaf(pw_v, (float)vb[1].z, o_reg[6] * alpha);
            o_reg[7] = fmaf(pw_v, (float)vb[1].w, o_reg[7] * alpha);
            m_val = m_new;
        }
        __syncthreads();
    }

    float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    const float4* g4 = reinterpret_cast<const float4*>(g_ptr + lane * 8);
    float4 ga = g4[0], gb = g4[1];
    float gv[8];
    gv[0] = (o_reg[0] * inv_l) * sigmoid_f(ga.x);
    gv[1] = (o_reg[1] * inv_l) * sigmoid_f(ga.y);
    gv[2] = (o_reg[2] * inv_l) * sigmoid_f(ga.z);
    gv[3] = (o_reg[3] * inv_l) * sigmoid_f(ga.w);
    gv[4] = (o_reg[4] * inv_l) * sigmoid_f(gb.x);
    gv[5] = (o_reg[5] * inv_l) * sigmoid_f(gb.y);
    gv[6] = (o_reg[6] * inv_l) * sigmoid_f(gb.z);
    gv[7] = (o_reg[7] * inv_l) * sigmoid_f(gb.w);

    float4* o4 = reinterpret_cast<float4*>(o_ptr + lane * 8);
    o4[0] = make_float4(gv[0], gv[1], gv[2], gv[3]);
    o4[1] = make_float4(gv[4], gv[5], gv[6], gv[7]);

    if (out_qs != nullptr) {
        // 4 consecutive lanes (lane & 3 = 0..3) hold exactly 32 consecutive elements -> 1 Q8_1 block!
        float amax = fmaxf(
            fmaxf(fmaxf(fabsf(gv[0]), fabsf(gv[1])), fmaxf(fabsf(gv[2]), fabsf(gv[3]))),
            fmaxf(fmaxf(fabsf(gv[4]), fabsf(gv[5])), fmaxf(fabsf(gv[6]), fabsf(gv[7]))));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        float sc = amax * (1.0f / 127.0f);
        float isc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int64_t out_off = ((int64_t)tok * n_heads + h) * D + lane * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            out_qs[out_off + j] = (int8_t)max(-127, min(127, __float2int_rn(gv[j] * isc)));
        }
        if ((lane & 3) == 0) {
            out_ds[((int64_t)tok * n_heads + h) * 8 + (lane >> 2)] = sc;
        }
    }
}

// Split-KV GQA-8 stage 1: grid(n_kv_heads, 16, n_tokens), block(32, 8) -> 8x fewer KV/PCIe reads on decode!
__global__ void gqa_flash_attn_splitkv_gqa8_part_d256_kernel(
    const float* __restrict__ q,
    const int8_t* __restrict__ k_cache,
    const int8_t* __restrict__ v_cache,
    const uint16_t* __restrict__ k_scales,
    const uint16_t* __restrict__ v_scales,
    const int32_t* __restrict__ top_pool_ids,
    const int32_t* __restrict__ pos_dev,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    float* __restrict__ partial_o,
    int n_heads,
    int n_kv_heads,
    int compress_ratio,
    int top_k_budget)
{
    constexpr int D = 256;
    constexpr int TILE = 8;

    int kvh = blockIdx.x;
    int sp = blockIdx.y;
    int tok = blockIdx.z;
    int lane = threadIdx.x; // 0..31
    int wid = threadIdx.y;  // 0..7
    int h = kvh * 8 + wid;
    int cur_pos = *pos_dev + tok;
    int slot = (tok * n_heads + h) * GQA_N_SPLITS + sp;

    int n_complete_pools = (cur_pos + 1) / compress_ratio;
    int max_top_pools = top_k_budget / compress_ratio;
    bool use_qsa = (top_pool_ids != nullptr) && (n_complete_pools > max_top_pools);

    int total_steps = use_qsa
        ? (max_top_pools * compress_ratio + ((cur_pos + 1) - n_complete_pools * compress_ratio))
        : (cur_pos + 1);

    int chunk = (total_steps + GQA_N_SPLITS - 1) / GQA_N_SPLITS;
    int s_beg = sp * chunk;
    int s_end = s_beg + chunk;
    if (s_end > total_steps) s_end = total_steps;

    if (s_beg >= s_end) {
        if (lane == 0) {
            partial_m[slot] = -1e30f;
            partial_l[slot] = 0.0f;
        }
        return;
    }

    const float* q_ptr = q + ((int64_t)tok * n_heads + h) * D;
    float q_reg[8];
    const float4* q4 = reinterpret_cast<const float4*>(q_ptr + lane * 8);
    float4 qa = q4[0], qb = q4[1];
    q_reg[0] = qa.x; q_reg[1] = qa.y; q_reg[2] = qa.z; q_reg[3] = qa.w;
    q_reg[4] = qb.x; q_reg[5] = qb.y; q_reg[6] = qb.z; q_reg[7] = qb.w;

    float o_reg[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float m_val = -1e30f;
    float l_val = 0.0f;
    const float scale = rsqrtf((float)D);

    int tail_start = n_complete_pools * compress_ratio;
    const int32_t* my_pools = use_qsa ? (top_pool_ids + (int64_t)tok * max_top_pools) : nullptr;

    __shared__ uint2 sm_k[TILE][32];
    __shared__ uint2 sm_v[TILE][32];
    __shared__ float sm_ks[TILE];
    __shared__ float sm_vs[TILE];

    for (int base = s_beg; base < s_end; base += TILE) {
        int n_tile = min(TILE, s_end - base);
        if (wid < n_tile) {
            int step = base + wid;
            int p;
            if (!use_qsa) {
                p = step;
            } else if (step < max_top_pools * compress_ratio) {
                int pidx = step / compress_ratio;
                int rem = step % compress_ratio;
                p = my_pools[pidx] * compress_ratio + rem;
            } else {
                p = tail_start + (step - max_top_pools * compress_ratio);
            }
            int64_t scale_idx = (int64_t)p * n_kv_heads + kvh;
            int64_t kv_off = scale_idx * D + lane * 8;
            sm_k[wid][lane] = *reinterpret_cast<const uint2*>(k_cache + kv_off);
            sm_v[wid][lane] = *reinterpret_cast<const uint2*>(v_cache + kv_off);
            if (lane == 0) {
                sm_ks[wid] = __half2float(__ushort_as_half(k_scales[scale_idx])) * scale;
                sm_vs[wid] = __half2float(__ushort_as_half(v_scales[scale_idx]));
            }
        }
        __syncthreads();

        for (int t = 0; t < n_tile; ++t) {
            uint2 k8 = sm_k[t][lane];
            const char4* kb = reinterpret_cast<const char4*>(&k8);
            float dot = 0.0f;
            dot = fmaf(q_reg[0], (float)kb[0].x, dot); dot = fmaf(q_reg[1], (float)kb[0].y, dot);
            dot = fmaf(q_reg[2], (float)kb[0].z, dot); dot = fmaf(q_reg[3], (float)kb[0].w, dot);
            dot = fmaf(q_reg[4], (float)kb[1].x, dot); dot = fmaf(q_reg[5], (float)kb[1].y, dot);
            dot = fmaf(q_reg[6], (float)kb[1].z, dot); dot = fmaf(q_reg[7], (float)kb[1].w, dot);
            float score = warp_reduce_sum(dot) * sm_ks[t];

            uint2 v8 = sm_v[t][lane];
            const char4* vb = reinterpret_cast<const char4*>(&v8);
            float m_new = fmaxf(m_val, score);
            float alpha = expf(m_val - m_new);
            float pw = expf(score - m_new);
            l_val = l_val * alpha + pw;

            float pw_v = pw * sm_vs[t];
            o_reg[0] = fmaf(pw_v, (float)vb[0].x, o_reg[0] * alpha);
            o_reg[1] = fmaf(pw_v, (float)vb[0].y, o_reg[1] * alpha);
            o_reg[2] = fmaf(pw_v, (float)vb[0].z, o_reg[2] * alpha);
            o_reg[3] = fmaf(pw_v, (float)vb[0].w, o_reg[3] * alpha);
            o_reg[4] = fmaf(pw_v, (float)vb[1].x, o_reg[4] * alpha);
            o_reg[5] = fmaf(pw_v, (float)vb[1].y, o_reg[5] * alpha);
            o_reg[6] = fmaf(pw_v, (float)vb[1].z, o_reg[6] * alpha);
            o_reg[7] = fmaf(pw_v, (float)vb[1].w, o_reg[7] * alpha);
            m_val = m_new;
        }
        __syncthreads();
    }

    if (lane == 0) {
        partial_m[slot] = m_val;
        partial_l[slot] = l_val;
    }
    float4* dst_o4 = reinterpret_cast<float4*>(partial_o + (int64_t)slot * D + lane * 8);
    dst_o4[0] = make_float4(o_reg[0], o_reg[1], o_reg[2], o_reg[3]);
    dst_o4[1] = make_float4(o_reg[4], o_reg[5], o_reg[6], o_reg[7]);
}

extern "C" void q4_gqa_attention_and_gate_q8(
    const float* q,
    const float* gate,
    const int8_t* k_cache_q8,
    const int8_t* v_cache_q8,
    const uint16_t* k_scales_f16,
    const uint16_t* v_scales_f16,
    const int32_t* top_pool_ids,
    const int32_t* pos_dev,
    float* attn_out,
    int8_t* out_qs,
    float* out_ds,
    float* split_scratch,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int compress_ratio,
    int top_k_budget,
    int n_tokens,
    void* stream)
{
    (void)head_dim;
    cudaStream_t s = (cudaStream_t)stream;
    bool use_gqa8 = (n_kv_heads > 0) && (n_heads == n_kv_heads * 8);
    if (split_scratch != nullptr && n_tokens <= 4) {
        int total_slots = n_tokens * n_heads * GQA_N_SPLITS;
        float* partial_m = split_scratch;
        float* partial_l = split_scratch + total_slots;
        float* partial_o = split_scratch + 2 * total_slots;
        if (use_gqa8) {
            dim3 p_block(32, 8);
            dim3 p_grid(n_kv_heads, GQA_N_SPLITS, n_tokens);
            gqa_flash_attn_splitkv_gqa8_part_d256_kernel<<<p_grid, p_block, 0, s>>>(
                q, k_cache_q8, v_cache_q8, k_scales_f16, v_scales_f16,
                top_pool_ids, pos_dev, partial_m, partial_l, partial_o,
                n_heads, n_kv_heads, compress_ratio, top_k_budget);
        } else {
            dim3 p_block(32, 4);
            dim3 p_grid(n_heads, GQA_N_SPLITS, n_tokens);
            gqa_flash_attn_splitkv_part_d256_kernel<<<p_grid, p_block, 0, s>>>(
                q, k_cache_q8, v_cache_q8, k_scales_f16, v_scales_f16,
                top_pool_ids, pos_dev, partial_m, partial_l, partial_o,
                n_heads, n_kv_heads, compress_ratio, top_k_budget);
        }
        dim3 c_grid(n_heads, n_tokens);
        gqa_flash_attn_splitkv_combine_d256_kernel<<<c_grid, 256, 0, s>>>(
            partial_m, partial_l, partial_o, gate, attn_out, out_qs, out_ds, n_heads);
    } else if (use_gqa8) {
        dim3 block(32, 8);
        dim3 grid(n_kv_heads, n_tokens);
        gqa_flash_attn_gate_gqa8_d256_kernel<<<grid, block, 0, s>>>(
            q, gate, k_cache_q8, v_cache_q8, k_scales_f16, v_scales_f16,
            top_pool_ids, pos_dev, attn_out, out_qs, out_ds, n_heads, n_kv_heads, compress_ratio, top_k_budget);
    } else {
        dim3 block(32, 8);
        dim3 grid(n_heads, n_tokens);
        gqa_flash_attn_gate_d256_kernel<<<grid, block, 0, s>>>(
            q, gate, k_cache_q8, v_cache_q8, k_scales_f16, v_scales_f16,
            top_pool_ids, pos_dev, attn_out, out_qs, out_ds, n_heads, n_kv_heads, compress_ratio, top_k_budget);
    }
}

extern "C" void q4_gqa_attention_and_gate(
    const float* q,
    const float* gate,
    const int8_t* k_cache_q8,
    const int8_t* v_cache_q8,
    const uint16_t* k_scales_f16,
    const uint16_t* v_scales_f16,
    const int32_t* top_pool_ids,
    const int32_t* pos_dev,
    float* attn_out,
    float* split_scratch,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int compress_ratio,
    int top_k_budget,
    int n_tokens,
    void* stream)
{
    q4_gqa_attention_and_gate_q8(
        q, gate, k_cache_q8, v_cache_q8, k_scales_f16, v_scales_f16,
        top_pool_ids, pos_dev, attn_out, nullptr, nullptr, split_scratch,
        n_heads, n_kv_heads, head_dim, compress_ratio, top_k_budget, n_tokens, stream);
}
