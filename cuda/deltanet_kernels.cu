#include "api.h"
#include "common.cuh"

// Fused 3-in-1 DeltaNet Prep Kernel (head_dim == 128):
//   - Blocks [0 .. n_k_heads-1]:               Q causal conv1d + SiLU + register L2-norm + conv_state shift
//   - Blocks [n_k_heads .. 2*n_k_heads-1]:     K causal conv1d + SiLU + register L2-norm + conv_state shift
//   - Blocks [2*n_k_heads .. 2*n_k+n_v - 1]:   V causal conv1d + SiLU + conv_state shift + Z copy
//   - Block  [2*n_k_heads + n_v_heads]:        beta = sigmoid(ba[0..H_v]), g = ssm_a * softplus(ba[H_v..] + dt_bias)
__global__ void deltanet_conv_norm_beta_s128_kernel(
    const float* __restrict__ qkvz,
    const float* __restrict__ beta_alpha,
    const float* __restrict__ conv_w,
    const float* __restrict__ ssm_dt_bias,
    const float* __restrict__ ssm_a,
    float* __restrict__ conv_state,
    float* __restrict__ snap_conv,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    float* __restrict__ z_out,
    float* __restrict__ g_out,
    float* __restrict__ beta_out,
    int n_k_heads,
    int n_v_heads,
    int n_tokens,
    float eps)
{
    int b = blockIdx.x;
    int lane = threadIdx.x; // 32 lanes, 4 elems/lane for head_dim=128
    int key_dim = n_k_heads * 128;
    int value_dim = n_v_heads * 128;
    int conv_dim = 2 * key_dim + value_dim;
    int stride = conv_dim + value_dim;
    int total_heads = 2 * n_k_heads + n_v_heads;

    if (b < total_heads) {
        int ch0 = b * 128;
        float w0[4], w1[4], w2[4], w3[4];
        float h0[4], h1[4], h2[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int ch = ch0 + r * 32 + lane;
            w0[r] = conv_w[(int64_t)ch * 4 + 0];
            w1[r] = conv_w[(int64_t)ch * 4 + 1];
            w2[r] = conv_w[(int64_t)ch * 4 + 2];
            w3[r] = conv_w[(int64_t)ch * 4 + 3];
            h0[r] = conv_state[0 * (int64_t)conv_dim + ch];
            h1[r] = conv_state[1 * (int64_t)conv_dim + ch];
            h2[r] = conv_state[2 * (int64_t)conv_dim + ch];
        }

        if (b < 2 * n_k_heads) {
            bool is_k = (b >= n_k_heads);
            int kh = is_k ? (b - n_k_heads) : b;
            float* dst_base = is_k ? k_out : q_out;

            for (int t = 0; t < n_tokens; ++t) {
                float y[4];
                float sq = 0.0f;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    int ch = ch0 + r * 32 + lane;
                    float cur = qkvz[(int64_t)t * stride + ch];
                    float yv = silu_f(w0[r] * h0[r] + w1[r] * h1[r] + w2[r] * h2[r] + w3[r] * cur);
                    h0[r] = h1[r];
                    h1[r] = h2[r];
                    h2[r] = cur;
                    y[r] = yv;
                    sq = fmaf(yv, yv, sq);
                }
                sq = warp_reduce_sum(sq);
                float inv = rsqrtf(sq + eps);
                float* dp = dst_base + ((int64_t)t * n_k_heads + kh) * 128;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    dp[r * 32 + lane] = y[r] * inv;
                }
                if (snap_conv != nullptr && t < n_tokens - 1) {
                    float* sc = snap_conv + (int64_t)t * 3 * conv_dim;
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        int ch = ch0 + r * 32 + lane;
                        sc[0 * (int64_t)conv_dim + ch] = h0[r];
                        sc[1 * (int64_t)conv_dim + ch] = h1[r];
                        sc[2 * (int64_t)conv_dim + ch] = h2[r];
                    }
                }
            }
        } else {
            int vh = b - 2 * n_k_heads;
            for (int t = 0; t < n_tokens; ++t) {
                float* vp = v_out + ((int64_t)t * n_v_heads + vh) * 128;
                float* zp = z_out + ((int64_t)t * n_v_heads + vh) * 128;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    int d = r * 32 + lane;
                    int ch = ch0 + d;
                    float cur = qkvz[(int64_t)t * stride + ch];
                    float yv = silu_f(w0[r] * h0[r] + w1[r] * h1[r] + w2[r] * h2[r] + w3[r] * cur);
                    h0[r] = h1[r];
                    h1[r] = h2[r];
                    h2[r] = cur;
                    vp[d] = yv;
                    zp[d] = qkvz[(int64_t)t * stride + conv_dim + vh * 128 + d];
                }
                if (snap_conv != nullptr && t < n_tokens - 1) {
                    float* sc = snap_conv + (int64_t)t * 3 * conv_dim;
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        int ch = ch0 + r * 32 + lane;
                        sc[0 * (int64_t)conv_dim + ch] = h0[r];
                        sc[1 * (int64_t)conv_dim + ch] = h1[r];
                        sc[2 * (int64_t)conv_dim + ch] = h2[r];
                    }
                }
            }
        }

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int ch = ch0 + r * 32 + lane;
            conv_state[0 * (int64_t)conv_dim + ch] = h0[r];
            conv_state[1 * (int64_t)conv_dim + ch] = h1[r];
            conv_state[2 * (int64_t)conv_dim + ch] = h2[r];
        }
    } else if (lane < n_v_heads) {
        for (int t = 0; t < n_tokens; ++t) {
            int64_t ba_off = (int64_t)t * (2 * n_v_heads);
            float bv = beta_alpha[ba_off + lane];
            float av = beta_alpha[ba_off + n_v_heads + lane];
            int64_t out_off = (int64_t)t * n_v_heads + lane;
            beta_out[out_off] = sigmoid_f(bv);
            g_out[out_off] = ssm_a[lane] * softplus_f(av + ssm_dt_bias[lane]);
        }
    }
}

extern "C" void q4_deltanet_conv_and_prep(
    const float* qkvz,
    const float* beta_alpha,
    const float* conv_w,
    const float* ssm_dt_bias,
    const float* ssm_a,
    float* conv_state,
    float* snap_conv,
    float* q_out,
    float* k_out,
    float* v_out,
    float* z_out,
    float* g_out,
    float* beta_out,
    int n_k_heads,
    int n_v_heads,
    int /*head_dim*/,
    int n_tokens,
    float eps,
    void* stream)
{
    int grid = 2 * n_k_heads + n_v_heads + 1;
    deltanet_conv_norm_beta_s128_kernel<<<grid, 32, 0, (cudaStream_t)stream>>>(
        qkvz, beta_alpha, conv_w, ssm_dt_bias, ssm_a, conv_state, snap_conv,
        q_out, k_out, v_out, z_out, g_out, beta_out,
        n_k_heads, n_v_heads, n_tokens, eps);
}

// Register-resident FP32 Gated DeltaNet Recurrence for S = 128
__global__ void deltanet_recurrence_s128_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    float* __restrict__ ssm_state,
    float* __restrict__ snap_ssm,
    float* __restrict__ out,
    int n_k_heads,
    int n_v_heads,
    int n_tokens)
{
    constexpr int S = 128;
    constexpr int COLS_PER_WARP = 4;
    constexpr int LANES_PER_COL = 32 / COLS_PER_WARP; // 8
    constexpr int ROWS_PER_LANE = S / LANES_PER_COL;  // 16

    int vh = blockIdx.x;
    int kh = vh % n_k_heads;
    int lane = threadIdx.x;
    int col_in_warp = lane / LANES_PER_COL;
    int lane_in_col = lane % LANES_PER_COL;
    int col = (blockIdx.y * blockDim.y + threadIdx.y) * COLS_PER_WARP + col_in_warp;
    if (col >= S) return;

    float* st = ssm_state + ((int64_t)vh * S + col) * S;
    float s_reg[ROWS_PER_LANE];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_LANE; ++r) {
        s_reg[r] = st[r * LANES_PER_COL + lane_in_col];
    }

    const float scale = rsqrtf((float)S);

    for (int t = 0; t < n_tokens; ++t) {
        const float* qt = q + ((int64_t)t * n_k_heads + kh) * S;
        const float* kt = k + ((int64_t)t * n_k_heads + kh) * S;
        const float* vt = v + ((int64_t)t * n_v_heads + vh) * S;
        float g_val = expf(g[(int64_t)t * n_v_heads + vh]);
        float b_val = beta[(int64_t)t * n_v_heads + vh];
        float v_col = vt[col];

        float k_reg[ROWS_PER_LANE];
        float q_reg[ROWS_PER_LANE];
        float kv_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < ROWS_PER_LANE; ++r) {
            int i = r * LANES_PER_COL + lane_in_col;
            k_reg[r] = kt[i];
            q_reg[r] = qt[i];
            kv_part = fmaf(s_reg[r], k_reg[r], kv_part);
        }
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            kv_part += __shfl_xor_sync(0xffffffffu, kv_part, off);
        }
        float delta_col = (v_col - g_val * kv_part) * b_val;

        float attn_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < ROWS_PER_LANE; ++r) {
            s_reg[r] = fmaf(k_reg[r], delta_col, g_val * s_reg[r]);
            attn_part = fmaf(s_reg[r], q_reg[r], attn_part);
        }
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            attn_part += __shfl_xor_sync(0xffffffffu, attn_part, off);
        }
        if (lane_in_col == 0) {
            out[((int64_t)t * n_v_heads + vh) * S + col] = attn_part * scale;
        }
        if (snap_ssm != nullptr && t < n_tokens - 1) {
            float* ss_dst = snap_ssm + (int64_t)t * n_v_heads * S * S + ((int64_t)vh * S + col) * S;
            #pragma unroll
            for (int r = 0; r < ROWS_PER_LANE; ++r) {
                ss_dst[r * LANES_PER_COL + lane_in_col] = s_reg[r];
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < ROWS_PER_LANE; ++r) {
        st[r * LANES_PER_COL + lane_in_col] = s_reg[r];
    }
}

// Fused RMSNorm(out, ssm_norm_w, eps) * sigmoid(z) + optional Q8_1 quantization directly in registers!
__global__ void deltanet_norm_sigmoid_gate_kernel(
    float* __restrict__ out,
    const float* __restrict__ z,
    const float* __restrict__ ssm_norm_w,
    int8_t* __restrict__ out_qs, // nullable: if non-null, writes Q8_1 SOA directly!
    float* __restrict__ out_ds,  // nullable
    int n_v_heads,
    int head_dim,
    float eps)
{
    int tok = blockIdx.y;
    int vh = blockIdx.x;
    int lane = threadIdx.x;
    int64_t base = ((int64_t)tok * n_v_heads + vh) * head_dim;

    float v_reg[4];
    float ss = 0.0f;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        float v = out[base + b * 32 + lane];
        v_reg[b] = v;
        ss = fmaf(v, v, ss);
    }
    ss = warp_reduce_sum(ss);
    float inv_rms = rsqrtf(ss / (float)head_dim + eps);

    int nb_per_tok = (n_v_heads * head_dim) >> 5;
    int blk_base = tok * nb_per_tok + vh * 4;

    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        int d = b * 32 + lane;
        float val = (v_reg[b] * inv_rms * ssm_norm_w[d]) * sigmoid_f(z[base + d]);
        if (out_qs != nullptr) {
            float amax = warp_reduce_max(fabsf(val));
            float sc = amax * (1.0f / 127.0f);
            float isc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = max(-127, min(127, __float2int_rn(val * isc)));
            out_qs[base + d] = (int8_t)q;
            if (lane == 0) out_ds[blk_base + b] = sc;
        } else {
            out[base + d] = val;
        }
    }
}

extern "C" void q4_deltanet_recurrence_and_norm_gate(
    const float* q,
    const float* k,
    const float* v,
    const float* z,
    const float* g,
    const float* beta,
    const float* ssm_norm_w,
    float* ssm_state,
    float* snap_ssm,
    float* final_out,
    int8_t* out_qs,
    float* out_ds,
    int n_k_heads,
    int n_v_heads,
    int head_dim,
    int n_tokens,
    float eps,
    void* stream)
{
    cudaStream_t s = (cudaStream_t)stream;
    dim3 block(32, 4);
    dim3 grid(n_v_heads, (head_dim + 15) / 16);
    deltanet_recurrence_s128_kernel<<<grid, block, 0, s>>>(
        q, k, v, g, beta, ssm_state, snap_ssm, final_out, n_k_heads, n_v_heads, n_tokens);

    dim3 ng_grid(n_v_heads, n_tokens);
    deltanet_norm_sigmoid_gate_kernel<<<ng_grid, 32, 0, s>>>(
        final_out, z, ssm_norm_w, out_qs, out_ds, n_v_heads, head_dim, eps);
}
