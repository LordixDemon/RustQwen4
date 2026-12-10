#pragma once
#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---- Device / Stream / Memory / P2P / Graph ----
int q4_cuda_device_count(void);
int q4_cuda_set_device(int dev);
int q4_cuda_device_sync(void);
int q4_cuda_enable_p2p(int dev0, int dev1);
void* q4_cuda_malloc(size_t bytes);
void q4_cuda_free(void* ptr);
void* q4_cuda_malloc_host(size_t bytes);
void* q4_cuda_malloc_host_mapped(size_t bytes);
void q4_cuda_free_host(void* ptr);
void* q4_cuda_stream_create(void);
void q4_cuda_stream_destroy(void* stream);
int q4_cuda_stream_sync(void* stream);
int q4_cuda_memcpy_h2d(void* dst, const void* src, size_t bytes, void* stream);
int q4_cuda_memcpy_d2h(void* dst, const void* src, size_t bytes, void* stream);
int q4_cuda_memcpy_d2d(void* dst, const void* src, size_t bytes, void* stream);
int q4_cuda_memset_async(void* dst, int val, size_t bytes, void* stream);

// CUDA Graph capture / replay
void* q4_cuda_graph_begin(void* stream);
void* q4_cuda_graph_end(void* stream);
int   q4_cuda_graph_launch(void* graph_exec, void* stream);
void  q4_cuda_graph_destroy(void* graph_exec);

// CUDA Events & Memory Info (for stage profiling & live VRAM check)
void* q4_cuda_event_create(void);
void  q4_cuda_event_destroy(void* ev);
int   q4_cuda_event_record(void* ev, void* stream);
float q4_cuda_event_elapsed_ms(void* start_ev, void* end_ev);
int   q4_cuda_mem_info(size_t* free_bytes, size_t* total_bytes);

// cuBLAS handle
void* q4_cublas_create(void* stream);
void  q4_cublas_destroy(void* handle);

// ---- Q8_0 SOA Repacking & Quantization ----
void q4_repack_q8_0_to_soa(
    const void* raw_q8_0,
    int8_t* dst_qs,
    uint16_t* dst_ds,
    int64_t n_rows,
    int64_t k_cols,
    void* stream);

void q4_quantize_f32_to_q8_1(
    const float* x,
    int8_t* dst_qs,
    float* dst_ds,
    int n_tokens,
    int k_cols,
    void* stream);

// ---- Q8_0 GEMV / Batched GEMM ----
void q4_gemv_q8_0(
    const int8_t* w_qs,
    const uint16_t* w_ds,
    const int8_t* x_qs,
    const float* x_ds,
    float* y,
    int n_rows,
    int k_cols,
    int n_tokens,
    void* stream);

void q4_gemv_q8_0_add(
    const int8_t* w_qs,
    const uint16_t* w_ds,
    const int8_t* x_qs,
    const float* x_ds,
    float* y,
    float scale,
    int n_rows,
    int k_cols,
    int n_tokens,
    void* stream);

void q4_dequant_q8_0_to_bf16(
    const int8_t* w_qs,
    const uint16_t* w_ds,
    uint16_t* dst_bf16,
    int64_t n_rows,
    int64_t k_cols,
    void* stream);

// ---- BF16 / F32 GEMV & cuBLAS GEMM ----
void q4_gemv_bf16(
    const uint16_t* w_bf16,
    const float* x,
    float* y,
    float scale,
    int n_rows,
    int k_cols,
    int n_tokens,
    void* stream);

void q4_gemv_f32(
    const float* w_f32,
    const float* x,
    float* y,
    int n_rows,
    int k_cols,
    int n_tokens,
    void* stream);

void q4_gemm_bf16_cublas_xbf16(
    void* cublas_handle,
    const uint16_t* w_bf16,
    const uint16_t* x_bf16,
    float* y_f32,
    float scale,
    int n_rows,
    int k_cols,
    int n_tokens);

void q4_gemm_bf16_cublas(
    void* cublas_handle,
    const uint16_t* w_bf16,
    const float* x_f32,
    uint16_t* x_bf16_tmp,
    float* y_f32,
    float scale,
    int n_rows,
    int k_cols,
    int n_tokens,
    void* stream);

void q4_f32_to_bf16(const float* src, uint16_t* dst, int64_t n, void* stream);
void q4_bf16_to_f32(const uint16_t* src, float* dst, int64_t n, void* stream);

// Embedding lookup (Q8_0 SOA or BF16)
void q4_embed_q8_0(
    const int8_t* w_qs,
    const uint16_t* w_ds,
    const int32_t* token_ids,
    float* out_res_hc,
    int n_embd,
    int hc_mult,
    int n_tokens,
    void* stream);

void q4_embed_bf16(
    const uint16_t* w_bf16,
    const int32_t* token_ids,
    float* out_res_hc,
    int n_embd,
    int hc_mult,
    int n_tokens,
    void* stream);

// ---- Hyper-Connections & PLE ----
void q4_hc_grouped_rms_norm(
    const float* x,
    const float* gamma,
    float* xn,
    int8_t* xn_qs,
    float* xn_ds,
    int n_embd,
    int hc,
    int n_tokens,
    float eps,
    void* stream);

// Fused HC down_inject BF16 GEMV (4-warp cooperative/row) + split + SiLU
// If inject_out == NULL, computes hc_lr rows with SiLU only (for hc_head).
void q4_hc_down_split_silu_bf16(
    const uint16_t* w_bf16,
    const float* xn,
    float* lo_silu_out,
    float* inject_out,
    float scale,
    int hc_lr,
    int hc,
    int hc_dim,
    int n_tokens,
    void* stream);

// Fused HC up BF16 GEMV + pre_gated_mean -> mixed[T, n_embd]
void q4_quantize_bf16_to_q8_0_soa(
    const uint16_t* src_bf16,
    int8_t* dst_qs,
    uint16_t* dst_ds,
    int n_rows,
    int k_cols,
    void* stream);

void q4_hc_down_split_silu_q8_0(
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
    void* stream);

void q4_hc_up_pre_gated_mean_q8_0_q8(
    const int8_t* w_up_qs,
    const uint16_t* w_up_ds,
    const float* lo_silu,
    const float* xn,
    float* mixed_out,
    int8_t* out_qs,
    float* out_ds,
    int n_embd,
    int n_tokens,
    void* stream);

void q4_hc_up_pre_gated_mean_q6_k_q8(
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
    void* stream);

void q4_hc_up_pre_gated_mean_bf16(
    const uint16_t* w_up_bf16,
    const float* lo_silu,
    const float* xn,
    float* mixed_out,
    int n_embd,
    int hc,
    int hc_lr,
    int n_tokens,
    void* stream);

void q4_hc_pre_gated_mean(
    const float* xn,
    const float* gate,
    float* mixed,
    int n_embd,
    int hc,
    int n_tokens,
    void* stream);

void q4_hc_pre_gated_mean_q8(
    const float* xn,
    const float* gate,
    float* mixed,
    int8_t* out_qs,
    float* out_ds,
    int n_embd,
    int hc,
    int n_tokens,
    void* stream);

void q4_hc_combine(
    float* res_hc,
    const float* block_out,
    const float* inject,
    int n_embd,
    int hc,
    int n_tokens,
    void* stream);

void q4_hc_combine_and_rms_norm(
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
    void* stream);

void q4_silu_inplace(float* x, int64_t n, void* stream);

void q4_hc_split_silu_inject(
    const float* lo_inject,
    float* lo_silu,
    float* inject,
    int hc_lr,
    int hc,
    int n_tokens,
    void* stream);

void q4_hc_split_silu_inject_strided(
    const float* lo_inject,
    float* lo_silu,
    float* inject,
    int hc_lr,
    int hc,
    int in_stride,
    int n_tokens,
    void* stream);

void q4_ple_gate_and_norm(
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
    void* stream);

void q4_ple_dilated_conv_and_add(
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
    void* stream);

// ---- Gated DeltaNet (30 recurrent layers) ----
void q4_deltanet_conv_and_prep(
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
    int head_dim,
    int n_tokens,
    float eps,
    void* stream);

// If out_qs != NULL && out_ds != NULL, also quantizes final_out to Q8_1 SOA in-place!
void q4_deltanet_recurrence_and_norm_gate(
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
    void* stream);

// ---- Full Attention + QSA Lightning Indexer (10 layers) ----
void q4_attn_qk_norm_rope_kv_store(
    const float* q_gate,
    const float* k_in,
    const float* v_in,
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
    int rope_dim,
    float rope_theta,
    float eps,
    int n_tokens,
    void* stream);

void q4_qsa_indexer_update_and_select(
    float* idx_q_in,
    const float* idx_k_in,
    const float* idx_q_norm_w,
    const float* idx_k_norm_w,
    float* idx_k_raw_cache,
    uint16_t* idx_k_pool_cache_bf16,
    int32_t* top_pool_ids,
    int32_t* n_selected_pools,
    float* qsa_cand_scores,
    int32_t* qsa_cand_ids,
    const int32_t* pos_dev,
    int n_idx_heads,
    int idx_dim,
    int rope_dim,
    float rope_theta,
    float eps,
    int compress_ratio,
    int top_k_budget,
    int n_tokens,
    void* stream);

void q4_gqa_attention_and_gate(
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
    void* stream);

void q4_gqa_attention_and_gate_q8(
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
    void* stream);

// ---- MoE Router, Routed Experts, Shared Expert ----
// Fused 2-warp kernel: warp 0 computes Softmax->TopK->Renorm in registers;
// warp 1 computes sigmoid(dot(cur, shexp_gate_w)) -> shexp_gate_out[tok] in parallel!
void q4_moe_router_topk_and_shexp_gate(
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
    void* stream);

void q4_moe_gate_up_swiglu_q8_0(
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
    void* stream);

// Fused shared-memory Q8_1 quantize of inter_f32 + Down + WeightedSum!
void q4_moe_down_weighted_sum_q8_0(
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
    void* stream);

void q4_moe_gate_up_swiglu_bf16(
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
    void* stream);

void q4_moe_down_weighted_sum_bf16(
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
    void* stream);

void q4_shexp_gate_up_swiglu_q8_0(
    const int8_t* gate_qs,
    const uint16_t* gate_ds,
    const int8_t* up_qs,
    const uint16_t* up_ds,
    const int8_t* x_qs,
    const float* x_ds,
    float* inter_out,
    int hidden,
    int inter_local,
    int n_tokens,
    void* stream);

void q4_shexp_gate_up_swiglu_bf16(
    const uint16_t* gate_bf16,
    const uint16_t* up_bf16,
    const float* x,
    float* inter_out,
    int hidden,
    int inter_local,
    int n_tokens,
    void* stream);

// Fused shared-memory Q8_1 quantize of shexp_inter_f32 + shexp_down + gated add to moe_out!
void q4_shexp_down_gated_add_q8_0(
    const int8_t* down_qs,
    const uint16_t* down_ds,
    const float* shexp_inter_f32,
    const float* shexp_gate_scalar,
    float* moe_out,
    int hidden,
    int inter_local,
    int n_tokens,
    void* stream);

void q4_shexp_down_gated_add_bf16(
    const uint16_t* down_bf16,
    const float* shexp_inter_f32,
    const float* shexp_gate_scalar,
    float* moe_out,
    int hidden,
    int inter_local,
    int n_tokens,
    void* stream);

void q4_vec_add_inplace(float* dst, const float* src, int64_t n, void* stream);

void q4_mtp_concat_norm(
    const float* tok_embd,
    const float* h_trunk,
    const float* enorm_w,
    const float* hnorm_w,
    float* eh_concat,
    int n_embd,
    int hc,
    int n_tokens,
    float eps,
    void* stream);

void q4_mtp_chain_step_advance(
    const int32_t* argmax_idx,
    int32_t* draft_out,
    int32_t* tok_ids_dev,
    int32_t* mtp_pos_dev,
    int step_idx,
    void* stream);

// 2-stage 128-block GPU argmax (tmp_vals[128], tmp_idxs[128] preallocated scratch)
void q4_argmax_f32(
    const float* logits,
    float* tmp_vals,
    int32_t* tmp_idxs,
    float* out_max_val,
    int32_t* out_max_idx,
    int vocab_local,
    int vocab_offset,
    void* stream);

void q4_topk32_batch_f32(
    const float* logits,
    float* tmp_vals,
    int32_t* tmp_idxs,
    float* out_vals,
    int32_t* out_idxs,
    int vocab_local,
    int vocab_offset,
    int n_rows,
    void* stream);

// ---- 2-GPU BAR1 P2P AllReduce (CUDA-Graph capturable) ----
void q4_p2p_allreduce_f32(
    float* local_buf,
    float* peer_buf,
    uint32_t* local_flag,
    uint32_t* peer_flag,
    uint32_t* seq_counter,
    int n_elems,
    int rank,
    void* stream);

// Fused BAR1 P2P AllReduce + HC Combine (eliminates hc_combine launch & extra VRAM pass!)
void q4_p2p_allreduce_hc_combine_f32(
    float* local_buf,
    float* res_hc,
    const float* inject,
    uint32_t* local_flag,
    uint32_t* peer_flag,
    uint32_t* seq_counter,
    int n_embd,
    int hc,
    int n_tokens,
    void* stream);

// Fused BAR1 P2P AllReduce + HC Combine + Grouped RMSNorm (+ optional Q8_1) for T<=4
void q4_p2p_allreduce_hc_combine_rms_norm(
    float* local_buf,
    float* res_hc,
    const float* inject,
    const float* gamma,
    float* xn,
    int8_t* xn_qs,
    float* xn_ds,
    uint32_t* local_flag,
    uint32_t* peer_flag,
    uint32_t* seq_counter,
    int n_embd,
    int hc,
    int n_tokens,
    float eps,
    void* stream);

// 2-GPU BAR1 P2P global argmax exchange + MTP chain step advance (zero host sync!)
void q4_p2p_argmax_advance(
    const float* local_val,
    const int32_t* local_idx,
    int32_t* draft_out,
    int32_t* tok_ids_dev,
    int32_t* mtp_pos_dev,
    uint32_t* local_flag,
    uint32_t* peer_flag,
    uint32_t* seq_counter,
    int step_idx,
    void* stream);

// ---- Native sm_89 NVFP4 (FP4 E2M1 + per-16 FP8 E4M3 scale + per-tensor FP32 scale) ----
void q4_quantize_bf16_to_nvfp4(
    const uint16_t* src_bf16,
    uint8_t* dst_qs,
    uint8_t* dst_scales,
    float* out_tensor_scale_dev,
    uint32_t* scratch_u32_dev,
    int64_t n_rows,
    int64_t k_cols,
    void* stream);

void q4_quantize_q8_0_to_nvfp4(
    const void* raw_q8_0,
    uint8_t* dst_qs,
    uint8_t* dst_scales,
    float* out_tensor_scale_dev,
    uint32_t* scratch_u32_dev,
    int64_t n_rows,
    int64_t k_cols,
    void* stream);

void q4_gemv_nvfp4(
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
    void* stream);

void q4_embed_nvfp4(
    const uint8_t* w_qs,
    const uint8_t* w_scales,
    float tensor_scale,
    const int32_t* token_ids,
    float* out_res_hc,
    int n_embd,
    int hc_mult,
    int n_tokens,
    void* stream);

void q4_moe_gate_up_swiglu_nvfp4_q8(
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
    void* stream);

void q4_moe_down_weighted_sum_nvfp4(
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
    void* stream);

void q4_dequant_nvfp4_to_bf16(
    const uint8_t* w_qs,
    const uint8_t* w_scales,
    float tensor_scale,
    uint16_t* dst_bf16,
    int64_t n_rows,
    int64_t k_cols,
    void* stream);

void q4_swiglu_inplace(float* gate_io, const float* up_in, int64_t n, void* stream);
void q4_scale_rows_inplace(float* mat, const float* row_scales, int n_tokens, int hidden, void* stream);

void q4_moe_group_tokens_by_expert(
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
    void* stream);

void q4_moe_gate_up_swiglu_nvfp4_grouped(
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
    void* stream);

void q4_shexp_down_nvfp4_q8_grouped(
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
    void* stream);

void q4_moe_down_nvfp4_grouped_add(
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
    void* stream);

void q4_shexp_gate_up_swiglu_nvfp4(
    const uint8_t* gate_qs, const uint8_t* gate_scales, float gate_ts,
    const uint8_t* up_qs,   const uint8_t* up_scales,   float up_ts,
    const int8_t* x_qs,     const float* x_ds,
    float* inter_out,
    int hidden, int inter_local, int n_tokens, void* stream);

void q4_shexp_down_gated_add_nvfp4(
    const uint8_t* down_qs,
    const uint8_t* down_scales,
    float down_ts,
    const float* shexp_inter_f32,
    const float* shexp_gate_scalar,
    float* moe_out,
    int hidden, int inter_local, int n_tokens, void* stream);


// ---- Qwen4-VL Vision Encoder (ViT + 2D RoPE + Merger + Embed Override) ----
void q4_vit_layernorm_f32(
    const float* x,
    const float* w,
    const float* b,
    float* y,
    int n_rows,
    int d_dim,
    float eps,
    void* stream);

void q4_vit_add_bias_f32(
    float* x,
    const float* b,
    int n_rows,
    int d_dim,
    void* stream);

void q4_vit_add_bias_residual_f32(
    float* dst_residual,
    const float* src,
    const float* b,
    int n_rows,
    int d_dim,
    void* stream);

void q4_vit_gelu_f32(float* x, int64_t n, void* stream);

void q4_vit_rope_2d_qkv(
    float* qkv,
    const int32_t* pos_y,
    const int32_t* pos_x,
    int n_pos,
    int n_heads,
    int d_head,
    float rope_theta,
    void* stream);

void q4_vit_flash_attn_d72(
    const float* qkv,
    float* out,
    int n_pos,
    int n_heads,
    int d_head,
    void* stream);

void q4_embed_override_hc_f32(
    float* out_res_hc,
    const float* emb_override,
    const int32_t* mask,
    int n_embd,
    int hc_mult,
    int n_tokens,
    void* stream);


// Native K-Quant (Q4_K, Q5_K, Q6_K) & IQ4_NL kernels
void q4_repack_q6_k_to_soa(
    const void* raw_q6_k, uint8_t* dst_ql, uint8_t* dst_qh,
    int8_t* dst_scales, uint16_t* dst_d, int64_t n_rows, int64_t k_cols, void* stream);
void q4_gemv_q4_k(
    const uint8_t* w_raw, const int8_t* x_qs, const float* x_ds,
    float* y, float scale, int n_rows, int k_cols, int n_tokens, void* stream);
void q4_gemv_q5_k(
    const uint8_t* w_raw, const int8_t* x_qs, const float* x_ds,
    float* y, float scale, int n_rows, int k_cols, int n_tokens, void* stream);
void q4_gemv_q6_k(
    const uint8_t* w_ql, const uint8_t* w_qh, const int8_t* w_scales, const uint16_t* w_d,
    const int8_t* x_qs, const float* x_ds,
    float* y, float scale, int n_rows, int k_cols, int n_tokens, void* stream);
void q4_embed_iq4_nl(
    const uint8_t* w_raw, const int32_t* token_ids, float* out_res_hc,
    int n_embd, int hc_mult, int n_tokens, void* stream);
void q4_moe_gate_up_swiglu_q4_k(
    const uint8_t* gate_raw, const uint8_t* up_raw,
    const uint8_t* gate_ov, const uint8_t* up_ov,
    const int8_t* x_qs, const float* x_ds,
    const int32_t* topk_ids, float* inter_out,
    int gpu_expert_limit, int hidden, int inter_local, int top_k, int n_tokens, void* stream);
void q4_moe_gate_up_swiglu_q5_k(
    const uint8_t* gate_raw, const uint8_t* up_raw,
    const uint8_t* gate_ov, const uint8_t* up_ov,
    const int8_t* x_qs, const float* x_ds,
    const int32_t* topk_ids, float* inter_out,
    int gpu_expert_limit, int hidden, int inter_local, int top_k, int n_tokens, void* stream);
void q4_moe_gate_up_swiglu_q6_k(
    const uint8_t* g_ql, const uint8_t* g_qh, const int8_t* g_sc, const uint16_t* g_d,
    const uint8_t* u_ql, const uint8_t* u_qh, const int8_t* u_sc, const uint16_t* u_d,
    const uint8_t* go_ql, const uint8_t* go_qh, const int8_t* go_sc, const uint16_t* go_d,
    const uint8_t* uo_ql, const uint8_t* uo_qh, const int8_t* uo_sc, const uint16_t* uo_d,
    const int8_t* x_qs, const float* x_ds,
    const int32_t* topk_ids, float* inter_out,
    int gpu_expert_limit, int hidden, int inter_local, int top_k, int n_tokens, void* stream);
void q4_moe_down_weighted_sum_q4_k(
    const uint8_t* down_raw, const uint8_t* down_ov,
    const int8_t* inter_qs, const float* inter_ds,
    const int32_t* topk_ids, const float* topk_weights, float* moe_out,
    int gpu_expert_limit, int hidden, int inter_local, int top_k, int n_tokens, void* stream);
void q4_moe_down_weighted_sum_q5_k(
    const uint8_t* down_raw, const uint8_t* down_ov,
    const int8_t* inter_qs, const float* inter_ds,
    const int32_t* topk_ids, const float* topk_weights, float* moe_out,
    int gpu_expert_limit, int hidden, int inter_local, int top_k, int n_tokens, void* stream);
void q4_moe_down_weighted_sum_q6_k(
    const uint8_t* d_ql, const uint8_t* d_qh, const int8_t* d_sc, const uint16_t* d_d,
    const uint8_t* do_ql, const uint8_t* do_qh, const int8_t* do_sc, const uint16_t* do_d,
    const int8_t* inter_qs, const float* inter_ds,
    const int32_t* topk_ids, const float* topk_weights, float* moe_out,
    int gpu_expert_limit, int hidden, int inter_local, int top_k, int n_tokens, void* stream);
void q4_shexp_gate_up_swiglu_q4_k(
    const uint8_t* g_raw, const uint8_t* u_raw,
    const int8_t* x_qs, const float* x_ds,
    float* inter_out, int hidden, int sh_local, int n_tokens, void* stream);
void q4_shexp_gate_up_swiglu_q5_k(
    const uint8_t* g_raw, const uint8_t* u_raw,
    const int8_t* x_qs, const float* x_ds,
    float* inter_out, int hidden, int sh_local, int n_tokens, void* stream);
void q4_shexp_down_gated_add_q4_k(
    const uint8_t* d_raw, const int8_t* inter_qs, const float* inter_ds,
    const float* gate_scalar, float* out_accum, int hidden, int sh_local, int n_tokens, void* stream);
void q4_shexp_down_gated_add_q5_k(
    const uint8_t* d_raw, const int8_t* inter_qs, const float* inter_ds,
    const float* gate_scalar, float* out_accum, int hidden, int sh_local, int n_tokens, void* stream);

void q4_moe_gate_up_swiglu_iq4_xs(
    const uint8_t* gate_raw, const uint8_t* up_raw,
    const uint8_t* gate_ov, const uint8_t* up_ov,
    const int8_t* x_qs, const float* x_ds,
    const int32_t* topk_ids, float* inter_out,
    int gpu_expert_limit, int hidden, int inter_local, int top_k, int n_tokens, void* stream);
void q4_moe_down_weighted_sum_iq4_xs(
    const uint8_t* down_raw, const uint8_t* down_ov,
    const int8_t* inter_qs, const float* inter_ds,
    const int32_t* topk_ids, const float* topk_weights, float* moe_out,
    int gpu_expert_limit, int hidden, int inter_local, int top_k, int n_tokens, void* stream);

void q4_embed_q5_k(
    const uint8_t* w_raw, const int32_t* token_ids, float* out_res_hc,
    int n_embd, int hc_mult, int n_tokens, void* stream);

#ifdef __cplusplus
}
#endif

