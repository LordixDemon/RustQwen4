use anyhow::{Result, bail};
use std::ffi::c_void;
use std::ptr;

#[allow(dead_code)]
unsafe extern "C" {
    pub fn q4_cuda_device_count() -> i32;
    pub fn q4_cuda_set_device(dev: i32) -> i32;
    pub fn q4_cuda_device_sync() -> i32;
    pub fn q4_cuda_enable_p2p(dev0: i32, dev1: i32) -> i32;
    pub fn q4_cuda_malloc(bytes: usize) -> *mut c_void;
    pub fn q4_cuda_free(ptr: *mut c_void);
    pub fn q4_cuda_malloc_host(bytes: usize) -> *mut c_void;
    pub fn q4_cuda_malloc_host_mapped(bytes: usize) -> *mut c_void;
    pub fn q4_cuda_free_host(ptr: *mut c_void);
    pub fn q4_cuda_stream_create() -> *mut c_void;
    pub fn q4_cuda_stream_destroy(stream: *mut c_void);
    pub fn q4_cuda_stream_sync(stream: *mut c_void) -> i32;
    pub fn q4_cuda_memcpy_h2d(dst: *mut c_void, src: *const c_void, bytes: usize, stream: *mut c_void) -> i32;
    pub fn q4_cuda_memcpy_d2h(dst: *mut c_void, src: *const c_void, bytes: usize, stream: *mut c_void) -> i32;
    pub fn q4_cuda_memcpy_d2d(dst: *mut c_void, src: *const c_void, bytes: usize, stream: *mut c_void) -> i32;
    pub fn q4_cuda_memset_async(dst: *mut c_void, val: i32, bytes: usize, stream: *mut c_void) -> i32;

    pub fn q4_cuda_graph_begin(stream: *mut c_void) -> *mut c_void;
    pub fn q4_cuda_graph_end(stream: *mut c_void) -> *mut c_void;
    pub fn q4_cuda_graph_launch(graph_exec: *mut c_void, stream: *mut c_void) -> i32;
    pub fn q4_cuda_graph_destroy(graph_exec: *mut c_void);

    pub fn q4_cuda_event_create() -> *mut c_void;
    pub fn q4_cuda_event_destroy(ev: *mut c_void);
    pub fn q4_cuda_event_record(ev: *mut c_void, stream: *mut c_void) -> i32;
    pub fn q4_cuda_event_elapsed_ms(start_ev: *mut c_void, end_ev: *mut c_void) -> f32;
    pub fn q4_cuda_mem_info(free_bytes: *mut usize, total_bytes: *mut usize) -> i32;

    pub fn q4_cublas_create(stream: *mut c_void) -> *mut c_void;
    pub fn q4_cublas_destroy(handle: *mut c_void);

    pub fn q4_repack_q8_0_to_soa(
        raw_q8_0: *const c_void,
        dst_qs: *mut i8,
        dst_ds: *mut u16,
        n_rows: i64,
        k_cols: i64,
        stream: *mut c_void,
    );
    pub fn q4_quantize_f32_to_q8_1(
        x: *const f32,
        dst_qs: *mut i8,
        dst_ds: *mut f32,
        n_tokens: i32,
        k_cols: i32,
        stream: *mut c_void,
    );
    pub fn q4_gemv_q8_0(
        w_qs: *const i8,
        w_ds: *const u16,
        x_qs: *const i8,
        x_ds: *const f32,
        y: *mut f32,
        n_rows: i32,
        k_cols: i32,
        n_tokens: i32,
        stream: *mut c_void,
    );
    pub fn q4_gemv_q8_0_add(
        w_qs: *const i8,
        w_ds: *const u16,
        x_qs: *const i8,
        x_ds: *const f32,
        y: *mut f32,
        scale: f32,
        n_rows: i32,
        k_cols: i32,
        n_tokens: i32,
        stream: *mut c_void,
    );
    pub fn q4_dequant_q8_0_to_bf16(
        w_qs: *const i8,
        w_ds: *const u16,
        dst_bf16: *mut u16,
        n_rows: i64,
        k_cols: i64,
        stream: *mut c_void,
    );
    pub fn q4_gemv_bf16(
        w_bf16: *const u16,
        x: *const f32,
        y: *mut f32,
        scale: f32,
        n_rows: i32,
        k_cols: i32,
        n_tokens: i32,
        stream: *mut c_void,
    );
    pub fn q4_gemv_f32(
        w_f32: *const f32,
        x: *const f32,
        y: *mut f32,
        n_rows: i32,
        k_cols: i32,
        n_tokens: i32,
        stream: *mut c_void,
    );
    pub fn q4_gemm_bf16_cublas_xbf16(
        cublas_handle: *mut c_void,
        w_bf16: *const u16,
        x_bf16: *const u16,
        y_f32: *mut f32,
        scale: f32,
        n_rows: i32,
        k_cols: i32,
        n_tokens: i32,
    );
    pub fn q4_gemm_bf16_cublas(
        cublas_handle: *mut c_void,
        w_bf16: *const u16,
        x_f32: *const f32,
        x_bf16_tmp: *mut u16,
        y_f32: *mut f32,
        scale: f32,
        n_rows: i32,
        k_cols: i32,
        n_tokens: i32,
        stream: *mut c_void,
    );
    pub fn q4_f32_to_bf16(src: *const f32, dst: *mut u16, n: i64, stream: *mut c_void);
    pub fn q4_bf16_to_f32(src: *const u16, dst: *mut f32, n: i64, stream: *mut c_void);

    pub fn q4_embed_q8_0(
        w_qs: *const i8,
        w_ds: *const u16,
        token_ids: *const i32,
        out_res_hc: *mut f32,
        n_embd: i32,
        hc_mult: i32,
        n_tokens: i32,
        stream: *mut c_void,
    );
    pub fn q4_embed_bf16(
        w_bf16: *const u16,
        token_ids: *const i32,
        out_res_hc: *mut f32,
        n_embd: i32,
        hc_mult: i32,
        n_tokens: i32,
        stream: *mut c_void,
    );

    pub fn q4_hc_grouped_rms_norm(
        x: *const f32,
        gamma: *const f32,
        xn: *mut f32,
        xn_qs: *mut i8,
        xn_ds: *mut f32,
        n_embd: i32,
        hc: i32,
        n_tokens: i32,
        eps: f32,
        stream: *mut c_void,
    );
    pub fn q4_hc_down_split_silu_bf16(
        w_bf16: *const u16,
        xn: *const f32,
        lo_silu_out: *mut f32,
        inject_out: *mut f32,
        scale: f32,
        hc_lr: i32,
        hc: i32,
        hc_dim: i32,
        n_tokens: i32,
        stream: *mut c_void,
    );
    pub fn q4_quantize_bf16_to_q8_0_soa(
        src_bf16: *const u16,
        dst_qs: *mut i8,
        dst_ds: *mut u16,
        n_rows: i32,
        k_cols: i32,
        stream: *mut c_void,
    );
    pub fn q4_hc_down_split_silu_q8_0(
        w_qs: *const i8,
        w_ds: *const u16,
        xn_qs: *const i8,
        xn_ds: *const f32,
        lo_silu_out: *mut f32,
        inject_out: *mut f32,
        scale: f32,
        hc_lr: i32,
        hc: i32,
        n_tokens: i32,
        stream: *mut c_void,
    );
    pub fn q4_hc_up_pre_gated_mean_q8_0_q8(
        w_up_qs: *const i8,
        w_up_ds: *const u16,
        lo_silu: *const f32,
        xn: *const f32,
        mixed_out: *mut f32,
        out_qs: *mut i8,
        out_ds: *mut f32,
        n_embd: i32,
        n_tokens: i32,
        stream: *mut c_void,
    );
    pub fn q4_hc_up_pre_gated_mean_q6_k_q8(
        w_ql: *const u8,
        w_qh: *const u8,
        w_scales: *const i8,
        w_d: *const u16,
        lo_silu: *const f32,
        xn: *const f32,
        mixed_out: *mut f32,
        out_qs: *mut i8,
        out_ds: *mut f32,
        n_embd: i32,
        n_tokens: i32,
        stream: *mut c_void,
    );
    pub fn q4_hc_up_pre_gated_mean_bf16(
        w_up_bf16: *const u16,
        lo_silu: *const f32,
        xn: *const f32,
        mixed_out: *mut f32,
        n_embd: i32,
        hc: i32,
        hc_lr: i32,
        n_tokens: i32,
        stream: *mut c_void,
    );
    pub fn q4_hc_pre_gated_mean(
        xn: *const f32,
        gate: *const f32,
        mixed: *mut f32,
        n_embd: i32,
        hc: i32,
        n_tokens: i32,
        stream: *mut c_void,
    );
    pub fn q4_hc_pre_gated_mean_q8(
        xn: *const f32,
        gate: *const f32,
        mixed: *mut f32,
        out_qs: *mut i8,
        out_ds: *mut f32,
        n_embd: i32,
        hc: i32,
        n_tokens: i32,
        stream: *mut c_void,
    );
    pub fn q4_hc_combine(
        res_hc: *mut f32,
        block_out: *const f32,
        inject: *const f32,
        n_embd: i32,
        hc: i32,
        n_tokens: i32,
        stream: *mut c_void,
    );
    pub fn q4_hc_combine_and_rms_norm(
        res_hc: *mut f32,
        block_out: *const f32,
        inject: *const f32,
        gamma: *const f32,
        xn: *mut f32,
        xn_qs: *mut i8,
        xn_ds: *mut f32,
        n_embd: i32,
        hc: i32,
        n_tokens: i32,
        eps: f32,
        stream: *mut c_void,
    );
    pub fn q4_silu_inplace(x: *mut f32, n: i64, stream: *mut c_void);
    pub fn q4_hc_split_silu_inject(
        lo_inject: *const f32,
        lo_silu: *mut f32,
        inject: *mut f32,
        hc_lr: i32,
        hc: i32,
        n_tokens: i32,
        stream: *mut c_void,
    );
    pub fn q4_hc_split_silu_inject_strided(
        lo_inject: *const f32,
        lo_silu: *mut f32,
        inject: *mut f32,
        hc_lr: i32,
        hc: i32,
        in_stride: i32,
        n_tokens: i32,
        stream: *mut c_void,
    );

    pub fn q4_ple_gate_and_norm(
        ple_key_norm: *const f32,
        ple_query_norm: *const f32,
        ple_value: *const f32,
        ple_norm_conv: *const f32,
        gated_out: *mut f32,
        conv_in_norm: *mut f32,
        n_embd: i32,
        hc: i32,
        n_tokens: i32,
        eps: f32,
        stream: *mut c_void,
    );
    pub fn q4_ple_dilated_conv_and_add(
        conv_in_norm: *const f32,
        conv_w_bf16: *const u16,
        conv_hist: *mut f32,
        snap_hist: *mut f32,
        gated: *const f32,
        res_hc: *mut f32,
        hc_dim: i32,
        kernel_size: i32,
        dilation: i32,
        n_tokens: i32,
        stream: *mut c_void,
    );

    pub fn q4_deltanet_conv_and_prep(
        qkvz: *const f32,
        beta_alpha: *const f32,
        conv_w: *const f32,
        ssm_dt_bias: *const f32,
        ssm_a: *const f32,
        conv_state: *mut f32,
        snap_conv: *mut f32,
        q_out: *mut f32,
        k_out: *mut f32,
        v_out: *mut f32,
        z_out: *mut f32,
        g_out: *mut f32,
        beta_out: *mut f32,
        n_k_heads: i32,
        n_v_heads: i32,
        head_dim: i32,
        n_tokens: i32,
        eps: f32,
        stream: *mut c_void,
    );
    pub fn q4_deltanet_recurrence_and_norm_gate(
        q: *const f32,
        k: *const f32,
        v: *const f32,
        z: *const f32,
        g: *const f32,
        beta: *const f32,
        ssm_norm_w: *const f32,
        ssm_state: *mut f32,
        snap_ssm: *mut f32,
        final_out: *mut f32,
        out_qs: *mut i8,
        out_ds: *mut f32,
        n_k_heads: i32,
        n_v_heads: i32,
        head_dim: i32,
        n_tokens: i32,
        eps: f32,
        stream: *mut c_void,
    );

    pub fn q4_attn_qk_norm_rope_kv_store(
        q_gate_raw: *const f32,
        k_raw: *const f32,
        v_raw: *const f32,
        q_norm_w: *const f32,
        k_norm_w: *const f32,
        q_out: *mut f32,
        gate_out: *mut f32,
        k_cache_q8: *mut i8,
        v_cache_q8: *mut i8,
        k_scales_f16: *mut u16,
        v_scales_f16: *mut u16,
        pos_dev: *const i32,
        mrope_pos_tyx: *const i32,
        rope_delta_dev: *const i32,
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        n_rot: i32,
        rope_theta: f32,
        eps: f32,
        n_tokens: i32,
        stream: *mut c_void,
    );
    pub fn q4_qsa_indexer_update_and_select(
        idx_q_raw: *mut f32,
        idx_k_raw: *const f32,
        idx_q_norm_w: *const f32,
        idx_k_norm_w: *const f32,
        idx_k_raw_cache: *mut f32,
        idx_k_pool_cache_bf16: *mut u16,
        top_pool_ids: *mut i32,
        n_sel_pools_dev: *mut i32,
        qsa_cand_scores: *mut f32,
        qsa_cand_ids: *mut i32,
        pos_dev: *const i32,
        n_idx_h: i32,
        idx_dim: i32,
        n_rot: i32,
        rope_theta: f32,
        eps: f32,
        compress_ratio: i32,
        top_k_budget: i32,
        n_tokens: i32,
        stream: *mut c_void,
    );
    pub fn q4_gqa_attention_and_gate(
        q: *const f32,
        gate: *const f32,
        k_cache_q8: *const i8,
        v_cache_q8: *const i8,
        k_scales_f16: *const u16,
        v_scales_f16: *const u16,
        top_pool_ids: *const i32,
        pos_dev: *const i32,
        attn_out: *mut f32,
        split_scratch: *mut f32,
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        compress_ratio: i32,
        top_k_budget: i32,
        n_tokens: i32,
        stream: *mut c_void,
    );
    pub fn q4_gqa_attention_and_gate_q8(
        q: *const f32,
        gate: *const f32,
        k_cache_q8: *const i8,
        v_cache_q8: *const i8,
        k_scales_f16: *const u16,
        v_scales_f16: *const u16,
        top_pool_ids: *const i32,
        pos_dev: *const i32,
        attn_out: *mut f32,
        out_qs: *mut i8,
        out_ds: *mut f32,
        split_scratch: *mut f32,
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        compress_ratio: i32,
        top_k_budget: i32,
        n_tokens: i32,
        stream: *mut c_void,
    );

    pub fn q4_moe_router_topk_and_shexp_gate(
        logits: *const f32,
        cur_x: *const f32,
        shexp_gate_w: *const f32,
        topk_ids: *mut i32,
        topk_weights: *mut f32,
        shexp_gate_out: *mut f32,
        n_experts: i32,
        top_k: i32,
        hidden: i32,
        n_tokens: i32,
        stream: *mut c_void,
    );
    pub fn q4_moe_gate_up_swiglu_q8_0(
        gate_qs: *const i8,
        gate_ds: *const u16,
        up_qs: *const i8,
        up_ds: *const u16,
        x_qs: *const i8,
        x_ds: *const f32,
        topk_ids: *const i32,
        inter_out: *mut f32,
        gpu_expert_limit: i32,
        hidden: i32,
        inter_local: i32,
        top_k: i32,
        n_tokens: i32,
        stream: *mut c_void,
    );
    pub fn q4_moe_down_weighted_sum_q8_0(
        down_qs: *const i8,
        down_ds: *const u16,
        inter_qs: *const i8,
        inter_ds: *const f32,
        topk_ids: *const i32,
        topk_weights: *const f32,
        moe_out: *mut f32,
        gpu_expert_limit: i32,
        hidden: i32,
        inter_local: i32,
        top_k: i32,
        n_tokens: i32,
        stream: *mut c_void,
    );
    pub fn q4_moe_gate_up_swiglu_bf16(
        gate_bf16: *const u16,
        up_bf16: *const u16,
        x: *const f32,
        topk_ids: *const i32,
        inter_out: *mut f32,
        gpu_expert_limit: i32,
        hidden: i32,
        inter_local: i32,
        top_k: i32,
        n_tokens: i32,
        stream: *mut c_void,
    );
    pub fn q4_moe_down_weighted_sum_bf16(
        down_bf16: *const u16,
        inter: *const f32,
        topk_ids: *const i32,
        topk_weights: *const f32,
        moe_out: *mut f32,
        gpu_expert_limit: i32,
        hidden: i32,
        inter_local: i32,
        top_k: i32,
        n_tokens: i32,
        stream: *mut c_void,
    );
    pub fn q4_shexp_gate_up_swiglu_q8_0(
        gate_qs: *const i8,
        gate_ds: *const u16,
        up_qs: *const i8,
        up_ds: *const u16,
        x_qs: *const i8,
        x_ds: *const f32,
        inter_out: *mut f32,
        hidden: i32,
        inter_local: i32,
        n_tokens: i32,
        stream: *mut c_void,
    );
    pub fn q4_shexp_gate_up_swiglu_bf16(
        gate_bf16: *const u16,
        up_bf16: *const u16,
        x: *const f32,
        inter_out: *mut f32,
        hidden: i32,
        inter_local: i32,
        n_tokens: i32,
        stream: *mut c_void,
    );
    pub fn q4_shexp_down_gated_add_q8_0(
        down_qs: *const i8,
        down_ds: *const u16,
        shexp_inter_f32: *const f32,
        shexp_gate_scalar: *const f32,
        moe_out: *mut f32,
        hidden: i32,
        inter_local: i32,
        n_tokens: i32,
        stream: *mut c_void,
    );
    pub fn q4_shexp_down_gated_add_bf16(
        down_bf16: *const u16,
        shexp_inter_f32: *const f32,
        shexp_gate_scalar: *const f32,
        moe_out: *mut f32,
        hidden: i32,
        inter_local: i32,
        n_tokens: i32,
        stream: *mut c_void,
    );
    pub fn q4_vec_add_inplace(dst: *mut f32, src: *const f32, n: i64, stream: *mut c_void);
    pub fn q4_mtp_concat_norm(
        tok_embd: *const f32,
        h_trunk: *const f32,
        enorm_w: *const f32,
        hnorm_w: *const f32,
        eh_concat: *mut f32,
        n_embd: i32,
        hc: i32,
        n_tokens: i32,
        eps: f32,
        stream: *mut c_void,
    );
    pub fn q4_mtp_chain_step_advance(
        argmax_idx: *const i32,
        draft_out: *mut i32,
        tok_ids_dev: *mut i32,
        mtp_pos_dev: *mut i32,
        step_idx: i32,
        stream: *mut c_void,
    );
    pub fn q4_argmax_f32(
        logits: *const f32,
        tmp_vals: *mut f32,
        tmp_idxs: *mut i32,
        out_max_val: *mut f32,
        out_max_idx: *mut i32,
        vocab_local: i32,
        vocab_offset: i32,
        stream: *mut c_void,
    );
    pub fn q4_topk32_batch_f32(
        logits: *const f32,
        tmp_vals: *mut f32,
        tmp_idxs: *mut i32,
        out_vals: *mut f32,
        out_idxs: *mut i32,
        vocab_local: i32,
        vocab_offset: i32,
        n_rows: i32,
        stream: *mut c_void,
    );
    pub fn q4_p2p_allreduce_f32(
        local_buf: *mut f32,
        peer_buf: *mut f32,
        local_flag: *mut u32,
        peer_flag: *mut u32,
        seq_counter: *mut u32,
        n_elems: i32,
        rank: i32,
        stream: *mut c_void,
    );
    pub fn q4_p2p_allreduce_hc_combine_f32(
        local_buf: *mut f32,
        res_hc: *mut f32,
        inject: *const f32,
        local_flag: *mut u32,
        peer_flag: *mut u32,
        seq_counter: *mut u32,
        n_embd: i32,
        hc: i32,
        n_tokens: i32,
        stream: *mut c_void,
    );
    pub fn q4_p2p_allreduce_hc_combine_rms_norm(
        local_buf: *mut f32,
        res_hc: *mut f32,
        inject: *const f32,
        gamma: *const f32,
        xn: *mut f32,
        xn_qs: *mut i8,
        xn_ds: *mut f32,
        local_flag: *mut u32,
        peer_flag: *mut u32,
        seq_counter: *mut u32,
        n_embd: i32,
        hc: i32,
        n_tokens: i32,
        eps: f32,
        stream: *mut c_void,
    );
    pub fn q4_p2p_argmax_advance(
        local_val: *const f32,
        local_idx: *const i32,
        draft_out: *mut i32,
        tok_ids_dev: *mut i32,
        mtp_pos_dev: *mut i32,
        local_flag: *mut u32,
        peer_flag: *mut u32,
        seq_counter: *mut u32,
        step_idx: i32,
        stream: *mut c_void,
    );
    pub fn q4_quantize_bf16_to_nvfp4(
        src_bf16: *const u16,
        dst_qs: *mut u8,
        dst_scales: *mut u8,
        out_tensor_scale_dev: *mut f32,
        scratch_u32_dev: *mut u32,
        n_rows: i64,
        k_cols: i64,
        stream: *mut c_void,
    );
    pub fn q4_quantize_q8_0_to_nvfp4(
        raw_q8_0: *const c_void,
        dst_qs: *mut u8,
        dst_scales: *mut u8,
        out_tensor_scale_dev: *mut f32,
        scratch_u32_dev: *mut u32,
        n_rows: i64,
        k_cols: i64,
        stream: *mut c_void,
    );
    pub fn q4_gemv_nvfp4(
        w_qs: *const u8,
        w_scales: *const u8,
        tensor_scale: f32,
        x_qs: *const i8,
        x_ds: *const f32,
        y: *mut f32,
        scale: f32,
        n_rows: i32,
        k_cols: i32,
        n_tokens: i32,
        stream: *mut c_void,
    );
    pub fn q4_embed_nvfp4(
        w_qs: *const u8,
        w_scales: *const u8,
        tensor_scale: f32,
        token_ids: *const i32,
        out_res_hc: *mut f32,
        n_embd: i32,
        hc_mult: i32,
        n_tokens: i32,
        stream: *mut c_void,
    );
    pub fn q4_moe_gate_up_swiglu_nvfp4_q8(
        gate_qs: *const u8,
        gate_scales: *const u8,
        gate_tscales: *const f32,
        up_qs: *const u8,
        up_scales: *const u8,
        up_tscales: *const f32,
        sh_gate_qs: *const u8,
        sh_gate_scales: *const u8,
        sh_gate_ts: f32,
        sh_up_qs: *const u8,
        sh_up_scales: *const u8,
        sh_up_ts: f32,
        x_qs: *const i8,
        x_ds: *const f32,
        topk_ids: *const i32,
        inter_qs: *mut i8,
        inter_ds: *mut f32,
        gpu_expert_limit: i32,
        hidden: i32,
        inter_local: i32,
        top_k: i32,
        n_tokens: i32,
        stream: *mut c_void,
    );
    pub fn q4_moe_down_weighted_sum_nvfp4(
        down_qs: *const u8,
        down_scales: *const u8,
        down_tscales: *const f32,
        sh_down_qs: *const u8,
        sh_down_scales: *const u8,
        sh_down_ts: f32,
        shexp_gate_scalar: *const f32,
        inter_qs: *const i8,
        inter_ds: *const f32,
        topk_ids: *const i32,
        topk_weights: *const f32,
        moe_out: *mut f32,
        gpu_expert_limit: i32,
        hidden: i32,
        inter_local: i32,
        top_k: i32,
        n_tokens: i32,
        stream: *mut c_void,
    );
    pub fn q4_shexp_gate_up_swiglu_nvfp4(
        gate_qs: *const u8,
        gate_scales: *const u8,
        gate_ts: f32,
        up_qs: *const u8,
        up_scales: *const u8,
        up_ts: f32,
        x_qs: *const i8,
        x_ds: *const f32,
        inter_out: *mut f32,
        hidden: i32,
        inter_local: i32,
        n_tokens: i32,
        stream: *mut c_void,
    );
    pub fn q4_shexp_down_gated_add_nvfp4(
        down_qs: *const u8,
        down_scales: *const u8,
        down_ts: f32,
        shexp_inter_f32: *const f32,
        shexp_gate_scalar: *const f32,
        moe_out: *mut f32,
        hidden: i32,
        inter_local: i32,
        n_tokens: i32,
        stream: *mut c_void,
    );
    pub fn q4_dequant_nvfp4_to_bf16(
        w_qs: *const u8,
        w_scales: *const u8,
        tensor_scale: f32,
        dst_bf16: *mut u16,
        n_rows: i64,
        k_cols: i64,
        stream: *mut c_void,
    );
    pub fn q4_swiglu_inplace(gate_io: *mut f32, up_in: *const f32, n: i64, stream: *mut c_void);
    pub fn q4_scale_rows_inplace(
        mat: *mut f32,
        row_scales: *const f32,
        n_tokens: i32,
        hidden: i32,
        stream: *mut c_void,
    );
    pub fn q4_moe_group_tokens_by_expert(
        topk_ids: *const i32,
        topk_weights: *const f32,
        exp_offsets: *mut i32,
        sorted_tok_slot: *mut i32,
        sorted_weights: *mut f32,
        worklist: *mut i32,
        gpu_expert_limit: i32,
        n_experts: i32,
        top_k: i32,
        n_tokens: i32,
        include_shared: i32,
        stream: *mut c_void,
    );
    pub fn q4_moe_gate_up_swiglu_nvfp4_grouped(
        gate_qs: *const u8,
        gate_scales: *const u8,
        gate_tscales: *const f32,
        up_qs: *const u8,
        up_scales: *const u8,
        up_tscales: *const f32,
        sh_gate_qs: *const u8,
        sh_gate_scales: *const u8,
        sh_gate_ts: f32,
        sh_up_qs: *const u8,
        sh_up_scales: *const u8,
        sh_up_ts: f32,
        x_qs: *const i8,
        x_ds: *const f32,
        worklist: *const i32,
        sorted_tok_slot: *const i32,
        inter_qs: *mut i8,
        inter_ds: *mut f32,
        gpu_expert_limit: i32,
        hidden: i32,
        inter_local: i32,
        top_k: i32,
        n_tokens: i32,
        stream: *mut c_void,
    );
    pub fn q4_shexp_down_nvfp4_q8_grouped(
        sh_down_qs: *const u8,
        sh_down_scales: *const u8,
        sh_down_ts: f32,
        shexp_gate_scalar: *const f32,
        inter_qs: *const i8,
        inter_ds: *const f32,
        moe_out: *mut f32,
        hidden: i32,
        inter_local: i32,
        top_k: i32,
        n_slots: i32,
        n_tokens: i32,
        stream: *mut c_void,
    );
    pub fn q4_moe_down_nvfp4_grouped_add(
        down_qs: *const u8,
        down_scales: *const u8,
        down_tscales: *const f32,
        inter_qs: *const i8,
        inter_ds: *const f32,
        worklist: *const i32,
        sorted_tok_slot: *const i32,
        sorted_weights: *const f32,
        moe_out: *mut f32,
        gpu_expert_limit: i32,
        hidden: i32,
        inter_local: i32,
        top_k: i32,
        n_slots: i32,
        n_tokens: i32,
        stream: *mut c_void,
    );
}


pub struct DevBuf {
    pub dev: i32,
    pub ptr: *mut c_void,
    pub bytes: usize,
    pub is_host: bool,
}

unsafe impl Send for DevBuf {}
unsafe impl Sync for DevBuf {}

impl DevBuf {
    pub fn alloc(dev: i32, bytes: usize) -> Result<Self> {
        unsafe {
            let e = q4_cuda_set_device(dev);
            if e != 0 { bail!("cudaSetDevice({}) failed: {}", dev, e); }
            let ptr = q4_cuda_malloc(bytes);
            if ptr.is_null() {
                bail!("cudaMalloc({} bytes) on GPU {} failed (OOM)", bytes, dev);
            }
            Ok(Self { dev, ptr, bytes, is_host: false })
        }
    }

    pub fn alloc_zero_copy_host(dev: i32, bytes: usize) -> Result<Self> {
        unsafe {
            let e = q4_cuda_set_device(dev);
            if e != 0 { bail!("cudaSetDevice({}) failed: {}", dev, e); }
            let ptr = q4_cuda_malloc_host_mapped(bytes);
            if ptr.is_null() {
                bail!("cudaHostAllocMapped({} bytes) failed", bytes);
            }
            Ok(Self { dev, ptr, bytes, is_host: true })
        }
    }

    pub fn alloc_zero_copy_host_zeroed(dev: i32, bytes: usize) -> Result<Self> {
        let buf = Self::alloc_zero_copy_host(dev, bytes)?;
        unsafe {
            std::ptr::write_bytes(buf.ptr as *mut u8, 0, bytes);
        }
        Ok(buf)
    }

    /// Copy `bytes` from this buffer (VRAM or Zero-Copy pinned host) into a host byte slice.
    /// Caller must ensure any preceding GPU writes on `stream` are synchronized when `self.is_host`.
    pub unsafe fn copy_to_host_async(&self, dst: *mut u8, bytes: usize, stream: *mut c_void) {
        if bytes == 0 {
            return;
        }
        unsafe {
            if self.is_host {
                std::ptr::copy_nonoverlapping(self.ptr as *const u8, dst, bytes);
            } else {
                q4_cuda_memcpy_d2h(dst as *mut c_void, self.ptr, bytes, stream);
            }
        }
    }

    /// Copy `bytes` from a host byte slice into this buffer (VRAM or Zero-Copy pinned host).
    pub unsafe fn copy_from_host_async(&self, src: *const u8, bytes: usize, stream: *mut c_void) {
        if bytes == 0 {
            return;
        }
        unsafe {
            if self.is_host {
                std::ptr::copy_nonoverlapping(src, self.ptr as *mut u8, bytes);
            } else {
                q4_cuda_memcpy_h2d(self.ptr, src as *const c_void, bytes, stream);
            }
        }
    }

    #[inline]
    pub fn is_host(&self) -> bool {
        self.is_host
    }

    #[inline]
    pub fn vram_bytes(&self) -> usize {
        if self.is_host { 0 } else { self.bytes }
    }

    pub fn alloc_zeroed(dev: i32, bytes: usize, stream: *mut c_void) -> Result<Self> {
        let buf = Self::alloc(dev, bytes)?;
        unsafe {
            q4_cuda_memset_async(buf.ptr, 0, bytes, stream);
        }
        Ok(buf)
    }

    pub fn as_f32(&self) -> *const f32 { self.ptr as *const f32 }
    pub fn as_f32_mut(&self) -> *mut f32 { self.ptr as *mut f32 }
    pub fn as_i8(&self) -> *const i8 { self.ptr as *const i8 }
    pub fn as_i8_mut(&self) -> *mut i8 { self.ptr as *mut i8 }
    pub fn as_u16(&self) -> *const u16 { self.ptr as *const u16 }
    pub fn as_u16_mut(&self) -> *mut u16 { self.ptr as *mut u16 }
    pub fn as_i32(&self) -> *const i32 { self.ptr as *const i32 }
    pub fn as_i32_mut(&self) -> *mut i32 { self.ptr as *mut i32 }
    pub fn as_u32_mut(&self) -> *mut u32 { self.ptr as *mut u32 }
}

impl Drop for DevBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                if self.is_host {
                    q4_cuda_free_host(self.ptr);
                } else {
                    let _ = q4_cuda_set_device(self.dev);
                    q4_cuda_free(self.ptr);
                }
            }
            self.ptr = ptr::null_mut();
        }
    }
}

pub struct PinnedBuf {
    pub ptr: *mut c_void,
    pub bytes: usize,
}

unsafe impl Send for PinnedBuf {}
unsafe impl Sync for PinnedBuf {}

impl PinnedBuf {
    pub fn alloc(bytes: usize) -> Result<Self> {
        let ptr = unsafe { q4_cuda_malloc_host(bytes) };
        if ptr.is_null() {
            bail!("cudaMallocHost({}) failed", bytes);
        }
        Ok(Self { ptr, bytes })
    }

    pub fn as_slice_mut<T>(&mut self, count: usize) -> &mut [T] {
        assert!(count * std::mem::size_of::<T>() <= self.bytes);
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut T, count) }
    }

    pub fn as_slice<T>(&self, count: usize) -> &[T] {
        assert!(count * std::mem::size_of::<T>() <= self.bytes);
        unsafe { std::slice::from_raw_parts(self.ptr as *const T, count) }
    }
}

impl Drop for PinnedBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { q4_cuda_free_host(self.ptr); }
            self.ptr = ptr::null_mut();
        }
    }
}

pub struct CudaStream {
    pub dev: i32,
    pub raw: *mut c_void,
}

unsafe impl Send for CudaStream {}
unsafe impl Sync for CudaStream {}

impl CudaStream {
    pub fn new(dev: i32) -> Result<Self> {
        unsafe {
            let e = q4_cuda_set_device(dev);
            if e != 0 { bail!("cudaSetDevice({}) failed: {}", dev, e); }
            let raw = q4_cuda_stream_create();
            if raw.is_null() { bail!("cudaStreamCreate failed on GPU {}", dev); }
            Ok(Self { dev, raw })
        }
    }

    pub fn sync(&self) -> Result<()> {
        let e = unsafe { q4_cuda_stream_sync(self.raw) };
        if e != 0 { bail!("cudaStreamSynchronize failed on GPU {}: {}", self.dev, e); }
        Ok(())
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                let _ = q4_cuda_set_device(self.dev);
                q4_cuda_stream_destroy(self.raw);
            }
            self.raw = ptr::null_mut();
        }
    }
}

pub struct CublasHandle {
    pub dev: i32,
    pub raw: *mut c_void,
}

unsafe impl Send for CublasHandle {}
unsafe impl Sync for CublasHandle {}

impl CublasHandle {
    pub fn new(dev: i32, stream: &CudaStream) -> Result<Self> {
        unsafe {
            let e = q4_cuda_set_device(dev);
            if e != 0 { bail!("cudaSetDevice({}) failed: {}", dev, e); }
            let raw = q4_cublas_create(stream.raw);
            if raw.is_null() { bail!("cublasCreate failed on GPU {}", dev); }
            Ok(Self { dev, raw })
        }
    }
}

impl Drop for CublasHandle {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                let _ = q4_cuda_set_device(self.dev);
                q4_cublas_destroy(self.raw);
            }
            self.raw = ptr::null_mut();
        }
    }
}

pub struct CudaGraphExec {
    pub dev: i32,
    pub raw: *mut c_void,
}

unsafe impl Send for CudaGraphExec {}
unsafe impl Sync for CudaGraphExec {}

impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                let _ = q4_cuda_set_device(self.dev);
                q4_cuda_graph_destroy(self.raw);
            }
            self.raw = ptr::null_mut();
        }
    }
}

unsafe extern "C" {
    // Vision encoder (ViT) + multimodal embedding override
    pub fn q4_vit_layernorm_f32(
        x: *const f32,
        w: *const f32,
        b: *const f32,
        y: *mut f32,
        n_rows: i32,
        d_dim: i32,
        eps: f32,
        stream: *mut c_void,
    );
    pub fn q4_vit_add_bias_f32(
        x: *mut f32,
        b: *const f32,
        n_rows: i32,
        d_dim: i32,
        stream: *mut c_void,
    );
    pub fn q4_vit_add_bias_residual_f32(
        dst_residual: *mut f32,
        src: *const f32,
        b: *const f32,
        n_rows: i32,
        d_dim: i32,
        stream: *mut c_void,
    );
    pub fn q4_vit_gelu_f32(x: *mut f32, n: i64, stream: *mut c_void);
    pub fn q4_vit_rope_2d_qkv(
        qkv: *mut f32,
        pos_y: *const i32,
        pos_x: *const i32,
        n_pos: i32,
        n_heads: i32,
        d_head: i32,
        rope_theta: f32,
        stream: *mut c_void,
    );
    pub fn q4_vit_flash_attn_d72(
        qkv: *const f32,
        out: *mut f32,
        n_pos: i32,
        n_heads: i32,
        d_head: i32,
        stream: *mut c_void,
    );
    pub fn q4_embed_override_hc_f32(
        out_res_hc: *mut f32,
        emb_override: *const f32,
        mask: *const i32,
        n_embd: i32,
        hc_mult: i32,
        n_tokens: i32,
        stream: *mut c_void,
    );

    // Native K-Quant (Q4_K, Q5_K, Q6_K) & IQ4_NL kernels
    pub fn q4_repack_q6_k_to_soa(
        raw_q6_k: *const c_void, dst_ql: *mut u8, dst_qh: *mut u8,
        dst_scales: *mut i8, dst_d: *mut u16, n_rows: i64, k_cols: i64, stream: *mut c_void,
    );
    pub fn q4_gemv_q4_k(
        w_raw: *const u8, x_qs: *const i8, x_ds: *const f32,
        y: *mut f32, scale: f32, n_rows: i32, k_cols: i32, n_tokens: i32, stream: *mut c_void,
    );
    pub fn q4_gemv_q5_k(
        w_raw: *const u8, x_qs: *const i8, x_ds: *const f32,
        y: *mut f32, scale: f32, n_rows: i32, k_cols: i32, n_tokens: i32, stream: *mut c_void,
    );
    pub fn q4_gemv_q6_k(
        w_ql: *const u8, w_qh: *const u8, w_scales: *const i8, w_d: *const u16,
        x_qs: *const i8, x_ds: *const f32,
        y: *mut f32, scale: f32, n_rows: i32, k_cols: i32, n_tokens: i32, stream: *mut c_void,
    );
    pub fn q4_embed_iq4_nl(
        w_raw: *const u8, token_ids: *const i32, out_res_hc: *mut f32,
        n_embd: i32, hc_mult: i32, n_tokens: i32, stream: *mut c_void,
    );
    pub fn q4_moe_gate_up_swiglu_q4_k(
        gate_raw: *const u8, up_raw: *const u8,
        gate_ov: *const u8, up_ov: *const u8,
        x_qs: *const i8, x_ds: *const f32,
        topk_ids: *const i32, inter_out: *mut f32,
        gpu_expert_limit: i32, hidden: i32, inter_local: i32, top_k: i32, n_tokens: i32, stream: *mut c_void,
    );
    pub fn q4_moe_gate_up_swiglu_q5_k(
        gate_raw: *const u8, up_raw: *const u8,
        gate_ov: *const u8, up_ov: *const u8,
        x_qs: *const i8, x_ds: *const f32,
        topk_ids: *const i32, inter_out: *mut f32,
        gpu_expert_limit: i32, hidden: i32, inter_local: i32, top_k: i32, n_tokens: i32, stream: *mut c_void,
    );
    pub fn q4_moe_gate_up_swiglu_q6_k(
        g_ql: *const u8, g_qh: *const u8, g_sc: *const i8, g_d: *const u16,
        u_ql: *const u8, u_qh: *const u8, u_sc: *const i8, u_d: *const u16,
        go_ql: *const u8, go_qh: *const u8, go_sc: *const i8, go_d: *const u16,
        uo_ql: *const u8, uo_qh: *const u8, uo_sc: *const i8, uo_d: *const u16,
        x_qs: *const i8, x_ds: *const f32,
        topk_ids: *const i32, inter_out: *mut f32,
        gpu_expert_limit: i32, hidden: i32, inter_local: i32, top_k: i32, n_tokens: i32, stream: *mut c_void,
    );
    pub fn q4_moe_down_weighted_sum_q4_k(
        down_raw: *const u8, down_ov: *const u8,
        inter_qs: *const i8, inter_ds: *const f32,
        topk_ids: *const i32, topk_weights: *const f32, moe_out: *mut f32,
        gpu_expert_limit: i32, hidden: i32, inter_local: i32, top_k: i32, n_tokens: i32, stream: *mut c_void,
    );
    pub fn q4_moe_down_weighted_sum_q5_k(
        down_raw: *const u8, down_ov: *const u8,
        inter_qs: *const i8, inter_ds: *const f32,
        topk_ids: *const i32, topk_weights: *const f32, moe_out: *mut f32,
        gpu_expert_limit: i32, hidden: i32, inter_local: i32, top_k: i32, n_tokens: i32, stream: *mut c_void,
    );
    pub fn q4_moe_down_weighted_sum_q6_k(
        d_ql: *const u8, d_qh: *const u8, d_sc: *const i8, d_d: *const u16,
        do_ql: *const u8, do_qh: *const u8, do_sc: *const i8, do_d: *const u16,
        inter_qs: *const i8, inter_ds: *const f32,
        topk_ids: *const i32, topk_weights: *const f32, moe_out: *mut f32,
        gpu_expert_limit: i32, hidden: i32, inter_local: i32, top_k: i32, n_tokens: i32, stream: *mut c_void,
    );
    pub fn q4_shexp_gate_up_swiglu_q4_k(
        g_raw: *const u8, u_raw: *const u8,
        x_qs: *const i8, x_ds: *const f32,
        inter_out: *mut f32, hidden: i32, sh_local: i32, n_tokens: i32, stream: *mut c_void,
    );
    pub fn q4_shexp_gate_up_swiglu_q5_k(
        g_raw: *const u8, u_raw: *const u8,
        x_qs: *const i8, x_ds: *const f32,
        inter_out: *mut f32, hidden: i32, sh_local: i32, n_tokens: i32, stream: *mut c_void,
    );
    pub fn q4_shexp_down_gated_add_q4_k(
        d_raw: *const u8, inter_qs: *const i8, inter_ds: *const f32,
        gate_scalar: *const f32, out_accum: *mut f32, hidden: i32, sh_local: i32, n_tokens: i32, stream: *mut c_void,
    );
    pub fn q4_shexp_down_gated_add_q5_k(
        d_raw: *const u8, inter_qs: *const i8, inter_ds: *const f32,
        gate_scalar: *const f32, out_accum: *mut f32, hidden: i32, sh_local: i32, n_tokens: i32, stream: *mut c_void,
    );
    pub fn q4_moe_gate_up_swiglu_iq4_xs(
        gate_raw: *const u8, up_raw: *const u8,
        gate_ov: *const u8, up_ov: *const u8,
        x_qs: *const i8, x_ds: *const f32,
        topk_ids: *const i32, inter_out: *mut f32,
        gpu_expert_limit: i32, hidden: i32, inter_local: i32, top_k: i32, n_tokens: i32, stream: *mut c_void,
    );
    pub fn q4_moe_down_weighted_sum_iq4_xs(
        down_raw: *const u8, down_ov: *const u8,
        inter_qs: *const i8, inter_ds: *const f32,
        topk_ids: *const i32, topk_weights: *const f32, moe_out: *mut f32,
        gpu_expert_limit: i32, hidden: i32, inter_local: i32, top_k: i32, n_tokens: i32, stream: *mut c_void,
    );
    pub fn q4_embed_q5_k(
        w_raw: *const u8, token_ids: *const i32, out_res_hc: *mut f32,
        n_embd: i32, hc_mult: i32, n_tokens: i32, stream: *mut c_void,
    );
}
