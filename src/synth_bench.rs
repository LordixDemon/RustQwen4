//! Full 40-layer real-dimension Qwen4-35B-A3B synthetic benchmark & stage profiler.
//! Allocates exact Qwen4-35B-A3B tensor dimensions directly on 1x or 2x RTX 4090 (+ Xeon AVX-512 hybrid)
//! to measure real silicon tok/s and per-op microsecond breakdown before/alongside real GGUF testing!

use crate::config::Qwen4Config;
use crate::cpu_experts::CpuExpertStorage;
use crate::cuda_ffi::*;
use crate::gguf::GgmlType;
use crate::weights::*;
use anyhow::Result;
use std::ffi::c_void;
use std::time::Instant;

fn make_qwen4_35b_config() -> Qwen4Config {
    let n_layers = 40;
    let is_recurrent: Vec<bool> = (0..n_layers).map(|i| (i + 1) % 4 != 0).collect();
    let compress_ratios: Vec<usize> = (0..n_layers).map(|i| if (i + 1) % 4 == 0 { 4 } else { 0 }).collect();
    Qwen4Config {
        n_layers,
        n_vocab: 248_320,
        n_embd: 2048,
        n_heads: 16,
        n_kv_heads: 2,
        head_dim: 256,
        rope_dim: 64,
        rope_theta: 10_000_000.0,
        rms_eps: 1e-6,
        n_experts: 256,
        n_experts_used: 8,
        moe_inter: 512,
        shexp_inter: 512,
        hc_count: 4,
        hc_low_rank: 256,
        ssm_conv_kernel: 4,
        ssm_state_size: 128,
        ssm_k_heads: 16,
        ssm_v_heads: 32,
        is_recurrent,
        indexer_n_heads: 4,
        indexer_head_dim: 128,
        indexer_top_k: 2048,
        compress_ratios,
        ple_layer: Some(1),
        ple_ngram_size: 3,
        ple_heads_per_ngram: 8,
        ple_n_heads: 16,
        ple_head_dim: 128,
        ple_conv_kernel: 4,
        ple_eos_token_id: 248044,
        ple_multipliers: vec![1, 2, 3],
        ple_head_offsets: vec![0; 16],
        ple_head_vocab_sizes: vec![1000; 16],
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SynthMode {
    Q8_0,
    Bf16,
    NvFp4,
}

fn alloc_mat(dev: i32, mode: SynthMode, n_rows: usize, k_cols: usize, stream: *mut c_void) -> Result<GpuMatrix> {
    match mode {
        SynthMode::Bf16 => Ok(GpuMatrix::Bf16 {
            data: DevBuf::alloc_zeroed(dev, n_rows * k_cols * 2, stream)?,
            n_rows,
            k_cols,
        }),
        SynthMode::Q8_0 => Ok(GpuMatrix::Q8Soa {
            qs: DevBuf::alloc_zeroed(dev, n_rows * k_cols, stream)?,
            ds: DevBuf::alloc_zeroed(dev, n_rows * (k_cols / 32) * 2, stream)?,
            n_rows,
            k_cols,
        }),
        SynthMode::NvFp4 => Ok(GpuMatrix::NvFp4 {
            qs: DevBuf::alloc_zeroed(dev, n_rows * (k_cols / 2), stream)?,
            scales: DevBuf::alloc_zeroed(dev, n_rows * (k_cols / 16), stream)?,
            tensor_scale: 0.01,
            n_rows,
            k_cols,
        }),
    }
}

fn alloc_exps(dev: i32, mode: SynthMode, n_exp: usize, n_rows: usize, k_cols: usize, stream: *mut c_void) -> Result<GpuExpertMatrix> {
    if n_exp == 0 {
        return match mode {
            SynthMode::Bf16 => Ok(GpuExpertMatrix::Bf16 { data: DevBuf::alloc(dev, 256)? }),
            SynthMode::Q8_0 => Ok(GpuExpertMatrix::Q8Soa { qs: DevBuf::alloc(dev, 256)?, ds: DevBuf::alloc(dev, 256)? }),
            SynthMode::NvFp4 => Ok(GpuExpertMatrix::NvFp4 {
                qs: DevBuf::alloc(dev, 256)?,
                scales: DevBuf::alloc(dev, 256)?,
                tensor_scales: DevBuf::alloc(dev, 256)?,
            }),
        };
    }
    match mode {
        SynthMode::Bf16 => Ok(GpuExpertMatrix::Bf16 {
            data: DevBuf::alloc_zeroed(dev, n_exp * n_rows * k_cols * 2, stream)?,
        }),
        SynthMode::Q8_0 => Ok(GpuExpertMatrix::Q8Soa {
            qs: DevBuf::alloc_zeroed(dev, n_exp * n_rows * k_cols, stream)?,
            ds: DevBuf::alloc_zeroed(dev, n_exp * n_rows * (k_cols / 32) * 2, stream)?,
        }),
        SynthMode::NvFp4 => Ok(GpuExpertMatrix::NvFp4 {
            qs: DevBuf::alloc_zeroed(dev, n_exp * n_rows * (k_cols / 2), stream)?,
            scales: DevBuf::alloc_zeroed(dev, n_exp * n_rows * (k_cols / 16), stream)?,
            tensor_scales: DevBuf::alloc_zeroed(dev, n_exp * 4, stream)?,
        }),
    }
}

pub fn run_synth_bench(num_gpus: usize, mode: SynthMode, use_graph: bool, gpu_experts_override: Option<usize>, steps: usize) -> Result<()> {
    let cfg = make_qwen4_35b_config();
    if num_gpus == 2 {
        assert_eq!(unsafe { q4_cuda_enable_p2p(0, 1) }, 0);
    }

    let gpu_expert_limit = if let Some(lim) = gpu_experts_override {
        lim.min(256)
    } else {
        match (mode, num_gpus) {
            (SynthMode::NvFp4, _) => 256, // ALL 256/256 experts fit even on 1x RTX 4090!
            (SynthMode::Q8_0, 2) => 256,
            (SynthMode::Q8_0, _) => 140,
            (SynthMode::Bf16, 2) => 144,
            (SynthMode::Bf16, _) => 56,
        }
    };
    let is_bf16 = mode == SynthMode::Bf16;

    println!(
        "\n=== SYNTHETIC FULL 40-LAYER QWEN4-35B-A3B BENCH ({}x RTX 4090, {}, gpu_experts={}/256, graph={}) ===",
        num_gpus,
        match mode { SynthMode::Bf16 => "BF16", SynthMode::Q8_0 => "Q8_0", SynthMode::NvFp4 => "NVFP4" },
        gpu_expert_limit,
        use_graph && gpu_expert_limit == 256,
    );

    let t_alloc = Instant::now();
    // Build synthetic shard weights on each GPU
    let shards: Vec<GpuShardWeights> = (0..num_gpus)
        .map(|rank| -> Result<GpuShardWeights> {
            let dev = rank as i32;
            let s = CudaStream::new(dev)?;
            let hc_dim = cfg.hc_count * cfg.n_embd;
            let tok_embd = alloc_mat(dev, mode, cfg.n_vocab, cfg.n_embd, s.raw)?;
            let hc_head = HcWeights {
                norm: DevBuf::alloc_zeroed(dev, hc_dim * 4, s.raw)?,
                down_inject: alloc_mat(dev, SynthMode::Bf16, cfg.hc_low_rank, hc_dim, s.raw)?,
                up: alloc_mat(dev, SynthMode::Bf16, hc_dim, cfg.hc_low_rank, s.raw)?,
            };
            let vocab_per = (cfg.n_vocab + num_gpus - 1) / num_gpus;
            let vocab_offset = rank * vocab_per;
            let vocab_local = (vocab_offset + vocab_per).min(cfg.n_vocab) - vocab_offset;
            let output_shard = alloc_mat(dev, mode, vocab_local, cfg.n_embd, s.raw)?;

            let kh_loc = cfg.ssm_k_heads / num_gpus;
            let vh_loc = cfg.ssm_v_heads / num_gpus;
            let conv_dim_loc = (2 * kh_loc + vh_loc) * cfg.ssm_state_size;
            let val_dim_loc = vh_loc * cfg.ssm_state_size;
            let nh_loc = cfg.n_heads / num_gpus;
            let nkvh_loc = cfg.n_kv_heads / num_gpus;
            let inter_loc = cfg.moe_inter / num_gpus;
            let sh_loc = cfg.shexp_inter / num_gpus;

            let mut layers = Vec::with_capacity(cfg.n_layers);
            for il in 0..cfg.n_layers {
                let ple = if cfg.ple_layer == Some(il) {
                    Some(PleLayerWeights {
                        key: alloc_mat(dev, mode, hc_dim, cfg.n_embd, s.raw)?,
                        value: alloc_mat(dev, mode, cfg.n_embd, cfg.n_embd, s.raw)?,
                        norm_key: DevBuf::alloc_zeroed(dev, hc_dim * 4, s.raw)?,
                        norm_query: DevBuf::alloc_zeroed(dev, hc_dim * 4, s.raw)?,
                        norm_conv: DevBuf::alloc_zeroed(dev, hc_dim * 4, s.raw)?,
                        conv1d_bf16: DevBuf::alloc_zeroed(dev, hc_dim * 4 * 2, s.raw)?,
                    })
                } else {
                    None
                };
                let hc_attn = HcWeights {
                    norm: DevBuf::alloc_zeroed(dev, hc_dim * 4, s.raw)?,
                    down_inject: alloc_mat(dev, SynthMode::Bf16, cfg.hc_low_rank + cfg.hc_count, hc_dim, s.raw)?,
                    up: alloc_mat(dev, SynthMode::Bf16, hc_dim, cfg.hc_low_rank, s.raw)?,
                };
                let hc_ffn = HcWeights {
                    norm: DevBuf::alloc_zeroed(dev, hc_dim * 4, s.raw)?,
                    down_inject: alloc_mat(dev, SynthMode::Bf16, cfg.hc_low_rank + cfg.hc_count, hc_dim, s.raw)?,
                    up: alloc_mat(dev, SynthMode::Bf16, hc_dim, cfg.hc_low_rank, s.raw)?,
                };
                let attn = if cfg.is_recurrent[il] {
                    AttnWeights::DeltaNet(DeltaNetLayerWeights {
                        qkv_gate: alloc_mat(dev, mode, conv_dim_loc + val_dim_loc, cfg.n_embd, s.raw)?,
                        conv1d: DevBuf::alloc_zeroed(dev, conv_dim_loc * 4 * 4, s.raw)?,
                        dt_bias: DevBuf::alloc_zeroed(dev, vh_loc * 4, s.raw)?,
                        ssm_a: DevBuf::alloc_zeroed(dev, vh_loc * 4, s.raw)?,
                        beta_alpha: alloc_mat(dev, SynthMode::Bf16, 2 * vh_loc, cfg.n_embd, s.raw)?,
                        ssm_norm: DevBuf::alloc_zeroed(dev, cfg.ssm_state_size * 4, s.raw)?,
                        ssm_out: alloc_mat(dev, mode, cfg.n_embd, val_dim_loc, s.raw)?,
                    })
                } else {
                    AttnWeights::FullAttn(FullAttnLayerWeights {
                        wq: alloc_mat(dev, mode, nh_loc * 2 * cfg.head_dim, cfg.n_embd, s.raw)?,
                        wk: alloc_mat(dev, mode, nkvh_loc * cfg.head_dim, cfg.n_embd, s.raw)?,
                        wv: alloc_mat(dev, mode, nkvh_loc * cfg.head_dim, cfg.n_embd, s.raw)?,
                        wo: alloc_mat(dev, mode, cfg.n_embd, nh_loc * cfg.head_dim, s.raw)?,
                        q_norm: DevBuf::alloc_zeroed(dev, cfg.head_dim * 4, s.raw)?,
                        k_norm: DevBuf::alloc_zeroed(dev, cfg.head_dim * 4, s.raw)?,
                        idx_q_proj: alloc_mat(dev, SynthMode::Bf16, cfg.indexer_n_heads * cfg.indexer_head_dim, cfg.n_embd, s.raw)?,
                        idx_k_proj: alloc_mat(dev, SynthMode::Bf16, cfg.indexer_head_dim, cfg.n_embd, s.raw)?,
                        idx_q_norm: DevBuf::alloc_zeroed(dev, cfg.indexer_head_dim * 4, s.raw)?,
                        idx_k_norm: DevBuf::alloc_zeroed(dev, cfg.indexer_head_dim * 4, s.raw)?,
                    })
                };
                // Initialize router with diverse deterministic weights so top-8 hits realistic mix of GPU & CPU experts!
                let mut router_host = vec![0f32; cfg.n_experts * cfg.n_embd];
                for e in 0..cfg.n_experts {
                    // Spread scores across all 256 experts evenly
                    router_host[e * cfg.n_embd + (e % cfg.n_embd)] = 1.0 + ((e * 37 + il * 13) % 256) as f32 * 0.001;
                }
                let router_f32 = DevBuf::alloc(dev, router_host.len() * 4)?;
                unsafe {
                    q4_cuda_memcpy_h2d(router_f32.ptr, router_host.as_ptr() as *const c_void, router_host.len() * 4, s.raw);
                }
                let moe = MoeWeights {
                    router: GpuMatrix::F32 { data: router_f32, n_rows: cfg.n_experts, k_cols: cfg.n_embd },
                    gate_exps: alloc_exps(dev, mode, gpu_expert_limit, inter_loc, cfg.n_embd, s.raw)?,
                    up_exps: alloc_exps(dev, mode, gpu_expert_limit, inter_loc, cfg.n_embd, s.raw)?,
                    down_exps: alloc_exps(dev, mode, gpu_expert_limit, cfg.n_embd, inter_loc, s.raw)?,
                    gpu_expert_limit,
                    shexp_gate_inp_f32: DevBuf::alloc_zeroed(dev, cfg.n_embd * 4, s.raw)?,
                    shexp_gate: alloc_mat(dev, mode, sh_loc, cfg.n_embd, s.raw)?,
                    shexp_up: alloc_mat(dev, mode, sh_loc, cfg.n_embd, s.raw)?,
                    shexp_down: alloc_mat(dev, mode, cfg.n_embd, sh_loc, s.raw)?,
                };
                layers.push(LayerWeights { ple, hc_attn, attn, hc_ffn, moe });
            }
            s.sync()?;

            let mut total_vram = tok_embd.vram_bytes() + output_shard.vram_bytes();
            for l in &layers {
                total_vram += l.moe.gate_exps.vram_bytes() + l.moe.up_exps.vram_bytes() + l.moe.down_exps.vram_bytes();
            }
            Ok(GpuShardWeights {
                tok_embd,
                layers,
                hc_head,
                output_shard,
                mtp_output_shard: None,
                vocab_offset,
                vocab_local,
                mtp: None,
                total_vram_bytes: total_vram,
            })
        })
        .collect::<Result<Vec<_>>>()?;

    let cpu_experts: Vec<CpuExpertStorage> = if gpu_expert_limit < cfg.n_experts {
        let gtype = if is_bf16 { GgmlType::Bf16 } else { GgmlType::Q8_0 };
        let gu_bytes = gtype.nbytes(cfg.n_experts * cfg.moe_inter * cfg.n_embd);
        let dn_bytes = gtype.nbytes(cfg.n_experts * cfg.n_embd * cfg.moe_inter);
        let dummy_gu = vec![0u8; gu_bytes];
        let dummy_dn = vec![0u8; dn_bytes];
        (0..cfg.n_layers)
            .map(|_| CpuExpertStorage::build(gtype, gpu_expert_limit, cfg.n_experts, cfg.n_embd, cfg.moe_inter, &dummy_gu, &dummy_gu, &dummy_dn))
            .collect()
    } else {
        (0..cfg.n_layers).map(|_| CpuExpertStorage::None).collect()
    };

    let mut engine = crate::engine::Qwen4Engine::from_synthetic(
        cfg, shards, cpu_experts, num_gpus, 16384, gpu_expert_limit, use_graph,
    )?;
    println!("Synthetic 40L model allocated in {:.2}s", t_alloc.elapsed().as_secs_f64());

    // Prefill 128 tokens
    let prompt: Vec<i32> = (0..128).map(|i| (i * 17 + 5) as i32).collect();
    let _ = engine.prefill(&prompt[..16], false)?; // warmup
    let _ = engine.forward_batch(&[42], false)?; // warmup + CUDA graph capture
    engine.reset()?;

    let t_pp = Instant::now();
    let _ = engine.prefill(&prompt, false)?;
    let pp_s = t_pp.elapsed().as_secs_f64();

    // Decode `steps` tokens
    let t_tg = Instant::now();
    for s in 0..steps {
        let _ = engine.forward_batch(&[(s % 1000) as i32], false)?;
    }
    let tg_s = t_tg.elapsed().as_secs_f64();

    // Also benchmark T=4 batched decode (exact MTP draft-3 verify step!)
    let t_v4 = Instant::now();
    let v4_iters = 20;
    for s in 0..v4_iters {
        let _ = engine.forward_batch(&[(s as i32) + 1, (s as i32) + 2, (s as i32) + 3, (s as i32) + 4], false)?;
    }
    let v4_s = t_v4.elapsed().as_secs_f64();
    let v4_ms_per_4tok = v4_s * 1000.0 / v4_iters as f64;

    println!(
        "  Prefill pp128:      {:7.1} tok/s ({:.1} ms)",
        128.0 / pp_s,
        pp_s * 1000.0
    );
    println!(
        "  Decode tg{:<3} (T=1): {:7.1} tok/s ({:.2} ms/tok)",
        steps,
        steps as f64 / tg_s,
        tg_s * 1000.0 / steps as f64
    );
    println!(
        "  MTP Verify (T=4):   {:7.2} ms/4-tok => projected MTP (75% acc, ~2.8 tok/step): ~{:.0} tok/s!",
        v4_ms_per_4tok,
        2800.0 / (v4_ms_per_4tok + 0.35),
    );
    Ok(())
}
