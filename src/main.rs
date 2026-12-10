mod config;
mod cpu_experts;
mod cuda_ffi;
mod engine;
mod gguf;
mod nvfp4_file;
mod ple_table;
mod sampler;
mod server;
mod vision;
mod synth_bench;
mod tokenizer;
mod weights;
#[cfg(test)]
mod tests;

use anyhow::Result;
use clap::{Parser, Subcommand};
use engine::{EngineOptions, Qwen4Engine};
use sampler::{Sampler, SamplingParams};
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser)]
#[command(
    name = "qwen4-engine",
    about = "Ultra-optimized Rust + CUDA (sm_89 RTX 4090) inference engine for Qwen4-35B-A3B (1x & 2x GPU, Q8_0 & BF16, MTP)"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Inspect GGUF metadata, tensor breakdown, and VRAM budget
    Inspect {
        #[arg(short, long)]
        model: PathBuf,
    },
    /// Generate text from a prompt with live token streaming
    Generate {
        #[arg(short, long)]
        model: PathBuf,
        #[arg(long)]
        mtp: Option<PathBuf>,
        #[arg(long, default_value_t = 0)]
        mtp_draft: usize,
        #[arg(short, long, default_value_t = 2)]
        gpus: usize,
        #[arg(long, default_value_t = 32768)]
        max_seq: usize,
        #[arg(long, default_value_t = 21.8)]
        vram_budget: f64,
        #[arg(long)]
        gpu_experts: Option<usize>,
        #[arg(long, default_value_t = true)]
        cuda_graphs: bool,
        #[arg(short, long)]
        prompt: String,
        #[arg(long)]
        system: Option<String>,
        #[arg(long, default_value_t = false)]
        raw: bool,
        #[arg(long, default_value_t = false)]
        thinking: bool,
        /// Reasoning effort level: off | low | high | xhigh | max | ultra
        #[arg(long)]
        reasoning_effort: Option<String>,
        /// Override Max/Ultra self-verification passes (0..6)
        #[arg(long)]
        thinking_passes: Option<usize>,
        /// Minimum thinking tokens floor before allowing </think>
        #[arg(long)]
        min_thinking_tokens: Option<usize>,
        /// Maximum thinking tokens before gracefully closing </think>
        #[arg(long)]
        max_thinking_tokens: Option<usize>,
        #[arg(short = 'n', long, default_value_t = 256)]
        max_tokens: usize,
        #[arg(long, default_value_t = 0.0)]
        temp: f32,
        #[arg(long, default_value_t = 20)]
        top_k: usize,
        #[arg(long, default_value_t = 0.95)]
        top_p: f32,
        #[arg(long, default_value_t = 0.0)]
        presence_penalty: f32,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    /// Benchmark prefill & decode speed across 1x or 2x RTX 4090
    Bench {
        #[arg(short, long)]
        model: PathBuf,
        #[arg(long)]
        mtp: Option<PathBuf>,
        #[arg(long, default_value_t = 0)]
        mtp_draft: usize,
        #[arg(short, long, default_value_t = 2)]
        gpus: usize,
        #[arg(long, default_value_t = 32768)]
        max_seq: usize,
        #[arg(long, default_value_t = 21.8)]
        vram_budget: f64,
        #[arg(long)]
        gpu_experts: Option<usize>,
        #[arg(long, default_value_t = true)]
        cuda_graphs: bool,
        #[arg(long, default_value_t = 128)]
        prompt_len: usize,
        #[arg(long, default_value_t = 128)]
        gen_len: usize,
        #[arg(long, default_value_t = 3)]
        runs: usize,
    },
    /// Compare two models side-by-side (e.g. Q8_0 vs BF16): logits KL divergence, thinking trace, and speed
    Compare {
        #[arg(long)]
        model_a: PathBuf,
        #[arg(long)]
        model_b: PathBuf,
        #[arg(short, long, default_value_t = 2)]
        gpus: usize,
        #[arg(long)]
        gpus_a: Option<usize>,
        #[arg(long)]
        gpus_b: Option<usize>,
        #[arg(long, default_value_t = 16384)]
        max_seq: usize,
        #[arg(long, default_value_t = 21.8)]
        vram_budget: f64,
        #[arg(short, long)]
        prompt: String,
        #[arg(long)]
        system: Option<String>,
        #[arg(long, default_value_t = true)]
        thinking: bool,
        #[arg(short = 'n', long, default_value_t = 256)]
        max_tokens: usize,
    },
    /// Convert BF16 or Q8_0 GGUF to native NVFP4 (FP4 E2M1 + per-16 FP8 E4M3) on RTX 4090 GPU
    QuantizeNvfp4 {
        #[arg(short, long)]
        input: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        /// Keep token_embd and output (lm_head) in original BF16/Q8_0 precision
        #[arg(long, default_value_t = false)]
        keep_head_full: bool,
        /// Only quantize routed MoE experts (ffn_*_exps) to NVFP4; keep attn/DeltaNet/shexp/embd/lm_head full precision
        #[arg(long, default_value_t = false)]
        moe_only: bool,
    },
    /// Synthetic full 40-layer Qwen4-35B-A3B hardware benchmark (1x/2x 4090, Q8_0/BF16/NVFP4)
    BenchSynth {
        #[arg(short, long, default_value_t = 2)]
        gpus: usize,
        #[arg(long, default_value_t = false)]
        bf16: bool,
        #[arg(long, default_value_t = false)]
        nvfp4: bool,
        #[arg(long, default_value_t = true)]
        cuda_graphs: bool,
        #[arg(long)]
        gpu_experts: Option<usize>,
        #[arg(long, default_value_t = 64)]
        steps: usize,
    },
    /// Profile per-stage GPU timings in microseconds (T=1, T=3, T=4, T=64, MTP)
    Profile {
        #[arg(short, long)]
        model: PathBuf,
        #[arg(long)]
        mtp: Option<PathBuf>,
        #[arg(short, long, default_value_t = 1)]
        gpus: usize,
        #[arg(long, default_value_t = 65536)]
        max_seq: usize,
        #[arg(long, default_value_t = 21.8)]
        vram_budget: f64,
        #[arg(long, default_value_t = 5)]
        iters: usize,
    },
    /// Start OpenAI-compatible HTTP API server (/v1/chat/completions)
    Serve {
        #[arg(short, long)]
        model: PathBuf,
        #[arg(long)]
        mtp: Option<PathBuf>,
        #[arg(long, default_value_t = 0)]
        mtp_draft: usize,
        #[arg(long)]
        mmproj: Option<PathBuf>,
        #[arg(short, long, default_value_t = 2)]
        gpus: usize,
        #[arg(long, default_value_t = 32768)]
        max_seq: usize,
        #[arg(long, default_value_t = 21.8)]
        vram_budget: f64,
        #[arg(long)]
        gpu_experts: Option<usize>,
        #[arg(long, default_value_t = true)]
        cuda_graphs: bool,
        #[arg(long, default_value = "0.0.0.0:8080")]
        bind: String,
    },
}

fn kl_divergence(p_logits: &[f32], q_logits: &[f32]) -> (f64, f64, usize, usize) {
    let softmax = |xs: &[f32]| -> (Vec<f64>, usize) {
        let mut max_v = f32::NEG_INFINITY;
        let mut argmax = 0usize;
        for (i, &v) in xs.iter().enumerate() {
            if v > max_v { max_v = v; argmax = i; }
        }
        let mut exps = Vec::with_capacity(xs.len());
        let mut sum = 0.0f64;
        for &v in xs {
            let e = ((v - max_v) as f64).exp();
            sum += e;
            exps.push(e);
        }
        for e in &mut exps { *e /= sum; }
        (exps, argmax)
    };
    let (p, arg_p) = softmax(p_logits);
    let (q, arg_q) = softmax(q_logits);
    let mut kl = 0.0f64;
    for (&pi, &qi) in p.iter().zip(q.iter()) {
        if pi > 1e-12 {
            kl += pi * (pi / qi.max(1e-12)).ln();
        }
    }
    let mut dot = 0.0f64;
    let mut np = 0.0f64;
    let mut nq = 0.0f64;
    for (&a, &b) in p_logits.iter().zip(q_logits.iter()) {
        let af = a as f64;
        let bf = b as f64;
        dot += af * bf;
        np += af * af;
        nq += bf * bf;
    }
    let cos = dot / (np.sqrt() * nq.sqrt()).max(1e-12);
    (kl, cos, arg_p, arg_q)
}

fn main() -> Result<()> {
    if std::env::var("RAYON_NUM_THREADS").is_err() {
        let logical = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(16);
        let physical = (logical / 2).max(1);
        let _ = rayon::ThreadPoolBuilder::new().num_threads(physical).build_global();
    }
    let cli = Cli::parse();
    match cli.cmd {
        Command::Inspect { model } => {
            if nvfp4_file::NvFp4ModelFile::is_nvfp4_file(&model) {
                let nv = nvfp4_file::NvFp4ModelFile::open(&model)?;
                let gguf = gguf::GgufModelFiles::open(std::path::Path::new(&nv.manifest.source_gguf))?;
                let cfg = config::Qwen4Config::from_gguf(&gguf)?;
                let src = weights::TensorSource::NvFp4(&nv);
                let mut nv_bytes = 0u64;
                let mut nv_count = 0usize;
                for e in nv.manifest.tensors.values() {
                    nv_bytes += e.qs_bytes + e.scales_bytes;
                    if e.dtype == "nvfp4" { nv_count += 1; }
                }
                println!("Format: NVFP4 (source GGUF: {})", nv.manifest.source_gguf);
                println!("Tensors: {} total ({} NVFP4 quantized)", nv.manifest.tensors.len(), nv_count);
                println!("Core NVFP4 size: {:.2} GiB", nv_bytes as f64 / (1024.0 * 1024.0 * 1024.0));
                let lim1 = weights::compute_gpu_expert_limit(&src, &cfg, 1, 21.8, None)?;
                let lim2 = weights::compute_gpu_expert_limit(&src, &cfg, 2, 21.8, None)?;
                println!("Auto GPU experts/layer: 1x4090={}/256, 2x4090={}/256", lim1, lim2);
            } else {
                let gguf = gguf::GgufModelFiles::open(&model)?;
                let cfg = config::Qwen4Config::from_gguf(&gguf)?;
                let src = weights::TensorSource::Gguf(&gguf);
                println!("Shards: {}", gguf.shard_paths.len());
                println!("Tensors: {}", gguf.tensors.len());
                println!("{:#?}", cfg);
                let mut ple_bytes = 0usize;
                let mut core_bytes = 0usize;
                for (name, t) in &gguf.tensors {
                    if name.contains("per_layer_token_embd") {
                        ple_bytes += t.nbytes;
                    } else {
                        core_bytes += t.nbytes;
                    }
                }
                println!(
                    "Core size: {:.2} GiB | PLE size: {:.2} GiB",
                    core_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                    ple_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                );
                let lim1 = weights::compute_gpu_expert_limit(&src, &cfg, 1, 21.8, None)?;
                let lim2 = weights::compute_gpu_expert_limit(&src, &cfg, 2, 21.8, None)?;
                println!("Auto GPU experts/layer: 1x4090={}/256, 2x4090={}/256", lim1, lim2);
            }
        }

        Command::Generate {
            model, mtp, mtp_draft, gpus, max_seq, vram_budget, gpu_experts, cuda_graphs,
            prompt, system, raw, thinking, reasoning_effort, thinking_passes,
            min_thinking_tokens, max_thinking_tokens, max_tokens, temp, top_k, top_p,
            presence_penalty, seed,
        } => {
            let opts = EngineOptions {
                num_gpus: gpus,
                max_seq,
                vram_budget_gib: vram_budget,
                gpu_experts_override: gpu_experts,
                use_cuda_graphs: cuda_graphs,
                mtp_path: mtp,
                mtp_draft_steps: mtp_draft,
                mmproj_path: None,
            };
            let effort = tokenizer::ReasoningEffort::from_effort_and_thinking(
                reasoning_effort.as_deref(),
                if reasoning_effort.is_some() { None } else { Some(thinking) },
            )?;
            let (mut engine, tokenizer) = Qwen4Engine::load(&model, opts)?;
            let is_cyrillic = prompt.chars().filter(|c| ('\u{0400}'..='\u{04FF}').contains(c)).count() >= 4;
            let formatted = if raw {
                prompt
            } else {
                tokenizer.format_chat_with_effort(system.as_deref(), &prompt, effort)
            };
            let prompt_ids = tokenizer.encode(&formatted, true);
            let thinking_ctrl = if raw {
                None
            } else {
                Some(engine::ThinkingControl::from_effort(
                    &tokenizer,
                    effort,
                    max_tokens,
                    is_cyrillic,
                    false,
                    thinking_passes,
                    min_thinking_tokens,
                    max_thinking_tokens,
                ))
            };
            eprintln!(
                "[gen] Prompt tokens: {} | effort={} (native={})",
                prompt_ids.len(),
                effort.as_str(),
                effort.native_effort_str(),
            );

            let sp = SamplingParams {
                temperature: temp,
                top_k,
                top_p,
                min_p: 0.0,
                presence_penalty,
                seed,
            };
            let mut sampler = Sampler::new(sp);
            let mm = engine::MultimodalPrompt {
                prompt_tokens: &prompt_ids,
                cache_key_tokens: &prompt_ids,
                mrope_positions: &[],
                final_rope_delta: 0,
                image_spans: Vec::new(),
            };

            let mut stdout = std::io::stdout();
            let stats = engine.generate_multimodal_controlled(
                &mm,
                max_tokens,
                &mut sampler,
                false,
                &[],
                thinking_ctrl.as_ref(),
                |id| tokenizer.is_stop(id),
                |tok| {
                    let bytes = tokenizer.decode_token_bytes(tok);
                    let _ = stdout.write_all(&bytes);
                    let _ = stdout.flush();
                },
            )?;
            println!();
            let n_gen = stats.generated_tokens.len();
            let pp_tps = stats.prompt_tokens as f64 / stats.prefill_s.max(1e-9);
            let tg_tps = n_gen.saturating_sub(1) as f64 / stats.decode_s.max(1e-9);
            eprintln!(
                "[stats] prefill: {} tok in {:.1}ms ({:.1} tok/s) | decode: {} tok in {:.1}ms ({:.1} tok/s, {:.2} ms/tok) | think={} tok (ultra_ext={})",
                stats.prompt_tokens,
                stats.prefill_s * 1000.0,
                pp_tps,
                n_gen,
                stats.decode_s * 1000.0,
                tg_tps,
                if n_gen > 1 { stats.decode_s * 1000.0 / (n_gen - 1) as f64 } else { 0.0 },
                stats.thinking_tokens,
                stats.think_extensions,
            );
            if stats.mtp_drafted > 0 {
                eprintln!(
                    "[stats] MTP: {}/{} accepted ({:.1}%)",
                    stats.mtp_accepted,
                    stats.mtp_drafted,
                    100.0 * stats.mtp_accepted as f64 / stats.mtp_drafted as f64
                );
            }
        }

        Command::Bench {
            model, mtp, mtp_draft, gpus, max_seq, vram_budget, gpu_experts, cuda_graphs,
            prompt_len, gen_len, runs,
        } => {
            let opts = EngineOptions {
                num_gpus: gpus,
                max_seq,
                vram_budget_gib: vram_budget,
                gpu_experts_override: gpu_experts,
                use_cuda_graphs: cuda_graphs,
                mtp_path: mtp,
                mtp_draft_steps: mtp_draft,
                mmproj_path: None,
            };
            let (mut engine, tokenizer) = Qwen4Engine::load(&model, opts)?;

            let seed_text = "Write a detailed Rust implementation of a lock-free ring buffer with acquire-release memory ordering and explain every cache-line optimization. ";
            let mut prompt_ids = Vec::new();
            let unit = tokenizer.encode(seed_text, false);
            while prompt_ids.len() < prompt_len {
                prompt_ids.extend_from_slice(&unit);
            }
            prompt_ids.truncate(prompt_len);

            // Warmup run (captures CUDA graph if eligible)
            {
                let mut sp = Sampler::new(SamplingParams::greedy());
                let _ = engine.generate(&prompt_ids[..prompt_len.min(16)], 8, &mut sp, |_| false, |_| {})?;
            }

            let mut pp_rates = Vec::new();
            let mut tg_rates = Vec::new();
            for r in 0..runs {
                let mut sp = Sampler::new(SamplingParams::greedy());
                let t0 = Instant::now();
                let stats = engine.generate(&prompt_ids, gen_len, &mut sp, |_| false, |_| {})?;
                let _ = t0;
                let pp = stats.prompt_tokens as f64 / stats.prefill_s.max(1e-9);
                let tg = stats.generated_tokens.len().saturating_sub(1) as f64 / stats.decode_s.max(1e-9);
                pp_rates.push(pp);
                tg_rates.push(tg);
                println!(
                    "Run {}/{}: pp{} = {:7.1} tok/s ({:6.1}ms) | tg{} = {:7.1} tok/s ({:5.2} ms/tok){}",
                    r + 1,
                    runs,
                    prompt_len,
                    pp,
                    stats.prefill_s * 1000.0,
                    gen_len,
                    tg,
                    stats.decode_s * 1000.0 / (gen_len.saturating_sub(1).max(1) as f64),
                    if stats.mtp_drafted > 0 {
                        format!(" | MTP accept {:.1}%", 100.0 * stats.mtp_accepted as f64 / stats.mtp_drafted as f64)
                    } else {
                        String::new()
                    }
                );
            }
            let avg_pp: f64 = pp_rates.iter().sum::<f64>() / pp_rates.len() as f64;
            let avg_tg: f64 = tg_rates.iter().sum::<f64>() / tg_rates.len() as f64;
            println!(
                "=== AVERAGE ({} GPU, gpu_experts={}/256, graph={}) === pp{}: {:.1} tok/s | tg{}: {:.1} tok/s ({:.2} ms/tok)",
                gpus, engine.gpu_expert_limit, engine.can_use_cuda_graph(), prompt_len, avg_pp, gen_len, avg_tg, 1000.0 / avg_tg,
            );
        }

        Command::Compare {
            model_a, model_b, gpus, gpus_a, gpus_b, max_seq, vram_budget, prompt, system, thinking, max_tokens,
        } => {
            let ga = gpus_a.unwrap_or(gpus);
            let gb = gpus_b.unwrap_or(gpus);
            println!("=== SIDE-BY-SIDE MODEL COMPARISON ===");
            println!("Model A ({} GPU): {}", ga, model_a.display());
            println!("Model B ({} GPU): {}", gb, model_b.display());

            let run_one = |path: &PathBuf, ng: usize| -> Result<(Vec<f32>, Vec<i32>, String, f64, f64)> {
                let opts = EngineOptions {
                    num_gpus: ng,
                    max_seq,
                    vram_budget_gib: vram_budget,
                    ..Default::default()
                };
                let (mut engine, tok) = Qwen4Engine::load(path, opts)?;
                let formatted = tok.format_chat(system.as_deref(), &prompt, thinking);
                let prompt_ids = tok.encode(&formatted, true);
                engine.reset()?;
                let (_, logits_opt) = engine.prefill(&prompt_ids, true)?;
                let first_logits = logits_opt.unwrap();

                let mut sampler = Sampler::new(SamplingParams::greedy());
                let stats = engine.generate(&prompt_ids, max_tokens, &mut sampler, |id| tok.is_stop(id), |_| {})?;
                let text = tok.decode(&stats.generated_tokens);
                let pp = stats.prompt_tokens as f64 / stats.prefill_s.max(1e-9);
                let tg = stats.generated_tokens.len().saturating_sub(1) as f64 / stats.decode_s.max(1e-9);
                Ok((first_logits, stats.generated_tokens, text, pp, tg))
            };

            let (lg_a, toks_a, text_a, pp_a, tg_a) = run_one(&model_a, ga)?;
            let (lg_b, toks_b, text_b, pp_b, tg_b) = run_one(&model_b, gb)?;

            // KL(P_B || P_A): reference = B (BF16), quant = A (Q8_0)
            let (kl, cos, top_b, top_a) = kl_divergence(&lg_b, &lg_a);
            let mut diverge_at = None;
            let min_len = toks_a.len().min(toks_b.len());
            for i in 0..min_len {
                if toks_a[i] != toks_b[i] {
                    diverge_at = Some(i);
                    break;
                }
            }

            println!("\n--- QUANTITATIVE FIDELITY (B = reference vs A) ---");
            println!("First-token KL(B || A):  {:.6}", kl);
            println!("Logits cosine sim:       {:.6}", cos);
            println!("First-token Top-1 match: {} (A={}, B={})", top_a == top_b, top_a, top_b);
            println!(
                "Greedy trajectory match: {}",
                match diverge_at {
                    None if toks_a.len() == toks_b.len() => format!("100% IDENTICAL ({} tokens)", toks_a.len()),
                    None => format!("identical prefix ({} tokens)", min_len),
                    Some(pos) => format!("diverged at token #{} (len A={}, B={})", pos, toks_a.len(), toks_b.len()),
                }
            );
            println!("Speed Model A:           pp={:.1} tok/s | tg={:.1} tok/s", pp_a, tg_a);
            println!("Speed Model B:           pp={:.1} tok/s | tg={:.1} tok/s", pp_b, tg_b);

            let (think_a, ans_a) = server::split_thinking(&text_a);
            let (think_b, ans_b) = server::split_thinking(&text_b);
            println!("\n--- MODEL A (<think>) ---\n{}", think_a.unwrap_or_default());
            println!("\n--- MODEL A (answer) ---\n{}", ans_a);
            println!("\n--- MODEL B (<think>) ---\n{}", think_b.unwrap_or_default());
            println!("\n--- MODEL B (answer) ---\n{}", ans_b);
        }

        Command::QuantizeNvfp4 { input, output, keep_head_full, moe_only } => {
            nvfp4_file::quantize_gguf_to_nvfp4(&input, &output, keep_head_full, moe_only)?;
        }

        Command::BenchSynth { gpus, bf16, nvfp4, cuda_graphs, gpu_experts, steps } => {
            let mode = if nvfp4 {
                synth_bench::SynthMode::NvFp4
            } else if bf16 {
                synth_bench::SynthMode::Bf16
            } else {
                synth_bench::SynthMode::Q8_0
            };
            synth_bench::run_synth_bench(gpus, mode, cuda_graphs, gpu_experts, steps)?;
        }

        Command::Profile { model, mtp, gpus, max_seq, vram_budget, iters } => {
            let opts = EngineOptions {
                num_gpus: gpus,
                max_seq,
                vram_budget_gib: vram_budget,
                mtp_path: mtp,
                mtp_draft_steps: 2,
                ..Default::default()
            };
            let (mut engine, _tok) = Qwen4Engine::load(&model, opts)?;
            engine.profile_stages(&[1, 3, 4, 64, 128, 256], iters)?;
        }

        Command::Serve {
            model, mtp, mtp_draft, mmproj, gpus, max_seq, vram_budget, gpu_experts, cuda_graphs, bind,
        } => {
            let label = model.file_name().and_then(|s| s.to_str()).unwrap_or("qwen4-35b-a3b").to_string();
            let opts = EngineOptions {
                num_gpus: gpus,
                max_seq,
                vram_budget_gib: vram_budget,
                gpu_experts_override: gpu_experts,
                use_cuda_graphs: cuda_graphs,
                mtp_path: mtp,
                mtp_draft_steps: mtp_draft,
                mmproj_path: mmproj,
            };
            let (engine, tokenizer) = Qwen4Engine::load(&model, opts)?;
            server::run_server(engine, tokenizer, &bind, &label)?;
        }
    }
    Ok(())
}
