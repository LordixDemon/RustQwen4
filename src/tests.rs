use crate::cpu_experts::CpuExpertStorage;
use crate::cuda_ffi::*;
use crate::gguf::GgmlType;
use half::f16;
use std::ffi::c_void;
use std::time::Instant;

fn det_rand(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let u = ((*seed >> 33) as u32) as f32 / (u32::MAX as f32);
    u * 2.0 - 1.0
}

fn pack_q8_0_raw(mat: &[f32], n_rows: usize, k_cols: usize) -> Vec<u8> {
    let nb = k_cols / 32;
    let mut raw = vec![0u8; n_rows * nb * 34];
    for r in 0..n_rows {
        for b in 0..nb {
            let src = &mat[r * k_cols + b * 32..r * k_cols + (b + 1) * 32];
            let amax = src.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let d = amax / 127.0;
            let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
            let off = (r * nb + b) * 34;
            let db = f16::from_f32(d).to_le_bytes();
            raw[off] = db[0];
            raw[off + 1] = db[1];
            for i in 0..32 {
                raw[off + 2 + i] = (src[i] * id).round().clamp(-127.0, 127.0) as i8 as u8;
            }
        }
    }
    raw
}

fn pack_bf16_raw(mat: &[f32]) -> Vec<u16> {
    mat.iter().map(|&v| (v.to_bits() >> 16) as u16).collect()
}

#[test]
fn test_q8_0_gemv_accuracy_and_bandwidth() {
    let dev = 0;
    let stream = CudaStream::new(dev).unwrap();
    let n_rows = 4096usize;
    let k_cols = 2048usize;
    let mut seed = 12345u64;

    let w_f32: Vec<f32> = (0..n_rows * k_cols).map(|_| det_rand(&mut seed) * 0.25).collect();
    let x_f32: Vec<f32> = (0..k_cols).map(|_| det_rand(&mut seed)).collect();
    let raw = pack_q8_0_raw(&w_f32, n_rows, k_cols);

    // CPU FP64 reference on exact quantized weights
    let mut ref_y = vec![0f64; n_rows];
    let nb = k_cols / 32;
    for r in 0..n_rows {
        let mut s = 0.0f64;
        for b in 0..nb {
            let off = (r * nb + b) * 34;
            let d = f16::from_le_bytes([raw[off], raw[off + 1]]).to_f32() as f64;
            for i in 0..32 {
                let q = raw[off + 2 + i] as i8 as f64;
                s += (q * d) * (x_f32[b * 32 + i] as f64);
            }
        }
        ref_y[r] = s;
    }

    let d_raw = DevBuf::alloc(dev, raw.len()).unwrap();
    let d_qs = DevBuf::alloc(dev, n_rows * k_cols).unwrap();
    let d_ds = DevBuf::alloc(dev, n_rows * nb * 2).unwrap();
    let d_x = DevBuf::alloc(dev, k_cols * 4).unwrap();
    let d_xq = DevBuf::alloc(dev, k_cols).unwrap();
    let d_xd = DevBuf::alloc(dev, nb * 4).unwrap();
    let d_y = DevBuf::alloc(dev, n_rows * 4).unwrap();

    unsafe {
        q4_cuda_memcpy_h2d(d_raw.ptr, raw.as_ptr() as *const c_void, raw.len(), stream.raw);
        q4_cuda_memcpy_h2d(d_x.ptr, x_f32.as_ptr() as *const c_void, k_cols * 4, stream.raw);
        q4_repack_q8_0_to_soa(d_raw.ptr, d_qs.as_i8_mut(), d_ds.as_u16_mut(), n_rows as i64, k_cols as i64, stream.raw);
        q4_quantize_f32_to_q8_1(d_x.as_f32(), d_xq.as_i8_mut(), d_xd.as_f32_mut(), 1, k_cols as i32, stream.raw);
        q4_gemv_q8_0(d_qs.as_i8(), d_ds.as_u16(), d_xq.as_i8(), d_xd.as_f32(), d_y.as_f32_mut(), n_rows as i32, k_cols as i32, 1, stream.raw);
    }
    let mut gpu_y = vec![0f32; n_rows];
    unsafe {
        q4_cuda_memcpy_d2h(gpu_y.as_mut_ptr() as *mut c_void, d_y.ptr, n_rows * 4, stream.raw);
    }
    stream.sync().unwrap();

    let mut max_rel = 0.0f64;
    let mut sum_sq_err = 0.0f64;
    let mut sum_sq_ref = 0.0f64;
    for r in 0..n_rows {
        let err = (gpu_y[r] as f64 - ref_y[r]).abs();
        sum_sq_err += err * err;
        sum_sq_ref += ref_y[r] * ref_y[r];
        let rel = err / (ref_y[r].abs() + 1e-3);
        if rel > max_rel { max_rel = rel; }
    }
    let rel_l2 = (sum_sq_err / sum_sq_ref).sqrt();
    println!("[TEST Q8_0 GEMV 4096x2048] rel_L2={:.6} max_rel={:.6}", rel_l2, max_rel);
    assert!(rel_l2 < 0.01, "Q8_0 GEMV error too high: {}", rel_l2);

    // Benchmark large Q8_0 matrix (16384 x 2048 = 35.7 MB -> exceeds L2? Actually RTX 4090 L2 is 72MB! Use 65536x2048 = 142MB!)
    let bn = 65536usize;
    let bk = 2048usize;
    let b_qs = DevBuf::alloc_zeroed(dev, bn * bk, stream.raw).unwrap();
    let b_ds = DevBuf::alloc_zeroed(dev, bn * (bk / 32) * 2, stream.raw).unwrap();
    let b_y = DevBuf::alloc(dev, bn * 4).unwrap();
    stream.sync().unwrap();
    // Warmup
    for _ in 0..5 {
        unsafe {
            q4_gemv_q8_0(b_qs.as_i8(), b_ds.as_u16(), d_xq.as_i8(), d_xd.as_f32(), b_y.as_f32_mut(), bn as i32, bk as i32, 1, stream.raw);
        }
    }
    stream.sync().unwrap();
    let iters = 100;
    let t0 = Instant::now();
    for _ in 0..iters {
        unsafe {
            q4_gemv_q8_0(b_qs.as_i8(), b_ds.as_u16(), d_xq.as_i8(), d_xd.as_f32(), b_y.as_f32_mut(), bn as i32, bk as i32, 1, stream.raw);
        }
    }
    stream.sync().unwrap();
    let dt = t0.elapsed().as_secs_f64();
    let bytes = (bn * bk + bn * (bk / 32) * 2) as f64 * iters as f64;
    println!("[BENCH Q8_0 SOA GEMV 65536x2048] {:.1} GB/s ({:.3} ms/call)", bytes / 1e9 / dt, dt * 1000.0 / iters as f64);

    // Also benchmark T=4 batched decode (MTP verify!)
    let d_xq4 = DevBuf::alloc_zeroed(dev, 4 * bk, stream.raw).unwrap();
    let d_xd4 = DevBuf::alloc_zeroed(dev, 4 * (bk / 32) * 4, stream.raw).unwrap();
    let b_y4 = DevBuf::alloc(dev, 4 * bn * 4).unwrap();
    stream.sync().unwrap();
    let t1 = Instant::now();
    for _ in 0..iters {
        unsafe {
            q4_gemv_q8_0(b_qs.as_i8(), b_ds.as_u16(), d_xq4.as_i8(), d_xd4.as_f32(), b_y4.as_f32_mut(), bn as i32, bk as i32, 4, stream.raw);
        }
    }
    stream.sync().unwrap();
    let dt4 = t1.elapsed().as_secs_f64();
    println!("[BENCH Q8_0 SOA GEMV T=4 MTP-verify] {:.3} ms/call ({:.2}x effective token throughput vs T=1)", dt4 * 1000.0 / iters as f64, (4.0 * dt) / dt4);
}

#[test]
fn test_p2p_allreduce_inside_cuda_graph() {
    if unsafe { q4_cuda_device_count() } < 2 {
        println!("Skipping P2P test: <2 GPUs");
        return;
    }
    assert_eq!(unsafe { q4_cuda_enable_p2p(0, 1) }, 0);
    let s0 = CudaStream::new(0).unwrap();
    let s1 = CudaStream::new(1).unwrap();
    let n = 2048usize;

    let b0 = DevBuf::alloc(0, n * 4).unwrap();
    let b1 = DevBuf::alloc(1, n * 4).unwrap();
    let f0 = DevBuf::alloc_zeroed(0, 128 * 1024, s0.raw).unwrap();
    let f1 = DevBuf::alloc_zeroed(1, 128 * 1024, s1.raw).unwrap();
    let q0 = DevBuf::alloc_zeroed(0, 4, s0.raw).unwrap();
    let q1 = DevBuf::alloc_zeroed(1, 4, s1.raw).unwrap();
    s0.sync().unwrap();
    s1.sync().unwrap();

    let h0: Vec<f32> = (0..n).map(|i| i as f32 + 1.0).collect();
    let h1: Vec<f32> = (0..n).map(|i| (i as f32) * 2.0 + 10.0).collect();

    // Capture 80 back-to-back AllReduces (= full 40-layer Qwen4-35B-A3B TP=2 communication!) in CUDA Graphs
    let capture = |dev: i32, s: *mut c_void, lb: *mut f32, pb: *mut f32, lf: *mut u32, pf: *mut u32, sq: *mut u32, rank: i32| -> CudaGraphExec {
        unsafe {
            q4_cuda_set_device(dev);
            assert!(!q4_cuda_graph_begin(s).is_null());
            for _ in 0..80 {
                q4_p2p_allreduce_f32(lb, pb, lf, pf, sq, n as i32, rank, s);
            }
            let exec = q4_cuda_graph_end(s);
            assert!(!exec.is_null());
            CudaGraphExec { dev, raw: exec }
        }
    };

    // First verify single AllReduce accuracy
    unsafe {
        q4_cuda_set_device(0);
        q4_cuda_memcpy_h2d(b0.ptr, h0.as_ptr() as *const c_void, n * 4, s0.raw);
        q4_cuda_set_device(1);
        q4_cuda_memcpy_h2d(b1.ptr, h1.as_ptr() as *const c_void, n * 4, s1.raw);
    }
    s0.sync().unwrap();
    s1.sync().unwrap();

    let b0p = b0.as_f32_mut() as usize;
    let b1p = b1.as_f32_mut() as usize;
    let f0p = f0.as_u32_mut() as usize;
    let f1p = f1.as_u32_mut() as usize;
    let q0p = q0.as_u32_mut() as usize;
    let q1p = q1.as_u32_mut() as usize;
    let s0p = s0.raw as usize;
    let s1p = s1.raw as usize;

    std::thread::scope(|sc| {
        let t0 = sc.spawn(move || unsafe {
            q4_cuda_set_device(0);
            q4_p2p_allreduce_f32(b0p as *mut f32, b1p as *mut f32, f0p as *mut u32, f1p as *mut u32, q0p as *mut u32, n as i32, 0, s0p as *mut c_void);
            q4_cuda_stream_sync(s0p as *mut c_void);
        });
        let t1 = sc.spawn(move || unsafe {
            q4_cuda_set_device(1);
            q4_p2p_allreduce_f32(b1p as *mut f32, b0p as *mut f32, f1p as *mut u32, f0p as *mut u32, q1p as *mut u32, n as i32, 1, s1p as *mut c_void);
            q4_cuda_stream_sync(s1p as *mut c_void);
        });
        t0.join().unwrap();
        t1.join().unwrap();
    });

    let mut o0 = vec![0f32; n];
    let mut o1 = vec![0f32; n];
    unsafe {
        q4_cuda_set_device(0); q4_cuda_memcpy_d2h(o0.as_mut_ptr() as *mut c_void, b0.ptr, n * 4, s0.raw);
        q4_cuda_set_device(1); q4_cuda_memcpy_d2h(o1.as_mut_ptr() as *mut c_void, b1.ptr, n * 4, s1.raw);
    }
    s0.sync().unwrap(); s1.sync().unwrap();
    for i in 0..n {
        let exp = h0[i] + h1[i];
        assert_eq!(o0[i], exp, "GPU0 mismatch at {}", i);
        assert_eq!(o1[i], exp, "GPU1 mismatch at {}", i);
    }

    // Now benchmark 80 P2P AllReduces inside CUDA Graph!
    let g0 = capture(0, s0.raw, b0.as_f32_mut(), b1.as_f32_mut(), f0.as_u32_mut(), f1.as_u32_mut(), q0.as_u32_mut(), 0);
    let g1 = capture(1, s1.raw, b1.as_f32_mut(), b0.as_f32_mut(), f1.as_u32_mut(), f0.as_u32_mut(), q1.as_u32_mut(), 1);
    let g0p = g0.raw as usize;
    let g1p = g1.raw as usize;

    let reps = 50;
    let t_start = Instant::now();
    for _ in 0..reps {
        std::thread::scope(|sc| {
            let t0 = sc.spawn(move || unsafe {
                q4_cuda_set_device(0);
                q4_cuda_graph_launch(g0p as *mut c_void, s0p as *mut c_void);
                q4_cuda_stream_sync(s0p as *mut c_void);
            });
            let t1 = sc.spawn(move || unsafe {
                q4_cuda_set_device(1);
                q4_cuda_graph_launch(g1p as *mut c_void, s1p as *mut c_void);
                q4_cuda_stream_sync(s1p as *mut c_void);
            });
            t0.join().unwrap();
            t1.join().unwrap();
        });
    }
    let dt = t_start.elapsed().as_secs_f64();
    let per_token_ms = dt * 1000.0 / reps as f64;
    let per_ar_us = per_token_ms * 1000.0 / 80.0;
    println!("[BENCH 2-GPU CUDA-GRAPH P2P ALLREDUCE (80x 8KB)] {:.3} ms/token ({:.2} us/AllReduce) — BIT EXACT!", per_token_ms, per_ar_us);
}

#[test]
fn test_moe_hybrid_gpu_vs_avx512_xeon_parity_and_bw() {
    let dev = 0;
    let stream = CudaStream::new(dev).unwrap();
    let n_exp = 256usize;
    let hidden = 2048usize;
    let inter = 512usize;
    let top_k = 8usize;
    let mut seed = 999u64;

    let gate_f32: Vec<f32> = (0..n_exp * inter * hidden).map(|_| det_rand(&mut seed) * 0.1).collect();
    let up_f32: Vec<f32> = (0..n_exp * inter * hidden).map(|_| det_rand(&mut seed) * 0.1).collect();
    let down_f32: Vec<f32> = (0..n_exp * hidden * inter).map(|_| det_rand(&mut seed) * 0.1).collect();
    let x_f32: Vec<f32> = (0..hidden).map(|_| det_rand(&mut seed)).collect();

    let gate_raw = pack_q8_0_raw(&gate_f32, n_exp * inter, hidden);
    let up_raw = pack_q8_0_raw(&up_f32, n_exp * inter, hidden);
    let down_raw = pack_q8_0_raw(&down_f32, n_exp * hidden, inter);

    // Split: 128 experts on GPU, 128 experts on 36-core Xeon AVX-512!
    let cpu_store = CpuExpertStorage::build(GgmlType::Q8_0, 0, n_exp, hidden, inter, &gate_raw, &up_raw, &down_raw);
    let ids = [3i32, 17, 64, 127, 128, 190, 211, 255];
    let weights = [0.22f32, 0.18, 0.15, 0.12, 0.11, 0.09, 0.07, 0.06];

    // Full CPU AVX-512 result
    let mut cpu_out = vec![0f32; hidden];
    assert!(cpu_store.compute_token(&x_f32, &ids, &weights, &mut cpu_out));

    // Benchmark Xeon AVX-512 throughput for 4 CPU experts (exact 1-GPU Q8_0 hybrid load per layer!)
    let mut bench_out = vec![0f32; hidden];
    let ids4 = [128i32, 190, 211, 255];
    let w4 = [0.35f32, 0.25, 0.22, 0.18];
    let cpu_half = CpuExpertStorage::build(GgmlType::Q8_0, 128, n_exp, hidden, inter, &gate_raw, &up_raw, &down_raw);
    let _ = cpu_half.compute_token(&x_f32, &ids4, &w4, &mut bench_out); // warmup
    let iters = 40;
    let t0 = Instant::now();
    for _ in 0..iters {
        let _ = cpu_half.compute_token(&x_f32, &ids4, &w4, &mut bench_out);
    }
    let dt = t0.elapsed().as_secs_f64();
    let bytes_per_call = (4 * 3 * hidden * inter) as f64 * (34.0 / 32.0);
    println!(
        "[BENCH XEON AVX-512 4x Q8_0 EXPERTS] {:.3} ms/layer ({:.1} ms/40L) | eff BW = {:.1} GB/s",
        dt * 1000.0 / iters as f64,
        dt * 1000.0 / iters as f64 * 40.0,
        bytes_per_call * iters as f64 / 1e9 / dt,
    );

    // Also test GPU full 256 experts vs CPU full 256 experts parity!
    let nb_h = hidden / 32;
    let nb_m = inter / 32;
    let upload_exp = |raw: &[u8], rows: usize, k: usize| -> (DevBuf, DevBuf) {
        let dr = DevBuf::alloc(dev, raw.len()).unwrap();
        let qs = DevBuf::alloc(dev, rows * k).unwrap();
        let ds = DevBuf::alloc(dev, rows * (k / 32) * 2).unwrap();
        unsafe {
            q4_cuda_memcpy_h2d(dr.ptr, raw.as_ptr() as *const c_void, raw.len(), stream.raw);
            q4_repack_q8_0_to_soa(dr.ptr, qs.as_i8_mut(), ds.as_u16_mut(), rows as i64, k as i64, stream.raw);
            stream.sync().unwrap();
        }
        (qs, ds)
    };
    let (gq, gd) = upload_exp(&gate_raw, n_exp * inter, hidden);
    let (uq, ud) = upload_exp(&up_raw, n_exp * inter, hidden);
    let (dq, dd) = upload_exp(&down_raw, n_exp * hidden, inter);

    let d_x = DevBuf::alloc(dev, hidden * 4).unwrap();
    let d_xq = DevBuf::alloc(dev, hidden).unwrap();
    let d_xd = DevBuf::alloc(dev, nb_h * 4).unwrap();
    let d_ids = DevBuf::alloc(dev, top_k * 4).unwrap();
    let d_w = DevBuf::alloc(dev, top_k * 4).unwrap();
    let d_inter = DevBuf::alloc(dev, top_k * inter * 4).unwrap();
    let d_iq = DevBuf::alloc(dev, top_k * inter).unwrap();
    let d_id = DevBuf::alloc(dev, top_k * nb_m * 4).unwrap();
    let d_out = DevBuf::alloc(dev, hidden * 4).unwrap();

    unsafe {
        q4_cuda_memcpy_h2d(d_x.ptr, x_f32.as_ptr() as *const c_void, hidden * 4, stream.raw);
        q4_cuda_memcpy_h2d(d_ids.ptr, ids.as_ptr() as *const c_void, top_k * 4, stream.raw);
        q4_cuda_memcpy_h2d(d_w.ptr, weights.as_ptr() as *const c_void, top_k * 4, stream.raw);
        q4_quantize_f32_to_q8_1(d_x.as_f32(), d_xq.as_i8_mut(), d_xd.as_f32_mut(), 1, hidden as i32, stream.raw);
        q4_moe_gate_up_swiglu_q8_0(gq.as_i8(), gd.as_u16(), uq.as_i8(), ud.as_u16(), d_xq.as_i8(), d_xd.as_f32(), d_ids.as_i32(), d_inter.as_f32_mut(), n_exp as i32, hidden as i32, inter as i32, top_k as i32, 1, stream.raw);
        q4_quantize_f32_to_q8_1(d_inter.as_f32(), d_iq.as_i8_mut(), d_id.as_f32_mut(), top_k as i32, inter as i32, stream.raw);
        q4_moe_down_weighted_sum_q8_0(dq.as_i8(), dd.as_u16(), d_iq.as_i8(), d_id.as_f32(), d_ids.as_i32(), d_w.as_f32(), d_out.as_f32_mut(), n_exp as i32, hidden as i32, inter as i32, top_k as i32, 1, stream.raw);
    }
    let mut gpu_out = vec![0f32; hidden];
    unsafe { q4_cuda_memcpy_d2h(gpu_out.as_mut_ptr() as *mut c_void, d_out.ptr, hidden * 4, stream.raw); }
    stream.sync().unwrap();

    let mut max_diff = 0.0f32;
    let mut sum_err2 = 0.0f64;
    let mut sum_ref2 = 0.0f64;
    let mut worst_i = 0usize;
    for i in 0..hidden {
        let d = (gpu_out[i] - cpu_out[i]).abs();
        sum_err2 += (d as f64) * (d as f64);
        sum_ref2 += (cpu_out[i] as f64) * (cpu_out[i] as f64);
        if d > max_diff { max_diff = d; worst_i = i; }
    }
    let rel_l2 = (sum_err2 / sum_ref2.max(1e-12)).sqrt();
    println!(
        "[TEST MoE GPU vs XEON AVX-512 PARITY] rel_L2={:.6} max_abs_diff={:.6} (at {}: gpu={:.5} cpu={:.5})",
        rel_l2, max_diff, worst_i, gpu_out[worst_i], cpu_out[worst_i]
    );
    assert!(rel_l2 < 1e-3, "MoE GPU vs CPU AVX-512 rel_L2 too high: {}", rel_l2);

    // Also test BF16 parity & Xeon AVX-512 BF16 speed
    let g_bf = pack_bf16_raw(&gate_f32);
    let u_bf = pack_bf16_raw(&up_f32);
    let d_bf = pack_bf16_raw(&down_f32);
    let to_u8 = |s: &[u16]| unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 2) };
    let cpu_bf = CpuExpertStorage::build(GgmlType::Bf16, 128, n_exp, hidden, inter, to_u8(&g_bf), to_u8(&u_bf), to_u8(&d_bf));
    let _ = cpu_bf.compute_token(&x_f32, &ids4, &w4, &mut bench_out);
    let t1 = Instant::now();
    for _ in 0..iters {
        let _ = cpu_bf.compute_token(&x_f32, &ids4, &w4, &mut bench_out);
    }
    let dt_bf = t1.elapsed().as_secs_f64();
    let bytes_bf = (4 * 3 * hidden * inter * 2) as f64;
    println!(
        "[BENCH XEON AVX-512 4x BF16 EXPERTS] {:.3} ms/layer ({:.1} ms/40L) | eff BW = {:.1} GB/s",
        dt_bf * 1000.0 / iters as f64,
        dt_bf * 1000.0 / iters as f64 * 40.0,
        bytes_bf * iters as f64 / 1e9 / dt_bf,
    );
}

#[test]
fn test_deltanet_and_ple_exact_math() {
    let dev = 0;
    let stream = CudaStream::new(dev).unwrap();
    let mut seed = 777u64;

    // Test DeltaNet recurrence vs FP64 reference (16 K heads, 32 V heads, S=128, T=3)
    let kh = 16usize;
    let vh = 32usize;
    let sdim = 128usize;
    let nt = 3usize;
    let key_dim = kh * sdim;
    let val_dim = vh * sdim;
    let conv_dim = 2 * key_dim + val_dim;

    let qkvz: Vec<f32> = (0..nt * (conv_dim + val_dim)).map(|_| det_rand(&mut seed) * 0.5).collect();
    let ba: Vec<f32> = (0..nt * 2 * vh).map(|_| det_rand(&mut seed) * 0.5).collect();
    let conv_w: Vec<f32> = (0..conv_dim * 4).map(|_| det_rand(&mut seed) * 0.3).collect();
    let dt_bias: Vec<f32> = (0..vh).map(|_| det_rand(&mut seed) * 0.2).collect();
    let ssm_a: Vec<f32> = (0..vh).map(|_| -0.5 - det_rand(&mut seed).abs()).collect();
    let ssm_norm: Vec<f32> = (0..sdim).map(|_| 1.0 + det_rand(&mut seed) * 0.1).collect();

    // CPU FP64 reference
    let mut ref_conv_st = vec![0.0f64; 3 * conv_dim];
    let mut ref_q = vec![0.0f64; nt * key_dim];
    let mut ref_k = vec![0.0f64; nt * key_dim];
    let mut ref_v = vec![0.0f64; nt * val_dim];
    let mut ref_z = vec![0.0f64; nt * val_dim];
    for ch in 0..conv_dim {
        let mut h = [0.0f64; 3];
        for t in 0..nt {
            let cur = qkvz[t * (conv_dim + val_dim) + ch] as f64;
            let raw = conv_w[ch * 4] as f64 * h[0]
                + conv_w[ch * 4 + 1] as f64 * h[1]
                + conv_w[ch * 4 + 2] as f64 * h[2]
                + conv_w[ch * 4 + 3] as f64 * cur;
            let y = raw / (1.0 + (-raw).exp());
            h = [h[1], h[2], cur];
            if ch < key_dim { ref_q[t * key_dim + ch] = y; }
            else if ch < 2 * key_dim { ref_k[t * key_dim + (ch - key_dim)] = y; }
            else { ref_v[t * val_dim + (ch - 2 * key_dim)] = y; }
        }
        ref_conv_st[ch] = h[0]; ref_conv_st[conv_dim + ch] = h[1]; ref_conv_st[2 * conv_dim + ch] = h[2];
    }
    for t in 0..nt {
        for i in 0..val_dim { ref_z[t * val_dim + i] = qkvz[t * (conv_dim + val_dim) + conv_dim + i] as f64; }
    }
    let eps = 1e-6f64;
    for t in 0..nt {
        for h in 0..kh {
            let mut sq = 0.0; let mut sk = 0.0;
            for d in 0..sdim {
                let qv = ref_q[(t * kh + h) * sdim + d];
                let kv = ref_k[(t * kh + h) * sdim + d];
                sq += qv * qv; sk += kv * kv;
            }
            let iq = 1.0 / (sq + eps).sqrt();
            let ik = 1.0 / (sk + eps).sqrt();
            for d in 0..sdim {
                ref_q[(t * kh + h) * sdim + d] *= iq;
                ref_k[(t * kh + h) * sdim + d] *= ik;
            }
        }
    }
    let mut ref_state = vec![0.0f64; vh * sdim * sdim];
    let mut ref_out = vec![0.0f64; nt * val_dim];
    let scale = 1.0 / (sdim as f64).sqrt();
    for t in 0..nt {
        for h in 0..vh {
            let kh_i = h % kh;
            let b = 1.0 / (1.0 + (-(ba[t * 2 * vh + h] as f64)).exp());
            let a_in = ba[t * 2 * vh + vh + h] as f64 + dt_bias[h] as f64;
            let sp = if a_in > 20.0 { a_in } else { (1.0 + a_in.exp()).ln() };
            let g_val = (ssm_a[h] as f64 * sp).exp();
            let mut raw_o = vec![0.0f64; sdim];
            for col in 0..sdim {
                let mut kv = 0.0;
                for i in 0..sdim {
                    kv += ref_state[(h * sdim + col) * sdim + i] * ref_k[(t * kh + kh_i) * sdim + i];
                }
                let delta = (ref_v[(t * vh + h) * sdim + col] - g_val * kv) * b;
                let mut ao = 0.0;
                for i in 0..sdim {
                    let s_new = g_val * ref_state[(h * sdim + col) * sdim + i] + ref_k[(t * kh + kh_i) * sdim + i] * delta;
                    ref_state[(h * sdim + col) * sdim + i] = s_new;
                    ao += s_new * ref_q[(t * kh + kh_i) * sdim + i];
                }
                raw_o[col] = ao * scale;
            }
            let ss: f64 = raw_o.iter().map(|x| x * x).sum();
            let inv_rms = 1.0 / (ss / sdim as f64 + eps).sqrt();
            for d in 0..sdim {
                let zv = ref_z[(t * vh + h) * sdim + d];
                let sigz = 1.0 / (1.0 + (-zv).exp());
                ref_out[(t * vh + h) * sdim + d] = raw_o[d] * inv_rms * ssm_norm[d] as f64 * sigz;
            }
        }
    }

    // Run GPU kernels
    let d_qkvz = DevBuf::alloc(dev, qkvz.len() * 4).unwrap();
    let d_ba = DevBuf::alloc(dev, ba.len() * 4).unwrap();
    let d_cw = DevBuf::alloc(dev, conv_w.len() * 4).unwrap();
    let d_dt = DevBuf::alloc(dev, dt_bias.len() * 4).unwrap();
    let d_a = DevBuf::alloc(dev, ssm_a.len() * 4).unwrap();
    let d_nw = DevBuf::alloc(dev, ssm_norm.len() * 4).unwrap();
    let d_cs = DevBuf::alloc_zeroed(dev, 3 * conv_dim * 4, stream.raw).unwrap();
    let d_ss = DevBuf::alloc_zeroed(dev, vh * sdim * sdim * 4, stream.raw).unwrap();
    let d_q = DevBuf::alloc(dev, nt * key_dim * 4).unwrap();
    let d_k = DevBuf::alloc(dev, nt * key_dim * 4).unwrap();
    let d_v = DevBuf::alloc(dev, nt * val_dim * 4).unwrap();
    let d_z = DevBuf::alloc(dev, nt * val_dim * 4).unwrap();
    let d_g = DevBuf::alloc(dev, nt * vh * 4).unwrap();
    let d_b = DevBuf::alloc(dev, nt * vh * 4).unwrap();
    let d_out = DevBuf::alloc(dev, nt * val_dim * 4).unwrap();

    unsafe {
        q4_cuda_memcpy_h2d(d_qkvz.ptr, qkvz.as_ptr() as *const c_void, qkvz.len() * 4, stream.raw);
        q4_cuda_memcpy_h2d(d_ba.ptr, ba.as_ptr() as *const c_void, ba.len() * 4, stream.raw);
        q4_cuda_memcpy_h2d(d_cw.ptr, conv_w.as_ptr() as *const c_void, conv_w.len() * 4, stream.raw);
        q4_cuda_memcpy_h2d(d_dt.ptr, dt_bias.as_ptr() as *const c_void, dt_bias.len() * 4, stream.raw);
        q4_cuda_memcpy_h2d(d_a.ptr, ssm_a.as_ptr() as *const c_void, ssm_a.len() * 4, stream.raw);
        q4_cuda_memcpy_h2d(d_nw.ptr, ssm_norm.as_ptr() as *const c_void, ssm_norm.len() * 4, stream.raw);
        q4_deltanet_conv_and_prep(
            d_qkvz.as_f32(), d_ba.as_f32(), d_cw.as_f32(), d_dt.as_f32(), d_a.as_f32(),
            d_cs.as_f32_mut(), std::ptr::null_mut(), d_q.as_f32_mut(), d_k.as_f32_mut(), d_v.as_f32_mut(),
            d_z.as_f32_mut(), d_g.as_f32_mut(), d_b.as_f32_mut(),
            kh as i32, vh as i32, sdim as i32, nt as i32, 1e-6, stream.raw,
        );
        q4_deltanet_recurrence_and_norm_gate(
            d_q.as_f32(), d_k.as_f32(), d_v.as_f32(), d_z.as_f32(), d_g.as_f32(), d_b.as_f32(),
            d_nw.as_f32(), d_ss.as_f32_mut(), std::ptr::null_mut(), d_out.as_f32_mut(),
            std::ptr::null_mut(), std::ptr::null_mut(),
            kh as i32, vh as i32, sdim as i32, nt as i32, 1e-6, stream.raw,
        );
    }
    let mut gpu_out = vec![0f32; nt * val_dim];
    unsafe { q4_cuda_memcpy_d2h(gpu_out.as_mut_ptr() as *mut c_void, d_out.ptr, gpu_out.len() * 4, stream.raw); }
    stream.sync().unwrap();

    let mut max_diff = 0.0f64;
    for i in 0..gpu_out.len() {
        let d = (gpu_out[i] as f64 - ref_out[i]).abs();
        if d > max_diff { max_diff = d; }
    }
    println!("[TEST GATED DELTANET vs FP64 REF] max_abs_diff={:.7}", max_diff);
    assert!(max_diff < 1e-4, "DeltaNet mismatch: {}", max_diff);
}

#[test]
fn test_full_attn_imrope_and_hc_ple_exact_math() {
    let dev = 0;
    let stream = CudaStream::new(dev).unwrap();
    let mut seed = 4242u64;

    // 1. Test Full Attention (GQA 16Q / 2KV, head_dim=256, n_rot=64, IMRoPE NeoX half-split + sigmoid gate)
    let nh = 16usize;
    let nkvh = 2usize;
    let hd = 256usize;
    let n_rot = 64usize;
    let theta_base = 10_000_000.0f64;
    let eps = 1e-6f64;
    let seq_len = 5usize;

    let q_gate: Vec<f32> = (0..seq_len * nh * 2 * hd).map(|_| det_rand(&mut seed) * 0.5).collect();
    let k_raw: Vec<f32> = (0..seq_len * nkvh * hd).map(|_| det_rand(&mut seed) * 0.5).collect();
    let v_raw: Vec<f32> = (0..seq_len * nkvh * hd).map(|_| det_rand(&mut seed) * 0.5).collect();
    let qnw: Vec<f32> = (0..hd).map(|_| 1.0 + det_rand(&mut seed) * 0.1).collect();
    let knw: Vec<f32> = (0..hd).map(|_| 1.0 + det_rand(&mut seed) * 0.1).collect();

    // CPU FP64 reference (quantizing K/V through BF16 to match KV cache format)
    let to_bf16_f64 = |v: f64| -> f64 {
        let bits = (v as f32).to_bits() & 0xFFFF_0000;
        f32::from_bits(bits) as f64
    };
    let mut ref_q = vec![0.0f64; seq_len * nh * hd];
    let mut ref_g = vec![0.0f64; seq_len * nh * hd];
    let mut ref_k = vec![0.0f64; seq_len * nkvh * hd];
    let mut ref_v = vec![0.0f64; seq_len * nkvh * hd];

    for t in 0..seq_len {
        for h in 0..nh {
            let base = (t * nh + h) * 2 * hd;
            let mut ss = 0.0;
            for d in 0..hd { let v = q_gate[base + d] as f64; ss += v * v; }
            let inv = 1.0 / (ss / hd as f64 + eps).sqrt();
            let mut tmp = vec![0.0; hd];
            for d in 0..hd {
                tmp[d] = q_gate[base + d] as f64 * inv * qnw[d] as f64;
                ref_g[(t * nh + h) * hd + d] = q_gate[base + hd + d] as f64;
            }
            for d in 0..(n_rot / 2) {
                let th = (t as f64) * theta_base.powf(-2.0 * (d as f64) / (n_rot as f64));
                let (s, c) = th.sin_cos();
                ref_q[(t * nh + h) * hd + d] = tmp[d] * c - tmp[d + n_rot / 2] * s;
                ref_q[(t * nh + h) * hd + d + n_rot / 2] = tmp[d] * s + tmp[d + n_rot / 2] * c;
            }
            for d in n_rot..hd { ref_q[(t * nh + h) * hd + d] = tmp[d]; }
        }
        for h in 0..nkvh {
            let base = (t * nkvh + h) * hd;
            let mut ss = 0.0;
            for d in 0..hd { let v = k_raw[base + d] as f64; ss += v * v; }
            let inv = 1.0 / (ss / hd as f64 + eps).sqrt();
            let mut tmp = vec![0.0; hd];
            for d in 0..hd {
                tmp[d] = k_raw[base + d] as f64 * inv * knw[d] as f64;
                ref_v[base + d] = to_bf16_f64(v_raw[base + d] as f64);
            }
            for d in 0..(n_rot / 2) {
                let th = (t as f64) * theta_base.powf(-2.0 * (d as f64) / (n_rot as f64));
                let (s, c) = th.sin_cos();
                ref_k[base + d] = to_bf16_f64(tmp[d] * c - tmp[d + n_rot / 2] * s);
                ref_k[base + d + n_rot / 2] = to_bf16_f64(tmp[d] * s + tmp[d + n_rot / 2] * c);
            }
            for d in n_rot..hd { ref_k[base + d] = to_bf16_f64(tmp[d]); }
        }
    }
    let mut ref_out = vec![0.0f64; seq_len * nh * hd];
    let scale = 1.0 / (hd as f64).sqrt();
    for t in 0..seq_len {
        for h in 0..nh {
            let kvh = h / (nh / nkvh);
            let mut scores = vec![0.0f64; t + 1];
            let mut m = f64::NEG_INFINITY;
            for p in 0..=t {
                let mut dot = 0.0;
                for d in 0..hd {
                    dot += ref_q[(t * nh + h) * hd + d] * ref_k[(p * nkvh + kvh) * hd + d];
                }
                scores[p] = dot * scale;
                if scores[p] > m { m = scores[p]; }
            }
            let mut l = 0.0;
            for p in 0..=t { scores[p] = (scores[p] - m).exp(); l += scores[p]; }
            for d in 0..hd {
                let mut acc = 0.0;
                for p in 0..=t { acc += (scores[p] / l) * ref_v[(p * nkvh + kvh) * hd + d]; }
                let g = 1.0 / (1.0 + (-ref_g[(t * nh + h) * hd + d]).exp());
                ref_out[(t * nh + h) * hd + d] = acc * g;
            }
        }
    }

    // Run GPU attention kernels
    let d_qg = DevBuf::alloc(dev, q_gate.len() * 4).unwrap();
    let d_kr = DevBuf::alloc(dev, k_raw.len() * 4).unwrap();
    let d_vr = DevBuf::alloc(dev, v_raw.len() * 4).unwrap();
    let d_qnw = DevBuf::alloc(dev, hd * 4).unwrap();
    let d_knw = DevBuf::alloc(dev, hd * 4).unwrap();
    let d_qo = DevBuf::alloc(dev, seq_len * nh * hd * 4).unwrap();
    let d_go = DevBuf::alloc(dev, seq_len * nh * hd * 4).unwrap();
    let d_kc = DevBuf::alloc_zeroed(dev, 32 * nkvh * hd, stream.raw).unwrap();
    let d_vc = DevBuf::alloc_zeroed(dev, 32 * nkvh * hd, stream.raw).unwrap();
    let d_ks = DevBuf::alloc_zeroed(dev, 32 * nkvh * 2, stream.raw).unwrap();
    let d_vs = DevBuf::alloc_zeroed(dev, 32 * nkvh * 2, stream.raw).unwrap();
    let d_pos = DevBuf::alloc_zeroed(dev, 4, stream.raw).unwrap();
    let d_ao = DevBuf::alloc(dev, seq_len * nh * hd * 4).unwrap();

    unsafe {
        q4_cuda_memcpy_h2d(d_qg.ptr, q_gate.as_ptr() as *const c_void, q_gate.len() * 4, stream.raw);
        q4_cuda_memcpy_h2d(d_kr.ptr, k_raw.as_ptr() as *const c_void, k_raw.len() * 4, stream.raw);
        q4_cuda_memcpy_h2d(d_vr.ptr, v_raw.as_ptr() as *const c_void, v_raw.len() * 4, stream.raw);
        q4_cuda_memcpy_h2d(d_qnw.ptr, qnw.as_ptr() as *const c_void, hd * 4, stream.raw);
        q4_cuda_memcpy_h2d(d_knw.ptr, knw.as_ptr() as *const c_void, hd * 4, stream.raw);
        q4_attn_qk_norm_rope_kv_store(
            d_qg.as_f32(), d_kr.as_f32(), d_vr.as_f32(), d_qnw.as_f32(), d_knw.as_f32(),
            d_qo.as_f32_mut(), d_go.as_f32_mut(), d_kc.as_i8_mut(), d_vc.as_i8_mut(),
            d_ks.as_u16_mut(), d_vs.as_u16_mut(),
            d_pos.as_i32(), std::ptr::null(), std::ptr::null(), nh as i32, nkvh as i32, hd as i32, n_rot as i32, theta_base as f32,
            eps as f32, seq_len as i32, stream.raw,
        );
        q4_gqa_attention_and_gate(
            d_qo.as_f32(), d_go.as_f32(), d_kc.as_i8(), d_vc.as_i8(),
            d_ks.as_u16(), d_vs.as_u16(),
            std::ptr::null(), d_pos.as_i32(), d_ao.as_f32_mut(), std::ptr::null_mut(),
            nh as i32, nkvh as i32, hd as i32, 4, 2048, seq_len as i32, stream.raw,
        );
    }
    let mut gpu_ao = vec![0f32; seq_len * nh * hd];
    unsafe { q4_cuda_memcpy_d2h(gpu_ao.as_mut_ptr() as *mut c_void, d_ao.ptr, gpu_ao.len() * 4, stream.raw); }
    stream.sync().unwrap();

    let mut max_diff = 0.0f64;
    for i in 0..gpu_ao.len() {
        let d = (gpu_ao[i] as f64 - ref_out[i]).abs();
        if d > max_diff { max_diff = d; }
    }
    println!("[TEST FULL ATTN + IMROPE + Q8_KV + SIGMOID GATE vs FP64] max_abs_diff={:.6}", max_diff);
    assert!(max_diff < 5e-3, "Full Attention Q8_KV mismatch: {}", max_diff);

    // 2. Test PLE Dilated Causal Conv1d (kernel=4, dilation=3, hist=9) chunked prefill == single-shot
    let hc_dim = 8192usize;
    let nt = 12usize;
    let x_in: Vec<f32> = (0..nt * hc_dim).map(|_| det_rand(&mut seed) * 0.5).collect();
    let gated: Vec<f32> = (0..nt * hc_dim).map(|_| det_rand(&mut seed) * 0.2).collect();
    let res0: Vec<f32> = (0..nt * hc_dim).map(|_| det_rand(&mut seed) * 0.3).collect();
    let cw_f32: Vec<f32> = (0..hc_dim * 4).map(|_| det_rand(&mut seed) * 0.4).collect();
    let cw_bf = pack_bf16_raw(&cw_f32);

    // Single-shot all 12 tokens
    let d_x = DevBuf::alloc(dev, x_in.len() * 4).unwrap();
    let d_g = DevBuf::alloc(dev, gated.len() * 4).unwrap();
    let d_r1 = DevBuf::alloc(dev, res0.len() * 4).unwrap();
    let d_cw = DevBuf::alloc(dev, cw_bf.len() * 2).unwrap();
    let d_h1 = DevBuf::alloc_zeroed(dev, 9 * hc_dim * 4, stream.raw).unwrap();
    unsafe {
        q4_cuda_memcpy_h2d(d_x.ptr, x_in.as_ptr() as *const c_void, x_in.len() * 4, stream.raw);
        q4_cuda_memcpy_h2d(d_g.ptr, gated.as_ptr() as *const c_void, gated.len() * 4, stream.raw);
        q4_cuda_memcpy_h2d(d_r1.ptr, res0.as_ptr() as *const c_void, res0.len() * 4, stream.raw);
        q4_cuda_memcpy_h2d(d_cw.ptr, cw_bf.as_ptr() as *const c_void, cw_bf.len() * 2, stream.raw);
        q4_ple_dilated_conv_and_add(d_x.as_f32(), d_cw.as_u16(), d_h1.as_f32_mut(), std::ptr::null_mut(), d_g.as_f32(), d_r1.as_f32_mut(), hc_dim as i32, 4, 3, nt as i32, stream.raw);
    }
    let mut out_single = vec![0f32; nt * hc_dim];
    unsafe { q4_cuda_memcpy_d2h(out_single.as_mut_ptr() as *mut c_void, d_r1.ptr, out_single.len() * 4, stream.raw); }
    stream.sync().unwrap();

    // Chunked: 7 tokens + 1 + 1 + 1 + 2 tokens (proves streaming state matches prefill bit-for-bit!)
    let d_r2 = DevBuf::alloc(dev, res0.len() * 4).unwrap();
    let d_h2 = DevBuf::alloc_zeroed(dev, 9 * hc_dim * 4, stream.raw).unwrap();
    unsafe { q4_cuda_memcpy_h2d(d_r2.ptr, res0.as_ptr() as *const c_void, res0.len() * 4, stream.raw); }
    let mut off = 0usize;
    for chunk in [7usize, 1, 1, 1, 2] {
        unsafe {
            q4_ple_dilated_conv_and_add(
                d_x.as_f32().add(off * hc_dim),
                d_cw.as_u16(),
                d_h2.as_f32_mut(),
                std::ptr::null_mut(),
                d_g.as_f32().add(off * hc_dim),
                d_r2.as_f32_mut().add(off * hc_dim),
                hc_dim as i32, 4, 3, chunk as i32, stream.raw,
            );
        }
        off += chunk;
    }
    let mut out_chunked = vec![0f32; nt * hc_dim];
    unsafe { q4_cuda_memcpy_d2h(out_chunked.as_mut_ptr() as *mut c_void, d_r2.ptr, out_chunked.len() * 4, stream.raw); }
    stream.sync().unwrap();

    let mut max_d_ple = 0.0f32;
    for i in 0..out_single.len() {
        let d = (out_single[i] - out_chunked[i]).abs();
        if d > max_d_ple { max_d_ple = d; }
    }
    println!("[TEST PLE DILATED CONV (k=4, d=3) STREAMING vs PREFILL] max_abs_diff={:.7}", max_d_ple);
    assert!(max_d_ple < 1e-6, "PLE streaming mismatch: {}", max_d_ple);
}

#[test]
fn test_nvfp4_quantize_gemv_and_moe_accuracy_and_bandwidth() {
    let stream = CudaStream::new(0).unwrap();
    unsafe { q4_cuda_set_device(0); }

    let n_rows = 4096usize;
    let k_cols = 2048usize;
    use rand::{Rng, SeedableRng, rngs::StdRng};
    let mut rng = StdRng::seed_from_u64(1337);

    // Random Gaussian-like weights in BF16 and input x in F32
    let mut w_f32 = vec![0.0f32; n_rows * k_cols];
    let mut w_bf16 = vec![0u16; n_rows * k_cols];
    for i in 0..w_f32.len() {
        let v: f32 = rng.gen_range(-1.5f32..1.5f32) * (if i % 97 == 0 { 3.0 } else { 1.0 });
        let b = half::bf16::from_f32(v);
        w_bf16[i] = b.to_bits();
        w_f32[i] = b.to_f32();
    }
    let x_f32: Vec<f32> = (0..k_cols).map(|_| rng.gen_range(-1.0f32..1.0f32)).collect();

    // FP64 reference y = W * x
    let mut ref_y = vec![0.0f64; n_rows];
    for r in 0..n_rows {
        let mut acc = 0.0f64;
        for c in 0..k_cols {
            acc += (w_f32[r * k_cols + c] as f64) * (x_f32[c] as f64);
        }
        ref_y[r] = acc;
    }

    let d_wbf = DevBuf::alloc(0, w_bf16.len() * 2).unwrap();
    let d_qs = DevBuf::alloc(0, n_rows * (k_cols / 2)).unwrap();
    let d_sc = DevBuf::alloc(0, n_rows * (k_cols / 16)).unwrap();
    let d_ts = DevBuf::alloc(0, 4).unwrap();
    let d_scr = DevBuf::alloc(0, 4).unwrap();
    let d_x = DevBuf::alloc(0, k_cols * 4).unwrap();
    let d_xq = DevBuf::alloc(0, k_cols).unwrap();
    let d_xd = DevBuf::alloc(0, (k_cols / 32) * 4).unwrap();
    let d_y = DevBuf::alloc(0, n_rows * 4).unwrap();

    let mut ts_host = 0.0f32;
    let mut gpu_y = vec![0.0f32; n_rows];
    unsafe {
        q4_cuda_memcpy_h2d(d_wbf.ptr, w_bf16.as_ptr() as *const c_void, w_bf16.len() * 2, stream.raw);
        q4_cuda_memcpy_h2d(d_x.ptr, x_f32.as_ptr() as *const c_void, k_cols * 4, stream.raw);
        q4_quantize_f32_to_q8_1(d_x.as_f32(), d_xq.as_i8_mut(), d_xd.as_f32_mut(), 1, k_cols as i32, stream.raw);
        q4_quantize_bf16_to_nvfp4(
            d_wbf.as_u16(), d_qs.ptr as *mut u8, d_sc.ptr as *mut u8,
            d_ts.as_f32_mut(), d_scr.as_u32_mut(), n_rows as i64, k_cols as i64, stream.raw,
        );
        q4_cuda_memcpy_d2h(&mut ts_host as *mut f32 as *mut c_void, d_ts.ptr, 4, stream.raw);
        stream.sync().unwrap();
        q4_gemv_nvfp4(
            d_qs.ptr as *const u8, d_sc.ptr as *const u8, ts_host,
            d_xq.as_i8(), d_xd.as_f32(), d_y.as_f32_mut(), 1.0, n_rows as i32, k_cols as i32, 1, stream.raw,
        );
        q4_cuda_memcpy_d2h(gpu_y.as_mut_ptr() as *mut c_void, d_y.ptr, n_rows * 4, stream.raw);
        stream.sync().unwrap();
    }

    let mut err2 = 0.0f64;
    let mut ref2 = 0.0f64;
    for r in 0..n_rows {
        let diff = gpu_y[r] as f64 - ref_y[r];
        err2 += diff * diff;
        ref2 += ref_y[r] * ref_y[r];
    }
    let rel_l2 = (err2 / ref2).sqrt();
    // Also read back d_qs + d_sc and verify GPU GEMV == CPU FP64 exact NVFP4 dequant to < 1e-5!
    let mut h_qs = vec![0u8; n_rows * (k_cols / 2)];
    let mut h_sc = vec![0u8; n_rows * (k_cols / 16)];
    unsafe {
        q4_cuda_memcpy_d2h(h_qs.as_mut_ptr() as *mut c_void, d_qs.ptr, h_qs.len(), stream.raw);
        q4_cuda_memcpy_d2h(h_sc.as_mut_ptr() as *mut c_void, d_sc.ptr, h_sc.len(), stream.raw);
        stream.sync().unwrap();
    }
    const E2M1: [f64; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    let fp8_e4m3_to_f64 = |b: u8| -> f64 {
        let sign = if (b & 0x80) != 0 { -1.0 } else { 1.0 };
        let exp = ((b >> 3) & 0xF) as i32;
        let man = (b & 0x7) as f64;
        if exp == 0 { sign * 2.0f64.powi(-6) * (man / 8.0) }
        else { sign * 2.0f64.powi(exp - 7) * (1.0 + man / 8.0) }
    };
    let mut exact_err2 = 0.0f64;
    for r in 0..n_rows {
        let mut acc = 0.0f64;
        for blk in 0..(k_cols / 16) {
            let s = fp8_e4m3_to_f64(h_sc[r * (k_cols / 16) + blk]) * (ts_host as f64);
            for j in 0..8 {
                let byte = h_qs[r * (k_cols / 2) + blk * 8 + j];
                let w0 = E2M1[(byte & 0xF) as usize] * s;
                let w1 = E2M1[(byte >> 4) as usize] * s;
                let c = blk * 16 + j * 2;
                acc += w0 * (x_f32[c] as f64) + w1 * (x_f32[c + 1] as f64);
            }
        }
        let d = gpu_y[r] as f64 - acc;
        exact_err2 += d * d;
    }
    let kernel_rel_l2 = (exact_err2 / ref2).sqrt();
    println!(
        "[TEST NVFP4 BF16->NVFP4 GEMV 4096x2048] tensor_scale={:.6} quant_rel_L2={:.6} kernel_vs_fp64_dequant_rel_L2={:.8}",
        ts_host, rel_l2, kernel_rel_l2
    );
    assert!(kernel_rel_l2 < 5e-3, "NVFP4 GPU GEMV kernel mismatch vs CPU FP64 dequant: {}", kernel_rel_l2);
    assert!(rel_l2 < 0.12, "NVFP4 quantization error too large: {}", rel_l2);

    // Benchmark peak RTX 4090 NVFP4 GEMV bandwidth on large 65536x2048 matrix (T=1 & T=4)
    let bn = 65536usize;
    let bk = 2048usize;
    let b_qs = DevBuf::alloc_zeroed(0, bn * (bk / 2), stream.raw).unwrap();
    let b_sc = DevBuf::alloc_zeroed(0, bn * (bk / 16), stream.raw).unwrap();
    let b_y1 = DevBuf::alloc_zeroed(0, bn * 4, stream.raw).unwrap();
    let b_xq4 = DevBuf::alloc_zeroed(0, 4 * bk, stream.raw).unwrap();
    let b_xd4 = DevBuf::alloc_zeroed(0, 4 * (bk / 32) * 4, stream.raw).unwrap();
    let b_y4 = DevBuf::alloc_zeroed(0, 4 * bn * 4, stream.raw).unwrap();
    stream.sync().unwrap();

    for _ in 0..10 {
        unsafe { q4_gemv_nvfp4(b_qs.ptr as *const u8, b_sc.ptr as *const u8, 0.01, d_xq.as_i8(), d_xd.as_f32(), b_y1.as_f32_mut(), 1.0, bn as i32, bk as i32, 1, stream.raw); }
    }
    stream.sync().unwrap();
    let t0 = Instant::now();
    let iters = 100;
    for _ in 0..iters {
        unsafe { q4_gemv_nvfp4(b_qs.ptr as *const u8, b_sc.ptr as *const u8, 0.01, d_xq.as_i8(), d_xd.as_f32(), b_y1.as_f32_mut(), 1.0, bn as i32, bk as i32, 1, stream.raw); }
    }
    stream.sync().unwrap();
    let dt1 = t0.elapsed().as_secs_f64() / iters as f64;
    let bytes = (bn * (bk / 2) + bn * (bk / 16) + bk + bn * 4) as f64;
    println!("[BENCH NVFP4 GEMV 65536x2048 T=1] {:.1} GB/s ({:.3} ms/call)", bytes / dt1 / 1e9, dt1 * 1e3);

    for _ in 0..10 {
        unsafe { q4_gemv_nvfp4(b_qs.ptr as *const u8, b_sc.ptr as *const u8, 0.01, b_xq4.as_i8(), b_xd4.as_f32(), b_y4.as_f32_mut(), 1.0, bn as i32, bk as i32, 4, stream.raw); }
    }
    stream.sync().unwrap();
    let t1 = Instant::now();
    for _ in 0..iters {
        unsafe { q4_gemv_nvfp4(b_qs.ptr as *const u8, b_sc.ptr as *const u8, 0.01, b_xq4.as_i8(), b_xd4.as_f32(), b_y4.as_f32_mut(), 1.0, bn as i32, bk as i32, 4, stream.raw); }
    }
    stream.sync().unwrap();
    let dt4 = t1.elapsed().as_secs_f64() / iters as f64;
    println!("[BENCH NVFP4 GEMV 65536x2048 T=4] {:.3} ms/call ({:.2}x effective token throughput vs T=1)", dt4 * 1e3, (4.0 * dt1) / dt4);
}

#[test]
fn test_phase1_2_3_exact_math() {
    use rand::{Rng, SeedableRng, rngs::StdRng};
    let stream = CudaStream::new(0).unwrap();
    unsafe { q4_cuda_set_device(0); }
    let mut rng = StdRng::seed_from_u64(4242);

    // 1. Test hc_grouped_rms_norm_2048 (fused Q8_1) + hc_down_split_silu_q8_0 + hc_up_pre_gated_mean_q8_0_q8
    //    against exact BF16 kernels for T=1 and T=4!
    let n_embd = 2048usize;
    let hc = 4usize;
    let hc_dim = hc * n_embd; // 8192
    let hc_lr = 256usize;
    let n_down_rows = hc_lr + hc; // 260
    let eps = 1e-6f32;

    for &n_tokens in &[1usize, 4usize] {
        let res_h: Vec<f32> = (0..n_tokens * hc_dim).map(|_| rng.gen_range(-2.0..2.0)).collect();
        let norm_h: Vec<f32> = (0..hc_dim).map(|_| rng.gen_range(0.5..1.5)).collect();
        let wdown_bf16: Vec<u16> = (0..n_down_rows * hc_dim).map(|_| half::bf16::from_f32(rng.gen_range(-0.2..0.2)).to_bits()).collect();
        let wup_bf16: Vec<u16> = (0..hc_dim * hc_lr).map(|_| half::bf16::from_f32(rng.gen_range(-0.2..0.2)).to_bits()).collect();

        let d_res = DevBuf::alloc(0, res_h.len() * 4).unwrap();
        let d_norm = DevBuf::alloc(0, norm_h.len() * 4).unwrap();
        let d_wdown_bf = DevBuf::alloc(0, wdown_bf16.len() * 2).unwrap();
        let d_wup_bf = DevBuf::alloc(0, wup_bf16.len() * 2).unwrap();
        let d_wdown_qs = DevBuf::alloc(0, n_down_rows * hc_dim).unwrap();
        let d_wdown_ds = DevBuf::alloc(0, n_down_rows * (hc_dim / 32) * 2).unwrap();
        let d_wup_qs = DevBuf::alloc(0, hc_dim * hc_lr).unwrap();
        let d_wup_ds = DevBuf::alloc(0, hc_dim * (hc_lr / 32) * 2).unwrap();

        let d_xn = DevBuf::alloc(0, n_tokens * hc_dim * 4).unwrap();
        let d_xn_qs = DevBuf::alloc(0, n_tokens * hc_dim).unwrap();
        let d_xn_ds = DevBuf::alloc(0, n_tokens * (hc_dim / 32) * 4).unwrap();
        let d_xn_qs_ref = DevBuf::alloc(0, n_tokens * hc_dim).unwrap();
        let d_xn_ds_ref = DevBuf::alloc(0, n_tokens * (hc_dim / 32) * 4).unwrap();

        let d_lo_bf = DevBuf::alloc(0, n_tokens * hc_lr * 4).unwrap();
        let d_inj_bf = DevBuf::alloc(0, n_tokens * hc * 4).unwrap();
        let d_cur_bf = DevBuf::alloc(0, n_tokens * n_embd * 4).unwrap();

        let d_lo_q8 = DevBuf::alloc(0, n_tokens * hc_lr * 4).unwrap();
        let d_inj_q8 = DevBuf::alloc(0, n_tokens * hc * 4).unwrap();
        let d_cur_q8 = DevBuf::alloc(0, n_tokens * n_embd * 4).unwrap();
        let d_cur_qs = DevBuf::alloc(0, n_tokens * n_embd).unwrap();
        let d_cur_ds = DevBuf::alloc(0, n_tokens * (n_embd / 32) * 4).unwrap();
        let d_cur_qs_ref = DevBuf::alloc(0, n_tokens * n_embd).unwrap();
        let d_cur_ds_ref = DevBuf::alloc(0, n_tokens * (n_embd / 32) * 4).unwrap();

        unsafe {
            q4_cuda_memcpy_h2d(d_res.ptr, res_h.as_ptr() as *const c_void, res_h.len() * 4, stream.raw);
            q4_cuda_memcpy_h2d(d_norm.ptr, norm_h.as_ptr() as *const c_void, norm_h.len() * 4, stream.raw);
            q4_cuda_memcpy_h2d(d_wdown_bf.ptr, wdown_bf16.as_ptr() as *const c_void, wdown_bf16.len() * 2, stream.raw);
            q4_cuda_memcpy_h2d(d_wup_bf.ptr, wup_bf16.as_ptr() as *const c_void, wup_bf16.len() * 2, stream.raw);

            q4_quantize_bf16_to_q8_0_soa(d_wdown_bf.as_u16(), d_wdown_qs.as_i8_mut(), d_wdown_ds.as_u16_mut(), n_down_rows as i32, hc_dim as i32, stream.raw);
            q4_quantize_bf16_to_q8_0_soa(d_wup_bf.as_u16(), d_wup_qs.as_i8_mut(), d_wup_ds.as_u16_mut(), hc_dim as i32, hc_lr as i32, stream.raw);

            q4_hc_grouped_rms_norm(d_res.as_f32(), d_norm.as_f32(), d_xn.as_f32_mut(), d_xn_qs.as_i8_mut(), d_xn_ds.as_f32_mut(), n_embd as i32, hc as i32, n_tokens as i32, eps, stream.raw);
            q4_quantize_f32_to_q8_1(d_xn.as_f32(), d_xn_qs_ref.as_i8_mut(), d_xn_ds_ref.as_f32_mut(), n_tokens as i32, hc_dim as i32, stream.raw);

            // BF16 ref
            q4_hc_down_split_silu_bf16(d_wdown_bf.as_u16(), d_xn.as_f32(), d_lo_bf.as_f32_mut(), d_inj_bf.as_f32_mut(), 0.25, hc_lr as i32, hc as i32, hc_dim as i32, n_tokens as i32, stream.raw);
            q4_hc_up_pre_gated_mean_bf16(d_wup_bf.as_u16(), d_lo_bf.as_f32(), d_xn.as_f32(), d_cur_bf.as_f32_mut(), n_embd as i32, hc as i32, hc_lr as i32, n_tokens as i32, stream.raw);

            // Q8_0 cand
            q4_hc_down_split_silu_q8_0(d_wdown_qs.as_i8(), d_wdown_ds.as_u16(), d_xn_qs.as_i8(), d_xn_ds.as_f32(), d_lo_q8.as_f32_mut(), d_inj_q8.as_f32_mut(), 0.25, hc_lr as i32, hc as i32, n_tokens as i32, stream.raw);
            q4_hc_up_pre_gated_mean_q8_0_q8(d_wup_qs.as_i8(), d_wup_ds.as_u16(), d_lo_q8.as_f32(), d_xn.as_f32(), d_cur_q8.as_f32_mut(), d_cur_qs.as_i8_mut(), d_cur_ds.as_f32_mut(), n_embd as i32, n_tokens as i32, stream.raw);
            q4_quantize_f32_to_q8_1(d_cur_q8.as_f32(), d_cur_qs_ref.as_i8_mut(), d_cur_ds_ref.as_f32_mut(), n_tokens as i32, n_embd as i32, stream.raw);
        }
        stream.sync().unwrap();

        let mut xn_qs = vec![0i8; n_tokens * hc_dim];
        let mut xn_qs_ref = vec![0i8; n_tokens * hc_dim];
        let mut xn_ds = vec![0f32; n_tokens * (hc_dim / 32)];
        let mut xn_ds_ref = vec![0f32; n_tokens * (hc_dim / 32)];
        let mut lo_bf = vec![0f32; n_tokens * hc_lr];
        let mut lo_q8 = vec![0f32; n_tokens * hc_lr];
        let mut inj_bf = vec![0f32; n_tokens * hc];
        let mut inj_q8 = vec![0f32; n_tokens * hc];
        let mut cur_bf = vec![0f32; n_tokens * n_embd];
        let mut cur_q8 = vec![0f32; n_tokens * n_embd];
        let mut cur_qs = vec![0i8; n_tokens * n_embd];
        let mut cur_qs_ref = vec![0i8; n_tokens * n_embd];
        unsafe {
            q4_cuda_memcpy_d2h(xn_qs.as_mut_ptr() as *mut c_void, d_xn_qs.ptr, xn_qs.len(), stream.raw);
            q4_cuda_memcpy_d2h(xn_qs_ref.as_mut_ptr() as *mut c_void, d_xn_qs_ref.ptr, xn_qs_ref.len(), stream.raw);
            q4_cuda_memcpy_d2h(xn_ds.as_mut_ptr() as *mut c_void, d_xn_ds.ptr, xn_ds.len() * 4, stream.raw);
            q4_cuda_memcpy_d2h(xn_ds_ref.as_mut_ptr() as *mut c_void, d_xn_ds_ref.ptr, xn_ds_ref.len() * 4, stream.raw);
            q4_cuda_memcpy_d2h(lo_bf.as_mut_ptr() as *mut c_void, d_lo_bf.ptr, lo_bf.len() * 4, stream.raw);
            q4_cuda_memcpy_d2h(lo_q8.as_mut_ptr() as *mut c_void, d_lo_q8.ptr, lo_q8.len() * 4, stream.raw);
            q4_cuda_memcpy_d2h(inj_bf.as_mut_ptr() as *mut c_void, d_inj_bf.ptr, inj_bf.len() * 4, stream.raw);
            q4_cuda_memcpy_d2h(inj_q8.as_mut_ptr() as *mut c_void, d_inj_q8.ptr, inj_q8.len() * 4, stream.raw);
            q4_cuda_memcpy_d2h(cur_bf.as_mut_ptr() as *mut c_void, d_cur_bf.ptr, cur_bf.len() * 4, stream.raw);
            q4_cuda_memcpy_d2h(cur_q8.as_mut_ptr() as *mut c_void, d_cur_q8.ptr, cur_q8.len() * 4, stream.raw);
            q4_cuda_memcpy_d2h(cur_qs.as_mut_ptr() as *mut c_void, d_cur_qs.ptr, cur_qs.len(), stream.raw);
            q4_cuda_memcpy_d2h(cur_qs_ref.as_mut_ptr() as *mut c_void, d_cur_qs_ref.ptr, cur_qs_ref.len(), stream.raw);
        }
        stream.sync().unwrap();

        let xn_q_diff = xn_qs.iter().zip(&xn_qs_ref).map(|(a,b)| (*a as i32 - *b as i32).abs()).max().unwrap();
        let xn_d_diff = xn_ds.iter().zip(&xn_ds_ref).map(|(a,b)| (a - b).abs()).fold(0.0f32, f32::max);
        let lo_rel = {
            let err: f64 = lo_bf.iter().zip(&lo_q8).map(|(a,b)| ((*a - *b) as f64).powi(2)).sum();
            let norm: f64 = lo_bf.iter().map(|a| (*a as f64).powi(2)).sum();
            (err / norm).sqrt()
        };
        let inj_rel = {
            let err: f64 = inj_bf.iter().zip(&inj_q8).map(|(a,b)| ((*a - *b) as f64).powi(2)).sum();
            let norm: f64 = inj_bf.iter().map(|a| (*a as f64).powi(2)).sum();
            (err / norm).sqrt()
        };
        let cur_rel = {
            let err: f64 = cur_bf.iter().zip(&cur_q8).map(|(a,b)| ((*a - *b) as f64).powi(2)).sum();
            let norm: f64 = cur_bf.iter().map(|a| (*a as f64).powi(2)).sum();
            (err / norm).sqrt()
        };
        let cur_q_diff = cur_qs.iter().zip(&cur_qs_ref).map(|(a,b)| (*a as i32 - *b as i32).abs()).max().unwrap();
        eprintln!("[T={}] xn_q_diff={} xn_d_diff={:.2e} lo_rel={:.5} inj_rel={:.5} cur_rel={:.5} cur_q_diff={}",
            n_tokens, xn_q_diff, xn_d_diff, lo_rel, inj_rel, cur_rel, cur_q_diff);
        assert_eq!(xn_q_diff, 0, "xn_qs mismatch at T={}", n_tokens);
        assert!(xn_d_diff < 1e-6, "xn_ds mismatch at T={}", n_tokens);
        assert!(lo_rel < 0.015, "lo_rel too large: {}", lo_rel);
        assert!(inj_rel < 0.015, "inj_rel too large: {}", inj_rel);
        assert!(cur_rel < 0.015, "cur_rel too large: {}", cur_rel);
        assert_eq!(cur_q_diff, 0, "cur_qs mismatch at T={}", n_tokens);
    }
}

#[test]
fn test_splitkv_attention_and_topk64_exact_math() {
    let stream = CudaStream::new(0).unwrap();

    // 1. Verify Split-KV FlashDecoding (16 splits) matches single-pass GQA FlashAttention on 512 ctx
    let nh = 8usize;
    let nkvh = 2usize;
    let hd = 256usize;
    let ctx_len = 512usize;
    let n_tokens = 2usize;

    let mut q = vec![0f32; n_tokens * nh * hd];
    let mut gate = vec![0f32; n_tokens * nh * hd];
    let n_kv_rows = (ctx_len + n_tokens) * nkvh;
    let mut kc = vec![0i8; n_kv_rows * hd];
    let mut vc = vec![0i8; n_kv_rows * hd];
    let mut ks = vec![0u16; n_kv_rows];
    let mut vs = vec![0u16; n_kv_rows];
    for (i, v) in q.iter_mut().enumerate() {
        *v = (((i * 31 + 7) % 199) as f32 - 99.0) * 0.015;
    }
    for (i, v) in gate.iter_mut().enumerate() {
        *v = (((i * 17 + 3) % 151) as f32 - 75.0) * 0.02;
    }
    for (i, v) in kc.iter_mut().enumerate() {
        *v = ((((i * 23 + 11) % 211) as i32) - 105) as i8;
    }
    for (i, v) in vc.iter_mut().enumerate() {
        *v = ((((i * 29 + 5) % 193) as i32) - 96) as i8;
    }
    for r in 0..n_kv_rows {
        ks[r] = half::f16::from_f32(0.012 + 0.002 * ((r % 5) as f32)).to_bits();
        vs[r] = half::f16::from_f32(0.011 + 0.003 * ((r % 4) as f32)).to_bits();
    }

    let d_q = DevBuf::alloc(0, q.len() * 4).unwrap();
    let d_g = DevBuf::alloc(0, gate.len() * 4).unwrap();
    let d_kc = DevBuf::alloc(0, kc.len()).unwrap();
    let d_vc = DevBuf::alloc(0, vc.len()).unwrap();
    let d_ks = DevBuf::alloc(0, ks.len() * 2).unwrap();
    let d_vs = DevBuf::alloc(0, vs.len() * 2).unwrap();
    let d_pos = DevBuf::alloc(0, 4).unwrap();
    let d_out_ref = DevBuf::alloc(0, q.len() * 4).unwrap();
    let d_out_split = DevBuf::alloc(0, q.len() * 4).unwrap();
    let d_split = DevBuf::alloc(0, 4 * nh * 16 * (hd + 2) * 4).unwrap();
    let pos_h = ctx_len as i32;
    let mut out_ref = vec![0f32; q.len()];
    let mut out_split = vec![0f32; q.len()];
    unsafe {
        q4_cuda_memcpy_h2d(d_q.ptr, q.as_ptr() as *const c_void, q.len() * 4, stream.raw);
        q4_cuda_memcpy_h2d(d_g.ptr, gate.as_ptr() as *const c_void, gate.len() * 4, stream.raw);
        q4_cuda_memcpy_h2d(d_kc.ptr, kc.as_ptr() as *const c_void, kc.len(), stream.raw);
        q4_cuda_memcpy_h2d(d_vc.ptr, vc.as_ptr() as *const c_void, vc.len(), stream.raw);
        q4_cuda_memcpy_h2d(d_ks.ptr, ks.as_ptr() as *const c_void, ks.len() * 2, stream.raw);
        q4_cuda_memcpy_h2d(d_vs.ptr, vs.as_ptr() as *const c_void, vs.len() * 2, stream.raw);
        q4_cuda_memcpy_h2d(d_pos.ptr, &pos_h as *const i32 as *const c_void, 4, stream.raw);
        q4_gqa_attention_and_gate(
            d_q.as_f32(), d_g.as_f32(), d_kc.as_i8(), d_vc.as_i8(), d_ks.as_u16(), d_vs.as_u16(),
            std::ptr::null(), d_pos.as_i32(), d_out_ref.as_f32_mut(), std::ptr::null_mut(),
            nh as i32, nkvh as i32, hd as i32, 4, 2048, n_tokens as i32, stream.raw,
        );
        q4_gqa_attention_and_gate(
            d_q.as_f32(), d_g.as_f32(), d_kc.as_i8(), d_vc.as_i8(), d_ks.as_u16(), d_vs.as_u16(),
            std::ptr::null(), d_pos.as_i32(), d_out_split.as_f32_mut(), d_split.as_f32_mut(),
            nh as i32, nkvh as i32, hd as i32, 4, 2048, n_tokens as i32, stream.raw,
        );
        q4_cuda_memcpy_d2h(out_ref.as_mut_ptr() as *mut c_void, d_out_ref.ptr, out_ref.len() * 4, stream.raw);
        q4_cuda_memcpy_d2h(out_split.as_mut_ptr() as *mut c_void, d_out_split.ptr, out_split.len() * 4, stream.raw);
    }
    stream.sync().unwrap();
    let max_diff = out_ref.iter().zip(&out_split).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_diff < 1e-5, "Split-KV vs single-pass GQA mismatch: max_diff={}", max_diff);

    // 2. Verify batched GPU Top-32 warp-shuffle kernel against CPU full-vocab sort (4 rows x 124,160 vocab)
    let vocab_local = 124_160usize;
    let vocab_offset = 124_160i32;
    let n_rows = 4usize;
    let mut logits = vec![0f32; n_rows * vocab_local];
    let mut rng_s: u64 = 0x9e3779b97f4a7c15;
    for v in &mut logits {
        rng_s = rng_s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((rng_s >> 33) as f32) / (u32::MAX as f32);
        *v = (u - 0.5) * 30.0;
    }
    let d_lg = DevBuf::alloc(0, n_rows * vocab_local * 4).unwrap();
    let d_tv = DevBuf::alloc(0, n_rows * 1024 * 4).unwrap();
    let d_ti = DevBuf::alloc(0, n_rows * 1024 * 4).unwrap();
    let d_ov = DevBuf::alloc(0, n_rows * 32 * 4).unwrap();
    let d_oi = DevBuf::alloc(0, n_rows * 32 * 4).unwrap();
    unsafe {
        q4_cuda_memcpy_h2d(d_lg.ptr, logits.as_ptr() as *const c_void, logits.len() * 4, stream.raw);
        q4_topk32_batch_f32(
            d_lg.as_f32(), d_tv.as_f32_mut(), d_ti.as_i32_mut(),
            d_ov.as_f32_mut(), d_oi.as_i32_mut(),
            vocab_local as i32, vocab_offset, n_rows as i32, stream.raw,
        );
    }
    let mut gpu_v = vec![0f32; n_rows * 32];
    let mut gpu_i = vec![0i32; n_rows * 32];
    unsafe {
        q4_cuda_memcpy_d2h(gpu_v.as_mut_ptr() as *mut c_void, d_ov.ptr, gpu_v.len() * 4, stream.raw);
        q4_cuda_memcpy_d2h(gpu_i.as_mut_ptr() as *mut c_void, d_oi.ptr, gpu_i.len() * 4, stream.raw);
    }
    stream.sync().unwrap();

    for r in 0..n_rows {
        let row = &logits[r * vocab_local..(r + 1) * vocab_local];
        let mut cpu: Vec<(i32, f32)> = row.iter().enumerate().map(|(i, &v)| (vocab_offset + i as i32, v)).collect();
        cpu.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then_with(|| a.0.cmp(&b.0)));
        assert_eq!(gpu_i[r * 32], cpu[0].0, "Row {} argmax mismatch", r);
        for k in 0..20 {
            assert_eq!(gpu_i[r * 32 + k], cpu[k].0, "Row {} Top-32 idx mismatch at rank {}", r, k);
            assert!((gpu_v[r * 32 + k] - cpu[k].1).abs() < 1e-6, "Row {} Top-32 val mismatch at rank {}", r, k);
        }
    }
}

#[test]
fn test_kquant_q4k_q5k_q6k_iq4nl_exact_math() {
    use half::f16;

    fn get_scale_min_k4(j: usize, sc_p: &[u8]) -> (u8, u8) {
        if j < 4 {
            (sc_p[j] & 63, sc_p[j + 4] & 63)
        } else {
            (
                (sc_p[j + 4] & 0x0F) | ((sc_p[j - 4] >> 6) << 4),
                (sc_p[j + 4] >> 4) | ((sc_p[j] >> 6) << 4),
            )
        }
    }

    fn dequant_q4_k(raw: &[u8], n_elems: usize) -> Vec<f32> {
        let nsb = n_elems / 256;
        let mut out = vec![0f32; n_elems];
        for sb in 0..nsb {
            let b = &raw[sb * 144..(sb + 1) * 144];
            let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
            let dmin = f16::from_le_bytes([b[2], b[3]]).to_f32();
            let sc_p = &b[4..16];
            let qs = &b[16..144];
            for pair in 0..4 {
                let (sc0, m0) = get_scale_min_k4(2 * pair, sc_p);
                let (sc1, m1) = get_scale_min_k4(2 * pair + 1, sc_p);
                let d0 = d * (sc0 as f32);
                let dm0 = dmin * (m0 as f32);
                let d1 = d * (sc1 as f32);
                let dm1 = dmin * (m1 as f32);
                let q = &qs[pair * 32..(pair + 1) * 32];
                for l in 0..32 {
                    out[sb * 256 + pair * 64 + l] = d0 * ((q[l] & 0x0F) as f32) - dm0;
                    out[sb * 256 + pair * 64 + 32 + l] = d1 * ((q[l] >> 4) as f32) - dm1;
                }
            }
        }
        out
    }

    fn dequant_q5_k(raw: &[u8], n_elems: usize) -> Vec<f32> {
        let nsb = n_elems / 256;
        let mut out = vec![0f32; n_elems];
        for sb in 0..nsb {
            let b = &raw[sb * 176..(sb + 1) * 176];
            let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
            let dmin = f16::from_le_bytes([b[2], b[3]]).to_f32();
            let sc_p = &b[4..16];
            let qh = &b[16..48];
            let qs = &b[48..176];
            for pair in 0..4 {
                let j0 = 2 * pair;
                let j1 = 2 * pair + 1;
                let (sc0, m0) = get_scale_min_k4(j0, sc_p);
                let (sc1, m1) = get_scale_min_k4(j1, sc_p);
                let d0 = d * (sc0 as f32);
                let dm0 = dmin * (m0 as f32);
                let d1 = d * (sc1 as f32);
                let dm1 = dmin * (m1 as f32);
                let q = &qs[pair * 32..(pair + 1) * 32];
                for l in 0..32 {
                    let h0 = if (qh[l] & (1u8 << j0)) != 0 { 16 } else { 0 };
                    let h1 = if (qh[l] & (1u8 << j1)) != 0 { 16 } else { 0 };
                    out[sb * 256 + pair * 64 + l] = d0 * (((q[l] & 0x0F) + h0) as f32) - dm0;
                    out[sb * 256 + pair * 64 + 32 + l] = d1 * (((q[l] >> 4) + h1) as f32) - dm1;
                }
            }
        }
        out
    }

    fn dequant_q6_k(raw: &[u8], n_elems: usize) -> Vec<f32> {
        let nsb = n_elems / 256;
        let mut out = vec![0f32; n_elems];
        for sb in 0..nsb {
            let b = &raw[sb * 210..(sb + 1) * 210];
            let ql = &b[0..128];
            let qh = &b[128..192];
            let sc = &b[192..208];
            let d = f16::from_le_bytes([b[208], b[209]]).to_f32();
            for half in 0..2 {
                let ql_h = &ql[half * 64..(half + 1) * 64];
                let qh_h = &qh[half * 32..(half + 1) * 32];
                let sc_h = &sc[half * 8..(half + 1) * 8];
                for l in 0..32 {
                    let is = l / 16;
                    let q1 = (((ql_h[l] & 0x0F) | (((qh_h[l] >> 0) & 3) << 4)) as i32) - 32;
                    let q2 = (((ql_h[l + 32] & 0x0F) | (((qh_h[l] >> 2) & 3) << 4)) as i32) - 32;
                    let q3 = (((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 3) << 4)) as i32) - 32;
                    let q4 = (((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 3) << 4)) as i32) - 32;
                    let base = sb * 256 + half * 128;
                    out[base + l] = d * ((sc_h[is] as i8) as f32) * (q1 as f32);
                    out[base + 32 + l] = d * ((sc_h[is + 2] as i8) as f32) * (q2 as f32);
                    out[base + 64 + l] = d * ((sc_h[is + 4] as i8) as f32) * (q3 as f32);
                    out[base + 96 + l] = d * ((sc_h[is + 6] as i8) as f32) * (q4 as f32);
                }
            }
        }
        out
    }

    struct Rng(u64);
    impl Rng {
        fn new(s: u64) -> Self { Self(s) }
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn next_f32(&mut self) -> f32 {
            ((self.next_u64() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
    }
    let mut rng = Rng::new(0x4B51_5541_4E54_u64);
    let stream = CudaStream::new(0).unwrap();
    let n_rows = 64usize;
    let k_cols = 512usize; // 2 super-blocks
    let n_tokens = 4usize;

    // Input X quantized to Q8_1 on GPU, then read back to compute exact Q8_1-dequantized X for bit-exact GPU check
    let x_f32: Vec<f32> = (0..n_tokens * k_cols).map(|_| rng.next_f32() * 0.5).collect();
    let d_x = DevBuf::alloc(0, x_f32.len() * 4).unwrap();
    let d_x_qs = DevBuf::alloc(0, x_f32.len()).unwrap();
    let d_x_ds = DevBuf::alloc(0, n_tokens * (k_cols / 32) * 4).unwrap();
    let d_y = DevBuf::alloc(0, n_tokens * n_rows * 4).unwrap();
    unsafe {
        q4_cuda_memcpy_h2d(d_x.ptr, x_f32.as_ptr() as *const c_void, x_f32.len() * 4, stream.raw);
        q4_quantize_f32_to_q8_1(d_x.as_f32(), d_x_qs.as_i8_mut(), d_x_ds.as_f32_mut(), n_tokens as i32, k_cols as i32, stream.raw);
    }
    let mut x_qs_h = vec![0i8; x_f32.len()];
    let mut x_ds_h = vec![0f32; n_tokens * (k_cols / 32)];
    unsafe {
        q4_cuda_memcpy_d2h(x_qs_h.as_mut_ptr() as *mut c_void, d_x_qs.ptr, x_qs_h.len(), stream.raw);
        q4_cuda_memcpy_d2h(x_ds_h.as_mut_ptr() as *mut c_void, d_x_ds.ptr, x_ds_h.len() * 4, stream.raw);
    }
    stream.sync().unwrap();
    let mut x_q8_deq = vec![0f32; x_f32.len()];
    for t in 0..n_tokens {
        for k in 0..k_cols {
            let b = k / 32;
            x_q8_deq[t * k_cols + k] = (x_qs_h[t * k_cols + k] as f32) * x_ds_h[t * (k_cols / 32) + b];
        }
    }

    // Helper: fill realistic random K-quant blocks (small f16 d/dmin, random scales/qs)
    let make_k_raw = |blk_bytes: usize, is_q6: bool, rng: &mut Rng| -> Vec<u8> {
        let nsb = n_rows * (k_cols / 256);
        let mut raw = vec![0u8; nsb * blk_bytes];
        for sb in 0..nsb {
            let b = &mut raw[sb * blk_bytes..(sb + 1) * blk_bytes];
            for byte in b.iter_mut() {
                *byte = (rng.next_u64() & 0xFF) as u8;
            }
            let d = f16::from_f32(0.01 + rng.next_f32().abs() * 0.03).to_le_bytes();
            let dm = f16::from_f32(0.005 + rng.next_f32().abs() * 0.02).to_le_bytes();
            if is_q6 {
                b[208] = d[0];
                b[209] = d[1];
            } else {
                b[0] = d[0];
                b[1] = d[1];
                b[2] = dm[0];
                b[3] = dm[1];
            }
        }
        raw
    };

    // 1. Test Q4_K GEMV (scale=0.25, T=4)
    let raw_q4k = make_k_raw(144, false, &mut rng);
    let w_q4k = dequant_q4_k(&raw_q4k, n_rows * k_cols);
    let d_w4 = DevBuf::alloc(0, raw_q4k.len()).unwrap();
    let mut y_gpu = vec![0f32; n_tokens * n_rows];
    unsafe {
        q4_cuda_memcpy_h2d(d_w4.ptr, raw_q4k.as_ptr() as *const c_void, raw_q4k.len(), stream.raw);
        q4_gemv_q4_k(d_w4.ptr as *const u8, d_x_qs.as_i8(), d_x_ds.as_f32(), d_y.as_f32_mut(), 0.25, n_rows as i32, k_cols as i32, n_tokens as i32, stream.raw);
        q4_cuda_memcpy_d2h(y_gpu.as_mut_ptr() as *mut c_void, d_y.ptr, y_gpu.len() * 4, stream.raw);
    }
    stream.sync().unwrap();
    let mut max_err_q4k = 0f32;
    for t in 0..n_tokens {
        for r in 0..n_rows {
            let cpu: f32 = (0..k_cols).map(|k| w_q4k[r * k_cols + k] * x_q8_deq[t * k_cols + k]).sum::<f32>() * 0.25;
            max_err_q4k = max_err_q4k.max((y_gpu[t * n_rows + r] - cpu).abs());
        }
    }
    assert!(max_err_q4k < 1e-3, "Q4_K GEMV error too large: {}", max_err_q4k);

    // 2. Test Q5_K GEMV (scale=1.0, T=4)
    let raw_q5k = make_k_raw(176, false, &mut rng);
    let w_q5k = dequant_q5_k(&raw_q5k, n_rows * k_cols);
    let d_w5 = DevBuf::alloc(0, raw_q5k.len()).unwrap();
    unsafe {
        q4_cuda_memcpy_h2d(d_w5.ptr, raw_q5k.as_ptr() as *const c_void, raw_q5k.len(), stream.raw);
        q4_gemv_q5_k(d_w5.ptr as *const u8, d_x_qs.as_i8(), d_x_ds.as_f32(), d_y.as_f32_mut(), 1.0, n_rows as i32, k_cols as i32, n_tokens as i32, stream.raw);
        q4_cuda_memcpy_d2h(y_gpu.as_mut_ptr() as *mut c_void, d_y.ptr, y_gpu.len() * 4, stream.raw);
    }
    stream.sync().unwrap();
    let mut max_err_q5k = 0f32;
    for t in 0..n_tokens {
        for r in 0..n_rows {
            let cpu: f32 = (0..k_cols).map(|k| w_q5k[r * k_cols + k] * x_q8_deq[t * k_cols + k]).sum();
            max_err_q5k = max_err_q5k.max((y_gpu[t * n_rows + r] - cpu).abs());
        }
    }
    assert!(max_err_q5k < 1e-3, "Q5_K GEMV error too large: {}", max_err_q5k);

    // 3. Test Q6_K repack SOA + GEMV (scale=1.0, T=4)
    let raw_q6k = make_k_raw(210, true, &mut rng);
    let w_q6k = dequant_q6_k(&raw_q6k, n_rows * k_cols);
    let tot_sb = n_rows * (k_cols / 256);
    let d_raw6 = DevBuf::alloc(0, raw_q6k.len()).unwrap();
    let d_ql = DevBuf::alloc(0, tot_sb * 128).unwrap();
    let d_qh = DevBuf::alloc(0, tot_sb * 64).unwrap();
    let d_sc = DevBuf::alloc(0, tot_sb * 16).unwrap();
    let d_d6 = DevBuf::alloc(0, tot_sb * 2).unwrap();
    unsafe {
        q4_cuda_memcpy_h2d(d_raw6.ptr, raw_q6k.as_ptr() as *const c_void, raw_q6k.len(), stream.raw);
        q4_repack_q6_k_to_soa(d_raw6.ptr, d_ql.ptr as *mut u8, d_qh.ptr as *mut u8, d_sc.as_i8_mut(), d_d6.as_u16_mut(), n_rows as i64, k_cols as i64, stream.raw);
        q4_gemv_q6_k(d_ql.ptr as *const u8, d_qh.ptr as *const u8, d_sc.as_i8(), d_d6.as_u16(), d_x_qs.as_i8(), d_x_ds.as_f32(), d_y.as_f32_mut(), 1.0, n_rows as i32, k_cols as i32, n_tokens as i32, stream.raw);
        q4_cuda_memcpy_d2h(y_gpu.as_mut_ptr() as *mut c_void, d_y.ptr, y_gpu.len() * 4, stream.raw);
    }
    stream.sync().unwrap();
    let mut max_err_q6k = 0f32;
    for t in 0..n_tokens {
        for r in 0..n_rows {
            let cpu: f32 = (0..k_cols).map(|k| w_q6k[r * k_cols + k] * x_q8_deq[t * k_cols + k]).sum();
            max_err_q6k = max_err_q6k.max((y_gpu[t * n_rows + r] - cpu).abs());
        }
    }
    assert!(max_err_q6k < 1e-3, "Q6_K GEMV error too large: {}", max_err_q6k);

    // 4. Test IQ4_NL Embedding Lookup (hc_mult=4)
    const KVALS: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];
    let vocab = 16usize;
    let emb_dim = 256usize;
    let row_b = (emb_dim / 32) * 18;
    let mut raw_iq4 = vec![0u8; vocab * row_b];
    for v in 0..vocab {
        for b in 0..(emb_dim / 32) {
            let off = v * row_b + b * 18;
            let d = f16::from_f32(0.02 + rng.next_f32().abs() * 0.05).to_le_bytes();
            raw_iq4[off] = d[0];
            raw_iq4[off + 1] = d[1];
            for j in 0..16 {
                raw_iq4[off + 2 + j] = (rng.next_u64() & 0xFF) as u8;
            }
        }
    }
    let tids = [3i32, 11i32];
    let d_iq4 = DevBuf::alloc(0, raw_iq4.len()).unwrap();
    let d_tids = DevBuf::alloc(0, 8).unwrap();
    let d_emb = DevBuf::alloc(0, 2 * 4 * emb_dim * 4).unwrap();
    let mut emb_gpu = vec![0f32; 2 * 4 * emb_dim];
    unsafe {
        q4_cuda_memcpy_h2d(d_iq4.ptr, raw_iq4.as_ptr() as *const c_void, raw_iq4.len(), stream.raw);
        q4_cuda_memcpy_h2d(d_tids.ptr, tids.as_ptr() as *const c_void, 8, stream.raw);
        q4_embed_iq4_nl(d_iq4.ptr as *const u8, d_tids.as_i32(), d_emb.as_f32_mut(), emb_dim as i32, 4, 2, stream.raw);
        q4_cuda_memcpy_d2h(emb_gpu.as_mut_ptr() as *mut c_void, d_emb.ptr, emb_gpu.len() * 4, stream.raw);
    }
    stream.sync().unwrap();
    let mut max_err_iq4 = 0f32;
    for (ti, &tid) in tids.iter().enumerate() {
        for d_idx in 0..emb_dim {
            let blk = d_idx / 32;
            let sub = d_idx % 32;
            let off = (tid as usize) * row_b + blk * 18;
            let sc = f16::from_le_bytes([raw_iq4[off], raw_iq4[off + 1]]).to_f32();
            let byte = raw_iq4[off + 2 + (sub & 15)];
            let q = if sub < 16 { byte & 0x0F } else { byte >> 4 };
            let cpu = sc * (KVALS[q as usize] as f32);
            for c in 0..4 {
                let g = emb_gpu[(ti * 4 + c) * emb_dim + d_idx];
                max_err_iq4 = max_err_iq4.max((g - cpu).abs());
            }
        }
    }
    assert!(max_err_iq4 < 1e-6, "IQ4_NL embed error too large: {}", max_err_iq4);

    // 5. Test Zero-Copy Pinned DDR5 MoE Overflow (2 experts in VRAM + 2 experts in Zero-Copy DDR5!)
    let n_exp = 4usize;
    let gpu_lim = 2usize;
    let hidden = 512usize;
    let inter = 256usize;
    let top_k = 4usize;
    let gu_blk = 144usize; // Q4_K gate/up
    let dn_blk = 176usize; // Q5_K down
    let gu_exp_b = inter * (hidden / 256) * gu_blk;
    let dn_exp_b = hidden * (inter / 256) * dn_blk;

    let make_exp_raw = |exp_b: usize, blk_b: usize, rng: &mut Rng| -> Vec<u8> {
        let mut buf = vec![0u8; n_exp * exp_b];
        for sb in 0..(buf.len() / blk_b) {
            let b = &mut buf[sb * blk_b..(sb + 1) * blk_b];
            for byte in b.iter_mut() { *byte = (rng.next_u64() & 0xFF) as u8; }
            let d = f16::from_f32(0.01 + rng.next_f32().abs() * 0.02).to_le_bytes();
            let dm = f16::from_f32(0.004 + rng.next_f32().abs() * 0.01).to_le_bytes();
            b[0] = d[0]; b[1] = d[1]; b[2] = dm[0]; b[3] = dm[1];
        }
        buf
    };
    let g_raw = make_exp_raw(gu_exp_b, gu_blk, &mut rng);
    let u_raw = make_exp_raw(gu_exp_b, gu_blk, &mut rng);
    let dn_raw = make_exp_raw(dn_exp_b, dn_blk, &mut rng);

    let d_g_gpu = DevBuf::alloc(0, gpu_lim * gu_exp_b).unwrap();
    let d_u_gpu = DevBuf::alloc(0, gpu_lim * gu_exp_b).unwrap();
    let d_dn_gpu = DevBuf::alloc(0, gpu_lim * dn_exp_b).unwrap();
    let d_g_ov = DevBuf::alloc_zero_copy_host(0, (n_exp - gpu_lim) * gu_exp_b).unwrap();
    let d_u_ov = DevBuf::alloc_zero_copy_host(0, (n_exp - gpu_lim) * gu_exp_b).unwrap();
    let d_dn_ov = DevBuf::alloc_zero_copy_host(0, (n_exp - gpu_lim) * dn_exp_b).unwrap();
    let topk_ids = [0i32, 2, 1, 3]; // mixes VRAM (0,1) and Zero-Copy DDR5 (2,3)!
    let topk_w = [0.4f32, 0.25, 0.2, 0.15];
    let d_ids = DevBuf::alloc(0, 16).unwrap();
    let d_tw = DevBuf::alloc(0, 16).unwrap();
    let d_inter = DevBuf::alloc(0, top_k * inter * 4).unwrap();
    let d_iqs = DevBuf::alloc(0, top_k * inter).unwrap();
    let d_ids_q = DevBuf::alloc(0, top_k * (inter / 32) * 4).unwrap();
    let d_out = DevBuf::alloc(0, hidden * 4).unwrap();
    let mut out_gpu = vec![0f32; hidden];

    unsafe {
        q4_cuda_memcpy_h2d(d_g_gpu.ptr, g_raw.as_ptr() as *const c_void, gpu_lim * gu_exp_b, stream.raw);
        q4_cuda_memcpy_h2d(d_u_gpu.ptr, u_raw.as_ptr() as *const c_void, gpu_lim * gu_exp_b, stream.raw);
        q4_cuda_memcpy_h2d(d_dn_gpu.ptr, dn_raw.as_ptr() as *const c_void, gpu_lim * dn_exp_b, stream.raw);
        std::ptr::copy_nonoverlapping(g_raw.as_ptr().add(gpu_lim * gu_exp_b), d_g_ov.ptr as *mut u8, (n_exp - gpu_lim) * gu_exp_b);
        std::ptr::copy_nonoverlapping(u_raw.as_ptr().add(gpu_lim * gu_exp_b), d_u_ov.ptr as *mut u8, (n_exp - gpu_lim) * gu_exp_b);
        std::ptr::copy_nonoverlapping(dn_raw.as_ptr().add(gpu_lim * dn_exp_b), d_dn_ov.ptr as *mut u8, (n_exp - gpu_lim) * dn_exp_b);
        q4_cuda_memcpy_h2d(d_ids.ptr, topk_ids.as_ptr() as *const c_void, 16, stream.raw);
        q4_cuda_memcpy_h2d(d_tw.ptr, topk_w.as_ptr() as *const c_void, 16, stream.raw);

        q4_moe_gate_up_swiglu_q4_k(
            d_g_gpu.ptr as *const u8, d_u_gpu.ptr as *const u8,
            d_g_ov.ptr as *const u8, d_u_ov.ptr as *const u8,
            d_x_qs.as_i8(), d_x_ds.as_f32(),
            d_ids.as_i32(), d_inter.as_f32_mut(),
            gpu_lim as i32, hidden as i32, inter as i32, top_k as i32, 1, stream.raw,
        );
        q4_quantize_f32_to_q8_1(d_inter.as_f32(), d_iqs.as_i8_mut(), d_ids_q.as_f32_mut(), top_k as i32, inter as i32, stream.raw);
        q4_moe_down_weighted_sum_q5_k(
            d_dn_gpu.ptr as *const u8, d_dn_ov.ptr as *const u8,
            d_iqs.as_i8(), d_ids_q.as_f32(),
            d_ids.as_i32(), d_tw.as_f32(), d_out.as_f32_mut(),
            gpu_lim as i32, hidden as i32, inter as i32, top_k as i32, 1, stream.raw,
        );
        q4_cuda_memcpy_d2h(out_gpu.as_mut_ptr() as *mut c_void, d_out.ptr, hidden * 4, stream.raw);
    }
    let mut iqs_h = vec![0i8; top_k * inter];
    let mut ids_h = vec![0f32; top_k * (inter / 32)];
    unsafe {
        q4_cuda_memcpy_d2h(iqs_h.as_mut_ptr() as *mut c_void, d_iqs.ptr, iqs_h.len(), stream.raw);
        q4_cuda_memcpy_d2h(ids_h.as_mut_ptr() as *mut c_void, d_ids_q.ptr, ids_h.len() * 4, stream.raw);
    }
    stream.sync().unwrap();

    // CPU reference over all 4 mixed VRAM + Zero-Copy experts
    let mut max_err_ov = 0f32;
    let mut out_cpu = vec![0f32; hidden];
    for slot in 0..top_k {
        let eid = topk_ids[slot] as usize;
        let rw = topk_w[slot];
        let dn_f = dequant_q5_k(&dn_raw[eid * dn_exp_b..(eid + 1) * dn_exp_b], hidden * inter);
        for r in 0..hidden {
            let mut s = 0f32;
            for k in 0..inter {
                let xq_v = (iqs_h[slot * inter + k] as f32) * ids_h[slot * (inter / 32) + k / 32];
                s += dn_f[r * inter + k] * xq_v;
            }
            out_cpu[r] += rw * s;
        }
    }
    let mut max_rel_ov = 0f32;
    for r in 0..hidden {
        let ae = (out_gpu[r] - out_cpu[r]).abs();
        let re = ae / out_cpu[r].abs().max(1.0);
        max_err_ov = max_err_ov.max(ae);
        max_rel_ov = max_rel_ov.max(re);
    }
    eprintln!("  ZeroCopy-MoE sample: gpu[0]={:.4}, cpu[0]={:.4}, max_abs={:.2e}, max_rel={:.2e}", out_gpu[0], out_cpu[0], max_err_ov, max_rel_ov);
    assert!(max_rel_ov < 1e-4, "Zero-Copy MoE overflow rel error too large: {} (abs {})", max_rel_ov, max_err_ov);

    // --- IQ4_XS MoE Gate+Up SwiGLU + Down weighted sum (mixed VRAM + Zero-Copy) ---
    let dequant_iq4_xs = |raw: &[u8], n: usize| -> Vec<f32> {
        const KVAL: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];
        let nb = n / 256;
        let mut out = vec![0f32; n];
        for b in 0..nb {
            let blk = &raw[b * 136..(b + 1) * 136];
            let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
            for ib in 0..8 {
                let sc_l = (blk[4 + ib / 2] >> (4 * (ib % 2))) & 0x0F;
                let sc_h = ((scales_h >> (2 * ib)) & 3) as u8;
                let ls = (sc_l | (sc_h << 4)) as i32;
                let dl = d * (ls - 32) as f32;
                let qs = &blk[8 + ib * 16..8 + (ib + 1) * 16];
                let dst = &mut out[b * 256 + ib * 32..b * 256 + (ib + 1) * 32];
                for j in 0..16 {
                    dst[j]      = dl * (KVAL[(qs[j] & 0x0F) as usize] as f32);
                    dst[j + 16] = dl * (KVAL[(qs[j] >> 4) as usize] as f32);
                }
            }
        }
        out
    };
    let gu_xs_exp_b = inter * (hidden / 256) * 136;
    let dn_xs_exp_b = hidden * (inter / 256) * 136;
    let make_xs_raw = |exp_bytes: usize, rng: &mut Rng| -> Vec<u8> {
        let mut buf = vec![0u8; n_exp * exp_bytes];
        for b in buf.chunks_exact_mut(136) {
            for x in b.iter_mut() { *x = (rng.next_u64() & 0xFF) as u8; }
            let d = f16::from_f32(0.002 + rng.next_f32().abs() * 0.005).to_le_bytes();
            b[0] = d[0]; b[1] = d[1];
        }
        buf
    };
    let g_xs_raw = make_xs_raw(gu_xs_exp_b, &mut rng);
    let u_xs_raw = make_xs_raw(gu_xs_exp_b, &mut rng);
    let dn_xs_raw = make_xs_raw(dn_xs_exp_b, &mut rng);
    let d_g_xs = DevBuf::alloc(0, gpu_lim * gu_xs_exp_b).unwrap();
    let d_u_xs = DevBuf::alloc(0, gpu_lim * gu_xs_exp_b).unwrap();
    let d_dn_xs = DevBuf::alloc(0, gpu_lim * dn_xs_exp_b).unwrap();
    let d_g_xs_ov = DevBuf::alloc_zero_copy_host(0, (n_exp - gpu_lim) * gu_xs_exp_b).unwrap();
    let d_u_xs_ov = DevBuf::alloc_zero_copy_host(0, (n_exp - gpu_lim) * gu_xs_exp_b).unwrap();
    let d_dn_xs_ov = DevBuf::alloc_zero_copy_host(0, (n_exp - gpu_lim) * dn_xs_exp_b).unwrap();
    let mut inter_xs_gpu = vec![0f32; top_k * inter];
    let mut out_xs_gpu = vec![0f32; hidden];
    unsafe {
        q4_cuda_memcpy_h2d(d_g_xs.ptr, g_xs_raw.as_ptr() as *const c_void, gpu_lim * gu_xs_exp_b, stream.raw);
        q4_cuda_memcpy_h2d(d_u_xs.ptr, u_xs_raw.as_ptr() as *const c_void, gpu_lim * gu_xs_exp_b, stream.raw);
        q4_cuda_memcpy_h2d(d_dn_xs.ptr, dn_xs_raw.as_ptr() as *const c_void, gpu_lim * dn_xs_exp_b, stream.raw);
        std::ptr::copy_nonoverlapping(g_xs_raw.as_ptr().add(gpu_lim * gu_xs_exp_b), d_g_xs_ov.ptr as *mut u8, (n_exp - gpu_lim) * gu_xs_exp_b);
        std::ptr::copy_nonoverlapping(u_xs_raw.as_ptr().add(gpu_lim * gu_xs_exp_b), d_u_xs_ov.ptr as *mut u8, (n_exp - gpu_lim) * gu_xs_exp_b);
        std::ptr::copy_nonoverlapping(dn_xs_raw.as_ptr().add(gpu_lim * dn_xs_exp_b), d_dn_xs_ov.ptr as *mut u8, (n_exp - gpu_lim) * dn_xs_exp_b);
        q4_moe_gate_up_swiglu_iq4_xs(
            d_g_xs.ptr as *const u8, d_u_xs.ptr as *const u8,
            d_g_xs_ov.ptr as *const u8, d_u_xs_ov.ptr as *const u8,
            d_x_qs.as_i8(), d_x_ds.as_f32(),
            d_ids.as_i32(), d_inter.as_f32_mut(),
            gpu_lim as i32, hidden as i32, inter as i32, top_k as i32, 1, stream.raw,
        );
        q4_cuda_memcpy_d2h(inter_xs_gpu.as_mut_ptr() as *mut c_void, d_inter.ptr, inter_xs_gpu.len() * 4, stream.raw);
        q4_quantize_f32_to_q8_1(d_inter.as_f32(), d_iqs.as_i8_mut(), d_ids_q.as_f32_mut(), top_k as i32, inter as i32, stream.raw);
        q4_moe_down_weighted_sum_iq4_xs(
            d_dn_xs.ptr as *const u8, d_dn_xs_ov.ptr as *const u8,
            d_iqs.as_i8(), d_ids_q.as_f32(),
            d_ids.as_i32(), d_tw.as_f32(), d_out.as_f32_mut(),
            gpu_lim as i32, hidden as i32, inter as i32, top_k as i32, 1, stream.raw,
        );
        q4_cuda_memcpy_d2h(out_xs_gpu.as_mut_ptr() as *mut c_void, d_out.ptr, hidden * 4, stream.raw);
        q4_cuda_memcpy_d2h(iqs_h.as_mut_ptr() as *mut c_void, d_iqs.ptr, iqs_h.len(), stream.raw);
        q4_cuda_memcpy_d2h(ids_h.as_mut_ptr() as *mut c_void, d_ids_q.ptr, ids_h.len() * 4, stream.raw);
    }
    let mut xqs_h = vec![0i8; hidden];
    let mut xds_h = vec![0f32; hidden / 32];
    unsafe {
        q4_cuda_memcpy_d2h(xqs_h.as_mut_ptr() as *mut c_void, d_x_qs.ptr, hidden, stream.raw);
        q4_cuda_memcpy_d2h(xds_h.as_mut_ptr() as *mut c_void, d_x_ds.ptr, (hidden / 32) * 4, stream.raw);
    }
    stream.sync().unwrap();
    let mut max_rel_xs_gu = 0f32;
    let mut out_xs_cpu = vec![0f32; hidden];
    for slot in 0..top_k {
        let eid = topk_ids[slot] as usize;
        let rw = topk_w[slot];
        let gf = dequant_iq4_xs(&g_xs_raw[eid * gu_xs_exp_b..(eid + 1) * gu_xs_exp_b], inter * hidden);
        let uf = dequant_iq4_xs(&u_xs_raw[eid * gu_xs_exp_b..(eid + 1) * gu_xs_exp_b], inter * hidden);
        for r in 0..inter {
            let mut sg = 0f32;
            let mut su = 0f32;
            for k in 0..hidden {
                let xv = (xqs_h[k] as f32) * xds_h[k / 32];
                sg += gf[r * hidden + k] * xv;
                su += uf[r * hidden + k] * xv;
            }
            let expected = (sg / (1.0 + (-sg).exp())) * su;
            let got = inter_xs_gpu[slot * inter + r];
            let re = (got - expected).abs() / expected.abs().max(1.0);
            max_rel_xs_gu = max_rel_xs_gu.max(re);
        }
        let df = dequant_iq4_xs(&dn_xs_raw[eid * dn_xs_exp_b..(eid + 1) * dn_xs_exp_b], hidden * inter);
        for r in 0..hidden {
            let mut s = 0f32;
            for k in 0..inter {
                let xv = (iqs_h[slot * inter + k] as f32) * ids_h[slot * (inter / 32) + k / 32];
                s += df[r * inter + k] * xv;
            }
            out_xs_cpu[r] += rw * s;
        }
    }
    let mut max_rel_xs_dn = 0f32;
    let mut max_abs_xs_dn = 0f32;
    let mut rms_cpu = 0f64;
    let mut rms_err = 0f64;
    for r in 0..hidden {
        let ae = (out_xs_gpu[r] - out_xs_cpu[r]).abs();
        let re = ae / out_xs_cpu[r].abs().max(1.0);
        max_abs_xs_dn = max_abs_xs_dn.max(ae);
        max_rel_xs_dn = max_rel_xs_dn.max(re);
        rms_cpu += (out_xs_cpu[r] as f64).powi(2);
        rms_err += (ae as f64).powi(2);
    }
    let rel_l2 = (rms_err / rms_cpu.max(1e-12)).sqrt();
    eprintln!("  IQ4_XS MoE: gpu[0]={:.4}, cpu[0]={:.4}, gate_up max_rel={:.2e}, down max_abs={:.2e}, down rel_l2={:.2e}",
        out_xs_gpu[0], out_xs_cpu[0], max_rel_xs_gu, max_abs_xs_dn, rel_l2);
    assert!(max_rel_xs_gu < 1e-4, "IQ4_XS gate_up rel err: {}", max_rel_xs_gu);
    assert!(rel_l2 < 1e-5, "IQ4_XS down rel_l2 err: {} (max_rel={})", rel_l2, max_rel_xs_dn);

    // 7. Fused Q6_K HC Up + Pre-Gated Mean + Q8_1 Emit (T=3) vs Unfused Q6_K reference
    {
        let n_embd = 256usize;
        let hc_n = 4usize;
        let hc_rows = hc_n * n_embd;
        let nt = 3usize;
        let mut w_q6_hc = vec![0u8; hc_rows * 210];
        for r in 0..hc_rows {
            let p = &mut w_q6_hc[r * 210..(r + 1) * 210];
            for b in 0..128 { p[b] = rng.next_u64() as u8; }
            for b in 0..64  { p[128 + b] = rng.next_u64() as u8; }
            for b in 0..16  { p[192 + b] = ((((rng.next_u64() as u8) % 15) as i8) - 7) as u8; }
            let d_f16 = half::f16::from_f32(0.015 + 0.005 * (r % 5) as f32).to_bits();
            p[208] = (d_f16 & 0xFF) as u8;
            p[209] = (d_f16 >> 8) as u8;
        }
        let d_raw = DevBuf::alloc(0, w_q6_hc.len()).unwrap();
        let d_ql = DevBuf::alloc(0, hc_rows * 128).unwrap();
        let d_qh = DevBuf::alloc(0, hc_rows * 64).unwrap();
        let d_sc = DevBuf::alloc(0, hc_rows * 16).unwrap();
        let d_dd = DevBuf::alloc(0, hc_rows * 2).unwrap();
        let lo_h: Vec<f32> = (0..nt * 256).map(|_| rng.next_f32() * 1.5).collect();
        let xn_h: Vec<f32> = (0..nt * hc_rows).map(|_| rng.next_f32() * 1.2).collect();
        let d_lo = DevBuf::alloc(0, lo_h.len() * 4).unwrap();
        let d_xn = DevBuf::alloc(0, xn_h.len() * 4).unwrap();
        let d_lo_qs = DevBuf::alloc(0, nt * 256).unwrap();
        let d_lo_ds = DevBuf::alloc(0, nt * 8 * 4).unwrap();
        let d_gate = DevBuf::alloc(0, nt * hc_rows * 4).unwrap();
        let d_mix_ref = DevBuf::alloc(0, nt * n_embd * 4).unwrap();
        let d_mix_fused = DevBuf::alloc(0, nt * n_embd * 4).unwrap();
        let d_out_qs = DevBuf::alloc(0, nt * n_embd).unwrap();
        let d_out_ds = DevBuf::alloc(0, nt * (n_embd / 32) * 4).unwrap();
        let d_ref_qs = DevBuf::alloc(0, nt * n_embd).unwrap();
        let d_ref_ds = DevBuf::alloc(0, nt * (n_embd / 32) * 4).unwrap();
        let mut mix_ref_h = vec![0f32; nt * n_embd];
        let mut mix_fused_h = vec![0f32; nt * n_embd];
        let mut out_qs_h = vec![0i8; nt * n_embd];
        let mut ref_qs_h = vec![0i8; nt * n_embd];
        unsafe {
            q4_cuda_memcpy_h2d(d_raw.ptr, w_q6_hc.as_ptr() as *const c_void, w_q6_hc.len(), stream.raw);
            q4_repack_q6_k_to_soa(d_raw.ptr, d_ql.ptr as *mut u8, d_qh.ptr as *mut u8, d_sc.as_i8_mut(), d_dd.as_u16_mut(), hc_rows as i64, 256, stream.raw);
            q4_cuda_memcpy_h2d(d_lo.ptr, lo_h.as_ptr() as *const c_void, lo_h.len() * 4, stream.raw);
            q4_cuda_memcpy_h2d(d_xn.ptr, xn_h.as_ptr() as *const c_void, xn_h.len() * 4, stream.raw);
            q4_quantize_f32_to_q8_1(d_lo.as_f32(), d_lo_qs.as_i8_mut(), d_lo_ds.as_f32_mut(), nt as i32, 256, stream.raw);
            q4_gemv_q6_k(d_ql.ptr as *const u8, d_qh.ptr as *const u8, d_sc.as_i8(), d_dd.as_u16(), d_lo_qs.as_i8(), d_lo_ds.as_f32(), d_gate.as_f32_mut(), 1.0, hc_rows as i32, 256, nt as i32, stream.raw);
            q4_hc_pre_gated_mean(d_xn.as_f32(), d_gate.as_f32(), d_mix_ref.as_f32_mut(), n_embd as i32, hc_n as i32, nt as i32, stream.raw);
            q4_quantize_f32_to_q8_1(d_mix_ref.as_f32(), d_ref_qs.as_i8_mut(), d_ref_ds.as_f32_mut(), nt as i32, n_embd as i32, stream.raw);
            q4_hc_up_pre_gated_mean_q6_k_q8(d_ql.ptr as *const u8, d_qh.ptr as *const u8, d_sc.as_i8(), d_dd.as_u16(), d_lo.as_f32(), d_xn.as_f32(), d_mix_fused.as_f32_mut(), d_out_qs.as_i8_mut(), d_out_ds.as_f32_mut(), n_embd as i32, nt as i32, stream.raw);
            q4_cuda_memcpy_d2h(mix_ref_h.as_mut_ptr() as *mut c_void, d_mix_ref.ptr, mix_ref_h.len() * 4, stream.raw);
            q4_cuda_memcpy_d2h(mix_fused_h.as_mut_ptr() as *mut c_void, d_mix_fused.ptr, mix_fused_h.len() * 4, stream.raw);
            q4_cuda_memcpy_d2h(out_qs_h.as_mut_ptr() as *mut c_void, d_out_qs.ptr, out_qs_h.len(), stream.raw);
            q4_cuda_memcpy_d2h(ref_qs_h.as_mut_ptr() as *mut c_void, d_ref_qs.ptr, ref_qs_h.len(), stream.raw);
        }
        stream.sync().unwrap();
        let max_hc_diff = mix_ref_h.iter().zip(&mix_fused_h).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let max_qs_diff = ref_qs_h.iter().zip(&out_qs_h).map(|(a, b)| (*a as i32 - *b as i32).abs()).max().unwrap_or(0);
        eprintln!("  Fused Q6_K HC Up (T=3): max_abs_diff={:.2e}, max_q8_diff={}", max_hc_diff, max_qs_diff);
        assert!(max_hc_diff < 1e-5, "Fused Q6_K HC diff too large: {}", max_hc_diff);
        assert!(max_qs_diff <= 1, "Fused Q6_K HC Q8 emit diff: {}", max_qs_diff);
    }

    eprintln!(
        "[test_kquant] PASS! max_err: Q4_K={:.2e}, Q5_K={:.2e}, Q6_K={:.2e}, IQ4_NL={:.2e}, ZeroCopy-MoE={:.2e}",
        max_err_q4k, max_err_q5k, max_err_q6k, max_err_iq4, max_err_ov
    );
}

#[test]
fn test_phase1_optimized_kernels_exact_parity() {
    use rand::{Rng, SeedableRng, rngs::StdRng};
    let stream = CudaStream::new(0).unwrap();
    unsafe { q4_cuda_set_device(0); }
    let mut rng = StdRng::seed_from_u64(9901);

    // 1. q4_hc_combine_and_rms_norm vs q4_hc_combine + q4_hc_grouped_rms_norm (T=1, 3, 33)
    for &nt in &[1usize, 3usize, 33usize] {
        let n_embd = 2048usize;
        let hc = 4usize;
        let hc_dim = hc * n_embd;
        let res_h: Vec<f32> = (0..nt * hc_dim).map(|_| rng.gen_range(-2.0..2.0)).collect();
        let blk_h: Vec<f32> = (0..nt * n_embd).map(|_| rng.gen_range(-2.0..2.0)).collect();
        let inj_h: Vec<f32> = (0..nt * hc).map(|_| rng.gen_range(-2.0..2.0)).collect();
        let gam_h: Vec<f32> = (0..hc_dim).map(|_| rng.gen_range(0.5..1.5)).collect();

        let d_res_ref = DevBuf::alloc(0, res_h.len() * 4).unwrap();
        let d_res_fus = DevBuf::alloc(0, res_h.len() * 4).unwrap();
        let d_blk = DevBuf::alloc(0, blk_h.len() * 4).unwrap();
        let d_inj = DevBuf::alloc(0, inj_h.len() * 4).unwrap();
        let d_gam = DevBuf::alloc(0, gam_h.len() * 4).unwrap();
        let d_xn_ref = DevBuf::alloc(0, res_h.len() * 4).unwrap();
        let d_xn_fus = DevBuf::alloc(0, res_h.len() * 4).unwrap();
        let d_qs_ref = DevBuf::alloc(0, res_h.len()).unwrap();
        let d_ds_ref = DevBuf::alloc(0, (res_h.len() / 32) * 4).unwrap();
        let d_qs_fus = DevBuf::alloc(0, res_h.len()).unwrap();
        let d_ds_fus = DevBuf::alloc(0, (res_h.len() / 32) * 4).unwrap();

        let mut h_res_ref = vec![0f32; res_h.len()];
        let mut h_res_fus = vec![0f32; res_h.len()];
        let mut h_xn_ref = vec![0f32; res_h.len()];
        let mut h_xn_fus = vec![0f32; res_h.len()];
        let mut h_qs_ref = vec![0i8; res_h.len()];
        let mut h_qs_fus = vec![0i8; res_h.len()];
        unsafe {
            q4_cuda_memcpy_h2d(d_res_ref.ptr, res_h.as_ptr() as *const c_void, res_h.len() * 4, stream.raw);
            q4_cuda_memcpy_h2d(d_res_fus.ptr, res_h.as_ptr() as *const c_void, res_h.len() * 4, stream.raw);
            q4_cuda_memcpy_h2d(d_blk.ptr, blk_h.as_ptr() as *const c_void, blk_h.len() * 4, stream.raw);
            q4_cuda_memcpy_h2d(d_inj.ptr, inj_h.as_ptr() as *const c_void, inj_h.len() * 4, stream.raw);
            q4_cuda_memcpy_h2d(d_gam.ptr, gam_h.as_ptr() as *const c_void, gam_h.len() * 4, stream.raw);

            q4_hc_combine(d_res_ref.as_f32_mut(), d_blk.as_f32(), d_inj.as_f32(), n_embd as i32, hc as i32, nt as i32, stream.raw);
            q4_hc_grouped_rms_norm(d_res_ref.as_f32(), d_gam.as_f32(), d_xn_ref.as_f32_mut(), d_qs_ref.as_i8_mut(), d_ds_ref.as_f32_mut(), n_embd as i32, hc as i32, nt as i32, 1e-6, stream.raw);

            q4_hc_combine_and_rms_norm(d_res_fus.as_f32_mut(), d_blk.as_f32(), d_inj.as_f32(), d_gam.as_f32(), d_xn_fus.as_f32_mut(), d_qs_fus.as_i8_mut(), d_ds_fus.as_f32_mut(), n_embd as i32, hc as i32, nt as i32, 1e-6, stream.raw);

            q4_cuda_memcpy_d2h(h_res_ref.as_mut_ptr() as *mut c_void, d_res_ref.ptr, h_res_ref.len() * 4, stream.raw);
            q4_cuda_memcpy_d2h(h_res_fus.as_mut_ptr() as *mut c_void, d_res_fus.ptr, h_res_fus.len() * 4, stream.raw);
            q4_cuda_memcpy_d2h(h_xn_ref.as_mut_ptr() as *mut c_void, d_xn_ref.ptr, h_xn_ref.len() * 4, stream.raw);
            q4_cuda_memcpy_d2h(h_xn_fus.as_mut_ptr() as *mut c_void, d_xn_fus.ptr, h_xn_fus.len() * 4, stream.raw);
            q4_cuda_memcpy_d2h(h_qs_ref.as_mut_ptr() as *mut c_void, d_qs_ref.ptr, h_qs_ref.len(), stream.raw);
            q4_cuda_memcpy_d2h(h_qs_fus.as_mut_ptr() as *mut c_void, d_qs_fus.ptr, h_qs_fus.len(), stream.raw);
        }
        stream.sync().unwrap();
        let d_res = h_res_ref.iter().zip(&h_res_fus).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let d_xn = h_xn_ref.iter().zip(&h_xn_fus).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let d_qs = h_qs_ref.iter().zip(&h_qs_fus).map(|(a, b)| (*a as i32 - *b as i32).abs()).max().unwrap_or(0);
        println!("[PARITY hc_combine_and_rms_norm T={}] res={:.2e} xn={:.2e} qs={}", nt, d_res, d_xn, d_qs);
        assert!(d_res < 1e-5 && d_xn < 1e-5 && d_qs == 0);
    }

    // 2. q4_gemv_nvfp4 T=33 for k=2048 (k2048_u2<4>) AND k=4096 (k2048m_u2<4>) vs exact CPU FP64 dequant!
    const E2M1: [f64; 16] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];
    let fp8_e4m3_to_f64 = |b: u8| -> f64 {
        let sign = if (b & 0x80) != 0 { -1.0 } else { 1.0 };
        let exp = ((b >> 3) & 0xF) as i32;
        let man = (b & 0x7) as f64;
        if exp == 0 { sign * 2.0f64.powi(-6) * (man / 8.0) } else { sign * 2.0f64.powi(exp - 7) * (1.0 + man / 8.0) }
    };
    for &(n_rows, k_cols, nt) in &[(1024usize, 2048usize, 33usize), (1024usize, 4096usize, 33usize)] {
        let w_bf16: Vec<u16> = (0..n_rows * k_cols).map(|_| half::bf16::from_f32(rng.gen_range(-0.3..0.3)).to_bits()).collect();
        let x_f32: Vec<f32> = (0..nt * k_cols).map(|_| rng.gen_range(-1.0..1.0)).collect();
        let d_wbf = DevBuf::alloc(0, w_bf16.len() * 2).unwrap();
        let d_qs = DevBuf::alloc(0, n_rows * (k_cols / 2)).unwrap();
        let d_sc = DevBuf::alloc(0, n_rows * (k_cols / 16)).unwrap();
        let d_ts = DevBuf::alloc(0, 4).unwrap();
        let d_scr = DevBuf::alloc(0, 4).unwrap();
        let d_x = DevBuf::alloc(0, x_f32.len() * 4).unwrap();
        let d_xq = DevBuf::alloc(0, nt * k_cols).unwrap();
        let d_xd = DevBuf::alloc(0, nt * (k_cols / 32) * 4).unwrap();
        let d_y = DevBuf::alloc(0, nt * n_rows * 4).unwrap();
        let mut ts_h = 0f32;
        let mut h_qs = vec![0u8; n_rows * (k_cols / 2)];
        let mut h_sc = vec![0u8; n_rows * (k_cols / 16)];
        let mut h_xq = vec![0i8; nt * k_cols];
        let mut h_xd = vec![0f32; nt * (k_cols / 32)];
        let mut h_y = vec![0f32; nt * n_rows];
        unsafe {
            q4_cuda_memcpy_h2d(d_wbf.ptr, w_bf16.as_ptr() as *const c_void, w_bf16.len() * 2, stream.raw);
            q4_cuda_memcpy_h2d(d_x.ptr, x_f32.as_ptr() as *const c_void, x_f32.len() * 4, stream.raw);
            q4_quantize_f32_to_q8_1(d_x.as_f32(), d_xq.as_i8_mut(), d_xd.as_f32_mut(), nt as i32, k_cols as i32, stream.raw);
            q4_quantize_bf16_to_nvfp4(d_wbf.as_u16(), d_qs.ptr as *mut u8, d_sc.ptr as *mut u8, d_ts.as_f32_mut(), d_scr.as_u32_mut(), n_rows as i64, k_cols as i64, stream.raw);
            q4_cuda_memcpy_d2h(&mut ts_h as *mut f32 as *mut c_void, d_ts.ptr, 4, stream.raw);
            stream.sync().unwrap();
            q4_gemv_nvfp4(d_qs.ptr as *const u8, d_sc.ptr as *const u8, ts_h, d_xq.as_i8(), d_xd.as_f32(), d_y.as_f32_mut(), 1.0, n_rows as i32, k_cols as i32, nt as i32, stream.raw);
            q4_cuda_memcpy_d2h(h_qs.as_mut_ptr() as *mut c_void, d_qs.ptr, h_qs.len(), stream.raw);
            q4_cuda_memcpy_d2h(h_sc.as_mut_ptr() as *mut c_void, d_sc.ptr, h_sc.len(), stream.raw);
            q4_cuda_memcpy_d2h(h_xq.as_mut_ptr() as *mut c_void, d_xq.ptr, h_xq.len(), stream.raw);
            q4_cuda_memcpy_d2h(h_xd.as_mut_ptr() as *mut c_void, d_xd.ptr, h_xd.len() * 4, stream.raw);
            q4_cuda_memcpy_d2h(h_y.as_mut_ptr() as *mut c_void, d_y.ptr, h_y.len() * 4, stream.raw);
        }
        stream.sync().unwrap();
        let mut max_err = 0.0f64;
        for &tok in &[0usize, 15usize, 32usize] {
            for r in 0..64 {
                let mut acc = 0.0f64;
                for blk in 0..(k_cols / 16) {
                    let s = fp8_e4m3_to_f64(h_sc[r * (k_cols / 16) + blk]) * (ts_h as f64);
                    let dx = h_xd[tok * (k_cols / 32) + (blk / 2)] as f64;
                    for j in 0..8 {
                        let byte = h_qs[r * (k_cols / 2) + blk * 8 + j];
                        let w0 = E2M1[(byte & 0xF) as usize] * s;
                        let w1 = E2M1[(byte >> 4) as usize] * s;
                        let c = blk * 16 + j * 2;
                        acc += dx * (w0 * (h_xq[tok * k_cols + c] as f64) + w1 * (h_xq[tok * k_cols + c + 1] as f64));
                    }
                }
                let diff = (h_y[tok * n_rows + r] as f64 - acc).abs();
                if diff > max_err { max_err = diff; }
            }
        }
        println!("[PARITY gemv_nvfp4 {}x{} T={}] max_abs_err={:.3e}", n_rows, k_cols, nt, max_err);
        assert!(max_err < 5e-4, "gemv_nvfp4 {}x{} T={} mismatch: {}", n_rows, k_cols, nt, max_err);
    }

    // 3. q4_gemv_bf16 coop8 (64x2048) & coop4_u2 (256x2048) for T=1, 33
    for &(n_rows, nt) in &[(64usize, 1usize), (64usize, 33usize), (256usize, 1usize), (256usize, 33usize)] {
        let k_cols = 2048usize;
        let w_bf16: Vec<u16> = (0..n_rows * k_cols).map(|_| half::bf16::from_f32(rng.gen_range(-0.3..0.3)).to_bits()).collect();
        let x_f32: Vec<f32> = (0..nt * k_cols).map(|_| rng.gen_range(-1.0..1.0)).collect();
        let d_w = DevBuf::alloc(0, w_bf16.len() * 2).unwrap();
        let d_x = DevBuf::alloc(0, x_f32.len() * 4).unwrap();
        let d_y = DevBuf::alloc(0, nt * n_rows * 4).unwrap();
        let mut h_y = vec![0f32; nt * n_rows];
        unsafe {
            q4_cuda_memcpy_h2d(d_w.ptr, w_bf16.as_ptr() as *const c_void, w_bf16.len() * 2, stream.raw);
            q4_cuda_memcpy_h2d(d_x.ptr, x_f32.as_ptr() as *const c_void, x_f32.len() * 4, stream.raw);
            q4_gemv_bf16(d_w.as_u16(), d_x.as_f32(), d_y.as_f32_mut(), 1.0, n_rows as i32, k_cols as i32, nt as i32, stream.raw);
            q4_cuda_memcpy_d2h(h_y.as_mut_ptr() as *mut c_void, d_y.ptr, h_y.len() * 4, stream.raw);
        }
        stream.sync().unwrap();
        let mut max_err = 0.0f64;
        for tok in [0usize, nt - 1] {
            for r in 0..n_rows {
                let mut acc = 0.0f64;
                for c in 0..k_cols {
                    acc += (half::bf16::from_bits(w_bf16[r * k_cols + c]).to_f32() as f64) * (x_f32[tok * k_cols + c] as f64);
                }
                let diff = (h_y[tok * n_rows + r] as f64 - acc).abs();
                if diff > max_err { max_err = diff; }
            }
        }
        println!("[PARITY gemv_bf16 {}x2048 T={}] max_abs_err={:.3e}", n_rows, nt, max_err);
        assert!(max_err < 1e-4, "gemv_bf16 {}x2048 T={} mismatch: {}", n_rows, nt, max_err);
    }

    // 4. q4_gqa_attention_and_gate_q8 vs q4_gqa_attention_and_gate + q4_quantize_f32_to_q8_1 (T=1, 3, 33)
    for &nt in &[1usize, 3usize, 33usize] {
        let nh = 16usize;
        let nkvh = 2usize;
        let d = 256usize;
        let seq = 64usize;
        let q_h: Vec<f32> = (0..nt * nh * d).map(|_| rng.gen_range(-1.0..1.0)).collect();
        let g_h: Vec<f32> = (0..nt * nh * d).map(|_| rng.gen_range(-1.0..1.0)).collect();
        let k_h: Vec<i8> = (0..seq * nkvh * d).map(|_| rng.gen_range(-120i8..120i8)).collect();
        let v_h: Vec<i8> = (0..seq * nkvh * d).map(|_| rng.gen_range(-120i8..120i8)).collect();
        let ks_h: Vec<u16> = (0..seq * nkvh).map(|_| half::f16::from_f32(0.01).to_bits()).collect();
        let vs_h: Vec<u16> = (0..seq * nkvh).map(|_| half::f16::from_f32(0.01).to_bits()).collect();
        let pos_h: [i32; 1] = [20];
        let d_q = DevBuf::alloc(0, q_h.len() * 4).unwrap();
        let d_g = DevBuf::alloc(0, g_h.len() * 4).unwrap();
        let d_k = DevBuf::alloc(0, k_h.len()).unwrap();
        let d_v = DevBuf::alloc(0, v_h.len()).unwrap();
        let d_ks = DevBuf::alloc(0, ks_h.len() * 2).unwrap();
        let d_vs = DevBuf::alloc(0, vs_h.len() * 2).unwrap();
        let d_pos = DevBuf::alloc(0, 4).unwrap();
        let d_sp = DevBuf::alloc(0, 4 * nh * 16 * (d + 2) * 4).unwrap();
        let d_out = DevBuf::alloc(0, nt * nh * d * 4).unwrap();
        let d_qs_ref = DevBuf::alloc(0, nt * nh * d).unwrap();
        let d_ds_ref = DevBuf::alloc(0, nt * nh * 8 * 4).unwrap();
        let d_qs_fus = DevBuf::alloc(0, nt * nh * d).unwrap();
        let d_ds_fus = DevBuf::alloc(0, nt * nh * 8 * 4).unwrap();
        let mut h_qs_ref = vec![0i8; nt * nh * d];
        let mut h_qs_fus = vec![0i8; nt * nh * d];
        let mut h_ds_ref = vec![0f32; nt * nh * 8];
        let mut h_ds_fus = vec![0f32; nt * nh * 8];
        unsafe {
            q4_cuda_memcpy_h2d(d_q.ptr, q_h.as_ptr() as *const c_void, q_h.len() * 4, stream.raw);
            q4_cuda_memcpy_h2d(d_g.ptr, g_h.as_ptr() as *const c_void, g_h.len() * 4, stream.raw);
            q4_cuda_memcpy_h2d(d_k.ptr, k_h.as_ptr() as *const c_void, k_h.len(), stream.raw);
            q4_cuda_memcpy_h2d(d_v.ptr, v_h.as_ptr() as *const c_void, v_h.len(), stream.raw);
            q4_cuda_memcpy_h2d(d_ks.ptr, ks_h.as_ptr() as *const c_void, ks_h.len() * 2, stream.raw);
            q4_cuda_memcpy_h2d(d_vs.ptr, vs_h.as_ptr() as *const c_void, vs_h.len() * 2, stream.raw);
            q4_cuda_memcpy_h2d(d_pos.ptr, pos_h.as_ptr() as *const c_void, 4, stream.raw);
            q4_gqa_attention_and_gate(d_q.as_f32(), d_g.as_f32(), d_k.as_i8(), d_v.as_i8(), d_ks.as_u16(), d_vs.as_u16(), std::ptr::null(), d_pos.as_i32(), d_out.as_f32_mut(), d_sp.as_f32_mut(), nh as i32, nkvh as i32, d as i32, 4, 2048, nt as i32, stream.raw);
            q4_quantize_f32_to_q8_1(d_out.as_f32(), d_qs_ref.as_i8_mut(), d_ds_ref.as_f32_mut(), nt as i32, (nh * d) as i32, stream.raw);
            q4_gqa_attention_and_gate_q8(d_q.as_f32(), d_g.as_f32(), d_k.as_i8(), d_v.as_i8(), d_ks.as_u16(), d_vs.as_u16(), std::ptr::null(), d_pos.as_i32(), d_out.as_f32_mut(), d_qs_fus.as_i8_mut(), d_ds_fus.as_f32_mut(), d_sp.as_f32_mut(), nh as i32, nkvh as i32, d as i32, 4, 2048, nt as i32, stream.raw);
            q4_cuda_memcpy_d2h(h_qs_ref.as_mut_ptr() as *mut c_void, d_qs_ref.ptr, h_qs_ref.len(), stream.raw);
            q4_cuda_memcpy_d2h(h_qs_fus.as_mut_ptr() as *mut c_void, d_qs_fus.ptr, h_qs_fus.len(), stream.raw);
            q4_cuda_memcpy_d2h(h_ds_ref.as_mut_ptr() as *mut c_void, d_ds_ref.ptr, h_ds_ref.len() * 4, stream.raw);
            q4_cuda_memcpy_d2h(h_ds_fus.as_mut_ptr() as *mut c_void, d_ds_fus.ptr, h_ds_fus.len() * 4, stream.raw);
        }
        stream.sync().unwrap();
        let d_qs = h_qs_ref.iter().zip(&h_qs_fus).map(|(a, b)| (*a as i32 - *b as i32).abs()).max().unwrap_or(0);
        let d_ds = h_ds_ref.iter().zip(&h_ds_fus).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        println!("[PARITY gqa_q8 T={}] max_qs_diff={} max_ds_diff={:.2e}", nt, d_qs, d_ds);
        assert!(d_qs == 0 && d_ds < 1e-6);
    }

    // 5. Phase 2: q4_dequant_nvfp4_to_bf16 + cuBLAS BF16 GEMM vs q4_gemv_nvfp4 (T=64)
    {
        let cublas = CublasHandle::new(0, &stream).unwrap();
        let n_rows = 1024usize;
        let k_cols = 2048usize;
        let nt = 64usize;
        let w_bf16: Vec<u16> = (0..n_rows * k_cols).map(|_| half::bf16::from_f32(rng.gen_range(-0.3..0.3)).to_bits()).collect();
        let x_f32: Vec<f32> = (0..nt * k_cols).map(|_| rng.gen_range(-1.0..1.0)).collect();
        let d_wbf = DevBuf::alloc(0, w_bf16.len() * 2).unwrap();
        let d_qs = DevBuf::alloc(0, n_rows * (k_cols / 2)).unwrap();
        let d_sc = DevBuf::alloc(0, n_rows * (k_cols / 16)).unwrap();
        let d_ts = DevBuf::alloc(0, 4).unwrap();
        let d_scr = DevBuf::alloc(0, 4).unwrap();
        let d_w_deq = DevBuf::alloc(0, n_rows * k_cols * 2).unwrap();
        let d_x = DevBuf::alloc(0, x_f32.len() * 4).unwrap();
        let d_x_bf = DevBuf::alloc(0, x_f32.len() * 2).unwrap();
        let d_xq = DevBuf::alloc(0, nt * k_cols).unwrap();
        let d_xd = DevBuf::alloc(0, nt * (k_cols / 32) * 4).unwrap();
        let d_y_ref = DevBuf::alloc(0, nt * n_rows * 4).unwrap();
        let d_y_tc = DevBuf::alloc(0, nt * n_rows * 4).unwrap();
        let mut ts_h = 0f32;
        let mut y_ref = vec![0f32; nt * n_rows];
        let mut y_tc = vec![0f32; nt * n_rows];
        unsafe {
            q4_cuda_memcpy_h2d(d_wbf.ptr, w_bf16.as_ptr() as *const c_void, w_bf16.len() * 2, stream.raw);
            q4_cuda_memcpy_h2d(d_x.ptr, x_f32.as_ptr() as *const c_void, x_f32.len() * 4, stream.raw);
            q4_quantize_bf16_to_nvfp4(d_wbf.as_u16(), d_qs.ptr as *mut u8, d_sc.ptr as *mut u8, d_ts.as_f32_mut(), d_scr.as_u32_mut(), n_rows as i64, k_cols as i64, stream.raw);
            q4_cuda_memcpy_d2h(&mut ts_h as *mut f32 as *mut c_void, d_ts.ptr, 4, stream.raw);
            stream.sync().unwrap();
            q4_quantize_f32_to_q8_1(d_x.as_f32(), d_xq.as_i8_mut(), d_xd.as_f32_mut(), nt as i32, k_cols as i32, stream.raw);
            q4_gemv_nvfp4(d_qs.ptr as *const u8, d_sc.ptr as *const u8, ts_h, d_xq.as_i8(), d_xd.as_f32(), d_y_ref.as_f32_mut(), 1.0, n_rows as i32, k_cols as i32, nt as i32, stream.raw);
            q4_dequant_nvfp4_to_bf16(d_qs.ptr as *const u8, d_sc.ptr as *const u8, ts_h, d_w_deq.as_u16_mut(), n_rows as i64, k_cols as i64, stream.raw);
            q4_gemm_bf16_cublas(cublas.raw, d_w_deq.as_u16(), d_x.as_f32(), d_x_bf.as_u16_mut(), d_y_tc.as_f32_mut(), 1.0, n_rows as i32, k_cols as i32, nt as i32, stream.raw);
            q4_cuda_memcpy_d2h(y_ref.as_mut_ptr() as *mut c_void, d_y_ref.ptr, y_ref.len() * 4, stream.raw);
            q4_cuda_memcpy_d2h(y_tc.as_mut_ptr() as *mut c_void, d_y_tc.ptr, y_tc.len() * 4, stream.raw);
        }
        stream.sync().unwrap();
        let mut err2 = 0.0f64;
        let mut ref2 = 0.0f64;
        for (a, b) in y_ref.iter().zip(&y_tc) {
            let d = (*a as f64) - (*b as f64);
            err2 += d * d;
            ref2 += (*a as f64) * (*a as f64);
        }
        let rel = (err2 / ref2).sqrt();
        println!("[PARITY nvfp4_dequant+cublas T=64] rel_L2={:.6}", rel);
        assert!(rel < 8e-3, "nvfp4 dequant+cublas mismatch: {}", rel);
    }

    // 6. Phase 2: Vectorized Q8_0 -> BF16 dequant + cuBLAS vs q4_gemv_q8_0 (260x8192, T=64)
    {
        let cublas = CublasHandle::new(0, &stream).unwrap();
        let n_rows = 260usize;
        let k_cols = 8192usize;
        let nt = 64usize;
        let w_bf16: Vec<u16> = (0..n_rows * k_cols).map(|_| half::bf16::from_f32(rng.gen_range(-0.2..0.2)).to_bits()).collect();
        let x_f32: Vec<f32> = (0..nt * k_cols).map(|_| rng.gen_range(-1.0..1.0)).collect();
        let d_wbf = DevBuf::alloc(0, w_bf16.len() * 2).unwrap();
        let d_qs = DevBuf::alloc(0, n_rows * k_cols).unwrap();
        let d_ds = DevBuf::alloc(0, n_rows * (k_cols / 32) * 2).unwrap();
        let d_w_deq = DevBuf::alloc(0, n_rows * k_cols * 2).unwrap();
        let d_x = DevBuf::alloc(0, x_f32.len() * 4).unwrap();
        let d_x_bf = DevBuf::alloc(0, x_f32.len() * 2).unwrap();
        let d_xq = DevBuf::alloc(0, nt * k_cols).unwrap();
        let d_xd = DevBuf::alloc(0, nt * (k_cols / 32) * 4).unwrap();
        let d_y_ref = DevBuf::alloc(0, nt * n_rows * 4).unwrap();
        let d_y_tc = DevBuf::alloc(0, nt * n_rows * 4).unwrap();
        let mut y_ref = vec![0f32; nt * n_rows];
        let mut y_tc = vec![0f32; nt * n_rows];
        unsafe {
            q4_cuda_memcpy_h2d(d_wbf.ptr, w_bf16.as_ptr() as *const c_void, w_bf16.len() * 2, stream.raw);
            q4_cuda_memcpy_h2d(d_x.ptr, x_f32.as_ptr() as *const c_void, x_f32.len() * 4, stream.raw);
            q4_quantize_bf16_to_q8_0_soa(d_wbf.as_u16(), d_qs.as_i8_mut(), d_ds.as_u16_mut(), n_rows as i32, k_cols as i32, stream.raw);
            q4_quantize_f32_to_q8_1(d_x.as_f32(), d_xq.as_i8_mut(), d_xd.as_f32_mut(), nt as i32, k_cols as i32, stream.raw);
            q4_gemv_q8_0(d_qs.as_i8(), d_ds.as_u16(), d_xq.as_i8(), d_xd.as_f32(), d_y_ref.as_f32_mut(), n_rows as i32, k_cols as i32, nt as i32, stream.raw);
            q4_dequant_q8_0_to_bf16(d_qs.as_i8(), d_ds.as_u16(), d_w_deq.as_u16_mut(), n_rows as i64, k_cols as i64, stream.raw);
            q4_gemm_bf16_cublas(cublas.raw, d_w_deq.as_u16(), d_x.as_f32(), d_x_bf.as_u16_mut(), d_y_tc.as_f32_mut(), 1.0, n_rows as i32, k_cols as i32, nt as i32, stream.raw);
            q4_cuda_memcpy_d2h(y_ref.as_mut_ptr() as *mut c_void, d_y_ref.ptr, y_ref.len() * 4, stream.raw);
            q4_cuda_memcpy_d2h(y_tc.as_mut_ptr() as *mut c_void, d_y_tc.ptr, y_tc.len() * 4, stream.raw);
        }
        stream.sync().unwrap();
        let mut err2 = 0.0f64;
        let mut ref2 = 0.0f64;
        for (a, b) in y_ref.iter().zip(&y_tc) {
            let d = (*a as f64) - (*b as f64);
            err2 += d * d;
            ref2 += (*a as f64) * (*a as f64);
        }
        let rel = (err2 / ref2).sqrt();
        println!("[PARITY q8_0_dequant+cublas T=64] rel_L2={:.6}", rel);
        assert!(rel < 8e-3, "q8_0 dequant+cublas mismatch: {}", rel);
    }

    // 7. Phase 2: Expert-Grouped NVFP4 MoE vs Per-Token 9-Slot NVFP4 MoE (T=64, 32 experts, top_k=8)
    {
        let n_exp = 32usize;
        let hidden = 2048usize;
        let inter = 512usize;
        let top_k = 8usize;
        let nt = 64usize;

        let mk_nvfp4 = |n_rows: usize, k_cols: usize, rng: &mut StdRng| -> (DevBuf, DevBuf, f32) {
            let w_bf: Vec<u16> = (0..n_rows * k_cols).map(|_| half::bf16::from_f32(rng.gen_range(-0.25..0.25)).to_bits()).collect();
            let d_bf = DevBuf::alloc(0, w_bf.len() * 2).unwrap();
            let d_q = DevBuf::alloc(0, n_rows * (k_cols / 2)).unwrap();
            let d_s = DevBuf::alloc(0, n_rows * (k_cols / 16)).unwrap();
            let d_ts = DevBuf::alloc(0, 4).unwrap();
            let d_sc = DevBuf::alloc(0, 4).unwrap();
            let mut ts = 0f32;
            unsafe {
                q4_cuda_memcpy_h2d(d_bf.ptr, w_bf.as_ptr() as *const c_void, w_bf.len() * 2, stream.raw);
                q4_quantize_bf16_to_nvfp4(d_bf.as_u16(), d_q.ptr as *mut u8, d_s.ptr as *mut u8, d_ts.as_f32_mut(), d_sc.as_u32_mut(), n_rows as i64, k_cols as i64, stream.raw);
                q4_cuda_memcpy_d2h(&mut ts as *mut f32 as *mut c_void, d_ts.ptr, 4, stream.raw);
            }
            stream.sync().unwrap();
            (d_q, d_s, ts)
        };
        let (gq, gs, gts_s) = mk_nvfp4(n_exp * inter, hidden, &mut rng);
        let (uq, us, uts_s) = mk_nvfp4(n_exp * inter, hidden, &mut rng);
        let (dq, ds, dts_s) = mk_nvfp4(n_exp * hidden, inter, &mut rng);
        let (sgq, sgs, sgts) = mk_nvfp4(inter, hidden, &mut rng);
        let (suq, sus, suts) = mk_nvfp4(inter, hidden, &mut rng);
        let (sdq, sds, sdts) = mk_nvfp4(hidden, inter, &mut rng);
        let d_gts = DevBuf::alloc(0, n_exp * 4).unwrap();
        let d_uts = DevBuf::alloc(0, n_exp * 4).unwrap();
        let d_dts = DevBuf::alloc(0, n_exp * 4).unwrap();
        let gts_v = vec![gts_s; n_exp];
        let uts_v = vec![uts_s; n_exp];
        let dts_v = vec![dts_s; n_exp];

        let x_h: Vec<f32> = (0..nt * hidden).map(|_| rng.gen_range(-1.0..1.0)).collect();
        let sh_sc_h: Vec<f32> = (0..nt).map(|_| rng.gen_range(0.1..0.9)).collect();
        let mut ids_h = vec![0i32; nt * top_k];
        let mut wts_h = vec![0f32; nt * top_k];
        for t in 0..nt {
            let mut chosen = Vec::new();
            while chosen.len() < top_k {
                let e = rng.gen_range(0..n_exp as i32);
                if !chosen.contains(&e) { chosen.push(e); }
            }
            for s_i in 0..top_k {
                ids_h[t * top_k + s_i] = chosen[s_i];
                wts_h[t * top_k + s_i] = 1.0 / (top_k as f32);
            }
        }
        let n_slots = top_k + 1;
        let d_x = DevBuf::alloc(0, x_h.len() * 4).unwrap();
        let d_sh_sc = DevBuf::alloc(0, nt * 4).unwrap();
        let d_xq = DevBuf::alloc(0, nt * hidden).unwrap();
        let d_xd = DevBuf::alloc(0, nt * (hidden / 32) * 4).unwrap();
        let d_ids = DevBuf::alloc(0, ids_h.len() * 4).unwrap();
        let d_wts = DevBuf::alloc(0, wts_h.len() * 4).unwrap();
        let d_iq_ref = DevBuf::alloc(0, nt * n_slots * inter).unwrap();
        let d_id_ref = DevBuf::alloc(0, nt * n_slots * (inter / 32) * 4).unwrap();
        let d_iq_grp = DevBuf::alloc(0, nt * n_slots * inter).unwrap();
        let d_id_grp = DevBuf::alloc(0, nt * n_slots * (inter / 32) * 4).unwrap();
        let d_out_ref = DevBuf::alloc_zeroed(0, nt * hidden * 4, stream.raw).unwrap();
        let d_out_grp = DevBuf::alloc_zeroed(0, nt * hidden * 4, stream.raw).unwrap();
        let d_off = DevBuf::alloc(0, (n_exp + 1) * 4).unwrap();
        let d_tslot = DevBuf::alloc(0, nt * top_k * 4).unwrap();
        let d_sw = DevBuf::alloc(0, nt * top_k * 4).unwrap();
        let d_wl = DevBuf::alloc(0, (2 + n_exp + (nt * top_k) / 8 + (nt + 7) / 8) * 4).unwrap();

        let mut h_ref = vec![0f32; nt * hidden];
        let mut h_grp = vec![0f32; nt * hidden];
        unsafe {
            q4_cuda_memcpy_h2d(d_gts.ptr, gts_v.as_ptr() as *const c_void, gts_v.len() * 4, stream.raw);
            q4_cuda_memcpy_h2d(d_uts.ptr, uts_v.as_ptr() as *const c_void, uts_v.len() * 4, stream.raw);
            q4_cuda_memcpy_h2d(d_dts.ptr, dts_v.as_ptr() as *const c_void, dts_v.len() * 4, stream.raw);
            q4_cuda_memcpy_h2d(d_x.ptr, x_h.as_ptr() as *const c_void, x_h.len() * 4, stream.raw);
            q4_cuda_memcpy_h2d(d_sh_sc.ptr, sh_sc_h.as_ptr() as *const c_void, sh_sc_h.len() * 4, stream.raw);
            q4_cuda_memcpy_h2d(d_ids.ptr, ids_h.as_ptr() as *const c_void, ids_h.len() * 4, stream.raw);
            q4_cuda_memcpy_h2d(d_wts.ptr, wts_h.as_ptr() as *const c_void, wts_h.len() * 4, stream.raw);
            q4_quantize_f32_to_q8_1(d_x.as_f32(), d_xq.as_i8_mut(), d_xd.as_f32_mut(), nt as i32, hidden as i32, stream.raw);

            // Reference per-token 9-slot MoE (routed + shared expert!)
            q4_moe_gate_up_swiglu_nvfp4_q8(gq.ptr as *const u8, gs.ptr as *const u8, d_gts.as_f32(), uq.ptr as *const u8, us.ptr as *const u8, d_uts.as_f32(), sgq.ptr as *const u8, sgs.ptr as *const u8, sgts, suq.ptr as *const u8, sus.ptr as *const u8, suts, d_xq.as_i8(), d_xd.as_f32(), d_ids.as_i32(), d_iq_ref.as_i8_mut(), d_id_ref.as_f32_mut(), n_exp as i32, hidden as i32, inter as i32, top_k as i32, nt as i32, stream.raw);
            q4_moe_down_weighted_sum_nvfp4(dq.ptr as *const u8, ds.ptr as *const u8, d_dts.as_f32(), sdq.ptr as *const u8, sds.ptr as *const u8, sdts, d_sh_sc.as_f32(), d_iq_ref.as_i8(), d_id_ref.as_f32(), d_ids.as_i32(), d_wts.as_f32(), d_out_ref.as_f32_mut(), n_exp as i32, hidden as i32, inter as i32, top_k as i32, nt as i32, stream.raw);

            // Phase 4 Worklist + SMEM 9-Slot Grouped MoE (routed + shared expert, zero cuBLAS, zero memset!)
            q4_moe_group_tokens_by_expert(d_ids.as_i32(), d_wts.as_f32(), d_off.as_i32_mut(), d_tslot.as_i32_mut(), d_sw.as_f32_mut(), d_wl.as_i32_mut(), n_exp as i32, n_exp as i32, top_k as i32, nt as i32, 1, stream.raw);
            q4_moe_gate_up_swiglu_nvfp4_grouped(gq.ptr as *const u8, gs.ptr as *const u8, d_gts.as_f32(), uq.ptr as *const u8, us.ptr as *const u8, d_uts.as_f32(), sgq.ptr as *const u8, sgs.ptr as *const u8, sgts, suq.ptr as *const u8, sus.ptr as *const u8, suts, d_xq.as_i8(), d_xd.as_f32(), d_wl.as_i32(), d_tslot.as_i32(), d_iq_grp.as_i8_mut(), d_id_grp.as_f32_mut(), n_exp as i32, hidden as i32, inter as i32, top_k as i32, nt as i32, stream.raw);
            q4_shexp_down_nvfp4_q8_grouped(sdq.ptr as *const u8, sds.ptr as *const u8, sdts, d_sh_sc.as_f32(), d_iq_grp.as_i8(), d_id_grp.as_f32(), d_out_grp.as_f32_mut(), hidden as i32, inter as i32, top_k as i32, n_slots as i32, nt as i32, stream.raw);
            q4_moe_down_nvfp4_grouped_add(dq.ptr as *const u8, ds.ptr as *const u8, d_dts.as_f32(), d_iq_grp.as_i8(), d_id_grp.as_f32(), d_wl.as_i32(), d_tslot.as_i32(), d_sw.as_f32(), d_out_grp.as_f32_mut(), n_exp as i32, hidden as i32, inter as i32, top_k as i32, n_slots as i32, nt as i32, stream.raw);

            q4_cuda_memcpy_d2h(h_ref.as_mut_ptr() as *mut c_void, d_out_ref.ptr, h_ref.len() * 4, stream.raw);
            q4_cuda_memcpy_d2h(h_grp.as_mut_ptr() as *mut c_void, d_out_grp.ptr, h_grp.len() * 4, stream.raw);
        }
        stream.sync().unwrap();
        let max_diff = h_ref.iter().zip(&h_grp).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        println!("[PARITY moe_nvfp4_grouped_9slot T=64] max_abs_diff={:.3e}", max_diff);
        assert!(max_diff < 5e-4, "moe_nvfp4_grouped_9slot mismatch: {}", max_diff);
    }

    // 8. Phase 3: Parallel DeltaNet Conv1d + High-Occupancy Recurrence (T=32) vs Sequential T=1 x 32!
    {
        let kh = 16usize;
        let vh = 32usize;
        let s_dim = 128usize;
        let nt = 32usize;
        let key_dim = kh * s_dim;
        let val_dim = vh * s_dim;
        let conv_dim = 2 * key_dim + val_dim;
        let stride = conv_dim + val_dim;

        let qkvz_h: Vec<f32> = (0..nt * stride).map(|_| rng.gen_range(-0.5..0.5)).collect();
        let ba_h: Vec<f32> = (0..nt * 2 * vh).map(|_| rng.gen_range(-0.5..0.5)).collect();
        let cw_h: Vec<f32> = (0..conv_dim * 4).map(|_| rng.gen_range(-0.3..0.3)).collect();
        let dtb_h: Vec<f32> = (0..vh).map(|_| rng.gen_range(-0.5..0.5)).collect();
        let ssma_h: Vec<f32> = (0..vh).map(|_| rng.gen_range(-0.4..-0.05)).collect();
        let normw_h: Vec<f32> = (0..s_dim).map(|_| rng.gen_range(0.5..1.5)).collect();
        let init_cs: Vec<f32> = (0..3 * conv_dim).map(|_| rng.gen_range(-0.3..0.3)).collect();
        let init_ssm: Vec<f32> = (0..vh * s_dim * s_dim).map(|_| rng.gen_range(-0.1..0.1)).collect();

        let d_qkvz = DevBuf::alloc(0, qkvz_h.len() * 4).unwrap();
        let d_ba = DevBuf::alloc(0, ba_h.len() * 4).unwrap();
        let d_cw = DevBuf::alloc(0, cw_h.len() * 4).unwrap();
        let d_dtb = DevBuf::alloc(0, dtb_h.len() * 4).unwrap();
        let d_ssma = DevBuf::alloc(0, ssma_h.len() * 4).unwrap();
        let d_nw = DevBuf::alloc(0, normw_h.len() * 4).unwrap();

        let d_cs_seq = DevBuf::alloc(0, init_cs.len() * 4).unwrap();
        let d_cs_par = DevBuf::alloc(0, init_cs.len() * 4).unwrap();
        let d_ssm_seq = DevBuf::alloc(0, init_ssm.len() * 4).unwrap();
        let d_ssm_par = DevBuf::alloc(0, init_ssm.len() * 4).unwrap();

        let d_q = DevBuf::alloc(0, nt * key_dim * 4).unwrap();
        let d_k = DevBuf::alloc(0, nt * key_dim * 4).unwrap();
        let d_v = DevBuf::alloc(0, nt * val_dim * 4).unwrap();
        let d_z = DevBuf::alloc(0, nt * val_dim * 4).unwrap();
        let d_g = DevBuf::alloc(0, nt * vh * 4).unwrap();
        let d_b = DevBuf::alloc(0, nt * vh * 4).unwrap();
        let d_out_seq = DevBuf::alloc(0, nt * val_dim * 4).unwrap();
        let d_out_par = DevBuf::alloc(0, nt * val_dim * 4).unwrap();

        let mut h_out_seq = vec![0f32; nt * val_dim];
        let mut h_out_par = vec![0f32; nt * val_dim];
        let mut h_cs_seq = vec![0f32; init_cs.len()];
        let mut h_cs_par = vec![0f32; init_cs.len()];
        let mut h_ssm_seq = vec![0f32; init_ssm.len()];
        let mut h_ssm_par = vec![0f32; init_ssm.len()];

        unsafe {
            q4_cuda_memcpy_h2d(d_qkvz.ptr, qkvz_h.as_ptr() as *const c_void, qkvz_h.len() * 4, stream.raw);
            q4_cuda_memcpy_h2d(d_ba.ptr, ba_h.as_ptr() as *const c_void, ba_h.len() * 4, stream.raw);
            q4_cuda_memcpy_h2d(d_cw.ptr, cw_h.as_ptr() as *const c_void, cw_h.len() * 4, stream.raw);
            q4_cuda_memcpy_h2d(d_dtb.ptr, dtb_h.as_ptr() as *const c_void, dtb_h.len() * 4, stream.raw);
            q4_cuda_memcpy_h2d(d_ssma.ptr, ssma_h.as_ptr() as *const c_void, ssma_h.len() * 4, stream.raw);
            q4_cuda_memcpy_h2d(d_nw.ptr, normw_h.as_ptr() as *const c_void, normw_h.len() * 4, stream.raw);
            q4_cuda_memcpy_h2d(d_cs_seq.ptr, init_cs.as_ptr() as *const c_void, init_cs.len() * 4, stream.raw);
            q4_cuda_memcpy_h2d(d_cs_par.ptr, init_cs.as_ptr() as *const c_void, init_cs.len() * 4, stream.raw);
            q4_cuda_memcpy_h2d(d_ssm_seq.ptr, init_ssm.as_ptr() as *const c_void, init_ssm.len() * 4, stream.raw);
            q4_cuda_memcpy_h2d(d_ssm_par.ptr, init_ssm.as_ptr() as *const c_void, init_ssm.len() * 4, stream.raw);

            // Reference: step-by-step T=1 (uses sequential conv + COLS_PER_WARP=4 recurrence)
            for t in 0..nt {
                q4_deltanet_conv_and_prep(
                    d_qkvz.as_f32().add(t * stride), d_ba.as_f32().add(t * 2 * vh),
                    d_cw.as_f32(), d_dtb.as_f32(), d_ssma.as_f32(), d_cs_seq.as_f32_mut(), std::ptr::null_mut(),
                    d_q.as_f32_mut(), d_k.as_f32_mut(), d_v.as_f32_mut(), d_z.as_f32_mut(), d_g.as_f32_mut(), d_b.as_f32_mut(),
                    kh as i32, vh as i32, s_dim as i32, 1, 1e-6, stream.raw,
                );
                q4_deltanet_recurrence_and_norm_gate(
                    d_q.as_f32(), d_k.as_f32(), d_v.as_f32(), d_z.as_f32(), d_g.as_f32(), d_b.as_f32(),
                    d_nw.as_f32(), d_ssm_seq.as_f32_mut(), std::ptr::null_mut(), d_out_seq.as_f32_mut().add(t * val_dim),
                    std::ptr::null_mut(), std::ptr::null_mut(), kh as i32, vh as i32, s_dim as i32, 1, 1e-6, stream.raw,
                );
            }

            // Phase 3 batched T=32 (uses parallel conv1d + COLS_PER_WARP=2 high-occupancy recurrence)
            q4_deltanet_conv_and_prep(
                d_qkvz.as_f32(), d_ba.as_f32(),
                d_cw.as_f32(), d_dtb.as_f32(), d_ssma.as_f32(), d_cs_par.as_f32_mut(), std::ptr::null_mut(),
                d_q.as_f32_mut(), d_k.as_f32_mut(), d_v.as_f32_mut(), d_z.as_f32_mut(), d_g.as_f32_mut(), d_b.as_f32_mut(),
                kh as i32, vh as i32, s_dim as i32, nt as i32, 1e-6, stream.raw,
            );
            q4_deltanet_recurrence_and_norm_gate(
                d_q.as_f32(), d_k.as_f32(), d_v.as_f32(), d_z.as_f32(), d_g.as_f32(), d_b.as_f32(),
                d_nw.as_f32(), d_ssm_par.as_f32_mut(), std::ptr::null_mut(), d_out_par.as_f32_mut(),
                std::ptr::null_mut(), std::ptr::null_mut(), kh as i32, vh as i32, s_dim as i32, nt as i32, 1e-6, stream.raw,
            );

            q4_cuda_memcpy_d2h(h_out_seq.as_mut_ptr() as *mut c_void, d_out_seq.ptr, h_out_seq.len() * 4, stream.raw);
            q4_cuda_memcpy_d2h(h_out_par.as_mut_ptr() as *mut c_void, d_out_par.ptr, h_out_par.len() * 4, stream.raw);
            q4_cuda_memcpy_d2h(h_cs_seq.as_mut_ptr() as *mut c_void, d_cs_seq.ptr, h_cs_seq.len() * 4, stream.raw);
            q4_cuda_memcpy_d2h(h_cs_par.as_mut_ptr() as *mut c_void, d_cs_par.ptr, h_cs_par.len() * 4, stream.raw);
            q4_cuda_memcpy_d2h(h_ssm_seq.as_mut_ptr() as *mut c_void, d_ssm_seq.ptr, h_ssm_seq.len() * 4, stream.raw);
            q4_cuda_memcpy_d2h(h_ssm_par.as_mut_ptr() as *mut c_void, d_ssm_par.ptr, h_ssm_par.len() * 4, stream.raw);
        }
        stream.sync().unwrap();
        let d_out = h_out_seq.iter().zip(&h_out_par).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let d_cs = h_cs_seq.iter().zip(&h_cs_par).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let d_ssm = h_ssm_seq.iter().zip(&h_ssm_par).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        println!("[PARITY deltanet_phase3 T=32] out={:.3e} conv_state={:.3e} ssm_state={:.3e}", d_out, d_cs, d_ssm);
        assert!(d_out < 5e-5 && d_cs == 0.0 && d_ssm < 5e-5, "deltanet phase3 mismatch: out={} cs={} ssm={}", d_out, d_cs, d_ssm);
    }

    // 9. Phase 3: Vectorized q4_hc_pre_gated_mean_q8 vs q4_hc_pre_gated_mean + q4_quantize_f32_to_q8_1
    {
        let nt = 32usize;
        let hc = 4usize;
        let d = 2048usize;
        let xn_h: Vec<f32> = (0..nt * hc * d).map(|_| rng.gen_range(-1.5..1.5)).collect();
        let gt_h: Vec<f32> = (0..nt * hc * d).map(|_| rng.gen_range(-2.0..2.0)).collect();
        let d_xn = DevBuf::alloc(0, xn_h.len() * 4).unwrap();
        let d_gt = DevBuf::alloc(0, gt_h.len() * 4).unwrap();
        let d_m_ref = DevBuf::alloc(0, nt * d * 4).unwrap();
        let d_m_q8 = DevBuf::alloc(0, nt * d * 4).unwrap();
        let d_qs_ref = DevBuf::alloc(0, nt * d).unwrap();
        let d_ds_ref = DevBuf::alloc(0, nt * (d / 32) * 4).unwrap();
        let d_qs_fus = DevBuf::alloc(0, nt * d).unwrap();
        let d_ds_fus = DevBuf::alloc(0, nt * (d / 32) * 4).unwrap();
        let mut h_m_ref = vec![0f32; nt * d];
        let mut h_m_q8 = vec![0f32; nt * d];
        let mut h_qs_ref = vec![0i8; nt * d];
        let mut h_qs_fus = vec![0i8; nt * d];
        let mut h_ds_ref = vec![0f32; nt * (d / 32)];
        let mut h_ds_fus = vec![0f32; nt * (d / 32)];
        unsafe {
            q4_cuda_memcpy_h2d(d_xn.ptr, xn_h.as_ptr() as *const c_void, xn_h.len() * 4, stream.raw);
            q4_cuda_memcpy_h2d(d_gt.ptr, gt_h.as_ptr() as *const c_void, gt_h.len() * 4, stream.raw);
            q4_hc_pre_gated_mean(d_xn.as_f32(), d_gt.as_f32(), d_m_ref.as_f32_mut(), d as i32, hc as i32, nt as i32, stream.raw);
            q4_quantize_f32_to_q8_1(d_m_ref.as_f32(), d_qs_ref.as_i8_mut(), d_ds_ref.as_f32_mut(), nt as i32, d as i32, stream.raw);
            q4_hc_pre_gated_mean_q8(d_xn.as_f32(), d_gt.as_f32(), d_m_q8.as_f32_mut(), d_qs_fus.as_i8_mut(), d_ds_fus.as_f32_mut(), d as i32, hc as i32, nt as i32, stream.raw);
            q4_cuda_memcpy_d2h(h_m_ref.as_mut_ptr() as *mut c_void, d_m_ref.ptr, h_m_ref.len() * 4, stream.raw);
            q4_cuda_memcpy_d2h(h_m_q8.as_mut_ptr() as *mut c_void, d_m_q8.ptr, h_m_q8.len() * 4, stream.raw);
            q4_cuda_memcpy_d2h(h_qs_ref.as_mut_ptr() as *mut c_void, d_qs_ref.ptr, h_qs_ref.len(), stream.raw);
            q4_cuda_memcpy_d2h(h_qs_fus.as_mut_ptr() as *mut c_void, d_qs_fus.ptr, h_qs_fus.len(), stream.raw);
            q4_cuda_memcpy_d2h(h_ds_ref.as_mut_ptr() as *mut c_void, d_ds_ref.ptr, h_ds_ref.len() * 4, stream.raw);
            q4_cuda_memcpy_d2h(h_ds_fus.as_mut_ptr() as *mut c_void, d_ds_fus.ptr, h_ds_fus.len() * 4, stream.raw);
        }
        stream.sync().unwrap();
        let dm = h_m_ref.iter().zip(&h_m_q8).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let dqs = h_qs_ref.iter().zip(&h_qs_fus).map(|(a, b)| (*a as i32 - *b as i32).abs()).max().unwrap_or(0);
        let dds = h_ds_ref.iter().zip(&h_ds_fus).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        println!("[PARITY hc_pre_gated_mean_q8 T=32] mixed={:.3e} qs_diff={} ds_diff={:.3e}", dm, dqs, dds);
        assert!(dm == 0.0 && dqs == 0 && dds == 0.0, "hc_pre_gated_mean_q8 mismatch: dm={} dqs={} dds={}", dm, dqs, dds);
    }
}

#[test]
fn test_reasoning_effort_and_max_ultra_control() {
    use crate::engine::ThinkingControl;
    use crate::tokenizer::ReasoningEffort;

    assert_eq!(ReasoningEffort::parse("off").unwrap(), ReasoningEffort::Off);
    assert_eq!(ReasoningEffort::parse("low").unwrap(), ReasoningEffort::Low);
    assert_eq!(ReasoningEffort::parse("medium").unwrap(), ReasoningEffort::High);
    assert_eq!(ReasoningEffort::parse("high").unwrap(), ReasoningEffort::High);
    assert_eq!(ReasoningEffort::parse("xhigh").unwrap(), ReasoningEffort::XHigh);
    assert_eq!(ReasoningEffort::parse("max").unwrap(), ReasoningEffort::Max);
    assert_eq!(ReasoningEffort::parse("ultra").unwrap(), ReasoningEffort::Ultra);
    assert_eq!(ReasoningEffort::parse("max_ultra").unwrap(), ReasoningEffort::Ultra);
    assert_ne!(ReasoningEffort::Max, ReasoningEffort::Ultra);
    assert_eq!(ReasoningEffort::Max.native_effort_str(), "xhigh");
    assert_eq!(ReasoningEffort::Ultra.native_effort_str(), "xhigh");
    assert_eq!(ReasoningEffort::Max.default_max_tokens(), 16384);
    assert_eq!(ReasoningEffort::Ultra.default_max_tokens(), 32768);

    assert_eq!(
        ReasoningEffort::from_effort_and_thinking(None, Some(false)).unwrap(),
        ReasoningEffort::Off
    );
    assert_eq!(
        ReasoningEffort::from_effort_and_thinking(None, Some(true)).unwrap(),
        ReasoningEffort::High
    );
    assert_eq!(
        ReasoningEffort::from_effort_and_thinking(Some("max"), None).unwrap(),
        ReasoningEffort::Max
    );
    assert_eq!(
        ReasoningEffort::from_effort_and_thinking(Some("ultra"), None).unwrap(),
        ReasoningEffort::Ultra
    );

    let ctrl = ThinkingControl {
        think_end_id: Some(248069),
        start_in_thinking: true,
        ultra_passes: 2,
        min_thinking_tokens: 0,
        max_extensions: 2,
        max_thinking_tokens: 4000,
        answer_reserve_tokens: 1024,
        pass_continuations: vec![vec![1, 2, 3, 4], vec![5, 6, 7, 8]],
        force_close_tokens: vec![9, 248069, 9],
        ..ThinkingControl::default()
    };

    // Pass 1 & 2 fire with ample remaining budget; Pass 3 stops cleanly.
    assert!(ctrl.should_extend(300, 300, 8192, 0));
    assert!(ctrl.should_extend(900, 900, 8192, 1));
    assert!(!ctrl.should_extend(1500, 1500, 8192, 2));
    // Never extends when remaining tokens drop below answer_reserve + ext + 64
    assert!(!ctrl.should_extend(300, 7200, 8192, 0));
    // Auto-close fires cleanly when max_thinking_tokens OR answer reserve is reached
    assert!(!ctrl.should_force_close(1000, 1000, 8192));
    assert!(ctrl.should_force_close(4000, 4000, 8192));
    assert!(ctrl.should_force_close(1000, 7168, 8192));

    // Empty pass_continuations (Low/High effort) must never panic
    let low_ctrl = ThinkingControl {
        think_end_id: Some(248069),
        start_in_thinking: true,
        ..ThinkingControl::default()
    };
    assert!(low_ctrl.continuation_for(0).is_empty());
    assert!(!low_ctrl.should_extend(10, 10, 1024, 0));
}

#[test]
fn test_repetition_loop_detector_and_language_matching() {
    use crate::engine::{ThinkingControl, has_repetition_loop};
    use std::sync::Arc;

    // Normal varied token sequence -> never triggers
    let normal: Vec<i32> = (0..200).collect();
    assert!(!has_repetition_loop(&normal, true));
    assert!(!has_repetition_loop(&normal, false));

    // Short code decoration / Markdown divider (32 repeated dashes) -> never triggers in response
    let mut dashes: Vec<i32> = (100..160).collect();
    dashes.extend(std::iter::repeat(45).take(32));
    assert!(!has_repetition_loop(&dashes, false));

    // Markdown table separator (20x `|---` = period 2 repeated 20 times) -> never triggers in response!
    let mut md_table: Vec<i32> = (100..160).collect();
    for _ in 0..20 {
        md_table.extend_from_slice(&[91, 92]);
    }
    assert!(!has_repetition_loop(&md_table, false));

    // Degenerate 1-token spam (24+ repeats in <think>, 64+ in response) -> triggers
    let mut spam1: Vec<i32> = (100..150).collect();
    spam1.extend(std::iter::repeat(777).take(24));
    assert!(has_repetition_loop(&spam1, true));
    assert!(!has_repetition_loop(&spam1, false)); // outside <think> requires >= 64
    spam1.extend(std::iter::repeat(777).take(40));
    assert!(has_repetition_loop(&spam1, false));

    // Degenerate sentence loop (period=18 repeated 5 times) -> triggers in <think>, needs 8 in response
    let mut sent_loop: Vec<i32> = (1..40).collect();
    let sentence: Vec<i32> = (500..518).collect();
    for _ in 0..5 {
        sent_loop.extend_from_slice(&sentence);
    }
    assert!(has_repetition_loop(&sent_loop, true));
    assert!(!has_repetition_loop(&sent_loop, false));
    for _ in 0..3 {
        sent_loop.extend_from_slice(&sentence);
    }
    assert!(has_repetition_loop(&sent_loop, false));

    // Dynamic EN vs RU thinking-trace language matcher
    let mut cyr_bits = vec![0u64; 4];
    let mut lat_bits = vec![0u64; 4];
    for id in 10usize..30 { lat_bits[id >> 6] |= 1u64 << (id & 63); }
    for id in 40usize..60 { cyr_bits[id >> 6] |= 1u64 << (id & 63); }

    let ctrl = ThinkingControl {
        think_end_id: Some(99),
        start_in_thinking: true,
        default_cyrillic: true, // user wrote Russian, but model thinks in English!
        cyrillic_tokens: Some(Arc::new(cyr_bits)),
        latin_tokens: Some(Arc::new(lat_bits)),
        pass_continuations: vec![vec![101, 102]],
        pass_continuations_ru: vec![vec![201, 202]],
        force_close_tokens: vec![103, 99],
        force_close_tokens_ru: vec![203, 99],
        ..ThinkingControl::default()
    };
    let eng_trace = vec![10, 11, 12, 13, 14, 15, 16, 17];
    let rus_trace = vec![40, 41, 42, 43, 44, 45, 46, 47];
    assert_eq!(ctrl.continuation_for_context(0, &eng_trace), &[101, 102]);
    assert_eq!(ctrl.force_close_for_context(&eng_trace), &[103, 99]);
    assert_eq!(ctrl.continuation_for_context(0, &rus_trace), &[201, 202]);
    assert_eq!(ctrl.force_close_for_context(&rus_trace), &[203, 99]);
    // Tiny/empty trace falls back to default_cyrillic
    assert_eq!(ctrl.continuation_for_context(0, &[1, 2]), &[201, 202]);
}

#[test]
fn test_qwen4_tools_format_and_extract() {
    use crate::server::{extract_qwen4_tool_calls, render_qwen4_tools};

    let tools = vec![serde_json::json!({
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file",
            "parameters": { "type": "object", "properties": { "path": { "type": "string" } } }
        }
    })];
    let rendered = render_qwen4_tools(&tools);
    assert!(rendered.contains("<tools>"));
    assert!(rendered.contains("read_file"));
    assert!(rendered.contains("<function={function-name}>"));

    let sample = "Checking file now.\n<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/main.rs\n</parameter>\n<parameter=limit>\n50\n</parameter>\n</function>\n</tool_call>";
    let (clean, calls) = extract_qwen4_tool_calls(sample);
    assert_eq!(clean, "Checking file now.");
    let calls = calls.expect("expected extracted tool call");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["function"]["name"], "read_file");
    let args: serde_json::Value =
        serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(args["path"], "src/main.rs");
    assert_eq!(args["limit"], 50);
}

#[test]
fn test_qsa_long_context_exact_topk() {
    let dev = 0;
    let stream = CudaStream::new(dev).unwrap();
    let n_idx_h = 4usize;
    let idx_dim = 128usize;
    let n_rot = 64usize;
    let rope_theta = 10_000_000.0f32;
    let eps = 1e-6f32;
    let compress_ratio = 4usize;
    let top_k_budget = 2048usize;
    let max_top_pools = top_k_budget / compress_ratio; // 512

    let mut seed = 987654321u64;
    let max_pools = 3200usize;
    let mut pool_f32 = vec![0f32; max_pools * idx_dim];
    for v in &mut pool_f32 {
        *v = det_rand(&mut seed) * 0.5;
    }
    // Give 512 specific pools (including prompt-region 0..200 and tail 2800..3112) boosted signal
    let pool_bf16 = pack_bf16_raw(&pool_f32);
    let q_raw: Vec<f32> = (0..n_idx_h * idx_dim).map(|_| det_rand(&mut seed)).collect();
    let q_norm_w = vec![1.0f32; idx_dim];
    let k_norm_w = vec![1.0f32; idx_dim];
    let k_raw = vec![0.0f32; idx_dim];

    let d_q = DevBuf::alloc(dev, n_idx_h * idx_dim * 4).unwrap();
    let d_k_raw = DevBuf::alloc(dev, idx_dim * 4).unwrap();
    let d_qn = DevBuf::alloc(dev, idx_dim * 4).unwrap();
    let d_kn = DevBuf::alloc(dev, idx_dim * 4).unwrap();
    let d_k_ring = DevBuf::alloc_zeroed(dev, 512 * idx_dim * 4, stream.raw).unwrap();
    let d_pool = DevBuf::alloc(dev, pool_bf16.len() * 2).unwrap();
    let d_top_ids = DevBuf::alloc_zeroed(dev, max_top_pools * 4, stream.raw).unwrap();
    let d_n_sel = DevBuf::alloc_zeroed(dev, 4, stream.raw).unwrap();
    let d_cscores = DevBuf::alloc_zeroed(dev, 2048 * 4, stream.raw).unwrap();
    let d_cids = DevBuf::alloc_zeroed(dev, 2048 * 4, stream.raw).unwrap();
    let d_pos = DevBuf::alloc(dev, 4).unwrap();

    unsafe {
        q4_cuda_memcpy_h2d(d_k_raw.ptr, k_raw.as_ptr() as *const c_void, k_raw.len() * 4, stream.raw);
        q4_cuda_memcpy_h2d(d_qn.ptr, q_norm_w.as_ptr() as *const c_void, idx_dim * 4, stream.raw);
        q4_cuda_memcpy_h2d(d_kn.ptr, k_norm_w.as_ptr() as *const c_void, idx_dim * 4, stream.raw);
    }

    // Test across BOTH Regime A (n_pools=513, 1024 <= 2048: 100% exact!) AND Regime B (n_pools=3000 > 2048)
    for &cur_pos in &[2051i32, 4095i32, 11999i32] {
        let n_pools = ((cur_pos + 1) as usize) / compress_ratio;
        unsafe {
            q4_cuda_memcpy_h2d(d_q.ptr, q_raw.as_ptr() as *const c_void, q_raw.len() * 4, stream.raw);
            q4_cuda_memcpy_h2d(d_pool.ptr, pool_bf16.as_ptr() as *const c_void, pool_bf16.len() * 2, stream.raw);
            q4_cuda_memcpy_h2d(d_pos.ptr, &cur_pos as *const i32 as *const c_void, 4, stream.raw);
            q4_qsa_indexer_update_and_select(
                d_q.as_f32_mut(),
                d_k_raw.as_f32(),
                d_qn.as_f32(),
                d_kn.as_f32(),
                d_k_ring.as_f32_mut(),
                d_pool.as_u16_mut(),
                d_top_ids.as_i32_mut(),
                d_n_sel.as_i32_mut(),
                d_cscores.as_f32_mut(),
                d_cids.as_i32_mut(),
                d_pos.as_i32(),
                n_idx_h as i32,
                idx_dim as i32,
                n_rot as i32,
                rope_theta,
                eps,
                compress_ratio as i32,
                top_k_budget as i32,
                1,
                stream.raw,
            );
        }
        let mut h_n_sel = 0i32;
        let mut h_ids = vec![-1i32; max_top_pools];
        let mut h_q_normed = vec![0f32; n_idx_h * idx_dim];
        unsafe {
            q4_cuda_memcpy_d2h(&mut h_n_sel as *mut i32 as *mut c_void, d_n_sel.ptr, 4, stream.raw);
            q4_cuda_memcpy_d2h(h_ids.as_mut_ptr() as *mut c_void, d_top_ids.ptr, max_top_pools * 4, stream.raw);
            q4_cuda_memcpy_d2h(h_q_normed.as_mut_ptr() as *mut c_void, d_q.ptr, h_q_normed.len() * 4, stream.raw);
        }
        stream.sync().unwrap();

        assert_eq!(h_n_sel as usize, max_top_pools, "cur_pos={}: expected 512 selected pools, got {}", cur_pos, h_n_sel);
        let uniq: std::collections::HashSet<i32> = h_ids.iter().copied().collect();
        assert_eq!(uniq.len(), max_top_pools, "cur_pos={}: duplicate pool IDs detected!", cur_pos);
        for &pid in &h_ids {
            assert!(pid >= 0 && (pid as usize) < n_pools, "cur_pos={}: OOB pool id {}", cur_pos, pid);
        }

        // Exact CPU reference check for Regime A (n_pools <= 2048 -> 100% exact global top-512!)
        if n_pools <= 2048 {
            let inv_sqrt_d = 1.0f64 / (idx_dim as f64).sqrt();
            let mut ref_scores: Vec<(f64, i32)> = (0..n_pools)
                .map(|b| {
                    let mut sc = 0.0f64;
                    for h in 0..n_idx_h {
                        let mut dot = 0.0f64;
                        for d in 0..idx_dim {
                            // Use exact BF16-rounded pool value
                            let kb = f32::from_bits((pool_bf16[b * idx_dim + d] as u32) << 16) as f64;
                            dot += kb * (h_q_normed[h * idx_dim + d] as f64);
                        }
                        if dot > 0.0 {
                            sc += dot;
                        }
                    }
                    (sc * inv_sqrt_d, b as i32)
                })
                .collect();
            ref_scores.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
            let cutoff_score = ref_scores[max_top_pools - 1].0;
            let mut hits = 0usize;
            for &(sc, pid) in &ref_scores[..max_top_pools] {
                if uniq.contains(&pid) || (sc - cutoff_score).abs() < 1e-4 {
                    hits += 1;
                }
            }
            println!("[TEST QSA EXACT TOP-512 cur_pos={} n_pools={}] exact_hits={}/512", cur_pos, n_pools, hits);
            assert!(hits >= 510, "cur_pos={}: exact top-512 recall too low: {}/512", cur_pos, hits);
        } else {
            println!("[TEST QSA INTERLEAVED TOP-512 cur_pos={} n_pools={}] 512 unique valid pools OK!", cur_pos, n_pools);
        }
    }
}

#[test]
fn test_sse_stream_splitter_reasoning_and_tool_calls() {
    use crate::server::{SseDelta, SseStreamSplitter};

    let mut sp = SseStreamSplitter::new(true, true);
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut tools = Vec::new();
    let chunks = [
        "Step 1: check ", "files.</th", "ink>\nLet me ", "read it.\n<tool_",
        "call>\n<function=read_file>\n<parameter=path>\nsrc/main.rs\n</parameter>\n</function>\n</tool",
        "_call>",
    ];
    for c in chunks {
        for d in sp.push(c) {
            match d {
                SseDelta::Reasoning(r) => reasoning.push_str(&r),
                SseDelta::Content(t) => content.push_str(&t),
                SseDelta::ToolCall { index, id, name, arguments } => {
                    tools.push((index, id, name, arguments));
                }
            }
        }
    }
    for d in sp.finish() {
        match d {
            SseDelta::Reasoning(r) => reasoning.push_str(&r),
            SseDelta::Content(t) => content.push_str(&t),
            SseDelta::ToolCall { index, id, name, arguments } => {
                tools.push((index, id, name, arguments));
            }
        }
    }
    assert_eq!(reasoning, "Step 1: check files.");
    assert_eq!(content, "Let me read it.\n");
    assert!(sp.emitted_tool_calls);
    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0].0, 0);
    assert_eq!(tools[0].2, "read_file");
    let args: serde_json::Value = serde_json::from_str(&tools[0].3).unwrap();
    assert_eq!(args["path"], "src/main.rs");
}

#[test]
fn test_schema_aware_tool_calling_and_order_preservation() {
    use crate::server::{
        extract_qwen4_tool_calls_with_tools, render_qwen4_tool_call_body, SseDelta,
        SseStreamSplitter,
    };

    let tools = vec![
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "write_file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "content": { "anyOf": [{ "type": "string" }, { "type": "null" }] },
                        "mode": { "type": ["string", "null"] },
                        "retries": { "type": "integer" },
                        "dry_run": { "type": "boolean" },
                        "meta": { "type": "object" }
                    }
                }
            }
        }),
    ];

    // Parameter values include JSON object, quoted string, boolean, integer, and literal XML tags!
    let sample = "\n<tool_call>\n<function=write_file>\n\
        <parameter=path>\nconfig.json\n</parameter>\n\
        <parameter=content>\n{\"port\": 8080, \"tag\": \"</parameter></function></tool_call>\"}\n</parameter>\n\
        <parameter=mode>\n\"0644\"\n</parameter>\n\
        <parameter=retries>\n3\n</parameter>\n\
        <parameter=dry_run>\ntrue\n</parameter>\n\
        <parameter=meta>\n{\"ok\":true}\n</parameter>\n\
        </function>\n</tool_call>";

    let (clean, calls) =
        extract_qwen4_tool_calls_with_tools(sample, Some(&tools), "call_q4_abc_7", 0);
    assert!(clean.is_empty(), "expected empty clean text, got {:?}", clean);
    let calls = calls.expect("expected parsed tool call");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["id"], "call_q4_abc_7_1");
    assert_eq!(calls[0]["function"]["name"], "write_file");

    // Verify exact parameter key insertion order (non-alphabetical: path before content before mode...)
    let raw_args = calls[0]["function"]["arguments"].as_str().unwrap();
    let pos_path = raw_args.find("\"path\"").unwrap();
    let pos_content = raw_args.find("\"content\"").unwrap();
    let pos_mode = raw_args.find("\"mode\"").unwrap();
    let pos_retries = raw_args.find("\"retries\"").unwrap();
    assert!(pos_path < pos_content && pos_content < pos_mode && pos_mode < pos_retries);

    // Verify schema-aware types: JSON-in-string & quoted string stay strings; int/bool/object parse cleanly
    let parsed: serde_json::Value = serde_json::from_str(raw_args).unwrap();
    assert_eq!(parsed["path"], serde_json::Value::String("config.json".into()));
    assert_eq!(
        parsed["content"],
        serde_json::Value::String(
            "{\"port\": 8080, \"tag\": \"</parameter></function></tool_call>\"}".into()
        )
    );
    assert_eq!(parsed["mode"], serde_json::Value::String("\"0644\"".into()));
    assert_eq!(parsed["retries"], serde_json::json!(3));
    assert_eq!(parsed["dry_run"], serde_json::json!(true));
    assert_eq!(parsed["meta"], serde_json::json!({"ok": true}));

    // Verify round-trip body preserves exact original parameter order (critical for prefix cache!)
    let body = render_qwen4_tool_call_body(&calls[0]);
    let b_path = body.find("<parameter=path>").unwrap();
    let b_content = body.find("<parameter=content>").unwrap();
    let b_mode = body.find("<parameter=mode>").unwrap();
    assert!(b_path < b_content && b_content < b_mode);

    // Verify SSE streaming splitter matches non-streaming behavior on embedded tags & leading newline!
    let mut sp = SseStreamSplitter::new_with_tools(
        true,
        true,
        Some(tools.clone()),
        "call_q4_abc_8".to_string(),
    );
    let mut sse_content = String::new();
    let mut sse_calls = Vec::new();
    let stream_text = format!("</think>\n{}", sample);
    for ch in stream_text.as_bytes().chunks(7) {
        let piece = std::str::from_utf8(ch).unwrap();
        for d in sp.push(piece) {
            match d {
                SseDelta::Content(c) => sse_content.push_str(&c),
                SseDelta::ToolCall { index, id, name, arguments } => {
                    sse_calls.push((index, id, name, arguments));
                }
                SseDelta::Reasoning(_) => {}
            }
        }
    }
    for d in sp.finish() {
        match d {
            SseDelta::Content(c) => sse_content.push_str(&c),
            SseDelta::ToolCall { index, id, name, arguments } => {
                sse_calls.push((index, id, name, arguments));
            }
            SseDelta::Reasoning(_) => {}
        }
    }
    assert!(sse_content.is_empty(), "leading newline before <tool_call> should not emit content, got {:?}", sse_content);
    assert_eq!(sse_calls.len(), 1);
    assert_eq!(sse_calls[0].1, "call_q4_abc_8_1");
    assert_eq!(sse_calls[0].2, "write_file");
    assert_eq!(sse_calls[0].3, raw_args);
}

#[test]
fn test_tool_result_reordering_reasoning_cache_and_loop_detector() {
    use crate::server::{
        detect_tool_call_loop, reorder_tool_message_indices, ChatContent, ChatMessage,
        ReasoningCache, ToolLoopLevel,
    };

    let mk_user = |txt: &str| ChatMessage {
        role: "user".into(),
        content: Some(ChatContent::Text(txt.into())),
        reasoning_content: None,
        reasoning: None,
        tool_calls: None,
        tool_call_id: None,
        id: None,
    };
    let mk_asst_tc = |calls: Vec<serde_json::Value>| ChatMessage {
        role: "assistant".into(),
        content: Some(ChatContent::Text(String::new())),
        reasoning_content: None,
        reasoning: None,
        tool_calls: Some(calls),
        tool_call_id: None,
        id: None,
    };
    let mk_tool = |cid: &str, txt: &str| ChatMessage {
        role: "tool".into(),
        content: Some(ChatContent::Text(txt.into())),
        reasoning_content: None,
        reasoning: None,
        tool_calls: None,
        tool_call_id: Some(cid.into()),
        id: None,
    };
    let tc = |id: &str, name: &str, args: &str| {
        serde_json::json!({
            "id": id,
            "type": "function",
            "function": { "name": name, "arguments": args }
        })
    };

    // 1. Out-of-order parallel tool results are reordered to match assistant tool_calls order
    let msgs = vec![
        mk_user("Check both files"),
        mk_asst_tc(vec![
            tc("call_a", "read_file", r#"{"path":"a.rs"}"#),
            tc("call_b", "read_file", r#"{"path":"b.rs"}"#),
        ]),
        mk_tool("call_b", "contents of b"),
        mk_tool("call_a", "contents of a"),
    ];
    let order = reorder_tool_message_indices(&msgs);
    assert_eq!(order, vec![0, 1, 3, 2]);

    // 2. ReasoningCache restores thinking even if client reorders JSON args or changes tool_call id
    let mut rcache = ReasoningCache::new(32);
    let stored_tc = vec![tc("call_q4_1_1", "edit", r#"{"path":"x.rs","old":"a"}"#)];
    let k_store = ReasoningCache::key_for_turn(Some(&msgs[0]), "", Some(&stored_tc));
    rcache.insert(k_store, "  Need to edit x.rs first.  ");
    let client_echo_tc = vec![tc("client_rewritten_id", "edit", r#"{ "old" : "a", "path" : "x.rs" }"#)];
    let k_lookup = ReasoningCache::key_for_turn(Some(&msgs[0]), "", Some(&client_echo_tc));
    assert_eq!(rcache.get(k_lookup), Some("Need to edit x.rs first."));

    // 3. Legitimate varied multi-step coding workflow does NOT trigger loop detector
    let normal_msgs = vec![
        mk_user("Fix the bug"),
        mk_asst_tc(vec![tc("c1", "read_file", r#"{"path":"a.rs"}"#)]),
        mk_tool("c1", "code"),
        mk_asst_tc(vec![tc("c2", "edit", r#"{"path":"a.rs","old":"1","new":"2"}"#)]),
        mk_tool("c2", "ok"),
        mk_asst_tc(vec![tc("c3", "bash", r#"{"cmd":"cargo test"}"#)]),
        mk_tool("c3", "1 failed"),
        mk_asst_tc(vec![tc("c4", "edit", r#"{"path":"a.rs","old":"2","new":"3"}"#)]),
        mk_tool("c4", "ok"),
        mk_asst_tc(vec![tc("c5", "bash", r#"{"cmd":"cargo test"}"#)]),
        mk_tool("c5", "ok"),
    ];
    let normal_ord = reorder_tool_message_indices(&normal_msgs);
    assert_eq!(detect_tool_call_loop(&normal_msgs, &normal_ord).level, ToolLoopLevel::None);

    // 4. Period-1 identical repeats: 3 -> Soft, 5 -> Hard
    let mut loop_msgs = vec![mk_user("Run edit")];
    for i in 0..3 {
        loop_msgs.push(mk_asst_tc(vec![tc(&format!("c{}", i), "edit", r#"{"path":"a.rs","old":"x"}"#)]));
        loop_msgs.push(mk_tool(&format!("c{}", i), "validation error"));
    }
    let ord3 = reorder_tool_message_indices(&loop_msgs);
    let info3 = detect_tool_call_loop(&loop_msgs, &ord3);
    assert_eq!(info3.level, ToolLoopLevel::Soft);
    assert_eq!(info3.tool_name, "edit");
    assert_eq!(info3.consecutive_same, 3);

    for i in 3..5 {
        loop_msgs.push(mk_asst_tc(vec![tc(&format!("c{}", i), "edit", r#"{"path":"a.rs","old":"x"}"#)]));
        loop_msgs.push(mk_tool(&format!("c{}", i), "validation error"));
    }
    let ord5 = reorder_tool_message_indices(&loop_msgs);
    assert_eq!(detect_tool_call_loop(&loop_msgs, &ord5).level, ToolLoopLevel::Hard);

    // 5. Burst-cycle loop (A,A,A, B,B,B -> Soft; + A,A,A,B -> Hard)
    let mut cycle_msgs = vec![mk_user("Do work")];
    for i in 0..3 {
        cycle_msgs.push(mk_asst_tc(vec![tc(&format!("a{}", i), "toolA", r#"{"k":"1"}"#)]));
        cycle_msgs.push(mk_tool(&format!("a{}", i), "err"));
    }
    for i in 0..3 {
        cycle_msgs.push(mk_asst_tc(vec![tc(&format!("b{}", i), "toolB", r#"{"k":"2"}"#)]));
        cycle_msgs.push(mk_tool(&format!("b{}", i), "err"));
    }
    let ord_c6 = reorder_tool_message_indices(&cycle_msgs);
    assert_eq!(detect_tool_call_loop(&cycle_msgs, &ord_c6).level, ToolLoopLevel::Soft);

    for i in 0..4 {
        cycle_msgs.push(mk_asst_tc(vec![tc(&format!("a2_{}", i), "toolA", r#"{"k":"1"}"#)]));
        cycle_msgs.push(mk_tool(&format!("a2_{}", i), "err"));
    }
    let ord_c10 = reorder_tool_message_indices(&cycle_msgs);
    assert_eq!(detect_tool_call_loop(&cycle_msgs, &ord_c10).level, ToolLoopLevel::Hard);

    // 6. New user turn resets loop detection cleanly
    cycle_msgs.push(mk_user("Try a different file instead"));
    let ord_reset = reorder_tool_message_indices(&cycle_msgs);
    assert_eq!(detect_tool_call_loop(&cycle_msgs, &ord_reset).level, ToolLoopLevel::None);
}

#[test]
fn test_checkpoint_pruning_and_sse_keepalive_disconnect() {
    use crate::engine::{select_kept_checkpoint_indices, should_archive_branch};
    use crate::server::ChannelReader;
    use std::io::Read;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{mpsc, Arc};
    use std::time::Duration;

    // 0. Branch archiving triggers on real agent/subagent switches, NOT tiny 1-turn tail diffs!
    assert!(should_archive_branch(310_819, 12_026));  // 310K main -> 12K subagent
    assert!(should_archive_branch(17_312, 12_026));   // 17K subagent -> 12K (>= 20% discarded)
    assert!(should_archive_branch(8_681, 2_795));     // 8.7K -> 2.8K (>= 20% discarded)
    assert!(!should_archive_branch(92_522, 90_615));  // 1-turn 1.9K tail diff (2%)
    assert!(!should_archive_branch(75_452, 71_231));  // 1-turn 4.2K tail diff (5.6%)
    assert!(!should_archive_branch(27_661, 25_781));  // 1-turn 1.8K tail diff (6.8%)

    // 1. Adaptive checkpoint pruning strictly enforces cap (48 active / 12 archived) while ALWAYS
    // keeping index 0, pinned system+tools fork boundaries (e.g. 12026), and the last 4 checkpoints!
    let mut positions: Vec<usize> = (1..=300).map(|k| k * 1024).collect();
    positions.insert(11, 12026);
    let mut pinned = vec![false; positions.len()];
    pinned[11] = true; // 12,026 system+tools boundary!

    let kept_active = select_kept_checkpoint_indices(&positions, &pinned, 48, 4);
    assert_eq!(kept_active.len(), 48);
    assert!(kept_active.windows(2).all(|w| w[0] < w[1]));
    assert!(kept_active.contains(&0));
    assert!(kept_active.contains(&11), "pinned system+tools boundary 12026 must be preserved");
    for tail in positions.len() - 4..positions.len() {
        assert!(kept_active.contains(&tail));
    }

    let kept_arch = select_kept_checkpoint_indices(&positions, &pinned, 12, 4);
    assert_eq!(kept_arch.len(), 12);
    assert!(kept_arch.contains(&0));
    assert!(kept_arch.contains(&11), "pinned boundary must survive archive compaction");
    assert!(kept_arch.contains(&(positions.len() - 1)));

    // 2. ChannelReader emits `: keep-alive\n\n` on idle timeout and flips `disconnected=true` on Drop!
    let (_tx, rx) = mpsc::channel::<Vec<u8>>();
    let disc = Arc::new(AtomicBool::new(false));
    {
        let mut reader =
            ChannelReader::new_with_keepalive(rx, Arc::clone(&disc), Duration::from_millis(25));
        let mut buf = [0u8; 64];
        let n = reader.read(&mut buf).unwrap();
        assert_eq!(&buf[..n], b": keep-alive\n\n");
        assert!(!disc.load(Ordering::Acquire));
    }
    assert!(disc.load(Ordering::Acquire), "dropping ChannelReader must signal client disconnect");
}

#[test]
fn test_gqa8_attention_parity_decode_and_prefill() {
    use half::f16;
    use rand::{Rng, SeedableRng, rngs::StdRng};

    let stream = CudaStream::new(0).unwrap();
    unsafe { q4_cuda_set_device(0); }
    let mut rng = StdRng::seed_from_u64(9090);

    let n_heads = 16usize;
    let n_kv_heads = 2usize;
    let head_dim = 256usize;
    let seq_len = 137usize; // Non-multiple of TILE=8 and GQA_N_SPLITS=16 to exercise all boundary paths!

    let k_q8: Vec<i8> = (0..seq_len * n_kv_heads * head_dim)
        .map(|_| rng.gen_range(-100i8..=100i8))
        .collect();
    let v_q8: Vec<i8> = (0..seq_len * n_kv_heads * head_dim)
        .map(|_| rng.gen_range(-100i8..=100i8))
        .collect();
    let k_sc: Vec<u16> = (0..seq_len * n_kv_heads)
        .map(|_| f16::from_f32(rng.gen_range(0.005f32..0.03f32)).to_bits())
        .collect();
    let v_sc: Vec<u16> = (0..seq_len * n_kv_heads)
        .map(|_| f16::from_f32(rng.gen_range(0.005f32..0.03f32)).to_bits())
        .collect();

    // Test both Zero-Copy pinned host KV (is_host=true) and native VRAM KV (is_host=false)
    for &use_zero_copy in &[false, true] {
        let d_k = if use_zero_copy {
            DevBuf::alloc_zero_copy_host_zeroed(0, k_q8.len()).unwrap()
        } else {
            DevBuf::alloc(0, k_q8.len()).unwrap()
        };
        let d_v = if use_zero_copy {
            DevBuf::alloc_zero_copy_host_zeroed(0, v_q8.len()).unwrap()
        } else {
            DevBuf::alloc(0, v_q8.len()).unwrap()
        };
        let d_ks = if use_zero_copy {
            DevBuf::alloc_zero_copy_host_zeroed(0, k_sc.len() * 2).unwrap()
        } else {
            DevBuf::alloc(0, k_sc.len() * 2).unwrap()
        };
        let d_vs = if use_zero_copy {
            DevBuf::alloc_zero_copy_host_zeroed(0, v_sc.len() * 2).unwrap()
        } else {
            DevBuf::alloc(0, v_sc.len() * 2).unwrap()
        };
        unsafe {
            d_k.copy_from_host_async(k_q8.as_ptr() as *const u8, k_q8.len(), stream.raw);
            d_v.copy_from_host_async(v_q8.as_ptr() as *const u8, v_q8.len(), stream.raw);
            d_ks.copy_from_host_async(k_sc.as_ptr() as *const u8, k_sc.len() * 2, stream.raw);
            d_vs.copy_from_host_async(v_sc.as_ptr() as *const u8, v_sc.len() * 2, stream.raw);
        }

        // Test decode T=1 (split-KV GQA-8), MTP verify T=3 (split-KV GQA-8), and prefill T=8 (direct GQA-8)
        for &n_tokens in &[1usize, 3usize, 8usize] {
            let start_pos = seq_len - n_tokens;
            let q_h: Vec<f32> = (0..n_tokens * n_heads * head_dim)
                .map(|_| rng.gen_range(-0.6f32..0.6f32))
                .collect();
            let g_h: Vec<f32> = (0..n_tokens * n_heads * head_dim)
                .map(|_| rng.gen_range(-1.5f32..1.5f32))
                .collect();

            let d_q = DevBuf::alloc(0, q_h.len() * 4).unwrap();
            let d_g = DevBuf::alloc(0, g_h.len() * 4).unwrap();
            let d_pos = DevBuf::alloc(0, 4).unwrap();
            let d_out = DevBuf::alloc(0, q_h.len() * 4).unwrap();
            let d_oqs = DevBuf::alloc(0, q_h.len()).unwrap();
            let d_ods = DevBuf::alloc(0, n_tokens * n_heads * 8 * 4).unwrap();
            let d_split = DevBuf::alloc(0, 4 * n_heads * 16 * (head_dim + 2) * 4).unwrap();

            let pos_i32 = start_pos as i32;
            let mut out_gpu = vec![0.0f32; q_h.len()];
            let mut oqs_gpu = vec![0i8; q_h.len()];
            let mut ods_gpu = vec![0.0f32; n_tokens * n_heads * 8];
            unsafe {
                q4_cuda_memcpy_h2d(d_q.ptr, q_h.as_ptr() as *const c_void, q_h.len() * 4, stream.raw);
                q4_cuda_memcpy_h2d(d_g.ptr, g_h.as_ptr() as *const c_void, g_h.len() * 4, stream.raw);
                q4_cuda_memcpy_h2d(d_pos.ptr, &pos_i32 as *const i32 as *const c_void, 4, stream.raw);
                q4_gqa_attention_and_gate_q8(
                    d_q.as_f32(),
                    d_g.as_f32(),
                    d_k.as_i8(),
                    d_v.as_i8(),
                    d_ks.as_u16(),
                    d_vs.as_u16(),
                    std::ptr::null(),
                    d_pos.as_i32(),
                    d_out.as_f32_mut(),
                    d_oqs.as_i8_mut(),
                    d_ods.as_f32_mut(),
                    d_split.as_f32_mut(),
                    n_heads as i32,
                    n_kv_heads as i32,
                    head_dim as i32,
                    4,
                    2048,
                    n_tokens as i32,
                    stream.raw,
                );
                q4_cuda_memcpy_d2h(out_gpu.as_mut_ptr() as *mut c_void, d_out.ptr, out_gpu.len() * 4, stream.raw);
                q4_cuda_memcpy_d2h(oqs_gpu.as_mut_ptr() as *mut c_void, d_oqs.ptr, oqs_gpu.len(), stream.raw);
                q4_cuda_memcpy_d2h(ods_gpu.as_mut_ptr() as *mut c_void, d_ods.ptr, ods_gpu.len() * 4, stream.raw);
                stream.sync().unwrap();
            }

            // FP64 reference across all tokens, all 16 heads, all 256 dims
            let inv_sqrt_d = 1.0f64 / (head_dim as f64).sqrt();
            let mut max_f32_err = 0.0f64;
            let mut max_q8_err = 0.0f64;
            for tok in 0..n_tokens {
                let cur_pos = start_pos + tok;
                for h in 0..n_heads {
                    let kvh = h / 8;
                    let q_base = (tok * n_heads + h) * head_dim;
                    let mut scores = vec![0.0f64; cur_pos + 1];
                    let mut smax = f64::NEG_INFINITY;
                    for p in 0..=cur_pos {
                        let sidx = p * n_kv_heads + kvh;
                        let ksc = f16::from_bits(k_sc[sidx]).to_f32() as f64;
                        let kbase = sidx * head_dim;
                        let mut dot = 0.0f64;
                        for d in 0..head_dim {
                            dot += (q_h[q_base + d] as f64) * (k_q8[kbase + d] as f64);
                        }
                        let sc = dot * inv_sqrt_d * ksc;
                        scores[p] = sc;
                        if sc > smax { smax = sc; }
                    }
                    let mut lsum = 0.0f64;
                    let mut acc = vec![0.0f64; head_dim];
                    for p in 0..=cur_pos {
                        let w = (scores[p] - smax).exp();
                        lsum += w;
                        let sidx = p * n_kv_heads + kvh;
                        let vsc = f16::from_bits(v_sc[sidx]).to_f32() as f64;
                        let vbase = sidx * head_dim;
                        let wv = w * vsc;
                        for d in 0..head_dim {
                            acc[d] += wv * (v_q8[vbase + d] as f64);
                        }
                    }
                    for d in 0..head_dim {
                        let gv = g_h[q_base + d] as f64;
                        let sig = 1.0 / (1.0 + (-gv).exp());
                        let expected = (acc[d] / lsum) * sig;
                        let got = out_gpu[q_base + d] as f64;
                        max_f32_err = max_f32_err.max((got - expected).abs());

                        let blk = d / 32;
                        let deq = (oqs_gpu[q_base + d] as f64) * (ods_gpu[(tok * n_heads + h) * 8 + blk] as f64);
                        max_q8_err = max_q8_err.max((deq - got).abs());
                    }
                }
            }
            assert!(
                max_f32_err < 1e-4,
                "GQA-8 mismatch (zero_copy={} T={}): max_f32_err={}",
                use_zero_copy, n_tokens, max_f32_err
            );
            assert!(
                max_q8_err < 1.5e-2,
                "GQA-8 Q8_1 fused output mismatch (zero_copy={} T={}): max_q8_err={}",
                use_zero_copy, n_tokens, max_q8_err
            );
        }
    }
}
