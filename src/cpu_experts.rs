use crate::gguf::GgmlType;
use half::f16;
use rayon::prelude::*;

/// High-speed multi-core AVX-512 VNNI / BF16 parallel CPU expert store.
/// Zero heap allocations per call, flat parallel dispatch, hardware `_mm512_dpbusd_epi32` (64 INT8 MACs/inst!).
pub enum CpuExpertStorage {
    None,
    Q8 {
        gpu_expert_limit: usize,
        hidden: usize,
        inter: usize,
        /// Pre-shifted unsigned weights `w_u8 = (w_i8 + 128) as u8` for single-instruction AVX-512 VNNI `_mm512_dpbusd_epi32`!
        gate_u8: Vec<u8>,
        gate_ds: Vec<f32>,
        up_u8: Vec<u8>,
        up_ds: Vec<f32>,
        down_u8: Vec<u8>,
        down_ds: Vec<f32>,
    },
    Bf16 {
        gpu_expert_limit: usize,
        hidden: usize,
        inter: usize,
        gate: Vec<u16>,
        up: Vec<u16>,
        down: Vec<u16>,
    },
}

fn repack_q8_raw_to_cpu_vnni(raw: &[u8], n_rows: usize, k_cols: usize) -> (Vec<u8>, Vec<f32>) {
    let nb = k_cols / 32;
    let total_blocks = n_rows * nb;
    let mut qs = vec![0u8; n_rows * k_cols];
    let mut ds = vec![0f32; total_blocks];

    qs.par_chunks_exact_mut(k_cols)
        .zip(ds.par_chunks_exact_mut(nb))
        .enumerate()
        .for_each(|(r, (q_row, d_row))| {
            let raw_row = &raw[r * nb * 34..(r + 1) * nb * 34];
            for b in 0..nb {
                let blk = &raw_row[b * 34..(b + 1) * 34];
                d_row[b] = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let dst = &mut q_row[b * 32..(b + 1) * 32];
                for i in 0..32 {
                    dst[i] = (blk[2 + i] as i8 as i32 + 128) as u8;
                }
            }
        });
    (qs, ds)
}

fn copy_bf16_raw(raw: &[u8], n_elems: usize) -> Vec<u16> {
    let mut out = vec![0u16; n_elems];
    let src: &[u16] = unsafe { std::slice::from_raw_parts(raw.as_ptr() as *const u16, n_elems) };
    out.copy_from_slice(src);
    out
}

impl CpuExpertStorage {
    pub fn build(
        ggml_type: GgmlType,
        gpu_expert_limit: usize,
        n_experts: usize,
        hidden: usize,
        inter: usize,
        gate_raw: &[u8],
        up_raw: &[u8],
        down_raw: &[u8],
    ) -> Self {
        if gpu_expert_limit >= n_experts {
            return Self::None;
        }
        let n_cpu = n_experts - gpu_expert_limit;
        match ggml_type {
            GgmlType::Q8_0 => {
                let gu_exp_bytes = GgmlType::Q8_0.nbytes(hidden * inter);
                let dn_exp_bytes = GgmlType::Q8_0.nbytes(inter * hidden);
                let (gate_u8, gate_ds) = repack_q8_raw_to_cpu_vnni(
                    &gate_raw[gpu_expert_limit * gu_exp_bytes..],
                    n_cpu * inter,
                    hidden,
                );
                let (up_u8, up_ds) = repack_q8_raw_to_cpu_vnni(
                    &up_raw[gpu_expert_limit * gu_exp_bytes..],
                    n_cpu * inter,
                    hidden,
                );
                let (down_u8, down_ds) = repack_q8_raw_to_cpu_vnni(
                    &down_raw[gpu_expert_limit * dn_exp_bytes..],
                    n_cpu * hidden,
                    inter,
                );
                Self::Q8 {
                    gpu_expert_limit,
                    hidden,
                    inter,
                    gate_u8,
                    gate_ds,
                    up_u8,
                    up_ds,
                    down_u8,
                    down_ds,
                }
            }
            GgmlType::Bf16 => {
                let gu_exp_bytes = hidden * inter * 2;
                let dn_exp_bytes = inter * hidden * 2;
                let gate = copy_bf16_raw(&gate_raw[gpu_expert_limit * gu_exp_bytes..], n_cpu * inter * hidden);
                let up = copy_bf16_raw(&up_raw[gpu_expert_limit * gu_exp_bytes..], n_cpu * inter * hidden);
                let down = copy_bf16_raw(&down_raw[gpu_expert_limit * dn_exp_bytes..], n_cpu * hidden * inter);
                Self::Bf16 {
                    gpu_expert_limit,
                    hidden,
                    inter,
                    gate,
                    up,
                    down,
                }
            }
            _ => panic!("unsupported CPU expert storage type {:?}", ggml_type),
        }
    }

    #[inline]
    pub fn has_cpu_experts(&self) -> bool {
        !matches!(self, Self::None)
    }

    pub fn compute_token(
        &self,
        x: &[f32],
        topk_ids: &[i32],
        topk_weights: &[f32],
        out: &mut [f32],
    ) -> bool {
        match self {
            Self::None => false,
            Self::Q8 {
                gpu_expert_limit,
                hidden,
                inter,
                gate_u8,
                gate_ds,
                up_u8,
                up_ds,
                down_u8,
                down_ds,
            } => {
                let mut active = [(0usize, 0.0f32); 16];
                let mut n_act = 0usize;
                for (&eid, &w) in topk_ids.iter().zip(topk_weights.iter()) {
                    if eid >= 0 && (eid as usize) >= *gpu_expert_limit && n_act < 16 {
                        active[n_act] = (eid as usize - *gpu_expert_limit, w);
                        n_act += 1;
                    }
                }
                if n_act == 0 {
                    return false;
                }
                let act = &active[..n_act];
                let h = *hidden;
                let m = *inter;
                let nb_h = h / 32;
                let nb_m = m / 32;

                let mut x_q = [0i8; 4096];
                let mut x_d = [0f32; 128];
                let mut x_s = [0f32; 128];
                quantize_f32_to_q8_cpu(x, &mut x_q[..h], &mut x_d[..nb_h], &mut x_s[..nb_h]);
                let xq = &x_q[..h];
                let xd = &x_d[..nb_h];
                let xs = &x_s[..nb_h];

                let mut inter_f = [0f32; 16 * 512];
                let total_gu_rows = n_act * m;
                inter_f[..total_gu_rows]
                    .par_chunks_exact_mut(32)
                    .enumerate()
                    .for_each(|(blk_idx, chunk)| {
                        let g_row0 = blk_idx * 32;
                        let si = g_row0 / m;
                        let r0 = g_row0 % m;
                        let (ceid, _) = act[si];
                        let base_q = ceid * m * h;
                        let base_d = ceid * m * nb_h;
                        for dr in 0..32 {
                            let r = r0 + dr;
                            let rq = base_q + r * h;
                            let rd = base_d + r * nb_h;
                            let g = dot_q8_vnni_cpu(&gate_u8[rq..rq + h], &gate_ds[rd..rd + nb_h], xq, xd, xs);
                            let u = dot_q8_vnni_cpu(&up_u8[rq..rq + h], &up_ds[rd..rd + nb_h], xq, xd, xs);
                            chunk[dr] = (g / (1.0f32 + (-g).exp())) * u;
                        }
                    });

                let mut inter_q = [0i8; 16 * 512];
                let mut inter_d = [0f32; 16 * 16];
                let mut inter_s = [0f32; 16 * 16];
                for si in 0..n_act {
                    quantize_f32_to_q8_cpu(
                        &inter_f[si * m..(si + 1) * m],
                        &mut inter_q[si * m..(si + 1) * m],
                        &mut inter_d[si * nb_m..(si + 1) * nb_m],
                        &mut inter_s[si * nb_m..(si + 1) * nb_m],
                    );
                }

                out[..h]
                    .par_chunks_exact_mut(32)
                    .enumerate()
                    .for_each(|(blk_i, out_chunk)| {
                        let r0 = blk_i * 32;
                        for dr in 0..32 {
                            let r = r0 + dr;
                            let mut sum = 0.0f32;
                            for (si, &(ceid, rw)) in act.iter().enumerate() {
                                let rq = (ceid * h + r) * m;
                                let rd = (ceid * h + r) * nb_m;
                                let iq = &inter_q[si * m..(si + 1) * m];
                                let id = &inter_d[si * nb_m..(si + 1) * nb_m];
                                let is = &inter_s[si * nb_m..(si + 1) * nb_m];
                                sum += rw * dot_q8_vnni_cpu(&down_u8[rq..rq + m], &down_ds[rd..rd + nb_m], iq, id, is);
                            }
                            out_chunk[dr] = sum;
                        }
                    });
                true
            }
            Self::Bf16 {
                gpu_expert_limit,
                hidden,
                inter,
                gate,
                up,
                down,
            } => {
                let mut active = [(0usize, 0.0f32); 16];
                let mut n_act = 0usize;
                for (&eid, &w) in topk_ids.iter().zip(topk_weights.iter()) {
                    if eid >= 0 && (eid as usize) >= *gpu_expert_limit && n_act < 16 {
                        active[n_act] = (eid as usize - *gpu_expert_limit, w);
                        n_act += 1;
                    }
                }
                if n_act == 0 {
                    return false;
                }
                let act = &active[..n_act];
                let h = *hidden;
                let m = *inter;

                let mut inter_f = [0f32; 16 * 512];
                let total_gu_rows = n_act * m;
                inter_f[..total_gu_rows]
                    .par_chunks_exact_mut(32)
                    .enumerate()
                    .for_each(|(blk_idx, chunk)| {
                        let g_row0 = blk_idx * 32;
                        let si = g_row0 / m;
                        let r0 = g_row0 % m;
                        let (ceid, _) = act[si];
                        let base = ceid * m * h;
                        for dr in 0..32 {
                            let r = r0 + dr;
                            let off = base + r * h;
                            let g = dot_bf16_cpu(&gate[off..off + h], x);
                            let u = dot_bf16_cpu(&up[off..off + h], x);
                            chunk[dr] = (g / (1.0f32 + (-g).exp())) * u;
                        }
                    });

                out[..h]
                    .par_chunks_exact_mut(32)
                    .enumerate()
                    .for_each(|(blk_i, out_chunk)| {
                        let r0 = blk_i * 32;
                        for dr in 0..32 {
                            let r = r0 + dr;
                            let mut sum = 0.0f32;
                            for (si, &(ceid, rw)) in act.iter().enumerate() {
                                let off = (ceid * h + r) * m;
                                let it = &inter_f[si * m..(si + 1) * m];
                                sum += rw * dot_bf16_cpu(&down[off..off + m], it);
                            }
                            out_chunk[dr] = sum;
                        }
                    });
                true
            }
        }
    }
}

#[inline]
fn quantize_f32_to_q8_cpu(x: &[f32], dst_q: &mut [i8], dst_d: &mut [f32], dst_sum128_xd: &mut [f32]) {
    let nb = x.len() / 32;
    for b in 0..nb {
        let xb = &x[b * 32..(b + 1) * 32];
        let mut amax = 0.0f32;
        for &v in xb {
            let a = v.abs();
            if a > amax { amax = a; }
        }
        let d = amax / 127.0f32;
        let id = if amax > 0.0f32 { 127.0f32 / amax } else { 0.0f32 };
        dst_d[b] = d;
        let qb = &mut dst_q[b * 32..(b + 1) * 32];
        let mut s = 0i32;
        for i in 0..32 {
            let q = (xb[i] * id).round_ties_even().clamp(-127.0, 127.0) as i8;
            qb[i] = q;
            s += q as i32;
        }
        dst_sum128_xd[b] = (128 * s) as f32 * d;
    }
}

#[inline]
fn dot_q8_vnni_cpu(wu: &[u8], wd: &[f32], xq: &[i8], xd: &[f32], xs128: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512vnni")
        {
            return unsafe { dot_q8_avx512_vnni(wu, wd, xq, xd, xs128) };
        }
    }
    let mut acc = 0.0f32;
    for b in 0..wd.len() {
        let mut s = 0i32;
        let base = b * 32;
        for i in 0..32 {
            s += (wu[base + i] as i32 - 128) * (xq[base + i] as i32);
        }
        acc += wd[b] * xd[b] * (s as f32);
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni")]
unsafe fn dot_q8_avx512_vnni(wu: &[u8], wd: &[f32], xq: &[i8], xd: &[f32], xs128: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    unsafe {
        let nb = wd.len();
        let zero = _mm512_setzero_si512();
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        let mut bias0 = 0.0f32;
        let mut bias1 = 0.0f32;
        let wp = wu.as_ptr();
        let xp = xq.as_ptr();
        let mut b = 0;
        while b + 4 <= nb {
            // 128 weights (4 Q8_0 blocks) per iteration using 2x 512-bit VNNI dpbusd!
            let w0 = _mm512_loadu_si512(wp.add(b * 32) as *const __m512i);
            let x0 = _mm512_loadu_si512(xp.add(b * 32) as *const __m512i);
            let p0 = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, w0, x0));

            let w1 = _mm512_loadu_si512(wp.add((b + 2) * 32) as *const __m512i);
            let x1 = _mm512_loadu_si512(xp.add((b + 2) * 32) as *const __m512i);
            let p1 = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, w1, x1));

            let d0 = *wd.get_unchecked(b);
            let d1 = *wd.get_unchecked(b + 1);
            let d2 = *wd.get_unchecked(b + 2);
            let d3 = *wd.get_unchecked(b + 3);

            let s0 = _mm512_insertf32x8(
                _mm512_set1_ps(d0 * *xd.get_unchecked(b)),
                _mm256_set1_ps(d1 * *xd.get_unchecked(b + 1)),
                1,
            );
            let s1 = _mm512_insertf32x8(
                _mm512_set1_ps(d2 * *xd.get_unchecked(b + 2)),
                _mm256_set1_ps(d3 * *xd.get_unchecked(b + 3)),
                1,
            );

            acc0 = _mm512_fmadd_ps(p0, s0, acc0);
            acc1 = _mm512_fmadd_ps(p1, s1, acc1);
            bias0 = d0.mul_add(*xs128.get_unchecked(b), d1.mul_add(*xs128.get_unchecked(b + 1), bias0));
            bias1 = d2.mul_add(*xs128.get_unchecked(b + 2), d3.mul_add(*xs128.get_unchecked(b + 3), bias1));
            b += 4;
        }
        let acc = _mm512_add_ps(acc0, acc1);
        _mm512_reduce_add_ps(acc) - (bias0 + bias1)
    }
}

#[inline]
fn dot_bf16_cpu(w: &[u16], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            return unsafe { dot_bf16_avx512(w, x) };
        }
    }
    let mut acc = 0.0f32;
    for i in 0..w.len() {
        acc += f32::from_bits((w[i] as u32) << 16) * x[i];
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_bf16_avx512(w: &[u16], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    unsafe {
        let n = w.len();
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        let mut acc2 = _mm512_setzero_ps();
        let mut acc3 = _mm512_setzero_ps();
        let wp = w.as_ptr();
        let xp = x.as_ptr();
        let mut i = 0;
        while i + 64 <= n {
            let w0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(wp.add(i) as *const __m256i)), 16));
            let w1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(wp.add(i + 16) as *const __m256i)), 16));
            let w2 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(wp.add(i + 32) as *const __m256i)), 16));
            let w3 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(wp.add(i + 48) as *const __m256i)), 16));
            acc0 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xp.add(i)), acc0);
            acc1 = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xp.add(i + 16)), acc1);
            acc2 = _mm512_fmadd_ps(w2, _mm512_loadu_ps(xp.add(i + 32)), acc2);
            acc3 = _mm512_fmadd_ps(w3, _mm512_loadu_ps(xp.add(i + 48)), acc3);
            i += 64;
        }
        let acc = _mm512_add_ps(_mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3));
        let mut sum = _mm512_reduce_add_ps(acc);
        while i < n {
            sum += f32::from_bits((*wp.add(i) as u32) << 16) * *xp.add(i);
            i += 1;
        }
        sum
    }
}
