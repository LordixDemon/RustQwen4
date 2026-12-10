use crate::config::Qwen4Config;
use crate::cpu_experts::CpuExpertStorage;
use crate::cuda_ffi::*;
use crate::gguf::{GgmlType, GgufModelFiles};
use crate::nvfp4_file::{NvFp4ModelFile, NvFp4TensorEntry};
use anyhow::{Result, bail};
use half::{bf16, f16};
use std::ffi::c_void;

/// Unified weight tensor source: raw GGUF (Q8_0 / BF16 / F32) or native NVFP4 container!
pub enum TensorSource<'a> {
    Gguf(&'a GgufModelFiles),
    NvFp4(&'a NvFp4ModelFile),
}

/// GPU-resident weight matrix in Q8_0 SOA, NVFP4 (E2M1 + FP8 E4M3 + FP32), BF16, or F32.
pub enum GpuMatrix {
    Q8Soa {
        qs: DevBuf,
        ds: DevBuf,
        n_rows: usize,
        k_cols: usize,
    },
    NvFp4 {
        qs: DevBuf,
        scales: DevBuf,
        tensor_scale: f32,
        n_rows: usize,
        k_cols: usize,
    },
    Q4K {
        data: DevBuf,
        n_rows: usize,
        k_cols: usize,
    },
    Q5K {
        data: DevBuf,
        n_rows: usize,
        k_cols: usize,
    },
    Q6KSoa {
        ql: DevBuf,
        qh: DevBuf,
        scales: DevBuf,
        d: DevBuf,
        n_rows: usize,
        k_cols: usize,
    },
    Iq4Nl {
        data: DevBuf,
    },
    Bf16 {
        data: DevBuf,
        n_rows: usize,
        k_cols: usize,
    },
    F32 {
        data: DevBuf,
        n_rows: usize,
        k_cols: usize,
    },
}

impl GpuMatrix {
    pub fn vram_bytes(&self) -> usize {
        match self {
            Self::Q8Soa { qs, ds, .. } => qs.vram_bytes() + ds.vram_bytes(),
            Self::NvFp4 { qs, scales, .. } => qs.vram_bytes() + scales.vram_bytes(),
            Self::Q6KSoa { ql, qh, scales, d, .. } => ql.vram_bytes() + qh.vram_bytes() + scales.vram_bytes() + d.vram_bytes(),
            Self::Q4K { data, .. }
            | Self::Q5K { data, .. }
            | Self::Iq4Nl { data, .. }
            | Self::Bf16 { data, .. }
            | Self::F32 { data, .. } => data.vram_bytes(),
        }
    }

    #[inline]
    pub fn uses_q8_act(&self) -> bool {
        matches!(
            self,
            Self::Q8Soa { .. }
                | Self::NvFp4 { .. }
                | Self::Q4K { .. }
                | Self::Q5K { .. }
                | Self::Q6KSoa { .. }
        )
    }
}

/// GPU-resident stacked 3D MoE experts tensor `[gpu_experts, n_rows, k_cols]`
pub enum GpuExpertMatrix {
    Q8Soa {
        qs: DevBuf,
        ds: DevBuf,
    },
    NvFp4 {
        qs: DevBuf,
        scales: DevBuf,
        tensor_scales: DevBuf, // [gpu_experts] F32 on GPU!
    },
    Q4K {
        data: DevBuf,
        overflow: Option<DevBuf>, // Zero-Copy Pinned DDR5 for tail experts [gpu_expert_limit..n_experts]
    },
    Q5K {
        data: DevBuf,
        overflow: Option<DevBuf>,
    },
    Iq4Xs {
        data: DevBuf,
        overflow: Option<DevBuf>,
    },
    Q6KSoa {
        ql: DevBuf,
        qh: DevBuf,
        scales: DevBuf,
        d: DevBuf,
        overflow: Option<(DevBuf, DevBuf, DevBuf, DevBuf)>,
    },
    Bf16 {
        data: DevBuf,
    },
}

impl GpuExpertMatrix {
    pub fn vram_bytes(&self) -> usize {
        match self {
            Self::Q8Soa { qs, ds } => qs.vram_bytes() + ds.vram_bytes(),
            Self::NvFp4 { qs, scales, tensor_scales } => qs.vram_bytes() + scales.vram_bytes() + tensor_scales.vram_bytes(),
            Self::Q6KSoa { ql, qh, scales, d, .. } => ql.vram_bytes() + qh.vram_bytes() + scales.vram_bytes() + d.vram_bytes(),
            Self::Q4K { data, .. } | Self::Q5K { data, .. } | Self::Iq4Xs { data, .. } | Self::Bf16 { data } => data.vram_bytes(),
        }
    }
}

pub struct HcWeights {
    pub norm: DevBuf,
    pub down_inject: GpuMatrix,
    pub up: GpuMatrix,
}

pub struct PleLayerWeights {
    pub key: GpuMatrix,
    pub value: GpuMatrix,
    pub norm_key: DevBuf,
    pub norm_query: DevBuf,
    pub norm_conv: DevBuf,
    pub conv1d_bf16: DevBuf,
}

pub struct DeltaNetLayerWeights {
    pub qkv_gate: GpuMatrix,
    pub conv1d: DevBuf,
    pub dt_bias: DevBuf,
    pub ssm_a: DevBuf,
    pub beta_alpha: GpuMatrix,
    pub ssm_norm: DevBuf,
    pub ssm_out: GpuMatrix,
}

pub struct FullAttnLayerWeights {
    pub wq: GpuMatrix,
    pub wk: GpuMatrix,
    pub wv: GpuMatrix,
    pub wo: GpuMatrix,
    pub q_norm: DevBuf,
    pub k_norm: DevBuf,
    pub idx_q_proj: GpuMatrix,
    pub idx_k_proj: GpuMatrix,
    pub idx_q_norm: DevBuf,
    pub idx_k_norm: DevBuf,
}

pub enum AttnWeights {
    DeltaNet(DeltaNetLayerWeights),
    FullAttn(FullAttnLayerWeights),
}

pub struct MoeWeights {
    pub router: GpuMatrix,
    pub gate_exps: GpuExpertMatrix,
    pub up_exps: GpuExpertMatrix,
    pub down_exps: GpuExpertMatrix,
    pub gpu_expert_limit: usize,
    pub shexp_gate_inp_f32: DevBuf,
    pub shexp_gate: GpuMatrix,
    pub shexp_up: GpuMatrix,
    pub shexp_down: GpuMatrix,
}

pub struct LayerWeights {
    pub ple: Option<PleLayerWeights>,
    pub hc_attn: HcWeights,
    pub attn: AttnWeights,
    pub hc_ffn: HcWeights,
    pub moe: MoeWeights,
}

pub struct MtpWeights {
    pub eh_proj: GpuMatrix,
    pub enorm: DevBuf,
    pub hnorm: DevBuf,
    pub hc_attn: HcWeights,
    pub attn: FullAttnLayerWeights,
    pub hc_ffn: HcWeights,
    pub moe: MoeWeights,
    pub hc_head: HcWeights,
}

pub struct GpuShardWeights {
    pub tok_embd: GpuMatrix,
    pub layers: Vec<LayerWeights>,
    pub hc_head: HcWeights,
    pub output_shard: GpuMatrix,
    /// Optional NVFP4 shadow copy of BF16 output_shard used ONLY for speculative MTP draft steps
    /// (4x faster draft lm_head; trunk verification always uses exact `output_shard` -> zero KL/quality loss!)
    pub mtp_output_shard: Option<GpuMatrix>,
    pub vocab_offset: usize,
    pub vocab_local: usize,
    pub mtp: Option<MtpWeights>,
    pub total_vram_bytes: usize,
}

fn upload_raw_buf(dev: i32, raw: &[u8], stream: *mut c_void) -> Result<DevBuf> {
    let buf = DevBuf::alloc(dev, raw.len())?;
    unsafe {
        q4_cuda_set_device(dev);
        let e = q4_cuda_memcpy_h2d(buf.ptr, raw.as_ptr() as *const c_void, raw.len(), stream);
        if e != 0 { bail!("H2D copy failed: {}", e); }
        q4_cuda_stream_sync(stream);
    }
    Ok(buf)
}

fn upload_zero_copy_buf(dev: i32, raw: &[u8]) -> Result<DevBuf> {
    let buf = DevBuf::alloc_zero_copy_host(dev, raw.len().max(256))?;
    if !raw.is_empty() {
        unsafe {
            std::ptr::copy_nonoverlapping(raw.as_ptr(), buf.ptr as *mut u8, raw.len());
        }
    }
    Ok(buf)
}

fn repack_q6_k_host_to_zero_copy(
    raw: &[u8],
    dev: i32,
    total_sb: usize,
) -> Result<(DevBuf, DevBuf, DevBuf, DevBuf)> {
    let ql = DevBuf::alloc_zero_copy_host(dev, (total_sb * 128).max(256))?;
    let qh = DevBuf::alloc_zero_copy_host(dev, (total_sb * 64).max(256))?;
    let sc = DevBuf::alloc_zero_copy_host(dev, (total_sb * 16).max(256))?;
    let d  = DevBuf::alloc_zero_copy_host(dev, (total_sb * 2).max(256))?;
    unsafe {
        let dst_ql = ql.ptr as *mut u8;
        let dst_qh = qh.ptr as *mut u8;
        let dst_sc = sc.ptr as *mut u8;
        let dst_d  = d.ptr as *mut u16;
        for b in 0..total_sb {
            let p = &raw[b * 210..(b + 1) * 210];
            std::ptr::copy_nonoverlapping(p.as_ptr(), dst_ql.add(b * 128), 128);
            std::ptr::copy_nonoverlapping(p.as_ptr().add(128), dst_qh.add(b * 64), 64);
            std::ptr::copy_nonoverlapping(p.as_ptr().add(192), dst_sc.add(b * 16), 16);
            *dst_d.add(b) = u16::from_le_bytes([p[208], p[209]]);
        }
    }
    Ok((ql, qh, sc, d))
}

fn upload_matrix_raw(
    dev: i32,
    ggml_type: GgmlType,
    raw: &[u8],
    n_rows: usize,
    k_cols: usize,
    staging: &mut DevBuf,
    stream: *mut c_void,
) -> Result<GpuMatrix> {
    match ggml_type {
        GgmlType::Q8_0 => {
            let need = GgmlType::Q8_0.nbytes(n_rows * k_cols);
            if raw.len() != need {
                bail!("Q8_0 size mismatch: got {}, expected {} ({}x{})", raw.len(), need, n_rows, k_cols);
            }
            let qs = DevBuf::alloc(dev, n_rows * k_cols)?;
            let ds = DevBuf::alloc(dev, n_rows * (k_cols / 32) * 2)?;

            let row_raw_bytes = (k_cols / 32) * 34;
            let max_rows_chunk = (staging.bytes / row_raw_bytes).max(1);
            let mut r0 = 0;
            while r0 < n_rows {
                let rc = (n_rows - r0).min(max_rows_chunk);
                let chunk_bytes = rc * row_raw_bytes;
                unsafe {
                    q4_cuda_set_device(dev);
                    let e = q4_cuda_memcpy_h2d(
                        staging.ptr,
                        raw.as_ptr().add(r0 * row_raw_bytes) as *const c_void,
                        chunk_bytes,
                        stream,
                    );
                    if e != 0 { bail!("H2D staging failed: {}", e); }
                    q4_repack_q8_0_to_soa(
                        staging.ptr,
                        qs.as_i8_mut().add(r0 * k_cols),
                        ds.as_u16_mut().add(r0 * (k_cols / 32)),
                        rc as i64,
                        k_cols as i64,
                        stream,
                    );
                    q4_cuda_stream_sync(stream);
                }
                r0 += rc;
            }
            Ok(GpuMatrix::Q8Soa { qs, ds, n_rows, k_cols })
        }
        GgmlType::Q4K => {
            let need = GgmlType::Q4K.nbytes(n_rows * k_cols);
            if raw.len() != need {
                bail!("Q4K size mismatch: got {}, expected {} ({}x{})", raw.len(), need, n_rows, k_cols);
            }
            Ok(GpuMatrix::Q4K {
                data: upload_raw_buf(dev, raw, stream)?,
                n_rows,
                k_cols,
            })
        }
        GgmlType::Q5K => {
            let need = GgmlType::Q5K.nbytes(n_rows * k_cols);
            if raw.len() != need {
                bail!("Q5K size mismatch: got {}, expected {} ({}x{})", raw.len(), need, n_rows, k_cols);
            }
            Ok(GpuMatrix::Q5K {
                data: upload_raw_buf(dev, raw, stream)?,
                n_rows,
                k_cols,
            })
        }
        GgmlType::Q6K => {
            let need = GgmlType::Q6K.nbytes(n_rows * k_cols);
            if raw.len() != need {
                bail!("Q6K size mismatch: got {}, expected {} ({}x{})", raw.len(), need, n_rows, k_cols);
            }
            let nsb = k_cols / 256;
            let tot_sb = n_rows * nsb;
            let ql = DevBuf::alloc(dev, tot_sb * 128)?;
            let qh = DevBuf::alloc(dev, tot_sb * 64)?;
            let scales = DevBuf::alloc(dev, tot_sb * 16)?;
            let d = DevBuf::alloc(dev, tot_sb * 2)?;

            let row_raw_bytes = nsb * 210;
            let max_rows_chunk = (staging.bytes / row_raw_bytes).max(1);
            let mut r0 = 0;
            while r0 < n_rows {
                let rc = (n_rows - r0).min(max_rows_chunk);
                let chunk_bytes = rc * row_raw_bytes;
                let sb_off = r0 * nsb;
                unsafe {
                    q4_cuda_set_device(dev);
                    let e = q4_cuda_memcpy_h2d(
                        staging.ptr,
                        raw.as_ptr().add(r0 * row_raw_bytes) as *const c_void,
                        chunk_bytes,
                        stream,
                    );
                    if e != 0 { bail!("H2D Q6K staging failed: {}", e); }
                    q4_repack_q6_k_to_soa(
                        staging.ptr,
                        (ql.ptr as *mut u8).add(sb_off * 128),
                        (qh.ptr as *mut u8).add(sb_off * 64),
                        (scales.ptr as *mut i8).add(sb_off * 16),
                        d.as_u16_mut().add(sb_off),
                        rc as i64,
                        k_cols as i64,
                        stream,
                    );
                    q4_cuda_stream_sync(stream);
                }
                r0 += rc;
            }
            Ok(GpuMatrix::Q6KSoa { ql, qh, scales, d, n_rows, k_cols })
        }
        GgmlType::Iq4Nl => {
            let need = GgmlType::Iq4Nl.nbytes(n_rows * k_cols);
            if raw.len() != need {
                bail!("IQ4_NL size mismatch: got {}, expected {} ({}x{})", raw.len(), need, n_rows, k_cols);
            }
            Ok(GpuMatrix::Iq4Nl {
                data: upload_raw_buf(dev, raw, stream)?,
            })
        }
        GgmlType::F16 => {
            let n = n_rows * k_cols;
            if raw.len() != n * 2 {
                bail!("F16 size mismatch: got {}, expected {}", raw.len(), n * 2);
            }
            let mut bf = vec![0u8; n * 2];
            for i in 0..n {
                let v = f16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]).to_f32();
                let b = bf16::from_f32(v).to_le_bytes();
                bf[2 * i] = b[0];
                bf[2 * i + 1] = b[1];
            }
            Ok(GpuMatrix::Bf16 {
                data: upload_raw_buf(dev, &bf, stream)?,
                n_rows,
                k_cols,
            })
        }
        GgmlType::Bf16 => Ok(GpuMatrix::Bf16 {
            data: upload_raw_buf(dev, raw, stream)?,
            n_rows,
            k_cols,
        }),
        GgmlType::F32 => Ok(GpuMatrix::F32 {
            data: upload_raw_buf(dev, raw, stream)?,
            n_rows,
            k_cols,
        }),
        other => bail!("unsupported GPU matrix type {:?}", other),
    }
}

fn slice_rows_bytes<'a>(raw: &'a [u8], row_bytes: usize, r0: usize, r1: usize) -> &'a [u8] {
    &raw[r0 * row_bytes..r1 * row_bytes]
}

fn extract_rows_bytes(raw: &[u8], row_bytes: usize, row_ranges: &[(usize, usize)]) -> Vec<u8> {
    let tot_rows: usize = row_ranges.iter().map(|&(a, b)| b - a).sum();
    let mut out = vec![0u8; tot_rows * row_bytes];
    let mut off = 0;
    for &(r0, r1) in row_ranges {
        let len = (r1 - r0) * row_bytes;
        out[off..off + len].copy_from_slice(&raw[r0 * row_bytes..r1 * row_bytes]);
        off += len;
    }
    out
}

fn extract_cols_bytes(
    raw: &[u8],
    n_rows: usize,
    full_row_bytes: usize,
    byte_ranges: &[(usize, usize)],
) -> Vec<u8> {
    let out_row_bytes: usize = byte_ranges.iter().map(|&(a, b)| b - a).sum();
    let mut out = vec![0u8; n_rows * out_row_bytes];
    for r in 0..n_rows {
        let src_row = &raw[r * full_row_bytes..(r + 1) * full_row_bytes];
        let dst_row = &mut out[r * out_row_bytes..(r + 1) * out_row_bytes];
        let mut dst_off = 0;
        for &(b0, b1) in byte_ranges {
            let len = b1 - b0;
            dst_row[dst_off..dst_off + len].copy_from_slice(&src_row[b0..b1]);
            dst_off += len;
        }
    }
    out
}

fn entry_ggml_type(e: &NvFp4TensorEntry) -> Result<GgmlType> {
    match e.dtype.as_str() {
        "bf16" => Ok(GgmlType::Bf16),
        "f32" => Ok(GgmlType::F32),
        "q8_0" => Ok(GgmlType::Q8_0),
        "f16" => Ok(GgmlType::F16),
        other => bail!("unexpected non-nvfp4 dtype '{}' in NVFP4 file", other),
    }
}

impl<'a> TensorSource<'a> {
    fn raw_bytes(&self, name: &str) -> Result<&'a [u8]> {
        match self {
            Self::Gguf(g) => g.tensor_bytes(name),
            Self::NvFp4(n) => Ok(n.qs_bytes(n.tensor(name)?)),
        }
    }

    fn dims(&self, name: &str) -> Result<&[usize]> {
        match self {
            Self::Gguf(g) => Ok(&g.tensor_info(name)?.dims),
            Self::NvFp4(n) => Ok(&n.tensor(name)?.dims),
        }
    }

    fn ggml_type(&self, name: &str) -> Result<GgmlType> {
        match self {
            Self::Gguf(g) => Ok(g.tensor_info(name)?.ggml_type),
            Self::NvFp4(n) => entry_ggml_type(n.tensor(name)?),
        }
    }

    fn load_matrix_full(
        &self,
        name: &str,
        dev: i32,
        staging: &mut DevBuf,
        stream: *mut c_void,
    ) -> Result<GpuMatrix> {
        self.load_matrix_row_ranges(name, None, dev, staging, stream)
    }

    fn load_matrix_row_ranges(
        &self,
        name: &str,
        row_ranges: Option<&[(usize, usize)]>,
        dev: i32,
        staging: &mut DevBuf,
        stream: *mut c_void,
    ) -> Result<GpuMatrix> {
        match self {
            Self::Gguf(g) => {
                let info = g.tensor_info(name)?;
                let raw = g.tensor_bytes_by_info(info);
                let k_cols = info.dims[0];
                let n_rows_full = info.dims[1];
                let row_b = info.ggml_type.nbytes(k_cols);
                if let Some(ranges) = row_ranges {
                    if ranges.len() == 1 {
                        let (r0, r1) = ranges[0];
                        let sl = slice_rows_bytes(raw, row_b, r0, r1);
                        upload_matrix_raw(dev, info.ggml_type, sl, r1 - r0, k_cols, staging, stream)
                    } else {
                        let sub = extract_rows_bytes(raw, row_b, ranges);
                        let nr: usize = ranges.iter().map(|&(a, b)| b - a).sum();
                        upload_matrix_raw(dev, info.ggml_type, &sub, nr, k_cols, staging, stream)
                    }
                } else {
                    upload_matrix_raw(dev, info.ggml_type, raw, n_rows_full, k_cols, staging, stream)
                }
            }
            Self::NvFp4(n) => {
                let e = n.tensor(name)?;
                let k_cols = e.dims[0];
                let n_rows_full = e.dims[1];
                if e.dtype == "nvfp4" {
                    let qs_raw = n.qs_bytes(e);
                    let sc_raw = n.scales_bytes(e);
                    let qs_rb = k_cols / 2;
                    let sc_rb = k_cols / 16;
                    let tscale = e.tensor_scales[0];
                    if let Some(ranges) = row_ranges {
                        let nr: usize = ranges.iter().map(|&(a, b)| b - a).sum();
                        if ranges.len() == 1 {
                            let (r0, r1) = ranges[0];
                            let qs = upload_raw_buf(dev, slice_rows_bytes(qs_raw, qs_rb, r0, r1), stream)?;
                            let scales = upload_raw_buf(dev, slice_rows_bytes(sc_raw, sc_rb, r0, r1), stream)?;
                            Ok(GpuMatrix::NvFp4 { qs, scales, tensor_scale: tscale, n_rows: nr, k_cols })
                        } else {
                            let qs_sub = extract_rows_bytes(qs_raw, qs_rb, ranges);
                            let sc_sub = extract_rows_bytes(sc_raw, sc_rb, ranges);
                            let qs = upload_raw_buf(dev, &qs_sub, stream)?;
                            let scales = upload_raw_buf(dev, &sc_sub, stream)?;
                            Ok(GpuMatrix::NvFp4 { qs, scales, tensor_scale: tscale, n_rows: nr, k_cols })
                        }
                    } else {
                        let qs = upload_raw_buf(dev, qs_raw, stream)?;
                        let scales = upload_raw_buf(dev, sc_raw, stream)?;
                        Ok(GpuMatrix::NvFp4 { qs, scales, tensor_scale: tscale, n_rows: n_rows_full, k_cols })
                    }
                } else {
                    let gt = entry_ggml_type(e)?;
                    let raw = n.qs_bytes(e);
                    let row_b = gt.nbytes(k_cols);
                    if let Some(ranges) = row_ranges {
                        let nr: usize = ranges.iter().map(|&(a, b)| b - a).sum();
                        let sub = extract_rows_bytes(raw, row_b, ranges);
                        upload_matrix_raw(dev, gt, &sub, nr, k_cols, staging, stream)
                    } else {
                        upload_matrix_raw(dev, gt, raw, n_rows_full, k_cols, staging, stream)
                    }
                }
            }
        }
    }

    fn load_matrix_col_ranges(
        &self,
        name: &str,
        col_ranges: &[(usize, usize)],
        dev: i32,
        staging: &mut DevBuf,
        stream: *mut c_void,
    ) -> Result<GpuMatrix> {
        let out_cols: usize = col_ranges.iter().map(|&(a, b)| b - a).sum();
        match self {
            Self::Gguf(g) => {
                let info = g.tensor_info(name)?;
                let raw = g.tensor_bytes_by_info(info);
                let k_full = info.dims[0];
                let n_rows = info.dims[1];
                let br: Vec<(usize, usize)> = col_ranges
                    .iter()
                    .map(|&(c0, c1)| (info.ggml_type.nbytes(c0), info.ggml_type.nbytes(c1)))
                    .collect();
                let sub = extract_cols_bytes(raw, n_rows, info.ggml_type.nbytes(k_full), &br);
                upload_matrix_raw(dev, info.ggml_type, &sub, n_rows, out_cols, staging, stream)
            }
            Self::NvFp4(n) => {
                let e = n.tensor(name)?;
                let k_full = e.dims[0];
                let n_rows = e.dims[1];
                if e.dtype == "nvfp4" {
                    let qs_br: Vec<(usize, usize)> = col_ranges.iter().map(|&(c0, c1)| (c0 / 2, c1 / 2)).collect();
                    let sc_br: Vec<(usize, usize)> = col_ranges.iter().map(|&(c0, c1)| (c0 / 16, c1 / 16)).collect();
                    let qs_sub = extract_cols_bytes(n.qs_bytes(e), n_rows, k_full / 2, &qs_br);
                    let sc_sub = extract_cols_bytes(n.scales_bytes(e), n_rows, k_full / 16, &sc_br);
                    let qs = upload_raw_buf(dev, &qs_sub, stream)?;
                    let scales = upload_raw_buf(dev, &sc_sub, stream)?;
                    Ok(GpuMatrix::NvFp4 {
                        qs,
                        scales,
                        tensor_scale: e.tensor_scales[0],
                        n_rows,
                        k_cols: out_cols,
                    })
                } else {
                    let gt = entry_ggml_type(e)?;
                    let br: Vec<(usize, usize)> = col_ranges
                        .iter()
                        .map(|&(c0, c1)| (gt.nbytes(c0), gt.nbytes(c1)))
                        .collect();
                    let sub = extract_cols_bytes(n.qs_bytes(e), n_rows, gt.nbytes(k_full), &br);
                    upload_matrix_raw(dev, gt, &sub, n_rows, out_cols, staging, stream)
                }
            }
        }
    }

    fn load_moe_experts(
        &self,
        name: &str,
        dev: i32,
        gpu_expert_limit: usize,
        rank: usize,
        world_size: usize,
        split_rows: bool,
        staging: &mut DevBuf,
        stream: *mut c_void,
    ) -> Result<GpuExpertMatrix> {
        match self {
            Self::Gguf(g) => {
                let info = g.tensor_info(name)?;
                let raw = g.tensor_bytes_by_info(info);
                let k_full = info.dims[0];
                let r_full = info.dims[1];
                let exp_raw_bytes = info.ggml_type.nbytes(k_full * r_full);

                let (r_loc, k_loc) = if world_size == 1 {
                    (r_full, k_full)
                } else if split_rows {
                    (r_full / world_size, k_full)
                } else {
                    (r_full, k_full / world_size)
                };

                if gpu_expert_limit == 0 {
                    return match info.ggml_type {
                        GgmlType::Q8_0 => Ok(GpuExpertMatrix::Q8Soa {
                            qs: DevBuf::alloc(dev, 256)?,
                            ds: DevBuf::alloc(dev, 256)?,
                        }),
                        GgmlType::Q4K => Ok(GpuExpertMatrix::Q4K { data: DevBuf::alloc(dev, 256)?, overflow: None }),
                        GgmlType::Q5K => Ok(GpuExpertMatrix::Q5K { data: DevBuf::alloc(dev, 256)?, overflow: None }),
                        GgmlType::Iq4Xs => Ok(GpuExpertMatrix::Iq4Xs { data: DevBuf::alloc(dev, 256)?, overflow: None }),
                        GgmlType::Q6K => Ok(GpuExpertMatrix::Q6KSoa {
                            ql: DevBuf::alloc(dev, 256)?,
                            qh: DevBuf::alloc(dev, 256)?,
                            scales: DevBuf::alloc(dev, 256)?,
                            d: DevBuf::alloc(dev, 256)?,
                            overflow: None,
                        }),
                        GgmlType::Bf16 => Ok(GpuExpertMatrix::Bf16 {
                            data: DevBuf::alloc(dev, 256)?,
                        }),
                        other => bail!("unsupported MoE expert type {:?}", other),
                    };
                }

                match info.ggml_type {
                    GgmlType::Q8_0 => {
                        let total_rows = gpu_expert_limit * r_loc;
                        let qs = DevBuf::alloc(dev, total_rows * k_loc)?;
                        let ds = DevBuf::alloc(dev, total_rows * (k_loc / 32) * 2)?;
                        let exp_out_bytes = GgmlType::Q8_0.nbytes(r_loc * k_loc);
                        let row_b = GgmlType::Q8_0.nbytes(k_full);
                        let mut host_tmp: Vec<u8>;
                        for e in 0..gpu_expert_limit {
                            let eraw = &raw[e * exp_raw_bytes..(e + 1) * exp_raw_bytes];
                            let slice_bytes: &[u8] = if world_size == 1 {
                                eraw
                            } else if split_rows {
                                let r0 = rank * r_loc;
                                slice_rows_bytes(eraw, row_b, r0, r0 + r_loc)
                            } else {
                                let c0 = rank * k_loc;
                                let br = [(GgmlType::Q8_0.nbytes(c0), GgmlType::Q8_0.nbytes(c0 + k_loc))];
                                host_tmp = extract_cols_bytes(eraw, r_full, row_b, &br);
                                &host_tmp
                            };
                            unsafe {
                                q4_cuda_set_device(dev);
                                let err = q4_cuda_memcpy_h2d(staging.ptr, slice_bytes.as_ptr() as *const c_void, exp_out_bytes, stream);
                                if err != 0 { bail!("MoE H2D failed: {}", err); }
                                q4_repack_q8_0_to_soa(
                                    staging.ptr,
                                    qs.as_i8_mut().add(e * r_loc * k_loc),
                                    ds.as_u16_mut().add(e * r_loc * (k_loc / 32)),
                                    r_loc as i64,
                                    k_loc as i64,
                                    stream,
                                );
                                q4_cuda_stream_sync(stream);
                            }
                        }
                        Ok(GpuExpertMatrix::Q8Soa { qs, ds })
                    }
                    GgmlType::Bf16 => {
                        let exp_out_bytes = r_loc * k_loc * 2;
                        let data = DevBuf::alloc(dev, gpu_expert_limit * exp_out_bytes)?;
                        let row_b = k_full * 2;
                        let mut host_tmp: Vec<u8>;
                        for e in 0..gpu_expert_limit {
                            let eraw = &raw[e * exp_raw_bytes..(e + 1) * exp_raw_bytes];
                            let slice_bytes: &[u8] = if world_size == 1 {
                                eraw
                            } else if split_rows {
                                let r0 = rank * r_loc;
                                slice_rows_bytes(eraw, row_b, r0, r0 + r_loc)
                            } else {
                                let c0 = rank * k_loc;
                                let br = [(c0 * 2, (c0 + k_loc) * 2)];
                                host_tmp = extract_cols_bytes(eraw, r_full, row_b, &br);
                                &host_tmp
                            };
                            unsafe {
                                q4_cuda_set_device(dev);
                                let err = q4_cuda_memcpy_h2d(
                                    (data.ptr as *mut u8).add(e * exp_out_bytes) as *mut c_void,
                                    slice_bytes.as_ptr() as *const c_void,
                                    exp_out_bytes,
                                    stream,
                                );
                                if err != 0 { bail!("MoE BF16 H2D failed: {}", err); }
                                if world_size > 1 && !split_rows {
                                    q4_cuda_stream_sync(stream);
                                }
                            }
                        }
                        unsafe { q4_cuda_stream_sync(stream); }
                        Ok(GpuExpertMatrix::Bf16 { data })
                    }
                    GgmlType::Q4K | GgmlType::Q5K | GgmlType::Iq4Xs => {
                        let gt = info.ggml_type;
                        let n_total = info.dims.get(2).copied().unwrap_or(gpu_expert_limit);
                        let exp_out_bytes = gt.nbytes(r_loc * k_loc);
                        let data = DevBuf::alloc(dev, (gpu_expert_limit * exp_out_bytes).max(256))?;
                        let row_b = gt.nbytes(k_full);
                        let mut host_tmp: Vec<u8>;
                        for e in 0..gpu_expert_limit {
                            let eraw = &raw[e * exp_raw_bytes..(e + 1) * exp_raw_bytes];
                            let slice_bytes: &[u8] = if world_size == 1 {
                                eraw
                            } else if split_rows {
                                let r0 = rank * r_loc;
                                slice_rows_bytes(eraw, row_b, r0, r0 + r_loc)
                            } else {
                                let c0 = rank * k_loc;
                                let br = [(gt.nbytes(c0), gt.nbytes(c0 + k_loc))];
                                host_tmp = extract_cols_bytes(eraw, r_full, row_b, &br);
                                &host_tmp
                            };
                            unsafe {
                                q4_cuda_set_device(dev);
                                let err = q4_cuda_memcpy_h2d(
                                    (data.ptr as *mut u8).add(e * exp_out_bytes) as *mut c_void,
                                    slice_bytes.as_ptr() as *const c_void,
                                    exp_out_bytes,
                                    stream,
                                );
                                if err != 0 { bail!("MoE {:?} H2D failed: {}", gt, err); }
                                q4_cuda_stream_sync(stream);
                            }
                        }
                        let overflow = if gpu_expert_limit < n_total {
                            let n_ov = n_total - gpu_expert_limit;
                            let ov_buf = DevBuf::alloc_zero_copy_host(dev, n_ov * exp_out_bytes)?;
                            for oi in 0..n_ov {
                                let e = gpu_expert_limit + oi;
                                let eraw = &raw[e * exp_raw_bytes..(e + 1) * exp_raw_bytes];
                                let slice_bytes: &[u8] = if world_size == 1 {
                                    eraw
                                } else if split_rows {
                                    let r0 = rank * r_loc;
                                    slice_rows_bytes(eraw, row_b, r0, r0 + r_loc)
                                } else {
                                    let c0 = rank * k_loc;
                                    let br = [(gt.nbytes(c0), gt.nbytes(c0 + k_loc))];
                                    host_tmp = extract_cols_bytes(eraw, r_full, row_b, &br);
                                    &host_tmp
                                };
                                unsafe {
                                    std::ptr::copy_nonoverlapping(
                                        slice_bytes.as_ptr(),
                                        (ov_buf.ptr as *mut u8).add(oi * exp_out_bytes),
                                        exp_out_bytes,
                                    );
                                }
                            }
                            Some(ov_buf)
                        } else {
                            None
                        };
                        match gt {
                            GgmlType::Q4K => Ok(GpuExpertMatrix::Q4K { data, overflow }),
                            GgmlType::Q5K => Ok(GpuExpertMatrix::Q5K { data, overflow }),
                            _ => Ok(GpuExpertMatrix::Iq4Xs { data, overflow }),
                        }
                    }
                    GgmlType::Q6K => {
                        let n_total = info.dims.get(2).copied().unwrap_or(gpu_expert_limit);
                        let nsb_loc = k_loc / 256;
                        let exp_sb = r_loc * nsb_loc;
                        let tot_sb = gpu_expert_limit * exp_sb;
                        let ql = DevBuf::alloc(dev, (tot_sb * 128).max(256))?;
                        let qh = DevBuf::alloc(dev, (tot_sb * 64).max(256))?;
                        let scales = DevBuf::alloc(dev, (tot_sb * 16).max(256))?;
                        let d = DevBuf::alloc(dev, (tot_sb * 2).max(256))?;
                        let exp_out_bytes = GgmlType::Q6K.nbytes(r_loc * k_loc);
                        let row_b = GgmlType::Q6K.nbytes(k_full);
                        let mut host_tmp: Vec<u8>;
                        for e in 0..gpu_expert_limit {
                            let eraw = &raw[e * exp_raw_bytes..(e + 1) * exp_raw_bytes];
                            let slice_bytes: &[u8] = if world_size == 1 {
                                eraw
                            } else if split_rows {
                                let r0 = rank * r_loc;
                                slice_rows_bytes(eraw, row_b, r0, r0 + r_loc)
                            } else {
                                let c0 = rank * k_loc;
                                let br = [(GgmlType::Q6K.nbytes(c0), GgmlType::Q6K.nbytes(c0 + k_loc))];
                                host_tmp = extract_cols_bytes(eraw, r_full, row_b, &br);
                                &host_tmp
                            };
                            let sb_off = e * exp_sb;
                            unsafe {
                                q4_cuda_set_device(dev);
                                let err = q4_cuda_memcpy_h2d(staging.ptr, slice_bytes.as_ptr() as *const c_void, exp_out_bytes, stream);
                                if err != 0 { bail!("MoE Q6K H2D failed: {}", err); }
                                q4_repack_q6_k_to_soa(
                                    staging.ptr,
                                    (ql.ptr as *mut u8).add(sb_off * 128),
                                    (qh.ptr as *mut u8).add(sb_off * 64),
                                    (scales.ptr as *mut i8).add(sb_off * 16),
                                    d.as_u16_mut().add(sb_off),
                                    r_loc as i64,
                                    k_loc as i64,
                                    stream,
                                );
                                q4_cuda_stream_sync(stream);
                            }
                        }
                        let overflow = if gpu_expert_limit < n_total {
                            let n_ov = n_total - gpu_expert_limit;
                            let mut ov_raw = Vec::with_capacity(n_ov * exp_out_bytes);
                            for oi in 0..n_ov {
                                let e = gpu_expert_limit + oi;
                                let eraw = &raw[e * exp_raw_bytes..(e + 1) * exp_raw_bytes];
                                if world_size == 1 {
                                    ov_raw.extend_from_slice(eraw);
                                } else if split_rows {
                                    let r0 = rank * r_loc;
                                    ov_raw.extend_from_slice(slice_rows_bytes(eraw, row_b, r0, r0 + r_loc));
                                } else {
                                    let c0 = rank * k_loc;
                                    let br = [(GgmlType::Q6K.nbytes(c0), GgmlType::Q6K.nbytes(c0 + k_loc))];
                                    ov_raw.extend_from_slice(&extract_cols_bytes(eraw, r_full, row_b, &br));
                                }
                            }
                            Some(repack_q6_k_host_to_zero_copy(&ov_raw, dev, n_ov * exp_sb)?)
                        } else {
                            None
                        };
                        Ok(GpuExpertMatrix::Q6KSoa { ql, qh, scales, d, overflow })
                    }
                    other => bail!("unsupported MoE expert type {:?}", other),
                }
            }
            Self::NvFp4(n) => {
                let entry = n.tensor(name)?;
                if entry.dtype != "nvfp4" {
                    bail!("expected nvfp4 MoE tensor for {}, got {}", name, entry.dtype);
                }
                let k_full = entry.dims[0];
                let r_full = entry.dims[1];
                let (r_loc, k_loc) = if world_size == 1 {
                    (r_full, k_full)
                } else if split_rows {
                    (r_full / world_size, k_full)
                } else {
                    (r_full, k_full / world_size)
                };

                if gpu_expert_limit == 0 {
                    return Ok(GpuExpertMatrix::NvFp4 {
                        qs: DevBuf::alloc(dev, 256)?,
                        scales: DevBuf::alloc(dev, 256)?,
                        tensor_scales: DevBuf::alloc(dev, 256)?,
                    });
                }

                let qs_all = n.qs_bytes(entry);
                let sc_all = n.scales_bytes(entry);
                let exp_qs_full = r_full * (k_full / 2);
                let exp_sc_full = r_full * (k_full / 16);
                let exp_qs_out = r_loc * (k_loc / 2);
                let exp_sc_out = r_loc * (k_loc / 16);

                let qs = DevBuf::alloc(dev, gpu_expert_limit * exp_qs_out)?;
                let scales = DevBuf::alloc(dev, gpu_expert_limit * exp_sc_out)?;
                let tscales_slice = &entry.tensor_scales[..gpu_expert_limit];
                let tensor_scales = upload_raw_buf(
                    dev,
                    unsafe {
                        std::slice::from_raw_parts(
                            tscales_slice.as_ptr() as *const u8,
                            tscales_slice.len() * 4,
                        )
                    },
                    stream,
                )?;

                if world_size == 1 {
                    unsafe {
                        q4_cuda_set_device(dev);
                        let e1 = q4_cuda_memcpy_h2d(qs.ptr, qs_all.as_ptr() as *const c_void, gpu_expert_limit * exp_qs_out, stream);
                        let e2 = q4_cuda_memcpy_h2d(scales.ptr, sc_all.as_ptr() as *const c_void, gpu_expert_limit * exp_sc_out, stream);
                        if e1 != 0 || e2 != 0 { bail!("NVFP4 MoE H2D failed"); }
                    }
                } else {
                    // Build contiguous sliced host buffer for fast single DMA upload
                    let mut h_qs = vec![0u8; gpu_expert_limit * exp_qs_out];
                    let mut h_sc = vec![0u8; gpu_expert_limit * exp_sc_out];
                    for e in 0..gpu_expert_limit {
                        let eqs = &qs_all[e * exp_qs_full..(e + 1) * exp_qs_full];
                        let esc = &sc_all[e * exp_sc_full..(e + 1) * exp_sc_full];
                        if split_rows {
                            let r0 = rank * r_loc;
                            let qsl = slice_rows_bytes(eqs, k_full / 2, r0, r0 + r_loc);
                            let ssl = slice_rows_bytes(esc, k_full / 16, r0, r0 + r_loc);
                            h_qs[e * exp_qs_out..(e + 1) * exp_qs_out].copy_from_slice(qsl);
                            h_sc[e * exp_sc_out..(e + 1) * exp_sc_out].copy_from_slice(ssl);
                        } else {
                            let c0 = rank * k_loc;
                            let qsub = extract_cols_bytes(eqs, r_full, k_full / 2, &[(c0 / 2, (c0 + k_loc) / 2)]);
                            let ssub = extract_cols_bytes(esc, r_full, k_full / 16, &[(c0 / 16, (c0 + k_loc) / 16)]);
                            h_qs[e * exp_qs_out..(e + 1) * exp_qs_out].copy_from_slice(&qsub);
                            h_sc[e * exp_sc_out..(e + 1) * exp_sc_out].copy_from_slice(&ssub);
                        }
                    }
                    unsafe {
                        q4_cuda_set_device(dev);
                        let e1 = q4_cuda_memcpy_h2d(qs.ptr, h_qs.as_ptr() as *const c_void, h_qs.len(), stream);
                        let e2 = q4_cuda_memcpy_h2d(scales.ptr, h_sc.as_ptr() as *const c_void, h_sc.len(), stream);
                        if e1 != 0 || e2 != 0 { bail!("NVFP4 TP=2 MoE H2D failed"); }
                    }
                }
                unsafe { q4_cuda_stream_sync(stream); }
                Ok(GpuExpertMatrix::NvFp4 { qs, scales, tensor_scales })
            }
        }
    }
}

pub fn compute_gpu_expert_limit(
    src: &TensorSource,
    cfg: &Qwen4Config,
    world_size: usize,
    vram_budget_gib_per_gpu: f64,
    override_limit: Option<usize>,
) -> Result<usize> {
    if let Some(lim) = override_limit {
        return Ok(lim.min(cfg.n_experts));
    }
    let (bytes_per_exp_3, dense_gib_per_gpu) = match src {
        TensorSource::Gguf(gguf) => {
            let mut total_moe_per_exp = 0.0f64;
            for il in 0..cfg.n_layers {
                for suffix in ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"] {
                    let info = gguf.tensor_info(&format!("blk.{}.{}", il, suffix))?;
                    total_moe_per_exp += info.ggml_type.nbytes(cfg.n_embd * cfg.moe_inter) as f64;
                }
            }
            let b3 = total_moe_per_exp / (cfg.n_layers as f64);
            let mut non_moe_bytes = 0.0f64;
            let mtp_prefix = format!("blk.{}.", cfg.n_layers);
            for (name, info) in &gguf.tensors {
                if name == "per_layer_token_embd.weight"
                    || (world_size == 1 && name == "token_embd.weight" && matches!(info.ggml_type, GgmlType::Iq4Nl | GgmlType::Q5K))
                    || name.starts_with(&mtp_prefix)
                    || name.contains("ffn_gate_exps")
                    || name.contains("ffn_up_exps")
                    || name.contains("ffn_down_exps")
                {
                    continue;
                }
                let sz = info.nbytes as f64;
                let sharded = name == "output.weight"
                    || name.contains("attn_q.weight")
                    || name.contains("attn_k.weight")
                    || name.contains("attn_v.weight")
                    || name.contains("attn_output.weight")
                    || name.contains("attn_qkv_gate.weight")
                    || name.contains("ssm_out.weight")
                    || name.contains("shexp.weight");
                non_moe_bytes += if sharded { sz / (world_size as f64) } else { sz };
            }
            let dense = non_moe_bytes / (1024.0 * 1024.0 * 1024.0) + 0.65;
            (b3, dense)
        }
        TensorSource::NvFp4(nv) => {
            // Exact 4.5 bpw = 9/16 bytes/param for NVFP4 experts + exact manifest non-MoE size
            let b3 = ((cfg.n_embd * cfg.moe_inter * 9 / 16) * 3) as f64;
            let mut non_moe_bytes = 0.0f64;
            let mtp_prefix = format!("blk.{}.", cfg.n_layers);
            for (name, e) in &nv.manifest.tensors {
                if name.starts_with(&mtp_prefix)
                    || (world_size == 1 && name == "token_embd.weight" && e.dtype == "nvfp4")
                    || name.contains("ffn_gate_exps")
                    || name.contains("ffn_up_exps")
                    || name.contains("ffn_down_exps")
                {
                    continue;
                }
                let mut sz = (e.qs_bytes + e.scales_bytes) as f64;
                if (name.contains("hc_") || name.contains("output_hc")) && e.dtype == "bf16" {
                    sz *= 17.0 / 32.0; // quantized to Q8_0 on load
                }
                let sharded = name == "output.weight"
                    || name.contains("attn_q.weight")
                    || name.contains("attn_k.weight")
                    || name.contains("attn_v.weight")
                    || name.contains("attn_output.weight")
                    || name.contains("attn_qkv_gate.weight")
                    || name.contains("ssm_out.weight")
                    || name.contains("shexp.weight");
                non_moe_bytes += if sharded { sz / (world_size as f64) } else { sz };
            }
            let dense = non_moe_bytes / (1024.0 * 1024.0 * 1024.0) + 0.55;
            (b3, dense)
        }
    };

    let bytes_per_expert_all_layers_per_gpu =
        (bytes_per_exp_3 * cfg.n_layers as f64) / (world_size as f64);
    let avail_bytes = ((vram_budget_gib_per_gpu - dense_gib_per_gpu).max(0.0)) * (1024.0 * 1024.0 * 1024.0);
    let max_exp = (avail_bytes / bytes_per_expert_all_layers_per_gpu).floor() as usize;
    Ok(max_exp.min(cfg.n_experts))
}

fn should_use_q8_hc(src: &TensorSource, probe_tensor: &str) -> bool {
    match src {
        TensorSource::NvFp4(_) => true,
        TensorSource::Gguf(g) => g
            .tensor_info(probe_tensor)
            .map(|t| t.ggml_type != GgmlType::Bf16)
            .unwrap_or(false),
    }
}

fn quantize_matrix_bf16_to_q8_0(mat: GpuMatrix, dev: i32, stream: *mut c_void) -> Result<GpuMatrix> {
    match mat {
        GpuMatrix::Bf16 { data, n_rows, k_cols } if k_cols % 32 == 0 => {
            let qs = DevBuf::alloc(dev, n_rows * k_cols)?;
            let ds = DevBuf::alloc(dev, n_rows * (k_cols / 32) * 2)?;
            unsafe {
                q4_cuda_set_device(dev);
                q4_quantize_bf16_to_q8_0_soa(
                    data.as_u16(),
                    qs.as_i8_mut(),
                    ds.as_u16_mut(),
                    n_rows as i32,
                    k_cols as i32,
                    stream,
                );
                q4_cuda_stream_sync(stream);
            }
            Ok(GpuMatrix::Q8Soa { qs, ds, n_rows, k_cols })
        }
        other => Ok(other),
    }
}

fn load_hc_weights(
    src: &TensorSource,
    prefix: &str,
    is_head: bool,
    use_q8: bool,
    dev: i32,
    staging: &mut DevBuf,
    stream: *mut c_void,
) -> Result<HcWeights> {
    let norm_name = format!("{}_norm.weight", prefix);
    let up_name = format!("{}_up.weight", prefix);
    let down_name = if is_head {
        format!("{}_down.weight", prefix)
    } else {
        format!("{}_down_inject.weight", prefix)
    };
    let norm = upload_raw_buf(dev, src.raw_bytes(&norm_name)?, stream)?;
    let mut down_inject = src.load_matrix_full(&down_name, dev, staging, stream)?;
    let mut up = src.load_matrix_full(&up_name, dev, staging, stream)?;
    if use_q8 {
        if let GpuMatrix::Bf16 { k_cols, .. } = &down_inject {
            if *k_cols == 8192 {
                down_inject = quantize_matrix_bf16_to_q8_0(down_inject, dev, stream)?;
            }
        }
        if let GpuMatrix::Bf16 { n_rows, k_cols, .. } = &up {
            if *k_cols == 256 && *n_rows % 32 == 0 {
                up = quantize_matrix_bf16_to_q8_0(up, dev, stream)?;
            }
        }
    }
    Ok(HcWeights { norm, down_inject, up })
}

pub fn load_gpu_shard(
    src: &TensorSource,
    cfg: &Qwen4Config,
    rank: usize,
    world_size: usize,
    dev: i32,
    gpu_expert_limit: usize,
    mtp_src: Option<&TensorSource>,
    stream: *mut c_void,
) -> Result<GpuShardWeights> {
    unsafe {
        let e = q4_cuda_set_device(dev);
        if e != 0 { bail!("cudaSetDevice({}) failed: {}", dev, e); }
    }
    let mut staging = DevBuf::alloc(dev, 64 * 1024 * 1024)?;

    let use_q8_hc = should_use_q8_hc(src, "blk.0.ffn_gate_exps.weight");
    let tok_embd = if world_size == 1 {
        match src {
            TensorSource::Gguf(_) if matches!(src.ggml_type("token_embd.weight"), Ok(GgmlType::Iq4Nl | GgmlType::Q5K)) => {
                let raw = src.raw_bytes("token_embd.weight")?;
                let dims = src.dims("token_embd.weight")?;
                match src.ggml_type("token_embd.weight")? {
                    GgmlType::Iq4Nl => GpuMatrix::Iq4Nl { data: upload_zero_copy_buf(dev, raw)? },
                    GgmlType::Q5K => GpuMatrix::Q5K { data: upload_zero_copy_buf(dev, raw)?, k_cols: dims[0], n_rows: dims[1] },
                    _ => unreachable!(),
                }
            }
            TensorSource::NvFp4(n) if n.tensor("token_embd.weight").map(|e| e.dtype == "nvfp4").unwrap_or(false) => {
                let e = n.tensor("token_embd.weight")?;
                GpuMatrix::NvFp4 {
                    qs: upload_zero_copy_buf(dev, n.qs_bytes(e))?,
                    scales: upload_zero_copy_buf(dev, n.scales_bytes(e))?,
                    tensor_scale: e.tensor_scales[0],
                    n_rows: e.dims[1],
                    k_cols: e.dims[0],
                }
            }
            _ => src.load_matrix_full("token_embd.weight", dev, &mut staging, stream)?,
        }
    } else {
        src.load_matrix_full("token_embd.weight", dev, &mut staging, stream)?
    };
    let hc_head = load_hc_weights(src, "output_hc", true, use_q8_hc, dev, &mut staging, stream)?;

    let vocab_per_rank = (cfg.n_vocab + world_size - 1) / world_size;
    let vocab_offset = rank * vocab_per_rank;
    let vocab_end = (vocab_offset + vocab_per_rank).min(cfg.n_vocab);
    let vocab_local = vocab_end - vocab_offset;
    let output_shard = src.load_matrix_row_ranges(
        "output.weight",
        Some(&[(vocab_offset, vocab_end)]),
        dev,
        &mut staging,
        stream,
    )?;

    let mut layers = Vec::with_capacity(cfg.n_layers);
    for il in 0..cfg.n_layers {
        let ple = if cfg.ple_layer == Some(il) {
            Some(PleLayerWeights {
                key: src.load_matrix_full(&format!("blk.{}.ple_key.weight", il), dev, &mut staging, stream)?,
                value: src.load_matrix_full(&format!("blk.{}.ple_value.weight", il), dev, &mut staging, stream)?,
                norm_key: upload_raw_buf(dev, src.raw_bytes(&format!("blk.{}.ple_norm_key.weight", il))?, stream)?,
                norm_query: upload_raw_buf(dev, src.raw_bytes(&format!("blk.{}.ple_norm_query.weight", il))?, stream)?,
                norm_conv: upload_raw_buf(dev, src.raw_bytes(&format!("blk.{}.ple_norm_conv.weight", il))?, stream)?,
                conv1d_bf16: {
                    let cname = format!("blk.{}.ple_conv1d.weight", il);
                    let raw = src.raw_bytes(&cname)?;
                    match src.ggml_type(&cname)? {
                        GgmlType::Bf16 => upload_raw_buf(dev, raw, stream)?,
                        GgmlType::F16 => {
                            let n = raw.len() / 2;
                            let mut bf = vec![0u8; n * 2];
                            for i in 0..n {
                                let v = f16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]).to_f32();
                                let b = bf16::from_f32(v).to_le_bytes();
                                bf[2 * i] = b[0];
                                bf[2 * i + 1] = b[1];
                            }
                            upload_raw_buf(dev, &bf, stream)?
                        }
                        GgmlType::F32 => {
                            let n = raw.len() / 4;
                            let mut bf = vec![0u8; n * 2];
                            for i in 0..n {
                                let v = f32::from_le_bytes([raw[4 * i], raw[4 * i + 1], raw[4 * i + 2], raw[4 * i + 3]]);
                                let b = bf16::from_f32(v).to_le_bytes();
                                bf[2 * i] = b[0];
                                bf[2 * i + 1] = b[1];
                            }
                            upload_raw_buf(dev, &bf, stream)?
                        }
                        other => bail!("unsupported ple_conv1d type {:?}", other),
                    }
                },
            })
        } else {
            None
        };

        let hc_attn = load_hc_weights(src, &format!("blk.{}.hc_attn", il), false, use_q8_hc, dev, &mut staging, stream)?;
        let hc_ffn = load_hc_weights(src, &format!("blk.{}.hc_ffn", il), false, use_q8_hc, dev, &mut staging, stream)?;

        let attn = if cfg.is_recurrent[il] {
            load_deltanet_layer(src, cfg, il, rank, world_size, dev, &mut staging, stream)?
        } else {
            load_full_attn_layer(src, cfg, il, rank, world_size, dev, &mut staging, stream)?
        };

        let moe = load_moe_layer(src, cfg, il, rank, world_size, dev, gpu_expert_limit, use_q8_hc, &mut staging, stream)?;

        layers.push(LayerWeights { ple, hc_attn, attn, hc_ffn, moe });
    }

    let mtp = if let Some(ms) = mtp_src {
        Some(load_mtp_weights(ms, cfg, rank, world_size, dev, &mut staging, stream)?)
    } else {
        None
    };

    // Build an NVFP4 shadow copy of BF16 output_shard exclusively for speculative MTP draft steps
    // (cuts draft lm_head 4x: 539us -> ~135us/step; trunk verification still uses exact BF16 output_shard!)
    let mtp_output_shard = if mtp.is_some() {
        try_quantize_bf16_to_nvfp4_on_gpu(&output_shard, dev, stream)
    } else {
        None
    };

    unsafe { q4_cuda_stream_sync(stream); }

    let mut total_vram = tok_embd.vram_bytes()
        + hc_head.norm.bytes + hc_head.down_inject.vram_bytes() + hc_head.up.vram_bytes()
        + output_shard.vram_bytes()
        + mtp_output_shard.as_ref().map(|m| m.vram_bytes()).unwrap_or(0);
    for l in &layers {
        total_vram += l.hc_attn.norm.bytes + l.hc_attn.down_inject.vram_bytes() + l.hc_attn.up.vram_bytes();
        total_vram += l.hc_ffn.norm.bytes + l.hc_ffn.down_inject.vram_bytes() + l.hc_ffn.up.vram_bytes();
        total_vram += l.moe.router.vram_bytes() + l.moe.gate_exps.vram_bytes() + l.moe.up_exps.vram_bytes()
            + l.moe.down_exps.vram_bytes() + l.moe.shexp_gate_inp_f32.bytes
            + l.moe.shexp_gate.vram_bytes() + l.moe.shexp_up.vram_bytes() + l.moe.shexp_down.vram_bytes();
        match &l.attn {
            AttnWeights::DeltaNet(d) => {
                total_vram += d.qkv_gate.vram_bytes() + d.conv1d.bytes + d.dt_bias.bytes + d.ssm_a.bytes
                    + d.beta_alpha.vram_bytes() + d.ssm_norm.bytes + d.ssm_out.vram_bytes();
            }
            AttnWeights::FullAttn(f) => {
                total_vram += f.wq.vram_bytes() + f.wk.vram_bytes() + f.wv.vram_bytes() + f.wo.vram_bytes()
                    + f.q_norm.bytes + f.k_norm.bytes + f.idx_q_proj.vram_bytes() + f.idx_k_proj.vram_bytes()
                    + f.idx_q_norm.bytes + f.idx_k_norm.bytes;
            }
        }
        if let Some(p) = &l.ple {
            total_vram += p.key.vram_bytes() + p.value.vram_bytes() + p.norm_key.bytes
                + p.norm_query.bytes + p.norm_conv.bytes + p.conv1d_bf16.bytes;
        }
    }

    Ok(GpuShardWeights {
        tok_embd,
        layers,
        hc_head,
        output_shard,
        mtp_output_shard,
        vocab_offset,
        vocab_local,
        mtp,
        total_vram_bytes: total_vram,
    })
}

fn try_quantize_bf16_to_nvfp4_on_gpu(
    mat: &GpuMatrix,
    dev: i32,
    stream: *mut c_void,
) -> Option<GpuMatrix> {
    let GpuMatrix::Bf16 { data, n_rows, k_cols } = mat else {
        return None;
    };
    if *k_cols % 256 != 0 || *n_rows == 0 {
        return None;
    }
    let n_elems = n_rows.checked_mul(*k_cols)?;
    let need_bytes = n_elems / 2 + n_elems / 16;
    let mut free_b: usize = 0;
    let mut tot_b: usize = 0;
    unsafe {
        q4_cuda_set_device(dev);
        if q4_cuda_mem_info(&mut free_b, &mut tot_b) != 0 {
            return None;
        }
    }
    // Keep >=2.5 GiB headroom for KV cache + scratch buffers before allocating shadow draft lm_head
    if free_b < need_bytes + 2_500_000_000 {
        return None;
    }
    let qs = DevBuf::alloc(dev, n_elems / 2).ok()?;
    let scales = DevBuf::alloc(dev, n_elems / 16).ok()?;
    let d_tscale = DevBuf::alloc(dev, 4).ok()?;
    let d_scratch = DevBuf::alloc(dev, 4).ok()?;
    let mut ts_host = 0.0f32;
    unsafe {
        q4_cuda_set_device(dev);
        q4_quantize_bf16_to_nvfp4(
            data.as_u16(),
            qs.ptr as *mut u8,
            scales.ptr as *mut u8,
            d_tscale.as_f32_mut(),
            d_scratch.as_u32_mut(),
            *n_rows as i64,
            *k_cols as i64,
            stream,
        );
        q4_cuda_memcpy_d2h(
            &mut ts_host as *mut f32 as *mut c_void,
            d_tscale.ptr,
            4,
            stream,
        );
        q4_cuda_stream_sync(stream);
    }
    Some(GpuMatrix::NvFp4 {
        qs,
        scales,
        tensor_scale: ts_host,
        n_rows: *n_rows,
        k_cols: *k_cols,
    })
}

fn load_deltanet_layer(
    src: &TensorSource,
    cfg: &Qwen4Config,
    il: usize,
    rank: usize,
    world_size: usize,
    dev: i32,
    staging: &mut DevBuf,
    stream: *mut c_void,
) -> Result<AttnWeights> {
    let hd = cfg.ssm_state_size;
    let kh = cfg.ssm_k_heads;
    let vh = cfg.ssm_v_heads;
    let key_dim = kh * hd;
    let val_dim = vh * hd;
    let conv_dim = 2 * key_dim + val_dim;

    let qkvz_name = format!("blk.{}.attn_qkv_gate.weight", il);
    let conv_raw = src.raw_bytes(&format!("blk.{}.ssm_conv1d.weight", il))?;
    let dt_raw = src.raw_bytes(&format!("blk.{}.ssm_dt.bias", il))?;
    let a_raw = src.raw_bytes(&format!("blk.{}.ssm_a", il))?;
    let ba_name = format!("blk.{}.ssm_beta_alpha.weight", il);
    let norm_raw = src.raw_bytes(&format!("blk.{}.ssm_norm.weight", il))?;
    let out_name = format!("blk.{}.ssm_out.weight", il);

    if world_size == 1 {
        return Ok(AttnWeights::DeltaNet(DeltaNetLayerWeights {
            qkv_gate: src.load_matrix_full(&qkvz_name, dev, staging, stream)?,
            conv1d: upload_raw_buf(dev, conv_raw, stream)?,
            dt_bias: upload_raw_buf(dev, dt_raw, stream)?,
            ssm_a: upload_raw_buf(dev, a_raw, stream)?,
            beta_alpha: src.load_matrix_full(&ba_name, dev, staging, stream)?,
            ssm_norm: upload_raw_buf(dev, norm_raw, stream)?,
            ssm_out: src.load_matrix_full(&out_name, dev, staging, stream)?,
        }));
    }

    // Exact modulo-16 TP=2 split preserving local_vh % 8 == local_kh
    let kh_loc = kh / 2;
    let k0 = rank * kh_loc;
    let v0a = rank * kh_loc;
    let v0b = kh + rank * kh_loc;

    let qkvz_ranges = [
        (k0 * hd, (k0 + kh_loc) * hd),
        (key_dim + k0 * hd, key_dim + (k0 + kh_loc) * hd),
        (2 * key_dim + v0a * hd, 2 * key_dim + (v0a + kh_loc) * hd),
        (2 * key_dim + v0b * hd, 2 * key_dim + (v0b + kh_loc) * hd),
        (conv_dim + v0a * hd, conv_dim + (v0a + kh_loc) * hd),
        (conv_dim + v0b * hd, conv_dim + (v0b + kh_loc) * hd),
    ];
    let qkv_gate = src.load_matrix_row_ranges(&qkvz_name, Some(&qkvz_ranges), dev, staging, stream)?;

    let conv_ranges = [
        (k0 * hd, (k0 + kh_loc) * hd),
        (key_dim + k0 * hd, key_dim + (k0 + kh_loc) * hd),
        (2 * key_dim + v0a * hd, 2 * key_dim + (v0a + kh_loc) * hd),
        (2 * key_dim + v0b * hd, 2 * key_dim + (v0b + kh_loc) * hd),
    ];
    let conv_sub = extract_rows_bytes(conv_raw, cfg.ssm_conv_kernel * 4, &conv_ranges);
    let conv1d = upload_raw_buf(dev, &conv_sub, stream)?;

    let v_head_ranges = [(v0a, v0a + kh_loc), (v0b, v0b + kh_loc)];
    let dt_sub = extract_rows_bytes(dt_raw, 4, &v_head_ranges);
    let a_sub = extract_rows_bytes(a_raw, 4, &v_head_ranges);
    let dt_bias = upload_raw_buf(dev, &dt_sub, stream)?;
    let ssm_a = upload_raw_buf(dev, &a_sub, stream)?;

    let ba_ranges = [
        (v0a, v0a + kh_loc),
        (v0b, v0b + kh_loc),
        (vh + v0a, vh + v0a + kh_loc),
        (vh + v0b, vh + v0b + kh_loc),
    ];
    let beta_alpha = src.load_matrix_row_ranges(&ba_name, Some(&ba_ranges), dev, staging, stream)?;
    let ssm_norm = upload_raw_buf(dev, norm_raw, stream)?;

    let out_col_ranges = [(v0a * hd, (v0a + kh_loc) * hd), (v0b * hd, (v0b + kh_loc) * hd)];
    let ssm_out = src.load_matrix_col_ranges(&out_name, &out_col_ranges, dev, staging, stream)?;

    Ok(AttnWeights::DeltaNet(DeltaNetLayerWeights {
        qkv_gate,
        conv1d,
        dt_bias,
        ssm_a,
        beta_alpha,
        ssm_norm,
        ssm_out,
    }))
}

fn load_full_attn_layer_inner(
    src: &TensorSource,
    _cfg: &Qwen4Config,
    il: usize,
    rank: usize,
    world_size: usize,
    dev: i32,
    staging: &mut DevBuf,
    stream: *mut c_void,
) -> Result<FullAttnLayerWeights> {
    let q_name = format!("blk.{}.attn_q.weight", il);
    let k_name = format!("blk.{}.attn_k.weight", il);
    let v_name = format!("blk.{}.attn_v.weight", il);
    let o_name = format!("blk.{}.attn_output.weight", il);

    let q_rows_loc = src.dims(&q_name)?[1] / world_size;
    let kv_rows_loc = src.dims(&k_name)?[1] / world_size;
    let o_cols_loc = src.dims(&o_name)?[0] / world_size;

    let wq = src.load_matrix_row_ranges(&q_name, Some(&[(rank * q_rows_loc, (rank + 1) * q_rows_loc)]), dev, staging, stream)?;
    let wk = src.load_matrix_row_ranges(&k_name, Some(&[(rank * kv_rows_loc, (rank + 1) * kv_rows_loc)]), dev, staging, stream)?;
    let wv = src.load_matrix_row_ranges(&v_name, Some(&[(rank * kv_rows_loc, (rank + 1) * kv_rows_loc)]), dev, staging, stream)?;
    let wo = if world_size == 1 {
        src.load_matrix_full(&o_name, dev, staging, stream)?
    } else {
        src.load_matrix_col_ranges(&o_name, &[(rank * o_cols_loc, (rank + 1) * o_cols_loc)], dev, staging, stream)?
    };

    let q_norm = upload_raw_buf(dev, src.raw_bytes(&format!("blk.{}.attn_q_norm.weight", il))?, stream)?;
    let k_norm = upload_raw_buf(dev, src.raw_bytes(&format!("blk.{}.attn_k_norm.weight", il))?, stream)?;
    let idx_q_proj = src.load_matrix_full(&format!("blk.{}.indexer.q_proj.weight", il), dev, staging, stream)?;
    let idx_k_proj = src.load_matrix_full(&format!("blk.{}.indexer.k_proj.weight", il), dev, staging, stream)?;
    let idx_q_norm = upload_raw_buf(dev, src.raw_bytes(&format!("blk.{}.indexer.q_norm.weight", il))?, stream)?;
    let idx_k_norm = upload_raw_buf(dev, src.raw_bytes(&format!("blk.{}.indexer.k_norm.weight", il))?, stream)?;

    Ok(FullAttnLayerWeights {
        wq, wk, wv, wo, q_norm, k_norm, idx_q_proj, idx_k_proj, idx_q_norm, idx_k_norm,
    })
}

fn load_full_attn_layer(
    src: &TensorSource,
    cfg: &Qwen4Config,
    il: usize,
    rank: usize,
    world_size: usize,
    dev: i32,
    staging: &mut DevBuf,
    stream: *mut c_void,
) -> Result<AttnWeights> {
    Ok(AttnWeights::FullAttn(load_full_attn_layer_inner(
        src, cfg, il, rank, world_size, dev, staging, stream,
    )?))
}

fn load_moe_layer(
    src: &TensorSource,
    cfg: &Qwen4Config,
    il: usize,
    rank: usize,
    world_size: usize,
    dev: i32,
    gpu_expert_limit: usize,
    use_bf16_router: bool,
    staging: &mut DevBuf,
    stream: *mut c_void,
) -> Result<MoeWeights> {
    let router_f32_buf = upload_raw_buf(dev, src.raw_bytes(&format!("blk.{}.ffn_gate_inp.weight", il))?, stream)?;
    let router = if use_bf16_router && cfg.n_experts == 256 && cfg.n_embd == 2048 {
        let bf16_buf = DevBuf::alloc(dev, cfg.n_experts * cfg.n_embd * 2)?;
        unsafe {
            q4_cuda_set_device(dev);
            q4_f32_to_bf16(
                router_f32_buf.as_f32(),
                bf16_buf.as_u16_mut(),
                (cfg.n_experts * cfg.n_embd) as i64,
                stream,
            );
            q4_cuda_stream_sync(stream);
        }
        GpuMatrix::Bf16 { data: bf16_buf, n_rows: cfg.n_experts, k_cols: cfg.n_embd }
    } else {
        GpuMatrix::F32 { data: router_f32_buf, n_rows: cfg.n_experts, k_cols: cfg.n_embd }
    };
    let gate_exps = src.load_moe_experts(&format!("blk.{}.ffn_gate_exps.weight", il), dev, gpu_expert_limit, rank, world_size, true, staging, stream)?;
    let up_exps = src.load_moe_experts(&format!("blk.{}.ffn_up_exps.weight", il), dev, gpu_expert_limit, rank, world_size, true, staging, stream)?;
    let down_exps = src.load_moe_experts(&format!("blk.{}.ffn_down_exps.weight", il), dev, gpu_expert_limit, rank, world_size, false, staging, stream)?;

    let shexp_gate_inp_f32 = upload_raw_buf(dev, src.raw_bytes(&format!("blk.{}.ffn_gate_inp_shexp.weight", il))?, stream)?;
    let sg_name = format!("blk.{}.ffn_gate_shexp.weight", il);
    let su_name = format!("blk.{}.ffn_up_shexp.weight", il);
    let sd_name = format!("blk.{}.ffn_down_shexp.weight", il);

    let sh_loc = cfg.shexp_inter / world_size;
    let shexp_gate = src.load_matrix_row_ranges(&sg_name, Some(&[(rank * sh_loc, (rank + 1) * sh_loc)]), dev, staging, stream)?;
    let shexp_up = src.load_matrix_row_ranges(&su_name, Some(&[(rank * sh_loc, (rank + 1) * sh_loc)]), dev, staging, stream)?;
    let shexp_down = if world_size == 1 {
        src.load_matrix_full(&sd_name, dev, staging, stream)?
    } else {
        src.load_matrix_col_ranges(&sd_name, &[(rank * sh_loc, (rank + 1) * sh_loc)], dev, staging, stream)?
    };

    Ok(MoeWeights {
        router,
        gate_exps,
        up_exps,
        down_exps,
        gpu_expert_limit,
        shexp_gate_inp_f32,
        shexp_gate,
        shexp_up,
        shexp_down,
    })
}

fn load_mtp_weights(
    ms: &TensorSource,
    cfg: &Qwen4Config,
    rank: usize,
    world_size: usize,
    dev: i32,
    staging: &mut DevBuf,
    stream: *mut c_void,
) -> Result<MtpWeights> {
    let il = cfg.n_layers;
    let eh_proj = ms.load_matrix_full(&format!("blk.{}.nextn.eh_proj.weight", il), dev, staging, stream)?;
    let enorm = upload_raw_buf(dev, ms.raw_bytes(&format!("blk.{}.nextn.enorm.weight", il))?, stream)?;
    let hnorm = upload_raw_buf(dev, ms.raw_bytes(&format!("blk.{}.nextn.hnorm.weight", il))?, stream)?;
    let use_q8_hc = should_use_q8_hc(ms, &format!("blk.{}.ffn_gate_exps.weight", il));
    let hc_attn = load_hc_weights(ms, &format!("blk.{}.hc_attn", il), false, use_q8_hc, dev, staging, stream)?;
    let attn = load_full_attn_layer_inner(ms, cfg, il, rank, world_size, dev, staging, stream)?;
    let hc_ffn = load_hc_weights(ms, &format!("blk.{}.hc_ffn", il), false, use_q8_hc, dev, staging, stream)?;
    let moe = load_moe_layer(ms, cfg, il, rank, world_size, dev, cfg.n_experts, use_q8_hc, staging, stream)?;
    let hc_head = load_hc_weights(ms, &format!("blk.{}.nextn.hc_head", il), true, use_q8_hc, dev, staging, stream)?;

    Ok(MtpWeights {
        eh_proj, enorm, hnorm, hc_attn, attn, hc_ffn, moe, hc_head,
    })
}

pub fn build_cpu_experts(
    gguf: &GgufModelFiles,
    cfg: &Qwen4Config,
    gpu_expert_limit: usize,
) -> Result<Vec<CpuExpertStorage>> {
    let mut out = Vec::with_capacity(cfg.n_layers);
    for il in 0..cfg.n_layers {
        if gpu_expert_limit >= cfg.n_experts {
            out.push(CpuExpertStorage::None);
            continue;
        }
        let g_info = gguf.tensor_info(&format!("blk.{}.ffn_gate_exps.weight", il))?;
        if matches!(g_info.ggml_type, GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::Iq4Xs) {
            out.push(CpuExpertStorage::None);
            continue;
        }
        let gate_raw = gguf.tensor_bytes_by_info(g_info);
        let up_raw = gguf.tensor_bytes(&format!("blk.{}.ffn_up_exps.weight", il))?;
        let down_raw = gguf.tensor_bytes(&format!("blk.{}.ffn_down_exps.weight", il))?;
        out.push(CpuExpertStorage::build(
            g_info.ggml_type,
            gpu_expert_limit,
            cfg.n_experts,
            cfg.n_embd,
            cfg.moe_inter,
            gate_raw,
            up_raw,
            down_raw,
        ));
    }
    Ok(out)
}
