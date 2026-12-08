//! Native NVFP4 (FP4 E2M1 + per-16 FP8 E4M3 block scales + per-tensor/per-expert FP32 scales)
//! container format and RTX 4090 GPU-accelerated converter from BF16 or Q8_0 GGUF.

use crate::cuda_ffi::*;
use crate::gguf::{GgmlType, GgufModelFiles};
use anyhow::{Context, Result, bail};
use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::fs::File;
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::Path;
use std::time::Instant;

const MAGIC: &[u8; 8] = b"Q4NVFP4\0";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NvFp4TensorEntry {
    /// "nvfp4" | "bf16" | "f32" | "q8_0"
    pub dtype: String,
    /// GGML dimension order: [ne0 (k_cols), ne1 (n_rows), (ne2 (n_experts))]
    pub dims: Vec<usize>,
    pub qs_offset: u64,
    pub qs_bytes: u64,
    pub scales_offset: u64,
    pub scales_bytes: u64,
    /// Per-tensor FP32 scale (len 1 for 2D, len n_experts for 3D MoE tensors; empty for raw)
    pub tensor_scales: Vec<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NvFp4Manifest {
    pub source_gguf: String,
    pub keep_head_full: bool,
    pub tensors: BTreeMap<String, NvFp4TensorEntry>,
}

pub struct NvFp4ModelFile {
    pub manifest: NvFp4Manifest,
    mmap: Mmap,
}

impl NvFp4ModelFile {
    pub fn is_nvfp4_file(path: &Path) -> bool {
        if let Some(ext) = path.extension().and_then(|s| s.to_str()) {
            if ext.eq_ignore_ascii_case("nvfp4") {
                return true;
            }
        }
        if let Ok(mut f) = File::open(path) {
            let mut magic = [0u8; 8];
            if std::io::Read::read_exact(&mut f, &mut magic).is_ok() {
                return &magic == MAGIC;
            }
        }
        false
    }

    pub fn open(path: &Path) -> Result<Self> {
        let f = File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
        let mmap = unsafe { Mmap::map(&f)? };
        if mmap.len() < 24 || &mmap[0..8] != MAGIC {
            bail!("not a valid Q4NVFP4 file: {}", path.display());
        }
        let m_off = u64::from_le_bytes(mmap[8..16].try_into().unwrap()) as usize;
        let m_len = u64::from_le_bytes(mmap[16..24].try_into().unwrap()) as usize;
        if m_off + m_len > mmap.len() {
            bail!("corrupt NVFP4 manifest bounds");
        }
        let manifest: NvFp4Manifest = serde_json::from_slice(&mmap[m_off..m_off + m_len])
            .context("failed to parse NVFP4 JSON manifest")?;
        Ok(Self {
            manifest,
            mmap,
        })
    }

    pub fn tensor(&self, name: &str) -> Result<&NvFp4TensorEntry> {
        self.manifest
            .tensors
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("missing NVFP4 tensor '{}'", name))
    }

    pub fn qs_bytes(&self, entry: &NvFp4TensorEntry) -> &[u8] {
        let s = entry.qs_offset as usize;
        let e = s + entry.qs_bytes as usize;
        &self.mmap[s..e]
    }

    pub fn scales_bytes(&self, entry: &NvFp4TensorEntry) -> &[u8] {
        let s = entry.scales_offset as usize;
        let e = s + entry.scales_bytes as usize;
        &self.mmap[s..e]
    }
}

fn should_quantize_nvfp4(name: &str, dims: &[usize], ggml_type: GgmlType, keep_head_full: bool, moe_only: bool) -> bool {
    if !matches!(ggml_type, GgmlType::Bf16 | GgmlType::Q8_0) {
        return false;
    }
    if dims.len() < 2 || dims[0] % 256 != 0 {
        return false;
    }
    if name.contains("per_layer_token_embd") {
        return false;
    }
    if moe_only {
        return name.contains("ffn_gate_exps") || name.contains("ffn_up_exps") || name.contains("ffn_down_exps");
    }
    if name.contains("hc_") || name.contains("output_hc") {
        return false;
    }
    if name.contains("ffn_gate_inp") {
        return false;
    }
    if name.contains("indexer") || name.contains("ssm_beta_alpha") || name.contains("conv1d") {
        return false;
    }
    if keep_head_full && (name == "token_embd.weight" || name == "output.weight") {
        return false;
    }
    true
}

fn pad64<W: Write>(w: &mut W, pos: &mut u64) -> Result<()> {
    let rem = (*pos % 64) as usize;
    if rem != 0 {
        let pad = 64 - rem;
        let zeros = [0u8; 64];
        w.write_all(&zeros[..pad])?;
        *pos += pad as u64;
    }
    Ok(())
}

/// Convert a BF16 or Q8_0 GGUF (single file or split shards) to native NVFP4 using RTX 4090 GPU!
pub fn quantize_gguf_to_nvfp4(src_path: &Path, dst_path: &Path, keep_head_full: bool, moe_only: bool) -> Result<()> {
    let t0 = Instant::now();
    let src_canon = std::fs::canonicalize(src_path).unwrap_or_else(|_| src_path.to_path_buf());
    println!("=== GPU-ACCELERATED NVFP4 QUANTIZATION (sm_89 Ada FP8 E4M3 + FP4 E2M1) ===");
    println!("Source GGUF:    {}", src_canon.display());
    println!("Output NVFP4:   {}", dst_path.display());
    println!(
        "Precision mode: {}",
        if moe_only {
            "MoE-only NVFP4 (attn/DeltaNet/shexp/embd/lm_head kept full source precision!)"
        } else if keep_head_full {
            "NVFP4 + full precision embd/lm_head"
        } else {
            "Full NVFP4 (fits 256/256 experts in 1x RTX 4090!)"
        }
    );

    let gguf = GgufModelFiles::open(src_path)?;
    let stream = CudaStream::new(0)?;
    unsafe { q4_cuda_set_device(0); }

    let d_scratch_u32 = DevBuf::alloc(0, 4)?;
    let d_tscale = DevBuf::alloc(0, 4)?;

    // Reusable GPU scratch buffers (grown on demand)
    let mut d_src = DevBuf::alloc(0, 64 * 1024 * 1024)?;
    let mut d_qs = DevBuf::alloc(0, 32 * 1024 * 1024)?;
    let mut d_sc = DevBuf::alloc(0, 4 * 1024 * 1024)?;

    let mut h_qs_buf: Vec<u8> = Vec::new();
    let mut h_sc_buf: Vec<u8> = Vec::new();

    if let Some(parent) = dst_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let file = File::create(dst_path).with_context(|| format!("failed to create {}", dst_path.display()))?;
    let mut w = BufWriter::with_capacity(16 * 1024 * 1024, file);

    // Write placeholder 64-byte header
    let mut header = [0u8; 64];
    header[0..8].copy_from_slice(MAGIC);
    w.write_all(&header)?;
    let mut file_pos: u64 = 64;

    let mut tensor_names: Vec<String> = gguf.tensors.keys().cloned().collect();
    tensor_names.sort();

    let mut manifest_tensors = BTreeMap::new();
    let mut total_quant_params: u64 = 0;
    let mut total_src_bytes: u64 = 0;
    let mut total_dst_bytes: u64 = 0;

    let is_mtp_sidecar = tensor_names.iter().any(|n| n.contains(".nextn.")) && !tensor_names.iter().any(|n| n.starts_with("blk.0."));
    let total_count = tensor_names.len();
    for (idx, name) in tensor_names.iter().enumerate() {
        let info = gguf.tensor_info(name)?;
        if name.contains("per_layer_token_embd") {
            println!("  [{:3}/{}] SKIP {} (kept in source GGUF RAM-mmap, {:.2} GiB)", idx + 1, total_count, name, info.nbytes as f64 / 1e9);
            continue;
        }
        if is_mtp_sidecar && (name == "token_embd.weight" || name == "output.weight") {
            println!("  [{:3}/{}] SKIP {} (MTP sidecar shares trunk embd/lm_head, {:.2} GiB saved)", idx + 1, total_count, name, info.nbytes as f64 / 1e9);
            continue;
        }
        let raw = gguf.tensor_bytes_by_info(info);
        total_src_bytes += raw.len() as u64;

        let quantize = should_quantize_nvfp4(name, &info.dims, info.ggml_type, keep_head_full, moe_only);
        if !quantize {
            pad64(&mut w, &mut file_pos)?;
            let qs_offset = file_pos;
            w.write_all(raw)?;
            file_pos += raw.len() as u64;
            total_dst_bytes += raw.len() as u64;
            let dtype_str = match info.ggml_type {
                GgmlType::F32 => "f32",
                GgmlType::Bf16 => "bf16",
                GgmlType::Q8_0 => "q8_0",
                GgmlType::F16 => "f16",
                other => bail!("unsupported passthrough type {:?} for {}", other, name),
            };
            manifest_tensors.insert(
                name.clone(),
                NvFp4TensorEntry {
                    dtype: dtype_str.to_string(),
                    dims: info.dims.clone(),
                    qs_offset,
                    qs_bytes: raw.len() as u64,
                    scales_offset: 0,
                    scales_bytes: 0,
                    tensor_scales: Vec::new(),
                },
            );
            continue;
        }

        // Quantize on RTX 4090 GPU!
        let k_cols = info.dims[0];
        let n_rows = info.dims[1];
        let n_slices = if info.dims.len() >= 3 { info.dims[2] } else { 1 };
        let slice_elems = n_rows * k_cols;
        let slice_src_bytes = info.ggml_type.nbytes(slice_elems);
        let slice_qs_bytes = slice_elems / 2;
        let slice_sc_bytes = slice_elems / 16;

        if d_src.bytes < slice_src_bytes {
            d_src = DevBuf::alloc(0, slice_src_bytes)?;
        }
        if d_qs.bytes < slice_qs_bytes {
            d_qs = DevBuf::alloc(0, slice_qs_bytes)?;
        }
        if d_sc.bytes < slice_sc_bytes {
            d_sc = DevBuf::alloc(0, slice_sc_bytes)?;
        }
        h_qs_buf.resize(slice_qs_bytes, 0);
        h_sc_buf.resize(slice_sc_bytes, 0);

        let total_qs_bytes = (n_slices * slice_qs_bytes) as u64;
        let total_sc_bytes = (n_slices * slice_sc_bytes) as u64;

        // Collect scales in RAM (only 1/8 size of qs) while streaming qs directly to file!
        let mut all_scales = Vec::with_capacity(n_slices * slice_sc_bytes);
        let mut tensor_scales = Vec::with_capacity(n_slices);

        pad64(&mut w, &mut file_pos)?;
        let qs_offset = file_pos;

        for sl in 0..n_slices {
            let src_slice = &raw[sl * slice_src_bytes..(sl + 1) * slice_src_bytes];
            let mut ts_host = 0.0f32;
            unsafe {
                let e = q4_cuda_memcpy_h2d(d_src.ptr, src_slice.as_ptr() as *const c_void, slice_src_bytes, stream.raw);
                if e != 0 { bail!("H2D failed during NVFP4 quantize: {}", e); }
                match info.ggml_type {
                    GgmlType::Bf16 => {
                        q4_quantize_bf16_to_nvfp4(
                            d_src.as_u16(),
                            d_qs.ptr as *mut u8,
                            d_sc.ptr as *mut u8,
                            d_tscale.as_f32_mut(),
                            d_scratch_u32.as_u32_mut(),
                            n_rows as i64,
                            k_cols as i64,
                            stream.raw,
                        );
                    }
                    GgmlType::Q8_0 => {
                        q4_quantize_q8_0_to_nvfp4(
                            d_src.ptr,
                            d_qs.ptr as *mut u8,
                            d_sc.ptr as *mut u8,
                            d_tscale.as_f32_mut(),
                            d_scratch_u32.as_u32_mut(),
                            n_rows as i64,
                            k_cols as i64,
                            stream.raw,
                        );
                    }
                    _ => unreachable!(),
                }
                q4_cuda_memcpy_d2h(h_qs_buf.as_mut_ptr() as *mut c_void, d_qs.ptr, slice_qs_bytes, stream.raw);
                q4_cuda_memcpy_d2h(h_sc_buf.as_mut_ptr() as *mut c_void, d_sc.ptr, slice_sc_bytes, stream.raw);
                q4_cuda_memcpy_d2h(&mut ts_host as *mut f32 as *mut c_void, d_tscale.ptr, 4, stream.raw);
                q4_cuda_stream_sync(stream.raw);
            }
            w.write_all(&h_qs_buf)?;
            file_pos += slice_qs_bytes as u64;
            all_scales.extend_from_slice(&h_sc_buf);
            tensor_scales.push(ts_host);
        }

        pad64(&mut w, &mut file_pos)?;
        let scales_offset = file_pos;
        w.write_all(&all_scales)?;
        file_pos += total_sc_bytes;

        total_quant_params += (n_slices * slice_elems) as u64;
        total_dst_bytes += total_qs_bytes + total_sc_bytes;

        manifest_tensors.insert(
            name.clone(),
            NvFp4TensorEntry {
                dtype: "nvfp4".to_string(),
                dims: info.dims.clone(),
                qs_offset,
                qs_bytes: total_qs_bytes,
                scales_offset,
                scales_bytes: total_sc_bytes,
                tensor_scales,
            },
        );

        if (idx + 1) % 50 == 0 || idx + 1 == total_count || n_slices > 1 && idx % 10 == 0 {
            eprintln!(
                "  [{:3}/{}] NVFP4 {:<40} {:?} -> {:.1} MiB ({:.1}s)",
                idx + 1,
                total_count,
                name,
                info.dims,
                (total_qs_bytes + total_sc_bytes) as f64 / (1024.0 * 1024.0),
                t0.elapsed().as_secs_f64(),
            );
        }
    }

    pad64(&mut w, &mut file_pos)?;
    let manifest = NvFp4Manifest {
        source_gguf: src_canon.to_string_lossy().to_string(),
        keep_head_full,
        tensors: manifest_tensors,
    };
    let manifest_json = serde_json::to_vec(&manifest)?;
    let manifest_offset = file_pos;
    let manifest_len = manifest_json.len() as u64;
    w.write_all(&manifest_json)?;
    w.flush()?;

    // Patch manifest offset + length in header [8..24]
    let mut inner = w.into_inner()?;
    inner.seek(SeekFrom::Start(8))?;
    inner.write_all(&manifest_offset.to_le_bytes())?;
    inner.write_all(&manifest_len.to_le_bytes())?;
    inner.flush()?;

    let dt = t0.elapsed().as_secs_f64();
    println!(
        "=== NVFP4 CONVERSION DONE in {:.2}s ===\n  Quantized params: {:.2}B\n  Core size: {:.2} GiB -> {:.2} GiB ({:.2}x smaller!)\n  Output file: {}",
        dt,
        total_quant_params as f64 / 1e9,
        total_src_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        total_dst_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        total_src_bytes as f64 / total_dst_bytes.max(1) as f64,
        dst_path.display(),
    );
    Ok(())
}
