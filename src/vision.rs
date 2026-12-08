use crate::cuda_ffi::*;
use crate::gguf::{GgmlType, GgufModelFiles};
use anyhow::{Result, bail};
use base64::Engine as _;
use half::bf16;
use image::imageops::FilterType;
use std::collections::HashMap;
use std::ffi::c_void;
use std::path::Path;
use std::time::Instant;

pub const VISION_START_TOKEN: i32 = 248053;
pub const VISION_END_TOKEN: i32 = 248054;
pub const IMAGE_PAD_TOKEN: i32 = 248056;

const MAX_PIXELS: u32 = 768 * 768;
const MIN_PIXELS: u32 = 256 * 256;
const MAX_CACHED_IMAGES: usize = 16;

#[derive(Clone)]
pub struct EncodedImage {
    pub ny: usize,
    pub nx: usize,
    pub width: u32,
    pub height: u32,
    pub embeddings: Vec<f32>, // [ny * nx, proj_dim (2048)]
    pub image_hash: u64,
    pub encode_ms: f64,
}

impl EncodedImage {
    pub fn n_tokens(&self) -> usize {
        self.ny * self.nx
    }
}

struct VitBlockWeights {
    ln1_w: DevBuf,
    ln1_b: DevBuf,
    attn_qkv_w: DevBuf, // BF16 [3*D, D]
    attn_qkv_b: DevBuf, // F32 [3*D]
    attn_out_w: DevBuf, // BF16 [D, D]
    attn_out_b: DevBuf, // F32 [D]
    ln2_w: DevBuf,
    ln2_b: DevBuf,
    ffn_up_w: DevBuf,   // BF16 [ffn_dim, D]
    ffn_up_b: DevBuf,   // F32 [ffn_dim]
    ffn_down_w: DevBuf, // BF16 [D, ffn_dim]
    ffn_down_b: DevBuf, // F32 [D]
}

pub struct VisionEncoder {
    dev: i32,
    stream: CudaStream,
    cublas: CublasHandle,

    pub label: String,
    pub n_embd: usize,
    pub n_heads: usize,
    pub d_head: usize,
    pub ffn_dim: usize,
    pub proj_dim: usize,
    pub patch_size: usize,
    pub spatial_merge: usize,
    pub ln_eps: f32,
    pub pos_grid_side: usize,

    // Pre-summed patch_embd.weight + patch_embd.weight.1 in BF16 [n_embd, 3*patch*patch]
    patch_w_bf16: DevBuf,
    patch_b: DevBuf,
    // Host-side [pos_grid_side * pos_grid_side, n_embd] F32 for fast exact bilinear resize
    pos_embd_host: Vec<f32>,

    blocks: Vec<VitBlockWeights>,
    post_ln_w: DevBuf,
    post_ln_b: DevBuf,
    mm0_w: DevBuf, // BF16 [4*D, 4*D]
    mm0_b: DevBuf, // F32 [4*D]
    mm2_w: DevBuf, // BF16 [proj_dim, 4*D]
    mm2_b: DevBuf, // F32 [proj_dim]

    // In-memory cache of encoded images keyed by FNV-1a 64-bit hash of raw bytes
    encoded_cache: HashMap<u64, EncodedImage>,
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn upload_f32_tensor(gguf: &GgufModelFiles, name: &str, dev: i32, stream: *mut c_void) -> Result<DevBuf> {
    let info = gguf.tensor_info(name)?;
    let raw = gguf.tensor_bytes_by_info(info);
    let n_elems: usize = info.dims.iter().product();
    let f32_vec: Vec<f32> = match info.ggml_type {
        GgmlType::F32 => raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        GgmlType::Bf16 => raw
            .chunks_exact(2)
            .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect(),
        GgmlType::F16 => raw
            .chunks_exact(2)
            .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect(),
        other => bail!("unsupported F32 vision tensor {} type {:?}", name, other),
    };
    if f32_vec.len() != n_elems {
        bail!("vision tensor {} elem mismatch", name);
    }
    let buf = DevBuf::alloc(dev, n_elems * 4)?;
    unsafe {
        q4_cuda_set_device(dev);
        q4_cuda_memcpy_h2d(buf.ptr, f32_vec.as_ptr() as *const c_void, n_elems * 4, stream);
    }
    Ok(buf)
}

fn upload_bf16_tensor(gguf: &GgufModelFiles, name: &str, dev: i32, zero_copy: bool, stream: *mut c_void) -> Result<DevBuf> {
    let info = gguf.tensor_info(name)?;
    let raw = gguf.tensor_bytes_by_info(info);
    let n_elems: usize = info.dims.iter().product();
    let bf16_bytes: Vec<u16> = match info.ggml_type {
        GgmlType::Bf16 => raw
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect(),
        GgmlType::F32 => raw
            .chunks_exact(4)
            .map(|c| bf16::from_f32(f32::from_le_bytes([c[0], c[1], c[2], c[3]])).to_bits())
            .collect(),
        GgmlType::F16 => raw
            .chunks_exact(2)
            .map(|c| bf16::from_f32(half::f16::from_le_bytes([c[0], c[1]]).to_f32()).to_bits())
            .collect(),
        other => bail!("unsupported BF16 vision tensor {} type {:?}", name, other),
    };
    if bf16_bytes.len() != n_elems {
        bail!("vision BF16 tensor {} elem mismatch", name);
    }
    if zero_copy {
        let buf = DevBuf::alloc_zero_copy_host(dev, n_elems * 2)?;
        unsafe {
            std::ptr::copy_nonoverlapping(bf16_bytes.as_ptr() as *const u8, buf.ptr as *mut u8, n_elems * 2);
        }
        Ok(buf)
    } else {
        let buf = DevBuf::alloc(dev, n_elems * 2)?;
        unsafe {
            q4_cuda_set_device(dev);
            q4_cuda_memcpy_h2d(buf.ptr, bf16_bytes.as_ptr() as *const c_void, n_elems * 2, stream);
        }
        Ok(buf)
    }
}

fn read_f32_host(gguf: &GgufModelFiles, name: &str) -> Result<Vec<f32>> {
    let info = gguf.tensor_info(name)?;
    let raw = gguf.tensor_bytes_by_info(info);
    match info.ggml_type {
        GgmlType::F32 => Ok(raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()),
        GgmlType::Bf16 => Ok(raw
            .chunks_exact(2)
            .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect()),
        other => bail!("unsupported host F32 vision tensor {} type {:?}", name, other),
    }
}

fn smart_resize(w: u32, h: u32, factor: u32) -> (u32, u32) {
    let mut tw = w.max(factor);
    let mut th = h.max(factor);
    let area = (tw as f64) * (th as f64);
    if area > MAX_PIXELS as f64 {
        let scale = (MAX_PIXELS as f64 / area).sqrt();
        tw = ((tw as f64 * scale).round() as u32).max(factor);
        th = ((th as f64 * scale).round() as u32).max(factor);
    } else if area < MIN_PIXELS as f64 {
        let scale = (MIN_PIXELS as f64 / area).sqrt();
        tw = ((tw as f64 * scale).round() as u32).max(factor);
        th = ((th as f64 * scale).round() as u32).max(factor);
    }
    // Round to nearest multiple of factor (32), clamping within pixel budget
    let round_mul = |v: u32| -> u32 {
        let r = ((v + factor / 2) / factor) * factor;
        r.max(factor)
    };
    tw = round_mul(tw);
    th = round_mul(th);
    while (tw as u64) * (th as u64) > (MAX_PIXELS as u64) && (tw > factor || th > factor) {
        if tw >= th && tw > factor {
            tw -= factor;
        } else if th > factor {
            th -= factor;
        } else {
            break;
        }
    }
    (tw, th)
}

/// Decode a `data:image/...;base64,...` data URL or raw base64 string into raw image bytes.
pub fn decode_image_url(url: &str) -> Result<Vec<u8>> {
    let trimmed = url.trim();
    if let Some(rest) = trimmed.strip_prefix("data:") {
        let Some((_meta, b64)) = rest.split_once(",") else {
            bail!("malformed data URL (missing comma)");
        };
        let cleaned: String = b64.chars().filter(|c| !c.is_whitespace()).collect();
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(&cleaned)
            .map_err(|e| anyhow::anyhow!("base64 decode failed: {}", e))?;
        return Ok(bytes);
    }
    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        bail!("remote http(s) image URLs are not fetched directly; send base64 data URL");
    }
    // Try local file path first, else raw base64
    let path = Path::new(trimmed);
    if path.is_file() {
        return Ok(std::fs::read(path)?);
    }
    let cleaned: String = trimmed.chars().filter(|c| !c.is_whitespace()).collect();
    base64::engine::general_purpose::STANDARD
        .decode(&cleaned)
        .map_err(|e| anyhow::anyhow!("failed to decode image input: {}", e))
}

impl VisionEncoder {
    pub fn load(mmproj_path: &Path, dev: i32, zero_copy: bool) -> Result<Self> {
        let t0 = Instant::now();
        let gguf = GgufModelFiles::open(mmproj_path)?;
        let label = mmproj_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("mmproj")
            .to_string();

        let get_u32 = |k: &str, def: usize| -> usize {
            gguf.metadata.get(k).and_then(|v| v.as_u32()).map(|v| v as usize).unwrap_or(def)
        };
        let n_blocks = get_u32("clip.vision.block_count", 27);
        let n_embd = get_u32("clip.vision.embedding_length", 1152);
        let n_heads = get_u32("clip.vision.attention.head_count", 16);
        let ffn_dim = get_u32("clip.vision.feed_forward_length", 4304);
        let proj_dim = get_u32("clip.vision.projection_dim", 2048);
        let patch_size = get_u32("clip.vision.patch_size", 16);
        let spatial_merge = get_u32("clip.vision.spatial_merge_size", 2);
        let ln_eps = gguf
            .metadata
            .get("clip.vision.attention.layer_norm_epsilon")
            .and_then(|v| v.as_f32())
            .unwrap_or(1e-6);
        let d_head = n_embd / n_heads;

        let stream = CudaStream::new(dev)?;
        let cublas = CublasHandle::new(dev, &stream)?;
        let s = stream.raw;

        // Pre-sum static temporal pair: v.patch_embd.weight + v.patch_embd.weight.1 -> BF16 [n_embd, 3*P*P]
        let p0 = read_f32_host(&gguf, "v.patch_embd.weight")?;
        let p_sum_bf16: Vec<u16> = if gguf.tensor_info("v.patch_embd.weight.1").is_ok() {
            let p1 = read_f32_host(&gguf, "v.patch_embd.weight.1")?;
            if p1.len() != p0.len() {
                bail!("patch_embd.weight.1 length mismatch");
            }
            p0.iter()
                .zip(p1.iter())
                .map(|(&a, &b)| bf16::from_f32(a + b).to_bits())
                .collect()
        } else {
            p0.iter().map(|&a| bf16::from_f32(a).to_bits()).collect()
        };
        let patch_w_bf16 = DevBuf::alloc(dev, p_sum_bf16.len() * 2)?;
        unsafe {
            q4_cuda_set_device(dev);
            q4_cuda_memcpy_h2d(patch_w_bf16.ptr, p_sum_bf16.as_ptr() as *const c_void, p_sum_bf16.len() * 2, s);
        }
        let patch_b = upload_f32_tensor(&gguf, "v.patch_embd.bias", dev, s)?;

        let pos_embd_host = read_f32_host(&gguf, "v.position_embd.weight")?;
        let n_pos_ref = pos_embd_host.len() / n_embd;
        let pos_grid_side = (n_pos_ref as f64).sqrt().round() as usize;
        if pos_grid_side * pos_grid_side != n_pos_ref {
            bail!("position_embd count {} is not a square grid", n_pos_ref);
        }

        let mut blocks = Vec::with_capacity(n_blocks);
        for i in 0..n_blocks {
            blocks.push(VitBlockWeights {
                ln1_w: upload_f32_tensor(&gguf, &format!("v.blk.{}.ln1.weight", i), dev, s)?,
                ln1_b: upload_f32_tensor(&gguf, &format!("v.blk.{}.ln1.bias", i), dev, s)?,
                attn_qkv_w: upload_bf16_tensor(&gguf, &format!("v.blk.{}.attn_qkv.weight", i), dev, zero_copy, s)?,
                attn_qkv_b: upload_f32_tensor(&gguf, &format!("v.blk.{}.attn_qkv.bias", i), dev, s)?,
                attn_out_w: upload_bf16_tensor(&gguf, &format!("v.blk.{}.attn_out.weight", i), dev, zero_copy, s)?,
                attn_out_b: upload_f32_tensor(&gguf, &format!("v.blk.{}.attn_out.bias", i), dev, s)?,
                ln2_w: upload_f32_tensor(&gguf, &format!("v.blk.{}.ln2.weight", i), dev, s)?,
                ln2_b: upload_f32_tensor(&gguf, &format!("v.blk.{}.ln2.bias", i), dev, s)?,
                ffn_up_w: upload_bf16_tensor(&gguf, &format!("v.blk.{}.ffn_up.weight", i), dev, zero_copy, s)?,
                ffn_up_b: upload_f32_tensor(&gguf, &format!("v.blk.{}.ffn_up.bias", i), dev, s)?,
                ffn_down_w: upload_bf16_tensor(&gguf, &format!("v.blk.{}.ffn_down.weight", i), dev, zero_copy, s)?,
                ffn_down_b: upload_f32_tensor(&gguf, &format!("v.blk.{}.ffn_down.bias", i), dev, s)?,
            });
        }

        let post_ln_w = upload_f32_tensor(&gguf, "v.post_ln.weight", dev, s)?;
        let post_ln_b = upload_f32_tensor(&gguf, "v.post_ln.bias", dev, s)?;
        let mm0_w = upload_bf16_tensor(&gguf, "mm.0.weight", dev, zero_copy, s)?;
        let mm0_b = upload_f32_tensor(&gguf, "mm.0.bias", dev, s)?;
        let mm2_w = upload_bf16_tensor(&gguf, "mm.2.weight", dev, zero_copy, s)?;
        let mm2_b = upload_f32_tensor(&gguf, "mm.2.bias", dev, s)?;

        stream.sync()?;
        eprintln!(
            "[vision] Loaded {} on GPU {} ({}) in {:.2}s ({}L ViT, D={}, H={}, d={}, FFN={}, merge={}x{}, proj={}, pos={}x{})",
            label, dev, if zero_copy { "Zero-Copy DDR5" } else { "VRAM" }, t0.elapsed().as_secs_f64(),
            n_blocks, n_embd, n_heads, d_head, ffn_dim, spatial_merge, spatial_merge, proj_dim,
            pos_grid_side, pos_grid_side
        );

        Ok(Self {
            dev,
            stream,
            cublas,
            label,
            n_embd,
            n_heads,
            d_head,
            ffn_dim,
            proj_dim,
            patch_size,
            spatial_merge,
            ln_eps,
            pos_grid_side,
            patch_w_bf16,
            patch_b,
            pos_embd_host,
            blocks,
            post_ln_w,
            post_ln_b,
            mm0_w,
            mm0_b,
            mm2_w,
            mm2_b,
            encoded_cache: HashMap::new(),
        })
    }

    pub fn encode_image_bytes(&mut self, img_bytes: &[u8]) -> Result<EncodedImage> {
        let image_hash = fnv1a_64(img_bytes);
        if let Some(cached) = self.encoded_cache.get(&image_hash) {
            let mut hit = cached.clone();
            hit.encode_ms = 0.0;
            return Ok(hit);
        }

        let t0 = Instant::now();
        let dyn_img = image::load_from_memory(img_bytes)
            .map_err(|e| anyhow::anyhow!("image decode error: {}", e))?;
        let factor = (self.patch_size * self.spatial_merge) as u32;
        let (tw, th) = smart_resize(dyn_img.width(), dyn_img.height(), factor);
        let rgb = if dyn_img.width() == tw && dyn_img.height() == th {
            dyn_img.to_rgb8()
        } else {
            dyn_img.resize_exact(tw, th, FilterType::CatmullRom).to_rgb8()
        };

        let ps = self.patch_size;
        let m = self.spatial_merge; // 2
        let nx = (tw as usize) / ps;
        let ny = (th as usize) / ps;
        let pw = nx / m;
        let ph = ny / m;
        let n_patches = nx * ny;
        let n_merged = pw * ph;
        let patch_dim = 3 * ps * ps; // 768

        // Build patches & 2D positions in exact Qwen3-VL 2x2 spatial block order
        let mut patches_host = vec![0f32; n_patches * patch_dim];
        let mut pos_y_host = Vec::with_capacity(n_patches);
        let mut pos_x_host = Vec::with_capacity(n_patches);
        let mut pos_emb_host = vec![0f32; n_patches * self.n_embd];

        let side = self.pos_grid_side;
        let d = self.n_embd;
        let raw_rgb = rgb.as_raw();
        let tw_us = tw as usize;

        let mut p_idx = 0usize;
        for ty in 0..ph {
            for tx in 0..pw {
                for dy in 0..m {
                    for dx in 0..m {
                        let py = ty * m + dy;
                        let px = tx * m + dx;
                        pos_y_host.push(py as i32);
                        pos_x_host.push(px as i32);

                        // Extract [ch=0..3][ky=0..16][kx=0..16], normalized (v / 127.5 - 1.0)
                        let dst_p = &mut patches_host[p_idx * patch_dim..(p_idx + 1) * patch_dim];
                        for ky in 0..ps {
                            let y_px = py * ps + ky;
                            let row_off = y_px * tw_us * 3;
                            for kx in 0..ps {
                                let x_px = px * ps + kx;
                                let off = row_off + x_px * 3;
                                let spatial = ky * ps + kx;
                                dst_p[spatial] = (raw_rgb[off] as f32) * (1.0 / 127.5) - 1.0;
                                dst_p[ps * ps + spatial] = (raw_rgb[off + 1] as f32) * (1.0 / 127.5) - 1.0;
                                dst_p[2 * ps * ps + spatial] = (raw_rgb[off + 2] as f32) * (1.0 / 127.5) - 1.0;
                            }
                        }

                        // Exact bilinear ALIGN_CORNERS interpolation of 48x48 learned pos_embd
                        let fy = if ny > 1 {
                            (py as f32) * ((side - 1) as f32) / ((ny - 1) as f32)
                        } else {
                            0.0
                        };
                        let fx = if nx > 1 {
                            (px as f32) * ((side - 1) as f32) / ((nx - 1) as f32)
                        } else {
                            0.0
                        };
                        let y0 = (fy.floor() as usize).min(side - 1);
                        let x0 = (fx.floor() as usize).min(side - 1);
                        let y1 = (y0 + 1).min(side - 1);
                        let x1 = (x0 + 1).min(side - 1);
                        let wy1 = fy - (y0 as f32);
                        let wx1 = fx - (x0 as f32);
                        let wy0 = 1.0 - wy1;
                        let wx0 = 1.0 - wx1;

                        let w00 = wy0 * wx0;
                        let w01 = wy0 * wx1;
                        let w10 = wy1 * wx0;
                        let w11 = wy1 * wx1;

                        let r00 = &self.pos_embd_host[(y0 * side + x0) * d..(y0 * side + x0 + 1) * d];
                        let r01 = &self.pos_embd_host[(y0 * side + x1) * d..(y0 * side + x1 + 1) * d];
                        let r10 = &self.pos_embd_host[(y1 * side + x0) * d..(y1 * side + x0 + 1) * d];
                        let r11 = &self.pos_embd_host[(y1 * side + x1) * d..(y1 * side + x1 + 1) * d];
                        let dst_e = &mut pos_emb_host[p_idx * d..(p_idx + 1) * d];
                        for c in 0..d {
                            dst_e[c] = w00 * r00[c] + w01 * r01[c] + w10 * r10[c] + w11 * r11[c];
                        }

                        p_idx += 1;
                    }
                }
            }
        }

        // Allocate temporary GPU activations on GPU 0 (freed cleanly on drop!)
        let dev = self.dev;
        let s = self.stream.raw;
        let cb = self.cublas.raw;
        let merge_dim = self.n_embd * m * m; // 4608

        let patches_dev = DevBuf::alloc(dev, patches_host.len() * 4)?;
        let pos_y_dev = DevBuf::alloc(dev, n_patches * 4)?;
        let pos_x_dev = DevBuf::alloc(dev, n_patches * 4)?;
        let pos_emb_dev = DevBuf::alloc(dev, pos_emb_host.len() * 4)?;
        let hidden = DevBuf::alloc(dev, n_patches * d * 4)?;
        let normed = DevBuf::alloc(dev, n_patches * d * 4)?;
        let qkv = DevBuf::alloc(dev, n_patches * 3 * d * 4)?;
        let attn_out = DevBuf::alloc(dev, n_patches * d * 4)?;
        let proj_out = DevBuf::alloc(dev, n_patches * d * 4)?;
        let ffn_mid = DevBuf::alloc(dev, n_patches * self.ffn_dim * 4)?;
        let mm_mid = DevBuf::alloc(dev, n_merged * merge_dim * 4)?;
        let out_emb = DevBuf::alloc(dev, n_merged * self.proj_dim * 4)?;
        let max_bf16_elems = (n_patches * self.ffn_dim).max(n_merged * merge_dim);
        let bf16_tmp = DevBuf::alloc(dev, max_bf16_elems * 2)?;

        unsafe {
            q4_cuda_set_device(dev);
            q4_cuda_memcpy_h2d(patches_dev.ptr, patches_host.as_ptr() as *const c_void, patches_host.len() * 4, s);
            q4_cuda_memcpy_h2d(pos_y_dev.ptr, pos_y_host.as_ptr() as *const c_void, n_patches * 4, s);
            q4_cuda_memcpy_h2d(pos_x_dev.ptr, pos_x_host.as_ptr() as *const c_void, n_patches * 4, s);
            q4_cuda_memcpy_h2d(pos_emb_dev.ptr, pos_emb_host.as_ptr() as *const c_void, pos_emb_host.len() * 4, s);

            // 1. Patch projection + bias + learned 2D position embeddings
            q4_gemm_bf16_cublas(
                cb, self.patch_w_bf16.as_u16(), patches_dev.as_f32(), bf16_tmp.as_u16_mut(),
                hidden.as_f32_mut(), 1.0, d as i32, patch_dim as i32, n_patches as i32, s,
            );
            q4_vit_add_bias_f32(hidden.as_f32_mut(), self.patch_b.as_f32(), n_patches as i32, d as i32, s);
            q4_vec_add_inplace(hidden.as_f32_mut(), pos_emb_dev.as_f32(), (n_patches * d) as i64, s);

            // 2. 27 ViT Transformer blocks
            for blk in &self.blocks {
                q4_vit_layernorm_f32(
                    hidden.as_f32(), blk.ln1_w.as_f32(), blk.ln1_b.as_f32(),
                    normed.as_f32_mut(), n_patches as i32, d as i32, self.ln_eps, s,
                );
                q4_gemm_bf16_cublas(
                    cb, blk.attn_qkv_w.as_u16(), normed.as_f32(), bf16_tmp.as_u16_mut(),
                    qkv.as_f32_mut(), 1.0, (3 * d) as i32, d as i32, n_patches as i32, s,
                );
                q4_vit_add_bias_f32(qkv.as_f32_mut(), blk.attn_qkv_b.as_f32(), n_patches as i32, (3 * d) as i32, s);
                q4_vit_rope_2d_qkv(
                    qkv.as_f32_mut(), pos_y_dev.as_i32(), pos_x_dev.as_i32(),
                    n_patches as i32, self.n_heads as i32, self.d_head as i32, 10000.0, s,
                );
                q4_vit_flash_attn_d72(
                    qkv.as_f32(), attn_out.as_f32_mut(),
                    n_patches as i32, self.n_heads as i32, self.d_head as i32, s,
                );
                q4_gemm_bf16_cublas(
                    cb, blk.attn_out_w.as_u16(), attn_out.as_f32(), bf16_tmp.as_u16_mut(),
                    proj_out.as_f32_mut(), 1.0, d as i32, d as i32, n_patches as i32, s,
                );
                q4_vit_add_bias_residual_f32(
                    hidden.as_f32_mut(), proj_out.as_f32(), blk.attn_out_b.as_f32(),
                    n_patches as i32, d as i32, s,
                );

                q4_vit_layernorm_f32(
                    hidden.as_f32(), blk.ln2_w.as_f32(), blk.ln2_b.as_f32(),
                    normed.as_f32_mut(), n_patches as i32, d as i32, self.ln_eps, s,
                );
                q4_gemm_bf16_cublas(
                    cb, blk.ffn_up_w.as_u16(), normed.as_f32(), bf16_tmp.as_u16_mut(),
                    ffn_mid.as_f32_mut(), 1.0, self.ffn_dim as i32, d as i32, n_patches as i32, s,
                );
                q4_vit_add_bias_f32(ffn_mid.as_f32_mut(), blk.ffn_up_b.as_f32(), n_patches as i32, self.ffn_dim as i32, s);
                q4_vit_gelu_f32(ffn_mid.as_f32_mut(), (n_patches * self.ffn_dim) as i64, s);
                q4_gemm_bf16_cublas(
                    cb, blk.ffn_down_w.as_u16(), ffn_mid.as_f32(), bf16_tmp.as_u16_mut(),
                    proj_out.as_f32_mut(), 1.0, d as i32, self.ffn_dim as i32, n_patches as i32, s,
                );
                q4_vit_add_bias_residual_f32(
                    hidden.as_f32_mut(), proj_out.as_f32(), blk.ffn_down_b.as_f32(),
                    n_patches as i32, d as i32, s,
                );
            }

            // 3. Post LayerNorm + 2x2 Spatial Merger (4608 -> 4608 -> GELU -> 2048)
            q4_vit_layernorm_f32(
                hidden.as_f32(), self.post_ln_w.as_f32(), self.post_ln_b.as_f32(),
                normed.as_f32_mut(), n_patches as i32, d as i32, self.ln_eps, s,
            );
            q4_gemm_bf16_cublas(
                cb, self.mm0_w.as_u16(), normed.as_f32(), bf16_tmp.as_u16_mut(),
                mm_mid.as_f32_mut(), 1.0, merge_dim as i32, merge_dim as i32, n_merged as i32, s,
            );
            q4_vit_add_bias_f32(mm_mid.as_f32_mut(), self.mm0_b.as_f32(), n_merged as i32, merge_dim as i32, s);
            q4_vit_gelu_f32(mm_mid.as_f32_mut(), (n_merged * merge_dim) as i64, s);
            q4_gemm_bf16_cublas(
                cb, self.mm2_w.as_u16(), mm_mid.as_f32(), bf16_tmp.as_u16_mut(),
                out_emb.as_f32_mut(), 1.0, self.proj_dim as i32, merge_dim as i32, n_merged as i32, s,
            );
            q4_vit_add_bias_f32(out_emb.as_f32_mut(), self.mm2_b.as_f32(), n_merged as i32, self.proj_dim as i32, s);
        }

        let mut embeddings = vec![0f32; n_merged * self.proj_dim];
        unsafe {
            q4_cuda_memcpy_d2h(
                embeddings.as_mut_ptr() as *mut c_void,
                out_emb.ptr,
                embeddings.len() * 4,
                s,
            );
        }
        self.stream.sync()?;

        let encode_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let res = EncodedImage {
            ny: ph,
            nx: pw,
            width: tw,
            height: th,
            embeddings,
            image_hash,
            encode_ms,
        };
        if self.encoded_cache.len() >= MAX_CACHED_IMAGES {
            self.encoded_cache.clear();
        }
        self.encoded_cache.insert(image_hash, res.clone());
        Ok(res)
    }
}
