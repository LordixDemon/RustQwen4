use crate::config::Qwen4Config;
use crate::gguf::{GgmlType, GgufModelFiles};
use anyhow::{Result, bail};
use half::f16;
use memmap2::Mmap;
use rayon::prelude::*;
use std::sync::Arc;

/// RAM/mmap-backed Per-Layer Embedding (PLE) n-gram lookup table.
/// Holds the 20.27 GiB (Q8_0) or 38.15 GiB (BF16) `per_layer_token_embd.weight` out of GPU VRAM
/// and gathers 16 rows x 128 floats (= 2048 floats = 8 KB) per token in sub-microsecond time!
pub struct PleTable {
    mmap: Arc<Mmap>,
    data_offset: usize,
    ggml_type: GgmlType,
    head_dim: usize,
    row_bytes: usize,
    ngram_size: usize,
    heads_per_ngram: usize,
    n_heads: usize,
    eos_token_id: i32,
    multipliers: Vec<u64>,
    head_offsets: Vec<u32>,
    head_vocab_sizes: Vec<u32>,
}

impl PleTable {
    pub fn new(gguf: &GgufModelFiles, shards: &[Arc<Mmap>], cfg: &Qwen4Config) -> Result<Option<Self>> {
        if cfg.ple_layer.is_none() || cfg.ple_n_heads == 0 {
            return Ok(None);
        }
        let info = gguf.tensor_info("per_layer_token_embd.weight")?;
        let head_dim = cfg.ple_head_dim;
        if info.dims[0] != head_dim {
            bail!("PLE head_dim mismatch: tensor {} vs config {}", info.dims[0], head_dim);
        }
        let row_bytes = info.ggml_type.nbytes(head_dim);
        let ple_mmap = Arc::clone(&shards[info.shard_idx]);
        let ple_off = info.data_offset;
        let ple_len = info.nbytes;
        // Pre-warm PLE shard in host DDR5 page cache asynchronously to prevent cold-token NVMe page faults
        let warm_mmap = Arc::clone(&ple_mmap);
        std::thread::spawn(move || {
            #[cfg(unix)]
            let _ = warm_mmap.advise_range(memmap2::Advice::WillNeed, ple_off, ple_len);
            let end = (ple_off + ple_len).min(warm_mmap.len());
            let mut acc: u64 = 0;
            let mut off = ple_off;
            while off < end {
                acc = acc.wrapping_add(warm_mmap[off] as u64);
                off += 4096;
            }
            std::hint::black_box(acc);
        });
        Ok(Some(Self {
            mmap: ple_mmap,
            data_offset: info.data_offset,
            ggml_type: info.ggml_type,
            head_dim,
            row_bytes,
            ngram_size: cfg.ple_ngram_size,
            heads_per_ngram: cfg.ple_heads_per_ngram,
            n_heads: cfg.ple_n_heads,
            eos_token_id: cfg.ple_eos_token_id,
            multipliers: cfg.ple_multipliers.clone(),
            head_offsets: cfg.ple_head_offsets.clone(),
            head_vocab_sizes: cfg.ple_head_vocab_sizes.clone(),
        }))
    }

    #[inline]
    pub fn embed_dim(&self) -> usize {
        self.n_heads * self.head_dim
    }

    /// Compute exact Qwen4 n-gram hashes and gather [n_tokens, n_heads * head_dim] into `out` (F32).
    /// `history` contains all preceding tokens in the sequence BEFORE `new_tokens`.
    pub fn gather_batch(&self, history: &[i32], new_tokens: &[i32], out: &mut [f32]) -> Result<()> {
        let n_tokens = new_tokens.len();
        let d_tot = self.embed_dim();
        assert!(out.len() >= n_tokens * d_tot);
        let hist_len = history.len();
        let base_ptr = &self.mmap[self.data_offset..];

        let gather_one = |i: usize, tok_out: &mut [f32]| -> Result<()> {
            let mut ctx = [0i64; 8];
            ctx[0] = new_tokens[i] as i64;
            let mut cut = false;
            for s in 1..self.ngram_size {
                let t: i32 = if cut {
                    -1
                } else if i >= s {
                    new_tokens[i - s]
                } else {
                    let back = s - i;
                    if back <= hist_len {
                        history[hist_len - back]
                    } else {
                        -1
                    }
                };
                if t < 0 || t == self.eos_token_id {
                    cut = true;
                }
                ctx[s] = if cut { self.eos_token_id as i64 } else { t as i64 };
            }

            for n in 2..=self.ngram_size {
                let mut mixed = (ctx[0] as u64).wrapping_mul(self.multipliers[0]);
                for j in 1..n {
                    mixed ^= (ctx[j] as u64).wrapping_mul(self.multipliers[j]);
                }
                let base_h = (n - 2) * self.heads_per_ngram;
                for g in 0..self.heads_per_ngram {
                    let h = base_h + g;
                    let row = (mixed % self.head_vocab_sizes[h] as u64) as usize
                        + self.head_offsets[h] as usize;
                    let dst = &mut tok_out[h * self.head_dim..(h + 1) * self.head_dim];
                    let src = &base_ptr[row * self.row_bytes..(row + 1) * self.row_bytes];
                    self.decode_row(src, dst)?;
                }
            }
            Ok(())
        };

        if n_tokens >= 16 {
            out[..n_tokens * d_tot]
                .par_chunks_mut(d_tot)
                .enumerate()
                .try_for_each(|(i, tok_out)| gather_one(i, tok_out))?;
        } else {
            for i in 0..n_tokens {
                let tok_out = &mut out[i * d_tot..(i + 1) * d_tot];
                gather_one(i, tok_out)?;
            }
        }
        Ok(())
    }

    #[inline]
    fn decode_row(&self, src: &[u8], dst: &mut [f32]) -> Result<()> {
        match self.ggml_type {
            GgmlType::Q8_0 => {
                let nb = self.head_dim / 32;
                for b in 0..nb {
                    let blk = &src[b * 34..(b + 1) * 34];
                    let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                    let out_b = &mut dst[b * 32..(b + 1) * 32];
                    for k in 0..32 {
                        out_b[k] = (blk[2 + k] as i8) as f32 * d;
                    }
                }
                Ok(())
            }
            GgmlType::Bf16 => {
                for k in 0..self.head_dim {
                    let bits = u16::from_le_bytes([src[2 * k], src[2 * k + 1]]);
                    dst[k] = f32::from_bits((bits as u32) << 16);
                }
                Ok(())
            }
            GgmlType::F16 => {
                for k in 0..self.head_dim {
                    let bits = u16::from_le_bytes([src[2 * k], src[2 * k + 1]]);
                    dst[k] = f16::from_bits(bits).to_f32();
                }
                Ok(())
            }
            GgmlType::F32 => {
                for k in 0..self.head_dim {
                    dst[k] = f32::from_le_bytes(src[4 * k..4 * k + 4].try_into()?);
                }
                Ok(())
            }
            GgmlType::Iq4Nl => {
                const KVALS: [i8; 16] = [
                    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
                ];
                let nb = self.head_dim / 32;
                for b in 0..nb {
                    let blk = &src[b * 18..(b + 1) * 18];
                    let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                    let out_b = &mut dst[b * 32..(b + 1) * 32];
                    for j in 0..16 {
                        let byte = blk[2 + j];
                        out_b[j] = d * (KVALS[(byte & 0x0F) as usize] as f32);
                        out_b[j + 16] = d * (KVALS[(byte >> 4) as usize] as f32);
                    }
                }
                Ok(())
            }
            GgmlType::Q5_0 => {
                let nb = self.head_dim / 32;
                for b in 0..nb {
                    let blk = &src[b * 22..(b + 1) * 22];
                    let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                    let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
                    let out_b = &mut dst[b * 32..(b + 1) * 32];
                    for j in 0..16 {
                        let byte = blk[6 + j];
                        let h0 = ((qh >> j) & 1) << 4;
                        let h1 = ((qh >> (j + 16)) & 1) << 4;
                        let q0 = ((byte & 0x0F) as i32 | (h0 as i32)) - 16;
                        let q1 = ((byte >> 4) as i32 | (h1 as i32)) - 16;
                        out_b[j] = d * (q0 as f32);
                        out_b[j + 16] = d * (q1 as f32);
                    }
                }
                Ok(())
            }
            other => bail!("unsupported PLE tensor type {:?}", other),
        }
    }
}
