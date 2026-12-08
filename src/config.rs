use crate::gguf::{GgufModelFiles, MetadataValue};
use anyhow::{Result, anyhow, bail};

#[derive(Debug, Clone)]
pub struct Qwen4Config {
    pub n_layers: usize,
    pub n_vocab: usize,
    pub n_embd: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_theta: f32,
    pub rms_eps: f32,

    pub n_experts: usize,
    pub n_experts_used: usize,
    pub moe_inter: usize,
    pub shexp_inter: usize,

    pub hc_count: usize,
    pub hc_low_rank: usize,

    pub ssm_conv_kernel: usize,
    pub ssm_state_size: usize,
    pub ssm_k_heads: usize,
    pub ssm_v_heads: usize,
    pub is_recurrent: Vec<bool>,

    pub indexer_n_heads: usize,
    pub indexer_head_dim: usize,
    pub indexer_top_k: usize,
    pub compress_ratios: Vec<usize>,

    pub ple_layer: Option<usize>,
    pub ple_ngram_size: usize,
    pub ple_heads_per_ngram: usize,
    pub ple_n_heads: usize,
    pub ple_head_dim: usize,
    pub ple_conv_kernel: usize,
    pub ple_eos_token_id: i32,
    pub ple_multipliers: Vec<u64>,
    pub ple_head_offsets: Vec<u32>,
    pub ple_head_vocab_sizes: Vec<u32>,

}

impl Qwen4Config {
    pub fn from_gguf(gguf: &GgufModelFiles) -> Result<Self> {
        let get = |k: &str| -> Result<&MetadataValue> {
            gguf.metadata
                .get(k)
                .ok_or_else(|| anyhow!("missing GGUF key '{}'", k))
        };
        let get_u32 = |k: &str| -> Result<usize> {
            get(k)?
                .as_u32()
                .map(|v| v as usize)
                .ok_or_else(|| anyhow!("GGUF key '{}' not u32", k))
        };
        let get_f32 = |k: &str| -> Result<f32> {
            get(k)?
                .as_f32()
                .ok_or_else(|| anyhow!("GGUF key '{}' not f32", k))
        };

        let arch = get("general.architecture")?
            .as_str()
            .ok_or_else(|| anyhow!("general.architecture not string"))?;
        if arch != "qwen4exp" {
            bail!("expected architecture 'qwen4exp', got '{}'", arch);
        }

        let raw_block_count = get_u32("qwen4exp.block_count")?;
        let nextn_layers = gguf
            .metadata
            .get("qwen4exp.nextn_predict_layers")
            .and_then(|v| v.as_u32())
            .map(|v| v as usize)
            .unwrap_or(0);
        // Merged GGUFs (e.g. bartowski BF16) include the MTP nextn block inside block_count (41 = 40 trunk + 1 nextn)
        let n_layers = if nextn_layers > 0
            && raw_block_count > nextn_layers
            && gguf.tensors.contains_key(&format!("blk.{}.nextn.eh_proj.weight", raw_block_count - 1))
        {
            raw_block_count - nextn_layers
        } else {
            raw_block_count
        };
        let n_embd = get_u32("qwen4exp.embedding_length")?;
        let n_heads = get_u32("qwen4exp.attention.head_count")?;
        let n_kv_heads = get_u32("qwen4exp.attention.head_count_kv")?;
        let head_dim = get_u32("qwen4exp.attention.key_length")?;
        let rope_dim = get_u32("qwen4exp.rope.dimension_count")?;
        let rope_theta = get_f32("qwen4exp.rope.freq_base")?;
        let rms_eps = get_f32("qwen4exp.attention.layer_norm_rms_epsilon")?;

        let n_experts = get_u32("qwen4exp.expert_count")?;
        let n_experts_used = get_u32("qwen4exp.expert_used_count")?;
        let moe_inter = get_u32("qwen4exp.expert_feed_forward_length")?;
        let shexp_inter = get_u32("qwen4exp.expert_shared_feed_forward_length")?;

        let hc_count = get_u32("qwen4exp.hyper_connection.count")?;
        let hc_low_rank = get_u32("qwen4exp.hyper_connection.low_rank")?;

        let ssm_conv_kernel = get_u32("qwen4exp.ssm.conv_kernel")?;
        let ssm_state_size = get_u32("qwen4exp.ssm.state_size")?;
        let ssm_k_heads = get_u32("qwen4exp.ssm.group_count")?;
        let ssm_v_heads = get_u32("qwen4exp.ssm.time_step_rank")?;

        let mut is_recurrent = if let Some(v) = gguf
            .metadata
            .get("qwen4exp.attention.recurrent_layers")
            .and_then(|v| v.as_bool_vec())
        {
            v
        } else {
            let interval = get_u32("qwen4exp.full_attention_interval").unwrap_or(4);
            (0..n_layers).map(|i| (i + 1) % interval != 0).collect()
        };
        is_recurrent.truncate(n_layers);

        let indexer_n_heads = get_u32("qwen4exp.attention.indexer.head_count")?;
        let indexer_head_dim = get_u32("qwen4exp.attention.indexer.key_length")?;
        let indexer_top_k = get_u32("qwen4exp.attention.indexer.top_k")?;
        let mut compress_ratios: Vec<usize> = get("qwen4exp.attention.compress_ratios")?
            .as_i32_vec()
            .ok_or_else(|| anyhow!("compress_ratios missing"))?
            .into_iter()
            .map(|x| x.max(0) as usize)
            .collect();
        compress_ratios.truncate(n_layers);

        let ple_layers = gguf
            .metadata
            .get("qwen4exp.ple.layers")
            .and_then(|v| v.as_i32_vec())
            .unwrap_or_default();
        let ple_layer = ple_layers.first().map(|&x| x as usize);

        let (
            ple_ngram_size,
            ple_heads_per_ngram,
            ple_n_heads,
            ple_head_dim,
            ple_conv_kernel,
            ple_eos_token_id,
            ple_multipliers,
            ple_head_offsets,
            ple_head_vocab_sizes,
        ) = if ple_layer.is_some() {
            let ng = get_u32("qwen4exp.ple.ngram_size")?;
            let hpn = get_u32("qwen4exp.ple.heads_per_ngram")?;
            let nh = (ng - 1) * hpn;
            let hd = get_u32("qwen4exp.embedding_length_per_layer_input")?;
            let ck = get_u32("qwen4exp.ple.conv_kernel")?;
            let eos = get_u32("qwen4exp.ple.eos_token_id")? as i32;
            let mults = get("qwen4exp.ple.layer_multipliers")?
                .as_u64_vec()
                .ok_or_else(|| anyhow!("ple.layer_multipliers missing"))?;
            let offs: Vec<u32> = get("qwen4exp.ple.head_offsets")?
                .as_u64_vec()
                .ok_or_else(|| anyhow!("ple.head_offsets missing"))?
                .into_iter()
                .map(|x| x as u32)
                .collect();
            let vsz: Vec<u32> = get("qwen4exp.ple.head_vocab_sizes")?
                .as_u64_vec()
                .ok_or_else(|| anyhow!("ple.head_vocab_sizes missing"))?
                .into_iter()
                .map(|x| x as u32)
                .collect();
            (ng, hpn, nh, hd, ck, eos, mults, offs, vsz)
        } else {
            (0, 0, 0, 0, 0, 0, vec![], vec![], vec![])
        };

        let n_vocab = gguf.tensor_info("token_embd.weight")?.dims[1];

        Ok(Self {
            n_layers,
            n_vocab,
            n_embd,
            n_heads,
            n_kv_heads,
            head_dim,
            rope_dim,
            rope_theta,
            rms_eps,
            n_experts,
            n_experts_used,
            moe_inter,
            shexp_inter,
            hc_count,
            hc_low_rank,
            ssm_conv_kernel,
            ssm_state_size,
            ssm_k_heads,
            ssm_v_heads,
            is_recurrent,
            indexer_n_heads,
            indexer_head_dim,
            indexer_top_k,
            compress_ratios,
            ple_layer,
            ple_ngram_size,
            ple_heads_per_ngram,
            ple_n_heads,
            ple_head_dim,
            ple_conv_kernel,
            ple_eos_token_id,
            ple_multipliers,
            ple_head_offsets,
            ple_head_vocab_sizes,
        })
    }
}
