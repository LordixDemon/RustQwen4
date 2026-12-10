use crate::gguf::GgufModelFiles;
use anyhow::{Result, anyhow};
use fancy_regex::Regex;
use std::collections::HashMap;
use std::sync::Arc;

/// Exact Qwen4 GPT-2 byte-level BPE tokenizer loaded directly from GGUF metadata.
pub struct Qwen4Tokenizer {
    pub id_to_token: Vec<String>,
    pub token_to_id: HashMap<String, i32>,
    pub merges: HashMap<(String, String), usize>,
    pub special_tokens: Vec<(String, i32)>, // sorted longest-first for greedy special-token matching
    pub byte_to_char: [char; 256],
    pub char_to_byte: HashMap<char, u8>,
    pub pre_regex: Regex,
    pub eos_id: i32,
    pub im_end_id: i32,
    pub pad_id: i32,
    pub think_end_id: Option<i32>,
    pub cyrillic_bitset: Arc<Vec<u64>>,
    pub latin_bitset: Arc<Vec<u64>>,
}

/// Native Qwen4 reasoning effort tiers (`Off..XHigh`) plus engine-level `Max` and `Ultra`
/// test-time compute scaling tiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningEffort {
    Off,
    Low,
    High,
    XHigh,
    Max,
    Ultra,
}

impl ReasoningEffort {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "disabled" | "false" | "0" => Ok(Self::Off),
            "low" | "minimal" | "fast" => Ok(Self::Low),
            "high" | "medium" | "normal" | "default" => Ok(Self::High),
            "xhigh" | "extra_high" | "extra-high" | "very_high" => Ok(Self::XHigh),
            "max" | "maximum" | "deep" => Ok(Self::Max),
            "ultra" | "max_ultra" | "max-ultra" | "maxultra" | "extreme" => Ok(Self::Ultra),
            other => Err(anyhow!(
                "unsupported reasoning_effort '{}' (expected off, low, high, xhigh, max, or ultra)",
                other
            )),
        }
    }

    pub fn from_effort_and_thinking(
        effort: Option<&str>,
        thinking: Option<bool>,
    ) -> Result<Self> {
        if let Some(raw) = effort {
            let parsed = Self::parse(raw)?;
            if thinking == Some(false) && parsed != Self::Off {
                return Ok(Self::Off);
            }
            return Ok(parsed);
        }
        match thinking {
            Some(false) => Ok(Self::Off),
            Some(true) | None => Ok(Self::High),
        }
    }

    /// Exact effort label expected by Qwen4's native chat template (`off|low|high|xhigh`).
    pub fn native_effort_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Low => "low",
            Self::High => "high",
            Self::XHigh | Self::Max | Self::Ultra => "xhigh",
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Low => "low",
            Self::High => "high",
            Self::XHigh => "xhigh",
            Self::Max => "max",
            Self::Ultra => "ultra",
        }
    }

    pub fn is_thinking(self) -> bool {
        !matches!(self, Self::Off)
    }

    pub fn default_max_tokens(self) -> usize {
        match self {
            Self::Off | Self::Low => 2048,
            Self::High => 4096,
            Self::XHigh => 8192,
            Self::Max => 16384,
            Self::Ultra => 32768,
        }
    }
}

fn build_gpt2_byte_maps() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    for b in b'!'..=b'~' { bs.push(b); }
    for b in 0xA1u8..=0xACu8 { bs.push(b); }
    for b in 0xAEu8..=0xFFu8 { bs.push(b); }
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut byte_to_char = ['\0'; 256];
    let mut char_to_byte = HashMap::with_capacity(256);
    for (&b, &c) in bs.iter().zip(cs.iter()) {
        let ch = char::from_u32(c).unwrap_or('?');
        byte_to_char[b as usize] = ch;
        char_to_byte.insert(ch, b);
    }
    (byte_to_char, char_to_byte)
}

impl Qwen4Tokenizer {
    pub fn from_gguf(gguf: &GgufModelFiles) -> Result<Self> {
        let tokens = gguf
            .metadata
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_str_vec())
            .ok_or_else(|| anyhow!("missing tokenizer.ggml.tokens"))?
            .to_vec();

        let token_types = gguf
            .metadata
            .get("tokenizer.ggml.token_type")
            .and_then(|v| v.as_i32_vec())
            .unwrap_or_else(|| vec![1; tokens.len()]);

        let mut token_to_id = HashMap::with_capacity(tokens.len());
        let mut special_tokens = Vec::new();
        for (i, tok) in tokens.iter().enumerate() {
            let id = i as i32;
            token_to_id.insert(tok.clone(), id);
            // GGML token_type: 3 = CONTROL, 4 = USER_DEFINED
            let tt = token_types.get(i).copied().unwrap_or(1);
            if (tt == 3 || tt == 4) && !tok.is_empty() {
                special_tokens.push((tok.clone(), id));
            }
        }
        // Sort special tokens longest-first
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let merges_raw = gguf
            .metadata
            .get("tokenizer.ggml.merges")
            .and_then(|v| v.as_str_vec())
            .ok_or_else(|| anyhow!("missing tokenizer.ggml.merges"))?;
        let mut merges = HashMap::with_capacity(merges_raw.len());
        for (rank, m) in merges_raw.iter().enumerate() {
            if let Some((a, b)) = m.split_once(' ') {
                merges.insert((a.to_string(), b.to_string()), rank);
            }
        }

        let (byte_to_char, char_to_byte) = build_gpt2_byte_maps();

        // Exact Qwen3.5/Qwen4 pre-tokenizer regex from llama-vocab.cpp
        let pattern = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
        let pre_regex = Regex::new(pattern)?;

        let eos_id = gguf
            .metadata
            .get("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.as_u32())
            .unwrap_or(248046) as i32;
        let pad_id = gguf
            .metadata
            .get("tokenizer.ggml.padding_token_id")
            .and_then(|v| v.as_u32())
            .unwrap_or(248044) as i32;
        let im_end_id = token_to_id.get("<|im_end|>").copied().unwrap_or(eos_id);
        let think_end_id = token_to_id.get("</think>").copied();

        let n_words = (tokens.len() + 63) / 64;
        let mut cyrillic_bits = vec![0u64; n_words];
        let mut latin_bits = vec![0u64; n_words];
        let mut dec_buf = Vec::with_capacity(32);
        for (i, tok) in tokens.iter().enumerate() {
            let tt = token_types.get(i).copied().unwrap_or(1);
            if tt == 3 || tt == 4 {
                continue;
            }
            dec_buf.clear();
            for ch in tok.chars() {
                if let Some(&b) = char_to_byte.get(&ch) {
                    dec_buf.push(b);
                } else {
                    let mut tmp = [0u8; 4];
                    dec_buf.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                }
            }
            if let Ok(s) = std::str::from_utf8(&dec_buf) {
                let mut has_cyr = false;
                let mut has_lat = false;
                for c in s.chars() {
                    if ('\u{0400}'..='\u{04FF}').contains(&c) {
                        has_cyr = true;
                    } else if c.is_ascii_alphabetic() {
                        has_lat = true;
                    }
                }
                if has_cyr {
                    cyrillic_bits[i >> 6] |= 1u64 << (i & 63);
                }
                if has_lat {
                    latin_bits[i >> 6] |= 1u64 << (i & 63);
                }
            }
        }

        Ok(Self {
            id_to_token: tokens,
            token_to_id,
            merges,
            special_tokens,
            byte_to_char,
            char_to_byte,
            pre_regex,
            eos_id,
            im_end_id,
            pad_id,
            think_end_id,
            cyrillic_bitset: Arc::new(cyrillic_bits),
            latin_bitset: Arc::new(latin_bits),
        })
    }

    /// Encode text into token IDs (recognizing control/special tokens when `parse_special` is true).
    pub fn encode(&self, text: &str, parse_special: bool) -> Vec<i32> {
        let mut ids = Vec::new();
        if !parse_special {
            self.encode_ordinary(text, &mut ids);
            return ids;
        }

        let mut pos = 0;
        let mut chunk_start = 0;
        let bytes = text.as_bytes();
        while pos < bytes.len() {
            let mut matched = None;
            if bytes[pos] == b'<' {
                let tail = &text[pos..];
                for (st, sid) in &self.special_tokens {
                    if tail.starts_with(st.as_str()) {
                        matched = Some((st.len(), *sid));
                        break;
                    }
                }
            }
            if let Some((len, sid)) = matched {
                if pos > chunk_start {
                    self.encode_ordinary(&text[chunk_start..pos], &mut ids);
                }
                ids.push(sid);
                pos += len;
                chunk_start = pos;
            } else {
                // advance one UTF-8 char
                let ch = text[pos..].chars().next().unwrap();
                pos += ch.len_utf8();
            }
        }
        if chunk_start < text.len() {
            self.encode_ordinary(&text[chunk_start..], &mut ids);
        }
        ids
    }

    fn encode_ordinary(&self, text: &str, out: &mut Vec<i32>) {
        let mut cursor = 0;
        while cursor < text.len() {
            match self.pre_regex.find_from_pos(text, cursor) {
                Ok(Some(m)) => {
                    if m.start() > cursor {
                        self.bpe_piece(&text[cursor..m.start()], out);
                    }
                    self.bpe_piece(m.as_str(), out);
                    cursor = m.end();
                }
                _ => {
                    self.bpe_piece(&text[cursor..], out);
                    break;
                }
            }
        }
    }

    fn bpe_piece(&self, piece: &str, out: &mut Vec<i32>) {
        if piece.is_empty() {
            return;
        }
        let encoded: String = piece.bytes().map(|b| self.byte_to_char[b as usize]).collect();
        if let Some(&id) = self.token_to_id.get(&encoded) {
            out.push(id);
            return;
        }
        let mut symbols: Vec<String> = encoded.chars().map(|c| c.to_string()).collect();
        while symbols.len() >= 2 {
            let mut best_rank = usize::MAX;
            let mut best_idx = None;
            for i in 0..symbols.len() - 1 {
                if let Some(&rank) = self.merges.get(&(symbols[i].clone(), symbols[i + 1].clone())) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_idx = Some(i);
                    }
                }
            }
            let Some(idx) = best_idx else { break };
            let merged = format!("{}{}", symbols[idx], symbols[idx + 1]);
            symbols[idx] = merged;
            symbols.remove(idx + 1);
        }
        for sym in symbols {
            if let Some(&id) = self.token_to_id.get(&sym) {
                out.push(id);
            } else {
                // fallback byte-by-byte
                for ch in sym.chars() {
                    let s = ch.to_string();
                    if let Some(&id) = self.token_to_id.get(&s) {
                        out.push(id);
                    }
                }
            }
        }
    }

    pub fn decode_token_bytes(&self, id: i32) -> Vec<u8> {
        let Some(tok) = self.id_to_token.get(id as usize) else {
            return Vec::new();
        };
        // Control/special tokens decode as raw UTF-8
        if tok.starts_with("<|") && tok.ends_with("|>") || tok == "<think>" || tok == "</think>" {
            return tok.as_bytes().to_vec();
        }
        let mut out = Vec::with_capacity(tok.len());
        for ch in tok.chars() {
            if let Some(&b) = self.char_to_byte.get(&ch) {
                out.push(b);
            } else {
                let mut tmp = [0u8; 4];
                out.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
            }
        }
        out
    }

    pub fn decode(&self, ids: &[i32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            bytes.extend_from_slice(&self.decode_token_bytes(id));
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Format standard Qwen4 chat prompt with explicit native `Reasoning effort is set to ...` turn.
    pub fn format_chat_with_effort(
        &self,
        system: Option<&str>,
        user: &str,
        effort: ReasoningEffort,
    ) -> String {
        let mut s = String::new();
        s.push_str("<|im_start|>system\nReasoning effort is set to ");
        s.push_str(effort.native_effort_str());
        s.push_str(".<|im_end|>\n");
        if let Some(sys) = system {
            if !sys.is_empty() {
                s.push_str("<|im_start|>system\n");
                s.push_str(sys);
                s.push_str("<|im_end|>\n");
            }
        }
        s.push_str("<|im_start|>user\n");
        s.push_str(user);
        s.push_str("<|im_end|>\n<|im_start|>assistant\n<think>");
        if !effort.is_thinking() {
            s.push_str("</think>");
        }
        s
    }

    /// Format standard Qwen4 chat prompt (supports system prompt + thinking ON/OFF)
    pub fn format_chat(&self, system: Option<&str>, user: &str, thinking: bool) -> String {
        let effort = if thinking {
            ReasoningEffort::High
        } else {
            ReasoningEffort::Off
        };
        self.format_chat_with_effort(system, user, effort)
    }

    pub fn is_stop(&self, id: i32) -> bool {
        id == self.eos_id || id == self.im_end_id || id == self.pad_id
    }
}
