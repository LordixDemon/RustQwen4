use std::ffi::c_void;
use crate::config::Qwen4Config;
use crate::cpu_experts::CpuExpertStorage;
use crate::cuda_ffi::*;
use crate::gguf::GgufModelFiles;
use crate::nvfp4_file::NvFp4ModelFile;
use crate::ple_table::PleTable;
use crate::sampler::Sampler;
use crate::weights::*;
use anyhow::{Result, bail};
use memmap2::Mmap;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

const MAX_BATCH: usize = 256;
const TOPK_LOGITS: usize = 32;
const CHECKPOINT_STRIDE: usize = 1024;
const MAX_ACTIVE_CHECKPOINTS: usize = 48;
const MAX_ARCHIVED_CHECKPOINTS: usize = 12;
const MAX_ARCHIVED_SESSIONS: usize = 12;
const DEFAULT_MAX_ARCHIVED_BYTES: usize = 32 * 1024 * 1024 * 1024; // 32 GiB host DDR5 budget (env QWEN4_CACHE_RAM_GB)
const BRANCH_ARCHIVE_MIN_TOKENS: usize = 1024;
const QSA_RAW_RING_SLOTS: usize = 512; // power-of-2 ring buffer >= MAX_BATCH + 4

fn max_archived_bytes() -> usize {
    std::env::var("QWEN4_CACHE_RAM_GB")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&gb| gb >= 1)
        .map(|gb| gb.saturating_mul(1024 * 1024 * 1024))
        .unwrap_or(DEFAULT_MAX_ARCHIVED_BYTES)
}

#[derive(Clone, Default)]
pub struct PrefixCacheSummary {
    pub active_tokens: usize,
    pub active_checkpoints: usize,
    pub archived_sessions: usize,
    pub archived_bytes: usize,
    pub cache_hits: u64,
    pub ram_session_hits: u64,
    pub total_saved_tokens: u64,
}

#[derive(Clone)]
struct GpuRecurrentState {
    dn_conv: Vec<Vec<u8>>,
    dn_ssm: Vec<Vec<u8>>,
    ple_hist: Vec<u8>,
    idx_k_raw: Vec<Vec<u8>>,
    mtp_idx_k_raw: Option<Vec<u8>>,
    mtp_h_cur: Option<Vec<u8>>,
}

impl GpuRecurrentState {
    fn byte_len(&self) -> usize {
        let mut n = self.ple_hist.len();
        for v in &self.dn_conv { n += v.len(); }
        for v in &self.dn_ssm { n += v.len(); }
        for v in &self.idx_k_raw { n += v.len(); }
        if let Some(v) = &self.mtp_idx_k_raw { n += v.len(); }
        if let Some(v) = &self.mtp_h_cur { n += v.len(); }
        n
    }
}

pub struct MultimodalPrompt<'a> {
    pub prompt_tokens: &'a [i32],
    pub cache_key_tokens: &'a [i32],
    pub mrope_positions: &'a [[i32; 3]],
    pub final_rope_delta: i32,
    pub image_spans: Vec<(usize, &'a [f32])>,
}

/// Fast O(1)-window token-ID repetition loop detector.
/// Returns `Some((period, repeats))` on degenerate token/phrase/sentence cycles while staying immune
/// to legitimate Markdown tables, ASCII dividers, repeated indentation, and structured code/JSON.
pub fn detect_repetition_loop(tokens: &[i32], in_thinking: bool) -> Option<(usize, usize)> {
    let n = tokens.len();
    if n < 32 {
        return None;
    }
    let max_period = 128usize.min(n / 3);
    for period in 1..=max_period {
        let needed_repeats = if in_thinking {
            if period <= 3 {
                24
            } else if period <= 12 {
                7
            } else if period <= 64 {
                5
            } else {
                3
            }
        } else if period <= 3 {
            64
        } else if period <= 12 {
            14
        } else if period <= 64 {
            8
        } else {
            5
        };
        let span = period * needed_repeats;
        if span > n {
            continue;
        }
        let tail = &tokens[n - span..];
        let pat = &tail[span - period..];
        let mut all_match = true;
        for r in 0..(needed_repeats - 1) {
            if &tail[r * period..(r + 1) * period] != pat {
                all_match = false;
                break;
            }
        }
        if all_match {
            return Some((period, needed_repeats));
        }
    }
    None
}

#[cfg(test)]
pub fn has_repetition_loop(tokens: &[i32], in_thinking: bool) -> bool {
    detect_repetition_loop(tokens, in_thinking).is_some()
}

/// Inference-time reasoning controller supporting `Max`/`Ultra` (s1 Budget Forcing self-verification),
/// dynamic EN/RU thinking-language matching, and graceful `<think>` closing so final answers never truncate.
#[derive(Debug, Clone, Default)]
pub struct ThinkingControl {
    /// Vocabulary token ID of `</think>` (`None` disables interception/tracking).
    pub think_end_id: Option<i32>,
    /// Whether generation starts inside an open `<think>` block.
    pub start_in_thinking: bool,
    /// Number of premature `</think>` self-verification passes (e.g. 1 for `Max`, 3 for `Ultra`).
    pub ultra_passes: usize,
    /// Optional minimum thinking tokens floor before allowing `</think>`.
    pub min_thinking_tokens: usize,
    /// Safety cap on total self-verification passes per request (clamped <= 6).
    pub max_extensions: usize,
    /// Optional hard cap on thinking tokens before smoothly injecting `force_close_tokens`.
    pub max_thinking_tokens: usize,
    /// Reserve at least this many tokens out of `max_tokens` for the final answer after `</think>`.
    pub answer_reserve_tokens: usize,
    /// Default fallback language when generated `<think>` has too few alphabetic tokens yet.
    pub default_cyrillic: bool,
    /// Precomputed O(1) Cyrillic/Latin token-ID bitsets for matching the live language of `<think>`.
    pub cyrillic_tokens: Option<Arc<Vec<u64>>>,
    pub latin_tokens: Option<Arc<Vec<u64>>>,
    /// Continuation token sequences (EN/primary) injected on each `</think>` interception (last repeats).
    pub pass_continuations: Vec<Vec<i32>>,
    /// Continuation token sequences (RU) used only when the active `<think>` trace itself is Cyrillic.
    pub pass_continuations_ru: Vec<Vec<i32>>,
    /// Token sequence injected when auto-closing `<think>` (EN/primary).
    pub force_close_tokens: Vec<i32>,
    /// Token sequence injected when auto-closing Cyrillic `<think>`.
    pub force_close_tokens_ru: Vec<i32>,
}

impl ThinkingControl {
    pub fn from_effort(
        tokenizer: &crate::tokenizer::Qwen4Tokenizer,
        effort: crate::tokenizer::ReasoningEffort,
        max_tokens: usize,
        is_cyrillic: bool,
        has_tools: bool,
        thinking_passes_override: Option<usize>,
        min_thinking_override: Option<usize>,
        max_thinking_override: Option<usize>,
    ) -> Self {
        use crate::tokenizer::ReasoningEffort;

        let start_in_thinking = effort.is_thinking();
        let think_end_id = tokenizer.think_end_id;
        if !start_in_thinking || think_end_id.is_none() {
            return Self {
                think_end_id,
                start_in_thinking,
                ..Self::default()
            };
        }

        // In multi-step tool-calling agent loops (e.g. DeepSeek Harness), keep Ultra focused and
        // non-bloating on routine file/tool steps while preserving full depth on complex standalone tasks.
        let (default_passes, default_min_think, default_max_think) = if has_tools {
            match effort {
                ReasoningEffort::Low => (0, 0, 2048),
                ReasoningEffort::High => (0, 0, 4096),
                ReasoningEffort::XHigh => (0, 0, 8192),
                ReasoningEffort::Max => (1, 0, 8192),
                ReasoningEffort::Ultra => (1, 256, 12288),
                ReasoningEffort::Off => (0, 0, 0),
            }
        } else {
            match effort {
                ReasoningEffort::Low => (0, 0, 4096),
                ReasoningEffort::High => (0, 0, 8192),
                ReasoningEffort::XHigh => (0, 0, 12288),
                ReasoningEffort::Max => (1, 0, 12288),
                ReasoningEffort::Ultra => (3, 2048, 16384),
                ReasoningEffort::Off => (0, 0, 0),
            }
        };
        let ultra_passes = thinking_passes_override.unwrap_or(default_passes).min(6);
        let min_thinking_tokens = min_thinking_override.unwrap_or(default_min_think);
        let max_thinking_tokens = max_thinking_override.unwrap_or(default_max_think);
        let max_extensions = if min_thinking_tokens > 0 {
            if has_tools {
                ultra_passes.max(2).min(4)
            } else {
                ultra_passes.max(4).min(6)
            }
        } else {
            ultra_passes
        };

        let max_reserve_cap = if matches!(effort, ReasoningEffort::Ultra) { 2048 } else { 1536 };
        let answer_reserve_tokens = if max_tokens >= 1024 {
            (max_tokens / 5).clamp(256, max_reserve_cap)
        } else {
            0
        };

        // Clean `:\n`-terminated triggers (no dangling trailing space after Cyrillic verbs, avoiding BPE CJK glitches).
        let (pass_continuations, pass_continuations_ru) = if ultra_passes > 0 || min_thinking_tokens > 0 {
            let prompts_en: [&str; 3] = [
                "\nWait, let me double-check every detail and edge case:\n",
                "\nHold on, let me check for any subtle bugs or missed constraints:\n",
                "\nLet me verify one final tricky case step by step:\n",
            ];
            let prompts_ru: [&str; 3] = [
                "\nПодожди, проверю детали и возможные ошибки:\n",
                "\nСтоп, проверю граничные случаи и скрытые баги:\n",
                "\nПрогоню ещё один контрольный пример по шагам:\n",
            ];
            let enc = |arr: [&str; 3]| -> Vec<Vec<i32>> {
                arr.iter()
                    .map(|p| tokenizer.encode(p, false))
                    .filter(|v| !v.is_empty())
                    .collect()
            };
            (enc(prompts_en), enc(prompts_ru))
        } else {
            (Vec::new(), Vec::new())
        };

        let force_close_tokens = tokenizer.encode(
            "\nNow I will present the complete, verified final solution.</think>\n",
            true,
        );
        let force_close_tokens_ru = tokenizer.encode(
            "\nПора зафиксировать полное и проверенное итоговое решение.</think>\n",
            true,
        );

        Self {
            think_end_id,
            start_in_thinking,
            ultra_passes,
            min_thinking_tokens,
            max_extensions,
            max_thinking_tokens,
            answer_reserve_tokens,
            default_cyrillic: is_cyrillic,
            cyrillic_tokens: Some(Arc::clone(&tokenizer.cyrillic_bitset)),
            latin_tokens: Some(Arc::clone(&tokenizer.latin_bitset)),
            pass_continuations,
            pass_continuations_ru,
            force_close_tokens,
            force_close_tokens_ru,
        }
    }

    /// Detect whether the currently generated `<think>` tokens are predominantly Cyrillic (O(1) bitset scan).
    pub fn is_trace_cyrillic(&self, recent_tokens: &[i32]) -> bool {
        let (Some(cyr_bits), Some(lat_bits)) = (&self.cyrillic_tokens, &self.latin_tokens) else {
            return self.default_cyrillic;
        };
        let window = &recent_tokens[recent_tokens.len().saturating_sub(160)..];
        let mut cyr = 0usize;
        let mut lat = 0usize;
        for &tid in window {
            if tid < 0 {
                continue;
            }
            let u = tid as usize;
            let w = u >> 6;
            let m = 1u64 << (u & 63);
            if w < cyr_bits.len() && (cyr_bits[w] & m) != 0 {
                cyr += 1;
            }
            if w < lat_bits.len() && (lat_bits[w] & m) != 0 {
                lat += 1;
            }
        }
        if cyr + lat < 4 {
            self.default_cyrillic
        } else {
            cyr > lat
        }
    }

    pub fn continuation_for(&self, pass_idx: usize) -> &[i32] {
        if self.pass_continuations.is_empty() {
            return &[];
        }
        let idx = pass_idx.min(self.pass_continuations.len() - 1);
        &self.pass_continuations[idx]
    }

    pub fn continuation_for_context(&self, pass_idx: usize, recent_tokens: &[i32]) -> &[i32] {
        let list = if !self.pass_continuations_ru.is_empty() && self.is_trace_cyrillic(recent_tokens) {
            &self.pass_continuations_ru
        } else {
            &self.pass_continuations
        };
        if list.is_empty() {
            return &[];
        }
        let idx = pass_idx.min(list.len() - 1);
        &list[idx]
    }

    pub fn force_close_for_context(&self, recent_tokens: &[i32]) -> &[i32] {
        if !self.force_close_tokens_ru.is_empty() && self.is_trace_cyrillic(recent_tokens) {
            &self.force_close_tokens_ru
        } else {
            &self.force_close_tokens
        }
    }

    pub fn should_extend(
        &self,
        think_tokens: usize,
        generated_len: usize,
        max_tokens: usize,
        extensions_used: usize,
    ) -> bool {
        if self.think_end_id.is_none() || self.pass_continuations.is_empty() {
            return false;
        }
        let hard_cap = self.max_extensions.max(self.ultra_passes).min(6);
        if extensions_used >= hard_cap {
            return false;
        }
        let want_pass = extensions_used < self.ultra_passes;
        let want_floor = self.min_thinking_tokens > 0 && think_tokens < self.min_thinking_tokens;
        if !want_pass && !want_floor {
            return false;
        }
        if self.max_thinking_tokens > 0 && think_tokens >= self.max_thinking_tokens {
            return false;
        }
        let ext_len = self.continuation_for(extensions_used).len();
        let remaining = max_tokens.saturating_sub(generated_len);
        remaining >= self.answer_reserve_tokens.saturating_add(ext_len).saturating_add(64)
    }

    pub fn should_force_close(
        &self,
        think_tokens: usize,
        generated_len: usize,
        max_tokens: usize,
    ) -> bool {
        if self.force_close_tokens.is_empty() {
            return false;
        }
        let remaining = max_tokens.saturating_sub(generated_len);
        if remaining <= self.force_close_tokens.len() + 8 {
            return false;
        }
        let hit_cap = self.max_thinking_tokens > 0 && think_tokens >= self.max_thinking_tokens;
        let hit_reserve = self.answer_reserve_tokens > 0
            && max_tokens >= self.answer_reserve_tokens * 2
            && remaining <= self.answer_reserve_tokens + self.force_close_tokens.len();
        hit_cap || hit_reserve
    }

    /// Strengthen `<think>` control when a cross-turn repeated tool-call loop is detected.
    /// Does not alter the prompt prefix (preserves 99%+ KV cache hits) and forces the model
    /// to reflect on the prior tool output/error before emitting another tool call.
    pub fn apply_loop_breaker(
        &mut self,
        tokenizer: &crate::tokenizer::Qwen4Tokenizer,
        tool_name: &str,
        hard: bool,
    ) {
        if !self.start_in_thinking || self.think_end_id.is_none() {
            return;
        }
        let target = if tool_name.is_empty() {
            "the same tool".to_string()
        } else {
            format!("`{}`", tool_name)
        };
        let prompt_en = if hard {
            format!(
                "\nSTOP — I am stuck repeating {} with the same arguments and making no progress. I must NOT call it the same way again. Let me read the last tool output/error carefully and either use a different approach or stop calling tools and explain the issue to the user:\n",
                target
            )
        } else {
            format!(
                "\nWait — I already called {} with identical arguments multiple times. Let me carefully inspect the last tool output/error and change my parameters or approach instead of repeating the same call:\n",
                target
            )
        };
        let prompt_ru = if hard {
            format!(
                "\nСТОП — я зациклился и повторяю вызов {} с теми же аргументами без прогресса. Нельзя повторять этот вызов снова. Внимательно прочитаю последний вывод/ошибку инструмента и либо сменю подход, либо остановлюсь и объясню проблему пользователю:\n",
                target
            )
        } else {
            format!(
                "\nПодожди — я уже несколько раз вызвал {} с одинаковыми аргументами. Внимательно проверю последний вывод/ошибку инструмента и изменю параметры или подход вместо повторения:\n",
                target
            )
        };
        let tok_en = tokenizer.encode(&prompt_en, false);
        let tok_ru = tokenizer.encode(&prompt_ru, false);
        if !tok_en.is_empty() {
            self.pass_continuations.insert(0, tok_en);
        }
        if !tok_ru.is_empty() {
            self.pass_continuations_ru.insert(0, tok_ru);
        }
        self.min_thinking_tokens = self.min_thinking_tokens.max(if hard { 96 } else { 48 });
        self.max_extensions = self.max_extensions.max(2);
        if hard {
            self.ultra_passes = self.ultra_passes.max(1);
        }
    }

    /// Guard against inherited `<think></think>` imitation spirals when `effort >= high`:
    /// if several consecutive prior turns had empty thinking, intercept a premature `</think>`
    /// at token 0 once so reasoning resumes cleanly.
    pub fn apply_anti_empty_think_guard(&mut self, tokenizer: &crate::tokenizer::Qwen4Tokenizer) {
        if !self.start_in_thinking || self.think_end_id.is_none() {
            return;
        }
        if self.pass_continuations.is_empty() {
            let tok_en = tokenizer.encode("\nLet me carefully think through the next step:\n", false);
            if !tok_en.is_empty() {
                self.pass_continuations.push(tok_en);
            }
        }
        if self.pass_continuations_ru.is_empty() {
            let tok_ru = tokenizer.encode("\nВнимательно продумаю следующий шаг:\n", false);
            if !tok_ru.is_empty() {
                self.pass_continuations_ru.push(tok_ru);
            }
        }
        self.min_thinking_tokens = self.min_thinking_tokens.max(16);
        self.max_extensions = self.max_extensions.max(1);
    }
}

#[derive(Clone)]
struct PrefixCheckpoint {
    pos: usize,
    mtp_pos: usize,
    rope_delta: i32,
    pinned: bool,
    gpu_states: Vec<GpuRecurrentState>,
}

impl PrefixCheckpoint {
    fn byte_len(&self) -> usize {
        self.gpu_states.iter().map(|s| s.byte_len()).sum()
    }
}

/// Select at most `max_keep` checkpoint indices while ALWAYS preserving:
/// - index `0` (earliest checkpoint),
/// - up to `3` earliest `pinned` checkpoints (e.g. shared system+tools prompt boundary for subagents),
/// - the last `keep_tail` checkpoints (active turn tail),
/// and distributing the remaining budget evenly across the middle token span.
pub(crate) fn select_kept_checkpoint_indices(
    positions: &[usize],
    pinned: &[bool],
    max_keep: usize,
    keep_tail: usize,
) -> Vec<usize> {
    let n = positions.len();
    if n <= max_keep {
        return (0..n).collect();
    }
    if max_keep == 0 {
        return Vec::new();
    }
    let mut selected = vec![false; n];
    let mut count = 0usize;
    let mark = |idx: usize, sel: &mut [bool], cnt: &mut usize, cap: usize| {
        if idx < sel.len() && !sel[idx] && *cnt < cap {
            sel[idx] = true;
            *cnt += 1;
        }
    };

    // 1. Always preserve the tail (most recent checkpoints)
    let tail_start = n.saturating_sub(keep_tail.min(max_keep));
    for idx in (tail_start..n).rev() {
        mark(idx, &mut selected, &mut count, max_keep);
    }
    // 2. Always preserve earliest checkpoint
    mark(0, &mut selected, &mut count, max_keep);
    // 3. Preserve up to 3 earliest pinned checkpoints (shared system/tools boundaries)
    let mut pinned_kept = 0usize;
    for idx in 0..n {
        if pinned.get(idx).copied().unwrap_or(false) {
            if !selected[idx] {
                mark(idx, &mut selected, &mut count, max_keep);
            }
            pinned_kept += 1;
            if pinned_kept >= 3 || count >= max_keep {
                break;
            }
        }
    }

    // 4. Fill remaining budget evenly across unselected middle checkpoints by token position
    let budget = max_keep.saturating_sub(count);
    if budget > 0 && n > 2 {
        let min_pos = positions[0];
        let max_pos = positions[n - 1];
        let span = max_pos.saturating_sub(min_pos);
        if span > 0 {
            for slot in 1..=budget {
                let target = min_pos + (span as u128 * slot as u128 / (budget as u128 + 1)) as usize;
                let mut best_idx = None;
                let mut best_dist = usize::MAX;
                for idx in 0..n {
                    if selected[idx] {
                        continue;
                    }
                    let dist = positions[idx].abs_diff(target);
                    if dist < best_dist {
                        best_dist = dist;
                        best_idx = Some(idx);
                    }
                }
                if let Some(idx) = best_idx {
                    mark(idx, &mut selected, &mut count, max_keep);
                } else {
                    break;
                }
            }
        }
    }

    (0..n).filter(|&i| selected[i]).collect()
}

struct GpuKvSnapshot {
    kv_len: usize,
    pool_len: usize,
    mtp_kv_len: usize,
    mtp_pool_len: usize,
    k_slices: Vec<Vec<u8>>,
    v_slices: Vec<Vec<u8>>,
    k_scale_slices: Vec<Vec<u8>>,
    v_scale_slices: Vec<Vec<u8>>,
    idx_pool_slices: Vec<Vec<u8>>,
    mtp_k: Option<Vec<u8>>,
    mtp_v: Option<Vec<u8>>,
    mtp_k_scales: Option<Vec<u8>>,
    mtp_v_scales: Option<Vec<u8>>,
    mtp_idx_pool: Option<Vec<u8>>,
}

impl GpuKvSnapshot {
    fn byte_len(&self) -> usize {
        let mut n = 0usize;
        for v in &self.k_slices { n += v.len(); }
        for v in &self.v_slices { n += v.len(); }
        for v in &self.k_scale_slices { n += v.len(); }
        for v in &self.v_scale_slices { n += v.len(); }
        for v in &self.idx_pool_slices { n += v.len(); }
        if let Some(v) = &self.mtp_k { n += v.len(); }
        if let Some(v) = &self.mtp_v { n += v.len(); }
        if let Some(v) = &self.mtp_k_scales { n += v.len(); }
        if let Some(v) = &self.mtp_v_scales { n += v.len(); }
        if let Some(v) = &self.mtp_idx_pool { n += v.len(); }
        n
    }
}

struct ArchivedSession {
    tokens: Vec<i32>,
    history_tokens: Vec<i32>,
    checkpoints: Vec<PrefixCheckpoint>,
    gpu_kvs: Vec<GpuKvSnapshot>,
    approx_bytes: usize,
    last_used_seq: u64,
}

/// Decide whether rolling back a session of length `full_len` to `fork_pos` represents a genuine
/// branch/subagent switch worth archiving in DDR5 RAM (versus a minor 1-turn tail diff).
pub(crate) fn should_archive_branch(full_len: usize, fork_pos: usize) -> bool {
    let discarded = full_len.saturating_sub(fork_pos);
    discarded >= 8192
        || (discarded >= BRANCH_ARCHIVE_MIN_TOKENS && discarded.saturating_mul(5) >= full_len)
}

fn common_prefix_len(a: &[i32], b: &[i32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

pub struct EngineOptions {
    pub num_gpus: usize,
    pub max_seq: usize,
    pub vram_budget_gib: f64,
    pub gpu_experts_override: Option<usize>,
    pub use_cuda_graphs: bool,
    pub mtp_path: Option<std::path::PathBuf>,
    pub mtp_draft_steps: usize,
    pub mmproj_path: Option<std::path::PathBuf>,
}

impl Default for EngineOptions {
    fn default() -> Self {
        Self {
            num_gpus: 2,
            max_seq: 32768,
            vram_budget_gib: 21.8,
            gpu_experts_override: None,
            use_cuda_graphs: true,
            mtp_path: None,
            mtp_draft_steps: 0,
            mmproj_path: None,
        }
    }
}

struct PeerPointers {
    flag: *mut u32,
}

unsafe impl Send for PeerPointers {}
unsafe impl Sync for PeerPointers {}

#[derive(Clone, Copy)]
enum HcPreCombine<'a> {
    None,
    Local,
    P2p(&'a PeerPointers),
}

struct GpuRuntime {
    rank: usize,
    world_size: usize,
    dev: i32,
    stream: CudaStream,
    cublas: CublasHandle,
    weights: GpuShardWeights,

    // KV caches & QSA indexer caches (10 full-attention layers)
    full_attn_map: Vec<Option<usize>>, // layer -> fa_idx
    deltanet_map: Vec<Option<usize>>,  // layer -> dn_idx
    k_caches: Vec<DevBuf>,
    v_caches: Vec<DevBuf>,
    k_scales: Vec<DevBuf>,
    v_scales: Vec<DevBuf>,
    idx_k_raw_caches: Vec<DevBuf>,
    idx_k_pool_caches: Vec<DevBuf>,

    // DeltaNet recurrent states (30 layers)
    dn_conv_states: Vec<DevBuf>,
    dn_ssm_states: Vec<DevBuf>,

    // PLE dilated conv history (layer 1: [9, 8192] F32)
    ple_conv_hist: DevBuf,

    // MTP KV cache & 3-slot O(1) verify rollback snapshot buffers (if MTP loaded)
    mtp_k_cache: Option<DevBuf>,
    mtp_v_cache: Option<DevBuf>,
    mtp_k_scales: Option<DevBuf>,
    mtp_v_scales: Option<DevBuf>,
    mtp_idx_k_raw: Option<DevBuf>,
    mtp_idx_k_pool: Option<DevBuf>,
    mtp_h_cur: Option<DevBuf>,
    mtp_h_batch: Option<DevBuf>,
    mtp_e_buf: Option<DevBuf>,
    mtp_eh_concat: Option<DevBuf>,
    mtp_pos_dev: Option<DevBuf>,
    verify_snap_dn_conv: Vec<DevBuf>,
    verify_snap_dn_ssm: Vec<DevBuf>,
    verify_snap_ple_hist: Option<DevBuf>,

    // Preallocated scratch buffers (MAX_BATCH)
    tok_ids_dev: DevBuf,
    pos_dev: DevBuf,
    rope_delta_dev: DevBuf,
    mrope_pos_dev: DevBuf,
    emb_override_dev: DevBuf,
    emb_override_mask_dev: DevBuf,
    res_hc: DevBuf,
    xn: DevBuf,
    hc_lo_inj: DevBuf,
    hc_lo: DevBuf,
    hc_inj: DevBuf,
    hc_gate: DevBuf,
    cur: DevBuf,
    act_q8_qs: DevBuf,
    act_q8_ds: DevBuf,
    qkvz: DevBuf,
    beta_alpha: DevBuf,
    dn_q: DevBuf,
    dn_k: DevBuf,
    dn_v: DevBuf,
    dn_z: DevBuf,
    dn_g: DevBuf,
    dn_beta: DevBuf,
    dn_out: DevBuf,
    attn_q_gate: DevBuf,
    attn_k: DevBuf,
    attn_v: DevBuf,
    attn_q: DevBuf,
    attn_gate: DevBuf,
    attn_out: DevBuf,
    attn_split_buf: DevBuf,
    idx_q: DevBuf,
    idx_k: DevBuf,
    top_pool_ids: DevBuf,
    n_sel_pools: DevBuf,
    qsa_cand_scores: DevBuf,
    qsa_cand_ids: DevBuf,
    ple_emb: DevBuf,
    ple_key: DevBuf,
    ple_key_n: DevBuf,
    ple_q_n: DevBuf,
    ple_val: DevBuf,
    ple_gated: DevBuf,
    ple_conv_in: DevBuf,
    router_logits: DevBuf,
    topk_ids: DevBuf,
    topk_weights: DevBuf,
    moe_inter: DevBuf,
    moe_inter_q8_qs: DevBuf,
    moe_inter_q8_ds: DevBuf,
    shexp_inter: DevBuf,
    shexp_gate_scalar: DevBuf,
    block_out: DevBuf,
    cpu_moe_dev: DevBuf,
    logits_local: DevBuf,
    argmax_tmp_vals: DevBuf,
    argmax_tmp_idxs: DevBuf,
    argmax_val: DevBuf,
    argmax_idx: DevBuf,
    bf16_tmp: DevBuf,
    // Reusable L2-resident BF16 weight dequant buffer (<=48 MiB) for Tensor Core prefill GEMM (optional for tight-VRAM GPUs)
    w_bf16_scratch: Option<DevBuf>,
    // Tiny GPU counting-sort + TILE=8 worklist buffers for expert-grouped MoE prefill (~11 KB total)
    moe_exp_offsets: DevBuf,
    moe_sorted_tok_slot: DevBuf,
    moe_sorted_weights: DevBuf,
    moe_worklist: DevBuf,

    // P2P sync state
    p2p_flag: DevBuf,
    p2p_seq: DevBuf,

    // Pinned host buffers for zero-overhead H2D/D2H
    h_tok_ids: PinnedBuf,
    h_pos: PinnedBuf,
    h_rope_delta: PinnedBuf,
    h_mtp_pos: PinnedBuf,
    h_sync_tok_ids: PinnedBuf,
    h_sync_mtp_pos: PinnedBuf,
    h_ple_emb: PinnedBuf,
    h_cur: PinnedBuf,
    h_topk_ids: PinnedBuf,
    h_topk_weights: PinnedBuf,
    h_cpu_moe: PinnedBuf,
    h_argmax_val: PinnedBuf,
    h_argmax_idx: PinnedBuf,
    h_logits: PinnedBuf,

    // Optional 1-layer shared VRAM staging buffer for Zero-Copy DDR5 prefill (H2D DMA -> 1008 GB/s GDDR6X attention!)
    kv_stage_max_seq: usize,
    kv_stage_k: Option<DevBuf>,
    kv_stage_v: Option<DevBuf>,
    kv_stage_k_scales: Option<DevBuf>,
    kv_stage_v_scales: Option<DevBuf>,

    // Captured CUDA Graphs for T=1 decode, T=2..4 commit/verify, and single-layer MTP draft
    decode_graph: Option<CudaGraphExec>,
    verify_graphs: [Option<CudaGraphExec>; 5],
    verify_logits_graphs: [Option<CudaGraphExec>; 5],
    mtp_graph: Option<CudaGraphExec>,
    mtp_chain_graphs: [Option<CudaGraphExec>; 4],
    mtp_sync_graphs: [Option<CudaGraphExec>; 4],
    mtp_draft_out_dev: DevBuf,
    h_mtp_draft_out: PinnedBuf,
}

impl GpuRuntime {
    fn new(
        src: &TensorSource,
        cfg: &Qwen4Config,
        rank: usize,
        world_size: usize,
        dev: i32,
        max_seq: usize,
        gpu_expert_limit: usize,
        mtp_src: Option<&TensorSource>,
        kv_zero_copy: bool,
    ) -> Result<Self> {
        let stream = CudaStream::new(dev)?;
        let cublas = CublasHandle::new(dev, &stream)?;
        let weights = load_gpu_shard(
            src, cfg, rank, world_size, dev, gpu_expert_limit, mtp_src, stream.raw,
        )?;
        Self::from_weights(cfg, rank, world_size, dev, max_seq, stream, cublas, weights, kv_zero_copy)
    }

    fn from_weights(
        cfg: &Qwen4Config,
        rank: usize,
        world_size: usize,
        dev: i32,
        max_seq: usize,
        stream: CudaStream,
        cublas: CublasHandle,
        weights: GpuShardWeights,
        kv_zero_copy: bool,
    ) -> Result<Self> {

        let mut full_attn_map = vec![None; cfg.n_layers];
        let mut deltanet_map = vec![None; cfg.n_layers];
        let mut k_caches = Vec::new();
        let mut v_caches = Vec::new();
        let mut k_scales = Vec::new();
        let mut v_scales = Vec::new();
        let mut idx_k_raw_caches = Vec::new();
        let mut idx_k_pool_caches = Vec::new();
        let mut dn_conv_states = Vec::new();
        let mut dn_ssm_states = Vec::new();

        let kv_heads_loc = cfg.n_kv_heads / world_size;
        let kh_loc = cfg.ssm_k_heads / world_size;
        let vh_loc = cfg.ssm_v_heads / world_size;
        let conv_dim_loc = (2 * kh_loc + vh_loc) * cfg.ssm_state_size;
        let max_pools = (max_seq / 4) + 8;

        for il in 0..cfg.n_layers {
            if cfg.is_recurrent[il] {
                deltanet_map[il] = Some(dn_conv_states.len());
                dn_conv_states.push(DevBuf::alloc_zeroed(
                    dev,
                    (cfg.ssm_conv_kernel - 1) * conv_dim_loc * 4,
                    stream.raw,
                )?);
                dn_ssm_states.push(DevBuf::alloc_zeroed(
                    dev,
                    vh_loc * cfg.ssm_state_size * cfg.ssm_state_size * 4,
                    stream.raw,
                )?);
            } else {
                full_attn_map[il] = Some(k_caches.len());
                let kv_bytes = max_seq * kv_heads_loc * cfg.head_dim;
                let scale_bytes = max_seq * kv_heads_loc * 2;
                let alloc_kv = |bytes: usize| -> Result<DevBuf> {
                    if kv_zero_copy {
                        DevBuf::alloc_zero_copy_host_zeroed(dev, bytes)
                    } else {
                        DevBuf::alloc_zeroed(dev, bytes, stream.raw)
                    }
                };
                k_caches.push(alloc_kv(kv_bytes)?);
                v_caches.push(alloc_kv(kv_bytes)?);
                k_scales.push(alloc_kv(scale_bytes)?);
                v_scales.push(alloc_kv(scale_bytes)?);
                idx_k_raw_caches.push(DevBuf::alloc_zeroed(
                    dev,
                    QSA_RAW_RING_SLOTS * cfg.indexer_head_dim * 4,
                    stream.raw,
                )?);
                idx_k_pool_caches.push(DevBuf::alloc_zeroed(
                    dev,
                    max_pools * cfg.indexer_head_dim * 2,
                    stream.raw,
                )?);
            }
        }

        let hc_dim = cfg.hc_count * cfg.n_embd;
        let ple_hist_rows = if cfg.ple_layer.is_some() {
            (cfg.ple_conv_kernel - 1) * cfg.ple_ngram_size
        } else {
            1
        };
        let ple_conv_hist = DevBuf::alloc_zeroed(dev, ple_hist_rows * hc_dim * 4, stream.raw)?;

        const MAX_VERIFY_SLOTS: usize = 3;
        let (mtp_k_cache, mtp_v_cache, mtp_k_scales, mtp_v_scales, mtp_idx_k_raw, mtp_idx_k_pool, mtp_h_cur, mtp_h_batch, mtp_e_buf, mtp_eh_concat, mtp_pos_dev, verify_snap_dn_conv, verify_snap_dn_ssm, verify_snap_ple_hist) =
            if weights.mtp.is_some() {
                let kv_bytes = max_seq * kv_heads_loc * cfg.head_dim;
                let scale_bytes = max_seq * kv_heads_loc * 2;
                let mut s_conv = Vec::with_capacity(dn_conv_states.len());
                let mut s_ssm = Vec::with_capacity(dn_ssm_states.len());
                for c in &dn_conv_states {
                    s_conv.push(DevBuf::alloc_zeroed(dev, c.bytes * MAX_VERIFY_SLOTS, stream.raw)?);
                }
                for s in &dn_ssm_states {
                    s_ssm.push(DevBuf::alloc_zeroed(dev, s.bytes * MAX_VERIFY_SLOTS, stream.raw)?);
                }
                let alloc_kv = |bytes: usize| -> Result<DevBuf> {
                    if kv_zero_copy {
                        DevBuf::alloc_zero_copy_host_zeroed(dev, bytes)
                    } else {
                        DevBuf::alloc_zeroed(dev, bytes, stream.raw)
                    }
                };
                (
                    Some(alloc_kv(kv_bytes)?),
                    Some(alloc_kv(kv_bytes)?),
                    Some(alloc_kv(scale_bytes)?),
                    Some(alloc_kv(scale_bytes)?),
                    Some(DevBuf::alloc_zeroed(dev, QSA_RAW_RING_SLOTS * cfg.indexer_head_dim * 4, stream.raw)?),
                    Some(DevBuf::alloc_zeroed(dev, max_pools * cfg.indexer_head_dim * 2, stream.raw)?),
                    Some(DevBuf::alloc_zeroed(dev, hc_dim * 4, stream.raw)?),
                    Some(DevBuf::alloc_zeroed(dev, MAX_BATCH * hc_dim * 4, stream.raw)?),
                    Some(DevBuf::alloc_zeroed(dev, MAX_BATCH * cfg.n_embd * 4, stream.raw)?),
                    Some(DevBuf::alloc_zeroed(dev, MAX_BATCH * cfg.hc_count * 2 * cfg.n_embd * 4, stream.raw)?),
                    Some(DevBuf::alloc_zeroed(dev, 4, stream.raw)?),
                    s_conv,
                    s_ssm,
                    Some(DevBuf::alloc_zeroed(dev, ple_conv_hist.bytes * MAX_VERIFY_SLOTS, stream.raw)?),
                )
            } else {
                (None, None, None, None, None, None, None, None, None, None, None, vec![], vec![], None)
            };

        let vocab_local = weights.vocab_local;
        let nh_loc = cfg.n_heads / world_size;
        let inter_loc = cfg.moe_inter / world_size;
        let sh_loc = cfg.shexp_inter / world_size;
        let val_dim_loc = vh_loc * cfg.ssm_state_size;
        let key_dim_loc = kh_loc * cfg.ssm_state_size;

        let max_dense_elems = ((conv_dim_loc + val_dim_loc) * cfg.n_embd)
            .max(nh_loc * 2 * cfg.head_dim * cfg.n_embd)
            .max(hc_dim * cfg.n_embd)
            .max(cfg.n_embd * val_dim_loc);
        let w_bf16_scratch = DevBuf::alloc(dev, max_dense_elems * 2).ok();

        let stream_raw = stream.raw;
        let mut rt = Self {
            rank,
            world_size,
            dev,
            stream,
            cublas,
            weights,
            full_attn_map,
            deltanet_map,
            k_caches,
            v_caches,
            k_scales,
            v_scales,
            idx_k_raw_caches,
            idx_k_pool_caches,
            dn_conv_states,
            dn_ssm_states,
            ple_conv_hist,
            mtp_k_cache,
            mtp_v_cache,
            mtp_k_scales,
            mtp_v_scales,
            mtp_idx_k_raw,
            mtp_idx_k_pool,
            mtp_h_cur,
            mtp_h_batch,
            mtp_e_buf,
            mtp_eh_concat,
            mtp_pos_dev,
            verify_snap_dn_conv,
            verify_snap_dn_ssm,
            verify_snap_ple_hist,
            tok_ids_dev: DevBuf::alloc(dev, MAX_BATCH * 4)?,
            pos_dev: DevBuf::alloc(dev, 4)?,
            rope_delta_dev: DevBuf::alloc_zeroed(dev, 4, stream_raw)?,
            mrope_pos_dev: DevBuf::alloc(dev, MAX_BATCH * 3 * 4)?,
            emb_override_dev: DevBuf::alloc(dev, MAX_BATCH * cfg.n_embd * 4)?,
            emb_override_mask_dev: DevBuf::alloc(dev, MAX_BATCH * 4)?,
            res_hc: DevBuf::alloc(dev, MAX_BATCH * hc_dim * 4)?,
            xn: DevBuf::alloc(dev, MAX_BATCH * hc_dim * 4)?,
            hc_lo_inj: DevBuf::alloc(dev, MAX_BATCH * ((cfg.hc_low_rank + cfg.hc_count + 7) & !7) * 4)?,
            hc_lo: DevBuf::alloc(dev, MAX_BATCH * cfg.hc_low_rank * 4)?,
            hc_inj: DevBuf::alloc(dev, MAX_BATCH * cfg.hc_count * 4)?,
            hc_gate: DevBuf::alloc(dev, MAX_BATCH * hc_dim * 4)?,
            cur: DevBuf::alloc(dev, MAX_BATCH * cfg.n_embd * 4)?,
            // 2 * hc_dim covers MTP eh_proj [MAX_BATCH * hc_count, 2 * n_embd] without overflow!
            act_q8_qs: DevBuf::alloc(dev, MAX_BATCH * 2 * hc_dim)?,
            act_q8_ds: DevBuf::alloc(dev, MAX_BATCH * 2 * (hc_dim / 32) * 4)?,
            qkvz: DevBuf::alloc(dev, MAX_BATCH * (conv_dim_loc + val_dim_loc) * 4)?,
            beta_alpha: DevBuf::alloc(dev, MAX_BATCH * 2 * vh_loc * 4)?,
            dn_q: DevBuf::alloc(dev, MAX_BATCH * key_dim_loc * 4)?,
            dn_k: DevBuf::alloc(dev, MAX_BATCH * key_dim_loc * 4)?,
            dn_v: DevBuf::alloc(dev, MAX_BATCH * val_dim_loc * 4)?,
            dn_z: DevBuf::alloc(dev, MAX_BATCH * val_dim_loc * 4)?,
            dn_g: DevBuf::alloc(dev, MAX_BATCH * vh_loc * 4)?,
            dn_beta: DevBuf::alloc(dev, MAX_BATCH * vh_loc * 4)?,
            dn_out: DevBuf::alloc(dev, MAX_BATCH * val_dim_loc * 4)?,
            attn_q_gate: DevBuf::alloc(dev, MAX_BATCH * nh_loc * 2 * cfg.head_dim * 4)?,
            attn_k: DevBuf::alloc(dev, MAX_BATCH * kv_heads_loc * cfg.head_dim * 4)?,
            attn_v: DevBuf::alloc(dev, MAX_BATCH * kv_heads_loc * cfg.head_dim * 4)?,
            attn_q: DevBuf::alloc(dev, MAX_BATCH * nh_loc * cfg.head_dim * 4)?,
            attn_gate: DevBuf::alloc(dev, MAX_BATCH * nh_loc * cfg.head_dim * 4)?,
            attn_out: DevBuf::alloc(dev, MAX_BATCH * nh_loc * cfg.head_dim * 4)?,
            attn_split_buf: DevBuf::alloc(dev, 4 * nh_loc * 16 * (cfg.head_dim + 2) * 4)?,
            idx_q: DevBuf::alloc(dev, MAX_BATCH * cfg.indexer_n_heads * cfg.indexer_head_dim * 4)?,
            idx_k: DevBuf::alloc(dev, MAX_BATCH * cfg.indexer_head_dim * 4)?,
            top_pool_ids: DevBuf::alloc(dev, MAX_BATCH * (cfg.indexer_top_k / 4) * 4)?,
            n_sel_pools: DevBuf::alloc(dev, MAX_BATCH * 4)?,
            qsa_cand_scores: DevBuf::alloc(dev, MAX_BATCH * 2048 * 4)?,
            qsa_cand_ids: DevBuf::alloc(dev, MAX_BATCH * 2048 * 4)?,
            ple_emb: DevBuf::alloc(dev, MAX_BATCH * cfg.n_embd * 4)?,
            ple_key: DevBuf::alloc(dev, MAX_BATCH * hc_dim * 4)?,
            ple_key_n: DevBuf::alloc(dev, MAX_BATCH * hc_dim * 4)?,
            ple_q_n: DevBuf::alloc(dev, MAX_BATCH * hc_dim * 4)?,
            ple_val: DevBuf::alloc(dev, MAX_BATCH * cfg.n_embd * 4)?,
            ple_gated: DevBuf::alloc(dev, MAX_BATCH * hc_dim * 4)?,
            ple_conv_in: DevBuf::alloc(dev, MAX_BATCH * hc_dim * 4)?,
            router_logits: DevBuf::alloc(dev, MAX_BATCH * cfg.n_experts * 4)?,
            topk_ids: DevBuf::alloc(dev, MAX_BATCH * cfg.n_experts_used * 4)?,
            topk_weights: DevBuf::alloc(dev, MAX_BATCH * cfg.n_experts_used * 4)?,
            moe_inter: DevBuf::alloc(dev, MAX_BATCH * cfg.n_experts_used * inter_loc * 4)?,
            moe_inter_q8_qs: DevBuf::alloc(dev, MAX_BATCH * (cfg.n_experts_used + 1) * inter_loc)?,
            moe_inter_q8_ds: DevBuf::alloc(dev, MAX_BATCH * (cfg.n_experts_used + 1) * ((inter_loc + 31) / 32) * 4)?,
            shexp_inter: DevBuf::alloc(dev, MAX_BATCH * sh_loc * 4)?,
            shexp_gate_scalar: DevBuf::alloc(dev, MAX_BATCH * 4)?,
            block_out: DevBuf::alloc(dev, MAX_BATCH * cfg.n_embd * 4)?,
            cpu_moe_dev: DevBuf::alloc(dev, MAX_BATCH * cfg.n_embd * 4)?,
            logits_local: DevBuf::alloc(dev, 8 * vocab_local * 4)?,
            argmax_tmp_vals: DevBuf::alloc(dev, 4 * 1024 * 4)?,
            argmax_tmp_idxs: DevBuf::alloc(dev, 4 * 1024 * 4)?,
            argmax_val: DevBuf::alloc(dev, MAX_BATCH * TOPK_LOGITS * 4)?,
            argmax_idx: DevBuf::alloc(dev, MAX_BATCH * TOPK_LOGITS * 4)?,
            bf16_tmp: DevBuf::alloc(dev, MAX_BATCH * 2 * hc_dim * 2)?,
            w_bf16_scratch,
            moe_exp_offsets: DevBuf::alloc(dev, (cfg.n_experts + 1) * 4)?,
            moe_sorted_tok_slot: DevBuf::alloc(dev, MAX_BATCH * cfg.n_experts_used * 4)?,
            moe_sorted_weights: DevBuf::alloc(dev, MAX_BATCH * cfg.n_experts_used * 4)?,
            moe_worklist: DevBuf::alloc(dev, (2 + cfg.n_experts + (MAX_BATCH * cfg.n_experts_used) / 8 + (MAX_BATCH + 7) / 8) * 4)?,
            p2p_flag: DevBuf::alloc_zeroed(dev, 2 * 1024 * 1024 + 4096, stream_raw)?,
            p2p_seq: DevBuf::alloc_zeroed(dev, 4, stream_raw)?,
            h_tok_ids: PinnedBuf::alloc(MAX_BATCH * 4)?,
            h_pos: PinnedBuf::alloc(4)?,
            h_rope_delta: PinnedBuf::alloc(4)?,
            h_mtp_pos: PinnedBuf::alloc(4)?,
            h_sync_tok_ids: PinnedBuf::alloc(MAX_BATCH * 4)?,
            h_sync_mtp_pos: PinnedBuf::alloc(4)?,
            h_ple_emb: PinnedBuf::alloc(MAX_BATCH * cfg.n_embd * 4)?,
            h_cur: PinnedBuf::alloc(MAX_BATCH * cfg.n_embd * 4)?,
            h_topk_ids: PinnedBuf::alloc(MAX_BATCH * cfg.n_experts_used * 4)?,
            h_topk_weights: PinnedBuf::alloc(MAX_BATCH * cfg.n_experts_used * 4)?,
            h_cpu_moe: PinnedBuf::alloc(MAX_BATCH * cfg.n_embd * 4)?,
            h_argmax_val: PinnedBuf::alloc(MAX_BATCH * TOPK_LOGITS * 4)?,
            h_argmax_idx: PinnedBuf::alloc(MAX_BATCH * TOPK_LOGITS * 4)?,
            h_logits: PinnedBuf::alloc(vocab_local * 4)?,
            kv_stage_max_seq: 0,
            kv_stage_k: None,
            kv_stage_v: None,
            kv_stage_k_scales: None,
            kv_stage_v_scales: None,
            decode_graph: None,
            verify_graphs: [None, None, None, None, None],
            verify_logits_graphs: [None, None, None, None, None],
            mtp_graph: None,
            mtp_chain_graphs: [None, None, None, None],
            mtp_sync_graphs: [None, None, None, None],
            mtp_draft_out_dev: DevBuf::alloc(dev, 16)?,
            h_mtp_draft_out: PinnedBuf::alloc(16)?,
        };
        rt.stream.sync()?;
        if kv_zero_copy {
            let mut free_b = 0usize;
            let mut total_b = 0usize;
            let ok_mem = unsafe {
                q4_cuda_set_device(dev);
                q4_cuda_mem_info(&mut free_b, &mut total_b) == 0
            };
            if ok_mem {
                // Keep >= 1.10 GiB VRAM headroom for WDDM desktop + CUDA Graphs + cuBLAS workspaces
                let headroom = (1.10 * 1024.0 * 1024.0 * 1024.0) as usize;
                let per_tok_bytes = 2 * (kv_heads_loc * cfg.head_dim + kv_heads_loc * 2);
                if free_b > headroom && per_tok_bytes > 0 {
                    let stage_seq = max_seq.min((free_b - headroom) / per_tok_bytes);
                    if stage_seq >= 4096 {
                        let sk_bytes = stage_seq * kv_heads_loc * cfg.head_dim;
                        let ss_bytes = stage_seq * kv_heads_loc * 2;
                        if let (Ok(sk), Ok(sv), Ok(sks), Ok(svs)) = (
                            DevBuf::alloc(dev, sk_bytes),
                            DevBuf::alloc(dev, sk_bytes),
                            DevBuf::alloc(dev, ss_bytes),
                            DevBuf::alloc(dev, ss_bytes),
                        ) {
                            rt.kv_stage_max_seq = stage_seq;
                            rt.kv_stage_k = Some(sk);
                            rt.kv_stage_v = Some(sv);
                            rt.kv_stage_k_scales = Some(sks);
                            rt.kv_stage_v_scales = Some(svs);
                        }
                    }
                }
            }
        }
        Ok(rt)
    }

    fn reset_kv_and_state(&mut self) -> Result<()> {
        unsafe {
            q4_cuda_set_device(self.dev);
            for c in &self.dn_conv_states {
                q4_cuda_memset_async(c.ptr, 0, c.bytes, self.stream.raw);
            }
            for s in &self.dn_ssm_states {
                q4_cuda_memset_async(s.ptr, 0, s.bytes, self.stream.raw);
            }
            q4_cuda_memset_async(self.ple_conv_hist.ptr, 0, self.ple_conv_hist.bytes, self.stream.raw);
            for r in &self.idx_k_raw_caches {
                q4_cuda_memset_async(r.ptr, 0, r.bytes, self.stream.raw);
            }
            if let Some(mr) = &self.mtp_idx_k_raw {
                q4_cuda_memset_async(mr.ptr, 0, mr.bytes, self.stream.raw);
            }
        }
        self.stream.sync()?;
        Ok(())
    }

    /// O(1) VRAM rollback (~30 us) to the recurrent state captured after token `slot` during MTP verify!
    fn restore_verify_slot(&self, slot: usize) {
        unsafe {
            q4_cuda_set_device(self.dev);
            for (dst, snap) in self.dn_conv_states.iter().zip(self.verify_snap_dn_conv.iter()) {
                let src_ptr = (snap.ptr as *const u8).add(slot * dst.bytes) as *const c_void;
                q4_cuda_memcpy_d2d(dst.ptr, src_ptr, dst.bytes, self.stream.raw);
            }
            for (dst, snap) in self.dn_ssm_states.iter().zip(self.verify_snap_dn_ssm.iter()) {
                let src_ptr = (snap.ptr as *const u8).add(slot * dst.bytes) as *const c_void;
                q4_cuda_memcpy_d2d(dst.ptr, src_ptr, dst.bytes, self.stream.raw);
            }
            if let Some(sp) = &self.verify_snap_ple_hist {
                let b = self.ple_conv_hist.bytes;
                let src_ptr = (sp.ptr as *const u8).add(slot * b) as *const c_void;
                q4_cuda_memcpy_d2d(self.ple_conv_hist.ptr, src_ptr, b, self.stream.raw);
            }
        }
    }

    fn select_mtp_h_from_batch(&self, slot: usize, hc_dim: usize) {
        if let (Some(h_cur), Some(h_batch)) = (&self.mtp_h_cur, &self.mtp_h_batch) {
            let row_bytes = hc_dim * 4;
            unsafe {
                q4_cuda_set_device(self.dev);
                let src_ptr = (h_batch.ptr as *const u8).add(slot * row_bytes) as *const c_void;
                q4_cuda_memcpy_d2d(h_cur.ptr, src_ptr, row_bytes, self.stream.raw);
            }
        }
    }

    fn capture_recurrent_state(&self) -> Result<GpuRecurrentState> {
        unsafe { q4_cuda_set_device(self.dev); }
        let mut dn_conv = Vec::with_capacity(self.dn_conv_states.len());
        for b in &self.dn_conv_states {
            let mut v = vec![0u8; b.bytes];
            unsafe {
                q4_cuda_memcpy_d2h(v.as_mut_ptr() as *mut c_void, b.ptr, b.bytes, self.stream.raw);
            }
            dn_conv.push(v);
        }
        let mut dn_ssm = Vec::with_capacity(self.dn_ssm_states.len());
        for b in &self.dn_ssm_states {
            let mut v = vec![0u8; b.bytes];
            unsafe {
                q4_cuda_memcpy_d2h(v.as_mut_ptr() as *mut c_void, b.ptr, b.bytes, self.stream.raw);
            }
            dn_ssm.push(v);
        }
        let mut ple_hist = vec![0u8; self.ple_conv_hist.bytes];
        unsafe {
            q4_cuda_memcpy_d2h(ple_hist.as_mut_ptr() as *mut c_void, self.ple_conv_hist.ptr, self.ple_conv_hist.bytes, self.stream.raw);
        }
        let mut idx_k_raw = Vec::with_capacity(self.idx_k_raw_caches.len());
        for b in &self.idx_k_raw_caches {
            let mut v = vec![0u8; b.bytes];
            unsafe {
                q4_cuda_memcpy_d2h(v.as_mut_ptr() as *mut c_void, b.ptr, b.bytes, self.stream.raw);
            }
            idx_k_raw.push(v);
        }
        let mtp_idx_k_raw = if let Some(b) = &self.mtp_idx_k_raw {
            let mut v = vec![0u8; b.bytes];
            unsafe {
                q4_cuda_memcpy_d2h(v.as_mut_ptr() as *mut c_void, b.ptr, b.bytes, self.stream.raw);
            }
            Some(v)
        } else {
            None
        };
        let mtp_h_cur = if let Some(h) = &self.mtp_h_cur {
            let mut v = vec![0u8; h.bytes];
            unsafe {
                q4_cuda_memcpy_d2h(v.as_mut_ptr() as *mut c_void, h.ptr, h.bytes, self.stream.raw);
            }
            Some(v)
        } else {
            None
        };
        self.stream.sync()?;
        Ok(GpuRecurrentState { dn_conv, dn_ssm, ple_hist, idx_k_raw, mtp_idx_k_raw, mtp_h_cur })
    }

    fn restore_recurrent_state(&self, st: &GpuRecurrentState) -> Result<()> {
        unsafe { q4_cuda_set_device(self.dev); }
        for (dst, src) in self.dn_conv_states.iter().zip(st.dn_conv.iter()) {
            unsafe {
                q4_cuda_memcpy_h2d(dst.ptr, src.as_ptr() as *const c_void, dst.bytes, self.stream.raw);
            }
        }
        for (dst, src) in self.dn_ssm_states.iter().zip(st.dn_ssm.iter()) {
            unsafe {
                q4_cuda_memcpy_h2d(dst.ptr, src.as_ptr() as *const c_void, dst.bytes, self.stream.raw);
            }
        }
        unsafe {
            q4_cuda_memcpy_h2d(self.ple_conv_hist.ptr, st.ple_hist.as_ptr() as *const c_void, self.ple_conv_hist.bytes, self.stream.raw);
        }
        for (dst, src) in self.idx_k_raw_caches.iter().zip(st.idx_k_raw.iter()) {
            unsafe {
                q4_cuda_memcpy_h2d(dst.ptr, src.as_ptr() as *const c_void, dst.bytes, self.stream.raw);
            }
        }
        if let (Some(dst), Some(src)) = (&self.mtp_idx_k_raw, &st.mtp_idx_k_raw) {
            unsafe {
                q4_cuda_memcpy_h2d(dst.ptr, src.as_ptr() as *const c_void, dst.bytes, self.stream.raw);
            }
        }
        if let (Some(dst), Some(src)) = (&self.mtp_h_cur, &st.mtp_h_cur) {
            unsafe {
                q4_cuda_memcpy_h2d(dst.ptr, src.as_ptr() as *const c_void, dst.bytes, self.stream.raw);
            }
        }
        self.stream.sync()?;
        Ok(())
    }

    fn capture_kv_snapshot(&self, cfg: &Qwen4Config, kv_len: usize, mtp_kv_len: usize) -> Result<GpuKvSnapshot> {
        unsafe { q4_cuda_set_device(self.dev); }
        // Ensure any in-flight GPU writes to Zero-Copy pinned host KV buffers are visible on CPU
        if self.k_caches.first().map(|b| b.is_host()).unwrap_or(false) {
            self.stream.sync()?;
        }
        let kv_heads_loc = cfg.n_kv_heads / self.world_size;
        let kv_row_bytes = kv_heads_loc * cfg.head_dim;
        let scale_row_bytes = kv_heads_loc * 2;
        let pool_row_bytes = cfg.indexer_head_dim * 2;
        let pool_len = (kv_len / 4) + 1;
        let mtp_pool_len = (mtp_kv_len / 4) + 1;

        let kv_bytes = kv_len * kv_row_bytes;
        let sc_bytes = kv_len * scale_row_bytes;
        let pool_bytes = pool_len * pool_row_bytes;

        let mut k_slices = Vec::with_capacity(self.k_caches.len());
        let mut v_slices = Vec::with_capacity(self.v_caches.len());
        let mut k_scale_slices = Vec::with_capacity(self.k_scales.len());
        let mut v_scale_slices = Vec::with_capacity(self.v_scales.len());
        let mut idx_pool_slices = Vec::with_capacity(self.idx_k_pool_caches.len());

        for i in 0..self.k_caches.len() {
            let kb = kv_bytes.min(self.k_caches[i].bytes);
            let sb = sc_bytes.min(self.k_scales[i].bytes);
            let pb = pool_bytes.min(self.idx_k_pool_caches[i].bytes);
            let mut k = vec![0u8; kb];
            let mut v = vec![0u8; kb];
            let mut ks = vec![0u8; sb];
            let mut vs = vec![0u8; sb];
            let mut p = vec![0u8; pb];
            unsafe {
                if kb > 0 {
                    self.k_caches[i].copy_to_host_async(k.as_mut_ptr(), kb, self.stream.raw);
                    self.v_caches[i].copy_to_host_async(v.as_mut_ptr(), kb, self.stream.raw);
                }
                if sb > 0 {
                    self.k_scales[i].copy_to_host_async(ks.as_mut_ptr(), sb, self.stream.raw);
                    self.v_scales[i].copy_to_host_async(vs.as_mut_ptr(), sb, self.stream.raw);
                }
                if pb > 0 {
                    q4_cuda_memcpy_d2h(p.as_mut_ptr() as *mut c_void, self.idx_k_pool_caches[i].ptr, pb, self.stream.raw);
                }
            }
            k_slices.push(k);
            v_slices.push(v);
            k_scale_slices.push(ks);
            v_scale_slices.push(vs);
            idx_pool_slices.push(p);
        }

        let (mtp_k, mtp_v, mtp_k_scales, mtp_v_scales, mtp_idx_pool) = if let (Some(mk), Some(mv), Some(mks), Some(mvs), Some(mp)) =
            (&self.mtp_k_cache, &self.mtp_v_cache, &self.mtp_k_scales, &self.mtp_v_scales, &self.mtp_idx_k_pool)
        {
            let mkb = (mtp_kv_len * kv_row_bytes).min(mk.bytes);
            let msb = (mtp_kv_len * scale_row_bytes).min(mks.bytes);
            let mpb = (mtp_pool_len * pool_row_bytes).min(mp.bytes);
            let mut k = vec![0u8; mkb];
            let mut v = vec![0u8; mkb];
            let mut ks = vec![0u8; msb];
            let mut vs = vec![0u8; msb];
            let mut p = vec![0u8; mpb];
            unsafe {
                if mkb > 0 {
                    mk.copy_to_host_async(k.as_mut_ptr(), mkb, self.stream.raw);
                    mv.copy_to_host_async(v.as_mut_ptr(), mkb, self.stream.raw);
                }
                if msb > 0 {
                    mks.copy_to_host_async(ks.as_mut_ptr(), msb, self.stream.raw);
                    mvs.copy_to_host_async(vs.as_mut_ptr(), msb, self.stream.raw);
                }
                if mpb > 0 {
                    q4_cuda_memcpy_d2h(p.as_mut_ptr() as *mut c_void, mp.ptr, mpb, self.stream.raw);
                }
            }
            (Some(k), Some(v), Some(ks), Some(vs), Some(p))
        } else {
            (None, None, None, None, None)
        };

        self.stream.sync()?;
        Ok(GpuKvSnapshot {
            kv_len,
            pool_len,
            mtp_kv_len,
            mtp_pool_len,
            k_slices,
            v_slices,
            k_scale_slices,
            v_scale_slices,
            idx_pool_slices,
            mtp_k,
            mtp_v,
            mtp_k_scales,
            mtp_v_scales,
            mtp_idx_pool,
        })
    }

    fn restore_kv_snapshot(&self, cfg: &Qwen4Config, snap: &GpuKvSnapshot, target_pos: usize, target_mtp_pos: usize) -> Result<()> {
        unsafe { q4_cuda_set_device(self.dev); }
        if self.k_caches.first().map(|b| b.is_host()).unwrap_or(false) {
            self.stream.sync()?;
        }
        let kv_heads_loc = cfg.n_kv_heads / self.world_size;
        let kv_row_bytes = kv_heads_loc * cfg.head_dim;
        let scale_row_bytes = kv_heads_loc * 2;
        let pool_row_bytes = cfg.indexer_head_dim * 2;
        let use_kv = target_pos.min(snap.kv_len);
        let use_pool = ((use_kv / 4) + 1).min(snap.pool_len);
        let use_mtp_kv = target_mtp_pos.min(snap.mtp_kv_len);
        let use_mtp_pool = ((use_mtp_kv / 4) + 1).min(snap.mtp_pool_len);

        let kv_bytes = use_kv * kv_row_bytes;
        let sc_bytes = use_kv * scale_row_bytes;
        let pool_bytes = use_pool * pool_row_bytes;

        for i in 0..self.k_caches.len() {
            let kb = kv_bytes.min(snap.k_slices[i].len());
            let sb = sc_bytes.min(snap.k_scale_slices[i].len());
            let pb = pool_bytes.min(snap.idx_pool_slices[i].len());
            unsafe {
                if kb > 0 {
                    self.k_caches[i].copy_from_host_async(snap.k_slices[i].as_ptr(), kb, self.stream.raw);
                    self.v_caches[i].copy_from_host_async(snap.v_slices[i].as_ptr(), kb, self.stream.raw);
                }
                if sb > 0 {
                    self.k_scales[i].copy_from_host_async(snap.k_scale_slices[i].as_ptr(), sb, self.stream.raw);
                    self.v_scales[i].copy_from_host_async(snap.v_scale_slices[i].as_ptr(), sb, self.stream.raw);
                }
                if pb > 0 {
                    q4_cuda_memcpy_h2d(self.idx_k_pool_caches[i].ptr, snap.idx_pool_slices[i].as_ptr() as *const c_void, pb, self.stream.raw);
                }
            }
        }

        if let (Some(mk), Some(mv), Some(mks), Some(mvs), Some(mp), Some(sk), Some(sv), Some(sks), Some(svs), Some(sp)) = (
            &self.mtp_k_cache, &self.mtp_v_cache, &self.mtp_k_scales, &self.mtp_v_scales, &self.mtp_idx_k_pool,
            &snap.mtp_k, &snap.mtp_v, &snap.mtp_k_scales, &snap.mtp_v_scales, &snap.mtp_idx_pool,
        ) {
            let mkb = (use_mtp_kv * kv_row_bytes).min(sk.len());
            let msb = (use_mtp_kv * scale_row_bytes).min(sks.len());
            let mpb = (use_mtp_pool * pool_row_bytes).min(sp.len());
            unsafe {
                if mkb > 0 {
                    mk.copy_from_host_async(sk.as_ptr(), mkb, self.stream.raw);
                    mv.copy_from_host_async(sv.as_ptr(), mkb, self.stream.raw);
                }
                if msb > 0 {
                    mks.copy_from_host_async(sks.as_ptr(), msb, self.stream.raw);
                    mvs.copy_from_host_async(svs.as_ptr(), msb, self.stream.raw);
                }
                if mpb > 0 {
                    q4_cuda_memcpy_h2d(mp.ptr, sp.as_ptr() as *const c_void, mpb, self.stream.raw);
                }
            }
        }

        self.stream.sync()?;
        Ok(())
    }

    #[inline]
    fn can_use_tc_prefill(&self, n_tokens: usize, n_rows: usize, k_cols: usize) -> bool {
        n_tokens >= 32
            && n_rows >= 256
            && self
                .w_bf16_scratch
                .as_ref()
                .map(|b| n_rows.saturating_mul(k_cols).saturating_mul(2) <= b.bytes)
                .unwrap_or(false)
    }

    #[inline]
    fn matmul(&self, mat: &GpuMatrix, x_f32: *const f32, y_f32: *mut f32, scale: f32, n_tokens: usize, x_already_q8: bool) {
        let s = self.stream.raw;
        match mat {
            GpuMatrix::Q8Soa { qs, ds, n_rows, k_cols } => unsafe {
                if self.can_use_tc_prefill(n_tokens, *n_rows, *k_cols) {
                    let w_scr = self.w_bf16_scratch.as_ref().unwrap();
                    q4_dequant_q8_0_to_bf16(qs.as_i8(), ds.as_u16(), w_scr.as_u16_mut(), *n_rows as i64, *k_cols as i64, s);
                    q4_gemm_bf16_cublas(
                        self.cublas.raw, w_scr.as_u16(), x_f32, self.bf16_tmp.as_u16_mut(),
                        y_f32, scale, *n_rows as i32, *k_cols as i32, n_tokens as i32, s,
                    );
                } else {
                    if !x_already_q8 {
                        q4_quantize_f32_to_q8_1(x_f32, self.act_q8_qs.as_i8_mut(), self.act_q8_ds.as_f32_mut(), n_tokens as i32, *k_cols as i32, s);
                    }
                    q4_gemv_q8_0(
                        qs.as_i8(), ds.as_u16(),
                        self.act_q8_qs.as_i8(), self.act_q8_ds.as_f32(),
                        y_f32, *n_rows as i32, *k_cols as i32, n_tokens as i32, s,
                    );
                }
            },
            GpuMatrix::NvFp4 { qs, scales, tensor_scale, n_rows, k_cols } => unsafe {
                if self.can_use_tc_prefill(n_tokens, *n_rows, *k_cols) {
                    let w_scr = self.w_bf16_scratch.as_ref().unwrap();
                    q4_dequant_nvfp4_to_bf16(
                        qs.ptr as *const u8, scales.ptr as *const u8, *tensor_scale,
                        w_scr.as_u16_mut(), *n_rows as i64, *k_cols as i64, s,
                    );
                    q4_gemm_bf16_cublas(
                        self.cublas.raw, w_scr.as_u16(), x_f32, self.bf16_tmp.as_u16_mut(),
                        y_f32, scale, *n_rows as i32, *k_cols as i32, n_tokens as i32, s,
                    );
                } else {
                    if !x_already_q8 {
                        q4_quantize_f32_to_q8_1(x_f32, self.act_q8_qs.as_i8_mut(), self.act_q8_ds.as_f32_mut(), n_tokens as i32, *k_cols as i32, s);
                    }
                    q4_gemv_nvfp4(
                        qs.ptr as *const u8, scales.ptr as *const u8, *tensor_scale,
                        self.act_q8_qs.as_i8(), self.act_q8_ds.as_f32(),
                        y_f32, scale, *n_rows as i32, *k_cols as i32, n_tokens as i32, s,
                    );
                }
            },
            GpuMatrix::Bf16 { data, n_rows, k_cols } => unsafe {
                if n_tokens >= 32 && *n_rows >= 128 {
                    q4_gemm_bf16_cublas(
                        self.cublas.raw, data.as_u16(), x_f32, self.bf16_tmp.as_u16_mut(),
                        y_f32, scale, *n_rows as i32, *k_cols as i32, n_tokens as i32, s,
                    );
                } else {
                    q4_gemv_bf16(
                        data.as_u16(), x_f32, y_f32, scale,
                        *n_rows as i32, *k_cols as i32, n_tokens as i32, s,
                    );
                }
            },
            GpuMatrix::Q4K { data, n_rows, k_cols } => unsafe {
                if !x_already_q8 {
                    q4_quantize_f32_to_q8_1(x_f32, self.act_q8_qs.as_i8_mut(), self.act_q8_ds.as_f32_mut(), n_tokens as i32, *k_cols as i32, s);
                }
                q4_gemv_q4_k(
                    data.ptr as *const u8,
                    self.act_q8_qs.as_i8(), self.act_q8_ds.as_f32(),
                    y_f32, scale, *n_rows as i32, *k_cols as i32, n_tokens as i32, s,
                );
            },
            GpuMatrix::Q5K { data, n_rows, k_cols } => unsafe {
                if !x_already_q8 {
                    q4_quantize_f32_to_q8_1(x_f32, self.act_q8_qs.as_i8_mut(), self.act_q8_ds.as_f32_mut(), n_tokens as i32, *k_cols as i32, s);
                }
                q4_gemv_q5_k(
                    data.ptr as *const u8,
                    self.act_q8_qs.as_i8(), self.act_q8_ds.as_f32(),
                    y_f32, scale, *n_rows as i32, *k_cols as i32, n_tokens as i32, s,
                );
            },
            GpuMatrix::Q6KSoa { ql, qh, scales, d, n_rows, k_cols } => unsafe {
                if !x_already_q8 {
                    q4_quantize_f32_to_q8_1(x_f32, self.act_q8_qs.as_i8_mut(), self.act_q8_ds.as_f32_mut(), n_tokens as i32, *k_cols as i32, s);
                }
                q4_gemv_q6_k(
                    ql.ptr as *const u8, qh.ptr as *const u8, scales.as_i8(), d.as_u16(),
                    self.act_q8_qs.as_i8(), self.act_q8_ds.as_f32(),
                    y_f32, scale, *n_rows as i32, *k_cols as i32, n_tokens as i32, s,
                );
            },
            GpuMatrix::Iq4Nl { .. } => {
                unreachable!("IQ4_NL is only used for token embeddings");
            },
            GpuMatrix::F32 { data, n_rows, k_cols } => unsafe {
                q4_gemv_f32(data.as_f32(), x_f32, y_f32, *n_rows as i32, *k_cols as i32, n_tokens as i32, s);
            },
        }
    }

    fn run_hc_mix(&self, hc_w: &HcWeights, is_head: bool, emit_q8: bool, cfg: &Qwen4Config, n_tokens: usize) -> bool {
        self.run_hc_mix_inner(hc_w, is_head, emit_q8, HcPreCombine::None, cfg, n_tokens)
    }

    fn run_hc_mix_inner(
        &self,
        hc_w: &HcWeights,
        is_head: bool,
        emit_q8: bool,
        pre_combine: HcPreCombine<'_>,
        cfg: &Qwen4Config,
        n_tokens: usize,
    ) -> bool {
        let s = self.stream.raw;
        let hc_scale = 1.0f32 / (cfg.hc_count as f32);
        let hc_dim = cfg.hc_count * cfg.n_embd;
        let use_tc_hc = n_tokens >= 64 && self.w_bf16_scratch.is_some();
        let use_q8_down = !use_tc_hc && matches!(hc_w.down_inject, GpuMatrix::Q8Soa { .. }) && hc_dim == 8192 && cfg.n_embd == 2048;
        unsafe {
            let (xn_qs, xn_ds) = if use_q8_down {
                (self.act_q8_qs.as_i8_mut(), self.act_q8_ds.as_f32_mut())
            } else {
                (std::ptr::null_mut(), std::ptr::null_mut())
            };
            match pre_combine {
                HcPreCombine::P2p(p) => {
                    q4_p2p_allreduce_hc_combine_rms_norm(
                        self.block_out.as_f32_mut(), self.res_hc.as_f32_mut(), self.hc_inj.as_f32(),
                        hc_w.norm.as_f32(), self.xn.as_f32_mut(),
                        xn_qs, xn_ds,
                        self.p2p_flag.as_u32_mut(), p.flag, self.p2p_seq.as_u32_mut(),
                        cfg.n_embd as i32, cfg.hc_count as i32, n_tokens as i32, cfg.rms_eps, s,
                    );
                }
                HcPreCombine::Local => {
                    q4_hc_combine_and_rms_norm(
                        self.res_hc.as_f32_mut(), self.block_out.as_f32(), self.hc_inj.as_f32(),
                        hc_w.norm.as_f32(), self.xn.as_f32_mut(),
                        xn_qs, xn_ds,
                        cfg.n_embd as i32, cfg.hc_count as i32, n_tokens as i32, cfg.rms_eps, s,
                    );
                }
                HcPreCombine::None => {
                    q4_hc_grouped_rms_norm(
                        self.res_hc.as_f32(), hc_w.norm.as_f32(), self.xn.as_f32_mut(),
                        xn_qs, xn_ds,
                        cfg.n_embd as i32, cfg.hc_count as i32, n_tokens as i32, cfg.rms_eps, s,
                    );
                }
            }
            let inj_ptr = if is_head { std::ptr::null_mut() } else { self.hc_inj.as_f32_mut() };
            match &hc_w.down_inject {
                GpuMatrix::Q8Soa { qs, ds, .. } if use_q8_down => {
                    q4_hc_down_split_silu_q8_0(
                        qs.as_i8(), ds.as_u16(),
                        self.act_q8_qs.as_i8(), self.act_q8_ds.as_f32(),
                        self.hc_lo.as_f32_mut(), inj_ptr,
                        hc_scale, cfg.hc_low_rank as i32, cfg.hc_count as i32,
                        n_tokens as i32, s,
                    );
                }
                GpuMatrix::Bf16 { data, .. } if n_tokens < 8 && hc_dim % 1024 == 0 => {
                    q4_hc_down_split_silu_bf16(
                        data.as_u16(), self.xn.as_f32(), self.hc_lo.as_f32_mut(), inj_ptr,
                        hc_scale, cfg.hc_low_rank as i32, cfg.hc_count as i32, hc_dim as i32,
                        n_tokens as i32, s,
                    );
                }
                _ => {
                    if is_head {
                        self.matmul(&hc_w.down_inject, self.xn.as_f32(), self.hc_lo.as_f32_mut(), hc_scale, n_tokens, false);
                        q4_silu_inplace(self.hc_lo.as_f32_mut(), (n_tokens * cfg.hc_low_rank) as i64, s);
                    } else if let GpuMatrix::Q8Soa { qs, ds, n_rows, k_cols } = &hc_w.down_inject {
                        let m_pad = (*n_rows + 7) & !7;
                        if use_tc_hc && self.w_bf16_scratch.as_ref().map(|b| m_pad * *k_cols * 2 <= b.bytes).unwrap_or(false) {
                            let w_scr = self.w_bf16_scratch.as_ref().unwrap();
                            q4_dequant_q8_0_to_bf16(qs.as_i8(), ds.as_u16(), w_scr.as_u16_mut(), *n_rows as i64, *k_cols as i64, s);
                            q4_gemm_bf16_cublas(
                                self.cublas.raw, w_scr.as_u16(), self.xn.as_f32(), self.bf16_tmp.as_u16_mut(),
                                self.hc_lo_inj.as_f32_mut(), hc_scale, m_pad as i32, *k_cols as i32, n_tokens as i32, s,
                            );
                            q4_hc_split_silu_inject_strided(
                                self.hc_lo_inj.as_f32(), self.hc_lo.as_f32_mut(), self.hc_inj.as_f32_mut(),
                                cfg.hc_low_rank as i32, cfg.hc_count as i32, m_pad as i32, n_tokens as i32, s,
                            );
                        } else {
                            self.matmul(&hc_w.down_inject, self.xn.as_f32(), self.hc_lo_inj.as_f32_mut(), hc_scale, n_tokens, false);
                            q4_hc_split_silu_inject(
                                self.hc_lo_inj.as_f32(), self.hc_lo.as_f32_mut(), self.hc_inj.as_f32_mut(),
                                cfg.hc_low_rank as i32, cfg.hc_count as i32, n_tokens as i32, s,
                            );
                        }
                    } else {
                        self.matmul(&hc_w.down_inject, self.xn.as_f32(), self.hc_lo_inj.as_f32_mut(), hc_scale, n_tokens, false);
                        q4_hc_split_silu_inject(
                            self.hc_lo_inj.as_f32(), self.hc_lo.as_f32_mut(), self.hc_inj.as_f32_mut(),
                            cfg.hc_low_rank as i32, cfg.hc_count as i32, n_tokens as i32, s,
                        );
                    }
                }
            }
            match &hc_w.up {
                GpuMatrix::Q8Soa { qs, ds, .. } if !use_tc_hc && cfg.hc_count == 4 && cfg.hc_low_rank == 256 && cfg.n_embd % 32 == 0 => {
                    let (oq, od) = if emit_q8 {
                        (self.act_q8_qs.as_i8_mut(), self.act_q8_ds.as_f32_mut())
                    } else {
                        (std::ptr::null_mut(), std::ptr::null_mut())
                    };
                    q4_hc_up_pre_gated_mean_q8_0_q8(
                        qs.as_i8(), ds.as_u16(),
                        self.hc_lo.as_f32(), self.xn.as_f32(), self.cur.as_f32_mut(),
                        oq, od,
                        cfg.n_embd as i32, n_tokens as i32, s,
                    );
                    emit_q8
                }
                GpuMatrix::Q6KSoa { ql, qh, scales, d, .. } if cfg.hc_count == 4 && cfg.hc_low_rank == 256 && cfg.n_embd % 32 == 0 => {
                    let (oq, od) = if emit_q8 {
                        (self.act_q8_qs.as_i8_mut(), self.act_q8_ds.as_f32_mut())
                    } else {
                        (std::ptr::null_mut(), std::ptr::null_mut())
                    };
                    q4_hc_up_pre_gated_mean_q6_k_q8(
                        ql.ptr as *const u8, qh.ptr as *const u8, scales.as_i8(), d.as_u16(),
                        self.hc_lo.as_f32(), self.xn.as_f32(), self.cur.as_f32_mut(),
                        oq, od,
                        cfg.n_embd as i32, n_tokens as i32, s,
                    );
                    emit_q8
                }
                GpuMatrix::Bf16 { data, .. } if n_tokens < 8 && cfg.hc_low_rank == 256 => {
                    q4_hc_up_pre_gated_mean_bf16(
                        data.as_u16(), self.hc_lo.as_f32(), self.xn.as_f32(), self.cur.as_f32_mut(),
                        cfg.n_embd as i32, cfg.hc_count as i32, cfg.hc_low_rank as i32,
                        n_tokens as i32, s,
                    );
                    false
                }
                _ => {
                    self.matmul(&hc_w.up, self.hc_lo.as_f32(), self.hc_gate.as_f32_mut(), 1.0f32, n_tokens, false);
                    if emit_q8 && cfg.n_embd % 32 == 0 {
                        q4_hc_pre_gated_mean_q8(
                            self.xn.as_f32(), self.hc_gate.as_f32(), self.cur.as_f32_mut(),
                            self.act_q8_qs.as_i8_mut(), self.act_q8_ds.as_f32_mut(),
                            cfg.n_embd as i32, cfg.hc_count as i32, n_tokens as i32, s,
                        );
                        true
                    } else {
                        q4_hc_pre_gated_mean(
                            self.xn.as_f32(), self.hc_gate.as_f32(), self.cur.as_f32_mut(),
                            cfg.n_embd as i32, cfg.hc_count as i32, n_tokens as i32, s,
                        );
                        false
                    }
                }
            }
        }
    }

    fn run_full_attn_block(
        &self,
        fa: &FullAttnLayerWeights,
        k_cache: &DevBuf,
        v_cache: &DevBuf,
        k_scales: &DevBuf,
        v_scales: &DevBuf,
        idx_k_raw: &DevBuf,
        idx_k_pool: &DevBuf,
        pos_dev: &DevBuf,
        cfg: &Qwen4Config,
        n_tokens: usize,
        compress_ratio: usize,
        cur_already_q8: bool,
        use_mrope: bool,
        host_pos_opt: Option<usize>,
        kv_only: bool,
    ) {
        let s = self.stream.raw;
        let nh_loc = cfg.n_heads / self.world_size;
        let nkvh_loc = cfg.n_kv_heads / self.world_size;

        // Indexer projections (BF16; safe even if quantized since input is self.cur)
        self.matmul(&fa.idx_q_proj, self.cur.as_f32(), self.idx_q.as_f32_mut(), 1.0, n_tokens, cur_already_q8);
        self.matmul(&fa.idx_k_proj, self.cur.as_f32(), self.idx_k.as_f32_mut(), 1.0, n_tokens, cur_already_q8);
        unsafe {
            if compress_ratio > 0 {
                q4_qsa_indexer_update_and_select(
                    self.idx_q.as_f32_mut(), self.idx_k.as_f32(),
                    fa.idx_q_norm.as_f32(), fa.idx_k_norm.as_f32(),
                    idx_k_raw.as_f32_mut(), idx_k_pool.as_u16_mut(),
                    self.top_pool_ids.as_i32_mut(), self.n_sel_pools.as_i32_mut(),
                    self.qsa_cand_scores.as_f32_mut(), self.qsa_cand_ids.as_i32_mut(),
                    pos_dev.as_i32(),
                    cfg.indexer_n_heads as i32, cfg.indexer_head_dim as i32,
                    cfg.rope_dim as i32, cfg.rope_theta, cfg.rms_eps,
                    compress_ratio as i32, cfg.indexer_top_k as i32,
                    n_tokens as i32, s,
                );
            }
        }

        // Quantize cur ONCE if Q/K/V are quantized and NOT taking the Tensor Core prefill path
        let use_tc_qkv = n_tokens >= 32 && self.w_bf16_scratch.is_some();
        let q8_qkv = !use_tc_qkv && fa.wq.uses_q8_act();
        if q8_qkv && !cur_already_q8 {
            unsafe {
                q4_quantize_f32_to_q8_1(
                    self.cur.as_f32(), self.act_q8_qs.as_i8_mut(), self.act_q8_ds.as_f32_mut(),
                    n_tokens as i32, cfg.n_embd as i32, s,
                );
            }
        }
        self.matmul(&fa.wq, self.cur.as_f32(), self.attn_q_gate.as_f32_mut(), 1.0, n_tokens, q8_qkv);
        self.matmul(&fa.wk, self.cur.as_f32(), self.attn_k.as_f32_mut(), 1.0, n_tokens, q8_qkv);
        self.matmul(&fa.wv, self.cur.as_f32(), self.attn_v.as_f32_mut(), 1.0, n_tokens, q8_qkv);

        unsafe {
            q4_attn_qk_norm_rope_kv_store(
                self.attn_q_gate.as_f32(), self.attn_k.as_f32(), self.attn_v.as_f32(),
                fa.q_norm.as_f32(), fa.k_norm.as_f32(),
                self.attn_q.as_f32_mut(), self.attn_gate.as_f32_mut(),
                k_cache.as_i8_mut(), v_cache.as_i8_mut(),
                k_scales.as_u16_mut(), v_scales.as_u16_mut(),
                pos_dev.as_i32(),
                if use_mrope { self.mrope_pos_dev.as_i32() } else { std::ptr::null() },
                self.rope_delta_dev.as_i32(),
                nh_loc as i32, nkvh_loc as i32, cfg.head_dim as i32,
                cfg.rope_dim as i32, cfg.rope_theta, cfg.rms_eps, n_tokens as i32, s,
            );
            if kv_only {
                return;
            }
            let pool_ptr = if compress_ratio > 0 { self.top_pool_ids.as_i32() } else { std::ptr::null() };
            let q8_wo = !use_tc_qkv && fa.wo.uses_q8_act();
            let (wo_qs, wo_ds) = if q8_wo {
                (self.act_q8_qs.as_i8_mut(), self.act_q8_ds.as_f32_mut())
            } else {
                (std::ptr::null_mut(), std::ptr::null_mut())
            };

            // For Zero-Copy DDR5 KV prefill (n_tokens > 4), DMA-stage this layer's active KV slice [0..end_pos]
            // once into the shared 1-layer VRAM staging buffer so FlashAttention runs at 1008 GB/s GDDR6X!
            let (attn_k_ptr, attn_v_ptr, attn_ks_ptr, attn_vs_ptr) = if n_tokens > 4
                && k_cache.is_host()
                && host_pos_opt.map(|p0| p0 + n_tokens <= self.kv_stage_max_seq).unwrap_or(false)
            {
                if let (Some(sk), Some(sv), Some(sks), Some(svs)) = (
                    &self.kv_stage_k, &self.kv_stage_v, &self.kv_stage_k_scales, &self.kv_stage_v_scales,
                ) {
                    let end_pos = host_pos_opt.unwrap() + n_tokens;
                    let copy_kv_bytes = end_pos * nkvh_loc * cfg.head_dim;
                    let copy_sc_bytes = end_pos * nkvh_loc * 2;
                    q4_cuda_memcpy_h2d(sk.ptr, k_cache.ptr, copy_kv_bytes, s);
                    q4_cuda_memcpy_h2d(sv.ptr, v_cache.ptr, copy_kv_bytes, s);
                    q4_cuda_memcpy_h2d(sks.ptr, k_scales.ptr, copy_sc_bytes, s);
                    q4_cuda_memcpy_h2d(svs.ptr, v_scales.ptr, copy_sc_bytes, s);
                    (sk.as_i8(), sv.as_i8(), sks.as_u16(), svs.as_u16())
                } else {
                    (k_cache.as_i8(), v_cache.as_i8(), k_scales.as_u16(), v_scales.as_u16())
                }
            } else {
                (k_cache.as_i8(), v_cache.as_i8(), k_scales.as_u16(), v_scales.as_u16())
            };

            q4_gqa_attention_and_gate_q8(
                self.attn_q.as_f32(), self.attn_gate.as_f32(),
                attn_k_ptr, attn_v_ptr,
                attn_ks_ptr, attn_vs_ptr,
                pool_ptr, pos_dev.as_i32(),
                self.attn_out.as_f32_mut(),
                wo_qs, wo_ds,
                self.attn_split_buf.as_f32_mut(),
                nh_loc as i32, nkvh_loc as i32, cfg.head_dim as i32,
                compress_ratio.max(4) as i32, cfg.indexer_top_k as i32,
                n_tokens as i32, s,
            );
        }
        let q8_wo = !use_tc_qkv && fa.wo.uses_q8_act();
        self.matmul(&fa.wo, self.attn_out.as_f32(), self.block_out.as_f32_mut(), 1.0, n_tokens, q8_wo);
    }

    fn run_moe_router(&self, moe: &MoeWeights, cfg: &Qwen4Config, n_tokens: usize) {
        let s = self.stream.raw;
        // For prefill batches (n_tokens >= 64), use Tensor Core BF16 cuBLAS GEMM (deterministic on symmetric GPUs, ~6x faster!)
        match &moe.router {
            GpuMatrix::Bf16 { data, n_rows, k_cols } => unsafe {
                if n_tokens >= 64 {
                    q4_gemm_bf16_cublas(
                        self.cublas.raw, data.as_u16(), self.cur.as_f32(), self.bf16_tmp.as_u16_mut(),
                        self.router_logits.as_f32_mut(), 1.0,
                        *n_rows as i32, *k_cols as i32, n_tokens as i32, s,
                    );
                } else {
                    q4_gemv_bf16(
                        data.as_u16(), self.cur.as_f32(), self.router_logits.as_f32_mut(), 1.0,
                        *n_rows as i32, *k_cols as i32, n_tokens as i32, s,
                    );
                }
            },
            other => {
                self.matmul(other, self.cur.as_f32(), self.router_logits.as_f32_mut(), 1.0, n_tokens, false);
            }
        }
        unsafe {
            q4_moe_router_topk_and_shexp_gate(
                self.router_logits.as_f32(), self.cur.as_f32(), moe.shexp_gate_inp_f32.as_f32(),
                self.topk_ids.as_i32_mut(), self.topk_weights.as_f32_mut(), self.shexp_gate_scalar.as_f32_mut(),
                cfg.n_experts as i32, cfg.n_experts_used as i32, cfg.n_embd as i32, n_tokens as i32, s,
            );
        }
    }

    fn run_moe_gpu_only(&self, moe: &MoeWeights, cfg: &Qwen4Config, n_tokens: usize, cur_already_q8: bool) {
        let s = self.stream.raw;
        let inter_loc = cfg.moe_inter / self.world_size;
        let sh_loc = cfg.shexp_inter / self.world_size;
        unsafe {
            let need_cur_q8 = !matches!(moe.gate_exps, GpuExpertMatrix::Bf16 { .. })
                || !matches!(moe.shexp_gate, GpuMatrix::Bf16 { .. });
            if need_cur_q8 && !cur_already_q8 {
                q4_quantize_f32_to_q8_1(
                    self.cur.as_f32(), self.act_q8_qs.as_i8_mut(), self.act_q8_ds.as_f32_mut(),
                    n_tokens as i32, cfg.n_embd as i32, s,
                );
            }

            // Fast fused 9-slot NVFP4 path: routed (0..7) + shared expert (slot 8) + fused Q8_1 inter in ONLY 2 kernels!
            let fused_nvfp4_9slot = inter_loc == sh_loc
                && inter_loc % 32 == 0
                && matches!(moe.gate_exps, GpuExpertMatrix::NvFp4 { .. })
                && matches!(moe.shexp_gate, GpuMatrix::NvFp4 { .. })
                && matches!(moe.shexp_up, GpuMatrix::NvFp4 { .. })
                && matches!(moe.shexp_down, GpuMatrix::NvFp4 { .. });

            if fused_nvfp4_9slot {
                if let (
                    GpuExpertMatrix::NvFp4 { qs: gq, scales: gs, tensor_scales: gts, .. },
                    GpuExpertMatrix::NvFp4 { qs: uq, scales: us, tensor_scales: uts, .. },
                    GpuExpertMatrix::NvFp4 { qs: dq, scales: ds, tensor_scales: dts, .. },
                    GpuMatrix::NvFp4 { qs: sgq, scales: sgs, tensor_scale: sgts, .. },
                    GpuMatrix::NvFp4 { qs: suq, scales: sus, tensor_scale: suts, .. },
                    GpuMatrix::NvFp4 { qs: sdq, scales: sds, tensor_scale: sdts, .. },
                ) = (
                    &moe.gate_exps, &moe.up_exps, &moe.down_exps,
                    &moe.shexp_gate, &moe.shexp_up, &moe.shexp_down,
                ) {
                    // Phase 4 Prefill Fast Path (n_tokens >= 8):
                    //   Zero cuBLAS / zero dequant / zero memset — ONLY 4 native NVFP4 kernels!
                    //   1) GPU counting-sort + TILE=8 worklist (routed + shared expert) (~3 us)
                    //   2) Worklist + SMEM + 2x-occupancy 9-slot Gate+Up+SwiGLU+Q8_1
                    //   3) Shared-Expert Down + Gate-Scale direct write (initializes block_out, zero atomics!)
                    //   4) Routed-Expert Down + Weighted atomicAdd (loads each active expert's weights LITERALLY ONCE!)
                    if n_tokens >= 8 && cfg.n_experts <= 256 {
                        let n_slots = (cfg.n_experts_used + 1) as i32;
                        q4_moe_group_tokens_by_expert(
                            self.topk_ids.as_i32(), self.topk_weights.as_f32(),
                            self.moe_exp_offsets.as_i32_mut(), self.moe_sorted_tok_slot.as_i32_mut(), self.moe_sorted_weights.as_f32_mut(),
                            self.moe_worklist.as_i32_mut(),
                            moe.gpu_expert_limit as i32, cfg.n_experts as i32, cfg.n_experts_used as i32, n_tokens as i32, 1, s,
                        );
                        q4_moe_gate_up_swiglu_nvfp4_grouped(
                            gq.ptr as *const u8, gs.ptr as *const u8, gts.as_f32(),
                            uq.ptr as *const u8, us.ptr as *const u8, uts.as_f32(),
                            sgq.ptr as *const u8, sgs.ptr as *const u8, *sgts,
                            suq.ptr as *const u8, sus.ptr as *const u8, *suts,
                            self.act_q8_qs.as_i8(), self.act_q8_ds.as_f32(),
                            self.moe_worklist.as_i32(), self.moe_sorted_tok_slot.as_i32(),
                            self.moe_inter_q8_qs.as_i8_mut(), self.moe_inter_q8_ds.as_f32_mut(),
                            moe.gpu_expert_limit as i32, cfg.n_embd as i32, inter_loc as i32,
                            cfg.n_experts_used as i32, n_tokens as i32, s,
                        );
                        q4_shexp_down_nvfp4_q8_grouped(
                            sdq.ptr as *const u8, sds.ptr as *const u8, *sdts,
                            self.shexp_gate_scalar.as_f32(),
                            self.moe_inter_q8_qs.as_i8(), self.moe_inter_q8_ds.as_f32(),
                            self.block_out.as_f32_mut(),
                            cfg.n_embd as i32, inter_loc as i32, cfg.n_experts_used as i32, n_slots, n_tokens as i32, s,
                        );
                        q4_moe_down_nvfp4_grouped_add(
                            dq.ptr as *const u8, ds.ptr as *const u8, dts.as_f32(),
                            self.moe_inter_q8_qs.as_i8(), self.moe_inter_q8_ds.as_f32(),
                            self.moe_worklist.as_i32(), self.moe_sorted_tok_slot.as_i32(), self.moe_sorted_weights.as_f32(),
                            self.block_out.as_f32_mut(),
                            moe.gpu_expert_limit as i32, cfg.n_embd as i32, inter_loc as i32,
                            cfg.n_experts_used as i32, n_slots, n_tokens as i32, s,
                        );
                        return;
                    }

                    q4_moe_gate_up_swiglu_nvfp4_q8(
                        gq.ptr as *const u8, gs.ptr as *const u8, gts.as_f32(),
                        uq.ptr as *const u8, us.ptr as *const u8, uts.as_f32(),
                        sgq.ptr as *const u8, sgs.ptr as *const u8, *sgts,
                        suq.ptr as *const u8, sus.ptr as *const u8, *suts,
                        self.act_q8_qs.as_i8(), self.act_q8_ds.as_f32(),
                        self.topk_ids.as_i32(),
                        self.moe_inter_q8_qs.as_i8_mut(), self.moe_inter_q8_ds.as_f32_mut(),
                        moe.gpu_expert_limit as i32, cfg.n_embd as i32, inter_loc as i32,
                        cfg.n_experts_used as i32, n_tokens as i32, s,
                    );
                    q4_moe_down_weighted_sum_nvfp4(
                        dq.ptr as *const u8, ds.ptr as *const u8, dts.as_f32(),
                        sdq.ptr as *const u8, sds.ptr as *const u8, *sdts,
                        self.shexp_gate_scalar.as_f32(),
                        self.moe_inter_q8_qs.as_i8(), self.moe_inter_q8_ds.as_f32(),
                        self.topk_ids.as_i32(), self.topk_weights.as_f32(),
                        self.block_out.as_f32_mut(),
                        moe.gpu_expert_limit as i32, cfg.n_embd as i32, inter_loc as i32,
                        cfg.n_experts_used as i32, n_tokens as i32, s,
                    );
                    return;
                }
            }

            // Grouped NVFP4 routed MoE + BF16 Tensor-Core shared expert prefill fast path (n_tokens >= 8)!
            // Used by MoE-from-BF16.nvfp4: keeps shared expert in exact BF16 while loading each active routed
            // NVFP4 expert ONCE per TILE=8 tokens (~3x faster MoE prefill, zero quality loss!).
            if n_tokens >= 8 && cfg.n_experts <= 256 && inter_loc % 32 == 0 {
                if let (
                    GpuExpertMatrix::NvFp4 { qs: gq, scales: gs, tensor_scales: gts },
                    GpuExpertMatrix::NvFp4 { qs: uq, scales: us, tensor_scales: uts },
                    GpuExpertMatrix::NvFp4 { qs: dq, scales: ds, tensor_scales: dts },
                    GpuMatrix::Bf16 { data: sgd, .. },
                    GpuMatrix::Bf16 { data: sud, .. },
                    GpuMatrix::Bf16 { data: sdd, .. },
                ) = (
                    &moe.gate_exps, &moe.up_exps, &moe.down_exps,
                    &moe.shexp_gate, &moe.shexp_up, &moe.shexp_down,
                ) {
                    // 1. Exact BF16 shared expert -> writes block_out directly (zero memset, zero atomics!)
                    if n_tokens >= 32 {
                        q4_f32_to_bf16(self.cur.as_f32(), self.bf16_tmp.as_u16_mut(), (n_tokens * cfg.n_embd) as i64, s);
                        q4_gemm_bf16_cublas_xbf16(
                            self.cublas.raw, sgd.as_u16(), self.bf16_tmp.as_u16(),
                            self.shexp_inter.as_f32_mut(), 1.0, sh_loc as i32, cfg.n_embd as i32, n_tokens as i32,
                        );
                        q4_gemm_bf16_cublas_xbf16(
                            self.cublas.raw, sud.as_u16(), self.bf16_tmp.as_u16(),
                            self.moe_inter.as_f32_mut(), 1.0, sh_loc as i32, cfg.n_embd as i32, n_tokens as i32,
                        );
                        q4_swiglu_inplace(self.shexp_inter.as_f32_mut(), self.moe_inter.as_f32(), (n_tokens * sh_loc) as i64, s);
                        q4_gemm_bf16_cublas(
                            self.cublas.raw, sdd.as_u16(), self.shexp_inter.as_f32(), self.bf16_tmp.as_u16_mut(),
                            self.block_out.as_f32_mut(), 1.0, cfg.n_embd as i32, sh_loc as i32, n_tokens as i32, s,
                        );
                    } else {
                        q4_shexp_gate_up_swiglu_bf16(
                            sgd.as_u16(), sud.as_u16(), self.cur.as_f32(),
                            self.shexp_inter.as_f32_mut(),
                            cfg.n_embd as i32, sh_loc as i32, n_tokens as i32, s,
                        );
                        q4_gemv_bf16(
                            sdd.as_u16(), self.shexp_inter.as_f32(), self.block_out.as_f32_mut(), 1.0,
                            cfg.n_embd as i32, sh_loc as i32, n_tokens as i32, s,
                        );
                    }
                    q4_scale_rows_inplace(
                        self.block_out.as_f32_mut(), self.shexp_gate_scalar.as_f32(),
                        n_tokens as i32, cfg.n_embd as i32, s,
                    );

                    // 2. Worklist + SMEM Grouped NVFP4 routed experts (include_shared=0, n_slots=top_k)
                    let n_slots = cfg.n_experts_used as i32;
                    q4_moe_group_tokens_by_expert(
                        self.topk_ids.as_i32(), self.topk_weights.as_f32(),
                        self.moe_exp_offsets.as_i32_mut(), self.moe_sorted_tok_slot.as_i32_mut(), self.moe_sorted_weights.as_f32_mut(),
                        self.moe_worklist.as_i32_mut(),
                        moe.gpu_expert_limit as i32, cfg.n_experts as i32, cfg.n_experts_used as i32, n_tokens as i32, 0, s,
                    );
                    q4_moe_gate_up_swiglu_nvfp4_grouped(
                        gq.ptr as *const u8, gs.ptr as *const u8, gts.as_f32(),
                        uq.ptr as *const u8, us.ptr as *const u8, uts.as_f32(),
                        std::ptr::null(), std::ptr::null(), 0.0,
                        std::ptr::null(), std::ptr::null(), 0.0,
                        self.act_q8_qs.as_i8(), self.act_q8_ds.as_f32(),
                        self.moe_worklist.as_i32(), self.moe_sorted_tok_slot.as_i32(),
                        self.moe_inter_q8_qs.as_i8_mut(), self.moe_inter_q8_ds.as_f32_mut(),
                        moe.gpu_expert_limit as i32, cfg.n_embd as i32, inter_loc as i32,
                        cfg.n_experts_used as i32, n_tokens as i32, s,
                    );
                    q4_moe_down_nvfp4_grouped_add(
                        dq.ptr as *const u8, ds.ptr as *const u8, dts.as_f32(),
                        self.moe_inter_q8_qs.as_i8(), self.moe_inter_q8_ds.as_f32(),
                        self.moe_worklist.as_i32(), self.moe_sorted_tok_slot.as_i32(), self.moe_sorted_weights.as_f32(),
                        self.block_out.as_f32_mut(),
                        moe.gpu_expert_limit as i32, cfg.n_embd as i32, inter_loc as i32,
                        cfg.n_experts_used as i32, n_slots, n_tokens as i32, s,
                    );
                    return;
                }
            }

            // Mixed-precision / K-Quant / Q8_0 / BF16 path
            match (&moe.shexp_gate, &moe.shexp_up) {
                (
                    GpuMatrix::Q8Soa { qs: sgq, ds: sgd, .. },
                    GpuMatrix::Q8Soa { qs: suq, ds: sud, .. },
                ) => {
                    q4_shexp_gate_up_swiglu_q8_0(
                        sgq.as_i8(), sgd.as_u16(), suq.as_i8(), sud.as_u16(),
                        self.act_q8_qs.as_i8(), self.act_q8_ds.as_f32(),
                        self.shexp_inter.as_f32_mut(),
                        cfg.n_embd as i32, sh_loc as i32, n_tokens as i32, s,
                    );
                }
                (
                    GpuMatrix::NvFp4 { qs: sgq, scales: sgs, tensor_scale: sgts, .. },
                    GpuMatrix::NvFp4 { qs: suq, scales: sus, tensor_scale: suts, .. },
                ) => {
                    q4_shexp_gate_up_swiglu_nvfp4(
                        sgq.ptr as *const u8, sgs.ptr as *const u8, *sgts,
                        suq.ptr as *const u8, sus.ptr as *const u8, *suts,
                        self.act_q8_qs.as_i8(), self.act_q8_ds.as_f32(),
                        self.shexp_inter.as_f32_mut(),
                        cfg.n_embd as i32, sh_loc as i32, n_tokens as i32, s,
                    );
                }
                (
                    GpuMatrix::Q4K { data: gd, .. },
                    GpuMatrix::Q4K { data: ud, .. },
                ) => {
                    q4_shexp_gate_up_swiglu_q4_k(
                        gd.ptr as *const u8, ud.ptr as *const u8,
                        self.act_q8_qs.as_i8(), self.act_q8_ds.as_f32(),
                        self.shexp_inter.as_f32_mut(),
                        cfg.n_embd as i32, sh_loc as i32, n_tokens as i32, s,
                    );
                }
                (
                    GpuMatrix::Q5K { data: gd, .. },
                    GpuMatrix::Q5K { data: ud, .. },
                ) => {
                    q4_shexp_gate_up_swiglu_q5_k(
                        gd.ptr as *const u8, ud.ptr as *const u8,
                        self.act_q8_qs.as_i8(), self.act_q8_ds.as_f32(),
                        self.shexp_inter.as_f32_mut(),
                        cfg.n_embd as i32, sh_loc as i32, n_tokens as i32, s,
                    );
                }
                (
                    GpuMatrix::Bf16 { data: gd, .. },
                    GpuMatrix::Bf16 { data: ud, .. },
                ) => {
                    q4_shexp_gate_up_swiglu_bf16(
                        gd.as_u16(), ud.as_u16(), self.cur.as_f32(),
                        self.shexp_inter.as_f32_mut(),
                        cfg.n_embd as i32, sh_loc as i32, n_tokens as i32, s,
                    );
                }
                _ => unreachable!("mismatched shared expert gate/up weight types"),
            }

            // Routed MoE Gate + Up + SwiGLU (decoupled from down_exps to support dynamic mixed K-quants!)
            let mut inter_already_q8 = false;
            match (&moe.gate_exps, &moe.up_exps) {
                (
                    GpuExpertMatrix::Q8Soa { qs: gq, ds: gd },
                    GpuExpertMatrix::Q8Soa { qs: uq, ds: ud },
                ) => {
                    q4_moe_gate_up_swiglu_q8_0(
                        gq.as_i8(), gd.as_u16(), uq.as_i8(), ud.as_u16(),
                        self.act_q8_qs.as_i8(), self.act_q8_ds.as_f32(),
                        self.topk_ids.as_i32(), self.moe_inter.as_f32_mut(),
                        moe.gpu_expert_limit as i32, cfg.n_embd as i32, inter_loc as i32,
                        cfg.n_experts_used as i32, n_tokens as i32, s,
                    );
                }
                (
                    GpuExpertMatrix::NvFp4 { qs: gq, scales: gs, tensor_scales: gts },
                    GpuExpertMatrix::NvFp4 { qs: uq, scales: us, tensor_scales: uts },
                ) => {
                    q4_moe_gate_up_swiglu_nvfp4_q8(
                        gq.ptr as *const u8, gs.ptr as *const u8, gts.as_f32(),
                        uq.ptr as *const u8, us.ptr as *const u8, uts.as_f32(),
                        std::ptr::null(), std::ptr::null(), 0.0,
                        std::ptr::null(), std::ptr::null(), 0.0,
                        self.act_q8_qs.as_i8(), self.act_q8_ds.as_f32(),
                        self.topk_ids.as_i32(),
                        self.moe_inter_q8_qs.as_i8_mut(), self.moe_inter_q8_ds.as_f32_mut(),
                        moe.gpu_expert_limit as i32, cfg.n_embd as i32, inter_loc as i32,
                        cfg.n_experts_used as i32, n_tokens as i32, s,
                    );
                    inter_already_q8 = true;
                }
                (
                    GpuExpertMatrix::Q4K { data: gd, overflow: gov },
                    GpuExpertMatrix::Q4K { data: ud, overflow: uov },
                ) => {
                    let gp = gov.as_ref().map(|b| b.ptr as *const u8).unwrap_or(std::ptr::null());
                    let up = uov.as_ref().map(|b| b.ptr as *const u8).unwrap_or(std::ptr::null());
                    q4_moe_gate_up_swiglu_q4_k(
                        gd.ptr as *const u8, ud.ptr as *const u8, gp, up,
                        self.act_q8_qs.as_i8(), self.act_q8_ds.as_f32(),
                        self.topk_ids.as_i32(), self.moe_inter.as_f32_mut(),
                        moe.gpu_expert_limit as i32, cfg.n_embd as i32, inter_loc as i32,
                        cfg.n_experts_used as i32, n_tokens as i32, s,
                    );
                }
                (
                    GpuExpertMatrix::Q5K { data: gd, overflow: gov },
                    GpuExpertMatrix::Q5K { data: ud, overflow: uov },
                ) => {
                    let gp = gov.as_ref().map(|b| b.ptr as *const u8).unwrap_or(std::ptr::null());
                    let up = uov.as_ref().map(|b| b.ptr as *const u8).unwrap_or(std::ptr::null());
                    q4_moe_gate_up_swiglu_q5_k(
                        gd.ptr as *const u8, ud.ptr as *const u8, gp, up,
                        self.act_q8_qs.as_i8(), self.act_q8_ds.as_f32(),
                        self.topk_ids.as_i32(), self.moe_inter.as_f32_mut(),
                        moe.gpu_expert_limit as i32, cfg.n_embd as i32, inter_loc as i32,
                        cfg.n_experts_used as i32, n_tokens as i32, s,
                    );
                }
                (
                    GpuExpertMatrix::Iq4Xs { data: gd, overflow: gov },
                    GpuExpertMatrix::Iq4Xs { data: ud, overflow: uov },
                ) => {
                    let gp = gov.as_ref().map(|b| b.ptr as *const u8).unwrap_or(std::ptr::null());
                    let up = uov.as_ref().map(|b| b.ptr as *const u8).unwrap_or(std::ptr::null());
                    q4_moe_gate_up_swiglu_iq4_xs(
                        gd.ptr as *const u8, ud.ptr as *const u8, gp, up,
                        self.act_q8_qs.as_i8(), self.act_q8_ds.as_f32(),
                        self.topk_ids.as_i32(), self.moe_inter.as_f32_mut(),
                        moe.gpu_expert_limit as i32, cfg.n_embd as i32, inter_loc as i32,
                        cfg.n_experts_used as i32, n_tokens as i32, s,
                    );
                }
                (
                    GpuExpertMatrix::Q6KSoa { ql: gql, qh: gqh, scales: gsc, d: gd, overflow: gov },
                    GpuExpertMatrix::Q6KSoa { ql: uql, qh: uqh, scales: usc, d: ud, overflow: uov },
                ) => {
                    let (go_ql, go_qh, go_sc, go_d) = match gov {
                        Some((a, b, c, d)) => (a.ptr as *const u8, b.ptr as *const u8, c.as_i8(), d.as_u16()),
                        None => (std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null()),
                    };
                    let (uo_ql, uo_qh, uo_sc, uo_d) = match uov {
                        Some((a, b, c, d)) => (a.ptr as *const u8, b.ptr as *const u8, c.as_i8(), d.as_u16()),
                        None => (std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null()),
                    };
                    q4_moe_gate_up_swiglu_q6_k(
                        gql.ptr as *const u8, gqh.ptr as *const u8, gsc.as_i8(), gd.as_u16(),
                        uql.ptr as *const u8, uqh.ptr as *const u8, usc.as_i8(), ud.as_u16(),
                        go_ql, go_qh, go_sc, go_d,
                        uo_ql, uo_qh, uo_sc, uo_d,
                        self.act_q8_qs.as_i8(), self.act_q8_ds.as_f32(),
                        self.topk_ids.as_i32(), self.moe_inter.as_f32_mut(),
                        moe.gpu_expert_limit as i32, cfg.n_embd as i32, inter_loc as i32,
                        cfg.n_experts_used as i32, n_tokens as i32, s,
                    );
                }
                (
                    GpuExpertMatrix::Bf16 { data: gd },
                    GpuExpertMatrix::Bf16 { data: ud },
                ) => {
                    q4_moe_gate_up_swiglu_bf16(
                        gd.as_u16(), ud.as_u16(), self.cur.as_f32(),
                        self.topk_ids.as_i32(), self.moe_inter.as_f32_mut(),
                        moe.gpu_expert_limit as i32, cfg.n_embd as i32, inter_loc as i32,
                        cfg.n_experts_used as i32, n_tokens as i32, s,
                    );
                }
                _ => unreachable!("mismatched MoE gate/up weight types"),
            }

            let down_needs_q8 = !matches!(moe.down_exps, GpuExpertMatrix::Bf16 { .. });
            if down_needs_q8 && !inter_already_q8 {
                q4_quantize_f32_to_q8_1(
                    self.moe_inter.as_f32(), self.moe_inter_q8_qs.as_i8_mut(), self.moe_inter_q8_ds.as_f32_mut(),
                    (n_tokens * cfg.n_experts_used) as i32, inter_loc as i32, s,
                );
            }

            // Routed MoE Down + WeightedSum
            match &moe.down_exps {
                GpuExpertMatrix::Q8Soa { qs: dq, ds: dd } => {
                    q4_moe_down_weighted_sum_q8_0(
                        dq.as_i8(), dd.as_u16(),
                        self.moe_inter_q8_qs.as_i8(), self.moe_inter_q8_ds.as_f32(),
                        self.topk_ids.as_i32(), self.topk_weights.as_f32(),
                        self.block_out.as_f32_mut(),
                        moe.gpu_expert_limit as i32, cfg.n_embd as i32, inter_loc as i32,
                        cfg.n_experts_used as i32, n_tokens as i32, s,
                    );
                }
                GpuExpertMatrix::NvFp4 { qs: dq, scales: ds, tensor_scales: dts } => {
                    q4_moe_down_weighted_sum_nvfp4(
                        dq.ptr as *const u8, ds.ptr as *const u8, dts.as_f32(),
                        std::ptr::null(), std::ptr::null(), 0.0,
                        std::ptr::null(),
                        self.moe_inter_q8_qs.as_i8(), self.moe_inter_q8_ds.as_f32(),
                        self.topk_ids.as_i32(), self.topk_weights.as_f32(),
                        self.block_out.as_f32_mut(),
                        moe.gpu_expert_limit as i32, cfg.n_embd as i32, inter_loc as i32,
                        cfg.n_experts_used as i32, n_tokens as i32, s,
                    );
                }
                GpuExpertMatrix::Q4K { data: dd, overflow: dov } => {
                    let dp = dov.as_ref().map(|b| b.ptr as *const u8).unwrap_or(std::ptr::null());
                    q4_moe_down_weighted_sum_q4_k(
                        dd.ptr as *const u8, dp,
                        self.moe_inter_q8_qs.as_i8(), self.moe_inter_q8_ds.as_f32(),
                        self.topk_ids.as_i32(), self.topk_weights.as_f32(),
                        self.block_out.as_f32_mut(),
                        moe.gpu_expert_limit as i32, cfg.n_embd as i32, inter_loc as i32,
                        cfg.n_experts_used as i32, n_tokens as i32, s,
                    );
                }
                GpuExpertMatrix::Q5K { data: dd, overflow: dov } => {
                    let dp = dov.as_ref().map(|b| b.ptr as *const u8).unwrap_or(std::ptr::null());
                    q4_moe_down_weighted_sum_q5_k(
                        dd.ptr as *const u8, dp,
                        self.moe_inter_q8_qs.as_i8(), self.moe_inter_q8_ds.as_f32(),
                        self.topk_ids.as_i32(), self.topk_weights.as_f32(),
                        self.block_out.as_f32_mut(),
                        moe.gpu_expert_limit as i32, cfg.n_embd as i32, inter_loc as i32,
                        cfg.n_experts_used as i32, n_tokens as i32, s,
                    );
                }
                GpuExpertMatrix::Iq4Xs { data: dd, overflow: dov } => {
                    let dp = dov.as_ref().map(|b| b.ptr as *const u8).unwrap_or(std::ptr::null());
                    q4_moe_down_weighted_sum_iq4_xs(
                        dd.ptr as *const u8, dp,
                        self.moe_inter_q8_qs.as_i8(), self.moe_inter_q8_ds.as_f32(),
                        self.topk_ids.as_i32(), self.topk_weights.as_f32(),
                        self.block_out.as_f32_mut(),
                        moe.gpu_expert_limit as i32, cfg.n_embd as i32, inter_loc as i32,
                        cfg.n_experts_used as i32, n_tokens as i32, s,
                    );
                }
                GpuExpertMatrix::Q6KSoa { ql: dql, qh: dqh, scales: dsc, d: dd, overflow: dov } => {
                    let (do_ql, do_qh, do_sc, do_d) = match dov {
                        Some((a, b, c, d)) => (a.ptr as *const u8, b.ptr as *const u8, c.as_i8(), d.as_u16()),
                        None => (std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null()),
                    };
                    q4_moe_down_weighted_sum_q6_k(
                        dql.ptr as *const u8, dqh.ptr as *const u8, dsc.as_i8(), dd.as_u16(),
                        do_ql, do_qh, do_sc, do_d,
                        self.moe_inter_q8_qs.as_i8(), self.moe_inter_q8_ds.as_f32(),
                        self.topk_ids.as_i32(), self.topk_weights.as_f32(),
                        self.block_out.as_f32_mut(),
                        moe.gpu_expert_limit as i32, cfg.n_embd as i32, inter_loc as i32,
                        cfg.n_experts_used as i32, n_tokens as i32, s,
                    );
                }
                GpuExpertMatrix::Bf16 { data: dd } => {
                    q4_moe_down_weighted_sum_bf16(
                        dd.as_u16(), self.moe_inter.as_f32(),
                        self.topk_ids.as_i32(), self.topk_weights.as_f32(),
                        self.block_out.as_f32_mut(),
                        moe.gpu_expert_limit as i32, cfg.n_embd as i32, inter_loc as i32,
                        cfg.n_experts_used as i32, n_tokens as i32, s,
                    );
                }
            }

            match &moe.shexp_down {
                GpuMatrix::Q8Soa { qs: dq, ds: dd, .. } => {
                    q4_shexp_down_gated_add_q8_0(
                        dq.as_i8(), dd.as_u16(),
                        self.shexp_inter.as_f32(), self.shexp_gate_scalar.as_f32(),
                        self.block_out.as_f32_mut(),
                        cfg.n_embd as i32, sh_loc as i32, n_tokens as i32, s,
                    );
                }
                GpuMatrix::NvFp4 { qs: dq, scales: ds, tensor_scale: dts, .. } => {
                    q4_shexp_down_gated_add_nvfp4(
                        dq.ptr as *const u8, ds.ptr as *const u8, *dts,
                        self.shexp_inter.as_f32(), self.shexp_gate_scalar.as_f32(),
                        self.block_out.as_f32_mut(),
                        cfg.n_embd as i32, sh_loc as i32, n_tokens as i32, s,
                    );
                }
                GpuMatrix::Q4K { data: dd, .. } => {
                    q4_quantize_f32_to_q8_1(
                        self.shexp_inter.as_f32(), self.act_q8_qs.as_i8_mut(), self.act_q8_ds.as_f32_mut(),
                        n_tokens as i32, sh_loc as i32, s,
                    );
                    q4_shexp_down_gated_add_q4_k(
                        dd.ptr as *const u8,
                        self.act_q8_qs.as_i8(), self.act_q8_ds.as_f32(),
                        self.shexp_gate_scalar.as_f32(), self.block_out.as_f32_mut(),
                        cfg.n_embd as i32, sh_loc as i32, n_tokens as i32, s,
                    );
                }
                GpuMatrix::Q5K { data: dd, .. } => {
                    q4_quantize_f32_to_q8_1(
                        self.shexp_inter.as_f32(), self.act_q8_qs.as_i8_mut(), self.act_q8_ds.as_f32_mut(),
                        n_tokens as i32, sh_loc as i32, s,
                    );
                    q4_shexp_down_gated_add_q5_k(
                        dd.ptr as *const u8,
                        self.act_q8_qs.as_i8(), self.act_q8_ds.as_f32(),
                        self.shexp_gate_scalar.as_f32(), self.block_out.as_f32_mut(),
                        cfg.n_embd as i32, sh_loc as i32, n_tokens as i32, s,
                    );
                }
                GpuMatrix::Bf16 { data: dd, .. } => {
                    q4_shexp_down_gated_add_bf16(
                        dd.as_u16(), self.shexp_inter.as_f32(), self.shexp_gate_scalar.as_f32(),
                        self.block_out.as_f32_mut(),
                        cfg.n_embd as i32, sh_loc as i32, n_tokens as i32, s,
                    );
                }
                _ => unreachable!("unsupported shared expert down weight type"),
            }
        }
    }

    fn enqueue_trunk_forward(
        &mut self,
        cfg: &Qwen4Config,
        n_tokens: usize,
        peer: Option<&PeerPointers>,
        cpu_experts: &[CpuExpertStorage],
        compute_all_logits: bool,
        has_emb_override: bool,
        use_mrope: bool,
        host_pos_opt: Option<usize>,
    ) -> Result<()> {
        let s = self.stream.raw;
        unsafe {
            q4_cuda_set_device(self.dev);
            // 1. Token embedding -> res_hc [T, hc, D]
            match &self.weights.tok_embd {
                GpuMatrix::Q8Soa { qs, ds, .. } => {
                    q4_embed_q8_0(
                        qs.as_i8(), ds.as_u16(), self.tok_ids_dev.as_i32(), self.res_hc.as_f32_mut(),
                        cfg.n_embd as i32, cfg.hc_count as i32, n_tokens as i32, s,
                    );
                }
                GpuMatrix::NvFp4 { qs, scales, tensor_scale, .. } => {
                    q4_embed_nvfp4(
                        qs.ptr as *const u8, scales.ptr as *const u8, *tensor_scale,
                        self.tok_ids_dev.as_i32(), self.res_hc.as_f32_mut(),
                        cfg.n_embd as i32, cfg.hc_count as i32, n_tokens as i32, s,
                    );
                }
                GpuMatrix::Bf16 { data, .. } => {
                    q4_embed_bf16(
                        data.as_u16(), self.tok_ids_dev.as_i32(), self.res_hc.as_f32_mut(),
                        cfg.n_embd as i32, cfg.hc_count as i32, n_tokens as i32, s,
                    );
                }
                GpuMatrix::Iq4Nl { data, .. } => {
                    q4_embed_iq4_nl(
                        data.ptr as *const u8, self.tok_ids_dev.as_i32(), self.res_hc.as_f32_mut(),
                        cfg.n_embd as i32, cfg.hc_count as i32, n_tokens as i32, s,
                    );
                }
                GpuMatrix::Q5K { data, .. } => {
                    q4_embed_q5_k(
                        data.ptr as *const u8, self.tok_ids_dev.as_i32(), self.res_hc.as_f32_mut(),
                        cfg.n_embd as i32, cfg.hc_count as i32, n_tokens as i32, s,
                    );
                }
                _ => bail!("unsupported tok_embd type"),
            }
            if has_emb_override {
                q4_embed_override_hc_f32(
                    self.res_hc.as_f32_mut(),
                    self.emb_override_dev.as_f32(),
                    self.emb_override_mask_dev.as_i32(),
                    cfg.n_embd as i32,
                    cfg.hc_count as i32,
                    n_tokens as i32,
                    s,
                );
            }
        }

        let hc_dim = cfg.hc_count * cfg.n_embd;
        let kh_loc = cfg.ssm_k_heads / self.world_size;
        let vh_loc = cfg.ssm_v_heads / self.world_size;

        let mut pending_pre = HcPreCombine::None;
        for il in 0..cfg.n_layers {
            // A. Optional PLE at ple_layer (layer 1): flush any pending hc_combine/P2P before PLE reads res_hc
            if let Some(ple_w) = &self.weights.layers[il].ple {
                match pending_pre {
                    HcPreCombine::P2p(p) => unsafe {
                        q4_p2p_allreduce_hc_combine_f32(
                            self.block_out.as_f32_mut(), self.res_hc.as_f32_mut(), self.hc_inj.as_f32(),
                            self.p2p_flag.as_u32_mut(), p.flag, self.p2p_seq.as_u32_mut(),
                            cfg.n_embd as i32, cfg.hc_count as i32, n_tokens as i32, s,
                        );
                    },
                    HcPreCombine::Local => unsafe {
                        q4_hc_combine(
                            self.res_hc.as_f32_mut(), self.block_out.as_f32(), self.hc_inj.as_f32(),
                            cfg.n_embd as i32, cfg.hc_count as i32, n_tokens as i32, s,
                        );
                    },
                    HcPreCombine::None => {}
                }
                pending_pre = HcPreCombine::None;
                let q8_ple = ple_w.key.uses_q8_act();
                if q8_ple {
                    unsafe {
                        q4_quantize_f32_to_q8_1(
                            self.ple_emb.as_f32(), self.act_q8_qs.as_i8_mut(), self.act_q8_ds.as_f32_mut(),
                            n_tokens as i32, cfg.n_embd as i32, s,
                        );
                    }
                }
                self.matmul(&ple_w.key, self.ple_emb.as_f32(), self.ple_key.as_f32_mut(), 1.0, n_tokens, q8_ple);
                self.matmul(&ple_w.value, self.ple_emb.as_f32(), self.ple_val.as_f32_mut(), 1.0, n_tokens, q8_ple);
                unsafe {
                    q4_hc_grouped_rms_norm(
                        self.ple_key.as_f32(), ple_w.norm_key.as_f32(), self.ple_key_n.as_f32_mut(),
                        std::ptr::null_mut(), std::ptr::null_mut(),
                        cfg.n_embd as i32, cfg.hc_count as i32, n_tokens as i32, cfg.rms_eps, s,
                    );
                    q4_hc_grouped_rms_norm(
                        self.res_hc.as_f32(), ple_w.norm_query.as_f32(), self.ple_q_n.as_f32_mut(),
                        std::ptr::null_mut(), std::ptr::null_mut(),
                        cfg.n_embd as i32, cfg.hc_count as i32, n_tokens as i32, cfg.rms_eps, s,
                    );
                    q4_ple_gate_and_norm(
                        self.ple_key_n.as_f32(), self.ple_q_n.as_f32(),
                        self.ple_val.as_f32(), ple_w.norm_conv.as_f32(),
                        self.ple_gated.as_f32_mut(), self.ple_conv_in.as_f32_mut(),
                        cfg.n_embd as i32, cfg.hc_count as i32, n_tokens as i32, cfg.rms_eps, s,
                    );
                    let snap_ple_ptr = if compute_all_logits && n_tokens > 1 {
                        self.verify_snap_ple_hist.as_ref().map(|b| b.as_f32_mut()).unwrap_or(std::ptr::null_mut())
                    } else {
                        std::ptr::null_mut()
                    };
                    q4_ple_dilated_conv_and_add(
                        self.ple_conv_in.as_f32(), ple_w.conv1d_bf16.as_u16(),
                        self.ple_conv_hist.as_f32_mut(), snap_ple_ptr,
                        self.ple_gated.as_f32(), self.res_hc.as_f32_mut(),
                        hc_dim as i32, cfg.ple_conv_kernel as i32, cfg.ple_ngram_size as i32,
                        n_tokens as i32, s,
                    );
                }
            }

            // B. Pre-Attention HC mix (fuses previous layer's post-MoE P2P AllReduce + hc_combine + RMSNorm!)
            let use_tc_attn = n_tokens >= 32 && self.w_bf16_scratch.is_some();
            let want_attn_q8 = !use_tc_attn && match &self.weights.layers[il].attn {
                AttnWeights::DeltaNet(dn) => dn.qkv_gate.uses_q8_act(),
                AttnWeights::FullAttn(fa) => fa.wq.uses_q8_act(),
            };
            let attn_cur_q8 = self.run_hc_mix_inner(
                &self.weights.layers[il].hc_attn, false, want_attn_q8, pending_pre, cfg, n_tokens,
            );

            // C. Token mixer (DeltaNet or FullAttn + QSA)
            match &self.weights.layers[il].attn {
                AttnWeights::DeltaNet(dn) => {
                    let dn_idx = self.deltanet_map[il].unwrap();
                    self.matmul(&dn.qkv_gate, self.cur.as_f32(), self.qkvz.as_f32_mut(), 1.0, n_tokens, attn_cur_q8);
                    self.matmul(&dn.beta_alpha, self.cur.as_f32(), self.beta_alpha.as_f32_mut(), 1.0, n_tokens, attn_cur_q8);
                    unsafe {
                        let snap_conv_ptr = if compute_all_logits && n_tokens > 1 && dn_idx < self.verify_snap_dn_conv.len() {
                            self.verify_snap_dn_conv[dn_idx].as_f32_mut()
                        } else {
                            std::ptr::null_mut()
                        };
                        q4_deltanet_conv_and_prep(
                            self.qkvz.as_f32(), self.beta_alpha.as_f32(),
                            dn.conv1d.as_f32(), dn.dt_bias.as_f32(), dn.ssm_a.as_f32(),
                            self.dn_conv_states[dn_idx].as_f32_mut(), snap_conv_ptr,
                            self.dn_q.as_f32_mut(), self.dn_k.as_f32_mut(), self.dn_v.as_f32_mut(),
                            self.dn_z.as_f32_mut(), self.dn_g.as_f32_mut(), self.dn_beta.as_f32_mut(),
                            kh_loc as i32, vh_loc as i32, cfg.ssm_state_size as i32,
                            n_tokens as i32, cfg.rms_eps, s,
                        );
                        let use_tc_dn = n_tokens >= 32 && self.w_bf16_scratch.is_some();
                        let q8_ssm_out = !use_tc_dn && dn.ssm_out.uses_q8_act();
                        let (oq, od) = if q8_ssm_out {
                            (self.act_q8_qs.as_i8_mut(), self.act_q8_ds.as_f32_mut())
                        } else {
                            (std::ptr::null_mut(), std::ptr::null_mut())
                        };
                        let snap_ssm_ptr = if compute_all_logits && n_tokens > 1 && dn_idx < self.verify_snap_dn_ssm.len() {
                            self.verify_snap_dn_ssm[dn_idx].as_f32_mut()
                        } else {
                            std::ptr::null_mut()
                        };
                        q4_deltanet_recurrence_and_norm_gate(
                            self.dn_q.as_f32(), self.dn_k.as_f32(), self.dn_v.as_f32(),
                            self.dn_z.as_f32(), self.dn_g.as_f32(), self.dn_beta.as_f32(),
                            dn.ssm_norm.as_f32(),
                            self.dn_ssm_states[dn_idx].as_f32_mut(), snap_ssm_ptr,
                            self.dn_out.as_f32_mut(),
                            oq, od,
                            kh_loc as i32, vh_loc as i32, cfg.ssm_state_size as i32,
                            n_tokens as i32, cfg.rms_eps, s,
                        );
                    }
                    let q8_ssm_out = !(n_tokens >= 32 && self.w_bf16_scratch.is_some()) && dn.ssm_out.uses_q8_act();
                    self.matmul(&dn.ssm_out, self.dn_out.as_f32(), self.block_out.as_f32_mut(), 1.0, n_tokens, q8_ssm_out);
                }
                AttnWeights::FullAttn(fa) => {
                    let fa_idx = self.full_attn_map[il].unwrap();
                    let cr = cfg.compress_ratios.get(il).copied().unwrap_or(0);
                    self.run_full_attn_block(
                        fa,
                        &self.k_caches[fa_idx],
                        &self.v_caches[fa_idx],
                        &self.k_scales[fa_idx],
                        &self.v_scales[fa_idx],
                        &self.idx_k_raw_caches[fa_idx],
                        &self.idx_k_pool_caches[fa_idx],
                        &self.pos_dev,
                        cfg,
                        n_tokens,
                        cr,
                        attn_cur_q8,
                        use_mrope,
                        host_pos_opt,
                        false,
                    );
                }
            }

            // D. Pre-FFN HC mix (fuses post-Attention P2P AllReduce + hc_combine directly into RMSNorm!)
            let post_attn_pre = if let Some(p) = peer { HcPreCombine::P2p(p) } else { HcPreCombine::Local };
            let moe = &self.weights.layers[il].moe;
            let want_moe_q8 = !matches!(moe.gate_exps, GpuExpertMatrix::Bf16 { .. })
                || !matches!(moe.shexp_gate, GpuMatrix::Bf16 { .. });
            let moe_cur_q8 = self.run_hc_mix_inner(
                &self.weights.layers[il].hc_ffn, false, want_moe_q8, post_attn_pre, cfg, n_tokens,
            );

            // E. MoE Router + GPU/CPU Overlapped Experts + Shared Expert
            self.run_moe_router(moe, cfg, n_tokens);

            let has_cpu = cpu_experts[il].has_cpu_experts();
            if has_cpu && self.rank == 0 {
                // Copy router decisions + input to pinned RAM (~10 KB, ~2 us), sync, then run GPU & 36-core Xeon IN PARALLEL!
                unsafe {
                    q4_cuda_memcpy_d2h(self.h_cur.ptr, self.cur.ptr, n_tokens * cfg.n_embd * 4, s);
                    q4_cuda_memcpy_d2h(self.h_topk_ids.ptr, self.topk_ids.ptr, n_tokens * cfg.n_experts_used * 4, s);
                    q4_cuda_memcpy_d2h(self.h_topk_weights.ptr, self.topk_weights.ptr, n_tokens * cfg.n_experts_used * 4, s);
                }
                self.stream.sync()?;

                // Launch GPU VRAM-resident experts + shared expert asynchronously!
                self.run_moe_gpu_only(moe, cfg, n_tokens, moe_cur_q8);

                // SIMULTANEOUSLY compute RAM-resident overflow experts on 36-core Xeon AVX-512!
                let cur_host = self.h_cur.as_slice::<f32>(n_tokens * cfg.n_embd);
                let ids_host = self.h_topk_ids.as_slice::<i32>(n_tokens * cfg.n_experts_used);
                let w_host = self.h_topk_weights.as_slice::<f32>(n_tokens * cfg.n_experts_used);
                let out_host = self.h_cpu_moe.as_slice_mut::<f32>(n_tokens * cfg.n_embd);
                let mut any_cpu = false;
                for t in 0..n_tokens {
                    let x_t = &cur_host[t * cfg.n_embd..(t + 1) * cfg.n_embd];
                    let id_t = &ids_host[t * cfg.n_experts_used..(t + 1) * cfg.n_experts_used];
                    let w_t = &w_host[t * cfg.n_experts_used..(t + 1) * cfg.n_experts_used];
                    let o_t = &mut out_host[t * cfg.n_embd..(t + 1) * cfg.n_embd];
                    if cpu_experts[il].compute_token(x_t, id_t, w_t, o_t) {
                        any_cpu = true;
                    } else {
                        o_t.fill(0.0);
                    }
                }
                if any_cpu {
                    unsafe {
                        q4_cuda_memcpy_h2d(self.cpu_moe_dev.ptr, self.h_cpu_moe.ptr, n_tokens * cfg.n_embd * 4, s);
                        q4_vec_add_inplace(
                            self.block_out.as_f32_mut(), self.cpu_moe_dev.as_f32(),
                            (n_tokens * cfg.n_embd) as i64, s,
                        );
                    }
                }
            } else {
                // Pure GPU path (all 256 experts in VRAM, or rank 1 in 2-GPU hybrid mode)
                self.run_moe_gpu_only(moe, cfg, n_tokens, moe_cur_q8);
            }

            // Defer post-MoE P2P AllReduce + HC Combine into next layer's Pre-Attn HC RMSNorm (or flush before PLE / MTP)!
            pending_pre = if let Some(p) = peer { HcPreCombine::P2p(p) } else { HcPreCombine::Local };
        }

        // Save trunk wide residuals BEFORE hc_head for MTP (flush pending P2P/hc_combine first if MTP is active!)
        if let (Some(h_batch), Some(h_cur)) = (&self.mtp_h_batch, &self.mtp_h_cur) {
            match pending_pre {
                HcPreCombine::P2p(p) => unsafe {
                    q4_p2p_allreduce_hc_combine_f32(
                        self.block_out.as_f32_mut(), self.res_hc.as_f32_mut(), self.hc_inj.as_f32(),
                        self.p2p_flag.as_u32_mut(), p.flag, self.p2p_seq.as_u32_mut(),
                        cfg.n_embd as i32, cfg.hc_count as i32, n_tokens as i32, s,
                    );
                },
                HcPreCombine::Local => unsafe {
                    q4_hc_combine(
                        self.res_hc.as_f32_mut(), self.block_out.as_f32(), self.hc_inj.as_f32(),
                        cfg.n_embd as i32, cfg.hc_count as i32, n_tokens as i32, s,
                    );
                },
                HcPreCombine::None => {}
            }
            pending_pre = HcPreCombine::None;
            unsafe {
                q4_cuda_memcpy_d2d(h_batch.ptr, self.res_hc.ptr, n_tokens * hc_dim * 4, s);
                let last_ptr = (self.res_hc.ptr as *const u8).add((n_tokens - 1) * hc_dim * 4) as *const c_void;
                q4_cuda_memcpy_d2d(h_cur.ptr, last_ptr, hc_dim * 4, s);
            }
        }

        // Final Head HC mix + LM Head (fuses final P2P/hc_combine when no MTP copy needed!)
        let lm_full_batch = compute_all_logits || n_tokens == 1;
        let want_lm_q8 = lm_full_batch && self.weights.output_shard.uses_q8_act();
        let lm_cur_q8 = self.run_hc_mix_inner(&self.weights.hc_head, true, want_lm_q8, pending_pre, cfg, n_tokens);

        let (lm_in, lm_t, lm_x_q8) = if lm_full_batch {
            (self.cur.as_f32(), n_tokens, lm_cur_q8)
        } else {
            // Only compute logits for the LAST token during prompt prefill!
            (unsafe { self.cur.as_f32().add((n_tokens - 1) * cfg.n_embd) }, 1, false)
        };
        self.matmul(&self.weights.output_shard, lm_in, self.logits_local.as_f32_mut(), 1.0, lm_t, lm_x_q8);

        // Batched GPU Top-32 logits (~10 us for all rows in 1 launch; slot 0 is exact argmax!)
        unsafe {
            if compute_all_logits {
                q4_topk32_batch_f32(
                    self.logits_local.as_f32(),
                    self.argmax_tmp_vals.as_f32_mut(),
                    self.argmax_tmp_idxs.as_i32_mut(),
                    self.argmax_val.as_f32_mut(),
                    self.argmax_idx.as_i32_mut(),
                    self.weights.vocab_local as i32,
                    self.weights.vocab_offset as i32,
                    lm_t as i32,
                    s,
                );
            } else {
                let last_logit_row = self.logits_local.as_f32().add((lm_t - 1) * self.weights.vocab_local);
                q4_topk32_batch_f32(
                    last_logit_row,
                    self.argmax_tmp_vals.as_f32_mut(),
                    self.argmax_tmp_idxs.as_i32_mut(),
                    self.argmax_val.as_f32_mut(),
                    self.argmax_idx.as_i32_mut(),
                    self.weights.vocab_local as i32,
                    self.weights.vocab_offset as i32,
                    1,
                    s,
                );
            }
        }

        Ok(())
    }

    /// Execute MTP single-layer forward pass for `n_tokens` (CUDA-Graph capturable for both draft & KV sync).
    fn enqueue_mtp_forward(
        &self,
        cfg: &Qwen4Config,
        n_tokens: usize,
        peer: Option<&PeerPointers>,
        use_h_batch: bool,
        compute_logits: bool,
        has_emb_override: bool,
        use_mrope: bool,
        greedy_argmax_only: bool,
    ) -> Result<()> {
        let Some(mtp) = &self.weights.mtp else {
            bail!("MTP weights not loaded");
        };
        let s = self.stream.raw;
        let hc_dim = cfg.hc_count * cfg.n_embd;
        let h_in = if use_h_batch {
            self.mtp_h_batch.as_ref().unwrap()
        } else {
            self.mtp_h_cur.as_ref().unwrap()
        };
        let e_buf = self.mtp_e_buf.as_ref().unwrap();
        let eh_buf = self.mtp_eh_concat.as_ref().unwrap();
        let mpos_dev = self.mtp_pos_dev.as_ref().unwrap();

        unsafe {
            q4_cuda_set_device(self.dev);

            // 1. Token embed [T, 2048]
            match &self.weights.tok_embd {
                GpuMatrix::Q8Soa { qs, ds, .. } => {
                    q4_embed_q8_0(qs.as_i8(), ds.as_u16(), self.tok_ids_dev.as_i32(), e_buf.as_f32_mut(), cfg.n_embd as i32, 1, n_tokens as i32, s);
                }
                GpuMatrix::NvFp4 { qs, scales, tensor_scale, .. } => {
                    q4_embed_nvfp4(qs.ptr as *const u8, scales.ptr as *const u8, *tensor_scale, self.tok_ids_dev.as_i32(), e_buf.as_f32_mut(), cfg.n_embd as i32, 1, n_tokens as i32, s);
                }
                GpuMatrix::Bf16 { data, .. } => {
                    q4_embed_bf16(data.as_u16(), self.tok_ids_dev.as_i32(), e_buf.as_f32_mut(), cfg.n_embd as i32, 1, n_tokens as i32, s);
                }
                GpuMatrix::Iq4Nl { data, .. } => {
                    q4_embed_iq4_nl(data.ptr as *const u8, self.tok_ids_dev.as_i32(), e_buf.as_f32_mut(), cfg.n_embd as i32, 1, n_tokens as i32, s);
                }
                GpuMatrix::Q5K { data, .. } => {
                    q4_embed_q5_k(data.ptr as *const u8, self.tok_ids_dev.as_i32(), e_buf.as_f32_mut(), cfg.n_embd as i32, 1, n_tokens as i32, s);
                }
                _ => bail!("unsupported tok_embd type"),
            }
            if has_emb_override {
                q4_embed_override_hc_f32(
                    e_buf.as_f32_mut(),
                    self.emb_override_dev.as_f32(),
                    self.emb_override_mask_dev.as_i32(),
                    cfg.n_embd as i32,
                    1,
                    n_tokens as i32,
                    s,
                );
            }
            // 2. [rms_norm(e, enorm) ; grouped_rms_norm(h, hnorm)] -> [T, hc=4, 2*D]
            q4_mtp_concat_norm(
                e_buf.as_f32(), h_in.as_f32(),
                mtp.enorm.as_f32(), mtp.hnorm.as_f32(),
                eh_buf.as_f32_mut(),
                cfg.n_embd as i32, cfg.hc_count as i32, n_tokens as i32, cfg.rms_eps, s,
            );
        }
        // 3. eh_proj: [T*4, 4096] -> res_hc [T, 4, 2048]
        self.matmul(&mtp.eh_proj, eh_buf.as_f32(), self.res_hc.as_f32_mut(), 1.0, n_tokens * cfg.hc_count, false);

        // 4. Single full-attention QSA + MoE layer
        let want_mtp_attn_q8 = mtp.attn.wq.uses_q8_act();
        let mtp_attn_q8 = self.run_hc_mix(&mtp.hc_attn, false, want_mtp_attn_q8, cfg, n_tokens);
        self.run_full_attn_block(
            &mtp.attn,
            self.mtp_k_cache.as_ref().unwrap(),
            self.mtp_v_cache.as_ref().unwrap(),
            self.mtp_k_scales.as_ref().unwrap(),
            self.mtp_v_scales.as_ref().unwrap(),
            self.mtp_idx_k_raw.as_ref().unwrap(),
            self.mtp_idx_k_pool.as_ref().unwrap(),
            mpos_dev,
            cfg,
            n_tokens,
            4,
            mtp_attn_q8,
            use_mrope,
            None,
            !compute_logits,
        );
        if compute_logits {
            let post_mtp_attn = if let Some(p) = peer { HcPreCombine::P2p(p) } else { HcPreCombine::Local };
            let want_mtp_moe_q8 = !matches!(mtp.moe.gate_exps, GpuExpertMatrix::Bf16 { .. })
                || !matches!(mtp.moe.shexp_gate, GpuMatrix::Bf16 { .. });
            let mtp_moe_q8 = self.run_hc_mix_inner(&mtp.hc_ffn, false, want_mtp_moe_q8, post_mtp_attn, cfg, n_tokens);
            self.run_moe_router(&mtp.moe, cfg, n_tokens);
            self.run_moe_gpu_only(&mtp.moe, cfg, n_tokens, mtp_moe_q8);
            if let Some(p) = peer {
                unsafe {
                    q4_p2p_allreduce_hc_combine_f32(
                        self.block_out.as_f32_mut(), self.res_hc.as_f32_mut(), self.hc_inj.as_f32(),
                        self.p2p_flag.as_u32_mut(), p.flag, self.p2p_seq.as_u32_mut(),
                        cfg.n_embd as i32, cfg.hc_count as i32, n_tokens as i32, s,
                    );
                }
            } else {
                unsafe {
                    q4_hc_combine(self.res_hc.as_f32_mut(), self.block_out.as_f32(), self.hc_inj.as_f32(), cfg.n_embd as i32, cfg.hc_count as i32, n_tokens as i32, s);
                }
            }
            // Updated residual feeds next chained MTP draft step!
            let h_cur = self.mtp_h_cur.as_ref().unwrap();
            unsafe {
                let last_ptr = (self.res_hc.ptr as *const u8).add((n_tokens - 1) * hc_dim * 4) as *const c_void;
                q4_cuda_memcpy_d2d(h_cur.ptr, last_ptr, hc_dim * 4, s);
            }

            // 5. MTP hc_head + fast draft output_shard (NVFP4 shadow if available, else shared output_shard) + argmax
            let mtp_lm = self.weights.mtp_output_shard.as_ref().unwrap_or(&self.weights.output_shard);
            let want_mtp_lm_q8 = n_tokens == 1 && mtp_lm.uses_q8_act();
            let mtp_lm_q8 = self.run_hc_mix(&mtp.hc_head, true, want_mtp_lm_q8, cfg, n_tokens);
            self.matmul(mtp_lm, self.cur.as_f32(), self.logits_local.as_f32_mut(), 1.0, 1, mtp_lm_q8);
            unsafe {
                if greedy_argmax_only {
                    q4_argmax_f32(
                        self.logits_local.as_f32(),
                        self.argmax_tmp_vals.as_f32_mut(),
                        self.argmax_tmp_idxs.as_i32_mut(),
                        self.argmax_val.as_f32_mut(),
                        self.argmax_idx.as_i32_mut(),
                        self.weights.vocab_local as i32,
                        self.weights.vocab_offset as i32,
                        s,
                    );
                } else {
                    q4_topk32_batch_f32(
                        self.logits_local.as_f32(),
                        self.argmax_tmp_vals.as_f32_mut(),
                        self.argmax_tmp_idxs.as_i32_mut(),
                        self.argmax_val.as_f32_mut(),
                        self.argmax_idx.as_i32_mut(),
                        self.weights.vocab_local as i32,
                        self.weights.vocab_offset as i32,
                        1,
                        s,
                    );
                }
            }
        }
        Ok(())
    }
}

pub struct Qwen4Engine {
    pub cfg: Qwen4Config,
    pub opts: EngineOptions,
    pub gpu_expert_limit: usize,
    pub ple_table: Option<PleTable>,
    pub cpu_experts: Vec<CpuExpertStorage>,
    pub vision: Option<crate::vision::VisionEncoder>,
    gpus: Vec<GpuRuntime>,
    peer_ptrs: Vec<Option<PeerPointers>>,
    history_tokens: Vec<i32>,
    ple_buf_host: Vec<f32>,
    pos: usize,
    mtp_pos: usize,
    rope_delta: i32,
    // 2-level Hybrid Prefix Cache: active VRAM KV + recurrent checkpoints + multi-session host RAM LRU
    active_tokens: Vec<i32>,
    active_history_tokens: Vec<i32>,
    active_checkpoints: Vec<PrefixCheckpoint>,
    saved_sessions: Vec<ArchivedSession>,
    cache_lru_seq: u64,
    cache_hits: u64,
    ram_session_hits: u64,
    total_saved_tokens: u64,
}

impl Qwen4Engine {
    pub fn load(model_path: &Path, mut opts: EngineOptions) -> Result<(Self, crate::tokenizer::Qwen4Tokenizer)> {
        let t0 = Instant::now();
        let avail_gpus = unsafe { q4_cuda_device_count() } as usize;
        if avail_gpus == 0 {
            bail!("no CUDA GPUs detected");
        }
        if opts.num_gpus == 0 || opts.num_gpus > avail_gpus || opts.num_gpus > 2 {
            bail!("requested {} GPUs, available {} (supported: 1 or 2)", opts.num_gpus, avail_gpus);
        }
        if opts.num_gpus == 2 {
            let e = unsafe { q4_cuda_enable_p2p(0, 1) };
            if e != 0 {
                bail!("failed to enable CUDA P2P between GPU 0 and GPU 1: err {}", e);
            }
        }

        let (nvfp4_file, gguf) = if NvFp4ModelFile::is_nvfp4_file(model_path) {
            eprintln!("[engine] Opening NVFP4 model {}...", model_path.display());
            let nv = NvFp4ModelFile::open(model_path)?;
            let src_gguf = Path::new(&nv.manifest.source_gguf);
            eprintln!("[engine] Loading metadata/tokenizer/PLE from {}...", src_gguf.display());
            let gg = GgufModelFiles::open(src_gguf)?;
            (Some(nv), gg)
        } else {
            eprintln!("[engine] Opening GGUF {}...", model_path.display());
            (None, GgufModelFiles::open(model_path)?)
        };
        let cfg = Qwen4Config::from_gguf(&gguf)?;
        let tokenizer = crate::tokenizer::Qwen4Tokenizer::from_gguf(&gguf)?;

        let tensor_src = match &nvfp4_file {
            Some(nv) => TensorSource::NvFp4(nv),
            None => TensorSource::Gguf(&gguf),
        };

        let (mtp_nvfp4, mtp_gguf) = if let Some(mp) = &opts.mtp_path {
            if NvFp4ModelFile::is_nvfp4_file(mp) {
                eprintln!("[engine] Opening MTP NVFP4 sidecar {}...", mp.display());
                (Some(NvFp4ModelFile::open(mp)?), None)
            } else {
                eprintln!("[engine] Opening MTP GGUF sidecar {}...", mp.display());
                (None, Some(GgufModelFiles::open(mp)?))
            }
        } else {
            (None, None)
        };
        let mtp_prefix = format!("blk.{}.", cfg.n_layers);
        let mtp_eh_name = format!("blk.{}.nextn.eh_proj.weight", cfg.n_layers);
        let has_embedded_nvfp4_mtp = mtp_nvfp4.is_none()
            && mtp_gguf.is_none()
            && opts.mtp_draft_steps > 0
            && nvfp4_file
                .as_ref()
                .map(|n| n.manifest.tensors.contains_key(&mtp_eh_name))
                .unwrap_or(false);
        let has_embedded_mtp = mtp_nvfp4.is_none()
            && mtp_gguf.is_none()
            && opts.mtp_draft_steps > 0
            && nvfp4_file.is_none()
            && gguf.tensors.contains_key(&mtp_eh_name);
        let mtp_src: Option<TensorSource> = match (&mtp_nvfp4, &mtp_gguf) {
            (Some(nv), _) => Some(TensorSource::NvFp4(nv)),
            (_, Some(gg)) => Some(TensorSource::Gguf(gg)),
            _ if has_embedded_nvfp4_mtp => {
                eprintln!("[engine] Using embedded MTP layer blk.{} from NVFP4!", cfg.n_layers);
                Some(TensorSource::NvFp4(nvfp4_file.as_ref().unwrap()))
            }
            _ if has_embedded_mtp => {
                eprintln!("[engine] Using embedded MTP layer blk.{} from GGUF!", cfg.n_layers);
                Some(TensorSource::Gguf(&gguf))
            }
            _ => None,
        };
        if mtp_src.is_some() && opts.mtp_draft_steps == 0 {
            opts.mtp_draft_steps = 2;
        }
        let mtp_reserve_gib = if mtp_nvfp4.is_some() || has_embedded_nvfp4_mtp {
            let nv = mtp_nvfp4.as_ref().or(nvfp4_file.as_ref()).unwrap();
            let mut b = 0u64;
            for (name, e) in &nv.manifest.tensors {
                if name.starts_with(&mtp_prefix) {
                    b += e.qs_bytes + e.scales_bytes;
                }
            }
            let gib = (b as f64 / (1024.0 * 1024.0 * 1024.0)).max(0.60);
            (gib + 0.10) / opts.num_gpus as f64
        } else if let Some(gg) = mtp_gguf.as_ref().or(if has_embedded_mtp { Some(&gguf) } else { None }) {
            let mut b = 0usize;
            for (name, info) in &gg.tensors {
                if name.starts_with(&mtp_prefix) {
                    b += info.nbytes;
                }
            }
            let gib = (b as f64 / (1024.0 * 1024.0 * 1024.0)).max(0.60);
            (gib + 0.15) / opts.num_gpus as f64
        } else {
            0.0
        };
        let vision_zero_copy = opts.num_gpus == 1;
        let vision_reserve_gib = if opts.mmproj_path.is_some() { if vision_zero_copy { 0.08 } else { 0.95 } } else { 0.0 };
        let n_fa_layers = cfg.is_recurrent.iter().filter(|&&r| !r).count() + usize::from(mtp_src.is_some());
        let kv_heads_loc = (cfg.n_kv_heads / opts.num_gpus).max(1);
        let kv_data_bytes_per_tok = n_fa_layers * (2 * kv_heads_loc * (cfg.head_dim + 2));
        let kv_pool_bytes_per_tok = n_fa_layers * ((cfg.indexer_head_dim * 2) / 4);
        let kv_data_gib = (opts.max_seq as f64 * kv_data_bytes_per_tok as f64) / (1024.0 * 1024.0 * 1024.0);
        let kv_pool_gib = (opts.max_seq as f64 * kv_pool_bytes_per_tok as f64) / (1024.0 * 1024.0 * 1024.0);
        let kv_total_gib = kv_data_gib + kv_pool_gib;
        // Base vram_budget_gib (21.8 default) already reserves ~1.6 GiB for CUDA/scratch/baseline KV;
        // compute exact effective trunk-weight budget from 23.3 GiB usable per 24 GiB GPU, while respecting larger explicit budgets (32/48/80 GiB GPUs).
        let total_usable_gib = if opts.vram_budget_gib <= 22.0 {
            (opts.vram_budget_gib + 1.5).min(23.5)
        } else {
            opts.vram_budget_gib
        };
        let eff_budget_vram_kv = total_usable_gib - mtp_reserve_gib - vision_reserve_gib - kv_total_gib;
        let gpu_lim_vram_kv = compute_gpu_expert_limit(
            &tensor_src,
            &cfg,
            opts.num_gpus,
            eff_budget_vram_kv,
            opts.gpu_experts_override,
        )?;
        // Qwen4 QSA only reads <=2048 sparse KV tokens/layer regardless of total context length!
        // If VRAM KV at large max_seq (e.g. 384K-1M on 1x 24 GiB GPU) would evict GPU experts,
        // automatically place K/V caches in Zero-Copy Pinned DDR5 while keeping QSA Pool Indexer
        // and 256/256 experts 100% resident in fast VRAM (full CUDA Graphs + MTP preserved!).
        let eff_budget_zc_kv = total_usable_gib - mtp_reserve_gib - vision_reserve_gib - kv_pool_gib;
        let gpu_lim_zc_kv = compute_gpu_expert_limit(
            &tensor_src,
            &cfg,
            opts.num_gpus,
            eff_budget_zc_kv,
            opts.gpu_experts_override,
        )?;
        let (gpu_expert_limit, kv_zero_copy) = if gpu_lim_vram_kv < cfg.n_experts
            && gpu_lim_zc_kv > gpu_lim_vram_kv
            && opts.gpu_experts_override.is_none()
        {
            (gpu_lim_zc_kv, true)
        } else {
            (gpu_lim_vram_kv, false)
        };
        eprintln!(
            "[engine] Qwen4-35B-A3B ({}): {}L (30 DeltaNet + 10 QSA), {}x GPU(s), vram_experts={}/{}, overflow_experts={}/layer, max_seq={}, KV={}",
            if nvfp4_file.is_some() { "NVFP4" } else { "GGUF" },
            cfg.n_layers,
            opts.num_gpus,
            gpu_expert_limit,
            cfg.n_experts,
            cfg.n_experts - gpu_expert_limit,
            opts.max_seq,
            if kv_zero_copy {
                format!("Zero-Copy DDR5 ({:.2} GiB RAM + {:.2} GiB VRAM QSA pools)", kv_data_gib, kv_pool_gib)
            } else {
                format!("VRAM ({:.2} GiB)", kv_total_gib)
            },
        );

        let shard_arcs: Vec<Arc<Mmap>> = gguf
            .shard_paths
            .iter()
            .map(|p| {
                let f = std::fs::File::open(p)?;
                let m = unsafe { Mmap::map(&f)? };
                Ok(Arc::new(m))
            })
            .collect::<Result<Vec<_>>>()?;
        let ple_table = PleTable::new(&gguf, &shard_arcs, &cfg)?;
        if ple_table.is_some() {
            if let Ok(pinfo) = gguf.tensor_info("per_layer_token_embd.weight") {
                if let Some(ple_path) = gguf.shard_paths.get(pinfo.shard_idx).cloned() {
                    let ple_off = pinfo.data_offset as u64;
                    let ple_len = pinfo.nbytes;
                    std::thread::spawn(move || {
                        let t_pw = Instant::now();
                        if let Ok(mut f) = std::fs::File::open(&ple_path) {
                            use std::io::{Read, Seek, SeekFrom};
                            if f.seek(SeekFrom::Start(ple_off)).is_ok() {
                                let mut buf = vec![0u8; 4 * 1024 * 1024];
                                let mut rem = ple_len;
                                let mut total = 0usize;
                                while rem > 0 {
                                    let want = rem.min(buf.len());
                                    match f.read(&mut buf[..want]) {
                                        Ok(0) | Err(_) => break,
                                        Ok(n) => {
                                            total += n;
                                            rem -= n;
                                        }
                                    }
                                }
                                eprintln!(
                                    "[engine] Pre-warmed PLE tensor ({:.2} GiB) into RAM page cache in {:.2}s",
                                    total as f64 / (1024.0 * 1024.0 * 1024.0),
                                    t_pw.elapsed().as_secs_f64()
                                );
                            }
                        }
                    });
                }
            }
        }

        let mut gpus: Vec<GpuRuntime> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..opts.num_gpus)
                .map(|rank| {
                    let src_ref = &tensor_src;
                    let cfg_ref = &cfg;
                    let mtp_ref = mtp_src.as_ref();
                    let world = opts.num_gpus;
                    let max_seq = opts.max_seq;
                    s.spawn(move || {
                        GpuRuntime::new(
                            src_ref, cfg_ref, rank, world, rank as i32, max_seq, gpu_expert_limit, mtp_ref, kv_zero_copy,
                        )
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect::<Result<Vec<_>>>()
        })?;

        let peer_ptrs = if opts.num_gpus == 2 {
            let p0 = PeerPointers { flag: gpus[1].p2p_flag.as_u32_mut() };
            let p1 = PeerPointers { flag: gpus[0].p2p_flag.as_u32_mut() };
            vec![Some(p0), Some(p1)]
        } else {
            vec![None]
        };

        let cpu_experts = if gpu_expert_limit < cfg.n_experts {
            eprintln!("[engine] Preparing {} overflow experts/layer (Zero-Copy UVA for K-Quant / AVX-512 for Q8/BF16)...", cfg.n_experts - gpu_expert_limit);
            build_cpu_experts(&gguf, &cfg, gpu_expert_limit)?
        } else {
            (0..cfg.n_layers).map(|_| CpuExpertStorage::None).collect()
        };

        let total_vram_gib: Vec<f64> = gpus
            .iter()
            .map(|g| g.weights.total_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0))
            .collect();
        let load_time_s = t0.elapsed().as_secs_f64();
        unsafe {
            q4_cuda_set_device(gpus[0].dev);
            let mut free_b = 0usize;
            let mut total_b = 0usize;
            if q4_cuda_mem_info(&mut free_b, &mut total_b) == 0 {
                let free_gib = free_b as f64 / (1024.0 * 1024.0 * 1024.0);
                let total_gib = total_b as f64 / (1024.0 * 1024.0 * 1024.0);
                let stage_info = if gpus[0].kv_stage_max_seq > 0 {
                    let stage_gib = (gpus[0].kv_stage_k.as_ref().map(|b| b.bytes).unwrap_or(0) * 2
                        + gpus[0].kv_stage_k_scales.as_ref().map(|b| b.bytes).unwrap_or(0) * 2) as f64
                        / (1024.0 * 1024.0 * 1024.0);
                    format!(" | KV prefill VRAM stage: {:.2} GiB (@ {})", stage_gib, gpus[0].kv_stage_max_seq)
                } else {
                    String::new()
                };
                eprintln!(
                    "[engine] Loaded in {:.2}s | VRAM weights/GPU: {:?} GiB | GPU0 free: {:.2}/{:.2} GiB | PLE: {} | CUDA Graphs: {} | TC Prefill: {}{}",
                    load_time_s,
                    total_vram_gib.iter().map(|v| format!("{:.2}", v)).collect::<Vec<_>>(),
                    free_gib,
                    total_gib,
                    if ple_table.is_some() { "RAM mmap" } else { "none" },
                    opts.use_cuda_graphs && !cpu_experts.iter().any(|c| c.has_cpu_experts()),
                    gpus[0].w_bf16_scratch.is_some(),
                    stage_info,
                );
                #[cfg(windows)]
                if free_gib < 0.50 {
                    eprintln!(
                        "[engine] WARNING: Only {:.2} GiB free VRAM on Windows WDDM — desktop compositor may cause paging spikes; consider --max-seq 131072 or 65536.",
                        free_gib
                    );
                }
            } else {
                eprintln!(
                    "[engine] Loaded in {:.2}s | VRAM weights/GPU: {:?} GiB | PLE: {} | CUDA Graphs: {}",
                    load_time_s,
                    total_vram_gib.iter().map(|v| format!("{:.2}", v)).collect::<Vec<_>>(),
                    if ple_table.is_some() { "RAM mmap" } else { "none" },
                    opts.use_cuda_graphs && !cpu_experts.iter().any(|c| c.has_cpu_experts()),
                );
            }
        }

        let vision = if let Some(vp) = &opts.mmproj_path {
            Some(crate::vision::VisionEncoder::load(vp, 0, vision_zero_copy)?)
        } else {
            None
        };

        // Make sure unused mut warning doesn't fire
        let _ = &mut gpus;

        let ple_buf_cap = MAX_BATCH * cfg.n_embd;
        Ok((
            Self {
                cfg,
                opts,
                gpu_expert_limit,
                ple_table,
                cpu_experts,
                vision,
                gpus,
                peer_ptrs,
                history_tokens: Vec::new(),
                ple_buf_host: vec![0f32; ple_buf_cap],
                pos: 0,
                mtp_pos: 0,
                rope_delta: 0,
                active_tokens: Vec::new(),
                active_history_tokens: Vec::new(),
                active_checkpoints: Vec::new(),
                saved_sessions: Vec::new(),
                cache_lru_seq: 0,
                cache_hits: 0,
                ram_session_hits: 0,
                total_saved_tokens: 0,
            },
            tokenizer,
        ))
    }

    pub fn from_synthetic(
        cfg: Qwen4Config,
        shards: Vec<GpuShardWeights>,
        cpu_experts: Vec<CpuExpertStorage>,
        num_gpus: usize,
        max_seq: usize,
        gpu_expert_limit: usize,
        use_cuda_graphs: bool,
    ) -> Result<Self> {
        let gpus: Vec<GpuRuntime> = shards
            .into_iter()
            .enumerate()
            .map(|(rank, weights)| {
                let dev = rank as i32;
                let stream = CudaStream::new(dev)?;
                let cublas = CublasHandle::new(dev, &stream)?;
                GpuRuntime::from_weights(&cfg, rank, num_gpus, dev, max_seq, stream, cublas, weights, false)
            })
            .collect::<Result<Vec<_>>>()?;
        let peer_ptrs = if num_gpus == 2 {
            vec![
                Some(PeerPointers { flag: gpus[1].p2p_flag.as_u32_mut() }),
                Some(PeerPointers { flag: gpus[0].p2p_flag.as_u32_mut() }),
            ]
        } else {
            vec![None]
        };
        let opts = EngineOptions {
            num_gpus,
            max_seq,
            use_cuda_graphs,
            ..Default::default()
        };
        let ple_buf_cap = MAX_BATCH * cfg.n_embd;
        Ok(Self {
            cfg,
            opts,
            gpu_expert_limit,
            ple_table: None,
            cpu_experts,
            vision: None,
            gpus,
            peer_ptrs,
            history_tokens: Vec::new(),
            ple_buf_host: vec![0f32; ple_buf_cap],
            pos: 0,
            mtp_pos: 0,
            rope_delta: 0,
            active_tokens: Vec::new(),
            active_history_tokens: Vec::new(),
            active_checkpoints: Vec::new(),
            saved_sessions: Vec::new(),
            cache_lru_seq: 0,
            cache_hits: 0,
            ram_session_hits: 0,
            total_saved_tokens: 0,
        })
    }

    fn reset_active_state(&mut self) -> Result<()> {
        self.history_tokens.clear();
        self.pos = 0;
        self.mtp_pos = 0;
        self.rope_delta = 0;
        self.active_tokens.clear();
        self.active_history_tokens.clear();
        self.active_checkpoints.clear();
        for g in &mut self.gpus {
            g.reset_kv_and_state()?;
        }
        Ok(())
    }

    pub fn reset(&mut self) -> Result<()> {
        self.saved_sessions.clear();
        self.reset_active_state()
    }

    pub fn has_mtp(&self) -> bool {
        self.gpus[0].weights.mtp.is_some()
    }

    pub fn cache_summary(&self) -> PrefixCacheSummary {
        let archived_bytes = self.saved_sessions.iter().map(|s| s.approx_bytes).sum();
        PrefixCacheSummary {
            active_tokens: self.active_tokens.len(),
            active_checkpoints: self.active_checkpoints.len(),
            archived_sessions: self.saved_sessions.len(),
            archived_bytes,
            cache_hits: self.cache_hits,
            ram_session_hits: self.ram_session_hits,
            total_saved_tokens: self.total_saved_tokens,
        }
    }

    fn capture_checkpoint(&mut self, pinned: bool) -> Result<()> {
        let pos = self.pos;
        if pos == 0 {
            return Ok(());
        }
        if let Some(last) = self.active_checkpoints.last_mut() {
            if last.pos == pos {
                if pinned {
                    last.pinned = true;
                }
                return Ok(());
            }
        }
        let gpus_ref = &self.gpus;
        let gpu_states: Vec<GpuRecurrentState> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(gpus_ref.len());
            for g in gpus_ref {
                handles.push(scope.spawn(move || g.capture_recurrent_state()));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect::<Result<Vec<_>>>()
        })?;
        self.active_checkpoints.push(PrefixCheckpoint {
            pos,
            mtp_pos: self.mtp_pos,
            rope_delta: self.rope_delta,
            pinned,
            gpu_states,
        });
        // Adaptively prune checkpoints to strictly stay <= MAX_ACTIVE_CHECKPOINTS while always
        // preserving earliest, pinned system/tools boundaries, and the last 4 checkpoints.
        if self.active_checkpoints.len() > MAX_ACTIVE_CHECKPOINTS {
            let positions: Vec<usize> = self.active_checkpoints.iter().map(|c| c.pos).collect();
            let pins: Vec<bool> = self.active_checkpoints.iter().map(|c| c.pinned).collect();
            let keep_idxs = select_kept_checkpoint_indices(&positions, &pins, MAX_ACTIVE_CHECKPOINTS, 4);
            let mut keep_mask = vec![false; self.active_checkpoints.len()];
            for i in keep_idxs {
                keep_mask[i] = true;
            }
            let mut idx = 0usize;
            self.active_checkpoints.retain(|_| {
                let k = keep_mask[idx];
                idx += 1;
                k
            });
        }
        Ok(())
    }

    fn restore_gpu_states_slice(gpus: &[GpuRuntime], states: &[GpuRecurrentState]) -> Result<()> {
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(gpus.len());
            for (g, st) in gpus.iter().zip(states.iter()) {
                handles.push(scope.spawn(move || g.restore_recurrent_state(st)));
            }
            for h in handles {
                h.join().unwrap()?;
            }
            Ok::<(), anyhow::Error>(())
        })
    }

    fn push_archived_session(&mut self, archived: ArchivedSession) {
        // Drop any older archived session that is a prefix (or duplicate) of the newly archived session
        // so growing sessions replace their stale snapshots instead of duplicating gigabytes in DDR5.
        self.saved_sessions.retain(|old| {
            !(old.tokens.len() <= archived.tokens.len()
                && archived.tokens.starts_with(&old.tokens))
        });
        self.saved_sessions.push(archived);

        let max_bytes = max_archived_bytes();
        while self.saved_sessions.len() > MAX_ARCHIVED_SESSIONS
            || self.saved_sessions.iter().map(|s| s.approx_bytes).sum::<usize>() > max_bytes
        {
            if self.saved_sessions.len() <= 1 {
                break;
            }
            if let Some((evict_idx, _)) = self
                .saved_sessions
                .iter()
                .enumerate()
                .min_by_key(|(_, s)| s.last_used_seq)
            {
                self.saved_sessions.remove(evict_idx);
            } else {
                break;
            }
        }
    }

    /// Snapshot the current active GPU KV + compacted checkpoints into host DDR5 RAM (`saved_sessions`).
    /// When `consume_active` is false, preserves `self.active_*` in place (used before truncating to a
    /// shared prefix when a subagent or second conversation branches off the active session!).
    fn snapshot_active_to_archive(&mut self, consume_active: bool) -> Result<()> {
        if self.active_tokens.len() < 128 || self.active_checkpoints.is_empty() {
            return Ok(());
        }
        let kv_len = self.active_tokens.len();
        let mtp_kv_len = self.active_checkpoints.last().map(|c| c.mtp_pos).unwrap_or(0);
        let cfg_ref = &self.cfg;
        let gpus_ref = &self.gpus;
        let gpu_kvs: Vec<GpuKvSnapshot> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(gpus_ref.len());
            for g in gpus_ref {
                handles.push(scope.spawn(move || g.capture_kv_snapshot(cfg_ref, kv_len, mtp_kv_len)));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect::<Result<Vec<_>>>()
        })?;

        let positions: Vec<usize> = self.active_checkpoints.iter().map(|c| c.pos).collect();
        let pins: Vec<bool> = self.active_checkpoints.iter().map(|c| c.pinned).collect();
        let keep_idxs = select_kept_checkpoint_indices(&positions, &pins, MAX_ARCHIVED_CHECKPOINTS, 4);

        let (tokens, history_tokens, checkpoints) = if consume_active {
            let mut keep_mask = vec![false; self.active_checkpoints.len()];
            for i in keep_idxs {
                keep_mask[i] = true;
            }
            let mut idx = 0usize;
            let mut cps = std::mem::take(&mut self.active_checkpoints);
            cps.retain(|_| {
                let k = keep_mask[idx];
                idx += 1;
                k
            });
            (
                std::mem::take(&mut self.active_tokens),
                std::mem::take(&mut self.active_history_tokens),
                cps,
            )
        } else {
            let cps: Vec<PrefixCheckpoint> = keep_idxs
                .into_iter()
                .map(|i| self.active_checkpoints[i].clone())
                .collect();
            (
                self.active_tokens.clone(),
                self.active_history_tokens.clone(),
                cps,
            )
        };

        let kv_bytes: usize = gpu_kvs.iter().map(|k| k.byte_len()).sum();
        let cp_bytes: usize = checkpoints.iter().map(|c| c.byte_len()).sum();
        let tok_bytes = (tokens.len() + history_tokens.len()) * std::mem::size_of::<i32>();
        let approx_bytes = kv_bytes + cp_bytes + tok_bytes;
        self.cache_lru_seq += 1;

        let archived = ArchivedSession {
            tokens,
            history_tokens,
            checkpoints,
            gpu_kvs,
            approx_bytes,
            last_used_seq: self.cache_lru_seq,
        };
        self.push_archived_session(archived);
        Ok(())
    }

    /// Try to reuse cached KV + recurrent state for `prompt_tokens`.
    /// Returns the number of prompt tokens satisfied from cache (`0 <= cached < prompt_tokens.len()`).
    fn prepare_prefix_cache(&mut self, cache_key_tokens: &[i32], real_prompt_tokens: &[i32]) -> Result<usize> {
        let max_reuse = cache_key_tokens.len().saturating_sub(1);
        if max_reuse == 0 {
            self.reset_active_state()?;
            return Ok(0);
        }

        let active_lcp = common_prefix_len(&self.active_tokens, cache_key_tokens).min(max_reuse);
        let active_cp_idx = self
            .active_checkpoints
            .iter()
            .enumerate()
            .rev()
            .find(|(_, cp)| cp.pos > 0 && cp.pos <= active_lcp)
            .map(|(idx, _)| idx);
        let active_best_pos = active_cp_idx
            .map(|idx| self.active_checkpoints[idx].pos)
            .unwrap_or(0);

        let mut best_arch: Option<(usize, usize, usize)> = None;
        for (si, sess) in self.saved_sessions.iter().enumerate() {
            let lcp = common_prefix_len(&sess.tokens, cache_key_tokens).min(max_reuse);
            if let Some((ci, cp)) = sess
                .checkpoints
                .iter()
                .enumerate()
                .rev()
                .find(|(_, cp)| cp.pos > 0 && cp.pos <= lcp)
            {
                if best_arch.map(|(_, _, p)| cp.pos > p).unwrap_or(true) {
                    best_arch = Some((si, ci, cp.pos));
                }
            }
        }
        let arch_best_pos = best_arch.map(|(_, _, p)| p).unwrap_or(0);

        if let Some(cp_idx) = active_cp_idx.filter(|_| active_best_pos >= arch_best_pos && active_best_pos > 0) {
            let cp_pos = self.active_checkpoints[cp_idx].pos;
            // CRITICAL for multi-agent / subagent interleaving: if a new branch shares only an earlier
            // prefix (e.g. 12K system prompt) and would discard a substantial session tail, archive
            // the active session to DDR5 RAM BEFORE truncating! Skip tiny 1-turn tail diffs.
            if should_archive_branch(self.active_tokens.len(), cp_pos) {
                let t_arch = Instant::now();
                let active_len = self.active_tokens.len();
                self.snapshot_active_to_archive(false)?;
                eprintln!(
                    "[cache] Archived diverged active session ({} tok -> fork @ {}, {} sessions / {:.0} MB in RAM) in {:.1}ms",
                    active_len,
                    cp_pos,
                    self.saved_sessions.len(),
                    self.saved_sessions.iter().map(|s| s.approx_bytes).sum::<usize>() as f64 / (1024.0 * 1024.0),
                    t_arch.elapsed().as_secs_f64() * 1000.0
                );
            }
            let cp_mtp_pos = self.active_checkpoints[cp_idx].mtp_pos;
            let cp_rope_delta = self.active_checkpoints[cp_idx].rope_delta;
            Self::restore_gpu_states_slice(&self.gpus, &self.active_checkpoints[cp_idx].gpu_states)?;
            self.active_checkpoints.truncate(cp_idx + 1);
            self.active_tokens.truncate(cp_pos);
            self.active_history_tokens.truncate(cp_pos);
            self.history_tokens.clear();
            self.history_tokens.extend_from_slice(&real_prompt_tokens[..cp_pos]);
            self.pos = cp_pos;
            self.mtp_pos = cp_mtp_pos;
            self.rope_delta = cp_rope_delta;
            self.cache_hits += 1;
            self.total_saved_tokens += cp_pos as u64;
            return Ok(cp_pos);
        }

        if let Some((si, ci, cp_pos)) = best_arch {
            let t_swap = Instant::now();
            let mut sess = self.saved_sessions.remove(si);
            let keep_archived_copy = should_archive_branch(sess.tokens.len(), cp_pos);
            self.snapshot_active_to_archive(true)?;
            let cp_mtp_pos = sess.checkpoints[ci].mtp_pos;
            let cp_rope_delta = sess.checkpoints[ci].rope_delta;
            let cfg_ref = &self.cfg;
            let gpus_ref = &self.gpus;
            let kvs_ref = &sess.gpu_kvs;
            let states_ref = &sess.checkpoints[ci].gpu_states;
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(gpus_ref.len());
                for ((g, kv), st) in gpus_ref.iter().zip(kvs_ref.iter()).zip(states_ref.iter()) {
                    handles.push(scope.spawn(move || -> Result<()> {
                        g.restore_kv_snapshot(cfg_ref, kv, cp_pos, cp_mtp_pos)?;
                        g.restore_recurrent_state(st)?;
                        Ok(())
                    }));
                }
                for h in handles {
                    h.join().unwrap()?;
                }
                Ok::<(), anyhow::Error>(())
            })?;
            if keep_archived_copy {
                // Forking from an early prefix of a long archived session: keep the full archived
                // session intact in DDR5 RAM while activating only `[0..cp_pos]`!
                self.active_tokens = sess.tokens[..cp_pos].to_vec();
                self.active_history_tokens = sess.history_tokens[..cp_pos].to_vec();
                self.active_checkpoints = sess.checkpoints[..=ci].to_vec();
                self.cache_lru_seq += 1;
                sess.last_used_seq = self.cache_lru_seq;
                self.saved_sessions.push(sess);
            } else {
                sess.checkpoints.truncate(ci + 1);
                sess.tokens.truncate(cp_pos);
                sess.history_tokens.truncate(cp_pos);
                self.active_tokens = sess.tokens;
                self.active_history_tokens = sess.history_tokens;
                self.active_checkpoints = sess.checkpoints;
            }
            self.history_tokens.clear();
            self.history_tokens.extend_from_slice(&real_prompt_tokens[..cp_pos]);
            self.pos = cp_pos;
            self.mtp_pos = cp_mtp_pos;
            self.rope_delta = cp_rope_delta;
            self.cache_hits += 1;
            self.ram_session_hits += 1;
            self.total_saved_tokens += cp_pos as u64;
            eprintln!(
                "[cache] RAM session hit: restored {} tok in {:.1}ms ({} sessions / {:.0} MB in RAM)",
                cp_pos,
                t_swap.elapsed().as_secs_f64() * 1000.0,
                self.saved_sessions.len(),
                self.saved_sessions.iter().map(|s| s.approx_bytes).sum::<usize>() as f64 / (1024.0 * 1024.0)
            );
            return Ok(cp_pos);
        }

        // Complete miss: archive current session if valuable, then reset
        self.snapshot_active_to_archive(true)?;
        self.reset_active_state()?;
        Ok(0)
    }

    pub fn can_use_cuda_graph(&self) -> bool {
        self.opts.use_cuda_graphs && !self.cpu_experts.iter().any(|c| c.has_cpu_experts())
    }

    /// Run a forward batch of `tokens` (length 1..=MAX_BATCH) and advance sequence position.
    /// If `want_full_logits` is true, returns full vocab logits `[n_vocab]` for the last token;
    /// otherwise returns the greedy argmax token directly (zero 1MB logits D2H copy!).
    pub fn forward_batch(
        &mut self,
        tokens: &[i32],
        want_full_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>)> {
        let n_tokens = tokens.len();
        assert!(n_tokens >= 1 && n_tokens <= MAX_BATCH);
        if self.pos + n_tokens >= self.opts.max_seq {
            bail!("context overflow: pos {} + {} >= max_seq {}", self.pos, n_tokens, self.opts.max_seq);
        }

        // Gather PLE n-gram embeddings on CPU (zero heap allocation via preallocated ple_buf_host!)
        let ple_dim = self.cfg.n_embd;
        let ple_slice_len = n_tokens * ple_dim;
        let ple_buf_slice = &mut self.ple_buf_host[..ple_slice_len];
        if let Some(ple) = &self.ple_table {
            ple.gather_batch(&self.history_tokens, tokens, ple_buf_slice)?;
        } else {
            ple_buf_slice.fill(0.0);
        }

        let start_pos = self.pos as i32;
        let use_graph = n_tokens <= 4 && self.can_use_cuda_graph();

        if use_graph {
            let need_cap = if n_tokens == 1 {
                self.gpus[0].decode_graph.is_none()
            } else {
                self.gpus[0].verify_graphs[n_tokens].is_none()
            };
            if need_cap {
                for (rank, g) in self.gpus.iter_mut().enumerate() {
                    unsafe {
                        q4_cuda_set_device(g.dev);
                        if q4_cuda_graph_begin(g.stream.raw).is_null() {
                            bail!("cudaStreamBeginCapture failed on GPU {}", g.dev);
                        }
                    }
                    g.enqueue_trunk_forward(&self.cfg, n_tokens, self.peer_ptrs[rank].as_ref(), &self.cpu_experts, false, false, false, None)?;
                    let exec = unsafe { q4_cuda_graph_end(g.stream.raw) };
                    if exec.is_null() {
                        bail!("cudaStreamEndCapture/Instantiate failed on GPU {}", g.dev);
                    }
                    let ge = CudaGraphExec { dev: g.dev, raw: exec };
                    if n_tokens == 1 {
                        g.decode_graph = Some(ge);
                    } else {
                        g.verify_graphs[n_tokens] = Some(ge);
                    }
                }
            }
        }

        let rank_results: Vec<(f32, i32)> = if use_graph {
            // Single-thread async CUDA Graph launch: zero OS thread spawn & <3us GPU lockstep!
            for g in self.gpus.iter_mut() {
                unsafe {
                    q4_cuda_set_device(g.dev);
                    g.h_tok_ids.as_slice_mut::<i32>(n_tokens).copy_from_slice(tokens);
                    g.h_pos.as_slice_mut::<i32>(1)[0] = start_pos;
                    g.h_ple_emb.as_slice_mut::<f32>(n_tokens * ple_dim).copy_from_slice(&self.ple_buf_host[..n_tokens * ple_dim]);

                    q4_cuda_memcpy_h2d(g.tok_ids_dev.ptr, g.h_tok_ids.ptr, n_tokens * 4, g.stream.raw);
                    g.h_rope_delta.as_slice_mut::<i32>(1)[0] = self.rope_delta;
                    q4_cuda_memcpy_h2d(g.pos_dev.ptr, g.h_pos.ptr, 4, g.stream.raw);
                    q4_cuda_memcpy_h2d(g.rope_delta_dev.ptr, g.h_rope_delta.ptr, 4, g.stream.raw);
                    q4_cuda_memcpy_h2d(g.ple_emb.ptr, g.h_ple_emb.ptr, n_tokens * ple_dim * 4, g.stream.raw);
                    let ge = if n_tokens == 1 {
                        g.decode_graph.as_ref().unwrap()
                    } else {
                        g.verify_graphs[n_tokens].as_ref().unwrap()
                    };
                    let e = q4_cuda_graph_launch(ge.raw, g.stream.raw);
                    if e != 0 { bail!("cudaGraphLaunch failed: {}", e); }
                    q4_cuda_memcpy_d2h(g.h_argmax_val.ptr, g.argmax_val.ptr, TOPK_LOGITS * 4, g.stream.raw);
                    q4_cuda_memcpy_d2h(g.h_argmax_idx.ptr, g.argmax_idx.ptr, TOPK_LOGITS * 4, g.stream.raw);
                    if want_full_logits {
                        q4_cuda_memcpy_d2h(g.h_logits.ptr, g.logits_local.ptr, g.weights.vocab_local * 4, g.stream.raw);
                    }
                }
            }
            let mut out = Vec::with_capacity(self.gpus.len());
            for g in self.gpus.iter() {
                g.stream.sync()?;
                out.push((g.h_argmax_val.as_slice::<f32>(1)[0], g.h_argmax_idx.as_slice::<i32>(1)[0]));
            }
            out
        } else if self.gpus.len() == 1 {
            // Single-GPU direct enqueue: zero OS thread spawn overhead on prefill!
            let g = &mut self.gpus[0];
            let ple_slice = &self.ple_buf_host[..n_tokens * ple_dim];
            unsafe {
                q4_cuda_set_device(g.dev);
                g.h_tok_ids.as_slice_mut::<i32>(n_tokens).copy_from_slice(tokens);
                g.h_pos.as_slice_mut::<i32>(1)[0] = start_pos;
                g.h_rope_delta.as_slice_mut::<i32>(1)[0] = self.rope_delta;
                g.h_ple_emb.as_slice_mut::<f32>(n_tokens * ple_dim).copy_from_slice(ple_slice);

                q4_cuda_memcpy_h2d(g.tok_ids_dev.ptr, g.h_tok_ids.ptr, n_tokens * 4, g.stream.raw);
                q4_cuda_memcpy_h2d(g.pos_dev.ptr, g.h_pos.ptr, 4, g.stream.raw);
                q4_cuda_memcpy_h2d(g.rope_delta_dev.ptr, g.h_rope_delta.ptr, 4, g.stream.raw);
                q4_cuda_memcpy_h2d(g.ple_emb.ptr, g.h_ple_emb.ptr, n_tokens * ple_dim * 4, g.stream.raw);
            }
            g.enqueue_trunk_forward(&self.cfg, n_tokens, None, &self.cpu_experts, false, false, false, Some(start_pos as usize))?;
            unsafe {
                q4_cuda_memcpy_d2h(g.h_argmax_val.ptr, g.argmax_val.ptr, TOPK_LOGITS * 4, g.stream.raw);
                q4_cuda_memcpy_d2h(g.h_argmax_idx.ptr, g.argmax_idx.ptr, TOPK_LOGITS * 4, g.stream.raw);
                if want_full_logits {
                    q4_cuda_memcpy_d2h(g.h_logits.ptr, g.logits_local.ptr, g.weights.vocab_local * 4, g.stream.raw);
                }
            }
            g.stream.sync()?;
            vec![(g.h_argmax_val.as_slice::<f32>(1)[0], g.h_argmax_idx.as_slice::<i32>(1)[0])]
        } else {
            let cfg_ref = &self.cfg;
            let cpu_ref = &self.cpu_experts;
            let peers_ref = &self.peer_ptrs;
            let ple_slice = &self.ple_buf_host[..n_tokens * ple_dim];
            let rdelta = self.rope_delta;

            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(self.gpus.len());
                for (rank, g) in self.gpus.iter_mut().enumerate() {
                    let peer = peers_ref[rank].as_ref();
                    handles.push(scope.spawn(move || -> Result<(f32, i32)> {
                        unsafe {
                            q4_cuda_set_device(g.dev);
                            g.h_tok_ids.as_slice_mut::<i32>(n_tokens).copy_from_slice(tokens);
                            g.h_pos.as_slice_mut::<i32>(1)[0] = start_pos;
                            g.h_ple_emb.as_slice_mut::<f32>(n_tokens * ple_dim).copy_from_slice(ple_slice);

                            q4_cuda_memcpy_h2d(g.tok_ids_dev.ptr, g.h_tok_ids.ptr, n_tokens * 4, g.stream.raw);
                            g.h_rope_delta.as_slice_mut::<i32>(1)[0] = rdelta;
                    q4_cuda_memcpy_h2d(g.pos_dev.ptr, g.h_pos.ptr, 4, g.stream.raw);
                    q4_cuda_memcpy_h2d(g.rope_delta_dev.ptr, g.h_rope_delta.ptr, 4, g.stream.raw);
                            q4_cuda_memcpy_h2d(g.ple_emb.ptr, g.h_ple_emb.ptr, n_tokens * ple_dim * 4, g.stream.raw);
                        }

                        g.enqueue_trunk_forward(cfg_ref, n_tokens, peer, cpu_ref, false, false, false, Some(start_pos as usize))?;

                        unsafe {
                            q4_cuda_memcpy_d2h(g.h_argmax_val.ptr, g.argmax_val.ptr, TOPK_LOGITS * 4, g.stream.raw);
                            q4_cuda_memcpy_d2h(g.h_argmax_idx.ptr, g.argmax_idx.ptr, TOPK_LOGITS * 4, g.stream.raw);
                            if want_full_logits {
                                q4_cuda_memcpy_d2h(g.h_logits.ptr, g.logits_local.ptr, g.weights.vocab_local * 4, g.stream.raw);
                            }
                        }
                        g.stream.sync()?;
                        let best_v = g.h_argmax_val.as_slice::<f32>(1)[0];
                        let best_i = g.h_argmax_idx.as_slice::<i32>(1)[0];
                        Ok((best_v, best_i))
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect::<Result<Vec<_>>>()
            })?
        };

        self.history_tokens.extend_from_slice(tokens);
        self.pos += n_tokens;

        let mut best_val = f32::NEG_INFINITY;
        let mut best_idx = 0i32;
        for &(v, idx) in &rank_results {
            if v > best_val || (v == best_val && idx < best_idx) {
                best_val = v;
                best_idx = idx;
            }
        }

        let logits_out = if want_full_logits {
            let mut full = vec![0f32; self.cfg.n_vocab];
            for g in &self.gpus {
                let off = g.weights.vocab_offset;
                let loc = g.weights.vocab_local;
                full[off..off + loc].copy_from_slice(g.h_logits.as_slice::<f32>(loc));
            }
            Some(full)
        } else {
            None
        };

        Ok((best_idx, logits_out))
    }

    /// Advance MTP attention KV cache with TRUE trunk hidden states (skips MoE & lm_head -> ~0.12 ms!)
    fn mtp_sync_kv(&mut self, next_tokens: &[i32], use_h_batch: bool) -> Result<()> {
        let n_tokens = next_tokens.len();
        if n_tokens == 0 {
            return Ok(());
        }
        let mpos = self.mtp_pos as i32;
        let use_graph = use_h_batch && n_tokens <= 3 && self.opts.use_cuda_graphs;
        if use_graph && self.gpus[0].mtp_sync_graphs[n_tokens].is_none() {
            for (rank, g) in self.gpus.iter_mut().enumerate() {
                unsafe {
                    q4_cuda_set_device(g.dev);
                    if q4_cuda_graph_begin(g.stream.raw).is_null() {
                        bail!("MTP sync cudaStreamBeginCapture failed on GPU {}", g.dev);
                    }
                }
                g.enqueue_mtp_forward(&self.cfg, n_tokens, self.peer_ptrs[rank].as_ref(), true, false, false, false, false)?;
                let exec = unsafe { q4_cuda_graph_end(g.stream.raw) };
                if exec.is_null() {
                    bail!("MTP sync cudaStreamEndCapture failed on GPU {}", g.dev);
                }
                g.mtp_sync_graphs[n_tokens] = Some(CudaGraphExec { dev: g.dev, raw: exec });
            }
        }
        if use_graph {
            for g in self.gpus.iter_mut() {
                let mpos_dev = g.mtp_pos_dev.as_ref().unwrap();
                unsafe {
                    q4_cuda_set_device(g.dev);
                    g.h_sync_tok_ids.as_slice_mut::<i32>(n_tokens).copy_from_slice(next_tokens);
                    g.h_sync_mtp_pos.as_slice_mut::<i32>(1)[0] = mpos;
                    q4_cuda_memcpy_h2d(g.tok_ids_dev.ptr, g.h_sync_tok_ids.ptr, n_tokens * 4, g.stream.raw);
                    g.h_rope_delta.as_slice_mut::<i32>(1)[0] = self.rope_delta;
                    q4_cuda_memcpy_h2d(mpos_dev.ptr, g.h_sync_mtp_pos.ptr, 4, g.stream.raw);
                    q4_cuda_memcpy_h2d(g.rope_delta_dev.ptr, g.h_rope_delta.ptr, 4, g.stream.raw);
                    let ge = g.mtp_sync_graphs[n_tokens].as_ref().unwrap();
                    let e = q4_cuda_graph_launch(ge.raw, g.stream.raw);
                    if e != 0 { bail!("MTP sync cudaGraphLaunch failed: {}", e); }
                }
            }
            // No stream.sync() needed: dedicated h_sync_* pinned slots keep H2D race-free,
            // and subsequent select_mtp_h_from_batch + mtp_draft_one run strictly in order on g.stream!
        } else if self.gpus.len() == 1 {
            let g = &mut self.gpus[0];
            let mpos_dev = g.mtp_pos_dev.as_ref().unwrap();
            unsafe {
                q4_cuda_set_device(g.dev);
                g.h_tok_ids.as_slice_mut::<i32>(n_tokens).copy_from_slice(next_tokens);
                g.h_mtp_pos.as_slice_mut::<i32>(1)[0] = mpos;
                g.h_rope_delta.as_slice_mut::<i32>(1)[0] = self.rope_delta;
                q4_cuda_memcpy_h2d(g.tok_ids_dev.ptr, g.h_tok_ids.ptr, n_tokens * 4, g.stream.raw);
                q4_cuda_memcpy_h2d(mpos_dev.ptr, g.h_mtp_pos.ptr, 4, g.stream.raw);
                q4_cuda_memcpy_h2d(g.rope_delta_dev.ptr, g.h_rope_delta.ptr, 4, g.stream.raw);
            }
            g.enqueue_mtp_forward(&self.cfg, n_tokens, None, use_h_batch, false, false, false, false)?;
            g.stream.sync()?;
        } else {
            let cfg_ref = &self.cfg;
            let peers_ref = &self.peer_ptrs;
            let rdelta = self.rope_delta;
            std::thread::scope(|scope| {
                let mut handles = Vec::new();
                for (rank, g) in self.gpus.iter_mut().enumerate() {
                    let peer = peers_ref[rank].as_ref();
                    handles.push(scope.spawn(move || -> Result<()> {
                        let mpos_dev = g.mtp_pos_dev.as_ref().unwrap();
                        unsafe {
                            q4_cuda_set_device(g.dev);
                            g.h_tok_ids.as_slice_mut::<i32>(n_tokens).copy_from_slice(next_tokens);
                            g.h_mtp_pos.as_slice_mut::<i32>(1)[0] = mpos;
                            q4_cuda_memcpy_h2d(g.tok_ids_dev.ptr, g.h_tok_ids.ptr, n_tokens * 4, g.stream.raw);
                            g.h_rope_delta.as_slice_mut::<i32>(1)[0] = rdelta;
                    q4_cuda_memcpy_h2d(mpos_dev.ptr, g.h_mtp_pos.ptr, 4, g.stream.raw);
                    q4_cuda_memcpy_h2d(g.rope_delta_dev.ptr, g.h_rope_delta.ptr, 4, g.stream.raw);
                        }
                        g.enqueue_mtp_forward(cfg_ref, n_tokens, peer, use_h_batch, false, false, false, false)?;
                        g.stream.sync()?;
                        Ok(())
                    }));
                }
                for h in handles { h.join().unwrap()?; }
                Ok::<(), anyhow::Error>(())
            })?;
        }
        self.mtp_pos += n_tokens;
        Ok(())
    }

    /// Prefill an entire prompt from token 0 (uncached path used by Bench/Compare).
    pub fn prefill(&mut self, prompt_tokens: &[i32], want_full_logits: bool) -> Result<(i32, Option<Vec<f32>>)> {
        self.prefill_from(prompt_tokens, 0, &[], want_full_logits, false)
    }

    fn forward_batch_mm(
        &mut self,
        tokens: &[i32],
        emb_override: &[f32],
        emb_mask: &[i32],
        mrope_tyx: &[i32],
        has_override: bool,
        use_mrope: bool,
        want_full_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>)> {
        let n_tokens = tokens.len();
        assert!(n_tokens >= 1 && n_tokens <= MAX_BATCH);
        if self.pos + n_tokens >= self.opts.max_seq {
            bail!("context overflow: pos {} + {} >= max_seq {}", self.pos, n_tokens, self.opts.max_seq);
        }
        let ple_dim = self.cfg.n_embd;
        let mut ple_buf_host = vec![0f32; n_tokens * ple_dim];
        if let Some(ple) = &self.ple_table {
            ple.gather_batch(&self.history_tokens, tokens, &mut ple_buf_host)?;
        }
        let start_pos = self.pos as i32;
        let cfg_ref = &self.cfg;
        let cpu_ref = &self.cpu_experts;
        let peers_ref = &self.peer_ptrs;
        let ple_slice = &ple_buf_host;
        let rdelta = self.rope_delta;

        let rank_results: Vec<(f32, i32)> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(self.gpus.len());
            for (rank, g) in self.gpus.iter_mut().enumerate() {
                let peer = peers_ref[rank].as_ref();
                handles.push(scope.spawn(move || -> Result<(f32, i32)> {
                    unsafe {
                        q4_cuda_set_device(g.dev);
                        g.h_tok_ids.as_slice_mut::<i32>(n_tokens).copy_from_slice(tokens);
                        g.h_pos.as_slice_mut::<i32>(1)[0] = start_pos;
                        g.h_rope_delta.as_slice_mut::<i32>(1)[0] = rdelta;
                        g.h_ple_emb.as_slice_mut::<f32>(n_tokens * ple_dim).copy_from_slice(ple_slice);

                        q4_cuda_memcpy_h2d(g.tok_ids_dev.ptr, g.h_tok_ids.ptr, n_tokens * 4, g.stream.raw);
                        q4_cuda_memcpy_h2d(g.pos_dev.ptr, g.h_pos.ptr, 4, g.stream.raw);
                        q4_cuda_memcpy_h2d(g.rope_delta_dev.ptr, g.h_rope_delta.ptr, 4, g.stream.raw);
                        q4_cuda_memcpy_h2d(g.ple_emb.ptr, g.h_ple_emb.ptr, n_tokens * ple_dim * 4, g.stream.raw);
                        if has_override {
                            q4_cuda_memcpy_h2d(g.emb_override_dev.ptr, emb_override.as_ptr() as *const c_void, emb_override.len() * 4, g.stream.raw);
                            q4_cuda_memcpy_h2d(g.emb_override_mask_dev.ptr, emb_mask.as_ptr() as *const c_void, emb_mask.len() * 4, g.stream.raw);
                        }
                        if use_mrope {
                            q4_cuda_memcpy_h2d(g.mrope_pos_dev.ptr, mrope_tyx.as_ptr() as *const c_void, mrope_tyx.len() * 4, g.stream.raw);
                        }
                    }

                    g.enqueue_trunk_forward(cfg_ref, n_tokens, peer, cpu_ref, false, has_override, use_mrope, Some(start_pos as usize))?;

                    unsafe {
                        q4_cuda_memcpy_d2h(g.h_argmax_val.ptr, g.argmax_val.ptr, TOPK_LOGITS * 4, g.stream.raw);
                        q4_cuda_memcpy_d2h(g.h_argmax_idx.ptr, g.argmax_idx.ptr, TOPK_LOGITS * 4, g.stream.raw);
                        if want_full_logits {
                            q4_cuda_memcpy_d2h(g.h_logits.ptr, g.logits_local.ptr, g.weights.vocab_local * 4, g.stream.raw);
                        }
                    }
                    g.stream.sync()?;
                    let best_v = g.h_argmax_val.as_slice::<f32>(1)[0];
                    let best_i = g.h_argmax_idx.as_slice::<i32>(1)[0];
                    Ok((best_v, best_i))
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect::<Result<Vec<_>>>()
        })?;

        self.history_tokens.extend_from_slice(tokens);
        self.pos += n_tokens;

        let mut best_val = f32::NEG_INFINITY;
        let mut best_idx = 0i32;
        for &(v, idx) in &rank_results {
            if v > best_val || (v == best_val && idx < best_idx) {
                best_val = v;
                best_idx = idx;
            }
        }
        Ok((best_idx, None))
    }

    fn mtp_sync_kv_mm(
        &mut self,
        next_tokens: &[i32],
        emb_override: &[f32],
        emb_mask: &[i32],
        mrope_tyx: &[i32],
        has_override: bool,
        use_mrope: bool,
        use_h_batch: bool,
    ) -> Result<()> {
        let n_tokens = next_tokens.len();
        if n_tokens == 0 {
            return Ok(());
        }
        let mpos = self.mtp_pos as i32;
        let cfg_ref = &self.cfg;
        let peers_ref = &self.peer_ptrs;
        let rdelta = self.rope_delta;
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for (rank, g) in self.gpus.iter_mut().enumerate() {
                let peer = peers_ref[rank].as_ref();
                handles.push(scope.spawn(move || -> Result<()> {
                    let mpos_dev = g.mtp_pos_dev.as_ref().unwrap();
                    unsafe {
                        q4_cuda_set_device(g.dev);
                        g.h_tok_ids.as_slice_mut::<i32>(n_tokens).copy_from_slice(next_tokens);
                        g.h_mtp_pos.as_slice_mut::<i32>(1)[0] = mpos;
                        g.h_rope_delta.as_slice_mut::<i32>(1)[0] = rdelta;
                        q4_cuda_memcpy_h2d(g.tok_ids_dev.ptr, g.h_tok_ids.ptr, n_tokens * 4, g.stream.raw);
                        q4_cuda_memcpy_h2d(mpos_dev.ptr, g.h_mtp_pos.ptr, 4, g.stream.raw);
                        q4_cuda_memcpy_h2d(g.rope_delta_dev.ptr, g.h_rope_delta.ptr, 4, g.stream.raw);
                        if has_override {
                            q4_cuda_memcpy_h2d(g.emb_override_dev.ptr, emb_override.as_ptr() as *const c_void, emb_override.len() * 4, g.stream.raw);
                            q4_cuda_memcpy_h2d(g.emb_override_mask_dev.ptr, emb_mask.as_ptr() as *const c_void, emb_mask.len() * 4, g.stream.raw);
                        }
                        if use_mrope {
                            q4_cuda_memcpy_h2d(g.mrope_pos_dev.ptr, mrope_tyx.as_ptr() as *const c_void, mrope_tyx.len() * 4, g.stream.raw);
                        }
                    }
                    g.enqueue_mtp_forward(cfg_ref, n_tokens, peer, use_h_batch, false, has_override, use_mrope, false)?;
                    g.stream.sync()?;
                    Ok(())
                }));
            }
            for h in handles {
                h.join().unwrap()?;
            }
            Ok::<(), anyhow::Error>(())
        })?;
        self.mtp_pos += n_tokens;
        Ok(())
    }

    fn build_chunk_mm(
        &self,
        mm: &MultimodalPrompt<'_>,
        start: usize,
        end: usize,
    ) -> (Vec<f32>, Vec<i32>, Vec<i32>, bool, bool) {
        let len = end - start;
        let d = self.cfg.n_embd;
        let mut has_override = false;
        let mut emb_override = Vec::new();
        let mut emb_mask = Vec::new();
        for &(span_start, flat) in &mm.image_spans {
            let span_len = flat.len() / d;
            let span_end = span_start + span_len;
            if span_end > start && span_start < end {
                if !has_override {
                    emb_override = vec![0f32; len * d];
                    emb_mask = vec![0i32; len];
                    has_override = true;
                }
                let ov_s = span_start.max(start);
                let ov_e = span_end.min(end);
                for pos in ov_s..ov_e {
                    let local_i = pos - start;
                    let img_i = pos - span_start;
                    emb_mask[local_i] = 1;
                    emb_override[local_i * d..(local_i + 1) * d]
                        .copy_from_slice(&flat[img_i * d..(img_i + 1) * d]);
                }
            }
        }
        let use_mrope = !mm.mrope_positions.is_empty();
        let mut mrope_tyx = Vec::new();
        if use_mrope {
            mrope_tyx.reserve(len * 3);
            for pos in start..end {
                let p = mm.mrope_positions[pos];
                mrope_tyx.push(p[0]);
                mrope_tyx.push(p[1]);
                mrope_tyx.push(p[2]);
            }
        }
        (emb_override, emb_mask, mrope_tyx, has_override, use_mrope)
    }

    fn prefill_from(
        &mut self,
        prompt_tokens: &[i32],
        start_offset: usize,
        checkpoint_hints: &[usize],
        want_full_logits: bool,
        record_cache: bool,
    ) -> Result<(i32, Option<Vec<f32>>)> {
        let mm = MultimodalPrompt {
            prompt_tokens,
            cache_key_tokens: prompt_tokens,
            mrope_positions: &[],
            final_rope_delta: 0,
            image_spans: Vec::new(),
        };
        let (tok, logits, _, _) = self.prefill_from_mm(
            &mm,
            start_offset,
            checkpoint_hints,
            want_full_logits,
            record_cache,
            &|| false,
        )?;
        Ok((tok, logits))
    }

    fn prefill_from_mm(
        &mut self,
        mm: &MultimodalPrompt<'_>,
        start_offset: usize,
        checkpoint_hints: &[usize],
        want_full_logits: bool,
        record_cache: bool,
        abort_check: &dyn Fn() -> bool,
    ) -> Result<(i32, Option<Vec<f32>>, bool, usize)> {
        let prompt_tokens = mm.prompt_tokens;
        if prompt_tokens.is_empty() || start_offset >= prompt_tokens.len() {
            bail!("empty prefill slice: start_offset {} len {}", start_offset, prompt_tokens.len());
        }
        let has_mtp = self.gpus[0].weights.mtp.is_some();
        let is_multimodal = !mm.image_spans.is_empty() || !mm.mrope_positions.is_empty();
        let mut offset = start_offset;
        let mut last_cp_pos = self.active_checkpoints.last().map(|c| c.pos).unwrap_or(0);
        let mut last_res = (0i32, None);

        while offset < prompt_tokens.len() {
            if abort_check() {
                if record_cache && offset > 0 && offset > last_cp_pos {
                    let safe_pos = mm.mrope_positions.is_empty()
                        || (offset < mm.mrope_positions.len()
                            && mm.mrope_positions[offset][0] == mm.mrope_positions[offset][1]
                            && mm.mrope_positions[offset][1] == mm.mrope_positions[offset][2]);
                    if safe_pos {
                        let _ = self.capture_checkpoint(false);
                    }
                }
                return Ok((0, None, true, offset));
            }
            let mut end = (offset + MAX_BATCH).min(prompt_tokens.len());
            if record_cache {
                for &hint in checkpoint_hints {
                    if hint > offset && hint < end {
                        end = hint;
                        break;
                    }
                }
            }
            let is_last = end == prompt_tokens.len();

            if is_multimodal {
                if has_mtp && offset > 0 {
                    let (eo, em, mt, ho, um) = self.build_chunk_mm(mm, offset, offset + 1);
                    let mt_prev = if um {
                        let p = mm.mrope_positions[offset - 1];
                        vec![p[0], p[1], p[2]]
                    } else {
                        mt
                    };
                    self.mtp_sync_kv_mm(&prompt_tokens[offset..offset + 1], &eo, &em, &mt_prev, ho, um, false)?;
                }
                let (eo, em, mt, ho, um) = self.build_chunk_mm(mm, offset, end);
                last_res = self.forward_batch_mm(&prompt_tokens[offset..end], &eo, &em, &mt, ho, um, want_full_logits && is_last)?;
                if has_mtp && (end - offset) >= 2 {
                    let (eo2, em2, _, ho2, um2) = self.build_chunk_mm(mm, offset + 1, end);
                    let mt_prev = if um2 {
                        let mut v = Vec::with_capacity((end - offset - 1) * 3);
                        for p_idx in offset..(end - 1) {
                            let p = mm.mrope_positions[p_idx];
                            v.push(p[0]);
                            v.push(p[1]);
                            v.push(p[2]);
                        }
                        v
                    } else {
                        Vec::new()
                    };
                    self.mtp_sync_kv_mm(&prompt_tokens[offset + 1..end], &eo2, &em2, &mt_prev, ho2, um2, true)?;
                }
                if !mm.mrope_positions.is_empty() {
                    if is_last {
                        self.rope_delta = mm.final_rope_delta;
                    } else {
                        let p_next = mm.mrope_positions[end];
                        if p_next[0] == p_next[1] && p_next[1] == p_next[2] {
                            self.rope_delta = p_next[0] - (end as i32);
                        }
                    }
                }
            } else {
                if has_mtp && offset > 0 {
                    self.mtp_sync_kv(&prompt_tokens[offset..offset + 1], false)?;
                }
                last_res = self.forward_batch(&prompt_tokens[offset..end], want_full_logits && is_last)?;
                if has_mtp && (end - offset) >= 2 {
                    self.mtp_sync_kv(&prompt_tokens[offset + 1..end], true)?;
                }
            }

            if record_cache {
                self.active_tokens.extend_from_slice(&mm.cache_key_tokens[offset..end]);
                self.active_history_tokens.extend_from_slice(&prompt_tokens[offset..end]);
                let is_hint = checkpoint_hints.contains(&end);
                let safe_pos = mm.mrope_positions.is_empty()
                    || is_last
                    || (end < mm.mrope_positions.len()
                        && mm.mrope_positions[end][0] == mm.mrope_positions[end][1]
                        && mm.mrope_positions[end][1] == mm.mrope_positions[end][2]);
                if safe_pos && (is_hint || is_last || end.saturating_sub(last_cp_pos) >= CHECKPOINT_STRIDE) {
                    // Pin the first 2 system/tools boundary hints so checkpoint pruning never drops
                    // the shared system-prompt fork point used by subagents!
                    let pin_hint = checkpoint_hints.iter().take(2).any(|&h| h == end);
                    self.capture_checkpoint(pin_hint)?;
                    last_cp_pos = end;
                }
            }
            offset = end;
        }
        self.rope_delta = mm.final_rope_delta;
        Ok((last_res.0, last_res.1, false, offset))
    }

    /// Run one MTP speculative draft step (CUDA-Graph accelerated, zero OS thread spawn!)
    fn mtp_draft_one(&mut self, input_tok: i32) -> Result<i32> {
        let mpos = self.mtp_pos as i32;
        if self.opts.use_cuda_graphs && self.gpus[0].mtp_graph.is_none() {
            for (rank, g) in self.gpus.iter_mut().enumerate() {
                unsafe {
                    q4_cuda_set_device(g.dev);
                    if q4_cuda_graph_begin(g.stream.raw).is_null() {
                        bail!("MTP cudaStreamBeginCapture failed on GPU {}", g.dev);
                    }
                }
                g.enqueue_mtp_forward(&self.cfg, 1, self.peer_ptrs[rank].as_ref(), false, true, false, false, false)?;
                let exec = unsafe { q4_cuda_graph_end(g.stream.raw) };
                if exec.is_null() {
                    bail!("MTP cudaStreamEndCapture failed on GPU {}", g.dev);
                }
                g.mtp_graph = Some(CudaGraphExec { dev: g.dev, raw: exec });
            }
        }

        if self.opts.use_cuda_graphs {
            for g in self.gpus.iter_mut() {
                let mpos_dev = g.mtp_pos_dev.as_ref().unwrap();
                unsafe {
                    q4_cuda_set_device(g.dev);
                    g.h_tok_ids.as_slice_mut::<i32>(1)[0] = input_tok;
                    g.h_mtp_pos.as_slice_mut::<i32>(1)[0] = mpos;
                    q4_cuda_memcpy_h2d(g.tok_ids_dev.ptr, g.h_tok_ids.ptr, 4, g.stream.raw);
                    g.h_rope_delta.as_slice_mut::<i32>(1)[0] = self.rope_delta;
                    q4_cuda_memcpy_h2d(mpos_dev.ptr, g.h_mtp_pos.ptr, 4, g.stream.raw);
                    q4_cuda_memcpy_h2d(g.rope_delta_dev.ptr, g.h_rope_delta.ptr, 4, g.stream.raw);
                    let ge = g.mtp_graph.as_ref().unwrap();
                    let e = q4_cuda_graph_launch(ge.raw, g.stream.raw);
                    if e != 0 { bail!("MTP cudaGraphLaunch failed: {}", e); }
                    q4_cuda_memcpy_d2h(g.h_argmax_val.ptr, g.argmax_val.ptr, TOPK_LOGITS * 4, g.stream.raw);
                    q4_cuda_memcpy_d2h(g.h_argmax_idx.ptr, g.argmax_idx.ptr, TOPK_LOGITS * 4, g.stream.raw);
                }
            }
            let mut bv = f32::NEG_INFINITY;
            let mut bi = 0i32;
            for g in self.gpus.iter() {
                g.stream.sync()?;
                let v = g.h_argmax_val.as_slice::<f32>(1)[0];
                let i = g.h_argmax_idx.as_slice::<i32>(1)[0];
                if v > bv || (v == bv && i < bi) { bv = v; bi = i; }
            }
            self.mtp_pos += 1;
            return Ok(bi);
        }

        let cfg_ref = &self.cfg;
        let peers_ref = &self.peer_ptrs;
        let rdelta = self.rope_delta;
        let res: Vec<(f32, i32)> = std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for (rank, g) in self.gpus.iter_mut().enumerate() {
                let peer = peers_ref[rank].as_ref();
                handles.push(scope.spawn(move || -> Result<(f32, i32)> {
                    let mpos_dev = g.mtp_pos_dev.as_ref().unwrap();
                    unsafe {
                        q4_cuda_set_device(g.dev);
                        g.h_tok_ids.as_slice_mut::<i32>(1)[0] = input_tok;
                        g.h_mtp_pos.as_slice_mut::<i32>(1)[0] = mpos;
                        q4_cuda_memcpy_h2d(g.tok_ids_dev.ptr, g.h_tok_ids.ptr, 4, g.stream.raw);
                        g.h_rope_delta.as_slice_mut::<i32>(1)[0] = rdelta;
                    q4_cuda_memcpy_h2d(mpos_dev.ptr, g.h_mtp_pos.ptr, 4, g.stream.raw);
                    q4_cuda_memcpy_h2d(g.rope_delta_dev.ptr, g.h_rope_delta.ptr, 4, g.stream.raw);
                    }
                    g.enqueue_mtp_forward(cfg_ref, 1, peer, false, true, false, false, false)?;
                    unsafe {
                        q4_cuda_memcpy_d2h(g.h_argmax_val.ptr, g.argmax_val.ptr, TOPK_LOGITS * 4, g.stream.raw);
                        q4_cuda_memcpy_d2h(g.h_argmax_idx.ptr, g.argmax_idx.ptr, TOPK_LOGITS * 4, g.stream.raw);
                    }
                    g.stream.sync()?;
                    Ok((g.h_argmax_val.as_slice::<f32>(1)[0], g.h_argmax_idx.as_slice::<i32>(1)[0]))
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect::<Result<Vec<_>>>()
        })?;
        self.mtp_pos += 1;
        let mut bv = f32::NEG_INFINITY;
        let mut bi = 0i32;
        for &(v, i) in &res {
            if v > bv || (v == bv && i < bi) { bv = v; bi = i; }
        }
        Ok(bi)
    }

    /// Run `k` chained greedy MTP draft steps inside ONE single CUDA Graph launch (1 or 2 GPUs, zero inter-step host sync!)
    fn mtp_draft_chain_greedy(&mut self, first_tok: i32, k: usize) -> Result<Vec<i32>> {
        let can_chain = self.opts.use_cuda_graphs
            && k >= 2
            && k < 4
            && (self.gpus.len() == 1 || (self.gpus.len() == 2 && self.peer_ptrs[0].is_some()));
        if !can_chain {
            let mut draft = Vec::with_capacity(k);
            let mut prev = first_tok;
            for _ in 0..k {
                let d = self.mtp_draft_one(prev)?;
                draft.push(d);
                prev = d;
            }
            return Ok(draft);
        }

        let mpos = self.mtp_pos as i32;
        if self.gpus[0].mtp_chain_graphs[k].is_none() {
            for (rank, g) in self.gpus.iter_mut().enumerate() {
                let peer = self.peer_ptrs[rank].as_ref();
                unsafe {
                    q4_cuda_set_device(g.dev);
                    if q4_cuda_graph_begin(g.stream.raw).is_null() {
                        bail!("MTP chain cudaStreamBeginCapture failed on GPU {}", g.dev);
                    }
                }
                for step in 0..k {
                    g.enqueue_mtp_forward(&self.cfg, 1, peer, false, true, false, false, true)?;
                    let mpos_dev = g.mtp_pos_dev.as_ref().unwrap();
                    unsafe {
                        if let Some(p) = peer {
                            q4_p2p_argmax_advance(
                                g.argmax_val.as_f32(),
                                g.argmax_idx.as_i32(),
                                g.mtp_draft_out_dev.as_i32_mut(),
                                g.tok_ids_dev.as_i32_mut(),
                                mpos_dev.as_i32_mut(),
                                g.p2p_flag.as_u32_mut(),
                                p.flag,
                                g.p2p_seq.as_u32_mut(),
                                step as i32,
                                g.stream.raw,
                            );
                        } else {
                            q4_mtp_chain_step_advance(
                                g.argmax_idx.as_i32(),
                                g.mtp_draft_out_dev.as_i32_mut(),
                                g.tok_ids_dev.as_i32_mut(),
                                mpos_dev.as_i32_mut(),
                                step as i32,
                                g.stream.raw,
                            );
                        }
                    }
                }
                let exec = unsafe { q4_cuda_graph_end(g.stream.raw) };
                if exec.is_null() {
                    bail!("MTP chain cudaStreamEndCapture failed on GPU {}", g.dev);
                }
                g.mtp_chain_graphs[k] = Some(CudaGraphExec { dev: g.dev, raw: exec });
            }
        }

        for (rank, g) in self.gpus.iter_mut().enumerate() {
            let mpos_dev = g.mtp_pos_dev.as_ref().unwrap();
            unsafe {
                q4_cuda_set_device(g.dev);
                g.h_tok_ids.as_slice_mut::<i32>(1)[0] = first_tok;
                g.h_mtp_pos.as_slice_mut::<i32>(1)[0] = mpos;
                g.h_rope_delta.as_slice_mut::<i32>(1)[0] = self.rope_delta;
                q4_cuda_memcpy_h2d(g.tok_ids_dev.ptr, g.h_tok_ids.ptr, 4, g.stream.raw);
                q4_cuda_memcpy_h2d(mpos_dev.ptr, g.h_mtp_pos.ptr, 4, g.stream.raw);
                q4_cuda_memcpy_h2d(g.rope_delta_dev.ptr, g.h_rope_delta.ptr, 4, g.stream.raw);
                let ge = g.mtp_chain_graphs[k].as_ref().unwrap();
                let e = q4_cuda_graph_launch(ge.raw, g.stream.raw);
                if e != 0 { bail!("MTP chain cudaGraphLaunch failed on GPU {}: {}", g.dev, e); }
                if rank == 0 {
                    q4_cuda_memcpy_d2h(g.h_mtp_draft_out.ptr, g.mtp_draft_out_dev.ptr, k * 4, g.stream.raw);
                }
            }
        }
        for g in self.gpus.iter() {
            g.stream.sync()?;
        }
        self.mtp_pos += k;
        Ok(self.gpus[0].h_mtp_draft_out.as_slice::<i32>(k).to_vec())
    }

    /// Forward verify batch of `tokens` returning GPU-computed greedy argmax for EVERY token in batch!
    /// Zero 4MB logits D2H copy + CUDA Graph accelerated!
    fn forward_verify_greedy(&mut self, tokens: &[i32]) -> Result<Vec<i32>> {
        let n_tokens = tokens.len();
        let ple_dim = self.cfg.n_embd;
        let ple_slice_len = n_tokens * ple_dim;
        let ple_buf_slice = &mut self.ple_buf_host[..ple_slice_len];
        if let Some(ple) = &self.ple_table {
            ple.gather_batch(&self.history_tokens, tokens, ple_buf_slice)?;
        } else {
            ple_buf_slice.fill(0.0);
        }
        let start_pos = self.pos as i32;
        let use_graph = n_tokens <= 4 && self.can_use_cuda_graph();

        if use_graph && self.gpus[0].verify_logits_graphs[n_tokens].is_none() {
            for (rank, g) in self.gpus.iter_mut().enumerate() {
                unsafe {
                    q4_cuda_set_device(g.dev);
                    if q4_cuda_graph_begin(g.stream.raw).is_null() {
                        bail!("verify cudaStreamBeginCapture failed on GPU {}", g.dev);
                    }
                }
                g.enqueue_trunk_forward(&self.cfg, n_tokens, self.peer_ptrs[rank].as_ref(), &self.cpu_experts, true, false, false, None)?;
                let exec = unsafe { q4_cuda_graph_end(g.stream.raw) };
                if exec.is_null() {
                    bail!("verify cudaStreamEndCapture failed on GPU {}", g.dev);
                }
                g.verify_logits_graphs[n_tokens] = Some(CudaGraphExec { dev: g.dev, raw: exec });
            }
        }

        if use_graph {
            for g in self.gpus.iter_mut() {
                unsafe {
                    q4_cuda_set_device(g.dev);
                    g.h_tok_ids.as_slice_mut::<i32>(n_tokens).copy_from_slice(tokens);
                    g.h_pos.as_slice_mut::<i32>(1)[0] = start_pos;
                    g.h_ple_emb.as_slice_mut::<f32>(n_tokens * ple_dim).copy_from_slice(&self.ple_buf_host[..n_tokens * ple_dim]);
                    q4_cuda_memcpy_h2d(g.tok_ids_dev.ptr, g.h_tok_ids.ptr, n_tokens * 4, g.stream.raw);
                    g.h_rope_delta.as_slice_mut::<i32>(1)[0] = self.rope_delta;
                    q4_cuda_memcpy_h2d(g.pos_dev.ptr, g.h_pos.ptr, 4, g.stream.raw);
                    q4_cuda_memcpy_h2d(g.rope_delta_dev.ptr, g.h_rope_delta.ptr, 4, g.stream.raw);
                    q4_cuda_memcpy_h2d(g.ple_emb.ptr, g.h_ple_emb.ptr, n_tokens * ple_dim * 4, g.stream.raw);
                    let ge = g.verify_logits_graphs[n_tokens].as_ref().unwrap();
                    let e = q4_cuda_graph_launch(ge.raw, g.stream.raw);
                    if e != 0 { bail!("verify cudaGraphLaunch failed: {}", e); }
                    q4_cuda_memcpy_d2h(g.h_argmax_val.ptr, g.argmax_val.ptr, n_tokens * TOPK_LOGITS * 4, g.stream.raw);
                    q4_cuda_memcpy_d2h(g.h_argmax_idx.ptr, g.argmax_idx.ptr, n_tokens * TOPK_LOGITS * 4, g.stream.raw);
                }
            }
            for g in self.gpus.iter() {
                g.stream.sync()?;
            }
        } else {
            let cfg_ref = &self.cfg;
            let cpu_ref = &self.cpu_experts;
            let peers_ref = &self.peer_ptrs;
            let ple_slice = &self.ple_buf_host[..n_tokens * ple_dim];
            let rdelta = self.rope_delta;
            std::thread::scope(|scope| {
                let mut handles = Vec::new();
                for (rank, g) in self.gpus.iter_mut().enumerate() {
                    let peer = peers_ref[rank].as_ref();
                    handles.push(scope.spawn(move || -> Result<()> {
                        unsafe {
                            q4_cuda_set_device(g.dev);
                            g.h_tok_ids.as_slice_mut::<i32>(n_tokens).copy_from_slice(tokens);
                            g.h_pos.as_slice_mut::<i32>(1)[0] = start_pos;
                            g.h_ple_emb.as_slice_mut::<f32>(n_tokens * ple_dim).copy_from_slice(ple_slice);
                            q4_cuda_memcpy_h2d(g.tok_ids_dev.ptr, g.h_tok_ids.ptr, n_tokens * 4, g.stream.raw);
                            g.h_rope_delta.as_slice_mut::<i32>(1)[0] = rdelta;
                    q4_cuda_memcpy_h2d(g.pos_dev.ptr, g.h_pos.ptr, 4, g.stream.raw);
                    q4_cuda_memcpy_h2d(g.rope_delta_dev.ptr, g.h_rope_delta.ptr, 4, g.stream.raw);
                            q4_cuda_memcpy_h2d(g.ple_emb.ptr, g.h_ple_emb.ptr, n_tokens * ple_dim * 4, g.stream.raw);
                        }
                        g.enqueue_trunk_forward(cfg_ref, n_tokens, peer, cpu_ref, true, false, false, Some(start_pos as usize))?;
                        unsafe {
                            q4_cuda_memcpy_d2h(g.h_argmax_val.ptr, g.argmax_val.ptr, n_tokens * TOPK_LOGITS * 4, g.stream.raw);
                            q4_cuda_memcpy_d2h(g.h_argmax_idx.ptr, g.argmax_idx.ptr, n_tokens * TOPK_LOGITS * 4, g.stream.raw);
                        }
                        g.stream.sync()?;
                        Ok(())
                    }));
                }
                for h in handles { h.join().unwrap()?; }
                Ok::<(), anyhow::Error>(())
            })?;
        }

        let mut argmaxes = vec![0i32; n_tokens];
        for t in 0..n_tokens {
            let mut bv = f32::NEG_INFINITY;
            let mut bi = 0i32;
            let base = t * TOPK_LOGITS;
            for g in &self.gpus {
                let v = g.h_argmax_val.as_slice::<f32>(base + 1)[base];
                let i = g.h_argmax_idx.as_slice::<i32>(base + 1)[base];
                if v > bv || (v == bv && i < bi) { bv = v; bi = i; }
            }
            argmaxes[t] = bi;
        }
        Ok(argmaxes)
    }

    fn collect_topk_row(&self, row_idx: usize) -> Vec<(i32, f32)> {
        let mut out = Vec::with_capacity(self.gpus.len() * TOPK_LOGITS);
        let base = row_idx * TOPK_LOGITS;
        for g in &self.gpus {
            let vals = g.h_argmax_val.as_slice::<f32>(base + TOPK_LOGITS);
            let idxs = g.h_argmax_idx.as_slice::<i32>(base + TOPK_LOGITS);
            for j in 0..TOPK_LOGITS {
                let id = idxs[base + j];
                if id >= 0 {
                    out.push((id, vals[base + j]));
                }
            }
        }
        out
    }

    /// Generate up to `max_tokens` tokens with optional live callback.
    /// Uses GPU Top-64 logits (zero 1MB PCIe copy) and MTP speculative decoding for BOTH greedy and T > 0 sampling!
    pub fn generate<F>(
        &mut self,
        prompt_tokens: &[i32],
        max_tokens: usize,
        sampler: &mut Sampler,
        stop_check: impl Fn(i32) -> bool,
        on_token: F,
    ) -> Result<GenerationStats>
    where
        F: FnMut(i32),
    {
        self.generate_with_cache(prompt_tokens, max_tokens, sampler, false, &[], stop_check, on_token)
    }

    pub fn generate_with_cache<F>(
        &mut self,
        prompt_tokens: &[i32],
        max_tokens: usize,
        sampler: &mut Sampler,
        use_prefix_cache: bool,
        checkpoint_hints: &[usize],
        stop_check: impl Fn(i32) -> bool,
        on_token: F,
    ) -> Result<GenerationStats>
    where
        F: FnMut(i32),
    {
        let mm = MultimodalPrompt {
            prompt_tokens,
            cache_key_tokens: prompt_tokens,
            mrope_positions: &[],
            final_rope_delta: 0,
            image_spans: Vec::new(),
        };
        self.generate_multimodal(&mm, max_tokens, sampler, use_prefix_cache, checkpoint_hints, stop_check, on_token)
    }

    pub fn generate_multimodal<F>(
        &mut self,
        mm: &MultimodalPrompt<'_>,
        max_tokens: usize,
        sampler: &mut Sampler,
        use_prefix_cache: bool,
        checkpoint_hints: &[usize],
        stop_check: impl Fn(i32) -> bool,
        on_token: F,
    ) -> Result<GenerationStats>
    where
        F: FnMut(i32),
    {
        self.generate_multimodal_controlled(
            mm,
            max_tokens,
            sampler,
            use_prefix_cache,
            checkpoint_hints,
            None,
            stop_check,
            on_token,
        )
    }

    /// Feed injected continuation tokens into trunk (and MTP KV when `sync_mtp` is true),
    /// preserving `self.mtp_pos == self.pos - 1` and `mtp_h_cur` = trunk hidden of `tokens.last()`.
    fn inject_continuation_tokens(&mut self, tokens: &[i32], sync_mtp: bool) -> Result<()> {
        if tokens.is_empty() {
            return Ok(());
        }
        let mut offset = 0usize;
        while offset < tokens.len() {
            let end = (offset + MAX_BATCH).min(tokens.len());
            let chunk = &tokens[offset..end];
            if sync_mtp {
                self.mtp_sync_kv(&chunk[0..1], false)?;
            }
            self.forward_batch(chunk, false)?;
            if sync_mtp && chunk.len() >= 2 {
                self.mtp_sync_kv(&chunk[1..], true)?;
            }
            offset = end;
        }
        Ok(())
    }

    pub fn generate_multimodal_controlled<F>(
        &mut self,
        mm: &MultimodalPrompt<'_>,
        max_tokens: usize,
        sampler: &mut Sampler,
        use_prefix_cache: bool,
        checkpoint_hints: &[usize],
        thinking_ctrl: Option<&ThinkingControl>,
        stop_check: impl Fn(i32) -> bool,
        on_token: F,
    ) -> Result<GenerationStats>
    where
        F: FnMut(i32),
    {
        self.generate_multimodal_controlled_abortable(
            mm,
            max_tokens,
            sampler,
            use_prefix_cache,
            checkpoint_hints,
            thinking_ctrl,
            || false,
            stop_check,
            on_token,
        )
    }

    pub fn generate_multimodal_controlled_abortable<F, A>(
        &mut self,
        mm: &MultimodalPrompt<'_>,
        max_tokens: usize,
        sampler: &mut Sampler,
        use_prefix_cache: bool,
        checkpoint_hints: &[usize],
        thinking_ctrl: Option<&ThinkingControl>,
        abort_check: A,
        stop_check: impl Fn(i32) -> bool,
        mut on_token: F,
    ) -> Result<GenerationStats>
    where
        F: FnMut(i32),
        A: Fn() -> bool,
    {
        let prompt_tokens = mm.prompt_tokens;
        sampler.reset();
        let greedy = sampler.is_greedy();

        let t_prefill = Instant::now();
        let cached_tokens = if use_prefix_cache {
            self.prepare_prefix_cache(mm.cache_key_tokens, prompt_tokens)?
        } else {
            self.reset_active_state()?;
            0
        };
        let (first_greedy, _, prefill_aborted, prefill_end) = self.prefill_from_mm(
            mm,
            cached_tokens,
            checkpoint_hints,
            false,
            use_prefix_cache,
            &abort_check,
        )?;
        let prefill_s = t_prefill.elapsed().as_secs_f64();
        let evaluated_prompt_tokens = prefill_end.saturating_sub(cached_tokens);
        if prefill_aborted {
            return Ok(GenerationStats {
                prompt_tokens: prompt_tokens.len(),
                cached_tokens,
                evaluated_prompt_tokens,
                generated_tokens: Vec::new(),
                prefill_s,
                decode_s: 0.0,
                mtp_drafted: 0,
                mtp_accepted: 0,
                thinking_tokens: 0,
                think_extensions: 0,
                aborted: true,
            });
        }

        let mut cur_tok = if greedy {
            sampler.record(first_greedy);
            first_greedy
        } else {
            let cands = self.collect_topk_row(0);
            sampler.sample_topk(&cands)
        };

        let mut generated = Vec::with_capacity(max_tokens);
        let t_decode = Instant::now();
        let mut mtp_drafted = 0usize;
        let mut mtp_accepted = 0usize;
        let mut think_tokens = 0usize;
        let mut think_extensions = 0usize;
        let think_end_id = thinking_ctrl.and_then(|c| c.think_end_id);
        let mut in_thinking = thinking_ctrl.map(|c| c.start_in_thinking).unwrap_or(false);
        let mut answer_start = 0usize;

        let use_mtp = self.gpus[0].weights.mtp.is_some() && self.opts.mtp_draft_steps > 0;

        if !stop_check(cur_tok) && max_tokens > 0 {
            let intercept_first = in_thinking
                && think_end_id == Some(cur_tok)
                && thinking_ctrl
                    .map(|c| {
                        c.should_extend(think_tokens, generated.len(), max_tokens, think_extensions)
                            && self.pos + c.continuation_for_context(think_extensions, &generated).len() + 2
                                < self.opts.max_seq
                    })
                    .unwrap_or(false);

            if intercept_first {
                let ctrl = thinking_ctrl.unwrap();
                let ext: Vec<i32> = ctrl.continuation_for_context(think_extensions, &generated).to_vec();
                think_extensions += 1;
                let take = ext.len().min(max_tokens.saturating_sub(generated.len()));
                let slice = &ext[..take];
                for &t in slice {
                    sampler.record(t);
                    generated.push(t);
                    on_token(t);
                    think_tokens += 1;
                }
                if slice.len() >= 2 {
                    self.inject_continuation_tokens(&slice[..slice.len() - 1], use_mtp)?;
                }
                cur_tok = *slice.last().unwrap();
            } else {
                generated.push(cur_tok);
                on_token(cur_tok);
                if in_thinking {
                    if think_end_id == Some(cur_tok) {
                        in_thinking = false;
                        answer_start = generated.len();
                    } else {
                        think_tokens += 1;
                    }
                }
            }
        } else {
            return Ok(GenerationStats {
                prompt_tokens: prompt_tokens.len(),
                cached_tokens,
                evaluated_prompt_tokens,
                generated_tokens: generated,
                prefill_s,
                decode_s: 0.0,
                mtp_drafted: 0,
                mtp_accepted: 0,
                thinking_tokens: 0,
                think_extensions: 0,
                aborted: abort_check(),
            });
        }

        while generated.len() < max_tokens && self.pos + 4 < self.opts.max_seq {
            if abort_check() {
                break;
            }
            if use_mtp && generated.len() + 1 < max_tokens {
                let max_k = if greedy { 3 } else { 2 };
                let k = self.opts.mtp_draft_steps.min(max_k).min(max_tokens - generated.len());
                let saved_pos = self.pos;
                let saved_mtp_pos = self.mtp_pos;

                let mut draft = Vec::with_capacity(k);
                let mut draft_dists: Vec<Vec<(i32, f32)>> = Vec::new();
                let mut prev = cur_tok;

                if greedy {
                    draft = self.mtp_draft_chain_greedy(prev, k)?;
                } else {
                    draft_dists.reserve(k);
                    for j in 0..k {
                        let _ = self.mtp_draft_one(prev)?;
                        let cands = self.collect_topk_row(0);
                        let q_dist = sampler.distribution_from_candidates(&cands, &draft[..j]);
                        let d = sampler.sample_from_dist(&q_dist);
                        draft.push(d);
                        draft_dists.push(q_dist);
                        prev = d;
                    }
                }
                mtp_drafted += k;

                // Verify [cur_tok, draft[0..k]] in ONE CUDA-Graphed pass (captures O(1) rollback slots + GPU Top-64!)
                let mut verify_in = Vec::with_capacity(k + 1);
                verify_in.push(cur_tok);
                verify_in.extend_from_slice(&draft);
                let target_next = self.forward_verify_greedy(&verify_in)?;

                let (mut n_acc, bonus_tok) = if greedy {
                    let mut acc = 0usize;
                    while acc < k && target_next[acc] == draft[acc] {
                        acc += 1;
                    }
                    for i in 0..acc {
                        sampler.record(draft[i]);
                    }
                    let btok = target_next[acc];
                    sampler.record(btok);
                    (acc, btok)
                } else {
                    // Exact Speculative Rejection Sampling (Leviathan et al.)
                    let mut acc = 0usize;
                    let mut btok = None;
                    for i in 0..k {
                        let cands = self.collect_topk_row(i);
                        let p_dist = sampler.distribution_from_candidates(&cands, &draft[..i]);
                        let p_d = Sampler::prob_of(&p_dist, draft[i]);
                        let q_d = Sampler::prob_of(&draft_dists[i], draft[i]);
                        if q_d > 0.0 && sampler.rand_unit() * q_d <= p_d {
                            acc += 1;
                        } else {
                            btok = Some(sampler.sample_residual(&p_dist, &draft_dists[i]));
                            break;
                        }
                    }
                    let final_bonus = match btok {
                        Some(tok) => tok,
                        None => {
                            let cands = self.collect_topk_row(k);
                            let p_k = sampler.distribution_from_candidates(&cands, &draft[..k]);
                            sampler.sample_from_dist(&p_k)
                        }
                    };
                    for i in 0..acc {
                        sampler.record(draft[i]);
                    }
                    sampler.record(final_bonus);
                    (acc, final_bonus)
                };

                // Pre-rollback check: if a premature `</think>` appears inside accepted drafts
                // under MaxUltra budget forcing, truncate `n_acc` BEFORE rollback so `</think>`
                // never enters trunk KV or DeltaNet state!
                let mut intercept_draft_extend = false;
                if in_thinking {
                    if let (Some(ctrl), Some(te_id)) = (thinking_ctrl, think_end_id) {
                        let mut sim_gen = generated.len();
                        let mut sim_think = think_tokens;
                        for i in 0..n_acc {
                            let t = draft[i];
                            if stop_check(t) {
                                break;
                            }
                            if t == te_id {
                                if ctrl.should_extend(sim_think, sim_gen, max_tokens, think_extensions) {
                                    let ext_len = ctrl.continuation_for_context(think_extensions, &generated).len();
                                    if saved_pos + i + 1 + ext_len + 2 < self.opts.max_seq {
                                        n_acc = i;
                                        intercept_draft_extend = true;
                                    }
                                }
                                break;
                            }
                            sim_gen += 1;
                            sim_think += 1;
                            if sim_gen >= max_tokens {
                                break;
                            }
                        }
                    }
                }
                mtp_accepted += n_acc;

                // O(1) rollback (~30 us VRAM D2D, ZERO second 40-layer forward pass!)
                if n_acc < k {
                    for g in &self.gpus { g.restore_verify_slot(n_acc); }
                }
                self.history_tokens.extend_from_slice(&verify_in[..n_acc + 1]);
                self.pos = saved_pos + n_acc + 1;

                // Sync MTP KV slots [saved_mtp_pos+1 .. saved_mtp_pos+n_acc] with TRUE trunk residuals!
                self.mtp_pos = saved_mtp_pos + 1;
                if n_acc >= 1 {
                    self.mtp_sync_kv(&verify_in[1..=n_acc], true)?;
                }
                let hc_dim = self.cfg.hc_count * self.cfg.n_embd;
                for g in &self.gpus {
                    g.select_mtp_h_from_batch(n_acc, hc_dim);
                }

                // Emit accepted drafts
                let mut stopped = false;
                for i in 0..n_acc {
                    let t = draft[i];
                    if stop_check(t) { stopped = true; break; }
                    generated.push(t);
                    on_token(t);
                    if in_thinking {
                        if think_end_id == Some(t) {
                            in_thinking = false;
                            answer_start = generated.len();
                        } else {
                            think_tokens += 1;
                        }
                    }
                    if generated.len() >= max_tokens { stopped = true; break; }
                }
                if stopped { break; }

                // Inject MaxUltra continuation if `</think>` was intercepted in draft OR bonus_tok
                let intercept_bonus_extend = !intercept_draft_extend
                    && in_thinking
                    && think_end_id == Some(bonus_tok)
                    && thinking_ctrl
                        .map(|c| {
                            c.should_extend(think_tokens, generated.len(), max_tokens, think_extensions)
                                && self.pos + c.continuation_for_context(think_extensions, &generated).len() + 2
                                    < self.opts.max_seq
                        })
                        .unwrap_or(false);

                if intercept_draft_extend || intercept_bonus_extend {
                    let ctrl = thinking_ctrl.unwrap();
                    let ext: Vec<i32> = ctrl.continuation_for_context(think_extensions, &generated).to_vec();
                    think_extensions += 1;
                    let take = ext.len().min(max_tokens.saturating_sub(generated.len()));
                    if take == 0 {
                        break;
                    }
                    let slice = &ext[..take];
                    for &t in slice {
                        sampler.record(t);
                        generated.push(t);
                        on_token(t);
                        think_tokens += 1;
                    }
                    if slice.len() >= 2 {
                        self.inject_continuation_tokens(&slice[..slice.len() - 1], true)?;
                    }
                    cur_tok = *slice.last().unwrap();
                    continue;
                }

                if stop_check(bonus_tok) { break; }
                generated.push(bonus_tok);
                on_token(bonus_tok);
                if in_thinking {
                    if think_end_id == Some(bonus_tok) {
                        in_thinking = false;
                        answer_start = generated.len();
                    } else {
                        think_tokens += 1;
                    }
                }
                cur_tok = bonus_tok;

                // Graceful `<think>` auto-close on repetition loop, max_thinking_tokens, or answer reserve
                if in_thinking {
                    let loop_det = detect_repetition_loop(&generated, true);
                    let loop_hit = loop_det.is_some();
                    let cap_hit = thinking_ctrl
                        .map(|c| c.should_force_close(think_tokens, generated.len(), max_tokens))
                        .unwrap_or(false);
                    if loop_hit || cap_hit {
                        let fc: Vec<i32> = if let Some(ctrl) = thinking_ctrl {
                            let s = ctrl.force_close_for_context(&generated);
                            if !s.is_empty() {
                                s.to_vec()
                            } else {
                                think_end_id.into_iter().collect()
                            }
                        } else {
                            think_end_id.into_iter().collect()
                        };
                        if !fc.is_empty()
                            && generated.len() + fc.len() <= max_tokens
                            && self.pos + fc.len() + 2 < self.opts.max_seq
                        {
                            if let Some((per, reps)) = loop_det {
                                eprintln!(
                                    "[engine] Repetition loop detected inside <think> at gen={} (period={} x{}) -> cleanly closing </think>",
                                    generated.len(), per, reps
                                );
                            }
                            let mut seq = Vec::with_capacity(1 + fc.len());
                            seq.push(cur_tok);
                            for &t in &fc {
                                sampler.record(t);
                                generated.push(t);
                                on_token(t);
                                seq.push(t);
                            }
                            self.inject_continuation_tokens(&seq[..seq.len() - 1], true)?;
                            cur_tok = *seq.last().unwrap();
                            in_thinking = false;
                            answer_start = generated.len();
                        } else if let Some((per, reps)) = loop_det {
                            eprintln!(
                                "[engine] Repetition loop detected inside <think> at gen={} (period={} x{}, near budget limit) -> stopping",
                                generated.len(), per, reps
                            );
                            break;
                        }
                    }
                } else if let Some((per, reps)) = detect_repetition_loop(&generated[answer_start..], false) {
                    eprintln!(
                        "[engine] Repetition loop detected in response at gen={} (ans={}, period={} x{}) -> stopping cleanly",
                        generated.len(), generated.len().saturating_sub(answer_start), per, reps
                    );
                    break;
                }
            } else {
                let (next_g, _) = self.forward_batch(&[cur_tok], false)?;
                let next_tok = if greedy {
                    sampler.record(next_g);
                    next_g
                } else {
                    let cands = self.collect_topk_row(0);
                    sampler.sample_topk(&cands)
                };
                if stop_check(next_tok) {
                    break;
                }

                let intercept_extend = in_thinking
                    && think_end_id == Some(next_tok)
                    && thinking_ctrl
                        .map(|c| {
                            c.should_extend(think_tokens, generated.len(), max_tokens, think_extensions)
                                && self.pos + c.continuation_for_context(think_extensions, &generated).len() + 2
                                    < self.opts.max_seq
                        })
                        .unwrap_or(false);

                if intercept_extend {
                    let ctrl = thinking_ctrl.unwrap();
                    let ext: Vec<i32> = ctrl.continuation_for_context(think_extensions, &generated).to_vec();
                    think_extensions += 1;
                    let take = ext.len().min(max_tokens.saturating_sub(generated.len()));
                    if take == 0 {
                        break;
                    }
                    let slice = &ext[..take];
                    for &t in slice {
                        sampler.record(t);
                        generated.push(t);
                        on_token(t);
                        think_tokens += 1;
                    }
                    if slice.len() >= 2 {
                        self.inject_continuation_tokens(&slice[..slice.len() - 1], false)?;
                    }
                    cur_tok = *slice.last().unwrap();
                    continue;
                }

                generated.push(next_tok);
                on_token(next_tok);
                if in_thinking {
                    if think_end_id == Some(next_tok) {
                        in_thinking = false;
                        answer_start = generated.len();
                    } else {
                        think_tokens += 1;
                    }
                }
                cur_tok = next_tok;

                if in_thinking {
                    let loop_det = detect_repetition_loop(&generated, true);
                    let loop_hit = loop_det.is_some();
                    let cap_hit = thinking_ctrl
                        .map(|c| c.should_force_close(think_tokens, generated.len(), max_tokens))
                        .unwrap_or(false);
                    if loop_hit || cap_hit {
                        let fc: Vec<i32> = if let Some(ctrl) = thinking_ctrl {
                            let s = ctrl.force_close_for_context(&generated);
                            if !s.is_empty() {
                                s.to_vec()
                            } else {
                                think_end_id.into_iter().collect()
                            }
                        } else {
                            think_end_id.into_iter().collect()
                        };
                        if !fc.is_empty()
                            && generated.len() + fc.len() <= max_tokens
                            && self.pos + fc.len() + 2 < self.opts.max_seq
                        {
                            if let Some((per, reps)) = loop_det {
                                eprintln!(
                                    "[engine] Repetition loop detected inside <think> at gen={} (period={} x{}) -> cleanly closing </think>",
                                    generated.len(), per, reps
                                );
                            }
                            let mut seq = Vec::with_capacity(1 + fc.len());
                            seq.push(cur_tok);
                            for &t in &fc {
                                sampler.record(t);
                                generated.push(t);
                                on_token(t);
                                seq.push(t);
                            }
                            self.inject_continuation_tokens(&seq[..seq.len() - 1], false)?;
                            cur_tok = *seq.last().unwrap();
                            in_thinking = false;
                            answer_start = generated.len();
                        } else if let Some((per, reps)) = loop_det {
                            eprintln!(
                                "[engine] Repetition loop detected inside <think> at gen={} (period={} x{}, near budget limit) -> stopping",
                                generated.len(), per, reps
                            );
                            break;
                        }
                    }
                } else if let Some((per, reps)) = detect_repetition_loop(&generated[answer_start..], false) {
                    eprintln!(
                        "[engine] Repetition loop detected in response at gen={} (ans={}, period={} x{}) -> stopping cleanly",
                        generated.len(), generated.len().saturating_sub(answer_start), per, reps
                    );
                    break;
                }
            }
        }

        let decode_s = t_decode.elapsed().as_secs_f64();

        // Sync active_tokens & capture end-of-turn checkpoint so direct continuations hit 100% of KV!
        if use_prefix_cache && self.pos > self.active_tokens.len() {
            let has_mtp = self.gpus[0].weights.mtp.is_some();
            if !has_mtp || self.mtp_pos + 1 == self.pos {
                let prev_len = self.active_tokens.len();
                if self.history_tokens.len() >= prev_len {
                    self.active_tokens.extend_from_slice(&self.history_tokens[prev_len..]);
                    self.active_history_tokens.extend_from_slice(&self.history_tokens[prev_len..]);
                    let _ = self.capture_checkpoint(false);
                }
            }
        }

        Ok(GenerationStats {
            prompt_tokens: prompt_tokens.len(),
            cached_tokens,
            evaluated_prompt_tokens,
            generated_tokens: generated,
            prefill_s,
            decode_s,
            mtp_drafted,
            mtp_accepted,
            thinking_tokens: think_tokens,
            think_extensions,
            aborted: abort_check(),
        })
    }

    /// Fine-grained GPU CUDA-event profiler across every stage for T=1, T=3, T=4, T=64, and MTP T=1.
    pub fn profile_stages(&mut self, batch_sizes: &[usize], iters: usize) -> Result<()> {
        let cfg = self.cfg.clone();
        {
            let g = &mut self.gpus[0];
            unsafe {
                q4_cuda_set_device(g.dev);
                let mut free_b = 0usize;
                let mut total_b = 0usize;
                if q4_cuda_mem_info(&mut free_b, &mut total_b) == 0 {
                    println!(
                        "=== GPU 0 LIVE VRAM: {:.2} GiB used / {:.2} GiB total ({:.2} GiB free) ===",
                        (total_b - free_b) as f64 / (1024.0 * 1024.0 * 1024.0),
                        total_b as f64 / (1024.0 * 1024.0 * 1024.0),
                        free_b as f64 / (1024.0 * 1024.0 * 1024.0),
                    );
                }
            }
        }

        // Seed 64 dummy tokens so KV/DeltaNet states are populated
        let dummy: Vec<i32> = (0..64).map(|i| 100 + (i % 50)).collect();
        self.reset()?;
        let _ = self.prefill(&dummy, false)?;

        let g = &mut self.gpus[0];
        let s = g.stream.raw;
        // Bring GPU clocks cleanly to steady P0 boost (~250ms warmup) before timing T=1!
        for _ in 0..8 {
            g.enqueue_trunk_forward(&cfg, 64, None, &self.cpu_experts, false, false, false, None)?;
        }
        g.stream.sync()?;
        let hc_dim = cfg.hc_count * cfg.n_embd;
        let kh_loc = cfg.ssm_k_heads / g.world_size;
        let vh_loc = cfg.ssm_v_heads / g.world_size;

        let ev_a = unsafe { q4_cuda_event_create() };
        let ev_b = unsafe { q4_cuda_event_create() };
        let measure_us = |f: &mut dyn FnMut()| -> f64 {
            unsafe {
                q4_cuda_event_record(ev_a, s);
                f();
                q4_cuda_event_record(ev_b, s);
                (q4_cuda_event_elapsed_ms(ev_a, ev_b) as f64) * 1000.0
            }
        };

        for &n_tokens in batch_sizes {
            // Prepare varied token IDs so MoE routing matches real prompts!
            let toks: Vec<i32> = (0..n_tokens).map(|i| 200 + ((i as i32 * 37) % 10000)).collect();
            unsafe {
                g.h_tok_ids.as_slice_mut::<i32>(n_tokens).copy_from_slice(&toks);
                g.h_pos.as_slice_mut::<i32>(1)[0] = 64;
                g.h_rope_delta.as_slice_mut::<i32>(1)[0] = 0;
                q4_cuda_memcpy_h2d(g.tok_ids_dev.ptr, g.h_tok_ids.ptr, n_tokens * 4, s);
                q4_cuda_memcpy_h2d(g.pos_dev.ptr, g.h_pos.ptr, 4, s);
                q4_cuda_memcpy_h2d(g.rope_delta_dev.ptr, g.h_rope_delta.ptr, 4, s);
                q4_cuda_stream_sync(s);
            }

            // Warmup 2 full passes
            for _ in 0..2 {
                g.enqueue_trunk_forward(&cfg, n_tokens, None, &self.cpu_experts, n_tokens <= 4, false, false, Some(64))?;
                g.stream.sync()?;
            }

            let mut t_embed = 0.0;
            let mut t_ple = 0.0;
            let mut t_hc_attn = 0.0;
            let mut t_dn_qkv = 0.0;
            let mut t_dn_ba = 0.0;
            let mut t_dn_conv = 0.0;
            let mut t_dn_rec = 0.0;
            let mut t_dn_out = 0.0;
            let mut t_fa_idx = 0.0;
            let mut t_fa_qkv = 0.0;
            let mut t_fa_attn = 0.0;
            let mut t_fa_wo = 0.0;
            let mut t_hc_comb = 0.0;
            let mut t_hc_ffn = 0.0;
            let mut t_router = 0.0;
            let mut t_moe_shexp = 0.0;
            let mut t_moe_gu = 0.0;
            let mut t_moe_dn = 0.0;
            let mut t_hc_head = 0.0;
            let mut t_lm = 0.0;
            let mut t_topk = 0.0;

            for _ in 0..iters {
                t_embed += measure_us(&mut || unsafe {
                    if let GpuMatrix::NvFp4 { qs, scales, tensor_scale, .. } = &g.weights.tok_embd {
                        q4_embed_nvfp4(qs.ptr as *const u8, scales.ptr as *const u8, *tensor_scale, g.tok_ids_dev.as_i32(), g.res_hc.as_f32_mut(), cfg.n_embd as i32, cfg.hc_count as i32, n_tokens as i32, s);
                    }
                });

                let mut pend_comb = false;
                for il in 0..cfg.n_layers {
                    if let Some(ple_w) = &g.weights.layers[il].ple {
                        if pend_comb {
                            t_hc_comb += measure_us(&mut || unsafe {
                                q4_hc_combine(g.res_hc.as_f32_mut(), g.block_out.as_f32(), g.hc_inj.as_f32(), cfg.n_embd as i32, cfg.hc_count as i32, n_tokens as i32, s);
                            });
                            pend_comb = false;
                        }
                        t_ple += measure_us(&mut || unsafe {
                            let q8_ple = ple_w.key.uses_q8_act();
                            if q8_ple {
                                q4_quantize_f32_to_q8_1(g.ple_emb.as_f32(), g.act_q8_qs.as_i8_mut(), g.act_q8_ds.as_f32_mut(), n_tokens as i32, cfg.n_embd as i32, s);
                            }
                            g.matmul(&ple_w.key, g.ple_emb.as_f32(), g.ple_key.as_f32_mut(), 1.0, n_tokens, q8_ple);
                            g.matmul(&ple_w.value, g.ple_emb.as_f32(), g.ple_val.as_f32_mut(), 1.0, n_tokens, q8_ple);
                            q4_hc_grouped_rms_norm(g.ple_key.as_f32(), ple_w.norm_key.as_f32(), g.ple_key_n.as_f32_mut(), std::ptr::null_mut(), std::ptr::null_mut(), cfg.n_embd as i32, cfg.hc_count as i32, n_tokens as i32, cfg.rms_eps, s);
                            q4_hc_grouped_rms_norm(g.res_hc.as_f32(), ple_w.norm_query.as_f32(), g.ple_q_n.as_f32_mut(), std::ptr::null_mut(), std::ptr::null_mut(), cfg.n_embd as i32, cfg.hc_count as i32, n_tokens as i32, cfg.rms_eps, s);
                            q4_ple_gate_and_norm(g.ple_key_n.as_f32(), g.ple_q_n.as_f32(), g.ple_val.as_f32(), ple_w.norm_conv.as_f32(), g.ple_gated.as_f32_mut(), g.ple_conv_in.as_f32_mut(), cfg.n_embd as i32, cfg.hc_count as i32, n_tokens as i32, cfg.rms_eps, s);
                            q4_ple_dilated_conv_and_add(g.ple_conv_in.as_f32(), ple_w.conv1d_bf16.as_u16(), g.ple_conv_hist.as_f32_mut(), std::ptr::null_mut(), g.ple_gated.as_f32(), g.res_hc.as_f32_mut(), hc_dim as i32, cfg.ple_conv_kernel as i32, cfg.ple_ngram_size as i32, n_tokens as i32, s);
                        });
                    }

                    let use_tc_attn_p = n_tokens >= 32 && g.w_bf16_scratch.is_some();
                    let want_attn_q8 = !use_tc_attn_p && match &g.weights.layers[il].attn {
                        AttnWeights::DeltaNet(dn) => dn.qkv_gate.uses_q8_act(),
                        AttnWeights::FullAttn(fa) => fa.wq.uses_q8_act(),
                    };
                    let mut attn_cur_q8 = false;
                    let fc = if pend_comb { HcPreCombine::Local } else { HcPreCombine::None };
                    t_hc_attn += measure_us(&mut || {
                        attn_cur_q8 = g.run_hc_mix_inner(&g.weights.layers[il].hc_attn, false, want_attn_q8, fc, &cfg, n_tokens);
                    });

                    match &g.weights.layers[il].attn {
                        AttnWeights::DeltaNet(dn) => {
                            let dn_idx = g.deltanet_map[il].unwrap();
                            t_dn_qkv += measure_us(&mut || {
                                g.matmul(&dn.qkv_gate, g.cur.as_f32(), g.qkvz.as_f32_mut(), 1.0, n_tokens, attn_cur_q8);
                            });
                            t_dn_ba += measure_us(&mut || {
                                g.matmul(&dn.beta_alpha, g.cur.as_f32(), g.beta_alpha.as_f32_mut(), 1.0, n_tokens, attn_cur_q8);
                            });
                            t_dn_conv += measure_us(&mut || unsafe {
                                q4_deltanet_conv_and_prep(g.qkvz.as_f32(), g.beta_alpha.as_f32(), dn.conv1d.as_f32(), dn.dt_bias.as_f32(), dn.ssm_a.as_f32(), g.dn_conv_states[dn_idx].as_f32_mut(), std::ptr::null_mut(), g.dn_q.as_f32_mut(), g.dn_k.as_f32_mut(), g.dn_v.as_f32_mut(), g.dn_z.as_f32_mut(), g.dn_g.as_f32_mut(), g.dn_beta.as_f32_mut(), kh_loc as i32, vh_loc as i32, cfg.ssm_state_size as i32, n_tokens as i32, cfg.rms_eps, s);
                            });
                            let use_tc_p = n_tokens >= 32 && g.w_bf16_scratch.is_some();
                            let q8_ssm_out = !use_tc_p && dn.ssm_out.uses_q8_act();
                            t_dn_rec += measure_us(&mut || unsafe {
                                let (oq, od) = if q8_ssm_out { (g.act_q8_qs.as_i8_mut(), g.act_q8_ds.as_f32_mut()) } else { (std::ptr::null_mut(), std::ptr::null_mut()) };
                                q4_deltanet_recurrence_and_norm_gate(g.dn_q.as_f32(), g.dn_k.as_f32(), g.dn_v.as_f32(), g.dn_z.as_f32(), g.dn_g.as_f32(), g.dn_beta.as_f32(), dn.ssm_norm.as_f32(), g.dn_ssm_states[dn_idx].as_f32_mut(), std::ptr::null_mut(), g.dn_out.as_f32_mut(), oq, od, kh_loc as i32, vh_loc as i32, cfg.ssm_state_size as i32, n_tokens as i32, cfg.rms_eps, s);
                            });
                            t_dn_out += measure_us(&mut || {
                                g.matmul(&dn.ssm_out, g.dn_out.as_f32(), g.block_out.as_f32_mut(), 1.0, n_tokens, q8_ssm_out);
                            });
                        }
                        AttnWeights::FullAttn(fa) => {
                            let fa_idx = g.full_attn_map[il].unwrap();
                            let cr = cfg.compress_ratios.get(il).copied().unwrap_or(0);
                            let nh_loc = cfg.n_heads / g.world_size;
                            let nkvh_loc = cfg.n_kv_heads / g.world_size;
                            t_fa_idx += measure_us(&mut || unsafe {
                                g.matmul(&fa.idx_q_proj, g.cur.as_f32(), g.idx_q.as_f32_mut(), 1.0, n_tokens, attn_cur_q8);
                                g.matmul(&fa.idx_k_proj, g.cur.as_f32(), g.idx_k.as_f32_mut(), 1.0, n_tokens, attn_cur_q8);
                                if cr > 0 {
                                    q4_qsa_indexer_update_and_select(g.idx_q.as_f32_mut(), g.idx_k.as_f32(), fa.idx_q_norm.as_f32(), fa.idx_k_norm.as_f32(), g.idx_k_raw_caches[fa_idx].as_f32_mut(), g.idx_k_pool_caches[fa_idx].as_u16_mut(), g.top_pool_ids.as_i32_mut(), g.n_sel_pools.as_i32_mut(), g.qsa_cand_scores.as_f32_mut(), g.qsa_cand_ids.as_i32_mut(), g.pos_dev.as_i32(), cfg.indexer_n_heads as i32, cfg.indexer_head_dim as i32, cfg.rope_dim as i32, cfg.rope_theta, cfg.rms_eps, cr as i32, cfg.indexer_top_k as i32, n_tokens as i32, s);
                                }
                            });
                            t_fa_qkv += measure_us(&mut || {
                                let q8_qkv = fa.wq.uses_q8_act();
                                g.matmul(&fa.wq, g.cur.as_f32(), g.attn_q_gate.as_f32_mut(), 1.0, n_tokens, q8_qkv && attn_cur_q8);
                                g.matmul(&fa.wk, g.cur.as_f32(), g.attn_k.as_f32_mut(), 1.0, n_tokens, q8_qkv && attn_cur_q8);
                                g.matmul(&fa.wv, g.cur.as_f32(), g.attn_v.as_f32_mut(), 1.0, n_tokens, q8_qkv && attn_cur_q8);
                            });
                            t_fa_attn += measure_us(&mut || unsafe {
                                q4_attn_qk_norm_rope_kv_store(g.attn_q_gate.as_f32(), g.attn_k.as_f32(), g.attn_v.as_f32(), fa.q_norm.as_f32(), fa.k_norm.as_f32(), g.attn_q.as_f32_mut(), g.attn_gate.as_f32_mut(), g.k_caches[fa_idx].as_i8_mut(), g.v_caches[fa_idx].as_i8_mut(), g.k_scales[fa_idx].as_u16_mut(), g.v_scales[fa_idx].as_u16_mut(), g.pos_dev.as_i32(), std::ptr::null(), g.rope_delta_dev.as_i32(), nh_loc as i32, nkvh_loc as i32, cfg.head_dim as i32, cfg.rope_dim as i32, cfg.rope_theta, cfg.rms_eps, n_tokens as i32, s);
                                let pool_ptr = if cr > 0 { g.top_pool_ids.as_i32() } else { std::ptr::null() };
                                let use_tc_p = n_tokens >= 32 && g.w_bf16_scratch.is_some();
                                let q8_wo = !use_tc_p && fa.wo.uses_q8_act();
                                let (wo_qs, wo_ds) = if q8_wo { (g.act_q8_qs.as_i8_mut(), g.act_q8_ds.as_f32_mut()) } else { (std::ptr::null_mut(), std::ptr::null_mut()) };
                                q4_gqa_attention_and_gate_q8(g.attn_q.as_f32(), g.attn_gate.as_f32(), g.k_caches[fa_idx].as_i8(), g.v_caches[fa_idx].as_i8(), g.k_scales[fa_idx].as_u16(), g.v_scales[fa_idx].as_u16(), pool_ptr, g.pos_dev.as_i32(), g.attn_out.as_f32_mut(), wo_qs, wo_ds, g.attn_split_buf.as_f32_mut(), nh_loc as i32, nkvh_loc as i32, cfg.head_dim as i32, cr.max(4) as i32, cfg.indexer_top_k as i32, n_tokens as i32, s);
                            });
                            t_fa_wo += measure_us(&mut || {
                                let use_tc_p = n_tokens >= 32 && g.w_bf16_scratch.is_some();
                                g.matmul(&fa.wo, g.attn_out.as_f32(), g.block_out.as_f32_mut(), 1.0, n_tokens, !use_tc_p && fa.wo.uses_q8_act());
                            });
                        }
                    }

                    let moe = &g.weights.layers[il].moe;
                    let want_moe_q8 = !matches!(moe.gate_exps, GpuExpertMatrix::Bf16 { .. });
                    let mut moe_cur_q8 = false;
                    t_hc_ffn += measure_us(&mut || {
                        moe_cur_q8 = g.run_hc_mix_inner(&g.weights.layers[il].hc_ffn, false, want_moe_q8, HcPreCombine::Local, &cfg, n_tokens);
                    });
                    t_router += measure_us(&mut || {
                        g.run_moe_router(moe, &cfg, n_tokens);
                    });

                    if let (
                        GpuExpertMatrix::NvFp4 { qs: gq, scales: gs, tensor_scales: gts },
                        GpuExpertMatrix::NvFp4 { qs: uq, scales: us, tensor_scales: uts },
                        GpuExpertMatrix::NvFp4 { qs: dq, scales: ds, tensor_scales: dts },
                        GpuMatrix::NvFp4 { qs: sgq, scales: sgs, tensor_scale: sgts, .. },
                        GpuMatrix::NvFp4 { qs: suq, scales: sus, tensor_scale: suts, .. },
                        GpuMatrix::NvFp4 { qs: sdq, scales: sds, tensor_scale: sdts, .. },
                    ) = (&moe.gate_exps, &moe.up_exps, &moe.down_exps, &moe.shexp_gate, &moe.shexp_up, &moe.shexp_down) {
                        if n_tokens >= 8 && cfg.n_experts <= 256 {
                            let inter_loc = cfg.moe_inter;
                            let n_slots = (cfg.n_experts_used + 1) as i32;
                            if !moe_cur_q8 {
                                unsafe {
                                    q4_quantize_f32_to_q8_1(g.cur.as_f32(), g.act_q8_qs.as_i8_mut(), g.act_q8_ds.as_f32_mut(), n_tokens as i32, cfg.n_embd as i32, s);
                                }
                            }
                            t_moe_shexp += measure_us(&mut || unsafe {
                                q4_moe_group_tokens_by_expert(g.topk_ids.as_i32(), g.topk_weights.as_f32(), g.moe_exp_offsets.as_i32_mut(), g.moe_sorted_tok_slot.as_i32_mut(), g.moe_sorted_weights.as_f32_mut(), g.moe_worklist.as_i32_mut(), moe.gpu_expert_limit as i32, cfg.n_experts as i32, cfg.n_experts_used as i32, n_tokens as i32, 1, s);
                            });
                            t_moe_gu += measure_us(&mut || unsafe {
                                q4_moe_gate_up_swiglu_nvfp4_grouped(gq.ptr as *const u8, gs.ptr as *const u8, gts.as_f32(), uq.ptr as *const u8, us.ptr as *const u8, uts.as_f32(), sgq.ptr as *const u8, sgs.ptr as *const u8, *sgts, suq.ptr as *const u8, sus.ptr as *const u8, *suts, g.act_q8_qs.as_i8(), g.act_q8_ds.as_f32(), g.moe_worklist.as_i32(), g.moe_sorted_tok_slot.as_i32(), g.moe_inter_q8_qs.as_i8_mut(), g.moe_inter_q8_ds.as_f32_mut(), moe.gpu_expert_limit as i32, cfg.n_embd as i32, inter_loc as i32, cfg.n_experts_used as i32, n_tokens as i32, s);
                            });
                            t_moe_shexp += measure_us(&mut || unsafe {
                                q4_shexp_down_nvfp4_q8_grouped(sdq.ptr as *const u8, sds.ptr as *const u8, *sdts, g.shexp_gate_scalar.as_f32(), g.moe_inter_q8_qs.as_i8(), g.moe_inter_q8_ds.as_f32(), g.block_out.as_f32_mut(), cfg.n_embd as i32, inter_loc as i32, cfg.n_experts_used as i32, n_slots, n_tokens as i32, s);
                            });
                            t_moe_dn += measure_us(&mut || unsafe {
                                q4_moe_down_nvfp4_grouped_add(dq.ptr as *const u8, ds.ptr as *const u8, dts.as_f32(), g.moe_inter_q8_qs.as_i8(), g.moe_inter_q8_ds.as_f32(), g.moe_worklist.as_i32(), g.moe_sorted_tok_slot.as_i32(), g.moe_sorted_weights.as_f32(), g.block_out.as_f32_mut(), moe.gpu_expert_limit as i32, cfg.n_embd as i32, inter_loc as i32, cfg.n_experts_used as i32, n_slots, n_tokens as i32, s);
                            });
                        } else {
                            t_moe_gu += measure_us(&mut || unsafe {
                                q4_moe_gate_up_swiglu_nvfp4_q8(gq.ptr as *const u8, gs.ptr as *const u8, gts.as_f32(), uq.ptr as *const u8, us.ptr as *const u8, uts.as_f32(), sgq.ptr as *const u8, sgs.ptr as *const u8, *sgts, suq.ptr as *const u8, sus.ptr as *const u8, *suts, g.act_q8_qs.as_i8(), g.act_q8_ds.as_f32(), g.topk_ids.as_i32(), g.moe_inter_q8_qs.as_i8_mut(), g.moe_inter_q8_ds.as_f32_mut(), moe.gpu_expert_limit as i32, cfg.n_embd as i32, cfg.moe_inter as i32, cfg.n_experts_used as i32, n_tokens as i32, s);
                            });
                            t_moe_dn += measure_us(&mut || unsafe {
                                q4_moe_down_weighted_sum_nvfp4(dq.ptr as *const u8, ds.ptr as *const u8, dts.as_f32(), sdq.ptr as *const u8, sds.ptr as *const u8, *sdts, g.shexp_gate_scalar.as_f32(), g.moe_inter_q8_qs.as_i8(), g.moe_inter_q8_ds.as_f32(), g.topk_ids.as_i32(), g.topk_weights.as_f32(), g.block_out.as_f32_mut(), moe.gpu_expert_limit as i32, cfg.n_embd as i32, cfg.moe_inter as i32, cfg.n_experts_used as i32, n_tokens as i32, s);
                            });
                        }
                    } else {
                        t_moe_gu += measure_us(&mut || {
                            g.run_moe_gpu_only(moe, &cfg, n_tokens, moe_cur_q8);
                        });
                    }

                    pend_comb = true;
                }
                if pend_comb && g.mtp_h_batch.is_some() {
                    t_hc_comb += measure_us(&mut || unsafe {
                        q4_hc_combine(g.res_hc.as_f32_mut(), g.block_out.as_f32(), g.hc_inj.as_f32(), cfg.n_embd as i32, cfg.hc_count as i32, n_tokens as i32, s);
                    });
                    pend_comb = false;
                }

                let lm_full = n_tokens <= 4;
                let want_lm_q8 = lm_full && g.weights.output_shard.uses_q8_act();
                let mut lm_cur_q8 = false;
                let fc_head = if pend_comb { HcPreCombine::Local } else { HcPreCombine::None };
                t_hc_head += measure_us(&mut || {
                    lm_cur_q8 = g.run_hc_mix_inner(&g.weights.hc_head, true, want_lm_q8, fc_head, &cfg, n_tokens);
                });
                let (lm_in, lm_t, lm_x_q8) = if lm_full {
                    (g.cur.as_f32(), n_tokens, lm_cur_q8)
                } else {
                    (unsafe { g.cur.as_f32().add((n_tokens - 1) * cfg.n_embd) }, 1, false)
                };
                t_lm += measure_us(&mut || {
                    g.matmul(&g.weights.output_shard, lm_in, g.logits_local.as_f32_mut(), 1.0, lm_t, lm_x_q8);
                });
                t_topk += measure_us(&mut || unsafe {
                    q4_topk32_batch_f32(g.logits_local.as_f32(), g.argmax_tmp_vals.as_f32_mut(), g.argmax_tmp_idxs.as_i32_mut(), g.argmax_val.as_f32_mut(), g.argmax_idx.as_i32_mut(), g.weights.vocab_local as i32, g.weights.vocab_offset as i32, lm_t as i32, s);
                });
            }

            let d = iters as f64;
            let stages = [
                ("embed", t_embed / d),
                ("ple (1L)", t_ple / d),
                ("hc_attn (40L)", t_hc_attn / d),
                ("dn_qkv_gate (30L)", t_dn_qkv / d),
                ("dn_beta_alpha (30L)", t_dn_ba / d),
                ("dn_conv_prep (30L)", t_dn_conv / d),
                ("dn_recurrence+norm (30L)", t_dn_rec / d),
                ("dn_ssm_out (30L)", t_dn_out / d),
                ("fa_indexer (10L)", t_fa_idx / d),
                ("fa_wqkv (10L)", t_fa_qkv / d),
                ("fa_rope+gqa (10L)", t_fa_attn / d),
                ("fa_wo (10L)", t_fa_wo / d),
                ("hc_combine (80x)", t_hc_comb / d),
                ("hc_ffn (40L)", t_hc_ffn / d),
                ("moe_router+topk (40L)", t_router / d),
                ("moe_shexp+sort (40L)", t_moe_shexp / d),
                ("moe_gate_up_swiglu (40L)", t_moe_gu / d),
                ("moe_down_9slot (40L)", t_moe_dn / d),
                ("hc_head (1x)", t_hc_head / d),
                ("lm_head (output)", t_lm / d),
                ("topk32", t_topk / d),
            ];
            let sum_us: f64 = stages.iter().map(|(_, v)| *v).sum();

            // Also measure end-to-end GPU time (1 event pair around whole trunk + CUDA graph if T<=4!)
            let e2e_raw_us = {
                let mut tot = 0.0;
                for _ in 0..iters {
                    tot += measure_us(&mut || {
                        let _ = g.enqueue_trunk_forward(&cfg, n_tokens, None, &self.cpu_experts, n_tokens <= 4, false, false, Some(64));
                    });
                }
                tot / d
            };

            let mut graph_gpu_us = 0.0;
            let mut graph_wall_us = 0.0;
            if n_tokens <= 4 {
                unsafe {
                    q4_cuda_graph_begin(s);
                    let _ = g.enqueue_trunk_forward(&cfg, n_tokens, None, &self.cpu_experts, n_tokens <= 4, false, false, None);
                    let exec = q4_cuda_graph_end(s);
                    for _ in 0..2 { q4_cuda_graph_launch(exec, s); q4_cuda_stream_sync(s); }
                    let tw = Instant::now();
                    for _ in 0..iters {
                        graph_gpu_us += measure_us(&mut || {
                            q4_cuda_graph_launch(exec, s);
                        });
                    }
                    graph_wall_us = tw.elapsed().as_secs_f64() * 1e6 / d;
                    graph_gpu_us /= d;
                    q4_cuda_graph_destroy(exec);
                }
            }

            println!("\n==================== PROFILE T={} ({} iters) ====================", n_tokens, iters);
            println!("  Sum of stages: {:7.1} us ({:.2} ms) | Raw E2E GPU: {:7.1} us ({:.1} tok/s)", sum_us, sum_us / 1000.0, e2e_raw_us, (n_tokens as f64) * 1e6 / e2e_raw_us);
            if n_tokens <= 4 {
                println!("  CUDA Graph GPU: {:7.1} us ({:.1} tok/s) | Wall w/ sync: {:7.1} us ({:.1} tok/s)", graph_gpu_us, (n_tokens as f64) * 1e6 / graph_gpu_us, graph_wall_us, (n_tokens as f64) * 1e6 / graph_wall_us);
            }
            let mut sorted = stages.to_vec();
            sorted.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
            for (name, us) in sorted {
                println!("    {:<26} {:7.1} us  ({:5.1}%)", name, us, 100.0 * us / sum_us);
            }
        }

        // Also profile MTP T=1 draft if loaded
        if g.weights.mtp.is_some() {
            unsafe {
                g.h_tok_ids.as_slice_mut::<i32>(1)[0] = 200;
                g.h_mtp_pos.as_slice_mut::<i32>(1)[0] = 64;
                q4_cuda_memcpy_h2d(g.tok_ids_dev.ptr, g.h_tok_ids.ptr, 4, s);
                q4_cuda_memcpy_h2d(g.mtp_pos_dev.as_ref().unwrap().ptr, g.h_mtp_pos.ptr, 4, s);
                q4_cuda_graph_begin(s);
                let _ = g.enqueue_mtp_forward(&cfg, 1, None, false, true, false, false, true);
                let exec = q4_cuda_graph_end(s);
                for _ in 0..2 { q4_cuda_graph_launch(exec, s); q4_cuda_stream_sync(s); }
                let mut m_gpu = 0.0;
                let tw = Instant::now();
                for _ in 0..iters {
                    m_gpu += measure_us(&mut || { q4_cuda_graph_launch(exec, s); });
                }
                let m_wall = tw.elapsed().as_secs_f64() * 1e6 / iters as f64;
                m_gpu /= iters as f64;
                q4_cuda_graph_destroy(exec);
                println!("\n==================== PROFILE MTP DRAFT T=1 ====================");
                println!("  MTP Graph GPU: {:7.1} us | Wall w/ sync: {:7.1} us", m_gpu, m_wall);
            }
        }

        unsafe {
            q4_cuda_event_destroy(ev_a);
            q4_cuda_event_destroy(ev_b);
        }
        Ok(())
    }
}

pub struct GenerationStats {
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub evaluated_prompt_tokens: usize,
    pub generated_tokens: Vec<i32>,
    pub prefill_s: f64,
    pub decode_s: f64,
    pub mtp_drafted: usize,
    pub mtp_accepted: usize,
    pub thinking_tokens: usize,
    pub think_extensions: usize,
    pub aborted: bool,
}
