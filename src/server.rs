use crate::engine::{MultimodalPrompt, PrefixCacheSummary, Qwen4Engine, ThinkingControl};
use crate::sampler::{Sampler, SamplingParams};
use crate::tokenizer::{Qwen4Tokenizer, ReasoningEffort};
use crate::vision::{
    decode_image_url, EncodedImage, IMAGE_PAD_TOKEN, VISION_END_TOKEN, VISION_START_TOKEN,
};
use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use std::io::{self, Read};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};
use tiny_http::{Header, Method, Response, Server, StatusCode};

const INDEX_HTML: &str = include_str!("../web/index.html");
const STYLES_CSS: &str = include_str!("../web/styles.css");
const APP_JS: &str = include_str!("../web/app.js");

fn models_base_dir() -> std::path::PathBuf {
    std::env::var("QWEN4_MODELS_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| std::path::PathBuf::from("./models"))
}

#[derive(Deserialize)]
#[serde(untagged)]
enum ImageUrlField {
    Obj { url: String },
    Str(String),
}

impl ImageUrlField {
    fn as_str(&self) -> &str {
        match self {
            ImageUrlField::Obj { url } => url.as_str(),
            ImageUrlField::Str(s) => s.as_str(),
        }
    }
}

#[derive(Deserialize)]
struct ContentPartObj {
    #[serde(rename = "type", default)]
    kind: String,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    image_url: Option<ImageUrlField>,
    #[serde(default)]
    image: Option<String>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum ContentPartItem {
    Str(String),
    Obj(ContentPartObj),
}

#[derive(Deserialize)]
#[serde(untagged)]
enum ChatContent {
    Text(String),
    Parts(Vec<ContentPartItem>),
}

#[derive(Deserialize)]
struct ChatMessage {
    role: String,
    #[serde(default)]
    content: Option<ChatContent>,
    #[serde(default)]
    reasoning_content: Option<String>,
    #[serde(default)]
    reasoning: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<serde_json::Value>>,
    #[serde(default)]
    #[allow(dead_code)]
    tool_call_id: Option<String>,
}

#[derive(Deserialize)]
struct ReasoningConfig {
    #[serde(default)]
    effort: Option<String>,
}

#[derive(Deserialize)]
struct ChatRequest {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<ChatMessage>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    max_completion_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    thinking: Option<bool>,
    #[serde(default)]
    enable_thinking: Option<bool>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    reasoning: Option<ReasoningConfig>,
    #[serde(default)]
    thinking_passes: Option<usize>,
    #[serde(default)]
    min_thinking_tokens: Option<usize>,
    #[serde(default)]
    max_thinking_tokens: Option<usize>,
    #[serde(default)]
    preserve_thinking: Option<bool>,
    #[serde(default)]
    tools: Option<Vec<serde_json::Value>>,
    #[serde(default)]
    stream: Option<bool>,
}

#[derive(Serialize)]
struct ChatResponse {
    id: String,
    object: &'static str,
    model: String,
    choices: Vec<ChatChoice>,
    usage: Usage,
    timings: Timings,
}

#[derive(Serialize)]
struct ChatChoice {
    index: usize,
    message: AssistantMessage,
    finish_reason: &'static str,
}

#[derive(Serialize)]
struct AssistantMessage {
    role: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<String>,
    content: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<serde_json::Value>>,
}

#[derive(Serialize, Clone)]
struct PromptTokensDetails {
    cached_tokens: usize,
}

#[derive(Serialize, Clone)]
struct Usage {
    prompt_tokens: usize,
    completion_tokens: usize,
    total_tokens: usize,
    prompt_tokens_details: PromptTokensDetails,
}

#[derive(Serialize, Clone)]
struct Timings {
    prefill_tok_per_s: f64,
    decode_tok_per_s: f64,
    prefill_ms: f64,
    decode_ms: f64,
    cached_tokens: usize,
    evaluated_prompt_tokens: usize,
    cache_hit_pct: f64,
    mtp_drafted: usize,
    mtp_accepted: usize,
    mtp_accept_pct: f64,
    vision_encode_ms: f64,
    vision_tokens: usize,
    reasoning_effort: String,
    thinking_tokens: usize,
    think_extensions: usize,
}

#[derive(Serialize, Clone, Default)]
struct CacheStatus {
    enabled: bool,
    active_tokens: usize,
    active_checkpoints: usize,
    archived_sessions: usize,
    archived_bytes: usize,
    cache_hits: u64,
    ram_session_hits: u64,
    total_saved_tokens: u64,
    last_cached_tokens: usize,
    last_cache_hit_pct: f64,
}

#[derive(Serialize, Clone)]
struct GpuTelemetry {
    index: usize,
    name: String,
    util_pct: f64,
    mem_used_mib: f64,
    mem_total_mib: f64,
    temp_c: f64,
    power_w: f64,
    power_limit_w: f64,
    sm_clock_mhz: u64,
    mem_clock_mhz: u64,
}

#[derive(Serialize, Clone)]
struct ModelFileInfo {
    name: String,
    category: String,
    size_bytes: u64,
    active: bool,
}

#[derive(Serialize, Clone)]
struct EngineInfo {
    model_label: String,
    mtp_enabled: bool,
    mtp_label: String,
    mtp_draft_steps: usize,
    num_gpus: usize,
    max_seq: usize,
    cuda_graphs: bool,
    gpu_expert_limit: usize,
    vision_enabled: bool,
    vision_label: String,
    reasoning_efforts: Vec<&'static str>,
}

#[derive(Serialize, Clone)]
struct NetworkInfo {
    bind: String,
    primary_url: String,
    secondary_url: String,
}

#[derive(Serialize, Clone, Default)]
struct RuntimeStats {
    requests_served: u64,
    total_tokens_generated: u64,
    last_decode_tps: f64,
    last_prefill_tps: f64,
    last_mtp_accept_pct: f64,
}

#[derive(Serialize)]
struct StatusResponse {
    ok: bool,
    busy: bool,
    uptime_s: u64,
    engine: EngineInfo,
    network: NetworkInfo,
    stats: RuntimeStats,
    cache: CacheStatus,
    gpus: Vec<GpuTelemetry>,
    model_files: Vec<ModelFileInfo>,
}

struct SharedState {
    started_at: Instant,
    busy: AtomicBool,
    req_counter: AtomicU64,
    engine_info: EngineInfo,
    network_info: NetworkInfo,
    stats: Mutex<RuntimeStats>,
    cache_status: Mutex<CacheStatus>,
    gpu_cache: Mutex<(Option<Instant>, Vec<GpuTelemetry>)>,
    files_cache: Mutex<(Option<Instant>, Vec<ModelFileInfo>)>,
}

enum JobReply {
    Json(mpsc::Sender<Result<ChatResponse, String>>),
    Stream(mpsc::Sender<Vec<u8>>),
}

struct InferenceJob {
    id: String,
    req: ChatRequest,
    reply: JobReply,
}

/// Bridges an `mpsc::Receiver<Vec<u8>>` into `std::io::Read` for chunked SSE streaming.
struct ChannelReader {
    rx: mpsc::Receiver<Vec<u8>>,
    buf: Vec<u8>,
    pos: usize,
}

impl ChannelReader {
    fn new(rx: mpsc::Receiver<Vec<u8>>) -> Self {
        Self {
            rx,
            buf: Vec::new(),
            pos: 0,
        }
    }
}

impl Read for ChannelReader {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if out.is_empty() {
            return Ok(0);
        }
        while self.pos >= self.buf.len() {
            match self.rx.recv() {
                Ok(chunk) => {
                    if chunk.is_empty() {
                        continue;
                    }
                    self.buf = chunk;
                    self.pos = 0;
                }
                Err(_) => return Ok(0),
            }
        }
        let avail = self.buf.len() - self.pos;
        let n = avail.min(out.len());
        out[..n].copy_from_slice(&self.buf[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
}

pub fn split_thinking(text: &str) -> (Option<String>, String) {
    if let Some(end) = text.find("</think>") {
        let reasoning = text[..end].trim().to_string();
        let content = text[end + 8..].trim().to_string();
        let r_opt = if reasoning.is_empty() { None } else { Some(reasoning) };
        (r_opt, content)
    } else {
        (None, text.to_string())
    }
}

/// Render OpenAI `tools` JSON array in Qwen4's exact `<tools>...</tools>` schema.
pub(crate) fn render_qwen4_tools(tools: &[serde_json::Value]) -> String {
    let mut out = String::from(
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
    );
    for tool in tools {
        if tool.get("type").and_then(|v| v.as_str()) == Some("function") && tool.get("function").is_some() {
            if let Ok(s) = serde_json::to_string(tool) {
                out.push_str(&s);
                out.push('\n');
            }
        } else if let Some(func) = tool.get("function") {
            let wrapped = serde_json::json!({ "type": "function", "function": func });
            if let Ok(s) = serde_json::to_string(&wrapped) {
                out.push_str(&s);
                out.push('\n');
            }
        } else {
            let wrapped = serde_json::json!({ "type": "function", "function": tool });
            if let Ok(s) = serde_json::to_string(&wrapped) {
                out.push_str(&s);
                out.push('\n');
            }
        }
    }
    out.push_str("</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>");
    out
}

fn render_qwen4_tool_calls(tool_calls: &[serde_json::Value]) -> String {
    let mut out = String::new();
    for tc in tool_calls {
        let func = tc.get("function").unwrap_or(tc);
        let name = func.get("name").and_then(|v| v.as_str()).unwrap_or("");
        out.push_str("<tool_call>\n<function=");
        out.push_str(name);
        out.push_str(">\n");
        let args_val = func.get("arguments");
        let parsed_map: Option<serde_json::Map<String, serde_json::Value>> = match args_val {
            Some(serde_json::Value::Object(m)) => Some(m.clone()),
            Some(serde_json::Value::String(s)) => serde_json::from_str(s).ok(),
            _ => None,
        };
        if let Some(map) = parsed_map {
            for (k, v) in map {
                out.push_str("<parameter=");
                out.push_str(&k);
                out.push_str(">\n");
                match v {
                    serde_json::Value::String(sv) => out.push_str(&sv),
                    other => out.push_str(&other.to_string()),
                }
                out.push_str("\n</parameter>\n");
            }
        }
        out.push_str("</function>\n</tool_call>");
    }
    out
}

/// Extract Qwen4 `<tool_call><function=...>...</function></tool_call>` blocks into OpenAI `tool_calls`.
pub(crate) fn extract_qwen4_tool_calls(content: &str) -> (String, Option<Vec<serde_json::Value>>) {
    if !content.contains("<tool_call>") {
        return (content.to_string(), None);
    }
    let mut calls = Vec::new();
    let mut clean = String::new();
    let mut rest = content;
    let mut idx = 0usize;
    while let Some(start) = rest.find("<tool_call>") {
        clean.push_str(&rest[..start]);
        let after_start = &rest[start + "<tool_call>".len()..];
        let Some(end) = after_start.find("</tool_call>") else {
            clean.push_str(&rest[start..]);
            rest = "";
            break;
        };
        let block = after_start[..end].trim();
        if let Some(fn_pos) = block.find("<function=") {
            let after_fn = &block[fn_pos + "<function=".len()..];
            if let Some(gt) = after_fn.find('>') {
                let fn_name = after_fn[..gt].trim();
                let fn_body_all = &after_fn[gt + 1..];
                let fn_body = fn_body_all
                    .find("</function>")
                    .map(|p| &fn_body_all[..p])
                    .unwrap_or(fn_body_all);
                let mut args = serde_json::Map::new();
                let mut p_rest = fn_body;
                while let Some(p_start) = p_rest.find("<parameter=") {
                    let after_p = &p_rest[p_start + "<parameter=".len()..];
                    let Some(p_gt) = after_p.find('>') else { break; };
                    let p_name = after_p[..p_gt].trim().to_string();
                    let val_all = &after_p[p_gt + 1..];
                    let Some(p_end) = val_all.find("</parameter>") else { break; };
                    let raw_val = val_all[..p_end]
                        .strip_prefix('\n')
                        .unwrap_or(&val_all[..p_end]);
                    let raw_val = raw_val.strip_suffix('\n').unwrap_or(raw_val);
                    let json_val = serde_json::from_str::<serde_json::Value>(raw_val)
                        .unwrap_or_else(|_| serde_json::Value::String(raw_val.to_string()));
                    args.insert(p_name, json_val);
                    p_rest = &val_all[p_end + "</parameter>".len()..];
                }
                idx += 1;
                let args_str = serde_json::Value::Object(args).to_string();
                calls.push(serde_json::json!({
                    "id": format!("call_qwen4_{}", idx),
                    "type": "function",
                    "function": {
                        "name": fn_name,
                        "arguments": args_str
                    }
                }));
            }
        }
        rest = &after_start[end + "</tool_call>".len()..];
    }
    clean.push_str(rest);
    if calls.is_empty() {
        (content.to_string(), None)
    } else {
        (clean.trim().to_string(), Some(calls))
    }
}

/// Streaming OpenAI SSE event emitted by `SseStreamSplitter`.
#[derive(Debug, PartialEq)]
pub(crate) enum SseDelta {
    Reasoning(String),
    Content(String),
    ToolCall {
        index: usize,
        id: String,
        name: String,
        arguments: String,
    },
}

/// Tag-safe streaming splitter that routes `<think>...</think>` to OpenAI `delta.reasoning_content`,
/// normal prose to `delta.content`, and `<tool_call>...</tool_call>` to OpenAI `delta.tool_calls`.
pub(crate) struct SseStreamSplitter {
    in_thinking: bool,
    parse_tools: bool,
    in_tool_call: bool,
    buf: String,
    tool_buf: String,
    next_tool_index: usize,
    pub(crate) emitted_tool_calls: bool,
}

impl SseStreamSplitter {
    pub(crate) fn new(start_in_thinking: bool, parse_tools: bool) -> Self {
        Self {
            in_thinking: start_in_thinking,
            parse_tools,
            in_tool_call: false,
            buf: String::new(),
            tool_buf: String::new(),
            next_tool_index: 0,
            emitted_tool_calls: false,
        }
    }

    /// Length of the longest suffix of `s` that is a proper non-empty prefix of `tag`.
    fn partial_tag_suffix_len(s: &str, tag: &str) -> usize {
        let max_len = s.len().min(tag.len().saturating_sub(1));
        for len in (1..=max_len).rev() {
            if s.is_char_boundary(s.len() - len) && s.ends_with(&tag[..len]) {
                return len;
            }
        }
        0
    }

    pub(crate) fn push(&mut self, piece: &str) -> Vec<SseDelta> {
        let mut out = Vec::new();
        if piece.is_empty() {
            return out;
        }
        if self.in_tool_call {
            self.tool_buf.push_str(piece);
        } else {
            self.buf.push_str(piece);
        }
        self.drain(&mut out, false);
        out
    }

    pub(crate) fn finish(&mut self) -> Vec<SseDelta> {
        let mut out = Vec::new();
        self.drain(&mut out, true);
        out
    }

    fn drain(&mut self, out: &mut Vec<SseDelta>, eof: bool) {
        loop {
            if self.in_thinking {
                const END_TAG: &str = "</think>";
                if let Some(pos) = self.buf.find(END_TAG) {
                    if pos > 0 {
                        out.push(SseDelta::Reasoning(self.buf[..pos].to_string()));
                    }
                    self.buf.drain(..pos + END_TAG.len());
                    self.in_thinking = false;
                    // Trim a single leading newline right after `</think>` for crisp answer output
                    if self.buf.starts_with('\n') {
                        self.buf.remove(0);
                    }
                    continue;
                }
                if eof {
                    if !self.buf.is_empty() {
                        out.push(SseDelta::Reasoning(std::mem::take(&mut self.buf)));
                    }
                    break;
                }
                let hold = Self::partial_tag_suffix_len(&self.buf, END_TAG);
                let emit_len = self.buf.len() - hold;
                if emit_len > 0 {
                    out.push(SseDelta::Reasoning(self.buf[..emit_len].to_string()));
                    self.buf.drain(..emit_len);
                }
                break;
            } else if self.in_tool_call {
                const TC_END: &str = "</tool_call>";
                if let Some(pos) = self.tool_buf.find(TC_END) {
                    let block_end = pos + TC_END.len();
                    let block = self.tool_buf[..block_end].to_string();
                    let rest = self.tool_buf[block_end..].to_string();
                    self.tool_buf.clear();
                    self.in_tool_call = false;

                    let (leftover, parsed_calls) = extract_qwen4_tool_calls(&block);
                    if let Some(calls) = parsed_calls {
                        for tc in calls {
                            let idx = self.next_tool_index;
                            self.next_tool_index += 1;
                            self.emitted_tool_calls = true;
                            let name = tc["function"]["name"].as_str().unwrap_or("").to_string();
                            let arguments = tc["function"]["arguments"].as_str().unwrap_or("{}").to_string();
                            out.push(SseDelta::ToolCall {
                                index: idx,
                                id: format!("call_qwen4_{}", idx + 1),
                                name,
                                arguments,
                            });
                        }
                    } else if !leftover.is_empty() {
                        out.push(SseDelta::Content(leftover));
                    }
                    if !rest.is_empty() {
                        self.buf.push_str(&rest);
                    }
                    continue;
                }
                if eof && !self.tool_buf.is_empty() {
                    out.push(SseDelta::Content(std::mem::take(&mut self.tool_buf)));
                }
                break;
            } else {
                if !self.parse_tools {
                    if !self.buf.is_empty() {
                        out.push(SseDelta::Content(std::mem::take(&mut self.buf)));
                    }
                    break;
                }
                const TC_START: &str = "<tool_call>";
                if let Some(pos) = self.buf.find(TC_START) {
                    if pos > 0 {
                        out.push(SseDelta::Content(self.buf[..pos].to_string()));
                    }
                    self.tool_buf.push_str(&self.buf[pos..]);
                    self.buf.clear();
                    self.in_tool_call = true;
                    continue;
                }
                if eof {
                    if !self.buf.is_empty() {
                        out.push(SseDelta::Content(std::mem::take(&mut self.buf)));
                    }
                    break;
                }
                let hold = Self::partial_tag_suffix_len(&self.buf, TC_START);
                let emit_len = self.buf.len() - hold;
                if emit_len > 0 {
                    out.push(SseDelta::Content(self.buf[..emit_len].to_string()));
                    self.buf.drain(..emit_len);
                }
                break;
            }
        }
    }
}

fn messages_have_cyrillic(messages: &[ChatMessage]) -> bool {
    let mut cyr = 0usize;
    let mut lat = 0usize;
    for m in messages.iter().rev() {
        if m.role != "user" {
            continue;
        }
        let scan = |s: &str, cyr: &mut usize, lat: &mut usize| {
            for ch in s.chars() {
                if ('\u{0400}'..='\u{04FF}').contains(&ch) {
                    *cyr += 1;
                } else if ch.is_ascii_alphabetic() {
                    *lat += 1;
                }
            }
        };
        match &m.content {
            Some(ChatContent::Text(s)) => scan(s, &mut cyr, &mut lat),
            Some(ChatContent::Parts(parts)) => {
                for p in parts {
                    match p {
                        ContentPartItem::Str(s) => scan(s, &mut cyr, &mut lat),
                        ContentPartItem::Obj(o) => {
                            if let Some(t) = &o.text {
                                scan(t, &mut cyr, &mut lat);
                            }
                        }
                    }
                }
            }
            None => {}
        }
        break;
    }
    cyr >= 4 && cyr * 3 >= lat
}

fn make_header(name: &str, value: &str) -> Option<Header> {
    Header::from_bytes(name.as_bytes(), value.as_bytes()).ok()
}

fn with_cors<R: Read>(mut resp: Response<R>) -> Response<R> {
    if let Some(h) = make_header("Access-Control-Allow-Origin", "*") {
        resp = resp.with_header(h);
    }
    if let Some(h) = make_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS") {
        resp = resp.with_header(h);
    }
    if let Some(h) = make_header("Access-Control-Allow-Headers", "Content-Type, Authorization") {
        resp = resp.with_header(h);
    }
    resp
}

fn respond_text(req: tiny_http::Request, status: u16, content_type: &str, body: impl Into<String>) {
    let mut resp = Response::from_string(body.into()).with_status_code(StatusCode(status));
    if let Some(h) = make_header("Content-Type", content_type) {
        resp = resp.with_header(h);
    }
    if let Some(h) = make_header("Cache-Control", "no-store") {
        resp = resp.with_header(h);
    }
    let _ = req.respond(with_cors(resp));
}

fn detect_network_info(bind_addr: &str) -> NetworkInfo {
    let port = bind_addr.rsplit(':').next().unwrap_or("8890");
    let mut ips: Vec<String> = Vec::new();
    if let Ok(out) = Command::new("ip")
        .args(["-4", "-o", "addr", "show", "scope", "global"])
        .output()
    {
        if out.status.success() {
            let stdout = String::from_utf8_lossy(&out.stdout);
            for line in stdout.lines() {
                let parts: Vec<&str> = line.split_whitespace().collect();
                if let Some(pos) = parts.iter().position(|&p| p == "inet") {
                    if let Some(cidr) = parts.get(pos + 1) {
                        if let Some(ip) = cidr.split('/').next() {
                            if !ip.starts_with("127.") {
                                ips.push(ip.to_string());
                            }
                        }
                    }
                }
            }
        }
    }
    // Cross-platform fallback (Windows / macOS / minimal Linux without `ip`):
    // UDP connect performs a local routing-table lookup without sending any packet.
    if ips.is_empty() {
        for probe in ["1.1.1.1:80", "8.8.8.8:80", "192.168.1.1:80"] {
            if let Ok(sock) = std::net::UdpSocket::bind("0.0.0.0:0") {
                if sock.connect(probe).is_ok() {
                    if let Ok(addr) = sock.local_addr() {
                        let ip = addr.ip();
                        if ip.is_ipv4() && !ip.is_loopback() && !ip.is_unspecified() {
                            ips.push(ip.to_string());
                            break;
                        }
                    }
                }
            }
        }
    }
    ips.sort_by(|a, b| b.cmp(a));
    let primary_ip = ips.first().cloned().unwrap_or_else(|| "127.0.0.1".to_string());
    let secondary_ip = ips
        .get(1)
        .cloned()
        .unwrap_or_else(|| primary_ip.clone());
    NetworkInfo {
        bind: bind_addr.to_string(),
        primary_url: format!("http://{}:{}", primary_ip, port),
        secondary_url: format!("http://{}:{}", secondary_ip, port),
    }
}

fn query_gpus_cached(shared: &SharedState) -> Vec<GpuTelemetry> {
    let is_busy = shared.busy.load(Ordering::Acquire);
    let skip_while_busy = shared.engine_info.num_gpus > 1;
    if let Ok(mut guard) = shared.gpu_cache.lock() {
        // NEVER invoke nvidia-smi while 2-GPU CUDA Graphs + BAR1 P2P spinlocks are actively generating!
        // On single-GPU setups there is no P2P spinlock, so refresh every 1s for real-time load telemetry.
        if is_busy && skip_while_busy && !guard.1.is_empty() {
            return guard.1.clone();
        }
        let ttl = if is_busy {
            Duration::from_secs(1)
        } else {
            Duration::from_secs(2)
        };
        if let Some(ts) = guard.0 {
            if ts.elapsed() < ttl {
                return guard.1.clone();
            }
        }
        let fresh = query_nvidia_smi();
        guard.0 = Some(Instant::now());
        guard.1 = fresh.clone();
        return fresh;
    }
    Vec::new()
}

fn query_nvidia_smi() -> Vec<GpuTelemetry> {
    let out = match Command::new("nvidia-smi")
        .args([
            "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit,clocks.sm,clocks.mem",
            "--format=csv,noheader,nounits",
        ])
        .output()
    {
        Ok(o) if o.status.success() => o,
        _ => return Vec::new(),
    };
    let text = String::from_utf8_lossy(&out.stdout);
    let mut gpus = Vec::new();
    for line in text.lines() {
        let cols: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
        if cols.len() < 10 {
            continue;
        }
        gpus.push(GpuTelemetry {
            index: cols[0].parse().unwrap_or(gpus.len()),
            name: cols[1].to_string(),
            util_pct: cols[2].parse().unwrap_or(0.0),
            mem_used_mib: cols[3].parse().unwrap_or(0.0),
            mem_total_mib: cols[4].parse().unwrap_or(0.0),
            temp_c: cols[5].parse().unwrap_or(0.0),
            power_w: cols[6].parse().unwrap_or(0.0),
            power_limit_w: cols[7].parse().unwrap_or(500.0),
            sm_clock_mhz: cols[8].parse().unwrap_or(0),
            mem_clock_mhz: cols[9].parse().unwrap_or(0),
        });
    }
    gpus
}

fn scan_model_files_cached(shared: &SharedState) -> Vec<ModelFileInfo> {
    if let Ok(mut guard) = shared.files_cache.lock() {
        if let Some(ts) = guard.0 {
            if ts.elapsed() < Duration::from_secs(20) {
                return guard.1.clone();
            }
        }
        let fresh = scan_model_files(&shared.engine_info.model_label, &shared.engine_info.mtp_label, &shared.engine_info.vision_label);
        guard.0 = Some(Instant::now());
        guard.1 = fresh.clone();
        return fresh;
    }
    Vec::new()
}

fn scan_model_files(active_model: &str, active_mtp: &str, active_vision: &str) -> Vec<ModelFileInfo> {
    let mut files = Vec::new();
    let base = models_base_dir();
    let unc = base.join("qwen4-35b-a3b-uncensored");
    let dirs = [
        ("nvfp4", unc.join("nvfp4")),
        ("q8_0", unc.join("q8_0")),
        ("bf16", unc.join("bf16")),
        ("q4_k", base.join("qwen4-35b-a3b-ud-q4-k-xl")),
        ("q4_k", base.join("qwen4-35b-a3b-ud-iq4-xs")),
        ("gguf", base),
    ];
    for (cat, dir) in dirs {
        if let Ok(entries) = std::fs::read_dir(dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if !path.symlink_metadata().map(|m| m.is_file()).unwrap_or(false) {
                    continue;
                }
                let name = entry.file_name().to_string_lossy().to_string();
                let lower = name.to_ascii_lowercase();
                let detected_cat = if lower.contains("mmproj") {
                    "vision"
                } else if lower.contains("ud-q4") || lower.contains("q4_k") || lower.contains("iq4") {
                    "q4_k"
                } else if lower.ends_with(".nvfp4") {
                    "nvfp4"
                } else if lower.contains("bf16") {
                    "bf16"
                } else if lower.contains("q8_0") {
                    "q8_0"
                } else {
                    cat
                };
                let size_bytes = entry.metadata().map(|m| m.len()).unwrap_or(0);
                let active = name == active_model
                    || (!active_mtp.is_empty() && name == active_mtp)
                    || (!active_vision.is_empty() && name == active_vision);
                files.push(ModelFileInfo {
                    name,
                    category: detected_cat.to_string(),
                    size_bytes,
                    active,
                });
            }
        }
    }
    files.sort_by(|a, b| {
        b.active
            .cmp(&a.active)
            .then_with(|| a.category.cmp(&b.category))
            .then_with(|| a.name.cmp(&b.name))
    });
    files
}

fn benchmarks_json() -> String {
    serde_json::json!({
        "model": "Qwen4-35B-A3B-Uncensored",
        "hardware": "Dual NVIDIA RTX 4090 (24 GiB GDDR6X, PCIe BAR1 P2P) · AVX-512 Host CPU · DDR5",
        "benchmarks": [
            {
                "label": "Full NVFP4 + MTP-Q8_0 (3-step)",
                "gpus_key": "2x",
                "gpu_badge": "2× 4090",
                "prefill_tps": 2406.0,
                "decode_tps": 535.4,
                "before_tps": 451.5,
                "ms_per_tok": 1.87,
                "mtp_accept": "82.3%",
                "vram_per_gpu": "10.6 GiB",
                "highlight": true,
                "notes": "Пик одиночного потока · 100% детерминизм"
            },
            {
                "label": "Full NVFP4 + MTP-NVFP4 (535 MB)",
                "gpus_key": "2x",
                "gpu_badge": "2× 4090",
                "prefill_tps": 2406.0,
                "decode_tps": 533.1,
                "before_tps": 450.6,
                "ms_per_tok": 1.88,
                "mtp_accept": "82.3%",
                "vram_per_gpu": "9.9 GiB",
                "highlight": true,
                "notes": "Активная боевая конфигурация · 5/5 прогонов ровно 82.3%"
            },
            {
                "label": "Cold Prompt: Rust Lock-Free SPSC (256 tok)",
                "gpus_key": "2x",
                "gpu_badge": "2× 4090",
                "prefill_tps": 2380.0,
                "decode_tps": 478.8,
                "before_tps": 264.6,
                "ms_per_tok": 2.09,
                "mtp_accept": "73.1%",
                "vram_per_gpu": "9.9 GiB",
                "highlight": true,
                "notes": "Реальная генерация сложного Rust-кода (+81% к исходному)"
            },
            {
                "label": "Unsloth Dynamic UD-Q4_K_XL + MTP-Q8_0 (3-step)",
                "gpus_key": "2x",
                "gpu_badge": "2× 4090",
                "prefill_tps": 1944.8,
                "decode_tps": 453.2,
                "before_tps": 261.7,
                "ms_per_tok": 2.21,
                "mtp_accept": "71.3%",
                "vram_per_gpu": "12.6 GiB",
                "highlight": true,
                "notes": "Нативные CUDA Q4_K/Q5_K/Q6_K/IQ4_NL · KLD 0.0375 (95.0% от BF16!)"
            },
            {
                "label": "Unsloth Dynamic UD-Q4_K_XL + Embedded blk.40 Q5_K MTP",
                "gpus_key": "2x",
                "gpu_badge": "2× 4090",
                "prefill_tps": 1898.5,
                "decode_tps": 434.0,
                "before_tps": 261.7,
                "ms_per_tok": 2.30,
                "mtp_accept": "69.1%",
                "vram_per_gpu": "11.6 GiB",
                "highlight": false,
                "notes": "Встроенный MTP прямо из GGUF без внешнего файла"
            },
            {
                "label": "Unsloth Dynamic UD-Q4_K_XL (чистый decode без MTP)",
                "gpus_key": "2x",
                "gpu_badge": "2× 4090",
                "prefill_tps": 1993.1,
                "decode_tps": 261.7,
                "before_tps": 248.2,
                "ms_per_tok": 3.82,
                "mtp_accept": null,
                "vram_per_gpu": "11.6 GiB",
                "highlight": false,
                "notes": "Быстрее Q8_0 и MoE-NVFP4 при KLD 0.0375 · нативный __dp4a K-Quant"
            },
            {
                "label": "Q8_0 + MTP-Q8_0 (3-step)",
                "gpus_key": "2x",
                "gpu_badge": "2× 4090",
                "prefill_tps": 2120.0,
                "decode_tps": 410.9,
                "before_tps": 381.5,
                "ms_per_tok": 2.43,
                "mtp_accept": "83.3%",
                "vram_per_gpu": "18.8 GiB",
                "highlight": false,
                "notes": "Максимальная точность (KL = 0.0027) с ускорением MTP"
            },
            {
                "label": "MoE-NVFP4 (from BF16) + MTP-BF16",
                "gpus_key": "2x",
                "gpu_badge": "2× 4090",
                "prefill_tps": 2190.0,
                "decode_tps": 364.2,
                "before_tps": 324.0,
                "ms_per_tok": 2.75,
                "mtp_accept": "83.3%",
                "vram_per_gpu": "13.2 GiB",
                "highlight": false,
                "notes": "BF16 внимание + NVFP4 эксперты"
            },
            {
                "label": "Full NVFP4 (чистый decode без MTP)",
                "gpus_key": "2x",
                "gpu_badge": "2× 4090",
                "prefill_tps": 2406.0,
                "decode_tps": 320.8,
                "before_tps": 257.5,
                "ms_per_tok": 3.12,
                "mtp_accept": null,
                "vram_per_gpu": "9.63 GiB",
                "highlight": false,
                "notes": "Работает при любой температуре семплинга (+24.6%)"
            },
            {
                "label": "Q8_0 (чистый decode без MTP)",
                "gpus_key": "2x",
                "gpu_badge": "2× 4090",
                "prefill_tps": 2120.0,
                "decode_tps": 248.2,
                "before_tps": 220.8,
                "ms_per_tok": 4.03,
                "mtp_accept": null,
                "vram_per_gpu": "17.82 GiB",
                "highlight": false,
                "notes": "Эталонное 8-битное качество"
            },
            {
                "label": "MoE-NVFP4 (from BF16, без MTP)",
                "gpus_key": "2x",
                "gpu_badge": "2× 4090",
                "prefill_tps": 2190.0,
                "decode_tps": 214.4,
                "before_tps": 190.6,
                "ms_per_tok": 4.66,
                "mtp_accept": null,
                "vram_per_gpu": "11.5 GiB",
                "highlight": false,
                "notes": "Гибрид BF16 dense + NVFP4 MoE"
            },
            {
                "label": "Qwen Thinking (T=1.0) + MTP Rejection Sampling",
                "gpus_key": "2x",
                "gpu_badge": "2× 4090",
                "prefill_tps": 1702.3,
                "decode_tps": 427.4,
                "before_tps": 149.9,
                "ms_per_tok": 2.34,
                "mtp_accept": "54.7%",
                "vram_per_gpu": "9.9 GiB",
                "highlight": true,
                "notes": "Русский <think> 512 tok · GPU Top-32 + MTP k=2 (+185% к исходному)"
            },
            {
                "label": "Creative (T=0.7) + MTP Rejection Sampling",
                "gpus_key": "2x",
                "gpu_badge": "2× 4090",
                "prefill_tps": 1408.7,
                "decode_tps": 408.8,
                "before_tps": 227.0,
                "ms_per_tok": 2.45,
                "mtp_accept": "50.0%",
                "vram_per_gpu": "9.9 GiB",
                "highlight": false,
                "notes": "Стохастический семплинг с точным MTP (+80%)"
            },
            {
                "label": "Full NVFP4 @ 4096 ctx + MTP (Split-KV QSA)",
                "gpus_key": "2x",
                "gpu_badge": "2× 4090",
                "prefill_tps": 2195.7,
                "decode_tps": 365.7,
                "before_tps": 171.3,
                "ms_per_tok": 2.73,
                "mtp_accept": "63.6%",
                "vram_per_gpu": "10.1 GiB",
                "highlight": true,
                "notes": "Длинный контекст 4K · 16-split FlashDecoding (128 CTA) + MTP"
            },
            {
                "label": "Full NVFP4 @ 4096 ctx (Split-KV QSA, без MTP)",
                "gpus_key": "2x",
                "gpu_badge": "2× 4090",
                "prefill_tps": 2293.8,
                "decode_tps": 227.3,
                "before_tps": 171.3,
                "ms_per_tok": 4.40,
                "mtp_accept": null,
                "vram_per_gpu": "10.1 GiB",
                "highlight": false,
                "notes": "Длинный контекст 4K · Split-KV 128 CTA (+32.7% к 8-CTA QSA)"
            },
            {
                "label": "Full NVFP4 + MTP-NVFP4 (1 карта, 256K Q8_KV + Vision)",
                "gpus_key": "1x",
                "gpu_badge": "1× 4090",
                "prefill_tps": 2194.9,
                "decode_tps": 403.1,
                "before_tps": 265.4,
                "ms_per_tok": 2.48,
                "mtp_accept": "80.6%",
                "vram_per_gpu": "18.30 GiB",
                "highlight": true,
                "notes": "Активный 1-GPU профиль · 256/256 VRAM + 256K Q8_KV + BF16 Vision + Prefix Cache · GPU 1 свободна"
            },
            {
                "label": "Full NVFP4 + MTP-Q8_0 (1 карта)",
                "gpus_key": "1x",
                "gpu_badge": "1× 4090",
                "prefill_tps": 2288.8,
                "decode_tps": 397.0,
                "before_tps": 335.0,
                "ms_per_tok": 2.52,
                "mtp_accept": "75.5%",
                "vram_per_gpu": "20.5 GiB",
                "highlight": false,
                "notes": "Вся 35B модель + MTP помещается на одну RTX 4090"
            },
            {
                "label": "Unsloth Dynamic UD-IQ4_XS + MTP-Q8_0 (1 карта, 32K + Vision)",
                "gpus_key": "1x",
                "gpu_badge": "1× 4090",
                "prefill_tps": 1573.9,
                "decode_tps": 352.4,
                "before_tps": 216.5,
                "ms_per_tok": 2.84,
                "mtp_accept": "83.3%",
                "vram_per_gpu": "18.18 GiB",
                "highlight": true,
                "notes": "256/256 VRAM · Fused Q6_K HC + PRMT IQ4_XS + MTP K=2 · 95.2% от BF16 · GPU 1 свободна"
            },
            {
                "label": "Unsloth Dynamic UD-IQ4_XS + blk.40 MTP (1 карта, 65K + Vision)",
                "gpus_key": "1x",
                "gpu_badge": "1× 4090",
                "prefill_tps": 1535.3,
                "decode_tps": 349.5,
                "before_tps": 216.5,
                "ms_per_tok": 2.86,
                "mtp_accept": "83.3%",
                "vram_per_gpu": "18.18 GiB",
                "highlight": true,
                "notes": "Активный 1-GPU профиль · Fused Q6_K HC + PRMT IQ4_XS · 256/256 VRAM + 65K + Vision · GPU 1 свободна"
            },
            {
                "label": "Unsloth Dynamic UD-Q4_K_XL + Zero-Copy MTP (1 карта)",
                "gpus_key": "1x",
                "gpu_badge": "1× 4090",
                "prefill_tps": 658.8,
                "decode_tps": 230.2,
                "before_tps": 202.0,
                "ms_per_tok": 4.34,
                "mtp_accept": "67.0%",
                "vram_per_gpu": "21.2 GiB",
                "highlight": false,
                "notes": "248/256 экспертов в VRAM + 8 Zero-Copy pinned DDR5 + CUDA Graphs"
            },
            {
                "label": "Unsloth Dynamic UD-IQ4_XS (1 карта, чистый decode, 65K)",
                "gpus_key": "1x",
                "gpu_badge": "1× 4090",
                "prefill_tps": 1586.0,
                "decode_tps": 216.5,
                "before_tps": 202.0,
                "ms_per_tok": 4.62,
                "mtp_accept": null,
                "vram_per_gpu": "18.18 GiB",
                "highlight": false,
                "notes": "256/256 экспертов в VRAM · Fused Q6_K HC · быстрее UD-Q4_K_XL при 95.2% точности от BF16"
            },
            {
                "label": "Unsloth Dynamic UD-Q4_K_XL (1 карта, чистый decode, 8K)",
                "gpus_key": "1x",
                "gpu_badge": "1× 4090",
                "prefill_tps": 1690.3,
                "decode_tps": 202.0,
                "before_tps": 166.1,
                "ms_per_tok": 4.95,
                "mtp_accept": null,
                "vram_per_gpu": "22.42 GiB",
                "highlight": false,
                "notes": "256/256 VRAM без MTP/Vision · с Vision + 32K Zero-Copy: 166.1 tok/s"
            },
            {
                "label": "MoE-NVFP4 (from Q8_0) + MTP (1 карта)",
                "gpus_key": "1x",
                "gpu_badge": "1× 4090",
                "prefill_tps": 1980.0,
                "decode_tps": 333.7,
                "before_tps": 298.0,
                "ms_per_tok": 3.00,
                "mtp_accept": "83.3%",
                "vram_per_gpu": "21.4 GiB",
                "highlight": false,
                "notes": "Q8_0 dense + NVFP4 MoE на 1× RTX 4090"
            },
            {
                "label": "Full NVFP4 (1 карта, без MTP)",
                "gpus_key": "1x",
                "gpu_badge": "1× 4090",
                "prefill_tps": 2288.8,
                "decode_tps": 266.3,
                "before_tps": 225.3,
                "ms_per_tok": 3.76,
                "mtp_accept": null,
                "vram_per_gpu": "18.57 GiB",
                "highlight": false,
                "notes": "853 GB/s MoE эффективной ПСП на одной RTX 4090 (+18.2%)"
            },
            {
                "label": "MoE-NVFP4 (from Q8_0, 1 карта)",
                "gpus_key": "1x",
                "gpu_badge": "1× 4090",
                "prefill_tps": 1980.0,
                "decode_tps": 203.4,
                "before_tps": 182.9,
                "ms_per_tok": 4.92,
                "mtp_accept": null,
                "vram_per_gpu": "20.8 GiB",
                "highlight": false,
                "notes": "Чистый decode без MTP (+11.2%)"
            }
        ],
        "kernel_breakdown": [
            { "name": "9-Slot NVFP4 MoE (gate+up+down)", "us": 1060, "color": "#00e5a0" },
            { "name": "Hyper-Connections Q8_0 __dp4a", "us": 660, "color": "#38bdf8" },
            { "name": "30× DeltaNet + 10× QSA + PLE", "us": 590, "color": "#818cf8" },
            { "name": "BAR1 P2P AllReduce (80 syncs)", "us": 395, "color": "#f59e0b" },
            { "name": "LM Head + Router + Norms", "us": 415, "color": "#fb7185" }
        ],
        "fidelity": [
            {
                "pair": "1× GPU vs 2× GPU (Full NVFP4)",
                "kl": "0.0438",
                "cos_sim": "0.9799",
                "parity": "64 / 64 (100%)",
                "note": "Идентичная последовательность токенов за счёт детерминированного BF16 роутера"
            },
            {
                "pair": "1× GPU vs 2× GPU (Q8_0)",
                "kl": "0.00267",
                "cos_sim": "0.9951",
                "parity": "64 / 64 (100%)",
                "note": "Микроскопическое расхождение только в порядке FP32 аккумуляции"
            },
            {
                "pair": "BF16 (107 GB) vs MoE-NVFP4",
                "kl": "0.0699",
                "cos_sim": "0.9283",
                "parity": "Высокая",
                "note": "BF16 dense-слои + 4-битные E2M1 эксперты"
            },
            {
                "pair": "BF16 (107 GB) vs Unsloth UD-IQ4_XS (1× 4090)",
                "kl": "0.0532",
                "cos_sim": "95.2% / 95.3%",
                "parity": "IQ4_XS rel_l2 2.3e-7",
                "note": "Лучший Q4 для 1× RTX 4090: все 256/256 экспертов + blk.40 MTP + Vision + 65K ctx на GPU 0"
            },
            {
                "pair": "BF16 (107 GB) vs Unsloth UD-Q4_K_XL",
                "kl": "0.0375",
                "cos_sim": "95.0% / 95.3%",
                "parity": "K-Quant exact",
                "note": "Эталонный Q4 для 2× RTX 4090 (453 tok/s, 262K ctx)"
            },
            {
                "pair": "BF16 (107 GB) vs Full NVFP4",
                "kl": "0.089",
                "cos_sim": "0.9122",
                "parity": "Улучшено (+0.0071)",
                "note": "Максимальная скорость: 406 tok/s на 1× 4090 и 535 tok/s на 2× 4090"
            },
            {
                "pair": "RU Thinking тест (17 овец)",
                "kl": "—",
                "cos_sim": "—",
                "parity": "Верно (18 овец)",
                "note": "Чистая русская цепочка <think> без обрыва и без галлюцинаций"
            }
        ]
    })
    .to_string()
}

fn drain_valid_utf8(pending: &mut Vec<u8>) -> Option<String> {
    if pending.is_empty() {
        return None;
    }
    match std::str::from_utf8(pending) {
        Ok(s) => {
            let out = s.to_string();
            pending.clear();
            Some(out)
        }
        Err(e) => {
            let valid_len = e.valid_up_to();
            if valid_len > 0 {
                let out = String::from_utf8_lossy(&pending[..valid_len]).into_owned();
                pending.drain(..valid_len);
                Some(out)
            } else if let Some(err_len) = e.error_len() {
                // Invalid byte sequence: skip bad bytes safely
                pending.drain(..err_len);
                None
            } else {
                // Incomplete trailing UTF-8 multibyte sequence: wait for next token
                None
            }
        }
    }
}

/// Extract key `<|im_end|>` message boundaries from tokenized prompt so follow-up turns
/// (including clients that strip `<think>`) and repeated system prompts achieve ~99-100% prefix hits.
fn extract_checkpoint_hints(tokenizer: &Qwen4Tokenizer, prompt_ids: &[i32]) -> Vec<usize> {
    let end_toks = tokenizer.encode("<|im_end|>", true);
    let Some(&im_end_id) = end_toks.first() else {
        return Vec::new();
    };
    let mut all_bounds = Vec::new();
    for (i, &tid) in prompt_ids.iter().enumerate() {
        if tid == im_end_id {
            let boundary = i + 1;
            if boundary > 0 && boundary < prompt_ids.len() {
                all_bounds.push(boundary);
            }
        }
    }
    let mut hints = Vec::with_capacity(5);
    // Cache both the Qwen4 effort/tools system turn AND user system prompt
    for &b in all_bounds.iter().take(2) {
        if !hints.contains(&b) {
            hints.push(b);
        }
    }
    // Keep the last 2 message boundaries (e.g. previous assistant end + latest user end)
    let tail_start = all_bounds.len().saturating_sub(2);
    for &b in &all_bounds[tail_start..] {
        if !hints.contains(&b) {
            hints.push(b);
        }
    }
    hints.sort_unstable();
    hints
}

fn update_cache_status(shared: &SharedState, summary: PrefixCacheSummary, last_cached: usize, prompt_len: usize) {
    if let Ok(mut cs) = shared.cache_status.lock() {
        cs.enabled = true;
        cs.active_tokens = summary.active_tokens;
        cs.active_checkpoints = summary.active_checkpoints;
        cs.archived_sessions = summary.archived_sessions;
        cs.archived_bytes = summary.archived_bytes;
        cs.cache_hits = summary.cache_hits;
        cs.ram_session_hits = summary.ram_session_hits;
        cs.total_saved_tokens = summary.total_saved_tokens;
        cs.last_cached_tokens = last_cached;
        cs.last_cache_hit_pct = if prompt_len > 0 {
            (last_cached as f64 / prompt_len as f64) * 100.0
        } else {
            0.0
        };
    }
}

struct BusyGuard<'a>(&'a AtomicBool);
impl Drop for BusyGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::SeqCst);
    }
}

struct BuiltPrompt {
    prompt_tokens: Vec<i32>,
    cache_key_tokens: Vec<i32>,
    mrope_positions: Vec<[i32; 3]>,
    final_rope_delta: i32,
    encoded_images: Vec<(usize, EncodedImage)>,
    vision_encode_ms: f64,
    vision_tokens: usize,
    image_count: usize,
}

fn image_cache_key(hash: u64, ny: usize, nx: usize, idx: usize) -> i32 {
    let mixed = match idx {
        0 => hash ^ ((ny as u64) << 16) ^ (nx as u64),
        1 => hash.rotate_right(30) ^ ((nx as u64) << 16) ^ (ny as u64),
        _ => hash
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add((idx as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)),
    };
    -1 - ((mixed & 0x3FFF_FFFF) as i32)
}

fn flush_text_segment(
    tokenizer: &Qwen4Tokenizer,
    pending_text: &mut String,
    prompt_tokens: &mut Vec<i32>,
    cache_key_tokens: &mut Vec<i32>,
    mrope_positions: &mut Vec<[i32; 3]>,
    cur_rope_pos: &mut i32,
) {
    if pending_text.is_empty() {
        return;
    }
    let toks = tokenizer.encode(pending_text, true);
    pending_text.clear();
    for tid in toks {
        prompt_tokens.push(tid);
        cache_key_tokens.push(tid);
        let p = *cur_rope_pos;
        mrope_positions.push([p, p, p]);
        *cur_rope_pos += 1;
    }
}

fn build_multimodal_prompt(
    engine: &mut Qwen4Engine,
    tokenizer: &Qwen4Tokenizer,
    messages: &[ChatMessage],
    effort: ReasoningEffort,
    tools: Option<&[serde_json::Value]>,
    preserve_thinking: bool,
) -> Result<BuiltPrompt> {
    let mut prompt_tokens: Vec<i32> = Vec::new();
    let mut cache_key_tokens: Vec<i32> = Vec::new();
    let mut mrope_positions: Vec<[i32; 3]> = Vec::new();
    let mut encoded_images: Vec<(usize, EncodedImage)> = Vec::new();
    let mut pending_text = String::new();
    let mut cur_rope_pos: i32 = 0;
    let mut vision_encode_ms = 0.0f64;
    let mut vision_tokens = 0usize;
    let mut image_count = 0usize;

    // Exact Qwen4 native first system turn: `Reasoning effort is set to <off|low|high|xhigh>.` + optional tools
    pending_text.push_str("<|im_start|>system\nReasoning effort is set to ");
    pending_text.push_str(effort.native_effort_str());
    pending_text.push('.');
    if let Some(tlist) = tools {
        if !tlist.is_empty() {
            pending_text.push_str("\n\n");
            pending_text.push_str(&render_qwen4_tools(tlist));
        }
    }
    pending_text.push_str("<|im_end|>\n");

    let last_user_idx = if !preserve_thinking {
        messages
            .iter()
            .enumerate()
            .rev()
            .find(|(_, m)| m.role == "user")
            .map(|(i, _)| i)
    } else {
        None
    };

    for (msg_idx, m) in messages.iter().enumerate() {
        let role = if m.role == "developer" {
            "system"
        } else {
            m.role.as_str()
        };
        pending_text.push_str("<|im_start|>");
        pending_text.push_str(role);
        pending_text.push('\n');

        if role == "assistant" {
            let keep_r = match last_user_idx {
                Some(lu) => msg_idx >= lu,
                None => true,
            };
            let reasoning = if keep_r {
                m.reasoning_content
                    .as_deref()
                    .or(m.reasoning.as_deref())
                    .map(str::trim)
                    .unwrap_or("")
            } else {
                ""
            };
            pending_text.push_str("<think>");
            pending_text.push_str(reasoning);
            pending_text.push_str("</think>");
        }

        match &m.content {
            None => {}
            Some(ChatContent::Text(s)) => {
                if role == "assistant" {
                    pending_text.push_str(s.trim());
                } else {
                    pending_text.push_str(s);
                }
            }
            Some(ChatContent::Parts(parts)) => {
                for item in parts {
                    match item {
                        ContentPartItem::Str(s) => pending_text.push_str(s),
                        ContentPartItem::Obj(obj) => {
                            let img_url = obj
                                .image_url
                                .as_ref()
                                .map(|u| u.as_str())
                                .or(obj.image.as_deref());
                            let is_image = matches!(
                                obj.kind.as_str(),
                                "image_url" | "image" | "input_image"
                            ) || img_url.is_some();

                            if is_image {
                                let url = img_url.ok_or_else(|| {
                                    anyhow!("image part is missing image_url/image field")
                                })?;
                                flush_text_segment(
                                    tokenizer,
                                    &mut pending_text,
                                    &mut prompt_tokens,
                                    &mut cache_key_tokens,
                                    &mut mrope_positions,
                                    &mut cur_rope_pos,
                                );
                                let bytes = decode_image_url(url)?;
                                let vision = engine.vision.as_mut().ok_or_else(|| {
                                    anyhow!("Vision encoder (mmproj) is not loaded on this server")
                                })?;
                                let enc = vision.encode_image_bytes(&bytes)?;
                                eprintln!(
                                    "[vision] image {}x{} -> {}x{} ({} tok) in {:.1}ms (hash={:016x})",
                                    enc.width, enc.height, enc.nx, enc.ny, enc.n_tokens(), enc.encode_ms, enc.image_hash
                                );
                                vision_encode_ms += enc.encode_ms;
                                let n_vis = enc.n_tokens();
                                vision_tokens += n_vis;
                                image_count += 1;

                                prompt_tokens.push(VISION_START_TOKEN);
                                cache_key_tokens.push(VISION_START_TOKEN);
                                mrope_positions.push([cur_rope_pos, cur_rope_pos, cur_rope_pos]);
                                cur_rope_pos += 1;

                                let span_start = prompt_tokens.len();
                                let p0 = cur_rope_pos;
                                for r in 0..enc.ny {
                                    for c in 0..enc.nx {
                                        let idx = r * enc.nx + c;
                                        prompt_tokens.push(IMAGE_PAD_TOKEN);
                                        cache_key_tokens.push(image_cache_key(
                                            enc.image_hash,
                                            enc.ny,
                                            enc.nx,
                                            idx,
                                        ));
                                        mrope_positions.push([p0, p0 + r as i32, p0 + c as i32]);
                                    }
                                }
                                cur_rope_pos = p0 + (enc.ny.max(enc.nx) as i32);

                                prompt_tokens.push(VISION_END_TOKEN);
                                cache_key_tokens.push(VISION_END_TOKEN);
                                mrope_positions.push([cur_rope_pos, cur_rope_pos, cur_rope_pos]);
                                cur_rope_pos += 1;

                                encoded_images.push((span_start, enc));
                            } else if let Some(t) = &obj.text {
                                pending_text.push_str(t);
                            }
                        }
                    }
                }
            }
        }
        if role == "assistant" {
            if let Some(tcs) = &m.tool_calls {
                if !tcs.is_empty() {
                    pending_text.push_str(&render_qwen4_tool_calls(tcs));
                }
            }
        }
        if role == "tool" {
            pending_text.push('\n');
        }
        pending_text.push_str("<|im_end|>\n");
    }

    pending_text.push_str("<|im_start|>assistant\n<think>");
    if !effort.is_thinking() {
        pending_text.push_str("</think>");
    }
    flush_text_segment(
        tokenizer,
        &mut pending_text,
        &mut prompt_tokens,
        &mut cache_key_tokens,
        &mut mrope_positions,
        &mut cur_rope_pos,
    );

    let final_rope_delta = cur_rope_pos - (prompt_tokens.len() as i32);
    Ok(BuiltPrompt {
        prompt_tokens,
        cache_key_tokens,
        mrope_positions,
        final_rope_delta,
        encoded_images,
        vision_encode_ms,
        vision_tokens,
        image_count,
    })
}

fn process_job(
    engine: &mut Qwen4Engine,
    tokenizer: &Qwen4Tokenizer,
    model_label: &str,
    shared: &SharedState,
    job: InferenceJob,
) {
    shared.busy.store(true, Ordering::SeqCst);
    let _busy_guard = BusyGuard(&shared.busy);

    let effort_str = job
        .req
        .reasoning_effort
        .as_deref()
        .or_else(|| job.req.reasoning.as_ref().and_then(|r| r.effort.as_deref()));
    let thinking_flag = job.req.thinking.or(job.req.enable_thinking);
    let model_hint_effort = if effort_str.is_none() && thinking_flag.is_none() {
        job.req.model.as_deref().and_then(|m| {
            let low = m.to_ascii_lowercase();
            if low.contains("ultra") {
                Some("ultra")
            } else if low.ends_with("-max") || low.ends_with("_max") {
                Some("max")
            } else {
                None
            }
        })
    } else {
        None
    };
    let effort = match ReasoningEffort::from_effort_and_thinking(
        effort_str.or(model_hint_effort),
        thinking_flag,
    ) {
        Ok(e) => e,
        Err(e) => {
            let err_str = e.to_string();
            match job.reply {
                JobReply::Json(tx) => {
                    let _ = tx.send(Err(err_str));
                }
                JobReply::Stream(tx) => {
                    let err_chunk = serde_json::json!({ "error": err_str });
                    let _ = tx.send(format!("data: {}\n\n", err_chunk).into_bytes());
                    let _ = tx.send(b"data: [DONE]\n\n".to_vec());
                }
            }
            return;
        }
    };
    let thinking = effort.is_thinking();
    let requested_max_tokens = job
        .req
        .max_completion_tokens
        .or(job.req.max_tokens)
        .unwrap_or_else(|| effort.default_max_tokens());
    // Follow Qwen4's native template by default: keep interleaved thinking within the active turn
    // (preserving 99%+ prefix cache hits across tool calls), while stripping prior completed turns' <think>.
    let preserve_thinking = job.req.preserve_thinking.unwrap_or(false);
    let is_cyrillic = messages_have_cyrillic(&job.req.messages);
    let has_tools = job.req.tools.as_ref().map(|t| !t.is_empty()).unwrap_or(false);

    let built = match build_multimodal_prompt(
        engine,
        tokenizer,
        &job.req.messages,
        effort,
        job.req.tools.as_deref(),
        preserve_thinking,
    ) {
        Ok(b) => b,
        Err(e) => {
            let err_str = e.to_string();
            match job.reply {
                JobReply::Json(tx) => {
                    let _ = tx.send(Err(err_str));
                }
                JobReply::Stream(tx) => {
                    let err_chunk = serde_json::json!({ "error": err_str });
                    let _ = tx.send(format!("data: {}\n\n", err_chunk).into_bytes());
                    let _ = tx.send(b"data: [DONE]\n\n".to_vec());
                }
            }
            return;
        }
    };

    // Enforce explicit context window bounds before touching KV cache!
    let max_seq = engine.opts.max_seq;
    if built.prompt_tokens.len() + 4 >= max_seq {
        let err_str = format!(
            "context_length_exceeded: prompt has {} tokens, which exceeds server max_seq={} (need at least 4 tokens of headroom)",
            built.prompt_tokens.len(),
            max_seq
        );
        match job.reply {
            JobReply::Json(tx) => {
                let _ = tx.send(Err(err_str));
            }
            JobReply::Stream(tx) => {
                let err_chunk = serde_json::json!({ "error": { "message": err_str, "type": "invalid_request_error", "code": "context_length_exceeded" } });
                let _ = tx.send(format!("data: {}\n\n", err_chunk).into_bytes());
                let _ = tx.send(b"data: [DONE]\n\n".to_vec());
            }
        }
        return;
    }
    let max_tokens = requested_max_tokens.min(max_seq.saturating_sub(built.prompt_tokens.len() + 4));
    let thinking_ctrl = ThinkingControl::from_effort(
        tokenizer,
        effort,
        max_tokens,
        is_cyrillic,
        has_tools,
        job.req.thinking_passes,
        job.req.min_thinking_tokens,
        job.req.max_thinking_tokens,
    );

    let has_images = !built.encoded_images.is_empty();
    let mm_prompt = MultimodalPrompt {
        prompt_tokens: &built.prompt_tokens,
        cache_key_tokens: &built.cache_key_tokens,
        mrope_positions: if has_images {
            &built.mrope_positions
        } else {
            &[]
        },
        final_rope_delta: if has_images {
            built.final_rope_delta
        } else {
            0
        },
        image_spans: built
            .encoded_images
            .iter()
            .map(|(start, img)| (*start, img.embeddings.as_slice()))
            .collect(),
    };
    let checkpoint_hints = extract_checkpoint_hints(tokenizer, &built.prompt_tokens);
    let mut sp = if thinking {
        SamplingParams::qwen4_thinking()
    } else {
        SamplingParams::qwen4_non_thinking()
    };
    if let Some(t) = job.req.temperature {
        sp.temperature = t;
        if t <= 0.0 {
            sp.presence_penalty = 0.0;
        }
    }
    if let Some(p) = job.req.top_p {
        sp.top_p = p;
    }
    if let Some(k) = job.req.top_k {
        sp.top_k = k;
    }
    if let Some(pp) = job.req.presence_penalty {
        sp.presence_penalty = pp;
    }
    let mut sampler = Sampler::new(sp);
    let resp_model = job.req.model.unwrap_or_else(|| model_label.to_string());

    match job.reply {
        JobReply::Json(tx) => {
            let res = engine.generate_multimodal_controlled(
                &mm_prompt,
                max_tokens,
                &mut sampler,
                true,
                &checkpoint_hints,
                Some(&thinking_ctrl),
                |t| tokenizer.is_stop(t),
                |_| {},
            );
            match res {
                Ok(stats) => {
                    let full_text = tokenizer.decode(&stats.generated_tokens);
                    let (reasoning, raw_content) = if thinking {
                        split_thinking(&full_text)
                    } else {
                        (None, full_text)
                    };
                    let (content, tool_calls) = if has_tools {
                        extract_qwen4_tool_calls(&raw_content)
                    } else {
                        (raw_content, None)
                    };
                    let finish_reason = if tool_calls.is_some() { "tool_calls" } else { "stop" };
                    let n_gen = stats.generated_tokens.len();
                    let prefill_tps = if stats.prefill_s > 0.0 {
                        stats.evaluated_prompt_tokens as f64 / stats.prefill_s
                    } else {
                        0.0
                    };
                    let decode_tps = if stats.decode_s > 0.0 {
                        n_gen.saturating_sub(1).max(1) as f64 / stats.decode_s
                    } else {
                        0.0
                    };
                    let mtp_accept_pct = if stats.mtp_drafted > 0 {
                        (stats.mtp_accepted as f64 / stats.mtp_drafted as f64) * 100.0
                    } else {
                        0.0
                    };
                    let cache_hit_pct = if stats.prompt_tokens > 0 {
                        (stats.cached_tokens as f64 / stats.prompt_tokens as f64) * 100.0
                    } else {
                        0.0
                    };

                    if let Ok(mut st) = shared.stats.lock() {
                        st.requests_served += 1;
                        st.total_tokens_generated += n_gen as u64;
                        st.last_decode_tps = decode_tps;
                        st.last_prefill_tps = prefill_tps;
                        st.last_mtp_accept_pct = mtp_accept_pct;
                    }
                    update_cache_status(shared, engine.cache_summary(), stats.cached_tokens, stats.prompt_tokens);
                    eprintln!(
                        "[req] {} | effort={} (think={} ext={}) | prompt={} (cached={} {:.1}%, eval={}, imgs={} vis={}tok/{:.1}ms) in {:.1}ms | gen={} decode={:.1} tok/s (MTP {:.1}%)",
                        job.id, effort.as_str(), stats.thinking_tokens, stats.think_extensions,
                        stats.prompt_tokens, stats.cached_tokens, cache_hit_pct,
                        stats.evaluated_prompt_tokens, built.image_count, built.vision_tokens, built.vision_encode_ms,
                        stats.prefill_s * 1000.0,
                        n_gen, decode_tps, mtp_accept_pct
                    );

                    let resp = ChatResponse {
                        id: job.id,
                        object: "chat.completion",
                        model: resp_model,
                        choices: vec![ChatChoice {
                            index: 0,
                            message: AssistantMessage {
                                role: "assistant",
                                reasoning_content: reasoning,
                                content,
                                tool_calls,
                            },
                            finish_reason,
                        }],
                        usage: Usage {
                            prompt_tokens: stats.prompt_tokens,
                            completion_tokens: n_gen,
                            total_tokens: stats.prompt_tokens + n_gen,
                            prompt_tokens_details: PromptTokensDetails {
                                cached_tokens: stats.cached_tokens,
                            },
                        },
                        timings: Timings {
                            prefill_tok_per_s: prefill_tps,
                            decode_tok_per_s: decode_tps,
                            prefill_ms: stats.prefill_s * 1000.0,
                            decode_ms: stats.decode_s * 1000.0,
                            cached_tokens: stats.cached_tokens,
                            evaluated_prompt_tokens: stats.evaluated_prompt_tokens,
                            cache_hit_pct,
                            mtp_drafted: stats.mtp_drafted,
                            mtp_accepted: stats.mtp_accepted,
                            mtp_accept_pct,
                            vision_encode_ms: built.vision_encode_ms,
                            vision_tokens: built.vision_tokens,
                            reasoning_effort: effort.as_str().to_string(),
                            thinking_tokens: stats.thinking_tokens,
                            think_extensions: stats.think_extensions,
                        },
                    };
                    let _ = tx.send(Ok(resp));
                }
                Err(e) => {
                    let _ = tx.send(Err(e.to_string()));
                }
            }
        }
        JobReply::Stream(tx) => {
            let aborted = Arc::new(AtomicBool::new(false));
            let aborted_stop = Arc::clone(&aborted);
            let mut pending = Vec::<u8>::new();
            let mut splitter = SseStreamSplitter::new(thinking, has_tools);
            let job_id = job.id.clone();
            let model_name = resp_model.clone();

            let emit_deltas = |deltas: Vec<SseDelta>,
                               tx: &mpsc::Sender<Vec<u8>>,
                               aborted: &AtomicBool,
                               job_id: &str,
                               model_name: &str| {
                for d in deltas {
                    let delta_json = match d {
                        SseDelta::Reasoning(r) => serde_json::json!({ "reasoning_content": r }),
                        SseDelta::Content(c) => serde_json::json!({ "content": c }),
                        SseDelta::ToolCall { index, id, name, arguments } => serde_json::json!({
                            "tool_calls": [{
                                "index": index,
                                "id": id,
                                "type": "function",
                                "function": {
                                    "name": name,
                                    "arguments": arguments
                                }
                            }]
                        }),
                    };
                    let chunk = serde_json::json!({
                        "id": job_id,
                        "object": "chat.completion.chunk",
                        "model": model_name,
                        "choices": [{
                            "index": 0,
                            "delta": delta_json,
                            "finish_reason": serde_json::Value::Null
                        }]
                    });
                    let line = format!("data: {}\n\n", chunk);
                    if tx.send(line.into_bytes()).is_err() {
                        aborted.store(true, Ordering::Relaxed);
                        break;
                    }
                }
            };

            let res = engine.generate_multimodal_controlled(
                &mm_prompt,
                max_tokens,
                &mut sampler,
                true,
                &checkpoint_hints,
                Some(&thinking_ctrl),
                |t| aborted_stop.load(Ordering::Relaxed) || tokenizer.is_stop(t),
                |tok| {
                    if aborted.load(Ordering::Relaxed) {
                        return;
                    }
                    pending.extend_from_slice(&tokenizer.decode_token_bytes(tok));
                    if let Some(delta_str) = drain_valid_utf8(&mut pending) {
                        let deltas = splitter.push(&delta_str);
                        emit_deltas(deltas, &tx, &aborted, &job_id, &model_name);
                    }
                },
            );

            if !aborted.load(Ordering::Relaxed) {
                if !pending.is_empty() {
                    let tail = String::from_utf8_lossy(&pending).into_owned();
                    let deltas = splitter.push(&tail);
                    emit_deltas(deltas, &tx, &aborted, &job_id, &model_name);
                }
                let final_deltas = splitter.finish();
                emit_deltas(final_deltas, &tx, &aborted, &job_id, &model_name);
            }
            let stream_finish_reason = if splitter.emitted_tool_calls { "tool_calls" } else { "stop" };

            match res {
                Ok(stats) => {
                    let n_gen = stats.generated_tokens.len();
                    let prefill_tps = if stats.prefill_s > 0.0 {
                        stats.evaluated_prompt_tokens as f64 / stats.prefill_s
                    } else {
                        0.0
                    };
                    let decode_tps = if stats.decode_s > 0.0 {
                        n_gen.saturating_sub(1).max(1) as f64 / stats.decode_s
                    } else {
                        0.0
                    };
                    let mtp_accept_pct = if stats.mtp_drafted > 0 {
                        (stats.mtp_accepted as f64 / stats.mtp_drafted as f64) * 100.0
                    } else {
                        0.0
                    };
                    let cache_hit_pct = if stats.prompt_tokens > 0 {
                        (stats.cached_tokens as f64 / stats.prompt_tokens as f64) * 100.0
                    } else {
                        0.0
                    };

                    if let Ok(mut st) = shared.stats.lock() {
                        st.requests_served += 1;
                        st.total_tokens_generated += n_gen as u64;
                        st.last_decode_tps = decode_tps;
                        st.last_prefill_tps = prefill_tps;
                        st.last_mtp_accept_pct = mtp_accept_pct;
                    }
                    update_cache_status(shared, engine.cache_summary(), stats.cached_tokens, stats.prompt_tokens);
                    eprintln!(
                        "[req-sse] {} | effort={} (think={} ext={}) | prompt={} (cached={} {:.1}%, eval={}, imgs={} vis={}tok/{:.1}ms) in {:.1}ms | gen={} decode={:.1} tok/s (MTP {:.1}%)",
                        job.id, effort.as_str(), stats.thinking_tokens, stats.think_extensions,
                        stats.prompt_tokens, stats.cached_tokens, cache_hit_pct,
                        stats.evaluated_prompt_tokens, built.image_count, built.vision_tokens, built.vision_encode_ms,
                        stats.prefill_s * 1000.0,
                        n_gen, decode_tps, mtp_accept_pct
                    );

                    let final_chunk = serde_json::json!({
                        "id": job.id,
                        "object": "chat.completion.chunk",
                        "model": resp_model,
                        "choices": [{
                            "index": 0,
                            "delta": {},
                            "finish_reason": stream_finish_reason
                        }],
                        "usage": Usage {
                            prompt_tokens: stats.prompt_tokens,
                            completion_tokens: n_gen,
                            total_tokens: stats.prompt_tokens + n_gen,
                            prompt_tokens_details: PromptTokensDetails {
                                cached_tokens: stats.cached_tokens,
                            },
                        },
                        "timings": Timings {
                            prefill_tok_per_s: prefill_tps,
                            decode_tok_per_s: decode_tps,
                            prefill_ms: stats.prefill_s * 1000.0,
                            decode_ms: stats.decode_s * 1000.0,
                            cached_tokens: stats.cached_tokens,
                            evaluated_prompt_tokens: stats.evaluated_prompt_tokens,
                            cache_hit_pct,
                            mtp_drafted: stats.mtp_drafted,
                            mtp_accepted: stats.mtp_accepted,
                            mtp_accept_pct,
                            vision_encode_ms: built.vision_encode_ms,
                            vision_tokens: built.vision_tokens,
                            reasoning_effort: effort.as_str().to_string(),
                            thinking_tokens: stats.thinking_tokens,
                            think_extensions: stats.think_extensions,
                        }
                    });
                    let _ = tx.send(format!("data: {}\n\n", final_chunk).into_bytes());
                    let _ = tx.send(b"data: [DONE]\n\n".to_vec());
                }
                Err(e) => {
                    let err_chunk = serde_json::json!({ "error": e.to_string() });
                    let _ = tx.send(format!("data: {}\n\n", err_chunk).into_bytes());
                    let _ = tx.send(b"data: [DONE]\n\n".to_vec());
                }
            }
        }
    }

}

fn handle_http_request(
    mut req: tiny_http::Request,
    shared: Arc<SharedState>,
    job_tx: mpsc::Sender<InferenceJob>,
) {
    let raw_url = req.url().to_string();
    let path = raw_url.split('?').next().unwrap_or(raw_url.as_str());

    if req.method() == &Method::Options {
        let resp = Response::empty(StatusCode(204));
        let _ = req.respond(with_cors(resp));
        return;
    }

    if req.method() == &Method::Get || req.method() == &Method::Head {
        match path {
            "/" | "/index.html" => {
                respond_text(req, 200, "text/html; charset=utf-8", INDEX_HTML);
                return;
            }
            "/styles.css" => {
                respond_text(req, 200, "text/css; charset=utf-8", STYLES_CSS);
                return;
            }
            "/app.js" => {
                respond_text(req, 200, "application/javascript; charset=utf-8", APP_JS);
                return;
            }
            "/favicon.ico" => {
                let _ = req.respond(with_cors(Response::empty(StatusCode(204))));
                return;
            }
            "/api/status" => {
                let stats = shared
                    .stats
                    .lock()
                    .map(|g| g.clone())
                    .unwrap_or_default();
                let cache = shared
                    .cache_status
                    .lock()
                    .map(|g| g.clone())
                    .unwrap_or_default();
                let payload = StatusResponse {
                    ok: true,
                    busy: shared.busy.load(Ordering::SeqCst),
                    uptime_s: shared.started_at.elapsed().as_secs(),
                    engine: shared.engine_info.clone(),
                    network: shared.network_info.clone(),
                    stats,
                    cache,
                    gpus: query_gpus_cached(&shared),
                    model_files: scan_model_files_cached(&shared),
                };
                let body = serde_json::to_string(&payload).unwrap_or_else(|_| "{}".to_string());
                respond_text(req, 200, "application/json; charset=utf-8", body);
                return;
            }
            "/api/benchmarks" => {
                respond_text(req, 200, "application/json; charset=utf-8", benchmarks_json());
                return;
            }
            "/v1/models" => {
                let body = serde_json::json!({
                    "object": "list",
                    "data": [{
                        "id": shared.engine_info.model_label,
                        "object": "model",
                        "owned_by": "qwen4-engine"
                    }]
                })
                .to_string();
                respond_text(req, 200, "application/json; charset=utf-8", body);
                return;
            }
            _ => {
                respond_text(req, 404, "text/plain; charset=utf-8", "not found");
                return;
            }
        }
    }

    if req.method() == &Method::Post && path == "/v1/chat/completions" {
        let mut body = String::new();
        if req.as_reader().read_to_string(&mut body).is_err() {
            respond_text(req, 400, "application/json; charset=utf-8", r#"{"error":"bad body"}"#);
            return;
        }
        let parsed: ChatRequest = match serde_json::from_str(&body) {
            Ok(p) => p,
            Err(e) => {
                let msg = serde_json::json!({ "error": format!("invalid json: {}", e) }).to_string();
                respond_text(req, 400, "application/json; charset=utf-8", msg);
                return;
            }
        };

        let seq = shared.req_counter.fetch_add(1, Ordering::Relaxed) + 1;
        let id = format!("chatcmpl-qwen4-{}", seq);
        let want_stream = parsed.stream.unwrap_or(false);

        if want_stream {
            let (chunk_tx, chunk_rx) = mpsc::channel::<Vec<u8>>();
            let job = InferenceJob {
                id,
                req: parsed,
                reply: JobReply::Stream(chunk_tx),
            };
            if job_tx.send(job).is_err() {
                respond_text(req, 503, "application/json; charset=utf-8", r#"{"error":"engine unavailable"}"#);
                return;
            }
            let mut headers = Vec::new();
            for (k, v) in [
                ("Content-Type", "text/event-stream; charset=utf-8"),
                ("Cache-Control", "no-cache"),
                ("Connection", "keep-alive"),
                ("X-Accel-Buffering", "no"),
                ("Access-Control-Allow-Origin", "*"),
                ("Access-Control-Allow-Methods", "GET, POST, OPTIONS"),
                ("Access-Control-Allow-Headers", "Content-Type, Authorization"),
            ] {
                if let Some(h) = make_header(k, v) {
                    headers.push(h);
                }
            }
            let reader = ChannelReader::new(chunk_rx);
            let resp = Response::new(StatusCode(200), headers, reader, None, None);
            let _ = req.respond(resp);
            return;
        } else {
            let (res_tx, res_rx) = mpsc::channel::<Result<ChatResponse, String>>();
            let job = InferenceJob {
                id,
                req: parsed,
                reply: JobReply::Json(res_tx),
            };
            if job_tx.send(job).is_err() {
                respond_text(req, 503, "application/json; charset=utf-8", r#"{"error":"engine unavailable"}"#);
                return;
            }
            match res_rx.recv() {
                Ok(Ok(chat_resp)) => {
                    let json = serde_json::to_string(&chat_resp).unwrap_or_else(|_| "{}".to_string());
                    respond_text(req, 200, "application/json; charset=utf-8", json);
                }
                Ok(Err(e)) => {
                    let msg = serde_json::json!({ "error": format!("engine error: {}", e) }).to_string();
                    respond_text(req, 500, "application/json; charset=utf-8", msg);
                }
                Err(_) => {
                    respond_text(req, 500, "application/json; charset=utf-8", r#"{"error":"engine worker closed"}"#);
                }
            }
            return;
        }
    }

    respond_text(req, 404, "text/plain; charset=utf-8", "not found");
}

pub fn run_server(
    mut engine: Qwen4Engine,
    tokenizer: Qwen4Tokenizer,
    bind_addr: &str,
    model_label: &str,
) -> Result<()> {
    let server = Server::http(bind_addr).map_err(|e| anyhow::anyhow!("bind {}: {}", bind_addr, e))?;
    let net_info = detect_network_info(bind_addr);

    let has_mtp_weights = engine.has_mtp();
    let mtp_label = engine
        .opts
        .mtp_path
        .as_ref()
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
        .map(|s| s.to_string())
        .unwrap_or_else(|| {
            if has_mtp_weights {
                "embedded-blk40".to_string()
            } else {
                String::new()
            }
        });
    let mtp_enabled = has_mtp_weights && engine.opts.mtp_draft_steps > 0;
    let vision_enabled = engine.vision.is_some();
    let vision_label = engine
        .vision
        .as_ref()
        .map(|v| v.label.clone())
        .unwrap_or_default();

    let init_gpus = query_nvidia_smi();
    let shared = Arc::new(SharedState {
        started_at: Instant::now(),
        busy: AtomicBool::new(false),
        req_counter: AtomicU64::new(0),
        engine_info: EngineInfo {
            model_label: model_label.to_string(),
            mtp_enabled,
            mtp_label,
            mtp_draft_steps: engine.opts.mtp_draft_steps,
            num_gpus: engine.opts.num_gpus,
            max_seq: engine.opts.max_seq,
            cuda_graphs: engine.opts.use_cuda_graphs,
            gpu_expert_limit: engine.gpu_expert_limit,
            vision_enabled,
            vision_label,
            reasoning_efforts: vec!["off", "low", "high", "xhigh", "max", "ultra"],
        },
        network_info: net_info.clone(),
        stats: Mutex::new(RuntimeStats::default()),
        cache_status: Mutex::new(CacheStatus { enabled: true, ..Default::default() }),
        gpu_cache: Mutex::new((Some(Instant::now()), init_gpus)),
        files_cache: Mutex::new((None, Vec::new())),
    });

    let (job_tx, job_rx) = mpsc::channel::<InferenceJob>();

    // Warm up CUDA Graphs (T=1 decode + MTP verify/sync) so the very first LAN request runs at full speed
    {
        let warmup_prompt = tokenizer.encode(
            "Write a detailed Rust implementation of a lock-free ring buffer with acquire-release memory ordering.",
            true,
        );
        let mut sp_greedy = Sampler::new(SamplingParams::greedy());
        let _ = engine.generate(&warmup_prompt, 48, &mut sp_greedy, |_| false, |_| {});
        let mut sp_sample = Sampler::new(SamplingParams::qwen4_thinking());
        let _ = engine.generate(&warmup_prompt, 32, &mut sp_sample, |_| false, |_| {});
        let _ = engine.reset();
    }

    eprintln!(
        "[server] Qwen4 Web Studio + OpenAI API listening on http://{} (LAN: {})",
        bind_addr, net_info.primary_url
    );

    let http_shared = Arc::clone(&shared);
    std::thread::spawn(move || {
        for req in server.incoming_requests() {
            let s = Arc::clone(&http_shared);
            let tx = job_tx.clone();
            std::thread::spawn(move || {
                handle_http_request(req, s, tx);
            });
        }
    });

    // Main thread retains exclusive ownership of CUDA contexts / Qwen4Engine
    while let Ok(job) = job_rx.recv() {
        process_job(&mut engine, &tokenizer, model_label, &shared, job);
    }

    Ok(())
}
