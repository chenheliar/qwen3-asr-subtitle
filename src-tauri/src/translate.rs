//! Subtitle translation through third-party LLM APIs (OpenAI, Gemini,
//! DeepSeek, or any OpenAI-compatible endpoint), implemented in Rust.
//!
//! Cues are translated in batches. The model is asked to return a JSON
//! object `{"translations": [...]}` with exactly one entry per input
//! line, in order, so timestamps stay aligned. Parsing is forgiving:
//! code fences, bare JSON arrays and numbered lines are also accepted,
//! and a batch whose reply has the wrong line count is split in half
//! and retried.

use crate::subtitle::Cue;
use serde::{Deserialize, Serialize};
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc;
use std::time::Duration;

const OPENCODE_BASE: &str = "https://opencode.ai/inference/go/openai/v1";
/// OpenCode's edge rejects non-browser user agents (Cloudflare 1010).
const OPENCODE_USER_AGENT: &str = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36";
static SESSION_SEQ: AtomicU64 = AtomicU64::new(0);

/// Default number of translation batches sent concurrently.
pub const DEFAULT_TRANSLATION_CONCURRENCY: usize = 4;
/// Upper bound accepted from user settings.
pub const MAX_TRANSLATION_CONCURRENCY: usize = 8;
/// Larger batches cut the number of network round trips; wrong-count replies
/// still fall back to splitting in half.
const MAX_BATCH_CUES: usize = 80;
const MAX_BATCH_CHARS: usize = 12000;
/// Retries for transport-level send failures (backoff 0.5s + 1s).
const MAX_SEND_RETRIES: u32 = 2;
/// Retries for HTTP 429/5xx responses (backoff 0.5s + 1s, or Retry-After).
const MAX_HTTP_RETRIES: u32 = 2;

/// A fresh stable session id for one translation job (all batches of a file
/// share it); OpenCode Go requires the x-opencode-session header.
pub fn new_session_id() -> String {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let seq = SESSION_SEQ.fetch_add(1, Ordering::Relaxed);
    format!(
        "ses_{:016x}{:08x}{:08x}",
        nanos as u64,
        (nanos >> 64) as u32,
        (seq as u32) ^ std::process::id()
    )
}

fn is_opencode_url(url: &str) -> bool {
    url.contains("opencode.ai")
}

pub const DEFAULT_PROMPT: &str = "\
你是一名专业的字幕翻译。请把用户给出的字幕逐条翻译成{target_language}。\n\
要求：\n\
1. 保持原意，口语化、自然，符合字幕阅读习惯，每条尽量简短。\n\
2. 人名、地名、专有名词保持一致；不要解释，不要添加原文没有的内容。\n\
3. 输入是 JSON 数组，输出必须是 JSON 对象 {\"translations\": [...]}，\
数组长度与输入完全一致，顺序一一对应，不要合并或拆分条目。\n\
4. 只输出 JSON，不要输出任何其他文字。";

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct TranslationSettings {
    pub enabled: bool,
    /// "openai" | "gemini" | "deepseek" | "custom"
    pub provider: String,
    pub model: String,
    /// Only used by the "custom" OpenAI-compatible provider.
    pub base_url: String,
    /// Display name of the target language, e.g. "英语".
    pub target_language: String,
    /// Short code used in output file names, e.g. "en".
    pub target_code: String,
    /// "translated" | "bilingual"
    pub output_mode: String,
    pub prompt: String,
    /// Terminology table, one entry per line: `原文=译文`.
    #[serde(default)]
    pub glossary: String,
    /// "original_first" | "translation_first" (bilingual line order).
    #[serde(default = "default_bilingual_order")]
    pub bilingual_order: String,
    /// How many batches are translated concurrently (1..=8).
    #[serde(default = "default_translation_concurrency")]
    pub concurrency: usize,
    /// Models checked in settings, offered by the per-feature model pickers.
    #[serde(default)]
    pub models: Vec<String>,
}

fn default_translation_concurrency() -> usize {
    DEFAULT_TRANSLATION_CONCURRENCY
}

fn default_bilingual_order() -> String {
    "original_first".to_string()
}

impl Default for TranslationSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            provider: "openai".to_string(),
            model: default_model("openai").to_string(),
            base_url: String::new(),
            target_language: "中文".to_string(),
            target_code: "zh".to_string(),
            output_mode: "bilingual".to_string(),
            prompt: DEFAULT_PROMPT.to_string(),
            glossary: String::new(),
            bilingual_order: default_bilingual_order(),
            concurrency: default_translation_concurrency(),
            models: Vec::new(),
        }
    }
}

pub fn default_model(provider: &str) -> &'static str {
    match provider {
        "gemini" => "gemini-2.5-flash",
        "deepseek" => "deepseek-chat",
        "opencode" => "deepseek-v4.1-flash",
        _ => "gpt-4o-mini",
    }
}

fn endpoint(settings: &TranslationSettings) -> Result<String, String> {
    match settings.provider.as_str() {
        "openai" => Ok("https://api.openai.com/v1/chat/completions".to_string()),
        "deepseek" => Ok("https://api.deepseek.com/chat/completions".to_string()),
        "opencode" => Ok(format!("{OPENCODE_BASE}/chat/completions")),
        "gemini" => Ok(format!(
            "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent",
            settings.model.trim()
        )),
        "custom" => {
            let base = settings.base_url.trim().trim_end_matches('/');
            if base.is_empty() {
                return Err("请填写自定义接口地址（Base URL）。".to_string());
            }
            let Some((scheme, rest)) = base.split_once("://") else {
                return Err("接口地址格式不正确。".to_string());
            };
            let host = rest.split('/').next().unwrap_or("");
            let host = host.split(':').next().unwrap_or("");
            let allowed = match scheme.to_ascii_lowercase().as_str() {
                "https" => !host.is_empty(),
                "http" => host == "localhost" || host == "127.0.0.1",
                _ => false,
            };
            if !allowed {
                return Err(
                    "接口地址必须使用 https（本地服务可用 http://localhost 或 http://127.0.0.1）。"
                        .to_string(),
                );
            }
            if base.ends_with("/chat/completions") {
                Ok(base.to_string())
            } else {
                Ok(format!("{base}/chat/completions"))
            }
        }
        other => Err(format!("不支持的翻译服务：{other}")),
    }
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct ModelInfo {
    pub id: String,
    pub name: String,
}

fn models_endpoint(settings: &TranslationSettings) -> Result<String, String> {
    match settings.provider.as_str() {
        "openai" => Ok("https://api.openai.com/v1/models".to_string()),
        "deepseek" => Ok("https://api.deepseek.com/models".to_string()),
        "gemini" => Ok("https://generativelanguage.googleapis.com/v1beta/models".to_string()),
        "opencode" => Ok(format!("{OPENCODE_BASE}/models")),
        "custom" => {
            let base = settings.base_url.trim().trim_end_matches('/');
            if base.is_empty() {
                return Err("请填写自定义接口地址（Base URL）。".to_string());
            }
            let base = base.strip_suffix("/chat/completions").unwrap_or(base);
            Ok(format!("{base}/models"))
        }
        other => Err(format!("不支持的翻译服务：{other}")),
    }
}

/// List models offered by the configured provider.
pub fn list_models(
    settings: &TranslationSettings,
    api_key: &str,
) -> Result<Vec<ModelInfo>, String> {
    let provider = settings.provider.as_str();
    if matches!(provider, "openai" | "gemini" | "deepseek") && api_key.trim().is_empty() {
        return Err("请先填写 API Key。".to_string());
    }
    let url = models_endpoint(settings)?;
    let client = http_client(&url)?;
    let mut req = client.get(&url).header("Accept", "application/json");
    if provider == "gemini" {
        if !api_key.trim().is_empty() {
            req = req.header("x-goog-api-key", api_key.trim());
        }
    } else if !api_key.trim().is_empty() {
        req = req.bearer_auth(api_key.trim());
    }
    if provider == "opencode" || is_opencode_url(&url) {
        let session = new_session_id();
        req = req
            .header("User-Agent", OPENCODE_USER_AGENT)
            .header("x-opencode-session", session.as_str());
    }
    let response = req
        .send()
        .map_err(|e| format!("获取模型列表失败（网络问题？）：{e}"))?;
    let status = response.status();
    let text = response
        .text()
        .map_err(|e| format!("读取模型列表失败：{e}"))?;
    if !status.is_success() {
        let hint: String = text.chars().take(300).collect();
        return Err(format!(
            "获取模型列表失败（HTTP {}）：{}",
            status.as_u16(),
            hint.trim()
        ));
    }
    parse_models_response(&text, provider)
}

pub fn parse_models_response(text: &str, provider: &str) -> Result<Vec<ModelInfo>, String> {
    let value: serde_json::Value =
        serde_json::from_str(text).map_err(|e| format!("模型列表响应不是 JSON：{e}"))?;
    let mut models: Vec<ModelInfo> = Vec::new();
    if provider == "gemini" {
        if let Some(arr) = value.get("models").and_then(|v| v.as_array()) {
            for m in arr {
                let raw = m.get("name").and_then(|v| v.as_str()).unwrap_or("");
                let id = raw.strip_prefix("models/").unwrap_or(raw).trim();
                if id.is_empty() {
                    continue;
                }
                if let Some(methods) = m
                    .get("supportedGenerationMethods")
                    .and_then(|v| v.as_array())
                {
                    if !methods.iter().any(|x| x.as_str() == Some("generateContent")) {
                        continue;
                    }
                }
                let name = m
                    .get("displayName")
                    .and_then(|v| v.as_str())
                    .unwrap_or(id);
                models.push(ModelInfo {
                    id: id.to_string(),
                    name: name.to_string(),
                });
            }
        }
    } else {
        let arr = value
            .get("data")
            .and_then(|v| v.as_array())
            .or_else(|| value.as_array());
        if let Some(arr) = arr {
            for m in arr {
                let Some(id) = m
                    .get("id")
                    .and_then(|v| v.as_str())
                    .or_else(|| m.get("name").and_then(|v| v.as_str()))
                else {
                    continue;
                };
                let id = id.trim();
                if id.is_empty() {
                    continue;
                }
                let base_name = m.get("name").and_then(|v| v.as_str()).unwrap_or(id);
                let kind = m.get("type").and_then(|v| v.as_str()).unwrap_or("");
                let name = if !kind.is_empty() && kind != "chat" {
                    format!("{base_name}（{kind}）")
                } else {
                    base_name.to_string()
                };
                models.push(ModelInfo {
                    id: id.to_string(),
                    name,
                });
            }
        }
    }
    models.sort_by(|a, b| a.id.to_lowercase().cmp(&b.id.to_lowercase()));
    models.dedup_by(|a, b| a.id == b.id);
    if models.is_empty() {
        return Err("服务商没有返回可用模型。".to_string());
    }
    Ok(models)
}

pub fn render_prompt(template: &str, target_language: &str) -> String {
    let rendered = template.replace("{target_language}", target_language);
    if rendered.trim().is_empty() {
        DEFAULT_PROMPT.replace("{target_language}", target_language)
    } else {
        rendered
    }
}

/// Parse the terminology table: one `原文=译文` entry per line.
/// Blank lines and lines without `=` are ignored.
pub fn parse_glossary(glossary: &str) -> Vec<(String, String)> {
    glossary
        .lines()
        .filter_map(|line| {
            let (source, target) = line.split_once('=')?;
            let (source, target) = (source.trim(), target.trim());
            if source.is_empty() || target.is_empty() {
                None
            } else {
                Some((source.to_string(), target.to_string()))
            }
        })
        .collect()
}

/// Append terminology requirements to the rendered prompt.
pub fn prompt_with_glossary(template: &str, target_language: &str, glossary: &str) -> String {
    let mut prompt = render_prompt(template, target_language);
    let entries = parse_glossary(glossary);
    if !entries.is_empty() {
        prompt.push_str("\n术语对照（必须严格按此翻译，不要自由发挥）：");
        for (source, target) in entries {
            prompt.push_str(&format!("\n- {source} = {target}"));
        }
    }
    prompt
}

/// Unify recognised text to the glossary's canonical source spelling:
/// case-insensitive occurrences of each 原文 term are rewritten to the
/// exact spelling on the left of `=` (e.g. `chatgpt` -> `ChatGPT`).
pub fn apply_glossary_to_text(text: &str, glossary: &str) -> String {
    let mut out = text.to_string();
    for (source, _target) in parse_glossary(glossary) {
        out = replace_case_insensitive(&out, &source, &source);
    }
    out
}

fn replace_case_insensitive(text: &str, needle: &str, replacement: &str) -> String {
    if needle.is_empty() {
        return text.to_string();
    }
    let lower_needle = needle.to_lowercase();
    // Map byte offsets in the lowercased text back to the original text;
    // lowercasing can change length (e.g. 'İ' -> "i\u{307}").
    let mut lower = String::with_capacity(text.len());
    let mut boundary: Vec<(usize, usize)> = Vec::new();
    for (orig_idx, ch) in text.char_indices() {
        boundary.push((lower.len(), orig_idx));
        for lc in ch.to_lowercase() {
            lower.push(lc);
        }
    }
    boundary.push((lower.len(), text.len()));
    let orig_at = |lower_pos: usize| -> Option<usize> {
        boundary
            .iter()
            .find(|(l, _)| *l == lower_pos)
            .map(|(_, o)| *o)
    };
    let mut out = String::with_capacity(text.len());
    let mut search_from = 0usize;
    let mut last_orig = 0usize;
    while let Some(rel) = lower[search_from..].find(&lower_needle) {
        let start = search_from + rel;
        let end = start + lower_needle.len();
        let (Some(orig_start), Some(orig_end)) = (orig_at(start), orig_at(end)) else {
            break;
        };
        out.push_str(&text[last_orig..orig_start]);
        out.push_str(replacement);
        last_orig = orig_end;
        search_from = end;
    }
    out.push_str(&text[last_orig..]);
    out
}

fn http_client(url: &str) -> Result<reqwest::blocking::Client, String> {
    let mut builder = reqwest::blocking::Client::builder().timeout(Duration::from_secs(180));
    // Local services must never go through a system proxy; remote APIs
    // should honour one (needed behind corporate / regional proxies).
    let host = url.split_once("://").map(|(_, rest)| rest).unwrap_or(url);
    let host = host.split('/').next().unwrap_or("");
    let host = host.split(':').next().unwrap_or("");
    if host == "localhost" || host == "127.0.0.1" {
        builder = builder.no_proxy();
    }
    builder
        .build()
        .map_err(|e| format!("无法创建网络客户端：{e}"))
}

/// Send one batch to the provider and return the raw reply text.
/// The HTTP request runs on a worker thread so cancellation does not wait
/// for the request timeout; the already-built client is reused.
fn call_provider(
    settings: &TranslationSettings,
    client: &reqwest::blocking::Client,
    url: &str,
    api_key: &str,
    system_prompt: &str,
    lines: &[String],
    session_id: &str,
    cancel: &AtomicBool,
) -> Result<String, String> {
    if api_key.trim().is_empty() {
        return Err("还没填写翻译服务的 API Key。".to_string());
    }
    if settings.model.trim().is_empty() {
        return Err("请填写翻译模型名称。".to_string());
    }
    if cancel.load(Ordering::SeqCst) {
        return Err("已取消".to_string());
    }
    let settings = (*settings).clone();
    let client = client.clone();
    let url = url.to_string();
    let api_key = api_key.to_string();
    let system_prompt = system_prompt.to_string();
    let lines = lines.to_vec();
    let session_id = session_id.to_string();
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let result = call_provider_http(
            &settings,
            &client,
            &url,
            &api_key,
            &system_prompt,
            &lines,
            &session_id,
        );
        let _ = tx.send(result);
    });
    loop {
        match rx.recv_timeout(Duration::from_millis(100)) {
            Ok(result) => return result,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if cancel.load(Ordering::SeqCst) {
                    return Err("已取消".to_string());
                }
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                return Err("翻译请求线程异常退出。".to_string());
            }
        }
    }
}

/// A failed `send()` is worth retrying when the request never got an HTTP
/// response because of a transport failure (connect/reset/TLS/proxy).
/// Timeouts are excluded so a dead endpoint doesn't stall for more rounds.
fn is_retryable_send_error(err: &reqwest::Error) -> bool {
    err.is_request() && !err.is_timeout()
}

/// reqwest's `Display` only prints "error sending request for url (...)".
/// Walk the source chain so the real cause (DNS, TCP, TLS, proxy) is visible.
fn error_chain(err: &(dyn std::error::Error + 'static)) -> String {
    let mut out = err.to_string();
    let mut source = err.source();
    while let Some(cause) = source {
        let text = cause.to_string();
        if !out.ends_with(&text) {
            out.push('：');
            out.push_str(&text);
        }
        source = cause.source();
    }
    out
}

/// Parse a Retry-After header (seconds) into milliseconds.
fn retry_after_ms(response: &reqwest::blocking::Response) -> Option<u64> {
    response
        .headers()
        .get("retry-after")?
        .to_str()
        .ok()?
        .trim()
        .parse::<u64>()
        .ok()
        .map(|secs| secs.saturating_mul(1000))
}

fn call_provider_http(
    settings: &TranslationSettings,
    client: &reqwest::blocking::Client,
    url: &str,
    api_key: &str,
    system_prompt: &str,
    lines: &[String],
    session_id: &str,
) -> Result<String, String> {
    let user_content = serde_json::to_string(lines).map_err(|e| e.to_string())?;

    let is_gemini = settings.provider == "gemini";
    let body = if is_gemini {
        serde_json::json!({
            "systemInstruction": { "parts": [{ "text": system_prompt }] },
            "contents": [{ "role": "user", "parts": [{ "text": user_content }] }],
            "generationConfig": {
                "temperature": 0.2,
                "responseMimeType": "application/json",
            },
        })
    } else {
        let mut body = serde_json::json!({
            "model": settings.model.trim(),
            "temperature": 0.2,
            "messages": [
                { "role": "system", "content": system_prompt },
                { "role": "user", "content": user_content },
            ],
        });
        // Some OpenAI-compatible servers reject response_format; only use
        // it for the first-party APIs known to accept it.
        if settings.provider == "openai" || settings.provider == "deepseek" {
            body["response_format"] = serde_json::json!({ "type": "json_object" });
        }
        body
    };
    let send_once = || {
        let mut req = client.post(url).json(&body);
        if is_gemini {
            req = req.header("x-goog-api-key", api_key.trim());
        } else {
            req = req.bearer_auth(api_key.trim());
            if settings.provider == "opencode" || is_opencode_url(url) {
                req = req
                    .header("User-Agent", OPENCODE_USER_AGENT)
                    .header("x-opencode-session", session_id);
            }
        }
        req.send()
    };
    let mut attempt = 0u32;
    let mut http_attempt = 0u32;
    loop {
        let response = match send_once() {
            Ok(response) => response,
            Err(e) if attempt < MAX_SEND_RETRIES && is_retryable_send_error(&e) => {
                attempt += 1;
                // shortcut: 退避休眠不检查取消，取消后后台线程最多多活约 1.5 秒
                std::thread::sleep(Duration::from_millis(500 * u64::from(attempt)));
                continue;
            }
            Err(e) => {
                return Err(format!("翻译请求失败（网络问题？）：{}", error_chain(&e)));
            }
        };
        let status = response.status();
        if (status.as_u16() == 429 || status.is_server_error()) && http_attempt < MAX_HTTP_RETRIES {
            let backoff = 500u64.saturating_mul(1u64 << http_attempt);
            let wait = retry_after_ms(&response).unwrap_or(backoff).min(15_000);
            http_attempt += 1;
            // shortcut: 退避休眠不检查取消，取消后后台线程最多多活约 15 秒
            std::thread::sleep(Duration::from_millis(wait));
            continue;
        }
        let text = response
            .text()
            .map_err(|e| format!("读取翻译响应失败：{e}"))?;
        if !status.is_success() {
            let hint: String = text.chars().take(300).collect();
            return Err(format!(
                "翻译服务返回错误（HTTP {}）：{}",
                status.as_u16(),
                hint.trim()
            ));
        }

        let value: serde_json::Value =
            serde_json::from_str(&text).map_err(|e| format!("翻译响应不是 JSON：{e}"))?;
        let content = if settings.provider == "gemini" {
            value["candidates"][0]["content"]["parts"][0]["text"]
                .as_str()
                .map(|s| s.to_string())
        } else {
            value["choices"][0]["message"]["content"]
                .as_str()
                .map(|s| s.to_string())
        };
        return content.ok_or_else(|| "翻译响应里没有文本内容，可能是模型名不对或被内容策略拦截。".to_string());
    }
}

/// Parse a model reply into exactly `expected` translation lines.
pub fn parse_translations(reply: &str, expected: usize) -> Result<Vec<String>, String> {
    let cleaned = reply
        .trim()
        .trim_start_matches("```json")
        .trim_start_matches("```")
        .trim_end_matches("```")
        .trim();

    if let Ok(value) = serde_json::from_str::<serde_json::Value>(cleaned) {
        let array = value
            .get("translations")
            .and_then(|v| v.as_array())
            .or_else(|| value.as_array());
        if let Some(array) = array {
            let lines: Vec<String> = array
                .iter()
                .map(|v| v.as_str().unwrap_or_default().trim().to_string())
                .collect();
            if lines.len() == expected {
                return Ok(lines);
            }
            return Err(format!(
                "翻译返回了 {} 条，期望 {} 条",
                lines.len(),
                expected
            ));
        }
    }

    // Fallback: numbered or plain lines.
    let lines: Vec<String> = cleaned
        .lines()
        .map(|line| {
            let line = line.trim();
            // Strip a leading "12." / "12、" / "[12]" numbering.
            let stripped = line
                .trim_start_matches('[')
                .splitn(2, |c: char| c == '.' || c == '、' || c == ']' || c == ')')
                .collect::<Vec<_>>();
            if stripped.len() == 2
                && !stripped[0].is_empty()
                && stripped[0].chars().all(|c| c.is_ascii_digit())
            {
                stripped[1].trim().to_string()
            } else {
                line.to_string()
            }
        })
        .filter(|line| !line.is_empty())
        .collect();
    if lines.len() == expected {
        Ok(lines)
    } else {
        Err(format!(
            "无法解析翻译结果（得到 {} 条，期望 {} 条）",
            lines.len(),
            expected
        ))
    }
}

fn translate_batch(
    settings: &TranslationSettings,
    client: &reqwest::blocking::Client,
    url: &str,
    api_key: &str,
    system_prompt: &str,
    lines: &[String],
    depth: usize,
    cancel: &AtomicBool,
    session_id: &str,
) -> Result<Vec<String>, String> {
    if cancel.load(Ordering::SeqCst) {
        return Err("已取消".to_string());
    }
    let reply = call_provider(
        settings, client, url, api_key, system_prompt, lines, session_id, cancel,
    )?;
    match parse_translations(&reply, lines.len()) {
        Ok(translated) => Ok(translated),
        Err(err) => {
            if lines.len() > 1 && depth < 4 {
                // Wrong line count: split and retry each half.
                let mid = lines.len() / 2;
                let mut out = translate_batch(
                    settings, client, url, api_key, system_prompt, &lines[..mid], depth + 1,
                    cancel, session_id,
                )?;
                out.extend(translate_batch(
                    settings, client, url, api_key, system_prompt, &lines[mid..], depth + 1,
                    cancel, session_id,
                )?);
                Ok(out)
            } else {
                Err(err)
            }
        }
    }
}

/// Plan batches of cue indices: at most 80 cues and ~12000 characters each.
pub fn plan_batches(cues: &[Cue]) -> Vec<(usize, usize)> {
    let mut batches = Vec::new();
    let mut start = 0usize;
    let mut chars = 0usize;
    for (i, cue) in cues.iter().enumerate() {
        let len = cue.text.chars().count();
        if i > start && (i - start >= MAX_BATCH_CUES || chars + len > MAX_BATCH_CHARS) {
            batches.push((start, i));
            start = i;
            chars = 0;
        }
        chars += len;
    }
    if start < cues.len() {
        batches.push((start, cues.len()));
    }
    batches
}

fn normalize_batch(lines: &[String], mut batch: Vec<String>) -> Vec<String> {
    // Never leave a cue blank: fall back to the original line.
    for (i, line) in batch.iter_mut().enumerate() {
        if line.trim().is_empty() {
            *line = lines.get(i).cloned().unwrap_or_default();
        }
    }
    batch
}

/// Completed translation batches for one file. `signature` covers the inputs
/// that affect the translated text, so changing the target language, model,
/// prompt or cue lines starts over instead of mixing results.
#[derive(Default, Serialize, Deserialize)]
pub struct TranslationCheckpoint {
    signature: Option<u64>,
    batches: Vec<Option<Vec<String>>>,
}

impl TranslationCheckpoint {
    pub fn completed_cues(&self) -> usize {
        self.batches.iter().flatten().map(|lines| lines.len()).sum()
    }

    fn prepare(&mut self, signature: u64, batch_count: usize) {
        if self.signature != Some(signature) || self.batches.len() != batch_count {
            self.signature = Some(signature);
            self.batches = vec![None; batch_count];
        }
    }
}

fn translation_signature(settings: &TranslationSettings, cues: &[Cue]) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    settings.provider.hash(&mut hasher);
    settings.model.hash(&mut hasher);
    settings.base_url.hash(&mut hasher);
    settings.target_language.hash(&mut hasher);
    settings.prompt.hash(&mut hasher);
    settings.glossary.hash(&mut hasher);
    cues.len().hash(&mut hasher);
    for cue in cues {
        cue.text.hash(&mut hasher);
    }
    hasher.finish()
}

/// Translate all cues, preserving timestamps. `on_progress(done, total)`
/// is called after each batch (and once up front when resuming from a
/// checkpoint). Up to `settings.concurrency` batches are sent at once;
/// results and progress still follow the original order.
pub fn translate_cues<F: FnMut(usize, usize)>(
    settings: &TranslationSettings,
    api_key: &str,
    cues: &[Cue],
    cancel: &AtomicBool,
    checkpoint: &mut TranslationCheckpoint,
    mut on_progress: F,
) -> Result<Vec<String>, String> {
    let system_prompt = prompt_with_glossary(&settings.prompt, &settings.target_language, &settings.glossary);
    let url = endpoint(settings)?;
    let client = http_client(&url)?;
    let session_id = new_session_id();
    let batches = plan_batches(cues);
    if batches.is_empty() {
        return Ok(Vec::new());
    }
    checkpoint.prepare(translation_signature(settings, cues), batches.len());
    let cached_cues = checkpoint.completed_cues();
    if cached_cues > 0 {
        on_progress(cached_cues, cues.len());
    }
    let concurrency = settings
        .concurrency
        .clamp(1, MAX_TRANSLATION_CONCURRENCY)
        .min(batches.len());
    if concurrency == 1 {
        let mut translated: Vec<String> = Vec::with_capacity(cues.len());
        let mut done_cues = cached_cues;
        for (index, &(start, end)) in batches.iter().enumerate() {
            if let Some(batch) = &checkpoint.batches[index] {
                translated.extend(batch.iter().cloned());
                continue;
            }
            if cancel.load(Ordering::SeqCst) {
                return Err("已取消".to_string());
            }
            let lines: Vec<String> = cues[start..end]
                .iter()
                .map(|c| c.text.replace('\n', " "))
                .collect();
            let batch = translate_batch(
                settings, &client, &url, api_key, &system_prompt, &lines, 0, cancel, &session_id,
            )?;
            let batch = normalize_batch(&lines, batch);
            done_cues += batch.len();
            checkpoint.batches[index] = Some(batch.clone());
            translated.extend(batch);
            on_progress(done_cues, cues.len());
        }
        return Ok(translated);
    }
    if cancel.load(Ordering::SeqCst) {
        return Err("已取消".to_string());
    }

    let pending: Vec<usize> = checkpoint
        .batches
        .iter()
        .enumerate()
        .filter_map(|(index, batch)| batch.is_none().then_some(index))
        .collect();
    let stop = AtomicBool::new(false);
    let next_pending = std::sync::Mutex::new(0usize);
    let (tx, rx) = mpsc::channel::<(usize, Result<Vec<String>, String>)>();
    let (results, first_error) = std::thread::scope(|scope| {
        for _ in 0..concurrency {
            let tx = tx.clone();
            let stop = &stop;
            let next_pending = &next_pending;
            let pending = &pending;
            let client = &client;
            let url = url.as_str();
            let system_prompt = system_prompt.as_str();
            let session_id = session_id.as_str();
            let batches = &batches;
            scope.spawn(move || loop {
                if stop.load(Ordering::SeqCst) {
                    break;
                }
                let index = {
                    let mut next = next_pending.lock().unwrap();
                    if *next >= pending.len() {
                        break;
                    }
                    let i = pending[*next];
                    *next += 1;
                    i
                };
                let (start, end) = batches[index];
                let lines: Vec<String> = cues[start..end]
                    .iter()
                    .map(|c| c.text.replace('\n', " "))
                    .collect();
                let outcome = translate_batch(
                    settings, client, url, api_key, system_prompt, &lines, 0, stop, session_id,
                )
                .map(|batch| normalize_batch(&lines, batch));
                let failed = outcome.is_err();
                if tx.send((index, outcome)).is_err() || failed {
                    break;
                }
            });
        }
        drop(tx);
        let mut results: Vec<Option<Vec<String>>> = checkpoint.batches.clone();
        let mut first_error: Option<String> = None;
        let mut done_cues = cached_cues;
        loop {
            if cancel.load(Ordering::SeqCst) {
                stop.store(true, Ordering::SeqCst);
            }
            match rx.recv_timeout(Duration::from_millis(50)) {
                Ok((index, outcome)) => match outcome {
                    Ok(batch) => {
                        if results[index].is_none() {
                            done_cues += batch.len();
                            results[index] = Some(batch);
                            on_progress(done_cues.min(cues.len()), cues.len());
                        }
                    }
                    Err(err) => {
                        stop.store(true, Ordering::SeqCst);
                        if first_error.is_none() {
                            first_error = Some(err);
                        }
                    }
                },
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
        (results, first_error)
    });
    checkpoint.batches = results;
    if let Some(err) = first_error {
        return Err(err);
    }
    if cancel.load(Ordering::SeqCst) {
        return Err("已取消".to_string());
    }
    let mut translated: Vec<String> = Vec::with_capacity(cues.len());
    for (index, slot) in checkpoint.batches.iter().enumerate() {
        let Some(batch) = slot else {
            return Err(format!("翻译批次 {} 未完成", index + 1));
        };
        translated.extend(batch.iter().cloned());
    }
    Ok(translated)
}

/// Build the final cue list for the chosen output mode.
/// `bilingual_order` is "original_first" or "translation_first".
pub fn merge_cues(
    cues: &[Cue],
    translated: &[String],
    output_mode: &str,
    bilingual_order: &str,
) -> Vec<Cue> {
    cues.iter()
        .zip(translated.iter())
        .map(|(cue, translation)| Cue {
            start: cue.start,
            end: cue.end,
            text: if output_mode == "bilingual" {
                if bilingual_order == "translation_first" {
                    format!("{}\n{}", translation, cue.text)
                } else {
                    format!("{}\n{}", cue.text, translation)
                }
            } else {
                translation.clone()
            },
        })
        .collect()
}

/// Translate a single sample line; used by the "test connection" button.
pub fn test_translation(
    settings: &TranslationSettings,
    api_key: &str,
) -> Result<String, String> {
    let system_prompt = prompt_with_glossary(&settings.prompt, &settings.target_language, &settings.glossary);
    let lines = vec!["你好，这是一条测试字幕。".to_string()];
    let cancel = AtomicBool::new(false);
    let url = endpoint(settings)?;
    let client = http_client(&url)?;
    let session_id = new_session_id();
    let out = translate_batch(
        settings, &client, &url, api_key, &system_prompt, &lines, 0, &cancel, &session_id,
    )?;
    Ok(out.into_iter().next().unwrap_or_default())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cue(text: &str) -> Cue {
        Cue { start: 0.0, end: 2.0, text: text.to_string() }
    }

    #[test]
    fn parse_json_object_reply() {
        let reply = r#"{"translations": ["Hello", "World"]}"#;
        assert_eq!(parse_translations(reply, 2).unwrap(), vec!["Hello", "World"]);
    }

    #[test]
    fn parse_code_fenced_array_reply() {
        let reply = "```json\n[\"こんにちは\"]\n```";
        assert_eq!(parse_translations(reply, 1).unwrap(), vec!["こんにちは"]);
    }

    #[test]
    fn parse_numbered_lines_reply() {
        let reply = "1. Hello\n2、World";
        assert_eq!(parse_translations(reply, 2).unwrap(), vec!["Hello", "World"]);
    }

    #[test]
    fn parse_wrong_count_fails() {
        assert!(parse_translations(r#"{"translations": ["only"]}"#, 2).is_err());
    }

    #[test]
    fn prompt_placeholder_is_rendered() {
        assert!(render_prompt(DEFAULT_PROMPT, "日语").contains("翻译成日语"));
        assert!(render_prompt("", "英语").contains("翻译成英语"));
    }

    #[test]
    fn batches_respect_limits() {
        let cues: Vec<Cue> = (0..100).map(|_| cue("测试字幕")).collect();
        let batches = plan_batches(&cues);
        assert_eq!(batches.len(), 2);
        assert_eq!(batches[0], (0, 80));
        assert_eq!(batches[1], (80, 100));
    }

    #[test]
    fn batches_respect_character_limit() {
        let long = "a".repeat(1300);
        let cues: Vec<Cue> = (0..10).map(|_| cue(&long)).collect();
        assert_eq!(plan_batches(&cues), vec![(0, 9), (9, 10)]);
    }

    #[test]
    fn bilingual_merge_keeps_both_lines() {
        let cues = vec![cue("Hello")];
        let merged = merge_cues(&cues, &["你好".to_string()], "bilingual", "original_first");
        assert_eq!(merged[0].text, "Hello\n你好");
        let merged = merge_cues(&cues, &["你好".to_string()], "bilingual", "translation_first");
        assert_eq!(merged[0].text, "你好\nHello");
        let merged = merge_cues(&cues, &["你好".to_string()], "translated", "translation_first");
        assert_eq!(merged[0].text, "你好");
    }

    #[test]
    fn translate_cues_against_mock_server() {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = Vec::new();
            let mut chunk = [0u8; 4096];
            // Read headers, then the body per Content-Length.
            let mut header_end = None;
            let mut content_length = 0usize;
            loop {
                let n = stream.read(&mut chunk).unwrap();
                if n == 0 { break; }
                buf.extend_from_slice(&chunk[..n]);
                if header_end.is_none() {
                    if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        header_end = Some(pos + 4);
                        let headers = String::from_utf8_lossy(&buf[..pos]).to_lowercase();
                        for line in headers.lines() {
                            if let Some(v) = line.strip_prefix("content-length:") {
                                content_length = v.trim().parse().unwrap_or(0);
                            }
                        }
                    }
                }
                if let Some(start) = header_end {
                    if buf.len() >= start + content_length { break; }
                }
            }
            let request = String::from_utf8_lossy(&buf).to_string();
            assert!(request.to_lowercase().contains("authorization:"), "{request}");
            assert!(request.contains("翻译成英语"), "prompt rendered: {request}");
            let body = r#"{"choices":[{"message":{"content":"{\"translations\":[\"Hello\",\"World\"]}"}}]}"#;
            let response = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n{}",
                body.len(), body
            );
            stream.write_all(response.as_bytes()).unwrap();
        });

        let settings = TranslationSettings {
            enabled: true,
            provider: "custom".to_string(),
            model: "mock-model".to_string(),
            base_url: format!("http://127.0.0.1:{port}/v1"),
            target_language: "英语".to_string(),
            ..Default::default()
        };
        let cues = vec![cue("你好"), cue("世界")];
        let cancel = AtomicBool::new(false);
        let translated =
            translate_cues(
                &settings,
                "test-key",
                &cues,
                &cancel,
                &mut TranslationCheckpoint::default(),
                |_, _| {},
            )
            .unwrap();
        assert_eq!(translated, vec!["Hello", "World"]);
        server.join().unwrap();
    }

    #[test]
    fn glossary_parse_and_apply() {
        let glossary = "ChatGPT=ChatGPT\nQwen=通义千问\n\nbad line\n =x\n";
        assert_eq!(
            parse_glossary(glossary),
            vec![
                ("ChatGPT".to_string(), "ChatGPT".to_string()),
                ("Qwen".to_string(), "通义千问".to_string()),
            ]
        );
        assert_eq!(
            apply_glossary_to_text("我用chatgpt和QWEN聊天", glossary),
            "我用ChatGPT和Qwen聊天"
        );
        let prompt = prompt_with_glossary(DEFAULT_PROMPT, "中文", glossary);
        assert!(prompt.contains("术语对照"));
        assert!(prompt.contains("- Qwen = 通义千问"));
        assert!(!prompt_with_glossary(DEFAULT_PROMPT, "中文", "").contains("术语对照"));
    }

    #[test]
    fn custom_endpoint_validation() {
        let mut settings = TranslationSettings {
            provider: "custom".to_string(),
            base_url: "https://example.com/v1".to_string(),
            ..Default::default()
        };
        assert_eq!(
            endpoint(&settings).unwrap(),
            "https://example.com/v1/chat/completions"
        );
        settings.base_url = "http://example.com/v1".to_string();
        assert!(endpoint(&settings).is_err());
        for ok in ["http://localhost:8080/v1", "http://127.0.0.1:9000/v1"] {
            settings.base_url = ok.to_string();
            assert!(endpoint(&settings).is_ok(), "{ok}");
        }
        for bad in ["http://localhost.evil.com/v1", "http://127.0.0.10/v1"] {
            settings.base_url = bad.to_string();
            assert!(endpoint(&settings).is_err(), "{bad}");
        }
    }

    #[test]
    fn case_insensitive_replace_maps_lowercase_boundaries() {
        assert_eq!(replace_case_insensitive("İX", "x", "y"), "İy");
        assert_eq!(replace_case_insensitive("用chatgpt聊天", "ChatGPT", "ChatGPT"), "用ChatGPT聊天");
    }

    #[test]
    fn opencode_endpoint_and_models_parsing() {
        let settings = TranslationSettings {
            provider: "opencode".to_string(),
            model: "deepseek-v4.1-flash".to_string(),
            ..Default::default()
        };
        assert_eq!(
            endpoint(&settings).unwrap(),
            "https://opencode.ai/inference/go/openai/v1/chat/completions"
        );
        let openai = r#"{"data":[{"id":"gpt-b"},{"id":"gpt-a"}]}"#;
        let models = parse_models_response(openai, "openai").unwrap();
        assert_eq!(models.iter().map(|m| m.id.as_str()).collect::<Vec<_>>(), vec!["gpt-a", "gpt-b"]);
        let gemini = r#"{"models":[{"name":"models/gemini-2.5-flash","displayName":"Gemini Flash","supportedGenerationMethods":["generateContent"]},{"name":"models/text-embedding","supportedGenerationMethods":["embedContent"]}]}"#;
        let models = parse_models_response(gemini, "gemini").unwrap();
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].id, "gemini-2.5-flash");
        let opencode = r#"{"data":[{"id":"glm-5.3","name":"GLM-5.3","type":"chat"},{"id":"qwen3-embedding-8b","name":"Qwen Embedding","type":"embedding"}]}"#;
        let models = parse_models_response(opencode, "opencode").unwrap();
        assert_eq!(models.len(), 2);
        assert!(models.iter().any(|m| m.id == "glm-5.3"));
        assert!(models.iter().any(|m| m.name.contains("embedding")));
        assert_ne!(new_session_id(), new_session_id());
        assert!(new_session_id().starts_with("ses_"));
    }

    #[test]
    fn cancelled_translation_returns_early() {
        let settings = TranslationSettings {
            provider: "custom".to_string(),
            base_url: "http://127.0.0.1:1/v1".to_string(),
            ..Default::default()
        };
        let cancel = AtomicBool::new(true);
        let cues = vec![cue("hello")];
        let err = translate_cues(
            &settings,
            "key",
            &cues,
            &cancel,
            &mut TranslationCheckpoint::default(),
            |_, _| {},
        )
        .unwrap_err();
        assert_eq!(err, "已取消");
    }

    #[test]
    fn parallel_batches_preserve_order_and_use_configured_concurrency() {
        use std::io::{Read, Write};
        use std::sync::atomic::AtomicUsize;
        use std::sync::Arc;
        use std::time::Instant;

        let cues: Vec<Cue> = (0..320).map(|i| cue(&format!("line {i}"))).collect();
        let batches = plan_batches(&cues);
        assert_eq!(batches.len(), 4);
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let active = Arc::new(AtomicUsize::new(0));
        let max_active = Arc::new(AtomicUsize::new(0));
        let active_srv = active.clone();
        let max_srv = max_active.clone();
        let server = std::thread::spawn(move || {
            let mut handles = Vec::new();
            for _ in 0..batches.len() {
                let (mut stream, _) = listener.accept().unwrap();
                let active = active_srv.clone();
                let max_active = max_srv.clone();
                handles.push(std::thread::spawn(move || {
                    let now = active.fetch_add(1, Ordering::SeqCst) + 1;
                    max_active.fetch_max(now, Ordering::SeqCst);
                    let mut buf = Vec::new();
                    let mut chunk = [0u8; 4096];
                    let mut header_end = None;
                    let mut content_length = 0usize;
                    loop {
                        let n = stream.read(&mut chunk).unwrap();
                        if n == 0 {
                            break;
                        }
                        buf.extend_from_slice(&chunk[..n]);
                        if header_end.is_none() {
                            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                                header_end = Some(pos + 4);
                                let headers = String::from_utf8_lossy(&buf[..pos]).to_lowercase();
                                for line in headers.lines() {
                                    if let Some(v) = line.strip_prefix("content-length:") {
                                        content_length = v.trim().parse().unwrap_or(0);
                                    }
                                }
                            }
                        }
                        if let Some(start) = header_end {
                            if buf.len() >= start + content_length {
                                break;
                            }
                        }
                    }
                    let request = String::from_utf8_lossy(&buf);
                    let body_start = request.find("\r\n\r\n").unwrap() + 4;
                    let value: serde_json::Value =
                        serde_json::from_str(&request[body_start..]).unwrap();
                    let user: Vec<String> = serde_json::from_str(
                        value["messages"][1]["content"].as_str().unwrap(),
                    )
                    .unwrap();
                    std::thread::sleep(std::time::Duration::from_millis(250));
                    active.fetch_sub(1, Ordering::SeqCst);
                    let translations: Vec<String> =
                        user.iter().map(|s| format!("译:{s}")).collect();
                    let content = serde_json::json!({ "translations": translations }).to_string();
                    let response_body =
                        serde_json::json!({ "choices": [{ "message": { "content": content } }] })
                            .to_string();
                    let response = format!(
                        "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\nconnection: close\r\ncontent-length: {}\r\n\r\n{}",
                        response_body.len(),
                        response_body
                    );
                    stream.write_all(response.as_bytes()).unwrap();
                }));
            }
            for handle in handles {
                handle.join().unwrap();
            }
        });

        let settings = TranslationSettings {
            provider: "custom".to_string(),
            model: "mock-model".to_string(),
            base_url: format!("http://127.0.0.1:{port}/v1"),
            target_language: "英语".to_string(),
            concurrency: 4,
            ..Default::default()
        };
        let cancel = AtomicBool::new(false);
        let progress = std::sync::Mutex::new(Vec::new());
        let started = Instant::now();
        let translated = translate_cues(
            &settings,
            "test-key",
            &cues,
            &cancel,
            &mut TranslationCheckpoint::default(),
            |done, total| {
                progress.lock().unwrap().push((done, total));
            },
        )
        .unwrap();
        let elapsed = started.elapsed();
        server.join().unwrap();
        assert_eq!(translated.len(), cues.len());
        assert_eq!(translated[0], "译:line 0");
        assert_eq!(translated[319], "译:line 319");
        assert!(
            max_active.load(Ordering::SeqCst) >= 2,
            "batches did not run concurrently"
        );
        assert!(
            elapsed < std::time::Duration::from_millis(850),
            "expected parallel batches, took {elapsed:?}"
        );
        let progress = progress.lock().unwrap();
        assert_eq!(progress.last(), Some(&(cues.len(), cues.len())));
    }

    #[test]
    fn error_chain_keeps_nested_cause() {
        #[derive(Debug)]
        struct Cause;
        impl std::fmt::Display for Cause {
            fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("tcp connect error: Connection refused")
            }
        }
        impl std::error::Error for Cause {}

        #[derive(Debug)]
        struct Top(Cause);
        impl std::fmt::Display for Top {
            fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("error sending request for url (https://example.test)")
            }
        }
        impl std::error::Error for Top {
            fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
                Some(&self.0)
            }
        }

        assert_eq!(
            error_chain(&Top(Cause)),
            "error sending request for url (https://example.test)：tcp connect error: Connection refused"
        );
    }

    #[test]
    fn send_failure_is_retried() {
        use std::io::{Read, Write};

        fn read_full_request(stream: &mut std::net::TcpStream) {
            let mut buf = Vec::new();
            let mut chunk = [0u8; 4096];
            let mut header_end = None;
            let mut content_length = 0usize;
            loop {
                let n = stream.read(&mut chunk).unwrap_or(0);
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&chunk[..n]);
                if header_end.is_none() {
                    if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        header_end = Some(pos + 4);
                        let headers = String::from_utf8_lossy(&buf[..pos]).to_lowercase();
                        for line in headers.lines() {
                            if let Some(v) = line.strip_prefix("content-length:") {
                                content_length = v.trim().parse().unwrap_or(0);
                            }
                        }
                    }
                }
                if let Some(start) = header_end {
                    if buf.len() >= start + content_length {
                        break;
                    }
                }
            }
        }

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = std::thread::spawn(move || {
            // First two attempts: connection dropped before any response.
            for _ in 0..2 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut buf = [0u8; 1024];
                let _ = stream.read(&mut buf);
            }
            let (mut stream, _) = listener.accept().unwrap();
            read_full_request(&mut stream);
            let body = serde_json::json!({
                "choices": [{ "message": { "content":
                    serde_json::json!({ "translations": ["你好"] }).to_string() } }]
            })
            .to_string();
            let response = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\nconnection: close\r\ncontent-length: {}\r\n\r\n{}",
                body.len(),
                body
            );
            stream.write_all(response.as_bytes()).unwrap();
        });
        let settings = TranslationSettings {
            provider: "custom".to_string(),
            model: "mock-model".to_string(),
            base_url: format!("http://127.0.0.1:{port}/v1"),
            ..Default::default()
        };
        let out = test_translation(&settings, "test-key").unwrap();
        server.join().unwrap();
        assert_eq!(out, "你好");
    }

    #[test]
    fn http_429_and_5xx_are_retried() {
        use std::sync::atomic::AtomicUsize;

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let port = listener.local_addr().unwrap().port();
        let attempts = std::sync::Arc::new(AtomicUsize::new(0));
        let server_attempts = attempts.clone();
        let server = std::thread::spawn(move || {
            for attempt in 0..3 {
                let mut stream = accept_within(&listener, std::time::Duration::from_secs(5));
                let _ = read_http_request(&mut stream);
                server_attempts.fetch_add(1, Ordering::SeqCst);
                let response = match attempt {
                    0 => "HTTP/1.1 429 Too Many Requests\r\nretry-after: 0\r\ncontent-type: text/plain\r\nconnection: close\r\ncontent-length: 4\r\n\r\nslow".to_string(),
                    1 => "HTTP/1.1 503 Service Unavailable\r\ncontent-type: text/plain\r\nconnection: close\r\ncontent-length: 4\r\n\r\ndown".to_string(),
                    _ => {
                        let body = serde_json::json!({
                            "choices": [{ "message": { "content": serde_json::json!({ "translations": ["你好"] }).to_string() } }]
                        }).to_string();
                        format!(
                            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\nconnection: close\r\ncontent-length: {}\r\n\r\n{}",
                            body.len(), body
                        )
                    }
                };
                use std::io::Write;
                stream.write_all(response.as_bytes()).unwrap();
            }
        });
        let settings = TranslationSettings {
            provider: "custom".to_string(),
            model: "mock-model".to_string(),
            base_url: format!("http://127.0.0.1:{port}/v1"),
            ..Default::default()
        };
        let out = test_translation(&settings, "test-key").unwrap();
        server.join().unwrap();
        assert_eq!(out, "你好");
        assert_eq!(attempts.load(Ordering::SeqCst), 3);
    }

    /// Read one HTTP/1.1 request (headers + Content-Length body).
    fn read_http_request(stream: &mut std::net::TcpStream) -> String {
        use std::io::Read;
        let mut buf = Vec::new();
        let mut chunk = [0u8; 4096];
        let mut header_end = None;
        let mut content_length = 0usize;
        loop {
            let n = stream.read(&mut chunk).unwrap_or(0);
            if n == 0 {
                break;
            }
            buf.extend_from_slice(&chunk[..n]);
            if header_end.is_none() {
                if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                    header_end = Some(pos + 4);
                    let headers = String::from_utf8_lossy(&buf[..pos]).to_lowercase();
                    for line in headers.lines() {
                        if let Some(v) = line.strip_prefix("content-length:") {
                            content_length = v.trim().parse().unwrap_or(0);
                        }
                    }
                }
            }
            if let Some(start) = header_end {
                if buf.len() >= start + content_length {
                    break;
                }
            }
        }
        String::from_utf8_lossy(&buf).into_owned()
    }

    fn request_lines(request: &str) -> Vec<String> {
        let body_start = request.find("\r\n\r\n").unwrap() + 4;
        let value: serde_json::Value = serde_json::from_str(&request[body_start..]).unwrap();
        serde_json::from_str(value["messages"][1]["content"].as_str().unwrap()).unwrap()
    }

    fn write_translation_response(stream: &mut std::net::TcpStream, lines: &[String], fail: bool) {
        use std::io::Write;
        let response = if fail {
            let body = "upstream failed";
            format!(
                "HTTP/1.1 400 Bad Request\r\ncontent-type: text/plain\r\nconnection: close\r\ncontent-length: {}\r\n\r\n{}",
                body.len(),
                body
            )
        } else {
            let translations: Vec<String> = lines.iter().map(|s| format!("译:{s}")).collect();
            let content = serde_json::json!({ "translations": translations }).to_string();
            let body =
                serde_json::json!({ "choices": [{ "message": { "content": content } }] }).to_string();
            format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\nconnection: close\r\ncontent-length: {}\r\n\r\n{}",
                body.len(),
                body
            )
        };
        stream.write_all(response.as_bytes()).unwrap();
    }

    fn accept_within(
        listener: &std::net::TcpListener,
        timeout: std::time::Duration,
    ) -> std::net::TcpStream {
        let deadline = std::time::Instant::now() + timeout;
        loop {
            match listener.accept() {
                Ok((stream, _)) => {
                    stream.set_nonblocking(false).unwrap();
                    stream
                        .set_read_timeout(Some(std::time::Duration::from_secs(5)))
                        .unwrap();
                    return stream;
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    if std::time::Instant::now() >= deadline {
                        panic!("timed out waiting for translation request");
                    }
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                Err(e) => panic!("accept failed: {e}"),
            }
        }
    }

    #[test]
    fn checkpoint_roundtrips_through_json() {
        let mut checkpoint = TranslationCheckpoint::default();
        checkpoint.prepare(42, 2);
        checkpoint.batches[0] = Some(vec!["a".to_string(), "b".to_string()]);
        let text = serde_json::to_string(&checkpoint).unwrap();
        let mut back: TranslationCheckpoint = serde_json::from_str(&text).unwrap();
        assert_eq!(back.completed_cues(), 2);
        back.prepare(42, 2);
        assert_eq!(back.completed_cues(), 2);
        back.prepare(43, 2);
        assert_eq!(back.completed_cues(), 0);
    }

    #[test]
    fn checkpoint_resets_when_signature_changes() {
        let mut checkpoint = TranslationCheckpoint::default();
        checkpoint.prepare(7, 2);
        checkpoint.batches[0] = Some(vec!["你好".to_string()]);
        assert_eq!(checkpoint.completed_cues(), 1);
        checkpoint.prepare(7, 2);
        assert_eq!(checkpoint.completed_cues(), 1);
        checkpoint.prepare(8, 2);
        assert_eq!(checkpoint.completed_cues(), 0);
        assert!(checkpoint.batches.iter().all(|batch| batch.is_none()));
    }

    #[test]
    fn translation_resumes_after_failed_batch() {
        use std::sync::atomic::AtomicUsize;

        let cues: Vec<Cue> = (0..81).map(|i| cue(&format!("line {i}"))).collect();
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let port = listener.local_addr().unwrap().port();
        let requests = std::sync::Arc::new(AtomicUsize::new(0));
        let request_count = requests.clone();
        let server = std::thread::spawn(move || {
            // 1st request (batch 0) succeeds; 2nd (batch 1) fails; 3rd resumes batch 1.
            for attempt in 0..3 {
                let mut stream = accept_within(&listener, std::time::Duration::from_secs(5));
                let request = read_http_request(&mut stream);
                let lines = request_lines(&request);
                assert_eq!(
                    lines.len(),
                    if attempt == 0 { 80 } else { 1 },
                    "attempt {attempt}"
                );
                request_count.fetch_add(1, Ordering::SeqCst);
                write_translation_response(&mut stream, &lines, attempt == 1);
            }
        });
        let settings = TranslationSettings {
            provider: "custom".to_string(),
            model: "mock-model".to_string(),
            base_url: format!("http://127.0.0.1:{port}/v1"),
            target_language: "英语".to_string(),
            concurrency: 1,
            ..Default::default()
        };
        let cancel = AtomicBool::new(false);
        let mut checkpoint = TranslationCheckpoint::default();
        let err = translate_cues(&settings, "key", &cues, &cancel, &mut checkpoint, |_, _| {})
            .unwrap_err();
        assert!(err.contains("HTTP 400"), "{err}");
        assert_eq!(checkpoint.completed_cues(), 80);

        let mut progress = Vec::new();
        let translated =
            translate_cues(&settings, "key", &cues, &cancel, &mut checkpoint, |done, total| {
                progress.push((done, total));
            })
            .unwrap();
        assert_eq!(progress.first(), Some(&(80, 81)));
        assert_eq!(translated.len(), 81);
        assert_eq!(translated[0], "译:line 0");
        assert_eq!(translated[80], "译:line 80");
        server.join().unwrap();
        let cached =
            translate_cues(&settings, "key", &cues, &cancel, &mut checkpoint, |_, _| {})
                .unwrap();
        assert_eq!(cached, translated);
        assert_eq!(requests.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn translation_resumes_remaining_batches_concurrently() {
        use std::sync::Arc;

        let cues: Vec<Cue> = (0..320).map(|i| cue(&format!("line {i}"))).collect();
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let port = listener.local_addr().unwrap().port();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_server = stop.clone();
        let counts = Arc::new(std::sync::Mutex::new(
            std::collections::HashMap::<String, usize>::new(),
        ));
        let counts_server = counts.clone();
        let server = std::thread::spawn(move || {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
            while !stop_server.load(Ordering::SeqCst) && std::time::Instant::now() < deadline {
                let mut stream = match listener.accept() {
                    Ok((stream, _)) => stream,
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(std::time::Duration::from_millis(5));
                        continue;
                    }
                    Err(e) => panic!("accept failed: {e}"),
                };
                stream.set_nonblocking(false).unwrap();
                stream
                    .set_read_timeout(Some(std::time::Duration::from_secs(5)))
                    .unwrap();
                let request = read_http_request(&mut stream);
                let lines = request_lines(&request);
                let marker = lines[0].clone();
                let attempt = {
                    let mut counts = counts_server.lock().unwrap();
                    let entry = counts.entry(marker.clone()).or_insert(0);
                    *entry += 1;
                    *entry
                };
                // The last batch (line 240) fails once; the rest succeed.
                let fail = marker == "line 240" && attempt == 1;
                write_translation_response(&mut stream, &lines, fail);
            }
        });
        let settings = TranslationSettings {
            provider: "custom".to_string(),
            model: "mock-model".to_string(),
            base_url: format!("http://127.0.0.1:{port}/v1"),
            target_language: "英语".to_string(),
            concurrency: 2,
            ..Default::default()
        };
        let cancel = AtomicBool::new(false);
        let mut checkpoint = TranslationCheckpoint::default();
        let err = translate_cues(&settings, "key", &cues, &cancel, &mut checkpoint, |_, _| {})
            .unwrap_err();
        assert!(err.contains("HTTP 400"), "{err}");
        assert_eq!(checkpoint.completed_cues(), 240);

        let translated =
            translate_cues(&settings, "key", &cues, &cancel, &mut checkpoint, |_, _| {})
                .unwrap();
        stop.store(true, Ordering::SeqCst);
        server.join().unwrap();
        assert_eq!(translated.len(), 320);
        assert_eq!(translated[0], "译:line 0");
        assert_eq!(translated[319], "译:line 319");
        let cached =
            translate_cues(&settings, "key", &cues, &cancel, &mut checkpoint, |_, _| {})
                .unwrap();
        assert_eq!(cached, translated);
        let counts = counts.lock().unwrap();
        assert_eq!(counts.len(), 4);
        for (marker, count) in counts.iter() {
            let expected = if marker == "line 240" { 2 } else { 1 };
            assert_eq!(*count, expected, "{marker}");
        }
    }
}
