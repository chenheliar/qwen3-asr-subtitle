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
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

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
        }
    }
}

pub fn default_model(provider: &str) -> &'static str {
    match provider {
        "gemini" => "gemini-2.5-flash",
        "deepseek" => "deepseek-chat",
        _ => "gpt-4o-mini",
    }
}

fn endpoint(settings: &TranslationSettings) -> Result<String, String> {
    match settings.provider.as_str() {
        "openai" => Ok("https://api.openai.com/v1/chat/completions".to_string()),
        "deepseek" => Ok("https://api.deepseek.com/chat/completions".to_string()),
        "gemini" => Ok(format!(
            "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent",
            settings.model.trim()
        )),
        "custom" => {
            let base = settings.base_url.trim().trim_end_matches('/');
            if base.is_empty() {
                return Err("请填写自定义接口地址（Base URL）。".to_string());
            }
            if !base.starts_with("https://")
                && !base.starts_with("http://localhost")
                && !base.starts_with("http://127.0.0.1")
            {
                return Err("接口地址必须使用 https（本地服务可用 http://localhost）。".to_string());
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
    let lower_text = text.to_lowercase();
    let lower_needle = needle.to_lowercase();
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    let mut rest_lower = lower_text.as_str();
    while let Some(idx) = rest_lower.find(&lower_needle) {
        // Byte indices in the lowercased string match the original for
        // the scripts we deal with; guard against boundary panics.
        if !rest.is_char_boundary(idx) || !rest.is_char_boundary(idx + needle.len()) {
            break;
        }
        out.push_str(&rest[..idx]);
        out.push_str(replacement);
        rest = &rest[idx + needle.len()..];
        rest_lower = &rest_lower[idx + lower_needle.len()..];
    }
    out.push_str(rest);
    out
}

fn http_client() -> Result<reqwest::blocking::Client, String> {
    reqwest::blocking::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(180))
        .build()
        .map_err(|e| format!("无法创建网络客户端：{e}"))
}

/// Send one batch to the provider and return the raw reply text.
fn call_provider(
    settings: &TranslationSettings,
    api_key: &str,
    system_prompt: &str,
    lines: &[String],
) -> Result<String, String> {
    if api_key.trim().is_empty() {
        return Err("还没填写翻译服务的 API Key。".to_string());
    }
    if settings.model.trim().is_empty() {
        return Err("请填写翻译模型名称。".to_string());
    }
    let url = endpoint(settings)?;
    let user_content = serde_json::to_string(lines).map_err(|e| e.to_string())?;
    let client = http_client()?;

    let response = if settings.provider == "gemini" {
        let body = serde_json::json!({
            "systemInstruction": { "parts": [{ "text": system_prompt }] },
            "contents": [{ "role": "user", "parts": [{ "text": user_content }] }],
            "generationConfig": {
                "temperature": 0.2,
                "responseMimeType": "application/json",
            },
        });
        client
            .post(&url)
            .header("x-goog-api-key", api_key.trim())
            .json(&body)
            .send()
    } else {
        let body = serde_json::json!({
            "model": settings.model.trim(),
            "temperature": 0.2,
            "messages": [
                { "role": "system", "content": system_prompt },
                { "role": "user", "content": user_content },
            ],
            "response_format": { "type": "json_object" },
        });
        client
            .post(&url)
            .bearer_auth(api_key.trim())
            .json(&body)
            .send()
    }
    .map_err(|e| format!("翻译请求失败（网络问题？）：{e}"))?;

    let status = response.status();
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
    content.ok_or_else(|| "翻译响应里没有文本内容，可能是模型名不对或被内容策略拦截。".to_string())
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
    api_key: &str,
    system_prompt: &str,
    lines: &[String],
    depth: usize,
) -> Result<Vec<String>, String> {
    let reply = call_provider(settings, api_key, system_prompt, lines)?;
    match parse_translations(&reply, lines.len()) {
        Ok(translated) => Ok(translated),
        Err(err) => {
            if lines.len() > 1 && depth < 4 {
                // Wrong line count: split and retry each half.
                let mid = lines.len() / 2;
                let mut out = translate_batch(
                    settings, api_key, system_prompt, &lines[..mid], depth + 1,
                )?;
                out.extend(translate_batch(
                    settings, api_key, system_prompt, &lines[mid..], depth + 1,
                )?);
                Ok(out)
            } else {
                Err(err)
            }
        }
    }
}

/// Plan batches of cue indices: at most 40 cues and ~6000 characters each.
pub fn plan_batches(cues: &[Cue]) -> Vec<(usize, usize)> {
    let mut batches = Vec::new();
    let mut start = 0usize;
    let mut chars = 0usize;
    for (i, cue) in cues.iter().enumerate() {
        let len = cue.text.chars().count();
        if i > start && (i - start >= 40 || chars + len > 6000) {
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

/// Translate all cues, preserving timestamps. `on_progress(done, total)`
/// is called after each batch.
pub fn translate_cues<F: FnMut(usize, usize)>(
    settings: &TranslationSettings,
    api_key: &str,
    cues: &[Cue],
    cancel: &AtomicBool,
    mut on_progress: F,
) -> Result<Vec<String>, String> {
    let system_prompt = prompt_with_glossary(&settings.prompt, &settings.target_language, &settings.glossary);
    let batches = plan_batches(cues);
    let mut translated: Vec<String> = Vec::with_capacity(cues.len());
    for (start, end) in &batches {
        if cancel.load(Ordering::SeqCst) {
            return Err("已取消".to_string());
        }
        let lines: Vec<String> = cues[*start..*end]
            .iter()
            .map(|c| c.text.replace('\n', " "))
            .collect();
        let mut batch = translate_batch(settings, api_key, &system_prompt, &lines, 0)?;
        // Never leave a cue blank: fall back to the original line.
        for (i, line) in batch.iter_mut().enumerate() {
            if line.trim().is_empty() {
                *line = lines[i].clone();
            }
        }
        translated.extend(batch);
        on_progress(translated.len(), cues.len());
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
    let out = translate_batch(settings, api_key, &system_prompt, &lines, 0)?;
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
        assert_eq!(batches.len(), 3);
        assert_eq!(batches[0], (0, 40));
        assert_eq!(batches[2].1, 100);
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
            translate_cues(&settings, "test-key", &cues, &cancel, |_, _| {}).unwrap();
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
    }
}
