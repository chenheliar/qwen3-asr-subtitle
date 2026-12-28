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
    let gemini = r#"{"models":[{"name":"models/gemini-3.5-flash-lite","displayName":"Gemini Flash-Lite","supportedGenerationMethods":["generateContent"]},{"name":"models/text-embedding","supportedGenerationMethods":["embedContent"]}]}"#;
    let models = parse_models_response(gemini, "gemini").unwrap();
    assert_eq!(models.len(), 1);
    assert_eq!(models[0].id, "gemini-3.5-flash-lite");
    let opencode = r#"{"data":[{"id":"glm-5.3","name":"GLM-5.3","type":"chat"},{"id":"qwen3-embedding-8b","name":"Qwen Embedding","type":"embedding"}]}"#;
    let models = parse_models_response(opencode, "opencode").unwrap();
    assert_eq!(models.len(), 2);
    assert!(models.iter().any(|m| m.id == "glm-5.3"));
    assert!(models.iter().any(|m| m.id == "qwen3-embedding-8b"));
    assert_ne!(new_session_id(), new_session_id());
    assert!(new_session_id().starts_with("ses_"));
}

#[test]
fn default_models_are_current_recommendations() {
    assert_eq!(default_model("openai"), "gpt-6-luna");
    assert_eq!(default_model("gemini"), "gemini-3.5-flash-lite");
    assert_eq!(default_model("deepseek"), "deepseek-flash");
    assert_eq!(default_model("opencode"), "deepseek-v4.1-flash");
    assert_eq!(default_model("custom"), "");
}

#[test]
fn model_list_puts_default_first() {
    let openai = r#"{"data":[
        {"id":"gpt-4o-mini"},
        {"id":"gpt-6.2-sol"},
        {"id":"gpt-6-luna"},
        {"id":"text-embedding-3-small"}
    ]}"#;
    let models = parse_models_response(openai, "openai").unwrap();
    let ids: Vec<&str> = models.iter().map(|m| m.id.as_str()).collect();
    assert_eq!(ids[0], "gpt-6-luna");
    assert_eq!(ids.len(), 4);

    let opencode = r#"{"data":[
        {"id":"text-embedding-3-small","name":"Embedding","type":"embedding"},
        {"id":"gemini-decision-2","name":"Decision","type":"decision"},
        {"id":"glm-5.4","name":"GLM-5.4","type":"chat"},
        {"id":"deepseek-v4.1-flash","name":"DeepSeek V4.1 Flash","type":"chat"}
    ]}"#;
    let models = parse_models_response(opencode, "opencode").unwrap();
    let ids: Vec<&str> = models.iter().map(|m| m.id.as_str()).collect();
    assert_eq!(
        ids,
        vec![
            "deepseek-v4.1-flash",
            "gemini-decision-2",
            "glm-5.4",
            "text-embedding-3-small"
        ]
    );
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
