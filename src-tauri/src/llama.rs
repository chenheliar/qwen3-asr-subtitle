//! GGUF inference through the bundled llama.cpp server.
//!
//! The ggml-org GGUF layout (main model + `mmproj` audio encoder) runs
//! on llama.cpp's multimodal pipeline. Only the CUDA build is used: CPU
//! fallback is intentionally not attempted. The resident server exposes
//! several parallel slots so segments/jobs can be transcribed concurrently.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// Number of parallel llama-server slots (kept in sync with the pipeline's
/// per-file segment parallelism).
pub const PARALLEL_SLOTS: usize = 4;

/// PID of the resident llama.cpp server, used to stop it when the app exits.
pub static RESIDENT_PID: AtomicU32 = AtomicU32::new(0);

/// Stop the resident server if it is still alive (covers exit during load,
/// when the state mutex is still held).
pub fn kill_resident_server() {
    let pid = RESIDENT_PID.swap(0, Ordering::SeqCst);
    if pid == 0 {
        return;
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        let _ = Command::new("taskkill")
            .args(["/PID", &pid.to_string(), "/T", "/F"])
            .creation_flags(0x0800_0000)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
    #[cfg(not(windows))]
    {
        let _ = Command::new("kill").args(["-9", &pid.to_string()]).status();
    }
}

/// Locate the bundled llama.cpp server binary.
pub fn find_llama_server(exe_dir: Option<&Path>, resource_dir: Option<&Path>) -> Option<PathBuf> {
    let names = ["llama-server.exe", "llama.exe", "llama-server", "llama"];
    let mut candidates: Vec<PathBuf> = Vec::new();
    for base in [exe_dir, resource_dir].into_iter().flatten() {
        for name in names {
            candidates.push(base.join("llama").join(name));
            candidates.push(base.join(name));
        }
    }
    let dev = Path::new(env!("CARGO_MANIFEST_DIR")).join("binaries").join("llama");
    for name in names {
        candidates.push(dev.join(name));
    }
    candidates.into_iter().find(|p| p.is_file())
}

pub struct LlamaServer {
    /// Only the process handle is guarded; HTTP requests run concurrently.
    child: Mutex<Child>,
    port: u16,
    client: reqwest::blocking::Client,
    used_cuda: bool,
}

impl Drop for LlamaServer {
    fn drop(&mut self) {
        let mut child = match self.child.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        let pid = child.id();
        let _ = child.kill();
        let _ = child.wait();
        let _ = RESIDENT_PID.compare_exchange(pid, 0, Ordering::SeqCst, Ordering::SeqCst);
    }
}

fn free_port() -> Result<u16, String> {
    let listener = std::net::TcpListener::bind("127.0.0.1:0")
        .map_err(|e| format!("无法分配本地端口：{e}"))?;
    Ok(listener.local_addr().map_err(|e| e.to_string())?.port())
}

impl LlamaServer {
    /// Start llama-server. With a CUDA component directory, load
    /// `ggml-cuda.dll` from there via GGML_BACKEND_PATH and try GPU layers
    /// first, falling back to CPU if loading fails. Without a component,
    /// run CPU-only (ngl 0) directly.
    pub fn start(
        binary: &Path,
        model: &Path,
        mmproj: &Path,
        cuda_dir: Option<&Path>,
    ) -> Result<Self, String> {
        let Some(cuda_dir) = cuda_dir else {
            return Self::start_with_ngl(binary, model, mmproj, 0, None);
        };
        match Self::start_with_ngl(binary, model, mmproj, 99, Some(cuda_dir)) {
            Ok(mut server) => {
                server.used_cuda = true;
                Ok(server)
            }
            Err(cuda_err) if !cuda_err.contains("加载模型超时") => {
                // CUDA component failed: fall back to CPU (slower but works).
                Self::start_with_ngl(binary, model, mmproj, 0, None).map_err(|cpu_err| {
                    format!("CUDA 加载失败：{cuda_err}；CPU 回退也失败：{cpu_err}")
                })
            }
            Err(err) => Err(err),
        }
    }

    pub fn uses_cuda(&self) -> bool {
        self.used_cuda
    }

    fn start_with_ngl(
        binary: &Path,
        model: &Path,
        mmproj: &Path,
        ngl: u32,
        cuda_dir: Option<&Path>,
    ) -> Result<Self, String> {
        let port = free_port()?;
        let mut cmd = Command::new(binary);
        if let Some(dir) = cuda_dir {
            cmd.env("GGML_BACKEND_PATH", dir.join("ggml-cuda.dll"));
            let mut paths = vec![dir.to_path_buf()];
            if let Some(path) = std::env::var_os("PATH") {
                paths.extend(std::env::split_paths(&path));
            }
            if let Ok(joined) = std::env::join_paths(paths) {
                cmd.env("PATH", joined);
            }
        }
        // Newer llama.cpp releases ship a single `llama` binary with a
        // `serve` subcommand; older ones have `llama-server` directly.
        let stem = binary
            .file_stem()
            .map(|s| s.to_string_lossy().to_lowercase())
            .unwrap_or_default();
        if stem == "llama" {
            cmd.arg("serve");
        }
        cmd.args(["-m"])
            .arg(model)
            .arg("--mmproj")
            .arg(mmproj)
            .args([
                "--host", "127.0.0.1",
                "--port", &port.to_string(),
                "-ngl", &ngl.to_string(),
                "-c", "8192",
                "--parallel", &PARALLEL_SLOTS.to_string(),
                "--jinja",
                "--no-webui",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        }
        let child = cmd
            .spawn()
            .map_err(|e| format!("无法启动 llama.cpp 引擎：{e}"))?;
        RESIDENT_PID.store(child.id(), Ordering::SeqCst);
        let client = reqwest::blocking::Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(300))
            .build()
            .map_err(|e| e.to_string())?;
        let server = LlamaServer {
            child: Mutex::new(child),
            port,
            client,
            used_cuda: false,
        };
        server.wait_ready()?;
        Ok(server)
    }

    fn wait_ready(&self) -> Result<(), String> {
        let deadline = Instant::now() + Duration::from_secs(180);
        let url = format!("http://127.0.0.1:{}/health", self.port);
        loop {
            {
                let mut child = self.child.lock().unwrap();
                if let Ok(Some(status)) = child.try_wait() {
                    return Err(format!(
                        "llama.cpp 引擎启动失败（退出码 {status}），请确认 GGUF 模型文件完整，且显卡驱动支持 CUDA（或可回退 CPU）。"
                    ));
                }
            }
            if let Ok(response) = self.client.get(&url).send() {
                if response.status().is_success() {
                    return Ok(());
                }
            }
            if Instant::now() > deadline {
                return Err("llama.cpp 引擎加载模型超时。".to_string());
            }
            std::thread::sleep(Duration::from_millis(500));
        }
    }

    /// Transcribe one segment of 16 kHz mono samples.
    /// Returns (text, detected_language).
    pub fn transcribe_segment(
        &self,
        samples: &[f32],
        language: Option<&str>,
    ) -> Result<(String, String), String> {
        let wav = encode_wav(samples);
        let seg_secs = samples.len() as f64 / 16_000.0;
        let max_tokens = ((seg_secs * 28.0) as usize).clamp(128, 512);
        // Preferred: OpenAI-style audio transcription endpoint, which
        // accepts a language hint.
        match self.transcribe_via_audio_endpoint(&wav, language, max_tokens) {
            Ok(result) => Ok(result),
            Err(_) => self.transcribe_via_chat(&wav, max_tokens),
        }
    }

    fn transcribe_via_audio_endpoint(
        &self,
        wav: &[u8],
        language: Option<&str>,
        max_tokens: usize,
    ) -> Result<(String, String), String> {
        let url = format!("http://127.0.0.1:{}/v1/audio/transcriptions", self.port);
        let part = reqwest::blocking::multipart::Part::bytes(wav.to_vec())
            .file_name("segment.wav")
            .mime_str("audio/wav")
            .map_err(|e| e.to_string())?;
        let mut form = reqwest::blocking::multipart::Form::new()
            .part("file", part)
            .text("response_format", "json")
            .text("max_tokens", max_tokens.to_string());
        if let Some(code) = language.and_then(language_code) {
            form = form.text("language", code);
        }
        let response = self
            .client
            .post(&url)
            .multipart(form)
            .send()
            .map_err(|e| format!("GGUF 识别请求失败：{e}"))?;
        let status = response.status();
        let text = response.text().map_err(|e| e.to_string())?;
        if !status.is_success() {
            return Err(format!("GGUF 识别失败（HTTP {}）", status.as_u16()));
        }
        let value: serde_json::Value =
            serde_json::from_str(&text).map_err(|e| e.to_string())?;
        let raw = value["text"]
            .as_str()
            .ok_or_else(|| "GGUF 识别响应里没有文本。".to_string())?;
        Ok(split_language_prefix(raw))
    }

    fn transcribe_via_chat(
        &self,
        wav: &[u8],
        max_tokens: usize,
    ) -> Result<(String, String), String> {
        let url = format!("http://127.0.0.1:{}/v1/chat/completions", self.port);
        let body = serde_json::json!({
            "messages": [{
                "role": "user",
                "content": [
                    { "type": "input_audio",
                      "input_audio": { "data": base64_encode(wav), "format": "wav" } },
                    { "type": "text", "text": "" },
                ],
            }],
            "temperature": 0,
            "max_tokens": max_tokens,
        });
        let response = self
            .client
            .post(&url)
            .json(&body)
            .send()
            .map_err(|e| format!("GGUF 识别请求失败：{e}"))?;
        let status = response.status();
        let text = response.text().map_err(|e| e.to_string())?;
        if !status.is_success() {
            let hint: String = text.chars().take(300).collect();
            return Err(format!(
                "GGUF 识别失败（HTTP {}）：{}",
                status.as_u16(),
                hint.trim()
            ));
        }
        let value: serde_json::Value =
            serde_json::from_str(&text).map_err(|e| e.to_string())?;
        let raw = value["choices"][0]["message"]["content"]
            .as_str()
            .ok_or_else(|| "GGUF 识别响应里没有文本。".to_string())?;
        Ok(split_language_prefix(raw))
    }
}

/// The model emits `language English<asr_text>transcript`; split it.
pub fn split_language_prefix(raw: &str) -> (String, String) {
    let raw = raw.trim();
    if let Some(idx) = raw.find("<asr_text>") {
        let (prefix, rest) = raw.split_at(idx);
        let language = prefix
            .trim()
            .strip_prefix("language")
            .map(|s| s.trim().to_string())
            .unwrap_or_default();
        return (rest["<asr_text>".len()..].trim().to_string(), language);
    }
    (raw.to_string(), String::new())
}

fn language_code(language: &str) -> Option<&'static str> {
    Some(match language.to_lowercase().as_str() {
        "chinese" => "zh",
        "english" => "en",
        "japanese" => "ja",
        "cantonese" => "yue",
        "korean" => "ko",
        "french" => "fr",
        "german" => "de",
        "spanish" => "es",
        "portuguese" => "pt",
        "italian" => "it",
        "russian" => "ru",
        _ => return None,
    })
}

/// Encode 16 kHz mono f32 samples as a 16-bit PCM WAV in memory.
pub fn encode_wav(samples: &[f32]) -> Vec<u8> {
    let data_len = (samples.len() * 2) as u32;
    let mut out = Vec::with_capacity(44 + data_len as usize);
    let _ = out.write_all(b"RIFF");
    let _ = out.write_all(&(36 + data_len).to_le_bytes());
    let _ = out.write_all(b"WAVEfmt ");
    let _ = out.write_all(&16u32.to_le_bytes());
    let _ = out.write_all(&1u16.to_le_bytes()); // PCM
    let _ = out.write_all(&1u16.to_le_bytes()); // mono
    let _ = out.write_all(&16_000u32.to_le_bytes());
    let _ = out.write_all(&32_000u32.to_le_bytes());
    let _ = out.write_all(&2u16.to_le_bytes());
    let _ = out.write_all(&16u16.to_le_bytes());
    let _ = out.write_all(b"data");
    let _ = out.write_all(&data_len.to_le_bytes());
    for sample in samples {
        let value = (sample.clamp(-1.0, 1.0) * i16::MAX as f32) as i16;
        let _ = out.write_all(&value.to_le_bytes());
    }
    out
}

pub fn base64_encode(data: &[u8]) -> String {
    const TABLE: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b = [
            chunk[0] as u32,
            *chunk.get(1).unwrap_or(&0) as u32,
            *chunk.get(2).unwrap_or(&0) as u32,
        ];
        let n = (b[0] << 16) | (b[1] << 8) | b[2];
        out.push(TABLE[(n >> 18) as usize & 63] as char);
        out.push(TABLE[(n >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 {
            TABLE[(n >> 6) as usize & 63] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[n as usize & 63] as char
        } else {
            '='
        });
    }
    out
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_language_prefix() {
        let (text, lang) = split_language_prefix("language Japanese<asr_text>こんにちは");
        assert_eq!(text, "こんにちは");
        assert_eq!(lang, "Japanese");
        let (text, lang) = split_language_prefix("plain text");
        assert_eq!(text, "plain text");
        assert_eq!(lang, "");
    }

    #[test]
    fn base64_roundtrip_values() {
        assert_eq!(base64_encode(b""), "");
        assert_eq!(base64_encode(b"f"), "Zg==");
        assert_eq!(base64_encode(b"fo"), "Zm8=");
        assert_eq!(base64_encode(b"foo"), "Zm9v");
    }

    #[test]
    fn wav_header_is_valid() {
        let wav = encode_wav(&[0.0, 0.5, -0.5]);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(wav.len(), 44 + 6);
    }
    /// Real-model check, run manually:
    /// LLAMA_BIN=... GGUF_MODEL=... GGUF_MMPROJ=... SAMPLE_WAV=... \
    ///   cargo test --lib gguf_real_model -- --ignored --nocapture
    #[test]
    #[ignore]
    fn gguf_real_model_transcribes_speech() {
        let binary = PathBuf::from(std::env::var("LLAMA_BIN").unwrap());
        let model = PathBuf::from(std::env::var("GGUF_MODEL").unwrap());
        let mmproj = PathBuf::from(std::env::var("GGUF_MMPROJ").unwrap());
        let wav = PathBuf::from(std::env::var("SAMPLE_WAV").unwrap());
        let samples = crate::pipeline::read_wav_samples(&wav).unwrap();
        let server = LlamaServer::start(&binary, &model, &mmproj, None).unwrap();
        let (text, language) = server
            .transcribe_segment(&samples, Some("English"))
            .unwrap();
        println!("GGUF transcript [{language}]: {text}");
        assert!(
            text.to_lowercase().contains("fox"),
            "unexpected transcript: {text}"
        );
    }

}
