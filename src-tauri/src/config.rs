//! Model-folder configuration: validation and persistence.
//!
//! The user configures the model files once after installing; everything
//! else (ffmpeg, inference runtime) ships inside the installer.

use crate::translate::TranslationSettings;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    pub model_path: Option<String>,
    pub translation: TranslationSettings,
    pub recognition: RecognitionSettings,
    pub ui: UiSettings,
}

/// UI preferences persisted across restarts (language, format, per-feature
/// translation choices and the global concurrency limit).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct UiSettings {
    pub language: String,
    pub format: String,
    pub overwrite: bool,
    pub f2_target: Option<String>,
    pub f2_mode: Option<String>,
    pub f3_target: Option<String>,
    pub f3_mode: Option<String>,
    pub f2_model: Option<String>,
    pub f3_model: Option<String>,
    pub burn_preset: Option<String>,
    pub burn_font_size: Option<u32>,
    pub burn_color: Option<String>,
    pub max_concurrency: usize,
}

impl Default for UiSettings {
    fn default() -> Self {
        Self {
            language: "auto".to_string(),
            format: "srt".to_string(),
            overwrite: true,
            f2_target: None,
            f2_mode: None,
            f3_target: None,
            f3_mode: None,
            f2_model: None,
            f3_model: None,
            burn_preset: None,
            burn_font_size: None,
            burn_color: None,
            max_concurrency: 1,
        }
    }
}

/// Recognition/output preferences from the settings page.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct RecognitionSettings {
    /// Silence-detection sensitivity: "quiet" | "standard" | "noisy".
    pub silence_profile: String,
    /// "beside" (next to the source file) | "custom" folder.
    pub output_dir_mode: String,
    pub output_dir: Option<String>,
    /// Optional speaker diarization (labels cues with [说话人 N]).
    pub diarization: bool,
    /// 0 = automatic, otherwise the expected number of speakers.
    pub diarization_speakers: u32,
}

impl Default for RecognitionSettings {
    fn default() -> Self {
        Self {
            silence_profile: "standard".to_string(),
            output_dir_mode: "beside".to_string(),
            output_dir: None,
            diarization: false,
            diarization_speakers: 0,
        }
    }
}

impl RecognitionSettings {
    /// (silencedetect noise threshold dB, minimum silence seconds)
    pub fn silence_params(&self) -> (f64, f64) {
        match self.silence_profile.as_str() {
            "quiet" => (-45.0, 0.3),
            "noisy" => (-28.0, 0.45),
            _ => (-35.0, 0.35),
        }
    }

    /// Directory subtitles are written to for a source file.
    pub fn output_dir_for(&self, source: &Path) -> PathBuf {
        if self.output_dir_mode == "custom" {
            if let Some(dir) = &self.output_dir {
                if !dir.trim().is_empty() {
                    return PathBuf::from(dir);
                }
            }
        }
        source
            .parent()
            .map(|p| p.to_path_buf())
            .unwrap_or_else(|| PathBuf::from("."))
    }
}

// API keys live in the OS credential store (Windows Credential Manager),
// never in the plain-text config file.
const KEYRING_SERVICE: &str = "qwen3-asr-subtitle";

pub fn save_api_key(provider: &str, key: &str) -> Result<(), String> {
    let entry = keyring::Entry::new(KEYRING_SERVICE, provider)
        .map_err(|e| format!("无法访问系统凭据存储：{e}"))?;
    if key.trim().is_empty() {
        let _ = entry.delete_credential();
        return Ok(());
    }
    entry
        .set_password(key.trim())
        .map_err(|e| format!("保存 API Key 失败：{e}"))
}

pub fn load_api_key(provider: &str) -> Option<String> {
    let entry = keyring::Entry::new(KEYRING_SERVICE, provider).ok()?;
    entry.get_password().ok().filter(|k| !k.trim().is_empty())
}

fn config_file(app_data_dir: &Path) -> PathBuf {
    app_data_dir.join("config.json")
}

pub fn load_config(app_data_dir: &Path) -> AppConfig {
    fs::read_to_string(config_file(app_data_dir))
        .ok()
        .and_then(|text| serde_json::from_str(&text).ok())
        .unwrap_or_default()
}

pub fn save_config(app_data_dir: &Path, config: &AppConfig) -> Result<(), String> {
    fs::create_dir_all(app_data_dir).map_err(|e| e.to_string())?;
    let text = serde_json::to_string_pretty(config).map_err(|e| e.to_string())?;
    fs::write(config_file(app_data_dir), text).map_err(|e| e.to_string())
}

fn is_safetensors_dir(path: &Path) -> bool {
    // The official Qwen3-ASR repos ship vocab.json + merges.txt +
    // tokenizer_config.json instead of tokenizer.json; the latter is
    // reconstructed on first load (see ensure_tokenizer_json).
    let has_tokenizer = path.join("tokenizer.json").is_file()
        || (path.join("vocab.json").is_file() && path.join("merges.txt").is_file());
    if !path.join("config.json").is_file() || !has_tokenizer {
        return false;
    }
    if path.join("model.safetensors").is_file() {
        return true;
    }
    // Sharded safetensors checkpoints.
    if let Ok(entries) = fs::read_dir(path) {
        for entry in entries.flatten() {
            if entry
                .path()
                .extension()
                .map(|ext| ext == "safetensors")
                .unwrap_or(false)
            {
                return true;
            }
        }
    }
    false
}

/// Where the configured model lives and which engine runs it.
#[derive(Debug, Clone, PartialEq)]
pub enum ModelSource {
    /// Full-precision safetensors folder, run by the pure-Rust engine.
    Safetensors(PathBuf),
    /// GGUF pair (main model + mmproj audio encoder, llama.cpp layout
    /// such as ggml-org/Qwen3-ASR-1.7B-GGUF), run by bundled llama.cpp.
    Gguf { model: PathBuf, mmproj: PathBuf },
}

impl ModelSource {
    pub fn describe(&self) -> String {
        match self {
            ModelSource::Safetensors(path) => {
                format!("全量模型：{}", path.display())
            }
            ModelSource::Gguf { model, .. } => {
                let name = model
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default();
                format!("GGUF 量化模型：{name}")
            }
        }
    }

    /// The path stored in config (folder for both kinds).
    pub fn stored_path(&self) -> PathBuf {
        match self {
            ModelSource::Safetensors(path) => path.clone(),
            ModelSource::Gguf { model, .. } => model
                .parent()
                .map(|p| p.to_path_buf())
                .unwrap_or_else(|| model.clone()),
        }
    }
}

fn find_gguf_pair(dir: &Path) -> Option<ModelSource> {
    let entries: Vec<PathBuf> = fs::read_dir(dir)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.extension()
                .map(|ext| ext.eq_ignore_ascii_case("gguf"))
                .unwrap_or(false)
        })
        .collect();
    let file_name = |p: &Path| {
        p.file_name()
            .map(|n| n.to_string_lossy().to_lowercase())
            .unwrap_or_default()
    };
    let mmprojs: Vec<&PathBuf> = entries
        .iter()
        .filter(|p| file_name(p).starts_with("mmproj"))
        .collect();
    let models: Vec<&PathBuf> = entries
        .iter()
        .filter(|p| !file_name(p).starts_with("mmproj"))
        .collect();
    // Prefer the Q8_0 pair (quantized, near-lossless), then BF16/F16,
    // then any model whose quant suffix matches an mmproj.
    for quant in ["q8_0", "q6_k", "q5_k_m", "q4_k_m", "q4_k", "bf16", "f16"] {
        let model = models.iter().find(|p| file_name(p).contains(quant));
        let mmproj = mmprojs.iter().find(|p| file_name(p).contains(quant));
        if let (Some(model), Some(mmproj)) = (model, mmproj) {
            return Some(ModelSource::Gguf {
                model: (*model).clone(),
                mmproj: (*mmproj).clone(),
            });
        }
    }
    if let (Some(model), Some(mmproj)) = (models.first(), mmprojs.first()) {
        return Some(ModelSource::Gguf {
            model: (*model).clone(),
            mmproj: (*mmproj).clone(),
        });
    }
    None
}

/// Accept a safetensors model folder, a folder holding a GGUF pair, or a
/// parent folder containing one of those (e.g. `Qwen3-ASR-1.7B` or
/// `Qwen3-ASR-1.7B-GGUF`).
pub fn validate_model_dir(selected: &Path) -> Result<ModelSource, String> {
    let candidates = [
        selected.to_path_buf(),
        selected.join("Qwen3-ASR-1.7B"),
        selected.join("Qwen3-ASR-0.6B"),
        selected.join("Qwen3-ASR-1.7B-GGUF"),
        selected.join("Qwen3-ASR-0.6B-GGUF"),
    ];
    for candidate in &candidates {
        if is_safetensors_dir(candidate) {
            return Ok(ModelSource::Safetensors(candidate.clone()));
        }
        if let Some(source) = find_gguf_pair(candidate) {
            return Ok(source);
        }
    }
    Err(
        "这个文件夹里没找到模型文件。请选择以下任意一种：\n\
         1. 全量模型文件夹（包含 config.json 和 model.safetensors 分片）；\n\
         2. GGUF 量化模型文件夹（包含主模型 .gguf 和 mmproj 开头的 .gguf 两个文件，\
         例如 ggml-org/Qwen3-ASR-1.7B-GGUF 的 Q8_0 版本）；\n\
         也可以选它们的上一级文件夹。"
            .to_string(),
    )
}


/// The inference engine loads `tokenizer.json`, but the official
/// Qwen3-ASR repositories do not ship one. Reconstruct it from
/// vocab.json + merges.txt + tokenizer_config.json and write it into
/// the model folder (once).
pub fn ensure_tokenizer_json(model_dir: &Path) -> Result<(), String> {
    let target = model_dir.join("tokenizer.json");
    if target.is_file() {
        return Ok(());
    }
    let vocab_text = fs::read_to_string(model_dir.join("vocab.json"))
        .map_err(|e| format!("模型文件夹缺少 vocab.json：{e}"))?;
    let merges_text = fs::read_to_string(model_dir.join("merges.txt"))
        .map_err(|e| format!("模型文件夹缺少 merges.txt：{e}"))?;
    let tok_config_text =
        fs::read_to_string(model_dir.join("tokenizer_config.json")).unwrap_or_default();
    let vocab: serde_json::Value =
        serde_json::from_str(&vocab_text).map_err(|e| format!("vocab.json 解析失败：{e}"))?;
    let merges: Vec<&str> = merges_text
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
        .collect();
    let tok_config: serde_json::Value =
        serde_json::from_str(&tok_config_text).unwrap_or(serde_json::json!({}));
    let mut added_tokens: Vec<serde_json::Value> = Vec::new();
    if let Some(decoder_map) = tok_config["added_tokens_decoder"].as_object() {
        let mut entries: Vec<(u64, &serde_json::Value)> = decoder_map
            .iter()
            .filter_map(|(k, v)| k.parse::<u64>().ok().map(|id| (id, v)))
            .collect();
        entries.sort_by_key(|(id, _)| *id);
        for (id, v) in entries {
            added_tokens.push(serde_json::json!({
                "id": id,
                "content": v["content"],
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": v["special"],
            }));
        }
    }
    let tokenizer_json = serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added_tokens,
        "normalizer": {"type": "NFC"},
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},
                    "behavior": "Isolated",
                    "invert": false
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": false,
                    "trim_offsets": false,
                    "use_regex": false
                }
            ]
        },
        "post_processor": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": false,
            "use_regex": false
        },
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": false,
            "use_regex": false
        },
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": "",
            "end_of_word_suffix": "",
            "fuse_unk": false,
            "byte_fallback": false,
            "ignore_merges": false,
            "vocab": vocab,
            "merges": merges
        }
    });
    let bytes = serde_json::to_vec(&tokenizer_json).map_err(|e| e.to_string())?;
    fs::write(&target, bytes).map_err(|e| {
        format!("无法在模型文件夹生成 tokenizer.json（文件夹可能只读）：{e}")
    })
}

pub fn configured_model(app_data_dir: &Path) -> Option<ModelSource> {
    let config = load_config(app_data_dir);
    let path = PathBuf::from(config.model_path?);
    validate_model_dir(&path).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "qwen3-asr-config-test-{}-{tag}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn detects_gguf_q8_pair() {
        let dir = temp_dir("gguf");
        for name in [
            "Qwen3-ASR-1.7B-BF16.gguf",
            "mmproj-Qwen3-ASR-1.7B-BF16.gguf",
            "Qwen3-ASR-1.7B-Q8_0.gguf",
            "mmproj-Qwen3-ASR-1.7B-Q8_0.gguf",
        ] {
            fs::write(dir.join(name), b"GGUF").unwrap();
        }
        match validate_model_dir(&dir).unwrap() {
            ModelSource::Gguf { model, mmproj } => {
                assert!(model.to_string_lossy().contains("Q8_0"));
                assert!(mmproj.to_string_lossy().contains("Q8_0"));
            }
            other => panic!("expected GGUF, got {other:?}"),
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn detects_safetensors_dir() {
        let dir = temp_dir("safetensors");
        for name in ["config.json", "tokenizer.json", "model.safetensors"] {
            fs::write(dir.join(name), b"{}").unwrap();
        }
        assert!(matches!(
            validate_model_dir(&dir).unwrap(),
            ModelSource::Safetensors(_)
        ));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn recognition_settings_defaults_and_output_dir() {
        let settings = RecognitionSettings::default();
        assert_eq!(settings.silence_params(), (-35.0, 0.35));
        let quiet = RecognitionSettings {
            silence_profile: "quiet".into(),
            ..Default::default()
        };
        assert_eq!(quiet.silence_params(), (-45.0, 0.3));
        let noisy = RecognitionSettings {
            silence_profile: "noisy".into(),
            ..Default::default()
        };
        assert_eq!(noisy.silence_params(), (-28.0, 0.45));
        let source = Path::new("/videos/movie.mkv");
        assert_eq!(settings.output_dir_for(source), PathBuf::from("/videos"));
        let custom = RecognitionSettings {
            output_dir_mode: "custom".into(),
            output_dir: Some("/subs".into()),
            ..Default::default()
        };
        assert_eq!(custom.output_dir_for(source), PathBuf::from("/subs"));
        // Old config files without the new fields still load.
        let old: AppConfig =
            serde_json::from_str(r#"{"model_path":"/m"}"#).unwrap();
        assert_eq!(old.recognition.silence_profile, "standard");
        assert!(!old.recognition.diarization);
        assert_eq!(old.recognition.diarization_speakers, 0);
        assert_eq!(old.translation.glossary, "");
        assert_eq!(old.translation.bilingual_order, "original_first");
        assert_eq!(old.translation.concurrency, 4);
        assert!(old.translation.models.is_empty());
        assert_eq!(old.ui.language, "auto");
        assert_eq!(old.ui.format, "srt");
        assert!(old.ui.overwrite);
        assert_eq!(old.ui.max_concurrency, 1);
        assert!(old.ui.f2_model.is_none());
        assert!(old.ui.f3_model.is_none());
        assert!(old.ui.burn_preset.is_none());
        assert!(old.ui.burn_font_size.is_none());
        assert!(old.ui.burn_color.is_none());
        let with_models: AppConfig = serde_json::from_str(
            r#"{"translation":{"model":"a","models":["a","b"]},"ui":{"f2_model":"a","f3_model":"b"}}"#,
        )
        .unwrap();
        assert_eq!(with_models.translation.models, vec!["a", "b"]);
        assert_eq!(with_models.ui.f2_model.as_deref(), Some("a"));
        assert_eq!(with_models.ui.f3_model.as_deref(), Some("b"));
    }

    #[test]
    fn rejects_empty_dir() {
        let dir = temp_dir("empty");
        assert!(validate_model_dir(&dir).is_err());
        let _ = fs::remove_dir_all(&dir);
    }
}
