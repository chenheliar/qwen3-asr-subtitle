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
    if !path.join("config.json").is_file() || !path.join("tokenizer.json").is_file() {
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
         1. 全量模型文件夹（包含 config.json、tokenizer.json、model.safetensors）；\n\
         2. GGUF 量化模型文件夹（包含主模型 .gguf 和 mmproj 开头的 .gguf 两个文件，\
         例如 ggml-org/Qwen3-ASR-1.7B-GGUF 的 Q8_0 版本）；\n\
         也可以选它们的上一级文件夹。"
            .to_string(),
    )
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
    fn rejects_empty_dir() {
        let dir = temp_dir("empty");
        assert!(validate_model_dir(&dir).is_err());
        let _ = fs::remove_dir_all(&dir);
    }
}
