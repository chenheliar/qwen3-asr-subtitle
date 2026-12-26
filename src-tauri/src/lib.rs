//! Tauri backend: model configuration, file picking, and running the
//! Rust transcription pipeline on a background thread.
//!
//! Everything the app needs ships in the installer (the app binary with
//! the pure-Rust Qwen3-ASR engine, plus a bundled ffmpeg). The only
//! thing the user configures after installing is the model folder.

mod config;
mod llama;
mod pipeline;
mod subtitle;
mod translate;

use config::ModelSource;
use qwen3_asr::{best_device, AsrInference, TranscribeOptions};
use translate::TranslationSettings;
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use tauri::{AppHandle, Emitter, Manager, State};

#[derive(Default)]
struct AppState {
    /// Cached engine plus the model path it was loaded from.
    engine: Mutex<Option<(PathBuf, Arc<AsrInference>)>>,
    cancel: Arc<AtomicBool>,
    busy: AtomicBool,
}

#[derive(Serialize)]
struct SetupState {
    model_ready: bool,
    ffmpeg_ready: bool,
    asr_model_path: Option<String>,
    /// Human-readable model kind, e.g. "GGUF 量化模型：...Q8_0.gguf".
    model_description: Option<String>,
    /// Configured model folder as stored in config.
    model_path: Option<String>,
}

#[derive(Serialize)]
struct ModelPickResult {
    ok: bool,
    message: String,
    asr_model_path: Option<String>,
}

fn app_data_dir(app: &AppHandle) -> Result<PathBuf, String> {
    app.path()
        .app_local_data_dir()
        .map_err(|e| format!("无法定位应用数据目录：{e}"))
}

fn ffmpeg_path(app: &AppHandle) -> Option<PathBuf> {
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.to_path_buf()));
    let resource_dir = app.path().resource_dir().ok();
    pipeline::find_ffmpeg(exe_dir.as_deref(), resource_dir.as_deref())
}

fn llama_server_path(app: &AppHandle) -> Option<PathBuf> {
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.to_path_buf()));
    let resource_dir = app.path().resource_dir().ok();
    llama::find_llama_server(exe_dir.as_deref(), resource_dir.as_deref())
}

#[tauri::command]
fn get_setup_state(app: AppHandle) -> Result<SetupState, String> {
    let data_dir = app_data_dir(&app)?;
    let configured = config::load_config(&data_dir).model_path;
    let model = config::configured_model(&data_dir);
    Ok(SetupState {
        model_ready: model.is_some(),
        ffmpeg_ready: ffmpeg_path(&app).is_some(),
        model_description: model.as_ref().map(|m| m.describe()),
        asr_model_path: model.map(|m| m.describe()).or_else(|| configured.clone()),
        model_path: configured,
    })
}

#[tauri::command]
async fn pick_model_folder(
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<Option<ModelPickResult>, String> {
    let picked = rfd::AsyncFileDialog::new()
        .set_title("选择模型文件夹（Qwen3-ASR-1.7B 或它的上一级）")
        .pick_folder()
        .await;
    let Some(folder) = picked else {
        return Ok(None);
    };
    match config::validate_model_dir(folder.path()) {
        Ok(source) => {
            let data_dir = app_data_dir(&app)?;
            let mut app_config = config::load_config(&data_dir);
            app_config.model_path =
                Some(source.stored_path().to_string_lossy().into_owned());
            config::save_config(&data_dir, &app_config)?;
            // Force the engine to reload from the new location.
            *state.engine.lock().unwrap() = None;
            Ok(Some(ModelPickResult {
                ok: true,
                message: "模型文件已配置好。".to_string(),
                asr_model_path: Some(source.describe()),
            }))
        }
        Err(message) => Ok(Some(ModelPickResult {
            ok: false,
            message,
            asr_model_path: None,
        })),
    }
}

#[tauri::command]
async fn pick_media_files() -> Vec<String> {
    let files = rfd::AsyncFileDialog::new()
        .set_title("选择视频或音频文件")
        .add_filter(
            "视频/音频",
            &[
                "mp4", "mkv", "mov", "avi", "webm", "flv", "ts", "m2ts", "m4v", "wmv",
                "mpg", "mpeg", "mp3", "wav", "m4a", "flac", "ogg", "aac", "opus",
            ],
        )
        .pick_files()
        .await;
    files
        .map(|list| {
            list.iter()
                .map(|f| f.path().to_string_lossy().into_owned())
                .collect()
        })
        .unwrap_or_default()
}


#[tauri::command]
async fn pick_subtitle_files() -> Vec<String> {
    let files = rfd::AsyncFileDialog::new()
        .set_title("选择字幕文件")
        .add_filter("字幕", &["srt", "vtt"])
        .pick_files()
        .await;
    files
        .map(|list| {
            list.iter()
                .map(|f| f.path().to_string_lossy().into_owned())
                .collect()
        })
        .unwrap_or_default()
}

#[derive(Serialize)]
struct TranslationSettingsView {
    settings: TranslationSettings,
    has_api_key: bool,
    default_prompt: String,
}

#[tauri::command]
fn get_translation_settings(app: AppHandle) -> Result<TranslationSettingsView, String> {
    let data_dir = app_data_dir(&app)?;
    let settings = config::load_config(&data_dir).translation;
    let has_api_key = config::load_api_key(&settings.provider).is_some();
    Ok(TranslationSettingsView {
        settings,
        has_api_key,
        default_prompt: translate::DEFAULT_PROMPT.to_string(),
    })
}

#[tauri::command]
fn save_translation_settings(
    app: AppHandle,
    settings: TranslationSettings,
    api_key: Option<String>,
) -> Result<bool, String> {
    if let Some(key) = api_key {
        if !key.trim().is_empty() {
            config::save_api_key(&settings.provider, &key)?;
        }
    }
    let data_dir = app_data_dir(&app)?;
    let mut app_config = config::load_config(&data_dir);
    app_config.translation = settings;
    let has_api_key =
        config::load_api_key(&app_config.translation.provider).is_some();
    config::save_config(&data_dir, &app_config)?;
    Ok(has_api_key)
}

#[tauri::command]
async fn test_translation(app: AppHandle) -> Result<String, String> {
    let data_dir = app_data_dir(&app)?;
    let settings = config::load_config(&data_dir).translation;
    let api_key = config::load_api_key(&settings.provider)
        .ok_or_else(|| "还没填写 API Key。".to_string())?;
    tauri::async_runtime::spawn_blocking(move || {
        translate::test_translation(&settings, &api_key)
    })
    .await
    .map_err(|e| format!("测试任务失败：{e}"))?
}

#[tauri::command]
fn get_gpu_info() -> Option<String> {
    let mut cmd = std::process::Command::new("nvidia-smi");
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    let output = cmd
        .args([
            "--query-gpu=name,memory.total",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let line = text.lines().next()?;
    let mut parts = line.split(',').map(|p| p.trim());
    let name = parts.next()?;
    let memory_mib: f64 = parts.next()?.parse().ok()?;
    Some(format!("{name}（显存 {:.0} GB）", memory_mib / 1024.0))
}

#[tauri::command]
fn open_folder(path: String) -> Result<(), String> {
    let target = PathBuf::from(&path);
    if !target.is_dir() {
        return Err(format!("文件夹不存在：{path}"));
    }
    #[cfg(windows)]
    let mut cmd = std::process::Command::new("explorer");
    #[cfg(target_os = "macos")]
    let mut cmd = std::process::Command::new("open");
    #[cfg(all(not(windows), not(target_os = "macos")))]
    let mut cmd = std::process::Command::new("xdg-open");
    cmd.arg(&target)
        .spawn()
        .map_err(|e| format!("无法打开文件夹：{e}"))?;
    Ok(())
}

#[tauri::command]
fn cancel_transcription(state: State<'_, AppState>) {
    state.cancel.store(true, Ordering::SeqCst);
}

fn load_engine(
    state: &AppState,
    model_path: &Path,
    app: &AppHandle,
) -> Result<Arc<AsrInference>, String> {
    let mut guard = state.engine.lock().unwrap();
    if let Some((path, engine)) = guard.as_ref() {
        if path == model_path {
            return Ok(engine.clone());
        }
    }
    let _ = app.emit(
        "transcription-event",
        serde_json::json!({
            "type": "log",
            "message": "正在把模型加载到显卡（第一次需要几十秒）…",
        }),
    );
    config::ensure_tokenizer_json(model_path)?;
    let device = best_device();
    let engine = AsrInference::load(model_path, device)
        .map_err(|e| format!("模型加载失败，请确认模型文件夹完整：{e}"))?;
    let engine = Arc::new(engine);
    *guard = Some((model_path.to_path_buf(), engine.clone()));
    Ok(engine)
}

fn unique_output(path: &Path) -> PathBuf {
    if !path.exists() {
        return path.to_path_buf();
    }
    let stem = path.file_stem().unwrap_or_default().to_string_lossy();
    let ext = path.extension().unwrap_or_default().to_string_lossy();
    for n in 1.. {
        let candidate = path.with_file_name(format!("{stem} ({n}).{ext}"));
        if !candidate.exists() {
            return candidate;
        }
    }
    unreachable!()
}


fn write_subtitle(
    path: &Path,
    cues: &[subtitle::Cue],
    format: &str,
    overwrite: bool,
) -> Result<PathBuf, String> {
    let output = if overwrite {
        path.to_path_buf()
    } else {
        unique_output(path)
    };
    let content = subtitle::render(cues, format);
    // UTF-8 BOM so Windows players detect the encoding.
    let bytes = [vec![0xEF, 0xBB, 0xBF], content.into_bytes()].concat();
    std::fs::write(&output, bytes).map_err(|e| format!("写入字幕失败：{e}"))?;
    Ok(output)
}

#[tauri::command]
fn start_transcription(
    app: AppHandle,
    state: State<'_, AppState>,
    files: Vec<String>,
    language: String,
    format: String,
    overwrite: bool,
    job_kind: String,
    target_language: Option<String>,
    output_mode: Option<String>,
) -> Result<(), String> {
    // "transcribe" = original subtitles only;
    // "transcribe_translate" = transcribe then translate.
    let translate_job = job_kind == "transcribe_translate";
    if state.busy.swap(true, Ordering::SeqCst) {
        return Err("已有任务在运行。".to_string());
    }
    let data_dir = app_data_dir(&app)?;
    let Some(model_source) = config::configured_model(&data_dir) else {
        state.busy.store(false, Ordering::SeqCst);
        return Err("还没配置模型文件，请先选择模型文件夹。".to_string());
    };
    let Some(ffmpeg) = ffmpeg_path(&app) else {
        state.busy.store(false, Ordering::SeqCst);
        return Err("安装包里缺少 ffmpeg，请重新安装应用。".to_string());
    };
    let mut translation = config::load_config(&data_dir).translation;
    translation.enabled = translate_job;
    if let Some(target) = target_language {
        if !target.trim().is_empty() {
            translation.target_code = subtitle::language_code(&target);
            translation.target_language = target;
        }
    }
    if let Some(mode) = output_mode {
        if mode == "bilingual" || mode == "translated" {
            translation.output_mode = mode;
        }
    }
    let translation_key = if translation.enabled {
        match config::load_api_key(&translation.provider) {
            Some(key) => Some(key),
            None => {
                state.busy.store(false, Ordering::SeqCst);
                return Err(
                    "还没填写翻译服务的 API Key，请先在设置「翻译」页填写并保存。"
                        .to_string(),
                );
            }
        }
    } else {
        None
    };

    state.cancel.store(false, Ordering::SeqCst);
    let cancel = state.cancel.clone();
    let job_kind_event = job_kind.clone();
    // Share the engine cache with the worker thread through the app state.
    let app_handle = app.clone();
    std::thread::spawn(move || {
        let state = app_handle.state::<AppState>();
        let emit = |mut payload: serde_json::Value| {
            if let Some(obj) = payload.as_object_mut() {
                obj.insert(
                    "job_kind".to_string(),
                    serde_json::Value::String(job_kind_event.clone()),
                );
            }
            let _ = app_handle.emit("transcription-event", payload);
        };
        // Build the segment transcriber for the configured model kind:
        // full safetensors run on the pure-Rust candle engine, GGUF
        // pairs run on the bundled llama.cpp server.
        let mut transcribe_segment: Box<
            dyn FnMut(&[f32], Option<&str>) -> Result<(String, String), String>,
        > = match &model_source {
            ModelSource::Safetensors(model_path) => {
                match load_engine(&state, model_path, &app_handle) {
                    Ok(engine) => Box::new(move |samples, language| {
                        let seg_secs = samples.len() as f64 / 16_000.0;
                        let mut options = TranscribeOptions::default()
                            .with_max_new_tokens(
                                ((seg_secs * 28.0) as usize).clamp(128, 512),
                            );
                        if let Some(lang) = language {
                            options = options.with_language(lang.to_lowercase());
                        }
                        let result = engine
                            .transcribe_samples(samples, options)
                            .map_err(|e| format!("识别失败：{e}"))?;
                        Ok((result.text, result.language))
                    }),
                    Err(message) => {
                        for file in &files {
                            emit(serde_json::json!({
                                "type": "file_error", "file": file, "message": message,
                            }));
                        }
                        emit(serde_json::json!({
                            "type": "done", "succeeded": 0, "failed": files.len(),
                        }));
                        state.busy.store(false, Ordering::SeqCst);
                        return;
                    }
                }
            }
            ModelSource::Gguf { model, mmproj } => {
                let started = llama_server_path(&app_handle)
                    .ok_or_else(|| {
                        "安装包里缺少 llama.cpp 引擎，请重新安装应用。".to_string()
                    })
                    .and_then(|binary| {
                        emit(serde_json::json!({
                            "type": "log",
                            "message": "正在把 GGUF 量化模型加载到显卡…",
                        }));
                        llama::LlamaServer::start(&binary, model, mmproj)
                    });
                match started {
                    Ok(server) => Box::new(move |samples, language| {
                        server.transcribe_segment(samples, language)
                    }),
                    Err(message) => {
                        for file in &files {
                            emit(serde_json::json!({
                                "type": "file_error", "file": file, "message": message,
                            }));
                        }
                        emit(serde_json::json!({
                            "type": "done", "succeeded": 0, "failed": files.len(),
                        }));
                        state.busy.store(false, Ordering::SeqCst);
                        return;
                    }
                }
            }
        };

        let language_opt = if language.is_empty() || language == "auto" {
            None
        } else {
            Some(language.as_str())
        };
        let mut succeeded = 0usize;
        let mut failed = 0usize;
        let mut cancelled = false;

        for file in &files {
            if cancel.load(Ordering::SeqCst) {
                cancelled = true;
                break;
            }
            let media = PathBuf::from(file);
            let file_for_progress = file.clone();
            let app_for_progress = app_handle.clone();
            let job_kind_progress = job_kind_event.clone();
            let translation_enabled = translation.enabled;
            let outcome = pipeline::transcribe_file(
                &ffmpeg,
                &mut transcribe_segment,
                &media,
                language_opt,
                &cancel,
                move |percent, message| {
                    let _ = app_for_progress.emit(
                        "transcription-event",
                        serde_json::json!({
                            "type": "progress",
                            "job_kind": job_kind_progress,
                            "file": file_for_progress,
                            "percent": if translation_enabled {
                                percent * 85 / 100
                            } else {
                                percent
                            },
                            "message": message,
                        }),
                    );
                },
            );
            match outcome {
                Ok(outcome) if !outcome.cues.is_empty() => {
                    let parent = media.parent().unwrap_or_else(|| Path::new("."));
                    let stem = media.file_stem().unwrap_or_default().to_string_lossy();
                    let main_output = parent.join(format!("{stem}.{format}"));

                    // Optional translation stage. The translated or
                    // bilingual subtitle becomes the main file (so players
                    // auto-load it); the original is kept alongside.
                    let mut final_cues = outcome.cues.clone();
                    let mut translation_error: Option<String> = None;
                    if translation.enabled {
                        if let Some(api_key) = translation_key.as_deref() {
                            let app_for_translation = app_handle.clone();
                            let file_for_translation = file.clone();
                            let job_kind_translation = job_kind_event.clone();
                            let target = translation.target_language.clone();
                            match translate::translate_cues(
                                &translation,
                                api_key,
                                &outcome.cues,
                                &cancel,
                                move |done, total| {
                                    let percent = 86 + (13 * done / total.max(1)) as u32;
                                    let _ = app_for_translation.emit(
                                        "transcription-event",
                                        serde_json::json!({
                                            "type": "progress",
                                            "job_kind": job_kind_translation,
                                            "file": file_for_translation,
                                            "percent": percent,
                                            "message": format!(
                                                "翻译成{target}中：{done}/{total} 条"
                                            ),
                                        }),
                                    );
                                },
                            ) {
                                Ok(translated) => {
                                    final_cues = translate::merge_cues(
                                        &outcome.cues,
                                        &translated,
                                        &translation.output_mode,
                                    );
                                }
                                Err(message) => translation_error = Some(message),
                            }
                        }
                    }

                    if let Some(message) = translation_error {
                        if message == "已取消" {
                            cancelled = true;
                            break;
                        }
                        // Translation failed: still deliver the original
                        // subtitle instead of losing the whole job.
                        let _ = write_subtitle(
                            &main_output, &outcome.cues, &format, overwrite,
                        );
                        failed += 1;
                        emit(serde_json::json!({
                            "type": "file_error", "file": file,
                            "message": format!(
                                "翻译失败，已先生成原文字幕：{message}"
                            ),
                        }));
                        continue;
                    }

                    let write_result = (|| -> Result<PathBuf, String> {
                        if translation.enabled {
                            let original_output =
                                parent.join(format!("{stem}.original.{format}"));
                            write_subtitle(
                                &original_output, &outcome.cues, &format, overwrite,
                            )?;
                        }
                        write_subtitle(&main_output, &final_cues, &format, overwrite)
                    })();
                    match write_result {
                        Ok(output) => {
                            succeeded += 1;
                            emit(serde_json::json!({
                                "type": "file_done",
                                "file": file,
                                "output": output.to_string_lossy(),
                                "cues": final_cues.len(),
                                "detected_language": outcome.detected_language,
                                "translated": translation.enabled,
                                "target_language": translation.target_language,
                                "output_mode": translation.output_mode,
                            }));
                        }
                        Err(message) => {
                            failed += 1;
                            emit(serde_json::json!({
                                "type": "file_error", "file": file,
                                "message": message,
                            }));
                        }
                    }
                }
                Ok(_) => {
                    failed += 1;
                    emit(serde_json::json!({
                        "type": "file_error", "file": file,
                        "message": "没有识别到语音内容，未生成字幕。",
                    }));
                }
                Err(message) if message == "已取消" => {
                    cancelled = true;
                    break;
                }
                Err(message) => {
                    failed += 1;
                    emit(serde_json::json!({
                        "type": "file_error", "file": file, "message": message,
                    }));
                }
            }
        }

        if cancelled {
            emit(serde_json::json!({ "type": "cancelled" }));
        }
        emit(serde_json::json!({
            "type": "done", "succeeded": succeeded, "failed": failed,
        }));
        state.busy.store(false, Ordering::SeqCst);
    });
    Ok(())
}

/// Translate existing subtitle files (.srt / .vtt) without transcription.
/// Output sits beside the input: movie.en.srt -> movie.en.zh.srt.
#[tauri::command]
fn start_subtitle_translation(
    app: AppHandle,
    state: State<'_, AppState>,
    files: Vec<String>,
    target_language: String,
    output_mode: String,
    overwrite: bool,
) -> Result<(), String> {
    if state.busy.swap(true, Ordering::SeqCst) {
        return Err("已有任务在运行。".to_string());
    }
    let data_dir = match app_data_dir(&app) {
        Ok(dir) => dir,
        Err(message) => {
            state.busy.store(false, Ordering::SeqCst);
            return Err(message);
        }
    };
    let mut translation = config::load_config(&data_dir).translation;
    translation.enabled = true;
    if !target_language.trim().is_empty() {
        translation.target_code = subtitle::language_code(&target_language);
        translation.target_language = target_language;
    }
    if output_mode == "bilingual" || output_mode == "translated" {
        translation.output_mode = output_mode;
    }
    let Some(api_key) = config::load_api_key(&translation.provider) else {
        state.busy.store(false, Ordering::SeqCst);
        return Err(
            "还没填写翻译服务的 API Key，请先在设置「翻译」页填写并保存。"
                .to_string(),
        );
    };

    state.cancel.store(false, Ordering::SeqCst);
    let cancel = state.cancel.clone();
    let app_handle = app.clone();
    std::thread::spawn(move || {
        let state = app_handle.state::<AppState>();
        let emit = |mut payload: serde_json::Value| {
            if let Some(obj) = payload.as_object_mut() {
                obj.insert(
                    "job_kind".to_string(),
                    serde_json::Value::String("subtitle_translation".to_string()),
                );
            }
            let _ = app_handle.emit("transcription-event", payload);
        };
        let mut succeeded = 0usize;
        let mut failed = 0usize;
        let mut cancelled = false;

        for file in &files {
            if cancel.load(Ordering::SeqCst) {
                cancelled = true;
                break;
            }
            let input = PathBuf::from(file);
            let ext = input
                .extension()
                .map(|e| e.to_string_lossy().to_lowercase())
                .unwrap_or_default();
            if ext != "srt" && ext != "vtt" {
                failed += 1;
                emit(serde_json::json!({
                    "type": "file_error", "file": file,
                    "message": "只支持 .srt / .vtt 字幕文件。",
                }));
                continue;
            }
            let content = match std::fs::read(&input) {
                Ok(bytes) => String::from_utf8_lossy(&bytes).into_owned(),
                Err(e) => {
                    failed += 1;
                    emit(serde_json::json!({
                        "type": "file_error", "file": file,
                        "message": format!("读取字幕文件失败：{e}"),
                    }));
                    continue;
                }
            };
            let cues = subtitle::parse_subtitles(&content, &ext);
            if cues.is_empty() {
                failed += 1;
                emit(serde_json::json!({
                    "type": "file_error", "file": file,
                    "message": "没有解析到字幕条目，请确认文件格式。",
                }));
                continue;
            }
            emit(serde_json::json!({
                "type": "progress", "file": file, "percent": 5,
                "message": format!("翻译成{}中：0/{} 条", translation.target_language, cues.len()),
            }));
            let app_for_progress = app_handle.clone();
            let file_for_progress = file.clone();
            let target = translation.target_language.clone();
            let translated = translate::translate_cues(
                &translation,
                &api_key,
                &cues,
                &cancel,
                move |done, total| {
                    let percent = 5 + (94 * done / total.max(1)) as u32;
                    let _ = app_for_progress.emit(
                        "transcription-event",
                        serde_json::json!({
                            "type": "progress",
                            "job_kind": "subtitle_translation",
                            "file": file_for_progress,
                            "percent": percent,
                            "message": format!("翻译成{target}中：{done}/{total} 条"),
                        }),
                    );
                },
            );
            match translated {
                Ok(lines) => {
                    let final_cues =
                        translate::merge_cues(&cues, &lines, &translation.output_mode);
                    let parent = input.parent().unwrap_or_else(|| Path::new("."));
                    let stem = input.file_stem().unwrap_or_default().to_string_lossy();
                    let output = parent.join(format!(
                        "{stem}.{}.{ext}",
                        translation.target_code
                    ));
                    match write_subtitle(&output, &final_cues, &ext, overwrite) {
                        Ok(written) => {
                            succeeded += 1;
                            emit(serde_json::json!({
                                "type": "file_done",
                                "file": file,
                                "output": written.to_string_lossy(),
                                "cues": final_cues.len(),
                                "detected_language": "",
                                "translated": true,
                                "target_language": translation.target_language,
                                "output_mode": translation.output_mode,
                            }));
                        }
                        Err(message) => {
                            failed += 1;
                            emit(serde_json::json!({
                                "type": "file_error", "file": file,
                                "message": message,
                            }));
                        }
                    }
                }
                Err(message) if message == "已取消" => {
                    cancelled = true;
                    break;
                }
                Err(message) => {
                    failed += 1;
                    emit(serde_json::json!({
                        "type": "file_error", "file": file,
                        "message": format!("翻译失败：{message}"),
                    }));
                }
            }
        }

        if cancelled {
            emit(serde_json::json!({ "type": "cancelled" }));
        }
        emit(serde_json::json!({
            "type": "done", "succeeded": succeeded, "failed": failed,
        }));
        state.busy.store(false, Ordering::SeqCst);
    });
    Ok(())
}

pub fn run() {
    tauri::Builder::default()
        .manage(AppState::default())
        .invoke_handler(tauri::generate_handler![
            get_setup_state,
            pick_model_folder,
            get_translation_settings,
            save_translation_settings,
            test_translation,
            pick_media_files,
            pick_subtitle_files,
            get_gpu_info,
            open_folder,
            cancel_transcription,
            start_transcription,
            start_subtitle_translation,
        ])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}

#[cfg(test)]
mod real_model_tests {
    /// Real-model check, run manually:
    /// MODEL_DIR=... SAMPLE_WAV=... \
    ///   cargo test --lib safetensors_real_model -- --ignored --nocapture
    #[test]
    #[ignore]
    fn safetensors_real_model_transcribes_speech() {
        use std::path::PathBuf;
        let model_dir = PathBuf::from(std::env::var("MODEL_DIR").unwrap());
        let wav = PathBuf::from(std::env::var("SAMPLE_WAV").unwrap());
        let samples = crate::pipeline::read_wav_samples(&wav).unwrap();
        crate::config::ensure_tokenizer_json(&model_dir).unwrap();
        let engine =
            qwen3_asr::AsrInference::load(&model_dir, qwen3_asr::best_device())
                .unwrap();
        let options = qwen3_asr::TranscribeOptions::default()
            .with_language("english".to_string())
            .with_max_new_tokens(256);
        let result = engine.transcribe_samples(&samples, options).unwrap();
        println!(
            "Safetensors transcript [{}]: {}",
            result.language, result.text
        );
        assert!(
            result.text.to_lowercase().contains("fox"),
            "unexpected transcript: {}",
            result.text
        );
    }
}
