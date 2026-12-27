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

use config::{ModelSource, RecognitionSettings};
use qwen3_asr::{best_device, AsrInference, TranscribeOptions};
use translate::TranslationSettings;
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use tauri::{AppHandle, Emitter, Manager, State};

#[derive(Default)]
struct AppState {
    /// Resident safetensors engine plus the model path it loaded from.
    /// Loaded in the background at startup / after configuration and
    /// kept until the app exits or the model folder changes.
    engine: Mutex<Option<(PathBuf, Arc<AsrInference>)>>,
    /// Resident GGUF llama.cpp server plus its (model, mmproj) paths.
    llama: Mutex<Option<(PathBuf, PathBuf, Arc<Mutex<llama::LlamaServer>>)>>,
    /// "unconfigured" | "loading" | "resident" | "error:<message>"
    model_status: Mutex<String>,
    /// Bumped whenever the model changes so a stale warmup thread
    /// does not overwrite the new model's state.
    warmup_generation: std::sync::atomic::AtomicU64,
    cancel: Arc<AtomicBool>,
    busy: AtomicBool,
}

fn set_model_status(app: &AppHandle, status: &str) {
    let state = app.state::<AppState>();
    *state.model_status.lock().unwrap() = status.to_string();
    let _ = app.emit(
        "model-status",
        serde_json::json!({ "status": status }),
    );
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
    /// Resident-model status for the sidebar.
    model_status: String,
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
fn get_setup_state(
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<SetupState, String> {
    let data_dir = app_data_dir(&app)?;
    let configured = config::load_config(&data_dir).model_path;
    let model = config::configured_model(&data_dir);
    Ok(SetupState {
        model_ready: model.is_some(),
        ffmpeg_ready: ffmpeg_path(&app).is_some(),
        model_description: model.as_ref().map(|m| m.describe()),
        asr_model_path: model.map(|m| m.describe()).or_else(|| configured.clone()),
        model_path: configured,
        model_status: state.model_status.lock().unwrap().clone(),
    })
}

#[tauri::command]
fn get_recognition_settings(app: AppHandle) -> Result<RecognitionSettings, String> {
    let data_dir = app_data_dir(&app)?;
    Ok(config::load_config(&data_dir).recognition)
}

#[tauri::command]
fn save_recognition_settings(
    app: AppHandle,
    settings: RecognitionSettings,
) -> Result<(), String> {
    let data_dir = app_data_dir(&app)?;
    let mut app_config = config::load_config(&data_dir);
    app_config.recognition = settings;
    config::save_config(&data_dir, &app_config)
}

/// Pick a folder (output directory / batch input).
#[tauri::command]
async fn pick_folder(title: String) -> Option<String> {
    rfd::AsyncFileDialog::new()
        .set_title(title)
        .pick_folder()
        .await
        .map(|f| f.path().to_string_lossy().into_owned())
}

/// Expand dropped/selected paths: folders are walked recursively and
/// filtered by kind ("media" | "subtitle"), sorted by file name.
#[tauri::command]
fn expand_paths(paths: Vec<String>, kind: String) -> Vec<String> {
    let extensions: &[&str] = if kind == "subtitle" {
        &["srt", "vtt", "ass"]
    } else {
        &[
            "mp4", "mkv", "mov", "avi", "webm", "flv", "ts", "m2ts", "m4v",
            "wmv", "mpg", "mpeg", "mp3", "wav", "m4a", "flac", "ogg", "aac",
            "opus",
        ]
    };
    pipeline::expand_paths(&paths, extensions)
}

#[tauri::command]
fn probe_audio_tracks(
    app: AppHandle,
    path: String,
) -> Vec<pipeline::AudioTrack> {
    match ffmpeg_path(&app) {
        Some(ffmpeg) => pipeline::probe_audio_tracks(&ffmpeg, Path::new(&path)),
        None => Vec::new(),
    }
}

#[derive(Serialize)]
struct SubtitleFileView {
    path: String,
    format: String,
    cues: Vec<subtitle::Cue>,
}

#[tauri::command]
fn read_subtitle_file(path: String) -> Result<SubtitleFileView, String> {
    let file = PathBuf::from(&path);
    let format = file
        .extension()
        .map(|e| e.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    let bytes = std::fs::read(&file)
        .map_err(|e| format!("读取字幕文件失败：{e}"))?;
    let content = String::from_utf8_lossy(&bytes).into_owned();
    let cues = if format == "txt" {
        content
            .lines()
            .filter(|l| !l.trim().is_empty())
            .enumerate()
            .map(|(i, l)| subtitle::Cue {
                start: i as f64 * 2.0,
                end: i as f64 * 2.0 + 2.0,
                text: l.trim().to_string(),
            })
            .collect()
    } else {
        subtitle::parse_subtitles(&content, &format)
    };
    Ok(SubtitleFileView { path, format, cues })
}

#[tauri::command]
fn save_subtitle_file(path: String, cues: Vec<subtitle::Cue>) -> Result<(), String> {
    let file = PathBuf::from(&path);
    let format = file
        .extension()
        .map(|e| e.to_string_lossy().to_lowercase())
        .unwrap_or_else(|| "srt".to_string());
    let mut cues = cues;
    cues.retain(|c| !c.text.trim().is_empty());
    cues.sort_by(|a, b| a.start.partial_cmp(&b.start).unwrap());
    let content = subtitle::render(&cues, &format);
    let bytes = [vec![0xEF, 0xBB, 0xBF], content.into_bytes()].concat();
    std::fs::write(&file, bytes).map_err(|e| format!("保存字幕失败：{e}"))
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
            // Unload the old resident model and warm up the new one.
            *state.engine.lock().unwrap() = None;
            *state.llama.lock().unwrap() = None;
            warm_up_model(&app);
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
        .add_filter("字幕", &["srt", "vtt", "ass"])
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
    set_model_status(app, "loading");
    let _ = app.emit(
        "transcription-event",
        serde_json::json!({
            "type": "log",
            "message": "正在把模型加载到显卡（第一次需要几十秒）…",
        }),
    );
    let loaded = config::ensure_tokenizer_json(model_path).and_then(|_| {
        let device = best_device();
        AsrInference::load(model_path, device)
            .map_err(|e| format!("模型加载失败，请确认模型文件夹完整：{e}"))
    });
    match loaded {
        Ok(engine) => {
            let engine = Arc::new(engine);
            *guard = Some((model_path.to_path_buf(), engine.clone()));
            drop(guard);
            set_model_status(app, "resident");
            Ok(engine)
        }
        Err(message) => {
            drop(guard);
            set_model_status(app, &format!("error:{message}"));
            Err(message)
        }
    }
}

fn load_llama(
    state: &AppState,
    app: &AppHandle,
    model: &Path,
    mmproj: &Path,
) -> Result<Arc<Mutex<llama::LlamaServer>>, String> {
    let mut guard = state.llama.lock().unwrap();
    if let Some((m, p, server)) = guard.as_ref() {
        if m == model && p == mmproj {
            return Ok(server.clone());
        }
    }
    set_model_status(app, "loading");
    let binary = llama_server_path(app)
        .ok_or_else(|| "安装包里缺少 llama.cpp 引擎，请重新安装应用。".to_string())?;
    let _ = app.emit(
        "transcription-event",
        serde_json::json!({
            "type": "log",
            "message": "正在把 GGUF 量化模型加载到显卡…",
        }),
    );
    match llama::LlamaServer::start(&binary, model, mmproj) {
        Ok(server) => {
            let server = Arc::new(Mutex::new(server));
            *guard = Some((
                model.to_path_buf(),
                mmproj.to_path_buf(),
                server.clone(),
            ));
            drop(guard);
            set_model_status(app, "resident");
            Ok(server)
        }
        Err(message) => {
            drop(guard);
            set_model_status(app, &format!("error:{message}"));
            Err(message)
        }
    }
}

/// Preload the configured model in the background so it stays
/// resident from startup (or configuration) until the app exits.
/// Failures only update the status line; the first real job retries
/// and surfaces the error then.
fn warm_up_model(app: &AppHandle) {
    let state = app.state::<AppState>();
    let generation = state
        .warmup_generation
        .fetch_add(1, Ordering::SeqCst)
        + 1;
    let Ok(data_dir) = app_data_dir(app) else {
        return;
    };
    let Some(source) = config::configured_model(&data_dir) else {
        set_model_status(app, "unconfigured");
        return;
    };
    set_model_status(app, "loading");
    let app_handle = app.clone();
    std::thread::spawn(move || {
        let state = app_handle.state::<AppState>();
        let result = match &source {
            ModelSource::Safetensors(path) => {
                load_engine(&state, path, &app_handle).map(|_| ())
            }
            ModelSource::Gguf { model, mmproj } => {
                load_llama(&state, &app_handle, model, mmproj).map(|_| ())
            }
        };
        // A newer warmup (model changed meanwhile) owns the status.
        if state.warmup_generation.load(Ordering::SeqCst) != generation {
            return;
        }
        match result {
            Ok(()) => set_model_status(&app_handle, "resident"),
            Err(message) => {
                set_model_status(&app_handle, &format!("error:{message}"))
            }
        }
    });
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
    audio_tracks: Option<std::collections::HashMap<String, usize>>,
) -> Result<(), String> {
    // "transcribe" = original subtitles only;
    // "transcribe_translate" = transcribe then translate.
    let translate_job = job_kind == "transcribe_translate";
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
    let Some(model_source) = config::configured_model(&data_dir) else {
        state.busy.store(false, Ordering::SeqCst);
        return Err("还没配置模型文件，请先选择模型文件夹。".to_string());
    };
    let Some(ffmpeg) = ffmpeg_path(&app) else {
        state.busy.store(false, Ordering::SeqCst);
        return Err("安装包里缺少 ffmpeg，请重新安装应用。".to_string());
    };
    let app_config = config::load_config(&data_dir);
    let recognition = app_config.recognition.clone();
    let mut translation = app_config.translation;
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
        // Resident engine: safetensors run on the pure-Rust candle
        // engine, GGUF pairs on the bundled llama.cpp server. Both are
        // loaded once and reused across files and jobs.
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
                match load_llama(&state, &app_handle, model, mmproj) {
                    Ok(server) => Box::new(move |samples, language| {
                        server
                            .lock()
                            .unwrap()
                            .transcribe_segment(samples, language)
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
            let (noise_db, min_silence) = recognition.silence_params();
            let params = pipeline::TranscribeParams {
                language: language_opt.map(|l| l.to_string()),
                audio_track: audio_tracks
                    .as_ref()
                    .and_then(|map| map.get(file).copied())
                    .unwrap_or(0),
                silence_noise_db: noise_db,
                silence_min_secs: min_silence,
            };
            let outcome = pipeline::transcribe_file(
                &ffmpeg,
                &mut transcribe_segment,
                &media,
                &params,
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
                Ok(mut outcome) if !outcome.cues.is_empty() => {
                    // Unify terminology spelling in the recognised text.
                    if !translation.glossary.trim().is_empty() {
                        for cue in &mut outcome.cues {
                            cue.text = translate::apply_glossary_to_text(
                                &cue.text,
                                &translation.glossary,
                            );
                        }
                    }
                    let parent = recognition.output_dir_for(&media);
                    let _ = std::fs::create_dir_all(&parent);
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
                                        &translation.bilingual_order,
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

/// Translate existing subtitle files (.srt / .vtt / .ass).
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
    let app_config = config::load_config(&data_dir);
    let recognition = app_config.recognition.clone();
    let mut translation = app_config.translation;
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
            if ext != "srt" && ext != "vtt" && ext != "ass" {
                failed += 1;
                emit(serde_json::json!({
                    "type": "file_error", "file": file,
                    "message": "只支持 .srt / .vtt / .ass 字幕文件。",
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
            let mut cues = subtitle::parse_subtitles(&content, &ext);
            if !translation.glossary.trim().is_empty() {
                for cue in &mut cues {
                    cue.text = translate::apply_glossary_to_text(
                        &cue.text,
                        &translation.glossary,
                    );
                }
            }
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
                    let final_cues = translate::merge_cues(
                        &cues,
                        &lines,
                        &translation.output_mode,
                        &translation.bilingual_order,
                    );
                    let parent = recognition.output_dir_for(&input);
                    let _ = std::fs::create_dir_all(&parent);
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

/// Burn a generated subtitle into the video picture.
/// Output: 视频名.subtitled.mp4 (beside the video, or in the custom
/// output folder when configured). Events carry job_kind "burn_in"
/// plus the originating feature page so the queue item updates there.
#[tauri::command]
fn start_burn_in(
    app: AppHandle,
    state: State<'_, AppState>,
    video: String,
    subtitle: String,
    feature: String,
) -> Result<(), String> {
    if state.busy.swap(true, Ordering::SeqCst) {
        return Err("已有任务在运行。".to_string());
    }
    let Some(ffmpeg) = ffmpeg_path(&app) else {
        state.busy.store(false, Ordering::SeqCst);
        return Err("安装包里缺少 ffmpeg，请重新安装应用。".to_string());
    };
    let recognition = app_data_dir(&app)
        .map(|dir| config::load_config(&dir).recognition)
        .unwrap_or_default();
    state.cancel.store(false, Ordering::SeqCst);
    let cancel = state.cancel.clone();
    let app_handle = app.clone();
    std::thread::spawn(move || {
        let state = app_handle.state::<AppState>();
        let emit = |payload: serde_json::Value| {
            let _ = app_handle.emit("transcription-event", payload);
        };
        let video_path = PathBuf::from(&video);
        let stem = video_path
            .file_stem()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        let parent = recognition.output_dir_for(&video_path);
        let _ = std::fs::create_dir_all(&parent);
        let output = unique_output(&parent.join(format!("{stem}.subtitled.mp4")));
        let app_for_progress = app_handle.clone();
        let video_for_progress = video.clone();
        let feature_for_progress = feature.clone();
        let result = pipeline::burn_in_subtitles(
            &ffmpeg,
            &video_path,
            Path::new(&subtitle),
            &output,
            &cancel,
            move |percent, message| {
                let _ = app_for_progress.emit(
                    "transcription-event",
                    serde_json::json!({
                        "type": "progress",
                        "job_kind": "burn_in",
                        "feature": feature_for_progress,
                        "file": video_for_progress,
                        "percent": percent,
                        "message": message,
                    }),
                );
            },
        );
        match result {
            Ok(written) => {
                emit(serde_json::json!({
                    "type": "file_done",
                    "job_kind": "burn_in",
                    "feature": feature,
                    "file": video,
                    "output": written.to_string_lossy(),
                    "cues": 0,
                    "detected_language": "",
                    "translated": false,
                    "target_language": "",
                    "output_mode": "",
                    "burned": true,
                }));
                emit(serde_json::json!({
                    "type": "done", "job_kind": "burn_in", "feature": feature,
                    "succeeded": 1, "failed": 0,
                }));
            }
            Err(message) if message == "已取消" => {
                emit(serde_json::json!({
                    "type": "cancelled", "job_kind": "burn_in",
                    "feature": feature,
                }));
                emit(serde_json::json!({
                    "type": "done", "job_kind": "burn_in", "feature": feature,
                    "succeeded": 0, "failed": 0,
                }));
            }
            Err(message) => {
                emit(serde_json::json!({
                    "type": "file_error", "job_kind": "burn_in",
                    "feature": feature, "file": video, "message": message,
                }));
                emit(serde_json::json!({
                    "type": "done", "job_kind": "burn_in", "feature": feature,
                    "succeeded": 0, "failed": 1,
                }));
            }
        }
        state.busy.store(false, Ordering::SeqCst);
    });
    Ok(())
}

pub fn run() {
    tauri::Builder::default()
        .manage(AppState::default())
        .setup(|app| {
            // Keep the model resident from startup until exit.
            warm_up_model(app.handle());
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            get_setup_state,
            pick_model_folder,
            get_translation_settings,
            save_translation_settings,
            get_recognition_settings,
            save_recognition_settings,
            pick_folder,
            expand_paths,
            probe_audio_tracks,
            read_subtitle_file,
            save_subtitle_file,
            test_translation,
            pick_media_files,
            pick_subtitle_files,
            get_gpu_info,
            open_folder,
            cancel_transcription,
            start_transcription,
            start_subtitle_translation,
            start_burn_in,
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
