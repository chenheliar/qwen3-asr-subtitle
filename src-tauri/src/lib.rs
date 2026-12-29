//! Tauri backend: model configuration, file picking, and running the
//! Rust transcription pipeline on a background thread.
//!
//! Everything the app needs ships in the installer (the app binary,
//! bundled llama.cpp CUDA engine, ffmpeg and speaker diarization). The
//! only thing the user configures after installing is the GGUF model folder.

mod components;
mod config;
mod diarize;
mod llama;
mod model_download;
mod pipeline;
mod subtitle;
mod translate;

use config::RecognitionSettings;
use translate::TranslationSettings;
use serde::Serialize;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use tauri::{AppHandle, Emitter, Manager, State};
use tauri_plugin_notification::NotificationExt;

type SegmentFn =
    Arc<dyn Fn(&[f32], Option<&str>) -> Result<(String, String), String> + Send + Sync>;

#[derive(Clone)]
struct RecognizedF2 {
    cues: Vec<subtitle::Cue>,
    speakers: Vec<Option<String>>,
    detected_language: String,
}

#[derive(Default)]
struct AppState {
    /// Resident GGUF llama.cpp server plus its (model, mmproj) paths.
    llama: Mutex<Option<(PathBuf, PathBuf, Arc<llama::LlamaServer>)>>,
    /// Recognition output waiting for the f2 translation stage, keyed by
    /// the source media path.
    f2_recognized: Mutex<std::collections::HashMap<String, RecognizedF2>>,
    /// Completed translation batches per file, so a failed job resumes from
    /// the batches that already succeeded.
    translate_checkpoints:
        Mutex<std::collections::HashMap<String, translate::TranslationCheckpoint>>,
    /// "unconfigured" | "loading" | "resident" | "error:<message>"
    model_status: Mutex<String>,
    /// Bumped whenever the model changes so a stale warmup thread
    /// does not overwrite the new model's state.
    warmup_generation: std::sync::atomic::AtomicU64,
    /// Active jobs: job id -> cancel flag.
    jobs: Mutex<std::collections::HashMap<String, Arc<AtomicBool>>>,
    /// Recent backend log entries so the UI can show logs emitted before
    /// its event listener was ready.
    log_history: Mutex<Vec<LogHistoryEntry>>,
    /// Recognition-model download in flight; blocks new jobs and model swaps.
    model_downloading: AtomicBool,
}

#[derive(Clone, Serialize)]
struct LogHistoryEntry {
    time: u64,
    level: String,
    message: String,
}

fn set_model_status(app: &AppHandle, status: &str) {
    let state = app.state::<AppState>();
    *state.model_status.lock().unwrap() = status.to_string();
    let _ = app.emit(
        "model-status",
        serde_json::json!({ "status": status }),
    );
}

/// Removes the job from the active map when its worker thread ends, and on
/// panic emits a terminal "done" event so the UI queue does not hang.
struct JobGuard {
    app: AppHandle,
    job_id: String,
}

impl Drop for JobGuard {
    fn drop(&mut self) {
        if let Ok(mut jobs) = self.app.state::<AppState>().jobs.lock() {
            jobs.remove(&self.job_id);
        }
        if std::thread::panicking() {
            log_event(
                &self.app,
                "error",
                format!("后台任务异常终止：{}", self.job_id),
            );
            let _ = self.app.emit(
                "transcription-event",
                serde_json::json!({
                    "type": "done",
                    "job_id": self.job_id,
                    "succeeded": 0,
                    "failed": 1,
                }),
            );
        }
    }
}

/// Clears the recognition-model download flag on every exit path, including
/// a panic in the download worker.
struct ModelDownloadGuard {
    app: AppHandle,
}

impl Drop for ModelDownloadGuard {
    fn drop(&mut self) {
        self.app
            .state::<AppState>()
            .model_downloading
            .store(false, Ordering::SeqCst);
    }
}

fn jobs_active(state: &AppState) -> bool {
    !state.jobs.lock().unwrap().is_empty()
}

fn register_job(state: &AppState, job_id: &str) -> Result<Arc<AtomicBool>, String> {
    if job_id.trim().is_empty() {
        return Err("缺少任务 ID。".to_string());
    }
    let mut jobs = state.jobs.lock().unwrap();
    // Checked while holding `jobs`; `download_model` sets the flag before it
    // inspects `jobs`, so a job cannot slip in during a model download.
    if state.model_downloading.load(Ordering::SeqCst) {
        return Err("识别模型正在下载，请等下载完成后再开始任务。".to_string());
    }
    if jobs.contains_key(job_id) {
        return Err("任务 ID 重复。".to_string());
    }
    let cancel = Arc::new(AtomicBool::new(false));
    jobs.insert(job_id.to_string(), cancel.clone());
    Ok(cancel)
}

/// Status updates from a background warm-up only apply while that warm-up is
/// still current; job-triggered loads pass `None` and always apply.
fn set_status_if_current(
    app: &AppHandle,
    state: &AppState,
    generation: Option<u64>,
    status: &str,
) {
    if let Some(g) = generation {
        if state.warmup_generation.load(Ordering::SeqCst) != g {
            return;
        }
    }
    set_model_status(app, status);
}

#[derive(Serialize)]
struct SetupState {
    model_ready: bool,
    ffmpeg_ready: bool,
    llama_ready: bool,
    /// Optional CUDA component installed in app data.
    cuda_ready: bool,
    diarizer_ready: bool,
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

fn model_busy_result() -> ModelPickResult {
    ModelPickResult {
        ok: false,
        message: "有任务正在运行，请等任务结束后再更换模型。".to_string(),
        asr_model_path: None,
    }
}

fn model_download_busy_result() -> ModelPickResult {
    ModelPickResult {
        ok: false,
        message: "识别模型正在下载，请等下载完成后再更换模型。".to_string(),
        asr_model_path: None,
    }
}

fn app_data_dir(app: &AppHandle) -> Result<PathBuf, String> {
    app.path()
        .app_local_data_dir()
        .map_err(|e| format!("无法定位应用数据目录：{e}"))
}

/// Application install directory: the folder holding the executable. The
/// downloaded recognition model lives in its `models` subfolder so it travels
/// with the install directory and is easy to find/clean up.
fn install_dir() -> Result<PathBuf, String> {
    let exe = std::env::current_exe()
        .map_err(|e| format!("无法定位应用可执行文件：{e}"))?;
    exe.parent()
        .map(|p| p.to_path_buf())
        .ok_or_else(|| "无法定位应用安装目录。".to_string())
}

fn log_level_rank(level: &str) -> u8 {
    match level.to_ascii_lowercase().as_str() {
        "debug" => 0,
        "warn" | "warning" => 2,
        "error" => 3,
        _ => 1,
    }
}

fn utc_timestamp_at(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    format!(
        "{year:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z",
        rem / 3600,
        (rem % 3600) / 60,
        rem % 60
    )
}

fn utc_timestamp() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    utc_timestamp_at(secs)
}

fn append_log_file(app: &AppHandle, level: &str, message: &str) {
    let Ok(data_dir) = app_data_dir(app) else {
        return;
    };
    let threshold = config::load_config(&data_dir)
        .ui
        .log_level
        .as_deref()
        .map(log_level_rank)
        .unwrap_or(1);
    if log_level_rank(level) < threshold {
        return;
    }
    let dir = data_dir.join("logs");
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join("app.log");
    // shortcut: 单文件上限 5 MB，超出后轮转为 app.old.log；需要长期归档再升级。
    if std::fs::metadata(&path)
        .map(|m| m.len() > 5 * 1024 * 1024)
        .unwrap_or(false)
    {
        let _ = std::fs::rename(&path, dir.join("app.old.log"));
    }
    let line = format!(
        "[{}] [{}] {}\n",
        utc_timestamp(),
        level.to_ascii_uppercase(),
        message
    );
    if let Ok(mut file) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
    {
        let _ = file.write_all(line.as_bytes());
    }
}

fn log_event(app: &AppHandle, level: &str, message: impl AsRef<str>) {
    let message = message.as_ref();
    let time = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    {
        let state = app.state::<AppState>();
        if let Ok(mut history) = state.log_history.lock() {
            history.push(LogHistoryEntry {
                time,
                level: level.to_string(),
                message: message.to_string(),
            });
            if history.len() > 500 {
                let drop = history.len() - 500;
                history.drain(0..drop);
            }
        };
    }
    let _ = app.emit(
        "app-log",
        serde_json::json!({ "time": time, "level": level, "message": message }),
    );
    append_log_file(app, level, message);
}

#[tauri::command]
fn get_log_history(state: State<'_, AppState>) -> Vec<LogHistoryEntry> {
    state.log_history.lock().map(|h| h.clone()).unwrap_or_default()
}

#[tauri::command]
fn write_log(app: AppHandle, level: String, message: String) {
    append_log_file(&app, &level, &message);
}

#[tauri::command]
fn open_log_folder(app: AppHandle) -> Result<(), String> {
    let dir = app_data_dir(&app)?.join("logs");
    std::fs::create_dir_all(&dir).map_err(|e| format!("创建日志文件夹失败：{e}"))?;
    open_folder(dir.to_string_lossy().into_owned())
}

fn ffmpeg_path(app: &AppHandle) -> Option<PathBuf> {
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.to_path_buf()));
    let resource_dir = app.path().resource_dir().ok();
    pipeline::find_ffmpeg(exe_dir.as_deref(), resource_dir.as_deref())
}

fn diarizer_for(app: &AppHandle) -> Option<diarize::Diarizer> {
    if let Ok(data_dir) = app_data_dir(app) {
        if let Ok(dir) = components::component_dir(&data_dir, components::DIARIZATION_KIND) {
            if let Some(diarizer) = diarize::find_diarizer_in_dir(&dir) {
                return Some(diarizer);
            }
        }
    }
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.to_path_buf()));
    let resource_dir = app.path().resource_dir().ok();
    diarize::find_diarizer(exe_dir.as_deref(), resource_dir.as_deref())
}

fn cuda_component_dir(app: &AppHandle) -> Option<PathBuf> {
    let data_dir = app_data_dir(app).ok()?;
    let dir = components::component_dir(&data_dir, components::CUDA_KIND).ok()?;
    if components::dir_ready(&dir, components::CUDA_KIND) {
        Some(dir)
    } else {
        None
    }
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
        llama_ready: llama_server_path(&app).is_some(),
        cuda_ready: components::cuda_ready(&data_dir),
        diarizer_ready: diarizer_for(&app).is_some(),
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

#[tauri::command]
fn get_ui_settings(app: AppHandle) -> Result<config::UiSettings, String> {
    let data_dir = app_data_dir(&app)?;
    Ok(config::load_config(&data_dir).ui)
}

#[tauri::command]
fn save_ui_settings(app: AppHandle, settings: config::UiSettings) -> Result<(), String> {
    let data_dir = app_data_dir(&app)?;
    let mut app_config = config::load_config(&data_dir);
    app_config.ui = settings;
    config::save_config(&data_dir, &app_config)
}

#[tauri::command]
async fn list_translation_models(
    settings: TranslationSettings,
    api_key: Option<String>,
) -> Result<Vec<translate::ModelInfo>, String> {
    let typed_key = api_key.filter(|k| !k.trim().is_empty());
    let key = typed_key
        .or_else(|| config::load_api_key(&settings.provider))
        .unwrap_or_default();
    tauri::async_runtime::spawn_blocking(move || translate::list_models(&settings, &key))
        .await
        .map_err(|e| format!("获取模型列表任务失败：{e}"))?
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
async fn expand_paths(paths: Vec<String>, kind: String) -> Vec<String> {
    tauri::async_runtime::spawn_blocking(move || {
        let extensions: &[&str] = if kind == "subtitle" {
            &["srt", "vtt", "ass"]
        } else if kind == "burn" {
            &[
                "mp4", "mkv", "mov", "avi", "webm", "flv", "ts", "m2ts", "m4v",
                "wmv", "mpg", "mpeg", "mp3", "wav", "m4a", "flac", "ogg", "aac",
                "opus", "srt", "vtt", "ass",
            ]
        } else {
            &[
                "mp4", "mkv", "mov", "avi", "webm", "flv", "ts", "m2ts", "m4v",
                "wmv", "mpg", "mpeg", "mp3", "wav", "m4a", "flac", "ogg", "aac",
                "opus",
            ]
        };
        pipeline::expand_paths(&paths, extensions)
    })
    .await
    .unwrap_or_default()
}

#[tauri::command]
async fn list_burn_subtitles(video: String, preferred_code: Option<String>) -> Vec<String> {
    tauri::async_runtime::spawn_blocking(move || {
        pipeline::burn_subtitle_candidates(Path::new(&video), preferred_code.as_deref())
            .into_iter()
            .map(|path| path.to_string_lossy().into_owned())
            .collect()
    })
    .await
    .unwrap_or_default()
}

#[tauri::command]
async fn probe_audio_tracks(
    app: AppHandle,
    path: String,
) -> Vec<pipeline::AudioTrack> {
    tauri::async_runtime::spawn_blocking(move || match ffmpeg_path(&app) {
        Some(ffmpeg) => pipeline::probe_audio_tracks(&ffmpeg, Path::new(&path)),
        None => Vec::new(),
    })
    .await
    .unwrap_or_default()
}

#[derive(Serialize)]
struct SubtitleFileView {
    path: String,
    format: String,
    cues: Vec<subtitle::Cue>,
}

#[tauri::command]
async fn read_subtitle_file(path: String) -> Result<SubtitleFileView, String> {
    tauri::async_runtime::spawn_blocking(move || -> Result<SubtitleFileView, String> {
        let file = PathBuf::from(&path);
        let format = file
            .extension()
            .map(|e| e.to_string_lossy().to_lowercase())
            .unwrap_or_default();
        let bytes = std::fs::read(&file)
            .map_err(|e| format!("读取字幕文件失败：{e}"))?;
        let content = subtitle::decode_text(&bytes);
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
    })
    .await
    .map_err(|e| format!("读取字幕任务失败：{e}"))?
}

#[tauri::command]
async fn save_subtitle_file(path: String, mut cues: Vec<subtitle::Cue>) -> Result<(), String> {
    tauri::async_runtime::spawn_blocking(move || -> Result<(), String> {
        let file = PathBuf::from(&path);
        let format = file
            .extension()
            .map(|e| e.to_string_lossy().to_lowercase())
            .unwrap_or_else(|| "srt".to_string());
        cues.retain(|c| !c.text.trim().is_empty());
        let content = if format == "ass" {
            // Keep the original ASS styles: only Start/End/Text of the matching
            // Dialogue lines are rewritten. Fall back to a full render when the
            // file on disk no longer has the same number of cues.
            std::fs::read(&file)
                .ok()
                .map(|bytes| subtitle::decode_text(&bytes))
                .and_then(|original| subtitle::rewrite_ass_dialogues(&original, &cues, true))
                .unwrap_or_else(|| {
                    let mut sorted = cues.clone();
                    sorted.sort_by(|a, b| a.start.partial_cmp(&b.start).unwrap());
                    subtitle::render(&sorted, "ass")
                })
        } else {
            cues.sort_by(|a, b| a.start.partial_cmp(&b.start).unwrap());
            subtitle::render(&cues, &format)
        };
        let bytes = [vec![0xEF, 0xBB, 0xBF], content.into_bytes()].concat();
        if file.is_file() {
            let backup = file.with_extension(format!("{format}.bak"));
            let _ = std::fs::copy(&file, backup);
        }
        let tmp = file.with_extension(format!("{format}.tmp"));
        std::fs::write(&tmp, bytes).map_err(|e| format!("保存字幕失败：{e}"))?;
        std::fs::rename(&tmp, &file).map_err(|e| {
            let _ = std::fs::remove_file(&tmp);
            format!("保存字幕失败：{e}")
        })
    })
    .await
    .map_err(|e| format!("保存字幕任务失败：{e}"))?
}

#[tauri::command]
async fn pick_model_folder(
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<Option<ModelPickResult>, String> {
    if state.model_downloading.load(Ordering::SeqCst) {
        return Ok(Some(model_download_busy_result()));
    }
    if jobs_active(&state) {
        return Ok(Some(model_busy_result()));
    }
    let picked = rfd::AsyncFileDialog::new()
        .set_title("选择模型文件夹（包含 GGUF 主模型和 mmproj）")
        .pick_folder()
        .await;
    let Some(folder) = picked else {
        return Ok(None);
    };
    // A job may have started while the folder dialog was open.
    if state.model_downloading.load(Ordering::SeqCst) {
        return Ok(Some(model_download_busy_result()));
    }
    if jobs_active(&state) {
        return Ok(Some(model_busy_result()));
    }
    match config::validate_model_dir(folder.path()) {
        Ok(source) => {
            log_event(
                &app,
                "info",
                format!("已选择模型文件夹：{}（{}）", folder.path().display(), source.describe()),
            );
            let data_dir = app_data_dir(&app)?;
            let mut app_config = config::load_config(&data_dir);
            app_config.model_path =
                Some(source.stored_path().to_string_lossy().into_owned());
            config::save_config(&data_dir, &app_config)?;
            // Unload the old resident model and warm up the new one.
            *state.llama.lock().unwrap() = None;
            state.f2_recognized.lock().unwrap().clear();
            warm_up_model(&app);
            Ok(Some(ModelPickResult {
                ok: true,
                message: "模型文件已配置好。".to_string(),
                asr_model_path: Some(source.describe()),
            }))
        }
        Err(message) => {
            log_event(&app, "warn", format!("模型文件夹无效：{message}"));
            Ok(Some(ModelPickResult {
                ok: false,
                message,
                asr_model_path: None,
            }))
        }
    }
}

/// Download the Qwen3-ASR Q8_0 recognition model (main GGUF + mmproj) from
/// ModelScope, verify both files, then configure and preload the new model.
///
/// Progress is emitted as `model-download-progress`; the command resolves only
/// after both files are installed (or rejects with a user-facing reason).
/// While the download runs, new jobs and manual model-folder changes are refused.
#[tauri::command]
async fn download_model(
    app: AppHandle,
    state: State<'_, AppState>,
    force: Option<bool>,
) -> Result<(), String> {
    let force = force.unwrap_or(false);
    if jobs_active(&state) {
        return Err("有任务正在运行，请等任务结束后再下载或更换模型。".to_string());
    }
    if state.model_downloading.swap(true, Ordering::SeqCst) {
        return Err("已有模型下载任务进行中，请等待完成。".to_string());
    }
    // Re-check after claiming the flag; `register_job` checks the flag while
    // holding the jobs lock, so the two orders cannot both succeed.
    if jobs_active(&state) {
        state.model_downloading.store(false, Ordering::SeqCst);
        return Err("有任务正在运行，请等任务结束后再下载或更换模型。".to_string());
    }
    let guard = ModelDownloadGuard { app: app.clone() };
    let data_dir = app_data_dir(&app)?;
    // Release the resident model first: an old llama-server still mapping the
    // GGUFs in the target folder can make the later replace fail on Windows.
    // Jobs and manual model changes are blocked while downloading; bump the
    // generation so any earlier warm-up no longer owns the status line.
    state.warmup_generation.fetch_add(1, Ordering::SeqCst);
    *state.llama.lock().unwrap() = None;
    set_model_status(&app, "unloaded");
    let task_install_dir = install_dir()?;
    let progress_app = app.clone();
    log_event(
        &app,
        "info",
        if force {
            "开始从 ModelScope 重新下载识别模型（Qwen3-ASR-1.7B-GGUF Q8_0）。"
        } else {
            "开始从 ModelScope 下载识别模型（Qwen3-ASR-1.7B-GGUF Q8_0）。"
        },
    );
    let result = tauri::async_runtime::spawn_blocking(move || {
        model_download::download_model(&task_install_dir, force, &mut |progress| {
            let _ = progress_app.emit("model-download-progress", progress);
        })
    })
    .await;
    let dir = match result {
        Ok(Ok(dir)) => dir,
        Ok(Err(message)) => {
            log_event(&app, "error", format!("识别模型下载失败：{message}"));
            warm_up_model(&app);
            return Err(message);
        }
        Err(e) => {
            let message = format!("模型下载任务异常：{e}");
            log_event(&app, "error", format!("识别模型下载失败：{message}"));
            warm_up_model(&app);
            return Err(message);
        }
    };
    let source = match config::validate_model_dir(&dir) {
        Ok(source) => source,
        Err(e) => {
            let message = format!("模型文件已下载，但校验模型目录失败：{e}");
            log_event(&app, "error", format!("识别模型配置失败：{message}"));
            warm_up_model(&app);
            return Err(message);
        }
    };
    let mut app_config = config::load_config(&data_dir);
    app_config.model_path = Some(source.stored_path().to_string_lossy().into_owned());
    if let Err(e) = config::save_config(&data_dir, &app_config) {
        let message = format!("保存模型配置失败：{e}");
        log_event(&app, "error", format!("识别模型配置失败：{message}"));
        warm_up_model(&app);
        return Err(message);
    }
    log_event(
        &app,
        "info",
        if force {
            format!("识别模型已重新下载并自动配置：{}", source.describe())
        } else {
            format!("识别模型已下载并自动配置：{}", source.describe())
        },
    );
    state.f2_recognized.lock().unwrap().clear();
    warm_up_model(&app);
    drop(guard);
    Ok(())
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
async fn pick_subtitle_files(default_dir: Option<String>) -> Vec<String> {
    let mut dialog = rfd::AsyncFileDialog::new()
        .set_title("选择字幕文件")
        .add_filter("字幕", &["srt", "vtt", "ass"]);
    if let Some(dir) = default_dir
        .as_deref()
        .map(Path::new)
        .filter(|dir| dir.is_dir())
    {
        dialog = dialog.set_directory(dir);
    }
    let files = dialog.pick_files().await;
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
fn clear_api_key(provider: String) -> Result<bool, String> {
    let provider = provider.trim().to_ascii_lowercase();
    if provider.is_empty() {
        return Err("未知的翻译服务商。".to_string());
    }
    config::save_api_key(&provider, "")?;
    Ok(false)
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

#[derive(Serialize)]
struct GpuInfo {
    name: String,
    total_mib: u32,
    free_mib: u32,
}

fn query_gpu_info() -> Option<GpuInfo> {
    let mut cmd = std::process::Command::new("nvidia-smi");
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    let output = cmd
        .args([
            "--query-gpu=name,memory.total,memory.free",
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
    let name = parts.next()?.to_string();
    let total_mib: f64 = parts.next()?.parse().ok()?;
    let free_mib: f64 = parts.next()?.parse().ok()?;
    Some(GpuInfo {
        name,
        total_mib: total_mib.round() as u32,
        free_mib: free_mib.round() as u32,
    })
}

#[tauri::command]
async fn get_gpu_info() -> Option<GpuInfo> {
    tauri::async_runtime::spawn_blocking(query_gpu_info)
        .await
        .ok()
        .flatten()
}

#[tauri::command]
fn close_main_window(app: AppHandle) {
    if let Some(window) = app.get_webview_window("main") {
        let _ = window.destroy();
    }
}

#[tauri::command]
fn set_window_title(app: AppHandle, title: String) {
    if let Some(window) = app.get_webview_window("main") {
        let _ = window.set_title(&title);
    }
}

static KEEP_AWAKE_ACTIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Prevent the system from sleeping while a queue is active.
#[tauri::command]
fn set_keep_awake(active: bool) {
    KEEP_AWAKE_ACTIVE.store(active, Ordering::SeqCst);
    #[cfg(windows)]
    {
        #[link(name = "kernel32")]
        extern "system" {
            fn SetThreadExecutionState(flags: u32) -> u32;
        }
        let flags = if active { 0x8000_0001 } else { 0x8000_0000 };
        unsafe {
            SetThreadExecutionState(flags);
        }
    }
}

#[cfg(windows)]
fn flash_window_and_beep() {
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    #[repr(C)]
    struct FlashWInfo {
        cb_size: u32,
        hwnd: isize,
        dw_flags: u32,
        u_count: u32,
        dw_timeout: u32,
    }
    #[link(name = "user32")]
    extern "system" {
        fn FindWindowW(class_name: *const u16, window_name: *const u16) -> isize;
        fn FlashWindowEx(info: *mut FlashWInfo) -> i32;
        fn MessageBeep(utype: u32) -> i32;
    }
    let title: Vec<u16> = OsStr::new("视频字幕生成器")
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    unsafe {
        let hwnd = FindWindowW(std::ptr::null(), title.as_ptr());
        if hwnd != 0 {
            let mut info = FlashWInfo {
                cb_size: std::mem::size_of::<FlashWInfo>() as u32,
                hwnd,
                dw_flags: 3 | 12, // FLASHW_ALL | FLASHW_TIMERNOFG
                u_count: 0,
                dw_timeout: 0,
            };
            FlashWindowEx(&mut info);
        }
        MessageBeep(0x40);
    }
}

#[cfg(not(windows))]
fn flash_window_and_beep() {}

#[tauri::command]
fn notify_done(app: AppHandle, title: String, body: String) {
    let _ = app
        .notification()
        .builder()
        .title(title.as_str())
        .body(body.as_str())
        .show();
    flash_window_and_beep();
}

#[tauri::command]
fn release_model(app: AppHandle, state: State<'_, AppState>) -> Result<bool, String> {
    state.warmup_generation.fetch_add(1, Ordering::SeqCst);
    let had_model = {
        let mut guard = state.llama.lock().map_err(|_| "模型状态异常".to_string())?;
        guard.take().is_some()
    };
    llama::kill_resident_server();
    if had_model {
        set_model_status(&app, "unloaded");
        log_event(&app, "info", "已释放模型显存，下次任务会自动重新加载。");
    }
    Ok(had_model)
}

fn ensure_no_active_jobs(state: &AppState) -> Result<(), String> {
    if state.jobs.lock().map(|jobs| !jobs.is_empty()).unwrap_or(false) {
        return Err("有任务正在运行，请等任务结束后再安装组件。".to_string());
    }
    Ok(())
}

fn prepare_component_install(app: &AppHandle, state: &AppState, kind: &str) {
    if kind == components::CUDA_KIND {
        state.warmup_generation.fetch_add(1, Ordering::SeqCst);
        match state.llama.lock() {
            Ok(mut guard) => {
                guard.take();
            }
            Err(poisoned) => {
                poisoned.into_inner().take();
            }
        }
        llama::kill_resident_server();
        set_model_status(app, "unloaded");
    }
}

#[tauri::command]
async fn install_component_download(app: AppHandle, kind: String) -> Result<(), String> {
    let kind = kind.to_ascii_lowercase();
    components::asset_name(&kind)?;
    {
        let state = app.state::<AppState>();
        ensure_no_active_jobs(&state)?;
        prepare_component_install(&app, &state, &kind);
    }
    let data_dir = app_data_dir(&app)?;
    let kind_work = kind.clone();
    let kind_event = kind.clone();
    let emitter = app.clone();
    tauri::async_runtime::spawn_blocking(move || {
        components::download_and_install(&data_dir, &kind_work, |downloaded, total| {
            let _ = emitter.emit(
                "component-progress",
                serde_json::json!({
                    "kind": kind_event.as_str(),
                    "downloaded": downloaded,
                    "total": total,
                }),
            );
        })
    })
    .await
    .map_err(|e| format!("组件下载任务异常：{e}"))??;
    log_event(&app, "info", format!("可选组件已下载并安装：{kind}"));
    Ok(())
}

#[tauri::command]
async fn install_component_local(
    app: AppHandle,
    kind: String,
    path: Option<String>,
) -> Result<bool, String> {
    let kind = kind.to_ascii_lowercase();
    components::asset_name(&kind)?;
    let zip_path = if let Some(path) = path.filter(|p| !p.trim().is_empty()) {
        PathBuf::from(path)
    } else {
        let Some(file) = rfd::AsyncFileDialog::new()
            .set_title("选择组件 ZIP 压缩包")
            .add_filter("ZIP 压缩包", &["zip"])
            .pick_file()
            .await
        else {
            return Ok(false);
        };
        file.path().to_path_buf()
    };
    {
        let state = app.state::<AppState>();
        ensure_no_active_jobs(&state)?;
        prepare_component_install(&app, &state, &kind);
    }
    let data_dir = app_data_dir(&app)?;
    let kind_work = kind.clone();
    tauri::async_runtime::spawn_blocking(move || {
        components::install_zip_file(&data_dir, &kind_work, &zip_path)
    })
    .await
    .map_err(|e| format!("组件安装任务异常：{e}"))??;
    log_event(&app, "info", format!("可选组件已从本地 ZIP 安装：{kind}"));
    Ok(true)
}

#[tauri::command]
async fn export_diagnostics(app: AppHandle, log_text: String) -> Result<Option<String>, String> {
    let data_dir = app_data_dir(&app)?;
    let app_config = config::load_config(&data_dir);
    let gpu = query_gpu_info()
        .map(|g| format!("{}（显存 {:.1} GB，可用 {:.1} GB）", g.name, g.total_mib as f64 / 1024.0, g.free_mib as f64 / 1024.0))
        .unwrap_or_else(|| "未检测到 NVIDIA 显卡".to_string());
    let config_text = serde_json::to_string_pretty(&app_config).unwrap_or_default();
    let body = format!(
        "视频字幕生成器 诊断信息\n版本: {}\n系统: {} {}\nGPU: {}\n组件: ffmpeg={} llama={} 角色分离={}\n\n--- 配置（不含 API Key）---\n{}\n\n--- 日志 ---\n{}",
        env!("CARGO_PKG_VERSION"),
        std::env::consts::OS,
        std::env::consts::ARCH,
        gpu,
        if ffmpeg_path(&app).is_some() { "就绪" } else { "缺失" },
        if llama_server_path(&app).is_some() { "就绪" } else { "缺失" },
        if diarizer_for(&app).is_some() { "就绪" } else { "缺失" },
        config_text,
        log_text
    );
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let file = rfd::AsyncFileDialog::new()
        .set_title("导出诊断信息")
        .set_file_name(format!("qwen3-asr-diagnostics-{stamp}.txt"))
        .save_file()
        .await;
    let Some(file) = file else {
        return Ok(None);
    };
    let path = file.path().to_path_buf();
    std::fs::write(&path, body).map_err(|e| format!("写入诊断文件失败：{e}"))?;
    Ok(Some(path.to_string_lossy().into_owned()))
}

#[cfg(windows)]
fn ensure_single_instance() -> bool {
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "kernel32")]
    extern "system" {
        fn CreateMutexW(
            attrs: *mut std::ffi::c_void,
            initial_owner: i32,
            name: *const u16,
        ) -> *mut std::ffi::c_void;
    }
    #[link(name = "user32")]
    extern "system" {
        fn FindWindowW(class_name: *const u16, window_name: *const u16) -> isize;
        fn ShowWindow(hwnd: isize, cmd: i32) -> i32;
        fn SetForegroundWindow(hwnd: isize) -> i32;
        fn IsIconic(hwnd: isize) -> i32;
    }
    let mutex_name: Vec<u16> = OsStr::new("Local\\com.heliar.qwen3-asr-subtitle")
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    // Handle stays open for the process lifetime on purpose.
    let handle = unsafe { CreateMutexW(std::ptr::null_mut(), 0, mutex_name.as_ptr()) };
    if handle.is_null() {
        return true;
    }
    if std::io::Error::last_os_error().raw_os_error() != Some(183) {
        return true;
    }
    let title: Vec<u16> = OsStr::new("视频字幕生成器")
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    unsafe {
        let hwnd = FindWindowW(std::ptr::null(), title.as_ptr());
        if hwnd != 0 {
            if IsIconic(hwnd) != 0 {
                ShowWindow(hwnd, 9); // SW_RESTORE
            }
            ShowWindow(hwnd, 5); // SW_SHOW
            SetForegroundWindow(hwnd);
        }
    }
    false
}

#[cfg(not(windows))]
fn ensure_single_instance() -> bool {
    true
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

fn is_allowed_download_url(url: &str) -> bool {
    let url = url.trim();
    if url.is_empty()
        || url
            .chars()
            .any(|c| c.is_control() || c.is_whitespace() || c == '"' || c == '\'')
    {
        return false;
    }
    const ALLOWED: [&str; 6] = [
        "https://huggingface.co/",
        "https://modelscope.cn/",
        "https://www.modelscope.cn/",
        "https://www.nvidia.com/",
        "https://www.nvidia.cn/",
        "https://github.com/chenheliar/qwen3-asr-subtitle/releases/",
    ];
    ALLOWED.iter().any(|prefix| url.starts_with(prefix))
}

#[tauri::command]
fn open_url(url: String) -> Result<(), String> {
    let url = url.trim();
    if !is_allowed_download_url(url) {
        return Err("不支持的下载链接。".to_string());
    }
    #[cfg(windows)]
    let mut cmd = {
        use std::os::windows::process::CommandExt;
        let mut cmd = std::process::Command::new("cmd");
        cmd.args(["/C", "start", "", url]);
        cmd.creation_flags(0x0800_0000);
        cmd
    };
    #[cfg(target_os = "macos")]
    let mut cmd = {
        let mut cmd = std::process::Command::new("open");
        cmd.arg(url);
        cmd
    };
    #[cfg(all(not(windows), not(target_os = "macos")))]
    let mut cmd = {
        let mut cmd = std::process::Command::new("xdg-open");
        cmd.arg(url);
        cmd
    };
    cmd.spawn()
        .map_err(|e| format!("无法打开下载页面：{e}"))?;
    Ok(())
}

#[tauri::command]
fn cancel_job(state: State<'_, AppState>, job_id: String) {
    if let Some(token) = state.jobs.lock().unwrap().get(&job_id) {
        token.store(true, Ordering::SeqCst);
    }
}

#[tauri::command]
fn cancel_all_jobs(state: State<'_, AppState>) {
    for token in state.jobs.lock().unwrap().values() {
        token.store(true, Ordering::SeqCst);
    }
}

fn load_llama(
    state: &AppState,
    app: &AppHandle,
    model: &Path,
    mmproj: &Path,
    generation: Option<u64>,
) -> Result<Arc<llama::LlamaServer>, String> {
    let mut guard = state.llama.lock().unwrap();
    if let Some((m, p, server)) = guard.as_ref() {
        if m == model && p == mmproj {
            return Ok(server.clone());
        }
    }
    set_status_if_current(app, state, generation, "loading");
    let binary = llama_server_path(app)
        .ok_or_else(|| "安装包里缺少 llama.cpp 引擎，请重新安装应用。".to_string())?;
    let cuda_dir = cuda_component_dir(app);
    if cuda_dir.is_some() {
        log_event(app, "info", "检测到 CUDA 加速组件，优先使用显卡推理。");
    } else {
        log_event(app, "info", "未安装 CUDA 加速组件，使用 CPU 推理（速度较慢）。");
    }
    log_event(app, "info", "正在加载 GGUF 量化模型…");
    log_event(
        app,
        "debug",
        format!(
            "llama-server：{}；模型：{}；mmproj：{}",
            binary.display(),
            model.display(),
            mmproj.display()
        ),
    );
    let started = std::time::Instant::now();
    match llama::LlamaServer::start(&binary, model, mmproj, cuda_dir.as_deref()) {
        Ok(server) => {
            if cuda_dir.is_some() && !server.uses_cuda() {
                log_event(app, "warn", "CUDA 加速组件加载失败，已回退到 CPU 推理。");
            }
            log_event(
                app,
                "info",
                format!(
                    "llama-server 已就绪（{}，耗时 {:.1} 秒）",
                    if server.uses_cuda() { "CUDA" } else { "CPU" },
                    started.elapsed().as_secs_f64()
                ),
            );
            let server = Arc::new(server);
            *guard = Some((
                model.to_path_buf(),
                mmproj.to_path_buf(),
                server.clone(),
            ));
            drop(guard);
            set_status_if_current(app, state, generation, "resident");
            Ok(server)
        }
        Err(message) => {
            log_event(app, "error", format!("llama-server 启动失败：{message}"));
            drop(guard);
            set_status_if_current(app, state, generation, &format!("error:{message}"));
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
        log_event(app, "debug", "尚未配置 GGUF 模型，跳过预加载。");
        set_model_status(app, "unconfigured");
        return;
    };
    log_event(
        app,
        "info",
        format!(
            "开始预加载 GGUF 模型：{}（mmproj：{}）",
            source.model.display(),
            source.mmproj.display()
        ),
    );
    set_model_status(app, "loading");
    let app_handle = app.clone();
    std::thread::spawn(move || {
        let state = app_handle.state::<AppState>();
        let result = load_llama(
            &state,
            &app_handle,
            &source.model,
            &source.mmproj,
            Some(generation),
        )
        .map(|_| ());
        // A newer warmup (model changed meanwhile) owns the status.
        if state.warmup_generation.load(Ordering::SeqCst) != generation {
            return;
        }
        match result {
            Ok(()) => {
                log_event(&app_handle, "info", "模型预加载完成。");
                set_model_status(&app_handle, "resident")
            }
            Err(message) => {
                log_event(&app_handle, "error", format!("模型预加载失败：{message}"));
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

fn write_subtitle_text(
    path: &Path,
    content: &str,
    overwrite: bool,
) -> Result<PathBuf, String> {
    let output = if overwrite {
        path.to_path_buf()
    } else {
        unique_output(path)
    };
    // UTF-8 BOM so Windows players detect the encoding.
    let bytes = [vec![0xEF, 0xBB, 0xBF], content.as_bytes().to_vec()].concat();
    let ext = output
        .extension()
        .map(|e| e.to_string_lossy().into_owned())
        .unwrap_or_else(|| "sub".to_string());
    let tmp = output.with_extension(format!("{ext}.tmp"));
    std::fs::write(&tmp, bytes).map_err(|e| format!("写入字幕失败：{e}"))?;
    if let Err(e) = std::fs::rename(&tmp, &output) {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("写入字幕失败：{e}"));
    }
    Ok(output)
}

fn write_subtitle(
    path: &Path,
    cues: &[subtitle::Cue],
    format: &str,
    overwrite: bool,
) -> Result<PathBuf, String> {
    let content = subtitle::render(cues, format);
    write_subtitle_text(path, &content, overwrite)
}

/// Prefix each cue with its speaker label (e.g. `[说话人 1]`) when present.
fn label_cues(cues: &mut [subtitle::Cue], speakers: &[Option<String>]) {
    for (i, cue) in cues.iter_mut().enumerate() {
        if let Some(Some(label)) = speakers.get(i) {
            cue.text = format!("[{label}] {}", cue.text);
        }
    }
}

fn build_diarizer(
    app: &AppHandle,
    recognition: &RecognitionSettings,
) -> Result<Option<diarize::Diarizer>, String> {
    if recognition.diarization {
        diarizer_for(app)
            .map(Some)
            .ok_or_else(|| "未安装角色分离组件，请在设置「识别模型」页的「可选组件」中下载安装。".to_string())
    } else {
        Ok(None)
    }
}

fn apply_translation_overrides(
    translation: &mut TranslationSettings,
    target_language: Option<&str>,
    output_mode: Option<&str>,
    translation_model: Option<&str>,
) {
    if let Some(target) = target_language.filter(|t| !t.trim().is_empty()) {
        translation.target_code = subtitle::language_code(target);
        translation.target_language = target.to_string();
    }
    if let Some(mode) = output_mode.filter(|m| *m == "bilingual" || *m == "translated") {
        translation.output_mode = mode.to_string();
    }
    if let Some(model) = translation_model.map(str::trim).filter(|m| !m.is_empty()) {
        translation.model = model.to_string();
    }
}

#[tauri::command]
fn start_transcription(
    app: AppHandle,
    state: State<'_, AppState>,
    job_id: String,
    files: Vec<String>,
    language: String,
    format: String,
    overwrite: bool,
    audio_tracks: Option<std::collections::HashMap<String, usize>>,
) -> Result<(), String> {
    let data_dir = app_data_dir(&app)?;
    let Some(model_source) = config::configured_model(&data_dir) else {
        return Err("还没有可用的识别模型，请先在设置里下载并选择模型文件夹。".to_string());
    };
    let Some(ffmpeg) = ffmpeg_path(&app) else {
        return Err("安装包里缺少 ffmpeg，请重新安装应用。".to_string());
    };
    let app_config = config::load_config(&data_dir);
    let recognition = app_config.recognition.clone();
    let glossary = app_config.translation.glossary.clone();
    let diarizer = build_diarizer(&app, &recognition)?;
    let cancel = register_job(&state, &job_id)?;
    log_event(
        &app,
        "info",
        format!(
            "开始识别任务 [{job_id}]：{} 个文件（语言={}，格式={}）",
            files.len(),
            language,
            format
        ),
    );
    let job_id_event = job_id.clone();
    let job_kind_event = "transcribe".to_string();
    let app_handle = app.clone();
    std::thread::spawn(move || {
        let state = app_handle.state::<AppState>();
        let _job = JobGuard {
            app: app_handle.clone(),
            job_id: job_id_event.clone(),
        };
        let emit = |mut payload: serde_json::Value| {
            if let Some(obj) = payload.as_object_mut() {
                obj.insert(
                    "job_kind".to_string(),
                    serde_json::Value::String(job_kind_event.clone()),
                );
                obj.insert(
                    "job_id".to_string(),
                    serde_json::Value::String(job_id_event.clone()),
                );
            }
            let _ = app_handle.emit("transcription-event", payload);
        };
        let server = match load_llama(
            &state,
            &app_handle,
            &model_source.model,
            &model_source.mmproj,
            None,
        ) {
            Ok(server) => server,
            Err(message) => {
                for file in &files {
                    emit(serde_json::json!({
                        "type": "file_error", "file": file, "message": message,
                    }));
                }
                emit(serde_json::json!({
                    "type": "done", "succeeded": 0, "failed": files.len(),
                }));
                return;
            }
        };
        let transcribe_segment: SegmentFn = Arc::new(move |samples, language| {
            server.transcribe_segment(samples, language)
        });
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
            let job_id_progress = job_id_event.clone();
            let job_kind_progress = job_kind_event.clone();
            let (noise_db, min_silence) = recognition.silence_params();
            let params = pipeline::TranscribeParams {
                language: language_opt.map(|l| l.to_string()),
                audio_track: audio_tracks
                    .as_ref()
                    .and_then(|map| map.get(file).copied())
                    .unwrap_or(0),
                silence_noise_db: noise_db,
                silence_min_secs: min_silence,
                diarizer: diarizer.clone(),
                diarization_speakers: recognition.diarization_speakers.min(6),
                segment_parallelism: llama::PARALLEL_SLOTS,
            };
            let outcome = pipeline::transcribe_file(
                &ffmpeg,
                transcribe_segment.as_ref(),
                &media,
                &params,
                &cancel,
                move |percent, message| {
                    let _ = app_for_progress.emit(
                        "transcription-event",
                        serde_json::json!({
                            "type": "progress",
                            "job_kind": job_kind_progress,
                            "job_id": job_id_progress,
                            "file": file_for_progress,
                            "percent": percent,
                            "message": message,
                        }),
                    );
                },
            );
            match outcome {
                Ok(mut outcome) if !outcome.cues.is_empty() => {
                    if !glossary.trim().is_empty() {
                        for cue in &mut outcome.cues {
                            cue.text = translate::apply_glossary_to_text(
                                &cue.text,
                                &glossary,
                            );
                        }
                    }
                    let mut cues = outcome.cues.clone();
                    label_cues(&mut cues, &outcome.speakers);
                    let parent = recognition.output_dir_for(&media);
                    let _ = std::fs::create_dir_all(&parent);
                    let stem = media.file_stem().unwrap_or_default().to_string_lossy();
                    let main_output = parent.join(format!("{stem}.{format}"));
                    match write_subtitle(&main_output, &cues, &format, overwrite) {
                        Ok(output) => {
                            succeeded += 1;
                            emit(serde_json::json!({
                                "type": "file_done",
                                "file": file,
                                "output": output.to_string_lossy(),
                                "cues": cues.len(),
                                "detected_language": outcome.detected_language,
                                "translated": false,
                                "target_language": "",
                                "output_mode": "",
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
    });
    Ok(())
}

/// Stage 1 of "视频生成翻译字幕": recognise the video, write the original
/// subtitle beside it, and keep the raw cues in memory for stage 2.
#[tauri::command]
fn start_f2_recognize(
    app: AppHandle,
    state: State<'_, AppState>,
    job_id: String,
    file: String,
    language: String,
    format: String,
    overwrite: bool,
    audio_track: Option<usize>,
    target_language: Option<String>,
    output_mode: Option<String>,
    translation_model: Option<String>,
) -> Result<(), String> {
    // Carried in the frontend job snapshot so stage 2 uses the settings
    // from when the item was queued.
    let _ = (output_mode, translation_model);
    let data_dir = app_data_dir(&app)?;
    let Some(model_source) = config::configured_model(&data_dir) else {
        return Err("还没有可用的识别模型，请先在设置里下载并选择模型文件夹。".to_string());
    };
    let Some(ffmpeg) = ffmpeg_path(&app) else {
        return Err("安装包里缺少 ffmpeg，请重新安装应用。".to_string());
    };
    let app_config = config::load_config(&data_dir);
    let recognition = app_config.recognition.clone();
    let glossary = app_config.translation.glossary.clone();
    if config::load_api_key(&app_config.translation.provider).is_none() {
        return Err(
            "还没填写翻译服务的 API Key，请先在设置「翻译」页填写并保存。".to_string(),
        );
    }
    let diarizer = build_diarizer(&app, &recognition)?;
    let cancel = register_job(&state, &job_id)?;
    log_event(
        &app,
        "info",
        format!(
            "开始 f2 识别阶段 [{job_id}]：{}（格式={}，目标语言={}）",
            file,
            format,
            target_language.as_deref().unwrap_or("-")
        ),
    );
    let job_id_event = job_id.clone();
    let app_handle = app.clone();
    std::thread::spawn(move || {
        let state = app_handle.state::<AppState>();
        let _job = JobGuard {
            app: app_handle.clone(),
            job_id: job_id_event.clone(),
        };
        let emit = |mut payload: serde_json::Value| {
            if let Some(obj) = payload.as_object_mut() {
                obj.insert(
                    "job_kind".to_string(),
                    serde_json::Value::String("f2_recognize".to_string()),
                );
                obj.insert(
                    "job_id".to_string(),
                    serde_json::Value::String(job_id_event.clone()),
                );
            }
            let _ = app_handle.emit("transcription-event", payload);
        };
        let server = match load_llama(
            &state,
            &app_handle,
            &model_source.model,
            &model_source.mmproj,
            None,
        ) {
            Ok(server) => server,
            Err(message) => {
                emit(serde_json::json!({
                    "type": "file_error", "file": &file, "message": message,
                }));
                emit(serde_json::json!({
                    "type": "done", "succeeded": 0, "failed": 1,
                }));
                return;
            }
        };
        let transcribe_segment: SegmentFn = Arc::new(move |samples, language| {
            server.transcribe_segment(samples, language)
        });
        let language_opt = if language.is_empty() || language == "auto" {
            None
        } else {
            Some(language.as_str())
        };
        let media = PathBuf::from(&file);
        let app_for_progress = app_handle.clone();
        let file_for_progress = file.clone();
        let job_id_progress = job_id_event.clone();
        let (noise_db, min_silence) = recognition.silence_params();
        let params = pipeline::TranscribeParams {
            language: language_opt.map(|l| l.to_string()),
            audio_track: audio_track.unwrap_or(0),
            silence_noise_db: noise_db,
            silence_min_secs: min_silence,
            diarizer,
            diarization_speakers: recognition.diarization_speakers.min(6),
            segment_parallelism: llama::PARALLEL_SLOTS,
        };
        let outcome = pipeline::transcribe_file(
            &ffmpeg,
            transcribe_segment.as_ref(),
            &media,
            &params,
            &cancel,
            move |percent, message| {
                let _ = app_for_progress.emit(
                    "transcription-event",
                    serde_json::json!({
                        "type": "progress",
                        "job_kind": "f2_recognize",
                        "job_id": job_id_progress,
                        "file": file_for_progress,
                        "percent": percent,
                        "message": message,
                    }),
                );
            },
        );
        match outcome {
            Ok(mut outcome) if !outcome.cues.is_empty() => {
                if cancel.load(Ordering::SeqCst) {
                    emit(serde_json::json!({ "type": "cancelled" }));
                    emit(serde_json::json!({
                        "type": "done", "succeeded": 0, "failed": 0,
                    }));
                    return;
                }
                if !glossary.trim().is_empty() {
                    for cue in &mut outcome.cues {
                        cue.text =
                            translate::apply_glossary_to_text(&cue.text, &glossary);
                    }
                }
                let mut original_cues = outcome.cues.clone();
                label_cues(&mut original_cues, &outcome.speakers);
                let parent = recognition.output_dir_for(&media);
                let _ = std::fs::create_dir_all(&parent);
                let stem = media.file_stem().unwrap_or_default().to_string_lossy();
                let original_output = parent.join(format!("{stem}.original.{format}"));
                match write_subtitle(&original_output, &original_cues, &format, overwrite) {
                    Ok(written) => {
                        let detected_language = outcome.detected_language.clone();
                        let cue_count = original_cues.len();
                        state.f2_recognized.lock().unwrap().insert(
                            file.clone(),
                            RecognizedF2 {
                                cues: outcome.cues,
                                speakers: outcome.speakers,
                                detected_language: detected_language.clone(),
                            },
                        );
                        emit(serde_json::json!({
                            "type": "file_recognized",
                            "file": &file,
                            "original_output": written.to_string_lossy(),
                            "cues": cue_count,
                            "detected_language": detected_language,
                        }));
                        emit(serde_json::json!({
                            "type": "done", "succeeded": 1, "failed": 0,
                        }));
                    }
                    Err(message) => {
                        emit(serde_json::json!({
                            "type": "file_error", "file": &file,
                            "message": message,
                        }));
                        emit(serde_json::json!({
                            "type": "done", "succeeded": 0, "failed": 1,
                        }));
                    }
                }
            }
            Ok(_) => {
                emit(serde_json::json!({
                    "type": "file_error", "file": &file,
                    "message": "没有识别到语音内容，未生成字幕。",
                }));
                emit(serde_json::json!({
                    "type": "done", "succeeded": 0, "failed": 1,
                }));
            }
            Err(message) if message == "已取消" => {
                emit(serde_json::json!({ "type": "cancelled" }));
                emit(serde_json::json!({
                    "type": "done", "succeeded": 0, "failed": 0,
                }));
            }
            Err(message) => {
                emit(serde_json::json!({
                    "type": "file_error", "file": &file, "message": message,
                }));
                emit(serde_json::json!({
                    "type": "done", "succeeded": 0, "failed": 1,
                }));
            }
        }
    });
    Ok(())
}

fn checkpoint_file(app: &AppHandle, file: &str) -> Option<PathBuf> {
    use std::hash::{Hash, Hasher};
    let data_dir = app_data_dir(app).ok()?;
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    file.hash(&mut hasher);
    Some(
        data_dir
            .join("checkpoints")
            .join(format!("{:016x}.json", hasher.finish())),
    )
}

fn take_translate_checkpoint(
    app: &AppHandle,
    state: &AppState,
    file: &str,
) -> translate::TranslationCheckpoint {
    if let Some(checkpoint) = state.translate_checkpoints.lock().unwrap().remove(file) {
        return checkpoint;
    }
    checkpoint_file(app, file)
        .and_then(|path| std::fs::read(&path).ok())
        .and_then(|bytes| serde_json::from_slice(&bytes).ok())
        .unwrap_or_default()
}

fn save_translate_checkpoint(
    app: &AppHandle,
    state: &AppState,
    file: &str,
    checkpoint: translate::TranslationCheckpoint,
) {
    if checkpoint.completed_cues() > 0 {
        if let Some(path) = checkpoint_file(app, file) {
            if let Some(parent) = path.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            if let Ok(bytes) = serde_json::to_vec(&checkpoint) {
                let _ = std::fs::write(&path, bytes);
            }
        }
        state
            .translate_checkpoints
            .lock()
            .unwrap()
            .insert(file.to_string(), checkpoint);
    }
}

fn clear_translate_checkpoint(app: &AppHandle, state: &AppState, file: &str) {
    state.translate_checkpoints.lock().unwrap().remove(file);
    if let Some(path) = checkpoint_file(app, file) {
        let _ = std::fs::remove_file(path);
    }
}

/// Stage 2 of "视频生成翻译字幕": translate the recognised cues and write
/// the final bilingual/translated subtitle as the same-name main file.
#[tauri::command]
fn start_f2_translate(
    app: AppHandle,
    state: State<'_, AppState>,
    job_id: String,
    file: String,
    format: String,
    overwrite: bool,
    target_language: String,
    output_mode: String,
    translation_model: Option<String>,
) -> Result<(), String> {
    let data_dir = app_data_dir(&app)?;
    let app_config = config::load_config(&data_dir);
    let recognition = app_config.recognition.clone();
    let mut translation = app_config.translation;
    translation.enabled = true;
    apply_translation_overrides(
        &mut translation,
        Some(&target_language),
        Some(&output_mode),
        translation_model.as_deref(),
    );
    let Some(api_key) = config::load_api_key(&translation.provider) else {
        return Err(
            "还没填写翻译服务的 API Key，请先在设置「翻译」页填写并保存。".to_string(),
        );
    };
    let cancel = register_job(&state, &job_id)?;
    log_event(
        &app,
        "info",
        format!(
            "开始 f2 翻译阶段 [{job_id}]：{}（目标={}，输出={}，模型={}，服务={}）",
            file,
            translation.target_language,
            translation.output_mode,
            translation.model,
            translation.provider
        ),
    );
    let job_id_event = job_id.clone();
    let app_handle = app.clone();
    std::thread::spawn(move || {
        let state = app_handle.state::<AppState>();
        let _job = JobGuard {
            app: app_handle.clone(),
            job_id: job_id_event.clone(),
        };
        let emit = |mut payload: serde_json::Value| {
            if let Some(obj) = payload.as_object_mut() {
                obj.insert(
                    "job_kind".to_string(),
                    serde_json::Value::String("f2_translate".to_string()),
                );
                obj.insert(
                    "job_id".to_string(),
                    serde_json::Value::String(job_id_event.clone()),
                );
            }
            let _ = app_handle.emit("transcription-event", payload);
        };
        let Some(recognized) = state.f2_recognized.lock().unwrap().get(&file).cloned() else {
            emit(serde_json::json!({
                "type": "file_error", "file": &file,
                "code": "recognition_lost",
                "message": "识别结果已失效，请重试。",
            }));
            emit(serde_json::json!({
                "type": "done", "succeeded": 0, "failed": 1,
            }));
            return;
        };
        let RecognizedF2 {
            cues,
            speakers,
            detected_language,
        } = recognized;
        let mut checkpoint = take_translate_checkpoint(&app_handle, &state, &file);
        let app_for_progress = app_handle.clone();
        let file_for_progress = file.clone();
        let job_id_progress = job_id_event.clone();
        let target = translation.target_language.clone();
        let translated = translate::translate_cues(
            &translation,
            &api_key,
            &cues,
            &cancel,
            &mut checkpoint,
            move |done, total| {
                let percent = 2 + (97 * done / total.max(1)) as u32;
                let _ = app_for_progress.emit(
                    "transcription-event",
                    serde_json::json!({
                        "type": "progress",
                        "job_kind": "f2_translate",
                        "job_id": job_id_progress,
                        "file": file_for_progress,
                        "percent": percent,
                        "message": format!("翻译成{target}中：{done}/{total} 条"),
                    }),
                );
            },
        );
        let input = PathBuf::from(&file);
        let parent = recognition.output_dir_for(&input);
        let _ = std::fs::create_dir_all(&parent);
        let stem = input.file_stem().unwrap_or_default().to_string_lossy();
        let main_output = parent.join(format!("{stem}.{format}"));
        match translated {
            Ok(lines) => {
                let mut final_cues = translate::merge_cues(
                    &cues,
                    &lines,
                    &translation.output_mode,
                    &translation.bilingual_order,
                );
                label_cues(&mut final_cues, &speakers);
                match write_subtitle(&main_output, &final_cues, &format, overwrite) {
                    Ok(output) => {
                        state.f2_recognized.lock().unwrap().remove(&file);
                        clear_translate_checkpoint(&app_handle, &state, &file);
                        emit(serde_json::json!({
                            "type": "file_done",
                            "file": &file,
                            "output": output.to_string_lossy(),
                            "cues": final_cues.len(),
                            "detected_language": detected_language,
                            "translated": true,
                            "target_language": translation.target_language,
                            "output_mode": translation.output_mode,
                        }));
                        emit(serde_json::json!({
                            "type": "done", "succeeded": 1, "failed": 0,
                        }));
                    }
                    Err(message) => {
                        save_translate_checkpoint(&app_handle, &state, &file, checkpoint);
                        emit(serde_json::json!({
                            "type": "file_error", "file": &file,
                            "message": message,
                        }));
                        emit(serde_json::json!({
                            "type": "done", "succeeded": 0, "failed": 1,
                        }));
                    }
                }
            }
            Err(message) if message == "已取消" => {
                save_translate_checkpoint(&app_handle, &state, &file, checkpoint);
                emit(serde_json::json!({ "type": "cancelled" }));
                emit(serde_json::json!({
                    "type": "done", "succeeded": 0, "failed": 0,
                }));
            }
            Err(message) => {
                let done_cues = checkpoint.completed_cues();
                let note = if done_cues > 0 {
                    format!("（已完成 {done_cues}/{} 条，重试将从断点继续）", cues.len())
                } else {
                    String::new()
                };
                save_translate_checkpoint(&app_handle, &state, &file, checkpoint);
                let mut original_cues = cues.clone();
                label_cues(&mut original_cues, &speakers);
                let _ = write_subtitle(&main_output, &original_cues, &format, overwrite);
                emit(serde_json::json!({
                    "type": "file_error",
                    "file": &file,
                    "message": format!("翻译失败{note}，已先生成原文字幕：{message}"),
                }));
                emit(serde_json::json!({
                    "type": "done", "succeeded": 0, "failed": 1,
                }));
            }
        }
    });
    Ok(())
}

#[tauri::command]
fn discard_f2_recognition(app: AppHandle, state: State<'_, AppState>, file: String) {
    state.f2_recognized.lock().unwrap().remove(&file);
    clear_translate_checkpoint(&app, &state, &file);
}

#[tauri::command]
fn discard_translation_checkpoint(app: AppHandle, state: State<'_, AppState>, file: String) {
    clear_translate_checkpoint(&app, &state, &file);
}

/// Translate existing subtitle files (.srt / .vtt / .ass).
/// Output sits beside the input: movie.en.srt -> movie.en.zh.srt.
#[tauri::command]
fn start_subtitle_translation(
    app: AppHandle,
    state: State<'_, AppState>,
    job_id: String,
    files: Vec<String>,
    target_language: String,
    output_mode: String,
    overwrite: bool,
    translation_model: Option<String>,
) -> Result<(), String> {
    let data_dir = app_data_dir(&app)?;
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
    if let Some(model) = translation_model
        .as_deref()
        .map(str::trim)
        .filter(|m| !m.is_empty())
    {
        translation.model = model.to_string();
    }
    let Some(api_key) = config::load_api_key(&translation.provider) else {
        return Err(
            "还没填写翻译服务的 API Key，请先在设置「翻译」页填写并保存。"
                .to_string(),
        );
    };

    let cancel = register_job(&state, &job_id)?;
    log_event(
        &app,
        "info",
        format!(
            "开始字幕翻译任务 [{job_id}]：{} 个文件（目标={}，输出={}，模型={}，服务={}）",
            files.len(),
            translation.target_language,
            translation.output_mode,
            translation.model,
            translation.provider
        ),
    );
    let job_id_event = job_id.clone();
    let app_handle = app.clone();
    std::thread::spawn(move || {
        let state = app_handle.state::<AppState>();
        let _job = JobGuard {
            app: app_handle.clone(),
            job_id: job_id_event.clone(),
        };
        let emit = |mut payload: serde_json::Value| {
            if let Some(obj) = payload.as_object_mut() {
                obj.insert(
                    "job_kind".to_string(),
                    serde_json::Value::String("subtitle_translation".to_string()),
                );
                obj.insert(
                    "job_id".to_string(),
                    serde_json::Value::String(job_id_event.clone()),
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
                Ok(bytes) => subtitle::decode_text(&bytes),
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
            let mut checkpoint = take_translate_checkpoint(&app_handle, &state, file);
            let app_for_progress = app_handle.clone();
            let file_for_progress = file.clone();
            let job_id_progress = job_id_event.clone();
            let target = translation.target_language.clone();
            let translated = translate::translate_cues(
                &translation,
                &api_key,
                &cues,
                &cancel,
                &mut checkpoint,
                move |done, total| {
                    let percent = 5 + (94 * done / total.max(1)) as u32;
                    let _ = app_for_progress.emit(
                        "transcription-event",
                        serde_json::json!({
                            "type": "progress",
                            "job_kind": "subtitle_translation",
                            "job_id": job_id_progress,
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
                    let written = if ext == "ass" {
                        let rewritten = subtitle::rewrite_ass_dialogues(
                            &content, &final_cues, false,
                        )
                        .unwrap_or_else(|| subtitle::render(&final_cues, "ass"));
                        write_subtitle_text(&output, &rewritten, overwrite)
                    } else {
                        write_subtitle(&output, &final_cues, &ext, overwrite)
                    };
                    match written {
                        Ok(written) => {
                            succeeded += 1;
                            clear_translate_checkpoint(&app_handle, &state, file);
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
                            save_translate_checkpoint(&app_handle, &state, file, checkpoint);
                            failed += 1;
                            emit(serde_json::json!({
                                "type": "file_error", "file": file,
                                "message": message,
                            }));
                        }
                    }
                }
                Err(message) if message == "已取消" => {
                    save_translate_checkpoint(&app_handle, &state, file, checkpoint);
                    cancelled = true;
                    break;
                }
                Err(message) => {
                    let done_cues = checkpoint.completed_cues();
                    let note = if done_cues > 0 {
                        format!("（已完成 {done_cues}/{} 条，重试将从断点继续）", cues.len())
                    } else {
                        String::new()
                    };
                    save_translate_checkpoint(&app_handle, &state, file, checkpoint);
                    failed += 1;
                    emit(serde_json::json!({
                        "type": "file_error", "file": file,
                        "message": format!("翻译失败{note}：{message}"),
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
    job_id: String,
    video: String,
    subtitle: String,
    feature: String,
    burn_preset: Option<String>,
    font_size: Option<u32>,
    font_color: Option<String>,
) -> Result<(), String> {
    let Some(ffmpeg) = ffmpeg_path(&app) else {
        return Err("安装包里缺少 ffmpeg，请重新安装应用。".to_string());
    };
    let recognition = app_data_dir(&app)
        .map(|dir| config::load_config(&dir).recognition)
        .unwrap_or_default();
    let cancel = register_job(&state, &job_id)?;
    let job_id_event = job_id.clone();
    let app_handle = app.clone();
    std::thread::spawn(move || {
        let _job = JobGuard {
            app: app_handle.clone(),
            job_id: job_id_event.clone(),
        };
        let emit = |mut payload: serde_json::Value| {
            if let Some(obj) = payload.as_object_mut() {
                obj.insert(
                    "job_id".to_string(),
                    serde_json::Value::String(job_id_event.clone()),
                );
            }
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
        let job_id_for_progress = job_id_event.clone();
        let style = pipeline::BurnStyle::resolve(
            burn_preset.as_deref(),
            font_size,
            font_color.as_deref(),
        );
        log_event(
            &app_handle,
            "info",
            format!(
                "开始压字幕：{} + {} → {}（预设={:?}，字号={:?}，颜色={:?}）",
                video,
                subtitle,
                output.display(),
                style.preset,
                style.font_size,
                style.font_color
            ),
        );
        let result = pipeline::burn_in_subtitles(
            &ffmpeg,
            &video_path,
            Path::new(&subtitle),
            &output,
            &style,
            &cancel,
            move |percent, message| {
                let _ = app_for_progress.emit(
                    "transcription-event",
                    serde_json::json!({
                        "type": "progress",
                        "job_kind": "burn_in",
                        "job_id": job_id_for_progress,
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
    });
    Ok(())
}

pub fn run() {
    if !ensure_single_instance() {
        return;
    }
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_notification::init())
        .manage(AppState::default())
        .setup(|app| {
            // A forced exit during a model download leaves the staging folder
            // behind; clear it on startup (there is no download yet).
            if let Ok(dir) = install_dir() {
                model_download::cleanup_staging(&dir);
            }
            // Keep the model resident from startup until exit.
            warm_up_model(app.handle());
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            get_setup_state,
            pick_model_folder,
            download_model,
            get_translation_settings,
            save_translation_settings,
            clear_api_key,
            get_recognition_settings,
            save_recognition_settings,
            get_ui_settings,
            save_ui_settings,
            list_translation_models,
            pick_folder,
            expand_paths,
            probe_audio_tracks,
            list_burn_subtitles,
            read_subtitle_file,
            save_subtitle_file,
            test_translation,
            pick_media_files,
            pick_subtitle_files,
            get_gpu_info,
            close_main_window,
            set_window_title,
            notify_done,
            set_keep_awake,
            release_model,
            install_component_download,
            install_component_local,
            export_diagnostics,
            discard_translation_checkpoint,
            open_folder,
            open_url,
            write_log,
            get_log_history,
            open_log_folder,
            cancel_job,
            cancel_all_jobs,
            start_transcription,
            start_f2_recognize,
            start_f2_translate,
            discard_f2_recognition,
            start_subtitle_translation,
            start_burn_in,
        ])
        .build(tauri::generate_context!())
        .expect("error while building tauri application");
    app.run(|app_handle, event| {
        if let tauri::RunEvent::Exit = event {
            // Stop the resident llama.cpp server so it does not outlive the
            // app and keep holding VRAM.
            if let Ok(mut guard) = app_handle.state::<AppState>().llama.try_lock() {
                drop(guard.take());
            }
            llama::kill_resident_server();
        }
    });
}

#[cfg(test)]
mod encoding_tests {
    use super::*;

    #[test]
    fn decodes_utf8_bom_utf16_and_gbk() {
        assert_eq!(subtitle::decode_text("\u{feff}你好".as_bytes()), "你好");
        let mut le = vec![0xFF, 0xFE];
        for unit in "你好".encode_utf16() {
            le.extend_from_slice(&unit.to_le_bytes());
        }
        assert_eq!(subtitle::decode_text(&le), "你好");
        let mut be = vec![0xFE, 0xFF];
        for unit in "你好".encode_utf16() {
            be.extend_from_slice(&unit.to_be_bytes());
        }
        assert_eq!(subtitle::decode_text(&be), "你好");
        #[cfg(windows)]
        assert_eq!(subtitle::decode_text(&[0xC4, 0xE3, 0xBA, 0xC3]), "你好");
    }
}

#[cfg(test)]
mod logging_tests {
    use super::*;

    #[test]
    fn utc_timestamp_formats_known_epochs() {
        assert_eq!(utc_timestamp_at(0), "1970-01-01T00:00:00Z");
        assert_eq!(utc_timestamp_at(1_700_000_000), "2023-11-14T22:13:20Z");
    }
}

#[cfg(test)]
mod download_url_tests {
    #[test]
    fn download_url_validation() {
        assert!(super::is_allowed_download_url(
            "https://huggingface.co/ggml-org/Qwen3-ASR-1.7B-GGUF"
        ));
        assert!(super::is_allowed_download_url(
            "https://modelscope.cn/models/Qwen/Qwen3-ASR-1.7B"
        ));
        assert!(super::is_allowed_download_url(
            "https://www.modelscope.cn/models/ggml-org/Qwen3-ASR-1.7B-GGUF"
        ));
        assert!(super::is_allowed_download_url(
            "https://www.nvidia.com/en-us/drivers/"
        ));
        assert!(super::is_allowed_download_url(
            "https://github.com/chenheliar/qwen3-asr-subtitle/releases/latest"
        ));
        assert!(!super::is_allowed_download_url(
            "https://github.com/other/repo/releases/latest"
        ));
        assert!(!super::is_allowed_download_url("http://huggingface.co/x"));
        assert!(!super::is_allowed_download_url("https://evil.example/x"));
        assert!(!super::is_allowed_download_url(
            "https://huggingface.co/x\" & calc"
        ));
    }
}
