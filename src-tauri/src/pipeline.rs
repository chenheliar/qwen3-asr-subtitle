//! Audio pipeline, all in Rust:
//! bundled ffmpeg extracts the audio track, silence detection splits it
//! into utterance-sized segments, and each segment is transcribed by the
//! pure-Rust Qwen3-ASR engine (candle, CUDA on Windows).

use crate::diarize::{assign_speaker_labels, Diarizer};
use crate::subtitle::{segment_to_cues, Cue};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

pub const SAMPLE_RATE: u32 = 16_000;
// Longer segments mean fewer llama-server requests (lower fixed overhead)
// while still staying well inside one parallel slot's context window.
const MAX_SEGMENT_SECS: f64 = 20.0;
const MIN_SEGMENT_SECS: f64 = 0.35;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Segment {
    pub start: f64,
    pub end: f64,
}

fn quiet_command(program: &Path) -> Command {
    let mut cmd = Command::new(program);
    cmd.stdin(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd
}

/// Locate the ffmpeg binary bundled with the installer. Tauri places
/// `externalBin` sidecars next to the app executable; in development the
/// binary lives in `src-tauri/binaries/`.
pub fn find_ffmpeg(exe_dir: Option<&Path>, resource_dir: Option<&Path>) -> Option<PathBuf> {
    let names = ["ffmpeg.exe", "ffmpeg"];
    let mut candidates: Vec<PathBuf> = Vec::new();
    for base in [exe_dir, resource_dir].into_iter().flatten() {
        for name in names {
            candidates.push(base.join(name));
            candidates.push(base.join("binaries").join(name));
        }
    }
    let dev_binaries = Path::new(env!("CARGO_MANIFEST_DIR")).join("binaries");
    for name in [
        "ffmpeg-x86_64-pc-windows-msvc.exe",
        "ffmpeg-x86_64-unknown-linux-gnu",
        "ffmpeg-aarch64-apple-darwin",
        "ffmpeg.exe",
        "ffmpeg",
    ] {
        candidates.push(dev_binaries.join(name));
    }
    for candidate in candidates {
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    // Last resort: ffmpeg on PATH.
    if let Some(paths) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&paths) {
            for name in names {
                let candidate = dir.join(name);
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
        }
    }
    None
}

/// Extract 16 kHz mono audio and run silencedetect in the same ffmpeg pass,
/// returning the detected silence intervals.
pub fn extract_audio(
    ffmpeg: &Path,
    media: &Path,
    wav_out: &Path,
    audio_track: usize,
    noise_db: f64,
    min_silence: f64,
) -> Result<Vec<(f64, f64)>, String> {
    let filter = format!("silencedetect=noise={noise_db}dB:d={min_silence}");
    let output = quiet_command(ffmpeg)
        .args(["-y", "-hide_banner", "-nostats", "-i"])
        .arg(media)
        .args([
            "-map",
            &format!("0:a:{audio_track}"),
            "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
            "-af", &filter,
        ])
        .arg(wav_out)
        .output()
        .map_err(|e| format!("无法运行 ffmpeg：{e}"))?;
    if !output.status.success() || !wav_out.is_file() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let hint = stderr
            .lines()
            .rev()
            .find(|l| !l.trim().is_empty())
            .unwrap_or("未知错误");
        return Err(format!("提取音轨失败（文件可能没有音轨）：{hint}"));
    }
    Ok(parse_silences(&String::from_utf8_lossy(&output.stderr)))
}

pub fn read_wav_samples(wav_path: &Path) -> Result<Vec<f32>, String> {
    let mut reader =
        hound::WavReader::open(wav_path).map_err(|e| format!("读取音频失败：{e}"))?;
    let spec = reader.spec();
    if spec.sample_rate != SAMPLE_RATE || spec.channels != 1 {
        return Err(format!(
            "音频格式不符合预期：{} Hz / {} 声道",
            spec.sample_rate, spec.channels
        ));
    }
    let samples: Result<Vec<f32>, _> = reader
        .samples::<i16>()
        .map(|s| s.map(|v| v as f32 / i16::MAX as f32))
        .collect();
    samples.map_err(|e| format!("解码音频失败：{e}"))
}

pub fn parse_silences(stderr: &str) -> Vec<(f64, f64)> {
    let mut silences = Vec::new();
    let mut pending_start: Option<f64> = None;
    for line in stderr.lines() {
        if let Some(idx) = line.find("silence_start:") {
            pending_start = line[idx + "silence_start:".len()..]
                .trim()
                .split_whitespace()
                .next()
                .and_then(|v| v.parse().ok());
        } else if let Some(idx) = line.find("silence_end:") {
            let end: Option<f64> = line[idx + "silence_end:".len()..]
                .trim()
                .split_whitespace()
                .next()
                .and_then(|v| v.parse().ok());
            if let (Some(start), Some(end)) = (pending_start.take(), end) {
                if end > start {
                    silences.push((start, end));
                }
            }
        }
    }
    silences
}

/// Split speech into utterance-sized segments using silence intervals,
/// merging short gaps and cutting over-long stretches at the quietest
/// nearby point so words are not sliced in half.
pub fn plan_segments(
    duration: f64,
    silences: &[(f64, f64)],
    samples: &[f32],
) -> Vec<Segment> {
    if duration <= 0.0 {
        return Vec::new();
    }
    // Invert silences into speech intervals.
    let mut speech: Vec<Segment> = Vec::new();
    let mut cursor = 0.0;
    for &(sil_start, sil_end) in silences {
        if sil_start > cursor {
            speech.push(Segment { start: cursor, end: sil_start.min(duration) });
        }
        cursor = cursor.max(sil_end);
    }
    if cursor < duration {
        speech.push(Segment { start: cursor, end: duration });
    }
    if speech.is_empty() {
        speech.push(Segment { start: 0.0, end: duration });
    }

    // Merge segments separated by a short pause (or a tiny segment with
    // its neighbour) as long as the result stays within the cap.
    let mut merged: Vec<Segment> = Vec::new();
    for seg in speech {
        if let Some(last) = merged.last_mut() {
            let gap = seg.start - last.end;
            let combined = seg.end - last.start;
            let tiny = last.end - last.start < 1.2 || seg.end - seg.start < 1.2;
            if combined <= MAX_SEGMENT_SECS && (gap < 0.7 || (tiny && gap < 2.0)) {
                last.end = seg.end;
                continue;
            }
        }
        merged.push(seg);
    }

    // Split anything still too long at the quietest point in the window.
    let mut segments: Vec<Segment> = Vec::new();
    for seg in merged {
        let mut start = seg.start;
        while seg.end - start > MAX_SEGMENT_SECS {
            let cut = quietest_point(samples, start + MAX_SEGMENT_SECS / 2.0, start + MAX_SEGMENT_SECS);
            segments.push(Segment { start, end: cut });
            start = cut;
        }
        if seg.end - start >= MIN_SEGMENT_SECS {
            segments.push(Segment { start, end: seg.end });
        }
    }
    segments
}

fn quietest_point(samples: &[f32], from: f64, to: f64) -> f64 {
    if samples.is_empty() || to <= from {
        return (from + to) / 2.0;
    }
    let window = (SAMPLE_RATE as f64 * 0.25) as usize;
    let step = (SAMPLE_RATE as f64 * 0.05) as usize;
    let start_idx = (from * SAMPLE_RATE as f64) as usize;
    let end_idx = ((to * SAMPLE_RATE as f64) as usize).min(samples.len());
    let mut best = (from + to) / 2.0;
    let mut best_energy = f64::INFINITY;
    let mut idx = start_idx;
    while idx + window <= end_idx {
        let energy: f64 = samples[idx..idx + window]
            .iter()
            .map(|s| (*s as f64) * (*s as f64))
            .sum();
        if energy < best_energy {
            best_energy = energy;
            best = (idx + window / 2) as f64 / SAMPLE_RATE as f64;
        }
        idx += step;
    }
    best
}

/// Per-job transcription options.
#[derive(Debug, Clone)]
pub struct TranscribeParams {
    pub language: Option<String>,
    /// Which audio stream to use (0 = first), for multi-track files.
    pub audio_track: usize,
    pub silence_noise_db: f64,
    pub silence_min_secs: f64,
    /// Optional speaker diarizer (bundled sherpa-onnx CLI).
    pub diarizer: Option<Diarizer>,
    /// 0 = automatic, otherwise the expected number of speakers.
    pub diarization_speakers: u32,
    /// How many speech segments may be transcribed concurrently (GPU slots).
    pub segment_parallelism: usize,
}

impl Default for TranscribeParams {
    fn default() -> Self {
        Self {
            language: None,
            audio_track: 0,
            silence_noise_db: -35.0,
            silence_min_secs: 0.35,
            diarizer: None,
            diarization_speakers: 0,
            segment_parallelism: 1,
        }
    }
}

pub struct TranscribeOutcome {
    pub cues: Vec<Cue>,
    pub detected_language: String,
    /// Speaker label per cue when diarization was enabled (empty otherwise).
    pub speakers: Vec<Option<String>>,
}

/// Transcribe one media file. `transcribe_segment(samples, language)`
/// returns (text, detected_language) for one speech segment, so both
/// the pure-Rust safetensors engine and the bundled llama.cpp GGUF
/// engine plug into the same pipeline. `on_progress(percent, message)`
/// is called as segments complete; `cancel` is checked between segments.
pub fn transcribe_file<F, T>(
    ffmpeg: &Path,
    transcribe_segment: &T,
    media: &Path,
    params: &TranscribeParams,
    cancel: &AtomicBool,
    mut on_progress: F,
) -> Result<TranscribeOutcome, String>
where
    F: FnMut(u32, String),
    T: Fn(&[f32], Option<&str>) -> Result<(String, String), String> + Sync + ?Sized,
{
    // Unique per job so concurrent transcriptions never overwrite each
    // other's temporary audio.
    static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = TEMP_SEQ.fetch_add(1, Ordering::SeqCst);
    let tmp_dir = std::env::temp_dir().join(format!(
        "qwen3-asr-subtitle-{}-{}",
        std::process::id(),
        seq
    ));
    std::fs::create_dir_all(&tmp_dir).map_err(|e| e.to_string())?;
    let wav_path = tmp_dir.join("audio.wav");
    let result = transcribe_inner(
        ffmpeg,
        transcribe_segment,
        media,
        &wav_path,
        params,
        cancel,
        &mut on_progress,
    );
    let _ = std::fs::remove_dir_all(&tmp_dir);
    result
}

fn transcribe_inner<F, T>(
    ffmpeg: &Path,
    transcribe_segment: &T,
    media: &Path,
    wav_path: &Path,
    params: &TranscribeParams,
    cancel: &AtomicBool,
    on_progress: &mut F,
) -> Result<TranscribeOutcome, String>
where
    F: FnMut(u32, String),
    T: Fn(&[f32], Option<&str>) -> Result<(String, String), String> + Sync + ?Sized,
{
    on_progress(3, "提取音轨 …".to_string());
    let silences = extract_audio(
        ffmpeg,
        media,
        wav_path,
        params.audio_track,
        params.silence_noise_db,
        params.silence_min_secs,
    )?;
    let samples = read_wav_samples(wav_path)?;
    let duration = samples.len() as f64 / SAMPLE_RATE as f64;
    if duration < 0.5 {
        return Err("音轨太短或为空，无法生成字幕。".to_string());
    }
    let segments = plan_segments(duration, &silences, &samples);
    if segments.is_empty() {
        return Err("没有检测到语音内容。".to_string());
    }

    let diar_segments = match &params.diarizer {
        Some(diarizer) => {
            on_progress(4, "正在识别说话人 …".to_string());
            Some(diarizer.diarize(wav_path, params.diarization_speakers, cancel)?)
        }
        None => None,
    };

    let mut cues: Vec<Cue> = Vec::new();
    let mut detected_language = String::new();
    let parallelism = params.segment_parallelism.max(1);
    // Pad a little so word onsets are not clipped.
    let pad = 0.15;
    for (chunk_index, chunk) in segments.chunks(parallelism).enumerate() {
        if cancel.load(Ordering::SeqCst) {
            return Err("已取消".to_string());
        }
        let first_index = chunk_index * parallelism;
        let last_index = first_index + chunk.len();
        on_progress(
            5 + (90 * first_index / segments.len()) as u32,
            format!(
                "识别中：第 {}-{} / {} 段（{:.1}–{:.1} 分钟）",
                first_index + 1,
                last_index,
                segments.len(),
                chunk.first().map(|s| s.start).unwrap_or(0.0) / 60.0,
                chunk.last().map(|s| s.end).unwrap_or(0.0) / 60.0
            ),
        );
        let results: Vec<Result<(Vec<Cue>, String), String>> = std::thread::scope(|scope| {
            let handles: Vec<_> = chunk
                .iter()
                .map(|segment| {
                    let segment = *segment;
                    let from =
                        ((segment.start - pad).max(0.0) * SAMPLE_RATE as f64) as usize;
                    let to =
                        (((segment.end + pad).min(duration)) * SAMPLE_RATE as f64) as usize;
                    let slice = &samples[from.min(samples.len())..to.min(samples.len())];
                    scope.spawn(move || -> Result<(Vec<Cue>, String), String> {
                        if cancel.load(Ordering::SeqCst) {
                            return Err("已取消".to_string());
                        }
                        if slice.is_empty() {
                            return Ok((Vec::new(), String::new()));
                        }
                        let (text, segment_language) =
                            transcribe_segment(slice, params.language.as_deref())?;
                        Ok((
                            segment_to_cues(segment.start, segment.end, &text),
                            segment_language,
                        ))
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| match handle.join() {
                    Ok(result) => result,
                    Err(_) => Err("识别线程异常退出".to_string()),
                })
                .collect()
        });
        for result in results {
            let (segment_cues, segment_language) = result?;
            if detected_language.is_empty() {
                detected_language = segment_language;
            }
            cues.extend(segment_cues);
        }
        on_progress(
            5 + (90 * last_index / segments.len()) as u32,
            format!("识别中：已完成 {last_index}/{} 段", segments.len()),
        );
    }
    on_progress(98, "整理字幕 …".to_string());
    cues.sort_by(|a, b| a.start.partial_cmp(&b.start).unwrap());
    let speakers = match &diar_segments {
        Some(diar_segments) => assign_speaker_labels(&cues, diar_segments),
        None => Vec::new(),
    };
    Ok(TranscribeOutcome {
        cues,
        detected_language,
        speakers,
    })
}

/// One audio stream of a media file.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct AudioTrack {
    /// Index among audio streams (for `-map 0:a:N`).
    pub index: usize,
    pub codec: String,
    pub language: Option<String>,
    pub label: String,
}

/// Probe audio streams via `ffmpeg -i` stderr.
pub fn probe_audio_tracks(ffmpeg: &Path, media: &Path) -> Vec<AudioTrack> {
    let output = quiet_command(ffmpeg).arg("-i").arg(media).output();
    match output {
        Ok(output) => parse_audio_tracks(&String::from_utf8_lossy(&output.stderr)),
        Err(_) => Vec::new(),
    }
}

/// Parse lines like:
/// `Stream #0:1(jpn): Audio: aac (LC), 48000 Hz, stereo`
/// `Stream #0:2: Audio: ac3, 48000 Hz, 5.1(side)`
pub fn parse_audio_tracks(stderr: &str) -> Vec<AudioTrack> {
    let mut tracks = Vec::new();
    for line in stderr.lines() {
        let line = line.trim();
        if !line.starts_with("Stream #") || !line.contains(": Audio:") {
            continue;
        }
        let language = line
            .split_once('(')
            .and_then(|(_, rest)| rest.split_once(')'))
            .map(|(lang, _)| lang.trim().to_string())
            .filter(|lang| {
                lang.len() >= 2
                    && lang.len() <= 8
                    && lang.chars().all(|c| c.is_ascii_alphabetic() || c == '-')
            });
        let codec = line
            .split_once(": Audio:")
            .map(|(_, rest)| {
                rest.trim()
                    .split([' ', ','])
                    .next()
                    .unwrap_or("")
                    .to_string()
            })
            .unwrap_or_default();
        let index = tracks.len();
        let label = match &language {
            Some(lang) => format!("音轨 {} · {} · {}", index + 1, lang, codec),
            None => format!("音轨 {} · {}", index + 1, codec),
        };
        tracks.push(AudioTrack { index, codec, language, label });
    }
    tracks
}

/// Video height + duration (seconds) from `ffmpeg -i` stderr.
pub fn parse_media_info(stderr: &str) -> (Option<u32>, Option<f64>) {
    let mut height = None;
    let mut duration = None;
    for line in stderr.lines() {
        let line = line.trim();
        if line.starts_with("Duration:") {
            if let Some(value) = line
                .strip_prefix("Duration:")
                .and_then(|rest| rest.split(',').next())
            {
                let parts: Vec<&str> = value.trim().split(':').collect();
                if parts.len() == 3 {
                    let h: f64 = parts[0].parse().unwrap_or(0.0);
                    let m: f64 = parts[1].parse().unwrap_or(0.0);
                    let sec: f64 = parts[2].parse().unwrap_or(0.0);
                    duration = Some(h * 3600.0 + m * 60.0 + sec);
                }
            }
        }
        if line.starts_with("Stream #") && line.contains(": Video:") {
            // e.g. "..., yuv420p, 1920x1080, 25 fps, ..."
            for token in line.split([',', ' ']) {
                if let Some((w, h)) = token.split_once('x') {
                    if let (Ok(_w), Ok(h)) =
                        (w.parse::<u32>(), h.parse::<u32>())
                    {
                        if h >= 144 {
                            height = Some(h);
                        }
                    }
                }
            }
        }
    }
    (height, duration)
}

pub fn probe_media_info(ffmpeg: &Path, media: &Path) -> (Option<u32>, Option<f64>, bool) {
    let output = quiet_command(ffmpeg).arg("-i").arg(media).output();
    match output {
        Ok(output) => {
            let stderr = String::from_utf8_lossy(&output.stderr);
            let (height, duration) = parse_media_info(&stderr);
            let has_audio = !parse_audio_tracks(&stderr).is_empty();
            (height, duration, has_audio)
        }
        Err(_) => (None, None, false),
    }
}

/// Whether the given ffmpeg build lists an encoder (e.g. `libx264`).
fn has_encoder(ffmpeg: &Path, name: &str) -> bool {
    quiet_command(ffmpeg)
        .args(["-hide_banner", "-encoders"])
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).contains(name))
        .unwrap_or(false)
}

#[derive(Debug, Clone)]
pub struct BurnStyle {
    pub preset: String,
    pub font_size: u32,
    pub font_color: String,
}

impl Default for BurnStyle {
    fn default() -> Self {
        Self {
            preset: "classic".to_string(),
            font_size: 48,
            font_color: String::new(),
        }
    }
}

impl BurnStyle {
    pub fn resolve(preset: Option<&str>, font_size: Option<u32>, font_color: Option<&str>) -> Self {
        let preset = match preset {
            Some("cinema") => "cinema",
            Some("box") => "box",
            Some("invert") => "invert",
            Some("heavy") => "heavy",
            Some("neon") => "neon",
            Some("sweet") => "sweet",
            Some("minimal") => "minimal",
            Some("gold") => "gold",
            _ => "classic",
        }
        .to_string();
        let font_size = font_size.unwrap_or(48).clamp(16, 120);
        let font_color = font_color
            .and_then(parse_hex_rgb)
            .map(|(r, g, b)| format!("#{r:02X}{g:02X}{b:02X}"))
            .unwrap_or_default();
        Self {
            preset,
            font_size,
            font_color,
        }
    }
}

struct PresetSpec {
    text: &'static str,
    outline: &'static str,
    back: &'static str,
    bold: bool,
    border_style: u8,
    outline_width: f32,
    shadow: f32,
    margin_v: i32,
}

fn preset_spec(preset: &str) -> PresetSpec {
    match preset {
        "cinema" => PresetSpec {
            text: "#FFD84D",
            outline: "#111111",
            back: "#111111",
            bold: false,
            border_style: 1,
            outline_width: 3.2,
            shadow: 1.2,
            margin_v: 64,
        },
        "box" => PresetSpec {
            text: "#FFFFFF",
            outline: "#000000",
            back: "#000000",
            bold: false,
            border_style: 3,
            outline_width: 7.0,
            shadow: 0.0,
            margin_v: 64,
        },
        "invert" => PresetSpec {
            text: "#111111",
            outline: "#FFFFFF",
            back: "#FFFFFF",
            bold: true,
            border_style: 3,
            outline_width: 7.0,
            shadow: 0.0,
            margin_v: 64,
        },
        "heavy" => PresetSpec {
            text: "#FFFFFF",
            outline: "#000000",
            back: "#000000",
            bold: true,
            border_style: 1,
            outline_width: 5.0,
            shadow: 1.5,
            margin_v: 68,
        },
        "neon" => PresetSpec {
            text: "#4CE3FF",
            outline: "#053B5A",
            back: "#001F33",
            bold: false,
            border_style: 1,
            outline_width: 3.0,
            shadow: 2.0,
            margin_v: 64,
        },
        "sweet" => PresetSpec {
            text: "#FF8FC7",
            outline: "#FFFFFF",
            back: "#5A2540",
            bold: true,
            border_style: 1,
            outline_width: 3.0,
            shadow: 1.2,
            margin_v: 64,
        },
        "minimal" => PresetSpec {
            text: "#F4F4F4",
            outline: "#000000",
            back: "#000000",
            bold: false,
            border_style: 1,
            outline_width: 1.2,
            shadow: 0.6,
            margin_v: 54,
        },
        "gold" => PresetSpec {
            text: "#FFD166",
            outline: "#4A2C00",
            back: "#2A1700",
            bold: true,
            border_style: 1,
            outline_width: 3.6,
            shadow: 2.0,
            margin_v: 72,
        },
        _ => PresetSpec {
            text: "#FFFFFF",
            outline: "#000000",
            back: "#000000",
            bold: false,
            border_style: 1,
            outline_width: 3.0,
            shadow: 1.0,
            margin_v: 60,
        },
    }
}

fn parse_hex_rgb(value: &str) -> Option<(u8, u8, u8)> {
    let hex = value.trim().trim_start_matches('#');
    if hex.len() != 6 || !hex.chars().all(|c| c.is_ascii_hexdigit()) {
        return None;
    }
    let r = u8::from_str_radix(&hex[0..2], 16).ok()?;
    let g = u8::from_str_radix(&hex[2..4], 16).ok()?;
    let b = u8::from_str_radix(&hex[4..6], 16).ok()?;
    Some((r, g, b))
}

fn ass_color(hex: &str, alpha: u8) -> String {
    let (r, g, b) = parse_hex_rgb(hex).unwrap_or((255, 255, 255));
    format!("&H{alpha:02X}{b:02X}{g:02X}{r:02X}")
}

fn format_ass_time(seconds: f64) -> String {
    let centis = (seconds.max(0.0) * 100.0).round() as u64;
    let hours = centis / 360_000;
    let minutes = (centis % 360_000) / 6_000;
    let secs = (centis % 6_000) / 100;
    let cs = centis % 100;
    format!("{hours}:{minutes:02}:{secs:02}.{cs:02}")
}

fn build_burn_ass(cues: &[Cue], style: &BurnStyle) -> String {
    let spec = preset_spec(&style.preset);
    let text_hex = if style.font_color.is_empty() {
        spec.text
    } else {
        style.font_color.as_str()
    };
    let primary = ass_color(text_hex, 0x00);
    let outline = ass_color(spec.outline, 0x00);
    let back = ass_color(spec.back, 0x80);
    let bold = if spec.bold { -1 } else { 0 };
    let mut out = String::new();
    out.push_str("[Script Info]\n");
    out.push_str("ScriptType: v4.00+\nPlayResX: 1920\nPlayResY: 1080\nScaledBorderAndShadow: yes\nWrapStyle: 0\n\n");
    out.push_str("[V4+ Styles]\n");
    out.push_str("Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n");
    out.push_str(&format!(
        "Style: Default,Microsoft YaHei,{},{},&H000000FF,{},{},{},0,0,0,100,100,0,0,{},{:.1},{:.1},2,80,80,{},1\n\n",
        style.font_size,
        primary,
        outline,
        back,
        bold,
        spec.border_style,
        spec.outline_width,
        spec.shadow,
        spec.margin_v
    ));
    out.push_str("[Events]\n");
    out.push_str("Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n");
    for cue in cues {
        if cue.text.trim().is_empty() {
            continue;
        }
        let text = cue
            .text
            .replace('{', "(")
            .replace('}', ")")
            .replace("\r\n", "\\N")
            .replace('\n', "\\N");
        out.push_str(&format!(
            "Dialogue: 0,{},{},Default,,0,0,0,,{}\n",
            format_ass_time(cue.start),
            format_ass_time(cue.end),
            text
        ));
    }
    out
}

/// List subtitle files beside the video, ordered by likely intent:
/// translated files matching the preferred target language first, then
/// the exact same-name subtitle, then other language suffixes, and
/// finally translations made from .original backups. Exact .original
/// backups are skipped whenever another subtitle is available.
pub fn burn_subtitle_candidates(video: &Path, preferred_code: Option<&str>) -> Vec<PathBuf> {
    const KNOWN_LANGS: [&str; 17] = [
        "zh", "en", "ja", "ko", "yue", "fr", "de", "es", "pt", "it", "ru", "th", "vi",
        "ar", "hi", "id", "tr",
    ];
    let Some(dir) = video.parent() else {
        return Vec::new();
    };
    let Some(video_stem) = video.file_stem().map(|s| s.to_string_lossy().to_lowercase()) else {
        return Vec::new();
    };
    let prefix = format!("{video_stem}.");
    let preferred = preferred_code.map(|code| code.trim().to_lowercase());
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut found: Vec<(u8, u8, std::cmp::Reverse<u64>, bool, PathBuf)> = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(ext) = path.extension().map(|e| e.to_string_lossy().to_lowercase()) else {
            continue;
        };
        let ext_rank = match ext.as_str() {
            "srt" => 0u8,
            "ass" => 1,
            "vtt" => 2,
            _ => continue,
        };
        let Some(file_stem) = path.file_stem().map(|s| s.to_string_lossy().to_lowercase()) else {
            continue;
        };
        let (tier, exact_original) = if file_stem == video_stem {
            (1u8, false)
        } else if let Some(rest) = file_stem.strip_prefix(&prefix) {
            let parts: Vec<&str> = rest.split('.').filter(|part| !part.is_empty()).collect();
            if parts.is_empty() {
                (1, false)
            } else if parts.len() == 1 && parts[0] == "original" {
                (4, true)
            } else if parts.iter().any(|part| *part == "original") {
                (4, false)
            } else if parts.iter().any(|part| !is_language_tag(part)) {
                // e.g. "movie.part2.srt" belongs to another video, not this one.
                continue;
            } else {
                let last = parts.last().copied().unwrap_or("");
                let primary = last.split(['-', '_']).next().unwrap_or(last);
                if preferred.as_deref().is_some_and(|code| code == last || code == primary) {
                    (0, false)
                } else if KNOWN_LANGS.contains(&last) || KNOWN_LANGS.contains(&primary) {
                    (2, false)
                } else {
                    (3, false)
                }
            }
        } else {
            continue;
        };
        let modified = std::fs::metadata(&path)
            .ok()
            .and_then(|meta| meta.modified().ok())
            .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|duration| duration.as_secs())
            .unwrap_or(0);
        found.push((tier, ext_rank, std::cmp::Reverse(modified), exact_original, path));
    }
    found.sort();
    let keep_originals = !found.iter().any(|entry| !entry.3);
    found
        .into_iter()
        .filter(|entry| keep_originals || !entry.3)
        .map(|(_, _, _, _, path)| path)
        .collect()
}

fn is_language_tag(part: &str) -> bool {
    let mut chars = part.chars();
    match chars.next() {
        Some(c) if c.is_ascii_alphabetic() => {}
        _ => return false,
    }
    part.len() <= 16
        && !part.ends_with('-')
        && !part.ends_with('_')
        && chars.all(|c| c.is_ascii_alphabetic() || c == '-' || c == '_')
}

fn nvenc_available(ffmpeg: &Path) -> bool {
    static NVENC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *NVENC.get_or_init(|| {
        quiet_command(ffmpeg)
            .args([
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=256x144:d=0.1",
                "-frames:v",
                "1",
                "-c:v",
                "h264_nvenc",
                "-preset",
                "p3",
                "-tune",
                "hq",
                "-rc",
                "vbr",
                "-cq",
                "23",
                "-b:v",
                "0",
                "-pix_fmt",
                "yuv420p",
                "-f",
                "null",
                "-",
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    })
}

#[derive(Clone, Copy)]
enum BurnEncoder {
    Nvenc,
    Libx264,
    LibOpenH264,
    Mpeg4,
}

#[allow(clippy::too_many_arguments)]
fn run_burn_attempt<F: FnMut(u32, String)>(
    ffmpeg: &Path,
    video: &Path,
    tmp_dir: &Path,
    filter: &str,
    output: &Path,
    height: u32,
    has_audio: bool,
    hw_decode: bool,
    encoder: BurnEncoder,
    duration: Option<f64>,
    cancel: &AtomicBool,
    on_progress: &mut F,
) -> Result<(), String> {
    use std::io::{BufRead, BufReader};
    if cancel.load(Ordering::SeqCst) {
        return Err("已取消".to_string());
    }
    let mut cmd = quiet_command(ffmpeg);
    cmd.current_dir(tmp_dir)
        .args(["-y", "-v", "error", "-progress", "pipe:1"]);
    if hw_decode && matches!(encoder, BurnEncoder::Nvenc) {
        cmd.args(["-hwaccel", "cuda"]);
    }
    cmd.arg("-i")
        .arg(video)
        .args(["-map", "0:v:0", "-vf", filter]);
    match encoder {
        BurnEncoder::Nvenc => {
            cmd.args([
                "-c:v",
                "h264_nvenc",
                "-preset",
                "p3",
                "-tune",
                "hq",
                "-rc",
                "vbr",
                "-cq",
                "21",
                "-b:v",
                "0",
            ]);
        }
        BurnEncoder::Libx264 => {
            cmd.args(["-c:v", "libx264", "-crf", "18", "-preset", "medium"]);
        }
        BurnEncoder::LibOpenH264 => {
            let bitrate = match height {
                h if h >= 2160 => "20M",
                h if h >= 1080 => "8M",
                h if h >= 720 => "4M",
                h if h >= 480 => "2M",
                _ => "1M",
            };
            cmd.args(["-c:v", "libopenh264", "-b:v", bitrate]);
        }
        BurnEncoder::Mpeg4 => {
            cmd.args(["-c:v", "mpeg4", "-q:v", "3"]);
        }
    }
    cmd.args(["-pix_fmt", "yuv420p"]);
    if has_audio {
        cmd.args(["-map", "0:a:0?", "-c:a", "aac", "-b:a", "192k"]);
    }
    cmd.args(["-movflags", "+faststart"]).arg(output);
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("无法运行 ffmpeg：{e}"))?;
    let stdout = child.stdout.take().unwrap();
    let mut stderr_pipe = child.stderr.take().unwrap();
    let stderr_thread = std::thread::spawn(move || {
        use std::io::Read;
        let mut text = String::new();
        let _ = stderr_pipe.read_to_string(&mut text);
        text
    });
    let reader = BufReader::new(stdout);
    let mut last_percent = 0u32;
    for line in reader.lines() {
        if cancel.load(Ordering::SeqCst) {
            let _ = child.kill();
            let _ = child.wait();
            return Err("已取消".to_string());
        }
        let Ok(line) = line else { break };
        if let Some(value) = line.strip_prefix("out_time_ms=") {
            if let (Ok(micros), Some(total)) = (value.trim().parse::<f64>(), duration) {
                if total > 0.0 {
                    let percent = ((micros / 1_000_000.0 / total) * 100.0) as u32;
                    let percent = percent.min(99);
                    if percent != last_percent {
                        last_percent = percent;
                        on_progress(percent, format!("压字幕中 {percent}%"));
                    }
                }
            }
        }
    }
    let status = child.wait().map_err(|e| e.to_string())?;
    let stderr_text = stderr_thread.join().unwrap_or_default();
    if cancel.load(Ordering::SeqCst) {
        return Err("已取消".to_string());
    }
    if !status.success() || !output.is_file() {
        let hint = stderr_text
            .lines()
            .rev()
            .find(|line| !line.trim().is_empty())
            .unwrap_or("未知错误");
        return Err(hint.trim().to_string());
    }
    Ok(())
}

/// Burn subtitles into the video picture with libass. Nvidia NVENC and
/// CUDA decoding are preferred; if they are unavailable or fail, the
/// job retries on CPU encoders so it still completes.
pub fn burn_in_subtitles<F: FnMut(u32, String)>(
    ffmpeg: &Path,
    video: &Path,
    subtitle: &Path,
    output: &Path,
    style: &BurnStyle,
    cancel: &AtomicBool,
    mut on_progress: F,
) -> Result<PathBuf, String> {
    let ext = subtitle
        .extension()
        .map(|e| e.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    if !matches!(ext.as_str(), "srt" | "vtt" | "ass") {
        return Err("只有 SRT / VTT / ASS 字幕可以烧录到视频。".to_string());
    }
    let raw = std::fs::read(subtitle).map_err(|e| format!("读取字幕文件失败：{e}"))?;
    let text = String::from_utf8_lossy(&raw);
    let cues = crate::subtitle::parse_subtitles(&text, &ext);
    if cues.is_empty() {
        return Err("字幕文件里没有可烧录的内容。".to_string());
    }
    let ass = build_burn_ass(&cues, style);
    let (height, duration, has_audio) = probe_media_info(ffmpeg, video);
    let height = height.unwrap_or(720);
    static BURN_SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = BURN_SEQ.fetch_add(1, Ordering::SeqCst);
    let tmp_dir = std::env::temp_dir().join(format!(
        "qwen3-asr-burn-{}-{}-{}",
        std::process::id(),
        seq,
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0)
    ));
    std::fs::create_dir_all(&tmp_dir).map_err(|e| e.to_string())?;
    let tmp_ass = tmp_dir.join("sub.ass");
    std::fs::write(&tmp_ass, ass).map_err(|e| format!("准备字幕样式失败：{e}"))?;
    let output_existed = output.exists();
    let filter = "ass=sub.ass";
    let result = (|| -> Result<PathBuf, String> {
        let gpu = nvenc_available(ffmpeg);
        let mut gpu_error: Option<String> = None;
        if gpu {
            on_progress(0, "使用 NVIDIA 显卡加速压字幕…".to_string());
            match run_burn_attempt(
                ffmpeg,
                video,
                &tmp_dir,
                filter,
                output,
                height,
                has_audio,
                true,
                BurnEncoder::Nvenc,
                duration,
                cancel,
                &mut on_progress,
            ) {
                Ok(()) => return Ok(output.to_path_buf()),
                Err(err) if err == "已取消" => return Err(err),
                Err(err) => {
                    gpu_error = Some(match gpu_error.take() {
                        Some(first) => format!("{first}；{err}"),
                        None => err,
                    });
                }
            }
            match run_burn_attempt(
                ffmpeg,
                video,
                &tmp_dir,
                filter,
                output,
                height,
                has_audio,
                false,
                BurnEncoder::Nvenc,
                duration,
                cancel,
                &mut on_progress,
            ) {
                Ok(()) => return Ok(output.to_path_buf()),
                Err(err) if err == "已取消" => return Err(err),
                Err(err) => {
                    gpu_error = Some(match gpu_error.take() {
                        Some(first) => format!("{first}；{err}"),
                        None => err,
                    });
                }
            }
        }
        if cancel.load(Ordering::SeqCst) {
            return Err("已取消".to_string());
        }
        let encoder = if has_encoder(ffmpeg, "libx264") {
            BurnEncoder::Libx264
        } else if has_encoder(ffmpeg, "libopenh264") {
            BurnEncoder::LibOpenH264
        } else {
            BurnEncoder::Mpeg4
        };
        on_progress(
            0,
            if gpu {
                "GPU 编码失败，改用 CPU 重试…".to_string()
            } else {
                "未检测到 NVIDIA NVENC，使用 CPU 压字幕…".to_string()
            },
        );
        match run_burn_attempt(
            ffmpeg,
            video,
            &tmp_dir,
            filter,
            output,
            height,
            has_audio,
            false,
            encoder,
            duration,
            cancel,
            &mut on_progress,
        ) {
            Ok(()) => Ok(output.to_path_buf()),
            Err(err) if err == "已取消" => Err(err),
            Err(err) => match gpu_error {
                Some(gpu_err) if !gpu_err.is_empty() => Err(format!("{err}（GPU 尝试：{gpu_err}）")),
                _ => Err(err),
            },
        }
    })();
    let _ = std::fs::remove_dir_all(&tmp_dir);
    if result.is_err() && !output_existed {
        let _ = std::fs::remove_file(output);
    }
    if result.is_ok() {
        on_progress(100, "字幕已压进视频".to_string());
    }
    result
}

/// Recursively collect files under the given paths (files pass
/// through), keeping only the wanted extensions, sorted by file name.
pub fn expand_paths(paths: &[String], extensions: &[&str]) -> Vec<String> {
    // Depth cap stops directory junctions / symlink loops from recursing forever.
    const MAX_DEPTH: usize = 32;
    let mut out: Vec<PathBuf> = Vec::new();
    fn walk(dir: &Path, extensions: &[&str], out: &mut Vec<PathBuf>, depth: usize) {
        if depth > MAX_DEPTH {
            return;
        }
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                walk(&path, extensions, out, depth + 1);
            } else if path
                .extension()
                .map(|e| {
                    extensions
                        .iter()
                        .any(|w| e.to_string_lossy().eq_ignore_ascii_case(w))
                })
                .unwrap_or(false)
            {
                out.push(path);
            }
        }
    }
    for path in paths {
        let path = PathBuf::from(path);
        if path.is_dir() {
            walk(&path, extensions, &mut out, 0);
        } else if path.is_file() {
            out.push(path);
        }
    }
    out.sort_by(|a, b| {
        a.file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .to_lowercase()
            .cmp(
                &b.file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .to_lowercase(),
            )
            .then_with(|| a.cmp(b))
    });
    out.dedup();
    out.iter().map(|p| p.to_string_lossy().into_owned()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_silence_output() {
        let stderr = "[silencedetect] silence_start: 3.0\n\
                      [silencedetect] silence_end: 4.5 | silence_duration: 1.5\n";
        assert_eq!(parse_silences(stderr), vec![(3.0, 4.5)]);
    }

    #[test]
    fn segments_follow_silences() {
        let samples = vec![0.1f32; SAMPLE_RATE as usize * 26];
        let segments = plan_segments(26.0, &[(8.0, 9.0), (17.0, 18.5)], &samples);
        assert_eq!(segments.len(), 3);
        assert!((segments[0].end - 8.0).abs() < 0.01);
        assert!((segments[2].start - 18.5).abs() < 0.01);
    }

    #[test]
    fn long_speech_is_split() {
        let samples = vec![0.1f32; SAMPLE_RATE as usize * 35];
        let segments = plan_segments(35.0, &[], &samples);
        assert!(segments.len() >= 2);
        for seg in &segments {
            assert!(seg.end - seg.start <= MAX_SEGMENT_SECS + 0.01);
        }
    }

    #[test]
    fn short_gaps_merge() {
        let samples = vec![0.1f32; SAMPLE_RATE as usize * 9];
        let segments = plan_segments(9.0, &[(4.0, 4.4)], &samples);
        assert_eq!(segments.len(), 1);
    }

    #[test]
    fn parse_audio_tracks_output() {
        let stderr = "Input #0, matroska, from 'movie.mkv':\n  Duration: 01:32:10.50, start: 0.000000\n    Stream #0:0: Video: hevc, yuv420p, 1920x1080, 23.98 fps\n    Stream #0:1(jpn): Audio: aac (LC), 48000 Hz, stereo\n    Stream #0:2(chi): Audio: ac3, 48000 Hz, 5.1(side)\n    Stream #0:3: Subtitle: ass\n";
        let tracks = parse_audio_tracks(stderr);
        assert_eq!(tracks.len(), 2);
        assert_eq!(tracks[0].index, 0);
        assert_eq!(tracks[0].language.as_deref(), Some("jpn"));
        assert_eq!(tracks[0].codec, "aac");
        assert_eq!(tracks[1].language.as_deref(), Some("chi"));
        assert!(tracks[1].label.contains("音轨 2"));
        let (height, duration) = parse_media_info(stderr);
        assert_eq!(height, Some(1080));
        assert!((duration.unwrap() - 5530.5).abs() < 0.1);
    }

    #[test]
    fn expand_paths_collects_recursively_sorted() {
        let dir = std::env::temp_dir().join(format!(
            "qwen3-asr-expand-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        for name in ["b.mp4", "a.mkv", "note.txt", "sub/c.mp4"] {
            std::fs::write(dir.join(name), b"x").unwrap();
        }
        let single = dir.join("note.txt").to_string_lossy().into_owned();
        let got = expand_paths(
            &[dir.to_string_lossy().into_owned(), single],
            &["mp4", "mkv"],
        );
        let names: Vec<String> = got
            .iter()
            .map(|p| {
                Path::new(p)
                    .file_name()
                    .unwrap()
                    .to_string_lossy()
                    .into_owned()
            })
            .collect();
        assert_eq!(names, vec!["a.mkv", "b.mp4", "c.mp4", "note.txt"]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn burn_in_end_to_end() {
        let Some(ffmpeg) = find_ffmpeg(None, None) else {
            eprintln!("ffmpeg not available, skipping");
            return;
        };
        let dir = std::env::temp_dir().join(format!(
            "qwen3-asr-burn-test-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let video = dir.join("clip.mp4");
        let status = Command::new(&ffmpeg)
            .args([
                "-y", "-v", "error",
                "-f", "lavfi", "-i", "testsrc=duration=3:size=320x240:rate=10",
                "-f", "lavfi", "-i", "sine=frequency=440:duration=3",
                "-map", "0:v", "-map", "1:a", "-shortest",
            ])
            .arg(&video)
            .status()
            .unwrap();
        assert!(status.success());
        let subtitle = dir.join("clip.srt");
        std::fs::write(
            &subtitle,
            "1\n00:00:00,500 --> 00:00:02,500\n烧录测试字幕\n",
        )
        .unwrap();
        let output = dir.join("clip.subtitled.mp4");
        let cancel = AtomicBool::new(false);
        let mut percents = Vec::new();
        let written = burn_in_subtitles(
            &ffmpeg, &video, &subtitle, &output, &BurnStyle::default(), &cancel,
            |percent, _| percents.push(percent),
        )
        .unwrap();
        assert!(written.is_file());
        assert!(std::fs::metadata(&written).unwrap().len() > 10_000);
        let (_h, duration, has_audio) = probe_media_info(&ffmpeg, &written);
        assert!(duration.unwrap() > 2.5);
        assert!(has_audio);
        assert_eq!(percents.last(), Some(&100));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cancelled_burn_removes_partial_output() {
        let Some(ffmpeg) = find_ffmpeg(None, None) else {
            eprintln!("ffmpeg not available, skipping");
            return;
        };
        let dir = std::env::temp_dir().join(format!(
            "qwen3-asr-burn-cancel-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let video = dir.join("clip.mp4");
        let status = Command::new(&ffmpeg)
            .args([
                "-y", "-v", "error",
                "-f", "lavfi", "-i", "testsrc=duration=3:size=320x240:rate=10",
                "-f", "lavfi", "-i", "sine=frequency=440:duration=3",
                "-map", "0:v", "-map", "1:a", "-shortest",
            ])
            .arg(&video)
            .status()
            .unwrap();
        assert!(status.success());
        let subtitle = dir.join("clip.srt");
        std::fs::write(
            &subtitle,
            "1\n00:00:00,500 --> 00:00:02,500\n字幕\n",
        )
        .unwrap();
        let output = dir.join("clip.subtitled.mp4");
        let cancel = AtomicBool::new(true);
        let err = burn_in_subtitles(
            &ffmpeg, &video, &subtitle, &output, &BurnStyle::default(), &cancel, |_, _| {},
        )
        .unwrap_err();
        assert_eq!(err, "已取消");
        assert!(!output.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn burn_style_presets_and_colors() {
        assert_eq!(ass_color("#FF0000", 0x00), "&H000000FF");
        assert_eq!(ass_color("#00FF00", 0x00), "&H0000FF00");
        assert_eq!(ass_color("#FFFFFF", 0x00), "&H00FFFFFF");
        assert_eq!(ass_color("#ABCDEF", 0x80), "&H80EFCDAB");
        let style = BurnStyle::resolve(Some("cinema"), Some(999), Some("#12abEF"));
        assert_eq!(style.font_size, 120);
        assert_eq!(style.font_color, "#12ABEF");
        let cues = vec![Cue {
            start: 1.0,
            end: 2.5,
            text: "你好\n世界".to_string(),
        }];
        let ass = build_burn_ass(&cues, &style);
        assert!(ass.contains("Style: Default,Microsoft YaHei,120,&H00EFAB12,"));
        assert!(ass.contains(r"Dialogue: 0,0:00:01.00,0:00:02.50,Default,,0,0,0,,你好\N世界"));
        let heavy = preset_spec("heavy");
        assert!(heavy.bold);
        assert!(heavy.outline_width > preset_spec("classic").outline_width);
        assert_eq!(preset_spec("box").border_style, 3);
        assert_eq!(BurnStyle::resolve(Some("unknown"), Some(30), Some("bad")).preset, "classic");
        assert_eq!(BurnStyle::resolve(None, None, None).font_size, 48);
    }

    #[test]
    fn burn_subtitle_candidates_rank_and_filter() {
        let dir = std::env::temp_dir().join(format!(
            "qwen3-asr-sibling-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let video = dir.join("movie.mp4");
        std::fs::write(&video, b"video").unwrap();
        std::fs::write(dir.join("movie.zh.srt"), b"sub").unwrap();
        assert!(burn_subtitle_candidates(&video, None)[0].ends_with("movie.zh.srt"));
        std::fs::write(dir.join("movie.ass"), b"sub").unwrap();
        std::fs::write(dir.join("movie.srt"), b"sub").unwrap();
        assert!(burn_subtitle_candidates(&video, None)[0].ends_with("movie.srt"));
        std::fs::write(dir.join("movie.zh.srt"), b"sub").unwrap();
        std::fs::write(dir.join("movie.original.srt"), b"sub").unwrap();
        let zh = burn_subtitle_candidates(&video, Some("zh"));
        assert!(zh[0].ends_with("movie.zh.srt"));
        assert!(!zh.iter().any(|p| p.ends_with("movie.original.srt")));
        std::fs::write(dir.join("movie.part2.srt"), b"sub").unwrap();
        std::fs::write(dir.join("movie.en.zh.srt"), b"sub").unwrap();
        let zh = burn_subtitle_candidates(&video, Some("zh"));
        assert_eq!(zh.len(), 4);
        assert!(zh.iter().any(|p| p.ends_with("movie.en.zh.srt")));
        assert!(!zh.iter().any(|p| p.ends_with("movie.part2.srt")));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ffmpeg_pipeline_end_to_end() {
        let Some(ffmpeg) = find_ffmpeg(None, None) else {
            eprintln!("ffmpeg not available, skipping");
            return;
        };
        let dir = std::env::temp_dir().join(format!(
            "qwen3-asr-pipeline-test-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let media = dir.join("clip.mp4");
        // 3s tone, 2s silence, 3s tone, with a video track.
        let status = Command::new(&ffmpeg)
            .args([
                "-y", "-v", "error",
                "-f", "lavfi", "-i", "testsrc=duration=8:size=320x240:rate=10",
                "-f", "lavfi", "-i",
                r"aevalsrc=sin(2*PI*440*t)*between(t\,0\,3)+sin(2*PI*660*t)*between(t\,5\,8):d=8:s=16000",
                "-map", "0:v", "-map", "1:a", "-shortest",
            ])
            .arg(&media)
            .status()
            .unwrap();
        assert!(status.success(), "ffmpeg fixture generation failed");

        let cancel = AtomicBool::new(false);
        let calls = std::sync::atomic::AtomicUsize::new(0);
        let active = std::sync::atomic::AtomicUsize::new(0);
        let max_active = std::sync::atomic::AtomicUsize::new(0);
        let fake = |_samples: &[f32], _lang: Option<&str>| {
            let now = active.fetch_add(1, Ordering::SeqCst) + 1;
            max_active.fetch_max(now, Ordering::SeqCst);
            std::thread::sleep(std::time::Duration::from_millis(40));
            active.fetch_sub(1, Ordering::SeqCst);
            let n = calls.fetch_add(1, Ordering::SeqCst) + 1;
            Ok((format!("第{n}段台词"), "Chinese".to_string()))
        };
        let params = TranscribeParams {
            language: Some("Chinese".to_string()),
            segment_parallelism: 2,
            ..Default::default()
        };
        let outcome = transcribe_file(
            &ffmpeg,
            &fake,
            &media,
            &params,
            &cancel,
            |_, _| {},
        )
        .unwrap();
        assert!(calls.load(Ordering::SeqCst) >= 2, "expected at least 2 segments");
        assert!(
            max_active.load(Ordering::SeqCst) >= 2,
            "segments did not run in parallel"
        );
        assert_eq!(outcome.detected_language, "Chinese");
        assert!(!outcome.cues.is_empty());
        assert!(outcome.cues[0].start < 1.0);
        assert!(outcome.cues.last().unwrap().end > 6.0);
        let _ = std::fs::remove_dir_all(&dir);
    }

}
