//! Audio pipeline, all in Rust:
//! bundled ffmpeg extracts the audio track, silence detection splits it
//! into utterance-sized segments, and each segment is transcribed by the
//! pure-Rust Qwen3-ASR engine (candle, CUDA on Windows).

use crate::subtitle::{segment_to_cues, Cue};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};

pub const SAMPLE_RATE: u32 = 16_000;
const MAX_SEGMENT_SECS: f64 = 10.0;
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

pub fn extract_audio(
    ffmpeg: &Path,
    media: &Path,
    wav_out: &Path,
    audio_track: usize,
) -> Result<(), String> {
    let output = quiet_command(ffmpeg)
        .args(["-y", "-v", "error", "-i"])
        .arg(media)
        .args([
            "-map",
            &format!("0:a:{audio_track}"),
            "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
        ])
        .arg(wav_out)
        .output()
        .map_err(|e| format!("无法运行 ffmpeg：{e}"))?;
    if !output.status.success() || !wav_out.is_file() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let hint = stderr.lines().last().unwrap_or("未知错误");
        return Err(format!("提取音轨失败（文件可能没有音轨）：{hint}"));
    }
    Ok(())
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

/// Run ffmpeg silencedetect and return silence intervals.
/// `noise_db` / `min_silence` come from the sensitivity setting.
pub fn detect_silences(
    ffmpeg: &Path,
    wav_path: &Path,
    noise_db: f64,
    min_silence: f64,
) -> Vec<(f64, f64)> {
    let filter = format!("silencedetect=noise={noise_db}dB:d={min_silence}");
    let output = quiet_command(ffmpeg)
        .arg("-i")
        .arg(wav_path)
        .args(["-af", &filter, "-f", "null", "-"])
        .output();
    let Ok(output) = output else {
        return Vec::new();
    };
    parse_silences(&String::from_utf8_lossy(&output.stderr))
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
            let cut = quietest_point(samples, start + 6.0, start + MAX_SEGMENT_SECS);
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
}

impl Default for TranscribeParams {
    fn default() -> Self {
        Self {
            language: None,
            audio_track: 0,
            silence_noise_db: -35.0,
            silence_min_secs: 0.35,
        }
    }
}

pub struct TranscribeOutcome {
    pub cues: Vec<Cue>,
    pub detected_language: String,
}

/// Transcribe one media file. `transcribe_segment(samples, language)`
/// returns (text, detected_language) for one speech segment, so both
/// the pure-Rust safetensors engine and the bundled llama.cpp GGUF
/// engine plug into the same pipeline. `on_progress(percent, message)`
/// is called as segments complete; `cancel` is checked between segments.
pub fn transcribe_file<F, T>(
    ffmpeg: &Path,
    transcribe_segment: &mut T,
    media: &Path,
    params: &TranscribeParams,
    cancel: &AtomicBool,
    mut on_progress: F,
) -> Result<TranscribeOutcome, String>
where
    F: FnMut(u32, String),
    T: FnMut(&[f32], Option<&str>) -> Result<(String, String), String>,
{
    let tmp_dir = std::env::temp_dir().join(format!(
        "qwen3-asr-subtitle-{}",
        std::process::id()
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
    let _ = std::fs::remove_file(&wav_path);
    result
}

fn transcribe_inner<F, T>(
    ffmpeg: &Path,
    transcribe_segment: &mut T,
    media: &Path,
    wav_path: &Path,
    params: &TranscribeParams,
    cancel: &AtomicBool,
    on_progress: &mut F,
) -> Result<TranscribeOutcome, String>
where
    F: FnMut(u32, String),
    T: FnMut(&[f32], Option<&str>) -> Result<(String, String), String>,
{
    on_progress(3, "提取音轨 …".to_string());
    extract_audio(ffmpeg, media, wav_path, params.audio_track)?;
    let samples = read_wav_samples(wav_path)?;
    let duration = samples.len() as f64 / SAMPLE_RATE as f64;
    if duration < 0.5 {
        return Err("音轨太短或为空，无法生成字幕。".to_string());
    }
    let silences = detect_silences(ffmpeg, wav_path, params.silence_noise_db, params.silence_min_secs);
    let segments = plan_segments(duration, &silences, &samples);
    if segments.is_empty() {
        return Err("没有检测到语音内容。".to_string());
    }

    let mut cues: Vec<Cue> = Vec::new();
    let mut detected_language = String::new();
    for (index, segment) in segments.iter().enumerate() {
        if cancel.load(Ordering::SeqCst) {
            return Err("已取消".to_string());
        }
        on_progress(
            5 + (90 * index / segments.len()) as u32,
            format!(
                "识别中：第 {}/{} 段（{:.1}–{:.1} 分钟）",
                index + 1,
                segments.len(),
                segment.start / 60.0,
                segment.end / 60.0
            ),
        );
        // Pad a little so word onsets are not clipped.
        let pad = 0.15;
        let from = ((segment.start - pad).max(0.0) * SAMPLE_RATE as f64) as usize;
        let to = (((segment.end + pad).min(duration)) * SAMPLE_RATE as f64) as usize;
        let slice = &samples[from.min(samples.len())..to.min(samples.len())];
        if slice.is_empty() {
            continue;
        }
        let (text, segment_language) =
            transcribe_segment(slice, params.language.as_deref())?;
        if detected_language.is_empty() {
            detected_language = segment_language;
        }
        cues.extend(segment_to_cues(segment.start, segment.end, &text));
    }
    on_progress(98, "整理字幕 …".to_string());
    cues.sort_by(|a, b| a.start.partial_cmp(&b.start).unwrap());
    Ok(TranscribeOutcome { cues, detected_language })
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

/// Burn subtitles into the video picture with the ffmpeg `subtitles`
/// filter. The subtitle file is copied to a temp dir and referenced by
/// a plain relative name, which sidesteps Windows path escaping
/// (drive-letter colon / backslashes) in the filter graph.
/// `on_progress(percent, message)`; cancel kills ffmpeg.
pub fn burn_in_subtitles<F: FnMut(u32, String)>(
    ffmpeg: &Path,
    video: &Path,
    subtitle: &Path,
    output: &Path,
    cancel: &AtomicBool,
    mut on_progress: F,
) -> Result<PathBuf, String> {
    use std::io::{BufRead, BufReader};
    let ext = subtitle
        .extension()
        .map(|e| e.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    if !matches!(ext.as_str(), "srt" | "vtt" | "ass") {
        return Err("只有 SRT / VTT / ASS 字幕可以烧录到视频。".to_string());
    }
    let (height, duration, has_audio) = probe_media_info(ffmpeg, video);
    let height = height.unwrap_or(720);
    // libass renders SRT at PlayResY 288; scale the font with height.
    let font_size = ((height as f64 * 16.0 / 720.0).round() as i64).clamp(14, 26);
    let tmp_dir = std::env::temp_dir().join(format!(
        "qwen3-asr-burn-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0)
    ));
    std::fs::create_dir_all(&tmp_dir).map_err(|e| e.to_string())?;
    let tmp_sub = tmp_dir.join(format!("sub.{ext}"));
    let result = (|| -> Result<PathBuf, String> {
        std::fs::copy(subtitle, &tmp_sub)
            .map_err(|e| format!("读取字幕文件失败：{e}"))?;
        let filter = format!(
            "subtitles=filename='sub.{ext}':force_style='FontSize={font_size}'"
        );
        let mut cmd = quiet_command(ffmpeg);
        cmd.current_dir(&tmp_dir)
            .args(["-y", "-v", "error", "-progress", "pipe:1", "-i"])
            .arg(video)
            .args(["-map", "0:v:0", "-vf", &filter,
                   "-c:v", "libx264", "-crf", "18", "-preset", "medium"]);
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
                if let (Ok(micros), Some(total)) =
                    (value.trim().parse::<f64>(), duration)
                {
                    if total > 0.0 {
                        let percent =
                            ((micros / 1_000_000.0 / total) * 100.0) as u32;
                        let percent = percent.min(99);
                        if percent != last_percent {
                            last_percent = percent;
                            on_progress(percent, format!("烧录字幕中 {percent}%"));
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
            let hint = stderr_text.lines().last().unwrap_or("未知错误");
            return Err(format!("烧录失败：{hint}"));
        }
        on_progress(100, "烧录完成".to_string());
        Ok(output.to_path_buf())
    })();
    let _ = std::fs::remove_dir_all(&tmp_dir);
    result
}

/// Recursively collect files under the given paths (files pass
/// through), keeping only the wanted extensions, sorted by file name.
pub fn expand_paths(paths: &[String], extensions: &[&str]) -> Vec<String> {
    let mut out: Vec<PathBuf> = Vec::new();
    fn walk(dir: &Path, extensions: &[&str], out: &mut Vec<PathBuf>) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                walk(&path, extensions, out);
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
            walk(&path, extensions, &mut out);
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
        assert!(segments.len() >= 4);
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
        let ffmpeg = Path::new("/usr/bin/ffmpeg");
        if !ffmpeg.is_file() {
            eprintln!("ffmpeg not available, skipping");
            return;
        }
        let dir = std::env::temp_dir().join(format!(
            "qwen3-asr-burn-test-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let video = dir.join("clip.mp4");
        let status = Command::new(ffmpeg)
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
            ffmpeg, &video, &subtitle, &output, &cancel,
            |percent, _| percents.push(percent),
        )
        .unwrap();
        assert!(written.is_file());
        assert!(std::fs::metadata(&written).unwrap().len() > 10_000);
        let (_h, duration, has_audio) = probe_media_info(ffmpeg, &written);
        assert!(duration.unwrap() > 2.5);
        assert!(has_audio);
        assert_eq!(percents.last(), Some(&100));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ffmpeg_pipeline_end_to_end() {
        let ffmpeg = Path::new("/usr/bin/ffmpeg");
        if !ffmpeg.is_file() {
            eprintln!("ffmpeg not available, skipping");
            return;
        }
        let dir = std::env::temp_dir().join(format!(
            "qwen3-asr-pipeline-test-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let media = dir.join("clip.mp4");
        // 3s tone, 2s silence, 3s tone, with a video track.
        let status = Command::new(ffmpeg)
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
        let mut calls = 0usize;
        let mut fake = |_samples: &[f32], _lang: Option<&str>| {
            calls += 1;
            Ok((format!("第{calls}段台词"), "Chinese".to_string()))
        };
        let params = TranscribeParams {
            language: Some("Chinese".to_string()),
            ..Default::default()
        };
        let outcome = transcribe_file(
            ffmpeg,
            &mut fake,
            &media,
            &params,
            &cancel,
            |_, _| {},
        )
        .unwrap();
        assert!(calls >= 2, "expected at least 2 segments, got {calls}");
        assert_eq!(outcome.detected_language, "Chinese");
        assert!(!outcome.cues.is_empty());
        assert!(outcome.cues[0].start < 1.0);
        assert!(outcome.cues.last().unwrap().end > 6.0);
        let _ = std::fs::remove_dir_all(&dir);
    }

}
