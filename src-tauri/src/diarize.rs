//! Optional speaker diarization through the bundled sherpa-onnx CLI.
//!
//! The CLI is run once per media file on the extracted 16 kHz mono WAV and
//! prints lines like `0.318 -- 6.865 speaker_00`. Cues are labelled with
//! the speaker that overlaps them the most.

use crate::subtitle::Cue;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};

const DIR_NAME: &str = "sherpa";
pub const BINARY_NAME: &str = "sherpa-onnx-offline-speaker-diarization.exe";
pub const SEGMENTATION_MODEL_NAME: &str = "pyannote-segmentation-3-0.onnx";
pub const EMBEDDING_MODEL_NAME: &str = "3dspeaker_eres2net.onnx";
/// Threshold used when the user lets the app decide the number of speakers.
const AUTO_CLUSTER_THRESHOLD: f64 = 0.6;

#[derive(Debug, Clone)]
pub struct Diarizer {
    pub binary: PathBuf,
    pub segmentation_model: PathBuf,
    pub embedding_model: PathBuf,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DiarSegment {
    pub start: f64,
    pub end: f64,
    pub speaker: usize,
}

/// Locate the bundled diarization CLI and models next to the executable,
/// in Tauri's resource directory, or in the development binaries folder.
pub fn find_diarizer_in_dir(dir: &Path) -> Option<Diarizer> {
    if !cfg!(windows) {
        return None;
    }
    let binary = dir.join(BINARY_NAME);
    let segmentation_model = dir.join(SEGMENTATION_MODEL_NAME);
    let embedding_model = dir.join(EMBEDDING_MODEL_NAME);
    if binary.is_file() && segmentation_model.is_file() && embedding_model.is_file() {
        return Some(Diarizer {
            binary,
            segmentation_model,
            embedding_model,
        });
    }
    None
}

pub fn find_diarizer(exe_dir: Option<&Path>, resource_dir: Option<&Path>) -> Option<Diarizer> {
    if !cfg!(windows) {
        return None;
    }
    for base in [exe_dir, resource_dir].into_iter().flatten() {
        if let Some(diarizer) = find_diarizer_in_dir(&base.join(DIR_NAME)) {
            return Some(diarizer);
        }
    }
    None
}

impl Diarizer {
    pub fn diarize(
        &self,
        wav: &Path,
        num_speakers: u32,
        cancel: &AtomicBool,
    ) -> Result<Vec<DiarSegment>, String> {
        if cancel.load(Ordering::SeqCst) {
            return Err("已取消".to_string());
        }
        let threads = std::thread::available_parallelism()
            .map(|n| n.get().min(8))
            .unwrap_or(4);
        let mut cmd = Command::new(&self.binary);
        cmd.arg("--print-args=false")
            .arg(format!("--segmentation.num-threads={threads}"))
            .arg(format!("--embedding.num-threads={threads}"))
            .arg(format!(
                "--segmentation.pyannote-model={}",
                self.segmentation_model.display()
            ))
            .arg(format!("--embedding.model={}", self.embedding_model.display()));
        if num_speakers > 0 {
            cmd.arg(format!("--clustering.num-clusters={num_speakers}"));
        } else {
            cmd.arg(format!(
                "--clustering.cluster-threshold={AUTO_CLUSTER_THRESHOLD}"
            ));
        }
        cmd.arg(wav)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000);
        }
        let output = cmd
            .output()
            .map_err(|e| format!("无法运行角色分离组件：{e}"))?;
        if cancel.load(Ordering::SeqCst) {
            return Err("已取消".to_string());
        }
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            let hint = stderr
                .lines()
                .rev()
                .find(|l| !l.trim().is_empty())
                .unwrap_or("未知错误");
            return Err(format!("角色分离失败：{hint}"));
        }
        let text = String::from_utf8_lossy(&output.stdout);
        let segments = parse_diarization_output(&text);
        if segments.is_empty() {
            return Err("角色分离没有检测到说话人。".to_string());
        }
        Ok(segments)
    }
}

/// Parse `start -- end speaker_XX` lines from the CLI output.
pub fn parse_diarization_output(text: &str) -> Vec<DiarSegment> {
    let mut out = Vec::new();
    for line in text.lines() {
        let Some((left, right)) = line.split_once("--") else {
            continue;
        };
        let Ok(start) = left.trim().parse::<f64>() else {
            continue;
        };
        let mut tokens = right.split_whitespace();
        let Some(end) = tokens.next().and_then(|v| v.parse::<f64>().ok()) else {
            continue;
        };
        let Some(speaker) = tokens
            .next()
            .and_then(|s| s.strip_prefix("speaker_"))
            .and_then(|n| n.parse::<usize>().ok())
        else {
            continue;
        };
        if end > start {
            out.push(DiarSegment {
                start,
                end,
                speaker,
            });
        }
    }
    out
}

/// Label each cue with the speaker whose diarization segments overlap it
/// the most (nearest segment as a fallback). Returns one entry per cue.
pub fn assign_speaker_labels(cues: &[Cue], segments: &[DiarSegment]) -> Vec<Option<String>> {
    cues.iter()
        .map(|cue| best_speaker(cue.start, cue.end, segments).map(|s| format!("说话人 {}", s + 1)))
        .collect()
}

fn best_speaker(start: f64, end: f64, segments: &[DiarSegment]) -> Option<usize> {
    if segments.is_empty() {
        return None;
    }
    let mut scores: Vec<(usize, f64)> = Vec::new();
    let mut best_overlap = 0.0f64;
    let mut best_speaker: Option<usize> = None;
    for seg in segments {
        let overlap = (end.min(seg.end) - start.max(seg.start)).max(0.0);
        if overlap <= 0.0 {
            continue;
        }
        if let Some(entry) = scores.iter_mut().find(|(sp, _)| *sp == seg.speaker) {
            entry.1 += overlap;
        } else {
            scores.push((seg.speaker, overlap));
        }
        if overlap > best_overlap {
            best_overlap = overlap;
            best_speaker = Some(seg.speaker);
        }
    }
    if let Some((speaker, _)) = scores
        .into_iter()
        .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
    {
        return Some(speaker);
    }
    let mid = (start + end) / 2.0;
    segments
        .iter()
        .min_by(|a, b| {
            let da = if mid < a.start {
                a.start - mid
            } else if mid > a.end {
                mid - a.end
            } else {
                0.0
            };
            let db = if mid < b.start {
                b.start - mid
            } else if mid > b.end {
                mid - b.end
            } else {
                0.0
            };
            da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
        })
        .map(|s| s.speaker)
        .or(best_speaker)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_cli_output() {
        let text = "progress 50.00%\n0.318 -- 6.865 speaker_00\n7.017 -- 10.747 speaker_01\nDuration : 56.8 s\n";
        let segments = parse_diarization_output(text);
        assert_eq!(segments.len(), 2);
        assert_eq!(segments[0], DiarSegment { start: 0.318, end: 6.865, speaker: 0 });
        assert_eq!(segments[1].speaker, 1);
    }

    #[test]
    fn labels_cues_by_overlap() {
        let segments = vec![
            DiarSegment { start: 0.0, end: 4.0, speaker: 0 },
            DiarSegment { start: 4.0, end: 8.0, speaker: 1 },
        ];
        let cues = vec![
            Cue { start: 0.5, end: 3.5, text: "a".into() },
            Cue { start: 3.6, end: 5.0, text: "b".into() },
            Cue { start: 5.0, end: 7.0, text: "c".into() },
        ];
        let labels = assign_speaker_labels(&cues, &segments);
        assert_eq!(labels[0].as_deref(), Some("说话人 1"));
        // More overlap with speaker 1 (0.5s vs 0.4s).
        assert_eq!(labels[1].as_deref(), Some("说话人 2"));
        assert_eq!(labels[2].as_deref(), Some("说话人 2"));
        assert!(assign_speaker_labels(&cues, &[]).iter().all(|l| l.is_none()));
    }
}
