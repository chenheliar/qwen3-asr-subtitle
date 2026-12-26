//! Subtitle cue shaping and rendering (SRT / VTT / TXT).

#[derive(Debug, Clone, PartialEq)]
pub struct Cue {
    pub start: f64,
    pub end: f64,
    pub text: String,
}

/// Clean a raw transcript: trim, collapse whitespace, cap runaway
/// repetition of a single character (e.g. a moan decoded as 40 identical
/// characters).
pub fn clean_text(raw: &str) -> String {
    let collapsed: String = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut out = String::new();
    let mut last: Option<char> = None;
    let mut run = 0usize;
    for ch in collapsed.chars() {
        if Some(ch) == last {
            run += 1;
        } else {
            last = Some(ch);
            run = 1;
        }
        if run <= 8 {
            out.push(ch);
        }
    }
    out.trim().to_string()
}

/// Split one recognised segment into readable cues. Long segments are
/// split at sentence punctuation first, then by length, with the time
/// range distributed proportionally to character count.
pub fn segment_to_cues(start: f64, end: f64, text: &str) -> Vec<Cue> {
    let text = clean_text(text);
    if text.is_empty() || end <= start {
        return Vec::new();
    }
    let parts = split_text(&text, 42);
    if parts.len() == 1 {
        return vec![Cue { start, end: end.max(start + 0.4), text }];
    }
    let total_chars: usize = parts.iter().map(|p| p.chars().count()).sum();
    let duration = end - start;
    let mut cues = Vec::new();
    let mut cursor = start;
    for (i, part) in parts.iter().enumerate() {
        let share = part.chars().count() as f64 / total_chars.max(1) as f64;
        let cue_end = if i + 1 == parts.len() {
            end
        } else {
            (cursor + duration * share).min(end - 0.4)
        };
        cues.push(Cue {
            start: cursor,
            end: cue_end.max(cursor + 0.4),
            text: part.clone(),
        });
        cursor = cue_end;
    }
    cues
}

fn split_text(text: &str, max_chars: usize) -> Vec<String> {
    if text.chars().count() <= max_chars {
        return vec![text.to_string()];
    }
    // First pass: sentence boundaries.
    let mut sentences: Vec<String> = Vec::new();
    let mut current = String::new();
    for ch in text.chars() {
        current.push(ch);
        if "。！？!?…".contains(ch) {
            sentences.push(current.trim().to_string());
            current = String::new();
        }
    }
    if !current.trim().is_empty() {
        sentences.push(current.trim().to_string());
    }
    // Merge short sentences, hard-split long ones.
    let mut parts: Vec<String> = Vec::new();
    for sentence in sentences {
        if sentence.chars().count() > max_chars {
            let chars: Vec<char> = sentence.chars().collect();
            for chunk in chars.chunks(max_chars) {
                parts.push(chunk.iter().collect::<String>().trim().to_string());
            }
        } else {
            let fits = parts
                .last()
                .map(|last| last.chars().count() + sentence.chars().count() <= max_chars)
                .unwrap_or(false);
            if fits {
                parts.last_mut().unwrap().push_str(&sentence);
            } else {
                parts.push(sentence);
            }
        }
    }
    parts.into_iter().filter(|p| !p.is_empty()).collect()
}

fn format_timestamp(seconds: f64, separator: char) -> String {
    let millis = (seconds.max(0.0) * 1000.0).round() as u64;
    let hours = millis / 3_600_000;
    let minutes = (millis % 3_600_000) / 60_000;
    let secs = (millis % 60_000) / 1000;
    let ms = millis % 1000;
    format!("{hours:02}:{minutes:02}:{secs:02}{separator}{ms:03}")
}

pub fn render_srt(cues: &[Cue]) -> String {
    let mut out = String::new();
    for (i, cue) in cues.iter().enumerate() {
        out.push_str(&format!(
            "{}\n{} --> {}\n{}\n\n",
            i + 1,
            format_timestamp(cue.start, ','),
            format_timestamp(cue.end, ','),
            cue.text
        ));
    }
    out
}

pub fn render_vtt(cues: &[Cue]) -> String {
    let mut out = String::from("WEBVTT\n\n");
    for cue in cues {
        out.push_str(&format!(
            "{} --> {}\n{}\n\n",
            format_timestamp(cue.start, '.'),
            format_timestamp(cue.end, '.'),
            cue.text
        ));
    }
    out
}

pub fn render_txt(cues: &[Cue]) -> String {
    let mut out = String::new();
    for cue in cues {
        out.push_str(&cue.text);
        out.push('\n');
    }
    out
}

pub fn render(cues: &[Cue], format: &str) -> String {
    match format {
        "vtt" => render_vtt(cues),
        "txt" => render_txt(cues),
        _ => render_srt(cues),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timestamp_formatting() {
        assert_eq!(format_timestamp(3661.5, ','), "01:01:01,500");
        assert_eq!(format_timestamp(0.0, '.'), "00:00:00.000");
    }

    #[test]
    fn repetition_is_capped() {
        let text = clean_text(&"あ".repeat(40));
        assert_eq!(text.chars().count(), 8);
    }

    #[test]
    fn long_segment_splits_into_cues() {
        let text = "今日はいい天気です。明日も晴れるでしょう。散歩に行きましょう。";
        let cues = segment_to_cues(10.0, 22.0, &text.repeat(3));
        assert!(cues.len() > 1);
        assert!((cues[0].start - 10.0).abs() < 0.001);
        assert!((cues.last().unwrap().end - 22.0).abs() < 0.001);
        for pair in cues.windows(2) {
            assert!(pair[1].start >= pair[0].start);
        }
    }

    #[test]
    fn srt_rendering() {
        let cues = vec![Cue { start: 1.0, end: 2.5, text: "你好".into() }];
        assert!(render_srt(&cues).contains("00:00:01,000 --> 00:00:02,500"));
        assert!(render_vtt(&cues).starts_with("WEBVTT"));
    }
}
