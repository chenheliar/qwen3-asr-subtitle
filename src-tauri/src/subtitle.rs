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
    fn parse_srt_tolerant() {
        let content = "\u{feff}1\r\n00:00:01,000 --> 00:00:02,500\r\n你好\r\n世界\r\n\r\n00:00:03,000 --> 00:00:04,000\r\n第二条\r\n";
        let cues = parse_subtitles(content, "srt");
        assert_eq!(cues.len(), 2);
        assert_eq!(cues[0].text, "你好\n世界");
        assert!((cues[0].start - 1.0).abs() < 0.001);
        assert!((cues[1].end - 4.0).abs() < 0.001);
    }

    #[test]
    fn parse_vtt_tolerant() {
        let content = "WEBVTT - title\n\nNOTE this is a comment\nmore note\n\ncue-1\n00:01.000 --> 00:02.500 align:center\n<b>Hello</b> world\n\n00:00:03.000 --> 00:00:04.000\nSecond\n";
        let cues = parse_subtitles(content, "vtt");
        assert_eq!(cues.len(), 2);
        assert_eq!(cues[0].text, "Hello world");
        assert!((cues[0].start - 1.0).abs() < 0.001);
        assert_eq!(cues[1].text, "Second");
    }

    #[test]
    fn parse_render_roundtrip() {
        let cues = vec![
            Cue { start: 1.0, end: 2.5, text: "你好".into() },
            Cue { start: 3.0, end: 4.25, text: "世界".into() },
        ];
        assert_eq!(parse_subtitles(&render_srt(&cues), "srt"), cues);
        assert_eq!(parse_subtitles(&render_vtt(&cues), "vtt"), cues);
    }

    #[test]
    fn language_codes() {
        assert_eq!(language_code("中文"), "zh");
        assert_eq!(language_code("日语"), "ja");
        assert_eq!(language_code("粤语"), "yue");
        assert_eq!(language_code("Klingon"), "klingon");
    }

    #[test]
    fn srt_rendering() {
        let cues = vec![Cue { start: 1.0, end: 2.5, text: "你好".into() }];
        assert!(render_srt(&cues).contains("00:00:01,000 --> 00:00:02,500"));
        assert!(render_vtt(&cues).starts_with("WEBVTT"));
    }
}

/// Parse an SRT or VTT subtitle file into cues. Tolerant of BOM, CRLF,
/// missing sequence numbers, VTT headers / NOTE blocks, cue settings
/// after the end timestamp, and multi-line cue text (kept as one cue,
/// lines joined with a newline). `format` is "srt" or "vtt"; anything
/// else is auto-detected from the WEBVTT header.
pub fn parse_subtitles(content: &str, format: &str) -> Vec<Cue> {
    let content = content.trim_start_matches('\u{feff}');
    let is_vtt = format == "vtt" || content.trim_start().starts_with("WEBVTT");
    let normalized = content.replace("\r\n", "\n").replace('\r', "\n");
    let mut cues = Vec::new();
    for block in normalized.split("\n\n") {
        let lines: Vec<&str> = block.lines().map(|l| l.trim_end()).collect();
        if lines.is_empty() {
            continue;
        }
        if is_vtt {
            let first = lines[0].trim();
            if first.starts_with("WEBVTT")
                || first.starts_with("NOTE")
                || first.starts_with("STYLE")
                || first.starts_with("REGION")
            {
                continue;
            }
        }
        // Find the timestamp line; anything before it (sequence number
        // or VTT cue identifier) is ignored.
        let Some(ts_idx) = lines.iter().position(|l| l.contains("-->")) else {
            continue;
        };
        let Some((start, end)) = parse_timestamp_line(lines[ts_idx]) else {
            continue;
        };
        let text = lines[ts_idx + 1..]
            .iter()
            .map(|l| strip_vtt_tags(l.trim()))
            .filter(|l| !l.is_empty())
            .collect::<Vec<_>>()
            .join("\n");
        if !text.is_empty() && end > start {
            cues.push(Cue { start, end, text });
        }
    }
    cues
}

fn parse_timestamp_line(line: &str) -> Option<(f64, f64)> {
    let (start_part, rest) = line.split_once("-->")?;
    let start = parse_timestamp(start_part.trim())?;
    // End timestamp may be followed by cue settings (VTT) — take the
    // first whitespace-separated token.
    let end_token = rest.trim().split_whitespace().next()?;
    let end = parse_timestamp(end_token)?;
    Some((start, end))
}

/// Accepts HH:MM:SS,mmm / HH:MM:SS.mmm / MM:SS.mmm.
fn parse_timestamp(value: &str) -> Option<f64> {
    let value = value.replace(',', ".");
    let parts: Vec<&str> = value.split(':').collect();
    let (hours, minutes, seconds) = match parts.as_slice() {
        [h, m, s] => (h.parse::<f64>().ok()?, m.parse::<f64>().ok()?, s.parse::<f64>().ok()?),
        [m, s] => (0.0, m.parse::<f64>().ok()?, s.parse::<f64>().ok()?),
        _ => return None,
    };
    Some(hours * 3600.0 + minutes * 60.0 + seconds)
}

/// Remove simple inline tags such as <b>, <i>, <c.class>, <00:00:01.000>.
fn strip_vtt_tags(line: &str) -> String {
    let mut out = String::new();
    let mut in_tag = false;
    for ch in line.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }
    out.trim().to_string()
}

/// Short language code used in translated subtitle file names.
pub fn language_code(target_language: &str) -> String {
    match target_language {
        "中文" => "zh",
        "英语" | "英文" => "en",
        "日语" => "ja",
        "韩语" => "ko",
        "粤语" => "yue",
        "法语" => "fr",
        "德语" => "de",
        "西班牙语" => "es",
        "葡萄牙语" => "pt",
        "意大利语" => "it",
        "俄语" => "ru",
        "泰语" => "th",
        "越南语" => "vi",
        other => return other.trim().to_lowercase(),
    }
    .to_string()
}
