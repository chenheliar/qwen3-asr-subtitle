//! Subtitle cue shaping and rendering (SRT / VTT / TXT / ASS).

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Cue {
    pub start: f64,
    pub end: f64,
    pub text: String,
}

/// Decode subtitle bytes: UTF-8 (with/without BOM), UTF-16 LE/BE, or
/// legacy Chinese code pages (GBK first, then Big5).
pub fn decode_text(bytes: &[u8]) -> String {
    if bytes.starts_with(&[0xEF, 0xBB, 0xBF]) {
        return String::from_utf8_lossy(&bytes[3..]).into_owned();
    }
    if bytes.len() >= 2 && bytes[0] == 0xFF && bytes[1] == 0xFE {
        let units: Vec<u16> = bytes[2..]
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        return String::from_utf16_lossy(&units);
    }
    if bytes.len() >= 2 && bytes[0] == 0xFE && bytes[1] == 0xFF {
        let units: Vec<u16> = bytes[2..]
            .chunks_exact(2)
            .map(|c| u16::from_be_bytes([c[0], c[1]]))
            .collect();
        return String::from_utf16_lossy(&units);
    }
    if let Ok(text) = std::str::from_utf8(bytes) {
        return text.to_string();
    }
    #[cfg(windows)]
    if let Some(text) = decode_code_page(bytes, 936).or_else(|| decode_code_page(bytes, 950)) {
        return text;
    }
    String::from_utf8_lossy(bytes).into_owned()
}

#[cfg(windows)]
fn decode_code_page(bytes: &[u8], code_page: u32) -> Option<String> {
    #[link(name = "kernel32")]
    extern "system" {
        fn MultiByteToWideChar(
            code_page: u32,
            flags: u32,
            multi_byte_str: *const u8,
            cb_multi_byte: i32,
            wide_char_str: *mut u16,
            cch_wide_char: i32,
        ) -> i32;
    }
    const MB_ERR_INVALID_CHARS: u32 = 0x0000_0008;
    if bytes.is_empty() || bytes.len() > i32::MAX as usize {
        return None;
    }
    let len = bytes.len() as i32;
    let wide_len = unsafe {
        MultiByteToWideChar(code_page, MB_ERR_INVALID_CHARS, bytes.as_ptr(), len, std::ptr::null_mut(), 0)
    };
    if wide_len <= 0 {
        return None;
    }
    let mut wide = vec![0u16; wide_len as usize];
    let written = unsafe {
        MultiByteToWideChar(code_page, MB_ERR_INVALID_CHARS, bytes.as_ptr(), len, wide.as_mut_ptr(), wide_len)
    };
    if written <= 0 {
        return None;
    }
    Some(String::from_utf16_lossy(&wide[..written as usize]))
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
/// split at sentence punctuation first, then by length. Time is
/// distributed by a speech-weight estimate: characters plus a pause
/// weight after sentence-ending punctuation (speakers pause there, so
/// the following cue should start a little later than a pure
/// character-count share would put it). Cues never overlap and keep a
/// small minimum gap.
pub fn segment_to_cues(start: f64, end: f64, text: &str) -> Vec<Cue> {
    let text = clean_text(text);
    if text.is_empty() || end <= start {
        return Vec::new();
    }
    let parts = split_text(&text, 42);
    if parts.len() == 1 {
        return vec![Cue { start, end: end.max(start + 0.4), text }];
    }
    const MIN_GAP: f64 = 0.04;
    let weights: Vec<f64> = parts.iter().map(|p| speech_weight(p)).collect();
    let total_weight: f64 = weights.iter().sum();
    let duration = end - start;
    let mut cues = Vec::new();
    let mut cursor = start;
    for (i, part) in parts.iter().enumerate() {
        let share = weights[i] / total_weight.max(1.0);
        let cue_end = if i + 1 == parts.len() {
            end
        } else {
            (cursor + duration * share).min(end - 0.4)
        };
        let cue_end = cue_end.max(cursor + 0.4).min(end.max(cursor + 0.4));
        cues.push(Cue { start: cursor, end: cue_end, text: part.clone() });
        // Next cue starts after a tiny gap so players do not merge them.
        cursor = (cue_end + MIN_GAP).min(end);
        if cursor >= end && i + 1 < parts.len() {
            cursor = cue_end;
        }
    }
    cues
}

/// Estimated speaking time weight: one unit per character, extra for
/// pauses after punctuation and for digits/letters read slowly.
fn speech_weight(text: &str) -> f64 {
    let mut weight: f64 = 0.0;
    for ch in text.chars() {
        weight += match ch {
            '。' | '！' | '？' | '!' | '?' | '…' => 4.0,
            '，' | '、' | '；' | '：' | ',' | ';' | ':' => 2.0,
            ' ' => 0.5,
            c if c.is_ascii_alphanumeric() => 0.6,
            _ => 1.0,
        };
    }
    weight.max(1.0)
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
            parts.extend(hard_split(&sentence, max_chars));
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

/// Split an over-long sentence. Prefers the last space that still leaves a
/// reasonably sized chunk so space-delimited languages are not cut mid-word;
/// falls back to a character cut for CJK text without spaces.
fn hard_split(sentence: &str, max_chars: usize) -> Vec<String> {
    let mut parts = Vec::new();
    let mut rest = sentence.trim();
    while rest.chars().count() > max_chars {
        let mut cut = rest.len();
        let mut last_space = None;
        let mut count = 0usize;
        for (idx, ch) in rest.char_indices() {
            if count >= max_chars {
                cut = idx;
                break;
            }
            if ch == ' ' {
                last_space = Some(idx);
            }
            count += 1;
        }
        if let Some(space) = last_space {
            if rest[..space].chars().count() >= max_chars / 2 {
                cut = space;
            }
        }
        let piece = rest[..cut].trim();
        if !piece.is_empty() {
            parts.push(piece.to_string());
        }
        rest = rest[cut..].trim_start();
    }
    if !rest.is_empty() {
        parts.push(rest.to_string());
    }
    parts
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

pub fn render_ass(cues: &[Cue]) -> String {
    let mut out = String::from(
        "[Script Info]\n\
         Title: 视频字幕生成器\n\
         ScriptType: v4.00+\n\
         PlayResX: 1920\n\
         PlayResY: 1080\n\
         ScaledBorderAndShadow: yes\n\n\
         [V4+ Styles]\n\
         Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n\
         Style: Default,Microsoft YaHei,54,&H00FFFFFF,&H000000FF,&H00000000,&H64000000,0,0,0,0,100,100,0,0,1,2.5,0.5,2,60,60,48,1\n\n\
         [Events]\n\
         Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n",
    );
    for cue in cues {
        let text = cue
            .text
            .replace('{', "(")
            .replace('}', ")")
            .replace('\n', "\\N");
        out.push_str(&format!(
            "Dialogue: 0,{},{},Default,,0,0,0,,{}\n",
            format_ass_timestamp(cue.start),
            format_ass_timestamp(cue.end),
            text
        ));
    }
    out
}

fn format_ass_timestamp(seconds: f64) -> String {
    let centis = (seconds.max(0.0) * 100.0).round() as u64;
    let hours = centis / 360_000;
    let minutes = (centis % 360_000) / 6_000;
    let secs = (centis % 6_000) / 100;
    let cs = centis % 100;
    format!("{hours}:{minutes:02}:{secs:02}.{cs:02}")
}

pub fn render(cues: &[Cue], format: &str) -> String {
    match format {
        "vtt" => render_vtt(cues),
        "txt" => render_txt(cues),
        "ass" => render_ass(cues),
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
    fn ass_render_parse_roundtrip() {
        let cues = vec![
            Cue { start: 1.0, end: 2.5, text: "Hello, world".into() },
            Cue { start: 3661.25, end: 3663.0, text: "你好\n世界".into() },
        ];
        let rendered = render_ass(&cues);
        assert!(rendered.contains("[Events]"));
        assert!(rendered.contains("Dialogue: 0,0:00:01.00,0:00:02.50"));
        assert!(rendered.contains("你好\\N世界"));
        assert_eq!(parse_subtitles(&rendered, "ass"), cues);
        assert_eq!(parse_subtitles(&rendered, ""), cues);
    }

    #[test]
    fn parse_ass_strips_override_tags() {
        let content = "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\nDialogue: 0,0:00:01.00,0:00:02.00,Default,,0,0,0,,{\\an8}Top text\\Nsecond line\n";
        let cues = parse_ass(content);
        assert_eq!(cues.len(), 1);
        assert_eq!(cues[0].text, "Top text\nsecond line");
    }

    #[test]
    fn weighted_timing_no_overlap_and_pause_weight() {
        // First sentence ends with a full stop: it should get more
        // than its pure character share, and cues must not overlap.
        let text = "这是一个比较长的句子用来测试时间分配。短。";
        let cues = segment_to_cues(0.0, 10.0, &text.repeat(4));
        assert!(cues.len() > 1);
        for pair in cues.windows(2) {
            assert!(pair[1].start >= pair[0].end, "overlap: {pair:?}");
            assert!(pair[0].end > pair[0].start);
        }
        assert!((cues.last().unwrap().end - 10.0).abs() < 0.001);
        assert!(speech_weight("你好。") > speech_weight("你好你"));
    }

    #[test]
    fn srt_rendering() {
        let cues = vec![Cue { start: 1.0, end: 2.5, text: "你好".into() }];
        assert!(render_srt(&cues).contains("00:00:01,000 --> 00:00:02,500"));
        assert!(render_vtt(&cues).starts_with("WEBVTT"));
    }

    #[test]
    fn long_english_splits_on_word_boundaries() {
        let text = "The quick brown fox jumps over the lazy dog and keeps on running";
        let cues = segment_to_cues(0.0, 12.0, text);
        assert!(cues.len() > 1);
        let joined = cues
            .iter()
            .map(|c| c.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        assert_eq!(joined, text);
        let words: Vec<&str> = text.split_whitespace().collect();
        for cue in &cues {
            for word in cue.text.split_whitespace() {
                assert!(words.contains(&word), "word split across cues: {word}");
            }
        }
    }

    #[test]
    fn ass_rewrite_keeps_styles_and_updates_text() {
        let original = "[Script Info]\nTitle: t\nStyle: Custom,Arial,40\n[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\nDialogue: 0,0:00:01.00,0:00:02.50,Top,,1,2,3,,{\\an8}Hello, world\nComment: 0,0:00:00.00,0:00:01.00,Top,,0,0,0,,note\n";
        let cues = vec![Cue { start: 1.0, end: 2.5, text: "你好\n世界".into() }];
        let rewritten = rewrite_ass_dialogues(original, &cues, false).unwrap();
        assert!(rewritten.contains("Style: Custom,Arial,40"));
        assert!(rewritten.contains(
            "Dialogue: 0,0:00:01.00,0:00:02.50,Top,,1,2,3,,你好\\N世界"
        ));
        assert!(rewritten.contains("Comment: 0,0:00:00.00,0:00:01.00,Top,,0,0,0,,note"));
        let edited = vec![Cue { start: 2.0, end: 3.25, text: "改了".into() }];
        let updated = rewrite_ass_dialogues(original, &edited, true).unwrap();
        assert!(updated.contains("Dialogue: 0,0:00:02.00,0:00:03.25,Top,,1,2,3,,改了"));
        // A mismatched cue count tells the caller to fall back.
        assert!(rewrite_ass_dialogues(original, &[], false).is_none());
    }
}

/// Parse an SRT, VTT or ASS subtitle file into cues. Tolerant of BOM, CRLF,
/// missing sequence numbers, VTT headers / NOTE blocks, cue settings
/// after the end timestamp, and multi-line cue text (kept as one cue,
/// lines joined with a newline). `format` is "srt" or "vtt"; anything
/// else is auto-detected from the WEBVTT header.
pub fn parse_subtitles(content: &str, format: &str) -> Vec<Cue> {
    let content = content.trim_start_matches('\u{feff}');
    if format == "ass" || content.contains("[Events]") && content.contains("Dialogue:") {
        return parse_ass(content);
    }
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

fn default_ass_fields() -> Vec<String> {
    [
        "Layer", "Start", "End", "Style", "Name", "MarginL", "MarginR",
        "MarginV", "Effect", "Text",
    ]
    .iter()
    .map(|f| f.to_string())
    .collect()
}

/// Parse ASS Dialogue lines. Handles the standard Format field order
/// (and a custom one declared in the file), strips override tags
/// `{...}` and converts `\\N` back to newlines.
pub fn parse_ass(content: &str) -> Vec<Cue> {
    let normalized = content.replace("\r\n", "\n").replace('\r', "\n");
    let mut fields = default_ass_fields();
    let mut in_events = false;
    let mut cues = Vec::new();
    for line in normalized.lines() {
        let line = line.trim();
        if line.starts_with('[') {
            in_events = line.eq_ignore_ascii_case("[Events]");
            continue;
        }
        if !in_events {
            continue;
        }
        if let Some(rest) = line.strip_prefix("Format:") {
            fields = rest.split(',').map(|f| f.trim().to_string()).collect();
            continue;
        }
        let Some(rest) = line.strip_prefix("Dialogue:") else {
            continue;
        };
        // Text is the last field and may itself contain commas.
        let parts: Vec<&str> = rest.splitn(fields.len(), ',').collect();
        if parts.len() < fields.len() {
            continue;
        }
        let get = |name: &str| -> &str {
            fields
                .iter()
                .position(|f| f.eq_ignore_ascii_case(name))
                .map(|i| parts[i].trim())
                .unwrap_or("")
        };
        let (Some(start), Some(end)) =
            (parse_timestamp(get("Start")), parse_timestamp(get("End")))
        else {
            continue;
        };
        let text = strip_ass_tags(get("Text"))
            .replace("\\N", "\n")
            .replace("\\n", "\n")
            .replace("\\h", " ");
        let text = text.trim().to_string();
        if !text.is_empty() && end > start {
            cues.push(Cue { start, end, text });
        }
    }
    cues
}

/// Rewrite the Dialogue lines that `parse_ass` turns into cues, in order,
/// keeping every other line and field (styles, layers, margins, comments)
/// intact. `update_times` also rewrites Start/End (editor saves); otherwise
/// only Text is replaced (translation). Returns `None` when the number of
/// matched Dialogue lines differs from `cues.len()` so the caller can fall
/// back to a full render.
pub fn rewrite_ass_dialogues(original: &str, cues: &[Cue], update_times: bool) -> Option<String> {
    let original = original.trim_start_matches('\u{feff}');
    let normalized = original.replace("\r\n", "\n").replace('\r', "\n");
    let mut fields = default_ass_fields();
    let mut in_events = false;
    let mut matched = 0usize;
    let mut out: Vec<String> = Vec::new();
    for raw in normalized.split('\n') {
        let line = raw.trim();
        let mut replaced: Option<String> = None;
        if line.starts_with('[') {
            in_events = line.eq_ignore_ascii_case("[Events]");
        } else if in_events {
            if let Some(rest) = line.strip_prefix("Format:") {
                fields = rest.split(',').map(|f| f.trim().to_string()).collect();
            } else if let Some(rest) = line.strip_prefix("Dialogue:") {
                let rest = rest.trim_start();
                let parts: Vec<&str> = rest.splitn(fields.len(), ',').collect();
                if parts.len() >= fields.len() {
                    let get = |name: &str| -> &str {
                        fields
                            .iter()
                            .position(|f| f.eq_ignore_ascii_case(name))
                            .map(|i| parts[i].trim())
                            .unwrap_or("")
                    };
                    let text = strip_ass_tags(get("Text"))
                        .replace("\\N", "\n")
                        .replace("\\n", "\n")
                        .replace("\\h", " ");
                    let valid = matches!(
                        (parse_timestamp(get("Start")), parse_timestamp(get("End"))),
                        (Some(start), Some(end)) if end > start
                    ) && !text.trim().is_empty();
                    if valid {
                        if let (Some(cue), Some(text_idx)) = (
                            cues.get(matched),
                            fields
                                .iter()
                                .position(|f| f.eq_ignore_ascii_case("Text")),
                        ) {
                            let mut new_parts: Vec<String> =
                                parts.iter().map(|p| p.to_string()).collect();
                            if update_times {
                                if let Some(i) = fields
                                    .iter()
                                    .position(|f| f.eq_ignore_ascii_case("Start"))
                                {
                                    new_parts[i] = format_ass_timestamp(cue.start);
                                }
                                if let Some(i) = fields
                                    .iter()
                                    .position(|f| f.eq_ignore_ascii_case("End"))
                                {
                                    new_parts[i] = format_ass_timestamp(cue.end);
                                }
                            }
                            new_parts[text_idx] = cue
                                .text
                                .replace('{', "(")
                                .replace('}', ")")
                                .replace('\n', "\\N");
                            replaced = Some(format!("Dialogue: {}", new_parts.join(",")));
                        }
                        matched += 1;
                    }
                }
            }
        }
        out.push(replaced.unwrap_or_else(|| raw.to_string()));
    }
    if matched == cues.len() {
        Some(out.join("\n"))
    } else {
        None
    }
}

fn strip_ass_tags(line: &str) -> String {
    let mut out = String::new();
    let mut in_tag = false;
    for ch in line.chars() {
        match ch {
            '{' => in_tag = true,
            '}' => in_tag = false,
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }
    out
}
