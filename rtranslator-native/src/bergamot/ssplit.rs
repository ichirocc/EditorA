//! Port of ssplit-cpp's `SentenceSplitter` / `SentenceStream` as used by
//! bergamot-translator (paragraph mode, no prefix file by default).
//!
//! The PCRE2 patterns of the original are reimplemented by hand with the
//! same semantics, including two quirks that matter for exactness:
//! * `\s` is ASCII-only (PCRE2 without UCP);
//! * the `lowercase` / `uppercase` / `digit` tests are compiled without
//!   `PCRE2_UTF`, so they look at the first *byte* as a Latin-1 character.

use super::ucd;
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SplitMode {
    OneSentencePerLine,
    OneParagraphPerLine,
    WrappedText,
}

impl SplitMode {
    pub fn from_name(s: &str) -> Option<Self> {
        match s {
            "sentence" => Some(SplitMode::OneSentencePerLine),
            "paragraph" => Some(SplitMode::OneParagraphPerLine),
            "wrapped_text" => Some(SplitMode::WrappedText),
            _ => None,
        }
    }
}

/// PCRE2 `\s` without UCP: HT, LF, VT, FF, CR, space.
#[inline]
fn is_space_byte(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r')
}

#[inline]
fn is_eos_char(c: char) -> bool {
    matches!(c, '.' | '?' | '!' | '։' | '。' | '？' | '！')
}

#[inline]
fn is_alnum(c: char) -> bool {
    let u = c as u32;
    ucd::is_l(u) || ucd::is_lo(u) || ucd::is_n(u)
}

#[inline]
fn is_trailing(c: char) -> bool {
    matches!(c, '\'' | '"' | ')' | ']' | '’' | '”') || ucd::is_pf(c as u32)
}

fn latin1_ll(b: u8) -> bool {
    // \p{Ll} for code points 0..=255 (PCRE2 10.39 / Unicode 14).
    b.is_ascii_lowercase() || b == 0xB5 || (0xDF..=0xF6).contains(&b) || (0xF8..=0xFF).contains(&b)
}

fn latin1_lu(b: u8) -> bool {
    b.is_ascii_uppercase() || (0xC0..=0xD6).contains(&b) || (0xD8..=0xDE).contains(&b)
}

#[derive(Default, Clone)]
pub struct SentenceSplitter {
    prefix_type: HashMap<String, i32>,
}

/// Byte ranges of one Chunker_RE match, relative to the string searched.
struct Chunk {
    whole_start: usize,
    prefix: (usize, usize),
    punct: (usize, usize),
    tail: (usize, usize),
    ws_after: (usize, usize),
    following: (usize, usize),
}

fn chars_from(s: &str, pos: usize) -> std::str::CharIndices<'_> {
    s[pos..].char_indices()
}

impl SentenceSplitter {
    pub fn new() -> Self {
        Self::default()
    }

    /// `declarePrefix`: `([^#\s]*)\s*(?:(#\s*NUMERIC_ONLY\s*#))?`
    pub fn declare_prefix(&mut self, line: &str) {
        let end = line.find(|c: char| c == '#' || (c.is_ascii() && is_space_byte(c as u8))).unwrap_or(line.len());
        let word = &line[..end];
        if word.is_empty() {
            return;
        }
        let rest = line[end..].trim_start_matches(|c: char| c.is_ascii() && is_space_byte(c as u8));
        let numeric = rest.strip_prefix('#').map_or(false, |r| {
            let r = r.trim_start_matches(|c: char| c.is_ascii() && is_space_byte(c as u8));
            r.strip_prefix("NUMERIC_ONLY").map_or(false, |r| {
                r.trim_start_matches(|c: char| c.is_ascii() && is_space_byte(c as u8)).starts_with('#')
            })
        });
        self.prefix_type.insert(word.to_string(), if numeric { 2 } else { 1 });
    }

    pub fn load_from_serialized(&mut self, buffer: &str) {
        for line in buffer.split('\n') {
            self.declare_prefix(line.trim_end_matches('\r'));
        }
    }

    /// `get_prefix_class`: the last whitespace-separated word of `piece`.
    fn prefix_class(&self, piece: &[u8]) -> i32 {
        let word = match piece.iter().rposition(|&b| is_space_byte(b)) {
            Some(i) => &piece[i + 1..],
            None => piece,
        };
        std::str::from_utf8(word).ok().and_then(|w| self.prefix_type.get(w)).copied().unwrap_or(0)
    }

    /// Chunker_RE anchored at the start of `s`.
    fn chunk(s: &str) -> Option<Chunk> {
        let b = s.as_bytes();
        // \s* (greedy; a match exists iff an EOS char follows, so no backtracking needed)
        let mut s0 = 0;
        while s0 < b.len() && is_space_byte(b[s0]) {
            s0 += 1;
        }
        // Lazy [^EOS]*? followed by an alphanumeric run that must end at the first EOS char.
        let mut e = None;
        let mut run_start = s0;
        for (i, c) in chars_from(s, s0) {
            let i = i + s0;
            if is_eos_char(c) {
                e = Some(i);
                break;
            }
            if !is_alnum(c) {
                run_start = i + c.len_utf8();
            }
        }
        let e = e?;
        let prefix = (run_start, e);
        // ([.?!...]++) possessive
        let mut p_end = e;
        for (i, c) in chars_from(s, e) {
            if is_eos_char(c) {
                p_end = e + i + c.len_utf8();
            } else {
                break;
            }
        }
        let punct = (e, p_end);
        // Trailing matter T* (footnote)? T*
        let take_trailing = |start: usize| -> usize {
            let mut pos = start;
            while let Some(c) = s[pos..].chars().next() {
                if is_trailing(c) {
                    pos += c.len_utf8();
                } else {
                    break;
                }
            }
            pos
        };
        let mut t = take_trailing(p_end);
        if s[t..].starts_with('[') {
            // \[ \p{Nd}+ [\p{Nd},\s]* \p{Nd} \]
            let inner_start = t + 1;
            let mut pos = inner_start;
            let mut last_char: Option<char> = None;
            let mut count = 0;
            let mut first_ok = false;
            while let Some(c) = s[pos..].chars().next() {
                let nd = ucd::is_nd(c as u32);
                let ok = nd || c == ',' || (c.is_ascii() && is_space_byte(c as u8));
                if !ok {
                    break;
                }
                if count == 0 {
                    first_ok = nd;
                }
                count += 1;
                last_char = Some(c);
                pos += c.len_utf8();
            }
            let last_nd = last_char.map_or(false, |c| ucd::is_nd(c as u32));
            if first_ok && last_nd && count >= 2 && s[pos..].starts_with(']') {
                t = take_trailing(pos + 1);
            }
        }
        let tail = (p_end, t);
        // (\s*)
        let mut w = t;
        while w < b.len() && is_space_byte(b[w]) {
            w += 1;
        }
        let ws_after = (t, w);
        // Look-ahead: ([^\s\p{L}\p{Lo}\p{N}\p{M}\p{S}]*) \s* ([\p{L}\p{Lo}\p{M}\p{N}]*)
        let mut q = w;
        while let Some(c) = s[q..].chars().next() {
            let u = c as u32;
            let excluded = (c.is_ascii() && is_space_byte(c as u8)) || ucd::is_l(u) || ucd::is_lo(u) || ucd::is_n(u) || ucd::is_m(u) || ucd::is_s(u);
            if excluded {
                break;
            }
            q += c.len_utf8();
        }
        while q < b.len() && is_space_byte(b[q]) {
            q += 1;
        }
        let f_start = q;
        while let Some(c) = s[q..].chars().next() {
            let u = c as u32;
            if ucd::is_l(u) || ucd::is_lo(u) || ucd::is_m(u) || ucd::is_n(u) {
                q += c.len_utf8();
            } else {
                break;
            }
        }
        Some(Chunk { whole_start: 0, prefix, punct, tail, ws_after, following: (f_start, q) })
    }

    /// `SentenceSplitter::operator()`: returns the next sentence of the
    /// paragraph `full[*rest..para_end]` (byte offsets into `full`) and
    /// advances `rest`. `rest` becomes `None` when the paragraph is done.
    fn split_next(&self, full: &str, rest: &mut Option<(usize, usize)>) -> (usize, usize) {
        let (mut start, end) = rest.expect("paragraph");
        let fb = full.as_bytes();
        // Whitespace_RE consume
        while start < end && is_space_byte(fb[start]) {
            start += 1;
        }
        let snt_start = start;
        let mut snt_end = end;
        let mut found = false;
        loop {
            let piece = &full[start..end];
            let Some(m) = Self::chunk(piece) else { break };
            let abs = |r: (usize, usize)| (r.0 + start, r.1 + start);
            let (prefix, punct, tail, ws, fol) = (abs(m.prefix), abs(m.punct), abs(m.tail), abs(m.ws_after), abs(m.following));
            let whole_start = m.whole_start + start;
            start = ws.1; // consume
            let punct_s = &full[punct.0..punct.1];
            let following = &fb[fol.0..fol.1];
            let next_byte_after_end = fb.get(end).copied().unwrap_or(0);
            if ws.1 == ws.0 && !(punct_s == "。" || punct_s == "！" || punct_s == "？") {
                continue;
            }
            // letterother: \p{M}*[\p{Lo}] (UTF mode)
            let fol_str = &full[fol.0..fol.1];
            let letterother = {
                let mut it = fol_str.chars().skip_while(|&c| ucd::is_m(c as u32));
                it.next().map_or(false, |c| ucd::is_lo(c as u32))
            };
            if letterother {
                // split
            } else if following.first().map_or(false, |&b| latin1_ll(b)) {
                continue;
            } else if following.first().map_or(false, |&b| latin1_lu(b)) {
                if punct_s == "." && self.prefix_class(&fb[prefix.0..prefix.1]) != 0 {
                    continue;
                }
                if punct_s.len() == 1 && next_byte_after_end == b'.' {
                    continue;
                }
            } else if following.first().map_or(false, |b| b.is_ascii_digit()) {
                if punct_s == "." && self.prefix_class(&fb[prefix.0..prefix.1]) == 2 {
                    continue;
                }
            } else if punct_s == "..." && punct.0 - whole_start > 1 && &full[tail.0..tail.1] == "]" && fb[punct.0 - 1] == b'[' {
                continue;
            }
            snt_end = ws.0;
            found = true;
            break;
        }
        if !found {
            // rtrim: (.*[^\s])\s*  (byte mode)
            let mut e = snt_end;
            while e > snt_start && is_space_byte(fb[e - 1]) {
                e -= 1;
            }
            if e > snt_start {
                snt_end = e;
            }
            *rest = None;
        } else {
            *rest = Some((start, end));
        }
        (snt_start, snt_end)
    }
}

/// `readLine`: returns the line range and the new cursor.
fn read_line(b: &[u8], cursor: usize) -> (usize, usize, usize) {
    let mut c = cursor;
    while c < b.len() && b[c] != b'\n' {
        c += 1;
    }
    let mut e = c;
    while e > cursor && b[e - 1] == b'\r' {
        e -= 1;
    }
    (cursor, e, if c == b.len() { c } else { c + 1 })
}

/// `readParagraph`.
fn read_paragraph(b: &[u8], start: usize) -> (usize, usize, usize) {
    let stop = b.len();
    let mut c = start;
    let mut d;
    loop {
        while c < stop && b[c] != b'\n' {
            c += 1;
        }
        d = c;
        c += 1;
        while d < stop && (b[d] == b'\n' || b[d] == b'\r') {
            d += 1;
        }
        if !(d < stop && d == c) {
            break;
        }
    }
    let mut e = c - 1;
    while e > start && b[e - 1] == b'\r' {
        e -= 1;
    }
    (start, e.max(start), if d < stop { d } else { stop })
}

/// Splits `text` into sentence byte ranges exactly like `SentenceStream`,
/// including the empty "sentences" it yields between paragraphs.
/// Returns `None` if `text` is not valid UTF-8 (the stream then yields
/// nothing, as in the original).
pub fn split_sentences(text: &[u8], splitter: &SentenceSplitter, mode: SplitMode) -> Option<Vec<(usize, usize)>> {
    let full = std::str::from_utf8(text).ok()?;
    let b = text;
    let stop = b.len();
    let mut out = Vec::new();
    let mut cursor = 0;
    let mut paragraph: Option<(usize, usize)> = None;
    let read = |cursor: usize| -> (usize, usize, usize) {
        if mode == SplitMode::WrappedText {
            read_paragraph(b, cursor)
        } else {
            read_line(b, cursor)
        }
    };
    if mode != SplitMode::OneSentencePerLine && cursor < stop {
        let (s, e, c) = read(cursor);
        paragraph = Some((s, e));
        cursor = c;
    }
    loop {
        let para_empty = paragraph.map_or(true, |(s, e)| e <= s);
        if para_empty && cursor == stop {
            break;
        }
        if mode == SplitMode::OneSentencePerLine {
            let (s, e, c) = read_line(b, cursor);
            cursor = c;
            out.push((s, e));
        } else if para_empty {
            out.push((cursor, cursor));
            let (s, e, c) = read(cursor);
            paragraph = Some((s, e));
            cursor = c;
        } else {
            let mut rest = paragraph;
            let r = splitter.split_next(full, &mut rest);
            out.push(r);
            paragraph = rest;
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split(t: &str) -> Vec<&str> {
        let s = SentenceSplitter::new();
        split_sentences(t.as_bytes(), &s, SplitMode::OneParagraphPerLine)
            .unwrap()
            .into_iter()
            .map(|(a, b)| &t[a..b])
            .filter(|x| !x.is_empty())
            .collect()
    }

    #[test]
    fn basic_splitting() {
        assert_eq!(split("Hello there. How are you? Fine!"), vec!["Hello there.", "How are you?", "Fine!"]);
        assert_eq!(split("今日は晴れ。散歩に行こう。"), vec!["今日は晴れ。", "散歩に行こう。"]);
        assert_eq!(split("It costs 3.5 dollars. ok"), vec!["It costs 3.5 dollars. ok"]);
        assert_eq!(split("Line one.\nLine two."), vec!["Line one.", "Line two."]);
    }
}
