//! The PLaMo 3 tokenizer of llama.cpp (llm_tokenizer_plamo2 with pre-segmentation, plus the special-token
//! partition and BOS of llama_tokenize with parse_special = true), token for token.

use super::gguf::Gguf;
use std::collections::HashMap;

const TABLE_PIECE_LENGTH: usize = 0;
const TABLE_TOKEN_ID: usize = 1;
const TABLE_SCORE: usize = 2;
const TABLE_PIECE_ID: usize = 3;
const INVALID_SCORE: i32 = -20000000;
const UNKNOWN_SCORE: i32 = -10000000;

// llama token types (gguf tokenizer.ggml.token_type)
const TYPE_UNKNOWN: i64 = 2;
const TYPE_CONTROL: i64 = 3;
const TYPE_USER_DEFINED: i64 = 4;
const TYPE_BYTE: i64 = 6;

pub struct Tokenizer {
    pub tokens: Vec<String>,
    types: Vec<i64>,
    bytes: Vec<i32>,
    to_suffix_id: HashMap<i64, i32>,
    table: Vec<[i32; 4]>,
    /// special tokens, longest text first (llama's cache_special_tokens)
    special: Vec<i32>,
    pub bos: i32,
    add_bos: bool,
}

/// llama's unicode_cpts_from_utf8: invalid sequences become U+FFFD, one byte at a time.
pub fn cpts_from_utf8(s: &[u8]) -> Vec<u32> {
    let mut out = Vec::with_capacity(s.len());
    let mut o = 0;
    while o < s.len() {
        match cpt_at(s, o) {
            Some((c, n)) => {
                out.push(c);
                o += n;
            }
            None => {
                out.push(0xFFFD);
                o += 1;
            }
        }
    }
    out
}

fn cpt_at(s: &[u8], o: usize) -> Option<(u32, usize)> {
    let b0 = s[o] as u32;
    let cont = |p: usize| o + p < s.len() && (s[o + p] & 0xc0) == 0x80;
    if b0 & 0x80 == 0 {
        return Some((b0, 1));
    }
    if b0 & 0x40 == 0 {
        return None;
    }
    if b0 & 0x20 == 0 {
        if !cont(1) {
            return None;
        }
        let r = ((b0 & 0x1f) << 6) | (s[o + 1] as u32 & 0x3f);
        return if r < 0x80 { None } else { Some((r, 2)) };
    }
    if b0 & 0x10 == 0 {
        if !(cont(1) && cont(2)) {
            return None;
        }
        let r = ((b0 & 0x0f) << 12) | ((s[o + 1] as u32 & 0x3f) << 6) | (s[o + 2] as u32 & 0x3f);
        return if r < 0x800 { None } else { Some((r, 3)) };
    }
    if b0 & 0x08 == 0 {
        if !(cont(1) && cont(2) && cont(3)) {
            return None;
        }
        let r = ((b0 & 0x07) << 18) | ((s[o + 1] as u32 & 0x3f) << 12) | ((s[o + 2] as u32 & 0x3f) << 6) | (s[o + 3] as u32 & 0x3f);
        return if !(0x10000..=0x10ffff).contains(&r) { None } else { Some((r, 4)) };
    }
    None
}

fn len_utf8(b: u8) -> usize {
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4][(b >> 4) as usize]
}

fn is_whitespace(c: u32) -> bool {
    matches!(c, 0x09..=0x0D | 0x20 | 0x85 | 0xA0 | 0x1680 | 0x2000..=0x200A | 0x2028 | 0x2029 | 0x202F | 0x205F | 0x3000)
}

impl Tokenizer {
    pub fn from_gguf(g: &Gguf) -> Result<Tokenizer, String> {
        let toks = g.get("tokenizer.ggml.tokens").and_then(|v| v.as_arr()).ok_or("no tokens")?;
        let scores = g.get("tokenizer.ggml.scores").and_then(|v| v.as_arr()).ok_or("no scores")?;
        let types = g.get("tokenizer.ggml.token_type").and_then(|v| v.as_arr()).ok_or("no token types")?;
        let tokens: Vec<String> = toks.iter().map(|v| v.as_str().unwrap_or("").to_string()).collect();
        let scores: Vec<f32> = scores.iter().map(|v| v.as_f64().unwrap_or(0.0) as f32).collect();
        let types: Vec<i64> = types.iter().map(|v| v.as_f64().unwrap_or(1.0) as i64).collect();
        let bos = g.get("tokenizer.ggml.bos_token_id").and_then(|v| v.as_u64()).unwrap_or(1) as i32;
        let add_bos = matches!(g.get("tokenizer.ggml.add_bos_token"), Some(super::gguf::Value::Bool(true)));
        let mut t = Tokenizer { tokens, types, bytes: vec![0; 256], to_suffix_id: HashMap::new(), table: vec![], special: vec![], bos, add_bos };
        t.build(&scores)?;
        let mut special: Vec<i32> = (0..t.tokens.len() as i32)
            .filter(|&i| matches!(t.types[i as usize], TYPE_CONTROL | TYPE_USER_DEFINED | TYPE_UNKNOWN))
            .collect();
        special.sort_by(|&a, &b| t.tokens[b as usize].len().cmp(&t.tokens[a as usize].len()));
        t.special = special;
        Ok(t)
    }

    fn build(&mut self, scores: &[f32]) -> Result<(), String> {
        let next_cpt = |s: &str, o: usize| o + (s.len() - o).min(len_utf8(s.as_bytes()[o]));
        let mut suffix_to_score: HashMap<&str, f32> = HashMap::new();
        let mut token_to_id: HashMap<&str, i32> = HashMap::new();
        for (id, text) in self.tokens.iter().enumerate() {
            token_to_id.insert(text.as_str(), id as i32);
            if self.types[id] == TYPE_BYTE {
                let b = text.as_bytes();
                if b.len() == 6 && text.starts_with("<0x") && text.ends_with('>') {
                    if let Ok(v) = u8::from_str_radix(&text[3..5], 16) {
                        self.bytes[v as usize] = id as i32;
                    }
                }
                continue;
            }
            suffix_to_score.insert(text.as_str(), scores[id]);
            let mut i = if text.is_empty() { 0 } else { next_cpt(text, 0) };
            while i < text.len() {
                suffix_to_score.entry(&text[i..]).or_insert(f32::NAN);
                i = next_cpt(text, i);
            }
        }
        if self.bytes.iter().any(|&b| b == 0) {
            return Err("byte tokens missing".into());
        }
        let mut suffixes: Vec<&str> = suffix_to_score.keys().copied().collect();
        suffixes.push("");
        suffixes.sort_by(|a, b| a.bytes().rev().cmp(b.bytes().rev()));
        let prefix_ends = |s: &str| -> Vec<usize> {
            let mut v = vec![];
            let mut i = 0;
            while i < s.len() {
                i = next_cpt(s, i);
                v.push(i);
            }
            v
        };
        let mut suffix_to_id: HashMap<&str, i32> = HashMap::new();
        let mut num_pieces: i32 = 0;
        for &suffix in &suffixes {
            suffix_to_id.insert(suffix, num_pieces);
            if !suffix.is_empty() {
                let pe = prefix_ends(suffix);
                let first = cpts_from_utf8(suffix[..pe[0]].as_bytes())[0];
                let rest_id = *suffix_to_id.entry(&suffix[pe[0]..]).or_insert(0);
                self.to_suffix_id.insert(((first as i64) << 32) | rest_id as i64, num_pieces);
                let mut n = 1;
                for &e in &pe {
                    if suffix_to_score.contains_key(&suffix[..e]) {
                        n += 1;
                    }
                }
                num_pieces += n;
            } else {
                num_pieces += 1;
            }
        }
        let mut table = vec![[0i32; 4]; num_pieces as usize];
        let mut idx = 0;
        for &suffix in &suffixes {
            let pe = prefix_ends(suffix);
            for len in (1..=pe.len()).rev() {
                let piece = &suffix[..pe[len - 1]];
                let Some(&score) = suffix_to_score.get(piece) else { continue };
                table[idx][TABLE_PIECE_LENGTH] = len as i32;
                table[idx][TABLE_TOKEN_ID] = token_to_id.get(piece).copied().unwrap_or(-1);
                table[idx][TABLE_SCORE] = if score.is_finite() { ((score as f64) * 1e4).round() as i32 } else { INVALID_SCORE };
                table[idx][TABLE_PIECE_ID] = *suffix_to_id.entry(piece).or_insert(0);
                idx += 1;
            }
            table[idx] = [1, -1, UNKNOWN_SCORE, 0];
            idx += 1;
        }
        self.table = table;
        Ok(())
    }

    fn encode_cpts(&self, data: &[u32]) -> Vec<i32> {
        if data.is_empty() {
            return vec![];
        }
        let n = data.len();
        let mut scores = vec![1i64 << 60; n + 1];
        scores[n] = 0;
        let mut path = vec![[0i32; 3]; n + 1];
        let mut suffix_id: i32 = 0;
        for i in (0..n).rev() {
            let c = data[i];
            let mut p = suffix_id as usize;
            while p < self.table.len() {
                let code = ((c as i64) << 32) | self.table[p][TABLE_PIECE_ID] as i64;
                suffix_id = self.to_suffix_id.get(&code).copied().unwrap_or(0);
                if suffix_id > 0 || self.table[p][TABLE_SCORE] == UNKNOWN_SCORE {
                    break;
                }
                p += 1;
            }
            let mut p = suffix_id as usize;
            while p < self.table.len() {
                let score = self.table[p][TABLE_SCORE];
                if score > INVALID_SCORE {
                    let len = self.table[p][TABLE_PIECE_LENGTH] as usize;
                    let s = scores[i + len] - score as i64;
                    if s < scores[i] {
                        scores[i] = s;
                        path[i][0] = len as i32;
                        path[i][1] = self.table[p][TABLE_TOKEN_ID];
                        path[i][2] = path[i + len][2] + 1;
                        if score == UNKNOWN_SCORE {
                            path[i][2] += (c >= 0x80) as i32 + (c >= 0x800) as i32 + (c >= 0x10000) as i32;
                        }
                    }
                }
                if score == UNKNOWN_SCORE {
                    break;
                }
                p += 1;
            }
        }
        let mut out = vec![];
        let mut pos = 0;
        while pos < n {
            if path[pos][1] >= 0 {
                out.push(path[pos][1]);
            } else {
                let c = data[pos];
                let s = 1 + (c >= 0x80) as u32 + (c >= 0x800) as u32 + (c >= 0x10000) as u32;
                for i in 0..s {
                    let b: u32 = if s == 1 { c } else if i == 0 { (0xF00 >> s) & 0xFF } else { 0x80 };
                    out.push(self.bytes[((b | ((c >> ((s - i - 1) * 6)) & 0x3F)) & 0xFF) as usize]);
                }
            }
            pos += path[pos][0].max(1) as usize;
        }
        out
    }

    /// llm_tokenizer_plamo2::encode with pre_segment (PLaMo 3).
    fn encode_text(&self, text: &[u8]) -> Vec<i32> {
        let d = cpts_from_utf8(text);
        let n = d.len();
        let mut cut = vec![false; n + 1];
        // pass 1: <|plamo:...|>
        let prefix: [u32; 8] = ['<' as u32, '|' as u32, 'p' as u32, 'l' as u32, 'a' as u32, 'm' as u32, 'o' as u32, ':' as u32];
        let mut i = 0;
        while i + 8 <= n {
            if d[i..i + 8] != prefix {
                i += 1;
                continue;
            }
            let mut j = i + 8;
            while j < n && j - (i + 8) < 64 && d[j] != '|' as u32 && !(0x1C..=0x1F).contains(&d[j]) && !is_whitespace(d[j]) {
                j += 1;
            }
            if j + 1 < n && d[j] == '|' as u32 && d[j + 1] == '>' as u32 {
                cut[i] = true;
                cut[j + 2] = true;
                i = j + 2;
            } else {
                i += 1;
            }
        }
        // pass 2: runs of repeated characters / spaces
        let mut i = 0;
        while i < n {
            let c = d[i];
            let mut run = 1;
            while i + run < n && d[i + run] == c && !cut[i + run] {
                run += 1;
            }
            if (c != '\n' as u32 && run >= 4) || (c == ' ' as u32 && run >= 2) {
                cut[i] = true;
                cut[i + run] = true;
            }
            i += run;
        }
        let mut out = vec![];
        let mut start = 0;
        for end in 0..=n {
            let boundary = end < n && d[end] == 0xEE00;
            if end == n || cut[end] || boundary {
                if start < end {
                    out.extend(self.encode_cpts(&d[start..end]));
                }
                start = end + boundary as usize;
            }
        }
        out
    }

    /// llama_tokenize(text, add_special = true, parse_special = true).
    pub fn tokenize(&self, text: &str) -> Vec<i32> {
        // fragments: Ok(range of raw text) or Err(special token id)
        let mut frags: Vec<Result<(usize, usize), i32>> = vec![Ok((0, text.len()))];
        let b = text.as_bytes();
        for &sid in &self.special {
            let st = self.tokens[sid as usize].as_bytes();
            if st.is_empty() {
                continue;
            }
            let mut next = Vec::with_capacity(frags.len());
            for f in frags {
                let Ok((mut off, mut len)) = f else {
                    next.push(f);
                    continue;
                };
                loop {
                    let hay = &b[off..off + len];
                    let Some(m) = find(hay, st) else {
                        if len > 0 {
                            next.push(Ok((off, len)));
                        }
                        break;
                    };
                    if m > 0 {
                        next.push(Ok((off, m)));
                    }
                    next.push(Err(sid));
                    let consumed = m + st.len();
                    off += consumed;
                    len -= consumed;
                    if len == 0 {
                        break;
                    }
                }
            }
            frags = next;
        }
        let mut out = vec![];
        if self.add_bos {
            out.push(self.bos);
        }
        for f in frags {
            match f {
                Ok((o, l)) => out.extend(self.encode_text(&b[o..o + l])),
                Err(id) => out.push(id),
            }
        }
        out
    }

    /// Token text as bytes (byte tokens <0xNN> give their byte), as llama_token_to_piece without special
    /// rendering for byte tokens.
    pub fn piece(&self, id: i32) -> Vec<u8> {
        let i = id as usize;
        if self.types[i] == TYPE_BYTE {
            if let Ok(v) = u8::from_str_radix(&self.tokens[i][3..5], 16) {
                return vec![v];
            }
        }
        self.tokens[i].as_bytes().to_vec()
    }
}

fn find(h: &[u8], n: &[u8]) -> Option<usize> {
    if n.len() > h.len() {
        return None;
    }
    (0..=h.len() - n.len()).find(|&i| &h[i..i + n.len()] == n)
}
