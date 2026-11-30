//! Port of Google SentencePiece (the version vendored by RTranslator,
//! `niedev/sentencepiece`): model loading, normalization, Unigram / BPE /
//! Word / Char encoding with byte fallback, and decoding.
//!
//! Behaviour follows `sentencepiece_processor.cc`, `normalizer.cc`,
//! `unigram_model.cc` (optimized encoder), `bpe_model.cc`, `char_model.cc`,
//! `word_model.cc` and `model_interface.cc` line by line. Inputs are byte
//! strings, exactly like the C++ API.

mod darts;
pub mod normalizer;
mod trie;
pub mod utf8;

use crate::proto::{ProtoError, Reader};
use normalizer::{Normalizer, NormalizerSpec, SPACE_SYMBOL};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::sync::Arc;
use trie::Trie;

const DEFAULT_UNKNOWN_SYMBOL: &[u8] = " \u{2047} ".as_bytes();
const REPLACEMENT_CHARACTER: &[u8] = b"\xEF\xBF\xBD";
const UNK_PENALTY: f32 = 10.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PieceType {
    Normal = 1,
    Unknown = 2,
    Control = 3,
    UserDefined = 4,
    Unused = 5,
    Byte = 6,
}

impl PieceType {
    fn from_i32(v: i32) -> Result<Self, String> {
        Ok(match v {
            1 => PieceType::Normal,
            2 => PieceType::Unknown,
            3 => PieceType::Control,
            4 => PieceType::UserDefined,
            5 => PieceType::Unused,
            6 => PieceType::Byte,
            _ => return Err(format!("invalid piece type {v}")),
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelType {
    Unigram,
    Bpe,
    Word,
    Char,
}

#[derive(Clone, Debug)]
pub struct Piece {
    pub piece: Vec<u8>,
    pub score: f32,
    pub kind: PieceType,
}

#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    Proto(ProtoError),
    Model(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Io(e) => write!(f, "{e}"),
            Error::Proto(e) => write!(f, "{e}"),
            Error::Model(e) => write!(f, "{e}"),
        }
    }
}
impl std::error::Error for Error {}
impl From<ProtoError> for Error {
    fn from(e: ProtoError) -> Self {
        Error::Proto(e)
    }
}

struct TrainerSpec {
    model_type: ModelType,
    byte_fallback: bool,
    treat_whitespace_as_suffix: bool,
    unk_surface: Option<Vec<u8>>,
    unk_piece: Option<Vec<u8>>,
    eos_piece: Option<Vec<u8>>,
}

pub struct SentencePieceProcessor {
    pieces: Vec<Piece>,
    piece_to_id: HashMap<Vec<u8>, i32>,
    reserved_id_map: HashMap<Vec<u8>, i32>,
    unk_id: i32,
    model_type: ModelType,
    byte_fallback: bool,
    unk_surface: Vec<u8>,
    norm_spec: NormalizerSpec,
    normalizer: Normalizer,
    denormalizer: Option<Normalizer>,
    /// User-defined symbols (None when there are none, like the C++
    /// PrefixMatcher with a null trie).
    matcher: Option<Arc<Trie>>,
    /// Unigram vocabulary trie.
    trie: Option<Trie>,
    min_score: f32,
    max_score: f32,
    byte_ids: [i32; 256],
    unk_piece: Vec<u8>,
    eos_piece: Vec<u8>,
}

fn parse_normalizer_spec(buf: &[u8]) -> Result<NormalizerSpec, Error> {
    let mut s = NormalizerSpec::default();
    for f in Reader::new(buf) {
        let (n, v) = f?;
        match n {
            1 => s.name = v.as_str(),
            2 => s.precompiled_charsmap = v.as_bytes().to_vec(),
            3 => s.add_dummy_prefix = v.as_bool(),
            4 => s.remove_extra_whitespaces = v.as_bool(),
            5 => s.escape_whitespaces = v.as_bool(),
            _ => {}
        }
    }
    Ok(s)
}

fn parse_trainer_spec(buf: &[u8]) -> Result<TrainerSpec, Error> {
    let mut t = TrainerSpec { model_type: ModelType::Unigram, byte_fallback: false, treat_whitespace_as_suffix: false, unk_surface: None, unk_piece: None, eos_piece: None };
    for f in Reader::new(buf) {
        let (n, v) = f?;
        match n {
            3 => {
                t.model_type = match v.as_i32() {
                    1 => ModelType::Unigram,
                    2 => ModelType::Bpe,
                    3 => ModelType::Word,
                    4 => ModelType::Char,
                    x => return Err(Error::Model(format!("unknown model_type {x}"))),
                }
            }
            24 => t.treat_whitespace_as_suffix = v.as_bool(),
            35 => t.byte_fallback = v.as_bool(),
            44 => t.unk_surface = Some(v.as_bytes().to_vec()),
            45 => t.unk_piece = Some(v.as_bytes().to_vec()).filter(|p| !p.is_empty()),
            47 => t.eos_piece = Some(v.as_bytes().to_vec()).filter(|p| !p.is_empty()),
            _ => {}
        }
    }
    Ok(t)
}

fn parse_piece(buf: &[u8]) -> Result<Piece, Error> {
    let mut p = Piece { piece: Vec::new(), score: 0.0, kind: PieceType::Normal };
    for f in Reader::new(buf) {
        let (n, v) = f?;
        match n {
            1 => p.piece = v.as_bytes().to_vec(),
            2 => p.score = v.as_f32(),
            3 => p.kind = PieceType::from_i32(v.as_i32()).map_err(Error::Model)?,
            _ => {}
        }
    }
    Ok(p)
}

pub fn byte_to_piece(b: u8) -> Vec<u8> {
    format!("<0x{b:02X}>").into_bytes()
}

pub fn piece_to_byte(p: &[u8]) -> Option<u8> {
    if p.len() == 6 && p.starts_with(b"<0x") && p[5] == b'>' {
        let hex = std::str::from_utf8(&p[3..5]).ok()?;
        if hex.bytes().all(|c| c.is_ascii_digit() || (b'A'..=b'F').contains(&c)) {
            return u8::from_str_radix(hex, 16).ok();
        }
    }
    None
}

#[inline]
fn one_char_len(b: u8) -> usize {
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4][(b >> 4) as usize]
}

/// `SplitIntoWords` from model_interface.cc (word model only).
fn split_into_words(text: &[u8], treat_ws_as_suffix: bool) -> Vec<(usize, usize)> {
    let mut result: Vec<(usize, usize)> = Vec::new();
    let mut begin = 0;
    let end = text.len();
    let mut in_ws_sequence = false;
    if treat_ws_as_suffix {
        if begin < end {
            result.push((begin, 0));
        }
        while begin < end {
            let mblen = one_char_len(text[begin]).min(end - begin);
            let is_ws = &text[begin..begin + mblen] == SPACE_SYMBOL;
            if is_ws {
                in_ws_sequence = true;
            } else if in_ws_sequence {
                in_ws_sequence = false;
            }
            result.last_mut().unwrap().1 += mblen;
            begin += mblen;
            if begin < end && is_ws {
                result.push((begin, 0));
            }
        }
    } else {
        while begin < end {
            let mblen = one_char_len(text[begin]).min(end - begin);
            let is_ws = &text[begin..begin + mblen] == SPACE_SYMBOL;
            if begin == 0 || is_ws {
                result.push((begin, 0));
                in_ws_sequence = true;
            }
            if in_ws_sequence && !is_ws {
                in_ws_sequence = false;
            }
            result.last_mut().unwrap().1 += mblen;
            begin += mblen;
        }
    }
    result
}

impl SentencePieceProcessor {
    pub fn load(path: impl AsRef<std::path::Path>) -> Result<Self, Error> {
        let data = std::fs::read(path).map_err(Error::Io)?;
        Self::from_serialized_proto(&data)
    }

    pub fn from_serialized_proto(data: &[u8]) -> Result<Self, Error> {
        let mut pieces = Vec::new();
        let mut trainer = None;
        let mut norm = None;
        let mut denorm = None;
        for f in Reader::new(data) {
            let (n, v) = f?;
            match n {
                1 => pieces.push(parse_piece(v.as_bytes())?),
                2 => trainer = Some(parse_trainer_spec(v.as_bytes())?),
                3 => norm = Some(parse_normalizer_spec(v.as_bytes())?),
                5 => denorm = Some(parse_normalizer_spec(v.as_bytes())?),
                _ => {}
            }
        }
        let trainer = match trainer {
            Some(t) => t,
            None => parse_trainer_spec(&[])?,
        };
        let norm_spec = norm.unwrap_or_default();

        // ModelInterface::InitializePieces
        let mut piece_to_id = HashMap::with_capacity(pieces.len());
        let mut reserved_id_map = HashMap::new();
        let mut unk_id = -1;
        let mut user_defined: Vec<(&[u8], i32)> = Vec::new();
        let mut byte_ids = [-1i32; 256];
        for (i, sp) in pieces.iter().enumerate() {
            if sp.piece.is_empty() {
                return Err(Error::Model("piece must not be empty.".into()));
            }
            let normal = matches!(sp.kind, PieceType::Normal | PieceType::UserDefined | PieceType::Unused);
            let map = if normal { &mut piece_to_id } else { &mut reserved_id_map };
            if map.insert(sp.piece.clone(), i as i32).is_some() {
                return Err(Error::Model(format!("{} is already defined.", String::from_utf8_lossy(&sp.piece))));
            }
            match sp.kind {
                PieceType::UserDefined => user_defined.push((&sp.piece, i as i32)),
                PieceType::Unknown => {
                    if unk_id >= 0 {
                        return Err(Error::Model("unk is already defined.".into()));
                    }
                    unk_id = i as i32;
                }
                PieceType::Byte => {
                    if !trainer.byte_fallback {
                        return Err(Error::Model("byte piece found although `byte_fallback` is false.".into()));
                    }
                    match piece_to_byte(&sp.piece) {
                        Some(b) => byte_ids[b as usize] = i as i32,
                        None => return Err(Error::Model("byte piece is invalid.".into())),
                    }
                }
                _ => {}
            }
        }
        if unk_id == -1 {
            return Err(Error::Model("unk is not defined.".into()));
        }
        if trainer.byte_fallback && byte_ids.iter().any(|&b| b < 0) {
            return Err(Error::Model("there are not 256 byte pieces although `byte_fallback` is true.".into()));
        }
        let matcher = if user_defined.is_empty() { None } else { Some(Arc::new(Trie::build(user_defined))) };

        let (mut min_score, mut max_score) = (0.0f32, 0.0f32);
        let mut trie = None;
        if trainer.model_type == ModelType::Unigram {
            min_score = f32::MAX;
            max_score = f32::MIN_POSITIVE; // C++ FLT_MIN
            for sp in &pieces {
                if sp.kind == PieceType::Normal {
                    min_score = min_score.min(sp.score);
                    max_score = max_score.max(sp.score);
                }
            }
            let entries: Vec<(&[u8], i32)> = piece_to_id.iter().map(|(k, &v)| (k.as_slice(), v)).collect();
            if entries.is_empty() {
                return Err(Error::Model("no pieces are loaded.".into()));
            }
            trie = Some(Trie::build(entries));
        }

        let mut normalizer = Normalizer::new(norm_spec.clone(), trainer.treat_whitespace_as_suffix).map_err(Error::Model)?;
        normalizer.set_prefix_matcher(matcher.clone());
        let denormalizer = match denorm {
            Some(d) if !d.precompiled_charsmap.is_empty() => Some(Normalizer::new(d, false).map_err(Error::Model)?),
            _ => None,
        };

        Ok(SentencePieceProcessor {
            pieces,
            piece_to_id,
            reserved_id_map,
            unk_id,
            model_type: trainer.model_type,
            byte_fallback: trainer.byte_fallback,
            unk_surface: trainer.unk_surface.clone().unwrap_or_else(|| DEFAULT_UNKNOWN_SYMBOL.to_vec()),
            unk_piece: trainer.unk_piece.clone().unwrap_or_else(|| b"<unk>".to_vec()),
            eos_piece: trainer.eos_piece.clone().unwrap_or_else(|| b"</s>".to_vec()),
            norm_spec,
            normalizer,
            denormalizer,
            matcher,
            trie,
            min_score,
            max_score,
            byte_ids,
        })
    }

    pub fn get_piece_size(&self) -> usize {
        self.pieces.len()
    }

    pub fn piece_to_id(&self, piece: &[u8]) -> i32 {
        if let Some(&id) = self.reserved_id_map.get(piece) {
            return id;
        }
        self.piece_to_id.get(piece).copied().unwrap_or(self.unk_id)
    }

    /// Returns an empty slice for out-of-range ids (the C++ version has
    /// undefined behaviour there).
    pub fn id_to_piece(&self, id: i32) -> &[u8] {
        if id < 0 {
            return &[];
        }
        self.pieces.get(id as usize).map(|p| p.piece.as_slice()).unwrap_or(&[])
    }

    fn kind(&self, id: i32) -> Option<PieceType> {
        if id < 0 {
            None
        } else {
            self.pieces.get(id as usize).map(|p| p.kind)
        }
    }

    /// PrefixMatcher::PrefixMatch: (length, found).
    fn prefix_match(&self, w: &[u8]) -> (usize, bool) {
        if let Some(m) = &self.matcher {
            let mut longest = 0;
            m.for_each_prefix(w, |l, _| longest = longest.max(l));
            if longest > 0 {
                return (longest, true);
            }
        }
        (w.len().min(one_char_len(w[0])), false)
    }

    pub fn normalize(&self, input: &[u8]) -> Vec<u8> {
        self.normalizer.normalize(input).0
    }

    /// `SentencePieceProcessor::Encode(input, &ids)`.
    pub fn encode(&self, input: &[u8]) -> Vec<i32> {
        let (normalized, _) = self.normalizer.normalize(input);
        let result = self.model_encode(&normalized);
        // PopulateSentencePieceText, keeping only the ids.
        let mut ids = Vec::with_capacity(result.len());
        let mut is_prev_unk = false;
        for &(start, len, id) in &result {
            let kind = self.kind(id);
            let is_unk = kind == Some(PieceType::Unknown);
            if kind == Some(PieceType::Control) {
                ids.push(id);
            } else if is_unk && self.byte_fallback {
                for &b in &normalized[start..start + len] {
                    ids.push(self.byte_ids[b as usize]);
                }
            } else if !(is_prev_unk && is_unk) {
                ids.push(id);
            }
            is_prev_unk = is_unk;
        }
        ids
    }

    /// `SentencePieceProcessor::eos_id()`: id of `</s>` if it is a control
    /// symbol, else -1.
    pub fn eos_id(&self) -> i32 {
        let id = self.piece_to_id(self.eos_piece.as_slice());
        if self.kind(id) == Some(PieceType::Control) {
            id
        } else {
            -1
        }
    }

    /// `SentencePieceProcessor::unk_id()`.
    pub fn unk_id(&self) -> i32 {
        let id = self.piece_to_id(self.unk_piece.as_slice());
        if self.kind(id) == Some(PieceType::Unknown) {
            id
        } else {
            -1
        }
    }

    /// Encodes and returns `(id, begin, end)` for every piece, with byte
    /// offsets into `input` as filled in by `PopulateSentencePieceText`.
    pub fn encode_with_offsets(&self, input: &[u8]) -> Vec<(i32, usize, usize)> {
        let (normalized, n2o) = self.normalizer.normalize(input);
        let result = self.model_encode(&normalized);
        let mut out: Vec<(i32, usize, usize)> = Vec::with_capacity(result.len());
        let mut consumed = 0usize;
        let mut is_prev_unk = false;
        for &(_start, len, id) in &result {
            let kind = self.kind(id);
            let is_unk = kind == Some(PieceType::Unknown);
            if kind == Some(PieceType::Control) {
                let p = n2o[consumed];
                out.push((id, p, p));
            } else {
                let orig_begin = n2o[consumed];
                let orig_end = n2o[consumed + len];
                if is_unk && self.byte_fallback {
                    let bytes = &normalized[consumed..consumed + len];
                    for (i, &b) in bytes.iter().enumerate() {
                        if i + 1 == bytes.len() {
                            out.push((self.byte_ids[b as usize], orig_begin, orig_end));
                        } else {
                            out.push((self.byte_ids[b as usize], orig_begin, orig_begin));
                        }
                    }
                } else if is_prev_unk && is_unk {
                    out.last_mut().unwrap().2 = orig_end;
                } else {
                    out.push((id, orig_begin, orig_end));
                }
                consumed += len;
            }
            is_prev_unk = is_unk;
        }
        out
    }

    /// Encodes and returns the pieces (`EncodeAsPieces`).
    pub fn encode_as_pieces(&self, input: &[u8]) -> Vec<Vec<u8>> {
        let (normalized, _) = self.normalizer.normalize(input);
        let result = self.model_encode(&normalized);
        let mut out: Vec<Vec<u8>> = Vec::new();
        let mut is_prev_unk = false;
        for &(start, len, id) in &result {
            let w = &normalized[start..start + len];
            let kind = self.kind(id);
            let is_unk = kind == Some(PieceType::Unknown);
            if kind == Some(PieceType::Control) {
                out.push(w.to_vec());
            } else if is_unk && self.byte_fallback {
                for &b in w {
                    out.push(byte_to_piece(b));
                }
            } else if is_prev_unk && is_unk {
                out.last_mut().unwrap().extend_from_slice(w);
            } else {
                out.push(w.to_vec());
            }
            is_prev_unk = is_unk;
        }
        out
    }

    /// Returns `(start, len, id)` triples over `normalized`.
    fn model_encode(&self, normalized: &[u8]) -> Vec<(usize, usize, i32)> {
        if normalized.is_empty() {
            return Vec::new();
        }
        match self.model_type {
            ModelType::Unigram => self.encode_unigram(normalized),
            ModelType::Bpe => self.encode_bpe(normalized),
            ModelType::Char => {
                let mut out = Vec::new();
                let mut pos = 0;
                while pos < normalized.len() {
                    let (l, _) = self.prefix_match(&normalized[pos..]);
                    out.push((pos, l, self.piece_to_id(&normalized[pos..pos + l])));
                    pos += l;
                }
                out
            }
            ModelType::Word => split_into_words(normalized, false)
                .into_iter()
                .map(|(s, l)| (s, l, self.piece_to_id(&normalized[s..s + l])))
                .collect(),
        }
    }

    /// `unigram::Model::EncodeOptimized`. The C++ code mixes float and
    /// double arithmetic; it is reproduced exactly so ties resolve the same.
    fn encode_unigram(&self, normalized: &[u8]) -> Vec<(usize, usize, i32)> {
        #[derive(Clone, Copy)]
        struct Node {
            id: i32,
            score: f32,
            starts_at: i64,
        }
        let trie = self.trie.as_ref().expect("unigram trie");
        let size = normalized.len();
        let unk_score: f32 = self.min_score - UNK_PENALTY;
        let mut best = vec![Node { id: -1, score: 0.0, starts_at: -1 }; size + 1];
        let mut starts_at = 0usize;
        while starts_at < size {
            let till_here = best[starts_at].score;
            let mut has_single_node = false;
            let mblen = one_char_len(normalized[starts_at]).min(size - starts_at);
            trie.for_each_prefix(&normalized[starts_at..], |length, id| {
                let kind = self.pieces[id as usize].kind;
                if kind == PieceType::Unused {
                    return;
                }
                let key_pos = starts_at + length;
                let score: f64 = if kind == PieceType::UserDefined {
                    (length as f32 * self.max_score) as f64 - 0.1
                } else {
                    self.pieces[id as usize].score as f64
                };
                let cand = score + till_here as f64;
                let t = &mut best[key_pos];
                if t.starts_at == -1 || cand > t.score as f64 {
                    t.score = cand as f32;
                    t.starts_at = starts_at as i64;
                    t.id = id;
                }
                if !has_single_node && length == mblen {
                    has_single_node = true;
                }
            });
            if !has_single_node {
                let t = &mut best[starts_at + mblen];
                let cand: f32 = unk_score + till_here;
                if t.starts_at == -1 || cand > t.score {
                    t.score = cand;
                    t.starts_at = starts_at as i64;
                    t.id = self.unk_id;
                }
            }
            starts_at += mblen;
        }
        let mut results = Vec::new();
        let mut ends_at = size;
        while ends_at > 0 {
            let n = best[ends_at];
            let s = n.starts_at as usize;
            results.push((s, ends_at - s, n.id));
            ends_at = s;
        }
        results.reverse();
        results
    }

    /// `bpe::Model::SampleEncode(normalized, alpha = 0)`.
    fn encode_bpe(&self, normalized: &[u8]) -> Vec<(usize, usize, i32)> {
        #[derive(Clone, Copy)]
        struct Symbol {
            prev: i32,
            next: i32,
            freeze: bool,
            start: usize,
            len: usize,
        }
        struct Pair {
            left: i32,
            right: i32,
            score: f32,
            size: usize,
        }
        impl PartialEq for Pair {
            fn eq(&self, o: &Self) -> bool {
                self.cmp(o) == Ordering::Equal
            }
        }
        impl Eq for Pair {}
        impl PartialOrd for Pair {
            fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
                Some(self.cmp(o))
            }
        }
        impl Ord for Pair {
            // Max-heap: higher score first, then smaller `left`.
            fn cmp(&self, o: &Self) -> Ordering {
                if self.score < o.score || (self.score == o.score && self.left > o.left) {
                    Ordering::Less
                } else if o.score < self.score || (o.score == self.score && o.left > self.left) {
                    Ordering::Greater
                } else {
                    Ordering::Equal
                }
            }
        }

        let mut symbols: Vec<Symbol> = Vec::with_capacity(normalized.len());
        let mut pos = 0;
        let mut index = 0i32;
        while pos < normalized.len() {
            let (mblen, freeze) = self.prefix_match(&normalized[pos..]);
            let prev = if index == 0 { -1 } else { index - 1 };
            pos += mblen;
            let next = if pos >= normalized.len() { -1 } else { index + 1 };
            symbols.push(Symbol { prev, next, freeze, start: pos - mblen, len: mblen });
            index += 1;
        }
        if symbols.is_empty() {
            return Vec::new();
        }

        let mut agenda: BinaryHeap<Pair> = BinaryHeap::new();
        // rev_merge: piece -> (left piece, right piece), only for UNUSED pieces.
        let mut rev_merge: HashMap<Vec<u8>, ((usize, usize), (usize, usize))> = HashMap::new();

        let maybe_add = |symbols: &Vec<Symbol>,
                         agenda: &mut BinaryHeap<Pair>,
                         rev_merge: &mut HashMap<Vec<u8>, ((usize, usize), (usize, usize))>,
                         left: i32,
                         right: i32| {
            if left == -1 || right == -1 {
                return;
            }
            let (l, r) = (symbols[left as usize], symbols[right as usize]);
            if l.freeze || r.freeze {
                return;
            }
            let piece = &normalized[l.start..l.start + l.len + r.len];
            let Some(&id) = self.piece_to_id.get(piece) else { return };
            agenda.push(Pair { left, right, score: self.pieces[id as usize].score, size: piece.len() });
            if self.pieces[id as usize].kind == PieceType::Unused {
                rev_merge.insert(piece.to_vec(), ((l.start, l.len), (r.start, r.len)));
            }
        };

        for i in 1..symbols.len() {
            maybe_add(&symbols, &mut agenda, &mut rev_merge, i as i32 - 1, i as i32);
        }

        while let Some(top) = agenda.pop() {
            let (li, ri) = (top.left as usize, top.right as usize);
            if symbols[li].len == 0 || symbols[ri].len == 0 || symbols[li].len + symbols[ri].len != top.size {
                continue;
            }
            symbols[li].len += symbols[ri].len;
            symbols[li].next = symbols[ri].next;
            if symbols[ri].next >= 0 {
                let n = symbols[ri].next as usize;
                symbols[n].prev = top.left;
            }
            symbols[ri].len = 0;
            let prev = symbols[li].prev;
            maybe_add(&symbols, &mut agenda, &mut rev_merge, prev, top.left);
            let next = symbols[li].next;
            maybe_add(&symbols, &mut agenda, &mut rev_merge, top.left, next);
        }

        let mut output = Vec::new();
        fn resegment(
            sp: &SentencePieceProcessor,
            normalized: &[u8],
            rev_merge: &HashMap<Vec<u8>, ((usize, usize), (usize, usize))>,
            start: usize,
            len: usize,
            out: &mut Vec<(usize, usize, i32)>,
        ) {
            let w = &normalized[start..start + len];
            let id = sp.piece_to_id(w);
            if id == -1 || sp.kind(id) != Some(PieceType::Unused) {
                out.push((start, len, id));
                return;
            }
            match rev_merge.get(w) {
                None => out.push((start, len, id)),
                Some(&((ls, ll), (rs, rl))) => {
                    resegment(sp, normalized, rev_merge, ls, ll, out);
                    resegment(sp, normalized, rev_merge, rs, rl, out);
                }
            }
        }
        let mut index = 0i32;
        while index != -1 {
            let s = symbols[index as usize];
            resegment(self, normalized, &rev_merge, s.start, s.len, &mut output);
            index = s.next;
        }
        output
    }

    /// `SentencePieceProcessor::Decode(ids)`.
    pub fn decode(&self, ids: &[i32]) -> Vec<u8> {
        let pieces: Vec<&[u8]> = ids.iter().map(|&id| self.id_to_piece(id)).collect();
        self.decode_pieces(&pieces)
    }

    /// `SentencePieceProcessor::Decode(pieces)`.
    pub fn decode_pieces(&self, pieces: &[&[u8]]) -> Vec<u8> {
        let ids: Vec<i32> = pieces.iter().map(|p| self.piece_to_id(p)).collect();
        let mut text: Vec<u8> = Vec::new();

        let process_bytes = |text: &mut Vec<u8>, begin: usize, end: usize| {
            if begin >= end {
                return;
            }
            let bytes: Vec<u8> = (begin..end).map(|i| piece_to_byte(pieces[i]).unwrap_or(0)).collect();
            let mut offset = 0;
            while offset < bytes.len() {
                let (valid, consumed) = utf8::is_valid_decode(&bytes[offset..]);
                if !valid {
                    text.extend_from_slice(REPLACEMENT_CHARACTER);
                } else {
                    text.extend_from_slice(&bytes[offset..offset + consumed]);
                }
                offset += consumed;
            }
        };

        let decode_piece = |piece: &[u8], id: i32, is_bos_ws: bool| -> (Vec<u8>, bool) {
            match self.kind(id) {
                Some(PieceType::Control) => return (Vec::new(), false),
                Some(PieceType::Unknown) => {
                    return if self.id_to_piece(id) == piece {
                        (self.unk_surface.clone(), false)
                    } else {
                        (piece.to_vec(), false)
                    };
                }
                _ => {}
            }
            let mut piece = piece;
            let mut has_bos_ws = false;
            if is_bos_ws && (self.norm_spec.add_dummy_prefix || self.norm_spec.remove_extra_whitespaces) {
                if piece.starts_with(SPACE_SYMBOL) {
                    piece = &piece[SPACE_SYMBOL.len()..];
                    has_bos_ws = true;
                }
                if self.norm_spec.remove_extra_whitespaces {
                    has_bos_ws = false;
                }
            }
            (replace_space_symbol(piece), has_bos_ws)
        };

        let mut byte_start = 0;
        let mut is_bos_ws = true;
        let mut bos_ws_seen = false;
        for (i, (&piece, &id)) in pieces.iter().zip(&ids).enumerate() {
            if self.kind(id) != Some(PieceType::Byte) {
                process_bytes(&mut text, byte_start, i);
                if bos_ws_seen || !text.is_empty() {
                    is_bos_ws = false;
                }
                byte_start = i + 1;
                let (decoded, seen) = decode_piece(piece, id, is_bos_ws);
                bos_ws_seen = seen;
                text.extend_from_slice(&decoded);
            }
        }
        process_bytes(&mut text, byte_start, pieces.len());

        if let Some(d) = &self.denormalizer {
            text = d.normalize(&text).0;
        }
        text
    }
}

fn replace_space_symbol(s: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len());
    let mut i = 0;
    while i < s.len() {
        if s[i..].starts_with(SPACE_SYMBOL) {
            out.push(b' ');
            i += SPACE_SYMBOL.len();
        } else {
            out.push(s[i]);
            i += 1;
        }
    }
    out
}
