//! Port of fastText inference (the `niedev/fastText` fork used by
//! RTranslator's `FastTextWrapper.cpp`): model loading (dense and
//! product-quantized `.bin`/`.ftz`), tokenization, subword hashing and
//! supervised prediction with softmax, hierarchical softmax, one-vs-all
//! and negative-sampling losses.
//!
//! Floating-point operations follow the C++ code's evaluation order and
//! float/double promotions so scores match bit for bit.

use std::io;

const MAGIC: i32 = 793712314;
const VERSION: i32 = 12;
const EOS: &[u8] = b"</s>";
const BOW: &[u8] = b"<";
const EOW: &[u8] = b">";
const LABEL_PREFIX: &[u8] = b"__label__";
const KSUB: usize = 256;
const SIGMOID_TABLE_SIZE: usize = 512;
const MAX_SIGMOID: i32 = 8;

/// `c + a * b` the way the base's NDK build evaluates it: clang
/// (`-ffp-contract=on`, the NDK default) fuses it into one FMA on arm64,
/// while the armv7/x86 NDK baselines have no FMA. The `fp-contract` /
/// `no-fp-contract` features force either behaviour (used by tests).
#[inline(always)]
fn fmadd(a: f32, b: f32, c: f32) -> f32 {
    if cfg!(feature = "no-fp-contract") {
        c + a * b
    } else if cfg!(any(feature = "fp-contract", target_arch = "aarch64")) {
        a.mul_add(b, c)
    } else {
        c + a * b
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Loss {
    Hs,
    Ns,
    Softmax,
    Ova,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ModelName {
    Cbow,
    Sg,
    Sup,
}

#[derive(Clone, Debug)]
pub struct Args {
    pub dim: i32,
    pub ws: i32,
    pub epoch: i32,
    pub min_count: i32,
    pub neg: i32,
    pub word_ngrams: i32,
    pub loss: Loss,
    pub model: ModelName,
    pub bucket: i32,
    pub minn: i32,
    pub maxn: i32,
    pub lr_update_rate: i32,
    pub t: f64,
}

struct Cursor<'a> {
    b: &'a [u8],
    p: usize,
}

fn eof() -> io::Error {
    io::Error::new(io::ErrorKind::UnexpectedEof, "fastText model is truncated")
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> io::Result<&'a [u8]> {
        let end = self.p.checked_add(n).ok_or_else(eof)?;
        let s = self.b.get(self.p..end).ok_or_else(eof)?;
        self.p = end;
        Ok(s)
    }
    fn i32(&mut self) -> io::Result<i32> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn i64(&mut self) -> io::Result<i64> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn f64(&mut self) -> io::Result<f64> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn u8(&mut self) -> io::Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn f32s(&mut self, n: usize) -> io::Result<Vec<f32>> {
        let bytes = self.take(n.checked_mul(4).ok_or_else(eof)?)?;
        Ok(bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
    }
}

fn bad(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.to_string())
}

// ---------------------------------------------------------------------------
// Matrices
// ---------------------------------------------------------------------------

struct ProductQuantizer {
    nsubq: usize,
    dsub: usize,
    lastdsub: usize,
    centroids: Vec<f32>,
}

impl ProductQuantizer {
    fn load(c: &mut Cursor) -> io::Result<Self> {
        let dim = c.i32()?;
        let nsubq = c.i32()?;
        let dsub = c.i32()?;
        let lastdsub = c.i32()?;
        if dim < 0 || nsubq <= 0 || dsub < 0 || lastdsub < 0 {
            return Err(bad("invalid product quantizer"));
        }
        let centroids = c.f32s(dim as usize * KSUB)?;
        Ok(ProductQuantizer { nsubq: nsubq as usize, dsub: dsub as usize, lastdsub: lastdsub as usize, centroids })
    }

    #[inline]
    fn centroids(&self, m: usize, i: u8) -> &[f32] {
        let start = if m == self.nsubq - 1 {
            m * KSUB * self.dsub + i as usize * self.lastdsub
        } else {
            (m * KSUB + i as usize) * self.dsub
        };
        &self.centroids[start..]
    }

    fn mulcode(&self, x: &[f32], codes: &[u8], t: usize, alpha: f32) -> f32 {
        let mut res = 0.0f32;
        let mut d = self.dsub;
        let code = &codes[self.nsubq * t..];
        for m in 0..self.nsubq {
            let c = self.centroids(m, code[m]);
            if m == self.nsubq - 1 {
                d = self.lastdsub;
            }
            for n in 0..d {
                res = fmadd(x[m * self.dsub + n], c[n], res);
            }
        }
        res * alpha
    }

    fn addcode(&self, x: &mut [f32], codes: &[u8], t: usize, alpha: f32) {
        let mut d = self.dsub;
        let code = &codes[self.nsubq * t..];
        for m in 0..self.nsubq {
            let c = self.centroids(m, code[m]);
            if m == self.nsubq - 1 {
                d = self.lastdsub;
            }
            for n in 0..d {
                x[m * self.dsub + n] = fmadd(alpha, c[n], x[m * self.dsub + n]);
            }
        }
    }
}

enum Matrix {
    Dense { m: usize, n: usize, data: Vec<f32> },
    Quant { m: usize, n: usize, codes: Vec<u8>, pq: ProductQuantizer, norm: Option<(Vec<u8>, ProductQuantizer)> },
}

impl Matrix {
    fn load_dense(c: &mut Cursor) -> io::Result<Self> {
        let m = c.i64()?;
        let n = c.i64()?;
        if m < 0 || n < 0 {
            return Err(bad("invalid matrix size"));
        }
        let (m, n) = (m as usize, n as usize);
        let data = c.f32s(m.checked_mul(n).ok_or_else(|| bad("matrix too large"))?)?;
        Ok(Matrix::Dense { m, n, data })
    }

    fn load_quant(c: &mut Cursor) -> io::Result<Self> {
        let qnorm = c.u8()? != 0;
        let m = c.i64()?;
        let n = c.i64()?;
        let codesize = c.i32()?;
        if m < 0 || n < 0 || codesize < 0 {
            return Err(bad("invalid quantized matrix"));
        }
        let codes = c.take(codesize as usize)?.to_vec();
        let pq = ProductQuantizer::load(c)?;
        let norm = if qnorm {
            let norm_codes = c.take(m as usize)?.to_vec();
            Some((norm_codes, ProductQuantizer::load(c)?))
        } else {
            None
        };
        if codes.len() < m as usize * pq.nsubq {
            return Err(bad("quantized matrix codes are truncated"));
        }
        Ok(Matrix::Quant { m: m as usize, n: n as usize, codes, pq, norm })
    }

    fn rows(&self) -> usize {
        match self {
            Matrix::Dense { m, .. } | Matrix::Quant { m, .. } => *m,
        }
    }

    fn cols(&self) -> usize {
        match self {
            Matrix::Dense { n, .. } | Matrix::Quant { n, .. } => *n,
        }
    }

    fn quant_norm(norm: &Option<(Vec<u8>, ProductQuantizer)>, i: usize) -> f32 {
        match norm {
            Some((codes, npq)) => npq.centroids(0, codes[i])[0],
            None => 1.0,
        }
    }

    fn dot_row(&self, vec: &[f32], i: usize) -> Result<f32, String> {
        match self {
            Matrix::Dense { n, data, .. } => {
                let row = &data[i * n..(i + 1) * n];
                let mut d = 0.0f32;
                for j in 0..*n {
                    d = fmadd(row[j], vec[j], d);
                }
                if d.is_nan() {
                    return Err("Encountered NaN.".into());
                }
                Ok(d)
            }
            Matrix::Quant { codes, pq, norm, .. } => Ok(pq.mulcode(vec, codes, i, Self::quant_norm(norm, i))),
        }
    }

    fn add_row_to_vector(&self, x: &mut [f32], i: usize) {
        match self {
            Matrix::Dense { n, data, .. } => {
                let row = &data[i * n..(i + 1) * n];
                for j in 0..*n {
                    x[j] += row[j];
                }
            }
            Matrix::Quant { codes, pq, norm, .. } => pq.addcode(x, codes, i, Self::quant_norm(norm, i)),
        }
    }

    /// `averageRowsToVector` (generic, non-SIMD path; the ARM build of the
    /// base app uses this path).
    fn average_rows(&self, x: &mut [f32], rows: &[i32]) {
        x.iter_mut().for_each(|v| *v = 0.0);
        for &r in rows {
            self.add_row_to_vector(x, r as usize);
        }
        let a = (1.0f64 / rows.len() as f64) as f32;
        x.iter_mut().for_each(|v| *v *= a);
    }
}

// ---------------------------------------------------------------------------
// Dictionary
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum EntryType {
    Word,
    Label,
}

struct Entry {
    word: Vec<u8>,
    count: i64,
    kind: EntryType,
    subwords: Vec<i32>,
}

struct Dictionary {
    words: Vec<Entry>,
    word2int: Vec<i32>,
    nwords: i32,
    nlabels: i32,
    pruneidx_size: i64,
    pruneidx: std::collections::HashMap<i32, i32>,
    bucket: i32,
    minn: i32,
    maxn: i32,
    word_ngrams: i32,
}

/// FNV-1a over sign-extended bytes, as in `Dictionary::hash`.
pub fn hash(s: &[u8]) -> u32 {
    let mut h: u32 = 2166136261;
    for &b in s {
        h ^= b as i8 as i32 as u32;
        h = h.wrapping_mul(16777619);
    }
    h
}

impl Dictionary {
    fn load(c: &mut Cursor, args: &Args) -> io::Result<Self> {
        let size = c.i32()?;
        let nwords = c.i32()?;
        let nlabels = c.i32()?;
        let _ntokens = c.i64()?;
        let pruneidx_size = c.i64()?;
        if size < 0 || nwords < 0 || nlabels < 0 || nwords as i64 + nlabels as i64 > size as i64 {
            return Err(bad("invalid dictionary header"));
        }
        let mut words = Vec::with_capacity(size as usize);
        for _ in 0..size {
            let start = c.p;
            let nul = c.b[start..].iter().position(|&b| b == 0).ok_or_else(eof)?;
            let word = c.take(nul)?.to_vec();
            c.take(1)?;
            let count = c.i64()?;
            let kind = if c.u8()? == 1 { EntryType::Label } else { EntryType::Word };
            words.push(Entry { word, count, kind, subwords: Vec::new() });
        }
        let mut pruneidx = std::collections::HashMap::new();
        for _ in 0..pruneidx_size.max(0) {
            let first = c.i32()?;
            let second = c.i32()?;
            pruneidx.insert(first, second);
        }
        let mut d = Dictionary {
            words,
            word2int: Vec::new(),
            nwords,
            nlabels,
            pruneidx_size,
            pruneidx,
            bucket: args.bucket,
            minn: args.minn,
            maxn: args.maxn,
            word_ngrams: args.word_ngrams,
        };
        // initNgrams
        for i in 0..d.words.len() {
            let mut sub = vec![i as i32];
            if d.words[i].word != EOS {
                let mut w = BOW.to_vec();
                w.extend_from_slice(&d.words[i].word);
                w.extend_from_slice(EOW);
                d.compute_subwords(&w, &mut sub);
            }
            d.words[i].subwords = sub;
        }
        let word2intsize = (size as f64 / 0.7).ceil() as i32;
        d.word2int = vec![-1; word2intsize.max(1) as usize];
        for i in 0..d.words.len() {
            let h = hash(&d.words[i].word);
            let slot = d.find(&d.words[i].word, h);
            d.word2int[slot] = i as i32;
        }
        Ok(d)
    }

    fn find(&self, w: &[u8], h: u32) -> usize {
        let n = self.word2int.len() as u32;
        let mut id = (h % n) as usize;
        while self.word2int[id] != -1 && self.words[self.word2int[id] as usize].word != w {
            id = (id + 1) % self.word2int.len();
        }
        id
    }

    fn get_id(&self, w: &[u8], h: u32) -> i32 {
        self.word2int[self.find(w, h)]
    }

    fn push_hash(&self, hashes: &mut Vec<i32>, mut id: i32) {
        if self.pruneidx_size == 0 || id < 0 {
            return;
        }
        if self.pruneidx_size > 0 {
            match self.pruneidx.get(&id) {
                Some(&v) => id = v,
                None => return,
            }
        }
        hashes.push(self.nwords + id);
    }

    fn compute_subwords(&self, word: &[u8], ngrams: &mut Vec<i32>) {
        for i in 0..word.len() {
            if word[i] & 0xC0 == 0x80 {
                continue;
            }
            let mut ngram: Vec<u8> = Vec::new();
            let mut j = i;
            let mut n = 1;
            while j < word.len() && n <= self.maxn {
                ngram.push(word[j]);
                j += 1;
                while j < word.len() && word[j] & 0xC0 == 0x80 {
                    ngram.push(word[j]);
                    j += 1;
                }
                if n >= self.minn && !(n == 1 && (i == 0 || j == word.len())) {
                    let h = (hash(&ngram) % self.bucket as u32) as i32;
                    self.push_hash(ngrams, h);
                }
                n += 1;
            }
        }
    }

    fn add_subwords(&self, line: &mut Vec<i32>, token: &[u8], wid: i32) {
        if wid < 0 {
            if token != EOS {
                let mut concat = BOW.to_vec();
                concat.extend_from_slice(token);
                concat.extend_from_slice(EOW);
                self.compute_subwords(&concat, line);
            }
        } else if self.maxn <= 0 {
            line.push(wid);
        } else {
            line.extend_from_slice(&self.words[wid as usize].subwords);
        }
    }

    fn add_word_ngrams(&self, line: &mut Vec<i32>, hashes: &[i32], n: i32) {
        let n = n as i64;
        for i in 0..hashes.len() {
            let mut h = hashes[i] as i64 as u64;
            let mut j = i + 1;
            while j < hashes.len() && (j as i64) < i as i64 + n {
                h = h.wrapping_mul(116049371).wrapping_add(hashes[j] as i64 as u64);
                self.push_hash(line, (h % self.bucket as i64 as u64) as i32);
                j += 1;
            }
        }
    }

    /// `Dictionary::getLine(in, words, labels)` over an in-memory string.
    fn get_line(&self, text: &[u8]) -> (Vec<i32>, Vec<i32>) {
        let mut words = Vec::new();
        let mut labels = Vec::new();
        let mut word_hashes: Vec<i32> = Vec::new();
        let mut pos = 0;
        while let Some(token) = read_word(text, &mut pos) {
            let h = hash(&token);
            let wid = self.get_id(&token, h);
            let kind = if wid < 0 {
                if token.starts_with(LABEL_PREFIX) {
                    EntryType::Label
                } else {
                    EntryType::Word
                }
            } else {
                self.words[wid as usize].kind
            };
            if kind == EntryType::Word {
                self.add_subwords(&mut words, &token, wid);
                word_hashes.push(h as i32);
            } else if kind == EntryType::Label && wid >= 0 {
                labels.push(wid - self.nwords);
            }
            if token == EOS {
                break;
            }
        }
        self.add_word_ngrams(&mut words, &word_hashes, self.word_ngrams);
        (words, labels)
    }

    fn label(&self, lid: i32) -> &[u8] {
        &self.words[(lid + self.nwords) as usize].word
    }

    fn label_counts(&self) -> Vec<i64> {
        self.words.iter().filter(|e| e.kind == EntryType::Label).map(|e| e.count).collect()
    }
}

/// `Dictionary::readWord`.
fn read_word(text: &[u8], pos: &mut usize) -> Option<Vec<u8>> {
    let mut word = Vec::new();
    while *pos < text.len() {
        let c = text[*pos];
        *pos += 1;
        if matches!(c, b' ' | b'\n' | b'\r' | b'\t' | 0x0b | 0x0c | 0) {
            if word.is_empty() {
                if c == b'\n' {
                    return Some(EOS.to_vec());
                }
                continue;
            } else {
                if c == b'\n' {
                    *pos -= 1;
                }
                return Some(word);
            }
        }
        word.push(c);
    }
    if word.is_empty() {
        None
    } else {
        Some(word)
    }
}

// ---------------------------------------------------------------------------
// Losses
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct Node {
    left: i32,
    right: i32,
}

/// `std_log`: log(x + 1e-5) computed in double, returned as float.
#[inline]
fn std_log(x: f32) -> f32 {
    (x as f64 + 1e-5).ln() as f32
}

/// Min-heap on score with the push/pop behaviour of `std::push_heap` /
/// `std::pop_heap` (comparator `l.first > r.first`).
struct Heap {
    v: Vec<(f32, i32)>,
}

impl Heap {
    fn less(a: &(f32, i32), b: &(f32, i32)) -> bool {
        // comp(a, b) == a.first > b.first: "a comes before b" in max-heap terms.
        a.0 > b.0
    }
    fn push(&mut self, x: (f32, i32)) {
        self.v.push(x);
        let mut i = self.v.len() - 1;
        while i > 0 {
            let p = (i - 1) / 2;
            if Self::less(&self.v[p], &self.v[i]) {
                self.v.swap(p, i);
                i = p;
            } else {
                break;
            }
        }
    }
    fn pop(&mut self) {
        let n = self.v.len();
        self.v.swap(0, n - 1);
        self.v.pop();
        let n = self.v.len();
        let mut i = 0;
        loop {
            let l = 2 * i + 1;
            if l >= n {
                break;
            }
            let mut c = l;
            if l + 1 < n && Self::less(&self.v[l], &self.v[l + 1]) {
                c = l + 1;
            }
            if Self::less(&self.v[i], &self.v[c]) {
                self.v.swap(i, c);
                i = c;
            } else {
                break;
            }
        }
    }
    fn front(&self) -> f32 {
        self.v[0].0
    }
    fn into_sorted(mut self) -> Vec<(f32, i32)> {
        // sort_heap with comparator ">" gives descending scores.
        self.v.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        self.v
    }
}

enum LossImpl {
    Softmax,
    /// One-vs-all and negative sampling share `BinaryLogisticLoss::computeOutput`.
    Binary { t_sigmoid: Vec<f32> },
    Hs { tree: Vec<Node>, osz: usize },
}

fn sigmoid_table() -> Vec<f32> {
    (0..=SIGMOID_TABLE_SIZE)
        .map(|i| {
            let x = (i as i32 * 2 * MAX_SIGMOID) as f32 / SIGMOID_TABLE_SIZE as f32 - MAX_SIGMOID as f32;
            // std::exp(float) is expf; the rest is evaluated in double.
            (1.0f64 / (1.0f64 + (-x).exp() as f64)) as f32
        })
        .collect()
}

fn table_sigmoid(t: &[f32], x: f32) -> f32 {
    let m = MAX_SIGMOID as f32;
    if x < -m {
        0.0
    } else if x > m {
        1.0
    } else {
        let i = ((x + m) * SIGMOID_TABLE_SIZE as f32 / m / 2.0) as i64;
        t[i as usize]
    }
}

fn build_tree(counts: &[i64]) -> Vec<Node> {
    let osz = counts.len();
    if osz == 0 {
        return Vec::new();
    }
    let mut parent = vec![-1i32; 2 * osz - 1];
    let mut count = vec![1e15 as i64; 2 * osz - 1];
    let mut nodes = vec![Node { left: -1, right: -1 }; 2 * osz - 1];
    count[..osz].copy_from_slice(counts);
    let mut leaf = osz as i64 - 1;
    let mut node = osz;
    for i in osz..2 * osz - 1 {
        let mut mini = [0usize; 2];
        for m in mini.iter_mut() {
            if leaf >= 0 && count[leaf as usize] < count[node] {
                *m = leaf as usize;
                leaf -= 1;
            } else {
                *m = node;
                node += 1;
            }
        }
        nodes[i] = Node { left: mini[0] as i32, right: mini[1] as i32 };
        count[i] = count[mini[0]] + count[mini[1]];
        parent[mini[0]] = i as i32;
        parent[mini[1]] = i as i32;
    }
    nodes
}

// ---------------------------------------------------------------------------
// Model
// ---------------------------------------------------------------------------

pub struct FastText {
    pub args: Args,
    dict: Dictionary,
    input: Matrix,
    output: Matrix,
    loss: LossImpl,
}

impl FastText {
    pub fn load(path: impl AsRef<std::path::Path>) -> io::Result<Self> {
        let data = std::fs::read(path)?;
        Self::from_bytes(&data)
    }

    pub fn from_bytes(data: &[u8]) -> io::Result<Self> {
        let mut c = Cursor { b: data, p: 0 };
        if c.i32()? != MAGIC {
            return Err(bad("has wrong file format!"));
        }
        let version = c.i32()?;
        if version > VERSION {
            return Err(bad("has wrong file format!"));
        }
        let dim = c.i32()?;
        let ws = c.i32()?;
        let epoch = c.i32()?;
        let min_count = c.i32()?;
        let neg = c.i32()?;
        let word_ngrams = c.i32()?;
        let loss = match c.i32()? {
            1 => Loss::Hs,
            2 => Loss::Ns,
            3 => Loss::Softmax,
            4 => Loss::Ova,
            _ => return Err(bad("Unknown loss")),
        };
        let model = match c.i32()? {
            1 => ModelName::Cbow,
            2 => ModelName::Sg,
            3 => ModelName::Sup,
            _ => return Err(bad("Unknown model")),
        };
        let bucket = c.i32()?;
        let minn = c.i32()?;
        let mut maxn = c.i32()?;
        let lr_update_rate = c.i32()?;
        let t = c.f64()?;
        if version == 11 && model == ModelName::Sup {
            maxn = 0;
        }
        if dim <= 0 || bucket < 0 {
            return Err(bad("invalid model arguments"));
        }
        let args = Args { dim, ws, epoch, min_count, neg, word_ngrams, loss, model, bucket, minn, maxn, lr_update_rate, t };
        let dict = Dictionary::load(&mut c, &args)?;

        let quant_input = c.u8()? != 0;
        let input = if quant_input { Matrix::load_quant(&mut c)? } else { Matrix::load_dense(&mut c)? };
        if !quant_input && dict.pruneidx_size >= 0 {
            return Err(bad("Invalid model file. Please download the updated model from www.fasttext.cc."));
        }
        let qout = c.u8()? != 0;
        let output = if quant_input && qout { Matrix::load_quant(&mut c)? } else { Matrix::load_dense(&mut c)? };

        if input.cols() != dim as usize || output.cols() != dim as usize {
            return Err(bad("matrix dimension mismatch"));
        }
        let loss_impl = match loss {
            Loss::Softmax => LossImpl::Softmax,
            Loss::Ns | Loss::Ova => LossImpl::Binary { t_sigmoid: sigmoid_table() },
            Loss::Hs => {
                let counts = if model == ModelName::Sup {
                    dict.label_counts()
                } else {
                    dict.words.iter().filter(|e| e.kind == EntryType::Word).map(|e| e.count).collect()
                };
                let osz = counts.len();
                if output.rows() + 1 < osz {
                    return Err(bad("output matrix too small"));
                }
                LossImpl::Hs { tree: build_tree(&counts), osz }
            }
        };
        if model == ModelName::Sup && dict.nlabels as usize > output.rows() && loss != Loss::Hs {
            return Err(bad("output matrix too small"));
        }
        Ok(FastText { args, dict, input, output, loss: loss_impl })
    }

    pub fn nlabels(&self) -> i32 {
        self.dict.nlabels
    }

    /// `FastText::predictLine` on a single string. Returns `(probability,
    /// label)` pairs, best first.
    pub fn predict_line(&self, text: &[u8], k: i32, threshold: f32) -> Result<Vec<(f32, String)>, String> {
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let (words, _labels) = self.dict.get_line(text);
        let preds = self.predict(k, &words, threshold)?;
        Ok(preds
            .into_iter()
            .map(|(s, id)| (s.exp(), String::from_utf8_lossy(self.dict.label(id)).into_owned()))
            .collect())
    }

    /// `FastText::predict`: log-probabilities and label ids.
    pub fn predict(&self, k: i32, words: &[i32], threshold: f32) -> Result<Vec<(f32, i32)>, String> {
        if words.is_empty() {
            return Ok(Vec::new());
        }
        if self.args.model != ModelName::Sup {
            return Err("Model needs to be supervised for prediction!".into());
        }
        if k <= 0 {
            return Err("k needs to be 1 or higher!".into());
        }
        let k = k as usize;
        let mut hidden = vec![0.0f32; self.args.dim as usize];
        self.input.average_rows(&mut hidden, words);
        let mut heap = Heap { v: Vec::with_capacity(k + 1) };
        match &self.loss {
            LossImpl::Hs { tree, osz } => {
                if *osz > 0 {
                    self.dfs(tree, *osz, k, threshold, 2 * osz - 2, 0.0, &mut heap, &hidden)?;
                }
            }
            LossImpl::Softmax | LossImpl::Binary { .. } => {
                let osz = self.dict.nlabels as usize;
                let mut output = vec![0.0f32; osz];
                for (i, o) in output.iter_mut().enumerate() {
                    *o = self.output.dot_row(&hidden, i)?;
                }
                match &self.loss {
                    LossImpl::Softmax => {
                        let mut max = output[0];
                        let mut z = 0.0f32;
                        for &o in &output {
                            max = if o > max { o } else { max };
                        }
                        for o in output.iter_mut() {
                            *o = (*o - max).exp();
                            z += *o;
                        }
                        for o in output.iter_mut() {
                            *o /= z;
                        }
                    }
                    LossImpl::Binary { t_sigmoid } => {
                        for o in output.iter_mut() {
                            *o = table_sigmoid(t_sigmoid, *o);
                        }
                    }
                    LossImpl::Hs { .. } => unreachable!(),
                }
                for (i, &o) in output.iter().enumerate() {
                    if o < threshold {
                        continue;
                    }
                    if heap.v.len() == k && std_log(o) < heap.front() {
                        continue;
                    }
                    heap.push((std_log(o), i as i32));
                    if heap.v.len() > k {
                        heap.pop();
                    }
                }
            }
        }
        Ok(heap.into_sorted())
    }

    #[allow(clippy::too_many_arguments)]
    fn dfs(
        &self,
        tree: &[Node],
        osz: usize,
        k: usize,
        threshold: f32,
        node: usize,
        score: f32,
        heap: &mut Heap,
        hidden: &[f32],
    ) -> Result<(), String> {
        if score < std_log(threshold) {
            return Ok(());
        }
        if heap.v.len() == k && score < heap.front() {
            return Ok(());
        }
        let n = tree[node];
        if n.left == -1 && n.right == -1 {
            heap.push((score, node as i32));
            if heap.v.len() > k {
                heap.pop();
            }
            return Ok(());
        }
        let f = self.output.dot_row(hidden, node - osz)?;
        // f = 1. / (1 + std::exp(-f)): expf, then a double division.
        let f = (1.0f64 / (1.0f32 + (-f).exp()) as f64) as f32;
        self.dfs(tree, osz, k, threshold, n.left as usize, score + std_log((1.0f64 - f as f64) as f32), heap, hidden)?;
        self.dfs(tree, osz, k, threshold, n.right as usize, score + std_log(f), heap, hidden)?;
        Ok(())
    }
}

