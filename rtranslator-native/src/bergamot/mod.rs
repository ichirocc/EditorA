//! Port of bergamot-translator's blocking service as used by RTranslator's
//! `BergamotTranslator.cpp`: text processing (sentence splitting,
//! tokenization with byte ranges, long-sentence wrapping), the batching
//! pool, response assembly (source gaps preserved), pivoting through
//! English, and the per-language model cache.

pub mod ssplit;
mod ucd;

use crate::marian::model::Model;
use crate::marian::search::{search, SearchOptions};
use crate::marian::shortlist::Shortlist;
use crate::marian::yaml::Yaml;
use crate::sentencepiece::SentencePieceProcessor;
use ssplit::{SentenceSplitter, SplitMode};
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};

/// Text plus sentence byte ranges; everything between sentences is a gap.
#[derive(Clone, Debug, Default)]
pub struct AnnotatedText {
    pub text: Vec<u8>,
    pub sentences: Vec<(usize, usize)>,
}

impl AnnotatedText {
    pub fn gap(&self, i: usize) -> &[u8] {
        let start = if i == 0 { 0 } else { self.sentences[i - 1].1 };
        let end = if i < self.sentences.len() { self.sentences[i].0 } else { self.text.len() };
        &self.text[start..end]
    }
}

pub struct TranslationModel {
    model: Model,
    src_vocab: Arc<SentencePieceProcessor>,
    trg_vocab: Arc<SentencePieceProcessor>,
    shared_vocab: bool,
    shortlist: Option<Shortlist>,
    splitter: SentenceSplitter,
    split_mode: SplitMode,
    max_length_break: usize,
    mini_batch_words: usize,
    search: SearchOptions,
    src_eos: u32,
    trg_eos: u32,
    trg_unk: Option<u32>,
}

fn opt_bool(s: Option<&str>, default: bool) -> bool {
    match s {
        Some("true") | Some("1") => true,
        Some("false") | Some("0") => false,
        _ => default,
    }
}

impl TranslationModel {
    /// Builds a model from a bergamot YAML config (`parseOptionsFromString`).
    pub fn from_config(config: &str) -> Result<TranslationModel, String> {
        let y = Yaml::parse(config);
        let models = y.list("models");
        let vocabs = y.list("vocabs");
        let model_path = models.first().ok_or("config has no models")?;
        if vocabs.is_empty() {
            return Err("config has no vocabs".into());
        }
        let beam = y.get("beam-size").and_then(|v| v.parse::<usize>().ok()).unwrap_or(1);
        if beam != 1 {
            return Err(format!("beam-size {beam} is not supported (RTranslator uses 1)"));
        }
        let gemm = y.get("gemm-precision").unwrap_or("float32").to_string();
        if !gemm.starts_with("int8") {
            return Err(format!("gemm-precision '{gemm}' is not supported; intgemm models are required"));
        }
        let skip_cost = opt_bool(y.get("skip-cost"), false);
        let model = Model::load(model_path, &gemm, skip_cost).map_err(|e| e.to_string())?;
        let src_path = &vocabs[0];
        let trg_path = vocabs.get(1).unwrap_or(&vocabs[0]);
        let src_vocab = Arc::new(SentencePieceProcessor::load(src_path).map_err(|e| format!("{src_path}: {e}"))?);
        let shared_vocab = src_path == trg_path;
        let trg_vocab = if shared_vocab {
            src_vocab.clone()
        } else {
            Arc::new(SentencePieceProcessor::load(trg_path).map_err(|e| format!("{trg_path}: {e}"))?)
        };
        let sl = y.list("shortlist");
        let shortlist = match sl.first() {
            Some(p) if !p.is_empty() => Some(Shortlist::load(p)?),
            _ => None,
        };
        let split_mode = SplitMode::from_name(y.get("ssplit-mode").unwrap_or("paragraph")).ok_or("Unknown ssplitmode")?;
        let mut splitter = SentenceSplitter::new();
        if let Some(p) = y.get("ssplit-prefix-file").filter(|p| !p.is_empty()) {
            let text = std::fs::read_to_string(p).map_err(|e| format!("{p}: {e}"))?;
            splitter.load_from_serialized(&text);
        }
        let max_length_break = y.get("max-length-break").and_then(|v| v.parse().ok()).unwrap_or(128usize);
        let mini_batch_words = y.get("mini-batch-words").and_then(|v| v.parse().ok()).unwrap_or(1024usize);
        let max_length_factor = y.get("max-length-factor").and_then(|v| v.parse().ok()).unwrap_or(3.0f32);
        let allow_unk = opt_bool(y.get("allow-unk"), false);
        let src_eos = src_vocab.eos_id();
        let trg_eos = trg_vocab.eos_id();
        if src_eos < 0 || trg_eos < 0 {
            return Err("vocabulary has no </s> control symbol".into());
        }
        let trg_unk = Some(trg_vocab.unk_id()).filter(|&u| u >= 0).map(|u| u as u32);
        Ok(TranslationModel {
            model,
            src_vocab,
            trg_vocab,
            shared_vocab,
            shortlist,
            splitter,
            split_mode,
            max_length_break: max_length_break.max(2),
            mini_batch_words,
            search: SearchOptions { max_length_factor, allow_unk },
            src_eos: src_eos as u32,
            trg_eos: trg_eos as u32,
            trg_unk,
        })
    }

    /// `TextProcessor::process`.
    fn process(&self, text: Vec<u8>) -> (AnnotatedText, Vec<Vec<u32>>) {
        let mut annotated = AnnotatedText { text, sentences: Vec::new() };
        let mut segments = Vec::new();
        let ranges = ssplit::split_sentences(&annotated.text, &self.splitter, self.split_mode).unwrap_or_default();
        let wrap = self.max_length_break - 1;
        for (s, e) in ranges {
            let toks = self.src_vocab.encode_with_offsets(&annotated.text[s..e]);
            if toks.is_empty() {
                continue;
            }
            let mut off = 0;
            while off < toks.len() {
                let part = &toks[off..(off + wrap).min(toks.len())];
                let mut seg: Vec<u32> = part.iter().map(|t| t.0 as u32).collect();
                seg.push(self.src_eos);
                segments.push(seg);
                annotated.sentences.push((s + part[0].1, s + part[part.len() - 1].2));
                off += wrap;
            }
        }
        (annotated, segments)
    }

    /// `TextProcessor::processFromAnnotation` (pivoting).
    fn process_from_annotation(&self, source: &AnnotatedText) -> (AnnotatedText, Vec<Vec<u32>>) {
        let mut replacement = AnnotatedText { text: source.text.clone(), sentences: Vec::new() };
        let mut segments = Vec::new();
        for &(b, e) in &source.sentences {
            let toks = self.src_vocab.encode_with_offsets(&source.text[b..e]);
            let mut seg: Vec<u32> = toks.iter().map(|t| t.0 as u32).collect();
            seg.push(self.src_eos);
            segments.push(seg);
            if toks.is_empty() {
                replacement.sentences.push((e, e));
            } else {
                replacement.sentences.push((b + toks[0].1, b + toks[toks.len() - 1].2));
            }
        }
        (replacement, segments)
    }

    fn translate_batch(&self, batch: &[Vec<u32>]) -> Vec<Vec<u32>> {
        let width = batch.iter().map(|s| s.len()).max().unwrap_or(0);
        let src_size = self.src_vocab.get_piece_size();
        let trg_size = self.trg_vocab.get_piece_size();
        let indices = match &self.shortlist {
            Some(sl) => {
                // all entries of the padded [width x batch] matrix; padding is id 0
                let words = (0..width).flat_map(|k| batch.iter().map(move |s| s.get(k).copied().unwrap_or(0)));
                sl.generate(words, src_size, trg_size, self.shared_vocab)
            }
            None => (0..self.model.vocab_trg() as u32).collect(),
        };
        let output = self.model.output_layer(indices);
        search(&self.model, batch, &output, self.trg_eos, self.trg_unk, &self.search)
    }
}

struct Request {
    annotated: AnnotatedText,
    segments: Vec<Vec<u32>>,
    results: Vec<Vec<u32>>,
}

/// Runs the batching pool over requests that all use `model`
/// (`BatchingPool::enqueueRequest` / `generateBatch`).
fn run_requests(model: &TranslationModel, requests: &mut [Request]) {
    // bucket by token count; within a bucket by (request, sentence index)
    let mut buckets: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();
    for (ri, r) in requests.iter_mut().enumerate() {
        r.results = vec![Vec::new(); r.segments.len()];
        for (si, s) in r.segments.iter().enumerate() {
            buckets.entry(s.len()).or_default().push((ri, si));
        }
    }
    let mut queue: Vec<(usize, std::collections::VecDeque<(usize, usize)>)> = buckets.into_iter().map(|(l, v)| (l, v.into())).collect();
    loop {
        let mut batch: Vec<(usize, usize)> = Vec::new();
        'outer: for (length, items) in queue.iter_mut() {
            while let Some(&item) = items.front() {
                if (batch.len() + 1) * *length <= model.mini_batch_words {
                    batch.push(item);
                    items.pop_front();
                } else {
                    break 'outer;
                }
            }
        }
        if batch.is_empty() {
            break;
        }
        let toks: Vec<Vec<u32>> = batch.iter().map(|&(r, s)| requests[r].segments[s].clone()).collect();
        let out = model.translate_batch(&toks);
        for (&(r, s), words) in batch.iter().zip(out) {
            requests[r].results[s] = words;
        }
    }
}

/// `ResponseBuilder::buildTranslatedText` (FAITHFUL concatenation).
fn build_target(model: &TranslationModel, r: &Request) -> AnnotatedText {
    let mut target = AnnotatedText::default();
    let n = r.results.len();
    for (i, words) in r.results.iter().enumerate() {
        let ids: Vec<i32> = words.iter().map(|&w| w as i32).collect();
        let decoded = model.trg_vocab.decode(&ids);
        target.text.extend_from_slice(r.annotated.gap(i));
        let start = target.text.len();
        target.text.extend_from_slice(&decoded);
        target.sentences.push((start, target.text.len()));
        if i + 1 == n {
            target.text.extend_from_slice(r.annotated.gap(i + 1));
        }
    }
    target
}

/// `BlockingService::translateMultiple`.
pub fn translate_multiple(model: &TranslationModel, inputs: Vec<Vec<u8>>) -> Vec<Vec<u8>> {
    translate_multiple_raw(model, inputs).into_iter().map(|t| t.text).collect()
}

fn translate_multiple_raw(model: &TranslationModel, inputs: Vec<Vec<u8>>) -> Vec<AnnotatedText> {
    let mut requests: Vec<Request> = inputs
        .into_iter()
        .map(|text| {
            let (annotated, segments) = model.process(text);
            Request { annotated, segments, results: Vec::new() }
        })
        .collect();
    run_requests(model, &mut requests);
    requests.iter().map(|r| build_target(model, r)).collect()
}

/// `BlockingService::pivotMultiple`.
pub fn pivot_multiple(first: &TranslationModel, second: &TranslationModel, inputs: Vec<Vec<u8>>) -> Vec<Vec<u8>> {
    let intermediates = translate_multiple_raw(first, inputs);
    let mut requests: Vec<Request> = intermediates
        .iter()
        .map(|inter| {
            let (annotated, segments) = second.process_from_annotation(inter);
            Request { annotated, segments, results: Vec::new() }
        })
        .collect();
    run_requests(second, &mut requests);
    requests.iter().map(|r| build_target(second, r).text).collect()
}

struct ModelContainer {
    to_english: Arc<TranslationModel>,
    from_english: Arc<TranslationModel>,
}

/// The global state of `BergamotTranslator.cpp`.
#[derive(Default)]
pub struct BergamotService {
    cache: Mutex<HashMap<String, Arc<ModelContainer>>>,
    translation: Mutex<()>,
}

impl BergamotService {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn load_model_into_cache(&self, to_eng_cfg: &str, from_eng_cfg: &str, lang: &str) -> Result<(), String> {
        let mut c = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        if !c.contains_key(lang) {
            let to = TranslationModel::from_config(to_eng_cfg)?;
            let from = TranslationModel::from_config(from_eng_cfg)?;
            c.insert(lang.to_string(), Arc::new(ModelContainer { to_english: Arc::new(to), from_english: Arc::new(from) }));
        }
        Ok(())
    }

    pub fn unload_model_from_cache(&self, lang: &str) {
        self.cache.lock().unwrap_or_else(|e| e.into_inner()).remove(lang);
    }

    pub fn translate_multiple(&self, inputs: Vec<Vec<u8>>, src_lang: &str, trg_lang: &str) -> Result<Vec<Vec<u8>>, String> {
        if src_lang == trg_lang {
            return Ok(inputs);
        }
        let (first, second) = {
            let c = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            let mut first = None;
            let mut second = None;
            if src_lang != "en" {
                first = Some(c.get(src_lang).ok_or_else(|| format!("Missing loaded src model: {src_lang}"))?.to_english.clone());
            }
            if trg_lang != "en" {
                second = Some(c.get(trg_lang).ok_or_else(|| format!("Missing loaded trg model: {trg_lang}"))?.from_english.clone());
            }
            (first, second)
        };
        let _guard = self.translation.lock().unwrap_or_else(|e| e.into_inner());
        Ok(match (first, second) {
            (Some(f), Some(s)) => pivot_multiple(&f, &s, inputs),
            (Some(m), None) | (None, Some(m)) => translate_multiple(&m, inputs),
            (None, None) => return Err("Missing loaded models".into()),
        })
    }

    pub fn cleanup(&self) {
        self.cache.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }
}
