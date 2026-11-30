//! onnxruntime-extensions (ai.onnx.contrib) operators used by RTranslator.

use super::model::Node;
use super::tensor::{Data, Tensor};
use std::collections::{HashMap, HashSet};

/// Parsed BpeDecoder attributes (cached per node by the caller if desired).
pub struct BpeDecoder {
    vocab: Vec<Vec<u8>>,
    added: HashMap<i64, Vec<u8>>,
    special: HashSet<i64>,
    byte_decoder: HashMap<u32, u8>,
    skip_special: bool,
    whitespace_token: bool,
    unk: Vec<u8>,
}

fn lines(b: &[u8]) -> impl Iterator<Item = &[u8]> {
    b.split(|&c| c == b'\n')
}

fn num(s: &[u8]) -> Option<i64> {
    std::str::from_utf8(s).ok()?.trim().parse().ok()
}

impl BpeDecoder {
    pub fn from_node(node: &Node) -> Result<BpeDecoder, String> {
        let vocab = lines(node.attr_s("id_vocab").ok_or("BpeDecoder: missing id_vocab")?).map(|l| l.to_vec()).collect();
        let mut added = HashMap::new();
        for l in lines(node.attr_s("added_tokens").unwrap_or(b"")) {
            if let Some(t) = l.iter().position(|&c| c == b'\t') {
                if let Some(id) = num(&l[..t]) {
                    added.insert(id, l[t + 1..].to_vec());
                }
            }
        }
        let special = lines(node.attr_s("all_special_ids").unwrap_or(b"")).filter_map(num).collect();
        let mut byte_decoder = HashMap::new();
        for l in lines(node.attr_s("byte_decoder").ok_or("BpeDecoder: missing byte_decoder")?) {
            if let Some(t) = l.iter().position(|&c| c == b'\t') {
                if let (Some(u), Some(b)) = (num(&l[..t]), num(&l[t + 1..])) {
                    byte_decoder.insert(u as u32, b as u8);
                }
            }
        }
        Ok(BpeDecoder {
            vocab,
            added,
            special,
            byte_decoder,
            skip_special: node.attr_i("skip_special_tokens", 0) != 0,
            whitespace_token: node.attr_i("whitespace_token", 0) != 0,
            unk: node.attr_s("unk_token").unwrap_or(b"<|endoftext|>").to_vec(),
        })
    }

    /// Decodes one id sequence to UTF-8 bytes.
    pub fn decode(&self, ids: &[i64]) -> Vec<u8> {
        let mut text = Vec::new();
        let mut special_last = false;
        let n = ids.len();
        for (i, &tok) in ids.iter().enumerate() {
            let special = self.special.contains(&tok);
            if self.skip_special && special {
                special_last = special;
                continue;
            }
            let mut dec: Vec<u8> = Vec::new();
            if let Some(a) = self.added.get(&tok) {
                dec = a.clone();
            } else if tok >= 0 && (tok as usize) < self.vocab.len() {
                let s = String::from_utf8_lossy(&self.vocab[tok as usize]).into_owned();
                for ch in s.chars() {
                    match self.byte_decoder.get(&(ch as u32)) {
                        Some(&b) => dec.push(b),
                        None if (ch as u32) <= 0xff => dec.push(ch as u32 as u8),
                        None if self.skip_special => continue,
                        None => {
                            dec = self.unk.clone();
                            break;
                        }
                    }
                }
            } else if self.skip_special {
                continue;
            } else {
                dec = self.unk.clone();
            }
            if self.whitespace_token && special && i > 0 && !special_last {
                text.push(b' ');
            }
            text.extend_from_slice(&dec);
            if self.whitespace_token && special && i + 1 != n {
                text.push(b' ');
            }
            special_last = special;
        }
        text
    }
}

pub fn bpe_decoder(node: &Node, ins: &[Option<&Tensor>]) -> Result<Vec<Tensor>, String> {
    let t = ins[0].ok_or("missing ids")?;
    let ids = t.to_i64_vec()?;
    let d = BpeDecoder::from_node(node)?;
    let seq = *t.shape.last().unwrap_or(&ids.len());
    let out_shape: Vec<usize> = if t.shape.len() > 1 { t.shape[..t.shape.len() - 1].to_vec() } else { vec![1] };
    let strs: Vec<Vec<u8>> = if seq == 0 { vec![] } else { ids.chunks(seq).map(|c| d.decode(c)).collect() };
    Ok(vec![Tensor { shape: out_shape, data: Data::Str(strs) }])
}
