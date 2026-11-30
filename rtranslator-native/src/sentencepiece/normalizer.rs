//! Port of `sentencepiece::normalizer::Normalizer` (normalizer.cc).

use super::darts::DoubleArray;
use super::trie::Trie;
use super::utf8;
use std::sync::Arc;

pub const SPACE_SYMBOL: &[u8] = "\u{2581}".as_bytes();
const REPLACEMENT_CHAR: &[u8] = b"\xEF\xBF\xBD";
const MAX_TRIE_RESULTS: usize = 32; // Normalizer::kMaxTrieResultsSize

#[derive(Clone, Debug)]
pub struct NormalizerSpec {
    pub name: String,
    pub precompiled_charsmap: Vec<u8>,
    pub add_dummy_prefix: bool,
    pub remove_extra_whitespaces: bool,
    pub escape_whitespaces: bool,
}

impl Default for NormalizerSpec {
    fn default() -> Self {
        NormalizerSpec {
            name: String::new(),
            precompiled_charsmap: Vec::new(),
            add_dummy_prefix: true,
            remove_extra_whitespaces: true,
            escape_whitespaces: true,
        }
    }
}

pub struct Normalizer {
    spec: NormalizerSpec,
    treat_whitespace_as_suffix: bool,
    trie: Option<DoubleArray>,
    normalized: Vec<u8>,
    matcher: Option<Arc<Trie>>,
}

impl Normalizer {
    pub fn new(spec: NormalizerSpec, treat_whitespace_as_suffix: bool) -> Result<Self, String> {
        let mut n = Normalizer { spec, treat_whitespace_as_suffix, trie: None, normalized: Vec::new(), matcher: None };
        if !n.spec.precompiled_charsmap.is_empty() {
            let (trie, normalized) = decode_precompiled_charsmap(&n.spec.precompiled_charsmap)?;
            n.trie = Some(trie);
            n.normalized = normalized;
        }
        Ok(n)
    }

    /// User-defined symbols are matched verbatim (never normalized).
    pub fn set_prefix_matcher(&mut self, m: Option<Arc<Trie>>) {
        self.matcher = m;
    }

    /// Returns the normalized form of the longest rule matching a prefix of
    /// `input`, and the number of input bytes consumed.
    fn normalize_prefix<'a>(&'a self, input: &'a [u8]) -> (&'a [u8], usize) {
        if input.is_empty() {
            return (&[], 0);
        }
        if let Some(m) = &self.matcher {
            let mut longest = 0;
            m.for_each_prefix(input, |l, _| longest = longest.max(l));
            if longest > 0 {
                return (&input[..longest], longest);
            }
        }
        let mut longest_length = 0usize;
        let mut longest_value = 0usize;
        if let Some(trie) = &self.trie {
            trie.common_prefix_search(input, MAX_TRIE_RESULTS, |v, l| {
                if longest_length == 0 || l > longest_length {
                    longest_length = l;
                    longest_value = v as usize;
                }
            });
        }
        if longest_length == 0 || longest_length > input.len() || longest_value >= self.normalized.len() {
            let (valid, len) = utf8::is_valid_decode(input);
            if !valid {
                (REPLACEMENT_CHAR, 1)
            } else {
                (&input[..len], len)
            }
        } else {
            // `normalized` is a sequence of NUL-terminated strings.
            let rest = &self.normalized[longest_value..];
            let end = rest.iter().position(|&b| b == 0).unwrap_or(rest.len());
            (&rest[..end], longest_length)
        }
    }

    /// Normalizes `input`. Returns the normalized bytes and, for every
    /// normalized byte (plus one past the end), the offset into `input`.
    pub fn normalize(&self, mut input: &[u8]) -> (Vec<u8>, Vec<usize>) {
        let mut normalized = Vec::new();
        let mut n2o = Vec::new();
        if input.is_empty() {
            return (normalized, n2o);
        }
        let mut consumed = 0usize;

        if self.spec.remove_extra_whitespaces {
            while !input.is_empty() {
                let (s, l) = self.normalize_prefix(input);
                if s != b" " {
                    break;
                }
                input = &input[l..];
                consumed += l;
            }
        }
        if input.is_empty() {
            return (normalized, n2o);
        }
        normalized.reserve(input.len() * 3);
        n2o.reserve(input.len() * 3);

        let escape = self.spec.escape_whitespaces;
        let add_ws = |normalized: &mut Vec<u8>, n2o: &mut Vec<usize>, consumed: usize| {
            if escape {
                normalized.extend_from_slice(SPACE_SYMBOL);
                n2o.extend(std::iter::repeat(consumed).take(SPACE_SYMBOL.len()));
            } else {
                normalized.push(b' ');
                n2o.push(consumed);
            }
        };

        if !self.treat_whitespace_as_suffix && self.spec.add_dummy_prefix {
            add_ws(&mut normalized, &mut n2o, consumed);
        }

        let mut is_prev_space = self.spec.remove_extra_whitespaces;
        while !input.is_empty() {
            let (mut sp, l) = self.normalize_prefix(input);
            while is_prev_space && sp.first() == Some(&b' ') {
                sp = &sp[1..];
            }
            if !sp.is_empty() {
                for &b in sp {
                    if escape && b == b' ' {
                        normalized.extend_from_slice(SPACE_SYMBOL);
                        n2o.extend(std::iter::repeat(consumed).take(SPACE_SYMBOL.len()));
                    } else {
                        normalized.push(b);
                        n2o.push(consumed);
                    }
                }
                is_prev_space = sp.last() == Some(&b' ');
            }
            consumed += l;
            input = &input[l..];
            if !self.spec.remove_extra_whitespaces {
                is_prev_space = false;
            }
        }

        if self.spec.remove_extra_whitespaces {
            let space: &[u8] = if escape { SPACE_SYMBOL } else { b" " };
            while normalized.ends_with(space) {
                let length = normalized.len() - space.len();
                consumed = n2o[length];
                normalized.truncate(length);
                n2o.truncate(length);
            }
        }

        if self.treat_whitespace_as_suffix && self.spec.add_dummy_prefix {
            add_ws(&mut normalized, &mut n2o, consumed);
        }
        n2o.push(consumed);
        (normalized, n2o)
    }
}

fn decode_precompiled_charsmap(blob: &[u8]) -> Result<(DoubleArray, Vec<u8>), String> {
    if blob.len() <= 4 {
        return Err("Blob for normalization rule is broken.".into());
    }
    let trie_size = u32::from_le_bytes([blob[0], blob[1], blob[2], blob[3]]) as usize;
    if trie_size >= blob.len() {
        return Err("Trie data size exceeds the input blob size.".into());
    }
    if trie_size < 1024 || (trie_size & 0x3ff) != 0 {
        return Err("Trie data size is not divisible by 1024.".into());
    }
    let rest = &blob[4..];
    let trie = DoubleArray::from_le_bytes(&rest[..trie_size]);
    let normalized = rest[trie_size..].to_vec();
    if normalized.last() != Some(&0) {
        return Err("normalized block must be null terminated.".into());
    }
    Ok((trie, normalized))
}
