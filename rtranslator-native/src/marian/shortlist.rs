//! `BinaryShortlistGenerator` (Marian `data/shortlist.cpp`).

const BINARY_SHORTLIST_MAGIC: u64 = 0xF11A48D5013417F5;

pub struct Shortlist {
    first_num: u64,
    word_to_offset: Vec<u64>,
    short_lists: Vec<u32>,
}

impl Shortlist {
    pub fn load(path: &str) -> Result<Shortlist, String> {
        let b = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        Self::from_bytes(&b)
    }

    pub fn from_bytes(b: &[u8]) -> Result<Shortlist, String> {
        let u = |i: usize| -> Result<u64, String> {
            b.get(i * 8..i * 8 + 8).map(|s| u64::from_le_bytes(s.try_into().unwrap())).ok_or_else(|| "Shortlist too short".to_string())
        };
        if u(0)? != BINARY_SHORTLIST_MAGIC {
            return Err("Incorrect magic in binary shortlist".into());
        }
        let first_num = u(2)?;
        let w2o = u(4)? as usize;
        let sls = u(5)? as usize;
        let expected = 48 + w2o * 8 + sls * 4;
        if expected != b.len() {
            return Err(format!("Shortlist header claims file size should be {expected} but file is {}", b.len()));
        }
        let word_to_offset = (0..w2o).map(|i| u64::from_le_bytes(b[48 + i * 8..56 + i * 8].try_into().unwrap())).collect();
        let base = 48 + w2o * 8;
        let short_lists = (0..sls).map(|i| u32::from_le_bytes(b[base + i * 4..base + i * 4 + 4].try_into().unwrap())).collect();
        Ok(Shortlist { first_num, word_to_offset, short_lists })
    }

    /// `generate(batch)`: `src_words` are all entries of the padded source
    /// batch matrix (padding included, as id 0).
    pub fn generate(&self, src_words: impl Iterator<Item = u32>, src_vocab: usize, trg_vocab: usize, shared: bool) -> Vec<u32> {
        let mut src_seen = vec![false; src_vocab];
        let mut trg = vec![false; trg_vocab];
        for i in 0..(self.first_num as usize).min(trg_vocab) {
            trg[i] = true;
        }
        for w in src_words {
            let w = w as usize;
            if shared && w < trg_vocab {
                trg[w] = true;
            }
            if w < src_vocab && !src_seen[w] {
                if w + 1 < self.word_to_offset.len() {
                    for j in self.word_to_offset[w]..self.word_to_offset[w + 1] {
                        if let Some(&t) = self.short_lists.get(j as usize) {
                            if (t as usize) < trg_vocab {
                                trg[t as usize] = true;
                            }
                        }
                    }
                }
                src_seen[w] = true;
            }
        }
        let mut ones = trg.iter().filter(|&&x| x).count();
        let mut i = self.first_num as usize;
        while i < trg_vocab && ones % 8 != 0 {
            if !trg[i] {
                trg[i] = true;
                ones += 1;
            }
            i += 1;
        }
        (0..trg_vocab as u32).filter(|&i| trg[i as usize]).collect()
    }
}
