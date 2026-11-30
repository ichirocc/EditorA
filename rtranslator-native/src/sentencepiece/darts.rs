//! Read-only Darts-clone double array, as stored in SentencePiece's
//! `precompiled_charsmap`. Port of `Darts::DoubleArray::commonPrefixSearch`.

pub struct DoubleArray {
    units: Vec<u32>,
}

#[inline]
fn has_leaf(u: u32) -> bool {
    (u >> 8) & 1 == 1
}
#[inline]
fn value(u: u32) -> u32 {
    u & 0x7fff_ffff
}
#[inline]
fn label(u: u32) -> u32 {
    u & (0x8000_0000 | 0xff)
}
#[inline]
fn offset(u: u32) -> usize {
    ((u >> 10) << ((u & (1 << 9)) >> 6)) as usize
}

impl DoubleArray {
    /// `blob` is little-endian units, as written by the SentencePiece trainer.
    pub fn from_le_bytes(blob: &[u8]) -> Self {
        let units = blob
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        DoubleArray { units }
    }

    /// Calls `f(value, length)` for every key that is a prefix of `key`, in
    /// increasing length order. Stops after `max_results` results, like the
    /// C++ version with a fixed-size result buffer.
    pub fn common_prefix_search(&self, key: &[u8], max_results: usize, mut f: impl FnMut(u32, usize)) {
        let units = &self.units;
        let Some(&root) = units.first() else { return };
        let mut node_pos = offset(root);
        let mut found = 0;
        for (i, &k) in key.iter().enumerate() {
            node_pos ^= k as usize;
            let Some(&unit) = units.get(node_pos) else { return };
            if label(unit) != k as u32 {
                return;
            }
            node_pos ^= offset(unit);
            if has_leaf(unit) {
                if found < max_results {
                    let Some(&leaf) = units.get(node_pos) else { return };
                    f(value(leaf), i + 1);
                }
                found += 1;
            }
        }
    }
}
