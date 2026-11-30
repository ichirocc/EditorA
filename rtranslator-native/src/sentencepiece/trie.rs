//! Compact byte trie used for vocabulary lookups (replaces the Darts
//! double array that SentencePiece builds at load time). Lookups visit the
//! same set of prefix matches in the same (increasing length) order.

pub struct Trie {
    first_child: Vec<u32>,
    num_children: Vec<u16>,
    label: Vec<u8>,
    value: Vec<i32>,
}

impl Trie {
    /// Builds a trie from `(key, value)` pairs. Keys must be unique and
    /// non-empty; they need not be sorted.
    pub fn build(mut entries: Vec<(&[u8], i32)>) -> Trie {
        entries.sort_unstable_by(|a, b| a.0.cmp(b.0));
        let mut t = Trie { first_child: vec![0], num_children: vec![0], label: vec![0], value: vec![-1] };
        // (node, lo, hi, depth): entries[lo..hi] share a prefix of `depth` bytes.
        let mut queue = std::collections::VecDeque::new();
        queue.push_back((0usize, 0usize, entries.len(), 0usize));
        while let Some((node, mut lo, hi, depth)) = queue.pop_front() {
            if lo < hi && entries[lo].0.len() == depth {
                t.value[node] = entries[lo].1;
                lo += 1;
            }
            let first = t.label.len();
            let mut i = lo;
            let mut groups = Vec::new();
            while i < hi {
                let b = entries[i].0[depth];
                let start = i;
                while i < hi && entries[i].0[depth] == b {
                    i += 1;
                }
                groups.push((b, start, i));
            }
            t.first_child[node] = first as u32;
            t.num_children[node] = groups.len() as u16;
            for (b, s, e) in groups {
                let id = t.label.len();
                t.label.push(b);
                t.first_child.push(0);
                t.num_children.push(0);
                t.value.push(-1);
                queue.push_back((id, s, e, depth + 1));
            }
        }
        t
    }

    #[inline]
    fn child(&self, node: usize, b: u8) -> Option<usize> {
        let f = self.first_child[node] as usize;
        let n = self.num_children[node] as usize;
        self.label[f..f + n].binary_search(&b).ok().map(|k| f + k)
    }

    /// Calls `f(length, value)` for every key that is a prefix of `s`, in
    /// increasing length order.
    #[inline]
    pub fn for_each_prefix(&self, s: &[u8], mut f: impl FnMut(usize, i32)) {
        let mut node = 0;
        for (i, &b) in s.iter().enumerate() {
            match self.child(node, b) {
                Some(c) => node = c,
                None => return,
            }
            let v = self.value[node];
            if v >= 0 {
                f(i + 1, v);
            }
        }
    }

    pub fn is_empty(&self) -> bool {
        self.num_children[0] == 0 && self.value[0] < 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_all_prefixes() {
        let keys: Vec<(&[u8], i32)> = vec![(b"a", 1), (b"ab", 2), (b"abc", 3), (b"b", 4), (b"abd", 5)];
        let t = Trie::build(keys);
        let mut got = vec![];
        t.for_each_prefix(b"abcx", |l, v| got.push((l, v)));
        assert_eq!(got, vec![(1, 1), (2, 2), (3, 3)]);
        got.clear();
        t.for_each_prefix(b"zz", |l, v| got.push((l, v)));
        assert!(got.is_empty());
    }
}
