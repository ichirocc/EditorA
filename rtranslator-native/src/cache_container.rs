//! Port of `CacheContainerNative.cpp`.
//!
//! Holds pointers to `dim1` KV-cache tensors (each laid out as
//! `[dim2=batch][dim3][dim4][dim5]` f32, owned by Java direct buffers) and
//! reorders their batch rows after each beam-search step.

pub struct CacheContainer {
    slots: Vec<*mut f32>,
    temp: Vec<f32>,
    dim1: usize,
    dim2: usize,
    block: usize, // dim3 * dim4 * dim5
}

// The pointers refer to Java direct buffers. Like the C++ version, this is
// not internally synchronized: RTranslator calls a container from one thread
// at a time, and concurrent calls on the same handle would be a data race.
unsafe impl Send for CacheContainer {}

impl CacheContainer {
    pub fn new(dim1: usize, dim2: usize, dim3: usize, dim4: usize, dim5: usize) -> Self {
        let block = dim3 * dim4 * dim5;
        CacheContainer {
            slots: vec![std::ptr::null_mut(); dim1],
            temp: vec![0.0; dim2 * dim1 * block],
            dim1,
            dim2,
            block,
        }
    }

    /// Expected size in bytes of each inserted buffer.
    pub fn buffer_bytes(&self) -> usize {
        self.dim2 * self.block * 4
    }

    /// # Safety
    /// `ptr` must point to at least `buffer_bytes()` bytes that stay valid
    /// (and are not accessed concurrently) while the container uses them.
    pub unsafe fn insert(&mut self, index: usize, ptr: *mut f32) {
        self.slots[index] = ptr;
    }

    pub fn num_slots(&self) -> usize {
        self.dim1
    }

    pub fn all_slots_filled(&self) -> bool {
        self.slots.iter().all(|p| !p.is_null())
    }

    pub fn slot(&self, index: usize) -> *mut f32 {
        self.slots[index]
    }

    /// After this call, batch row `i` of every tensor holds what batch row
    /// `indexes[i]` held before (a gather). Identical to the C++ semantics.
    ///
    /// # Safety
    /// All slots must have been filled with valid buffers.
    pub unsafe fn reorder(&mut self, indexes: &[i32]) {
        // More indexes than batch rows would write past the end of the Java
        // buffers in the second phase (undefined behaviour in the C++ too).
        assert!(indexes.len() <= self.dim2, "reorder: {} indexes for batch size {}", indexes.len(), self.dim2);
        assert!(indexes.iter().all(|&v| v >= 0 && (v as usize) < self.dim2), "reorder index out of range");
        if indexes.iter().enumerate().all(|(i, &v)| v as usize == i) {
            return;
        }
        let (b, l1) = (self.block, self.dim1);
        for (i, &src) in indexes.iter().enumerate() {
            if src as usize != i {
                let src = src as usize;
                assert!(src < self.dim2, "reorder index out of range");
                for l in 0..l1 {
                    let from = std::slice::from_raw_parts(self.slots[l].add(src * b), b);
                    let t = i * l1 * b + l * b;
                    self.temp[t..t + b].copy_from_slice(from);
                }
            }
        }
        for (i, &src) in indexes.iter().enumerate() {
            if src as usize != i {
                for l in 0..l1 {
                    let to = std::slice::from_raw_parts_mut(self.slots[l].add(i * b), b);
                    let t = i * l1 * b + l * b;
                    to.copy_from_slice(&self.temp[t..t + b]);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reorder_gathers_rows_across_all_layers() {
        // dim1=3 layers, batch=4, block=2*1*3=6
        let (d1, d2, d3, d4, d5) = (3, 4, 2, 1, 3);
        let b = d3 * d4 * d5;
        let mut bufs: Vec<Vec<f32>> = (0..d1)
            .map(|l| (0..d2 * b).map(|x| (l * 1000 + x) as f32).collect())
            .collect();
        let orig = bufs.clone();
        let mut c = CacheContainer::new(d1, d2, d3, d4, d5);
        for (l, buf) in bufs.iter_mut().enumerate() {
            unsafe { c.insert(l, buf.as_mut_ptr()) };
        }
        let idx = [2, 2, 0, 3];
        unsafe { c.reorder(&idx) };
        for l in 0..d1 {
            for (i, &s) in idx.iter().enumerate() {
                assert_eq!(bufs[l][i * b..(i + 1) * b], orig[l][s as usize * b..(s as usize + 1) * b]);
            }
        }
    }

    #[test]
    fn identity_is_noop() {
        let mut buf = vec![1.0f32; 2 * 4];
        let mut c = CacheContainer::new(1, 2, 1, 1, 4);
        unsafe {
            c.insert(0, buf.as_mut_ptr());
            c.reorder(&[0, 1]);
        }
        assert!(buf.iter().all(|&v| v == 1.0));
    }
}

#[cfg(test)]
mod bounds_tests {
    use super::*;
    #[test]
    #[should_panic(expected = "indexes for batch size")]
    fn too_many_indexes_is_rejected() {
        let mut buf = vec![0.0f32; 2 * 4];
        let mut c = CacheContainer::new(1, 2, 1, 1, 4);
        unsafe {
            c.insert(0, buf.as_mut_ptr());
            c.reorder(&[1, 0, 0]);
        }
    }
}
