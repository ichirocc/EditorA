//! Work splitting for the interpreter's heavy kernels. Each output element is
//! computed by exactly one thread with the same arithmetic as the serial
//! code, so results do not depend on the thread count.

/// Number of worker threads (RTRANSLATOR_THREADS, default: available cores, max 8).
pub fn threads() -> usize {
    static T: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *T.get_or_init(|| {
        std::env::var("RTRANSLATOR_THREADS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()).min(8))
            .max(1)
    })
}

/// Splits the columns of a row-major `m x n` output into chunks processed in
/// parallel. `f(j0, j1, buf)` fills `buf` (row-major `m x (j1-j0)`), which is
/// then scattered into `out`.
pub fn for_column_chunks(out: &mut [f32], m: usize, n: usize, f: impl Fn(usize, usize, &mut [f32]) + Sync) {
    let t = threads().min((m * n / 4096).max(1)).min(n.max(1));
    let chunk = ((n + t - 1) / t + 15) / 16 * 16;
    let ranges: Vec<(usize, usize)> = (0..n).step_by(chunk.max(1)).map(|j0| (j0, (j0 + chunk).min(n))).collect();
    let mut bufs: Vec<Vec<f32>> = ranges.iter().map(|&(a, b)| vec![0.0; m * (b - a)]).collect();
    if ranges.len() <= 1 {
        if let Some(&(a, b)) = ranges.first() {
            f(a, b, &mut bufs[0]);
        }
    } else {
        std::thread::scope(|s| {
            for (&(a, b), buf) in ranges.iter().zip(bufs.iter_mut()) {
                let f = &f;
                s.spawn(move || f(a, b, buf));
            }
        });
    }
    for (&(a, b), buf) in ranges.iter().zip(&bufs) {
        let w = b - a;
        for i in 0..m {
            out[i * n + a..i * n + b].copy_from_slice(&buf[i * w..(i + 1) * w]);
        }
    }
}
