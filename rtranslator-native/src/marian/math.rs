//! Numerical kernels reproducing what Marian (bergamot fork) computes on
//! arm64 Android builds, operation by operation:
//!
//! * int8 GEMM through ruy: NEON round-to-nearest-even quantization,
//!   exact int32 accumulation, separate multiply/add dequantization;
//! * float GEMM through ruy's NEON kernel: one FMA chain per output over
//!   the depth dimension;
//! * `exp_ps` / `log_ps` from simd_utils' `neon_mathfun.h` (FMA variant),
//!   used by Marian's vectorised (`float32x4`) element-wise ops;
//! * the scalar (`float`) paths, used when a row length is not a multiple
//!   of 4, which call libm `expf`;
//! * LayerNorm as clang compiles Marian's fast-math loop for arm64.

/// NEON `FMAX`: NaN if either operand is NaN.
#[inline(always)]
pub fn vmax(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else if a > b {
        a
    } else if b > a {
        b
    } else if a == 0.0 && b == 0.0 {
        // FMAX(+0, -0) = +0
        if a.is_sign_positive() || b.is_sign_positive() {
            0.0
        } else {
            -0.0
        }
    } else {
        a
    }
}

/// NEON `FMIN`.
#[inline(always)]
pub fn vmin(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else if a < b {
        a
    } else if b < a {
        b
    } else if a == 0.0 && b == 0.0 {
        if a.is_sign_negative() || b.is_sign_negative() {
            -0.0
        } else {
            0.0
        }
    } else {
        a
    }
}

/// NEON `FCVTZS` (vcvtq_s32_f32): truncate, saturate, NaN -> 0.
#[inline(always)]
pub fn cvt_trunc(x: f32) -> i32 {
    if x.is_nan() {
        0
    } else {
        x as i32 // Rust `as` truncates and saturates
    }
}

#[inline(always)]
fn fma(a: f32, b: f32, c: f32) -> f32 {
    a.mul_add(b, c)
}

// Constants exactly as the C code forms them: `c_exp_hi/lo` are float
// literals, the others are double literals converted to float.
const C_EXP_HI: f32 = 88.3762626647949;
const C_EXP_LO: f32 = -88.3762626647949;
const C_LOG2EF: f32 = 1.44269504088896341_f64 as f32;
const C_EXP_C1: f32 = 0.693359375_f64 as f32;
const C_EXP_C2: f32 = -2.12194440e-4_f64 as f32;
const C_EXP_P: [f32; 6] = [
    1.9875691500E-4_f64 as f32,
    1.3981999507E-3_f64 as f32,
    8.3334519073E-3_f64 as f32,
    4.1665795894E-2_f64 as f32,
    1.6666665459E-1_f64 as f32,
    5.0000001201E-1_f64 as f32,
];

/// `exp_ps` (neon_mathfun.h, FMA variant) for one lane.
#[inline]
pub fn exp_ps(x: f32) -> f32 {
    let mut x = vmin(x, C_EXP_HI);
    x = vmax(x, C_EXP_LO);
    // `vmlaq_f32(0.5, x, LOG2EF)`: clang's arm_neon.h defines vmlaq as the
    // C expression `a + b * c`, which -ffp-contract=on fuses into FMLA
    // (verified in the arm64 binary).
    let fx = fma(x, C_LOG2EF, 0.5);
    let tmp = cvt_trunc(fx) as f32;
    let fx = if tmp > fx { tmp - 1.0 } else { tmp };
    x = fma(fx, -C_EXP_C1, x);
    x = fma(fx, -C_EXP_C2, x);
    let mut y = C_EXP_P[0];
    y = fma(y, x, C_EXP_P[1]);
    y = fma(y, x, C_EXP_P[2]);
    y = fma(y, x, C_EXP_P[3]);
    y = fma(y, x, C_EXP_P[4]);
    y = fma(y, x, C_EXP_P[5]);
    let z = x * x;
    y = fma(y, z, x);
    y += 1.0;
    let mm = cvt_trunc(fx).wrapping_add(0x7f).wrapping_shl(23);
    y * f32::from_bits(mm as u32)
}

const C_SQRTHF: f32 = 0.707106781186547524_f64 as f32;
const C_LOG_P: [f32; 9] = [
    7.0376836292E-2_f64 as f32,
    -1.1514610310E-1_f64 as f32,
    1.1676998740E-1_f64 as f32,
    -1.2420140846E-1_f64 as f32,
    1.4249322787E-1_f64 as f32,
    -1.6668057665E-1_f64 as f32,
    2.0000714765E-1_f64 as f32,
    -2.4999993993E-1_f64 as f32,
    3.3333331174E-1_f64 as f32,
];
const C_LOG_Q1: f32 = -2.12194440e-4_f64 as f32;
const C_LOG_Q2: f32 = 0.693359375_f64 as f32;

/// `log_ps` (neon_mathfun.h, FMA variant) for one lane.
#[inline]
pub fn log_ps(x: f32) -> f32 {
    let x0 = vmax(x, 0.0);
    // vcleq_f32(x, 0): false for NaN.
    let invalid = x0 <= 0.0;
    let ux = x0.to_bits() as i32;
    let emm0 = ux >> 23;
    let ux = (ux & !0x7f80_0000u32 as i32) | 0.5f32.to_bits() as i32;
    let mut x = f32::from_bits(ux as u32);
    let mut e = (emm0 - 0x7f) as f32;
    e += 1.0;
    let mask = x < C_SQRTHF;
    let tmp = if mask { x } else { 0.0 };
    x -= 1.0;
    e -= if mask { 1.0 } else { 0.0 };
    x += tmp;
    let z = x * x;
    let mut y = fma(C_LOG_P[0], x, C_LOG_P[1]);
    for &p in &C_LOG_P[2..] {
        y = fma(y, x, p);
    }
    y *= x;
    y *= z;
    y = fma(e, C_LOG_Q1, y);
    y = fma(z, -0.5, y);
    x = fma(e, C_LOG_Q2, x);
    x += y;
    if invalid {
        // OR with an all-ones mask
        f32::from_bits(x.to_bits() | 0xffff_ffff)
    } else {
        x
    }
}

/// `Ops<float32x4>::sigmoid`: e / (1 + e) with `exp_ps`.
#[inline]
pub fn sigmoid_vec(x: f32) -> f32 {
    let e = exp_ps(x);
    e / (1.0 + e)
}

/// `Ops<float>::sigmoid`.
#[inline]
pub fn sigmoid_scalar(x: f32) -> f32 {
    if x > 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        x.exp() / (1.0 + x.exp())
    }
}

/// `Ops<float32x4>::relu` = max(0, x) via FMAX.
#[inline]
pub fn relu_vec(x: f32) -> f32 {
    vmax(0.0, x)
}

/// `Ops<float>::relu`.
#[inline]
pub fn relu_scalar(x: f32) -> f32 {
    if x > 0.0 {
        x
    } else {
        0.0
    }
}

/// Element-wise ops use the `float32x4` path iff every operand's last
/// dimension is a multiple of 4 (`cpu::elementFloat`).
#[inline]
pub fn vectorized(last_dims: &[usize]) -> bool {
    last_dims.iter().all(|d| d % 4 == 0)
}

/// ruy/NEON `quantize`: q = sat_i8(round_half_even(x * scale)).
#[inline]
pub fn quantize(x: f32, scale: f32) -> i8 {
    let v = x * scale;
    let r = if v.is_nan() { 0.0 } else { v.round_ties_even() };
    r.clamp(-128.0, 127.0) as i8
}

pub fn quantize_slice(x: &[f32], scale: f32) -> Vec<i8> {
    x.iter().map(|&v| quantize(v, scale)).collect()
}

/// Exact int8 dot product (any summation order gives the same int32).
#[inline]
fn dot_i8(a: &[i8], b: &[i8]) -> i32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { dot_i8_sdot(a, b) };
        }
        return unsafe { dot_i8_neon(a, b) };
    }
    #[allow(unreachable_code)]
    dot_i8_portable(a, b)
}

#[inline]
fn dot_i8_portable(a: &[i8], b: &[i8]) -> i32 {
    const L: usize = 32;
    let mut acc = [0i32; L];
    let n = a.len() / L * L;
    for (ca, cb) in a[..n].chunks_exact(L).zip(b[..n].chunks_exact(L)) {
        for l in 0..L {
            acc[l] += ca[l] as i16 as i32 * cb[l] as i16 as i32;
        }
    }
    let mut s: i32 = acc.iter().sum();
    for t in n..a.len() {
        s += a[t] as i32 * b[t] as i32;
    }
    s
}

/// Baseline ARMv8 NEON: widening multiply + pairwise accumulate.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_i8_neon(a: &[i8], b: &[i8]) -> i32 {
    use std::arch::aarch64::*;
    let n = a.len() / 16 * 16;
    let (mut acc0, mut acc1) = (vdupq_n_s32(0), vdupq_n_s32(0));
    let mut i = 0;
    while i < n {
        let va = vld1q_s8(a.as_ptr().add(i));
        let vb = vld1q_s8(b.as_ptr().add(i));
        acc0 = vpadalq_s16(acc0, vmull_s8(vget_low_s8(va), vget_low_s8(vb)));
        acc1 = vpadalq_s16(acc1, vmull_high_s8(va, vb));
        i += 16;
    }
    let mut s = vaddvq_s32(vaddq_s32(acc0, acc1));
    for t in n..a.len() {
        s += a[t] as i32 * b[t] as i32;
    }
    s
}

/// ARMv8.2 dot-product extension (most phones since 2018).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_i8_sdot(a: &[i8], b: &[i8]) -> i32 {
    use std::arch::aarch64::*;
    let n = a.len() / 32 * 32;
    let (mut acc0, mut acc1) = (vdupq_n_s32(0), vdupq_n_s32(0));
    let mut i = 0;
    while i < n {
        let (a0, b0) = (vld1q_s8(a.as_ptr().add(i)), vld1q_s8(b.as_ptr().add(i)));
        let (a1, b1) = (vld1q_s8(a.as_ptr().add(i + 16)), vld1q_s8(b.as_ptr().add(i + 16)));
        // SDOT (vdotq_s32 is not yet stable in Rust)
        std::arch::asm!(
            "sdot {c0:v}.4s, {a0:v}.16b, {b0:v}.16b",
            "sdot {c1:v}.4s, {a1:v}.16b, {b1:v}.16b",
            c0 = inout(vreg) acc0, c1 = inout(vreg) acc1,
            a0 = in(vreg) a0, b0 = in(vreg) b0, a1 = in(vreg) a1, b1 = in(vreg) b1,
            options(pure, nomem, nostack),
        );
        i += 32;
    }
    let mut s = vaddvq_s32(vaddq_s32(acc0, acc1));
    for t in n..a.len() {
        s += a[t] as i32 * b[t] as i32;
    }
    s
}

#[cfg(test)]
mod dot_tests {
    #[test]
    fn dot_paths_agree() {
        let a: Vec<i8> = (0..1037).map(|i| ((i * 37) % 256) as u8 as i8).collect();
        let b: Vec<i8> = (0..1037).map(|i| ((i * 91 + 7) % 256) as u8 as i8).collect();
        let r = super::dot_i8_portable(&a, &b);
        assert_eq!(super::dot_i8(&a, &b), r);
        let naive: i32 = a.iter().zip(&b).map(|(&x, &y)| x as i32 * y as i32).sum();
        assert_eq!(r, naive);
    }
}

/// Integer GEMM `A[m x k] * B^T` where `b` holds `n` rows of `k` int8
/// values (ruy column-major RHS), dequantized as in `Multiply8Rui`.
pub fn gemm_i8(a: &[i8], m: usize, k: usize, b: &[i8], n: usize, unquant: f32, bias: Option<&[f32]>) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    // Each output is an independent exact integer dot product, so splitting
    // the columns across threads cannot change any result.
    let threads = gemm_threads().min(n / 64).max(1);
    if threads <= 1 || m * n * k < 1 << 20 {
        gemm_i8_cols(a, m, k, b, 0, n, n, unquant, bias, &mut out);
        return out;
    }
    let chunk = n.div_ceil(threads);
    let parts: Vec<Vec<f32>> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..threads)
            .map(|t| {
                let (j0, j1) = (t * chunk, ((t + 1) * chunk).min(n));
                sc.spawn(move || {
                    let mut part = vec![0.0f32; m * (j1 - j0)];
                    gemm_i8_cols(a, m, k, b, j0, j1, j1 - j0, unquant, bias, &mut part);
                    part
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for (t, part) in parts.iter().enumerate() {
        let (j0, j1) = (t * chunk, ((t + 1) * chunk).min(n));
        let w = j1 - j0;
        for i in 0..m {
            out[i * n + j0..i * n + j1].copy_from_slice(&part[i * w..(i + 1) * w]);
        }
    }
    out
}

/// Number of worker threads for int8 GEMM (RTRANSLATOR_THREADS overrides).
pub fn gemm_threads() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("RTRANSLATOR_THREADS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(4))
            .max(1)
    })
}

/// Columns `j0..j1` of the product into `out` (row stride `ostride`, column
/// offset `j0` removed), with cache tiling over B rows.
#[allow(clippy::too_many_arguments)]
fn gemm_i8_cols(a: &[i8], m: usize, k: usize, b: &[i8], j0: usize, j1: usize, ostride: usize, unquant: f32, bias: Option<&[f32]>, out: &mut [f32]) {
    let tile = (32 * 1024 / k.max(1)).clamp(8, 256);
    for jb in (j0..j1).step_by(tile) {
        let je = (jb + tile).min(j1);
        for i in 0..m {
            let ar = &a[i * k..(i + 1) * k];
            for j in jb..je {
                let acc = dot_i8(ar, &b[j * k..(j + 1) * k]);
                // vmulq_f32(vcvtq_f32_s32(acc), multiplier) [+ vaddq_f32 bias]
                let v = acc as f32 * unquant;
                out[i * ostride + (j - j0)] = match bias {
                    Some(bs) => v + bs[j],
                    None => v,
                };
            }
        }
    }
}

/// Float GEMM as ruy's generic arm64 kernel (`KernelFloatNeon`, used for
/// `Tuning::kGeneric`) computes it, including its accumulation order:
/// every output is one FMA chain over the depth, sequential except that,
/// when depth >= 8, outputs outside the first 4x4 quadrant of each 8x8
/// kernel tile receive depth level `w2-4` after levels `w2-3..w2-1`
/// (`w2 = depth & !3`), an artefact of the streaming loop's exit.
/// (The A55-ish and X1 tunings of ruy order the depth differently, so the
/// base app's results depend on the CPU core; generic is reproduced here.)
/// `a(i, t)` and `b(t, j)` are accessors; returns `m x n` row-major,
/// multiplied by `alpha` afterwards when `alpha != 1` (GemmRuy, beta = 0).
pub fn sgemm_fma(m: usize, n: usize, k: usize, a: impl Fn(usize, usize) -> f32, b: impl Fn(usize, usize) -> f32, alpha: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    let w2 = k & !3;
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f32;
            let quadrant0 = i % 8 < 4 && j % 8 < 4;
            if k < 8 || quadrant0 {
                for t in 0..k {
                    acc = fma(a(i, t), b(t, j), acc);
                }
            } else {
                for t in 0..w2 - 4 {
                    acc = fma(a(i, t), b(t, j), acc);
                }
                for t in [w2 - 3, w2 - 2, w2 - 1, w2 - 4] {
                    acc = fma(a(i, t), b(t, j), acc);
                }
                for t in w2..k {
                    acc = fma(a(i, t), b(t, j), acc);
                }
            }
            out[i * n + j] = if alpha != 1.0 { alpha * acc } else { acc };
        }
    }
    out
}

/// In-place softmax over a row (`cpu::Softmax`).
pub fn softmax_row(row: &mut [f32]) {
    let cols = row.len();
    if cols % 4 == 0 {
        // float32x4 path: lane-wise max, maxReduce, exp_ps, lane-wise sum, sumReduce
        let mut maxv = [row[0], row[1], row[2], row[3]];
        for c in (4..cols).step_by(4) {
            for l in 0..4 {
                maxv[l] = vmax(maxv[l], row[c + l]);
            }
        }
        let mut maxs = maxv[0];
        for &v in &maxv[1..] {
            maxs = if maxs < v { v } else { maxs };
        }
        let mut sum = [0.0f32; 4];
        for c in (0..cols).step_by(4) {
            for l in 0..4 {
                let ex = exp_ps(row[c + l] - maxs);
                sum[l] += ex;
                row[c + l] = ex;
            }
        }
        let mut sums = 0.0f32;
        for &s in &sum {
            sums += s;
        }
        for v in row.iter_mut() {
            *v /= sums;
        }
    } else {
        let mut maxs = row[0];
        for &v in &row[1..] {
            maxs = if maxs < v { v } else { maxs };
        }
        let mut sum = 0.0f32;
        for v in row.iter_mut() {
            let ex = (*v - maxs).exp();
            sum += ex;
            *v = ex;
        }
        for v in row.iter_mut() {
            *v /= sum;
        }
    }
}

/// In-place log-softmax over a row (`cpu::LogSoftmax`).
pub fn log_softmax_row(row: &mut [f32]) {
    let cols = row.len();
    if cols % 4 == 0 {
        let mut maxv = [row[0], row[1], row[2], row[3]];
        for c in (4..cols).step_by(4) {
            for l in 0..4 {
                maxv[l] = vmax(maxv[l], row[c + l]);
            }
        }
        let mut maxs = maxv[0];
        for &v in &maxv[1..] {
            maxs = if maxs < v { v } else { maxs };
        }
        let mut sum = [0.0f32; 4];
        for c in (0..cols).step_by(4) {
            for l in 0..4 {
                let sm = row[c + l] - maxs;
                sum[l] += exp_ps(sm);
                row[c + l] = sm;
            }
        }
        let mut sums = 0.0f32;
        for &s in &sum {
            sums += s;
        }
        let log_sum = log_ps(sums);
        for v in row.iter_mut() {
            *v -= log_sum;
        }
    } else {
        let mut maxs = row[0];
        for &v in &row[1..] {
            maxs = if maxs < v { v } else { maxs };
        }
        let mut sum = 0.0f32;
        for v in row.iter_mut() {
            let sm = *v - maxs;
            sum += sm.exp();
            *v = sm;
        }
        let log_sum = sum.ln();
        for v in row.iter_mut() {
            *v -= log_sum;
        }
    }
}

/// `LayerNormalizationImpl<1, 1, true>` as compiled by clang for arm64
/// under Marian's fast-math pragma (two 4-lane accumulators, pairwise
/// reduction, reciprocal multiply for the mean, FMA for the variance and
/// output, different association in the two halves of each 8-block).
pub fn layer_norm_row(x: &[f32], out: &mut [f32], alpha: &[f32], beta: &[f32], eps: f32) {
    let cols = x.len();
    let rcols = 1.0f32 / cols as f32;
    let n8 = cols & !7;
    let reduce = |v0: [f32; 4], v1: [f32; 4]| -> f32 {
        let v = [v1[0] + v0[0], v1[1] + v0[1], v1[2] + v0[2], v1[3] + v0[3]];
        (v[0] + v[1]) + (v[2] + v[3])
    };
    // sum
    let mut sum;
    let mut i0;
    if cols >= 8 {
        let (mut v0, mut v1) = ([0.0f32; 4], [0.0f32; 4]);
        for c in (0..n8).step_by(8) {
            for l in 0..4 {
                v0[l] += x[c + l];
                v1[l] += x[c + 4 + l];
            }
        }
        sum = reduce(v0, v1);
        i0 = n8;
    } else {
        sum = 0.0;
        i0 = 0;
    }
    for &v in &x[i0..] {
        sum = v + sum;
    }
    let mean = sum * rcols;
    // squared deviations
    let mut sq;
    if cols >= 8 {
        let (mut v0, mut v1) = ([0.0f32; 4], [0.0f32; 4]);
        for c in (0..n8).step_by(8) {
            for l in 0..4 {
                let d0 = x[c + l] - mean;
                let d1 = x[c + 4 + l] - mean;
                v0[l] = fma(d0, d0, v0[l]);
                v1[l] = fma(d1, d1, v1[l]);
            }
        }
        sq = reduce(v0, v1);
        i0 = n8;
    } else {
        sq = 0.0;
        i0 = 0;
    }
    for &v in &x[i0..] {
        let d = v - mean;
        sq = fma(d, d, sq);
    }
    let sigma = fma(sq, rcols, eps).sqrt();
    let rs = 1.0f32 / sigma;
    let mut i = 0;
    if cols >= 8 {
        for c in (0..n8).step_by(8) {
            for l in 0..4 {
                let d = x[c + l] - mean;
                out[c + l] = fma(d, alpha[c + l] * rs, beta[c + l]);
            }
            for l in 4..8 {
                let d = (x[c + l] - mean) * alpha[c + l];
                out[c + l] = fma(d, rs, beta[c + l]);
            }
        }
        i = n8;
    }
    for c in i..cols {
        let d = (x[c] - mean) * alpha[c];
        out[c] = fma(d, rs, beta[c]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exp_log_are_accurate() {
        for &v in &[-10.0f32, -1.0, -0.5, 0.0, 0.3, 1.0, 5.0, 20.0] {
            let e = exp_ps(v);
            assert!((e - v.exp()).abs() <= v.exp() * 1e-6, "exp {v}: {e}");
        }
        for &v in &[0.01f32, 0.5, 1.0, 2.0, 10.0, 1000.0] {
            let l = log_ps(v);
            assert!((l - v.ln()).abs() <= 2e-6 * v.ln().abs().max(1.0), "log {v}: {l}");
        }
        assert!(log_ps(-1.0).is_nan());
        assert_eq!(exp_ps(-1e8), 0.0);
    }

    #[test]
    fn quantize_rounds_half_even_and_saturates() {
        assert_eq!(quantize(2.5, 1.0), 2);
        assert_eq!(quantize(3.5, 1.0), 4);
        assert_eq!(quantize(-2.5, 1.0), -2);
        assert_eq!(quantize(1000.0, 1.0), 127);
        assert_eq!(quantize(-1000.0, 1.0), -128);
    }
}
