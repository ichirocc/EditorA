//! STFT as implemented by onnxruntime 1.30.0 (dft.cc): radix-2 FFT for
//! power-of-two lengths, Bluestein chirp-z otherwise, with the exact
//! complex-multiply contractions of the arm64 build. Uses the platform
//! libm sinf/cosf, as onnxruntime does.

use super::tensor::Tensor;

#[derive(Clone, Copy, Default)]
struct C {
    re: f32,
    im: f32,
}

/// a*b with re = fma(ar,br,-(ai*bi)), im = fma(ar,bi, ai*br).
#[inline]
fn mul00(a: C, b: C) -> C {
    C { re: a.re.mul_add(b.re, -(a.im * b.im)), im: a.re.mul_add(b.im, a.im * b.re) }
}
/// a*b with re = fma(ar,br,-(ai*bi)), im = fma(ai,br, ar*bi).
#[inline]
fn mul01(a: C, b: C) -> C {
    C { re: a.re.mul_add(b.re, -(a.im * b.im)), im: a.im.mul_add(b.re, a.re * b.im) }
}

fn bit_reverse(i: usize, bits: u32) -> usize {
    if bits == 0 { 0 } else { i.reverse_bits() >> (usize::BITS - bits) }
}

/// Twiddle table V (stored at bit-reversed positions), as fft_radix2.
fn twiddles(m: usize) -> Vec<C> {
    let bits = m.trailing_zeros();
    let av = -2.0f32 * std::f32::consts::PI / m as f32;
    let mut v = vec![C::default(); m];
    for i in 0..m {
        let a = i as f32 * av;
        v[bit_reverse(i, bits)] = C { re: a.cos(), im: a.sin() };
    }
    v
}

/// In-place-style radix-2 FFT of `x` (length m, already windowed).
fn fft_radix2(x: &[C], v: &[C], inverse: bool) -> Vec<C> {
    let m = x.len();
    let bits = m.trailing_zeros();
    let mut y: Vec<C> = (0..m).map(|i| x[bit_reverse(i, bits)]).collect();
    let mut i = 2;
    let mut cb = 0;
    while i <= m {
        let mid = i >> 1;
        cb += 1;
        for k in 0..mid {
            let w1 = v[bit_reverse(k, cb)];
            let w2 = v[bit_reverse(mid + k, cb)];
            let mut j = 0;
            while j < m {
                let (e, o) = (y[k + j], y[k + j + mid]);
                let t = mul00(w1, o);
                let s = mul01(w2, o);
                y[k + j] = C { re: e.re + t.re, im: e.im + t.im };
                y[k + j + mid] = C { re: e.re + s.re, im: e.im + s.im };
                j += i;
            }
        }
        i <<= 1;
    }
    if inverse {
        let d = m as f32;
        for c in &mut y {
            c.re /= d;
            c.im /= d;
        }
    }
    y
}

/// Precomputed state for one DFT length.
struct Plan {
    n: usize,
    m: usize,
    v: Vec<C>,
    chirp: Vec<C>,
    b_fft: Vec<C>,
}

impl Plan {
    fn new(n: usize) -> Plan {
        if n.is_power_of_two() {
            return Plan { n, m: n, v: twiddles(n), chirp: vec![], b_fft: vec![] };
        }
        let mut m = 1;
        while m < 2 * n - 1 {
            m <<= 1;
        }
        let v = twiddles(m);
        let mut chirp = vec![C::default(); m];
        let mut b = vec![C::default(); m];
        let dp = -1.0f32 * std::f32::consts::PI;
        for k in 0..n {
            let e = dp * k as f32 * k as f32 / n as f32;
            chirp[k] = C { re: e.cos(), im: e.sin() };
            b[k] = C { re: chirp[k].re, im: -chirp[k].im };
        }
        for k in m - n + 1..m {
            b[k] = b[m - k];
        }
        let b_fft = fft_radix2(&b, &v, false);
        Plan { n, m, v, chirp, b_fft }
    }

    /// Forward real DFT of a windowed frame; returns the first `nout` bins.
    fn run(&self, frame: &[f32], window: Option<&[f32]>, nout: usize) -> Vec<C> {
        let w = |k: usize| window.map_or(1.0, |w| w[k]);
        if self.chirp.is_empty() {
            let x: Vec<C> = (0..self.m).map(|k| if k < frame.len() { C { re: frame[k] * w(k), im: 0.0 * w(k) } } else { C::default() }).collect();
            let mut y = fft_radix2(&x, &self.v, false);
            y.truncate(nout);
            return y;
        }
        let mut a = vec![C::default(); self.m];
        for k in 0..self.n.min(frame.len()) {
            let x = C { re: frame[k] * w(k), im: 0.0 * w(k) };
            a[k] = mul00(x, self.chirp[k]);
        }
        let mut a = fft_radix2(&a, &self.v, false);
        for (ai, bi) in a.iter_mut().zip(&self.b_fft) {
            *ai = mul01(*ai, *bi);
        }
        let a = fft_radix2(&a, &self.v, true);
        (0..nout).map(|i| mul00(a[if i == 0 { 0 } else { self.m - i }], self.chirp[i])).collect()
    }
}

/// ONNX STFT (opset 17) for real signals [batch, len, 1].
pub fn stft(onesided: bool, ins: &[Option<&Tensor>]) -> Result<Vec<Tensor>, String> {
    let sig = ins[0].ok_or("missing signal")?;
    let x = sig.as_f32()?;
    if !(sig.shape.len() == 2 || (sig.shape.len() == 3 && sig.shape[2] == 1)) {
        return Err("STFT: only real [batch, len, 1] signals are supported".into());
    }
    let step = ins.get(1).copied().flatten().ok_or("missing frame_step")?.to_i64_vec()?[0] as usize;
    let window = ins.get(2).copied().flatten().map(|t| t.as_f32()).transpose()?;
    let flen = match ins.get(3).copied().flatten() {
        Some(t) => t.to_i64_vec()?[0] as usize,
        None => window.ok_or("STFT needs window or frame_length")?.len(),
    };
    let (batch, len) = (sig.shape[0], sig.shape[1]);
    if flen == 0 || step == 0 || len < flen {
        return Err("STFT: bad frame parameters".into());
    }
    let frames = (len - flen) / step + 1;
    let bins = if onesided { flen / 2 + 1 } else { flen };
    let plan = Plan::new(flen);
    let mut out = Vec::with_capacity(batch * frames * bins * 2);
    for b in 0..batch {
        for f in 0..frames {
            let s = b * len + f * step;
            for c in plan.run(&x[s..s + flen], window, bins) {
                out.push(c.re);
                out.push(c.im);
            }
        }
    }
    Ok(vec![Tensor::f32(vec![batch, frames, bins, 2], out)])
}
