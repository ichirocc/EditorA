//! ggml block formats used by the PLaMo GGUF (Q4_K, Q6_K, F32, F16) and their dequantisation, as
//! ggml-quants.c computes it on arm64 (clang contracts `d * q - m` into one fused multiply-add).

pub const QK_K: usize = 256;
pub const Q4_K_BYTES: usize = 144;
pub const Q6_K_BYTES: usize = 210;
pub const GGML_F32: u32 = 0;
pub const GGML_F16: u32 = 1;
pub const GGML_Q4_K: u32 = 12;
pub const GGML_Q6_K: u32 = 14;

pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if man == 0 {
            sign
        } else {
            // subnormal: normalise
            let mut e = 127 - 15 + 1;
            let mut m = man;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | ((e as u32) << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (man << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

/// IEEE round-to-nearest-even f32 -> f16 (as the hardware conversion used by ggml on arm64).
pub fn f32_to_f16(f: f32) -> u16 {
    let x = f.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let exp = ((x >> 23) & 0xff) as i32;
    let man = x & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = man | 0x80_0000;
        let shift = (14 - e) as u32;
        let mut r = (m >> shift) as u16;
        let rem = m & ((1 << shift) - 1);
        let half = 1 << (shift - 1);
        if rem > half || (rem == half && (r & 1) == 1) {
            r += 1;
        }
        return sign | r;
    }
    let mut r = ((e as u32) << 10 | (man >> 13)) as u16;
    let rem = man & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (r & 1) == 1) {
        r += 1;
    }
    sign | r
}

fn le16(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}

pub fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    }
}

pub fn dequant_q4_k(blocks: &[u8], out: &mut [f32]) {
    for (bi, blk) in blocks.chunks_exact(Q4_K_BYTES).enumerate() {
        let d = f16_to_f32(le16(blk, 0));
        let dmin = f16_to_f32(le16(blk, 2));
        let scales = &blk[4..16];
        let mut q = &blk[16..144];
        let y = &mut out[bi * QK_K..(bi + 1) * QK_K];
        let mut is = 0;
        let mut o = 0;
        for _ in 0..4 {
            let (sc, m) = scale_min_k4(is, scales);
            let (d1, m1) = (d * sc as f32, dmin * m as f32);
            let (sc, m) = scale_min_k4(is + 1, scales);
            let (d2, m2) = (d * sc as f32, dmin * m as f32);
            for l in 0..32 {
                y[o + l] = d1.mul_add((q[l] & 0xF) as f32, -m1);
            }
            for l in 0..32 {
                y[o + 32 + l] = d2.mul_add((q[l] >> 4) as f32, -m2);
            }
            o += 64;
            q = &q[32..];
            is += 2;
        }
    }
}

pub fn dequant_q6_k(blocks: &[u8], out: &mut [f32]) {
    for (bi, blk) in blocks.chunks_exact(Q6_K_BYTES).enumerate() {
        let d = f16_to_f32(le16(blk, 208));
        let y = &mut out[bi * QK_K..(bi + 1) * QK_K];
        for n in 0..2 {
            let ql = &blk[n * 64..];
            let qh = &blk[128 + n * 32..];
            let sc = &blk[192 + n * 8..];
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i32 - 32;
                let q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                let s = |k: usize| sc[is + k] as i8 as f32;
                y[n * 128 + l] = d * s(0) * q1 as f32;
                y[n * 128 + l + 32] = d * s(2) * q2 as f32;
                y[n * 128 + l + 64] = d * s(4) * q3 as f32;
                y[n * 128 + l + 96] = d * s(6) * q4 as f32;
            }
        }
    }
}

/// ggml_compute_forward_rms_norm_f32: sum of squares in double, scale = 1/sqrtf(mean + eps).
pub fn rms_norm(x: &[f32], eps: f32, out: &mut [f32]) {
    let mut sum = 0.0f64;
    for &v in x {
        sum += (v * v) as f64;
    }
    let mean = (sum / x.len() as f64) as f32;
    let scale = 1.0f32 / (mean + eps).sqrt();
    for (o, &v) in out.iter_mut().zip(x) {
        *o = v * scale;
    }
}
