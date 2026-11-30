//! Quantized operators (arm64 onnxruntime 1.30.0 semantics).

use super::tensor::{broadcast_index, broadcast_shape, Data, Tensor};

type R = Result<Vec<Tensor>, String>;

/// Integer view (as i32) of a uint8/int8 tensor.
fn ints(t: &Tensor) -> Result<Vec<i32>, String> {
    match &t.data {
        Data::U8(v) => Ok(v.iter().map(|&x| x as i32).collect()),
        Data::I8(v) => Ok(v.iter().map(|&x| x as i32).collect()),
        _ => Err(format!("expected 8-bit tensor, got {}", t.type_name())),
    }
}

/// Dynamic uint8 quantization parameters as ORT's GetQuantizationParameter:
/// range extended to include 0, scale = (max-min)/255, zp = round(-min/scale).
pub fn dyn_params(x: &[f32]) -> (f32, u8) {
    let (mut mn, mut mx) = (0.0f32, 0.0f32);
    for &v in x {
        mn = mn.min(v);
        mx = mx.max(v);
    }
    let scale = (mx - mn) / 255.0;
    let zp = if scale == 0.0 { 0.0 } else { (0.0 - mn / scale).clamp(0.0, 255.0).round_ties_even() };
    (if scale == 0.0 { 1.0 } else { scale }, zp as u8)
}

/// MlasQuantizeLinear (NEON): round-to-nearest-even(x / scale) + zp, saturated.
pub fn quantize_u8(x: &[f32], scale: f32, zp: u8) -> Vec<u8> {
    x.iter().map(|&v| ((v / scale).round_ties_even() + zp as f32).clamp(0.0, 255.0) as u8).collect()
}

pub fn dynamic_quantize_linear(ins: &[Option<&Tensor>]) -> R {
    let a = ins[0].ok_or("missing input")?;
    let x = a.as_f32()?;
    let (scale, zp) = dyn_params(x);
    Ok(vec![
        Tensor { shape: a.shape.clone(), data: Data::U8(quantize_u8(x, scale, zp)) },
        Tensor::f32(vec![], vec![scale]),
        Tensor { shape: vec![], data: Data::U8(vec![zp]) },
    ])
}

pub fn dequantize_linear(axis: i64, ins: &[Option<&Tensor>]) -> R {
    let a = ins[0].ok_or("missing input")?;
    let x = match &a.data {
        Data::I32(v) => v.clone(),
        _ => ints(a)?,
    };
    let sc = ins[1].ok_or("missing scale")?.as_f32()?;
    let zp = match ins.get(2).copied().flatten() {
        Some(t) => match &t.data {
            Data::I32(v) => v.clone(),
            _ => ints(t)?,
        },
        None => vec![0; sc.len()],
    };
    let out: Vec<f32> = if sc.len() == 1 {
        x.iter().map(|&v| (v - zp[0]) as f32 * sc[0]).collect()
    } else {
        let r = a.shape.len() as i64;
        let ax = (if axis < 0 { axis + r } else { axis }) as usize;
        let inner: usize = a.shape[ax + 1..].iter().product();
        let d = a.shape[ax];
        x.iter().enumerate().map(|(i, &v)| { let c = (i / inner) % d; (v - zp[c]) as f32 * sc[c] }).collect()
    };
    Ok(vec![Tensor::f32(a.shape.clone(), out)])
}

/// Integer matmul A(u8/i8, zp scalar) x B(u8/i8, per-column zp) -> f32 with
/// output = acc * (a_scale * b_scale[j]) (+ bias[j]).
fn qgemm(a: &Tensor, aq: &[i32], azp: i32, ascale: f32, b: &Tensor, bzp: &[i32], bscale: &[f32], bias: Option<&[f32]>) -> R {
    let bq = ints(b)?;
    let (ar, br) = (a.shape.len(), b.shape.len());
    let (m, k) = (a.shape[ar - 2], a.shape[ar - 1]);
    let (k2, n) = (b.shape[br - 2], b.shape[br - 1]);
    if k != k2 {
        return Err(format!("inner dims {k} != {k2}"));
    }
    let batch = broadcast_shape(&a.shape[..ar - 2], &b.shape[..br - 2])?;
    let ia = broadcast_index(&a.shape[..ar - 2], &batch);
    let ib = broadcast_index(&b.shape[..br - 2], &batch);
    let mut out = vec![0.0f32; ia.len() * m * n];
    let mul: Vec<f32> = (0..n).map(|j| ascale * bscale[if bscale.len() == 1 { 0 } else { j }]).collect();
    let bz: Vec<i32> = (0..n).map(|j| bzp[if bzp.len() == 1 { 0 } else { j }]).collect();
    for (bi, (&pa, &pb)) in ia.iter().zip(&ib).enumerate() {
        // a' = a - a_zp (exact, small), row sums for the B zero-point term.
        let ap: Vec<i32> = aq[pa * m * k..(pa + 1) * m * k].iter().map(|&v| v - azp).collect();
        let yb = &bq[pb * k * n..(pb + 1) * k * n];
        let o = &mut out[bi * m * n..(bi + 1) * m * n];
        super::par::for_column_chunks(o, m, n, |j0, j1, o| {
            let w = j1 - j0;
            let mut acc = vec![0i32; w];
            for i in 0..m {
                acc.iter_mut().for_each(|x| *x = 0);
                let arow = &ap[i * k..(i + 1) * k];
                let mut suma = 0i32;
                for (t, &av) in arow.iter().enumerate() {
                    suma += av;
                    if av == 0 {
                        continue;
                    }
                    let brow = &yb[t * n + j0..t * n + j1];
                    for (x, &bv) in acc.iter_mut().zip(brow) {
                        *x += av * bv;
                    }
                }
                for jj in 0..w {
                    let j = j0 + jj;
                    // Same exact integer as sum((a-azp)*(b-bzp)).
                    let v = acc[jj] - bz[j] * suma;
                    let mut y = v as f32 * mul[j];
                    if let Some(bv) = bias {
                        y += bv[j];
                    }
                    o[i * w + jj] = y;
                }
            }
        });
    }
    let mut shape = batch;
    shape.push(m);
    shape.push(n);
    Ok(vec![Tensor::f32(shape, out)])
}

fn opt_ints(t: Option<&Tensor>) -> Result<Vec<i32>, String> {
    t.map(ints).unwrap_or(Ok(vec![0]))
}

/// com.microsoft.DynamicQuantizeMatMul: A f32, B, b_scale, b_zero_point?, bias?
pub fn dynamic_quantize_matmul(ins: &[Option<&Tensor>]) -> R {
    let a = ins[0].ok_or("missing A")?;
    let x = a.as_f32()?;
    let (s, zp) = dyn_params(x);
    let aq: Vec<i32> = quantize_u8(x, s, zp).into_iter().map(|v| v as i32).collect();
    let b = ins[1].ok_or("missing B")?;
    let bs = ins[2].ok_or("missing b_scale")?.as_f32()?;
    let bz = opt_ints(ins.get(3).copied().flatten())?;
    let bias = ins.get(4).copied().flatten().map(|t| t.as_f32()).transpose()?;
    qgemm(a, &aq, zp as i32, s, b, &bz, bs, bias)
}

/// com.microsoft.MatMulIntegerToFloat: A, B, a_scale, b_scale, a_zp?, b_zp?, bias?
pub fn matmul_integer_to_float(ins: &[Option<&Tensor>]) -> R {
    let a = ins[0].ok_or("missing A")?;
    let aq = ints(a)?;
    let b = ins[1].ok_or("missing B")?;
    let asc = ins[2].ok_or("missing a_scale")?.as_f32()?[0];
    let bs = ins[3].ok_or("missing b_scale")?.as_f32()?;
    let az = opt_ints(ins.get(4).copied().flatten())?[0];
    let bz = opt_ints(ins.get(5).copied().flatten())?;
    let bias = ins.get(6).copied().flatten().map(|t| t.as_f32()).transpose()?;
    qgemm(a, &aq, az, asc, b, &bz, bs, bias)
}

/// ConvInteger (N, C, spatial...) with explicit pads/strides/dilations, group 1.
/// Exact int32 arithmetic.
pub fn conv_integer(node: &super::model::Node, ins: &[Option<&Tensor>]) -> R {
    let x = ins[0].ok_or("missing X")?;
    let w = ins[1].ok_or("missing W")?;
    let xq = ints(x)?;
    let wq = ints(w)?;
    let xz = opt_ints(ins.get(2).copied().flatten())?[0];
    let wz = opt_ints(ins.get(3).copied().flatten())?;
    if node.attr_i("group", 1) != 1 {
        return Err("ConvInteger: group != 1 not supported".into());
    }
    if let Some(ap) = node.attr_s("auto_pad") {
        if ap != b"NOTSET" { return Err("ConvInteger: auto_pad not supported".into()); }
    }
    let sd = x.shape.len() - 2;
    let (n, c) = (x.shape[0], x.shape[1]);
    let m = w.shape[0];
    let ks = &w.shape[2..];
    let ones = vec![1i64; sd];
    let zeros = vec![0i64; 2 * sd];
    let st = node.attr_ints("strides").unwrap_or(&ones).to_vec();
    let dl = node.attr_ints("dilations").unwrap_or(&ones).to_vec();
    let pd = node.attr_ints("pads").unwrap_or(&zeros).to_vec();
    let ins_sp = &x.shape[2..];
    let osp: Vec<usize> = (0..sd).map(|d| ((ins_sp[d] as i64 + pd[d] + pd[d + sd] - dl[d] * (ks[d] as i64 - 1) - 1) / st[d] + 1) as usize).collect();
    let on: usize = osp.iter().product();
    let kn: usize = ks.iter().product();
    let isz: usize = ins_sp.iter().product();
    let mut out = vec![0i32; n * m * on];
    let unravel = |mut i: usize, dims: &[usize]| { let mut v = vec![0usize; dims.len()]; for d in (0..dims.len()).rev() { v[d] = i % dims[d]; i /= dims[d]; } v };
    for b in 0..n {
        for oc in 0..m {
            let z = wz[if wz.len() == 1 { 0 } else { oc }];
            for o in 0..on {
                let oi = unravel(o, &osp);
                let mut acc = 0i32;
                for ic in 0..c {
                    for k in 0..kn {
                        let ki = unravel(k, ks);
                        let mut off = 0usize;
                        let mut inside = true;
                        for d in 0..sd {
                            let p = oi[d] as i64 * st[d] - pd[d] + ki[d] as i64 * dl[d];
                            if p < 0 || p >= ins_sp[d] as i64 { inside = false; break; }
                            off = off * ins_sp[d] + p as usize;
                        }
                        let xv = if inside { xq[(b * c + ic) * isz + off] } else { xz };
                        acc += (xv - xz) * (wq[(oc * c + ic) * kn + k] - z);
                    }
                }
                out[(b * m + oc) * on + o] = acc;
            }
        }
    }
    let mut shape = vec![n, m];
    shape.extend(osp);
    Ok(vec![Tensor { shape, data: Data::I32(out) }])
}

/// com.microsoft.MatMulNBits with accuracy_level 4 (int8 activations), as
/// onnxruntime 1.31.1 runs it on arm64 with i8mm (Pixel 10: Tensor G5):
/// * 4 bit: A is quantised per K-block (q = rne(a * 127/amax), sa = 1/(127/amax)),
///   per block acc = fma(sb*(8-zp), sa*sum(q), acc) then
///   acc = fma(float(16*sum(q*(w-8))), (sb/16)*sa, acc)  (smmla kernel);
/// * 8 bit: sa = amax/127, acc = fma(float(sum(q*w)), sb*sa, acc) over blocks
///   (usdot kernel), plus a correction sum_b fma(sa*sum(q), -(zp*sb)) added at the end.
pub fn matmul_nbits(node: &super::model::Node, ins: &[Option<&Tensor>]) -> R {
    let a = ins[0].ok_or("missing A")?;
    let x = a.as_f32()?;
    let k = node.attr_i("K", 0) as usize;
    let n = node.attr_i("N", 0) as usize;
    let bits = node.attr_i("bits", 4) as usize;
    let bl = node.attr_i("block_size", 0) as usize;
    if node.attr_i("accuracy_level", 0) != 4 {
        return Err("MatMulNBits: only accuracy_level 4 is supported".into());
    }
    if !(bits == 4 || bits == 8) || bl == 0 || k % bl != 0 {
        return Err(format!("MatMulNBits: unsupported bits {bits} / block {bl} / K {k}"));
    }
    let nb = k / bl;
    let bdata = match &ins[1].ok_or("missing B")?.data {
        Data::U8(v) => v,
        _ => return Err("MatMulNBits: B must be uint8".into()),
    };
    let scales = ins[2].ok_or("missing scales")?.as_f32()?;
    let zpt = ins.get(3).copied().flatten();
    let zps: Vec<u8> = match zpt.map(|t| &t.data) {
        Some(Data::U8(v)) => v.clone(),
        None => vec![],
        _ => return Err("MatMulNBits: zero points must be uint8".into()),
    };
    let bias = ins.get(5).copied().flatten().map(|t| t.as_f32()).transpose()?;
    if ins.get(4).copied().flatten().is_some() {
        return Err("MatMulNBits: g_idx is not supported".into());
    }
    let mid = 1i32 << (bits - 1);
    let zp_of = |j: usize, b: usize| -> i32 {
        if zps.is_empty() {
            return mid;
        }
        if bits == 4 {
            let per = (nb + 1) / 2;
            let byte = zps[j * per + b / 2];
            (if b % 2 == 0 { byte & 15 } else { byte >> 4 }) as i32
        } else {
            zps[j * nb + b] as i32
        }
    };
    let blob = bl * bits / 8;
    let w_of = |j: usize, kk: usize| -> i32 {
        let b = kk / bl;
        let o = kk % bl;
        let base = (j * nb + b) * blob;
        if bits == 4 {
            let byte = bdata[base + o / 2];
            (if o % 2 == 0 { byte & 15 } else { byte >> 4 }) as i32
        } else {
            bdata[base + o] as i32
        }
    };
    if a.shape.last() != Some(&k) {
        return Err("MatMulNBits: A's last dimension must be K".into());
    }
    let m = x.len() / k.max(1);
    // Unpack B once to i8-range values (w - 8 for 4 bit, w for 8 bit) per column.
    let wcol: Vec<i16> = (0..n * k).map(|idx| {
        let (j, kk) = (idx / k, idx % k);
        let w = w_of(j, kk);
        (if bits == 4 { w - 8 } else { w }) as i16
    }).collect();
    let mut out = vec![0.0f32; m * n];
    for i in 0..m {
        let row = &x[i * k..(i + 1) * k];
        // A quantisation per block.
        let mut q = vec![0i32; k];
        let mut sa = vec![0.0f32; nb];
        let mut at = vec![0.0f32; nb];
        for b in 0..nb {
            let blk = &row[b * bl..(b + 1) * bl];
            let amax = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let r = if amax != 0.0 { 127.0f32 / amax } else { 0.0 };
            let s = if bits == 4 { if r != 0.0 { 1.0 / r } else { 0.0 } } else { amax / 127.0 };
            let mut sum = 0i32;
            for (t, &v) in blk.iter().enumerate() {
                let qv = (v * r).round_ties_even().clamp(-128.0, 127.0) as i32;
                let qv = if bits == 4 { qv.max(-127) } else { qv };
                q[b * bl + t] = qv;
                sum += qv;
            }
            sa[b] = s;
            at[b] = s * sum as f32;
        }
        let orow = &mut out[i * n..(i + 1) * n];
        super::par::for_column_chunks(orow, 1, n, |j0, j1, o| {
            for j in j0..j1 {
                let wc = &wcol[j * k..(j + 1) * k];
                let mut acc = 0.0f32;
                if bits == 4 {
                    for b in 0..nb {
                        let sb = scales[j * nb + b];
                        let bt = sb * (8 - zp_of(j, b)) as f32;
                        acc = bt.mul_add(at[b], acc);
                        let mut dot = 0i32;
                        for t in b * bl..(b + 1) * bl {
                            dot += q[t] * wc[t] as i32;
                        }
                        acc = ((dot * 16) as f32).mul_add((sb / 16.0) * sa[b], acc);
                    }
                } else if j >= n - n % 4 {
                    // Column remainder (N mod 4): usdot into 4 lanes (lane l gets
                    // k = 16c+4l..16c+4l+3), per block lane-wise fma, then
                    // faddp twice: (l0+l1)+(l2+l3).
                    let mut lanes = [0.0f32; 4];
                    for b in 0..nb {
                        let scl = scales[j * nb + b] * sa[b];
                        let mut d = [0i32; 4];
                        for t in b * bl..(b + 1) * bl {
                            d[(t % 16) / 4] += q[t] * wc[t] as i32;
                        }
                        for l in 0..4 {
                            lanes[l] = (d[l] as f32).mul_add(scl, lanes[l]);
                        }
                    }
                    acc = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
                    let mut corr = 0.0f32;
                    for b in 0..nb {
                        let bz = -((zp_of(j, b) as f32) * scales[j * nb + b]);
                        corr = at[b].mul_add(bz, corr);
                    }
                    acc += corr;
                } else {
                    for b in 0..nb {
                        let sb = scales[j * nb + b];
                        let mut dot = 0i32;
                        for t in b * bl..(b + 1) * bl {
                            dot += q[t] * wc[t] as i32;
                        }
                        acc = (dot as f32).mul_add(sb * sa[b], acc);
                    }
                    let mut corr = 0.0f32;
                    for b in 0..nb {
                        let bz = -((zp_of(j, b) as f32) * scales[j * nb + b]);
                        corr = at[b].mul_add(bz, corr);
                    }
                    acc = corr + acc;
                }
                if let Some(bv) = bias {
                    acc += bv[j];
                }
                o[j - j0] = acc;
            }
        });
    }
    let mut shape = a.shape.clone();
    *shape.last_mut().unwrap() = n;
    Ok(vec![Tensor::f32(shape, out)])
}
