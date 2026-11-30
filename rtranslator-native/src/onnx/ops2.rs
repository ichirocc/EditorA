//! Operators used by the MADLAD / HY-MT models (MagiTranslator), with the
//! arithmetic of arm64 onnxruntime 1.31.1 (MLAS SVE kernels where they exist,
//! Eigen packet math otherwise).

use super::model::Node;
use super::tensor::{broadcast_index, broadcast_shape, Data, Tensor};

type R = Result<Vec<Tensor>, String>;

fn get<'a>(ins: &[Option<&'a Tensor>], i: usize) -> Result<&'a Tensor, String> {
    ins.get(i).copied().flatten().ok_or_else(|| format!("missing input #{i}"))
}

fn h(u: u32) -> f32 {
    f32::from_bits(u)
}

/// MlasComputeTanh (rational approximation, constant table of ORT 1.31.1).
pub fn mlas_tanh(v: f32) -> f32 {
    let x = v.max(h(0xc110_0000)).min(h(0x4110_0000));
    let x2 = x * x;
    let mut p = x2.mul_add(h(0xa59f_25c0), h(0x2a61_337e));
    for c in [0xaebd_37ff, 0x335c_0041, 0x3779_434a, 0x3a27_0ded, 0x3ba0_59dc] {
        p = p.mul_add(x2, h(c));
    }
    p *= x;
    let mut q = x2.mul_add(h(0x35a0_d3d8), h(0x38f8_95d6));
    for c in [0x3b14_aa05, 0x3ba0_59dd] {
        q = q.mul_add(x2, h(c));
    }
    p / q
}

/// MlasComputeLogistic.
pub fn mlas_logistic(v: f32) -> f32 {
    let x = v.max(h(0xc190_0000)).min(h(0x4190_0000));
    let x2 = x * x;
    let mut p = x2.mul_add(h(0x2e40_3551), h(0x33f8_4ecb));
    for c in [0x387f_413b, 0x3c0b_7d58, 0x3e7e_3f32] {
        p = p.mul_add(x2, h(c));
    }
    p *= x;
    let mut q = x2.mul_add(h(0x2b2b_c4f5), h(0x31c5_f27b));
    for c in [0x36d3_17dd, 0x3adf_153f, 0x3def_3e18, 0x3f7e_3f34] {
        q = q.mul_add(x2, h(c));
    }
    (p / q + 0.5).max(0.0).min(1.0)
}

/// Eigen psincos_float (FMA variant) for |x| below the huge-argument threshold.
fn eigen_sincos(v: f32, sine: bool) -> f32 {
    let huge = if sine { 117435.992f32 } else { 71476.0625f32 };
    if !(v.abs() < huge) {
        return if sine { v.sin() } else { v.cos() };
    }
    let mut a = v.abs();
    let y = a * 0.636_619_75_f32;
    let yr = y + 12582912.0;
    let yi = yr.to_bits() as i32;
    let y = yr - 12582912.0;
    a = y.mul_add(-1.570_796_012_878_418_f32, a);
    a = y.mul_add(-3.139_164_7e-7_f32, a);
    a = y.mul_add(-5.390_302_5e-15_f32, a);
    let sign = if sine { v.to_bits() ^ ((yi as u32) << 30) } else { ((yi.wrapping_add(1)) as u32) << 30 } & 0x8000_0000;
    let poly_sin_first = yi & 1 == 0;
    let x2 = a * a;
    let mut y1 = 2.437_226_6e-5_f32;
    for c in [-0.001_388_652_f32, 0.041_666_62_f32, -0.5, 1.0] {
        y1 = y1.mul_add(x2, c);
    }
    let mut y2 = -0.000_195_923_41_f32;
    for c in [0.008_332_687_f32, -0.166_666_62_f32] {
        y2 = y2.mul_add(x2, c);
    }
    y2 *= x2;
    y2 = y2.mul_add(a, a);
    let r = if sine == poly_sin_first { y2 } else { y1 };
    f32::from_bits(r.to_bits() ^ sign)
}

/// Eigen array op over a buffer: packets of 4, scalar std function on the tail.
fn eigen_unary(ins: &[Option<&Tensor>], packet: impl Fn(f32) -> f32, scalar: impl Fn(f32) -> f32) -> R {
    let a = get(ins, 0)?;
    let x = a.as_f32()?;
    let body = x.len() / 4 * 4;
    let v = x.iter().enumerate().map(|(i, &e)| if i < body { packet(e) } else { scalar(e) }).collect();
    Ok(vec![Tensor::f32(a.shape.clone(), v)])
}

fn unary(ins: &[Option<&Tensor>], f: impl Fn(f32) -> f32) -> R {
    let a = get(ins, 0)?;
    match &a.data {
        Data::F32(x) => Ok(vec![Tensor::f32(a.shape.clone(), x.iter().map(|&e| f(e)).collect())]),
        _ => Err(format!("expected float, got {}", a.type_name())),
    }
}

fn neg(ins: &[Option<&Tensor>]) -> R {
    let a = get(ins, 0)?;
    let data = match &a.data {
        Data::F32(x) => Data::F32(x.iter().map(|&e| -e).collect()),
        Data::I64(x) => Data::I64(x.iter().map(|&e| e.wrapping_neg()).collect()),
        Data::I32(x) => Data::I32(x.iter().map(|&e| e.wrapping_neg()).collect()),
        _ => return Err("Neg: unsupported type".into()),
    };
    Ok(vec![Tensor { shape: a.shape.clone(), data }])
}

fn abs(ins: &[Option<&Tensor>]) -> R {
    let a = get(ins, 0)?;
    let data = match &a.data {
        Data::F32(x) => Data::F32(x.iter().map(|&e| e.abs()).collect()),
        Data::I64(x) => Data::I64(x.iter().map(|&e| e.wrapping_abs()).collect()),
        Data::I32(x) => Data::I32(x.iter().map(|&e| e.wrapping_abs()).collect()),
        _ => return Err("Abs: unsupported type".into()),
    };
    Ok(vec![Tensor { shape: a.shape.clone(), data }])
}

/// Pow: exponent 2 / 3 are computed as products (ORT's fast paths), else powf.
fn pow(ins: &[Option<&Tensor>]) -> R {
    let (a, b) = (get(ins, 0)?, get(ins, 1)?);
    let x = a.as_f32()?;
    let e: Vec<f32> = match &b.data {
        Data::F32(v) => v.clone(),
        Data::I64(v) => v.iter().map(|&q| q as f32).collect(),
        Data::I32(v) => v.iter().map(|&q| q as f32).collect(),
        _ => return Err("Pow: unsupported exponent type".into()),
    };
    if e.len() == 1 {
        let p = e[0];
        let f: Box<dyn Fn(f32) -> f32> = if p == 2.0 { Box::new(|v| v * v) } else if p == 3.0 { Box::new(|v| v * v * v) } else if p == 0.5 { Box::new(|v: f32| v.sqrt()) } else { Box::new(move |v: f32| v.powf(p)) };
        return Ok(vec![Tensor::f32(a.shape.clone(), x.iter().map(|&v| f(v)).collect())]);
    }
    let shape = broadcast_shape(&a.shape, &b.shape)?;
    let (ia, ib) = (broadcast_index(&a.shape, &shape), broadcast_index(&b.shape, &shape));
    Ok(vec![Tensor::f32(shape, ia.iter().zip(&ib).map(|(&i, &j)| x[i].powf(e[j])).collect())])
}

fn min(ins: &[Option<&Tensor>]) -> R {
    let mut acc = get(ins, 0)?.clone();
    for k in 1..ins.len() {
        let b = get(ins, k)?;
        let shape = broadcast_shape(&acc.shape, &b.shape)?;
        let (ia, ib) = (broadcast_index(&acc.shape, &shape), broadcast_index(&b.shape, &shape));
        let data = match (&acc.data, &b.data) {
            (Data::F32(x), Data::F32(y)) => Data::F32(ia.iter().zip(&ib).map(|(&i, &j)| if x[i].is_nan() || y[j].is_nan() { f32::NAN } else { x[i].min(y[j]) }).collect()),
            (Data::I64(x), Data::I64(y)) => Data::I64(ia.iter().zip(&ib).map(|(&i, &j)| x[i].min(y[j])).collect()),
            (Data::I32(x), Data::I32(y)) => Data::I32(ia.iter().zip(&ib).map(|(&i, &j)| x[i].min(y[j])).collect()),
            _ => return Err("Min: unsupported types".into()),
        };
        acc = Tensor { shape, data };
    }
    Ok(vec![acc])
}

fn compare(ins: &[Option<&Tensor>], op: &str) -> R {
    let (a, b) = (get(ins, 0)?, get(ins, 1)?);
    let shape = broadcast_shape(&a.shape, &b.shape)?;
    let (ia, ib) = (broadcast_index(&a.shape, &shape), broadcast_index(&b.shape, &shape));
    fn c<T: PartialOrd>(p: T, q: T, op: &str) -> bool {
        match op {
            "Greater" => p > q,
            "Less" => p < q,
            "LessOrEqual" => p <= q,
            _ => p >= q,
        }
    }
    let v: Vec<bool> = match (&a.data, &b.data) {
        (Data::F32(x), Data::F32(y)) => ia.iter().zip(&ib).map(|(&i, &j)| c(x[i], y[j], op)).collect(),
        (Data::I64(x), Data::I64(y)) => ia.iter().zip(&ib).map(|(&i, &j)| c(x[i], y[j], op)).collect(),
        (Data::I32(x), Data::I32(y)) => ia.iter().zip(&ib).map(|(&i, &j)| c(x[i], y[j], op)).collect(),
        _ => return Err(format!("{op}: unsupported types")),
    };
    Ok(vec![Tensor { shape, data: Data::Bool(v) }])
}

fn and(ins: &[Option<&Tensor>]) -> R {
    let (a, b) = (get(ins, 0)?, get(ins, 1)?);
    let shape = broadcast_shape(&a.shape, &b.shape)?;
    let (ia, ib) = (broadcast_index(&a.shape, &shape), broadcast_index(&b.shape, &shape));
    match (&a.data, &b.data) {
        (Data::Bool(x), Data::Bool(y)) => Ok(vec![Tensor { shape, data: Data::Bool(ia.iter().zip(&ib).map(|(&i, &j)| x[i] && y[j]).collect()) }]),
        _ => Err("And: expected bool".into()),
    }
}

fn range(ins: &[Option<&Tensor>]) -> R {
    let (s, l, d) = (get(ins, 0)?, get(ins, 1)?, get(ins, 2)?);
    match (&s.data, &l.data, &d.data) {
        (Data::I64(s), Data::I64(l), Data::I64(d)) => {
            let (s, l, d) = (s[0], l[0], d[0]);
            if d == 0 {
                return Err("Range: zero delta".into());
            }
            let n = (((l - s) as f64 / d as f64).ceil()).max(0.0) as usize;
            Ok(vec![Tensor::i64(vec![n], (0..n).map(|i| s + i as i64 * d).collect())])
        }
        (Data::I32(s), Data::I32(l), Data::I32(d)) => {
            let (s, l, d) = (s[0], l[0], d[0]);
            let n = (((l - s) as f64 / d as f64).ceil()).max(0.0) as usize;
            Ok(vec![Tensor { shape: vec![n], data: Data::I32((0..n).map(|i| s + i as i32 * d).collect()) }])
        }
        (Data::F32(s), Data::F32(l), Data::F32(d)) => {
            let (s, l, d) = (s[0], l[0], d[0]);
            let n = (((l - s) / d).ceil()).max(0.0) as usize;
            Ok(vec![Tensor::f32(vec![n], (0..n).map(|i| s + i as f32 * d).collect())])
        }
        _ => Err("Range: unsupported types".into()),
    }
}

fn flatten(node: &Node, ins: &[Option<&Tensor>]) -> R {
    let a = get(ins, 0)?;
    let r = a.shape.len() as i64;
    let mut ax = node.attr_i("axis", 1);
    if ax < 0 {
        ax += r;
    }
    let ax = ax.clamp(0, r) as usize;
    let d0: usize = a.shape[..ax].iter().product();
    let d1: usize = a.shape[ax..].iter().product();
    let mut t = a.clone();
    t.shape = vec![d0, d1];
    Ok(vec![t])
}

fn scatter_nd(ins: &[Option<&Tensor>]) -> R {
    let (data, idx, upd) = (get(ins, 0)?, get(ins, 1)?, get(ins, 2)?);
    let ind = idx.to_i64_vec()?;
    let k = *idx.shape.last().ok_or("ScatterND: scalar indices")?;
    let nupd = if k == 0 { 0 } else { ind.len() / k };
    let slice: usize = data.shape[k..].iter().product();
    let st = super::tensor::strides(&data.shape);
    let mut out = data.clone();
    macro_rules! go {
        ($o:expr, $u:expr) => {{
            for n in 0..nupd {
                let mut off = 0usize;
                for d in 0..k {
                    let mut v = ind[n * k + d];
                    if v < 0 {
                        v += data.shape[d] as i64;
                    }
                    if v < 0 || v as usize >= data.shape[d] {
                        return Err("ScatterND: index out of range".into());
                    }
                    off += v as usize * st[d];
                }
                $o[off..off + slice].clone_from_slice(&$u[n * slice..(n + 1) * slice]);
            }
        }};
    }
    match (&mut out.data, &upd.data) {
        (Data::F32(o), Data::F32(u)) => go!(o, u),
        (Data::I64(o), Data::I64(u)) => go!(o, u),
        (Data::I32(o), Data::I32(u)) => go!(o, u),
        (Data::Bool(o), Data::Bool(u)) => go!(o, u),
        _ => return Err("ScatterND: type mismatch".into()),
    }
    Ok(vec![out])
}

/// Eigen's vectorised sum of a contiguous float vector that starts `off`
/// floats after a 16-byte aligned address (onnxruntime buffers are aligned):
/// scalar head up to alignment, 2 packet accumulators, packet reduce
/// (l0+l1)+(l2+l3), then head and tail added in order.
pub fn eigen_sum(x: &[f32], off: usize) -> f32 {
    let n = x.len();
    let a0 = ((4 - off % 4) % 4).min(n);
    let m = n - a0;
    if m / 4 == 0 {
        let mut it = x.iter();
        let mut s = match it.next() {
            Some(&v) => v,
            None => return 0.0,
        };
        for &v in it {
            s += v;
        }
        return s;
    }
    let a4 = a0 + m / 4 * 4;
    let a8 = a0 + m / 8 * 8;
    let mut p0 = [x[a0], x[a0 + 1], x[a0 + 2], x[a0 + 3]];
    if a4 - a0 > 4 {
        let mut p1 = [x[a0 + 4], x[a0 + 5], x[a0 + 6], x[a0 + 7]];
        let mut i = a0 + 8;
        while i < a8 {
            for l in 0..4 {
                p0[l] += x[i + l];
                p1[l] += x[i + 4 + l];
            }
            i += 8;
        }
        for l in 0..4 {
            p0[l] += p1[l];
        }
        if a4 > a8 {
            for l in 0..4 {
                p0[l] += x[a8 + l];
            }
        }
    }
    let mut s = (p0[0] + p0[1]) + (p0[2] + p0[3]);
    for &v in &x[..a0] {
        s += v;
    }
    for &v in &x[a4..] {
        s += v;
    }
    s
}

fn reduce_mean(node: &Node, ins: &[Option<&Tensor>]) -> R {
    let a = get(ins, 0)?;
    let x = a.as_f32()?;
    let r = a.shape.len();
    let axes: Vec<i64> = match ins.get(1).copied().flatten() {
        Some(t) => t.to_i64_vec()?,
        None => node.attr_ints("axes").map(|v| v.to_vec()).unwrap_or_default(),
    };
    let axes: Vec<usize> = axes.iter().map(|&q| if q < 0 { (q + r as i64) as usize } else { q as usize }).collect();
    if axes != vec![r - 1] {
        return Err(format!("ReduceMean: only the last axis is supported (got {axes:?})"));
    }
    let d = a.shape[r - 1];
    let out: Vec<f32> = x.chunks(d.max(1)).enumerate().map(|(r, row)| eigen_sum(row, r * d) / d as f32).collect();
    let mut shape = a.shape.clone();
    if node.attr_i("keepdims", 1) != 0 {
        shape[r - 1] = 1;
    } else {
        shape.pop();
    }
    Ok(vec![Tensor::f32(shape, out)])
}

/// RMSNorm of one row as onnxruntime's LayerNormImpl (simplified): squares of
/// 4-element groups rounded then added in order, fused tail; x / sqrt(ms+eps) * g.
fn rms_row(row: &[f32], gamma: &[f32], eps: f32, out: &mut [f32]) {
    let d = row.len();
    let body = d / 4 * 4;
    let mut s = 0.0f32;
    for &v in &row[..body] {
        s += v * v;
    }
    for &v in &row[body..] {
        s = v.mul_add(v, s);
    }
    let std = (s / d as f32 + eps).sqrt();
    for i in 0..d {
        out[i] = row[i] / std * gamma[i];
    }
}

fn simplified_layer_norm(node: &Node, ins: &[Option<&Tensor>]) -> R {
    let a = get(ins, 0)?;
    let x = a.as_f32()?;
    let g = get(ins, 1)?.as_f32()?;
    let eps = node.attr_f("epsilon", 1e-5);
    let d = *a.shape.last().unwrap();
    let mut out = vec![0.0f32; x.len()];
    for (row, o) in x.chunks(d).zip(out.chunks_mut(d)) {
        rms_row(row, g, eps, o);
    }
    Ok(vec![Tensor::f32(a.shape.clone(), out)])
}

fn skip_simplified_layer_norm(node: &Node, ins: &[Option<&Tensor>]) -> R {
    let a = get(ins, 0)?;
    let x = a.as_f32()?;
    let skip = get(ins, 1)?.as_f32()?;
    let g = get(ins, 2)?.as_f32()?;
    let bias = ins.get(3).copied().flatten().map(|t| t.as_f32()).transpose()?;
    let eps = node.attr_f("epsilon", 1e-5);
    let d = *a.shape.last().unwrap();
    let sum: Vec<f32> = (0..x.len()).map(|i| x[i] + skip[i % skip.len()] + bias.map_or(0.0, |b| b[i % d])).collect();
    let mut out = vec![0.0f32; x.len()];
    for (row, o) in sum.chunks(d).zip(out.chunks_mut(d)) {
        rms_row(row, g, eps, o);
    }
    Ok(vec![Tensor::f32(a.shape.clone(), out), Tensor::f32(vec![0], vec![]), Tensor::f32(vec![0], vec![]), Tensor::f32(a.shape.clone(), sum)])
}

/// com.microsoft.FastGelu: t = v*fma(B*v, v, C) (C = sqrt(2/pi), B = 0.044715*C),
/// MLAS tanh, y = (0.5*v)*(tanh+1); optional bias added to the input first.
fn fast_gelu(ins: &[Option<&Tensor>]) -> R {
    let a = get(ins, 0)?;
    let x = a.as_f32()?;
    let bias = ins.get(1).copied().flatten().map(|t| t.as_f32()).transpose()?;
    let c = f32::from_bits(0x3f4c_422a); // sqrt(2/pi)
    let b = f32::from_bits(0x3d12_2279); // 0.044715 * sqrt(2/pi)
    let d = *a.shape.last().unwrap_or(&1);
    let v: Vec<f32> = x
        .iter()
        .enumerate()
        .map(|(i, &e)| {
            let v = match bias {
                Some(bb) => e + bb[i % d],
                None => e,
            };
            let t = mlas_tanh(v * (b * v).mul_add(v, c));
            (0.5 * v) * (t + 1.0)
        })
        .collect();
    Ok(vec![Tensor::f32(a.shape.clone(), v)])
}

/// Dispatch for the operators of this module (None = not handled here).
pub fn run(node: &Node, ins: &[Option<&Tensor>]) -> Option<R> {
    let r = match (node.domain.as_str(), node.op_type.as_str()) {
        ("" | "ai.onnx", "Tanh") => unary(ins, mlas_tanh),
        ("" | "ai.onnx", "Sigmoid") => unary(ins, mlas_logistic),
        ("" | "ai.onnx", "Sin") => eigen_unary(ins, |v| eigen_sincos(v, true), f32::sin),
        ("" | "ai.onnx", "Cos") => eigen_unary(ins, |v| eigen_sincos(v, false), f32::cos),
        ("" | "ai.onnx", "Sqrt") => unary(ins, f32::sqrt),
        ("" | "ai.onnx", "Neg") => neg(ins),
        ("" | "ai.onnx", "Abs") => abs(ins),
        ("" | "ai.onnx", "Pow") => pow(ins),
        ("" | "ai.onnx", "Min") => min(ins),
        ("" | "ai.onnx", op @ ("Greater" | "Less" | "LessOrEqual" | "GreaterOrEqual")) => compare(ins, op),
        ("" | "ai.onnx", "And") => and(ins),
        ("" | "ai.onnx", "Range") => range(ins),
        ("" | "ai.onnx", "Flatten") => flatten(node, ins),
        ("" | "ai.onnx", "ScatterND") => scatter_nd(ins),
        ("" | "ai.onnx", "ReduceMean") => reduce_mean(node, ins),
        ("" | "ai.onnx", "SimplifiedLayerNormalization") => simplified_layer_norm(node, ins),
        ("com.microsoft", "SkipSimplifiedLayerNormalization") => skip_simplified_layer_norm(node, ins),
        ("com.microsoft", "FastGelu") => fast_gelu(ins),
        ("com.microsoft", "QuickGelu") => {
            let al = node.attr_f("alpha", 1.702);
            unary(ins, move |v| v * mlas_logistic(v * al))
        }
        ("com.microsoft", "MatMulNBits") => super::quant::matmul_nbits(node, ins),
        _ => return None,
    };
    Some(r)
}
