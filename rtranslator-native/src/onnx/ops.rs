//! Operator implementations (ONNX opset 13-17 semantics).

use super::model::{Attr, Node};
use super::tensor::{broadcast_index, broadcast_shape, strides, Data, Tensor};
use std::collections::HashMap;

type R = Result<Vec<Tensor>, String>;

fn get<'a>(ins: &[Option<&'a Tensor>], i: usize) -> Result<&'a Tensor, String> {
    ins.get(i).copied().flatten().ok_or_else(|| format!("missing input #{i}"))
}

fn opt<'a>(ins: &[Option<&'a Tensor>], i: usize) -> Option<&'a Tensor> {
    ins.get(i).copied().flatten()
}

fn norm_axis(a: i64, rank: usize) -> Result<usize, String> {
    let r = rank as i64;
    let v = if a < 0 { a + r } else { a };
    if v < 0 || v >= r.max(1) {
        return Err(format!("axis {a} out of range for rank {rank}"));
    }
    Ok(v as usize)
}

pub fn run_node(node: &Node, ins: &[Option<&Tensor>], scope: &[&HashMap<String, Tensor>]) -> R {
    if let Some(r) = super::ops2::run(node, ins) {
        return r;
    }
    let dom = node.domain.as_str();
    match (dom, node.op_type.as_str()) {
        ("" | "ai.onnx", op) => match op {
            "Add" | "Sub" | "Mul" | "Div" | "Max" => binary_arith(node, ins),
            "Equal" => equal(ins),
            "Where" => where_(ins),
            "Not" => not(ins),
            "Cast" => cast(node, ins),
            "Relu" => unary_f32(ins, |x| if x > 0.0 { x } else { 0.0 }),
            "Floor" => unary_f32(ins, f32::floor),
            "Log" => eigen_log(ins),
            "Erf" => unary_f32(ins, mlas_erf),
            "STFT" => super::signal::stft(node.attr_i("onesided", 1) != 0, ins),
            "ConvInteger" => super::quant::conv_integer(node, ins),
            "Clip" => clip(ins),
            "Shape" => shape(ins),
            "Reshape" => reshape(node, ins),
            "Unsqueeze" => unsqueeze(ins),
            "Transpose" => transpose(node, ins),
            "Concat" => concat(node, ins),
            "Gather" => gather(node, ins),
            "Slice" => slice(ins),
            "Expand" => expand(ins),
            "CumSum" => cumsum(node, ins),
            "ConstantOfShape" => constant_of_shape(node, ins),
            "Pad" => pad(node, ins),
            "ReduceMax" => reduce_max(node, ins),
            "Softmax" => softmax(node, ins),
            "LayerNormalization" => layer_norm(node, ins, None),
            "MatMul" => matmul(ins, false, false, 1.0, b_const(node)),
            "If" => if_(node, ins, scope),
            "DynamicQuantizeLinear" => super::quant::dynamic_quantize_linear(ins),
            "DequantizeLinear" => super::quant::dequantize_linear(node.attr_i("axis", 1), ins),
            other => Err(format!("operator {other} is not implemented yet")),
        },
        ("com.microsoft", "FusedMatMul") => matmul(ins, node.attr_i("transA", 0) != 0, node.attr_i("transB", 0) != 0, node.attr_f("alpha", 1.0), b_const(node)),
        ("com.microsoft", "DynamicQuantizeMatMul") => super::quant::dynamic_quantize_matmul(ins),
        ("com.microsoft", "MatMulIntegerToFloat") => super::quant::matmul_integer_to_float(ins),
        ("com.microsoft", "Gelu") => unary_f32(ins, |x| (0.5 * x) * (mlas_erf(x * std::f32::consts::FRAC_1_SQRT_2) + 1.0)),
        ("ai.onnx.contrib", "BpeDecoder") => super::contrib::bpe_decoder(node, ins),
        ("com.microsoft", "SkipLayerNormalization") => skip_layer_norm(node, ins),
        (d, op) => Err(format!("operator {d}::{op} is not implemented yet")),
    }
}

// ---------------------------------------------------------------- element-wise

/// Error function, single precision (Abramowitz–Stegun-free rational form
/// replaced later by the exact ORT kernel once characterised).
pub fn erf_f32(x: f32) -> f32 {
    // Computed in double and rounded: within 0.5 ulp of the true value.
    erf_f64(x as f64) as f32
}

fn erf_f64(x: f64) -> f64 {
    // W. J. Cody's rational approximations (max rel. error ~1e-16).
    let ax = x.abs();
    let r = if ax < 0.5 {
        let t = x * x;
        let p = [3.209377589138469472562e3, 3.774852376853020208137e2, 1.138641541510501556495e2, 3.161123743870565596947, 1.857777061846031526730e-1];
        let q = [2.844236833439170622273e3, 1.282616526077372275645e3, 2.440246379344441733056e2, 2.360129095234412093499e1, 1.0];
        let num = (((p[4] * t + p[3]) * t + p[2]) * t + p[1]) * t + p[0];
        let den = (((q[4] * t + q[3]) * t + q[2]) * t + q[1]) * t + q[0];
        return x * num / den;
    } else if ax < 4.0 {
        let p = [1.23033935479799725272e3, 2.05107837782607146532e3, 1.71204761263407058314e3, 8.81952221241769090411e2, 2.98635138197400131132e2, 6.61191906371416294775e1, 8.88314979438837594118, 5.64188496988670089180e-1, 2.15311535474403846343e-8];
        let q = [1.23033935480374942043e3, 3.43936767414372163696e3, 4.36261909014324715820e3, 3.29079923573345962678e3, 1.62138957456669018874e3, 5.37181101862009857509e2, 1.17693950891312499305e2, 1.57449261107098347253e1, 1.0];
        let mut num = p[8];
        let mut den = q[8];
        for i in (0..8).rev() {
            num = num * ax + p[i];
            den = den * ax + q[i];
        }
        1.0 - (-ax * ax).exp() * num / den
    } else {
        let t = 1.0 / (ax * ax);
        let p = [-6.58749161529837803157e-4, -1.60837851487422766278e-2, -1.25781726111229246204e-1, -3.60344899949804439429e-1, -3.05326634961232344035e-1, -1.63153871373020978498e-2];
        let q = [2.33520497626869185443e-3, 6.05183413124413191178e-2, 5.27905102951428412248e-1, 1.87295284992346725209, 2.56852019228982242072, 1.0];
        let mut num = p[5];
        let mut den = q[5];
        for i in (0..5).rev() {
            num = num * t + p[i];
            den = den * t + q[i];
        }
        let v = (0.5641895835477562869480795 + t * num / den) / ax;
        1.0 - (-ax * ax).exp() * v
    };
    if x < 0.0 {
        -r
    } else {
        r
    }
}

fn unary_f32(ins: &[Option<&Tensor>], f: impl Fn(f32) -> f32) -> R {
    let a = get(ins, 0)?;
    Ok(vec![Tensor::f32(a.shape.clone(), a.as_f32()?.iter().map(|&x| f(x)).collect())])
}

fn binary_arith(node: &Node, ins: &[Option<&Tensor>]) -> R {
    let (a, b) = (get(ins, 0)?, get(ins, 1)?);
    let shape = broadcast_shape(&a.shape, &b.shape)?;
    let (ia, ib) = (broadcast_index(&a.shape, &shape), broadcast_index(&b.shape, &shape));
    let op = node.op_type.as_str();
    macro_rules! go {
        ($x:expr, $y:expr, $C:ident, $max:expr) => {{
            let v = ia
                .iter()
                .zip(&ib)
                .map(|(&i, &j)| {
                    let (p, q) = ($x[i], $y[j]);
                    match op {
                        "Add" => p + q,
                        "Sub" => p - q,
                        "Mul" => p * q,
                        "Div" => p / q,
                        _ => $max(p, q),
                    }
                })
                .collect();
            Data::$C(v)
        }};
    }
    let data = match (&a.data, &b.data) {
        (Data::F32(x), Data::F32(y)) => go!(x, y, F32, |p: f32, q: f32| if p.is_nan() || q.is_nan() { f32::NAN } else { p.max(q) }),
        (Data::I64(x), Data::I64(y)) => {
            if op == "Div" && y.iter().any(|&v| v == 0) {
                return Err("integer division by zero".into());
            }
            go!(x, y, I64, |p: i64, q: i64| p.max(q))
        }
        (Data::I32(x), Data::I32(y)) => {
            if op == "Div" && y.iter().any(|&v| v == 0) {
                return Err("integer division by zero".into());
            }
            go!(x, y, I32, |p: i32, q: i32| p.max(q))
        }
        _ => return Err(format!("{op}: unsupported types {} / {}", a.type_name(), b.type_name())),
    };
    Ok(vec![Tensor { shape, data }])
}

fn equal(ins: &[Option<&Tensor>]) -> R {
    let (a, b) = (get(ins, 0)?, get(ins, 1)?);
    let shape = broadcast_shape(&a.shape, &b.shape)?;
    let (ia, ib) = (broadcast_index(&a.shape, &shape), broadcast_index(&b.shape, &shape));
    let v: Vec<bool> = match (&a.data, &b.data) {
        (Data::F32(x), Data::F32(y)) => ia.iter().zip(&ib).map(|(&i, &j)| x[i] == y[j]).collect(),
        (Data::Bool(x), Data::Bool(y)) => ia.iter().zip(&ib).map(|(&i, &j)| x[i] == y[j]).collect(),
        _ => {
            let (x, y) = (a.to_i64_vec()?, b.to_i64_vec()?);
            ia.iter().zip(&ib).map(|(&i, &j)| x[i] == y[j]).collect()
        }
    };
    Ok(vec![Tensor { shape, data: Data::Bool(v) }])
}

fn not(ins: &[Option<&Tensor>]) -> R {
    let a = get(ins, 0)?;
    match &a.data {
        Data::Bool(v) => Ok(vec![Tensor { shape: a.shape.clone(), data: Data::Bool(v.iter().map(|x| !x).collect()) }]),
        _ => Err("Not expects bool".into()),
    }
}

fn where_(ins: &[Option<&Tensor>]) -> R {
    let (c, x, y) = (get(ins, 0)?, get(ins, 1)?, get(ins, 2)?);
    let cond = match &c.data {
        Data::Bool(v) => v,
        _ => return Err("Where condition must be bool".into()),
    };
    let shape = broadcast_shape(&broadcast_shape(&c.shape, &x.shape)?, &y.shape)?;
    let (ic, ix, iy) = (broadcast_index(&c.shape, &shape), broadcast_index(&x.shape, &shape), broadcast_index(&y.shape, &shape));
    macro_rules! go {
        ($a:expr, $b:expr, $C:ident) => {
            Data::$C(ic.iter().zip(ix.iter().zip(&iy)).map(|(&k, (&i, &j))| if cond[k] { $a[i].clone() } else { $b[j].clone() }).collect())
        };
    }
    let data = match (&x.data, &y.data) {
        (Data::F32(a), Data::F32(b)) => go!(a, b, F32),
        (Data::I64(a), Data::I64(b)) => go!(a, b, I64),
        (Data::I32(a), Data::I32(b)) => go!(a, b, I32),
        (Data::Bool(a), Data::Bool(b)) => go!(a, b, Bool),
        _ => return Err("Where: mismatched types".into()),
    };
    Ok(vec![Tensor { shape, data }])
}

fn cast(node: &Node, ins: &[Option<&Tensor>]) -> R {
    use super::model::dtype::*;
    let a = get(ins, 0)?;
    let to = node.attr_i("to", 0) as i32;
    let f: Vec<f64> = match &a.data {
        Data::F32(v) => v.iter().map(|&x| x as f64).collect(),
        Data::Bool(v) => v.iter().map(|&x| x as u8 as f64).collect(),
        _ => a.to_i64_vec()?.iter().map(|&x| x as f64).collect(),
    };
    let data = match (to, &a.data) {
        (FLOAT, _) => match &a.data {
            Data::I64(v) => Data::F32(v.iter().map(|&x| x as f32).collect()),
            _ => Data::F32(f.iter().map(|&x| x as f32).collect()),
        },
        (INT64, Data::I64(v)) => Data::I64(v.clone()),
        (INT64, Data::I32(v)) => Data::I64(v.iter().map(|&x| x as i64).collect()),
        (INT64, _) => Data::I64(f.iter().map(|&x| x as i64).collect()),
        (INT32, Data::I64(v)) => Data::I32(v.iter().map(|&x| x as i32).collect()),
        (INT32, _) => Data::I32(f.iter().map(|&x| x as i32).collect()),
        (BOOL, _) => Data::Bool(f.iter().map(|&x| x != 0.0).collect()),
        (UINT8, _) => Data::U8(f.iter().map(|&x| x as u8).collect()),
        (INT8, _) => Data::I8(f.iter().map(|&x| x as i8).collect()),
        _ => return Err(format!("Cast to {to} not supported")),
    };
    Ok(vec![Tensor { shape: a.shape.clone(), data }])
}

fn clip(ins: &[Option<&Tensor>]) -> R {
    let a = get(ins, 0)?;
    let lo = opt(ins, 1).map(|t| t.as_f32().map(|v| v[0])).transpose()?.unwrap_or(f32::MIN);
    let hi = opt(ins, 2).map(|t| t.as_f32().map(|v| v[0])).transpose()?.unwrap_or(f32::MAX);
    unary_f32(&[Some(a)], |x| if x < lo { lo } else if x > hi { hi } else { x })
}

// ---------------------------------------------------------------- shape ops

fn shape(ins: &[Option<&Tensor>]) -> R {
    let a = get(ins, 0)?;
    Ok(vec![Tensor::i64(vec![a.shape.len()], a.shape.iter().map(|&d| d as i64).collect())])
}

fn with_shape(a: &Tensor, shape: Vec<usize>) -> Tensor {
    Tensor { shape, data: a.data.clone() }
}

fn reshape(node: &Node, ins: &[Option<&Tensor>]) -> R {
    let (a, s) = (get(ins, 0)?, get(ins, 1)?.to_i64_vec()?);
    let allowzero = node.attr_i("allowzero", 0) != 0;
    let total = a.len();
    let mut out: Vec<i64> = s.iter().enumerate().map(|(i, &d)| if d == 0 && !allowzero { a.shape.get(i).copied().unwrap_or(0) as i64 } else { d }).collect();
    if let Some(p) = out.iter().position(|&d| d == -1) {
        let known: i64 = out.iter().filter(|&&d| d != -1).product();
        out[p] = if known == 0 { 0 } else { total as i64 / known };
    }
    let shape: Vec<usize> = out.iter().map(|&d| d as usize).collect();
    if shape.iter().product::<usize>() != total {
        return Err(format!("cannot reshape {:?} to {shape:?}", a.shape));
    }
    Ok(vec![with_shape(a, shape)])
}

fn unsqueeze(ins: &[Option<&Tensor>]) -> R {
    let (a, axes) = (get(ins, 0)?, get(ins, 1)?.to_i64_vec()?);
    let rank = a.shape.len() + axes.len();
    let mut ax: Vec<usize> = axes.iter().map(|&x| norm_axis(x, rank)).collect::<Result<_, _>>()?;
    ax.sort_unstable();
    let mut shape = a.shape.clone();
    for &x in &ax {
        shape.insert(x, 1);
    }
    Ok(vec![with_shape(a, shape)])
}

fn transpose(node: &Node, ins: &[Option<&Tensor>]) -> R {
    let a = get(ins, 0)?;
    let rank = a.shape.len();
    let perm: Vec<usize> = match node.attr_ints("perm") {
        Some(p) => p.iter().map(|&x| x as usize).collect(),
        None => (0..rank).rev().collect(),
    };
    let shape: Vec<usize> = perm.iter().map(|&p| a.shape[p]).collect();
    let ist = strides(&a.shape);
    let n = a.len();
    let mut idx = Vec::with_capacity(n);
    let mut counter = vec![0usize; rank];
    let pst: Vec<usize> = perm.iter().map(|&p| ist[p]).collect();
    let mut cur = 0usize;
    for _ in 0..n {
        idx.push(cur);
        for d in (0..rank).rev() {
            counter[d] += 1;
            cur += pst[d];
            if counter[d] < shape[d] {
                break;
            }
            cur -= pst[d] * counter[d];
            counter[d] = 0;
        }
    }
    Ok(vec![a.take(&idx, shape)])
}

fn concat(node: &Node, ins: &[Option<&Tensor>]) -> R {
    let ts: Vec<&Tensor> = ins.iter().flatten().copied().collect();
    let first = ts.first().ok_or("Concat needs inputs")?;
    let rank = first.shape.len();
    let axis = norm_axis(node.attr_i("axis", 0), rank)?;
    let outer: usize = first.shape[..axis].iter().product();
    let mut shape = first.shape.clone();
    shape[axis] = ts.iter().map(|t| t.shape[axis]).sum();
    let mut idx_parts: Vec<(usize, Vec<usize>)> = Vec::new();
    // build by concatenating raw data blocks
    let mut out_idx: Vec<(usize, usize)> = Vec::with_capacity(shape.iter().product());
    for o in 0..outer {
        for (ti, t) in ts.iter().enumerate() {
            let inner: usize = t.shape[axis..].iter().product();
            for k in 0..inner {
                out_idx.push((ti, o * inner + k));
            }
        }
    }
    let _ = &mut idx_parts;
    macro_rules! go {
        ($C:ident) => {{
            let srcs: Vec<&Vec<_>> = ts.iter().map(|t| match &t.data { Data::$C(v) => Ok(v), _ => Err("Concat: mixed types".to_string()) }).collect::<Result<_, _>>()?;
            Data::$C(out_idx.iter().map(|&(t, i)| srcs[t][i].clone()).collect())
        }};
    }
    let data = match &first.data {
        Data::F32(_) => go!(F32),
        Data::I64(_) => go!(I64),
        Data::I32(_) => go!(I32),
        Data::Bool(_) => go!(Bool),
        Data::U8(_) => go!(U8),
        Data::I8(_) => go!(I8),
        Data::Str(_) => go!(Str),
    };
    Ok(vec![Tensor { shape, data }])
}

fn gather(node: &Node, ins: &[Option<&Tensor>]) -> R {
    let (a, ind) = (get(ins, 0)?, get(ins, 1)?);
    let axis = norm_axis(node.attr_i("axis", 0), a.shape.len())?;
    let indices = ind.to_i64_vec()?;
    let dim = a.shape[axis] as i64;
    let outer: usize = a.shape[..axis].iter().product();
    let inner: usize = a.shape[axis + 1..].iter().product();
    let mut idx = Vec::with_capacity(outer * indices.len() * inner);
    for o in 0..outer {
        for &i in &indices {
            let i = if i < 0 { i + dim } else { i };
            if i < 0 || i >= dim {
                return Err(format!("Gather index {i} out of range {dim}"));
            }
            for k in 0..inner {
                idx.push((o * dim as usize + i as usize) * inner + k);
            }
        }
    }
    let mut shape = a.shape[..axis].to_vec();
    shape.extend_from_slice(&ind.shape);
    shape.extend_from_slice(&a.shape[axis + 1..]);
    Ok(vec![a.take(&idx, shape)])
}

fn slice(ins: &[Option<&Tensor>]) -> R {
    let a = get(ins, 0)?;
    let starts = get(ins, 1)?.to_i64_vec()?;
    let ends = get(ins, 2)?.to_i64_vec()?;
    let rank = a.shape.len();
    let axes: Vec<usize> = match opt(ins, 3) {
        Some(t) => t.to_i64_vec()?.iter().map(|&x| norm_axis(x, rank)).collect::<Result<_, _>>()?,
        None => (0..starts.len()).collect(),
    };
    let steps = match opt(ins, 4) {
        Some(t) => t.to_i64_vec()?,
        None => vec![1; starts.len()],
    };
    let mut ranges: Vec<Vec<usize>> = a.shape.iter().map(|&d| (0..d).collect()).collect();
    for (k, &ax) in axes.iter().enumerate() {
        let d = a.shape[ax] as i64;
        let step = steps[k];
        if step == 0 {
            return Err("Slice step 0".into());
        }
        let clampv = |v: i64, lo: i64, hi: i64| v.max(lo).min(hi);
        let mut s = starts[k];
        let mut e = ends[k];
        if s < 0 {
            s += d;
        }
        if e < 0 {
            e += d;
        }
        let v: Vec<usize> = if step > 0 {
            let (s, e) = (clampv(s, 0, d), clampv(e, 0, d));
            (s..e).step_by(step as usize).map(|x| x as usize).collect()
        } else {
            let (s, e) = (clampv(s, -1, d - 1), clampv(e, -1, d - 1));
            let mut out = Vec::new();
            let mut x = s;
            while x > e {
                out.push(x as usize);
                x += step;
            }
            out
        };
        ranges[ax] = v;
    }
    let st = strides(&a.shape);
    let shape: Vec<usize> = ranges.iter().map(|r| r.len()).collect();
    let mut idx = vec![0usize];
    for (d, r) in ranges.iter().enumerate() {
        let mut next = Vec::with_capacity(idx.len() * r.len());
        for &base in &idx {
            for &x in r {
                next.push(base + x * st[d]);
            }
        }
        idx = next;
    }
    if shape.iter().product::<usize>() == 0 {
        idx.clear();
    }
    Ok(vec![a.take(&idx, shape)])
}

fn expand(ins: &[Option<&Tensor>]) -> R {
    let (a, s) = (get(ins, 0)?, get(ins, 1)?.to_i64_vec()?);
    let target: Vec<usize> = s.iter().map(|&d| d as usize).collect();
    let shape = broadcast_shape(&a.shape, &target)?;
    let idx = broadcast_index(&a.shape, &shape);
    Ok(vec![a.take(&idx, shape)])
}

fn cumsum(node: &Node, ins: &[Option<&Tensor>]) -> R {
    let a = get(ins, 0)?;
    let axis = norm_axis(get(ins, 1)?.to_i64_vec()?[0], a.shape.len())?;
    let (excl, rev) = (node.attr_i("exclusive", 0) != 0, node.attr_i("reverse", 0) != 0);
    let outer: usize = a.shape[..axis].iter().product();
    let d = a.shape[axis];
    let inner: usize = a.shape[axis + 1..].iter().product();
    macro_rules! go {
        ($v:expr, $C:ident, $zero:expr) => {{
            let mut out = $v.clone();
            for o in 0..outer {
                for k in 0..inner {
                    let mut acc = $zero;
                    let order: Vec<usize> = if rev { (0..d).rev().collect() } else { (0..d).collect() };
                    for &i in &order {
                        let p = (o * d + i) * inner + k;
                        let x = $v[p];
                        if excl {
                            out[p] = acc;
                            acc = acc + x;
                        } else {
                            acc = acc + x;
                            out[p] = acc;
                        }
                    }
                }
            }
            Data::$C(out)
        }};
    }
    let data = match &a.data {
        Data::I64(v) => go!(v, I64, 0i64),
        Data::I32(v) => go!(v, I32, 0i32),
        Data::F32(v) => go!(v, F32, 0.0f32),
        _ => return Err("CumSum: unsupported type".into()),
    };
    Ok(vec![Tensor { shape: a.shape.clone(), data }])
}

fn constant_of_shape(node: &Node, ins: &[Option<&Tensor>]) -> R {
    let s: Vec<usize> = get(ins, 0)?.to_i64_vec()?.iter().map(|&d| d as usize).collect();
    let n: usize = s.iter().product();
    let data = match node.attrs.get("value") {
        Some(Attr::Tensor(t)) => match &t.data {
            Data::F32(v) => Data::F32(vec![v[0]; n]),
            Data::I64(v) => Data::I64(vec![v[0]; n]),
            Data::I32(v) => Data::I32(vec![v[0]; n]),
            Data::Bool(v) => Data::Bool(vec![v[0]; n]),
            _ => return Err("ConstantOfShape: unsupported value type".into()),
        },
        _ => Data::F32(vec![0.0; n]),
    };
    Ok(vec![Tensor { shape: s, data }])
}

fn pad(node: &Node, ins: &[Option<&Tensor>]) -> R {
    let a = get(ins, 0)?;
    let x = a.as_f32()?;
    let pads = get(ins, 1)?.to_i64_vec()?;
    let cval = opt(ins, 2).map(|t| t.as_f32().map(|v| v.first().copied().unwrap_or(0.0))).transpose()?.unwrap_or(0.0);
    let mode = node.attr_s("mode").map(|m| String::from_utf8_lossy(m).into_owned()).unwrap_or_else(|| "constant".into());
    let rank = a.shape.len();
    let mut axes: Vec<usize> = (0..rank).collect();
    if let Some(t) = opt(ins, 3) {
        axes = t.to_i64_vec()?.iter().map(|&v| norm_axis(v, rank)).collect::<Result<_, _>>()?;
    }
    let mut before = vec![0i64; rank];
    let mut after = vec![0i64; rank];
    for (k, &ax) in axes.iter().enumerate() {
        before[ax] = pads[k];
        after[ax] = pads[k + axes.len()];
    }
    let shape: Vec<usize> = (0..rank).map(|d| (a.shape[d] as i64 + before[d] + after[d]) as usize).collect();
    let n: usize = shape.iter().product();
    let ost = strides(&shape);
    let ist = strides(&a.shape);
    let mut out = vec![cval; n];
    for (o, slot) in out.iter_mut().enumerate() {
        let mut src = 0usize;
        let mut inside = true;
        for d in 0..rank {
            let c = (o / ost[d]) % shape[d];
            let mut i = c as i64 - before[d];
            let dim = a.shape[d] as i64;
            if i < 0 || i >= dim {
                match mode.as_str() {
                    "reflect" => {
                        if dim == 1 {
                            i = 0;
                        } else {
                            let period = 2 * (dim - 1);
                            i = i.rem_euclid(period);
                            if i >= dim {
                                i = period - i;
                            }
                        }
                    }
                    "edge" => i = i.clamp(0, dim - 1),
                    _ => {
                        inside = false;
                        break;
                    }
                }
            }
            src += i as usize * ist[d];
        }
        if inside {
            *slot = x[src];
        }
    }
    Ok(vec![Tensor::f32(shape, out)])
}

fn reduce_max(node: &Node, ins: &[Option<&Tensor>]) -> R {
    let a = get(ins, 0)?;
    let x = a.as_f32()?;
    let rank = a.shape.len();
    let keep = node.attr_i("keepdims", 1) != 0;
    let axes: Vec<usize> = match node.attr_ints("axes").map(|v| v.to_vec()).or_else(|| opt(ins, 1).and_then(|t| t.to_i64_vec().ok())) {
        Some(v) if !v.is_empty() => v.iter().map(|&x| norm_axis(x, rank)).collect::<Result<_, _>>()?,
        _ => (0..rank).collect(),
    };
    let oshape_keep: Vec<usize> = (0..rank).map(|d| if axes.contains(&d) { 1 } else { a.shape[d] }).collect();
    let n: usize = oshape_keep.iter().product();
    let mut out = vec![f32::NEG_INFINITY; n];
    let ist = strides(&a.shape);
    let ost = strides(&oshape_keep);
    for (i, &v) in x.iter().enumerate() {
        let mut o = 0;
        for d in 0..rank {
            let c = (i / ist[d]) % a.shape[d];
            if !axes.contains(&d) {
                o += c * ost[d];
            }
        }
        if v > out[o] || v.is_nan() {
            out[o] = v;
        }
    }
    let shape = if keep { oshape_keep } else { (0..rank).filter(|d| !axes.contains(d)).map(|d| a.shape[d]).collect() };
    Ok(vec![Tensor::f32(shape, out)])
}

// ---------------------------------------------------------------- NN ops

fn softmax(node: &Node, ins: &[Option<&Tensor>]) -> R {
    let a = get(ins, 0)?;
    let x = a.as_f32()?;
    let axis = norm_axis(node.attr_i("axis", -1), a.shape.len())?;
    if axis != a.shape.len() - 1 {
        return Err("Softmax only over the last axis is supported".into());
    }
    let d = a.shape[axis];
    let mut out = x.to_vec();
    for row in out.chunks_mut(d.max(1)) {
        mlas_softmax_row(row);
    }
    Ok(vec![Tensor::f32(a.shape.clone(), out)])
}

fn layer_norm(node: &Node, ins: &[Option<&Tensor>], _skip: Option<()>) -> R {
    let a = get(ins, 0)?;
    let x = a.as_f32()?;
    let gamma = get(ins, 1)?.as_f32()?;
    let beta = opt(ins, 2).map(|t| t.as_f32()).transpose()?;
    let eps = node.attr_f("epsilon", 1e-5);
    let axis = norm_axis(node.attr_i("axis", -1), a.shape.len())?;
    let d: usize = a.shape[axis..].iter().product();
    let mut out = vec![0.0f32; x.len()];
    // arm64 onnxruntime 1.30.0 kernel: Welford online mean/variance,
    // std = sqrt(var + eps), y = fma(gamma, (x - mean) / std, beta).
    for (r, row) in x.chunks(d).enumerate() {
        let (mut mean, mut m2) = (0.0f32, 0.0f32);
        for (i, &v) in row.iter().enumerate() {
            let delta = v - mean;
            mean += delta / (i + 1) as f32;
            m2 = delta.mul_add(v - mean, m2);
        }
        let std = (m2 / d as f32 + eps).sqrt();
        for i in 0..d {
            let n = (row[i] - mean) / std;
            out[r * d + i] = match beta {
                Some(b) => gamma[i].mul_add(n, b[i]),
                None => n * gamma[i],
            };
        }
    }
    Ok(vec![Tensor::f32(a.shape.clone(), out)])
}

fn skip_layer_norm(node: &Node, ins: &[Option<&Tensor>]) -> R {
    // input, skip, gamma, beta?, bias?
    let a = get(ins, 0)?;
    let skip = get(ins, 1)?.as_f32()?;
    let x = a.as_f32()?;
    let bias = opt(ins, 4).map(|t| t.as_f32()).transpose()?;
    let d = *a.shape.last().unwrap();
    let mut sum = vec![0.0f32; x.len()];
    for i in 0..x.len() {
        sum[i] = x[i] + skip[i % skip.len()] + bias.map_or(0.0, |b| b[i % d]);
    }
    let t = Tensor::f32(a.shape.clone(), sum.clone());
    let mut outs = layer_norm(node, &[Some(&t), opt(ins, 2), opt(ins, 3)], None)?;
    // optional outputs: mean, inv_std_var, input_skip_bias_sum
    outs.push(Tensor::f32(vec![0], vec![]));
    outs.push(Tensor::f32(vec![0], vec![]));
    outs.push(Tensor::f32(a.shape.clone(), sum));
    Ok(outs)
}

/// Batched float MatMul with numpy broadcasting (optionally transposed
/// inner matrices and an output scale, as com.microsoft.FusedMatMul).
fn b_const(node: &Node) -> bool {
    node.const_inputs.get(1).copied().unwrap_or(false)
}

/// MLAS SGEMM K-block size: 256 when B is a constant (prepacked by ORT),
/// otherwise derived from N and K as MlasSgemmOperation does.
fn sgemm_stride_k(n: usize, k: usize, b_const: bool) -> usize {
    if b_const {
        return 256;
    }
    let (mut sn, mut sk) = (128usize, 128usize);
    if n >= k {
        while sk / 2 >= k {
            sn *= 2;
            sk /= 2;
        }
    } else {
        while sn > 16 && sn / 2 >= n {
            sk *= 2;
            sn /= 2;
        }
    }
    let _ = sn;
    sk
}

fn matmul(ins: &[Option<&Tensor>], ta: bool, tb: bool, alpha: f32, b_const: bool) -> R {
    let (a, b) = (get(ins, 0)?, get(ins, 1)?);
    let (x, y) = (a.as_f32()?, b.as_f32()?);
    let (ar, br) = (a.shape.len(), b.shape.len());
    if ar < 2 || br < 2 {
        return Err("MatMul with rank < 2 not supported".into());
    }
    let (m, k) = if ta { (a.shape[ar - 1], a.shape[ar - 2]) } else { (a.shape[ar - 2], a.shape[ar - 1]) };
    let (k2, n) = if tb { (b.shape[br - 1], b.shape[br - 2]) } else { (b.shape[br - 2], b.shape[br - 1]) };
    if k != k2 {
        return Err(format!("MatMul inner dims {k} != {k2}"));
    }
    let batch = broadcast_shape(&a.shape[..ar - 2], &b.shape[..br - 2])?;
    let ia = broadcast_index(&a.shape[..ar - 2], &batch);
    let ib = broadcast_index(&b.shape[..br - 2], &batch);
    let mut out = vec![0.0f32; ia.len() * m * n];
    // M == 1 with a dynamic B takes MLAS's GEMV path: one fma chain over K.
    let skb = if m == 1 && !b_const { k.max(1) } else { sgemm_stride_k(n, k, b_const) };
    for (bi, (&pa, &pb)) in ia.iter().zip(&ib).enumerate() {
        let xa = &x[pa * m * k..(pa + 1) * m * k];
        let yb_raw = &y[pb * k * n..(pb + 1) * k * n];
        // B as [k][n] so the column loop is contiguous.
        let yt: Vec<f32>;
        let yb: &[f32] = if tb {
            yt = (0..k * n).map(|idx| yb_raw[(idx % n) * k + idx / n]).collect();
            &yt
        } else {
            yb_raw
        };
        let o = &mut out[bi * m * n..(bi + 1) * m * n];
        // MLAS SGEMM order per output: fma chain over k within K-blocks,
        // alpha per block, blocks added to C. Vectorised across columns only.
        super::par::for_column_chunks(o, m, n, |j0, j1, o| {
            let w = j1 - j0;
            let mut acc = vec![0.0f32; w];
            for i in 0..m {
                let mut k0 = 0;
                while k0 < k {
                    acc.iter_mut().for_each(|v| *v = 0.0);
                    for t in k0..(k0 + skb).min(k) {
                        let av = if ta { xa[t * m + i] } else { xa[i * k + t] };
                        let brow = &yb[t * n + j0..t * n + j1];
                        for (c, &bv) in acc.iter_mut().zip(brow) {
                            *c = av.mul_add(bv, *c);
                        }
                    }
                    let orow = &mut o[i * w..(i + 1) * w];
                    for (c, &blk) in orow.iter_mut().zip(&acc) {
                        let blk = if alpha == 1.0 { blk } else { blk * alpha };
                        *c = if k0 == 0 { blk } else { *c + blk };
                    }
                    k0 += skb;
                }
            }
        });
    }
    let mut shape = batch;
    shape.push(m);
    shape.push(n);
    Ok(vec![Tensor::f32(shape, out)])
}

fn if_(node: &Node, ins: &[Option<&Tensor>], scope: &[&HashMap<String, Tensor>]) -> R {
    let c = get(ins, 0)?;
    let cond = match &c.data {
        Data::Bool(v) => v[0],
        _ => c.to_i64_vec()?[0] != 0,
    };
    let g = match node.attrs.get(if cond { "then_branch" } else { "else_branch" }) {
        Some(Attr::Graph(g)) => g,
        _ => return Err("If: missing branch".into()),
    };
    let mut env = HashMap::new();
    super::run_graph(g, &mut env, scope)?;
    g.outputs
        .iter()
        .map(|o| {
            env.get(o).or_else(|| g.initializers.get(o)).or_else(|| scope.iter().find_map(|m| m.get(o))).cloned().ok_or_else(|| format!("If branch output {o} missing"))
        })
        .collect()
}

/// MLAS exp polynomial as used by MlasComputeSumExpF32Kernel (arm64 NEON).
fn mlas_exp_sum(v: f32) -> f32 {
    let x = v.max(-88.376_26_f32);
    let bias = 12582912.0f32;
    let biased = x.mul_add(std::f32::consts::LOG2_E, bias);
    let m = biased - bias;
    let mut r = m.mul_add(-6.931_457_5e-1, x);
    r = m.mul_add(-1.428_606_8e-6, r);
    let normal = f32::from_bits((biased.to_bits() << 23).wrapping_add(0x3f80_0000));
    let mut p = f32::from_bits(0x3ab4_a000); // 0x1.694000p-10
    p = p.mul_add(r, f32::from_bits(0x3c09_2f6e)); // 0x1.125edcp-7
    p = p.mul_add(r, f32::from_bits(0x3d2a_adad)); // 0x1.555b5ap-5
    p = p.mul_add(r, f32::from_bits(0x3e2a_aa28)); // 0x1.555450p-3
    p = p.mul_add(r, f32::from_bits(0x3eff_fffb)); // 0x1.fffff6p-2
    p = p.mul_add(r, 1.0);
    p = p.mul_add(r, 1.0);
    p * normal
}

/// Which onnxruntime CPU kernel family to reproduce. The default is the
/// SVE path used on the target phone (Pixel 10 Pro XL, Tensor G5: Armv9.2,
/// SVE2 128-bit); `RTRANSLATOR_ORT_NEON=1` selects the NEON-only kernels.
pub fn use_sve() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("RTRANSLATOR_ORT_NEON").map_or(true, |v| v != "1"))
}

fn mlas_softmax_row(row: &mut [f32]) {
    if use_sve() { sve_softmax_row(row) } else { neon_softmax_row(row) }
}

/// FEXPA (SVE): 2^(i/64) fraction table indexed by bits [5:0], exponent from
/// bits [13:6].
fn fexpa(z: f32) -> f32 {
    static T: std::sync::OnceLock<[u32; 64]> = std::sync::OnceLock::new();
    let t = T.get_or_init(|| {
        let mut t = [0u32; 64];
        for (i, e) in t.iter_mut().enumerate() {
            *e = ((2f64.powf(i as f64 / 64.0) - 1.0) * 8388608.0).round() as u32;
        }
        t
    });
    let b = z.to_bits();
    f32::from_bits((((b >> 6) & 0xff) << 23) | t[(b & 63) as usize])
}

/// MLAS SVE exp used by the SVE SumExp kernel.
fn sve_exp(x: f32) -> f32 {
    let x = x.max(-88.0);
    let sh = f32::from_bits(0x4848_1fc0);
    let z = x.mul_add(std::f32::consts::LOG2_E, sh);
    let s = fexpa(z);
    let n = z - sh;
    let mut r = n.mul_add(-0.693_145_75, x);
    r = n.mul_add(f32::from_bits(0xb5bf_be8e), r);
    let p = (r * r).mul_add(0.5, r);
    s.mul_add(p, s)
}

/// MLAS SVE softmax row (VL = 128 bit): two predicated 4-lane accumulators
/// over 8-element steps, lane-wise sum, FADDV tree, then * (1/sum).
fn sve_softmax_row(row: &mut [f32]) {
    let mut mx = f32::NEG_INFINITY;
    for &v in row.iter() { mx = mx.max(v); }
    let neg = -mx;
    let n = row.len();
    let (mut a0, mut a1) = ([0.0f32; 4], [0.0f32; 4]);
    let mut i = 0;
    while i < n {
        for l in 0..4 {
            if i + l < n { let e = sve_exp(row[i + l] + neg); row[i + l] = e; a0[l] += e; }
            if i + 4 + l < n { let e = sve_exp(row[i + 4 + l] + neg); row[i + 4 + l] = e; a1[l] += e; }
        }
        i += 8;
    }
    let a: Vec<f32> = (0..4).map(|l| a0[l] + a1[l]).collect();
    let s = (a[0] + a[1]) + (a[2] + a[3]);
    let inv = 1.0 / s;
    for v in row.iter_mut() { *v *= inv; }
}

/// MlasComputeSoftmax NEON (non-log) for one row: max, sum of exp in one 4-lane
/// accumulator reduced (l0+l1)+(l2+l3), scalar tail, then * (1/sum).
fn neon_softmax_row(row: &mut [f32]) {
    let mut mx = f32::NEG_INFINITY;
    for &v in row.iter() { mx = mx.max(v); }
    let neg = -mx;
    let n = row.len();
    let mut i = 0;
    let mut acc = [0.0f32; 4];
    while n - i >= 4 {
        for l in 0..4 { let e = mlas_exp_sum(row[i + l] + neg); row[i + l] = e; acc[l] += e; }
        i += 4;
    }
    let mut s = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    while i < n { let e = mlas_exp_sum(row[i] + neg); row[i] = e; s += e; i += 1; }
    let inv = 1.0 / s;
    for v in row.iter_mut() { *v *= inv; }
}

/// MlasComputeErf (NEON), bit-exact with arm64 onnxruntime 1.30.0.
pub fn mlas_erf(x: f32) -> f32 {
    let h = f32::from_bits;
    let a = x.abs().min(h(0x407b_3333));
    let r = if a <= 0.921875 {
        let sq = a * a;
        let mut r = h(0xba1d_0d41);
        for c in [0x3ba3_9fa4, 0xbcdb_45e9, 0x3de7_0d23, 0xbec0_9370, 0x3e03_75d3] {
            r = r.mul_add(sq, h(c));
        }
        r.mul_add(a, a)
    } else {
        let mut r = h(0x3791_1480);
        for c in [0xb9c8_e966, 0x3b7e_899b, 0xbcc6_b180, 0x3dda_ae58, 0x3f22_8550, 0x3e03_ce86] {
            r = r.mul_add(a, h(c));
        }
        let mut r = -(r.mul_add(a, a));
        r = r.max(h(0xc2b0_c0a5)).min(h(0x42b0_c0a6));
        let bias = 12582912.0f32;
        let c = r.mul_add(h(0x3fb8_aa3b), bias) - bias;
        r = c.mul_add(h(0xbf31_7200), r);
        r = c.mul_add(h(0xb5bf_be8e), r);
        let mut p = h(0x3ab5_4c6d);
        for k in [0x3c09_3965, 0x3d2a_ad10, 0x3e2a_aa17, 0x3eff_fffb, 0x3f80_0000, 0x3f80_0000] {
            p = p.mul_add(r, h(k));
        }
        let sc = h((((c as i32) + 127) << 23) as u32);
        1.0 - p * sc
    };
    r.copysign(x)
}

/// Eigen's vectorized plog (rational (3,3) approximation of log(1+x), as in
/// onnxruntime's Log kernel) for one value.
pub fn eigen_plog(v: f32) -> f32 {
    if v.is_nan() || v < 0.0 {
        return f32::NAN;
    }
    if v == 0.0 {
        return f32::NEG_INFINITY;
    }
    if v == f32::INFINITY {
        return v;
    }
    // pfrexp: mantissa in [0.5, 1), exponent as float.
    let (mut x, mut e) = {
        let (vv, adj) = if v < f32::MIN_POSITIVE { (v * 8388608.0, -23i32) } else { (v, 0) };
        let bits = vv.to_bits();
        let ex = ((bits >> 23) & 0xff) as i32 - 126 + adj;
        (f32::from_bits((bits & 0x807f_ffff) | 0x3f00_0000), ex as f32)
    };
    let mask = x < std::f32::consts::FRAC_1_SQRT_2;
    let tmp = if mask { x } else { 0.0 };
    x -= 1.0;
    if mask {
        e -= 1.0;
    }
    x += tmp;
    let (p1, p2, p3) = (1.000_000_019_028_113_6_f32, 1.000_000_019_028_106_3_f32, 0.182_562_963_498_492_54_f32);
    let (q1, q2, q3) = (1.499_999_999_999_992_7_f32, 0.599_232_495_908_235_2_f32, 0.049_616_247_954_120_038_f32);
    let mut p = x.mul_add(p3, p2);
    p = x.mul_add(p, p1);
    p *= x;
    let mut q = x.mul_add(q3, q2);
    q = x.mul_add(q, q1);
    q = x.mul_add(q, 1.0);
    let r = p / q;
    e.mul_add(std::f32::consts::LN_2, r)
}

/// Log over a buffer as Eigen evaluates it: packets of 4, scalar logf tail.
fn eigen_log(ins: &[Option<&Tensor>]) -> R {
    let a = get(ins, 0)?;
    let x = a.as_f32()?;
    let body = x.len() / 4 * 4;
    let out: Vec<f32> = x.iter().enumerate().map(|(i, &v)| if i < body { eigen_plog(v) } else { v.ln() }).collect();
    Ok(vec![Tensor::f32(a.shape.clone(), out)])
}
