//! Dense tensors for the ONNX interpreter.

#[derive(Debug, Clone, PartialEq)]
pub enum Data {
    F32(Vec<f32>),
    I64(Vec<i64>),
    I32(Vec<i32>),
    U8(Vec<u8>),
    I8(Vec<i8>),
    Bool(Vec<bool>),
    Str(Vec<Vec<u8>>),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Data,
}

impl Tensor {
    pub fn f32(shape: Vec<usize>, v: Vec<f32>) -> Tensor {
        Tensor { shape, data: Data::F32(v) }
    }
    pub fn i64(shape: Vec<usize>, v: Vec<i64>) -> Tensor {
        Tensor { shape, data: Data::I64(v) }
    }
    pub fn len(&self) -> usize {
        match &self.data {
            Data::F32(v) => v.len(),
            Data::I64(v) => v.len(),
            Data::I32(v) => v.len(),
            Data::U8(v) => v.len(),
            Data::I8(v) => v.len(),
            Data::Bool(v) => v.len(),
            Data::Str(v) => v.len(),
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn type_name(&self) -> &'static str {
        match &self.data {
            Data::F32(_) => "float",
            Data::I64(_) => "int64",
            Data::I32(_) => "int32",
            Data::U8(_) => "uint8",
            Data::I8(_) => "int8",
            Data::Bool(_) => "bool",
            Data::Str(_) => "string",
        }
    }
    pub fn as_f32(&self) -> Result<&[f32], String> {
        match &self.data {
            Data::F32(v) => Ok(v),
            _ => Err(format!("expected float tensor, got {}", self.type_name())),
        }
    }
    /// Integer view of int64/int32 tensors (used for shapes, indices, axes).
    pub fn to_i64_vec(&self) -> Result<Vec<i64>, String> {
        match &self.data {
            Data::I64(v) => Ok(v.clone()),
            Data::I32(v) => Ok(v.iter().map(|&x| x as i64).collect()),
            Data::U8(v) => Ok(v.iter().map(|&x| x as i64).collect()),
            Data::I8(v) => Ok(v.iter().map(|&x| x as i64).collect()),
            Data::Bool(v) => Ok(v.iter().map(|&x| x as i64).collect()),
            _ => Err(format!("expected integer tensor, got {}", self.type_name())),
        }
    }
    /// Gathers elements by flat index, keeping the data type.
    pub fn take(&self, idx: &[usize], shape: Vec<usize>) -> Tensor {
        macro_rules! t {
            ($v:expr, $c:ident) => {
                Data::$c(idx.iter().map(|&i| $v[i].clone()).collect())
            };
        }
        let data = match &self.data {
            Data::F32(v) => t!(v, F32),
            Data::I64(v) => t!(v, I64),
            Data::I32(v) => t!(v, I32),
            Data::U8(v) => t!(v, U8),
            Data::I8(v) => t!(v, I8),
            Data::Bool(v) => t!(v, Bool),
            Data::Str(v) => t!(v, Str),
        };
        Tensor { shape, data }
    }
}

pub fn strides(shape: &[usize]) -> Vec<usize> {
    let mut s = vec![1usize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        s[i] = s[i + 1] * shape[i + 1];
    }
    s
}

/// Numpy-style broadcast of shapes.
pub fn broadcast_shape(a: &[usize], b: &[usize]) -> Result<Vec<usize>, String> {
    let n = a.len().max(b.len());
    let mut out = vec![0; n];
    for i in 0..n {
        let x = if i + a.len() >= n { a[i + a.len() - n] } else { 1 };
        let y = if i + b.len() >= n { b[i + b.len() - n] } else { 1 };
        out[i] = if x == y || y == 1 {
            x
        } else if x == 1 {
            y
        } else {
            return Err(format!("cannot broadcast {a:?} and {b:?}"));
        };
    }
    Ok(out)
}

/// For every element of `out_shape`, the flat index into a tensor of
/// `shape` broadcast to it.
pub fn broadcast_index(shape: &[usize], out_shape: &[usize]) -> Vec<usize> {
    let n: usize = out_shape.iter().product();
    let rank = out_shape.len();
    let off = rank - shape.len();
    let st = strides(shape);
    let mut eff = vec![0usize; rank];
    for i in 0..shape.len() {
        eff[i + off] = if shape[i] == 1 { 0 } else { st[i] };
    }
    if shape == out_shape {
        return (0..n).collect();
    }
    let mut idx = Vec::with_capacity(n);
    let mut counter = vec![0usize; rank];
    let mut cur = 0usize;
    for _ in 0..n {
        idx.push(cur);
        for d in (0..rank).rev() {
            counter[d] += 1;
            cur += eff[d];
            if counter[d] < out_shape[d] {
                break;
            }
            cur -= eff[d] * counter[d];
            counter[d] = 0;
        }
    }
    idx
}
