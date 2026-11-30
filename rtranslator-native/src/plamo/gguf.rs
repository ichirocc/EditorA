//! GGUF reader (the subset llama.cpp's PLaMo 3 model uses): metadata and tensor descriptors.

use std::collections::HashMap;

#[derive(Debug, Clone)]
pub enum Value {
    U(u64),
    I(i64),
    F(f64),
    Bool(bool),
    Str(String),
    Arr(Vec<Value>),
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Value::U(v) => Some(*v),
            Value::I(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::F(v) => Some(*v),
            Value::U(v) => Some(*v as f64),
            Value::I(v) => Some(*v as f64),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_arr(&self) -> Option<&[Value]> {
        match self {
            Value::Arr(a) => Some(a),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    /// ggml order: ne[0] is the innermost (row length)
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    /// byte offset inside the data section
    pub offset: u64,
}

pub struct Gguf {
    pub kv: HashMap<String, Value>,
    pub tensors: Vec<TensorInfo>,
    /// the whole file; tensor data starts at `data_start`
    pub bytes: Vec<u8>,
    pub data_start: usize,
}

struct Cur<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Cur<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.p.checked_add(n).filter(|&e| e <= self.b.len()).ok_or("GGUF: truncated")?;
        let s = &self.b[self.p..end];
        self.p = end;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn string(&mut self) -> Result<String, String> {
        let n = self.u64()? as usize;
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
    fn value(&mut self, t: u32, depth: u32) -> Result<Value, String> {
        Ok(match t {
            0 => Value::U(self.take(1)?[0] as u64),
            1 => Value::I(self.take(1)?[0] as i8 as i64),
            2 => Value::U(u16::from_le_bytes(self.take(2)?.try_into().unwrap()) as u64),
            3 => Value::I(i16::from_le_bytes(self.take(2)?.try_into().unwrap()) as i64),
            4 => Value::U(self.u32()? as u64),
            5 => Value::I(self.u32()? as i32 as i64),
            6 => Value::F(f32::from_le_bytes(self.take(4)?.try_into().unwrap()) as f64),
            7 => Value::Bool(self.take(1)?[0] != 0),
            8 => Value::Str(self.string()?),
            9 => {
                if depth > 2 {
                    return Err("GGUF: nested arrays too deep".into());
                }
                let at = self.u32()?;
                let n = self.u64()? as usize;
                if n > self.b.len() {
                    return Err("GGUF: array too long".into());
                }
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(self.value(at, depth + 1)?);
                }
                Value::Arr(v)
            }
            10 => Value::U(self.u64()?),
            11 => Value::I(self.u64()? as i64),
            12 => Value::F(f64::from_le_bytes(self.take(8)?.try_into().unwrap())),
            _ => return Err(format!("GGUF: unknown value type {t}")),
        })
    }
}

impl Gguf {
    pub fn load(path: &str) -> Result<Gguf, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        Self::parse(bytes)
    }

    pub fn parse(bytes: Vec<u8>) -> Result<Gguf, String> {
        let mut c = Cur { b: &bytes, p: 0 };
        if c.take(4)? != b"GGUF" {
            return Err("not a GGUF file".into());
        }
        let version = c.u32()?;
        if version < 2 {
            return Err(format!("GGUF version {version} not supported"));
        }
        let nt = c.u64()? as usize;
        let nkv = c.u64()? as usize;
        let mut kv = HashMap::new();
        for _ in 0..nkv {
            let k = c.string()?;
            let t = c.u32()?;
            let v = c.value(t, 0)?;
            kv.insert(k, v);
        }
        let mut tensors = Vec::with_capacity(nt);
        for _ in 0..nt {
            let name = c.string()?;
            let nd = c.u32()? as usize;
            if nd > 4 {
                return Err("GGUF: too many dimensions".into());
            }
            let mut dims = Vec::with_capacity(nd);
            for _ in 0..nd {
                dims.push(c.u64()?);
            }
            let ggml_type = c.u32()?;
            let offset = c.u64()?;
            tensors.push(TensorInfo { name, dims, ggml_type, offset });
        }
        let align = kv.get("general.alignment").and_then(|v| v.as_u64()).unwrap_or(32) as usize;
        let data_start = (c.p + align - 1) / align * align;
        Ok(Gguf { kv, tensors, bytes, data_start })
    }

    pub fn get(&self, k: &str) -> Option<&Value> {
        self.kv.get(k)
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }
}
