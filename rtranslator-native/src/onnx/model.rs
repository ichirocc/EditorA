//! ONNX `ModelProto` parsing (the subset of onnx.proto RTranslator's
//! models use): graph, nodes, attributes (incl. subgraphs), initializers and
//! value infos.

use super::tensor::{Data, Tensor};
use crate::proto::{ProtoError, Reader};
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub enum Attr {
    Float(f32),
    Int(i64),
    Str(Vec<u8>),
    Tensor(Tensor),
    Graph(Box<Graph>),
    Floats(Vec<f32>),
    Ints(Vec<i64>),
}

#[derive(Debug, Clone)]
pub struct Node {
    pub name: String,
    pub op_type: String,
    pub domain: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub attrs: HashMap<String, Attr>,
    /// Which inputs are graph initializers (constant), set after parsing.
    pub const_inputs: Vec<bool>,
}

impl Node {
    pub fn attr_i(&self, k: &str, default: i64) -> i64 {
        match self.attrs.get(k) {
            Some(Attr::Int(v)) => *v,
            _ => default,
        }
    }
    pub fn attr_f(&self, k: &str, default: f32) -> f32 {
        match self.attrs.get(k) {
            Some(Attr::Float(v)) => *v,
            _ => default,
        }
    }
    pub fn attr_ints(&self, k: &str) -> Option<&[i64]> {
        match self.attrs.get(k) {
            Some(Attr::Ints(v)) => Some(v),
            _ => None,
        }
    }
    pub fn attr_s(&self, k: &str) -> Option<&[u8]> {
        match self.attrs.get(k) {
            Some(Attr::Str(v)) => Some(v),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct Graph {
    pub nodes: Vec<Node>,
    pub initializers: HashMap<String, Tensor>,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct Model {
    pub graph: Graph,
    pub opsets: HashMap<String, i64>,
}

fn s(v: &[u8]) -> String {
    String::from_utf8_lossy(v).into_owned()
}

/// ONNX TensorProto.DataType values used here.
pub mod dtype {
    pub const FLOAT: i32 = 1;
    pub const UINT8: i32 = 2;
    pub const INT8: i32 = 3;
    pub const INT32: i32 = 6;
    pub const INT64: i32 = 7;
    pub const STRING: i32 = 8;
    pub const BOOL: i32 = 9;
}

fn packed_or_scalar<'a>(v: crate::proto::Value<'a>, out: &mut Vec<u64>) -> Result<(), ProtoError> {
    match v {
        crate::proto::Value::Bytes(b) => {
            let mut r = Reader::new(b);
            // packed varints
            let mut p = 0usize;
            let _ = &mut r;
            while p < b.len() {
                let mut x = 0u64;
                let mut shift = 0;
                loop {
                    let byte = *b.get(p).ok_or(ProtoError::Truncated)?;
                    p += 1;
                    x |= ((byte & 0x7f) as u64) << shift;
                    if byte & 0x80 == 0 {
                        break;
                    }
                    shift += 7;
                    if shift >= 64 {
                        return Err(ProtoError::BadVarint);
                    }
                }
                out.push(x);
            }
        }
        other => out.push(other.as_u64()),
    }
    Ok(())
}

pub fn parse_tensor(buf: &[u8]) -> Result<Tensor, String> {
    let mut dims: Vec<u64> = Vec::new();
    let mut dt = 0i32;
    let mut raw: Option<&[u8]> = None;
    let mut floats: Vec<f32> = Vec::new();
    let mut ints: Vec<u64> = Vec::new();
    let mut i64s: Vec<u64> = Vec::new();
    let mut strings: Vec<Vec<u8>> = Vec::new();
    let mut external = false;
    for f in Reader::new(buf) {
        let (n, v) = f.map_err(|e| e.to_string())?;
        match n {
            1 => packed_or_scalar(v, &mut dims).map_err(|e| e.to_string())?,
            2 => dt = v.as_i32(),
            4 => match v {
                crate::proto::Value::Bytes(b) => floats.extend(b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap()))),
                other => floats.push(other.as_f32()),
            },
            5 => packed_or_scalar(v, &mut ints).map_err(|e| e.to_string())?,
            6 => strings.push(v.as_bytes().to_vec()),
            7 => packed_or_scalar(v, &mut i64s).map_err(|e| e.to_string())?,
            9 => raw = Some(v.as_bytes()),
            14 => external = v.as_i32() == 1,
            _ => {}
        }
    }
    if external {
        return Err("external tensor data is not supported".into());
    }
    let shape: Vec<usize> = dims.iter().map(|&d| d as usize).collect();
    let n: usize = shape.iter().product();
    let data = match dt {
        dtype::FLOAT => Data::F32(match raw {
            Some(r) => r.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
            None => floats,
        }),
        dtype::INT64 => Data::I64(match raw {
            Some(r) => r.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect(),
            None => i64s.iter().map(|&x| x as i64).collect(),
        }),
        dtype::INT32 => Data::I32(match raw {
            Some(r) => r.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect(),
            None => ints.iter().map(|&x| x as i32).collect(),
        }),
        dtype::UINT8 => Data::U8(match raw {
            Some(r) => r.to_vec(),
            None => ints.iter().map(|&x| x as u8).collect(),
        }),
        dtype::INT8 => Data::I8(match raw {
            Some(r) => r.iter().map(|&b| b as i8).collect(),
            None => ints.iter().map(|&x| x as i8).collect(),
        }),
        dtype::BOOL => Data::Bool(match raw {
            Some(r) => r.iter().map(|&b| b != 0).collect(),
            None => ints.iter().map(|&x| x != 0).collect(),
        }),
        dtype::STRING => Data::Str(strings),
        t => return Err(format!("unsupported tensor data type {t}")),
    };
    let t = Tensor { shape, data };
    if t.len() != n {
        return Err(format!("tensor has {} elements, shape implies {n}", t.len()));
    }
    Ok(t)
}

fn parse_attr(buf: &[u8]) -> Result<(String, Attr), String> {
    let mut name = String::new();
    let (mut f, mut i, mut st, mut t, mut g) = (None, None, None, None, None);
    let mut floats = Vec::new();
    let mut ints: Vec<u64> = Vec::new();
    let mut ty = 0;
    for fld in Reader::new(buf) {
        let (n, v) = fld.map_err(|e| e.to_string())?;
        match n {
            1 => name = s(v.as_bytes()),
            2 => f = Some(v.as_f32()),
            3 => i = Some(v.as_u64() as i64),
            4 => st = Some(v.as_bytes().to_vec()),
            5 => t = Some(parse_tensor(v.as_bytes())?),
            6 => g = Some(parse_graph(v.as_bytes())?),
            7 => match v {
                crate::proto::Value::Bytes(b) => floats.extend(b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap()))),
                other => floats.push(other.as_f32()),
            },
            8 => packed_or_scalar(v, &mut ints).map_err(|e| e.to_string())?,
            20 => ty = v.as_i32(),
            _ => {}
        }
    }
    // AttributeType: FLOAT=1 INT=2 STRING=3 TENSOR=4 GRAPH=5 FLOATS=6 INTS=7
    let a = match ty {
        1 => Attr::Float(f.unwrap_or(0.0)),
        2 => Attr::Int(i.unwrap_or(0)),
        3 => Attr::Str(st.unwrap_or_default()),
        4 => Attr::Tensor(t.ok_or("missing tensor attribute")?),
        5 => Attr::Graph(Box::new(g.ok_or("missing graph attribute")?)),
        6 => Attr::Floats(floats),
        7 => Attr::Ints(ints.iter().map(|&x| x as i64).collect()),
        _ => {
            // Older exporters omit `type`; infer it.
            if let Some(g) = g {
                Attr::Graph(Box::new(g))
            } else if let Some(t) = t {
                Attr::Tensor(t)
            } else if !ints.is_empty() {
                Attr::Ints(ints.iter().map(|&x| x as i64).collect())
            } else if !floats.is_empty() {
                Attr::Floats(floats)
            } else if let Some(st) = st {
                Attr::Str(st)
            } else if let Some(f) = f {
                Attr::Float(f)
            } else {
                Attr::Int(i.unwrap_or(0))
            }
        }
    };
    Ok((name, a))
}

fn parse_node(buf: &[u8]) -> Result<Node, String> {
    let mut node = Node { name: String::new(), op_type: String::new(), domain: String::new(), inputs: vec![], outputs: vec![], attrs: HashMap::new(), const_inputs: vec![] };
    for f in Reader::new(buf) {
        let (n, v) = f.map_err(|e| e.to_string())?;
        match n {
            1 => node.inputs.push(s(v.as_bytes())),
            2 => node.outputs.push(s(v.as_bytes())),
            3 => node.name = s(v.as_bytes()),
            4 => node.op_type = s(v.as_bytes()),
            5 => {
                let (k, a) = parse_attr(v.as_bytes())?;
                node.attrs.insert(k, a);
            }
            7 => node.domain = s(v.as_bytes()),
            _ => {}
        }
    }
    Ok(node)
}

fn value_info_name(buf: &[u8]) -> Result<String, String> {
    for f in Reader::new(buf) {
        let (n, v) = f.map_err(|e| e.to_string())?;
        if n == 1 {
            return Ok(s(v.as_bytes()));
        }
    }
    Ok(String::new())
}

fn tensor_name(buf: &[u8]) -> Result<String, String> {
    for f in Reader::new(buf) {
        let (n, v) = f.map_err(|e| e.to_string())?;
        if n == 8 {
            return Ok(s(v.as_bytes()));
        }
    }
    Ok(String::new())
}

pub fn parse_graph(buf: &[u8]) -> Result<Graph, String> {
    let mut g = Graph::default();
    for f in Reader::new(buf) {
        let (n, v) = f.map_err(|e| e.to_string())?;
        match n {
            1 => g.nodes.push(parse_node(v.as_bytes())?),
            5 => {
                let name = tensor_name(v.as_bytes())?;
                g.initializers.insert(name, parse_tensor(v.as_bytes())?);
            }
            11 => g.inputs.push(value_info_name(v.as_bytes())?),
            12 => g.outputs.push(value_info_name(v.as_bytes())?),
            _ => {}
        }
    }
    // Initializers may also be listed as inputs; real inputs are the rest.
    let inits = &g.initializers;
    g.inputs.retain(|i| !inits.contains_key(i));
    for n in &mut g.nodes {
        n.const_inputs = n.inputs.iter().map(|i| inits.contains_key(i)).collect();
    }
    Ok(g)
}

impl Model {
    pub fn load(path: &str) -> Result<Model, String> {
        let b = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        Self::from_bytes(&b)
    }

    pub fn from_bytes(b: &[u8]) -> Result<Model, String> {
        let mut graph = None;
        let mut opsets = HashMap::new();
        for f in Reader::new(b) {
            let (n, v) = f.map_err(|e| e.to_string())?;
            match n {
                7 => graph = Some(parse_graph(v.as_bytes())?),
                8 => {
                    let (mut dom, mut ver) = (String::new(), 0i64);
                    for g in Reader::new(v.as_bytes()) {
                        let (k, x) = g.map_err(|e| e.to_string())?;
                        match k {
                            1 => dom = s(x.as_bytes()),
                            2 => ver = x.as_u64() as i64,
                            _ => {}
                        }
                    }
                    opsets.insert(dom, ver);
                }
                _ => {}
            }
        }
        Ok(Model { graph: graph.ok_or("model has no graph")?, opsets })
    }
}
