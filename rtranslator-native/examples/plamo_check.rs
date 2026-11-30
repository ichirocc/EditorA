// Compares Rust PLaMo computations with an arm64 llama.cpp dump (tools/plamo/dump.cpp).
use rtranslator_native::plamo::{gguf::Gguf, quant::*};
use std::collections::HashMap;

struct T { ty: u32, ne: [i64; 4], data: Vec<u8> }

fn read_dump(p: &str) -> Vec<(String, T)> {
    let b = std::fs::read(p).unwrap();
    let mut o = 0;
    let mut out = vec![];
    let u32a = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let u64a = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
    while o < b.len() {
        let nl = u32a(o) as usize; o += 4;
        let name = String::from_utf8_lossy(&b[o..o + nl]).into_owned(); o += nl;
        let ty = u32a(o); o += 4;
        let mut ne = [0i64; 4];
        for k in 0..4 { ne[k] = u64a(o) as i64; o += 8; }
        o += 32;
        let sz = u64a(o) as usize; o += 8;
        out.push((name, T { ty, ne, data: b[o..o + sz].to_vec() }));
        o += sz;
    }
    out
}

fn f32s(t: &T) -> Vec<f32> { t.data.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect() }

fn cmp(name: &str, ours: &[f32], refv: &[f32]) {
    let n = ours.len().min(refv.len());
    let diff = (0..n).filter(|&i| ours[i].to_bits() != refv[i].to_bits()).count();
    let maxd = (0..n).map(|i| (ours[i] - refv[i]).abs()).fold(0.0f32, f32::max);
    println!("{name:24} {} / {n} differ, max abs diff {maxd:e}{}", diff, if ours.len() != refv.len() { format!(" (len {} vs {})", ours.len(), refv.len()) } else { String::new() });
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let g = Gguf::load(&a[1]).unwrap();
    let dump = read_dump(&a[2]);
    let ids: Vec<i32> = a[3].split(' ').map(|s| s.parse().unwrap()).collect();
    let first: HashMap<&str, &T> = { let mut m = HashMap::new(); for (n, t) in &dump { m.entry(n.as_str()).or_insert(t); } m };
    let tensor = |name: &str| -> (&[u8], u32, Vec<u64>) {
        let t = g.tensor(name).unwrap_or_else(|| panic!("{name}"));
        let start = g.data_start + t.offset as usize;
        (&g.bytes[start..], t.ggml_type, t.dims.clone())
    };
    let f32t = |name: &str| -> Vec<f32> { let (b, ty, d) = tensor(name); assert_eq!(ty, GGML_F32); let n: u64 = d.iter().product(); b[..n as usize * 4].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect() };
    let eps = g.get("plamo3.attention.layer_norm_rms_epsilon").unwrap().as_f64().unwrap() as f32;
    let d = 1536usize;
    // embedding rows
    let (eb, ety, _) = tensor("token_embd.weight");
    assert_eq!(ety, GGML_Q4_K);
    let row_bytes = d / QK_K * Q4_K_BYTES;
    let mut embd = vec![0f32; ids.len() * d];
    for (k, &id) in ids.iter().enumerate() {
        dequant_q4_k(&eb[id as usize * row_bytes..(id as usize + 1) * row_bytes], &mut embd[k * d..(k + 1) * d]);
    }
    cmp("embd", &embd, &f32s(first["embd"]));
    // first attention norm
    let refe = f32s(first["embd"]);
    let mut norm = vec![0f32; refe.len()];
    for k in 0..ids.len() { rms_norm(&refe[k * d..(k + 1) * d], eps, &mut norm[k * d..(k + 1) * d]); }
    cmp("norm-0 (from ref embd)", &norm, &f32s(first["norm-0"]));
    let w = f32t("blk.0.attn_norm.weight");
    let refn = f32s(first["norm-0"]);
    let an: Vec<f32> = refn.iter().enumerate().map(|(i, &v)| v * w[i % d]).collect();
    cmp("attn_norm-0 (named wqkv-0)", &an, &f32s(first["wqkv-0"]));
    let _ = first["embd"].ty; let _ = first["embd"].ne;
}
