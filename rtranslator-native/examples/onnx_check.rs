//! Node-by-node comparison with onnxruntime (see tools/ort_dump.py).
use rtranslator_native::onnx::tensor::{Data, Tensor};
use rtranslator_native::onnx::Session;
use std::collections::HashMap;

fn read_dump(p: &str) -> Vec<(String, Tensor)> {
    let b = std::fs::read(p).unwrap();
    let mut pos = 0;
    let mut out = Vec::new();
    let rd = |pos: &mut usize, n: usize| { let s = &b[*pos..*pos + n]; *pos += n; s };
    while pos < b.len() {
        let nl = u32::from_le_bytes(rd(&mut pos, 4).try_into().unwrap()) as usize;
        let name = String::from_utf8(rd(&mut pos, nl).to_vec()).unwrap();
        let code = i32::from_le_bytes(rd(&mut pos, 4).try_into().unwrap());
        let nd = u32::from_le_bytes(rd(&mut pos, 4).try_into().unwrap()) as usize;
        let shape: Vec<usize> = (0..nd).map(|_| u64::from_le_bytes(rd(&mut pos, 8).try_into().unwrap()) as usize).collect();
        let n: usize = shape.iter().product();
        let data = match code {
            1 => Data::F32(rd(&mut pos, 4 * n).chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()),
            7 => Data::I64(rd(&mut pos, 8 * n).chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect()),
            6 => Data::I32(rd(&mut pos, 4 * n).chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect()),
            9 => Data::Bool(rd(&mut pos, n).iter().map(|&x| x != 0).collect()),
            2 => Data::U8(rd(&mut pos, n).to_vec()),
            3 => Data::I8(rd(&mut pos, n).iter().map(|&x| x as i8).collect()),
            _ => panic!("code {code}"),
        };
        out.push((name, Tensor { shape, data }));
    }
    out
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let sess = match std::env::var("OPT_LEVEL").ok().and_then(|v| v.parse().ok()) { Some(l) => Session::load_with_level(&a[1], l).unwrap(), None => Session::load(&a[1]).unwrap() };
    if std::env::var("SHOW_OPS").is_ok() { let mut c = std::collections::BTreeMap::new(); for n in &sess.model.graph.nodes { *c.entry(n.op_type.clone()).or_insert(0) += 1; } println!("ops: {c:?}"); }
    let dump = read_dump(&a[2]);
    let mut inputs = HashMap::new();
    let mut refs = HashMap::new();
    for (k, v) in dump {
        if let Some(n) = k.strip_prefix("@in:") { inputs.insert(n.to_string(), v); } else { refs.insert(k, v); }
    }
    if std::env::var("E2E").is_ok() {
        let t0 = std::time::Instant::now();
        let all = sess.run_all(inputs.clone()).unwrap();
        println!("run: {:.3}s", t0.elapsed().as_secs_f64());
        let (mut same, mut diff) = (0, 0);
        for (k, r) in &refs { if let Some(t) = all.get(k) { if t == r { same += 1 } else { diff += 1 } } }
        let outs_ok = sess.output_names().iter().all(|o| all.get(o) == refs.get(o));
        println!("end-to-end: {same} identical intermediates, {diff} different; graph outputs identical: {outs_ok}");
        for (op, t) in rtranslator_native::onnx::profile_report().iter().take(8) { println!("  {op:<24} {t:8.3}s"); }
        return;
    }
    // Run node by node with *reference* inputs to each node, so every op is
    // tested in isolation (errors do not propagate).
    let g = &sess.model.graph;
    let (mut exact, mut close, mut bad, mut unsupported) = (0, 0, 0, std::collections::BTreeMap::new());
    let mut env: HashMap<String, Tensor> = inputs.clone();
    for (k, v) in &g.initializers { env.insert(k.clone(), v.clone()); }
    for (k, v) in &refs { env.entry(k.clone()).or_insert_with(|| v.clone()); }
    let mut worst: Vec<(f32, String)> = Vec::new();
    let mut inexact_by_op: std::collections::BTreeMap<String, usize> = Default::default();
    for node in &g.nodes {
        let ins: Vec<Option<&Tensor>> = node.inputs.iter().map(|n| if n.is_empty() { None } else { env.get(n) }).collect();
        match rtranslator_native::onnx::ops::run_node(node, &ins, &[&env]) {
            Err(e) => { *unsupported.entry(format!("{}::{} ({})", node.domain, node.op_type, e.split(':').next().unwrap_or(""))).or_insert(0) += 1; }
            Ok(outs) => for (name, t) in node.outputs.iter().zip(outs) {
                let Some(r) = refs.get(name) else { continue };
                if &t == r { exact += 1; continue; }
                let d = match (&t.data, &r.data) {
                    (Data::F32(x), Data::F32(y)) if t.shape == r.shape => x.iter().zip(y).map(|(p, q)| (p - q).abs() / q.abs().max(1e-3)).fold(0.0, f32::max),
                    _ => f32::INFINITY,
                };
                if d < 1e-3 { close += 1 } else { bad += 1 }
                if std::env::var("CHECK_OP").ok().as_deref() == Some(node.op_type.as_str()) {
                    if let (Data::F32(x), Data::F32(y)) = (&t.data, &r.data) {
                        let nd = x.iter().zip(y).filter(|(p, q)| p != q).count();
                        let first = x.iter().zip(y).position(|(p, q)| p != q).unwrap_or(0);
                        println!("  {name}: {nd}/{} differ; first @{first}: ours {:e} ref {:e}", x.len(), x[first], y[first]);
                        let idx: Vec<usize> = x.iter().zip(y).enumerate().filter(|(_, (p, q))| p != q).map(|(i, _)| i).take(12).collect();
                        println!("    indices {idx:?}");
                    }
                }
                *inexact_by_op.entry(node.op_type.clone()).or_insert(0usize) += 1;
                worst.push((d, format!("{} {} {:?} vs {:?}", node.op_type, name, t.shape, r.shape)));
            }
        }
    }
    worst.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    println!("nodes outputs: exact {exact}, close {close}, wrong {bad}");
    for (d, w) in worst.iter().take(6) { println!("  max rel diff {d:.3e}: {w}"); }
    println!("  not bit-exact by op: {inexact_by_op:?}");
    for (k, v) in &unsupported { println!("  not yet implemented: {k} x{v}"); }
}
