// Compares eigen-style Log against saved (x, y) npy pairs (float32, raw after header).
fn main() {
    for p in std::env::args().skip(1) {
        let b = std::fs::read(&p).unwrap();
        let hl = u16::from_le_bytes([b[8], b[9]]) as usize + 10;
        let v: Vec<f32> = b[hl..].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let n = v.len() / 2;
        let t = rtranslator_native::onnx::tensor::Tensor::f32(vec![n], v[..n].to_vec());
        let node = rtranslator_native::onnx::model::Node { name: "l".into(), op_type: "Log".into(), domain: "".into(), inputs: vec![], outputs: vec![], attrs: Default::default(), const_inputs: vec![] };
        let o = rtranslator_native::onnx::ops::run_node(&node, &[Some(&t)], &Default::default()).unwrap();
        let o = o[0].as_f32().unwrap();
        let bad: Vec<usize> = (0..n).filter(|&i| o[i] != v[n + i]).collect();
        println!("{p}: {} / {n} differ {:?}", bad.len(), &bad[..bad.len().min(8)]);
    }
}
