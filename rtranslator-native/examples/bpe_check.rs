// Checks the Whisper detokenizer against reference lines "ids<TAB>hex(utf8)".
use rtranslator_native::onnx::{tensor::{Data, Tensor}, Session};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let s = Session::load(&a[1]).unwrap();
    let (mut ok, mut bad) = (0, 0);
    for line in std::fs::read_to_string(&a[2]).unwrap().lines() {
        let (ids, hex) = line.split_once('\t').unwrap();
        let ids: Vec<i32> = ids.split(' ').map(|x| x.parse().unwrap()).collect();
        let want: Vec<u8> = (0..hex.len() / 2).map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap()).collect();
        let t = Tensor { shape: vec![1, 1, ids.len()], data: Data::I32(ids.clone()) };
        let out = s.run([("sequences".to_string(), t)].into_iter().collect()).unwrap();
        let Data::Str(v) = &out[0].data else { panic!() };
        if v[0] == want { ok += 1 } else { bad += 1; if bad <= 5 { println!("MISMATCH {ids:?}\n  ours {:?}\n  ref  {:?}", String::from_utf8_lossy(&v[0]), String::from_utf8_lossy(&want)); } }
    }
    println!("BpeDecoder: {ok} identical, {bad} different");
}
