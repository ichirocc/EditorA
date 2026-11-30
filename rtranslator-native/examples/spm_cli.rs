//! Differential-testing helper: for each stdin line prints
//! `ids<TAB>pieces<TAB>decode(ids)` (pieces joined by U+0001).
use rtranslator_native::sentencepiece::SentencePieceProcessor;
use std::io::{BufRead, Write};

fn main() {
    let model = std::env::args().nth(1).expect("model path");
    let sp = SentencePieceProcessor::load(&model).expect("load");
    let stdin = std::io::stdin();
    let mut out = std::io::BufWriter::new(std::io::stdout());
    for line in stdin.lock().split(b'\n') {
        let line = line.unwrap();
        let ids = sp.encode(&line);
        let pieces = sp.encode_as_pieces(&line);
        let dec = sp.decode(&ids);
        let ids_s: Vec<String> = ids.iter().map(|i| i.to_string()).collect();
        out.write_all(ids_s.join(" ").as_bytes()).unwrap();
        out.write_all(b"\t").unwrap();
        out.write_all(&pieces.join(&b'\x01')).unwrap();
        out.write_all(b"\t").unwrap();
        out.write_all(&dec).unwrap();
        out.write_all(b"\n").unwrap();
    }
}
