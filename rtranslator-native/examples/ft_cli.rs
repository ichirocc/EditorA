//! For each stdin line prints `label<TAB>prob(%.9g)` using k=1 and the
//! given threshold, exactly like FastTextWrapper.cpp's predictLanguage.
use rtranslator_native::fasttext::FastText;
use std::io::{BufRead, Write};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let ft = FastText::load(&a[1]).expect("load");
    let thr: f64 = a.get(2).map(|s| s.parse().unwrap()).unwrap_or(0.0);
    let mut out = std::io::BufWriter::new(std::io::stdout());
    for line in std::io::stdin().lock().split(b'\n') {
        let line = line.unwrap();
        let p = ft.predict_line(&line, 1, thr as f32).unwrap();
        match p.first() {
            Some((prob, label)) => writeln!(out, "{}\t{:08x}", label.strip_prefix("__label__").unwrap_or(label), prob.to_bits()).unwrap(),
            None => writeln!(out, "und").unwrap(),
        }
    }
}
