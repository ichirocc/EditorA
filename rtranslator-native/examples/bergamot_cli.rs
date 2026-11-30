//! Same interface as the C++ reference harness `rt_ref`:
//! `bergamot_cli <toEng.yml|-> <fromEng.yml|->`, one input per stdin line.
use rtranslator_native::bergamot::{pivot_multiple, translate_multiple, TranslationModel};
use std::io::{BufRead, Write};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let load = |p: &str| if p == "-" { None } else { Some(TranslationModel::from_config(&std::fs::read_to_string(p).unwrap()).unwrap()) };
    let (first, second) = (load(&a[1]), load(&a[2]));
    let inputs: Vec<Vec<u8>> = std::io::stdin().lock().split(b'\n').map(|l| l.unwrap()).collect();
    let out = match (&first, &second) {
        (Some(f), Some(s)) => pivot_multiple(f, s, inputs),
        (Some(m), None) | (None, Some(m)) => translate_multiple(m, inputs),
        _ => panic!("no model"),
    };
    let mut o = std::io::stdout().lock();
    for mut t in out {
        for c in t.iter_mut() { if *c == b'\n' { *c = b' '; } }
        o.write_all(&t).unwrap(); o.write_all(b"\n").unwrap();
    }
}
