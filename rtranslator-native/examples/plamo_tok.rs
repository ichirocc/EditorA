// Tokenizes stdin lines (literal \n = newline) with the PLaMo 3 tokenizer: one line of ids per input line.
use std::io::BufRead;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let g = rtranslator_native::plamo::gguf::Gguf::load(&a[1]).unwrap();
    let t = rtranslator_native::plamo::tokenizer::Tokenizer::from_gguf(&g).unwrap();
    for line in std::io::stdin().lock().lines() {
        let l = line.unwrap().replace("\\n", "\n");
        let ids = t.tokenize(&l);
        println!("{}", ids.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(" "));
    }
}
