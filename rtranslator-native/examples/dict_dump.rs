//! Dumps every dictionary blob as sorted `key\tv1|v2...` lines, one file
//! per (lang, toEnglish), for comparison with an independent decoder.
use rtranslator_native::dictionary::parse_data_map;
use rtranslator_native::sqlite::{Database, SqlValue};
use std::io::Write;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (db_path, out_dir) = (&a[1], &a[2]);
    let mut db = Database::open(db_path).unwrap();
    let t = db.tables().unwrap().into_iter().find(|t| t.name == "dictionaries").unwrap();
    let mut keys = Vec::new();
    db.scan(t.root_page, &mut |_, r| {
        if let (SqlValue::Text(l), SqlValue::Integer(e)) = (&r[0], &r[1]) { keys.push((String::from_utf8_lossy(l).into_owned(), *e)); }
        true
    }).unwrap();
    for (lang, to_en) in keys {
        let blob = db.select_first("dictionaries", "data", &[("srcLang", SqlValue::Text(lang.clone().into_bytes())), ("toEnglish", SqlValue::Integer(to_en))]).unwrap();
        let Some(SqlValue::Blob(b)) = blob else { panic!("no blob") };
        let m = parse_data_map(&b).unwrap();
        let mut ks: Vec<_> = m.keys().collect();
        ks.sort();
        let mut f = std::io::BufWriter::new(std::fs::File::create(format!("{out_dir}/{lang}_{to_en}.txt")).unwrap());
        for k in ks {
            f.write_all(k).unwrap(); f.write_all(b"\t").unwrap();
            f.write_all(&m[k].join(&b'|')).unwrap(); f.write_all(b"\n").unwrap();
        }
    }
}
