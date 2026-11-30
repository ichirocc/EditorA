//! Runs against the real RTranslator dictionary database when available
//! (set RTRANSLATOR_DICT_DB); skipped otherwise.
use rtranslator_native::dictionary::DictionaryTranslator;

#[test]
fn translates_through_english() {
    let Ok(db) = std::env::var("RTRANSLATOR_DICT_DB") else { return };
    let d = DictionaryTranslator::new();
    d.initialize_service(&db);
    for l in ["jpn", "deu", "vie"] {
        d.load_dictionary(l);
        assert!(d.is_loaded(l), "{l} not loaded");
    }
    let s = |v: Vec<Vec<u8>>| v.into_iter().map(|b| String::from_utf8(b).unwrap()).collect::<Vec<_>>();
    let to_en = s(d.translate_word("猫".as_bytes(), "jpn", "eng").unwrap());
    let de = s(d.translate_word("猫".as_bytes(), "jpn", "deu").unwrap());
    let en_de = s(d.translate_word(b"cat", "eng", "deu").unwrap());
    println!("猫 -> en {to_en:?}\n猫 -> de {de:?}\ncat -> de {en_de:?}");
    assert!(to_en.iter().any(|w| w == "cat"));
    assert!(!de.is_empty());
    assert!(d.contains_word(b"cat", "eng").unwrap());
    assert_eq!(s(d.translate_word(b"x", "deu", "deu").unwrap()), vec!["x"]);
    assert!(d.translate_word(b"x", "fra", "eng").is_err()); // not loaded
    d.unload_dictionary("jpn");
    assert!(!d.is_loaded("jpn"));
}
