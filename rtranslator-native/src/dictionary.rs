//! Port of `DictionaryTranslator.cpp`: word-level translation through
//! English using the protobuf dictionaries stored in an SQLite database.
//!
//! The protobuf schema (`dictionary_data.proto`) is:
//! ```proto
//! package mydata;
//! message Values  { repeated string value = 1; }
//! message DataMap { map<string, Values> data = 1; }
//! ```

use crate::proto::Reader;
use crate::sqlite::{Database, SqlValue};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// Keys and values are kept as raw bytes, exactly like `std::string`.
pub type DataMap = HashMap<Vec<u8>, Vec<Vec<u8>>>;

/// Parses a serialized `mydata::DataMap`. Like protobuf maps, a repeated
/// key keeps the last entry.
pub fn parse_data_map(buf: &[u8]) -> Result<DataMap, String> {
    let mut map = HashMap::new();
    for f in Reader::new(buf) {
        let (n, v) = f.map_err(|e| e.to_string())?;
        if n != 1 {
            continue;
        }
        let mut key = Vec::new();
        let mut values = Vec::new();
        for g in Reader::new(v.as_bytes()) {
            let (m, w) = g.map_err(|e| e.to_string())?;
            match m {
                1 => key = w.as_bytes().to_vec(),
                2 => {
                    // A map value appearing twice is merged (repeated fields append).
                    for h in Reader::new(w.as_bytes()) {
                        let (k, x) = h.map_err(|e| e.to_string())?;
                        if k == 1 {
                            values.push(x.as_bytes().to_vec());
                        }
                    }
                }
                _ => {}
            }
        }
        map.insert(key, values);
    }
    Ok(map)
}

struct Container {
    to_english: Arc<DataMap>,
    from_english: Arc<DataMap>,
}

#[derive(Default)]
struct State {
    db_path: String,
    cache: HashMap<String, Arc<Container>>,
}

/// The service with the same semantics as the C++ globals.
#[derive(Default)]
pub struct DictionaryTranslator {
    state: Mutex<State>,
}

impl DictionaryTranslator {
    pub fn new() -> Self {
        Self::default()
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn initialize_service(&self, db_path: &str) {
        self.lock().db_path = db_path.to_string();
    }

    /// `getDictData`: `None` when the database, the row or the blob is
    /// missing or cannot be parsed.
    fn get_dict_data(db_path: &str, lang: &str, to_english: bool) -> Option<DataMap> {
        let mut db = Database::open(db_path).ok()?;
        let filters = [("srcLang", SqlValue::Text(lang.as_bytes().to_vec())), ("toEnglish", SqlValue::Integer(to_english as i64))];
        match db.select_first("dictionaries", "data", &filters).ok()? {
            Some(SqlValue::Blob(b)) | Some(SqlValue::Text(b)) if !b.is_empty() => parse_data_map(&b).ok(),
            _ => None,
        }
    }

    pub fn load_dictionary(&self, lang: &str) {
        let mut st = self.lock();
        if st.cache.contains_key(lang) {
            return;
        }
        let to = Self::get_dict_data(&st.db_path, lang, true);
        let from = Self::get_dict_data(&st.db_path, lang, false);
        if let (Some(to), Some(from)) = (to, from) {
            st.cache.insert(lang.to_string(), Arc::new(Container { to_english: Arc::new(to), from_english: Arc::new(from) }));
        }
    }

    pub fn unload_dictionary(&self, lang: &str) {
        self.lock().cache.remove(lang);
    }

    pub fn is_loaded(&self, lang: &str) -> bool {
        self.lock().cache.contains_key(lang)
    }

    pub fn translate_word(&self, word: &[u8], src_lang: &str, tgt_lang: &str) -> Result<Vec<Vec<u8>>, String> {
        let st = self.lock();
        if src_lang == tgt_lang {
            return Ok(vec![word.to_vec()]);
        }
        let mut first = None;
        let mut second = None;
        if src_lang != "eng" {
            let c = st.cache.get(src_lang).ok_or_else(|| format!("Missing loaded dict: {src_lang}"))?;
            first = Some(c.to_english.clone());
        }
        if tgt_lang != "eng" {
            let c = st.cache.get(tgt_lang).ok_or_else(|| format!("Missing loaded dict: {tgt_lang}"))?;
            second = Some(c.from_english.clone());
        }
        match (first, second) {
            (Some(first), Some(second)) => {
                if let Some(en_words) = first.get(word) {
                    for en in en_words {
                        if let Some(t) = second.get(en) {
                            return Ok(t.clone());
                        }
                    }
                }
            }
            (Some(d), None) | (None, Some(d)) => {
                if let Some(t) = d.get(word) {
                    return Ok(t.clone());
                }
            }
            (None, None) => return Err("Missing loaded dictionaries".into()),
        }
        Ok(Vec::new())
    }

    pub fn contains_word(&self, word: &[u8], lang: &str) -> Result<bool, String> {
        let st = self.lock();
        let dict = if lang != "eng" {
            st.cache.get(lang).ok_or_else(|| format!("Missing loaded dict: {lang}"))?.to_english.clone()
        } else {
            // English uses the deu "from English" dictionary, the largest one.
            st.cache.get("deu").ok_or_else(|| format!("Missing loaded dict: {lang}"))?.from_english.clone()
        };
        Ok(dict.contains_key(word))
    }

    pub fn cleanup(&self) {
        self.lock().cache.clear();
    }
}
