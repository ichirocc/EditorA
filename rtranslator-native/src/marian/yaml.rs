//! Minimal YAML reader for the flat configs Marian/bergamot use:
//! `key: value`, `key: [a, b]` and block lists (`key:` + `  - item`).

#[derive(Default, Debug, Clone)]
pub struct Yaml {
    scalars: Vec<(String, String)>,
    lists: Vec<(String, Vec<String>)>,
}

fn unquote(s: &str) -> String {
    let s = s.trim();
    if s.len() >= 2 && ((s.starts_with('"') && s.ends_with('"')) || (s.starts_with('\'') && s.ends_with('\''))) {
        s[1..s.len() - 1].to_string()
    } else {
        s.to_string()
    }
}

impl Yaml {
    pub fn parse(text: &str) -> Yaml {
        let mut y = Yaml::default();
        let mut current_list: Option<usize> = None;
        for raw in text.lines() {
            let line = raw.trim_end();
            if line.trim().is_empty() || line.trim_start().starts_with('#') {
                continue;
            }
            let trimmed = line.trim_start();
            if let Some(item) = trimmed.strip_prefix("- ").or_else(|| if trimmed == "-" { Some("") } else { None }) {
                if let Some(i) = current_list {
                    y.lists[i].1.push(unquote(item));
                }
                continue;
            }
            current_list = None;
            if let Some((k, v)) = line.split_once(':') {
                let k = k.trim().to_string();
                let v = v.trim();
                if v.is_empty() {
                    y.lists.push((k.clone(), Vec::new()));
                    current_list = Some(y.lists.len() - 1);
                    y.scalars.push((k, String::new()));
                } else if v.starts_with('[') && v.ends_with(']') {
                    let items = v[1..v.len() - 1].split(',').map(unquote).filter(|s| !s.is_empty()).collect();
                    y.lists.push((k, items));
                } else {
                    y.scalars.push((k, unquote(v)));
                }
            }
        }
        y
    }

    /// Last value wins, as when YAML maps are merged.
    pub fn get(&self, key: &str) -> Option<&str> {
        self.scalars.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
    }

    pub fn list(&self, key: &str) -> Vec<String> {
        self.lists.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v.clone()).unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn parses_config() {
        let y = Yaml::parse("models:\n  - /a/model.bin\nvocabs:\n  - v1\n  - v2\nbeam-size: 1\ninput-types: []\nshortlist: \n  - lex\n  - false\n");
        assert_eq!(y.list("models"), vec!["/a/model.bin"]);
        assert_eq!(y.list("vocabs"), vec!["v1", "v2"]);
        assert_eq!(y.list("shortlist"), vec!["lex", "false"]);
        assert_eq!(y.get("beam-size"), Some("1"));
        assert!(y.list("input-types").is_empty());
    }
}
