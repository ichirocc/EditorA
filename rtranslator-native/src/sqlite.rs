//! Read-only reader for the SQLite 3 file format, enough to run the
//! single query `DictionaryTranslator.cpp` issues:
//! `SELECT data FROM dictionaries WHERE srcLang = ? AND toEnglish = ?`.
//!
//! Supports rowid tables of any depth, overflow pages, all record serial
//! types, and UTF-8 databases. Indexes are not needed: tables are scanned.
//! See <https://www.sqlite.org/fileformat2.html>.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

#[derive(Debug, Clone, PartialEq)]
pub enum SqlValue {
    Null,
    Integer(i64),
    Real(f64),
    Text(Vec<u8>),
    Blob(Vec<u8>),
}

impl SqlValue {
    /// Equality as SQLite applies it between a stored value and a bound
    /// parameter after column affinity: numbers compare numerically.
    pub fn sql_eq(&self, other: &SqlValue) -> bool {
        match (self, other) {
            (SqlValue::Integer(a), SqlValue::Integer(b)) => a == b,
            (SqlValue::Integer(a), SqlValue::Real(b)) | (SqlValue::Real(b), SqlValue::Integer(a)) => (*a as f64) == *b,
            (SqlValue::Real(a), SqlValue::Real(b)) => a == b,
            (SqlValue::Text(a), SqlValue::Text(b)) => a == b,
            (SqlValue::Blob(a), SqlValue::Blob(b)) => a == b,
            _ => false,
        }
    }
}

#[derive(Debug)]
pub struct SqliteError(pub String);

impl std::fmt::Display for SqliteError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "sqlite: {}", self.0)
    }
}
impl std::error::Error for SqliteError {}

fn err<T>(m: impl Into<String>) -> Result<T, SqliteError> {
    Err(SqliteError(m.into()))
}

pub struct Database {
    file: File,
    page_size: usize,
    usable: usize,
    page_count: u32,
}

/// A table from `sqlite_master`.
#[derive(Debug, Clone)]
pub struct Table {
    pub name: String,
    pub root_page: u32,
    pub columns: Vec<String>,
    /// Index of an `INTEGER PRIMARY KEY` column (stored as the rowid).
    pub rowid_alias: Option<usize>,
}

fn varint(b: &[u8], pos: &mut usize) -> Result<i64, SqliteError> {
    let mut v: u64 = 0;
    for i in 0..9 {
        let Some(&c) = b.get(*pos) else { return err("truncated varint") };
        *pos += 1;
        if i == 8 {
            v = (v << 8) | c as u64;
            return Ok(v as i64);
        }
        v = (v << 7) | (c & 0x7f) as u64;
        if c & 0x80 == 0 {
            return Ok(v as i64);
        }
    }
    unreachable!()
}

fn be(b: &[u8]) -> u64 {
    b.iter().fold(0u64, |a, &x| (a << 8) | x as u64)
}

impl Database {
    pub fn open(path: impl AsRef<std::path::Path>) -> Result<Database, SqliteError> {
        let mut file = File::open(path).map_err(|e| SqliteError(e.to_string()))?;
        let mut h = [0u8; 100];
        file.read_exact(&mut h).map_err(|_| SqliteError("file is not a database".into()))?;
        if &h[..16] != b"SQLite format 3\0" {
            return err("file is not a database");
        }
        let ps = u16::from_be_bytes([h[16], h[17]]) as usize;
        let page_size = if ps == 1 { 65536 } else { ps };
        if page_size < 512 || !page_size.is_power_of_two() {
            return err("invalid page size");
        }
        let reserved = h[20] as usize;
        if reserved + 480 > page_size {
            return err("invalid reserved space"); // SQLite requires usable size >= 480
        }
        let encoding = u32::from_be_bytes([h[56], h[57], h[58], h[59]]);
        if encoding != 1 && encoding != 0 {
            return err("only UTF-8 databases are supported");
        }
        let len = file.metadata().map_err(|e| SqliteError(e.to_string()))?.len();
        let page_count = (len / page_size as u64) as u32;
        Ok(Database { file, page_size, usable: page_size - reserved, page_count })
    }

    fn page(&mut self, n: u32) -> Result<Vec<u8>, SqliteError> {
        if n == 0 || n > self.page_count {
            return err(format!("page {n} out of range"));
        }
        let mut buf = vec![0u8; self.page_size];
        self.file
            .seek(SeekFrom::Start((n as u64 - 1) * self.page_size as u64))
            .and_then(|_| self.file.read_exact(&mut buf))
            .map_err(|e| SqliteError(e.to_string()))?;
        Ok(buf)
    }

    /// Reads a table-leaf cell payload, following overflow pages.
    fn payload(&mut self, page: &[u8], mut pos: usize) -> Result<(i64, Vec<u8>), SqliteError> {
        let p = varint(page, &mut pos)? as usize;
        let rowid = varint(page, &mut pos)?;
        let u = self.usable;
        let x = u - 35;
        let local = if p <= x {
            p
        } else {
            let m = ((u - 12) * 32 / 255) - 23;
            let k = m + ((p - m) % (u - 4));
            if k <= x {
                k
            } else {
                m
            }
        };
        let Some(local_bytes) = page.get(pos..pos + local) else { return err("cell overflows page") };
        // cap the reservation: a corrupt payload size must not allocate unbounded memory
        let mut out = Vec::with_capacity(p.min(self.page_count as usize * self.page_size));
        out.extend_from_slice(local_bytes);
        if local < p {
            let mut next = be(&page[pos + local..pos + local + 4]) as u32;
            let mut guard = 0u32;
            while out.len() < p {
                if next == 0 || guard > self.page_count {
                    return err("broken overflow chain");
                }
                guard += 1;
                let ov = self.page(next)?;
                next = be(&ov[..4]) as u32;
                let take = (p - out.len()).min(u - 4);
                out.extend_from_slice(&ov[4..4 + take]);
            }
        }
        Ok((rowid, out))
    }

    /// Visits every row of the table B-tree rooted at `root`, in rowid
    /// order. `f` returns `false` to stop early.
    pub fn scan(&mut self, root: u32, f: &mut dyn FnMut(i64, Vec<SqlValue>) -> bool) -> Result<bool, SqliteError> {
        let page = self.page(root)?;
        let off = if root == 1 { 100 } else { 0 };
        let kind = page[off];
        let ncells = u16::from_be_bytes([page[off + 3], page[off + 4]]) as usize;
        match kind {
            0x0D => {
                for i in 0..ncells {
                    let cp = off + 8 + 2 * i;
                    let cell = u16::from_be_bytes([page[cp], page[cp + 1]]) as usize;
                    let (rowid, payload) = self.payload(&page, cell)?;
                    if !f(rowid, decode_record(&payload)?) {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            0x05 => {
                for i in 0..ncells {
                    let cp = off + 12 + 2 * i;
                    let cell = u16::from_be_bytes([page[cp], page[cp + 1]]) as usize;
                    let child = be(&page[cell..cell + 4]) as u32;
                    if !self.scan(child, f)? {
                        return Ok(false);
                    }
                }
                let right = be(&page[off + 8..off + 12]) as u32;
                self.scan(right, f)
            }
            k => err(format!("unexpected b-tree page type {k:#x} for a table")),
        }
    }

    pub fn tables(&mut self) -> Result<Vec<Table>, SqliteError> {
        let mut rows = Vec::new();
        self.scan(1, &mut |_, r| {
            rows.push(r);
            true
        })?;
        let mut out = Vec::new();
        for r in rows {
            if r.len() < 5 {
                continue;
            }
            let (SqlValue::Text(t), SqlValue::Text(name), SqlValue::Integer(root), SqlValue::Text(sql)) = (&r[0], &r[1], &r[3], &r[4]) else {
                continue;
            };
            if t != b"table" {
                continue;
            }
            let sql = String::from_utf8_lossy(sql).into_owned();
            let (columns, rowid_alias) = parse_columns(&sql);
            out.push(Table { name: String::from_utf8_lossy(name).into_owned(), root_page: *root as u32, columns, rowid_alias });
        }
        Ok(out)
    }

    /// `SELECT <col> FROM <table> WHERE a = ? AND b = ? ... LIMIT 1`.
    pub fn select_first(&mut self, table: &str, column: &str, filters: &[(&str, SqlValue)]) -> Result<Option<SqlValue>, SqliteError> {
        let t = self
            .tables()?
            .into_iter()
            .find(|t| t.name.eq_ignore_ascii_case(table))
            .ok_or_else(|| SqliteError(format!("no such table: {table}")))?;
        let idx = |name: &str| t.columns.iter().position(|c| c.eq_ignore_ascii_case(name));
        let col = idx(column).ok_or_else(|| SqliteError(format!("no such column: {column}")))?;
        let mut fidx = Vec::new();
        for (name, v) in filters {
            fidx.push((idx(name).ok_or_else(|| SqliteError(format!("no such column: {name}")))?, v.clone()));
        }
        let alias = t.rowid_alias;
        let get = |row: &[SqlValue], rowid: i64, i: usize| -> SqlValue {
            if Some(i) == alias {
                SqlValue::Integer(rowid)
            } else {
                // Columns added by ALTER TABLE may be missing: they are NULL.
                row.get(i).cloned().unwrap_or(SqlValue::Null)
            }
        };
        let mut found = None;
        self.scan(t.root_page, &mut |rowid, row| {
            if fidx.iter().all(|(i, v)| get(&row, rowid, *i).sql_eq(v)) {
                found = Some(get(&row, rowid, col));
                false
            } else {
                true
            }
        })?;
        Ok(found)
    }
}

fn decode_record(p: &[u8]) -> Result<Vec<SqlValue>, SqliteError> {
    let mut pos = 0;
    let hsize = varint(p, &mut pos)? as usize;
    let mut types = Vec::new();
    while pos < hsize {
        types.push(varint(p, &mut pos)?);
    }
    let mut body = hsize;
    let mut out = Vec::with_capacity(types.len());
    for t in types {
        let (v, n) = match t {
            0 => (SqlValue::Null, 0),
            1 | 2 | 3 | 4 | 5 | 6 => {
                let n = [0, 1, 2, 3, 4, 6, 8][t as usize];
                let Some(b) = p.get(body..body + n) else { return err("truncated record") };
                let raw = be(b);
                let shift = 64 - 8 * n as u32;
                (SqlValue::Integer(((raw << shift) as i64) >> shift), n)
            }
            7 => {
                let Some(b) = p.get(body..body + 8) else { return err("truncated record") };
                (SqlValue::Real(f64::from_bits(be(b))), 8)
            }
            8 => (SqlValue::Integer(0), 0),
            9 => (SqlValue::Integer(1), 0),
            t if t >= 12 => {
                let n = ((t - if t % 2 == 0 { 12 } else { 13 }) / 2) as usize;
                let Some(b) = p.get(body..body + n) else { return err("truncated record") };
                let v = if t % 2 == 0 { SqlValue::Blob(b.to_vec()) } else { SqlValue::Text(b.to_vec()) };
                (v, n)
            }
            _ => return err("invalid serial type"),
        };
        body += n;
        out.push(v);
    }
    Ok(out)
}

/// Extracts column names from a `CREATE TABLE` statement.
fn parse_columns(sql: &str) -> (Vec<String>, Option<usize>) {
    let Some(open) = sql.find('(') else { return (Vec::new(), None) };
    let inner = &sql[open + 1..sql.rfind(')').unwrap_or(sql.len())];
    let mut parts = Vec::new();
    let (mut depth, mut start) = (0, 0);
    let mut quote: Option<char> = None;
    for (i, c) in inner.char_indices() {
        match quote {
            Some(q) if c == q => quote = None,
            Some(_) => {}
            None => match c {
                '\'' | '"' | '`' => quote = Some(c),
                '[' => quote = Some(']'),
                '(' => depth += 1,
                ')' => depth -= 1,
                ',' if depth == 0 => {
                    parts.push(&inner[start..i]);
                    start = i + 1;
                }
                _ => {}
            },
        }
    }
    parts.push(&inner[start..]);
    let mut cols = Vec::new();
    let mut alias = None;
    for part in parts {
        let p = part.trim();
        let upper = p.to_ascii_uppercase();
        if ["CONSTRAINT", "PRIMARY", "UNIQUE", "CHECK", "FOREIGN"].iter().any(|k| upper.starts_with(k)) {
            continue;
        }
        let name: String = if let Some(q) = p.chars().next().filter(|c| "\"`[".contains(*c)) {
            let close = if q == '[' { ']' } else { q };
            p[1..].split(close).next().unwrap_or("").to_string()
        } else {
            p.split_whitespace().next().unwrap_or("").to_string()
        };
        let words: Vec<&str> = upper.split_whitespace().collect();
        if words.get(1) == Some(&"INTEGER") && upper.contains("PRIMARY KEY") && !upper.contains("DESC") {
            alias = Some(cols.len());
        }
        cols.push(name);
    }
    (cols, alias)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_create_table() {
        let (c, a) = parse_columns("CREATE TABLE dictionaries(\n srcLang CHAR(3),\n toEnglish BOOLEAN,\n data MEDIUMBLOB,\n PRIMARY KEY (srcLang, toEnglish)\n)");
        assert_eq!(c, vec!["srcLang", "toEnglish", "data"]);
        assert_eq!(a, None);
        let (c, a) = parse_columns("CREATE TABLE t(id INTEGER PRIMARY KEY, \"x y\" TEXT)");
        assert_eq!(c, vec!["id", "x y"]);
        assert_eq!(a, Some(0));
    }

    #[test]
    fn decodes_varints_and_records() {
        let mut pos = 0;
        assert_eq!(varint(&[0x81, 0x00], &mut pos).unwrap(), 128);
        // header: size 3, types int8(1), text len 2 (17)
        let rec = [3u8, 1, 17, 0xff, b'h', b'i'];
        let v = decode_record(&rec).unwrap();
        assert_eq!(v, vec![SqlValue::Integer(-1), SqlValue::Text(b"hi".to_vec())]);
    }
}
