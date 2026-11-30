//! Minimal protobuf wire-format reader (proto2/proto3 compatible).
//!
//! Only decoding is needed by the ported components (SentencePiece models,
//! dictionary blobs, ...). Unknown fields are skipped, as protobuf does.

#[derive(Debug, Clone, PartialEq)]
pub enum ProtoError {
    Truncated,
    BadVarint,
    BadWireType(u8),
}

impl std::fmt::Display for ProtoError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ProtoError::Truncated => write!(f, "protobuf: truncated message"),
            ProtoError::BadVarint => write!(f, "protobuf: malformed varint"),
            ProtoError::BadWireType(w) => write!(f, "protobuf: invalid wire type {w}"),
        }
    }
}

impl std::error::Error for ProtoError {}

/// A decoded field value.
#[derive(Debug, Clone, Copy)]
pub enum Value<'a> {
    Varint(u64),
    Fixed64(u64),
    Bytes(&'a [u8]),
    Fixed32(u32),
}

impl<'a> Value<'a> {
    pub fn as_u64(&self) -> u64 {
        match *self {
            Value::Varint(v) | Value::Fixed64(v) => v,
            Value::Fixed32(v) => v as u64,
            Value::Bytes(_) => 0,
        }
    }
    pub fn as_i32(&self) -> i32 {
        self.as_u64() as i32
    }
    pub fn as_bool(&self) -> bool {
        self.as_u64() != 0
    }
    pub fn as_f32(&self) -> f32 {
        match *self {
            Value::Fixed32(v) => f32::from_bits(v),
            _ => 0.0,
        }
    }
    pub fn as_bytes(&self) -> &'a [u8] {
        match *self {
            Value::Bytes(b) => b,
            _ => &[],
        }
    }
    /// Lossy UTF-8 view, matching how C++ treats `string` as raw bytes when
    /// the content is valid UTF-8 (all real model files are).
    pub fn as_str(&self) -> String {
        String::from_utf8_lossy(self.as_bytes()).into_owned()
    }
}

/// Iterates over `(field_number, value)` pairs of one message.
pub struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    pub fn new(buf: &'a [u8]) -> Self {
        Reader { buf, pos: 0 }
    }

    fn varint(&mut self) -> Result<u64, ProtoError> {
        let mut result = 0u64;
        let mut shift = 0;
        loop {
            let b = *self.buf.get(self.pos).ok_or(ProtoError::Truncated)?;
            self.pos += 1;
            if shift >= 64 {
                return Err(ProtoError::BadVarint);
            }
            // the 10th byte may only contribute the top bit of a u64
            if shift == 63 && b & 0x7e != 0 {
                return Err(ProtoError::BadVarint);
            }
            result |= ((b & 0x7f) as u64) << shift;
            if b & 0x80 == 0 {
                return Ok(result);
            }
            shift += 7;
        }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], ProtoError> {
        let end = self.pos.checked_add(n).ok_or(ProtoError::Truncated)?;
        let s = self.buf.get(self.pos..end).ok_or(ProtoError::Truncated)?;
        self.pos = end;
        Ok(s)
    }

    pub fn next_field(&mut self) -> Option<Result<(u32, Value<'a>), ProtoError>> {
        if self.pos >= self.buf.len() {
            return None;
        }
        Some(self.read_field())
    }

    fn read_field(&mut self) -> Result<(u32, Value<'a>), ProtoError> {
        let key = self.varint()?;
        let field = (key >> 3) as u32;
        let wt = (key & 7) as u8;
        let v = match wt {
            0 => Value::Varint(self.varint()?),
            1 => {
                let b = self.take(8)?;
                Value::Fixed64(u64::from_le_bytes(b.try_into().unwrap()))
            }
            2 => {
                let n = self.varint()? as usize;
                Value::Bytes(self.take(n)?)
            }
            5 => {
                let b = self.take(4)?;
                Value::Fixed32(u32::from_le_bytes(b.try_into().unwrap()))
            }
            // Groups (3/4) are not used by any of the ported formats.
            w => return Err(ProtoError::BadWireType(w)),
        };
        Ok((field, v))
    }
}

impl<'a> Iterator for Reader<'a> {
    type Item = Result<(u32, Value<'a>), ProtoError>;
    fn next(&mut self) -> Option<Self::Item> {
        self.next_field()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_basic_fields() {
        // field 1 varint 150, field 2 bytes "hi", field 3 fixed32 1.5f
        let mut buf = vec![0x08, 0x96, 0x01, 0x12, 0x02, b'h', b'i', 0x1d];
        buf.extend_from_slice(&1.5f32.to_le_bytes());
        let fields: Vec<_> = Reader::new(&buf).map(|r| r.unwrap()).collect();
        assert_eq!(fields[0].0, 1);
        assert_eq!(fields[0].1.as_u64(), 150);
        assert_eq!(fields[1].1.as_bytes(), b"hi");
        assert_eq!(fields[2].1.as_f32(), 1.5);
    }

    #[test]
    fn truncated_is_error() {
        let buf = [0x12, 0x05, b'a'];
        assert_eq!(Reader::new(&buf).next().unwrap().unwrap_err(), ProtoError::Truncated);
    }
}
