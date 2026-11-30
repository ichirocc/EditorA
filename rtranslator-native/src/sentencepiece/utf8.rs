//! `string_util::DecodeUTF8` / `IsValidDecodeUTF8` from sentencepiece util.cc.

pub const UNICODE_ERROR: u32 = 0xFFFD;

#[inline]
fn is_trail(b: u8) -> bool {
    (b as i8) < -0x40
}

#[inline]
fn is_valid_codepoint(c: u32) -> bool {
    c < 0xD800 || (0xE000..=0x10FFFF).contains(&c)
}

/// Returns `(codepoint, length)`. Invalid input yields `(0xFFFD, 1)`.
pub fn decode(s: &[u8]) -> (u32, usize) {
    let len = s.len();
    let b0 = s[0];
    if b0 < 0x80 {
        return (b0 as u32, 1);
    } else if len >= 2 && (b0 & 0xE0) == 0xC0 {
        let cp = (((b0 & 0x1F) as u32) << 6) | ((s[1] & 0x3F) as u32);
        if is_trail(s[1]) && cp >= 0x80 && is_valid_codepoint(cp) {
            return (cp, 2);
        }
    } else if len >= 3 && (b0 & 0xF0) == 0xE0 {
        let cp = (((b0 & 0x0F) as u32) << 12) | (((s[1] & 0x3F) as u32) << 6) | ((s[2] & 0x3F) as u32);
        if is_trail(s[1]) && is_trail(s[2]) && cp >= 0x800 && is_valid_codepoint(cp) {
            return (cp, 3);
        }
    } else if len >= 4 && (b0 & 0xF8) == 0xF0 {
        let cp = (((b0 & 0x07) as u32) << 18)
            | (((s[1] & 0x3F) as u32) << 12)
            | (((s[2] & 0x3F) as u32) << 6)
            | ((s[3] & 0x3F) as u32);
        if is_trail(s[1]) && is_trail(s[2]) && is_trail(s[3]) && cp >= 0x10000 && is_valid_codepoint(cp) {
            return (cp, 4);
        }
    }
    (UNICODE_ERROR, 1)
}

/// `(valid, length)`; a literal U+FFFD counts as valid.
pub fn is_valid_decode(s: &[u8]) -> (bool, usize) {
    let (c, l) = decode(s);
    (c != UNICODE_ERROR || l == 3, l)
}
