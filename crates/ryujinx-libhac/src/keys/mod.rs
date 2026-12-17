// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Switch key set: parsing `prod.keys` / `title.keys` and deriving the keys
//! needed to decrypt NCA content.
//!
//! Corresponds to C# `LibHac.Common.Keys.KeySet` and `ExternalKeyReader`.

mod key_set;

pub use key_set::{KEY_GENERATION_MAX, KeyAreaKind, KeySet};

/// Errors from key parsing and management.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum KeyError {
    /// A key file line had a value that is not valid hexadecimal.
    #[error("invalid hex value for key `{0}`")]
    InvalidHex(String),
    /// A known key had an unexpected byte length.
    #[error("key `{name}` has wrong length: expected {expected}, got {got}")]
    WrongLength {
        /// The key name.
        name: String,
        /// Expected byte length.
        expected: usize,
        /// Actual byte length.
        got: usize,
    },
}

/// Decodes a lowercase-hex string into bytes. Returns `None` if the length is
/// odd or any character is not a hex digit.
#[must_use]
pub(crate) fn decode_hex(s: &str) -> Option<Vec<u8>> {
    if s.len() % 2 != 0 {
        return None;
    }
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok())
        .collect()
}

/// Parses a key file (`name = hexvalue` lines) into `(lowercase_name, bytes)`
/// pairs. Blank lines and `#`/`;` comments are ignored.
///
/// # Errors
///
/// Returns [`KeyError::InvalidHex`] if a key's value is not valid hex.
pub(crate) fn parse_key_lines(text: &str) -> Result<Vec<(String, Vec<u8>)>, KeyError> {
    let mut out = Vec::new();
    for raw in text.lines() {
        // Strip comments.
        let line = raw.split(['#', ';']).next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let Some((name, value)) = line.split_once('=') else {
            continue;
        };
        let name = name.trim().to_ascii_lowercase();
        let value = value.trim();
        if name.is_empty() {
            continue;
        }
        let bytes = decode_hex(value).ok_or_else(|| KeyError::InvalidHex(name.clone()))?;
        out.push((name, bytes));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::{KeyError, decode_hex, parse_key_lines};

    #[test]
    fn decodes_hex() {
        assert_eq!(decode_hex("00ff10"), Some(vec![0x00, 0xff, 0x10]));
        assert_eq!(decode_hex("0"), None); // odd length
        assert_eq!(decode_hex("zz"), None); // bad digit
        assert_eq!(decode_hex(""), Some(vec![]));
    }

    #[test]
    fn parses_lines_with_comments_and_case() {
        let text = "\
            # a comment\n\
            Header_Key = 00112233\n\
            \n\
            master_key_00 = aabb  ; trailing comment\n\
            not a key line\n";
        let pairs = parse_key_lines(text).unwrap();
        assert_eq!(
            pairs,
            vec![
                ("header_key".to_string(), vec![0x00, 0x11, 0x22, 0x33]),
                ("master_key_00".to_string(), vec![0xaa, 0xbb]),
            ],
        );
    }

    #[test]
    fn rejects_bad_hex() {
        let err = parse_key_lines("key_x = nothex").unwrap_err();
        assert_eq!(err, KeyError::InvalidHex("key_x".to_string()));
    }
}
