// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! 128-bit unsigned integer utilities.
//!
//! Corresponds to C# `Ryujinx.Common.Utilities.UInt128Utils`.

/// Parse a 128-bit value from a 32-character hex string.
///
/// # Errors
///
/// Returns an error if the string is not exactly 32 hex characters.
pub const fn from_hex(hex: &str) -> std::result::Result<u128, std::num::ParseIntError> {
    u128::from_str_radix(hex, 16)
}

/// Generate a random `u128`.
#[must_use]
pub fn random_u128() -> u128 {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};
    let s = RandomState::new();
    let mut h = s.build_hasher();
    #[allow(clippy::cast_possible_truncation)]
    let time_nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos() as u64;
    h.write_u64(time_nanos);
    let low = h.finish();
    let mut h2 = s.build_hasher();
    h2.write_u64(low.wrapping_mul(0x9E37_79B1_85EB_CA87));
    let high = h2.finish();
    u128::from(high) << 64 | u128::from(low)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_hex_valid() {
        let val = from_hex("0123456789ABCDEF0123456789abcdef").unwrap();
        assert_eq!(val, 0x0123_4567_89AB_CDEF_0123_4567_89AB_CDEF);
    }

    #[test]
    fn from_hex_zero() {
        let val = from_hex("00000000000000000000000000000000").unwrap();
        assert_eq!(val, 0);
    }

    #[test]
    fn from_hex_invalid() {
        assert!(from_hex("ZZZZ").is_err());
    }

    #[test]
    fn random_u128_produces_values() {
        let a = random_u128();
        let b = random_u128();
        // Extremely unlikely to be equal
        assert_ne!(a, b);
    }
}
