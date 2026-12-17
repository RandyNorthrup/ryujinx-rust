// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! 128-bit hash value and computation utilities.
//!
//! Wraps the xxHash3 128-bit algorithm from the `xxhash-rust` crate,
//! providing an API compatible with the C# `Hash128` struct.

/// 128-bit hash value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Hash128 {
    /// Lower 64 bits of the hash.
    pub low: u64,
    /// Upper 64 bits of the hash.
    pub high: u64,
}

impl Hash128 {
    /// Create a new `Hash128` from low and high 64-bit parts.
    #[must_use]
    pub const fn new(low: u64, high: u64) -> Self {
        Self { low, high }
    }

    /// Compute the XXH3 128-bit hash of the given input bytes.
    #[must_use]
    pub fn compute(input: &[u8]) -> Self {
        let h = xxhash_rust::xxh3::xxh3_128(input);
        Self {
            low: (h & 0xFFFF_FFFF_FFFF_FFFF) as u64,
            high: (h >> 64) as u64,
        }
    }
}

impl std::fmt::Display for Hash128 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:016x}{:016x}", self.high, self.low)
    }
}

impl std::fmt::LowerHex for Hash128 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:016x}{:016x}", self.high, self.low)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_input_produces_deterministic_hash() {
        let a = Hash128::compute(b"");
        let b = Hash128::compute(b"");
        assert_eq!(a, b);
    }

    #[test]
    fn different_inputs_produce_different_hashes() {
        let a = Hash128::compute(b"hello");
        let b = Hash128::compute(b"world");
        assert_ne!(a, b);
    }

    #[test]
    fn display_format_is_32_hex_chars() {
        let h = Hash128::new(0x0123_4567_89AB_CDEF, 0xFEDC_BA98_7654_3210);
        let s = format!("{h}");
        assert_eq!(s.len(), 32);
        assert_eq!(s, "fedcba98765432100123456789abcdef");
    }

    #[test]
    fn default_is_zero() {
        let h = Hash128::default();
        assert_eq!(h.low, 0);
        assert_eq!(h.high, 0);
    }

    #[test]
    fn compute_known_input() {
        // Just verify it does not panic and returns a non-zero value.
        let h = Hash128::compute(b"Ryujinx");
        assert!(h.low != 0 || h.high != 0);
    }
}
