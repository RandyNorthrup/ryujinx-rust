// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Bit-field extraction for the VIC config structs. Port of C#
//! `Ryujinx.Common.Utilities.BitfieldExtensions` (`Extract` / `ExtractSx`) as
//! used by the VIC `*Struct` types.
//!
//! The VIC config structs are 64-bit words with fields addressed by a *global*
//! bit offset across the struct. Each accessor reads from the word the field
//! lives in, and the shift within that word is `bit % 64` (C# masks shift counts
//! to the operand width, so `word >> 128` is `word >> 0`). These helpers take the
//! already-selected word and the global `bit`.

/// Extracts `len` bits at global `bit` from `word` as an unsigned value.
#[must_use]
pub const fn extract(word: u64, bit: u32, len: u32) -> u64 {
    let mask = (1u64 << len) - 1;
    (word >> (bit & 63)) & mask
}

/// Extracts a single bit at global `bit` from `word`.
#[must_use]
pub const fn extract_bit(word: u64, bit: u32) -> bool {
    (word >> (bit & 63)) & 1 != 0
}

/// Extracts `len` bits at global `bit` from `word` as a sign-extended value
/// (`len <= 32`).
///
/// # Panics
///
/// Never in practice: the masked `len`-bit field always fits in a `u32`.
#[must_use]
pub fn extract_sx(word: u64, bit: u32, len: u32) -> i32 {
    let mask = (1u64 << len) - 1;
    let value = u32::try_from((word >> (bit & 63)) & mask).expect("a <=32-bit field fits in u32");
    let shift = 32 - len;
    // Move the field's sign bit to bit 31, reinterpret as i32, arithmetic-shift back.
    i32::from_ne_bytes((value << shift).to_ne_bytes()) >> shift
}

#[cfg(test)]
mod tests {
    use super::{extract, extract_bit, extract_sx};

    #[test]
    fn extract_uses_bit_modulo_64() {
        // A field at global bit 138 reads from its word at shift 138 % 64 = 10.
        let word = 0x3ff << 10;
        assert_eq!(extract(word, 138, 10), 0x3ff);
        // Bits above the field are masked off.
        assert_eq!(extract(0xffff_ffff_ffff_ffff, 0, 4), 0xf);
    }

    #[test]
    fn extract_bit_reads_high_bits() {
        // C# `_word1.Extract(127)` is bit 127 % 64 = 63.
        assert!(extract_bit(1 << 63, 127));
        assert!(!extract_bit(0, 127));
    }

    #[test]
    fn extract_sx_sign_extends() {
        // A 20-bit field holding -5 (two's complement) at bit 0.
        let neg5 = (-5i32) & 0xf_ffff;
        assert_eq!(extract_sx(u64::try_from(neg5).unwrap(), 0, 20), -5);
        // A positive value at a non-zero offset (bit 20).
        assert_eq!(extract_sx(123u64 << 20, 20, 20), 123);
    }
}
