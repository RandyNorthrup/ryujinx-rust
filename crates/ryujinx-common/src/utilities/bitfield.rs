// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Bitfield extraction and insertion helpers.
//!
//! Corresponds to C# `Ryujinx.Common.Utilities.BitfieldExtensions`.

/// Extract a single bit at position `lsb` from `value`.
#[inline]
#[must_use]
pub const fn extract_bit_u32(value: u32, lsb: u32) -> bool {
    let lsb = lsb & 31;
    ((value >> lsb) & 1) != 0
}

/// Extract a single bit at position `lsb` from `value`.
#[inline]
#[must_use]
pub const fn extract_bit_u64(value: u64, lsb: u32) -> bool {
    let lsb = lsb & 63;
    ((value >> lsb) & 1) != 0
}

/// Extract `length` bits starting at bit `lsb` (unsigned).
#[inline]
#[must_use]
pub const fn extract_u32(value: u32, lsb: u32, length: u32) -> u32 {
    let lsb = lsb & 31;
    (value >> lsb) & (u32::MAX >> (32 - length))
}

/// Extract `length` bits starting at bit `lsb` (unsigned, 64-bit).
#[inline]
#[must_use]
pub const fn extract_u64(value: u64, lsb: u32, length: u32) -> u64 {
    let lsb = lsb & 63;
    (value >> lsb) & (u64::MAX >> (64 - length))
}

/// Extract `length` bits starting at bit `lsb` with sign extension.
#[inline]
#[must_use]
pub const fn extract_signed_i32(value: i32, lsb: u32, length: u32) -> i32 {
    let shift = lsb & 31;
    (value << (32 - (shift + length))) >> (32 - length)
}

/// Extract `length` bits starting at bit `lsb` with sign extension (64-bit).
#[inline]
#[must_use]
pub const fn extract_signed_i64(value: i64, lsb: u32, length: u32) -> i64 {
    let shift = lsb & 63;
    (value << (64 - (shift + length))) >> (64 - length)
}

/// Insert a single bit at position `lsb`.
#[inline]
#[must_use]
pub const fn insert_bit_u32(value: u32, lsb: u32, to_insert: bool) -> u32 {
    let lsb = lsb & 31;
    let mask = 1u32 << lsb;
    if to_insert {
        value | mask
    } else {
        value & !mask
    }
}

/// Insert `length` bits at position `lsb`.
#[inline]
#[must_use]
pub const fn insert_u32(value: u32, lsb: u32, length: u32, to_insert: u32) -> u32 {
    let lsb = lsb & 31;
    let mask = (u32::MAX >> (32 - length)) << lsb;
    (value & !mask) | ((to_insert << lsb) & mask)
}

/// Insert `length` bits at position `lsb` (64-bit).
#[inline]
#[must_use]
pub const fn insert_u64(value: u64, lsb: u32, length: u32, to_insert: u64) -> u64 {
    let lsb = lsb & 63;
    let mask = (u64::MAX >> (64 - length)) << lsb;
    (value & !mask) | ((to_insert << lsb) & mask)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_single_bit() {
        assert!(extract_bit_u32(0b1010, 1));
        assert!(!extract_bit_u32(0b1010, 0));
        assert!(extract_bit_u32(0b1010, 3));
    }

    #[test]
    fn extract_field() {
        // 0b11010110 -> extract bits [2..5) = 0b101 = 5
        assert_eq!(extract_u32(0b1101_0110, 2, 3), 0b101);
    }

    #[test]
    fn extract_signed() {
        // Extract 4-bit signed field: 0b1111 sign-extended = -1
        let value: i32 = 0b1111 << 4;
        assert_eq!(extract_signed_i32(value, 4, 4), -1);
    }

    #[test]
    fn insert_bit() {
        assert_eq!(insert_bit_u32(0, 3, true), 0b1000);
        assert_eq!(insert_bit_u32(0b1111, 2, false), 0b1011);
    }

    #[test]
    fn insert_field() {
        // Insert 0b101 at bits [2..5) into zero
        assert_eq!(insert_u32(0, 2, 3, 0b101), 0b10100);
        // Insert into existing value, overwriting
        assert_eq!(insert_u32(0xFF, 2, 3, 0b010), 0b1110_1011);
    }

    #[test]
    fn extract_insert_round_trip() {
        let original: u32 = 0xDEAD_BEEF;
        let field = extract_u32(original, 8, 8);
        let cleared = insert_u32(original, 8, 8, 0);
        let restored = insert_u32(cleared, 8, 8, field);
        assert_eq!(restored, original);
    }

    // --- u64 variants ---

    #[test]
    fn extract_bit_u64_cases() {
        assert!(extract_bit_u64(1, 0));
        assert!(!extract_bit_u64(1, 1));
        assert!(extract_bit_u64(1u64 << 63, 63));
        assert!(!extract_bit_u64(0, 32));
    }

    #[test]
    fn extract_u64_basic() {
        let val: u64 = 0xDEAD_BEEF_CAFE_BABE;
        let byte = extract_u64(val, 8, 8);
        assert_eq!(byte, (val >> 8) & 0xFF);
    }

    #[test]
    fn extract_signed_i64_basic() {
        // 4-bit signed field at bit 0: 0b1111 sign-extended = -1
        let val: i64 = 0b1111;
        assert_eq!(extract_signed_i64(val, 0, 4), -1);
    }

    #[test]
    fn extract_signed_i64_positive() {
        let val: i64 = 0b0101;
        assert_eq!(extract_signed_i64(val, 0, 4), 5);
    }

    #[test]
    fn insert_u64_basic() {
        let result = insert_u64(0u64, 32, 16, 0xABCD);
        assert_eq!((result >> 32) & 0xFFFF, 0xABCD);
    }

    #[test]
    fn extract_insert_u64_round_trip() {
        let original: u64 = 0xDEAD_BEEF_CAFE_BABE;
        let field = extract_u64(original, 16, 16);
        let cleared = insert_u64(original, 16, 16, 0);
        let restored = insert_u64(cleared, 16, 16, field);
        assert_eq!(restored, original);
    }

    #[test]
    fn boundary_bit_0_and_31() {
        assert!(extract_bit_u32(1, 0));
        assert!(extract_bit_u32(1u32 << 31, 31));
        assert!(!extract_bit_u32(u32::MAX - 1, 0));
    }
}
