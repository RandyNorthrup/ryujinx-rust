// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Bit manipulation utilities for instruction decoding.

/// Fill the lowest `bits` positions with ones, returning a 64-bit mask.
///
/// `fill_with_ones(64)` returns `u64::MAX` (all ones).
#[must_use]
pub const fn fill_with_ones(bits: u32) -> i64 {
    if bits >= 64 {
        -1_i64
    } else if bits == 0 {
        0
    } else {
        // Use wrapping arithmetic to avoid overflow when bits == 63.
        // 1u64 << 63 = 0x8000_0000_0000_0000, minus 1 = 0x7FFF_FFFF_FFFF_FFFF.
        ((1u64 << bits).wrapping_sub(1)) as i64
    }
}

/// Return the position of the highest set bit (0-indexed from LSB).
///
/// Returns -1 if `value` is 0.
#[must_use]
#[allow(clippy::cast_possible_wrap)]
pub const fn highest_bit_set(value: u32) -> i32 {
    if value == 0 {
        -1
    } else {
        31 - value.leading_zeros() as i32
    }
}

/// Replicate a pattern of `size` bits across a 64-bit value.
#[must_use]
pub const fn replicate(bits: i64, size: u32) -> i64 {
    if size == 0 {
        return 0;
    }
    let mut output: i64 = 0;
    let mut bit: u32 = 0;
    while bit < 64 {
        output |= bits << bit;
        bit += size;
    }
    output
}

/// Rotate `bits` right by `shift` positions within a field of `size` bits.
#[must_use]
pub const fn rotate_right(bits: u64, shift: u32, size: u32) -> u64 {
    if size == 0 {
        return 0;
    }
    let shift = shift % size;
    let mask = if size >= 64 {
        u64::MAX
    } else {
        (1u64 << size) - 1
    };
    if shift == 0 {
        bits & mask
    } else {
        ((bits >> shift) | (bits << (size - shift))) & mask
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fill_with_ones_basic() {
        assert_eq!(fill_with_ones(0), 0);
        assert_eq!(fill_with_ones(1), 1);
        assert_eq!(fill_with_ones(8), 0xFF);
        assert_eq!(fill_with_ones(32), 0xFFFF_FFFF);
        assert_eq!(fill_with_ones(64), -1);
    }

    #[test]
    fn highest_bit_set_basic() {
        assert_eq!(highest_bit_set(0), -1);
        assert_eq!(highest_bit_set(1), 0);
        assert_eq!(highest_bit_set(0x80), 7);
        assert_eq!(highest_bit_set(0xFFFF_FFFF), 31);
    }

    #[test]
    fn replicate_basic() {
        // Replicate 0b1 (1-bit pattern) across 64 bits = all ones
        assert_eq!(replicate(1, 1), -1_i64);
        // Replicate 0b01 (2-bit) = 0x5555...
        assert_eq!(replicate(1, 2), 0x5555_5555_5555_5555_u64 as i64);
    }

    #[test]
    fn rotate_right_basic() {
        assert_eq!(rotate_right(0b1000, 1, 4), 0b0100);
        assert_eq!(rotate_right(0b0001, 1, 4), 0b1000);
    }
}
