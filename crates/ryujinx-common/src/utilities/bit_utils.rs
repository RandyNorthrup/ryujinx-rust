// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Bit manipulation utilities.
//!
//! Alignment, rounding, reversal, and bitfield packing operations.
//! Corresponds to C# `Ryujinx.Common.BitUtils`.

/// Align `value` up to the next multiple of `size`.
///
/// `size` **must** be a power of two.
#[inline]
#[must_use]
pub const fn align_up(value: usize, size: usize) -> usize {
    (value + (size - 1)) & !(size - 1)
}

/// Align `value` down to the previous multiple of `size`.
///
/// `size` **must** be a power of two.
#[inline]
#[must_use]
pub const fn align_down(value: usize, size: usize) -> usize {
    value & !(size - 1)
}

/// Align `value` up (u64 variant).
///
/// `size` **must** be a power of two.
#[inline]
#[must_use]
pub const fn align_up_u64(value: u64, size: u64) -> u64 {
    (value + (size - 1)) & !(size - 1)
}

/// Align `value` down (u64 variant).
///
/// `size` **must** be a power of two.
#[inline]
#[must_use]
pub const fn align_down_u64(value: u64, size: u64) -> u64 {
    value & !(size - 1)
}

/// Integer division rounding up.
#[inline]
#[must_use]
pub const fn div_round_up(value: usize, divisor: usize) -> usize {
    value.div_ceil(divisor)
}

/// Integer division rounding up (u64 variant).
#[inline]
#[must_use]
pub const fn div_round_up_u64(value: u64, divisor: u64) -> u64 {
    value.div_ceil(divisor)
}

/// Align `value` up to the next multiple of `size` (`i32` variant).
///
/// `size` **must** be a power of two.
#[inline]
#[must_use]
pub const fn align_up_i32(value: i32, size: i32) -> i32 {
    (value + (size - 1)) & !(size - 1)
}

/// Align `value` down to the previous multiple of `size` (`i32` variant).
///
/// `size` **must** be a power of two.
#[inline]
#[must_use]
pub const fn align_down_i32(value: i32, size: i32) -> i32 {
    value & !(size - 1)
}

/// Integer division rounding up (`i32` variant).
#[inline]
#[must_use]
pub const fn div_round_up_i32(value: i32, divisor: i32) -> i32 {
    (value + divisor - 1) / divisor
}

/// Round down to the nearest power of two.
///
/// Returns 0 if `value` is 0.
#[inline]
#[must_use]
pub const fn pow2_round_down(value: u32) -> u32 {
    if value == 0 {
        return 0;
    }
    1 << value.ilog2()
}

/// Round up to the nearest power of two.
///
/// Returns 0 if `value` is 0. For `value == 1`, returns 1.
#[inline]
#[must_use]
pub const fn pow2_round_up(value: u32) -> u32 {
    if value == 0 {
        return 0;
    }
    #[allow(clippy::cast_possible_truncation)]
    {
        (value as u64).next_power_of_two() as u32
    }
}

/// Reverse all 64 bits of `value`.
#[inline]
#[must_use]
pub const fn reverse_bits_64(value: u64) -> u64 {
    value.reverse_bits()
}

/// Pack an array of values into a single `u64` using the given bit field widths.
///
/// `values` and `bit_fields` must have the same length.
/// The first element occupies the most significant bits.
#[must_use]
pub fn pack_bit_fields(values: &[u32], bit_fields: &[u8]) -> u64 {
    debug_assert_eq!(values.len(), bit_fields.len());
    let mut result: u64 = u64::from(values[0]);
    for i in 1..values.len() {
        result <<= bit_fields[i];
        result += u64::from(values[i]);
    }
    result
}

/// Unpack bit fields from a packed `u64`.
///
/// Returns a `Vec<u32>` with the same length as `bit_fields`.
#[must_use]
pub fn unpack_bit_fields(packed: u64, bit_fields: &[u8]) -> Vec<u32> {
    let fields = bit_fields.len();
    let mut result = vec![0u32; fields];
    let mut cur_pos: u32 = 0;
    for f in (0..fields).rev() {
        let last_end = cur_pos;
        cur_pos += u32::from(bit_fields[f]);
        let left_shift = 64 - cur_pos;
        #[allow(clippy::cast_possible_truncation)]
        {
            result[f] = ((packed << left_shift) >> (left_shift + last_end)) as u32;
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn align_up_basic() {
        assert_eq!(align_up(0, 4), 0);
        assert_eq!(align_up(1, 4), 4);
        assert_eq!(align_up(4, 4), 4);
        assert_eq!(align_up(5, 4), 8);
        assert_eq!(align_up(7, 8), 8);
    }

    #[test]
    fn align_down_basic() {
        assert_eq!(align_down(0, 4), 0);
        assert_eq!(align_down(3, 4), 0);
        assert_eq!(align_down(4, 4), 4);
        assert_eq!(align_down(7, 4), 4);
    }

    #[test]
    fn div_round_up_basic() {
        assert_eq!(div_round_up(0, 3), 0);
        assert_eq!(div_round_up(1, 3), 1);
        assert_eq!(div_round_up(3, 3), 1);
        assert_eq!(div_round_up(4, 3), 2);
        assert_eq!(div_round_up(10, 3), 4);
    }

    #[test]
    fn pow2_round_down_cases() {
        assert_eq!(pow2_round_down(0), 0);
        assert_eq!(pow2_round_down(1), 1);
        assert_eq!(pow2_round_down(3), 2);
        assert_eq!(pow2_round_down(4), 4);
        assert_eq!(pow2_round_down(5), 4);
        assert_eq!(pow2_round_down(8), 8);
    }

    #[test]
    fn pow2_round_up_cases() {
        assert_eq!(pow2_round_up(0), 0);
        assert_eq!(pow2_round_up(1), 1);
        assert_eq!(pow2_round_up(2), 2);
        assert_eq!(pow2_round_up(3), 4);
        assert_eq!(pow2_round_up(5), 8);
        assert_eq!(pow2_round_up(16), 16);
    }

    #[test]
    fn reverse_bits() {
        assert_eq!(reverse_bits_64(0), 0);
        assert_eq!(reverse_bits_64(1), 1 << 63);
        assert_eq!(reverse_bits_64(u64::MAX), u64::MAX);
    }

    #[test]
    fn pack_unpack_round_trip() {
        let values = [3u32, 7, 15];
        let fields = [2u8, 3, 4];
        let packed = pack_bit_fields(&values, &fields);
        let unpacked = unpack_bit_fields(packed, &fields);
        assert_eq!(unpacked, values);
    }

    #[test]
    fn pack_single_value() {
        let values = [42u32];
        let fields = [8u8];
        let packed = pack_bit_fields(&values, &fields);
        assert_eq!(packed, 42);
    }

    #[test]
    fn align_up_u64_basic() {
        assert_eq!(align_up_u64(0, 4096), 0);
        assert_eq!(align_up_u64(1, 4096), 4096);
        assert_eq!(align_up_u64(4096, 4096), 4096);
        assert_eq!(align_up_u64(4097, 4096), 8192);
    }

    #[test]
    fn align_down_u64_basic() {
        assert_eq!(align_down_u64(0, 4096), 0);
        assert_eq!(align_down_u64(4095, 4096), 0);
        assert_eq!(align_down_u64(4096, 4096), 4096);
        assert_eq!(align_down_u64(8191, 4096), 4096);
    }

    #[test]
    fn div_round_up_u64_basic() {
        assert_eq!(div_round_up_u64(0, 3), 0);
        assert_eq!(div_round_up_u64(1, 3), 1);
        assert_eq!(div_round_up_u64(3, 3), 1);
        assert_eq!(div_round_up_u64(4, 3), 2);
        assert_eq!(div_round_up_u64(u64::MAX, u64::MAX), 1);
    }

    #[test]
    fn pow2_round_up_large() {
        assert_eq!(pow2_round_up(0x4000_0000), 0x4000_0000);
        assert_eq!(pow2_round_up(0x4000_0001), 0x8000_0000);
    }

    #[test]
    fn pow2_round_down_large() {
        assert_eq!(pow2_round_down(u32::MAX), 0x8000_0000);
    }

    #[test]
    fn pack_unpack_two_values() {
        let values = [0xFFu32, 0xAA];
        let fields = [8u8, 8];
        let packed = pack_bit_fields(&values, &fields);
        let unpacked = unpack_bit_fields(packed, &fields);
        assert_eq!(unpacked, values);
    }
}
