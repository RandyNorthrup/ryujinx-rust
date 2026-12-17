// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Helper functions for decoding ARM instruction immediates and bit masks.

use super::bit_utils;

/// Result of decoding an ARM64 logical immediate bitmask.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BitMask {
    /// The rotated bitmask pattern.
    pub wmask: i64,
    /// The "transfer" mask.
    pub tmask: i64,
    /// The `immS` field value (masked to element size).
    pub pos: u32,
    /// The `immR` field value (masked to element size).
    pub shift: u32,
}

/// Decoder helper with precomputed lookup tables.
pub struct DecoderHelper {
    imm8_to_fp32: [u32; 256],
    imm8_to_fp64: [u64; 256],
}

impl DecoderHelper {
    /// Build the helper with precomputed FP immediate tables.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn new() -> Self {
        let mut imm8_to_fp32 = [0u32; 256];
        let mut imm8_to_fp64 = [0u64; 256];

        for idx in 0..256 {
            imm8_to_fp32[idx] = expand_imm8_to_fp32(idx as u32);
            imm8_to_fp64[idx] = expand_imm8_to_fp64(idx as u64);
        }

        Self {
            imm8_to_fp32,
            imm8_to_fp64,
        }
    }

    /// Look up the 32-bit float encoding for an 8-bit immediate.
    #[must_use]
    pub const fn imm8_to_fp32(&self, imm8: u8) -> u32 {
        self.imm8_to_fp32[imm8 as usize]
    }

    /// Look up the 64-bit double encoding for an 8-bit immediate.
    #[must_use]
    pub const fn imm8_to_fp64(&self, imm8: u8) -> u64 {
        self.imm8_to_fp64[imm8 as usize]
    }
}

impl Default for DecoderHelper {
    fn default() -> Self {
        Self::new()
    }
}

/// Decode an ARM64 logical immediate bitmask from an instruction word.
///
/// Returns `None` for undefined encodings.
#[must_use]
pub const fn decode_bit_mask(op_code: u32, immediate: bool) -> Option<BitMask> {
    let imm_s = (op_code >> 10) & 0x3F;
    let imm_r = (op_code >> 16) & 0x3F;
    let n = (op_code >> 22) & 1;
    let sf = (op_code >> 31) & 1;

    let length = bit_utils::highest_bit_set((!imm_s & 0x3F) | (n << 6));

    if length < 1 || (sf == 0 && n != 0) {
        return None;
    }

    let size = 1u32 << length;
    let levels = size - 1;

    let s = imm_s & levels;
    let r = imm_r & levels;

    if immediate && s == levels {
        return None;
    }

    let mut wmask = bit_utils::fill_with_ones(s + 1);
    let tmask = bit_utils::fill_with_ones(((s.wrapping_sub(r)) & levels) + 1);

    if r > 0 {
        #[allow(clippy::cast_possible_wrap, clippy::cast_sign_loss)]
        {
            wmask = bit_utils::rotate_right(wmask as u64, r, size) as i64;
        }
        wmask &= bit_utils::fill_with_ones(size);
    }

    Some(BitMask {
        wmask: bit_utils::replicate(wmask, size),
        tmask: bit_utils::replicate(tmask, size),
        pos: imm_s,
        shift: imm_r,
    })
}

/// Decode a 24-bit signed immediate, scaled by 4.
#[must_use]
pub const fn decode_imm24_2(op_code: i32) -> i64 {
    ((op_code as i64) << 40) >> 38
}

/// Decode a 26-bit signed immediate, scaled by 4 (used by B/BL).
#[must_use]
pub const fn decode_imm26_2(op_code: i32) -> i64 {
    ((op_code as i64) << 38) >> 36
}

/// Decode a 19-bit signed immediate, scaled by 4 (used by B.cond, CBZ/CBNZ).
#[must_use]
pub const fn decode_imm_s19_2(op_code: i32) -> i64 {
    (((op_code as i64) << 40) >> 43) & !3
}

/// Decode a 14-bit signed immediate, scaled by 4 (used by TBZ/TBNZ).
#[must_use]
pub const fn decode_imm_s14_2(op_code: i32) -> i64 {
    (((op_code as i64) << 45) >> 48) & !3
}

/// Check if vector arguments are invalid for the given Q flag.
///
/// When `q` is true, none of the register indices may be odd.
#[must_use]
pub fn vector_arguments_invalid(q: bool, args: &[i32]) -> bool {
    if q {
        for &arg in args {
            if (arg & 1) == 1 {
                return true;
            }
        }
    }
    false
}

// abcdefgh -> aBbbbbbc defgh000 00000000 00000000 (B = ~b)
pub const fn expand_imm8_to_fp32(imm: u32) -> u32 {
    #[inline]
    const fn move_bit(bits: u32, from: u32, to: u32) -> u32 {
        ((bits >> from) & 1) << to
    }

    move_bit(imm, 7, 31)
        | move_bit(!imm, 6, 30)
        | move_bit(imm, 6, 29)
        | move_bit(imm, 6, 28)
        | move_bit(imm, 6, 27)
        | move_bit(imm, 6, 26)
        | move_bit(imm, 6, 25)
        | move_bit(imm, 5, 24)
        | move_bit(imm, 4, 23)
        | move_bit(imm, 3, 22)
        | move_bit(imm, 2, 21)
        | move_bit(imm, 1, 20)
        | move_bit(imm, 0, 19)
}

// abcdefgh -> aBbbbbbb bbcdefgh 0..0 (B = ~b)
pub const fn expand_imm8_to_fp64(imm: u64) -> u64 {
    #[inline]
    const fn move_bit(bits: u64, from: u32, to: u32) -> u64 {
        ((bits >> from) & 1) << to
    }

    move_bit(imm, 7, 63)
        | move_bit(!imm, 6, 62)
        | move_bit(imm, 6, 61)
        | move_bit(imm, 6, 60)
        | move_bit(imm, 6, 59)
        | move_bit(imm, 6, 58)
        | move_bit(imm, 6, 57)
        | move_bit(imm, 6, 56)
        | move_bit(imm, 6, 55)
        | move_bit(imm, 6, 54)
        | move_bit(imm, 5, 53)
        | move_bit(imm, 4, 52)
        | move_bit(imm, 3, 51)
        | move_bit(imm, 2, 50)
        | move_bit(imm, 1, 49)
        | move_bit(imm, 0, 48)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp32_table_known_values() {
        let helper = DecoderHelper::new();
        // imm8 = 0x70 = 0b0111_0000 -> +1.0f32 = 0x3F800000
        assert_eq!(helper.imm8_to_fp32(0x70), 0x3F80_0000);
    }

    #[test]
    fn fp64_table_known_values() {
        let helper = DecoderHelper::new();
        // imm8 = 0x70 = 0b0111_0000 -> +1.0f64 = 0x3FF0_0000_0000_0000
        assert_eq!(helper.imm8_to_fp64(0x70), 0x3FF0_0000_0000_0000);
    }

    #[test]
    fn decode_imm26_round_trip() {
        // B instruction: opcode bits [25:0] = offset, shifted left by 2
        // Encode +8 (2 instructions forward): imm26 = 2
        let op_code: i32 = 0b000101_00_0000_0000_0000_0000_0000_0010_u32 as i32;
        assert_eq!(decode_imm26_2(op_code), 8);
    }

    #[test]
    fn decode_imm26_negative() {
        // B instruction with negative offset: imm26 = -2 (sign extended, 26-bit)
        let op_code: i32 = 0b000101_11_1111_1111_1111_1111_1111_1110_u32 as i32;
        assert_eq!(decode_imm26_2(op_code), -8);
    }

    #[test]
    fn bitmask_all_ones_32bit() {
        // Encode immN=0, immS=0b011111 (31), immR=0, sf=0
        // This should be undefined for immediate (s == levels)
        let op_code: u32 = 0b011111 << 10;
        assert!(decode_bit_mask(op_code, true).is_none());
    }

    #[test]
    fn bitmask_valid_pattern() {
        // Encode: sf=1, N=1, immR=0, immS=0 -> wmask = 0x1, tmask = 0x1
        let op_code: u32 = (1 << 31) | (1 << 22);
        let bm = decode_bit_mask(op_code, true).unwrap();
        // immS=0 => s=0, r=0, size=64, wmask = fill(1) = 1, replicated = 1
        assert_eq!(bm.wmask, 1);
    }

    #[test]
    fn vector_args_invalid_check() {
        assert!(!vector_arguments_invalid(false, &[1, 3, 5]));
        assert!(vector_arguments_invalid(true, &[0, 1]));
        assert!(!vector_arguments_invalid(true, &[0, 2, 4]));
    }
}
