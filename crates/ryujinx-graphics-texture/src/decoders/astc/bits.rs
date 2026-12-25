// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Bit-replication helpers used by the ASTC decoder.
//!
//! Faithful port of `Ryujinx.Graphics.Texture.Astc.Bits`. Tables are evaluated
//! at compile time via `const fn`.

/// Replicate the low `number_bits` of `value` up to `to_bit` bits, matching the
/// bit-replication defined in the ASTC specification (section C.2.x).
///
/// Direct port of `Bits.Replicate`.
pub const fn replicate(value: i32, number_bits_in: i32, to_bit: i32) -> i32 {
    if number_bits_in == 0 {
        return 0;
    }

    if to_bit == 0 {
        return 0;
    }

    let mut number_bits = number_bits_in;

    let temp_value = value & ((1 << number_bits) - 1);
    let mut ret_value = temp_value;
    let mut res_length = number_bits;

    while res_length < to_bit {
        let mut comp = 0;

        if number_bits > to_bit - res_length {
            let new_shift = to_bit - res_length;
            comp = number_bits - new_shift;
            number_bits = new_shift;
        }

        ret_value <<= number_bits;
        ret_value |= temp_value >> comp;
        res_length += number_bits;
    }

    ret_value
}

#[cfg(test)]
const fn build_replicate_8_16() -> [u16; 0x200] {
    let mut table = [0u16; 0x200];
    let mut i = 0;
    while i < 0x200 {
        table[i] = replicate(i as i32, 8, 16) as u16;
        i += 1;
    }
    table
}

/// Precomputed `Replicate(i, 8, 16)` for all 9-bit indices, matching the C#
/// `Replicate8_16Table` (retained for exhaustive bit-exactness verification in
/// unit tests; the hot decoder path folds 8->16 replication into exact 16-bit
/// interpolation math).
#[cfg(test)]
pub const REPLICATE_8_16: [u16; 0x200] = build_replicate_8_16();

/// `Replicate(value, 1, 7)` — used for the low-bit expansion when unquantizing
/// texel weights.
pub const fn replicate_1_7(value: i32) -> i32 {
    replicate(value, 1, 7)
}

/// Transfers a bit as described in ASTC spec section C.2.14.
///
/// Direct port of `Bits.BitTransferSigned`.
#[inline(always)]
pub fn bit_transfer_signed(a_in: i32, b_in: i32) -> (i32, i32) {
    let mut b = b_in >> 1;
    b |= a_in & 0x80;

    let mut a = a_in >> 1;
    a &= 0x3F;

    if (a & 0x20) != 0 {
        a -= 0x40;
    }

    (a, b)
}
