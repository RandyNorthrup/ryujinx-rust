// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Bounded-integer-sequence encoding and LUT-accelerated dequantization for ASTC.
//!
//! Faithful port of `Ryujinx.Graphics.Texture.Astc.IntegerEncoded`. All encoding
//! classification tables, colour-range lookup tables, weight unquantization
//! LUTs, and colour dequantization LUTs are evaluated at compile time via
//! `const fn`.

use super::DecodeError;
use super::bits::{replicate, replicate_1_7};
use super::bitstream::BitStream128;

/// The three integer-sequence encodings from ASTC spec C.2.12.
#[derive(Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum Encoding {
    #[default]
    JustBits = 0,
    Quint = 1,
    Trit = 2,
}

/// Encoding descriptor for a bounded integer sequence (`Encoding` + bit width).
#[derive(Clone, Copy, Default)]
pub struct IntegerEncoded {
    encoding: Encoding,
    /// Number of raw bits per value (`NumberBits`).
    pub number_bits: u8,
}

impl IntegerEncoded {
    const fn new(encoding: Encoding, num_bits: i32) -> Self {
        Self {
            encoding,
            number_bits: num_bits as u8,
        }
    }

    /// True when `self` shares both encoding kind and bit width with `other`.
    /// Direct port of `IntegerEncoded.MatchesEncoding`.
    #[cfg(test)]
    pub const fn matches_encoding(&self, other: IntegerEncoded) -> bool {
        (self.encoding as u8) == (other.encoding as u8) && self.number_bits == other.number_bits
    }

    /// The encoding kind. Direct port of `IntegerEncoded.GetEncoding`.
    pub const fn get_encoding(&self) -> Encoding {
        self.encoding
    }

    /// Total packed bit length for `number_vals` values under this encoding.
    /// Direct port of `IntegerEncoded.GetBitLength`.
    pub const fn get_bit_length(&self, number_vals: i32) -> i32 {
        let mut total_bits = (self.number_bits as i32) * number_vals;

        match self.get_encoding() {
            Encoding::Trit => total_bits += (number_vals * 8 + 4) / 5,
            Encoding::Quint => total_bits += (number_vals * 7 + 2) / 3,
            Encoding::JustBits => {}
        }

        total_bits
    }

    /// Look up the encoding parameters for the given `max_val` (`0..=255`).
    /// Direct port of `IntegerEncoded.CreateEncoding`.
    pub const fn create_encoding(max_val: i32) -> Self {
        let (encoding, num_bits) = ENCODINGS[max_val as usize];
        Self::new(encoding, num_bits as i32)
    }
}

/// O(1) lookup of the smallest canonical colour range that fits `number_values`
/// (even, in `2..=32`) within `number_bits_for_color_data` bits.
///
/// Bit-identical to the linear scan in `AstcDecoder.DecodeColorValues` across
/// all possible `(number_values, number_bits_for_color_data)` inputs.
#[inline(always)]
pub fn lookup_color_range(number_values: i32, number_bits_for_color_data: i32) -> i32 {
    if number_bits_for_color_data <= 0 {
        return 0;
    }
    let idx = (number_values as usize >> 1).saturating_sub(1);
    if number_bits_for_color_data < 128 && idx < 16 {
        i32::from(COLOR_RANGE_LUT[idx][number_bits_for_color_data as usize])
    } else {
        i32::from(compute_color_range_const(
            number_values,
            number_bits_for_color_data,
        ))
    }
}

/// Decode and dequantize `number_values` colour endpoint integers (`<= 32`)
/// directly from `bit_stream` into `output_values` using compile-time LUTs.
///
/// Matches the exact decoding, dequantization, and overflow/invalid-encoding
/// error semantics of the reference `IntegerEncoded.DecodeIntegerSequence` +
/// `AstcDecoder.DecodeColorValues` pipeline.
#[inline]
pub fn decode_color_values_fast(
    output_values: &mut [i32; 32],
    bit_stream: &mut BitStream128,
    max_range: i32,
    number_values: i32,
) -> Result<(), DecodeError> {
    if number_values <= 0 {
        return Ok(());
    }
    let n = number_values as usize;
    let (encoding, nb) = ENCODINGS[max_range as usize];

    match encoding {
        Encoding::JustBits => {
            if n > output_values.len() {
                return Err(DecodeError::ColorSequenceOverflow);
            }
            if nb == 0 {
                output_values[..n].fill(0);
            } else if nb == 8 {
                for out in &mut output_values[..n] {
                    *out = bit_stream.read_bits_u32(8) as i32;
                }
            } else {
                let nb_u32 = u32::from(nb);
                let lut = &COLOR_JUSTBITS_LUT[usize::from(nb)];
                for out in &mut output_values[..n] {
                    let v = bit_stream.read_bits_u32(nb_u32) as usize;
                    *out = i32::from(lut[v]);
                }
            }
            Ok(())
        }

        Encoding::Trit => {
            if nb == 0 || nb > 6 {
                return Err(DecodeError::UnsupportedTritColorEncoding);
            }
            let emitted = n.div_ceil(5) * 5;
            if emitted > output_values.len() {
                return Err(DecodeError::ColorSequenceOverflow);
            }
            let nb_u32 = u32::from(nb);
            let mask = (1u64 << nb_u32) - 1;
            let block_bits = 5 * nb_u32 + 8;
            let lut = &COLOR_TRIT_LUT[usize::from(nb)];

            let mut pos = 0;
            while pos < n {
                let chunk = bit_stream.read_bits_u64(block_bits);
                let m0 = (chunk & mask) as usize;
                let mut c = chunk >> nb_u32;
                let mut encoded = (c & 3) as usize;
                c >>= 2;
                let m1 = (c & mask) as usize;
                c >>= nb_u32;
                encoded |= ((c & 3) as usize) << 2;
                c >>= 2;
                let m2 = (c & mask) as usize;
                c >>= nb_u32;
                encoded |= ((c & 1) as usize) << 4;
                c >>= 1;
                let m3 = (c & mask) as usize;
                c >>= nb_u32;
                encoded |= ((c & 3) as usize) << 5;
                c >>= 2;
                let m4 = (c & mask) as usize;
                c >>= nb_u32;
                encoded |= ((c & 1) as usize) << 7;

                let base = encoded * 5;
                let t = &TRIT_ENCODINGS[base..base + 5];
                output_values[pos] = i32::from(lut[(usize::from(t[0]) << nb_u32) | m0]);
                output_values[pos + 1] = i32::from(lut[(usize::from(t[1]) << nb_u32) | m1]);
                output_values[pos + 2] = i32::from(lut[(usize::from(t[2]) << nb_u32) | m2]);
                output_values[pos + 3] = i32::from(lut[(usize::from(t[3]) << nb_u32) | m3]);
                output_values[pos + 4] = i32::from(lut[(usize::from(t[4]) << nb_u32) | m4]);
                pos += 5;
            }
            Ok(())
        }

        Encoding::Quint => {
            if nb == 0 || nb > 5 {
                return Err(DecodeError::UnsupportedQuintColorEncoding);
            }
            let emitted = n.div_ceil(3) * 3;
            if emitted > output_values.len() {
                return Err(DecodeError::ColorSequenceOverflow);
            }
            let nb_u32 = u32::from(nb);
            let mask = (1u64 << nb_u32) - 1;
            let block_bits = 3 * nb_u32 + 7;
            let lut = &COLOR_QUINT_LUT[usize::from(nb)];

            let mut pos = 0;
            while pos < n {
                let chunk = bit_stream.read_bits_u64(block_bits);
                let m0 = (chunk & mask) as usize;
                let mut c = chunk >> nb_u32;
                let mut encoded = (c & 7) as usize;
                c >>= 3;
                let m1 = (c & mask) as usize;
                c >>= nb_u32;
                encoded |= ((c & 3) as usize) << 3;
                c >>= 2;
                let m2 = (c & mask) as usize;
                c >>= nb_u32;
                encoded |= ((c & 3) as usize) << 5;

                let base = encoded * 3;
                let q = &QUINT_ENCODINGS[base..base + 3];
                output_values[pos] = i32::from(lut[(usize::from(q[0]) << nb_u32) | m0]);
                output_values[pos + 1] = i32::from(lut[(usize::from(q[1]) << nb_u32) | m1]);
                output_values[pos + 2] = i32::from(lut[(usize::from(q[2]) << nb_u32) | m2]);
                pos += 3;
            }
            Ok(())
        }
    }
}

/// Decode and unquantize texel weights into `unquantized[0]` (and
/// `unquantized[1]` when `dual_plane` is true), preserving the exact 100-item
/// `IntegerSequence` capacity check (`WeightSequenceOverflow`).
#[inline]
pub fn decode_weights_fast(
    unquantized: &mut [[u8; 144]; 2],
    bit_stream: &mut BitStream128,
    max_weight: i32,
    grid_count: usize,
    dual_plane: bool,
) -> Result<(), DecodeError> {
    let num_values = if dual_plane {
        grid_count * 2
    } else {
        grid_count
    };
    let (encoding, nb) = ENCODINGS[max_weight as usize];

    let emitted = match encoding {
        Encoding::JustBits => num_values,
        Encoding::Trit => num_values.div_ceil(5) * 5,
        Encoding::Quint => num_values.div_ceil(3) * 3,
    };

    if emitted > 100 {
        return Err(DecodeError::WeightSequenceOverflow);
    }

    let lut = &WEIGHT_UNQUANT_LUT[max_weight as usize];
    let nb_u32 = u32::from(nb);

    if !dual_plane {
        decode_weights_raw(
            &mut unquantized[0],
            bit_stream,
            encoding,
            nb_u32,
            num_values,
            lut,
        );
    } else {
        let mut raw = [0u8; 100];
        decode_weights_raw(&mut raw, bit_stream, encoding, nb_u32, num_values, lut);
        for k in 0..grid_count {
            unquantized[0][k] = raw[k * 2];
            unquantized[1][k] = raw[k * 2 + 1];
        }
    }

    Ok(())
}

#[inline(always)]
fn decode_weights_raw(
    dst: &mut [u8],
    bit_stream: &mut BitStream128,
    encoding: Encoding,
    nb: u32,
    num_values: usize,
    lut: &[u8; 32],
) {
    match encoding {
        Encoding::JustBits => {
            for out in &mut dst[..num_values] {
                *out = lut[bit_stream.read_bits_u32(nb) as usize];
            }
        }
        Encoding::Trit => {
            let mask = (1u64 << nb) - 1;
            let block_bits = 5 * nb + 8;
            let mut pos = 0;
            while pos < num_values {
                let chunk = bit_stream.read_bits_u64(block_bits);
                let m0 = (chunk & mask) as usize;
                let mut c = chunk >> nb;
                let mut encoded = (c & 3) as usize;
                c >>= 2;
                let m1 = (c & mask) as usize;
                c >>= nb;
                encoded |= ((c & 3) as usize) << 2;
                c >>= 2;
                let m2 = (c & mask) as usize;
                c >>= nb;
                encoded |= ((c & 1) as usize) << 4;
                c >>= 1;
                let m3 = (c & mask) as usize;
                c >>= nb;
                encoded |= ((c & 3) as usize) << 5;
                c >>= 2;
                let m4 = (c & mask) as usize;
                c >>= nb;
                encoded |= ((c & 1) as usize) << 7;

                let base = encoded * 5;
                let t = &TRIT_ENCODINGS[base..base + 5];
                dst[pos] = lut[(usize::from(t[0]) << nb) | m0];
                dst[pos + 1] = lut[(usize::from(t[1]) << nb) | m1];
                dst[pos + 2] = lut[(usize::from(t[2]) << nb) | m2];
                dst[pos + 3] = lut[(usize::from(t[3]) << nb) | m3];
                dst[pos + 4] = lut[(usize::from(t[4]) << nb) | m4];
                pos += 5;
            }
        }
        Encoding::Quint => {
            let mask = (1u64 << nb) - 1;
            let block_bits = 3 * nb + 7;
            let mut pos = 0;
            while pos < num_values {
                let chunk = bit_stream.read_bits_u64(block_bits);
                let m0 = (chunk & mask) as usize;
                let mut c = chunk >> nb;
                let mut encoded = (c & 7) as usize;
                c >>= 3;
                let m1 = (c & mask) as usize;
                c >>= nb;
                encoded |= ((c & 3) as usize) << 3;
                c >>= 2;
                let m2 = (c & mask) as usize;
                c >>= nb;
                encoded |= ((c & 3) as usize) << 5;

                let base = encoded * 3;
                let q = &QUINT_ENCODINGS[base..base + 3];
                dst[pos] = lut[(usize::from(q[0]) << nb) | m0];
                dst[pos + 1] = lut[(usize::from(q[1]) << nb) | m1];
                dst[pos + 2] = lut[(usize::from(q[2]) << nb) | m2];
                pos += 3;
            }
        }
    }
}

const fn create_encoding_calc(max_val_in: i32) -> (Encoding, u8) {
    let mut max_val = max_val_in;

    while max_val > 0 {
        let check = max_val + 1;

        // Is maxVal a power of two?
        if check & (check - 1) == 0 {
            return (Encoding::JustBits, (max_val as u32).count_ones() as u8);
        }

        // Is maxVal of the type 3*2^n - 1?
        if check % 3 == 0 && ((check / 3) & (check / 3 - 1)) == 0 {
            return (Encoding::Trit, ((check / 3 - 1) as u32).count_ones() as u8);
        }

        // Is maxVal of the type 5*2^n - 1?
        if check % 5 == 0 && ((check / 5) & (check / 5 - 1)) == 0 {
            return (Encoding::Quint, ((check / 5 - 1) as u32).count_ones() as u8);
        }

        // Can't be represented with a bounded integer sequence; just iterate.
        max_val -= 1;
    }

    (Encoding::JustBits, 0)
}

const fn build_encodings() -> [(Encoding, u8); 0x100] {
    let mut table = [(Encoding::JustBits, 0u8); 0x100];
    let mut i = 0;
    while i < 0x100 {
        table[i] = create_encoding_calc(i as i32);
        i += 1;
    }
    table
}

/// Compile-time equivalent of the C# `IntegerEncoded._encodings[0x100]` cache.
const ENCODINGS: [(Encoding, u8); 0x100] = build_encodings();

const fn compute_color_range_const(number_values: i32, number_bits_for_color_data: i32) -> u8 {
    // The 21 distinct canonical ASTC bounded-integer-sequence ranges (smallest
    // `range` in `1..=255` for each distinct `(Encoding, number_bits)` pair).
    const CANONICAL_RANGES: [i32; 21] = [
        1, 2, 3, 4, 5, 7, 9, 11, 15, 19, 23, 31, 39, 47, 63, 79, 95, 127, 159, 191, 255,
    ];
    let mut idx = CANONICAL_RANGES.len();
    while idx > 0 {
        idx -= 1;
        let r = CANONICAL_RANGES[idx];
        let enc = IntegerEncoded::create_encoding(r);
        if enc.get_bit_length(number_values) <= number_bits_for_color_data {
            return r as u8;
        }
    }
    0
}

const fn build_color_range_lut() -> [[u8; 128]; 16] {
    let mut lut = [[0u8; 128]; 16];
    let mut i = 0;
    while i < 16 {
        let num_vals = ((i + 1) * 2) as i32;
        let mut bits = 0;
        while bits < 128 {
            lut[i][bits] = compute_color_range_const(num_vals, bits as i32);
            bits += 1;
        }
        i += 1;
    }
    lut
}

const COLOR_RANGE_LUT: [[u8; 128]; 16] = build_color_range_lut();

const fn unquantize_weight_const(
    encoding: Encoding,
    bit_length: i32,
    d: i32,
    bit_value: i32,
) -> u8 {
    let a = replicate_1_7(bit_value & 1);
    let mut result = match encoding {
        Encoding::JustBits => replicate(bit_value, bit_length, 6),
        Encoding::Trit => {
            if bit_length == 0 {
                match d {
                    1 => 32,
                    2 => 63,
                    _ => 0,
                }
            } else {
                let (c, b) = match bit_length {
                    1 => (50, 0),
                    2 => {
                        let b2 = (bit_value >> 1) & 1;
                        (23, (b2 << 6) | (b2 << 2) | b2)
                    }
                    3 => {
                        let cb = (bit_value >> 1) & 3;
                        (11, (cb << 5) | cb)
                    }
                    _ => (0, 0),
                };
                let t = (d * c + b) ^ a;
                (a & 0x20) | (t >> 2)
            }
        }
        Encoding::Quint => {
            if bit_length == 0 {
                match d {
                    1 => 16,
                    2 => 32,
                    3 => 47,
                    4 => 63,
                    _ => 0,
                }
            } else {
                let (c, b) = match bit_length {
                    1 => (28, 0),
                    2 => {
                        let b2 = (bit_value >> 1) & 1;
                        (13, (b2 << 6) | (b2 << 1))
                    }
                    _ => (0, 0),
                };
                let t = (d * c + b) ^ a;
                (a & 0x20) | (t >> 2)
            }
        }
    };

    if result > 32 {
        result += 1;
    }

    result as u8
}

const fn build_weight_unquant_lut() -> [[u8; 32]; 32] {
    let mut lut = [[0u8; 32]; 32];
    let mut mw = 1;
    while mw < 32 {
        let (enc, nb) = ENCODINGS[mw];
        let nb_i32 = nb as i32;
        let max_d = match enc {
            Encoding::JustBits => 1,
            Encoding::Trit => 3,
            Encoding::Quint => 5,
        };
        let mut d = 0usize;
        while d < max_d {
            let mut bv = 0usize;
            let bv_end = 1usize << nb;
            while bv < bv_end {
                let idx = (d << nb) | bv;
                if idx < 32 {
                    lut[mw][idx] = unquantize_weight_const(enc, nb_i32, d as i32, bv as i32);
                }
                bv += 1;
            }
            d += 1;
        }
        mw += 1;
    }
    lut
}

const WEIGHT_UNQUANT_LUT: [[u8; 32]; 32] = build_weight_unquant_lut();

const fn build_color_justbits_lut() -> [[u8; 128]; 8] {
    let mut lut = [[0u8; 128]; 8];
    let mut nb = 1usize;
    while nb < 8 {
        let end = 1usize << nb;
        let mut bv = 0usize;
        while bv < end {
            lut[nb][bv] = replicate(bv as i32, nb as i32, 8) as u8;
            bv += 1;
        }
        nb += 1;
    }
    lut
}

const COLOR_JUSTBITS_LUT: [[u8; 128]; 8] = build_color_justbits_lut();

const fn build_color_trit_lut() -> [[u8; 192]; 7] {
    let mut lut = [[0u8; 192]; 7];
    let mut nb = 1usize;
    while nb <= 6 {
        let end = 1usize << nb;
        let mut d = 0usize;
        while d < 3 {
            let mut bv = 0usize;
            while bv < end {
                let bv_i32 = bv as i32;
                let a = if (bv_i32 & 1) != 0 { 0x1FF } else { 0 };
                let (c, b) = match nb {
                    1 => (204, 0),
                    2 => {
                        let b2 = (bv_i32 >> 1) & 1;
                        (93, (b2 << 8) | (b2 << 4) | (b2 << 2) | (b2 << 1))
                    }
                    3 => {
                        let cb = (bv_i32 >> 1) & 3;
                        (44, (cb << 7) | (cb << 2) | cb)
                    }
                    4 => {
                        let dcb = (bv_i32 >> 1) & 7;
                        (22, (dcb << 6) | dcb)
                    }
                    5 => {
                        let edcb = (bv_i32 >> 1) & 0xF;
                        (11, (edcb << 5) | (edcb >> 2))
                    }
                    6 => {
                        let fedcb = (bv_i32 >> 1) & 0x1F;
                        (5, (fedcb << 4) | (fedcb >> 4))
                    }
                    _ => (0, 0),
                };
                let mut t = (d as i32) * c + b;
                t ^= a;
                t = (a & 0x80) | (t >> 2);
                lut[nb][(d << nb) | bv] = t as u8;
                bv += 1;
            }
            d += 1;
        }
        nb += 1;
    }
    lut
}

const COLOR_TRIT_LUT: [[u8; 192]; 7] = build_color_trit_lut();

const fn build_color_quint_lut() -> [[u8; 160]; 6] {
    let mut lut = [[0u8; 160]; 6];
    let mut nb = 1usize;
    while nb <= 5 {
        let end = 1usize << nb;
        let mut d = 0usize;
        while d < 5 {
            let mut bv = 0usize;
            while bv < end {
                let bv_i32 = bv as i32;
                let a = if (bv_i32 & 1) != 0 { 0x1FF } else { 0 };
                let (c, b) = match nb {
                    1 => (113, 0),
                    2 => {
                        let b2 = (bv_i32 >> 1) & 1;
                        (54, (b2 << 8) | (b2 << 3) | (b2 << 2))
                    }
                    3 => {
                        let cb = (bv_i32 >> 1) & 3;
                        (26, (cb << 7) | (cb << 1) | (cb >> 1))
                    }
                    4 => {
                        let dcb = (bv_i32 >> 1) & 7;
                        (13, (dcb << 6) | (dcb >> 1))
                    }
                    5 => {
                        let edcb = (bv_i32 >> 1) & 0xF;
                        (6, (edcb << 5) | (edcb >> 3))
                    }
                    _ => (0, 0),
                };
                let mut t = (d as i32) * c + b;
                t ^= a;
                t = (a & 0x80) | (t >> 2);
                lut[nb][(d << nb) | bv] = t as u8;
                bv += 1;
            }
            d += 1;
        }
        nb += 1;
    }
    lut
}

const COLOR_QUINT_LUT: [[u8; 160]; 6] = build_color_quint_lut();

include!("tables.rs");
