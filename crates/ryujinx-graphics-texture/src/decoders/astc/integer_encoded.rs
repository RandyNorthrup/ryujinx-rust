// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Bounded-integer-sequence encoding for ASTC.
//!
//! Faithful port of `Ryujinx.Graphics.Texture.Astc.IntegerEncoded` and
//! `IntegerSequence`. The C# code caches the per-`maxVal` encoding parameters in
//! a static `_encodings[0x100]` array; here the equivalent table is evaluated at
//! compile time via `const fn`. The trit/quint block lookup tables are
//! transcribed verbatim from the reference source.

use super::DecodeError;
use super::bitstream::BitStream128;

/// The three integer-sequence encodings from ASTC spec C.2.12.
#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub enum Encoding {
    #[default]
    JustBits,
    Quint,
    Trit,
}

/// A single decoded element of a bounded integer sequence.
///
/// Mirrors the C# `IntegerEncoded` struct: it carries the encoding kind, the
/// number of raw bits, and (for trit/quint encodings) the decoded trit/quint
/// digit alongside the raw bit value.
#[derive(Clone, Copy, Default)]
pub struct IntegerEncoded {
    encoding: Encoding,
    /// Number of raw bits per value (`NumberBits`).
    pub number_bits: u8,
    /// Decoded trit digit (`0..=2`), valid only for [`Encoding::Trit`].
    pub trit_value: u8,
    /// Decoded quint digit (`0..=4`), valid only for [`Encoding::Quint`].
    pub quint_value: u8,
    /// Raw bit payload (`BitValue`).
    pub bit_value: i32,
}

impl IntegerEncoded {
    const fn new(encoding: Encoding, num_bits: i32) -> Self {
        Self {
            encoding,
            number_bits: num_bits as u8,
            trit_value: 0,
            quint_value: 0,
            bit_value: 0,
        }
    }

    /// True when `self` shares both encoding kind and bit width with `other`.
    /// Direct port of `IntegerEncoded.MatchesEncoding`.
    pub fn matches_encoding(&self, other: IntegerEncoded) -> bool {
        self.encoding == other.encoding && self.number_bits == other.number_bits
    }

    /// The encoding kind. Direct port of `IntegerEncoded.GetEncoding`.
    pub fn get_encoding(&self) -> Encoding {
        self.encoding
    }

    /// Total packed bit length for `number_vals` values under this encoding.
    /// Direct port of `IntegerEncoded.GetBitLength`.
    pub fn get_bit_length(&self, number_vals: i32) -> i32 {
        let mut total_bits = i32::from(self.number_bits) * number_vals;

        match self.encoding {
            Encoding::Trit => total_bits += (number_vals * 8 + 4) / 5,
            Encoding::Quint => total_bits += (number_vals * 7 + 2) / 3,
            Encoding::JustBits => {}
        }

        total_bits
    }

    /// Look up the encoding parameters for the given `max_val` (`0..=255`).
    /// Direct port of `IntegerEncoded.CreateEncoding` (backed by the compile-time
    /// `ENCODINGS` table, mirroring the C# static cache).
    pub fn create_encoding(max_val: i32) -> Self {
        let (encoding, num_bits) = ENCODINGS[max_val as usize];
        Self::new(encoding, num_bits as i32)
    }

    /// Decode a block of five trit-encoded values. Direct port of
    /// `IntegerEncoded.DecodeTritBlock` (ASTC spec C.2.12).
    pub fn decode_trit_block(
        bit_stream: &mut BitStream128,
        list: &mut IntegerSequence,
        number_bits_per_value: i32,
    ) -> Result<(), DecodeError> {
        let mut m = [0i32; 5];

        m[0] = bit_stream.read_bits(number_bits_per_value);
        let mut encoded = bit_stream.read_bits(2);
        m[1] = bit_stream.read_bits(number_bits_per_value);
        encoded |= bit_stream.read_bits(2) << 2;
        m[2] = bit_stream.read_bits(number_bits_per_value);
        encoded |= bit_stream.read_bits(1) << 4;
        m[3] = bit_stream.read_bits(number_bits_per_value);
        encoded |= bit_stream.read_bits(2) << 5;
        m[4] = bit_stream.read_bits(number_bits_per_value);
        encoded |= bit_stream.read_bits(1) << 7;

        let base = (encoded as usize) * 5;
        let encodings = &TRIT_ENCODINGS[base..base + 5];

        let mut int_encoded = Self::new(Encoding::Trit, number_bits_per_value);

        for i in 0..5 {
            int_encoded.bit_value = m[i];
            int_encoded.trit_value = encodings[i];

            list.add(int_encoded)?;
        }

        Ok(())
    }

    /// Decode a block of three quint-encoded values. Direct port of
    /// `IntegerEncoded.DecodeQuintBlock` (ASTC spec C.2.12).
    pub fn decode_quint_block(
        bit_stream: &mut BitStream128,
        list: &mut IntegerSequence,
        number_bits_per_value: i32,
    ) -> Result<(), DecodeError> {
        const INTERLEAVED_BITS: [i32; 3] = [3, 2, 2];

        let mut m = [0i32; 3];
        let mut encoded: u64 = 0;
        let mut encoded_bits_read = 0;

        for i in 0..3 {
            m[i] = bit_stream.read_bits(number_bits_per_value);

            let encoded_bits = bit_stream.read_bits(INTERLEAVED_BITS[i]) as u32;

            encoded |= u64::from(encoded_bits) << encoded_bits_read;
            encoded_bits_read += INTERLEAVED_BITS[i];
        }

        let base = (encoded as usize) * 3;
        let encodings = &QUINT_ENCODINGS[base..base + 3];

        for i in 0..3 {
            let mut int_encoded = Self::new(Encoding::Quint, number_bits_per_value);
            int_encoded.bit_value = m[i];
            int_encoded.quint_value = encodings[i];

            list.add(int_encoded)?;
        }

        Ok(())
    }

    /// Decode `number_values` values from `bit_stream` into `sequence`, selecting
    /// the trit/quint/just-bits encoding for `max_range`. Direct port of
    /// `IntegerEncoded.DecodeIntegerSequence`.
    pub fn decode_integer_sequence(
        sequence: &mut IntegerSequence,
        bit_stream: &mut BitStream128,
        max_range: i32,
        number_values: i32,
    ) -> Result<(), DecodeError> {
        let int_encoded = Self::create_encoding(max_range);

        let mut number_values_decoded = 0;
        while number_values_decoded < number_values {
            match int_encoded.get_encoding() {
                Encoding::Quint => {
                    Self::decode_quint_block(
                        bit_stream,
                        sequence,
                        i32::from(int_encoded.number_bits),
                    )?;
                    number_values_decoded += 3;
                }
                Encoding::Trit => {
                    Self::decode_trit_block(
                        bit_stream,
                        sequence,
                        i32::from(int_encoded.number_bits),
                    )?;
                    number_values_decoded += 5;
                }
                Encoding::JustBits => {
                    let mut value = int_encoded;
                    value.bit_value = bit_stream.read_bits(i32::from(int_encoded.number_bits));
                    sequence.add(value)?;
                    number_values_decoded += 1;
                }
            }
        }

        Ok(())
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

/// Growable list of decoded integer-sequence elements.
///
/// Mirrors the C# `IntegerSequence` (a fixed-capacity inline array of 100). Any
/// attempt to exceed capacity — only reachable from malformed input, never from
/// a valid ASTC block — is reported as [`DecodeError::WeightSequenceOverflow`],
/// matching the C# behaviour of failing the block (which the caller turns into a
/// decode-failure result rather than a panic).
pub struct IntegerSequence {
    items: [IntegerEncoded; Self::CAPACITY],
    length: usize,
}

impl IntegerSequence {
    const CAPACITY: usize = 100;

    pub fn new() -> Self {
        Self {
            items: [IntegerEncoded::default(); Self::CAPACITY],
            length: 0,
        }
    }

    pub fn reset(&mut self) {
        self.length = 0;
    }

    pub fn add(&mut self, item: IntegerEncoded) -> Result<(), DecodeError> {
        if self.length >= Self::CAPACITY {
            return Err(DecodeError::WeightSequenceOverflow);
        }

        self.items[self.length] = item;
        self.length += 1;

        Ok(())
    }

    pub fn list(&self) -> &[IntegerEncoded] {
        &self.items[..self.length]
    }
}

include!("tables.rs");
