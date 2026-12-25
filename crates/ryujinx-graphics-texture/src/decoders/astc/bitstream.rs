// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! 128-bit little-endian bit stream used to read/write ASTC blocks.
//!
//! Faithful port of `Ryujinx.Graphics.Texture.Astc.BitStream128`. Backed by a
//! single `u128` register pair so reads, bit-block extractions, and stream
//! splits compile down to branchless `shrd`/shift instructions.

/// A 128-bit little-endian bit stream supporting LSB-first read and write.
#[derive(Clone, Copy)]
pub struct BitStream128 {
    bits: u128,
    bits_left: i32,
}

impl BitStream128 {
    /// Create a reading stream over the given 16-byte block, with 128 bits
    /// available. Matches `new BitStream128(Buffer16 data)`.
    #[inline(always)]
    pub fn reader(data: [u8; 16]) -> Self {
        Self {
            bits: u128::from_le_bytes(data),
            bits_left: 128,
        }
    }

    /// Create a reading stream directly from a pre-assembled `u128`.
    #[inline(always)]
    pub fn from_u128(bits: u128, bits_left: i32) -> Self {
        Self { bits, bits_left }
    }

    /// Create an empty writing stream (`bits_left = 0`). Matches the default
    /// `new BitStream128()` used for the colour endpoint stream.
    #[inline(always)]
    pub fn writer() -> Self {
        Self {
            bits: 0,
            bits_left: 0,
        }
    }

    /// Number of bits still available to read (or already written).
    #[inline(always)]
    pub fn bits_left(&self) -> i32 {
        self.bits_left
    }

    /// Read `bit_count` (`< 32`) bits from the low end of the stream, shifting
    /// the remaining bits down. Direct port of `BitStream128.ReadBits`.
    #[inline(always)]
    pub fn read_bits(&mut self, bit_count: i32) -> i32 {
        debug_assert!((0..32).contains(&bit_count));
        self.read_bits_u32(bit_count as u32) as i32
    }

    /// Read `bit_count` (`< 32`) unsigned bits from the low end of the stream.
    #[inline(always)]
    pub fn read_bits_u32(&mut self, bit_count: u32) -> u32 {
        debug_assert!(bit_count < 32);
        let mask = (1u32 << bit_count) - 1;
        let value = (self.bits as u32) & mask;
        self.bits >>= bit_count;
        self.bits_left -= bit_count as i32;
        value
    }

    /// Read `bit_count` (`< 64`) unsigned bits from the low end of the stream.
    #[inline(always)]
    pub fn read_bits_u64(&mut self, bit_count: u32) -> u64 {
        debug_assert!(bit_count < 64);
        let mask = (1u64 << bit_count) - 1;
        let value = (self.bits as u64) & mask;
        self.bits >>= bit_count;
        self.bits_left -= bit_count as i32;
        value
    }

    /// Extract the next `bit_count` bits into a fresh stream in O(1), advancing
    /// `self` by `bit_count`. If `bit_count <= 0`, leaves `self` untouched and
    /// returns an empty stream.
    #[inline(always)]
    pub fn split_bits(&mut self, bit_count: i32) -> Self {
        if bit_count <= 0 {
            return Self::writer();
        }
        let n = bit_count as u32;
        let (extracted, remaining) = if n >= 128 {
            (self.bits, 0)
        } else {
            let mask = (1u128 << n) - 1;
            (self.bits & mask, self.bits >> n)
        };
        self.bits = remaining;
        self.bits_left -= bit_count;
        Self {
            bits: extracted,
            bits_left: bit_count,
        }
    }

    /// Append `bit_count` (`< 32`) bits at the current write cursor. Direct port
    /// of `BitStream128.WriteBits`.
    #[cfg(test)]
    pub fn write_bits(&mut self, value: i32, bit_count: i32) {
        debug_assert!((0..32).contains(&bit_count));

        if bit_count == 0 {
            return;
        }

        let masked = u128::from((value as u32) & ((1u32 << (bit_count as u32)) - 1));
        if (0..128).contains(&self.bits_left) {
            self.bits |= masked << (self.bits_left as u32);
        }
        self.bits_left += bit_count;
    }
}
