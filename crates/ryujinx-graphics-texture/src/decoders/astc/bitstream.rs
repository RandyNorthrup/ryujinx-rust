// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! 128-bit little-endian bit stream used to read/write ASTC blocks.
//!
//! Faithful port of `Ryujinx.Graphics.Texture.Astc.BitStream128`. The C# struct
//! holds a `Buffer16` (16 bytes) reinterpreted as two `ulong`s; here the same
//! state is kept directly as `low`/`high` `u64` halves in little-endian order.
//!
//! Two construction modes mirror the C#:
//! * [`BitStream128::reader`] — seeds the 128-bit data and `bits_left = 128`
//!   (equivalent to `new BitStream128(Buffer16)`), used to consume a block.
//! * [`BitStream128::writer`] — zero data and `bits_left = 0`
//!   (equivalent to `new BitStream128()`), used to repack the colour endpoint
//!   bits before decoding them.

/// A 128-bit little-endian bit stream supporting LSB-first read and write.
#[derive(Clone, Copy)]
pub struct BitStream128 {
    low: u64,
    high: u64,
    bits_left: i32,
}

impl BitStream128 {
    /// Create a reading stream over the given 16-byte block, with 128 bits
    /// available. Matches `new BitStream128(Buffer16 data)`.
    pub fn reader(data: [u8; 16]) -> Self {
        Self {
            low: u64::from_le_bytes(data[0..8].try_into().unwrap()),
            high: u64::from_le_bytes(data[8..16].try_into().unwrap()),
            bits_left: 128,
        }
    }

    /// Create an empty writing stream (`bits_left = 0`). Matches the default
    /// `new BitStream128()` used for the colour endpoint stream.
    pub fn writer() -> Self {
        Self {
            low: 0,
            high: 0,
            bits_left: 0,
        }
    }

    /// Number of bits still available to read (or already written).
    pub fn bits_left(&self) -> i32 {
        self.bits_left
    }

    /// Read `bit_count` (`< 32`) bits from the low end of the stream, shifting
    /// the remaining bits down. Direct port of `BitStream128.ReadBits`.
    pub fn read_bits(&mut self, bit_count: i32) -> i32 {
        debug_assert!(bit_count < 32);

        if bit_count == 0 {
            return 0;
        }

        let mask = (1u32 << bit_count) - 1;
        let value = (self.low as u32) & mask;

        let carry = self.high << (64 - bit_count);
        self.low = (self.low >> bit_count) | carry;
        self.high >>= bit_count;

        self.bits_left -= bit_count;

        value as i32
    }

    /// Append `bit_count` (`< 32`) bits at the current write cursor. Direct port
    /// of `BitStream128.WriteBits`.
    pub fn write_bits(&mut self, value: i32, bit_count: i32) {
        debug_assert!(bit_count < 32);

        if bit_count == 0 {
            return;
        }

        let masked_value = u64::from((value as u32) & ((1u32 << bit_count) - 1));

        if self.bits_left < 64 {
            self.low |= masked_value << self.bits_left;
        }

        if self.bits_left + bit_count > 64 {
            if self.bits_left > 64 {
                self.high |= masked_value << (self.bits_left - 64);
            } else {
                self.high |= masked_value >> (64 - self.bits_left);
            }
        }

        self.bits_left += bit_count;
    }
}
