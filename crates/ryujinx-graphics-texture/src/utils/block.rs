// SPDX-License-Identifier: MIT
//! 128-bit compressed texture block with bit-level encode/decode.
//!
//! Ported from C# `Ryujinx.Graphics.Texture.Utils.Block`.

/// A 128-bit block stored as two 64-bit halves.
///
/// Bits 0..63 live in `low`, bits 64..127 in `high`.
/// The `encode` and `decode` methods work with a running bit offset
/// that can span across the low/high boundary.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(C)]
pub struct Block {
    /// Bits 0..63 of the 128-bit block.
    pub low: u64,
    /// Bits 64..127 of the 128-bit block.
    pub high: u64,
}

impl Block {
    /// Creates a new zeroed block.
    pub const fn new() -> Self {
        Self { low: 0, high: 0 }
    }

    /// Creates a block from raw low and high halves.
    pub const fn from_parts(low: u64, high: u64) -> Self {
        Self { low, high }
    }

    /// Reads a 16-byte block from `data` at byte `offset`, little-endian
    /// (`low` = bytes 0..8, `high` = bytes 8..16), zero-padding a truncated tail
    /// so a malformed guest texture never panics the host.
    ///
    /// This mirrors reinterpreting the compressed byte stream as a sequence of
    /// `Block`s (C# `MemoryMarshal.Cast<byte, Block>`), but bounds-checked.
    pub fn read_bytes(data: &[u8], offset: usize) -> Self {
        let mut bytes = [0u8; 16];
        if let Some(src) = data.get(offset..) {
            let n = src.len().min(16);
            bytes[..n].copy_from_slice(&src[..n]);
        }
        Self {
            low: u64::from_le_bytes(bytes[0..8].try_into().unwrap()),
            high: u64::from_le_bytes(bytes[8..16].try_into().unwrap()),
        }
    }

    /// Encodes `value` into the block at the current bit `offset`, advancing it by `bits`.
    ///
    /// `bits` must be in the range 0..=64. The caller must ensure that writes
    /// do not exceed 128 total bits.
    pub fn encode(&mut self, value: u64, offset: &mut i32, bits: i32) {
        if *offset >= 64 {
            self.high |= value << (*offset - 64);
        } else {
            self.low |= value << *offset;

            if *offset + bits > 64 {
                let remainder = 64 - *offset;
                self.high |= value >> remainder;
            }
        }

        *offset += bits;
    }

    /// Decodes `bits` from the block at the current bit `offset`, advancing it by `bits`.
    ///
    /// `bits` must be in the range 0..=64.
    pub fn decode(&self, offset: &mut i32, bits: i32) -> u64 {
        let mask: u64 = if bits == 64 {
            u64::MAX
        } else {
            (1u64 << bits) - 1
        };

        let value = if *offset >= 64 {
            (self.high >> (*offset - 64)) & mask
        } else {
            let mut v = self.low >> *offset;

            if *offset + bits > 64 {
                let remainder = 64 - *offset;
                v |= self.high << remainder;
            }

            v & mask
        };

        *offset += bits;

        value
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_low_bits() {
        // Store 0xAB in bits 0..8
        let block = Block::from_parts(0xAB, 0);
        let mut off = 0;
        assert_eq!(block.decode(&mut off, 8), 0xAB);
        assert_eq!(off, 8);
    }

    #[test]
    fn decode_high_bits() {
        // Store 0x55 in bits 64..72
        let block = Block::from_parts(0, 0x55);
        let mut off = 64;
        assert_eq!(block.decode(&mut off, 8), 0x55);
        assert_eq!(off, 72);
    }

    #[test]
    fn decode_spanning_boundary() {
        // 16-bit value straddling bit 60..76
        // low bits 60..63 = 0xF, high bits 0..11 = 0xABC
        let block = Block::from_parts(0xF000_0000_0000_0000, 0xABC);
        let mut off = 60;
        let val = block.decode(&mut off, 16);
        // Expected: (0xABC << 4) | 0xF = 0xABCF
        assert_eq!(val, 0xABCF);
        assert_eq!(off, 76);
    }

    #[test]
    fn encode_decode_roundtrip() {
        let mut block = Block::new();
        let mut write_off = 0;
        block.encode(0x1F, &mut write_off, 5);
        block.encode(0x7FF, &mut write_off, 11);
        block.encode(0xDEAD, &mut write_off, 16);

        let mut read_off = 0;
        assert_eq!(block.decode(&mut read_off, 5), 0x1F);
        assert_eq!(block.decode(&mut read_off, 11), 0x7FF);
        assert_eq!(block.decode(&mut read_off, 16), 0xDEAD);
    }

    #[test]
    fn encode_spanning_boundary() {
        let mut block = Block::new();
        let mut off = 60;
        block.encode(0xABCF, &mut off, 16);
        assert_eq!(off, 76);

        let mut read_off = 60;
        assert_eq!(block.decode(&mut read_off, 16), 0xABCF);
    }

    #[test]
    fn decode_full_64_bits() {
        let block = Block::from_parts(u64::MAX, 0);
        let mut off = 0;
        assert_eq!(block.decode(&mut off, 64), u64::MAX);
        assert_eq!(off, 64);
    }

    #[test]
    fn decode_zero_bits() {
        let block = Block::from_parts(0xFFFF_FFFF_FFFF_FFFF, 0);
        let mut off = 0;
        assert_eq!(block.decode(&mut off, 0), 0);
        assert_eq!(off, 0);
    }

    #[test]
    fn read_bytes_little_endian_halves() {
        let mut data = [0u8; 16];
        data[0] = 0x11; // low byte 0
        data[8] = 0x22; // high byte 0
        let block = Block::read_bytes(&data, 0);
        assert_eq!(block.low, 0x11);
        assert_eq!(block.high, 0x22);
    }

    #[test]
    fn read_bytes_zero_pads_truncated_tail() {
        // Only 4 bytes available: the rest of the 16-byte block must read as zero.
        let data = [0xAB, 0xCD, 0xEF, 0x01];
        let block = Block::read_bytes(&data, 0);
        assert_eq!(block.low, 0x0000_0000_01EF_CDAB);
        assert_eq!(block.high, 0);

        // An offset past the end yields an all-zero block, not a panic.
        let block = Block::read_bytes(&data, 100);
        assert_eq!(block, Block::new());
    }
}
