// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! One level of a multi-level address table (radix tree).
//!
//! Each level describes a bit range within a guest address that is used
//! as an index into one page of the table.

/// A single level of the address table radix tree.
#[derive(Debug, Clone, Copy)]
pub struct AddressTableLevel {
    /// Starting bit position (inclusive) of this level's address bits.
    index: i32,
    /// Number of bits used by this level.
    length: i32,
}

impl AddressTableLevel {
    /// Create a new level descriptor.
    #[must_use]
    pub const fn new(index: i32, length: i32) -> Self {
        Self { index, length }
    }

    /// The starting bit position.
    #[must_use]
    pub const fn index(&self) -> i32 {
        self.index
    }

    /// Number of bits used by this level.
    #[must_use]
    pub const fn length(&self) -> i32 {
        self.length
    }

    /// Bitmask covering the bits used by this level.
    #[must_use]
    pub const fn mask(&self) -> u64 {
        ((1u64 << self.length) - 1) << self.index
    }

    /// Extract the index value from a guest address for this level.
    #[must_use]
    pub const fn get_value(&self, address: u64) -> usize {
        ((address & self.mask()) >> self.index) as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn level_mask() {
        let level = AddressTableLevel::new(2, 5);
        // Bits [6:2] -> mask = 0b111_1100 = 0x7C
        assert_eq!(level.mask(), 0x7C);
    }

    #[test]
    fn level_get_value() {
        let level = AddressTableLevel::new(2, 5);
        // Address 0b10101_00 -> bits [6:2] = 0b10101 = 21
        assert_eq!(level.get_value(0b1010100), 21);
    }

    #[test]
    fn level_high_bits() {
        let level = AddressTableLevel::new(31, 17);
        // bit 31 set -> value = 1 (bit 31 is the lowest bit in this level)
        assert_eq!(level.get_value(1u64 << 31), 1);
    }
}
