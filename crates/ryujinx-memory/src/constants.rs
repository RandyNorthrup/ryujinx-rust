// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Memory constants shared across the crate.
//!
//! Corresponds to C# `Ryujinx.Memory.MemoryConstants`.

/// Number of bits in a page offset (4 KiB pages).
pub const PAGE_BITS: u32 = 12;

/// Size of a single memory page in bytes (4096).
pub const PAGE_SIZE: usize = 1 << PAGE_BITS;

/// Bitmask for extracting the page offset from an address.
pub const PAGE_MASK: usize = PAGE_SIZE - 1;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn page_constants() {
        assert_eq!(PAGE_SIZE, 4096);
        assert_eq!(PAGE_MASK, 0xFFF);
        assert_eq!(PAGE_BITS, 12);
    }

    #[test]
    fn page_alignment() {
        assert_eq!(0x1000_usize & PAGE_MASK, 0);
        assert_eq!(0x1001_usize & PAGE_MASK, 1);
    }
}
