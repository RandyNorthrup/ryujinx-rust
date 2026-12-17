// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Multi-level page table for virtual-to-physical address translation.
//!
//! Corresponds to C# `Ryujinx.Memory.PageTable`.
//!
//! This implements a 4-level radix tree with 9 bits per level, handling
//! up to 48-bit virtual addresses (with 12-bit page offsets).

use crate::constants::PAGE_BITS;

/// Number of bits per page table level.
const LEVEL_BITS: u32 = 9;

/// Number of entries per level (512).
const LEVEL_SIZE: usize = 1 << LEVEL_BITS;

/// Mask for extracting level index bits.
const LEVEL_MASK: usize = LEVEL_SIZE - 1;

/// 4-level page table mapping virtual addresses to entries of type `T`.
///
/// - Level 0: bits `[39..48)` (or unused if address space < 48 bits)
/// - Level 1: bits `[30..39)`
/// - Level 2: bits `[21..30)`
/// - Level 3: bits `[12..21)` (page table entries)
///
/// Unmapped entries contain `T::default()`.
pub struct PageTable<T: Copy + Default + PartialEq> {
    /// Top-level table.
    root: Vec<Option<Box<Level1<T>>>>,
    /// Number of address bits supported (e.g. 36, 39, 48).
    #[allow(dead_code)]
    address_bits: u32,
}

type Level1<T> = Vec<Option<Box<Level2<T>>>>;
type Level2<T> = Vec<Option<Box<Level3<T>>>>;
type Level3<T> = Vec<T>;

impl<T: Copy + Default + PartialEq> PageTable<T> {
    /// Create a new page table supporting the given address space size.
    ///
    /// # Panics
    ///
    /// Panics if `address_bits` is less than `PAGE_BITS` or greater than 48.
    #[must_use]
    pub fn new(address_bits: u32) -> Self {
        assert!(
            address_bits > PAGE_BITS && address_bits <= 48,
            "address_bits must be in ({PAGE_BITS}, 48], got {address_bits}"
        );

        let root_size = 1 << root_bits(address_bits);
        let mut root = Vec::with_capacity(root_size);
        root.resize_with(root_size, || None);

        Self { root, address_bits }
    }

    /// Read the entry for a virtual address.
    ///
    /// Returns `T::default()` if the address is not mapped.
    #[must_use]
    pub fn read(&self, va: u64) -> T {
        let (l0, l1, l2, l3) = self.indices(va);

        self.root
            .get(l0)
            .and_then(|l| l.as_ref())
            .and_then(|l| l.get(l1))
            .and_then(|l| l.as_ref())
            .and_then(|l| l.get(l2))
            .and_then(|l| l.as_ref())
            .and_then(|l| l.get(l3))
            .copied()
            .unwrap_or_default()
    }

    /// Map a virtual address to an entry value.
    pub fn map(&mut self, va: u64, value: T) {
        let (l0, l1, l2, l3) = self.indices(va);

        let level1 = self.root[l0].get_or_insert_with(|| {
            let mut v = Vec::with_capacity(LEVEL_SIZE);
            v.resize_with(LEVEL_SIZE, || None);
            Box::new(v)
        });

        let level2 = level1[l1].get_or_insert_with(|| {
            let mut v = Vec::with_capacity(LEVEL_SIZE);
            v.resize_with(LEVEL_SIZE, || None);
            Box::new(v)
        });

        let level3 = level2[l2].get_or_insert_with(|| {
            let v = vec![T::default(); LEVEL_SIZE];
            Box::new(v)
        });

        level3[l3] = value;
    }

    /// Unmap a virtual address (set to `T::default()`).
    pub fn unmap(&mut self, va: u64) {
        let (l0, l1, l2, l3) = self.indices(va);

        if let Some(level1) = self.root[l0].as_mut() {
            if let Some(level2) = level1[l1].as_mut() {
                if let Some(level3) = level2[l2].as_mut() {
                    level3[l3] = T::default();
                }
            }
        }
    }

    /// Compute indices for each level from a virtual address.
    fn indices(&self, va: u64) -> (usize, usize, usize, usize) {
        #[allow(clippy::cast_possible_truncation)]
        let va = va as usize;
        let shift3 = PAGE_BITS as usize;
        let shift2 = shift3 + LEVEL_BITS as usize;
        let shift1 = shift2 + LEVEL_BITS as usize;
        let shift0 = shift1 + LEVEL_BITS as usize;

        let l0 = (va >> shift0) & (self.root.len() - 1);
        let l1 = (va >> shift1) & LEVEL_MASK;
        let l2 = (va >> shift2) & LEVEL_MASK;
        let l3 = (va >> shift3) & LEVEL_MASK;

        (l0, l1, l2, l3)
    }
}

/// Calculate the number of bits for the root level.
const fn root_bits(address_bits: u32) -> u32 {
    let remaining = address_bits - PAGE_BITS;
    if remaining > 3 * LEVEL_BITS {
        remaining - 3 * LEVEL_BITS
    } else {
        // Fewer levels needed; root covers remaining bits
        remaining.saturating_sub(2 * LEVEL_BITS)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basic_map_read() {
        let mut pt = PageTable::<u64>::new(39);
        pt.map(0x1000, 42);
        assert_eq!(pt.read(0x1000), 42);
    }

    #[test]
    fn unmapped_reads_default() {
        let pt = PageTable::<u64>::new(39);
        assert_eq!(pt.read(0x1000), 0);
    }

    #[test]
    fn unmap_works() {
        let mut pt = PageTable::<u64>::new(39);
        pt.map(0x1000, 42);
        pt.unmap(0x1000);
        assert_eq!(pt.read(0x1000), 0);
    }

    #[test]
    fn multiple_pages() {
        let mut pt = PageTable::<u64>::new(39);
        for i in 0..100_u64 {
            pt.map(i * 0x1000, i + 1);
        }
        for i in 0..100_u64 {
            assert_eq!(pt.read(i * 0x1000), i + 1);
        }
    }

    #[test]
    fn high_address() {
        let mut pt = PageTable::<u64>::new(48);
        let addr: u64 = 0xFF_0000_0000;
        pt.map(addr, 99);
        assert_eq!(pt.read(addr), 99);
    }

    #[test]
    fn address_36_bits() {
        let mut pt = PageTable::<u64>::new(36);
        pt.map(0x0, 1);
        pt.map(0x1000, 2);
        assert_eq!(pt.read(0x0), 1);
        assert_eq!(pt.read(0x1000), 2);
    }

    #[test]
    #[should_panic(expected = "address_bits must be")]
    fn invalid_address_bits() {
        let _pt = PageTable::<u64>::new(12);
    }

    #[test]
    #[should_panic(expected = "address_bits must be")]
    fn address_bits_too_large() {
        let _pt = PageTable::<u64>::new(49);
    }

    #[test]
    fn overwrite_mapping() {
        let mut pt = PageTable::<u64>::new(39);
        pt.map(0x1000, 42);
        pt.map(0x1000, 99);
        assert_eq!(pt.read(0x1000), 99);
    }

    #[test]
    fn unmap_unmapped_is_noop() {
        let mut pt = PageTable::<u64>::new(39);
        pt.unmap(0x1000); // Should not panic
        assert_eq!(pt.read(0x1000), 0);
    }

    #[test]
    fn different_value_types() {
        let mut pt = PageTable::<u32>::new(36);
        pt.map(0x1000, 0xDEAD_BEEF);
        assert_eq!(pt.read(0x1000), 0xDEAD_BEEF);
    }
}
