// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Multi-level radix address table for guest -> host function lookup.
//!
//! Maps guest instruction addresses to host function pointers (or any
//! `Copy + Default` value) using a multi-level page table. The number
//! and size of levels is configurable via [`AddressTableLevel`] slices.
//!
//! This implements the non-sparse (dense) variant. The sparse variant
//! requires signal handler integration and will be added later.

use std::sync::Mutex;

use super::address_table_level::AddressTableLevel;

/// A multi-level address lookup table.
///
/// Each entry is of type `TEntry` and the table uses a radix-tree structure
/// where each level indexes a different set of bits from the guest address.
pub struct AddressTable<TEntry: Copy + Default> {
    levels: Vec<AddressTableLevel>,
    mask: u64,
    inner: Mutex<TableInner<TEntry>>,
}

struct TableInner<TEntry: Copy + Default> {
    /// Root page: an array of pointers to the next level.
    root: Vec<*mut u8>,
    /// All allocated pages, for cleanup.
    pages: Vec<PageAlloc>,
    /// Fill value for leaf entries.
    fill: TEntry,
}

// SAFETY: All raw pointers in the table are to heap allocations owned by
// this table and freed on drop. Thread safety is provided by the Mutex.
#[allow(clippy::non_send_fields_in_send_ty)] // raw pointers are owned; see SAFETY above
unsafe impl<TEntry: Copy + Default + Send> Send for TableInner<TEntry> {}

struct PageAlloc {
    ptr: *mut u8,
    layout: std::alloc::Layout,
}

impl Drop for PageAlloc {
    fn drop(&mut self) {
        // SAFETY: ptr was allocated with this layout via alloc_zeroed.
        unsafe {
            std::alloc::dealloc(self.ptr, self.layout);
        }
    }
}

impl<TEntry: Copy + Default> AddressTable<TEntry> {
    /// Create a new address table with the given levels.
    ///
    /// # Panics
    /// Panics if `levels` is empty.
    #[must_use]
    pub fn new(levels: &[AddressTableLevel]) -> Self {
        assert!(
            !levels.is_empty(),
            "Address table must have at least one level"
        );

        let mut mask = 0u64;
        for level in levels {
            mask |= level.mask();
        }

        let root_len = 1usize << levels[0].length();
        let root = vec![std::ptr::null_mut::<u8>(); root_len];

        Self {
            levels: levels.to_vec(),
            mask,
            inner: Mutex::new(TableInner {
                root,
                pages: Vec::new(),
                fill: TEntry::default(),
            }),
        }
    }

    /// The levels of this address table.
    pub fn levels(&self) -> &[AddressTableLevel] {
        &self.levels
    }

    /// The mask covering all address bits used by this table.
    pub const fn mask(&self) -> u64 {
        self.mask
    }

    /// Base pointer of the root page (for JIT fast-path access).
    pub fn base_ptr(&self) -> *const u8 {
        let inner = self.inner.lock().expect("AddressTable lock poisoned");
        inner.root.as_ptr().cast()
    }

    /// Set the fill value for newly allocated leaf pages.
    pub fn set_fill(&self, fill: TEntry) {
        let mut inner = self.inner.lock().expect("AddressTable lock poisoned");
        inner.fill = fill;
    }

    /// Check whether the given guest address is within the table's range.
    pub const fn is_valid(&self, address: u64) -> bool {
        (address & !self.mask) == 0
    }

    /// Get a mutable reference to the entry for the given guest address.
    ///
    /// Allocates intermediate and leaf pages as needed.
    ///
    /// # Panics
    /// Panics if `address` is not valid for this table.
    ///
    /// # Safety
    /// The returned pointer is valid until the table is dropped.
    /// The caller must ensure no concurrent mutation of the same entry.
    pub fn get_entry_ptr(&self, address: u64) -> *mut TEntry {
        assert!(
            self.is_valid(address),
            "Address 0x{address:X} is out of range"
        );

        let mut inner = self.inner.lock().expect("AddressTable lock poisoned");

        // Walk levels.
        let mut page: *mut *mut u8 = inner.root.as_mut_ptr().cast();

        for i in 0..self.levels.len() - 1 {
            let idx = self.levels[i].get_value(address);
            // SAFETY: `page` is a valid array of pointers; `idx` is bounded
            // by level.length() bits.
            let next_ptr = unsafe { page.add(idx) };
            let next = unsafe { *next_ptr };
            if next.is_null() {
                // Allocate the next level page.
                let next_level = &self.levels[i + 1];
                let is_leaf = i + 1 == self.levels.len() - 1;
                let new_page = if is_leaf {
                    Self::alloc_leaf_page(next_level, inner.fill, &mut inner.pages)
                } else {
                    Self::alloc_ptr_page(next_level, &mut inner.pages)
                };
                unsafe {
                    *next_ptr = new_page;
                }
                page = new_page.cast();
            } else {
                page = next.cast();
            }
        }

        // Final level index.
        let last_idx = self.levels[self.levels.len() - 1].get_value(address);
        // SAFETY: page points to a leaf of TEntry values; last_idx is in range.
        unsafe { page.cast::<TEntry>().add(last_idx) }
    }

    /// Allocate a pointer page (non-leaf): array of null pointers.
    fn alloc_ptr_page(next_level: &AddressTableLevel, pages: &mut Vec<PageAlloc>) -> *mut u8 {
        let count = 1usize << next_level.length();
        let size = count * size_of::<*mut u8>();
        let layout = std::alloc::Layout::from_size_align(size, align_of::<*mut u8>())
            .expect("invalid layout");
        // SAFETY: layout is valid and nonzero.
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!ptr.is_null(), "alloc failed for pointer page");
        pages.push(PageAlloc { ptr, layout });
        ptr
    }

    /// Allocate a leaf page filled with the fill value.
    fn alloc_leaf_page(
        level: &AddressTableLevel,
        fill: TEntry,
        pages: &mut Vec<PageAlloc>,
    ) -> *mut u8 {
        let count = 1usize << level.length();
        let size = count * size_of::<TEntry>();
        let align = align_of::<TEntry>().max(align_of::<usize>());
        let layout = std::alloc::Layout::from_size_align(size, align).expect("invalid layout");
        // SAFETY: layout is valid and nonzero.
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!ptr.is_null(), "alloc failed for leaf page");

        // Fill the page.
        let slice = unsafe { std::slice::from_raw_parts_mut(ptr.cast::<TEntry>(), count) };
        slice.fill(fill);

        pages.push(PageAlloc { ptr, layout });
        ptr
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::address_table_level::AddressTableLevel;

    #[test]
    fn simple_two_level() {
        // Level 0: bits [3:2] (2 bits -> 4 entries)
        // Level 1: bits [1:0] (2 bits -> 4 entries)
        let levels = [AddressTableLevel::new(2, 2), AddressTableLevel::new(0, 2)];
        let table = AddressTable::<u64>::new(&levels);

        let ptr = table.get_entry_ptr(0b1101); // L0=11, L1=01
        unsafe {
            *ptr = 42;
        }
        assert_eq!(unsafe { *table.get_entry_ptr(0b1101) }, 42);
        // Different address should be default.
        assert_eq!(unsafe { *table.get_entry_ptr(0b0000) }, 0);
    }

    #[test]
    fn fill_value() {
        let levels = [AddressTableLevel::new(2, 2), AddressTableLevel::new(0, 2)];
        let table = AddressTable::<u64>::new(&levels);
        table.set_fill(0xDEAD);

        // Accessing a new page should get the fill value.
        let val = unsafe { *table.get_entry_ptr(0b0100) }; // L0=01 -> new leaf
        assert_eq!(val, 0xDEAD);
    }

    #[test]
    fn mask_computation() {
        let levels = [
            AddressTableLevel::new(31, 17),
            AddressTableLevel::new(23, 8),
            AddressTableLevel::new(15, 8),
            AddressTableLevel::new(7, 8),
            AddressTableLevel::new(2, 5),
        ];
        let table = AddressTable::<u64>::new(&levels);
        // Should cover bits [47:2].
        assert_eq!(table.mask(), 0x0000_FFFF_FFFF_FFFC);
    }

    #[test]
    fn is_valid() {
        let levels = [AddressTableLevel::new(2, 2), AddressTableLevel::new(0, 2)];
        let table = AddressTable::<u64>::new(&levels);
        // mask = bits [3:0] = 0xF
        assert!(table.is_valid(0x0));
        assert!(table.is_valid(0xF));
        assert!(!table.is_valid(0x10)); // bit 4 not in mask
    }
}
