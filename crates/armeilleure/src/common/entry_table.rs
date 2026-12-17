// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Page-based entry table with stable addresses and index-based access.
//!
//! Provides a pool of `TEntry` values that can be allocated and freed.
//! Allocated entries receive a stable index that remains valid until freed.
//! Pages of entries are allocated lazily on demand.

use std::sync::Mutex;

/// Number of entries per page (must be power of two).
const PAGE_SIZE: usize = 1024;

/// A page-based allocator providing stable-index access to entries.
pub struct EntryTable<TEntry: Copy + Default> {
    inner: Mutex<EntryTableInner<TEntry>>,
}

struct EntryTableInner<TEntry: Copy + Default> {
    /// Pages of entries. `None` means unallocated.
    pages: Vec<Option<Box<[TEntry]>>>,
    /// Free list of available indices.
    free_list: Vec<usize>,
    /// Total number of entries ever allocated (high-water mark).
    next_index: usize,
}

impl<TEntry: Copy + Default> EntryTable<TEntry> {
    /// Create a new empty entry table.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            inner: Mutex::new(EntryTableInner {
                pages: Vec::new(),
                free_list: Vec::new(),
                next_index: 0,
            }),
        }
    }

    /// Allocate an entry and return its index.
    ///
    /// The entry is initialized to `TEntry::default()`.
    pub fn allocate(&self) -> usize {
        let mut inner = self.inner.lock().expect("EntryTable lock poisoned");

        if let Some(index) = inner.free_list.pop() {
            // Reinitialize the recycled slot.
            let page_idx = index / PAGE_SIZE;
            let slot_idx = index % PAGE_SIZE;
            if let Some(page) = &mut inner.pages[page_idx] {
                page[slot_idx] = TEntry::default();
            }
            return index;
        }

        let index = inner.next_index;
        inner.next_index += 1;

        let page_idx = index / PAGE_SIZE;

        // Ensure we have enough page slots.
        while inner.pages.len() <= page_idx {
            inner.pages.push(None);
        }

        // Allocate the page if needed.
        if inner.pages[page_idx].is_none() {
            inner.pages[page_idx] = Some(vec![TEntry::default(); PAGE_SIZE].into_boxed_slice());
        }

        index
    }

    /// Free a previously allocated entry by index.
    ///
    /// The entry may be reused by a future `allocate` call.
    pub fn free(&self, index: usize) {
        let mut inner = self.inner.lock().expect("EntryTable lock poisoned");
        inner.free_list.push(index);
    }

    /// Get the value at the given index.
    ///
    /// # Panics
    /// Panics if the index refers to an unallocated page.
    pub fn get_value(&self, index: usize) -> TEntry {
        let inner = self.inner.lock().expect("EntryTable lock poisoned");
        let page_idx = index / PAGE_SIZE;
        let slot_idx = index % PAGE_SIZE;
        inner.pages[page_idx]
            .as_ref()
            .expect("accessing unallocated page")[slot_idx]
    }

    /// Set the value at the given index.
    ///
    /// # Panics
    /// Panics if the index refers to an unallocated page.
    pub fn set_value(&self, index: usize, value: TEntry) {
        let mut inner = self.inner.lock().expect("EntryTable lock poisoned");
        let page_idx = index / PAGE_SIZE;
        let slot_idx = index % PAGE_SIZE;
        inner.pages[page_idx]
            .as_mut()
            .expect("accessing unallocated page")[slot_idx] = value;
    }

    /// Get a raw pointer to the entry at the given index.
    ///
    /// # Safety
    /// The caller must ensure the index was allocated and is not freed.
    /// The pointer is valid until the table is dropped or the page is
    /// replaced (which does not happen in the current implementation).
    pub unsafe fn get_entry_ptr(&self, index: usize) -> *mut TEntry {
        let inner = self.inner.lock().expect("EntryTable lock poisoned");
        let page_idx = index / PAGE_SIZE;
        let slot_idx = index % PAGE_SIZE;
        let page = inner.pages[page_idx]
            .as_ref()
            .expect("accessing unallocated page");
        // SAFETY: page is a boxed slice that won't move; the pointer is
        // valid while the table is alive and this page exists.
        unsafe { page.as_ptr().cast_mut().add(slot_idx) }
    }
}

impl<TEntry: Copy + Default> Default for EntryTable<TEntry> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocate_and_read_write() {
        let table = EntryTable::<u64>::new();
        let idx = table.allocate();
        assert_eq!(table.get_value(idx), 0);
        table.set_value(idx, 42);
        assert_eq!(table.get_value(idx), 42);
    }

    #[test]
    fn free_and_reuse() {
        let table = EntryTable::<u64>::new();
        let idx1 = table.allocate();
        table.set_value(idx1, 100);
        table.free(idx1);

        let idx2 = table.allocate();
        // Should reuse the freed slot.
        assert_eq!(idx2, idx1);
        // Should be reinitialized.
        assert_eq!(table.get_value(idx2), 0);
    }

    #[test]
    fn multiple_pages() {
        let table = EntryTable::<u32>::new();
        let mut indices = Vec::new();
        // Allocate more than one page.
        for i in 0..1500 {
            let idx = table.allocate();
            table.set_value(idx, i as u32);
            indices.push(idx);
        }
        for (i, &idx) in indices.iter().enumerate() {
            assert_eq!(table.get_value(idx), i as u32);
        }
    }

    #[test]
    fn entry_ptr() {
        let table = EntryTable::<u64>::new();
        let idx = table.allocate();
        table.set_value(idx, 999);
        unsafe {
            let ptr = table.get_entry_ptr(idx);
            assert_eq!(*ptr, 999);
            *ptr = 1234;
        }
        assert_eq!(table.get_value(idx), 1234);
    }
}
