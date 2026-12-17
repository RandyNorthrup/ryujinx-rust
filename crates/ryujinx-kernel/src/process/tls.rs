// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Thread-local-storage slot allocation. Mirrors C# `KTlsPageManager`.
//!
//! Each thread gets a 0x200-byte TLS slot. Slots are packed into 0x1000-byte TLS
//! pages (8 per page); when all pages are full a new TLS page must be mapped and
//! handed to [`KTlsPageManager::add_page`].

use crate::memory::PAGE_SIZE;

/// Size of one thread's TLS region.
pub const TLS_ENTRY_SIZE: u64 = 0x200;
/// Number of TLS slots per page.
pub const ENTRIES_PER_PAGE: usize = (PAGE_SIZE / TLS_ENTRY_SIZE) as usize;

#[derive(Debug, Clone)]
struct TlsPage {
    base: u64,
    used: [bool; ENTRIES_PER_PAGE],
}

/// Allocates TLS slots within the process's TLS pages.
#[derive(Debug, Clone, Default)]
pub struct KTlsPageManager {
    pages: Vec<TlsPage>,
}

impl KTlsPageManager {
    /// Creates an empty TLS manager (no pages yet).
    #[must_use]
    pub const fn new() -> Self {
        Self { pages: Vec::new() }
    }

    /// Registers a freshly-mapped, page-aligned TLS page at `base`.
    pub fn add_page(&mut self, base: u64) {
        self.pages.push(TlsPage {
            base,
            used: [false; ENTRIES_PER_PAGE],
        });
    }

    /// Number of TLS pages.
    #[must_use]
    pub fn page_count(&self) -> usize {
        self.pages.len()
    }

    /// Allocates a free TLS slot, returning its address, or `None` if every page
    /// is full (the caller should map a new page via [`Self::add_page`] first).
    pub fn allocate(&mut self) -> Option<u64> {
        for page in &mut self.pages {
            if let Some(slot) = page.used.iter().position(|&u| !u) {
                page.used[slot] = true;
                return Some(page.base + slot as u64 * TLS_ENTRY_SIZE);
            }
        }
        None
    }

    /// Frees the TLS slot at `address`, returning `true` if it was allocated.
    pub fn free(&mut self, address: u64) -> bool {
        for page in &mut self.pages {
            if address >= page.base && address < page.base + PAGE_SIZE {
                let slot = ((address - page.base) / TLS_ENTRY_SIZE) as usize;
                if let Some(used) = page.used.get_mut(slot) {
                    let was = *used;
                    *used = false;
                    return was;
                }
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::{ENTRIES_PER_PAGE, KTlsPageManager, TLS_ENTRY_SIZE};

    #[test]
    fn allocates_and_frees_slots() {
        let mut mgr = KTlsPageManager::new();
        assert_eq!(mgr.allocate(), None); // no pages yet
        mgr.add_page(0x1000_0000);

        let a = mgr.allocate().unwrap();
        let b = mgr.allocate().unwrap();
        assert_eq!(a, 0x1000_0000);
        assert_eq!(b, 0x1000_0000 + TLS_ENTRY_SIZE);

        assert!(mgr.free(a));
        assert!(!mgr.free(a)); // already free
        // Freed slot is reused.
        assert_eq!(mgr.allocate(), Some(0x1000_0000));
    }

    #[test]
    fn exhausts_page_then_needs_another() {
        let mut mgr = KTlsPageManager::new();
        mgr.add_page(0x2000_0000);
        for _ in 0..ENTRIES_PER_PAGE {
            assert!(mgr.allocate().is_some());
        }
        assert_eq!(mgr.allocate(), None); // page full
        mgr.add_page(0x2000_1000);
        assert_eq!(mgr.allocate(), Some(0x2000_1000));
        assert_eq!(mgr.page_count(), 2);
    }
}
