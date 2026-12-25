// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Manages physical page allocation for one memory pool. Mirrors C#
//! `KMemoryRegionManager`.
//!
//! Wraps a [`KPageHeap`] buddy allocator with a per-page reference count so a
//! physical page is only returned to the heap when its last mapping is dropped.
//!
//! Page offsets index a `Vec<u16>` bounded by the region size, so the
//! `usize`/`u64` conversions cannot truncate in practice.
#![allow(clippy::cast_possible_truncation)]

use std::fmt;
use std::sync::Arc;

use ryujinx_horizon_common::{Result as ResultCode, kernel_result};

use super::PAGE_SIZE;
use super::page_heap::KPageHeap;
use super::page_list::KPageList;

/// Callback invoked with `(physical_address, pages_count)` when physical pages
/// reach zero kernel references and return to the free page heap.
#[derive(Clone)]
struct FreePagesHook(Arc<dyn Fn(u64, u64) + Send + Sync>);

impl fmt::Debug for FreePagesHook {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("FreePagesHook(..)")
    }
}

/// Allocates physical pages for a single memory pool, tracking per-page
/// reference counts.
#[derive(Debug, Clone)]
pub struct KMemoryRegionManager {
    page_heap: KPageHeap,
    page_reference_counts: Vec<u16>,
    address: u64,
    size: u64,
    on_free_pages: Option<FreePagesHook>,
}

impl KMemoryRegionManager {
    /// Creates a manager for the physical range `[address, address + size)`,
    /// with all pages initially free.
    #[must_use]
    pub fn new(address: u64, size: u64) -> Self {
        let pages = size / PAGE_SIZE;
        let mut page_heap = KPageHeap::new(address, size);
        page_heap.free(address, pages);
        Self {
            page_heap,
            page_reference_counts: vec![0u16; pages as usize],
            address,
            size,
            on_free_pages: None,
        }
    }

    /// Registers a hook invoked whenever physical pages are returned to the
    /// free heap after their last kernel reference drops (used on Linux to
    /// punch holes in the guest DRAM `memfd` and release `shmem-rss`).
    pub fn set_on_free_pages(&mut self, hook: Arc<dyn Fn(u64, u64) + Send + Sync>) {
        self.on_free_pages = Some(FreePagesHook(hook));
    }

    /// Region start address.
    #[must_use]
    pub const fn address(&self) -> u64 {
        self.address
    }

    /// One-past-the-end address of the region.
    #[must_use]
    pub const fn end_addr(&self) -> u64 {
        self.address + self.size
    }

    /// Number of free pages in the region.
    #[must_use]
    pub fn free_pages_count(&self) -> u64 {
        self.page_heap.free_pages_count()
    }

    /// Allocates `pages_count` (possibly non-contiguous) pages, returning the
    /// page list and bumping each page's reference count.
    ///
    /// # Errors
    ///
    /// Returns [`kernel_result::OUT_OF_MEMORY`] if the region cannot satisfy the
    /// request.
    pub fn allocate_pages(&mut self, pages_count: u64) -> Result<KPageList, ResultCode> {
        if pages_count == 0 {
            return Ok(KPageList::new());
        }
        let list = self.allocate_pages_impl(pages_count, false)?;
        for node in list.nodes() {
            self.increment_pages_reference_count(node.address, node.pages_count);
        }
        Ok(list)
    }

    fn allocate_pages_impl(
        &mut self,
        mut pages_count: u64,
        random: bool,
    ) -> Result<KPageList, ResultCode> {
        let mut list = KPageList::new();
        let Some(heap_index) = KPageHeap::block_index(pages_count) else {
            return Err(kernel_result::OUT_OF_MEMORY);
        };

        for index in (0..=heap_index).rev() {
            let pages_per_alloc = KPageHeap::block_pages_count(index);
            while pages_count >= pages_per_alloc {
                let block = self.page_heap.allocate_block(index, random);
                if block == 0 {
                    break;
                }
                list.add_range(block, pages_per_alloc);
                pages_count -= pages_per_alloc;
            }
        }

        if pages_count != 0 {
            self.free_page_list(&list);
            return Err(kernel_result::OUT_OF_MEMORY);
        }
        Ok(list)
    }

    /// Allocates `pages_count` physically contiguous pages, returning the
    /// address or 0 on failure.
    pub fn allocate_pages_contiguous(&mut self, pages_count: u64) -> u64 {
        if pages_count == 0 {
            return 0;
        }
        let Some(heap_index) = KPageHeap::aligned_block_index(pages_count, 1) else {
            return 0;
        };
        let block = self.page_heap.allocate_block(heap_index, false);
        if block == 0 {
            return 0;
        }
        let allocated_pages = KPageHeap::block_pages_count(heap_index);
        if allocated_pages > pages_count {
            self.page_heap.free(
                block + pages_count * PAGE_SIZE,
                allocated_pages - pages_count,
            );
        }
        self.increment_pages_reference_count(block, pages_count);
        block
    }

    /// Returns every page in `list` to the heap (without touching reference
    /// counts).
    pub fn free_page_list(&mut self, list: &KPageList) {
        for node in list.nodes() {
            self.free_pages(node.address, node.pages_count);
        }
    }

    /// Returns `pages_count` pages at `address` to the heap.
    pub fn free_pages(&mut self, address: u64, pages_count: u64) {
        self.page_heap.free(address, pages_count);
        if pages_count > 0 {
            if let Some(ref hook) = self.on_free_pages {
                (hook.0)(address, pages_count);
            }
        }
    }

    /// Increments the reference count of each page in the range.
    pub fn increment_pages_reference_count(&mut self, address: u64, pages_count: u64) {
        let start = self.page_offset(address);
        for index in start..start + pages_count {
            let counter = &mut self.page_reference_counts[index as usize];
            *counter = counter.saturating_add(1);
        }
    }

    /// Decrements the reference count of each page in the range, returning any
    /// page whose count reaches zero to the heap.
    pub fn decrement_pages_reference_count(&mut self, address: u64, pages_count: u64) {
        let start = self.page_offset(address);
        let end = start + pages_count;

        let mut free_base = 0u64;
        let mut free_count = 0u64;
        let mut index = start;
        while index < end {
            let counter = &mut self.page_reference_counts[index as usize];
            *counter = counter.saturating_sub(1);
            let reached_zero = *counter == 0;

            if reached_zero {
                if free_count == 0 {
                    free_base = index;
                }
                free_count += 1;
            } else if free_count != 0 {
                let addr = self.address + free_base * PAGE_SIZE;
                self.free_pages(addr, free_count);
                free_count = 0;
            }
            index += 1;
        }

        if free_count != 0 {
            let addr = self.address + free_base * PAGE_SIZE;
            self.free_pages(addr, free_count);
        }
    }

    const fn page_offset(&self, address: u64) -> u64 {
        (address - self.address) / PAGE_SIZE
    }

    /// Number of pages from `address` to the end of the region.
    #[must_use]
    pub const fn page_offset_from_end(&self, address: u64) -> u64 {
        (self.end_addr() - address) / PAGE_SIZE
    }

    /// `true` if `address` lies within this region.
    #[must_use]
    pub const fn contains(&self, address: u64) -> bool {
        address >= self.address && address < self.end_addr()
    }
}

#[cfg(test)]
mod tests {
    use super::KMemoryRegionManager;
    use crate::memory::PAGE_SIZE;

    const BASE: u64 = 0x8000_0000;

    #[test]
    fn allocate_tracks_refcount_and_frees_on_last_drop() {
        let size = 16 * 1024 * 1024;
        let mut mgr = KMemoryRegionManager::new(BASE, size);
        let total = size / PAGE_SIZE;
        assert_eq!(mgr.free_pages_count(), total);

        let list = mgr.allocate_pages(10).unwrap();
        assert_eq!(list.pages_count(), 10);
        assert_eq!(mgr.free_pages_count(), total - 10);

        // Bump the refcount: one decrement should not free the pages yet.
        for node in list.nodes() {
            mgr.increment_pages_reference_count(node.address, node.pages_count);
        }
        for node in list.nodes() {
            mgr.decrement_pages_reference_count(node.address, node.pages_count);
        }
        assert_eq!(mgr.free_pages_count(), total - 10, "still referenced");

        // Final decrement frees them.
        for node in list.nodes() {
            mgr.decrement_pages_reference_count(node.address, node.pages_count);
        }
        assert_eq!(mgr.free_pages_count(), total);
    }

    #[test]
    fn contiguous_allocation_is_contiguous() {
        let size = 8 * 1024 * 1024;
        let mut mgr = KMemoryRegionManager::new(BASE, size);
        let addr = mgr.allocate_pages_contiguous(5);
        assert_ne!(addr, 0);
        assert_eq!(addr & (PAGE_SIZE - 1), 0);
        assert_eq!(mgr.free_pages_count(), size / PAGE_SIZE - 5);
    }

    #[test]
    fn out_of_memory_when_exhausted() {
        let size = 0x4000; // 4 pages
        let mut mgr = KMemoryRegionManager::new(BASE, size);
        assert!(mgr.allocate_pages(100).is_err());
    }
}
