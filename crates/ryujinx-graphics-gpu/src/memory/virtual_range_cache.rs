// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Virtual range cache -- caches GPU VA -> physical address translations
//! to avoid repeated page table walks.
//!
//! Corresponds to C# `Ryujinx.Graphics.Gpu.Memory.VirtualRangeCache`.

use std::sync::atomic::{AtomicBool, Ordering};

use crossbeam::queue::SegQueue;
use ryujinx_memory::range::{
    AddressRange, MultiRange, NonOverlappingRange, NonOverlappingRangeList,
};

use super::buffer_cache::SPARSE_BUFFER_ALIGNMENT_SIZE;
use super::memory_manager::{MemoryManager, PTE_UNMAPPED};

// ---------------------------------------------------------------------------
// VirtualRange
// ---------------------------------------------------------------------------

/// A cached GPU virtual memory range with its physical mapping.
#[derive(Clone)]
struct VirtualRange {
    /// GPU virtual address.
    address: u64,
    /// Size in bytes.
    size: u64,
    /// Physical regions the virtual range maps to.
    range: MultiRange,
}

impl VirtualRange {
    const fn new(address: u64, size: u64, range: MultiRange) -> Self {
        Self {
            address,
            size,
            range,
        }
    }
}

impl AddressRange for VirtualRange {
    fn address(&self) -> u64 {
        self.address
    }
    fn size(&self) -> u64 {
        self.size
    }
}

impl NonOverlappingRange for VirtualRange {
    fn split(&self, _split_address: u64) -> Self {
        panic!("VirtualRange cannot be split");
    }
    fn with_address_size(&self, _address: u64, _size: u64) -> Self {
        panic!("VirtualRange cannot be resized in place");
    }
}

// ---------------------------------------------------------------------------
// VirtualRangeCache
// ---------------------------------------------------------------------------

/// Caches GPU virtual address -> physical address mappings.
///
/// Defers unmap processing to the next lookup to avoid locking during
/// unmap event handling.
pub struct VirtualRangeCache {
    /// Memory manager for page table translation.
    memory_manager: MemoryManager,
    /// Cached virtual ranges.
    virtual_ranges: NonOverlappingRangeList<VirtualRange>,
    /// Deferred unmap queue (address, size).
    deferred_unmaps: SegQueue<(u64, u64)>,
    /// Whether deferred unmaps are pending.
    has_deferred_unmaps: AtomicBool,
}

impl VirtualRangeCache {
    /// Create a new virtual range cache.
    #[must_use]
    pub const fn new(memory_manager: MemoryManager) -> Self {
        Self {
            memory_manager,
            virtual_ranges: NonOverlappingRangeList::new(),
            deferred_unmaps: SegQueue::new(),
            has_deferred_unmaps: AtomicBool::new(false),
        }
    }

    /// Queue an unmap for deferred processing.
    ///
    /// Called from unmap event handlers. The actual removal happens on next
    /// `try_get_or_add_range` call.
    pub fn enqueue_unmap(&self, address: u64, size: u64) {
        self.deferred_unmaps.push((address, size));
        self.has_deferred_unmaps.store(true, Ordering::Release);
    }

    /// Try to get a cached physical range, or create and cache a new one.
    ///
    /// Returns `(found, range)` where `found` is true if a cached range
    /// was reused (no new translation needed).
    pub fn try_get_or_add_range(&self, gpu_va: u64, size: u64) -> (bool, MultiRange) {
        // Process deferred unmaps.
        if self.has_deferred_unmaps.swap(false, Ordering::Acquire) {
            while let Some((addr, sz)) = self.deferred_unmaps.pop() {
                self.virtual_ranges.remove_range(addr, sz);
            }
        }

        let original_va = gpu_va;
        let overlaps = self.virtual_ranges.find_overlaps(gpu_va, size);

        if overlaps.is_empty() {
            // No overlap -- create new.
            let range = self.memory_manager.get_physical_regions(gpu_va, size);
            self.virtual_ranges
                .add(VirtualRange::new(gpu_va, size, range.clone()));

            let range = ensure_sparse_aligned(range, size);
            (false, range)
        } else {
            let first = &overlaps[0];
            let last = &overlaps[overlaps.len() - 1];
            let end_address = gpu_va + size;

            if first.address() > gpu_va || first.end_address() < end_address {
                // Existing range doesn't fully cover -- extend.
                let new_va = gpu_va.min(first.address());
                let new_end = end_address.max(last.end_address());

                // Remove all overlapping ranges.
                self.virtual_ranges
                    .remove_range(first.address(), last.end_address() - first.address());

                let new_size = new_end - new_va;
                let new_range = self.memory_manager.get_physical_regions(new_va, new_size);

                self.virtual_ranges
                    .add(VirtualRange::new(new_va, new_size, new_range.clone()));

                let sliced = new_range.slice(original_va - new_va, size);
                let range = ensure_sparse_aligned(sliced, size);
                (false, range)
            } else {
                // Fully contained in existing range.
                let found = first.range.count() == 1 || is_sparse_aligned(&first.range);
                let sliced = first.range.slice(gpu_va - first.address(), size);
                let range = ensure_sparse_aligned(sliced, size);
                (found, range)
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Sparse alignment helpers
// ---------------------------------------------------------------------------

/// Check if a multi-range is properly aligned for sparse buffer mapping.
///
/// All sub-ranges must be 64KB aligned (first address can be misaligned at
/// start, last size can be misaligned at end).
fn is_sparse_aligned(range: &MultiRange) -> bool {
    let count = range.count();
    if count == 1 {
        return (range.get_sub_range(0).address() & (SPARSE_BUFFER_ALIGNMENT_SIZE - 1)) == 0;
    }

    let mask = SPARSE_BUFFER_ALIGNMENT_SIZE - 1;
    for i in 0..count {
        let sub = range.get_sub_range(i);

        // Check address alignment (skip first sub-range).
        if i > 0 && sub.address() != PTE_UNMAPPED && (sub.address() & mask) != 0 {
            return false;
        }

        // Check size alignment (skip last sub-range).
        if i < count - 1 && (sub.size() & mask) != 0 {
            return false;
        }
    }

    true
}

/// If range isn't sparse-aligned, collapse to single range from first sub-range.
fn ensure_sparse_aligned(range: MultiRange, size: u64) -> MultiRange {
    if is_sparse_aligned(&range) {
        range
    } else {
        MultiRange::single(range.get_sub_range(0).address(), size)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::memory_manager::{PAGE_SIZE, PhysicalMemoryOps};
    use crate::memory::pte_kind::PteKind;

    struct MockPhysical;

    impl PhysicalMemoryOps for MockPhysical {
        fn read(&self, _pa: u64, data: &mut [u8]) {
            data.fill(0);
        }
        fn read_tracked(&self, pa: u64, data: &mut [u8]) {
            self.read(pa, data);
        }
        fn get_span(&self, _pa: u64, size: usize, _tracked: bool) -> Vec<u8> {
            vec![0u8; size]
        }
        fn write(&self, _pa: u64, _data: &[u8]) {}
        fn write_tracked_resource(&self, _pa: u64, _data: &[u8]) {}
        fn write_untracked(&self, _pa: u64, _data: &[u8]) {}
        fn write_with_redundancy_check(&self, _pa: u64, _data: &[u8]) -> bool {
            true
        }
        fn is_mapped(&self, _pa: u64) -> bool {
            true
        }
    }

    fn make_cache() -> VirtualRangeCache {
        let mm = MemoryManager::new(Box::new(MockPhysical));
        // Map some pages: GPU VA 0x0 -> PA 0x1000, etc.
        mm.map(0x1000, 0x0, PAGE_SIZE * 4, PteKind::Pitch);
        VirtualRangeCache::new(mm)
    }

    #[test]
    fn create_new_range() {
        let cache = make_cache();
        let (found, range) = cache.try_get_or_add_range(0x0, PAGE_SIZE);
        assert!(!found);
        assert_eq!(range.total_size(), PAGE_SIZE);
    }

    #[test]
    fn cache_hit_returns_found() {
        let cache = make_cache();
        let _ = cache.try_get_or_add_range(0x0, PAGE_SIZE);
        let (found, _) = cache.try_get_or_add_range(0x0, PAGE_SIZE);
        assert!(found);
    }

    #[test]
    fn extending_range_returns_not_found() {
        let cache = make_cache();
        let _ = cache.try_get_or_add_range(0x0, PAGE_SIZE);
        // Extend beyond cached range.
        let (found, range) = cache.try_get_or_add_range(0x0, PAGE_SIZE * 2);
        assert!(!found);
        assert_eq!(range.total_size(), PAGE_SIZE * 2);
    }

    #[test]
    fn deferred_unmap_removes_range() {
        let cache = make_cache();
        let _ = cache.try_get_or_add_range(0x0, PAGE_SIZE);
        cache.enqueue_unmap(0x0, PAGE_SIZE);
        // Next lookup processes unmap.
        let (found, _) = cache.try_get_or_add_range(0x0, PAGE_SIZE);
        assert!(!found); // Should create new, not find cached.
    }

    #[test]
    fn is_sparse_aligned_single_aligned() {
        let range = MultiRange::single(0x10000, 0x10000);
        assert!(is_sparse_aligned(&range));
    }

    #[test]
    fn is_sparse_aligned_single_unaligned() {
        let range = MultiRange::single(0x10001, 0x10000);
        assert!(!is_sparse_aligned(&range));
    }
}
