// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Routes physical allocations and reference counting across the per-pool
//! [`KMemoryRegionManager`]s. Mirrors C# `KMemoryManager`.

use std::sync::Arc;

use super::PAGE_SIZE;
use super::region_manager::KMemoryRegionManager;

/// Owns the physical memory regions and routes work to them.
///
/// Holds the per-pool regions (application/applet/service/nv-services) and
/// dispatches reference-count updates to whichever region a physical address
/// falls in, splitting ranges that span region boundaries.
#[derive(Debug, Clone)]
pub struct KMemoryManager {
    regions: Vec<KMemoryRegionManager>,
}

impl KMemoryManager {
    /// Creates a manager owning `regions` (ordered by physical address).
    #[must_use]
    pub const fn new(regions: Vec<KMemoryRegionManager>) -> Self {
        Self { regions }
    }

    /// The physical regions.
    #[must_use]
    pub fn regions(&self) -> &[KMemoryRegionManager] {
        &self.regions
    }

    /// Mutable access to the region at `index`.
    pub fn region_mut(&mut self, index: usize) -> Option<&mut KMemoryRegionManager> {
        self.regions.get_mut(index)
    }

    /// Registers a hook invoked whenever physical pages in any region are freed
    /// back to the page heap (reference count reached zero).
    pub fn set_on_free_pages(&mut self, hook: &Arc<dyn Fn(u64, u64) + Send + Sync>) {
        for region in &mut self.regions {
            region.set_on_free_pages(Arc::clone(hook));
        }
    }

    fn region_index(&self, address: u64) -> Option<usize> {
        self.regions.iter().position(|r| r.contains(address))
    }

    /// Increments the reference count of `pages_count` pages starting at the
    /// physical `address`, spanning regions as needed.
    pub fn increment_pages_reference_count(&mut self, address: u64, pages_count: u64) {
        self.for_each_region_span(
            address,
            pages_count,
            KMemoryRegionManager::increment_pages_reference_count,
        );
    }

    /// Decrements the reference count of `pages_count` pages starting at the
    /// physical `address`, freeing pages that reach zero, spanning regions.
    pub fn decrement_pages_reference_count(&mut self, address: u64, pages_count: u64) {
        self.for_each_region_span(
            address,
            pages_count,
            KMemoryRegionManager::decrement_pages_reference_count,
        );
    }

    /// Walks `[address, address + pages_count)` region by region, applying `op`
    /// to the slice of pages that falls in each region.
    fn for_each_region_span(
        &mut self,
        mut address: u64,
        mut pages_count: u64,
        op: fn(&mut KMemoryRegionManager, u64, u64),
    ) {
        while pages_count != 0 {
            let Some(index) = self.region_index(address) else {
                break;
            };
            let region = &mut self.regions[index];
            let count = pages_count.min(region.page_offset_from_end(address));
            if count == 0 {
                break;
            }
            op(region, address, count);
            pages_count -= count;
            address += count * PAGE_SIZE;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::KMemoryManager;
    use crate::memory::PAGE_SIZE;
    use crate::memory::region_manager::KMemoryRegionManager;

    #[test]
    fn routes_refcount_across_region_boundary() {
        // Two adjacent 4-page regions.
        let r0 = KMemoryRegionManager::new(0x8000_0000, 0x4000);
        let r1 = KMemoryRegionManager::new(0x8000_4000, 0x4000);
        let mut mgr = KMemoryManager::new(vec![r0, r1]);

        // Allocate all pages in each so they are referenced once.
        let l0 = mgr.region_mut(0).unwrap().allocate_pages(4).unwrap();
        let l1 = mgr.region_mut(1).unwrap().allocate_pages(4).unwrap();
        assert_eq!(l0.pages_count() + l1.pages_count(), 8);
        assert_eq!(mgr.regions()[0].free_pages_count(), 0);
        assert_eq!(mgr.regions()[1].free_pages_count(), 0);

        // Decrement a span crossing the boundary: last 2 of r0 + first 2 of r1.
        mgr.decrement_pages_reference_count(0x8000_2000, 4);
        assert_eq!(mgr.regions()[0].free_pages_count(), 2);
        assert_eq!(mgr.regions()[1].free_pages_count(), 2);
        assert_eq!(PAGE_SIZE, 0x1000);
    }
}
