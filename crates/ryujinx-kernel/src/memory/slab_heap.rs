// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! A free-list allocator for fixed-size kernel objects backed by a physical
//! memory range. Mirrors C# `KSlabHeap`.

use std::collections::VecDeque;

/// Hands out fixed-size physical-address slots from a contiguous range.
#[derive(Debug, Clone)]
pub struct KSlabHeap {
    items: VecDeque<u64>,
}

impl KSlabHeap {
    /// Builds a slab heap of `size / item_size` slots starting at physical
    /// address `pa`.
    #[must_use]
    pub fn new(pa: u64, item_size: u64, size: u64) -> Self {
        let items_count = size.checked_div(item_size).unwrap_or(0);
        let mut items = VecDeque::with_capacity(usize::try_from(items_count).unwrap_or(0));
        let mut address = pa;
        for _ in 0..items_count {
            items.push_back(address);
            address += item_size;
        }
        Self { items }
    }

    /// Number of free slots remaining.
    #[must_use]
    pub fn count(&self) -> usize {
        self.items.len()
    }

    /// Takes a free slot, or `None` if the heap is exhausted.
    pub fn try_get_item(&mut self) -> Option<u64> {
        self.items.pop_front()
    }

    /// Returns a slot to the heap (made available first, as in C#).
    pub fn free(&mut self, pa: u64) {
        self.items.push_front(pa);
    }
}

#[cfg(test)]
mod tests {
    use super::KSlabHeap;

    #[test]
    fn hands_out_and_reclaims_slots() {
        let mut heap = KSlabHeap::new(0x1000, 0x100, 0x400); // 4 slots
        assert_eq!(heap.count(), 4);

        let a = heap.try_get_item().unwrap();
        let b = heap.try_get_item().unwrap();
        assert_eq!(a, 0x1000);
        assert_eq!(b, 0x1100);
        assert_eq!(heap.count(), 2);

        heap.free(a);
        // Freed slot is handed back out first.
        assert_eq!(heap.try_get_item(), Some(0x1000));
    }

    #[test]
    fn exhaustion_returns_none() {
        let mut heap = KSlabHeap::new(0, 0x10, 0x20); // 2 slots
        assert!(heap.try_get_item().is_some());
        assert!(heap.try_get_item().is_some());
        assert!(heap.try_get_item().is_none());
    }
}
