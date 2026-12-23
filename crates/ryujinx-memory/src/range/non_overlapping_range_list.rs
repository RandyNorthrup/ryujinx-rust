// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Sorted list of non-overlapping ranges that automatically splits on collision.
//!
//! Corresponds to C# `Ryujinx.Memory.Range.NonOverlappingRangeList`.

use parking_lot::RwLock;

use super::AddressRange;

/// Trait for items in a [`NonOverlappingRangeList`].
///
/// Items must be splittable: when a newly added range overlaps an existing one,
/// the existing item is split at the boundary.
pub trait NonOverlappingRange: AddressRange + Clone + Send + Sync {
    /// Split this range at `split_address`, returning the right half.
    /// This range is modified in-place to become the left half.
    #[must_use]
    fn split(&self, split_address: u64) -> Self;

    /// Create a new range with the given address and size.
    #[must_use]
    fn with_address_size(&self, address: u64, size: u64) -> Self;
}

/// A thread-safe sorted collection that maintains the invariant that
/// no two items overlap.
///
/// When an item is added that overlaps existing items, the existing items
/// are split or removed as needed.
pub struct NonOverlappingRangeList<T: NonOverlappingRange> {
    items: RwLock<Vec<T>>,
}

impl<T: NonOverlappingRange> Default for NonOverlappingRangeList<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: NonOverlappingRange> NonOverlappingRangeList<T> {
    /// Create an empty list.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            items: RwLock::new(Vec::new()),
        }
    }

    /// Number of items.
    #[must_use]
    pub fn count(&self) -> usize {
        self.items.read().len()
    }

    /// Add an item, splitting overlapping items as needed.
    pub fn add(&self, item: T) {
        let mut items = self.items.write();
        let addr = item.address();
        let end = item.end_address();

        // Remove fully overlapped items, split partially overlapped ones
        let mut new_items: Vec<T> = Vec::new();
        let mut inserted = false;

        for existing in items.drain(..) {
            let e_addr = existing.address();
            let e_end = existing.end_address();

            if e_end <= addr || e_addr >= end {
                // No overlap -- keep existing
                if !inserted && e_addr >= addr {
                    new_items.push(item.clone());
                    inserted = true;
                }
                new_items.push(existing);
            } else {
                // Overlap
                if e_addr < addr {
                    // Left portion survives
                    new_items.push(existing.with_address_size(e_addr, addr - e_addr));
                }
                if !inserted {
                    new_items.push(item.clone());
                    inserted = true;
                }
                if e_end > end {
                    // Right portion survives
                    new_items.push(existing.with_address_size(end, e_end - end));
                }
            }
        }

        if !inserted {
            new_items.push(item);
        }

        *items = new_items;
    }

    /// Remove ranges covering `[address, address + size)`.
    pub fn remove_range(&self, address: u64, size: u64) {
        let end = address + size;
        let mut items = self.items.write();
        let mut new_items: Vec<T> = Vec::new();

        for existing in items.drain(..) {
            let e_addr = existing.address();
            let e_end = existing.end_address();

            if e_end <= address || e_addr >= end {
                new_items.push(existing);
            } else {
                if e_addr < address {
                    new_items.push(existing.with_address_size(e_addr, address - e_addr));
                }
                if e_end > end {
                    new_items.push(existing.with_address_size(end, e_end - end));
                }
            }
        }

        *items = new_items;
    }

    /// Find all items overlapping `[address, address + size)` in O(log n + k).
    #[must_use]
    pub fn find_overlaps(&self, address: u64, size: u64) -> Vec<T> {
        let end = address.saturating_add(size);
        let items = self.items.read();
        let start_idx = items.partition_point(|i| i.end_address() <= address);
        items[start_idx..]
            .iter()
            .take_while(|i| i.address() < end)
            .cloned()
            .collect()
    }

    /// Find a single item overlapping `[address, address + size)` in O(log n).
    ///
    /// Returns the first match if multiple overlaps exist.
    /// Returns `None` if no overlap found.
    #[must_use]
    pub fn find_overlap(&self, address: u64, size: u64) -> Option<T> {
        let end = address.saturating_add(size);
        let items = self.items.read();
        let start_idx = items.partition_point(|i| i.end_address() <= address);
        items
            .get(start_idx)
            .filter(|i| i.address() < end && i.overlaps_with(address, end))
            .cloned()
    }

    /// Returns `true` if a single existing item fully contains `[address, address + size)`,
    /// in O(log n) with zero heap allocations or clones.
    #[must_use]
    pub fn contains_range(&self, address: u64, size: u64) -> bool {
        let end = address.saturating_add(size);
        let items = self.items.read();
        let start_idx = items.partition_point(|i| i.end_address() <= address);
        items
            .get(start_idx)
            .is_some_and(|i| i.address() <= address && i.end_address() >= end)
    }

    /// Invoke `f` on a shared reference to the first item overlapping
    /// `[address, address + size)` in O(log n) without cloning `T`.
    pub fn with_overlap<R>(&self, address: u64, size: u64, f: impl FnOnce(&T) -> R) -> Option<R> {
        let end = address.saturating_add(size);
        let items = self.items.read();
        let start_idx = items.partition_point(|i| i.end_address() <= address);
        items
            .get(start_idx)
            .filter(|i| i.address() < end && i.overlaps_with(address, end))
            .map(f)
    }

    /// Visit every item in sorted order while holding the shared read lock
    /// without allocating or cloning a `Vec<T>`.
    pub fn for_each(&self, mut f: impl FnMut(&T)) {
        let items = self.items.read();
        for item in items.iter() {
            f(item);
        }
    }

    /// Get a snapshot of all items.
    #[must_use]
    pub fn to_vec(&self) -> Vec<T> {
        self.items.read().clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Debug, PartialEq)]
    struct TestRegion {
        address: u64,
        size: u64,
    }

    impl AddressRange for TestRegion {
        fn address(&self) -> u64 {
            self.address
        }
        fn size(&self) -> u64 {
            self.size
        }
    }

    impl NonOverlappingRange for TestRegion {
        fn split(&self, split_address: u64) -> Self {
            Self {
                address: split_address,
                size: self.end_address() - split_address,
            }
        }
        fn with_address_size(&self, address: u64, size: u64) -> Self {
            Self { address, size }
        }
    }

    #[test]
    fn add_no_overlap() {
        let list = NonOverlappingRangeList::new();
        list.add(TestRegion {
            address: 0x1000,
            size: 0x1000,
        });
        list.add(TestRegion {
            address: 0x3000,
            size: 0x1000,
        });
        assert_eq!(list.count(), 2);
    }

    #[test]
    fn add_splits_existing() {
        let list = NonOverlappingRangeList::new();
        list.add(TestRegion {
            address: 0x1000,
            size: 0x3000,
        });
        // Add overlapping region in the middle
        list.add(TestRegion {
            address: 0x2000,
            size: 0x1000,
        });
        let items = list.to_vec();
        assert_eq!(items.len(), 3);
        assert_eq!(items[0].address, 0x1000);
        assert_eq!(items[0].size, 0x1000);
        assert_eq!(items[1].address, 0x2000);
        assert_eq!(items[1].size, 0x1000);
        assert_eq!(items[2].address, 0x3000);
        assert_eq!(items[2].size, 0x1000);
    }

    #[test]
    fn remove_range_splits() {
        let list = NonOverlappingRangeList::new();
        list.add(TestRegion {
            address: 0x1000,
            size: 0x4000,
        });
        list.remove_range(0x2000, 0x1000);
        let items = list.to_vec();
        assert_eq!(items.len(), 2);
        assert_eq!(items[0].address, 0x1000);
        assert_eq!(items[0].size, 0x1000);
        assert_eq!(items[1].address, 0x3000);
        assert_eq!(items[1].size, 0x2000);
    }

    #[test]
    fn find_overlaps() {
        let list = NonOverlappingRangeList::new();
        list.add(TestRegion {
            address: 0x1000,
            size: 0x1000,
        });
        list.add(TestRegion {
            address: 0x3000,
            size: 0x1000,
        });
        let overlaps = list.find_overlaps(0x1500, 0x2000);
        assert_eq!(overlaps.len(), 2);
    }

    #[test]
    fn default_is_empty() {
        let list = NonOverlappingRangeList::<TestRegion>::default();
        assert_eq!(list.count(), 0);
    }

    #[test]
    fn remove_entire_region() {
        let list = NonOverlappingRangeList::new();
        list.add(TestRegion {
            address: 0x1000,
            size: 0x1000,
        });
        list.remove_range(0x1000, 0x1000);
        assert_eq!(list.count(), 0);
    }

    #[test]
    fn remove_range_head() {
        let list = NonOverlappingRangeList::new();
        list.add(TestRegion {
            address: 0x1000,
            size: 0x2000,
        });
        list.remove_range(0x1000, 0x1000);
        let items = list.to_vec();
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].address, 0x2000);
        assert_eq!(items[0].size, 0x1000);
    }

    #[test]
    fn add_completely_overwrites() {
        let list = NonOverlappingRangeList::new();
        list.add(TestRegion {
            address: 0x2000,
            size: 0x1000,
        });
        // New region fully covers the existing one.
        list.add(TestRegion {
            address: 0x1000,
            size: 0x4000,
        });
        let items = list.to_vec();
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].address, 0x1000);
        assert_eq!(items[0].size, 0x4000);
    }
}
