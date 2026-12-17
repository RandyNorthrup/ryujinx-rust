// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Sorted collection of overlapping address ranges.
//!
//! Corresponds to C# `Ryujinx.Memory.Range.RangeList`.

use parking_lot::RwLock;

use super::AddressRange;

/// Trait for items stored in a [`RangeList`].
pub trait RangeItem: AddressRange + Clone + Send + Sync {}

/// A thread-safe sorted list of address ranges that may overlap.
///
/// Uses binary search for O(log n) lookup and a contiguous `Vec` for
/// cache-friendly iteration.
pub struct RangeList<T: RangeItem> {
    items: RwLock<Vec<T>>,
}

impl<T: RangeItem> Default for RangeList<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: RangeItem> RangeList<T> {
    /// Create an empty range list.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            items: RwLock::new(Vec::new()),
        }
    }

    /// Number of items in the list.
    #[must_use]
    pub fn count(&self) -> usize {
        self.items.read().len()
    }

    /// Add an item, maintaining sorted order by address.
    pub fn add(&self, item: T) {
        let mut items = self.items.write();
        let addr = item.address();
        let pos = items.partition_point(|i| i.address() < addr);
        items.insert(pos, item);
    }

    /// Remove the first item matching by address and size.
    pub fn remove(&self, item: &T) -> bool {
        let mut items = self.items.write();
        let addr = item.address();
        let size = item.size();
        items
            .iter()
            .position(|i| i.address() == addr && i.size() == size)
            .is_some_and(|pos| {
                items.remove(pos);
                true
            })
    }

    /// Find all items overlapping `[address, address + size)`.
    #[must_use]
    pub fn find_overlaps(&self, address: u64, size: u64) -> Vec<T> {
        let end = address + size;
        let items = self.items.read();

        // Find starting point via binary search
        let start_idx = items.partition_point(|i| i.end_address() <= address);

        items[start_idx..]
            .iter()
            .take_while(|i| i.address() < end)
            .filter(|i| i.overlaps_with(address, end))
            .cloned()
            .collect()
    }

    /// Find the first item overlapping `[address, address + size)`.
    #[must_use]
    pub fn find_overlap(&self, address: u64, size: u64) -> Option<T> {
        let end = address + size;
        let items = self.items.read();
        let start_idx = items.partition_point(|i| i.end_address() <= address);

        items[start_idx..]
            .iter()
            .take_while(|i| i.address() < end)
            .find(|i| i.overlaps_with(address, end))
            .cloned()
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
    struct TestRange {
        address: u64,
        size: u64,
    }

    impl AddressRange for TestRange {
        fn address(&self) -> u64 {
            self.address
        }
        fn size(&self) -> u64 {
            self.size
        }
    }

    impl RangeItem for TestRange {}

    #[test]
    fn add_and_count() {
        let list = RangeList::new();
        list.add(TestRange {
            address: 0x1000,
            size: 0x1000,
        });
        list.add(TestRange {
            address: 0x3000,
            size: 0x1000,
        });
        assert_eq!(list.count(), 2);
    }

    #[test]
    fn sorted_order() {
        let list = RangeList::new();
        list.add(TestRange {
            address: 0x3000,
            size: 0x1000,
        });
        list.add(TestRange {
            address: 0x1000,
            size: 0x1000,
        });
        let items = list.to_vec();
        assert_eq!(items[0].address, 0x1000);
        assert_eq!(items[1].address, 0x3000);
    }

    #[test]
    fn find_overlaps() {
        let list = RangeList::new();
        list.add(TestRange {
            address: 0x1000,
            size: 0x2000,
        });
        list.add(TestRange {
            address: 0x2000,
            size: 0x2000,
        });
        list.add(TestRange {
            address: 0x5000,
            size: 0x1000,
        });

        let overlaps = list.find_overlaps(0x1500, 0x1000);
        assert_eq!(overlaps.len(), 2);
    }

    #[test]
    fn find_no_overlap() {
        let list = RangeList::new();
        list.add(TestRange {
            address: 0x1000,
            size: 0x1000,
        });
        let overlaps = list.find_overlaps(0x2000, 0x1000);
        assert_eq!(overlaps, [] as [TestRange; 0]);
    }

    #[test]
    fn remove_item() {
        let list = RangeList::new();
        let item = TestRange {
            address: 0x1000,
            size: 0x1000,
        };
        list.add(item.clone());
        assert_eq!(list.count(), 1);
        assert!(list.remove(&item));
        assert_eq!(list.count(), 0);
    }

    #[test]
    fn remove_nonexistent() {
        let list = RangeList::new();
        let item = TestRange {
            address: 0x1000,
            size: 0x1000,
        };
        assert!(!list.remove(&item));
    }

    #[test]
    fn find_overlap_single() {
        let list = RangeList::new();
        list.add(TestRange {
            address: 0x1000,
            size: 0x2000,
        });
        list.add(TestRange {
            address: 0x5000,
            size: 0x1000,
        });
        let found = list.find_overlap(0x2000, 0x1000);
        assert!(found.is_some());
        assert_eq!(found.unwrap().address, 0x1000);
    }

    #[test]
    fn find_overlap_none() {
        let list = RangeList::new();
        list.add(TestRange {
            address: 0x1000,
            size: 0x1000,
        });
        assert!(list.find_overlap(0x3000, 0x1000).is_none());
    }

    #[test]
    fn default_is_empty() {
        let list = RangeList::<TestRange>::default();
        assert_eq!(list.count(), 0);
    }

    #[test]
    fn to_vec_snapshot() {
        let list = RangeList::new();
        list.add(TestRange {
            address: 0x1000,
            size: 0x100,
        });
        let snap = list.to_vec();
        assert_eq!(snap.len(), 1);
        list.add(TestRange {
            address: 0x2000,
            size: 0x100,
        });
        // Snapshot should NOT reflect the second add.
        assert_eq!(snap.len(), 1);
        assert_eq!(list.count(), 2);
    }
}
