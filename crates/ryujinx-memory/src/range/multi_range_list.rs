// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Collection of items identified by multi-ranges.
//!
//! Corresponds to C# `Ryujinx.Memory.Range.MultiRangeList`.

use super::multi_range::MultiRange;

/// Trait for items stored in a [`MultiRangeList`].
pub trait MultiRangeItem: Clone + Send + Sync {
    /// The multi-range identifying this item.
    fn range(&self) -> &MultiRange;
    /// The base address of the first sub-range.
    fn base_address(&self) -> u64 {
        self.range().base_address()
    }
}

/// A collection of items indexed by non-contiguous address ranges.
///
/// Uses a simple linear scan with overlap checks.
/// For performance-critical paths with many items, consider an interval tree.
pub struct MultiRangeList<T: MultiRangeItem> {
    items: Vec<T>,
}

impl<T: MultiRangeItem> Default for MultiRangeList<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: MultiRangeItem> MultiRangeList<T> {
    /// Create an empty list.
    #[must_use]
    pub const fn new() -> Self {
        Self { items: Vec::new() }
    }

    /// Add an item.
    pub fn add(&mut self, item: T) {
        self.items.push(item);
    }

    /// Remove an item by reference equality on its range.
    pub fn remove(&mut self, item: &T) -> bool
    where
        T: PartialEq,
    {
        if let Some(pos) = self.items.iter().position(|i| i == item) {
            self.items.remove(pos);
            true
        } else {
            false
        }
    }

    /// Find all items whose multi-range overlaps `[address, address + size)`.
    #[must_use]
    pub fn find_overlaps_range(&self, address: u64, size: u64) -> Vec<T> {
        let query = MultiRange::single(address, size);
        self.items
            .iter()
            .filter(|i| i.range().overlaps_with(&query))
            .cloned()
            .collect()
    }

    /// Find all items whose multi-range overlaps any sub-range of `range`.
    #[must_use]
    pub fn find_overlaps_multi(&self, range: &MultiRange) -> Vec<T> {
        self.items
            .iter()
            .filter(|i| i.range().overlaps_with(range))
            .cloned()
            .collect()
    }

    /// Number of items.
    #[must_use]
    pub fn count(&self) -> usize {
        self.items.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::range::MemoryRange;

    #[derive(Clone, Debug, PartialEq)]
    struct TestItem {
        range: MultiRange,
        value: u32,
    }

    impl MultiRangeItem for TestItem {
        fn range(&self) -> &MultiRange {
            &self.range
        }
    }

    #[test]
    fn add_and_find() {
        let mut list = MultiRangeList::new();
        list.add(TestItem {
            range: MultiRange::single(0x1000, 0x2000),
            value: 1,
        });
        list.add(TestItem {
            range: MultiRange::single(0x5000, 0x1000),
            value: 2,
        });

        let overlaps = list.find_overlaps_range(0x2000, 0x1000);
        assert_eq!(overlaps.len(), 1);
        assert_eq!(overlaps[0].value, 1);
    }

    #[test]
    fn find_multi_range_overlap() {
        let mut list = MultiRangeList::new();
        list.add(TestItem {
            range: MultiRange::new(vec![
                MemoryRange::new(0x1000, 0x1000),
                MemoryRange::new(0x5000, 0x1000),
            ]),
            value: 1,
        });

        let overlaps = list.find_overlaps_range(0x5500, 0x100);
        assert_eq!(overlaps.len(), 1);
    }

    #[test]
    fn remove_item() {
        let mut list = MultiRangeList::new();
        let item = TestItem {
            range: MultiRange::single(0x1000, 0x1000),
            value: 42,
        };
        list.add(item.clone());
        assert_eq!(list.count(), 1);
        assert!(list.remove(&item));
        assert_eq!(list.count(), 0);
    }

    #[test]
    fn remove_nonexistent() {
        let mut list = MultiRangeList::new();
        list.add(TestItem {
            range: MultiRange::single(0x1000, 0x1000),
            value: 1,
        });
        let other = TestItem {
            range: MultiRange::single(0x5000, 0x1000),
            value: 2,
        };
        assert!(!list.remove(&other));
        assert_eq!(list.count(), 1);
    }

    #[test]
    fn find_overlaps_multi() {
        let mut list = MultiRangeList::new();
        list.add(TestItem {
            range: MultiRange::single(0x1000, 0x1000),
            value: 1,
        });
        list.add(TestItem {
            range: MultiRange::single(0x5000, 0x1000),
            value: 2,
        });
        let query = MultiRange::single(0x1500, 0x100);
        let results = list.find_overlaps_multi(&query);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].value, 1);
    }

    #[test]
    fn default_is_empty() {
        let list = MultiRangeList::<TestItem>::default();
        assert_eq!(list.count(), 0);
    }
}
