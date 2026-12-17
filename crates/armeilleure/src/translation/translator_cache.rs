// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Cache of translated guest functions keyed by guest address.
//!
//! Wraps a [`BTreeMap`] with a [`RwLock`] for concurrent read-heavy access.
//! The C# version uses a custom interval tree for range-overlap queries;
//! this implementation uses a sorted map and linear scan for overlaps,
//! which is simpler and sufficient for the expected function counts.
//! A full interval tree can be substituted later if profiling demands it.

use std::collections::BTreeMap;
use std::sync::RwLock;

/// A thread-safe cache mapping guest address ranges to values.
///
/// Supports concurrent readers with exclusive writers via [`RwLock`].
pub struct TranslatorCache<V> {
    inner: RwLock<CacheInner<V>>,
}

struct CacheInner<V> {
    /// Map from start address to (end address, value).
    entries: BTreeMap<u64, (u64, V)>,
}

impl<V> TranslatorCache<V> {
    /// Create an empty translator cache.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            inner: RwLock::new(CacheInner {
                entries: BTreeMap::new(),
            }),
        }
    }

    /// Number of entries in the cache.
    #[must_use]
    pub fn count(&self) -> usize {
        self.inner.read().expect("poisoned lock").entries.len()
    }
}

impl<V: Clone> TranslatorCache<V> {
    /// Insert or update a function at `[address, address + size)`.
    ///
    /// Returns `true` if a new entry was inserted, `false` if updated.
    pub fn add_or_update(&self, address: u64, size: u64, value: V) -> bool {
        let mut inner = self.inner.write().expect("poisoned lock");
        let end = address.saturating_add(size);
        let is_new = !inner.entries.contains_key(&address);
        inner.entries.insert(address, (end, value));
        is_new
    }

    /// Try to add a value. Returns `true` only if the address was not
    /// already present.
    pub fn try_add(&self, address: u64, size: u64, value: V) -> bool {
        let mut inner = self.inner.write().expect("poisoned lock");
        if inner.entries.contains_key(&address) {
            return false;
        }
        let end = address.saturating_add(size);
        inner.entries.insert(address, (end, value));
        true
    }

    /// Get the value for an exact address match.
    pub fn get(&self, address: u64) -> Option<V> {
        let inner = self.inner.read().expect("poisoned lock");
        inner.entries.get(&address).map(|(_, v)| v.clone())
    }

    /// Try to get a value at an address that may fall within a range.
    ///
    /// Finds the entry with the largest start address <= `address` and
    /// checks if `address` falls within its range.
    pub fn get_containing(&self, address: u64) -> Option<V> {
        let inner = self.inner.read().expect("poisoned lock");
        // Find the entry whose start is <= address.
        if let Some((&start, (end, value))) = inner.entries.range(..=address).next_back() {
            if address < *end {
                return Some(value.clone());
            }
            _ = start;
        }
        None
    }

    /// Returns `true` if there is an entry at the exact address.
    #[must_use]
    pub fn contains_key(&self, address: u64) -> bool {
        self.inner
            .read()
            .expect("poisoned lock")
            .entries
            .contains_key(&address)
    }

    /// Remove by exact start address. Returns `true` if removed.
    pub fn remove(&self, address: u64) -> bool {
        self.inner
            .write()
            .expect("poisoned lock")
            .entries
            .remove(&address)
            .is_some()
    }

    /// Remove all entries.
    pub fn clear(&self) {
        self.inner.write().expect("poisoned lock").entries.clear();
    }

    /// Find all entries that overlap `[address, address + size)`.
    ///
    /// Returns a vector of start addresses of overlapping entries.
    pub fn get_overlaps(&self, address: u64, size: u64) -> Vec<u64> {
        let inner = self.inner.read().expect("poisoned lock");
        let end = address.saturating_add(size);
        let mut result = Vec::new();

        // Check entries that could possibly overlap: start < end.
        for (&start, &(entry_end, _)) in inner.entries.range(..end) {
            if entry_end > address {
                result.push(start);
            }
        }

        result
    }

    /// Collect all values into a vector.
    pub fn as_list(&self) -> Vec<V> {
        let inner = self.inner.read().expect("poisoned lock");
        inner.entries.values().map(|(_, v)| v.clone()).collect()
    }
}

impl<V> Default for TranslatorCache<V> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn insert_and_lookup() {
        let cache = TranslatorCache::new();
        assert!(cache.try_add(0x1000, 0x100, "func_a"));
        assert_eq!(cache.count(), 1);

        assert_eq!(cache.get(0x1000), Some("func_a"));
        assert_eq!(cache.get(0x2000), None);
    }

    #[test]
    fn try_add_rejects_duplicate() {
        let cache = TranslatorCache::new();
        assert!(cache.try_add(0x1000, 0x100, "first"));
        assert!(!cache.try_add(0x1000, 0x100, "second"));
        assert_eq!(cache.get(0x1000), Some("first"));
    }

    #[test]
    fn add_or_update_replaces() {
        let cache = TranslatorCache::new();
        cache.add_or_update(0x1000, 0x100, "first");
        cache.add_or_update(0x1000, 0x100, "second");
        assert_eq!(cache.get(0x1000), Some("second"));
    }

    #[test]
    fn get_containing_finds_range() {
        let cache = TranslatorCache::new();
        cache.add_or_update(0x1000, 0x100, "func");

        assert_eq!(cache.get_containing(0x1000), Some("func"));
        assert_eq!(cache.get_containing(0x1050), Some("func"));
        assert_eq!(cache.get_containing(0x10FF), Some("func"));
        assert_eq!(cache.get_containing(0x1100), None);
        assert_eq!(cache.get_containing(0x0FFF), None);
    }

    #[test]
    fn overlap_detection() {
        let cache = TranslatorCache::new();
        cache.add_or_update(0x1000, 0x100, "a");
        cache.add_or_update(0x1080, 0x100, "b");
        cache.add_or_update(0x2000, 0x100, "c");

        let overlaps = cache.get_overlaps(0x1050, 0x50);
        assert!(overlaps.contains(&0x1000));
        assert!(overlaps.contains(&0x1080));
        assert!(!overlaps.contains(&0x2000));
    }

    #[test]
    fn remove_and_clear() {
        let cache = TranslatorCache::new();
        cache.add_or_update(0x1000, 0x100, "a");
        cache.add_or_update(0x2000, 0x100, "b");

        assert!(cache.remove(0x1000));
        assert!(!cache.remove(0x1000));
        assert_eq!(cache.count(), 1);

        cache.clear();
        assert_eq!(cache.count(), 0);
    }
}
