// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Partitioned hash table for shader code matching.
//!
//! A hash table that stores entries keyed by data + hash, with support
//! for "partial" entries that indicate a prefix match occurred and the
//! search should continue at a larger data size.

use std::sync::Arc;

use super::data_accessor::DataAccessor;
use super::hash_state::HashState;
use super::smart_data_accessor::SmartDataAccessor;

/// Result of a hash table lookup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SearchResult {
    /// No entry found; search should continue on tables of lower size.
    NotFound,
    /// A partial entry found; search should continue on tables of higher size.
    FoundPartial,
    /// A full entry found; item can be retrieved.
    FoundFull,
}

/// Hash table entry.
struct Entry<T> {
    /// Hash of [`own_size`](Self::own_size) bytes of [`data`](Self::data).
    hash: u32,
    /// If partial, the size of the sub-region. Zero for full entries.
    own_size: usize,
    /// Shared immutable shader bytecode used to compute the hash (`Arc<[u8]>`
    /// so partial entries across smaller size buckets share the same backing
    /// allocation in O(1) instead of deep-cloning megabytes of shader code).
    data: Arc<[u8]>,
    /// Item associated (only meaningful for full entries).
    item: Option<T>,
}

impl<T> Entry<T> {
    /// Whether this is a partial entry.
    const fn is_partial(&self) -> bool {
        self.own_size != 0
    }

    /// Gets the data for this entry (sub-region for partial, full otherwise).
    fn get_data(&self) -> &[u8] {
        if self.own_size != 0 {
            &self.data[..self.own_size]
        } else {
            &self.data
        }
    }
}

/// Hash table bucket.
struct Bucket<T> {
    /// Inline entry to avoid allocation for the common single-entry case.
    inline_entry: Option<Entry<T>>,
    /// Additional entries for the collision case.
    more_entries: Vec<Entry<T>>,
}

impl<T> Default for Bucket<T> {
    fn default() -> Self {
        Self {
            inline_entry: None,
            more_entries: Vec::new(),
        }
    }
}

/// Partitioned hash table.
///
/// Stores items keyed by data + hash. Supports partial entries that indicate
/// a prefix match, used by [`PartitionedHashTable`](super::partitioned_hash_table::PartitionedHashTable).
pub struct PartitionHashTable<T> {
    buckets: Vec<Bucket<T>>,
    count: usize,
}

impl<T: Clone> PartitionHashTable<T> {
    /// Creates a new empty hash table.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            buckets: Vec::new(),
            count: 0,
        }
    }

    /// Total number of entries in the table.
    #[must_use]
    pub const fn count(&self) -> usize {
        self.count
    }

    /// Gets an existing item, or adds a new one if not present.
    pub fn get_or_add(&mut self, data: Arc<[u8]>, data_hash: u32, item: T) -> T {
        if let Some(existing) = self.try_find_item_by_hash(data_hash, &data) {
            return existing;
        }

        let entry = Entry {
            hash: data_hash,
            own_size: 0,
            data,
            item: Some(item.clone()),
        };

        self.add_to_bucket(data_hash, entry);
        item
    }

    /// Adds an item to the table.
    ///
    /// Returns true if added, false if data already present.
    pub fn add(&mut self, data: Arc<[u8]>, data_hash: u32, item: T) -> bool {
        if self.try_find_item_by_hash(data_hash, &data).is_some() {
            return false;
        }

        let entry = Entry {
            hash: data_hash,
            own_size: 0,
            data,
            item: Some(item),
        };

        self.add_to_bucket(data_hash, entry);
        true
    }

    /// Adds a partial entry with a pre-computed hash.
    pub fn add_partial_with_hash(
        &mut self,
        owner_data: Arc<[u8]>,
        data_hash: u32,
        own_size: usize,
    ) -> bool {
        if self.has_entry(data_hash, &owner_data[..own_size]) {
            return false;
        }

        let entry = Entry {
            hash: data_hash,
            own_size,
            data: owner_data,
            item: None,
        };

        self.add_to_bucket(data_hash, entry);
        true
    }

    /// Adds a partial entry (computes hash automatically).
    pub fn add_partial(&mut self, owner_data: Arc<[u8]>, own_size: usize) -> bool {
        let hash = HashState::calc_hash(&owner_data[..own_size]);
        self.add_partial_with_hash(owner_data, hash, own_size)
    }

    /// Fills another hash table with partial entries from all full entries in this table.
    pub fn fill_partials(&self, new_table: &mut Self, new_entry_size: usize) {
        for bucket in &self.buckets {
            if let Some(ref inline) = bucket.inline_entry {
                if !inline.is_partial() {
                    new_table.add_partial(Arc::clone(&inline.data), new_entry_size);
                }

                for entry in &bucket.more_entries {
                    if !entry.is_partial() {
                        new_table.add_partial(Arc::clone(&entry.data), new_entry_size);
                    }
                }
            }
        }
    }

    /// Tries to find an item using a smart data accessor.
    pub fn try_find_item<D: DataAccessor>(
        &self,
        data_accessor: &mut SmartDataAccessor<'_, D>,
        size: usize,
    ) -> (SearchResult, Option<T>, Option<Arc<[u8]>>) {
        if self.count == 0 {
            return (SearchResult::NotFound, None, None);
        }

        let (data_span, data_hash) = data_accessor.get_span_and_hash(size);

        if data_span.len() != size {
            return (SearchResult::NotFound, None, None);
        }

        if let Some(bucket) = self.bucket_for_hash(data_hash) {
            if let Some(ref inline) = bucket.inline_entry {
                if inline.hash == data_hash && inline.get_data() == data_span {
                    return if inline.is_partial() {
                        (SearchResult::FoundPartial, None, None)
                    } else {
                        (
                            SearchResult::FoundFull,
                            inline.item.clone(),
                            Some(Arc::clone(&inline.data)),
                        )
                    };
                }

                for entry in &bucket.more_entries {
                    if entry.hash == data_hash && entry.get_data() == data_span {
                        return if entry.is_partial() {
                            (SearchResult::FoundPartial, None, None)
                        } else {
                            (
                                SearchResult::FoundFull,
                                entry.item.clone(),
                                Some(Arc::clone(&entry.data)),
                            )
                        };
                    }
                }
            }
        }

        (SearchResult::NotFound, None, None)
    }

    /// Finds an item by hash and data. Returns true if any entry (full or partial) matches.
    fn has_entry(&self, data_hash: u32, data: &[u8]) -> bool {
        if self.count == 0 {
            return false;
        }

        let Some(bucket) = self.bucket_for_hash(data_hash) else {
            return false;
        };

        if let Some(ref inline) = bucket.inline_entry {
            if inline.hash == data_hash && inline.get_data() == data {
                return true;
            }

            for entry in &bucket.more_entries {
                if entry.hash == data_hash && entry.get_data() == data {
                    return true;
                }
            }
        }

        false
    }

    /// Finds an item by hash and data (full entries only).
    pub(crate) fn try_find_item_by_hash(&self, data_hash: u32, data: &[u8]) -> Option<T> {
        if self.count == 0 {
            return None;
        }

        let bucket = self.bucket_for_hash(data_hash)?;

        if let Some(ref inline) = bucket.inline_entry {
            if inline.hash == data_hash && inline.get_data() == data {
                return inline.item.clone();
            }

            for entry in &bucket.more_entries {
                if entry.hash == data_hash && entry.get_data() == data {
                    return entry.item.clone();
                }
            }
        }

        None
    }

    /// Adds an entry to the appropriate bucket.
    fn add_to_bucket(&mut self, data_hash: u32, entry: Entry<T>) {
        self.count += 1;

        let pow2_count = get_pow2_count(self.count);
        if pow2_count != self.buckets.len() {
            self.rebuild(pow2_count);
        }

        let idx = (data_hash as usize) & (self.buckets.len() - 1);
        let bucket = &mut self.buckets[idx];

        if bucket.inline_entry.is_none() {
            bucket.inline_entry = Some(entry);
        } else {
            bucket.more_entries.push(entry);
        }
    }

    /// Gets the bucket for a given hash.
    fn bucket_for_hash(&self, hash: u32) -> Option<&Bucket<T>> {
        if self.buckets.is_empty() {
            return None;
        }
        let idx = (hash as usize) & (self.buckets.len() - 1);
        Some(&self.buckets[idx])
    }

    /// Rebuilds the table for a new size.
    fn rebuild(&mut self, new_pow2_count: usize) {
        let mut new_buckets: Vec<Bucket<T>> =
            (0..new_pow2_count).map(|_| Bucket::default()).collect();
        let mask = new_pow2_count - 1;

        for bucket in self.buckets.drain(..) {
            if let Some(inline) = bucket.inline_entry {
                let idx = (inline.hash as usize) & mask;
                let target = &mut new_buckets[idx];
                if target.inline_entry.is_none() {
                    target.inline_entry = Some(inline);
                } else {
                    target.more_entries.push(inline);
                }

                for entry in bucket.more_entries {
                    let idx = (entry.hash as usize) & mask;
                    let target = &mut new_buckets[idx];
                    if target.inline_entry.is_none() {
                        target.inline_entry = Some(entry);
                    } else {
                        target.more_entries.push(entry);
                    }
                }
            }
        }

        self.buckets = new_buckets;
    }
}

impl<T: Clone> Default for PartitionHashTable<T> {
    fn default() -> Self {
        Self::new()
    }
}

/// Gets the nearest power of two that is <= count.
const fn get_pow2_count(count: usize) -> usize {
    if count <= 1 {
        return count;
    }
    // Equivalent to C# `1 << BitOperations.Log2((uint)count)`.
    1usize << (usize::BITS - 1 - count.leading_zeros())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn add_and_retrieve() {
        let mut table = PartitionHashTable::new();
        let data: Arc<[u8]> = Arc::from([1u8, 2, 3, 4]);
        let hash = HashState::calc_hash(&data);

        assert!(table.add(Arc::clone(&data), hash, 42));
        assert!(!table.add(Arc::clone(&data), hash, 99)); // duplicate

        let found = table.try_find_item_by_hash(hash, &data);
        assert_eq!(found, Some(42));
    }

    #[test]
    fn get_or_add_returns_existing() {
        let mut table = PartitionHashTable::new();
        let data: Arc<[u8]> = Arc::from([10u8, 20, 30]);
        let hash = HashState::calc_hash(&data);

        let item1 = table.get_or_add(Arc::clone(&data), hash, 100);
        assert_eq!(item1, 100);

        let item2 = table.get_or_add(data, hash, 200);
        assert_eq!(item2, 100); // returns existing
    }

    #[test]
    fn partial_entries() {
        let mut table = PartitionHashTable::<i32>::new();
        let data: Arc<[u8]> = Arc::from([1u8, 2, 3, 4, 5, 6, 7, 8]);

        assert!(table.add_partial(Arc::clone(&data), 4));
        assert!(!table.add_partial(data, 4)); // duplicate

        assert_eq!(table.count(), 1);
    }

    #[test]
    fn pow2_count() {
        assert_eq!(get_pow2_count(0), 0);
        assert_eq!(get_pow2_count(1), 1);
        assert_eq!(get_pow2_count(2), 2);
        assert_eq!(get_pow2_count(3), 2);
        assert_eq!(get_pow2_count(4), 4);
        assert_eq!(get_pow2_count(7), 4);
        assert_eq!(get_pow2_count(8), 8);
    }

    #[test]
    fn many_entries_triggers_rebuild() {
        let mut table = PartitionHashTable::new();
        for i in 0u32..50 {
            let data: Arc<[u8]> = Arc::from(i.to_le_bytes());
            let hash = HashState::calc_hash(&data);
            table.add(data, hash, i);
        }
        assert_eq!(table.count(), 50);

        // Verify all entries retrievable after rebuilds.
        for i in 0u32..50 {
            let data = i.to_le_bytes().to_vec();
            let hash = HashState::calc_hash(&data);
            assert_eq!(table.try_find_item_by_hash(hash, &data), Some(i));
        }
    }
}
