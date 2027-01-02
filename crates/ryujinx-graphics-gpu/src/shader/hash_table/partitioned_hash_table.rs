// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Multi-size partitioned hash table for shader code matching.
//!
//! Wraps multiple [`PartitionHashTable`]s, one per data size, enabling
//! efficient lookups of variable-length shader data. Each data size gets
//! its own hash table, with smaller tables populated by "partial" entries
//! from larger ones for prefix-guided binary search.

use std::sync::Arc;

use super::data_accessor::DataAccessor;
use super::hash_state::HashState;
use super::partition_hash_table::{PartitionHashTable, SearchResult};
use super::smart_data_accessor::SmartDataAccessor;

/// Partitioned hash table that supports multiple data sizes.
///
/// When an item is added, the data is hashed and stored in the table
/// matching its size. Partial entries are also added to all smaller tables
/// so binary search can guide lookups toward the correct size.
pub struct PartitionedHashTable<T: Clone> {
    /// Sorted list of (size, table) pairs.
    size_table: Vec<SizeEntry<T>>,
}

/// Entry for a given data size.
struct SizeEntry<T: Clone> {
    /// Data size for this table.
    size: usize,
    /// The hash table for this size.
    table: PartitionHashTable<T>,
}

impl<T: Clone> SizeEntry<T> {
    const fn new(size: usize) -> Self {
        Self {
            size,
            table: PartitionHashTable::new(),
        }
    }
}

impl<T: Clone> PartitionedHashTable<T> {
    /// Creates a new empty partitioned hash table.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            size_table: Vec::new(),
        }
    }

    /// Adds an item to the table.
    pub fn add(&mut self, data: Vec<u8>, item: T) {
        self.get_or_add(data, item);
    }

    /// Gets an existing item or adds a new one from an owned byte buffer.
    ///
    /// Returns the existing item if found, or the newly added item.
    pub fn get_or_add(&mut self, data: Vec<u8>, item: T) -> T {
        self.get_or_add_arc(Arc::from(data), item)
    }

    /// Gets an existing item or adds a new one sharing the caller's `Arc<[u8]>`.
    ///
    /// Returns the existing item if found, or the newly added item.
    pub fn get_or_add_arc(&mut self, data: Arc<[u8]>, item: T) -> T {
        let data_len = data.len();

        // Binary search for the size entry.
        let index = self.binary_search(data_len);

        // Fast path: if this exact shader bytecode already exists at `data_len`
        // (common when multiple pipeline specializations share a vertex or
        // fragment stage), return its ID immediately without re-hashing every
        // smaller size bucket.
        if index < self.size_table.len() && self.size_table[index].size == data_len {
            let full_hash = HashState::calc_hash(&data);
            if let Some(existing) = self.size_table[index]
                .table
                .try_find_item_by_hash(full_hash, &data)
            {
                return existing;
            }
        }

        let entry_index =
            if index < self.size_table.len() && self.size_table[index].size == data_len {
                index
            } else {
                // Need to insert a new size entry.
                let insert_at =
                    if index < self.size_table.len() && self.size_table[index].size < data_len {
                        index + 1
                    } else {
                        index
                    };

                self.size_table.insert(insert_at, SizeEntry::new(data_len));

                // Fill partials from larger tables into the new one.
                for i in (insert_at + 1)..self.size_table.len() {
                    // Split borrow: everything before insert_at+1 vs from insert_at+1.
                    let (left, right) = self.size_table.split_at_mut(insert_at + 1);
                    let new_entry = &mut left[insert_at];
                    right[i - insert_at - 1]
                        .table
                        .fill_partials(&mut new_entry.table, data_len);
                }

                insert_at
            };

        // Add partial entries to all smaller tables (O(1) Arc refcount clone,
        // zero byte copying).
        let mut hash_state = HashState::new();

        for i in 0..entry_index {
            let sub_size = self.size_table[i].size;
            let data_slice = &data[..sub_size];
            hash_state.continue_hash(data_slice);
            let sub_hash = hash_state.finalize(data_slice);
            self.size_table[i]
                .table
                .add_partial_with_hash(Arc::clone(&data), sub_hash, sub_size);
        }

        // Add the full entry.
        hash_state.continue_hash(&data);
        let full_hash = hash_state.finalize(&data);
        self.size_table[entry_index]
            .table
            .get_or_add(data, full_hash, item)
    }

    /// Tries to find an item by using the data accessor.
    ///
    /// Returns `Some((item, data))` if found, sharing the table's `Arc<[u8]>`.
    pub fn try_find_item<D: DataAccessor>(&self, data_accessor: &D) -> Option<(T, Arc<[u8]>)> {
        let mut sda = SmartDataAccessor::new(data_accessor);

        let mut left = 0;
        let mut right = self.size_table.len();

        while left != right {
            let index = left + (right - left) / 2;
            let size = self.size_table[index].size;

            let (result, item, data) = self.size_table[index].table.try_find_item(&mut sda, size);

            match result {
                SearchResult::FoundFull => {
                    return Some((item?, data?));
                }
                SearchResult::NotFound => {
                    right = index;
                }
                SearchResult::FoundPartial => {
                    left = index + 1;
                }
            }
        }

        None
    }

    /// Binary search for the size entry.
    fn binary_search(&self, size: usize) -> usize {
        let mut left = 0;
        let mut middle = 0;
        let mut right = self.size_table.len().wrapping_sub(1);

        // Handle empty case.
        if self.size_table.is_empty() {
            return 0;
        }

        while left <= right && right < self.size_table.len() {
            middle = left + (right - left) / 2;
            let entry_size = self.size_table[middle].size;

            if size == entry_size {
                return middle;
            }

            if size < entry_size {
                if middle == 0 {
                    break;
                }
                right = middle - 1;
            } else {
                left = middle + 1;
            }
        }

        middle
    }
}

impl<T: Clone> Default for PartitionedHashTable<T> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::super::data_accessor::DataAccessor;
    use super::*;

    struct VecAccessor(Vec<u8>);
    impl DataAccessor for VecAccessor {
        fn get_span(&self, _offset: usize, length: usize) -> std::borrow::Cow<'_, [u8]> {
            std::borrow::Cow::Borrowed(&self.0[..self.0.len().min(length)])
        }
    }

    #[test]
    fn add_and_find() {
        let mut table = PartitionedHashTable::new();
        let data = vec![1u8, 2, 3, 4, 5, 6, 7, 8];
        table.add(data.clone(), 42);

        let accessor = VecAccessor(data.clone());
        let result = table.try_find_item(&accessor);
        assert!(result.is_some());
        let (item, found_data) = result.unwrap();
        assert_eq!(item, 42);
        assert_eq!(found_data.as_ref(), data.as_slice());
    }

    #[test]
    fn get_or_add_arc_and_try_find_share_backing_arc() {
        let mut table = PartitionedHashTable::new();
        let shared: Arc<[u8]> = Arc::from([1u8, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(table.get_or_add_arc(Arc::clone(&shared), 7), 7);

        let accessor = VecAccessor(shared.to_vec());
        let (item, found_data) = table.try_find_item(&accessor).unwrap();
        assert_eq!(item, 7);
        assert!(Arc::ptr_eq(&shared, &found_data));
    }

    #[test]
    fn not_found_returns_none() {
        let mut table = PartitionedHashTable::new();
        table.add(vec![1u8, 2, 3, 4], 10);

        let accessor = VecAccessor(vec![5, 6, 7, 8]);
        assert!(table.try_find_item(&accessor).is_none());
    }

    #[test]
    fn multiple_sizes() {
        let mut table = PartitionedHashTable::new();
        // Use non-overlapping prefixes so a full 4-byte entry won't collide
        // with the 4-byte prefix of the 8-byte entry.
        table.add(vec![1u8, 2, 3, 4], 10);
        table.add(vec![5, 6, 7, 8, 9, 10, 11, 12], 20);
        table.add(vec![10, 20], 30);

        let acc1 = VecAccessor(vec![1, 2, 3, 4]);
        let (item, _) = table.try_find_item(&acc1).unwrap();
        assert_eq!(item, 10);

        let acc2 = VecAccessor(vec![5, 6, 7, 8, 9, 10, 11, 12]);
        let (item, _) = table.try_find_item(&acc2).unwrap();
        assert_eq!(item, 20);

        let acc3 = VecAccessor(vec![10, 20]);
        let (item, _) = table.try_find_item(&acc3).unwrap();
        assert_eq!(item, 30);
    }

    #[test]
    fn get_or_add_returns_existing() {
        let mut table = PartitionedHashTable::new();
        let data = vec![1u8, 2, 3, 4];

        let item1 = table.get_or_add(data.clone(), 100);
        assert_eq!(item1, 100);

        let item2 = table.get_or_add(data, 200);
        assert_eq!(item2, 100); // existing
    }
}
