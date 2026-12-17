// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Smart data accessor with caching for hash table lookups.
//!
//! Wraps a [`DataAccessor`] and caches previously read data and hashes
//! to avoid re-reading and re-hashing the same regions.

use std::collections::BTreeMap;

use super::data_accessor::DataAccessor;
use super::hash_state::HashState;

/// Smart data accessor that caches data and hashes to avoid redundant reads.
///
/// Used during partitioned hash table lookups where the same data prefix
/// is queried at multiple sizes.
pub struct SmartDataAccessor<'a, D: DataAccessor> {
    data_accessor: &'a D,
    data: Vec<u8>,
    cached_hashes: BTreeMap<usize, HashState>,
}

impl<'a, D: DataAccessor> SmartDataAccessor<'a, D> {
    /// Creates a new smart data accessor wrapping the given data accessor.
    pub const fn new(data_accessor: &'a D) -> Self {
        Self {
            data_accessor,
            data: Vec::new(),
            cached_hashes: BTreeMap::new(),
        }
    }

    /// Gets a slice of up to `length` bytes.
    ///
    /// The actual length returned depends on the underlying [`DataAccessor`]
    /// and may be shorter than requested.
    pub fn get_span(&mut self, length: usize) -> &[u8] {
        if self.data.len() < length {
            let fetched = self.data_accessor.get_span(0, length);
            self.data = fetched.into_owned();
        }

        if self.data.len() > length {
            &self.data[..length]
        } else {
            &self.data
        }
    }

    /// Gets a slice of the requested size together with its hash.
    ///
    /// If the actual data is shorter than `length`, hash is 0.
    pub fn get_span_and_hash(&mut self, length: usize) -> (&[u8], u32) {
        // Fetch data first.
        if self.data.len() < length {
            let fetched = self.data_accessor.get_span(0, length);
            self.data = fetched.into_owned();
        }

        let actual_len = self.data.len().min(length);
        let hash = if actual_len == length {
            self.calc_hash_cached_len(length)
        } else {
            0
        };

        let data = if self.data.len() > length {
            &self.data[..length]
        } else {
            &self.data[..]
        };

        (data, hash)
    }

    /// Calculates the hash for `self.data[..len]`, using cached incremental state.
    fn calc_hash_cached_len(&mut self, len: usize) -> u32 {
        let mut state = None;
        for (&cached_size, cached_state) in self.cached_hashes.iter().rev() {
            if cached_size < len {
                state = Some(cached_state.clone());
                break;
            }
        }

        let mut hash_state = state.unwrap_or_else(HashState::new);
        hash_state.continue_hash(&self.data[..len]);
        let result = hash_state.finalize(&self.data[..len]);
        self.cached_hashes.insert(len & !7, hash_state);
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct SliceAccessor(Vec<u8>);
    impl DataAccessor for SliceAccessor {
        fn get_span(&self, _offset: usize, length: usize) -> std::borrow::Cow<'_, [u8]> {
            std::borrow::Cow::Borrowed(&self.0[..self.0.len().min(length)])
        }
    }

    #[test]
    fn get_span_returns_data() {
        let acc = SliceAccessor(vec![1, 2, 3, 4, 5]);
        let mut sda = SmartDataAccessor::new(&acc);
        assert_eq!(sda.get_span(3), &[1, 2, 3]);
        assert_eq!(sda.get_span(5), &[1, 2, 3, 4, 5]);
    }

    #[test]
    fn hash_is_deterministic() {
        let data = vec![0u8; 64];
        let acc = SliceAccessor(data.clone());
        let mut sda = SmartDataAccessor::new(&acc);

        let (_, hash1) = sda.get_span_and_hash(64);
        let (_, hash2) = sda.get_span_and_hash(64);
        assert_eq!(hash1, hash2);

        // Should match one-shot hash.
        assert_eq!(hash1, HashState::calc_hash(&data));
    }

    #[test]
    fn hash_zero_for_short_data() {
        let acc = SliceAccessor(vec![1, 2, 3]);
        let mut sda = SmartDataAccessor::new(&acc);
        let (data, hash) = sda.get_span_and_hash(10);
        assert_eq!(data.len(), 3);
        assert_eq!(hash, 0);
    }
}
