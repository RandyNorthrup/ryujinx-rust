// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Memoized GPU page-table size queries.
//!
//! Storage buffers whose size the guest does not tell us are bound with the
//! full mapped size behind their address. Finding that size walks the page
//! table one 4 KiB page at a time (up to 16,384 entries for a 64 MiB limit),
//! and the engines repeat the query for every buffer of every draw or dispatch
//! even though mappings rarely change in between.

use crate::memory::MemoryManager;

/// Number of direct-mapped entries (must be a power of two).
const ENTRY_COUNT: usize = 256;

/// The page-table walk whose result is cached.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Query {
    /// [`MemoryManager::get_mapped_size`].
    Mapped,
    /// [`MemoryManager::get_contiguous_mapped_size`].
    Contiguous,
}

/// One cached query result.
#[derive(Clone, Copy)]
struct Entry {
    query: Query,
    va: u64,
    max_size: u64,
    size: u64,
    /// Mapping stamp of `[va, va + max_size)` taken before the walk.
    stamp: (u64, u64, u64),
}

/// Caches [`MemoryManager`] mapped-size queries until the queried range is
/// remapped.
///
/// An instance must only ever be used with a single [`MemoryManager`].
pub struct MappedSizeCache {
    entries: Box<[Option<Entry>; ENTRY_COUNT]>,
}

impl Default for MappedSizeCache {
    fn default() -> Self {
        Self::new()
    }
}

impl MappedSizeCache {
    /// Creates an empty cache.
    #[must_use]
    pub fn new() -> Self {
        Self {
            entries: Box::new([None; ENTRY_COUNT]),
        }
    }

    /// Cached [`MemoryManager::get_mapped_size`].
    #[inline]
    pub fn get_mapped_size(&mut self, memory: &MemoryManager, va: u64, max_size: u64) -> u64 {
        self.query(memory, Query::Mapped, va, max_size)
    }

    /// Cached [`MemoryManager::get_contiguous_mapped_size`].
    #[inline]
    pub fn get_contiguous_mapped_size(
        &mut self,
        memory: &MemoryManager,
        va: u64,
        max_size: u64,
    ) -> u64 {
        self.query(memory, Query::Contiguous, va, max_size)
    }

    fn query(&mut self, memory: &MemoryManager, query: Query, va: u64, max_size: u64) -> u64 {
        let hash = (va ^ max_size.rotate_left(32)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let slot = &mut self.entries[(hash >> 32) as usize & (ENTRY_COUNT - 1)];

        if let Some(entry) = slot {
            if entry.query == query
                && entry.va == va
                && entry.max_size == max_size
                && memory.is_va_mapping_unchanged(va, max_size, entry.stamp)
            {
                return entry.size;
            }
        }

        // The stamp must predate the walk, so that a concurrent remap makes the
        // entry stale instead of being missed.
        let stamp = memory.snapshot_va_mapping_stamp(va, max_size);
        let size = match query {
            Query::Mapped => memory.get_mapped_size(va, max_size),
            Query::Contiguous => memory.get_contiguous_mapped_size(va, max_size),
        };
        *slot = Some(Entry {
            query,
            va,
            max_size,
            size,
            stamp,
        });
        size
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::PteKind;
    use crate::memory::physical_memory::tests::make_test_physical_memory;

    const PAGE: u64 = 0x1000;
    const LIMIT: u64 = 0x10_0000;

    /// Checks both queries against the uncached walk, twice so that the second
    /// round is answered from the cache.
    fn assert_matches_walk(cache: &mut MappedSizeCache, mm: &MemoryManager, va: u64) {
        for _ in 0..2 {
            assert_eq!(
                cache.get_mapped_size(mm, va, LIMIT),
                mm.get_mapped_size(va, LIMIT)
            );
            assert_eq!(
                cache.get_contiguous_mapped_size(mm, va, LIMIT),
                mm.get_contiguous_mapped_size(va, LIMIT)
            );
        }
    }

    #[test]
    fn results_follow_every_remap() {
        let mm = MemoryManager::new(Box::new(make_test_physical_memory(0x4_0000)));
        let mut cache = MappedSizeCache::new();
        let va = 0x10_0000;

        // Unmapped.
        assert_matches_walk(&mut cache, &mm, va);
        assert_eq!(cache.get_mapped_size(&mm, va, LIMIT), 0);

        // Four contiguous pages.
        mm.map(0, va, 4 * PAGE, PteKind::Pitch);
        assert_matches_walk(&mut cache, &mm, va);
        assert_eq!(cache.get_mapped_size(&mm, va, LIMIT), 4 * PAGE);

        // Extended by two pages that are not physically adjacent.
        mm.map(0x2_0000, va + 4 * PAGE, 2 * PAGE, PteKind::Pitch);
        assert_matches_walk(&mut cache, &mm, va);
        assert_eq!(cache.get_mapped_size(&mm, va, LIMIT), 6 * PAGE);
        assert_eq!(cache.get_contiguous_mapped_size(&mm, va, LIMIT), 4 * PAGE);

        // A mapping in an unrelated 64 MiB region.
        mm.map(0, va + 0x4000_0000, PAGE, PteKind::Pitch);
        assert_matches_walk(&mut cache, &mm, va);

        // Truncated in the middle.
        mm.unmap(va + 2 * PAGE, PAGE);
        assert_matches_walk(&mut cache, &mm, va);
        assert_eq!(cache.get_mapped_size(&mm, va, LIMIT), 2 * PAGE);
    }

    #[test]
    fn distinct_limits_do_not_alias() {
        let mm = MemoryManager::new(Box::new(make_test_physical_memory(0x4_0000)));
        mm.map(0, 0x10_0000, 4 * PAGE, PteKind::Pitch);
        let mut cache = MappedSizeCache::new();
        for limit in [16, PAGE, 3 * PAGE, LIMIT] {
            assert_eq!(
                cache.get_mapped_size(&mm, 0x10_0000, limit),
                limit.min(4 * PAGE)
            );
        }
    }
}
