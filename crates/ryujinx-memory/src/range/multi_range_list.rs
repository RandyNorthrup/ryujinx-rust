// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Collection of items identified by multi-ranges.
//!
//! Corresponds to C# `Ryujinx.Memory.Range.MultiRangeList`.

use super::AddressRange;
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

/// One mapped sub-range of an indexed item, sorted by `start` and augmented
/// with `prefix_max_end = max_{j <= i} entries[j].end` for O(log N + K) queries.
#[derive(Clone, Copy)]
struct SpanEntry {
    start: u64,
    end: u64,
    prefix_max_end: u64,
    item_idx: usize,
    is_multi: bool,
}

/// A collection of items indexed by non-contiguous address ranges.
///
/// Maintains an augmented sorted interval array (`start`, `end`, `prefix_max_end`)
/// over all mapped sub-ranges so overlap queries run in `O(log N + K)` time
/// instead of scanning every item linearly.
pub struct MultiRangeList<T: MultiRangeItem> {
    items: Vec<Option<T>>,
    free_slots: Vec<usize>,
    live_count: usize,
    entries: Vec<SpanEntry>,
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
        Self {
            items: Vec::new(),
            free_slots: Vec::new(),
            live_count: 0,
            entries: Vec::new(),
        }
    }

    /// Recompute `prefix_max_end` starting from index `from`.
    fn recompute_prefix_max(&mut self, from: usize) {
        let mut cur_max = if from == 0 {
            0
        } else {
            self.entries[from - 1].prefix_max_end
        };
        for entry in &mut self.entries[from..] {
            if entry.end > cur_max {
                cur_max = entry.end;
            }
            entry.prefix_max_end = cur_max;
        }
    }

    /// Add an item.
    pub fn add(&mut self, item: T) {
        let slot = if let Some(free) = self.free_slots.pop() {
            self.items[free] = Some(item);
            free
        } else {
            let idx = self.items.len();
            self.items.push(Some(item));
            idx
        };
        self.live_count += 1;

        let Some(stored) = self.items[slot].as_ref() else {
            return;
        };
        let range = stored.range();
        let sub_ranges = range.ranges();
        let is_multi = sub_ranges.len() > 1;

        if !is_multi {
            if let Some(sub) = sub_ranges.first() {
                if !sub.is_unmapped() && sub.size() > 0 {
                    let start = sub.address();
                    let end = sub.end_address();
                    let pos = self.entries.partition_point(|e| e.start < start);
                    self.entries.insert(
                        pos,
                        SpanEntry {
                            start,
                            end,
                            prefix_max_end: end,
                            item_idx: slot,
                            is_multi: false,
                        },
                    );
                    // Propagate updated prefix max forward; stop early once dominated.
                    let mut cur_max = if pos == 0 {
                        0
                    } else {
                        self.entries[pos - 1].prefix_max_end
                    };
                    for (offset, entry) in self.entries[pos..].iter_mut().enumerate() {
                        let prev = entry.prefix_max_end;
                        if entry.end > cur_max {
                            cur_max = entry.end;
                        }
                        entry.prefix_max_end = cur_max;
                        if offset > 0 && cur_max == prev {
                            break;
                        }
                    }
                }
            }
            return;
        }

        // Batch-merge multi-range entries in O(K log K + N) with a single reverse
        // merge pass instead of K individual Vec::insert memmoves (eliminates
        // gigabytes of memmove when inserting sparse-backed 1,024-subrange textures).
        let mut new_entries: Vec<SpanEntry> = Vec::with_capacity(sub_ranges.len());
        for sub in sub_ranges {
            if sub.is_unmapped() || sub.size() == 0 {
                continue;
            }
            let start = sub.address();
            let end = sub.end_address();
            new_entries.push(SpanEntry {
                start,
                end,
                prefix_max_end: end,
                item_idx: slot,
                is_multi: true,
            });
        }
        if new_entries.is_empty() {
            return;
        }
        new_entries.sort_unstable_by_key(|e| e.start);

        let old_len = self.entries.len();
        if old_len == 0 {
            self.entries = new_entries;
            self.recompute_prefix_max(0);
            return;
        }

        let first_inserted = self
            .entries
            .partition_point(|e| e.start < new_entries[0].start);
        let k = new_entries.len();
        let total = old_len + k;
        self.entries.resize(total, new_entries[0]);

        let mut i = old_len;
        let mut j = k;
        let mut w = total;
        while j > 0 {
            w -= 1;
            if i > first_inserted && self.entries[i - 1].start > new_entries[j - 1].start {
                i -= 1;
                self.entries[w] = self.entries[i];
            } else {
                j -= 1;
                self.entries[w] = new_entries[j];
            }
        }
        self.recompute_prefix_max(first_inserted);
    }

    /// Remove an item by equality.
    pub fn remove(&mut self, item: &T) -> bool
    where
        T: PartialEq,
    {
        // Fast path: locate candidate slot via first mapped sub-range in O(log N + K).
        let mut found_slot: Option<usize> = None;
        if let Some(first_mapped) = item
            .range()
            .ranges()
            .iter()
            .find(|r| !r.is_unmapped() && r.size() > 0)
        {
            let target_start = first_mapped.address();
            let lo = self.entries.partition_point(|e| e.start < target_start);
            for entry in &self.entries[lo..] {
                if entry.start != target_start {
                    break;
                }
                if self.items[entry.item_idx].as_ref() == Some(item) {
                    found_slot = Some(entry.item_idx);
                    break;
                }
            }
        }
        // Fallback for items with only unmapped/empty sub-ranges.
        if found_slot.is_none() {
            found_slot = self
                .items
                .iter()
                .position(|slot| slot.as_ref() == Some(item));
        }

        let Some(slot) = found_slot else {
            return false;
        };

        self.items[slot] = None;
        self.free_slots.push(slot);
        self.live_count -= 1;

        let mut first_removed = self.entries.len();
        let mut write = 0usize;
        for read in 0..self.entries.len() {
            if self.entries[read].item_idx == slot {
                if first_removed == self.entries.len() {
                    first_removed = write;
                }
            } else {
                if write != read {
                    self.entries[write] = self.entries[read];
                }
                write += 1;
            }
        }
        self.entries.truncate(write);
        if first_removed < self.entries.len() {
            self.recompute_prefix_max(first_removed);
        }
        true
    }

    /// Visit every item overlapping `[address, address + size)` in `O(log N + K)`
    /// time without allocating on the common single-range / empty-hit path.
    pub fn for_each_overlap_range(&self, address: u64, size: u64, mut f: impl FnMut(&T)) {
        if size == 0 || self.entries.is_empty() {
            return;
        }
        let query_end = address.saturating_add(size);
        let end_idx = self.entries.partition_point(|e| e.start < query_end);
        let mut seen_multi: Vec<usize> = Vec::new();

        let mut i = end_idx;
        while i > 0 {
            i -= 1;
            let e = self.entries[i];
            if e.prefix_max_end <= address {
                break;
            }
            if e.end > address {
                if e.is_multi {
                    if seen_multi.contains(&e.item_idx) {
                        continue;
                    }
                    seen_multi.push(e.item_idx);
                }
                if let Some(ref item) = self.items[e.item_idx] {
                    f(item);
                }
            }
        }
    }

    /// Find all items whose multi-range overlaps `[address, address + size)`.
    #[must_use]
    pub fn find_overlaps_range(&self, address: u64, size: u64) -> Vec<T> {
        let mut out = Vec::new();
        self.for_each_overlap_range(address, size, |item| out.push(item.clone()));
        out
    }

    /// Visit every item overlapping any mapped sub-range of `range`.
    pub fn for_each_overlap_multi(&self, range: &MultiRange, mut f: impl FnMut(&T)) {
        if self.entries.is_empty() {
            return;
        }
        let subs = range.ranges();
        if subs.len() == 1 {
            let sub = subs[0];
            if !sub.is_unmapped() && sub.size() > 0 {
                self.for_each_overlap_range(sub.address(), sub.size(), f);
            }
            return;
        }

        let mut seen_vec: Vec<usize> = Vec::new();
        let mut seen_set: Option<std::collections::HashSet<usize>> = None;
        for sub in subs {
            if sub.is_unmapped() || sub.size() == 0 {
                continue;
            }
            let address = sub.address();
            let query_end = sub.end_address();
            let end_idx = self.entries.partition_point(|e| e.start < query_end);
            let mut i = end_idx;
            while i > 0 {
                i -= 1;
                let e = self.entries[i];
                if e.prefix_max_end <= address {
                    break;
                }
                if e.end > address {
                    let is_new = if let Some(ref mut set) = seen_set {
                        set.insert(e.item_idx)
                    } else if seen_vec.contains(&e.item_idx) {
                        false
                    } else {
                        seen_vec.push(e.item_idx);
                        if seen_vec.len() >= 16 {
                            let set: std::collections::HashSet<usize> =
                                seen_vec.iter().copied().collect();
                            seen_set = Some(set);
                        }
                        true
                    };
                    if is_new {
                        if let Some(ref item) = self.items[e.item_idx] {
                            f(item);
                        }
                    }
                }
            }
        }
    }

    /// Find all items whose multi-range overlaps any sub-range of `range`.
    #[must_use]
    pub fn find_overlaps_multi(&self, range: &MultiRange) -> Vec<T> {
        let mut out = Vec::new();
        self.for_each_overlap_multi(range, |item| out.push(item.clone()));
        out
    }

    /// Number of items.
    #[must_use]
    pub const fn count(&self) -> usize {
        self.live_count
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

    #[test]
    fn batch_multi_range_add_preserves_order_and_dedups_overlaps() {
        let mut list = MultiRangeList::new();
        // Seed with interleaved single-range items.
        for i in 0u32..32 {
            list.add(TestItem {
                range: MultiRange::single(u64::from(i) * 0x4000, 0x1000),
                value: i,
            });
        }
        // Insert a fragmented multi-range item spanning unsorted physical pages.
        let mut subs = Vec::new();
        for i in (0u64..64).rev() {
            subs.push(MemoryRange::new(i * 0x2000 + 0x800, 0x800));
        }
        let multi = TestItem {
            range: MultiRange::new(subs),
            value: 999,
        };
        list.add(multi.clone());

        let hits = list.find_overlaps_multi(&multi.range);
        assert!(hits.iter().any(|h| h.value == 999));
        // Each item must be returned at most once despite 64 overlapping sub-ranges.
        let mut vals: Vec<u32> = hits.iter().map(|h| h.value).collect();
        vals.sort_unstable();
        let before = vals.len();
        vals.dedup();
        assert_eq!(vals.len(), before);
        assert!(before >= 33);
    }
}
