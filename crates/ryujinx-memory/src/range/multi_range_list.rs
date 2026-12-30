// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Collection of items identified by multi-ranges.
//!
//! Corresponds to C# `Ryujinx.Memory.Range.MultiRangeList`.

use super::AddressRange;
use super::multi_range::MultiRange;

/// Target number of span entries per chunk after a block split.
const BLOCK_TARGET: usize = 256;

/// Maximum number of span entries per chunk before splitting into two
/// `BLOCK_TARGET`-entry chunks.
const BLOCK_MAX: usize = 512;

/// Trait for items stored in a [`MultiRangeList`].
pub trait MultiRangeItem: Clone + Send + Sync {
    /// The multi-range identifying this item.
    fn range(&self) -> &MultiRange;
    /// The base address of the first sub-range.
    fn base_address(&self) -> u64 {
        self.range().base_address()
    }
}

/// One mapped sub-range of an indexed item, kept sorted by `start` inside its
/// block.
#[derive(Clone, Copy)]
struct SpanEntry {
    start: u64,
    end: u64,
    item_idx: usize,
    is_multi: bool,
}

/// Compact metadata header for one sorted [`SpanEntry`] block.
///
/// Keeping headers contiguous (`~120–400` headers for `30k–100k` spans) keeps
/// block-level binary searches and `prefix_max_end` pruning in L1d while
/// capping per-insert/remove shifts to at most [`BLOCK_MAX`] entries.
#[derive(Clone, Copy)]
struct BlockHeader {
    min_start: u64,
    max_end: u64,
    prefix_max_end: u64,
}

/// A collection of items indexed by non-contiguous address ranges.
///
/// Maintains a 2-level chunked sorted interval list (`headers` + bounded
/// `<= 512`-entry blocks) augmented with block-level `max_end` and
/// `prefix_max_end` so overlap queries run in `O(log(N/B) + K)` and single
/// inserts/removes shift at most one small L1-resident block instead of
/// `memmove`-ing the entire array.
pub struct MultiRangeList<T: MultiRangeItem> {
    items: Vec<Option<T>>,
    free_slots: Vec<usize>,
    live_count: usize,
    headers: Vec<BlockHeader>,
    blocks: Vec<Vec<SpanEntry>>,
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
            headers: Vec::new(),
            blocks: Vec::new(),
        }
    }

    /// Recompute `prefix_max_end` across `headers[from..]`.
    fn recompute_header_prefix_max(&mut self, from: usize) {
        if from >= self.headers.len() {
            return;
        }
        let mut cur_max = if from == 0 {
            0
        } else {
            self.headers[from - 1].prefix_max_end
        };
        for hdr in &mut self.headers[from..] {
            if hdr.max_end > cur_max {
                cur_max = hdr.max_end;
            }
            hdr.prefix_max_end = cur_max;
        }
    }

    /// Recompute `(min_start, max_end)` for non-empty block `block_idx`.
    fn refresh_block_header(&mut self, block_idx: usize) {
        let block = &self.blocks[block_idx];
        let min_start = block[0].start;
        let mut max_end = 0u64;
        for entry in block {
            if entry.end > max_end {
                max_end = entry.end;
            }
        }
        self.headers[block_idx].min_start = min_start;
        self.headers[block_idx].max_end = max_end;
    }

    /// Insert a single span entry, splitting its block if it exceeds [`BLOCK_MAX`],
    /// and return the block index where `prefix_max_end` may first change.
    fn insert_span(&mut self, span: SpanEntry) -> usize {
        if self.blocks.is_empty() {
            let mut block = Vec::with_capacity(BLOCK_TARGET);
            block.push(span);
            self.blocks.push(block);
            self.headers.push(BlockHeader {
                min_start: span.start,
                max_end: span.end,
                prefix_max_end: span.end,
            });
            return 0;
        }

        let block_idx = self
            .headers
            .partition_point(|h| h.min_start <= span.start)
            .saturating_sub(1);
        let pos = self.blocks[block_idx].partition_point(|e| e.start < span.start);
        self.blocks[block_idx].insert(pos, span);

        if self.blocks[block_idx].len() > BLOCK_MAX {
            let right = self.blocks[block_idx].split_off(BLOCK_TARGET);
            let right_min = right[0].start;
            let mut right_max = 0u64;
            for entry in &right {
                if entry.end > right_max {
                    right_max = entry.end;
                }
            }
            self.refresh_block_header(block_idx);
            self.blocks.insert(block_idx + 1, right);
            self.headers.insert(
                block_idx + 1,
                BlockHeader {
                    min_start: right_min,
                    max_end: right_max,
                    prefix_max_end: right_max,
                },
            );
        } else {
            if pos == 0 {
                self.headers[block_idx].min_start = span.start;
            }
            if span.end > self.headers[block_idx].max_end {
                self.headers[block_idx].max_end = span.end;
            }
        }
        block_idx
    }

    /// Locate the item slot matching `item` via its first mapped sub-range.
    fn find_item_slot(&self, item: &T) -> Option<usize>
    where
        T: PartialEq,
    {
        if self.headers.is_empty() {
            return self
                .items
                .iter()
                .position(|slot| slot.as_ref() == Some(item));
        }
        if let Some(first_mapped) = item
            .range()
            .ranges()
            .iter()
            .find(|r| !r.is_unmapped() && r.size() > 0)
        {
            let target_start = first_mapped.address();
            let first_block = self
                .headers
                .partition_point(|h| h.min_start < target_start)
                .saturating_sub(1);
            for (b, block) in self.blocks.iter().enumerate().skip(first_block) {
                if b > first_block && self.headers[b].min_start > target_start {
                    break;
                }
                let lo = block.partition_point(|e| e.start < target_start);
                for entry in &block[lo..] {
                    if entry.start != target_start {
                        break;
                    }
                    if self.items[entry.item_idx].as_ref() == Some(item) {
                        return Some(entry.item_idx);
                    }
                }
            }
        }
        self.items
            .iter()
            .position(|slot| slot.as_ref() == Some(item))
    }

    /// Remove one exact `(target_start, target_end, slot)` span using block
    /// binary search. Returns `Some(dirty_block)` if removed, or `None` if not
    /// found.
    fn remove_single_span(
        &mut self,
        target_start: u64,
        target_end: u64,
        slot: usize,
    ) -> Option<usize> {
        if self.headers.is_empty() {
            return None;
        }
        let first_block = self
            .headers
            .partition_point(|h| h.min_start < target_start)
            .saturating_sub(1);
        for b in first_block..self.blocks.len() {
            if b > first_block && self.headers[b].min_start > target_start {
                break;
            }
            let lo = self.blocks[b].partition_point(|e| e.start < target_start);
            let mut found_idx = None;
            for (rel, entry) in self.blocks[b][lo..].iter().enumerate() {
                if entry.start != target_start {
                    break;
                }
                if entry.item_idx == slot && entry.end == target_end {
                    found_idx = Some(lo + rel);
                    break;
                }
            }
            if let Some(idx) = found_idx {
                self.blocks[b].remove(idx);
                if self.blocks[b].is_empty() {
                    self.blocks.remove(b);
                    self.headers.remove(b);
                } else {
                    let need_max = target_end == self.headers[b].max_end;
                    if need_max {
                        self.refresh_block_header(b);
                    } else if idx == 0 {
                        self.headers[b].min_start = self.blocks[b][0].start;
                    }
                }
                return Some(b);
            }
        }
        None
    }

    /// Fallback sweep removing any residual spans for `slot` across all blocks.
    fn sweep_remove_slot(&mut self, slot: usize) {
        let mut first_dirty = self.blocks.len();
        let mut b = 0usize;
        while b < self.blocks.len() {
            let old_len = self.blocks[b].len();
            self.blocks[b].retain(|e| e.item_idx != slot);
            if self.blocks[b].len() == old_len {
                b += 1;
                continue;
            }
            first_dirty = first_dirty.min(b);
            if self.blocks[b].is_empty() {
                self.blocks.remove(b);
                self.headers.remove(b);
            } else {
                self.refresh_block_header(b);
                b += 1;
            }
        }
        self.recompute_header_prefix_max(first_dirty);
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
        let sub_ranges = stored.range().ranges();
        let is_multi = sub_ranges.len() > 1;

        if !is_multi {
            let Some(sub) = sub_ranges.first() else {
                return;
            };
            if !sub.is_unmapped() && sub.size() > 0 {
                let dirty = self.insert_span(SpanEntry {
                    start: sub.address(),
                    end: sub.end_address(),
                    item_idx: slot,
                    is_multi: false,
                });
                self.recompute_header_prefix_max(dirty);
            }
            return;
        }

        let mut spans: Vec<SpanEntry> = Vec::with_capacity(sub_ranges.len());
        for sub in sub_ranges {
            if sub.is_unmapped() || sub.size() == 0 {
                continue;
            }
            spans.push(SpanEntry {
                start: sub.address(),
                end: sub.end_address(),
                item_idx: slot,
                is_multi: true,
            });
        }
        if spans.is_empty() {
            return;
        }
        spans.sort_unstable_by_key(|e| e.start);

        let mut min_dirty = usize::MAX;
        for span in spans {
            let dirty = self.insert_span(span);
            if dirty < min_dirty {
                min_dirty = dirty;
            }
        }
        if min_dirty != usize::MAX {
            self.recompute_header_prefix_max(min_dirty);
        }
    }

    /// Remove an item by equality.
    pub fn remove(&mut self, item: &T) -> bool
    where
        T: PartialEq,
    {
        let Some(slot) = self.find_item_slot(item) else {
            return false;
        };

        let removed_item = self.items[slot].take();
        self.free_slots.push(slot);
        self.live_count -= 1;

        let range_ref = removed_item.as_ref().map_or_else(|| item.range(), T::range);
        let mut min_dirty = usize::MAX;
        let mut missed_any = false;
        for sub in range_ref.ranges() {
            if sub.is_unmapped() || sub.size() == 0 {
                continue;
            }
            if let Some(dirty) = self.remove_single_span(sub.address(), sub.end_address(), slot) {
                if dirty < min_dirty {
                    min_dirty = dirty;
                }
            } else {
                missed_any = true;
            }
        }
        if missed_any {
            self.sweep_remove_slot(slot);
        } else if min_dirty != usize::MAX {
            self.recompute_header_prefix_max(min_dirty);
        }
        true
    }

    /// Visit every item overlapping `[address, address + size)` in
    /// `O(log(N/B) + K)` time without allocating on the common single-range /
    /// empty-hit path.
    pub fn for_each_overlap_range(&self, address: u64, size: u64, mut f: impl FnMut(&T)) {
        if size == 0 || self.blocks.is_empty() {
            return;
        }
        let query_end = address.saturating_add(size);
        let end_block = self.headers.partition_point(|h| h.min_start < query_end);
        let mut seen_multi: Vec<usize> = Vec::new();

        let mut b = end_block;
        while b > 0 {
            b -= 1;
            let hdr = self.headers[b];
            if hdr.prefix_max_end <= address {
                break;
            }
            if hdr.max_end <= address {
                continue;
            }
            let block = &self.blocks[b];
            let limit = if b + 1 == end_block {
                block.partition_point(|e| e.start < query_end)
            } else {
                block.len()
            };
            for &e in &block[..limit] {
                if e.end <= address {
                    continue;
                }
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
        if self.blocks.is_empty() {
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
            let end_block = self.headers.partition_point(|h| h.min_start < query_end);
            let mut b = end_block;
            while b > 0 {
                b -= 1;
                let hdr = self.headers[b];
                if hdr.prefix_max_end <= address {
                    break;
                }
                if hdr.max_end <= address {
                    continue;
                }
                let block = &self.blocks[b];
                let limit = if b + 1 == end_block {
                    block.partition_point(|e| e.start < query_end)
                } else {
                    block.len()
                };
                for &e in &block[..limit] {
                    if e.end <= address {
                        continue;
                    }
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
                    if !is_new {
                        continue;
                    }
                    if let Some(ref item) = self.items[e.item_idx] {
                        f(item);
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

    #[test]
    fn chunked_splits_duplicate_starts_and_removals_stay_consistent() {
        let mut list = MultiRangeList::new();
        // Add > 2x BLOCK_MAX items including duplicate starts across block boundaries
        // and one large span covering the entire address space.
        let wide = TestItem {
            range: MultiRange::single(0x1000, 0x400_0000),
            value: u32::MAX,
        };
        list.add(wide.clone());

        let mut items = Vec::new();
        for i in 0u32..1200 {
            // Create groups of 4 items sharing each start address so duplicates
            // straddle block split boundaries.
            let addr = u64::from(i / 4) * 0x4000 + 0x2000;
            let item = TestItem {
                range: MultiRange::single(addr, 0x1000),
                value: i,
            };
            list.add(item.clone());
            items.push(item);
        }
        assert!(list.blocks.len() >= 3);
        assert_eq!(list.count(), 1201);

        // Remove the middle band completely (emptying middle blocks).
        for item in &items[300..900] {
            assert!(list.remove(item));
        }
        assert_eq!(list.count(), 601);

        // Wide span must still be found at high addresses after middle-block removals.
        let high_addr = u64::from(1199u32 / 4) * 0x4000 + 0x2000;
        let hits = list.find_overlaps_range(high_addr, 0x100);
        assert!(hits.iter().any(|h| h.value == u32::MAX));
        assert!(hits.iter().any(|h| h.value == 1199));
        // Removed middle range only hits the wide span.
        let mid_addr = u64::from(600u32 / 4) * 0x4000 + 0x2000;
        let mid_hits = list.find_overlaps_range(mid_addr, 0x100);
        assert_eq!(mid_hits.len(), 1);
        assert_eq!(mid_hits[0].value, u32::MAX);

        // Remove remaining items including wide span.
        assert!(list.remove(&wide));
        for item in items[..300].iter().chain(items[900..].iter()) {
            assert!(list.remove(item));
        }
        assert_eq!(list.count(), 0);
        assert!(list.blocks.is_empty());
        assert!(list.headers.is_empty());
    }
}
