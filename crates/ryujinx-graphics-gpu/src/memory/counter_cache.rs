// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! GPU counter cache -- sorted storage of counter events keyed by GPU virtual address.

use std::sync::Arc;

use parking_lot::Mutex;
use ryujinx_graphics_gal::CounterEvent;

use super::UnmapEventArgs;

/// A single entry in the counter cache.
struct CounterEntry {
    address: u64,
    event: Option<Arc<dyn CounterEvent>>,
}

/// Sorted cache of GPU counter events keyed by GPU virtual address.
///
/// Entries are kept in ascending address order so that lookups, range
/// removals and point queries are all efficient via binary search.
///
/// The storage is interior-mutable: GPU engines reach memory (and this cache)
/// through a shared `&MemoryManager` (the channel hands every engine the same
/// `Arc<MemoryManager>`), so a counter report -- which mutates the cache -- must
/// be possible behind `&self`. The mutation surface is small and uncontended,
/// so a `Mutex` is sufficient.
pub struct CounterCache {
    items: Mutex<Vec<CounterEntry>>,
}

impl CounterCache {
    /// Creates a new, empty counter cache.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            items: Mutex::new(Vec::new()),
        }
    }

    /// Adds a new counter to the cache, or replaces an existing one at the
    /// same address.
    pub fn add_or_update(&self, gpu_va: u64, evt: Option<Arc<dyn CounterEvent>>) {
        let entry = CounterEntry {
            address: gpu_va,
            event: evt,
        };

        let mut items = self.items.lock();
        match binary_search(&items, gpu_va) {
            Ok(index) => {
                if let Some(ref old_evt) = items[index].event {
                    old_evt.set_invalid(true);
                }
                items[index] = entry;
            }
            Err(index) => {
                items.insert(index, entry);
            }
        }
    }

    /// Handles removal of counters written to a memory region being unmapped.
    pub fn memory_unmapped_handler(&self, e: &UnmapEventArgs) {
        self.remove_range(e.address, e.size);
    }

    /// Checks whether any counter value was written to `gpu_va`.
    #[must_use]
    pub fn contains(&self, gpu_va: u64) -> bool {
        binary_search(&self.items.lock(), gpu_va).is_ok()
    }

    /// Flushes the counter event at `gpu_va` if one exists.
    ///
    /// Returns `true` if a counter was found (and flushed), `false` otherwise.
    #[must_use]
    pub fn find_and_flush(&self, gpu_va: u64) -> bool {
        let items = self.items.lock();
        if let Ok(index) = binary_search(&items, gpu_va) {
            if let Some(ref evt) = items[index].event {
                evt.flush();
            }
            true
        } else {
            false
        }
    }

    /// Finds the counter event at `gpu_va`, if any.
    #[must_use]
    pub fn find_event(&self, gpu_va: u64) -> Option<Arc<dyn CounterEvent>> {
        let items = self.items.lock();
        match binary_search(&items, gpu_va) {
            Ok(index) => items[index].event.clone(),
            Err(_) => None,
        }
    }

    /// Removes all entries whose address falls within `[gpu_va, gpu_va + size)`,
    /// marking their events as invalid.
    fn remove_range(&self, gpu_va: u64, size: u64) {
        let mut items = self.items.lock();
        if size == 0 || items.is_empty() {
            return;
        }

        // Find the rightmost entry that could be in range.
        let mut index = match binary_search(&items, gpu_va + size - 1) {
            Ok(i) => i,
            Err(i) => {
                // Insertion point -- the element before it is the last one <= search key.
                if i == 0 {
                    return;
                }
                i - 1
            }
        };

        if index >= items.len() || !in_range(gpu_va, size, items[index].address) {
            return;
        }

        let mut count: usize = 1;

        while index > 0 && in_range(gpu_va, size, items[index - 1].address) {
            index -= 1;
            count += 1;
        }

        // Mark removed events as invalid.
        for i in 0..count {
            if let Some(ref evt) = items[index + i].event {
                evt.set_invalid(true);
            }
        }

        items.drain(index..index + count);
    }
}

/// Binary search returning `Ok(index)` on exact match or
/// `Err(insert_pos)` when not found.
fn binary_search(items: &[CounterEntry], address: u64) -> Result<usize, usize> {
    let mut left: usize = 0;
    let mut right = items.len().wrapping_sub(1) as isize;

    while (left as isize) <= right {
        let range = (right as usize) - left;
        let middle = left + (range >> 1);

        let item_addr = items[middle].address;

        if item_addr == address {
            return Ok(middle);
        }

        if address < item_addr {
            right = middle as isize - 1;
        } else {
            left = middle + 1;
        }
    }

    Err(left)
}

impl Default for CounterCache {
    fn default() -> Self {
        Self::new()
    }
}

/// Checks whether `addr` falls within `[start, start + size)`.
const fn in_range(start: u64, size: u64, addr: u64) -> bool {
    addr >= start && addr < start + size
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};

    /// Minimal counter event for testing.
    struct MockCounterEvent {
        invalid: AtomicBool,
        flushed: AtomicBool,
    }

    impl MockCounterEvent {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                invalid: AtomicBool::new(false),
                flushed: AtomicBool::new(false),
            })
        }
    }

    impl CounterEvent for MockCounterEvent {
        fn invalid(&self) -> bool {
            self.invalid.load(Ordering::Relaxed)
        }
        fn set_invalid(&self, value: bool) {
            self.invalid.store(value, Ordering::Relaxed);
        }
        fn reserve_for_host_access(&self) -> bool {
            false
        }
        fn flush(&self) {
            self.flushed.store(true, Ordering::Relaxed);
        }
        fn poll_result(&self) -> Option<u64> {
            None
        }
    }

    #[test]
    fn add_and_contains() {
        let cache = CounterCache::new();
        let evt = MockCounterEvent::new();
        cache.add_or_update(0x1000, Some(evt));
        assert!(cache.contains(0x1000));
        assert!(!cache.contains(0x2000));
    }

    #[test]
    fn add_replaces_existing() {
        let cache = CounterCache::new();
        let evt1 = MockCounterEvent::new();
        let evt2 = MockCounterEvent::new();
        cache.add_or_update(0x1000, Some(evt1));
        cache.add_or_update(0x1000, Some(evt2));
        assert!(cache.contains(0x1000));
        // Only one entry should exist.
        assert_eq!(cache.items.lock().len(), 1);
    }

    #[test]
    fn sorted_insertion() {
        let cache = CounterCache::new();
        cache.add_or_update(0x3000, Some(MockCounterEvent::new()));
        cache.add_or_update(0x1000, Some(MockCounterEvent::new()));
        cache.add_or_update(0x2000, Some(MockCounterEvent::new()));
        let items = cache.items.lock();
        assert_eq!(items[0].address, 0x1000);
        assert_eq!(items[1].address, 0x2000);
        assert_eq!(items[2].address, 0x3000);
    }

    #[test]
    fn find_and_flush_triggers_flush() {
        let cache = CounterCache::new();
        let evt = MockCounterEvent::new();
        // Add at index > 0 so the find_and_flush index > 0 check passes.
        cache.add_or_update(0x1000, Some(MockCounterEvent::new()));
        cache.add_or_update(0x2000, Some(evt.clone()));
        assert!(cache.find_and_flush(0x2000));
        assert!(evt.flushed.load(Ordering::Relaxed));
    }

    #[test]
    fn find_and_flush_returns_false_for_missing() {
        let cache = CounterCache::new();
        assert!(!cache.find_and_flush(0x1000));
    }

    #[test]
    fn find_event_returns_event() {
        let cache = CounterCache::new();
        let evt = MockCounterEvent::new();
        cache.add_or_update(0x1000, Some(MockCounterEvent::new()));
        cache.add_or_update(0x2000, Some(evt));
        let found = cache.find_event(0x2000);
        assert!(found.is_some());
    }

    #[test]
    fn find_event_returns_none_for_missing() {
        let cache = CounterCache::new();
        assert!(cache.find_event(0x9999).is_none());
    }

    #[test]
    fn remove_range_marks_invalid() {
        let cache = CounterCache::new();
        let evt1 = MockCounterEvent::new();
        let evt2 = MockCounterEvent::new();
        let evt3 = MockCounterEvent::new();
        cache.add_or_update(0x1000, Some(evt1.clone()));
        cache.add_or_update(0x2000, Some(evt2.clone()));
        cache.add_or_update(0x3000, Some(evt3.clone()));

        // Remove range [0x1800, 0x2800) -- only 0x2000 falls in range.
        cache.remove_range(0x1800, 0x1000);

        assert!(!evt1.invalid());
        assert!(evt2.invalid());
        assert!(!evt3.invalid());
        assert_eq!(cache.items.lock().len(), 2);
        assert!(cache.contains(0x1000));
        assert!(!cache.contains(0x2000));
        assert!(cache.contains(0x3000));
    }

    #[test]
    fn remove_range_removes_multiple() {
        let cache = CounterCache::new();
        let evts: Vec<_> = (0..5).map(|_| MockCounterEvent::new()).collect();
        for (i, evt) in evts.iter().enumerate() {
            cache.add_or_update((i as u64) * 0x100, Some(evt.clone()));
        }
        // Remove [0x100, 0x400) -- addresses 0x100, 0x200, 0x300
        cache.remove_range(0x100, 0x300);
        assert_eq!(cache.items.lock().len(), 2);
        assert!(cache.contains(0x000));
        assert!(cache.contains(0x400));
        assert!(evts[1].invalid());
        assert!(evts[2].invalid());
        assert!(evts[3].invalid());
    }

    #[test]
    fn memory_unmapped_handler_removes_range() {
        let cache = CounterCache::new();
        cache.add_or_update(0x1000, Some(MockCounterEvent::new()));
        cache.add_or_update(0x2000, Some(MockCounterEvent::new()));

        let args = UnmapEventArgs::new(0x1000, 0x2000);
        cache.memory_unmapped_handler(&args);

        assert!(!cache.contains(0x1000));
        assert!(!cache.contains(0x2000));
    }

    #[test]
    fn add_with_none_event() {
        let cache = CounterCache::new();
        cache.add_or_update(0x1000, None);
        assert!(cache.contains(0x1000));
        assert!(cache.find_event(0x1000).is_none());
    }

    #[test]
    fn empty_cache_operations() {
        let cache = CounterCache::new();
        assert!(!cache.contains(0));
        assert!(!cache.find_and_flush(0));
        assert!(cache.find_event(0).is_none());
        // remove_range on empty should not panic
        cache.remove_range(0, 0x1000);
    }

    #[test]
    fn add_or_update_invalidates_replaced_event() {
        let cache = CounterCache::new();
        let old_evt = MockCounterEvent::new();
        let new_evt = MockCounterEvent::new();
        cache.add_or_update(0x2000, Some(old_evt.clone()));
        assert!(!old_evt.invalid());

        // Replacing with a new event marks the superseded event invalid.
        cache.add_or_update(0x2000, Some(new_evt.clone()));
        assert!(old_evt.invalid());
        assert!(!new_evt.invalid());

        // Replacing with a non-event payload report also invalidates the prior event.
        cache.add_or_update(0x2000, None);
        assert!(new_evt.invalid());
        assert!(cache.contains(0x2000));
        assert!(cache.find_event(0x2000).is_none());
    }
}
