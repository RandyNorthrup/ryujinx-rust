// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Journal of the guest memory writes made by the engines themselves.
//!
//! Shaders that dereference raw GPU pointers can read any buffer, so before one
//! runs all buffers within its reach are searched for guest writes that still
//! have to be uploaded. That search visits thousands of buffers, and was repeated
//! whenever the sequence number changed. Engines advance that number for each of
//! their own writes though (e.g. for the constants uploaded ahead of every single
//! dispatch), while what the search is after are writes by the guest CPU.
//!
//! The GPU is only guaranteed to see CPU writes made before it was handed the
//! commands, or before it waited for the CPU. If neither happened since the last
//! search, and all other writes were recorded here, then the recorded ranges are
//! all that is left to look at.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Weak};

use parking_lot::Mutex;
use ryujinx_graphics_gal::Renderer;
use ryujinx_memory::range::AddressRange;

use crate::gpu_context::GpuContext;
use crate::memory::{BufferCache, MemoryManager, PTE_UNMAPPED};

/// Recorded writes above which searching all buffers is the better choice.
const MAX_RECORDED_WRITES: usize = 1024;

/// Journals by the buffer cache they belong to.
type JournalRegistry = Vec<(Weak<Mutex<BufferCache>>, Weak<GuestWriteJournal>)>;

/// State since the last search of all buffers.
#[derive(Default)]
struct State {
    /// Sequence number of the last search, unless all buffers have to be searched
    /// again because something happened that was not recorded.
    searched: Option<i32>,
    /// Sequence number that differs from `searched` only by recorded writes.
    covered: i32,
    /// Sequence number last handed out for a search. The buffer cache does not
    /// search twice for the same one.
    last_requested: Option<i32>,
    /// Physical address and size of the recorded writes.
    writes: Vec<(u64, u64)>,
}

impl State {
    /// Forgets all recorded writes, so that all buffers are searched next time.
    fn invalidate(&mut self) {
        self.searched = None;
        self.writes.clear();
    }
}

/// Records guest memory writes made by the engines of all channels that share a
/// [`BufferCache`].
///
/// An engine that writes guest memory has to either record the write or call
/// [`Self::invalidate`]. Advancing the sequence number without going through
/// [`Self::advance_sequence`] has the same effect as the latter.
#[derive(Default)]
pub struct GuestWriteJournal {
    /// Lock-free mirror of `state.searched.is_some()`: without a prior search,
    /// there is no point in recording anything.
    recording: AtomicBool,
    state: Mutex<State>,
}

impl GuestWriteJournal {
    /// Returns the journal shared by all users of `buffer_cache`.
    #[must_use]
    pub fn for_buffer_cache(buffer_cache: &Arc<Mutex<BufferCache>>) -> Arc<Self> {
        static JOURNALS: Mutex<JournalRegistry> = Mutex::new(Vec::new());

        let mut journals = JOURNALS.lock();
        journals
            .retain(|(cache, journal)| cache.strong_count() != 0 && journal.strong_count() != 0);
        let existing = journals
            .iter()
            .find(|(cache, _)| std::ptr::eq(cache.as_ptr(), Arc::as_ptr(buffer_cache)))
            .and_then(|(_, journal)| journal.upgrade());
        existing.unwrap_or_else(|| {
            let journal = Arc::new(Self::default());
            journals.push((Arc::downgrade(buffer_cache), Arc::downgrade(&journal)));
            journal
        })
    }

    /// Has all buffers searched next time, because the guest CPU may have written
    /// something that the GPU has to see, or an engine wrote something that was
    /// not recorded.
    #[inline]
    pub fn invalidate(&self) {
        if self.recording.load(Ordering::Relaxed) {
            self.state.lock().invalidate();
            self.recording.store(false, Ordering::Relaxed);
        }
    }

    /// Records a write to physical memory.
    #[inline]
    pub fn record(&self, address: u64, size: u64) {
        if size != 0 && self.recording.load(Ordering::Relaxed) {
            self.record_all(&[(address, size)]);
        }
    }

    /// Records a write to GPU virtual memory.
    #[inline]
    pub fn record_gpu_va(&self, memory: &MemoryManager, gpu_va: u64, size: u64) {
        if size == 0 || !self.recording.load(Ordering::Relaxed) {
            return;
        }
        // Writes within a page are by far the most common.
        if (gpu_va ^ gpu_va.wrapping_add(size - 1)) < 0x1000 {
            let address = memory.translate(gpu_va);
            if address != PTE_UNMAPPED {
                self.record_all(&[(address, size)]);
            }
            return;
        }
        let range = memory.get_physical_regions(gpu_va, size);
        for i in 0..range.count() {
            let sub = range.get_sub_range(i);
            if sub.address() != PTE_UNMAPPED {
                self.record_all(&[(sub.address(), sub.size())]);
            }
        }
    }

    fn record_all(&self, writes: &[(u64, u64)]) {
        let mut state = self.state.lock();
        if state.searched.is_none() {
            return;
        }
        if state.writes.len() + writes.len() > MAX_RECORDED_WRITES {
            state.invalidate();
            self.recording.store(false, Ordering::Relaxed);
            return;
        }
        state.writes.extend_from_slice(writes);
    }

    /// Advances the sequence number of `context` after a write that was recorded.
    pub fn advance_sequence<R: Renderer>(&self, context: &GpuContext<R>) {
        let before = context.sequence_number();
        context.advance_sequence();
        if self.recording.load(Ordering::Relaxed) {
            self.cover(before, context.sequence_number());
        }
    }

    /// Notes that `after` differs from `before` only by recorded writes, provided
    /// that it directly follows it.
    fn cover(&self, before: i32, after: i32) {
        let mut state = self.state.lock();
        if state.covered == before && after == before.wrapping_add(1) {
            state.covered = after;
        } else {
            state.invalidate();
            self.recording.store(false, Ordering::Relaxed);
        }
    }

    /// Prepares for a shader that can read any BDA-exposed buffer. Has to be
    /// called ahead of every
    /// [`sync_bda_page_table`](crate::memory::support_buffer_updater::SupportBufferUpdater::sync_bda_page_table),
    /// which has to be passed the returned sequence number instead of
    /// `sequence_number`.
    ///
    /// Uploads the recorded writes if that is sufficient. In that case, the
    /// returned sequence number is that of the last search, which keeps the buffer
    /// cache from searching again.
    pub fn prepare_bda_sync(&self, sequence_number: i32, buffer_cache: &BufferCache) -> i32 {
        let (searched, mut writes) = {
            let mut state = self.state.lock();
            match state.searched {
                Some(searched) if state.covered == sequence_number => {
                    (searched, std::mem::take(&mut state.writes))
                }
                _ => {
                    // The buffer cache skips the search if it did one for this
                    // sequence number already. Nothing may be derived from a
                    // search that did not take place.
                    let searches = state.last_requested != Some(sequence_number);
                    state.last_requested = Some(sequence_number);
                    state.writes.clear();
                    state.searched = searches.then_some(sequence_number);
                    state.covered = sequence_number;
                    self.recording.store(searches, Ordering::Relaxed);
                    return sequence_number;
                }
            }
        };

        // Many small writes tend to hit the same few pages.
        writes.sort_unstable();
        let mut buffers = Vec::new();
        let mut done = 0u64;
        for &(address, size) in &writes {
            let end = address.saturating_add(size);
            let start = address.max(done);
            if start >= end {
                continue;
            }
            done = end;
            buffer_cache.find_physical_buffer_overlaps_into(start, end - start, &mut buffers);
            for buffer in buffers.iter().filter(|buffer| buffer.is_bda_exposed()) {
                let from = start.max(buffer.address());
                let to = end.min(buffer.end_address());
                if from < to {
                    buffer.synchronize_memory(from, to - from);
                }
            }
        }

        // Hand the allocation back for the next writes.
        writes.clear();
        let mut state = self.state.lock();
        if state.writes.is_empty() {
            state.writes = writes;
        }
        searched
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::test_utils::MockRenderer;
    use crate::graphics_config::GraphicsConfig;
    use crate::memory::BufferStage;
    use crate::memory::buffer::tests_support::make_test_deps;
    use ryujinx_common::configuration::DirtyHacks;

    fn empty_cache() -> BufferCache {
        let (renderer, phys, ctx) = make_test_deps(0x10000);
        BufferCache::new(renderer, phys, ctx)
    }

    fn make_context() -> GpuContext<MockRenderer> {
        GpuContext::new(
            MockRenderer,
            GraphicsConfig::default(),
            DirtyHacks::default(),
        )
    }

    #[test]
    fn recorded_writes_do_not_cause_another_search() {
        let (journal, context, cache) =
            (GuestWriteJournal::default(), make_context(), empty_cache());
        let searched = context.sequence_number();
        assert_eq!(journal.prepare_bda_sync(searched, &cache), searched);

        for _ in 0..3 {
            journal.record(0x1000, 0x10);
            journal.advance_sequence(&context);
            assert_ne!(context.sequence_number(), searched);
            assert_eq!(
                journal.prepare_bda_sync(context.sequence_number(), &cache),
                searched
            );
        }
    }

    #[test]
    fn unrecorded_sequence_changes_cause_another_search() {
        let (journal, context, cache) =
            (GuestWriteJournal::default(), make_context(), empty_cache());
        journal.prepare_bda_sync(context.sequence_number(), &cache);

        // Both directly ahead of the search, and hidden behind a recorded write.
        for hidden in [false, true] {
            context.advance_sequence();
            if hidden {
                journal.advance_sequence(&context);
            }
            let current = context.sequence_number();
            assert_eq!(journal.prepare_bda_sync(current, &cache), current);
        }
    }

    #[test]
    fn invalidation_causes_another_search() {
        let (journal, context, cache) =
            (GuestWriteJournal::default(), make_context(), empty_cache());
        journal.prepare_bda_sync(context.sequence_number(), &cache);

        journal.advance_sequence(&context);
        journal.invalidate();
        let current = context.sequence_number();
        assert_eq!(journal.prepare_bda_sync(current, &cache), current);

        // The buffer cache ignores a second request for the same sequence number,
        // so that must not count as a search for the writes that follow.
        journal.invalidate();
        assert_eq!(journal.prepare_bda_sync(current, &cache), current);
        journal.advance_sequence(&context);
        let current = context.sequence_number();
        assert_eq!(journal.prepare_bda_sync(current, &cache), current);
    }

    #[test]
    fn too_many_writes_cause_another_search() {
        let (journal, context, cache) =
            (GuestWriteJournal::default(), make_context(), empty_cache());
        journal.prepare_bda_sync(context.sequence_number(), &cache);
        for i in 0..=MAX_RECORDED_WRITES as u64 {
            journal.record(i * 0x10, 0x10);
        }
        journal.advance_sequence(&context);
        let current = context.sequence_number();
        assert_eq!(journal.prepare_bda_sync(current, &cache), current);
    }

    #[test]
    fn recorded_writes_are_uploaded_to_exposed_buffers() {
        let (renderer, phys, ctx) = make_test_deps(0x10000);
        let mut cache = BufferCache::new(renderer.clone(), Arc::clone(&phys), ctx);
        for address in [0x1000, 0x4000] {
            cache.create_buffer(address, 0x2000, BufferStage::None);
        }
        let exposed = cache.find_buffer_arc(0x1000, 0x2000).expect("buffer");
        let other = cache.find_buffer_arc(0x4000, 0x2000).expect("buffer");
        cache.expose_buffer_to_bda(&exposed);

        let context = make_context();
        let journal = GuestWriteJournal::default();
        let searched = journal.prepare_bda_sync(context.sequence_number(), &cache);
        cache.synchronize_bda_buffers(searched);

        // One write that is only tracked, one that spans both pages of the buffer.
        phys.write_tracked_resource(0x1010, &[0xAA; 4]);
        journal.record(0x1010, 4);
        phys.write_tracked_resource(0x1FFE, &[0xBB; 4]);
        journal.record(0x1FFE, 4);
        phys.write_tracked_resource(0x4000, &[0xCC; 4]);
        journal.record(0x4000, 4);
        journal.advance_sequence(&context);

        let sequence = journal.prepare_bda_sync(context.sequence_number(), &cache);
        assert_eq!(sequence, searched);
        cache.synchronize_bda_buffers(sequence);
        assert_eq!(
            renderer.get_buffer_data(exposed.handle(), 0x10, 4),
            [0xAA; 4]
        );
        assert_eq!(
            renderer.get_buffer_data(exposed.handle(), 0xFFE, 4),
            [0xBB; 4]
        );
        // Not within reach of the shader, so left to whoever binds it.
        assert_eq!(renderer.get_buffer_data(other.handle(), 0, 4), [0; 4]);
    }

    #[test]
    fn journals_are_shared_per_buffer_cache() {
        let first = Arc::new(Mutex::new(empty_cache()));
        let second = Arc::new(Mutex::new(empty_cache()));
        let journal = GuestWriteJournal::for_buffer_cache(&first);
        assert!(Arc::ptr_eq(
            &journal,
            &GuestWriteJournal::for_buffer_cache(&first)
        ));
        assert!(!Arc::ptr_eq(
            &journal,
            &GuestWriteJournal::for_buffer_cache(&second)
        ));
    }
}
