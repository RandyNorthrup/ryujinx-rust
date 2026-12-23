// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Bitmap-backed multi-region tracking handle.
//!
//! Mirrors C# `MultiRegionHandle` and `IMultiRegionHandle`.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering};

use parking_lot::Mutex;

use super::MemoryTracking;
use super::bitmap::BitMap;
use super::concurrent_bitmap::ConcurrentBitmap;
use super::flags::RegionFlags;
use super::region_handle::RegionHandle;

/// Sequenced-query bookkeeping.
///
/// Mirrors the C# `_sequenceNumber` / `_sequenceNumberBitmap` /
/// `_dirtyCheckedBitmap` / `_uncheckedHandles` fields (grouped under one lock
/// because the Rust query methods take `&self`).
struct SequenceState {
    /// Mirrors C# `_sequenceNumber`.
    sequence_number: i32,
    /// Handles already checked during the current sequence number.
    /// Mirrors C# `_sequenceNumberBitmap`.
    sequence_bitmap: BitMap,
    /// Mirrors C# `_uncheckedHandles`.
    unchecked_handles: usize,
    /// Word indices dirtied in `sequence_bitmap`/`checked_words` during the
    /// current sequence number so rollovers on large buffers only clear the
    /// handful of actually-touched words instead of sweeping hundreds of words.
    touched_words: Vec<usize>,
    /// Set when `touched_words` exceeded the sparse threshold (fallback to full clear).
    touched_overflow: bool,
}

impl SequenceState {
    #[inline]
    fn note_word_touched(&mut self, w: usize, word_count: usize) {
        if self.touched_overflow {
            return;
        }
        let sparse_limit = (word_count >> 2).max(8);
        if self.touched_words.len() >= sparse_limit {
            self.touched_overflow = true;
            self.touched_words.clear();
        } else {
            self.touched_words.push(w);
        }
    }
}

/// A region handle that tracks a large region using many smaller handles.
///
/// Provides granular tracking that can be used to track partial updates,
/// backed by a bitmap to improve performance when scanning large regions.
///
/// Mirrors C# `MultiRegionHandle`. The C# query paths parse the dirty bitmap
/// 64 bits at a time; the Rust port iterates the handles directly (each
/// handle's dirty bit lives in the same shared bitmap, so the observable
/// behavior is identical — the mask parsing is purely a scanning
/// optimization).
pub struct MultiRegionHandle {
    /// A list of region handles for each granularity sized chunk of the
    /// whole region.
    handles: Vec<Arc<RegionHandle>>,
    address: u64,
    granularity: u64,
    size: u64,
    /// The shared bitmap holding every child handle's dirty bit.
    dirty_bitmap: Arc<ConcurrentBitmap>,
    /// Mirrors C# `Dirty`; shared (`Arc`) with the child handles' parent
    /// write signal (C# `Parent?.SignalWrite()`).
    dirty: Arc<AtomicBool>,
    /// Sequence number at which every sub-handle was already checked (`unchecked_handles == 0`),
    /// enabling a 1-instruction lock-free early exit in `query_modified_seq`.
    all_checked_seq: AtomicI32,
    /// Sequence number matching `checked_words` (`i32::MIN` while clearing or
    /// during `force_dirty`), enabling lock-free per-page deduplication in
    /// `query_modified_seq` without acquiring `self.seq`.
    seq_num_atomic: AtomicI32,
    /// Lock-free mirror of `SequenceState::sequence_bitmap` (`1` bit per handle).
    checked_words: Box<[AtomicU64]>,
    /// Lock-free atomic mirror of C# `_dirtyCheckedBitmap` (`1` bit = handle's
    /// last sequenced check found it clean), enabling clean ranges to exit
    /// `query_modified_seq` without acquiring `self.seq`.
    dirty_checked_words: Box<[AtomicU64]>,
    seq: Mutex<SequenceState>,
}

impl MultiRegionHandle {
    /// Wire a child handle's parent write notification to the shared dirty
    /// flag. Mirrors C# `handle.Parent = this` (the parent's `SignalWrite`
    /// sets `Dirty`).
    fn wire_parent(handle: &RegionHandle, dirty: &Arc<AtomicBool>) {
        let dirty = Arc::clone(dirty);
        handle.set_parent_dirty_signal(Box::new(move || dirty.store(true, Ordering::Release)));
    }

    /// Create a new multi-region handle.
    ///
    /// Mirrors the C# `MultiRegionHandle` constructor, including inheriting
    /// state from existing handles: gaps are filled with new handles, and
    /// old handles larger than the granularity copy their state onto new
    /// granular handles and are disposed (dropped).
    pub(crate) fn new(
        tracking: &MemoryTracking,
        address: u64,
        size: u64,
        existing_handles: Option<Vec<RegionHandle>>,
        granularity: u64,
        id: i32,
        flags: RegionFlags,
    ) -> Self {
        #[allow(clippy::cast_possible_truncation)]
        let handle_count = size.div_ceil(granularity) as usize;
        let dirty_bitmap = Arc::new(ConcurrentBitmap::new(handle_count, true));
        let dirty = Arc::new(AtomicBool::new(true));
        let mut handles: Vec<Arc<RegionHandle>> = Vec::with_capacity(handle_count);

        let mut i = 0_usize;

        if let Some(existing) = existing_handles {
            // Inherit from the handles we were given. Any gaps must be
            // filled with new handles, and old handles larger than our
            // granularity must copy their state onto new granular handles
            // and be disposed. It is assumed that the provided handles do
            // not overlap, are in order, are on page boundaries, and don't
            // extend past the requested range.
            for old_handle in existing {
                #[allow(clippy::cast_possible_truncation)]
                let start_index = ((old_handle.real_address() - address) / granularity) as usize;

                // Fill any gap left before this handle.
                while i < start_index {
                    let fill = tracking.begin_tracking_bitmap(
                        address + i as u64 * granularity,
                        granularity,
                        Arc::clone(&dirty_bitmap),
                        i,
                        id,
                        flags,
                    );
                    Self::wire_parent(&fill, &dirty);
                    handles.push(Arc::new(fill));
                    i += 1;
                }

                // Mirrors C# `lock (tracking.TrackingLock)` around the
                // state transfer.
                let _guard = tracking.inner().tracking_lock.lock();

                if old_handle.size() == granularity {
                    Self::wire_parent(&old_handle, &dirty);
                    old_handle.replace_bitmap(&dirty_bitmap, i);
                    handles.push(Arc::new(old_handle));
                    i += 1;
                } else {
                    #[allow(clippy::cast_possible_truncation)]
                    let end_index =
                        ((old_handle.real_end_address() - address) / granularity) as usize;

                    while i < end_index {
                        let split = tracking.begin_tracking_bitmap(
                            address + i as u64 * granularity,
                            granularity,
                            Arc::clone(&dirty_bitmap),
                            i,
                            id,
                            flags,
                        );
                        Self::wire_parent(&split, &dirty);
                        split.reprotect(old_handle.dirty());

                        if let Some(signal) = old_handle.pre_action_shared() {
                            split.register_action_shared(signal);
                        }

                        handles.push(Arc::new(split));
                        i += 1;
                    }

                    // Mirrors C# `handle.Dispose()`: unlink the old handle.
                    drop(old_handle);
                }
            }
        }

        // Fill any remaining space with new handles.
        while i < handle_count {
            let handle = tracking.begin_tracking_bitmap(
                address + i as u64 * granularity,
                granularity,
                Arc::clone(&dirty_bitmap),
                i,
                id,
                flags,
            );
            Self::wire_parent(&handle, &dirty);
            handles.push(Arc::new(handle));
            i += 1;
        }

        let word_count = handle_count.div_ceil(64).max(1);
        let checked_words = (0..word_count)
            .map(|_| AtomicU64::new(0))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let dirty_checked_words = (0..word_count)
            .map(|_| AtomicU64::new(0))
            .collect::<Vec<_>>()
            .into_boxed_slice();

        Self {
            handles,
            address,
            granularity,
            size,
            dirty_bitmap,
            dirty,
            all_checked_seq: AtomicI32::new(i32::MIN),
            seq_num_atomic: AtomicI32::new(i32::MIN),
            checked_words,
            dirty_checked_words,
            seq: Mutex::new(SequenceState {
                sequence_number: 0,
                sequence_bitmap: BitMap::new(handle_count),
                unchecked_handles: handle_count,
                touched_words: Vec::new(),
                touched_overflow: false,
            }),
        }
    }

    /// Whether any sub-region has been written to since the last full query.
    /// Mirrors C# `Dirty`.
    #[must_use]
    pub fn dirty(&self) -> bool {
        self.dirty.load(Ordering::Acquire)
    }

    /// Signal that a write occurred (called from child handles).
    /// Mirrors C# `SignalWrite`.
    pub fn signal_write(&self) {
        self.dirty.store(true, Ordering::Release);
    }

    /// Handle index range covered by `[address, address + size)`.
    #[allow(clippy::cast_possible_truncation)]
    const fn handle_range(&self, address: u64, size: u64) -> (usize, usize) {
        let start = ((address - self.address) / self.granularity) as usize;
        let last = ((address + size - 1 - self.address) / self.granularity) as usize;
        (start, last)
    }

    /// Force a range of handles dirty.
    ///
    /// Mirrors C# `ForceDirty(ulong, ulong)`: forced handles also have their
    /// sequence-checked state cleared so the next sequenced query reports
    /// them.
    #[allow(clippy::significant_drop_tightening)]
    pub fn force_dirty(&self, address: u64, size: u64) {
        self.dirty.store(true, Ordering::Release);
        self.all_checked_seq.store(i32::MIN, Ordering::Release);

        let (start, last) = self.handle_range(address, size);

        {
            let mut seq = self.seq.lock();
            for i in start..=last {
                if seq.sequence_bitmap.clear_bit(i) {
                    seq.unchecked_handles += 1;
                }
                self.checked_words[i >> 6].fetch_and(!(1u64 << (i & 63)), Ordering::Release);
            }
        }

        for handle in &self.handles[start..=last] {
            handle.force_dirty();
        }
    }

    /// Query all modified sub-regions, calling `action` with `(address, size)`
    /// for each contiguous dirty region.
    ///
    /// Mirrors C# `QueryModified(Action)`.
    pub fn query_modified(&self, action: &dyn Fn(u64, u64)) {
        if !self.dirty.swap(false, Ordering::AcqRel) {
            return;
        }

        self.query_modified_range(self.address, self.size, action);
    }

    /// Query modified sub-regions within a specific range.
    ///
    /// Mirrors C# `QueryModified(ulong, ulong, Action)`.
    pub fn query_modified_range(&self, address: u64, size: u64, action: &dyn Fn(u64, u64)) {
        let (start, last) = self.handle_range(address, size);

        let mut rg_start = self.address + start as u64 * self.granularity;

        if start == last {
            let handle = &self.handles[start];

            if handle.dirty() {
                handle.reprotect(false);
                action(rg_start, handle.real_size());
            }

            return;
        }

        let mut rg_size = 0_u64;
        // Mirrors the C# `prevHandle` gap logic in `ParseDirtyBits`: a clean
        // handle between dirty ones flushes the accumulated range and the
        // next dirty handle restarts it at its real address.
        let mut next_expected = start;

        let start_word = start >> 6;
        let end_word = last >> 6;
        for w in start_word..=end_word {
            let low_mask = if w == start_word {
                u64::MAX << (start & 63)
            } else {
                u64::MAX
            };
            let high_mask = if w == end_word {
                u64::MAX >> (63 - (last & 63))
            } else {
                u64::MAX
            };
            let range_mask = low_mask & high_mask;
            #[allow(clippy::cast_sign_loss)]
            let mut dirty = (self.dirty_bitmap.read_word(w) as u64) & range_mask;
            while dirty != 0 {
                let bit = dirty.trailing_zeros() as usize;
                dirty &= dirty - 1;
                let i = (w << 6) | bit;
                let handle = &self.handles[i];

                if i != next_expected {
                    // Submit handles scanned until the gap as dirty.
                    if rg_size != 0 {
                        action(rg_start, rg_size);
                        rg_size = 0;
                    }

                    rg_start = handle.real_address();
                }

                // Mirrors the C# re-check of `handle.Dirty` after reading the
                // bitmap word.
                if handle.dirty() {
                    rg_size += handle.real_size();
                    handle.reprotect(false);
                }

                next_expected = i + 1;
            }
        }

        if rg_size != 0 {
            action(rg_start, rg_size);
        }
    }

    /// Query with sequence number deduplication: each handle is only checked
    /// once per sequence number, so repeated queries within one "frame" are
    /// cheap.
    ///
    /// Mirrors C# `QueryModified(ulong, ulong, Action, int)`.
    #[allow(clippy::significant_drop_tightening)]
    #[allow(clippy::too_many_lines)]
    pub fn query_modified_seq(
        &self,
        address: u64,
        size: u64,
        action: &dyn Fn(u64, u64),
        sequence_number: i32,
    ) {
        if self.all_checked_seq.load(Ordering::Acquire) == sequence_number {
            return;
        }
        let (start, last) = self.handle_range(address, size);

        // Lock-free per-page fast-path (seqlock-validated against concurrent
        // `force_dirty` / sequence transitions): skips `self.seq.lock()` when
        // every page in `start..=last` was already checked in `sequence_number`.
        if sequence_number != i32::MIN
            && self.seq_num_atomic.load(Ordering::Acquire) == sequence_number
        {
            let all_checked = if start == last {
                let bit = 1u64 << (start & 63);
                (self.checked_words[start >> 6].load(Ordering::Acquire) & bit) != 0
            } else {
                let start_word = start >> 6;
                let end_word = last >> 6;
                let mut ok = true;
                for w in start_word..=end_word {
                    let low = if w == start_word {
                        u64::MAX << (start & 63)
                    } else {
                        u64::MAX
                    };
                    let high = if w == end_word {
                        u64::MAX >> (63 - (last & 63))
                    } else {
                        u64::MAX
                    };
                    let mask = low & high;
                    if (self.checked_words[w].load(Ordering::Acquire) & mask) != mask {
                        ok = false;
                        break;
                    }
                }
                ok
            };
            if all_checked && self.seq_num_atomic.load(Ordering::Acquire) == sequence_number {
                return;
            }
        }

        // Lock-free clean-bitmap fast-exit: when no page in `start..=last` is
        // dirty (and for single-page queries, not volatile), record the clean
        // check in `dirty_checked_words` (zero writes once already set) and
        // return without acquiring `self.seq` or rolling `sequence_bitmap`.
        if start == last {
            let w = start >> 6;
            let bit = 1u64 << (start & 63);
            let handle = &self.handles[start];
            #[allow(clippy::cast_sign_loss)]
            if (self.dirty_bitmap.read_word(w) as u64 & bit) == 0 && !handle.is_volatile() {
                if (self.dirty_checked_words[w].load(Ordering::Relaxed) & bit) == 0 {
                    self.dirty_checked_words[w].fetch_or(bit, Ordering::Relaxed);
                }
                handle.note_clean_check();
                return;
            }
        } else {
            let start_word = start >> 6;
            let end_word = last >> 6;
            let mut any_dirty = false;
            for w in start_word..=end_word {
                let low = if w == start_word {
                    u64::MAX << (start & 63)
                } else {
                    u64::MAX
                };
                let high = if w == end_word {
                    u64::MAX >> (63 - (last & 63))
                } else {
                    u64::MAX
                };
                let mask = low & high;
                #[allow(clippy::cast_sign_loss)]
                if (self.dirty_bitmap.read_word(w) as u64 & mask) != 0 {
                    any_dirty = true;
                    break;
                }
            }
            if !any_dirty {
                for w in start_word..=end_word {
                    let low = if w == start_word {
                        u64::MAX << (start & 63)
                    } else {
                        u64::MAX
                    };
                    let high = if w == end_word {
                        u64::MAX >> (63 - (last & 63))
                    } else {
                        u64::MAX
                    };
                    let mask = low & high;
                    if (self.dirty_checked_words[w].load(Ordering::Relaxed) & mask) != mask {
                        self.dirty_checked_words[w].fetch_or(mask, Ordering::Relaxed);
                    }
                }
                return;
            }
        }

        let mut rg_start = self.address + start as u64 * self.granularity;

        let mut seq = self.seq.lock();

        if sequence_number != seq.sequence_number {
            if seq.unchecked_handles != self.handles.len() {
                self.seq_num_atomic.store(i32::MIN, Ordering::Release);
                if seq.touched_overflow || seq.touched_words.is_empty() {
                    seq.sequence_bitmap.clear();
                    for word in &self.checked_words {
                        word.store(0, Ordering::Release);
                    }
                } else {
                    let SequenceState {
                        sequence_bitmap,
                        touched_words,
                        ..
                    } = &mut *seq;
                    let masks = sequence_bitmap.masks_mut();
                    for &w in touched_words.iter() {
                        masks[w] = 0;
                        self.checked_words[w].store(0, Ordering::Release);
                    }
                }
                seq.touched_words.clear();
                seq.touched_overflow = false;
                seq.unchecked_handles = self.handles.len();
            }

            seq.sequence_number = sequence_number;
        }
        if sequence_number != i32::MIN
            && self.seq_num_atomic.load(Ordering::Relaxed) != sequence_number
        {
            self.seq_num_atomic
                .store(sequence_number, Ordering::Release);
        }

        if start == last {
            let handle = &self.handles[start];

            let w = start >> 6;
            let was_zero = seq.sequence_bitmap.masks()[w] == 0;
            if seq.sequence_bitmap.set(start) {
                if was_zero {
                    seq.note_word_touched(w, self.checked_words.len());
                }
                self.checked_words[w].fetch_or(1u64 << (start & 63), Ordering::Release);
                seq.unchecked_handles -= 1;
                if seq.unchecked_handles == 0 {
                    self.all_checked_seq
                        .store(sequence_number, Ordering::Release);
                }

                let bit_mask = 1_u64 << (start & 63);
                if handle.dirty_or_volatile() {
                    let prev = self.dirty_checked_words[w].fetch_and(!bit_mask, Ordering::Relaxed);
                    let consecutive_check = (prev & bit_mask) == 0;
                    handle.reprotect_with_check(false, consecutive_check);
                    action(rg_start, handle.real_size());
                } else if (self.dirty_checked_words[w].load(Ordering::Relaxed) & bit_mask) == 0 {
                    self.dirty_checked_words[w].fetch_or(bit_mask, Ordering::Relaxed);
                }
            }

            return;
        }

        if seq.unchecked_handles == 0 {
            self.all_checked_seq
                .store(sequence_number, Ordering::Release);
            return;
        }

        let mut rg_size = 0_u64;
        let mut next_expected = start;

        let start_word = start >> 6;
        let end_word = last >> 6;
        for w in start_word..=end_word {
            let low_mask = if w == start_word {
                u64::MAX << (start & 63)
            } else {
                u64::MAX
            };
            let high_mask = if w == end_word {
                u64::MAX >> (63 - (last & 63))
            } else {
                u64::MAX
            };
            let range_mask = low_mask & high_mask;

            #[allow(clippy::cast_sign_loss)]
            let seq_word = seq.sequence_bitmap.masks()[w] as u64;
            let unchecked = range_mask & !seq_word;
            if unchecked == 0 {
                continue;
            }

            #[allow(clippy::cast_possible_wrap)]
            {
                if seq_word == 0 {
                    seq.note_word_touched(w, self.checked_words.len());
                }
                seq.sequence_bitmap.masks_mut()[w] = (seq_word | unchecked) as i64;
            }
            self.checked_words[w].fetch_or(unchecked, Ordering::Release);
            seq.unchecked_handles -= unchecked.count_ones() as usize;
            if seq.unchecked_handles == 0 {
                self.all_checked_seq
                    .store(sequence_number, Ordering::Release);
            }

            #[allow(clippy::cast_sign_loss)]
            let dirty_word = self.dirty_bitmap.read_word(w) as u64;
            let clean = unchecked & !dirty_word;
            if clean != 0 && (self.dirty_checked_words[w].load(Ordering::Relaxed) & clean) != clean
            {
                self.dirty_checked_words[w].fetch_or(clean, Ordering::Relaxed);
            }

            let mut dirty = unchecked & dirty_word;
            while dirty != 0 {
                let bit = dirty.trailing_zeros() as usize;
                dirty &= dirty - 1;
                let i = (w << 6) | bit;
                let handle = &self.handles[i];

                if i != next_expected {
                    // Submit handles scanned until the gap as dirty.
                    if rg_size != 0 {
                        action(rg_start, rg_size);
                        rg_size = 0;
                    }

                    rg_start = handle.real_address();
                }

                rg_size += handle.real_size();

                // Mirrors C# `handle.Reprotect(false, (checkMasks[index] &
                // bitValue) == 0)`: the check is "consecutive" when the last
                // sequenced check did not find the handle clean.
                let bit_mask = 1_u64 << bit;
                let prev = self.dirty_checked_words[w].fetch_and(!bit_mask, Ordering::Relaxed);
                let consecutive_check = (prev & bit_mask) == 0;
                handle.reprotect_with_check(false, consecutive_check);

                next_expected = i + 1;
            }
        }

        if rg_size != 0 {
            action(rg_start, rg_size);
        }
    }

    /// Access the underlying handles (for testing / advanced usage).
    /// Mirrors C# `Handles`.
    #[must_use]
    pub fn handles(&self) -> &[Arc<RegionHandle>] {
        &self.handles
    }

    /// Register an action on all handles within the given address range.
    /// The action is automatically removed from a handle after it runs.
    ///
    /// Mirrors C# `RegisterAction(ulong, ulong, RegionSignal)`; the shared
    /// callback is distributed to every covered sub-handle, exactly like the
    /// single C# delegate instance.
    #[allow(clippy::needless_pass_by_value)]
    pub fn register_action(
        &self,
        address: u64,
        size: u64,
        action: Arc<dyn Fn(u64, u64) + Send + Sync>,
    ) {
        let (start, last) = self.handle_range(address, size);

        for handle in &self.handles[start..=last] {
            handle.register_action_shared(Arc::clone(&action));
        }
    }

    /// Clear pending `pre_action` callbacks on idle granular handles covered by
    /// `[address, address + size)` for which `should_clear(h_addr, h_size)` holds,
    /// lifting page protection so subsequent CPU reads avoid redundant page faults.
    pub fn clear_pre_actions_in_range(
        &self,
        address: u64,
        size: u64,
        should_clear: &dyn Fn(u64, u64) -> bool,
    ) {
        if size == 0 {
            return;
        }
        let clamped_start = address.max(self.address);
        let clamped_end = address
            .saturating_add(size)
            .min(self.address.saturating_add(self.size));
        if clamped_start >= clamped_end {
            return;
        }
        let (start, last) = self.handle_range(clamped_start, clamped_end - clamped_start);
        for handle in &self.handles[start..=last] {
            let h_addr = handle.real_address();
            let h_size = handle.real_size();
            handle.clear_pre_action_if_idle(&|| should_clear(h_addr, h_size));
        }
    }

    /// Register a precise action on all handles within the given address range.
    ///
    /// Mirrors C# `RegisterPreciseAction(ulong, ulong, PreciseRegionSignal)`.
    /// The shared callback is cloned (via `Arc`) for each sub-handle, then
    /// wrapped in a `Box` to satisfy `RegionHandle::register_precise_action`.
    // Takes the `Arc` by value: callers transfer one shared reference that is
    // then distributed (cloned) across the covered sub-handles.
    #[allow(clippy::needless_pass_by_value)]
    pub fn register_precise_action(
        &self,
        address: u64,
        size: u64,
        action: Arc<dyn Fn(u64, u64, bool) -> bool + Send + Sync>,
    ) {
        let (start, last) = self.handle_range(address, size);

        for handle in &self.handles[start..=last] {
            let cloned = Arc::clone(&action);
            handle.register_precise_action(Box::new(move |a, s, w| cloned(a, s, w)));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::enums::MemoryPermission;
    use crate::tracking::{MemoryTracking, TrackableMemory};
    use std::sync::atomic::AtomicU64;

    struct MockMem;
    impl TrackableMemory for MockMem {
        fn is_range_mapped(&self, _va: u64, _size: u64) -> bool {
            true
        }
        fn tracking_reprotect(&self, _va: u64, _size: u64, _perm: MemoryPermission, _guest: bool) {}
    }

    fn make_tracking() -> MemoryTracking {
        MemoryTracking::new(Box::new(MockMem), 4096, false)
    }

    #[test]
    fn granular_tracking() {
        let tracking = make_tracking();
        let multi =
            tracking.begin_granular_tracking(0x0, 0x4000, None, 0x1000, 0, RegionFlags::NONE);
        assert_eq!(multi.handles().len(), 4);
        assert!(multi.dirty());
    }

    #[test]
    fn query_modified_reports_dirty() {
        let tracking = make_tracking();
        let multi =
            tracking.begin_granular_tracking(0x0, 0x4000, None, 0x1000, 0, RegionFlags::NONE);

        let total = Arc::new(AtomicU64::new(0));
        let t = total.clone();
        multi.query_modified(&move |_addr, size| {
            t.fetch_add(size, Ordering::Relaxed);
        });
        // All 4 pages should be dirty initially
        assert_eq!(total.load(Ordering::Relaxed), 0x4000);
    }

    #[test]
    fn force_dirty_range() {
        let tracking = make_tracking();
        let multi =
            tracking.begin_granular_tracking(0x0, 0x4000, None, 0x1000, 0, RegionFlags::NONE);

        // Consume all dirty flags
        multi.query_modified(&|_a, _s| {});
        assert!(!multi.dirty());

        // Force only page 1 dirty
        multi.force_dirty(0x1000, 0x1000);
        assert!(multi.dirty(), "force_dirty sets the aggregate flag");

        let dirty_addr = Arc::new(AtomicU64::new(0));
        let d = dirty_addr.clone();
        multi.query_modified(&move |addr, _size| {
            d.store(addr, Ordering::Relaxed);
        });
        assert_eq!(dirty_addr.load(Ordering::Relaxed), 0x1000);
    }

    #[test]
    fn write_event_signals_parent_dirty_flag() {
        let tracking = make_tracking();
        let multi =
            tracking.begin_granular_tracking(0x0, 0x4000, None, 0x1000, 0, RegionFlags::NONE);

        multi.query_modified(&|_a, _s| {});
        assert!(!multi.dirty());

        // A guest write to one sub-region raises the aggregate dirty flag
        // through the parent signal (C# `Parent?.SignalWrite()`).
        assert!(tracking.virtual_memory_event(0x2000, 4, true, false, None, false));
        assert!(multi.dirty());
    }

    #[test]
    fn inherits_state_from_larger_handle() {
        let tracking = make_tracking();

        // A dirty two-page handle...
        let old = tracking.begin_tracking(0x0, 0x2000, 0, RegionFlags::NONE);
        old.force_dirty();

        // ...inherited by a granular handle over four pages.
        let multi = tracking.begin_granular_tracking(
            0x0,
            0x4000,
            Some(vec![old]),
            0x1000,
            0,
            RegionFlags::NONE,
        );

        // The two inherited pages are dirty; the two fresh ones are dirty
        // too (new handles are born dirty).
        assert!(multi.handles()[0].dirty());
        assert!(multi.handles()[1].dirty());
        assert!(multi.handles()[2].dirty());
        assert!(multi.handles()[3].dirty());

        // The old handle was disposed: only the four granular regions
        // remain.
        assert_eq!(tracking.get_region_count(), 4);
    }

    #[test]
    fn inherits_granularity_matched_handle() {
        let tracking = make_tracking();

        let old = tracking.begin_tracking(0x1000, 0x1000, 0, RegionFlags::NONE);
        old.reprotect(false);
        assert!(!old.dirty());

        let multi = tracking.begin_granular_tracking(
            0x0,
            0x3000,
            Some(vec![old]),
            0x1000,
            0,
            RegionFlags::NONE,
        );

        // The matching handle was adopted as-is: it keeps its clean state
        // while the fill handles are born dirty.
        assert!(multi.handles()[0].dirty());
        assert!(!multi.handles()[1].dirty());
        assert!(multi.handles()[2].dirty());

        // Its dirty bit now lives in the shared bitmap: a write event both
        // dirties the handle and shows up in a range query.
        assert!(tracking.virtual_memory_event(0x1000, 4, true, false, None, false));
        assert!(multi.handles()[1].dirty());
    }

    #[test]
    fn query_modified_seq_clean_fast_exit_and_dirty_recovery() {
        let tracking = make_tracking();
        let multi =
            tracking.begin_granular_tracking(0x0, 0x8000, None, 0x1000, 0, RegionFlags::NONE);

        // First sequenced query consumes all 8 pages.
        let calls = AtomicU64::new(0);
        multi.query_modified_seq(
            0x0,
            0x8000,
            &|_a, s| {
                calls.fetch_add(s, Ordering::Relaxed);
            },
            1,
        );
        assert_eq!(calls.load(Ordering::Relaxed), 0x8000);

        // Across multiple new sequence numbers with no writes, the lock-free
        // clean-bitmap fast-exit must report zero bytes for both multi-page
        // and single-page queries.
        for seq in 2..=6 {
            calls.store(0, Ordering::Relaxed);
            multi.query_modified_seq(
                0x0,
                0x8000,
                &|_a, s| {
                    calls.fetch_add(s, Ordering::Relaxed);
                },
                seq,
            );
            assert_eq!(calls.load(Ordering::Relaxed), 0);

            multi.query_modified_seq(
                0x2000,
                0x1000,
                &|_a, s| {
                    calls.fetch_add(s, Ordering::Relaxed);
                },
                seq,
            );
            assert_eq!(calls.load(Ordering::Relaxed), 0);
        }

        // Writing a single page must still be observed on the next query.
        assert!(tracking.virtual_memory_event(0x3000, 16, true, false, None, false));
        let dirty_start = AtomicU64::new(0);
        calls.store(0, Ordering::Relaxed);
        multi.query_modified_seq(
            0x0,
            0x8000,
            &|a, s| {
                dirty_start.store(a, Ordering::Relaxed);
                calls.fetch_add(s, Ordering::Relaxed);
            },
            7,
        );
        assert_eq!(dirty_start.load(Ordering::Relaxed), 0x3000);
        assert_eq!(calls.load(Ordering::Relaxed), 0x1000);
    }
}
