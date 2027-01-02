// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Bitmap-backed multi-region tracking handle.
//!
//! Mirrors C# `MultiRegionHandle` and `IMultiRegionHandle`.

use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use parking_lot::Mutex;

use super::MemoryTracking;
use super::ReprotectBatch;
use super::SmallCopyVec;
use super::bitmap::BitMap;
use super::concurrent_bitmap::{BitmapWatcher, ConcurrentBitmap};
use super::flags::RegionFlags;
use super::flush_batched_reprotects;
use super::region_handle::{RegionHandle, SharedRegionSignal, SubPageHandler};

/// Capacity of the lock-free faulted-page ring on [`MultiRegionHandle`].
pub const FAULT_PAGE_RING_CAP: usize = 128;

/// Sentinel page index stored in [`FaultPageRing`] when a child handle is
/// detached or its page index exceeds `u32::MAX - 1`, forcing a full re-arm.
const FAULT_RING_OVERFLOW_PAGE: u32 = u32::MAX;

/// Wait-free 128-entry faulted-page ring paired with `fault_disarm_gen` so
/// callers can fold `1..=128` isolated CPU-fault disarms into an incremental
/// re-arm instead of walking every modified span.
pub struct FaultPageRing {
    /// Monotonic count of completed fault-disarms (`fault_disarm_gen`).
    disarm_gen: AtomicU64,
    /// Monotonic slot reservation cursor claimed before publishing a slot.
    claim_seq: AtomicU64,
    /// 128-entry lock-free ring packing `((tag_nonzero: u32) << 32) | (page_idx: u32)`.
    slots: [AtomicU64; FAULT_PAGE_RING_CAP],
}

impl FaultPageRing {
    pub(super) const fn new() -> Self {
        Self {
            disarm_gen: AtomicU64::new(0),
            claim_seq: AtomicU64::new(0),
            slots: [const { AtomicU64::new(0) }; FAULT_PAGE_RING_CAP],
        }
    }

    #[inline]
    pub(super) fn disarm_gen(&self) -> u64 {
        self.disarm_gen.load(Ordering::Acquire)
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    pub(super) fn record_fault(&self, page_idx: usize) {
        let seq = self.claim_seq.fetch_add(1, Ordering::AcqRel);
        let page_u32 = u32::try_from(page_idx).unwrap_or(FAULT_RING_OVERFLOW_PAGE);
        let tag = (seq & 0x7FFF_FFFF) + 1;
        let packed = (tag << 32) | u64::from(page_u32);
        self.slots[(seq as usize) & (FAULT_PAGE_RING_CAP - 1)].store(packed, Ordering::Release);
        self.disarm_gen.fetch_add(1, Ordering::SeqCst);
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    pub(super) fn record_overflow(&self) {
        let seq = self.claim_seq.fetch_add(1, Ordering::AcqRel);
        let tag = (seq & 0x7FFF_FFFF) + 1;
        let packed = (tag << 32) | u64::from(FAULT_RING_OVERFLOW_PAGE);
        self.slots[(seq as usize) & (FAULT_PAGE_RING_CAP - 1)].store(packed, Ordering::Release);
        self.disarm_gen.fetch_add(1, Ordering::SeqCst);
    }

    /// Lock-free read of the `0..=16` faulted page indices recorded since
    /// `saved_gen`.
    ///
    /// Returns `Some(([pages], count, cur_gen))` when `0..=16` fault disarms
    /// occurred with no overflow, no detached handles, and no in-flight writer;
    /// returns `None` otherwise (caller falls back to a full re-arm).
    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    pub(super) fn take_since(
        &self,
        saved_gen: u64,
    ) -> Option<([usize; FAULT_PAGE_RING_CAP], usize, u64)> {
        let cur_gen = self.disarm_gen.load(Ordering::Acquire);
        let cur_claim = self.claim_seq.load(Ordering::Acquire);
        if cur_claim != cur_gen {
            return None;
        }
        let delta = cur_gen.checked_sub(saved_gen)?;
        if delta == 0 {
            return Some(([0; FAULT_PAGE_RING_CAP], 0, cur_gen));
        }
        if delta > FAULT_PAGE_RING_CAP as u64 {
            return None;
        }
        let count = delta as usize;
        let mut pages = [0usize; FAULT_PAGE_RING_CAP];
        for (i, slot_out) in pages.iter_mut().take(count).enumerate() {
            let seq = saved_gen + i as u64;
            let expected_tag = (seq & 0x7FFF_FFFF) + 1;
            let packed =
                self.slots[(seq as usize) & (FAULT_PAGE_RING_CAP - 1)].load(Ordering::Acquire);
            if (packed >> 32) != expected_tag {
                return None;
            }
            let page_u32 = packed as u32;
            if page_u32 == FAULT_RING_OVERFLOW_PAGE {
                return None;
            }
            *slot_out = page_u32 as usize;
        }
        Some((pages, count, cur_gen))
    }

    /// Cheap lock-free check for whether `saved_gen` is still within the
    /// unoverflowed 16-entry window (`delta <= 16` and no in-flight writer).
    #[inline]
    pub(super) fn can_fold_since(&self, saved_gen: u64) -> bool {
        let cur_gen = self.disarm_gen.load(Ordering::Acquire);
        let cur_claim = self.claim_seq.load(Ordering::Acquire);
        cur_claim == cur_gen
            && cur_gen
                .checked_sub(saved_gen)
                .is_some_and(|d| d <= FAULT_PAGE_RING_CAP as u64)
    }
}

/// Shared parent-side `pre_action` tracking bundle owned by [`MultiRegionHandle`]
/// and referenced via a single [`Arc`] from every child [`RegionHandle`].
///
/// Consolidates the fault ring, lift disarm generation, Dekker disarm-start
/// sequence, per-page armed bitmap, and `OnceLock<SharedRegionSignal>` callback
/// so [`MultiRegionHandle::arm_action_spans_batched`] performs zero per-page
/// `Arc::clone` RMWs and 1 `armed_words` `fetch_or` per 64-page word.
pub struct ParentPreActionTracking {
    /// Wait-free 16-entry faulted-page ring + monotonic counter incremented
    /// under a child's `pre_action` lock when a CPU fault / host access
    /// consumes an armed `pre_action` (or a child handle is detached).
    pub(super) fault_ring: FaultPageRing,
    /// Monotonic counter incremented under a child's `pre_action` lock when
    /// `clear_pre_action_flag_if_idle` cleanly lifts read protection.
    pub(super) lift_disarm_gen: AtomicU64,
    /// Monotonic counter incremented with `SeqCst` before clearing a child's
    /// bit in `armed_words`, allowing batched per-word `fetch_or` arming to
    /// detect and reconcile any concurrent disarm lock-free.
    pub(super) disarm_start_seq: AtomicU64,
    /// Lock-free per-page bitmap mirroring each child handle's armed
    /// `pre_action` state (`1` bit = child has an armed `pre_action`).
    pub(super) armed_words: Box<[AtomicU64]>,
    /// Shared `pre_action` callback initialized once on first arm so child
    /// handles arm/disarm by flipping an enum tag with zero `Arc::clone`/`drop`.
    pub(super) shared_action: OnceLock<SharedRegionSignal>,
}

impl ParentPreActionTracking {
    fn new(word_count: usize) -> Self {
        let armed_words = (0..word_count)
            .map(|_| AtomicU64::new(0))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self {
            fault_ring: FaultPageRing::new(),
            lift_disarm_gen: AtomicU64::new(0),
            disarm_start_seq: AtomicU64::new(0),
            armed_words,
            shared_action: OnceLock::new(),
        }
    }
}

/// Extends `run` when `(addr, size, perm)` is contiguous with the current run,
/// or flushes `run` via `emit` and starts a new run otherwise.
#[inline]
fn coalesce_arm_run(
    run: &mut Option<super::HostReprotectUpdate>,
    addr: u64,
    size: u64,
    perm: crate::enums::MemoryPermission,
    mut emit: impl FnMut(u64, u64, crate::enums::MemoryPermission),
) {
    match run {
        Some((r_addr, r_size, r_perm))
            if *r_perm == perm && r_addr.saturating_add(*r_size) == addr =>
        {
            *r_size = r_size.saturating_add(size);
        }
        Some((r_addr, r_size, r_perm)) => {
            emit(*r_addr, *r_size, *r_perm);
            *r_addr = addr;
            *r_size = size;
            *r_perm = perm;
        }
        None => *run = Some((addr, size, perm)),
    }
}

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
    /// Set when a `whole == true` query checked every handle in `sequence_number`
    /// without writing per-word `sequence_bitmap` / `checked_words` entries.
    /// Lazily materialized only if [`MultiRegionHandle::force_dirty`] runs before
    /// the next sequence rollover.
    whole_checked: bool,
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

/// Lock-free L2 word-summary bitmap (1 bit per 64-bit word) with a monotonic
/// epoch + in-flight counter so readers never observe a transient `0` dip while
/// a concurrent clearer verifies emptiness.
struct WordSummary {
    word_count: usize,
    words: Box<[AtomicU64]>,
    /// High 32 bits: monotonic clear epoch. Low 32 bits: clears in flight.
    clear_state: AtomicU64,
}

impl WordSummary {
    fn new(word_count: usize, set: bool) -> Self {
        let summary_words = word_count.div_ceil(64).max(1);
        let words = (0..summary_words)
            .map(|sw| {
                let init = if set {
                    let rem = word_count.saturating_sub(sw << 6);
                    if rem >= 64 {
                        u64::MAX
                    } else if rem == 0 {
                        0
                    } else {
                        (1_u64 << rem) - 1
                    }
                } else {
                    0
                };
                AtomicU64::new(init)
            })
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self {
            word_count,
            words,
            clear_state: AtomicU64::new(0),
        }
    }

    #[inline]
    fn summary_len(&self) -> usize {
        self.words.len()
    }

    #[inline]
    const fn valid_mask(&self, sw: usize) -> u64 {
        let rem = self.word_count.saturating_sub(sw << 6);
        if rem >= 64 {
            u64::MAX
        } else if rem == 0 {
            0
        } else {
            (1_u64 << rem) - 1
        }
    }

    /// Marks word `w` active. Must be called AFTER publishing the underlying
    /// `SeqCst` update to word `w`.
    #[inline]
    fn mark(&self, w: usize) {
        let sw = w >> 6;
        let sb = 1_u64 << (w & 63);
        if (self.words[sw].load(Ordering::SeqCst) & sb) == 0 {
            self.words[sw].fetch_or(sb, Ordering::SeqCst);
        }
    }

    /// Clears word `w`'s summary bit if `still_needs_bit()` (which MUST inspect
    /// the underlying word(s) with `Ordering::SeqCst`) returns `false`.
    #[inline]
    fn clear_if(&self, w: usize, still_needs_bit: impl FnOnce() -> bool) {
        let sw = w >> 6;
        let sb = 1_u64 << (w & 63);
        if (self.words[sw].load(Ordering::Acquire) & sb) == 0 {
            return;
        }
        self.clear_state
            .fetch_add(0x0000_0001_0000_0001, Ordering::SeqCst);
        self.words[sw].fetch_and(!sb, Ordering::SeqCst);
        if still_needs_bit() {
            self.words[sw].fetch_or(sb, Ordering::SeqCst);
        }
        self.clear_state.fetch_sub(1, Ordering::SeqCst);
    }

    /// Reads summary word `sw` without ever returning a false `0` during a
    /// concurrent `clear_if`.
    #[inline]
    fn read_word(&self, sw: usize) -> u64 {
        let s0 = self.clear_state.load(Ordering::Acquire);
        let val = self.words[sw].load(Ordering::Acquire);
        if s0.trailing_zeros() >= 32 && self.clear_state.load(Ordering::Acquire) == s0 {
            return val;
        }
        self.valid_mask(sw)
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
    /// Shared `dirty_ahead` flag observed by all non-reparented child handles
    /// so [`Self::set_dirty_ahead`] toggles the entire arena in O(1).
    dirty_ahead: Arc<AtomicBool>,
    /// `true` when at least one child handle was inherited from a previous
    /// `MultiRegionHandle` and therefore tracks `dirty_ahead` locally.
    has_reparented_dirty_ahead: bool,
    /// Shared parent-side `pre_action` tracking bundle (`fault_ring`,
    /// `lift_disarm_gen`, `disarm_start_seq`, `armed_words`, `shared_action`).
    pre_action_tracking: Arc<ParentPreActionTracking>,
    /// Lock-free per-page bitmap mirroring each child handle's `is_volatile()`
    /// state (`1` bit = child handle is currently volatile).
    ///
    /// Maintained under the strict subset invariant `volatile_words ⊆ actual_volatile`:
    /// set with `Release` AFTER a child promotes to volatile and cleared with
    /// `Release` BEFORE a child demotes from volatile.
    volatile_words: Box<[AtomicU64]>,
    /// `true` when every child handle `i` spans exactly
    /// `[address + i * granularity, granularity)`, letting hot dirty scans
    /// compute page addresses arithmetically without chasing `self.handles[i]`.
    uniform_page_bounds: bool,
    /// Shared flag set to `true` if any child handle is or becomes unmapped,
    /// gating the lock-free `O(pages / 64)` bitmap scan in
    /// [`Self::extend_clean_arm_ahead_bounds`].
    any_unmapped: Arc<AtomicBool>,
    /// Sequence number at which every sub-handle was already checked (`unchecked_handles == 0`),
    /// enabling a 1-instruction lock-free early exit in `query_modified_seq`.
    all_checked_seq: AtomicI32,
    /// Lock-free state guarding whole-buffer pure-volatile fast queries without
    /// acquiring `self.seq`: bit `0` (`WHOLE_READY_BIT`) is `1` iff `self.seq`
    /// is currently in the pristine `whole_checked` state (`touched_words`
    /// empty, `!touched_overflow`, `unchecked_handles == 0`), and bits `1..64`
    /// hold a monotonic epoch incremented under `self.seq` on every locked
    /// mutation (`force_dirty` or locked `query_modified_seq_inner`).
    whole_state: AtomicU64,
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
    /// Handles whose clean checks still count towards being infrequently
    /// written (`1` bit per handle), so clean queries over large ranges only
    /// visit those instead of every handle.
    counting_words: Box<[AtomicU64]>,
    /// L2 summary over `dirty_checked_words` and `counting_words`: bit `w` is
    /// set whenever `(dirty_checked_words[w] & valid_word_mask(w)) != valid_word_mask(w)`
    /// or `counting_words[w] != 0`.
    clean_work_summary: WordSummary,
    /// L2 summary over `counting_words`: bit `w` is set whenever
    /// `counting_words[w] != 0`, letting [`Self::note_skipped_clean_checks`]
    /// exit in O(1) when zero words are counting.
    counting_summary: WordSummary,
    /// Maximum dirty pages past the queried range that a sequenced query may
    /// consume along with it (see [`Self::set_read_ahead`]).
    read_ahead: AtomicUsize,
    seq: Mutex<SequenceState>,
}

impl MultiRegionHandle {
    /// Create a new multi-region handle.
    ///
    /// Mirrors the C# `MultiRegionHandle` constructor, including inheriting
    /// state from existing handles: gaps are filled with new handles, and
    /// old handles larger than the granularity copy their state onto new
    /// granular handles and are disposed (dropped).
    #[allow(clippy::too_many_lines)]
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
        let word_count = handle_count.div_ceil(64).max(1);
        let dirty_bitmap = Arc::new(ConcurrentBitmap::new(handle_count, true));
        let dirty = Arc::new(AtomicBool::new(true));
        let dirty_ahead = Arc::new(AtomicBool::new(false));
        let any_unmapped = Arc::new(AtomicBool::new(false));
        let mut has_reparented_dirty_ahead = false;
        let pre_action_tracking = Arc::new(ParentPreActionTracking::new(word_count));
        let mut wire = |handle: &RegionHandle, bit_idx: usize| {
            handle.set_parent_dirty_flag(Arc::clone(&dirty));
            if !handle.set_parent_dirty_ahead(Arc::clone(&dirty_ahead)) {
                has_reparented_dirty_ahead = true;
            }
            if !handle.set_parent_any_unmapped(Arc::clone(&any_unmapped)) {
                any_unmapped.store(true, Ordering::Release);
            }
            handle.set_parent_pre_action_tracking(Arc::clone(&pre_action_tracking), bit_idx);
        };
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
                tracking.begin_tracking_bitmap_bulk(
                    address,
                    granularity,
                    &dirty_bitmap,
                    i..start_index,
                    id,
                    flags,
                    |fill, bit| {
                        wire(&fill, bit);
                        handles.push(Arc::new(fill));
                    },
                );
                i = i.max(start_index);

                // Mirrors C# `lock (tracking.TrackingLock)` around the
                // state transfer.
                let _guard = tracking.inner().tracking_lock.lock();

                if old_handle.size() == granularity {
                    wire(&old_handle, i);
                    old_handle.replace_bitmap(&dirty_bitmap, i);
                    handles.push(Arc::new(old_handle));
                    i += 1;
                } else {
                    #[allow(clippy::cast_possible_truncation)]
                    let end_index =
                        ((old_handle.real_end_address() - address) / granularity) as usize;

                    tracking.begin_tracking_bitmap_bulk(
                        address,
                        granularity,
                        &dirty_bitmap,
                        i..end_index,
                        id,
                        flags,
                        |split, bit| {
                            wire(&split, bit);
                            split.reprotect(old_handle.dirty());

                            if let Some(signal) = old_handle.pre_action_shared() {
                                split.register_action_shared(signal);
                            }

                            handles.push(Arc::new(split));
                        },
                    );
                    i = i.max(end_index);

                    // Mirrors C# `handle.Dispose()`: unlink the old handle.
                    drop(old_handle);
                }
            }
        }

        // Fill any remaining space with new handles.
        tracking.begin_tracking_bitmap_bulk(
            address,
            granularity,
            &dirty_bitmap,
            i..handle_count,
            id,
            flags,
            |handle, bit| {
                wire(&handle, bit);
                handles.push(Arc::new(handle));
            },
        );

        let mut volatile_raw = vec![0_u64; word_count];
        let mut uniform_page_bounds = true;
        for (idx, handle) in handles.iter().enumerate() {
            if handle.is_volatile() {
                volatile_raw[idx >> 6] |= 1_u64 << (idx & 63);
            }
            if handle.unmapped() {
                any_unmapped.store(true, Ordering::Release);
            }
            let expected = address + idx as u64 * granularity;
            if handle.address() != expected
                || handle.size() != granularity
                || handle.real_address() != expected
                || handle.real_size() != granularity
            {
                uniform_page_bounds = false;
            }
        }
        let volatile_words = volatile_raw
            .into_iter()
            .map(AtomicU64::new)
            .collect::<Vec<_>>()
            .into_boxed_slice();

        let checked_words = (0..word_count)
            .map(|_| AtomicU64::new(0))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let dirty_checked_words = (0..word_count)
            .map(|_| AtomicU64::new(0))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        // Inherited handles may already have volatile progress.
        let counting_words = (0..word_count)
            .map(|w| {
                let rem = handle_count.saturating_sub(w << 6);
                let init = if rem >= 64 {
                    u64::MAX
                } else if rem == 0 {
                    0
                } else {
                    (1_u64 << rem) - 1
                };
                AtomicU64::new(init)
            })
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let has_handles = handle_count != 0;
        let clean_work_summary = WordSummary::new(word_count, has_handles);
        let counting_summary = WordSummary::new(word_count, has_handles);

        Self {
            handles,
            address,
            granularity,
            size,
            dirty_bitmap,
            dirty,
            dirty_ahead,
            has_reparented_dirty_ahead,
            pre_action_tracking,
            volatile_words,
            uniform_page_bounds,
            any_unmapped,
            all_checked_seq: AtomicI32::new(i32::MIN),
            whole_state: AtomicU64::new(0),
            seq_num_atomic: AtomicI32::new(i32::MIN),
            checked_words,
            dirty_checked_words,
            counting_words,
            clean_work_summary,
            counting_summary,
            read_ahead: AtomicUsize::new(0),
            seq: Mutex::new(SequenceState {
                sequence_number: 0,
                sequence_bitmap: BitMap::new(handle_count),
                unchecked_handles: handle_count,
                touched_words: Vec::new(),
                touched_overflow: false,
                whole_checked: false,
            }),
        }
    }

    /// [`Self::classify_range_fast`] result: no dirty or volatile pages intersect the range.
    pub const RANGE_CLEAN: u8 = 0;
    /// [`Self::classify_range_fast`] result: only volatile pages are dirty, with at least one clean page in the range.
    pub const RANGE_VOLATILE_PARTIAL: u8 = 1;
    /// [`Self::classify_range_fast`] result: every covered page in the range is marked volatile.
    pub const RANGE_VOLATILE_ALL: u8 = 2;
    /// [`Self::classify_range_fast`] result: at least one non-volatile page is dirty in the range.
    pub const RANGE_NON_VOLATILE_DIRTY: u8 = 3;

    /// Monotonic counter incremented whenever a CPU fault or host access
    /// consumes an armed `pre_action` on any child handle (or a child handle is
    /// detached).
    #[inline]
    #[must_use]
    pub fn fault_disarm_gen(&self) -> u64 {
        self.pre_action_tracking.fault_ring.disarm_gen()
    }

    /// Monotonic counter incremented whenever any child page's bit in
    /// `dirty_bitmap` transitions from `0` to `1`.
    #[inline]
    #[must_use]
    pub fn dirty_bitmap_gen(&self) -> u64 {
        self.dirty_bitmap.dirty_gen()
    }

    /// Reads the `0..=16` child page indices whose `pre_action` was consumed by
    /// a CPU fault or host access since `saved_gen`.
    ///
    /// Returns `Some((pages, count, cur_gen))` when `0..=16` faults occurred
    /// without overflow, handle detachment, or an in-flight writer; returns
    /// `None` when the caller must fall back to a full re-arm walk.
    #[inline]
    #[must_use]
    pub fn take_faulted_pages_since(
        &self,
        saved_gen: u64,
    ) -> Option<([usize; FAULT_PAGE_RING_CAP], usize, u64)> {
        self.pre_action_tracking.fault_ring.take_since(saved_gen)
    }

    /// Lock-free check for whether `saved_gen` is still within the unoverflowed
    /// 16-entry fault ring window (`delta <= 16`).
    #[inline]
    #[must_use]
    pub fn can_fold_faults_since(&self, saved_gen: u64) -> bool {
        self.pre_action_tracking
            .fault_ring
            .can_fold_since(saved_gen)
    }

    /// Monotonic counter incremented whenever `clear_pre_action_flag_if_idle`
    /// cleanly lifts read protection on any child handle.
    #[inline]
    #[must_use]
    pub fn lift_disarm_gen(&self) -> u64 {
        self.pre_action_tracking
            .lift_disarm_gen
            .load(Ordering::Acquire)
    }

    /// Records that child handle `idx` is now volatile in the lock-free mirror.
    /// Must be called AFTER the child handle has published `is_volatile = true`.
    #[inline]
    fn set_volatile_bit(&self, idx: usize) {
        self.volatile_words[idx >> 6].fetch_or(1_u64 << (idx & 63), Ordering::Release);
    }

    /// Clears child handle `idx` from the lock-free volatile mirror.
    /// Must be called BEFORE the child handle clears `is_volatile`.
    #[inline]
    fn clear_volatile_bit(&self, idx: usize) {
        self.volatile_words[idx >> 6].fetch_and(!(1_u64 << (idx & 63)), Ordering::Release);
    }

    /// Whether any sub-region has been written to since the last full query.
    /// Mirrors C# `Dirty`.
    #[must_use]
    pub fn dirty(&self) -> bool {
        self.dirty.load(Ordering::Acquire)
    }

    /// Relaxed check of the coarse dirty flag for clean-pool fast-skips
    /// without issuing an atomic RMW (`xchg`) on the shared cache line.
    #[inline]
    #[must_use]
    pub fn is_dirty_relaxed(&self) -> bool {
        self.dirty.load(Ordering::Relaxed)
    }

    /// Allow or disallow dirty-ahead on every child handle in O(1) without
    /// walking all 4 KiB handles under `tracking_lock` (except on the rare
    /// inherited-handle fallback).
    ///
    /// Preserves [`RegionHandle::set_dirty_ahead`]'s linearizability: once
    /// `set_dirty_ahead(false)` returns, no in-flight fault handler inside
    /// `tracking_lock` can still dirty sibling pages ahead.
    pub fn set_dirty_ahead(&self, allowed: bool) {
        let Some(first) = self.handles.first() else {
            return;
        };
        if !self.has_reparented_dirty_ahead {
            if self.dirty_ahead.load(Ordering::Acquire) == allowed {
                return;
            }
            if allowed {
                self.dirty_ahead.store(true, Ordering::Release);
            } else {
                let _lock = first.tracking().tracking_lock.lock();
                self.dirty_ahead.store(false, Ordering::Release);
            }
            return;
        }
        let _lock = first.tracking().tracking_lock.lock();
        self.dirty_ahead.store(allowed, Ordering::Release);
        for handle in &self.handles {
            handle.set_local_dirty_ahead(allowed);
        }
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

        let (start, last) = self.handle_range(address, size);

        {
            let mut seq = self.seq.lock();
            let cur_ws = self.whole_state.load(Ordering::Relaxed);
            self.whole_state
                .store((cur_ws & !1).wrapping_add(2), Ordering::SeqCst);
            let prev_all = self.all_checked_seq.swap(i32::MIN, Ordering::SeqCst);
            if prev_all != i32::MIN && seq.whole_checked {
                seq.sequence_number = prev_all;
                self.seq_num_atomic.store(prev_all, Ordering::Release);
            }
            if seq.whole_checked {
                // Lazily materialize full `sequence_bitmap` + `checked_words`
                // minus `start..=last` only on the rare `whole -> force_dirty`
                // path, so hot `whole == true` searches perform zero per-word
                // bitmap writes or `checked_words` RMWs while preserving exact
                // per-page checked state for every untouched page.
                let start_word = start >> 6;
                let end_word = last >> 6;
                let masks = seq.sequence_bitmap.masks_mut();
                for (w, (mask_slot, checked)) in
                    masks.iter_mut().zip(self.checked_words.iter()).enumerate()
                {
                    let mut mask = self.valid_word_mask(w);
                    if (start_word..=end_word).contains(&w) {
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
                        mask &= !(low & high);
                    }
                    #[allow(clippy::cast_possible_wrap)]
                    {
                        *mask_slot = mask as i64;
                    }
                    checked.store(mask, Ordering::Release);
                }
                seq.touched_overflow = true;
                seq.touched_words.clear();
                seq.unchecked_handles = last - start + 1;
                seq.whole_checked = false;
            } else {
                for i in start..=last {
                    if seq.sequence_bitmap.clear_bit(i) {
                        seq.unchecked_handles += 1;
                    }
                    self.checked_words[i >> 6].fetch_and(!(1u64 << (i & 63)), Ordering::Release);
                }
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
        if !self.dirty.load(Ordering::Relaxed) {
            return;
        }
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
                if !handle.is_volatile() {
                    handle.reprotect(false);
                    if handle.is_volatile() {
                        self.set_volatile_bit(start);
                    }
                }
                action(rg_start, handle.real_size());
            }

            return;
        }

        let mut rg_size = 0_u64;
        // Mirrors the C# `prevHandle` gap logic in `ParseDirtyBits`: a clean
        // handle between dirty ones flushes the accumulated range and the
        // next dirty handle restarts it at its real address.
        let mut next_expected = start;
        let mut dirty_indices = SmallCopyVec::<usize, 16>::new(0);
        let mut runs = SmallCopyVec::<(u64, u64), 8>::new((0, 0));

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
                        runs.push((rg_start, rg_size));
                        rg_size = 0;
                    }

                    rg_start = handle.real_address();
                }

                // Mirrors the C# re-check of `handle.Dirty` after reading the
                // bitmap word. Already-volatile handles stay latched dirty +
                // READ_WRITE, so exclude them from reprotection to avoid
                // heap allocations and `tracking_lock` acquisition.
                if handle.dirty() {
                    rg_size += handle.real_size();
                    if !handle.is_volatile() {
                        dirty_indices.push(i);
                    }
                }

                next_expected = i + 1;
            }
        }

        if rg_size != 0 {
            runs.push((rg_start, rg_size));
        }

        // Write-protect every non-volatile dirty page in one coalesced batch
        // BEFORE invoking any `action` callback so concurrent guest writes
        // cannot be missed after guest RAM is read.
        if !dirty_indices.is_empty() {
            let indices = dirty_indices.as_slice();
            let tracking = self.handles[indices[0]].tracking();
            let mut pending = Vec::with_capacity(indices.len() * 2);
            {
                let _lock = tracking.tracking_lock.lock();
                for &idx in indices {
                    self.handles[idx].reprotect_deferred(false, false, &mut pending);
                    if self.handles[idx].is_volatile() {
                        self.set_volatile_bit(idx);
                    }
                }
                flush_batched_reprotects(tracking, &mut pending);
            }
        }

        for &(run_addr, run_size) in runs.as_slice() {
            action(run_addr, run_size);
        }
    }

    /// O(dirty-word) scan of the whole multi-region handle separating
    /// non-volatile write faults from already-volatile pages without acquiring
    /// `self.seq` or touching `sequence_bitmap`.
    ///
    /// - Always consumes and batch-reprotects every dirty non-volatile page
    ///   (advancing its volatile heuristic via `reprotect_with_check_deferred`
    ///   so frequently-written pages promote to volatile without `sequence_bitmap`
    ///   overhead) and invokes `action(addr, size, false)` for each coalesced run.
    /// - When `include_volatile` is `true`, also invokes `action(addr, size, true)`
    ///   for each coalesced run of already-volatile pages.
    /// - When `include_volatile` is `false`, skips already-volatile pages and
    ///   exits in O(1) via `self.dirty` whenever no non-volatile write occurred.
    /// - Invokes `on_newly_volatile(page_idx)` BEFORE any `action` callback for
    ///   every page that promoted to volatile during this batch.
    ///
    /// Returns `true` if any page observed during the scan is volatile.
    #[must_use]
    pub fn query_modified_skip_volatile(
        &self,
        include_volatile: bool,
        on_newly_volatile: &dyn Fn(usize),
        action: &dyn Fn(u64, u64, bool),
    ) -> bool {
        if self.handles.is_empty() {
            return false;
        }
        if include_volatile {
            self.dirty.swap(false, Ordering::AcqRel);
        } else if !self.dirty.load(Ordering::Relaxed) || !self.dirty.swap(false, Ordering::AcqRel) {
            return false;
        }

        let end_word = (self.handles.len() - 1) >> 6;
        let mut rg_start = self.address;
        let mut rg_size = 0_u64;
        let mut rg_volatile = false;
        let mut next_expected = 0_usize;
        let mut any_volatile = false;
        let mut dirty_indices = SmallCopyVec::<usize, 16>::new(0);
        let mut runs = SmallCopyVec::<(u64, u64, bool), 8>::new((0, 0, false));

        for sw in 0..self.dirty_bitmap.summary_word_count() {
            let mut active = self.dirty_bitmap.summary_word(sw);
            while active != 0 {
                let sb = active.trailing_zeros() as usize;
                active &= active - 1;
                let w = (sw << 6) | sb;
                if w > end_word {
                    break;
                }
                let high_mask = self.valid_word_mask(w);
                #[allow(clippy::cast_sign_loss)]
                let mut dirty = (self.dirty_bitmap.read_word(w) as u64) & high_mask;
                let vol_word = self.volatile_words[w].load(Ordering::Acquire);
                if (dirty & vol_word) != 0 {
                    any_volatile = true;
                }
                if !include_volatile {
                    dirty &= !vol_word;
                }
                while dirty != 0 {
                    let bit = dirty.trailing_zeros() as usize;
                    dirty &= dirty - 1;
                    let i = (w << 6) | bit;
                    let handle = &self.handles[i];
                    let was_volatile = (vol_word & (1_u64 << bit)) != 0 || handle.is_volatile();

                    if was_volatile {
                        any_volatile = true;
                        if !include_volatile {
                            continue;
                        }
                    } else if !handle.dirty() {
                        continue;
                    }

                    if i != next_expected || (rg_size != 0 && was_volatile != rg_volatile) {
                        if rg_size != 0 {
                            runs.push((rg_start, rg_size, rg_volatile));
                            rg_size = 0;
                        }
                        rg_start = handle.real_address();
                        rg_volatile = was_volatile;
                    } else if rg_size == 0 {
                        rg_volatile = was_volatile;
                    }

                    rg_size += handle.real_size();
                    if !was_volatile {
                        dirty_indices.push(i);
                    }
                    next_expected = i + 1;
                }
            }
        }

        if rg_size != 0 {
            runs.push((rg_start, rg_size, rg_volatile));
        }

        if !dirty_indices.is_empty() {
            let indices = dirty_indices.as_slice();
            let tracking = self.handles[indices[0]].tracking();
            let mut pending = Vec::with_capacity(indices.len() * 2);
            {
                let _lock = tracking.tracking_lock.lock();
                for &idx in indices {
                    self.count_clean_checks(idx);
                    self.handles[idx].reprotect_with_check_deferred(false, false, &mut pending);
                    if self.handles[idx].is_volatile() {
                        self.set_volatile_bit(idx);
                    }
                }
                flush_batched_reprotects(tracking, &mut pending);
                // While still holding `tracking_lock`, no concurrent write fault
                // can signal another handle. Clear a spurious coarse `self.dirty`
                // flag (re-set by writes racing before `tracking_lock` on pages
                // we just reprotected or promoted) if no other non-volatile page
                // remains dirty, preventing a wasted follow-up pass.
                if self.dirty.load(Ordering::Acquire) && !self.has_dirty_non_volatile() {
                    self.dirty.store(false, Ordering::Release);
                }
            }
            for &idx in indices {
                if self.handles[idx].is_volatile() {
                    any_volatile = true;
                    on_newly_volatile(idx);
                }
            }
        }

        for &(run_addr, run_size, run_volatile) in runs.as_slice() {
            action(run_addr, run_size, run_volatile);
        }

        any_volatile
    }

    /// Returns whether any non-volatile handle currently has its dirty bit set.
    fn has_dirty_non_volatile(&self) -> bool {
        let end_word = (self.handles.len() - 1) >> 6;
        for sw in 0..self.dirty_bitmap.summary_word_count() {
            let mut active = self.dirty_bitmap.summary_word(sw);
            while active != 0 {
                let sb = active.trailing_zeros() as usize;
                active &= active - 1;
                let w = (sw << 6) | sb;
                if w > end_word {
                    break;
                }
                let high_mask = self.valid_word_mask(w);
                #[allow(clippy::cast_sign_loss)]
                let dirty = (self.dirty_bitmap.read_word(w) as u64) & high_mask;
                let vol_word = self.volatile_words[w].load(Ordering::Acquire);
                let mut non_vol = dirty & !vol_word;
                while non_vol != 0 {
                    let bit = non_vol.trailing_zeros() as usize;
                    non_vol &= non_vol - 1;
                    let i = (w << 6) | bit;
                    if !self.handles[i].is_volatile() && self.handles[i].dirty() {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Let sequenced queries whose range ends on a dirty page also consume up to
    /// `pages` directly following dirty pages, reporting them in the same
    /// contiguous run (`0`, the default, reports only the queried range).
    ///
    /// Streaming buffers are written page after page but bound in small pieces;
    /// consuming the written-ahead pages together takes one reprotect and one
    /// upload instead of one of each per page.
    ///
    /// Pages consumed this way are *not* marked as checked for the current
    /// sequence number, so a write that lands before their own query is still
    /// reported by it. Callers must accept reports past the queried range.
    pub fn set_read_ahead(&self, pages: usize) {
        self.read_ahead.store(pages, Ordering::Relaxed);
    }

    /// Set how many frequent writes in a row it takes for each of the handles to
    /// become volatile. See [`RegionHandle::set_volatile_threshold`].
    pub fn set_volatile_threshold(&self, threshold: u8) {
        for handle in &self.handles {
            handle.set_volatile_threshold(threshold);
        }
    }

    /// Set for each of the handles what tells how often it is written. See
    /// [`RegionHandle::set_count_by_checks`].
    pub fn set_count_by_checks(&self, by_checks: bool) {
        for handle in &self.handles {
            handle.set_count_by_checks(by_checks);
        }
    }

    /// Report the frame that these and all other handles of the same tracking are
    /// checked in. See [`super::MemoryTracking::set_frame_number`].
    #[inline]
    pub fn set_tracking_frame(&self, frame: u32) {
        if let Some(handle) = self.handles.first() {
            handle.set_tracking_frame(frame);
        }
    }

    /// Append the dirty handles directly following `last` that may be consumed
    /// early to `ahead`, but no more than `limit` of them, returning their total
    /// size in bytes.
    fn collect_read_ahead(
        &self,
        last: usize,
        limit: usize,
        seq: &SequenceState,
        ahead: &mut SmallCopyVec<usize, 16>,
    ) -> u64 {
        let mut bytes = 0;
        for (i, handle) in self.handles.iter().enumerate().skip(last + 1).take(limit) {
            // A page already checked in this sequence keeps its later writes
            // for the next one, exactly as without read-ahead.
            if seq.sequence_bitmap.is_set(i) || !handle.can_consume_ahead() {
                break;
            }
            bytes += handle.real_size();
            ahead.push(i);
        }
        bytes
    }

    /// Lock-free check for whether this multi-region handle has any unchecked
    /// dirty (or volatile) pages for `sequence_number`.
    #[inline]
    #[must_use]
    pub fn has_pending_sync_for_seq(&self, sequence_number: i32) -> bool {
        if self.all_checked_seq.load(Ordering::Acquire) == sequence_number {
            return false;
        }
        if self.handles.len() == 1 {
            return self.handles[0].dirty_or_volatile();
        }
        self.dirty_bitmap.any_set()
    }

    /// Set what to call when [`Self::watch_dirty`] asked for it. Only the first one
    /// is used.
    ///
    /// Runs on the thread that makes a handle dirty, which may hold the tracking
    /// lock: it must neither block nor access tracked memory.
    pub fn set_dirty_watcher(&self, watcher: BitmapWatcher) {
        self.dirty_bitmap.set_watcher(watcher);
    }

    /// Have the watcher called, once, as soon as any handle becomes dirty, so that
    /// there is no need for [`Self::has_pending_sync_for_seq`] until then.
    ///
    /// Returns `false` if there is a dirty handle already. Volatile ones are always
    /// dirty.
    #[must_use = "the watcher is not called if there is a dirty handle already"]
    pub fn watch_dirty(&self) -> bool {
        self.dirty_bitmap.watch()
    }

    /// Query with sequence number deduplication: each handle is only checked
    /// once per sequence number, so repeated queries within one "frame" are
    /// cheap.
    ///
    /// Mirrors C# `QueryModified(ulong, ulong, Action, int)`.
    pub fn query_modified_seq(
        &self,
        address: u64,
        size: u64,
        action: &dyn Fn(u64, u64),
        sequence_number: i32,
    ) {
        self.query_modified_seq_with_volatility(
            address,
            size,
            &|addr, sz, _| action(addr, sz),
            sequence_number,
        );
    }

    /// Mask of valid handle bits within bitmap word `w`.
    #[inline]
    fn valid_word_mask(&self, w: usize) -> u64 {
        let rem = self.handles.len().saturating_sub(w << 6);
        if rem >= 64 {
            u64::MAX
        } else if rem == 0 {
            0
        } else {
            (1_u64 << rem) - 1
        }
    }

    /// Clears `clean_work_summary` for word `w` if every valid page in `w` is
    /// recorded clean in `dirty_checked_words[w]` and `counting_words[w] == 0`.
    #[inline]
    fn try_clear_clean_work_summary(&self, w: usize) {
        let valid = self.valid_word_mask(w);
        if (self.dirty_checked_words[w].load(Ordering::Acquire) & valid) == valid
            && self.counting_words[w].load(Ordering::Acquire) == 0
        {
            self.clean_work_summary.clear_if(w, || {
                (self.dirty_checked_words[w].load(Ordering::SeqCst) & valid) != valid
                    || self.counting_words[w].load(Ordering::SeqCst) != 0
            });
        }
    }

    /// Start counting the clean checks of handle `idx`, whose dirty flag is
    /// about to be consumed.
    #[inline]
    fn count_clean_checks(&self, idx: usize) {
        let w = idx >> 6;
        self.counting_words[w].fetch_or(1 << (idx & 63), Ordering::SeqCst);
        self.counting_summary.mark(w);
        self.clean_work_summary.mark(w);
    }

    /// Records clean checks for every word currently marked in
    /// `clean_work_summary` across the whole buffer.
    #[inline]
    fn record_clean_whole(&self, sequence_number: i32) {
        for sw in 0..self.clean_work_summary.summary_len() {
            let mut active = self.clean_work_summary.read_word(sw);
            while active != 0 {
                let sb = active.trailing_zeros() as usize;
                active &= active - 1;
                let w = (sw << 6) | sb;
                let mask = self.valid_word_mask(w);
                if mask != 0 {
                    self.record_clean(w, mask, sequence_number);
                }
            }
        }
    }

    /// Record that the pages of `mask` in bitmap word `w` were found clean at
    /// `sequence_number`. Writes nothing for pages that are already recorded as
    /// clean and have no volatile progress to lose.
    #[inline]
    fn record_clean(&self, w: usize, mask: u64, sequence_number: i32) {
        if (self.dirty_checked_words[w].load(Ordering::Relaxed) & mask) != mask {
            self.dirty_checked_words[w].fetch_or(mask, Ordering::SeqCst);
        }

        let mut counting = self.counting_words[w].load(Ordering::Acquire) & mask;
        if counting != 0 {
            let mut settled = 0_u64;
            while counting != 0 {
                let bit = counting.trailing_zeros() as usize;
                counting &= counting - 1;
                if !self.handles[(w << 6) | bit].note_clean_check_for_seq(sequence_number) {
                    settled |= 1 << bit;
                }
            }
            if settled != 0 {
                let prev = self.counting_words[w].fetch_and(!settled, Ordering::SeqCst);
                if (prev & !settled) == 0 {
                    self.counting_summary
                        .clear_if(w, || self.counting_words[w].load(Ordering::SeqCst) != 0);
                }
            }
        }
        self.try_clear_clean_work_summary(w);
    }

    /// Count `checks` that would have found every page clean, but did not take place
    /// because the owner relies on [`Self::watch_dirty`] instead.
    ///
    /// Without that, pages would seem to be written in one check after the other,
    /// however long ago the last write was.
    pub fn note_skipped_clean_checks(&self, checks: u32) {
        if checks == 0 {
            return;
        }
        for sw in 0..self.counting_summary.summary_len() {
            let mut active = self.counting_summary.read_word(sw);
            while active != 0 {
                let sb = active.trailing_zeros() as usize;
                active &= active - 1;
                let w = (sw << 6) | sb;
                let counting_word = &self.counting_words[w];
                let mut counting = counting_word.load(Ordering::Acquire);
                if counting == 0 {
                    self.counting_summary
                        .clear_if(w, || counting_word.load(Ordering::SeqCst) != 0);
                    self.try_clear_clean_work_summary(w);
                    continue;
                }
                let mut settled = 0_u64;
                while counting != 0 {
                    let bit = counting.trailing_zeros() as usize;
                    counting &= counting - 1;
                    // There may be bits left over past the last page.
                    let handle = self.handles.get((w << 6) | bit);
                    if !handle
                        .is_some_and(|handle| handle.note_skipped_clean_checks_of_page(checks))
                    {
                        settled |= 1 << bit;
                    }
                }
                if settled != 0 {
                    let prev = counting_word.fetch_and(!settled, Ordering::SeqCst);
                    if (prev & !settled) == 0 {
                        self.counting_summary
                            .clear_if(w, || counting_word.load(Ordering::SeqCst) != 0);
                        self.try_clear_clean_work_summary(w);
                    }
                }
            }
        }
    }

    /// Extends page span `[start_page, end_page)` backward (down to `min_page`)
    /// and forward (up to `max_page`) across contiguous clean, non-volatile,
    /// mapped pages in `O(pages / 64)` using `dirty_bitmap`, `volatile_words`,
    /// and `armed_words`.
    ///
    /// Bridges across already-armed islands and trims outer already-armed
    /// margins so the returned `(ext_start, ext_end)` only advances past pages
    /// that actually need arming. Returns `None` if handles do not have uniform
    /// page bounds or any child handle may be unmapped (caller falls back to
    /// per-handle scanning).
    #[must_use]
    pub fn extend_clean_arm_ahead_bounds(
        &self,
        start_page: usize,
        end_page: usize,
        min_page: usize,
        max_page: usize,
    ) -> Option<(usize, usize)> {
        if !self.uniform_page_bounds || self.any_unmapped.load(Ordering::Acquire) {
            return None;
        }
        let n = self.handles.len();
        let start_page = start_page.min(n);
        let end_page = end_page.min(n);
        let min_page = min_page.min(start_page);
        let max_page = max_page.min(n).max(end_page);

        let mut ext_start = start_page;
        if min_page < start_page {
            let last_idx = start_page - 1;
            let first_word = min_page >> 6;
            let last_word = last_idx >> 6;
            for w in (first_word..=last_word).rev() {
                let low_bit = if w == first_word { min_page & 63 } else { 0 };
                let high_bit = if w == last_word { last_idx & 63 } else { 63 };
                let mask = (u64::MAX << low_bit) & (u64::MAX >> (63 - high_bit));
                #[allow(clippy::cast_sign_loss)]
                let dirty = self.dirty_bitmap.read_word(w) as u64;
                let vol = self.volatile_words[w].load(Ordering::Acquire);
                let blockers = (dirty | vol) & mask;
                let armed = self.pre_action_tracking.armed_words[w].load(Ordering::Acquire);
                if blockers == 0 {
                    let unarmed = (!armed) & mask;
                    if unarmed != 0 {
                        ext_start = (w << 6) | (unarmed.trailing_zeros() as usize);
                    }
                } else {
                    let blk_bit = 63 - (blockers.leading_zeros() as usize);
                    if blk_bit < high_bit {
                        let clean_above =
                            (u64::MAX << (blk_bit + 1)) & (u64::MAX >> (63 - high_bit));
                        let unarmed = (!armed) & clean_above;
                        if unarmed != 0 {
                            ext_start = (w << 6) | (unarmed.trailing_zeros() as usize);
                        }
                    }
                    break;
                }
            }
        }

        let mut ext_end = end_page;
        if end_page < max_page {
            let last_idx = max_page - 1;
            let first_word = end_page >> 6;
            let last_word = last_idx >> 6;
            for w in first_word..=last_word {
                let low_bit = if w == first_word { end_page & 63 } else { 0 };
                let high_bit = if w == last_word { last_idx & 63 } else { 63 };
                let mask = (u64::MAX << low_bit) & (u64::MAX >> (63 - high_bit));
                #[allow(clippy::cast_sign_loss)]
                let dirty = self.dirty_bitmap.read_word(w) as u64;
                let vol = self.volatile_words[w].load(Ordering::Acquire);
                let blockers = (dirty | vol) & mask;
                let armed = self.pre_action_tracking.armed_words[w].load(Ordering::Acquire);
                if blockers == 0 {
                    let unarmed = (!armed) & mask;
                    if unarmed != 0 {
                        ext_end = ((w << 6) | (63 - (unarmed.leading_zeros() as usize))) + 1;
                    }
                } else {
                    let blk_bit = blockers.trailing_zeros() as usize;
                    if blk_bit > low_bit {
                        let clean_below = (u64::MAX << low_bit) & (u64::MAX >> (64 - blk_bit));
                        let unarmed = (!armed) & clean_below;
                        if unarmed != 0 {
                            ext_end = ((w << 6) | (63 - (unarmed.leading_zeros() as usize))) + 1;
                        }
                    }
                    break;
                }
            }
        }

        Some((ext_start, ext_end))
    }

    /// Lock-free O(1) check for whether every page overlapping `[address,
    /// address + size)` currently has its `pre_action` bit set in
    /// `self.armed_words`.
    #[inline]
    #[must_use]
    pub fn is_range_armed_fast(&self, address: u64, size: u64) -> bool {
        if size == 0 {
            return true;
        }
        let clamped_start = address.max(self.address);
        let clamped_end = address
            .saturating_add(size)
            .min(self.address.saturating_add(self.size));
        if clamped_start >= clamped_end {
            return true;
        }
        let (start, last) = self.handle_range(clamped_start, clamped_end - clamped_start);
        if start == last {
            let bit = 1_u64 << (start & 63);
            return (self.pre_action_tracking.armed_words[start >> 6].load(Ordering::Acquire)
                & bit)
                != 0;
        }
        let start_word = start >> 6;
        let end_word = last >> 6;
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
            if (self.pre_action_tracking.armed_words[w].load(Ordering::Acquire) & mask) != mask {
                return false;
            }
        }
        true
    }

    /// Lock-free check for whether any child handle in this region is currently
    /// volatile (`volatile_words` has any non-zero bit).
    #[inline]
    #[must_use]
    pub fn has_any_volatile(&self) -> bool {
        self.volatile_words
            .iter()
            .any(|w| w.load(Ordering::Acquire) != 0)
    }

    /// Lock-free O(1) check for whether every page overlapping `[address,
    /// address + size)` has its bit clear in `self.dirty_bitmap` (guaranteeing
    /// neither dirty nor volatile, without taking locks or updating sequence
    /// check state).
    #[inline]
    #[must_use]
    pub fn is_range_clean_fast(&self, address: u64, size: u64) -> bool {
        if size == 0 {
            return true;
        }
        let clamped_start = address.max(self.address);
        let clamped_end = address
            .saturating_add(size)
            .min(self.address.saturating_add(self.size));
        if clamped_start >= clamped_end {
            return true;
        }
        let (start, last) = self.handle_range(clamped_start, clamped_end - clamped_start);
        if start == last {
            let w = start >> 6;
            let bit = 1u64 << (start & 63);
            #[allow(clippy::cast_sign_loss)]
            return (self.dirty_bitmap.read_word(w) as u64 & bit) == 0;
        }
        let start_word = start >> 6;
        let end_word = last >> 6;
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
                return false;
            }
        }
        true
    }

    /// Lock-free O(1) scan returning the start address of the first dirty page
    /// (`dirty_bitmap` bit set) overlapping `[address, address + size)`, or
    /// `None` when every covered page is clean.
    #[inline]
    #[must_use]
    pub fn first_dirty_page_fast(&self, address: u64, size: u64) -> Option<u64> {
        if size == 0 {
            return None;
        }
        let clamped_start = address.max(self.address);
        let clamped_end = address
            .saturating_add(size)
            .min(self.address.saturating_add(self.size));
        if clamped_start >= clamped_end {
            return None;
        }
        let (start, last) = self.handle_range(clamped_start, clamped_end - clamped_start);
        if start == last {
            let w = start >> 6;
            let bit = 1u64 << (start & 63);
            #[allow(clippy::cast_sign_loss)]
            if (self.dirty_bitmap.read_word(w) as u64 & bit) != 0 {
                return Some(
                    self.address
                        .saturating_add((start as u64) * self.granularity),
                );
            }
            return None;
        }
        let start_word = start >> 6;
        let end_word = last >> 6;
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
            let dirty_bits = self.dirty_bitmap.read_word(w) as u64 & mask;
            if dirty_bits != 0 {
                let idx = (w << 6) + dirty_bits.trailing_zeros() as usize;
                return Some(self.address.saturating_add((idx as u64) * self.granularity));
            }
        }
        None
    }

    /// Lock-free O(1) check for whether every dirty bit currently set in
    /// `self.dirty_bitmap` across `[address, address + size)` belongs to a
    /// volatile handle (requiring zero `mprotect` reprotections on sync).
    #[inline]
    #[must_use]
    pub fn is_range_volatile_only_fast(&self, address: u64, size: u64) -> bool {
        if size == 0 {
            return true;
        }
        let clamped_start = address.max(self.address);
        let clamped_end = address
            .saturating_add(size)
            .min(self.address.saturating_add(self.size));
        if clamped_start >= clamped_end {
            return true;
        }
        let (start, last) = self.handle_range(clamped_start, clamped_end - clamped_start);
        let start_word = start >> 6;
        let end_word = last >> 6;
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
            #[allow(clippy::cast_sign_loss)]
            let dirty = (self.dirty_bitmap.read_word(w) as u64) & low & high;
            if dirty == 0 {
                continue;
            }
            let vol = self.volatile_words[w].load(Ordering::Acquire);
            if (dirty & !vol) != 0 {
                return false;
            }
        }
        true
    }

    /// Single lock-free pass classifying `[address, address + size)` across
    /// `dirty_bitmap` and `volatile_words`, returning one of
    /// [`Self::RANGE_CLEAN`], [`Self::RANGE_VOLATILE_PARTIAL`],
    /// [`Self::RANGE_VOLATILE_ALL`], or [`Self::RANGE_NON_VOLATILE_DIRTY`].
    #[inline]
    #[must_use]
    pub fn classify_range_fast(&self, address: u64, size: u64) -> u8 {
        if size == 0 {
            return Self::RANGE_CLEAN;
        }
        let clamped_start = address.max(self.address);
        let clamped_end = address
            .saturating_add(size)
            .min(self.address.saturating_add(self.size));
        if clamped_start >= clamped_end {
            return Self::RANGE_CLEAN;
        }
        let (start, last) = self.handle_range(clamped_start, clamped_end - clamped_start);
        if start == last {
            let w = start >> 6;
            let bit = 1u64 << (start & 63);
            #[allow(clippy::cast_sign_loss)]
            if (self.dirty_bitmap.read_word(w) as u64 & bit) == 0 {
                return Self::RANGE_CLEAN;
            }
            return if (self.volatile_words[w].load(Ordering::Acquire) & bit) != 0 {
                Self::RANGE_VOLATILE_ALL
            } else {
                Self::RANGE_NON_VOLATILE_DIRTY
            };
        }
        let start_word = start >> 6;
        let end_word = last >> 6;
        let mut any_dirty = false;
        let mut all_volatile = true;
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
            let dirty = (self.dirty_bitmap.read_word(w) as u64) & mask;
            if dirty == 0 {
                all_volatile = false;
                continue;
            }
            any_dirty = true;
            let vol = self.volatile_words[w].load(Ordering::Acquire);
            if (dirty & !vol) != 0 {
                return Self::RANGE_NON_VOLATILE_DIRTY;
            }
            if dirty != mask {
                all_volatile = false;
            }
        }
        if !any_dirty {
            Self::RANGE_CLEAN
        } else if all_volatile {
            Self::RANGE_VOLATILE_ALL
        } else {
            Self::RANGE_VOLATILE_PARTIAL
        }
    }

    /// Lock-free O(1) check for whether every granular page overlapping
    /// `[address, address + size)` has its bit set in `dirty_bitmap`.
    #[inline]
    #[must_use]
    pub fn is_range_all_dirty_fast(&self, address: u64, size: u64) -> bool {
        if size == 0 {
            return false;
        }
        let clamped_start = address.max(self.address);
        let clamped_end = address
            .saturating_add(size)
            .min(self.address.saturating_add(self.size));
        if clamped_start >= clamped_end {
            return false;
        }
        let (start, last) = self.handle_range(clamped_start, clamped_end - clamped_start);
        let start_word = start >> 6;
        let end_word = last >> 6;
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
            if ((self.dirty_bitmap.read_word(w) as u64) & mask) != mask {
                return false;
            }
        }
        true
    }

    /// Lock-free O(1) check for whether every granular page overlapping
    /// `[address, address + size)` is already marked dirty in `dirty_bitmap`,
    /// dirty on its child handle, and unchecked in the current sequence
    /// (`dirty == true`, `all_checked_seq == i32::MIN`, `whole_state & 1 == 0`,
    /// `checked_words == 0`) so calling [`Self::force_dirty`] would be a no-op.
    #[inline]
    #[must_use]
    pub fn is_page_dirty_fast(&self, address: u64, size: u64) -> bool {
        if size == 0
            || !self.dirty.load(Ordering::Acquire)
            || self.all_checked_seq.load(Ordering::Acquire) != i32::MIN
            || (self.whole_state.load(Ordering::Acquire) & 1) != 0
        {
            return false;
        }
        let clamped_start = address.max(self.address);
        let clamped_end = address
            .saturating_add(size)
            .min(self.address.saturating_add(self.size));
        if clamped_start >= clamped_end {
            return false;
        }
        let (start, last) = self.handle_range(clamped_start, clamped_end - clamped_start);
        let start_word = start >> 6;
        let end_word = last >> 6;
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
            if ((self.dirty_bitmap.read_word(w) as u64) & mask) != mask {
                return false;
            }
            if (self.checked_words[w].load(Ordering::Acquire) & mask) != 0 {
                return false;
            }
        }
        self.handles[start..=last].iter().all(|h| h.dirty())
    }

    /// Lock-free check for whether a sequenced query of `[address, address +
    /// size)` at `sequence_number` would report nothing: every page was either
    /// already checked in this sequence or is clean and not volatile.
    ///
    /// `size` must not be zero. Clean pages are recorded as checked-clean for
    /// the volatile heuristics exactly like the query itself does, so callers
    /// may use this in place of a query that would be a no-op.
    #[must_use]
    pub fn is_clean_for_seq(&self, address: u64, size: u64, sequence_number: i32) -> bool {
        if self.all_checked_seq.load(Ordering::Acquire) == sequence_number {
            return true;
        }
        let (start, last) = self.handle_range(address, size);

        let whole_range = start == 0 && last + 1 == self.handles.len();

        // Lock-free per-page fast-path (seqlock-validated against concurrent
        // `force_dirty` / sequence transitions): skips `self.seq.lock()` when
        // every page in `start..=last` was already checked in `sequence_number`.
        // Whole-buffer queries are already covered in O(1) by `all_checked_seq`
        // above, avoiding a linear sweep of `checked_words`.
        if !whole_range
            && sequence_number != i32::MIN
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
                return true;
            }
        }

        // Lock-free clean-bitmap fast-exit: when no page in `start..=last` is
        // dirty, record the clean check in `dirty_checked_words` (zero writes
        // once already set) and return without acquiring `self.seq` or rolling
        // `sequence_bitmap`. Volatile handles always latch their `dirty_bitmap`
        // bit with `SeqCst` before publishing `is_volatile`, so an `Acquire`
        // read of `0` guarantees the handle is neither dirty nor volatile
        // without dereferencing `self.handles[start]`.
        if start == last {
            let w = start >> 6;
            let bit = 1u64 << (start & 63);
            #[allow(clippy::cast_sign_loss)]
            if (self.dirty_bitmap.read_word(w) as u64 & bit) == 0 {
                self.record_clean(w, bit, sequence_number);
                return true;
            }
        } else if whole_range {
            if !self.dirty_bitmap.any_set() {
                self.record_clean_whole(sequence_number);
                return true;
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
                    self.record_clean(w, low & high, sequence_number);
                }
                return true;
            }
        }
        false
    }

    /// Like [`Self::query_modified_seq`], additionally passing `was_volatile`
    /// (`true` when every page in the coalesced run was already marked volatile
    /// before this check, so callers may deduplicate unchanged pages by content).
    pub fn query_modified_seq_with_volatility(
        &self,
        address: u64,
        size: u64,
        action: &dyn Fn(u64, u64, bool),
        sequence_number: i32,
    ) {
        let read_ahead = self.read_ahead.load(Ordering::Relaxed);
        self.query_modified_seq_inner(address, size, action, sequence_number, read_ahead, None);
    }

    /// Like [`Self::query_modified_seq_with_volatility`], but never reports or
    /// consumes pages past the queried range, whatever [`Self::set_read_ahead`]
    /// was given.
    ///
    /// For callers that only care about the range itself, such as when guarding
    /// GPU data: the pages following it may well be written again before anything
    /// binds them, and would have been write-protected for nothing.
    pub fn query_modified_seq_with_volatility_exact(
        &self,
        address: u64,
        size: u64,
        action: &dyn Fn(u64, u64, bool),
        sequence_number: i32,
    ) {
        self.query_modified_seq_inner(address, size, action, sequence_number, 0, None);
    }

    /// Like [`Self::query_modified_seq_with_volatility`], but leaves write-protecting
    /// the pages to `batch`.
    ///
    /// `report` must not access the memory it is told about. That has to wait until
    /// the batch was flushed, as writes before that go unnoticed.
    pub fn defer_modified_seq_with_volatility<'a>(
        &'a self,
        address: u64,
        size: u64,
        report: &dyn Fn(u64, u64, bool),
        sequence_number: i32,
        batch: &mut ReprotectBatch<'a>,
    ) {
        let read_ahead = self.read_ahead.load(Ordering::Relaxed);
        self.query_modified_seq_inner(
            address,
            size,
            report,
            sequence_number,
            read_ahead,
            Some(batch),
        );
    }

    /// Like [`Self::defer_modified_seq_with_volatility`], but never reports or
    /// consumes pages past the queried range, whatever [`Self::set_read_ahead`]
    /// was given.
    pub fn defer_modified_seq_with_volatility_exact<'a>(
        &'a self,
        address: u64,
        size: u64,
        report: &dyn Fn(u64, u64, bool),
        sequence_number: i32,
        batch: &mut ReprotectBatch<'a>,
    ) {
        self.query_modified_seq_inner(address, size, report, sequence_number, 0, Some(batch));
    }

    /// Lock-free whole-buffer pure-volatile fast path for
    /// [`Self::query_modified_seq_inner`].
    ///
    /// Extracts contiguous volatile runs directly from `dirty_bitmap` and
    /// `volatile_words` without acquiring `self.seq` or touching
    /// `dirty_checked_words` / `ReprotectBatch` when:
    /// - `self.seq` is already in the pristine `whole_checked` state
    ///   (`whole_state & 1 == 1`),
    /// - no non-dirty word has pending `clean_work_summary` work,
    /// - every dirty page across the buffer is already mirrored in
    ///   `volatile_words`,
    /// - every clean sibling page inside a volatile word already has
    ///   `dirty_checked_words` set and `counting_words == 0`, and
    /// - no concurrent `force_dirty` or locked query raced before publishing
    ///   `all_checked_seq`.
    #[allow(clippy::too_many_lines)]
    fn try_query_whole_pure_volatile_lockfree(
        &self,
        sequence_number: i32,
        action: &dyn Fn(u64, u64, bool),
    ) -> bool {
        if sequence_number == i32::MIN {
            return false;
        }
        let state0 = self.whole_state.load(Ordering::Acquire);
        if (state0 & 1) == 0 {
            return false;
        }
        let prev_seq = self.all_checked_seq.load(Ordering::Acquire);
        if prev_seq == i32::MIN || prev_seq == sequence_number {
            return false;
        }
        if self.seq_num_atomic.load(Ordering::Acquire) == sequence_number {
            return false;
        }
        if self.whole_state.load(Ordering::Acquire) != state0 {
            return false;
        }

        let end_word = (self.handles.len() - 1) >> 6;
        let mut runs = SmallCopyVec::<(u64, u64), 8>::new((0, 0));
        let mut rg_start = self.address;
        let mut rg_size = 0_u64;
        let mut next_expected = 0_usize;

        for sw in 0..self.clean_work_summary.summary_len() {
            let dirty_sum = if sw < self.dirty_bitmap.summary_word_count() {
                self.dirty_bitmap.summary_word(sw)
            } else {
                0
            };
            let clean_sum = self.clean_work_summary.read_word(sw);
            if (clean_sum & !dirty_sum) != 0 {
                return false;
            }
            let mut active = dirty_sum;
            while active != 0 {
                let sb = active.trailing_zeros() as usize;
                active &= active - 1;
                let w = (sw << 6) | sb;
                if w > end_word {
                    break;
                }
                let valid = self.valid_word_mask(w);
                #[allow(clippy::cast_sign_loss)]
                let dirty = (self.dirty_bitmap.read_word(w) as u64) & valid;
                if (clean_sum & (1_u64 << sb)) != 0 {
                    let clean = valid & !dirty;
                    if clean != 0
                        && ((self.dirty_checked_words[w].load(Ordering::Relaxed) & clean) != clean
                            || (self.counting_words[w].load(Ordering::Acquire) & clean) != 0)
                    {
                        return false;
                    }
                }
                if dirty == 0 {
                    continue;
                }
                let vol_word = self.volatile_words[w].load(Ordering::Acquire);
                if (dirty & !vol_word) != 0 {
                    return false;
                }
                let mut rem = dirty;
                while rem != 0 {
                    let start_bit = rem.trailing_zeros() as usize;
                    let run_len = (rem >> start_bit).trailing_ones() as usize;
                    let run_mask = if run_len == 64 {
                        u64::MAX
                    } else {
                        ((1_u64 << run_len) - 1) << start_bit
                    };
                    rem &= !run_mask;
                    let i = (w << 6) | start_bit;
                    let run_bytes = run_len as u64 * self.granularity;
                    if i != next_expected {
                        if rg_size != 0 {
                            runs.push((rg_start, rg_size));
                            rg_size = 0;
                        }
                        rg_start = self.address + i as u64 * self.granularity;
                    }
                    rg_size += run_bytes;
                    next_expected = i + run_len;
                }
            }
        }

        if self.whole_state.load(Ordering::Acquire) != state0 {
            return false;
        }
        if self
            .all_checked_seq
            .compare_exchange(
                prev_seq,
                sequence_number,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_err()
        {
            return false;
        }

        if rg_size != 0 {
            runs.push((rg_start, rg_size));
        }
        for &(run_addr, run_size) in runs.as_slice() {
            action(run_addr, run_size, true);
        }
        true
    }

    /// Shared body of the sequenced queries, consuming up to `read_ahead` pages
    /// following the range early.
    ///
    /// Pages are protected before `action` is called, unless there is a `batch` to
    /// do that later.
    #[allow(clippy::significant_drop_tightening)]
    #[allow(clippy::too_many_lines)]
    fn query_modified_seq_inner<'a>(
        &'a self,
        address: u64,
        size: u64,
        action: &dyn Fn(u64, u64, bool),
        sequence_number: i32,
        read_ahead: usize,
        batch: Option<&mut ReprotectBatch<'a>>,
    ) {
        if self.is_clean_for_seq(address, size, sequence_number) {
            return;
        }
        // Searching everything at once is what the owners of large buffers do.
        // Try the lock-free pure-volatile whole-buffer fast path before taking
        // `self.seq.lock()`.
        let whole = batch.is_some() && address == self.address && size == self.size;
        if whole
            && self.uniform_page_bounds
            && self.handles.len() > 1
            && self.try_query_whole_pure_volatile_lockfree(sequence_number, action)
        {
            return;
        }

        let (start, last) = self.handle_range(address, size);

        let mut rg_start = self.address + start as u64 * self.granularity;

        let mut seq = self.seq.lock();
        let cur_ws = self.whole_state.load(Ordering::Relaxed);
        let next_ws = (cur_ws & !1).wrapping_add(2);
        self.whole_state.store(next_ws, Ordering::SeqCst);
        let prev_all = self.all_checked_seq.swap(i32::MIN, Ordering::SeqCst);
        if prev_all != i32::MIN {
            if seq.whole_checked {
                seq.sequence_number = prev_all;
            }
            if prev_all == sequence_number {
                self.all_checked_seq
                    .store(sequence_number, Ordering::Release);
                if seq.whole_checked && seq.touched_words.is_empty() && !seq.touched_overflow {
                    self.whole_state.store(next_ws | 1, Ordering::Release);
                }
                return;
            }
        }

        if sequence_number != seq.sequence_number {
            if !seq.touched_words.is_empty() || seq.touched_overflow {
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
            } else if seq.whole_checked || seq.unchecked_handles != self.handles.len() {
                // Previous sequence ran pure `whole == true`: `sequence_bitmap`
                // and `checked_words` are already all-zero, so reset in O(1).
                seq.unchecked_handles = self.handles.len();
            }

            seq.whole_checked = false;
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
                    let was_volatile = handle.is_volatile();
                    if was_volatile {
                        // Already volatile: stays latched dirty + READ_WRITE,
                        // so skip `dirty_checked_words` RMW, read-ahead, and
                        // `tracking_lock` completely.
                        drop(seq);
                        action(rg_start, handle.real_size(), true);
                    } else {
                        let prev =
                            self.dirty_checked_words[w].fetch_and(!bit_mask, Ordering::SeqCst);
                        self.clean_work_summary.mark(w);
                        let consecutive_check = (prev & bit_mask) == 0;
                        let mut ahead = SmallCopyVec::<usize, 16>::new(0);
                        let ahead_size =
                            self.collect_read_ahead(start, read_ahead, &seq, &mut ahead);
                        // Reprotecting takes the tracking lock, under which precise
                        // writes on other threads call `force_dirty` (locks `seq`).
                        drop(seq);
                        if let Some(batch) = batch {
                            let queried = [(start, consecutive_check)];
                            self.reprotect_deferred(&queried, ahead.as_slice(), batch);
                        } else if ahead.is_empty() {
                            self.count_clean_checks(start);
                            handle.reprotect_with_check(false, consecutive_check);
                            if handle.is_volatile() {
                                self.set_volatile_bit(start);
                            }
                        } else {
                            self.reprotect_batch(&[(start, consecutive_check)], ahead.as_slice());
                        }
                        action(rg_start, handle.real_size() + ahead_size, false);
                    }
                } else if (self.dirty_checked_words[w].load(Ordering::Relaxed) & bit_mask) == 0 {
                    self.dirty_checked_words[w].fetch_or(bit_mask, Ordering::SeqCst);
                    self.try_clear_clean_work_summary(w);
                }
            }

            return;
        }

        if seq.unchecked_handles == 0 {
            self.all_checked_seq
                .store(sequence_number, Ordering::Release);
            if seq.whole_checked && seq.touched_words.is_empty() && !seq.touched_overflow {
                self.whole_state.store(next_ws | 1, Ordering::Release);
            }
            return;
        }

        let mut rg_size = 0_u64;
        let mut rg_volatile = false;
        let mut next_expected = start;
        let mut dirty_handles = SmallCopyVec::<(usize, bool), 16>::new((0, false));
        let mut runs = SmallCopyVec::<(u64, u64, bool), 8>::new((0, 0, false));

        // There is no need to touch `sequence_bitmap`, `touched_words`, or
        // `checked_words` per word (even for dirty/volatile words) when
        // `whole == true`, because `whole_checked` + `all_checked_seq` mark
        // the entire buffer checked once the loop finishes (and `force_dirty`
        // lazily materializes the bitmaps only if an inline dirty lands within
        // the same sequence).
        let has_partial_history = !seq.touched_words.is_empty() || seq.touched_overflow;

        let start_word = start >> 6;
        let end_word = last >> 6;
        {
            let mut visit_word = |w: usize, range_mask: u64| {
                let (seq_word, unchecked) = if whole && !has_partial_history {
                    (0_u64, range_mask)
                } else {
                    #[allow(clippy::cast_sign_loss)]
                    let sw = seq.sequence_bitmap.masks()[w] as u64;
                    (sw, range_mask & !sw)
                };
                if unchecked == 0 {
                    return;
                }

                #[allow(clippy::cast_sign_loss)]
                let dirty_word = self.dirty_bitmap.read_word(w) as u64;
                if whole && unchecked & dirty_word == 0 {
                    self.record_clean(w, unchecked, sequence_number);
                    return;
                }

                if !whole {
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
                }

                let clean = unchecked & !dirty_word;
                if clean != 0 {
                    self.record_clean(w, clean, sequence_number);
                }

                let dirty = unchecked & dirty_word;
                if dirty == 0 {
                    return;
                }
                let vol_word = self.volatile_words[w].load(Ordering::Acquire);
                let dirty_nonvol = dirty & !vol_word;

                // Pure-volatile word with uniform page bounds: extract
                // contiguous volatile runs via bit-twiddling with zero
                // `self.handles[i]` pointer chases and zero `dirty_checked_words`
                // atomics.
                if dirty_nonvol == 0 && self.uniform_page_bounds {
                    let mut rem = dirty;
                    while rem != 0 {
                        let start_bit = rem.trailing_zeros() as usize;
                        let run_len = (rem >> start_bit).trailing_ones() as usize;
                        let run_mask = if run_len == 64 {
                            u64::MAX
                        } else {
                            ((1_u64 << run_len) - 1) << start_bit
                        };
                        rem &= !run_mask;
                        let i = (w << 6) | start_bit;
                        let run_bytes = run_len as u64 * self.granularity;
                        if i != next_expected || (rg_size != 0 && !rg_volatile) {
                            if rg_size != 0 {
                                runs.push((rg_start, rg_size, rg_volatile));
                                rg_size = 0;
                            }
                            rg_start = self.address + i as u64 * self.granularity;
                            rg_volatile = true;
                        } else if rg_size == 0 {
                            rg_volatile = true;
                        }
                        rg_size += run_bytes;
                        next_expected = i + run_len;
                    }
                    return;
                }

                // Clear all non-volatile dirty bits in `dirty_checked_words[w]`
                // with a single `AcqRel` RMW per word instead of one `SeqCst`
                // RMW per page. Mark `clean_work_summary` AFTER `fetch_and` so
                // `try_clear_clean_work_summary` cannot erase the mark.
                let prev_checked = if dirty_nonvol != 0 {
                    let prev =
                        self.dirty_checked_words[w].fetch_and(!dirty_nonvol, Ordering::AcqRel);
                    self.clean_work_summary.mark(w);
                    prev
                } else {
                    0
                };

                let mut rem = dirty;
                while rem != 0 {
                    let bit = rem.trailing_zeros() as usize;
                    rem &= rem - 1;
                    let i = (w << 6) | bit;
                    let bit_mask = 1_u64 << bit;
                    let was_volatile = (vol_word & bit_mask) != 0 || self.handles[i].is_volatile();

                    if i != next_expected || (rg_size != 0 && was_volatile != rg_volatile) {
                        // Submit handles scanned until the gap or volatility boundary as dirty.
                        if rg_size != 0 {
                            runs.push((rg_start, rg_size, rg_volatile));
                            rg_size = 0;
                        }

                        rg_start = if self.uniform_page_bounds {
                            self.address + i as u64 * self.granularity
                        } else {
                            self.handles[i].real_address()
                        };
                        rg_volatile = was_volatile;
                    } else if rg_size == 0 {
                        rg_volatile = was_volatile;
                    }

                    rg_size += if self.uniform_page_bounds {
                        self.granularity
                    } else {
                        self.handles[i].real_size()
                    };

                    // Already-volatile handles stay latched dirty + READ_WRITE and
                    // need no reprotection or `tracking_lock` acquisition.
                    if !was_volatile {
                        // Mirrors C# `handle.Reprotect(false, (checkMasks[index] &
                        // bitValue) == 0)`: the check is "consecutive" when the last
                        // sequenced check did not find the handle clean.
                        let consecutive_check = (prev_checked & bit_mask) == 0;
                        dirty_handles.push((i, consecutive_check));
                    }

                    next_expected = i + 1;
                }
            };

            if whole {
                for sw in 0..self.clean_work_summary.summary_len() {
                    let dirty_sum = if sw < self.dirty_bitmap.summary_word_count() {
                        self.dirty_bitmap.summary_word(sw)
                    } else {
                        0
                    };
                    let mut active = dirty_sum | self.clean_work_summary.read_word(sw);
                    while active != 0 {
                        let sb = active.trailing_zeros() as usize;
                        active &= active - 1;
                        let w = (sw << 6) | sb;
                        if w > end_word {
                            break;
                        }
                        visit_word(w, self.valid_word_mask(w));
                    }
                }
            } else {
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
                    visit_word(w, low_mask & high_mask);
                }
            }
        }

        // Only a run that reaches the end of the queried range can continue
        // into the pages after it.
        let mut ahead = SmallCopyVec::<usize, 16>::new(0);
        if rg_size != 0 && !rg_volatile && next_expected == last + 1 {
            rg_size += self.collect_read_ahead(last, read_ahead, &seq, &mut ahead);
        }

        if whole {
            seq.whole_checked = true;
            seq.unchecked_handles = 0;
            self.all_checked_seq
                .store(sequence_number, Ordering::Release);
            if seq.touched_words.is_empty() && !seq.touched_overflow {
                self.whole_state.store(next_ws | 1, Ordering::Release);
            }
        }

        // As above: never take the tracking lock while holding `seq`.
        drop(seq);

        if rg_size != 0 {
            runs.push((rg_start, rg_size, rg_volatile));
        }

        if !dirty_handles.is_empty() || !ahead.is_empty() {
            if let Some(batch) = batch {
                self.reprotect_deferred(dirty_handles.as_slice(), ahead.as_slice(), batch);
            } else {
                self.reprotect_batch(dirty_handles.as_slice(), ahead.as_slice());
            }
        }

        for &(run_addr, run_size, run_volatile) in runs.as_slice() {
            action(run_addr, run_size, run_volatile);
        }
    }

    /// Consume the dirty state of `queried` handles (index, consecutive check)
    /// and of the read-ahead handles following them, write-protecting every
    /// page in one coalesced batch. Must run BEFORE the caller reads guest
    /// memory, so that later guest writes fault and are not missed.
    fn reprotect_batch(&self, queried: &[(usize, bool)], ahead: &[usize]) {
        self.reprotect_deferred(queried, ahead, &mut ReprotectBatch::new());
    }

    /// [`Self::reprotect_batch`] that leaves protecting the pages to `batch`.
    fn reprotect_deferred<'a>(
        &'a self,
        queried: &[(usize, bool)],
        ahead: &[usize],
        batch: &mut ReprotectBatch<'a>,
    ) {
        // Zero-lock, zero-allocation fast path when every queried handle is
        // already volatile and there are no read-ahead handles to consume.
        let mut first_non_volatile: Option<usize> = None;
        let mut non_volatile_count = 0usize;
        for &(idx, _) in queried {
            if !self.handles[idx].is_volatile() {
                if first_non_volatile.is_none() {
                    first_non_volatile = Some(idx);
                }
                non_volatile_count += 1;
            }
        }
        let Some(first) = first_non_volatile.or_else(|| ahead.first().copied()) else {
            return;
        };

        let pending = batch.pending_updates(self.handles[first].tracking());
        pending.reserve((non_volatile_count + ahead.len()) * 2);
        if non_volatile_count > 0 {
            for &(idx, consecutive_check) in queried {
                let handle = &self.handles[idx];
                if !handle.is_volatile() {
                    self.count_clean_checks(idx);
                    handle.reprotect_with_check_deferred(false, consecutive_check, pending);
                    if handle.is_volatile() {
                        self.set_volatile_bit(idx);
                    }
                }
            }
        }
        for &idx in ahead {
            self.count_clean_checks(idx);
            let handle = &self.handles[idx];
            handle.consume_ahead_deferred(pending);
            if handle.is_volatile() {
                self.set_volatile_bit(idx);
            }
        }
    }

    /// Return the volatile handles among `page_indices` to write tracking, in
    /// one coalesced reprotect batch, so that queries skip them until they are
    /// written again. Returns the indices of the handles that changed.
    ///
    /// Handles that are unmapped or guard GPU data with a `pre_action` keep
    /// their state. Writes to volatile pages raise no signal, so the caller MUST
    /// compare the returned pages with their last known content once more: a
    /// write that landed before this call protected them is not reported.
    #[must_use = "writes racing with the demotion are only found by checking these pages again"]
    pub fn demote_volatile_pages(&self, page_indices: &[usize]) -> Vec<usize> {
        let mut batch = ReprotectBatch::new();
        self.demote_volatile_pages_deferred(page_indices, &mut batch)
    }

    /// Like [`Self::demote_volatile_pages`], but leaves applying the coalesced
    /// reprotections and releasing the tracking lock to `batch` so demotions
    /// across multiple handles coalesce into a single OS protection pass.
    ///
    /// Writes to demoted pages are not trapped until `batch` is flushed or
    /// dropped; callers MUST flush `batch` before comparing the returned pages
    /// with their last known content.
    #[must_use = "writes racing with the demotion are only found by checking these pages again"]
    pub fn demote_volatile_pages_deferred<'a>(
        &'a self,
        page_indices: &[usize],
        batch: &mut ReprotectBatch<'a>,
    ) -> Vec<usize> {
        let mut demoted = Vec::with_capacity(page_indices.len());
        let Some(first) = self.handles.first() else {
            return demoted;
        };
        if page_indices.is_empty() {
            return demoted;
        }

        let pending = batch.pending_updates(first.tracking());
        pending.reserve(page_indices.len() * 2);
        for &idx in page_indices {
            let Some(handle) = self.handles.get(idx) else {
                continue;
            };
            if !handle.is_volatile() {
                continue;
            }
            // Clear the lock-free mirror BEFORE demoting the child handle so
            // concurrent readers never observe `volatile_words == 1` for a
            // non-volatile handle.
            self.clear_volatile_bit(idx);
            if handle.clear_volatile_and_reprotect(pending) {
                demoted.push(idx);
            } else if handle.is_volatile() {
                self.set_volatile_bit(idx);
            }
        }
        demoted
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

        if start == last {
            self.handles[start].register_action_shared(action);
            return;
        }

        let mut changed_indices = SmallCopyVec::<usize, 16>::new(0);
        for (i, handle) in self.handles.iter().enumerate().take(last + 1).skip(start) {
            if handle.set_pre_action_shared_flag(Arc::clone(&action)) {
                changed_indices.push(i);
            }
        }

        let changed = changed_indices.as_slice();
        if !changed.is_empty() {
            let tracking = self.handles[changed[0]].tracking();
            let mut pending = Vec::with_capacity(changed.len() * 2);
            {
                let _lock = tracking.tracking_lock.lock();
                for &idx in changed {
                    self.handles[idx].update_regions_protection_for_arm_deferred(&mut pending);
                }
                flush_batched_reprotects(tracking, &mut pending);
            }
        }
    }

    /// Like [`Self::register_action`], but leaves handles that already have an
    /// action armed untouched.
    ///
    /// For callers whose action is interchangeable between registrations, this
    /// makes re-arming a mostly armed range cheap.
    pub fn arm_action(
        &self,
        address: u64,
        size: u64,
        action: &Arc<dyn Fn(u64, u64) + Send + Sync>,
    ) {
        self.arm_action_spans(&[(address, size)], action);
    }

    /// [`Self::arm_action`] for each `(address, size)` of `spans`, protecting
    /// every newly armed page in one coalesced batch.
    ///
    /// Already-armed pages are skipped 64 at a time via `self.armed_words` with
    /// zero child-handle dereferences, zero mutexes, and zero `mprotect`
    /// syscalls. Spans may overlap or share pages.
    pub fn arm_action_spans(
        &self,
        spans: &[(u64, u64)],
        action: &Arc<dyn Fn(u64, u64) + Send + Sync>,
    ) {
        let mut batch = ReprotectBatch::new();
        self.arm_action_spans_batched(spans, action, &mut batch);
    }

    /// Arms unarmed bits in `armed_words[w]` matching `mask` under each child's
    /// `pre_action` lock, performing a single `SeqCst` `fetch_or` per 64-page
    /// word and reconciling under `pre_action.lock()` only if a concurrent
    /// disarm raced via `disarm_start_seq`.
    #[inline]
    fn arm_word_unarmed_bits(
        &self,
        w: usize,
        mask: u64,
        matches_shared: bool,
        action: &SharedRegionSignal,
        mut push_armed: impl FnMut(usize),
    ) {
        let mut unarmed = (!self.pre_action_tracking.armed_words[w].load(Ordering::Acquire)) & mask;
        if unarmed == 0 {
            return;
        }
        let disarm_seq_before = self
            .pre_action_tracking
            .disarm_start_seq
            .load(Ordering::Acquire);
        let mut word_mask = 0u64;
        while unarmed != 0 {
            let bit = unarmed.trailing_zeros() as usize;
            unarmed &= unarmed - 1;
            let idx = (w << 6) | bit;
            // Lock-free fast check avoids acquiring `pre_action.lock()` when
            // the child handle is already armed (e.g. concurrent arming race or
            // stale parent bit).
            if self.handles[idx].has_pre_action() {
                continue;
            }
            let (did_arm, defer_bit) = if matches_shared {
                self.handles[idx]
                    .arm_pre_action_parent_shared_deferred_bitmap(&self.pre_action_tracking, action)
            } else {
                self.handles[idx]
                    .arm_pre_action_custom_deferred_bitmap(&self.pre_action_tracking, action)
            };
            if did_arm {
                if defer_bit {
                    word_mask |= 1u64 << bit;
                }
                push_armed(idx);
            }
        }
        if word_mask != 0 {
            self.pre_action_tracking.armed_words[w].fetch_or(word_mask, Ordering::SeqCst);
            if self
                .pre_action_tracking
                .disarm_start_seq
                .load(Ordering::SeqCst)
                != disarm_seq_before
            {
                let mut reconcile = word_mask;
                while reconcile != 0 {
                    let bit = reconcile.trailing_zeros() as usize;
                    reconcile &= reconcile - 1;
                    self.handles[(w << 6) | bit]
                        .reconcile_parent_armed_bit(&self.pre_action_tracking);
                }
            }
        }
    }

    /// Stage 1 of two-stage batched arming: marks unarmed child handles across
    /// `spans` as armed under each handle's own `pre_action.lock()` WITHOUT
    /// acquiring `tracking_lock`, appending newly armed child handle indices to
    /// `out_indices`.
    ///
    /// Callers MUST follow up with [`Self::emit_armed_protection_updates_batched`]
    /// on the collected slice before publishing `armed_sync`.
    pub fn arm_action_spans_unlocked(
        &self,
        spans: &[(u64, u64)],
        action: &Arc<dyn Fn(u64, u64) + Send + Sync>,
        out_indices: &mut Vec<usize>,
    ) {
        let shared = self
            .pre_action_tracking
            .shared_action
            .get_or_init(|| Arc::clone(action));
        let matches_shared = Arc::ptr_eq(shared, action);
        let self_end = self.address.saturating_add(self.size);
        for &(address, size) in spans {
            if size == 0 {
                continue;
            }
            let clamped_start = address.max(self.address);
            let clamped_end = address.saturating_add(size).min(self_end);
            if clamped_start >= clamped_end {
                continue;
            }
            let (start, last) = self.handle_range(clamped_start, clamped_end - clamped_start);
            let start_word = start >> 6;
            let end_word = last >> 6;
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
                self.arm_word_unarmed_bits(w, low & high, matches_shared, action, |idx| {
                    out_indices.push(idx);
                });
            }
        }
    }

    /// Stage 2 of two-stage batched arming: emits coalesced host and guest
    /// protection updates for child handle indices previously collected by
    /// [`Self::arm_action_spans_unlocked`] into `batch` (acquiring
    /// `tracking_lock` once across all handles sharing `batch`).
    pub fn emit_armed_protection_updates_batched<'a>(
        &'a self,
        armed_indices: &[usize],
        batch: &mut ReprotectBatch<'a>,
    ) {
        let Some(&first_idx) = armed_indices.first() else {
            return;
        };
        let (pending, host_pending, defer_host_in_pending) =
            batch.pending_and_host_updates_flagged(self.handles[first_idx].tracking());
        let mut host_run: Option<super::HostReprotectUpdate> = None;
        let mut guest_run: Option<super::HostReprotectUpdate> = None;
        for &idx in armed_indices {
            self.handles[idx].for_each_arm_protection_update(|addr, size, perm, guest| {
                if guest {
                    coalesce_arm_run(&mut guest_run, addr, size, perm, |a, s, p| {
                        pending.push((a, s, p, true));
                    });
                } else {
                    coalesce_arm_run(&mut host_run, addr, size, perm, |a, s, p| {
                        if defer_host_in_pending {
                            pending.push((a, s, p, false));
                        } else {
                            host_pending.push((a, s, p));
                        }
                    });
                }
            });
        }
        if let Some((a, s, p)) = host_run {
            if defer_host_in_pending {
                pending.push((a, s, p, false));
            } else {
                host_pending.push((a, s, p));
            }
        }
        if let Some((a, s, p)) = guest_run {
            pending.push((a, s, p, true));
        }
    }

    /// [`Self::arm_action_spans`] collecting deferred protection updates into `batch`.
    ///
    /// Coalesces multiple handles armed in the same host sync into one
    /// `tracking_lock` acquisition and one sorted, merged OS `mprotect` pass.
    pub fn arm_action_spans_batched<'a>(
        &'a self,
        spans: &[(u64, u64)],
        action: &Arc<dyn Fn(u64, u64) + Send + Sync>,
        batch: &mut ReprotectBatch<'a>,
    ) {
        let shared = self
            .pre_action_tracking
            .shared_action
            .get_or_init(|| Arc::clone(action));
        let matches_shared = Arc::ptr_eq(shared, action);
        let self_end = self.address.saturating_add(self.size);
        let mut armed = SmallCopyVec::<usize, 256>::new(0);
        for &(address, size) in spans {
            if size == 0 {
                continue;
            }
            let clamped_start = address.max(self.address);
            let clamped_end = address.saturating_add(size).min(self_end);
            if clamped_start >= clamped_end {
                continue;
            }
            let (start, last) = self.handle_range(clamped_start, clamped_end - clamped_start);
            let start_word = start >> 6;
            let end_word = last >> 6;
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
                self.arm_word_unarmed_bits(w, low & high, matches_shared, action, |idx| {
                    armed.push(idx);
                });
            }
        }
        self.emit_armed_protection_updates_batched(armed.as_slice(), batch);
    }

    /// Register the exact-extent flush predicate for host accesses on every
    /// handle (see [`RegionHandle::register_host_flush_filter`]).
    pub fn register_host_flush_filter(&self, filter: &Arc<dyn Fn(u64, u64) -> bool + Send + Sync>) {
        for handle in &self.handles {
            handle.register_host_flush_filter(Arc::clone(filter));
        }
    }

    /// Register (or replace, on inherited handles) the sub-page fault emulation
    /// handler on every handle (see [`RegionHandle::register_subpage_handler`]).
    pub fn register_subpage_handler(&self, handler: &Arc<dyn SubPageHandler>) {
        for handle in &self.handles {
            handle.register_subpage_handler(Arc::clone(handler));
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
        self.clear_pre_actions_in_spans(&[(address, size)], should_clear);
    }

    /// Clear pending `pre_action` callbacks on idle granular handles across all
    /// `(address, size)` entries in `spans` for which `should_clear(h_addr, h_size)`
    /// holds, flushing every lifted region under a single `tracking_lock`
    /// acquisition and [`ReprotectBatch`] (or deferring to an enclosing
    /// [`super::MemoryTracking::virtual_memory_event`]).
    pub fn clear_pre_actions_in_spans(
        &self,
        spans: &[(u64, u64)],
        should_clear: &dyn Fn(u64, u64) -> bool,
    ) {
        if spans.is_empty() {
            return;
        }
        let self_end = self.address.saturating_add(self.size);
        if let &[(address, size)] = spans {
            if size == 0 {
                return;
            }
            let clamped_start = address.max(self.address);
            let clamped_end = address.saturating_add(size).min(self_end);
            if clamped_start >= clamped_end {
                return;
            }
            let (start, last) = self.handle_range(clamped_start, clamped_end - clamped_start);
            if start == last {
                let bit = 1u64 << (start & 63);
                if (self.pre_action_tracking.armed_words[start >> 6].load(Ordering::Acquire) & bit)
                    == 0
                {
                    return;
                }
                let handle = &self.handles[start];
                let h_addr = handle.real_address();
                let h_size = handle.real_size();
                if handle.clear_pre_action_flag_if_idle(&|| should_clear(h_addr, h_size)) {
                    let tracking = handle.tracking();
                    let state = handle.state_arc();
                    if !super::try_defer_vme_reprotect_single(tracking, &state) {
                        let mut batch = ReprotectBatch::new();
                        let pending = batch.pending_updates(tracking);
                        handle.update_regions_protection_deferred(pending);
                        batch.flush();
                    }
                }
                return;
            }
        }

        let mut cleared_indices = SmallCopyVec::<usize, 16>::new(0);
        for &(address, size) in spans {
            if size == 0 {
                continue;
            }
            let clamped_start = address.max(self.address);
            let clamped_end = address.saturating_add(size).min(self_end);
            if clamped_start >= clamped_end {
                continue;
            }
            let (start, last) = self.handle_range(clamped_start, clamped_end - clamped_start);
            let start_word = start >> 6;
            let end_word = last >> 6;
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
                let mut armed =
                    self.pre_action_tracking.armed_words[w].load(Ordering::Acquire) & low & high;
                while armed != 0 {
                    let bit = armed.trailing_zeros() as usize;
                    armed &= armed - 1;
                    let i = (w << 6) | bit;
                    let handle = &self.handles[i];
                    let h_addr = handle.real_address();
                    let h_size = handle.real_size();
                    if handle.clear_pre_action_flag_if_idle(&|| should_clear(h_addr, h_size)) {
                        cleared_indices.push(i);
                    }
                }
            }
        }

        let cleared = cleared_indices.as_slice();
        if !cleared.is_empty() {
            let tracking = self.handles[cleared[0]].tracking();
            if !super::try_defer_vme_reprotect_batch(
                tracking,
                cleared.iter().map(|&idx| self.handles[idx].state_arc()),
            ) {
                let mut batch = ReprotectBatch::with_pending(Vec::with_capacity(cleared.len() * 2));
                let pending = batch.pending_updates(tracking);
                for &idx in cleared {
                    self.handles[idx].update_regions_protection_deferred(pending);
                }
                batch.flush();
            }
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
            handle.register_precise_action_shared(Arc::clone(&action));
        }
    }
}

impl Drop for MultiRegionHandle {
    /// Mirrors C# `MultiRegionHandle.Dispose`, unlinking every child handle in
    /// one batch so a large buffer restores its protection with one OS call per
    /// contiguous run instead of one per page.
    ///
    /// Handles still shared through [`Self::handles`] stay tracked and unlink
    /// when their last reference drops.
    fn drop(&mut self) {
        let Some(first) = self.handles.first() else {
            return;
        };
        let tracking = first.tracking();
        let mut pending = Vec::with_capacity(self.handles.len() * 2);
        let mut empty = Vec::with_capacity(self.handles.len() * 2);

        let _lock = tracking.tracking_lock.lock();
        for handle in &self.handles {
            if Arc::strong_count(handle) == 1 {
                handle.unlink_deferred(&mut pending, &mut empty);
            }
        }
        flush_batched_reprotects(tracking, &mut pending);
        tracking.remove_virtual_batch(&mut empty);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::enums::MemoryPermission;
    use crate::tracking::region_handle::{
        BDA_CHECK_COUNT_FOR_INFREQUENT, CHECK_COUNT_FOR_INFREQUENT, CHECK_FRAMES_FOR_INFREQUENT,
    };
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

    type ReprotectLog = Arc<Mutex<Vec<(u64, u64, MemoryPermission, bool)>>>;

    /// Records every `tracking_reprotect` call.
    struct RecordingMem(ReprotectLog);
    impl TrackableMemory for RecordingMem {
        fn is_range_mapped(&self, _va: u64, _size: u64) -> bool {
            true
        }
        fn tracking_reprotect(&self, va: u64, size: u64, perm: MemoryPermission, guest: bool) {
            self.0.lock().push((va, size, perm, guest));
        }
    }

    fn make_recording_tracking() -> (MemoryTracking, ReprotectLog) {
        let log: ReprotectLog = Arc::new(Mutex::new(Vec::new()));
        let tracking = MemoryTracking::new(Box::new(RecordingMem(Arc::clone(&log))), 4096, true);
        (tracking, log)
    }

    /// The recorded calls that changed what the guest may access.
    fn guest_calls(log: &ReprotectLog) -> Vec<(u64, u64, MemoryPermission)> {
        log.lock()
            .iter()
            .filter(|call| call.3)
            .map(|&(va, size, perm, _)| (va, size, perm))
            .collect()
    }

    /// Fault a guest write into each page of `pages`.
    fn write_pages(tracking: &MemoryTracking, pages: std::ops::Range<u64>) {
        for page in pages {
            assert!(tracking.virtual_memory_event(page * 0x1000, 4, true, false, None, true));
        }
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

    #[test]
    fn batched_reprotect_coalesces_contiguous_pages_across_query_register_and_clear() {
        let (tracking, log) = make_recording_tracking();
        let multi =
            tracking.begin_granular_tracking(0x10000, 0x10000, None, 0x1000, 0, RegionFlags::NONE);

        // 1. Sequenced query over 16 contiguous dirty pages must coalesce into
        //    ONE host + ONE guest tracking_reprotect call of size 0x10000.
        log.lock().clear();
        let total = AtomicU64::new(0);
        multi.query_modified_seq(
            0x10000,
            0x10000,
            &|_a, s| {
                total.fetch_add(s, Ordering::Relaxed);
            },
            1,
        );
        assert_eq!(total.load(Ordering::Relaxed), 0x10000);
        {
            let calls = log.lock();
            assert_eq!(
                calls.as_slice(),
                &[
                    (0x10000, 0x10000, MemoryPermission::READ, false),
                    (0x10000, 0x10000, MemoryPermission::READ, true),
                ],
                "16 contiguous pages must coalesce into 1 host + 1 guest reprotect call"
            );
        }

        // 2. register_action over 16 contiguous pages must coalesce into 1 host + 1 guest NONE.
        log.lock().clear();
        multi.register_action(0x10000, 0x10000, Arc::new(|_, _| {}));
        {
            let calls = log.lock();
            assert_eq!(
                calls.as_slice(),
                &[
                    (0x10000, 0x10000, MemoryPermission::NONE, false),
                    (0x10000, 0x10000, MemoryPermission::NONE, true),
                ]
            );
        }

        // 3. clear_pre_actions_in_range over 16 contiguous pages must coalesce into 1 host + 1 guest READ.
        log.lock().clear();
        multi.clear_pre_actions_in_range(0x10000, 0x10000, &|_, _| true);
        {
            let calls = log.lock();
            assert_eq!(
                calls.as_slice(),
                &[
                    (0x10000, 0x10000, MemoryPermission::READ, false),
                    (0x10000, 0x10000, MemoryPermission::READ, true),
                ]
            );
        }

        // 4. Non-contiguous dirty pages (pages 0..4 and pages 8..12) must emit
        //    2 coalesced host spans in query_modified_range. The guest pages
        //    between them are already READ, so one guest call spans the gap.
        for page in [0u64, 1, 2, 3, 8, 9, 10, 11] {
            for guest in [false, true] {
                assert!(tracking.virtual_memory_event(
                    0x10000 + page * 0x1000,
                    4,
                    true,
                    false,
                    None,
                    guest
                ));
            }
        }
        log.lock().clear();
        let reported: Arc<Mutex<Vec<(u64, u64)>>> = Arc::new(Mutex::new(Vec::new()));
        let reported_cb = Arc::clone(&reported);
        multi.query_modified_range(0x10000, 0x10000, &move |a, s| {
            reported_cb.lock().push((a, s));
        });
        assert_eq!(
            reported.lock().as_slice(),
            &[(0x10000, 0x4000), (0x18000, 0x4000)]
        );
        {
            let calls = log.lock();
            assert_eq!(
                calls.as_slice(),
                &[
                    (0x10000, 0x4000, MemoryPermission::READ, false),
                    (0x18000, 0x4000, MemoryPermission::READ, false),
                    (0x10000, 0xC000, MemoryPermission::READ, true),
                ]
            );
        }

        // 5. A gap page with a different permission must never be spanned.
        multi.register_action(0x15000, 0x1000, Arc::new(|_, _| {}));
        for page in [4u64, 6] {
            assert!(tracking.virtual_memory_event(
                0x10000 + page * 0x1000,
                4,
                true,
                false,
                None,
                true
            ));
        }
        log.lock().clear();
        multi.query_modified_range(0x10000, 0x10000, &|_, _| {});
        assert_eq!(
            log.lock().as_slice(),
            &[
                (0x14000, 0x1000, MemoryPermission::READ, true),
                (0x16000, 0x1000, MemoryPermission::READ, true),
            ]
        );
    }

    /// Runs that [`MultiRegionHandle::defer_modified_seq_with_volatility`] reports.
    fn defer_runs<'a>(
        multi: &'a MultiRegionHandle,
        seq: i32,
        batch: &mut ReprotectBatch<'a>,
    ) -> Vec<(u64, u64, bool)> {
        let runs = Mutex::new(Vec::new());
        multi.defer_modified_seq_with_volatility(
            multi.address,
            multi.size,
            &|a, s, v| runs.lock().push((a, s, v)),
            seq,
            batch,
        );
        runs.into_inner()
    }

    #[test]
    fn deferred_queries_protect_pages_of_neighboring_handles_at_once() {
        let (tracking, log) = make_recording_tracking();
        let handles: Vec<_> = (0..4u64)
            .map(|i| {
                let address = 0x10000 + i * 0x2000;
                tracking.begin_granular_tracking(
                    address,
                    0x2000,
                    None,
                    0x1000,
                    0,
                    RegionFlags::NONE,
                )
            })
            .collect();
        // Not tracked by pages, but part of the same batch.
        let whole = tracking.begin_tracking(0x18000, 0x1000, 0, RegionFlags::NONE);

        log.lock().clear();
        {
            let mut batch = ReprotectBatch::new();
            for (i, handle) in (0u64..).zip(&handles) {
                assert_eq!(
                    defer_runs(handle, 1, &mut batch),
                    [(0x10000 + i * 0x2000, 0x2000, false)]
                );
            }
            whole.reprotect_batched(false, &mut batch);
            assert!(!whole.dirty());
            assert!(log.lock().is_empty(), "nothing is protected before the end");
        }
        assert_eq!(
            guest_calls(&log),
            [(0x10000, 0x9000, MemoryPermission::READ)]
        );

        // Writes are reported from then on, to the handle they belong to.
        write_pages(&tracking, 0x13..0x14);
        assert!(!handles[0].has_pending_sync_for_seq(2));
        let mut batch = ReprotectBatch::new();
        assert_eq!(defer_runs(&handles[0], 2, &mut batch), []);
        assert_eq!(
            defer_runs(&handles[1], 2, &mut batch),
            [(0x13000, 0x1000, false)]
        );
        // The same sequence does not report it twice.
        assert_eq!(defer_runs(&handles[1], 2, &mut batch), []);
    }

    #[test]
    fn deferred_queries_hold_back_guest_writes_until_pages_are_protected() {
        let (tracking, _) = make_recording_tracking();
        let tracking = Arc::new(tracking);
        let multi =
            tracking.begin_granular_tracking(0x10000, 0x2000, None, 0x1000, 0, RegionFlags::NONE);

        let mut batch = ReprotectBatch::new();
        assert_eq!(defer_runs(&multi, 1, &mut batch).len(), 1);
        assert!(!multi.has_pending_sync_for_seq(2));

        // A fault that comes too early must not have its dirty flag lost, nor the
        // permission it needs replaced by the one that is still to be applied.
        let writer = {
            let tracking = Arc::clone(&tracking);
            std::thread::spawn(move || {
                tracking.virtual_memory_event(0x10000, 4, true, false, None, true)
            })
        };
        std::thread::sleep(std::time::Duration::from_millis(20));
        assert!(!multi.has_pending_sync_for_seq(2), "waits for the batch");
        batch.flush();
        assert!(writer.join().expect("writer"));
        assert_eq!(query_runs(&multi, 0x10000, 0x2000, 2), [(0x10000, 0x1000)]);
    }

    #[test]
    fn deferred_queries_of_volatile_pages_do_not_lock_anything() {
        let (tracking, log) = make_recording_tracking();
        let multi =
            tracking.begin_granular_tracking(0x10000, 0x1000, None, 0x1000, 0, RegionFlags::NONE);
        // Becomes volatile the same way as with other queries.
        for seq in 1..=3 {
            write_pages(&tracking, 0x10..0x11);
            assert_eq!(
                defer_runs(&multi, seq, &mut ReprotectBatch::new()),
                [(0x10000, 0x1000, false)]
            );
        }
        log.lock().clear();
        let mut batch = ReprotectBatch::new();
        assert_eq!(defer_runs(&multi, 4, &mut batch), [(0x10000, 0x1000, true)]);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let is_free = tracking.inner().tracking_lock.try_lock().is_some();
                assert!(is_free, "the batch must not lock anything yet");
            });
        });
        drop(batch);
        assert!(log.lock().is_empty());
    }

    #[test]
    fn deferred_queries_of_scattered_ranges_protect_all_of_them_at_once() {
        let (tracking, log) = make_recording_tracking();
        let multi =
            tracking.begin_granular_tracking(0x0, 0x40_0000, None, 0x1000, 0, RegionFlags::NONE);
        multi.set_read_ahead(2);
        assert_eq!(query_runs(&multi, 0x0, 0x40_0000, 1), [(0x0, 0x40_0000)]);
        // The last one is farther than the 1 MiB reprotect bridge threshold.
        for pages in [0x10..0x13, 0x110..0x111, 0x300..0x304] {
            write_pages(&tracking, pages);
        }

        log.lock().clear();
        let runs = Mutex::new(Vec::new());
        let mut batch = ReprotectBatch::new();
        for address in [0x1_0010, 0x11_0020, 0x30_0030, 0x20_0000] {
            let report = |a, s, _| runs.lock().push((a, s));
            multi.defer_modified_seq_with_volatility(address, 4, &report, 2, &mut batch);
        }
        assert!(log.lock().is_empty());
        drop(batch);
        // Including two more pages each, provided that they are dirty.
        assert_eq!(
            runs.into_inner(),
            [(0x1_0000, 0x3000), (0x11_0000, 0x1000), (0x30_0000, 0x3000)]
        );
        assert_eq!(
            guest_calls(&log),
            [
                (0x1_0000, 0x10_1000, MemoryPermission::READ),
                (0x30_0000, 0x3000, MemoryPermission::READ),
            ]
        );
        assert!(multi.handles()[0x303].dirty(), "left for later");
    }

    #[test]
    fn whole_deferred_queries_find_the_same_pages_as_full_scans() {
        const PAGES: u64 = 64 * 5 + 7;

        /// Pages to write ahead of each sequence.
        const WRITES: [&[u64]; 8] = [
            &[],
            &[0, 63, 64, PAGES - 1],
            &[130, 131, 132, 191, 192],
            &[],
            &[5, 200],
            &[5, 200, 201],
            &[5, 200],
            &[5, 326],
        ];

        for threshold in [None, Some(2), Some(6)] {
            let tracking = [make_tracking(), make_tracking()];
            let [fast, full] = tracking.each_ref().map(|tracking| {
                let multi = tracking.begin_granular_tracking(
                    0x10000,
                    PAGES * 0x1000,
                    None,
                    0x1000,
                    0,
                    RegionFlags::NONE,
                );
                if let Some(threshold) = threshold {
                    multi.set_volatile_threshold(threshold);
                }
                multi
            });

            for (seq, pages) in (1..).zip(WRITES) {
                let write = |page: u64| {
                    for tracking in &tracking {
                        write_pages(tracking, 0x10 + page..0x11 + page);
                    }
                };
                for &page in pages {
                    write(page);
                }

                let expected = Mutex::new(Vec::new());
                full.query_modified_seq_with_volatility(
                    full.address,
                    full.size,
                    &|a, s, v| expected.lock().push((a, s, v)),
                    seq,
                );
                assert_eq!(
                    defer_runs(&fast, seq, &mut ReprotectBatch::new()),
                    expected.into_inner(),
                    "{threshold:?}, sequence {seq}"
                );
                for (page, (a, b)) in (0..).zip(fast.handles().iter().zip(full.handles())) {
                    assert_eq!(a.dirty(), b.dirty(), "page {page}");
                    assert_eq!(a.is_volatile(), b.is_volatile(), "page {page}");
                }

                // Later writes have to wait for the next sequence, whether anything
                // else in the same word was dirty or not.
                for page in [70, 250] {
                    write(page);
                }
                for multi in [&fast, &full] {
                    assert!(!multi.has_pending_sync_for_seq(seq));
                    assert!(multi.has_pending_sync_for_seq(seq + 1));
                    assert_eq!(query_runs(multi, 0x10000 + 250 * 0x1000, 0x1000, seq), []);
                    assert_eq!(query_runs(multi, 0x10000, PAGES * 0x1000, seq), []);
                }

                // Unless they are forced.
                for multi in [&fast, &full] {
                    multi.force_dirty(0x10000 + 300 * 0x1000, 0x1000);
                    assert_eq!(
                        query_runs(multi, 0x10000 + 300 * 0x1000, 0x1000, seq),
                        [(0x10000 + 300 * 0x1000, 0x1000)]
                    );
                }
            }

            // Five times with the one from the start, but no more than that.
            let is_volatile = |page: usize| fast.handles()[page].is_volatile();
            assert_eq!(is_volatile(5), threshold != Some(6), "{threshold:?}");
            assert!(!is_volatile(1));
        }
    }

    fn query_runs(multi: &MultiRegionHandle, addr: u64, size: u64, seq: i32) -> Vec<(u64, u64)> {
        let runs = Mutex::new(Vec::new());
        multi.query_modified_seq(addr, size, &|a, s| runs.lock().push((a, s)), seq);
        runs.into_inner()
    }

    #[test]
    fn read_ahead_consumes_following_dirty_pages_once() {
        let tracking = make_tracking();
        let multi =
            tracking.begin_granular_tracking(0x0, 0x8000, None, 0x1000, 0, RegionFlags::NONE);
        multi.set_read_ahead(3);
        assert_eq!(query_runs(&multi, 0x0, 0x8000, 1), vec![(0x0, 0x8000)]);

        // Pages 1..=6 written: querying page 1 also consumes pages 2..=4.
        for page in 1..=6u64 {
            assert!(tracking.virtual_memory_event(page * 0x1000, 4, true, false, None, false));
        }
        assert_eq!(query_runs(&multi, 0x1000, 0x100, 2), vec![(0x1000, 0x4000)]);
        assert_eq!(
            query_runs(&multi, 0x2000, 0x100, 2),
            Vec::<(u64, u64)>::new()
        );

        // A page consumed early stays unchecked, so a write landing before its
        // own query in the same sequence is still reported.
        assert!(tracking.virtual_memory_event(0x3000, 4, true, false, None, false));
        assert_eq!(query_runs(&multi, 0x3000, 0x100, 2), vec![(0x3000, 0x1000)]);

        // Pages past the read-ahead limit were left for their own query.
        assert_eq!(query_runs(&multi, 0x5000, 0x100, 2), vec![(0x5000, 0x2000)]);
    }

    /// Each slot of a double or triple-buffered ring buffer is found clean while
    /// the other slots take their turn, and still has to become volatile.
    #[test]
    fn buffered_ring_pages_become_volatile_in_three_cycles() {
        const SLOT_PAGES: u64 = 4;

        for slots in [2, 3] {
            let (tracking, log) = make_recording_tracking();
            let size = slots * SLOT_PAGES * 0x1000;
            let multi =
                tracking.begin_granular_tracking(0x0, size, None, 0x1000, 0, RegionFlags::NONE);
            // Clear initial creation dirtiness uniformly so all slots start at
            // `volatile_count == 0` before measuring the 3 ring cycles.
            for h in multi.handles() {
                h.reprotect(false);
            }

            let mut sequence = 0;
            let mut run_cycle = || {
                for slot in 0..slots {
                    write_pages(&tracking, slot * SLOT_PAGES..(slot + 1) * SLOT_PAGES);
                    sequence += 1;
                    // Several draws bind the whole buffer in the same sequence.
                    for _ in 0..20 {
                        multi.query_modified_seq(0x0, size, &|_, _| {}, sequence);
                    }
                }
            };

            run_cycle();
            run_cycle();
            assert!(!multi.handles().iter().any(|h| h.is_volatile()));
            run_cycle();
            assert!(
                multi.handles().iter().all(|h| h.is_volatile()),
                "{slots} slots"
            );

            log.lock().clear();
            run_cycle();
            assert!(log.lock().is_empty(), "volatile pages stay writable");
        }
    }

    /// Query all of `multi` in each of the 200 sequences of `frame`.
    fn query_frame(multi: &MultiRegionHandle, frame: u32) {
        let first = i32::try_from(frame).unwrap() * 200;
        for sequence in first..first + 200 {
            multi.query_modified_seq(multi.address, multi.size, &|_, _| {}, sequence);
        }
    }

    /// Like `buffered_ring_pages_become_volatile_in_three_cycles`, with a slot written
    /// per frame instead of per sequence.
    #[test]
    fn frame_paced_ring_pages_become_volatile_in_three_cycles() {
        const SLOT_PAGES: u64 = 4;

        for (slots, reports_frames) in [(2, true), (3, true), (4, true), (3, false)] {
            let (tracking, log) = make_recording_tracking();
            let size = slots * SLOT_PAGES * 0x1000;
            let multi =
                tracking.begin_granular_tracking(0x0, size, None, 0x1000, 0, RegionFlags::NONE);
            for h in multi.handles() {
                h.reprotect(false);
            }

            let mut frame = 0;
            let mut run_cycle = || {
                for slot in 0..slots {
                    frame += 1;
                    if reports_frames {
                        multi.set_tracking_frame(frame);
                        assert_eq!(tracking.frame_number(), frame);
                    }
                    write_pages(&tracking, slot * SLOT_PAGES..(slot + 1) * SLOT_PAGES);
                    query_frame(&multi, frame);
                }
            };

            run_cycle();
            run_cycle();
            assert!(!multi.handles().iter().any(|h| h.is_volatile()));
            run_cycle();
            if reports_frames {
                assert!(
                    multi.handles().iter().all(|h| h.is_volatile()),
                    "{slots} slots"
                );
                log.lock().clear();
                run_cycle();
                assert!(log.lock().is_empty(), "volatile pages stay writable");
            } else {
                // There are too many checks between any two writes.
                for _ in 0..20 {
                    run_cycle();
                }
                assert!(!multi.handles().iter().any(|h| h.is_volatile()));
            }
        }
    }

    /// A page that is written once per frame is worth a fault if it is checked in every
    /// one of many sequences, but not if that happens just a few times.
    #[test]
    fn check_paced_pages_become_volatile_by_sequences_rather_than_frames() {
        for (by_checks, frame_step, sequences, volatile) in [
            (true, 1, 200, true),
            (true, 3, 200, false),
            (true, 3, BDA_CHECK_COUNT_FOR_INFREQUENT, false),
            (true, 3, BDA_CHECK_COUNT_FOR_INFREQUENT - 1, true),
            (false, 3, 200, true),
        ] {
            let tracking = make_tracking();
            let multi =
                tracking.begin_granular_tracking(0x0, 0x4000, None, 0x1000, 0, RegionFlags::NONE);
            multi.set_count_by_checks(by_checks);
            for write in 1..=10 {
                let frame = write * frame_step;
                multi.set_tracking_frame(frame);
                write_pages(&tracking, 1..2);
                let first = i32::try_from(frame).unwrap() * 1000;
                // The first one consumes the write, the others find the page clean. More
                // than one query in the same sequence makes no difference.
                for sequence in first..=first + sequences {
                    for _ in 0..3 {
                        multi.query_modified_seq(0x0, 0x4000, &|_, _| {}, sequence);
                    }
                }
            }
            let is_volatile = |page: usize| multi.handles()[page].is_volatile();
            assert_eq!(
                is_volatile(1),
                volatile,
                "{by_checks} step={frame_step} {sequences}"
            );
            assert!(!is_volatile(0) && !is_volatile(2));
        }
    }

    #[test]
    fn check_paced_pages_count_all_skipped_checks() {
        let bda = u32::try_from(BDA_CHECK_COUNT_FOR_INFREQUENT).unwrap();
        for (frame_step, skipped, volatile) in
            [(3, bda - 1, true), (3, bda, false), (1, u32::MAX, true)]
        {
            let tracking = make_tracking();
            let multi =
                tracking.begin_granular_tracking(0x0, 0x4000, None, 0x1000, 0, RegionFlags::NONE);
            multi.set_count_by_checks(true);
            for write in 1..=10 {
                let frame = write * frame_step;
                multi.set_tracking_frame(frame);
                multi.note_skipped_clean_checks(skipped);
                write_pages(&tracking, 1..2);
                let sequence = i32::try_from(write).unwrap();
                multi.query_modified_seq(0x0, 0x4000, &|_, _| {}, sequence);
            }
            assert_eq!(
                multi.handles()[1].is_volatile(),
                volatile,
                "step={frame_step} {skipped}"
            );
        }
    }

    /// Pages that are written once, or every now and then, stay write-tracked.
    #[test]
    fn static_pages_stay_write_tracked_with_frames() {
        let tracking = make_tracking();
        let multi =
            tracking.begin_granular_tracking(0x0, 0x4000, None, 0x1000, 0, RegionFlags::NONE);

        let mut frame = 0;
        for _ in 0..10 {
            for quiet in 0..=CHECK_FRAMES_FOR_INFREQUENT {
                frame += 1;
                multi.set_tracking_frame(frame);
                if quiet == 0 {
                    write_pages(&tracking, 0..2);
                }
                query_frame(&multi, frame);
            }
            assert!(!multi.handles().iter().any(|h| h.is_volatile() || h.dirty()));
            assert_eq!(
                multi.counting_words[0].load(Ordering::Relaxed) & 0xF,
                0,
                "settled pages are no longer visited by clean queries"
            );
        }
    }

    #[test]
    fn demoted_pages_need_frequent_writes_across_frames() {
        let tracking = make_tracking();
        let multi =
            tracking.begin_granular_tracking(0x0, 0x2000, None, 0x1000, 0, RegionFlags::NONE);
        let mut frame = 0;
        // Write to the first page after `quiet` frames without a write.
        let mut write_after = |quiet| {
            for turn in 0..=quiet {
                frame += 1;
                multi.set_tracking_frame(frame);
                if turn == quiet {
                    write_pages(&tracking, 0..1);
                }
                query_frame(&multi, frame);
            }
            multi.handles()[0].is_volatile()
        };
        // New pages are dirty, which counts as a write.
        assert_eq!((1..=8).find(|_| write_after(2)), Some(2));
        assert_eq!(multi.demote_volatile_pages(&[0]), vec![0]);

        // The first write follows a long quiet period, so it doesn't count.
        assert_eq!((1..=8).find(|_| write_after(2)), Some(4));
        assert_eq!(multi.demote_volatile_pages(&[0]), vec![0]);
        assert_eq!(
            (1..=8).find(|_| write_after(CHECK_FRAMES_FOR_INFREQUENT)),
            None
        );
        assert!(!multi.handles()[1].is_volatile());
    }

    #[test]
    fn unsequenced_queries_keep_reporting_every_write_with_frames() {
        let tracking = make_tracking();
        let multi =
            tracking.begin_granular_tracking(0x0, 0x4000, None, 0x1000, 0, RegionFlags::NONE);
        multi.query_modified(&|_, _| {});

        for frame in 1..=20 {
            multi.set_tracking_frame(frame);
            write_pages(&tracking, 1..3);
            let runs = Mutex::new(Vec::new());
            multi.query_modified(&|a, s| runs.lock().push((a, s)));
            assert_eq!(runs.into_inner(), vec![(0x1000, 0x2000)], "frame {frame}");
        }
        assert!(!multi.handles().iter().any(|h| h.is_volatile()));
    }

    /// Pages that are rewritten rarely stay write-tracked, however often they
    /// are found clean in between.
    #[test]
    fn rarely_written_pages_do_not_become_volatile() {
        let tracking = make_tracking();
        let multi =
            tracking.begin_granular_tracking(0x0, 0x4000, None, 0x1000, 0, RegionFlags::NONE);

        let mut sequence = 0;
        for _ in 0..6 {
            write_pages(&tracking, 0..4);
            for _ in 0..=CHECK_COUNT_FOR_INFREQUENT {
                sequence += 1;
                multi.query_modified_seq(0x0, 0x4000, &|_, _| {}, sequence);
            }
        }
        assert!(!multi.handles().iter().any(|h| h.is_volatile()));
        assert_eq!(
            multi.counting_words[0].load(Ordering::Relaxed) & 0xF,
            0,
            "settled pages are no longer visited by clean queries"
        );
    }

    /// Pages that are always consumed by their neighbor's read-ahead never see
    /// their own query find them dirty.
    #[test]
    fn read_ahead_pages_become_volatile_in_three_cycles() {
        let (tracking, log) = make_recording_tracking();
        let multi =
            tracking.begin_granular_tracking(0x0, 0x10000, None, 0x1000, 0, RegionFlags::NONE);
        multi.set_read_ahead(15);

        let run_cycle = |sequence| {
            write_pages(&tracking, 0..16);
            for page in 0..16 {
                multi.query_modified_seq(page * 0x1000, 0x100, &|_, _| {}, sequence);
            }
        };

        run_cycle(1);
        run_cycle(2);
        assert!(!multi.handles().iter().any(|h| h.is_volatile()));
        run_cycle(3);
        assert!(multi.handles().iter().all(|h| h.is_volatile()));

        log.lock().clear();
        run_cycle(4);
        assert!(log.lock().is_empty(), "volatile pages stay writable");
    }

    /// Unsequenced queries wait for the parent dirty flag, which only a write
    /// fault raises, so the pages must never stop faulting.
    #[test]
    fn unsequenced_queries_keep_reporting_every_write() {
        let tracking = make_tracking();
        let multi =
            tracking.begin_granular_tracking(0x0, 0x4000, None, 0x1000, 0, RegionFlags::NONE);
        multi.query_modified(&|_, _| {});

        for cycle in 0..8 {
            write_pages(&tracking, 1..3);
            let runs = Mutex::new(Vec::new());
            multi.query_modified(&|a, s| runs.lock().push((a, s)));
            assert_eq!(runs.into_inner(), vec![(0x1000, 0x2000)], "cycle {cycle}");
        }
        assert!(!multi.handles().iter().any(|h| h.is_volatile()));
    }

    #[test]
    fn drop_restores_protection_with_one_reprotect() {
        const SIZE: u64 = 0x100_0000;

        let (tracking, log) = make_recording_tracking();
        let multi = tracking.begin_granular_tracking(0x0, SIZE, None, 0x1000, 0, RegionFlags::NONE);
        multi.query_modified(&|_, _| {});
        // Tracked separately, so it has to survive the batched removal.
        let neighbor = tracking.begin_tracking(SIZE, 0x1000, 1, RegionFlags::NONE);
        neighbor.reprotect(false);

        log.lock().clear();
        drop(multi);
        assert_eq!(
            *log.lock(),
            vec![
                (0x0, SIZE, MemoryPermission::READ_WRITE, false),
                (0x0, SIZE, MemoryPermission::READ_WRITE, true),
            ]
        );
        assert_eq!(tracking.get_region_count(), 1);

        assert!(tracking.virtual_memory_event(SIZE, 4, true, false, None, true));
        assert!(neighbor.dirty());
    }

    #[test]
    fn drop_keeps_shared_and_overlapping_handles_tracked() {
        let (tracking, log) = make_recording_tracking();
        let multi =
            tracking.begin_granular_tracking(0x0, 0x6000, None, 0x1000, 0, RegionFlags::NONE);
        multi.query_modified(&|_, _| {});
        let shared = Arc::clone(&multi.handles()[1]);
        let overlapping = tracking.begin_tracking(0x4000, 0x1000, 1, RegionFlags::NONE);
        overlapping.reprotect(false);

        log.lock().clear();
        drop(multi);
        let guest_calls: Vec<_> = log.lock().iter().copied().filter(|c| c.3).collect();
        assert_eq!(
            guest_calls,
            vec![
                (0x0, 0x1000, MemoryPermission::READ_WRITE, true),
                (0x2000, 0x2000, MemoryPermission::READ_WRITE, true),
                (0x5000, 0x1000, MemoryPermission::READ_WRITE, true),
            ]
        );
        assert_eq!(tracking.get_region_count(), 2);

        write_pages(&tracking, 1..2);
        assert!(shared.dirty());
        write_pages(&tracking, 4..5);
        assert!(overlapping.dirty());

        drop(shared);
        drop(overlapping);
        assert_eq!(tracking.get_region_count(), 0);
    }

    #[test]
    fn read_ahead_stops_at_clean_checked_and_guarded_pages() {
        let tracking = make_tracking();
        let multi =
            tracking.begin_granular_tracking(0x0, 0x8000, None, 0x1000, 0, RegionFlags::NONE);
        multi.set_read_ahead(8);
        assert_eq!(query_runs(&multi, 0x0, 0x8000, 1), vec![(0x0, 0x8000)]);
        let write = |page: u64| {
            assert!(tracking.virtual_memory_event(page * 0x1000, 4, true, false, None, false));
        };

        // Clean page 2 ends the run.
        write(1);
        write(3);
        assert_eq!(query_runs(&multi, 0x1000, 0x100, 2), vec![(0x1000, 0x1000)]);

        // Page 3 is checked in sequence 2, then dirtied again: its write waits
        // for the next sequence even though page 2 runs into it.
        assert_eq!(query_runs(&multi, 0x3000, 0x100, 2), vec![(0x3000, 0x1000)]);
        write(2);
        write(3);
        assert_eq!(query_runs(&multi, 0x2000, 0x100, 2), vec![(0x2000, 0x1000)]);

        // A dirty page holding GPU data (armed pre-action) ends the run.
        write(5);
        write(6);
        multi.register_action(0x6000, 0x1000, Arc::new(|_, _| {}));
        assert_eq!(query_runs(&multi, 0x5000, 0x100, 3), vec![(0x5000, 0x1000)]);
        assert!(multi.handles()[6].dirty());
    }

    #[test]
    fn clean_check_matches_sequenced_query() {
        let tracking = make_tracking();
        let multi =
            tracking.begin_granular_tracking(0x0, 0x4000, None, 0x1000, 0, RegionFlags::NONE);
        assert!(!multi.is_clean_for_seq(0x0, 0x4000, 1));
        assert_eq!(query_runs(&multi, 0x0, 0x4000, 1), vec![(0x0, 0x4000)]);
        assert!(multi.is_clean_for_seq(0x0, 0x4000, 1));
        assert!(multi.is_clean_for_seq(0x0, 0x4000, 2));

        assert!(tracking.virtual_memory_event(0x1000, 4, true, false, None, false));
        assert!(!multi.is_clean_for_seq(0x0, 0x4000, 2));
        assert!(!multi.is_clean_for_seq(0x1000, 0x10, 2));
        assert!(multi.is_clean_for_seq(0x2000, 0x10, 2));
        assert_eq!(query_runs(&multi, 0x1000, 0x10, 2), vec![(0x1000, 0x1000)]);
        assert!(multi.is_clean_for_seq(0x1000, 0x10, 2));

        multi.force_dirty(0x1000, 0x10);
        assert!(!multi.is_clean_for_seq(0x1000, 0x10, 2));
    }

    #[test]
    fn arm_action_only_installs_on_unarmed_handles() {
        let tracking = make_tracking();
        let multi =
            tracking.begin_granular_tracking(0x0, 0x4000, None, 0x1000, 0, RegionFlags::NONE);
        multi.query_modified(&|_, _| {});

        let calls = Arc::new(AtomicU64::new(0));
        let c = Arc::clone(&calls);
        let action: Arc<dyn Fn(u64, u64) + Send + Sync> = Arc::new(move |_, _| {
            c.fetch_add(1, Ordering::Relaxed);
        });
        multi.arm_action(0x0, 0x4000, &action);
        assert!(multi.handles().iter().all(|h| h.has_pre_action()));

        // Consuming one page's action leaves the others armed; re-arming the
        // range restores just that one.
        assert!(tracking.virtual_memory_event(0x1000, 4, false, false, None, false));
        assert!(!multi.handles()[1].has_pre_action());
        multi.arm_action(0x0, 0x4000, &action);
        assert!(multi.handles().iter().all(|h| h.has_pre_action()));
        assert_eq!(calls.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn arm_action_spans_protects_all_spans_in_one_batch() {
        let (tracking, log) = make_recording_tracking();
        let multi =
            tracking.begin_granular_tracking(0x0, 0x40000, None, 0x1000, 0, RegionFlags::NONE);
        multi.query_modified(&|_, _| {});
        let action: Arc<dyn Fn(u64, u64) + Send + Sync> = Arc::new(|_, _| {});
        let guest_calls = || {
            let calls: Vec<_> = log.lock().drain(..).filter(|call| call.3).collect();
            calls
        };

        // Three spans share or adjoin pages 1 to 3, and one is far away.
        log.lock().clear();
        multi.arm_action_spans(
            &[
                (0x1010, 0x40),
                (0x1080, 0x1000),
                (0x3000, 0x1000),
                (0x30FF0, 0x20),
            ],
            &action,
        );
        assert_eq!(
            guest_calls(),
            vec![
                (0x1000, 0x3000, MemoryPermission::NONE, true),
                (0x30000, 0x2000, MemoryPermission::NONE, true),
            ]
        );
        for (page, handle) in multi.handles().iter().enumerate() {
            let armed = matches!(page, 1..=3 | 0x30 | 0x31);
            assert_eq!(handle.has_pre_action(), armed, "page {page:#x}");
        }

        // Pages that are armed already take no part in the next batch.
        multi.arm_action_spans(&[(0x1000, 0x10), (0x3000, 0x2000)], &action);
        assert_eq!(
            guest_calls(),
            vec![(0x4000, 0x1000, MemoryPermission::NONE, true)]
        );
        multi.arm_action_spans(&[(0x1000, 0x4000), (0x30000, 0x10)], &action);
        multi.arm_action_spans(&[], &action);
        assert!(log.lock().is_empty());
    }

    #[test]
    fn arm_action_spans_batched_coalesces_across_multiple_handles() {
        let (tracking, log) = make_recording_tracking();
        let multi_a =
            tracking.begin_granular_tracking(0x0, 0x4000, None, 0x1000, 0, RegionFlags::NONE);
        let multi_b =
            tracking.begin_granular_tracking(0x4000, 0x4000, None, 0x1000, 1, RegionFlags::NONE);
        multi_a.query_modified(&|_, _| {});
        multi_b.query_modified(&|_, _| {});
        let action: Arc<dyn Fn(u64, u64) + Send + Sync> = Arc::new(|_, _| {});

        log.lock().clear();
        {
            let mut batch = ReprotectBatch::new();
            multi_a.arm_action_spans_batched(&[(0x2000, 0x2000)], &action, &mut batch);
            multi_b.arm_action_spans_batched(&[(0x4000, 0x2000)], &action, &mut batch);
            assert!(log.lock().is_empty(), "must defer OS reprotect until flush");
        }
        let guest_calls: Vec<_> = log.lock().drain(..).filter(|call| call.3).collect();
        assert_eq!(
            guest_calls,
            vec![(0x2000, 0x4000, MemoryPermission::NONE, true)]
        );
        assert!(multi_a.handles()[2].has_pre_action());
        assert!(multi_a.handles()[3].has_pre_action());
        assert!(multi_b.handles()[0].has_pre_action());
        assert!(multi_b.handles()[1].has_pre_action());
    }

    #[test]
    fn exact_queries_leave_the_pages_after_the_range_alone() {
        let (tracking, log) = make_recording_tracking();
        let multi =
            tracking.begin_granular_tracking(0x0, 0x8000, None, 0x1000, 0, RegionFlags::NONE);
        multi.set_read_ahead(15);
        assert_eq!(query_runs(&multi, 0x0, 0x8000, 1), vec![(0x0, 0x8000)]);
        write_pages(&tracking, 1..8);

        log.lock().clear();
        let query_exact = |address, size| {
            let runs = Mutex::new(Vec::new());
            multi.query_modified_seq_with_volatility_exact(
                address,
                size,
                &|a, s, _| runs.lock().push((a, s)),
                2,
            );
            runs.into_inner()
        };
        // Both for a single page and for several.
        assert_eq!(query_exact(0x1000, 0x40), vec![(0x1000, 0x1000)]);
        assert_eq!(query_exact(0x2000, 0x1040), vec![(0x2000, 0x2000)]);
        assert!((4..8).all(|page| multi.handles()[page].dirty()));
        let guest_calls: Vec<_> = log.lock().iter().copied().filter(|call| call.3).collect();
        assert_eq!(
            guest_calls,
            vec![
                (0x1000, 0x1000, MemoryPermission::READ, true),
                (0x2000, 0x2000, MemoryPermission::READ, true),
            ]
        );

        // Other queries still read ahead.
        assert_eq!(query_runs(&multi, 0x4000, 0x40, 2), vec![(0x4000, 0x4000)]);
    }

    #[test]
    fn volatile_promotion_latches_dirty_and_rw_immediately() {
        struct PermMem(Arc<Mutex<MemoryPermission>>);
        impl TrackableMemory for PermMem {
            fn is_range_mapped(&self, _va: u64, _size: u64) -> bool {
                true
            }
            fn tracking_reprotect(
                &self,
                _va: u64,
                _size: u64,
                perm: MemoryPermission,
                _guest: bool,
            ) {
                *self.0.lock() = perm;
            }
        }

        let last_perm = Arc::new(Mutex::new(MemoryPermission::INVALID));

        let tracking = MemoryTracking::new(Box::new(PermMem(Arc::clone(&last_perm))), 4096, false);
        let multi =
            tracking.begin_granular_tracking(0x20000, 0x2000, None, 0x1000, 0, RegionFlags::NONE);

        // Drive page 0 through 3 consecutive dirty/consume cycles (initial
        // born-dirty consume + 2 consecutive dirty GPU sequence ticks).
        let h0 = &multi.handles()[0];
        multi.query_modified_seq(0x20000, 0x2000, &|_, _| {}, 1);
        assert!(
            !h0.is_volatile(),
            "born-dirty initial consume alone must not promote to volatile"
        );

        assert!(tracking.virtual_memory_event(0x20000, 4, true, false, None, false));
        multi.query_modified_seq(0x20000, 0x2000, &|_, _| {}, 2);
        assert!(
            !h0.is_volatile(),
            "single one-shot upload after creation must not promote to volatile"
        );

        assert!(tracking.virtual_memory_event(0x20000, 4, true, false, None, false));
        multi.query_modified_seq(0x20000, 0x2000, &|_, _| {}, 3);

        assert!(
            h0.is_volatile(),
            "page 0 must promote to volatile after 2 consecutive dirty sequence ticks"
        );
        assert!(
            h0.dirty(),
            "volatile page must immediately latch dirty=true"
        );
        assert_eq!(
            *last_perm.lock(),
            MemoryPermission::READ_WRITE,
            "volatile page must immediately remain READ_WRITE without an extra fault"
        );

        // Next multi-page query WITHOUT any write fault must still report page 0
        // as dirty+volatile (must not be skipped by clean-bitmap fast-exit).
        let seen_size = AtomicU64::new(0);
        let seen_volatile = AtomicBool::new(false);
        multi.query_modified_seq_with_volatility(
            0x20000,
            0x2000,
            &|_a, s, vol| {
                seen_size.fetch_add(s, Ordering::Relaxed);
                seen_volatile.store(vol, Ordering::Relaxed);
            },
            4,
        );
        assert_eq!(seen_size.load(Ordering::Relaxed), 0x1000);
        assert!(seen_volatile.load(Ordering::Relaxed));
    }

    /// Write `pages` (counted from the start of `multi`) in the sequences 1 to
    /// 3, each followed by a query of the whole handle, to make them volatile.
    fn make_volatile(
        tracking: &MemoryTracking,
        multi: &MultiRegionHandle,
        pages: std::ops::Range<u64>,
    ) {
        let first = multi.address / 0x1000;
        for sequence in 1..=3 {
            write_pages(tracking, first + pages.start..first + pages.end);
            multi.query_modified_seq(multi.address, multi.size, &|_, _| {}, sequence);
        }
        for (page, handle) in (0..).zip(multi.handles()) {
            assert_eq!(handle.is_volatile(), pages.contains(&page), "page {page}");
        }
    }

    #[test]
    fn demoted_pages_leave_the_dirty_bitmap_and_trap_their_next_write() {
        let (tracking, log) = make_recording_tracking();
        let multi =
            tracking.begin_granular_tracking(0x10000, 0x8000, None, 0x1000, 0, RegionFlags::NONE);
        make_volatile(&tracking, &multi, 0..8);
        assert!(multi.has_pending_sync_for_seq(4));

        // One contiguous run takes one host and one guest call.
        log.lock().clear();
        let pages: Vec<usize> = (0..8).collect();
        assert_eq!(multi.demote_volatile_pages(&pages), pages);
        assert_eq!(
            log.lock().as_slice(),
            &[
                (0x10000, 0x8000, MemoryPermission::READ, false),
                (0x10000, 0x8000, MemoryPermission::READ, true),
            ]
        );
        assert_eq!(multi.dirty_bitmap.read_word(0), 0);
        assert!(!multi.handles().iter().any(|h| h.is_volatile()));
        assert!(!multi.has_pending_sync_for_seq(4));
        assert_eq!(query_runs(&multi, 0x10000, 0x8000, 4), [(0, 0); 0]);

        // The next write faults, and is reported once.
        write_pages(&tracking, 0x12..0x13);
        assert!(multi.has_pending_sync_for_seq(5));
        assert_eq!(
            query_runs(&multi, 0x10000, 0x8000, 5),
            vec![(0x12000, 0x1000)]
        );
        assert!(!multi.has_pending_sync_for_seq(6));
        assert_eq!(query_runs(&multi, 0x10000, 0x8000, 6), [(0, 0); 0]);
    }

    #[test]
    fn demoted_pages_become_volatile_again_when_written_frequently() {
        let tracking = make_tracking();
        let multi =
            tracking.begin_granular_tracking(0x0, 0x2000, None, 0x1000, 0, RegionFlags::NONE);
        make_volatile(&tracking, &multi, 0..2);
        assert_eq!(multi.demote_volatile_pages(&[0]), vec![0]);
        assert!(multi.handles()[1].is_volatile(), "other pages are kept");

        // The first write follows a long quiet period, so it doesn't count.
        multi.query_modified_seq(0x0, 0x2000, &|_, _| {}, 4);
        for sequence in 5..=8 {
            assert!(!multi.handles()[0].is_volatile());
            write_pages(&tracking, 0..1);
            multi.query_modified_seq(0x0, 0x2000, &|_, _| {}, sequence);
        }
        assert!(multi.handles()[0].is_volatile());
    }

    #[test]
    fn demotions_that_did_not_pay_off_are_undone_by_the_second_write() {
        let (tracking, log) = make_recording_tracking();
        let multi =
            tracking.begin_granular_tracking(0x0, 0x2000, None, 0x1000, 0, RegionFlags::NONE);
        make_volatile(&tracking, &multi, 0..2);
        multi.handles()[1].expect_frequent_writes();
        assert!(multi.handles()[1].is_volatile(), "nothing to expect");
        assert_eq!(multi.demote_volatile_pages(&[0, 1]), vec![0, 1]);

        // As opposed to three or four more.
        write_pages(&tracking, 0..2);
        assert_eq!(query_runs(&multi, 0x0, 0x2000, 4), vec![(0x0, 0x2000)]);
        multi.handles()[0].expect_frequent_writes();
        write_pages(&tracking, 0..2);
        log.lock().clear();
        assert_eq!(query_runs(&multi, 0x0, 0x2000, 5), vec![(0x0, 0x2000)]);
        assert!(multi.handles()[0].is_volatile());
        assert!(!multi.handles()[1].is_volatile());
        assert_eq!(
            guest_calls(&log),
            [(0x1000, 0x1000, MemoryPermission::READ)]
        );

        // It does not count if there are many checks until then.
        assert_eq!(multi.demote_volatile_pages(&[0]), vec![0]);
        write_pages(&tracking, 0..1);
        multi.query_modified_seq(0x0, 0x2000, &|_, _| {}, 6);
        multi.handles()[0].expect_frequent_writes();
        for sequence in 7..7 + CHECK_COUNT_FOR_INFREQUENT {
            multi.query_modified_seq(0x0, 0x2000, &|_, _| {}, sequence);
        }
        write_pages(&tracking, 0..1);
        multi.query_modified_seq(0x0, 0x2000, &|_, _| {}, 100);
        assert!(!multi.handles()[0].is_volatile());
    }

    #[test]
    fn pages_become_volatile_without_another_reprotect() {
        let (tracking, log) = make_recording_tracking();
        let multi =
            tracking.begin_granular_tracking(0x0, 0x2000, None, 0x1000, 0, RegionFlags::NONE);
        for sequence in 1..=2 {
            write_pages(&tracking, 0..2);
            multi.query_modified_seq(0x0, 0x2000, &|_, _| {}, sequence);
        }
        // The last write has made the pages writable, and that is how they stay.
        write_pages(&tracking, 0..2);
        log.lock().clear();
        assert_eq!(query_runs(&multi, 0x0, 0x2000, 3), vec![(0x0, 0x2000)]);
        assert!(multi.handles().iter().all(|h| h.is_volatile()));
        assert_eq!(guest_calls(&log), []);
        assert_eq!(query_runs(&multi, 0x0, 0x2000, 4), vec![(0x0, 0x2000)]);
        assert_eq!(guest_calls(&log), []);
    }

    #[test]
    fn skipped_checks_tell_rare_writes_from_frequent_ones() {
        let infrequent = u32::try_from(CHECK_COUNT_FOR_INFREQUENT).unwrap();
        for (skipped, volatile_after) in
            [(0, Some(2)), (infrequent - 1, Some(2)), (infrequent, None)]
        {
            let tracking = make_tracking();
            let multi =
                tracking.begin_granular_tracking(0x0, 0x2000, None, 0x1000, 0, RegionFlags::NONE);
            multi.query_modified_seq(0x0, 0x2000, &|_, _| {}, 1);
            let mut sequence = 1;
            let mut write_and_query = |skipped| {
                sequence += 1;
                multi.note_skipped_clean_checks(skipped);
                write_pages(&tracking, 0..1);
                assert_eq!(
                    query_runs(&multi, 0x0, 0x2000, sequence),
                    vec![(0x0, 0x1000)]
                );
                multi.handles()[0].is_volatile()
            };
            let writes = (1..=8).find(|_| write_and_query(skipped));
            assert_eq!(writes, volatile_after, "{skipped}");
            if writes.is_none() {
                // The last write may be the first of many.
                assert_eq!((2..=8).find(|_| write_and_query(0)), Some(3));
            }
            assert!(!multi.handles()[1].is_volatile());
        }
    }

    #[test]
    fn skipped_checks_count_once_per_frame() {
        // Many checks are skipped each time, so only the frames can tell.
        let infrequent = u32::try_from(CHECK_FRAMES_FOR_INFREQUENT).unwrap();
        for (frames, volatile_after) in
            [(1, Some(2)), (infrequent - 1, Some(2)), (infrequent, None)]
        {
            let tracking = make_tracking();
            let multi =
                tracking.begin_granular_tracking(0x0, 0x2000, None, 0x1000, 0, RegionFlags::NONE);
            let mut frame = 1;
            multi.set_tracking_frame(frame);
            multi.query_modified_seq(0x0, 0x2000, &|_, _| {}, 1);
            let mut sequence = 1;
            let mut write_and_query = || {
                frame += frames;
                sequence += 1;
                multi.set_tracking_frame(frame);
                multi.note_skipped_clean_checks(1000);
                write_pages(&tracking, 0..1);
                multi.query_modified_seq(0x0, 0x2000, &|_, _| {}, sequence);
                multi.handles()[0].is_volatile()
            };
            let writes = (1..=8).find(|_| write_and_query());
            assert_eq!(writes, volatile_after, "{frames} frames");
            assert!(!multi.handles()[1].is_volatile());
        }
    }

    #[test]
    fn write_tracked_only_pages_report_every_write() {
        let (tracking, _log) = make_recording_tracking();
        let multi =
            tracking.begin_granular_tracking(0x0, 0x2000, None, 0x1000, 0, RegionFlags::NONE);
        multi.handles()[0].set_write_tracked_only(true);
        multi.query_modified_seq(0x0, 0x2000, &|_, _| {}, 1);
        for sequence in 2..=20 {
            write_pages(&tracking, 0..2);
            assert!(multi.handles().iter().all(|h| h.dirty()));
            multi.query_modified_seq(0x0, 0x2000, &|_, _| {}, sequence);
            assert!(!multi.handles()[0].is_volatile());
            assert!(!multi.handles()[0].dirty(), "protected again");
        }
        assert!(multi.handles()[1].is_volatile());

        // As soon as it is allowed again, it takes just one more write.
        multi.handles()[0].set_write_tracked_only(false);
        write_pages(&tracking, 0..1);
        multi.query_modified_seq(0x0, 0x2000, &|_, _| {}, 21);
        assert!(multi.handles()[0].is_volatile());
    }

    #[test]
    fn dirty_watcher_learns_of_every_way_to_become_dirty() {
        let (tracking, _log) = make_recording_tracking();
        let multi =
            tracking.begin_granular_tracking(0x0, 0x50000, None, 0x1000, 0, RegionFlags::NONE);
        let calls = Arc::new(AtomicU64::new(0));
        let counter = Arc::clone(&calls);
        multi.set_dirty_watcher(Arc::new(move || {
            counter.fetch_add(1, Ordering::Relaxed);
        }));
        let calls = || calls.load(Ordering::Relaxed);
        let mut sequence = 0;
        let mut query = || {
            sequence += 1;
            multi.query_modified_seq(0x0, 0x50000, &|_, _| {}, sequence);
        };

        assert!(!multi.watch_dirty(), "dirty from the start");
        query();
        assert!(multi.watch_dirty());
        assert_eq!(calls(), 0);

        // A fault, only the first of which matters.
        write_pages(&tracking, 0x42..0x44);
        assert_eq!(calls(), 1);
        assert!(!multi.watch_dirty(), "not checked yet");
        query();
        assert!(multi.watch_dirty());

        // Without a fault.
        multi.force_dirty(0x3000, 4);
        assert_eq!(calls(), 2);
        query();

        // Volatile pages have to be looked at for as long as they are.
        for _ in 0..3 {
            write_pages(&tracking, 0x42..0x43);
            query();
        }
        assert!(multi.handles()[0x42].is_volatile());
        assert!(!multi.watch_dirty());
        assert_eq!(multi.demote_volatile_pages(&[0x42]), vec![0x42]);
        assert!(multi.watch_dirty());
        assert_eq!(calls(), 2);
        write_pages(&tracking, 0x42..0x43);
        assert_eq!(calls(), 3);
    }

    #[test]
    fn demotion_skips_tracked_unmapped_and_guarded_pages() {
        let (tracking, log) = make_recording_tracking();
        let multi =
            tracking.begin_granular_tracking(0x0, 0x5000, None, 0x1000, 0, RegionFlags::NONE);
        make_volatile(&tracking, &multi, 0..4);
        // Page 1 is unmapped, page 2 holds GPU data and page 4 is write-tracked.
        multi.handles()[1].signal_mapping_changed(false);
        multi.register_action(0x2000, 0x1000, Arc::new(|_, _| {}));

        log.lock().clear();
        // Index 9 is past the last handle.
        assert_eq!(multi.demote_volatile_pages(&[0, 1, 2, 3, 4, 9]), vec![0, 3]);
        let mut protected: Vec<_> = log.lock().iter().copied().filter(|c| c.3).collect();
        protected.sort_by_key(|c| c.0);
        assert_eq!(
            protected,
            vec![
                (0x0, 0x1000, MemoryPermission::READ, true),
                (0x3000, 0x1000, MemoryPermission::READ, true),
            ]
        );
        assert!(multi.handles()[2].has_pre_action());
        assert!(multi.handles()[2].dirty(), "not consumed");

        log.lock().clear();
        assert_eq!(multi.demote_volatile_pages(&[]), [0; 0]);
        assert_eq!(multi.demote_volatile_pages(&[0, 3]), [0; 0]);
        assert!(log.lock().is_empty());
    }

    #[test]
    fn volatile_reprotect_batch_and_queries_skip_tracking_lock() {
        use std::sync::Barrier;

        struct CountingMem(Arc<AtomicU64>);
        impl TrackableMemory for CountingMem {
            fn is_range_mapped(&self, _va: u64, _size: u64) -> bool {
                true
            }
            fn tracking_reprotect(
                &self,
                _va: u64,
                _size: u64,
                _perm: MemoryPermission,
                _guest: bool,
            ) {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }

        let reprotect_calls = Arc::new(AtomicU64::new(0));

        let tracking = Arc::new(MemoryTracking::new(
            Box::new(CountingMem(Arc::clone(&reprotect_calls))),
            4096,
            false,
        ));
        let multi =
            tracking.begin_granular_tracking(0x40000, 0x4000, None, 0x1000, 0, RegionFlags::NONE);

        // Promote all 4 pages to volatile (seq 1..=3).
        multi.query_modified_seq(0x40000, 0x4000, &|_, _| {}, 1);
        for seq in 2..=3 {
            for page in 0..4u64 {
                assert!(tracking.virtual_memory_event(
                    0x40000 + page * 0x1000,
                    4,
                    true,
                    false,
                    None,
                    false
                ));
            }
            multi.query_modified_seq(0x40000, 0x4000, &|_, _| {}, seq);
        }
        assert!(multi.handles().iter().all(|h| h.is_volatile()));
        let calls_before = reprotect_calls.load(Ordering::Relaxed);

        // Hold `tracking_lock` on a separate thread so any acquisition on the
        // main thread would immediately block.
        let locked = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let t_tr = Arc::clone(&tracking);
        let l_bg = Arc::clone(&locked);
        let r_bg = Arc::clone(&release);
        let holder = std::thread::spawn(move || {
            let _guard = t_tr.inner().tracking_lock.lock();
            l_bg.wait();
            r_bg.wait();
        });
        locked.wait();

        // 1. Multi-page `query_modified_seq_with_volatility` on all-volatile pages.
        let multi_runs = Mutex::new(Vec::new());
        multi.query_modified_seq_with_volatility(
            0x40000,
            0x4000,
            &|a, s, vol| multi_runs.lock().push((a, s, vol)),
            4,
        );
        assert_eq!(multi_runs.into_inner(), vec![(0x40000, 0x4000, true)]);

        // 2. Single-page `query_modified_seq_with_volatility` on an already-volatile page.
        let single_runs = Mutex::new(Vec::new());
        multi.query_modified_seq_with_volatility(
            0x41000,
            0x1000,
            &|a, s, vol| single_runs.lock().push((a, s, vol)),
            5,
        );
        assert_eq!(single_runs.into_inner(), vec![(0x41000, 0x1000, true)]);

        // 3. `query_modified_range` on all-volatile pages.
        let range_runs = Mutex::new(Vec::new());
        multi.query_modified_range(0x40000, 0x4000, &|a, s| range_runs.lock().push((a, s)));
        assert_eq!(range_runs.into_inner(), vec![(0x40000, 0x4000)]);

        // 4. Direct `reprotect_batch` on all-volatile handles.
        multi.reprotect_batch(&[(0, true), (1, true), (2, true), (3, true)], &[]);

        release.wait();
        holder.join().expect("lock holder thread");

        assert_eq!(
            reprotect_calls.load(Ordering::Relaxed),
            calls_before,
            "all-volatile paths must emit zero reprotect syscalls"
        );
    }

    #[test]
    fn query_modified_relaxed_clean_skip_and_dirty_detection() {
        let tracking = MemoryTracking::new(Box::new(MockMem), 0x1000, false);
        let multi =
            tracking.begin_granular_tracking(0x20000, 0x4000, None, 0x1000, 0, RegionFlags::NONE);

        assert!(multi.is_dirty_relaxed(), "new handle starts dirty");
        let runs = Mutex::new(Vec::new());
        multi.query_modified(&|addr, sz| runs.lock().push((addr, sz)));
        assert_eq!(runs.lock().len(), 1);
        assert!(
            !multi.is_dirty_relaxed(),
            "dirty flag clears after query_modified"
        );

        // Repeated clean queries short-circuit via relaxed load with zero callbacks.
        runs.lock().clear();
        for _ in 0..8 {
            multi.query_modified(&|addr, sz| runs.lock().push((addr, sz)));
        }
        assert!(runs.lock().is_empty());
        assert!(!multi.is_dirty_relaxed());

        // Forcing dirty flips relaxed flag back on and reports the modified page.
        multi.force_dirty(0x22000, 0x1000);
        assert!(multi.is_dirty_relaxed());
        multi.query_modified(&|addr, sz| runs.lock().push((addr, sz)));
        assert_eq!(*runs.lock(), vec![(0x22000, 0x1000)]);
        assert!(!multi.is_dirty_relaxed());
    }

    #[test]
    fn arm_action_spans_skips_already_armed_pages_and_tracks_all_disarms() {
        let (tracking, log) = make_recording_tracking();
        // Span 2 full 64-page bitmap words (128 pages = 512 KiB).
        let base = 0x10_0000_u64;
        let size = 128 * 0x1000_u64;
        let multi =
            tracking.begin_granular_tracking(base, size, None, 0x1000, 0, RegionFlags::NONE);
        let fires = Arc::new(AtomicU64::new(0));
        let fires_cb = Arc::clone(&fires);
        let action: Arc<dyn Fn(u64, u64) + Send + Sync> = Arc::new(move |_, _| {
            fires_cb.fetch_add(1, Ordering::Relaxed);
        });

        // 1. Initial arm over two spans (including overlapping span across word boundary)
        //    must protect each newly armed page once.
        log.lock().clear();
        multi.arm_action_spans(
            &[
                (base, 70 * 0x1000),
                (base + 60 * 0x1000, 20 * 0x1000),
                (base + 120 * 0x1000, 8 * 0x1000),
            ],
            &action,
        );
        assert_eq!(
            guest_calls(&log),
            vec![
                (base, 80 * 0x1000, MemoryPermission::NONE),
                (base + 120 * 0x1000, 8 * 0x1000, MemoryPermission::NONE),
            ]
        );

        // 2. Re-arming the exact same spans must emit ZERO tracking_reprotect syscalls.
        log.lock().clear();
        multi.arm_action_spans(
            &[(base, 80 * 0x1000), (base + 120 * 0x1000, 8 * 0x1000)],
            &action,
        );
        assert!(
            log.lock().is_empty(),
            "re-arming already-armed spans must emit zero mprotect calls"
        );

        // 3. Clearing an unarmed hole emits zero syscalls and never invokes `should_clear`.
        let clear_checks = AtomicU64::new(0);
        multi.clear_pre_actions_in_range(base + 80 * 0x1000, 40 * 0x1000, &|_, _| {
            clear_checks.fetch_add(1, Ordering::Relaxed);
            true
        });
        assert_eq!(clear_checks.load(Ordering::Relaxed), 0);
        assert!(log.lock().is_empty());

        // 4. Read faults on page 65 disarm ONLY page 65 (clearing its armed bit) and
        //    lift both its host and guest protection from NONE.
        assert!(tracking.virtual_memory_event(base + 65 * 0x1000, 4, false, false, None, false));
        assert!(tracking.virtual_memory_event(base + 65 * 0x1000, 4, false, false, None, true));
        assert_eq!(fires.load(Ordering::Relaxed), 1);

        // 5. Clean lift on page 122 disarms ONLY page 122 (clearing its armed bit).
        multi.clear_pre_actions_in_range(base + 122 * 0x1000, 0x1000, &|_, _| true);

        // 6. Re-arming the full 128-page range must ONLY reprotect the 2 disarmed pages + the
        //    previously unarmed 40-page hole (pages 80..120), never already-armed pages!
        log.lock().clear();
        multi.arm_action_spans(&[(base, size)], &action);
        let calls = log.lock().clone();
        let host_calls: Vec<(u64, u64, MemoryPermission)> = calls
            .iter()
            .filter(|c| !c.3)
            .map(|&(a, s, p, _)| (a, s, p))
            .collect();
        assert_eq!(
            host_calls,
            vec![
                (base + 65 * 0x1000, 0x1000, MemoryPermission::NONE),
                (base + 80 * 0x1000, 40 * 0x1000, MemoryPermission::NONE),
                (base + 122 * 0x1000, 0x1000, MemoryPermission::NONE),
            ]
        );
        assert!(multi.handles().iter().all(|h| h.has_pre_action()));

        // 7. Sibling handle on an already-NONE shared page skips redundant mprotect.
        let sibling = tracking.begin_tracking(base + 4 * 0x1000, 0x1000, 1, RegionFlags::NONE);
        log.lock().clear();
        sibling.arm_action(&action);
        assert!(
            log.lock().is_empty(),
            "arming a sibling handle on an already-NONE page must emit zero mprotect calls"
        );
    }

    #[test]
    fn inherited_pre_armed_handle_mirrors_armed_bitmap() {
        let (tracking, log) = make_recording_tracking();
        let base = 0x20_0000_u64;
        let existing = tracking.begin_tracking(base, 0x1000, 0, RegionFlags::NONE);
        let action: Arc<dyn Fn(u64, u64) + Send + Sync> = Arc::new(|_, _| {});
        existing.arm_action(&action);

        let multi = tracking.begin_granular_tracking(
            base,
            0x2000,
            Some(vec![existing]),
            0x1000,
            0,
            RegionFlags::NONE,
        );
        log.lock().clear();
        // Page 0 was already armed before inheritance; only page 1 should be protected now.
        multi.arm_action_spans(&[(base, 0x2000)], &action);
        assert_eq!(
            guest_calls(&log),
            vec![(base + 0x1000, 0x1000, MemoryPermission::NONE)]
        );
    }

    #[test]
    fn summary_bitmaps_match_full_scan_across_multiple_l2_words() {
        let tracking = make_tracking();
        // 4,200 pages = 66 words -> 2 L2 summary words (16.4 MiB).
        let page_count = 4200_u64;
        let size = page_count * 0x1000;
        let multi = tracking.begin_granular_tracking(0x0, size, None, 0x1000, 0, RegionFlags::NONE);
        assert_eq!(multi.dirty_bitmap.summary_word_count(), 2);
        assert_eq!(multi.clean_work_summary.summary_len(), 2);
        assert_eq!(multi.counting_summary.summary_len(), 2);

        // Initial whole-buffer deferred query consumes all 4,200 pages.
        let mut batch = ReprotectBatch::new();
        let runs = defer_runs(&multi, 1, &mut batch);
        drop(batch);
        assert_eq!(runs, vec![(0x0, size, false)]);
        assert!(!multi.has_pending_sync_for_seq(2));
        assert_eq!(multi.dirty_bitmap.summary_word(0), 0);
        assert_eq!(multi.dirty_bitmap.summary_word(1), 0);

        let settle_checks = u32::try_from(CHECK_COUNT_FOR_INFREQUENT).expect("positive") + 4;
        // Settle all counting checks via `note_skipped_clean_checks`, then a
        // whole-buffer clean query clears `clean_work_summary` completely.
        multi.note_skipped_clean_checks(settle_checks);
        assert_eq!(multi.counting_summary.read_word(0), 0);
        assert_eq!(multi.counting_summary.read_word(1), 0);
        assert_eq!(defer_runs(&multi, 2, &mut ReprotectBatch::new()), vec![]);
        assert_eq!(multi.clean_work_summary.read_word(0), 0);
        assert_eq!(multi.clean_work_summary.read_word(1), 0);

        // Re-dirty a single page in word 65 (summary word 1, bit 1) and one in word 0.
        let far_page = 65_u64 * 64 + 7;
        write_pages(&tracking, 3..4);
        write_pages(&tracking, far_page..far_page + 1);
        assert!(multi.has_pending_sync_for_seq(3));
        assert_ne!(multi.dirty_bitmap.summary_word(0) & 1, 0);
        assert_ne!(multi.dirty_bitmap.summary_word(1) & (1_u64 << 1), 0);

        let mut batch = ReprotectBatch::new();
        let runs = defer_runs(&multi, 3, &mut batch);
        drop(batch);
        assert_eq!(
            runs,
            vec![
                (3 * 0x1000, 0x1000, false),
                (far_page * 0x1000, 0x1000, false)
            ]
        );
        assert_eq!(multi.dirty_bitmap.summary_word(0), 0);
        assert_eq!(multi.dirty_bitmap.summary_word(1), 0);

        // Partial range query after whole query marks only its range and leaves
        // clean summary accurate once re-checked.
        write_pages(&tracking, far_page..far_page + 1);
        assert_eq!(
            query_runs(&multi, far_page * 0x1000, 0x1000, 4),
            vec![(far_page * 0x1000, 0x1000)]
        );
        assert_eq!(defer_runs(&multi, 4, &mut ReprotectBatch::new()), vec![]);
        multi.note_skipped_clean_checks(settle_checks);
        assert_eq!(multi.counting_summary.read_word(0), 0);
        assert_eq!(multi.counting_summary.read_word(1), 0);
        assert_eq!(defer_runs(&multi, 5, &mut ReprotectBatch::new()), vec![]);
        assert_eq!(multi.clean_work_summary.read_word(0), 0);
        assert_eq!(multi.clean_work_summary.read_word(1), 0);
    }

    #[test]
    fn demote_volatile_pages_deferred_coalesces_across_adjacent_handles() {
        let (tracking, log) = make_recording_tracking();
        let a =
            tracking.begin_granular_tracking(0x10000, 0x4000, None, 0x1000, 0, RegionFlags::NONE);
        let b =
            tracking.begin_granular_tracking(0x14000, 0x4000, None, 0x1000, 0, RegionFlags::NONE);
        make_volatile(&tracking, &a, 0..4);
        make_volatile(&tracking, &b, 0..4);

        log.lock().clear();
        let mut batch = ReprotectBatch::new();
        let demoted_a = a.demote_volatile_pages_deferred(&[0, 1, 2, 3], &mut batch);
        let demoted_b = b.demote_volatile_pages_deferred(&[0, 1, 2, 3], &mut batch);
        assert_eq!(demoted_a, vec![0, 1, 2, 3]);
        assert_eq!(demoted_b, vec![0, 1, 2, 3]);
        // Nothing applied until batch flushes.
        assert!(log.lock().is_empty());
        drop(batch);

        // Both adjacent 16 KiB buffers coalesced into ONE 32 KiB host + ONE 32 KiB guest call!
        assert_eq!(
            log.lock().as_slice(),
            &[
                (0x10000, 0x8000, MemoryPermission::READ, false),
                (0x10000, 0x8000, MemoryPermission::READ, true),
            ]
        );
        assert!(!a.handles().iter().any(|h| h.is_volatile()));
        assert!(!b.handles().iter().any(|h| h.is_volatile()));
    }

    #[test]
    fn is_range_armed_fast_tracks_armed_disarmed_and_clamped_ranges() {
        let tracking = make_tracking();
        let base = 0x40_0000_u64;
        // 130 pages spans 3 `armed_words` (`0..64`, `64..128`, `128..130`).
        let size = 130 * 0x1000;
        let multi =
            tracking.begin_granular_tracking(base, size, None, 0x1000, 0, RegionFlags::NONE);
        let action: Arc<dyn Fn(u64, u64) + Send + Sync> = Arc::new(|_, _| {});

        assert!(multi.is_range_armed_fast(base, 0));
        assert!(!multi.is_range_armed_fast(base, 0x1000));
        assert!(!multi.is_range_armed_fast(base, size));

        // Arm pages 60..70 (crosses word 0 -> word 1 boundary) and pages 127..130 (word 1 -> word 2).
        multi.arm_action_spans(
            &[
                (base + 60 * 0x1000, 10 * 0x1000),
                (base + 127 * 0x1000, 3 * 0x1000),
            ],
            &action,
        );
        assert!(multi.is_range_armed_fast(base + 60 * 0x1000, 10 * 0x1000));
        assert!(multi.is_range_armed_fast(base + 63 * 0x1000 + 0x200, 0x1400));
        assert!(!multi.is_range_armed_fast(base + 59 * 0x1000, 2 * 0x1000));
        assert!(!multi.is_range_armed_fast(base + 69 * 0x1000, 2 * 0x1000));
        // Clamped past end of buffer still returns true when covered pages are armed.
        assert!(multi.is_range_armed_fast(base + 127 * 0x1000, 8 * 0x1000));

        // Cleanly disarming page 64 flips the cross-word query to false while neighbors stay armed.
        multi.clear_pre_actions_in_range(base + 64 * 0x1000, 0x1000, &|_, _| true);
        assert!(!multi.is_range_armed_fast(base + 60 * 0x1000, 10 * 0x1000));
        assert!(multi.is_range_armed_fast(base + 60 * 0x1000, 4 * 0x1000));
        assert!(multi.is_range_armed_fast(base + 65 * 0x1000, 5 * 0x1000));
    }

    #[test]
    fn defer_modified_seq_with_volatility_exact_batches_without_read_ahead() {
        let (tracking, log) = make_recording_tracking();
        let multi =
            tracking.begin_granular_tracking(0x10000, 0x8000, None, 0x1000, 0, RegionFlags::NONE);
        multi.set_read_ahead(15);
        // Clear initial dirty flags.
        multi.query_modified_seq(0x10000, 0x8000, &|_, _| {}, 1);

        // Dirty pages 0, 1, 2 (page 2 must NOT be consumed by read-ahead when
        // querying only pages 0 and 1 via exact deferred batch).
        write_pages(&tracking, 0x10..0x13);
        log.lock().clear();
        let reported = Mutex::new(Vec::new());
        let mut batch = ReprotectBatch::new();
        multi.defer_modified_seq_with_volatility_exact(
            0x10000,
            0x1000,
            &|a, s, v| reported.lock().push((a, s, v)),
            2,
            &mut batch,
        );
        multi.defer_modified_seq_with_volatility_exact(
            0x11000,
            0x1000,
            &|a, s, v| reported.lock().push((a, s, v)),
            2,
            &mut batch,
        );
        drop(batch);

        assert_eq!(
            reported.into_inner(),
            vec![(0x10000, 0x1000, false), (0x11000, 0x1000, false)]
        );
        // Pages 0 and 1 coalesced into ONE 8 KiB guest reprotect (`write_pages`
        // only lifts guest protection, so host stays READ), and page 2 remained
        // dirty (zero read-ahead!).
        assert_eq!(
            log.lock().as_slice(),
            &[(0x10000, 0x2000, MemoryPermission::READ, true)]
        );
        assert!(multi.handles()[2].dirty());
    }

    #[test]
    fn volatile_words_mirror_tracks_promote_demote_and_cross_word_runs() {
        let tracking = make_tracking();
        let base = 0x80_0000_u64;
        // 132 pages crosses word 0 (0..64), word 1 (64..128), and word 2 (128..132).
        let page_count = 132_usize;
        let size = page_count as u64 * 0x1000;
        let multi =
            tracking.begin_granular_tracking(base, size, None, 0x1000, 0, RegionFlags::NONE);
        assert!(multi.uniform_page_bounds);
        // Clear initial dirty flags so only promoted pages stay dirty.
        multi.query_modified_seq(base, size, &|_, _| {}, 1);
        assert!(multi.is_range_volatile_only_fast(base, size));

        // Promote pages 0..3, 60..70 (crosses word 0 -> word 1), and 126..132
        // (crosses word 1 -> word 2) to exercise word boundaries, multiple runs
        // in one word, and mixed volatile/non-volatile words.
        let base_page = base / 0x1000;
        let promoted: Vec<usize> = (0..3).chain(60..70).chain(126..132).collect();
        for seq in 2..=3 {
            for &p in &promoted {
                let page_idx = base_page + p as u64;
                write_pages(&tracking, page_idx..page_idx + 1);
            }
            multi.query_modified_seq(base, size, &|_, _| {}, seq);
        }

        // Exact parity between `volatile_words` and `handles[i].is_volatile()`.
        for i in 0..page_count {
            let bit = (multi.volatile_words[i >> 6].load(Ordering::Acquire) >> (i & 63)) & 1;
            let expected = promoted.contains(&i);
            assert_eq!(bit != 0, expected, "volatile_words mismatch at page {i}");
            assert_eq!(multi.handles()[i].is_volatile(), expected);
        }
        assert!(multi.is_range_volatile_only_fast(base, size));

        // Whole-buffer deferred query must coalesce cross-word volatile runs via
        // the bit-twiddling fast path (pages 0..3, 60..70, 126..132).
        let runs = Mutex::new(Vec::new());
        let mut batch = ReprotectBatch::new();
        multi.defer_modified_seq_with_volatility(
            base,
            size,
            &|a, s, v| runs.lock().push((a, s, v)),
            4,
            &mut batch,
        );
        drop(batch);
        assert_eq!(
            runs.into_inner(),
            vec![
                (base, 3 * 0x1000, true),
                (base + 60 * 0x1000, 10 * 0x1000, true),
                (base + 126 * 0x1000, 6 * 0x1000, true),
            ]
        );

        // Dirtying one non-volatile page adjacent to a volatile run (page 59)
        // must flip `is_range_volatile_only_fast` to false and split the
        // non-volatile/volatile boundary accurately in `query_modified_seq`.
        write_pages(&tracking, base_page + 59..base_page + 60);
        assert!(!multi.is_range_volatile_only_fast(base + 59 * 0x1000, 4 * 0x1000));
        assert!(multi.is_range_volatile_only_fast(base + 60 * 0x1000, 10 * 0x1000));
        let mixed_runs = Mutex::new(Vec::new());
        multi.query_modified_seq_with_volatility(
            base + 58 * 0x1000,
            14 * 0x1000,
            &|a, s, v| mixed_runs.lock().push((a, s, v)),
            5,
        );
        assert_eq!(
            mixed_runs.into_inner(),
            vec![
                (base + 59 * 0x1000, 0x1000, false),
                (base + 60 * 0x1000, 10 * 0x1000, true),
            ]
        );

        // Demoting pages 64..66 must clear `volatile_words` bits and split the
        // cross-word run into 60..64 and 66..70.
        assert_eq!(multi.demote_volatile_pages(&[64, 65]), vec![64, 65]);
        assert_eq!(
            (multi.volatile_words[1].load(Ordering::Acquire) & 0b11),
            0,
            "demoted pages 64..66 must be cleared from volatile_words"
        );
        let after_demote = Mutex::new(Vec::new());
        multi.query_modified_seq_with_volatility(
            base + 60 * 0x1000,
            10 * 0x1000,
            &|a, s, v| after_demote.lock().push((a, s, v)),
            6,
        );
        assert_eq!(
            after_demote.into_inner(),
            vec![
                (base + 60 * 0x1000, 4 * 0x1000, true),
                (base + 66 * 0x1000, 4 * 0x1000, true),
            ]
        );
    }

    #[test]
    fn whole_bda_search_elides_sequence_bitmap_and_preserves_partial_and_force_dirty_semantics() {
        let tracking = make_tracking();
        let base = 0x100_0000_u64;
        let size = 128_u64 * 0x1000;
        let multi =
            tracking.begin_granular_tracking(base, size, None, 0x1000, 0, RegionFlags::NONE);
        let base_page = base / 0x1000;

        let run_whole = |seq: i32| {
            let runs = Mutex::new(Vec::new());
            let mut batch = ReprotectBatch::new();
            multi.defer_modified_seq_with_volatility(
                base,
                size,
                &|a, s, v| runs.lock().push((a, s, v)),
                seq,
                &mut batch,
            );
            drop(batch);
            runs.into_inner()
        };
        let run_partial = |page: u64, seq: i32| {
            let runs = Mutex::new(Vec::new());
            multi.query_modified_seq_with_volatility(
                base + page * 0x1000,
                0x1000,
                &|a, s, v| runs.lock().push((a, s, v)),
                seq,
            );
            runs.into_inner()
        };
        let assert_zero_rmw_whole = |seq: i32| {
            let st = multi.seq.lock();
            assert_eq!(st.touched_words, [] as [usize; 0]);
            assert!(!st.touched_overflow);
            assert!(st.whole_checked);
            assert_eq!(st.unchecked_handles, 0);
            drop(st);
            for word in &multi.checked_words {
                assert_eq!(word.load(Ordering::Acquire), 0);
            }
            assert_eq!(multi.all_checked_seq.load(Ordering::Acquire), seq);
            assert!(multi.is_clean_for_seq(base, size, seq));
        };

        // 1. Consecutive `whole == true` searches elide `sequence_bitmap` and
        // `checked_words` writes completely (even on dirty words) while setting
        // `whole_checked` + `all_checked_seq`.
        assert_eq!(run_whole(1), vec![(base, size, false)]);
        assert_zero_rmw_whole(1);
        write_pages(&tracking, base_page + 2..base_page + 3);
        write_pages(&tracking, base_page + 70..base_page + 71);
        assert_eq!(
            run_whole(2),
            vec![
                (base + 2 * 0x1000, 0x1000, false),
                (base + 70 * 0x1000, 0x1000, false),
            ]
        );
        assert_zero_rmw_whole(2);
        assert!(multi.is_clean_for_seq(base + 2 * 0x1000, 0x1000, 2));

        // 2. `whole == true` -> `force_dirty` on 1 page clears `all_checked_seq`,
        // lazily materializes `sequence_bitmap`/`checked_words` for untouched
        // pages, and clears ONLY the forced page's checked bit.
        multi.force_dirty(base + 75 * 0x1000, 0x1000);
        assert_eq!(multi.all_checked_seq.load(Ordering::Acquire), i32::MIN);
        assert!(!multi.is_clean_for_seq(base + 75 * 0x1000, 0x1000, 2));
        assert!(multi.is_clean_for_seq(base + 2 * 0x1000, 0x1000, 2));
        assert!(multi.is_clean_for_seq(base + 70 * 0x1000, 0x1000, 2));
        assert_eq!(run_partial(2, 2), [] as [(u64, u64, bool); 0]);
        assert_eq!(run_partial(70, 2), [] as [(u64, u64, bool); 0]);
        assert_eq!(
            run_partial(75, 2),
            vec![(base + 75 * 0x1000, 0x1000, false)]
        );

        // 3. Partial query -> `whole == true` at the SAME seq must NOT
        // double-report the already-checked page, and MUST report page 80.
        write_pages(&tracking, base_page + 10..base_page + 11);
        write_pages(&tracking, base_page + 80..base_page + 81);
        assert_eq!(
            run_partial(10, 3),
            vec![(base + 10 * 0x1000, 0x1000, false)]
        );
        assert_eq!(run_whole(3), vec![(base + 80 * 0x1000, 0x1000, false)]);
        assert_eq!(multi.all_checked_seq.load(Ordering::Acquire), 3);

        // 4. Rollover to seq 4 clears touched words from Step 3 and runs pure
        // `whole == true` leaving `touched_words` empty and `checked_words == 0`.
        write_pages(&tracking, base_page + 90..base_page + 91);
        assert_eq!(run_whole(4), vec![(base + 90 * 0x1000, 0x1000, false)]);
        assert_zero_rmw_whole(4);
    }

    #[test]
    fn whole_query_zero_rmw_volatile_partial_dedup_and_force_dirty() {
        let tracking = make_tracking();
        let base = 0x200_0000_u64;
        let size = 128_u64 * 0x1000;
        let multi =
            tracking.begin_granular_tracking(base, size, None, 0x1000, 0, RegionFlags::NONE);
        let base_page = base / 0x1000;
        let run_whole = |seq: i32| {
            let runs = Mutex::new(Vec::new());
            let mut batch = ReprotectBatch::new();
            multi.defer_modified_seq_with_volatility(
                base,
                size,
                &|a, s, v| runs.lock().push((a, s, v)),
                seq,
                &mut batch,
            );
            drop(batch);
            runs.into_inner()
        };
        let run_partial = |page: u64, seq: i32| {
            let runs = Mutex::new(Vec::new());
            multi.query_modified_seq_with_volatility(
                base + page * 0x1000,
                0x1000,
                &|a, s, v| runs.lock().push((a, s, v)),
                seq,
            );
            runs.into_inner()
        };
        let assert_clean_whole = || {
            let st = multi.seq.lock();
            assert!(st.touched_words.is_empty() && !st.touched_overflow && st.whole_checked);
            assert_eq!(st.unchecked_handles, 0);
            drop(st);
            assert!(
                multi
                    .checked_words
                    .iter()
                    .all(|w| w.load(Ordering::Acquire) == 0)
            );
        };

        // Initial clean sweep, then promote pages 3, 4 (word 0) and 70 (word 1) to volatile.
        let _ = run_whole(1);
        for seq in 2..=6 {
            write_pages(&tracking, base_page + 3..base_page + 5);
            write_pages(&tracking, base_page + 70..base_page + 71);
            let _ = run_whole(seq);
        }
        assert!(multi.handles[3].is_volatile() && multi.handles[4].is_volatile());
        assert!(multi.handles[70].is_volatile());

        // (a) Consecutive whole queries with volatile pages leave touched_words empty &
        // checked_words zero while reporting exact coalesced runs per seq (and [] on repeat).
        let expected_vol = vec![
            (base + 3 * 0x1000, 2 * 0x1000, true),
            (base + 70 * 0x1000, 0x1000, true),
        ];
        for seq in 10..=12 {
            assert_eq!(run_whole(seq), expected_vol);
            assert_clean_whole();
            assert_eq!(run_whole(seq), [] as [(u64, u64, bool); 0]);
        }

        // (b) Partial query on volatile page 3 followed by whole query at the SAME seq
        // deduplicates page 3 and reports only pages 4 and 70.
        assert_eq!(run_partial(3, 13), vec![(base + 3 * 0x1000, 0x1000, true)]);
        assert_eq!(
            run_whole(13),
            vec![
                (base + 4 * 0x1000, 0x1000, true),
                (base + 70 * 0x1000, 0x1000, true),
            ]
        );
        assert_eq!(multi.all_checked_seq.load(Ordering::Acquire), 13);

        // (c) Whole query -> force_dirty(80) keeps volatile pages 3/4/70 checked in seq 14,
        // reports only page 80, and observes a new tracked write on page 90 in seq 15.
        assert_eq!(run_whole(14), expected_vol);
        multi.force_dirty(base + 80 * 0x1000, 0x1000);
        assert_eq!(multi.all_checked_seq.load(Ordering::Acquire), i32::MIN);
        assert!(multi.is_clean_for_seq(base + 3 * 0x1000, 2 * 0x1000, 14));
        assert!(multi.is_clean_for_seq(base + 70 * 0x1000, 0x1000, 14));
        assert!(!multi.is_clean_for_seq(base + 80 * 0x1000, 0x1000, 14));
        assert_eq!(run_whole(14), vec![(base + 80 * 0x1000, 0x1000, false)]);
        assert_eq!(multi.all_checked_seq.load(Ordering::Acquire), 14);

        write_pages(&tracking, base_page + 90..base_page + 91);
        assert_eq!(
            run_whole(15),
            vec![
                (base + 3 * 0x1000, 2 * 0x1000, true),
                (base + 70 * 0x1000, 0x1000, true),
                (base + 90 * 0x1000, 0x1000, false),
            ]
        );
        assert_clean_whole();
    }

    #[test]
    fn extend_clean_arm_ahead_bounds_scans_words_respects_blockers_and_unmapped() {
        let tracking = make_tracking();
        let base = 0x400_0000_u64;
        let pages = 140usize;
        let size = pages as u64 * 0x1000;
        let multi =
            tracking.begin_granular_tracking(base, size, None, 0x1000, 0, RegionFlags::NONE);
        let base_page = base / 0x1000;
        // Consume initial born-dirty state across all 140 pages (spans 3 bitmap words).
        multi.query_modified(&|_, _| {});

        // Dirty blockers at page 58 (word 0) and page 132 (word 2); armed
        // islands at pages 59, 60 (outer backward margin next to blocker 58)
        // and pages 72..74 (interior forward island) + 131 (outer forward margin).
        write_pages(&tracking, base_page + 58..base_page + 59);
        write_pages(&tracking, base_page + 132..base_page + 133);
        let action: Arc<dyn Fn(u64, u64) + Send + Sync> = Arc::new(|_, _| {});
        multi.arm_action_spans(
            &[
                (base + 59 * 0x1000, 2 * 0x1000),
                (base + 72 * 0x1000, 2 * 0x1000),
                (base + 131 * 0x1000, 0x1000),
            ],
            &action,
        );

        // Span `[66, 68)` in word 1 extends backward across word boundary to 61
        // (stopping before blocker 58 and trimming already-armed 59..61) and
        // forward across armed island 72..74 into word 2 up to 131 (stopping
        // before blocker 132 and trimming already-armed 131).
        assert_eq!(
            multi.extend_clean_arm_ahead_bounds(66, 68, 0, pages),
            Some((61, 131))
        );

        // Inheriting mapped child handles into a merged `MultiRegionHandle`
        // must rebind `parent_any_unmapped` cleanly without poisoning
        // `any_unmapped = true` (preserving O(pages/64) bitmap scanning).
        let inherited_base = 0x500_0000_u64;
        let inherited_pages = 80usize;
        let inherited_size = inherited_pages as u64 * 0x1000;
        let existing = tracking.begin_tracking(inherited_base, 0x1000, 0, RegionFlags::NONE);
        assert!(existing.set_parent_any_unmapped(Arc::new(AtomicBool::new(false))));
        let merged = tracking.begin_granular_tracking(
            inherited_base,
            inherited_size,
            Some(vec![existing]),
            0x1000,
            0,
            RegionFlags::NONE,
        );
        merged.query_modified(&|_, _| {});
        assert_eq!(
            merged.extend_clean_arm_ahead_bounds(10, 12, 0, inherited_pages),
            Some((0, inherited_pages)),
            "inherited mapped handles must not poison any_unmapped"
        );
        merged.handles[0].signal_mapping_changed(false);
        assert_eq!(
            merged.extend_clean_arm_ahead_bounds(10, 12, 0, inherited_pages),
            None,
            "unmapping a rebound inherited handle must flip new parent's any_unmapped"
        );

        // Unmapping any child handle flips `any_unmapped` so bitmap scan falls
        // back conservatively (`None`).
        multi.handles[10].signal_mapping_changed(false);
        assert_eq!(multi.extend_clean_arm_ahead_bounds(66, 68, 0, pages), None);
    }

    #[test]
    fn clear_pre_actions_in_spans_batches_multiple_spans_and_skips_stale() {
        let (tracking, log) = make_recording_tracking();
        let base = 0x10_0000_u64;
        let multi =
            tracking.begin_granular_tracking(base, 0x8000, None, 0x1000, 0, RegionFlags::NONE);
        multi.query_modified(&|_, _| {});

        let action: Arc<dyn Fn(u64, u64) + Send + Sync> = Arc::new(|_, _| {});
        multi.arm_action_spans(&[(base, 0x8000)], &action);
        log.lock().clear();

        // Lift two adjacent spans `[0..3)` and `[3..6)` plus disjoint `[7..8)`
        // in ONE batched call, skipping stale page 4 (`base + 0x4000`).
        multi.clear_pre_actions_in_spans(
            &[
                (base, 0x3000),
                (base + 0x3000, 0x3000),
                (base + 0x7000, 0x1000),
            ],
            &|addr, _| addr != base + 0x4000,
        );

        // Pages 0..4 coalesce across the first two spans into ONE guest `READ`
        // call, page 4 stays armed (`NONE`), page 5 lifts (`READ`), page 6
        // stays armed (`NONE`), and page 7 lifts (`READ`).
        assert_eq!(
            guest_calls(&log),
            [
                (base, 0x4000, MemoryPermission::READ),
                (base + 0x5000, 0x1000, MemoryPermission::READ),
                (base + 0x7000, 0x1000, MemoryPermission::READ),
            ]
        );
        assert!(!multi.handles()[0].has_pre_action());
        assert!(!multi.handles()[3].has_pre_action());
        assert!(multi.handles()[4].has_pre_action());
        assert!(!multi.handles()[5].has_pre_action());
        assert!(multi.handles()[6].has_pre_action());
        assert!(!multi.handles()[7].has_pre_action());
    }

    #[test]
    fn fault_page_ring_tracks_up_to_128_disarms_and_overflows_on_129th() {
        const { assert!(FAULT_PAGE_RING_CAP == 128) };
        let tracking = make_tracking();
        let base = 0x20_0000_u64;
        let multi =
            tracking.begin_granular_tracking(base, 0x9_0000, None, 0x1000, 0, RegionFlags::NONE);
        multi.query_modified(&|_, _| {});

        let action: Arc<dyn Fn(u64, u64) + Send + Sync> = Arc::new(|_, _| {});
        multi.arm_action_spans(&[(base, 0x9_0000)], &action);
        let gen0 = multi.fault_disarm_gen();
        assert!(multi.can_fold_faults_since(gen0));
        assert_eq!(
            multi.take_faulted_pages_since(gen0),
            Some(([0; FAULT_PAGE_RING_CAP], 0, gen0))
        );

        // Up to 128 isolated read faults stay foldable and report exact page indices.
        let mut fault_seq = [0usize; FAULT_PAGE_RING_CAP];
        for (i, slot) in fault_seq.iter_mut().enumerate() {
            *slot = i + 1;
        }
        for (expected_count, &page) in fault_seq.iter().enumerate() {
            let addr = base + (page as u64) * 0x1000;
            let _ = tracking.virtual_memory_event(addr, 1, false, false, None, true);
            let count = expected_count + 1;
            assert!(multi.can_fold_faults_since(gen0));
            let (pages, len, cur_gen) = multi
                .take_faulted_pages_since(gen0)
                .expect("1..=128 faults must fold without overflowing");
            assert_eq!(len, count);
            assert_eq!(cur_gen, gen0 + count as u64);
            assert_eq!(pages[expected_count], page);
        }

        let (pages128, len128, gen128) = multi.take_faulted_pages_since(gen0).expect("128 faults");
        assert_eq!(len128, 128);
        assert_eq!(pages128, fault_seq);
        assert_eq!(gen128, gen0 + 128);

        // 129th fault overflows the 128-entry ring relative to `gen0`, while remaining
        // foldable relative to `gen128`.
        let _ = tracking.virtual_memory_event(base + 134 * 0x1000, 1, false, false, None, true);
        assert!(!multi.can_fold_faults_since(gen0));
        assert_eq!(multi.take_faulted_pages_since(gen0), None);
        assert!(multi.can_fold_faults_since(gen128));
        let (pages1, len1, gen129) = multi
            .take_faulted_pages_since(gen128)
            .expect("single fault since gen128 must fold");
        assert_eq!(len1, 1);
        assert_eq!(pages1[0], 134);
        assert_eq!(gen129, gen128 + 1);
        assert_eq!(
            multi.take_faulted_pages_since(gen129),
            Some(([0; FAULT_PAGE_RING_CAP], 0, gen129))
        );
    }

    #[test]
    fn arm_action_spans_two_stage_unlocked_then_batched_coalesces_across_handles() {
        let (tracking, log) = make_recording_tracking();
        let multi_a =
            tracking.begin_granular_tracking(0x0, 0x4000, None, 0x1000, 0, RegionFlags::NONE);
        let multi_b =
            tracking.begin_granular_tracking(0x4000, 0x4000, None, 0x1000, 1, RegionFlags::NONE);
        multi_a.query_modified(&|_, _| {});
        multi_b.query_modified(&|_, _| {});
        let action: Arc<dyn Fn(u64, u64) + Send + Sync> = Arc::new(|_, _| {});

        log.lock().clear();
        let mut armed_a = Vec::new();
        let mut armed_b = Vec::new();
        // Stage 1: arm both handles completely unlocked (no tracking_lock or OS reprotect).
        multi_a.arm_action_spans_unlocked(&[(0x2000, 0x2000)], &action, &mut armed_a);
        multi_b.arm_action_spans_unlocked(&[(0x4000, 0x2000)], &action, &mut armed_b);
        assert_eq!(armed_a, vec![2, 3]);
        assert_eq!(armed_b, vec![0, 1]);
        assert!(
            log.lock().is_empty(),
            "Stage 1 unlocked arming must not emit OS reprotects"
        );

        // Stage 2: emit coalesced protection updates under a single ReprotectBatch.
        {
            let mut batch = ReprotectBatch::new();
            multi_a.emit_armed_protection_updates_batched(&armed_a, &mut batch);
            multi_b.emit_armed_protection_updates_batched(&armed_b, &mut batch);
            assert!(log.lock().is_empty(), "must defer OS reprotect until flush");
        }
        let guest_calls: Vec<_> = log.lock().drain(..).filter(|call| call.3).collect();
        assert_eq!(
            guest_calls,
            vec![(0x2000, 0x4000, MemoryPermission::NONE, true)]
        );
        assert!(multi_a.handles()[2].has_pre_action());
        assert!(multi_a.handles()[3].has_pre_action());
        assert!(multi_b.handles()[0].has_pre_action());
        assert!(multi_b.handles()[1].has_pre_action());
    }

    #[test]
    fn is_page_dirty_fast_reflects_dirty_and_sequence_checked_state() {
        let tracking = make_tracking();
        let base = 0x50_0000_u64;
        let multi =
            tracking.begin_granular_tracking(base, 0x4000, None, 0x1000, 0, RegionFlags::NONE);
        multi.query_modified(&|_, _| {});
        assert!(!multi.is_page_dirty_fast(base, 0x1000));

        multi.force_dirty(base + 0x1000, 0x40);
        assert!(multi.is_page_dirty_fast(base + 0x1000, 0x40));
        assert!(!multi.is_page_dirty_fast(base, 0x1000));

        // After a sequenced query checks page 1 in seq 1, `is_page_dirty_fast`
        // returns `false` until `force_dirty` clears its checked bit.
        let _ = query_runs(&multi, base + 0x1000, 0x1000, 1);
        assert!(!multi.is_page_dirty_fast(base + 0x1000, 0x40));
        multi.force_dirty(base + 0x1000, 0x40);
        assert!(multi.is_page_dirty_fast(base + 0x1000, 0x40));
    }

    #[test]
    fn first_dirty_page_fast_returns_exact_first_dirty_page_across_words() {
        let tracking = make_tracking();
        let base = 0x40_0000_u64;
        // 128 pages = 2 dirty_bitmap words (512 KiB).
        let multi =
            tracking.begin_granular_tracking(base, 0x8_0000, None, 0x1000, 0, RegionFlags::NONE);
        multi.query_modified(&|_, _| {});
        assert_eq!(multi.first_dirty_page_fast(base, 0x8_0000), None);

        // Dirty page 70 (second 64-bit word) and page 95.
        multi.force_dirty(base + 70 * 0x1000, 0x1000);
        multi.force_dirty(base + 95 * 0x1000, 0x1000);
        assert_eq!(
            multi.first_dirty_page_fast(base, 0x8_0000),
            Some(base + 70 * 0x1000)
        );
        assert_eq!(multi.first_dirty_page_fast(base, 70 * 0x1000), None);
        assert_eq!(
            multi.first_dirty_page_fast(base + 71 * 0x1000, 30 * 0x1000),
            Some(base + 95 * 0x1000)
        );
        assert_eq!(
            multi.first_dirty_page_fast(base + 70 * 0x1000 + 0x100, 0x200),
            Some(base + 70 * 0x1000)
        );
    }
}
