// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Generic GPU resource pool (samplers, textures).
//!
//! Corresponds to C# `Ryujinx.Graphics.Gpu.Image.Pool<T1, T2>`.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering};

/// Monotonic generator for [`Pool::pool_gen`] so recreated pools at the same
/// physical address are always distinguishable.
static NEXT_POOL_GEN: AtomicU64 = AtomicU64::new(1);

use ryujinx_graphics_gal::Renderer;
use ryujinx_memory::tracking::MultiRegionHandle;

use crate::gpu_context::GpuContext;
use crate::memory::ResourceKind;
use crate::memory::physical_memory::PhysicalMemory;

use ryujinx_memory::tracking::RegionFlags;

/// Descriptor size in bytes (0x20 = 32).
pub const DESCRIPTOR_SIZE: u64 = 0x20;

/// Tracking granularity for GPU descriptor pools (4 KiB host page size,
/// matching C# `Pool<T1, T2>` -> `BeginGranularTracking(..., PageSize)`).
/// Using `DESCRIPTOR_SIZE` (32B) creates 128 redundant handles per 4 KiB page
/// (524,288 handles for a 16 MiB bindless pool) because OS page protection is
/// 4 KiB granular.
const POOL_TRACKING_GRANULARITY: u64 = 0x1000;

/// Shared sequence state accessed by the precise-action callback and the pool.
struct SequenceState {
    /// Current sequence number (mirrors `GpuContext.sequence_number` at sync time).
    sequence_number: AtomicI32,
    /// Modified sequence number (`sequence_number` + offset when dirty).
    modified_sequence_number: AtomicI32,
    /// Offset added to `sequence_number` on precise writes.
    modified_sequence_offset: AtomicI32,
    /// Per-4 KiB-page bitset mirroring which pages in this pool are currently
    /// volatile (updated by the GPU thread on promotion). Allows the precise
    /// callback to ignore non-volatile write faults completely while still
    /// catching DMA/I2M/2D/software writes targeting a specific volatile page.
    volatile_bitmap: Box<[AtomicU64]>,
    /// Per-4 KiB-page bitset of already-volatile pages written via a precise
    /// tracking event (DMA/I2M/2D/software) since the last sync.
    precise_volatile_words: Box<[AtomicU64]>,
    /// Fast summary flag indicating at least one bit is set in `precise_volatile_words`.
    precise_volatile_any: AtomicBool,
}

/// Bounded log of which pool slots changed, and at which modified sequence
/// number, so that arrays bound directly from the pool can update only those.
///
/// Holds no resources: whoever reads it looks up what the slots contain now.
pub struct SlotDeltas {
    /// `(modified_seq, slot_idx)`, oldest first.
    entries: VecDeque<(i32, i32)>,
    /// Oldest modified sequence number from which `entries` is complete
    /// (`i32::MAX` when no history is available).
    base_seq: i32,
}

impl SlotDeltas {
    /// Entries kept before the oldest ones are dropped.
    pub const CAPACITY: usize = 65_536;

    /// A log of the changes after `base_seq`.
    #[must_use]
    pub const fn new(base_seq: i32) -> Self {
        Self {
            entries: VecDeque::new(),
            base_seq,
        }
    }

    /// Forget all changes, and only record those after `base_seq` from now on.
    pub fn reset(&mut self, base_seq: i32) {
        self.entries.clear();
        self.base_seq = base_seq;
    }

    /// Record that `slot` changed at `seq`, which must not be older than the
    /// last recorded one.
    pub fn push(&mut self, seq: i32, slot: i32) {
        if seq <= self.base_seq {
            return;
        }
        if self.entries.len() >= Self::CAPACITY {
            if let Some((oldest_seq, _)) = self.entries.pop_front() {
                self.base_seq = oldest_seq.saturating_add(1);
            }
        }
        self.entries.push_back((seq, slot));
    }

    /// Replace the contents of `slots` with those that changed after `since_seq`,
    /// in ascending order and without duplicates. Returns `false` if the log does
    /// not reach back that far.
    #[must_use]
    pub fn collect_since(&self, since_seq: i32, slots: &mut Vec<i32>) -> bool {
        slots.clear();
        if since_seq == i32::MIN || since_seq < self.base_seq {
            return false;
        }
        slots.extend(
            self.entries
                .iter()
                .rev()
                .take_while(|&&(seq, _)| seq > since_seq)
                .map(|&(_, slot)| slot),
        );
        slots.sort_unstable();
        slots.dedup();
        true
    }
}

/// GPU resource pool base.
///
/// Pools back sampler and texture binding by mapping integer IDs to host
/// resources. Descriptors are read from guest memory and cached; a
/// [`MultiRegionHandle`] tracks CPU-side modifications.
pub struct Pool<R: Renderer, T1, T2: Copy> {
    /// GPU context reference.
    context: Arc<GpuContext<R>>,
    /// Physical memory used to read descriptors.
    physical_memory: Arc<PhysicalMemory>,
    /// Cached items (one per descriptor slot). `None` = not yet created.
    items: Vec<Option<T1>>,
    /// Cached raw descriptors (used for change detection).
    descriptor_cache: Vec<T2>,
    /// Maximum ID value (inclusive).
    maximum_id: i32,
    /// Base address in guest memory.
    address: u64,
    /// Pool size in bytes.
    size: u64,
    /// Unique monotonic generation for this pool instance.
    pool_gen: u64,
    /// Memory tracking handle.
    memory_tracking: MultiRegionHandle,
    /// Shared mutable state for the precise-action callback.
    seq: Arc<SequenceState>,
    /// Set to true by `region_modified` during synchronize.
    modified: bool,
    /// Reused by [`Self::synchronize_memory_checked`] and
    /// [`Self::synchronize_memory_checked_with_volatile_mode`] for modified ranges.
    range_scratch: Vec<(u64, u64)>,
    /// Last `GpuContext::guest_pool_barrier_gen()` at which a full volatile sweep ran.
    last_volatile_gen: u64,
    /// Whether any page in `memory_tracking` is currently volatile.
    has_volatile_pages: bool,
}

impl<R: Renderer + 'static, T1, T2: Copy + Default> Pool<R, T1, T2> {
    /// Create a new pool with the default volatile promotion threshold.
    ///
    /// # Arguments
    /// * `context` - GPU context
    /// * `physical_memory` - Physical memory for descriptor reads
    /// * `address` - Base address in guest memory
    /// * `maximum_id` - Maximum descriptor ID (inclusive)
    pub fn new(
        context: Arc<GpuContext<R>>,
        physical_memory: Arc<PhysicalMemory>,
        address: u64,
        maximum_id: i32,
    ) -> Self {
        Self::new_with_volatile_threshold(context, physical_memory, address, maximum_id, None)
    }

    /// Create a new pool with an optional per-page volatile promotion threshold
    /// override (see `MultiRegionHandle::set_volatile_threshold`).
    #[must_use]
    pub fn new_with_volatile_threshold(
        context: Arc<GpuContext<R>>,
        physical_memory: Arc<PhysicalMemory>,
        address: u64,
        maximum_id: i32,
        volatile_threshold: Option<u8>,
    ) -> Self {
        let count = (maximum_id + 1) as usize;
        let size = count as u64 * DESCRIPTOR_SIZE;

        let items = (0..count).map(|_| None).collect::<Vec<_>>();
        let descriptor_cache = vec![T2::default(); count];

        let memory_tracking = physical_memory.begin_granular_tracking(
            address,
            size,
            ResourceKind::Pool,
            RegionFlags::NONE,
            None,
            POOL_TRACKING_GRANULARITY,
        );
        if let Some(threshold) = volatile_threshold {
            memory_tracking.set_volatile_threshold(threshold);
        }

        let page_count = size.div_ceil(POOL_TRACKING_GRANULARITY) as usize;
        let word_count = page_count.div_ceil(64);
        let volatile_bitmap = (0..word_count)
            .map(|_| AtomicU64::new(0))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let precise_volatile_words = (0..word_count)
            .map(|_| AtomicU64::new(0))
            .collect::<Vec<_>>()
            .into_boxed_slice();

        let seq = Arc::new(SequenceState {
            sequence_number: AtomicI32::new(0),
            modified_sequence_number: AtomicI32::new(0),
            modified_sequence_offset: AtomicI32::new(0),
            volatile_bitmap,
            precise_volatile_words,
            precise_volatile_any: AtomicBool::new(false),
        });

        // Register precise action -- fires on CPU writes when already synced.
        let seq_cb = seq.clone();
        let ctx_cb = context.clone();
        let pool_end = address.saturating_add(size);
        memory_tracking.register_precise_action(
            address,
            size,
            Arc::new(move |w_addr: u64, w_size: u64, write: bool| -> bool {
                if write {
                    // Only record precise writes (DMA/I2M/2D/software) that land on
                    // pages ALREADY marked volatile. A write fault on a non-volatile
                    // page has its `volatile_bitmap` bit clear and NEVER forces
                    // re-checking unrelated volatile pages.
                    let clamped_start = w_addr.max(address);
                    let clamped_end = w_addr.saturating_add(w_size).min(pool_end);
                    if clamped_start < clamped_end && page_count > 0 {
                        let start_p =
                            ((clamped_start - address) / POOL_TRACKING_GRANULARITY) as usize;
                        let end_p =
                            (((clamped_end - 1) - address) / POOL_TRACKING_GRANULARITY) as usize;
                        if start_p < page_count {
                            let end_p = end_p.min(page_count - 1);
                            let mut hit_volatile = false;
                            for p in start_p..=end_p {
                                let w = p >> 6;
                                let bit = 1u64 << (p & 63);
                                if (seq_cb.volatile_bitmap[w].load(Ordering::Acquire) & bit) != 0 {
                                    seq_cb.precise_volatile_words[w]
                                        .fetch_or(bit, Ordering::Release);
                                    hit_volatile = true;
                                }
                            }
                            if hit_volatile {
                                seq_cb.precise_volatile_any.store(true, Ordering::Release);
                            }
                        }
                    }
                    let sn = seq_cb.sequence_number.load(Ordering::Acquire);
                    if ctx_cb.sequence_number() == sn {
                        let offset = seq_cb.modified_sequence_offset.load(Ordering::Acquire);
                        let msn = seq_cb.modified_sequence_number.load(Ordering::Acquire);
                        if msn == sn + offset {
                            seq_cb
                                .modified_sequence_offset
                                .fetch_add(1, Ordering::Release);
                        }
                        // Force re-check on next use.
                        seq_cb.sequence_number.fetch_sub(1, Ordering::Release);
                    }
                }
                false
            }),
        );

        Self {
            context,
            physical_memory,
            items,
            descriptor_cache,
            maximum_id,
            address,
            size,
            pool_gen: NEXT_POOL_GEN.fetch_add(1, Ordering::Relaxed),
            memory_tracking,
            seq,
            modified: false,
            range_scratch: Vec::new(),
            last_volatile_gen: 0,
            has_volatile_pages: false,
        }
    }

    // -----------------------------------------------------------------------
    // Accessors
    // -----------------------------------------------------------------------

    /// GPU context.
    pub const fn context(&self) -> &Arc<GpuContext<R>> {
        &self.context
    }

    /// Physical memory.
    pub const fn physical_memory(&self) -> &Arc<PhysicalMemory> {
        &self.physical_memory
    }

    /// Maximum descriptor ID (inclusive).
    pub const fn maximum_id(&self) -> i32 {
        self.maximum_id
    }

    /// Base address in guest memory.
    pub const fn address(&self) -> u64 {
        self.address
    }

    /// Pool size in bytes.
    pub const fn size(&self) -> u64 {
        self.size
    }

    /// Unique monotonic identifier for this pool instance (distinguishes a
    /// recreated pool at the same physical address after eviction).
    #[inline]
    #[must_use]
    pub const fn pool_gen(&self) -> u64 {
        self.pool_gen
    }

    /// Relaxed check of whether the underlying tracking handle has pending
    /// dirty writes (avoids `RefCell`/`Vec` setup and atomic RMW on clean pools).
    #[inline]
    #[must_use]
    pub fn is_dirty_relaxed(&self) -> bool {
        self.memory_tracking.is_dirty_relaxed()
    }

    /// Whether any 4 KiB page in this pool is currently volatile.
    #[inline]
    #[must_use]
    pub const fn has_volatile_pages(&self) -> bool {
        self.has_volatile_pages
    }

    /// Whether 4 KiB page `page_idx` in this pool is currently volatile.
    #[inline]
    #[must_use]
    pub fn is_page_volatile(&self, page_idx: usize) -> bool {
        let w = page_idx >> 6;
        w < self.seq.volatile_bitmap.len()
            && ((self.seq.volatile_bitmap[w].load(Ordering::Relaxed) >> (page_idx & 63)) & 1) != 0
    }

    /// Number of 64-page words in this pool's volatile-page bitmap.
    #[inline]
    #[must_use]
    pub fn volatile_bitmap_word_count(&self) -> usize {
        self.seq.volatile_bitmap.len()
    }

    /// Snapshot of word `word_idx` in this pool's volatile-page bitmap (`0` if
    /// out of bounds).
    #[inline]
    #[must_use]
    pub fn volatile_bitmap_word(&self, word_idx: usize) -> u64 {
        self.seq
            .volatile_bitmap
            .get(word_idx)
            .map_or(0, |w| w.load(Ordering::Acquire))
    }

    /// Records `volatile_gen` as fully checked after a caller-verified
    /// read-only volatile sweep found zero descriptor changes across all
    /// volatile pages.
    #[inline]
    pub fn mark_volatile_synced(&mut self, volatile_gen: u64) {
        self.last_volatile_gen = volatile_gen;
    }

    /// Whether any DMA/I2M/2D/software precise write hit an already-volatile
    /// pool page since the last synchronization.
    #[inline]
    #[must_use]
    pub fn has_precise_volatile_writes(&self) -> bool {
        self.seq.precise_volatile_any.load(Ordering::Acquire)
    }

    /// Whether any non-volatile write fault or targeted precise volatile write
    /// is pending on this pool.
    #[inline]
    #[must_use]
    pub fn needs_non_volatile_sync(&self) -> bool {
        self.memory_tracking.is_dirty_relaxed() || self.has_precise_volatile_writes()
    }

    /// Whether volatile pages need re-checking for `volatile_gen` (a guest-CPU
    /// visibility barrier occurred since the last full volatile sweep).
    #[inline]
    #[must_use]
    pub fn needs_volatile_sync(&self, volatile_gen: u64) -> bool {
        self.has_volatile_pages && volatile_gen != self.last_volatile_gen
    }

    /// Record one frame of clean checks so cold pages decay their volatile
    /// progress without scanning the entire pool per draw.
    #[inline]
    pub fn note_frame_clean_checks(&self, frame: u64) {
        self.memory_tracking.set_tracking_frame(frame as u32);
        self.memory_tracking.note_skipped_clean_checks(1);
    }

    /// Demote cold volatile 4 KiB pages back to OS write-protected tracking,
    /// returning the subset of `page_indices` that were actually reprotected.
    ///
    /// Callers MUST perform one mandatory post-reprotect final diff against
    /// their shadow memory before calling [`Self::finish_demote_volatile_pages`]
    /// so no concurrent guest CPU write in the demotion window can be missed.
    #[must_use]
    pub fn demote_volatile_pages(&self, page_indices: &[usize]) -> Vec<usize> {
        self.memory_tracking.demote_volatile_pages(page_indices)
    }

    /// Clear volatile bitmap entries for `demoted_pages` AFTER the mandatory
    /// post-reprotect final diff has completed, recomputing
    /// [`Self::has_volatile_pages`].
    pub fn finish_demote_volatile_pages(&mut self, demoted_pages: &[usize]) {
        for &page_idx in demoted_pages {
            let w = page_idx >> 6;
            if w < self.seq.volatile_bitmap.len() {
                self.seq.volatile_bitmap[w]
                    .fetch_and(!(1u64 << (page_idx & 63)), Ordering::Release);
            }
        }
        self.has_volatile_pages = self
            .seq
            .volatile_bitmap
            .iter()
            .any(|w| w.load(Ordering::Acquire) != 0);
    }

    /// Current sequence number.
    #[inline]
    pub fn sequence_number(&self) -> i32 {
        self.seq.sequence_number.load(Ordering::Acquire)
    }

    /// Set the sequence number (e.g. from `GpuContext` during sync).
    #[inline]
    pub fn set_sequence_number(&self, value: i32) {
        self.seq.sequence_number.store(value, Ordering::Release);
    }

    /// Current modified-sequence number.
    #[inline]
    pub fn modified_sequence_number(&self) -> i32 {
        self.seq.modified_sequence_number.load(Ordering::Acquire)
    }

    // -----------------------------------------------------------------------
    // Descriptor access
    // -----------------------------------------------------------------------

    /// Read descriptor for `id` from physical memory without heap allocation
    /// or redundant read-tracking signals (the pool region is write-tracked).
    pub fn get_descriptor(&self, id: i32) -> T2 {
        self.physical_memory
            .read_struct_untracked::<T2>(self.address + id as u64 * DESCRIPTOR_SIZE)
    }

    // -----------------------------------------------------------------------
    // Item access
    // -----------------------------------------------------------------------

    /// Get cached item at `id`, or `None`.
    pub fn get_cached_item(&self, id: i32) -> Option<&T1> {
        if !self.is_valid_id(id) {
            return None;
        }
        self.items[id as usize].as_ref()
    }

    /// Get mutable cached item at `id`, or `None`.
    pub fn get_cached_item_mut(&mut self, id: i32) -> Option<&mut T1> {
        if !self.is_valid_id(id) {
            return None;
        }
        self.items[id as usize].as_mut()
    }

    /// Whether `id` is within the valid range.
    pub const fn is_valid_id(&self, id: i32) -> bool {
        (id as u32) <= self.maximum_id as u32
    }

    /// Direct slice to items (for subclass use).
    pub fn items(&self) -> &[Option<T1>] {
        &self.items
    }

    /// Mutable items slice (for subclass use).
    pub fn items_mut(&mut self) -> &mut [Option<T1>] {
        &mut self.items
    }

    /// Direct slice to descriptor cache (for subclass use).
    pub fn descriptor_cache(&self) -> &[T2] {
        &self.descriptor_cache
    }

    /// Mutable descriptor cache (for subclass use).
    pub fn descriptor_cache_mut(&mut self) -> &mut [T2] {
        &mut self.descriptor_cache
    }

    // -----------------------------------------------------------------------
    // Synchronization
    // -----------------------------------------------------------------------

    /// Synchronize host state with guest memory.
    ///
    /// Calls `invalidate_range` for every modified region detected by the
    /// tracking handle.
    pub fn synchronize_memory(&mut self, invalidate_range: &dyn Fn(&mut Self, u64, u64)) {
        self.synchronize_memory_checked(&|pool, addr, sz| {
            invalidate_range(pool, addr, sz);
            true
        });
    }

    /// Synchronize host state with guest memory, advancing
    /// `modified_sequence_number` only when at least one dirty range callback
    /// reports an actual descriptor change (`returns true`).
    pub fn synchronize_memory_checked(
        &mut self,
        invalidate_range: &dyn Fn(&mut Self, u64, u64) -> bool,
    ) {
        self.modified = false;

        // Collect modified ranges first (borrow checker).
        let ranges = std::cell::RefCell::new(std::mem::take(&mut self.range_scratch));
        let address = self.address;
        let size = self.size;

        self.memory_tracking
            .query_modified(&|m_address: u64, m_size: u64| {
                let mut addr = m_address;
                let mut sz = m_size;
                if addr < address {
                    addr = address;
                }
                let max_size = address + size - addr;
                if sz > max_size {
                    sz = max_size;
                }
                ranges.borrow_mut().push((addr, sz));
            });

        let mut ranges = ranges.into_inner();

        if !ranges.is_empty() {
            let mut any_changed = false;
            for &(addr, sz) in &ranges {
                any_changed |= invalidate_range(self, addr, sz);
            }
            if any_changed {
                self.modified = true;
                self.update_modified_sequence();
            }
        }
        ranges.clear();
        self.range_scratch = ranges;
    }

    /// O(dirty-word) synchronization separating non-volatile write faults from
    /// already-volatile pages without acquiring `MultiRegionHandle::seq` or
    /// touching `sequence_bitmap`.
    ///
    /// - Always scans non-volatile write faults and targeted precise writes
    ///   hitting specific volatile pages.
    /// - Only sweeps all volatile pages when `include_volatile` is `true` AND
    ///   `volatile_gen != self.last_volatile_gen`.
    /// - Invokes `on_newly_volatile(page_idx)` for each page that promotes to
    ///   volatile during this sync (such pages are already included in
    ///   `invalidate_range` during this call).
    ///
    /// Returns `true` if a full volatile sweep was performed for `volatile_gen`.
    pub fn synchronize_memory_checked_with_volatile_mode(
        &mut self,
        volatile_gen: u64,
        include_volatile: bool,
        on_newly_volatile: &dyn Fn(usize),
        invalidate_range: &dyn Fn(&mut Self, u64, u64) -> bool,
    ) -> bool {
        self.synchronize_memory_checked_with_volatile_range(
            volatile_gen,
            include_volatile,
            None,
            &|_| false,
            on_newly_volatile,
            &|_| {},
            invalidate_range,
        )
    }

    /// Like [`Self::synchronize_memory_checked_with_volatile_mode`], but when
    /// `max_volatile_pages` is `Some(cap)` and smaller than the pool's page
    /// count, sweeps only volatile pages in `0..cap` that are not skipped by
    /// `skip_volatile_page` (leaving trailing transient ring pages untouched
    /// and preserving `last_volatile_gen` for wider or GC sweeps), and notifies
    /// `on_precise_volatile` for each volatile page touched by a precise write.
    ///
    /// Returns `true` only when a full-pool volatile sweep ran for `volatile_gen`.
    pub fn synchronize_memory_checked_with_volatile_range(
        &mut self,
        volatile_gen: u64,
        include_volatile: bool,
        max_volatile_pages: Option<usize>,
        skip_volatile_page: &dyn Fn(usize) -> bool,
        on_newly_volatile: &dyn Fn(usize),
        on_precise_volatile: &dyn Fn(usize),
        invalidate_range: &dyn Fn(&mut Self, u64, u64) -> bool,
    ) -> bool {
        self.modified = false;
        if self.size == 0 {
            return false;
        }

        let total_pages = (self.size as usize).div_ceil(POOL_TRACKING_GRANULARITY as usize);
        let is_capped = max_volatile_pages.is_some_and(|cap| cap < total_pages);
        let check_volatile =
            include_volatile && self.has_volatile_pages && volatile_gen != self.last_volatile_gen;
        let check_all_volatile = check_volatile && !is_capped;
        let has_precise_vol = self.seq.precise_volatile_any.load(Ordering::Acquire);
        if !check_volatile && !has_precise_vol && !self.memory_tracking.is_dirty_relaxed() {
            return false;
        }

        let ranges = std::cell::RefCell::new(std::mem::take(&mut self.range_scratch));
        let address = self.address;
        let size = self.size;
        let pool_end = address + size;
        let newly_volatile = std::cell::Cell::new(false);
        let seq_ref = &self.seq;

        let saw_volatile = self.memory_tracking.query_modified_skip_volatile(
            check_all_volatile,
            &|page_idx: usize| {
                let w = page_idx >> 6;
                if w < seq_ref.volatile_bitmap.len() {
                    seq_ref.volatile_bitmap[w].fetch_or(1u64 << (page_idx & 63), Ordering::Release);
                }
                newly_volatile.set(true);
                on_newly_volatile(page_idx);
            },
            &|m_address: u64, m_size: u64, _was_volatile: bool| {
                let mut addr = m_address;
                let mut sz = m_size;
                if addr < address {
                    addr = address;
                }
                let max_size = pool_end - addr;
                if sz > max_size {
                    sz = max_size;
                }
                if sz > 0 {
                    ranges.borrow_mut().push((addr, sz));
                }
            },
        );

        let mut ranges = ranges.into_inner();
        let cap_pages = max_volatile_pages.unwrap_or(total_pages).min(total_pages);

        if check_volatile && is_capped && cap_pages > 0 {
            let word_limit = cap_pages.div_ceil(64).min(self.seq.volatile_bitmap.len());
            let mut run_addr = 0u64;
            let mut run_size = 0u64;
            for (w, word) in self.seq.volatile_bitmap[..word_limit].iter().enumerate() {
                let mut bits = word.load(Ordering::Acquire);
                let base_page = w << 6;
                if base_page + 64 > cap_pages {
                    let rem = cap_pages - base_page;
                    bits &= (1u64 << rem) - 1;
                }
                while bits != 0 {
                    let bit = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let page_idx = base_page | bit;
                    if skip_volatile_page(page_idx) {
                        continue;
                    }
                    let addr = address + (page_idx as u64) * POOL_TRACKING_GRANULARITY;
                    if addr < pool_end {
                        let sz = (pool_end - addr).min(POOL_TRACKING_GRANULARITY);
                        if run_size != 0 && run_addr + run_size == addr {
                            run_size += sz;
                        } else {
                            if run_size != 0 {
                                ranges.push((run_addr, run_size));
                            }
                            run_addr = addr;
                            run_size = sz;
                        }
                    }
                }
            }
            if run_size != 0 {
                ranges.push((run_addr, run_size));
            }
        }

        // Drain any targeted precise writes (DMA/I2M/2D/software) that landed
        // on already-volatile pages without sweeping unrelated volatile pages.
        if has_precise_vol && self.seq.precise_volatile_any.swap(false, Ordering::AcqRel) {
            let mut run_addr = 0u64;
            let mut run_size = 0u64;
            for (w, word) in self.seq.precise_volatile_words.iter().enumerate() {
                let mut bits = word.swap(0, Ordering::AcqRel);
                while bits != 0 {
                    let bit = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let page_idx = (w << 6) | bit;
                    on_precise_volatile(page_idx);
                    if check_all_volatile
                        || (check_volatile
                            && is_capped
                            && page_idx < cap_pages
                            && !skip_volatile_page(page_idx))
                    {
                        continue;
                    }
                    let addr = address + (page_idx as u64) * POOL_TRACKING_GRANULARITY;
                    if addr < pool_end {
                        let sz = (pool_end - addr).min(POOL_TRACKING_GRANULARITY);
                        if run_size != 0 && run_addr + run_size == addr {
                            run_size += sz;
                        } else {
                            if run_size != 0 {
                                ranges.push((run_addr, run_size));
                            }
                            run_addr = addr;
                            run_size = sz;
                        }
                    }
                }
            }
            if run_size != 0 {
                ranges.push((run_addr, run_size));
            }
        }

        if newly_volatile.get() || saw_volatile {
            self.has_volatile_pages = true;
        } else if check_all_volatile {
            self.has_volatile_pages = false;
            for word in &self.seq.volatile_bitmap {
                word.store(0, Ordering::Release);
            }
        }
        if check_all_volatile {
            self.last_volatile_gen = volatile_gen;
        }

        if !ranges.is_empty() {
            // Coalesce adjacent or overlapping ranges across non-volatile,
            // volatile, and precise-volatile sources into contiguous spans
            // before invoking `invalidate_range`.
            if ranges.len() > 1 {
                let mut sorted = true;
                for pair in ranges.windows(2) {
                    if pair[0].0 > pair[1].0 {
                        sorted = false;
                        break;
                    }
                }
                if !sorted {
                    ranges.sort_unstable_by_key(|&(a, _)| a);
                }
                let mut write_idx = 0usize;
                for read_idx in 1..ranges.len() {
                    let (cur_addr, cur_sz) = ranges[write_idx];
                    let (next_addr, next_sz) = ranges[read_idx];
                    let cur_end = cur_addr + cur_sz;
                    if next_addr <= cur_end {
                        let next_end = next_addr + next_sz;
                        if next_end > cur_end {
                            ranges[write_idx].1 = next_end - cur_addr;
                        }
                    } else {
                        write_idx += 1;
                        ranges[write_idx] = (next_addr, next_sz);
                    }
                }
                ranges.truncate(write_idx + 1);
            }
            let mut any_changed = false;
            for &(addr, sz) in &ranges {
                any_changed |= invalidate_range(self, addr, sz);
            }
            if any_changed {
                self.modified = true;
                let prev = self.modified_sequence_number();
                self.update_modified_sequence();
                if self.modified_sequence_number() == prev {
                    self.bump_modified_sequence();
                }
            }
        }
        ranges.clear();
        self.range_scratch = ranges;
        check_all_volatile
    }

    /// Update the modified sequence number.
    pub fn update_modified_sequence(&mut self) {
        let sn = self.seq.sequence_number.load(Ordering::Acquire);
        let offset = self.seq.modified_sequence_offset.load(Ordering::Acquire);
        self.seq
            .modified_sequence_number
            .store(sn + offset, Ordering::Release);
    }

    /// Force-advance the modified sequence number so bindless array caches
    /// observe out-of-band pool slot invalidations (e.g. GPU VA remaps).
    pub fn bump_modified_sequence(&mut self) {
        let sn = self.seq.sequence_number.load(Ordering::Acquire);
        let offset = self
            .seq
            .modified_sequence_offset
            .fetch_add(1, Ordering::AcqRel)
            + 1;
        self.seq
            .modified_sequence_number
            .store(sn + offset, Ordering::Release);
    }

    /// Check if the pool was modified since the last check.
    /// Updates `seq_number` in-place and returns `true` if modified.
    pub fn was_modified(&self, seq_number: &mut i32) -> bool {
        let msn = self.modified_sequence_number();
        if *seq_number != msn {
            *seq_number = msn;
            return true;
        }
        false
    }

    // -----------------------------------------------------------------------
    // Disposal
    // -----------------------------------------------------------------------

    /// Delete all items using the provided callback, then drop tracking.
    pub fn dispose(&mut self, delete: &dyn Fn(&mut T1)) {
        for item in &mut self.items {
            if let Some(t) = item {
                delete(t);
            }
            *item = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::test_utils::MockRenderer;
    use crate::gpu_context::GpuContext;
    use crate::graphics_config::GraphicsConfig;
    use ryujinx_common::configuration::DirtyHacks;

    fn make_pool(count: i32) -> Pool<MockRenderer, u64, [u8; 32]> {
        let config = GraphicsConfig::default();
        let ctx = Arc::new(GpuContext::new(MockRenderer, config, DirtyHacks::default()));
        let phys =
            Arc::new(crate::memory::physical_memory::tests::make_test_physical_memory(0x10000));
        Pool::new(ctx, phys, 0x1000, count - 1)
    }

    #[test]
    fn pool_valid_id_range() {
        let pool = make_pool(16);
        assert!(pool.is_valid_id(0));
        assert!(pool.is_valid_id(15));
        assert!(!pool.is_valid_id(16));
        assert!(!pool.is_valid_id(-1));
    }

    #[test]
    fn pool_address_and_size() {
        let pool = make_pool(8);
        assert_eq!(pool.address(), 0x1000);
        assert_eq!(pool.size(), 8 * DESCRIPTOR_SIZE);
        assert_eq!(pool.maximum_id(), 7);
    }

    #[test]
    fn pool_cached_item_empty() {
        let pool = make_pool(4);
        assert!(pool.get_cached_item(0).is_none());
        assert!(pool.get_cached_item(3).is_none());
        assert!(pool.get_cached_item(4).is_none()); // out of range
    }

    #[test]
    fn pool_was_modified_tracks_sequence() {
        let pool = make_pool(4);
        let mut cached = 0;
        // Initially matches (both 0).
        assert!(!pool.was_modified(&mut cached));
    }

    #[test]
    fn pool_dispose_clears_items() {
        let mut pool = make_pool(4);
        pool.items_mut()[0] = Some(42);
        pool.items_mut()[2] = Some(99);
        let deleted = std::cell::RefCell::new(Vec::new());
        pool.dispose(&|item| {
            deleted.borrow_mut().push(*item);
        });
        assert_eq!(*deleted.borrow(), vec![42, 99]);
        assert!(pool.items().iter().all(std::option::Option::is_none));
    }

    #[test]
    fn pool_synchronize_memory_checked_skips_bump_when_unchanged() {
        let mut pool = make_pool(4);
        pool.set_sequence_number(5);
        let before = pool.modified_sequence_number();
        pool.synchronize_memory_checked(&|_, _, _| false);
        assert_eq!(
            pool.modified_sequence_number(),
            before,
            "unchanged dirty page must not bump modified_sequence_number"
        );
        pool.memory_tracking.force_dirty(0x1000, 0x100);
        pool.synchronize_memory_checked(&|_, _, _| true);
        assert_eq!(pool.modified_sequence_number(), 5);
    }

    #[test]
    fn slot_deltas_drop_the_oldest_entries_when_full() {
        let mut slots = Vec::new();
        let mut deltas = SlotDeltas::new(10);
        deltas.push(10, 1);
        assert!(deltas.collect_since(10, &mut slots));
        assert!(slots.is_empty(), "already part of what the log starts at");

        for seq in 11..11 + SlotDeltas::CAPACITY as i32 {
            deltas.push(seq, seq % 7);
        }
        assert!(deltas.collect_since(10, &mut slots));
        assert_eq!(slots, [0, 1, 2, 3, 4, 5, 6]);

        // Only a reader that needs the dropped entry has to start over.
        let last = 11 + SlotDeltas::CAPACITY as i32;
        deltas.push(last, 100);
        assert_eq!(deltas.entries.len(), SlotDeltas::CAPACITY);
        assert!(!deltas.collect_since(10, &mut slots));
        assert!(deltas.collect_since(12, &mut slots));
        assert_eq!(slots, [0, 1, 2, 3, 4, 5, 6, 100]);
        assert!(deltas.collect_since(last - 1, &mut slots));
        assert_eq!(slots, [100]);
        assert!(deltas.collect_since(last, &mut slots));
        assert_eq!(slots, []);

        assert!(!deltas.collect_since(i32::MIN, &mut slots));
        deltas.reset(i32::MAX);
        deltas.push(last + 1, 3);
        assert!(!deltas.collect_since(last, &mut slots));
    }

    #[test]
    fn pool_gen_is_unique_and_is_dirty_relaxed_tracks_clean_state() {
        let mut pool_a = make_pool(4);
        let pool_b = make_pool(4);
        assert_eq!(pool_a.address(), pool_b.address());
        assert_ne!(
            pool_a.pool_gen(),
            pool_b.pool_gen(),
            "recreated pools at the same address must have distinct pool_gen"
        );

        assert!(pool_a.is_dirty_relaxed());
        pool_a.synchronize_memory_checked(&|_, _, _| false);
        assert!(!pool_a.is_dirty_relaxed());
        pool_a.memory_tracking.force_dirty(0x1000, 0x20);
        assert!(pool_a.is_dirty_relaxed());
    }

    #[test]
    fn pool_coalesces_adjacent_volatile_pages_and_respects_threshold_override() {
        let config = GraphicsConfig::default();
        let ctx = Arc::new(GpuContext::new(MockRenderer, config, DirtyHacks::default()));
        let phys =
            Arc::new(crate::memory::physical_memory::tests::make_test_physical_memory(0x20000));
        // 4 full 4 KiB pages (512 descriptors) with volatile threshold = 12.
        let mut pool: Pool<MockRenderer, u64, [u8; 32]> =
            Pool::new_with_volatile_threshold(ctx, phys, 0x1000, 511, Some(12));

        // Initial clean sync.
        pool.synchronize_memory_checked_with_volatile_mode(1, true, &|_| {}, &|_, _, _| false);

        // 8 guest write faults on pages 0, 1, 2 must NOT promote with threshold 12.
        let zeros = [0u8; 0x3000];
        for _ in 0..8 {
            pool.physical_memory.write(0x1000, &zeros);
            pool.synchronize_memory_checked_with_volatile_mode(1, true, &|_| {}, &|_, _, _| false);
        }
        assert!(
            !pool.has_volatile_pages(),
            "threshold=12 must not promote after only 8 dirty faults"
        );

        // Additional guest write faults promote pages 0, 1, 2 to volatile.
        for _ in 0..8 {
            pool.physical_memory.write(0x1000, &zeros);
            pool.synchronize_memory_checked_with_volatile_mode(1, true, &|_| {}, &|_, _, _| false);
        }
        assert!(pool.has_volatile_pages());
        assert!(pool.is_page_volatile(0));
        assert!(pool.is_page_volatile(1));
        assert!(pool.is_page_volatile(2));
        assert!(!pool.is_page_volatile(3));

        // Capped volatile sweep over pages 0..3 must coalesce adjacent pages 0, 1, 2
        // into one contiguous 12 KiB `(0x1000, 0x3000)` span.
        let seen = std::cell::RefCell::new(Vec::new());
        pool.synchronize_memory_checked_with_volatile_range(
            2,
            true,
            Some(3),
            &|_| false,
            &|_| {},
            &|_| {},
            &|_, addr, sz| {
                seen.borrow_mut().push((addr, sz));
                false
            },
        );
        assert_eq!(*seen.borrow(), vec![(0x1000, 0x3000)]);

        // Uncapped volatile sweep also coalesces adjacent pages 0, 1, 2 into one span.
        seen.borrow_mut().clear();
        pool.synchronize_memory_checked_with_volatile_range(
            3,
            true,
            None,
            &|_| false,
            &|_| {},
            &|_| {},
            &|_, addr, sz| {
                seen.borrow_mut().push((addr, sz));
                false
            },
        );
        assert_eq!(*seen.borrow(), vec![(0x1000, 0x3000)]);
    }
}
