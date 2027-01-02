// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! GPU counter cache -- `O(1)` storage of counter events keyed by GPU virtual address.

use std::collections::hash_map::Entry;
use std::collections::{HashMap, VecDeque};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use parking_lot::Mutex;
use ryujinx_graphics_gal::{CounterEvent, CounterPollState, ImmediateCounterQueue};

use super::UnmapEventArgs;

/// Fast multiplicative hasher for 64-bit GPU/physical address keys.
#[derive(Default)]
pub(crate) struct VaHasher(u64);

impl Hasher for VaHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        for &b in bytes {
            h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ u64::from(b);
        }
        self.0 = h;
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        let h = (self.0 ^ i).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.0 = h ^ (h >> 32);
    }
}

/// Hardware counter stream index for `SamplesPassed` occlusion queries.
pub(crate) const COUNTER_KIND_SAMPLES_PASSED: u8 = 0;
/// Hardware counter stream index for `PrimitivesGenerated` queries.
pub(crate) const COUNTER_KIND_PRIMITIVES_GENERATED: u8 = 1;
/// Hardware counter stream index for `TransformFeedbackPrimitivesWritten` queries.
pub(crate) const COUNTER_KIND_TRANSFORM_FEEDBACK: u8 = 2;
/// Fallback counter stream index for unspecified/other counter events.
pub(crate) const COUNTER_KIND_OTHER: u8 = 3;
/// Number of distinct hardware counter stream kinds tracked in [`CounterCacheInner`].
const COUNTER_KIND_COUNT: usize = 4;

/// Pre-translated physical writeback metadata stored alongside a live
/// [`CounterEvent`] in [`CounterCache`].
#[derive(Clone, Copy)]
pub(crate) struct CounterWritebackMeta {
    /// GPU timestamp captured when the counter was reported.
    pub(crate) ticks: u64,
    /// Pre-translated physical byte address when the 16-byte counter fits
    /// within a single 4 KiB page (`PTE_UNMAPPED` when unavailable or
    /// cross-page).
    pub(crate) pa: u64,
    /// `MemoryManager::remap_generation()` at the time `pa` was translated.
    pub(crate) remap_gen: u64,
    /// Hardware counter stream index (`0..COUNTER_KIND_COUNT`) used to prove
    /// strict single-stream FIFO completion order on the GPU queue.
    pub(crate) kind_idx: u8,
}

/// Resolved counter writeback drained from [`CounterCache`] under its single
/// mutex and written out to guest memory after unlocking.
#[derive(Clone, Copy)]
pub(crate) struct ResolvedCounterWrite {
    pub(crate) gpu_va: u64,
    pub(crate) pa: u64,
    pub(crate) remap_gen: u64,
    pub(crate) result: u64,
    pub(crate) ticks: u64,
}

/// Entry in a per-kind [`KindFifo`] holding a live counter event with
/// pending deferred writeback metadata.
struct PendingWriteEntry {
    gpu_va: u64,
    /// `None` marks a cancelled or unmapped tombstone compacted on the next sweep.
    event: Option<Arc<dyn CounterEvent>>,
    meta: CounterWritebackMeta,
    /// `true` iff `CounterCacheInner::map[gpu_va]` currently points to this
    /// exact FIFO entry, allowing Phase-1/Phase-2 drains to perform one direct
    /// `map.remove(&gpu_va)` instead of `map.entry()` + variant match.
    still_in_map: bool,
}

/// Value stored in [`CounterCacheInner::map`].
enum CounterEntry {
    /// Event stored without a pending writeback (or an explicit `None` sentinel
    /// from [`CounterCache::add_or_update`]).
    EventOnly(Option<Arc<dyn CounterEvent>>),
    /// Per-kind FIFO index (`0..COUNTER_KIND_COUNT`) and logical sequence
    /// number in `fifos[kind]`; the current deque index is
    /// `seq.checked_sub(head_seq)` (immutable across `pop_front`).
    Pending { kind: u8, seq: u64 },
}

type CounterMap = HashMap<u64, CounterEntry, BuildHasherDefault<VaHasher>>;

/// Number of 64-bit words in [`CounterCache::live_event_bloom`] (`32 * 64 = 2048` bits = 256 B).
const BLOOM_WORDS: usize = 32;
/// Total bits in [`CounterCache::live_event_bloom`] (`bloom_counts` = `2048 * u16` = 4 KiB L1D-resident).
const BLOOM_BITS: usize = BLOOM_WORDS * 64;
/// Number of bits in the single-word 4 KiB-page bloom filter
/// [`CounterCache::live_page_bloom`], rejecting non-query payload pages in a
/// single L1-resident `AtomicU64::load(Acquire)` before touching `min_live_va`,
/// `max_live_va`, or `live_event_bloom`.
const PAGE_BLOOM_BITS: usize = 64;
/// Capacity of [`CounterCache::immediate_ready`] before setting the overflow flag.
const IMMEDIATE_READY_QUEUE_CAP: usize = 8192;
/// Maximum number of uniquely owned unresolved [`CounterEvent`] handles held
/// in [`CounterCacheInner::deferred_recycle`] until the next backend sweep so
/// in-flight render commands release inner slot references before `recycle()`.
const DEFERRED_RECYCLE_CAP: usize = 256;
/// Bit 63 tag emitted by `BatchStream` when `immediate_counter_generation()`
/// packs independent 16-bit per-kind counters into lanes `0..4`.
const PACKED_IMMEDIATE_TAG: u64 = 1u64 << 63;

/// Maps a GPU virtual address's 4 KiB page to a bit index in `0..64` for
/// [`CounterCache::live_page_bloom`].
#[inline]
const fn va_page_bloom_bit(gpu_va: u64) -> usize {
    (((gpu_va >> 12).wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 58) as usize
}

/// Maps a GPU virtual address to a bit index in `0..2048` for the
/// L1D-resident 2048-bit 1-hash lock-free bloom filter.
#[inline]
const fn va_bloom_hash(gpu_va: u64) -> usize {
    const SHIFT: u32 = 64 - BLOOM_BITS.trailing_zeros();
    let k = gpu_va >> 2;
    (k.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> SHIFT) as usize
}

/// Returns `true` when the immediate-counter generation for `kind_idx`
/// changed between `prev_imm` and `cur_imm`.
///
/// Supports both the per-kind 16-bit packed format emitted by `BatchStream`
/// (`bit 63 == 1`) and legacy flat monotonic counters (`bit 63 == 0`).
#[inline]
const fn kind_immediate_changed(prev_imm: u64, cur_imm: u64, kind_idx: usize) -> bool {
    if prev_imm == u64::MAX || cur_imm == u64::MAX {
        return true;
    }
    if prev_imm == cur_imm {
        return false;
    }
    if (cur_imm & PACKED_IMMEDIATE_TAG) != 0 {
        let shift = (kind_idx * 16) as u32;
        let lane_mask = if kind_idx < 3 { 0xFFFF } else { 0x7FFF };
        let prev_lane = (prev_imm >> shift) & lane_mask;
        let cur_lane = (cur_imm >> shift) & lane_mask;
        prev_lane != cur_lane
    } else {
        true
    }
}

/// Per-hardware-stream FIFO deque of pending deferred writebacks indexed by
/// logical sequence number (`seq = head_seq + deque_index`).
///
/// Splitting into one deque per counter kind eliminates mixed-kind head-of-line
/// blocking and O(N) tail scans without any `has_mixed_kinds()` fallback.
#[derive(Default)]
struct KindFifo {
    deque: VecDeque<PendingWriteEntry>,
    head_seq: u64,
    pending: usize,
}

impl KindFifo {
    #[inline]
    fn idx(&self, seq: u64) -> Option<usize> {
        seq.checked_sub(self.head_seq)
            .and_then(|d| usize::try_from(d).ok())
    }

    #[inline]
    fn push(
        &mut self,
        gpu_va: u64,
        event: Arc<dyn CounterEvent>,
        meta: CounterWritebackMeta,
    ) -> u64 {
        let seq = self.head_seq + self.deque.len() as u64;
        self.deque.push_back(PendingWriteEntry {
            gpu_va,
            event: Some(event),
            meta,
            still_in_map: true,
        });
        self.pending += 1;
        seq
    }

    #[inline]
    fn take_slot_event(&mut self, slot_idx: usize) -> Option<Arc<dyn CounterEvent>> {
        let entry = self.deque.get_mut(slot_idx)?;
        entry.still_in_map = false;
        let ev = entry.event.take()?;
        self.pending = self.pending.saturating_sub(1);
        Some(ev)
    }

    #[inline]
    fn pop_leading_tombstones(&mut self) {
        while self.deque.front().is_some_and(|e| e.event.is_none()) {
            self.deque.pop_front();
            self.head_seq += 1;
        }
    }

    fn compact_if_sparse(&mut self, kind_idx: u8, map: &mut CounterMap) {
        if self.pending == 0 {
            self.head_seq += self.deque.len() as u64;
            self.deque.clear();
            return;
        }
        self.pop_leading_tombstones();
        if self.deque.len() <= self.pending.saturating_mul(4).saturating_add(256) {
            return;
        }
        let mut write_idx = 0usize;
        for read_idx in 0..self.deque.len() {
            if self.deque[read_idx].event.is_some() {
                if write_idx != read_idx {
                    let va = self.deque[read_idx].gpu_va;
                    self.deque.swap(write_idx, read_idx);
                    if let Some(entry) = map.get_mut(&va) {
                        *entry = CounterEntry::Pending {
                            kind: kind_idx,
                            seq: self.head_seq + write_idx as u64,
                        };
                    }
                }
                write_idx += 1;
            }
        }
        self.deque.truncate(write_idx);
    }
}

struct CounterCacheInner {
    map: CounterMap,
    /// Per-kind FIFO deques of pending deferred writebacks. Each hardware
    /// counter stream drains strictly in O(1) FIFO order independent of other
    /// counter kinds.
    fifos: [KindFifo; COUNTER_KIND_COUNT],
    /// Bitmask of hardware counter stream kinds (`1u8 << k`) whose `fifos[k]`
    /// currently has pending entries or uncompacted tombstones, allowing
    /// [`CounterCache::drain_resolved_writebacks`] to skip empty `KindFifo`s
    /// immediately.
    nonempty_kind_mask: u8,
    /// Total number of live (non-tombstone) entries across all `fifos`.
    pending_writebacks: usize,
    /// Exact per-bit reference counts for [`CounterCache::live_event_bloom`],
    /// heap-allocated as `u16` (4 KiB, L1D-resident) saturating stickily at
    /// `u16::MAX` until the next empty reset (`live_events == 0`).
    bloom_counts: Box<[u16]>,
    /// Exact per-bit reference counts for the 64-bit 4 KiB-page bloom filter
    /// [`CounterCache::live_page_bloom`], saturating stickily at `u16::MAX`
    /// until `live_events == 0`.
    page_bloom_counts: [u16; PAGE_BLOOM_BITS],
    /// Set if any slot in `bloom_counts` or `page_bloom_counts` saturated at
    /// `u16::MAX`, triggering a full bloom clear once `live_events` returns to `0`.
    bloom_saturated: bool,
    /// Conservative minimum GPU VA among live `Some(CounterEvent)` entries
    /// (`u64::MAX` when empty; reset only when `live_events == 0`).
    min_live_va: u64,
    /// Conservative maximum GPU VA among live `Some(CounterEvent)` entries
    /// (`0` when empty; reset only when `live_events == 0`).
    max_live_va: u64,
    /// Bounded freelist of uniquely owned (`Arc::strong_count == 1`) unresolved
    /// counter events evicted by overwrite/cancel/unmap, deferred until the
    /// next sweep (or cap overflow) so in-flight render commands finish before
    /// `CounterEvent::recycle` attempts to return the allocation to its pool.
    deferred_recycle: VecDeque<Arc<dyn CounterEvent>>,
}

impl CounterCacheInner {
    fn new() -> Self {
        Self {
            map: CounterMap::default(),
            fifos: std::array::from_fn(|_| KindFifo::default()),
            nonempty_kind_mask: 0,
            pending_writebacks: 0,
            bloom_counts: vec![0u16; BLOOM_BITS].into_boxed_slice(),
            page_bloom_counts: [0u16; PAGE_BLOOM_BITS],
            bloom_saturated: false,
            min_live_va: u64::MAX,
            max_live_va: 0,
            deferred_recycle: VecDeque::new(),
        }
    }

    /// Parks `ev` in [`Self::deferred_recycle`] when uniquely owned
    /// (`Arc::strong_count == 1`) and still unresolved (`poll_result().is_none()`),
    /// returning any handle that should be recycled immediately AFTER releasing
    /// `CounterCache::items`.
    #[inline]
    fn defer_or_recycle(&mut self, ev: Arc<dyn CounterEvent>) -> Option<Arc<dyn CounterEvent>> {
        if Arc::strong_count(&ev) == 1 && ev.poll_result().is_none() {
            let evicted = if self.deferred_recycle.len() >= DEFERRED_RECYCLE_CAP {
                self.deferred_recycle.pop_front()
            } else {
                None
            };
            self.deferred_recycle.push_back(ev);
            evicted
        } else {
            Some(ev)
        }
    }

    /// Normalizes a counter kind index into `0..COUNTER_KIND_COUNT`.
    #[inline]
    const fn normalized_kind(kind_idx: u8) -> usize {
        let idx = kind_idx as usize;
        if idx < COUNTER_KIND_COUNT {
            idx
        } else {
            COUNTER_KIND_OTHER as usize
        }
    }

    /// Compacts `fifos[kind_idx]` if empty or sparse (`> 4x + 256` tombstones)
    /// and clears its bit in `nonempty_kind_mask` once drained.
    fn compact_kind_if_sparse(&mut self, kind_idx: usize) {
        self.fifos[kind_idx].compact_if_sparse(kind_idx as u8, &mut self.map);
        if self.fifos[kind_idx].pending == 0 && self.fifos[kind_idx].deque.is_empty() {
            self.nonempty_kind_mask &= !(1u8 << kind_idx);
        }
    }

    /// Compacts all per-kind FIFOs that are empty or sparse.
    fn compact_all_if_sparse(&mut self) {
        let mut mask = self.nonempty_kind_mask;
        while mask != 0 {
            let kind_idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            self.compact_kind_if_sparse(kind_idx);
        }
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.map.len()
    }
}

/// Polls a live pending writeback entry in a single vtable dispatch via
/// [`CounterEvent::poll_if_valid`], pushing its resolved payload into `ready`
/// when complete. Returns `true` if the entry should be removed (resolved or
/// invalidated).
#[inline]
fn poll_pending_writeback(
    entry: &PendingWriteEntry,
    ready: &mut Vec<ResolvedCounterWrite>,
) -> bool {
    let Some(ev) = entry.event.as_ref() else {
        return false;
    };
    match ev.poll_if_valid() {
        CounterPollState::Pending => false,
        CounterPollState::Ready(result) => {
            ready.push(ResolvedCounterWrite {
                gpu_va: entry.gpu_va,
                pa: entry.meta.pa,
                remap_gen: entry.meta.remap_gen,
                result,
                ticks: entry.meta.ticks,
            });
            true
        }
        CounterPollState::Invalid => true,
    }
}

/// Hash-indexed cache of GPU counter events and pending deferred writebacks
/// keyed by GPU virtual address.
///
/// Lookups, insertions, replacements, cancellations, and FIFO writeback drains
/// share a single mutex and map so registering a live hardware counter requires
/// one lock acquisition, one hash-map operation, and zero extra `Arc::clone`,
/// while draining resolved counters removes them in the same pass without a
/// second clear lock.
pub struct CounterCache {
    items: Mutex<CounterCacheInner>,
    /// Number of entries currently stored in `items` (updated under `items` lock).
    len: AtomicUsize,
    /// Number of entries in `items` with a live `Some(CounterEvent)` (updated under `items` lock).
    live_events: AtomicUsize,
    /// Lock-free fast-path flag indicating at least one pending deferred
    /// counter writeback exists in `items.fifos`.
    has_writebacks: AtomicBool,
    /// Last backend `resolved_counter_generation()` already swept by
    /// [`Self::drain_resolved_writebacks`] (`u64::MAX` = uninitialized or
    /// invalidated by a newly queued pre-resolved counter event).
    last_flushed_counter_gen: AtomicU64,
    /// Last backend `immediate_counter_generation()` already swept by
    /// [`Self::drain_resolved_writebacks`] (`u64::MAX` = uninitialized).
    /// When a kind's lane is unchanged, Phase 2 tail scanning behind an
    /// unresolved front entry in that kind's FIFO is skipped in `O(1)`.
    last_immediate_counter_gen: AtomicU64,
    /// Shared lock-free queue (plus overflow latch) of GPU VAs whose counter
    /// events resolved immediately out-of-band (including directly from
    /// `BatchStream` on `gal-render`), drained in `O(k)` without scanning
    /// pending FIFOs.
    immediate_ready: Arc<ImmediateCounterQueue>,
    /// Lock-free single-word 64-bit 4 KiB-page bloom filter covering all
    /// entries with a live `Some(CounterEvent)`, rejecting non-query payload
    /// pages in one cached `AtomicU64::load(Acquire)` with zero false negatives.
    live_page_bloom: AtomicU64,
    /// Lock-free 2048-bit (256 B) 1-hash VA bloom filter covering all entries
    /// in `items` with a live `Some(CounterEvent)` (exact per-bit refcounts
    /// kept under `items` lock).
    live_event_bloom: [AtomicU64; BLOOM_WORDS],
    /// Lock-free conservative minimum GPU VA among live `Some(CounterEvent)`
    /// entries (`u64::MAX` when none; reset only when `live_events == 0`).
    min_live_va: AtomicU64,
    /// Lock-free conservative maximum GPU VA among live `Some(CounterEvent)`
    /// entries (`0` when none; reset only when `live_events == 0`).
    max_live_va: AtomicU64,
    /// Monotonic generation bumped whenever a live hardware [`CounterEvent`] is
    /// inserted into `items`.
    event_insert_gen: AtomicU64,
}

impl CounterCache {
    /// Creates a new, empty counter cache.
    #[must_use]
    pub fn new() -> Self {
        Self {
            items: Mutex::new(CounterCacheInner::new()),
            len: AtomicUsize::new(0),
            live_events: AtomicUsize::new(0),
            has_writebacks: AtomicBool::new(false),
            last_flushed_counter_gen: AtomicU64::new(u64::MAX),
            last_immediate_counter_gen: AtomicU64::new(u64::MAX),
            immediate_ready: Arc::new(ImmediateCounterQueue::new(IMMEDIATE_READY_QUEUE_CAP)),
            live_page_bloom: AtomicU64::new(0),
            live_event_bloom: std::array::from_fn(|_| AtomicU64::new(0)),
            min_live_va: AtomicU64::new(u64::MAX),
            max_live_va: AtomicU64::new(0),
            event_insert_gen: AtomicU64::new(0),
        }
    }

    /// Returns `true` when the cache holds no entries (lock-free).
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len.load(Ordering::Acquire) == 0
    }

    /// Returns `true` when at least one entry holds a live hardware
    /// [`CounterEvent`] (lock-free).
    #[inline]
    #[must_use]
    pub fn has_live_events(&self) -> bool {
        self.live_events.load(Ordering::Acquire) != 0
    }

    /// Returns `true` when at least one pending deferred counter writeback is
    /// queued (lock-free).
    #[inline]
    #[must_use]
    pub fn has_pending_writebacks(&self) -> bool {
        self.has_writebacks.load(Ordering::Acquire)
    }

    /// Shared immediate-ready queue passed to threaded renderers so
    /// immediately-resolved counters enqueue their exact GPU VA in `O(1)`
    /// without triggering full Phase-2 FIFO tail scans.
    #[inline]
    #[must_use]
    pub(crate) const fn immediate_ready_notifier(&self) -> &Arc<ImmediateCounterQueue> {
        &self.immediate_ready
    }

    /// Records a GPU VA whose pending counter resolved immediately out-of-band
    /// so [`Self::drain_resolved_writebacks`] drains it in `O(1)` without
    /// scanning pending hardware FIFOs.
    #[inline]
    #[allow(dead_code)]
    pub(crate) fn notify_immediate_ready(&self, gpu_va: u64) {
        self.immediate_ready.push(gpu_va);
        self.last_flushed_counter_gen
            .store(u64::MAX, Ordering::Release);
    }

    /// Lock-free check for whether a sweep at `resolved_gen` has work to do.
    #[inline]
    #[must_use]
    pub(crate) fn needs_writeback_sweep(&self, resolved_gen: u64) -> bool {
        if !self.has_writebacks.load(Ordering::Acquire) {
            return false;
        }
        resolved_gen == u64::MAX
            || !self.immediate_ready.is_empty()
            || self.immediate_ready.has_overflow()
            || self.last_flushed_counter_gen.load(Ordering::Acquire) != resolved_gen
    }

    /// Monotonic counter bumped whenever a live hardware [`CounterEvent`] is
    /// inserted (lock-free).
    #[inline]
    #[must_use]
    pub fn event_insert_gen(&self) -> u64 {
        self.event_insert_gen.load(Ordering::Acquire)
    }

    /// Lock-free O(1) 4 KiB-page bloom + range + 2048-bit 1-hash VA bloom
    /// check indicating whether `gpu_va` may hold a live hardware
    /// [`CounterEvent`]. Guaranteed zero false negatives.
    #[inline]
    #[must_use]
    fn may_have_live_event(&self, gpu_va: u64) -> bool {
        let page_mask = self.live_page_bloom.load(Ordering::Acquire);
        if (page_mask & (1u64 << va_page_bloom_bit(gpu_va))) == 0 {
            return false;
        }
        if self.live_events.load(Ordering::Acquire) == 0 {
            return false;
        }
        if gpu_va < self.min_live_va.load(Ordering::Acquire)
            || gpu_va > self.max_live_va.load(Ordering::Acquire)
        {
            return false;
        }
        let h = va_bloom_hash(gpu_va);
        (self.live_event_bloom[h >> 6].load(Ordering::Acquire) & (1u64 << (h & 63))) != 0
    }

    /// Updates bloom bits, live VA bounds, and atomic counters when a live
    /// hardware counter transitions from absent to present at `gpu_va`.
    /// Caller must hold `self.items` lock (sole writer, so relaxed bloom/bound
    /// updates paired with a single `fence(Ordering::Release)` publish atomically).
    #[inline]
    fn record_live_va_added(&self, inner: &mut CounterCacheInner, gpu_va: u64) {
        let pb = va_page_bloom_bit(gpu_va);
        let cp = inner.page_bloom_counts[pb];
        let next_p = cp.saturating_add(1);
        inner.page_bloom_counts[pb] = next_p;
        if next_p == u16::MAX {
            inner.bloom_saturated = true;
        }
        let h = va_bloom_hash(gpu_va);
        let c = inner.bloom_counts[h];
        if c == 0 {
            let word = &self.live_event_bloom[h >> 6];
            word.store(
                word.load(Ordering::Relaxed) | (1u64 << (h & 63)),
                Ordering::Relaxed,
            );
        }
        let next = c.saturating_add(1);
        inner.bloom_counts[h] = next;
        if next == u16::MAX {
            inner.bloom_saturated = true;
        }
        if gpu_va < inner.min_live_va {
            inner.min_live_va = gpu_va;
            self.min_live_va.store(gpu_va, Ordering::Relaxed);
        }
        if gpu_va > inner.max_live_va {
            inner.max_live_va = gpu_va;
            self.max_live_va.store(gpu_va, Ordering::Relaxed);
        }
        let next_gen = self
            .event_insert_gen
            .load(Ordering::Relaxed)
            .wrapping_add(1);
        let next_live = self.live_events.load(Ordering::Relaxed) + 1;
        // Publish all relaxed bloom/range updates before exposing the page bit
        // and `live_events`/`event_insert_gen` to `Acquire` readers.
        std::sync::atomic::fence(Ordering::Release);
        if cp == 0 {
            self.live_page_bloom.store(
                self.live_page_bloom.load(Ordering::Relaxed) | (1u64 << pb),
                Ordering::Relaxed,
            );
        }
        self.event_insert_gen.store(next_gen, Ordering::Relaxed);
        self.live_events.store(next_live, Ordering::Relaxed);
    }

    /// Decrements the page bloom and single VA bloom refcounts for `gpu_va` and
    /// clears any bit that reached zero via `Ordering::Relaxed` (callers emit a
    /// single `fence(Ordering::Release)` before releasing `self.items` lock).
    /// Counts that saturated at `u16::MAX` stay sticky until the next empty reset.
    /// Caller must hold `self.items` lock.
    #[inline]
    fn clear_bloom_va(
        &self,
        bloom_counts: &mut [u16],
        page_bloom_counts: &mut [u16; PAGE_BLOOM_BITS],
        gpu_va: u64,
    ) {
        let pb = va_page_bloom_bit(gpu_va);
        let cp = page_bloom_counts[pb];
        if cp != u16::MAX && cp != 0 {
            let next = cp - 1;
            page_bloom_counts[pb] = next;
            if next == 0 {
                self.live_page_bloom.store(
                    self.live_page_bloom.load(Ordering::Relaxed) & !(1u64 << pb),
                    Ordering::Relaxed,
                );
            }
        }
        let h = va_bloom_hash(gpu_va);
        let c = bloom_counts[h];
        if c != u16::MAX && c != 0 {
            let next = c - 1;
            bloom_counts[h] = next;
            if next == 0 {
                let word = &self.live_event_bloom[h >> 6];
                word.store(
                    word.load(Ordering::Relaxed) & !(1u64 << (h & 63)),
                    Ordering::Relaxed,
                );
            }
        }
    }

    /// Clears every non-zero word in [`Self::live_event_bloom`] and
    /// [`Self::live_page_bloom`] with `Ordering::Relaxed` and zeroes only the
    /// corresponding refcount slots. Caller must hold `self.items` lock,
    /// guarantee zero live events remain, and emit `fence(Ordering::Release)`
    /// before unlocking.
    fn clear_all_bloom_locked(&self, inner: &mut CounterCacheInner) {
        self.live_page_bloom.store(0, Ordering::Relaxed);
        inner.page_bloom_counts.fill(0);
        for (w_idx, word) in self.live_event_bloom.iter().enumerate() {
            let mut bits = word.load(Ordering::Relaxed);
            if bits != 0 {
                word.store(0, Ordering::Relaxed);
                let base = w_idx << 6;
                while bits != 0 {
                    let b = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    inner.bloom_counts[base | b] = 0;
                }
            }
        }
        inner.bloom_saturated = false;
    }

    /// Updates bloom bits, live VA bounds, and atomic counters when a live
    /// hardware counter transitions from present to absent at `gpu_va`.
    /// Keeps `[min_live_va, max_live_va]` conservative while `live_events > 0`
    /// and resets bounds to `(u64::MAX, 0)` once the last live event leaves.
    /// Caller must hold `self.items` lock.
    #[inline]
    fn record_live_va_removed(&self, inner: &mut CounterCacheInner, gpu_va: u64) {
        self.clear_bloom_va(
            &mut inner.bloom_counts,
            &mut inner.page_bloom_counts,
            gpu_va,
        );
        let prev_live = self.live_events.load(Ordering::Relaxed);
        let new_live = prev_live - 1;
        if new_live == 0 {
            if inner.bloom_saturated {
                self.clear_all_bloom_locked(inner);
            }
            inner.min_live_va = u64::MAX;
            inner.max_live_va = 0;
            self.min_live_va.store(u64::MAX, Ordering::Relaxed);
            self.max_live_va.store(0, Ordering::Relaxed);
        }
        std::sync::atomic::fence(Ordering::Release);
        self.live_events.store(new_live, Ordering::Relaxed);
    }

    /// Decrements `live_events` for a batch removal and resets conservative VA
    /// bounds when the last live event has been removed, issuing a single
    /// `fence(Ordering::Release)` to publish all preceding relaxed bloom clears.
    /// Caller must hold `self.items` lock.
    #[inline]
    fn finish_batch_removals(&self, inner: &mut CounterCacheInner, removed_events: usize) {
        let prev_live = self.live_events.load(Ordering::Relaxed);
        let new_live = prev_live - removed_events;
        if new_live == 0 {
            if inner.bloom_saturated {
                self.clear_all_bloom_locked(inner);
            }
            inner.min_live_va = u64::MAX;
            inner.max_live_va = 0;
            self.min_live_va.store(u64::MAX, Ordering::Relaxed);
            self.max_live_va.store(0, Ordering::Relaxed);
        }
        std::sync::atomic::fence(Ordering::Release);
        self.live_events.store(new_live, Ordering::Relaxed);
    }

    /// Adds a new counter to the cache, or replaces an existing one at the
    /// same address in `O(1)` time (canceling any prior pending writeback at
    /// `gpu_va`).
    pub fn add_or_update(&self, gpu_va: u64, evt: Option<Arc<dyn CounterEvent>>) {
        let new_has_evt = evt.is_some();
        let mut inner = self.items.lock();
        let mut compact_kind: Option<usize> = None;
        let mut old_to_recycle: Option<Arc<dyn CounterEvent>> = None;
        let transition = {
            let CounterCacheInner {
                map,
                fifos,
                pending_writebacks,
                ..
            } = &mut *inner;
            match map.entry(gpu_va) {
                Entry::Occupied(mut occ) => {
                    let old_has_evt = match occ.get_mut() {
                        CounterEntry::EventOnly(old_opt) => {
                            let old = std::mem::replace(old_opt, evt);
                            if let Some(old_evt) = old {
                                old_evt.set_invalid(true);
                                old_to_recycle = Some(old_evt);
                                true
                            } else {
                                false
                            }
                        }
                        CounterEntry::Pending { kind, seq } => {
                            let k = usize::from(*kind);
                            if let Some(slot_idx) = fifos[k].idx(*seq) {
                                if let Some(old_evt) = fifos[k].take_slot_event(slot_idx) {
                                    old_evt.set_invalid(true);
                                    old_to_recycle = Some(old_evt);
                                }
                            }
                            *pending_writebacks -= 1;
                            if *pending_writebacks == 0 {
                                self.has_writebacks.store(false, Ordering::Release);
                            }
                            *occ.get_mut() = CounterEntry::EventOnly(evt);
                            compact_kind = Some(k);
                            true
                        }
                    };
                    (old_has_evt, new_has_evt)
                }
                Entry::Vacant(vac) => {
                    vac.insert(CounterEntry::EventOnly(evt));
                    self.len.store(map.len(), Ordering::Release);
                    (false, new_has_evt)
                }
            }
        };
        if let Some(k) = compact_kind {
            inner.compact_kind_if_sparse(k);
        }
        match transition {
            (false, true) => self.record_live_va_added(&mut inner, gpu_va),
            (true, true) => {
                let next_gen = self
                    .event_insert_gen
                    .load(Ordering::Relaxed)
                    .wrapping_add(1);
                self.event_insert_gen.store(next_gen, Ordering::Release);
            }
            (true, false) => self.record_live_va_removed(&mut inner, gpu_va),
            (false, false) => {}
        }
        if let Some(old) = old_to_recycle.take() {
            old_to_recycle = inner.defer_or_recycle(old);
        }
        drop(inner);
        if let Some(old) = old_to_recycle {
            old.recycle();
        }
    }

    /// Registers a live hardware [`CounterEvent`] together with its deferred
    /// guest writeback metadata under a single mutex lock and hash-map lookup
    /// with zero extra `Arc::clone`.
    ///
    /// Overwriting a distinct prior event at `gpu_va` marks it invalid and
    /// replaces its writeback in place (moving across per-kind FIFOs if
    /// `meta.kind_idx` changed). Re-attaching metadata for the exact same
    /// `Arc` (after [`Self::add_or_update`]) preserves the event without
    /// invalidating it.
    pub(crate) fn register_with_writeback(
        &self,
        gpu_va: u64,
        event: Arc<dyn CounterEvent>,
        meta: CounterWritebackMeta,
        check_ready: bool,
    ) {
        let new_k = CounterCacheInner::normalized_kind(meta.kind_idx);
        let new_k_u8 = new_k as u8;
        let mut inner = self.items.lock();
        let mut added_live = false;
        let mut bumped_insert_gen = false;
        let mut compact_kind: Option<usize> = None;
        let mut old_to_recycle: Option<Arc<dyn CounterEvent>> = None;
        let inserted_seq = {
            let CounterCacheInner {
                map,
                fifos,
                nonempty_kind_mask,
                pending_writebacks,
                ..
            } = &mut *inner;
            match map.entry(gpu_va) {
                Entry::Vacant(vac) => {
                    let seq = fifos[new_k].push(gpu_va, event, meta);
                    *nonempty_kind_mask |= 1u8 << new_k;
                    *pending_writebacks += 1;
                    vac.insert(CounterEntry::Pending {
                        kind: new_k_u8,
                        seq,
                    });
                    self.len.store(map.len(), Ordering::Release);
                    added_live = true;
                    Some(seq)
                }
                Entry::Occupied(mut occ) => match occ.get_mut() {
                    CounterEntry::Pending { kind, seq } => {
                        let old_k = usize::from(*kind);
                        let old_seq = *seq;
                        if old_k == new_k {
                            if let Some(slot_idx) = fifos[old_k].idx(old_seq) {
                                let same = fifos[old_k].deque[slot_idx]
                                    .event
                                    .as_ref()
                                    .is_some_and(|old| Arc::ptr_eq(old, &event));
                                if !same {
                                    if let Some(old) =
                                        fifos[old_k].deque[slot_idx].event.replace(event)
                                    {
                                        old.set_invalid(true);
                                        old_to_recycle = Some(old);
                                    }
                                    bumped_insert_gen = true;
                                }
                                fifos[old_k].deque[slot_idx].meta = meta;
                            }
                            Some(old_seq)
                        } else {
                            let old_ev = fifos[old_k]
                                .idx(old_seq)
                                .and_then(|idx| fifos[old_k].take_slot_event(idx));
                            let same = old_ev.as_ref().is_some_and(|old| Arc::ptr_eq(old, &event));
                            let ev_to_store = if same {
                                old_ev.unwrap_or(event)
                            } else {
                                if let Some(old) = old_ev {
                                    old.set_invalid(true);
                                    old_to_recycle = Some(old);
                                    bumped_insert_gen = true;
                                }
                                event
                            };
                            let new_seq = fifos[new_k].push(gpu_va, ev_to_store, meta);
                            *nonempty_kind_mask |= 1u8 << new_k;
                            *kind = new_k_u8;
                            *seq = new_seq;
                            compact_kind = Some(old_k);
                            Some(new_seq)
                        }
                    }
                    CounterEntry::EventOnly(old_opt) => {
                        let old_taken = old_opt.take();
                        let same = old_taken
                            .as_ref()
                            .is_some_and(|old| Arc::ptr_eq(old, &event));
                        let ev_to_store = if same {
                            old_taken.unwrap_or(event)
                        } else {
                            if let Some(old) = old_taken {
                                old.set_invalid(true);
                                old_to_recycle = Some(old);
                                bumped_insert_gen = true;
                            } else {
                                added_live = true;
                            }
                            event
                        };
                        let seq = fifos[new_k].push(gpu_va, ev_to_store, meta);
                        *nonempty_kind_mask |= 1u8 << new_k;
                        *pending_writebacks += 1;
                        *occ.get_mut() = CounterEntry::Pending {
                            kind: new_k_u8,
                            seq,
                        };
                        Some(seq)
                    }
                },
            }
        };
        let already_ready = check_ready
            && inserted_seq
                .and_then(|seq| inner.fifos[new_k].idx(seq))
                .and_then(|slot_idx| inner.fifos[new_k].deque[slot_idx].event.as_ref())
                .is_some_and(|ev| ev.poll_result().is_some());
        if let Some(k) = compact_kind {
            inner.compact_kind_if_sparse(k);
        }
        if added_live {
            self.record_live_va_added(&mut inner, gpu_va);
        } else if bumped_insert_gen {
            let next_gen = self
                .event_insert_gen
                .load(Ordering::Relaxed)
                .wrapping_add(1);
            self.event_insert_gen.store(next_gen, Ordering::Release);
        }
        if already_ready {
            self.immediate_ready.push(gpu_va);
        }
        self.has_writebacks.store(true, Ordering::Release);
        if let Some(old) = old_to_recycle.take() {
            old_to_recycle = inner.defer_or_recycle(old);
        }
        drop(inner);
        if let Some(old) = old_to_recycle {
            old.recycle();
        }
    }

    /// Invalidates and removes any live hardware counter event (and any
    /// attached pending writeback) at `gpu_va`.
    ///
    /// Uses a single lock acquisition and skips the lock entirely when no live
    /// events exist, `gpu_va` lies outside `[min_live_va, max_live_va]`, or the
    /// lock-free 2048-bit VA bloom filter rules out `gpu_va`.
    pub fn clear_event_if_present(&self, gpu_va: u64) {
        if !self.may_have_live_event(gpu_va) {
            return;
        }
        let mut inner = self.items.lock();
        let mut compact_kind: Option<usize> = None;
        let mut old_to_recycle: Option<Arc<dyn CounterEvent>> = None;
        let removed = {
            let CounterCacheInner {
                map,
                fifos,
                pending_writebacks,
                ..
            } = &mut *inner;
            if let Entry::Occupied(occ) = map.entry(gpu_va) {
                match *occ.get() {
                    CounterEntry::Pending { kind, seq } => {
                        let k = usize::from(kind);
                        occ.remove();
                        if let Some(slot_idx) = fifos[k].idx(seq) {
                            if let Some(old_evt) = fifos[k].take_slot_event(slot_idx) {
                                old_evt.set_invalid(true);
                                old_to_recycle = Some(old_evt);
                            }
                        }
                        *pending_writebacks -= 1;
                        if *pending_writebacks == 0 {
                            self.has_writebacks.store(false, Ordering::Release);
                        }
                        self.len.store(map.len(), Ordering::Release);
                        compact_kind = Some(k);
                        true
                    }
                    CounterEntry::EventOnly(Some(_)) => {
                        if let CounterEntry::EventOnly(Some(old_evt)) = occ.remove() {
                            old_evt.set_invalid(true);
                            old_to_recycle = Some(old_evt);
                        }
                        self.len.store(map.len(), Ordering::Release);
                        true
                    }
                    CounterEntry::EventOnly(None) => false,
                }
            } else {
                false
            }
        };
        if let Some(k) = compact_kind {
            inner.compact_kind_if_sparse(k);
        }
        if removed {
            self.record_live_va_removed(&mut inner, gpu_va);
        }
        if let Some(old) = old_to_recycle.take() {
            old_to_recycle = inner.defer_or_recycle(old);
        }
        drop(inner);
        if let Some(old) = old_to_recycle {
            old.recycle();
        }
    }

    /// Cancels and removes any pending deferred writeback (and its live event)
    /// at `gpu_va` under a single mutex lock.
    pub(crate) fn cancel_writeback(&self, gpu_va: u64) {
        if !self.has_writebacks.load(Ordering::Acquire) {
            return;
        }
        let mut inner = self.items.lock();
        let mut compact_kind: Option<usize> = None;
        let mut old_to_recycle: Option<Arc<dyn CounterEvent>> = None;
        let removed = {
            let CounterCacheInner {
                map,
                fifos,
                pending_writebacks,
                ..
            } = &mut *inner;
            if let Entry::Occupied(occ) = map.entry(gpu_va) {
                if let CounterEntry::Pending { kind, seq } = *occ.get() {
                    let k = usize::from(kind);
                    occ.remove();
                    if let Some(slot_idx) = fifos[k].idx(seq) {
                        old_to_recycle = fifos[k].take_slot_event(slot_idx);
                    }
                    *pending_writebacks -= 1;
                    if *pending_writebacks == 0 {
                        self.has_writebacks.store(false, Ordering::Release);
                    }
                    self.len.store(map.len(), Ordering::Release);
                    compact_kind = Some(k);
                    true
                } else {
                    false
                }
            } else {
                false
            }
        };
        if let Some(k) = compact_kind {
            inner.compact_kind_if_sparse(k);
        }
        if removed {
            self.record_live_va_removed(&mut inner, gpu_va);
        }
        if let Some(old) = old_to_recycle.take() {
            old_to_recycle = inner.defer_or_recycle(old);
        }
        drop(inner);
        if let Some(old) = old_to_recycle {
            old.recycle();
        }
    }

    /// Polls and removes a single pending counter writeback at `gpu_va` in
    /// `O(1)` time under one mutex lock, returning its resolved payload if
    /// ready (or dropping it silently if invalidated).
    pub(crate) fn take_resolved_writeback_at(&self, gpu_va: u64) -> Option<ResolvedCounterWrite> {
        if !self.has_writebacks.load(Ordering::Acquire) {
            return None;
        }
        let mut inner = self.items.lock();
        let mut compact_kind: Option<usize> = None;
        let mut resolved = None;
        let mut old_to_recycle: Option<Arc<dyn CounterEvent>> = None;
        {
            let CounterCacheInner {
                map,
                fifos,
                pending_writebacks,
                ..
            } = &mut *inner;
            if let Entry::Occupied(occ) = map.entry(gpu_va) {
                if let CounterEntry::Pending { kind, seq } = *occ.get() {
                    let k = usize::from(kind);
                    if let Some(idx) = fifos[k].idx(seq) {
                        let poll_state = fifos[k].deque[idx]
                            .event
                            .as_ref()
                            .map(|ev| ev.poll_if_valid());
                        match poll_state {
                            Some(CounterPollState::Invalid) => {
                                occ.remove();
                                old_to_recycle = fifos[k].take_slot_event(idx);
                                *pending_writebacks -= 1;
                                if *pending_writebacks == 0 {
                                    self.has_writebacks.store(false, Ordering::Release);
                                }
                                self.len.store(map.len(), Ordering::Release);
                                compact_kind = Some(k);
                            }
                            Some(CounterPollState::Ready(result)) => {
                                let meta = fifos[k].deque[idx].meta;
                                occ.remove();
                                old_to_recycle = fifos[k].take_slot_event(idx);
                                *pending_writebacks -= 1;
                                if *pending_writebacks == 0 {
                                    self.has_writebacks.store(false, Ordering::Release);
                                }
                                self.len.store(map.len(), Ordering::Release);
                                compact_kind = Some(k);
                                resolved = Some(ResolvedCounterWrite {
                                    gpu_va,
                                    pa: meta.pa,
                                    remap_gen: meta.remap_gen,
                                    result,
                                    ticks: meta.ticks,
                                });
                            }
                            Some(CounterPollState::Pending) | None => {}
                        }
                    }
                }
            }
        }
        if let Some(k) = compact_kind {
            inner.compact_kind_if_sparse(k);
            self.record_live_va_removed(&mut inner, gpu_va);
        }
        drop(inner);
        if let Some(old) = old_to_recycle {
            old.recycle();
        }
        resolved
    }

    /// Bulk-clears `inner.map`, both lock-free bloom filters, and all non-empty
    /// `KindFifo`s after a sweep drained every live entry (`inner.pending_writebacks == 0`).
    fn bulk_clear_drained(&self, inner: &mut CounterCacheInner, drained_vas: &[u64]) {
        inner.map.clear();
        self.live_page_bloom.store(0, Ordering::Relaxed);
        if drained_vas.len() <= 32 && !inner.bloom_saturated {
            for &va in drained_vas {
                inner.page_bloom_counts[va_page_bloom_bit(va)] = 0;
                let h = va_bloom_hash(va);
                inner.bloom_counts[h] = 0;
                let w = &self.live_event_bloom[h >> 6];
                if w.load(Ordering::Relaxed) != 0 {
                    w.store(0, Ordering::Relaxed);
                }
            }
        } else {
            self.clear_all_bloom_locked(inner);
        }
        let mut clear_mask = inner.nonempty_kind_mask;
        while clear_mask != 0 {
            let k = clear_mask.trailing_zeros() as usize;
            clear_mask &= clear_mask - 1;
            let fifo = &mut inner.fifos[k];
            if !fifo.deque.is_empty() {
                fifo.head_seq += fifo.deque.len() as u64;
                fifo.deque.clear();
            }
            fifo.pending = 0;
        }
        inner.nonempty_kind_mask = 0;
    }

    /// Drains all resolved (and drops all invalidated) pending writebacks across
    /// the 4 per-kind FIFOs under a single mutex acquisition:
    /// - Phase 0 pops any out-of-band immediate-ready keys from
    ///   [`Self::immediate_ready`] in `O(k)` via `map` lookup without scanning
    ///   pending FIFOs.
    /// - Phase 1 pops resolved front entries of each non-empty per-kind FIFO in
    ///   `O(1)` (`pop_front` + `head_seq += 1`) with zero mixed-kind stalls.
    /// - Phase 2 scans behind an unresolved front entry ONLY for a kind whose
    ///   own `immediate_gen` lane advanced (or on overflow / unknown gen),
    ///   tombstoning interior entries in-place and compacting only when sparse.
    /// - All drained `Arc<dyn CounterEvent>` handles are recycled AFTER
    ///   releasing `self.items.lock()`.
    pub(crate) fn drain_resolved_writebacks(
        &self,
        resolved_gen: u64,
        immediate_gen: u64,
        ready: &mut Vec<ResolvedCounterWrite>,
    ) {
        if !self.needs_writeback_sweep(resolved_gen) {
            return;
        }
        std::thread_local! {
            static DRAIN_DROP_SCRATCH: std::cell::RefCell<Vec<Arc<dyn CounterEvent>>> =
                const { std::cell::RefCell::new(Vec::new()) };
            static DRAIN_VA_SCRATCH: std::cell::RefCell<Vec<u64>> =
                const { std::cell::RefCell::new(Vec::new()) };
        }
        let mut to_drop = DRAIN_DROP_SCRATCH.with(|s| {
            s.try_borrow_mut()
                .map_or_else(|_| Vec::new(), |mut v| std::mem::take(&mut *v))
        });
        to_drop.clear();

        let mut inner = self.items.lock();
        let mut removed_events = 0usize;

        // Phase 0: O(k) drain of any out-of-band immediate-ready GPU VAs.
        // When every map entry is a pending writeback (no `EventOnly` entries),
        // defer per-key `map.remove` + bloom decrements so a full Phase-0 drain
        // (`pending_writebacks == 0`) bulk-clears `map`, both bloom filters,
        // and all `KindFifo`s in O(1) without per-item HashMap removes or
        // FIFO tombstones.
        let immediate_overflow = self.immediate_ready.take_overflow();
        let mut phase0_touched_kinds = 0u8;
        let phase0_all_pending_only = inner.map.len() == inner.pending_writebacks;
        let mut drained_vas = if phase0_all_pending_only {
            let mut v = DRAIN_VA_SCRATCH.with(|s| {
                s.try_borrow_mut()
                    .map_or_else(|_| Vec::new(), |mut slot| std::mem::take(&mut *slot))
            });
            v.clear();
            v
        } else {
            Vec::new()
        };
        let mut phase0_removed = 0usize;
        {
            let CounterCacheInner {
                map,
                fifos,
                pending_writebacks,
                bloom_counts,
                page_bloom_counts,
                ..
            } = &mut *inner;
            if phase0_all_pending_only {
                while let Some(va) = self.immediate_ready.pop() {
                    if let Some(&CounterEntry::Pending { kind, seq }) = map.get(&va) {
                        let k = usize::from(kind);
                        if let Some(slot_idx) = fifos[k].idx(seq) {
                            if poll_pending_writeback(&fifos[k].deque[slot_idx], ready) {
                                if let Some(ev) = fifos[k].take_slot_event(slot_idx) {
                                    to_drop.push(ev);
                                    *pending_writebacks -= 1;
                                }
                                drained_vas.push(va);
                                phase0_removed += 1;
                                phase0_touched_kinds |= 1u8 << k;
                            }
                        }
                    }
                }
            } else {
                while let Some(va) = self.immediate_ready.pop() {
                    if let Entry::Occupied(occ) = map.entry(va) {
                        if let CounterEntry::Pending { kind, seq } = *occ.get() {
                            let k = usize::from(kind);
                            if let Some(slot_idx) = fifos[k].idx(seq) {
                                if poll_pending_writeback(&fifos[k].deque[slot_idx], ready) {
                                    occ.remove();
                                    if let Some(ev) = fifos[k].take_slot_event(slot_idx) {
                                        to_drop.push(ev);
                                        *pending_writebacks -= 1;
                                    }
                                    self.clear_bloom_va(bloom_counts, page_bloom_counts, va);
                                    removed_events += 1;
                                    phase0_touched_kinds |= 1u8 << k;
                                }
                            }
                        }
                    }
                }
            }
        }
        if phase0_all_pending_only && phase0_removed != 0 {
            if inner.pending_writebacks == 0 && inner.map.len() == phase0_removed {
                self.bulk_clear_drained(&mut inner, &drained_vas);
                removed_events += phase0_removed;
                phase0_touched_kinds = 0;
            } else {
                for &va in &drained_vas {
                    if inner.map.remove(&va).is_some() {
                        let inner_ref = &mut *inner;
                        self.clear_bloom_va(
                            &mut inner_ref.bloom_counts,
                            &mut inner_ref.page_bloom_counts,
                            va,
                        );
                        removed_events += 1;
                    }
                }
            }
            drained_vas.clear();
        }

        // When only `immediate_ready` triggered this sweep (backend `resolved_gen`
        // is unchanged and `immediate_ready` did not overflow), Phase 0 already
        // drained every newly ready counter — skip polling all 4 `KindFifo` fronts.
        let skip_fifo_phases = resolved_gen != u64::MAX
            && resolved_gen == self.last_flushed_counter_gen.load(Ordering::Acquire)
            && !immediate_overflow;

        if skip_fifo_phases {
            let mut mask = phase0_touched_kinds;
            while mask != 0 {
                let k = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                inner.compact_kind_if_sparse(k);
            }
        } else {
            // Phase 1 + Phase 2 per independent hardware counter kind.
            // When every map entry is a pending writeback (no `EventOnly` entries),
            // defer per-key `map.remove` + bloom decrements so full drains clear
            // `inner.map` and `live_event_bloom` in bulk without 500 hash removes.
            let all_pending_only = inner.map.len() == inner.pending_writebacks;
            if all_pending_only && !phase0_all_pending_only {
                drained_vas = DRAIN_VA_SCRATCH.with(|s| {
                    s.try_borrow_mut()
                        .map_or_else(|_| Vec::new(), |mut slot| std::mem::take(&mut *slot))
                });
                drained_vas.clear();
            }
            let mut phase12_removed = 0usize;
            let mut touched_kinds = 0u8;
            let prev_immediate_gen = self.last_immediate_counter_gen.load(Ordering::Acquire);
            let mut active_kinds = inner.nonempty_kind_mask;
            while active_kinds != 0 {
                let k = active_kinds.trailing_zeros() as usize;
                active_kinds &= active_kinds - 1;
                if inner.fifos[k].pending == 0 {
                    if !inner.fifos[k].deque.is_empty() {
                        inner.fifos[k].head_seq += inner.fifos[k].deque.len() as u64;
                        inner.fifos[k].deque.clear();
                    }
                    inner.nonempty_kind_mask &= !(1u8 << k);
                    continue;
                }
                // Phase 1: O(1) front pop for resolved entries and leading tombstones.
                while let Some(front) = inner.fifos[k].deque.front() {
                    if front.event.is_none() {
                        inner.fifos[k].deque.pop_front();
                        inner.fifos[k].head_seq += 1;
                        continue;
                    }
                    if !poll_pending_writeback(front, ready) {
                        break;
                    }
                    if let Some(mut popped) = inner.fifos[k].deque.pop_front() {
                        inner.fifos[k].head_seq += 1;
                        inner.fifos[k].pending = inner.fifos[k].pending.saturating_sub(1);
                        inner.pending_writebacks -= 1;
                        touched_kinds |= 1u8 << k;
                        if let Some(ev) = popped.event.take() {
                            to_drop.push(ev);
                        }
                        if popped.still_in_map {
                            if all_pending_only {
                                drained_vas.push(popped.gpu_va);
                                phase12_removed += 1;
                            } else if inner.map.remove(&popped.gpu_va).is_some() {
                                let inner_ref = &mut *inner;
                                self.clear_bloom_va(
                                    &mut inner_ref.bloom_counts,
                                    &mut inner_ref.page_bloom_counts,
                                    popped.gpu_va,
                                );
                                removed_events += 1;
                            }
                        }
                    }
                }

                // Phase 2: In-place tombstoning behind an unresolved front entry
                // ONLY when this specific kind's immediate-counter lane changed
                // (or on overflow / unknown generation).
                let need_tail_scan = inner.fifos[k].deque.len() > 1
                    && (immediate_overflow
                        || resolved_gen == u64::MAX
                        || kind_immediate_changed(prev_immediate_gen, immediate_gen, k));
                if need_tail_scan {
                    for offset in 1..inner.fifos[k].deque.len() {
                        if !poll_pending_writeback(&inner.fifos[k].deque[offset], ready) {
                            continue;
                        }
                        let gpu_va = inner.fifos[k].deque[offset].gpu_va;
                        let was_in_map = inner.fifos[k].deque[offset].still_in_map;
                        if let Some(ev) = inner.fifos[k].take_slot_event(offset) {
                            to_drop.push(ev);
                            inner.pending_writebacks -= 1;
                            touched_kinds |= 1u8 << k;
                        }
                        if was_in_map {
                            if all_pending_only {
                                drained_vas.push(gpu_va);
                                phase12_removed += 1;
                            } else if inner.map.remove(&gpu_va).is_some() {
                                let inner_ref = &mut *inner;
                                self.clear_bloom_va(
                                    &mut inner_ref.bloom_counts,
                                    &mut inner_ref.page_bloom_counts,
                                    gpu_va,
                                );
                                removed_events += 1;
                            }
                        }
                    }
                }

                if !all_pending_only {
                    inner.compact_kind_if_sparse(k);
                } else if inner.fifos[k].pending == 0 && inner.fifos[k].deque.is_empty() {
                    inner.nonempty_kind_mask &= !(1u8 << k);
                }
            }

            if all_pending_only {
                if phase12_removed != 0
                    && inner.pending_writebacks == 0
                    && inner.map.len() == phase12_removed
                {
                    // Full-drain bulk clear: every live entry drained in this sweep.
                    self.bulk_clear_drained(&mut inner, &drained_vas);
                    removed_events += phase12_removed;
                } else {
                    for &va in &drained_vas {
                        if inner.map.remove(&va).is_some() {
                            let inner_ref = &mut *inner;
                            self.clear_bloom_va(
                                &mut inner_ref.bloom_counts,
                                &mut inner_ref.page_bloom_counts,
                                va,
                            );
                            removed_events += 1;
                        }
                    }
                    let mut mask = touched_kinds | phase0_touched_kinds;
                    while mask != 0 {
                        let k = mask.trailing_zeros() as usize;
                        mask &= mask - 1;
                        inner.compact_kind_if_sparse(k);
                    }
                }
            }
        }
        if drained_vas.capacity() > 0 && drained_vas.capacity() <= 4096 {
            drained_vas.clear();
            DRAIN_VA_SCRATCH.with(|s| {
                if let Ok(mut slot) = s.try_borrow_mut() {
                    *slot = drained_vas;
                }
            });
        }

        if !skip_fifo_phases && !inner.deferred_recycle.is_empty() {
            to_drop.extend(inner.deferred_recycle.drain(..));
        }
        if removed_events != 0 {
            self.finish_batch_removals(&mut inner, removed_events);
            self.len.store(inner.map.len(), Ordering::Relaxed);
        } else {
            std::sync::atomic::fence(Ordering::Release);
        }
        if inner.pending_writebacks == 0 {
            self.has_writebacks.store(false, Ordering::Relaxed);
        }
        if !skip_fifo_phases && resolved_gen != u64::MAX {
            self.last_flushed_counter_gen
                .store(resolved_gen, Ordering::Relaxed);
        }
        if !skip_fifo_phases && immediate_gen != u64::MAX {
            self.last_immediate_counter_gen
                .store(immediate_gen, Ordering::Relaxed);
        }
        drop(inner);

        while let Some(ev) = to_drop.pop() {
            ev.recycle();
        }
        if to_drop.capacity() <= 4096 {
            DRAIN_DROP_SCRATCH.with(|s| {
                if let Ok(mut slot) = s.try_borrow_mut() {
                    *slot = to_drop;
                }
            });
        }
    }

    /// Handles removal of counters written to a memory region being unmapped.
    pub fn memory_unmapped_handler(&self, e: &UnmapEventArgs) {
        self.remove_range(e.address, e.size);
    }

    /// Checks whether any counter value was written to `gpu_va`.
    #[must_use]
    pub fn contains(&self, gpu_va: u64) -> bool {
        if self.is_empty() {
            return false;
        }
        self.items.lock().map.contains_key(&gpu_va)
    }

    /// Flushes the counter event at `gpu_va` if one exists.
    ///
    /// Returns `true` if a counter was found (and flushed), `false` otherwise.
    #[must_use]
    pub fn find_and_flush(&self, gpu_va: u64) -> bool {
        if self.is_empty() {
            return false;
        }
        let found = {
            let inner = self.items.lock();
            inner.map.get(&gpu_va).map(|entry| match entry {
                CounterEntry::EventOnly(opt) => opt.clone(),
                CounterEntry::Pending { kind, seq } => {
                    let fifo = &inner.fifos[usize::from(*kind)];
                    fifo.idx(*seq)
                        .and_then(|idx| fifo.deque.get(idx))
                        .and_then(|e| e.event.clone())
                }
            })
        };
        if let Some(evt_opt) = found {
            if let Some(evt) = evt_opt {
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
        if !self.may_have_live_event(gpu_va) {
            return None;
        }
        let inner = self.items.lock();
        match inner.map.get(&gpu_va)? {
            CounterEntry::EventOnly(opt) => opt.clone(),
            CounterEntry::Pending { kind, seq } => {
                let fifo = &inner.fifos[usize::from(*kind)];
                fifo.idx(*seq)
                    .and_then(|idx| fifo.deque.get(idx))
                    .and_then(|e| e.event.clone())
            }
        }
    }

    /// Removes all entries whose address falls within `[gpu_va, gpu_va + size)`,
    /// marking their events as invalid and recycling any pending writebacks
    /// outside the mutex.
    fn remove_range(&self, gpu_va: u64, size: u64) {
        if size == 0 || self.is_empty() {
            return;
        }
        let mut inner = self.items.lock();
        if inner.map.is_empty() {
            return;
        }
        let mut removed_events = 0usize;
        let mut removed_writebacks = false;
        let mut to_drop: Vec<Arc<dyn CounterEvent>> = Vec::new();
        let map_len = {
            let CounterCacheInner {
                map,
                fifos,
                pending_writebacks,
                bloom_counts,
                page_bloom_counts,
                ..
            } = &mut *inner;
            map.retain(|&addr, entry| {
                if in_range(gpu_va, size, addr) {
                    let had_live = match entry {
                        CounterEntry::EventOnly(opt) => {
                            if let Some(e) = opt.take() {
                                e.set_invalid(true);
                                to_drop.push(e);
                                true
                            } else {
                                false
                            }
                        }
                        CounterEntry::Pending { kind, seq } => {
                            let k = usize::from(*kind);
                            if let Some(idx) = fifos[k].idx(*seq) {
                                if let Some(e) = fifos[k].take_slot_event(idx) {
                                    e.set_invalid(true);
                                    to_drop.push(e);
                                }
                            }
                            *pending_writebacks -= 1;
                            removed_writebacks = true;
                            true
                        }
                    };
                    if had_live {
                        self.clear_bloom_va(bloom_counts, page_bloom_counts, addr);
                        removed_events += 1;
                    }
                    false
                } else {
                    true
                }
            });
            if removed_writebacks && *pending_writebacks == 0 {
                self.has_writebacks.store(false, Ordering::Release);
            }
            map.len()
        };
        if removed_writebacks {
            inner.compact_all_if_sparse();
        }
        self.len.store(map_len, Ordering::Release);
        if removed_events != 0 {
            self.finish_batch_removals(&mut inner, removed_events);
        }
        let mut immediate_recycle: Vec<Arc<dyn CounterEvent>> = Vec::new();
        for ev in to_drop {
            if let Some(now) = inner.defer_or_recycle(ev) {
                immediate_recycle.push(now);
            }
        }
        drop(inner);
        for ev in immediate_recycle {
            ev.recycle();
        }
    }
}

impl Drop for CounterCache {
    fn drop(&mut self) {
        let deferred: Vec<Arc<dyn CounterEvent>> =
            self.items.get_mut().deferred_recycle.drain(..).collect();
        for ev in deferred {
            ev.recycle();
        }
    }
}

impl Default for CounterCache {
    fn default() -> Self {
        Self::new()
    }
}

/// Checks whether `addr` falls within `[start, start + size)` without overflow.
const fn in_range(start: u64, size: u64, addr: u64) -> bool {
    addr >= start && (addr - start) < size
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};

    /// Minimal counter event for testing.
    struct MockCounterEvent {
        invalid: AtomicBool,
        flushed: AtomicBool,
        ready: AtomicBool,
        result: AtomicU64,
    }

    impl MockCounterEvent {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                invalid: AtomicBool::new(false),
                flushed: AtomicBool::new(false),
                ready: AtomicBool::new(false),
                result: AtomicU64::new(0),
            })
        }

        fn with_result(value: u64) -> Arc<Self> {
            Arc::new(Self {
                invalid: AtomicBool::new(false),
                flushed: AtomicBool::new(false),
                ready: AtomicBool::new(true),
                result: AtomicU64::new(value),
            })
        }

        fn resolve(&self, value: u64) {
            self.result.store(value, Ordering::Release);
            self.ready.store(true, Ordering::Release);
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
            self.ready
                .load(Ordering::Acquire)
                .then(|| self.result.load(Ordering::Acquire))
        }
    }

    #[test]
    fn add_and_contains() {
        let cache = CounterCache::new();
        assert!(cache.is_empty());
        assert!(!cache.has_live_events());
        let evt = MockCounterEvent::new();
        cache.add_or_update(0x1000, Some(evt));
        assert!(!cache.is_empty());
        assert!(cache.has_live_events());
        assert!(cache.contains(0x1000));
        assert!(!cache.contains(0x2000));

        // Replacing with `None` clears `has_live_events` while keeping the slot.
        cache.add_or_update(0x1000, None);
        assert!(!cache.is_empty());
        assert!(!cache.has_live_events());
        assert!(cache.find_event(0x1000).is_none());

        // Replacing `None` with `Some` restores `has_live_events`, and unmap clears both.
        cache.add_or_update(0x1000, Some(MockCounterEvent::new()));
        assert!(cache.has_live_events());
        cache.memory_unmapped_handler(&UnmapEventArgs::new(0x1000, 0x1000));
        assert!(cache.is_empty());
        assert!(!cache.has_live_events());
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
    fn multiple_insertions_lookup_and_unified_drain() {
        let cache = CounterCache::new();
        let meta = CounterWritebackMeta {
            ticks: 10,
            pa: 0x2000,
            remap_gen: 1,
            kind_idx: COUNTER_KIND_SAMPLES_PASSED,
        };
        let evt1 = MockCounterEvent::with_result(11);
        let evt2 = MockCounterEvent::with_result(22);
        let evt3 = MockCounterEvent::with_result(33);
        cache.register_with_writeback(0x3000, Arc::clone(&evt3) as _, meta, false);
        cache.register_with_writeback(0x1000, Arc::clone(&evt1) as _, meta, false);
        cache.register_with_writeback(0x2000, Arc::clone(&evt2) as _, meta, false);
        assert_eq!(cache.items.lock().len(), 3);
        assert!(cache.contains(0x1000));
        assert!(cache.contains(0x2000));
        assert!(cache.contains(0x3000));

        // Point drain removes only `0x1000` without invalidating the resolved event.
        let one = cache
            .take_resolved_writeback_at(0x1000)
            .expect("0x1000 resolved");
        assert_eq!((one.gpu_va, one.result), (0x1000, 11));
        assert!(!cache.contains(0x1000));
        assert!(!evt1.invalid());
        assert_eq!(Arc::strong_count(&evt1), 1);

        // Batched FIFO drain releases the remaining entries in insertion order
        // under one lock without invalidating them.
        let mut ready = Vec::new();
        cache.drain_resolved_writebacks(u64::MAX, u64::MAX, &mut ready);
        let drained: Vec<(u64, u64)> = ready.iter().map(|r| (r.gpu_va, r.result)).collect();
        assert_eq!(drained, [(0x3000, 33), (0x2000, 22)]);
        assert!(cache.is_empty());
        assert!(!cache.has_live_events());
        assert!(!cache.has_pending_writebacks());
        assert!(!evt2.invalid());
        assert!(!evt3.invalid());
        assert_eq!(Arc::strong_count(&evt2), 1);
        assert_eq!(Arc::strong_count(&evt3), 1);
    }

    #[test]
    fn clear_event_if_present_invalidates_only_existing_event() {
        let cache = CounterCache::new();
        // Fast-path no-op when empty.
        cache.clear_event_if_present(0x1000);
        assert!(cache.is_empty());

        let evt = MockCounterEvent::new();
        cache.add_or_update(0x1000, Some(evt.clone()));
        assert!(cache.has_live_events());

        cache.clear_event_if_present(0x2000);
        assert!(cache.has_live_events());
        assert!(!evt.invalid());

        cache.clear_event_if_present(0x1000);
        assert!(evt.invalid());
        assert!(!cache.has_live_events());
        assert!(cache.find_event(0x1000).is_none());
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

    #[test]
    fn bloom_filter_tracks_lifecycle_without_false_negatives() {
        let bloom_is_empty = |cache: &CounterCache| {
            cache
                .live_event_bloom
                .iter()
                .all(|w| w.load(Ordering::Acquire) == 0)
        };

        let cache = CounterCache::new();
        assert!(bloom_is_empty(&cache));
        assert_eq!(cache.min_live_va.load(Ordering::Acquire), u64::MAX);
        assert_eq!(cache.max_live_va.load(Ordering::Acquire), 0);

        // Insert a live event at `va_a`, find a distinct `va_same_bit` sharing
        // the exact same 2048-bit bloom slot (testing refcounted collision
        // safety), plus an in-range `va_miss_in_range` and out-of-range VAs
        // (testing both range bounds and 2048-bit 1-hash bloom fast-skip).
        let va_a = 0x10_0000u64;
        let h_a = va_bloom_hash(va_a);
        let mut va_same_bit = va_a + 0x10;
        while va_bloom_hash(va_same_bit) != h_a {
            va_same_bit += 0x10;
        }
        let va_hi = va_same_bit + 0x1000;
        let h_hi = va_bloom_hash(va_hi);
        let mut va_miss_in_range = va_a + 0x10;
        while va_miss_in_range == va_same_bit || {
            let mh = va_bloom_hash(va_miss_in_range);
            mh == h_a || mh == h_hi
        } {
            va_miss_in_range += 0x10;
        }
        assert!(va_miss_in_range > va_a && va_miss_in_range < va_hi);

        let evt_a: Arc<dyn CounterEvent> = MockCounterEvent::new();
        let evt_b: Arc<dyn CounterEvent> = MockCounterEvent::new();
        let evt_hi: Arc<dyn CounterEvent> = MockCounterEvent::new();
        cache.add_or_update(va_a, Some(Arc::clone(&evt_a)));
        assert_eq!(cache.min_live_va.load(Ordering::Acquire), va_a);
        assert_eq!(cache.max_live_va.load(Ordering::Acquire), va_a);
        assert!(cache.may_have_live_event(va_a));
        assert!(!cache.may_have_live_event(va_a - 0x10));
        assert!(!cache.may_have_live_event(va_hi));
        assert_eq!(cache.event_insert_gen(), 1);

        // Inserting `va_same_bit` and `va_hi` widens `[min_live_va, max_live_va]`
        // and keeps `va_miss_in_range` filtered out by the 2-hash bloom.
        cache.add_or_update(va_same_bit, Some(Arc::clone(&evt_b)));
        cache.add_or_update(va_hi, Some(Arc::clone(&evt_hi)));
        assert_eq!(cache.min_live_va.load(Ordering::Acquire), va_a);
        assert_eq!(cache.max_live_va.load(Ordering::Acquire), va_hi);
        assert!(!cache.may_have_live_event(va_miss_in_range));
        assert_eq!(cache.event_insert_gen(), 3);

        cache.clear_event_if_present(va_miss_in_range);
        assert!(!evt_a.invalid());
        assert!(!evt_b.invalid());
        assert!(!evt_hi.invalid());

        // Clearing `va_a` (the current min) keeps `[min_live_va, max_live_va]`
        // conservative in O(1) without scanning `map`, while keeping the shared
        // `h1` bloom bit set for `va_same_bit`.
        cache.clear_event_if_present(va_a);
        assert!(evt_a.invalid());
        assert!(!evt_b.invalid());
        assert_eq!(cache.min_live_va.load(Ordering::Acquire), va_a);
        assert_eq!(cache.max_live_va.load(Ordering::Acquire), va_hi);
        assert!(
            cache.may_have_live_event(va_same_bit),
            "colliding live VA must keep bloom bit set after sibling clear"
        );
        assert!(cache.find_event(va_same_bit).is_some());

        // Clearing `va_hi` (the current max) keeps conservative bounds while
        // `va_same_bit` remains live, and removes `va_hi` from the map.
        cache.clear_event_if_present(va_hi);
        assert_eq!(cache.min_live_va.load(Ordering::Acquire), va_a);
        assert_eq!(cache.max_live_va.load(Ordering::Acquire), va_hi);
        assert!(cache.find_event(va_hi).is_none());

        // Clearing the final live event zeroes all bloom words and resets bounds.
        cache.clear_event_if_present(va_same_bit);
        assert!(bloom_is_empty(&cache));
        assert_eq!(cache.min_live_va.load(Ordering::Acquire), u64::MAX);
        assert_eq!(cache.max_live_va.load(Ordering::Acquire), 0);
        assert!(!cache.may_have_live_event(va_same_bit));

        // Re-inserting `va_a` restores bloom + bounds.
        let evt_c = MockCounterEvent::new();
        cache.add_or_update(va_a, Some(evt_c.clone()));
        assert!(cache.may_have_live_event(va_a));

        cache.clear_event_if_present(va_a);
        assert!(evt_c.invalid());
        assert!(bloom_is_empty(&cache));
        assert_eq!(cache.min_live_va.load(Ordering::Acquire), u64::MAX);
        assert_eq!(cache.max_live_va.load(Ordering::Acquire), 0);
    }

    #[test]
    fn conservative_live_va_bounds_reset_only_when_empty() {
        let cache = CounterCache::new();
        let count = 32u64;
        let events: Vec<(u64, Arc<MockCounterEvent>)> = (0..count)
            .map(|i| {
                let va = 0x10_0000 + i * 0x10;
                let evt = MockCounterEvent::new();
                cache.add_or_update(va, Some(Arc::clone(&evt) as _));
                (va, evt)
            })
            .collect();
        let min_va = events[0].0;
        let max_va = events[events.len() - 1].0;
        assert_eq!(cache.min_live_va.load(Ordering::Acquire), min_va);
        assert_eq!(cache.max_live_va.load(Ordering::Acquire), max_va);

        // Removing both extrema keeps conservative bounds in O(1) without
        // scanning the map while any live event remains.
        cache.clear_event_if_present(min_va);
        cache.clear_event_if_present(max_va);
        assert_eq!(cache.min_live_va.load(Ordering::Acquire), min_va);
        assert_eq!(cache.max_live_va.load(Ordering::Acquire), max_va);
        assert!(cache.may_have_live_event(events[1].0));

        // Draining the remaining events resets bounds to `(u64::MAX, 0)`.
        for (va, _) in &events[1..events.len() - 1] {
            cache.clear_event_if_present(*va);
        }
        assert_eq!(cache.min_live_va.load(Ordering::Acquire), u64::MAX);
        assert_eq!(cache.max_live_va.load(Ordering::Acquire), 0);
        assert!(!cache.has_live_events());
    }

    #[test]
    fn unified_writebacks_fifo_compaction_overwrite_unmap_and_strong_count() {
        let cache = CounterCache::new();
        let meta = |ticks: u64, pa: u64| CounterWritebackMeta {
            ticks,
            pa,
            remap_gen: 7,
            kind_idx: COUNTER_KIND_SAMPLES_PASSED,
        };

        let e0 = MockCounterEvent::new();
        let e1_old = MockCounterEvent::new();
        let e1_new = MockCounterEvent::new();
        let e2 = MockCounterEvent::new();
        let e3 = MockCounterEvent::new();

        cache.register_with_writeback(0x1000, Arc::clone(&e0) as _, meta(10, 0x2000), false);
        cache.register_with_writeback(0x1010, Arc::clone(&e1_old) as _, meta(20, 0x2010), false);
        cache.register_with_writeback(0x1020, Arc::clone(&e2) as _, meta(30, 0x2020), false);
        cache.register_with_writeback(0x1030, Arc::clone(&e3) as _, meta(40, 0x2030), false);

        // Single-owner storage: each event has strong_count == 2 (test + CounterCache).
        assert_eq!(Arc::strong_count(&e0), 2);
        assert_eq!(Arc::strong_count(&e1_old), 2);
        assert_eq!(Arc::strong_count(&e2), 2);
        assert_eq!(Arc::strong_count(&e3), 2);
        assert!(cache.has_pending_writebacks());

        // Overwriting `0x1010` invalidates `e1_old`, drops its strong_count to 1,
        // and replaces in place without growing `fifo`.
        cache.register_with_writeback(0x1010, Arc::clone(&e1_new) as _, meta(25, 0x2010), false);
        assert!(e1_old.invalid());
        assert_eq!(Arc::strong_count(&e1_old), 1);
        assert_eq!(Arc::strong_count(&e1_new), 2);
        assert_eq!(
            cache.items.lock().fifos[COUNTER_KIND_SAMPLES_PASSED as usize]
                .deque
                .len(),
            4
        );

        // Resolve `0x1000` and `0x1020`, leaving `0x1010` and `0x1030` in flight.
        e0.resolve(100);
        e2.resolve(200);
        let mut ready = Vec::new();
        cache.drain_resolved_writebacks(1, u64::MAX, &mut ready);
        let drained: Vec<(u64, u64, u64)> = ready
            .iter()
            .map(|r| (r.gpu_va, r.result, r.ticks))
            .collect();
        assert_eq!(drained, [(0x1000, 100, 10), (0x1020, 200, 30)]);
        assert_eq!(Arc::strong_count(&e0), 1);
        assert_eq!(Arc::strong_count(&e2), 1);
        assert!(!cache.contains(0x1000));
        assert!(!cache.contains(0x1020));

        // Front `0x1000` popped in O(1) (`head_seq == 1`), `0x1020` tombstoned
        // in-place without shifting `0x1030`, preserving FIFO order `[0x1010, 0x1030]`.
        {
            let inner = cache.items.lock();
            let sp = &inner.fifos[COUNTER_KIND_SAMPLES_PASSED as usize];
            assert_eq!(sp.head_seq, 1);
            assert!(sp.deque[1].event.is_none());
            let remaining_vas: Vec<u64> = sp
                .deque
                .iter()
                .filter(|e| e.event.is_some())
                .map(|e| e.gpu_va)
                .collect();
            assert_eq!(remaining_vas, [0x1010, 0x1030]);
            assert_eq!(inner.pending_writebacks, 2);
        }
        assert!(cache.find_event(0x1010).is_some());
        assert!(cache.find_event(0x1030).is_some());

        // Unmapping `[0x1000, 0x1020)` invalidates and immediately drops `e1_new`
        // (popping leading tombstones `[0x1010, 0x1020]` in O(1)!) while preserving `0x1030`.
        cache.memory_unmapped_handler(&UnmapEventArgs::new(0x1000, 0x20));
        assert!(e1_new.invalid());
        assert_eq!(Arc::strong_count(&e1_new), 1);
        assert!(!cache.contains(0x1010));
        assert!(cache.contains(0x1030));
        assert!(cache.has_pending_writebacks());
        {
            let inner = cache.items.lock();
            let sp = &inner.fifos[COUNTER_KIND_SAMPLES_PASSED as usize];
            assert_eq!(sp.head_seq, 3);
            assert_eq!(sp.deque.len(), 1);
        }

        // Resolve final entry `0x1030`, drain at bumped generation 2, and verify
        // full cleanup + conservative bounds reset.
        e3.resolve(300);
        ready.clear();
        cache.drain_resolved_writebacks(2, u64::MAX, &mut ready);
        assert_eq!(ready.len(), 1);
        assert_eq!(
            (ready[0].gpu_va, ready[0].result, ready[0].ticks),
            (0x1030, 300, 40)
        );
        assert_eq!(Arc::strong_count(&e3), 1);
        assert!(cache.is_empty());
        assert!(!cache.has_live_events());
        assert!(!cache.has_pending_writebacks());
        assert!(
            cache.items.lock().fifos[COUNTER_KIND_SAMPLES_PASSED as usize]
                .deque
                .is_empty()
        );
        assert_eq!(cache.min_live_va.load(Ordering::Acquire), u64::MAX);
        assert_eq!(cache.max_live_va.load(Ordering::Acquire), 0);
    }

    #[test]
    fn vecdeque_head_seq_drains_front_o1_tombstones_out_of_order_and_compacts_when_sparse() {
        let cache = Arc::new(CounterCache::new());
        let meta = CounterWritebackMeta {
            ticks: 1,
            pa: 0x2000,
            remap_gen: 1,
            kind_idx: COUNTER_KIND_SAMPLES_PASSED,
        };

        // Re-entrant recycle probe: proves `CounterEvent::recycle` always runs
        // AFTER `CounterCache::items` mutex has been released (would deadlock if locked).
        struct ReentrantRecycleEvent {
            cache: Arc<CounterCache>,
            recycled: Arc<AtomicUsize>,
        }
        impl CounterEvent for ReentrantRecycleEvent {
            fn invalid(&self) -> bool {
                false
            }
            fn set_invalid(&self, _: bool) {}
            fn reserve_for_host_access(&self) -> bool {
                false
            }
            fn flush(&self) {}
            fn poll_result(&self) -> Option<u64> {
                Some(99)
            }
            fn recycle(self: Arc<Self>) {
                // Acquire `cache.items.lock()` inside `recycle()` — deadlocks
                // immediately if `drain_resolved_writebacks` still held the lock!
                assert!(!self.cache.contains(0x9000));
                self.recycled.fetch_add(1, Ordering::Relaxed);
            }
        }
        let recycled_count = Arc::new(AtomicUsize::new(0));
        let keep_nonempty = MockCounterEvent::new();
        cache.register_with_writeback(
            0x9000,
            Arc::new(ReentrantRecycleEvent {
                cache: Arc::clone(&cache),
                recycled: Arc::clone(&recycled_count),
            }),
            meta,
            false,
        );
        // Keep one unresolved entry so `cache.contains(0x9000)` inside
        // `recycle()` must genuinely acquire `cache.items.lock()`.
        cache.register_with_writeback(0x9010, Arc::clone(&keep_nonempty) as _, meta, false);
        let mut ready = Vec::new();
        cache.drain_resolved_writebacks(1, u64::MAX, &mut ready);
        assert_eq!(ready.len(), 1);
        assert_eq!(ready[0].result, 99);
        assert_eq!(recycled_count.load(Ordering::Relaxed), 1);
        assert_eq!(
            cache.items.lock().fifos[COUNTER_KIND_SAMPLES_PASSED as usize].head_seq,
            1
        );
        keep_nonempty.resolve(1);
        ready.clear();
        cache.drain_resolved_writebacks(2, u64::MAX, &mut ready);
        assert_eq!(ready.len(), 1);
        assert!(cache.is_empty());

        // Register 300 entries; keep entry 0 unresolved while resolving 290
        // interior entries (1..=290) out of order. With 10 live entries and
        // 300 deque slots (`300 > 10 * 4 + 256 == 296`), sparse compaction fires
        // and keeps all remaining entries addressable by their updated seq.
        let mut events = Vec::with_capacity(300);
        for i in 0..300u64 {
            let ev = MockCounterEvent::new();
            cache.register_with_writeback(0x10_0000 + i * 0x10, Arc::clone(&ev) as _, meta, false);
            events.push(ev);
        }
        for ev in &events[1..=290] {
            ev.resolve(7);
        }
        ready.clear();
        cache.drain_resolved_writebacks(3, u64::MAX, &mut ready);
        assert_eq!(ready.len(), 290);
        {
            let inner = cache.items.lock();
            assert_eq!(inner.pending_writebacks, 10);
            assert_eq!(
                inner.fifos[COUNTER_KIND_SAMPLES_PASSED as usize]
                    .deque
                    .len(),
                10,
                "sparse compaction must shrink deque when > 4x + 256 tombstones accumulate"
            );
        }
        // Remaining live entries (0 and 291..300) remain lookupable & drainable in FIFO order.
        assert!(cache.find_event(0x10_0000).is_some());
        assert!(cache.find_event(0x10_0000 + 299 * 0x10).is_some());
        events[0].resolve(1000);
        for (idx, ev) in events[291..300].iter().enumerate() {
            ev.resolve(2000 + idx as u64);
        }
        ready.clear();
        cache.drain_resolved_writebacks(4, u64::MAX, &mut ready);
        assert_eq!(ready.len(), 10);
        assert_eq!(ready[0].result, 1000);
        assert_eq!(ready[9].result, 2008);
        assert!(cache.is_empty());
        assert!(!cache.has_pending_writebacks());
    }

    #[test]
    fn o1_fifo_drain_skips_tail_scan_unless_immediate_gen_changes_or_kinds_mix() {
        struct PollCountingEvent {
            polls: Arc<AtomicUsize>,
            ready: AtomicBool,
            result: AtomicU64,
        }
        impl PollCountingEvent {
            fn new(polls: Arc<AtomicUsize>) -> Arc<Self> {
                Arc::new(Self {
                    polls,
                    ready: AtomicBool::new(false),
                    result: AtomicU64::new(0),
                })
            }
            fn resolve(&self, val: u64) {
                self.result.store(val, Ordering::Release);
                self.ready.store(true, Ordering::Release);
            }
        }
        impl CounterEvent for PollCountingEvent {
            fn invalid(&self) -> bool {
                false
            }
            fn set_invalid(&self, _: bool) {}
            fn reserve_for_host_access(&self) -> bool {
                false
            }
            fn flush(&self) {}
            fn poll_result(&self) -> Option<u64> {
                self.polls.fetch_add(1, Ordering::Relaxed);
                self.ready
                    .load(Ordering::Acquire)
                    .then(|| self.result.load(Ordering::Acquire))
            }
        }

        let cache = CounterCache::new();
        let sp_meta = CounterWritebackMeta {
            ticks: 1,
            pa: 0x2000,
            remap_gen: 1,
            kind_idx: COUNTER_KIND_SAMPLES_PASSED,
        };
        let pg_meta = CounterWritebackMeta {
            ticks: 2,
            pa: 0x2000,
            remap_gen: 1,
            kind_idx: COUNTER_KIND_PRIMITIVES_GENERATED,
        };

        let polls = Arc::new(AtomicUsize::new(0));
        let mut sp_events = Vec::with_capacity(64);
        for i in 0..64u64 {
            let ev = PollCountingEvent::new(Arc::clone(&polls));
            cache.register_with_writeback(
                0x20_0000 + i * 0x10,
                Arc::clone(&ev) as _,
                sp_meta,
                false,
            );
            sp_events.push(ev);
        }

        // Initial sweep establishes `last_immediate_counter_gen = 5` (first sweep
        // scans tail because `prev_immediate_gen == u64::MAX`).
        let mut ready = Vec::new();
        cache.drain_resolved_writebacks(1, 5, &mut ready);
        assert!(ready.is_empty());
        assert_eq!(polls.swap(0, Ordering::Relaxed), 64);

        // Next sweep at bumped `resolved_gen = 2` with UNCHANGED `immediate_gen = 5`
        // and single-kind `SamplesPassed` FIFO MUST poll ONLY entry 0 (O(1) skip!).
        cache.drain_resolved_writebacks(2, 5, &mut ready);
        assert!(ready.is_empty());
        assert_eq!(
            polls.swap(0, Ordering::Relaxed),
            1,
            "single-kind FIFO with unchanged immediate_gen must not scan tail"
        );

        // Front entries pop in O(1) until the first unresolved entry (index 2),
        // touching ONLY indices 0, 1, 2 (3 polls total, zero tail scan of 3..64).
        sp_events[0].resolve(10);
        sp_events[1].resolve(20);
        cache.drain_resolved_writebacks(3, 5, &mut ready);
        assert_eq!(ready.len(), 2);
        assert_eq!(polls.swap(0, Ordering::Relaxed), 3);

        // An out-of-order immediate counter at index 40 resolves and bumps
        // `immediate_gen` (5 -> 6): Phase 2 MUST scan and drain index 40!
        ready.clear();
        sp_events[40].resolve(400);
        cache.drain_resolved_writebacks(4, 6, &mut ready);
        assert_eq!(ready.len(), 1);
        assert_eq!(ready[0].result, 400);
        assert_eq!(polls.swap(0, Ordering::Relaxed), 62);

        // Subsequent sweep with unchanged `immediate_gen = 6` returns to O(1).
        ready.clear();
        cache.drain_resolved_writebacks(5, 6, &mut ready);
        assert_eq!(polls.swap(0, Ordering::Relaxed), 1);

        // Adding a `PrimitivesGenerated` counter mixes kinds -> Phase 2 scans
        // and drains it even with unchanged `immediate_gen = 6`.
        let pg_ev = PollCountingEvent::new(Arc::clone(&polls));
        pg_ev.resolve(777);
        cache.register_with_writeback(0x30_0000, Arc::clone(&pg_ev) as _, pg_meta, false);
        cache.drain_resolved_writebacks(6, 6, &mut ready);
        assert_eq!(ready.len(), 1);
        assert_eq!(ready[0].result, 777);
        assert!(polls.swap(0, Ordering::Relaxed) > 1);

        // Once the `PrimitivesGenerated` entry has drained, only `SamplesPassed`
        // remains -> sweeps return to O(1)!
        ready.clear();
        cache.drain_resolved_writebacks(7, 6, &mut ready);
        assert_eq!(polls.swap(0, Ordering::Relaxed), 1);
    }

    #[test]
    fn per_kind_fifos_and_immediate_ready_queue_drain_o1_without_mixed_kind_stall() {
        struct PollCountingEvent {
            polls: Arc<AtomicUsize>,
            ready: AtomicBool,
            result: AtomicU64,
        }
        impl PollCountingEvent {
            fn new(polls: Arc<AtomicUsize>) -> Arc<Self> {
                Arc::new(Self {
                    polls,
                    ready: AtomicBool::new(false),
                    result: AtomicU64::new(0),
                })
            }
            fn resolve(&self, val: u64) {
                self.result.store(val, Ordering::Release);
                self.ready.store(true, Ordering::Release);
            }
        }
        impl CounterEvent for PollCountingEvent {
            fn invalid(&self) -> bool {
                false
            }
            fn set_invalid(&self, _: bool) {}
            fn reserve_for_host_access(&self) -> bool {
                false
            }
            fn flush(&self) {}
            fn poll_result(&self) -> Option<u64> {
                self.polls.fetch_add(1, Ordering::Relaxed);
                self.ready
                    .load(Ordering::Acquire)
                    .then(|| self.result.load(Ordering::Acquire))
            }
        }

        let cache = CounterCache::new();
        let sp_meta = CounterWritebackMeta {
            ticks: 1,
            pa: 0x2000,
            remap_gen: 1,
            kind_idx: COUNTER_KIND_SAMPLES_PASSED,
        };
        let pg_meta = CounterWritebackMeta {
            ticks: 2,
            pa: 0x3000,
            remap_gen: 1,
            kind_idx: COUNTER_KIND_PRIMITIVES_GENERATED,
        };

        let polls = Arc::new(AtomicUsize::new(0));
        let mut sp_events = Vec::with_capacity(64);
        for i in 0..64u64 {
            let ev = PollCountingEvent::new(Arc::clone(&polls));
            cache.register_with_writeback(
                0x40_0000 + i * 0x10,
                Arc::clone(&ev) as _,
                sp_meta,
                false,
            );
            sp_events.push(ev);
        }

        // Baseline sweep using packed immediate generation (`bit 63 == 1`).
        let mut ready = Vec::new();
        cache.drain_resolved_writebacks(1, PACKED_IMMEDIATE_TAG, &mut ready);
        assert!(ready.is_empty());
        assert_eq!(polls.swap(0, Ordering::Relaxed), 64);

        // Register a resolved `PrimitivesGenerated` counter AND bump ONLY the
        // `PrimitivesGenerated` lane (`1 << 16`): `SamplesPassed` MUST NOT
        // tail-scan (only 1 front poll on `SamplesPassed` + 1 pop on `PG` = 2)!
        let pg_ev = PollCountingEvent::new(Arc::clone(&polls));
        pg_ev.resolve(555);
        cache.register_with_writeback(0x50_0000, Arc::clone(&pg_ev) as _, pg_meta, false);
        let pg_lane_bumped = PACKED_IMMEDIATE_TAG | (1u64 << 16);
        cache.drain_resolved_writebacks(2, pg_lane_bumped, &mut ready);
        assert_eq!(ready.len(), 1);
        assert_eq!((ready[0].gpu_va, ready[0].result), (0x50_0000, 555));
        assert_eq!(
            polls.swap(0, Ordering::Relaxed),
            2,
            "mixed-kind drain must stay O(1) per kind with zero SamplesPassed tail scan"
        );

        // Out-of-order immediate-ready counter at index 40 notified via the
        // lock-free `immediate_ready` queue drains in O(1) (1 Phase-0 poll +
        // 1 Phase-1 front poll = 2 polls, zero 64-entry scan!).
        ready.clear();
        sp_events[40].resolve(888);
        cache.notify_immediate_ready(0x40_0000 + 40 * 0x10);
        cache.drain_resolved_writebacks(2, pg_lane_bumped, &mut ready);
        assert_eq!(ready.len(), 1);
        assert_eq!(
            (ready[0].gpu_va, ready[0].result),
            (0x40_0000 + 40 * 0x10, 888)
        );
        assert_eq!(
            polls.swap(0, Ordering::Relaxed),
            2,
            "immediate_ready queue must drain ready key in O(1) without scanning FIFO"
        );
    }

    #[test]
    fn immediate_ready_notifier_enqueues_exact_keys_and_overflow_falls_back_to_scan() {
        struct PollCountingEvent {
            polls: Arc<AtomicUsize>,
            ready: AtomicBool,
            result: AtomicU64,
        }
        impl PollCountingEvent {
            fn new(polls: Arc<AtomicUsize>) -> Arc<Self> {
                Arc::new(Self {
                    polls,
                    ready: AtomicBool::new(false),
                    result: AtomicU64::new(0),
                })
            }
            fn resolve(&self, val: u64) {
                self.result.store(val, Ordering::Release);
                self.ready.store(true, Ordering::Release);
            }
        }
        impl CounterEvent for PollCountingEvent {
            fn invalid(&self) -> bool {
                false
            }
            fn set_invalid(&self, _: bool) {}
            fn reserve_for_host_access(&self) -> bool {
                false
            }
            fn flush(&self) {}
            fn poll_result(&self) -> Option<u64> {
                self.polls.fetch_add(1, Ordering::Relaxed);
                self.ready
                    .load(Ordering::Acquire)
                    .then(|| self.result.load(Ordering::Acquire))
            }
        }

        let cache = CounterCache::new();
        let notifier = Arc::clone(cache.immediate_ready_notifier());
        let sp_meta = CounterWritebackMeta {
            ticks: 1,
            pa: 0x2000,
            remap_gen: 1,
            kind_idx: COUNTER_KIND_SAMPLES_PASSED,
        };
        let polls = Arc::new(AtomicUsize::new(0));
        let mut events = Vec::with_capacity(16);
        for i in 0..16u64 {
            let ev = PollCountingEvent::new(Arc::clone(&polls));
            cache.register_with_writeback(
                0x60_0000 + i * 0x10,
                Arc::clone(&ev) as _,
                sp_meta,
                false,
            );
            events.push(ev);
        }

        let mut ready = Vec::new();
        cache.drain_resolved_writebacks(1, PACKED_IMMEDIATE_TAG, &mut ready);
        assert!(ready.is_empty());
        assert_eq!(polls.swap(0, Ordering::Relaxed), 16);
        assert!(!cache.needs_writeback_sweep(1));

        // Pushing directly through the shared `ImmediateCounterQueue` wakes
        // `needs_writeback_sweep` even with unchanged `resolved_gen == 1` and
        // drains ONLY index 11 in Phase 0 (1 poll, zero Phase-1/Phase-2 FIFO polls!).
        events[11].resolve(1111);
        notifier.push(0x60_0000 + 11 * 0x10);
        assert!(cache.needs_writeback_sweep(1));
        cache.drain_resolved_writebacks(1, PACKED_IMMEDIATE_TAG, &mut ready);
        assert_eq!(ready.len(), 1);
        assert_eq!(
            (ready[0].gpu_va, ready[0].result),
            (0x60_0000 + 11 * 0x10, 1111)
        );
        assert_eq!(polls.swap(0, Ordering::Relaxed), 1);
        assert!(!cache.needs_writeback_sweep(1));

        // Overflowing the 256-slot `ImmediateCounterQueue` sets the overflow
        // latch and triggers a conservative Phase-2 scan that drains index 14.
        ready.clear();
        events[14].resolve(1414);
        for k in 0..=IMMEDIATE_READY_QUEUE_CAP as u64 {
            notifier.push(0x90_0000 + k * 0x10);
        }
        assert!(notifier.has_overflow());
        assert!(cache.needs_writeback_sweep(1));
        cache.drain_resolved_writebacks(1, PACKED_IMMEDIATE_TAG, &mut ready);
        assert_eq!(ready.len(), 1);
        assert_eq!(
            (ready[0].gpu_va, ready[0].result),
            (0x60_0000 + 14 * 0x10, 1414)
        );
        assert!(!notifier.has_overflow());
    }

    #[test]
    fn drain_resolved_writebacks_immediate_only_skips_fifos_and_bulk_clears() {
        struct PollCountingEvent {
            polls: Arc<AtomicUsize>,
            ready: AtomicBool,
            result: AtomicU64,
        }
        impl PollCountingEvent {
            fn new(polls: Arc<AtomicUsize>) -> Arc<Self> {
                Arc::new(Self {
                    polls,
                    ready: AtomicBool::new(false),
                    result: AtomicU64::new(0),
                })
            }
            fn resolve(&self, val: u64) {
                self.result.store(val, Ordering::Release);
                self.ready.store(true, Ordering::Release);
            }
        }
        impl CounterEvent for PollCountingEvent {
            fn invalid(&self) -> bool {
                false
            }
            fn set_invalid(&self, _: bool) {}
            fn reserve_for_host_access(&self) -> bool {
                false
            }
            fn flush(&self) {}
            fn poll_result(&self) -> Option<u64> {
                self.polls.fetch_add(1, Ordering::Relaxed);
                self.ready
                    .load(Ordering::Acquire)
                    .then(|| self.result.load(Ordering::Acquire))
            }
        }

        let cache = CounterCache::new();
        let notifier = Arc::clone(cache.immediate_ready_notifier());
        let polls = Arc::new(AtomicUsize::new(0));
        let mut all_events = Vec::new();
        // Populate all 4 counter kinds with 16 entries each (64 total > 32 bulk threshold).
        for kind_idx in [
            COUNTER_KIND_SAMPLES_PASSED,
            COUNTER_KIND_PRIMITIVES_GENERATED,
            COUNTER_KIND_TRANSFORM_FEEDBACK,
            COUNTER_KIND_OTHER,
        ] {
            let meta = CounterWritebackMeta {
                ticks: u64::from(kind_idx) + 1,
                pa: 0x2000,
                remap_gen: 1,
                kind_idx,
            };
            for i in 0..16u64 {
                let va = 0x10_0000 + u64::from(kind_idx) * 0x1000 + i * 0x10;
                let ev = PollCountingEvent::new(Arc::clone(&polls));
                cache.register_with_writeback(va, Arc::clone(&ev) as _, meta, false);
                all_events.push((va, ev));
            }
        }

        // Prime `last_flushed_counter_gen = 10`.
        let mut ready = Vec::new();
        cache.drain_resolved_writebacks(10, PACKED_IMMEDIATE_TAG, &mut ready);
        assert_eq!(ready.len(), 0);
        assert_eq!(polls.swap(0, Ordering::Relaxed), 64);

        // Notify ONE interior counter via `immediate_ready_notifier` with
        // unchanged `resolved_gen == 10`: Phase 0 polls ONLY that 1 entry and
        // skips polling all 4 `KindFifo` fronts completely!
        let target_va = all_events[25].0;
        all_events[25].1.resolve(4242);
        notifier.push(target_va);
        cache.drain_resolved_writebacks(10, PACKED_IMMEDIATE_TAG, &mut ready);
        assert_eq!(ready.len(), 1);
        assert_eq!((ready[0].gpu_va, ready[0].result), (target_va, 4242));
        assert_eq!(
            polls.swap(0, Ordering::Relaxed),
            1,
            "immediate-only sweep must skip Phase 1 and Phase 2 across all 4 kinds"
        );

        // Resolve all remaining 63 entries across all 4 kinds and sweep at bumped
        // `resolved_gen == 11`: exercises full-drain O(1) bulk clear (`> 32` entries).
        ready.clear();
        for (idx, (_, ev)) in all_events.iter().enumerate() {
            if idx != 25 {
                ev.resolve(1000 + idx as u64);
            }
        }
        cache.drain_resolved_writebacks(11, PACKED_IMMEDIATE_TAG, &mut ready);
        assert_eq!(ready.len(), 63);
        assert!(cache.is_empty());
        assert!(!cache.has_live_events());
        assert!(!cache.has_pending_writebacks());
        assert_eq!(cache.min_live_va.load(Ordering::Acquire), u64::MAX);
        assert_eq!(cache.max_live_va.load(Ordering::Acquire), 0);
        {
            let inner = cache.items.lock();
            assert_eq!(inner.map.len(), 0);
            assert_eq!(inner.pending_writebacks, 0);
            assert!(inner.bloom_counts.iter().all(|&c| c == 0));
            assert!(
                cache
                    .live_event_bloom
                    .iter()
                    .all(|w| w.load(Ordering::Acquire) == 0)
            );
            assert!(inner.fifos.iter().all(|f| f.deque.is_empty()));
        }
    }

    #[test]
    fn deferred_recycle_parks_unique_unresolved_evictions_and_preserves_flushed_gen() {
        struct RecycleTrackingEvent {
            invalid: AtomicBool,
            ready: AtomicBool,
            result: AtomicU64,
            recycled: Arc<AtomicUsize>,
        }
        impl RecycleTrackingEvent {
            fn new(recycled: Arc<AtomicUsize>, ready: bool, result: u64) -> Arc<Self> {
                Arc::new(Self {
                    invalid: AtomicBool::new(false),
                    ready: AtomicBool::new(ready),
                    result: AtomicU64::new(result),
                    recycled,
                })
            }
        }
        impl CounterEvent for RecycleTrackingEvent {
            fn invalid(&self) -> bool {
                self.invalid.load(Ordering::Relaxed)
            }
            fn set_invalid(&self, value: bool) {
                self.invalid.store(value, Ordering::Relaxed);
            }
            fn reserve_for_host_access(&self) -> bool {
                false
            }
            fn flush(&self) {}
            fn poll_result(&self) -> Option<u64> {
                self.ready
                    .load(Ordering::Acquire)
                    .then(|| self.result.load(Ordering::Acquire))
            }
            fn recycle(self: Arc<Self>) {
                self.recycled.fetch_add(1, Ordering::Relaxed);
            }
        }

        let cache = CounterCache::new();
        let recycled = Arc::new(AtomicUsize::new(0));
        let meta = CounterWritebackMeta {
            ticks: 1,
            pa: 0x2000,
            remap_gen: 1,
            kind_idx: COUNTER_KIND_SAMPLES_PASSED,
        };

        // Prime `last_flushed_counter_gen = 5`.
        let keep = MockCounterEvent::new();
        cache.register_with_writeback(0x1000, Arc::clone(&keep) as _, meta, false);
        let mut ready = Vec::new();
        cache.drain_resolved_writebacks(5, PACKED_IMMEDIATE_TAG, &mut ready);
        assert_eq!(cache.last_flushed_counter_gen.load(Ordering::Acquire), 5);

        // Registering a new counter with `check_ready = false` OR `check_ready = true`
        // must NOT reset `last_flushed_counter_gen` to `u64::MAX`.
        let unique_old = RecycleTrackingEvent::new(Arc::clone(&recycled), false, 0);
        cache.register_with_writeback(0x2000, unique_old, meta, false);
        assert_eq!(cache.last_flushed_counter_gen.load(Ordering::Acquire), 5);
        let pre_ready = RecycleTrackingEvent::new(Arc::clone(&recycled), true, 77);
        cache.register_with_writeback(0x3000, pre_ready, meta, true);
        assert_eq!(cache.last_flushed_counter_gen.load(Ordering::Acquire), 5);

        // Overwriting uniquely-owned unresolved `0x2000` defers its `recycle()`
        // into `deferred_recycle` instead of recycling immediately.
        let replacement = RecycleTrackingEvent::new(Arc::clone(&recycled), false, 0);
        cache.register_with_writeback(0x2000, replacement, meta, false);
        assert_eq!(recycled.load(Ordering::Relaxed), 0);
        assert_eq!(cache.items.lock().deferred_recycle.len(), 1);

        // Immediate-only sweep at unchanged `resolved_gen == 5` drains `0x3000`
        // via Phase 0 (recycling `pre_ready`), leaving deferred `unique_old` parked.
        ready.clear();
        cache.drain_resolved_writebacks(5, PACKED_IMMEDIATE_TAG, &mut ready);
        assert_eq!(ready.len(), 1);
        assert_eq!((ready[0].gpu_va, ready[0].result), (0x3000, 77));
        assert_eq!(recycled.load(Ordering::Relaxed), 1);
        assert_eq!(cache.items.lock().deferred_recycle.len(), 1);

        // Next full sweep at bumped `resolved_gen == 6` drains and recycles `unique_old`.
        ready.clear();
        cache.drain_resolved_writebacks(6, PACKED_IMMEDIATE_TAG, &mut ready);
        assert_eq!(recycled.load(Ordering::Relaxed), 2);
        assert!(cache.items.lock().deferred_recycle.is_empty());

        // Cap enforcement: overwriting `DEFERRED_RECYCLE_CAP + 4` unique
        // unresolved events retains at most `DEFERRED_RECYCLE_CAP` entries and
        // recycles the overflow immediately.
        for i in 0..(DEFERRED_RECYCLE_CAP + 4) {
            let ev = RecycleTrackingEvent::new(Arc::clone(&recycled), false, i as u64);
            cache.add_or_update(0x4000, Some(ev));
        }
        assert_eq!(
            cache.items.lock().deferred_recycle.len(),
            DEFERRED_RECYCLE_CAP
        );
        assert_eq!(recycled.load(Ordering::Relaxed), 2 + 3);

        // Dropping the cache recycles every remaining deferred event cleanly.
        drop(cache);
        assert_eq!(
            recycled.load(Ordering::Relaxed),
            2 + 3 + DEFERRED_RECYCLE_CAP
        );
    }

    #[test]
    fn live_page_bloom_rejects_disjoint_pages_and_clears_on_drain() {
        let cache = CounterCache::new();
        assert_eq!(cache.live_page_bloom.load(Ordering::Relaxed), 0);

        let ev = MockCounterEvent::new();
        let meta = CounterWritebackMeta {
            ticks: 1,
            pa: 0x2000,
            remap_gen: 0,
            kind_idx: 0,
        };
        let query_va = 0x1234_5000u64;
        cache.register_with_writeback(query_va, Arc::clone(&ev) as _, meta, false);
        assert!(cache.may_have_live_event(query_va));
        assert_ne!(cache.live_page_bloom.load(Ordering::Relaxed), 0);

        // A payload VA on a page hashing to a different 4 KiB-page bloom bit is
        // rejected lock-free without consulting `live_event_bloom` or `items`.
        let q_bit = va_page_bloom_bit(query_va);
        let mut disjoint_va = query_va + 0x1000;
        while va_page_bloom_bit(disjoint_va) == q_bit {
            disjoint_va += 0x1000;
        }
        assert!(!cache.may_have_live_event(disjoint_va));
        cache.clear_event_if_present(disjoint_va);
        assert!(cache.has_live_events());

        // Clearing the actual query VA clears the page bloom bit back to 0.
        cache.clear_event_if_present(query_va);
        assert_eq!(cache.live_page_bloom.load(Ordering::Relaxed), 0);
        assert!(!cache.may_have_live_event(query_va));
        assert!(!cache.has_live_events());
    }

    #[test]
    fn phase0_immediate_ready_full_drain_bulk_clears_map_bloom_and_fifos() {
        let cache = CounterCache::new();
        // Prime `last_flushed_counter_gen == 7` so subsequent Phase-0 sweeps
        // with `resolved_gen == 7` execute ONLY Phase 0 (`skip_fifo_phases == true`).
        let mut ready = Vec::new();
        let seed_va = 0x8000u64;
        let seed_ev = MockCounterEvent::with_result(1);
        cache.register_with_writeback(
            seed_va,
            Arc::clone(&seed_ev) as _,
            CounterWritebackMeta {
                ticks: 10,
                pa: 0x1000,
                remap_gen: 0,
                kind_idx: COUNTER_KIND_SAMPLES_PASSED,
            },
            false,
        );
        cache.drain_resolved_writebacks(7, PACKED_IMMEDIATE_TAG, &mut ready);
        assert_eq!(ready.len(), 1);
        assert!(cache.is_empty());

        // 1) Large (> 32 entries) immediate-ready batch across multiple kinds,
        //    plus a duplicate VA push into `immediate_ready`: Phase 0 drains
        //    all 48 entries and bulk-clears `map`, both blooms, and all FIFOs.
        ready.clear();
        for i in 0..48u64 {
            let va = 0x10_0000 + i * 0x100;
            let ev = MockCounterEvent::with_result(100 + i);
            let kind = (i % 3) as u8;
            cache.register_with_writeback(
                va,
                Arc::clone(&ev) as _,
                CounterWritebackMeta {
                    ticks: 20 + i,
                    pa: 0x20_0000 + i * 0x100,
                    remap_gen: 0,
                    kind_idx: kind,
                },
                true,
            );
            if i == 5 {
                // Duplicate immediate-ready notification must not double-drain.
                cache.immediate_ready_notifier().push(va);
            }
        }
        cache.drain_resolved_writebacks(7, PACKED_IMMEDIATE_TAG, &mut ready);
        assert_eq!(ready.len(), 48);
        assert!(cache.is_empty());
        assert!(!cache.has_live_events());
        assert!(!cache.has_pending_writebacks());
        assert_eq!(cache.live_page_bloom.load(Ordering::Relaxed), 0);
        assert!(
            cache
                .live_event_bloom
                .iter()
                .all(|w| w.load(Ordering::Relaxed) == 0)
        );
        {
            let inner = cache.items.lock();
            assert!(inner.map.is_empty());
            assert_eq!(inner.nonempty_kind_mask, 0);
            assert!(
                inner
                    .fifos
                    .iter()
                    .all(|f| f.deque.is_empty() && f.pending == 0)
            );
            assert!(inner.bloom_counts.iter().all(|&c| c == 0));
            assert!(inner.page_bloom_counts.iter().all(|&c| c == 0));
        }

        // 2) Partial Phase-0 drain leaves unresolved entries intact; draining
        //    the remaining entries via Phase 0 bulk-clears cleanly afterwards.
        ready.clear();
        let ev_a = MockCounterEvent::with_result(11);
        let ev_b = MockCounterEvent::new();
        let ev_c = MockCounterEvent::with_result(33);
        for (va, ev, kind) in [
            (
                0x20_0000u64,
                Arc::clone(&ev_a) as Arc<dyn CounterEvent>,
                0u8,
            ),
            (
                0x20_1000u64,
                Arc::clone(&ev_b) as Arc<dyn CounterEvent>,
                1u8,
            ),
            (
                0x20_2000u64,
                Arc::clone(&ev_c) as Arc<dyn CounterEvent>,
                2u8,
            ),
        ] {
            cache.register_with_writeback(
                va,
                ev,
                CounterWritebackMeta {
                    ticks: 50,
                    pa: va,
                    remap_gen: 0,
                    kind_idx: kind,
                },
                true,
            );
        }
        cache.drain_resolved_writebacks(7, PACKED_IMMEDIATE_TAG, &mut ready);
        assert_eq!(ready.len(), 2);
        assert!(cache.has_live_events());
        assert!(cache.has_pending_writebacks());
        assert!(cache.contains(0x20_1000));

        ready.clear();
        ev_b.resolve(22);
        cache.immediate_ready_notifier().push(0x20_1000);
        cache.drain_resolved_writebacks(7, PACKED_IMMEDIATE_TAG, &mut ready);
        assert_eq!(ready.len(), 1);
        assert_eq!((ready[0].gpu_va, ready[0].result), (0x20_1000, 22));
        assert!(cache.is_empty());
        assert!(!cache.has_live_events());
        assert!(!cache.has_pending_writebacks());
        assert_eq!(cache.live_page_bloom.load(Ordering::Relaxed), 0);
        assert_eq!(cache.items.lock().nonempty_kind_mask, 0);
    }

    #[test]
    fn bloom_2048bit_insert_collision_remove_and_poll_if_valid_single_dispatch() {
        struct PollIfValidCountingEvent {
            invalid: AtomicBool,
            ready: AtomicBool,
            result: AtomicU64,
            poll_if_valid_calls: Arc<AtomicUsize>,
        }
        impl PollIfValidCountingEvent {
            fn new(poll_if_valid_calls: Arc<AtomicUsize>) -> Arc<Self> {
                Arc::new(Self {
                    invalid: AtomicBool::new(false),
                    ready: AtomicBool::new(false),
                    result: AtomicU64::new(0),
                    poll_if_valid_calls,
                })
            }
            fn resolve(&self, val: u64) {
                self.result.store(val, Ordering::Release);
                self.ready.store(true, Ordering::Release);
            }
        }
        impl CounterEvent for PollIfValidCountingEvent {
            fn invalid(&self) -> bool {
                self.invalid.load(Ordering::Relaxed)
            }
            fn set_invalid(&self, value: bool) {
                self.invalid.store(value, Ordering::Relaxed);
            }
            fn reserve_for_host_access(&self) -> bool {
                false
            }
            fn flush(&self) {}
            fn poll_result(&self) -> Option<u64> {
                self.ready
                    .load(Ordering::Acquire)
                    .then(|| self.result.load(Ordering::Acquire))
            }
            fn poll_if_valid(&self) -> CounterPollState {
                self.poll_if_valid_calls.fetch_add(1, Ordering::Relaxed);
                if self.invalid.load(Ordering::Relaxed) {
                    CounterPollState::Invalid
                } else if self.ready.load(Ordering::Acquire) {
                    CounterPollState::Ready(self.result.load(Ordering::Acquire))
                } else {
                    CounterPollState::Pending
                }
            }
        }

        assert_eq!(BLOOM_WORDS, 32);
        assert_eq!(BLOOM_BITS, 2048);

        let cache = CounterCache::new();
        assert_eq!(cache.live_event_bloom.len(), 32);
        assert_eq!(cache.items.lock().bloom_counts.len(), 2048);

        // Find two distinct VAs on the same 4 KiB page that collide on the
        // 2048-bit single-hash bloom slot, plus a third VA on the same page
        // mapping to a different bloom slot.
        let va0 = 0x40_0000u64;
        let h0 = va_bloom_hash(va0);
        let mut va_collide = va0 + 0x10;
        while va_bloom_hash(va_collide) != h0 {
            va_collide += 0x10;
        }
        let mut va_other = va0 + 0x10;
        while va_bloom_hash(va_other) == h0 {
            va_other += 0x10;
        }

        let meta = CounterWritebackMeta {
            ticks: 10,
            pa: 0x1000,
            remap_gen: 1,
            kind_idx: COUNTER_KIND_SAMPLES_PASSED,
        };
        let calls = Arc::new(AtomicUsize::new(0));
        let ev0 = PollIfValidCountingEvent::new(Arc::clone(&calls));
        let ev1 = PollIfValidCountingEvent::new(Arc::clone(&calls));
        let ev_inv = PollIfValidCountingEvent::new(Arc::clone(&calls));

        cache.register_with_writeback(va0, Arc::clone(&ev0) as _, meta, false);
        assert_eq!(cache.items.lock().bloom_counts[h0], 1);
        assert!(cache.may_have_live_event(va0));
        assert!(
            !cache.may_have_live_event(va_other),
            "different 2048-bit bloom slot must reject lock-free even on same page"
        );

        // Colliding insert bumps refcount to 2.
        cache.register_with_writeback(va_collide, Arc::clone(&ev1) as _, meta, false);
        assert_eq!(cache.items.lock().bloom_counts[h0], 2);

        // Removing the first colliding VA decrements refcount to 1 and keeps bit set.
        cache.clear_event_if_present(va0);
        assert_eq!(cache.items.lock().bloom_counts[h0], 1);
        assert_ne!(
            cache.live_event_bloom[h0 >> 6].load(Ordering::Acquire) & (1u64 << (h0 & 63)),
            0
        );
        assert!(cache.may_have_live_event(va_collide));

        // Add an invalidated entry and resolve `ev1`; verify `poll_pending_writeback`
        // dispatches through `poll_if_valid` once per polled entry.
        ev_inv.set_invalid(true);
        cache.register_with_writeback(va_other, Arc::clone(&ev_inv) as _, meta, false);
        ev1.resolve(777);
        let mut ready = Vec::new();
        cache.drain_resolved_writebacks(1, PACKED_IMMEDIATE_TAG, &mut ready);
        assert_eq!(ready.len(), 1);
        assert_eq!((ready[0].gpu_va, ready[0].result), (va_collide, 777));
        assert_eq!(calls.load(Ordering::Relaxed), 2);
        assert!(cache.is_empty());
        assert_eq!(cache.items.lock().bloom_counts[h0], 0);
        assert_eq!(cache.live_event_bloom[h0 >> 6].load(Ordering::Acquire), 0);
    }
}
