// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! GPU-modified buffer range tracking.
//!
//! Tracks which byte ranges within a buffer have been modified by the GPU.
//! These ranges cannot be updated from CPU until a sync point is reached.
//! At sync, write tracking fires, waits for GPU sync, and flushes data back.
//!
//! Corresponds to C# `Ryujinx.Graphics.Gpu.Memory.BufferModifiedRangeList`.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Weak};

use parking_lot::{Condvar, Mutex, RwLock};

use super::buffer_migration::{BufferFlushAction, BufferMigration, BufferMigrationSpan};

// ---------------------------------------------------------------------------
// BufferModifiedRange
// ---------------------------------------------------------------------------

/// A range within a buffer that has been modified by the GPU.
#[derive(Clone)]
pub struct BufferModifiedRange {
    /// Start address in guest memory.
    pub address: u64,
    /// Size in bytes.
    pub size: u64,
    /// GPU sync number at the time of last modification.
    pub sync_number: u64,
    /// Index of the parent range list that originally owned this range.
    /// Used during migration to identify the source.
    pub parent_id: u64,
}

impl BufferModifiedRange {
    /// End address of this range.
    #[must_use]
    pub const fn end_address(&self) -> u64 {
        self.address + self.size
    }

    /// Check if this range overlaps `[address, end_address)`.
    #[must_use]
    pub const fn overlaps_with(&self, address: u64, end_address: u64) -> bool {
        self.address < end_address && address < self.end_address()
    }
}

// ---------------------------------------------------------------------------
// InFlightFlushes
// ---------------------------------------------------------------------------

/// Write-backs that already left the range list but whose bytes have not
/// reached guest memory yet.
///
/// Flushes run without holding the range list lock, so between removing a range
/// and writing its bytes guest memory is stale while the list no longer says
/// so. Anyone about to read, upload or overwrite that guest memory waits here.
#[derive(Default)]
struct InFlightFlushes {
    /// Mirror of `spans.len()`, keeping the idle case lock-free.
    count: AtomicUsize,
    /// `(first address, end address)` of each pending write-back.
    spans: Mutex<Vec<(u64, u64)>>,
    /// Signalled whenever write-backs land.
    landed: Condvar,
}

impl InFlightFlushes {
    /// Record `(address, size)` write-backs until the returned guard drops.
    ///
    /// Must be called before releasing the range list lock under which the
    /// ranges were removed, so whoever sees them gone also sees them here.
    fn begin(&self, flushes: &[(u64, u64)]) -> InFlightGuard<'_> {
        let flushes: Vec<(u64, u64)> = flushes
            .iter()
            .map(|&(address, size)| (address, address.saturating_add(size)))
            .collect();
        let mut spans = self.spans.lock();
        spans.extend_from_slice(&flushes);
        self.count.store(spans.len(), Ordering::Release);
        drop(spans);
        InFlightGuard {
            owner: self,
            flushes,
        }
    }

    /// Whether any write-back is currently in flight.
    #[inline]
    fn has_any(&self) -> bool {
        self.count.load(Ordering::Acquire) != 0
    }

    /// Whether a pending write-back overlaps `[address, end_address)`.
    fn overlaps(&self, address: u64, end_address: u64) -> bool {
        self.has_any() && Self::any_overlap(&self.spans.lock(), address, end_address)
    }

    /// Block until no pending write-back overlaps `[address, end_address)`.
    fn wait(&self, address: u64, end_address: u64) {
        if !self.has_any() {
            return;
        }
        let mut spans = self.spans.lock();
        while Self::any_overlap(&spans, address, end_address) {
            self.landed.wait(&mut spans);
        }
    }

    fn any_overlap(spans: &[(u64, u64)], address: u64, end_address: u64) -> bool {
        spans
            .iter()
            .any(|&(start, end)| start < end_address && address < end)
    }
}

/// Keeps write-backs listed in [`InFlightFlushes`] while they run.
struct InFlightGuard<'a> {
    owner: &'a InFlightFlushes,
    flushes: Vec<(u64, u64)>,
}

impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        let mut spans = self.owner.spans.lock();
        for flush in &self.flushes {
            if let Some(index) = spans.iter().position(|span| span == flush) {
                spans.swap_remove(index);
            }
        }
        self.owner.count.store(spans.len(), Ordering::Release);
        drop(spans);
        self.owner.landed.notify_all();
    }
}

// ---------------------------------------------------------------------------
// BufferModifiedRangeList
// ---------------------------------------------------------------------------

/// Number of direct-mapped lock-free entries caching recently signaled
/// `(sync_number, address, size)` tuples so repeat GPU writes to the same
/// SSBO subranges within one sync skip the `ranges` write lock.
const SIG_CACHE_SLOTS: usize = 8;

/// Single seqlock-guarded entry in [`BufferModifiedRangeList::sig_cache`].
struct SigCacheEntry {
    seq: AtomicU64,
    sync: AtomicU64,
    address: AtomicU64,
    size: AtomicU64,
}

impl SigCacheEntry {
    const fn empty() -> Self {
        Self {
            seq: AtomicU64::new(0),
            sync: AtomicU64::new(u64::MAX),
            address: AtomicU64::new(0),
            size: AtomicU64::new(0),
        }
    }
}

/// Result of probing GPU-modified ranges and in-flight write-backs for
/// sub-page guest-fault emulation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubPageRangeState {
    /// No range in the guarded region is newer than `completed_sync`, no
    /// write-back is in flight on it, and the accessed bytes are disjoint.
    AllCompletedDisjoint,
    /// No range in the guarded region is newer than `completed_sync` and no
    /// write-back is in flight on it, but the accessed bytes overlap an
    /// unflushed completed range.
    AllCompletedHit,
    /// Uncompleted GPU work exists on the guarded region, and the accessed
    /// bytes do not overlap any modified range or in-flight write-back.
    Disjoint,
    /// Uncompleted GPU work exists elsewhere on the guarded region, but every
    /// modified range overlapping the accessed bytes is already complete
    /// (`<= completed_sync`) with no overlapping in-flight write-back.
    HitCompletedOnDirtyPage,
    /// Uncompleted GPU work exists elsewhere on the guarded region at a
    /// strictly newer sync than the newest modified range overlapping the
    /// accessed bytes, with no overlapping in-flight write-back.
    HitEarlierSyncOnDirtyPage,
    /// Uncompleted GPU work exists on the guarded region, and the accessed
    /// bytes overlap a modified range at the region's newest sync with no
    /// overlapping in-flight write-back.
    HitNoInFlight,
    /// The accessed bytes overlap an in-flight write-back (or the list was
    /// superseded without a live migration target).
    HitInFlight,
}

/// Whether `sync_number` is strictly newer than `completed_sync` (wrapping-safe),
/// treating `completed_sync == 0` as "completion unknown, assume newer".
#[inline]
const fn is_sync_newer(sync_number: u64, completed_sync: u64) -> bool {
    completed_sync == 0 || (completed_sync.wrapping_sub(sync_number) as i64) < 0
}

/// Tracks GPU-modified byte ranges within a buffer.
///
/// This is a sorted, non-overlapping list of modified ranges. When new
/// modifications come in, existing ranges are split/merged as needed.
pub struct BufferModifiedRangeList {
    /// The sorted ranges. Protected by `RwLock` for concurrent access.
    ranges: RwLock<Vec<BufferModifiedRange>>,
    /// Seqlock generation guarding bulk invalidation of `sig_cache` and
    /// `last_merged_sig`.
    sig_cache_gen: AtomicU64,
    /// Direct-mapped lock-free cache of recently signaled ranges.
    sig_cache: [SigCacheEntry; SIG_CACHE_SLOTS],
    /// Dedicated lock-free cache of the most recently updated or merged span so
    /// sub-ranges inside a coalesced same-sync arena hit in O(1) regardless of
    /// `(address, size)` hash slot.
    last_merged_sig: SigCacheEntry,
    /// Minimum `sync_number` across all entries in `ranges`, or `u64::MAX` when
    /// `ranges` is empty. Enables lock-free early exit in
    /// `Buffer::write_back_retired` when `completed_sync < min_sync_number`.
    min_sync_number: AtomicU64,
    /// Write-backs removed from `ranges` that have not landed yet.
    in_flight: InFlightFlushes,
    /// Flush action for the parent buffer.
    flush_action: BufferFlushAction,
    /// Source migration (if any). Set during buffer merges.
    source: RwLock<Option<Arc<BufferMigration>>>,
    /// Migration target. If set, operations forward to this list while it is
    /// still alive; using [`Weak`] guarantees a disposed/superseded target
    /// never causes a use-after-free when a concurrent `external_flush` still
    /// holds the source buffer.
    migration_target: RwLock<Option<Weak<Self>>>,
    /// Sources that migrated into `self`, kept as [`Weak`] references so
    /// chained merges (`A -> B -> C`) path-compress `A`'s `migration_target`
    /// directly to `C` before intermediate `B` is dropped.
    merged_sources: Mutex<Vec<Weak<Self>>>,
    /// Whether another list has taken over the ranges of this one. Its copy of
    /// them is what counts from then on: the ones here are never trimmed again.
    superseded: AtomicBool,
    /// Unique ID for this range list (used as `parent_id` on ranges).
    id: u64,
    /// Sync number accessor.
    sync_number_fn: Box<dyn Fn() -> u64 + Send + Sync>,
}

/// Unique ID counter for range lists.
static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

impl BufferModifiedRangeList {
    /// Create a new modified range list.
    pub fn new(
        flush_action: BufferFlushAction,
        sync_number_fn: Box<dyn Fn() -> u64 + Send + Sync>,
    ) -> Self {
        Self {
            ranges: RwLock::new(Vec::with_capacity(8)),
            sig_cache_gen: AtomicU64::new(0),
            sig_cache: [const { SigCacheEntry::empty() }; SIG_CACHE_SLOTS],
            last_merged_sig: SigCacheEntry::empty(),
            min_sync_number: AtomicU64::new(u64::MAX),
            in_flight: InFlightFlushes::default(),
            flush_action,
            source: RwLock::new(None),
            migration_target: RwLock::new(None),
            merged_sources: Mutex::new(Vec::new()),
            superseded: AtomicBool::new(false),
            id: NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            sync_number_fn,
        }
    }

    /// Returns the unique ID of this range list.
    pub const fn id(&self) -> u64 {
        self.id
    }

    /// Whether any modified ranges exist.
    pub fn has_ranges(&self) -> bool {
        !self.ranges.read().is_empty()
    }

    /// Number of ranges.
    pub fn count(&self) -> usize {
        self.ranges.read().len()
    }

    /// Lock-free minimum `sync_number` across all currently tracked modified
    /// ranges, or `u64::MAX` when the list is empty.
    #[inline]
    #[must_use]
    pub fn min_sync_number_fast(&self) -> u64 {
        self.min_sync_number.load(Ordering::Acquire)
    }

    /// Lock-free check for whether no GPU-modified ranges and no in-flight
    /// write-backs are currently active.
    ///
    /// Loads `min_sync_number` before `in_flight`: ranges move from `ranges`
    /// into `in_flight` (recording `in_flight` before publishing the updated
    /// `min_sync_number`), never back, so observing both empty guarantees
    /// neither holds an active entry and every prior write-back has landed.
    #[inline]
    #[must_use]
    pub fn is_empty_fast(&self) -> bool {
        self.min_sync_number_fast() == u64::MAX && !self.in_flight.has_any()
    }

    /// Recomputes and publishes `min_sync_number` from `ranges`.
    /// Caller MUST hold `self.ranges.write()`.
    #[inline]
    fn refresh_min_sync(&self, ranges: &[BufferModifiedRange]) {
        let min_sync = ranges
            .iter()
            .map(|r| r.sync_number)
            .min()
            .unwrap_or(u64::MAX);
        self.min_sync_number.store(min_sync, Ordering::Release);
    }

    // -----------------------------------------------------------------------
    // Core range operations
    // -----------------------------------------------------------------------

    /// Returns the hash slot index in [`Self::sig_cache`] for `(address, size)`.
    #[inline]
    const fn sig_cache_slot(address: u64, size: u64) -> usize {
        (((address >> 6) ^ (size >> 4)) as usize) & (SIG_CACHE_SLOTS - 1)
    }

    /// Seqlock-validated check for whether `entry` covers `[address, end_address)`
    /// at `sync_number`.
    #[inline]
    fn entry_covers(
        entry: &SigCacheEntry,
        sig_gen: &AtomicU64,
        g1: u64,
        address: u64,
        end_address: u64,
        sync_number: u64,
    ) -> bool {
        let s1 = entry.seq.load(Ordering::Acquire);
        if (s1 & 1) != 0 {
            return false;
        }
        let cached_sync = entry.sync.load(Ordering::Relaxed);
        let cached_addr = entry.address.load(Ordering::Relaxed);
        let cached_size = entry.size.load(Ordering::Relaxed);
        std::sync::atomic::fence(Ordering::Acquire);
        entry.seq.load(Ordering::Relaxed) == s1
            && sig_gen.load(Ordering::Relaxed) == g1
            && cached_sync == sync_number
            && cached_addr <= address
            && cached_addr.saturating_add(cached_size) >= end_address
    }

    /// Lock-free check for whether `[address, address + size)` is already
    /// covered by a tracked range at `sync_number` in this range list.
    #[inline]
    #[must_use]
    pub fn is_covered_at_sync(&self, address: u64, size: u64, sync_number: u64) -> bool {
        if sync_number == u64::MAX {
            return false;
        }
        let g1 = self.sig_cache_gen.load(Ordering::Acquire);
        if (g1 & 1) != 0 {
            return false;
        }
        let end_address = address.saturating_add(size);
        if Self::entry_covers(
            &self.last_merged_sig,
            &self.sig_cache_gen,
            g1,
            address,
            end_address,
            sync_number,
        ) {
            return true;
        }
        let entry = &self.sig_cache[Self::sig_cache_slot(address, size)];
        Self::entry_covers(
            entry,
            &self.sig_cache_gen,
            g1,
            address,
            end_address,
            sync_number,
        )
    }

    /// Lock-free check for whether `[address, address + size)` is already
    /// recorded verbatim at `sync_number` in this range list.
    #[inline]
    #[must_use]
    pub fn is_exact_at_sync(&self, address: u64, size: u64, sync_number: u64) -> bool {
        if sync_number == u64::MAX {
            return false;
        }
        let g1 = self.sig_cache_gen.load(Ordering::Acquire);
        if (g1 & 1) != 0 {
            return false;
        }
        let entry = &self.sig_cache[Self::sig_cache_slot(address, size)];
        let s1 = entry.seq.load(Ordering::Acquire);
        if (s1 & 1) != 0 {
            return false;
        }
        let cached_sync = entry.sync.load(Ordering::Relaxed);
        let cached_addr = entry.address.load(Ordering::Relaxed);
        let cached_size = entry.size.load(Ordering::Relaxed);
        std::sync::atomic::fence(Ordering::Acquire);
        entry.seq.load(Ordering::Relaxed) == s1
            && self.sig_cache_gen.load(Ordering::Relaxed) == g1
            && cached_sync == sync_number
            && cached_addr == address
            && cached_size == size
    }

    #[inline]
    fn write_sig_entry(entry: &SigCacheEntry, sync_number: u64, address: u64, size: u64) {
        let s = entry.seq.load(Ordering::Relaxed);
        entry.seq.store(s.wrapping_add(1), Ordering::Release);
        std::sync::atomic::fence(Ordering::Release);
        entry.sync.store(sync_number, Ordering::Relaxed);
        entry.address.store(address, Ordering::Relaxed);
        entry.size.store(size, Ordering::Relaxed);
        entry.seq.store(s.wrapping_add(2), Ordering::Release);
    }

    /// Records the merged/enclosing `(sync_number, merged_addr, merged_size)` in
    /// `last_merged_sig` and `sig_cache`, plus `(req_addr, req_size)` in its
    /// direct-mapped slot when distinct so alternating sub-ranges also hit O(1).
    /// Caller MUST hold `self.ranges.write()`.
    #[inline]
    fn update_sig_cache_merged(
        &self,
        sync_number: u64,
        merged_addr: u64,
        merged_size: u64,
        req_addr: u64,
        req_size: u64,
    ) {
        Self::write_sig_entry(&self.last_merged_sig, sync_number, merged_addr, merged_size);
        let merged_slot = &self.sig_cache[Self::sig_cache_slot(merged_addr, merged_size)];
        Self::write_sig_entry(merged_slot, sync_number, merged_addr, merged_size);
        if merged_addr != req_addr || merged_size != req_size {
            let req_slot = &self.sig_cache[Self::sig_cache_slot(req_addr, req_size)];
            Self::write_sig_entry(req_slot, sync_number, req_addr, req_size);
        }
    }

    /// Invalidates every entry in [`Self::sig_cache`] and `last_merged_sig`.
    /// Caller MUST hold `self.ranges.write()`.
    #[inline]
    fn invalidate_sig_cache(&self) {
        let g = self.sig_cache_gen.load(Ordering::Relaxed);
        self.sig_cache_gen
            .store(g.wrapping_add(1), Ordering::Release);
        std::sync::atomic::fence(Ordering::Release);
        self.last_merged_sig.sync.store(u64::MAX, Ordering::Relaxed);
        for entry in &self.sig_cache {
            entry.sync.store(u64::MAX, Ordering::Relaxed);
        }
        self.sig_cache_gen
            .store(g.wrapping_add(2), Ordering::Release);
    }

    /// Merges `ranges[pos]` with immediately preceding and/or following ranges
    /// that share `(sync_number, parent_id)` and touch end-to-end, returning
    /// the final merged `(address, size)`.
    #[inline]
    fn merge_adjacent_same_sync(
        ranges: &mut Vec<BufferModifiedRange>,
        mut pos: usize,
    ) -> (u64, u64) {
        let sync_number = ranges[pos].sync_number;
        let parent_id = ranges[pos].parent_id;
        if pos > 0 {
            let prev = &ranges[pos - 1];
            if prev.sync_number == sync_number
                && prev.parent_id == parent_id
                && prev.end_address() == ranges[pos].address
            {
                let add_size = ranges[pos].size;
                ranges[pos - 1].size += add_size;
                ranges.remove(pos);
                pos -= 1;
            }
        }
        if pos + 1 < ranges.len() {
            let next = &ranges[pos + 1];
            if next.sync_number == sync_number
                && next.parent_id == parent_id
                && ranges[pos].end_address() == next.address
            {
                let add_size = next.size;
                ranges[pos].size += add_size;
                ranges.remove(pos + 1);
            }
        }
        (ranges[pos].address, ranges[pos].size)
    }

    /// Signal that a region has been modified by the GPU.
    ///
    /// Cuts into any overlapping existing ranges and inserts the new one,
    /// coalescing contained or adjacent ranges that share the same sync number.
    pub fn signal_modified(&self, address: u64, size: u64) {
        let sync_number = (self.sync_number_fn)();
        if self.is_covered_at_sync(address, size, sync_number) {
            return;
        }
        self.signal_modified_at_sync(address, size, sync_number);
    }

    /// [`Self::signal_modified`] for callers that already sampled `sync_number`.
    pub fn signal_modified_at_sync(&self, address: u64, size: u64, sync_number: u64) {
        if self.is_covered_at_sync(address, size, sync_number) {
            return;
        }
        let end_address = address + size;
        let mut ranges = self.ranges.write();

        // `ranges` is sorted by `address` and non-overlapping, so all entries
        // overlapping `[address, end_address)` form a single contiguous slice
        // `ranges[first..first + count]`.
        let first = ranges.partition_point(|r| r.end_address() <= address);
        let count = ranges[first..].partition_point(|r| r.address < end_address);

        if count == 0 {
            // No overlap -- `first` is already the sorted insertion index.
            ranges.insert(
                first,
                BufferModifiedRange {
                    address,
                    size,
                    sync_number,
                    parent_id: self.id,
                },
            );
            let (m_addr, m_size) = Self::merge_adjacent_same_sync(&mut ranges, first);
            self.min_sync_number
                .fetch_min(sync_number, Ordering::Release);
            self.update_sig_cache_merged(sync_number, m_addr, m_size, address, size);
            return;
        }

        if count == 1 {
            let idx = first;
            let r = &ranges[idx];

            // Already fully covered by an existing range at the exact same
            // `(sync_number, parent_id)`: zero splits, zero `Vec::insert`,
            // zero `invalidate_sig_cache`.
            if r.sync_number == sync_number
                && r.parent_id == self.id
                && r.address <= address
                && r.end_address() >= end_address
            {
                let (r_addr, r_size) = (r.address, r.size);
                self.update_sig_cache_merged(sync_number, r_addr, r_size, address, size);
                return;
            }

            if r.address == address && r.end_address() == end_address {
                // Exact match at a different sync/parent -- update and merge neighbors.
                let old_sync = r.sync_number;
                self.invalidate_sig_cache();
                ranges[idx].sync_number = sync_number;
                ranges[idx].parent_id = self.id;
                let (m_addr, m_size) = Self::merge_adjacent_same_sync(&mut ranges, idx);
                if old_sync == self.min_sync_number.load(Ordering::Relaxed) {
                    self.refresh_min_sync(&ranges);
                } else {
                    self.min_sync_number
                        .fetch_min(sync_number, Ordering::Release);
                }
                self.update_sig_cache_merged(sync_number, m_addr, m_size, address, size);
                return;
            }

            // Splitting/trimming an existing entry invalidates any cached
            // entry for that older span.
            self.invalidate_sig_cache();

            let r_addr = r.address;
            let r_end = r.end_address();
            let r_sync = r.sync_number;
            let r_parent = r.parent_id;

            let pos = if r_addr < address {
                // Left portion survives.
                ranges[idx].size = address - r_addr;

                if r_end > end_address {
                    // Right portion also survives -- need to insert it.
                    let right = BufferModifiedRange {
                        address: end_address,
                        size: r_end - end_address,
                        sync_number: r_sync,
                        parent_id: r_parent,
                    };
                    ranges.insert(
                        idx + 1,
                        BufferModifiedRange {
                            address,
                            size,
                            sync_number,
                            parent_id: self.id,
                        },
                    );
                    ranges.insert(idx + 2, right);
                } else {
                    ranges.insert(
                        idx + 1,
                        BufferModifiedRange {
                            address,
                            size,
                            sync_number,
                            parent_id: self.id,
                        },
                    );
                }
                idx + 1
            } else if r_end > end_address {
                // Right portion survives.
                ranges[idx].address = end_address;
                ranges[idx].size = r_end - end_address;

                ranges.insert(
                    idx,
                    BufferModifiedRange {
                        address,
                        size,
                        sync_number,
                        parent_id: self.id,
                    },
                );
                idx
            } else {
                // Fully contained -- replace.
                ranges[idx] = BufferModifiedRange {
                    address,
                    size,
                    sync_number,
                    parent_id: self.id,
                };
                idx
            };

            let (m_addr, m_size) = Self::merge_adjacent_same_sync(&mut ranges, pos);
            if r_sync == self.min_sync_number.load(Ordering::Relaxed) {
                self.refresh_min_sync(&ranges);
            } else {
                self.min_sync_number
                    .fetch_min(sync_number, Ordering::Release);
            }
            self.update_sig_cache_merged(sync_number, m_addr, m_size, address, size);
            return;
        }

        // Multiple overlaps (`first..first + count`).
        self.invalidate_sig_cache();
        let first_idx = first;
        let last_idx = first + count - 1;
        let keep_first = ranges[first_idx].address < address;
        let last_end = ranges[last_idx].end_address();
        let keep_last = last_end > end_address;

        // Trim first if it extends before our range.
        if keep_first {
            ranges[first_idx].size = address - ranges[first_idx].address;
        }

        // Trim last if it extends after our range.
        if keep_last {
            ranges[last_idx].address = end_address;
            ranges[last_idx].size = last_end - end_address;
        }

        // Remove fully covered ranges (between trimmed first and last).
        let remove_start = if keep_first { first_idx + 1 } else { first_idx };
        let remove_end = if keep_last { last_idx } else { last_idx + 1 };

        if remove_start < remove_end {
            ranges.drain(remove_start..remove_end);
        }

        // `remove_start` is the exact sorted position for the new range.
        ranges.insert(
            remove_start,
            BufferModifiedRange {
                address,
                size,
                sync_number,
                parent_id: self.id,
            },
        );
        let (m_addr, m_size) = Self::merge_adjacent_same_sync(&mut ranges, remove_start);
        self.refresh_min_sync(&ranges);
        self.update_sig_cache_merged(sync_number, m_addr, m_size, address, size);
    }

    /// Calls `action` for sub-ranges of `[address, address+size)` that are
    /// NOT covered by any modified range. Used for loading unmodified data.
    ///
    /// Waits for write-backs into the region that are still in flight, so the
    /// loaded guest bytes never predate GPU data that just left the list.
    pub fn exclude_modified_regions(&self, address: u64, size: u64, action: &dyn Fn(u64, u64)) {
        let end = address.saturating_add(size);
        if self.is_empty_fast() {
            if end > address {
                action(address, end - address);
            }
            return;
        }
        // Compute uncovered sub-ranges under the read lock, then release it
        // BEFORE invoking `action`: `action` (e.g. `Buffer::is_modified`) may
        // read tracked guest pages, trigger a page-fault tracking signal, and
        // re-entrantly call `wait_for_and_flush_ranges` (write lock) on this
        // exact list.
        let sub_ranges: Option<Vec<(u64, u64)>> = {
            let ranges = self.ranges.read();
            let first = ranges.partition_point(|r| r.end_address() <= address);
            if ranges.get(first).is_none_or(|r| r.address >= end) {
                None
            } else {
                let mut out = Vec::new();
                let mut current = address;

                for r in &ranges[first..] {
                    if r.address >= end {
                        break;
                    }
                    if r.address > current {
                        out.push((current, r.address - current));
                    }
                    let r_end = r.end_address();
                    if r_end > current {
                        current = r_end;
                    }
                    if current >= end {
                        break;
                    }
                }

                if current < end {
                    out.push((current, end - current));
                }
                Some(out)
            }
        };
        self.in_flight.wait(address, end);

        if let Some(sub_ranges) = sub_ranges {
            for (addr, len) in sub_ranges {
                action(addr, len);
            }
        } else if end > address {
            action(address, end - address);
        }
    }

    /// Gets modified ranges at a specific sync number within the region.
    pub fn get_ranges_at_sync(
        &self,
        address: u64,
        size: u64,
        sync_number: u64,
        action: &dyn Fn(u64, u64),
    ) {
        let matched: Vec<(u64, u64)> = {
            let ranges = self.ranges.read();
            let end = address.saturating_add(size);
            let first = ranges.partition_point(|r| r.end_address() <= address);
            ranges[first..]
                .iter()
                .take_while(|r| r.address < end)
                .filter(|r| r.sync_number == sync_number)
                .map(|r| (r.address, r.size))
                .collect()
        };

        for (addr, sz) in matched {
            action(addr, sz);
        }
    }

    /// Gets all modified ranges within the region.
    pub fn get_ranges(&self, address: u64, size: u64, action: &dyn Fn(u64, u64)) {
        // Clone to release lock before calling action (avoids deadlock).
        let overlaps: Vec<(u64, u64)> = {
            let ranges = self.ranges.read();
            let end = address + size;
            let first = ranges.partition_point(|r| r.end_address() <= address);
            ranges[first..]
                .iter()
                .take_while(|r| r.address < end)
                .map(|r| (r.address, r.size))
                .collect()
        };

        for (addr, sz) in overlaps {
            action(addr, sz);
        }
    }

    /// Query if a range exists within the specified region.
    pub fn has_range(&self, address: u64, size: u64) -> bool {
        let ranges = self.ranges.read();
        let end = address.saturating_add(size);
        let first = ranges.partition_point(|r| r.end_address() <= address);
        ranges.get(first).is_some_and(|r| r.address < end)
    }

    /// Whether guest memory in `[address, address + size)` is stale: covered by
    /// a modified range, or by a write-back that has not landed yet.
    pub fn is_guest_stale(&self, address: u64, size: u64) -> bool {
        if self.is_empty_fast() {
            return false;
        }
        // The list must be checked first: a range moves from the list to
        // `in_flight`, never back.
        self.has_range(address, size)
            || self
                .in_flight
                .overlaps(address, address.saturating_add(size))
    }

    /// Whether any GPU-modified range overlapping `[address, address + size)`
    /// has a sync number newer than `completed_sync` (or an in-flight write-back
    /// or uncompleted source migration overlaps it).
    ///
    /// Follows `migration_target` if this list was merged into a newer buffer.
    #[must_use]
    pub fn has_any_newer_than(&self, address: u64, size: u64, completed_sync: u64) -> bool {
        if self.superseded.load(Ordering::Acquire) {
            let migration_target = self.migration_target.read().clone();
            if let Some(target_weak) = migration_target {
                if let Some(target_arc) = target_weak.upgrade() {
                    return target_arc.has_any_newer_than(address, size, completed_sync);
                }
            }
            return true;
        }
        let end = address.saturating_add(size);
        let any_overlap = {
            let ranges = self.ranges.read();
            let first = ranges.partition_point(|r| r.end_address() <= address);
            let mut overlap = false;
            for r in ranges[first..].iter().take_while(|r| r.address < end) {
                overlap = true;
                if is_sync_newer(r.sync_number, completed_sync) {
                    return true;
                }
            }
            overlap
        };
        if any_overlap
            && self
                .source
                .read()
                .as_ref()
                .is_some_and(|m| is_sync_newer(m.sync_number, completed_sync))
        {
            return true;
        }
        self.in_flight.overlaps(address, end)
    }

    /// Atomically inspect both the guarded flush extent `[check_addr, check_addr + check_size)`
    /// and the exact faulting access `[hit_start, hit_end)` for sub-page fault
    /// emulation without blocking.
    ///
    /// Lock order: `migration_target.read()` -> `ranges.read()` -> `source.read()`
    /// -> `in_flight.spans.lock()` (strictly leaf locks; never acquires `tracking_lock`).
    #[must_use]
    pub fn probe_subpage_state(
        &self,
        check_addr: u64,
        check_size: u64,
        hit_start: u64,
        hit_end: u64,
        completed_sync: u64,
    ) -> SubPageRangeState {
        if self.superseded.load(Ordering::Acquire) {
            let migration_target = self.migration_target.read().clone();
            if let Some(target_weak) = migration_target {
                if let Some(target_arc) = target_weak.upgrade() {
                    return target_arc.probe_subpage_state(
                        check_addr,
                        check_size,
                        hit_start,
                        hit_end,
                        completed_sync,
                    );
                }
            }
            return SubPageRangeState::HitInFlight;
        }

        let check_end = check_addr.saturating_add(check_size);
        let has_hit_span = hit_start < hit_end;

        // Inspect `ranges` FIRST: a span moves from `ranges` into `in_flight`,
        // never back. Checking `ranges` before `in_flight` guarantees we can
        // never miss an entry transitioning between them.
        let (
            any_check_overlap,
            mut any_incomplete,
            any_hit,
            mut hit_incomplete,
            page_max_sync,
            hit_max_sync,
        ) = {
            let ranges = self.ranges.read();
            let first = ranges.partition_point(|r| r.end_address() <= check_addr);
            let mut overlap = false;
            let mut incomplete = false;
            let mut hit = false;
            let mut hit_inc = false;
            let mut page_max: Option<u64> = None;
            let mut hit_max: Option<u64> = None;
            for r in ranges[first..].iter().take_while(|r| r.address < check_end) {
                overlap = true;
                page_max = Some(match page_max {
                    Some(cur) if (r.sync_number.wrapping_sub(cur) as i64) <= 0 => cur,
                    _ => r.sync_number,
                });
                let newer = is_sync_newer(r.sync_number, completed_sync);
                if newer {
                    incomplete = true;
                }
                if has_hit_span && r.overlaps_with(hit_start, hit_end) {
                    hit = true;
                    hit_max = Some(match hit_max {
                        Some(cur) if (r.sync_number.wrapping_sub(cur) as i64) <= 0 => cur,
                        _ => r.sync_number,
                    });
                    if newer {
                        hit_inc = true;
                    }
                }
            }
            (overlap, incomplete, hit, hit_inc, page_max, hit_max)
        };

        let source_incomplete = any_check_overlap
            && self
                .source
                .read()
                .as_ref()
                .is_some_and(|m| is_sync_newer(m.sync_number, completed_sync));
        if source_incomplete {
            any_incomplete = true;
            if any_hit {
                hit_incomplete = true;
            }
        }

        if has_hit_span && self.in_flight.overlaps(hit_start, hit_end) {
            return SubPageRangeState::HitInFlight;
        }
        if !any_incomplete && self.in_flight.overlaps(check_addr, check_end) {
            any_incomplete = true;
        }

        if any_incomplete {
            if any_hit {
                if !hit_incomplete {
                    SubPageRangeState::HitCompletedOnDirtyPage
                } else if !source_incomplete
                    && match (hit_max_sync, page_max_sync) {
                        (Some(h), Some(p)) => (p.wrapping_sub(h) as i64) > 0,
                        _ => false,
                    }
                {
                    SubPageRangeState::HitEarlierSyncOnDirtyPage
                } else {
                    SubPageRangeState::HitNoInFlight
                }
            } else {
                SubPageRangeState::Disjoint
            }
        } else if any_hit {
            SubPageRangeState::AllCompletedHit
        } else {
            SubPageRangeState::AllCompletedDisjoint
        }
    }

    /// Parts of `[address, address + size)` that hold the results of GPU work up
    /// to and including `completed_sync`, as `(address, size)` in ascending order.
    ///
    /// Empty while those results may still have to be read from a buffer that the
    /// current one replaced, because the GPU has not finished copying them over.
    pub fn completed_spans(&self, address: u64, size: u64, completed_sync: u64) -> Vec<(u64, u64)> {
        let end = address.saturating_add(size);
        let spans: Vec<(u64, u64)> = {
            let ranges = self.ranges.read();
            let first = ranges.partition_point(|r| r.end_address() <= address);
            ranges[first..]
                .iter()
                .take_while(|r| r.address < end)
                .filter(|r| r.sync_number <= completed_sync)
                .map(|r| {
                    let start = r.address.max(address);
                    (start, r.end_address().min(end) - start)
                })
                .collect()
        };
        let copied = spans.is_empty()
            || self
                .source
                .read()
                .as_ref()
                .is_none_or(|migration| migration.sync_number <= completed_sync);
        if copied { spans } else { Vec::new() }
    }

    /// Remove the parts of `[address, address + size)` that were last written by
    /// GPU work up to and including `completed_sync`, and have `write` store the
    /// bytes of each, given as `(address, size)`, in guest memory.
    ///
    /// Whatever was written since, by the GPU or by the CPU, is left alone: the
    /// former carries a newer sync number and the latter is not in the list
    /// anymore. Everyone else who wants the guest bytes waits until `write` is
    /// done with them, which must not block on other threads.
    ///
    /// The guest must not be able to access the region in the meantime. Returns
    /// whether there was anything to write.
    pub fn write_back_completed(
        &self,
        address: u64,
        size: u64,
        completed_sync: u64,
        write: &dyn Fn(u64, u64),
    ) -> bool {
        let end = address.saturating_add(size);
        let (spans, landing) = {
            let mut ranges = self.ranges.write();
            // Checked under the lock: the new owner sets this before it copies the
            // ranges, and then waits for the write-backs it does not know about.
            if self.superseded.load(Ordering::Acquire) {
                return false;
            }
            let first = ranges.partition_point(|r| r.end_address() <= address);
            let count = ranges[first..].partition_point(|r| r.address < end);
            let mut spans = Vec::new();
            for idx in (first..first + count).rev() {
                let r = &ranges[idx];
                if r.sync_number > completed_sync {
                    continue;
                }
                let start = r.address.max(address);
                let span_end = r.end_address().min(end);
                Self::clear_part_inner(&mut ranges, idx, start, span_end);
                spans.push((start, span_end - start));
            }
            if spans.is_empty() {
                return false;
            }
            self.invalidate_sig_cache();
            // Record in-flight spans BEFORE updating `min_sync_number` so a
            // lock-free `is_empty_fast()` check can never observe both empty
            // while a write-back is transitioning out of `ranges`.
            let landing = self.in_flight.begin(&spans);
            self.refresh_min_sync(&ranges);
            (spans, landing)
        };
        for (addr, len) in spans {
            write(addr, len);
        }
        drop(landing);
        true
    }

    /// Perform the given range action, or one from a migration that overlaps
    /// and has not synced yet.
    pub fn range_action_with_migration(
        &self,
        offset: u64,
        size: u64,
        sync_number: u64,
        range_action: &dyn Fn(u64, u64, u64),
    ) {
        let migration = self.source.read().clone();
        if let Some(migration) = migration {
            migration.range_action_with_migration(offset, size, sync_number, range_action);
        } else {
            range_action(offset, size, sync_number);
        }
    }

    /// Waits for and flushes modified ranges within the given region.
    ///
    /// `wait_sync_fn` is called to wait for GPU sync when needed. Returns
    /// `true` if any overlapping range still carries a newer sync number
    /// (`sync_number > wait_sync`, or `>= current_sync` when nothing past was
    /// ready), signalling the caller to keep a sync action armed so page
    /// protection is re-established at the next syncpoint.
    pub fn wait_for_and_flush_ranges(
        &self,
        address: u64,
        size: u64,
        current_sync: u64,
        wait_sync_fn: &dyn Fn(u64),
    ) -> bool {
        self.wait_for_and_flush_ranges_coalesced(address, size, 0, current_sync, wait_sync_fn)
            .1
    }

    /// Coalescing variant of [`Self::wait_for_and_flush_ranges`].
    ///
    /// When `coalesce_max_bytes > size`, expands the flush window to include
    /// full enclosing and adjacent completed ranges whose `sync_number <= wait_sync`
    /// (zero additional GPU wait time) up to `coalesce_max_bytes`, flushes
    /// contiguous runs in a single readback each, and returns `(removed_spans,
    /// has_newer_remaining)` so the caller can lift page protection on all
    /// coalesced sibling pages at once.
    ///
    /// Only returns once every write-back into the requested range has landed,
    /// including ones another thread's coalesced flush is still running.
    pub fn wait_for_and_flush_ranges_coalesced(
        &self,
        address: u64,
        size: u64,
        coalesce_max_bytes: u64,
        current_sync: u64,
        wait_sync_fn: &dyn Fn(u64),
    ) -> (Vec<(u64, u64)>, bool) {
        // Check migration target -- forward if needed (drop read guard before recursing).
        let migration_target = self.migration_target.read().clone();
        if let Some(target_weak) = migration_target {
            if let Some(target_arc) = target_weak.upgrade() {
                return target_arc.wait_for_and_flush_ranges_coalesced(
                    address,
                    size,
                    coalesce_max_bytes,
                    current_sync,
                    wait_sync_fn,
                );
            }
            // Target list was already dropped (disposed or superseded); wait for
            // any residual write-backs on `self` and return cleanly.
            self.in_flight.wait(address, address.saturating_add(size));
            return (Vec::new(), false);
        }

        let end_address = address.saturating_add(size);

        // Phase 1: find the most recent past sync number overlapping the
        // requested range without holding any lock across `wait_sync_fn`, and
        // optionally widen `[eff_start, eff_end)` to cover enclosing/adjacent
        // ranges at `diff <= highest` (up to `coalesce_max_bytes`).
        let (highest_diff, has_current_or_future, eff_start, eff_end) = {
            let ranges = self.ranges.read();
            let mut highest = i64::MIN;
            let mut has_future = false;
            let mut first_hit: Option<usize> = None;
            let mut last_hit: usize = 0;
            for (idx, r) in ranges.iter().enumerate() {
                if !r.overlaps_with(address, end_address) {
                    continue;
                }
                let diff = r.sync_number as i64 - current_sync as i64;
                if diff < 0 {
                    if first_hit.is_none() {
                        first_hit = Some(idx);
                    }
                    last_hit = idx;
                    if diff > highest {
                        highest = diff;
                    }
                } else {
                    has_future = true;
                }
            }
            let mut eff_start = address;
            let mut eff_end = end_address;
            if highest != i64::MIN && coalesce_max_bytes > size {
                if let Some(first_idx) = first_hit {
                    // Expand to include the full enclosing hit range(s) clamped to `coalesce_max_bytes`.
                    let mut min_s = ranges[first_idx].address.min(eff_start);
                    let mut max_e = ranges[last_hit].end_address().max(eff_end);
                    if max_e.saturating_sub(min_s) <= coalesce_max_bytes {
                        eff_start = min_s;
                        eff_end = max_e;
                        // Pull in adjacent ranges with `sync_number <= wait_sync` rightward and leftward.
                        for r in &ranges[last_hit + 1..] {
                            let d = r.sync_number as i64 - current_sync as i64;
                            if d > highest {
                                break;
                            }
                            let cand_e = r.end_address().max(eff_end);
                            if cand_e.saturating_sub(eff_start) > coalesce_max_bytes {
                                break;
                            }
                            eff_end = cand_e;
                        }
                        for r in ranges[..first_idx].iter().rev() {
                            let d = r.sync_number as i64 - current_sync as i64;
                            if d > highest {
                                break;
                            }
                            let cand_s = r.address.min(eff_start);
                            if eff_end.saturating_sub(cand_s) > coalesce_max_bytes {
                                break;
                            }
                            eff_start = cand_s;
                        }
                    } else {
                        // Single modified range exceeds `coalesce_max_bytes`: flush a `coalesce_max_bytes`
                        // window starting at `address` (clamped inside `[min_s, max_e)`).
                        min_s = address.max(min_s);
                        max_e = min_s.saturating_add(coalesce_max_bytes).min(max_e);
                        eff_start = eff_start.min(min_s);
                        eff_end = eff_end.max(max_e);
                    }
                }
            }
            (highest, has_future, eff_start, eff_end)
        };

        if highest_diff == i64::MIN {
            self.in_flight.wait(address, end_address);
            return (Vec::new(), has_current_or_future);
        }

        // Phase 2: wait for GPU sync with NO locks held so GPU.MainThread can
        // freely advance sync numbers and update ranges without deadlocking.
        let wait_sync = current_sync.wrapping_add(highest_diff as u64);
        wait_sync_fn(wait_sync);

        // Phase 3: trim/remove ranges completed at `wait_sync` in reverse index
        // order under the write lock, collecting all overlapping clamped spans
        // to flush unlocked. If GPU.MainThread concurrently bumped an
        // overlapping range's `sync_number` beyond `wait_sync` during Phase 2,
        // still flush the completed `wait_sync` GPU data back to guest RAM while
        // preserving the newer range entry in `self.ranges`. The spans are
        // coalesced in ascending address order and listed as in flight before
        // the lock is released.
        let (to_flush, landing, removed_spans, has_newer_remaining) = {
            let mut ranges = self.ranges.write();
            let mut spans = Vec::new();
            let mut removed = Vec::new();
            let mut newer = false;
            for idx in (0..ranges.len()).rev() {
                let r_addr = ranges[idx].address;
                let r_size = ranges[idx].size;
                let r_end = r_addr + r_size;
                if !(r_addr < eff_end && eff_start < r_end) {
                    continue;
                }
                let clamp_addr = eff_start.max(r_addr);
                let clamp_end = eff_end.min(r_end);
                let diff = ranges[idx].sync_number as i64 - current_sync as i64;
                if diff <= highest_diff {
                    if clamp_addr == r_addr && clamp_end == r_end {
                        ranges.remove(idx);
                    } else {
                        Self::clear_part_inner(&mut ranges, idx, clamp_addr, clamp_end);
                    }
                    let span = (clamp_addr, clamp_end - clamp_addr);
                    spans.push(span);
                    removed.push(span);
                } else {
                    // Only flush newer ranges that overlap the originally faulted window
                    // so we never touch unrelated newer spans pulled in by coalescing.
                    let orig_addr = address.max(r_addr);
                    let orig_end = end_address.min(r_end);
                    if orig_addr < orig_end {
                        spans.push((orig_addr, orig_end - orig_addr));
                        newer = true;
                    }
                }
            }
            if !removed.is_empty() {
                self.invalidate_sig_cache();
            }
            removed.reverse();
            let mut merged: Vec<(u64, u64)> = Vec::with_capacity(spans.len());
            for (addr, len) in spans.into_iter().rev() {
                if let Some(last) = merged.last_mut() {
                    if last.0.saturating_add(last.1) == addr {
                        last.1 = last.1.saturating_add(len);
                        continue;
                    }
                }
                merged.push((addr, len));
            }
            // Record in-flight spans BEFORE updating `min_sync_number` so a
            // lock-free `is_empty_fast()` check can never observe both empty
            // while a write-back is transitioning out of `ranges`.
            let landing = self.in_flight.begin(&merged);
            if !removed.is_empty() {
                self.refresh_min_sync(&ranges);
            }
            (merged, landing, removed, newer)
        };

        // Phase 4: run flush actions with NO locks held.
        for (clamp_addr, clamp_size) in to_flush {
            self.range_action_with_migration(
                clamp_addr,
                clamp_size,
                wait_sync,
                &*self.flush_action,
            );
        }
        // Release our own write-backs before waiting for other threads', so two
        // overlapping flushes can never wait for each other.
        drop(landing);
        self.in_flight.wait(address, end_address);

        (removed_spans, has_newer_remaining)
    }

    // -----------------------------------------------------------------------
    // Migration
    // -----------------------------------------------------------------------

    /// Inherit ranges from another modified range list during buffer merge.
    ///
    /// `register_range_action` is called for each inherited range whose sync
    /// number differs from the current sync (to re-register tracking).
    pub fn inherit_ranges(
        self: &Arc<Self>,
        from: &Arc<Self>,
        from_parent_address: u64,
        from_parent_size: u64,
        from_flush_action: BufferFlushAction,
        from_dispose_action: Box<dyn Fn() + Send + Sync>,
        register_range_action: &dyn Fn(u64, u64),
        register_migration_fn: &dyn Fn(Arc<BufferMigration>),
        current_sync: u64,
    ) {
        from.superseded.store(true, Ordering::Release);
        let inherited: Vec<BufferModifiedRange> = from.ranges.read().clone();
        // Ranges that already left `from` are not inherited, so nothing would
        // make users of this list wait for them later.
        from.wait_for_write_backs();
        let old_migration = from.source.write().take();

        let span = BufferMigrationSpan::new(
            from_parent_address,
            from_parent_size,
            from_dispose_action,
            from_flush_action,
            old_migration,
        );

        {
            let mut source = self.source.write();
            if let Some(migration) = source.as_ref() {
                migration.add_span_to_end(span);
            } else {
                let migration = Arc::new(BufferMigration::new(vec![span], current_sync));
                register_migration_fn(migration.clone());
                *source = Some(migration);
            }
        }

        // Set migration target on `from` and path-compress any prior sources
        // that migrated into `from` (`A -> B -> C` redirects `A -> C` so
        // dropping intermediate `B` never breaks forwarding from `A` to `C`).
        // Drain `from.merged_sources` before locking `self.merged_sources` so
        // two `merged_sources` locks are never nested.
        let prev_sources = std::mem::take(&mut *from.merged_sources.lock());
        let target_weak = Arc::downgrade(self);
        let mut live_sources = Vec::with_capacity(prev_sources.len() + 1);
        for w in prev_sources {
            if let Some(src) = w.upgrade() {
                if !Arc::ptr_eq(&src, self) {
                    *src.migration_target.write() = Some(target_weak.clone());
                    live_sources.push(w);
                }
            }
        }
        *from.migration_target.write() = Some(target_weak);
        live_sources.push(Arc::downgrade(from));
        {
            let mut sources = self.merged_sources.lock();
            sources.retain(|w| w.strong_count() > 0);
            sources.extend(live_sources);
        }

        // Add inherited ranges.
        {
            let mut ranges = self.ranges.write();
            if !inherited.is_empty() {
                self.invalidate_sig_cache();
            }
            for r in &inherited {
                let pos = ranges
                    .binary_search_by_key(&r.address, |r| r.address)
                    .unwrap_or_else(|p| p);
                ranges.insert(pos, r.clone());
            }
            self.refresh_min_sync(&ranges);
        }

        // Register tracking for ranges with different sync numbers.
        for r in &inherited {
            if r.sync_number != current_sync {
                register_range_action(r.address, r.size);
            }
        }
    }

    /// Register a self-migration (backing buffer change).
    pub fn self_migration(
        &self,
        snapshot_dispose: Box<dyn Fn() + Send + Sync>,
        snapshot_flush: BufferFlushAction,
        parent_address: u64,
        parent_size: u64,
        register_migration_fn: &dyn Fn(Arc<BufferMigration>),
        current_sync: u64,
    ) {
        let old_source = self.source.write().take();
        let span = BufferMigrationSpan::new(
            parent_address,
            parent_size,
            snapshot_dispose,
            snapshot_flush,
            old_source,
        );
        let migration = Arc::new(BufferMigration::new(vec![span], current_sync));
        register_migration_fn(migration.clone());
        *self.source.write() = Some(migration);
    }

    /// Block until every write-back that is under way has landed.
    pub fn wait_for_write_backs(&self) {
        self.in_flight.wait(0, u64::MAX);
    }

    // -----------------------------------------------------------------------
    // Clear
    // -----------------------------------------------------------------------

    /// Clear all modified ranges within `[address, address+size)`.
    ///
    /// Callers do this because the region's guest bytes are being replaced, so
    /// this also waits for write-backs into the region that are still in
    /// flight: landing later, they would undo the replacement.
    pub fn clear(&self, address: u64, size: u64) {
        self.clear_entries(address, size);
        self.in_flight.wait(address, address.saturating_add(size));
    }

    /// Non-blockingly remove or trim modified ranges overlapping
    /// `[address, address + size)`, refusing (without mutating state) if this
    /// list was superseded without a live migration target or if any in-flight
    /// write-back overlaps `[address, address + size)`.
    ///
    /// Safe to call while holding `MemoryTracking`'s `tracking_lock`: acquires
    /// only leaf locks (`migration_target.read()`, `ranges.write()`,
    /// `in_flight.spans.lock()`) and never blocks on `in_flight.wait(...)`.
    #[must_use]
    pub fn try_clear_nonblocking(&self, address: u64, size: u64) -> bool {
        if self.superseded.load(Ordering::Acquire) {
            let migration_target = self.migration_target.read().clone();
            if let Some(target_weak) = migration_target {
                if let Some(target_arc) = target_weak.upgrade() {
                    return target_arc.try_clear_nonblocking(address, size);
                }
            }
            return false;
        }
        let end_address = address.saturating_add(size);
        let mut ranges = self.ranges.write();
        if self.superseded.load(Ordering::Acquire) || self.in_flight.overlaps(address, end_address)
        {
            return false;
        }
        self.clear_entries_locked(&mut ranges, address, end_address);
        true
    }

    /// Drop or trim the list entries overlapping `[address, address+size)`.
    fn clear_entries(&self, address: u64, size: u64) {
        let end_address = address.saturating_add(size);
        let mut ranges = self.ranges.write();
        self.clear_entries_locked(&mut ranges, address, end_address);
    }

    /// Drop or trim entries overlapping `[address, end_address)` while
    /// `self.ranges.write()` is held.
    fn clear_entries_locked(
        &self,
        ranges: &mut Vec<BufferModifiedRange>,
        address: u64,
        end_address: u64,
    ) {
        let overlaps: Vec<usize> = ranges
            .iter()
            .enumerate()
            .filter(|(_, r)| r.overlaps_with(address, end_address))
            .map(|(i, _)| i)
            .collect();

        if overlaps.is_empty() {
            return;
        }
        self.invalidate_sig_cache();

        if overlaps.len() == 1 {
            let idx = overlaps[0];
            Self::clear_part_inner(ranges, idx, address, end_address);
            self.refresh_min_sync(ranges);
            return;
        }

        // Multiple overlaps -- handle first and last specially.
        let first_idx = overlaps[0];
        let last_idx = *overlaps.last().unwrap();

        let mut to_add = Vec::new();

        // Check if first extends before clear region.
        if ranges[first_idx].address < address {
            let old_end = ranges[first_idx].end_address();
            let old_sync = ranges[first_idx].sync_number;
            let old_parent = ranges[first_idx].parent_id;
            ranges[first_idx].size = address - ranges[first_idx].address;
            if old_end > end_address {
                to_add.push(BufferModifiedRange {
                    address: end_address,
                    size: old_end - end_address,
                    sync_number: old_sync,
                    parent_id: old_parent,
                });
            }
        }

        // Check if last extends after clear region.
        if ranges[last_idx].end_address() > end_address {
            let r = &ranges[last_idx];
            if r.address >= address {
                ranges[last_idx].size = ranges[last_idx].end_address() - end_address;
                ranges[last_idx].address = end_address;
            }
        }

        // Remove fully contained ranges.
        let remove_start = if ranges[first_idx].address < address {
            first_idx + 1
        } else {
            first_idx
        };
        let remove_end = if ranges
            .get(last_idx)
            .is_some_and(|r| r.address >= end_address)
        {
            last_idx
        } else {
            last_idx + 1
        };

        if remove_start < remove_end {
            ranges.drain(remove_start..remove_end);
        }

        for r in to_add {
            let pos = ranges
                .binary_search_by_key(&r.address, |r| r.address)
                .unwrap_or_else(|p| p);
            ranges.insert(pos, r);
        }
        self.refresh_min_sync(ranges);
    }

    /// Clear all ranges.
    pub fn clear_all(&self) {
        let mut ranges = self.ranges.write();
        if !ranges.is_empty() {
            self.invalidate_sig_cache();
            ranges.clear();
            self.min_sync_number.store(u64::MAX, Ordering::Release);
        }
    }

    // -----------------------------------------------------------------------
    // Internal helpers
    // -----------------------------------------------------------------------

    /// Partially clear a range at the given index.
    fn clear_part_inner(
        ranges: &mut Vec<BufferModifiedRange>,
        idx: usize,
        address: u64,
        end_address: u64,
    ) {
        let r = &ranges[idx];
        let r_addr = r.address;
        let r_end = r.end_address();

        if r_addr < address {
            // Left portion survives.
            ranges[idx].size = address - r_addr;
            if r_end > end_address {
                // Right portion too.
                let sync = ranges[idx].sync_number;
                let parent = ranges[idx].parent_id;
                ranges.insert(
                    idx + 1,
                    BufferModifiedRange {
                        address: end_address,
                        size: r_end - end_address,
                        sync_number: sync,
                        parent_id: parent,
                    },
                );
            }
        } else if r_end > end_address {
            // Right portion survives.
            ranges[idx].address = end_address;
            ranges[idx].size = r_end - end_address;
        } else {
            // Fully contained -- remove.
            ranges.remove(idx);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex as StdMutex};

    fn make_list(sync: u64) -> BufferModifiedRangeList {
        BufferModifiedRangeList::new(Box::new(|_, _, _| {}), Box::new(move || sync))
    }

    fn make_list_with_flush(
        sync: u64,
        log: Arc<StdMutex<Vec<(u64, u64, u64)>>>,
    ) -> BufferModifiedRangeList {
        BufferModifiedRangeList::new(
            Box::new(move |addr, size, sn| {
                log.lock().unwrap().push((addr, size, sn));
            }),
            Box::new(move || sync),
        )
    }

    #[test]
    fn signal_modified_no_overlap() {
        let list = make_list(1);
        list.signal_modified(0x1000, 0x100);
        list.signal_modified(0x2000, 0x100);
        assert_eq!(list.count(), 2);
    }

    #[test]
    fn signal_modified_exact_overlap() {
        let list = make_list(1);
        list.signal_modified(0x1000, 0x100);
        list.signal_modified(0x1000, 0x100);
        assert_eq!(list.count(), 1);
        let ranges = list.ranges.read();
        assert_eq!(ranges[0].sync_number, 1);
    }

    #[test]
    fn signal_modified_splits_left() {
        let (list, sync) = make_list_with_sync();
        list.signal_modified(0x1000, 0x200);
        // Overwrite right half at a newer sync number.
        sync.store(2, Ordering::Relaxed);
        list.signal_modified(0x1100, 0x100);
        assert_eq!(list.count(), 2);
        let ranges = list.ranges.read();
        assert_eq!(ranges[0].address, 0x1000);
        assert_eq!(ranges[0].size, 0x100);
        assert_eq!(ranges[0].sync_number, 1);
        assert_eq!(ranges[1].address, 0x1100);
        assert_eq!(ranges[1].size, 0x100);
        assert_eq!(ranges[1].sync_number, 2);
    }

    #[test]
    fn signal_modified_splits_both() {
        let (list, sync) = make_list_with_sync();
        list.signal_modified(0x1000, 0x300);
        // Overwrite middle at a newer sync number.
        sync.store(2, Ordering::Relaxed);
        list.signal_modified(0x1100, 0x100);
        assert_eq!(list.count(), 3);
        let ranges = list.ranges.read();
        assert_eq!(ranges[0].address, 0x1000);
        assert_eq!(ranges[0].size, 0x100);
        assert_eq!(ranges[0].sync_number, 1);
        assert_eq!(ranges[1].address, 0x1100);
        assert_eq!(ranges[1].size, 0x100);
        assert_eq!(ranges[1].sync_number, 2);
        assert_eq!(ranges[2].address, 0x1200);
        assert_eq!(ranges[2].size, 0x100);
        assert_eq!(ranges[2].sync_number, 1);
    }

    #[test]
    fn signal_modified_covers_multiple() {
        let list = make_list(1);
        list.signal_modified(0x1000, 0x100);
        list.signal_modified(0x1200, 0x100);
        list.signal_modified(0x1400, 0x100);
        assert_eq!(list.count(), 3);
        // Now overwrite all.
        list.signal_modified(0x1000, 0x500);
        assert_eq!(list.count(), 1);
        let ranges = list.ranges.read();
        assert_eq!(ranges[0].address, 0x1000);
        assert_eq!(ranges[0].size, 0x500);
    }

    #[test]
    fn exclude_modified_regions() {
        let list = make_list(1);
        list.signal_modified(0x1100, 0x100);

        let log = Arc::new(StdMutex::new(Vec::new()));
        let log2 = log.clone();
        list.exclude_modified_regions(0x1000, 0x300, &move |addr, size| {
            log2.lock().unwrap().push((addr, size));
        });

        let entries = log.lock().unwrap();
        // Should get 0x1000..0x1100 and 0x1200..0x1300.
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0], (0x1000, 0x100));
        assert_eq!(entries[1], (0x1200, 0x100));
    }

    #[test]
    fn has_range() {
        let list = make_list(1);
        list.signal_modified(0x1000, 0x100);
        assert!(list.has_range(0x1000, 0x100));
        assert!(list.has_range(0x1050, 0x10));
        assert!(!list.has_range(0x1100, 0x100));
        assert!(!list.has_range(0x0F00, 0x100));
    }

    #[test]
    fn clear_exact() {
        let list = make_list(1);
        list.signal_modified(0x1000, 0x100);
        list.clear(0x1000, 0x100);
        assert_eq!(list.count(), 0);
    }

    #[test]
    fn clear_partial_left() {
        let list = make_list(1);
        list.signal_modified(0x1000, 0x200);
        list.clear(0x1000, 0x100);
        assert_eq!(list.count(), 1);
        let ranges = list.ranges.read();
        assert_eq!(ranges[0].address, 0x1100);
        assert_eq!(ranges[0].size, 0x100);
    }

    #[test]
    fn clear_partial_right() {
        let list = make_list(1);
        list.signal_modified(0x1000, 0x200);
        list.clear(0x1100, 0x100);
        assert_eq!(list.count(), 1);
        let ranges = list.ranges.read();
        assert_eq!(ranges[0].address, 0x1000);
        assert_eq!(ranges[0].size, 0x100);
    }

    #[test]
    fn clear_middle() {
        let list = make_list(1);
        list.signal_modified(0x1000, 0x300);
        list.clear(0x1100, 0x100);
        assert_eq!(list.count(), 2);
        let ranges = list.ranges.read();
        assert_eq!(ranges[0].address, 0x1000);
        assert_eq!(ranges[0].size, 0x100);
        assert_eq!(ranges[1].address, 0x1200);
        assert_eq!(ranges[1].size, 0x100);
    }

    #[test]
    fn clear_all() {
        let list = make_list(1);
        list.signal_modified(0x1000, 0x100);
        list.signal_modified(0x2000, 0x100);
        list.clear_all();
        assert_eq!(list.count(), 0);
    }

    #[test]
    fn get_ranges() {
        let list = make_list(1);
        list.signal_modified(0x1000, 0x100);
        list.signal_modified(0x2000, 0x100);

        let log = Arc::new(StdMutex::new(Vec::new()));
        let log2 = log.clone();
        list.get_ranges(0x0000, 0x3000, &move |addr, size| {
            log2.lock().unwrap().push((addr, size));
        });

        let entries = log.lock().unwrap();
        assert_eq!(entries.len(), 2);
    }

    #[test]
    fn get_ranges_at_sync() {
        let list = make_list(5);
        list.signal_modified(0x1000, 0x100); // sync=5
        // Hack: change sync for second range.
        {
            let mut ranges = list.ranges.write();
            ranges.push(BufferModifiedRange {
                address: 0x2000,
                size: 0x100,
                sync_number: 10,
                parent_id: list.id,
            });
        }

        let log = Arc::new(StdMutex::new(Vec::new()));
        let log2 = log.clone();
        list.get_ranges_at_sync(0x0000, 0x3000, 5, &move |addr, size| {
            log2.lock().unwrap().push((addr, size));
        });

        let entries = log.lock().unwrap();
        // Only the range with sync_number=5 should fire.
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0], (0x1000, 0x100));
    }

    #[test]
    fn wait_for_and_flush() {
        let flush_log = Arc::new(StdMutex::new(Vec::new()));
        let list = make_list_with_flush(10, flush_log.clone());

        // Add a range with past sync number.
        {
            let mut ranges = list.ranges.write();
            ranges.push(BufferModifiedRange {
                address: 0x1000,
                size: 0x100,
                sync_number: 5,
                parent_id: list.id,
            });
        }

        let wait_log = Arc::new(StdMutex::new(Vec::new()));
        let wait_log2 = wait_log.clone();

        list.wait_for_and_flush_ranges(0x1000, 0x100, 10, &move |sync| {
            wait_log2.lock().unwrap().push(sync);
        });

        // Wait should have been called.
        assert!(!wait_log.lock().unwrap().is_empty());
        // Flush should have been called.
        assert!(!flush_log.lock().unwrap().is_empty());
        // Range should be removed.
        assert_eq!(list.count(), 0);
    }

    #[test]
    fn sibling_access_waits_for_in_flight_coalesced_flush() {
        use std::sync::Barrier;
        use std::sync::atomic::AtomicBool;

        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let landed = Arc::new(AtomicBool::new(false));

        let (entered_cb, release_cb, landed_cb) = (
            Arc::clone(&entered),
            Arc::clone(&release),
            Arc::clone(&landed),
        );
        let list = Arc::new(BufferModifiedRangeList::new(
            Box::new(move |_, _, _| {
                entered_cb.wait();
                release_cb.wait();
                landed_cb.store(true, Ordering::Release);
            }),
            Box::new(|| 1),
        ));
        list.signal_modified(0x1000, 0x2000);

        // Flushing the first page also takes the second one along.
        let flusher_list = Arc::clone(&list);
        let flusher = std::thread::spawn(move || {
            flusher_list.wait_for_and_flush_ranges_coalesced(0x1000, 0x1000, 0x10000, 5, &|_| {});
        });
        entered.wait();

        // The second page left the list, but its bytes have not landed.
        assert!(!list.has_range(0x2000, 0x1000));
        assert!(list.is_guest_stale(0x2000, 0x1000));
        assert!(!list.is_guest_stale(0x3000, 0x1000));
        // Unrelated regions are not held up.
        list.clear(0x3000, 0x1000);

        let reader_list = Arc::clone(&list);
        let reader_landed = Arc::clone(&landed);
        let reader = std::thread::spawn(move || {
            reader_list.wait_for_and_flush_ranges(0x2000, 0x1000, 5, &|_| {});
            assert!(
                reader_landed.load(Ordering::Acquire),
                "a sibling page access must not return before its bytes landed"
            );
        });

        release.wait();
        flusher.join().expect("flusher");
        reader.join().expect("reader");
        assert!(!list.is_guest_stale(0x1000, 0x2000));
    }

    #[test]
    fn signal_updates_sync_number() {
        let sync = Arc::new(std::sync::atomic::AtomicU64::new(1));
        let sync2 = sync.clone();
        let list = BufferModifiedRangeList::new(
            Box::new(|_, _, _| {}),
            Box::new(move || sync2.load(std::sync::atomic::Ordering::Relaxed)),
        );

        list.signal_modified(0x1000, 0x100);
        {
            let ranges = list.ranges.read();
            assert_eq!(ranges[0].sync_number, 1);
        }

        sync.store(5, std::sync::atomic::Ordering::Relaxed);
        list.signal_modified(0x1000, 0x100);
        {
            let ranges = list.ranges.read();
            assert_eq!(ranges[0].sync_number, 5);
        }
    }

    #[test]
    fn exclude_modified_regions_reentrant_flush_does_not_deadlock() {
        let flush_log = Arc::new(StdMutex::new(Vec::new()));
        let list = Arc::new(make_list_with_flush(5, flush_log.clone()));
        list.signal_modified(0x1100, 0x100);

        let list_cb = Arc::clone(&list);
        let visited = Arc::new(StdMutex::new(Vec::new()));
        let visited_cb = Arc::clone(&visited);

        // Simulate `Buffer::is_modified` faulting on a tracked page inside
        // `exclude_modified_regions` and re-entrantly triggering
        // `wait_for_and_flush_ranges` on the same list.
        list.exclude_modified_regions(0x1000, 0x300, &move |addr, sz| {
            visited_cb.lock().unwrap().push((addr, sz));
            list_cb.wait_for_and_flush_ranges(0x1000, 0x300, 10, &|_| {});
        });

        assert_eq!(
            *visited.lock().unwrap(),
            vec![(0x1000, 0x100), (0x1200, 0x100)]
        );
        assert_eq!(*flush_log.lock().unwrap(), vec![(0x1100, 0x100, 5)]);
        assert_eq!(list.count(), 0);
    }

    #[test]
    fn inherit_ranges_multiple_sources_into_same_target_after_registration() {
        let flush_a = Arc::new(StdMutex::new(Vec::new()));
        let flush_b = Arc::new(StdMutex::new(Vec::new()));
        let registered = Arc::new(StdMutex::new(Vec::new()));

        let src_a = Arc::new(make_list_with_flush(1, flush_a.clone()));
        let src_b = Arc::new(make_list_with_flush(1, flush_b.clone()));
        src_a.signal_modified(0x1000, 0x100);
        src_b.signal_modified(0x2000, 0x100);

        let target = Arc::new(make_list_with_flush(2, Arc::new(StdMutex::new(Vec::new()))));

        let reg_cb = registered.clone();
        let flush_a_cb = flush_a.clone();
        target.inherit_ranges(
            &src_a,
            0x1000,
            0x1000,
            Box::new(move |addr, sz, sync| flush_a_cb.lock().unwrap().push((addr, sz, sync))),
            Box::new(|| {}),
            &|_, _| {},
            &move |m| reg_cb.lock().unwrap().push(m),
            2,
        );

        // Merging a second source buffer while the migration Arc is already
        // registered (strong_count > 1) must append to the shared migration
        // instead of panicking.
        let reg_cb2 = registered.clone();
        let flush_b_cb = flush_b.clone();
        target.inherit_ranges(
            &src_b,
            0x2000,
            0x1000,
            Box::new(move |addr, sz, sync| flush_b_cb.lock().unwrap().push((addr, sz, sync))),
            Box::new(|| {}),
            &|_, _| {},
            &move |m| reg_cb2.lock().unwrap().push(m),
            2,
        );

        assert_eq!(registered.lock().unwrap().len(), 1);
        assert_eq!(target.count(), 2);

        target.wait_for_and_flush_ranges(0x1000, 0x2000, 10, &|_| {});
        assert_eq!(*flush_a.lock().unwrap(), vec![(0x1000, 0x100, 1)]);
        assert_eq!(*flush_b.lock().unwrap(), vec![(0x2000, 0x100, 1)]);
    }

    /// A list with a sync number that can be changed, starting at 1.
    fn make_list_with_sync() -> (BufferModifiedRangeList, Arc<AtomicUsize>) {
        let sync = Arc::new(AtomicUsize::new(1));
        let current = Arc::clone(&sync);
        let list = BufferModifiedRangeList::new(
            Box::new(|_, _, _| {}),
            Box::new(move || current.load(Ordering::Relaxed) as u64),
        );
        (list, sync)
    }

    /// `(address, size, sync_number)` of all ranges.
    fn ranges_of(list: &BufferModifiedRangeList) -> Vec<(u64, u64, u64)> {
        let ranges = list.ranges.read();
        ranges
            .iter()
            .map(|r| (r.address, r.size, r.sync_number))
            .collect()
    }

    #[test]
    fn completed_spans_are_clipped_and_leave_out_newer_ranges() {
        let (list, sync) = make_list_with_sync();
        list.signal_modified(0x1000, 0x400);
        list.signal_modified(0x3000, 0x400);
        sync.store(2, Ordering::Relaxed);
        list.signal_modified(0x1100, 0x100);

        assert_eq!(list.completed_spans(0, 0x10000, 0), []);
        assert_eq!(
            list.completed_spans(0, 0x10000, 1),
            [(0x1000, 0x100), (0x1200, 0x200), (0x3000, 0x400)]
        );
        assert_eq!(
            list.completed_spans(0x1080, 0x200, 2),
            [(0x1080, 0x80), (0x1100, 0x100), (0x1200, 0x80)]
        );
        assert_eq!(list.completed_spans(0x1400, 0x1C00, 2), []);
        assert_eq!(list.count(), 4, "only looked at");
    }

    #[test]
    fn write_back_of_completed_work_keeps_newer_ranges() {
        let (list, sync) = make_list_with_sync();
        list.signal_modified(0x1000, 0x400);
        sync.store(2, Ordering::Relaxed);
        list.signal_modified(0x1100, 0x100);

        let written = StdMutex::new(Vec::new());
        let write = |addr, size| written.lock().unwrap().push((addr, size));
        assert!(!list.write_back_completed(0x1000, 0x400, 0, &write));
        assert!(!list.write_back_completed(0x1100, 0x100, 1, &write));
        assert!(!list.write_back_completed(0x2000, 0x1000, 2, &write));
        assert_eq!(*written.lock().unwrap(), []);

        // Ranges reaching out of the region are split.
        assert!(list.write_back_completed(0x1080, 0x200, 1, &write));
        let mut spans = std::mem::take(&mut *written.lock().unwrap());
        spans.sort_unstable();
        assert_eq!(spans, [(0x1080, 0x80), (0x1200, 0x80)]);
        assert_eq!(
            ranges_of(&list),
            [(0x1000, 0x80, 1), (0x1100, 0x100, 2), (0x1280, 0x180, 1)]
        );

        // What the CPU overwrote in the meantime is not written either.
        list.clear(0x1000, 0x40);
        assert!(list.write_back_completed(0x1000, 0x400, 2, &write));
        let mut spans = std::mem::take(&mut *written.lock().unwrap());
        spans.sort_unstable();
        assert_eq!(spans, [(0x1040, 0x40), (0x1100, 0x100), (0x1280, 0x180)]);
        assert_eq!(list.count(), 0);
    }

    #[test]
    fn write_back_of_completed_work_is_visible_until_it_lands() {
        let (list, _sync) = make_list_with_sync();
        list.signal_modified(0x1000, 0x100);
        let calls = AtomicUsize::new(0);
        assert!(list.write_back_completed(0x1000, 0x1000, 1, &|addr, size| {
            calls.fetch_add(1, Ordering::Relaxed);
            assert!(!list.has_range(addr, size));
            assert!(list.is_guest_stale(addr, size));
        }));
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert!(!list.is_guest_stale(0x1000, 0x100));
    }

    #[test]
    fn completed_work_is_only_written_back_by_the_list_owning_it() {
        let source = Arc::new(make_list(1));
        source.signal_modified(0x1000, 0x100);
        let target = Arc::new(make_list(2));
        let registered = StdMutex::new(Vec::new());
        target.inherit_ranges(
            &source,
            0x1000,
            0x1000,
            Box::new(|_, _, _| {}),
            Box::new(|| {}),
            &|_, _| {},
            &|migration| registered.lock().unwrap().push(migration),
            2,
        );

        assert!(
            !source.write_back_completed(0x1000, 0x100, 1, &|_, _| panic!("belongs to the target"))
        );
        // The bytes only get to the buffer of the target with sync 2.
        assert_eq!(target.completed_spans(0x1000, 0x100, 1), []);
        assert_eq!(target.completed_spans(0x1000, 0x100, 2), [(0x1000, 0x100)]);
    }

    #[test]
    fn signal_modified_same_sync_containment_and_adjacent_coalescing() {
        let (list, sync) = make_list_with_sync();
        // Contained writes at the same sync must NOT split the enclosing range.
        list.signal_modified(0x1000, 0x4000);
        assert!(list.is_covered_at_sync(0x1000, 0x4000, 1));
        assert!(list.is_covered_at_sync(0x2000, 0x100, 1));
        list.signal_modified(0x2000, 0x100);
        list.signal_modified(0x4F00, 0x100);
        assert_eq!(ranges_of(&list), [(0x1000, 0x4000, 1)]);

        // Adjacent right, adjacent left, and bridging writes at the same sync coalesce into 1.
        list.signal_modified(0x5000, 0x1000);
        assert_eq!(ranges_of(&list), [(0x1000, 0x5000, 1)]);
        list.signal_modified(0x8000, 0x1000);
        assert_eq!(ranges_of(&list), [(0x1000, 0x5000, 1), (0x8000, 0x1000, 1)]);
        list.signal_modified(0x6000, 0x2000);
        assert_eq!(ranges_of(&list), [(0x1000, 0x8000, 1)]);
        assert!(list.is_covered_at_sync(0x3400, 0x200, 1));

        // Partial overlap at the same sync extends & merges cleanly without splitting.
        // `[0x1000..0x9000)` + `[0x9800..0xA000)` bridged by `[0x8800..0x9A00)` -> `[0x1000..0xA000)`.
        list.signal_modified(0x9800, 0x800);
        assert_eq!(ranges_of(&list), [(0x1000, 0x8000, 1), (0x9800, 0x800, 1)]);
        list.signal_modified(0x8800, 0x1200);
        assert_eq!(ranges_of(&list), [(0x1000, 0x9000, 1)]);

        // Different sync number MUST NOT merge with adjacent older sync.
        sync.store(2, Ordering::Relaxed);
        list.signal_modified(0xA000, 0x1000);
        assert_eq!(ranges_of(&list), [(0x1000, 0x9000, 1), (0xA000, 0x1000, 2)]);
        assert!(!list.is_covered_at_sync(0x1000, 0x100, 2));
        assert!(list.is_covered_at_sync(0xA000, 0x400, 2));
    }

    #[test]
    fn min_sync_number_fast_tracks_inserts_overwrites_and_removals() {
        let (list, sync) = make_list_with_sync();
        assert_eq!(list.min_sync_number_fast(), u64::MAX);

        sync.store(5, Ordering::Relaxed);
        list.signal_modified(0x1000, 0x1000);
        assert_eq!(list.min_sync_number_fast(), 5);

        sync.store(8, Ordering::Relaxed);
        list.signal_modified(0x3000, 0x1000);
        assert_eq!(list.min_sync_number_fast(), 5);

        // Overwriting the minimum-sync range advances `min_sync_number_fast` to 8.
        sync.store(10, Ordering::Relaxed);
        list.signal_modified(0x1000, 0x1000);
        assert_eq!(list.min_sync_number_fast(), 8);

        // Writing back completed sync 8 advances `min_sync_number_fast` to 10.
        assert!(list.write_back_completed(0x0, 0x10000, 8, &|_, _| {}));
        assert_eq!(list.min_sync_number_fast(), 10);

        // Clearing remaining range returns `min_sync_number_fast` to `u64::MAX`.
        list.clear(0x1000, 0x1000);
        assert_eq!(list.min_sync_number_fast(), u64::MAX);

        // `clear_all` also resets to `u64::MAX`.
        list.signal_modified(0x2000, 0x1000);
        assert_eq!(list.min_sync_number_fast(), 10);
        list.clear_all();
        assert_eq!(list.min_sync_number_fast(), u64::MAX);
    }

    #[test]
    fn migration_target_dropped_does_not_uaf_on_wait_for_and_flush() {
        let from = Arc::new(make_list(1));
        from.signal_modified(0x1000, 0x1000);

        let target = Arc::new(make_list(2));
        let registered = StdMutex::new(Vec::new());
        target.inherit_ranges(
            &from,
            0x1000,
            0x1000,
            Box::new(|_, _, _| {}),
            Box::new(|| {}),
            &|_, _| {},
            &|migration| registered.lock().unwrap().push(migration),
            2,
        );
        // Drop the migration target (simulating disposal/merge of the new buffer
        // while the old buffer is still executing `external_flush`).
        drop(target);

        let result = from.wait_for_and_flush_ranges_coalesced(0x1000, 0x1000, 0, 10, &|_| {
            panic!("dropped migration target must not wait on GPU sync")
        });
        assert_eq!(result, (Vec::new(), false));
    }

    #[test]
    fn inherit_ranges_a_to_b_to_c_forwards_after_b_is_dropped() {
        let flush_a = Arc::new(StdMutex::new(Vec::new()));
        let flush_b = Arc::new(StdMutex::new(Vec::new()));
        let flush_c = Arc::new(StdMutex::new(Vec::new()));
        let registered = Arc::new(StdMutex::new(Vec::new()));

        let list_a = Arc::new(make_list_with_flush(1, flush_a.clone()));
        list_a.signal_modified(0x1000, 0x200);

        let list_b = Arc::new(make_list_with_flush(2, flush_b.clone()));
        let reg_ab = registered.clone();
        let flush_a_cb = flush_a.clone();
        list_b.inherit_ranges(
            &list_a,
            0x1000,
            0x1000,
            Box::new(move |addr, sz, sync| flush_a_cb.lock().unwrap().push((addr, sz, sync))),
            Box::new(|| {}),
            &|_, _| {},
            &move |m| reg_ab.lock().unwrap().push(m),
            2,
        );

        let list_c = Arc::new(make_list_with_flush(3, flush_c));
        list_c.inherit_ranges(
            &list_b,
            0x1000,
            0x2000,
            Box::new(move |addr, sz, sync| flush_b.lock().unwrap().push((addr, sz, sync))),
            Box::new(|| {}),
            &|_, _| {},
            &move |m| registered.lock().unwrap().push(m),
            3,
        );

        // Drop intermediate `list_b`: path compression must keep `list_a`
        // forwarding straight into `list_c` so `list_c` flushes `list_a`'s range.
        drop(list_b);

        let (removed, has_newer) =
            list_a.wait_for_and_flush_ranges_coalesced(0x1000, 0x200, 0, 10, &|_| {});
        assert!(!has_newer);
        assert_eq!(removed, vec![(0x1000, 0x200)]);
        assert_eq!(*flush_a.lock().unwrap(), vec![(0x1000, 0x200, 1)]);
        assert_eq!(list_c.count(), 0);
    }

    #[test]
    fn subpage_probe_state_and_nonblocking_clear() {
        let list = make_list(10);
        list.signal_modified(0x1000, 0x100);

        // GPU sync 10 is newer than completed_sync 5 (and unknown 0).
        assert!(list.has_any_newer_than(0x1000, 0x1000, 5));
        assert!(list.has_any_newer_than(0x1000, 0x1000, 0));
        assert!(!list.has_any_newer_than(0x1000, 0x1000, 10));
        assert!(!list.has_any_newer_than(0x1000, 0x1000, 12));

        // Disjoint access on same page while sync 10 is incomplete.
        assert_eq!(
            list.probe_subpage_state(0x1000, 0x1000, 0x1200, 0x1204, 5),
            SubPageRangeState::Disjoint
        );
        // Hit access on same page while sync 10 is incomplete.
        assert_eq!(
            list.probe_subpage_state(0x1000, 0x1000, 0x1020, 0x1024, 5),
            SubPageRangeState::HitNoInFlight
        );
        // Once sync 10 completed, disjoint vs hit both report AllCompleted*.
        assert_eq!(
            list.probe_subpage_state(0x1000, 0x1000, 0x1200, 0x1204, 10),
            SubPageRangeState::AllCompletedDisjoint
        );
        assert_eq!(
            list.probe_subpage_state(0x1000, 0x1000, 0x1020, 0x1024, 10),
            SubPageRangeState::AllCompletedHit
        );

        // Non-blocking clear punches a clean hole without blocking.
        assert!(list.try_clear_nonblocking(0x1020, 0x20));
        assert!(!list.has_range(0x1020, 0x20));
        assert!(list.has_range(0x1000, 0x20));
        assert!(list.has_range(0x1040, 0xC0));

        // In-flight write-back overlapping [0x1040, 0x1080) makes probe return
        // HitInFlight and try_clear_nonblocking refuse without mutating ranges.
        let guard = list.in_flight.begin(&[(0x1040, 0x40)]);
        assert_eq!(
            list.probe_subpage_state(0x1000, 0x1000, 0x1050, 0x1054, 5),
            SubPageRangeState::HitInFlight
        );
        assert!(!list.try_clear_nonblocking(0x1050, 0x10));
        assert!(list.has_range(0x1050, 0x10));
        // Disjoint bytes on the same page remain Disjoint and clearable.
        assert_eq!(
            list.probe_subpage_state(0x1000, 0x1000, 0x1200, 0x1204, 5),
            SubPageRangeState::Disjoint
        );
        assert!(list.try_clear_nonblocking(0x1000, 0x10));
        assert!(!list.has_range(0x1000, 0x10));
        drop(guard);

        // After in-flight completes, clearing succeeds.
        assert!(list.try_clear_nonblocking(0x1050, 0x10));
        assert!(!list.has_range(0x1050, 0x10));
    }

    #[test]
    fn subpage_probe_distinguishes_completed_and_earlier_slot_on_double_buffered_page() {
        let sync = Arc::new(AtomicU64::new(100));
        let sync_clone = Arc::clone(&sync);
        let list = BufferModifiedRangeList::new(
            Box::new(|_, _, _| {}),
            Box::new(move || sync_clone.load(Ordering::Relaxed)),
        );

        // Double-buffered 4 KiB page: slot A written at sync 100, slot B at sync 105.
        list.signal_modified(0x1000, 0x40);
        sync.store(105, Ordering::Relaxed);
        list.signal_modified(0x1100, 0x40);

        // When sync 100 has completed but sync 105 is still in flight:
        // - reading slot A sees HitCompletedOnDirtyPage (0 ms drain possible)
        // - reading slot B sees HitNoInFlight (at page's newest sync)
        // - reading disjoint bytes sees Disjoint.
        assert_eq!(
            list.probe_subpage_state(0x1000, 0x1000, 0x1000, 0x1008, 100),
            SubPageRangeState::HitCompletedOnDirtyPage
        );
        assert_eq!(
            list.probe_subpage_state(0x1000, 0x1000, 0x1100, 0x1108, 100),
            SubPageRangeState::HitNoInFlight
        );
        assert_eq!(
            list.probe_subpage_state(0x1000, 0x1000, 0x1200, 0x1208, 100),
            SubPageRangeState::Disjoint
        );

        // When neither sync has completed (completed_sync = 95), slot A still
        // reports HitEarlierSyncOnDirtyPage (sync 100 < page_max 105).
        assert_eq!(
            list.probe_subpage_state(0x1000, 0x1000, 0x1000, 0x1008, 95),
            SubPageRangeState::HitEarlierSyncOnDirtyPage
        );
        assert_eq!(
            list.probe_subpage_state(0x1000, 0x1000, 0x1100, 0x1108, 95),
            SubPageRangeState::HitNoInFlight
        );

        // Once sync 105 completes, both slots report AllCompletedHit.
        assert_eq!(
            list.probe_subpage_state(0x1000, 0x1000, 0x1000, 0x1008, 105),
            SubPageRangeState::AllCompletedHit
        );
    }

    #[test]
    fn is_empty_fast_tracks_ranges_and_in_flight_transitions() {
        use std::sync::Barrier;

        let list = make_list(1);
        assert!(list.is_empty_fast());
        assert!(!list.is_guest_stale(0x1000, 0x1000));

        // Signal -> non-empty; clear -> empty again.
        list.signal_modified(0x1000, 0x1000);
        assert!(!list.is_empty_fast());
        assert!(list.is_guest_stale(0x1000, 0x1000));
        assert!(!list.is_guest_stale(0x2000, 0x1000));
        list.clear(0x1000, 0x1000);
        assert!(list.is_empty_fast());

        // Signal -> clear_all -> empty again.
        list.signal_modified(0x2000, 0x1000);
        assert!(!list.is_empty_fast());
        list.clear_all();
        assert!(list.is_empty_fast());

        // While `write_back_completed` has moved the last range into `in_flight`
        // (`min_sync_number_fast() == u64::MAX`), `is_empty_fast()` MUST stay
        // `false` until the write-back lands.
        list.signal_modified(0x1000, 0x1000);
        assert!(!list.is_empty_fast());
        let saw_in_flight = AtomicBool::new(false);
        assert!(list.write_back_completed(0x1000, 0x1000, 1, &|addr, sz| {
            assert_eq!(list.min_sync_number_fast(), u64::MAX);
            assert!(!list.is_empty_fast());
            assert!(list.is_guest_stale(addr, sz));
            saw_in_flight.store(true, Ordering::Relaxed);
        }));
        assert!(saw_in_flight.load(Ordering::Relaxed));
        assert!(list.is_empty_fast());
        assert!(!list.is_guest_stale(0x1000, 0x1000));

        // Same invariant across threads during `wait_for_and_flush_ranges_coalesced`.
        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let entered_cb = Arc::clone(&entered);
        let release_cb = Arc::clone(&release);
        let threaded = Arc::new(BufferModifiedRangeList::new(
            Box::new(move |_, _, _| {
                entered_cb.wait();
                release_cb.wait();
            }),
            Box::new(|| 1),
        ));
        assert!(threaded.is_empty_fast());
        threaded.signal_modified(0x4000, 0x1000);
        assert!(!threaded.is_empty_fast());

        let flusher_list = Arc::clone(&threaded);
        let flusher = std::thread::spawn(move || {
            flusher_list.wait_for_and_flush_ranges_coalesced(0x4000, 0x1000, 0, 5, &|_| {});
        });
        entered.wait();
        assert_eq!(threaded.min_sync_number_fast(), u64::MAX);
        assert!(!threaded.is_empty_fast());
        assert!(threaded.is_guest_stale(0x4000, 0x1000));
        release.wait();
        flusher.join().expect("flusher");
        assert!(threaded.is_empty_fast());

        // `exclude_modified_regions` fast paths: empty, non-overlapping, and overlapping.
        let seen = StdMutex::new(Vec::new());
        let record = |addr, sz| seen.lock().unwrap().push((addr, sz));
        threaded.exclude_modified_regions(0x4000, 0x2000, &record);
        assert_eq!(*seen.lock().unwrap(), [(0x4000, 0x2000)]);

        seen.lock().unwrap().clear();
        threaded.signal_modified(0x5000, 0x100);
        // Disjoint query hits the zero-allocation no-overlap fast path.
        threaded.exclude_modified_regions(0x4000, 0x1000, &record);
        assert_eq!(*seen.lock().unwrap(), [(0x4000, 0x1000)]);

        // Overlapping query still excludes the GPU-modified sub-range.
        seen.lock().unwrap().clear();
        threaded.exclude_modified_regions(0x4F00, 0x300, &record);
        assert_eq!(*seen.lock().unwrap(), [(0x4F00, 0x100), (0x5100, 0x100)]);
    }
}
