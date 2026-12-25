// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! GPU-modified buffer range tracking.
//!
//! Tracks which byte ranges within a buffer have been modified by the GPU.
//! These ranges cannot be updated from CPU until a sync point is reached.
//! At sync, write tracking fires, waits for GPU sync, and flushes data back.
//!
//! Corresponds to C# `Ryujinx.Graphics.Gpu.Memory.BufferModifiedRangeList`.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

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

    /// Whether a pending write-back overlaps `[address, end_address)`.
    fn overlaps(&self, address: u64, end_address: u64) -> bool {
        self.count.load(Ordering::Acquire) != 0
            && Self::any_overlap(&self.spans.lock(), address, end_address)
    }

    /// Block until no pending write-back overlaps `[address, end_address)`.
    fn wait(&self, address: u64, end_address: u64) {
        if self.count.load(Ordering::Acquire) == 0 {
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

/// Tracks GPU-modified byte ranges within a buffer.
///
/// This is a sorted, non-overlapping list of modified ranges. When new
/// modifications come in, existing ranges are split/merged as needed.
pub struct BufferModifiedRangeList {
    /// The sorted ranges. Protected by `RwLock` for concurrent access.
    ranges: RwLock<Vec<BufferModifiedRange>>,
    /// Write-backs removed from `ranges` that have not landed yet.
    in_flight: InFlightFlushes,
    /// Flush action for the parent buffer.
    flush_action: BufferFlushAction,
    /// Source migration (if any). Set during buffer merges.
    source: RwLock<Option<Arc<BufferMigration>>>,
    /// Migration target. If set, operations forward to this list.
    migration_target: RwLock<Option<*const Self>>,
    /// Unique ID for this range list (used as `parent_id` on ranges).
    id: u64,
    /// Sync number accessor.
    sync_number_fn: Box<dyn Fn() -> u64 + Send + Sync>,
}

// Safety: The raw pointer in migration_target is only used for forwarding
// during WaitForAndFlushRanges / RemoveRangesAndFlush. The target always
// outlives the migration because it is the NEW buffer's range list.
unsafe impl Send for BufferModifiedRangeList {}
unsafe impl Sync for BufferModifiedRangeList {}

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
            in_flight: InFlightFlushes::default(),
            flush_action,
            source: RwLock::new(None),
            migration_target: RwLock::new(None),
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

    // -----------------------------------------------------------------------
    // Core range operations
    // -----------------------------------------------------------------------

    /// Signal that a region has been modified by the GPU.
    ///
    /// Cuts into any overlapping existing ranges and inserts the new one.
    pub fn signal_modified(&self, address: u64, size: u64) {
        let end_address = address + size;
        let sync_number = (self.sync_number_fn)();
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
            return;
        }

        if count == 1 {
            let idx = first;
            let r = &ranges[idx];

            if r.address == address && r.end_address() == end_address {
                // Exact match -- just update.
                ranges[idx].sync_number = sync_number;
                ranges[idx].parent_id = self.id;
                return;
            }

            let r_addr = r.address;
            let r_end = r.end_address();
            let r_sync = r.sync_number;
            let r_parent = r.parent_id;

            if r_addr < address {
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
                    // Insert new range after the left portion, then the right.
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
                    return;
                }

                // Insert new range after.
                let pos = idx + 1;
                ranges.insert(
                    pos,
                    BufferModifiedRange {
                        address,
                        size,
                        sync_number,
                        parent_id: self.id,
                    },
                );
                return;
            }

            // r_addr >= address
            if r_end > end_address {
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
                return;
            }

            // Fully contained -- replace.
            ranges[idx] = BufferModifiedRange {
                address,
                size,
                sync_number,
                parent_id: self.id,
            };
            return;
        }

        // Multiple overlaps (`first..first + count`).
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
    }

    /// Calls `action` for sub-ranges of `[address, address+size)` that are
    /// NOT covered by any modified range. Used for loading unmodified data.
    ///
    /// Waits for write-backs into the region that are still in flight, so the
    /// loaded guest bytes never predate GPU data that just left the list.
    pub fn exclude_modified_regions(&self, address: u64, size: u64, action: &dyn Fn(u64, u64)) {
        // Compute uncovered sub-ranges under the read lock, then release it
        // BEFORE invoking `action`: `action` (e.g. `Buffer::is_modified`) may
        // read tracked guest pages, trigger a page-fault tracking signal, and
        // re-entrantly call `wait_for_and_flush_ranges` (write lock) on this
        // exact list.
        let sub_ranges: Vec<(u64, u64)> = {
            let ranges = self.ranges.read();
            let end = address.saturating_add(size);
            let mut out = Vec::new();
            let mut current = address;

            let first = ranges.partition_point(|r| r.end_address() <= address);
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
            out
        };
        self.in_flight.wait(address, address.saturating_add(size));

        for (addr, len) in sub_ranges {
            action(addr, len);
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
        // The list must be checked first: a range moves from the list to
        // `in_flight`, never back.
        self.has_range(address, size)
            || self
                .in_flight
                .overlaps(address, address.saturating_add(size))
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
        // Check migration target -- forward if needed (drop lock first).
        if let Some(target_ptr) = *self.migration_target.read() {
            // Safety: target outlives this list.
            let target_ref = unsafe { &*target_ptr };
            return target_ref.wait_for_and_flush_ranges_coalesced(
                address,
                size,
                coalesce_max_bytes,
                current_sync,
                wait_sync_fn,
            );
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
            let landing = self.in_flight.begin(&merged);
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
        &self,
        from: &Self,
        from_parent_address: u64,
        from_parent_size: u64,
        from_flush_action: BufferFlushAction,
        from_dispose_action: Box<dyn Fn() + Send + Sync>,
        register_range_action: &dyn Fn(u64, u64),
        register_migration_fn: &dyn Fn(Arc<BufferMigration>),
        current_sync: u64,
    ) {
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

        // Set migration target on source.
        {
            let mut target = from.migration_target.write();
            *target = Some(std::ptr::from_ref::<Self>(self));
        }

        // Add inherited ranges.
        {
            let mut ranges = self.ranges.write();
            for r in &inherited {
                let pos = ranges
                    .binary_search_by_key(&r.address, |r| r.address)
                    .unwrap_or_else(|p| p);
                ranges.insert(pos, r.clone());
            }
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

    /// Drop or trim the list entries overlapping `[address, address+size)`.
    fn clear_entries(&self, address: u64, size: u64) {
        let end_address = address + size;
        let mut ranges = self.ranges.write();

        let overlaps: Vec<usize> = ranges
            .iter()
            .enumerate()
            .filter(|(_, r)| r.overlaps_with(address, end_address))
            .map(|(i, _)| i)
            .collect();

        if overlaps.is_empty() {
            return;
        }

        if overlaps.len() == 1 {
            let idx = overlaps[0];
            Self::clear_part_inner(&mut ranges, idx, address, end_address);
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
    }

    /// Clear all ranges.
    pub fn clear_all(&self) {
        self.ranges.write().clear();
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
        let list = make_list(1);
        list.signal_modified(0x1000, 0x200);
        // Overwrite right half.
        list.signal_modified(0x1100, 0x100);
        assert_eq!(list.count(), 2);
        let ranges = list.ranges.read();
        assert_eq!(ranges[0].address, 0x1000);
        assert_eq!(ranges[0].size, 0x100);
        assert_eq!(ranges[1].address, 0x1100);
        assert_eq!(ranges[1].size, 0x100);
    }

    #[test]
    fn signal_modified_splits_both() {
        let list = make_list(1);
        list.signal_modified(0x1000, 0x300);
        // Overwrite middle.
        list.signal_modified(0x1100, 0x100);
        assert_eq!(list.count(), 3);
        let ranges = list.ranges.read();
        assert_eq!(ranges[0].address, 0x1000);
        assert_eq!(ranges[0].size, 0x100);
        assert_eq!(ranges[1].address, 0x1100);
        assert_eq!(ranges[1].size, 0x100);
        assert_eq!(ranges[2].address, 0x1200);
        assert_eq!(ranges[2].size, 0x100);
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

        let src_a = make_list_with_flush(1, flush_a.clone());
        let src_b = make_list_with_flush(1, flush_b.clone());
        src_a.signal_modified(0x1000, 0x100);
        src_b.signal_modified(0x2000, 0x100);

        let target = make_list_with_flush(2, Arc::new(StdMutex::new(Vec::new())));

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
}
