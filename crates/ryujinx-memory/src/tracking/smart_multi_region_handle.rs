// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Smart multi-region handle with on-demand handle creation.
//!
//! Mirrors C# `SmartMultiRegionHandle`.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use parking_lot::Mutex;

use super::InlineBuf;
use super::MemoryTracking;
use super::flags::RegionFlags;
use super::flush_batched_reprotects;
use super::region_handle::RegionHandle;
use super::signals::{PreciseRegionSignal, RegionSignal};

/// A multi-region handle that attempts to segment a region's handles into
/// the regions requested.
///
/// This avoids iterating over granular chunks for canonically large regions.
/// If minimum granularity is to be expected, use
/// [`super::MultiRegionHandle`].
///
/// Mirrors C# `SmartMultiRegionHandle`: the handle list starts empty; as
/// regions are queried they are added to the slot at their start index, and
/// when a region being added overlaps another, the existing region is split.
pub struct SmartMultiRegionHandle {
    /// A list of region handles starting at each granularity size increment.
    handles: Mutex<Vec<Option<Arc<RegionHandle>>>>,
    address: u64,
    granularity: u64,
    size: u64,
    tracking: MemoryTracking,
    id: i32,
    /// Mirrors C# `Dirty`; shared (`Arc`) with the child handles' parent
    /// write signal (C# `Parent?.SignalWrite()`).
    dirty: Arc<AtomicBool>,
}

impl SmartMultiRegionHandle {
    /// Create a new smart multi-region handle.
    ///
    /// Mirrors the C# `SmartMultiRegionHandle` constructor.
    pub(crate) fn new(
        tracking: &MemoryTracking,
        address: u64,
        size: u64,
        granularity: u64,
        id: i32,
    ) -> Self {
        #[allow(clippy::cast_possible_truncation)]
        let count = (size / granularity) as usize;

        // Clone the tracking reference to store.
        // `SmartMultiRegionHandle` needs its own reference since it creates
        // handles on demand.
        let tracking_clone = MemoryTracking {
            inner: Arc::clone(tracking.inner()),
        };

        Self {
            handles: Mutex::new(vec![None; count]),
            address,
            granularity,
            size,
            tracking: tracking_clone,
            id,
            dirty: Arc::new(AtomicBool::new(true)),
        }
    }

    /// Whether any sub-region is dirty. Mirrors C# `Dirty`.
    #[must_use]
    pub fn dirty(&self) -> bool {
        self.dirty.load(Ordering::Acquire)
    }

    /// Signal that a write occurred. Mirrors C# `SignalWrite`.
    pub fn signal_write(&self) {
        self.dirty.store(true, Ordering::Release);
    }

    /// Wire a freshly created handle's parent write notification to the
    /// shared dirty flag. Mirrors C# `handle.Parent = this`.
    fn wire_parent(&self, handle: &RegionHandle) {
        handle.set_parent_dirty_flag(Arc::clone(&self.dirty));
    }

    /// Convert a handle count to a byte size. Mirrors C# `HandlesToBytes`.
    const fn handles_to_bytes(&self, handles: usize) -> u64 {
        handles as u64 * self.granularity
    }

    /// Force a range of handles dirty. Mirrors C# `ForceDirty(ulong, ulong)`.
    pub fn force_dirty(&self, address: u64, size: u64) {
        let handles = self.handles.lock();
        for handle in handles.iter().flatten() {
            if handle.overlaps_with(address, size) {
                handle.force_dirty();
            }
        }
    }

    /// Register an action on all existing handles. The action receives each
    /// handle's (aligned) address and size, and is automatically removed
    /// from a handle after it runs.
    ///
    /// Mirrors C# `RegisterAction(RegionSignal)`.
    pub fn register_action(&self, action: RegionSignal) {
        let action: Arc<dyn Fn(u64, u64) + Send + Sync> = Arc::from(action);
        let mut newly_armed = InlineBuf::<Arc<RegionHandle>, 16>::new();
        {
            let handles = self.handles.lock();
            for handle in handles.iter().flatten() {
                let (handle_address, handle_size) = (handle.address(), handle.size());
                let shared = Arc::clone(&action);
                let wrapped: Arc<dyn Fn(u64, u64) + Send + Sync> =
                    Arc::new(move |_address, _size| shared(handle_address, handle_size));
                if handle.set_pre_action_shared_flag(wrapped) {
                    newly_armed.push(Arc::clone(handle));
                }
            }
        }
        if let Some(first) = newly_armed.iter().next() {
            let tracking = first.tracking();
            let mut pending = Vec::with_capacity(newly_armed.len() * 2);
            let _lock = tracking.tracking_lock.lock();
            for handle in newly_armed.iter() {
                handle.update_regions_protection_for_arm_deferred(&mut pending);
            }
            flush_batched_reprotects(tracking, &mut pending);
        }
    }

    /// Register a precise action on all existing handles. The action
    /// receives each handle's (aligned) address and size.
    ///
    /// Mirrors C# `RegisterPreciseAction(PreciseRegionSignal)`.
    pub fn register_precise_action(&self, action: PreciseRegionSignal) {
        let action: Arc<dyn Fn(u64, u64, bool) -> bool + Send + Sync> = Arc::from(action);
        let handles = self.handles.lock();
        for handle in handles.iter().flatten() {
            let (handle_address, handle_size) = (handle.address(), handle.size());
            let shared = Arc::clone(&action);
            handle.register_precise_action(Box::new(move |_address, _size, write| {
                shared(handle_address, handle_size, write)
            }));
        }
    }

    /// Query all modified sub-regions. Mirrors C# `QueryModified(Action)`.
    pub fn query_modified(&self, action: &dyn Fn(u64, u64)) {
        if !self.dirty.swap(false, Ordering::AcqRel) {
            return;
        }

        self.query_modified_range(self.address, self.size, action);
    }

    /// Split the handle at `handle_index` so that it ends where the handle
    /// at `split_index` begins.
    ///
    /// Mirrors C# `SplitHandle`: the old handle is disposed (dropped, which
    /// unlinks it from its virtual regions), and its pre-action is inherited
    /// by both split halves.
    fn split_handle(
        &self,
        handles: &mut [Option<Arc<RegionHandle>>],
        handle_index: usize,
        split_index: usize,
    ) {
        let handle = handles[handle_index]
            .take()
            .expect("split_handle requires a handle at handle_index");

        let address = self.address + self.handles_to_bytes(handle_index);
        let size = self.handles_to_bytes(split_index - handle_index);

        // First, the target handle must be removed. Its data can still be
        // used to determine the new handles.
        let signal = handle.pre_action_shared();
        let old_size = handle.size();
        drop(handle); // Mirrors C# `handle.Dispose()`.

        let split_low = self
            .tracking
            .begin_tracking(address, size, self.id, RegionFlags::NONE);
        self.wire_parent(&split_low);
        if let Some(signal) = &signal {
            split_low.register_action_shared(Arc::clone(signal));
        }
        handles[handle_index] = Some(Arc::new(split_low));

        let split_high = self.tracking.begin_tracking(
            address + size,
            old_size - size,
            self.id,
            RegionFlags::NONE,
        );
        self.wire_parent(&split_high);
        if let Some(signal) = &signal {
            split_high.register_action_shared(Arc::clone(signal));
        }
        handles[split_index] = Some(Arc::new(split_high));
    }

    /// Create a handle at `start_handle`, extending up to `last_handle`
    /// unless an existing handle is found first. An overlapping preceding
    /// handle is split instead (which fills the slot at `start_handle`).
    ///
    /// Mirrors C# `CreateHandle`; on return `handles[start_handle]` is
    /// always populated.
    fn create_handle(
        &self,
        handles: &mut [Option<Arc<RegionHandle>>],
        start_handle: usize,
        last_handle: usize,
    ) {
        let start_address = self.address + self.handles_to_bytes(start_handle);

        // Scan for the first handle before us. If it's overlapping us, it
        // must be split.
        for i in (0..start_handle).rev() {
            if handles[i].is_some() {
                let end_address = handles[i].as_ref().map_or(0, |h| h.end_address());
                if end_address > start_address {
                    self.split_handle(handles, i, start_handle);
                    return; // The remainder of this handle should be filled in later on.
                }

                break;
            }
        }

        // Scan for handles after us. We should create a handle that goes up
        // to this handle's start point, if present.
        for i in (start_handle + 1)..=last_handle {
            if handles[i].is_some() {
                // Fill up to the found handle.
                let handle = self.tracking.begin_tracking(
                    start_address,
                    self.handles_to_bytes(i - start_handle),
                    self.id,
                    RegionFlags::NONE,
                );
                self.wire_parent(&handle);
                handles[start_handle] = Some(Arc::new(handle));
                return;
            }
        }

        // Can fill the whole range.
        let handle = self.tracking.begin_tracking(
            start_address,
            self.handles_to_bytes(1 + last_handle - start_handle),
            self.id,
            RegionFlags::NONE,
        );
        self.wire_parent(&handle);
        handles[start_handle] = Some(Arc::new(handle));
    }

    /// Query modified sub-regions within a specific address range.
    ///
    /// Mirrors C# `QueryModified(ulong, ulong, Action)`.
    pub fn query_modified_range(&self, address: u64, size: u64, action: &dyn Fn(u64, u64)) {
        self.query_modified_impl(address, size, action, None);
    }

    /// Query modified sub-regions within a specific address range, with
    /// sequence number deduplication: a handle already checked with the same
    /// sequence number is skipped.
    ///
    /// Mirrors C# `QueryModified(ulong, ulong, Action, int)`.
    pub fn query_modified_seq(
        &self,
        address: u64,
        size: u64,
        action: &dyn Fn(u64, u64),
        sequence_number: i32,
    ) {
        self.query_modified_impl(address, size, action, Some(sequence_number));
    }

    /// Shared body of the two C# `QueryModified` overloads (they differ only
    /// in the sequence-number check and update).
    #[allow(clippy::cast_possible_truncation)]
    fn query_modified_impl(
        &self,
        address: u64,
        size: u64,
        action: &dyn Fn(u64, u64),
        sequence_number: Option<i32>,
    ) {
        let start_handle = ((address - self.address) / self.granularity) as usize;
        let last_handle = ((address + size - 1 - self.address) / self.granularity) as usize;

        let mut rg_start = self.address + start_handle as u64 * self.granularity;
        let mut rg_size = 0_u64;

        let end_address = self.address + (last_handle as u64 + 1) * self.granularity;

        let mut handles = self.handles.lock();
        let mut i = start_handle;

        while i <= last_handle {
            if handles[i].is_none() {
                // Missing handle. A new handle must be created.
                self.create_handle(&mut handles, i, last_handle);
            }

            if handles[i]
                .as_ref()
                .is_some_and(|handle| handle.end_address() > end_address)
            {
                // End address of handle is beyond the end of the search.
                // Force a split.
                self.split_handle(&mut handles, i, last_handle + 1);
            }

            let handle = Arc::clone(handles[i].as_ref().expect("create_handle fills the slot"));

            let is_dirty = sequence_number.map_or_else(
                || handle.dirty(),
                |seq| handle.dirty() && seq != handle.sequence_number(),
            );

            if is_dirty {
                rg_size += handle.size();
                handle.reprotect(false);
            } else {
                // Submit the region scanned so far as dirty
                if rg_size != 0 {
                    action(rg_start, rg_size);
                    rg_size = 0;
                }

                rg_start = handle.end_address();
            }

            if let Some(seq) = sequence_number {
                handle.set_sequence_number(seq);
            }

            i += (handle.size() / self.granularity) as usize;
        }

        drop(handles);

        if rg_size != 0 {
            action(rg_start, rg_size);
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
    fn lazy_creation() {
        let tracking = make_tracking();
        let smart = tracking.begin_smart_granular_tracking(0x0, 0x4000, 0x1000, 0);
        assert!(smart.dirty());

        let total = Arc::new(AtomicU64::new(0));
        let t = total.clone();
        smart.query_modified(&move |_addr, size| {
            t.fetch_add(size, Ordering::Relaxed);
        });
        // All pages dirty on first query
        assert_eq!(total.load(Ordering::Relaxed), 0x4000);
    }

    #[test]
    fn not_dirty_after_query() {
        let tracking = make_tracking();
        let smart = tracking.begin_smart_granular_tracking(0x0, 0x4000, 0x1000, 0);

        smart.query_modified(&|_a, _s| {});
        assert!(!smart.dirty());
    }

    #[test]
    fn write_event_signals_parent_dirty_flag() {
        let tracking = make_tracking();
        let smart = tracking.begin_smart_granular_tracking(0x0, 0x4000, 0x1000, 0);

        // First query materializes one big handle and consumes the dirty
        // state.
        smart.query_modified(&|_a, _s| {});
        assert!(!smart.dirty());

        // A tracked write raises the aggregate flag through the parent
        // signal.
        assert!(tracking.virtual_memory_event(0x2000, 4, true, false, None, false));
        assert!(smart.dirty());
    }

    #[test]
    fn partial_query_splits_large_handle() {
        let tracking = make_tracking();
        let smart = tracking.begin_smart_granular_tracking(0x0, 0x4000, 0x1000, 0);

        // Materialize one big handle over the whole range.
        smart.query_modified(&|_a, _s| {});

        // Dirty the whole range again, then query only the first page: the
        // big handle must split so the report covers just that page.
        smart.force_dirty(0x0, 0x4000);

        let ranges = Arc::new(parking_lot::Mutex::new(Vec::new()));
        let r = Arc::clone(&ranges);
        smart.query_modified_range(0x0, 0x1000, &move |addr, size| r.lock().push((addr, size)));
        assert_eq!(*ranges.lock(), vec![(0x0, 0x1000)]);

        // The rest of the range is still dirty and reported separately.
        let rest = Arc::new(parking_lot::Mutex::new(Vec::new()));
        let r = Arc::clone(&rest);
        smart.query_modified_range(0x1000, 0x3000, &move |addr, size| {
            r.lock().push((addr, size));
        });
        assert_eq!(*rest.lock(), vec![(0x1000, 0x3000)]);
    }

    #[test]
    fn sequence_number_deduplicates() {
        let tracking = make_tracking();
        let smart = tracking.begin_smart_granular_tracking(0x0, 0x2000, 0x1000, 0);

        let count = Arc::new(AtomicU64::new(0));
        let c = Arc::clone(&count);
        let record = move |_addr: u64, size: u64| {
            c.fetch_add(size, Ordering::Relaxed);
        };

        smart.query_modified_seq(0x0, 0x2000, &record, 1);
        assert_eq!(count.load(Ordering::Relaxed), 0x2000, "first query reports");

        smart.force_dirty(0x0, 0x2000);
        smart.query_modified_seq(0x0, 0x2000, &record, 1);
        assert_eq!(
            count.load(Ordering::Relaxed),
            0x2000,
            "same sequence number is deduplicated"
        );

        smart.query_modified_seq(0x0, 0x2000, &record, 2);
        assert_eq!(
            count.load(Ordering::Relaxed),
            0x4000,
            "new sequence number reports again"
        );
    }
}
