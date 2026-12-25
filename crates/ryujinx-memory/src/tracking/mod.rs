// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Dirty-page tracking for GPU synchronization.
//!
//! This module provides a system for tracking which pages of virtual memory
//! have been written to, enabling efficient synchronization between the CPU
//! and GPU. The design closely follows the C# `Ryujinx.Memory.Tracking`
//! namespace.
//!
//! The key types are:
//! - [`MemoryTracking`]: Root manager that coordinates all tracking state.
//! - [`RegionHandle`]: Tracks a single contiguous virtual region.
//! - [`MultiRegionHandle`]: Bitmap-backed granular tracking over a large region.
//! - [`SmartMultiRegionHandle`]: Lazy on-demand handle creation.
//! - `VirtualRegion`: Internal split region stored in a non-overlapping list.

mod bitmap;
mod concurrent_bitmap;
mod flags;
mod multi_region_handle;
mod region_handle;
mod signals;
mod smart_multi_region_handle;
mod virtual_region;

pub use bitmap::BitMap;
pub use concurrent_bitmap::ConcurrentBitmap;
pub use flags::RegionFlags;
pub use multi_region_handle::MultiRegionHandle;
pub use region_handle::RegionHandle;
pub use signals::{PreciseRegionSignal, RegionSignal};
pub use smart_multi_region_handle::SmartMultiRegionHandle;

use parking_lot::{ReentrantMutex, RwLock};
use std::cell::Cell;
use std::sync::Arc;

use crate::enums::MemoryPermission;
use virtual_region::VirtualRegion;

/// Action invoked for each modified sub-region.
pub type ModifiedAction = dyn Fn(u64, u64) + Send + Sync;

/// The memory access a `pre_action` is running for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrackedAccess {
    /// First accessed address.
    pub address: u64,
    /// Access size in bytes (always `1` for guest page faults).
    pub size: u64,
    /// Whether the access is a write.
    pub write: bool,
    /// `true` for a guest page fault, `false` for a software host access.
    pub guest: bool,
}

thread_local! {
    /// Access whose `pre_action`s this thread is currently running.
    static CURRENT_ACCESS: Cell<Option<TrackedAccess>> = const { Cell::new(None) };
}

/// The access that triggered the `pre_action` running on this thread, if any.
///
/// Lets a flush callback tell a genuine readback from an access that merely
/// shares a page with the flushed bytes (diagnostics).
#[must_use]
pub fn current_tracked_access() -> Option<TrackedAccess> {
    CURRENT_ACCESS.with(Cell::get)
}

/// Trait for the memory manager that tracking delegates reprotection to.
///
/// Corresponds to the subset of `IVirtualMemoryManager` used by `MemoryTracking`.
pub trait TrackableMemory: Send + Sync {
    /// Check if a virtual address range is mapped.
    fn is_range_mapped(&self, va: u64, size: u64) -> bool;
    /// Reprotect a virtual memory region for tracking.
    fn tracking_reprotect(&self, va: u64, size: u64, permission: MemoryPermission, guest: bool);
}

/// A sorted list of non-overlapping virtual regions.
///
/// Mirrors the subset of C# `NonOverlappingRangeList<VirtualRegion>` the
/// tracking uses (`FindOverlaps*`, `GetOrAddRegions`, `Remove`), backed by a
/// sorted `Vec` instead of the C# array + linked neighbor pointers.
struct VirtualRegionList {
    regions: Vec<Arc<VirtualRegion>>,
}

impl VirtualRegionList {
    const fn new() -> Self {
        Self {
            regions: Vec::new(),
        }
    }

    fn len(&self) -> usize {
        self.regions.len()
    }

    /// Fast O(log N) existence check for any virtual region overlapping `[address, address + size)`.
    fn has_overlap(&self, address: u64, size: u64) -> bool {
        let end = address.saturating_add(size);
        let start = self.regions.partition_point(|r| r.end_address() <= address);
        self.regions
            .get(start)
            .is_some_and(|r| r.address() < end && address < r.end_address())
    }

    /// Find all regions overlapping `[address, address + size)`.
    ///
    /// Mirrors C# `FindOverlapsAsArray` (the result is an owned snapshot so
    /// no list lock is held while regions are signalled). `self.regions` is
    /// maintained sorted and non-overlapping, so binary search locates the
    /// first potential overlap in O(log N).
    fn find_overlaps(&self, address: u64, size: u64) -> Vec<Arc<VirtualRegion>> {
        let end = address.saturating_add(size);
        let start = self.regions.partition_point(|r| r.end_address() <= address);
        let mut result = Vec::new();
        for region in &self.regions[start..] {
            if region.address() >= end {
                break;
            }
            if address < region.end_address() {
                result.push(Arc::clone(region));
            }
        }
        result
    }

    /// Remove a region from the list.
    ///
    /// Mirrors C# `NonOverlappingRangeList.Remove`. Regions in one list are
    /// sorted and non-overlapping, so binary search by base address locates
    /// the entry in O(log N).
    fn remove(&mut self, region: &VirtualRegion) {
        if let Ok(idx) = self
            .regions
            .binary_search_by_key(&region.address(), |r| r.address())
        {
            self.regions.remove(idx);
        }
    }

    /// Find the regions covering `[address, address + size)`, creating and
    /// splitting regions so the result covers the range exactly with
    /// non-overlapping pieces.
    ///
    /// Mirrors C# `NonOverlappingRangeList.GetOrAddRegions`:
    /// - no overlap: one new region covering the whole range;
    /// - gaps between/around overlaps are filled with new regions;
    /// - overlaps protruding past either end are split ([`VirtualRegion::split`]
    ///   links the new half to the parent handles, as C# `Split` does).
    fn get_or_add_regions(
        &mut self,
        address: u64,
        size: u64,
        guest: bool,
    ) -> Vec<Arc<VirtualRegion>> {
        let end_address = address + size;
        let mut result = Vec::new();

        // Index of the first region that ends past `address` (first
        // potential overlap).
        let mut i = self.regions.partition_point(|r| r.end_address() <= address);

        if i == self.regions.len() || self.regions[i].address() >= end_address {
            // The region is fully unmapped. Create and add it to the range
            // list.
            let region = Arc::new(VirtualRegion::new(address, size, guest));
            result.push(Arc::clone(&region));
            self.regions.insert(i, region);
            return result;
        }

        // Exact match, no splitting required (C# `first == last` fast path;
        // an exact cover cannot coexist with other overlaps in a
        // non-overlapping list).
        if self.regions[i].address() == address && self.regions[i].size() == size {
            result.push(Arc::clone(&self.regions[i]));
            return result;
        }

        let mut last_address = address;

        while i < self.regions.len() && self.regions[i].address() < end_address {
            let mut current = Arc::clone(&self.regions[i]);

            if last_address < current.address() {
                // There is a gap between this region and the last. We need
                // to fill it.
                let fill = Arc::new(VirtualRegion::new(
                    last_address,
                    current.address() - last_address,
                    guest,
                ));
                result.push(Arc::clone(&fill));
                self.regions.insert(i, fill);
                i += 1;
            }

            if current.address() < address {
                // Split the region around our base address and take the
                // high half.
                let high = current.split(address);
                i += 1;
                self.regions.insert(i, Arc::clone(&high));
                current = high;
            }

            if current.end_address() > end_address {
                // Split the region around our end address and take the low
                // half.
                let high = current.split(end_address);
                self.regions.insert(i + 1, high);
            }

            last_address = current.end_address();
            result.push(current);
            i += 1;
        }

        if last_address < end_address {
            // There is a gap between this region and the end. We need to
            // fill it.
            let fill = Arc::new(VirtualRegion::new(
                last_address,
                end_address - last_address,
                guest,
            ));
            result.push(Arc::clone(&fill));
            self.regions.insert(i, fill);
        }

        result
    }
}

/// Root dirty-page tracking manager.
///
/// Corresponds to C# `MemoryTracking`.
pub struct MemoryTracking {
    inner: Arc<MemoryTrackingInner>,
}

pub(crate) struct MemoryTrackingInner {
    memory_manager: Box<dyn TrackableMemory>,
    page_size: usize,
    single_byte_guest_tracking: bool,
    /// Non-overlapping virtual region list (host-side tracking).
    virtual_regions: RwLock<VirtualRegionList>,
    /// Guest-side virtual region list (may have different protection).
    guest_virtual_regions: RwLock<VirtualRegionList>,
    /// Lock used to synchronize modifications to the region-handle hierarchy.
    ///
    /// Mirrors C# `TrackingLock` (a `Monitor`, which is reentrant per
    /// thread — hence `ReentrantMutex`: a pre-action running inside
    /// `virtual_memory_event` may call back into `reprotect` or
    /// `begin_tracking` on the same thread).
    pub(crate) tracking_lock: ReentrantMutex<()>,
}

impl MemoryTrackingInner {
    /// Get (or create) the virtual regions covering the given range,
    /// splitting existing regions as needed.
    ///
    /// Mirrors C# `MemoryTracking.GetVirtualRegionsForHandle`.
    pub(crate) fn get_virtual_regions_for_handle(
        &self,
        va: u64,
        size: u64,
        guest: bool,
    ) -> Vec<Arc<VirtualRegion>> {
        let regions = if guest {
            &self.guest_virtual_regions
        } else {
            &self.virtual_regions
        };

        regions.write().get_or_add_regions(va, size, guest)
    }

    /// Remove a virtual region from the range list.
    ///
    /// Mirrors C# `MemoryTracking.RemoveVirtual` (assumes the tracking lock
    /// has been acquired).
    pub(crate) fn remove_virtual(&self, region: &VirtualRegion) {
        let regions = if region.guest() {
            &self.guest_virtual_regions
        } else {
            &self.virtual_regions
        };

        regions.write().remove(region);
    }

    /// Reprotect a given virtual region through the memory manager.
    ///
    /// Mirrors C# `MemoryTracking.ProtectVirtualRegion`.
    pub(crate) fn protect_virtual_region(
        &self,
        address: u64,
        size: u64,
        permission: MemoryPermission,
        guest: bool,
    ) {
        self.memory_manager
            .tracking_reprotect(address, size, permission, guest);
    }

    /// Whether every byte of guest range `[address, address + size)` is tracked
    /// and already carries `permission`, so reapplying it there is a no-op.
    ///
    /// Caller MUST hold `tracking_lock`.
    pub(crate) fn guest_range_has_permission(
        &self,
        address: u64,
        size: u64,
        permission: MemoryPermission,
    ) -> bool {
        let end = address.saturating_add(size);
        let mut covered = address;
        let mut ok = false;
        {
            let list = self.guest_virtual_regions.read();
            let first = list.regions.partition_point(|r| r.end_address() <= address);
            for region in &list.regions[first..] {
                if region.address() > covered || !region.has_permission(permission) {
                    break;
                }
                covered = region.end_address();
                if covered >= end {
                    ok = true;
                    break;
                }
            }
        }
        ok
    }

    /// Alter a tracked memory region to properly capture unaligned accesses.
    /// For most memory manager modes, this does nothing.
    ///
    /// Mirrors C# `MemoryTracking.GetUnalignedSafeRegion`.
    pub(crate) const fn get_unaligned_safe_region(&self, address: u64, size: u64) -> (u64, u64) {
        if self.single_byte_guest_tracking {
            // The guest only signals the first byte of each memory access
            // with the current memory manager. To catch unaligned access
            // properly, we need to also protect the page before the address.
            (
                address - self.page_size as u64,
                size + self.page_size as u64,
            )
        } else {
            (address, size)
        }
    }
}

impl MemoryTracking {
    /// Create a new tracking instance.
    ///
    /// # Arguments
    ///
    /// * `memory_manager` - The virtual memory manager to delegate reprotection calls to.
    /// * `page_size` - Page size used for alignment.
    /// * `single_byte_guest_tracking` - If `true`, the guest signals writes for only the
    ///   first byte, requiring expanded tracking regions for unaligned access coverage.
    #[must_use]
    pub fn new(
        memory_manager: Box<dyn TrackableMemory>,
        page_size: usize,
        single_byte_guest_tracking: bool,
    ) -> Self {
        Self {
            inner: Arc::new(MemoryTrackingInner {
                memory_manager,
                page_size,
                single_byte_guest_tracking,
                virtual_regions: RwLock::new(VirtualRegionList::new()),
                guest_virtual_regions: RwLock::new(VirtualRegionList::new()),
                tracking_lock: ReentrantMutex::new(()),
            }),
        }
    }

    /// Page-align an address and size. Mirrors C# `PageAlign`.
    fn page_align(&self, address: u64, size: u64) -> (u64, u64) {
        let page_mask = self.inner.page_size as u64 - 1;
        let aligned_address = address & !page_mask;
        let aligned_size = ((address + size + page_mask) & !page_mask) - aligned_address;
        (aligned_address, aligned_size)
    }

    /// Notify tracking that a virtual range has been mapped.
    ///
    /// Mirrors C# `MemoryTracking.Map`.
    pub fn map(&self, va: u64, size: u64) {
        // Fast path: fresh guest heap/alias commits rarely overlap any
        // GPU-tracked virtual region. Checking the sorted region lists under
        // their shared read lock avoids stalling `shared.kernel.lock()` behind
        // `tracking_lock` while the GPU thread is flushing or uploading.
        // Linearizable with `RegionHandle::new_impl`, which re-checks
        // `is_range_mapped` after publishing its regions.
        if !self.inner.virtual_regions.read().has_overlap(va, size)
            && !self
                .inner
                .guest_virtual_regions
                .read()
                .has_overlap(va, size)
        {
            return;
        }

        // A mapping may mean we need to re-evaluate each VirtualRegion's
        // affected area. Find all handles that overlap with the range, we
        // need to recalculate their physical regions.
        let _lock = self.inner.tracking_lock.lock();

        for guest in [false, true] {
            let regions = if guest {
                &self.inner.guest_virtual_regions
            } else {
                &self.inner.virtual_regions
            };

            let overlaps = regions.read().find_overlaps(va, size);

            for region in overlaps {
                // If the region has been fully remapped, signal that it has
                // been mapped again.
                let remapped = self
                    .inner
                    .memory_manager
                    .is_range_mapped(region.address(), region.size());
                if remapped {
                    region.signal_mapping_changed(true);
                }
                region.update_protection(&self.inner);
            }
        }
    }

    /// Notify tracking that a virtual range has been unmapped.
    ///
    /// Mirrors C# `MemoryTracking.Unmap`.
    pub fn unmap(&self, va: u64, size: u64) {
        if !self.inner.virtual_regions.read().has_overlap(va, size)
            && !self
                .inner
                .guest_virtual_regions
                .read()
                .has_overlap(va, size)
        {
            return;
        }

        // An unmapping may mean we need to re-evaluate each VirtualRegion's
        // affected area. Find all handles that overlap with the range, we
        // need to notify them that the region was unmapped.
        let _lock = self.inner.tracking_lock.lock();

        for guest in [false, true] {
            let regions = if guest {
                &self.inner.guest_virtual_regions
            } else {
                &self.inner.virtual_regions
            };

            let overlaps = regions.read().find_overlaps(va, size);

            for region in overlaps {
                region.signal_mapping_changed(false);
            }
        }
    }

    /// Begin tracking a single region.
    ///
    /// Returns a new [`RegionHandle`] that monitors the given address range.
    /// The handle's virtual regions are registered so
    /// [`Self::virtual_memory_event`] reaches its dirty flag.
    ///
    /// Mirrors C# `MemoryTracking.BeginTracking`.
    #[must_use]
    pub fn begin_tracking(
        &self,
        address: u64,
        size: u64,
        id: i32,
        flags: RegionFlags,
    ) -> RegionHandle {
        let (pa_address, pa_size) = self.page_align(address, size);
        let _lock = self.inner.tracking_lock.lock();
        let mapped = self.inner.memory_manager.is_range_mapped(address, size);
        RegionHandle::new(
            Arc::clone(&self.inner),
            pa_address,
            pa_size,
            address,
            size,
            id,
            flags,
            mapped,
        )
    }

    /// Begin tracking with a shared bitmap for the dirty flag.
    ///
    /// Mirrors C# `MemoryTracking.BeginTrackingBitmap`.
    pub(crate) fn begin_tracking_bitmap(
        &self,
        address: u64,
        size: u64,
        bitmap: Arc<ConcurrentBitmap>,
        bit: usize,
        id: i32,
        flags: RegionFlags,
    ) -> RegionHandle {
        let (pa_address, pa_size) = self.page_align(address, size);
        let _lock = self.inner.tracking_lock.lock();
        let mapped = self.inner.memory_manager.is_range_mapped(address, size);
        RegionHandle::new_with_bitmap(
            Arc::clone(&self.inner),
            pa_address,
            pa_size,
            address,
            size,
            bitmap,
            bit,
            id,
            flags,
            mapped,
        )
    }

    /// Begin granular tracking using a [`MultiRegionHandle`].
    ///
    /// Mirrors C# `MemoryTracking.BeginGranularTracking`.
    #[must_use]
    pub fn begin_granular_tracking(
        &self,
        address: u64,
        size: u64,
        handles: Option<Vec<RegionHandle>>,
        granularity: u64,
        id: i32,
        flags: RegionFlags,
    ) -> MultiRegionHandle {
        MultiRegionHandle::new(self, address, size, handles, granularity, id, flags)
    }

    /// Begin smart granular tracking using a [`SmartMultiRegionHandle`].
    ///
    /// Mirrors C# `MemoryTracking.BeginSmartGranularTracking`.
    #[must_use]
    pub fn begin_smart_granular_tracking(
        &self,
        address: u64,
        size: u64,
        granularity: u64,
        id: i32,
    ) -> SmartMultiRegionHandle {
        let (address, size) = self.page_align(address, size);
        SmartMultiRegionHandle::new(self, address, size, granularity, id)
    }

    /// Signal that a virtual memory event occurred.
    ///
    /// Overlapping virtual regions are signalled, which propagates to every
    /// attached handle (dirty flags, pre-actions) and recomputes each
    /// region's protection.
    ///
    /// Returns `true` if any tracking region consumed the event (or the
    /// range should be retried after protection restore); `false` when the
    /// access hit unmapped, untracked memory (where C# throws
    /// `InvalidMemoryRegionException`).
    ///
    /// Mirrors C# `MemoryTracking.VirtualMemoryEvent`.
    #[must_use]
    pub fn virtual_memory_event(
        &self,
        address: u64,
        size: u64,
        write: bool,
        precise: bool,
        exempt_id: Option<i32>,
        guest: bool,
    ) -> bool {
        // Look up the virtual region using the region list.
        // Signal up the chain to relevant handles.
        let lock = self.inner.tracking_lock.lock();

        let regions_lock = if guest {
            &self.inner.guest_virtual_regions
        } else {
            &self.inner.virtual_regions
        };

        let overlaps = regions_lock.read().find_overlaps(address, size);

        if overlaps.is_empty() && !precise {
            if self.inner.memory_manager.is_range_mapped(address, size) {
                // A page can be protected after its virtual region is
                // removed; restore R/W so the access can be retried (C#
                // returns true here too).
                let page_mask = self.inner.page_size as u64 - 1;
                self.inner.memory_manager.tracking_reprotect(
                    address & !page_mask,
                    self.inner.page_size as u64,
                    MemoryPermission::READ_WRITE,
                    guest,
                );
                return true;
            }
            return false;
        }

        let actual_size = if guest && self.inner.single_byte_guest_tracking {
            // Increase the access size to trigger handles with misaligned
            // accesses.
            size + self.inner.page_size as u64
        } else {
            size
        };

        let needs_unlocked = overlaps
            .iter()
            .any(|r| r.any_pending_or_inflight_pre_action(exempt_id));

        if !needs_unlocked {
            for region in overlaps {
                if precise {
                    region.signal_precise(address, actual_size, write, exempt_id, &self.inner);
                } else {
                    region.signal(address, actual_size, write, exempt_id, &self.inner);
                }
            }
            return true;
        }

        // Release `tracking_lock` while any blocking `pre_action` (e.g. GPU
        // buffer `external_flush` -> `wait_sync`) executes so `GPU.MainThread`
        // never stalls on global tracking operations during guest readbacks
        // (mirrors C# `Monitor.Exit(_tracking.TrackingLock)` in `RegionHandle.Signal`).
        let mut pending_actions = Vec::new();
        let mut handles_to_dirty = Vec::new();
        let mut regions_to_update = Vec::with_capacity(overlaps.len());

        for region in overlaps {
            let mut all_precise = true;
            for handle in region.handles_snapshot() {
                if exempt_id.is_some_and(|id| handle.id() == id) {
                    continue;
                }
                if precise && handle.try_signal_precise_only(address, actual_size, write) {
                    continue;
                }
                all_precise = false;
                if let Some(work) = handle.prepare_unlocked_pre_action(address, actual_size, guest)
                {
                    pending_actions.push(work);
                }
                if write {
                    handles_to_dirty.push(handle);
                }
            }
            if !precise || !all_precise {
                regions_to_update.push(region);
            }
        }

        drop(lock);

        if !pending_actions.is_empty() {
            static VME_DIAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            static VME_LOG: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            if *VME_DIAG.get_or_init(|| std::env::var_os("RYUJINX_DIAG_STATS").is_some()) {
                let n = VME_LOG.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if n < 15 {
                    eprintln!(
                        "[diag-vme] #{n} addr={address:#x}+{size} write={write} precise={precise} guest={guest} acts={}",
                        pending_actions.len(),
                    );
                }
            }
        }

        let mut completed_handles = Vec::with_capacity(pending_actions.len());
        let outer_access = CURRENT_ACCESS.with(|access| {
            access.replace(Some(TrackedAccess {
                address,
                size,
                write,
                guest,
            }))
        });
        for work in pending_actions {
            completed_handles.push(work.run());
        }
        CURRENT_ACCESS.with(|access| access.set(outer_access));

        let _relock = self.inner.tracking_lock.lock();
        for handle in handles_to_dirty {
            handle.complete_write_signal(true);
        }
        // Guarantee forward progress on guest page faults: if `GPU.MainThread`
        // concurrently re-armed `pre_action` on a handle while its unlocked
        // flush was running, clear that re-armed action before updating page
        // protection so the page lifts from `NONE` and the faulting guest
        // instruction retires without livelocking. Any newer GPU-modified range
        // (`sync_number > wait_sync`) remains tracked in `BufferModifiedRangeList`
        // and re-arms page protection at the next syncpoint/fence release.
        if guest {
            for handle in &completed_handles {
                handle.clear_rearmed_pre_action_if_idle();
            }
        }
        for region in regions_to_update {
            region.update_protection(&self.inner);
        }

        true
    }

    /// Get the number of tracked (host) virtual regions.
    ///
    /// Mirrors C# `MemoryTracking.GetRegionCount`.
    #[must_use]
    pub fn get_region_count(&self) -> usize {
        let _lock = self.inner.tracking_lock.lock();
        self.inner.virtual_regions.read().len()
    }

    /// Return a reference to the inner tracking state (for sub-components).
    pub(crate) const fn inner(&self) -> &Arc<MemoryTrackingInner> {
        &self.inner
    }
}

/// Test helpers for downstream crate tests (enabled by `test-helpers` feature).
#[cfg(feature = "test-helpers")]
pub mod test_helpers {
    use super::{MemoryPermission, MemoryTracking, TrackableMemory};

    struct NoopMemory;

    impl TrackableMemory for NoopMemory {
        fn is_range_mapped(&self, _va: u64, _size: u64) -> bool {
            true
        }
        fn tracking_reprotect(&self, _va: u64, _size: u64, _perm: MemoryPermission, _guest: bool) {}
    }

    /// Create a [`MemoryTracking`] instance suitable for unit tests.
    #[must_use]
    pub fn make_test_tracking() -> MemoryTracking {
        MemoryTracking::new(Box::new(NoopMemory), 4096, false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use parking_lot::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

    /// One recorded `tracking_reprotect` call.
    type ReprotectCall = (u64, u64, MemoryPermission, bool);

    /// Recording mock: remembers every `tracking_reprotect` call so tests
    /// can assert on the protection recompute behavior.
    #[derive(Clone)]
    struct MockMemory {
        mapped: Arc<AtomicBool>,
        reprotects: Arc<Mutex<Vec<ReprotectCall>>>,
    }

    impl MockMemory {
        fn new() -> Self {
            Self {
                mapped: Arc::new(AtomicBool::new(true)),
                reprotects: Arc::new(Mutex::new(Vec::new())),
            }
        }

        /// Last recorded reprotect for the host region at `address`.
        fn last_protection_at(&self, address: u64) -> Option<MemoryPermission> {
            self.reprotects
                .lock()
                .iter()
                .rev()
                .find(|(a, _, _, guest)| *a == address && !guest)
                .map(|(_, _, perm, _)| *perm)
        }

        /// Last recorded reprotect for the guest region at `address`.
        fn last_guest_protection_at(&self, address: u64) -> Option<MemoryPermission> {
            self.reprotects
                .lock()
                .iter()
                .rev()
                .find(|(a, _, _, guest)| *a == address && *guest)
                .map(|(_, _, perm, _)| *perm)
        }
    }

    impl TrackableMemory for MockMemory {
        fn is_range_mapped(&self, _va: u64, _size: u64) -> bool {
            self.mapped.load(Ordering::Relaxed)
        }
        fn tracking_reprotect(&self, va: u64, size: u64, perm: MemoryPermission, guest: bool) {
            self.reprotects.lock().push((va, size, perm, guest));
        }
    }

    fn make_tracking() -> (MemoryTracking, MockMemory) {
        let mock = MockMemory::new();
        let tracking = MemoryTracking::new(Box::new(mock.clone()), 4096, false);
        (tracking, mock)
    }

    /// Drive a host-side write event, as the CPU fault handler would.
    fn write_event(tracking: &MemoryTracking, address: u64, size: u64) -> bool {
        tracking.virtual_memory_event(address, size, true, false, None, false)
    }

    #[test]
    fn create_tracking() {
        let (tracking, _) = make_tracking();
        assert_eq!(tracking.get_region_count(), 0);
    }

    #[test]
    fn page_alignment() {
        let (tracking, _) = make_tracking();
        let (addr, size) = tracking.page_align(0x1234, 0x100);
        assert_eq!(addr, 0x1000);
        assert_eq!(size, 0x1000);
    }

    #[test]
    fn begin_tracking_registers_virtual_region() {
        let (tracking, _) = make_tracking();
        let _handle = tracking.begin_tracking(0x1000, 0x1000, 0, RegionFlags::NONE);
        // C# GetVirtualRegionsForHandle creates one region covering the
        // handle in the (host) region list.
        assert_eq!(tracking.get_region_count(), 1);
    }

    #[test]
    fn write_event_sets_dirty_and_returns_true() {
        let (tracking, _) = make_tracking();
        let handle = tracking.begin_tracking(0x1000, 0x1000, 0, RegionFlags::NONE);
        handle.reprotect(false);
        assert!(!handle.dirty());

        assert!(
            write_event(&tracking, 0x1080, 4),
            "tracked region consumes the event"
        );
        assert!(
            handle.dirty(),
            "write event reaches the handle's dirty flag"
        );
    }

    #[test]
    fn read_event_does_not_dirty() {
        let (tracking, _) = make_tracking();
        let handle = tracking.begin_tracking(0x1000, 0x1000, 0, RegionFlags::NONE);
        handle.reprotect(false);

        assert!(tracking.virtual_memory_event(0x1080, 4, false, false, None, false));
        assert!(!handle.dirty(), "read events do not dirty");
    }

    #[test]
    fn reprotect_then_event_redirties() {
        let (tracking, mock) = make_tracking();
        let handle = tracking.begin_tracking(0x1000, 0x1000, 0, RegionFlags::NONE);

        for _ in 0..3 {
            handle.reprotect(false);
            assert!(!handle.dirty());
            // Clean handle write-protects the region (C# RequiredPermission
            // == Read for a clean, mapped, action-less handle).
            assert_eq!(
                mock.last_protection_at(0x1000),
                Some(MemoryPermission::READ)
            );

            assert!(write_event(&tracking, 0x1000, 8));
            assert!(handle.dirty(), "event after reprotect re-dirties");
            // The write signal recomputes protection back to R/W.
            assert_eq!(
                mock.last_protection_at(0x1000),
                Some(MemoryPermission::READ_WRITE)
            );
        }
    }

    #[test]
    fn granular_event_dirties_only_that_subrange() {
        let (tracking, _) = make_tracking();
        let base = 0x10000_u64;
        let multi =
            tracking.begin_granular_tracking(base, 0x4000, None, 0x1000, 0, RegionFlags::NONE);

        // Consume the born-dirty state.
        multi.query_modified(&|_a, _s| {});

        // Dirty only page 2 through a write event.
        assert!(write_event(&tracking, base + 0x2000, 4));

        let ranges = Arc::new(Mutex::new(Vec::new()));
        let r = Arc::clone(&ranges);
        multi.query_modified_seq(
            base,
            0x4000,
            &move |addr, size| r.lock().push((addr, size)),
            1,
        );
        assert_eq!(*ranges.lock(), vec![(base + 0x2000, 0x1000)]);

        // Same sequence number: already checked, nothing further reported.
        let again = Arc::new(Mutex::new(Vec::new()));
        let a = Arc::clone(&again);
        multi.query_modified_seq(
            base,
            0x4000,
            &move |addr, size| a.lock().push((addr, size)),
            1,
        );
        assert!(again.lock().is_empty(), "sequence number deduplicates");
    }

    #[test]
    fn overlapping_handles_both_signal() {
        let (tracking, _) = make_tracking();
        let a = tracking.begin_tracking(0x1000, 0x1000, 0, RegionFlags::NONE);
        let b = tracking.begin_tracking(0x1000, 0x1000, 1, RegionFlags::NONE);
        a.reprotect(false);
        b.reprotect(false);

        assert!(write_event(&tracking, 0x1100, 4));
        assert!(a.dirty(), "first overlapping handle signalled");
        assert!(b.dirty(), "second overlapping handle signalled");
    }

    #[test]
    fn exempt_id_skips_handle() {
        let (tracking, _) = make_tracking();
        let a = tracking.begin_tracking(0x1000, 0x1000, 7, RegionFlags::NONE);
        let b = tracking.begin_tracking(0x1000, 0x1000, 8, RegionFlags::NONE);
        a.reprotect(false);
        b.reprotect(false);

        assert!(tracking.virtual_memory_event(0x1100, 4, true, false, Some(7), false));
        assert!(!a.dirty(), "exempted handle is not signalled");
        assert!(b.dirty());
    }

    #[test]
    fn drop_unregisters_handle() {
        let (tracking, mock) = make_tracking();
        let handle = tracking.begin_tracking(0x1000, 0x1000, 0, RegionFlags::NONE);
        handle.reprotect(false);
        assert_eq!(tracking.get_region_count(), 1);

        drop(handle);
        assert_eq!(
            tracking.get_region_count(),
            0,
            "empty region removed on drop"
        );
        // The now-empty region was restored to R/W before removal
        // (C# RemoveHandle -> UpdateProtection with no handles left).
        assert_eq!(
            mock.last_protection_at(0x1000),
            Some(MemoryPermission::READ_WRITE)
        );

        // An event on the old range no longer reaches any region; with the
        // range unmapped it reports untracked (false). Must not crash.
        mock.mapped.store(false, Ordering::Relaxed);
        assert!(!write_event(&tracking, 0x1000, 4));
    }

    #[test]
    fn drop_of_one_overlapping_handle_keeps_other_live() {
        let (tracking, _) = make_tracking();
        let a = tracking.begin_tracking(0x1000, 0x1000, 0, RegionFlags::NONE);
        let b = tracking.begin_tracking(0x1000, 0x1000, 1, RegionFlags::NONE);
        a.reprotect(false);
        b.reprotect(false);

        drop(a);
        assert_eq!(tracking.get_region_count(), 1, "region still owned by b");

        assert!(write_event(&tracking, 0x1000, 4));
        assert!(b.dirty(), "surviving handle still signalled");
    }

    #[test]
    fn second_handle_splits_existing_region() {
        let (tracking, _) = make_tracking();
        // Handle A covers two pages.
        let a = tracking.begin_tracking(0x1000, 0x2000, 0, RegionFlags::NONE);
        assert_eq!(tracking.get_region_count(), 1);

        // Handle B covers only the second page: the region must split.
        let b = tracking.begin_tracking(0x2000, 0x1000, 1, RegionFlags::NONE);
        assert_eq!(tracking.get_region_count(), 2, "region split into two");

        a.reprotect(false);
        b.reprotect(false);

        // Event on the shared page dirties both.
        assert!(write_event(&tracking, 0x2800, 4));
        assert!(a.dirty());
        assert!(b.dirty());

        a.reprotect(false);
        b.reprotect(false);

        // Event on the first page dirties only A.
        assert!(write_event(&tracking, 0x1800, 4));
        assert!(a.dirty());
        assert!(!b.dirty(), "B does not cover the first page");
    }

    #[test]
    fn register_action_fires_once_and_is_consumed() {
        let (tracking, mock) = make_tracking();
        let handle = tracking.begin_tracking(0x1000, 0x10, 0, RegionFlags::NONE);
        handle.reprotect(false);

        let calls = Arc::new(Mutex::new(Vec::new()));
        let c = Arc::clone(&calls);
        handle.register_action(Box::new(move |addr, size| c.lock().push((addr, size))));
        assert!(handle.has_pre_action());
        // Registering an action where none existed reprotects to NONE
        // (C# RequiredPermission == None while a pre-action is set).
        assert_eq!(
            mock.last_protection_at(0x1000),
            Some(MemoryPermission::NONE)
        );

        // Write within the page but clamped to the handle's real range.
        assert!(write_event(&tracking, 0x1000, 4));
        assert_eq!(
            *calls.lock(),
            vec![(0x1000, 4)],
            "action fired with clamped range"
        );
        assert!(!handle.has_pre_action(), "action consumed after firing");
        assert!(handle.dirty());

        // A second event does not fire the action again.
        assert!(write_event(&tracking, 0x1000, 4));
        assert_eq!(calls.lock().len(), 1);
    }

    #[test]
    fn register_action_fires_on_read_too() {
        let (tracking, _) = make_tracking();
        let handle = tracking.begin_tracking(0x1000, 0x1000, 0, RegionFlags::NONE);
        handle.reprotect(false);

        let count = Arc::new(AtomicU32::new(0));
        let c = Arc::clone(&count);
        handle.register_action(Box::new(move |_a, _s| {
            c.fetch_add(1, Ordering::Relaxed);
        }));

        assert!(tracking.virtual_memory_event(0x1000, 4, false, false, None, false));
        assert_eq!(count.load(Ordering::Relaxed), 1, "pre-action fires on read");
        assert!(!handle.dirty(), "read still does not dirty");
    }

    #[test]
    fn strictest_protection_wins() {
        let (tracking, mock) = make_tracking();
        // Two handles over the same page.
        let clean = tracking.begin_tracking(0x1000, 0x1000, 0, RegionFlags::NONE);
        let dirty = tracking.begin_tracking(0x1000, 0x1000, 1, RegionFlags::NONE);

        // One clean (write-protecting), one dirty (R/W): READ & READ_WRITE
        // == READ must win.
        clean.reprotect(false);
        assert!(dirty.dirty());
        assert_eq!(
            mock.last_protection_at(0x1000),
            Some(MemoryPermission::READ)
        );

        // A pre-action on the dirty handle demands NONE: NONE & READ == NONE.
        dirty.register_action(Box::new(|_a, _s| {}));
        assert_eq!(
            mock.last_protection_at(0x1000),
            Some(MemoryPermission::NONE)
        );
    }

    #[test]
    fn unmap_clears_dirty_and_map_restores() {
        let (tracking, _) = make_tracking();
        let handle = tracking.begin_tracking(0x1000, 0x1000, 0, RegionFlags::NONE);
        assert!(handle.dirty());

        tracking.unmap(0x1000, 0x1000);
        assert!(handle.unmapped());
        assert!(!handle.dirty(), "unmap clears the dirty flag");

        tracking.map(0x1000, 0x1000);
        assert!(!handle.unmapped(), "fully remapped region signals handles");

        // Writes reach the handle again after remap.
        assert!(write_event(&tracking, 0x1000, 4));
        assert!(handle.dirty());
    }

    #[test]
    fn event_on_untracked_mapped_page_restores_protection() {
        let (tracking, mock) = make_tracking();
        // No regions at all: a mapped access restores R/W and returns true.
        assert!(write_event(&tracking, 0x5008, 4));
        assert_eq!(
            mock.last_protection_at(0x5000),
            Some(MemoryPermission::READ_WRITE)
        );
    }

    #[test]
    fn unaligned_access_flag_widens_guest_region() {
        let tracking = MemoryTracking::new(Box::new(MockMemory::new()), 4096, true);
        let handle = tracking.begin_tracking(0x2000, 0x1000, 0, RegionFlags::UNALIGNED_ACCESS);
        handle.reprotect(false);

        // Guest event on the page BEFORE the handle still signals it
        // (single-byte guest tracking widens both the guest region and the
        // access size by one page).
        assert!(tracking.virtual_memory_event(0x1000, 1, true, false, None, true));
        assert!(
            handle.dirty(),
            "widened guest region catches unaligned access"
        );
    }

    #[test]
    fn pre_action_releases_tracking_lock_and_serializes_same_handle() {
        use std::sync::Barrier;

        let (tracking, _mock) = make_tracking();
        let tracking = Arc::new(tracking);
        let h1 = tracking.begin_tracking(0x1000, 0x1000, 0, RegionFlags::NONE);
        let h2 = tracking.begin_tracking(0x2000, 0x1000, 1, RegionFlags::NONE);

        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let flushed = Arc::new(AtomicBool::new(false));

        let e1 = Arc::clone(&entered);
        let r1 = Arc::clone(&release);
        let f1 = Arc::clone(&flushed);
        h1.register_action(Box::new(move |_a, _s| {
            e1.wait();
            r1.wait();
            f1.store(true, Ordering::Release);
        }));

        let t_tr = Arc::clone(&tracking);
        let th_a = std::thread::spawn(move || {
            assert!(t_tr.virtual_memory_event(0x1000, 4, false, false, None, false));
        });

        // Wait until Thread A is inside `pre_action` (outside `tracking_lock`).
        entered.wait();

        // Thread B (`GPU.MainThread` equivalent) can acquire `tracking_lock`
        // and reprotect an unrelated handle without deadlocking on Thread A!
        h2.reprotect(false);
        assert!(!h2.dirty());

        // Thread C faulting on Thread A's handle must wait until `pre_action`
        // finishes flushing before returning.
        let t_tr_c = Arc::clone(&tracking);
        let f_c = Arc::clone(&flushed);
        let th_c = std::thread::spawn(move || {
            assert!(t_tr_c.virtual_memory_event(0x1000, 4, false, false, None, false));
            assert!(
                f_c.load(Ordering::Acquire),
                "concurrent waiter must observe completed pre_action flush"
            );
        });

        // Give Thread C time to enter the in-flight waiter path, then release Thread A.
        std::thread::sleep(std::time::Duration::from_millis(15));
        release.wait();

        th_a.join().expect("thread A");
        th_c.join().expect("thread C");
        assert!(flushed.load(Ordering::Acquire));
    }

    #[test]
    fn guest_fault_on_subpage_sibling_flushes_full_handle_pre_action() {
        let (tracking, mock) = make_tracking();
        // Two sub-page allocations sharing OS page 0x1000..0x2000.
        let _sibling = tracking.begin_tracking(0x1060, 0x140, 0, RegionFlags::NONE);
        let readback = tracking.begin_tracking(0x1800, 0x80, 1, RegionFlags::NONE);
        readback.reprotect(false);

        let calls = Arc::new(Mutex::new(Vec::new()));
        let c = Arc::clone(&calls);
        readback.register_action(Box::new(move |addr, sz| c.lock().push((addr, sz))));

        // A guest hardware page fault on the sibling at 0x1060 (1 byte) will
        // lift OS PAGE_NOACCESS on the entire 0x1000..0x2000 page, so the
        // readback handle's pre-action must fire over its full [0x1800, 0x1880)
        // range rather than being silently dropped.
        assert!(tracking.virtual_memory_event(0x1060, 1, true, false, None, true));
        assert_eq!(*calls.lock(), vec![(0x1800, 0x80)]);
        assert!(!readback.has_pre_action());
        assert_eq!(
            mock.last_guest_protection_at(0x1000),
            Some(MemoryPermission::READ_WRITE)
        );
    }

    #[test]
    fn host_non_overlapping_access_preserves_sibling_pre_action() {
        let (tracking, _mock) = make_tracking();
        let readback = tracking.begin_tracking(0x1800, 0x80, 1, RegionFlags::NONE);
        readback.reprotect(false);

        let calls = Arc::new(Mutex::new(Vec::new()));
        let c = Arc::clone(&calls);
        readback.register_action(Box::new(move |addr, sz| c.lock().push((addr, sz))));

        // Software host write to an unrelated offset on the same 4 KiB page
        // must not consume `readback`'s pre-action.
        assert!(tracking.virtual_memory_event(0x1060, 4, true, false, None, false));
        assert!(calls.lock().is_empty());
        assert!(readback.has_pre_action());

        // Subsequent read hitting `readback` fires the still-armed action.
        assert!(tracking.virtual_memory_event(0x1800, 16, false, false, None, false));
        assert_eq!(*calls.lock(), vec![(0x1800, 16)]);
        assert!(!readback.has_pre_action());
    }
}
