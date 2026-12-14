//! The GPU's view of guest CPU memory -- a [`CpuMemoryBackend`] over the
//! executor's [`GuestMemoryView`].
//!
//! The graphics stack reaches guest memory through the object-safe
//! [`CpuMemoryBackend`] trait (`PhysicalMemory`'s seam, mirroring how C#
//! `Ryujinx.Graphics.Gpu.Memory.PhysicalMemory` wraps the process's
//! `IVirtualMemoryManagerTracked`). The live executor's guest memory is a
//! [`HostMappedAddressSpace`](ryujinx_cpu::HostMappedAddressSpace); its
//! [`GuestMemoryView`] is the long-lived, thread-safe window the GPU executor
//! reads pushbuffers from and writes engine semaphores through, concurrently
//! with guest execution -- one shared backing, exactly like C# sharing one
//! memory-manager reference between CPU and GPU.
//!
//! Tracking: a real [`MemoryTracking`] instance backs the `begin_*_tracking` /
//! `signal_memory_tracking` surface, and the full C# write-interception loop is
//! wired:
//!
//! - *Guest write interception*: [`TrackableMemory::tracking_reprotect`]
//!   `mprotect`s the host-mapped guest pages (C# `MemoryBlock.Reprotect`), and
//!   [`GuestCpuMemory::new`] registers a tracking consultant with the process
//!   guest-fault handler ([`ryujinx_cpu::guest_fault::register_tracking_consult`]):
//!   a fault on a tracked, clean page raises a `virtual_memory_event`, which
//!   dirties the covering handles and lifts the protection, and the faulting
//!   instruction retries -- the C# `NativeSignalHandler` tracked-region loop.
//!   Host-side HLE writes that skip `signal_memory_tracking` recover through
//!   the same fault path (slower, same outcome).
//! - *Handle-to-region delivery*: `begin_*_tracking` registers handles in the
//!   `VirtualRegion` list (C# `MemoryTracking.GetVirtualRegionsForHandle`), so
//!   events reach handle dirty flags -- see `tracking_surface_is_live` below,
//!   which pins the delivered contract end to end.

use std::sync::Arc;

use ryujinx_cpu::GuestMemoryView;
use ryujinx_graphics_gpu::memory::physical_memory::CpuMemoryBackend;
use ryujinx_memory::range::HostMemoryRange;
use ryujinx_memory::tracking::{
    MemoryTracking, MultiRegionHandle, RegionFlags, RegionHandle, SmartMultiRegionHandle,
    TrackableMemory,
};
use ryujinx_memory::writable_region::WritableRegion;
use ryujinx_memory::{MemoryPermission, WritableBlock};

/// Guest page size (the tracking granularity, as in C# `MemoryBlock.GetPageSize`).
const PAGE_SIZE: u64 = 0x1000;
/// [`PAGE_SIZE`] as a `usize` (for APIs taking host sizes).
const PAGE_USIZE: usize = 0x1000;

/// Shared state: the guest-memory window plus the tracking manager over it.
struct Inner {
    view: GuestMemoryView,
    tracking: MemoryTracking,
}

/// [`TrackableMemory`] over a [`GuestMemoryView`]: answers mapped-range queries
/// for [`MemoryTracking`] and applies protection changes to the host-mapped
/// guest pages (C# `MemoryBlock.Reprotect` through `MemoryTracking`).
struct ViewTrackable {
    view: GuestMemoryView,
}

impl TrackableMemory for ViewTrackable {
    fn is_range_mapped(&self, va: u64, size: u64) -> bool {
        if size == 0 {
            return self.view.is_mapped(va);
        }
        let first = va - va % PAGE_SIZE;
        let last = (va + size - 1) - (va + size - 1) % PAGE_SIZE;
        (first..=last)
            .step_by(PAGE_USIZE)
            .all(|page| self.view.is_mapped(page))
    }

    fn tracking_reprotect(&self, va: u64, size: u64, permission: MemoryPermission, guest: bool) {
        // Mirrors C# `MemoryManagerHostMapped.TrackingReprotect`: only the
        // guest-side virtual regions own OS `mprotect` page protections; the
        // host-side virtual regions track software `signal_memory_tracking`
        // notifications so the two lists never fight over `last_permission` on
        // the shared flat mapping.
        if guest {
            self.view.reprotect(va, size, permission);
        }
    }
}

/// Write-back target for [`WritableRegion`]s handed out by
/// [`GuestCpuMemory::get_writable_region`] (C# `WritableRegion`'s dispose
/// writes through the memory manager; the tracked form signals first).
struct GuestWritableBlock {
    inner: Arc<Inner>,
}

impl WritableBlock for GuestWritableBlock {
    fn write(&self, va: u64, data: &[u8]) {
        signal(&self.inner, va, data.len() as u64, true, false, None);
        self.inner.view.write(va, data);
    }

    fn write_untracked(&self, va: u64, data: &[u8]) {
        self.inner.view.write(va, data);
    }
}

/// Raise a tracking event (C# `MemoryManagerHostMapped.SignalMemoryTracking`).
fn signal(inner: &Inner, va: u64, size: u64, write: bool, precise: bool, exempt_id: Option<i32>) {
    // Signal host-side tracking handles first, then refresh guest-side page
    // protections on our single flat mapping so an immediately following
    // host-side write does not take a redundant SIGSEGV on a still-PROT_READ page.
    let _ = inner
        .tracking
        .virtual_memory_event(va, size, write, precise, exempt_id, false);
    if write && !precise {
        let _ = inner
            .tracking
            .virtual_memory_event(va, size, write, false, exempt_id, true);
    }
}

/// The GPU's guest-memory backend over the live executor's address space.
///
/// Mirrors the memory half of C# `Ryujinx.Cpu.Jit.MemoryManagerHostMapped` as
/// seen through `Ryujinx.Graphics.Gpu.Memory.PhysicalMemory`: byte accessors
/// against the shared host mapping, tracking signals in front of tracked
/// accesses, and region-handle creation delegated to [`MemoryTracking`].
pub struct GuestCpuMemory {
    inner: Arc<Inner>,
    /// Keeps the fault-handler registration alive: the guest-fault registry
    /// holds a `Weak` to this consultant, so dropping the backend unregisters
    /// its window automatically.
    _tracking_consult: Arc<ryujinx_cpu::guest_fault::TrackingConsult>,
}

impl GuestCpuMemory {
    /// Wrap a [`GuestMemoryView`] (from
    /// [`HostMappedAddressSpace::memory_view`](ryujinx_cpu::HostMappedAddressSpace::memory_view))
    /// as the GPU's CPU-memory backend.
    ///
    /// Installs the process guest-fault handler and registers this view's
    /// window with a tracking consultant, closing the C# write-interception
    /// loop: `tracking_reprotect` write-protects tracked pages, a guest (or
    /// unsignalled host) store faults, the consultant raises the
    /// `virtual_memory_event` (dirtying handles + lifting protection), and the
    /// store retries.
    #[must_use]
    pub fn new(view: GuestMemoryView) -> Self {
        let tracking = MemoryTracking::new(
            Box::new(ViewTrackable { view: view.clone() }),
            PAGE_USIZE,
            false,
        );
        let inner = Arc::new(Inner { view, tracking });
        let consult_inner = Arc::clone(&inner);
        let consult: Arc<ryujinx_cpu::guest_fault::TrackingConsult> =
            Arc::new(move |va, size, write| {
                // Fault-driven events are guest-originated (C# passes
                // `guest: true` from the signal handler path).
                consult_inner
                    .tracking
                    .virtual_memory_event(va, size, write, false, None, true)
            });
        ryujinx_cpu::guest_fault::install(
            inner.view.native_memory_base(),
            inner.view.reservation_size(),
        );
        ryujinx_cpu::guest_fault::register_tracking_consult(
            inner.view.native_memory_base(),
            inner.view.reservation_size(),
            &consult,
        );
        Self {
            inner,
            _tracking_consult: consult,
        }
    }
}

impl CpuMemoryBackend for GuestCpuMemory {
    fn read(&self, va: u64, data: &mut [u8]) {
        self.inner.view.read(va, data);
    }

    fn write(&self, va: u64, data: &[u8]) {
        signal(&self.inner, va, data.len() as u64, true, false, None);
        self.inner.view.write(va, data);
    }

    fn write_untracked(&self, va: u64, data: &[u8]) {
        self.inner.view.write(va, data);
    }

    fn get_span(&self, va: u64, size: usize, tracked: bool) -> Vec<u8> {
        if tracked {
            signal(&self.inner, va, size as u64, false, false, None);
        }
        self.inner.view.read_vec(va, size)
    }

    fn get_host_regions(&self, va: u64, size: u64) -> Vec<HostMemoryRange> {
        // The reservation is identity-offset (guest VA `va` at host
        // `base + va`), so mapped guest ranges are host-contiguous; unmapped
        // pages split the range, mirroring C# `GetHostRegions` returning only
        // the backed pieces.
        let base = self.inner.view.native_memory_base();
        let mut regions = Vec::new();
        let mut run_start: Option<u64> = None;
        let mut cur = va;
        let end = va + size;
        while cur < end {
            let page = cur - cur % PAGE_SIZE;
            let chunk = (page + PAGE_SIZE - cur).min(end - cur);
            if self.inner.view.is_mapped(page) {
                run_start.get_or_insert(cur);
            } else if let Some(start) = run_start.take() {
                regions.push(HostMemoryRange::new(
                    usize::try_from(base + start).unwrap_or(usize::MAX),
                    cur - start,
                ));
            }
            cur += chunk;
        }
        if let Some(start) = run_start {
            regions.push(HostMemoryRange::new(
                usize::try_from(base + start).unwrap_or(usize::MAX),
                end - start,
            ));
        }
        regions
    }

    fn is_mapped(&self, va: u64) -> bool {
        self.inner.view.is_mapped(va)
    }

    fn signal_memory_tracking(
        &self,
        va: u64,
        size: u64,
        write: bool,
        precise: bool,
        exempt_id: Option<i32>,
    ) {
        signal(&self.inner, va, size, write, precise, exempt_id);
    }

    fn get_writable_region(&self, va: u64, size: usize, tracked: bool) -> WritableRegion {
        WritableRegion::new(
            Box::new(GuestWritableBlock {
                inner: Arc::clone(&self.inner),
            }),
            va,
            self.inner.view.read_vec(va, size),
            tracked,
        )
    }

    fn write_with_redundancy_check(&self, va: u64, data: &[u8]) -> bool {
        // C# `MemoryManagerHostMapped.WriteWithRedundancyCheck`: signal a READ
        // (the data flows CPU -> GPU; no invalidation), compare, copy on change.
        signal(&self.inner, va, data.len() as u64, false, false, None);
        let current = self.inner.view.read_vec(va, data.len());
        if current == data {
            return false;
        }
        self.inner.view.write(va, data);
        true
    }

    fn begin_tracking(&self, address: u64, size: u64, id: i32, flags: RegionFlags) -> RegionHandle {
        self.inner.tracking.begin_tracking(address, size, id, flags)
    }

    fn begin_granular_tracking(
        &self,
        address: u64,
        size: u64,
        handles: Option<Vec<RegionHandle>>,
        granularity: u64,
        id: i32,
        flags: RegionFlags,
    ) -> MultiRegionHandle {
        self.inner
            .tracking
            .begin_granular_tracking(address, size, handles, granularity, id, flags)
    }

    fn begin_smart_granular_tracking(
        &self,
        address: u64,
        size: u64,
        granularity: u64,
        id: i32,
    ) -> SmartMultiRegionHandle {
        self.inner
            .tracking
            .begin_smart_granular_tracking(address, size, granularity, id)
    }
}

#[cfg(test)]
mod tests {
    use super::{CpuMemoryBackend, GuestCpuMemory, PAGE_SIZE};
    use ryujinx_cpu::HostMappedAddressSpace;
    use ryujinx_kernel::memory::KMemoryPermission;

    fn mapped_backend(pages: u64) -> (GuestCpuMemory, u64) {
        let mut space = HostMappedAddressSpace::new(8);
        let base = space.guest_base();
        space
            .map_heap(base, pages, KMemoryPermission::READ_AND_WRITE)
            .expect("map heap");
        (GuestCpuMemory::new(space.memory_view()), base)
    }

    #[test]
    fn reads_and_writes_round_trip_across_pages() {
        let (mem, base) = mapped_backend(2);
        let payload: Vec<u8> = (0..96u8).collect();
        mem.write(base + PAGE_SIZE - 48, &payload);

        let mut back = vec![0u8; 96];
        mem.read(base + PAGE_SIZE - 48, &mut back);
        assert_eq!(back, payload);
        assert_eq!(mem.get_span(base + PAGE_SIZE - 48, 96, true), payload);
        assert!(mem.is_mapped(base));
        assert!(!mem.is_mapped(base + 64 * PAGE_SIZE));
    }

    #[test]
    fn writable_region_writes_back_on_drop() {
        let (mem, base) = mapped_backend(1);
        {
            let mut region = mem.get_writable_region(base + 16, 8, true);
            region.data_mut().copy_from_slice(&[9, 8, 7, 6, 5, 4, 3, 2]);
        }
        assert_eq!(
            mem.get_span(base + 16, 8, false),
            vec![9, 8, 7, 6, 5, 4, 3, 2]
        );
    }

    #[test]
    fn redundancy_check_only_writes_on_change() {
        let (mem, base) = mapped_backend(1);
        mem.write(base, &[1, 2, 3, 4]);
        assert!(
            !mem.write_with_redundancy_check(base, &[1, 2, 3, 4]),
            "same bytes: no write"
        );
        assert!(
            mem.write_with_redundancy_check(base, &[1, 2, 9, 4]),
            "changed bytes: written"
        );
        assert_eq!(mem.get_span(base, 4, false), vec![1, 2, 9, 4]);
    }

    #[test]
    fn host_regions_are_identity_offset_and_split_on_unmapped_pages() {
        let (mem, base) = mapped_backend(2);
        let native = {
            // Reconstruct the identity base from a known mapping: regions for
            // one span report host address `native_base + va`.
            let regions = mem.get_host_regions(base, 32);
            assert_eq!(regions.len(), 1);
            assert_eq!(regions[0].size, 32);
            regions[0].address as u64 - base
        };
        // A range extending past the mapped pages splits at the boundary.
        let regions = mem.get_host_regions(base + PAGE_SIZE, 3 * PAGE_SIZE);
        assert_eq!(regions.len(), 1, "only the mapped page is returned");
        assert_eq!(regions[0].address as u64, native + base + PAGE_SIZE);
        assert_eq!(regions[0].size, PAGE_SIZE);
    }

    #[test]
    fn tracking_surface_is_live() {
        use ryujinx_memory::tracking::RegionFlags;

        let (mem, base) = mapped_backend(2);

        // `begin_tracking` consults the backend's mapped state (C#
        // `MemoryTracking.BeginTracking` passing `IsRangeMapped`): a mapped
        // range yields a mapped, born-dirty handle; an unmapped one is born
        // unmapped.
        let handle = mem.begin_tracking(base, PAGE_SIZE, 0, RegionFlags::NONE);
        assert!(!handle.unmapped(), "mapped range -> mapped handle");
        assert!(handle.dirty(), "regions are born dirty (C# RegionHandle)");
        handle.reprotect(false);
        assert!(!handle.dirty(), "reprotect(false) consumes the dirty flag");

        let far = mem.begin_tracking(base + 64 * PAGE_SIZE, PAGE_SIZE, 1, RegionFlags::NONE);
        assert!(far.unmapped(), "unmapped range -> unmapped handle");

        // Handle dirty DELIVERY, software-signalled path: a tracked write
        // raises `virtual_memory_event`, which reaches the handle through its
        // registered `VirtualRegion`s (C# `GetVirtualRegionsForHandle`) and
        // lifts the write protection before the store lands.
        mem.write(base + 8, &[1, 2, 3, 4]);
        assert!(handle.dirty(), "tracked write flips the handle's dirty bit");
        assert_eq!(mem.get_span(base + 8, 4, false), vec![1, 2, 3, 4]);
        mem.write_untracked(base + 8, &[5, 6, 7, 8]);
        assert_eq!(mem.get_span(base + 8, 4, false), vec![5, 6, 7, 8]);
    }

    /// The full C# write-interception loop, hardware path: `reprotect(false)`
    /// write-protects the tracked page via `mprotect`; an *unsignalled* host
    /// store then faults, the guest-fault handler's tracking consultant raises
    /// the `virtual_memory_event` (dirtying the handle + lifting protection),
    /// and the store retries and lands. This is exactly what a JIT guest store
    /// to a clean GPU buffer does in production.
    #[test]
    fn tracked_write_fault_dirties_handle_and_recovers() {
        use ryujinx_memory::tracking::RegionFlags;

        let (mem, base) = mapped_backend(2);
        let handle = mem.begin_tracking(base, PAGE_SIZE, 0, RegionFlags::NONE);

        // Consume the born-dirty state: this write-protects the page.
        handle.reprotect(false);
        assert!(!handle.dirty());

        // An untracked write skips `signal_memory_tracking`, so it must fault
        // into the tracking consultant and recover -- the store retries once
        // the protection is lifted.
        mem.write_untracked(base + 16, &[0xAA, 0xBB, 0xCC, 0xDD]);

        assert!(handle.dirty(), "fault-driven event dirties the handle");
        assert_eq!(
            mem.get_span(base + 16, 4, false),
            vec![0xAA, 0xBB, 0xCC, 0xDD]
        );
    }

    /// Regression test for the AB-BA deadlock between `HostReservation::mappings`
    /// (held during `write_bytes` / `read_bytes`) and `MemoryTracking` (which
    /// calls `ViewTrackable::is_range_mapped` while holding its lock).
    #[test]
    fn concurrent_tracked_write_fault_and_signal_do_not_deadlock() {
        use ryujinx_memory::tracking::RegionFlags;
        use std::sync::Arc;

        let (mem, base) = mapped_backend(4);
        let mem = Arc::new(mem);
        let handle = mem.begin_tracking(base, PAGE_SIZE, 0, RegionFlags::NONE);

        let mem_reader = Arc::clone(&mem);
        let reader = std::thread::spawn(move || {
            for i in 0..200u64 {
                // Signal on an adjacent un-tracked page to force `is_range_mapped`
                // while holding `MemoryTracking`'s internal mutex.
                let _ = mem_reader.get_span(base + (1 + (i % 3)) * PAGE_SIZE, 16, true);
            }
        });

        for i in 0..200u8 {
            handle.reprotect(false);
            mem.write_untracked(
                base + 32,
                &[i, i.wrapping_add(1), i.wrapping_add(2), i.wrapping_add(3)],
            );
        }

        reader
            .join()
            .expect("concurrent signal thread finished without deadlock");
    }
}
