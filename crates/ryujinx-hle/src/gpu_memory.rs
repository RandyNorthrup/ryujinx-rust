// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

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

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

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
/// Log2 of [`PAGE_SIZE`].
const PAGE_BITS: u32 = 12;
/// [`PAGE_SIZE`] as a `usize` (for APIs taking host sizes).
const PAGE_USIZE: usize = 0x1000;
/// Alignment and maximum size of the precise events of [`signal_overwrite`].
/// Buffers handle the full extent of an event once per page of it.
const OVERWRITE_EVENT_SIZE: u64 = 0x1_0000;

/// Two-level sparse atomic page-protection table mirroring C#
/// `Ryujinx.Cpu.ManagedPageFlags`.
///
/// Each 4 KiB page gets 2 bits in an `AtomicU64` (32 pages per `u64`):
/// - `0b00`: untracked (`READ_WRITE`) — fast-path skips `MemoryTracking` completely;
/// - `0b10`: write-tracked (`READ` only) — writes trigger `virtual_memory_event`;
/// - `0b11`: read+write-tracked (`NONE`) — both reads and writes trigger `virtual_memory_event`.
///
/// Covers a 40-bit guest virtual address space (`1 TiB`) with 8192 lazy L2
/// chunks of `1024 * 8 = 8 KiB` each (`128 MiB` per chunk). Unprotected chunks
/// stay `None` and are skipped in a single atomic load.
struct TrackingPageFlags {
    chunks: Box<[OnceLock<Box<[AtomicU64; Self::L2_WORDS]>>]>,
}

impl TrackingPageFlags {
    const PAGE_TO_WORD_SHIFT: u32 = 5; // 32 pages (2 bits each) per u64
    const L2_BITS: u32 = 10;
    const L2_WORDS: usize = 1 << Self::L2_BITS; // 1024 words = 32,768 pages = 128 MiB
    const L1_CHUNKS: usize = 8192; // 8192 * 128 MiB = 1 TiB (40-bit VA)

    const LOW_BIT_MASK: u64 = 0x5555_5555_5555_5555;
    const HIGH_BIT_MASK: u64 = 0xAAAA_AAAA_AAAA_AAAA;

    fn new() -> Self {
        let mut chunks = Vec::with_capacity(Self::L1_CHUNKS);
        chunks.resize_with(Self::L1_CHUNKS, OnceLock::new);
        Self {
            chunks: chunks.into_boxed_slice(),
        }
    }

    #[inline]
    const fn page_range(va: u64, size: u64) -> (u64, u64) {
        let start_page = va >> PAGE_BITS;
        let eff_size = if size == 0 { 1 } else { size };
        let end_va = va.saturating_add(eff_size);
        let end_page = end_va.saturating_add(PAGE_SIZE - 1) >> PAGE_BITS;
        let min_end = start_page + 1;
        let end_page = if end_page > min_end {
            end_page
        } else {
            min_end
        };
        (start_page, end_page)
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    const fn word_masks(start_page: u64, end_page: u64) -> (u64, u64, usize, usize) {
        let start_shift = ((start_page & 31) << 1) as u32;
        let start_mask = u64::MAX << start_shift;
        let end_rem = ((end_page & 31) << 1) as u32;
        let end_mask = if end_rem == 0 {
            u64::MAX
        } else {
            u64::MAX >> (64 - end_rem)
        };
        let first_word = (start_page >> Self::PAGE_TO_WORD_SHIFT) as usize;
        let last_word = ((end_page - 1) >> Self::PAGE_TO_WORD_SHIFT) as usize;
        (start_mask, end_mask, first_word, last_word)
    }

    fn set_protection(&self, va: u64, size: u64, permission: MemoryPermission) {
        let replicated_tag: u64 = if permission.contains(MemoryPermission::READ_WRITE) {
            0
        } else if permission.contains(MemoryPermission::READ) {
            Self::HIGH_BIT_MASK // 0b10 per page (write-tracked)
        } else {
            u64::MAX // 0b11 per page (read+write-tracked)
        };

        let (start_page, end_page) = Self::page_range(va, size);
        let (start_mask, end_mask, mut word_idx, last_word) =
            Self::word_masks(start_page, end_page);
        let max_words = Self::L1_CHUNKS * Self::L2_WORDS;
        if word_idx >= max_words {
            return;
        }
        let last_word = last_word.min(max_words - 1);

        let mut mask = start_mask;
        while word_idx <= last_word {
            let l1 = word_idx >> Self::L2_BITS;
            let l2 = word_idx & (Self::L2_WORDS - 1);

            if replicated_tag == 0 && self.chunks[l1].get().is_none() {
                // Entire 128 MiB chunk is already untracked; jump past it.
                word_idx = (l1 + 1) << Self::L2_BITS;
                mask = u64::MAX;
                continue;
            }

            if word_idx == last_word {
                mask &= end_mask;
            }

            let chunk = self.chunks[l1]
                .get_or_init(|| Box::new(std::array::from_fn(|_| AtomicU64::new(0))));
            let entry = &chunk[l2];
            let new_bits = replicated_tag & mask;
            let keep_mask = !mask;
            let mut old = entry.load(Ordering::Acquire);
            loop {
                let next = (old & keep_mask) | new_bits;
                match entry.compare_exchange_weak(old, next, Ordering::AcqRel, Ordering::Acquire) {
                    Ok(_) => break,
                    Err(cur) => old = cur,
                }
            }

            word_idx += 1;
            mask = u64::MAX;
        }
    }

    #[inline]
    fn needs_signal(&self, va: u64, size: u64, write: bool) -> bool {
        let (start_page, end_page) = Self::page_range(va, size);
        let (start_mask, end_mask, mut word_idx, last_word) =
            Self::word_masks(start_page, end_page);
        let max_words = Self::L1_CHUNKS * Self::L2_WORDS;
        if word_idx >= max_words {
            return false;
        }
        let last_word = last_word.min(max_words - 1);

        let mut mask = start_mask;
        while word_idx <= last_word {
            let l1 = word_idx >> Self::L2_BITS;
            let Some(chunk) = self.chunks[l1].get() else {
                word_idx = (l1 + 1) << Self::L2_BITS;
                mask = u64::MAX;
                continue;
            };
            let chunk_end = (((l1 + 1) << Self::L2_BITS) - 1).min(last_word);
            while word_idx <= chunk_end {
                if word_idx == last_word {
                    mask &= end_mask;
                }
                let pte = chunk[word_idx & (Self::L2_WORDS - 1)].load(Ordering::Acquire) & mask;
                if (pte & Self::HIGH_BIT_MASK) != 0
                    && (write || (pte & (pte >> 1) & Self::LOW_BIT_MASK) != 0)
                {
                    return true;
                }
                word_idx += 1;
                mask = u64::MAX;
            }
        }
        false
    }
}

/// Shared state: the guest-memory window plus the tracking manager and its
/// fast per-page protection bitmaps.
struct Inner {
    view: GuestMemoryView,
    tracking: MemoryTracking,
    host_flags: Arc<TrackingPageFlags>,
    guest_flags: Arc<TrackingPageFlags>,
}

static REPROTECT_GUEST_CALLS: AtomicU64 = AtomicU64::new(0);
static REPROTECT_GUEST_NS: AtomicU64 = AtomicU64::new(0);

/// Returns `(guest_reprotect_calls, guest_reprotect_ns)` accumulated while
/// `RYUJINX_PERF_PROFILE=1` is active.
#[must_use]
pub fn guest_reprotect_prof() -> (u64, u64) {
    (
        REPROTECT_GUEST_CALLS.load(Ordering::Relaxed),
        REPROTECT_GUEST_NS.load(Ordering::Relaxed),
    )
}

/// [`TrackableMemory`] over a [`GuestMemoryView`]: answers mapped-range queries
/// for [`MemoryTracking`] and applies protection changes to the host-mapped
/// guest pages (C# `MemoryBlock.Reprotect` through `MemoryTracking`) and the
/// software page-flag table (C# `ManagedPageFlags.TrackingReprotect`).
struct ViewTrackable {
    view: GuestMemoryView,
    host_flags: Arc<TrackingPageFlags>,
    guest_flags: Arc<TrackingPageFlags>,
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
        // host-side virtual regions update the software page-flag bitmap so
        // `signal()` skips untracked ranges in O(1) without locking.
        if guest {
            self.guest_flags.set_protection(va, size, permission);
            if ryujinx_common::performance_counter::perf_prof::enabled() {
                let t0 = std::time::Instant::now();
                if self.view.reprotect(va, size, permission) {
                    REPROTECT_GUEST_CALLS.fetch_add(1, Ordering::Relaxed);
                    REPROTECT_GUEST_NS.fetch_add(
                        u64::try_from(t0.elapsed().as_nanos()).unwrap_or(0),
                        Ordering::Relaxed,
                    );
                }
            } else {
                self.view.reprotect(va, size, permission);
            }
        } else {
            self.host_flags.set_protection(va, size, permission);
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
        signal_overwrite(&self.inner, va, data.len() as u64);
        self.inner.view.write_backing(va, data);
        // Re-signal if the async GPU thread reprotected this range mid-copy.
        signal(&self.inner, va, data.len() as u64, true, false, None);
    }

    fn write_untracked(&self, va: u64, data: &[u8]) {
        self.inner.view.write_backing(va, data);
    }
}

/// Raise a tracking event (C# `MemoryManagerHostMapped.SignalMemoryTracking`).
fn signal(inner: &Inner, va: u64, size: u64, write: bool, precise: bool, exempt_id: Option<i32>) {
    let _fault_core_scope = crate::exec::GuestFaultCoreScope::enter();
    if precise {
        if inner.tracking.has_host_region(va, size) {
            let _ = inner
                .tracking
                .virtual_memory_event(va, size, write, true, exempt_id, false);
        }
        return;
    }
    // Check the lock-free software page-flag bitmaps first so reads/writes to
    // untracked pages (pushbuffers, semaphores, command rings) return in a few
    // nanoseconds without acquiring `tracking_lock` or calling `VirtualProtect`.
    if inner.host_flags.needs_signal(va, size, write) {
        let _ = inner
            .tracking
            .virtual_memory_event(va, size, write, false, exempt_id, false);
    }
    if write && inner.guest_flags.needs_signal(va, size, true) {
        let _ = inner
            .tracking
            .virtual_memory_event(va, size, true, false, exempt_id, true);
    }
}

/// [`signal`] a write that is about to replace every byte of `[va, va + size)`.
///
/// Whatever the GPU wrote there is lost anyway, so buffers get to know the
/// exact range first, and drop it instead of waiting for the GPU to flush it.
/// GPU data next to the range is still flushed by the page-wide events that
/// follow, before they lift the protection.
///
/// Must not be used once the bytes are copied: the GPU may have written to the
/// range since, and that data is newer. Faults of guest code do not get here, as
/// only the faulting address is known for them.
fn signal_overwrite(inner: &Inner, va: u64, size: u64) {
    let _fault_core_scope = crate::exec::GuestFaultCoreScope::enter();
    let end = va.saturating_add(size);
    let mut start = va;
    while start < end {
        let next = (start | (OVERWRITE_EVENT_SIZE - 1))
            .saturating_add(1)
            .min(end);
        // Armed flush actions protect the pages from the guest as well.
        if inner.guest_flags.needs_signal(start, next - start, true) {
            let _ =
                inner
                    .tracking
                    .virtual_memory_event(start, next - start, true, true, None, false);
        }
        start = next;
    }
    signal(inner, va, size, true, false, None);
}

/// [`SubPageConsult`](ryujinx_cpu::guest_fault::SubPageConsult) adapter over
/// [`GuestCpuMemory`]'s [`Inner`] state.
struct GuestSubPageConsult {
    inner: Arc<Inner>,
}

impl ryujinx_cpu::guest_fault::SubPageConsult for GuestSubPageConsult {
    #[inline]
    fn is_read_protected(&self, guest_va: u64) -> bool {
        self.inner.guest_flags.needs_signal(guest_va, 1, false)
    }

    fn emulate(
        &self,
        guest_va: u64,
        is_write: bool,
        buf: &mut [u8],
    ) -> ryujinx_memory::tracking::SubPageEmulateOutcome {
        let size = buf.len() as u64;
        self.inner
            .tracking
            .try_emulate_subpage(guest_va, size, is_write, || {
                let Some(last_byte) = size
                    .checked_sub(1)
                    .and_then(|off| guest_va.checked_add(off))
                else {
                    return false;
                };
                if !self.inner.view.is_mapped(guest_va)
                    || ((last_byte >> PAGE_BITS) != (guest_va >> PAGE_BITS)
                        && !self.inner.view.is_mapped(last_byte))
                {
                    return false;
                }
                if is_write {
                    self.inner.view.write_backing(guest_va, buf);
                } else {
                    self.inner.view.read_backing(guest_va, buf);
                }
                true
            })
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
    /// Keeps the sub-page emulation consultant alive for this guest window.
    _subpage_consult: Arc<dyn ryujinx_cpu::guest_fault::SubPageConsult>,
    /// Keeps the address-space mapping observer alive: `HostReservation` holds
    /// only a `Weak` reference, notifying `MemoryTracking::map`/`unmap` on
    /// guest map/unmap/reprotect so newly mapped OS pages never inherit stale
    /// `VirtualRegion` protection caches.
    _mapping_observer: Arc<ryujinx_cpu::MappingObserver>,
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
        let host_flags = Arc::new(TrackingPageFlags::new());
        let guest_flags = Arc::new(TrackingPageFlags::new());
        let tracking = MemoryTracking::new(
            Box::new(ViewTrackable {
                view: view.clone(),
                host_flags: Arc::clone(&host_flags),
                guest_flags: Arc::clone(&guest_flags),
            }),
            PAGE_USIZE,
            false,
        );
        let inner = Arc::new(Inner {
            view,
            tracking,
            host_flags,
            guest_flags,
        });
        let consult_inner = Arc::clone(&inner);
        let consult: Arc<ryujinx_cpu::guest_fault::TrackingConsult> =
            Arc::new(move |va, size, write| {
                // Defer core reacquisition if a GPU `wait_sync` lends the core
                // inside `UnlockedPreAction::run`, so `FlightGuard` always
                // drops and wakes sibling waiters before reacquiring the core.
                let _fault_core_scope = crate::exec::GuestFaultCoreScope::enter();
                // Fault-driven events are guest-originated (C# passes
                // `guest: true` from the signal handler path). Break out of
                // unrecoverable reprotect-refusal fault loops once retries are
                // exhausted (`SAFE-5`).
                let handled = consult_inner
                    .tracking
                    .virtual_memory_event(va, size, write, false, None, true);
                handled && !consult_inner.view.fault_retries_exhausted(va)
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
        let subpage_consult: Arc<dyn ryujinx_cpu::guest_fault::SubPageConsult> =
            Arc::new(GuestSubPageConsult {
                inner: Arc::clone(&inner),
            });
        ryujinx_cpu::guest_fault::register_subpage_consult(
            inner.view.native_memory_base(),
            inner.view.reservation_size(),
            &subpage_consult,
        );
        let map_inner = Arc::clone(&inner);
        let mapping_observer: Arc<ryujinx_cpu::MappingObserver> =
            Arc::new(move |va, size, mapped| {
                if mapped {
                    map_inner.tracking.map(va, size);
                } else {
                    map_inner.tracking.unmap(va, size);
                }
            });
        inner.view.register_mapping_observer(&mapping_observer);
        Self {
            inner,
            _tracking_consult: consult,
            _subpage_consult: subpage_consult,
            _mapping_observer: mapping_observer,
        }
    }
}

impl CpuMemoryBackend for GuestCpuMemory {
    fn read(&self, va: u64, data: &mut [u8]) {
        self.inner.view.read_backing(va, data);
    }

    fn is_range_zero(&self, va: u64, len: usize) -> Option<bool> {
        Some(self.inner.view.is_range_zero_backing(va, len))
    }

    fn backing_range_has_hole(&self, backing_pa: u64, size: usize) -> bool {
        self.inner.view.backing_range_has_hole(backing_pa, size)
    }

    fn backing_range_has_data(&self, backing_pa: u64, size: usize) -> bool {
        self.inner.view.backing_range_has_data(backing_pa, size)
    }

    fn write(&self, va: u64, data: &[u8]) {
        signal_overwrite(&self.inner, va, data.len() as u64);
        self.inner.view.write_backing(va, data);
        // Re-signal if the async GPU thread reprotected this range mid-copy.
        signal(&self.inner, va, data.len() as u64, true, false, None);
    }

    fn write_untracked(&self, va: u64, data: &[u8]) {
        self.inner.view.write_backing(va, data);
    }

    fn get_span(&self, va: u64, size: usize, tracked: bool) -> Vec<u8> {
        if tracked {
            signal(&self.inner, va, size as u64, false, false, None);
        }
        self.inner.view.read_vec_backing(va, size)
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
            self.inner.view.read_vec_backing(va, size),
            tracked,
        )
    }

    fn write_with_redundancy_check(&self, va: u64, data: &[u8]) -> bool {
        // C# `MemoryManagerHostMapped.WriteWithRedundancyCheck`: signal a READ
        // (the data flows CPU -> GPU; no invalidation), compare, copy on change.
        signal(&self.inner, va, data.len() as u64, false, false, None);
        let len = data.len();
        if len <= 2048 {
            let mut stack = [0u8; 2048];
            let cur = &mut stack[..len];
            self.inner.view.read_backing(va, cur);
            if cur == data {
                return false;
            }
        } else {
            let current = self.inner.view.read_vec_backing(va, len);
            if current == data {
                return false;
            }
        }
        self.inner.view.write_backing(va, data);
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

    fn backing_host_info(&self) -> Option<(usize, usize)> {
        Some(self.inner.view.backing_host_info())
    }

    fn translate_to_backing_pa(&self, va: u64) -> Option<u64> {
        self.inner.view.translate_to_backing_pa(va)
    }

    fn cpu_remap_generation(&self) -> u64 {
        self.inner.view.cpu_remap_generation()
    }

    fn commit_backing_range(&self, backing_offset: usize, len: usize) -> bool {
        self.inner.view.commit_backing_range(backing_offset, len)
    }

    fn release_backing_range(&self, backing_offset: usize, len: usize) -> bool {
        self.inner.view.release_backing_range(backing_offset, len)
    }

    fn has_host_tracked_page(&self, va: u64) -> bool {
        self.inner
            .tracking
            .has_host_region(va & !(PAGE_SIZE - 1), PAGE_SIZE)
    }
}

#[cfg(test)]
mod tests {
    use super::{CpuMemoryBackend, GuestCpuMemory, OVERWRITE_EVENT_SIZE, PAGE_SIZE, PAGE_USIZE};
    use ryujinx_cpu::HostMappedAddressSpace;
    use ryujinx_kernel::memory::KMemoryPermission;
    use ryujinx_memory::tracking::{RegionFlags, RegionHandle};
    use std::ops::Range;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    fn mapped_backend(pages: u64) -> (GuestCpuMemory, u64) {
        let mut space = HostMappedAddressSpace::new(8);
        let base = space.guest_base();
        space
            .map_heap(base, pages, KMemoryPermission::READ_AND_WRITE)
            .expect("map heap");
        (GuestCpuMemory::new(space.memory_view()), base)
    }

    const GPU_BYTE: u8 = 0xAA;
    const CPU_BYTE: u8 = 0x55;

    /// Stand-in for a buffer the GPU wrote to: precise writes drop its GPU data,
    /// any other access to a page has to flush what is left on that page.
    struct GpuWrites {
        mem: Arc<GuestCpuMemory>,
        base: u64,
        /// Whether the newest data of a byte is still on the GPU.
        pending: Mutex<Vec<bool>>,
        /// Extents passed to the precise action.
        precise: Mutex<Vec<(u64, u64)>>,
        /// Flushes that found something to wait for.
        flushes: AtomicUsize,
    }

    impl GpuWrites {
        /// Tracks `pages` pages, with [`GPU_BYTE`] written to `written` by the GPU.
        fn new(pages: u64, written: Range<usize>) -> (Arc<Self>, Vec<RegionHandle>) {
            let (mem, base) = mapped_backend(pages);
            let mut pending = vec![false; usize::try_from(pages).unwrap() * PAGE_USIZE];
            pending[written].fill(true);
            let gpu = Arc::new(Self {
                mem: Arc::new(mem),
                base,
                pending: Mutex::new(pending),
                precise: Mutex::default(),
                flushes: AtomicUsize::new(0),
            });
            let handles = (0..pages)
                .map(|page| {
                    let address = base + page * PAGE_SIZE;
                    let handle = gpu
                        .mem
                        .begin_tracking(address, PAGE_SIZE, 0, RegionFlags::NONE);
                    handle.reprotect(false);
                    let precise = Arc::clone(&gpu);
                    handle.register_precise_action(Box::new(move |va, size, write| {
                        assert!(write);
                        precise.drop_range(va, size);
                        true
                    }));
                    let flush = Arc::clone(&gpu);
                    handle.register_action(Box::new(move |_, _| flush.flush_page(address)));
                    handle
                })
                .collect();
            (gpu, handles)
        }

        fn drop_range(&self, va: u64, size: u64) {
            self.precise.lock().unwrap().push((va, size));
            let start = usize::try_from(va - self.base).unwrap();
            let end = start + usize::try_from(size).unwrap();
            self.pending.lock().unwrap()[start..end].fill(false);
        }

        fn flush_page(&self, address: u64) {
            let start = usize::try_from(address - self.base).unwrap();
            let mut waited = false;
            let mut pending = self.pending.lock().unwrap();
            for (offset, pending) in pending[start..start + PAGE_USIZE].iter_mut().enumerate() {
                if std::mem::take(pending) {
                    self.mem
                        .write_untracked(address + offset as u64, &[GPU_BYTE]);
                    waited = true;
                }
            }
            drop(pending);
            if waited {
                self.flushes.fetch_add(1, Ordering::Relaxed);
            }
        }

        fn flushes(&self) -> usize {
            self.flushes.load(Ordering::Relaxed)
        }

        fn bytes(&self, range: Range<usize>) -> Vec<u8> {
            self.mem
                .get_span(self.base + range.start as u64, range.len(), false)
        }
    }

    #[test]
    fn full_overwrite_of_gpu_data_does_not_flush() {
        let (gpu, handles) = GpuWrites::new(1, 0x100..0x200);

        gpu.mem.write(gpu.base + 0x100, &[CPU_BYTE; 0x100]);
        assert_eq!(gpu.flushes(), 0, "nothing of the GPU data survives");
        assert_eq!(gpu.bytes(0x100..0x200), [CPU_BYTE; 0x100]);
        assert!(handles[0].dirty(), "the write still has to reach the GPU");
        assert_eq!(
            *gpu.precise.lock().unwrap(),
            [(gpu.base + 0x100, 0x100)],
            "the exact range is dropped, once, and not again after the copy"
        );

        // The page is not protected anymore, so there is nothing to tell.
        gpu.mem.write(gpu.base + 0x100, &[CPU_BYTE; 0x100]);
        assert_eq!(gpu.precise.lock().unwrap().len(), 1);
    }

    #[test]
    fn partial_overwrite_flushes_the_gpu_data_next_to_it() {
        let (gpu, handles) = GpuWrites::new(1, 0x100..0x400);

        gpu.mem.write(gpu.base + 0x200, &[CPU_BYTE; 0x100]);
        assert_eq!(gpu.flushes(), 1);
        assert_eq!(gpu.bytes(0x100..0x200), [GPU_BYTE; 0x100]);
        assert_eq!(gpu.bytes(0x200..0x300), [CPU_BYTE; 0x100]);
        assert_eq!(gpu.bytes(0x300..0x400), [GPU_BYTE; 0x100]);
        assert!(handles[0].dirty());
    }

    #[test]
    fn writable_region_overwrites_gpu_data_without_a_flush() {
        let (gpu, _handles) = GpuWrites::new(1, 0x100..0x200);

        gpu.mem
            .get_writable_region(gpu.base + 0x100, 0x100, true)
            .data_mut()
            .fill(CPU_BYTE);
        assert_eq!(gpu.flushes(), 0);
        assert_eq!(gpu.bytes(0x100..0x200), [CPU_BYTE; 0x100]);
    }

    #[test]
    fn large_overwrite_is_signaled_in_aligned_parts() {
        const PAGES: usize = 40;
        let (gpu, _handles) = GpuWrites::new(PAGES as u64, 0..PAGES * PAGE_USIZE);

        // Leaves the GPU data at both ends alone.
        let range = 0x800..PAGES * PAGE_USIZE - 0x800;
        gpu.mem
            .write(gpu.base + range.start as u64, &vec![CPU_BYTE; range.len()]);
        assert_eq!(gpu.flushes(), 2, "only the first and the last page");
        assert_eq!(gpu.bytes(0..0x800), [GPU_BYTE; 0x800]);
        assert!(gpu.bytes(range.clone()).iter().all(|&b| b == CPU_BYTE));
        assert_eq!(gpu.bytes(range.end..range.end + 0x800), [GPU_BYTE; 0x800]);

        let mut events = gpu.precise.lock().unwrap().clone();
        events.dedup();
        let mut next = gpu.base + range.start as u64;
        for (va, size) in events {
            assert_eq!(va, next, "no gaps");
            assert_eq!(
                va / OVERWRITE_EVENT_SIZE,
                (va + size - 1) / OVERWRITE_EVENT_SIZE
            );
            next = va + size;
        }
        assert_eq!(next, gpu.base + range.end as u64);
    }

    #[test]
    fn guest_store_flushes_the_whole_page() {
        let (gpu, handles) = GpuWrites::new(1, 0x100..0x200);

        // Faults, and only the address of the access is known then.
        gpu.mem
            .inner
            .view
            .write(gpu.base + 0x100, &[CPU_BYTE; 0x100]);
        assert!(gpu.precise.lock().unwrap().is_empty());
        assert_eq!(gpu.flushes(), 1);
        assert_eq!(gpu.bytes(0x100..0x200), [CPU_BYTE; 0x100]);
        assert!(handles[0].dirty());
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

        // A guest-view store (emulating a JIT guest write) faults on the
        // write-protected page, enters the tracking consultant, recovers, and
        // retries once write protection is lifted.
        mem.inner.view.write(base + 16, &[0xAA, 0xBB, 0xCC, 0xDD]);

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
            mem.inner.view.write(
                base + 32,
                &[i, i.wrapping_add(1), i.wrapping_add(2), i.wrapping_add(3)],
            );
        }

        reader
            .join()
            .expect("concurrent signal thread finished without deadlock");
    }

    /// Regression test for Fix #57 (`Mario & Luigi: Brothership` missing Y1 plane):
    /// when guest memory overlapping an existing `VirtualRegion` is unmapped and
    /// remapped as fresh `READ | WRITE` OS pages (e.g. `svcUnmapMemory` +
    /// `svcMapMemory`), `MemoryTracking::unmap`/`map` must invalidate the cached
    /// `VirtualRegion` protection and re-apply `PAGE_READONLY` so subsequent
    /// guest CPU stores still fault and mark both existing and newly created
    /// tracking handles dirty.
    #[test]
    fn unmap_and_remap_reapplies_write_tracking_protection() {
        use ryujinx_memory::tracking::RegionFlags;

        let mut space = HostMappedAddressSpace::new(8);
        let base = space.guest_base();
        let src_va = base;
        let alias_va = space.page_table().layout().stack_region_start;
        space
            .map_heap(src_va, 2, KMemoryPermission::READ_AND_WRITE)
            .expect("map heap");
        let mem = GuestCpuMemory::new(space.memory_view());

        // Map `src_va` into `alias_va`, track `alias_va`, and arm write protection.
        space
            .page_table_mut()
            .map_memory(alias_va, src_va, PAGE_SIZE)
            .expect("first alias map");
        let stale_handle = mem.begin_tracking(alias_va, PAGE_SIZE, 0, RegionFlags::NONE);
        stale_handle.reprotect(false);
        assert!(!stale_handle.dirty());
        assert!(!stale_handle.unmapped());

        // Unmap and remap `alias_va` while `stale_handle` is still alive: the OS
        // installs a fresh `PAGE_READWRITE` view, so `MappingObserver` must
        // notify `MemoryTracking::unmap` then `MemoryTracking::map` to restore
        // `PAGE_READONLY` on the remapped page.
        space
            .page_table_mut()
            .unmap_memory(alias_va, src_va, PAGE_SIZE)
            .expect("unmap alias");
        assert!(
            stale_handle.unmapped(),
            "unmap must notify live RegionHandle"
        );

        space
            .page_table_mut()
            .map_memory(alias_va, src_va + PAGE_SIZE, PAGE_SIZE)
            .expect("second alias map");
        assert!(
            !stale_handle.unmapped(),
            "remap must clear unmapped flag on live RegionHandle"
        );

        // Create a fresh handle over the exact remapped range (mirroring a newly
        // allocated linear texture reusing that VA) and arm write tracking.
        let new_handle = mem.begin_tracking(alias_va, PAGE_SIZE, 1, RegionFlags::NONE);
        new_handle.reprotect(false);
        assert!(!new_handle.dirty());

        // A guest-view store (emulating a JIT guest store) must fault on
        // `PAGE_READONLY` and mark both handles dirty.
        mem.inner
            .view
            .write(alias_va + 24, &[0x11, 0x22, 0x33, 0x44]);
        assert!(
            new_handle.dirty(),
            "guest store after unmap+remap must fault and dirty new handle"
        );
        assert!(
            stale_handle.dirty(),
            "guest store after unmap+remap must also dirty surviving handle"
        );

        // Also verify `KPageTable::reprotect` (`svcSetMemoryPermission`) cannot
        // silently lift write tracking back to `PAGE_READWRITE`.
        let heap_handle = mem.begin_tracking(src_va, PAGE_SIZE, 2, RegionFlags::NONE);
        heap_handle.reprotect(false);
        assert!(!heap_handle.dirty());
        space
            .page_table_mut()
            .set_memory_permission(src_va, PAGE_SIZE, KMemoryPermission::READ_AND_WRITE)
            .expect("set_memory_permission");
        mem.inner.view.write(src_va + 32, &[0x55, 0x66, 0x77, 0x88]);
        assert!(
            heap_handle.dirty(),
            "guest store after KPageTable reprotect must still fault and dirty handle"
        );
    }

    #[test]
    fn partial_unmap_preserves_tracking_protection_on_surviving_pages() {
        use ryujinx_memory::tracking::RegionFlags;

        // Allocate a contiguous 32-page (128 KiB) view in the stack region (one
        // OS `MapViewOfFile3` view on Windows), arm write tracking on an early
        // page, then partially unmap the upper 16 pages (64 KiB). On Windows,
        // partial unmap must unmap and remap the surviving lower 64 KiB view;
        // its per-page `PAGE_READONLY` tracking protection must be preserved so
        // subsequent guest writes still fault and dirty the tracking handle.
        const TOTAL_PAGES: u64 = 32;
        const HALF_PAGES: u64 = 16;
        let mut space = HostMappedAddressSpace::new(usize::try_from(TOTAL_PAGES).unwrap());
        let src_va = space.guest_base();
        let alias_va = space.page_table().layout().stack_region_start;
        space
            .map_heap(src_va, TOTAL_PAGES, KMemoryPermission::READ_AND_WRITE)
            .expect("map heap");
        space
            .page_table_mut()
            .map_memory(alias_va, src_va, TOTAL_PAGES * PAGE_SIZE)
            .expect("map contiguous 128 KiB alias");

        let mem = GuestCpuMemory::new(space.memory_view());
        let tracked_va = alias_va + 2 * PAGE_SIZE;
        let handle = mem.begin_tracking(tracked_va, PAGE_SIZE, 0, RegionFlags::NONE);
        handle.reprotect(false);
        assert!(!handle.dirty());

        // Partially unmap the upper half so the single WinSegment splits and
        // remaps the surviving prefix `[alias_va .. alias_va + 64 KiB)`.
        space
            .page_table_mut()
            .unmap_memory(
                alias_va + HALF_PAGES * PAGE_SIZE,
                src_va + HALF_PAGES * PAGE_SIZE,
                HALF_PAGES * PAGE_SIZE,
            )
            .expect("partially unmap upper half");

        // A guest-view store to the surviving tracked page must STILL fault on
        // `PAGE_READONLY` and mark `handle` dirty.
        mem.inner
            .view
            .write(tracked_va + 16, &[0xDE, 0xAD, 0xBE, 0xEF]);
        assert!(
            handle.dirty(),
            "surviving tracked page must keep PAGE_READONLY across partial unmap"
        );
    }

    #[test]
    fn write_untracked_and_read_bypass_noaccess_inside_external_flush() {
        use ryujinx_memory::tracking::RegionFlags;
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};

        let (mem, base) = mapped_backend(2);
        let mem = Arc::new(mem);
        let handle = mem.begin_tracking(base, PAGE_SIZE, 0, RegionFlags::NONE);
        handle.reprotect(false);

        let flushed = Arc::new(AtomicBool::new(false));
        let flushed_cb = Arc::clone(&flushed);
        let mem_cb = Arc::clone(&mem);
        // Register a read-tracking action (protects guest page as PAGE_NOACCESS)
        // that calls `write_untracked` from inside the VEH handler — mirroring
        // `Buffer::external_flush`.
        handle.register_action(Box::new(move |addr, _size| {
            mem_cb.write_untracked(addr, &[0x42, 0x43, 0x44, 0x45]);
            flushed_cb.store(true, Ordering::Release);
        }));

        // A guest-view read must fault on PAGE_NOACCESS, run the action
        // (which uses the unprotected backing alias without nested faulting),
        // lift protection, and observe the flushed bytes.
        let mut guest_read = [0u8; 4];
        mem.inner.view.read(base, &mut guest_read);
        assert!(flushed.load(Ordering::Acquire));
        assert_eq!(guest_read, [0x42, 0x43, 0x44, 0x45]);
    }

    #[test]
    fn has_host_tracked_page_checks_single_page_without_adjacent_spill() {
        let (mem, base) = mapped_backend(3);
        let page0 = base;
        let page1 = base + PAGE_SIZE;
        let page2 = base + 2 * PAGE_SIZE;

        assert!(!mem.has_host_tracked_page(page0));
        assert!(!mem.has_host_tracked_page(page1));

        let handle = mem.begin_tracking(page1, PAGE_SIZE, 0, RegionFlags::NONE);
        // Unaligned offset near the end of `page0` must NOT spill into tracked `page1`.
        assert!(!mem.has_host_tracked_page(page0));
        assert!(!mem.has_host_tracked_page(page0 + PAGE_SIZE - 8));
        assert!(mem.has_host_tracked_page(page1));
        assert!(mem.has_host_tracked_page(page1 + PAGE_SIZE - 8));
        assert!(!mem.has_host_tracked_page(page2));

        drop(handle);
        assert!(!mem.has_host_tracked_page(page1));
    }
}
