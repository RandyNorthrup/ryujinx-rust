// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Physical memory bridge between CPU and GPU.
//!
//! Corresponds to C# `Ryujinx.Graphics.Gpu.Memory.PhysicalMemory`.
//!
//! This struct wraps a CPU memory backend (object-safe [`CpuMemoryBackend`]
//! trait) and provides the [`PhysicalMemoryOps`] trait needed by
//! [`MemoryManager`] for GPU VA -> CPU PA translation.
//!
//! It also provides multi-range read/write helpers, memory tracking
//! delegation, and reference counting for the underlying CPU memory.

use std::cell::Cell;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicI32, AtomicU8, AtomicU32, AtomicU64, Ordering, fence};

use parking_lot::RwLock;
use ryujinx_memory::range::{AddressRange, HostMemoryRange, MultiRange};
use ryujinx_memory::tracking::{
    MultiRegionHandle, RegionFlags, RegionHandle, SmartMultiRegionHandle,
};
use ryujinx_memory::writable_region::WritableRegion;

use super::memory_manager::{PAGE_MASK, PTE_UNMAPPED};
use super::resource_kind::ResourceKind;

// ---------------------------------------------------------------------------
// Object-safe CPU memory backend trait
// ---------------------------------------------------------------------------

/// Object-safe trait encapsulating CPU memory operations needed by [`PhysicalMemory`].
///
/// This trait is the Rust equivalent of C#'s `IVirtualMemoryManagerTracked`
/// interface, but flattened to byte-level operations so it can be used as
/// `dyn CpuMemoryBackend`. Generic value reads/writes are provided as
/// convenience methods on [`PhysicalMemory`] itself.
pub trait CpuMemoryBackend: Send + Sync {
    /// Read bytes from virtual address.
    fn read(&self, va: u64, data: &mut [u8]);
    /// Write bytes with write tracking.
    fn write(&self, va: u64, data: &[u8]);
    /// Write bytes without triggering write tracking.
    fn write_untracked(&self, va: u64, data: &[u8]);
    /// Get a copy of data at virtual address.
    fn get_span(&self, va: u64, size: usize, tracked: bool) -> Vec<u8>;
    /// Get host memory regions backing the given virtual range.
    fn get_host_regions(&self, va: u64, size: u64) -> Vec<HostMemoryRange>;
    /// Check if a single address is mapped.
    fn is_mapped(&self, va: u64) -> bool;
    /// Signal memory tracking (dirty-page notification).
    fn signal_memory_tracking(
        &self,
        va: u64,
        size: u64,
        write: bool,
        precise: bool,
        exempt_id: Option<i32>,
    );
    /// Get a writable region for in-place modification with write-back on drop.
    fn get_writable_region(&self, va: u64, size: usize, tracked: bool) -> WritableRegion;
    /// Write data only if it differs from current content.
    fn write_with_redundancy_check(&self, va: u64, data: &[u8]) -> bool;
    /// Begin tracking a single region.
    fn begin_tracking(&self, address: u64, size: u64, id: i32, flags: RegionFlags) -> RegionHandle;
    /// Begin granular tracking over a large region.
    fn begin_granular_tracking(
        &self,
        address: u64,
        size: u64,
        handles: Option<Vec<RegionHandle>>,
        granularity: u64,
        id: i32,
        flags: RegionFlags,
    ) -> MultiRegionHandle;
    /// Begin smart granular tracking.
    fn begin_smart_granular_tracking(
        &self,
        address: u64,
        size: u64,
        granularity: u64,
        id: i32,
    ) -> SmartMultiRegionHandle;
    /// Optional unprotected linear DRAM host backing `(ptr, size)` for zero-copy
    /// `VK_EXT_external_memory_host` GPU BDA import.
    fn backing_host_info(&self) -> Option<(usize, usize)> {
        None
    }
    /// Optional lock-free translation of guest CPU VA -> linear DRAM backing offset.
    fn translate_to_backing_pa(&self, _va: u64) -> Option<u64> {
        None
    }
    /// Monotonic generation incremented on every guest CPU VA -> linear DRAM
    /// backing mapping mutation (`map`/`unmap`/`alias`).
    ///
    /// Returns `0` when the backend does not track CPU VA remaps; callers
    /// caching host backing pointers must bypass caching when `0`.
    fn cpu_remap_generation(&self) -> u64 {
        0
    }
    /// Ensures a linear DRAM backing slice is OS-committed for external GPU import.
    fn commit_backing_range(&self, _backing_offset: usize, _len: usize) -> bool {
        false
    }
    /// Reverts one [`Self::commit_backing_range`] of the same range, once the GPU has no
    /// access to it anymore. Returns `false` if nothing was pinned.
    fn release_backing_range(&self, _backing_offset: usize, _len: usize) -> bool {
        false
    }
    /// Optional lock-free, zero-copy check of whether every mapped byte in
    /// `[va, va + len)` is zero (bypassing intermediate copy buffers).
    fn is_range_zero(&self, _va: u64, _len: usize) -> Option<bool> {
        None
    }
    /// Returns `true` when `[backing_pa, backing_pa + size)` in the linear
    /// DRAM backing contains at least one sparse/unallocated OS hole (Linux
    /// `memfd`), so callers avoid faulting zero-filled physical `Shmem` pages
    /// through direct `mmap` reads.
    fn backing_range_has_hole(&self, _backing_pa: u64, _size: usize) -> bool {
        false
    }
    /// Returns `true` when `[backing_pa, backing_pa + size)` in the linear
    /// DRAM backing contains at least one allocated data byte (`false` when
    /// the entire range is untouched Linux `memfd` sparse holes).
    ///
    /// Defaults conservatively to `true` when unsupported.
    fn backing_range_has_data(&self, _backing_pa: u64, _size: usize) -> bool {
        true
    }
    /// Lock-free check for whether any host tracking region overlaps the 4 KiB
    /// page containing `va`.
    ///
    /// Defaults to `true` (conservative) when unsupported.
    fn has_host_tracked_page(&self, _va: u64) -> bool {
        true
    }
}

/// Blanket implementation of [`CpuMemoryBackend`] for any
/// `VirtualMemoryManagerTracked` implementor.
///
/// This allows construction of `PhysicalMemory` from any concrete CPU
/// memory manager without generic propagation.
impl<M> CpuMemoryBackend for M
where
    M: ryujinx_cpu::VirtualMemoryManagerTracked,
{
    fn read(&self, va: u64, data: &mut [u8]) {
        ryujinx_memory::VirtualMemoryManager::read(self, va, data);
    }
    fn write(&self, va: u64, data: &[u8]) {
        ryujinx_memory::WritableBlock::write(self, va, data);
    }
    fn write_untracked(&self, va: u64, data: &[u8]) {
        ryujinx_cpu::VirtualMemoryManagerTracked::write_untracked(self, va, data);
    }
    fn get_span(&self, va: u64, size: usize, tracked: bool) -> Vec<u8> {
        ryujinx_memory::VirtualMemoryManager::get_span(self, va, size, tracked)
    }
    fn get_host_regions(&self, va: u64, size: u64) -> Vec<HostMemoryRange> {
        ryujinx_memory::VirtualMemoryManager::get_host_regions(self, va, size)
    }
    fn is_mapped(&self, va: u64) -> bool {
        ryujinx_memory::VirtualMemoryManager::is_mapped(self, va)
    }
    fn signal_memory_tracking(
        &self,
        va: u64,
        size: u64,
        write: bool,
        precise: bool,
        exempt_id: Option<i32>,
    ) {
        ryujinx_memory::VirtualMemoryManager::signal_memory_tracking(
            self, va, size, write, precise, exempt_id,
        );
    }
    fn get_writable_region(&self, va: u64, size: usize, tracked: bool) -> WritableRegion {
        ryujinx_memory::VirtualMemoryManager::get_writable_region(self, va, size, tracked)
    }
    fn write_with_redundancy_check(&self, va: u64, data: &[u8]) -> bool {
        ryujinx_memory::VirtualMemoryManager::write_with_redundancy_check(self, va, data)
    }
    fn begin_tracking(&self, address: u64, size: u64, id: i32, flags: RegionFlags) -> RegionHandle {
        ryujinx_cpu::VirtualMemoryManagerTracked::begin_tracking(self, address, size, id, flags)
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
        ryujinx_cpu::VirtualMemoryManagerTracked::begin_granular_tracking(
            self,
            address,
            size,
            handles,
            granularity,
            id,
            flags,
        )
    }
    fn begin_smart_granular_tracking(
        &self,
        address: u64,
        size: u64,
        granularity: u64,
        id: i32,
    ) -> SmartMultiRegionHandle {
        ryujinx_cpu::VirtualMemoryManagerTracked::begin_smart_granular_tracking(
            self,
            address,
            size,
            granularity,
            id,
        )
    }
}

// ---------------------------------------------------------------------------
// Overwrite extent
// ---------------------------------------------------------------------------

thread_local! {
    /// `[start, end)` this thread is replacing through
    /// [`PhysicalMemory::write_with_redundancy_check`]; empty when it is not.
    static OVERWRITE_EXTENT: Cell<(u64, u64)> = const { Cell::new((0, 0)) };
}

/// Announces an overwrite on this thread until dropped.
struct OverwriteScope {
    outer: (u64, u64),
}

impl OverwriteScope {
    fn enter(address: u64, size: u64) -> Self {
        let extent = (address, address.saturating_add(size));
        Self {
            outer: OVERWRITE_EXTENT.with(|cell| cell.replace(extent)),
        }
    }
}

impl Drop for OverwriteScope {
    fn drop(&mut self) {
        OVERWRITE_EXTENT.with(|cell| cell.set(self.outer));
    }
}

/// Whether this thread is replacing all of `[address, address + size)`, making
/// its previous content irrelevant even though the write signals a read.
pub(super) fn is_overwriting(address: u64, size: u64) -> bool {
    let (start, end) = OVERWRITE_EXTENT.with(Cell::get);
    size != 0 && start <= address && address.saturating_add(size) <= end
}

// ---------------------------------------------------------------------------
// Untracked write watch
// ---------------------------------------------------------------------------

/// Number of 64-bit words in [`UntrackedWriteWatch::page_bloom`] (`256 * 64 = 16384` bits = 2 KiB,
/// 64 MiB stride at 4 KiB page granularity).
const CODE_WATCH_BLOOM_WORDS: usize = 256;
/// Total 4 KiB-page slots in [`UntrackedWriteWatch::page_bloom`].
const CODE_WATCH_BLOOM_BITS: usize = CODE_WATCH_BLOOM_WORDS * 64;

/// Notices writes to a few watched ranges that do not go through memory tracking.
struct UntrackedWriteWatch {
    /// Bounding box of `ranges`, which rejects most writes without a lock.
    start: AtomicU64,
    end: AtomicU64,
    /// Lock-free 4 KiB-page presence filter over `ranges`, rejecting report and
    /// semaphore pool writes between disjoint shader-code segments without
    /// acquiring `self.ranges.read()`.
    page_bloom: [AtomicU64; CODE_WATCH_BLOOM_WORDS],
    /// Sorted, disjoint `[start, end)` ranges.
    ranges: RwLock<Vec<(u64, u64)>>,
    /// Number of writes that touched `ranges`.
    generation: AtomicU64,
}

impl UntrackedWriteWatch {
    const fn new() -> Self {
        Self {
            start: AtomicU64::new(u64::MAX),
            end: AtomicU64::new(0),
            page_bloom: [const { AtomicU64::new(0) }; CODE_WATCH_BLOOM_WORDS],
            ranges: RwLock::new(Vec::new()),
            generation: AtomicU64::new(0),
        }
    }

    fn mark_bloom_range(&self, start: u64, end: u64) {
        if end <= start {
            return;
        }
        let first_page = start >> 12;
        let last_page = (end - 1) >> 12;
        let page_count = last_page - first_page + 1;
        if page_count >= CODE_WATCH_BLOOM_BITS as u64 {
            for word in &self.page_bloom {
                word.store(u64::MAX, Ordering::Release);
            }
            return;
        }
        for page in first_page..=last_page {
            let bit = (page as usize) & (CODE_WATCH_BLOOM_BITS - 1);
            self.page_bloom[bit >> 6].fetch_or(1u64 << (bit & 63), Ordering::Release);
        }
    }

    /// Watch `[address, address + size)` from now on.
    fn add(&self, address: u64, size: u64) {
        if size == 0 {
            return;
        }
        let (mut start, mut end) = (address, address.saturating_add(size));
        let mut ranges = self.ranges.write();
        let first = ranges.partition_point(|&(_, e)| e < start);
        let last = ranges.partition_point(|&(s, _)| s <= end);
        if first < last {
            start = start.min(ranges[first].0);
            end = end.max(ranges[last - 1].1);
        }
        ranges.splice(first..last, [(start, end)]);
        self.mark_bloom_range(start, end);
        self.start.fetch_min(start, Ordering::AcqRel);
        self.end.fetch_max(end, Ordering::AcqRel);
    }

    /// Lock-free conservative check for whether `[address, address + size)` may
    /// intersect any watched code range. Guaranteed zero false negatives.
    #[inline]
    fn has_any_in_range(&self, address: u64, size: usize) -> bool {
        if size == 0 {
            return false;
        }
        let end = address.saturating_add(size as u64);
        if address >= self.end.load(Ordering::Acquire) || end <= self.start.load(Ordering::Acquire)
        {
            return false;
        }
        let first_page = address >> 12;
        let last_page = (end - 1) >> 12;
        if first_page == last_page {
            let bit = (first_page as usize) & (CODE_WATCH_BLOOM_BITS - 1);
            return (self.page_bloom[bit >> 6].load(Ordering::Acquire) & (1u64 << (bit & 63))) != 0;
        }
        let page_count = last_page - first_page + 1;
        if page_count >= CODE_WATCH_BLOOM_BITS as u64 {
            return true;
        }
        for page in first_page..=last_page {
            let bit = (page as usize) & (CODE_WATCH_BLOOM_BITS - 1);
            if (self.page_bloom[bit >> 6].load(Ordering::Acquire) & (1u64 << (bit & 63))) != 0 {
                return true;
            }
        }
        false
    }

    #[cold]
    #[inline(never)]
    fn note_write_locked(&self, address: u64, size: usize) {
        let end = address.saturating_add(size as u64);
        let ranges = self.ranges.read();
        let first = ranges.partition_point(|&(_, e)| e <= address);
        if ranges.get(first).is_some_and(|&(s, _)| s < end) {
            self.generation.fetch_add(1, Ordering::AcqRel);
        }
    }

    /// Record a write that just completed.
    #[inline]
    fn note_write(&self, address: u64, size: usize) {
        if self.has_any_in_range(address, size) {
            self.note_write_locked(address, size);
        }
    }
}

// ---------------------------------------------------------------------------
// Direct host-DRAM report page cache
// ---------------------------------------------------------------------------

/// Monotonic per-[`PhysicalMemory`] instance ID for TLS `ReportPageCache` tagging.
static NEXT_PHYSICAL_MEMORY_ID: AtomicU64 = AtomicU64::new(1);

/// Number of direct-mapped entries in the thread-local `ReportPageCache`
/// (power of two; 256 entries cover 1 MiB of active report/semaphore pages).
const REPORT_PAGE_CACHE_SIZE: usize = 256;

/// Cached report page mapping `(pm_id, pa_page)` at `(tracked_gen, remap_gen)`
/// directly to its unprotected linear host DRAM page pointer (`host_page_ptr`),
/// tagging whether the page is host-tracked (`is_tracked`) and whether the
/// Linux BDA hole-wake notification already ran for this page (`notified_bda_hole`).
#[derive(Clone, Copy)]
struct ReportPageCacheEntry {
    pm_id: u64,
    pa_page: u64,
    tracked_gen: u64,
    remap_gen: u64,
    host_page_ptr: usize,
    is_tracked: bool,
    notified_bda_hole: bool,
}

impl ReportPageCacheEntry {
    const EMPTY: Self = Self {
        pm_id: 0,
        pa_page: u64::MAX,
        tracked_gen: 0,
        remap_gen: 0,
        host_page_ptr: 0,
        is_tracked: false,
        notified_bda_hole: false,
    };

    #[inline]
    const fn matches(self, pm_id: u64, pa_page: u64, tracked_gen: u64, remap_gen: u64) -> bool {
        self.pm_id == pm_id
            && self.pa_page == pa_page
            && self.tracked_gen == tracked_gen
            && self.remap_gen == remap_gen
            && self.host_page_ptr != 0
    }
}

/// Thread-local cache of verified report/semaphore page host DRAM pointers
/// (1-entry MRU front + 256-entry direct-mapped table).
struct ReportPageCache {
    mru: Cell<ReportPageCacheEntry>,
    entries: [Cell<ReportPageCacheEntry>; REPORT_PAGE_CACHE_SIZE],
}

impl ReportPageCache {
    const fn new() -> Self {
        Self {
            mru: Cell::new(ReportPageCacheEntry::EMPTY),
            entries: [const { Cell::new(ReportPageCacheEntry::EMPTY) }; REPORT_PAGE_CACHE_SIZE],
        }
    }

    #[inline]
    const fn slot_index(pa_page: u64) -> usize {
        let page_idx = pa_page >> 12;
        ((page_idx ^ (page_idx >> 8)) as usize) & (REPORT_PAGE_CACHE_SIZE - 1)
    }

    #[inline]
    fn lookup(
        &self,
        pm_id: u64,
        pa_page: u64,
        tracked_gen: u64,
        remap_gen: u64,
    ) -> Option<(usize, bool, bool)> {
        let mru = self.mru.get();
        if mru.matches(pm_id, pa_page, tracked_gen, remap_gen) {
            return Some((mru.host_page_ptr, mru.is_tracked, mru.notified_bda_hole));
        }
        let entry = self.entries[Self::slot_index(pa_page)].get();
        if entry.matches(pm_id, pa_page, tracked_gen, remap_gen) {
            self.mru.set(entry);
            return Some((
                entry.host_page_ptr,
                entry.is_tracked,
                entry.notified_bda_hole,
            ));
        }
        None
    }

    #[inline]
    fn insert(&self, entry: ReportPageCacheEntry) {
        self.mru.set(entry);
        self.entries[Self::slot_index(entry.pa_page)].set(entry);
    }
}

thread_local! {
    /// Per-thread cache of verified untracked report/semaphore host DRAM page pointers.
    static REPORT_PAGE_CACHE: ReportPageCache = const { ReportPageCache::new() };
    /// Per-thread cache of verified contiguous linear-DRAM backing runs keyed by
    /// `(pm_id, remap_gen)` so back-to-back BDA Step 1b -> Step 1c and repeat
    /// range lookups skip per-page `translate_to_backing_pa` loops.
    static CONTIG_RUN_CACHE: ContigRunCache = const { ContigRunCache::new() };
}

const CONTIG_RUN_CACHE_SIZE: usize = 64;
const CONTIG_RUN_MAX_BYTES: u64 = 4 * 1024 * 1024;

#[derive(Clone, Copy)]
struct ContigRunCacheEntry {
    pm_id: u64,
    remap_gen: u64,
    cva_start: u64,
    cva_end: u64,
    pa_start: u64,
}

impl ContigRunCacheEntry {
    const EMPTY: Self = Self {
        pm_id: 0,
        remap_gen: 0,
        cva_start: 0,
        cva_end: 0,
        pa_start: 0,
    };

    #[inline]
    const fn lookup_span(
        self,
        pm_id: u64,
        remap_gen: u64,
        cva: u64,
        len: u64,
    ) -> Option<(u64, u64)> {
        if self.pm_id == pm_id
            && self.remap_gen == remap_gen
            && cva >= self.cva_start
            && cva < self.cva_end
        {
            let off = cva - self.cva_start;
            let rem = self.cva_end - cva;
            let avail = if rem < len { rem } else { len };
            Some((self.pa_start.wrapping_add(off), avail))
        } else {
            None
        }
    }
}

struct ContigRunCache {
    mru: Cell<ContigRunCacheEntry>,
    entries: [Cell<ContigRunCacheEntry>; CONTIG_RUN_CACHE_SIZE],
}

impl ContigRunCache {
    const fn new() -> Self {
        Self {
            mru: Cell::new(ContigRunCacheEntry::EMPTY),
            entries: [const { Cell::new(ContigRunCacheEntry::EMPTY) }; CONTIG_RUN_CACHE_SIZE],
        }
    }

    #[inline]
    const fn slot_index(cva: u64) -> usize {
        let chunk = cva >> 22;
        ((chunk ^ (chunk >> 6)) as usize) & (CONTIG_RUN_CACHE_SIZE - 1)
    }

    #[inline]
    fn lookup(&self, pm_id: u64, remap_gen: u64, cva: u64, len: u64) -> Option<(u64, u64)> {
        let mru = self.mru.get();
        if let Some(hit) = mru.lookup_span(pm_id, remap_gen, cva, len) {
            return Some(hit);
        }
        let entry = self.entries[Self::slot_index(cva)].get();
        if let Some(hit) = entry.lookup_span(pm_id, remap_gen, cva, len) {
            self.mru.set(entry);
            return Some(hit);
        }
        None
    }

    #[inline]
    fn insert(&self, entry: ContigRunCacheEntry) {
        self.mru.set(entry);
        self.entries[Self::slot_index(entry.cva_start)].set(entry);
    }
}

/// Writes `data` directly to a verified live host DRAM backing address using
/// atomic stores so concurrent guest CPU threads polling report/semaphore
/// memory observe release-ordered writes without Rust data-race UB.
///
/// # Safety
/// `[dst_addr, dst_addr + data.len())` must lie within a live, writable,
/// unprotected linear host DRAM backing page for the duration of this call.
#[inline]
pub(crate) unsafe fn write_report_bytes_direct(dst_addr: usize, data: &[u8]) {
    let len = data.len();
    if len == 4 && (dst_addr & 3) == 0 {
        let val = u32::from_ne_bytes([data[0], data[1], data[2], data[3]]);
        let dst_ptr = std::ptr::with_exposed_provenance_mut::<u32>(dst_addr);
        // SAFETY: `dst_ptr` is 4-byte aligned and valid for 4 writable bytes.
        let slot = unsafe { AtomicU32::from_ptr(dst_ptr) };
        slot.store(val, Ordering::Release);
        return;
    }
    if len == 8 && (dst_addr & 7) == 0 {
        let val = u64::from_ne_bytes([
            data[0], data[1], data[2], data[3], data[4], data[5], data[6], data[7],
        ]);
        let dst_ptr = std::ptr::with_exposed_provenance_mut::<u64>(dst_addr);
        // SAFETY: `dst_ptr` is 8-byte aligned and valid for 8 writable bytes.
        let slot = unsafe { AtomicU64::from_ptr(dst_ptr) };
        slot.store(val, Ordering::Release);
        return;
    }
    if len == 16 && (dst_addr & 7) == 0 {
        // Maxwell 16-byte report layout: `[payload_or_counter: u64, timestamp: u64]`.
        // Store the timestamp first (`Relaxed`), then publish the low word with
        // `Release` so guest polling the low word observes the completed timestamp.
        let lo = u64::from_ne_bytes([
            data[0], data[1], data[2], data[3], data[4], data[5], data[6], data[7],
        ]);
        let hi = u64::from_ne_bytes([
            data[8], data[9], data[10], data[11], data[12], data[13], data[14], data[15],
        ]);
        let lo_ptr = std::ptr::with_exposed_provenance_mut::<u64>(dst_addr);
        let hi_ptr = std::ptr::with_exposed_provenance_mut::<u64>(dst_addr + 8);
        // SAFETY: `lo_ptr` and `hi_ptr` are 8-byte aligned and valid for 8 writable bytes each.
        let hi_slot = unsafe { AtomicU64::from_ptr(hi_ptr) };
        let lo_slot = unsafe { AtomicU64::from_ptr(lo_ptr) };
        hi_slot.store(hi, Ordering::Relaxed);
        lo_slot.store(lo, Ordering::Release);
        return;
    }
    let dst_ptr = std::ptr::with_exposed_provenance_mut::<u8>(dst_addr);
    let mut offset = 0usize;
    while offset < len && ((dst_addr + offset) & 7) != 0 {
        // SAFETY: `dst_ptr.add(offset)` is within `[dst_addr, dst_addr + len)`.
        let byte_slot = unsafe { AtomicU8::from_ptr(dst_ptr.add(offset)) };
        byte_slot.store(data[offset], Ordering::Relaxed);
        offset += 1;
    }
    while offset + 8 <= len {
        let val = u64::from_ne_bytes([
            data[offset],
            data[offset + 1],
            data[offset + 2],
            data[offset + 3],
            data[offset + 4],
            data[offset + 5],
            data[offset + 6],
            data[offset + 7],
        ]);
        let word_ptr = std::ptr::with_exposed_provenance_mut::<u64>(dst_addr + offset);
        // SAFETY: `word_ptr` is 8-byte aligned and valid for 8 writable bytes.
        let word_slot = unsafe { AtomicU64::from_ptr(word_ptr) };
        word_slot.store(val, Ordering::Relaxed);
        offset += 8;
    }
    while offset < len {
        // SAFETY: `dst_ptr.add(offset)` is within `[dst_addr, dst_addr + len)`.
        let byte_slot = unsafe { AtomicU8::from_ptr(dst_ptr.add(offset)) };
        byte_slot.store(data[offset], Ordering::Relaxed);
        offset += 1;
    }
    fence(Ordering::Release);
}

// ---------------------------------------------------------------------------
// PhysicalMemory (non-generic)
// ---------------------------------------------------------------------------

/// Outcome of [`PhysicalMemory::with_backing_slice_checked`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackingSliceOutcome<R> {
    /// Direct linear-DRAM backing word slice succeeded and returned `R`.
    Ok(R),
    /// Range is mapped and contiguous in linear DRAM backing, but on Linux
    /// `memfd` (`size >= 16 KiB`) it contains at least one sparse hole —
    /// callers should fall back to `read_bytes` (`pread`) rather than per-page
    /// `4 KiB` `with_backing_slice` calls.
    SparseHole,
    /// Linear backing is unavailable, or the range is empty, unmapped,
    /// non-contiguous, or unaligned.
    Unavailable,
}

/// Physical memory accessible from the GPU.
///
/// Backed by CPU virtual addresses via a [`CpuMemoryBackend`] trait object.
/// This is non-generic to avoid propagating type parameters through the
/// entire GPU subsystem (matching C# where `PhysicalMemory` holds an
/// `IVirtualMemoryManagerTracked` interface reference).
pub struct PhysicalMemory {
    /// Unique monotonic ID for this instance (tags TLS `ReportPageCache`).
    id: u64,
    /// CPU memory backend (type-erased).
    cpu_memory: Box<dyn CpuMemoryBackend>,
    /// Reference count for this physical memory instance.
    reference_count: AtomicI32,
    /// Monotonic generation bumped whenever a new host tracking region is
    /// registered via this [`PhysicalMemory`], invalidating `ReportPageCache`.
    host_tracked_gen: AtomicU64,
    /// Untracked writes to guest code that is being tracked.
    code_writes: UntrackedWriteWatch,
}

impl PhysicalMemory {
    /// Creates a new physical memory instance backed by the given CPU memory.
    #[must_use]
    pub fn new(cpu_memory: Box<dyn CpuMemoryBackend>) -> Self {
        Self {
            id: NEXT_PHYSICAL_MEMORY_ID.fetch_add(1, Ordering::Relaxed),
            cpu_memory,
            reference_count: AtomicI32::new(1),
            host_tracked_gen: AtomicU64::new(1),
            code_writes: UntrackedWriteWatch::new(),
        }
    }

    /// Returns a reference to the underlying CPU memory backend.
    pub fn cpu_memory(&self) -> &dyn CpuMemoryBackend {
        &*self.cpu_memory
    }

    /// Increments the reference count.
    pub fn increment_reference_count(&self) {
        self.reference_count.fetch_add(1, Ordering::AcqRel);
    }

    /// Decrements the reference count.
    /// Returns `true` if the count reached zero (caller should clean up).
    pub fn decrement_reference_count(&self) -> bool {
        self.reference_count.fetch_sub(1, Ordering::AcqRel) == 1
    }

    // -----------------------------------------------------------------------
    // Host pointer
    // -----------------------------------------------------------------------

    /// Gets a host pointer for a single-range physical memory region.
    ///
    /// Returns `0` if the range is not a single contiguous region or is unmapped.
    pub fn get_host_pointer(&self, range: &MultiRange) -> usize {
        if range.count() == 1 {
            let sub = range.get_sub_range(0);
            if sub.address() != PTE_UNMAPPED {
                let regions = self.cpu_memory.get_host_regions(sub.address(), sub.size());
                if regions.len() == 1 {
                    return regions[0].address;
                }
            }
        }
        0
    }

    // -----------------------------------------------------------------------
    // Read operations
    // -----------------------------------------------------------------------

    /// Reads raw bytes from physical memory into `data` without triggering
    /// read tracking or allocating a temporary buffer.
    pub fn read_bytes(&self, address: u64, data: &mut [u8]) {
        self.cpu_memory.read(address, data);
    }

    /// Runs `f` on `size` bytes at `address` right where the host keeps them,
    /// without copying them or triggering read tracking, reporting whether a
    /// miss was caused by a Linux `memfd` sparse hole (`>= 16 KiB`) or by an
    /// unavailable/non-contiguous/unaligned backing range.
    ///
    /// Hot `< 16 KiB` callers pay zero syscalls or locks.
    pub fn with_backing_slice_checked<R, F: FnOnce(&[AtomicU64]) -> R>(
        &self,
        address: u64,
        size: usize,
        f: F,
    ) -> BackingSliceOutcome<R> {
        self.with_backing_slice_with_hole_guard(address, size, true, f)
    }

    /// Like [`Self::with_backing_slice_checked`], allowing callers that have
    /// already verified the range is hole-free at the current
    /// `cpu_remap_generation` to pass `check_holes = false` and skip per-call
    /// `lseek(SEEK_HOLE)` syscalls on Linux.
    pub fn with_backing_slice_with_hole_guard<R, F: FnOnce(&[AtomicU64]) -> R>(
        &self,
        address: u64,
        size: usize,
        check_holes: bool,
        f: F,
    ) -> BackingSliceOutcome<R> {
        #[cfg(not(target_os = "linux"))]
        let _ = check_holes;
        const WORD_SIZE: usize = std::mem::size_of::<AtomicU64>();

        let Some((base, backing_size)) = self.cpu_memory.backing_host_info() else {
            return BackingSliceOutcome::Unavailable;
        };
        if base == 0 || size == 0 || size % WORD_SIZE != 0 {
            return BackingSliceOutcome::Unavailable;
        }

        let Some(last) = address.checked_add(size as u64 - 1) else {
            return BackingSliceOutcome::Unavailable;
        };
        let Some(backing_start) = self.cpu_memory.translate_to_backing_pa(address) else {
            return BackingSliceOutcome::Unavailable;
        };
        let mut page_end = address | PAGE_MASK;
        while page_end < last {
            let page = page_end + 1;
            let Some(expected) = backing_start.checked_add(page - address) else {
                return BackingSliceOutcome::Unavailable;
            };
            if self.cpu_memory.translate_to_backing_pa(page) != Some(expected) {
                return BackingSliceOutcome::Unavailable;
            }
            page_end = page | PAGE_MASK;
        }

        let Ok(offset) = usize::try_from(backing_start) else {
            return BackingSliceOutcome::Unavailable;
        };
        if offset
            .checked_add(size)
            .is_none_or(|end| end > backing_size)
        {
            return BackingSliceOutcome::Unavailable;
        }
        // On Linux `memfd` (`MAP_SHARED`), reading untouched sparse holes via
        // the `mmap` alias permanently allocates zero-filled `Shmem` pages.
        // For multi-page reads (`>= 16 KiB`), bail out to the `pread`-backed
        // `read_bytes` fallback whenever the range contains any sparse hole.
        #[cfg(target_os = "linux")]
        if check_holes
            && size >= 16 * 1024
            && self.cpu_memory.backing_range_has_hole(backing_start, size)
        {
            return BackingSliceOutcome::SparseHole;
        }
        let words = (base + offset) as *const AtomicU64;
        if !words.is_aligned() {
            return BackingSliceOutcome::Unavailable;
        }
        // SAFETY: `words` is aligned, and all `size` bytes from it on belong to
        // mapped guest pages, which are committed in the backing view. That view
        // is unprotected and lives as long as `self.cpu_memory`. Any bit pattern
        // is valid, and atomics may be written to by others.
        let words = unsafe { std::slice::from_raw_parts(words, size / WORD_SIZE) };
        BackingSliceOutcome::Ok(f(words))
    }

    /// Runs `f` on `size` bytes at `address` right where the host keeps them,
    /// without copying them or triggering read tracking.
    ///
    /// The guest may write to them meanwhile, hence the atomic words: load them
    /// with [`Ordering::Relaxed`], and expect the guest's little-endian order.
    ///
    /// Returns `None` without calling `f` if the backend has no linear backing,
    /// or if the range is empty, partly unmapped, not contiguous in the backing
    /// or not made of aligned words. [`Self::read_bytes`] handles all of those.
    pub fn with_backing_slice<R>(
        &self,
        address: u64,
        size: usize,
        f: impl FnOnce(&[AtomicU64]) -> R,
    ) -> Option<R> {
        match self.with_backing_slice_checked(address, size, f) {
            BackingSliceOutcome::Ok(r) => Some(r),
            BackingSliceOutcome::SparseHole | BackingSliceOutcome::Unavailable => None,
        }
    }

    /// Returns `true` when `[backing_pa, backing_pa + size)` in the linear
    /// DRAM backing contains at least one allocated data byte (`false` when
    /// the entire range is untouched Linux `memfd` sparse holes).
    #[inline]
    #[must_use]
    pub fn backing_range_has_data(&self, backing_pa: u64, size: usize) -> bool {
        self.cpu_memory.backing_range_has_data(backing_pa, size)
    }

    /// Translates `[cva, cva + len)` to the longest contiguous linear DRAM
    /// backing run `(dram_pa, contig_bytes)` up to `min(len, 4 MiB)` and within
    /// the linear backing bounds, caching verified runs per thread against
    /// `cpu_remap_generation()`.
    #[must_use]
    pub fn translate_contiguous_backing_run(&self, cva: u64, len: u64) -> Option<(u64, u64)> {
        if len == 0 {
            return None;
        }
        let (base, backing_size) = self.cpu_memory.backing_host_info()?;
        if base == 0 || backing_size == 0 {
            return None;
        }
        let remap_gen = self.cpu_memory.cpu_remap_generation();
        if remap_gen != 0 {
            if let Some(hit) =
                CONTIG_RUN_CACHE.with(|cache| cache.lookup(self.id, remap_gen, cva, len))
            {
                return Some(hit);
            }
        }
        let first_pa = self.cpu_memory.translate_to_backing_pa(cva)?;
        let first_pa_usize = usize::try_from(first_pa).ok()?;
        if first_pa_usize >= backing_size {
            return None;
        }
        let max_by_backing = (backing_size - first_pa_usize) as u64;
        let max_len = len.min(CONTIG_RUN_MAX_BYTES).min(max_by_backing);
        if max_len == 0 {
            return None;
        }
        let page_size = PAGE_MASK + 1;
        let first_page_rem = (page_size - (cva & PAGE_MASK)).min(max_len);
        let mut contig = first_page_rem;
        while contig < max_len {
            let Some(next_cva) = cva.checked_add(contig) else {
                break;
            };
            let Some(expected_pa) = first_pa.checked_add(contig) else {
                break;
            };
            if self.cpu_memory.translate_to_backing_pa(next_cva) != Some(expected_pa) {
                break;
            }
            contig = contig.saturating_add(page_size).min(max_len);
        }
        if remap_gen != 0
            && contig >= page_size
            && self.cpu_memory.cpu_remap_generation() == remap_gen
        {
            if let Some(cva_end) = cva.checked_add(contig) {
                CONTIG_RUN_CACHE.with(|cache| {
                    cache.insert(ContigRunCacheEntry {
                        pm_id: self.id,
                        remap_gen,
                        cva_start: cva,
                        cva_end,
                        pa_start: first_pa,
                    });
                });
            }
        }
        Some((first_pa, contig))
    }

    /// Returns `true` when `[backing_pa, backing_pa + size)` in the linear
    /// DRAM backing contains at least one sparse/unallocated OS hole (Linux
    /// `memfd`).
    #[inline]
    #[must_use]
    pub fn backing_range_has_hole(&self, backing_pa: u64, size: usize) -> bool {
        self.cpu_memory.backing_range_has_hole(backing_pa, size)
    }

    /// Reads a `Copy` struct from physical memory without triggering read
    /// tracking or allocating a temporary `Vec<u8>`.
    ///
    /// Used by descriptor pools (`Pool::get_descriptor`), whose memory is
    /// already write-tracked by `MultiRegionHandle` (mirrors Ryubing C#
    /// `Pool.GetDescriptorRef` calling `PhysicalMemory.GetSpan(..., tracked: false)`).
    pub fn read_struct_untracked<T: Copy>(&self, address: u64) -> T {
        let mut result = MaybeUninit::<T>::uninit();
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(
                result.as_mut_ptr().cast::<u8>(),
                std::mem::size_of::<T>(),
            )
        };
        self.cpu_memory.read(address, bytes);
        // SAFETY: `cpu_memory.read` initializes every byte of `bytes`
        // (zero-filling any unmapped pages), and `T` is a POD `Copy` struct.
        unsafe { result.assume_init() }
    }

    /// Reads a `Copy` struct from physical memory at the given address.
    ///
    /// # Safety
    /// `T` must be `#[repr(C)]` and the byte pattern at `address` must be valid
    /// for `T`. This is always safe for plain-old-data descriptor structs.
    pub fn read_struct<T: Copy>(&self, address: u64) -> T {
        let bytes = self
            .cpu_memory
            .get_span(address, std::mem::size_of::<T>(), true);
        assert!(bytes.len() >= std::mem::size_of::<T>());
        // SAFETY: `bytes` has at least `size_of::<T>()` initialized bytes and
        // `read_unaligned` handles arbitrary byte-buffer alignment safely.
        unsafe { std::ptr::read_unaligned(bytes.as_ptr().cast::<T>()) }
    }

    /// Gets a span of data from physical memory.
    pub fn get_span(&self, address: u64, size: usize, tracked: bool) -> Vec<u8> {
        self.cpu_memory.get_span(address, size, tracked)
    }

    /// Gets a span of data from a multi-range region.
    pub fn get_span_multi(&self, range: &MultiRange, tracked: bool) -> Vec<u8> {
        if range.count() == 1 {
            let sub = range.get_sub_range(0);
            if sub.address() != PTE_UNMAPPED {
                return self
                    .cpu_memory
                    .get_span(sub.address(), sub.size() as usize, tracked);
            }
        }

        let mut data = vec![0u8; range.total_size() as usize];
        let mut offset = 0usize;

        for i in 0..range.count() {
            let sub = range.get_sub_range(i);
            let size = sub.size() as usize;
            if sub.address() != PTE_UNMAPPED {
                let span = self.cpu_memory.get_span(sub.address(), size, tracked);
                data[offset..offset + size].copy_from_slice(&span);
            }
            offset += size;
        }

        data
    }

    /// Returns `true` iff every mapped byte covered by `range` is `0`, using a
    /// stack-resident 64 KiB scratch buffer (zero heap allocation, `< 1 us`
    /// early-exit on non-zero memory). Unmapped sub-ranges (`PTE_UNMAPPED`) are
    /// treated as zero, matching [`Self::get_span_multi`].
    #[must_use]
    pub fn is_range_all_zero_multi(&self, range: &MultiRange) -> bool {
        #[inline]
        fn slice_is_zero(bytes: &[u8]) -> bool {
            let mut chunks = bytes.chunks_exact(64);
            for chunk in chunks.by_ref() {
                let w0 = u64::from_ne_bytes([
                    chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
                ]);
                let w1 = u64::from_ne_bytes([
                    chunk[8], chunk[9], chunk[10], chunk[11], chunk[12], chunk[13], chunk[14],
                    chunk[15],
                ]);
                let w2 = u64::from_ne_bytes([
                    chunk[16], chunk[17], chunk[18], chunk[19], chunk[20], chunk[21], chunk[22],
                    chunk[23],
                ]);
                let w3 = u64::from_ne_bytes([
                    chunk[24], chunk[25], chunk[26], chunk[27], chunk[28], chunk[29], chunk[30],
                    chunk[31],
                ]);
                let w4 = u64::from_ne_bytes([
                    chunk[32], chunk[33], chunk[34], chunk[35], chunk[36], chunk[37], chunk[38],
                    chunk[39],
                ]);
                let w5 = u64::from_ne_bytes([
                    chunk[40], chunk[41], chunk[42], chunk[43], chunk[44], chunk[45], chunk[46],
                    chunk[47],
                ]);
                let w6 = u64::from_ne_bytes([
                    chunk[48], chunk[49], chunk[50], chunk[51], chunk[52], chunk[53], chunk[54],
                    chunk[55],
                ]);
                let w7 = u64::from_ne_bytes([
                    chunk[56], chunk[57], chunk[58], chunk[59], chunk[60], chunk[61], chunk[62],
                    chunk[63],
                ]);
                if (w0 | w1 | w2 | w3 | w4 | w5 | w6 | w7) != 0 {
                    return false;
                }
            }
            chunks.remainder().iter().all(|&b| b == 0)
        }

        const CHUNK: usize = 16 * 1024;
        let mut buf = [0u8; CHUNK];
        for i in 0..range.count() {
            let sub = range.get_sub_range(i);
            if sub.address() == PTE_UNMAPPED {
                continue;
            }
            let base = sub.address();
            let size = sub.size() as usize;
            if let Some(zero) = self.cpu_memory.is_range_zero(base, size) {
                if !zero {
                    return false;
                }
                continue;
            }
            let mut rem = size;
            let mut off = 0usize;
            while rem > 0 {
                let n = rem.min(CHUNK);
                self.cpu_memory.read(base + off as u64, &mut buf[..n]);
                if !slice_is_zero(&buf[..n]) {
                    return false;
                }
                off += n;
                rem -= n;
            }
        }
        true
    }

    /// Reads a value of type `T` from physical memory.
    ///
    /// # Safety
    ///
    /// The caller must ensure the memory contains a valid `T`.
    pub unsafe fn read_val<T: Copy>(&self, address: u64) -> T {
        let size = size_of::<T>();
        let mut result = MaybeUninit::<T>::uninit();
        let bytes =
            unsafe { std::slice::from_raw_parts_mut(result.as_mut_ptr().cast::<u8>(), size) };
        self.cpu_memory.read(address, bytes);
        unsafe { result.assume_init() }
    }

    /// Reads a value of type `T` from physical memory with read tracking.
    ///
    /// # Safety
    ///
    /// The caller must ensure the memory contains a valid `T`.
    pub unsafe fn read_tracked_val<T: Copy>(&self, address: u64) -> T {
        let size = size_of::<T>();
        // Signal read tracking, then read bytes.
        self.cpu_memory
            .signal_memory_tracking(address, size as u64, false, false, None);
        unsafe { self.read_val(address) }
    }

    // -----------------------------------------------------------------------
    // Write operations
    // -----------------------------------------------------------------------

    /// Writes data to physical memory with write tracking.
    pub fn write(&self, address: u64, data: &[u8]) {
        self.cpu_memory.write(address, data);
    }

    /// Writes data to a multi-range region with write tracking.
    pub fn write_multi(&self, range: &MultiRange, data: &[u8]) {
        Self::write_impl(&*self.cpu_memory, range, data, |m, a, d| m.write(a, d));
    }

    /// Writes data to physical memory for a tracked resource.
    ///
    /// Signals precise memory tracking before writing without tracking.
    pub fn write_tracked_resource(&self, address: u64, data: &[u8]) {
        self.cpu_memory
            .signal_memory_tracking(address, data.len() as u64, true, true, None);
        self.cpu_memory.write_untracked(address, data);
    }

    /// Writes data to physical memory for a tracked resource with an exempt kind.
    pub fn write_tracked_resource_with_kind(&self, address: u64, data: &[u8], kind: ResourceKind) {
        self.cpu_memory.signal_memory_tracking(
            address,
            data.len() as u64,
            true,
            true,
            Some(kind as i32),
        );
        self.cpu_memory.write_untracked(address, data);
    }

    /// Notifies Linux BDA page tables if an untracked write touches any
    /// skipped all-hole DRAM slab (1-cycle fast exit when no slabs are skipped).
    #[inline]
    fn notify_linux_bda_untracked_write(&self, address: u64, len: usize) {
        #[cfg(target_os = "linux")]
        {
            if len == 0 || !super::bda_page_table::has_linux_skipped_hole_slabs() {
                return;
            }
            let page_size = PAGE_MASK + 1;
            let mut off = 0usize;
            while off < len {
                let va = address.wrapping_add(off as u64);
                let in_page = (va & PAGE_MASK) as usize;
                let step = (len - off).min((page_size as usize) - in_page);
                if let Some(pa) = self.cpu_memory.translate_to_backing_pa(va) {
                    super::bda_page_table::notify_linux_untracked_backing_write(pa, step);
                }
                off += step;
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (address, len);
        }
    }

    /// Writes data to physical memory without write tracking.
    pub fn write_untracked(&self, address: u64, data: &[u8]) {
        self.cpu_memory.write_untracked(address, data);
        self.notify_linux_bda_untracked_write(address, data.len());
        self.code_writes.note_write(address, data.len());
    }

    /// Resolves the page-aligned unprotected linear host DRAM pointer for
    /// `pa_page`, returning `None` if linear backing is unavailable, unmapped,
    /// unaligned, or out of bounds.
    #[inline]
    pub(crate) fn resolve_report_page_host_ptr(&self, pa_page: u64) -> Option<usize> {
        let (base, backing_size) = self.cpu_memory.backing_host_info()?;
        if base == 0 {
            return None;
        }
        let backing_pa = self.cpu_memory.translate_to_backing_pa(pa_page)?;
        if (backing_pa & PAGE_MASK) != 0 {
            return None;
        }
        let backing_off = usize::try_from(backing_pa).ok()?;
        let page_bytes = (PAGE_MASK as usize) + 1;
        if backing_off.checked_add(page_bytes)? > backing_size {
            return None;
        }
        base.checked_add(backing_off)
    }

    /// Cached lookup/resolution of a 4 KiB report page's direct unprotected
    /// linear host DRAM pointer via the thread-local [`ReportPageCache`].
    ///
    /// When `require_untracked` is `true`, returns `None` if the page is
    /// host-tracked so callers fall back to `write_report_pa` / tracked writes.
    #[inline]
    fn resolve_report_page_host_ptr_cached(
        &self,
        pa_page: u64,
        require_untracked: bool,
    ) -> Option<usize> {
        let remap_gen = self.cpu_memory.cpu_remap_generation();
        if remap_gen == 0 {
            return None;
        }
        let tracked_gen = self.host_tracked_gen.load(Ordering::Acquire);
        if let Some((cached_ptr, is_tracked, _)) =
            REPORT_PAGE_CACHE.with(|cache| cache.lookup(self.id, pa_page, tracked_gen, remap_gen))
        {
            if require_untracked && is_tracked {
                return None;
            }
            return Some(cached_ptr);
        }
        let is_tracked = self.has_host_tracked_page_fast(pa_page);
        if require_untracked && is_tracked {
            return None;
        }
        let host_page_ptr = self.resolve_report_page_host_ptr(pa_page)?;
        if self.cpu_memory.cpu_remap_generation() == remap_gen
            && self.host_tracked_gen.load(Ordering::Acquire) == tracked_gen
        {
            REPORT_PAGE_CACHE.with(|cache| {
                cache.insert(ReportPageCacheEntry {
                    pm_id: self.id,
                    pa_page,
                    tracked_gen,
                    remap_gen,
                    host_page_ptr,
                    is_tracked,
                    notified_bda_hole: false,
                });
            });
            Some(host_page_ptr)
        } else {
            None
        }
    }

    /// Writes single-page report/semaphore data at `pa`, using the thread-local
    /// `ReportPageCache` to write directly into verified untracked host DRAM
    /// (bypassing repeated `has_host_tracked_page` and `write_untracked`
    /// virtual dispatches) while invalidating on `host_tracked_gen` or
    /// `cpu_remap_generation` changes and preserving `code_writes` checks.
    #[inline]
    pub fn write_report_pa(&self, pa: u64, data: &[u8]) {
        let len = data.len();
        if len == 0 {
            return;
        }
        let page_off = (pa & PAGE_MASK) as usize;
        let single_page = page_off + len <= (PAGE_MASK as usize) + 1;
        let tracked_gen = self.host_tracked_gen.load(Ordering::Acquire);
        let remap_gen = if single_page {
            self.cpu_memory.cpu_remap_generation()
        } else {
            0
        };
        if single_page && remap_gen != 0 {
            let pa_page = pa & !PAGE_MASK;
            let cached = REPORT_PAGE_CACHE
                .with(|cache| cache.lookup(self.id, pa_page, tracked_gen, remap_gen));
            if let Some((cached_ptr, is_tracked, notified_bda_hole)) = cached {
                if is_tracked {
                    self.cpu_memory
                        .signal_memory_tracking(pa, len as u64, true, true, None);
                }
                // SAFETY: `cached_ptr` was validated against `(self.id, pa_page,
                // tracked_gen, remap_gen)` as a live, committed 4 KiB host DRAM
                // backing page owned by `self.cpu_memory`, and
                // `page_off + len <= 4096`.
                unsafe { write_report_bytes_direct(cached_ptr + page_off, data) };
                if !notified_bda_hole {
                    self.notify_linux_bda_untracked_write(pa, len);
                }
                if self.code_writes.has_any_in_range(pa, len) {
                    self.code_writes.note_write_locked(pa, len);
                }
                return;
            }
        }
        if self.has_host_tracked_page_fast(pa) {
            self.write_tracked_resource(pa, data);
            self.notify_linux_bda_untracked_write(pa, len);
            if single_page && remap_gen != 0 {
                let pa_page = pa & !PAGE_MASK;
                if let Some(host_page_ptr) = self.resolve_report_page_host_ptr(pa_page) {
                    if self.cpu_memory.cpu_remap_generation() == remap_gen
                        && self.host_tracked_gen.load(Ordering::Acquire) == tracked_gen
                    {
                        REPORT_PAGE_CACHE.with(|cache| {
                            cache.insert(ReportPageCacheEntry {
                                pm_id: self.id,
                                pa_page,
                                tracked_gen,
                                remap_gen,
                                host_page_ptr,
                                is_tracked: true,
                                notified_bda_hole: true,
                            });
                        });
                    }
                }
            }
        } else {
            if single_page && remap_gen != 0 {
                let pa_page = pa & !PAGE_MASK;
                if let Some(host_page_ptr) = self.resolve_report_page_host_ptr(pa_page) {
                    if self.cpu_memory.cpu_remap_generation() == remap_gen
                        && self.host_tracked_gen.load(Ordering::Acquire) == tracked_gen
                    {
                        // SAFETY: `host_page_ptr` is a live, committed,
                        // page-aligned 4 KiB page inside `self.cpu_memory`'s
                        // unprotected linear DRAM backing view, and
                        // `page_off + len <= 4096`.
                        unsafe { write_report_bytes_direct(host_page_ptr + page_off, data) };
                        self.notify_linux_bda_untracked_write(pa, len);
                        REPORT_PAGE_CACHE.with(|cache| {
                            cache.insert(ReportPageCacheEntry {
                                pm_id: self.id,
                                pa_page,
                                tracked_gen,
                                remap_gen,
                                host_page_ptr,
                                is_tracked: false,
                                notified_bda_hole: true,
                            });
                        });
                        if self.code_writes.has_any_in_range(pa, len) {
                            self.code_writes.note_write_locked(pa, len);
                        }
                        return;
                    }
                }
            }
            self.cpu_memory.write_untracked(pa, data);
            self.notify_linux_bda_untracked_write(pa, len);
            if self.code_writes.has_any_in_range(pa, len) {
                self.code_writes.note_write_locked(pa, len);
            }
        }
    }

    /// Writes data to a multi-range region without write tracking.
    pub fn write_untracked_multi(&self, range: &MultiRange, data: &[u8]) {
        Self::write_impl(&*self.cpu_memory, range, data, |m, a, d| {
            m.write_untracked(a, d);
            self.notify_linux_bda_untracked_write(a, d.len());
            self.code_writes.note_write(a, d.len());
        });
    }

    /// Writes data, returning false if unchanged (redundancy check).
    ///
    /// Buffers holding newer GPU data for these bytes do not flush it for the
    /// comparison; they mark the bytes for upload themselves, so `data` replaces
    /// the GPU's version even when guest memory already matches.
    pub fn write_with_redundancy_check(&self, address: u64, data: &[u8]) -> bool {
        let _overwrite = OverwriteScope::enter(address, data.len() as u64);
        self.cpu_memory.write_with_redundancy_check(address, data)
    }

    /// Internal multi-range write using a callback for the write strategy.
    fn write_impl<F>(cpu: &dyn CpuMemoryBackend, range: &MultiRange, data: &[u8], write_fn: F)
    where
        F: Fn(&dyn CpuMemoryBackend, u64, &[u8]),
    {
        if range.count() == 1 {
            let sub = range.get_sub_range(0);
            if sub.address() != PTE_UNMAPPED {
                write_fn(cpu, sub.address(), data);
            }
        } else {
            let mut offset = 0usize;
            for i in 0..range.count() {
                let sub = range.get_sub_range(i);
                let size = sub.size() as usize;
                if sub.address() != PTE_UNMAPPED {
                    write_fn(cpu, sub.address(), &data[offset..offset + size]);
                }
                offset += size;
            }
        }
    }

    // -----------------------------------------------------------------------
    // Fill
    // -----------------------------------------------------------------------

    /// Fills a tracked resource region with a 32-bit value.
    pub fn fill_tracked_resource(&self, address: u64, size: u64, value: u32, kind: ResourceKind) {
        self.cpu_memory
            .signal_memory_tracking(address, size, true, true, Some(kind as i32));

        let mut region = self
            .cpu_memory
            .get_writable_region(address, size as usize, false);
        let data = region.data_mut();
        // Fill as u32 values.
        let chunks = data.chunks_exact_mut(4);
        let bytes = value.to_le_bytes();
        for chunk in chunks {
            chunk.copy_from_slice(&bytes);
        }
    }

    // -----------------------------------------------------------------------
    // Tracking
    // -----------------------------------------------------------------------

    /// Begins tracking a single region.
    pub fn begin_tracking(
        &self,
        address: u64,
        size: u64,
        kind: ResourceKind,
        flags: RegionFlags,
    ) -> RegionHandle {
        let handle = self
            .cpu_memory
            .begin_tracking(address, size, kind as i32, flags);
        self.host_tracked_gen.fetch_add(1, Ordering::AcqRel);
        handle
    }

    /// Begins tracking a multi-range region.
    ///
    /// Returns a list of [`RegionHandle`]s, one per mapped sub-range.
    pub fn begin_tracking_multi(
        &self,
        range: &MultiRange,
        kind: ResourceKind,
    ) -> Vec<RegionHandle> {
        let mut handles = Vec::with_capacity(range.count());
        for i in 0..range.count() {
            let sub = range.get_sub_range(i);
            if sub.address() != PTE_UNMAPPED {
                handles.push(self.cpu_memory.begin_tracking(
                    sub.address(),
                    sub.size(),
                    kind as i32,
                    RegionFlags::NONE,
                ));
            }
        }
        if !handles.is_empty() {
            self.host_tracked_gen.fetch_add(1, Ordering::AcqRel);
        }
        handles
    }

    /// Begins granular tracking with the given granularity.
    pub fn begin_granular_tracking(
        &self,
        address: u64,
        size: u64,
        kind: ResourceKind,
        flags: RegionFlags,
        handles: Option<Vec<RegionHandle>>,
        granularity: u64,
    ) -> MultiRegionHandle {
        let handle = self.cpu_memory.begin_granular_tracking(
            address,
            size,
            handles,
            granularity,
            kind as i32,
            flags,
        );
        self.host_tracked_gen.fetch_add(1, Ordering::AcqRel);
        handle
    }

    /// Begins smart granular tracking.
    pub fn begin_smart_granular_tracking(
        &self,
        address: u64,
        size: u64,
        kind: ResourceKind,
        granularity: u64,
    ) -> SmartMultiRegionHandle {
        let handle =
            self.cpu_memory
                .begin_smart_granular_tracking(address, size, granularity, kind as i32);
        self.host_tracked_gen.fetch_add(1, Ordering::AcqRel);
        handle
    }

    // -----------------------------------------------------------------------
    // Queries
    // -----------------------------------------------------------------------

    /// Checks if a physical address is mapped.
    pub fn is_mapped(&self, address: u64) -> bool {
        self.cpu_memory.is_mapped(address)
    }

    /// Lock-free check for whether any host tracking region overlaps the 4 KiB
    /// page containing `pa`.
    #[inline]
    #[must_use]
    pub fn has_host_tracked_page_fast(&self, pa: u64) -> bool {
        self.cpu_memory.has_host_tracked_page(pa)
    }

    /// Monotonic generation incremented on every guest CPU VA -> DRAM backing
    /// mapping mutation (`0` when the backend does not track CPU VA remaps).
    #[inline]
    #[must_use]
    pub fn cpu_remap_generation(&self) -> u64 {
        self.cpu_memory.cpu_remap_generation()
    }
}

// ---------------------------------------------------------------------------
// PhysicalMemoryOps implementation
// ---------------------------------------------------------------------------

impl super::memory_manager::PhysicalMemoryOps for PhysicalMemory {
    fn read(&self, pa: u64, data: &mut [u8]) {
        self.cpu_memory.read(pa, data);
    }

    fn read_tracked(&self, pa: u64, data: &mut [u8]) {
        // Trigger read tracking via signal, then read bytes.
        self.cpu_memory
            .signal_memory_tracking(pa, data.len() as u64, false, false, None);
        self.cpu_memory.read(pa, data);
    }

    fn get_span(&self, pa: u64, size: usize, tracked: bool) -> Vec<u8> {
        self.cpu_memory.get_span(pa, size, tracked)
    }

    /// GPU engine writes (semaphore releases, counter reports, DMA copies) know
    /// their exact extent, so they are signalled precisely: buffers replace just
    /// those bytes. A plain tracked write would instead flush the whole page
    /// first, stalling the GPU thread on its own queued work whenever the page
    /// also holds GPU-modified data.
    fn write(&self, pa: u64, data: &[u8]) {
        self.write_tracked_resource(pa, data);
    }

    fn write_tracked_resource(&self, pa: u64, data: &[u8]) {
        self.write_tracked_resource(pa, data);
    }

    fn signal_tracked_resource_write(&self, pa: u64, size: u64) -> bool {
        self.cpu_memory
            .signal_memory_tracking(pa, size, true, true, None);
        true
    }

    fn write_untracked(&self, pa: u64, data: &[u8]) {
        self.write_untracked(pa, data);
    }

    fn write_report_pa(&self, pa: u64, data: &[u8]) {
        self.write_report_pa(pa, data);
    }

    fn resolve_report_page_host_ptr(&self, pa_page: u64, require_untracked: bool) -> Option<usize> {
        self.resolve_report_page_host_ptr_cached(pa_page, require_untracked)
    }

    fn finish_direct_report_page_writes(&self, pa_start: u64, len: usize) {
        self.notify_linux_bda_untracked_write(pa_start, len);
        self.code_writes.note_write(pa_start, len);
    }

    fn write_with_redundancy_check(&self, pa: u64, data: &[u8]) -> bool {
        self.write_with_redundancy_check(pa, data)
    }

    fn begin_code_tracking(&self, pa: u64, size: u64) -> Option<RegionHandle> {
        self.code_writes.add(pa, size);
        Some(self.begin_tracking(pa, size, ResourceKind::None, RegionFlags::NONE))
    }

    fn begin_hole_write_tracking(&self, pa: u64, size: u64) -> Option<RegionHandle> {
        Some(self.begin_tracking(pa, size, ResourceKind::None, RegionFlags::NONE))
    }

    fn untracked_write_generation(&self) -> u64 {
        self.code_writes.generation.load(Ordering::Acquire)
    }

    fn is_mapped(&self, pa: u64) -> bool {
        self.cpu_memory.is_mapped(pa)
    }

    fn backing_host_info(&self) -> Option<(usize, usize)> {
        self.cpu_memory.backing_host_info()
    }

    fn translate_to_backing_pa(&self, pa: u64) -> Option<u64> {
        self.cpu_memory.translate_to_backing_pa(pa)
    }

    fn translate_contiguous_backing_run(&self, cva: u64, len: u64) -> Option<(u64, u64)> {
        self.translate_contiguous_backing_run(cva, len)
    }

    fn commit_backing_range(&self, backing_offset: usize, len: usize) -> bool {
        self.cpu_memory.commit_backing_range(backing_offset, len)
    }

    fn release_backing_range(&self, backing_offset: usize, len: usize) -> bool {
        self.cpu_memory.release_backing_range(backing_offset, len)
    }

    fn backing_range_has_data(&self, backing_pa: u64, size: usize) -> bool {
        self.cpu_memory.backing_range_has_data(backing_pa, size)
    }

    fn backing_range_has_hole(&self, backing_pa: u64, size: usize) -> bool {
        self.cpu_memory.backing_range_has_hole(backing_pa, size)
    }

    fn with_backing_words(&self, pa: u64, size: usize, f: &mut dyn FnMut(&[AtomicU64])) -> bool {
        self.with_backing_slice(pa, size, f).is_some()
    }

    fn has_host_tracked_page(&self, pa: u64) -> bool {
        self.has_host_tracked_page_fast(pa)
    }

    fn cpu_remap_generation(&self) -> u64 {
        self.cpu_memory.cpu_remap_generation()
    }
}

// ---------------------------------------------------------------------------
// Test helper (visible to other test modules in this crate)
// ---------------------------------------------------------------------------

#[cfg(test)]
#[doc(hidden)]
pub mod tests_helper {
    use super::*;

    /// Minimal `CpuMemoryBackend` stub for tests that only need a `PhysicalMemory`
    /// instance but don't exercise its memory operations.
    pub struct DummyCpuMemory;

    impl CpuMemoryBackend for DummyCpuMemory {
        fn read(&self, _va: u64, _data: &mut [u8]) {}
        fn write(&self, _va: u64, _data: &[u8]) {}
        fn write_untracked(&self, _va: u64, _data: &[u8]) {}
        fn get_span(&self, _va: u64, size: usize, _tracked: bool) -> Vec<u8> {
            vec![0; size]
        }
        fn get_host_regions(&self, _va: u64, _size: u64) -> Vec<HostMemoryRange> {
            Vec::new()
        }
        fn is_mapped(&self, _va: u64) -> bool {
            false
        }
        fn signal_memory_tracking(
            &self,
            _va: u64,
            _size: u64,
            _write: bool,
            _precise: bool,
            _exempt_id: Option<i32>,
        ) {
        }
        fn get_writable_region(&self, _va: u64, size: usize, _tracked: bool) -> WritableRegion {
            WritableRegion::unmanaged(vec![0; size])
        }
        fn write_with_redundancy_check(&self, _va: u64, _data: &[u8]) -> bool {
            false
        }
        fn begin_tracking(
            &self,
            _address: u64,
            _size: u64,
            _id: i32,
            _flags: RegionFlags,
        ) -> RegionHandle {
            unimplemented!("dummy")
        }
        fn begin_granular_tracking(
            &self,
            _address: u64,
            _size: u64,
            _handles: Option<Vec<RegionHandle>>,
            _granularity: u64,
            _id: i32,
            _flags: RegionFlags,
        ) -> MultiRegionHandle {
            unimplemented!("dummy")
        }
        fn begin_smart_granular_tracking(
            &self,
            _address: u64,
            _size: u64,
            _granularity: u64,
            _id: i32,
        ) -> SmartMultiRegionHandle {
            unimplemented!("dummy")
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use ryujinx_memory::range::MemoryRange;
    use std::sync::Mutex;

    /// Mock CPU memory backend for testing.
    struct MockCpuMemory {
        data: Mutex<Vec<u8>>,
        tracking_signals: Mutex<Vec<(u64, u64, bool, bool)>>,
        tracking: ryujinx_memory::tracking::MemoryTracking,
        /// Linear backing, and the page in it of each guest page.
        backing: Option<(Vec<AtomicU64>, Vec<Option<u64>>)>,
    }

    /// Noop memory for `MemoryTracking` construction.
    struct NoopTrackableMemory;
    impl ryujinx_memory::tracking::TrackableMemory for NoopTrackableMemory {
        fn is_range_mapped(&self, _va: u64, _size: u64) -> bool {
            true
        }
        fn tracking_reprotect(
            &self,
            _va: u64,
            _size: u64,
            _perm: ryujinx_memory::MemoryPermission,
            _guest: bool,
        ) {
        }
    }

    impl MockCpuMemory {
        fn new(size: usize) -> Self {
            let tracking = ryujinx_memory::tracking::MemoryTracking::new(
                Box::new(NoopTrackableMemory),
                4096,
                false,
            );
            tracking.map(0, size as u64);
            Self {
                data: Mutex::new(vec![0u8; size]),
                tracking_signals: Mutex::new(Vec::new()),
                tracking,
                backing: None,
            }
        }
    }

    impl CpuMemoryBackend for MockCpuMemory {
        fn read(&self, va: u64, data: &mut [u8]) {
            let mem = self.data.lock().unwrap();
            let s = va as usize;
            data.copy_from_slice(&mem[s..s + data.len()]);
        }
        fn write(&self, va: u64, data: &[u8]) {
            {
                let mut mem = self.data.lock().unwrap();
                let s = va as usize;
                mem[s..s + data.len()].copy_from_slice(data);
            }
            let _ =
                self.tracking
                    .virtual_memory_event(va, data.len() as u64, true, false, None, false);
        }
        fn write_untracked(&self, va: u64, data: &[u8]) {
            let mut mem = self.data.lock().unwrap();
            let s = va as usize;
            mem[s..s + data.len()].copy_from_slice(data);
        }
        fn get_span(&self, va: u64, size: usize, _tracked: bool) -> Vec<u8> {
            let mem = self.data.lock().unwrap();
            let s = va as usize;
            mem[s..s + size].to_vec()
        }
        fn get_host_regions(&self, _va: u64, _size: u64) -> Vec<HostMemoryRange> {
            Vec::new()
        }
        fn is_mapped(&self, va: u64) -> bool {
            (va as usize) < self.data.lock().unwrap().len()
        }
        fn signal_memory_tracking(
            &self,
            va: u64,
            size: u64,
            write: bool,
            precise: bool,
            exempt_id: Option<i32>,
        ) {
            self.tracking_signals
                .lock()
                .unwrap()
                .push((va, size, write, precise));
            if write {
                let _ = self
                    .tracking
                    .virtual_memory_event(va, size, true, precise, exempt_id, false);
            }
        }
        fn get_writable_region(&self, _va: u64, _size: usize, _tracked: bool) -> WritableRegion {
            unimplemented!("mock")
        }
        fn write_with_redundancy_check(&self, va: u64, data: &[u8]) -> bool {
            let mut mem = self.data.lock().unwrap();
            let s = va as usize;
            if mem[s..s + data.len()] == *data {
                return false;
            }
            mem[s..s + data.len()].copy_from_slice(data);
            true
        }
        fn begin_tracking(
            &self,
            address: u64,
            size: u64,
            id: i32,
            flags: RegionFlags,
        ) -> RegionHandle {
            self.tracking.begin_tracking(address, size, id, flags)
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
            self.tracking
                .begin_granular_tracking(address, size, handles, granularity, id, flags)
        }
        fn begin_smart_granular_tracking(
            &self,
            address: u64,
            size: u64,
            granularity: u64,
            id: i32,
        ) -> SmartMultiRegionHandle {
            self.tracking
                .begin_smart_granular_tracking(address, size, granularity, id)
        }
        fn backing_host_info(&self) -> Option<(usize, usize)> {
            let (words, _) = self.backing.as_ref()?;
            Some((words.as_ptr() as usize, words.len() * 8))
        }
        fn translate_to_backing_pa(&self, va: u64) -> Option<u64> {
            let (_, pages) = self.backing.as_ref()?;
            let page = (*pages.get((va >> 12) as usize)?)?;
            Some((page << 12) | (va & PAGE_MASK))
        }
    }

    fn make_pm(size: usize) -> PhysicalMemory {
        PhysicalMemory::new(Box::new(MockCpuMemory::new(size)))
    }

    /// Public helper for cross-module tests that need a `PhysicalMemory` with
    /// working tracking. Uses a simple byte-array backend.
    pub fn make_test_physical_memory(size: usize) -> PhysicalMemory {
        make_pm(size)
    }

    // Helper to access mock tracking signals through downcast.
    // PhysicalMemory is non-generic, so we verify tracking via data side-effects.

    // -- Basic read / write --

    #[test]
    fn write_and_read_span() {
        let pm = make_pm(0x1000);
        pm.write(0x100, &[1, 2, 3, 4]);
        let result = pm.get_span(0x100, 4, false);
        assert_eq!(result, [1, 2, 3, 4]);
    }

    #[test]
    fn write_and_read_val() {
        let pm = make_pm(0x1000);
        pm.write(0x200, &42u32.to_le_bytes());
        let val: u32 = unsafe { pm.read_val(0x200) };
        assert_eq!(val, 42);
    }

    #[test]
    fn read_tracked_val_reads_data() {
        let pm = make_pm(0x1000);
        pm.write(0x300, &0xDEADu16.to_le_bytes());
        let val: u16 = unsafe { pm.read_tracked_val(0x300) };
        assert_eq!(val, 0xDEAD);
    }

    // -- Write modes --

    #[test]
    fn write_untracked() {
        let pm = make_pm(0x1000);
        pm.write_untracked(0x50, &[0xAA, 0xBB]);
        let result = pm.get_span(0x50, 2, false);
        assert_eq!(result, [0xAA, 0xBB]);
    }

    #[test]
    fn write_tracked_resource_writes_data() {
        let pm = make_pm(0x1000);
        pm.write_tracked_resource(0x100, &[1, 2, 3, 4]);

        // Verify data was written.
        let result = pm.get_span(0x100, 4, false);
        assert_eq!(result, [1, 2, 3, 4]);
    }

    #[test]
    fn write_tracked_resource_with_kind_writes_data() {
        let pm = make_pm(0x1000);
        pm.write_tracked_resource_with_kind(0x200, &[5, 6], ResourceKind::Buffer);

        let result = pm.get_span(0x200, 2, false);
        assert_eq!(result, [5, 6]);
    }

    #[test]
    fn write_with_redundancy_check_detects_change() {
        let pm = make_pm(0x1000);
        pm.write(0x400, &[0, 0, 0, 0]);

        // First write changes data.
        assert!(pm.write_with_redundancy_check(0x400, &[1, 2, 3, 4]));
        // Second write with same data does not change.
        assert!(!pm.write_with_redundancy_check(0x400, &[1, 2, 3, 4]));
    }

    #[test]
    fn overwrite_extent_spans_only_the_running_write() {
        assert!(!is_overwriting(0x100, 4));
        let scope = OverwriteScope::enter(0x100, 0x10);
        assert!(is_overwriting(0x100, 0x10));
        assert!(is_overwriting(0x108, 4));
        // Bytes the write does not provide still matter.
        assert!(!is_overwriting(0xFC, 8));
        assert!(!is_overwriting(0x10C, 8));
        drop(scope);
        assert!(!is_overwriting(0x100, 4));
    }

    // -- Multi-range operations --

    #[test]
    fn get_span_multi_single_range() {
        let pm = make_pm(0x1000);
        pm.write(0x100, &[10, 20, 30]);

        let range = MultiRange::single(0x100, 3);
        let result = pm.get_span_multi(&range, false);
        assert_eq!(result, [10, 20, 30]);
    }

    #[test]
    fn get_span_multi_multiple_ranges() {
        let pm = make_pm(0x1000);
        pm.write(0x100, &[1, 2]);
        pm.write(0x200, &[3, 4, 5]);

        let range = MultiRange::new(vec![MemoryRange::new(0x100, 2), MemoryRange::new(0x200, 3)]);
        let result = pm.get_span_multi(&range, false);
        assert_eq!(result, [1, 2, 3, 4, 5]);
    }

    #[test]
    fn write_multi_single_range() {
        let pm = make_pm(0x1000);
        let range = MultiRange::single(0x300, 4);
        pm.write_multi(&range, &[10, 20, 30, 40]);

        let result = pm.get_span(0x300, 4, false);
        assert_eq!(result, [10, 20, 30, 40]);
    }

    #[test]
    fn write_multi_multiple_ranges() {
        let pm = make_pm(0x1000);
        let range = MultiRange::new(vec![MemoryRange::new(0x100, 2), MemoryRange::new(0x200, 3)]);
        pm.write_multi(&range, &[1, 2, 3, 4, 5]);

        assert_eq!(pm.get_span(0x100, 2, false), [1, 2]);
        assert_eq!(pm.get_span(0x200, 3, false), [3, 4, 5]);
    }

    // -- Host pointer --

    #[test]
    fn get_host_pointer_returns_zero_for_no_regions() {
        let pm = make_pm(0x1000);
        let range = MultiRange::single(0x100, 32);
        // Mock returns empty host regions.
        assert_eq!(pm.get_host_pointer(&range), 0);
    }

    // -- Reference counting --

    #[test]
    fn reference_counting() {
        let pm = make_pm(0x1000);
        pm.increment_reference_count();
        assert!(!pm.decrement_reference_count()); // count was 2, now 1
        assert!(pm.decrement_reference_count()); // count was 1, now 0
    }

    // -- Is mapped --

    #[test]
    fn is_mapped_delegates_to_cpu() {
        let pm = make_pm(0x1000);
        assert!(pm.is_mapped(0x100));
        assert!(!pm.is_mapped(0x2000));
    }

    // -- PhysicalMemoryOps implementation --

    #[test]
    fn physical_memory_ops_read() {
        use super::super::memory_manager::PhysicalMemoryOps;

        let pm = make_pm(0x1000);
        pm.write(0x10, &[0xEE, 0xFF]);

        let mut buf = [0u8; 2];
        PhysicalMemoryOps::read(&pm, 0x10, &mut buf);
        assert_eq!(buf, [0xEE, 0xFF]);
    }

    #[test]
    fn physical_memory_ops_write_and_get_span() {
        use super::super::memory_manager::PhysicalMemoryOps;

        let pm = make_pm(0x1000);
        PhysicalMemoryOps::write(&pm, 0x20, &[0x11, 0x22]);

        let result = PhysicalMemoryOps::get_span(&pm, 0x20, 2, false);
        assert_eq!(result, [0x11, 0x22]);
    }

    #[test]
    fn untracked_write_watch_notices_only_watched_ranges() {
        let watch = UntrackedWriteWatch::new();
        let generation = || watch.generation.load(Ordering::Relaxed);
        watch.note_write(0, 0x1_0000);
        assert_eq!(generation(), 0, "nothing is watched yet");

        watch.add(0x3000, 0x100);
        watch.add(0x1000, 0x100);
        watch.add(0x1080, 0x100);
        watch.add(0x1180, 0x80);
        assert_eq!(
            *watch.ranges.read(),
            [(0x1000, 0x1200), (0x3000, 0x3100)],
            "sorted, with overlapping and adjacent ranges merged"
        );

        // Next to and between the ranges (including interior page `0x2000`
        // rejected lock-free by `page_bloom`).
        assert!(!watch.has_any_in_range(0x2000, 16));
        assert!(watch.has_any_in_range(0x1000, 16));
        assert!(watch.has_any_in_range(0x3000, 16));
        watch.note_write(0xFFF, 1);
        watch.note_write(0x1200, 0x1E00);
        watch.note_write(0x3100, 4);
        assert_eq!(generation(), 0);

        watch.note_write(0xFFF, 2);
        watch.note_write(0x11FF, 1);
        watch.note_write(0x2FFF, 0x200);
        watch.note_write(0, 0x1_0000);
        assert_eq!(generation(), 4);
    }

    #[test]
    fn is_range_all_zero_multi_handles_zero_nonzero_and_unmapped() {
        let pm = make_pm(0x30000);
        let range = MultiRange::new(vec![
            MemoryRange::new(0x1000, 0x15000),
            MemoryRange::new(PTE_UNMAPPED, 0x2000),
            MemoryRange::new(0x18000, 0x10013),
        ]);
        assert!(pm.is_range_all_zero_multi(&range));

        // Non-zero byte in tail remainder past 64 KiB boundary must be caught.
        pm.write(0x18000 + 0x10012, &[0x01]);
        assert!(!pm.is_range_all_zero_multi(&range));

        pm.write(0x18000 + 0x10012, &[0x00]);
        assert!(pm.is_range_all_zero_multi(&range));

        // Non-zero byte at very first byte must short-circuit.
        pm.write(0x1000, &[0x80]);
        assert!(!pm.is_range_all_zero_multi(&range));
    }

    #[test]
    fn backing_slices_cover_only_aligned_contiguous_mapped_ranges() {
        // Each word of the backing holds its own index.
        let words = (0..4 * 0x200).map(AtomicU64::new).collect();
        // The last guest page translates to past the end of the backing.
        let pages = vec![Some(2), Some(3), Some(0), None, Some(1), Some(4)];
        let pm = PhysicalMemory::new(Box::new(MockCpuMemory {
            backing: Some((words, pages)),
            ..MockCpuMemory::new(0x6000)
        }));
        let read = |address, size| {
            pm.with_backing_slice(address, size, |words| {
                let load = |word: &AtomicU64| word.load(Ordering::Relaxed);
                (load(&words[0]), load(&words[words.len() - 1]), words.len())
            })
        };

        assert_eq!(read(0, 8), Some((0x400, 0x400, 1)));
        assert_eq!(read(0x4000, 0x1000), Some((0x200, 0x3FF, 0x200)));
        // Two guest pages that are neighbors in the backing as well.
        assert_eq!(read(0xFF8, 0x10), Some((0x5FF, 0x600, 2)));
        assert_eq!(read(0, 0x2000), Some((0x400, 0x7FF, 0x400)));

        // Neighbors only for the guest.
        assert_eq!(read(0x1FF8, 0x10), None);
        assert_eq!(read(0, 0x3000), None);
        // Unmapped from the start, or further on.
        assert_eq!(read(0x3000, 8), None);
        assert_eq!(read(0x2FF8, 0x10), None);
        // Not made of whole, aligned words.
        assert_eq!(read(0, 0), None);
        assert_eq!(read(0, 12), None);
        assert_eq!(read(4, 8), None);
        // Out of range.
        assert_eq!(read(0x5000, 8), None);
        assert_eq!(read(0x6000, 8), None);
        assert_eq!(read(u64::MAX - 7, 8), None);
        assert_eq!(read(u64::MAX - 7, 16), None);

        let calls = std::cell::Cell::new(0);
        let count = |_: &[AtomicU64]| calls.set(calls.get() + 1);
        assert_eq!(make_pm(0x1000).with_backing_slice(0, 8, count), None);
        assert_eq!(calls.get(), 0, "no backing");
    }

    #[test]
    fn write_report_pa_caches_direct_host_backing_and_invalidates_on_tracking_or_remap() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, AtomicUsize};

        struct DirectReportBackend {
            backing: Box<[AtomicU64]>,
            remap_gen: Arc<AtomicU64>,
            tracked_page0: Arc<AtomicBool>,
            has_tracked_calls: Arc<AtomicUsize>,
            write_untracked_calls: Arc<AtomicUsize>,
            signal_calls: Arc<AtomicUsize>,
            tracking: ryujinx_memory::tracking::MemoryTracking,
        }

        impl DirectReportBackend {
            fn read_bytes(&self, offset: usize, len: usize) -> Vec<u8> {
                let mut out = vec![0u8; len];
                for (i, dst) in out.iter_mut().enumerate() {
                    let pos = offset + i;
                    let word = self.backing[pos / 8].load(Ordering::Acquire);
                    *dst = word.to_ne_bytes()[pos % 8];
                }
                out
            }
        }

        impl CpuMemoryBackend for DirectReportBackend {
            fn read(&self, va: u64, data: &mut [u8]) {
                let bytes = self.read_bytes(va as usize, data.len());
                data.copy_from_slice(&bytes);
            }
            fn write(&self, va: u64, data: &[u8]) {
                self.write_untracked(va, data);
            }
            fn write_untracked(&self, va: u64, data: &[u8]) {
                self.write_untracked_calls.fetch_add(1, Ordering::Relaxed);
                let ptr = self.backing.as_ptr() as usize + va as usize;
                // SAFETY: test-only in-bounds write into `self.backing`.
                unsafe { write_report_bytes_direct(ptr, data) };
            }
            fn get_span(&self, va: u64, size: usize, _tracked: bool) -> Vec<u8> {
                self.read_bytes(va as usize, size)
            }
            fn get_host_regions(&self, _va: u64, _size: u64) -> Vec<HostMemoryRange> {
                Vec::new()
            }
            fn is_mapped(&self, va: u64) -> bool {
                (va as usize) < self.backing.len() * 8
            }
            fn signal_memory_tracking(
                &self,
                _va: u64,
                _size: u64,
                _write: bool,
                _precise: bool,
                _exempt_id: Option<i32>,
            ) {
                self.signal_calls.fetch_add(1, Ordering::Relaxed);
            }
            fn get_writable_region(
                &self,
                _va: u64,
                _size: usize,
                _tracked: bool,
            ) -> WritableRegion {
                unimplemented!("test")
            }
            fn write_with_redundancy_check(&self, _va: u64, _data: &[u8]) -> bool {
                false
            }
            fn begin_tracking(
                &self,
                address: u64,
                size: u64,
                id: i32,
                flags: RegionFlags,
            ) -> RegionHandle {
                if address < 0x1000 && address.saturating_add(size) > 0 {
                    self.tracked_page0.store(true, Ordering::Release);
                }
                self.tracking.begin_tracking(address, size, id, flags)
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
                self.tracking.begin_granular_tracking(
                    address,
                    size,
                    handles,
                    granularity,
                    id,
                    flags,
                )
            }
            fn begin_smart_granular_tracking(
                &self,
                address: u64,
                size: u64,
                granularity: u64,
                id: i32,
            ) -> SmartMultiRegionHandle {
                self.tracking
                    .begin_smart_granular_tracking(address, size, granularity, id)
            }
            fn backing_host_info(&self) -> Option<(usize, usize)> {
                Some((self.backing.as_ptr() as usize, self.backing.len() * 8))
            }
            fn translate_to_backing_pa(&self, va: u64) -> Option<u64> {
                ((va as usize) < self.backing.len() * 8).then_some(va)
            }
            fn cpu_remap_generation(&self) -> u64 {
                self.remap_gen.load(Ordering::Acquire)
            }
            fn has_host_tracked_page(&self, va: u64) -> bool {
                self.has_tracked_calls.fetch_add(1, Ordering::Relaxed);
                (va >> 12) == 0 && self.tracked_page0.load(Ordering::Acquire)
            }
        }

        let tracking = ryujinx_memory::tracking::MemoryTracking::new(
            Box::new(NoopTrackableMemory),
            4096,
            false,
        );
        tracking.map(0, 0x3000);
        let remap_gen = Arc::new(AtomicU64::new(1));
        let tracked_page0 = Arc::new(AtomicBool::new(false));
        let has_tracked_calls = Arc::new(AtomicUsize::new(0));
        let write_untracked_calls = Arc::new(AtomicUsize::new(0));
        let signal_calls = Arc::new(AtomicUsize::new(0));
        let backend = DirectReportBackend {
            backing: (0..(0x3000 / 8))
                .map(|_| AtomicU64::new(0))
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            remap_gen: Arc::clone(&remap_gen),
            tracked_page0: Arc::clone(&tracked_page0),
            has_tracked_calls: Arc::clone(&has_tracked_calls),
            write_untracked_calls: Arc::clone(&write_untracked_calls),
            signal_calls: Arc::clone(&signal_calls),
            tracking,
        };
        let pm = PhysicalMemory::new(Box::new(backend));

        // First write on page 0 misses TLS cache, verifies untracked once, caches
        // host page pointer, and writes directly without `cpu_memory.write_untracked`.
        let payload16: [u8; 16] = [
            0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE,
            0xF0, 0x0F,
        ];
        pm.write_report_pa(0x100, &payload16);
        assert_eq!(pm.get_span(0x100, 16, false), payload16);
        assert_eq!(has_tracked_calls.load(Ordering::Relaxed), 1);
        assert_eq!(write_untracked_calls.load(Ordering::Relaxed), 0);

        // Repeat writes (4B, 8B, 16B, and unaligned 5B) hit `ReportPageCache`
        // with ZERO `has_host_tracked_page` and ZERO `write_untracked` calls.
        pm.write_report_pa(0x120, &0xDEAD_BEEFu32.to_le_bytes());
        pm.write_report_pa(0x128, &0x0123_4567_89AB_CDEFu64.to_le_bytes());
        pm.write_report_pa(0x131, &[1, 2, 3, 4, 5]);
        assert_eq!(pm.get_span(0x120, 4, false), 0xDEAD_BEEFu32.to_le_bytes());
        assert_eq!(
            pm.get_span(0x128, 8, false),
            0x0123_4567_89AB_CDEFu64.to_le_bytes()
        );
        assert_eq!(pm.get_span(0x131, 5, false), [1, 2, 3, 4, 5]);
        assert_eq!(has_tracked_calls.load(Ordering::Relaxed), 1);
        assert_eq!(write_untracked_calls.load(Ordering::Relaxed), 0);

        // Bumping `cpu_remap_generation` invalidates the TLS entry and re-validates.
        remap_gen.fetch_add(1, Ordering::AcqRel);
        pm.write_report_pa(0x140, &0xCAFE_BABEu32.to_le_bytes());
        assert_eq!(pm.get_span(0x140, 4, false), 0xCAFE_BABEu32.to_le_bytes());
        assert_eq!(has_tracked_calls.load(Ordering::Relaxed), 2);
        assert_eq!(write_untracked_calls.load(Ordering::Relaxed), 0);

        // Registering host tracking on page 0 bumps `host_tracked_gen` and forces
        // subsequent writes to route through `write_tracked_resource` (signaling tracking).
        let _handle = pm.begin_tracking(0, 0x1000, ResourceKind::Buffer, RegionFlags::NONE);
        pm.write_report_pa(0x150, &0x55AA_1234u32.to_le_bytes());
        assert_eq!(pm.get_span(0x150, 4, false), 0x55AA_1234u32.to_le_bytes());
        assert_eq!(has_tracked_calls.load(Ordering::Relaxed), 3);
        assert_eq!(signal_calls.load(Ordering::Relaxed), 1);
        assert_eq!(write_untracked_calls.load(Ordering::Relaxed), 1);

        // Subsequent writes to the same tracked page hit the cached tracked
        // direct-host-DRAM fast path: still signal tracking soundly, while
        // avoiding repeat `has_host_tracked_page` and `write_untracked` calls.
        pm.write_report_pa(0x160, &payload16);
        assert_eq!(pm.get_span(0x160, 16, false), payload16);
        assert_eq!(has_tracked_calls.load(Ordering::Relaxed), 3);
        assert_eq!(signal_calls.load(Ordering::Relaxed), 2);
        assert_eq!(write_untracked_calls.load(Ordering::Relaxed), 1);

        // Cross-page write bypasses the single-page TLS cache and writes via fallback.
        pm.write_report_pa(0x1FFC, &[0xA1, 0xB2, 0xC3, 0xD4, 0xE5, 0xF6, 0x07, 0x18]);
        assert_eq!(
            pm.get_span(0x1FFC, 8, false),
            [0xA1, 0xB2, 0xC3, 0xD4, 0xE5, 0xF6, 0x07, 0x18]
        );
    }

    #[test]
    fn translate_contiguous_backing_run_splits_discontinuities_and_respects_bounds() {
        use super::super::memory_manager::PhysicalMemoryOps;

        // Pages 0..2 are contiguous at backing pages 2..4, page 2 jumps to backing 0,
        // page 3 is unmapped, page 4 is backing 1, page 5 is out-of-bounds backing 4.
        let words = (0..4 * 0x200).map(AtomicU64::new).collect();
        let pages = vec![Some(2), Some(3), Some(0), None, Some(1), Some(4)];
        let pm = PhysicalMemory::new(Box::new(MockCpuMemory {
            backing: Some((words, pages)),
            ..MockCpuMemory::new(0x6000)
        }));

        assert_eq!(
            PhysicalMemoryOps::translate_contiguous_backing_run(&pm, 0x0, 0x5000),
            Some((0x2000, 0x2000))
        );
        assert_eq!(
            PhysicalMemoryOps::translate_contiguous_backing_run(&pm, 0x2000, 0x3000),
            Some((0x0, 0x1000))
        );
        assert_eq!(
            PhysicalMemoryOps::translate_contiguous_backing_run(&pm, 0x3000, 0x2000),
            None
        );
        assert_eq!(
            PhysicalMemoryOps::translate_contiguous_backing_run(&pm, 0x4000, 0x2000),
            Some((0x1000, 0x1000))
        );
        assert_eq!(
            PhysicalMemoryOps::translate_contiguous_backing_run(&pm, 0x5000, 0x1000),
            None
        );
    }
}
