// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! GPU virtual memory manager -- 2-level page table for GPU VA -> CPU PA.
//!
//! Corresponds to C# `Ryujinx.Graphics.Gpu.Memory.MemoryManager`.
//!
//! The GPU has its own 40-bit virtual address space. This module translates
//! GPU virtual addresses to CPU physical addresses using a two-level page
//! table (14 + 14 + 12 = 40 bits).
//!
//! Page table entries pack the physical address in the lower 56 bits and
//! the [`PteKind`] in the upper 8 bits representing the memory kind.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Weak};

use ryujinx_memory::range::{AddressRange, MemoryRange, MultiRange};
use ryujinx_memory::tracking::RegionHandle;

use super::counter_cache::{COUNTER_KIND_OTHER, CounterWritebackMeta, ResolvedCounterWrite};
use super::pte_kind::PteKind;
use super::unmap_event_args::UnmapEventArgs;

// ---------------------------------------------------------------------------
// Page-table geometry
// ---------------------------------------------------------------------------

/// Number of bits for the level-0 index (top level).
const PT_LVL0_BITS: u32 = 14;
/// Number of bits for the level-1 index (bottom level).
const PT_LVL1_BITS: u32 = 14;
/// Number of bits for the page offset.
pub const PT_PAGE_BITS: u32 = 12;

/// Number of entries in a level-0 table.
const PT_LVL0_SIZE: usize = 1 << PT_LVL0_BITS;
/// Number of entries in a level-1 table.
const PT_LVL1_SIZE: usize = 1 << PT_LVL1_BITS;
/// Page size in bytes (4 KiB).
pub const PAGE_SIZE: u64 = 1 << PT_PAGE_BITS;

/// Mask for the level-0 index.
const PT_LVL0_MASK: u64 = (PT_LVL0_SIZE as u64) - 1;
/// Mask for the level-1 index.
const PT_LVL1_MASK: u64 = (PT_LVL1_SIZE as u64) - 1;
/// Mask for the page offset.
pub const PAGE_MASK: u64 = PAGE_SIZE - 1;

/// Starting bit position of the level-0 index in a VA.
const PT_LVL0_BIT: u32 = PT_PAGE_BITS + PT_LVL1_BITS;
/// Starting bit position of the level-1 index in a VA.
const PT_LVL1_BIT: u32 = PT_PAGE_BITS;
/// Total address space bits (40).
const ADDRESS_SPACE_BITS: u32 = PT_PAGE_BITS + PT_LVL1_BITS + PT_LVL0_BITS;
/// Bytes covered by a level-0 slot, i.e. by one level-1 table (64 MiB).
const L0_SPAN: u64 = 1 << PT_LVL0_BIT;

/// Sentinel value for unmapped page table entries.
pub const PTE_UNMAPPED: u64 = u64::MAX;

// ---------------------------------------------------------------------------
// Physical memory operations trait
// ---------------------------------------------------------------------------

/// Operations that [`MemoryManager`] needs from the underlying physical memory.
///
/// This trait is object-safe (no generic methods) so it can be used as
/// `dyn PhysicalMemoryOps`. Corresponds to the subset of C#
/// `PhysicalMemory` methods used by `MemoryManager`.
pub trait PhysicalMemoryOps: Send + Sync {
    /// Read bytes from physical memory into `data`.
    fn read(&self, pa: u64, data: &mut [u8]);

    /// Read bytes from physical memory with read tracking.
    fn read_tracked(&self, pa: u64, data: &mut [u8]);

    /// Get a span of bytes from physical memory.
    fn get_span(&self, pa: u64, size: usize, tracked: bool) -> Vec<u8>;

    /// Write data to physical memory with write tracking.
    fn write(&self, pa: u64, data: &[u8]);

    /// Write data to physical memory destined for a tracked resource.
    fn write_tracked_resource(&self, pa: u64, data: &[u8]);

    /// Signal precise tracked-resource write tracking for `[pa, pa + size)`
    /// without writing bytes.
    ///
    /// Returns `true` if handled (allowing callers to coalesce tracking across
    /// multiple writes on the same 4 KiB page before writing individual slots
    /// via [`Self::write_untracked`]); defaults to `false` so minimal test
    /// backends route through [`Self::write_tracked_resource`].
    fn signal_tracked_resource_write(&self, _pa: u64, _size: u64) -> bool {
        false
    }

    /// Write data to physical memory without write tracking.
    fn write_untracked(&self, pa: u64, data: &[u8]);

    /// Write single-page report/semaphore data at `pa` in a single virtual
    /// call, routing through [`Self::write_tracked_resource`] when the page
    /// carries a host-tracked GPU resource and [`Self::write_untracked`]
    /// otherwise.
    fn write_report_pa(&self, pa: u64, data: &[u8]) {
        if self.has_host_tracked_page(pa) {
            self.write_tracked_resource(pa, data);
        } else {
            self.write_untracked(pa, data);
        }
    }

    /// Write data, returning `true` if the data actually changed.
    fn write_with_redundancy_check(&self, pa: u64, data: &[u8]) -> bool;

    /// Check if a physical address is mapped.
    fn is_mapped(&self, pa: u64) -> bool;

    /// Returns `true` when the 4 KiB page containing `pa` has any host-tracked
    /// GPU resource (buffer or texture).
    ///
    /// Defaults conservatively to `true` so backends without a lock-free host
    /// region bitmap always route through [`Self::write_tracked_resource`].
    #[must_use]
    fn has_host_tracked_page(&self, _pa: u64) -> bool {
        true
    }

    /// Optional unprotected linear DRAM host backing `(ptr, size)` for zero-copy
    /// `VK_EXT_external_memory_host` GPU BDA import.
    fn backing_host_info(&self) -> Option<(usize, usize)> {
        None
    }

    /// Optional lock-free translation of guest CPU VA (`pa`) -> linear DRAM backing offset.
    fn translate_to_backing_pa(&self, _pa: u64) -> Option<u64> {
        None
    }

    /// Optional translation of `[cva, cva + len)` to a contiguous linear DRAM
    /// backing run `(dram_pa, contig_bytes)` where `1 <= contig_bytes <= len`
    /// and every page in `[cva, cva + contig_bytes)` maps linearly to
    /// `[dram_pa, dram_pa + contig_bytes)`.
    ///
    /// Defaults to `None` so mock backends without contiguous-run support fall
    /// back cleanly to per-page [`Self::translate_to_backing_pa`].
    fn translate_contiguous_backing_run(&self, _cva: u64, _len: u64) -> Option<(u64, u64)> {
        None
    }

    /// Ensures a linear DRAM backing slice is OS-committed for external GPU import.
    fn commit_backing_range(&self, _backing_offset: usize, _len: usize) -> bool {
        false
    }

    /// Returns `true` when `[backing_pa, backing_pa + size)` in the linear
    /// DRAM backing contains at least one allocated data byte (`false` when
    /// the entire range is untouched Linux `memfd` sparse holes).
    fn backing_range_has_data(&self, _backing_pa: u64, _size: usize) -> bool {
        true
    }

    /// Returns `true` when `[backing_pa, backing_pa + size)` in the linear
    /// DRAM backing contains at least one sparse/unallocated OS hole (Linux
    /// `memfd`).
    fn backing_range_has_hole(&self, _backing_pa: u64, _size: usize) -> bool {
        false
    }

    /// Runs `f` on `size` bytes at `pa` right where the host keeps them, see
    /// [`PhysicalMemory::with_backing_slice`](super::PhysicalMemory::with_backing_slice).
    ///
    /// Returns `false` without calling `f` if that is not possible.
    fn with_backing_words(&self, _pa: u64, _size: usize, _f: &mut dyn FnMut(&[AtomicU64])) -> bool {
        false
    }

    /// Optionally starts tracking writes to guest code in `[pa, pa + size)`.
    ///
    /// Every write then either dirties the returned handle or advances
    /// [`Self::untracked_write_generation`].
    fn begin_code_tracking(&self, _pa: u64, _size: u64) -> Option<RegionHandle> {
        None
    }

    /// Optionally starts write-only tracking on `[pa, pa + size)` for skipped
    /// all-hole Linux BDA slabs without polluting the untracked-code-write
    /// bloom filter.
    fn begin_hole_write_tracking(&self, pa: u64, size: u64) -> Option<RegionHandle> {
        self.begin_code_tracking(pa, size)
    }

    /// Generation of writes to tracked guest code that bypassed its handles.
    fn untracked_write_generation(&self) -> u64 {
        0
    }

    /// Monotonic generation bumped on every CPU address-space remap (`0` when unsupported).
    fn cpu_remap_generation(&self) -> u64 {
        0
    }
}

/// Shared physical memory (e.g. the per-process `Arc<PhysicalMemory>` held by
/// the context registry) is usable as a `MemoryManager` backing.
impl<T: PhysicalMemoryOps + ?Sized> PhysicalMemoryOps for Arc<T> {
    fn read(&self, pa: u64, data: &mut [u8]) {
        (**self).read(pa, data);
    }
    fn read_tracked(&self, pa: u64, data: &mut [u8]) {
        (**self).read_tracked(pa, data);
    }
    fn get_span(&self, pa: u64, size: usize, tracked: bool) -> Vec<u8> {
        (**self).get_span(pa, size, tracked)
    }
    fn write(&self, pa: u64, data: &[u8]) {
        (**self).write(pa, data);
    }
    fn write_tracked_resource(&self, pa: u64, data: &[u8]) {
        (**self).write_tracked_resource(pa, data);
    }
    fn signal_tracked_resource_write(&self, pa: u64, size: u64) -> bool {
        (**self).signal_tracked_resource_write(pa, size)
    }
    fn write_untracked(&self, pa: u64, data: &[u8]) {
        (**self).write_untracked(pa, data);
    }
    fn write_report_pa(&self, pa: u64, data: &[u8]) {
        (**self).write_report_pa(pa, data);
    }
    fn write_with_redundancy_check(&self, pa: u64, data: &[u8]) -> bool {
        (**self).write_with_redundancy_check(pa, data)
    }
    fn is_mapped(&self, pa: u64) -> bool {
        (**self).is_mapped(pa)
    }
    fn has_host_tracked_page(&self, pa: u64) -> bool {
        (**self).has_host_tracked_page(pa)
    }
    fn backing_host_info(&self) -> Option<(usize, usize)> {
        (**self).backing_host_info()
    }
    fn translate_to_backing_pa(&self, pa: u64) -> Option<u64> {
        (**self).translate_to_backing_pa(pa)
    }
    fn translate_contiguous_backing_run(&self, cva: u64, len: u64) -> Option<(u64, u64)> {
        (**self).translate_contiguous_backing_run(cva, len)
    }
    fn commit_backing_range(&self, backing_offset: usize, len: usize) -> bool {
        (**self).commit_backing_range(backing_offset, len)
    }
    fn backing_range_has_data(&self, backing_pa: u64, size: usize) -> bool {
        (**self).backing_range_has_data(backing_pa, size)
    }
    fn backing_range_has_hole(&self, backing_pa: u64, size: usize) -> bool {
        (**self).backing_range_has_hole(backing_pa, size)
    }
    fn with_backing_words(&self, pa: u64, size: usize, f: &mut dyn FnMut(&[AtomicU64])) -> bool {
        (**self).with_backing_words(pa, size, f)
    }
    fn begin_code_tracking(&self, pa: u64, size: u64) -> Option<RegionHandle> {
        (**self).begin_code_tracking(pa, size)
    }
    fn begin_hole_write_tracking(&self, pa: u64, size: u64) -> Option<RegionHandle> {
        (**self).begin_hole_write_tracking(pa, size)
    }
    fn untracked_write_generation(&self) -> u64 {
        (**self).untracked_write_generation()
    }
    fn cpu_remap_generation(&self) -> u64 {
        (**self).cpu_remap_generation()
    }
}

// ---------------------------------------------------------------------------
// Unmap event handler type
// ---------------------------------------------------------------------------

/// Callback invoked when GPU virtual memory is unmapped.
pub type UnmapHandler = Box<dyn Fn(&mut UnmapEventArgs) + Send + Sync>;

/// Callback invoked during GPU virtual memory `map`/`unmap` with the previously
/// mapped physical regions collected in the same single PTE pass (`None` when
/// every page in the range was already unmapped).
pub(crate) type UnmapRegionHandler =
    Box<dyn Fn(&mut UnmapEventArgs, Option<MultiRange>) + Send + Sync>;

/// Single-pass builder coalescing physical ranges encountered while scanning or
/// clearing GPU PTEs.
struct PhysicalRegionBuilder {
    region_start: u64,
    region_size: u64,
    regions: Vec<MemoryRange>,
    any_mapped: bool,
}

impl PhysicalRegionBuilder {
    #[inline]
    const fn new() -> Self {
        Self {
            region_start: PTE_UNMAPPED,
            region_size: 0,
            regions: Vec::new(),
            any_mapped: false,
        }
    }

    #[inline]
    fn push(&mut self, curr_pa: u64, step: u64) {
        if step == 0 {
            return;
        }
        if curr_pa != PTE_UNMAPPED {
            self.any_mapped = true;
        }
        if self.region_size == 0 {
            self.region_start = curr_pa;
            self.region_size = step;
        } else {
            let contiguous = (self.region_start == PTE_UNMAPPED && curr_pa == PTE_UNMAPPED)
                || (self.region_start != PTE_UNMAPPED
                    && curr_pa != PTE_UNMAPPED
                    && self.region_start.checked_add(self.region_size) == Some(curr_pa));
            if contiguous {
                self.region_size += step;
            } else {
                self.regions
                    .push(MemoryRange::new(self.region_start, self.region_size));
                self.region_start = curr_pa;
                self.region_size = step;
            }
        }
    }

    #[inline]
    fn push_pte(&mut self, pte: u64, page_off: u64, step: u64) {
        let curr_pa = if pte == PTE_UNMAPPED {
            PTE_UNMAPPED
        } else {
            unpack_pa_from_pte(pte) + page_off
        };
        self.push(curr_pa, step);
    }

    #[inline]
    fn finish_if_mapped(mut self) -> Option<MultiRange> {
        if !self.any_mapped {
            return None;
        }
        if self.regions.is_empty() {
            return Some(MultiRange::single(self.region_start, self.region_size));
        }
        self.regions
            .push(MemoryRange::new(self.region_start, self.region_size));
        Some(MultiRange::new(self.regions))
    }
}

// ---------------------------------------------------------------------------
// MemoryManager
// ---------------------------------------------------------------------------

/// Source of [`MemoryManager::id`]s (`0` is never handed out).
static NEXT_MM_ID: AtomicU64 = AtomicU64::new(1);

/// GPU memory manager with a 2-level page table.
///
/// Translates 40-bit GPU virtual addresses to CPU physical addresses.
/// Implements the `WritableBlock` trait from `ryujinx-memory` for GPU VA
/// write access.
pub struct MemoryManager {
    /// Process-unique identity of this address space.
    id: u64,
    /// Tells whether this address space still exists, see [`Self::liveness`].
    alive: Arc<()>,
    /// Physical memory backing.
    physical: Box<dyn PhysicalMemoryOps>,
    /// Two-level page table. Level-0 is fixed at construction; level-1 tables
    /// are created once on demand and their entries are atomics, so
    /// translation is lock-free while `map`/`unmap` run concurrently -- the
    /// C# model exactly (`Volatile.Read/Write` on `_pageTable` entries, HLE
    /// `MapBufferEx` mapping while the GPU thread translates).
    page_table: Vec<std::sync::OnceLock<Box<[AtomicU64]>>>,
    /// Serializes `map`/`unmap` against each other (C# `lock (_pageTable)`).
    /// Translation does NOT take this lock.
    map_lock: parking_lot::Mutex<()>,
    /// Event handlers for memory unmap notifications.
    unmap_handlers: parking_lot::Mutex<Vec<UnmapHandler>>,
    /// Single-pass region-collecting unmap handlers notified with the previous
    /// mapped physical regions gathered in the same PTE loop.
    unmap_region_handlers: parking_lot::Mutex<Vec<UnmapRegionHandler>>,
    /// Lock-free fast flag indicating `unmap_region_handlers` is non-empty.
    has_unmap_region_handlers: std::sync::atomic::AtomicBool,
    /// Counter events and unified pending writebacks cache, keyed by GPU VA.
    counter_cache: super::counter_cache::CounterCache,
    /// Monotonic counter incremented on every GPU page-table `map`/`unmap` so
    /// descriptor pools can detect sparse texture tile remaps in O(1).
    remap_generation: AtomicU64,
    /// Per-L0-slot (64 MiB GPU VA region) monotonic generation bumped on
    /// `map`/`unmap` so [`super::bda_page_table::BdaPageTable`] only rebuilds
    /// the L2 table(s) whose mappings actually changed.
    l0_generations: Box<[AtomicU64]>,
    /// 64 KiB NVN memory-pool base keys (`pa >> 16`) written by GPU report
    /// semaphores / counter writebacks (used by `sync_mme_dma_read` to skip
    /// false full-queue `wait_sync` drains on CPU/GPU-thread report pools).
    report_pools_64k: parking_lot::RwLock<std::collections::HashSet<u64>>,
    /// Lock-free fast-path flag indicating `report_pools_64k` is non-empty.
    has_report_pools: std::sync::atomic::AtomicBool,
}

impl MemoryManager {
    /// Creates a new GPU memory manager backed by the given physical memory.
    #[must_use]
    pub fn new(physical: Box<dyn PhysicalMemoryOps>) -> Self {
        let page_table = (0..PT_LVL0_SIZE)
            .map(|_| std::sync::OnceLock::new())
            .collect();
        let l0_generations: Box<[AtomicU64]> =
            (0..PT_LVL0_SIZE).map(|_| AtomicU64::new(0)).collect();
        Self {
            id: NEXT_MM_ID.fetch_add(1, Ordering::Relaxed),
            alive: Arc::new(()),
            physical,
            page_table,
            map_lock: parking_lot::Mutex::new(()),
            unmap_handlers: parking_lot::Mutex::new(Vec::new()),
            unmap_region_handlers: parking_lot::Mutex::new(Vec::new()),
            has_unmap_region_handlers: std::sync::atomic::AtomicBool::new(false),
            counter_cache: super::counter_cache::CounterCache::new(),
            remap_generation: AtomicU64::new(0),
            l0_generations,
            report_pools_64k: parking_lot::RwLock::new(std::collections::HashSet::new()),
            has_report_pools: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// Process-unique identity of this address space, telling apart the generations and
    /// GPU virtual addresses of different ones.
    #[must_use]
    pub const fn id(&self) -> u64 {
        self.id
    }

    /// Can be upgraded for as long as this address space exists, for those that only know
    /// its [`Self::id`].
    #[must_use]
    pub fn liveness(&self) -> Weak<()> {
        Arc::downgrade(&self.alive)
    }

    /// Records the 64 KiB physical pool containing `gpu_va` as an NVN report /
    /// query semaphore pool so `MME_DMA_READ` does not stall the GPU queue on
    /// unrelated global-BDA epochs when reading conditional-render reports.
    pub fn mark_report_page(&self, gpu_va: u64) {
        let pa = self.translate(gpu_va);
        if pa == super::PTE_UNMAPPED {
            return;
        }
        let key = pa >> 16;
        if self
            .has_report_pools
            .load(std::sync::atomic::Ordering::Acquire)
            && self.report_pools_64k.read().contains(&key)
        {
            return;
        }
        let mut set = self.report_pools_64k.write();
        if set.len() < 2048 && set.insert(key) {
            self.has_report_pools
                .store(true, std::sync::atomic::Ordering::Release);
        }
    }

    /// Returns `true` if physical address `pa` belongs to a known 64 KiB NVN
    /// report-semaphore / counter pool.
    #[inline]
    #[must_use]
    pub fn is_report_page(&self, pa: u64) -> bool {
        if !self
            .has_report_pools
            .load(std::sync::atomic::Ordering::Acquire)
        {
            return false;
        }
        self.report_pools_64k.read().contains(&(pa >> 16))
    }

    /// Monotonic counter bumped on every [`map`](Self::map) and [`unmap`](Self::unmap)
    /// so texture pools can refresh sparsely mapped textures when tiles stream in or out.
    #[must_use]
    pub fn remap_generation(&self) -> u64 {
        self.remap_generation
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Per-L0-slot (64 MiB VA region) generation bumped whenever any page in
    /// `l0` is mapped or unmapped.
    #[inline]
    #[must_use]
    pub fn l0_generation(&self, l0: usize) -> u64 {
        self.l0_generations
            .get(l0)
            .map_or(0, |g| g.load(std::sync::atomic::Ordering::Acquire))
    }

    /// Registers an unmap event handler.
    pub fn add_unmap_handler(&self, handler: UnmapHandler) {
        self.unmap_handlers.lock().push(handler);
    }

    /// Registers an internal unmap handler receiving previously mapped physical
    /// regions gathered during the single PTE clear/remap pass.
    pub(crate) fn add_unmap_regions_handler(&self, handler: UnmapRegionHandler) {
        self.unmap_region_handlers.lock().push(handler);
        self.has_unmap_region_handlers
            .store(true, Ordering::Release);
    }

    /// Returns a reference to the physical memory backing.
    #[must_use]
    pub fn physical(&self) -> &dyn PhysicalMemoryOps {
        &*self.physical
    }

    /// Returns a reference to the counter cache.
    ///
    /// The cache is interior-mutable, so counter reports can update it through
    /// the shared `&MemoryManager` every GPU engine holds.
    #[must_use]
    pub const fn counter_cache(&self) -> &super::counter_cache::CounterCache {
        &self.counter_cache
    }

    /// Returns `true` when at least one pending deferred counter writeback is
    /// queued (lock-free).
    #[inline]
    #[must_use]
    pub fn has_pending_counter_writebacks(&self) -> bool {
        self.counter_cache.has_pending_writebacks()
    }

    /// Registers a live GPU counter in [`Self::counter_cache`] together with
    /// its pre-translated deferred writeback under a single mutex acquisition
    /// and zero extra `Arc::clone`.
    pub fn register_counter_with_writeback(
        &self,
        gpu_va: u64,
        pa: u64,
        remap_gen: u64,
        event: Arc<dyn ryujinx_graphics_gal::CounterEvent>,
        ticks: u64,
        check_ready: bool,
    ) {
        self.register_counter_with_writeback_kind(
            gpu_va,
            pa,
            remap_gen,
            event,
            ticks,
            check_ready,
            COUNTER_KIND_OTHER,
        );
    }

    /// Like [`Self::register_counter_with_writeback`], tagging the entry with
    /// its hardware counter stream index (`0` = `SamplesPassed`, `1` =
    /// `PrimitivesGenerated`, `2` = `TransformFeedbackPrimitivesWritten`, `3`
    /// = other) so single-stream FIFO sweeps can skip tail scanning in `O(1)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn register_counter_with_writeback_kind(
        &self,
        gpu_va: u64,
        pa: u64,
        remap_gen: u64,
        event: Arc<dyn ryujinx_graphics_gal::CounterEvent>,
        ticks: u64,
        check_ready: bool,
        kind_idx: u8,
    ) {
        self.counter_cache.register_with_writeback(
            gpu_va,
            event,
            CounterWritebackMeta {
                ticks,
                pa,
                remap_gen,
                kind_idx,
            },
            check_ready,
        );
    }

    /// Queues a GPU-counter result to be written back to `gpu_va` once the GPU
    /// finishes counting. `ticks` is the GPU timestamp captured at report time.
    ///
    /// Overwriting the same `gpu_va` immediately evicts any superseded pending
    /// writeback for that address. The actual write happens in
    /// [`flush_counter_writebacks`](Self::flush_counter_writebacks) or
    /// [`flush_counter_writeback_at`](Self::flush_counter_writeback_at).
    /// Mirrors C# `SemaphoreUpdater.ReportCounter` registering its `resultHandler`.
    pub fn queue_counter_writeback(
        &self,
        gpu_va: u64,
        event: Arc<dyn ryujinx_graphics_gal::CounterEvent>,
        ticks: u64,
    ) {
        self.register_counter_with_writeback(gpu_va, PTE_UNMAPPED, 0, event, ticks, true);
    }

    /// Like [`Self::queue_counter_writeback`], additionally storing a
    /// pre-translated single-page physical byte address `pa` (`PTE_UNMAPPED` if
    /// unavailable or cross-page) validated against `remap_gen` on flush.
    ///
    /// Callers that already verified `event.poll_result().is_none()` can pass
    /// `check_ready = false` to avoid a redundant poll.
    pub fn queue_counter_writeback_with_pa(
        &self,
        gpu_va: u64,
        pa: u64,
        remap_gen: u64,
        event: Arc<dyn ryujinx_graphics_gal::CounterEvent>,
        ticks: u64,
        check_ready: bool,
    ) {
        self.register_counter_with_writeback(gpu_va, pa, remap_gen, event, ticks, check_ready);
    }

    /// Removes any pending deferred writeback at `gpu_va` (used when an
    /// immediate write supersedes an older queued counter at the same VA).
    pub fn cancel_counter_writeback(&self, gpu_va: u64) {
        self.counter_cache.cancel_writeback(gpu_va);
    }

    /// Writes back every pending GPU-counter result whose query has completed.
    ///
    /// For each queued write-back: a still-invalid counter (its region was
    /// unmapped) is dropped without writing; a completed counter has its
    /// `{counter, timestamp}` pair written to its GPU VA and is removed; a
    /// counter still in flight is left for a later sweep. Mirrors the body of
    /// C# `SemaphoreUpdater.ReportCounter`'s `resultHandler` (which writes
    /// `CounterData` to the GPU VA when the result arrives, unless invalid).
    ///
    /// Call after [`BackendRenderer::update_counters`](ryujinx_graphics_gal::traits::BackendRenderer::update_counters),
    /// which resolves the backend queries the pending results read.
    pub fn flush_counter_writebacks(&self) {
        self.flush_counter_writebacks_with(|_| {});
    }

    /// Flushes a single pending counter writeback at `gpu_va` (if any) in `O(1)`,
    /// invoking `on_write(gpu_va)` when a 16-byte counter record is written.
    ///
    /// Used by CPU-evaluated conditional rendering paths to avoid sweeping
    /// unrelated in-flight counters on every conditional draw.
    pub fn flush_counter_writeback_at<F: FnMut(u64)>(&self, gpu_va: u64, mut on_write: F) {
        if let Some(item) = self.counter_cache.take_resolved_writeback_at(gpu_va) {
            let mut bytes = [0u8; 16];
            bytes[..8].copy_from_slice(&item.result.to_le_bytes());
            bytes[8..].copy_from_slice(&item.ticks.to_le_bytes());
            if item.pa != PTE_UNMAPPED
                && item.remap_gen == self.remap_generation()
                && (item.gpu_va & PAGE_MASK) <= PAGE_SIZE - 16
            {
                self.physical.write(item.pa, &bytes);
            } else {
                self.write(item.gpu_va, &bytes);
            }
            on_write(item.gpu_va);
        }
    }

    /// Flushes resolved counter writebacks into guest memory, invoking
    /// `on_write(gpu_va)` for each 16-byte counter record actually written.
    pub fn flush_counter_writebacks_with<F: FnMut(u64)>(&self, on_write: F) {
        self.flush_counter_writebacks_if_changed_with(u64::MAX, on_write);
    }

    /// Like [`Self::flush_counter_writebacks_with`], but short-circuits in O(1)
    /// (zero mutex locks, zero table scans) when `resolved_gen != u64::MAX` and
    /// matches the generation already swept on the previous flush.
    ///
    /// Callers MUST capture `resolved_gen` BEFORE calling this method so any
    /// counter resolving concurrently during the sweep bumps the backend's
    /// generation past `resolved_gen` and forces the next call to sweep again.
    pub fn flush_counter_writebacks_if_changed_with<F: FnMut(u64)>(
        &self,
        resolved_gen: u64,
        mut on_write: F,
    ) {
        self.flush_counter_writebacks_if_changed_batch(resolved_gen, |written| {
            for &(gpu_va, _) in written {
                on_write(gpu_va);
            }
        });
    }

    /// Batched variant of [`Self::flush_counter_writebacks_if_changed_with`]
    /// reusing thread-local scratch buffers, writing single-page pre-translated
    /// addresses directly without redundant GPU page-table walks, removing
    /// flushed events from [`Self::counter_cache`] inside the single drain
    /// lock, and delivering all written `(gpu_va, resolved_pa)` pairs
    /// (`PTE_UNMAPPED` for cross-page or unmapped entries) to `on_batch` in a
    /// single slice.
    pub fn flush_counter_writebacks_if_changed_batch<F>(&self, resolved_gen: u64, on_batch: F)
    where
        F: FnMut(&[(u64, u64)]),
    {
        self.flush_counter_writebacks_if_changed_batch_timed(
            resolved_gen,
            u64::MAX,
            None,
            on_batch,
        );
    }

    /// Diagnostic-capable inner implementation of
    /// [`Self::flush_counter_writebacks_if_changed_batch`]. When `drain_ns_out`
    /// is `Some`, records the nanoseconds spent inside
    /// `CounterCache::drain_resolved_writebacks` so callers can separate drain
    /// vs write+journal cost.
    pub(crate) fn flush_counter_writebacks_if_changed_batch_timed<F>(
        &self,
        resolved_gen: u64,
        immediate_gen: u64,
        drain_ns_out: Option<&mut u64>,
        mut on_batch: F,
    ) where
        F: FnMut(&[(u64, u64)]),
    {
        if !self.counter_cache.needs_writeback_sweep(resolved_gen) {
            return;
        }
        std::thread_local! {
            static READY_SCRATCH: std::cell::RefCell<Vec<ResolvedCounterWrite>> =
                const { std::cell::RefCell::new(Vec::new()) };
            static WRITTEN_SCRATCH: std::cell::RefCell<Vec<(u64, u64)>> =
                const { std::cell::RefCell::new(Vec::new()) };
            static SINGLE_PAGE_SCRATCH: std::cell::RefCell<Vec<(u64, u32, [u8; 16])>> =
                const { std::cell::RefCell::new(Vec::new()) };
            static UNTRACKED_PAGE_SCRATCH: std::cell::RefCell<Vec<(u64, u32, [u8; 16])>> =
                const { std::cell::RefCell::new(Vec::new()) };
            static RUN_BYTES_SCRATCH: std::cell::RefCell<Vec<u8>> =
                const { std::cell::RefCell::new(Vec::new()) };
        }
        let mut ready = READY_SCRATCH.with(|s| {
            s.try_borrow_mut()
                .map_or_else(|_| Vec::new(), |mut v| std::mem::take(&mut *v))
        });
        let t_drain = drain_ns_out.is_some().then(std::time::Instant::now);
        self.counter_cache
            .drain_resolved_writebacks(resolved_gen, immediate_gen, &mut ready);
        if let (Some(out), Some(t0)) = (drain_ns_out, t_drain) {
            *out = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
        }
        if !ready.is_empty() {
            let cur_remap_gen = self.remap_generation();
            let mut written = WRITTEN_SCRATCH.with(|s| {
                s.try_borrow_mut()
                    .map_or_else(|_| Vec::new(), |mut v| std::mem::take(&mut *v))
            });
            written.reserve(ready.len());
            if ready.len() == 1 {
                let item = &ready[0];
                let mut bytes = [0u8; 16];
                bytes[..8].copy_from_slice(&item.result.to_le_bytes());
                bytes[8..].copy_from_slice(&item.ticks.to_le_bytes());
                let single_page = (item.gpu_va & PAGE_MASK) <= PAGE_SIZE - 16;
                let resolved_pa =
                    if item.pa != PTE_UNMAPPED && item.remap_gen == cur_remap_gen && single_page {
                        self.physical.write_report_pa(item.pa, &bytes);
                        item.pa
                    } else if single_page {
                        let pa = self.translate(item.gpu_va);
                        if pa != PTE_UNMAPPED {
                            self.physical.write_report_pa(pa, &bytes);
                        }
                        pa
                    } else {
                        self.write_tracked_resource(item.gpu_va, &bytes);
                        PTE_UNMAPPED
                    };
                written.push((item.gpu_va, resolved_pa));
            } else {
                let mut single_page_writes = SINGLE_PAGE_SCRATCH.with(|s| {
                    s.try_borrow_mut()
                        .map_or_else(|_| Vec::new(), |mut v| std::mem::take(&mut *v))
                });
                let mut untracked_page_writes = UNTRACKED_PAGE_SCRATCH.with(|s| {
                    s.try_borrow_mut()
                        .map_or_else(|_| Vec::new(), |mut v| std::mem::take(&mut *v))
                });
                let mut last_page_base = u64::MAX;
                let mut last_page_tracked = false;
                for (seq_idx, item) in ready.iter().enumerate() {
                    let seq = u32::try_from(seq_idx).unwrap_or(u32::MAX);
                    // CounterData: { counter: u64, timestamp: u64 } as little-endian
                    // bytes (matches the `#[repr(C)]` struct the Payload path writes).
                    let mut bytes = [0u8; 16];
                    bytes[..8].copy_from_slice(&item.result.to_le_bytes());
                    bytes[8..].copy_from_slice(&item.ticks.to_le_bytes());
                    let single_page = (item.gpu_va & PAGE_MASK) <= PAGE_SIZE - 16;
                    let resolved_pa = if single_page {
                        let pa = if item.pa != PTE_UNMAPPED && item.remap_gen == cur_remap_gen {
                            item.pa
                        } else {
                            self.translate(item.gpu_va)
                        };
                        if pa != PTE_UNMAPPED {
                            let page_base = pa & !PAGE_MASK;
                            let tracked = if page_base == last_page_base {
                                last_page_tracked
                            } else {
                                let t = self.physical.has_host_tracked_page(pa);
                                last_page_base = page_base;
                                last_page_tracked = t;
                                t
                            };
                            if tracked {
                                single_page_writes.push((pa, seq, bytes));
                            } else {
                                untracked_page_writes.push((pa, seq, bytes));
                            }
                        }
                        pa
                    } else {
                        self.write_tracked_resource(item.gpu_va, &bytes);
                        PTE_UNMAPPED
                    };
                    written.push((item.gpu_va, resolved_pa));
                }

                let need_run_bytes =
                    untracked_page_writes.len() > 1 || single_page_writes.len() > 1;
                let mut run_bytes = if need_run_bytes {
                    RUN_BYTES_SCRATCH.with(|s| {
                        s.try_borrow_mut()
                            .map_or_else(|_| Vec::new(), |mut v| std::mem::take(&mut *v))
                    })
                } else {
                    Vec::new()
                };

                // Coalesce contiguous/overlapping untracked counter writebacks
                // within each 4 KiB page into one `write_report_pa` call per
                // contiguous run while preserving exact chronological last-write-wins
                // order for duplicate or partially overlapping PAs and never
                // bridging gaps or crossing pages.
                if untracked_page_writes.len() == 1 {
                    let (pa, _, bytes) = untracked_page_writes[0];
                    self.physical.write_report_pa(pa, &bytes);
                } else if !untracked_page_writes.is_empty() {
                    if !untracked_page_writes.is_sorted_by_key(|&(pa, _, _)| pa) {
                        untracked_page_writes.sort_by_key(|&(pa, _, _)| pa);
                    }
                    let mut idx = 0usize;
                    while idx < untracked_page_writes.len() {
                        let (run_start, _, first_bytes) = untracked_page_writes[idx];
                        let run_page = run_start & !PAGE_MASK;
                        let mut run_end = run_start + 16;
                        let mut end_idx = idx + 1;
                        while end_idx < untracked_page_writes.len() {
                            let next_pa = untracked_page_writes[end_idx].0;
                            if next_pa > run_end || (next_pa & !PAGE_MASK) != run_page {
                                break;
                            }
                            run_end = run_end.max(next_pa + 16);
                            end_idx += 1;
                        }
                        if end_idx == idx + 1 {
                            self.physical.write_report_pa(run_start, &first_bytes);
                        } else if run_end == run_start + 16 {
                            self.physical
                                .write_report_pa(run_start, &untracked_page_writes[end_idx - 1].2);
                        } else {
                            let run = &mut untracked_page_writes[idx..end_idx];
                            if run
                                .windows(2)
                                .any(|w| w[1].0 != w[0].0 && w[1].0 < w[0].0 + 16)
                            {
                                run.sort_unstable_by_key(|&(_, seq, _)| seq);
                            }
                            let total_len = (run_end - run_start) as usize;
                            run_bytes.clear();
                            run_bytes.resize(total_len, 0);
                            for &(pa, _, ref data) in &*run {
                                let off = (pa - run_start) as usize;
                                run_bytes[off..off + 16].copy_from_slice(data);
                            }
                            self.physical.write_report_pa(run_start, &run_bytes);
                        }
                        idx = end_idx;
                    }
                }

                // Group `single_page_writes` by `run_page` (even for 32B/64B-strided
                // slots) so all slots on the same 4 KiB page execute consecutively
                // against the hot `HOST_PRECISE_CACHE` entry and coalesce
                // contiguous/overlapping writes into one `write_tracked_resource`
                // while preserving exact 16-byte hole-punch semantics (never
                // touching or clearing untouched bytes between strided slots).
                if single_page_writes.len() == 1 {
                    let (pa, _, bytes) = single_page_writes[0];
                    self.physical.write_tracked_resource(pa, &bytes);
                } else if !single_page_writes.is_empty() {
                    // Stable sort preserves `ready` order for aliased PAs and
                    // groups all writes sharing a 4 KiB `run_page` together;
                    // partially overlapping PAs replay in chronological `seq` order.
                    if !single_page_writes.is_sorted_by_key(|&(pa, _, _)| pa) {
                        single_page_writes.sort_by_key(|&(pa, _, _)| pa);
                    }
                    let mut page_idx = 0usize;
                    while page_idx < single_page_writes.len() {
                        let run_page = single_page_writes[page_idx].0 & !PAGE_MASK;
                        let mut page_end = page_idx + 1;
                        while page_end < single_page_writes.len()
                            && (single_page_writes[page_end].0 & !PAGE_MASK) == run_page
                        {
                            page_end += 1;
                        }
                        let page_writes = &mut single_page_writes[page_idx..page_end];
                        let page_min_pa = page_writes[0].0;
                        let page_max_end = page_writes[page_writes.len() - 1].0 + 16;
                        if page_writes.len() > 1
                            && self.physical.signal_tracked_resource_write(
                                page_min_pa,
                                page_max_end - page_min_pa,
                            )
                        {
                            // Coalesced single `signal_memory_tracking` across
                            // the entire same-page span while preserving exact
                            // 16-byte hole-punch writes in chronological order.
                            if page_writes
                                .windows(2)
                                .any(|w| w[1].0 != w[0].0 && w[1].0 < w[0].0 + 16)
                            {
                                page_writes.sort_unstable_by_key(|&(_, seq, _)| seq);
                                for &(pa, _, ref data) in &*page_writes {
                                    self.physical.write_untracked(pa, data);
                                }
                            } else {
                                for (w_idx, &(pa, _, ref data)) in page_writes.iter().enumerate() {
                                    if page_writes
                                        .get(w_idx + 1)
                                        .is_some_and(|&(next_pa, _, _)| next_pa == pa)
                                    {
                                        continue;
                                    }
                                    self.physical.write_untracked(pa, data);
                                }
                            }
                            page_idx = page_end;
                            continue;
                        }
                        let mut idx = 0usize;
                        while idx < page_writes.len() {
                            let (run_start, _, first_bytes) = page_writes[idx];
                            let mut run_end = run_start + 16;
                            let mut end_idx = idx + 1;
                            while end_idx < page_writes.len() {
                                let next_pa = page_writes[end_idx].0;
                                if next_pa > run_end {
                                    break;
                                }
                                run_end = run_end.max(next_pa + 16);
                                end_idx += 1;
                            }
                            if end_idx == idx + 1 {
                                self.physical
                                    .write_tracked_resource(run_start, &first_bytes);
                            } else if run_end == run_start + 16 {
                                // Identical PA overwritten multiple times in one batch:
                                // stable sort kept the chronologically latest write last.
                                self.physical
                                    .write_tracked_resource(run_start, &page_writes[end_idx - 1].2);
                            } else {
                                let run = &mut page_writes[idx..end_idx];
                                if run
                                    .windows(2)
                                    .any(|w| w[1].0 != w[0].0 && w[1].0 < w[0].0 + 16)
                                {
                                    run.sort_unstable_by_key(|&(_, seq, _)| seq);
                                }
                                let total_len = (run_end - run_start) as usize;
                                run_bytes.clear();
                                run_bytes.resize(total_len, 0);
                                for &(pa, _, ref data) in &*run {
                                    let off = (pa - run_start) as usize;
                                    run_bytes[off..off + 16].copy_from_slice(data);
                                }
                                self.physical.write_tracked_resource(run_start, &run_bytes);
                            }
                            idx = end_idx;
                        }
                        page_idx = page_end;
                    }
                }
                if need_run_bytes {
                    run_bytes.clear();
                    if run_bytes.capacity() <= 65_536 {
                        RUN_BYTES_SCRATCH.with(|s| {
                            if let Ok(mut slot) = s.try_borrow_mut() {
                                *slot = run_bytes;
                            }
                        });
                    }
                }
                untracked_page_writes.clear();
                if untracked_page_writes.capacity() <= 4096 {
                    UNTRACKED_PAGE_SCRATCH.with(|s| {
                        if let Ok(mut slot) = s.try_borrow_mut() {
                            *slot = untracked_page_writes;
                        }
                    });
                }
                single_page_writes.clear();
                if single_page_writes.capacity() <= 4096 {
                    SINGLE_PAGE_SCRATCH.with(|s| {
                        if let Ok(mut slot) = s.try_borrow_mut() {
                            *slot = single_page_writes;
                        }
                    });
                }
            }
            on_batch(&written);
            written.clear();
            if written.capacity() <= 4096 {
                WRITTEN_SCRATCH.with(|s| {
                    if let Ok(mut slot) = s.try_borrow_mut() {
                        *slot = written;
                    }
                });
            }
        }
        ready.clear();
        if ready.capacity() <= 4096 {
            READY_SCRATCH.with(|s| {
                if let Ok(mut slot) = s.try_borrow_mut() {
                    *slot = ready;
                }
            });
        }
    }

    // -----------------------------------------------------------------------
    // Read operations
    // -----------------------------------------------------------------------

    /// Reads a value of type `T` from GPU mapped memory.
    ///
    /// # Safety
    ///
    /// The caller must ensure that the memory contains a valid `T`.
    #[must_use]
    pub unsafe fn read_val<T: Copy>(&self, va: u64, tracked: bool) -> T {
        let mut uninit = std::mem::MaybeUninit::<T>::zeroed();
        // SAFETY: `uninit` is zero-initialized and covers `size_of::<T>()` bytes.
        let buf = unsafe {
            std::slice::from_raw_parts_mut(uninit.as_mut_ptr().cast::<u8>(), size_of::<T>())
        };
        self.read_bytes_into(va, buf, tracked);
        // SAFETY: caller guarantees `va` holds a valid `T` bit pattern.
        unsafe { uninit.assume_init() }
    }

    /// Reads `data.len()` bytes from GPU mapped memory directly into `data`,
    /// coalescing contiguous physical runs without intermediate `Vec` allocations.
    pub fn read_bytes_into(&self, va: u64, data: &mut [u8], tracked: bool) {
        if data.is_empty() {
            return;
        }
        if let Some(pa) = self.translate_contiguous(va, data.len()) {
            if tracked {
                self.physical.read_tracked(pa, data);
            } else {
                self.physical.read(pa, data);
            }
        } else {
            self.read_impl(va, data, tracked);
        }
    }

    /// Runs `f` on `size` bytes of GPU mapped memory without copying them, or returns
    /// `None` if they are not in one piece. Triggers no read tracking.
    ///
    /// The guest may write to them meanwhile, see
    /// [`PhysicalMemory::with_backing_slice`](super::PhysicalMemory::with_backing_slice).
    pub fn with_backing_slice<T>(
        &self,
        va: u64,
        size: usize,
        mut f: impl FnMut(&[AtomicU64]) -> T,
    ) -> Option<T> {
        let pa = self.translate_contiguous(va, size)?;
        let mut result = None;
        self.physical
            .with_backing_words(pa, size, &mut |words| result = Some(f(words)));
        result
    }

    /// Gets a span of data from GPU mapped memory.
    #[must_use]
    pub fn get_span(&self, va: u64, size: usize, tracked: bool) -> Vec<u8> {
        if let Some(pa) = self.translate_contiguous(va, size) {
            self.physical.get_span(pa, size, tracked)
        } else {
            let mut data = vec![0u8; size];
            self.read_impl(va, &mut data, tracked);
            data
        }
    }

    /// Gets a span of data from GPU mapped memory up to the last mapped page.
    ///
    /// Returns an empty vec if the start address is not mapped.
    #[must_use]
    pub fn get_span_mapped(&self, va: u64, size: usize, tracked: bool) -> Vec<u8> {
        let mapped_size;
        let mut is_contiguous = true;

        if self.validate_address(va)
            && self.get_pte(va) != PTE_UNMAPPED
            && self.physical.is_mapped(self.translate(va))
        {
            let end_va = va + size as u64;
            let end_va_aligned = (end_va + PAGE_MASK) & !PAGE_MASK;
            let mut current_va = va & !PAGE_MASK;

            let pages = ((end_va_aligned - current_va) / PAGE_SIZE) as usize;

            for _ in 0..pages.saturating_sub(1) {
                let next_va = current_va + PAGE_SIZE;
                let next_pa = self.translate(next_va);

                if !self.validate_address(next_va)
                    || self.get_pte(next_va) == PTE_UNMAPPED
                    || !self.physical.is_mapped(next_pa)
                {
                    break;
                }

                if self.translate(current_va) + PAGE_SIZE != next_pa {
                    is_contiguous = false;
                }

                current_va += PAGE_SIZE;
            }

            current_va += PAGE_SIZE;
            if current_va > end_va {
                current_va = end_va;
            }

            mapped_size = (current_va - va) as usize;
        } else {
            return Vec::new();
        }

        if is_contiguous {
            self.physical
                .get_span(self.translate(va), mapped_size, tracked)
        } else {
            let mut data = vec![0u8; mapped_size];
            self.read_impl(va, &mut data, tracked);
            data
        }
    }

    /// Reads from possibly non-contiguous GPU memory, coalescing contiguous
    /// physical page runs directly into `data` without per-page allocations.
    ///
    /// Whatever is not mapped reads as zeros.
    fn read_impl(&self, va: u64, data: &mut [u8], tracked: bool) {
        let read_run = |pa: u64, run: &mut [u8]| {
            if pa == PTE_UNMAPPED {
                run.fill(0);
            } else if tracked {
                self.physical.read_tracked(pa, run);
            } else {
                self.physical.read(pa, run);
            }
        };

        let mut cur = va;
        let mut left = data.len() as u64;
        // `data[run_start..offset]` is still to be read from `run_pa`.
        let mut run_start = 0usize;
        let mut run_pa = PTE_UNMAPPED;
        let mut offset = 0usize;
        // Adds the next `size` bytes to the run if they are at its end, or else reads
        // it and starts another one.
        let mut append = |pa: u64, size: u64| {
            let run_end = if run_pa == PTE_UNMAPPED {
                PTE_UNMAPPED
            } else {
                run_pa + (offset - run_start) as u64
            };
            if pa != run_end {
                read_run(run_pa, &mut data[run_start..offset]);
                run_start = offset;
                run_pa = pa;
            }
            offset += size as usize;
        };

        while left != 0 {
            let (entries, chunk) = self.l0_chunk(cur, left);
            if let Some(entries) = entries {
                let mut page_offset = cur & PAGE_MASK;
                let mut chunk_left = chunk;
                for entry in entries {
                    let size = (PAGE_SIZE - page_offset).min(chunk_left);
                    let pte = entry.load(std::sync::atomic::Ordering::Acquire);
                    let pa = if pte == PTE_UNMAPPED {
                        PTE_UNMAPPED
                    } else {
                        unpack_pa_from_pte(pte) + page_offset
                    };
                    append(pa, size);
                    page_offset = 0;
                    chunk_left -= size;
                }
            } else {
                append(PTE_UNMAPPED, chunk);
            }
            cur = cur.wrapping_add(chunk);
            left -= chunk;
        }
        read_run(run_pa, &mut data[run_start..offset]);
    }

    // -----------------------------------------------------------------------
    // Write operations
    // -----------------------------------------------------------------------

    /// Writes a value of type `T` to GPU mapped memory.
    ///
    /// # Safety
    ///
    /// The caller must ensure that `va` is mapped and large enough for `T`.
    pub unsafe fn write_val<T: Copy>(&self, va: u64, value: T) {
        let size = size_of::<T>();
        let data =
            unsafe { std::slice::from_raw_parts(std::ptr::from_ref(&value).cast::<u8>(), size) };
        self.write(va, data);
    }

    /// Writes data to GPU mapped memory with tracking.
    pub fn write(&self, va: u64, data: &[u8]) {
        self.write_impl(va, data, WriteMode::Tracked);
    }

    /// Writes data to GPU mapped memory destined for a tracked resource.
    pub fn write_tracked_resource(&self, va: u64, data: &[u8]) {
        self.write_impl(va, data, WriteMode::TrackedResource);
    }

    /// Writes data to GPU mapped memory without write tracking.
    pub fn write_untracked(&self, va: u64, data: &[u8]) {
        self.write_impl(va, data, WriteMode::Untracked);
    }

    /// Internal write dispatching to the appropriate physical memory method.
    fn write_impl(&self, va: u64, data: &[u8], mode: WriteMode) {
        if let Some(pa) = self.translate_contiguous(va, data.len()) {
            Self::write_physical(&*self.physical, pa, data, mode);
        } else {
            let mut offset = 0usize;

            // Handle first partial page.
            if (va & PAGE_MASK) != 0 {
                let pa = self.translate(va);
                let size = data.len().min((PAGE_SIZE - (va & PAGE_MASK)) as usize);
                Self::write_physical(&*self.physical, pa, &data[..size], mode);
                offset += size;
            }

            // Handle remaining full/partial pages.
            while offset < data.len() {
                let pa = self.translate(va + offset as u64);
                let size = (data.len() - offset).min(PAGE_SIZE as usize);
                Self::write_physical(&*self.physical, pa, &data[offset..offset + size], mode);
                offset += size;
            }
        }
    }

    /// Dispatch a write to physical memory using the specified mode.
    fn write_physical(physical: &dyn PhysicalMemoryOps, pa: u64, data: &[u8], mode: WriteMode) {
        match mode {
            WriteMode::Tracked => physical.write(pa, data),
            WriteMode::TrackedResource => physical.write_tracked_resource(pa, data),
            WriteMode::Untracked => physical.write_untracked(pa, data),
        }
    }

    // -----------------------------------------------------------------------
    // Map / Unmap
    // -----------------------------------------------------------------------

    /// Maps GPU virtual addresses to CPU physical addresses.
    ///
    /// All addresses and sizes must be page aligned. Serialized against other
    /// `map`/`unmap` calls; translation on other threads proceeds lock-free
    /// (C# `MemoryManager.Map` under `lock (_pageTable)`).
    pub fn map(&self, pa: u64, va: u64, size: u64, kind: PteKind) {
        let _guard = self.map_lock.lock();
        let mut e = UnmapEventArgs::new(va, size);
        {
            let handlers = self.unmap_handlers.lock();
            for handler in handlers.iter() {
                handler(&mut e);
            }
        }

        let collect_old = self.has_unmap_region_handlers.load(Ordering::Acquire);
        let mut old_builder = PhysicalRegionBuilder::new();
        let mut offset = 0u64;
        while offset < size {
            let cur_va = va.wrapping_add(offset);
            let l0 = ((cur_va >> PT_LVL0_BIT) & PT_LVL0_MASK) as usize;
            let l1_start = ((cur_va >> PT_LVL1_BIT) & PT_LVL1_MASK) as usize;
            let l0_rem_pages = PT_LVL1_SIZE - l1_start;
            let rem_pages = (size - offset).div_ceil(PAGE_SIZE);
            let chunk_pages = rem_pages.min(l0_rem_pages as u64) as usize;
            let l1_end = l1_start + chunk_pages;
            let table = self.page_table[l0].get_or_init(|| {
                (0..PT_LVL1_SIZE)
                    .map(|_| AtomicU64::new(PTE_UNMAPPED))
                    .collect()
            });
            let mut cur_pa = pa.wrapping_add(offset);
            if collect_old {
                let mut rem_bytes = size - offset;
                for entry in &table[l1_start..l1_end] {
                    let step = rem_bytes.min(PAGE_SIZE);
                    rem_bytes -= step;
                    let old_pte = entry.load(Ordering::Relaxed);
                    old_builder.push_pte(old_pte, 0, step);
                    entry.store(pack_pte(cur_pa, kind), Ordering::Release);
                    cur_pa = cur_pa.wrapping_add(PAGE_SIZE);
                }
            } else {
                for entry in &table[l1_start..l1_end] {
                    entry.store(pack_pte(cur_pa, kind), Ordering::Release);
                    cur_pa = cur_pa.wrapping_add(PAGE_SIZE);
                }
            }
            self.l0_generations[l0].fetch_add(1, Ordering::Release);
            offset = offset.saturating_add((chunk_pages as u64) * PAGE_SIZE);
        }
        if collect_old {
            let mut old_mapped = old_builder.finish_if_mapped();
            let handlers = self.unmap_region_handlers.lock();
            let count = handlers.len();
            for (idx, handler) in handlers.iter().enumerate() {
                let arg = if idx + 1 == count {
                    old_mapped.take()
                } else {
                    old_mapped.clone()
                };
                handler(&mut e, arg);
            }
        }
        self.remap_generation.fetch_add(1, Ordering::Release);

        run_remap_actions(e);
    }

    /// Unmaps a range of GPU virtual addresses in a single PTE pass. Serialized
    /// like [`map`](Self::map).
    pub fn unmap(&self, va: u64, size: u64) {
        let _guard = self.map_lock.lock();
        let mut e = UnmapEventArgs::new(va, size);
        {
            let handlers = self.unmap_handlers.lock();
            for handler in handlers.iter() {
                handler(&mut e);
            }
        }

        let collect_old = self.has_unmap_region_handlers.load(Ordering::Acquire);
        let mut old_builder = PhysicalRegionBuilder::new();
        let mut any_cleared = false;
        let mut offset = 0u64;
        while offset < size {
            let cur_va = va.wrapping_add(offset);
            let l0 = ((cur_va >> PT_LVL0_BIT) & PT_LVL0_MASK) as usize;
            let l1_start = ((cur_va >> PT_LVL1_BIT) & PT_LVL1_MASK) as usize;
            let l0_rem_pages = PT_LVL1_SIZE - l1_start;
            let rem_pages = (size - offset).div_ceil(PAGE_SIZE);
            let chunk_pages = rem_pages.min(l0_rem_pages as u64) as usize;
            let l1_end = l1_start + chunk_pages;
            let chunk_bytes = ((chunk_pages as u64) * PAGE_SIZE).min(size - offset);
            if let Some(table) = self.page_table[l0].get() {
                let mut l0_cleared = false;
                if collect_old {
                    let mut rem_bytes = chunk_bytes;
                    for entry in &table[l1_start..l1_end] {
                        let step = rem_bytes.min(PAGE_SIZE);
                        rem_bytes -= step;
                        let old_pte = entry.load(Ordering::Relaxed);
                        if old_pte != PTE_UNMAPPED {
                            entry.store(PTE_UNMAPPED, Ordering::Release);
                            l0_cleared = true;
                        }
                        old_builder.push_pte(old_pte, 0, step);
                    }
                } else {
                    for entry in &table[l1_start..l1_end] {
                        if entry.load(Ordering::Relaxed) != PTE_UNMAPPED {
                            entry.store(PTE_UNMAPPED, Ordering::Release);
                            l0_cleared = true;
                        }
                    }
                }
                if l0_cleared {
                    self.l0_generations[l0].fetch_add(1, Ordering::Release);
                    any_cleared = true;
                }
            } else if collect_old {
                old_builder.push(PTE_UNMAPPED, chunk_bytes);
            }
            offset = offset.saturating_add((chunk_pages as u64) * PAGE_SIZE);
        }
        if collect_old {
            let mut old_mapped = old_builder.finish_if_mapped();
            let handlers = self.unmap_region_handlers.lock();
            let count = handlers.len();
            for (idx, handler) in handlers.iter().enumerate() {
                let arg = if idx + 1 == count {
                    old_mapped.take()
                } else {
                    old_mapped.clone()
                };
                handler(&mut e, arg);
            }
        }
        if any_cleared {
            self.remap_generation.fetch_add(1, Ordering::Release);
        }

        run_remap_actions(e);
    }

    // -----------------------------------------------------------------------
    // Address translation & queries
    // -----------------------------------------------------------------------

    /// Snapshots the GPU page-table mapping generation for `[va, va + size)`.
    ///
    /// Call **before** reading PTEs (`get_physical_regions`) so any concurrent
    /// `map`/`unmap` causes [`is_va_mapping_unchanged`](Self::is_va_mapping_unchanged)
    /// to conservatively return `false`.
    #[inline]
    #[must_use]
    pub fn snapshot_va_mapping_stamp(&self, va: u64, size: u64) -> (u64, u64, u64) {
        let remap_gen = self.remap_generation();
        if size == 0 {
            return (remap_gen, 0, 0);
        }
        let start_l0 = ((va >> PT_LVL0_BIT) & PT_LVL0_MASK) as usize;
        let end_l0 = (((va.saturating_add(size - 1)) >> PT_LVL0_BIT) & PT_LVL0_MASK) as usize;
        (
            remap_gen,
            self.l0_generation(start_l0),
            self.l0_generation(end_l0),
        )
    }

    /// Returns `true` if no GPU page-table `map`/`unmap` could have altered
    /// `[va, va + size)` since `stamp` was captured.
    #[inline]
    #[must_use]
    pub fn is_va_mapping_unchanged(&self, va: u64, size: u64, stamp: (u64, u64, u64)) -> bool {
        if self.remap_generation() == stamp.0 {
            return true;
        }
        if size == 0 {
            return true;
        }
        let start_l0 = ((va >> PT_LVL0_BIT) & PT_LVL0_MASK) as usize;
        let end_l0 = (((va.saturating_add(size - 1)) >> PT_LVL0_BIT) & PT_LVL0_MASK) as usize;
        end_l0.saturating_sub(start_l0) <= 1
            && self.l0_generation(start_l0) == stamp.1
            && self.l0_generation(end_l0) == stamp.2
    }

    /// Checks if a virtual memory region is physically contiguous.
    #[inline]
    #[must_use]
    pub fn is_contiguous(&self, va: u64, size: usize) -> bool {
        self.translate_contiguous(va, size).is_some()
    }

    /// Translates `va` if the `size` bytes there are mapped to one contiguous run
    /// of physical memory.
    ///
    /// Same as [`Self::translate`] after a successful [`Self::is_contiguous`], but
    /// with a single walk of the page table. Only `va` has to be mapped if `size`
    /// is zero.
    #[inline]
    #[must_use]
    pub fn translate_contiguous(&self, va: u64, size: usize) -> Option<u64> {
        if !self.validate_address(va) {
            return None;
        }
        let first_pte = self.get_pte(va);
        if first_pte == PTE_UNMAPPED {
            return None;
        }
        let first_page_pa = unpack_pa_from_pte(first_pte);
        let pa = first_page_pa + (va & PAGE_MASK);
        if size == 0 {
            return Some(pa);
        }
        let end_va = va.saturating_add(size as u64);
        if end_va > (1u64 << ADDRESS_SPACE_BITS) {
            return None;
        }
        let size = size as u64;
        (self.contiguous_size(va, size, first_page_pa) == size).then_some(pa)
    }

    /// Gets the physical regions that make up the given virtual address region
    /// in a single direct L1-table pass (zero heap allocations when contiguous).
    #[must_use]
    pub fn get_physical_regions(&self, va: u64, size: u64) -> MultiRange {
        if size == 0 {
            return MultiRange::single(self.translate(va), 0);
        }

        let end_va = va.saturating_add(size);
        let addr_limit = 1u64 << ADDRESS_SPACE_BITS;
        let l0_span = (PT_LVL1_SIZE as u64) * PAGE_SIZE;
        let mut cur = va;
        let mut region_start = PTE_UNMAPPED;
        let mut region_size = 0u64;
        let mut regions: Vec<MemoryRange> = Vec::new();

        while cur < end_va {
            if cur >= addr_limit {
                let step = end_va - cur;
                if region_size == 0 {
                    region_start = PTE_UNMAPPED;
                    region_size = step;
                } else if region_start == PTE_UNMAPPED {
                    region_size += step;
                } else {
                    regions.push(MemoryRange::new(region_start, region_size));
                    region_start = PTE_UNMAPPED;
                    region_size = step;
                }
                break;
            }

            let l0 = ((cur >> PT_LVL0_BIT) & PT_LVL0_MASK) as usize;
            let l0_end = (cur & !(l0_span - 1)).saturating_add(l0_span);
            let chunk_end = end_va.min(l0_end).min(addr_limit);

            let Some(table) = self.page_table[l0].get() else {
                let step = chunk_end - cur;
                if region_size == 0 {
                    region_start = PTE_UNMAPPED;
                    region_size = step;
                } else if region_start == PTE_UNMAPPED {
                    region_size += step;
                } else {
                    regions.push(MemoryRange::new(region_start, region_size));
                    region_start = PTE_UNMAPPED;
                    region_size = step;
                }
                cur = chunk_end;
                continue;
            };

            while cur < chunk_end {
                let l1 = ((cur >> PT_LVL1_BIT) & PT_LVL1_MASK) as usize;
                let page_off = cur & PAGE_MASK;
                let step = (PAGE_SIZE - page_off).min(chunk_end - cur);
                let pte = table[l1].load(std::sync::atomic::Ordering::Acquire);
                let curr_pa = if pte == PTE_UNMAPPED {
                    PTE_UNMAPPED
                } else {
                    unpack_pa_from_pte(pte) + page_off
                };

                if region_size == 0 {
                    region_start = curr_pa;
                    region_size = step;
                } else {
                    let contiguous = (region_start == PTE_UNMAPPED && curr_pa == PTE_UNMAPPED)
                        || (region_start != PTE_UNMAPPED
                            && curr_pa != PTE_UNMAPPED
                            && region_start.checked_add(region_size) == Some(curr_pa));
                    if contiguous {
                        region_size += step;
                    } else {
                        regions.push(MemoryRange::new(region_start, region_size));
                        region_start = curr_pa;
                        region_size = step;
                    }
                }
                cur += step;
            }
        }

        if regions.is_empty() {
            return MultiRange::single(region_start, region_size);
        }

        regions.push(MemoryRange::new(region_start, region_size));
        MultiRange::new(regions)
    }

    /// Returns `true` if every page intersecting `[va, va + size)` is currently
    /// unmapped, skipping unpopulated 64 MiB L0 slots in O(1).
    #[must_use]
    pub fn is_range_unmapped(&self, va: u64, size: u64) -> bool {
        self.translate_first_mapped(va, size) == PTE_UNMAPPED
    }

    /// Checks if a GPU VA region is mapped to the same physical regions as `range`.
    #[must_use]
    pub fn compare_range(&self, range: &MultiRange, mut va: u64) -> bool {
        va &= !PAGE_MASK;

        for i in 0..range.count() {
            let sub = range.get_sub_range(i);

            if sub.address() == PTE_UNMAPPED {
                let end_va = va + ((sub.size() + PAGE_MASK) & !PAGE_MASK);

                while va < end_va {
                    if self.translate(va) != PTE_UNMAPPED {
                        return false;
                    }
                    va += PAGE_SIZE;
                }
            } else {
                let mut address = sub.address() & !PAGE_MASK;
                let end_address = (sub.end_address() + PAGE_MASK) & !PAGE_MASK;

                while address < end_address {
                    if self.translate(va) != address {
                        return false;
                    }
                    va += PAGE_SIZE;
                    address += PAGE_SIZE;
                }
            }
        }

        true
    }

    /// Translates a GPU virtual address to a CPU physical address.
    ///
    /// Returns [`PTE_UNMAPPED`] if the address is not mapped.
    #[must_use]
    pub fn translate(&self, va: u64) -> u64 {
        if !self.validate_address(va) {
            return PTE_UNMAPPED;
        }

        let pte = self.get_pte(va);
        if pte == PTE_UNMAPPED {
            return PTE_UNMAPPED;
        }

        unpack_pa_from_pte(pte) + (va & PAGE_MASK)
    }

    /// Translates the first mapped page in a GPU VA region.
    ///
    /// Returns [`PTE_UNMAPPED`] if no page in the range is mapped.
    #[must_use]
    pub fn translate_first_mapped(&self, va: u64, size: u64) -> u64 {
        if !self.validate_address(va) || size == 0 {
            return PTE_UNMAPPED;
        }

        let end_va = va.saturating_add(size).min(1u64 << ADDRESS_SPACE_BITS);
        let l0_span = (PT_LVL1_SIZE as u64) * PAGE_SIZE;
        let mut cur = va;

        while cur < end_va {
            let l0 = ((cur >> PT_LVL0_BIT) & PT_LVL0_MASK) as usize;
            let Some(table) = self.page_table[l0].get() else {
                cur = (cur & !(l0_span - 1)).saturating_add(l0_span);
                continue;
            };
            let l1 = ((cur >> PT_LVL1_BIT) & PT_LVL1_MASK) as usize;
            let pte = table[l1].load(std::sync::atomic::Ordering::Acquire);
            if pte != PTE_UNMAPPED {
                return unpack_pa_from_pte(pte) + (cur & PAGE_MASK);
            }
            cur += PAGE_SIZE - (cur & PAGE_MASK);
        }

        PTE_UNMAPPED
    }

    /// Returns the number of contiguously mapped bytes starting at `va`.
    #[must_use]
    pub fn get_mapped_size(&self, va: u64, max_size: u64) -> u64 {
        if !self.validate_address(va) || max_size == 0 {
            return 0;
        }

        // Match C# `MemoryManager.GetMappedSize` unchecked `ulong endVa = va + maxSize`:
        // when `max_size` comes from a wrapped `end_address - address + 1` where
        // `end_address < address`, `va.wrapping_add(max_size)` wraps back to
        // `end_address + 1 <= va`, terminating the scan at 0 instead of allocating
        // gigabytes of contiguous guest memory.
        let end_va = va.wrapping_add(max_size).min(1u64 << ADDRESS_SPACE_BITS);
        let mut cur = va;

        while cur < end_va {
            let (Some(entries), chunk) = self.l0_chunk(cur, end_va - cur) else {
                break;
            };
            let unmapped = entries
                .iter()
                .position(|entry| entry.load(std::sync::atomic::Ordering::Acquire) == PTE_UNMAPPED);
            if let Some(pages) = unmapped {
                cur = (cur & !PAGE_MASK) + pages as u64 * PAGE_SIZE;
                break;
            }
            cur += chunk;
        }

        // The page of `va` starts before it, if that is the unmapped one.
        cur.saturating_sub(va)
    }

    /// Returns the number of physically contiguous mapped bytes starting at
    /// `va` (capped at `max_size`), stopping at the first unmapped page or
    /// physical-address discontinuity.
    ///
    /// Used for unknown-size compute pointers so a raw pointer inside one
    /// `NVNmemoryPool` never sweeps an unrelated adjacent memory pool into a
    /// stitched `MultiRangeBuffer` or falsely taints its CPU tracking.
    #[must_use]
    pub fn get_contiguous_mapped_size(&self, va: u64, max_size: u64) -> u64 {
        if !self.validate_address(va) || max_size == 0 {
            return 0;
        }

        // Wraps like in `get_mapped_size`.
        let end_va = va.wrapping_add(max_size).min(1u64 << ADDRESS_SPACE_BITS);
        let pte = self.get_pte(va);
        if pte == PTE_UNMAPPED || va >= end_va {
            return 0;
        }

        self.contiguous_size(va, end_va - va, unpack_pa_from_pte(pte))
    }

    /// Gets the [`PteKind`] for a given GPU virtual address.
    #[must_use]
    pub fn get_kind(&self, va: u64) -> PteKind {
        if !self.validate_address(va) {
            return PteKind::Invalid;
        }

        let pte = self.get_pte(va);
        if pte == PTE_UNMAPPED {
            return PteKind::Invalid;
        }

        unpack_kind_from_pte(pte)
    }

    /// Checks if a given GPU virtual address is mapped.
    #[must_use]
    pub fn is_mapped(&self, va: u64) -> bool {
        self.translate(va) != PTE_UNMAPPED
    }

    // -----------------------------------------------------------------------
    // Page table internals
    // -----------------------------------------------------------------------

    /// Validates that `va` is within the 40-bit address space.
    #[inline]
    const fn validate_address(&self, va: u64) -> bool {
        va < (1u64 << ADDRESS_SPACE_BITS)
    }

    /// Looks up the level-1 table for as many of the `size` bytes at `va` as are in
    /// the same level-0 slot, and returns how many that are.
    ///
    /// Comes with the entries of all pages that these bytes are in, or `None` if
    /// nothing can be mapped there, be it for want of a table or because `va` is
    /// outside of the address space.
    #[inline]
    fn l0_chunk(&self, va: u64, size: u64) -> (Option<&[AtomicU64]>, u64) {
        debug_assert_ne!(size, 0);
        if !self.validate_address(va) {
            // The address space only starts over once the address wraps around.
            return (None, size.min(va.wrapping_neg()));
        }
        let chunk = size.min(L0_SPAN - (va & (L0_SPAN - 1)));
        let l0 = (va >> PT_LVL0_BIT) as usize;
        let first_l1 = ((va >> PT_LVL1_BIT) & PT_LVL1_MASK) as usize;
        let last_l1 = (((va + chunk - 1) >> PT_LVL1_BIT) & PT_LVL1_MASK) as usize;
        let entries = self.page_table[l0]
            .get()
            .map(|table| &table[first_l1..=last_l1]);
        (entries, chunk)
    }

    /// Returns how many of the `size` bytes at `va` are physically contiguous, given
    /// that the page of `va` is mapped to `page_pa`.
    #[inline]
    fn contiguous_size(&self, va: u64, size: u64, page_pa: u64) -> u64 {
        let mut contiguous = PAGE_SIZE - (va & PAGE_MASK);
        if contiguous >= size {
            return size;
        }
        // Single `Acquire` against concurrent `map`/`unmap` (`Release` on
        // `remap_generation`) lets the inner 4 KiB PTE loop use `Relaxed`
        // loads without per-page acquire fences.
        let _ = self.remap_generation.load(Ordering::Acquire);
        let mut expected_pa = page_pa;
        while contiguous < size {
            let (Some(entries), _) = self.l0_chunk(va + contiguous, size - contiguous) else {
                return contiguous;
            };
            for entry in entries {
                let pte = entry.load(Ordering::Relaxed);
                expected_pa = expected_pa.wrapping_add(PAGE_SIZE);
                if pte == PTE_UNMAPPED || unpack_pa_from_pte(pte) != expected_pa {
                    return contiguous;
                }
                contiguous += PAGE_SIZE;
            }
        }
        size
    }

    /// Visits every contiguous mapped `(gpu_va, cpu_pa, size, pte_kind_raw)` run
    /// inside a single L0 slot (64 MiB GPU VA region).
    pub fn for_each_mapped_run_in_l0(&self, l0: usize, mut f: impl FnMut(u64, u64, u64, u8)) {
        let Some(table) = self.page_table.get(l0).and_then(std::sync::OnceLock::get) else {
            return;
        };
        let l0_base = (l0 as u64) << PT_LVL0_BIT;
        let mut run_va = 0u64;
        let mut run_pa = 0u64;
        let mut run_size = 0u64;
        let mut run_kind = 0u8;

        for (l1, entry) in table.iter().enumerate() {
            let pte = entry.load(std::sync::atomic::Ordering::Acquire);
            if pte == PTE_UNMAPPED {
                if run_size > 0 {
                    f(run_va, run_pa, run_size, run_kind);
                    run_size = 0;
                }
                continue;
            }
            let va = l0_base | ((l1 as u64) << PT_LVL1_BIT);
            let pa = unpack_pa_from_pte(pte);
            let kind = (pte >> 56) as u8;
            if run_size > 0
                && run_va + run_size == va
                && run_pa + run_size == pa
                && run_kind == kind
            {
                run_size += PAGE_SIZE;
            } else {
                if run_size > 0 {
                    f(run_va, run_pa, run_size, run_kind);
                }
                run_va = va;
                run_pa = pa;
                run_size = PAGE_SIZE;
                run_kind = kind;
            }
        }
        if run_size > 0 {
            f(run_va, run_pa, run_size, run_kind);
        }
    }

    /// Visits every contiguous mapped `(gpu_va, cpu_pa, size, pte_kind_raw)` run
    /// in the 2-level page table, skipping unpopulated L0 slots in O(1).
    pub fn for_each_mapped_run(&self, mut f: impl FnMut(u64, u64, u64, u8)) {
        let mut run_va = 0u64;
        let mut run_pa = 0u64;
        let mut run_size = 0u64;
        let mut run_kind = 0u8;

        for (l0, slot) in self.page_table.iter().enumerate() {
            let Some(table) = slot.get() else {
                if run_size > 0 {
                    f(run_va, run_pa, run_size, run_kind);
                    run_size = 0;
                }
                continue;
            };
            let l0_base = (l0 as u64) << PT_LVL0_BIT;
            for (l1, entry) in table.iter().enumerate() {
                let pte = entry.load(std::sync::atomic::Ordering::Acquire);
                if pte == PTE_UNMAPPED {
                    if run_size > 0 {
                        f(run_va, run_pa, run_size, run_kind);
                        run_size = 0;
                    }
                    continue;
                }
                let va = l0_base | ((l1 as u64) << PT_LVL1_BIT);
                let pa = unpack_pa_from_pte(pte);
                let kind = (pte >> 56) as u8;
                if run_size > 0
                    && run_va + run_size == va
                    && run_pa + run_size == pa
                    && run_kind == kind
                {
                    run_size += PAGE_SIZE;
                } else {
                    if run_size > 0 {
                        f(run_va, run_pa, run_size, run_kind);
                    }
                    run_va = va;
                    run_pa = pa;
                    run_size = PAGE_SIZE;
                    run_kind = kind;
                }
            }
        }
        if run_size > 0 {
            f(run_va, run_pa, run_size, run_kind);
        }
    }

    /// Gets the page table entry for a GPU virtual address (lock-free; C#
    /// `Volatile.Read` of a `_pageTable` entry).
    #[inline]
    fn get_pte(&self, va: u64) -> u64 {
        let l0 = ((va >> PT_LVL0_BIT) & PT_LVL0_MASK) as usize;
        let l1 = ((va >> PT_LVL1_BIT) & PT_LVL1_MASK) as usize;

        match self.page_table[l0].get() {
            Some(table) => table[l1].load(std::sync::atomic::Ordering::Acquire),
            None => PTE_UNMAPPED,
        }
    }
}

// ---------------------------------------------------------------------------
// WritableBlock implementation (GPU VA write access)
// ---------------------------------------------------------------------------

impl ryujinx_memory::WritableBlock for MemoryManager {
    fn write(&self, va: u64, data: &[u8]) {
        self.write(va, data);
    }

    fn write_untracked(&self, va: u64, data: &[u8]) {
        self.write_untracked(va, data);
    }
}

// ---------------------------------------------------------------------------
// PTE packing helpers
// ---------------------------------------------------------------------------

/// Write mode for physical memory writes.
#[derive(Clone, Copy)]
enum WriteMode {
    /// Normal write with tracking.
    Tracked,
    /// Write destined for a tracked resource.
    TrackedResource,
    /// Write without tracking.
    Untracked,
}

/// Packs a physical address and kind into a PTE.
const fn pack_pte(pa: u64, kind: PteKind) -> u64 {
    pa | ((kind as u64) << 56)
}

/// Unpacks the physical address from a PTE.
const fn unpack_pa_from_pte(pte: u64) -> u64 {
    pte & 0x00FF_FFFF_FFFF_FFFFu64
}

/// Unpacks the kind from a PTE.
fn unpack_kind_from_pte(pte: u64) -> PteKind {
    pte_kind_from_u8((pte >> 56) as u8)
}

/// Runs remap actions collected during an unmap event.
fn run_remap_actions(e: UnmapEventArgs) {
    for action in e.remap_actions {
        action();
    }
}

/// Convert a raw u8 to `PteKind` (see [`PteKind::from_raw`]).
fn pte_kind_from_u8(value: u8) -> PteKind {
    PteKind::from_raw(value)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Mock physical memory that just stores data in a flat Vec.
    struct MockPhysical {
        data: std::sync::Mutex<Vec<u8>>,
    }

    impl MockPhysical {
        fn new(size: usize) -> Self {
            Self {
                data: std::sync::Mutex::new(vec![0u8; size]),
            }
        }
    }

    impl PhysicalMemoryOps for MockPhysical {
        fn read(&self, pa: u64, data: &mut [u8]) {
            let mem = self.data.lock().unwrap();
            let start = pa as usize;
            data.copy_from_slice(&mem[start..start + data.len()]);
        }

        fn read_tracked(&self, pa: u64, data: &mut [u8]) {
            self.read(pa, data);
        }

        fn get_span(&self, pa: u64, size: usize, _tracked: bool) -> Vec<u8> {
            let mem = self.data.lock().unwrap();
            let start = pa as usize;
            mem[start..start + size].to_vec()
        }

        fn write(&self, pa: u64, data: &[u8]) {
            let mut mem = self.data.lock().unwrap();
            let start = pa as usize;
            mem[start..start + data.len()].copy_from_slice(data);
        }

        fn write_tracked_resource(&self, pa: u64, data: &[u8]) {
            self.write(pa, data);
        }

        fn write_untracked(&self, pa: u64, data: &[u8]) {
            self.write(pa, data);
        }

        fn write_with_redundancy_check(&self, pa: u64, data: &[u8]) -> bool {
            let mut mem = self.data.lock().unwrap();
            let start = pa as usize;
            let existing = &mem[start..start + data.len()];
            if existing == data {
                return false;
            }
            mem[start..start + data.len()].copy_from_slice(data);
            true
        }

        fn is_mapped(&self, pa: u64) -> bool {
            let mem = self.data.lock().unwrap();
            (pa as usize) < mem.len()
        }
    }

    fn make_mm(phys_size: usize) -> MemoryManager {
        MemoryManager::new(Box::new(MockPhysical::new(phys_size)))
    }

    // -- Page table constants --

    #[test]
    fn page_table_geometry() {
        assert_eq!(
            PT_LVL0_BITS + PT_LVL1_BITS + PT_PAGE_BITS,
            ADDRESS_SPACE_BITS
        );
        assert_eq!(ADDRESS_SPACE_BITS, 40);
        assert_eq!(PAGE_SIZE, 4096);
        assert_eq!(PT_LVL0_SIZE, 16384);
        assert_eq!(PT_LVL1_SIZE, 16384);
    }

    // -- PTE packing --

    #[test]
    fn pte_pack_unpack_roundtrip() {
        let pa = 0x0012_3456_7890u64;
        let kind = PteKind::Pitch;
        let pte = pack_pte(pa, kind);
        assert_eq!(unpack_pa_from_pte(pte), pa);
        assert_eq!(unpack_kind_from_pte(pte), kind);
    }

    #[test]
    fn pte_pack_with_kind() {
        let pa = 0x0000_0001_0000u64;
        let kind = PteKind::Z24S8;
        let pte = pack_pte(pa, kind);
        assert_eq!(unpack_pa_from_pte(pte), pa);
        assert_eq!(unpack_kind_from_pte(pte), kind);
    }

    #[test]
    fn pte_unmapped_sentinel() {
        assert_eq!(PTE_UNMAPPED, u64::MAX);
    }

    // -- Validate address --

    #[test]
    fn validate_address_in_range() {
        let mm = make_mm(4096);
        assert!(mm.validate_address(0));
        assert!(mm.validate_address((1u64 << 40) - 1));
    }

    #[test]
    fn validate_address_out_of_range() {
        let mm = make_mm(4096);
        assert!(!mm.validate_address(1u64 << 40));
        assert!(!mm.validate_address(u64::MAX));
    }

    // -- Map / Translate / Unmap --

    #[test]
    fn map_and_translate_single_page() {
        let mm = make_mm(0x10000);
        let va = 0x1000u64;
        let pa = 0x2000u64;

        mm.map(pa, va, PAGE_SIZE, PteKind::Pitch);
        assert_eq!(mm.translate(va), pa);
        assert_eq!(mm.translate(va + 0x100), pa + 0x100);
        assert!(mm.is_mapped(va));
    }

    #[test]
    fn translate_unmapped() {
        let mm = make_mm(4096);
        assert_eq!(mm.translate(0x1000), PTE_UNMAPPED);
        assert!(!mm.is_mapped(0x1000));
    }

    #[test]
    fn unmap_works() {
        let mm = make_mm(0x10000);
        let va = 0x1000u64;
        let pa = 0x2000u64;

        mm.map(pa, va, PAGE_SIZE, PteKind::Pitch);
        assert!(mm.is_mapped(va));

        mm.unmap(va, PAGE_SIZE);
        assert!(!mm.is_mapped(va));
        assert_eq!(mm.translate(va), PTE_UNMAPPED);
    }

    #[test]
    fn map_multiple_pages() {
        let mm = make_mm(0x10000);
        let va = 0x2000u64;
        let pa = 0x4000u64;
        let size = PAGE_SIZE * 4;

        mm.map(pa, va, size, PteKind::Pitch);

        for i in 0..4 {
            let offset = i * PAGE_SIZE;
            assert_eq!(mm.translate(va + offset), pa + offset);
        }
    }

    // -- Read / Write through page table --

    #[test]
    fn write_and_read_contiguous() {
        let mm = make_mm(0x10000);
        mm.map(0x0, 0x0, PAGE_SIZE * 4, PteKind::Pitch);

        let data = [1u8, 2, 3, 4, 5, 6, 7, 8];
        mm.write(0x100, &data);

        let result = mm.get_span(0x100, 8, false);
        assert_eq!(result, data);
    }

    #[test]
    fn write_and_read_cross_page() {
        let mm = make_mm(0x10000);
        // Map two contiguous pages at VA 0x0 -> PA 0x0
        mm.map(0x0, 0x0, PAGE_SIZE * 2, PteKind::Pitch);

        // Write data that crosses a page boundary (page is 4096 bytes)
        let offset = PAGE_SIZE - 4;
        let data = [0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF, 0x11, 0x22];
        mm.write(offset, &data);

        let result = mm.get_span(offset, 8, false);
        assert_eq!(result, data);
    }

    #[test]
    fn write_and_read_non_contiguous() {
        let mm = make_mm(0x20000);
        // Map page at VA 0x0 -> PA 0x0
        mm.map(0x0, 0x0, PAGE_SIZE, PteKind::Pitch);
        // Map page at VA 0x1000 -> PA 0x10000 (non-contiguous PA)
        mm.map(0x10000, PAGE_SIZE, PAGE_SIZE, PteKind::Pitch);

        // Write data crossing the boundary
        let offset = PAGE_SIZE - 3;
        let data = [0x01, 0x02, 0x03, 0x04, 0x05, 0x06];
        mm.write(offset, &data);

        let result = mm.get_span(offset, 6, false);
        assert_eq!(result, data);
    }

    // -- IsContiguous --

    #[test]
    fn is_contiguous_true() {
        let mm = make_mm(0x10000);
        mm.map(0x0, 0x0, PAGE_SIZE * 4, PteKind::Pitch);
        assert!(mm.is_contiguous(0, PAGE_SIZE as usize * 4));
    }

    #[test]
    fn is_contiguous_false_for_gap() {
        let mm = make_mm(0x20000);
        mm.map(0x0, 0x0, PAGE_SIZE, PteKind::Pitch);
        mm.map(0x10000, PAGE_SIZE, PAGE_SIZE, PteKind::Pitch);
        assert!(!mm.is_contiguous(0, (PAGE_SIZE * 2) as usize));
    }

    #[test]
    fn is_contiguous_false_for_unmapped() {
        let mm = make_mm(4096);
        assert!(!mm.is_contiguous(0, PAGE_SIZE as usize));
    }

    // -- TranslateContiguous --

    /// Page by page definition of what `translate_contiguous` returns.
    fn translate_contiguous_by_page(mm: &MemoryManager, va: u64, size: usize) -> Option<u64> {
        let pa = mm.translate(va);
        if pa == PTE_UNMAPPED {
            return None;
        }
        let end = va + size as u64;
        let mut page = (va & !PAGE_MASK) + PAGE_SIZE;
        while page < end {
            if mm.translate(page) != pa + (page - va) {
                return None;
            }
            page += PAGE_SIZE;
        }
        Some(pa)
    }

    #[test]
    fn translate_contiguous_matches_is_contiguous_and_translate() {
        let mm = make_mm(0x40000);
        let l0_span = PT_LVL1_SIZE as u64 * PAGE_SIZE;
        // Four contiguous pages, one that is somewhere else, and a gap.
        let run = 0x10_0000;
        mm.map(0x4000, run, PAGE_SIZE * 4, PteKind::Pitch);
        mm.map(0x20000, run + PAGE_SIZE * 4, PAGE_SIZE, PteKind::Pitch);
        // Contiguous across two level 1 tables, and up to a table that is missing.
        let tables = l0_span * 3 - PAGE_SIZE * 2;
        mm.map(0x10000, tables, PAGE_SIZE * 4, PteKind::Pitch);
        let missing = l0_span * 6 - PAGE_SIZE;
        mm.map(0x30000, missing, PAGE_SIZE, PteKind::Pitch);
        // The last page of the address space.
        let last = (1u64 << ADDRESS_SPACE_BITS) - PAGE_SIZE;
        mm.map(0x31000, last, PAGE_SIZE, PteKind::Pitch);

        let page = PAGE_SIZE as usize;
        let bases = [0, run, tables, missing, last, last + PAGE_SIZE];
        for base in bases {
            for offset in [0, 1, PAGE_SIZE - 1, PAGE_SIZE, PAGE_SIZE * 3 + 0x123] {
                let va = base + offset;
                for size in [0, 1, page - 1, page, page + 1, page * 2, page * 4, page * 5] {
                    let context = format!("va {va:#x} size {size:#x}");
                    let expected = translate_contiguous_by_page(&mm, va, size);
                    let translated = mm.translate_contiguous(va, size);
                    assert_eq!(translated, expected, "{context}");
                    assert_eq!(mm.is_contiguous(va, size), expected.is_some(), "{context}");
                    if let Some(pa) = translated {
                        assert_eq!(pa, mm.translate(va), "{context}");
                    }
                }
            }
        }

        // Some of the above, spelled out.
        assert_eq!(mm.translate_contiguous(run + 0x10, page * 4), None);
        assert_eq!(
            mm.translate_contiguous(run + 0x10, page * 4 - 0x10),
            Some(0x4010)
        );
        assert_eq!(mm.translate_contiguous(tables, page * 4), Some(0x10000));
        assert_eq!(mm.translate_contiguous(missing, page + 1), None);
        assert_eq!(mm.translate_contiguous(last, page), Some(0x31000));
        assert_eq!(mm.translate_contiguous(last, page + 1), None);
        assert_eq!(mm.translate_contiguous(last, usize::MAX), None);
        // Without a size, only the address itself counts.
        assert_eq!(mm.translate_contiguous(run + 0x123, 0), Some(0x4123));
        assert_eq!(mm.translate_contiguous(run + PAGE_SIZE * 5, 0), None);
        assert_eq!(mm.translate_contiguous(u64::MAX, 0), None);
    }

    // -- Scans in chunks of a level-0 slot --

    /// Physical memory of any size with an address dependent pattern in it, that
    /// logs the address, size and tracking of every read.
    #[derive(Default)]
    struct PatternPhysical {
        reads: parking_lot::Mutex<Vec<(u64, usize, bool)>>,
    }

    impl PatternPhysical {
        /// Never zero, unlike what is read from unmapped pages.
        const fn byte(pa: u64) -> u8 {
            (pa ^ (pa >> 8) ^ (pa >> 16)) as u8 | 1
        }

        fn fill(&self, pa: u64, data: &mut [u8], tracked: bool) {
            self.reads.lock().push((pa, data.len(), tracked));
            for (pa, byte) in (pa..).zip(data) {
                *byte = Self::byte(pa);
            }
        }
    }

    impl PhysicalMemoryOps for PatternPhysical {
        fn read(&self, pa: u64, data: &mut [u8]) {
            self.fill(pa, data, false);
        }
        fn read_tracked(&self, pa: u64, data: &mut [u8]) {
            self.fill(pa, data, true);
        }
        fn get_span(&self, _pa: u64, _size: usize, _tracked: bool) -> Vec<u8> {
            unreachable!("only read in place");
        }
        fn write(&self, _pa: u64, _data: &[u8]) {}
        fn write_tracked_resource(&self, _pa: u64, _data: &[u8]) {}
        fn write_untracked(&self, _pa: u64, _data: &[u8]) {}
        fn write_with_redundancy_check(&self, _pa: u64, _data: &[u8]) -> bool {
            false
        }
        fn is_mapped(&self, _pa: u64) -> bool {
            true
        }
    }

    /// Page by page definition of the runs that `read_impl` reads, as address and
    /// size, with [`PTE_UNMAPPED`] for what is filled with zeros.
    fn read_runs_by_page(mm: &MemoryManager, va: u64, size: usize) -> Vec<(u64, usize)> {
        let mut runs: Vec<(u64, usize)> = Vec::new();
        let mut offset = 0;
        while offset < size {
            let page = va.wrapping_add(offset as u64);
            let step = (size - offset).min((PAGE_SIZE - (page & PAGE_MASK)) as usize);
            let pa = mm.translate(page);
            match runs.last_mut() {
                Some((PTE_UNMAPPED, run_size)) if pa == PTE_UNMAPPED => *run_size += step,
                Some((run_pa, run_size))
                    if *run_pa != PTE_UNMAPPED && *run_pa + *run_size as u64 == pa =>
                {
                    *run_size += step;
                }
                _ => runs.push((pa, step)),
            }
            offset += step;
        }
        runs
    }

    /// Page by page definition of what `get_mapped_size` returns, or
    /// `get_contiguous_mapped_size` if `contiguous` is set.
    fn mapped_size_by_page(mm: &MemoryManager, va: u64, max_size: u64, contiguous: bool) -> u64 {
        let end = va.wrapping_add(max_size);
        let first_pa = mm.translate(va);
        let mut page = va;
        while page < end {
            let pa = mm.translate(page);
            if pa == PTE_UNMAPPED || (contiguous && pa != first_pa + (page - va)) {
                break;
            }
            page += PAGE_SIZE - (page & PAGE_MASK);
        }
        max_size.min(page - va)
    }

    /// Compares all scans of `size` bytes at `va` with their page by page definition.
    fn check_scans(mm: &MemoryManager, physical: &PatternPhysical, va: u64, size: usize) {
        let context = format!("va {va:#x} size {size:#x}");
        let runs = read_runs_by_page(mm, va, size);
        let mut expected = Vec::with_capacity(size);
        for &(pa, run_size) in &runs {
            if pa == PTE_UNMAPPED {
                expected.resize(expected.len() + run_size, 0);
            } else {
                expected.extend((pa..).take(run_size).map(PatternPhysical::byte));
            }
        }
        for tracked in [false, true] {
            let mut data = vec![0xAA; size];
            mm.read_impl(va, &mut data, tracked);
            assert!(data == expected, "{context}");
            let mapped_runs: Vec<_> = runs
                .iter()
                .filter(|&&(pa, _)| pa != PTE_UNMAPPED)
                .map(|&(pa, run_size)| (pa, run_size, tracked))
                .collect();
            let reads = std::mem::take(&mut *physical.reads.lock());
            assert_eq!(reads, mapped_runs, "{context}");
        }

        let max_size = size as u64;
        assert_eq!(
            mm.get_mapped_size(va, max_size),
            mapped_size_by_page(mm, va, max_size, false),
            "{context}"
        );
        assert_eq!(
            mm.get_contiguous_mapped_size(va, max_size),
            mapped_size_by_page(mm, va, max_size, true),
            "{context}"
        );
        let translated = if mm.validate_address(va) {
            translate_contiguous_by_page(mm, va, size)
        } else {
            None
        };
        assert_eq!(mm.translate_contiguous(va, size), translated, "{context}");
    }

    #[test]
    fn l0_chunked_scans_match_across_l0_boundary_and_unmapped_gaps() {
        let physical = Arc::new(PatternPhysical::default());
        let mm = MemoryManager::new(Box::new(Arc::clone(&physical)));
        let map = |pa, va, pages| mm.map(pa, va, PAGE_SIZE * pages, PteKind::Pitch);

        // Contiguous across a boundary, a gap, and somewhere else after it.
        let gap = L0_SPAN * 3;
        map(0x10_0000, gap - PAGE_SIZE * 2, 4);
        map(0x20_0000, gap + PAGE_SIZE * 3, 2);
        // Mapped on both sides of a boundary, but not contiguous.
        let split = L0_SPAN * 5;
        map(0x30_0000, split - PAGE_SIZE * 2, 2);
        map(0x40_0000, split, 2);
        // The gap is right before a boundary, or right after it.
        let before = L0_SPAN * 7;
        map(0x50_0000, before - PAGE_SIZE * 2, 1);
        map(0x50_2000, before, 2);
        let after = L0_SPAN * 9;
        map(0x60_0000, after - PAGE_SIZE * 2, 2);
        map(0x60_3000, after + PAGE_SIZE, 2);
        // Up to a slot without a table, and on again right behind that.
        let missing = L0_SPAN * 11;
        map(0x70_0000, missing - PAGE_SIZE * 2, 2);
        map(0x70_2000 + L0_SPAN, missing + L0_SPAN, 2);
        assert!(mm.page_table[11].get().is_none());
        // Both ends of the address space.
        let limit = 1u64 << ADDRESS_SPACE_BITS;
        map(0x80_0000, limit - PAGE_SIZE * 2, 2);
        map(0x80_2000, 0, 2);

        let page = PAGE_SIZE as usize;
        let behind = missing + L0_SPAN;
        for boundary in [gap, split, before, after, missing, behind, limit, 0] {
            for pages_before in 0..=3 {
                for offset in [0, 1, PAGE_SIZE - 1] {
                    // Wraps around for the last one, which is outside of the space then.
                    let va = boundary.wrapping_sub(PAGE_SIZE * pages_before) + offset;
                    for pages in [0, 1, 2, 4, 6] {
                        for size in [page * pages, page * pages + 1, page * (pages + 1) - 1] {
                            check_scans(&mm, &physical, va, size);
                        }
                    }
                }
            }
        }
        // All of the slot without a table.
        let size = L0_SPAN as usize + page * 2;
        check_scans(&mm, &physical, missing - PAGE_SIZE - 0x10, size);

        // Some of the above, spelled out.
        let va = gap - PAGE_SIZE * 2;
        assert_eq!(mm.get_mapped_size(va + 0x10, L0_SPAN), PAGE_SIZE * 4 - 0x10);
        assert_eq!(mm.translate_contiguous(va, page * 4), Some(0x10_0000));
        assert_eq!(mm.translate_contiguous(va, page * 4 + 1), None);
        let va = split - PAGE_SIZE * 2;
        assert_eq!(mm.get_mapped_size(va, L0_SPAN), PAGE_SIZE * 4);
        assert_eq!(mm.get_contiguous_mapped_size(va, L0_SPAN), PAGE_SIZE * 2);
        // Whatever the size, a scan ends with the address space.
        let va = limit - PAGE_SIZE;
        let max_size = u64::MAX - va;
        assert_eq!(mm.get_mapped_size(va, max_size), PAGE_SIZE);
        assert_eq!(mm.get_contiguous_mapped_size(va, max_size), PAGE_SIZE);
        // A size that wraps around ends it before it starts.
        assert_eq!(mm.get_mapped_size(va, u64::MAX), 0);
        assert_eq!(mm.get_contiguous_mapped_size(va, u64::MAX), 0);
    }

    // -- GetPhysicalRegions --

    #[test]
    fn get_physical_regions_contiguous() {
        let mm = make_mm(0x10000);
        mm.map(0x2000, 0x0, PAGE_SIZE * 2, PteKind::Pitch);

        let mr = mm.get_physical_regions(0, PAGE_SIZE * 2);
        assert_eq!(mr.count(), 1);
        assert_eq!(mr.get_sub_range(0).address(), 0x2000);
        assert_eq!(mr.get_sub_range(0).size(), PAGE_SIZE * 2);
    }

    #[test]
    fn get_physical_regions_non_contiguous() {
        let mm = make_mm(0x20000);
        mm.map(0x0, 0x0, PAGE_SIZE, PteKind::Pitch);
        mm.map(0x10000, PAGE_SIZE, PAGE_SIZE, PteKind::Pitch);

        let mr = mm.get_physical_regions(0, PAGE_SIZE * 2);
        assert_eq!(mr.count(), 2);
        assert_eq!(mr.get_sub_range(0).address(), 0x0);
        assert_eq!(mr.get_sub_range(1).address(), 0x10000);
    }

    // -- CompareRange --

    #[test]
    fn compare_range_matches() {
        let mm = make_mm(0x10000);
        mm.map(0x2000, 0x0, PAGE_SIZE * 2, PteKind::Pitch);

        let mr = mm.get_physical_regions(0, PAGE_SIZE * 2);
        assert!(mm.compare_range(&mr, 0));
    }

    #[test]
    fn compare_range_mismatch() {
        let mm = make_mm(0x10000);
        mm.map(0x2000, 0x0, PAGE_SIZE * 2, PteKind::Pitch);

        let fake = MultiRange::single(0x5000, PAGE_SIZE * 2);
        assert!(!mm.compare_range(&fake, 0));
    }

    // -- TranslateFirstMapped --

    #[test]
    fn translate_first_mapped_found() {
        let mm = make_mm(0x10000);
        // Leave first page unmapped, map second
        mm.map(0x5000, PAGE_SIZE, PAGE_SIZE, PteKind::Pitch);

        let result = mm.translate_first_mapped(0, PAGE_SIZE * 2);
        assert_eq!(result, 0x5000);
    }

    #[test]
    fn translate_first_mapped_none() {
        let mm = make_mm(4096);
        let result = mm.translate_first_mapped(0, PAGE_SIZE * 2);
        assert_eq!(result, PTE_UNMAPPED);
    }

    // -- GetMappedSize --

    #[test]
    fn get_mapped_size_all_mapped() {
        let mm = make_mm(0x10000);
        mm.map(0x0, 0x0, PAGE_SIZE * 4, PteKind::Pitch);
        assert_eq!(mm.get_mapped_size(0, PAGE_SIZE * 4), PAGE_SIZE * 4);
    }

    #[test]
    fn get_mapped_size_partial() {
        let mm = make_mm(0x10000);
        mm.map(0x0, 0x0, PAGE_SIZE * 2, PteKind::Pitch);
        // Only 2 pages mapped, scanning 4 pages
        let result = mm.get_mapped_size(0, PAGE_SIZE * 4);
        assert_eq!(result, PAGE_SIZE * 2);
    }

    #[test]
    fn get_mapped_size_none() {
        let mm = make_mm(4096);
        assert_eq!(mm.get_mapped_size(0, PAGE_SIZE * 4), 0);
    }

    #[test]
    fn get_mapped_size_wrapped_max_size_returns_zero() {
        let mm = make_mm(0x10000);
        mm.map(0x0, 0x4000, PAGE_SIZE * 4, PteKind::Pitch);
        // `end_va = 0x1FFF < va = 0x4000` -> wrapped `max_size` wraps `va + max_size`
        // back to `0x2000 <= va`, matching C# `MemoryManager.GetMappedSize`.
        let wrapped_size = 0x1FFFu64.wrapping_sub(0x4000).wrapping_add(1);
        assert_eq!(mm.get_mapped_size(0x4000, wrapped_size), 0);
    }

    // -- GetKind --

    #[test]
    fn get_kind_returns_mapped_kind() {
        let mm = make_mm(0x10000);
        mm.map(0x0, 0x0, PAGE_SIZE, PteKind::Z24S8);
        assert_eq!(mm.get_kind(0), PteKind::Z24S8);
    }

    #[test]
    fn get_kind_returns_invalid_for_unmapped() {
        let mm = make_mm(4096);
        assert_eq!(mm.get_kind(0), PteKind::Invalid);
    }

    // -- GetSpanMapped --

    #[test]
    fn get_span_mapped_partial() {
        let mm = make_mm(0x10000);
        // Only map first page
        mm.map(0x0, 0x0, PAGE_SIZE, PteKind::Pitch);

        // Write known data
        mm.write(0, &[42u8; 32]);

        // Request more than mapped
        let result = mm.get_span_mapped(0, (PAGE_SIZE * 2) as usize, false);
        assert_eq!(result.len(), PAGE_SIZE as usize);
        assert_eq!(&result[..32], &[42u8; 32]);
    }

    #[test]
    fn get_span_mapped_empty_for_unmapped() {
        let mm = make_mm(4096);
        let result = mm.get_span_mapped(0, 1024, false);
        assert_eq!(result, [] as [u8; 0]);
    }

    // -- Unmap event handlers --

    #[test]
    fn unmap_handler_called() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicU64, Ordering};

        let called_va = Arc::new(AtomicU64::new(0));
        let called_size = Arc::new(AtomicU64::new(0));

        let va_clone = Arc::clone(&called_va);
        let size_clone = Arc::clone(&called_size);

        let mm = make_mm(0x10000);
        mm.add_unmap_handler(Box::new(move |e: &mut UnmapEventArgs| {
            va_clone.store(e.address, Ordering::SeqCst);
            size_clone.store(e.size, Ordering::SeqCst);
        }));

        mm.map(0x0, 0x0, PAGE_SIZE, PteKind::Pitch);
        mm.unmap(0x0, PAGE_SIZE);

        assert_eq!(called_va.load(Ordering::SeqCst), 0);
        assert_eq!(called_size.load(Ordering::SeqCst), PAGE_SIZE);
    }

    // -- WritableBlock impl --

    #[test]
    fn writable_block_write() {
        use ryujinx_memory::WritableBlock;

        let mm = make_mm(0x10000);
        mm.map(0x0, 0x0, PAGE_SIZE, PteKind::Pitch);

        WritableBlock::write(&mm, 0x10, &[0xAB, 0xCD]);

        let result = mm.get_span(0x10, 2, false);
        assert_eq!(result, [0xAB, 0xCD]);
    }

    // -- read_val --

    #[test]
    fn read_val_u32() {
        let mm = make_mm(0x10000);
        mm.map(0x0, 0x0, PAGE_SIZE, PteKind::Pitch);

        mm.write(0x100, &0xDEAD_BEEFu32.to_le_bytes());

        let val: u32 = unsafe { mm.read_val(0x100, false) };
        assert_eq!(val, 0xDEAD_BEEF);
    }

    // -- Remap actions --

    #[test]
    fn remap_actions_run_after_map() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};

        let ran = Arc::new(AtomicBool::new(false));
        let ran_clone = Arc::clone(&ran);

        let mm = make_mm(0x10000);
        mm.add_unmap_handler(Box::new(move |e: &mut UnmapEventArgs| {
            let ran = Arc::clone(&ran_clone);
            e.add_remap_action(move || {
                ran.store(true, Ordering::SeqCst);
            });
        }));

        // Map triggers unmap event (like C#), which queues remap action
        mm.map(0x0, 0x0, PAGE_SIZE, PteKind::Pitch);
        assert!(ran.load(Ordering::SeqCst));
    }

    // -- Counter write-backs --

    /// A counter event whose resolution and validity the test controls.
    struct TestCounterEvent {
        result: parking_lot::Mutex<Option<u64>>,
        invalid: std::sync::atomic::AtomicBool,
    }

    impl ryujinx_graphics_gal::CounterEvent for TestCounterEvent {
        fn invalid(&self) -> bool {
            self.invalid.load(std::sync::atomic::Ordering::Relaxed)
        }
        fn set_invalid(&self, value: bool) {
            self.invalid
                .store(value, std::sync::atomic::Ordering::Relaxed);
        }
        fn reserve_for_host_access(&self) -> bool {
            false
        }
        fn flush(&self) {}
        fn poll_result(&self) -> Option<u64> {
            *self.result.lock()
        }
    }

    fn test_event(result: Option<u64>, invalid: bool) -> Arc<TestCounterEvent> {
        Arc::new(TestCounterEvent {
            result: parking_lot::Mutex::new(result),
            invalid: std::sync::atomic::AtomicBool::new(invalid),
        })
    }

    #[test]
    fn counter_writeback_writes_result_and_timestamp_once_resolved() {
        let mm = make_mm(0x10000);
        mm.map(0x0, 0x0, PAGE_SIZE, PteKind::Pitch);

        let event = test_event(None, false);
        let dyn_event: Arc<dyn ryujinx_graphics_gal::CounterEvent> = Arc::clone(&event) as _;
        mm.queue_counter_writeback(0x200, dyn_event, 0xABCD);

        // In flight: a sweep writes nothing and keeps the entry.
        mm.flush_counter_writebacks();
        assert_eq!(
            unsafe { mm.read_val::<u64>(0x200, false) },
            0,
            "no write while in flight"
        );

        // Resolve it: the next sweep writes { counter, timestamp }.
        *event.result.lock() = Some(0x1234);
        mm.flush_counter_writebacks();
        assert_eq!(
            unsafe { mm.read_val::<u64>(0x200, false) },
            0x1234,
            "counter written"
        );
        assert_eq!(
            unsafe { mm.read_val::<u64>(0x208, false) },
            0xABCD,
            "timestamp written"
        );

        // Resolved entries are removed: changing the value + sweeping writes nothing.
        *event.result.lock() = Some(0x9999);
        mm.flush_counter_writebacks();
        assert_eq!(
            unsafe { mm.read_val::<u64>(0x200, false) },
            0x1234,
            "resolved entry removed; not rewritten"
        );
    }

    #[test]
    fn counter_writeback_drops_an_invalidated_counter() {
        let mm = make_mm(0x10000);
        mm.map(0x0, 0x0, PAGE_SIZE, PteKind::Pitch);

        // Resolved but invalid (its region was unmapped): dropped, never written.
        let event = test_event(Some(0x5555), true);
        let dyn_event: Arc<dyn ryujinx_graphics_gal::CounterEvent> = event as _;
        mm.queue_counter_writeback(0x200, dyn_event, 0x1);
        mm.flush_counter_writebacks();
        assert_eq!(
            unsafe { mm.read_val::<u64>(0x200, false) },
            0,
            "invalidated counter dropped without writing"
        );
    }

    #[test]
    fn counter_writeback_at_only_flushes_target_address() {
        let mm = make_mm(0x10000);
        mm.map(0x0, 0x0, PAGE_SIZE, PteKind::Pitch);

        let target = test_event(Some(0x1111), false);
        let other = test_event(Some(0x2222), false);
        mm.queue_counter_writeback(0x200, Arc::clone(&target) as _, 0xAA);
        mm.queue_counter_writeback(0x210, Arc::clone(&other) as _, 0xBB);

        let mut written = Vec::new();
        mm.flush_counter_writeback_at(0x200, |va| written.push(va));
        assert_eq!(written, [0x200]);
        assert_eq!(unsafe { mm.read_val::<u64>(0x200, false) }, 0x1111);
        assert_eq!(unsafe { mm.read_val::<u64>(0x208, false) }, 0xAA);
        assert_eq!(
            unsafe { mm.read_val::<u64>(0x210, false) },
            0,
            "unrelated pending counter must stay untouched"
        );

        // Full sweep still flushes the remaining address and clears the fast-path flag.
        mm.flush_counter_writebacks_with(|va| written.push(va));
        assert_eq!(written, [0x200, 0x210]);
        assert_eq!(unsafe { mm.read_val::<u64>(0x210, false) }, 0x2222);
        assert!(!mm.has_pending_counter_writebacks());
    }

    #[test]
    fn get_physical_regions_handles_unmapped_to_mapped_transition_without_overflow() {
        let mm = make_mm(0x10000);
        // Leave page 0 unmapped (`PTE_UNMAPPED == u64::MAX`) and map page 1 at PA 0x2000.
        mm.map(0x2000, PAGE_SIZE, PAGE_SIZE, PteKind::Pitch);
        let regions = mm.get_physical_regions(0, PAGE_SIZE * 2);
        assert_eq!(regions.count(), 2);
        assert_eq!(regions.get_sub_range(0).address(), PTE_UNMAPPED);
        assert_eq!(regions.get_sub_range(0).size(), PAGE_SIZE);
        assert_eq!(regions.get_sub_range(1).address(), 0x2000);
        assert_eq!(regions.get_sub_range(1).size(), PAGE_SIZE);
    }

    #[test]
    fn counter_writeback_if_changed_skips_unchanged_gen_and_wakes_on_bump_or_immediate() {
        let mm = make_mm(0x10000);
        mm.map(0x0, 0x0, PAGE_SIZE, PteKind::Pitch);

        let event = test_event(None, false);
        mm.queue_counter_writeback(0x200, Arc::clone(&event) as _, 0x11);

        // Initial sweep at gen=5 records last_flushed_counter_gen=5.
        let mut written = Vec::new();
        mm.flush_counter_writebacks_if_changed_with(5, |va| written.push(va));
        assert_eq!(written, [] as [u64; 0]);

        // Resolving without bumping gen keeps the lock-free skip active at gen=5.
        *event.result.lock() = Some(0x42);
        mm.flush_counter_writebacks_if_changed_with(5, |va| written.push(va));
        assert_eq!(
            written,
            [] as [u64; 0],
            "unchanged generation must skip sweep"
        );

        // Bumping gen to 6 wakes up the sweep and delivers the counter writeback.
        mm.flush_counter_writebacks_if_changed_with(6, |va| written.push(va));
        assert_eq!(written, [0x200]);
        assert_eq!(unsafe { mm.read_val::<u64>(0x200, false) }, 0x42);

        // Queuing an already-resolved immediate counter invalidates the cached gen
        // so even a sweep at the same gen=6 flushes it immediately.
        let immediate = test_event(Some(0x77), false);
        mm.queue_counter_writeback(0x210, immediate as _, 0x22);
        mm.flush_counter_writebacks_if_changed_with(6, |va| written.push(va));
        assert_eq!(written, [0x200, 0x210]);
        assert_eq!(unsafe { mm.read_val::<u64>(0x210, false) }, 0x77);
    }

    #[test]
    fn counter_writeback_pretranslated_pa_and_remap_invalidation_fallback() {
        let mm = make_mm(0x10000);
        // Map GPU VA 0x1000 -> PA 0x2000 and 0x2000 -> PA 0x3000.
        mm.map(0x2000, 0x1000, PAGE_SIZE, PteKind::Pitch);
        mm.map(0x3000, 0x2000, PAGE_SIZE, PteKind::Pitch);
        let gen0 = mm.remap_generation();

        // Fast path: pre-translated PA matches `remap_generation()`, writes directly,
        // reports `(gpu_va, pa)` in batch callback, and clears `CounterCache`.
        let ev1: Arc<dyn ryujinx_graphics_gal::CounterEvent> = test_event(Some(0x1234), false);
        mm.counter_cache()
            .add_or_update(0x1040, Some(Arc::clone(&ev1)));
        mm.queue_counter_writeback_with_pa(0x1040, 0x2040, gen0, ev1, 0xAAA, true);

        let mut batch = Vec::new();
        mm.flush_counter_writebacks_if_changed_batch(u64::MAX, |w| batch.extend_from_slice(w));
        assert_eq!(batch, [(0x1040, 0x2040)]);
        assert_eq!(unsafe { mm.read_val::<u64>(0x1040, false) }, 0x1234);
        assert_eq!(unsafe { mm.read_val::<u64>(0x1048, false) }, 0xAAA);
        assert!(!mm.counter_cache().has_live_events());

        // Remap fallback: queue with stale `(pa = 0x2080, gen0)`, then remap
        // GPU VA 0x1000 -> PA 0x4000; flush must detect changed `remap_generation`
        // and write to the NEW physical address 0x4080, not the stale 0x2080.
        let ev2: Arc<dyn ryujinx_graphics_gal::CounterEvent> = test_event(Some(0x5678), false);
        mm.queue_counter_writeback_with_pa(0x1080, 0x2080, gen0, ev2, 0xBBB, true);
        mm.map(0x4000, 0x1000, PAGE_SIZE, PteKind::Pitch);

        batch.clear();
        mm.flush_counter_writebacks_if_changed_batch(u64::MAX, |w| batch.extend_from_slice(w));
        assert_eq!(batch, [(0x1080, 0x4080)]);
        assert_eq!(unsafe { mm.read_val::<u64>(0x1080, false) }, 0x5678);
        assert_eq!(mm.physical().get_span(0x2080, 8, false), [0u8; 8]);
        assert_eq!(
            u64::from_le_bytes(mm.physical().get_span(0x4080, 8, false).try_into().unwrap()),
            0x5678
        );

        // Cross-page fallback: counter at 0x1FF8 spans pages 0x1000 (PA 0x4000) and
        // 0x2000 (PA 0x3000), writing 8 bytes to each page and reporting `PTE_UNMAPPED`.
        let gen1 = mm.remap_generation();
        let ev3: Arc<dyn ryujinx_graphics_gal::CounterEvent> = test_event(Some(0x9999), false);
        mm.queue_counter_writeback_with_pa(0x1FF8, PTE_UNMAPPED, gen1, ev3, 0xCCC, true);

        batch.clear();
        mm.flush_counter_writebacks_if_changed_batch(u64::MAX, |w| batch.extend_from_slice(w));
        assert_eq!(batch, [(0x1FF8, PTE_UNMAPPED)]);
        assert_eq!(unsafe { mm.read_val::<u64>(0x1FF8, false) }, 0x9999);
        assert_eq!(unsafe { mm.read_val::<u64>(0x2000, false) }, 0xCCC);
    }

    #[test]
    fn counter_writeback_batch_coalesces_contiguous_same_page_writes_without_bridging_gaps() {
        struct RecordingPhysical {
            mem: parking_lot::Mutex<Vec<u8>>,
            tracked_writes: Arc<parking_lot::Mutex<Vec<(u64, usize)>>>,
        }

        impl PhysicalMemoryOps for RecordingPhysical {
            fn read(&self, pa: u64, data: &mut [u8]) {
                let mem = self.mem.lock();
                let start = pa as usize;
                data.copy_from_slice(&mem[start..start + data.len()]);
            }
            fn read_tracked(&self, pa: u64, data: &mut [u8]) {
                self.read(pa, data);
            }
            fn get_span(&self, pa: u64, size: usize, _tracked: bool) -> Vec<u8> {
                let mut out = vec![0u8; size];
                self.read(pa, &mut out);
                out
            }
            fn write(&self, pa: u64, data: &[u8]) {
                self.write_tracked_resource(pa, data);
            }
            fn write_tracked_resource(&self, pa: u64, data: &[u8]) {
                self.tracked_writes.lock().push((pa, data.len()));
                self.write_untracked(pa, data);
            }
            fn write_untracked(&self, pa: u64, data: &[u8]) {
                let mut mem = self.mem.lock();
                let start = pa as usize;
                mem[start..start + data.len()].copy_from_slice(data);
            }
            fn write_with_redundancy_check(&self, pa: u64, data: &[u8]) -> bool {
                self.write_tracked_resource(pa, data);
                true
            }
            fn is_mapped(&self, _pa: u64) -> bool {
                true
            }
        }

        let tracked_writes = Arc::new(parking_lot::Mutex::new(Vec::new()));
        let mm = MemoryManager::new(Box::new(RecordingPhysical {
            mem: parking_lot::Mutex::new(vec![0u8; 0x10000]),
            tracked_writes: Arc::clone(&tracked_writes),
        }));
        mm.map(0x2000, 0x1000, PAGE_SIZE * 2, PteKind::Pitch);
        let remap_gen = mm.remap_generation();

        // Queue 3 contiguous 16-byte counters on page 0x2000 (out of order: 0x20, 0x00, 0x10)
        // plus a gapped counter at 0x2050 and a next-page counter at 0x3000.
        for &(va, pa, val, ticks) in &[
            (0x1020u64, 0x2020u64, 0x33u64, 0x300u64),
            (0x1000, 0x2000, 0x11, 0x100),
            (0x1010, 0x2010, 0x22, 0x200),
            (0x1050, 0x2050, 0x44, 0x400),
            (0x2000, 0x3000, 0x55, 0x500),
        ] {
            let ev: Arc<dyn ryujinx_graphics_gal::CounterEvent> = test_event(Some(val), false);
            mm.queue_counter_writeback_with_pa(va, pa, remap_gen, ev, ticks, true);
        }

        let mut batch = Vec::new();
        mm.flush_counter_writebacks_if_changed_batch(u64::MAX, |w| batch.extend_from_slice(w));
        assert_eq!(batch.len(), 5);
        // 3 contiguous counters at 0x2000..0x2030 coalesced into ONE 48-byte tracked write;
        // gap [0x2030, 0x2050) is NOT bridged; next page 0x3000 is separate.
        assert_eq!(
            *tracked_writes.lock(),
            vec![(0x2000, 48), (0x2050, 16), (0x3000, 16)]
        );
        assert_eq!(unsafe { mm.read_val::<u64>(0x1000, false) }, 0x11);
        assert_eq!(unsafe { mm.read_val::<u64>(0x1008, false) }, 0x100);
        assert_eq!(unsafe { mm.read_val::<u64>(0x1010, false) }, 0x22);
        assert_eq!(unsafe { mm.read_val::<u64>(0x1018, false) }, 0x200);
        assert_eq!(unsafe { mm.read_val::<u64>(0x1020, false) }, 0x33);
        assert_eq!(unsafe { mm.read_val::<u64>(0x1028, false) }, 0x300);
        assert_eq!(unsafe { mm.read_val::<u64>(0x1050, false) }, 0x44);
        assert_eq!(unsafe { mm.read_val::<u64>(0x2000, false) }, 0x55);
    }

    #[test]
    fn dense_counter_writebacks_preserve_replace_cancel_and_swap_remove_indices() {
        let mm = make_mm(0x10000);
        mm.map(0x2000, 0x1000, PAGE_SIZE, PteKind::Pitch);

        mm.queue_counter_writeback(0x1000, test_event(None, false), 1);
        mm.queue_counter_writeback(0x1010, test_event(Some(0x11), false), 2);
        mm.queue_counter_writeback(0x1020, test_event(None, false), 3);
        // Replace 0x1020 in place with a resolved event.
        mm.queue_counter_writeback(0x1020, test_event(Some(0x33), false), 4);
        // Cancel 0x1000 (index 0) -> swap-moves tail `0x1020` into index 0.
        mm.cancel_counter_writeback(0x1000);

        // Point flush on the swap-moved `0x1020` must still find it in O(1).
        let mut flushed = Vec::new();
        mm.flush_counter_writeback_at(0x1020, |va| flushed.push(va));
        assert_eq!(flushed, vec![0x1020]);
        assert_eq!(unsafe { mm.read_val::<u64>(0x1020, false) }, 0x33);
        assert_eq!(unsafe { mm.read_val::<u64>(0x1028, false) }, 4);

        // Batch flush drains remaining `0x1010` and clears `has_pending_counter_writebacks`.
        let mut batch = Vec::new();
        mm.flush_counter_writebacks_if_changed_batch(u64::MAX, |w| batch.extend_from_slice(w));
        assert_eq!(batch.len(), 1);
        assert_eq!(batch[0].0, 0x1010);
        assert!(!mm.has_pending_counter_writebacks());
    }

    #[test]
    fn counter_writeback_uses_untracked_write_only_on_untracked_pages() {
        struct SplitTrackingPhysical {
            mem: parking_lot::Mutex<Vec<u8>>,
            tracked_page: u64,
            tracked_writes: Arc<parking_lot::Mutex<Vec<(u64, usize)>>>,
            untracked_writes: Arc<parking_lot::Mutex<Vec<(u64, usize)>>>,
        }

        impl PhysicalMemoryOps for SplitTrackingPhysical {
            fn read(&self, pa: u64, data: &mut [u8]) {
                let mem = self.mem.lock();
                let start = pa as usize;
                data.copy_from_slice(&mem[start..start + data.len()]);
            }
            fn read_tracked(&self, pa: u64, data: &mut [u8]) {
                self.read(pa, data);
            }
            fn get_span(&self, pa: u64, size: usize, _tracked: bool) -> Vec<u8> {
                let mut out = vec![0u8; size];
                self.read(pa, &mut out);
                out
            }
            fn write(&self, pa: u64, data: &[u8]) {
                self.write_tracked_resource(pa, data);
            }
            fn write_tracked_resource(&self, pa: u64, data: &[u8]) {
                self.tracked_writes.lock().push((pa, data.len()));
                let mut mem = self.mem.lock();
                let start = pa as usize;
                mem[start..start + data.len()].copy_from_slice(data);
            }
            fn write_untracked(&self, pa: u64, data: &[u8]) {
                self.untracked_writes.lock().push((pa, data.len()));
                let mut mem = self.mem.lock();
                let start = pa as usize;
                mem[start..start + data.len()].copy_from_slice(data);
            }
            fn write_with_redundancy_check(&self, pa: u64, data: &[u8]) -> bool {
                self.write_tracked_resource(pa, data);
                true
            }
            fn is_mapped(&self, _pa: u64) -> bool {
                true
            }
            fn has_host_tracked_page(&self, pa: u64) -> bool {
                (pa & !PAGE_MASK) == self.tracked_page
            }
        }

        let tracked_writes = Arc::new(parking_lot::Mutex::new(Vec::new()));
        let untracked_writes = Arc::new(parking_lot::Mutex::new(Vec::new()));
        let mm = MemoryManager::new(Box::new(SplitTrackingPhysical {
            mem: parking_lot::Mutex::new(vec![0u8; 0x10000]),
            tracked_page: 0x2000,
            tracked_writes: Arc::clone(&tracked_writes),
            untracked_writes: Arc::clone(&untracked_writes),
        }));
        // Page 0x1000 -> tracked PA 0x2000; page 0x2000 -> untracked PA 0x3000.
        mm.map(0x2000, 0x1000, PAGE_SIZE * 2, PteKind::Pitch);
        let remap_gen = mm.remap_generation();

        // Single-entry untracked writeback uses `write_untracked` directly.
        let single_ev: Arc<dyn ryujinx_graphics_gal::CounterEvent> = test_event(Some(0x77), false);
        mm.queue_counter_writeback_with_pa(0x2040, 0x3040, remap_gen, single_ev, 0x700, true);
        let mut batch = Vec::new();
        mm.flush_counter_writebacks_if_changed_batch(u64::MAX, |w| batch.extend_from_slice(w));
        assert_eq!(batch, [(0x2040, 0x3040)]);
        assert_eq!(*tracked_writes.lock(), [] as [(u64, usize); 0]);
        assert_eq!(*untracked_writes.lock(), [(0x3040, 16)]);
        assert_eq!(unsafe { mm.read_val::<u64>(0x2040, false) }, 0x77);
        assert_eq!(unsafe { mm.read_val::<u64>(0x2048, false) }, 0x700);

        tracked_writes.lock().clear();
        untracked_writes.lock().clear();

        // Multi-entry batch: tracked page routes through `write_tracked_resource`
        // (coalescing contiguous spans) while untracked page uses `write_untracked`.
        for &(va, pa, val, ticks) in &[
            (0x1000u64, 0x2000u64, 0x11u64, 0x100u64),
            (0x1010, 0x2010, 0x22, 0x200),
            (0x2000, 0x3000, 0x33, 0x300),
            (0x2020, 0x3020, 0x44, 0x400),
        ] {
            let ev: Arc<dyn ryujinx_graphics_gal::CounterEvent> = test_event(Some(val), false);
            mm.queue_counter_writeback_with_pa(va, pa, remap_gen, ev, ticks, true);
        }
        batch.clear();
        mm.flush_counter_writebacks_if_changed_batch(u64::MAX, |w| batch.extend_from_slice(w));
        assert_eq!(batch.len(), 4);
        assert_eq!(*tracked_writes.lock(), [(0x2000, 32)]);
        {
            let mut untracked = untracked_writes.lock();
            untracked.sort_by_key(|&(pa, _)| pa);
            assert_eq!(*untracked, [(0x3000, 16), (0x3020, 16)]);
        }
        assert_eq!(unsafe { mm.read_val::<u64>(0x1000, false) }, 0x11);
        assert_eq!(unsafe { mm.read_val::<u64>(0x1010, false) }, 0x22);
        assert_eq!(unsafe { mm.read_val::<u64>(0x2000, false) }, 0x33);
        assert_eq!(unsafe { mm.read_val::<u64>(0x2020, false) }, 0x44);

        // Contiguous untracked writes on page 0x3000 (out of order) plus an
        // adjacent page-boundary write on 0x4000 coalesce into one 48-byte
        // `write_report_pa` call on 0x3000 and one 16-byte call on 0x4000
        // without crossing the 4 KiB page boundary.
        tracked_writes.lock().clear();
        untracked_writes.lock().clear();
        mm.map(0x4000, 0x3000, PAGE_SIZE, PteKind::Pitch);
        let remap_gen2 = mm.remap_generation();
        for &(va, pa, val, ticks) in &[
            (0x2FF0u64, 0x3FF0u64, 0xCCu64, 0xC00u64),
            (0x2FD0, 0x3FD0, 0xAA, 0xA00),
            (0x2FE0, 0x3FE0, 0xBB, 0xB00),
            (0x3000, 0x4000, 0xDD, 0xD00),
        ] {
            let ev: Arc<dyn ryujinx_graphics_gal::CounterEvent> = test_event(Some(val), false);
            mm.queue_counter_writeback_with_pa(va, pa, remap_gen2, ev, ticks, true);
        }
        batch.clear();
        mm.flush_counter_writebacks_if_changed_batch(u64::MAX, |w| batch.extend_from_slice(w));
        assert_eq!(batch.len(), 4);
        assert_eq!(*tracked_writes.lock(), [] as [(u64, usize); 0]);
        assert_eq!(*untracked_writes.lock(), [(0x3FD0, 48), (0x4000, 16)]);
        assert_eq!(unsafe { mm.read_val::<u64>(0x2FD0, false) }, 0xAA);
        assert_eq!(unsafe { mm.read_val::<u64>(0x2FE0, false) }, 0xBB);
        assert_eq!(unsafe { mm.read_val::<u64>(0x2FF0, false) }, 0xCC);
        assert_eq!(unsafe { mm.read_val::<u64>(0x3000, false) }, 0xDD);

        // Partial overlap on an untracked page: report at `0x2008` followed by
        // `0x2000` must preserve chronological write order so the later report's
        // timestamp wins at `0x2008..0x2010` while the earlier report's timestamp
        // remains intact at `0x2010..0x2018`.
        untracked_writes.lock().clear();
        let ev_first: Arc<dyn ryujinx_graphics_gal::CounterEvent> = test_event(Some(0x1111), false);
        let ev_second: Arc<dyn ryujinx_graphics_gal::CounterEvent> =
            test_event(Some(0x2222), false);
        mm.queue_counter_writeback_with_pa(0x2008, 0x3008, remap_gen2, ev_first, 0xAAAA, true);
        mm.queue_counter_writeback_with_pa(0x2000, 0x3000, remap_gen2, ev_second, 0xBBBB, true);
        batch.clear();
        mm.flush_counter_writebacks_if_changed_batch(u64::MAX, |w| batch.extend_from_slice(w));
        assert_eq!(batch.len(), 2);
        assert_eq!(*untracked_writes.lock(), [(0x3000, 24)]);
        assert_eq!(unsafe { mm.read_val::<u64>(0x2000, false) }, 0x2222);
        assert_eq!(unsafe { mm.read_val::<u64>(0x2008, false) }, 0xBBBB);
        assert_eq!(unsafe { mm.read_val::<u64>(0x2010, false) }, 0xAAAA);

        // Same partial-overlap chronological order invariant on a tracked page.
        tracked_writes.lock().clear();
        untracked_writes.lock().clear();
        let ev_t1: Arc<dyn ryujinx_graphics_gal::CounterEvent> = test_event(Some(0x3333), false);
        let ev_t2: Arc<dyn ryujinx_graphics_gal::CounterEvent> = test_event(Some(0x4444), false);
        mm.queue_counter_writeback_with_pa(0x1008, 0x2008, remap_gen2, ev_t1, 0xCCCC, true);
        mm.queue_counter_writeback_with_pa(0x1000, 0x2000, remap_gen2, ev_t2, 0xDDDD, true);
        batch.clear();
        mm.flush_counter_writebacks_if_changed_batch(u64::MAX, |w| batch.extend_from_slice(w));
        assert_eq!(batch.len(), 2);
        assert_eq!(unsafe { mm.read_val::<u64>(0x1000, false) }, 0x4444);
        assert_eq!(unsafe { mm.read_val::<u64>(0x1008, false) }, 0xDDDD);
        assert_eq!(unsafe { mm.read_val::<u64>(0x1010, false) }, 0xCCCC);
    }

    #[test]
    fn l0_chunked_map_and_sparse_unmap_skips_unallocated_l0_tables() {
        let mm = make_mm(0x10000);
        // Map 2 pages straddling the L0 boundary between slot 0 and slot 1.
        let cross_va = super::L0_SPAN - PAGE_SIZE;
        mm.map(0x2000, cross_va, PAGE_SIZE * 2, PteKind::Pitch);
        assert_eq!(mm.translate(cross_va), 0x2000);
        assert_eq!(mm.translate(super::L0_SPAN), 0x3000);
        assert!(mm.page_table[0].get().is_some());
        assert!(mm.page_table[1].get().is_some());
        assert!(mm.page_table[2].get().is_none());
        let g0 = mm.l0_generation(0);
        let g1 = mm.l0_generation(1);
        assert!(g0 > 0);
        assert!(g1 > 0);

        // Unmap a 1 GiB sparse span covering L0 slots 0..16: slots 0 and 1
        // clear in place while untouched slots 2..16 allocate ZERO L1 tables.
        mm.unmap(0, super::L0_SPAN * 16);
        assert_eq!(mm.translate(cross_va), PTE_UNMAPPED);
        assert_eq!(mm.translate(super::L0_SPAN), PTE_UNMAPPED);
        assert!(mm.l0_generation(0) > g0);
        assert!(mm.l0_generation(1) > g1);
        for l0 in 2..16 {
            assert!(
                mm.page_table[l0].get().is_none(),
                "sparse unmap must not allocate L1 table for empty L0 slot {l0}"
            );
            assert_eq!(mm.l0_generation(l0), 0);
        }
    }

    #[test]
    fn single_pass_unmap_collects_regions_and_skips_empty_gen_bumps() {
        use std::sync::Arc;

        let mm = make_mm(0x10000);
        let observed: Arc<parking_lot::Mutex<Vec<Option<MultiRange>>>> =
            Arc::new(parking_lot::Mutex::new(Vec::new()));
        let obs_clone = Arc::clone(&observed);
        mm.add_unmap_regions_handler(Box::new(move |_e, regions| {
            obs_clone.lock().push(regions);
        }));

        // Mapping into empty space reports `None` old regions.
        mm.map(0x2000, 0x1000, PAGE_SIZE * 2, PteKind::Pitch);
        assert_eq!(observed.lock().len(), 1);
        assert!(observed.lock()[0].is_none());

        // Single-pass unmap clears PTEs, bumps `remap_generation`, and reports
        // the exact previously mapped `[0x2000..0x4000)` span.
        let gen_before = mm.remap_generation();
        let l0_before = mm.l0_generation(0);
        mm.unmap(0x1000, PAGE_SIZE * 2);
        assert!(mm.remap_generation() > gen_before);
        assert!(mm.l0_generation(0) > l0_before);
        assert_eq!(mm.translate(0x1000), PTE_UNMAPPED);
        assert_eq!(mm.translate(0x2000), PTE_UNMAPPED);
        assert_eq!(
            observed.lock()[1],
            Some(MultiRange::single(0x2000, PAGE_SIZE * 2))
        );

        // Unmapping an already-unmapped range in an allocated L0 table reports
        // `None` and avoids redundant `l0_generations` / `remap_generation` bumps.
        let gen_after = mm.remap_generation();
        let l0_after = mm.l0_generation(0);
        mm.unmap(0x1000, PAGE_SIZE * 2);
        assert_eq!(mm.remap_generation(), gen_after);
        assert_eq!(mm.l0_generation(0), l0_after);
        assert!(observed.lock()[2].is_none());
    }
}
