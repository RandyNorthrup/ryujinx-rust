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

use std::sync::Arc;
use std::sync::atomic::AtomicU64;

use ryujinx_memory::range::{AddressRange, MemoryRange, MultiRange};
use ryujinx_memory::tracking::RegionHandle;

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

    /// Write data to physical memory without write tracking.
    fn write_untracked(&self, pa: u64, data: &[u8]);

    /// Write data, returning `true` if the data actually changed.
    fn write_with_redundancy_check(&self, pa: u64, data: &[u8]) -> bool;

    /// Check if a physical address is mapped.
    fn is_mapped(&self, pa: u64) -> bool;

    /// Optional unprotected linear DRAM host backing `(ptr, size)` for zero-copy
    /// `VK_EXT_external_memory_host` GPU BDA import.
    fn backing_host_info(&self) -> Option<(usize, usize)> {
        None
    }

    /// Optional lock-free translation of guest CPU VA (`pa`) -> linear DRAM backing offset.
    fn translate_to_backing_pa(&self, _pa: u64) -> Option<u64> {
        None
    }

    /// Ensures a linear DRAM backing slice is OS-committed for external GPU import.
    fn commit_backing_range(&self, _backing_offset: usize, _len: usize) -> bool {
        false
    }

    /// Optionally starts tracking writes to guest code in `[pa, pa + size)`.
    ///
    /// Every write then either dirties the returned handle or advances
    /// [`Self::untracked_write_generation`].
    fn begin_code_tracking(&self, _pa: u64, _size: u64) -> Option<RegionHandle> {
        None
    }

    /// Generation of writes to tracked guest code that bypassed its handles.
    fn untracked_write_generation(&self) -> u64 {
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
    fn write_untracked(&self, pa: u64, data: &[u8]) {
        (**self).write_untracked(pa, data);
    }
    fn write_with_redundancy_check(&self, pa: u64, data: &[u8]) -> bool {
        (**self).write_with_redundancy_check(pa, data)
    }
    fn is_mapped(&self, pa: u64) -> bool {
        (**self).is_mapped(pa)
    }
    fn backing_host_info(&self) -> Option<(usize, usize)> {
        (**self).backing_host_info()
    }
    fn translate_to_backing_pa(&self, pa: u64) -> Option<u64> {
        (**self).translate_to_backing_pa(pa)
    }
    fn commit_backing_range(&self, backing_offset: usize, len: usize) -> bool {
        (**self).commit_backing_range(backing_offset, len)
    }
    fn begin_code_tracking(&self, pa: u64, size: u64) -> Option<RegionHandle> {
        (**self).begin_code_tracking(pa, size)
    }
    fn untracked_write_generation(&self) -> u64 {
        (**self).untracked_write_generation()
    }
}

// ---------------------------------------------------------------------------
// Unmap event handler type
// ---------------------------------------------------------------------------

/// Callback invoked when GPU virtual memory is unmapped.
pub type UnmapHandler = Box<dyn Fn(&mut UnmapEventArgs) + Send + Sync>;

// ---------------------------------------------------------------------------
// MemoryManager
// ---------------------------------------------------------------------------

/// GPU memory manager with a 2-level page table.
///
/// Translates 40-bit GPU virtual addresses to CPU physical addresses.
/// Implements the `WritableBlock` trait from `ryujinx-memory` for GPU VA
/// write access.
pub struct MemoryManager {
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
    /// Counter events cache, keyed by GPU virtual address.
    counter_cache: super::counter_cache::CounterCache,
    /// Pending GPU-counter write-backs: results to write to guest memory once
    /// the GPU finishes counting. See [`flush_counter_writebacks`](Self::flush_counter_writebacks).
    counter_writebacks: parking_lot::Mutex<Vec<PendingCounterWrite>>,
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

/// A GPU counter result waiting to be written back to guest memory.
///
/// The Rust equivalent of C# `SemaphoreUpdater.ReportCounter`'s `resultHandler`
/// closure (which captures the GPU VA, the report-time timestamp, the counter
/// event, and the channel's memory manager). Here the memory manager owns the
/// list and writes to itself, so no separate memory handle is captured.
struct PendingCounterWrite {
    /// Guest GPU virtual address to write the `CounterData` to.
    gpu_va: u64,
    /// The counter event whose result this write delivers.
    event: Arc<dyn ryujinx_graphics_gal::CounterEvent>,
    /// The GPU timestamp captured when the counter was reported.
    ticks: u64,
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
            physical,
            page_table,
            map_lock: parking_lot::Mutex::new(()),
            unmap_handlers: parking_lot::Mutex::new(Vec::new()),
            counter_cache: super::counter_cache::CounterCache::new(),
            counter_writebacks: parking_lot::Mutex::new(Vec::new()),
            remap_generation: AtomicU64::new(0),
            l0_generations,
            report_pools_64k: parking_lot::RwLock::new(std::collections::HashSet::new()),
            has_report_pools: std::sync::atomic::AtomicBool::new(false),
        }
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

    /// Queues a GPU-counter result to be written back to `gpu_va` once the GPU
    /// finishes counting. `ticks` is the GPU timestamp captured at report time.
    ///
    /// The actual write happens in [`flush_counter_writebacks`](Self::flush_counter_writebacks).
    /// Mirrors C# `SemaphoreUpdater.ReportCounter` registering its `resultHandler`.
    pub fn queue_counter_writeback(
        &self,
        gpu_va: u64,
        event: Arc<dyn ryujinx_graphics_gal::CounterEvent>,
        ticks: u64,
    ) {
        self.counter_writebacks.lock().push(PendingCounterWrite {
            gpu_va,
            event,
            ticks,
        });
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

    /// Flushes resolved counter writebacks into guest memory, invoking
    /// `on_write(gpu_va)` for each 16-byte counter record actually written.
    pub fn flush_counter_writebacks_with<F: FnMut(u64)>(&self, mut on_write: F) {
        self.counter_writebacks.lock().retain(|p| {
            if p.event.invalid() {
                // The counter's memory region was unmapped; drop without writing.
                return false;
            }
            let Some(result) = p.event.poll_result() else {
                // Still in flight -- keep it for a later sweep.
                return true;
            };
            // CounterData: { counter: u64, timestamp: u64 } as little-endian
            // bytes (matches the `#[repr(C)]` struct the Payload path writes).
            let mut bytes = [0u8; 16];
            bytes[..8].copy_from_slice(&result.to_le_bytes());
            bytes[8..].copy_from_slice(&p.ticks.to_le_bytes());
            self.write(p.gpu_va, &bytes);
            on_write(p.gpu_va);
            false
        });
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
        if self.is_contiguous(va, data.len()) {
            let pa = self.translate(va);
            if pa == PTE_UNMAPPED {
                data.fill(0);
            } else if tracked {
                self.physical.read_tracked(pa, data);
            } else {
                self.physical.read(pa, data);
            }
        } else {
            self.read_impl(va, data, tracked);
        }
    }

    /// Gets a span of data from GPU mapped memory.
    #[must_use]
    pub fn get_span(&self, va: u64, size: usize, tracked: bool) -> Vec<u8> {
        if self.is_contiguous(va, size) {
            self.physical.get_span(self.translate(va), size, tracked)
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
    fn read_impl(&self, va: u64, data: &mut [u8], tracked: bool) {
        if data.is_empty() {
            return;
        }

        let mut offset = 0usize;
        while offset < data.len() {
            let cur_va = va + offset as u64;
            let page_off = cur_va & PAGE_MASK;
            let first_chunk = (data.len() - offset).min((PAGE_SIZE - page_off) as usize);
            let run_pa = self.translate(cur_va);
            if run_pa == PTE_UNMAPPED {
                data[offset..offset + first_chunk].fill(0);
                offset += first_chunk;
                continue;
            }
            let mut run_len = first_chunk;
            let mut expected_pa = run_pa + first_chunk as u64;
            while offset + run_len < data.len() {
                let next_va = va + (offset + run_len) as u64;
                let next_pa = self.translate(next_va);
                if next_pa != expected_pa {
                    break;
                }
                let step = (data.len() - (offset + run_len)).min(PAGE_SIZE as usize);
                run_len += step;
                expected_pa += step as u64;
            }
            if tracked {
                self.physical
                    .read_tracked(run_pa, &mut data[offset..offset + run_len]);
            } else {
                self.physical
                    .read(run_pa, &mut data[offset..offset + run_len]);
            }
            offset += run_len;
        }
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
        if self.is_contiguous(va, data.len()) {
            let pa = self.translate(va);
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
        for handler in self.unmap_handlers.lock().iter() {
            handler(&mut e);
        }

        let mut offset = 0u64;
        while offset < size {
            self.set_pte(va + offset, pack_pte(pa + offset, kind));
            offset += PAGE_SIZE;
        }
        if size > 0 {
            let start_l0 = ((va >> PT_LVL0_BIT) & PT_LVL0_MASK) as usize;
            let end_l0 = (((va.saturating_add(size - 1)) >> PT_LVL0_BIT) & PT_LVL0_MASK) as usize;
            for l0 in start_l0..=end_l0.min(PT_LVL0_SIZE - 1) {
                self.l0_generations[l0].fetch_add(1, std::sync::atomic::Ordering::Release);
            }
        }
        self.remap_generation
            .fetch_add(1, std::sync::atomic::Ordering::Release);

        run_remap_actions(e);
    }

    /// Unmaps a range of GPU virtual addresses. Serialized like
    /// [`map`](Self::map).
    pub fn unmap(&self, va: u64, size: u64) {
        let _guard = self.map_lock.lock();
        let mut e = UnmapEventArgs::new(va, size);
        for handler in self.unmap_handlers.lock().iter() {
            handler(&mut e);
        }

        let mut offset = 0u64;
        while offset < size {
            self.set_pte(va + offset, PTE_UNMAPPED);
            offset += PAGE_SIZE;
        }
        if size > 0 {
            let start_l0 = ((va >> PT_LVL0_BIT) & PT_LVL0_MASK) as usize;
            let end_l0 = (((va.saturating_add(size - 1)) >> PT_LVL0_BIT) & PT_LVL0_MASK) as usize;
            for l0 in start_l0..=end_l0.min(PT_LVL0_SIZE - 1) {
                self.l0_generations[l0].fetch_add(1, std::sync::atomic::Ordering::Release);
            }
        }
        self.remap_generation
            .fetch_add(1, std::sync::atomic::Ordering::Release);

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
        if !self.validate_address(va) {
            return false;
        }
        let first_pte = self.get_pte(va);
        if first_pte == PTE_UNMAPPED {
            return false;
        }
        if size == 0 {
            return true;
        }
        let end_va = va.saturating_add(size as u64);
        if end_va > (1u64 << ADDRESS_SPACE_BITS) {
            return false;
        }
        let mut expected_pa = unpack_pa_from_pte(first_pte);
        let mut cur = (va & !PAGE_MASK).saturating_add(PAGE_SIZE);
        while cur < end_va {
            let l0 = ((cur >> PT_LVL0_BIT) & PT_LVL0_MASK) as usize;
            let Some(table) = self.page_table[l0].get() else {
                return false;
            };
            let start_l1 = ((cur >> PT_LVL1_BIT) & PT_LVL1_MASK) as usize;
            let l0_end = ((l0 as u64) + 1) << PT_LVL0_BIT;
            let chunk_end = end_va.min(l0_end);
            let pages = ((chunk_end - cur + PAGE_MASK) >> PT_LVL1_BIT) as usize;
            for entry in &table[start_l1..start_l1 + pages] {
                let pte = entry.load(std::sync::atomic::Ordering::Acquire);
                expected_pa = expected_pa.wrapping_add(PAGE_SIZE);
                if pte == PTE_UNMAPPED || unpack_pa_from_pte(pte) != expected_pa {
                    return false;
                }
            }
            cur = chunk_end;
        }
        true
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

        let start_va = va;
        // Match C# `MemoryManager.GetMappedSize` unchecked `ulong endVa = va + maxSize`:
        // when `max_size` comes from a wrapped `end_address - address + 1` where
        // `end_address < address`, `va.wrapping_add(max_size)` wraps back to
        // `end_address + 1 <= va`, terminating the scan at 0 instead of allocating
        // gigabytes of contiguous guest memory.
        let end_va = va.wrapping_add(max_size).min(1u64 << ADDRESS_SPACE_BITS);
        let mut cur = va;
        let mut pte = self.get_pte(cur);

        while pte != PTE_UNMAPPED && cur < end_va {
            cur += PAGE_SIZE - (cur & PAGE_MASK);
            if cur >= end_va || !self.validate_address(cur) {
                break;
            }
            pte = self.get_pte(cur);
        }

        max_size.min(cur.saturating_sub(start_va))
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

        let start_va = va;
        let end_va = va.wrapping_add(max_size).min(1u64 << ADDRESS_SPACE_BITS);
        let mut cur = va;
        let mut pte = self.get_pte(cur);
        if pte == PTE_UNMAPPED || cur >= end_va {
            return 0;
        }

        let mut expected_pa = unpack_pa_from_pte(pte);
        loop {
            cur += PAGE_SIZE - (cur & PAGE_MASK);
            if cur >= end_va || !self.validate_address(cur) {
                break;
            }
            pte = self.get_pte(cur);
            expected_pa = expected_pa.wrapping_add(PAGE_SIZE);
            if pte == PTE_UNMAPPED || unpack_pa_from_pte(pte) != expected_pa {
                break;
            }
        }

        max_size.min(cur.saturating_sub(start_va))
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

    /// Sets the page table entry for a GPU virtual address (C#
    /// `Volatile.Write`; the level-1 table is created once on first use).
    fn set_pte(&self, va: u64, pte: u64) {
        let l0 = ((va >> PT_LVL0_BIT) & PT_LVL0_MASK) as usize;
        let l1 = ((va >> PT_LVL1_BIT) & PT_LVL1_MASK) as usize;

        let table = self.page_table[l0].get_or_init(|| {
            (0..PT_LVL1_SIZE)
                .map(|_| AtomicU64::new(PTE_UNMAPPED))
                .collect()
        });
        table[l1].store(pte, std::sync::atomic::Ordering::Release);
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
}
