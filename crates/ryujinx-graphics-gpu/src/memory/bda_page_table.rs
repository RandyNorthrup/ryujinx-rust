// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! GPU-resident 2-level Guest-VA -> Host-`VkDeviceAddress` page table for
//! `PhysicalStorageBuffer64` raw global memory accesses.
//!
//! Mirrors [`MemoryManager`]'s 40-bit `14 + 14 + 12` page-table geometry:
//! - Level 1 directory (`16,384 * u64` = 128 KiB): `l1[guest_va >> 26]` holds the
//!   64-bit host `VkDeviceAddress` of that 64 MiB region's Level 2 table (`0` if unmapped).
//! - Level 2 table (`16,384 * u64` = 128 KiB per active 64 MiB VA region):
//!   `l2[(guest_va >> 12) & 0x3FFF]` holds the 64-bit host `VkDeviceAddress` of
//!   that 4 KiB page inside its backing host `VkBuffer` (`0` if unmapped).
//!
//! Updates are strictly incremental per 64 MiB L0 slot using
//! [`MemoryManager::l0_generation`]: remapping a buffer only touches the 1–2
//! affected L0 slots, and [`BufferCache`] creations/merges overlay directly onto
//! cached per-L0 base slab tables without rescanning GPU page tables.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use ryujinx_graphics_gal::enums::BufferAccess;
use ryujinx_graphics_gal::{BufferHandle, Renderer};

use super::buffer::Buffer;
use super::buffer_cache::BufferCache;
use super::memory_manager::{MemoryManager, PAGE_SIZE, PhysicalMemoryOps};
use super::{BufferStage, PteKind};

/// Entries in the Level-1 directory (top 14 bits of 40-bit GPU VA, 64 MiB per slot).
const L0_ENTRIES: usize = 1 << 14;
/// Entries in each Level-2 table (middle 14 bits of 40-bit GPU VA, 4 KiB per slot).
const L1_ENTRIES: usize = 1 << 14;
/// Byte size of one L1 or L2 table buffer (`16,384 * 8 = 128 KiB`).
const TABLE_BYTES: i32 = (L1_ENTRIES * 8) as i32;
/// Granularity of zero-copy `VK_EXT_external_memory_host` DRAM slabs (4 MiB).
/// Finer than 16 MiB so Windows WDDM `MmProbeAndLockPages` does not pin huge
/// untouched surrounding regions for sparse Switch 2 allocations.
const HOST_SLAB_BYTES: usize = 4 * 1024 * 1024;
/// Maximum size of one fallback auto-created backing chunk when host import is unavailable.
const AUTO_CHUNK_BYTES: u64 = 16 * 1024 * 1024;
/// Safety ceiling on fallback auto-created backing bytes when host import is unavailable (1 GiB).
const AUTO_TOTAL_CAP_BYTES: u64 = 1024 * 1024 * 1024;
/// Ampere / Switch 2 unified generic memory kind (`NV_MMU_PTE_KIND_GENERIC_MEMORY`).
const AMPERE_GENERIC_KIND: u8 = 0x06;
/// Switch 2 `gsv-kuser` sparse heap mapping kind.
const SWITCH2_GSV_SPARSE_KIND: u8 = 0x01;
/// Host-slab threshold above which periodic `TextureCache` block-linear eviction runs
/// (`192 * 4 MiB = 768 MiB` pinned slab cap instead of 3.58 GiB).
const TEX_EVICT_SLAB_THRESHOLD: usize = 192;
/// Initial `tex_gen` delta between periodic block-linear slab eviction sweeps
/// (backs off exponentially up to 4096 when a sweep frees 0 slabs).
const TEX_EVICT_GEN_INTERVAL: u64 = 64;
/// Maximum backed-off `tex_gen` delta between eviction sweeps when none free slabs.
const TEX_EVICT_GEN_MAX_INTERVAL: u64 = 4096;

struct L2Table {
    handle: BufferHandle,
    bda: u64,
    /// Cached contiguous `(gpu_va, cpu_va, size, kind)` runs inside this L0 slot.
    runs: Vec<(u64, u64, u64, u8)>,
    /// Bounding CPU PA interval `[min_pa, max_pa)` across `runs` for O(1) buffer-overlap rejection.
    min_pa: u64,
    max_pa: u64,
    /// Base zero-copy host-slab BDAs (without `BufferCache` overlays).
    host_entries: Box<[u64; L1_ENTRIES]>,
    /// Currently uploaded GPU entries (`host_entries` + `BufferCache` overlays).
    entries: Box<[u64; L1_ENTRIES]>,
    /// Unique 16 MiB `host_slabs` indices referenced by `host_entries`.
    used_slabs: Vec<usize>,
    /// True if `entries` currently contains at least one `BufferCache` overlay.
    has_buf_overlay: bool,
}

/// Manages the GPU-resident 2-level Host-BDA page table for a channel.
pub struct BdaPageTable {
    l1_handle: BufferHandle,
    l1_bda: u64,
    l1_entries: Box<[u64; L0_ENTRIES]>,
    l0_synced_gen: Box<[u64; L0_ENTRIES]>,
    l2_tables: HashMap<usize, L2Table>,
    /// Zero-copy imported guest DRAM slabs (`slab_idx -> (BufferHandle, VkDeviceAddress)`).
    host_slabs: HashMap<usize, (BufferHandle, u64)>,
    host_import_checked: bool,
    host_import_supported: bool,
    last_remap_gen: u64,
    last_buf_gen: u64,
    /// [`BufferCache::id`] that `last_buf_gen` and the two fields below refer to.
    last_cache_id: u64,
    /// In-place backing replacement generation at the last overlay refresh.
    last_backing_gen: u64,
    /// [`BufferCache::physical_delta_cursor`] at the last overlay refresh.
    last_delta_cursor: u64,
    last_tex_gen: u64,
    tex_evict_interval: u64,
    auto_backed_bytes: u64,
    initialized: bool,
    /// Scratch buffer reused across rebuilds to avoid per-sync heap churn.
    scratch_l2: Box<[u64; L1_ENTRIES]>,
    /// Scratch boolean mask for O(1) per-L0 `BufferCache` coverage checks.
    scratch_buf_mask: Box<[u8; L1_ENTRIES]>,
    /// Scratch list for `BufferCache` overlap lookups.
    scratch_buffers: Vec<Arc<Buffer>>,
    /// Scratch list of physical ranges whose buffers changed.
    scratch_deltas: Vec<(u64, u64)>,
}

impl BdaPageTable {
    /// Creates an unallocated BDA page table (allocates zero GPU memory until
    /// a shader that uses `PhysicalStorageBuffer64` actually executes).
    #[must_use]
    pub fn new() -> Self {
        Self {
            l1_handle: BufferHandle::NULL,
            l1_bda: 0,
            l1_entries: vec![0u64; L0_ENTRIES]
                .into_boxed_slice()
                .try_into()
                .expect("L0_ENTRIES"),
            l0_synced_gen: vec![0u64; L0_ENTRIES]
                .into_boxed_slice()
                .try_into()
                .expect("L0_ENTRIES"),
            l2_tables: HashMap::new(),
            host_slabs: HashMap::new(),
            host_import_checked: false,
            host_import_supported: false,
            last_remap_gen: u64::MAX,
            last_buf_gen: u64::MAX,
            last_cache_id: 0,
            last_backing_gen: 0,
            last_delta_cursor: 0,
            last_tex_gen: 0,
            tex_evict_interval: TEX_EVICT_GEN_INTERVAL,
            auto_backed_bytes: 0,
            initialized: false,
            scratch_l2: vec![0u64; L1_ENTRIES]
                .into_boxed_slice()
                .try_into()
                .expect("L1_ENTRIES"),
            scratch_buf_mask: vec![0u8; L1_ENTRIES]
                .into_boxed_slice()
                .try_into()
                .expect("L1_ENTRIES"),
            scratch_buffers: Vec::new(),
            scratch_deltas: Vec::new(),
        }
    }

    /// Ensures the page table reflects the current `MemoryManager` mappings and
    /// `BufferCache` physical buffers, synchronizes dirty CPU pages into host
    /// buffers once per sequence number, and returns the 64-bit host
    /// `VkDeviceAddress` of the L1 directory (`0` if unsupported).
    #[allow(clippy::too_many_lines)]
    pub fn sync<R: Renderer>(
        &mut self,
        renderer: &R,
        buffer_cache: &mut BufferCache,
        memory_manager: &MemoryManager,
        cur_seq: i32,
        tex_gen: u64,
        collect_large_bl: impl FnOnce() -> Vec<(u64, u64)>,
    ) -> u64 {
        if self.l1_handle == BufferHandle::NULL {
            let handle = renderer.create_buffer(TABLE_BYTES, BufferAccess::DEFAULT);
            let bda = renderer.get_buffer_device_address(handle);
            if bda == 0 {
                renderer.delete_buffer(handle);
                return 0;
            }
            let zeros = as_u8_slice(&*self.l1_entries);
            renderer.set_buffer_data(handle, 0, zeros);
            self.l1_handle = handle;
            self.l1_bda = bda;
        }

        let remap_gen = memory_manager.remap_generation();
        let buf_gen = buffer_cache.generation();
        let remap_changed = !self.initialized || self.last_remap_gen != remap_gen;
        let buf_changed = !self.initialized
            || self.last_buf_gen != buf_gen
            || self.last_cache_id != buffer_cache.id();
        let tex_evict = self.initialized
            && self.host_import_supported
            && self.host_slabs.len() >= TEX_EVICT_SLAB_THRESHOLD
            && tex_gen.wrapping_sub(self.last_tex_gen) >= self.tex_evict_interval;

        if remap_changed || buf_changed || tex_evict {
            let t0 = std::time::Instant::now();
            let phys = memory_manager.physical();
            let host_backing = phys
                .backing_host_info()
                .filter(|&(base, size)| base != 0 && size >= HOST_SLAB_BYTES);

            // Collect L0 slots whose GPU page-table mappings actually changed.
            let mut dirty_l0: Vec<usize> = Vec::new();
            if remap_changed {
                for l0 in 0..L0_ENTRIES {
                    let g = memory_manager.l0_generation(l0);
                    if g != self.l0_synced_gen[l0] {
                        dirty_l0.push(l0);
                    }
                }
            }

            // Probe zero-copy `VK_EXT_external_memory_host` once on the first mapped page.
            if let Some((backing_base, backing_size)) = host_backing {
                if !self.host_import_checked {
                    'probe: for &l0 in &dirty_l0 {
                        let mut first_cpu = 0u64;
                        memory_manager.for_each_mapped_run_in_l0(l0, |_, cpu_va, size, _| {
                            if first_cpu == 0 && cpu_va != 0 && size > 0 {
                                first_cpu = cpu_va;
                            }
                        });
                        if first_cpu != 0 {
                            if let Some(dram_pa) = phys.translate_to_backing_pa(first_cpu) {
                                let slab_idx = (dram_pa as usize) / HOST_SLAB_BYTES;
                                let _ = ensure_host_slab(
                                    renderer,
                                    phys,
                                    backing_base,
                                    backing_size,
                                    &mut self.host_slabs,
                                    &mut self.host_import_checked,
                                    &mut self.host_import_supported,
                                    slab_idx,
                                );
                                break 'probe;
                            }
                        }
                    }
                }
            }

            let use_zero_copy = self.host_import_supported && host_backing.is_some();
            let large_bl_ranges = if use_zero_copy && (!dirty_l0.is_empty() || tex_evict) {
                collect_large_bl()
            } else {
                Vec::new()
            };
            if tex_evict && !large_bl_ranges.is_empty() {
                // Only revisit L0 tables whose PA bounding box actually overlaps
                // a block-linear texture range (avoids rebuilding all 200+ L2 tables).
                for (&l0, table) in &self.l2_tables {
                    if table.min_pa >= table.max_pa || table.used_slabs.is_empty() {
                        continue;
                    }
                    let idx = large_bl_ranges.partition_point(|&(_, e)| e <= table.min_pa);
                    if idx < large_bl_ranges.len()
                        && large_bl_ranges[idx].0 < table.max_pa
                        && !dirty_l0.contains(&l0)
                    {
                        dirty_l0.push(l0);
                    }
                }
                dirty_l0.sort_unstable();
            }

            let mut l1_min_dirty = usize::MAX;
            let mut l1_max_dirty = 0usize;
            let mut dirty_set: HashSet<usize> = HashSet::with_capacity(dirty_l0.len());

            // 1. Incrementally rebuild only the L0 slots whose page-table mappings
            //    changed (or all slots during a periodic `tex_evict` sweep).
            for l0 in dirty_l0 {
                dirty_set.insert(l0);
                let new_gen = memory_manager.l0_generation(l0);
                let mut runs: Vec<(u64, u64, u64, u8)> = Vec::new();
                let mut min_pa = u64::MAX;
                let mut max_pa = 0u64;
                memory_manager.for_each_mapped_run_in_l0(l0, |va, pa, size, kind| {
                    if size > 0 {
                        if pa != 0 {
                            min_pa = min_pa.min(pa);
                            max_pa = max_pa.max(pa.saturating_add(size));
                        }
                        runs.push((va, pa, size, kind));
                    }
                });
                self.l0_synced_gen[l0] = new_gen;

                // Fallback auto-backing for GPUs without `VK_EXT_external_memory_host`.
                if !use_zero_copy && self.auto_backed_bytes < AUTO_TOTAL_CAP_BYTES {
                    for &(_, cpu_pa, size, kind_raw) in &runs {
                        if !is_bda_eligible_kind(kind_raw) || cpu_pa == 0 || !phys.is_mapped(cpu_pa)
                        {
                            continue;
                        }
                        let run_end = cpu_pa.saturating_add(size);
                        let overlaps = buffer_cache.find_physical_buffer_overlaps(cpu_pa, size);
                        let mut cur = cpu_pa;
                        for ov in &overlaps {
                            let ov_start = ov.address().max(cpu_pa);
                            let ov_end = ov.end_address().min(run_end);
                            if cur < ov_start {
                                self.back_gap(buffer_cache, cur, ov_start);
                            }
                            cur = cur.max(ov_end);
                        }
                        if cur < run_end {
                            self.back_gap(buffer_cache, cur, run_end);
                        }
                        if self.auto_backed_bytes >= AUTO_TOTAL_CAP_BYTES {
                            break;
                        }
                    }
                }

                // If this L0 slot has zero mapped runs and was never created, skip it.
                if runs.is_empty() && !self.l2_tables.contains_key(&l0) {
                    continue;
                }

                let mut newly_created = false;
                let table = self.l2_tables.entry(l0).or_insert_with(|| {
                    newly_created = true;
                    let handle = renderer.create_buffer(TABLE_BYTES, BufferAccess::DEFAULT);
                    let bda = renderer.get_buffer_device_address(handle);
                    L2Table {
                        handle,
                        bda,
                        runs: Vec::new(),
                        min_pa: u64::MAX,
                        max_pa: 0,
                        host_entries: vec![0u64; L1_ENTRIES]
                            .into_boxed_slice()
                            .try_into()
                            .expect("L1_ENTRIES"),
                        entries: vec![0u64; L1_ENTRIES]
                            .into_boxed_slice()
                            .try_into()
                            .expect("L1_ENTRIES"),
                        used_slabs: Vec::new(),
                        has_buf_overlay: false,
                    }
                });
                table.runs = runs;
                table.min_pa = min_pa;
                table.max_pa = max_pa;

                // Stamp `BufferCache` overlays first into `scratch_l2` and mark covered
                // pages so we skip importing redundant host slabs for buffer pages.
                self.scratch_l2.fill(0);
                self.scratch_buf_mask.fill(0);
                let mut has_overlay = false;
                if table.min_pa < table.max_pa
                    && buffer_cache
                        .has_physical_buffer_overlap(table.min_pa, table.max_pa - table.min_pa)
                {
                    has_overlay = stamp_buffer_overlays(
                        renderer,
                        buffer_cache,
                        &table.runs,
                        &mut self.scratch_l2,
                        Some(&mut self.scratch_buf_mask),
                        &mut self.scratch_buffers,
                    );
                }

                // Populate `table.host_entries` for non-texture, non-buffer pages.
                table.host_entries.fill(0);
                table.used_slabs.clear();
                if let Some((backing_base, backing_size)) = host_backing.filter(|_| use_zero_copy) {
                    let mut cached_slab: (usize, u64) = (usize::MAX, 0);
                    let mut slab_seen_last = usize::MAX;
                    for &(va_start, cpu_va_start, len, kind_raw) in &table.runs {
                        if !is_bda_eligible_kind(kind_raw)
                            || cpu_va_start == 0
                            || !phys.is_mapped(cpu_va_start)
                        {
                            continue;
                        }
                        let start_l1 = ((va_start >> 12) & 0x3FFF) as usize;
                        let pages = (len >> 12) as usize;
                        let mut bl_idx = if large_bl_ranges.is_empty() {
                            0
                        } else {
                            large_bl_ranges.partition_point(|&(_, e)| e <= cpu_va_start)
                        };
                        for p in 0..pages {
                            let idx = start_l1 + p;
                            if self.scratch_buf_mask[idx] != 0 {
                                continue;
                            }
                            let cva = cpu_va_start.wrapping_add((p as u64) * PAGE_SIZE);
                            while bl_idx < large_bl_ranges.len() && large_bl_ranges[bl_idx].1 <= cva
                            {
                                bl_idx += 1;
                            }
                            if bl_idx < large_bl_ranges.len() && cva >= large_bl_ranges[bl_idx].0 {
                                continue;
                            }
                            let Some(dram_pa) = phys.translate_to_backing_pa(cva) else {
                                continue;
                            };
                            let slab_idx = (dram_pa as usize) / HOST_SLAB_BYTES;
                            let slab_bda = if slab_idx == cached_slab.0 {
                                cached_slab.1
                            } else {
                                let bda = ensure_host_slab(
                                    renderer,
                                    phys,
                                    backing_base,
                                    backing_size,
                                    &mut self.host_slabs,
                                    &mut self.host_import_checked,
                                    &mut self.host_import_supported,
                                    slab_idx,
                                )
                                .unwrap_or(0);
                                cached_slab = (slab_idx, bda);
                                bda
                            };
                            if slab_bda != 0 {
                                if slab_idx != slab_seen_last {
                                    if !table.used_slabs.contains(&slab_idx) {
                                        table.used_slabs.push(slab_idx);
                                    }
                                    slab_seen_last = slab_idx;
                                }
                                let in_slab = dram_pa - ((slab_idx * HOST_SLAB_BYTES) as u64);
                                let addr = slab_bda.wrapping_add(in_slab);
                                table.host_entries[idx] = addr;
                                self.scratch_l2[idx] = addr;
                            }
                        }
                    }
                }
                table.has_buf_overlay = has_overlay;

                upload_l2_diff(renderer, table, &self.scratch_l2, newly_created);
                if newly_created && self.l1_entries[l0] != table.bda {
                    self.l1_entries[l0] = table.bda;
                    l1_min_dirty = l1_min_dirty.min(l0);
                    l1_max_dirty = l1_max_dirty.max(l0);
                }
            }

            // 2. If `BufferCache` changed, refresh overlays ONLY on existing L0 tables
            //    not already rebuilt above: just the pages of the physical ranges whose
            //    buffers changed, or every overlaid table once those are unknown (first
            //    use, in-place backing replacement, too many changes at once).
            //    Zero PTE / DRAM-PA walks!
            let mut buf_l0_touched = 0usize;
            // Backing gaps above may have merged buffers other tables refer to.
            let buf_changed = buf_changed || buffer_cache.generation() != buf_gen;
            if buf_changed {
                let deltas_known = self.last_cache_id == buffer_cache.id()
                    && self.last_backing_gen == buffer_cache.backing_generation()
                    && buffer_cache
                        .physical_deltas_since(self.last_delta_cursor, &mut self.scratch_deltas);
                for (&l0, table) in &mut self.l2_tables {
                    if dirty_set.contains(&l0) {
                        continue;
                    }
                    if deltas_known {
                        if refresh_overlay_deltas(
                            renderer,
                            buffer_cache,
                            table,
                            &self.scratch_deltas,
                            &mut self.scratch_l2,
                            &mut self.scratch_buffers,
                        ) {
                            buf_l0_touched += 1;
                        }
                        continue;
                    }
                    let might_overlap = table.min_pa < table.max_pa
                        && buffer_cache
                            .has_physical_buffer_overlap(table.min_pa, table.max_pa - table.min_pa);
                    if !might_overlap && !table.has_buf_overlay {
                        continue;
                    }
                    self.scratch_l2.copy_from_slice(&*table.host_entries);
                    let has_overlay = if might_overlap {
                        stamp_buffer_overlays(
                            renderer,
                            buffer_cache,
                            &table.runs,
                            &mut self.scratch_l2,
                            None,
                            &mut self.scratch_buffers,
                        )
                    } else {
                        false
                    };
                    table.has_buf_overlay = has_overlay;
                    upload_l2_diff(renderer, table, &self.scratch_l2, false);
                    buf_l0_touched += 1;
                }
                self.last_cache_id = buffer_cache.id();
                self.last_backing_gen = buffer_cache.backing_generation();
                self.last_delta_cursor = buffer_cache.physical_delta_cursor();
            }

            if l1_min_dirty <= l1_max_dirty {
                let slice = &self.l1_entries[l1_min_dirty..=l1_max_dirty];
                renderer.set_buffer_data(
                    self.l1_handle,
                    (l1_min_dirty * 8) as i32,
                    as_u8_slice(slice),
                );
            }

            // 3. Evict any zero-copy DRAM slabs no longer referenced by any L2 table
            //    (fast O(L2_tables * ~8 slabs) scan).
            let mut freed_slabs = 0usize;
            if (remap_changed || tex_evict) && use_zero_copy && !self.host_slabs.is_empty() {
                let mut used_slabs: HashSet<usize> = HashSet::with_capacity(self.host_slabs.len());
                for table in self.l2_tables.values() {
                    used_slabs.extend(table.used_slabs.iter().copied());
                }
                self.host_slabs.retain(|slab_idx, (handle, _)| {
                    if used_slabs.contains(slab_idx) {
                        true
                    } else {
                        if *handle != BufferHandle::NULL {
                            renderer.delete_buffer(*handle);
                        }
                        freed_slabs += 1;
                        false
                    }
                });
            }

            static GTS_TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            if *GTS_TRACE.get_or_init(|| std::env::var_os("RYUJINX_GTS_TRACE").is_some()) {
                static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                let n = LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let dt_us = t0.elapsed().as_micros();
                if n < 12 || n % 100 == 0 || dt_us >= 20_000 {
                    eprintln!(
                        "[bda-pt] #{n} mode={} dirty_l0={} buf_l0={} l2_tables={} slabs={}({}MB) freed={} dt={}us l1_bda={:#x}",
                        if use_zero_copy {
                            "zero-copy"
                        } else {
                            "fallback"
                        },
                        dirty_set.len(),
                        buf_l0_touched,
                        self.l2_tables.len(),
                        self.host_slabs.len(),
                        (self.host_slabs.len() * HOST_SLAB_BYTES) / (1024 * 1024),
                        freed_slabs,
                        dt_us,
                        self.l1_bda,
                    );
                }
            }

            self.last_remap_gen = remap_gen;
            self.last_buf_gen = buffer_cache.generation();
            if !self.initialized || tex_evict {
                self.last_tex_gen = tex_gen;
                if tex_evict {
                    if freed_slabs > 0 {
                        self.tex_evict_interval = TEX_EVICT_GEN_INTERVAL;
                    } else {
                        self.tex_evict_interval = self
                            .tex_evict_interval
                            .saturating_mul(2)
                            .min(TEX_EVICT_GEN_MAX_INTERVAL);
                    }
                }
            }
            if remap_changed && freed_slabs == 0 && !dirty_set.is_empty() {
                self.tex_evict_interval = TEX_EVICT_GEN_INTERVAL;
            }
            self.initialized = true;
        }

        // Buffers not stamped into any table are out of reach for the shader.
        buffer_cache.synchronize_bda_buffers(cur_seq);

        self.l1_bda
    }

    fn back_gap(&mut self, buffer_cache: &mut BufferCache, mut start: u64, end: u64) {
        while start < end && self.auto_backed_bytes < AUTO_TOTAL_CAP_BYTES {
            let rem_cap = AUTO_TOTAL_CAP_BYTES - self.auto_backed_bytes;
            let len = (end - start).min(AUTO_CHUNK_BYTES).min(rem_cap);
            if len == 0 {
                break;
            }
            buffer_cache.create_buffer(start, len, BufferStage::None);
            self.auto_backed_bytes += len;
            start += len;
        }
    }

    /// Destroys all host Vulkan buffers allocated by this page table.
    pub fn dispose<R: Renderer>(&mut self, renderer: &R) {
        if self.l1_handle != BufferHandle::NULL {
            renderer.delete_buffer(self.l1_handle);
            self.l1_handle = BufferHandle::NULL;
            self.l1_bda = 0;
        }
        for (_, table) in self.l2_tables.drain() {
            if table.handle != BufferHandle::NULL {
                renderer.delete_buffer(table.handle);
            }
        }
        for (_, (handle, _)) in self.host_slabs.drain() {
            if handle != BufferHandle::NULL {
                renderer.delete_buffer(handle);
            }
        }
        self.l0_synced_gen.fill(0);
        self.initialized = false;
    }
}

impl Default for BdaPageTable {
    fn default() -> Self {
        Self::new()
    }
}

#[inline]
const fn is_bda_eligible_kind(kind_raw: u8) -> bool {
    kind_raw == PteKind::Pitch as u8
        || kind_raw == SWITCH2_GSV_SPARSE_KIND
        || kind_raw == AMPERE_GENERIC_KIND
}

/// Stamps `BufferCache` physical buffer BDAs for `runs` into `dst_l2` (and
/// optionally sets `dst_mask[idx] = 1` for covered pages), marking those buffers
/// as BDA-exposed. Returns `true` if any page was overlaid.
fn stamp_buffer_overlays<R: Renderer>(
    renderer: &R,
    buffer_cache: &mut BufferCache,
    runs: &[(u64, u64, u64, u8)],
    dst_l2: &mut [u64; L1_ENTRIES],
    mut dst_mask: Option<&mut [u8; L1_ENTRIES]>,
    overlaps: &mut Vec<Arc<Buffer>>,
) -> bool {
    let mut overlaid = false;
    for &(gpu_va, cpu_va, size, _) in runs {
        if size == 0 || cpu_va == 0 {
            continue;
        }
        buffer_cache.find_physical_buffer_overlaps_into(cpu_va, size, overlaps);
        let run_end_pa = cpu_va.saturating_add(size);
        for buf in overlaps.drain(..) {
            let ov_pa_start = buf.address().max(cpu_va);
            let ov_pa_end = buf.end_address().min(run_end_pa);
            if ov_pa_start >= ov_pa_end {
                continue;
            }
            let host_bda = buf.cached_host_bda(renderer);
            if host_bda == 0 {
                continue;
            }
            buffer_cache.expose_buffer_to_bda(&buf);
            let va_start = gpu_va + (ov_pa_start - cpu_va);
            let base_host = host_bda.wrapping_add(ov_pa_start.wrapping_sub(buf.address()));
            let start_l1 = ((va_start >> 12) & 0x3FFF) as usize;
            let pages = ((ov_pa_end - ov_pa_start) >> 12) as usize;
            for p in 0..pages {
                let idx = start_l1 + p;
                dst_l2[idx] = base_host.wrapping_add((p as u64) * PAGE_SIZE);
                if let Some(mask) = dst_mask.as_deref_mut() {
                    mask[idx] = 1;
                }
            }
            overlaid = true;
        }
    }
    overlaid
}

/// Refreshes only the pages of `table` that map one of the sorted, disjoint
/// physical ranges in `deltas`, using their slots of `scratch_l2`. Returns
/// `true` if there were any.
fn refresh_overlay_deltas<R: Renderer>(
    renderer: &R,
    buffer_cache: &mut BufferCache,
    table: &mut L2Table,
    deltas: &[(u64, u64)],
    scratch_l2: &mut [u64; L1_ENTRIES],
    overlaps: &mut Vec<Arc<Buffer>>,
) -> bool {
    // Only the deltas inside the table's bounding box are worth looking at.
    let first = deltas.partition_point(|&(_, end)| end <= table.min_pa);
    let last = deltas.partition_point(|&(start, _)| start < table.max_pa);
    if first >= last {
        return false;
    }
    let deltas = &deltas[first..last];

    let mut touched = false;
    let mut min_d = usize::MAX;
    let mut max_d = 0usize;
    for &(gpu_va, cpu_va, size, kind) in &table.runs {
        if size == 0 || cpu_va == 0 {
            continue;
        }
        let run_end_pa = cpu_va.saturating_add(size);
        let from = deltas.partition_point(|&(_, end)| end <= cpu_va);
        for &(delta_start, delta_end) in &deltas[from..] {
            if delta_start >= run_end_pa {
                break;
            }
            // Runs and physical buffers are both page-aligned.
            let pa_start = delta_start.max(cpu_va);
            let len = delta_end.min(run_end_pa) - pa_start;
            let va_start = gpu_va + (pa_start - cpu_va);
            let start_l1 = ((va_start >> 12) & 0x3FFF) as usize;
            let end_l1 = start_l1 + (len >> 12) as usize;

            scratch_l2[start_l1..end_l1].copy_from_slice(&table.host_entries[start_l1..end_l1]);
            table.has_buf_overlay |= stamp_buffer_overlays(
                renderer,
                buffer_cache,
                &[(va_start, pa_start, len, kind)],
                scratch_l2,
                None,
                overlaps,
            );
            touched = true;
            for i in start_l1..end_l1 {
                if table.entries[i] != scratch_l2[i] {
                    table.entries[i] = scratch_l2[i];
                    min_d = min_d.min(i);
                    max_d = max_d.max(i);
                }
            }
        }
    }
    if min_d <= max_d {
        let slice = &table.entries[min_d..=max_d];
        renderer.set_buffer_data(table.handle, (min_d * 8) as i32, as_u8_slice(slice));
    }
    touched
}

/// Uploads the changed contiguous range (or entire table if newly created) of
/// `scratch_l2` into `table`'s GPU buffer.
fn upload_l2_diff<R: Renderer>(
    renderer: &R,
    table: &mut L2Table,
    scratch_l2: &[u64; L1_ENTRIES],
    newly_created: bool,
) {
    if newly_created {
        table.entries.copy_from_slice(scratch_l2);
        renderer.set_buffer_data(table.handle, 0, as_u8_slice(&*table.entries));
        return;
    }
    let mut min_d = usize::MAX;
    let mut max_d = 0usize;
    for i in 0..L1_ENTRIES {
        if table.entries[i] != scratch_l2[i] {
            table.entries[i] = scratch_l2[i];
            min_d = min_d.min(i);
            max_d = max_d.max(i);
        }
    }
    if min_d <= max_d {
        let slice = &table.entries[min_d..=max_d];
        renderer.set_buffer_data(table.handle, (min_d * 8) as i32, as_u8_slice(slice));
    }
}

#[allow(clippy::too_many_arguments)]
fn ensure_host_slab<R: Renderer>(
    renderer: &R,
    phys: &dyn PhysicalMemoryOps,
    backing_base: usize,
    backing_size: usize,
    host_slabs: &mut HashMap<usize, (BufferHandle, u64)>,
    checked: &mut bool,
    supported: &mut bool,
    slab_idx: usize,
) -> Option<u64> {
    if let Some(&(_, bda)) = host_slabs.get(&slab_idx) {
        return Some(bda);
    }
    if *checked && !*supported {
        return None;
    }
    let slab_off = slab_idx.checked_mul(HOST_SLAB_BYTES)?;
    if slab_off >= backing_size {
        return None;
    }
    let slab_len = (backing_size - slab_off).min(HOST_SLAB_BYTES);
    let slab_len_i32 = i32::try_from(slab_len).ok()?;
    if !phys.commit_backing_range(slab_off, slab_len) {
        return None;
    }
    let host_ptr = backing_base.checked_add(slab_off)?;
    let handle = renderer.create_buffer_from_host_memory(host_ptr, slab_len_i32);
    *checked = true;
    if handle == BufferHandle::NULL {
        *supported = false;
        return None;
    }
    let bda = renderer.get_buffer_device_address(handle);
    if bda == 0 {
        renderer.delete_buffer(handle);
        *supported = false;
        return None;
    }
    *supported = true;
    host_slabs.insert(slab_idx, (handle, bda));
    Some(bda)
}

#[inline]
fn as_u8_slice(words: &[u64]) -> &[u8] {
    // SAFETY: `u64` has no padding or invalid bit patterns; lifetime matches `words`.
    unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), std::mem::size_of_val(words)) }
}
