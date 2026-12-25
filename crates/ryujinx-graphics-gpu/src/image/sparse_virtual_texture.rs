// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Native sparse virtual texture (megatexture / tiled streaming atlas) tracking
//! and tile-granular guest-to-host synchronization.
//!
//! Switch 2 open-world titles (e.g. *Mario Kart World*) allocate multi-GiB
//! virtual `Texture2DArray` surfaces (`8192x8192x68` `Astc8x8Srgb` / `Bc6HUfloat`,
//! up to 5.67 GiB virtual address space) backed by sparsely mapped `64 KiB`
//! guest GPU pages streamed via `NVGPU_AS_IOCTL_REMAP`, DMA copies, or CPU
//! writes. Instead of materializing the full multi-GiB virtual texture in host
//! RAM/VRAM, this module tracks only the mapped `64 KiB` guest tiles (using
//! [`MemoryManager::l0_generation`] for O(L0-slots) change detection), deswizzles
//! only newly mapped or modified tiles, and uploads them into a Vulkan
//! `SPARSE_BINDING | SPARSE_RESIDENCY` image on demand.

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use parking_lot::{Mutex, RwLock};
use ryujinx_common::utilities::bit_utils::{align_up_i32, div_round_up_i32};
use ryujinx_graphics_gal::{Capabilities, Rectangle};
use ryujinx_graphics_texture::block_linear_constants::{GOB_HEIGHT, GOB_SIZE, GOB_STRIDE};
use ryujinx_graphics_texture::layout_converter::deswizzle_block_linear_tile;
use ryujinx_graphics_texture::size_info::SizeInfo;
use ryujinx_memory::range::{AddressRange, MultiRange};
use ryujinx_memory::tracking::{RegionFlags, RegionHandle};

use crate::image::TextureInfo;
use crate::image::host_data_cache::{self, HostDataKey};
use crate::image::texture::{convert_host_tile_if_needed, needs_host_tile_conversion};
use crate::image::texture_compatibility::can_recompress_astc_to_bc7;
use crate::memory::{MemoryManager, PTE_UNMAPPED, PhysicalMemory, ResourceKind};

/// Guest GPU big-page / sparse tile granularity (64 KiB).
const SPARSE_PAGE_SIZE: u64 = 65_536;
const SPARSE_PAGE_SHIFT: u32 = 16;
/// GPU L0 page-table slot span shift (64 MiB = `1 << 26` bytes).
const L0_SHIFT: u32 = 26;

/// Multiplicative hasher for 64 KiB page numbers. Every GPU write to a dense
/// texture probes the page registry once per 64 KiB it covers, where the default
/// `SipHash` dominates the cost of the lookup.
#[derive(Default)]
struct PageHasher(u64);

impl Hasher for PageHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }

    fn write_u64(&mut self, value: u64) {
        let h = (self.0 ^ value).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        // The table index comes from the low bits, which a multiply mixes least.
        self.0 = h ^ (h >> 32);
    }
}

/// Hash map keyed by 64 KiB page number or page index.
type PageMap<V> = HashMap<u64, V, BuildHasherDefault<PageHasher>>;

/// Global monotonic counter bumped whenever any sparse virtual texture receives
/// a DMA write or tracked CPU write into one of its resident tiles.
static GLOBAL_SPARSE_DIRTY_GEN: AtomicU64 = AtomicU64::new(1);

/// Read the global sparse-texture dirty generation.
#[inline]
#[must_use]
pub fn global_sparse_dirty_gen() -> u64 {
    GLOBAL_SPARSE_DIRTY_GEN.load(Ordering::Acquire)
}

/// Bump the global sparse-texture dirty generation.
#[inline]
pub fn bump_global_sparse_dirty_gen() {
    GLOBAL_SPARSE_DIRTY_GEN.fetch_add(1, Ordering::Release);
}

/// Number of currently registered sparse 64 KiB physical pages across all live
/// sparse virtual textures (`0` -> O(1) zero-lock fast path for non-sparse workloads).
static SPARSE_ACTIVE_PAGE_COUNT: AtomicU64 = AtomicU64::new(0);

/// Returns `true` if any native sparse virtual texture currently has resident
/// 64 KiB physical pages that could alias other GPU writes.
#[inline]
#[must_use]
pub fn has_active_sparse_pages() -> bool {
    SPARSE_ACTIVE_PAGE_COUNT.load(Ordering::Acquire) > 0
}
/// Inclusive lower bound of registered sparse 64 KiB physical page numbers (`pa >> 16`).
static SPARSE_PA_PAGE_MIN: AtomicU64 = AtomicU64::new(u64::MAX);
/// Inclusive upper bound of registered sparse 64 KiB physical page numbers (`pa >> 16`).
static SPARSE_PA_PAGE_MAX: AtomicU64 = AtomicU64::new(0);

/// Refcount of live sparse virtual texture tiles backed by each 64 KiB guest
/// physical page (`pa >> 16`), plus pending GPU-modified physical intervals
/// awaiting flush-and-sync into overlapping sparse textures.
struct SparsePaRegistry {
    page_refcounts: RwLock<PageMap<u32>>,
    pending_gpu_mod_pas: Mutex<Vec<(u64, u64)>>,
}

fn sparse_pa_registry() -> &'static SparsePaRegistry {
    static REGISTRY: OnceLock<SparsePaRegistry> = OnceLock::new();
    REGISTRY.get_or_init(|| SparsePaRegistry {
        page_refcounts: RwLock::new(PageMap::default()),
        pending_gpu_mod_pas: Mutex::new(Vec::new()),
    })
}

fn register_sparse_pa_pages(pa_pages: &[u64]) {
    if pa_pages.is_empty() {
        return;
    }
    let reg = sparse_pa_registry();
    let mut map = reg.page_refcounts.write();
    let mut added = 0u64;
    let mut min_p = SPARSE_PA_PAGE_MIN.load(Ordering::Relaxed);
    let mut max_p = SPARSE_PA_PAGE_MAX.load(Ordering::Relaxed);
    for &p in pa_pages {
        let rc = map.entry(p).or_insert(0);
        if *rc == 0 {
            added += 1;
            if p < min_p {
                min_p = p;
            }
            if p > max_p {
                max_p = p;
            }
        }
        *rc += 1;
    }
    if added > 0 {
        SPARSE_PA_PAGE_MIN.store(min_p, Ordering::Relaxed);
        SPARSE_PA_PAGE_MAX.store(max_p, Ordering::Relaxed);
        SPARSE_ACTIVE_PAGE_COUNT.fetch_add(added, Ordering::Release);
    }
}

fn unregister_sparse_pa_pages(pa_pages: &[u64]) {
    if pa_pages.is_empty() {
        return;
    }
    let reg = sparse_pa_registry();
    let mut map = reg.page_refcounts.write();
    let mut removed = 0u64;
    for &p in pa_pages {
        if let Some(rc) = map.get_mut(&p) {
            *rc -= 1;
            if *rc == 0 {
                map.remove(&p);
                removed += 1;
            }
        }
    }
    if removed > 0 {
        let prev = SPARSE_ACTIVE_PAGE_COUNT.fetch_sub(removed, Ordering::AcqRel);
        if prev <= removed {
            SPARSE_PA_PAGE_MIN.store(u64::MAX, Ordering::Relaxed);
            SPARSE_PA_PAGE_MAX.store(0, Ordering::Relaxed);
        }
    }
}

/// Notify live sparse virtual textures when a GPU-modified dense texture
/// (`TwodClass`, render target, `imageStore`, DMA fast path) writes to
/// physical memory `range`. Zero-lock O(1) fast path when no sparse textures
/// are active or when `range` lies outside the active sparse physical pool.
pub fn notify_gpu_modified_range(range: &MultiRange) {
    if SPARSE_ACTIVE_PAGE_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let min_p = SPARSE_PA_PAGE_MIN.load(Ordering::Relaxed);
    let max_p = SPARSE_PA_PAGE_MAX.load(Ordering::Relaxed);
    if min_p > max_p {
        return;
    }

    let mut matched: Vec<(u64, u64)> = Vec::new();
    let reg = sparse_pa_registry();
    let mut guard: Option<parking_lot::RwLockReadGuard<'_, PageMap<u32>>> = None;

    for i in 0..range.count() {
        let sub = range.get_sub_range(i);
        let addr = sub.address();
        let size = sub.size();
        if addr == PTE_UNMAPPED || size == 0 {
            continue;
        }
        let end = addr.saturating_add(size);
        let p0 = addr >> SPARSE_PAGE_SHIFT;
        let p1 = (end - 1) >> SPARSE_PAGE_SHIFT;
        if p1 < min_p || p0 > max_p {
            continue;
        }
        let map = guard.get_or_insert_with(|| reg.page_refcounts.read());
        let lo = p0.max(min_p);
        let hi = p1.min(max_p);
        let mut hit = false;
        for p in lo..=hi {
            if map.contains_key(&p) {
                hit = true;
                break;
            }
        }
        if hit {
            matched.push((addr, end));
        }
    }

    if !matched.is_empty() {
        reg.pending_gpu_mod_pas.lock().extend(matched);
        bump_global_sparse_dirty_gen();
    }
}

/// Drain all queued GPU-modified physical address intervals overlapping active
/// sparse pages.
pub fn drain_pending_gpu_mod_pas() -> Vec<(u64, u64)> {
    let reg = sparse_pa_registry();
    let mut pending = reg.pending_gpu_mod_pas.lock();
    if pending.is_empty() {
        Vec::new()
    } else {
        std::mem::take(&mut *pending)
    }
}

#[derive(Debug, Clone, Copy)]
enum MipTileKind {
    /// Each aligned `64 KiB` guest page inside this mip maps 1:1 to a
    /// contiguous `tile_w_blocks x tile_h_blocks` compressed/pixel tile.
    Tiled64K {
        tile_w_blocks: i32,
        tile_h_blocks: i32,
    },
    /// `rob_size > 64 KiB` and not divisible by `64 KiB`: upload by ROB row.
    RobRows { tile_h_blocks: i32 },
    /// Small mip / mip-tail (`rob_size < 64 KiB`): upload the whole mip slice.
    FullMip,
}

#[derive(Debug, Clone, Copy)]
struct MipTileLayout {
    level: i32,
    mip_w: i32,
    mip_h: i32,
    w_blocks: i32,
    h_blocks: i32,
    mip_gob_y: i32,
    aligned_w_blocks: i32,
    mip_offset: u64,
    level_size: u64,
    rob_size: u64,
    kind: MipTileKind,
}

struct PageEntry {
    pa_hash: u64,
    pa: Option<u64>,
    /// Distinct 64 KiB physical page indices (`pa >> 16`) backing this tile.
    pa_pages: Vec<u64>,
    handle: Option<RegionHandle>,
}

/// Per-texture state managing sparse page-table tracking, DMA invalidations,
/// GPU-alias coherency, and CPU write-tracking handles for a single sparse
/// virtual texture.
pub struct SparseVirtualTextureState {
    info: TextureInfo,
    physical_memory: Arc<PhysicalMemory>,
    base_va: u64,
    total_size: u64,
    layer_size: u64,
    layers: i32,
    l0_start: usize,
    l0_end: usize,
    l0_gens: Vec<u64>,
    mips: Vec<MipTileLayout>,
    /// Mapped `64 KiB` page index (`(va - base_va) >> 16`) -> last synced PA
    /// fingerprint + optional CPU write-tracking handle.
    mapped_pages: PageMap<PageEntry>,
    /// Reverse index: 64 KiB physical page (`pa >> 16`) -> mapped virtual `page_idx`s.
    pa_to_pages: PageMap<Vec<u64>>,
    /// Set by any `RegionHandle` dirty callback when the CPU writes into a
    /// resident sparse tile.
    cpu_dirty: Arc<AtomicBool>,
    /// Pending GPU VA intervals written via `DmaClass` overlapping this texture.
    dma_dirty_va: Mutex<Vec<(u64, u64)>>,
    has_dma_dirty: AtomicBool,
}

impl Drop for SparseVirtualTextureState {
    fn drop(&mut self) {
        self.clear_all_handles();
    }
}

impl SparseVirtualTextureState {
    /// Construct sparse virtual texture tracking state for `(info, size_info)`.
    #[must_use]
    pub(crate) fn new(
        info: TextureInfo,
        size_info: &SizeInfo,
        physical_memory: Arc<PhysicalMemory>,
    ) -> Self {
        let base_va = info.gpu_address;
        let total_size = size_info.total_size_u64.max(1);
        let layer_size = size_info.layer_size_u64.max(1);
        let layers = info.get_layers().max(1);
        let l0_start = (base_va >> L0_SHIFT) as usize;
        let l0_end = ((base_va.saturating_add(total_size - 1)) >> L0_SHIFT) as usize;
        let l0_count = l0_end.saturating_sub(l0_start) + 1;
        let mips = build_mip_layouts(&info, size_info);

        Self {
            info,
            physical_memory,
            base_va,
            total_size,
            layer_size,
            layers,
            l0_start,
            l0_end,
            l0_gens: vec![u64::MAX; l0_count],
            mips,
            mapped_pages: PageMap::default(),
            pa_to_pages: PageMap::default(),
            cpu_dirty: Arc::new(AtomicBool::new(false)),
            dma_dirty_va: Mutex::new(Vec::new()),
            has_dma_dirty: AtomicBool::new(false),
        }
    }

    /// Release all `RegionHandle`s registered on `PhysicalMemory` and unregister
    /// all physical pages from the global sparse-PA registry (safe to call
    /// multiple times, e.g. on disposal and `Drop`).
    pub(crate) fn clear_all_handles(&mut self) {
        if !self.mapped_pages.is_empty() {
            let mut to_unreg: Vec<u64> = Vec::with_capacity(self.mapped_pages.len());
            for entry in self.mapped_pages.values() {
                to_unreg.extend_from_slice(&entry.pa_pages);
            }
            unregister_sparse_pa_pages(&to_unreg);
            self.mapped_pages.clear();
            self.pa_to_pages.clear();
        }
    }

    /// Return `(gpu_va, physical_address)` pairs for mapped contiguous 64 KiB pages.
    pub(crate) fn mapped_page_pas(&self) -> Vec<(u64, u64)> {
        self.mapped_pages
            .iter()
            .filter_map(|(&page_idx, entry)| {
                entry
                    .pa
                    .map(|pa| (self.base_va + (page_idx << SPARSE_PAGE_SHIFT), pa))
            })
            .collect()
    }

    /// Record a DMA write over `[gpu_va, gpu_va + size)` if it overlaps this
    /// sparse texture's virtual address range.
    pub(crate) fn mark_dma_va_dirty(&self, gpu_va: u64, size: u64) {
        if size == 0 {
            return;
        }
        let end = gpu_va.saturating_add(size);
        let tex_end = self.base_va.saturating_add(self.total_size);
        let ov_start = gpu_va.max(self.base_va);
        let ov_end = end.min(tex_end);
        if ov_start < ov_end {
            self.dma_dirty_va.lock().push((ov_start, ov_end));
            self.has_dma_dirty.store(true, Ordering::Release);
            bump_global_sparse_dirty_gen();
        }
    }

    /// Synchronize any newly mapped, remapped, DMA-written, GPU-alias-modified,
    /// or CPU-written tiles against `mm`, invoking `flush_pa_range` on dirty
    /// physical ranges before reading guest memory so GPU-modified overlapping
    /// dense textures (`TwodClass`, render targets, `imageStore`, `BufferCache`)
    /// are flushed into guest memory first.
    #[allow(clippy::too_many_lines)]
    pub(crate) fn sync(
        &mut self,
        mm: &MemoryManager,
        caps: &Capabilities,
        enable_texture_recompression: bool,
        gpu_mod_pas: &[(u64, u64)],
        flush_pa_range: &mut impl FnMut(u64, u64),
    ) -> Vec<(i32, i32, Rectangle<i32>, Vec<u8>)> {
        let tex_end = self.base_va.saturating_add(self.total_size);
        let mut dirty_pages: Vec<u64> = Vec::new();
        let mut reg_pa_pages: Vec<u64> = Vec::new();
        let mut unreg_pa_pages: Vec<u64> = Vec::new();

        // 1. Scan only L0 page-table slots (64 MiB each) whose generation changed.
        for l0 in self.l0_start..=self.l0_end {
            let slot_idx = l0 - self.l0_start;
            let cur_gen = mm.l0_generation(l0);
            if self.l0_gens[slot_idx] == cur_gen {
                continue;
            }
            self.l0_gens[slot_idx] = cur_gen;

            let slot_va_start = ((l0 as u64) << L0_SHIFT).max(self.base_va);
            let slot_va_end = (((l0 as u64) + 1) << L0_SHIFT).min(tex_end);
            if slot_va_start >= slot_va_end {
                continue;
            }

            let first_page = (slot_va_start - self.base_va) >> SPARSE_PAGE_SHIFT;
            let last_page = (slot_va_end - 1 - self.base_va) >> SPARSE_PAGE_SHIFT;

            // Collect all currently mapped 64 KiB page buckets inside this L0 slot.
            // Maps page_idx -> (pa_fingerprint, contiguous_64k_pa_if_full, touched_pa_64k_pages).
            let mut slot_pages: PageMap<(u64, Option<u64>, Vec<u64>)> = PageMap::default();
            mm.for_each_mapped_run_in_l0(l0, |run_va, run_pa, run_size, _kind| {
                let ov_start = run_va.max(slot_va_start);
                let ov_end = run_va.saturating_add(run_size).min(slot_va_end);
                if ov_start >= ov_end {
                    return;
                }
                let mut cur_va = ov_start;
                while cur_va < ov_end {
                    let rel = cur_va - self.base_va;
                    let page_idx = rel >> SPARSE_PAGE_SHIFT;
                    let page_off = rel & (SPARSE_PAGE_SIZE - 1);
                    let page_rem = SPARSE_PAGE_SIZE - page_off;
                    let chunk = (ov_end - cur_va).min(page_rem);
                    let cur_pa = run_pa.saturating_add(cur_va - run_va);
                    let p0 = cur_pa >> SPARSE_PAGE_SHIFT;
                    let p1 = (cur_pa.saturating_add(chunk - 1)) >> SPARSE_PAGE_SHIFT;

                    if page_off == 0 && chunk == SPARSE_PAGE_SIZE {
                        let fp = cur_pa.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x517C_C1B7_2722_0A95;
                        let mut pa_pages = Vec::with_capacity(if p0 == p1 { 1 } else { 2 });
                        for p in p0..=p1 {
                            pa_pages.push(p);
                        }
                        slot_pages.insert(page_idx, (fp, Some(cur_pa), pa_pages));
                    } else {
                        let entry = slot_pages
                            .entry(page_idx)
                            .or_insert_with(|| (0xCBF2_9CE4_8422_2325, None, Vec::new()));
                        let mix = cur_pa ^ (page_off << 40) ^ (chunk << 24);
                        entry.0 = (entry.0 ^ mix).wrapping_mul(0x0100_0000_01B3);
                        entry.1 = None;
                        for p in p0..=p1 {
                            if !entry.2.contains(&p) {
                                entry.2.push(p);
                            }
                        }
                    }
                    cur_va += chunk;
                }
            });

            // Drop handles and reverse PA mappings for pages in this L0 slot that were unmapped.
            let unmapped_pages: Vec<u64> = self
                .mapped_pages
                .keys()
                .copied()
                .filter(|&page_idx| {
                    page_idx >= first_page
                        && page_idx <= last_page
                        && !slot_pages.contains_key(&page_idx)
                })
                .collect();
            for page_idx in unmapped_pages {
                if let Some(old) = self.mapped_pages.remove(&page_idx) {
                    for &p in &old.pa_pages {
                        unreg_pa_pages.push(p);
                        if let Some(vec) = self.pa_to_pages.get_mut(&p) {
                            vec.retain(|&idx| idx != page_idx);
                            if vec.is_empty() {
                                self.pa_to_pages.remove(&p);
                            }
                        }
                    }
                }
            }

            // Detect newly mapped or remapped pages; arm CPU write tracking BEFORE reading.
            for (page_idx, (pa_hash, full_pa, pa_pages)) in slot_pages {
                let changed = match self.mapped_pages.get(&page_idx) {
                    Some(existing) => existing.pa_hash != pa_hash,
                    None => true,
                };
                if changed {
                    if let Some(old) = self.mapped_pages.remove(&page_idx) {
                        for &p in &old.pa_pages {
                            unreg_pa_pages.push(p);
                            if let Some(vec) = self.pa_to_pages.get_mut(&p) {
                                vec.retain(|&idx| idx != page_idx);
                                if vec.is_empty() {
                                    self.pa_to_pages.remove(&p);
                                }
                            }
                        }
                    }
                    for &p in &pa_pages {
                        reg_pa_pages.push(p);
                        self.pa_to_pages.entry(p).or_default().push(page_idx);
                    }
                    let handle = full_pa.map(|pa| self.create_tile_handle(pa));
                    self.mapped_pages.insert(
                        page_idx,
                        PageEntry {
                            pa_hash,
                            pa: full_pa,
                            pa_pages,
                            handle,
                        },
                    );
                    dirty_pages.push(page_idx);
                }
            }
        }
        register_sparse_pa_pages(&reg_pa_pages);
        unregister_sparse_pa_pages(&unreg_pa_pages);

        // 2. Drain any overlapping DMA writes into resident sparse tiles.
        if self.has_dma_dirty.swap(false, Ordering::AcqRel) {
            let ranges = std::mem::take(&mut *self.dma_dirty_va.lock());
            for (ov_start, ov_end) in ranges {
                if ov_start >= ov_end || ov_start < self.base_va {
                    continue;
                }
                let p0 = (ov_start - self.base_va) >> SPARSE_PAGE_SHIFT;
                let p1 = (ov_end - 1 - self.base_va) >> SPARSE_PAGE_SHIFT;
                for page_idx in p0..=p1 {
                    if self.mapped_pages.contains_key(&page_idx) {
                        dirty_pages.push(page_idx);
                    }
                }
            }
        }

        // 2b. Mark resident tiles overlapping any GPU-modified dense texture physical ranges.
        if !gpu_mod_pas.is_empty() && !self.pa_to_pages.is_empty() {
            for &(pa_start, pa_end) in gpu_mod_pas {
                if pa_start >= pa_end {
                    continue;
                }
                let p0 = pa_start >> SPARSE_PAGE_SHIFT;
                let p1 = (pa_end - 1) >> SPARSE_PAGE_SHIFT;
                for p in p0..=p1 {
                    if let Some(pages) = self.pa_to_pages.get(&p) {
                        dirty_pages.extend_from_slice(pages);
                    }
                }
            }
        }

        // 3. Check CPU write-tracked handles if any write fault fired.
        if self.cpu_dirty.swap(false, Ordering::AcqRel) {
            for (&page_idx, entry) in &self.mapped_pages {
                if let Some(ref handle) = entry.handle {
                    if handle.dirty() {
                        handle.reprotect(false);
                        dirty_pages.push(page_idx);
                    }
                }
            }
        }

        if dirty_pages.is_empty() {
            return Vec::new();
        }

        let from_remap_cnt = dirty_pages.len();
        dirty_pages.sort_unstable();
        dirty_pages.dedup();

        // 3b. Coalesce contiguous physical spans before flushing overlapping
        // GPU-modified dense textures or buffers (collapses 1,000+ per-page
        // interval-tree queries into a handful of contiguous span flushes).
        let mut pa_spans: Vec<(u64, u64)> = Vec::with_capacity(dirty_pages.len());
        for &page_idx in &dirty_pages {
            if let Some(entry) = self.mapped_pages.get(&page_idx) {
                if let Some(pa) = entry.pa {
                    pa_spans.push((pa, pa.saturating_add(SPARSE_PAGE_SIZE)));
                } else {
                    for &p in &entry.pa_pages {
                        let start = p << SPARSE_PAGE_SHIFT;
                        pa_spans.push((start, start.saturating_add(SPARSE_PAGE_SIZE)));
                    }
                }
            }
        }
        if !pa_spans.is_empty() {
            pa_spans.sort_unstable();
            let mut cur_start = pa_spans[0].0;
            let mut cur_end = pa_spans[0].1;
            for &(s, e) in &pa_spans[1..] {
                if s <= cur_end {
                    cur_end = cur_end.max(e);
                } else {
                    flush_pa_range(cur_start, cur_end - cur_start);
                    cur_start = s;
                    cur_end = e;
                }
            }
            flush_pa_range(cur_start, cur_end - cur_start);
        }

        // 4. Plan deduplicated tile deswizzle/convert jobs, then execute them
        // in parallel across scoped workers when the batch is large and inner
        // decoding will not spawn nested threads (cuts MKW 8192x8192 sparse
        // tile streaming and mip-tail bursts by 5-8x on multi-core CPUs).
        let bw = i32::from(self.info.format_info.block_width).max(1);
        let bh = i32::from(self.info.format_info.block_height).max(1);
        let bpp = i32::from(self.info.format_info.bytes_per_pixel).max(1);
        let needs_conv =
            needs_host_tile_conversion(self.info.format_info.format, self.info.target, caps);

        struct TileJob {
            layer: i32,
            level: i32,
            rect: Rectangle<i32>,
            src_va: u64,
            src_len: usize,
            vis_w_blks: i32,
            vis_h_blks: i32,
            aligned_w_blks: i32,
            mip_gob_y: i32,
        }

        let mut emitted_full_mips: HashSet<(i32, i32)> = HashSet::new();
        let mut emitted_rob_rows: HashSet<(i32, i32, i32)> = HashSet::new();
        let mut jobs: Vec<TileJob> = Vec::with_capacity(dirty_pages.len());
        let mut max_job_blocks: usize = 0;

        for page_idx in dirty_pages {
            let byte_off = page_idx << SPARSE_PAGE_SHIFT;
            let layer = (byte_off / self.layer_size) as i32;
            if layer < 0 || layer >= self.layers {
                continue;
            }
            let layer_rel = byte_off % self.layer_size;
            let page_end = layer_rel + SPARSE_PAGE_SIZE;

            for mip in &self.mips {
                let mip_end = mip.mip_offset + mip.level_size;
                if page_end <= mip.mip_offset || layer_rel >= mip_end {
                    continue;
                }
                match mip.kind {
                    MipTileKind::Tiled64K {
                        tile_w_blocks,
                        tile_h_blocks,
                    } => {
                        if layer_rel < mip.mip_offset {
                            continue;
                        }
                        let rel = layer_rel - mip.mip_offset;
                        let tile_y = (rel / mip.rob_size) as i32;
                        let tile_x = ((rel % mip.rob_size) / SPARSE_PAGE_SIZE) as i32;
                        let blk_x = tile_x * tile_w_blocks;
                        let blk_y = tile_y * tile_h_blocks;
                        if blk_x >= mip.w_blocks || blk_y >= mip.h_blocks {
                            continue;
                        }
                        let vis_w_blks = tile_w_blocks.min(mip.w_blocks - blk_x);
                        let vis_h_blks = tile_h_blocks.min(mip.h_blocks - blk_y);
                        let px_x = blk_x * bw;
                        let px_y = blk_y * bh;
                        let px_w = (vis_w_blks * bw).min(mip.mip_w - px_x);
                        let px_h = (vis_h_blks * bh).min(mip.mip_h - px_y);
                        if px_w <= 0 || px_h <= 0 {
                            continue;
                        }
                        max_job_blocks =
                            max_job_blocks.max((vis_w_blks as usize) * (vis_h_blks as usize));
                        jobs.push(TileJob {
                            layer,
                            level: mip.level,
                            rect: Rectangle::new(px_x, px_y, px_w, px_h),
                            src_va: self.base_va + byte_off,
                            src_len: SPARSE_PAGE_SIZE as usize,
                            vis_w_blks,
                            vis_h_blks,
                            aligned_w_blks: tile_w_blocks,
                            mip_gob_y: mip.mip_gob_y,
                        });
                    }
                    MipTileKind::FullMip => {
                        if !emitted_full_mips.insert((layer, mip.level)) {
                            continue;
                        }
                        let len = mip.level_size as usize;
                        if len == 0 {
                            continue;
                        }
                        let mip_va = self
                            .base_va
                            .saturating_add((layer as u64) * self.layer_size)
                            .saturating_add(mip.mip_offset);
                        max_job_blocks =
                            max_job_blocks.max((mip.w_blocks as usize) * (mip.h_blocks as usize));
                        jobs.push(TileJob {
                            layer,
                            level: mip.level,
                            rect: Rectangle::new(0, 0, mip.mip_w, mip.mip_h),
                            src_va: mip_va,
                            src_len: len,
                            vis_w_blks: mip.w_blocks,
                            vis_h_blks: mip.h_blocks,
                            aligned_w_blks: mip.aligned_w_blocks,
                            mip_gob_y: mip.mip_gob_y,
                        });
                    }
                    MipTileKind::RobRows { tile_h_blocks } => {
                        let ov_start = layer_rel.max(mip.mip_offset) - mip.mip_offset;
                        let ov_end = page_end.min(mip_end) - mip.mip_offset;
                        let row0 = (ov_start / mip.rob_size) as i32;
                        let row1 = ((ov_end - 1) / mip.rob_size) as i32;
                        for tile_y in row0..=row1 {
                            if !emitted_rob_rows.insert((layer, mip.level, tile_y)) {
                                continue;
                            }
                            let blk_y = tile_y * tile_h_blocks;
                            if blk_y >= mip.h_blocks {
                                continue;
                            }
                            let vis_h_blks = tile_h_blocks.min(mip.h_blocks - blk_y);
                            let px_y = blk_y * bh;
                            let px_h = (vis_h_blks * bh).min(mip.mip_h - px_y);
                            if px_h <= 0 {
                                continue;
                            }
                            let len = mip.rob_size as usize;
                            let row_va = self
                                .base_va
                                .saturating_add((layer as u64) * self.layer_size)
                                .saturating_add(mip.mip_offset)
                                .saturating_add((tile_y as u64) * mip.rob_size);
                            max_job_blocks =
                                max_job_blocks.max((mip.w_blocks as usize) * (vis_h_blks as usize));
                            jobs.push(TileJob {
                                layer,
                                level: mip.level,
                                rect: Rectangle::new(0, px_y, mip.mip_w, px_h),
                                src_va: row_va,
                                src_len: len,
                                vis_w_blks: mip.w_blocks,
                                vis_h_blks,
                                aligned_w_blks: mip.aligned_w_blocks,
                                mip_gob_y: mip.mip_gob_y,
                            });
                        }
                    }
                }
            }
        }

        let inner_astc_parallel =
            needs_conv && !caps.supports_astc_compression && self.info.format_info.format.is_astc();
        let workers = if jobs.len() >= 8 && (!inner_astc_parallel || max_job_blocks < 512) {
            std::thread::available_parallelism()
                .map_or(1, std::num::NonZeroUsize::get)
                .clamp(1, 8)
                .min(jobs.len() / 2)
        } else {
            1
        };

        let info = &self.info;
        // Tiles are commonly mapped before their contents are streamed in (all
        // zero) and unmapped/remapped as the player moves, so identical ASTC
        // tile bytes come back often: reuse their decode.
        let recompress =
            can_recompress_astc_to_bc7(info.target, caps, enable_texture_recompression);
        let run_chunk = |chunk: &[TileJob]| -> Vec<(i32, i32, Rectangle<i32>, Vec<u8>)> {
            let mut raw_buf: Vec<u8> = Vec::with_capacity(SPARSE_PAGE_SIZE as usize);
            let mut out = Vec::with_capacity(chunk.len());
            for job in chunk {
                if raw_buf.len() < job.src_len {
                    raw_buf.resize(job.src_len, 0);
                }
                mm.read_bytes_into(job.src_va, &mut raw_buf[..job.src_len], false);
                let raw = &raw_buf[..job.src_len];
                let convert = || {
                    let linear = deswizzle_block_linear_tile(
                        job.vis_w_blks,
                        job.vis_h_blks,
                        job.aligned_w_blks,
                        bpp,
                        job.mip_gob_y,
                        raw,
                        info.ampere_gob,
                    );
                    if needs_conv {
                        convert_host_tile_if_needed(
                            linear,
                            info,
                            job.rect.width,
                            job.rect.height,
                            caps,
                            enable_texture_recompression,
                        )
                    } else {
                        linear
                    }
                };
                let host_data =
                    if inner_astc_parallel && raw.len() >= host_data_cache::MIN_GUEST_BYTES {
                        let tile = [
                            job.rect.width,
                            job.rect.height,
                            job.vis_w_blks,
                            job.vis_h_blks,
                            job.aligned_w_blks,
                            job.mip_gob_y,
                        ];
                        let key = HostDataKey::for_tile(info, tile, raw, recompress);
                        host_data_cache::get_or_convert(key, convert)
                    } else {
                        convert()
                    };
                out.push((job.layer, job.level, job.rect, host_data));
            }
            out
        };

        let uploads: Vec<(i32, i32, Rectangle<i32>, Vec<u8>)> = if workers <= 1 {
            run_chunk(&jobs)
        } else {
            let chunk_len = jobs.len().div_ceil(workers).max(1);
            let mut merged = Vec::with_capacity(jobs.len());
            std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(workers);
                for chunk in jobs.chunks(chunk_len) {
                    handles.push(s.spawn(move || run_chunk(chunk)));
                }
                for h in handles {
                    if let Ok(part) = h.join() {
                        merged.extend(part);
                    }
                }
            });
            merged
        };

        static SPARSE_DIAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *SPARSE_DIAG.get_or_init(|| std::env::var_os("RYUJINX_SPARSE_DIAG").is_some())
            && !uploads.is_empty()
        {
            let mut zero_tiles = 0usize;
            let mut nonzero_tiles = 0usize;
            let mut zero_blocks_in_nz = 0usize;
            let mut sample_hex = String::new();
            let mut sample_loc = (0, 0, 0, 0);
            for (ly, lv, rect, data) in &uploads {
                if data.iter().all(|&b| b == 0) {
                    zero_tiles += 1;
                } else {
                    nonzero_tiles += 1;
                    for blk in data.chunks_exact(16) {
                        if blk.iter().all(|&b| b == 0) {
                            zero_blocks_in_nz += 1;
                        }
                    }
                    if sample_hex.is_empty() {
                        use std::fmt::Write;
                        sample_loc = (*ly, *lv, rect.x, rect.y);
                        for b in data.iter().take(16) {
                            let _ = write!(sample_hex, "{b:02x}");
                        }
                    }
                }
            }
            eprintln!(
                "[sparse-diag] va={:#x} fmt={:?} {}x{}x{} dirty={} uploads={} zero_tiles={} nz_tiles={} zero16_in_nz={} sample=({:?}:{})",
                self.base_va,
                self.info.format_info.format,
                self.info.width,
                self.info.height,
                self.layers,
                from_remap_cnt,
                uploads.len(),
                zero_tiles,
                nonzero_tiles,
                zero_blocks_in_nz,
                sample_loc,
                sample_hex
            );
        }

        uploads
    }

    fn create_tile_handle(&self, pa: u64) -> RegionHandle {
        let handle = self.physical_memory.begin_tracking(
            pa,
            SPARSE_PAGE_SIZE,
            ResourceKind::Texture,
            RegionFlags::NONE,
        );
        let flag = Arc::clone(&self.cpu_dirty);
        handle.register_dirty_event(Box::new(move || {
            flag.store(true, Ordering::Release);
            bump_global_sparse_dirty_gen();
        }));
        // Arm write protection BEFORE reading tile bytes so any concurrent CPU
        // streaming write queues a clean re-sync on the next draw.
        handle.reprotect(false);
        handle
    }
}

/// Precompute per-mip tiling geometry matching [`size_calculator::get_block_linear_texture_size`].
fn build_mip_layouts(info: &TextureInfo, size_info: &SizeInfo) -> Vec<MipTileLayout> {
    let bw = i32::from(info.format_info.block_width).max(1);
    let bh = i32::from(info.format_info.block_height).max(1);
    let bpp = i32::from(info.format_info.bytes_per_pixel).max(1);
    let gob_blocks_in_y = info.gob_blocks_in_y.max(1);
    let gob_blocks_in_z = info.gob_blocks_in_z.max(1);
    let gob_blocks_in_tile_x = info.gob_blocks_in_tile_x.max(1);
    let gob_width = (GOB_STRIDE / bpp) * gob_blocks_in_tile_x;
    let gob_height = gob_blocks_in_y * GOB_HEIGHT;
    let blks_per_gob_x = (GOB_STRIDE / bpp).max(1);

    let mut mip_gob_y = gob_blocks_in_y;
    let levels = info.levels.min(size_info.levels()).max(0);
    let mut mips = Vec::with_capacity(levels as usize);

    for level in 0..levels {
        let mip_w = (info.width >> level).max(1);
        let mip_h = (info.height >> level).max(1);
        let w_blocks = div_round_up_i32(mip_w, bw);
        let h_blocks = div_round_up_i32(mip_h, bh);

        while h_blocks <= (mip_gob_y >> 1) * GOB_HEIGHT && mip_gob_y != 1 {
            mip_gob_y >>= 1;
        }

        let raw_w_gobs = div_round_up_i32(w_blocks * bpp, GOB_STRIDE);
        let alignment = if 1 < gob_blocks_in_z || w_blocks <= gob_width || h_blocks <= gob_height {
            1
        } else {
            gob_blocks_in_tile_x
        };
        let width_in_gobs = align_up_i32(raw_w_gobs, alignment);
        let col_bytes = (mip_gob_y as u64) * (GOB_SIZE as u64);
        let rob_size = (width_in_gobs as u64) * col_bytes;
        let mip_offset = u64::try_from(size_info.get_mip_offset(level)).unwrap_or(0);
        let level_size = u64::try_from(size_info.level_sizes[level as usize]).unwrap_or(0);

        let kind = if rob_size >= SPARSE_PAGE_SIZE
            && (rob_size % SPARSE_PAGE_SIZE) == 0
            && col_bytes > 0
            && (SPARSE_PAGE_SIZE % col_bytes) == 0
        {
            let tile_w_gobs = (SPARSE_PAGE_SIZE / col_bytes) as i32;
            MipTileKind::Tiled64K {
                tile_w_blocks: tile_w_gobs * blks_per_gob_x,
                tile_h_blocks: mip_gob_y * GOB_HEIGHT,
            }
        } else if rob_size > SPARSE_PAGE_SIZE {
            MipTileKind::RobRows {
                tile_h_blocks: mip_gob_y * GOB_HEIGHT,
            }
        } else {
            MipTileKind::FullMip
        };

        mips.push(MipTileLayout {
            level,
            mip_w,
            mip_h,
            w_blocks,
            h_blocks,
            mip_gob_y,
            aligned_w_blocks: width_in_gobs * blks_per_gob_x,
            mip_offset,
            level_size,
            rob_size,
            kind,
        });
    }

    mips
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::FormatInfo;
    use ryujinx_graphics_gal::{DepthStencilMode, Format, SwizzleComponent, Target};

    #[test]
    fn mkw_sparse_mip_layouts_match_64k_tiles_and_mip_tail() {
        let info = TextureInfo {
            gpu_address: 0x82_0f9b_0000,
            width: 8192,
            height: 8192,
            depth_or_layers: 68,
            levels: 12,
            samples_in_x: 1,
            samples_in_y: 1,
            stride: 0,
            is_linear: false,
            gob_blocks_in_y: 8,
            gob_blocks_in_z: 1,
            gob_blocks_in_tile_x: 16,
            ampere_gob: true,
            target: Target::Texture2DArray,
            format_info: FormatInfo::new(Format::Bc6HUfloat, 4, 4, 16, 4),
            depth_stencil_mode: DepthStencilMode::Depth,
            swizzle_r: SwizzleComponent::Red,
            swizzle_g: SwizzleComponent::Green,
            swizzle_b: SwizzleComponent::Blue,
            swizzle_a: SwizzleComponent::One,
        };
        let si = info.calculate_size_info(0);
        assert_eq!(si.total_size_u64, 0x1_6AD8_0000);
        let mips = build_mip_layouts(&info, &si);
        assert_eq!(mips.len(), 12);
        // Mips 0..=5 (8192 down to 256) are exact 64 KiB 64x64-block (256x256 px) tiles.
        for lvl in 0..=5 {
            assert!(
                matches!(
                    mips[lvl].kind,
                    MipTileKind::Tiled64K {
                        tile_w_blocks: 64,
                        tile_h_blocks: 64
                    }
                ),
                "level {lvl} expected Tiled64K 64x64, got {:?}",
                mips[lvl].kind
            );
        }
        // Mips 6..=11 (128 down to 4) are FullMip inside the trailing 64 KiB mip-tail page.
        for lvl in 6..12 {
            assert!(
                matches!(mips[lvl].kind, MipTileKind::FullMip),
                "level {lvl} expected FullMip, got {:?}",
                mips[lvl].kind
            );
        }
    }
}
