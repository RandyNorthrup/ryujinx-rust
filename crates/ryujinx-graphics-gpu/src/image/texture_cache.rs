// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Texture cache: the central registry that finds or creates textures for a
//! given guest memory range and resolves overlaps/views between them.
//!
//! Corresponds to C# `Ryujinx.Graphics.Gpu.Image.TextureCache`. This module
//! currently provides the self-contained classification logic -- deciding
//! whether a texture is a good candidate for resolution upscaling
//! (`is_upscale_compatible`/`upscale_safe_mode`) and the render/copy width
//! heuristic (`get_minimum_width_in_gob`). The `FindOrCreateTexture` family
//! (the `MultiRangeList<Texture>` storage, overlap detection, and host-texture
//! creation through the renderer) is layered on next.

// The cache struct + FindOrCreateTexture arrive next; until then only the
// classification logic below is exercised (by tests).
#![allow(dead_code)]

use std::collections::VecDeque;
use std::sync::{Arc, Weak};

use ryujinx_common::utilities::bit_utils::{align_down_i32, align_up_i32};
use ryujinx_graphics_gal::Renderer;
use ryujinx_graphics_gal::Target;
use ryujinx_memory::range::{AddressRange, MultiRange, MultiRangeItem, MultiRangeList};

use crate::constants::{GOB_ALIGNMENT, STRIDE_ALIGNMENT};
use crate::engine::twod::TwodTexture;
use crate::gpu_context::GpuContext;
use crate::image::auto_delete_cache::AutoDeleteCache;
use crate::image::texture::Texture;
use crate::image::texture_group::TextureGroup;
use crate::image::{
    FormatInfo, TextureInfo, TextureMatchQuality, TextureScaleMode, TextureSearchFlags,
};
use crate::memory::PhysicalMemory;

/// A texture stored in the cache's range index, pairing the shared texture with
/// a snapshot of its guest range (the [`MultiRangeItem`] key). The snapshot is
/// refreshed when the texture is re-added after a remap.
struct CachedTexture<R: Renderer> {
    texture: Arc<Texture<R>>,
    range: MultiRange,
}

// Manual `Clone` (deriving would wrongly require `R: Clone`).
impl<R: Renderer> Clone for CachedTexture<R> {
    fn clone(&self) -> Self {
        Self {
            texture: Arc::clone(&self.texture),
            range: self.range.clone(),
        }
    }
}

impl<R: Renderer> MultiRangeItem for CachedTexture<R> {
    fn range(&self) -> &MultiRange {
        &self.range
    }
}

impl<R: Renderer> PartialEq for CachedTexture<R> {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.texture, &other.texture)
    }
}

/// Parameters for [`TextureCache::find_or_create_texture_for_copy`], the
/// 2D-engine blit texture lookup. Bundles the boolean/format/hint arguments of
/// the C# `FindOrCreateTexture(.., ulong offset, FormatInfo, bool depthAlias,
/// bool shouldCreate, bool preferScaling, Size sizeHint)` overload.
#[derive(Clone, Copy)]
pub struct CopyTextureParams {
    /// Offset added to the packed GPU address of the copy texture.
    pub offset: u64,
    /// Format information of the copy texture.
    pub format_info: FormatInfo,
    /// Allow aliasing between colour and depth formats.
    pub depth_alias: bool,
    /// Create a new texture if none is found in the cache.
    pub should_create: bool,
    /// Scale the texture from the start.
    pub prefer_scaling: bool,
    /// Minimum used-width hint, fed to the GOB-minimum-width heuristic.
    pub size_hint_width: i32,
    /// When `true`, caller will immediately overwrite or manually synchronize
    /// the returned texture (skips redundant CPU->GPU upload before full 2D overwrite).
    pub skip_sync: bool,
}

/// The central texture cache: indexes textures by guest memory range (for
/// overlap queries) and owns the [`AutoDeleteCache`] that governs their
/// lifetime. Corresponds to C# `TextureCache`.
pub struct TextureCache<R: Renderer> {
    context: Arc<GpuContext<R>>,
    physical_memory: Arc<PhysicalMemory>,
    /// Textures indexed by guest range, for overlap lookups.
    textures: MultiRangeList<CachedTexture<R>>,
    /// Textures whose GPU VA mappings have been unmapped/partially mapped at
    /// least once, so subsequent remaps refresh their pool references (mirrors
    /// C# `TextureCache._partiallyMappedTextures`).
    partially_mapped_textures: Vec<Weak<Texture<R>>>,
    /// The automatic-deletion (LRU) cache governing texture lifetime.
    cache: AutoDeleteCache<R>,
    /// Monotonic counter bumped when a large (`>= 1 MiB`) block-linear texture
    /// enters or leaves the range index (used by `BdaPageTable` to avoid pinning
    /// gigabytes of swizzled texture DRAM as zero-copy BDA host slabs).
    large_bl_gen: u64,
    /// Monotonic generation bumped only when render-target / overlapping texture
    /// lookups in `StateUpdater` could change (new non-sampler texture, new
    /// overlapping texture, unmap overlap, or non-disposed removal), avoiding
    /// RT cache thrashing from unrelated sampled-texture pool evictions.
    rt_cache_gen: u64,
    /// Live native sparse virtual textures (`SPARSE_BINDING | SPARSE_RESIDENCY`),
    /// synced in place via [`Self::sync_sparse_textures`] on page-table remaps,
    /// DMA writes, or tracked CPU writes.
    sparse_textures: Vec<Weak<Texture<R>>>,
    /// Last `MemoryManager::remap_generation()` observed by `sync_sparse_textures`.
    last_sparse_remap_gen: u64,
    /// Last `global_sparse_dirty_gen()` observed by `sync_sparse_textures`.
    last_sparse_dirty_gen: u64,
    /// Bounded LRU queue of pool-owned sampled storage textures for VRAM
    /// pressure eviction (non-direct-bindless stale textures >= 64 KiB).
    sampler_lru: VecDeque<(Weak<Texture<R>>, u64)>,
    /// Approximate total host bytes tracked in `sampler_lru`.
    sampler_lru_bytes: u64,
    /// Soft host VRAM budget for sampled pool textures (tuned by `VramUsageMode`).
    sampler_budget_bytes: u64,
    /// Last presented frame number at which live `VK_EXT_memory_budget` pressure
    /// eviction was evaluated (rate-limited across real frames, not intra-frame
    /// `sequence_number` bumps).
    last_vram_pressure_frame: u64,
}

impl<R: Renderer> TextureCache<R> {
    /// Create an empty texture cache for the given context/memory.
    #[must_use]
    pub fn new(context: Arc<GpuContext<R>>, physical_memory: Arc<PhysicalMemory>) -> Self {
        let sampler_budget_bytes =
            Self::sampler_budget_for_mode(context.config().vram_usage_mode, 0);
        Self {
            context,
            physical_memory,
            textures: MultiRangeList::new(),
            partially_mapped_textures: Vec::new(),
            cache: AutoDeleteCache::new(),
            large_bl_gen: 0,
            rt_cache_gen: 1,
            sparse_textures: Vec::new(),
            last_sparse_remap_gen: u64::MAX,
            last_sparse_dirty_gen: u64::MAX,
            sampler_lru: VecDeque::new(),
            sampler_lru_bytes: 0,
            sampler_budget_bytes,
            last_vram_pressure_frame: u64::MAX,
        }
    }

    const fn sampler_budget_for_mode(
        mode: crate::graphics_config::VramUsageMode,
        maximum_gpu_memory: u64,
    ) -> u64 {
        const MIB: u64 = 1024 * 1024;
        let (pct, min_cap, max_cap) = match mode {
            crate::graphics_config::VramUsageMode::Conservative => (30u64, 512 * MIB, 1536 * MIB),
            crate::graphics_config::VramUsageMode::Balanced => (50u64, 1024 * MIB, 3584 * MIB),
            crate::graphics_config::VramUsageMode::Aggressive => (65u64, 1536 * MIB, 5120 * MIB),
            crate::graphics_config::VramUsageMode::HighEnd => (80u64, 2048 * MIB, 10240 * MIB),
        };
        if maximum_gpu_memory == 0 {
            return max_cap;
        }
        let scaled = (maximum_gpu_memory / 100).saturating_mul(pct);
        if scaled < min_cap {
            min_cap
        } else if scaled > max_cap {
            max_cap
        } else {
            scaled
        }
    }

    /// Proactively trims genuinely stale cached textures whenever live host VRAM
    /// usage (`VK_EXT_memory_budget`) crosses 92% of the OS-reported budget or
    /// drops below 192 MiB of headroom, rate-limited by real presented frames so
    /// active 4K render targets, swapchain backbuffers, and ASTC arrays never
    /// thrash with synchronous GPU-to-CPU flushes.
    fn evict_for_vram_pressure(&mut self) {
        let cur_frame = self.context.frame_number();
        if self.last_vram_pressure_frame != u64::MAX
            && cur_frame.saturating_sub(self.last_vram_pressure_frame) < 15
        {
            return;
        }
        self.last_vram_pressure_frame = cur_frame;

        let (used_mib, budget_mib) = self.context.renderer().vram_usage_mib();
        if budget_mib == 0 {
            return;
        }
        let high_water = (budget_mib * 92) / 100;
        let headroom = budget_mib.saturating_sub(used_mib);
        if used_mib < high_water && headroom >= 192 {
            return;
        }

        // 1. Drain genuinely idle (>= 60 frames untouched) AutoDeleteCache
        // textures down to 75% of budget without touching active-frame 4K RTs,
        // backbuffers, or previous-frame auto-exposure targets.
        let target_auto = (self.cache.max_cache_memory_usage() * 3) / 4;
        let evicted = self
            .cache
            .evict_to_target_idle(target_auto, 32, cur_frame, 60);
        for dead in evicted {
            self.remove_texture_from_cache(&dead);
        }

        // 2. Trim genuinely idle non-bindless sampled textures down to 85% of
        // budget, keeping active textures (>= 90 frames) and CPU-decoded ASTC
        // arrays (>= 240 frames) resident.
        let target_sampler = (self.sampler_budget_bytes * 85) / 100;
        if self.sampler_lru_bytes > target_sampler {
            let mut scanned = 0usize;
            let max_scan = self.sampler_lru.len().min(128);
            while self.sampler_lru_bytes > target_sampler && scanned < max_scan {
                let Some((weak, entry_bytes)) = self.sampler_lru.pop_front() else {
                    break;
                };
                scanned += 1;
                let Some(tex) = weak.upgrade() else {
                    self.sampler_lru_bytes = self.sampler_lru_bytes.saturating_sub(entry_bytes);
                    continue;
                };
                if tex.is_disposed() {
                    self.sampler_lru_bytes = self.sampler_lru_bytes.saturating_sub(entry_bytes);
                    continue;
                }
                let min_idle = if tex.is_astc() { 240 } else { 90 };
                if tex.is_direct_bindless()
                    || tex.is_actively_bound()
                    || tex.is_gpu_modified()
                    || cur_frame.saturating_sub(tex.last_used_frame()) < min_idle
                {
                    self.sampler_lru.push_back((weak, entry_bytes));
                    continue;
                }
                self.sampler_lru_bytes = self.sampler_lru_bytes.saturating_sub(entry_bytes);
                tex.remove_from_pools();
            }
        }
    }

    /// Track a newly created sampled storage texture and evict stale
    /// non-bindless sampled textures from their texture pools when host VRAM
    /// exceeds `sampler_budget_bytes`.
    fn track_sampled_texture(&mut self, texture: &Arc<Texture<R>>) {
        let bytes = texture.cache_accounting_size();
        if bytes < 64 * 1024 {
            return;
        }
        let cur_seq = self.context.sequence_number();
        let cur_frame = self.context.frame_number();
        texture.touch_used_seq(cur_seq);
        texture.touch_used_frame(cur_frame);
        self.sampler_lru.push_back((Arc::downgrade(texture), bytes));
        self.sampler_lru_bytes = self.sampler_lru_bytes.saturating_add(bytes);

        if self.sampler_lru_bytes <= self.sampler_budget_bytes {
            return;
        }
        let target_bytes = (self.sampler_budget_bytes * 7) / 8;
        let base_idle_frames: u64 = if self.sampler_lru_bytes > (self.sampler_budget_bytes * 3) / 2
        {
            30
        } else {
            120
        };
        let mut scanned = 0usize;
        let max_scan = self.sampler_lru.len().min(256);
        while self.sampler_lru_bytes > target_bytes && scanned < max_scan {
            let Some((weak, entry_bytes)) = self.sampler_lru.pop_front() else {
                break;
            };
            scanned += 1;
            let Some(tex) = weak.upgrade() else {
                self.sampler_lru_bytes = self.sampler_lru_bytes.saturating_sub(entry_bytes);
                continue;
            };
            if tex.is_disposed() {
                self.sampler_lru_bytes = self.sampler_lru_bytes.saturating_sub(entry_bytes);
                continue;
            }
            let min_idle = if tex.is_astc() {
                base_idle_frames.max(240)
            } else {
                base_idle_frames
            };
            if tex.is_direct_bindless()
                || tex.is_actively_bound()
                || tex.is_gpu_modified()
                || cur_frame.saturating_sub(tex.last_used_frame()) < min_idle
            {
                self.sampler_lru.push_back((weak, entry_bytes));
                continue;
            }
            self.sampler_lru_bytes = self.sampler_lru_bytes.saturating_sub(entry_bytes);
            tex.remove_from_pools();
        }
    }

    /// Find an existing live sparse virtual texture matching `info` or create
    /// a new Vulkan `SPARSE_BINDING | SPARSE_RESIDENCY` texture and perform its
    /// initial mapped-tile synchronization.
    pub fn find_or_create_sparse_texture(
        &mut self,
        info: TextureInfo,
        size_info: ryujinx_graphics_texture::size_info::SizeInfo,
        memory_manager: &crate::memory::MemoryManager,
    ) -> Arc<Texture<R>> {
        let mut found: Option<Arc<Texture<R>>> = None;
        self.sparse_textures.retain(|w| {
            let Some(tex) = w.upgrade() else {
                return false;
            };
            if tex.is_disposed() {
                return false;
            }
            if found.is_none() && tex.info() == info {
                found = Some(tex);
            }
            true
        });
        if let Some(tex) = found {
            let mut flushed_tex: std::collections::HashSet<usize> =
                std::collections::HashSet::new();
            let textures = &self.textures;
            let mut flush_pa = |pa: u64, size: u64| {
                textures.for_each_overlap_range(pa, size, |cand| {
                    if !cand.texture.is_disposed()
                        && cand.texture.is_gpu_modified()
                        && flushed_tex.insert(Arc::as_ptr(&cand.texture) as usize)
                    {
                        cand.texture.flush_if_modified();
                    }
                });
            };
            tex.sync_sparse(memory_manager, &[], &mut flush_pa);
            return tex;
        }
        let tex = Texture::new_sparse(
            Arc::clone(&self.context),
            Arc::clone(&self.physical_memory),
            info,
            size_info,
        );
        tex.create_sparse_host_texture();
        {
            let mut flushed_tex: std::collections::HashSet<usize> =
                std::collections::HashSet::new();
            let textures = &self.textures;
            let mut flush_pa = |pa: u64, size: u64| {
                textures.for_each_overlap_range(pa, size, |cand| {
                    if !cand.texture.is_disposed()
                        && cand.texture.is_gpu_modified()
                        && flushed_tex.insert(Arc::as_ptr(&cand.texture) as usize)
                    {
                        cand.texture.flush_if_modified();
                    }
                });
            };
            tex.sync_sparse(memory_manager, &[], &mut flush_pa);
        }
        self.sparse_textures.push(Arc::downgrade(&tex));
        self.last_sparse_remap_gen = memory_manager.remap_generation();
        self.last_sparse_dirty_gen = super::sparse_virtual_texture::global_sparse_dirty_gen();
        tex
    }

    /// Incrementally synchronize all live sparse virtual textures whenever GPU
    /// page tables (`NVGPU_AS_IOCTL_REMAP`), DMA writes, GPU-alias writes, or
    /// tracked CPU writes have occurred. Fast-paths in ~1-2 ns when idle.
    pub fn sync_sparse_textures(
        &mut self,
        memory_manager: &crate::memory::MemoryManager,
        buffer_cache: Option<&crate::memory::BufferCache>,
    ) {
        if self.sparse_textures.is_empty() {
            return;
        }
        static SPARSE_DIAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        static PROBE_TICK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let diag = *SPARSE_DIAG.get_or_init(|| std::env::var_os("RYUJINX_SPARSE_DIAG").is_some());
        if diag {
            let tick = PROBE_TICK.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if tick > 0 && tick % 25_000 == 0 {
                self.diag_probe_sparse_overlaps(tick, buffer_cache);
            }
        }
        let remap_gen = memory_manager.remap_generation();
        let dirty_gen = super::sparse_virtual_texture::global_sparse_dirty_gen();
        if remap_gen == self.last_sparse_remap_gen && dirty_gen == self.last_sparse_dirty_gen {
            return;
        }
        self.last_sparse_remap_gen = remap_gen;
        self.last_sparse_dirty_gen = dirty_gen;

        let gpu_mod_pas = super::sparse_virtual_texture::drain_pending_gpu_mod_pas();
        let mut flushed_tex: std::collections::HashSet<usize> = std::collections::HashSet::new();
        let textures = &self.textures;
        let mut flush_pa = |pa: u64, size: u64| {
            textures.for_each_overlap_range(pa, size, |cand| {
                if !cand.texture.is_disposed()
                    && cand.texture.is_gpu_modified()
                    && flushed_tex.insert(Arc::as_ptr(&cand.texture) as usize)
                {
                    cand.texture.flush_if_modified();
                }
            });
            if let Some(bc) = buffer_cache {
                if bc.is_range_modified(pa, size) {
                    bc.flush_range(pa, size);
                }
            }
        };

        self.sparse_textures.retain(|w| {
            let Some(tex) = w.upgrade() else {
                return false;
            };
            if tex.is_disposed() {
                return false;
            }
            tex.sync_sparse(memory_manager, &gpu_mod_pas, &mut flush_pa);
            true
        });
    }

    fn diag_probe_sparse_overlaps(
        &self,
        tick: u64,
        buffer_cache: Option<&crate::memory::BufferCache>,
    ) {
        for w in &self.sparse_textures {
            let Some(stex) = w.upgrade() else {
                continue;
            };
            if stex.is_disposed() {
                continue;
            }
            let sinfo = stex.info();
            let pas = stex.sparse_mapped_pas();
            if pas.is_empty() {
                continue;
            }
            let mut tex_hits = 0usize;
            let mut tex_mod_hits = 0usize;
            let mut buf_mod_hits = 0usize;
            let mut sample_tex_msg = String::new();
            let mut sample_buf_msg = String::new();
            for &(va, pa) in &pas {
                let mut hit_here = false;
                self.textures.for_each_overlap_range(pa, 65_536, |cand| {
                    if cand.texture.is_disposed() {
                        return;
                    }
                    hit_here = true;
                    let gmod = cand.texture.is_gpu_modified();
                    if gmod {
                        tex_mod_hits += 1;
                    }
                    if sample_tex_msg.is_empty() || (gmod && !sample_tex_msg.contains("gmod=true")) {
                        let ci = cand.texture.info();
                        sample_tex_msg = format!(
                            "va={:#x}->{:#x} {}x{}x{} {:?} lin={} gmod={gmod} sparse_va={va:#x} pa={pa:#x}",
                            ci.gpu_address,
                            cand.range.base_address(),
                            ci.width,
                            ci.height,
                            ci.depth_or_layers,
                            ci.format_info.format,
                            ci.is_linear,
                        );
                    }
                });
                if hit_here {
                    tex_hits += 1;
                }
                if let Some(bc) = buffer_cache {
                    if bc.is_range_modified(pa, 65_536) {
                        buf_mod_hits += 1;
                        if sample_buf_msg.is_empty() {
                            sample_buf_msg = format!("sparse_va={va:#x} pa={pa:#x}");
                        }
                    }
                }
            }
            eprintln!(
                "[sparse-ov] tick={tick} va={:#x} {}x{}x{} {:?} mapped={} tex_ov={tex_hits}(gmod={tex_mod_hits}) buf_mod={buf_mod_hits} ex_tex=[{sample_tex_msg}] ex_buf=[{sample_buf_msg}]",
                sinfo.gpu_address,
                sinfo.width,
                sinfo.height,
                sinfo.depth_or_layers,
                sinfo.format_info.format,
                pas.len(),
            );
        }
    }

    /// Notify live sparse virtual textures of a DMA write over `[gpu_va, gpu_va + size)`.
    pub fn invalidate_sparse_va_range(&self, gpu_va: u64, size: u64) {
        if self.sparse_textures.is_empty() || size == 0 {
            return;
        }
        for w in &self.sparse_textures {
            if let Some(tex) = w.upgrade() {
                if !tex.is_disposed() {
                    tex.mark_sparse_va_dirty(gpu_va, size);
                }
            }
        }
    }

    /// Handle GPU virtual address unmap/remap events on `unmapped` physical
    /// regions (mirrors C# `TextureCache.MemoryUnmappedHandler`).
    ///
    /// Marks every overlapping cached texture as unmapped (clearing GPU-modified
    /// flags on the unmapped slices) and returns the list of live textures
    /// whose pool mappings must be refreshed after the page-table update
    /// finishes.
    pub fn memory_unmapped_handler(&mut self, unmapped: &MultiRange) -> Vec<Arc<Texture<R>>> {
        let overlaps = self.find_overlaps(unmapped);
        for tex in &overlaps {
            tex.unmapped(unmapped);
        }
        if overlaps.is_empty() && self.partially_mapped_textures.is_empty() {
            return Vec::new();
        }
        if !overlaps.is_empty() {
            self.rt_cache_gen = self.rt_cache_gen.wrapping_add(1);
        }
        for tex in &overlaps {
            let already = self
                .partially_mapped_textures
                .iter()
                .any(|w| w.upgrade().is_some_and(|e| Arc::ptr_eq(&e, tex)));
            if !already {
                self.partially_mapped_textures.push(Arc::downgrade(tex));
            }
        }
        let mut live = Vec::with_capacity(self.partially_mapped_textures.len());
        self.partially_mapped_textures.retain(|w| {
            if let Some(t) = w.upgrade() {
                if !t.is_disposed() {
                    live.push(t);
                    return true;
                }
            }
            false
        });
        live
    }

    /// Configure the `AutoDeleteCache`'s memory budget from the host CPU memory
    /// size and the backend's reported GPU memory. Mirrors C#
    /// `TextureCache.Initialize`.
    ///
    /// # Panics
    ///
    /// Panics if GPU capabilities are unavailable (call after `set_gpu_thread`).
    pub fn initialize(&mut self, cpu_memory_size: u64) {
        let maximum_gpu_memory = self.context.capabilities().maximum_gpu_memory;
        let mode = self.context.config().vram_usage_mode;
        self.sampler_budget_bytes = Self::sampler_budget_for_mode(mode, maximum_gpu_memory);
        self.cache
            .initialize_with_mode(maximum_gpu_memory, cpu_memory_size, mode);
    }

    /// The GPU context this cache belongs to.
    #[must_use]
    pub const fn context(&self) -> &Arc<GpuContext<R>> {
        &self.context
    }

    /// The physical memory this cache's textures are mapped in.
    #[must_use]
    pub const fn physical_memory(&self) -> &Arc<PhysicalMemory> {
        &self.physical_memory
    }

    /// Index a texture by its current guest range (used by the find/create
    /// path when a new texture is registered).
    pub fn add_to_index(&mut self, texture: &Arc<Texture<R>>) {
        let range = texture.range();
        if !texture.info().is_linear && Self::range_byte_size(&range) >= 1024 * 1024 {
            self.large_bl_gen = self.large_bl_gen.wrapping_add(1);
        }
        self.textures.add(CachedTexture {
            texture: Arc::clone(texture),
            range,
        });
    }

    #[inline]
    fn range_byte_size(range: &MultiRange) -> u64 {
        let mut total = 0u64;
        for i in 0..range.count() {
            total = total.saturating_add(range.get_sub_range(i).size());
        }
        total
    }

    /// Generation counter for large (`>= 1 MiB`) cached block-linear textures.
    #[must_use]
    pub const fn large_block_linear_generation(&self) -> u64 {
        self.large_bl_gen
    }

    /// Generation counter for render-target / overlapping texture cache state.
    #[inline]
    #[must_use]
    pub const fn rt_cache_generation(&self) -> u64 {
        self.rt_cache_gen
    }

    /// Returns sorted, merged `[start_pa, end_pa)` physical intervals covered
    /// by live large (`>= 1 MiB`) block-linear textures in this cache.
    #[must_use]
    pub fn collect_large_block_linear_pa_ranges(&self) -> Vec<(u64, u64)> {
        let mut intervals: Vec<(u64, u64)> = Vec::new();
        self.textures
            .for_each_overlap_range(0, u64::MAX, |candidate| {
                let tex = &candidate.texture;
                if tex.is_disposed() || tex.info().is_linear {
                    return;
                }
                if Self::range_byte_size(&candidate.range) < 1024 * 1024 {
                    return;
                }
                for i in 0..candidate.range.count() {
                    let sub = candidate.range.get_sub_range(i);
                    let addr = sub.address();
                    let size = sub.size();
                    if addr != crate::memory::PTE_UNMAPPED && size != 0 {
                        intervals.push((addr, addr.saturating_add(size)));
                    }
                }
            });
        intervals.sort_unstable();
        let mut merged: Vec<(u64, u64)> = Vec::with_capacity(intervals.len());
        for (s, e) in intervals {
            if let Some(last) = merged.last_mut() {
                if s <= last.1 {
                    last.1 = last.1.max(e);
                    continue;
                }
            }
            merged.push((s, e));
        }
        merged
    }

    /// All cached textures whose range overlaps `range`.
    #[must_use]
    pub fn find_overlaps(&self, range: &MultiRange) -> Vec<Arc<Texture<R>>> {
        self.textures
            .find_overlaps_multi(range)
            .into_iter()
            .map(|c| c.texture)
            .filter(|t| !t.is_disposed())
            .collect()
    }

    /// Number of textures in the range index.
    #[must_use]
    pub fn indexed_count(&self) -> usize {
        self.textures.count()
    }

    /// Releases every cached texture and breaks all `Arc<Texture<R>>` parent/view
    /// and copy-dependency cycles so `GpuContext`, `ThreadedRenderer`, and
    /// `VulkanDevice` drop deterministically on session shutdown.
    pub fn dispose(&mut self) {
        let mut to_dispose = self.cache.drain_all();
        self.textures.for_each_overlap_range(0, u64::MAX, |c| {
            to_dispose.push(Arc::clone(&c.texture));
        });
        self.textures = MultiRangeList::new();
        for w in self.sparse_textures.drain(..) {
            if let Some(tex) = w.upgrade() {
                to_dispose.push(tex);
            }
        }
        for (w, _) in self.sampler_lru.drain(..) {
            if let Some(tex) = w.upgrade() {
                to_dispose.push(tex);
            }
        }
        self.sampler_lru_bytes = 0;
        self.partially_mapped_textures.clear();
        for tex in to_dispose {
            tex.dispose_for_shutdown();
        }
    }

    /// Print a live `TextureCache` breakdown to stderr (`RYUJINX_DIAG_STATS=1`).
    pub fn dump_diag_stats(&self) {
        let mut seen: std::collections::HashSet<usize> = std::collections::HashSet::new();
        let mut total_cnt = 0usize;
        let mut sparse_cnt = 0usize;
        let mut direct_bindless_cnt = 0usize;
        let mut total_guest = 0u64;
        let mut total_host = 0u64;
        let mut by_fmt: std::collections::HashMap<String, (usize, u64)> =
            std::collections::HashMap::new();
        let mut largest: Vec<(u64, String)> = Vec::new();

        let mut visit = |tex: &Arc<Texture<R>>, guest_bytes: u64| {
            if tex.is_disposed() {
                return;
            }
            let ptr = Arc::as_ptr(tex) as usize;
            if !seen.insert(ptr) {
                return;
            }
            total_cnt += 1;
            let host_bytes = tex.cache_accounting_size();
            total_guest = total_guest.saturating_add(guest_bytes);
            total_host = total_host.saturating_add(host_bytes);
            if tex.is_sparse_virtual() {
                sparse_cnt += 1;
            }
            if tex.is_direct_bindless() {
                direct_bindless_cnt += 1;
            }
            let info = tex.info();
            let fmt_key = format!("{:?}", info.format_info.format);
            let e = by_fmt.entry(fmt_key.clone()).or_insert((0, 0));
            e.0 += 1;
            e.1 = e.1.saturating_add(host_bytes);
            if host_bytes >= 8 * 1024 * 1024 {
                largest.push((
                    host_bytes,
                    format!(
                        "{}x{}x{}x{}({fmt_key},lin={},sp={},db={})={}MiB",
                        info.width,
                        info.height,
                        info.depth_or_layers,
                        info.levels,
                        u8::from(info.is_linear),
                        u8::from(tex.is_sparse_virtual()),
                        u8::from(tex.is_direct_bindless()),
                        host_bytes / (1024 * 1024),
                    ),
                ));
            }
        };

        self.textures.for_each_overlap_range(0, u64::MAX, |c| {
            visit(&c.texture, Self::range_byte_size(&c.range));
        });
        for w in &self.sparse_textures {
            if let Some(t) = w.upgrade() {
                visit(&t, 0);
            }
        }
        let mut fmts: Vec<(u64, usize, String)> =
            by_fmt.into_iter().map(|(k, (c, s))| (s, c, k)).collect();
        fmts.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
        let fmt_str: Vec<String> = fmts
            .iter()
            .take(10)
            .map(|(s, c, k)| format!("{k}:{c}={}MiB", s / (1024 * 1024)))
            .collect();
        largest.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
        let top_str: Vec<String> = largest.into_iter().take(12).map(|(_, s)| s).collect();
        eprintln!(
            "[diag-tex] live={total_cnt} (sparse={sparse_cnt} db={direct_bindless_cnt}) guest={}MiB host={}MiB | auto_del={}/{}MiB | samp_lru={}({}MiB/{}MiB) | fmts=[{}] | top=[{}]",
            total_guest / (1024 * 1024),
            total_host / (1024 * 1024),
            self.cache.total_size() / (1024 * 1024),
            self.cache.max_cache_memory_usage() / (1024 * 1024),
            self.sampler_lru.len(),
            self.sampler_lru_bytes / (1024 * 1024),
            self.sampler_budget_bytes / (1024 * 1024),
            fmt_str.join(", "),
            top_str.join(", "),
        );
    }

    /// Lift a texture to the most-recently-used position of the deletion cache,
    /// keeping it alive (and removing any evicted texture from the range index).
    /// Mirrors C# `TextureCache.Lift`.
    pub fn lift(&mut self, texture: &Arc<Texture<R>>) {
        let cur_frame = self.context.frame_number();
        if let Some(evicted) = self.cache.lift_with_frame(texture, cur_frame, 8) {
            self.remove_texture_from_cache(&evicted);
        }
        for evicted in self.cache.evict_over_budget_idle(16, cur_frame, 8) {
            self.remove_texture_from_cache(&evicted);
        }
    }

    /// Find an already-cached texture that exactly matches `info` at guest
    /// `address`, preferring the most recently GPU-modified candidate. Returns
    /// `None` if no exact match is registered.
    ///
    /// This is the perfect-match lookup half of C# `FindOrCreateTexture`; the
    /// create/overlap/view path (and synchronizing the returned texture's
    /// memory) is layered on next. When `range` is omitted, only a matching,
    /// never-remapped GPU virtual address is accepted -- matching by physical
    /// range (C# `CompareRange`) needs the GPU memory manager and is not yet implemented.
    #[must_use]
    pub fn find_matching_texture(
        &self,
        address: u64,
        info: &TextureInfo,
        flags: TextureSearchFlags,
        range: Option<&MultiRange>,
    ) -> Option<Arc<Texture<R>>> {
        let mut best: Option<Arc<Texture<R>>> = None;
        let mut best_sequence = 0;

        self.textures
            .for_each_overlap_range(address, 1, |candidate| {
                let overlap = &candidate.texture;

                if overlap.is_disposed() {
                    return;
                }

                if overlap.is_exact_match(info, flags) == TextureMatchQuality::NoMatch {
                    return;
                }

                if let Some(range) = range {
                    if overlap.range() != *range {
                        return;
                    }
                } else if overlap.info().gpu_address != info.gpu_address
                    || overlap.changed_mapping()
                {
                    return;
                }

                let sequence = overlap
                    .with_group(TextureGroup::modified_sequence)
                    .unwrap_or(0);
                if best.is_none() || sequence > best_sequence {
                    best_sequence = sequence;
                    best = Some(Arc::clone(overlap));
                }
            });

        best
    }

    /// Fast exact-match cache lookup using the first physical page `address`
    /// and a lock-free GPU VA page-table generation check, completely bypassing
    /// per-page `MemoryManager::get_physical_regions` walks on ring-buffer TIC
    /// hits (returns `None` on any miss or page-table change).
    #[must_use]
    pub fn find_matching_texture_fast(
        &self,
        address: u64,
        info: &TextureInfo,
        flags: TextureSearchFlags,
        memory_manager: &crate::memory::MemoryManager,
    ) -> Option<Arc<Texture<R>>> {
        let mut best: Option<Arc<Texture<R>>> = None;
        let mut best_sequence = 0;

        self.textures
            .for_each_overlap_range(address, 1, |candidate| {
                let overlap = &candidate.texture;

                if overlap.is_disposed() {
                    return;
                }

                if overlap.is_exact_match(info, flags) == TextureMatchQuality::NoMatch {
                    return;
                }

                if overlap.info().gpu_address != info.gpu_address
                    || overlap.changed_mapping()
                    || !overlap.is_va_mapping_unchanged(memory_manager)
                {
                    return;
                }

                let sequence = overlap
                    .with_group(TextureGroup::modified_sequence)
                    .unwrap_or(0);
                if best.is_none() || sequence > best_sequence {
                    best_sequence = sequence;
                    best = Some(Arc::clone(overlap));
                }
            });

        best
    }

    /// Find an already-cached presentation texture at exact `address` matching
    /// `(width, height, is_linear, format)` regardless of minor `gob_blocks_in_y`
    /// or tail-padding differences between display-service descriptors and the
    /// 3D engine's render-target registers (e.g. Switch 2 `GSV` swapchains).
    ///
    /// Returns the most recently GPU-modified match (lifted and synchronized)
    /// without creating duplicate conflicting host images or evicting the active
    /// render target.
    pub fn find_present_texture(
        &mut self,
        address: u64,
        info: &TextureInfo,
    ) -> Option<Arc<Texture<R>>> {
        let mut best: Option<Arc<Texture<R>>> = None;
        let mut best_key: (bool, bool, i64) = (false, false, i64::MIN);

        self.textures
            .for_each_overlap_range(address, 1, |candidate| {
                let overlap = &candidate.texture;
                if overlap.is_disposed() {
                    return;
                }
                if overlap.range().base_address() != address {
                    return;
                }
                let oinfo = overlap.info();
                if oinfo.width != info.width
                    || oinfo.height != info.height
                    || oinfo.is_linear != info.is_linear
                    || oinfo.target != Target::Texture2D
                    || oinfo.depth_or_layers != 1
                    || oinfo.levels != 1
                    || oinfo.format_info.bytes_per_pixel != info.format_info.bytes_per_pixel
                {
                    return;
                }
                if super::texture_compatibility::format_matches(&oinfo, info, false, false)
                    == TextureMatchQuality::NoMatch
                {
                    return;
                }
                let gpu_mod = overlap.is_gpu_modified();
                let gob_exact = oinfo.gob_blocks_in_y == info.gob_blocks_in_y;
                let seq = overlap
                    .with_group(TextureGroup::modified_sequence)
                    .unwrap_or(0);
                let key = (gpu_mod, gob_exact, seq);
                if best.is_none() || key > best_key {
                    best_key = key;
                    best = Some(Arc::clone(overlap));
                }
            });

        if let Some(existing) = best {
            existing.synchronize_memory();
            self.lift(&existing);
            return Some(existing);
        }
        None
    }

    /// Find a matching cached texture for `info` at `address`, or create one
    /// (reusing a compatible view over an overlapping storage texture when
    /// possible, and flushing incompatible GPU-modified overlaps to guest RAM).
    /// Mirrors C# `TextureCache.FindOrCreateTexture`.
    pub fn find_or_create_texture(
        &mut self,
        address: u64,
        info: TextureInfo,
        flags: TextureSearchFlags,
        range: Option<MultiRange>,
        layer_size: i32,
    ) -> Option<Arc<Texture<R>>> {
        if let Some(existing) = self.find_matching_texture(address, &info, flags, range.as_ref()) {
            if flags.contains(TextureSearchFlags::DISCARD_DATA) {
                existing.discard_data();
            } else {
                existing.synchronize_memory();
            }
            if !flags.contains(TextureSearchFlags::FOR_SAMPLER) {
                self.lift(&existing);
            }
            return Some(existing);
        }

        if flags.contains(TextureSearchFlags::NO_CREATE) {
            return None;
        }

        let size_info = info.calculate_size_info(layer_size);
        let texture_range =
            range.unwrap_or_else(|| MultiRange::single(address, size_info.total_size as u64));
        let scale_mode =
            is_upscale_compatible(&info, flags.contains(TextureSearchFlags::WITH_UPSCALE));

        let is_sampler = flags.contains(TextureSearchFlags::FOR_SAMPLER);
        let discard = flags.contains(TextureSearchFlags::DISCARD_DATA);

        // Check overlapping cached textures for view compatibility, copy
        // dependencies, or flush needed before creating a fresh host texture.
        let overlaps = self.find_overlaps(&texture_range);
        if !overlaps.is_empty() {
            use crate::image::TextureViewCompatibility;

            let caps = self.context.capabilities();
            let mut overlap_info: Vec<(TextureViewCompatibility, i32, i32)> =
                Vec::with_capacity(overlaps.len());
            let mut best_view: Option<(usize, i64)> = None;
            let mut copy_only_idx: Option<usize> = None;

            for (idx, overlap) in overlaps.iter().enumerate() {
                let (mut compat, first_layer, first_level) = overlap.is_view_compatible(
                    &info,
                    &texture_range,
                    is_sampler,
                    size_info.layer_size,
                    caps,
                    flags,
                );
                if compat >= TextureViewCompatibility::FormatAlias {
                    if overlap.is_view() {
                        compat = TextureViewCompatibility::CopyOnly;
                    } else {
                        let seq = overlap
                            .with_group(TextureGroup::modified_sequence)
                            .unwrap_or(0);
                        if best_view.is_none_or(|(_, best_seq)| seq > best_seq) {
                            best_view = Some((idx, seq));
                        }
                    }
                }
                if compat == TextureViewCompatibility::CopyOnly && copy_only_idx.is_none() {
                    copy_only_idx = Some(idx);
                }
                overlap_info.push((compat, first_layer, first_level));
            }

            if let Some((best_idx, _)) = best_view {
                let storage = &overlaps[best_idx];
                let (compat, first_layer, first_level) = overlap_info[best_idx];
                let aliased = compat == TextureViewCompatibility::FormatAlias;
                let view_info = if !is_sampler {
                    info.create_info_for_level_view(&storage.info(), first_level, aliased)
                } else if aliased {
                    info.create_info_with_format(storage.info().format_info)
                } else {
                    info
                };

                if let Some(view) = storage.create_view(
                    view_info,
                    size_info.clone(),
                    texture_range.clone(),
                    first_layer,
                    first_level,
                ) {
                    let view_storage = view.storage_texture();
                    for (idx, overlap) in overlaps.iter().enumerate() {
                        if idx == best_idx {
                            continue;
                        }
                        let (o_compat, o_fl, o_flv) = overlap_info[idx];
                        if o_compat == TextureViewCompatibility::LayoutIncompatible {
                            if !overlap.is_view() && view.data_overlaps(overlap, o_compat) {
                                let _ = Texture::link_layout_incompatible_copy_dependencies(
                                    &view, overlap, false,
                                );
                            }
                        } else if o_compat > TextureViewCompatibility::LayoutIncompatible
                            && !Arc::ptr_eq(&overlap.storage_texture(), &view_storage)
                        {
                            overlap.synchronize_memory();
                            let _ = Texture::link_view_copy_dependency(
                                overlap, &view, o_fl, o_flv, true,
                            );
                        }
                    }
                    if discard {
                        view.discard_data();
                    } else {
                        view.synchronize_memory();
                    }
                    if !is_sampler {
                        if let Some(evicted) = self.cache.add(&view) {
                            self.remove_texture_from_cache(&evicted);
                        }
                    }
                    self.add_to_index(&view);
                    self.rt_cache_gen = self.rt_cache_gen.wrapping_add(1);
                    return Some(view);
                }
            }

            if let Some(copy_idx) = copy_only_idx {
                let overlap = &overlaps[copy_idx];
                let (_, first_layer, first_level) = overlap_info[copy_idx];

                let texture = Texture::new(
                    Arc::clone(&self.context),
                    Arc::clone(&self.physical_memory),
                    info,
                    size_info,
                    texture_range,
                    scale_mode,
                );
                texture.create_default_host_texture();
                texture.initialize_group(false, false);

                let update_from_cpu =
                    texture.width() > overlap.width() || texture.height() > overlap.height();
                if discard || !update_from_cpu {
                    texture.discard_data();
                } else {
                    texture.synchronize_memory();
                }

                overlap.synchronize_memory();
                let _ = Texture::link_view_copy_dependency(
                    overlap,
                    &texture,
                    first_layer,
                    first_level,
                    true,
                );

                for (idx, other) in overlaps.iter().enumerate() {
                    if idx == copy_idx {
                        continue;
                    }
                    let (o_compat, o_fl, o_flv) = overlap_info[idx];
                    if o_compat == TextureViewCompatibility::LayoutIncompatible {
                        if !other.is_view() && texture.data_overlaps(other, o_compat) {
                            let _ = Texture::link_layout_incompatible_copy_dependencies(
                                &texture, other, false,
                            );
                        }
                    } else if o_compat > TextureViewCompatibility::LayoutIncompatible {
                        other.synchronize_memory();
                        let _ =
                            Texture::link_view_copy_dependency(other, &texture, o_fl, o_flv, true);
                    }
                }

                if is_sampler {
                    self.track_sampled_texture(&texture);
                } else if let Some(evicted) = self.cache.add(&texture) {
                    self.remove_texture_from_cache(&evicted);
                }
                self.add_to_index(&texture);
                self.rt_cache_gen = self.rt_cache_gen.wrapping_add(1);
                return Some(texture);
            }

            // Create a new storage texture and link any reverse-compatible or
            // slice-copy-compatible overlapping textures (such as a GOB-aligned
            // render target overlapped by a cropped swapchain presentation buffer).
            self.evict_for_vram_pressure();
            let caps = self.context.capabilities();
            let texture = Texture::new(
                Arc::clone(&self.context),
                Arc::clone(&self.physical_memory),
                info,
                size_info,
                texture_range,
                scale_mode,
            );
            texture.create_default_host_texture();
            texture.initialize_group(false, false);

            let rev_info: Vec<(TextureViewCompatibility, i32, i32)> = overlaps
                .iter()
                .map(|overlap| {
                    texture.is_view_compatible(
                        &overlap.info(),
                        &overlap.range(),
                        true,
                        overlap.layer_size(),
                        caps,
                        TextureSearchFlags::NONE,
                    )
                })
                .collect();

            let full_cover_gpu_overlap = !discard
                && overlaps
                    .iter()
                    .zip(rev_info.iter())
                    .any(|(overlap, (rc, _, _))| {
                        *rc >= TextureViewCompatibility::LayoutIncompatible
                            && overlap.is_gpu_modified()
                            && !overlap.check_modified(false)
                            && overlap.width() >= texture.width()
                            && overlap.height() >= texture.height()
                            && overlap.info().levels >= texture.info().levels
                            && overlap.info().get_slices() >= texture.info().get_slices()
                    });

            let mut set_data =
                is_sampler || overlaps.is_empty() || flags.contains(TextureSearchFlags::FOR_COPY);
            let mut to_evict: Vec<usize> = Vec::new();
            let mut to_clear_modified: Vec<usize> = Vec::new();
            let mut to_remove_from_pools: Vec<usize> = Vec::new();
            let max_transient_aliases = if caps.maximum_gpu_memory > 0
                && caps.maximum_gpu_memory <= 6 * 1024 * 1024 * 1024
            {
                4
            } else {
                32
            };
            let retain_transient_aliases = overlaps.len() <= max_transient_aliases;
            for (idx, (overlap, &(rev_compat, _, _))) in
                overlaps.iter().zip(rev_info.iter()).enumerate()
            {
                if rev_compat > TextureViewCompatibility::LayoutIncompatible {
                    continue;
                }
                if !texture.data_overlaps(overlap, rev_compat) {
                    continue;
                }
                let overlap_in_cache = overlap.cache_node().is_some();
                let cpu_modified = overlap.check_modified(false);
                if overlap_in_cache || !set_data {
                    let flush =
                        overlap_in_cache && !cpu_modified && overlap.always_flush_on_overlap();
                    set_data |= cpu_modified || flush;
                    if overlap_in_cache && !overlap.is_actively_bound() {
                        // Keep a small working set of CPU-unmodified GPU-only
                        // transient pool aliases (e.g. shadow maps and G-buffer
                        // targets sharing one NVN2 alias heap) alive in the
                        // auto-delete cache so ping-ponging passes don't destroy
                        // and re-upload 64 MiB textures every frame. Clear their
                        // GPU-modified flag below so superseded aliases can never
                        // flush stale bytes over the newly created texture.
                        if cpu_modified || flush || !retain_transient_aliases {
                            to_evict.push(idx);
                        } else {
                            to_clear_modified.push(idx);
                        }
                    }
                }
                // Mirrors C# `TextureCache.FindOrCreateTexture` lines 1045-1057:
                // if an incompatible overlapping texture's memory was modified
                // by the CPU, that data belongs to the new texture and the old
                // texture should be removed from any texture pools.
                if cpu_modified && overlap.info().target != Target::TextureBuffer {
                    to_remove_from_pools.push(idx);
                }
            }

            if discard || full_cover_gpu_overlap || !set_data {
                texture.discard_data();
            } else {
                for &idx in &to_evict {
                    let overlap = &overlaps[idx];
                    if !overlap.check_modified(false) && overlap.always_flush_on_overlap() {
                        overlap.flush_if_modified();
                    }
                }
                texture.synchronize_memory();
            }

            let mut any_copied = false;
            let mut linked_indices: Vec<usize> = Vec::new();
            for (idx, (overlap, &(rev_compat, fl, flv))) in
                overlaps.iter().zip(rev_info.iter()).enumerate()
            {
                if rev_compat > TextureViewCompatibility::LayoutIncompatible {
                    overlap.synchronize_memory();
                    any_copied |=
                        Texture::link_view_copy_dependency(&texture, overlap, fl, flv, false);
                } else if rev_compat == TextureViewCompatibility::LayoutIncompatible
                    && !overlap.is_view()
                    && texture.data_overlaps(overlap, rev_compat)
                {
                    let (linked, copied) = Texture::link_layout_incompatible_copy_dependencies(
                        &texture, overlap, false,
                    );
                    any_copied |= copied;
                    if linked {
                        linked_indices.push(idx);
                    }
                }
            }

            // Evict dead incompatible/unlinked overlaps from the auto-delete
            // cache so transient VRAM pools (e.g. reused render targets) do not
            // accumulate unboundedly in the overlap index (mirrors C#
            // `TextureCache.FindOrCreateTexture` lines 1030-1044).
            for idx in to_evict {
                if linked_indices.contains(&idx) {
                    continue;
                }
                let overlap = &overlaps[idx];
                let flush = !overlap.check_modified(false) && overlap.always_flush_on_overlap();
                if self.cache.remove(overlap, flush) {
                    self.remove_texture_from_cache(overlap);
                }
            }
            for idx in to_clear_modified {
                if linked_indices.contains(&idx) {
                    continue;
                }
                overlaps[idx].with_group(TextureGroup::clear_modified_all);
            }
            for idx in to_remove_from_pools {
                if !linked_indices.contains(&idx) {
                    overlaps[idx].remove_from_pools();
                }
            }

            if !discard && set_data && full_cover_gpu_overlap && !any_copied {
                texture.synchronize_full();
            }

            if is_sampler {
                self.track_sampled_texture(&texture);
            } else {
                let cur_frame = self.context.frame_number();
                if let Some(evicted) = self.cache.add_with_frame(&texture, cur_frame, 8) {
                    self.remove_texture_from_cache(&evicted);
                }
                for evicted in self.cache.evict_over_budget_idle(16, cur_frame, 8) {
                    self.remove_texture_from_cache(&evicted);
                }
            }
            self.add_to_index(&texture);
            self.rt_cache_gen = self.rt_cache_gen.wrapping_add(1);
            return Some(texture);
        }

        self.evict_for_vram_pressure();
        let texture = Texture::new(
            Arc::clone(&self.context),
            Arc::clone(&self.physical_memory),
            info,
            size_info,
            texture_range,
            scale_mode,
        );
        texture.create_default_host_texture();
        texture.initialize_group(false, false);

        if discard {
            texture.discard_data();
        } else {
            texture.synchronize_memory();
        }

        // Sampler textures are owned by the texture pool (with bounded VRAM
        // pressure tracking for non-bindless stale textures); all others by the
        // automatic-deletion cache.
        if is_sampler {
            self.track_sampled_texture(&texture);
        } else {
            let cur_frame = self.context.frame_number();
            if let Some(evicted) = self.cache.add_with_frame(&texture, cur_frame, 8) {
                self.remove_texture_from_cache(&evicted);
            }
            for evicted in self.cache.evict_over_budget_idle(16, cur_frame, 8) {
                self.remove_texture_from_cache(&evicted);
            }
            self.rt_cache_gen = self.rt_cache_gen.wrapping_add(1);
        }
        self.add_to_index(&texture);

        Some(texture)
    }

    /// Returns `true` if any live cached texture overlaps `[address, address + size)`.
    #[must_use]
    pub fn has_overlap_range(&self, address: u64, size: u64) -> bool {
        if size == 0 {
            return false;
        }
        let mut found = false;
        self.textures
            .for_each_overlap_range(address, size, |cached| {
                if !cached.texture.is_disposed() {
                    found = true;
                }
            });
        found
    }

    /// Flush GPU-modified textures overlapping `[address, address + size)` back
    /// to guest memory (used before DMA reads from guest memory).
    pub fn flush_overlapping_range(&self, address: u64, size: u64) {
        if size == 0 {
            return;
        }
        self.textures
            .for_each_overlap_range(address, size, |cached| {
                if !cached.texture.is_disposed() {
                    cached.texture.flush_if_modified();
                }
            });
    }

    /// Flush ONLY GPU-modified textures that *partially* overlap
    /// `[address, address + size)` (extending outside the overwritten region),
    /// skipping any texture completely enclosed within `[address, address + size)`
    /// because all of its texels are about to be overwritten and invalidated.
    pub fn flush_partially_overlapping_range(&self, address: u64, size: u64) {
        if size == 0 {
            return;
        }
        let write_end = address.saturating_add(size);
        self.textures
            .for_each_overlap_range(address, size, |cached| {
                if cached.texture.is_disposed() {
                    return;
                }
                let range = cached.texture.range();
                let mut fully_enclosed = range.count() > 0;
                for i in 0..range.count() {
                    let sub = range.get_sub_range(i);
                    let sub_start = ryujinx_memory::range::AddressRange::address(&sub);
                    let sub_end =
                        sub_start.saturating_add(ryujinx_memory::range::AddressRange::size(&sub));
                    if sub_start < address || sub_end > write_end {
                        fully_enclosed = false;
                        break;
                    }
                }
                if !fully_enclosed {
                    cached.texture.flush_if_modified();
                }
            });
    }

    /// Mark cached textures overlapping `[address, address + size)` dirty so
    /// their next GPU use re-uploads modified guest memory (used after DMA/I2M
    /// writes into guest memory).
    pub fn invalidate_overlapping_range(&self, address: u64, size: u64) {
        if size == 0 {
            return;
        }
        self.textures
            .for_each_overlap_range(address, size, |cached| {
                if cached.texture.is_disposed() {
                    return;
                }
                cached.texture.with_group(|g| {
                    // Clear GPU-modified flags so `TextureGroup::synchronize_memory_range`
                    // does not discard the fresh guest-memory writes (e.g. a partial DMA/I2M
                    // sub-rect update following an earlier full DMA upload that marked the
                    // texture GPU-modified).
                    g.clear_modified_all();
                    g.signal_all_dirty();
                });
            });
    }

    /// Find an existing uncompressed 2D cached texture at `gpu_va` matching
    /// DMA / Inline-to-Memory layout parameters. Returns `None` if no match
    /// exists or multiple ambiguous textures overlap.
    ///
    /// Mirrors C# `TextureCache.FindTexture(MemoryManager, ulong, int, int, int, int, int, bool, int, int)`.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn find_texture_for_dma(
        &self,
        memory_manager: &crate::memory::MemoryManager,
        gpu_va: u64,
        bpp: i32,
        stride: i32,
        height: i32,
        x_count: i32,
        y_count: i32,
        linear: bool,
        gob_blocks_in_y: i32,
        gob_blocks_in_z: i32,
    ) -> Option<Arc<Texture<R>>> {
        let address = memory_manager.translate(gpu_va);
        if address == crate::memory::PTE_UNMAPPED {
            return None;
        }

        let mut matched: Option<Arc<Texture<R>>> = None;
        let mut ambiguous = false;

        self.textures
            .for_each_overlap_range(address, 1, |candidate| {
                if ambiguous {
                    return;
                }
                let tex = &candidate.texture;
                if tex.is_disposed() {
                    return;
                }
                let info = tex.info();
                let format = info.format_info;

                if info.get_slices() > 1 || info.levels > 1 || format.is_compressed() {
                    return;
                }
                if ryujinx_memory::range::AddressRange::address(&tex.range().get_sub_range(0))
                    != address
                {
                    return;
                }

                let is_match = if linear {
                    info.is_linear && info.stride == stride && y_count == info.height
                } else {
                    let size_match = x_count * bpp
                        == info.width * i32::from(format.bytes_per_pixel)
                        && height == info.height;
                    let format_match = !info.is_linear
                        && info.gob_blocks_in_y == gob_blocks_in_y
                        && info.gob_blocks_in_z == gob_blocks_in_z;
                    size_match && format_match
                };

                if is_match {
                    if let Some(ref prev) = matched {
                        if !Arc::ptr_eq(prev, tex) {
                            ambiguous = true;
                            matched = None;
                        }
                    } else {
                        matched = Some(Arc::clone(tex));
                    }
                }
            });

        matched
    }

    /// Find or create a 2D texture at `gpu_va` for a GPU-side DMA copy target.
    ///
    /// Mirrors C# `TextureCache.FindOrCreateTexture(MemoryManager, FormatInfo, ulong, int, int, int, bool, int, int)`.
    #[allow(clippy::too_many_arguments)]
    pub fn find_or_create_texture_for_dma(
        &mut self,
        memory_manager: &crate::memory::MemoryManager,
        format_info: FormatInfo,
        gpu_va: u64,
        width: i32,
        height: i32,
        stride: i32,
        linear: bool,
        gob_blocks_in_y: i32,
        gob_blocks_in_z: i32,
    ) -> Option<Arc<Texture<R>>> {
        let address = memory_manager.translate(gpu_va);
        if address == crate::memory::PTE_UNMAPPED {
            return None;
        }
        let info = TextureInfo {
            gpu_address: gpu_va,
            width,
            height,
            depth_or_layers: 1,
            levels: 1,
            samples_in_x: 1,
            samples_in_y: 1,
            stride,
            is_linear: linear,
            gob_blocks_in_y,
            gob_blocks_in_z,
            gob_blocks_in_tile_x: 1,
            ampere_gob: self.context.is_ampere(),
            target: Target::Texture2D,
            format_info,
            ..TextureInfo::default()
        };
        let size_info = info.calculate_size_info(0);
        let map_stamp =
            memory_manager.snapshot_va_mapping_stamp(gpu_va, size_info.total_size as u64);
        let range = memory_manager.get_physical_regions(gpu_va, size_info.total_size as u64);
        let tex = self.find_or_create_texture(
            address,
            info,
            TextureSearchFlags::FOR_COPY | TextureSearchFlags::DISCARD_DATA,
            Some(range),
            0,
        )?;
        if tex.info().gpu_address == gpu_va && !tex.changed_mapping() {
            tex.set_va_mapping_stamp(map_stamp);
        }
        Some(tex)
    }

    /// Whether the parent GPU context is running Switch 2 Ampere (`GA10B`) classes.
    #[must_use]
    pub fn is_ampere(&self) -> bool {
        self.context.is_ampere()
    }

    /// Find or create a texture for a 2D-engine copy (blit) operation.
    ///
    /// Builds a [`TextureInfo`] from the 2D-engine [`TwodTexture`] copy
    /// descriptor -- the width is resolved through the GOB-minimum-width
    /// heuristic (`get_minimum_width_in_gob`) from the
    /// [`size_hint_width`](CopyTextureParams::size_hint_width) -- maps the copy
    /// flags, delegates to the core
    /// [`find_or_create_texture`](Self::find_or_create_texture), and
    /// synchronizes the returned texture's guest memory.
    ///
    /// Mirrors the C# `TextureCache.FindOrCreateTexture(memoryManager,
    /// TwodTexture copyTexture, ulong offset, FormatInfo, bool depthAlias,
    /// bool shouldCreate, bool preferScaling, Size sizeHint)` overload (the
    /// boolean/format arguments are bundled into [`CopyTextureParams`]). Only
    /// the hint's width is consumed, since the core lookup takes no size hint.
    pub fn find_or_create_texture_for_copy(
        &mut self,
        memory_manager: &crate::memory::MemoryManager,
        copy_texture: &TwodTexture,
        params: CopyTextureParams,
    ) -> Option<Arc<Texture<R>>> {
        let gob_blocks_in_y = copy_texture.memory_layout.unpack_gob_blocks_in_y() as i32;
        let gob_blocks_in_z = copy_texture.memory_layout.unpack_gob_blocks_in_z() as i32;
        let is_linear = bool::from(copy_texture.linear_layout);
        let bpp = i32::from(params.format_info.bytes_per_pixel);

        let width = if is_linear {
            copy_texture.stride / bpp
        } else {
            copy_texture.width
        };

        let info = TextureInfo {
            gpu_address: copy_texture.address.pack().wrapping_add(params.offset),
            width: get_minimum_width_in_gob(width, params.size_hint_width, bpp, is_linear),
            height: copy_texture.height,
            depth_or_layers: copy_texture.depth,
            levels: 1,
            samples_in_x: 1,
            samples_in_y: 1,
            stride: copy_texture.stride,
            is_linear,
            gob_blocks_in_y,
            gob_blocks_in_z,
            gob_blocks_in_tile_x: 1,
            ampere_gob: self.context.is_ampere(),
            target: Target::Texture2D,
            format_info: params.format_info,
            ..TextureInfo::default()
        };

        let mut flags = TextureSearchFlags::FOR_COPY;
        if params.depth_alias {
            flags |= TextureSearchFlags::DEPTH_ALIAS;
        }
        if params.prefer_scaling {
            flags |= TextureSearchFlags::WITH_UPSCALE;
        }
        if !params.should_create {
            flags |= TextureSearchFlags::NO_CREATE;
        }

        let cpu_va = memory_manager.translate(info.gpu_address);
        if cpu_va == crate::memory::PTE_UNMAPPED {
            return None;
        }
        let size_info = info.calculate_size_info(0);
        let map_stamp =
            memory_manager.snapshot_va_mapping_stamp(info.gpu_address, size_info.total_size as u64);
        let range =
            memory_manager.get_physical_regions(info.gpu_address, size_info.total_size as u64);

        let texture = self.find_or_create_texture(cpu_va, info, flags, Some(range), 0)?;
        if texture.info().gpu_address == info.gpu_address && !texture.changed_mapping() {
            texture.set_va_mapping_stamp(map_stamp);
        }
        if !params.skip_sync {
            texture.synchronize_memory();
        }
        Some(texture)
    }

    /// Find an already-cached single-level, single-layer uncompressed color 2D
    /// texture at `copy_texture.address + offset` whose memory layout,
    /// dimensions, and `bytes_per_pixel` match `format_info` even when the
    /// format differs (e.g. `R8G8B8A8Srgb` or `R11G11B10Float` copied bitwise
    /// via the 2D engine as raw `R8G8B8A8Unorm`).
    ///
    /// Keeping raw bitwise 2D copies on the GPU via `vkCmdCopyImage` avoids
    /// synchronous CPU readback stalls and multi-gigabyte re-uploads.
    #[must_use]
    pub fn find_same_bpp_texture_for_copy(
        &self,
        memory_manager: &crate::memory::MemoryManager,
        copy_texture: &TwodTexture,
        offset: u64,
        format_info: FormatInfo,
        size_hint_width: i32,
        skip_sync: bool,
    ) -> Option<Arc<Texture<R>>> {
        if format_info.is_compressed() || format_info.format.is_depth_or_stencil() {
            return None;
        }
        let gpu_va = copy_texture.address.pack().wrapping_add(offset);
        let cpu_va = memory_manager.translate(gpu_va);
        if cpu_va == crate::memory::PTE_UNMAPPED {
            return None;
        }
        let gob_y = copy_texture.memory_layout.unpack_gob_blocks_in_y() as i32;
        let gob_z = copy_texture.memory_layout.unpack_gob_blocks_in_z() as i32;
        let is_linear = bool::from(copy_texture.linear_layout);
        let bpp = i32::from(format_info.bytes_per_pixel);
        let raw_w = if is_linear {
            copy_texture.stride / bpp.max(1)
        } else {
            copy_texture.width
        };
        let want_w = get_minimum_width_in_gob(raw_w, size_hint_width, bpp, is_linear);
        let want_h = copy_texture.height;

        let mut best: Option<Arc<Texture<R>>> = None;
        let mut best_key: (bool, i64) = (false, i64::MIN);
        self.textures
            .for_each_overlap_range(cpu_va, 1, |candidate| {
                let tex = &candidate.texture;
                if tex.is_disposed() {
                    return;
                }
                if tex.range().base_address() != cpu_va {
                    return;
                }
                let info = tex.info();
                if info.target != Target::Texture2D
                    || info.levels < 1
                    || info.get_slices() != 1
                    || info.samples() != 1
                    || info.is_linear != is_linear
                    || info.width != want_w
                    || info.height != want_h
                    || info.format_info.is_compressed()
                    || info.format_info.format.is_depth_or_stencil()
                    || info.format_info.bytes_per_pixel != format_info.bytes_per_pixel
                {
                    return;
                }
                if is_linear {
                    if info.stride != copy_texture.stride {
                        return;
                    }
                } else if info.gob_blocks_in_y != gob_y || info.gob_blocks_in_z != gob_z {
                    return;
                }
                let gpu_mod = tex.is_gpu_modified();
                let seq = tex.with_group(TextureGroup::modified_sequence).unwrap_or(0);
                let key = (gpu_mod, seq);
                if best.is_none() || key > best_key {
                    best_key = key;
                    best = Some(Arc::clone(tex));
                }
            });

        if !skip_sync {
            if let Some(ref tex) = best {
                tex.synchronize_memory();
            }
        }
        best
    }

    /// Remove a texture from the range index (not from the deletion cache).
    /// Mirrors C# `TextureCache.RemoveTextureFromCache`.
    pub fn remove_texture_from_cache(&mut self, texture: &Arc<Texture<R>>) -> bool {
        if texture.is_sparse_virtual() {
            let before = self.sparse_textures.len();
            self.sparse_textures.retain(|w| {
                w.upgrade()
                    .is_some_and(|t| !t.is_disposed() && !Arc::ptr_eq(&t, texture))
            });
            return self.sparse_textures.len() != before;
        }
        let range = texture.range();
        let is_large_bl = !texture.info().is_linear && Self::range_byte_size(&range) >= 1024 * 1024;
        let key = CachedTexture {
            texture: Arc::clone(texture),
            range,
        };
        let removed = self.textures.remove(&key);
        if removed {
            if is_large_bl {
                self.large_bl_gen = self.large_bl_gen.wrapping_add(1);
            }
            if !texture.is_disposed() {
                self.rt_cache_gen = self.rt_cache_gen.wrapping_add(1);
            }
        }
        removed
    }
}

/// Classify a texture's resolution-upscaling eligibility from its info. Only
/// uncompressed 2D targets can scale at all; among those, [`upscale_safe_mode`]
/// filters out cases where scaling is wasteful or harmful. Mirrors C#
/// `TextureCache.IsUpscaleCompatible`.
#[must_use]
pub(crate) fn is_upscale_compatible(info: &TextureInfo, with_upscale: bool) -> TextureScaleMode {
    if matches!(
        info.target,
        Target::Texture2D | Target::Texture2DArray | Target::Texture2DMultisample
    ) && !info.format_info.is_compressed()
    {
        if upscale_safe_mode(info) {
            if with_upscale {
                TextureScaleMode::Scaled
            } else {
                TextureScaleMode::Eligible
            }
        } else {
            TextureScaleMode::Undesired
        }
    } else {
        TextureScaleMode::Blacklisted
    }
}

/// Whether upscaling a texture is "safe" -- i.e. unlikely to be a game texture,
/// atlas, LUT, or blur/bloom target that would look worse or waste resources
/// when scaled. Mirrors C# `TextureCache.UpscaleSafeMode`.
#[must_use]
pub(crate) fn upscale_safe_mode(info: &TextureInfo) -> bool {
    // Textures with more than 3 levels are likely game textures, not render
    // targets.
    if info.levels > 3 {
        return false;
    }

    // Discount very small textures.
    if info.width < 8 || info.height < 8 {
        return false;
    }

    let alignment_bytes = if info.is_linear {
        STRIDE_ALIGNMENT
    } else {
        GOB_ALIGNMENT
    } as i32;
    let width_alignment = alignment_bytes / i32::from(info.format_info.bytes_per_pixel);

    if !(info.format_info.format.is_depth_or_stencil() || info.format_info.components == 1) {
        // Discount square textures that aren't depth-stencil-like (game
        // textures, cubemap faces, 3D LUTs, atlases). Align both dimensions to
        // remove stride-alignment uncertainty.
        let possibly_square =
            align_up_i32(info.width, width_alignment) == align_up_i32(info.height, width_alignment);

        if possibly_square {
            return false;
        }
    }

    if info.height < 360 {
        let aspect_width = ((f64::from(info.height) / 9.0) * 16.0).ceil() as i32;
        let aspect_max_width = align_up_i32(aspect_width, width_alignment);
        let aspect_min_width = align_down_i32(aspect_width, width_alignment);

        if info.width >= aspect_min_width && info.width <= aspect_max_width {
            // Roughly-16:9 targets below 360p are typically blur/bloom buffers.
            return false;
        }
    }

    if info.width == info.height.wrapping_mul(info.height) {
        // Possibly a "3D texture" drawn onto a 2D surface (e.g. a tone-mapping
        // LUT generated without rendering into 3D slices).
        return false;
    }

    true
}

/// Compute the minimum texture width (in the same GOB) that would not lose data
/// for a render/copy region of `minimum_width`. Used when the exact texture
/// width is unknown. Mirrors C# `TextureCache.GetMinimumWidthInGob`.
#[must_use]
pub(crate) fn get_minimum_width_in_gob(
    width: i32,
    minimum_width: i32,
    bytes_per_pixel: i32,
    is_linear: bool,
) -> i32 {
    if is_linear || (minimum_width as u32) >= (width as u32) {
        return width;
    }

    let alignment = 64 / bytes_per_pixel;
    let width_aligned = align_up_i32(width, alignment);

    (width_aligned - alignment + 1).clamp(minimum_width, width_aligned)
}

#[cfg(test)]
mod tests {
    use super::{TextureCache, get_minimum_width_in_gob, is_upscale_compatible, upscale_safe_mode};
    use crate::gpu_context::tests::{MockRenderer, make_test_gpu_context};
    use crate::image::texture::Texture;
    use crate::image::{FormatInfo, TextureInfo, TextureScaleMode};
    use crate::memory::physical_memory::tests::make_test_physical_memory;
    use ryujinx_graphics_gal::{DepthStencilMode, Format, SwizzleComponent, Target};
    use ryujinx_graphics_texture::size_info::SizeInfo;
    use ryujinx_memory::range::MultiRange;
    use std::sync::Arc;

    fn rgba8() -> FormatInfo {
        FormatInfo::new(Format::R8G8B8A8Unorm, 1, 1, 4, 4)
    }

    fn bc1() -> FormatInfo {
        // 4x4 block-compressed -> is_compressed().
        FormatInfo::new(Format::Bc1RgbaUnorm, 4, 4, 8, 4)
    }

    fn info(
        width: i32,
        height: i32,
        levels: i32,
        target: Target,
        format_info: FormatInfo,
    ) -> TextureInfo {
        TextureInfo {
            gpu_address: 0x1000,
            width,
            height,
            depth_or_layers: 1,
            levels,
            samples_in_x: 1,
            samples_in_y: 1,
            stride: 0,
            is_linear: false,
            gob_blocks_in_y: 1,
            gob_blocks_in_z: 1,
            gob_blocks_in_tile_x: 1,
            ampere_gob: false,
            target,
            format_info,
            depth_stencil_mode: DepthStencilMode::Depth,
            swizzle_r: SwizzleComponent::Red,
            swizzle_g: SwizzleComponent::Green,
            swizzle_b: SwizzleComponent::Blue,
            swizzle_a: SwizzleComponent::Alpha,
        }
    }

    #[test]
    fn safe_mode_accepts_widescreen_render_targets() {
        // 1280x720 RGBA8: not square, >= 360p, not a LUT -> safe to upscale.
        assert!(upscale_safe_mode(&info(
            1280,
            720,
            1,
            Target::Texture2D,
            rgba8()
        )));
    }

    #[test]
    fn safe_mode_rejects_game_textures_and_atlases() {
        // Square texture (likely a game texture / atlas / cubemap face).
        assert!(!upscale_safe_mode(&info(
            256,
            256,
            1,
            Target::Texture2D,
            rgba8()
        )));
        // Too many mip levels -> likely a game texture.
        assert!(!upscale_safe_mode(&info(
            1280,
            720,
            5,
            Target::Texture2D,
            rgba8()
        )));
        // Tiny dimensions.
        assert!(!upscale_safe_mode(&info(
            4,
            4,
            1,
            Target::Texture2D,
            rgba8()
        )));
        // Sub-360p 16:9 buffer (blur/bloom).
        assert!(!upscale_safe_mode(&info(
            256,
            144,
            1,
            Target::Texture2D,
            rgba8()
        )));
    }

    #[test]
    fn upscale_compatibility_classifies_targets() {
        // Compatible 2D target, safe: eligible without upscale, scaled with it.
        let good = info(1280, 720, 1, Target::Texture2D, rgba8());
        assert_eq!(
            is_upscale_compatible(&good, false),
            TextureScaleMode::Eligible
        );
        assert_eq!(is_upscale_compatible(&good, true), TextureScaleMode::Scaled);

        // Compatible target but unsafe -> undesired.
        let square = info(256, 256, 1, Target::Texture2D, rgba8());
        assert_eq!(
            is_upscale_compatible(&square, true),
            TextureScaleMode::Undesired
        );

        // Compressed -> blacklisted.
        let compressed = info(1280, 720, 1, Target::Texture2D, bc1());
        assert_eq!(
            is_upscale_compatible(&compressed, true),
            TextureScaleMode::Blacklisted
        );

        // Non-2D target -> blacklisted.
        let three_d = info(64, 64, 1, Target::Texture3D, rgba8());
        assert_eq!(
            is_upscale_compatible(&three_d, true),
            TextureScaleMode::Blacklisted
        );
    }

    #[test]
    fn minimum_width_in_gob_heuristic() {
        // Linear textures keep their width.
        assert_eq!(get_minimum_width_in_gob(100, 10, 4, true), 100);
        // A minimum at/above the width keeps the width.
        assert_eq!(get_minimum_width_in_gob(100, 200, 4, false), 100);
        // Otherwise, the smallest width that aligns to the same GOB: width 100,
        // bpp 4 -> alignment 16, aligned 112 -> clamp(97, 10, 112) = 97.
        assert_eq!(get_minimum_width_in_gob(100, 10, 4, false), 97);
    }

    /// The 2D-engine copy lookup builds a `TextureInfo` from a `TwodTexture`
    /// blit descriptor (mirrors the C# `FindOrCreateTexture(.., TwodTexture, ..)`
    /// overload) and maps the copy flags.
    #[test]
    fn find_or_create_texture_for_copy_builds_info_from_twod_descriptor() {
        use super::CopyTextureParams;
        use crate::engine::twod::TwodTexture;
        use crate::engine::types::{Boolean32, ColorFormat, GpuVa, MemoryLayout};

        // A 64x64 linear RGBA8 copy texture at GPU VA 0x1000, stride 256.
        let copy = TwodTexture {
            format: ColorFormat::R32G32B32A32Float,
            linear_layout: Boolean32::from(true),
            memory_layout: MemoryLayout::default(),
            depth: 1,
            layer: 0,
            stride: 256,
            width: 64,
            height: 64,
            address: GpuVa {
                high: 0,
                low: 0x1000,
            },
        };
        let params = CopyTextureParams {
            offset: 0,
            format_info: rgba8(),
            depth_alias: false,
            should_create: true,
            prefer_scaling: false,
            size_hint_width: 64,
            skip_sync: false,
        };

        let mut cache = make_cache();
        cache.context().set_gpu_thread(); // caps for host-texture + group init
        let mm = crate::memory::MemoryManager::new(Box::new(Arc::new(make_test_physical_memory(
            0x10000,
        ))));
        mm.map(0x1000, 0x1000, 0x10000, crate::memory::PteKind::Pitch);
        let tex = cache
            .find_or_create_texture_for_copy(&mm, &copy, params)
            .expect("should create the copy texture");
        let got = tex.info();
        assert!(got.is_linear);
        assert_eq!(got.gpu_address, 0x1000);
        assert_eq!(got.height, 64);
        assert_eq!(got.stride, 256);
        assert_eq!(got.target, Target::Texture2D);
        // Linear width = stride / bpp = 256 / 4 = 64 (linear keeps its width).
        assert_eq!(got.width, 64);
        assert_eq!(got.format_info.bytes_per_pixel, 4);

        // With `should_create = false` on an empty cache, nothing is created
        // (the NO_CREATE flag mapping).
        let mut empty = make_cache();
        assert!(
            empty
                .find_or_create_texture_for_copy(
                    &mm,
                    &copy,
                    CopyTextureParams {
                        should_create: false,
                        ..params
                    },
                )
                .is_none(),
        );
    }

    fn make_cache() -> TextureCache<MockRenderer> {
        TextureCache::new(
            Arc::new(make_test_gpu_context()),
            Arc::new(make_test_physical_memory(0x10000)),
        )
    }

    fn make_texture(address: u64, size: u64) -> Arc<Texture<MockRenderer>> {
        Texture::new(
            Arc::new(make_test_gpu_context()),
            Arc::new(make_test_physical_memory(0x10000)),
            info(64, 64, 1, Target::Texture2D, rgba8()),
            SizeInfo::new_linear(size as i32),
            MultiRange::single(address, size),
            TextureScaleMode::Undesired,
        )
    }

    #[test]
    fn index_overlap_query_and_removal() {
        let mut cache = make_cache();
        let a = make_texture(0x1000, 0x1000); // [0x1000, 0x2000)
        let b = make_texture(0x5000, 0x1000); // [0x5000, 0x6000)

        cache.add_to_index(&a);
        cache.add_to_index(&b);
        assert_eq!(cache.indexed_count(), 2);

        // A query overlapping only `a`'s range returns just `a`.
        let hits = cache.find_overlaps(&MultiRange::single(0x1800, 0x100));
        assert_eq!(hits.len(), 1);
        assert!(Arc::ptr_eq(&hits[0], &a));

        // A query covering both ranges returns both.
        assert_eq!(
            cache.find_overlaps(&MultiRange::single(0x0, 0x10000)).len(),
            2
        );

        // Removing `a` from the index drops it from overlap queries.
        assert!(cache.remove_texture_from_cache(&a));
        assert_eq!(cache.indexed_count(), 1);
        assert!(
            cache
                .find_overlaps(&MultiRange::single(0x1800, 0x100))
                .is_empty()
        );
        // Removing again is a no-op.
        assert!(!cache.remove_texture_from_cache(&a));
    }

    #[test]
    fn find_matching_texture_returns_exact_match() {
        use crate::image::TextureSearchFlags;

        let mut cache = make_cache();
        let tex = make_texture(0x1000, 0x1000);
        cache.add_to_index(&tex);

        let info = tex.info();
        let range = tex.range();

        // An identical info at the same range/address resolves to the texture.
        let found =
            cache.find_matching_texture(0x1000, &info, TextureSearchFlags::NONE, Some(&range));
        assert!(found.is_some_and(|t| Arc::ptr_eq(&t, &tex)));

        // A differently-sized info is not an exact match.
        let mut wider = info;
        wider.width = 128;
        assert!(
            cache
                .find_matching_texture(0x1000, &wider, TextureSearchFlags::NONE, Some(&range))
                .is_none()
        );

        // No texture indexed at an unrelated address.
        assert!(
            cache
                .find_matching_texture(0x9000, &info, TextureSearchFlags::NONE, Some(&range))
                .is_none()
        );
    }

    #[test]
    fn find_or_create_creates_then_finds() {
        use crate::image::TextureSearchFlags;

        let mut cache = make_cache();
        cache.context().set_gpu_thread(); // caps for host-texture + group init
        let tex_info = info(64, 64, 1, Target::Texture2D, rgba8());
        let range = MultiRange::single(0x1000, 64 * 64 * 4);

        // A miss creates a fully-initialized texture (host backing + group) and
        // registers it.
        let created = cache
            .find_or_create_texture(
                0x1000,
                tex_info,
                TextureSearchFlags::NONE,
                Some(range.clone()),
                0,
            )
            .expect("created");
        assert!(created.has_group(), "group initialized");
        assert!(created.host_texture().is_some(), "host backing allocated");
        assert_eq!(cache.indexed_count(), 1);

        // The same info/range resolves to the same texture (no duplicate).
        let again = cache
            .find_or_create_texture(0x1000, tex_info, TextureSearchFlags::NONE, Some(range), 0)
            .expect("found");
        assert!(Arc::ptr_eq(&created, &again));
        assert_eq!(cache.indexed_count(), 1, "no duplicate created");

        // NO_CREATE on a miss yields nothing and creates nothing.
        let miss = cache.find_or_create_texture(
            0x9000,
            tex_info,
            TextureSearchFlags::NO_CREATE,
            Some(MultiRange::single(0x9000, 0x1000)),
            0,
        );
        assert!(miss.is_none());
        assert_eq!(cache.indexed_count(), 1);
    }

    #[test]
    fn texture_cache_creates_textures_on_the_real_vulkan_backend() {
        use crate::gpu_context::GpuContext;
        use crate::graphics_config::GraphicsConfig;
        use crate::image::TextureSearchFlags;
        use ryujinx_common::configuration::DirtyHacks;
        use ryujinx_graphics_vulkan::VulkanRenderer;

        let Ok(renderer) = VulkanRenderer::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };

        // Drive the gpu-crate texture cache with a real Vulkan backend: a miss
        // creates a texture whose host backing is a live `VulkanTexture` (via
        // `VulkanRenderer::create_texture`) with a real tracking group.
        let ctx = Arc::new(GpuContext::new(
            renderer,
            GraphicsConfig::default(),
            DirtyHacks::default(),
        ));
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x10000));
        let mut cache = TextureCache::new(ctx, pm);

        let info = info(64, 64, 1, Target::Texture2D, rgba8());
        let range = MultiRange::single(0x1000, 64 * 64 * 4);
        let texture = cache
            .find_or_create_texture(0x1000, info, TextureSearchFlags::NONE, Some(range), 0)
            .expect("texture created on the Vulkan backend");

        assert_eq!(texture.width(), 64);
        assert_eq!(texture.height(), 64);
        assert!(
            texture.has_group(),
            "tracking group initialized on the real backend"
        );
        assert!(
            texture.host_texture_present(),
            "real Vulkan host texture allocated"
        );
        assert_eq!(cache.indexed_count(), 1);
    }

    #[test]
    fn lift_registers_texture_in_deletion_cache() {
        let mut cache = make_cache();
        let tex = make_texture(0x1000, 0x1000);
        assert!(tex.cache_node().is_none());

        cache.lift(&tex);
        assert!(
            tex.cache_node().is_some(),
            "lifted into the AutoDeleteCache"
        );
    }

    #[test]
    fn layout_incompatible_gob_aligned_rt_copies_to_cropped_present_texture_on_vulkan() {
        use crate::gpu_context::GpuContext;
        use crate::graphics_config::GraphicsConfig;
        use crate::image::TextureSearchFlags;
        use ryujinx_common::configuration::DirtyHacks;
        use ryujinx_graphics_gal::Texture as _;
        use ryujinx_graphics_vulkan::VulkanRenderer;

        let Ok(renderer) = VulkanRenderer::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };

        let ctx = Arc::new(GpuContext::new(
            renderer,
            GraphicsConfig::default(),
            DirtyHacks::default(),
        ));
        ctx.set_gpu_thread();
        // 64x128 RGBA8 with gob_y=16 (aligned height 128) = 32768 bytes.
        let pm = Arc::new(make_test_physical_memory(0x20000));
        let mut cache = TextureCache::new(ctx, pm);

        let mut rt_info = info(64, 128, 1, Target::Texture2D, rgba8());
        rt_info.gob_blocks_in_y = 16;
        let rt_size = rt_info.calculate_size_info(0);
        let range = MultiRange::single(0x1000, rt_size.total_size as u64);

        // 1. Create GOB-aligned render target (64x128), fill with red on GPU, mark modified.
        let rt = cache
            .find_or_create_texture(
                0x1000,
                rt_info,
                TextureSearchFlags::WITH_UPSCALE,
                Some(range.clone()),
                0,
            )
            .expect("rt created");
        let red_rt: Vec<u8> = [255u8, 0, 0, 255].repeat(64 * 128);
        rt.with_host_texture(|h| h.expect("host").set_data(red_rt));
        rt.signal_modifying(true);
        rt.signal_modifying(false);

        // 2. Present looks up cropped 64x96 texture with same aligned GOB size.
        let mut present_info = rt_info;
        present_info.height = 96;
        let present = cache
            .find_or_create_texture(
                0x1000,
                present_info,
                TextureSearchFlags::WITH_UPSCALE,
                Some(range.clone()),
                0,
            )
            .expect("present created");
        assert!(!Arc::ptr_eq(&rt, &present));
        let px1 = present.with_host_texture(|h| h.expect("host").get_data());
        assert_eq!(&px1[0..4], &[255, 0, 0, 255], "initial GPU copy from RT");

        // 3. Subsequent frame: GPU draws green into RT, Present syncs via deferred copy.
        let green_rt: Vec<u8> = [0u8, 255, 0, 255].repeat(64 * 128);
        rt.with_host_texture(|h| h.expect("host").set_data(green_rt));
        rt.signal_modifying(true);
        rt.signal_modifying(false);

        let present2 = cache
            .find_or_create_texture(
                0x1000,
                present_info,
                TextureSearchFlags::WITH_UPSCALE,
                Some(range),
                0,
            )
            .expect("present exact match");
        assert!(Arc::ptr_eq(&present, &present2));
        let px2 = present2.with_host_texture(|h| h.expect("host").get_data());
        assert_eq!(
            &px2[0..4],
            &[0, 255, 0, 255],
            "deferred GPU copy on frame 2"
        );
    }

    #[test]
    fn disposal_sets_disposed_flag_and_synchronizes_dependents() {
        use crate::gpu_context::GpuContext;
        use crate::graphics_config::GraphicsConfig;
        use crate::image::TextureSearchFlags;
        use ryujinx_common::configuration::DirtyHacks;
        use ryujinx_graphics_gal::Texture as _;
        use ryujinx_graphics_vulkan::VulkanRenderer;

        let Ok(renderer) = VulkanRenderer::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };

        let ctx = Arc::new(GpuContext::new(
            renderer,
            GraphicsConfig::default(),
            DirtyHacks::default(),
        ));
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x20000));
        let mut cache = TextureCache::new(ctx, pm);

        let mut rt_info = info(64, 128, 1, Target::Texture2D, rgba8());
        rt_info.gob_blocks_in_y = 16;
        let rt_size = rt_info.calculate_size_info(0);
        let range = MultiRange::single(0x1000, rt_size.total_size as u64);

        let rt = cache
            .find_or_create_texture(
                0x1000,
                rt_info,
                TextureSearchFlags::WITH_UPSCALE,
                Some(range.clone()),
                0,
            )
            .expect("rt created");
        let mut present_info = rt_info;
        present_info.height = 96;
        let present = cache
            .find_or_create_texture(
                0x1000,
                present_info,
                TextureSearchFlags::WITH_UPSCALE,
                Some(range),
                0,
            )
            .expect("present created");

        // Write blue to RT, mark modified, then dispose RT before `present`
        // syncs: `decrement_reference_count` must call `synchronize_dependents`
        // so `present` receives the blue pixels before `rt`'s host image drops.
        let blue_rt: Vec<u8> = [0u8, 0, 255, 255].repeat(64 * 128);
        rt.with_host_texture(|h| h.expect("host").set_data(blue_rt));
        rt.signal_modifying(true);
        rt.signal_modifying(false);

        assert!(!rt.is_disposed());
        // `find_or_create_texture` lifted `rt` into the AutoDeleteCache with refcount = 1.
        assert!(
            rt.decrement_reference_count(),
            "decrementing the cache refcount to 0 disposes the texture"
        );
        assert!(rt.is_disposed(), "refcount 0 marks texture disposed");

        let px = present.with_host_texture(|h| h.expect("host").get_data());
        assert_eq!(
            &px[0..4],
            &[0, 0, 255, 255],
            "dependent texture synced before source disposal"
        );
    }

    #[test]
    fn with_target_host_texture_lazy_array_view_does_not_deadlock_on_info_read() {
        use crate::image::TextureSearchFlags;

        let ctx = Arc::new(make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x10000));
        let mut cache = TextureCache::new(ctx, pm);
        let tex_info = info(32, 32, 1, Target::Texture2D, rgba8());
        let tex = cache
            .find_or_create_texture(
                0x1000,
                tex_info,
                TextureSearchFlags::NONE,
                Some(MultiRange::single(0x1000, 0x1000)),
                0,
            )
            .expect("2d texture created");

        // Requesting a Texture2DArray view over a Texture2D takes the write-lock
        // lazy-view creation path; downgrading before invoking the closure ensures
        // reading `tex.info()` inside the closure never self-deadlocks.
        let saw_target = tex.with_target_host_texture(Target::Texture2DArray, |host| {
            assert!(host.is_some(), "lazy 2DArray view must be created");
            tex.info().target
        });
        assert_eq!(saw_target, Target::Texture2D);
    }

    #[test]
    fn invalidate_overlapping_range_clears_gpu_modified_for_subsequent_sync() {
        use crate::image::TextureSearchFlags;
        use ryujinx_graphics_gal::Texture as _;

        let ctx = Arc::new(make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x10000));
        let mut cache = TextureCache::new(ctx, Arc::clone(&pm));

        let mut tex_info = info(4, 4, 1, Target::Texture2D, rgba8());
        tex_info.is_linear = true;
        tex_info.stride = 16;
        let range = MultiRange::single(0x1000, 64);

        // Initial guest pixels: red.
        let red: Vec<u8> = [255u8, 0, 0, 255].repeat(16);
        pm.write(0x1000, &red);
        let tex = cache
            .find_or_create_texture(0x1000, tex_info, TextureSearchFlags::NONE, Some(range), 0)
            .expect("linear texture created");
        tex.synchronize_memory();

        // Simulate a complete DMA fast-path upload directly to the host texture
        // (green), marking the texture GPU-modified.
        let green: Vec<u8> = [0u8, 255, 0, 255].repeat(16);
        tex.with_host_texture(|h| h.expect("host").set_data(green));
        tex.signal_modified();

        // Flush GPU-modified contents back to guest memory (simulating pre-DMA
        // flush), patch guest memory with blue, and invalidate the cache range.
        cache.flush_overlapping_range(0x1000, 64);
        assert_eq!(
            &pm.get_span(0x1000, 4, false),
            &[0, 255, 0, 255],
            "flush_overlapping_range must write GPU-modified pixels back to guest memory"
        );
        let blue: Vec<u8> = [0u8, 0, 255, 255].repeat(16);
        pm.write(0x1000, &blue);
        cache.invalidate_overlapping_range(0x1000, 64);

        // Next synchronize_memory must upload the fresh guest pixels (blue)
        // rather than discarding the dirty flag due to stale `modified` state.
        tex.synchronize_memory();
        let host_px = tex.with_host_texture(|h| h.expect("host").get_data());
        assert_eq!(
            &host_px[0..4],
            &[0, 0, 255, 255],
            "invalidate_overlapping_range must allow synchronize_memory to re-upload guest writes"
        );
    }

    #[test]
    fn flush_overlapping_range_does_not_clobber_post_gpu_cpu_writes() {
        use crate::image::TextureSearchFlags;
        use ryujinx_graphics_gal::Texture as _;

        let ctx = Arc::new(make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x10000));
        let mut cache = TextureCache::new(ctx, Arc::clone(&pm));

        let mut tex_info = info(4, 4, 1, Target::Texture2D, rgba8());
        tex_info.is_linear = true;
        tex_info.stride = 16;
        let range = MultiRange::single(0x1000, 64);

        let tex = cache
            .find_or_create_texture(
                0x1000,
                tex_info,
                TextureSearchFlags::DISCARD_DATA,
                Some(range),
                0,
            )
            .expect("linear texture created");

        // GPU clears texture to black and signals modification.
        tex.with_host_texture(|h| h.expect("host").set_data(vec![0u8; 64]));
        tex.signal_modified();

        // Guest CPU subsequently writes fresh non-zero bytes into the same pool.
        let fresh: Vec<u8> = [0x11u8, 0x22, 0x33, 0x44].repeat(16);
        pm.write(0x1000, &fresh);

        // A later flush_overlapping_range must NOT overwrite the newer CPU
        // bytes with stale GPU zeros, and must clear the GPU-modified flag.
        cache.flush_overlapping_range(0x1000, 16);
        assert_eq!(
            &pm.get_span(0x1000, 4, false),
            &[0x11, 0x22, 0x33, 0x44],
            "flush_overlapping_range must not overwrite newer CPU writes with stale GPU data"
        );
        assert!(!tex.is_gpu_modified());
    }

    #[test]
    fn memory_unmapped_handler_evicts_pool_slot_and_clears_gpu_modified() {
        use crate::image::TextureDescriptor;
        use crate::image::texture_pool::TexturePool;
        use crate::memory::{MemoryManager, PteKind};
        use ryujinx_memory::range::AddressRange;

        let ctx = Arc::new(make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x20000));
        let mut cache = TextureCache::new(Arc::clone(&ctx), Arc::clone(&pm));

        let mm = MemoryManager::new(Box::new(Arc::clone(&pm)));
        // Map GPU VA 0x10_0000 -> PA 0x2000 (initial texture backing).
        mm.map(0x2000, 0x10_0000, 0x2000, PteKind::Pitch);

        // Write a valid block-linear 4x4 R8G8B8A8_UNORM descriptor into pool slot 0 at PA 0x0000.
        let desc = TextureDescriptor {
            word0: 0x08 | (2 << 7) | (2 << 10) | (2 << 13) | (2 << 16),
            word1: 0x10_0000,
            word2: 0,
            word3: 0,
            word4: 3 | (1 << 23),
            word5: 3,
            word6: 0,
            word7: 0,
        };
        let desc_bytes: [u8; 32] = [
            desc.word0.to_le_bytes(),
            desc.word1.to_le_bytes(),
            desc.word2.to_le_bytes(),
            desc.word3.to_le_bytes(),
            desc.word4.to_le_bytes(),
            desc.word5.to_le_bytes(),
            desc.word6.to_le_bytes(),
            desc.word7.to_le_bytes(),
        ]
        .concat()
        .try_into()
        .expect("32-byte descriptor");
        pm.write(0x0000, &desc_bytes);

        let mut pool = TexturePool::new(Arc::clone(&ctx), Arc::clone(&pm), 0x0000, 8);
        let first = pool.get(0, &mm, &mut cache).expect("slot 0 resolved");
        first.signal_modified();
        assert!(
            first
                .with_group(super::super::texture_group::TextureGroup::any_modified)
                .unwrap_or(false),
            "texture group should be marked GPU-modified"
        );
        let seq_before = pool.check_modified(&mut cache);

        // Simulate unmapping/remapping GPU VA 0x10_0000 to a fresh physical page PA 0x6000.
        let unmap_range = MultiRange::single(0x2000, 0x2000);
        let affected = cache.memory_unmapped_handler(&unmap_range);
        assert_eq!(affected.len(), 1);
        assert!(
            !first
                .with_group(super::super::texture_group::TextureGroup::any_modified)
                .unwrap_or(true),
            "unmapping must clear GPU-modified flags on the unmapped range"
        );
        mm.map(0x6000, 0x10_0000, 0x2000, PteKind::Pitch);
        for tex in affected {
            tex.update_pool_mappings();
        }

        // Next lookup in slot 0 must drain the invalidation queue, bump pool
        // modified_sequence, and resolve a fresh texture backed by PA 0x6000.
        let second = pool
            .get(0, &mm, &mut cache)
            .expect("slot 0 re-resolved after remap");
        assert!(
            !Arc::ptr_eq(&first, &second),
            "remapped GPU VA must evict the stale cached texture from TexturePool"
        );
        assert!(
            pool.check_modified(&mut cache) > seq_before,
            "pool modified_sequence must advance when unmap invalidates a slot"
        );
        assert_eq!(second.range().get_sub_range(0).address(), 0x6000);
        // Ensure the replaced old texture had its host image released cleanly.
        assert!(first.is_disposed());
        // Verify fresh texture has a live host image.
        assert!(
            second
                .with_host_texture(|h| h.map(ryujinx_graphics_gal::Texture::width))
                .is_some()
        );
    }

    #[test]
    fn sampler_budget_scales_with_physical_vram() {
        use crate::graphics_config::VramUsageMode;
        const GIB: u64 = 1024 * 1024 * 1024;
        const MIB: u64 = 1024 * 1024;

        let b_4g =
            TextureCache::<MockRenderer>::sampler_budget_for_mode(VramUsageMode::Balanced, 4 * GIB);
        let c_4g = TextureCache::<MockRenderer>::sampler_budget_for_mode(
            VramUsageMode::Conservative,
            4 * GIB,
        );
        let b_16g = TextureCache::<MockRenderer>::sampler_budget_for_mode(
            VramUsageMode::Balanced,
            16 * GIB,
        );

        assert!(
            b_4g <= 2048 * MIB,
            "4 GiB GPU balanced sampler budget must stay well under 4 GiB VRAM (got {} MiB)",
            b_4g / MIB
        );
        assert!(c_4g < b_4g);
        assert_eq!(
            b_16g,
            3584 * MIB,
            "16 GiB GPU preserves original 3584 MiB balanced ceiling"
        );
    }

    #[test]
    fn dispose_breaks_parent_view_arc_cycles_and_releases_gpu_context() {
        let ctx = Arc::new(make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x100_000));
        let mut cache = TextureCache::new(Arc::clone(&ctx), Arc::clone(&pm));

        let tex_info = info(64, 64, 1, Target::Texture2D, rgba8());
        let size_info = ryujinx_graphics_texture::size_info::SizeInfo::new_linear(64 * 64 * 4);
        let range = MultiRange::single(0x1000, (64 * 64 * 4) as u64);

        let parent = Texture::new(
            Arc::clone(&ctx),
            Arc::clone(&pm),
            tex_info,
            size_info.clone(),
            range.clone(),
            TextureScaleMode::Undesired,
        );
        parent.create_default_host_texture();
        parent.initialize_group(false, false);
        let view = parent
            .create_view(tex_info, size_info, range, 0, 0)
            .expect("create view");
        cache.add_to_index(&parent);
        cache.lift(&parent);
        cache.add_to_index(&view);
        cache.lift(&view);
        let weak_parent = Arc::downgrade(&parent);
        let weak_view = Arc::downgrade(&view);
        drop(parent);
        drop(view);

        // Before dispose, parent <-> view strong Arc cycle keeps both alive.
        assert!(weak_parent.upgrade().is_some());
        assert!(weak_view.upgrade().is_some());

        cache.dispose();
        drop(cache);

        assert!(
            weak_parent.upgrade().is_none(),
            "TextureCache::dispose must break parent/view Arc cycle"
        );
        assert!(
            weak_view.upgrade().is_none(),
            "TextureCache::dispose must drop view Arc cleanly"
        );
        assert_eq!(
            Arc::strong_count(&ctx),
            1,
            "GpuContext strong count must return to 1 after TextureCache::dispose"
        );
    }
}
