// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Texture pool: decodes guest texture descriptors into [`TextureInfo`] and
//! (once wired to the texture cache) maps descriptor IDs to host textures.
//!
//! Corresponds to C# `Ryujinx.Graphics.Gpu.Image.TexturePool`. This module
//! currently provides the descriptor-decoding half (`get_info` and friends),
//! which is pure and self-contained. The cache-integrated `Get`/`GetForBinding`
//! path (creating/looking up textures via `TextureCache`, the alias lists, the
//! dereference queue) is layered on once `TextureCache` is ported.

// The pool struct + cache-integrated lookups arrive with TextureCache; until
// then only the decoder below is exercised (by tests).
#![allow(dead_code)]

use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Arc, OnceLock};

fn tp_diag_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RYUJINX_DIAG_STATS").is_some())
}

static TP_GET_SYNC_CNT: AtomicU64 = AtomicU64::new(0);
static TP_GET_SYNC_NS: AtomicU64 = AtomicU64::new(0);
static TP_GET_HIT_CNT: AtomicU64 = AtomicU64::new(0);
static TP_GET_FAST_CNT: AtomicU64 = AtomicU64::new(0);
static TP_GET_FAST_NS: AtomicU64 = AtomicU64::new(0);
static TP_GET_SLOW_CNT: AtomicU64 = AtomicU64::new(0);
static TP_GET_SLOW_NS: AtomicU64 = AtomicU64::new(0);
static TP_GET_SPARSE_CNT: AtomicU64 = AtomicU64::new(0);
static TP_GET_SPARSE_NS: AtomicU64 = AtomicU64::new(0);
static TP_GET_UNMAP_CNT: AtomicU64 = AtomicU64::new(0);
static TP_GET_UNMAP_NS: AtomicU64 = AtomicU64::new(0);

// Why pooled textures left their slot (these explain the `slow` count above).
static TP_DROP_DESCRIPTOR_CNT: AtomicU64 = AtomicU64::new(0);
static TP_DROP_FORCED_CNT: AtomicU64 = AtomicU64::new(0);
static TP_REMAP_KEPT_CNT: AtomicU64 = AtomicU64::new(0);
static TP_REMAP_DROPPED_CNT: AtomicU64 = AtomicU64::new(0);

/// Emit `TexturePool::get` diagnostic breakdown when `RYUJINX_DIAG_STATS=1`.
pub(crate) fn dump_tp_diag() {
    if !tp_diag_enabled() {
        return;
    }
    let sc = TP_GET_SYNC_CNT.swap(0, AtomicOrdering::Relaxed);
    let sn = TP_GET_SYNC_NS.swap(0, AtomicOrdering::Relaxed);
    let hc = TP_GET_HIT_CNT.swap(0, AtomicOrdering::Relaxed);
    let fc = TP_GET_FAST_CNT.swap(0, AtomicOrdering::Relaxed);
    let fn_ = TP_GET_FAST_NS.swap(0, AtomicOrdering::Relaxed);
    let lc = TP_GET_SLOW_CNT.swap(0, AtomicOrdering::Relaxed);
    let ln = TP_GET_SLOW_NS.swap(0, AtomicOrdering::Relaxed);
    let spc = TP_GET_SPARSE_CNT.swap(0, AtomicOrdering::Relaxed);
    let spn = TP_GET_SPARSE_NS.swap(0, AtomicOrdering::Relaxed);
    let uc = TP_GET_UNMAP_CNT.swap(0, AtomicOrdering::Relaxed);
    let un = TP_GET_UNMAP_NS.swap(0, AtomicOrdering::Relaxed);
    if sc + hc + fc + lc + spc + uc > 0 {
        eprintln!(
            "[diag-tp] hit={hc} sync={sc}({:.1}ms) fast={fc}({:.1}ms) slow={lc}({:.1}ms) sparse={spc}({:.1}ms) unmap={uc}({:.1}ms)",
            sn as f64 / 1e6,
            fn_ as f64 / 1e6,
            ln as f64 / 1e6,
            spn as f64 / 1e6,
            un as f64 / 1e6,
        );
        let [matched, view, copy, new, evicted] =
            crate::image::texture_cache::take_sampler_resolve_stats();
        let (astc_hits, astc_misses, astc_bytes, astc_budget) =
            crate::image::host_data_cache::take_stats();
        eprintln!(
            "[diag-tp-why] resolve[match={matched} view={view} copy={copy} new={new}] | drop[desc={} forced={} budget_evict={evicted}] | remap[kept={} dropped={}] | astc_cache[hit={astc_hits} miss={astc_misses} {}/{}MiB]",
            TP_DROP_DESCRIPTOR_CNT.swap(0, AtomicOrdering::Relaxed),
            TP_DROP_FORCED_CNT.swap(0, AtomicOrdering::Relaxed),
            TP_REMAP_KEPT_CNT.swap(0, AtomicOrdering::Relaxed),
            TP_REMAP_DROPPED_CNT.swap(0, AtomicOrdering::Relaxed),
            astc_bytes / (1024 * 1024),
            astc_budget / (1024 * 1024),
        );
    }
}

use ryujinx_graphics_gal::{DepthStencilMode, Format, Renderer, SwizzleComponent, Target};
use ryujinx_graphics_texture::size_calculator;

use crate::gpu_context::GpuContext;
use crate::image::format_table;
use crate::image::pool::{DESCRIPTOR_SIZE, Pool};
use crate::image::texture::{Texture, TexturePoolInvalidator};
use crate::image::texture_cache::TextureCache;
use crate::image::{
    FormatInfo, ITextureDescriptor, TextureComponentConverter, TextureDescriptor,
    TextureDescriptorType, TextureInfo, TextureMsaaModeConverter, TextureSearchFlags,
    TextureTargetConverter,
};
use crate::memory::{MemoryManager, PhysicalMemory};

/// Decode a guest [`TextureDescriptor`] into a [`TextureInfo`], also returning
/// the layer size in bytes (0 unless a base-level mip offset was applied).
///
/// Faithful port of C# `TexturePool.GetInfo`: resolves target/format/size,
/// folds 1D targets into 2D (for cache-management compatibility), applies the
/// base-level mip offset to the address, clamps mip levels, and derives the
/// depth-stencil mode from the swizzle.
#[must_use]
pub(crate) fn get_info(descriptor: &TextureDescriptor) -> (TextureInfo, i32) {
    get_info_with_ampere(descriptor, false)
}

#[must_use]
pub(crate) fn get_info_with_ampere(
    descriptor: &TextureDescriptor,
    is_ampere: bool,
) -> (TextureInfo, i32) {
    let mut depth_or_layers = descriptor.unpack_depth();
    let mut levels = descriptor.unpack_levels();

    let msaa_mode = descriptor.unpack_texture_msaa_mode();
    let samples_in_x = TextureMsaaModeConverter::samples_in_x(msaa_mode) as i32;
    let samples_in_y = TextureMsaaModeConverter::samples_in_y(msaa_mode) as i32;

    let stride = descriptor.unpack_stride();

    let descriptor_type = descriptor.unpack_texture_descriptor_type();
    let is_linear = descriptor_type == TextureDescriptorType::Linear;

    let mut target = TextureTargetConverter::convert(
        descriptor.unpack_texture_target(),
        (samples_in_x | samples_in_y) != 1,
    );

    let mut width = if target == Target::TextureBuffer {
        descriptor.unpack_buffer_texture_width()
    } else {
        descriptor.unpack_width()
    };
    let mut height = descriptor.unpack_height();

    if matches!(
        target,
        Target::Texture2DMultisample | Target::Texture2DMultisampleArray
    ) {
        // Divided back before the backend texture is created.
        width *= samples_in_x;
        height *= samples_in_y;
    }

    // 1D targets are folded into 2D so render-target/copy textures (which use 2D
    // targets) can match them in the cache.
    if target == Target::Texture1D {
        target = Target::Texture2D;
        height = 1;
    } else if target == Target::Texture1DArray {
        target = Target::Texture2DArray;
        height = 1;
    }

    let format = descriptor.unpack_format();
    let srgb = descriptor.unpack_srgb();
    let mut gpu_va = descriptor.unpack_address();

    let format_info = format_table::try_get_texture_format(format, srgb).unwrap_or_else(|| {
        if gpu_va != 0 && format != 0 {
            tracing::error!("Invalid texture format {format:#x} (sRGB: {srgb}).");
        }
        FormatInfo::DEFAULT
    });

    let mut gob_blocks_in_y = descriptor.unpack_gob_blocks_in_y();
    let mut gob_blocks_in_z = descriptor.unpack_gob_blocks_in_z();
    let gob_blocks_in_tile_x = descriptor.unpack_gob_blocks_in_tile_x();

    let mut layer_size = 0;

    let min_lod = descriptor.unpack_base_level();
    let max_lod = descriptor.unpack_max_level_inclusive();

    // Linear textures don't support mipmaps, so that case is not handled here.
    if (min_lod != 0 || max_lod + 1 != levels) && target != Target::TextureBuffer && !is_linear {
        let depth = TextureInfo::get_depth_static(target, depth_or_layers);
        let layers = TextureInfo::get_layers_static(target, depth_or_layers);

        let size_info = size_calculator::get_block_linear_texture_size(
            width,
            height,
            depth,
            levels,
            layers,
            i32::from(format_info.block_width),
            i32::from(format_info.block_height),
            i32::from(format_info.bytes_per_pixel),
            gob_blocks_in_y,
            gob_blocks_in_z,
            gob_blocks_in_tile_x,
            0,
        );

        layer_size = size_info.layer_size;

        if min_lod != 0 && min_lod < levels {
            // A non-zero base level adds the mip-level offset to the address so
            // the texture manager can locate the base level of an overlapping
            // cached texture that contains this one.
            gpu_va += size_info.get_mip_offset(min_lod) as u64;

            width = 1.max(width >> min_lod);
            height = 1.max(height >> min_lod);

            if target == Target::Texture3D {
                depth_or_layers = 1.max(depth_or_layers >> min_lod);
            }

            (gob_blocks_in_y, gob_blocks_in_z) = size_calculator::get_mip_gob_block_sizes(
                height,
                depth,
                i32::from(format_info.block_height),
                gob_blocks_in_y,
                gob_blocks_in_z,
                min_lod,
            );
        }

        levels = (max_lod - min_lod) + 1;
    }

    levels = clamp_levels(target, width, height, depth_or_layers, levels);

    let mut swizzle_r = TextureComponentConverter::convert(descriptor.unpack_swizzle_r());
    let mut swizzle_g = TextureComponentConverter::convert(descriptor.unpack_swizzle_g());
    let mut swizzle_b = TextureComponentConverter::convert(descriptor.unpack_swizzle_b());
    let mut swizzle_a = TextureComponentConverter::convert(descriptor.unpack_swizzle_a());

    let depth_stencil_mode = get_depth_stencil_mode(
        format_info.format,
        [swizzle_r, swizzle_g, swizzle_b, swizzle_a],
    );

    if format_info.format.is_depth_or_stencil() {
        swizzle_r = SwizzleComponent::Red;
        swizzle_g = SwizzleComponent::Red;
        swizzle_b = SwizzleComponent::Red;
        swizzle_a = if depth_stencil_mode == DepthStencilMode::Depth {
            SwizzleComponent::One
        } else {
            SwizzleComponent::Red
        };
    }

    let info = TextureInfo {
        gpu_address: gpu_va,
        width,
        height,
        depth_or_layers,
        levels,
        samples_in_x,
        samples_in_y,
        stride,
        is_linear,
        gob_blocks_in_y,
        gob_blocks_in_z,
        gob_blocks_in_tile_x,
        ampere_gob: is_ampere && !descriptor.unpack_tegra_x1_gob(),
        target,
        format_info,
        depth_stencil_mode,
        swizzle_r,
        swizzle_g,
        swizzle_b,
        swizzle_a,
    };

    (info, layer_size)
}

/// Clamp the mipmap level count to the maximum supported by the texture's
/// dimensions. Mirrors C# `TexturePool.ClampLevels`.
#[must_use]
pub(crate) fn clamp_levels(
    target: Target,
    width: i32,
    height: i32,
    depth_or_layers: i32,
    levels: i32,
) -> i32 {
    let mut max_size = width;

    if !matches!(target, Target::Texture1D | Target::Texture1DArray) {
        max_size = max_size.max(height);
    }

    if target == Target::Texture3D {
        max_size = max_size.max(depth_or_layers);
    }

    // BitOperations.Log2(maxSize) + 1.
    let max_levels = (32 - (max_size as u32).leading_zeros()) as i32;
    levels.min(max_levels)
}

/// Derive the depth-stencil mode from the swizzle components. Mirrors C#
/// `TexturePool.GetDepthStencilMode`.
#[must_use]
pub(crate) fn get_depth_stencil_mode(
    format: Format,
    components: [SwizzleComponent; 4],
) -> DepthStencilMode {
    // R = Depth, G = Stencil (inverted on 24-bit depth formats). NVN sets all
    // components to Depth (A = 1.0) for depth, or all to Stencil for stencil.
    let mut component = components[0];
    let mut index = 1;
    while index < 4 && !is_rg(component) {
        component = components[index];
        index += 1;
    }

    if !is_rg(component) {
        return DepthStencilMode::Depth;
    }

    if format == Format::D24UnormS8Uint {
        if component == SwizzleComponent::Red {
            DepthStencilMode::Stencil
        } else {
            DepthStencilMode::Depth
        }
    } else if component == SwizzleComponent::Red {
        DepthStencilMode::Depth
    } else {
        DepthStencilMode::Stencil
    }
}

/// Whether a resolved physical `MultiRange` contains at least one sparse
/// unmapped hole (`PTE_UNMAPPED`).
fn range_is_partially_mapped(range: &ryujinx_memory::range::MultiRange) -> bool {
    use ryujinx_memory::range::AddressRange as _;
    (0..range.count()).any(|i| range.get_sub_range(i).address() == crate::memory::PTE_UNMAPPED)
}

/// Whether a swizzle component is the red or green channel.
const fn is_rg(component: SwizzleComponent) -> bool {
    matches!(component, SwizzleComponent::Red | SwizzleComponent::Green)
}

/// Maps guest texture-descriptor IDs to cached host textures, backed by the
/// generic [`Pool`] (descriptor storage + write tracking). Corresponds to C#
/// `TexturePool` (the cache-integrated half).
pub struct TexturePool<R: Renderer> {
    pool: Pool<R, Arc<Texture<R>>, TextureDescriptor>,
    /// Bitset of slots known to hold empty/unmapped/invalid descriptors so
    /// bindless direct pool scans skip them in O(1) without reading guest RAM.
    /// Cleared for modified IDs inside [`Self::invalidate_range_impl`]
    /// (mirrors C# `TexturePool._invalidMap`).
    invalid_map: Vec<u64>,
    /// Cross-thread slot invalidation queue populated when a cached texture's
    /// GPU virtual address is unmapped/remapped or overlapped by fresh CPU data.
    invalidator: Arc<TexturePoolInvalidator>,
    /// Last observed `MemoryManager::remap_generation()`, used to refresh
    /// sparse textures only when GPU page tables actually change.
    last_remap_gen: u64,
    /// Pool slot indices whose cached texture is partially mapped (contains
    /// `PTE_UNMAPPED` sparse holes) and must be re-evaluated after GPU remaps.
    partially_mapped_slots: Vec<usize>,
    /// Pool slot indices whose syntactically valid descriptor pointed to an
    /// unmapped sparse reservation; cleared from `invalid_map` on GPU remaps.
    unmapped_sparse_slots: Vec<usize>,
    /// Persistent sorted `(slot_idx, texture)` snapshot for direct-from-pool
    /// bindless arrays so multiple shaders/targets/stages reuse one pool scan
    /// per modification sequence with zero allocations or `Arc::clone`s.
    direct_populated: Vec<(i32, Arc<Texture<R>>)>,
    /// Pool `modified_sequence_number` at which `direct_populated` was built.
    direct_populated_seq: i32,
    /// Exclusive upper slot bound for which `direct_populated` was scanned.
    direct_populated_limit: usize,
    /// `global_texture_invalidate_gen()` when `direct_populated` was last validated.
    direct_populated_inv_gen: u64,
    /// Pool slot indices dirtied since `direct_populated_seq` for O(changed)
    /// incremental direct-pool updates (bypassing 4,096-slot full rescans).
    direct_dirty_slots: Vec<usize>,
    /// Set when too many slots or a full remap invalidated incremental tracking.
    direct_dirty_overflow: bool,
    /// Bounded log of `(modified_seq, slot_idx, new_tex)` updates applied to
    /// `direct_populated`, enabling direct-bindless `CachedArrayEntry` instances
    /// to patch only changed slots in O(changed) instead of rescanning all 3,500+
    /// textures across 6-10 descriptor arrays.
    direct_deltas: Vec<(i32, i32, Option<Arc<Texture<R>>>)>,
    /// Oldest `modified_sequence_number` from which `direct_deltas` is complete
    /// (`i32::MAX` when no incremental history is available).
    direct_delta_base_seq: i32,
    /// Reusable 32 KiB scratch buffer for bulk descriptor reads during direct scans.
    direct_chunk_buf: Vec<u8>,
    /// Linked-list timestamp for the pool cache (`IPool` equivalent).
    pub cache_timestamp: u64,
}

impl<R: Renderer + 'static> TexturePool<R> {
    /// Create a texture pool over `[address, address + (maximum_id+1)*0x20)`.
    pub fn new(
        context: Arc<GpuContext<R>>,
        physical_memory: Arc<PhysicalMemory>,
        address: u64,
        maximum_id: i32,
    ) -> Self {
        let count = (maximum_id.max(-1) + 1) as usize;
        let words = count.div_ceil(64);
        Self {
            pool: Pool::new(context, physical_memory, address, maximum_id),
            invalid_map: vec![0u64; words],
            invalidator: Arc::new(TexturePoolInvalidator::default()),
            last_remap_gen: 0,
            partially_mapped_slots: Vec::new(),
            unmapped_sparse_slots: Vec::new(),
            direct_populated: Vec::new(),
            direct_populated_seq: i32::MIN,
            direct_populated_limit: 0,
            direct_populated_inv_gen: 0,
            direct_dirty_slots: Vec::new(),
            direct_dirty_overflow: true,
            direct_deltas: Vec::new(),
            direct_delta_base_seq: i32::MAX,
            direct_chunk_buf: Vec::new(),
            cache_timestamp: 0,
        }
    }

    #[inline]
    fn is_invalid_slot(&self, idx: usize) -> bool {
        let word = idx >> 6;
        word < self.invalid_map.len() && ((self.invalid_map[word] >> (idx & 63)) & 1) != 0
    }

    #[inline]
    fn set_invalid_slot(&mut self, idx: usize) {
        let word = idx >> 6;
        if let Some(bits) = self.invalid_map.get_mut(word) {
            *bits |= 1u64 << (idx & 63);
        }
    }

    #[inline]
    fn clear_invalid_slot(invalid_map: &mut [u64], idx: usize) {
        let word = idx >> 6;
        if let Some(bits) = invalid_map.get_mut(word) {
            *bits &= !(1u64 << (idx & 63));
        }
    }

    /// Decode a 32-byte little-endian descriptor slice into a [`TextureDescriptor`].
    #[inline]
    fn decode_descriptor_bytes(bytes: &[u8]) -> TextureDescriptor {
        let w = |i: usize| -> u32 {
            u32::from_le_bytes([
                bytes[i * 4],
                bytes[i * 4 + 1],
                bytes[i * 4 + 2],
                bytes[i * 4 + 3],
            ])
        };
        TextureDescriptor {
            word0: w(0),
            word1: w(1),
            word2: w(2),
            word3: w(3),
            word4: w(4),
            word5: w(5),
            word6: w(6),
            word7: w(7),
        }
    }

    /// Pool base address.
    #[must_use]
    pub const fn address(&self) -> u64 {
        self.pool.address()
    }

    /// Whether `id` is within the pool's valid descriptor range.
    #[must_use]
    pub const fn is_valid_id(&self, id: i32) -> bool {
        self.pool.is_valid_id(id)
    }

    /// Read the guest texture descriptor for `id` from the pool's memory.
    /// Mirrors C# `Pool.GetDescriptorRef` (via `TexturePool.GetForBinding`).
    /// `id` must be valid (see [`is_valid_id`](Self::is_valid_id)).
    #[must_use]
    pub fn get_descriptor(&self, id: i32) -> TextureDescriptor {
        self.pool.get_descriptor(id)
    }

    /// Return the already-cached [`TextureDescriptor`] for a populated pool
    /// slot without re-reading guest physical memory, falling back to
    /// [`Self::get_descriptor`] only when the slot is unpopulated.
    #[inline]
    #[must_use]
    pub fn get_cached_descriptor(&self, id: i32) -> TextureDescriptor {
        if self.pool.is_valid_id(id) {
            let idx = id as usize;
            if self.pool.items()[idx].is_some() {
                return self.pool.descriptor_cache()[idx];
            }
        }
        self.pool.get_descriptor(id)
    }

    #[inline]
    fn note_direct_dirty_slot(&mut self, idx: usize) {
        if self.direct_dirty_overflow {
            return;
        }
        if self.direct_dirty_slots.len() >= 2048 {
            self.direct_dirty_overflow = true;
            self.direct_dirty_slots.clear();
        } else {
            self.direct_dirty_slots.push(idx);
        }
    }

    /// Returns the recorded `(modified_seq, slot_idx, new_tex)` delta log if it
    /// covers every pool modification since `since_seq` and `direct_populated`
    /// is currently up-to-date.
    #[inline]
    #[must_use]
    pub fn direct_delta_since(
        &self,
        since_seq: i32,
    ) -> Option<&[(i32, i32, Option<Arc<Texture<R>>>)]> {
        if since_seq != i32::MIN
            && since_seq >= self.direct_delta_base_seq
            && self.direct_populated_seq == self.pool.modified_sequence_number()
        {
            Some(&self.direct_deltas)
        } else {
            None
        }
    }

    /// Current modified sequence number of the underlying descriptor pool.
    #[inline]
    #[must_use]
    pub fn modified_sequence_number(&self) -> i32 {
        self.pool.modified_sequence_number()
    }

    /// Drain any cross-thread unmap/remap or overlap slot invalidations queued
    /// against this pool (mirrors C# `TexturePool.ProcessDereferenceQueue`).
    fn process_invalidations(&mut self, cache: &mut TextureCache<R>) {
        if self.invalidator.has_pending() {
            for disposed in self.drop_invalidated_slots() {
                cache.remove_texture_from_cache(&disposed);
            }
        }
    }

    /// Empty all slots queued for invalidation and return the textures that were
    /// disposed as a result.
    fn drop_invalidated_slots(&mut self) -> Vec<Arc<Texture<R>>> {
        let mut disposed = Vec::new();
        let ids = self.invalidator.take_pending();
        let pool_addr = self.pool.address();
        let mut any_changed = false;
        for id in ids {
            if !self.pool.is_valid_id(id) {
                continue;
            }
            let idx = id as usize;
            Self::clear_invalid_slot(&mut self.invalid_map, idx);
            if let Some(old) = self.pool.items_mut()[idx].take() {
                any_changed = true;
                TP_DROP_FORCED_CNT.fetch_add(1, AtomicOrdering::Relaxed);
                self.note_direct_dirty_slot(idx);
                if !old.is_disposed() && old.decrement_pool_reference(pool_addr, id) {
                    disposed.push(old);
                }
            }
        }
        if any_changed {
            self.pool.bump_modified_sequence();
        }
        disposed
    }

    /// Compare slots whose texture overlapped a GPU unmap/remap against the live
    /// page table, dropping only those whose pages actually moved (mirrors the
    /// remapping half of C# `TexturePool.ProcessDereferenceQueue`).
    fn process_pending_remaps(
        &mut self,
        memory_manager: &MemoryManager,
        cache: &mut TextureCache<R>,
    ) {
        if !self.invalidator.has_pending_remaps() {
            return;
        }
        let mut ids = self.invalidator.take_pending_remaps();
        ids.sort_unstable();
        ids.dedup();
        let pool_addr = self.pool.address();
        let mut any_changed = false;
        for id in ids {
            if !self.pool.is_valid_id(id) {
                continue;
            }
            let idx = id as usize;
            let Some(tex) = self.pool.items()[idx].clone() else {
                continue;
            };
            if !tex.is_disposed() && self.slot_mapping_unchanged(idx, &tex, memory_manager) {
                TP_REMAP_KEPT_CNT.fetch_add(1, AtomicOrdering::Relaxed);
                continue;
            }
            TP_REMAP_DROPPED_CNT.fetch_add(1, AtomicOrdering::Relaxed);
            self.pool.items_mut()[idx] = None;
            Self::clear_invalid_slot(&mut self.invalid_map, idx);
            self.note_direct_dirty_slot(idx);
            any_changed = true;
            if !tex.is_disposed() && tex.decrement_pool_reference(pool_addr, id) {
                cache.remove_texture_from_cache(&tex);
            }
        }
        if any_changed {
            self.pool.bump_modified_sequence();
        }
    }

    /// Whether the GPU VA in slot `idx`'s descriptor still maps to exactly the
    /// physical pages `tex` was created over.
    fn slot_mapping_unchanged(
        &self,
        idx: usize,
        tex: &Arc<Texture<R>>,
        memory_manager: &MemoryManager,
    ) -> bool {
        // Sparse virtual textures follow remaps in place via `sync_sparse`.
        if tex.is_sparse_virtual() {
            return true;
        }
        // The slot may alias the texture through a different GPU VA than the one
        // the texture was created with, so check the slot's own address.
        let is_ampere = self.pool.context().is_ampere();
        let (info, _) = get_info_with_ampere(&self.pool.descriptor_cache()[idx], is_ampere);
        let stamp = memory_manager.snapshot_va_mapping_stamp(info.gpu_address, tex.size());
        let range = memory_manager.get_physical_regions(info.gpu_address, tex.size());
        if !tex.range_equals(&range) {
            return false;
        }
        if tex.info().gpu_address == info.gpu_address {
            tex.note_mapping_verified();
            tex.set_va_mapping_stamp(stamp);
        }
        true
    }

    /// Synchronize the pool against guest memory and decrement reference
    /// counts on any replaced cached textures, removing disposed entries from
    /// `cache`.
    fn sync_with_cache(&mut self, cache: &mut TextureCache<R>) {
        self.process_invalidations(cache);
        let removed: std::cell::RefCell<Vec<(i32, Arc<Texture<R>>)>> =
            std::cell::RefCell::new(Vec::new());
        let touched: std::cell::RefCell<Vec<usize>> = std::cell::RefCell::new(Vec::new());
        let touched_overflow = std::cell::Cell::new(self.direct_dirty_overflow);
        let invalid_map = std::cell::RefCell::new(std::mem::take(&mut self.invalid_map));
        self.pool.synchronize_memory_checked(&|pool, addr, size| {
            Self::invalidate_range_impl(
                pool,
                &mut invalid_map.borrow_mut(),
                addr,
                size,
                &mut removed.borrow_mut(),
                &mut touched.borrow_mut(),
                &touched_overflow,
            )
        });
        self.invalid_map = invalid_map.into_inner();
        if touched_overflow.get() {
            self.direct_dirty_overflow = true;
            self.direct_dirty_slots.clear();
        } else {
            for idx in touched.into_inner() {
                self.note_direct_dirty_slot(idx);
            }
        }
        let pool_addr = self.pool.address();
        for (id, old) in removed.into_inner() {
            TP_DROP_DESCRIPTOR_CNT.fetch_add(1, AtomicOrdering::Relaxed);
            if !old.is_disposed() {
                // Keep clean non-sparse, non-buffer textures evicted from
                // transient ring-buffer TIC slots alive in `AutoDeleteCache`
                // (bounded by VRAM budget) so static textures are not destroyed
                // and re-uploaded every frame on slot wrap-around. Textures it
                // already holds move to the most-recently-used end, since they
                // were sampled long after the lift that put them there.
                if (old.has_one_reference() || old.cache_node().is_some())
                    && !old.is_sparse_virtual()
                    && !old.changed_mapping()
                    && old.info().target != Target::TextureBuffer
                    && !old.check_modified(false)
                {
                    cache.lift(&old);
                }
                if old.decrement_pool_reference(pool_addr, id) {
                    cache.remove_texture_from_cache(&old);
                }
            }
        }
    }

    #[inline]
    fn sync_if_needed(&mut self, cache: &mut TextureCache<R>) {
        self.process_invalidations(cache);
        let ctx_seq = self.pool.context().sequence_number();
        if self.pool.sequence_number() != ctx_seq {
            self.pool.set_sequence_number(ctx_seq);
            self.sync_with_cache(cache);
        }
    }

    /// Re-evaluate sparsely mapped / previously-unmapped pool slots whenever
    /// the GPU page table has changed (e.g. `NVGPU_AS_IOCTL_REMAP` streaming
    /// tiles into a sparse 3D irradiance volume).
    pub fn sync_remaps(&mut self, memory_manager: &MemoryManager, cache: &mut TextureCache<R>) {
        self.process_pending_remaps(memory_manager, cache);
        let remap_gen = memory_manager.remap_generation();
        if remap_gen == self.last_remap_gen {
            return;
        }
        self.last_remap_gen = remap_gen;

        let mut any_changed = false;
        let mut changed_slots: Vec<usize> = Vec::new();
        for idx in self.unmapped_sparse_slots.drain(..) {
            Self::clear_invalid_slot(&mut self.invalid_map, idx);
            changed_slots.push(idx);
            any_changed = true;
        }

        let pool_addr = self.pool.address();
        let slots = std::mem::take(&mut self.partially_mapped_slots);
        let mut keep = Vec::with_capacity(slots.len());
        for idx in slots {
            let Some(tex) = self.pool.items().get(idx).and_then(Option::as_ref).cloned() else {
                continue;
            };
            if tex.is_disposed() {
                self.pool.items_mut()[idx] = None;
                changed_slots.push(idx);
                any_changed = true;
                continue;
            }
            // Most remaps land elsewhere in the address space; the page-table
            // stamp rules those out without walking the texture's pages.
            if tex.is_va_mapping_unchanged(memory_manager) {
                keep.push(idx);
                continue;
            }
            let gpu_address = tex.info().gpu_address;
            let stamp = memory_manager.snapshot_va_mapping_stamp(gpu_address, tex.size());
            let new_range = memory_manager.get_physical_regions(gpu_address, tex.size());
            if tex.range_equals(&new_range) {
                tex.note_mapping_verified();
                tex.set_va_mapping_stamp(stamp);
                if range_is_partially_mapped(&new_range) {
                    keep.push(idx);
                }
            } else {
                self.pool.items_mut()[idx] = None;
                Self::clear_invalid_slot(&mut self.invalid_map, idx);
                if tex.decrement_pool_reference(pool_addr, idx as i32) {
                    cache.remove_texture_from_cache(&tex);
                }
                changed_slots.push(idx);
                any_changed = true;
            }
        }
        self.partially_mapped_slots = keep;

        if any_changed {
            for idx in changed_slots {
                self.note_direct_dirty_slot(idx);
            }
            self.pool.bump_modified_sequence();
        }
    }

    /// Resolve a non-cached slot from its already-read [`TextureDescriptor`],
    /// recording empty/unmapped slots in `invalid_map`. Supports sparse virtual
    /// textures whose leading pages are unmapped by resolving via
    /// [`MemoryManager::translate_first_mapped`] (matching C# `TextureCache.FindOrCreateTexture`).
    fn resolve_slot_from_descriptor(
        &mut self,
        idx: usize,
        descriptor: TextureDescriptor,
        memory_manager: &MemoryManager,
        cache: &mut TextureCache<R>,
    ) -> Option<Arc<Texture<R>>> {
        // A pool index may point at an uninitialized guest heap slot;
        // reject null or out-of-range GPU VAs before decoding fields.
        let raw_gpu_va = descriptor.unpack_address();
        if raw_gpu_va == 0 || raw_gpu_va >= (1u64 << 40) {
            self.set_invalid_slot(idx);
            self.pool.descriptor_cache_mut()[idx] = descriptor;
            return None;
        }
        // Validate format unconditionally before decoding or allocating so
        // uninitialized / garbage bindless TIC slots pointing into mapped GPU
        // memory never fall back to `FormatInfo::DEFAULT` with bogus multi-GiB
        // dimensions.
        let fmt = descriptor.unpack_format();
        if fmt == 0 || format_table::try_get_texture_format(fmt, descriptor.unpack_srgb()).is_none()
        {
            self.set_invalid_slot(idx);
            self.pool.descriptor_cache_mut()[idx] = descriptor;
            return None;
        }
        let (info, layer_size) = get_info_with_ampere(&descriptor, self.pool.context().is_ampere());
        if info.width < 1
            || info.height < 1
            || info.levels < 1
            || (info.target != Target::TextureBuffer
                && (info.width > 16_384 || info.height > 16_384 || info.depth_or_layers > 2048))
            || (matches!(
                info.target,
                Target::Texture3D
                    | Target::Texture2DArray
                    | Target::Texture2DMultisampleArray
                    | Target::CubemapArray
            ) && info.depth_or_layers < 1)
        {
            self.set_invalid_slot(idx);
            self.pool.descriptor_cache_mut()[idx] = descriptor;
            return None;
        }
        let size_info = info.calculate_size_info(layer_size);
        let total_size_u64 = size_info.total_size_u64;
        if total_size_u64 == 0 {
            self.set_invalid_slot(idx);
            self.pool.descriptor_cache_mut()[idx] = descriptor;
            return None;
        }

        // Native Vulkan sparse virtual texture path for multi-GiB open-world
        // megatextures / lightmap atlases (e.g. Switch 2 8192x8192x68 ASTC/BC6H
        // virtual arrays up to 5.67 GiB backed by sparse 64 KiB remapped tiles).
        const SPARSE_VT_THRESHOLD: u64 = 256 * 1024 * 1024;
        const SPARSE_VT_MAX_BYTES: u64 = 32 * 1024 * 1024 * 1024;
        let caps = self.pool.context().capabilities();
        let is_sparse_vt = caps.supports_sparse_image_2d
            && !info.is_linear
            && info.samples() == 1
            && !info.format_info.format.is_depth_or_stencil()
            && matches!(
                info.target,
                Target::Texture2D | Target::Texture2DArray | Target::Cubemap | Target::CubemapArray
            )
            && total_size_u64 > SPARSE_VT_THRESHOLD
            && total_size_u64 <= SPARSE_VT_MAX_BYTES
            && info.gpu_address.saturating_add(total_size_u64) <= (1u64 << 40);

        if is_sparse_vt {
            let diag = tp_diag_enabled();
            let t_sp = diag.then(std::time::Instant::now);
            let texture =
                if let Some(existing) = cache.find_existing_sparse_texture(&info, memory_manager) {
                    existing
                } else {
                    let first_mapped =
                        memory_manager.translate_first_mapped(info.gpu_address, total_size_u64);
                    if first_mapped == crate::memory::PTE_UNMAPPED {
                        self.set_invalid_slot(idx);
                        if !self.unmapped_sparse_slots.contains(&idx) {
                            self.unmapped_sparse_slots.push(idx);
                        }
                        if let Some(t0) = t_sp {
                            TP_GET_SPARSE_CNT.fetch_add(1, AtomicOrdering::Relaxed);
                            TP_GET_SPARSE_NS.fetch_add(
                                u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                                AtomicOrdering::Relaxed,
                            );
                        }
                        return None;
                    }
                    cache.find_or_create_sparse_texture(info, size_info, memory_manager)
                };
            texture.increment_pool_reference(
                self.pool.address(),
                idx as i32,
                raw_gpu_va,
                Arc::downgrade(&self.invalidator),
            );
            self.pool.items_mut()[idx] = Some(Arc::clone(&texture));
            self.pool.descriptor_cache_mut()[idx] = descriptor;
            if let Some(t0) = t_sp {
                TP_GET_SPARSE_CNT.fetch_add(1, AtomicOrdering::Relaxed);
                TP_GET_SPARSE_NS.fetch_add(
                    u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    AtomicOrdering::Relaxed,
                );
            }
            return Some(texture);
        }

        if total_size_u64 > 1024 * 1024 * 1024 {
            self.set_invalid_slot(idx);
            return None;
        }
        let diag = tp_diag_enabled();
        let t_res = diag.then(std::time::Instant::now);
        let mut address = memory_manager.translate(info.gpu_address);
        // Fast O(1) cache hit for transient/ring-buffer TIC slots pointing to
        // an already-cached texture whose GPU VA mapping is unchanged, avoiding
        // multi-thousand-page `get_physical_regions` walks on every bind.
        let (texture, is_partially_mapped) = if address == crate::memory::PTE_UNMAPPED {
            address = memory_manager.translate_first_mapped(info.gpu_address, total_size_u64);
            if address == crate::memory::PTE_UNMAPPED {
                self.set_invalid_slot(idx);
                if !self.unmapped_sparse_slots.contains(&idx) {
                    self.unmapped_sparse_slots.push(idx);
                }
                return None;
            }
            let map_stamp =
                memory_manager.snapshot_va_mapping_stamp(info.gpu_address, total_size_u64);
            let range = memory_manager.get_physical_regions(info.gpu_address, total_size_u64);
            let is_pm = range_is_partially_mapped(&range);
            let Some(tex) = cache.find_or_create_texture(
                address,
                info,
                TextureSearchFlags::FOR_SAMPLER,
                Some(range),
                layer_size,
            ) else {
                self.set_invalid_slot(idx);
                return None;
            };
            if tex.info().gpu_address == info.gpu_address && !tex.changed_mapping() {
                tex.set_va_mapping_stamp(map_stamp);
            }
            if let Some(t0) = t_res {
                TP_GET_UNMAP_CNT.fetch_add(1, AtomicOrdering::Relaxed);
                TP_GET_UNMAP_NS.fetch_add(
                    u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    AtomicOrdering::Relaxed,
                );
            }
            (tex, is_pm)
        } else if let Some(existing) = cache.find_matching_texture_fast(
            address,
            &info,
            TextureSearchFlags::FOR_SAMPLER,
            memory_manager,
        ) {
            existing.synchronize_memory();
            let pm = existing.is_partially_mapped();
            if let Some(t0) = t_res {
                TP_GET_FAST_CNT.fetch_add(1, AtomicOrdering::Relaxed);
                TP_GET_FAST_NS.fetch_add(
                    u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    AtomicOrdering::Relaxed,
                );
            }
            (existing, pm)
        } else {
            let map_stamp =
                memory_manager.snapshot_va_mapping_stamp(info.gpu_address, total_size_u64);
            let range = memory_manager.get_physical_regions(info.gpu_address, total_size_u64);
            let is_pm = range_is_partially_mapped(&range);
            let Some(tex) = cache.find_or_create_texture(
                address,
                info,
                TextureSearchFlags::FOR_SAMPLER,
                Some(range),
                layer_size,
            ) else {
                self.set_invalid_slot(idx);
                return None;
            };
            if tex.info().gpu_address == info.gpu_address && !tex.changed_mapping() {
                tex.set_va_mapping_stamp(map_stamp);
            }
            if let Some(t0) = t_res {
                TP_GET_SLOW_CNT.fetch_add(1, AtomicOrdering::Relaxed);
                TP_GET_SLOW_NS.fetch_add(
                    u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    AtomicOrdering::Relaxed,
                );
            }
            (tex, is_pm)
        };
        static GSV_TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        static VDEC_TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if (raw_gpu_va >= 0xc0_0000_0000
            && *GSV_TRACE.get_or_init(|| std::env::var_os("RYUJINX_GSV_TRACE").is_some()))
            || (*VDEC_TRACE.get_or_init(|| std::env::var_os("RYUJINX_VDEC_TRACE").is_some())
                && info.width == 1920
                && info.height == 1080
                && !info.format_info.format.is_depth_or_stencil())
        {
            static GSV_POOL_CNT: std::sync::atomic::AtomicU32 =
                std::sync::atomic::AtomicU32::new(0);
            let n = GSV_POOL_CNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if n < 32 {
                let ti = texture.info();
                eprintln!(
                    "[gsv-tic] pool #{n} idx={idx} va={raw_gpu_va:#x} phys={address:#x} {}x{}x{} fmt={:?} linear={} stride={} gob_y={} gob_z={} tile_x={} amp={} swz=({:?},{:?},{:?},{:?}) w=[{:#x},{:#x},{:#x},{:#x},{:#x},{:#x},{:#x},{:#x}]",
                    ti.width,
                    ti.height,
                    ti.depth_or_layers,
                    ti.format_info.format,
                    ti.is_linear,
                    ti.stride,
                    ti.gob_blocks_in_y,
                    ti.gob_blocks_in_z,
                    ti.gob_blocks_in_tile_x,
                    ti.ampere_gob,
                    ti.swizzle_r,
                    ti.swizzle_g,
                    ti.swizzle_b,
                    ti.swizzle_a,
                    descriptor.word0,
                    descriptor.word1,
                    descriptor.word2,
                    descriptor.word3,
                    descriptor.word4,
                    descriptor.word5,
                    descriptor.word6,
                    descriptor.word7,
                );
            }
        }
        texture.increment_pool_reference(
            self.pool.address(),
            idx as i32,
            raw_gpu_va,
            Arc::downgrade(&self.invalidator),
        );
        self.pool.items_mut()[idx] = Some(Arc::clone(&texture));
        self.pool.descriptor_cache_mut()[idx] = descriptor;
        if is_partially_mapped && !self.partially_mapped_slots.contains(&idx) {
            self.partially_mapped_slots.push(idx);
        }
        Some(texture)
    }

    /// Fast slot validation: after syncing pool modifications and remaps, check
    /// whether slot `id` still holds the exact live `expected` texture so single
    /// texture bindings survive unrelated TIC updates elsewhere in the pool.
    #[inline]
    pub fn is_slot_unchanged(
        &mut self,
        id: i32,
        expected: &Arc<Texture<R>>,
        memory_manager: &MemoryManager,
        cache: &mut TextureCache<R>,
    ) -> bool {
        if !self.pool.is_valid_id(id) {
            return false;
        }
        self.sync_if_needed(cache);
        self.sync_remaps(memory_manager, cache);
        self.is_slot_unchanged_synced(id, expected, cache)
    }

    /// Pre-synced variant of [`Self::is_slot_unchanged`] for callers (such as
    /// `TextureBindingsManager::commit_bindings`) that already synchronized
    /// pool memory and remaps for the current draw/dispatch.
    #[inline]
    pub fn is_slot_unchanged_synced(
        &mut self,
        id: i32,
        expected: &Arc<Texture<R>>,
        cache: &mut TextureCache<R>,
    ) -> bool {
        if !self.pool.is_valid_id(id) {
            return false;
        }
        if self.invalidator.has_pending() {
            self.process_invalidations(cache);
        }
        // A remap arrived since the caller synchronized: without the page table
        // at hand, report the slot as changed so it goes through `get_synced`.
        if self.invalidator.has_pending_remaps() {
            return false;
        }
        if let Some(tex) = &self.pool.items()[id as usize] {
            if Arc::ptr_eq(tex, expected) && !tex.is_disposed() {
                let ctx = self.pool.context();
                tex.touch_used_seq(ctx.sequence_number());
                tex.touch_used_frame(ctx.frame_number());
                return true;
            }
        }
        false
    }

    /// Fast empty-slot validation: returns `true` if descriptor `id` is out of
    /// bounds or still marked invalid/empty after syncing pool modifications,
    /// letting indirect texture arrays skip trailing zero slots in O(1).
    #[inline]
    pub fn is_slot_empty_unchanged(
        &mut self,
        id: i32,
        memory_manager: &MemoryManager,
        cache: &mut TextureCache<R>,
    ) -> bool {
        if !self.pool.is_valid_id(id) {
            return true;
        }
        self.sync_if_needed(cache);
        self.sync_remaps(memory_manager, cache);
        self.is_slot_empty_unchanged_synced(id, cache)
    }

    /// Pre-synced variant of [`Self::is_slot_empty_unchanged`].
    #[inline]
    pub fn is_slot_empty_unchanged_synced(&mut self, id: i32, cache: &mut TextureCache<R>) -> bool {
        if !self.pool.is_valid_id(id) {
            return true;
        }
        if self.invalidator.has_pending() {
            self.process_invalidations(cache);
        }
        let idx = id as usize;
        self.pool.items()[idx].is_none() && self.is_invalid_slot(idx)
    }

    /// Resolve descriptor `id` to its cached texture, creating it through
    /// `cache` on a miss (translating the descriptor's GPU address via
    /// `memory_manager`). Synchronizes the pool with guest memory once per
    /// frame. Mirrors C# `TexturePool.Get`.
    pub fn get(
        &mut self,
        id: i32,
        memory_manager: &MemoryManager,
        cache: &mut TextureCache<R>,
    ) -> Option<Arc<Texture<R>>> {
        if !self.pool.is_valid_id(id) {
            return None;
        }

        let diag = tp_diag_enabled();
        let t_sync = diag.then(std::time::Instant::now);
        let prev_seq = self.pool.sequence_number();
        self.sync_if_needed(cache);
        if let Some(t0) = t_sync {
            if prev_seq != self.pool.sequence_number() {
                TP_GET_SYNC_CNT.fetch_add(1, AtomicOrdering::Relaxed);
                TP_GET_SYNC_NS.fetch_add(
                    u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    AtomicOrdering::Relaxed,
                );
            }
        }
        self.sync_remaps(memory_manager, cache);

        self.get_synced_inner(id, memory_manager, cache, diag)
    }

    /// Pre-synced variant of [`Self::get`] for callers that already ran
    /// `sync_remaps` + `check_modified` on this pool for the current commit.
    #[inline]
    pub fn get_synced(
        &mut self,
        id: i32,
        memory_manager: &MemoryManager,
        cache: &mut TextureCache<R>,
    ) -> Option<Arc<Texture<R>>> {
        if !self.pool.is_valid_id(id) {
            return None;
        }
        if self.invalidator.has_pending() {
            self.process_invalidations(cache);
        }
        self.process_pending_remaps(memory_manager, cache);
        self.get_synced_inner(id, memory_manager, cache, tp_diag_enabled())
    }

    #[inline]
    fn get_synced_inner(
        &mut self,
        id: i32,
        memory_manager: &MemoryManager,
        cache: &mut TextureCache<R>,
        diag: bool,
    ) -> Option<Arc<Texture<R>>> {
        let idx = id as usize;
        // Never return a previously disposed texture whose host allocation was
        // released (e.g. if evicted outside the pool); clear the slot and
        // re-resolve from the cache.
        if let Some(tex) = &self.pool.items()[idx] {
            if !tex.is_disposed() {
                if diag {
                    TP_GET_HIT_CNT.fetch_add(1, AtomicOrdering::Relaxed);
                }
                let ctx = self.pool.context();
                tex.touch_used_seq(ctx.sequence_number());
                tex.touch_used_frame(ctx.frame_number());
                return Some(Arc::clone(tex));
            }
            self.pool.items_mut()[idx] = None;
        }

        if self.is_invalid_slot(idx) {
            return None;
        }

        let descriptor = self.pool.get_descriptor(id);
        self.resolve_slot_from_descriptor(idx, descriptor, memory_manager, cache)
    }

    /// Bulk-scan `[0, count)` for a direct-from-pool bindless texture/image
    /// array, returning a borrowed sorted slice of populated `(slot_idx, texture)`
    /// pairs (callers should stop at `slot_idx >= count`).
    ///
    /// Caches the populated snapshot on the pool keyed by
    /// `(modified_sequence_number, limit, global_texture_invalidate_gen)` so
    /// multiple graphics/compute stages and bindless array targets share a single
    /// pool scan per TIC modification with zero heap allocations or `Arc::clone`s.
    pub fn scan_populated_direct_ref(
        &mut self,
        count: i32,
        memory_manager: &MemoryManager,
        cache: &mut TextureCache<R>,
    ) -> &[(i32, Arc<Texture<R>>)] {
        let limit = (count.max(0) as usize).min(self.pool.items().len());
        if limit == 0 {
            return &[];
        }

        self.sync_if_needed(cache);
        self.sync_remaps(memory_manager, cache);

        let mut cur_seq = self.pool.modified_sequence_number();
        let cur_inv_gen = super::texture::global_texture_invalidate_gen();
        if self.direct_populated_seq == cur_seq && self.direct_populated_limit >= limit {
            if self.direct_populated_inv_gen == cur_inv_gen {
                return &self.direct_populated;
            }
            if self.direct_populated.iter().all(|(_, t)| !t.is_disposed()) {
                self.direct_populated_inv_gen = cur_inv_gen;
                return &self.direct_populated;
            }
        }

        // Incremental O(changed) patch path when `direct_populated` is already
        // populated and only a bounded set of slots (or zero slots on a no-op
        // TIC page touch) changed since the last scan. If any cached textures
        // were disposed outside the pool (e.g. VRAM eviction), bump the pool's
        // modified sequence number BEFORE recording deltas so every secondary
        // bindless array observes `d_seq > prev_seq` instead of silently
        // skipping the delta and keeping a destroyed `VkImageView` bound.
        if self.direct_populated_seq != i32::MIN
            && self.direct_populated_limit >= limit
            && !self.direct_dirty_overflow
            && self.direct_populated_inv_gen != cur_inv_gen
        {
            let mut disposed_slots: Vec<usize> = Vec::new();
            for &(slot_i32, ref tex) in &self.direct_populated {
                if tex.is_disposed() {
                    disposed_slots.push(slot_i32 as usize);
                }
            }
            if !disposed_slots.is_empty() {
                self.pool.bump_modified_sequence();
                cur_seq = self.pool.modified_sequence_number();
                for slot in disposed_slots {
                    self.note_direct_dirty_slot(slot);
                }
            }
        }
        let can_patch = self.direct_populated_seq != i32::MIN
            && self.direct_populated_limit >= limit
            && !self.direct_dirty_overflow;
        if can_patch {
            if self.direct_dirty_slots.is_empty() {
                // Page was touched by CPU without modifying any live or valid
                // descriptor: advance sequence in O(1) while preserving
                // `direct_deltas` so bindless arrays never fall back to a full rebuild.
                self.direct_populated_seq = cur_seq;
                self.direct_populated_inv_gen = cur_inv_gen;
                return &self.direct_populated;
            }
            if self.direct_populated_seq == cur_seq {
                self.pool.bump_modified_sequence();
                cur_seq = self.pool.modified_sequence_number();
            }
            let mut dirty = std::mem::take(&mut self.direct_dirty_slots);
            dirty.sort_unstable();
            dirty.dedup();
            if self.direct_deltas.len() + dirty.len() > 4096 {
                self.direct_deltas.clear();
                self.direct_delta_base_seq = cur_seq.saturating_add(1);
            }
            let scan_limit = self.direct_populated_limit;
            for slot in dirty {
                if slot >= scan_limit {
                    continue;
                }
                let slot_i32 = slot as i32;
                let resolved = if let Some(tex) = &self.pool.items()[slot] {
                    if tex.is_disposed() {
                        self.pool.items_mut()[slot] = None;
                        if self.is_invalid_slot(slot) {
                            None
                        } else {
                            let desc = self.pool.get_descriptor(slot_i32);
                            let t = self.resolve_slot_from_descriptor(
                                slot,
                                desc,
                                memory_manager,
                                cache,
                            );
                            if let Some(ref tex) = t {
                                tex.mark_direct_bindless();
                            }
                            t
                        }
                    } else {
                        tex.mark_direct_bindless();
                        Some(Arc::clone(tex))
                    }
                } else if self.is_invalid_slot(slot) {
                    None
                } else {
                    let desc = self.pool.get_descriptor(slot_i32);
                    let t = self.resolve_slot_from_descriptor(slot, desc, memory_manager, cache);
                    if let Some(ref tex) = t {
                        tex.mark_direct_bindless();
                    }
                    t
                };

                let changed = match self
                    .direct_populated
                    .binary_search_by_key(&slot_i32, |(s, _)| *s)
                {
                    Ok(pos) => {
                        if let Some(new_tex) = &resolved {
                            if Arc::ptr_eq(&self.direct_populated[pos].1, new_tex) {
                                false
                            } else {
                                self.direct_populated[pos].1 = Arc::clone(new_tex);
                                true
                            }
                        } else {
                            self.direct_populated.remove(pos);
                            true
                        }
                    }
                    Err(pos) => match &resolved {
                        Some(new_tex) => {
                            self.direct_populated
                                .insert(pos, (slot_i32, Arc::clone(new_tex)));
                            true
                        }
                        None => false,
                    },
                };
                if changed && self.direct_delta_base_seq != cur_seq {
                    self.direct_deltas.push((cur_seq, slot_i32, resolved));
                }
            }
            self.direct_populated_seq = cur_seq;
            self.direct_populated_inv_gen = super::texture::global_texture_invalidate_gen();
            return &self.direct_populated;
        }

        const CHUNK_SLOTS: usize = 1024; // 1024 * 32B = 32 KiB per bulk read
        const DESC_BYTES: usize = DESCRIPTOR_SIZE as usize;

        // If a full rescan is forced solely by an out-of-band texture disposal
        // (no guest pool write bumped `modified_sequence_number`), bump the
        // sequence now so sibling bindless arrays see `pools_changed` and drop
        // any stale descriptors.
        if self.direct_populated_seq == cur_seq && self.direct_populated_inv_gen != cur_inv_gen {
            self.pool.bump_modified_sequence();
            cur_seq = self.pool.modified_sequence_number();
        }

        let scan_limit = limit.max(self.direct_populated_limit);
        self.direct_populated.clear();
        let mut chunk_buf = std::mem::take(&mut self.direct_chunk_buf);
        let pool_base = self.pool.address();

        let mut chunk_start = 0usize;
        while chunk_start < scan_limit {
            let chunk_end = (chunk_start + CHUNK_SLOTS).min(scan_limit);

            // Fast check: skip 64-slot words where every slot is already marked
            // invalid, and determine whether any slot in this chunk requires a
            // guest memory read.
            let mut needs_read = false;
            let mut has_any_valid = false;
            let mut idx = chunk_start;
            while idx < chunk_end {
                if (idx & 63) == 0 && idx + 64 <= chunk_end {
                    let word = idx >> 6;
                    if self.invalid_map[word] == u64::MAX {
                        idx += 64;
                        continue;
                    }
                }
                if let Some(tex) = &self.pool.items()[idx] {
                    if tex.is_disposed() {
                        self.pool.items_mut()[idx] = None;
                        needs_read = true;
                    } else {
                        has_any_valid = true;
                    }
                } else if !self.is_invalid_slot(idx) {
                    needs_read = true;
                }
                idx += 1;
            }

            if !needs_read {
                if has_any_valid {
                    let items = self.pool.items();
                    for (slot, item) in items[chunk_start..chunk_end].iter().enumerate() {
                        if let Some(tex) = item {
                            tex.mark_direct_bindless();
                            self.direct_populated
                                .push(((chunk_start + slot) as i32, Arc::clone(tex)));
                        }
                    }
                }
                chunk_start = chunk_end;
                continue;
            }

            // Bulk-read the chunk's guest descriptors in a single call.
            let byte_len = (chunk_end - chunk_start) * DESC_BYTES;
            if chunk_buf.len() < byte_len {
                chunk_buf.resize(byte_len, 0);
            }
            let chunk_addr = pool_base + (chunk_start as u64) * DESCRIPTOR_SIZE;
            self.pool
                .physical_memory()
                .read_bytes(chunk_addr, &mut chunk_buf[..byte_len]);

            for slot in chunk_start..chunk_end {
                if let Some(tex) = &self.pool.items()[slot] {
                    if !tex.is_disposed() {
                        tex.mark_direct_bindless();
                        self.direct_populated.push((slot as i32, Arc::clone(tex)));
                        continue;
                    }
                    self.pool.items_mut()[slot] = None;
                }
                if self.is_invalid_slot(slot) {
                    continue;
                }
                let off = (slot - chunk_start) * DESC_BYTES;
                let desc = Self::decode_descriptor_bytes(&chunk_buf[off..off + DESC_BYTES]);
                if let Some(tex) =
                    self.resolve_slot_from_descriptor(slot, desc, memory_manager, cache)
                {
                    tex.mark_direct_bindless();
                    self.direct_populated.push((slot as i32, tex));
                }
            }

            chunk_start = chunk_end;
        }

        self.direct_chunk_buf = chunk_buf;
        self.direct_populated_seq = cur_seq;
        self.direct_populated_limit = scan_limit;
        self.direct_populated_inv_gen = super::texture::global_texture_invalidate_gen();
        self.direct_dirty_slots.clear();
        self.direct_dirty_overflow = false;
        self.direct_deltas.clear();
        self.direct_delta_base_seq = cur_seq;
        &self.direct_populated
    }

    /// Owned-`Vec` wrapper around [`Self::scan_populated_direct_ref`] returning
    /// populated `(slot_idx, texture)` pairs in `[0, count)`.
    pub fn scan_populated_direct(
        &mut self,
        count: i32,
        memory_manager: &MemoryManager,
        cache: &mut TextureCache<R>,
    ) -> Vec<(i32, Arc<Texture<R>>)> {
        let limit = count.max(0);
        self.scan_populated_direct_ref(count, memory_manager, cache)
            .iter()
            .take_while(|(slot_idx, _)| *slot_idx < limit)
            .cloned()
            .collect()
    }

    /// Check if the pool was modified, returning the last sequence number
    /// where a modification was detected (a number that increments each time
    /// a modification is detected). Synchronizes with guest memory on first
    /// access per frame. Mirrors C# `TexturePool.CheckModified`.
    pub fn check_modified(&mut self, cache: &mut TextureCache<R>) -> i32 {
        self.sync_if_needed(cache);
        self.pool.modified_sequence_number()
    }

    /// Invalidate cached textures whose guest descriptor changed (called by
    /// `synchronize_memory_checked` for each dirtied sub-range). Bulk-reads
    /// guest descriptors in 4 KiB chunks (up to 128 descriptors per read) and
    /// returns `true` only when at least one slot actually changed.
    fn invalidate_range_impl(
        pool: &mut Pool<R, Arc<Texture<R>>, TextureDescriptor>,
        invalid_map: &mut [u64],
        address: u64,
        size: u64,
        removed: &mut Vec<(i32, Arc<Texture<R>>)>,
        touched: &mut Vec<usize>,
        touched_overflow: &std::cell::Cell<bool>,
    ) -> bool {
        const CHUNK_BYTES: usize = 4096;
        const DESC_BYTES: usize = DESCRIPTOR_SIZE as usize;

        let pool_address = pool.address();
        let end_address = address + size;
        let mut addr = address;
        let mut chunk_buf = [0u8; CHUNK_BYTES];
        let mut any_changed = false;

        while addr < end_address {
            let rem = (end_address - addr) as usize;
            let raw_len = rem.min(CHUNK_BYTES);
            let slot_count = raw_len / DESC_BYTES;
            if slot_count == 0 {
                break;
            }
            let byte_len = slot_count * DESC_BYTES;
            pool.physical_memory()
                .read_bytes(addr, &mut chunk_buf[..byte_len]);

            let base_id = ((addr - pool_address) / DESCRIPTOR_SIZE) as usize;
            for i in 0..slot_count {
                let id = base_id + i;
                let off = i * DESC_BYTES;
                let descriptor = Self::decode_descriptor_bytes(&chunk_buf[off..off + DESC_BYTES]);
                let mut slot_changed = false;

                if pool.items().get(id).is_some_and(Option::is_some) {
                    if descriptor != pool.descriptor_cache()[id] {
                        // The descriptor changed: drop the stale texture so the next
                        // `get` recreates it and release the pool's reference.
                        if let Some(old) = pool.items_mut()[id].take() {
                            removed.push((id as i32, old));
                        }
                        slot_changed = true;
                    }
                } else {
                    // Slot was empty or invalid. Only mark it changed (and clear its
                    // `invalid_map` bit) if guest memory actually contains a non-zero
                    // texture address that differs from the cached invalid descriptor;
                    // otherwise touching 1 slot on a 4 KiB page with 120 empty/garbage
                    // slots would re-dirty all of them and overflow delta tracking.
                    let word = id >> 6;
                    let was_invalid =
                        word < invalid_map.len() && ((invalid_map[word] >> (id & 63)) & 1) != 0;
                    if descriptor.unpack_address() != 0
                        && (!was_invalid || descriptor != pool.descriptor_cache()[id])
                    {
                        slot_changed = true;
                        Self::clear_invalid_slot(invalid_map, id);
                    }
                }

                if slot_changed {
                    any_changed = true;
                    if !touched_overflow.get() {
                        if touched.len() >= 2048 {
                            touched_overflow.set(true);
                            touched.clear();
                        } else {
                            touched.push(id);
                        }
                    }
                }

                if pool.items().get(id).is_some_and(Option::is_some) {
                    Self::clear_invalid_slot(invalid_map, id);
                }
            }
            addr += byte_len as u64;
        }
        any_changed
    }

    /// Release all pooled texture references.
    pub fn dispose(&mut self) {
        let pool_addr = self.pool.address();
        self.direct_populated.clear();
        self.direct_populated_seq = i32::MIN;
        self.direct_populated_limit = 0;
        self.direct_dirty_slots.clear();
        self.direct_dirty_overflow = true;
        self.direct_deltas.clear();
        self.direct_delta_base_seq = i32::MAX;
        self.pool.dispose(&|texture: &mut Arc<Texture<R>>| {
            texture.clear_pool_owners_for(pool_addr);
            if !texture.is_disposed() {
                let _ = texture.decrement_reference_count();
            }
        });
    }
}

impl<R: Renderer + 'static> crate::image::pool_cache::IPool for TexturePool<R> {
    fn address(&self) -> u64 {
        self.pool.address()
    }

    fn cache_timestamp(&self) -> u64 {
        self.cache_timestamp
    }

    fn set_cache_timestamp(&mut self, ts: u64) {
        self.cache_timestamp = ts;
    }

    fn dispose(&mut self) {
        Self::dispose(self);
    }

    fn release_invalidated(&mut self) {
        if self.invalidator.has_pending() {
            // `TextureCache` purges disposed textures it comes across in its index.
            drop(self.drop_invalidated_slots());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{clamp_levels, get_depth_stencil_mode, get_info};
    use crate::image::TextureDescriptor;
    use ryujinx_graphics_gal::{DepthStencilMode, Format, SwizzleComponent, Target};

    /// Descriptor for a 64x32, single-level, non-linear 2D texture. Format word
    /// is 0 (falls back to the default RGBA8 format), MSAA 1x1, no mip offset.
    fn make_descriptor() -> TextureDescriptor {
        TextureDescriptor {
            word0: 0,              // format 0 -> default RGBA8; swizzles = Zero
            word1: 0,              // address low
            word2: 0,              // address high; descriptor type = Buffer (not Linear)
            word3: 0,              // levels = 1, gob blocks = 1, stride 0
            word4: 63 | (1 << 23), // width-1 = 63 (=> 64); target bits = 1 (Texture2D)
            word5: 31,             // height-1 = 31 (=> 32); depth-1 = 0 (=> 1)
            word6: 0,
            word7: 0, // base level 0, max level 0, MSAA 1x1
        }
    }

    #[test]
    fn get_info_decodes_simple_2d_texture() {
        let (info, layer_size) = get_info(&make_descriptor());

        assert_eq!(info.width, 64);
        assert_eq!(info.height, 32);
        assert_eq!(info.depth_or_layers, 1);
        assert_eq!(info.levels, 1);
        assert_eq!(info.target, Target::Texture2D);
        assert_eq!(info.samples_in_x, 1);
        assert_eq!(info.samples_in_y, 1);
        assert!(!info.is_linear);
        assert_eq!(info.format_info.format, Format::R8G8B8A8Unorm);
        assert_eq!(layer_size, 0, "no base-level mip offset");
    }

    #[test]
    fn get_info_folds_1d_into_2d() {
        let mut d = make_descriptor();
        // Target field (word4 bits 23..27) = 0 => Texture1D.
        d.word4 = 63; // width-1 = 63, target = 0 (Texture1D)
        let (info, _) = get_info(&d);
        assert_eq!(info.target, Target::Texture2D, "1D folds into 2D");
        assert_eq!(info.height, 1, "folded 1D has height 1");
    }

    #[test]
    fn clamp_levels_limits_to_dimension_log2() {
        // 64x32 -> max dimension 64 -> log2(64)+1 = 7 levels.
        assert_eq!(clamp_levels(Target::Texture2D, 64, 32, 1, 16), 7);
        // Requesting fewer than the max keeps the request.
        assert_eq!(clamp_levels(Target::Texture2D, 64, 32, 1, 3), 3);
        // 3D also considers depth.
        assert_eq!(clamp_levels(Target::Texture3D, 8, 8, 64, 16), 7);
    }

    #[test]
    fn texture_pool_construction_and_invalid_id() {
        use crate::gpu_context::tests::make_test_gpu_context;
        use crate::image::texture_cache::TextureCache;
        use crate::memory::MemoryManager;
        use crate::memory::physical_memory::tests::make_test_physical_memory;
        use std::sync::Arc;

        let ctx = Arc::new(make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x10000));
        let mut pool = super::TexturePool::new(Arc::clone(&ctx), Arc::clone(&pm), 0x1000, 3);
        assert_eq!(pool.address(), 0x1000);

        let mut cache = TextureCache::new(ctx, Arc::clone(&pm));
        let mm = MemoryManager::new(Box::new(Arc::clone(&pm)));

        // An out-of-range descriptor id resolves to nothing.
        assert!(pool.get(99, &mm, &mut cache).is_none());
    }

    #[test]
    fn texture_pool_invalid_map_caches_empty_slots_and_clears_on_modification() {
        use crate::gpu_context::tests::make_test_gpu_context;
        use crate::image::texture_cache::TextureCache;
        use crate::memory::MemoryManager;
        use crate::memory::physical_memory::tests::make_test_physical_memory;
        use std::sync::Arc;

        let ctx = Arc::new(make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x40000));
        let mm = MemoryManager::new(Box::new(Arc::clone(&pm)));
        let va_base: u64 = 0x0010_0000;
        mm.map(0x0, va_base, 0x40000, crate::memory::PteKind::Pitch);

        // Pool of 256 descriptors (8 KiB = two 4 KiB pages) at physical offset 0x1000.
        let mut pool = super::TexturePool::new(Arc::clone(&ctx), Arc::clone(&pm), 0x1000, 255);
        let mut cache = TextureCache::new(Arc::clone(&ctx), Arc::clone(&pm));

        // Initial sync + bulk scan over all-zero descriptors yields nothing and marks every slot invalid.
        ctx.advance_sequence();
        let initial = pool.scan_populated_direct(256, &mm, &mut cache);
        assert!(initial.is_empty());
        assert!(pool.is_invalid_slot(0));
        assert!(pool.is_invalid_slot(130));
        assert!(pool.is_invalid_slot(255));

        // Write a valid 2D R8G8B8A8_UNORM descriptor at slot 130 (second 4 KiB page) via tracked write.
        let tex_va = va_base + 0x10000;
        let tex_desc: [u32; 8] = [
            0x08 | (2 << 7) | (2 << 10) | (2 << 13) | (2 << 16),
            tex_va as u32,
            ((tex_va >> 32) as u32) & 0xFFFF,
            0,
            63 | (1 << 23),
            31,
            0,
            0,
        ];
        let mut bytes = [0u8; 32];
        for (i, w) in tex_desc.iter().enumerate() {
            bytes[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        pm.write(0x1000 + 130 * 0x20, &bytes);
        ctx.advance_sequence();

        let populated = pool.scan_populated_direct(256, &mm, &mut cache);
        assert_eq!(populated.len(), 1);
        assert_eq!(populated[0].0, 130);
        assert!(!pool.is_invalid_slot(130));
        // Unmodified first 4 KiB page (slot 0) remains cached as invalid.
        assert!(pool.is_invalid_slot(0));
    }

    #[test]
    fn sparse_texture_with_unmapped_head_resolves_and_updates_on_remap() {
        use crate::gpu_context::tests::make_test_gpu_context;
        use crate::image::texture_cache::TextureCache;
        use crate::memory::MemoryManager;
        use crate::memory::physical_memory::tests::make_test_physical_memory;
        use ryujinx_memory::range::AddressRange as _;
        use std::sync::Arc;

        let ctx = Arc::new(make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x80000));
        let mm = MemoryManager::new(Box::new(Arc::clone(&pm)));

        // Reserve a sparse 3D BC1 texture (64x64x16 -> 32 KiB = 8 pages) at GPU VA 0x2000_0000
        // with page 0..3 UNMAPPED and only pages 4..8 mapped (mirroring Metroid Prime's
        // sparse 3D irradiance volumes where the outer corner pages are unmapped).
        let sparse_va: u64 = 0x2000_0000;
        // Write a TIC descriptor at pool slot 5:
        // word0: R8G8B8A8 format (raw format 0x08 -> valid format in format_table? Use 0x24 = BC1 or 0x08 = R8G8B8A8).
        // Let's use raw format 0x08 (R8G8B8A8_UNORM: 4 BPP, 32x32x4 = 16 KiB = 4 pages, gob_y=1, gob_z=1).
        let tex_desc: [u32; 8] = [
            0x08 | (2 << 7) | (2 << 10) | (2 << 13) | (2 << 16), // format=0x08 (R8G8B8A8), UNORM components
            sparse_va as u32,
            ((sparse_va >> 32) as u32) & 0xFFFF,
            0,              // block-linear, levels=1, gob_y=1, gob_z=1
            31 | (2 << 23), // width-1=31 (32), target=2 (Texture3D)
            31 | (3 << 16), // height-1=31 (32), depth-1=3 (4) -> 16 KiB
            0,
            0,
        ];
        let mut bytes = [0u8; 32];
        for (i, w) in tex_desc.iter().enumerate() {
            bytes[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        pm.write(0x1000 + 5 * 0x20, &bytes);

        let mut pool = super::TexturePool::new(Arc::clone(&ctx), Arc::clone(&pm), 0x1000, 15);
        let mut cache = TextureCache::new(Arc::clone(&ctx), Arc::clone(&pm));

        // Phase 1: completely unmapped -> returns None, tracked as unmapped sparse slot.
        assert!(pool.get(5, &mm, &mut cache).is_none());

        // Phase 2: map only the second half (offset +0x2000, leaving page 0 unmapped!).
        mm.map(
            0x20000,
            sparse_va + 0x2000,
            0x2000,
            crate::memory::PteKind::Pitch,
        );
        let tex1 = pool
            .get(5, &mm, &mut cache)
            .expect("sparse texture with unmapped head must resolve via translate_first_mapped");
        assert!(
            tex1.range().count() >= 2,
            "sparse range should preserve leading unmapped hole + mapped tail"
        );
        assert_eq!(
            tex1.range().get_sub_range(0).address(),
            crate::memory::PTE_UNMAPPED
        );

        // Phase 3: stream in the leading pages (0x0..0x2000) via Remap without touching the pool descriptor!
        let seq_before = pool.check_modified(&mut cache);
        mm.map(0x10000, sparse_va, 0x2000, crate::memory::PteKind::Pitch);
        pool.sync_remaps(&mm, &mut cache);
        assert!(
            pool.check_modified(&mut cache) > seq_before,
            "remapping a partially mapped sparse texture must bump pool modified sequence"
        );
        let tex2 = pool
            .get(5, &mm, &mut cache)
            .expect("remapped sparse texture must re-resolve with updated pages");
        assert_ne!(
            tex2.range().get_sub_range(0).address(),
            crate::memory::PTE_UNMAPPED,
            "newly mapped leading pages must be reflected in the refreshed texture range"
        );
    }

    #[test]
    fn remap_check_keeps_textures_whose_pages_did_not_move() {
        use crate::gpu_context::tests::make_test_gpu_context;
        use crate::image::texture_cache::TextureCache;
        use crate::memory::physical_memory::tests::make_test_physical_memory;
        use crate::memory::{MemoryManager, PteKind};
        use ryujinx_memory::range::MultiRange;
        use std::sync::Arc;

        let ctx = Arc::new(make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x80000));
        let mm = MemoryManager::new(Box::new(Arc::clone(&pm)));

        // The texture is mapped at `tex_va`; `alias_va` maps the same pages.
        let tex_va: u64 = 0x2000_0000;
        let alias_va: u64 = 0x3000_0000;
        mm.map(0x10000, tex_va, 0x2000, PteKind::Pitch);
        mm.map(0x10000, alias_va, 0x2000, PteKind::Pitch);

        // 32x32 RGBA8 block-linear 2D texture in slot 1.
        let words: [u32; 8] = [
            0x08 | (2 << 7) | (2 << 10) | (2 << 13) | (2 << 16),
            tex_va as u32,
            ((tex_va >> 32) as u32) & 0xFFFF,
            0,
            31 | (1 << 23),
            31,
            0,
            0,
        ];
        let mut bytes = [0u8; 32];
        for (i, w) in words.iter().enumerate() {
            bytes[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        pm.write(0x1000 + 0x20, &bytes);

        let mut pool = super::TexturePool::new(Arc::clone(&ctx), Arc::clone(&pm), 0x1000, 15);
        let mut cache = TextureCache::new(Arc::clone(&ctx), Arc::clone(&pm));
        let tex = pool.get(1, &mm, &mut cache).expect("slot 1 resolved");
        let seq = pool.check_modified(&mut cache);

        // Remapping only the alias reports the texture (same physical pages) but
        // leaves its own mapping alone.
        let affected = cache.memory_unmapped_handler(&MultiRange::single(0x10000, 0x2000));
        assert_eq!(affected.len(), 1);
        mm.map(0x20000, alias_va, 0x2000, PteKind::Pitch);
        for t in affected {
            t.update_pool_mappings();
        }
        assert!(
            !pool.is_slot_unchanged_synced(1, &tex, &mut cache),
            "an unchecked remap must not be reported as unchanged"
        );
        let kept = pool.get(1, &mm, &mut cache).expect("slot 1 still resolved");
        assert!(Arc::ptr_eq(&tex, &kept), "texture must survive the remap");
        assert!(!tex.is_disposed());
        assert!(!tex.changed_mapping(), "mapping confirmed");
        assert!(tex.is_va_mapping_unchanged(&mm));
        assert_eq!(
            pool.check_modified(&mut cache),
            seq,
            "an unaffected slot must not invalidate bindings"
        );

        // Once confirmed, unrelated remaps no longer report it.
        assert!(
            cache
                .memory_unmapped_handler(&MultiRange::single(0x40000, 0x1000))
                .is_empty()
        );

        // Moving the texture's own pages still replaces it.
        let affected = cache.memory_unmapped_handler(&MultiRange::single(0x10000, 0x2000));
        mm.map(0x30000, tex_va, 0x2000, PteKind::Pitch);
        for t in affected {
            t.update_pool_mappings();
        }
        let moved = pool.get(1, &mm, &mut cache).expect("slot 1 re-resolved");
        assert!(!Arc::ptr_eq(&tex, &moved));
        assert!(tex.is_disposed());
        assert_eq!(moved.range().base_address(), 0x30000);
    }

    #[test]
    fn depth_stencil_mode_from_swizzle() {
        use SwizzleComponent::{Green, One, Red};
        // All-red on a 24-bit depth format reads the stencil aspect.
        assert_eq!(
            get_depth_stencil_mode(Format::D24UnormS8Uint, [Red, Red, Red, One]),
            DepthStencilMode::Stencil
        );
        // Green selects the opposite aspect on a 24-bit depth format.
        assert_eq!(
            get_depth_stencil_mode(Format::D24UnormS8Uint, [Green, Green, Green, One]),
            DepthStencilMode::Depth
        );
        // No red/green channel at all defaults to depth.
        assert_eq!(
            get_depth_stencil_mode(Format::D32Float, [One, One, One, One]),
            DepthStencilMode::Depth
        );
    }

    #[test]
    fn disposed_direct_slot_bumps_modified_sequence_and_emits_delta() {
        use std::sync::Arc;

        use crate::engine::test_utils::MockRenderer;
        use crate::gpu_context::GpuContext;
        use crate::graphics_config::GraphicsConfig;
        use crate::image::texture_cache::TextureCache;
        use crate::memory::MemoryManager;
        use crate::memory::physical_memory::tests::make_test_physical_memory;
        use ryujinx_common::configuration::DirtyHacks;

        let ctx = Arc::new(GpuContext::new(
            MockRenderer,
            GraphicsConfig::default(),
            DirtyHacks::default(),
        ));
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x80000));
        let mm = MemoryManager::new(Box::new(Arc::clone(&pm)));

        let tex_va: u64 = 0x2000_0000;
        mm.map(0x10000, tex_va, 0x10000, crate::memory::PteKind::Pitch);
        // Valid 2D RGBA8 block-linear descriptor in slot 2.
        let desc_words: [u32; 8] = [
            0x08 | (2 << 7) | (2 << 10) | (2 << 13) | (2 << 16),
            tex_va as u32,
            (((tex_va >> 32) as u32) & 0xFFFF) | (3 << 21),
            0,
            7 | (1 << 23),
            7,
            0,
            0,
        ];
        let mut bytes = [0u8; 32];
        for (i, w) in desc_words.iter().enumerate() {
            bytes[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        pm.write(0x1000 + 2 * 0x20, &bytes);

        let mut pool = super::TexturePool::new(Arc::clone(&ctx), Arc::clone(&pm), 0x1000, 15);
        let mut cache = TextureCache::new(Arc::clone(&ctx), Arc::clone(&pm));

        let initial = pool.scan_populated_direct_ref(16, &mm, &mut cache);
        assert_eq!(initial.len(), 1);
        let orig_tex = Arc::clone(&initial[0].1);
        let seq_before = pool.check_modified(&mut cache);

        // Simulate out-of-band VRAM eviction disposing `orig_tex` without any
        // guest write to the descriptor pool.
        orig_tex.dispose_for_shutdown();
        cache.remove_texture_from_cache(&orig_tex);

        let refreshed = pool.scan_populated_direct_ref(16, &mm, &mut cache);
        assert_eq!(refreshed.len(), 1);
        assert!(!Arc::ptr_eq(&orig_tex, &refreshed[0].1));
        let seq_after = pool.check_modified(&mut cache);
        assert!(
            seq_after > seq_before,
            "disposing a cached direct-bindless texture must bump modified_sequence_number"
        );
        let deltas = pool
            .direct_delta_since(seq_before)
            .expect("delta log must remain available after disposed-slot patch");
        assert!(
            deltas
                .iter()
                .any(|&(d_seq, slot_idx, _)| d_seq > seq_before && slot_idx == 2),
            "secondary bindless arrays must observe d_seq > prev_seq for evicted slot 2"
        );
    }
}
