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

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Arc, OnceLock, Weak};

fn tp_diag_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RYUJINX_DIAG_STATS").is_some())
}

static TP_GET_SYNC_CNT: AtomicU64 = AtomicU64::new(0);
static TP_GET_SYNC_NS: AtomicU64 = AtomicU64::new(0);
static TP_GET_HIT_CNT: AtomicU64 = AtomicU64::new(0);
static TP_GET_RECENT_CNT: AtomicU64 = AtomicU64::new(0);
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
static TP_SYNC_NONVOL_CNT: AtomicU64 = AtomicU64::new(0);
static TP_SYNC_NONVOL_NS: AtomicU64 = AtomicU64::new(0);
static TP_SYNC_VOL_GC_CNT: AtomicU64 = AtomicU64::new(0);
static TP_SYNC_VOL_GC_NS: AtomicU64 = AtomicU64::new(0);
static TP_SYNC_VOL_DIR_CNT: AtomicU64 = AtomicU64::new(0);
static TP_SYNC_VOL_DIR_NS: AtomicU64 = AtomicU64::new(0);
static TP_SYNC_LAZY_VOL_CNT: AtomicU64 = AtomicU64::new(0);
static TP_SYNC_LAZY_VOL_NS: AtomicU64 = AtomicU64::new(0);
static TP_SCAN_PATCH_READ_NS: AtomicU64 = AtomicU64::new(0);
static TP_SCAN_RESOLVE_FAST_NS: AtomicU64 = AtomicU64::new(0);
static TP_SCAN_RESOLVE_CREATE_NS: AtomicU64 = AtomicU64::new(0);
static TP_SCAN_DEFERRED_CNT: AtomicU64 = AtomicU64::new(0);
static TP_SCAN_DIRTY_CNT: AtomicU64 = AtomicU64::new(0);
/// 1-in-64 sampling mask for [`TP_SYNC_LAZY_VOL_NS`] timers so diagnostic runs
/// avoid millions of `Instant::now()` syscalls in `validate_volatile_slot_cold`.
const TP_LAZY_VOL_DIAG_SAMPLE_MASK: u32 = 63;
const TP_LAZY_VOL_DIAG_SAMPLE_SCALE: u64 = 64;

/// Take and reset direct-scan sub-breakdown diagnostic counters for
/// `CTEX_TEX_ARR_SCAN_DIRECT_NS`:
/// `(scan_patch_read_ns, scan_resolve_fast_ns, scan_resolve_create_ns, scan_deferred_cnt, scan_dirty_cnt)`.
pub(crate) fn take_direct_scan_stats() -> (u64, u64, u64, u64, u64) {
    (
        TP_SCAN_PATCH_READ_NS.swap(0, AtomicOrdering::Relaxed),
        TP_SCAN_RESOLVE_FAST_NS.swap(0, AtomicOrdering::Relaxed),
        TP_SCAN_RESOLVE_CREATE_NS.swap(0, AtomicOrdering::Relaxed),
        TP_SCAN_DEFERRED_CNT.swap(0, AtomicOrdering::Relaxed),
        TP_SCAN_DIRTY_CNT.swap(0, AtomicOrdering::Relaxed),
    )
}

/// Take and reset `(count, ns)` diagnostic counters for `[diag-psync]`:
/// `[nonvol, vol_gc, vol_dir, lazy_vol]`.
pub(crate) fn take_psync_stats() -> [(u64, u64); 4] {
    [
        (
            TP_SYNC_NONVOL_CNT.swap(0, AtomicOrdering::Relaxed),
            TP_SYNC_NONVOL_NS.swap(0, AtomicOrdering::Relaxed),
        ),
        (
            TP_SYNC_VOL_GC_CNT.swap(0, AtomicOrdering::Relaxed),
            TP_SYNC_VOL_GC_NS.swap(0, AtomicOrdering::Relaxed),
        ),
        (
            TP_SYNC_VOL_DIR_CNT.swap(0, AtomicOrdering::Relaxed),
            TP_SYNC_VOL_DIR_NS.swap(0, AtomicOrdering::Relaxed),
        ),
        (
            TP_SYNC_LAZY_VOL_CNT.swap(0, AtomicOrdering::Relaxed),
            TP_SYNC_LAZY_VOL_NS.swap(0, AtomicOrdering::Relaxed),
        ),
    ]
}

/// Emit `TexturePool::get` diagnostic breakdown when `RYUJINX_DIAG_STATS=1`.
pub(crate) fn dump_tp_diag() {
    if !tp_diag_enabled() {
        return;
    }
    let sc = TP_GET_SYNC_CNT.swap(0, AtomicOrdering::Relaxed);
    let sn = TP_GET_SYNC_NS.swap(0, AtomicOrdering::Relaxed);
    let hc = TP_GET_HIT_CNT.swap(0, AtomicOrdering::Relaxed);
    let rc = TP_GET_RECENT_CNT.swap(0, AtomicOrdering::Relaxed);
    let fc = TP_GET_FAST_CNT.swap(0, AtomicOrdering::Relaxed);
    let fn_ = TP_GET_FAST_NS.swap(0, AtomicOrdering::Relaxed);
    let lc = TP_GET_SLOW_CNT.swap(0, AtomicOrdering::Relaxed);
    let ln = TP_GET_SLOW_NS.swap(0, AtomicOrdering::Relaxed);
    let spc = TP_GET_SPARSE_CNT.swap(0, AtomicOrdering::Relaxed);
    let spn = TP_GET_SPARSE_NS.swap(0, AtomicOrdering::Relaxed);
    let uc = TP_GET_UNMAP_CNT.swap(0, AtomicOrdering::Relaxed);
    let un = TP_GET_UNMAP_NS.swap(0, AtomicOrdering::Relaxed);
    if sc + hc + rc + fc + lc + spc + uc > 0 {
        eprintln!(
            "[diag-tp] hit={hc} sync={sc}({:.1}ms) recent={rc} fast={fc}({:.1}ms) slow={lc}({:.1}ms) sparse={spc}({:.1}ms) unmap={uc}({:.1}ms)",
            sn as f64 / 1e6,
            fn_ as f64 / 1e6,
            ln as f64 / 1e6,
            spn as f64 / 1e6,
            un as f64 / 1e6,
        );
        let [matched, view, copy, new] = crate::image::texture_cache::take_sampler_resolve_stats();
        let evicted = crate::image::texture_cache::take_eviction_stats()
            .map(|(count, bytes)| format!("{count}({}MiB)", bytes / (1024 * 1024)));
        let [scan, read_back, dropped] = crate::image::texture_cache::take_eviction_times()
            .map(|(count, ns)| format!("{count}({:.1}ms)", ns as f64 / 1e6));
        let read_back_mib = crate::image::texture_cache::take_read_back_bytes() / (1024 * 1024);
        let (astc_hits, astc_misses, astc_bytes, astc_budget) =
            crate::image::host_data_cache::take_stats();
        let [astc_hit_ms, astc_miss_ms] =
            crate::image::host_data_cache::take_times().map(|ns| ns as f64 / 1e6);
        eprintln!(
            "[diag-tp-why] resolve[match={matched} view={view} copy={copy} new={new}] | drop[desc={} forced={}] | evict[headroom={} severe={} spill={} sampler_budget={} reclaim={} | scan={scan} read_back={read_back}/{read_back_mib}MiB drop={dropped} reloaded={}] | remap[kept={} dropped={}] | astc_cache[hit={astc_hits}({astc_hit_ms:.1}ms) miss={astc_misses}({astc_miss_ms:.1}ms) {}/{}MiB]",
            TP_DROP_DESCRIPTOR_CNT.swap(0, AtomicOrdering::Relaxed),
            TP_DROP_FORCED_CNT.swap(0, AtomicOrdering::Relaxed),
            evicted[0],
            evicted[1],
            evicted[2],
            evicted[3],
            evicted[4],
            crate::image::texture_cache::take_eviction_reloads(),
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
use crate::image::pool::{DESCRIPTOR_SIZE, PRECISE_VOLATILE_RANGE_CAP, Pool, SlotDeltas};
use crate::image::texture::{Texture, TexturePoolInvalidator};
use crate::image::texture_cache::TextureCache;
use crate::image::{
    FormatInfo, ITextureDescriptor, TextureComponentConverter, TextureDescriptor,
    TextureDescriptorType, TextureInfo, TextureMsaaMode, TextureMsaaModeConverter,
    TextureSearchFlags, TextureTarget, TextureTargetConverter,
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

/// Number of sets in [`RecentDescriptors`] (4 ways per set = 16384 entries).
const RECENT_DESCRIPTORS_SETS: usize = 4096;

/// Associativity of [`RecentDescriptors`].
const RECENT_DESCRIPTORS_WAYS: usize = 4;

/// Total number of slots in [`RecentDescriptors`].
#[cfg_attr(not(test), allow(dead_code))]
const RECENT_DESCRIPTORS_LEN: usize = RECENT_DESCRIPTORS_SETS * RECENT_DESCRIPTORS_WAYS;

/// Compact per-slot hot metadata for [`TexturePool::get_presynced_entry`].
///
/// 16 bytes per slot (4 slots per 64-byte cache line), indexed in parallel with
/// `pool.items()`. Reset whenever a slot is installed, cleared, invalidated, or
/// remapped so stale sync/touch generations never carry across textures.
#[derive(Clone, Copy)]
struct PoolSlotHotMeta {
    /// `global_texture_dirty_gen()` at which this slot's texture was last
    /// confirmed clean (`sync_flags == 0`, with no pending deferred copies).
    /// `0` means unverified / needs sync (`GLOBAL_TEXTURE_DIRTY_GEN` starts at `1`).
    clean_dirty_gen: u64,
    /// Low 32 bits of the presented frame number at which this slot's texture
    /// was last stamped via [`Texture::touch_used_frame`].
    last_touch_frame: u32,
    /// GPU sequence number at which this slot's texture was last stamped via
    /// [`Texture::touch_used_seq`].
    last_touch_seq: i32,
}

impl PoolSlotHotMeta {
    const RESET: Self = Self {
        clean_dirty_gen: 0,
        last_touch_frame: u32::MAX,
        last_touch_seq: i32::MIN,
    };
}

/// Presynced lookup result returned by [`TexturePool::get_presynced_entry`].
pub struct PresyncedEntry<'a, R: Renderer> {
    /// Resolved live texture stored in the requested pool slot.
    pub texture: &'a Arc<Texture<R>>,
    /// Cached raw descriptor for the slot (borrowed lazily without copying
    /// until the caller dereferences it).
    pub descriptor: &'a TextureDescriptor,
    /// Whether the caller must run [`Texture::synchronize_memory`] because
    /// this slot has not yet been confirmed clean at `cur_dirty_gen` (or still
    /// had deferred copies pending).
    pub needs_sync: bool,
    /// `true` when this call resolved an empty/disposed slot through
    /// [`TextureCache`] (which may have bumped global invalidation/dirty
    /// generations), `false` on a direct pool slot hit.
    pub resolved_cold: bool,
    /// Per-slot version stamp at the time of resolution (used by L2 caches
    /// to validate slot stability in O(1)).
    pub slot_version: u32,
    /// Snapshot of [`TexturePool::has_volatile_pages`] after resolving this slot.
    pub pool_has_volatile: bool,
    /// Snapshot of [`TexturePool::volatile_promote_gen`] after resolving this slot.
    pub pool_vol_promote_gen: u64,
    /// Whether this slot (`id >> 7`) lies on a volatile 4 KiB pool page.
    pub slot_on_volatile_page: bool,
    clean_dirty_gen: &'a mut u64,
    slot_bloom: &'a SlotBloomRing,
}

impl<R: Renderer> PresyncedEntry<'_, R> {
    /// Record that `texture.synchronize_memory()` completed with no remaining
    /// pending deferred copies at `dirty_gen`.
    #[inline]
    pub fn mark_clean(&mut self, dirty_gen: u64) {
        *self.clean_dirty_gen = dirty_gen;
    }

    /// Computes the 64-bit slot-bucket bloom mask for pool mutations between
    /// `old_seq` and `cur_seq` without needing a separate borrow of `TexturePool`.
    #[inline]
    #[must_use]
    pub fn slot_bucket_bloom_since(&self, old_seq: i32, cur_seq: i32) -> Option<u64> {
        self.slot_bloom.bloom_since(old_seq, cur_seq)
    }
}

/// The contents of `descriptor` as 64-bit words, which are quick to compare.
#[inline]
pub(crate) const fn descriptor_words(descriptor: &TextureDescriptor) -> [u64; 4] {
    let d = descriptor;
    [
        d.word0 as u64 | ((d.word1 as u64) << 32),
        d.word2 as u64 | ((d.word3 as u64) << 32),
        d.word4 as u64 | ((d.word5 as u64) << 32),
        d.word6 as u64 | ((d.word7 as u64) << 32),
    ]
}

/// The descriptor that has the contents `words`, see [`descriptor_words`].
#[inline]
pub(crate) const fn descriptor_from_words(words: &[u64; 4]) -> TextureDescriptor {
    let [w01, w23, w45, w67] = *words;
    TextureDescriptor {
        word0: w01 as u32,
        word1: (w01 >> 32) as u32,
        word2: w23 as u32,
        word3: (w23 >> 32) as u32,
        word4: w45 as u32,
        word5: (w45 >> 32) as u32,
        word6: w67 as u32,
        word7: (w67 >> 32) as u32,
    }
}

/// Hash of [`descriptor_words`] for caches that find textures by their descriptor.
#[inline]
pub(crate) const fn hash_descriptor_words(words: &[u64; 4]) -> u32 {
    let [w01, w23, w45, w67] = *words;
    let mut hash = w01.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    hash ^= w23.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    hash ^= w45.wrapping_mul(0x94D0_49BB_1331_11EB);
    hash ^= w67.wrapping_mul(0xD6E8_FEB8_6659_FD93);
    hash ^= hash >> 32;
    hash = hash.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (hash >> 32) as u32
}

/// [`descriptor_words`] of a descriptor as it is in guest memory.
#[inline]
fn descriptor_words_from_bytes(bytes: &[u8]) -> [u64; 4] {
    let mut out = [0u64; 4];
    for (dst, chunk) in out.iter_mut().zip(bytes.chunks_exact(8)) {
        *dst = u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
    }
    out
}

/// Single-bit position for host [`Target`] inside
/// [`TexturePool::direct_wanted_targets_mask`].
#[inline]
pub(crate) const fn direct_target_bit(target: Target) -> u16 {
    match target {
        Target::Texture1D => 1 << 0,
        Target::Texture2D => 1 << 1,
        Target::Texture3D => 1 << 2,
        Target::Texture1DArray => 1 << 3,
        Target::Texture2DArray => 1 << 4,
        Target::Texture2DMultisample => 1 << 5,
        Target::Texture2DMultisampleArray => 1 << 6,
        Target::Cubemap => 1 << 7,
        Target::CubemapArray => 1 << 8,
        Target::TextureBuffer => 1 << 9,
    }
}

/// Exact bitmask of host [`Target`]s accepted by a direct-from-pool bindless
/// array declared for `array_target` (mirrors `direct_array_accepts_texture`).
#[inline]
pub(crate) const fn direct_wanted_mask_for_array(array_target: Target) -> u16 {
    match array_target {
        Target::TextureBuffer => direct_target_bit(Target::TextureBuffer),
        Target::Texture1D | Target::Texture1DArray => {
            direct_target_bit(Target::Texture1D) | direct_target_bit(Target::Texture1DArray)
        }
        Target::Texture2D | Target::Texture2DArray => {
            direct_target_bit(Target::Texture2D)
                | direct_target_bit(Target::Texture2DArray)
                | direct_target_bit(Target::Cubemap)
                | direct_target_bit(Target::CubemapArray)
        }
        Target::Cubemap | Target::CubemapArray => {
            direct_target_bit(Target::Texture2DArray)
                | direct_target_bit(Target::Cubemap)
                | direct_target_bit(Target::CubemapArray)
        }
        Target::Texture2DMultisample | Target::Texture2DMultisampleArray => {
            direct_target_bit(Target::Texture2DMultisample)
                | direct_target_bit(Target::Texture2DMultisampleArray)
        }
        Target::Texture3D => direct_target_bit(Target::Texture3D),
    }
}

/// Number of disjoint direct-bindless target groups partitioning
/// [`TexturePool::direct_deferred_slots`]:
/// `0: 2D/2DArray/Cube/CubeArray`, `1: 3D`, `2: TextureBuffer`,
/// `3: 1D/1DArray`, `4: MSAA`.
const DIRECT_DEFERRED_GROUP_COUNT: usize = 5;

const DIRECT_DEFERRED_GROUP_MASKS: [u16; DIRECT_DEFERRED_GROUP_COUNT] = [
    direct_target_bit(Target::Texture2D)
        | direct_target_bit(Target::Texture2DArray)
        | direct_target_bit(Target::Cubemap)
        | direct_target_bit(Target::CubemapArray),
    direct_target_bit(Target::Texture3D),
    direct_target_bit(Target::TextureBuffer),
    direct_target_bit(Target::Texture1D) | direct_target_bit(Target::Texture1DArray),
    direct_target_bit(Target::Texture2DMultisample)
        | direct_target_bit(Target::Texture2DMultisampleArray),
];

/// Maps a single [`direct_target_bit`] to its disjoint deferred-slot group (`0..5`).
#[inline]
const fn direct_target_group(target_bit: u16) -> usize {
    if (target_bit & DIRECT_DEFERRED_GROUP_MASKS[0]) != 0 {
        0
    } else if (target_bit & DIRECT_DEFERRED_GROUP_MASKS[1]) != 0 {
        1
    } else if (target_bit & DIRECT_DEFERRED_GROUP_MASKS[2]) != 0 {
        2
    } else if (target_bit & DIRECT_DEFERRED_GROUP_MASKS[3]) != 0 {
        3
    } else {
        4
    }
}

/// Fast host [`Target`] classification of a raw [`TextureDescriptor`],
/// matching [`get_info_with_ampere`] (including multisample and 1D->2D folding).
#[inline]
fn descriptor_host_target(desc: &TextureDescriptor) -> Target {
    let is_ms = !matches!(desc.unpack_texture_msaa_mode(), TextureMsaaMode::Ms1x1);
    let target = TextureTargetConverter::convert(desc.unpack_texture_target(), is_ms);
    match target {
        Target::Texture1D => Target::Texture2D,
        Target::Texture1DArray => Target::Texture2DArray,
        other => other,
    }
}

/// Necessary validity filter for empty/unpopulated TIC slots before marking
/// them dirty for incremental direct-bindless scans (rejects uninitialized /
/// garbage formats, null/OOB VAs, invalid dimensions, and inverted mip ranges
/// without ever rejecting a valid 1D, TBO, 2D, 3D, Cube, MSAA, or mip-shifted
/// descriptor).
#[inline]
fn descriptor_empty_slot_plausible(desc: &TextureDescriptor, host_target: Target) -> bool {
    let raw_va = desc.unpack_address();
    if raw_va == 0 || raw_va >= (1u64 << 40) {
        return false;
    }
    let fmt = desc.unpack_format();
    if fmt == 0 || format_table::try_get_texture_format(fmt, desc.unpack_srgb()).is_none() {
        return false;
    }
    if host_target == Target::TextureBuffer {
        desc.unpack_buffer_texture_width() > 0
    } else {
        let w = desc.unpack_width();
        let raw_t = desc.unpack_texture_target();
        let h = if matches!(
            raw_t,
            TextureTarget::Texture1D | TextureTarget::Texture1DArray
        ) {
            1
        } else {
            desc.unpack_height()
        };
        let min_lod = desc.unpack_base_level();
        let levels = desc.unpack_levels();
        let max_lod = desc.unpack_max_level_inclusive();
        let eff_levels = if (min_lod != 0 || max_lod + 1 != levels)
            && desc.unpack_texture_descriptor_type() != TextureDescriptorType::Linear
        {
            (max_lod - min_lod) + 1
        } else {
            levels
        };
        w > 0
            && h > 0
            && eff_levels > 0
            && (min_lod != 0 || (w <= 16_384 && h <= 16_384))
            && ((host_target == Target::Texture3D && min_lod != 0) || desc.unpack_depth() <= 2048)
    }
}

/// 64-byte cache-line-aligned 4 KiB volatile descriptor page shadow.
///
/// Holds `512` little-endian `u64` words (`128` × 32-byte TIC descriptors) in
/// a contiguous flat slab so AVX2 256-bit loads/stores never split cache lines.
#[repr(C, align(64))]
struct AlignedShadowPage([u64; 512]);

/// Contiguous flat-slab storage for lazily allocated 4 KiB volatile pool page
/// shadows (`u16::MAX` sentinel in `slots` means no shadow allocated yet).
#[derive(Default)]
struct VolatileShadowSlab {
    /// Maps `full_page_idx -> slab_idx` (`u16::MAX` = unallocated).
    slots: Vec<u16>,
    /// Contiguous 64-byte-aligned 4 KiB shadow pages.
    slab: Vec<AlignedShadowPage>,
    /// Recycled slab indices released by partial/unaligned page clears.
    free: Vec<u16>,
}

impl VolatileShadowSlab {
    const UNALLOCATED: u16 = u16::MAX;

    fn new(full_pages: usize) -> Self {
        Self {
            slots: vec![Self::UNALLOCATED; full_pages],
            slab: Vec::new(),
            free: Vec::new(),
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    fn has_page(&self, full_page_idx: usize) -> bool {
        self.slots
            .get(full_page_idx)
            .is_some_and(|&slot| slot != Self::UNALLOCATED)
    }

    #[inline]
    fn get(&self, full_page_idx: usize) -> Option<&[u64; 512]> {
        let slot = *self.slots.get(full_page_idx)?;
        if slot == Self::UNALLOCATED {
            return None;
        }
        Some(&self.slab[usize::from(slot)].0)
    }

    #[inline]
    fn get_mut(&mut self, full_page_idx: usize) -> Option<&mut [u64; 512]> {
        let slot = *self.slots.get(full_page_idx)?;
        if slot == Self::UNALLOCATED {
            return None;
        }
        Some(&mut self.slab[usize::from(slot)].0)
    }

    fn alloc_page(&mut self, full_page_idx: usize) -> Option<&mut [u64; 512]> {
        let slot_ref = self.slots.get_mut(full_page_idx)?;
        if *slot_ref != Self::UNALLOCATED {
            let idx = usize::from(*slot_ref);
            return Some(&mut self.slab[idx].0);
        }
        let slab_idx = if let Some(reused) = self.free.pop() {
            reused
        } else {
            let next = u16::try_from(self.slab.len()).ok()?;
            if next == Self::UNALLOCATED {
                return None;
            }
            self.slab.push(AlignedShadowPage([0u64; 512]));
            next
        };
        *slot_ref = slab_idx;
        Some(&mut self.slab[usize::from(slab_idx)].0)
    }

    #[inline]
    fn clear_page(&mut self, full_page_idx: usize) {
        if let Some(slot_ref) = self.slots.get_mut(full_page_idx) {
            let prev = *slot_ref;
            if prev != Self::UNALLOCATED {
                *slot_ref = Self::UNALLOCATED;
                self.free.push(prev);
            }
        }
    }

    fn reset(&mut self) {
        self.slots.fill(Self::UNALLOCATED);
        self.slab.clear();
        self.free.clear();
    }
}

/// Host pointer into a 4 KiB committed page of the unprotected guest DRAM
/// backing view owned by `Pool::physical_memory()`.
#[derive(Clone, Copy)]
struct CachedBackingPtr(std::ptr::NonNull<[AtomicU64; 512]>);

// SAFETY: `PhysicalMemory` is `Send + Sync`, its linear DRAM backing view
// outlives the `TexturePool` (via `Pool`'s `Arc<PhysicalMemory>`), and all
// reads through this pointer use relaxed `AtomicU64` loads.
unsafe impl Send for CachedBackingPtr {}
unsafe impl Sync for CachedBackingPtr {}

/// Per-4 KiB-page cache of host backing pointers for a [`TexturePool`],
/// stamped with [`PhysicalMemory::cpu_remap_generation`].
///
/// Caches the host backing slice of each 4 KiB pool page on first access so
/// `vol_dir`/`vol_gc` sweeps and single-slot `lazy_vol` checks avoid repeating
/// `PhysicalMemory::with_backing_slice` and guest page-table translations.
/// Any guest CPU VA -> DRAM remap (`svcMapMemory`/`svcUnmapMemory`) increments
/// `cpu_remap_generation()`, immediately invalidating all cached pointers.
/// Backends returning `cpu_remap_generation() == 0` bypass the cache and fall
/// back directly to live `with_backing_slice`.
#[derive(Default)]
pub(super) struct BackingPageCache {
    ptrs: Vec<Option<CachedBackingPtr>>,
    probed: Vec<u64>,
    cached_cpu_remap_gen: u64,
    pool_word_aligned: bool,
}

impl BackingPageCache {
    pub(super) fn new(full_pages: usize, pool_address: u64) -> Self {
        Self {
            ptrs: vec![None; full_pages],
            probed: vec![0u64; full_pages.div_ceil(64)],
            cached_cpu_remap_gen: 0,
            pool_word_aligned: (pool_address & 7) == 0,
        }
    }

    #[inline]
    pub(super) fn clear(&mut self) {
        self.ptrs.fill(None);
        self.probed.fill(0);
        self.cached_cpu_remap_gen = 0;
    }

    /// Synchronizes this cache against `physical_memory.cpu_remap_generation()`.
    ///
    /// Returns `true` when caching is enabled (`cpu_remap_gen != 0`) and valid
    /// for the current generation; returns `false` when `cpu_remap_gen == 0`
    /// (clearing any previously cached pointers so callers fall back to live
    /// `with_backing_slice`).
    #[inline]
    pub(super) fn sync_generation(&mut self, physical_memory: &PhysicalMemory) -> bool {
        let cur_gen = physical_memory.cpu_remap_generation();
        if cur_gen == 0 {
            if self.cached_cpu_remap_gen != 0 {
                self.clear();
            }
            return false;
        }
        if cur_gen != self.cached_cpu_remap_gen {
            self.ptrs.fill(None);
            self.probed.fill(0);
            self.cached_cpu_remap_gen = cur_gen;
        }
        true
    }

    /// Runs `f` on the 4 KiB host backing slice for `full_page_idx` at
    /// `page_addr` after the caller already called [`Self::sync_generation`]
    /// and captured `cache_enabled`.
    ///
    /// # Safety
    ///
    /// `physical_memory` must be the exact [`PhysicalMemory`] instance owning
    /// this pool's backing view, `cache_enabled` must come from a preceding
    /// [`Self::sync_generation`] call on `physical_memory`, and the caller must
    /// clear this cache on pool disposal.
    #[inline]
    pub(super) unsafe fn with_page_synced<T>(
        &mut self,
        physical_memory: &PhysicalMemory,
        full_page_idx: usize,
        page_addr: u64,
        cache_enabled: bool,
        f: impl FnOnce(&[AtomicU64; 512]) -> T,
    ) -> Option<T> {
        if !self.pool_word_aligned {
            return None;
        }
        if cache_enabled {
            let slot = self.ptrs.get_mut(full_page_idx)?;
            if let Some(CachedBackingPtr(ptr)) = *slot {
                // SAFETY: `ptr` was produced by `physical_memory.with_backing_slice`
                // for this exact 4 KiB committed span at the current
                // `cpu_remap_generation()`; the backing view lives as long as
                // `physical_memory` and holds `512` 8-byte-aligned `AtomicU64` words.
                return Some(f(unsafe { ptr.as_ref() }));
            }
            let word = full_page_idx >> 6;
            let mask = 1u64 << (full_page_idx & 63);
            if (self.probed[word] & mask) != 0 {
                return None;
            }
            self.probed[word] |= mask;
            let resolved = physical_memory
                .with_backing_slice(page_addr, 4096, |words| {
                    <&[AtomicU64; 512]>::try_from(words)
                        .ok()
                        .filter(|arr| (arr.as_ptr() as usize) & 7 == 0)
                        .map(|arr| CachedBackingPtr(std::ptr::NonNull::from(arr)))
                })
                .flatten();
            if let Some(cached) = resolved {
                *slot = Some(cached);
                // SAFETY: `cached.0` was just validated by `with_backing_slice`
                // to point to `512` 8-byte-aligned `AtomicU64` words inside
                // `physical_memory`'s backing view.
                return Some(f(unsafe { cached.0.as_ref() }));
            }
            None
        } else {
            physical_memory
                .with_backing_slice(page_addr, 4096, |words| {
                    <&[AtomicU64; 512]>::try_from(words)
                        .ok()
                        .filter(|arr| (arr.as_ptr() as usize) & 7 == 0)
                        .map(f)
                })
                .flatten()
        }
    }

    /// Returns the already-cached 4 KiB host backing page for `full_page_idx`
    /// when the caller has already verified `sync_generation` returned `true`.
    ///
    /// # Safety
    ///
    /// The caller must have already verified `sync_generation(physical_memory)`
    /// returned `true` for the current batch (ensuring `cached_cpu_remap_gen`
    /// matches the live `cpu_remap_generation()`), and `physical_memory`'s
    /// backing view must outlive `&self`.
    #[inline]
    unsafe fn cached_page(&self, full_page_idx: usize) -> Option<&[AtomicU64; 512]> {
        if !self.pool_word_aligned {
            return None;
        }
        let CachedBackingPtr(ptr) = (*self.ptrs.get(full_page_idx)?)?;
        // SAFETY: Caller verified `sync_generation` succeeded for this batch
        // and `physical_memory` outlives `&self`; `ptr` points to 512 aligned
        // `AtomicU64` words inside the committed linear DRAM backing view.
        Some(unsafe { ptr.as_ref() })
    }

    /// Ensures `full_page_idx` is resolved in this cache (when the caller
    /// already verified `sync_generation` returned `true`) and returns a
    /// reference to its 4 KiB host backing slice borrowing ONLY `&self` (not
    /// `physical_memory`), enabling zero-copy hashing & slot decoding while
    /// mutating `Pool`.
    ///
    /// # Safety
    ///
    /// `physical_memory` must be the exact [`PhysicalMemory`] owning this
    /// pool's backing view, the caller must have already verified
    /// `sync_generation(physical_memory)` returned `true` for the current
    /// batch, and the backing view must outlive `&self`.
    #[inline]
    unsafe fn ensure_page_synced(
        &mut self,
        physical_memory: &PhysicalMemory,
        full_page_idx: usize,
        page_addr: u64,
    ) -> Option<&[AtomicU64; 512]> {
        if !self.pool_word_aligned {
            return None;
        }
        let slot = self.ptrs.get_mut(full_page_idx)?;
        if let Some(CachedBackingPtr(ptr)) = *slot {
            // SAFETY: `ptr` was validated for the current `cpu_remap_generation()`.
            return Some(unsafe { ptr.as_ref() });
        }
        let word = full_page_idx >> 6;
        let mask = 1u64 << (full_page_idx & 63);
        if (self.probed[word] & mask) != 0 {
            return None;
        }
        self.probed[word] |= mask;
        let resolved = physical_memory
            .with_backing_slice(page_addr, 4096, |words| {
                <&[AtomicU64; 512]>::try_from(words)
                    .ok()
                    .filter(|arr| (arr.as_ptr() as usize) & 7 == 0)
                    .map(|arr| CachedBackingPtr(std::ptr::NonNull::from(arr)))
            })
            .flatten();
        if let Some(cached) = resolved {
            *slot = Some(cached);
            // SAFETY: `cached.0` was just validated inside `physical_memory`'s
            // backing view which outlives `&self`.
            return Some(unsafe { cached.0.as_ref() });
        }
        None
    }

    /// Read-only fast probe of an already-cached 4 KiB host backing page when
    /// `cpu_remap_generation()` is non-zero and still matches
    /// `cached_cpu_remap_gen`. Returns `None` on cache miss, remap, unaligned
    /// pool, or backends reporting `cpu_remap_generation() == 0`.
    ///
    /// # Safety
    ///
    /// `physical_memory` must be the exact [`PhysicalMemory`] instance owning
    /// this pool's backing view, and the caller must clear this cache on pool
    /// disposal.
    #[inline]
    unsafe fn try_with_cached_page<T>(
        &self,
        physical_memory: &PhysicalMemory,
        full_page_idx: usize,
        f: impl FnOnce(&[AtomicU64; 512]) -> T,
    ) -> Option<T> {
        if !self.pool_word_aligned {
            return None;
        }
        let cur_gen = physical_memory.cpu_remap_generation();
        if cur_gen == 0 || cur_gen != self.cached_cpu_remap_gen {
            return None;
        }
        let CachedBackingPtr(ptr) = (*self.ptrs.get(full_page_idx)?)?;
        // SAFETY: `cur_gen != 0 && cur_gen == self.cached_cpu_remap_gen`, so
        // `ptr` points to 512 aligned `AtomicU64` words inside `physical_memory`'s
        // current backing view.
        Some(f(unsafe { ptr.as_ref() }))
    }
}

#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
#[inline]
fn has_avx2() -> bool {
    static HAS_AVX2: OnceLock<bool> = OnceLock::new();
    *HAS_AVX2.get_or_init(|| std::arch::is_x86_feature_detected!("avx2"))
}

/// Contiguous 256-bit AVX2 volatile page diff over a 4096-byte little-endian
/// guest descriptor page pointed to by `g_ptr`.
///
/// Uses contiguous 256-bit `_mm256_loadu_si256` loads (4 × 32-byte TIC
/// descriptors = 128 bytes per iteration, zero lane-gather shuffles) for an
/// unchanged whole-page fast exit, then scans 4-slot blocks and updates
/// `shadow` directly from YMM registers for any differing slots.
///
/// # Safety
///
/// Caller must verify `is_x86_feature_detected!("avx2")` and that `g_ptr` is
/// valid for reads of 4096 bytes.
#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
#[target_feature(enable = "avx2")]
#[allow(clippy::cast_ptr_alignment)]
unsafe fn diff_volatile_page_raw_avx2(
    g_ptr: *const u8,
    shadow: &mut [u64; 512],
    changed_slots: &mut [u8; 128],
) -> usize {
    use std::arch::x86_64::{
        __m256i, _mm256_loadu_si256, _mm256_or_si256, _mm256_storeu_si256, _mm256_testz_si256,
        _mm256_xor_si256,
    };

    let s_ptr = shadow.as_mut_ptr();

    // SAFETY: Caller verified AVX2 and that `g_ptr` spans 4096 readable bytes;
    // `shadow` spans 512 `u64` words (4096 bytes), so all 32-byte unaligned
    // loads/stores stay strictly in bounds.
    unsafe {
        let mut acc0 = _mm256_xor_si256(
            _mm256_loadu_si256(g_ptr.cast::<__m256i>()),
            _mm256_loadu_si256(s_ptr.cast::<__m256i>()),
        );
        let mut acc1 = _mm256_xor_si256(
            _mm256_loadu_si256(g_ptr.add(32).cast::<__m256i>()),
            _mm256_loadu_si256(s_ptr.add(4).cast::<__m256i>()),
        );
        let mut acc2 = _mm256_xor_si256(
            _mm256_loadu_si256(g_ptr.add(64).cast::<__m256i>()),
            _mm256_loadu_si256(s_ptr.add(8).cast::<__m256i>()),
        );
        let mut acc3 = _mm256_xor_si256(
            _mm256_loadu_si256(g_ptr.add(96).cast::<__m256i>()),
            _mm256_loadu_si256(s_ptr.add(12).cast::<__m256i>()),
        );
        let mut off = 16usize;
        while off < 512 {
            let byte_off = off * 8;
            let d0 = _mm256_xor_si256(
                _mm256_loadu_si256(g_ptr.add(byte_off).cast::<__m256i>()),
                _mm256_loadu_si256(s_ptr.add(off).cast::<__m256i>()),
            );
            let d1 = _mm256_xor_si256(
                _mm256_loadu_si256(g_ptr.add(byte_off + 32).cast::<__m256i>()),
                _mm256_loadu_si256(s_ptr.add(off + 4).cast::<__m256i>()),
            );
            let d2 = _mm256_xor_si256(
                _mm256_loadu_si256(g_ptr.add(byte_off + 64).cast::<__m256i>()),
                _mm256_loadu_si256(s_ptr.add(off + 8).cast::<__m256i>()),
            );
            let d3 = _mm256_xor_si256(
                _mm256_loadu_si256(g_ptr.add(byte_off + 96).cast::<__m256i>()),
                _mm256_loadu_si256(s_ptr.add(off + 12).cast::<__m256i>()),
            );
            acc0 = _mm256_or_si256(acc0, d0);
            acc1 = _mm256_or_si256(acc1, d1);
            acc2 = _mm256_or_si256(acc2, d2);
            acc3 = _mm256_or_si256(acc3, d3);
            off += 16;
        }
        let combined = _mm256_or_si256(_mm256_or_si256(acc0, acc1), _mm256_or_si256(acc2, acc3));
        if _mm256_testz_si256(combined, combined) != 0 {
            return 0;
        }

        let mut changed_count = 0usize;
        let mut block = 0usize;
        while block < 128 {
            let base = block * 4;
            let byte_base = base * 8;
            let g0 = _mm256_loadu_si256(g_ptr.add(byte_base).cast::<__m256i>());
            let g1 = _mm256_loadu_si256(g_ptr.add(byte_base + 32).cast::<__m256i>());
            let g2 = _mm256_loadu_si256(g_ptr.add(byte_base + 64).cast::<__m256i>());
            let g3 = _mm256_loadu_si256(g_ptr.add(byte_base + 96).cast::<__m256i>());
            let d0 = _mm256_xor_si256(g0, _mm256_loadu_si256(s_ptr.add(base).cast::<__m256i>()));
            let d1 = _mm256_xor_si256(
                g1,
                _mm256_loadu_si256(s_ptr.add(base + 4).cast::<__m256i>()),
            );
            let d2 = _mm256_xor_si256(
                g2,
                _mm256_loadu_si256(s_ptr.add(base + 8).cast::<__m256i>()),
            );
            let d3 = _mm256_xor_si256(
                g3,
                _mm256_loadu_si256(s_ptr.add(base + 12).cast::<__m256i>()),
            );
            let block_diff = _mm256_or_si256(_mm256_or_si256(d0, d1), _mm256_or_si256(d2, d3));
            if _mm256_testz_si256(block_diff, block_diff) == 0 {
                if _mm256_testz_si256(d0, d0) == 0 {
                    _mm256_storeu_si256(s_ptr.add(base).cast::<__m256i>(), g0);
                    changed_slots[changed_count] = block as u8;
                    changed_count += 1;
                }
                if _mm256_testz_si256(d1, d1) == 0 {
                    _mm256_storeu_si256(s_ptr.add(base + 4).cast::<__m256i>(), g1);
                    changed_slots[changed_count] = (block + 1) as u8;
                    changed_count += 1;
                }
                if _mm256_testz_si256(d2, d2) == 0 {
                    _mm256_storeu_si256(s_ptr.add(base + 8).cast::<__m256i>(), g2);
                    changed_slots[changed_count] = (block + 2) as u8;
                    changed_count += 1;
                }
                if _mm256_testz_si256(d3, d3) == 0 {
                    _mm256_storeu_si256(s_ptr.add(base + 12).cast::<__m256i>(), g3);
                    changed_slots[changed_count] = (block + 3) as u8;
                    changed_count += 1;
                }
            }
            block += 4;
        }
        changed_count
    }
}

/// Contiguous 256-bit AVX2 volatile page diff directly against `guest` DRAM.
///
/// # Safety
///
/// Caller must verify `is_x86_feature_detected!("avx2")` before invoking.
#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
#[target_feature(enable = "avx2")]
unsafe fn diff_volatile_page_avx2(
    guest: &[AtomicU64; 512],
    shadow: &mut [u64; 512],
    changed_slots: &mut [u8; 128],
) -> usize {
    // SAFETY: Caller verified AVX2; `guest` spans `512 * 8 = 4096` bytes and
    // `AtomicU64` has identical layout to little-endian `u64`.
    unsafe { diff_volatile_page_raw_avx2(guest.as_ptr().cast::<u8>(), shadow, changed_slots) }
}

/// Portable 4-way unrolled scalar volatile page diff against `shadow`.
///
/// Runs a branchless 4-way unrolled whole-page `u64` XOR-OR equality pass (one
/// branch per unchanged 4 KiB page), falling back to a single bitwise XOR-OR
/// branch per 32-byte TIC slot when the page changed.
fn diff_volatile_page_scalar(
    guest: &[AtomicU64; 512],
    shadow: &mut [u64; 512],
    changed_slots: &mut [u8; 128],
) -> usize {
    let mut d0 = 0u64;
    let mut d1 = 0u64;
    let mut d2 = 0u64;
    let mut d3 = 0u64;
    for (g, s) in guest.chunks_exact(4).zip(shadow.chunks_exact(4)) {
        d0 |= u64::from_le(g[0].load(AtomicOrdering::Relaxed)) ^ s[0];
        d1 |= u64::from_le(g[1].load(AtomicOrdering::Relaxed)) ^ s[1];
        d2 |= u64::from_le(g[2].load(AtomicOrdering::Relaxed)) ^ s[2];
        d3 |= u64::from_le(g[3].load(AtomicOrdering::Relaxed)) ^ s[3];
    }
    if (d0 | d1 | d2 | d3) == 0 {
        return 0;
    }

    let mut changed_count = 0usize;
    for (slot, (dst, src)) in shadow
        .chunks_exact_mut(4)
        .zip(guest.chunks_exact(4))
        .enumerate()
    {
        let w0 = u64::from_le(src[0].load(AtomicOrdering::Relaxed));
        let w1 = u64::from_le(src[1].load(AtomicOrdering::Relaxed));
        let w2 = u64::from_le(src[2].load(AtomicOrdering::Relaxed));
        let w3 = u64::from_le(src[3].load(AtomicOrdering::Relaxed));
        if ((dst[0] ^ w0) | (dst[1] ^ w1) | (dst[2] ^ w2) | (dst[3] ^ w3)) != 0 {
            dst[0] = w0;
            dst[1] = w1;
            dst[2] = w2;
            dst[3] = w3;
            changed_slots[changed_count] = slot as u8;
            changed_count += 1;
        }
    }
    changed_count
}

/// Diffs a 4 KiB volatile descriptor page (`128 × 32B` TIC slots) against
/// `shadow`, updating changed slots in-place and returning their count.
///
/// Uses a contiguous 256-bit AVX2 fast path on `x86_64` when supported and
/// falls back to [`diff_volatile_page_scalar`] otherwise.
#[inline]
fn diff_volatile_page(
    guest: &[AtomicU64; 512],
    shadow: &mut [u64; 512],
    changed_slots: &mut [u8; 128],
) -> usize {
    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    if has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support on this CPU.
        return unsafe { diff_volatile_page_avx2(guest, shadow, changed_slots) };
    }
    diff_volatile_page_scalar(guest, shadow, changed_slots)
}

/// Scalar non-backing `read_bytes` fallback for comparing a 4 KiB volatile
/// descriptor page against `shadow` using a branchless 32-byte whole-page
/// XOR-OR fast exit followed by one 32-byte `[u64; 4]` comparison per slot.
fn diff_volatile_page_bytes_scalar(
    bytes: &[u8; 4096],
    shadow: &mut [u64; 512],
    changed_slots: &mut [u8; 128],
) -> usize {
    let mut d0 = 0u64;
    let mut d1 = 0u64;
    let mut d2 = 0u64;
    let mut d3 = 0u64;
    for (src, s) in bytes
        .chunks_exact(DESCRIPTOR_SIZE as usize)
        .zip(shadow.chunks_exact(4))
    {
        let w = descriptor_words_from_bytes(src);
        d0 |= w[0] ^ s[0];
        d1 |= w[1] ^ s[1];
        d2 |= w[2] ^ s[2];
        d3 |= w[3] ^ s[3];
    }
    if (d0 | d1 | d2 | d3) == 0 {
        return 0;
    }

    let mut changed_count = 0usize;
    for (slot, (dst, src)) in shadow
        .chunks_exact_mut(4)
        .zip(bytes.chunks_exact(DESCRIPTOR_SIZE as usize))
        .enumerate()
    {
        let w = descriptor_words_from_bytes(src);
        if ((dst[0] ^ w[0]) | (dst[1] ^ w[1]) | (dst[2] ^ w[2]) | (dst[3] ^ w[3])) != 0 {
            dst[0] = w[0];
            dst[1] = w[1];
            dst[2] = w[2];
            dst[3] = w[3];
            changed_slots[changed_count] = slot as u8;
            changed_count += 1;
        }
    }
    changed_count
}

/// Non-backing `read_bytes` fallback for comparing a 4 KiB volatile descriptor
/// page against `shadow`.
///
/// Uses the contiguous 256-bit AVX2 whole-page XOR-OR fast exit on `x86_64`
/// when supported, falling back to [`diff_volatile_page_bytes_scalar`] otherwise.
#[inline]
fn diff_volatile_page_bytes(
    bytes: &[u8; 4096],
    shadow: &mut [u64; 512],
    changed_slots: &mut [u8; 128],
) -> usize {
    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    if has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support and `bytes` spans 4096 bytes.
        return unsafe { diff_volatile_page_raw_avx2(bytes.as_ptr(), shadow, changed_slots) };
    }
    diff_volatile_page_bytes_scalar(bytes, shadow, changed_slots)
}

/// Read-only contiguous 256-bit AVX2 whole-page equality check comparing a
/// 4096-byte little-endian guest descriptor page at `g_ptr` against `shadow`.
///
/// # Safety
///
/// Caller must verify `is_x86_feature_detected!("avx2")` and that `g_ptr` is
/// valid for 4096 readable bytes.
#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
#[target_feature(enable = "avx2")]
#[allow(clippy::cast_ptr_alignment)]
unsafe fn volatile_page_raw_eq_avx2(g_ptr: *const u8, shadow: &[u64; 512]) -> bool {
    use std::arch::x86_64::{
        __m256i, _mm256_loadu_si256, _mm256_or_si256, _mm256_testz_si256, _mm256_xor_si256,
    };

    let s_ptr = shadow.as_ptr();
    // SAFETY: Caller verified AVX2 and that `g_ptr` spans 4096 readable bytes;
    // `shadow` spans 512 `u64` words (4096 bytes).
    unsafe {
        let mut acc0 = _mm256_xor_si256(
            _mm256_loadu_si256(g_ptr.cast::<__m256i>()),
            _mm256_loadu_si256(s_ptr.cast::<__m256i>()),
        );
        let mut acc1 = _mm256_xor_si256(
            _mm256_loadu_si256(g_ptr.add(32).cast::<__m256i>()),
            _mm256_loadu_si256(s_ptr.add(4).cast::<__m256i>()),
        );
        let mut acc2 = _mm256_xor_si256(
            _mm256_loadu_si256(g_ptr.add(64).cast::<__m256i>()),
            _mm256_loadu_si256(s_ptr.add(8).cast::<__m256i>()),
        );
        let mut acc3 = _mm256_xor_si256(
            _mm256_loadu_si256(g_ptr.add(96).cast::<__m256i>()),
            _mm256_loadu_si256(s_ptr.add(12).cast::<__m256i>()),
        );
        let mut off = 16usize;
        while off < 512 {
            let byte_off = off * 8;
            let d0 = _mm256_xor_si256(
                _mm256_loadu_si256(g_ptr.add(byte_off).cast::<__m256i>()),
                _mm256_loadu_si256(s_ptr.add(off).cast::<__m256i>()),
            );
            let d1 = _mm256_xor_si256(
                _mm256_loadu_si256(g_ptr.add(byte_off + 32).cast::<__m256i>()),
                _mm256_loadu_si256(s_ptr.add(off + 4).cast::<__m256i>()),
            );
            let d2 = _mm256_xor_si256(
                _mm256_loadu_si256(g_ptr.add(byte_off + 64).cast::<__m256i>()),
                _mm256_loadu_si256(s_ptr.add(off + 8).cast::<__m256i>()),
            );
            let d3 = _mm256_xor_si256(
                _mm256_loadu_si256(g_ptr.add(byte_off + 96).cast::<__m256i>()),
                _mm256_loadu_si256(s_ptr.add(off + 12).cast::<__m256i>()),
            );
            acc0 = _mm256_or_si256(acc0, d0);
            acc1 = _mm256_or_si256(acc1, d1);
            acc2 = _mm256_or_si256(acc2, d2);
            acc3 = _mm256_or_si256(acc3, d3);
            off += 16;
        }
        let combined = _mm256_or_si256(_mm256_or_si256(acc0, acc1), _mm256_or_si256(acc2, acc3));
        _mm256_testz_si256(combined, combined) != 0
    }
}

/// Portable 4-way unrolled scalar read-only whole-page equality check.
fn volatile_page_eq_scalar(guest: &[AtomicU64; 512], shadow: &[u64; 512]) -> bool {
    let mut d0 = 0u64;
    let mut d1 = 0u64;
    let mut d2 = 0u64;
    let mut d3 = 0u64;
    for (g, s) in guest.chunks_exact(4).zip(shadow.chunks_exact(4)) {
        d0 |= u64::from_le(g[0].load(AtomicOrdering::Relaxed)) ^ s[0];
        d1 |= u64::from_le(g[1].load(AtomicOrdering::Relaxed)) ^ s[1];
        d2 |= u64::from_le(g[2].load(AtomicOrdering::Relaxed)) ^ s[2];
        d3 |= u64::from_le(g[3].load(AtomicOrdering::Relaxed)) ^ s[3];
    }
    (d0 | d1 | d2 | d3) == 0
}

/// Read-only whole-page equality check against `shadow` directly on `guest` DRAM.
#[inline]
fn volatile_page_eq(guest: &[AtomicU64; 512], shadow: &[u64; 512]) -> bool {
    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    if has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support; `guest` spans 4096 bytes.
        return unsafe { volatile_page_raw_eq_avx2(guest.as_ptr().cast::<u8>(), shadow) };
    }
    volatile_page_eq_scalar(guest, shadow)
}

/// Portable scalar read-only whole-page equality check on a 4 KiB byte copy.
fn volatile_page_bytes_eq_scalar(bytes: &[u8; 4096], shadow: &[u64; 512]) -> bool {
    let mut d0 = 0u64;
    let mut d1 = 0u64;
    let mut d2 = 0u64;
    let mut d3 = 0u64;
    for (src, s) in bytes
        .chunks_exact(DESCRIPTOR_SIZE as usize)
        .zip(shadow.chunks_exact(4))
    {
        let w = descriptor_words_from_bytes(src);
        d0 |= w[0] ^ s[0];
        d1 |= w[1] ^ s[1];
        d2 |= w[2] ^ s[2];
        d3 |= w[3] ^ s[3];
    }
    (d0 | d1 | d2 | d3) == 0
}

/// Read-only whole-page equality check on a 4 KiB byte copy against `shadow`.
#[inline]
fn volatile_page_bytes_eq(bytes: &[u8; 4096], shadow: &[u64; 512]) -> bool {
    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    if has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support and `bytes` spans 4096 bytes.
        return unsafe { volatile_page_raw_eq_avx2(bytes.as_ptr(), shadow) };
    }
    volatile_page_bytes_eq_scalar(bytes, shadow)
}

/// Whether the GPU VA in `descriptor` still maps to exactly the physical pages
/// `tex` was created over.
fn descriptor_mapping_unchanged<R: Renderer + 'static>(
    descriptor: &TextureDescriptor,
    tex: &Texture<R>,
    is_ampere: bool,
    memory_manager: &MemoryManager,
) -> bool {
    if tex.is_sparse_virtual() {
        return true;
    }
    if descriptor.unpack_base_level() == 0 {
        let desc_va = descriptor.unpack_address();
        if tex.info().gpu_address == desc_va && tex.is_va_mapping_unchanged(memory_manager) {
            tex.note_mapping_verified();
            return true;
        }
    }
    // The descriptor may alias the texture through a different GPU VA than the
    // one the texture was created with, so check the descriptor's own address.
    let (info, _) = get_info_with_ampere(descriptor, is_ampere);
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

/// What a descriptor was last resolved to.
struct RecentDescriptor<R: Renderer> {
    descriptor: TextureDescriptor,
    /// `MemoryManager::remap_generation()` from before it was resolved, or before
    /// its mapping was last found to be the same as then.
    remap_gen: u64,
    /// [`Texture::invalidated_sequence`] of `texture` at that time.
    invalidated_sequence: i32,
    is_partially_mapped: bool,
    /// Does not keep the texture alive, nor does it count as a use of it.
    texture: Weak<Texture<R>>,
}

/// 2048x4-way set-associative (8192-entry) cache of recently resolved descriptors.
///
/// Games that write descriptors to a ring keep rewriting slots with descriptors
/// that were in another slot shortly before. These resolve to the same texture
/// again, without decoding the descriptor or searching the texture cache.
///
/// Sets are ordered from the most to the least recently inserted entry.
struct RecentDescriptors<R: Renderer>(
    Box<[[Option<RecentDescriptor<R>>; RECENT_DESCRIPTORS_WAYS]]>,
);

impl<R: Renderer> RecentDescriptors<R> {
    fn new() -> Self {
        Self(
            (0..RECENT_DESCRIPTORS_SETS)
                .map(|_| [const { None }; RECENT_DESCRIPTORS_WAYS])
                .collect(),
        )
    }

    #[inline]
    fn set_index(descriptor: &TextureDescriptor) -> usize {
        hash_descriptor_words(&descriptor_words(descriptor)) as usize
            & (RECENT_DESCRIPTORS_SETS - 1)
    }

    /// The texture `descriptor` was resolved to, and whether it is partially
    /// mapped, if resolving it again would have the same result.
    ///
    /// `remap_gen` is the current generation. `is_mapping_unchanged` tells whether
    /// the descriptor still maps to the memory of a texture, and is only asked if
    /// anything was remapped since. Most remaps are for unrelated addresses.
    #[inline]
    fn find(
        &mut self,
        descriptor: &TextureDescriptor,
        remap_gen: u64,
        is_mapping_unchanged: impl FnOnce(&Texture<R>) -> bool,
    ) -> Option<(Arc<Texture<R>>, bool)> {
        let entry = self.0[Self::set_index(descriptor)]
            .iter_mut()
            .flatten()
            .find(|entry| entry.descriptor == *descriptor)?;
        let texture = entry.texture.upgrade()?;
        // The sequence covers textures that were replaced, unmapped, or removed
        // from the pools. A pending copy means that another texture over the same
        // memory was written last, which the search prefers over this one.
        let is_valid = !texture.is_disposed()
            && texture.invalidated_sequence() == entry.invalidated_sequence
            && !texture.has_deferred_copies();
        if !is_valid {
            return None;
        }
        if entry.remap_gen != remap_gen {
            if !is_mapping_unchanged(&texture) {
                return None;
            }
            entry.remap_gen = remap_gen;
        }
        Some((texture, entry.is_partially_mapped))
    }

    fn insert(
        &mut self,
        descriptor: TextureDescriptor,
        remap_gen: u64,
        texture: &Arc<Texture<R>>,
        is_partially_mapped: bool,
    ) {
        let set = &mut self.0[Self::set_index(&descriptor)];
        let new_entry = RecentDescriptor {
            descriptor,
            remap_gen,
            invalidated_sequence: texture.invalidated_sequence(),
            is_partially_mapped,
            texture: Arc::downgrade(texture),
        };
        let is_same = |e: &Option<RecentDescriptor<R>>| {
            e.as_ref().is_some_and(|e| e.descriptor == descriptor)
        };
        let is_free = |e: &Option<RecentDescriptor<R>>| {
            e.as_ref().is_none_or(|e| e.texture.strong_count() == 0)
        };
        let way = set
            .iter()
            .position(is_same)
            .or_else(|| set.iter().position(is_free))
            .unwrap_or(RECENT_DESCRIPTORS_WAYS - 1);
        set[..=way].rotate_right(1);
        set[0] = Some(new_entry);
    }

    fn clear(&mut self) {
        for set in &mut self.0 {
            set.fill_with(|| None);
        }
    }
}

/// Interval (in presented frames) between background full-pool volatile GC
/// sweeps. Active slots validate lazily via [`TexturePool::validate_slot_volatile`]
/// and direct-bindless arrays validate via [`TexturePool::sync_volatile_for_direct`],
/// so background GC only needs to run periodically to release dead textures
/// left behind in overwritten unused volatile slots.
const VOLATILE_GC_INTERVAL_FRAMES: u64 = 60;
/// Per-page write-fault threshold before promoting a [`TexturePool`] 4 KiB
/// page to volatile.
const TEXTURE_POOL_VOLATILE_THRESHOLD: u8 = 4;
/// Number of consecutive unchanged volatile sweeps after which a cold volatile
/// [`TexturePool`] 4 KiB page becomes eligible for batch demotion back to OS
/// write protection (also gated by [`VOLATILE_DEMOTE_MIN_COLD_FRAMES`]).
const VOLATILE_DEMOTE_UNCHANGED_SWEEPS: u8 = 32;
/// Minimum presented frames since the last observed mutation on a volatile
/// [`TexturePool`] 4 KiB page before it may be demoted back to OS write
/// protection (`120 << hasty_demotions.min(2)` = `120 / 240 / 480` frames).
const VOLATILE_DEMOTE_MIN_COLD_FRAMES: u32 = 120;
/// Frame window after demotion within which a re-promotion counts as a hasty
/// demotion and doubles that page's future demotion hysteresis.
const VOLATILE_HASTY_REPROMOTE_WINDOW_FRAMES: u32 = 30;
/// Maximum exponential backoff shift applied to [`VOLATILE_DEMOTE_MIN_COLD_FRAMES`]
/// (`30 << 2 = 120` frames).
const VOLATILE_HASTY_DEMOTION_MAX_SHIFT: u8 = 2;
/// Sentinel stored in [`TexturePool::volatile_demoted_frame`] when a page has
/// no pending post-demotion re-promotion check.
const VOLATILE_FRAME_NONE: u32 = u32::MAX;

/// Folds a 128-bit page/sub-page content hash into a non-zero 64-bit stamp.
#[inline]
const fn fold_page_hash128(low: u64, high: u64) -> u64 {
    let raw = low ^ high.rotate_left(13);
    if raw == 0 { 1 } else { raw }
}

/// Combines the 8 folded 512-byte sub-page hashes of a 4 KiB pool page into a
/// single non-zero 64-bit whole-page stamp, eliminating redundant 4 KiB
/// double-hashing while staying identical across `seed_page_hashes_from_shadow`,
/// the zero-copy backing path, and the fallback byte-read path.
#[inline]
const fn combine_subpage_hashes(sub_hashes: &[u64; 8]) -> u64 {
    const K: u64 = 0x517c_c1b7_2722_0a95;
    let mut h = sub_hashes[0].wrapping_mul(K);
    h = (h.rotate_left(7) ^ sub_hashes[1]).wrapping_mul(K);
    h = (h.rotate_left(7) ^ sub_hashes[2]).wrapping_mul(K);
    h = (h.rotate_left(7) ^ sub_hashes[3]).wrapping_mul(K);
    h = (h.rotate_left(7) ^ sub_hashes[4]).wrapping_mul(K);
    h = (h.rotate_left(7) ^ sub_hashes[5]).wrapping_mul(K);
    h = (h.rotate_left(7) ^ sub_hashes[6]).wrapping_mul(K);
    h = (h.rotate_left(7) ^ sub_hashes[7]).wrapping_mul(K);
    h ^= h >> 32;
    if h == 0 { 1 } else { h }
}

/// Returns `true` iff every byte in `bytes` is `0`, scanning 32 bytes
/// (one TIC descriptor) per iteration with early exit on the first non-zero word.
#[inline]
fn bytes_all_zero(bytes: &[u8]) -> bool {
    let chunks = bytes.chunks_exact(32);
    let rem = chunks.remainder();
    for c in chunks {
        let w0 = u64::from_ne_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
        let w1 = u64::from_ne_bytes([c[8], c[9], c[10], c[11], c[12], c[13], c[14], c[15]]);
        let w2 = u64::from_ne_bytes([c[16], c[17], c[18], c[19], c[20], c[21], c[22], c[23]]);
        let w3 = u64::from_ne_bytes([c[24], c[25], c[26], c[27], c[28], c[29], c[30], c[31]]);
        if (w0 | w1 | w2 | w3) != 0 {
            return false;
        }
    }
    rem.iter().all(|&b| b == 0)
}

/// Seeds `full_page_hashes[p]` and `page_hashes[p * 8 .. p * 8 + 8]` directly
/// from the up-to-date 4 KiB volatile `shadow` prior to freeing it on demotion,
/// allowing subsequent non-volatile faults to hash-skip unchanged 512 B sub-pages.
fn seed_page_hashes_from_shadow(
    shadow: &[u64; 512],
    full_page_hashes: &mut [u64],
    page_hashes: &mut [u64],
    p: usize,
) {
    let mut bytes = [0u8; 4096];
    for (dst, &word) in bytes.chunks_exact_mut(8).zip(shadow.iter()) {
        dst.copy_from_slice(&word.to_le_bytes());
    }
    let first_subpage = p * 8;
    let mut sub_hashes = [0u64; 8];
    for (sub_i, sh_slot) in sub_hashes.iter_mut().enumerate() {
        let off = sub_i * 512;
        let (lo, hi) = crate::memory::buffer::hash_bytes_128(&bytes[off..off + 512]);
        let sh = fold_page_hash128(lo, hi);
        *sh_slot = sh;
        if let Some(slot) = page_hashes.get_mut(first_subpage + sub_i) {
            *slot = sh;
        }
    }
    if let Some(slot) = full_page_hashes.get_mut(p) {
        *slot = combine_subpage_hashes(&sub_hashes);
    }
}

/// Split a monotonic 64-bit `guest_tex_pool_barrier_gen` into `(epoch, low_gen)`
/// where `low_gen` is strictly in `1..=0x8000_0000`, reserving `0` for unchecked
/// slots in `TexturePool::slot_checked_gen`.
///
/// Storing 4-byte `u32` stamps halves the random-access footprint vs `Vec<u64>`
/// while advancing `epoch` every `2^31` (~2.15B) barrier bumps clears the table.
#[inline]
const fn compact_vol_gen(volatile_gen: u64) -> (u32, u32) {
    let epoch = (volatile_gen >> 31) as u32;
    let low = ((volatile_gen as u32) & 0x7FFF_FFFF) + 1;
    (epoch, low)
}

/// Capacity of [`SlotBloomRing`] (power of two).
const SLOT_BLOOM_RING_LEN: usize = 256;

const _: () =
    assert!(SLOT_BLOOM_RING_LEN.is_power_of_two() && SLOT_BLOOM_RING_LEN <= u16::MAX as usize);

/// Compact 256-entry `(mod_seq, slot_bucket_mask)` ring recording which
/// texture-pool slot buckets (`1u64 << (slot_id & 63)`) mutated at each
/// `modified_sequence_number()` advance.
///
/// Enables O(1) bloom-filtered invalidation in `L15TexCache` and
/// `SettledStageCache` when a single transient TIC slot mutates, while bulk
/// invalidations record `u64::MAX` and ring overflow degrades conservatively
/// to `None`.
struct SlotBloomRing {
    entries: [(i32, u64); SLOT_BLOOM_RING_LEN],
    head: u16,
    len: u16,
    base_seq: i32,
    latest_seq: i32,
}

impl SlotBloomRing {
    #[inline]
    const fn new(initial_seq: i32) -> Self {
        Self {
            entries: [(0, 0); SLOT_BLOOM_RING_LEN],
            head: 0,
            len: 0,
            base_seq: initial_seq,
            latest_seq: initial_seq,
        }
    }

    #[inline]
    fn push(&mut self, new_seq: i32, mask: u64) {
        let eff_mask = if mask == 0 { u64::MAX } else { mask };
        if new_seq < self.latest_seq {
            // Sequence wrapped around; drop history so older queries return None.
            self.head = 0;
            self.len = 0;
            self.base_seq = new_seq;
            self.latest_seq = new_seq;
            return;
        }
        if new_seq == self.latest_seq {
            if self.len > 0 {
                let last_idx = (usize::from(self.head) + usize::from(self.len) - 1)
                    & (SLOT_BLOOM_RING_LEN - 1);
                self.entries[last_idx].1 |= eff_mask;
            }
            return;
        }
        if usize::from(self.len) == SLOT_BLOOM_RING_LEN {
            let head_idx = usize::from(self.head);
            self.base_seq = self.entries[head_idx].0;
            self.entries[head_idx] = (new_seq, eff_mask);
            self.head = ((head_idx + 1) & (SLOT_BLOOM_RING_LEN - 1)) as u16;
        } else {
            let idx = (usize::from(self.head) + usize::from(self.len)) & (SLOT_BLOOM_RING_LEN - 1);
            self.entries[idx] = (new_seq, eff_mask);
            self.len += 1;
        }
        self.latest_seq = new_seq;
    }

    #[inline]
    fn push_bulk(&mut self, new_seq: i32) {
        self.push(new_seq, u64::MAX);
    }

    #[inline]
    const fn reset_bulk(&mut self, seq: i32) {
        self.head = 0;
        self.len = 0;
        self.base_seq = seq;
        self.latest_seq = seq;
    }

    #[inline]
    fn bloom_since(&self, old_seq: i32, cur_seq: i32) -> Option<u64> {
        if old_seq == cur_seq {
            return Some(0);
        }
        if old_seq == i32::MIN
            || cur_seq < old_seq
            || old_seq < self.base_seq
            || cur_seq > self.latest_seq
        {
            return None;
        }
        let head = usize::from(self.head);
        let mut bloom = 0u64;
        let mut i = usize::from(self.len);
        while i > 0 {
            i -= 1;
            let (seq, mask) = self.entries[(head + i) & (SLOT_BLOOM_RING_LEN - 1)];
            if seq > cur_seq {
                continue;
            }
            if seq <= old_seq {
                break;
            }
            bloom |= mask;
            if bloom == u64::MAX {
                return Some(u64::MAX);
            }
        }
        Some(bloom)
    }
}

/// Snapshot of GPU L0 page-table generations covering an unmapped sparse VA range
/// `[va, va + size)` so unrelated remaps elsewhere in the 40-bit GPU address space
/// skip clearing `invalid_map` / re-probing unmapped slots in [`TexturePool::sync_remaps`].
#[derive(Debug, Clone)]
enum VaMappingStamp {
    /// Compact 1-or-2 L0 slot stamp matching [`MemoryManager::snapshot_va_mapping_stamp`].
    Compact((u64, u64, u64)),
    /// Multi-L0 (> 2 x 64 MiB) stamp for large sparse virtual reservations (> 128 MiB).
    MultiL0 {
        remap_gen: u64,
        start_l0: usize,
        l0_gens: Box<[u64]>,
    },
}

impl VaMappingStamp {
    const L0_SHIFT: u32 = 26;
    const L0_MASK: u64 = (1u64 << 14) - 1;
    const MAX_GPU_VA: u64 = (1u64 << 40) - 1;

    #[inline]
    fn snapshot(mm: &MemoryManager, va: u64, size: u64) -> Self {
        if size == 0 {
            return Self::Compact(mm.snapshot_va_mapping_stamp(va, size));
        }
        let clamped_va = va.min(Self::MAX_GPU_VA);
        let end_va = clamped_va.saturating_add(size - 1).min(Self::MAX_GPU_VA);
        let start_l0 = ((clamped_va >> Self::L0_SHIFT) & Self::L0_MASK) as usize;
        let end_l0 = ((end_va >> Self::L0_SHIFT) & Self::L0_MASK) as usize;
        if end_l0 <= start_l0.saturating_add(1) {
            Self::Compact(mm.snapshot_va_mapping_stamp(va, size))
        } else {
            let remap_gen = mm.remap_generation();
            let l0_gens: Box<[u64]> = (start_l0..=end_l0).map(|l0| mm.l0_generation(l0)).collect();
            Self::MultiL0 {
                remap_gen,
                start_l0,
                l0_gens,
            }
        }
    }

    #[inline]
    fn is_unchanged(&self, mm: &MemoryManager, va: u64, size: u64) -> bool {
        match self {
            Self::Compact(stamp) => mm.is_va_mapping_unchanged(va, size, *stamp),
            Self::MultiL0 {
                remap_gen,
                start_l0,
                l0_gens,
            } => {
                if mm.remap_generation() == *remap_gen {
                    return true;
                }
                l0_gens
                    .iter()
                    .enumerate()
                    .all(|(i, &saved_gen)| mm.l0_generation(*start_l0 + i) == saved_gen)
            }
        }
    }
}

/// Cold non-overlapping software-ASTC texture queued during Pass 1 of a direct
/// bindless scan for parallel guest-read + ASTC decode in Pass 2.
struct ColdAstcBatchItem {
    slot: usize,
    address: u64,
    descriptor: TextureDescriptor,
    info: TextureInfo,
    size_info: ryujinx_graphics_texture::size_info::SizeInfo,
    range: ryujinx_memory::range::MultiRange,
    map_stamp: (u64, u64, u64),
    remap_gen: u64,
    is_partially_mapped: bool,
    layer_size: i32,
}

/// Slot installation metadata carried from Pass 1 through Pass 3 of
/// [`TexturePool::flush_cold_astc_batch`].
struct ColdAstcBatchMeta {
    slot: usize,
    descriptor: TextureDescriptor,
    gpu_address: u64,
    map_stamp: (u64, u64, u64),
    remap_gen: u64,
    is_partially_mapped: bool,
}

/// Resolution outcome for one slot during direct-bindless scanning with
/// two-phase parallel ASTC pre-decode enabled.
enum DirectSlotResolve<R: Renderer> {
    Resolved(Arc<Texture<R>>),
    Empty,
    DeferredAstc,
}

/// Frames until direct scans look again at a slot whose texture was evicted.
const SUPPRESSED_RETRY_MIN_FRAMES: u64 = 4;
/// Limit for that delay, which doubles each time that the texture is evicted again.
const SUPPRESSED_RETRY_MAX_FRAMES: u64 = 128;
/// Frames that a texture has to stay for the delay to start over.
const SUPPRESSED_RETRY_SETTLE_FRAMES: u64 = 300;
/// How many of these slots may be looked at per frame.
const MAX_SUPPRESSED_RETRIES_PER_FRAME: usize = 16;
/// Attempts to remember before dropping those that no longer affect any delay.
const MAX_IDLE_SUPPRESSED_ATTEMPTS: usize = 1024;

#[derive(Clone, Copy)]
struct SuppressedAttempt {
    frame: u64,
    delay: u64,
}

/// When to look again at the slots in [`TexturePool::direct_suppressed_map`].
#[derive(Default)]
struct SuppressedRetries {
    /// `(frame, slot)`, soonest first. Entries that `attempts` has another frame for are
    /// outdated.
    queue: BinaryHeap<Reverse<(u64, usize)>>,
    /// The next attempt of each slot, or its last one.
    attempts: HashMap<usize, SuppressedAttempt>,
    /// Frame of the last [`TexturePool::retry_suppressed_slots`].
    last_frame: u64,
}

impl SuppressedRetries {
    fn schedule(&mut self, slot: usize, cur_frame: u64) {
        let delay = match self.attempts.get(&slot) {
            Some(next) if next.frame > cur_frame => return,
            Some(last) if cur_frame - last.frame < SUPPRESSED_RETRY_SETTLE_FRAMES => {
                (last.delay * 2).min(SUPPRESSED_RETRY_MAX_FRAMES)
            }
            _ => SUPPRESSED_RETRY_MIN_FRAMES,
        };
        self.push(slot, cur_frame, delay);
    }

    /// Try `slot` another time without counting this one.
    fn postpone(&mut self, slot: usize, cur_frame: u64) {
        let delay = self
            .attempts
            .get(&slot)
            .map_or(SUPPRESSED_RETRY_MIN_FRAMES, |last| last.delay);
        self.push(slot, cur_frame, delay);
    }

    fn push(&mut self, slot: usize, cur_frame: u64, delay: u64) {
        let frame = cur_frame + delay;
        self.attempts
            .insert(slot, SuppressedAttempt { frame, delay });
        self.queue.push(Reverse((frame, slot)));
    }

    /// Whether any slot is due, unless this frame already looked at some.
    #[inline]
    fn is_due(&self, cur_frame: u64) -> bool {
        self.queue
            .peek()
            .is_some_and(|&Reverse((frame, _))| frame <= cur_frame && self.last_frame != cur_frame)
    }

    fn pop_due(&mut self, cur_frame: u64) -> Option<usize> {
        loop {
            let &Reverse((frame, slot)) = self.queue.peek()?;
            if frame > cur_frame {
                return None;
            }
            self.queue.pop();
            if self.attempts.get(&slot).is_some_and(|a| a.frame == frame) {
                return Some(slot);
            }
        }
    }

    fn finish_frame(&mut self, cur_frame: u64) {
        self.last_frame = cur_frame;
        if self.attempts.len() > MAX_IDLE_SUPPRESSED_ATTEMPTS {
            self.attempts
                .retain(|_, a| a.frame + SUPPRESSED_RETRY_SETTLE_FRAMES > cur_frame);
        }
    }

    fn clear(&mut self) {
        self.queue.clear();
        self.attempts.clear();
    }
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
    /// Bitset of slots whose textures were evicted/disposed via
    /// [`Self::drop_invalidated_slots`] or [`Self::process_disposed`] while
    /// preserving their guest TIC descriptor words in `descriptor_cache[idx]`.
    /// While set and guest memory matches `descriptor_cache[idx]`, sibling page
    /// writes in [`Self::invalidate_range_impl`] and
    /// [`Self::invalidate_volatile_slot_words`] skip re-dirtying the slot for
    /// direct-bindless scans (preventing eviction resurrection storms). Cleared
    /// in [`Self::install_texture`], when guest memory writes genuinely new
    /// descriptor words, on GPU VA remap, when the pool is disposed, and after a
    /// while by [`Self::retry_suppressed_slots`], as arrays may still use the slot.
    direct_suppressed_map: Vec<u64>,
    suppressed_retries: SuppressedRetries,
    /// Cross-thread slot invalidation queue populated when a cached texture's
    /// GPU virtual address is unmapped/remapped or overlapped by fresh CPU data.
    invalidator: Arc<TexturePoolInvalidator>,
    /// Last observed `MemoryManager::remap_generation()`, used to refresh
    /// sparse textures only when GPU page tables actually change.
    last_remap_gen: u64,
    /// Pool slot indices whose cached texture is partially mapped (contains
    /// `PTE_UNMAPPED` sparse holes) and must be re-evaluated after GPU remaps.
    partially_mapped_slots: Vec<usize>,
    /// Pool slots `(slot_idx, gpu_va, total_size, stamp)` whose syntactically
    /// valid descriptor pointed to an unmapped sparse reservation; cleared from
    /// `invalid_map` only when their own L0 VA range is remapped.
    unmapped_sparse_slots: Vec<(usize, u64, u64, VaMappingStamp)>,
    /// Persistent `(slot_idx, texture)` snapshot for direct-from-pool bindless arrays.
    ///
    /// Dense and unordered after incremental `swap_remove`/`push` updates so
    /// multiple shaders/targets/stages reuse one pool scan per modification
    /// sequence with zero allocations or `Arc::clone`s.
    direct_populated: Vec<(i32, Arc<Texture<R>>)>,
    /// Dense `slot_idx -> pos` index into `direct_populated` (`u32::MAX` when
    /// absent), enabling O(1) lookup, replacement, `swap_remove`, and `push`.
    direct_slot_to_pos: Vec<u32>,
    /// Bitmask of host [`Target`]s (`direct_target_bit`) ever requested by a
    /// direct-from-pool bindless array on this pool.
    ///
    /// Unwanted targets (e.g. transient `TextureBuffer`, `Texture3D`, or MSAA
    /// descriptors when only 2D bindless arrays are active) are skipped during
    /// direct scans and empty-slot invalidations without dirtying
    /// `direct_dirty_bitmap` or calling `resolve_direct_slot`.
    direct_wanted_targets_mask: u16,
    /// Bitset of slots currently deferred in [`Self::direct_deferred_slots`]
    /// with their guest descriptor words cached in `descriptor_cache[idx]`, so
    /// sibling 512B writes in [`Self::invalidate_range_impl`] and
    /// [`Self::invalidate_volatile_slot_words_filtered`] do not re-dirty
    /// unchanged deferred slots into `direct_dirty_bitmap`.
    direct_deferred_map: Vec<u64>,
    /// Deferred dirty slot IDs partitioned by the 5 disjoint target groups
    /// (`DIRECT_DEFERRED_GROUP_MASKS`), avoiding re-scanning non-active target
    /// slots on every incremental direct scan.
    direct_deferred_slots: [Vec<u32>; DIRECT_DEFERRED_GROUP_COUNT],
    /// Bitmask of host [`Target`]s that have dirty slots queued in
    /// [`Self::direct_deferred_slots`] because the last direct scan did not
    /// request those targets, so they resolve lazily once a shader binds an
    /// array of that target.
    direct_deferred_targets_mask: u16,
    /// Pool `modified_sequence_number` at which `direct_populated` was built.
    direct_populated_seq: i32,
    /// Exclusive upper slot bound for which `direct_populated` was scanned.
    direct_populated_limit: usize,
    /// `direct_bindless_oob_dispose_gen()` when `direct_populated` was last validated.
    direct_populated_inv_gen: u64,
    /// Deduplicated bitset of pool slots dirtied since `direct_populated_seq`
    /// for O(dirty words) incremental direct-pool updates without overflowing
    /// into full rescans on large bursts.
    direct_dirty_bitmap: Vec<u64>,
    /// 2-level summary bitset (1 bit per 64-slot word in `direct_dirty_bitmap`)
    /// so `scan_populated_direct_ref` skips zero regions in O(dirty words).
    direct_dirty_summary: Vec<u64>,
    /// Fast summary flag indicating whether any bit is set in `direct_dirty_bitmap`.
    direct_dirty_any: bool,
    /// Set only when `direct_populated` has not been built yet, was disposed,
    /// or gained a new target bit in `direct_wanted_targets_mask`.
    direct_dirty_full_rebuild: bool,
    /// Bounded log of the updates applied to `direct_populated`, enabling
    /// direct-bindless `CachedArrayEntry` instances to patch only changed slots in
    /// O(changed) instead of rescanning all 3,500+ textures across 6-10 descriptor
    /// arrays.
    direct_deltas: SlotDeltas,
    /// Compact 64-entry `(mod_seq, slot_bucket_mask)` ring for bloom-filtered
    /// `L15TexCache` and `SettledStageCache` invalidation.
    slot_bloom: SlotBloomRing,
    /// Reused by [`Self::sync_with_cache`] for the textures that left their slot.
    sync_removed: Vec<(i32, Arc<Texture<R>>)>,
    /// Reused by [`Self::sync_with_cache`] for the removed textures that the
    /// texture cache should keep.
    sync_lift_batch: Vec<Arc<Texture<R>>>,
    /// Reused scratch buffer for draining [`TexturePoolInvalidator::drain_host_swaps`].
    host_swap_scratch: Vec<i32>,
    /// Reusable 32 KiB scratch buffer for bulk descriptor reads during direct scans.
    direct_chunk_buf: Vec<u8>,
    /// Reusable 4 KiB scratch buffer for [`Self::invalidate_range_impl`]
    /// fallback reads, avoiding per-call stack zeroing on the backing fast path.
    sync_chunk_buf: Vec<u8>,
    /// Textures that recently seen descriptors were resolved to.
    recent_descriptors: RecentDescriptors<R>,
    /// Compact per-slot hot metadata (clean dirty-gen + last-touched frame/seq)
    /// indexed in parallel with `pool.items()` for [`Self::get_presynced_entry`].
    slot_meta: Vec<PoolSlotHotMeta>,
    /// Per-slot monotonic version counter (`0` = empty/unpopulated/disposed,
    /// non-zero bumped on every install/clear/invalidation/remap) enabling O(1)
    /// validation of L2 resolved-descriptor caches without touching `pool.items()`.
    slot_versions: Vec<u32>,
    /// Per-512-byte (16-descriptor) sub-page content hash (`0` = unhashed/dirty)
    /// used by [`Self::invalidate_range_impl`] to skip unchanged sub-pages in
    /// O(1) when guest memory writes modify a subset of slots on a 4 KiB page.
    page_hashes: Vec<u64>,
    /// Per-4 KiB (128-descriptor) whole-page content hash (`0` = unhashed/dirty)
    /// checked before sub-page hashing in [`Self::invalidate_range_impl`] so
    /// unchanged non-volatile pages skip in one hash call without copying guest RAM.
    full_page_hashes: Vec<u64>,
    /// Contiguous flat-slab storage for lazily allocated volatile-page shadows.
    ///
    /// Each 4 KiB page holds 128 × 32-byte TIC descriptors so
    /// [`Self::invalidate_range_impl`] diffs volatile pages in one contiguous
    /// 256-bit AVX2 (or scalar) pass without memcpy and
    /// [`Self::validate_volatile_slot_cold`] checks single slots in 2 cache lines.
    volatile_shadows: VolatileShadowSlab,
    /// `cpu_remap_generation()`-stamped per-4 KiB-page host backing pointer
    /// cache avoiding repeated `translate_to_backing_pa` calls on volatile
    /// sweeps and single-slot lazy checks while staying 100% sound across
    /// `svcMapMemory`/`svcUnmapMemory`.
    backing_pages: BackingPageCache,
    /// Compact 1-bit-per-4 KiB-page volatile mask checked before
    /// `volatile_page_checked_gen` and `slot_checked_gen` so non-volatile pages
    /// short-circuit in L1 cache without touching larger tracking arrays.
    volatile_page_bits: Vec<u64>,
    /// Monotonic counter bumped whenever any 4 KiB pool page promotes from
    /// non-volatile to volatile so L1.5 caches re-tag affected entries before
    /// skipping non-volatile clean-bit invalidations across pool barriers.
    volatile_promote_gen: u64,
    /// Per-4 KiB pool page `guest_pool_barrier_gen` at which that volatile page
    /// was last full-swept (`u64::MAX` for non-volatile pages).
    volatile_page_checked_gen: Vec<u64>,
    /// Per-4 KiB pool page count of consecutive unchanged volatile sweeps
    /// (`>= VOLATILE_DEMOTE_UNCHANGED_SWEEPS` plus frame-gated cold hysteresis
    /// triggers race-free batch demotion back to OS write protection).
    volatile_unchanged_sweeps: Vec<u8>,
    /// Per-4 KiB pool page presented frame number when that volatile page was
    /// last promoted or observed to change.
    volatile_last_changed_frame: Vec<u32>,
    /// Per-4 KiB pool page presented frame number at which it was last demoted
    /// back to OS write protection (`VOLATILE_FRAME_NONE` when not pending
    /// hasty-repromotion tracking).
    volatile_demoted_frame: Vec<u32>,
    /// Per-4 KiB pool page count of hasty demotions (re-promoted within
    /// `VOLATILE_HASTY_REPROMOTE_WINDOW_FRAMES`), exponentially doubling the
    /// minimum cold frame window (`4 << count.min(2)` = `4 / 8 / 16` frames).
    volatile_hasty_demotions: Vec<u8>,
    /// Current 31-bit epoch for compacted `slot_checked_gen` entries.
    slot_checked_epoch: u32,
    /// Lazily allocated compact 32-bit `guest_pool_barrier_gen` stamp (within
    /// `slot_checked_epoch`; `0` = unchecked) at which an individual 32-byte TIC
    /// slot on a volatile page was last validated via
    /// [`Self::validate_slot_volatile`] or [`Self::validate_slot_volatile_synced`].
    slot_checked_gen: Vec<u32>,
    /// Last `guest_tex_pool_barrier_gen` swept by [`Self::sync_volatile_for_direct`]
    /// or [`Self::scan_populated_direct_ref`] for pages `0..last_direct_vol_pages`.
    last_direct_vol_gen: u64,
    /// Exclusive upper page bound already swept at `last_direct_vol_gen`.
    last_direct_vol_pages: usize,
    /// 1-in-64 sampling counter for [`TP_SYNC_LAZY_VOL_NS`] diagnostic timers.
    lazy_vol_diag_tick: u32,
    /// Last presented frame number at which a full volatile-page GC sweep ran
    /// (ensures overwritten unused slots drop dead textures periodically).
    last_full_volatile_sweep_frame: u64,
    /// Last presented frame number at which a volatile-page demotion check ran
    /// (caps `sync_volatile_for_direct` demotion checks to at most once per
    /// frame so mid-frame draws stay syscall-free without starving demotion).
    last_demote_check_frame: u64,
    /// Last presented frame number at which clean-check decay ran on `pool`.
    last_clean_check_frame: u64,
    /// Test-only counter of in-place `sync_volatile_for_direct` sweeps handled
    /// without falling back to `sync_with_cache_capped`.
    #[cfg(test)]
    fast_vol_direct_inplace_hits: u64,
    /// Test-only counter of precise-volatile sub-range fast syncs handled
    /// without falling back to `sync_with_cache_capped`.
    #[cfg(test)]
    fast_precise_vol_hits: u64,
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
        let summary_words = words.div_ceil(64);
        let subpages = count.div_ceil(16);
        let full_pages = count.div_ceil(128);
        let full_page_words = full_pages.div_ceil(64);
        Self {
            pool: Pool::new_with_volatile_threshold(
                context,
                physical_memory,
                address,
                maximum_id,
                Some(TEXTURE_POOL_VOLATILE_THRESHOLD),
            ),
            invalid_map: vec![0u64; words],
            direct_suppressed_map: vec![0u64; words],
            suppressed_retries: SuppressedRetries::default(),
            invalidator: Arc::new(TexturePoolInvalidator::default()),
            last_remap_gen: 0,
            partially_mapped_slots: Vec::new(),
            unmapped_sparse_slots: Vec::new(),
            direct_populated: Vec::new(),
            direct_slot_to_pos: vec![u32::MAX; count],
            direct_wanted_targets_mask: 0,
            direct_deferred_map: vec![0u64; words],
            direct_deferred_slots: [const { Vec::new() }; DIRECT_DEFERRED_GROUP_COUNT],
            direct_deferred_targets_mask: 0,
            direct_populated_seq: i32::MIN,
            direct_populated_limit: 0,
            direct_populated_inv_gen: 0,
            direct_dirty_bitmap: vec![0u64; words],
            direct_dirty_summary: vec![0u64; summary_words],
            direct_dirty_any: false,
            direct_dirty_full_rebuild: true,
            direct_deltas: SlotDeltas::new(i32::MAX),
            slot_bloom: SlotBloomRing::new(0),
            sync_removed: Vec::new(),
            sync_lift_batch: Vec::new(),
            host_swap_scratch: Vec::new(),
            direct_chunk_buf: Vec::new(),
            sync_chunk_buf: Vec::new(),
            recent_descriptors: RecentDescriptors::new(),
            slot_meta: vec![PoolSlotHotMeta::RESET; count],
            slot_versions: vec![0u32; count],
            page_hashes: vec![0u64; subpages],
            full_page_hashes: vec![0u64; full_pages],
            volatile_shadows: VolatileShadowSlab::new(full_pages),
            backing_pages: BackingPageCache::new(full_pages, address),
            volatile_page_bits: vec![0u64; full_page_words],
            volatile_promote_gen: 0,
            volatile_page_checked_gen: vec![u64::MAX; full_pages],
            volatile_unchanged_sweeps: vec![0u8; full_pages],
            volatile_last_changed_frame: vec![0u32; full_pages],
            volatile_demoted_frame: vec![VOLATILE_FRAME_NONE; full_pages],
            volatile_hasty_demotions: vec![0u8; full_pages],
            slot_checked_epoch: 0,
            slot_checked_gen: Vec::new(),
            last_direct_vol_gen: 0,
            last_direct_vol_pages: 0,
            lazy_vol_diag_tick: 0,
            last_full_volatile_sweep_frame: 0,
            last_demote_check_frame: u64::MAX,
            last_clean_check_frame: 0,
            #[cfg(test)]
            fast_vol_direct_inplace_hits: 0,
            #[cfg(test)]
            fast_precise_vol_hits: 0,
            cache_timestamp: 0,
        }
    }

    #[inline]
    fn is_invalid_slot(&self, idx: usize) -> bool {
        let word = idx >> 6;
        word < self.invalid_map.len() && ((self.invalid_map[word] >> (idx & 63)) & 1) != 0
    }

    /// Returns `true` if `id` is in bounds and cached as a known-invalid/empty
    /// descriptor slot with no live texture, letting callers skip slow
    /// descriptor lookups.
    #[inline]
    #[must_use]
    pub fn is_known_invalid_slot(&self, id: usize) -> bool {
        self.pool.items().get(id).is_some_and(Option::is_none) && self.is_invalid_slot(id)
    }

    #[inline]
    fn clear_page_hash(&mut self, idx: usize) {
        let subpage = idx >> 4;
        if let Some(slot) = self.page_hashes.get_mut(subpage) {
            *slot = 0;
        }
        let full_page = idx >> 7;
        if let Some(slot) = self.full_page_hashes.get_mut(full_page) {
            *slot = 0;
        }
    }

    #[inline]
    fn update_volatile_shadow_slot(&mut self, idx: usize, words: &[u64; 4]) {
        let full_page = idx >> 7;
        if let Some(shadow) = self.volatile_shadows.get_mut(full_page) {
            let base = (idx & 127) * 4;
            shadow[base..base + 4].copy_from_slice(words);
        } else {
            self.clear_page_hash(idx);
        }
    }

    /// Updates an already-allocated volatile shadow slot in-place when
    /// `descriptor_cache[idx]` is populated so subsequent page diffs never
    /// observe drift without clearing `page_hashes` / `full_page_hashes`.
    #[inline]
    fn sync_volatile_shadow_slot(&mut self, idx: usize, words: &[u64; 4]) {
        let full_page = idx >> 7;
        if let Some(shadow) = self.volatile_shadows.get_mut(full_page) {
            let base = (idx & 127) * 4;
            shadow[base..base + 4].copy_from_slice(words);
        }
    }

    #[inline]
    fn set_invalid_slot(&mut self, idx: usize) {
        let word = idx >> 6;
        if let Some(bits) = self.invalid_map.get_mut(word) {
            *bits |= 1u64 << (idx & 63);
        }
    }

    #[inline]
    fn volatile_page_bit_is_set(bits: &[u64], page_idx: usize) -> bool {
        let word = page_idx >> 6;
        word < bits.len() && ((bits[word] >> (page_idx & 63)) & 1) != 0
    }

    #[inline]
    fn is_volatile_page_bit_set(&self, page_idx: usize) -> bool {
        Self::volatile_page_bit_is_set(&self.volatile_page_bits, page_idx)
    }

    #[inline]
    fn set_volatile_page_bit(bits: &mut [u64], page_idx: usize) {
        let word = page_idx >> 6;
        if let Some(slot) = bits.get_mut(word) {
            *slot |= 1u64 << (page_idx & 63);
        }
    }

    #[inline]
    fn clear_volatile_page_bit(bits: &mut [u64], page_idx: usize) {
        let word = page_idx >> 6;
        if let Some(slot) = bits.get_mut(word) {
            *slot &= !(1u64 << (page_idx & 63));
        }
    }

    #[inline]
    fn set_invalid_slot_with_descriptor(&mut self, idx: usize, descriptor: TextureDescriptor) {
        self.set_invalid_slot(idx);
        self.pool.descriptor_cache_mut()[idx] = descriptor;
        self.sync_volatile_shadow_slot(idx, &descriptor_words(&descriptor));
        if idx < self.slot_checked_gen.len() {
            let (epoch, low_gen) =
                compact_vol_gen(self.pool.context().guest_tex_pool_barrier_gen());
            if self.slot_checked_epoch == epoch {
                self.slot_checked_gen[idx] = low_gen;
            }
        }
    }

    /// Marks an empty all-zero TIC slot invalid directly without invoking
    /// `resolve_slot_from_descriptor`, keeping `descriptor_cache`, any active
    /// volatile shadow, and `slot_checked_gen` synchronized.
    #[inline]
    fn set_invalid_slot_zero(&mut self, idx: usize, pre_read_vol_gen: Option<(u32, u32)>) {
        self.set_invalid_slot(idx);
        self.pool.descriptor_cache_mut()[idx] = TextureDescriptor::default();
        self.sync_volatile_shadow_slot(idx, &[0u64; 4]);
        if let Some((epoch, low_gen)) = pre_read_vol_gen {
            if self.slot_checked_epoch == epoch && idx < self.slot_checked_gen.len() {
                self.slot_checked_gen[idx] = low_gen;
            }
        }
    }

    /// Batch-marks an aligned 64-slot all-zero word (`base_slot..base_slot + 64`)
    /// invalid when every slot in the word has `items()[s].is_none()` and raw
    /// guest memory is all zeros.
    #[inline]
    fn mark_invalid_zero_word(
        &mut self,
        word: usize,
        base_slot: usize,
        pre_read_vol_gen: Option<(u32, u32)>,
    ) {
        self.invalid_map[word] = u64::MAX;
        self.pool.descriptor_cache_mut()[base_slot..base_slot + 64]
            .fill(TextureDescriptor::default());
        let full_page = base_slot >> 7;
        if let Some(shadow) = self.volatile_shadows.get_mut(full_page) {
            let base = (base_slot & 127) * 4;
            shadow[base..base + 256].fill(0);
        }
        if let Some((epoch, low_gen)) = pre_read_vol_gen {
            if self.slot_checked_epoch == epoch && base_slot < self.slot_checked_gen.len() {
                let end = (base_slot + 64).min(self.slot_checked_gen.len());
                self.slot_checked_gen[base_slot..end].fill(low_gen);
            }
        }
    }

    #[inline]
    fn clear_invalid_slot(invalid_map: &mut [u64], idx: usize) {
        let word = idx >> 6;
        if let Some(bits) = invalid_map.get_mut(word) {
            *bits &= !(1u64 << (idx & 63));
        }
    }

    #[inline]
    fn is_direct_suppressed_slot(map: &[u64], idx: usize) -> bool {
        let word = idx >> 6;
        word < map.len() && ((map[word] >> (idx & 63)) & 1) != 0
    }

    #[inline]
    fn set_direct_suppressed_slot(map: &mut [u64], idx: usize) {
        let word = idx >> 6;
        if let Some(bits) = map.get_mut(word) {
            *bits |= 1u64 << (idx & 63);
        }
    }

    #[inline]
    fn clear_direct_suppressed_slot(map: &mut [u64], idx: usize) {
        let word = idx >> 6;
        if let Some(bits) = map.get_mut(word) {
            *bits &= !(1u64 << (idx & 63));
        }
    }

    #[inline]
    fn is_direct_deferred_slot(map: &[u64], idx: usize) -> bool {
        let word = idx >> 6;
        word < map.len() && ((map[word] >> (idx & 63)) & 1) != 0
    }

    #[inline]
    fn set_direct_deferred_slot(map: &mut [u64], idx: usize) {
        let word = idx >> 6;
        if let Some(bits) = map.get_mut(word) {
            *bits |= 1u64 << (idx & 63);
        }
    }

    #[inline]
    fn clear_direct_deferred_slot(map: &mut [u64], idx: usize) {
        let word = idx >> 6;
        if let Some(bits) = map.get_mut(word) {
            *bits &= !(1u64 << (idx & 63));
        }
    }

    /// Pool base address.
    #[must_use]
    pub const fn address(&self) -> u64 {
        self.pool.address()
    }

    /// Unique monotonic generation for this texture pool instance.
    #[inline]
    #[must_use]
    pub const fn pool_gen(&self) -> u64 {
        self.pool.pool_gen()
    }

    /// Relaxed check of whether the underlying tracking handle has dirty writes.
    #[inline]
    #[must_use]
    pub fn is_dirty_relaxed(&self) -> bool {
        self.pool.is_dirty_relaxed()
    }

    /// Whether any 4 KiB page in this texture pool is currently volatile.
    #[inline]
    #[must_use]
    pub const fn has_volatile_pages(&self) -> bool {
        self.pool.has_volatile_pages()
    }

    /// Whether the 4 KiB pool page holding descriptor slot `id` (`id >> 7`) is
    /// currently volatile.
    #[inline]
    #[must_use]
    pub fn is_slot_on_volatile_page(&self, id: i32) -> bool {
        self.is_volatile_page_bit_set((id as u32 as usize) >> 7)
    }

    /// Monotonic generation bumped whenever any 4 KiB page in this pool
    /// promotes from non-volatile to volatile.
    #[inline]
    #[must_use]
    pub const fn volatile_promote_gen(&self) -> u64 {
        self.volatile_promote_gen
    }

    /// Whether volatile pages in this pool need re-checking for `volatile_gen`.
    #[inline]
    #[must_use]
    pub fn needs_volatile_sync(&self, volatile_gen: u64) -> bool {
        self.pool.needs_volatile_sync(volatile_gen)
    }

    /// Whether the periodic background full-pool volatile GC sweep is due for
    /// `cur_frame` (every [`VOLATILE_GC_INTERVAL_FRAMES`] presented frames).
    #[inline]
    const fn is_volatile_gc_due(&self, cur_frame: u64) -> bool {
        cur_frame != 0
            && (self.last_full_volatile_sweep_frame == 0
                || cur_frame.saturating_sub(self.last_full_volatile_sweep_frame)
                    >= VOLATILE_GC_INTERVAL_FRAMES)
    }

    /// Whether [`Self::check_modified`] has eager synchronization work to run
    /// (a non-volatile write fault, a targeted precise volatile write, or the
    /// periodic full-pool volatile GC sweep).
    ///
    /// Within the GC interval, advancing `guest_pool_barrier_gen` does NOT
    /// trigger an eager full volatile sweep: single-slot and indirect-array
    /// paths validate only the 1 accessed volatile page lazily via
    /// [`Self::validate_slot_volatile`], while direct-from-pool bindless arrays
    /// sweep volatile pages on demand via [`Self::sync_volatile_for_direct`].
    #[inline]
    #[must_use]
    pub fn needs_eager_sync(&self, cur_frame: u64) -> bool {
        self.pool.needs_non_volatile_sync()
            || (self.pool.has_volatile_pages() && self.is_volatile_gc_due(cur_frame))
    }

    /// Synchronize the internal `BackingPageCache` with
    /// `PhysicalMemory::cpu_remap_generation()` once per commit batch,
    /// returning whether cached backing pointers are active.
    #[inline]
    pub fn prepare_backing_pages(&mut self) -> bool {
        self.backing_pages
            .sync_generation(self.pool.physical_memory())
    }

    /// Lock-free check of whether the internal `BackingPageCache` is already
    /// synchronized for `cur_cpu_remap_gen`, allowing batch callers to pre-seed
    /// `backing_cache_enabled = Some(true)` and stay on the inline 4-word XOR
    /// fast path without entering `validate_volatile_slot_cold`.
    #[inline]
    #[must_use]
    pub const fn fast_backing_cache_enabled(&self, cur_cpu_remap_gen: u64) -> Option<bool> {
        if cur_cpu_remap_gen != 0 && self.backing_pages.cached_cpu_remap_gen == cur_cpu_remap_gen {
            Some(true)
        } else {
            None
        }
    }

    /// Read-only fast empty-slot check for already-synced pools (used by
    /// `SettledStage::validate_and_revalidate`). Returns `true` when `id` is out
    /// of range or confirmed empty/invalid with no cached texture.
    #[inline]
    #[must_use]
    pub fn is_slot_empty_fast(&self, id: i32) -> bool {
        if !self.pool.is_valid_id(id) {
            return true;
        }
        let idx = id as usize;
        self.pool.items()[idx].is_none() && self.is_invalid_slot(idx)
    }

    /// Whether slot `id` is either on a non-volatile page or already validated
    /// for `volatile_gen` (via page sweep or single-slot validation).
    #[inline]
    #[must_use]
    pub fn is_slot_volatile_checked(&self, id: i32, volatile_gen: u64) -> bool {
        let idx = id as u32 as usize;
        let page_idx = idx >> 7;
        if !self.is_volatile_page_bit_set(page_idx) {
            return true;
        }
        if self.volatile_page_checked_gen[page_idx] >= volatile_gen {
            return true;
        }
        let (epoch, low_gen) = compact_vol_gen(volatile_gen);
        self.slot_checked_epoch == epoch
            && idx < self.slot_checked_gen.len()
            && self.slot_checked_gen[idx] >= low_gen
    }

    /// Whether volatile pages covering `[0, elem_count)` need re-checking for
    /// `volatile_gen` before evaluating a direct-from-pool bindless array.
    #[inline]
    #[must_use]
    pub fn needs_volatile_sync_for_direct(&self, volatile_gen: u64, elem_count: usize) -> bool {
        if !self.pool.needs_volatile_sync(volatile_gen) {
            return false;
        }
        let cap_pages = elem_count.min(self.pool.items().len()).div_ceil(128);
        if cap_pages == 0 {
            return false;
        }
        !(self.last_direct_vol_gen == volatile_gen && self.last_direct_vol_pages >= cap_pages)
    }

    /// Fast in-place shadow-vs-backing sweep over volatile pages in
    /// `0..cap_pages` for intra-frame [`Self::sync_volatile_for_direct`] calls.
    ///
    /// Handles BOTH unchanged AND changed volatile pages directly via
    /// `backing_pages` + [`diff_volatile_page`] +
    /// [`Self::invalidate_volatile_slot_words_filtered`] without taking/restoring
    /// the 17 `RefCell` fields or acquiring `MultiRegionHandle` in
    /// [`Self::sync_with_cache_capped`]. Returns `None` only when non-volatile
    /// sync, pending cross-thread invalidations, once-per-frame demotion,
    /// periodic volatile GC, or an unshadowed volatile page requires fallback.
    fn try_fast_sync_volatile_in_place(
        &mut self,
        volatile_gen: u64,
        cap_pages: usize,
        cur_frame: u64,
        cache: &mut TextureCache<R>,
    ) -> Option<bool> {
        if self.pool.needs_non_volatile_sync()
            || cur_frame != self.last_demote_check_frame
            || cur_frame != self.last_clean_check_frame
            || self.is_volatile_gc_due(cur_frame)
        {
            return None;
        }
        let prev_mod_seq = self.pool.modified_sequence_number();
        if self.invalidator.has_pending_non_remap() {
            if self.invalidator.has_pending() {
                self.process_invalidations(cache);
            }
            if self.invalidator.has_pending_disposed() {
                self.process_disposed();
            }
            if self.invalidator.has_pending_host_swaps() {
                self.process_host_swaps();
            }
        }
        let page_limit = cap_pages
            .min(self.volatile_page_checked_gen.len())
            .min(self.volatile_shadows.len());
        let total_pages = (self.pool.size() as usize).div_ceil(4096);
        if page_limit < cap_pages.min(total_pages) && self.pool.is_page_volatile(page_limit) {
            return None;
        }
        let t_sync = tp_diag_enabled().then(std::time::Instant::now);
        let word_limit = page_limit.div_ceil(64).min(self.volatile_page_bits.len());
        let backing_cache_enabled = self
            .backing_pages
            .sync_generation(self.pool.physical_memory());
        let pool_addr = self.pool.address();
        let cur_frame_u32 = cur_frame as u32;
        let mut changed_slots = [0u8; 128];
        let mut any_changed = false;
        let mut changed_slot_bloom = 0u64;
        let mut zero_removed_slots: Vec<i32> = Vec::new();

        for w in 0..word_limit {
            let mut bits = self.volatile_page_bits[w];
            let base = w << 6;
            while bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let p = base | bit;
                if p >= page_limit {
                    break;
                }
                if self.volatile_page_checked_gen[p] >= volatile_gen {
                    continue;
                }
                let changed_count = {
                    let Some(shadow) = self.volatile_shadows.get_mut(p) else {
                        self.finalize_sync_changes(cache);
                        if any_changed {
                            self.pool.bump_modified_sequence();
                            let new_seq = self.pool.modified_sequence_number();
                            self.slot_bloom.push(new_seq, changed_slot_bloom);
                            self.apply_direct_zero_removals(
                                &zero_removed_slots,
                                new_seq,
                                prev_mod_seq,
                            );
                        }
                        return None;
                    };
                    let page_addr = pool_addr + (p as u64) * 4096;
                    // SAFETY: `self.pool.physical_memory()` owns the linear DRAM
                    // backing view cached in `self.backing_pages`, which was just
                    // synchronized via `sync_generation` above.
                    let backing_count = unsafe {
                        self.backing_pages.with_page_synced(
                            self.pool.physical_memory(),
                            p,
                            page_addr,
                            backing_cache_enabled,
                            |guest_arr| diff_volatile_page(guest_arr, shadow, &mut changed_slots),
                        )
                    };
                    backing_count.unwrap_or_else(|| {
                        if self.sync_chunk_buf.len() < 4096 {
                            self.sync_chunk_buf.resize(4096, 0);
                        }
                        self.pool
                            .physical_memory()
                            .read_bytes(page_addr, &mut self.sync_chunk_buf[..4096]);
                        <&[u8; 4096]>::try_from(&self.sync_chunk_buf[..4096]).map_or(
                            0,
                            |bytes_arr| {
                                diff_volatile_page_bytes(bytes_arr, shadow, &mut changed_slots)
                            },
                        )
                    })
                };

                self.volatile_page_checked_gen[p] = volatile_gen;
                if changed_count == 0 {
                    if let Some(cnt) = self.volatile_unchanged_sweeps.get_mut(p) {
                        *cnt = cnt.saturating_add(1);
                    }
                } else {
                    if let Some(cnt) = self.volatile_unchanged_sweeps.get_mut(p) {
                        *cnt = 0;
                    }
                    if let Some(last_f) = self.volatile_last_changed_frame.get_mut(p) {
                        *last_f = cur_frame_u32;
                    }
                    let base_id = p << 7;
                    for &slot_u8 in &changed_slots[..changed_count] {
                        let slot = usize::from(slot_u8);
                        let idx = base_id + slot;
                        let words = self.volatile_shadows.get(p).map_or([0u64; 4], |shadow| {
                            let sb = slot * 4;
                            [shadow[sb], shadow[sb + 1], shadow[sb + 2], shadow[sb + 3]]
                        });
                        let mut zero_removed = false;
                        if self.invalidate_volatile_slot_words_inner(
                            idx,
                            words,
                            true,
                            true,
                            Some(&mut zero_removed),
                            cache,
                        ) {
                            any_changed = true;
                            changed_slot_bloom |= 1u64 << (idx & 63);
                            if zero_removed {
                                zero_removed_slots.push(idx as i32);
                            }
                        }
                    }
                }
            }
        }

        self.finalize_sync_changes(cache);
        if any_changed {
            self.pool.bump_modified_sequence();
            let new_seq = self.pool.modified_sequence_number();
            self.slot_bloom.push(new_seq, changed_slot_bloom);
            self.apply_direct_zero_removals(&zero_removed_slots, new_seq, prev_mod_seq);
        }
        let ctx_seq = self.pool.context().sequence_number();
        if self.pool.sequence_number() != ctx_seq {
            self.pool.set_sequence_number(ctx_seq);
        }
        if self.last_direct_vol_gen == volatile_gen {
            self.last_direct_vol_pages = self.last_direct_vol_pages.max(cap_pages);
        } else {
            self.last_direct_vol_gen = volatile_gen;
            self.last_direct_vol_pages = cap_pages;
        }
        #[cfg(test)]
        {
            self.fast_vol_direct_inplace_hits += 1;
        }
        if let Some(t0) = t_sync {
            let ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
            TP_SYNC_VOL_DIR_CNT.fetch_add(1, AtomicOrdering::Relaxed);
            TP_SYNC_VOL_DIR_NS.fetch_add(ns, AtomicOrdering::Relaxed);
        }
        Some(any_changed || self.pool.modified_sequence_number() != prev_mod_seq)
    }

    /// Fast sub-range precise sync for DMA/I2M/2D/software writes that hit
    /// volatile OR non-volatile pool pages when no OS write faults or volatile
    /// GC sweep are pending. Diffs ONLY the exact written 32B slots via
    /// `backing_pages` against `volatile_shadows` (volatile pages) or
    /// `pool.descriptor_cache()` (non-volatile pages, clearing only
    /// `full_page_hashes[page_idx]` and `page_hashes[cur >> 4]` on change)
    /// without `MultiRegionHandle`, `mprotect`, or 128-slot page scans.
    fn try_sync_precise_volatile_fast(
        &mut self,
        cur_frame: u64,
        cache: &mut TextureCache<R>,
    ) -> bool {
        let vol_gc_due = self.pool.has_volatile_pages() && self.is_volatile_gc_due(cur_frame);
        if !self.pool.has_precise_volatile_writes() || self.pool.is_dirty_relaxed() || vol_gc_due {
            return false;
        }
        let mut ranges = [(0u32, 0u16); PRECISE_VOLATILE_RANGE_CAP];
        let Some(range_count) = self.pool.try_drain_precise_volatile_ranges(&mut ranges) else {
            return false;
        };
        if range_count == 0 {
            return true;
        }
        let t_sync = tp_diag_enabled().then(std::time::Instant::now);
        let backing_cache_enabled = self
            .backing_pages
            .sync_generation(self.pool.physical_memory());
        let pool_addr = self.pool.address();
        let item_count = self.pool.items().len();
        let cur_frame_u32 = cur_frame as u32;
        let prev_mod_seq = self.pool.modified_sequence_number();
        let mut any_changed = false;
        let mut changed_slot_bloom = 0u64;
        let mut zero_removed_slots: Vec<i32> = Vec::new();

        for &(start_slot, slot_count) in &ranges[..range_count] {
            let start = start_slot as usize;
            let end = start
                .saturating_add(usize::from(slot_count))
                .min(item_count);
            let mut idx = start;
            while idx < end {
                let page_idx = idx >> 7;
                let has_shadow = self.volatile_shadows.has_page(page_idx);
                if has_shadow || self.pool.is_page_volatile(page_idx) {
                    if let Some(cnt) = self.volatile_unchanged_sweeps.get_mut(page_idx) {
                        *cnt = 0;
                    }
                    if let Some(last_f) = self.volatile_last_changed_frame.get_mut(page_idx) {
                        *last_f = cur_frame_u32;
                    }
                }
                let page_end = ((page_idx + 1) << 7).min(end);
                let page_addr = pool_addr + (page_idx as u64) * 4096;
                let mut cur = idx;
                while cur < page_end {
                    let slot_word_base = (cur & 127) * 4;
                    // SAFETY: `self.pool.physical_memory()` owns the linear DRAM
                    // backing view cached in `self.backing_pages`, which was just
                    // synchronized via `sync_generation` above.
                    let words = unsafe {
                        self.backing_pages.with_page_synced(
                            self.pool.physical_memory(),
                            page_idx,
                            page_addr,
                            backing_cache_enabled,
                            |guest_page| {
                                [
                                    u64::from_le(
                                        guest_page[slot_word_base].load(AtomicOrdering::Relaxed),
                                    ),
                                    u64::from_le(
                                        guest_page[slot_word_base + 1]
                                            .load(AtomicOrdering::Relaxed),
                                    ),
                                    u64::from_le(
                                        guest_page[slot_word_base + 2]
                                            .load(AtomicOrdering::Relaxed),
                                    ),
                                    u64::from_le(
                                        guest_page[slot_word_base + 3]
                                            .load(AtomicOrdering::Relaxed),
                                    ),
                                ]
                            },
                        )
                    }
                    .unwrap_or_else(|| descriptor_words(&self.pool.get_descriptor(cur as i32)));
                    let unchanged = if let Some(shadow) = self.volatile_shadows.get(page_idx) {
                        ((shadow[slot_word_base] ^ words[0])
                            | (shadow[slot_word_base + 1] ^ words[1])
                            | (shadow[slot_word_base + 2] ^ words[2])
                            | (shadow[slot_word_base + 3] ^ words[3]))
                            == 0
                    } else if self.pool.items()[cur].is_some() {
                        descriptor_words(&self.pool.descriptor_cache()[cur]) == words
                    } else {
                        false
                    };
                    let mut zero_removed = false;
                    if !unchanged
                        && self.invalidate_volatile_slot_words_inner(
                            cur,
                            words,
                            true,
                            true,
                            Some(&mut zero_removed),
                            cache,
                        )
                    {
                        if !has_shadow {
                            if let Some(h) = self.full_page_hashes.get_mut(page_idx) {
                                *h = 0;
                            }
                            if let Some(sh) = self.page_hashes.get_mut(cur >> 4) {
                                *sh = 0;
                            }
                        }
                        any_changed = true;
                        changed_slot_bloom |= 1u64 << (cur & 63);
                        if zero_removed {
                            zero_removed_slots.push(cur as i32);
                        }
                    }
                    cur += 1;
                }
                idx = page_end;
            }
        }
        self.finalize_sync_changes(cache);
        if any_changed {
            self.pool.bump_modified_sequence();
            let new_seq = self.pool.modified_sequence_number();
            self.slot_bloom.push(new_seq, changed_slot_bloom);
            self.apply_direct_zero_removals(&zero_removed_slots, new_seq, prev_mod_seq);
        }
        #[cfg(test)]
        {
            self.fast_precise_vol_hits += 1;
        }
        if let Some(t0) = t_sync {
            TP_SYNC_NONVOL_CNT.fetch_add(1, AtomicOrdering::Relaxed);
            TP_SYNC_NONVOL_NS.fetch_add(
                u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                AtomicOrdering::Relaxed,
            );
        }
        true
    }

    /// Eagerly sweep volatile pool pages covering `[0, elem_count)` for
    /// `volatile_gen` before evaluating a direct-from-pool bindless array
    /// (avoiding scanning trailing transient ring pages past the bindless array).
    ///
    /// Returns `true` if `modified_sequence_number()` advanced.
    #[inline]
    pub fn sync_volatile_for_direct(
        &mut self,
        volatile_gen: u64,
        elem_count: usize,
        cur_frame: u64,
        cache: &mut TextureCache<R>,
    ) -> bool {
        if !self.needs_volatile_sync_for_direct(volatile_gen, elem_count) {
            return false;
        }
        let prev_mod_seq = self.pool.modified_sequence_number();
        let cap_pages = elem_count.min(self.pool.items().len()).div_ceil(128);
        if let Some(modified) =
            self.try_fast_sync_volatile_in_place(volatile_gen, cap_pages, cur_frame, cache)
        {
            return modified;
        }
        let ctx_seq = self.pool.context().sequence_number();
        if self.pool.sequence_number() != ctx_seq {
            self.pool.set_sequence_number(ctx_seq);
        }
        self.sync_with_cache_capped(cache, volatile_gen, cur_frame, true, Some(cap_pages));
        if self.last_direct_vol_gen == volatile_gen {
            self.last_direct_vol_pages = self.last_direct_vol_pages.max(cap_pages);
        } else {
            self.last_direct_vol_gen = volatile_gen;
            self.last_direct_vol_pages = cap_pages;
        }
        self.pool.modified_sequence_number() != prev_mod_seq
    }

    /// Lazily validate the single 32-byte TIC slot `id` when its 4 KiB pool
    /// page is volatile and `volatile_gen` has advanced since that page was
    /// full-swept or that individual slot was last checked.
    ///
    /// Non-volatile pages exit immediately on the compact L1-hot
    /// `volatile_page_bits` bitmap without touching `volatile_page_checked_gen`,
    /// `slot_checked_gen`, or guest DRAM. On a mismatch, ONLY slot `id` is
    /// invalidated and lifted/dropped — never sibling slots sharing the same
    /// 4 KiB page.
    ///
    /// Returns `true` if slot `id`'s cached state changed.
    #[inline]
    pub fn validate_slot_volatile(
        &mut self,
        id: i32,
        volatile_gen: u64,
        cache: &mut TextureCache<R>,
    ) -> bool {
        let idx = id as u32 as usize;
        let page_idx = idx >> 7;
        if !self.is_volatile_page_bit_set(page_idx) {
            return false;
        }
        if self.volatile_page_checked_gen[page_idx] >= volatile_gen {
            return false;
        }
        let (epoch, low_gen) = compact_vol_gen(volatile_gen);
        if self.slot_checked_epoch == epoch
            && idx < self.slot_checked_gen.len()
            && self.slot_checked_gen[idx] >= low_gen
        {
            return false;
        }
        if self.slot_checked_epoch == epoch
            && idx < self.slot_checked_gen.len()
            && self.backing_pages.cached_cpu_remap_gen != 0
            && self.pool.physical_memory().cpu_remap_generation()
                == self.backing_pages.cached_cpu_remap_gen
        {
            if let Some(shadow) = self.volatile_shadows.get(page_idx) {
                // SAFETY: `self.backing_pages.cached_cpu_remap_gen` is non-zero
                // and matches the live `cpu_remap_generation()`, and `self.pool`
                // owns the backing `PhysicalMemory` outliving `&self`.
                if let Some(guest_page) = unsafe { self.backing_pages.cached_page(page_idx) } {
                    let base = (idx & 127) * 4;
                    let diff = (shadow[base]
                        ^ u64::from_le(guest_page[base].load(AtomicOrdering::Relaxed)))
                        | (shadow[base + 1]
                            ^ u64::from_le(guest_page[base + 1].load(AtomicOrdering::Relaxed)))
                        | (shadow[base + 2]
                            ^ u64::from_le(guest_page[base + 2].load(AtomicOrdering::Relaxed)))
                        | (shadow[base + 3]
                            ^ u64::from_le(guest_page[base + 3].load(AtomicOrdering::Relaxed)));
                    if diff == 0 {
                        self.slot_checked_gen[idx] = low_gen;
                        return false;
                    }
                }
            }
        }
        self.validate_volatile_slot_cold(idx, page_idx, volatile_gen, None, cache)
    }

    /// Lazy batch-hoisted variant of [`Self::validate_slot_volatile`] for
    /// callers (such as `TextureBindingsManager::commit_bindings`) that share a
    /// per-commit `backing_cache_enabled: Option<bool>` cell: calls
    /// [`Self::prepare_backing_pages`] ONLY lazily on the first cold volatile
    /// slot check (zero virtual `cpu_remap_generation()` calls on non-volatile
    /// or settled draws).
    #[inline]
    pub fn validate_slot_volatile_synced(
        &mut self,
        id: i32,
        volatile_gen: u64,
        backing_cache_enabled: &mut Option<bool>,
        cache: &mut TextureCache<R>,
    ) -> bool {
        let idx = id as u32 as usize;
        let page_idx = idx >> 7;
        if !self.is_volatile_page_bit_set(page_idx) {
            return false;
        }
        if self.volatile_page_checked_gen[page_idx] >= volatile_gen {
            return false;
        }
        let (epoch, low_gen) = compact_vol_gen(volatile_gen);
        if self.slot_checked_epoch == epoch
            && idx < self.slot_checked_gen.len()
            && self.slot_checked_gen[idx] >= low_gen
        {
            return false;
        }
        if *backing_cache_enabled == Some(true)
            && self.slot_checked_epoch == epoch
            && idx < self.slot_checked_gen.len()
        {
            if let Some(shadow) = self.volatile_shadows.get(page_idx) {
                // SAFETY: `*backing_cache_enabled == Some(true)` guarantees
                // `prepare_backing_pages()` succeeded for this commit, and
                // `self.pool` owns the backing `PhysicalMemory` outliving `&self`.
                if let Some(guest_page) = unsafe { self.backing_pages.cached_page(page_idx) } {
                    let base = (idx & 127) * 4;
                    let diff = (shadow[base]
                        ^ u64::from_le(guest_page[base].load(AtomicOrdering::Relaxed)))
                        | (shadow[base + 1]
                            ^ u64::from_le(guest_page[base + 1].load(AtomicOrdering::Relaxed)))
                        | (shadow[base + 2]
                            ^ u64::from_le(guest_page[base + 2].load(AtomicOrdering::Relaxed)))
                        | (shadow[base + 3]
                            ^ u64::from_le(guest_page[base + 3].load(AtomicOrdering::Relaxed)));
                    if diff == 0 {
                        self.slot_checked_gen[idx] = low_gen;
                        return false;
                    }
                }
            }
        }
        self.validate_volatile_slot_cold(
            idx,
            page_idx,
            volatile_gen,
            Some(backing_cache_enabled),
            cache,
        )
    }

    fn invalidate_volatile_slot_words(
        &mut self,
        idx: usize,
        words: [u64; 4],
        direct_zero_removed: Option<&mut bool>,
        cache: &mut TextureCache<R>,
    ) -> bool {
        self.invalidate_volatile_slot_words_inner(
            idx,
            words,
            false,
            false,
            direct_zero_removed,
            cache,
        )
    }

    fn invalidate_volatile_slot_words_inner(
        &mut self,
        idx: usize,
        words: [u64; 4],
        filter_empty_by_wanted_mask: bool,
        defer_finalize: bool,
        direct_zero_removed: Option<&mut bool>,
        cache: &mut TextureCache<R>,
    ) -> bool {
        let cached_words = descriptor_words(&self.pool.descriptor_cache()[idx]);
        if self.pool.items()[idx].is_some() {
            if cached_words == words {
                Self::clear_invalid_slot(&mut self.invalid_map, idx);
                Self::clear_direct_suppressed_slot(&mut self.direct_suppressed_map, idx);
                Self::clear_direct_deferred_slot(&mut self.direct_deferred_map, idx);
                self.sync_volatile_shadow_slot(idx, &words);
                return false;
            }
            Self::clear_direct_suppressed_slot(&mut self.direct_suppressed_map, idx);
            Self::clear_direct_deferred_slot(&mut self.direct_deferred_map, idx);
            self.update_volatile_shadow_slot(idx, &words);
            let mut mark_direct_dirty = true;
            if let Some(old) = self.pool.items_mut()[idx].take() {
                if words == [0; 4] {
                    self.set_invalid_slot_zero(idx, None);
                    let w = idx >> 6;
                    if w < self.direct_dirty_bitmap.len() {
                        self.direct_dirty_bitmap[w] &= !(1u64 << (idx & 63));
                    }
                    mark_direct_dirty = false;
                    if let Some(flag) = direct_zero_removed {
                        *flag = true;
                    }
                } else {
                    let wanted_mask = self.direct_wanted_targets_mask;
                    let old_wanted = wanted_mask != 0
                        && (wanted_mask & direct_target_bit(old.info().target)) != 0;
                    let new_wanted = wanted_mask != 0 && {
                        let desc = descriptor_from_words(&words);
                        let host_t = descriptor_host_target(&desc);
                        (wanted_mask & direct_target_bit(host_t)) != 0
                            && descriptor_empty_slot_plausible(&desc, host_t)
                    };
                    mark_direct_dirty = old_wanted || new_wanted;
                }
                if defer_finalize {
                    self.sync_removed.push((idx as i32, old));
                } else {
                    self.slot_meta[idx] = PoolSlotHotMeta::RESET;
                    self.bump_slot_version(idx);
                    TP_DROP_DESCRIPTOR_CNT.fetch_add(1, AtomicOrdering::Relaxed);
                    if !old.is_disposed() {
                        let pool_addr = self.pool.address();
                        let id_i32 = idx as i32;
                        let is_lifted = (old.has_one_reference() || old.cache_node().is_some())
                            && !old.is_sparse_virtual()
                            && !old.changed_mapping()
                            && !old.is_buffer_texture()
                            && (!old.has_tracking_dirty_fast() || !old.check_modified(false));
                        let is_tbo_lifted = old.has_one_reference()
                            && old.is_buffer_texture()
                            && !old.is_view()
                            && !old.is_sparse_virtual()
                            && !old.changed_mapping();
                        if is_lifted {
                            cache.lift_batch_preserving_age(std::slice::from_ref(&old));
                        } else if is_tbo_lifted {
                            cache.lift_tbo(&old);
                        } else if old.is_sparse_virtual() && old.has_one_reference() {
                            cache.lift_sparse(&old);
                        }
                        if old.decrement_pool_reference_from_pool_sync(pool_addr, id_i32) {
                            cache.remove_texture_from_cache(&old);
                        }
                    }
                }
            }
            if mark_direct_dirty {
                self.note_direct_dirty_slot(idx);
            }
            true
        } else if words == [0; 4] {
            if cached_words != words {
                Self::clear_direct_suppressed_slot(&mut self.direct_suppressed_map, idx);
            }
            Self::clear_direct_deferred_slot(&mut self.direct_deferred_map, idx);
            self.sync_volatile_shadow_slot(idx, &words);
            false
        } else if (self.is_invalid_slot(idx)
            || Self::is_direct_suppressed_slot(&self.direct_suppressed_map, idx)
            || Self::is_direct_deferred_slot(&self.direct_deferred_map, idx))
            && cached_words == words
        {
            self.sync_volatile_shadow_slot(idx, &words);
            false
        } else {
            Self::clear_direct_suppressed_slot(&mut self.direct_suppressed_map, idx);
            Self::clear_direct_deferred_slot(&mut self.direct_deferred_map, idx);
            let desc = descriptor_from_words(&words);
            let host_target = descriptor_host_target(&desc);
            if !descriptor_empty_slot_plausible(&desc, host_target) {
                self.sync_volatile_shadow_slot(idx, &words);
                return false;
            }
            // Bindings may have cached that the slot is empty, even if direct scans do
            // not want its new target.
            let was_invalid = self.is_invalid_slot(idx);
            Self::clear_invalid_slot(&mut self.invalid_map, idx);
            self.update_volatile_shadow_slot(idx, &words);
            if filter_empty_by_wanted_mask {
                if self.direct_wanted_targets_mask == 0 {
                    if host_target == Target::TextureBuffer {
                        return was_invalid;
                    }
                    return true;
                }
                if (self.direct_wanted_targets_mask & direct_target_bit(host_target)) == 0 {
                    return was_invalid;
                }
                self.note_direct_dirty_slot(idx);
                true
            } else {
                if self.direct_wanted_targets_mask != 0
                    && (self.direct_wanted_targets_mask & direct_target_bit(host_target)) != 0
                {
                    self.note_direct_dirty_slot(idx);
                }
                true
            }
        }
    }

    #[cold]
    fn validate_volatile_slot_cold(
        &mut self,
        idx: usize,
        page_idx: usize,
        volatile_gen: u64,
        presynced_backing: Option<&mut Option<bool>>,
        cache: &mut TextureCache<R>,
    ) -> bool {
        let item_count = self.pool.items().len();
        if idx >= item_count {
            return false;
        }
        if !self.pool.is_page_volatile(page_idx) {
            Self::clear_volatile_page_bit(&mut self.volatile_page_bits, page_idx);
            self.volatile_page_checked_gen[page_idx] = u64::MAX;
            return false;
        }
        let diag = tp_diag_enabled();
        let t0 = if diag {
            TP_SYNC_LAZY_VOL_CNT.fetch_add(1, AtomicOrdering::Relaxed);
            let tick = self.lazy_vol_diag_tick;
            self.lazy_vol_diag_tick = tick.wrapping_add(1);
            (tick & TP_LAZY_VOL_DIAG_SAMPLE_MASK == 0).then(std::time::Instant::now)
        } else {
            None
        };
        let (epoch, low_gen) = compact_vol_gen(volatile_gen);
        if self.slot_checked_epoch != epoch {
            self.slot_checked_gen.fill(0);
            self.slot_checked_epoch = epoch;
        }
        if self.slot_checked_gen.len() < item_count {
            self.slot_checked_gen.resize(item_count, 0);
        }
        self.slot_checked_gen[idx] = low_gen;

        let page_addr = self.pool.address() + (page_idx as u64) * 4096;
        let slot_word_base = (idx & 127) * 4;
        let backing_cache_enabled = if let Some(slot) = presynced_backing {
            if let Some(enabled) = *slot {
                enabled
            } else {
                let enabled = self.prepare_backing_pages();
                *slot = Some(enabled);
                enabled
            }
        } else {
            self.prepare_backing_pages()
        };
        // SAFETY: `self.pool.physical_memory()` owns the backing DRAM view
        // cached in `self.backing_pages`, which was synchronized via
        // `sync_generation` either once by the batch caller or directly above
        // (and bypasses caching when `cpu_remap_generation() == 0`).
        let words = unsafe {
            self.backing_pages.with_page_synced(
                self.pool.physical_memory(),
                page_idx,
                page_addr,
                backing_cache_enabled,
                |guest_page| {
                    [
                        u64::from_le(guest_page[slot_word_base].load(AtomicOrdering::Relaxed)),
                        u64::from_le(guest_page[slot_word_base + 1].load(AtomicOrdering::Relaxed)),
                        u64::from_le(guest_page[slot_word_base + 2].load(AtomicOrdering::Relaxed)),
                        u64::from_le(guest_page[slot_word_base + 3].load(AtomicOrdering::Relaxed)),
                    ]
                },
            )
        }
        .unwrap_or_else(|| descriptor_words(&self.pool.get_descriptor(idx as i32)));

        // Fast unchanged check BEFORE touching `pool.items()[idx]` or
        // `invalid_map`: compare only the 4 words for slot `idx` directly
        // against `volatile_shadows` (2 cache lines total).
        let unchanged = if let Some(shadow) = self.volatile_shadows.get(page_idx) {
            ((shadow[slot_word_base] ^ words[0])
                | (shadow[slot_word_base + 1] ^ words[1])
                | (shadow[slot_word_base + 2] ^ words[2])
                | (shadow[slot_word_base + 3] ^ words[3]))
                == 0
        } else {
            let cached_words = descriptor_words(&self.pool.descriptor_cache()[idx]);
            cached_words == words
                && (self.pool.items()[idx].is_some()
                    || self.is_invalid_slot(idx)
                    || Self::is_direct_suppressed_slot(&self.direct_suppressed_map, idx))
        };

        let changed = if unchanged {
            false
        } else {
            let prev_mod_seq = self.pool.modified_sequence_number();
            let mut zero_removed = false;
            let did_change =
                self.invalidate_volatile_slot_words(idx, words, Some(&mut zero_removed), cache);
            if did_change {
                if let Some(cnt) = self.volatile_unchanged_sweeps.get_mut(page_idx) {
                    *cnt = 0;
                }
                if let Some(last_f) = self.volatile_last_changed_frame.get_mut(page_idx) {
                    *last_f = self.pool.context().frame_number() as u32;
                }
                self.pool.bump_modified_sequence();
                let new_seq = self.pool.modified_sequence_number();
                self.slot_bloom.push(new_seq, 1u64 << (idx & 63));
                if zero_removed {
                    self.apply_direct_zero_removals(&[idx as i32], new_seq, prev_mod_seq);
                }
            }
            did_change
        };

        if let Some(t0) = t0 {
            TP_SYNC_LAZY_VOL_NS.fetch_add(
                u64::try_from(t0.elapsed().as_nanos())
                    .unwrap_or(u64::MAX)
                    .saturating_mul(TP_LAZY_VOL_DIAG_SAMPLE_SCALE),
                AtomicOrdering::Relaxed,
            );
        }
        changed
    }

    /// Current sequence number synchronized by this pool.
    #[inline]
    #[must_use]
    pub fn sequence_number(&self) -> i32 {
        self.pool.sequence_number()
    }

    /// Whether any cross-thread slot invalidations, out-of-band disposals,
    /// in-place host texture swaps, or pending remaps are queued.
    #[inline]
    #[must_use]
    pub fn has_pending_invalidations_or_remaps(&self) -> bool {
        self.invalidator.has_any()
    }

    /// Whether any cross-thread pending GPU remaps are queued on this pool.
    #[inline]
    #[must_use]
    pub fn has_pending_remaps(&self) -> bool {
        self.invalidator.has_pending_remaps()
    }

    /// Returns the per-slot version counter for `id` (`0` if out of range or
    /// never populated / disposed).
    #[inline]
    #[must_use]
    pub fn slot_version_unchecked(&self, id: i32) -> u32 {
        if (id as u32) < self.slot_versions.len() as u32 {
            self.slot_versions[id as usize]
        } else {
            0
        }
    }

    /// Borrows the cached texture currently installed in slot `id` without
    /// cloning its `Arc`.
    #[inline]
    #[must_use]
    pub fn get_cached_texture(&self, id: i32) -> Option<&Arc<Texture<R>>> {
        self.pool.items().get(id as usize).and_then(Option::as_ref)
    }

    #[inline]
    fn bump_slot_version(&mut self, idx: usize) {
        let next = self.slot_versions[idx].wrapping_add(1);
        self.slot_versions[idx] = if next == 0 { 1 } else { next };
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

    /// Whether slot `id` holds no texture, because its descriptor was not resolved yet or
    /// was overwritten since. `false` if it is out of range.
    #[inline]
    #[must_use]
    pub fn slot_is_empty(&self, id: i32) -> bool {
        self.pool.is_valid_id(id)
            && self
                .pool
                .items()
                .get(id as usize)
                .is_some_and(Option::is_none)
    }

    /// The descriptor that guest memory has for slot `id` right now, as 64-bit words, or
    /// `None` if the slot is out of range or known to have no texture.
    #[inline]
    #[must_use]
    pub fn read_descriptor_words(&self, id: i32) -> Option<[u64; 4]> {
        if !self.pool.is_valid_id(id) || self.is_invalid_slot(id as usize) {
            return None;
        }
        let idx = id as usize;
        let page_idx = idx >> 7;
        let slot_word_base = (idx & 127) * 4;
        // SAFETY: `self.pool.physical_memory()` owns the linear DRAM backing
        // view cached in `self.backing_pages`; `try_with_cached_page` verifies
        // `cpu_remap_generation() != 0` matches `cached_cpu_remap_gen` before
        // dereferencing the cached page pointer, falling back to
        // `self.pool.get_descriptor(id)` on any miss or remap.
        let words = unsafe {
            self.backing_pages.try_with_cached_page(
                self.pool.physical_memory(),
                page_idx,
                |guest_page| {
                    [
                        u64::from_le(guest_page[slot_word_base].load(AtomicOrdering::Relaxed)),
                        u64::from_le(guest_page[slot_word_base + 1].load(AtomicOrdering::Relaxed)),
                        u64::from_le(guest_page[slot_word_base + 2].load(AtomicOrdering::Relaxed)),
                        u64::from_le(guest_page[slot_word_base + 3].load(AtomicOrdering::Relaxed)),
                    ]
                },
            )
        }
        .unwrap_or_else(|| descriptor_words(&self.pool.get_descriptor(id)));
        Some(words)
    }

    /// Whether the descriptor with the contents `words` still maps to exactly the memory
    /// of `texture`, which it was resolved to before.
    pub(crate) fn is_descriptor_mapping_unchanged(
        &self,
        words: &[u64; 4],
        texture: &Texture<R>,
        memory_manager: &MemoryManager,
    ) -> bool {
        let is_ampere = self.pool.context().is_ampere();
        let descriptor = descriptor_from_words(words);
        // Most remaps are for unrelated addresses, which the page-table stamp rules out
        // without walking the texture's pages.
        let (info, _) = get_info_with_ampere(&descriptor, is_ampere);
        (texture.info().gpu_address == info.gpu_address
            && texture.is_va_mapping_unchanged(memory_manager))
            || descriptor_mapping_unchanged(&descriptor, texture, is_ampere, memory_manager)
    }

    /// The texture in slot `id` together with the descriptor it was resolved
    /// from, or `None` if the slot is not populated. Does not resolve anything:
    /// see [`Self::get_synced_ref`].
    #[inline]
    #[must_use]
    pub fn cached_entry(&self, id: i32) -> Option<(&Arc<Texture<R>>, &TextureDescriptor)> {
        let texture = self.pool.get_cached_item(id)?;
        Some((texture, &self.pool.descriptor_cache()[id as usize]))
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
        if self.direct_dirty_full_rebuild {
            return;
        }
        let word = idx >> 6;
        if let Some(bits) = self.direct_dirty_bitmap.get_mut(word) {
            *bits |= 1u64 << (idx & 63);
            self.direct_dirty_summary[word >> 6] |= 1u64 << (word & 63);
            self.direct_dirty_any = true;
        }
    }

    #[inline]
    fn clear_direct_dirty_all(&mut self) {
        self.direct_dirty_bitmap.fill(0);
        self.direct_dirty_summary.fill(0);
        self.direct_dirty_any = false;
        self.direct_deferred_map.fill(0);
        for slots in &mut self.direct_deferred_slots {
            slots.clear();
        }
        self.direct_deferred_targets_mask = 0;
    }

    #[cfg(test)]
    fn direct_dirty_slots_vec(&self) -> Vec<usize> {
        let mut out = Vec::new();
        for (w, &word) in self.direct_dirty_bitmap.iter().enumerate() {
            let mut bits = word;
            let base = w << 6;
            while bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                out.push(base | bit);
            }
        }
        out
    }

    /// Collect the slots whose texture changed after `since_seq` into `slots`, for
    /// lookup with [`Self::direct_texture`]. Returns `false` if the log does not
    /// cover every pool modification since then, or `direct_populated` is not
    /// up-to-date.
    #[inline]
    #[must_use]
    pub fn direct_delta_since(&self, since_seq: i32, slots: &mut Vec<i32>) -> bool {
        self.direct_populated_seq == self.pool.modified_sequence_number()
            && self.direct_deltas.collect_since(since_seq, slots)
    }

    /// The texture that the last [`Self::scan_populated_direct_ref`] found in `slot`.
    #[inline]
    #[must_use]
    pub fn direct_texture(&self, slot: i32) -> Option<&Arc<Texture<R>>> {
        let idx = usize::try_from(slot).ok()?;
        let pos = *self.direct_slot_to_pos.get(idx)?;
        if pos == u32::MAX {
            None
        } else {
            Some(&self.direct_populated[pos as usize].1)
        }
    }

    /// Current modified sequence number of the underlying descriptor pool.
    #[inline]
    #[must_use]
    pub fn modified_sequence_number(&self) -> i32 {
        self.pool.modified_sequence_number()
    }

    /// Computes the 64-bit slot-bucket bloom mask (`1u64 << (slot_id & 63)`)
    /// of all texture-pool slots mutated while `modified_sequence_number()`
    /// advanced from `old_seq` to `cur_seq`.
    ///
    /// Returns `Some(0)` when `old_seq == cur_seq`, `Some(mask)` when all
    /// sequence advances since `old_seq` fit within the 64-entry ring
    /// (`Some(u64::MAX)` on bulk/whole-pool invalidations), or `None` when
    /// `old_seq` predates the ring window (overflow or wrap-around).
    #[inline]
    #[must_use]
    pub fn slot_bucket_bloom_since(&self, old_seq: i32, cur_seq: i32) -> Option<u64> {
        self.slot_bloom.bloom_since(old_seq, cur_seq)
    }

    /// Drain any cross-thread unmap/remap or overlap slot invalidations queued
    /// against this pool (mirrors C# `TexturePool.ProcessDereferenceQueue`).
    #[cold]
    fn process_invalidations(&mut self, cache: &mut TextureCache<R>) {
        if self.invalidator.has_pending() {
            for disposed in self.drop_invalidated_slots() {
                cache.remove_texture_from_cache(&disposed);
            }
        }
    }

    /// Drain out-of-band disposed slot IDs queued by `Texture` disposal paths
    /// in **O(disposed)**, mirroring [`Self::drop_invalidated_slots`]: removes
    /// disposed slots from `direct_populated` via `swap_remove`, emits
    /// `direct_deltas`, and sets `direct_suppressed_map` (preserving
    /// `descriptor_cache[idx]`) WITHOUT dirtying `direct_dirty_bitmap` so
    /// evicted/disposed bindless slots are not resurrected by the next direct scan
    /// (see [`Self::retry_suppressed_slots`]).
    #[cold]
    fn process_disposed(&mut self) {
        if !self.invalidator.has_pending_disposed() {
            return;
        }
        let ids = self.invalidator.take_pending_disposed();
        let prev_mod_seq = self.pool.modified_sequence_number();
        let mut direct_removed_ids: Vec<i32> = Vec::new();
        let mut any_changed = false;
        let mut changed_mask = 0u64;
        for id in ids {
            if !self.pool.is_valid_id(id) {
                continue;
            }
            let idx = id as usize;
            let mut slot_changed = false;
            if self.pool.items()[idx]
                .as_deref()
                .is_some_and(Texture::is_disposed)
            {
                self.pool.items_mut()[idx] = None;
                self.slot_meta[idx] = PoolSlotHotMeta::RESET;
                self.bump_slot_version(idx);
                self.suppress_direct_slot(idx);
                slot_changed = true;
            }
            if self
                .direct_texture(id)
                .is_some_and(|texture| texture.is_disposed())
            {
                self.remove_direct_populated(idx);
                direct_removed_ids.push(id);
                self.suppress_direct_slot(idx);
                slot_changed = true;
            }
            if slot_changed {
                changed_mask |= 1u64 << (idx & 63);
                any_changed = true;
            }
        }
        if any_changed {
            self.pool.bump_modified_sequence();
            let new_seq = self.pool.modified_sequence_number();
            self.slot_bloom.push(new_seq, changed_mask);
            for id in direct_removed_ids {
                self.direct_deltas.push(new_seq, id);
            }
            if self.direct_populated_seq == prev_mod_seq
                && !self.direct_dirty_any
                && !self.direct_dirty_full_rebuild
            {
                self.direct_populated_seq = new_seq;
            }
        }
    }

    /// Keep direct scans from looking at slot `idx` for a while, as its texture was
    /// evicted without a change to the descriptor.
    fn suppress_direct_slot(&mut self, idx: usize) {
        if !Self::is_direct_suppressed_slot(&self.direct_suppressed_map, idx) {
            Self::set_direct_suppressed_slot(&mut self.direct_suppressed_map, idx);
            let cur_frame = self.pool.context().frame_number();
            self.suppressed_retries.schedule(idx, cur_frame);
        }
    }

    /// Remove slot `idx` from `direct_populated`, also while the scan that fills it is
    /// still running. Returns whether it was there.
    fn remove_direct_populated(&mut self, idx: usize) -> bool {
        let pos = self.direct_slot_to_pos[idx];
        if pos == u32::MAX {
            return false;
        }
        self.direct_populated.swap_remove(pos as usize);
        self.direct_slot_to_pos[idx] = u32::MAX;
        if let Some(&(moved_slot, _)) = self.direct_populated.get(pos as usize) {
            self.direct_slot_to_pos[moved_slot as usize] = pos;
        }
        true
    }

    #[inline]
    fn has_due_suppressed_slots(&self) -> bool {
        self.suppressed_retries
            .is_due(self.pool.context().frame_number())
    }

    /// Have direct scans look again at slots whose texture was evicted a while ago.
    ///
    /// Their descriptors did not change, so nothing else brings the textures back for
    /// arrays that still use them. Two textures that keep evicting each other do not turn
    /// this into a storm, because each attempt doubles the delay until the next one.
    #[cold]
    fn retry_suppressed_slots(&mut self, cache: &mut TextureCache<R>) {
        let cur_frame = self.pool.context().frame_number();
        let is_ampere = self.pool.context().is_ampere();
        let mut changed_mask = 0u64;
        for _ in 0..MAX_SUPPRESSED_RETRIES_PER_FRAME {
            let Some(idx) = self.suppressed_retries.pop_due(cur_frame) else {
                break;
            };
            if !Self::is_direct_suppressed_slot(&self.direct_suppressed_map, idx)
                || self.pool.items()[idx].is_some()
            {
                continue;
            }
            let descriptor = self.pool.descriptor_cache()[idx];
            let target_bit = direct_target_bit(descriptor_host_target(&descriptor));
            if (self.direct_wanted_targets_mask & target_bit) != 0 {
                let (info, layer_size) = get_info_with_ampere(&descriptor, is_ampere);
                let size = info.calculate_size_info(layer_size).total_size_u64;
                if !cache.take_direct_restore_budget(size) {
                    self.suppressed_retries.postpone(idx, cur_frame);
                    continue;
                }
                self.note_direct_dirty_slot(idx);
                changed_mask |= 1u64 << (idx & 63);
            }
            Self::clear_direct_suppressed_slot(&mut self.direct_suppressed_map, idx);
        }
        self.suppressed_retries.finish_frame(cur_frame);
        if changed_mask != 0 {
            self.pool.bump_modified_sequence();
            self.slot_bloom
                .push(self.pool.modified_sequence_number(), changed_mask);
        }
    }

    /// Drain in-place host-texture swap notifications in **O(swapped)**,
    /// pushing swapped slot IDs into `direct_deltas` and bumping
    /// `modified_sequence_number()` WITHOUT dropping `pool.items()[id]`,
    /// WITHOUT setting `direct_dirty_bitmap`, and WITHOUT touching
    /// `last_used_frame`, so direct-bindless `can_delta` -> `patch_slot` loops
    /// patch ONLY the swapped slots.
    #[cold]
    fn process_host_swaps(&mut self) {
        if !self.invalidator.has_pending_host_swaps() {
            return;
        }
        let mut ids = std::mem::take(&mut self.host_swap_scratch);
        self.invalidator.drain_host_swaps(&mut ids);
        if ids.is_empty() {
            self.host_swap_scratch = ids;
            return;
        }
        ids.sort_unstable();
        ids.dedup();
        let has_direct = self.direct_populated_seq != i32::MIN;
        let mut new_seq: Option<i32> = None;
        let mut changed_mask = 0u64;
        for &id in &ids {
            if !self.pool.is_valid_id(id) {
                continue;
            }
            let idx = id as usize;
            if self.pool.items()[idx]
                .as_deref()
                .is_none_or(Texture::is_disposed)
            {
                continue;
            }
            let in_direct = has_direct && self.direct_slot_to_pos[idx] != u32::MAX;
            if has_direct && !in_direct {
                continue;
            }
            let seq = *new_seq.get_or_insert_with(|| {
                self.pool.bump_modified_sequence();
                self.pool.modified_sequence_number()
            });
            if in_direct {
                self.direct_deltas.push(seq, id);
            }
            changed_mask |= 1u64 << (idx & 63);
        }
        if let Some(seq) = new_seq {
            self.slot_bloom.push(seq, changed_mask);
            if has_direct && !self.direct_dirty_any && !self.direct_dirty_full_rebuild {
                self.direct_populated_seq = seq;
            }
        }
        ids.clear();
        self.host_swap_scratch = ids;
    }

    /// Empty all slots queued for invalidation and return the textures that were
    /// disposed as a result.
    fn drop_invalidated_slots(&mut self) -> Vec<Arc<Texture<R>>> {
        let mut disposed = Vec::new();
        let ids = self.invalidator.take_pending();
        let pool_addr = self.pool.address();
        let prev_mod_seq = self.pool.modified_sequence_number();
        let mut direct_removed_ids: Vec<i32> = Vec::new();
        let mut any_changed = false;
        let mut changed_mask = 0u64;
        for id in ids {
            if !self.pool.is_valid_id(id) {
                continue;
            }
            let idx = id as usize;
            let word = idx >> 6;
            let was_invalid =
                word < self.invalid_map.len() && ((self.invalid_map[word] >> (idx & 63)) & 1) != 0;
            Self::clear_invalid_slot(&mut self.invalid_map, idx);
            if was_invalid {
                changed_mask |= 1u64 << (idx & 63);
                any_changed = true;
            }
            self.clear_page_hash(idx);
            if let Some(old) = self.pool.items_mut()[idx].take() {
                self.slot_meta[idx] = PoolSlotHotMeta::RESET;
                self.bump_slot_version(idx);
                // Preserve `descriptor_cache[idx]` and suppress direct-scan
                // resurrection until guest writes new descriptor words,
                // `install_texture` explicitly resolves `idx`, or some frames passed.
                self.suppress_direct_slot(idx);
                changed_mask |= 1u64 << (idx & 63);
                any_changed = true;
                TP_DROP_FORCED_CNT.fetch_add(1, AtomicOrdering::Relaxed);
                // Remove from `direct_populated` + emit delta without
                // dirtying `direct_dirty_bitmap` (even when `old` was
                // direct-bindless pinned) so `scan_populated_direct_ref`
                // does not resurrect an explicitly evicted/superseded TIC
                // slot into a 4-pass overlap ping-pong storm.
                // `TextureBindingsManager` patches the delta slot cleanly
                // to empty/removed; if the guest later writes a new TIC
                // descriptor to `idx`, `invalidate_range_impl` marks `idx`
                // dirty and resolves it, and explicit `pool.get()` /
                // `get_synced()` binds still resolve on demand.
                if self.remove_direct_populated(idx) {
                    direct_removed_ids.push(id);
                }
                if !old.is_disposed() && old.decrement_pool_reference(pool_addr, id) {
                    disposed.push(old);
                }
            }
        }
        if any_changed {
            self.pool.bump_modified_sequence();
            let new_seq = self.pool.modified_sequence_number();
            self.slot_bloom.push(new_seq, changed_mask);
            for id in direct_removed_ids {
                self.direct_deltas.push(new_seq, id);
            }
            if self.direct_populated_seq == prev_mod_seq
                && !self.direct_dirty_any
                && !self.direct_dirty_full_rebuild
            {
                self.direct_populated_seq = new_seq;
            }
        }
        disposed
    }

    /// Compare slots whose texture overlapped a GPU unmap/remap against the live
    /// page table, dropping only those whose pages actually moved (mirrors the
    /// remapping half of C# `TexturePool.ProcessDereferenceQueue`).
    ///
    /// Returns `true` if any slot was invalidated.
    #[cold]
    fn process_pending_remaps(
        &mut self,
        memory_manager: &MemoryManager,
        cache: &mut TextureCache<R>,
    ) -> bool {
        if !self.invalidator.has_pending_remaps() {
            return false;
        }
        let mut ids = self.invalidator.take_pending_remaps();
        ids.sort_unstable();
        ids.dedup();
        let pool_addr = self.pool.address();
        let mut any_changed = false;
        let mut changed_mask = 0u64;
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
            self.slot_meta[idx] = PoolSlotHotMeta::RESET;
            self.bump_slot_version(idx);
            Self::clear_invalid_slot(&mut self.invalid_map, idx);
            Self::clear_direct_suppressed_slot(&mut self.direct_suppressed_map, idx);
            self.note_direct_dirty_slot(idx);
            changed_mask |= 1u64 << (idx & 63);
            any_changed = true;
            if !tex.is_disposed() && tex.decrement_pool_reference(pool_addr, id) {
                cache.remove_texture_from_cache(&tex);
            }
        }
        if any_changed {
            self.pool.bump_modified_sequence();
            self.slot_bloom
                .push(self.pool.modified_sequence_number(), changed_mask);
        }
        any_changed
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
        descriptor_mapping_unchanged(
            &self.pool.descriptor_cache()[idx],
            tex,
            self.pool.context().is_ampere(),
            memory_manager,
        )
    }

    /// Flush `sync_removed` produced by [`Self::invalidate_range_impl`],
    /// updating `slot_meta` and `slot_versions`, lifting clean evicted
    /// textures, and releasing disposed pool references.
    fn finalize_sync_changes(&mut self, cache: &mut TextureCache<R>) {
        let mut removed = std::mem::take(&mut self.sync_removed);
        if removed.is_empty() {
            self.sync_removed = removed;
            return;
        }
        let pool_addr = self.pool.address();
        let cur_frame = self.pool.context().frame_number();
        // Textures to lift keep their pool reference until that is done. The others
        // give it up in order, as only the last one counts as the only reference to
        // a texture that was in several slots.
        removed.retain(|(id, old)| {
            self.slot_meta[*id as usize] = PoolSlotHotMeta::RESET;
            self.bump_slot_version(*id as usize);
            TP_DROP_DESCRIPTOR_CNT.fetch_add(1, AtomicOrdering::Relaxed);
            if old.is_disposed() {
                return false;
            }
            // Keep clean non-sparse, non-buffer textures evicted from
            // transient ring-buffer TIC slots alive in `AutoDeleteCache`
            // (bounded by VRAM budget) so static textures are not destroyed
            // and re-uploaded every frame on slot wrap-around. Textures it
            // already holds move to the most-recently-used end, unless they
            // still have another live reference and were already touched this
            // frame (avoids redundant `TextureGroup` lock + `lift_batch` churn).
            let already_lifted_this_frame = !old.has_one_reference()
                && old.cache_node().is_some()
                && cur_frame != 0
                && old.last_used_frame() == cur_frame;
            // Also lift sole-referenced, non-GPU-modified textures even when
            // their CPU tracking is dirty (leaving tracking dirty so the next
            // bind simply synchronizes the existing `VkImage` instead of
            // destroying and recreating it).
            let can_lift_state = (old.has_one_reference() && !old.is_gpu_modified())
                || !old.has_tracking_dirty_fast()
                || !old.check_modified(false);
            let is_lifted = !already_lifted_this_frame
                && (old.has_one_reference() || old.cache_node().is_some())
                && !old.is_sparse_virtual()
                && !old.changed_mapping()
                && !old.is_buffer_texture()
                && can_lift_state;
            if is_lifted {
                self.sync_lift_batch.push(Arc::clone(old));
            } else {
                let is_tbo_lifted = old.has_one_reference()
                    && old.is_buffer_texture()
                    && !old.is_view()
                    && !old.is_sparse_virtual()
                    && !old.changed_mapping();
                if is_tbo_lifted {
                    cache.lift_tbo(old);
                } else if old.is_sparse_virtual() && old.has_one_reference() {
                    cache.lift_sparse(old);
                }
                if old.decrement_pool_reference_from_pool_sync(pool_addr, *id) {
                    cache.remove_texture_from_cache(old);
                }
            }
            is_lifted
        });
        if !self.sync_lift_batch.is_empty() {
            cache.lift_batch_preserving_age(&self.sync_lift_batch);
            self.sync_lift_batch.clear();
        }
        for (id, old) in &removed {
            if old.decrement_pool_reference_from_pool_sync(pool_addr, *id) {
                cache.remove_texture_from_cache(old);
            }
        }
        removed.clear();
        self.sync_removed = removed;
    }

    /// Removes zeroed-out TIC slots (`words == [0; 4]`) directly from
    /// `direct_populated` via `swap_remove` and emits their removals in
    /// `direct_deltas` at `new_seq` without dirtying `direct_dirty_bitmap`
    /// (mirroring `process_disposed` / `drop_invalidated_slots`).
    fn apply_direct_zero_removals(&mut self, zero_slots: &[i32], new_seq: i32, prev_mod_seq: i32) {
        if zero_slots.is_empty()
            || self.direct_populated_seq == i32::MIN
            || self.direct_dirty_full_rebuild
        {
            return;
        }
        for &id in zero_slots {
            let idx = id as usize;
            let pos = self.direct_slot_to_pos[idx];
            if pos != u32::MAX {
                let pos_usize = pos as usize;
                self.direct_populated.swap_remove(pos_usize);
                self.direct_slot_to_pos[idx] = u32::MAX;
                if let Some(&(moved_slot, _)) = self.direct_populated.get(pos_usize) {
                    self.direct_slot_to_pos[moved_slot as usize] = pos;
                }
                self.direct_deltas.push(new_seq, id);
            }
        }
        if self.direct_populated_seq == prev_mod_seq && !self.direct_dirty_any {
            self.direct_populated_seq = new_seq;
        }
    }

    /// Synchronize the pool against guest memory and decrement reference
    /// counts on any replaced cached textures, removing disposed entries from
    /// `cache`.
    fn sync_with_cache(
        &mut self,
        cache: &mut TextureCache<R>,
        volatile_gen: u64,
        cur_frame: u64,
        force_volatile_sweep: bool,
    ) {
        self.sync_with_cache_capped(cache, volatile_gen, cur_frame, force_volatile_sweep, None);
    }

    /// Like [`Self::sync_with_cache`], optionally capping volatile page sweeps
    /// to `0..cap` pages when invoked by a bounded direct-from-pool bindless
    /// array so trailing transient ring pages are not scanned.
    fn sync_with_cache_capped(
        &mut self,
        cache: &mut TextureCache<R>,
        volatile_gen: u64,
        cur_frame: u64,
        force_volatile_sweep: bool,
        max_volatile_pages: Option<usize>,
    ) {
        if self.invalidator.has_pending_non_remap() {
            if self.invalidator.has_pending() {
                self.process_invalidations(cache);
            }
            if self.invalidator.has_pending_disposed() {
                self.process_disposed();
            }
            if self.invalidator.has_pending_host_swaps() {
                self.process_host_swaps();
            }
        }
        if cur_frame != self.last_clean_check_frame {
            self.pool.note_frame_clean_checks(cur_frame);
            self.last_clean_check_frame = cur_frame;
        }
        let gc_due = self.is_volatile_gc_due(cur_frame);
        let include_volatile = force_volatile_sweep || gc_due;
        // When periodic GC is due, run a full uncapped sweep so overwritten
        // unused slots in trailing volatile pages still release dead textures.
        let effective_cap = if gc_due { None } else { max_volatile_pages };
        let will_sweep_volatile = include_volatile && self.pool.needs_volatile_sync(volatile_gen);
        if !self.pool.needs_non_volatile_sync() && !will_sweep_volatile {
            if include_volatile && !force_volatile_sweep && effective_cap.is_none() {
                self.last_full_volatile_sweep_frame = cur_frame;
            }
            return;
        }
        if !will_sweep_volatile && self.try_sync_precise_volatile_fast(cur_frame, cache) {
            return;
        }
        let t_sync = tp_diag_enabled().then(std::time::Instant::now);
        let removed = std::cell::RefCell::new(std::mem::take(&mut self.sync_removed));
        let direct_dirty_bitmap =
            std::cell::RefCell::new(std::mem::take(&mut self.direct_dirty_bitmap));
        let direct_dirty_summary =
            std::cell::RefCell::new(std::mem::take(&mut self.direct_dirty_summary));
        let direct_dirty_any = std::cell::Cell::new(self.direct_dirty_any);
        let direct_dirty_full_rebuild = self.direct_dirty_full_rebuild;
        let invalid_map = std::cell::RefCell::new(std::mem::take(&mut self.invalid_map));
        let direct_suppressed_map =
            std::cell::RefCell::new(std::mem::take(&mut self.direct_suppressed_map));
        let direct_deferred_map =
            std::cell::RefCell::new(std::mem::take(&mut self.direct_deferred_map));
        let page_hashes = std::cell::RefCell::new(std::mem::take(&mut self.page_hashes));
        let full_page_hashes = std::cell::RefCell::new(std::mem::take(&mut self.full_page_hashes));
        let volatile_shadows = std::cell::RefCell::new(std::mem::take(&mut self.volatile_shadows));
        let backing_pages = std::cell::RefCell::new(std::mem::take(&mut self.backing_pages));
        let sync_chunk_buf = std::cell::RefCell::new(std::mem::take(&mut self.sync_chunk_buf));
        let direct_wanted_targets_mask = self.direct_wanted_targets_mask;
        let cur_frame_u32 = cur_frame as u32;
        let volatile_page_bits =
            std::cell::RefCell::new(std::mem::take(&mut self.volatile_page_bits));
        let volatile_page_checked_gen =
            std::cell::RefCell::new(std::mem::take(&mut self.volatile_page_checked_gen));
        let volatile_unchanged_sweeps =
            std::cell::RefCell::new(std::mem::take(&mut self.volatile_unchanged_sweeps));
        let volatile_last_changed_frame =
            std::cell::RefCell::new(std::mem::take(&mut self.volatile_last_changed_frame));
        let volatile_demoted_frame =
            std::cell::RefCell::new(std::mem::take(&mut self.volatile_demoted_frame));
        let volatile_hasty_demotions =
            std::cell::RefCell::new(std::mem::take(&mut self.volatile_hasty_demotions));
        let precise_hit_pages: std::cell::RefCell<Vec<usize>> = std::cell::RefCell::new(Vec::new());
        let newly_volatile_promoted = std::cell::Cell::new(false);
        let mod_seq_before = self.pool.modified_sequence_number();
        let changed_slot_bloom = std::cell::Cell::new(0u64);
        let zero_removed: std::cell::RefCell<Vec<i32>> = std::cell::RefCell::new(Vec::new());
        let full_swept = self.pool.synchronize_memory_checked_with_volatile_range(
            volatile_gen,
            include_volatile,
            effective_cap,
            &|page_idx| {
                let checked = volatile_page_checked_gen.borrow();
                page_idx < checked.len() && checked[page_idx] >= volatile_gen
            },
            &|page_idx| {
                newly_volatile_promoted.set(true);
                Self::set_volatile_page_bit(&mut volatile_page_bits.borrow_mut(), page_idx);
                if let Some(slot) = volatile_page_checked_gen.borrow_mut().get_mut(page_idx) {
                    *slot = volatile_gen;
                }
                if let Some(cnt) = volatile_unchanged_sweeps.borrow_mut().get_mut(page_idx) {
                    *cnt = 0;
                }
                if let Some(last_f) = volatile_last_changed_frame.borrow_mut().get_mut(page_idx) {
                    *last_f = cur_frame_u32;
                }
                if let Some(demoted_f) = volatile_demoted_frame.borrow_mut().get_mut(page_idx) {
                    if *demoted_f != VOLATILE_FRAME_NONE {
                        if cur_frame_u32.wrapping_sub(*demoted_f)
                            <= VOLATILE_HASTY_REPROMOTE_WINDOW_FRAMES
                        {
                            if let Some(hasty) =
                                volatile_hasty_demotions.borrow_mut().get_mut(page_idx)
                            {
                                *hasty = hasty.saturating_add(1);
                            }
                        }
                        *demoted_f = VOLATILE_FRAME_NONE;
                    }
                }
            },
            &|page_idx| {
                precise_hit_pages.borrow_mut().push(page_idx);
            },
            &|pool, addr, size| {
                Self::invalidate_range_impl(
                    pool,
                    &mut invalid_map.borrow_mut(),
                    &mut direct_suppressed_map.borrow_mut(),
                    &mut direct_deferred_map.borrow_mut(),
                    &mut page_hashes.borrow_mut(),
                    &mut full_page_hashes.borrow_mut(),
                    &mut volatile_shadows.borrow_mut(),
                    &mut backing_pages.borrow_mut(),
                    &mut sync_chunk_buf.borrow_mut(),
                    direct_wanted_targets_mask,
                    addr,
                    size,
                    &mut removed.borrow_mut(),
                    &mut direct_dirty_bitmap.borrow_mut(),
                    &mut direct_dirty_summary.borrow_mut(),
                    &direct_dirty_any,
                    direct_dirty_full_rebuild,
                    &changed_slot_bloom,
                    Some(&mut zero_removed.borrow_mut()),
                    Some((
                        &mut volatile_unchanged_sweeps.borrow_mut(),
                        &mut volatile_last_changed_frame.borrow_mut(),
                        cur_frame_u32,
                    )),
                )
            },
        );
        let mod_seq_after = self.pool.modified_sequence_number();
        if mod_seq_after != mod_seq_before {
            self.slot_bloom
                .push(mod_seq_after, changed_slot_bloom.get());
        }
        self.invalid_map = invalid_map.into_inner();
        self.direct_suppressed_map = direct_suppressed_map.into_inner();
        self.direct_deferred_map = direct_deferred_map.into_inner();
        self.page_hashes = page_hashes.into_inner();
        self.full_page_hashes = full_page_hashes.into_inner();
        self.volatile_shadows = volatile_shadows.into_inner();
        self.backing_pages = backing_pages.into_inner();
        self.sync_chunk_buf = sync_chunk_buf.into_inner();
        self.volatile_page_bits = volatile_page_bits.into_inner();
        self.volatile_page_checked_gen = volatile_page_checked_gen.into_inner();
        self.volatile_unchanged_sweeps = volatile_unchanged_sweeps.into_inner();
        self.volatile_last_changed_frame = volatile_last_changed_frame.into_inner();
        self.volatile_demoted_frame = volatile_demoted_frame.into_inner();
        self.volatile_hasty_demotions = volatile_hasty_demotions.into_inner();
        self.sync_removed = removed.into_inner();
        self.direct_dirty_bitmap = direct_dirty_bitmap.into_inner();
        self.direct_dirty_summary = direct_dirty_summary.into_inner();
        self.direct_dirty_any = direct_dirty_any.get();
        if mod_seq_after != mod_seq_before {
            self.apply_direct_zero_removals(
                &zero_removed.into_inner(),
                mod_seq_after,
                mod_seq_before,
            );
        }
        let mut promoted_any = newly_volatile_promoted.get();
        for page_idx in precise_hit_pages.into_inner() {
            if let Some(cnt) = self.volatile_unchanged_sweeps.get_mut(page_idx) {
                *cnt = 0;
            }
            if let Some(last_f) = self.volatile_last_changed_frame.get_mut(page_idx) {
                *last_f = cur_frame_u32;
            }
        }
        let mut swept_all_volatile = false;
        if full_swept {
            for (p, slot) in self.volatile_page_checked_gen.iter_mut().enumerate() {
                if self.pool.is_page_volatile(p) {
                    if !Self::volatile_page_bit_is_set(&self.volatile_page_bits, p) {
                        promoted_any = true;
                        Self::set_volatile_page_bit(&mut self.volatile_page_bits, p);
                    }
                    *slot = volatile_gen;
                } else {
                    Self::clear_volatile_page_bit(&mut self.volatile_page_bits, p);
                    *slot = u64::MAX;
                    self.volatile_unchanged_sweeps[p] = 0;
                }
            }
            if !self.pool.has_volatile_pages() {
                self.volatile_shadows.reset();
            }
            swept_all_volatile = true;
        } else if will_sweep_volatile {
            if let Some(cap) = effective_cap {
                let page_limit = cap.min(self.volatile_page_checked_gen.len());
                let word_limit = page_limit.div_ceil(64).min(self.volatile_page_bits.len());
                for (w, &word) in self.volatile_page_bits[..word_limit].iter().enumerate() {
                    let mut bits = word;
                    let base = w << 6;
                    while bits != 0 {
                        let bit = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        let p = base | bit;
                        if p >= page_limit {
                            break;
                        }
                        self.volatile_page_checked_gen[p] = volatile_gen;
                    }
                }
            } else if !self.pool.needs_volatile_sync(volatile_gen) {
                swept_all_volatile = true;
            }
        }
        if promoted_any {
            self.volatile_promote_gen = self.volatile_promote_gen.wrapping_add(1);
        }

        // Batch-demote cold volatile pages that survived `>= 8` unchanged
        // sweeps back to OS write-protected tracking, running ONE mandatory
        // post-reprotect final diff against `volatile_shadows` BEFORE clearing
        // `volatile_bitmap` or freeing the shadow slab (race-free pattern).
        // For mid-frame `sync_volatile_for_direct` (`force_volatile_sweep == true`),
        // gate demotion checks to at most once per presented frame (`cur_frame !=
        // self.last_demote_check_frame`) so intra-frame draws stay syscall-free
        // while preventing `sync_volatile_for_direct` from starving demotion.
        let mut ran_demote_check = false;
        if will_sweep_volatile
            && self.pool.has_volatile_pages()
            && (!force_volatile_sweep || cur_frame != self.last_demote_check_frame)
        {
            ran_demote_check = true;
            self.last_demote_check_frame = cur_frame;
            let page_limit = if full_swept {
                self.volatile_unchanged_sweeps.len()
            } else {
                effective_cap
                    .unwrap_or(self.volatile_unchanged_sweeps.len())
                    .min(self.volatile_unchanged_sweeps.len())
            };
            let word_limit = page_limit.div_ceil(64).min(self.volatile_page_bits.len());
            let mut candidates: Vec<usize> = Vec::new();
            for (w, &word) in self.volatile_page_bits[..word_limit].iter().enumerate() {
                let mut bits = word;
                let base = w << 6;
                while bits != 0 {
                    let bit = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let p = base | bit;
                    if p >= page_limit {
                        break;
                    }
                    let min_cold_frames = VOLATILE_DEMOTE_MIN_COLD_FRAMES
                        << self.volatile_hasty_demotions[p].min(VOLATILE_HASTY_DEMOTION_MAX_SHIFT);
                    if self.volatile_unchanged_sweeps[p] >= VOLATILE_DEMOTE_UNCHANGED_SWEEPS
                        && cur_frame_u32.wrapping_sub(self.volatile_last_changed_frame[p])
                            >= min_cold_frames
                        && self.pool.is_page_volatile(p)
                        && self.volatile_shadows.has_page(p)
                    {
                        candidates.push(p);
                    }
                }
            }
            if !candidates.is_empty() {
                let demoted = self.pool.demote_volatile_pages(&candidates);
                if !demoted.is_empty() {
                    let pool_addr = self.pool.address();
                    let pool_end = pool_addr + self.pool.size();
                    let post_prev_seq = self.pool.modified_sequence_number();
                    let post_dirty_any = std::cell::Cell::new(self.direct_dirty_any);
                    let post_changed_slot_bloom = std::cell::Cell::new(0u64);
                    let mut post_zero_removed: Vec<i32> = Vec::new();
                    let mut any_post_changed = false;
                    let mut run_addr = 0u64;
                    let mut run_size = 0u64;
                    for &p in &demoted {
                        let addr = pool_addr + (p as u64) * 4096;
                        if addr < pool_end {
                            let sz = (pool_end - addr).min(4096);
                            if run_size != 0 && run_addr + run_size == addr {
                                run_size += sz;
                            } else {
                                if run_size != 0 {
                                    any_post_changed |= Self::invalidate_range_impl(
                                        &mut self.pool,
                                        &mut self.invalid_map,
                                        &mut self.direct_suppressed_map,
                                        &mut self.direct_deferred_map,
                                        &mut self.page_hashes,
                                        &mut self.full_page_hashes,
                                        &mut self.volatile_shadows,
                                        &mut self.backing_pages,
                                        &mut self.sync_chunk_buf,
                                        self.direct_wanted_targets_mask,
                                        run_addr,
                                        run_size,
                                        &mut self.sync_removed,
                                        &mut self.direct_dirty_bitmap,
                                        &mut self.direct_dirty_summary,
                                        &post_dirty_any,
                                        self.direct_dirty_full_rebuild,
                                        &post_changed_slot_bloom,
                                        Some(&mut post_zero_removed),
                                        None,
                                    );
                                }
                                run_addr = addr;
                                run_size = sz;
                            }
                        }
                    }
                    if run_size != 0 {
                        any_post_changed |= Self::invalidate_range_impl(
                            &mut self.pool,
                            &mut self.invalid_map,
                            &mut self.direct_suppressed_map,
                            &mut self.direct_deferred_map,
                            &mut self.page_hashes,
                            &mut self.full_page_hashes,
                            &mut self.volatile_shadows,
                            &mut self.backing_pages,
                            &mut self.sync_chunk_buf,
                            self.direct_wanted_targets_mask,
                            run_addr,
                            run_size,
                            &mut self.sync_removed,
                            &mut self.direct_dirty_bitmap,
                            &mut self.direct_dirty_summary,
                            &post_dirty_any,
                            self.direct_dirty_full_rebuild,
                            &post_changed_slot_bloom,
                            Some(&mut post_zero_removed),
                            None,
                        );
                    }
                    self.direct_dirty_any = post_dirty_any.get();
                    if any_post_changed {
                        self.pool.bump_modified_sequence();
                        let new_seq = self.pool.modified_sequence_number();
                        self.slot_bloom.push(new_seq, post_changed_slot_bloom.get());
                        self.apply_direct_zero_removals(&post_zero_removed, new_seq, post_prev_seq);
                    }
                    self.pool.finish_demote_volatile_pages(&demoted);
                    let demoted_stamp = if cur_frame_u32 == VOLATILE_FRAME_NONE {
                        VOLATILE_FRAME_NONE - 1
                    } else {
                        cur_frame_u32
                    };
                    for &p in &demoted {
                        Self::clear_volatile_page_bit(&mut self.volatile_page_bits, p);
                        self.volatile_page_checked_gen[p] = u64::MAX;
                        self.volatile_unchanged_sweeps[p] = 0;
                        self.volatile_demoted_frame[p] = demoted_stamp;
                        if let Some(shadow) = self.volatile_shadows.get(p) {
                            seed_page_hashes_from_shadow(
                                shadow,
                                &mut self.full_page_hashes,
                                &mut self.page_hashes,
                                p,
                            );
                        } else {
                            if let Some(slot) = self.full_page_hashes.get_mut(p) {
                                *slot = 0;
                            }
                            let first_subpage = p * 8;
                            let end_subpage = (first_subpage + 8).min(self.page_hashes.len());
                            self.page_hashes[first_subpage..end_subpage].fill(0);
                        }
                        self.volatile_shadows.clear_page(p);
                    }
                    if !self.pool.has_volatile_pages() {
                        self.volatile_shadows.reset();
                    }
                }
            }
        }
        if swept_all_volatile && (!force_volatile_sweep || ran_demote_check) {
            self.last_full_volatile_sweep_frame = cur_frame;
        }
        self.finalize_sync_changes(cache);
        if let Some(t0) = t_sync {
            let ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
            if full_swept || (force_volatile_sweep && will_sweep_volatile) {
                if force_volatile_sweep {
                    TP_SYNC_VOL_DIR_CNT.fetch_add(1, AtomicOrdering::Relaxed);
                    TP_SYNC_VOL_DIR_NS.fetch_add(ns, AtomicOrdering::Relaxed);
                } else {
                    TP_SYNC_VOL_GC_CNT.fetch_add(1, AtomicOrdering::Relaxed);
                    TP_SYNC_VOL_GC_NS.fetch_add(ns, AtomicOrdering::Relaxed);
                }
            } else {
                TP_SYNC_NONVOL_CNT.fetch_add(1, AtomicOrdering::Relaxed);
                TP_SYNC_NONVOL_NS.fetch_add(ns, AtomicOrdering::Relaxed);
            }
        }
    }

    #[inline]
    fn sync_if_needed(&mut self, cache: &mut TextureCache<R>) {
        if self.invalidator.has_pending_non_remap() {
            if self.invalidator.has_pending() {
                self.process_invalidations(cache);
            }
            if self.invalidator.has_pending_disposed() {
                self.process_disposed();
            }
            if self.invalidator.has_pending_host_swaps() {
                self.process_host_swaps();
            }
        }
        let ctx = self.pool.context();
        let ctx_seq = ctx.sequence_number();
        let volatile_gen = ctx.guest_tex_pool_barrier_gen();
        let cur_frame = ctx.frame_number();
        if cur_frame != self.last_clean_check_frame {
            self.pool.note_frame_clean_checks(cur_frame);
            self.last_clean_check_frame = cur_frame;
        }
        if self.pool.sequence_number() != ctx_seq || self.needs_eager_sync(cur_frame) {
            self.pool.set_sequence_number(ctx_seq);
            if self.needs_eager_sync(cur_frame)
                && !self.try_sync_precise_volatile_fast(cur_frame, cache)
            {
                self.sync_with_cache(cache, volatile_gen, cur_frame, false);
            }
        }
    }

    /// Re-evaluate sparsely mapped / previously-unmapped pool slots whenever
    /// the GPU page table has changed (e.g. `NVGPU_AS_IOCTL_REMAP` streaming
    /// tiles into a sparse 3D irradiance volume).
    ///
    /// Returns `true` only when at least one pool slot was invalidated or
    /// cleared by remapping.
    pub fn sync_remaps(
        &mut self,
        memory_manager: &MemoryManager,
        cache: &mut TextureCache<R>,
    ) -> bool {
        if self.unmapped_sparse_slots.is_empty()
            && self.partially_mapped_slots.is_empty()
            && !self.invalidator.has_pending_remaps()
        {
            self.last_remap_gen = memory_manager.remap_generation();
            return false;
        }
        let mut any_changed = false;
        if self.invalidator.has_pending_remaps() {
            any_changed |= self.process_pending_remaps(memory_manager, cache);
        }
        let remap_gen = memory_manager.remap_generation();
        if remap_gen == self.last_remap_gen {
            return any_changed;
        }
        self.last_remap_gen = remap_gen;

        let mut remap_changed = false;
        let mut changed_slots: Vec<usize> = Vec::new();
        let unmapped = std::mem::take(&mut self.unmapped_sparse_slots);
        let mut keep_unmapped = Vec::with_capacity(unmapped.len());
        for (idx, gpu_va, size, stamp) in unmapped {
            if self.pool.items().get(idx).is_some_and(Option::is_some) || !self.is_invalid_slot(idx)
            {
                continue;
            }
            if stamp.is_unchanged(memory_manager, gpu_va, size) {
                keep_unmapped.push((idx, gpu_va, size, stamp));
                continue;
            }
            Self::clear_invalid_slot(&mut self.invalid_map, idx);
            Self::clear_direct_suppressed_slot(&mut self.direct_suppressed_map, idx);
            self.clear_page_hash(idx);
            changed_slots.push(idx);
            remap_changed = true;
        }
        self.unmapped_sparse_slots = keep_unmapped;

        let pool_addr = self.pool.address();
        let slots = std::mem::take(&mut self.partially_mapped_slots);
        let mut keep = Vec::with_capacity(slots.len());
        for idx in slots {
            let Some(tex) = self.pool.items().get(idx).and_then(Option::as_ref).cloned() else {
                continue;
            };
            if tex.is_disposed() {
                self.pool.items_mut()[idx] = None;
                self.slot_meta[idx] = PoolSlotHotMeta::RESET;
                self.bump_slot_version(idx);
                changed_slots.push(idx);
                remap_changed = true;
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
                self.slot_meta[idx] = PoolSlotHotMeta::RESET;
                self.bump_slot_version(idx);
                Self::clear_invalid_slot(&mut self.invalid_map, idx);
                Self::clear_direct_suppressed_slot(&mut self.direct_suppressed_map, idx);
                if tex.decrement_pool_reference(pool_addr, idx as i32) {
                    cache.remove_texture_from_cache(&tex);
                }
                changed_slots.push(idx);
                remap_changed = true;
            }
        }
        self.partially_mapped_slots = keep;

        if remap_changed {
            let mut changed_mask = 0u64;
            for idx in changed_slots {
                self.note_direct_dirty_slot(idx);
                changed_mask |= 1u64 << (idx & 63);
            }
            self.pool.bump_modified_sequence();
            self.slot_bloom
                .push(self.pool.modified_sequence_number(), changed_mask);
            any_changed = true;
        }
        any_changed
    }

    fn record_unmapped_sparse_slot(
        &mut self,
        idx: usize,
        gpu_va: u64,
        size: u64,
        stamp: VaMappingStamp,
    ) {
        if let Some(entry) = self
            .unmapped_sparse_slots
            .iter_mut()
            .find(|(slot, _, _, _)| *slot == idx)
        {
            entry.1 = gpu_va;
            entry.2 = size;
            entry.3 = stamp;
        } else {
            self.unmapped_sparse_slots.push((idx, gpu_va, size, stamp));
        }
    }

    /// Populate slot `idx` with the texture `descriptor` was resolved to.
    fn install_texture(
        &mut self,
        idx: usize,
        descriptor: TextureDescriptor,
        texture: Arc<Texture<R>>,
        is_partially_mapped: bool,
    ) {
        texture.increment_pool_reference(
            self.pool.address(),
            idx as i32,
            descriptor.unpack_address(),
            Arc::downgrade(&self.invalidator),
        );
        self.pool.items_mut()[idx] = Some(texture);
        self.pool.descriptor_cache_mut()[idx] = descriptor;
        Self::clear_direct_suppressed_slot(&mut self.direct_suppressed_map, idx);
        Self::clear_direct_deferred_slot(&mut self.direct_deferred_map, idx);
        self.sync_volatile_shadow_slot(idx, &descriptor_words(&descriptor));
        self.slot_meta[idx] = PoolSlotHotMeta::RESET;
        self.bump_slot_version(idx);
        if idx < self.slot_checked_gen.len() {
            let (epoch, low_gen) =
                compact_vol_gen(self.pool.context().guest_tex_pool_barrier_gen());
            if self.slot_checked_epoch == epoch {
                self.slot_checked_gen[idx] = low_gen;
            }
        }
        if is_partially_mapped && !self.partially_mapped_slots.contains(&idx) {
            self.partially_mapped_slots.push(idx);
        }
    }

    /// Resolve a non-cached slot from its already-read [`TextureDescriptor`],
    /// recording empty/unmapped slots in `invalid_map`. Returns whether the slot
    /// is populated now. Supports sparse virtual
    /// textures whose leading pages are unmapped by resolving via
    /// [`MemoryManager::translate_first_mapped`] (matching C# `TextureCache.FindOrCreateTexture`).
    ///
    /// `flags` are those to create a texture with if there is none yet.
    fn resolve_slot_from_descriptor(
        &mut self,
        idx: usize,
        descriptor: TextureDescriptor,
        memory_manager: &MemoryManager,
        cache: &mut TextureCache<R>,
        flags: TextureSearchFlags,
    ) -> bool {
        self.resolve_slot_from_descriptor_inner(idx, descriptor, memory_manager, cache, flags, None)
    }

    fn resolve_slot_from_descriptor_inner(
        &mut self,
        idx: usize,
        descriptor: TextureDescriptor,
        memory_manager: &MemoryManager,
        cache: &mut TextureCache<R>,
        flags: TextureSearchFlags,
        mut batch_direct_scan_prepared: Option<&mut bool>,
    ) -> bool {
        // Sampled before reading the page table, so that a remap in the meantime
        // makes what is recorded below outdated.
        let remap_gen = memory_manager.remap_generation();
        let is_ampere = self.pool.context().is_ampere();
        let is_direct_scan = batch_direct_scan_prepared.is_some();
        let diag_scan = is_direct_scan && tp_diag_enabled();
        let t_recent = diag_scan.then(std::time::Instant::now);
        if let Some((texture, is_partially_mapped)) =
            self.recent_descriptors
                .find(&descriptor, remap_gen, |texture| {
                    descriptor_mapping_unchanged(&descriptor, texture, is_ampere, memory_manager)
                })
        {
            if tp_diag_enabled() {
                TP_GET_RECENT_CNT.fetch_add(1, AtomicOrdering::Relaxed);
            }
            if !flags.contains(TextureSearchFlags::FOR_DIRECT_BINDLESS)
                && texture.needs_synchronize()
            {
                texture.synchronize_memory();
            }
            texture.touch_used_frame(self.pool.context().frame_number());
            let was_in_tbo_reuse = texture.is_in_tbo_reuse_cache();
            let was_in_sparse_reuse = texture.is_in_sparse_reuse_cache();
            self.install_texture(idx, descriptor, texture, is_partially_mapped);
            if was_in_tbo_reuse {
                if let Some(installed) = self.pool.items()[idx].as_ref() {
                    cache.promote_tbo_from_reuse(installed);
                }
            } else if was_in_sparse_reuse {
                if let Some(installed) = self.pool.items()[idx].as_ref() {
                    cache.promote_sparse_from_reuse(installed);
                }
            }
            if let Some(t0) = t_recent {
                TP_SCAN_RESOLVE_FAST_NS.fetch_add(
                    u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    AtomicOrdering::Relaxed,
                );
            }
            return true;
        }

        // A pool index may point at an uninitialized guest heap slot;
        // reject null or out-of-range GPU VAs before decoding fields.
        let raw_gpu_va = descriptor.unpack_address();
        if raw_gpu_va == 0 || raw_gpu_va >= (1u64 << 40) {
            self.set_invalid_slot_with_descriptor(idx, descriptor);
            return false;
        }
        // Validate format unconditionally before decoding or allocating so
        // uninitialized / garbage bindless TIC slots pointing into mapped GPU
        // memory never fall back to `FormatInfo::DEFAULT` with bogus multi-GiB
        // dimensions.
        let fmt = descriptor.unpack_format();
        if fmt == 0 || format_table::try_get_texture_format(fmt, descriptor.unpack_srgb()).is_none()
        {
            self.set_invalid_slot_with_descriptor(idx, descriptor);
            return false;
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
            self.set_invalid_slot_with_descriptor(idx, descriptor);
            return false;
        }
        let size_info = info.calculate_size_info(layer_size);
        let total_size_u64 = size_info.total_size_u64;
        if total_size_u64 == 0 {
            self.set_invalid_slot_with_descriptor(idx, descriptor);
            return false;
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
                    let unmapped_stamp =
                        VaMappingStamp::snapshot(memory_manager, info.gpu_address, total_size_u64);
                    let first_mapped =
                        memory_manager.translate_first_mapped(info.gpu_address, total_size_u64);
                    if first_mapped == crate::memory::PTE_UNMAPPED {
                        self.set_invalid_slot_with_descriptor(idx, descriptor);
                        self.record_unmapped_sparse_slot(
                            idx,
                            info.gpu_address,
                            total_size_u64,
                            unmapped_stamp,
                        );
                        if let Some(t0) = t_sp {
                            TP_GET_SPARSE_CNT.fetch_add(1, AtomicOrdering::Relaxed);
                            TP_GET_SPARSE_NS.fetch_add(
                                u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                                AtomicOrdering::Relaxed,
                            );
                        }
                        return false;
                    }
                    cache.find_or_create_sparse_texture(info, size_info, memory_manager)
                };
            // Drain any overlap invalidations queued against sibling slots by
            // `find_or_create_sparse_texture` before installing `idx`.
            if self.invalidator.has_pending() {
                self.process_invalidations(cache);
            }
            // Follows remaps on its own, see `sync_sparse`.
            self.recent_descriptors
                .insert(descriptor, remap_gen, &texture, false);
            let was_in_sparse_reuse = texture.is_in_sparse_reuse_cache();
            self.install_texture(idx, descriptor, texture, false);
            if was_in_sparse_reuse {
                if let Some(installed) = self.pool.items()[idx].as_ref() {
                    cache.promote_sparse_from_reuse(installed);
                }
            }
            if let Some(t0) = t_sp {
                TP_GET_SPARSE_CNT.fetch_add(1, AtomicOrdering::Relaxed);
                TP_GET_SPARSE_NS.fetch_add(
                    u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    AtomicOrdering::Relaxed,
                );
            }
            return true;
        }

        if total_size_u64 > 1024 * 1024 * 1024 {
            self.set_invalid_slot_with_descriptor(idx, descriptor);
            return false;
        }
        let diag = tp_diag_enabled();
        let mut address = memory_manager.translate(info.gpu_address);
        let was_leading_unmapped = address == crate::memory::PTE_UNMAPPED;
        if was_leading_unmapped {
            let unmapped_stamp =
                VaMappingStamp::snapshot(memory_manager, info.gpu_address, total_size_u64);
            address = memory_manager.translate_first_mapped(info.gpu_address, total_size_u64);
            if address == crate::memory::PTE_UNMAPPED {
                self.set_invalid_slot_with_descriptor(idx, descriptor);
                self.record_unmapped_sparse_slot(
                    idx,
                    info.gpu_address,
                    total_size_u64,
                    unmapped_stamp,
                );
                return false;
            }
        }
        // Hoist `prepare_direct_scan_eviction` outside `t_res` so eviction
        // maintenance is not billed to `TP_SCAN_RESOLVE_CREATE_NS` (`rc`).
        if let Some(prepared) = batch_direct_scan_prepared.as_deref_mut() {
            if !*prepared {
                cache.prepare_direct_scan_eviction();
                *prepared = true;
            }
        }
        let t_res = diag.then(std::time::Instant::now);
        // Fast O(1) cache hit for transient/ring-buffer TIC slots (including
        // partially-mapped leading-hole textures whose first mapped PA resolved
        // via `translate_first_mapped`) pointing to an already-cached texture
        // whose GPU VA mapping is unchanged, avoiding multi-thousand-page
        // `get_physical_regions` walks on every bind.
        let (texture, is_partially_mapped) = if let Some(existing) = cache
            .find_matching_texture_fast(
                address,
                &info,
                TextureSearchFlags::FOR_SAMPLER | (flags & TextureSearchFlags::FOR_DIRECT_BINDLESS),
                memory_manager,
            ) {
            if !flags.contains(TextureSearchFlags::FOR_DIRECT_BINDLESS) {
                existing.synchronize_memory();
            }
            let pm = existing.is_partially_mapped();
            if let Some(t0) = t_res {
                let ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
                TP_GET_FAST_CNT.fetch_add(1, AtomicOrdering::Relaxed);
                TP_GET_FAST_NS.fetch_add(ns, AtomicOrdering::Relaxed);
                if diag_scan {
                    TP_SCAN_RESOLVE_FAST_NS.fetch_add(ns, AtomicOrdering::Relaxed);
                }
            }
            (existing, pm)
        } else {
            let map_stamp =
                memory_manager.snapshot_va_mapping_stamp(info.gpu_address, total_size_u64);
            let range = memory_manager.get_physical_regions(info.gpu_address, total_size_u64);
            let is_pm = range_is_partially_mapped(&range);
            let tex_opt = if batch_direct_scan_prepared.is_some() {
                cache.find_or_create_texture_for_direct_scan(
                    address,
                    info,
                    flags,
                    Some(range),
                    layer_size,
                )
            } else {
                cache.find_or_create_texture(address, info, flags, Some(range), layer_size)
            };
            let Some(tex) = tex_opt else {
                self.set_invalid_slot_with_descriptor(idx, descriptor);
                return false;
            };
            if tex.info().gpu_address == info.gpu_address && !tex.changed_mapping() {
                tex.set_va_mapping_stamp(map_stamp);
            }
            if let Some(t0) = t_res {
                let ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
                if was_leading_unmapped {
                    TP_GET_UNMAP_CNT.fetch_add(1, AtomicOrdering::Relaxed);
                    TP_GET_UNMAP_NS.fetch_add(ns, AtomicOrdering::Relaxed);
                } else {
                    TP_GET_SLOW_CNT.fetch_add(1, AtomicOrdering::Relaxed);
                    TP_GET_SLOW_NS.fetch_add(ns, AtomicOrdering::Relaxed);
                }
                if diag_scan {
                    TP_SCAN_RESOLVE_CREATE_NS.fetch_add(ns, AtomicOrdering::Relaxed);
                }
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
        // Drain any overlap invalidations queued against sibling slots by
        // `find_or_create_texture` before installing `idx`, so presynced
        // callers never observe stale overlapped slots later in the same commit.
        if self.invalidator.has_pending() {
            self.process_invalidations(cache);
        }
        self.recent_descriptors
            .insert(descriptor, remap_gen, &texture, is_partially_mapped);
        let was_in_tbo_reuse = texture.is_in_tbo_reuse_cache();
        self.install_texture(idx, descriptor, texture, is_partially_mapped);
        if was_in_tbo_reuse {
            if let Some(installed) = self.pool.items()[idx].as_ref() {
                cache.promote_tbo_from_reuse(installed);
            }
        }
        true
    }

    /// Resolve slot `slot` for a direct-from-pool bindless array.
    fn resolve_direct_slot(
        &mut self,
        slot: usize,
        descriptor: TextureDescriptor,
        memory_manager: &MemoryManager,
        cache: &mut TextureCache<R>,
        evict_prepared: &mut bool,
    ) -> Option<Arc<Texture<R>>> {
        // Already set for the first upload, which happens on creation.
        let flags = TextureSearchFlags::FOR_SAMPLER | TextureSearchFlags::FOR_DIRECT_BINDLESS;
        if !self.resolve_slot_from_descriptor_inner(
            slot,
            descriptor,
            memory_manager,
            cache,
            flags,
            Some(evict_prepared),
        ) {
            return None;
        }
        self.installed_direct_texture(slot, cache)
    }

    /// The texture that [`Self::install_texture`] just put into `slot` for a
    /// direct-from-pool bindless array. It is restored if only a placeholder is left,
    /// because the guest wrote a descriptor to use it.
    fn installed_direct_texture(
        &self,
        slot: usize,
        cache: &mut TextureCache<R>,
    ) -> Option<Arc<Texture<R>>> {
        let texture = self.pool.items()[slot].as_ref()?;
        texture.mark_direct_bindless();
        cache.restore_direct_placeholder(texture);
        Some(Arc::clone(texture))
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
        self.is_slot_unchanged_synced_vol_checked(id, expected, false, cache)
    }

    /// Like [`Self::is_slot_unchanged_synced`], skipping the redundant
    /// [`Self::validate_slot_volatile`] probe when `already_vol_validated` is
    /// `true`.
    #[inline]
    pub fn is_slot_unchanged_synced_vol_checked(
        &mut self,
        id: i32,
        expected: &Arc<Texture<R>>,
        already_vol_validated: bool,
        cache: &mut TextureCache<R>,
    ) -> bool {
        if !self.pool.is_valid_id(id) {
            return false;
        }
        if !already_vol_validated && self.pool.has_volatile_pages() {
            let volatile_gen = self.pool.context().guest_tex_pool_barrier_gen();
            self.validate_slot_volatile(id, volatile_gen, cache);
        }
        if self.invalidator.has_pending() {
            self.process_invalidations(cache);
        }
        if self.invalidator.has_pending_disposed() {
            self.process_disposed();
        }
        if self.invalidator.has_pending_host_swaps() {
            self.process_host_swaps();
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
        self.is_slot_empty_unchanged_synced_vol_checked(id, false, cache)
    }

    /// Like [`Self::is_slot_empty_unchanged_synced`], skipping the redundant
    /// [`Self::validate_slot_volatile`] probe when `already_vol_validated` is
    /// `true`.
    #[inline]
    pub fn is_slot_empty_unchanged_synced_vol_checked(
        &mut self,
        id: i32,
        already_vol_validated: bool,
        cache: &mut TextureCache<R>,
    ) -> bool {
        if !self.pool.is_valid_id(id) {
            return true;
        }
        if !already_vol_validated && self.pool.has_volatile_pages() {
            let volatile_gen = self.pool.context().guest_tex_pool_barrier_gen();
            self.validate_slot_volatile(id, volatile_gen, cache);
        }
        if self.invalidator.has_pending() {
            self.process_invalidations(cache);
        }
        if self.invalidator.has_pending_disposed() {
            self.process_disposed();
        }
        if self.invalidator.has_pending_host_swaps() {
            self.process_host_swaps();
        }
        let idx = id as usize;
        self.pool.items()[idx].is_none() && self.is_invalid_slot(idx)
    }

    /// Resolve descriptor `id` to its cached texture, creating it on a miss.
    ///
    /// Translates the descriptor's GPU address via `memory_manager` and
    /// synchronizes the pool with guest memory once per frame. Mirrors C#
    /// `TexturePool.Get`.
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
        if self.pool.has_volatile_pages() {
            let volatile_gen = self.pool.context().guest_tex_pool_barrier_gen();
            self.validate_slot_volatile(id, volatile_gen, cache);
        }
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

        if !self.populate_slot_synced(id, memory_manager, cache, diag) {
            return None;
        }
        let tex = self.pool.items()[id as usize].clone();
        if let Some(ref t) = tex {
            if t.is_evicted_placeholder() {
                t.ensure_vram_resident(false);
            }
            t.mark_cached_in_bindings();
        }
        tex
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
        self.get_synced_ref(id, memory_manager, cache).cloned()
    }

    /// Variant of [`Self::get_synced`] that lends the texture, for callers that
    /// mostly just look at it. [`Self::cached_entry`] lends it again afterwards,
    /// without borrowing the pool mutably.
    #[inline]
    pub fn get_synced_ref(
        &mut self,
        id: i32,
        memory_manager: &MemoryManager,
        cache: &mut TextureCache<R>,
    ) -> Option<&Arc<Texture<R>>> {
        if !self.pool.is_valid_id(id) {
            return None;
        }
        if self.pool.has_volatile_pages() {
            let volatile_gen = self.pool.context().guest_tex_pool_barrier_gen();
            self.validate_slot_volatile(id, volatile_gen, cache);
        }
        if self.invalidator.has_pending() {
            self.process_invalidations(cache);
        }
        if self.invalidator.has_pending_disposed() {
            self.process_disposed();
        }
        if self.invalidator.has_pending_host_swaps() {
            self.process_host_swaps();
        }
        if self.invalidator.has_pending_remaps() {
            self.process_pending_remaps(memory_manager, cache);
        }
        if !self.populate_slot_synced(id, memory_manager, cache, tp_diag_enabled()) {
            return None;
        }
        let tex = self.pool.items()[id as usize].as_ref();
        if let Some(t) = tex {
            if t.is_evicted_placeholder() {
                t.ensure_vram_resident(false);
            }
            t.mark_cached_in_bindings();
        }
        tex
    }

    /// Fused variant of [`Self::get_synced_ref`] and [`Self::cached_entry`]
    /// that resolves slot `id` and returns both its texture and cached
    /// [`TextureDescriptor`] in a single pool lookup.
    #[inline]
    pub fn get_synced_entry(
        &mut self,
        id: i32,
        memory_manager: &MemoryManager,
        cache: &mut TextureCache<R>,
    ) -> Option<(&Arc<Texture<R>>, &TextureDescriptor)> {
        if !self.pool.is_valid_id(id) {
            return None;
        }
        if self.pool.has_volatile_pages() {
            let volatile_gen = self.pool.context().guest_tex_pool_barrier_gen();
            self.validate_slot_volatile(id, volatile_gen, cache);
        }
        if self.invalidator.has_pending() {
            self.process_invalidations(cache);
        }
        if self.invalidator.has_pending_disposed() {
            self.process_disposed();
        }
        if self.invalidator.has_pending_host_swaps() {
            self.process_host_swaps();
        }
        if self.invalidator.has_pending_remaps() {
            self.process_pending_remaps(memory_manager, cache);
        }
        if !self.populate_slot_synced(id, memory_manager, cache, tp_diag_enabled()) {
            return None;
        }
        let idx = id as usize;
        let texture = self.pool.items()[idx].as_ref()?;
        if texture.is_evicted_placeholder() {
            texture.ensure_vram_resident(false);
        }
        texture.mark_cached_in_bindings();
        Some((texture, &self.pool.descriptor_cache()[idx]))
    }

    /// Pre-synced hot-path variant of [`Self::get_synced_entry`] for callers
    /// (specifically `TextureBindingsManager::commit_bindings`) that already
    /// ran [`Self::sync_remaps`] and [`Self::check_modified`] at the top of the
    /// current commit.
    ///
    /// Skips redundant `invalidator.has_pending()` / `has_pending_remaps()`
    /// atomic checks on hits, deduplicates [`Texture::touch_used_seq`] and
    /// [`Texture::touch_used_frame`] via compact per-slot metadata, and tracks
    /// `clean_dirty_gen` so clean slots skip [`Texture::synchronize_memory`]
    /// without chasing `Texture::sync_flags`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn get_presynced_entry(
        &mut self,
        id: i32,
        cur_seq: i32,
        cur_frame: u64,
        cur_dirty_gen: u64,
        memory_manager: &MemoryManager,
        cache: &mut TextureCache<R>,
    ) -> Option<PresyncedEntry<'_, R>> {
        let mut backing_cache_enabled = None;
        self.get_presynced_entry_vol_checked(
            id,
            cur_seq,
            cur_frame,
            cur_dirty_gen,
            false,
            &mut backing_cache_enabled,
            memory_manager,
            cache,
        )
    }

    /// Like [`Self::get_presynced_entry`], skipping the redundant
    /// [`Self::validate_slot_volatile_synced`] probe when `already_vol_validated` is
    /// `true` (caller already validated slot `id` for the current barrier gen)
    /// and sharing the caller's hoisted `backing_cache_enabled` cell.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn get_presynced_entry_vol_checked(
        &mut self,
        id: i32,
        cur_seq: i32,
        cur_frame: u64,
        cur_dirty_gen: u64,
        already_vol_validated: bool,
        backing_cache_enabled: &mut Option<bool>,
        memory_manager: &MemoryManager,
        cache: &mut TextureCache<R>,
    ) -> Option<PresyncedEntry<'_, R>> {
        self.get_presynced_entry_vol_checked_with_flags(
            id,
            cur_seq,
            cur_frame,
            cur_dirty_gen,
            already_vol_validated,
            backing_cache_enabled,
            TextureSearchFlags::FOR_SAMPLER,
            memory_manager,
            cache,
        )
    }

    /// Like [`Self::get_presynced_entry_vol_checked`], passing explicit
    /// `create_flags` (e.g. `FOR_SAMPLER | FOR_STORAGE` for storage images) on
    /// cold slot resolution so newly created host textures request required
    /// usage flags up front.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn get_presynced_entry_vol_checked_with_flags(
        &mut self,
        id: i32,
        cur_seq: i32,
        cur_frame: u64,
        cur_dirty_gen: u64,
        already_vol_validated: bool,
        backing_cache_enabled: &mut Option<bool>,
        create_flags: TextureSearchFlags,
        memory_manager: &MemoryManager,
        cache: &mut TextureCache<R>,
    ) -> Option<PresyncedEntry<'_, R>> {
        if !self.pool.is_valid_id(id) {
            return None;
        }
        if !already_vol_validated && self.pool.has_volatile_pages() {
            let volatile_gen = self.pool.context().guest_tex_pool_barrier_gen();
            self.validate_slot_volatile_synced(id, volatile_gen, backing_cache_enabled, cache);
        }
        let idx = id as usize;
        let cur_frame_u32 = cur_frame as u32;
        let hit_live = if let Some(tex) = &self.pool.items()[idx] {
            if tex.is_disposed() {
                self.pool.items_mut()[idx] = None;
                self.slot_meta[idx] = PoolSlotHotMeta::RESET;
                self.bump_slot_version(idx);
                false
            } else {
                let meta = &mut self.slot_meta[idx];
                if meta.last_touch_seq != cur_seq {
                    meta.last_touch_seq = cur_seq;
                    tex.touch_used_seq(cur_seq);
                }
                if meta.last_touch_frame != cur_frame_u32 {
                    meta.last_touch_frame = cur_frame_u32;
                    tex.touch_used_frame(cur_frame);
                }
                true
            }
        } else {
            false
        };

        let resolved_cold = if hit_live {
            if tp_diag_enabled() {
                TP_GET_HIT_CNT.fetch_add(1, AtomicOrdering::Relaxed);
            }
            false
        } else {
            if self.is_invalid_slot(idx) {
                return None;
            }
            let descriptor = self.pool.get_descriptor(id);
            if !self.resolve_slot_from_descriptor(
                idx,
                descriptor,
                memory_manager,
                cache,
                create_flags,
            ) {
                return None;
            }
            if let Some(tex) = &self.pool.items()[idx] {
                let meta = &mut self.slot_meta[idx];
                meta.last_touch_seq = cur_seq;
                tex.touch_used_seq(cur_seq);
                meta.last_touch_frame = cur_frame_u32;
                tex.touch_used_frame(cur_frame);
            }
            true
        };

        let pool_has_volatile = self.pool.has_volatile_pages();
        let pool_vol_promote_gen = self.volatile_promote_gen;
        let slot_on_volatile_page =
            Self::volatile_page_bit_is_set(&self.volatile_page_bits, idx >> 7);
        let texture = self.pool.items()[idx].as_ref()?;
        if texture.is_evicted_placeholder() {
            texture.ensure_vram_resident(false);
        }
        texture.mark_cached_in_bindings();
        let descriptor = &self.pool.descriptor_cache()[idx];
        let slot_version = self.slot_versions[idx];
        let meta = &mut self.slot_meta[idx];
        let slot_bloom = &self.slot_bloom;
        let needs_sync = meta.clean_dirty_gen == 0 || meta.clean_dirty_gen != cur_dirty_gen;
        Some(PresyncedEntry {
            texture,
            descriptor,
            needs_sync,
            resolved_cold,
            slot_version,
            pool_has_volatile,
            pool_vol_promote_gen,
            slot_on_volatile_page,
            clean_dirty_gen: &mut meta.clean_dirty_gen,
            slot_bloom,
        })
    }

    /// Make sure that slot `id` holds a live texture, and mark it as used.
    /// Returns `false` if there is none for its descriptor.
    #[inline]
    fn populate_slot_synced(
        &mut self,
        id: i32,
        memory_manager: &MemoryManager,
        cache: &mut TextureCache<R>,
        diag: bool,
    ) -> bool {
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
                let cur_seq = ctx.sequence_number();
                let cur_frame = ctx.frame_number();
                let cur_frame_u32 = cur_frame as u32;
                let meta = &mut self.slot_meta[idx];
                if meta.last_touch_seq != cur_seq {
                    meta.last_touch_seq = cur_seq;
                    tex.touch_used_seq(cur_seq);
                }
                if meta.last_touch_frame != cur_frame_u32 {
                    meta.last_touch_frame = cur_frame_u32;
                    tex.touch_used_frame(cur_frame);
                }
                return true;
            }
            self.pool.items_mut()[idx] = None;
            self.slot_meta[idx] = PoolSlotHotMeta::RESET;
            self.bump_slot_version(idx);
        }

        if self.is_invalid_slot(idx) {
            return false;
        }

        let descriptor = self.pool.get_descriptor(id);
        let flags = TextureSearchFlags::FOR_SAMPLER;
        self.resolve_slot_from_descriptor(idx, descriptor, memory_manager, cache, flags)
    }

    /// Decode descriptor `slot` from the already-synced `volatile_shadows` slab
    /// when present, otherwise from the batch-hoisted [`BackingPageCache`]
    /// linear DRAM backing page, falling back to `PhysicalMemory::read_bytes`
    /// only when backing pointers are unavailable.
    #[inline]
    fn read_direct_descriptor_fast_synced(
        &mut self,
        slot: usize,
        backing_cache_enabled: bool,
    ) -> TextureDescriptor {
        let full_page = slot >> 7;
        if let Some(shadow) = self.volatile_shadows.get(full_page) {
            let base = (slot & 127) * 4;
            let words = [
                shadow[base],
                shadow[base + 1],
                shadow[base + 2],
                shadow[base + 3],
            ];
            return descriptor_from_words(&words);
        }
        let page_addr = self.pool.address() + ((full_page as u64) << 12);
        let phys = self.pool.physical_memory();
        // SAFETY: `phys` owns this pool's backing view and `backing_cache_enabled`
        // was synchronized via `self.backing_pages.sync_generation(phys)` at entry
        // to `patch_direct_dirty_slots`.
        if let Some(words) = unsafe {
            self.backing_pages.with_page_synced(
                phys,
                full_page,
                page_addr,
                backing_cache_enabled,
                |guest_page| {
                    let base = (slot & 127) * 4;
                    [
                        u64::from_le(guest_page[base].load(AtomicOrdering::Relaxed)),
                        u64::from_le(guest_page[base + 1].load(AtomicOrdering::Relaxed)),
                        u64::from_le(guest_page[base + 2].load(AtomicOrdering::Relaxed)),
                        u64::from_le(guest_page[base + 3].load(AtomicOrdering::Relaxed)),
                    ]
                },
            )
        } {
            return descriptor_from_words(&words);
        }
        self.pool.get_descriptor(slot as i32)
    }

    /// Bulk-scan `[0, count)` for a direct-from-pool bindless texture/image array.
    ///
    /// Returns a borrowed dense slice of populated `(slot_idx, texture)` pairs
    /// (ascending on initial full scan, unordered after incremental
    /// `swap_remove`/`push` updates; callers should skip `slot_idx >= count`).
    ///
    /// Caches the populated snapshot on the pool keyed by
    /// `(modified_sequence_number, limit, global_texture_invalidate_gen)` so
    /// multiple graphics/compute stages and bindless array targets share a single
    /// pool scan per TIC modification with zero heap allocations or `Arc::clone`s.
    pub fn scan_populated_direct_ref(
        &mut self,
        count: i32,
        wanted_targets_mask: u16,
        memory_manager: &MemoryManager,
        cache: &mut TextureCache<R>,
    ) -> &[(i32, Arc<Texture<R>>)] {
        self.scan_populated_direct_ref_inner(
            count,
            wanted_targets_mask,
            None,
            memory_manager,
            cache,
        )
    }

    /// Presynced variant of [`Self::scan_populated_direct_ref`] for callers
    /// (such as `TextureBindingsManager::commit_bindings`) that already ran
    /// [`Self::sync_volatile_for_direct`] and [`Self::sync_remaps`] for
    /// `(synced_vol_gen, synced_remap_gen)` on this commit, skipping redundant
    /// pool-barrier and remap synchronization when no new changes arrived.
    pub fn scan_populated_direct_ref_presynced(
        &mut self,
        count: i32,
        wanted_targets_mask: u16,
        synced_vol_gen: u64,
        synced_remap_gen: u64,
        memory_manager: &MemoryManager,
        cache: &mut TextureCache<R>,
    ) -> &[(i32, Arc<Texture<R>>)] {
        self.scan_populated_direct_ref_inner(
            count,
            wanted_targets_mask,
            Some((synced_vol_gen, synced_remap_gen)),
            memory_manager,
            cache,
        )
    }

    fn scan_populated_direct_ref_inner(
        &mut self,
        count: i32,
        wanted_targets_mask: u16,
        presynced: Option<(u64, u64)>,
        memory_manager: &MemoryManager,
        cache: &mut TextureCache<R>,
    ) -> &[(i32, Arc<Texture<R>>)] {
        let limit = (count.max(0) as usize).min(self.pool.items().len());
        if limit == 0 {
            return &[];
        }

        let added_mask = wanted_targets_mask & !self.direct_wanted_targets_mask;
        if added_mask != 0 {
            self.direct_wanted_targets_mask |= added_mask;
            if self.direct_populated_seq == i32::MIN {
                self.direct_dirty_full_rebuild = true;
                self.clear_direct_dirty_all();
            }
        }

        // Direct-from-pool bindless arrays observe only `[0, limit)`, so cap the
        // volatile sweep to `0..limit.div_ceil(128)` pages (avoiding scanning
        // trailing transient ring pages past the bindless array). Combine
        // non-volatile + volatile sweeps into a single `sync_with_cache_capped`
        // pass when a volatile sweep is due, and skip redundant sync/remap
        // work when the caller already synchronized `(synced_vol_gen, synced_remap_gen)`.
        if let Some((synced_vol_gen, synced_remap_gen)) = presynced {
            if self.invalidator.has_pending() {
                self.process_invalidations(cache);
            }
            if self.invalidator.has_pending_disposed() {
                self.process_disposed();
            }
            if self.invalidator.has_pending_host_swaps() {
                self.process_host_swaps();
            }
            if self.pool.has_volatile_pages() {
                let cap_pages = limit.div_ceil(128);
                let vol_already_synced = self.last_direct_vol_gen == synced_vol_gen
                    && self.last_direct_vol_pages >= cap_pages;
                if !vol_already_synced {
                    let ctx = self.pool.context();
                    let volatile_gen = ctx.guest_tex_pool_barrier_gen();
                    let cur_frame = ctx.frame_number();
                    if self.needs_volatile_sync_for_direct(volatile_gen, limit) {
                        let _ =
                            self.sync_volatile_for_direct(volatile_gen, limit, cur_frame, cache);
                    }
                }
            }
            if self.pool.needs_non_volatile_sync() {
                self.sync_if_needed(cache);
            }
            if self.invalidator.has_pending_remaps() || self.last_remap_gen != synced_remap_gen {
                let _ = self.sync_remaps(memory_manager, cache);
            }
        } else {
            let ctx = self.pool.context();
            let volatile_gen = ctx.guest_tex_pool_barrier_gen();
            let cur_frame = ctx.frame_number();
            if self.needs_volatile_sync_for_direct(volatile_gen, limit) {
                let _ = self.sync_volatile_for_direct(volatile_gen, limit, cur_frame, cache);
            } else {
                self.sync_if_needed(cache);
            }
            let _ = self.sync_remaps(memory_manager, cache);
        }
        if self.invalidator.has_pending_disposed() {
            self.process_disposed();
        }
        if self.invalidator.has_pending_host_swaps() {
            self.process_host_swaps();
        }
        if self.has_due_suppressed_slots() {
            self.retry_suppressed_slots(cache);
        }

        let mut cur_seq = self.pool.modified_sequence_number();
        let cur_inv_gen = super::texture::direct_bindless_oob_dispose_gen();
        let has_deferred_for_wanted =
            (self.direct_deferred_targets_mask & wanted_targets_mask) != 0;
        let seq_unchanged =
            self.direct_populated_seq == cur_seq && self.direct_populated_limit >= limit;
        if seq_unchanged
            && added_mask == 0
            && !has_deferred_for_wanted
            && self.direct_populated_inv_gen == cur_inv_gen
        {
            return &self.direct_populated;
        }

        // Every out-of-band disposal of a texture owned by this pool pushed its
        // slot ID into `self.invalidator.pending_disposed` (or `pending_ids`)
        // BEFORE bumping `direct_bindless_oob_dispose_gen()`, and `process_disposed()`
        // / `process_invalidations()` above already marked `direct_dirty_bitmap`
        // and bumped `modified_sequence_number()` in O(disposed). If `seq_unchanged`
        // still holds and no deferred slots match `wanted_targets_mask`, zero
        // entries in `direct_populated` were disposed — advance
        // `direct_populated_inv_gen` in O(1) without O(N)-walking `direct_populated`.
        if seq_unchanged
            && added_mask == 0
            && !has_deferred_for_wanted
            && !self.direct_dirty_full_rebuild
        {
            self.direct_populated_inv_gen = cur_inv_gen;
            return &self.direct_populated;
        }
        let mut direct_evict_prepared = false;
        let can_patch = self.direct_populated_seq != i32::MIN && !self.direct_dirty_full_rebuild;
        if can_patch {
            let old_limit = self.direct_populated_limit;
            let need_tail_expand = limit > old_limit;
            if !self.direct_dirty_any
                && !has_deferred_for_wanted
                && added_mask == 0
                && !need_tail_expand
            {
                // Page was touched by CPU without modifying any live or valid
                // descriptor: advance sequence in O(1) while preserving
                // `direct_deltas` so bindless arrays never fall back to a full rebuild.
                self.direct_populated_seq = cur_seq;
                self.direct_populated_inv_gen = cur_inv_gen;
                return &self.direct_populated;
            }
            let mut overflowed = false;
            if self.direct_dirty_any || has_deferred_for_wanted {
                overflowed = self.patch_direct_dirty_slots(
                    old_limit,
                    wanted_targets_mask,
                    memory_manager,
                    cache,
                    &mut direct_evict_prepared,
                );
            }
            let mut scanned_missing = false;
            if !overflowed && added_mask != 0 && old_limit > 0 {
                // Incrementally widen `direct_populated` for newly requested
                // target bits without clearing existing entries or resetting
                // `direct_deltas` for sibling bindless arrays.
                self.scan_missing_direct_range(
                    0,
                    old_limit,
                    added_mask,
                    memory_manager,
                    cache,
                    &mut direct_evict_prepared,
                );
                scanned_missing = true;
            }
            if !overflowed && need_tail_expand {
                let full_mask = self.direct_wanted_targets_mask;
                self.scan_missing_direct_range(
                    old_limit,
                    limit,
                    full_mask,
                    memory_manager,
                    cache,
                    &mut direct_evict_prepared,
                );
                self.direct_populated_limit = limit;
                scanned_missing = true;
            }
            let scan_limit = self.direct_populated_limit;
            if !overflowed && scanned_missing && self.direct_dirty_any {
                // Resolve any secondary overlap invalidations triggered while
                // populating newly added targets/tail slots.
                overflowed = self.patch_direct_dirty_slots(
                    scan_limit,
                    wanted_targets_mask,
                    memory_manager,
                    cache,
                    &mut direct_evict_prepared,
                );
            }
            self.clear_direct_dirty_tail(scan_limit);
            if overflowed {
                self.direct_dirty_full_rebuild = true;
                self.clear_direct_dirty_all();
            } else {
                cache.finish_direct_scan_batch();
                self.direct_populated_seq = self.pool.modified_sequence_number();
                self.direct_populated_inv_gen = super::texture::direct_bindless_oob_dispose_gen();
                return &self.direct_populated;
            }
        }
        cur_seq = self.pool.modified_sequence_number();
        if !direct_evict_prepared {
            cache.prepare_direct_scan_eviction();
            direct_evict_prepared = true;
        }
        let mut astc_batch: Vec<ColdAstcBatchItem> = Vec::new();
        let mut astc_batch_bytes = 0u64;

        const CHUNK_SLOTS: usize = 1024; // 1024 * 32B = 32 KiB per bulk read
        const DESC_BYTES: usize = DESCRIPTOR_SIZE as usize;

        // If a full rescan is forced solely by an out-of-band texture disposal
        // (no guest pool write bumped `modified_sequence_number`), bump the
        // sequence now so sibling bindless arrays see `pools_changed` and drop
        // any stale descriptors.
        if self.direct_populated_seq == cur_seq && self.direct_populated_inv_gen != cur_inv_gen {
            self.pool.bump_modified_sequence();
            cur_seq = self.pool.modified_sequence_number();
            self.slot_bloom.push_bulk(cur_seq);
        }

        let scan_limit = limit.max(self.direct_populated_limit);
        for &(slot_idx, _) in &self.direct_populated {
            if let Ok(idx) = usize::try_from(slot_idx) {
                if let Some(pos) = self.direct_slot_to_pos.get_mut(idx) {
                    *pos = u32::MAX;
                }
            }
        }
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
                        self.slot_meta[idx] = PoolSlotHotMeta::RESET;
                        self.bump_slot_version(idx);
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
                    let wanted_mask = self.direct_wanted_targets_mask;
                    let items = self.pool.items();
                    for (slot, item) in items[chunk_start..chunk_end].iter().enumerate() {
                        if let Some(tex) = item {
                            if (wanted_mask & direct_target_bit(tex.info().target)) == 0 {
                                continue;
                            }
                            tex.mark_direct_bindless();
                            let abs_slot = chunk_start + slot;
                            let new_pos = self.direct_populated.len() as u32;
                            self.direct_populated
                                .push((abs_slot as i32, Arc::clone(tex)));
                            self.direct_slot_to_pos[abs_slot] = new_pos;
                        }
                    }
                }
                chunk_start = chunk_end;
                continue;
            }

            // Bulk-read the chunk's guest descriptors in a single call.
            // Sample the barrier generation *before* `read_bytes` so any
            // concurrent guest write + barrier arriving after the read stays
            // strictly newer than `slot_checked_gen`.
            let pre_read_vol_gen = if self.slot_checked_gen.is_empty() {
                None
            } else {
                Some(compact_vol_gen(
                    self.pool.context().guest_tex_pool_barrier_gen(),
                ))
            };
            let byte_len = (chunk_end - chunk_start) * DESC_BYTES;
            if chunk_buf.len() < byte_len {
                chunk_buf.resize(byte_len, 0);
            }
            let chunk_addr = pool_base + (chunk_start as u64) * DESCRIPTOR_SIZE;
            self.pool
                .physical_memory()
                .read_bytes(chunk_addr, &mut chunk_buf[..byte_len]);

            let wanted_mask = self.direct_wanted_targets_mask;
            let mut slot = chunk_start;
            while slot < chunk_end {
                if (slot & 63) == 0 && slot + 64 <= chunk_end {
                    let word = slot >> 6;
                    if self.invalid_map[word] == u64::MAX {
                        slot += 64;
                        continue;
                    }
                    let word_off = (slot - chunk_start) * DESC_BYTES;
                    if self.pool.items()[slot..slot + 64]
                        .iter()
                        .all(Option::is_none)
                        && bytes_all_zero(&chunk_buf[word_off..word_off + 64 * DESC_BYTES])
                    {
                        self.mark_invalid_zero_word(word, slot, pre_read_vol_gen);
                        slot += 64;
                        continue;
                    }
                }
                let word_end = ((slot + 64) & !63).min(chunk_end);
                for s in slot..word_end {
                    if let Some(tex) = &self.pool.items()[s] {
                        if !tex.is_disposed() {
                            if (wanted_mask & direct_target_bit(tex.info().target)) != 0 {
                                tex.mark_direct_bindless();
                                let new_pos = self.direct_populated.len() as u32;
                                self.direct_populated.push((s as i32, Arc::clone(tex)));
                                self.direct_slot_to_pos[s] = new_pos;
                            }
                            continue;
                        }
                        self.pool.items_mut()[s] = None;
                        self.slot_meta[s] = PoolSlotHotMeta::RESET;
                        self.bump_slot_version(s);
                    }
                    if self.is_invalid_slot(s) {
                        continue;
                    }
                    let off = (s - chunk_start) * DESC_BYTES;
                    let words = descriptor_words_from_bytes(&chunk_buf[off..off + DESC_BYTES]);
                    if (words[0] | words[1] | words[2] | words[3]) == 0 {
                        if Self::is_direct_suppressed_slot(&self.direct_suppressed_map, s) {
                            Self::clear_direct_suppressed_slot(&mut self.direct_suppressed_map, s);
                        }
                        self.set_invalid_slot_zero(s, pre_read_vol_gen);
                        continue;
                    }
                    if Self::is_direct_suppressed_slot(&self.direct_suppressed_map, s) {
                        if descriptor_words(&self.pool.descriptor_cache()[s]) == words {
                            continue;
                        }
                        Self::clear_direct_suppressed_slot(&mut self.direct_suppressed_map, s);
                    }
                    let desc = descriptor_from_words(&words);
                    if (wanted_mask & direct_target_bit(descriptor_host_target(&desc))) == 0 {
                        continue;
                    }
                    if let DirectSlotResolve::Resolved(tex) = self
                        .resolve_direct_slot_or_queue_astc(
                            s,
                            desc,
                            memory_manager,
                            cache,
                            &mut direct_evict_prepared,
                            &mut astc_batch,
                            &mut astc_batch_bytes,
                            false,
                            None,
                        )
                    {
                        let new_pos = self.direct_populated.len() as u32;
                        self.direct_populated.push((s as i32, tex));
                        self.direct_slot_to_pos[s] = new_pos;
                    }
                }
                slot = word_end;
            }

            chunk_start = chunk_end;
        }
        if !astc_batch.is_empty() {
            self.flush_cold_astc_batch(
                &mut astc_batch,
                &mut astc_batch_bytes,
                false,
                None,
                cache,
                &mut direct_evict_prepared,
            );
        }
        cache.finish_direct_scan_batch();

        // Creating textures may have evicted some that this scan had already added.
        self.process_invalidations(cache);
        self.process_disposed();
        cur_seq = self.pool.modified_sequence_number();

        self.direct_chunk_buf = chunk_buf;
        self.direct_populated_seq = cur_seq;
        self.direct_populated_limit = scan_limit;
        self.direct_populated_inv_gen = super::texture::direct_bindless_oob_dispose_gen();
        self.clear_direct_dirty_all();
        self.direct_dirty_full_rebuild = false;
        self.direct_deltas.reset(cur_seq);
        &self.direct_populated
    }

    /// Updates `direct_populated`, `direct_slot_to_pos`, `slot_bloom`, and
    /// `direct_deltas` for a single resolved slot during incremental delta
    /// patching or full direct scan.
    fn record_direct_slot_resolution(
        &mut self,
        slot: usize,
        resolved: Option<Arc<Texture<R>>>,
        emit_deltas: bool,
        cur_seq: Option<&mut i32>,
    ) {
        let slot_i32 = slot as i32;
        let cur_pos = self.direct_slot_to_pos[slot];
        let changed = if cur_pos != u32::MAX {
            let pos = cur_pos as usize;
            if let Some(new_tex) = resolved {
                if Arc::ptr_eq(&self.direct_populated[pos].1, &new_tex) {
                    false
                } else {
                    self.direct_populated[pos].1 = new_tex;
                    true
                }
            } else {
                self.direct_populated.swap_remove(pos);
                self.direct_slot_to_pos[slot] = u32::MAX;
                if let Some(&(moved_slot, _)) = self.direct_populated.get(pos) {
                    self.direct_slot_to_pos[moved_slot as usize] = pos as u32;
                }
                true
            }
        } else if let Some(new_tex) = resolved {
            let new_pos = self.direct_populated.len() as u32;
            self.direct_populated.push((slot_i32, new_tex));
            self.direct_slot_to_pos[slot] = new_pos;
            true
        } else {
            false
        };
        if changed && emit_deltas {
            if let Some(cur_seq) = cur_seq {
                if self.direct_populated_seq == *cur_seq {
                    self.pool.bump_modified_sequence();
                    *cur_seq = self.pool.modified_sequence_number();
                    self.slot_bloom.push(*cur_seq, 1u64 << (slot & 63));
                } else {
                    *cur_seq = self.pool.modified_sequence_number();
                }
                self.direct_deltas.push(*cur_seq, slot_i32);
            }
        }
    }

    /// Resolves `slot` for a direct-bindless scan immediately unless it is a
    /// cold, non-overlapping software-ASTC texture (`!caps.supports_astc_compression`),
    /// in which case it queues the descriptor into `astc_batch` for two-phase
    /// parallel pre-decode across `SparseTilePool`.
    #[allow(clippy::too_many_arguments)]
    fn resolve_direct_slot_or_queue_astc(
        &mut self,
        slot: usize,
        descriptor: TextureDescriptor,
        memory_manager: &MemoryManager,
        cache: &mut TextureCache<R>,
        evict_prepared: &mut bool,
        astc_batch: &mut Vec<ColdAstcBatchItem>,
        astc_batch_bytes: &mut u64,
        emit_deltas: bool,
        mut cur_seq: Option<&mut i32>,
    ) -> DirectSlotResolve<R> {
        const COLD_ASTC_BATCH_MAX_ITEMS: usize = 32;
        const COLD_ASTC_BATCH_MAX_BYTES: u64 = 32 * 1024 * 1024;
        const SPARSE_VT_THRESHOLD: u64 = 256 * 1024 * 1024;

        let caps = self.pool.context().capabilities();
        if caps.supports_astc_compression {
            return match self.resolve_direct_slot(
                slot,
                descriptor,
                memory_manager,
                cache,
                evict_prepared,
            ) {
                Some(tex) => DirectSlotResolve::Resolved(tex),
                None => DirectSlotResolve::Empty,
            };
        }

        // Fast-check descriptor format before doing any work: non-ASTC slots go
        // straight through `resolve_direct_slot`.
        let fmt = descriptor.unpack_format();
        let is_astc_desc = fmt != 0
            && format_table::try_get_texture_format(fmt, descriptor.unpack_srgb())
                .is_some_and(|fi| fi.format.is_astc());
        if !is_astc_desc {
            return match self.resolve_direct_slot(
                slot,
                descriptor,
                memory_manager,
                cache,
                evict_prepared,
            ) {
                Some(tex) => DirectSlotResolve::Resolved(tex),
                None => DirectSlotResolve::Empty,
            };
        }

        // Try `recent_descriptors` first.
        let remap_gen = memory_manager.remap_generation();
        let is_ampere = self.pool.context().is_ampere();
        let diag = tp_diag_enabled();
        let t_recent = diag.then(std::time::Instant::now);
        if let Some((texture, is_partially_mapped)) =
            self.recent_descriptors
                .find(&descriptor, remap_gen, |texture| {
                    descriptor_mapping_unchanged(&descriptor, texture, is_ampere, memory_manager)
                })
        {
            if diag {
                TP_GET_RECENT_CNT.fetch_add(1, AtomicOrdering::Relaxed);
            }
            texture.touch_used_frame(self.pool.context().frame_number());
            let was_in_tbo_reuse = texture.is_in_tbo_reuse_cache();
            let was_in_sparse_reuse = texture.is_in_sparse_reuse_cache();
            self.install_texture(slot, descriptor, texture, is_partially_mapped);
            if was_in_tbo_reuse {
                if let Some(installed) = self.pool.items()[slot].as_ref() {
                    cache.promote_tbo_from_reuse(installed);
                }
            } else if was_in_sparse_reuse {
                if let Some(installed) = self.pool.items()[slot].as_ref() {
                    cache.promote_sparse_from_reuse(installed);
                }
            }
            if let Some(t0) = t_recent {
                TP_SCAN_RESOLVE_FAST_NS.fetch_add(
                    u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    AtomicOrdering::Relaxed,
                );
            }
            return match self.installed_direct_texture(slot, cache) {
                Some(tex) => DirectSlotResolve::Resolved(tex),
                None => DirectSlotResolve::Empty,
            };
        }

        let raw_gpu_va = descriptor.unpack_address();
        if raw_gpu_va == 0 || raw_gpu_va >= (1u64 << 40) {
            self.set_invalid_slot_with_descriptor(slot, descriptor);
            return DirectSlotResolve::Empty;
        }
        let (info, layer_size) = get_info_with_ampere(&descriptor, is_ampere);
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
            self.set_invalid_slot_with_descriptor(slot, descriptor);
            return DirectSlotResolve::Empty;
        }
        let size_info = info.calculate_size_info(layer_size);
        let total_size_u64 = size_info.total_size_u64;
        if total_size_u64 == 0 {
            self.set_invalid_slot_with_descriptor(slot, descriptor);
            return DirectSlotResolve::Empty;
        }
        if info.is_linear || total_size_u64 > SPARSE_VT_THRESHOLD {
            return match self.resolve_direct_slot(
                slot,
                descriptor,
                memory_manager,
                cache,
                evict_prepared,
            ) {
                Some(tex) => DirectSlotResolve::Resolved(tex),
                None => DirectSlotResolve::Empty,
            };
        }

        let mut address = memory_manager.translate(info.gpu_address);
        if address == crate::memory::PTE_UNMAPPED {
            let unmapped_stamp =
                VaMappingStamp::snapshot(memory_manager, info.gpu_address, total_size_u64);
            address = memory_manager.translate_first_mapped(info.gpu_address, total_size_u64);
            if address == crate::memory::PTE_UNMAPPED {
                self.set_invalid_slot_with_descriptor(slot, descriptor);
                self.record_unmapped_sparse_slot(
                    slot,
                    info.gpu_address,
                    total_size_u64,
                    unmapped_stamp,
                );
                return DirectSlotResolve::Empty;
            }
        }

        let flags = TextureSearchFlags::FOR_SAMPLER | TextureSearchFlags::FOR_DIRECT_BINDLESS;
        let t_fast = diag.then(std::time::Instant::now);
        if let Some(existing) =
            cache.find_matching_texture_fast(address, &info, flags, memory_manager)
        {
            let pm = existing.is_partially_mapped();
            if let Some(t0) = t_fast {
                let ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
                TP_GET_FAST_CNT.fetch_add(1, AtomicOrdering::Relaxed);
                TP_GET_FAST_NS.fetch_add(ns, AtomicOrdering::Relaxed);
                TP_SCAN_RESOLVE_FAST_NS.fetch_add(ns, AtomicOrdering::Relaxed);
            }
            if self.invalidator.has_pending() {
                self.process_invalidations(cache);
            }
            self.recent_descriptors
                .insert(descriptor, remap_gen, &existing, pm);
            self.install_texture(slot, descriptor, existing, pm);
            return match self.installed_direct_texture(slot, cache) {
                Some(tex) => DirectSlotResolve::Resolved(tex),
                None => DirectSlotResolve::Empty,
            };
        }

        let map_stamp = memory_manager.snapshot_va_mapping_stamp(info.gpu_address, total_size_u64);
        let range = memory_manager.get_physical_regions(info.gpu_address, total_size_u64);
        let is_pm = range_is_partially_mapped(&range);

        let overlaps_batch = astc_batch.iter().any(|b| b.range.overlaps_with(&range));
        if overlaps_batch {
            self.flush_cold_astc_batch(
                astc_batch,
                astc_batch_bytes,
                emit_deltas,
                cur_seq.as_deref_mut(),
                cache,
                evict_prepared,
            );
        }

        if cache.has_overlap_range_multi(&range) {
            if !*evict_prepared {
                cache.prepare_direct_scan_eviction();
                *evict_prepared = true;
            }
            let t_res = diag.then(std::time::Instant::now);
            let Some(tex) = cache.find_or_create_texture_for_direct_scan(
                address,
                info,
                flags,
                Some(range),
                layer_size,
            ) else {
                self.set_invalid_slot_with_descriptor(slot, descriptor);
                return DirectSlotResolve::Empty;
            };
            if tex.info().gpu_address == info.gpu_address && !tex.changed_mapping() {
                tex.set_va_mapping_stamp(map_stamp);
            }
            if let Some(t0) = t_res {
                let ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
                TP_GET_SLOW_CNT.fetch_add(1, AtomicOrdering::Relaxed);
                TP_GET_SLOW_NS.fetch_add(ns, AtomicOrdering::Relaxed);
                TP_SCAN_RESOLVE_CREATE_NS.fetch_add(ns, AtomicOrdering::Relaxed);
            }
            if self.invalidator.has_pending() {
                self.process_invalidations(cache);
            }
            self.recent_descriptors
                .insert(descriptor, remap_gen, &tex, is_pm);
            self.install_texture(slot, descriptor, tex, is_pm);
            return match self.installed_direct_texture(slot, cache) {
                Some(tex) => DirectSlotResolve::Resolved(tex),
                None => DirectSlotResolve::Empty,
            };
        }

        *astc_batch_bytes = astc_batch_bytes.saturating_add(total_size_u64);
        astc_batch.push(ColdAstcBatchItem {
            slot,
            address,
            descriptor,
            info,
            size_info,
            range,
            map_stamp,
            remap_gen,
            is_partially_mapped: is_pm,
            layer_size,
        });
        if astc_batch.len() >= COLD_ASTC_BATCH_MAX_ITEMS
            || *astc_batch_bytes >= COLD_ASTC_BATCH_MAX_BYTES
        {
            self.flush_cold_astc_batch(
                astc_batch,
                astc_batch_bytes,
                emit_deltas,
                cur_seq,
                cache,
                evict_prepared,
            );
        }
        DirectSlotResolve::DeferredAstc
    }

    /// Executes Pass 2 + Pass 3 for a batch of cold, non-overlapping software
    /// ASTC textures collected during a direct-bindless scan. Single-item
    /// batches use the normal strip-parallel path; 2+ items deswizzle and
    /// decode in parallel across `SparseTilePool` in a single barrier.
    fn flush_cold_astc_batch(
        &mut self,
        batch: &mut Vec<ColdAstcBatchItem>,
        batch_bytes: &mut u64,
        emit_deltas: bool,
        mut cur_seq: Option<&mut i32>,
        cache: &mut TextureCache<R>,
        evict_prepared: &mut bool,
    ) {
        *batch_bytes = 0;
        if batch.is_empty() {
            return;
        }
        let diag = tp_diag_enabled();
        if !*evict_prepared {
            cache.prepare_direct_scan_eviction();
            *evict_prepared = true;
        }
        if batch.len() == 1 {
            let item = batch.pop().expect("non-empty batch");
            let flags = TextureSearchFlags::FOR_SAMPLER | TextureSearchFlags::FOR_DIRECT_BINDLESS;
            let t_res = diag.then(std::time::Instant::now);
            let tex_opt = cache.find_or_create_texture_for_direct_scan(
                item.address,
                item.info,
                flags,
                Some(item.range),
                item.layer_size,
            );
            let Some(tex) = tex_opt else {
                self.set_invalid_slot_with_descriptor(item.slot, item.descriptor);
                self.record_direct_slot_resolution(item.slot, None, emit_deltas, cur_seq);
                return;
            };
            if tex.info().gpu_address == item.info.gpu_address && !tex.changed_mapping() {
                tex.set_va_mapping_stamp(item.map_stamp);
            }
            if let Some(t0) = t_res {
                let ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
                TP_GET_SLOW_CNT.fetch_add(1, AtomicOrdering::Relaxed);
                TP_GET_SLOW_NS.fetch_add(ns, AtomicOrdering::Relaxed);
                TP_SCAN_RESOLVE_CREATE_NS.fetch_add(ns, AtomicOrdering::Relaxed);
            }
            if self.invalidator.has_pending() {
                self.process_invalidations(cache);
            }
            self.recent_descriptors.insert(
                item.descriptor,
                item.remap_gen,
                &tex,
                item.is_partially_mapped,
            );
            self.install_texture(item.slot, item.descriptor, tex, item.is_partially_mapped);
            let resolved = self.pool.items()[item.slot].as_ref().map(|installed| {
                installed.mark_direct_bindless();
                Arc::clone(installed)
            });
            self.record_direct_slot_resolution(item.slot, resolved, emit_deltas, cur_seq);
            return;
        }

        let t_batch = diag.then(std::time::Instant::now);
        let batch_len = batch.len();
        let mut prepared: Vec<(ColdAstcBatchMeta, Arc<Texture<R>>)> = Vec::with_capacity(batch_len);
        for item in batch.drain(..) {
            let meta = ColdAstcBatchMeta {
                slot: item.slot,
                descriptor: item.descriptor,
                gpu_address: item.info.gpu_address,
                map_stamp: item.map_stamp,
                remap_gen: item.remap_gen,
                is_partially_mapped: item.is_partially_mapped,
            };
            let tex = cache.prepare_cold_astc_texture_for_direct_scan(
                item.info,
                item.size_info,
                item.range,
            );
            prepared.push((meta, tex));
        }

        let mut decoded: Vec<Vec<u8>> = (0..prepared.len()).map(|_| Vec::new()).collect();
        #[derive(Clone, Copy)]
        struct SendVecPtr(*mut Vec<u8>);
        // SAFETY: Each index `i` writes exclusively to `decoded[i]`.
        unsafe impl Send for SendVecPtr {}
        unsafe impl Sync for SendVecPtr {}
        let out_ptr = SendVecPtr(decoded.as_mut_ptr());
        super::sparse_virtual_texture::parallel_for_sparse_pool(prepared.len(), &|i| {
            let host_data = prepared[i].1.preconvert_guest_data();
            let ptr = out_ptr;
            // SAFETY: `i < prepared.len() == decoded.len()` and each index is unique.
            unsafe {
                *ptr.0.add(i) = host_data;
            }
        });

        for ((meta, tex), host_data) in prepared.into_iter().zip(decoded) {
            let tex = cache.finish_cold_astc_texture_for_direct_scan(tex, host_data);
            if tex.info().gpu_address == meta.gpu_address && !tex.changed_mapping() {
                tex.set_va_mapping_stamp(meta.map_stamp);
            }
            if self.invalidator.has_pending() {
                self.process_invalidations(cache);
            }
            self.recent_descriptors.insert(
                meta.descriptor,
                meta.remap_gen,
                &tex,
                meta.is_partially_mapped,
            );
            self.install_texture(meta.slot, meta.descriptor, tex, meta.is_partially_mapped);
            let resolved = self.pool.items()[meta.slot].as_ref().map(|installed| {
                installed.mark_direct_bindless();
                Arc::clone(installed)
            });
            self.record_direct_slot_resolution(
                meta.slot,
                resolved,
                emit_deltas,
                cur_seq.as_deref_mut(),
            );
        }

        if let Some(t0) = t_batch {
            let ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
            TP_GET_SLOW_CNT.fetch_add(batch_len as u64, AtomicOrdering::Relaxed);
            TP_GET_SLOW_NS.fetch_add(ns, AtomicOrdering::Relaxed);
            TP_SCAN_RESOLVE_CREATE_NS.fetch_add(ns, AtomicOrdering::Relaxed);
        }
    }

    /// Evaluate one dirty or deferred direct-bindless slot, resolving it when
    /// active, deferring it into its target group's `direct_deferred_slots[g]`
    /// when non-active but wanted, and patching `direct_populated` / `direct_deltas`.
    #[allow(clippy::too_many_arguments)]
    fn patch_single_direct_slot(
        &mut self,
        slot: usize,
        active_targets_mask: u16,
        backing_cache_enabled: bool,
        cur_seq: &mut i32,
        memory_manager: &MemoryManager,
        cache: &mut TextureCache<R>,
        evict_prepared: &mut bool,
        astc_batch: &mut Vec<ColdAstcBatchItem>,
        astc_batch_bytes: &mut u64,
        diag: bool,
    ) {
        let wanted_mask = self.direct_wanted_targets_mask;
        let mut resolve_unpopulated = |this: &mut Self,
                                       cur_seq: &mut i32|
         -> DirectSlotResolve<R> {
            if this.is_invalid_slot(slot) {
                return DirectSlotResolve::Empty;
            }
            let t_rd = diag.then(std::time::Instant::now);
            let desc = this.read_direct_descriptor_fast_synced(slot, backing_cache_enabled);
            if let Some(t0) = t_rd {
                TP_SCAN_PATCH_READ_NS.fetch_add(
                    u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    AtomicOrdering::Relaxed,
                );
            }
            let words = descriptor_words(&desc);
            if (words[0] | words[1] | words[2] | words[3]) == 0 {
                Self::clear_direct_suppressed_slot(&mut this.direct_suppressed_map, slot);
                this.set_invalid_slot_with_descriptor(slot, desc);
                DirectSlotResolve::Empty
            } else if Self::is_direct_suppressed_slot(&this.direct_suppressed_map, slot)
                && descriptor_words(&this.pool.descriptor_cache()[slot]) == words
            {
                DirectSlotResolve::Empty
            } else {
                let target_bit = direct_target_bit(descriptor_host_target(&desc));
                if (active_targets_mask & target_bit) != 0 {
                    Self::clear_direct_suppressed_slot(&mut this.direct_suppressed_map, slot);
                    this.resolve_direct_slot_or_queue_astc(
                        slot,
                        desc,
                        memory_manager,
                        cache,
                        evict_prepared,
                        astc_batch,
                        astc_batch_bytes,
                        true,
                        Some(cur_seq),
                    )
                } else if (wanted_mask & target_bit) != 0 {
                    Self::clear_direct_suppressed_slot(&mut this.direct_suppressed_map, slot);
                    this.pool.descriptor_cache_mut()[slot] = desc;
                    Self::set_direct_deferred_slot(&mut this.direct_deferred_map, slot);
                    this.direct_deferred_slots[direct_target_group(target_bit)].push(slot as u32);
                    this.direct_deferred_targets_mask |= target_bit;
                    if diag {
                        TP_SCAN_DEFERRED_CNT.fetch_add(1, AtomicOrdering::Relaxed);
                    }
                    DirectSlotResolve::Empty
                } else {
                    Self::clear_direct_suppressed_slot(&mut this.direct_suppressed_map, slot);
                    DirectSlotResolve::Empty
                }
            }
        };

        let resolution = if let Some(tex) = &self.pool.items()[slot] {
            if tex.is_disposed() {
                self.pool.items_mut()[slot] = None;
                self.slot_meta[slot] = PoolSlotHotMeta::RESET;
                self.bump_slot_version(slot);
                resolve_unpopulated(self, cur_seq)
            } else if (wanted_mask & direct_target_bit(tex.info().target)) != 0 {
                // Live texture (including `1x1x1` placeholders and
                // sysram-demoted textures): keep in-place without
                // promoting or re-creating.
                tex.mark_direct_bindless();
                DirectSlotResolve::Resolved(Arc::clone(tex))
            } else {
                DirectSlotResolve::Empty
            }
        } else {
            resolve_unpopulated(self, cur_seq)
        };

        match resolution {
            DirectSlotResolve::Resolved(tex) => {
                self.record_direct_slot_resolution(slot, Some(tex), true, Some(cur_seq));
            }
            DirectSlotResolve::Empty => {
                self.record_direct_slot_resolution(slot, None, true, Some(cur_seq));
            }
            DirectSlotResolve::DeferredAstc => {}
        }
    }

    /// Patch slots marked in `direct_dirty_bitmap` and matching target groups
    /// in `direct_deferred_slots` within `[0, scan_limit)`, updating
    /// `direct_populated` and recording changes in `direct_deltas`.
    ///
    /// Only resolves unpopulated slots whose descriptor target matches
    /// `active_targets_mask`; slots matching other targets in
    /// `direct_wanted_targets_mask` are partitioned into
    /// `direct_deferred_slots[g]` (NEVER written back into `direct_dirty_bitmap`)
    /// so non-active targets are never re-scanned on subsequent delta calls.
    ///
    /// Returns `true` if secondary overlap invalidations exceeded the pass cap
    /// and a full rebuild is required.
    fn patch_direct_dirty_slots(
        &mut self,
        scan_limit: usize,
        active_targets_mask: u16,
        memory_manager: &MemoryManager,
        cache: &mut TextureCache<R>,
        evict_prepared: &mut bool,
    ) -> bool {
        if !*evict_prepared {
            cache.prepare_direct_scan_eviction();
            *evict_prepared = true;
        }
        let diag = tp_diag_enabled();
        let backing_cache_enabled = self
            .backing_pages
            .sync_generation(self.pool.physical_memory());
        let mut cur_seq = self.pool.modified_sequence_number();
        let mut astc_batch: Vec<ColdAstcBatchItem> = Vec::new();
        let mut astc_batch_bytes = 0u64;

        // 1) Drain ONLY deferred target groups intersecting `active_targets_mask`
        //    before processing `direct_dirty_bitmap`, so newly deferred slots
        //    pushed during Step 2 are never re-processed in the same call.
        if (self.direct_deferred_targets_mask & active_targets_mask) != 0 {
            for (g, &group_mask) in DIRECT_DEFERRED_GROUP_MASKS.iter().enumerate() {
                if (self.direct_deferred_targets_mask & group_mask & active_targets_mask) == 0 {
                    continue;
                }
                self.direct_deferred_targets_mask &= !group_mask;
                let mut grp_slots = std::mem::take(&mut self.direct_deferred_slots[g]);
                if grp_slots.len() > 1 {
                    grp_slots.sort_unstable();
                    grp_slots.dedup();
                }
                for &slot_u32 in &grp_slots {
                    let slot = slot_u32 as usize;
                    if slot >= scan_limit {
                        self.direct_deferred_slots[g].push(slot_u32);
                        self.direct_deferred_targets_mask |= group_mask;
                        continue;
                    }
                    Self::clear_direct_deferred_slot(&mut self.direct_deferred_map, slot);
                    let w = slot >> 6;
                    if w < self.direct_dirty_bitmap.len()
                        && ((self.direct_dirty_bitmap[w] >> (slot & 63)) & 1) != 0
                    {
                        // Slot was also re-dirtied in `direct_dirty_bitmap`;
                        // Step 2 will evaluate its latest descriptor once.
                        continue;
                    }
                    self.patch_single_direct_slot(
                        slot,
                        active_targets_mask,
                        backing_cache_enabled,
                        &mut cur_seq,
                        memory_manager,
                        cache,
                        evict_prepared,
                        &mut astc_batch,
                        &mut astc_batch_bytes,
                        diag,
                    );
                }
                if self.direct_deferred_slots[g].is_empty() {
                    grp_slots.clear();
                    self.direct_deferred_slots[g] = grp_slots;
                }
            }
            if !astc_batch.is_empty() {
                self.flush_cold_astc_batch(
                    &mut astc_batch,
                    &mut astc_batch_bytes,
                    true,
                    Some(&mut cur_seq),
                    cache,
                    evict_prepared,
                );
            }
        }

        // 2) Drain `direct_dirty_bitmap` once (up to 8 passes for secondary
        //    overlap invalidations), routing non-active wanted targets into
        //    `direct_deferred_slots[g]` without re-dirtying `direct_dirty_bitmap`.
        let word_limit = scan_limit.div_ceil(64).min(self.direct_dirty_bitmap.len());
        let summary_limit = word_limit.div_ceil(64).min(self.direct_dirty_summary.len());
        let mut passes = 0u32;
        while self.direct_dirty_any && passes < 8 {
            passes += 1;
            self.direct_dirty_any = false;
            for sw in 0..summary_limit {
                let mut sbits = self.direct_dirty_summary[sw];
                if sbits == 0 {
                    continue;
                }
                let base_word = sw << 6;
                if base_word + 64 > word_limit {
                    let rem = word_limit - base_word;
                    let mask = (1u64 << rem) - 1;
                    self.direct_dirty_summary[sw] &= !mask;
                    sbits &= mask;
                } else {
                    self.direct_dirty_summary[sw] = 0;
                }
                while sbits != 0 {
                    let sbit = sbits.trailing_zeros() as usize;
                    sbits &= sbits - 1;
                    let w = base_word | sbit;
                    let mut bits = self.direct_dirty_bitmap[w];
                    if bits == 0 {
                        continue;
                    }
                    self.direct_dirty_bitmap[w] = 0;
                    let base_slot = w << 6;
                    while bits != 0 {
                        let bit = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        let slot = base_slot | bit;
                        if slot >= scan_limit {
                            break;
                        }
                        if diag {
                            TP_SCAN_DIRTY_CNT.fetch_add(1, AtomicOrdering::Relaxed);
                        }
                        Self::clear_direct_deferred_slot(&mut self.direct_deferred_map, slot);
                        self.patch_single_direct_slot(
                            slot,
                            active_targets_mask,
                            backing_cache_enabled,
                            &mut cur_seq,
                            memory_manager,
                            cache,
                            evict_prepared,
                            &mut astc_batch,
                            &mut astc_batch_bytes,
                            diag,
                        );
                    }
                }
            }
            if !astc_batch.is_empty() {
                self.flush_cold_astc_batch(
                    &mut astc_batch,
                    &mut astc_batch_bytes,
                    true,
                    Some(&mut cur_seq),
                    cache,
                    evict_prepared,
                );
            }
        }
        self.direct_dirty_any
    }

    /// Clear any dirty bitmap/summary words strictly past `scan_limit`.
    fn clear_direct_dirty_tail(&mut self, scan_limit: usize) {
        let word_limit = scan_limit.div_ceil(64).min(self.direct_dirty_bitmap.len());
        if word_limit < self.direct_dirty_bitmap.len() {
            let first_tail_sw = word_limit >> 6;
            if first_tail_sw < self.direct_dirty_summary.len() {
                let rem_bit = word_limit & 63;
                if rem_bit != 0 {
                    let tail_mask = !((1u64 << rem_bit) - 1);
                    let mut sbits = self.direct_dirty_summary[first_tail_sw] & tail_mask;
                    self.direct_dirty_summary[first_tail_sw] &= !tail_mask;
                    while sbits != 0 {
                        let sbit = sbits.trailing_zeros() as usize;
                        sbits &= sbits - 1;
                        self.direct_dirty_bitmap[(first_tail_sw << 6) | sbit] = 0;
                    }
                }
                let start_full_sw = word_limit.div_ceil(64);
                for sw in start_full_sw..self.direct_dirty_summary.len() {
                    let mut sbits = self.direct_dirty_summary[sw];
                    if sbits == 0 {
                        continue;
                    }
                    self.direct_dirty_summary[sw] = 0;
                    while sbits != 0 {
                        let sbit = sbits.trailing_zeros() as usize;
                        sbits &= sbits - 1;
                        self.direct_dirty_bitmap[(sw << 6) | sbit] = 0;
                    }
                }
            }
        }
    }

    /// Append a newly populated slot into `direct_populated` and `direct_deltas`,
    /// bumping `modified_sequence_number()` once if needed so sibling arrays
    /// observe `seq > prev_seq` via `direct_delta_since`.
    #[inline]
    fn append_direct_populated_incremental(&mut self, slot: usize, tex: Arc<Texture<R>>) {
        let new_pos = self.direct_populated.len() as u32;
        self.direct_populated.push((slot as i32, tex));
        self.direct_slot_to_pos[slot] = new_pos;
        if self.pool.modified_sequence_number() == self.direct_populated_seq {
            self.pool.bump_modified_sequence();
        }
        let seq = self.pool.modified_sequence_number();
        self.direct_deltas.push(seq, slot as i32);
        self.slot_bloom.push(seq, 1u64 << (slot & 63));
    }

    /// Incrementally scan `[range_start, range_end)` for unpopulated slots
    /// matching `target_mask`, appending them to `direct_populated` and
    /// `direct_deltas` without clearing existing entries or resetting deltas.
    fn scan_missing_direct_range(
        &mut self,
        range_start: usize,
        range_end: usize,
        target_mask: u16,
        memory_manager: &MemoryManager,
        cache: &mut TextureCache<R>,
        evict_prepared: &mut bool,
    ) {
        const CHUNK_SLOTS: usize = 1024;
        const DESC_BYTES: usize = DESCRIPTOR_SIZE as usize;

        let mut chunk_buf = std::mem::take(&mut self.direct_chunk_buf);
        let pool_base = self.pool.address();
        let mut chunk_start = range_start;
        while chunk_start < range_end {
            let chunk_end = (chunk_start + CHUNK_SLOTS).min(range_end);
            let mut needs_read = false;
            let mut has_cached_match = false;
            let mut idx = chunk_start;
            while idx < chunk_end {
                if (idx & 63) == 0
                    && idx + 64 <= chunk_end
                    && self.invalid_map[idx >> 6] == u64::MAX
                {
                    idx += 64;
                    continue;
                }
                if self.direct_slot_to_pos[idx] != u32::MAX {
                    idx += 1;
                    continue;
                }
                if let Some(tex) = &self.pool.items()[idx] {
                    if tex.is_disposed() {
                        self.pool.items_mut()[idx] = None;
                        self.slot_meta[idx] = PoolSlotHotMeta::RESET;
                        self.bump_slot_version(idx);
                        if !self.is_invalid_slot(idx) {
                            needs_read = true;
                        }
                    } else if (target_mask & direct_target_bit(tex.info().target)) != 0 {
                        has_cached_match = true;
                    }
                } else if !self.is_invalid_slot(idx) {
                    needs_read = true;
                }
                idx += 1;
            }

            if !needs_read {
                if has_cached_match {
                    for s in chunk_start..chunk_end {
                        if self.direct_slot_to_pos[s] != u32::MAX {
                            continue;
                        }
                        let matched = self.pool.items()[s].as_ref().and_then(|tex| {
                            if !tex.is_disposed()
                                && (target_mask & direct_target_bit(tex.info().target)) != 0
                            {
                                tex.mark_direct_bindless();
                                Some(Arc::clone(tex))
                            } else {
                                None
                            }
                        });
                        if let Some(tex) = matched {
                            self.append_direct_populated_incremental(s, tex);
                        }
                    }
                }
                chunk_start = chunk_end;
                continue;
            }

            let pre_read_vol_gen = if self.slot_checked_gen.is_empty() {
                None
            } else {
                Some(compact_vol_gen(
                    self.pool.context().guest_tex_pool_barrier_gen(),
                ))
            };
            let byte_len = (chunk_end - chunk_start) * DESC_BYTES;
            if chunk_buf.len() < byte_len {
                chunk_buf.resize(byte_len, 0);
            }
            let chunk_addr = pool_base + (chunk_start as u64) * DESCRIPTOR_SIZE;
            self.pool
                .physical_memory()
                .read_bytes(chunk_addr, &mut chunk_buf[..byte_len]);

            let mut slot = chunk_start;
            while slot < chunk_end {
                if (slot & 63) == 0 && slot + 64 <= chunk_end {
                    let word = slot >> 6;
                    if self.invalid_map[word] == u64::MAX {
                        slot += 64;
                        continue;
                    }
                    let word_off = (slot - chunk_start) * DESC_BYTES;
                    if self.pool.items()[slot..slot + 64]
                        .iter()
                        .all(Option::is_none)
                        && self.direct_slot_to_pos[slot..slot + 64]
                            .iter()
                            .all(|&pos| pos == u32::MAX)
                        && bytes_all_zero(&chunk_buf[word_off..word_off + 64 * DESC_BYTES])
                    {
                        self.mark_invalid_zero_word(word, slot, pre_read_vol_gen);
                        slot += 64;
                        continue;
                    }
                }
                let word_end = ((slot + 64) & !63).min(chunk_end);
                for s in slot..word_end {
                    if self.direct_slot_to_pos[s] != u32::MAX {
                        continue;
                    }
                    if let Some(tex) = &self.pool.items()[s] {
                        if !tex.is_disposed() {
                            if (target_mask & direct_target_bit(tex.info().target)) != 0 {
                                tex.mark_direct_bindless();
                                let cloned = Arc::clone(tex);
                                self.append_direct_populated_incremental(s, cloned);
                            }
                            continue;
                        }
                        self.pool.items_mut()[s] = None;
                        self.slot_meta[s] = PoolSlotHotMeta::RESET;
                        self.bump_slot_version(s);
                    }
                    if self.is_invalid_slot(s) {
                        continue;
                    }
                    let off = (s - chunk_start) * DESC_BYTES;
                    let words = descriptor_words_from_bytes(&chunk_buf[off..off + DESC_BYTES]);
                    if (words[0] | words[1] | words[2] | words[3]) == 0 {
                        if Self::is_direct_suppressed_slot(&self.direct_suppressed_map, s) {
                            Self::clear_direct_suppressed_slot(&mut self.direct_suppressed_map, s);
                        }
                        self.set_invalid_slot_zero(s, pre_read_vol_gen);
                        continue;
                    }
                    if Self::is_direct_suppressed_slot(&self.direct_suppressed_map, s) {
                        if descriptor_words(&self.pool.descriptor_cache()[s]) == words {
                            continue;
                        }
                        Self::clear_direct_suppressed_slot(&mut self.direct_suppressed_map, s);
                    }
                    let desc = descriptor_from_words(&words);
                    if (target_mask & direct_target_bit(descriptor_host_target(&desc))) == 0 {
                        continue;
                    }
                    if let Some(tex) =
                        self.resolve_direct_slot(s, desc, memory_manager, cache, evict_prepared)
                    {
                        self.append_direct_populated_incremental(s, tex);
                    }
                }
                slot = word_end;
            }
            chunk_start = chunk_end;
        }
        self.direct_chunk_buf = chunk_buf;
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
        self.scan_populated_direct_ref(count, u16::MAX, memory_manager, cache)
            .iter()
            .filter(|(slot_idx, _)| *slot_idx < limit)
            .cloned()
            .collect()
    }

    /// Check if the pool was modified, returning the last sequence number
    /// where a modification was detected (a number that increments each time
    /// a modification is detected). Synchronizes with guest memory on first
    /// access per frame. Mirrors C# `TexturePool.CheckModified`.
    #[inline]
    pub fn check_modified(&mut self, cache: &mut TextureCache<R>) -> i32 {
        self.sync_if_needed(cache);
        if self.has_due_suppressed_slots() {
            self.retry_suppressed_slots(cache);
        }
        self.pool.modified_sequence_number()
    }

    /// Invalidate cached textures whose guest descriptor changed (called by
    /// `synchronize_memory_checked` for each dirtied sub-range). Bulk-reads
    /// guest descriptors in 4 KiB chunks (up to 128 descriptors per read) and
    /// returns `true` only when at least one slot actually changed.
    #[allow(clippy::too_many_arguments)]
    fn invalidate_range_impl(
        pool: &mut Pool<R, Arc<Texture<R>>, TextureDescriptor>,
        invalid_map: &mut [u64],
        direct_suppressed_map: &mut [u64],
        direct_deferred_map: &mut [u64],
        page_hashes: &mut [u64],
        full_page_hashes: &mut [u64],
        volatile_shadows: &mut VolatileShadowSlab,
        backing_pages: &mut BackingPageCache,
        sync_chunk_buf: &mut Vec<u8>,
        direct_wanted_targets_mask: u16,
        address: u64,
        size: u64,
        removed: &mut Vec<(i32, Arc<Texture<R>>)>,
        direct_dirty_bitmap: &mut [u64],
        direct_dirty_summary: &mut [u64],
        direct_dirty_any: &std::cell::Cell<bool>,
        direct_dirty_full_rebuild: bool,
        changed_slot_bloom: &std::cell::Cell<u64>,
        mut direct_zero_removed: Option<&mut Vec<i32>>,
        mut volatile_sweep_state: Option<(&mut [u8], &mut [u32], u32)>,
    ) -> bool {
        const CHUNK_BYTES: usize = 4096;
        const SUBPAGE_BYTES: usize = 512;
        const SUBPAGE_SLOTS: usize = SUBPAGE_BYTES / DESCRIPTOR_SIZE as usize;
        const FULL_PAGE_SLOTS: usize = CHUNK_BYTES / DESCRIPTOR_SIZE as usize;
        const DESC_BYTES: usize = DESCRIPTOR_SIZE as usize;

        let fold_hash128 = fold_page_hash128;

        let pool_address = pool.address();
        let end_address = address + size;
        let mut addr = address;
        let mut any_changed = false;
        let mut note_changed = |id: usize, direct_dirty_op: Option<bool>| {
            any_changed = true;
            changed_slot_bloom.set(changed_slot_bloom.get() | (1u64 << (id & 63)));
            match direct_dirty_op {
                Some(true) if !direct_dirty_full_rebuild => {
                    let word = id >> 6;
                    if let Some(bits) = direct_dirty_bitmap.get_mut(word) {
                        *bits |= 1u64 << (id & 63);
                        direct_dirty_summary[word >> 6] |= 1u64 << (word & 63);
                        direct_dirty_any.set(true);
                    }
                }
                Some(false) => {
                    let word = id >> 6;
                    if let Some(bits) = direct_dirty_bitmap.get_mut(word) {
                        *bits &= !(1u64 << (id & 63));
                    }
                }
                _ => {}
            }
        };
        let mut invalidate_slot = |pool: &mut Pool<R, Arc<Texture<R>>, TextureDescriptor>,
                                   id: usize,
                                   words: [u64; 4]| {
            let is_same = || {
                pool.descriptor_cache()
                    .get(id)
                    .is_some_and(|cached| descriptor_words(cached) == words)
            };

            if pool.items().get(id).is_some_and(Option::is_some) {
                if is_same() {
                    let word = id >> 6;
                    if word < invalid_map.len() && ((invalid_map[word] >> (id & 63)) & 1) != 0 {
                        Self::clear_invalid_slot(invalid_map, id);
                    }
                    Self::clear_direct_suppressed_slot(direct_suppressed_map, id);
                    Self::clear_direct_deferred_slot(direct_deferred_map, id);
                    return;
                }
                Self::clear_direct_suppressed_slot(direct_suppressed_map, id);
                Self::clear_direct_deferred_slot(direct_deferred_map, id);
                // The descriptor changed: drop the stale texture so the next
                // `get` recreates it and release the pool's reference.
                let mut direct_dirty_op = Some(true);
                if let Some(old) = pool.items_mut()[id].take() {
                    if words == [0; 4] {
                        if let Some(zero_list) = direct_zero_removed.as_deref_mut() {
                            let word = id >> 6;
                            if word < invalid_map.len() {
                                invalid_map[word] |= 1u64 << (id & 63);
                            }
                            pool.descriptor_cache_mut()[id] = TextureDescriptor::default();
                            zero_list.push(id as i32);
                            direct_dirty_op = Some(false);
                        } else {
                            let mark = direct_wanted_targets_mask != 0
                                && (direct_wanted_targets_mask
                                    & direct_target_bit(old.info().target))
                                    != 0;
                            direct_dirty_op = mark.then_some(true);
                        }
                    } else {
                        let old_wanted = direct_wanted_targets_mask != 0
                            && (direct_wanted_targets_mask & direct_target_bit(old.info().target))
                                != 0;
                        let new_wanted = direct_wanted_targets_mask != 0 && {
                            let desc = descriptor_from_words(&words);
                            let host_t = descriptor_host_target(&desc);
                            (direct_wanted_targets_mask & direct_target_bit(host_t)) != 0
                                && descriptor_empty_slot_plausible(&desc, host_t)
                        };
                        direct_dirty_op = (old_wanted || new_wanted).then_some(true);
                    }
                    removed.push((id as i32, old));
                }
                note_changed(id, direct_dirty_op);
                return;
            }
            // Slot was empty or invalid. Only mark it changed (and clear its
            // `invalid_map` bit) if guest memory actually contains a valid GPU
            // VA (`1..(1 << 40)`), valid format, and plausible dimensions that
            // differ from the cached invalid descriptor; otherwise touching 1
            // slot on a 4 KiB page with 120 empty/garbage slots would re-dirty
            // all of them and waste incremental direct-bindless scans.
            let was_suppressed = Self::is_direct_suppressed_slot(direct_suppressed_map, id);
            let was_deferred = Self::is_direct_deferred_slot(direct_deferred_map, id);
            if words == [0; 4] {
                if was_suppressed && !is_same() {
                    Self::clear_direct_suppressed_slot(direct_suppressed_map, id);
                }
                if was_deferred {
                    Self::clear_direct_deferred_slot(direct_deferred_map, id);
                }
                return;
            }
            let word = id >> 6;
            let was_invalid =
                word < invalid_map.len() && ((invalid_map[word] >> (id & 63)) & 1) != 0;
            if (was_invalid || was_suppressed || was_deferred) && is_same() {
                return;
            }
            if was_suppressed {
                // Guest genuinely wrote new descriptor words to this previously
                // evicted slot: clear suppression so direct scans pick it up.
                Self::clear_direct_suppressed_slot(direct_suppressed_map, id);
            }
            if was_deferred {
                Self::clear_direct_deferred_slot(direct_deferred_map, id);
            }
            let desc = descriptor_from_words(&words);
            let host_target = descriptor_host_target(&desc);
            if !descriptor_empty_slot_plausible(&desc, host_target) {
                return;
            }
            Self::clear_invalid_slot(invalid_map, id);
            changed_slot_bloom.set(changed_slot_bloom.get() | (1u64 << (id & 63)));
            let is_wanted = (direct_wanted_targets_mask & direct_target_bit(host_target)) != 0;
            if is_wanted {
                note_changed(id, Some(true));
            } else if was_invalid
                || (direct_wanted_targets_mask == 0 && host_target != Target::TextureBuffer)
            {
                // Bindings may have cached that the slot is empty.
                note_changed(id, None);
            }
        };

        enum BackingPageCheck {
            Unchanged,
            CopiedHashed(u64, [u64; 8]),
            CopiedUnhashed,
        }

        // Hoist the 128-byte changed-slot scratch and `cpu_remap_generation()`
        // sync outside the page loop so unchanged volatile pages avoid per-page
        // virtual dispatch and scratch zeroing.
        let mut changed_slot_indices = [0u8; FULL_PAGE_SLOTS];
        let backing_cache_enabled = backing_pages.sync_generation(pool.physical_memory());

        while addr < end_address {
            let rem = (end_address - addr) as usize;
            let raw_len = rem.min(CHUNK_BYTES);
            let slot_count = raw_len / DESC_BYTES;
            if slot_count == 0 {
                break;
            }
            let byte_len = slot_count * DESC_BYTES;
            let offset_from_pool = addr - pool_address;
            let base_id = (offset_from_pool / DESCRIPTOR_SIZE) as usize;
            let desc_aligned = (offset_from_pool % DESCRIPTOR_SIZE) == 0;
            let full_page_idx = base_id >> 7;
            let is_full_aligned_page = desc_aligned
                && (base_id & (FULL_PAGE_SLOTS - 1)) == 0
                && slot_count == FULL_PAGE_SLOTS
                && full_page_idx < full_page_hashes.len()
                && full_page_idx < volatile_shadows.len();

            // Contiguous flat-slab 4 KiB volatile-page shadow compare: diffs all
            // 128 × 32-byte TIC slots in one contiguous 256-bit AVX2 (or scalar)
            // pass via `backing_pages` (stamped with `cpu_remap_generation()`,
            // falling back to live `with_backing_slice` when `0`), updates
            // changed slots in-place, and invalidates only exact changed slots.
            if is_full_aligned_page
                && (volatile_shadows.has_page(full_page_idx)
                    || pool.is_page_volatile(full_page_idx))
            {
                if let Some(shadow) = volatile_shadows.get_mut(full_page_idx) {
                    // SAFETY: `pool.physical_memory()` owns the linear DRAM
                    // backing view cached in `backing_pages`, which was just
                    // synchronized via `sync_generation` above.
                    let backing_count = unsafe {
                        backing_pages.with_page_synced(
                            pool.physical_memory(),
                            full_page_idx,
                            addr,
                            backing_cache_enabled,
                            |guest_arr| {
                                diff_volatile_page(guest_arr, shadow, &mut changed_slot_indices)
                            },
                        )
                    };
                    let changed_count = backing_count.unwrap_or_else(|| {
                        if sync_chunk_buf.len() < CHUNK_BYTES {
                            sync_chunk_buf.resize(CHUNK_BYTES, 0);
                        }
                        pool.physical_memory()
                            .read_bytes(addr, &mut sync_chunk_buf[..CHUNK_BYTES]);
                        <&[u8; CHUNK_BYTES]>::try_from(&sync_chunk_buf[..CHUNK_BYTES]).map_or(
                            0,
                            |bytes_arr| {
                                diff_volatile_page_bytes(
                                    bytes_arr,
                                    shadow,
                                    &mut changed_slot_indices,
                                )
                            },
                        )
                    });
                    if let Some((sweeps, last_frames, cur_frame_u32)) =
                        volatile_sweep_state.as_mut()
                    {
                        if let Some(cnt) = sweeps.get_mut(full_page_idx) {
                            if changed_count == 0 {
                                if pool.is_page_volatile(full_page_idx) {
                                    *cnt = cnt.saturating_add(1);
                                }
                            } else {
                                *cnt = 0;
                                if let Some(last_f) = last_frames.get_mut(full_page_idx) {
                                    *last_f = *cur_frame_u32;
                                }
                            }
                        }
                    }
                    for &slot_u8 in &changed_slot_indices[..changed_count] {
                        let slot = usize::from(slot_u8);
                        let base = slot * 4;
                        let slot_words = [
                            shadow[base],
                            shadow[base + 1],
                            shadow[base + 2],
                            shadow[base + 3],
                        ];
                        invalidate_slot(pool, base_id + slot, slot_words);
                    }
                    addr += byte_len as u64;
                    continue;
                }
                if let Some(shadow) = volatile_shadows.alloc_page(full_page_idx) {
                    if let Some((sweeps, last_frames, cur_frame_u32)) =
                        volatile_sweep_state.as_mut()
                    {
                        if let Some(cnt) = sweeps.get_mut(full_page_idx) {
                            *cnt = 0;
                        }
                        if let Some(last_f) = last_frames.get_mut(full_page_idx) {
                            *last_f = *cur_frame_u32;
                        }
                    }
                    // SAFETY: `pool.physical_memory()` owns the linear DRAM
                    // backing view cached in `backing_pages`, which was just
                    // synchronized via `sync_generation` above.
                    let copied_from_backing = unsafe {
                        backing_pages.with_page_synced(
                            pool.physical_memory(),
                            full_page_idx,
                            addr,
                            backing_cache_enabled,
                            |words| {
                                for (dst, src) in shadow.iter_mut().zip(words.iter()) {
                                    *dst = u64::from_le(src.load(AtomicOrdering::Relaxed));
                                }
                                true
                            },
                        )
                    }
                    .unwrap_or(false);
                    if !copied_from_backing {
                        if sync_chunk_buf.len() < CHUNK_BYTES {
                            sync_chunk_buf.resize(CHUNK_BYTES, 0);
                        }
                        pool.physical_memory()
                            .read_bytes(addr, &mut sync_chunk_buf[..CHUNK_BYTES]);
                        for (dst, src) in shadow
                            .chunks_exact_mut(4)
                            .zip(sync_chunk_buf[..CHUNK_BYTES].chunks_exact(DESC_BYTES))
                        {
                            let w = descriptor_words_from_bytes(src);
                            dst.copy_from_slice(&w);
                        }
                    }
                    // First volatile sweep for this page: compare every slot
                    // against cached descriptors / `invalid_map` (preserving
                    // exact first-check semantics), while retaining `shadow` in
                    // the flat slab so subsequent sweeps diff in one pass.
                    for (slot, slot_slice) in shadow.chunks_exact(4).enumerate() {
                        let slot_words =
                            [slot_slice[0], slot_slice[1], slot_slice[2], slot_slice[3]];
                        let id = base_id + slot;
                        if (slot_words[0] | slot_words[1] | slot_words[2] | slot_words[3]) == 0
                            && pool.items().get(id).is_none_or(Option::is_none)
                        {
                            continue;
                        }
                        invalidate_slot(pool, id, slot_words);
                    }
                    full_page_hashes[full_page_idx] = 0;
                    let first_subpage = base_id >> 4;
                    let end_subpage = (first_subpage + 8).min(page_hashes.len());
                    page_hashes[first_subpage..end_subpage].fill(0);
                    addr += byte_len as u64;
                    continue;
                }
            }

            // Zero-copy 8x512B subpage hashing (combined into the 4 KiB page
            // stamp) and slot decode directly on guest DRAM backing — hashes
            // each 4 KiB page once instead of twice on first-touch and dirty pages.
            if is_full_aligned_page && backing_cache_enabled {
                // SAFETY: `pool.physical_memory()` owns the linear DRAM backing
                // view cached in `backing_pages`, synchronized via `sync_generation`
                // above; the returned reference borrows only `backing_pages`.
                if let Some(words) = unsafe {
                    backing_pages.ensure_page_synced(pool.physical_memory(), full_page_idx, addr)
                } {
                    let prev_hash = full_page_hashes[full_page_idx];
                    let mut sub_hashes = [0u64; 8];
                    for (sub, sh_slot) in sub_hashes.iter_mut().enumerate() {
                        let sub_words = &words[sub * 64..(sub + 1) * 64];
                        let (slo, shi) = crate::memory::buffer::hash_words_128(sub_words);
                        *sh_slot = fold_hash128(slo, shi);
                    }
                    let full_h = combine_subpage_hashes(&sub_hashes);
                    if prev_hash != 0 && full_h == prev_hash {
                        addr += byte_len as u64;
                        continue;
                    }
                    let first_subpage = base_id >> 4;
                    for (sub, &sh) in sub_hashes.iter().enumerate() {
                        let subpage_idx = first_subpage + sub;
                        let has_subpage_slot = subpage_idx < page_hashes.len();
                        if has_subpage_slot && page_hashes[subpage_idx] == sh {
                            continue;
                        }
                        let sub_words = &words[sub * 64..(sub + 1) * 64];
                        let sub_base_id = base_id + sub * SUBPAGE_SLOTS;
                        for j in 0..SUBPAGE_SLOTS {
                            let base = j * 4;
                            let w0 = u64::from_le(sub_words[base].load(AtomicOrdering::Relaxed));
                            let w1 =
                                u64::from_le(sub_words[base + 1].load(AtomicOrdering::Relaxed));
                            let w2 =
                                u64::from_le(sub_words[base + 2].load(AtomicOrdering::Relaxed));
                            let w3 =
                                u64::from_le(sub_words[base + 3].load(AtomicOrdering::Relaxed));
                            let id = sub_base_id + j;
                            if (w0 | w1 | w2 | w3) == 0
                                && pool.items().get(id).is_none_or(Option::is_none)
                            {
                                continue;
                            }
                            invalidate_slot(pool, id, [w0, w1, w2, w3]);
                        }
                        if has_subpage_slot {
                            page_hashes[subpage_idx] = sh;
                        }
                    }
                    full_page_hashes[full_page_idx] = full_h;
                    addr += byte_len as u64;
                    continue;
                }
            }

            // Fast partial-page 32-byte (`[u64; 4]`) shadow diff when a
            // descriptor-aligned sub-range falls inside a single shadowed 4 KiB
            // page: skips unchanged 32B TIC descriptors in O(1) without hashing,
            // decoding, or destroying `volatile_shadows`!
            if !is_full_aligned_page && desc_aligned {
                let first_full_page = (offset_from_pool / CHUNK_BYTES as u64) as usize;
                let last_full_page =
                    ((offset_from_pool + byte_len as u64 - 1) / CHUNK_BYTES as u64) as usize;
                if first_full_page == last_full_page {
                    if let Some(shadow) = volatile_shadows.get_mut(first_full_page) {
                        let in_page_start = base_id & (FULL_PAGE_SLOTS - 1);
                        let page_addr = pool_address + (first_full_page as u64) * 4096;
                        // SAFETY: `pool.physical_memory()` owns the linear DRAM
                        // backing view cached in `backing_pages`, synchronized via
                        // `sync_generation` above.
                        let backing_changed = unsafe {
                            backing_pages.with_page_synced(
                                pool.physical_memory(),
                                first_full_page,
                                page_addr,
                                backing_cache_enabled,
                                |guest_page| {
                                    let mut n_changed = 0usize;
                                    for i in 0..slot_count {
                                        let slot = in_page_start + i;
                                        let base = slot * 4;
                                        let w0 = u64::from_le(
                                            guest_page[base].load(AtomicOrdering::Relaxed),
                                        );
                                        let w1 = u64::from_le(
                                            guest_page[base + 1].load(AtomicOrdering::Relaxed),
                                        );
                                        let w2 = u64::from_le(
                                            guest_page[base + 2].load(AtomicOrdering::Relaxed),
                                        );
                                        let w3 = u64::from_le(
                                            guest_page[base + 3].load(AtomicOrdering::Relaxed),
                                        );
                                        if ((shadow[base] ^ w0)
                                            | (shadow[base + 1] ^ w1)
                                            | (shadow[base + 2] ^ w2)
                                            | (shadow[base + 3] ^ w3))
                                            != 0
                                        {
                                            shadow[base] = w0;
                                            shadow[base + 1] = w1;
                                            shadow[base + 2] = w2;
                                            shadow[base + 3] = w3;
                                            changed_slot_indices[n_changed] = slot as u8;
                                            n_changed += 1;
                                        }
                                    }
                                    n_changed
                                },
                            )
                        };
                        let n_changed = backing_changed.unwrap_or_else(|| {
                            if sync_chunk_buf.len() < byte_len {
                                sync_chunk_buf.resize(byte_len, 0);
                            }
                            pool.physical_memory()
                                .read_bytes(addr, &mut sync_chunk_buf[..byte_len]);
                            let mut n_changed = 0usize;
                            for (i, chunk) in sync_chunk_buf[..byte_len]
                                .chunks_exact(DESC_BYTES)
                                .enumerate()
                            {
                                let slot = in_page_start + i;
                                let base = slot * 4;
                                let w = descriptor_words_from_bytes(chunk);
                                if ((shadow[base] ^ w[0])
                                    | (shadow[base + 1] ^ w[1])
                                    | (shadow[base + 2] ^ w[2])
                                    | (shadow[base + 3] ^ w[3]))
                                    != 0
                                {
                                    shadow[base] = w[0];
                                    shadow[base + 1] = w[1];
                                    shadow[base + 2] = w[2];
                                    shadow[base + 3] = w[3];
                                    changed_slot_indices[n_changed] = slot as u8;
                                    n_changed += 1;
                                }
                            }
                            n_changed
                        });
                        let page_base_id = first_full_page << 7;
                        if n_changed > 0 {
                            for &slot_u8 in &changed_slot_indices[..n_changed] {
                                let slot = usize::from(slot_u8);
                                let base = slot * 4;
                                let slot_words = [
                                    shadow[base],
                                    shadow[base + 1],
                                    shadow[base + 2],
                                    shadow[base + 3],
                                ];
                                let id = page_base_id + slot;
                                invalidate_slot(pool, id, slot_words);
                                if let Some(sub) = page_hashes.get_mut(id >> 4) {
                                    *sub = 0;
                                }
                            }
                            if let Some(slot) = full_page_hashes.get_mut(first_full_page) {
                                *slot = 0;
                            }
                        }
                        addr += byte_len as u64;
                        continue;
                    }
                }
            }

            // Fallback path for non-full-page ranges or backends without a
            // cached linear DRAM backing view (`backing_cache_enabled == false`).
            let mut prefetched_full_hash: Option<(u64, [u64; 8])> = None;
            let chunk_buf: &[u8] = if is_full_aligned_page {
                let mut copied_from_backing = false;
                let prev_hash = full_page_hashes[full_page_idx];
                // SAFETY: `pool.physical_memory()` owns the linear DRAM backing
                // view cached in `backing_pages`, which was just synchronized
                // via `sync_generation` above.
                if let Some(backing_res) = unsafe {
                    backing_pages.with_page_synced(
                        pool.physical_memory(),
                        full_page_idx,
                        addr,
                        backing_cache_enabled,
                        |words| {
                            if prev_hash != 0 {
                                let mut sub_hashes = [0u64; 8];
                                for (sub, sh_slot) in sub_hashes.iter_mut().enumerate() {
                                    let sub_words = &words[sub * 64..(sub + 1) * 64];
                                    let (slo, shi) =
                                        crate::memory::buffer::hash_words_128(sub_words);
                                    *sh_slot = fold_hash128(slo, shi);
                                }
                                let h = combine_subpage_hashes(&sub_hashes);
                                if h == prev_hash {
                                    BackingPageCheck::Unchanged
                                } else {
                                    if sync_chunk_buf.len() < byte_len {
                                        sync_chunk_buf.resize(byte_len, 0);
                                    }
                                    for (dst, w) in sync_chunk_buf[..byte_len]
                                        .chunks_exact_mut(8)
                                        .zip(words.iter())
                                    {
                                        dst.copy_from_slice(
                                            &w.load(AtomicOrdering::Relaxed).to_ne_bytes(),
                                        );
                                    }
                                    BackingPageCheck::CopiedHashed(h, sub_hashes)
                                }
                            } else {
                                if sync_chunk_buf.len() < byte_len {
                                    sync_chunk_buf.resize(byte_len, 0);
                                }
                                for (dst, w) in sync_chunk_buf[..byte_len]
                                    .chunks_exact_mut(8)
                                    .zip(words.iter())
                                {
                                    dst.copy_from_slice(
                                        &w.load(AtomicOrdering::Relaxed).to_ne_bytes(),
                                    );
                                }
                                BackingPageCheck::CopiedUnhashed
                            }
                        },
                    )
                } {
                    match backing_res {
                        BackingPageCheck::Unchanged => {
                            addr += byte_len as u64;
                            continue;
                        }
                        BackingPageCheck::CopiedHashed(h, sub_hashes) => {
                            prefetched_full_hash = Some((h, sub_hashes));
                            copied_from_backing = true;
                        }
                        BackingPageCheck::CopiedUnhashed => {
                            copied_from_backing = true;
                        }
                    }
                }
                if !copied_from_backing {
                    if sync_chunk_buf.len() < byte_len {
                        sync_chunk_buf.resize(byte_len, 0);
                    }
                    pool.physical_memory()
                        .read_bytes(addr, &mut sync_chunk_buf[..byte_len]);
                }
                &sync_chunk_buf[..byte_len]
            } else {
                if sync_chunk_buf.len() < byte_len {
                    sync_chunk_buf.resize(byte_len, 0);
                }
                pool.physical_memory()
                    .read_bytes(addr, &mut sync_chunk_buf[..byte_len]);
                &sync_chunk_buf[..byte_len]
            };

            let (full_page_hash, full_sub_hashes) = if is_full_aligned_page {
                let (h, sub_hashes) = if let Some(pair) = prefetched_full_hash {
                    pair
                } else {
                    let mut sub_hashes = [0u64; 8];
                    for (sub, sh_slot) in sub_hashes.iter_mut().enumerate() {
                        let off = sub * SUBPAGE_BYTES;
                        let (lo, hi) = crate::memory::buffer::hash_bytes_128(
                            &chunk_buf[off..off + SUBPAGE_BYTES],
                        );
                        *sh_slot = fold_hash128(lo, hi);
                    }
                    let h = combine_subpage_hashes(&sub_hashes);
                    if full_page_hashes[full_page_idx] == h {
                        addr += byte_len as u64;
                        continue;
                    }
                    (h, sub_hashes)
                };
                (Some((full_page_idx, h)), Some(sub_hashes))
            } else {
                let first_full_page = (offset_from_pool / CHUNK_BYTES as u64) as usize;
                let last_full_page =
                    ((offset_from_pool + byte_len as u64 - 1) / CHUNK_BYTES as u64) as usize;
                for p in first_full_page..=last_full_page {
                    if let Some(slot) = full_page_hashes.get_mut(p) {
                        *slot = 0;
                    }
                    volatile_shadows.clear_page(p);
                }
                (None, None)
            };

            if desc_aligned {
                let mut i = 0usize;
                while i < slot_count {
                    let sub_base_id = base_id + i;
                    let subpage_idx = sub_base_id >> 4;
                    let in_sub_slots = sub_base_id & (SUBPAGE_SLOTS - 1);
                    let sub_slots = (SUBPAGE_SLOTS - in_sub_slots).min(slot_count - i);
                    let sub_off = i * DESC_BYTES;

                    let subpage_hash = if in_sub_slots == 0
                        && sub_slots == SUBPAGE_SLOTS
                        && subpage_idx < page_hashes.len()
                    {
                        let h = if let Some(sub_hashes) = full_sub_hashes.as_ref() {
                            sub_hashes[i >> 4]
                        } else {
                            let (lo, hi) = crate::memory::buffer::hash_bytes_128(
                                &chunk_buf[sub_off..sub_off + SUBPAGE_BYTES],
                            );
                            fold_hash128(lo, hi)
                        };
                        if page_hashes[subpage_idx] == h {
                            i += SUBPAGE_SLOTS;
                            continue;
                        }
                        Some((subpage_idx, h))
                    } else {
                        if let Some(slot) = page_hashes.get_mut(subpage_idx) {
                            *slot = 0;
                        }
                        None
                    };

                    for j in 0..sub_slots {
                        let id = sub_base_id + j;
                        let off = (i + j) * DESC_BYTES;
                        let words = descriptor_words_from_bytes(&chunk_buf[off..off + DESC_BYTES]);
                        if (words[0] | words[1] | words[2] | words[3]) == 0
                            && pool.items().get(id).is_none_or(Option::is_none)
                        {
                            continue;
                        }
                        invalidate_slot(pool, id, words);
                    }
                    if let Some((idx, h)) = subpage_hash {
                        page_hashes[idx] = h;
                    }
                    i += sub_slots;
                }
            } else {
                let first_subpage = (offset_from_pool / SUBPAGE_BYTES as u64) as usize;
                let last_subpage =
                    ((offset_from_pool + byte_len as u64 - 1) / SUBPAGE_BYTES as u64) as usize;
                for p in first_subpage..=last_subpage {
                    if let Some(slot) = page_hashes.get_mut(p) {
                        *slot = 0;
                    }
                }
                for i in 0..slot_count {
                    let id = base_id + i;
                    let off = i * DESC_BYTES;
                    let words = descriptor_words_from_bytes(&chunk_buf[off..off + DESC_BYTES]);
                    invalidate_slot(pool, id, words);
                }
            }
            if let Some((idx, h)) = full_page_hash {
                full_page_hashes[idx] = h;
            }
            addr += byte_len as u64;
        }
        any_changed
    }

    /// Release all pooled texture references.
    pub fn dispose(&mut self) {
        let pool_addr = self.pool.address();
        self.direct_suppressed_map.fill(0);
        self.suppressed_retries.clear();
        self.partially_mapped_slots.clear();
        self.unmapped_sparse_slots.clear();
        self.direct_populated.clear();
        self.direct_slot_to_pos.fill(u32::MAX);
        self.direct_wanted_targets_mask = 0;
        self.direct_populated_seq = i32::MIN;
        self.direct_populated_limit = 0;
        self.clear_direct_dirty_all();
        self.direct_dirty_full_rebuild = true;
        self.direct_deltas.reset(i32::MAX);
        self.slot_bloom.reset_bulk(i32::MAX);
        self.host_swap_scratch.clear();
        self.recent_descriptors.clear();
        self.slot_meta.fill(PoolSlotHotMeta::RESET);
        self.slot_versions.fill(0);
        self.page_hashes.fill(0);
        self.full_page_hashes.fill(0);
        self.volatile_shadows.reset();
        self.backing_pages.clear();
        self.sync_chunk_buf.clear();
        self.volatile_page_bits.fill(0);
        self.volatile_page_checked_gen.fill(u64::MAX);
        self.volatile_unchanged_sweeps.fill(0);
        self.volatile_last_changed_frame.fill(0);
        self.volatile_demoted_frame.fill(VOLATILE_FRAME_NONE);
        self.volatile_hasty_demotions.fill(0);
        self.slot_checked_epoch = 0;
        self.slot_checked_gen.clear();
        self.last_direct_vol_gen = 0;
        self.last_direct_vol_pages = 0;
        self.lazy_vol_diag_tick = 0;
        self.last_full_volatile_sweep_frame = 0;
        self.last_demote_check_frame = u64::MAX;
        self.last_clean_check_frame = 0;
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
        if self.invalidator.has_pending_disposed() {
            self.process_disposed();
        }
        if self.invalidator.has_pending_host_swaps() {
            self.process_host_swaps();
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

    /// A descriptor that moves to another slot keeps its texture without another
    /// search, unless that search might find something else.
    #[test]
    fn rewritten_slots_reuse_recently_resolved_descriptors() {
        use crate::gpu_context::tests::make_test_gpu_context;
        use crate::image::texture_cache::TextureCache;
        use crate::memory::physical_memory::tests::make_test_physical_memory;
        use crate::memory::{MemoryManager, PteKind};
        use std::sync::Arc;

        const POOL: u64 = 0x1000;
        let ctx = Arc::new(make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x80000));
        let mm = MemoryManager::new(Box::new(Arc::clone(&pm)));
        let tex_va: u64 = 0x2000_0000;
        mm.map(0x10000, tex_va, 0x40000, PteKind::Pitch);

        // 32x32 RGBA8 block-linear 2D texture, the `n`th one in memory.
        let descriptor = |n: u32| TextureDescriptor {
            word0: 0x08 | (2 << 7) | (2 << 10) | (2 << 13) | (2 << 16),
            word1: tex_va as u32 + n * 0x4000,
            word4: 31 | (1 << 23),
            word5: 31,
            ..make_descriptor()
        };
        let write = |slot: u64, d: TextureDescriptor| {
            let words = [
                d.word0, d.word1, d.word2, d.word3, d.word4, d.word5, d.word6, d.word7,
            ];
            for (i, w) in words.iter().enumerate() {
                pm.write(POOL + slot * 0x20 + i as u64 * 4, &w.to_le_bytes());
            }
            ctx.advance_sequence();
        };

        let mut pool = super::TexturePool::new(Arc::clone(&ctx), Arc::clone(&pm), POOL, 15);
        let mut cache = TextureCache::new(Arc::clone(&ctx), Arc::clone(&pm));
        let (a, b) = (descriptor(0), descriptor(1));
        write(1, a);
        write(2, b);
        let tex_a = pool.get(1, &mm, &mut cache).expect("resolved");
        let tex_b = pool.get(2, &mm, &mut cache).expect("resolved");
        assert!(!Arc::ptr_eq(&tex_a, &tex_b));
        let is_ampere = ctx.is_ampere();
        let found = |pool: &mut super::TexturePool<_>, d: &TextureDescriptor| {
            let found = pool
                .recent_descriptors
                .find(d, mm.remap_generation(), |tex| {
                    super::descriptor_mapping_unchanged(d, tex, is_ampere, &mm)
                });
            found.map(|(tex, _)| Arc::as_ptr(&tex))
        };
        assert_eq!(found(&mut pool, &a), Some(Arc::as_ptr(&tex_a)));
        assert_eq!(found(&mut pool, &b), Some(Arc::as_ptr(&tex_b)));
        assert_eq!(found(&mut pool, &descriptor(2)), None);

        // The descriptor turns up in another slot.
        write(3, a);
        let again = pool.get(3, &mm, &mut cache).expect("resolved");
        assert!(Arc::ptr_eq(&tex_a, &again));
        let (cached, cached_descriptor) = pool.cached_entry(3).expect("populated");
        assert!(Arc::ptr_eq(&tex_a, cached));
        assert_eq!(*cached_descriptor, a);
        // It counts as another reference, so that leaving slot 1 is harmless.
        write(1, descriptor(2));
        assert!(pool.get(1, &mm, &mut cache).is_some());
        assert!(!tex_a.is_disposed());

        // Resolving really goes by the recent descriptors: with a wrong entry it
        // has a wrong result.
        let remap_gen = mm.remap_generation();
        pool.recent_descriptors.insert(a, remap_gen, &tex_b, false);
        write(4, a);
        let forged = pool.get(4, &mm, &mut cache).expect("resolved");
        assert!(Arc::ptr_eq(&tex_b, &forged));

        // Any remap makes it look at the mapping again, which corrects that.
        mm.map(0x70000, 0x3000_0000, 0x1000, PteKind::Pitch);
        assert_eq!(found(&mut pool, &a), None);
        write(5, a);
        let searched = pool.get(5, &mm, &mut cache).expect("resolved");
        assert!(Arc::ptr_eq(&tex_a, &searched));
        assert_eq!(found(&mut pool, &a), Some(Arc::as_ptr(&tex_a)));

        // An entry whose mapping is still the same survives an unrelated remap, and
        // its mapping is only looked at once per remap.
        mm.map(0x70000, 0x3000_0000, 0x1000, PteKind::Pitch);
        let remap_gen = mm.remap_generation();
        assert_eq!(found(&mut pool, &a), Some(Arc::as_ptr(&tex_a)));
        let without_check = pool
            .recent_descriptors
            .find(&a, remap_gen, |_| unreachable!("already looked at"));
        assert!(without_check.is_some());

        // Replacing its host texture or removing it from the pools means another search.
        tex_a.set_scale(2.0);
        assert_eq!(found(&mut pool, &a), None);
        write(6, a);
        assert!(pool.get(6, &mm, &mut cache).is_some());
        assert_eq!(found(&mut pool, &a), Some(Arc::as_ptr(&tex_a)));

        // So does moving any of its pages, even when the first one stays.
        let taller = TextureDescriptor {
            word5: 63,
            ..descriptor(3)
        };
        write(8, taller);
        let tex_taller = pool.get(8, &mm, &mut cache).expect("resolved");
        assert_eq!(tex_taller.size(), 0x2000);
        assert_eq!(found(&mut pool, &taller), Some(Arc::as_ptr(&tex_taller)));
        mm.map(0x60000, tex_va + 0xD000, 0x1000, PteKind::Pitch);
        assert_eq!(found(&mut pool, &taller), None);

        // A disposed texture is never handed out again.
        tex_a.dispose_for_shutdown();
        cache.remove_texture_from_cache(&tex_a);
        assert_eq!(found(&mut pool, &a), None);
        write(7, a);
        let recreated = pool.get(7, &mm, &mut cache).expect("resolved");
        assert!(!Arc::ptr_eq(&tex_a, &recreated));
        assert!(!recreated.is_disposed());

        // Entries do not keep textures alive.
        let strong = Arc::strong_count(&recreated);
        pool.recent_descriptors.clear();
        assert_eq!(Arc::strong_count(&recreated), strong);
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

        let mask_2d = super::direct_wanted_mask_for_array(Target::Texture2D);
        let initial = pool.scan_populated_direct_ref(16, mask_2d, &mm, &mut cache);
        assert_eq!(initial.len(), 1);
        let orig_tex = Arc::clone(&initial[0].1);
        let seq_before = pool.check_modified(&mut cache);

        // Simulate out-of-band VRAM eviction disposing `orig_tex` without any
        // guest write to the descriptor pool.
        orig_tex.dispose_for_shutdown();
        cache.remove_texture_from_cache(&orig_tex);

        // Disposed direct-bindless slot is removed from `direct_populated` +
        // recorded in `direct_deltas` WITHOUT dirtying/resurrecting on direct scan.
        let refreshed = pool.scan_populated_direct_ref(16, mask_2d, &mm, &mut cache);
        assert_eq!(refreshed.len(), 0);
        let seq_after = pool.check_modified(&mut cache);
        assert!(
            seq_after > seq_before,
            "disposing a cached direct-bindless texture must bump modified_sequence_number"
        );
        let mut slots = Vec::new();
        assert!(
            pool.direct_delta_since(seq_before, &mut slots),
            "delta log must remain available after disposed-slot patch"
        );
        assert_eq!(
            slots,
            [2],
            "secondary bindless arrays must observe d_seq > prev_seq for evicted slot 2"
        );
        assert!(pool.direct_texture(2).is_none());
        assert!(pool.direct_texture(1).is_none());
        // Explicit `get_synced` still resolves a fresh replacement on demand.
        let replacement = pool
            .get_synced(2, &mm, &mut cache)
            .expect("explicit get_synced resolves on demand");
        assert!(!Arc::ptr_eq(&orig_tex, &replacement));
    }

    /// Sibling arrays can catch up from any of the last 16384 changes, rather than
    /// starting over once 4096 of them were logged.
    #[test]
    fn direct_deltas_outlast_thousands_of_descriptor_writes() {
        use crate::gpu_context::tests::make_test_gpu_context;
        use crate::image::texture_cache::TextureCache;
        use crate::memory::physical_memory::tests::make_test_physical_memory;
        use crate::memory::{MemoryManager, PteKind};
        use std::sync::Arc;

        const POOL: u64 = 0x1000;
        const WRITES: u32 = 4200;
        let ctx = Arc::new(make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x80000));
        let mm = MemoryManager::new(Box::new(Arc::clone(&pm)));
        let tex_va: u64 = 0x2000_0000;
        mm.map(0x10000, tex_va, 0x40000, PteKind::Pitch);
        let write = |slot: u64, n: u32| {
            let words: [u32; 8] = [
                0x08 | (2 << 7) | (2 << 10) | (2 << 13) | (2 << 16),
                tex_va as u32 + n * 0x4000,
                3 << 21,
                0,
                7 | (1 << 23),
                7,
                0,
                0,
            ];
            for (i, w) in words.iter().enumerate() {
                pm.write(POOL + slot * 0x20 + i as u64 * 4, &w.to_le_bytes());
            }
            ctx.advance_sequence();
        };

        let mut pool = super::TexturePool::new(Arc::clone(&ctx), Arc::clone(&pm), POOL, 15);
        let mut cache = TextureCache::new(Arc::clone(&ctx), Arc::clone(&pm));
        write(5, 0);
        write(9, 0);
        let mask_2d = super::direct_wanted_mask_for_array(Target::Texture2D);
        assert_eq!(
            pool.scan_populated_direct_ref(16, mask_2d, &mm, &mut cache)
                .len(),
            2
        );
        let start = pool.modified_sequence_number();

        write(5, 1);
        pool.scan_populated_direct_ref(16, mask_2d, &mm, &mut cache);
        let second = pool.modified_sequence_number();
        for i in 0..WRITES {
            write(9, 1 + (i & 1));
            pool.scan_populated_direct_ref(16, mask_2d, &mm, &mut cache);
        }
        let mut slots = Vec::new();
        assert!(pool.direct_delta_since(start, &mut slots));
        assert_eq!(slots, [5, 9], "each slot once, in order");
        assert!(pool.direct_delta_since(second, &mut slots));
        assert_eq!(slots, [9]);
        let last = pool.modified_sequence_number();
        assert!(pool.direct_delta_since(last, &mut slots));
        assert_eq!(slots, []);

        // The per-sync scratch space does not keep any texture alive.
        assert!(pool.sync_removed.is_empty() && pool.sync_removed.capacity() > 0);
        assert!(!pool.direct_dirty_any);
        assert!(pool.sync_lift_batch.is_empty());
    }

    /// A clean texture whose last slot is overwritten moves to the texture cache,
    /// also when it was in several slots that are overwritten at once.
    #[test]
    fn overwritten_slots_lift_their_texture_once_unreferenced() {
        use crate::gpu_context::tests::make_test_gpu_context;
        use crate::image::texture_cache::TextureCache;
        use crate::memory::physical_memory::tests::make_test_physical_memory;
        use crate::memory::{MemoryManager, PteKind};
        use std::sync::Arc;

        const POOL: u64 = 0x1000;
        let ctx = Arc::new(make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x80000));
        let mm = MemoryManager::new(Box::new(Arc::clone(&pm)));
        let tex_va: u64 = 0x2000_0000;
        mm.map(0x10000, tex_va, 0x40000, PteKind::Pitch);
        let write = |slot: u64, n: u32| {
            let words: [u32; 8] = [
                0x08 | (2 << 7) | (2 << 10) | (2 << 13) | (2 << 16),
                tex_va as u32 + n * 0x4000,
                3 << 21,
                0,
                7 | (1 << 23),
                7,
                0,
                0,
            ];
            for (i, w) in words.iter().enumerate() {
                pm.write(POOL + slot * 0x20 + i as u64 * 4, &w.to_le_bytes());
            }
        };

        let mut pool = super::TexturePool::new(Arc::clone(&ctx), Arc::clone(&pm), POOL, 15);
        let mut cache = TextureCache::new(Arc::clone(&ctx), Arc::clone(&pm));
        for slot in 1..4 {
            write(slot, 0);
        }
        ctx.advance_sequence();
        let tex = pool.get(1, &mm, &mut cache).expect("resolved");
        for slot in 2..4 {
            let same = pool.get(slot, &mm, &mut cache).expect("resolved");
            assert!(Arc::ptr_eq(&tex, &same));
        }
        assert_eq!(tex.reference_count(), 3);
        assert!(tex.cache_node().is_none());

        // Rewriting the page as it was drops nothing.
        write(1, 0);
        ctx.advance_sequence();
        let seq = pool.modified_sequence_number();
        assert_eq!(pool.check_modified(&mut cache), seq);
        assert_eq!(tex.reference_count(), 3);

        for slot in 1..4 {
            write(slot, 1);
        }
        ctx.advance_sequence();
        assert_ne!(pool.check_modified(&mut cache), seq);
        assert!(!tex.is_disposed());
        assert!(tex.cache_node().is_some());
        assert_eq!(tex.reference_count(), 1, "only the cache refers to it");
        for slot in 1..4 {
            assert!(pool.cached_entry(slot).is_none());
        }
    }

    #[test]
    fn get_synced_entry_fuses_texture_and_descriptor_lookup() {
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
        pm.write(0x1000 + 3 * 0x20, &bytes);

        let mut pool = super::TexturePool::new(Arc::clone(&ctx), Arc::clone(&pm), 0x1000, 15);
        let mut cache = TextureCache::new(Arc::clone(&ctx), Arc::clone(&pm));

        // Out-of-range and empty slots return None.
        assert!(pool.get_synced_entry(-1, &mm, &mut cache).is_none());
        assert!(pool.get_synced_entry(16, &mm, &mut cache).is_none());
        assert!(pool.get_synced_entry(0, &mm, &mut cache).is_none());

        // Populated slot returns both texture and matching descriptor in one lookup.
        let (tex, desc) = pool
            .get_synced_entry(3, &mm, &mut cache)
            .expect("slot 3 must resolve");
        let tex_owned = Arc::clone(tex);
        let desc_val = *desc;
        assert_eq!(desc_val.word0, desc_words[0]);
        assert_eq!(desc_val.word1, desc_words[1]);
        assert_eq!(desc_val.word4, desc_words[4]);

        // Subsequent call reuses the exact same cached Arc<Texture>.
        let (tex2, desc2) = pool
            .get_synced_entry(3, &mm, &mut cache)
            .expect("slot 3 cached hit");
        assert!(Arc::ptr_eq(&tex_owned, tex2));
        assert_eq!(*desc2, desc_val);

        // Disposing the cached texture causes `get_synced_entry` to re-resolve.
        tex_owned.dispose_for_shutdown();
        cache.remove_texture_from_cache(&tex_owned);
        let (tex3, _) = pool
            .get_synced_entry(3, &mm, &mut cache)
            .expect("slot 3 must re-resolve after disposal");
        assert!(!Arc::ptr_eq(&tex_owned, tex3));
        assert!(!tex3.is_disposed());
    }

    #[test]
    fn get_presynced_entry_deduplicates_touches_and_tracks_clean_dirty_gen() {
        use std::sync::Arc;

        use crate::engine::test_utils::MockRenderer;
        use crate::gpu_context::GpuContext;
        use crate::graphics_config::GraphicsConfig;
        use crate::image::texture::{bump_global_texture_dirty_gen, global_texture_dirty_gen};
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

        let tex_va_a: u64 = 0x2000_0000;
        let tex_va_b: u64 = 0x2001_0000;
        mm.map(0x10000, tex_va_a, 0x10000, crate::memory::PteKind::Pitch);
        mm.map(0x20000, tex_va_b, 0x10000, crate::memory::PteKind::Pitch);

        let write_slot_desc = |slot: u64, va: u64| {
            let desc_words: [u32; 8] = [
                0x08 | (2 << 7) | (2 << 10) | (2 << 13) | (2 << 16),
                va as u32,
                (((va >> 32) as u32) & 0xFFFF) | (3 << 21),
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
            pm.write(0x1000 + slot * 0x20, &bytes);
        };
        write_slot_desc(3, tex_va_a);

        let mut pool = super::TexturePool::new(Arc::clone(&ctx), Arc::clone(&pm), 0x1000, 15);
        let mut cache = TextureCache::new(Arc::clone(&ctx), Arc::clone(&pm));

        let g1 = global_texture_dirty_gen();
        let tex_a = {
            let mut entry = pool
                .get_presynced_entry(3, 10, 1, g1, &mm, &mut cache)
                .expect("slot 3 must resolve");
            assert!(entry.resolved_cold);
            assert!(entry.needs_sync, "newly installed slot must require sync");
            assert_eq!(entry.texture.last_used_seq(), 10);
            assert_eq!(entry.texture.last_used_frame(), 1);
            entry.texture.synchronize_memory();
            entry.mark_clean(g1);
            Arc::clone(entry.texture)
        };

        // Repeat hit with the same (seq, frame, dirty_gen): skips sync and skips
        // redundant touch_used_seq / touch_used_frame updates.
        tex_a.touch_used_seq(77);
        tex_a.touch_used_frame(77);
        {
            let entry = pool
                .get_presynced_entry(3, 10, 1, g1, &mm, &mut cache)
                .expect("slot 3 hot hit");
            assert!(!entry.resolved_cold);
            assert!(
                !entry.needs_sync,
                "clean slot at matching dirty_gen skips sync"
            );
            assert!(Arc::ptr_eq(&tex_a, entry.texture));
            assert_eq!(
                entry.texture.last_used_seq(),
                77,
                "same seq must skip redundant touch_used_seq"
            );
            assert_eq!(
                entry.texture.last_used_frame(),
                77,
                "same frame must skip redundant touch_used_frame"
            );
        }

        // Advancing seq touches seq once while still skipping frame touch and sync.
        {
            let entry = pool
                .get_presynced_entry(3, 11, 1, g1, &mm, &mut cache)
                .expect("slot 3 seq advance");
            assert!(!entry.needs_sync);
            assert_eq!(entry.texture.last_used_seq(), 11);
            assert_eq!(entry.texture.last_used_frame(), 77);
        }

        // Advancing frame touches frame once while still skipping sync.
        {
            let entry = pool
                .get_presynced_entry(3, 11, 2, g1, &mm, &mut cache)
                .expect("slot 3 frame advance");
            assert!(!entry.needs_sync);
            assert_eq!(entry.texture.last_used_frame(), 2);
        }

        // Bumping global_texture_dirty_gen forces needs_sync back to true until marked clean.
        bump_global_texture_dirty_gen();
        let g2 = global_texture_dirty_gen();
        assert_ne!(g1, g2);
        {
            let mut entry = pool
                .get_presynced_entry(3, 11, 2, g2, &mm, &mut cache)
                .expect("slot 3 after dirty_gen bump");
            assert!(!entry.resolved_cold);
            assert!(entry.needs_sync, "dirty_gen bump must require re-sync");
            entry.texture.synchronize_memory();
            entry.mark_clean(g2);
        }
        {
            let entry = pool
                .get_presynced_entry(3, 11, 2, g2, &mm, &mut cache)
                .expect("slot 3 clean again at g2");
            assert!(!entry.needs_sync);
        }

        // Overwriting the descriptor in slot 3 resets slot_meta so the new texture must re-sync.
        write_slot_desc(3, tex_va_b);
        ctx.advance_sequence();
        let _ = pool.check_modified(&mut cache);
        let tex_b = {
            let mut entry = pool
                .get_presynced_entry(3, 11, 2, g2, &mm, &mut cache)
                .expect("slot 3 overwritten");
            assert!(entry.resolved_cold);
            assert!(entry.needs_sync, "overwritten slot must require sync");
            assert!(!Arc::ptr_eq(&tex_a, entry.texture));
            entry.texture.synchronize_memory();
            entry.mark_clean(g2);
            Arc::clone(entry.texture)
        };

        // Invalidating slot 3 via remove_from_pools + check_modified resets slot_meta.
        tex_b.remove_from_pools();
        let _ = pool.check_modified(&mut cache);
        {
            let entry = pool
                .get_presynced_entry(3, 11, 2, g2, &mm, &mut cache)
                .expect("slot 3 re-resolved after invalidation");
            assert!(entry.resolved_cold);
            assert!(entry.needs_sync, "invalidated slot must require sync");
        }
    }

    #[test]
    fn recent_descriptors_8192_avoids_256_stride_collisions() {
        use std::sync::Arc;

        use crate::gpu_context::tests::make_test_gpu_context;
        use crate::image::texture_cache::TextureCache;
        use crate::memory::physical_memory::tests::make_test_physical_memory;
        use crate::memory::{MemoryManager, PteKind};

        assert_eq!(super::RECENT_DESCRIPTORS_LEN, 16384);

        const POOL: u64 = 0x1000;
        let ctx = Arc::new(make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x100_0000));
        let mm = MemoryManager::new(Box::new(Arc::clone(&pm)));
        let tex_va: u64 = 0x2000_0000;
        mm.map(0x10000, tex_va, 0x80_0000, PteKind::Pitch);

        let make_desc = |idx: u32| TextureDescriptor {
            word0: 0x08 | (2 << 7) | (2 << 10) | (2 << 13) | (2 << 16),
            word1: tex_va as u32 + idx * 0x1000,
            word4: 7 | (1 << 23),
            word5: 7,
            ..make_descriptor()
        };

        let mut pool = super::TexturePool::new(Arc::clone(&ctx), Arc::clone(&pm), POOL, 15);
        let mut cache = TextureCache::new(Arc::clone(&ctx), Arc::clone(&pm));

        // Resolve one real live texture per descriptor so Weak refs stay valid.
        let mut textures = Vec::with_capacity(512);
        let mut descriptors = Vec::with_capacity(512);
        for i in 0..512u32 {
            let d = make_desc(i);
            let words = [
                d.word0, d.word1, d.word2, d.word3, d.word4, d.word5, d.word6, d.word7,
            ];
            let mut bytes = [0u8; 32];
            for (k, w) in words.iter().enumerate() {
                bytes[k * 4..k * 4 + 4].copy_from_slice(&w.to_le_bytes());
            }
            pm.write(POOL + 0x20, &bytes);
            ctx.advance_sequence();
            let tex = pool.get(1, &mm, &mut cache).expect("texture resolves");
            textures.push(tex);
            descriptors.push(d);
        }

        let remap_gen = mm.remap_generation();
        let same_gen = |_: &super::Texture<_>| -> bool { unreachable!("nothing was remapped") };
        // Every 256-stride pair (i, i + 256) must coexist without evicting each other.
        for i in 0..256usize {
            pool.recent_descriptors.clear();
            pool.recent_descriptors
                .insert(descriptors[i], remap_gen, &textures[i], false);
            pool.recent_descriptors.insert(
                descriptors[i + 256],
                remap_gen,
                &textures[i + 256],
                false,
            );
            let hit_a = pool
                .recent_descriptors
                .find(&descriptors[i], remap_gen, same_gen)
                .map(|(t, _)| Arc::as_ptr(&t));
            let hit_b = pool
                .recent_descriptors
                .find(&descriptors[i + 256], remap_gen, same_gen)
                .map(|(t, _)| Arc::as_ptr(&t));
            assert_eq!(hit_a, Some(Arc::as_ptr(&textures[i])));
            assert_eq!(hit_b, Some(Arc::as_ptr(&textures[i + 256])));
        }

        // All 512 distinct descriptors are retained simultaneously, as they would need
        // five in the same one of the 2048 sets to collide.
        pool.recent_descriptors.clear();
        for i in 0..512usize {
            pool.recent_descriptors
                .insert(descriptors[i], remap_gen, &textures[i], false);
        }
        for i in 0..512usize {
            let hit = pool
                .recent_descriptors
                .find(&descriptors[i], remap_gen, same_gen);
            assert!(hit.is_some_and(|(t, _)| Arc::ptr_eq(&t, &textures[i])));
        }
    }

    /// A set keeps its four most recently inserted descriptors, giving up those of
    /// textures that are gone first.
    #[test]
    fn recent_descriptors_evict_dead_then_oldest_entries() {
        use crate::gpu_context::tests::make_test_gpu_context;
        use crate::image::texture_cache::TextureCache;
        use crate::memory::physical_memory::tests::make_test_physical_memory;
        use crate::memory::{MemoryManager, PteKind};
        use std::sync::Arc;

        const POOL: u64 = 0x1000;
        let ctx = Arc::new(make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x80000));
        let mm = MemoryManager::new(Box::new(Arc::clone(&pm)));
        mm.map(0x10000, 0x2000_0000, 0x40000, PteKind::Pitch);
        pm.write(POOL + 4, &0x2000_0000u32.to_le_bytes());
        let word0: u32 = 0x08 | (2 << 7) | (2 << 10) | (2 << 13) | (2 << 16);
        pm.write(POOL, &word0.to_le_bytes());
        pm.write(POOL + 8, &(3u32 << 21).to_le_bytes());
        pm.write(POOL + 16, &(7u32 | (1 << 23)).to_le_bytes());
        pm.write(POOL + 20, &7u32.to_le_bytes());
        ctx.advance_sequence();
        let mut pool = super::TexturePool::new(Arc::clone(&ctx), Arc::clone(&pm), POOL, 15);
        let mut cache = TextureCache::new(Arc::clone(&ctx), Arc::clone(&pm));
        let tex = pool.get(0, &mm, &mut cache).expect("resolved");

        // Six descriptors that share the first one's set.
        let mut descriptors = vec![make_descriptor()];
        let set = super::RecentDescriptors::<crate::engine::test_utils::MockRenderer>::set_index(
            &descriptors[0],
        );
        descriptors.extend(
            (1u32..)
                .map(|word1| TextureDescriptor {
                    word1,
                    ..make_descriptor()
                })
                .filter(|d| {
                    super::RecentDescriptors::<crate::engine::test_utils::MockRenderer>::set_index(
                        d,
                    ) == set
                })
                .take(5),
        );

        let recent = &mut pool.recent_descriptors;
        recent.clear();
        for d in &descriptors[..4] {
            recent.insert(*d, 1, &tex, false);
        }
        // Inserting one again makes it the most recent one, without a duplicate.
        recent.insert(descriptors[0], 1, &tex, true);
        let hits = |recent: &mut super::RecentDescriptors<_>| -> Vec<bool> {
            let found = descriptors.iter().map(|d| recent.find(d, 1, |_| false));
            found.map(|found| found.is_some()).collect()
        };
        assert_eq!(hits(recent), [true, true, true, true, false, false]);
        assert!(
            recent
                .find(&descriptors[0], 1, |_| false)
                .is_some_and(|(_, is_partially_mapped)| is_partially_mapped)
        );
        recent.insert(descriptors[4], 1, &tex, false);
        assert_eq!(hits(recent), [true, false, true, true, true, false]);

        // The entry of a texture that is gone makes room for the next one.
        let dead = recent.0[set][1].as_mut().expect("occupied");
        assert_eq!(dead.descriptor, descriptors[0]);
        dead.texture = std::sync::Weak::new();
        recent.insert(descriptors[5], 1, &tex, false);
        assert_eq!(hits(recent), [false, false, true, true, true, true]);
    }

    #[test]
    fn slot_version_bumps_on_install_descriptor_change_invalidation_and_dispose() {
        use crate::gpu_context::tests::make_test_gpu_context;
        use crate::image::texture_cache::TextureCache;
        use crate::memory::physical_memory::tests::make_test_physical_memory;
        use crate::memory::{MemoryManager, PteKind};
        use std::sync::Arc;

        const POOL: u64 = 0x1000;
        const VA_BASE: u64 = 0x10_0000;

        let ctx = Arc::new(make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x4_0000));
        let mm = MemoryManager::new(Box::new(Arc::clone(&pm)));
        mm.map(0, VA_BASE, 0x4_0000, PteKind::Pitch);

        let write_desc = |slot: u64, tex_off: u64| {
            let tex_va = VA_BASE + 0x8000 + tex_off;
            let words: [u32; 8] = [
                0x08 | (2 << 7) | (2 << 10) | (2 << 13) | (2 << 16),
                tex_va as u32,
                0,
                0,
                7 | (1 << 23),
                7,
                0,
                0,
            ];
            let mut bytes = [0u8; 32];
            for (k, w) in words.iter().enumerate() {
                bytes[k * 4..k * 4 + 4].copy_from_slice(&w.to_le_bytes());
            }
            pm.write(POOL + slot * 0x20, &bytes);
        };

        let mut pool = super::TexturePool::new(Arc::clone(&ctx), Arc::clone(&pm), POOL, 7);
        let mut cache = TextureCache::new(Arc::clone(&ctx), Arc::clone(&pm));

        assert_eq!(pool.slot_version_unchecked(2), 0);
        assert_eq!(pool.slot_version_unchecked(99), 0);

        write_desc(2, 0x0);
        ctx.advance_sequence();
        pool.check_modified(&mut cache);
        let cur_seq = ctx.sequence_number();
        let cur_dirty = crate::image::texture::global_texture_dirty_gen();
        let (v1, tex1) = {
            let e = pool
                .get_presynced_entry(2, cur_seq, 1, cur_dirty, &mm, &mut cache)
                .expect("slot 2 resolves");
            (e.slot_version, Arc::clone(e.texture))
        };
        assert_ne!(v1, 0);
        assert_eq!(pool.slot_version_unchecked(2), v1);

        // Repeat lookup leaves slot_version unchanged.
        let v1_again = pool
            .get_presynced_entry(2, cur_seq, 1, cur_dirty, &mm, &mut cache)
            .expect("slot 2 cached")
            .slot_version;
        assert_eq!(v1_again, v1);

        // Overwriting descriptor in guest RAM + check_modified bumps slot_version.
        write_desc(2, 0x1000);
        ctx.advance_sequence();
        pool.check_modified(&mut cache);
        let v2_cleared = pool.slot_version_unchecked(2);
        assert_ne!(v2_cleared, v1);

        let cur_seq = ctx.sequence_number();
        let (v3, tex2) = {
            let e = pool
                .get_presynced_entry(2, cur_seq, 2, cur_dirty, &mm, &mut cache)
                .expect("slot 2 re-resolves");
            (e.slot_version, Arc::clone(e.texture))
        };
        assert_ne!(v3, v2_cleared);
        assert!(!Arc::ptr_eq(&tex1, &tex2));

        // Cross-thread pool invalidation bumps slot_version.
        tex2.remove_from_pools();
        pool.check_modified(&mut cache);
        let v4 = pool.slot_version_unchecked(2);
        assert_ne!(v4, v3);

        // Dispose resets all slot versions to 0.
        pool.dispose();
        assert_eq!(pool.slot_version_unchecked(2), 0);
    }

    #[test]
    fn empty_slots_tell_what_descriptor_they_have() {
        use crate::gpu_context::tests::make_test_gpu_context;
        use crate::image::texture_cache::TextureCache;
        use crate::memory::physical_memory::tests::make_test_physical_memory;
        use crate::memory::{MemoryManager, PteKind};
        use std::sync::Arc;

        const POOL: u64 = 0x1000;
        const TEX_VA: u64 = 0x2000_0000;
        const ALIAS_VA: u64 = 0x3000_0000;
        let ctx = Arc::new(make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x80000));
        let mm = MemoryManager::new(Box::new(Arc::clone(&pm)));
        mm.map(0x10000, TEX_VA, 0x4000, PteKind::Pitch);
        mm.map(0x10000, ALIAS_VA, 0x4000, PteKind::Pitch);
        // 32x64 RGBA8 block-linear 2D texture, which takes two pages.
        let descriptor = |va: u64| TextureDescriptor {
            word0: 0x08 | (2 << 7) | (2 << 10) | (2 << 13) | (2 << 16),
            word1: va as u32,
            word4: 31 | (1 << 23),
            word5: 63,
            ..make_descriptor()
        };
        let write = |slot: u64, d: TextureDescriptor| {
            let words = super::descriptor_words(&d);
            assert_eq!(super::descriptor_from_words(&words), d);
            pm.write(POOL + slot * 0x20, &words.map(u64::to_le_bytes).concat());
            ctx.advance_sequence();
            words
        };

        let mut pool = super::TexturePool::new(Arc::clone(&ctx), Arc::clone(&pm), POOL, 15);
        let mut cache = TextureCache::new(Arc::clone(&ctx), Arc::clone(&pm));
        for id in [-1, 16, i32::MAX] {
            assert!(!pool.slot_is_empty(id));
            assert_eq!(pool.read_descriptor_words(id), None);
        }

        let words = write(1, descriptor(TEX_VA));
        let alias = write(2, descriptor(ALIAS_VA));
        assert!(pool.slot_is_empty(1));
        assert_eq!(pool.read_descriptor_words(1), Some(words));
        let tex = pool.get(1, &mm, &mut cache).expect("resolved");
        assert!(!pool.slot_is_empty(1));
        write(1, descriptor(ALIAS_VA));
        pool.check_modified(&mut cache);
        assert!(pool.slot_is_empty(1));
        assert_eq!(pool.read_descriptor_words(1), Some(alias));

        // One that is known not to have a texture has none to compare either.
        write(1, TextureDescriptor::default());
        assert!(pool.get(1, &mm, &mut cache).is_none());
        assert!(pool.slot_is_empty(1));
        assert_eq!(pool.read_descriptor_words(1), None);

        // Both addresses lead to the texture, until one of its pages is somewhere else.
        let is_unchanged =
            |words: &[u64; 4]| pool.is_descriptor_mapping_unchanged(words, &tex, &mm);
        assert!(is_unchanged(&words) && is_unchanged(&alias));
        mm.map(0x70000, 0x1000_0000, 0x1000, PteKind::Pitch);
        assert!(is_unchanged(&words) && is_unchanged(&alias));
        mm.map(0x60000, ALIAS_VA + 0x1000, 0x1000, PteKind::Pitch);
        assert!(is_unchanged(&words) && !is_unchanged(&alias));
        mm.unmap(TEX_VA + 0x1000, 0x1000);
        assert!(!is_unchanged(&words));
    }

    #[test]
    fn direct_scan_skips_texture_buffers_until_requested() {
        use crate::gpu_context::tests::make_test_gpu_context;
        use crate::image::texture_cache::TextureCache;
        use crate::memory::physical_memory::tests::make_test_physical_memory;
        use crate::memory::{MemoryManager, PteKind};
        use std::sync::Arc;

        const POOL: u64 = 0x1000;
        const VA_BASE: u64 = 0x2000_0000;

        let ctx = Arc::new(make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x8_0000));
        let mm = MemoryManager::new(Box::new(Arc::clone(&pm)));
        mm.map(0x1_0000, VA_BASE, 0x4_0000, PteKind::Pitch);

        let desc_2d = |va: u64| TextureDescriptor {
            word0: 0x08 | (2 << 7) | (2 << 10) | (2 << 13) | (2 << 16),
            word1: va as u32,
            word2: 3 << 21,
            word4: 7 | (1 << 23),
            word5: 7,
            ..make_descriptor()
        };
        let desc_tbo = |va: u64| TextureDescriptor {
            word0: 0x08 | (2 << 7) | (2 << 10) | (2 << 13) | (2 << 16),
            word1: va as u32,
            word2: 0,
            word4: 63 | (6 << 23),
            word5: 0,
            ..make_descriptor()
        };
        let write = |slot: u64, d: TextureDescriptor| {
            let words = super::descriptor_words(&d);
            pm.write(POOL + slot * 0x20, &words.map(u64::to_le_bytes).concat());
            ctx.advance_sequence();
        };

        let mut pool = super::TexturePool::new(Arc::clone(&ctx), Arc::clone(&pm), POOL, 15);
        let mut cache = TextureCache::new(Arc::clone(&ctx), Arc::clone(&pm));

        write(2, desc_2d(VA_BASE));
        write(5, desc_tbo(VA_BASE + 0x4000));

        let mask_2d = super::direct_wanted_mask_for_array(Target::Texture2D);
        let mask_tbo = super::direct_wanted_mask_for_array(Target::TextureBuffer);

        // Direct scan without TextureBuffer target bit skips slot 5's TextureBuffer.
        let initial = pool.scan_populated_direct_ref(16, mask_2d, &mm, &mut cache);
        assert_eq!(
            initial.iter().map(|(s, _)| *s).collect::<Vec<_>>(),
            [2],
            "direct scan with 2D mask must skip TextureBuffer slots"
        );
        assert!(pool.get_cached_texture(5).is_none());
        assert_eq!(
            pool.direct_wanted_targets_mask & super::direct_target_bit(Target::TextureBuffer),
            0
        );

        // Rotating transient TextureBuffer descriptors in unresolved slots must not
        // mark `any_changed` or bump `modified_sequence_number`.
        let seq_before = pool.modified_sequence_number();
        write(5, desc_tbo(VA_BASE + 0x5000));
        assert_eq!(
            pool.check_modified(&mut cache),
            seq_before,
            "rotating TextureBuffer slots must not bump modified_sequence_number"
        );
        // Bindings may have cached that slot 6 is empty, so its first descriptor does.
        assert!(pool.is_slot_empty_fast(6));
        write(6, desc_tbo(VA_BASE + 0x6000));
        let seq_filled = pool.check_modified(&mut cache);
        assert!(seq_filled > seq_before);
        assert!(!pool.is_slot_empty_fast(6));
        assert_eq!(pool.direct_dirty_slots_vec(), []);

        // Lazy single-slot `get` still resolves TextureBuffer descriptors cleanly.
        let tbo5 = pool
            .get(5, &mm, &mut cache)
            .expect("single-slot TBO resolves");
        assert_eq!(tbo5.info().target, Target::TextureBuffer);
        assert_eq!(
            pool.scan_populated_direct_ref(16, mask_2d, &mm, &mut cache)
                .iter()
                .map(|(s, _)| *s)
                .collect::<Vec<_>>(),
            [2],
            "cached single-slot TextureBuffer must not leak into non-buffer direct scan"
        );

        // Overwriting a previously non-empty 2D slot with a TextureBuffer must
        // still drop the old 2D texture and remove it from `direct_populated`.
        write(2, desc_tbo(VA_BASE + 0x7000));
        let seq_drop = pool.check_modified(&mut cache);
        assert!(
            seq_drop > seq_filled,
            "overwriting a live 2D texture slot with a TextureBuffer must invalidate it"
        );
        assert!(
            pool.scan_populated_direct_ref(16, mask_2d, &mm, &mut cache)
                .is_empty(),
            "removed 2D slot must drop out of direct_populated"
        );

        // The instant a caller adds the TextureBuffer bit, all TBO slots populate.
        let with_bufs = pool.scan_populated_direct_ref(16, mask_tbo, &mm, &mut cache);
        assert_eq!(
            with_bufs.iter().map(|(s, _)| *s).collect::<Vec<_>>(),
            [2, 5, 6],
            "direct scan requesting TextureBuffer must populate all TextureBuffer slots"
        );
        assert_ne!(
            pool.direct_wanted_targets_mask & super::direct_target_bit(Target::TextureBuffer),
            0
        );
    }

    #[test]
    fn volatile_page_shadow_detects_single_slot_change_without_full_page_rehash() {
        use crate::gpu_context::tests::make_test_gpu_context;
        use crate::image::texture_cache::TextureCache;
        use crate::memory::physical_memory::tests::make_test_physical_memory;
        use crate::memory::{MemoryManager, PteKind};
        use std::sync::Arc;

        const POOL: u64 = 0x1000;
        const VA_BASE: u64 = 0x2000_0000;

        let ctx = Arc::new(make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x8_0000));
        let mm = MemoryManager::new(Box::new(Arc::clone(&pm)));
        mm.map(0x1_0000, VA_BASE, 0x4_0000, PteKind::Pitch);

        let desc_2d = |va: u64| TextureDescriptor {
            word0: 0x08 | (2 << 7) | (2 << 10) | (2 << 13) | (2 << 16),
            word1: va as u32,
            word2: 3 << 21,
            word4: 7 | (1 << 23),
            word5: 7,
            ..make_descriptor()
        };
        let encode =
            |d: TextureDescriptor| super::descriptor_words(&d).map(u64::to_le_bytes).concat();

        // Use a full 4 KiB (128-slot) pool page so `is_full_aligned_page` is true.
        let mut pool = super::TexturePool::new(Arc::clone(&ctx), Arc::clone(&pm), POOL, 127);
        let mut cache = TextureCache::new(Arc::clone(&ctx), Arc::clone(&pm));

        // Establish initial tracking, then trigger enough write faults on page 0
        // to promote it to volatile and initialize `volatile_page_shadows[0]`.
        pool.check_modified(&mut cache);
        for step in 0..(u64::from(super::TEXTURE_POOL_VOLATILE_THRESHOLD) + 4) {
            pm.write(POOL + 3 * 0x20, &encode(desc_2d(VA_BASE + step * 0x1000)));
            ctx.advance_sequence();
            pool.check_modified(&mut cache);
            if pool.has_volatile_pages() {
                break;
            }
        }
        assert!(
            pool.has_volatile_pages(),
            "repeated writes to page 0 must promote it to volatile"
        );
        assert!(
            pool.volatile_shadows.has_page(0),
            "first volatile sweep must initialize the 4 KiB flat-slab page shadow"
        );
        assert_eq!(
            pool.full_page_hashes[0], 0,
            "volatile shadow path must bypass full-page hashing"
        );

        // Populate slots 3 and 7 via direct scan (untracked writes simulate CPU
        // writes to an already-volatile unprotected pool page).
        let mask_2d = super::direct_wanted_mask_for_array(Target::Texture2D);
        pm.write_untracked(POOL + 3 * 0x20, &encode(desc_2d(VA_BASE + 0x1_0000)));
        pm.write_untracked(POOL + 7 * 0x20, &encode(desc_2d(VA_BASE + 0x1_2000)));
        ctx.bump_guest_pool_barrier_gen();
        let initial = pool.scan_populated_direct_ref(128, mask_2d, &mm, &mut cache);
        assert_eq!(initial.iter().map(|(s, _)| *s).collect::<Vec<_>>(), [3, 7]);
        let tex3 = Arc::clone(&initial[0].1);
        let tex7 = Arc::clone(&initial[1].1);

        // Unchanged volatile page: advancing barrier gen and sweeping must skip
        // in one pass with zero modifications and zero full-page rehash.
        ctx.bump_guest_pool_barrier_gen();
        let changed_noop = pool.sync_volatile_for_direct(
            ctx.guest_tex_pool_barrier_gen(),
            128,
            ctx.frame_number(),
            &mut cache,
        );
        assert!(
            !changed_noop,
            "unchanged volatile page must skip cleanly via 4 KiB shadow"
        );
        assert_eq!(pool.full_page_hashes[0], 0);
        assert!(
            pool.get_cached_texture(3)
                .is_some_and(|t| Arc::ptr_eq(t, &tex3))
        );
        assert!(
            pool.get_cached_texture(7)
                .is_some_and(|t| Arc::ptr_eq(t, &tex7))
        );

        // Mutate ONLY slot 7 (one 32-byte descriptor) and sweep.
        pm.write_untracked(POOL + 7 * 0x20, &encode(desc_2d(VA_BASE + 0x1_4000)));
        ctx.bump_guest_pool_barrier_gen();
        let changed_one = pool.sync_volatile_for_direct(
            ctx.guest_tex_pool_barrier_gen(),
            128,
            ctx.frame_number(),
            &mut cache,
        );
        assert!(changed_one);
        assert_eq!(pool.full_page_hashes[0], 0);
        assert_eq!(
            pool.direct_dirty_slots_vec(),
            [7],
            "single 32B slot mutation must detect ONLY exact slot 7"
        );
        assert!(
            pool.get_cached_texture(3)
                .is_some_and(|t| Arc::ptr_eq(t, &tex3)),
            "untouched sibling slot 3 must remain intact"
        );
        assert!(pool.get_cached_texture(7).is_none());

        let updated = pool.scan_populated_direct_ref(128, mask_2d, &mm, &mut cache);
        assert_eq!(updated.iter().map(|(s, _)| *s).collect::<Vec<_>>(), [3, 7]);
        assert!(Arc::ptr_eq(&updated[0].1, &tex3));
        assert!(!Arc::ptr_eq(&updated[1].1, &tex7));

        // Lazy single-slot validation must update the volatile shadow in-place
        // so a subsequent direct volatile sweep does not re-dirty slot 7.
        pm.write_untracked(POOL + 7 * 0x20, &encode(desc_2d(VA_BASE + 0x1_6000)));
        ctx.bump_guest_pool_barrier_gen();
        let barrier_gen = ctx.guest_tex_pool_barrier_gen();
        assert!(pool.validate_slot_volatile(7, barrier_gen, &mut cache));
        assert!(
            !pool.sync_volatile_for_direct(barrier_gen, 128, ctx.frame_number(), &mut cache),
            "shadow already updated in-place by validate_slot_volatile"
        );
        assert_eq!(pool.full_page_hashes[0], 0);

        // Exercise O(1) non-append incremental insertions (slots 10..20 alongside slot 100).
        pm.write_untracked(POOL + 100 * 0x20, &encode(desc_2d(VA_BASE + 0x1_8000)));
        ctx.bump_guest_pool_barrier_gen();
        let with_tail = pool.scan_populated_direct_ref(128, mask_2d, &mm, &mut cache);
        let mut tail_slots: Vec<i32> = with_tail.iter().map(|(s, _)| *s).collect();
        tail_slots.sort_unstable();
        assert_eq!(tail_slots, [3, 7, 100]);
        for slot in 10u64..20 {
            pm.write_untracked(
                POOL + slot * 0x20,
                &encode(desc_2d(VA_BASE + 0x2_0000 + (slot - 10) * 0x1000)),
            );
        }
        ctx.bump_guest_pool_barrier_gen();
        let merged = pool.scan_populated_direct_ref(128, mask_2d, &mm, &mut cache);
        let mut merged_slots: Vec<i32> = merged.iter().map(|(s, _)| *s).collect();
        merged_slots.sort_unstable();
        assert_eq!(
            merged_slots,
            [3, 7, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 100]
        );
        for &slot in &merged_slots {
            assert!(
                pool.direct_texture(slot).is_some(),
                "O(1) direct_texture must resolve populated slot {slot}"
            );
        }
        assert!(pool.direct_texture(99).is_none());
    }

    #[test]
    fn diff_volatile_page_scalar_matches_bytes_and_updates_shadow() {
        use std::sync::atomic::AtomicU64;

        let make_guest = |base: &[u64; 512]| -> Box<[AtomicU64; 512]> {
            let v: Vec<AtomicU64> = base.iter().map(|&w| AtomicU64::new(w.to_le())).collect();
            v.into_boxed_slice().try_into().expect("512 words")
        };

        let mut base = [0u64; 512];
        for (i, w) in base.iter_mut().enumerate() {
            *w = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A_1234_5678;
        }

        // Test patterns: unchanged, single-slot edges (0, 1, 2, 3, 7, 127),
        // multi-block sparse changes, and full 128-slot mutation.
        let all_slots: Vec<usize> = (0..128).collect();
        let patterns: [&[usize]; 6] = [
            &[],
            &[0],
            &[3, 7, 127],
            &[1, 2, 15, 16, 63, 64, 124, 125, 126, 127],
            &[0, 4, 8, 12, 31, 32, 95, 96, 120, 127],
            &all_slots,
        ];

        for changed_expected in patterns {
            let mut mutated = base;
            for (k, &slot) in changed_expected.iter().enumerate() {
                mutated[slot * 4 + (k & 3)] ^= 1u64 << ((k * 7) & 63);
            }
            let guest = make_guest(&mutated);
            let mut bytes = [0u8; 4096];
            for (i, &w) in mutated.iter().enumerate() {
                bytes[i * 8..i * 8 + 8].copy_from_slice(&w.to_le_bytes());
            }

            let mut shadow_scalar = base;
            let mut slots_scalar = [0u8; 128];
            let n_scalar =
                super::diff_volatile_page_scalar(&guest, &mut shadow_scalar, &mut slots_scalar);
            let expected_u8: Vec<u8> = changed_expected.iter().map(|&s| s as u8).collect();
            assert_eq!(&slots_scalar[..n_scalar], expected_u8.as_slice());
            assert_eq!(shadow_scalar, mutated);

            let mut shadow_dispatched = base;
            let mut slots_dispatched = [0u8; 128];
            let n_dispatched =
                super::diff_volatile_page(&guest, &mut shadow_dispatched, &mut slots_dispatched);
            assert_eq!(n_dispatched, n_scalar);
            assert_eq!(&slots_dispatched[..n_dispatched], &slots_scalar[..n_scalar]);
            assert_eq!(shadow_dispatched, shadow_scalar);

            let mut shadow_bytes = base;
            let mut slots_bytes = [0u8; 128];
            let n_bytes =
                super::diff_volatile_page_bytes(&bytes, &mut shadow_bytes, &mut slots_bytes);
            assert_eq!(n_bytes, n_scalar);
            assert_eq!(&slots_bytes[..n_bytes], &slots_scalar[..n_scalar]);
            assert_eq!(shadow_bytes, shadow_scalar);

            // Second call against already-updated shadow must report 0 changes.
            assert_eq!(
                super::diff_volatile_page(&guest, &mut shadow_dispatched, &mut slots_dispatched),
                0
            );
        }

        // Verify slab slot recycling via `clear_page` -> `alloc_page`.
        let mut slab = super::VolatileShadowSlab::new(4);
        assert!(!slab.has_page(2));
        {
            let p = slab.alloc_page(2).expect("alloc page 2");
            p[0] = 0xDEAD_BEEF;
        }
        assert!(slab.has_page(2));
        assert_eq!(slab.slab.len(), 1);
        slab.clear_page(2);
        assert!(!slab.has_page(2));
        assert!(slab.alloc_page(3).is_some());
        assert_eq!(slab.slab.len(), 1, "cleared slab slot must be recycled");
        slab.reset();
        assert!(!slab.has_page(3));
        assert_eq!(slab.slab.len(), 0);
    }

    #[test]
    fn direct_populated_o1_swap_remove_and_backing_page_cache_parity() {
        use crate::gpu_context::tests::make_test_gpu_context;
        use crate::image::texture_cache::TextureCache;
        use crate::memory::physical_memory::tests::make_test_physical_memory;
        use crate::memory::{MemoryManager, PteKind};
        use std::sync::Arc;

        const POOL: u64 = 0x1000;
        const VA_BASE: u64 = 0x2000_0000;

        let ctx = Arc::new(make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x8_0000));
        let mm = MemoryManager::new(Box::new(Arc::clone(&pm)));
        mm.map(0x1_0000, VA_BASE, 0x4_0000, PteKind::Pitch);

        let desc_2d = |va: u64| TextureDescriptor {
            word0: 0x08 | (2 << 7) | (2 << 10) | (2 << 13) | (2 << 16),
            word1: va as u32,
            word2: 3 << 21,
            word4: 7 | (1 << 23),
            word5: 7,
            ..make_descriptor()
        };
        let write = |slot: u64, d: TextureDescriptor| {
            let words = super::descriptor_words(&d);
            pm.write(POOL + slot * 0x20, &words.map(u64::to_le_bytes).concat());
            ctx.advance_sequence();
        };
        let clear = |slot: u64| {
            pm.write(POOL + slot * 0x20, &[0u8; 32]);
            ctx.advance_sequence();
        };

        let mut pool = super::TexturePool::new(Arc::clone(&ctx), Arc::clone(&pm), POOL, 127);
        let mut cache = TextureCache::new(Arc::clone(&ctx), Arc::clone(&pm));

        for (i, slot) in [2u64, 5, 10, 40, 100].iter().enumerate() {
            write(*slot, desc_2d(VA_BASE + (i as u64) * 0x1000));
        }
        let mask_2d = super::direct_wanted_mask_for_array(Target::Texture2D);
        let init = pool.scan_populated_direct_ref(128, mask_2d, &mm, &mut cache);
        assert_eq!(
            init.iter().map(|(s, _)| *s).collect::<Vec<_>>(),
            [2, 5, 10, 40, 100]
        );
        let tex10 = Arc::clone(pool.direct_texture(10).expect("slot 10 populated"));

        // Remove head (2) and middle (10) via O(1) swap_remove, replace 5, insert 7.
        clear(2);
        clear(10);
        write(5, desc_2d(VA_BASE + 0x1_0000));
        write(7, desc_2d(VA_BASE + 0x1_1000));
        let _ = pool.scan_populated_direct_ref(128, mask_2d, &mm, &mut cache);
        assert!(pool.direct_texture(2).is_none());
        assert!(pool.direct_texture(10).is_none());
        assert!(pool.direct_texture(5).is_some());
        assert!(pool.direct_texture(7).is_some());
        assert!(pool.direct_texture(40).is_some());
        assert!(pool.direct_texture(100).is_some());
        assert!(!Arc::ptr_eq(
            pool.direct_texture(5).expect("slot 5 present"),
            &tex10
        ));

        // Verify `direct_slot_to_pos` matches every element of `direct_populated`.
        for (pos, (slot_i32, tex)) in pool.direct_populated.iter().enumerate() {
            let slot_i32 = *slot_i32;
            assert_eq!(pool.direct_slot_to_pos[slot_i32 as usize], pos as u32);
            assert!(Arc::ptr_eq(
                pool.direct_texture(slot_i32)
                    .expect("direct_texture matches direct_populated"),
                tex
            ));
        }

        // `scan_populated_direct(limit)` must filter accurately even when unordered.
        let mut bounded: Vec<i32> = pool
            .scan_populated_direct(50, &mm, &mut cache)
            .into_iter()
            .map(|(s, _)| s)
            .collect();
        bounded.sort_unstable();
        assert_eq!(bounded, [5, 7, 40]);

        // Disposing resets `direct_slot_to_pos`, `direct_populated`, and `backing_pages`.
        pool.dispose();
        assert_eq!(pool.direct_populated.len(), 0);
        assert!(pool.direct_texture(5).is_none());
        assert!(pool.backing_pages.ptrs.iter().all(Option::is_none));
        assert!(pool.backing_pages.probed.iter().all(|&w| w == 0));
        assert_eq!(pool.backing_pages.cached_cpu_remap_gen, 0);
    }

    #[test]
    fn sequential_lazy_vol_page_sweep_and_cpu_va_remap_soundness() {
        use crate::gpu_context::tests::make_test_gpu_context;
        use crate::image::texture_cache::TextureCache;
        use crate::memory::physical_memory::{CpuMemoryBackend, PhysicalMemory};
        use crate::memory::{MemoryManager, PteKind};
        use parking_lot::RwLock;
        use ryujinx_memory::range::HostMemoryRange;
        use ryujinx_memory::tracking::{
            MemoryTracking, MultiRegionHandle, RegionFlags, RegionHandle, SmartMultiRegionHandle,
            TrackableMemory,
        };
        use ryujinx_memory::writable_region::WritableRegion;
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

        struct NoopTrackable;
        impl TrackableMemory for NoopTrackable {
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

        struct RemappableBackingMem {
            backing: Box<[AtomicU64]>,
            page_map: RwLock<Vec<u64>>,
            cpu_remap_gen: AtomicU64,
            report_remap_gen: AtomicBool,
            tracking: MemoryTracking,
        }

        impl RemappableBackingMem {
            fn new(guest_pages: usize, backing_pages: usize) -> Self {
                let backing: Vec<AtomicU64> = (0..backing_pages * 512)
                    .map(|_| AtomicU64::new(0))
                    .collect();
                let tracking = MemoryTracking::new(Box::new(NoopTrackable), 4096, false);
                tracking.map(0, (guest_pages as u64) * 4096);
                Self {
                    backing: backing.into_boxed_slice(),
                    page_map: RwLock::new((0..guest_pages as u64).collect()),
                    cpu_remap_gen: AtomicU64::new(1),
                    report_remap_gen: AtomicBool::new(true),
                    tracking,
                }
            }

            fn write_word_raw(&self, backing_page: u64, word_idx: usize, val: u64) {
                self.backing[(backing_page as usize) * 512 + word_idx]
                    .store(val.to_le(), Ordering::Relaxed);
            }

            fn remap_guest_page(&self, guest_page: usize, backing_page: u64) {
                self.page_map.write()[guest_page] = backing_page;
                self.cpu_remap_gen.fetch_add(1, Ordering::Release);
            }

            fn copy_bytes_in(&self, va: u64, data: &[u8]) {
                let map = self.page_map.read();
                for (i, &b) in data.iter().enumerate() {
                    let cur = va + (i as u64);
                    let gp = (cur / 4096) as usize;
                    let bp = map[gp] as usize;
                    let off = (cur % 4096) as usize;
                    let word_idx = bp * 512 + (off / 8);
                    let shift = (off % 8) * 8;
                    let cur_w = u64::from_le(self.backing[word_idx].load(Ordering::Relaxed));
                    let next_w = (cur_w & !(0xFFu64 << shift)) | (u64::from(b) << shift);
                    self.backing[word_idx].store(next_w.to_le(), Ordering::Relaxed);
                }
            }

            fn copy_bytes_out(&self, va: u64, data: &mut [u8]) {
                let map = self.page_map.read();
                for (i, dst) in data.iter_mut().enumerate() {
                    let cur = va + (i as u64);
                    let gp = (cur / 4096) as usize;
                    let bp = map[gp] as usize;
                    let off = (cur % 4096) as usize;
                    let word_idx = bp * 512 + (off / 8);
                    let shift = (off % 8) * 8;
                    let cur_w = u64::from_le(self.backing[word_idx].load(Ordering::Relaxed));
                    *dst = ((cur_w >> shift) & 0xFF) as u8;
                }
            }
        }

        struct SharedBackingMem(Arc<RemappableBackingMem>);

        impl CpuMemoryBackend for SharedBackingMem {
            fn read(&self, va: u64, data: &mut [u8]) {
                self.0.copy_bytes_out(va, data);
            }
            fn write(&self, va: u64, data: &[u8]) {
                self.0.copy_bytes_in(va, data);
                let _ = self.0.tracking.virtual_memory_event(
                    va,
                    data.len() as u64,
                    true,
                    false,
                    None,
                    false,
                );
            }
            fn write_untracked(&self, va: u64, data: &[u8]) {
                self.0.copy_bytes_in(va, data);
            }
            fn get_span(&self, va: u64, size: usize, _tracked: bool) -> Vec<u8> {
                let mut out = vec![0u8; size];
                self.0.copy_bytes_out(va, &mut out);
                out
            }
            fn get_host_regions(&self, _va: u64, _size: u64) -> Vec<HostMemoryRange> {
                Vec::new()
            }
            fn is_mapped(&self, va: u64) -> bool {
                ((va / 4096) as usize) < self.0.page_map.read().len()
            }
            fn signal_memory_tracking(
                &self,
                va: u64,
                size: u64,
                write: bool,
                precise: bool,
                exempt_id: Option<i32>,
            ) {
                let _ = self
                    .0
                    .tracking
                    .virtual_memory_event(va, size, write, precise, exempt_id, false);
            }
            fn get_writable_region(&self, va: u64, size: usize, _tracked: bool) -> WritableRegion {
                WritableRegion::unmanaged(self.get_span(va, size, false))
            }
            fn write_with_redundancy_check(&self, va: u64, data: &[u8]) -> bool {
                self.write(va, data);
                true
            }
            fn begin_tracking(
                &self,
                address: u64,
                size: u64,
                id: i32,
                flags: RegionFlags,
            ) -> RegionHandle {
                self.0.tracking.begin_tracking(address, size, id, flags)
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
                self.0.tracking.begin_granular_tracking(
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
                self.0
                    .tracking
                    .begin_smart_granular_tracking(address, size, granularity, id)
            }
            fn backing_host_info(&self) -> Option<(usize, usize)> {
                Some((
                    self.0.backing.as_ptr() as usize,
                    self.0.backing.len() * std::mem::size_of::<AtomicU64>(),
                ))
            }
            fn translate_to_backing_pa(&self, va: u64) -> Option<u64> {
                let gp = (va / 4096) as usize;
                let bp = *self.0.page_map.read().get(gp)?;
                Some(bp * 4096 + (va % 4096))
            }
            fn cpu_remap_generation(&self) -> u64 {
                if self.0.report_remap_gen.load(Ordering::Acquire) {
                    self.0.cpu_remap_gen.load(Ordering::Acquire)
                } else {
                    0
                }
            }
        }

        const POOL: u64 = 0x1000;
        const VA_BASE: u64 = 0x2000_0000;
        const ALT_BACKING_PAGE: u64 = 32;
        const ALT_BACKING_PAGE_2: u64 = 33;

        let mem = Arc::new(RemappableBackingMem::new(32, 40));
        let ctx = Arc::new(make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(PhysicalMemory::new(Box::new(SharedBackingMem(Arc::clone(
            &mem,
        )))));
        let mm = MemoryManager::new(Box::new(Arc::clone(&pm)));
        mm.map(0x4000, VA_BASE, 0x1_0000, PteKind::Pitch);

        let desc_2d = |va: u64| TextureDescriptor {
            word0: 0x08 | (2 << 7) | (2 << 10) | (2 << 13) | (2 << 16),
            word1: va as u32,
            word2: 3 << 21,
            word4: 7 | (1 << 23),
            word5: 7,
            ..make_descriptor()
        };
        let encode =
            |d: TextureDescriptor| super::descriptor_words(&d).map(u64::to_le_bytes).concat();

        let mut pool = super::TexturePool::new(Arc::clone(&ctx), Arc::clone(&pm), POOL, 127);
        let mut cache = TextureCache::new(Arc::clone(&ctx), Arc::clone(&pm));

        // Populate slots 3 and 9 on page 0 and promote page 0 to volatile.
        pm.write(POOL + 3 * 0x20, &encode(desc_2d(VA_BASE + 0x1000)));
        pm.write(POOL + 9 * 0x20, &encode(desc_2d(VA_BASE + 0x2000)));
        ctx.advance_sequence();
        assert!(pool.get(3, &mm, &mut cache).is_some());
        assert!(pool.get(9, &mm, &mut cache).is_some());

        for i in 0..(u64::from(super::TEXTURE_POOL_VOLATILE_THRESHOLD) + 4) {
            pm.write(
                POOL + 11 * 0x20,
                &encode(desc_2d(VA_BASE + 0x3000 + (i & 3) * 0x1000)),
            );
            ctx.advance_sequence();
            let _ = pool.check_modified(&mut cache);
        }
        assert!(pool.has_volatile_pages(), "page 0 should be volatile");

        // Mutate BOTH slot 3 and sibling slot 9 untracked on volatile page 0,
        // then call `validate_slot_volatile(3, ...)`. Single-slot fast check
        // must invalidate ONLY slot 3, stamp `slot_checked_gen[3]`, populate
        // `BackingPageCache` at `cpu_remap_gen == 1`, and leave sibling slot 9
        // untouched until slot 9 itself is checked.
        pm.write_untracked(POOL + 3 * 0x20, &encode(desc_2d(VA_BASE + 0x5000)));
        pm.write_untracked(POOL + 9 * 0x20, &encode(desc_2d(VA_BASE + 0x6000)));
        ctx.bump_guest_pool_barrier_gen();
        let gen1 = ctx.guest_tex_pool_barrier_gen();
        assert!(pool.validate_slot_volatile(3, gen1, &mut cache));
        assert_eq!(pool.slot_checked_gen[3], super::compact_vol_gen(gen1).1);
        assert!(pool.volatile_page_checked_gen[0] < gen1);
        assert_eq!(pool.backing_pages.cached_cpu_remap_gen, 1);
        assert!(pool.backing_pages.ptrs[0].is_some());
        assert!(pool.get_cached_texture(3).is_none());
        assert!(
            pool.get_cached_texture(9).is_some(),
            "single-slot check on slot 3 must not sweep or invalidate sibling slot 9"
        );
        // Re-checking slot 3 at the same barrier_gen exits in O(1).
        assert!(!pool.validate_slot_volatile(3, gen1, &mut cache));
        // Checking sibling slot 9 at `gen1` independently detects its change.
        assert!(pool.validate_slot_volatile(9, gen1, &mut cache));
        assert_eq!(pool.slot_checked_gen[9], super::compact_vol_gen(gen1).1);
        assert!(pool.get_cached_texture(9).is_none());

        // Re-resolve slot 3, then simulate `svcUnmapMemory`/`svcMapMemory` by
        // remapping CPU VA page 1 (`POOL`) to `ALT_BACKING_PAGE` with a fresh
        // descriptor at slot 3 (with ZERO GPU remap!). The `cpu_remap_gen` bump
        // must invalidate `BackingPageCache` immediately.
        let old_tex3 = pool.get(3, &mm, &mut cache).expect("slot 3 resolved");
        let remapped_words = super::descriptor_words(&desc_2d(VA_BASE + 0x9000));
        for (k, &w) in remapped_words.iter().enumerate() {
            mem.write_word_raw(ALT_BACKING_PAGE, 3 * 4 + k, w);
        }
        mem.remap_guest_page(1, ALT_BACKING_PAGE);
        ctx.bump_guest_pool_barrier_gen();
        let gen2 = ctx.guest_tex_pool_barrier_gen();
        assert!(
            pool.validate_slot_volatile(3, gen2, &mut cache),
            "cpu_remap_gen bump must invalidate BackingPageCache and observe remap"
        );
        assert_eq!(pool.backing_pages.cached_cpu_remap_gen, 2);
        let new_tex3 = pool.get(3, &mm, &mut cache).expect("slot 3 re-resolved");
        assert!(!Arc::ptr_eq(&old_tex3, &new_tex3));

        // When a backend reports `cpu_remap_generation() == 0`, `BackingPageCache`
        // must clear and bypass caching via live `with_backing_slice`, remaining
        // sound even if the page is remapped without a generation bump.
        mem.report_remap_gen.store(false, Ordering::Release);
        let remapped_words2 = super::descriptor_words(&desc_2d(VA_BASE + 0xA000));
        for (k, &w) in remapped_words2.iter().enumerate() {
            mem.write_word_raw(ALT_BACKING_PAGE_2, 3 * 4 + k, w);
        }
        mem.page_map.write()[1] = ALT_BACKING_PAGE_2;
        ctx.bump_guest_pool_barrier_gen();
        let gen3 = ctx.guest_tex_pool_barrier_gen();
        assert!(
            pool.validate_slot_volatile(3, gen3, &mut cache),
            "cpu_remap_generation() == 0 must bypass BackingPageCache via live with_backing_slice"
        );
        assert_eq!(pool.backing_pages.cached_cpu_remap_gen, 0);
        assert!(pool.backing_pages.ptrs.iter().all(Option::is_none));
    }

    #[test]
    fn backing_page_cache_supports_non_4k_word_aligned_pool_and_survives_gpu_remap() {
        use crate::gpu_context::tests::make_test_gpu_context;
        use crate::image::texture_cache::TextureCache;
        use crate::memory::physical_memory::{CpuMemoryBackend, PhysicalMemory};
        use crate::memory::{MemoryManager, PteKind};
        use parking_lot::RwLock;
        use ryujinx_memory::range::HostMemoryRange;
        use ryujinx_memory::tracking::{
            MemoryTracking, MultiRegionHandle, RegionFlags, RegionHandle, SmartMultiRegionHandle,
            TrackableMemory,
        };
        use ryujinx_memory::writable_region::WritableRegion;
        use std::sync::Arc;
        use std::sync::atomic::{AtomicU64, Ordering};

        struct NoopTrackable;
        impl TrackableMemory for NoopTrackable {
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

        struct StraddledBackingMem {
            backing: Box<[AtomicU64]>,
            page_map: RwLock<Vec<u64>>,
            cpu_remap_gen: AtomicU64,
            tracking: MemoryTracking,
        }

        impl StraddledBackingMem {
            fn new(guest_pages: usize, backing_pages: usize) -> Self {
                let backing: Vec<AtomicU64> = (0..backing_pages * 512)
                    .map(|_| AtomicU64::new(0))
                    .collect();
                let tracking = MemoryTracking::new(Box::new(NoopTrackable), 4096, false);
                tracking.map(0, (guest_pages as u64) * 4096);
                Self {
                    backing: backing.into_boxed_slice(),
                    page_map: RwLock::new((0..guest_pages as u64).collect()),
                    cpu_remap_gen: AtomicU64::new(1),
                    tracking,
                }
            }

            fn remap_guest_page(&self, guest_page: usize, backing_page: u64) {
                self.page_map.write()[guest_page] = backing_page;
                self.cpu_remap_gen.fetch_add(1, Ordering::Release);
            }

            fn copy_bytes_in(&self, va: u64, data: &[u8]) {
                let map = self.page_map.read();
                for (i, &b) in data.iter().enumerate() {
                    let cur = va + (i as u64);
                    let gp = (cur / 4096) as usize;
                    let bp = map[gp] as usize;
                    let off = (cur % 4096) as usize;
                    let word_idx = bp * 512 + (off / 8);
                    let shift = (off % 8) * 8;
                    let cur_w = u64::from_le(self.backing[word_idx].load(Ordering::Relaxed));
                    let next_w = (cur_w & !(0xFFu64 << shift)) | (u64::from(b) << shift);
                    self.backing[word_idx].store(next_w.to_le(), Ordering::Relaxed);
                }
            }

            fn copy_bytes_out(&self, va: u64, data: &mut [u8]) {
                let map = self.page_map.read();
                for (i, dst) in data.iter_mut().enumerate() {
                    let cur = va + (i as u64);
                    let gp = (cur / 4096) as usize;
                    let bp = map[gp] as usize;
                    let off = (cur % 4096) as usize;
                    let word_idx = bp * 512 + (off / 8);
                    let shift = (off % 8) * 8;
                    let cur_w = u64::from_le(self.backing[word_idx].load(Ordering::Relaxed));
                    *dst = ((cur_w >> shift) & 0xFF) as u8;
                }
            }
        }

        struct SharedStraddledMem(Arc<StraddledBackingMem>);

        impl CpuMemoryBackend for SharedStraddledMem {
            fn read(&self, va: u64, data: &mut [u8]) {
                self.0.copy_bytes_out(va, data);
            }
            fn write(&self, va: u64, data: &[u8]) {
                self.0.copy_bytes_in(va, data);
                let _ = self.0.tracking.virtual_memory_event(
                    va,
                    data.len() as u64,
                    true,
                    false,
                    None,
                    false,
                );
            }
            fn write_untracked(&self, va: u64, data: &[u8]) {
                self.0.copy_bytes_in(va, data);
            }
            fn get_span(&self, va: u64, size: usize, _tracked: bool) -> Vec<u8> {
                let mut out = vec![0u8; size];
                self.0.copy_bytes_out(va, &mut out);
                out
            }
            fn get_host_regions(&self, _va: u64, _size: u64) -> Vec<HostMemoryRange> {
                Vec::new()
            }
            fn is_mapped(&self, va: u64) -> bool {
                ((va / 4096) as usize) < self.0.page_map.read().len()
            }
            fn signal_memory_tracking(
                &self,
                va: u64,
                size: u64,
                write: bool,
                precise: bool,
                exempt_id: Option<i32>,
            ) {
                let _ = self
                    .0
                    .tracking
                    .virtual_memory_event(va, size, write, precise, exempt_id, false);
            }
            fn get_writable_region(&self, va: u64, size: usize, _tracked: bool) -> WritableRegion {
                WritableRegion::unmanaged(self.get_span(va, size, false))
            }
            fn write_with_redundancy_check(&self, va: u64, data: &[u8]) -> bool {
                self.write(va, data);
                true
            }
            fn begin_tracking(
                &self,
                address: u64,
                size: u64,
                id: i32,
                flags: RegionFlags,
            ) -> RegionHandle {
                self.0.tracking.begin_tracking(address, size, id, flags)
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
                self.0.tracking.begin_granular_tracking(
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
                self.0
                    .tracking
                    .begin_smart_granular_tracking(address, size, granularity, id)
            }
            fn backing_host_info(&self) -> Option<(usize, usize)> {
                Some((
                    self.0.backing.as_ptr() as usize,
                    self.0.backing.len() * std::mem::size_of::<AtomicU64>(),
                ))
            }
            fn translate_to_backing_pa(&self, va: u64) -> Option<u64> {
                let gp = (va / 4096) as usize;
                let bp = *self.0.page_map.read().get(gp)?;
                Some(bp * 4096 + (va % 4096))
            }
            fn cpu_remap_generation(&self) -> u64 {
                self.0.cpu_remap_gen.load(Ordering::Acquire)
            }
        }

        // Pool starts at +0x200 inside guest page 1 (non-4K-aligned, 8-byte word-aligned)
        // and straddles into contiguous guest page 2 (`0x1200..0x2200`).
        const POOL: u64 = 0x1200;
        const VA_BASE: u64 = 0x3000_0000;
        const ALT_BACKING_PAGE: u64 = 24;

        let mem = Arc::new(StraddledBackingMem::new(16, 32));
        let ctx = Arc::new(make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(PhysicalMemory::new(Box::new(SharedStraddledMem(
            Arc::clone(&mem),
        ))));
        let mm = MemoryManager::new(Box::new(Arc::clone(&pm)));
        for p in 0u64..12 {
            mm.map(
                0x4000 + p * 0x1000,
                VA_BASE + p * 0x1000,
                0x1000,
                PteKind::Pitch,
            );
        }
        let desc_2d = |va: u64| TextureDescriptor {
            word0: 0x08 | (2 << 7) | (2 << 10) | (2 << 13) | (2 << 16),
            word1: va as u32,
            word2: 3 << 21,
            word4: 7 | (1 << 23),
            word5: 7,
            ..make_descriptor()
        };
        let encode =
            |d: TextureDescriptor| super::descriptor_words(&d).map(u64::to_le_bytes).concat();
        let mut cache = TextureCache::new(Arc::clone(&ctx), Arc::clone(&pm));
        let mut pool = super::TexturePool::new(Arc::clone(&ctx), Arc::clone(&pm), POOL, 127);
        assert!(pool.backing_pages.pool_word_aligned);

        // Non-8-byte-aligned address stays disabled.
        let unaligned_cache = super::BackingPageCache::new(1, 0x1204);
        assert!(!unaligned_cache.pool_word_aligned);

        // Populate slot 120 (lives in straddled guest page 2 at 0x1200 + 120*0x20 = 0x2100).
        pm.write(POOL + 120 * 0x20, &encode(desc_2d(VA_BASE + 0x1000)));
        ctx.advance_sequence();
        assert!(pool.get(120, &mm, &mut cache).is_some());

        // Trigger volatile promotion on page 0.
        for i in 0..(u64::from(super::TEXTURE_POOL_VOLATILE_THRESHOLD) + 4) {
            pm.write(
                POOL + 0x20,
                &encode(desc_2d(VA_BASE + ((i & 3) + 2) * 0x1000)),
            );
            ctx.advance_sequence();
            let _ = pool.check_modified(&mut cache);
        }
        assert!(pool.has_volatile_pages());

        // Contiguous straddled backing page populates `BackingPageCache`.
        pm.write_untracked(POOL + 120 * 0x20, &encode(desc_2d(VA_BASE + 0x9000)));
        ctx.bump_guest_pool_barrier_gen();
        let gen1 = ctx.guest_tex_pool_barrier_gen();
        assert!(pool.validate_slot_volatile(120, gen1, &mut cache));
        assert_eq!(pool.backing_pages.cached_cpu_remap_gen, 1);
        assert!(pool.backing_pages.ptrs[0].is_some());

        // Unrelated GPU remap must NOT clear `backing_pages` (CPU VA -> DRAM is unchanged).
        mm.map(0xE000, VA_BASE + 0x40000, 0x1000, PteKind::Pitch);
        pool.sync_remaps(&mm, &mut cache);
        assert!(
            pool.backing_pages.ptrs[0].is_some(),
            "GPU remap must not discard CPU-VA BackingPageCache entries"
        );

        // Remapping straddled guest page 2 to a non-contiguous backing page bumps
        // `cpu_remap_gen`, invalidating `BackingPageCache` and cleanly falling back.
        let _ = pool.get(120, &mm, &mut cache);
        mem.remap_guest_page(2, ALT_BACKING_PAGE);
        pm.write_untracked(POOL + 120 * 0x20, &encode(desc_2d(VA_BASE + 0xA000)));
        ctx.bump_guest_pool_barrier_gen();
        let gen2 = ctx.guest_tex_pool_barrier_gen();
        assert!(pool.validate_slot_volatile(120, gen2, &mut cache));
        assert_eq!(pool.backing_pages.cached_cpu_remap_gen, 2);
        assert!(
            pool.backing_pages.ptrs[0].is_none(),
            "non-contiguous straddled pages must not cache a backing pointer"
        );
    }

    #[test]
    fn diff_volatile_page_bytes_matches_scalar_parity() {
        let mut bytes = [0u8; 4096];
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(37)) ^ (i >> 3)) as u8;
        }
        let mut init_shadow = [0u64; 512];
        for (dst, chunk) in init_shadow.iter_mut().zip(bytes.chunks_exact(8)) {
            *dst = u64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
        }

        // Identical page must report 0 changes.
        let mut s_fast = init_shadow;
        let mut s_scalar = init_shadow;
        let mut idx_fast = [0u8; 128];
        let mut idx_scalar = [0u8; 128];
        assert_eq!(
            super::diff_volatile_page_bytes(&bytes, &mut s_fast, &mut idx_fast),
            0
        );
        assert_eq!(
            super::diff_volatile_page_bytes_scalar(&bytes, &mut s_scalar, &mut idx_scalar),
            0
        );
        assert_eq!(s_fast, s_scalar);

        // Mutate individual slots spanning first, middle, and last 4-slot blocks.
        let mutated_slots = [0usize, 1, 3, 4, 17, 63, 64, 125, 127];
        for &slot in &mutated_slots {
            bytes[slot * 32 + (slot % 32)] ^= 0x5A;
        }
        let n_fast = super::diff_volatile_page_bytes(&bytes, &mut s_fast, &mut idx_fast);
        let n_scalar =
            super::diff_volatile_page_bytes_scalar(&bytes, &mut s_scalar, &mut idx_scalar);
        assert_eq!(n_fast, mutated_slots.len());
        assert_eq!(n_fast, n_scalar);
        assert_eq!(&idx_fast[..n_fast], &idx_scalar[..n_scalar]);
        assert_eq!(s_fast, s_scalar);
    }

    #[test]
    fn direct_dirty_bitmap_deduplicates_over_2048_slots_without_overflow_and_caps_volatile_sweep() {
        use crate::gpu_context::tests::make_test_gpu_context;
        use crate::image::texture_cache::TextureCache;
        use crate::memory::physical_memory::tests::make_test_physical_memory;
        use crate::memory::{MemoryManager, PteKind};
        use std::sync::Arc;

        // 4,096 slots = 32 pages (128 KiB): pages 0..24 are inside a 3,072-slot
        // direct array while pages 24..32 are trailing transient ring pages.
        const POOL: u64 = 0x1_0000;
        const SLOTS: i32 = 4096;
        const DIRECT_LIMIT: i32 = 3072;
        const VA_BASE: u64 = 0x2000_0000;

        let ctx = Arc::new(make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x8_0000));
        let mm = MemoryManager::new(Box::new(Arc::clone(&pm)));
        mm.map(0x4_0000, VA_BASE, 0x2_0000, PteKind::Pitch);

        let desc_2d = |va: u64| TextureDescriptor {
            word0: 0x08 | (2 << 7) | (2 << 10) | (2 << 13) | (2 << 16),
            word1: va as u32,
            word2: 3 << 21,
            word4: 7 | (1 << 23),
            word5: 7,
            ..make_descriptor()
        };
        let encode =
            |d: TextureDescriptor| super::descriptor_words(&d).map(u64::to_le_bytes).concat();

        let mut pool = super::TexturePool::new(Arc::clone(&ctx), Arc::clone(&pm), POOL, SLOTS - 1);
        let mut cache = TextureCache::new(Arc::clone(&ctx), Arc::clone(&pm));

        // Initial direct scan populates `direct_populated` and clears `direct_dirty_full_rebuild`.
        let mask_2d = super::direct_wanted_mask_for_array(Target::Texture2D);
        let init = pool.scan_populated_direct_ref(DIRECT_LIMIT, mask_2d, &mm, &mut cache);
        assert_eq!(init.len(), 0);
        assert!(!pool.direct_dirty_full_rebuild);

        // Dirty 2,500 distinct slots (> previous 2,048 Vec cap) PLUS duplicate
        // marks on the same slots — bitmap must deduplicate with ZERO overflow.
        for s in 0..2500usize {
            pool.note_direct_dirty_slot(s);
            pool.note_direct_dirty_slot(s);
        }
        assert!(
            !pool.direct_dirty_full_rebuild,
            "marking >2048 dirty slots must never trigger full rebuild overflow"
        );
        assert!(pool.direct_dirty_any);
        assert_eq!(pool.direct_dirty_slots_vec().len(), 2500);

        // Write descriptors into 3 slots across the burst and verify incremental
        // patch drains the bitmap cleanly and records deltas without resetting.
        let seq_before = pool.modified_sequence_number();
        pm.write(POOL + 10 * 0x20, &encode(desc_2d(VA_BASE + 0x1000)));
        pm.write(POOL + 1500 * 0x20, &encode(desc_2d(VA_BASE + 0x2000)));
        pm.write(POOL + 2499 * 0x20, &encode(desc_2d(VA_BASE + 0x3000)));
        ctx.advance_sequence();

        let patched = pool.scan_populated_direct_ref(DIRECT_LIMIT, mask_2d, &mm, &mut cache);
        let mut patched_slots: Vec<i32> = patched.iter().map(|(s, _)| *s).collect();
        patched_slots.sort_unstable();
        assert_eq!(patched_slots, [10, 1500, 2499]);
        assert!(!pool.direct_dirty_any);
        assert!(!pool.direct_dirty_full_rebuild);
        let mut deltas = Vec::new();
        assert!(
            pool.direct_delta_since(seq_before, &mut deltas),
            "incremental patch after >2048 dirty marks must preserve direct_deltas"
        );
        assert_eq!(deltas, [10, 1500, 2499]);

        // Promote a trailing ring page (page 25, slot 3200 >= DIRECT_LIMIT) to
        // volatile, populate slot 3200, then mutate slot 3200 untracked.
        // A capped `sync_volatile_for_direct(..., DIRECT_LIMIT, ...)` must NOT
        // sweep page 25 (leaving slot 3200 cached until lazy validation).
        let tail_slot = 3200usize;
        let tail_page = tail_slot >> 7;
        assert!(tail_page >= (DIRECT_LIMIT as usize).div_ceil(128));
        for step in 0..(u64::from(super::TEXTURE_POOL_VOLATILE_THRESHOLD) + 4) {
            pm.write(
                POOL + (tail_slot as u64) * 0x20,
                &encode(desc_2d(VA_BASE + ((step & 3) + 4) * 0x1000)),
            );
            ctx.advance_sequence();
            let _ = pool.check_modified(&mut cache);
        }
        assert!(pool.is_volatile_page_bit_set(tail_page));
        assert!(pool.get(tail_slot as i32, &mm, &mut cache).is_some());

        pm.write_untracked(
            POOL + (tail_slot as u64) * 0x20,
            &encode(desc_2d(VA_BASE + 0xA000)),
        );
        ctx.bump_guest_pool_barrier_gen();
        let gen1 = ctx.guest_tex_pool_barrier_gen();
        let mut backing_ok = None;
        assert!(
            !pool.sync_volatile_for_direct(
                gen1,
                DIRECT_LIMIT as usize,
                ctx.frame_number(),
                &mut cache,
            ),
            "capped direct volatile sweep must skip trailing ring page {tail_page}"
        );
        assert!(
            pool.get_cached_texture(tail_slot as i32).is_some(),
            "trailing volatile ring slot must remain untouched by capped direct sweep"
        );
        assert!(
            pool.validate_slot_volatile_synced(tail_slot as i32, gen1, &mut backing_ok, &mut cache),
            "lazy validate_slot_volatile_synced must still detect change on trailing page"
        );
        assert!(
            backing_ok.is_some(),
            "cold volatile validation must lazily initialize backing_cache_enabled"
        );
        assert!(pool.get_cached_texture(tail_slot as i32).is_none());
    }

    #[test]
    fn direct_dirty_summary_parity_invalid_slot_filter_and_cold_page_demotion() {
        use crate::gpu_context::tests::make_test_gpu_context;
        use crate::image::texture_cache::TextureCache;
        use crate::memory::physical_memory::tests::make_test_physical_memory;
        use crate::memory::{MemoryManager, PteKind};
        use std::sync::Arc;

        const POOL: u64 = 0x1000;
        const VA_BASE: u64 = 0x2000_0000;
        const SLOTS: i32 = 8192;

        let ctx = Arc::new(make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x8_0000));
        let mm = MemoryManager::new(Box::new(Arc::clone(&pm)));
        mm.map(0x4_4000, VA_BASE, 0x2_0000, PteKind::Pitch);

        let desc_2d = |va: u64| TextureDescriptor {
            word0: 0x08 | (2 << 7) | (2 << 10) | (2 << 13) | (2 << 16),
            word1: va as u32,
            word2: ((va >> 32) as u32) | (3 << 21),
            word4: 7 | (1 << 23),
            word5: 7,
            ..make_descriptor()
        };
        let encode =
            |d: TextureDescriptor| super::descriptor_words(&d).map(u64::to_le_bytes).concat();

        let mut pool = super::TexturePool::new(Arc::clone(&ctx), Arc::clone(&pm), POOL, SLOTS - 1);
        let mut cache = TextureCache::new(Arc::clone(&ctx), Arc::clone(&pm));

        // 1) Initial scan builds `direct_populated` up to 4096 slots, clearing summary & bitmap.
        let mask_2d = super::direct_wanted_mask_for_array(Target::Texture2D);
        pm.write(POOL + 5 * 0x20, &encode(desc_2d(VA_BASE + 0x1000)));
        ctx.advance_sequence();
        let init = pool.scan_populated_direct_ref(4096, mask_2d, &mm, &mut cache);
        assert_eq!(init.len(), 1);
        assert!(pool.direct_dirty_summary.iter().all(|&w| w == 0));
        assert!(pool.direct_dirty_bitmap.iter().all(|&w| w == 0));

        // 2) `invalidate_slot` must reject `raw_va >= (1 << 40)` and `format == 0`
        //    descriptors without dirtying `direct_dirty_bitmap` or `direct_dirty_summary`.
        let bad_va_desc = desc_2d(1u64 << 40);
        let bad_fmt_desc = TextureDescriptor {
            word0: 0, // format == 0
            word1: (VA_BASE + 0x2000) as u32,
            word2: 3 << 21,
            word4: 7 | (1 << 23),
            word5: 7,
            ..make_descriptor()
        };
        pm.write(POOL + 20 * 0x20, &encode(bad_va_desc));
        pm.write(POOL + 21 * 0x20, &encode(bad_fmt_desc));
        ctx.advance_sequence();
        let _ = pool.check_modified(&mut cache);
        assert!(
            !pool.direct_dirty_any,
            "invalid VA >= 1<<40 and format==0 slots must not mark direct_dirty"
        );
        assert!(pool.direct_dirty_summary.iter().all(|&w| w == 0));

        // 3) `direct_dirty_summary` parity across sparse wide slots including tail > limit.
        let wide_slots = [12usize, 63, 64, 4095, 4096, 5120, 8191];
        for &s in &wide_slots {
            pool.note_direct_dirty_slot(s);
        }
        assert_eq!(pool.direct_dirty_slots_vec(), wide_slots);
        for (w, &word) in pool.direct_dirty_bitmap.iter().enumerate() {
            let summary_bit = (pool.direct_dirty_summary[w >> 6] >> (w & 63)) & 1;
            assert_eq!(
                summary_bit != 0,
                word != 0,
                "summary word bit mismatch for bitmap word {w}"
            );
        }
        pm.write(POOL + 64 * 0x20, &encode(desc_2d(VA_BASE + 0x3000)));
        ctx.advance_sequence();
        let patched = pool.scan_populated_direct_ref(4096, mask_2d, &mm, &mut cache);
        let mut patched_ids: Vec<i32> = patched.iter().map(|(s, _)| *s).collect();
        patched_ids.sort_unstable();
        assert_eq!(patched_ids, [5, 64]);
        assert!(
            pool.direct_dirty_summary.iter().all(|&w| w == 0),
            "scan_populated_direct_ref must clear both in-range and tail summary bits"
        );
        assert!(
            pool.direct_dirty_bitmap.iter().all(|&w| w == 0),
            "scan_populated_direct_ref must clear both in-range and tail bitmap words"
        );

        // 4) Frame-gated volatile page demotion + exponential backoff + seeded hashes.
        for step in 0..(u64::from(super::TEXTURE_POOL_VOLATILE_THRESHOLD) + 4) {
            pm.write(POOL + 9 * 0x20, &encode(desc_2d(VA_BASE + step * 0x1000)));
            ctx.advance_sequence();
            let _ = pool.check_modified(&mut cache);
            if pool.is_volatile_page_bit_set(0) {
                break;
            }
        }
        assert!(
            pool.is_volatile_page_bit_set(0),
            "page 0 must become volatile"
        );
        assert!(pool.volatile_shadows.has_page(0));
        assert_eq!(pool.volatile_unchanged_sweeps[0], 0);
        assert_eq!(pool.volatile_hasty_demotions[0], 0);

        // Confirm `read_descriptor_words` returns exact descriptor words for slot 5.
        let expected_slot5 = super::descriptor_words(&desc_2d(VA_BASE + 0x1000));
        assert_eq!(pool.read_descriptor_words(5), Some(expected_slot5));

        // `VOLATILE_DEMOTE_UNCHANGED_SWEEPS` unchanged sweeps within the SAME
        // frame must NOT demote page 0!
        for sweep in 1..=super::VOLATILE_DEMOTE_UNCHANGED_SWEEPS {
            ctx.bump_guest_pool_barrier_gen();
            let _ = pool.sync_volatile_for_direct(
                ctx.guest_tex_pool_barrier_gen(),
                128,
                ctx.frame_number(),
                &mut cache,
            );
            assert!(
                pool.is_volatile_page_bit_set(0),
                "page 0 must stay volatile after {sweep} sweeps within 1 frame"
            );
            assert_eq!(pool.volatile_unchanged_sweeps[0], sweep);
        }

        // Advancing `VOLATILE_DEMOTE_MIN_COLD_FRAMES - 1` frames is still below
        // the cold floor.
        for _ in 0..(super::VOLATILE_DEMOTE_MIN_COLD_FRAMES - 1) {
            ctx.advance_frame();
        }
        ctx.bump_guest_pool_barrier_gen();
        pool.last_full_volatile_sweep_frame = 0;
        let _ = pool.check_modified(&mut cache);
        assert!(
            pool.is_volatile_page_bit_set(0),
            "frames below cold floor must NOT demote page 0 yet"
        );

        // Cold-floor frame + unchanged sweep batch-demotes page 0 via
        // `sync_volatile_for_direct` (once-per-frame demotion check) and seeds
        // hashes from shadow!
        ctx.advance_frame();
        ctx.bump_guest_pool_barrier_gen();
        let _ = pool.sync_volatile_for_direct(
            ctx.guest_tex_pool_barrier_gen(),
            128,
            ctx.frame_number(),
            &mut cache,
        );
        assert!(
            !pool.is_volatile_page_bit_set(0),
            "cold-floor frames + unchanged sweeps must batch-demote page 0"
        );
        assert!(!pool.pool.is_page_volatile(0));
        assert!(!pool.volatile_shadows.has_page(0));
        assert_eq!(pool.volatile_unchanged_sweeps[0], 0);
        assert_ne!(
            pool.full_page_hashes[0], 0,
            "demotion must seed full_page_hashes from volatile shadow"
        );
        let seeded_subpages: [u64; 8] = core::array::from_fn(|i| pool.page_hashes[i]);
        assert!(
            seeded_subpages.iter().all(|&h| h != 0),
            "demotion must seed all 8 512B sub-page hashes from volatile shadow"
        );

        // After demotion, tracked writes to ONLY slot 5 (sub-page 0) invalidate
        // slot 5 while leaving sub-pages 1..8 hashes intact!
        pm.write(POOL + 5 * 0x20, &encode(desc_2d(VA_BASE + 0x8000)));
        ctx.advance_sequence();
        let _ = pool.check_modified(&mut cache);
        assert!(
            pool.get_cached_texture(5).is_none(),
            "post-demotion tracked write must invalidate slot 5"
        );
        assert_ne!(pool.page_hashes[0], seeded_subpages[0]);
        assert_eq!(
            &pool.page_hashes[1..8],
            &seeded_subpages[1..8],
            "unchanged sub-pages 1..8 must retain seeded hashes"
        );

        // Re-promoting page 0 within 30 frames of demotion counts as hasty and
        // doubles the required cold hysteresis from `MIN_COLD_FRAMES` to `2x`!
        for _ in 0..10 {
            ctx.advance_frame();
        }
        for step in 0..(u64::from(super::TEXTURE_POOL_VOLATILE_THRESHOLD) + 4) {
            pm.write(
                POOL + 9 * 0x20,
                &encode(desc_2d(VA_BASE + 0x4_0000 + step * 0x1000)),
            );
            ctx.advance_sequence();
            let _ = pool.check_modified(&mut cache);
            if pool.is_volatile_page_bit_set(0) {
                break;
            }
        }
        assert!(pool.is_volatile_page_bit_set(0));
        assert_eq!(
            pool.volatile_hasty_demotions[0], 1,
            "re-promotion within 30 frames must increment volatile_hasty_demotions"
        );
        for _ in 0..super::VOLATILE_DEMOTE_MIN_COLD_FRAMES {
            ctx.advance_frame();
        }
        for _ in 0..super::VOLATILE_DEMOTE_UNCHANGED_SWEEPS {
            ctx.bump_guest_pool_barrier_gen();
            let _ = pool.sync_volatile_for_direct(
                ctx.guest_tex_pool_barrier_gen(),
                128,
                ctx.frame_number(),
                &mut cache,
            );
        }
        assert!(
            pool.is_volatile_page_bit_set(0),
            "1x cold floor must NOT demote after hasty backoff doubled threshold to 2x"
        );
        for _ in 0..super::VOLATILE_DEMOTE_MIN_COLD_FRAMES {
            ctx.advance_frame();
        }
        ctx.bump_guest_pool_barrier_gen();
        let _ = pool.sync_volatile_for_direct(
            ctx.guest_tex_pool_barrier_gen(),
            128,
            ctx.frame_number(),
            &mut cache,
        );
        assert!(
            !pool.is_volatile_page_bit_set(0),
            "2x cold floor + unchanged sweeps must demote after 1x backoff"
        );
    }

    #[test]
    fn sync_volatile_for_direct_demotes_cold_pages_once_per_frame_without_starvation() {
        use crate::gpu_context::tests::make_test_gpu_context;
        use crate::image::texture_cache::TextureCache;
        use crate::memory::physical_memory::tests::make_test_physical_memory;
        use std::sync::Arc;

        const POOL: u64 = 0x1000;
        const VA_BASE: u64 = 0x2000_0000;
        const SLOTS: i32 = 256; // Exactly 2 x 4 KiB pool pages (page 0 and page 1).

        let ctx = Arc::new(make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x8_0000));

        let desc_2d = |va: u64| TextureDescriptor {
            word0: 0x08 | (2 << 7) | (2 << 10) | (2 << 13) | (2 << 16),
            word1: va as u32,
            word2: ((va >> 32) as u32) | (3 << 21),
            word4: 7 | (1 << 23),
            word5: 7,
            ..make_descriptor()
        };
        let encode =
            |d: TextureDescriptor| super::descriptor_words(&d).map(u64::to_le_bytes).concat();

        let mut pool = super::TexturePool::new(Arc::clone(&ctx), Arc::clone(&pm), POOL, SLOTS - 1);
        let mut cache = TextureCache::new(Arc::clone(&ctx), Arc::clone(&pm));

        // Promote both page 0 (slot 1) and page 1 (slot 129) to volatile on frame 0.
        for step in 0..(u64::from(super::TEXTURE_POOL_VOLATILE_THRESHOLD) + 4) {
            pm.write(POOL + 0x20, &encode(desc_2d(VA_BASE + step * 0x1000)));
            ctx.advance_sequence();
            let _ = pool.check_modified(&mut cache);
            if pool.is_volatile_page_bit_set(0) {
                break;
            }
        }
        for step in 0..(u64::from(super::TEXTURE_POOL_VOLATILE_THRESHOLD) + 4) {
            pm.write(POOL + 129 * 0x20, &encode(desc_2d(VA_BASE + step * 0x1000)));
            ctx.advance_sequence();
            let _ = pool.check_modified(&mut cache);
            if pool.is_volatile_page_bit_set(1) {
                break;
            }
        }
        assert!(pool.is_volatile_page_bit_set(0));
        assert!(pool.is_volatile_page_bit_set(1));

        // Accumulate >= `VOLATILE_DEMOTE_UNCHANGED_SWEEPS` unchanged sweeps on
        // frame 0 via `sync_volatile_for_direct`.
        for _ in 0..super::VOLATILE_DEMOTE_UNCHANGED_SWEEPS {
            ctx.bump_guest_pool_barrier_gen();
            let _ = pool.sync_volatile_for_direct(
                ctx.guest_tex_pool_barrier_gen(),
                256,
                ctx.frame_number(),
                &mut cache,
            );
        }
        // Advance frames `1..=below_floor` sweeping via `sync_volatile_for_direct`
        // every frame (never calling periodic GC `check_modified`): both pages stay
        // volatile below the cold floor, and `last_full_volatile_sweep_frame`
        // reaches `below_floor`.
        let floor = u64::from(super::VOLATILE_DEMOTE_MIN_COLD_FRAMES);
        let below_floor = floor - 1;
        for _ in 0..below_floor {
            ctx.advance_frame();
            let _ = pool.sync_volatile_for_direct(
                ctx.guest_tex_pool_barrier_gen(),
                256,
                ctx.frame_number(),
                &mut cache,
            );
        }
        assert_eq!(ctx.frame_number(), below_floor);
        assert!(pool.is_volatile_page_bit_set(0));
        assert!(pool.is_volatile_page_bit_set(1));
        assert_eq!(pool.last_demote_check_frame, below_floor);
        assert_eq!(pool.last_full_volatile_sweep_frame, below_floor);

        // Cold-floor frame, 1st `sync_volatile_for_direct` (capped to page 0):
        // demotes cold page 0 immediately (no starvation!), leaving page 1
        // volatile and recording `last_demote_check_frame == floor`.
        ctx.advance_frame();
        assert_eq!(ctx.frame_number(), floor);
        let _ = pool.sync_volatile_for_direct(
            ctx.guest_tex_pool_barrier_gen(),
            128,
            ctx.frame_number(),
            &mut cache,
        );
        assert!(
            !pool.is_volatile_page_bit_set(0),
            "first sync_volatile_for_direct on cold-floor frame must demote cold page 0"
        );
        assert!(
            pool.is_volatile_page_bit_set(1),
            "capped sweep for page 0 must leave page 1 volatile"
        );
        assert_eq!(pool.last_demote_check_frame, floor);
        assert_eq!(pool.last_full_volatile_sweep_frame, below_floor);

        // Cold-floor frame, 2nd `sync_volatile_for_direct` (uncapped across all
        // 256 slots): intra-frame demotion check is gated off
        // (`cur_frame == last_demote_check_frame`), so page 1 stays volatile
        // mid-frame AND `last_full_volatile_sweep_frame` is NOT bumped when
        // demotion did not run!
        ctx.bump_guest_pool_barrier_gen();
        let _ = pool.sync_volatile_for_direct(
            ctx.guest_tex_pool_barrier_gen(),
            256,
            ctx.frame_number(),
            &mut cache,
        );
        assert!(
            pool.is_volatile_page_bit_set(1),
            "second intra-frame sync_volatile_for_direct must skip demotion syscalls"
        );
        assert_eq!(
            pool.last_full_volatile_sweep_frame, below_floor,
            "force_volatile_sweep without demotion must not bump last_full_volatile_sweep_frame"
        );

        // Next frame (`floor + 1`): next `sync_volatile_for_direct` runs its
        // once-per-frame demotion check, demotes cold page 1, and updates
        // `last_full_volatile_sweep_frame`.
        ctx.advance_frame();
        assert_eq!(ctx.frame_number(), floor + 1);
        let _ = pool.sync_volatile_for_direct(
            ctx.guest_tex_pool_barrier_gen(),
            256,
            ctx.frame_number(),
            &mut cache,
        );
        assert!(
            !pool.is_volatile_page_bit_set(1),
            "next frame's sync_volatile_for_direct must demote cold page 1"
        );
        assert!(!pool.pool.has_volatile_pages());
        assert_eq!(pool.last_demote_check_frame, floor + 1);
        assert_eq!(pool.last_full_volatile_sweep_frame, floor + 1);
    }

    #[test]
    fn o_disposed_direct_bindless_patching_and_presynced_parity() {
        use crate::gpu_context::tests::make_test_gpu_context;
        use crate::image::texture_cache::TextureCache;
        use crate::memory::physical_memory::tests::make_test_physical_memory;
        use crate::memory::{MemoryManager, PteKind};
        use std::sync::Arc;

        const POOL: u64 = 0x1000;
        const VA_BASE: u64 = 0x2000_0000;

        let ctx = Arc::new(make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x8_0000));
        let mm = MemoryManager::new(Box::new(Arc::clone(&pm)));
        mm.map(0x1_0000, VA_BASE, 0x4_0000, PteKind::Pitch);

        let desc_2d = |va: u64| TextureDescriptor {
            word0: 0x08 | (2 << 7) | (2 << 10) | (2 << 13) | (2 << 16),
            word1: va as u32,
            word2: ((va >> 32) as u32) | (3 << 21),
            word4: 7 | (1 << 23),
            word5: 7,
            ..make_descriptor()
        };
        let encode =
            |d: TextureDescriptor| super::descriptor_words(&d).map(u64::to_le_bytes).concat();

        for (slot, page) in [(2u64, 0u64), (5, 1), (8, 2), (12, 3)] {
            pm.write(
                POOL + slot * 0x20,
                &encode(desc_2d(VA_BASE + page * 0x4000)),
            );
        }

        let mut pool = super::TexturePool::new(Arc::clone(&ctx), Arc::clone(&pm), POOL, 31);
        let mut cache = TextureCache::new(Arc::clone(&ctx), Arc::clone(&pm));
        let mask_2d = super::direct_wanted_mask_for_array(Target::Texture2D);

        let init = pool.scan_populated_direct_ref(32, mask_2d, &mm, &mut cache);
        assert_eq!(init.len(), 4);
        let tex2 = Arc::clone(pool.direct_texture(2).expect("slot 2"));
        let tex5 = Arc::clone(pool.direct_texture(5).expect("slot 5"));
        let tex8 = Arc::clone(pool.direct_texture(8).expect("slot 8"));
        let tex12 = Arc::clone(pool.direct_texture(12).expect("slot 12"));
        assert!(!tex2.has_tracking_dirty_fast());
        assert!(!tex2.check_modified(false));

        let seq_before_unrelated = pool.modified_sequence_number();
        // Unrelated OOB direct-bindless disposal bump (e.g. another pool or
        // host-texture replace) must NOT bump this pool's modified sequence or
        // disturb any live entries.
        crate::image::texture::bump_direct_bindless_oob_dispose_gen();
        let after_unrelated = pool.scan_populated_direct_ref_presynced(
            32,
            mask_2d,
            ctx.guest_tex_pool_barrier_gen(),
            mm.remap_generation(),
            &mm,
            &mut cache,
        );
        assert_eq!(after_unrelated.len(), 4);
        assert_eq!(pool.modified_sequence_number(), seq_before_unrelated);
        assert!(Arc::ptr_eq(&tex2, pool.direct_texture(2).expect("slot 2")));
        assert!(Arc::ptr_eq(&tex5, pool.direct_texture(5).expect("slot 5")));

        // Dispose slot 5 via refcount -> 0 and slot 12 via `dispose_for_shutdown()`:
        // both must push their slot IDs into `pool.invalidator.pending_disposed`.
        while !tex5.decrement_reference_count() {}
        cache.remove_texture_from_cache(&tex5);
        tex12.dispose_for_shutdown();
        cache.remove_texture_from_cache(&tex12);
        assert!(
            pool.invalidator.has_pending_disposed(),
            "disposing pooled textures must queue slot IDs into TexturePoolInvalidator"
        );

        let patched = pool.scan_populated_direct_ref_presynced(
            32,
            mask_2d,
            ctx.guest_tex_pool_barrier_gen(),
            mm.remap_generation(),
            &mm,
            &mut cache,
        );
        assert_eq!(patched.len(), 2);
        assert!(pool.modified_sequence_number() > seq_before_unrelated);

        let mut delta_slots = Vec::new();
        assert!(pool.direct_delta_since(seq_before_unrelated, &mut delta_slots));
        delta_slots.sort_unstable();
        assert_eq!(
            delta_slots,
            [5, 12],
            "O(disposed) patch must report ONLY the exact disposed slots"
        );
        assert!(Arc::ptr_eq(&tex2, pool.direct_texture(2).expect("slot 2")));
        assert!(Arc::ptr_eq(&tex8, pool.direct_texture(8).expect("slot 8")));
        assert!(pool.direct_texture(5).is_none());
        assert!(pool.direct_texture(12).is_none());
        let reborn5 = pool
            .get_synced(5, &mm, &mut cache)
            .expect("slot 5 on demand");
        let reborn12 = pool
            .get_synced(12, &mm, &mut cache)
            .expect("slot 12 on demand");
        assert!(!Arc::ptr_eq(&tex5, &reborn5));
        assert!(!Arc::ptr_eq(&tex12, &reborn12));
    }

    #[test]
    fn volatile_shadows_32b_descriptor_diff_full_and_partial_range() {
        use crate::gpu_context::tests::make_test_gpu_context;
        use crate::image::texture_cache::TextureCache;
        use crate::memory::physical_memory::tests::make_test_physical_memory;
        use crate::memory::{MemoryManager, PteKind};
        use std::sync::Arc;

        // 1) Direct full-page 32B descriptor diff parity (`diff_volatile_page_bytes_scalar`).
        let mut page_bytes = [0u8; 4096];
        for (i, byte) in page_bytes.iter_mut().enumerate() {
            *byte = (i.wrapping_mul(37) ^ (i >> 3)) as u8;
        }
        let mut shadow = [0u64; 512];
        for (dst, src) in shadow.chunks_exact_mut(4).zip(page_bytes.chunks_exact(32)) {
            let w = super::descriptor_words_from_bytes(src);
            dst.copy_from_slice(&w);
        }
        let mut changed_slots = [0u8; 128];
        assert_eq!(
            super::diff_volatile_page_bytes_scalar(&page_bytes, &mut shadow, &mut changed_slots),
            0,
            "unchanged 4 KiB descriptor page must report 0 changed slots"
        );

        page_bytes[0] ^= 0x01;
        page_bytes[17 * 32 + 19] ^= 0x80;
        page_bytes[127 * 32 + 31] ^= 0xFF;
        let n =
            super::diff_volatile_page_bytes_scalar(&page_bytes, &mut shadow, &mut changed_slots);
        assert_eq!(n, 3);
        assert_eq!(&changed_slots[..n], &[0, 17, 127]);
        assert_eq!(
            super::diff_volatile_page_bytes_scalar(&page_bytes, &mut shadow, &mut changed_slots),
            0,
            "shadow updated in place must report 0 changes on subsequent diff"
        );

        // 2) Partial descriptor-aligned range diff on a shadowed volatile page in
        //    `invalidate_range_impl` skips unchanged 32B slots and preserves `volatile_shadows`.
        const POOL: u64 = 0x1000;
        const VA_BASE: u64 = 0x2000_0000;
        let ctx = Arc::new(make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x8_0000));
        let mm = MemoryManager::new(Box::new(Arc::clone(&pm)));
        mm.map(0x1_0000, VA_BASE, 0x4_0000, PteKind::Pitch);

        let desc_2d = |va: u64| TextureDescriptor {
            word0: 0x08 | (2 << 7) | (2 << 10) | (2 << 13) | (2 << 16),
            word1: va as u32,
            word2: ((va >> 32) as u32) | (3 << 21),
            word4: 7 | (1 << 23),
            word5: 7,
            ..make_descriptor()
        };
        let encode =
            |d: TextureDescriptor| super::descriptor_words(&d).map(u64::to_le_bytes).concat();

        let mut pool = super::TexturePool::new(Arc::clone(&ctx), Arc::clone(&pm), POOL, 255);
        let mut cache = TextureCache::new(Arc::clone(&ctx), Arc::clone(&pm));
        for step in 0..(u64::from(super::TEXTURE_POOL_VOLATILE_THRESHOLD) + 4) {
            pm.write(POOL + 9 * 0x20, &encode(desc_2d(VA_BASE + step * 0x1000)));
            ctx.advance_sequence();
            let _ = pool.check_modified(&mut cache);
            if pool.is_volatile_page_bit_set(0) {
                break;
            }
        }
        assert!(pool.volatile_shadows.has_page(0));

        pm.write_untracked(POOL + 2 * 0x20, &encode(desc_2d(VA_BASE + 0x1_0000)));
        pm.write_untracked(POOL + 3 * 0x20, &encode(desc_2d(VA_BASE + 0x1_4000)));
        ctx.bump_guest_pool_barrier_gen();
        let _ = pool.sync_volatile_for_direct(
            ctx.guest_tex_pool_barrier_gen(),
            128,
            ctx.frame_number(),
            &mut cache,
        );
        let tex2 = pool.get(2, &mm, &mut cache).expect("slot 2");
        let _tex3 = pool.get(3, &mm, &mut cache).expect("slot 3");

        // Mutate ONLY slot 3 while passing a 2-slot partial range covering slots 2..4.
        pm.write_untracked(POOL + 3 * 0x20, &encode(desc_2d(VA_BASE + 0x1_8000)));
        let mut removed = Vec::new();
        let dirty_any = std::cell::Cell::new(false);
        let changed_slot_bloom = std::cell::Cell::new(0u64);
        let changed = super::TexturePool::invalidate_range_impl(
            &mut pool.pool,
            &mut pool.invalid_map,
            &mut pool.direct_suppressed_map,
            &mut pool.direct_deferred_map,
            &mut pool.page_hashes,
            &mut pool.full_page_hashes,
            &mut pool.volatile_shadows,
            &mut pool.backing_pages,
            &mut pool.sync_chunk_buf,
            0,
            POOL + 2 * 0x20,
            2 * 0x20,
            &mut removed,
            &mut pool.direct_dirty_bitmap,
            &mut pool.direct_dirty_summary,
            &dirty_any,
            false,
            &changed_slot_bloom,
            None,
            None,
        );
        assert!(changed);
        assert_eq!(changed_slot_bloom.get(), 1u64 << 3);
        assert!(
            pool.volatile_shadows.has_page(0),
            "partial-range 32B shadow diff must preserve volatile_shadows page"
        );
        assert!(
            pool.get_cached_texture(2)
                .is_some_and(|t| Arc::ptr_eq(t, &tex2)),
            "unchanged 32B slot 2 must be skipped in O(1) without eviction"
        );
        assert!(pool.get_cached_texture(3).is_none());
        assert_eq!(removed.len(), 1);
        assert_eq!(removed[0].0, 3);
    }

    #[test]
    fn wave_21_64_zero_slot_direct_scan_and_combined_page_hash() {
        use crate::gpu_context::tests::make_test_gpu_context;
        use crate::image::texture_cache::TextureCache;
        use crate::memory::physical_memory::tests::make_test_physical_memory;
        use crate::memory::{MemoryManager, PteKind};
        use std::sync::Arc;

        // 1) `bytes_all_zero` covers aligned 32B chunks and tail remainders.
        let mut buf = [0u8; 71];
        assert!(super::bytes_all_zero(&buf));
        buf[0] = 1;
        assert!(!super::bytes_all_zero(&buf));
        buf[0] = 0;
        buf[63] = 0x80;
        assert!(!super::bytes_all_zero(&buf));
        buf[63] = 0;
        buf[70] = 0x01;
        assert!(!super::bytes_all_zero(&buf));

        // 2) `scan_populated_direct_ref` batch-marks whole-zero 64-slot words
        //    and single zero slots in `invalid_map`, still invalidates live
        //    slots transitioning non-zero -> zero, and clears invalid bits when
        //    a valid descriptor is later written into a previously zero word.
        const POOL: u64 = 0x1000;
        const VA_BASE: u64 = 0x2000_0000;
        let ctx = Arc::new(make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x8_0000));
        let mm = MemoryManager::new(Box::new(Arc::clone(&pm)));
        mm.map(0x1_0000, VA_BASE, 0x4_0000, PteKind::Pitch);

        let desc_2d = |va: u64| TextureDescriptor {
            word0: 0x08 | (2 << 7) | (2 << 10) | (2 << 13) | (2 << 16),
            word1: va as u32,
            word2: ((va >> 32) as u32) | (3 << 21),
            word4: 7 | (1 << 23),
            word5: 7,
            ..make_descriptor()
        };
        let write_slot = |slot: u64, d: TextureDescriptor| {
            let words = super::descriptor_words(&d);
            pm.write(POOL + slot * 0x20, &words.map(u64::to_le_bytes).concat());
            ctx.advance_sequence();
        };

        let mut pool = super::TexturePool::new(Arc::clone(&ctx), Arc::clone(&pm), POOL, 255);
        let mut cache = TextureCache::new(Arc::clone(&ctx), Arc::clone(&pm));
        let mask_2d = super::direct_wanted_mask_for_array(Target::Texture2D);

        write_slot(70, desc_2d(VA_BASE));
        let populated = pool.scan_populated_direct_ref(256, mask_2d, &mm, &mut cache);
        assert_eq!(populated.iter().map(|(s, _)| *s).collect::<Vec<_>>(), [70]);
        assert_eq!(
            pool.invalid_map[0],
            u64::MAX,
            "all-zero 64-slot word 0 must be batch-marked invalid"
        );
        assert_eq!(
            pool.invalid_map[1],
            !(1u64 << (70 - 64)),
            "word 1 must mark all 63 zero slots invalid while leaving populated slot 70 valid"
        );
        assert_eq!(pool.invalid_map[2], u64::MAX);
        assert_eq!(pool.invalid_map[3], u64::MAX);

        // Non-volatile full-page invalidation combines the 8 subpage hashes into
        // `full_page_hashes[0]` without double-hashing the 4 KiB page.
        assert_ne!(pool.full_page_hashes[0], 0);
        let sub_arr: [u64; 8] = pool.page_hashes[0..8]
            .try_into()
            .expect("8 subpages for page 0");
        assert_eq!(
            pool.full_page_hashes[0],
            super::combine_subpage_hashes(&sub_arr),
            "full_page_hashes[0] must equal combine_subpage_hashes(&page_hashes[0..8])"
        );

        // Transitioning a live slot from non-zero -> zero must drop the cached
        // texture and mark the cleared slot invalid on rescan.
        write_slot(70, TextureDescriptor::default());
        let _ = pool.check_modified(&mut cache);
        assert!(
            pool.get_cached_texture(70).is_none(),
            "live slot overwritten with all zeros must be invalidated"
        );
        assert!(
            pool.scan_populated_direct_ref(256, mask_2d, &mm, &mut cache)
                .is_empty()
        );
        assert!(pool.is_invalid_slot(70));

        // Writing a new valid descriptor into a previously batch-invalidated
        // zero word must clear its invalid bit and resolve cleanly.
        write_slot(5, desc_2d(VA_BASE + 0x4000));
        let _ = pool.check_modified(&mut cache);
        assert!(!pool.is_invalid_slot(5));
        let after = pool.scan_populated_direct_ref(256, mask_2d, &mm, &mut cache);
        assert_eq!(after.iter().map(|(s, _)| *s).collect::<Vec<_>>(), [5]);
    }

    #[test]
    fn wave_21_65_slot_bucket_bloom_ring_selective_bulk_and_overflow() {
        use crate::gpu_context::tests::make_test_gpu_context;
        use crate::image::texture_cache::TextureCache;
        use crate::memory::physical_memory::tests::make_test_physical_memory;
        use crate::memory::{MemoryManager, PteKind};
        use std::sync::Arc;

        const POOL: u64 = 0x1000;
        const VA_BASE: u64 = 0x2000_0000;
        let ctx = Arc::new(make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x8_0000));
        let mm = MemoryManager::new(Box::new(Arc::clone(&pm)));
        mm.map(0x1_0000, VA_BASE, 0x4_0000, PteKind::Pitch);

        let desc_2d = |va: u64| TextureDescriptor {
            word0: 0x08 | (2 << 7) | (2 << 10) | (2 << 13) | (2 << 16),
            word1: va as u32,
            word2: ((va >> 32) as u32) | (3 << 21),
            word4: 7 | (1 << 23),
            word5: 7,
            ..make_descriptor()
        };
        let write_slot = |slot: u64, d: TextureDescriptor| {
            let words = super::descriptor_words(&d);
            pm.write(POOL + slot * 0x20, &words.map(u64::to_le_bytes).concat());
            ctx.advance_sequence();
        };

        let mut pool = super::TexturePool::new(Arc::clone(&ctx), Arc::clone(&pm), POOL, 255);
        let mut cache = TextureCache::new(Arc::clone(&ctx), Arc::clone(&pm));

        let seq0 = pool.modified_sequence_number();
        assert_eq!(pool.slot_bucket_bloom_since(seq0, seq0), Some(0));
        assert_eq!(pool.slot_bucket_bloom_since(i32::MIN, seq0), None);

        // Populate slots 5 (bucket 5) and 70 (bucket 6), then mutate them one at a time.
        write_slot(5, desc_2d(VA_BASE));
        let seq1 = pool.check_modified(&mut cache);
        assert!(seq1 > seq0);
        let _ = pool.get(5, &mm, &mut cache).expect("slot 5");
        assert_eq!(pool.slot_bucket_bloom_since(seq0, seq1), Some(1u64 << 5));
        assert_eq!(pool.slot_bucket_bloom_since(seq1, seq1), Some(0));

        write_slot(70, desc_2d(VA_BASE + 0x4000));
        let seq2 = pool.check_modified(&mut cache);
        assert!(seq2 > seq1);
        let _ = pool.get(70, &mm, &mut cache).expect("slot 70");
        assert_eq!(
            pool.slot_bucket_bloom_since(seq1, seq2),
            Some(1u64 << (70 % 64))
        );
        assert_eq!(
            pool.slot_bucket_bloom_since(seq0, seq2),
            Some((1u64 << 5) | (1u64 << (70 % 64)))
        );

        // Bulk invalidation must push `u64::MAX` into the ring so no stale slot slips through.
        pool.pool.bump_modified_sequence();
        let seq_bulk = pool.modified_sequence_number();
        pool.slot_bloom.push_bulk(seq_bulk);
        assert_eq!(pool.slot_bucket_bloom_since(seq2, seq_bulk), Some(u64::MAX));
        assert_eq!(pool.slot_bucket_bloom_since(seq0, seq_bulk), Some(u64::MAX));
        assert_eq!(pool.slot_bucket_bloom_since(seq_bulk, seq_bulk), Some(0));

        // 64-entry ring retains the latest 64 advances and returns `None` on overflow.
        let mut seqs = Vec::with_capacity(super::SLOT_BLOOM_RING_LEN + 2);
        seqs.push(seq_bulk);
        for i in 0..=super::SLOT_BLOOM_RING_LEN {
            let slot = (i & 63) as u64;
            pool.pool.bump_modified_sequence();
            let s = pool.modified_sequence_number();
            pool.slot_bloom.push(s, 1u64 << slot);
            seqs.push(s);
        }
        let newest = *seqs.last().expect("newest seq");
        assert_eq!(
            pool.slot_bucket_bloom_since(seq_bulk, newest),
            None,
            "evicted old_seq beyond 64-entry ring must return None"
        );
        // `seqs[1]` is the exact sequence evicted on push #65; all 64 advances
        // after `seqs[1]` remain in the ring.
        assert_eq!(
            pool.slot_bucket_bloom_since(seqs[1], newest),
            Some(u64::MAX),
            "64 most recent advances covering buckets 0..64 must union cleanly"
        );
        // Single latest advance isolates only bucket 0 (`64 & 63 == 0`).
        assert_eq!(
            pool.slot_bucket_bloom_since(seqs[super::SLOT_BLOOM_RING_LEN], newest),
            Some(1u64 << (super::SLOT_BLOOM_RING_LEN & 63))
        );
    }

    #[test]
    fn drop_invalidated_slots_bumps_sequence_and_bloom_for_previously_invalid_empty_slot() {
        use crate::gpu_context::tests::make_test_gpu_context;
        use crate::image::texture_cache::TextureCache;
        use crate::memory::physical_memory::tests::make_test_physical_memory;
        use crate::memory::{MemoryManager, PteKind};
        use std::sync::Arc;

        const POOL: u64 = 0x1000;
        const VA_BASE: u64 = 0x2000_0000;
        let ctx = Arc::new(make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x8_0000));
        let mm = MemoryManager::new(Box::new(Arc::clone(&pm)));
        mm.map(0x1_0000, VA_BASE, 0x4_0000, PteKind::Pitch);

        let mut pool = super::TexturePool::new(Arc::clone(&ctx), Arc::clone(&pm), POOL, 255);
        let mut cache = TextureCache::new(Arc::clone(&ctx), Arc::clone(&pm));

        // Mark all empty slots invalid via direct scan.
        ctx.advance_sequence();
        assert!(pool.scan_populated_direct(256, &mm, &mut cache).is_empty());
        assert!(pool.is_invalid_slot(19));

        let seq_before = pool.modified_sequence_number();
        // Queue invalidation for empty previously-invalid slot 19 without any live texture in it.
        pool.invalidator.push(19);
        let disposed = pool.drop_invalidated_slots();
        assert!(disposed.is_empty());
        assert!(!pool.is_invalid_slot(19));

        let seq_after = pool.modified_sequence_number();
        assert!(
            seq_after > seq_before,
            "clearing a previously-invalid empty slot must bump modified_sequence_number"
        );
        assert_eq!(
            pool.slot_bucket_bloom_since(seq_before, seq_after),
            Some(1u64 << (0x13 & 0x3f)),
            "clearing a previously-invalid empty slot must push its bucket bit into slot_bloom"
        );
    }

    #[test]
    fn host_swap_invalidator_updates_direct_deltas_without_dropping_slot_or_bumping_oob_gen() {
        use crate::gpu_context::tests::MockRenderer;
        use crate::image::texture::{TexturePoolInvalidator, direct_bindless_oob_dispose_gen};
        use crate::image::texture_cache::TextureCache;
        use crate::memory::physical_memory::tests::make_test_physical_memory;
        use crate::memory::{MemoryManager, PteKind};
        use std::sync::Arc;

        // 1. Direct invalidator fast-path + drain check.
        let inv = TexturePoolInvalidator::default();
        let mut drained = vec![99];
        assert!(!inv.has_pending_host_swaps());
        inv.drain_host_swaps(&mut drained);
        assert_eq!(drained, Vec::<i32>::new());
        inv.push_host_swap(3);
        inv.push_host_swap(7);
        assert!(inv.has_pending_host_swaps());
        inv.drain_host_swaps(&mut drained);
        assert_eq!(drained, vec![3, 7]);
        assert!(!inv.has_pending_host_swaps());

        // 2. End-to-end pool integration with a system-memory-capable renderer.
        struct PoolSysramRenderer {
            inner: MockRenderer,
        }
        impl ryujinx_graphics_gal::BackendRenderer for PoolSysramRenderer {
            type Pipeline = <MockRenderer as ryujinx_graphics_gal::BackendRenderer>::Pipeline;
            type Window = <MockRenderer as ryujinx_graphics_gal::BackendRenderer>::Window;
            type Texture = <MockRenderer as ryujinx_graphics_gal::BackendRenderer>::Texture;
            type Program = <MockRenderer as ryujinx_graphics_gal::BackendRenderer>::Program;
            type Sampler = <MockRenderer as ryujinx_graphics_gal::BackendRenderer>::Sampler;
            type CounterEvent =
                <MockRenderer as ryujinx_graphics_gal::BackendRenderer>::CounterEvent;
            type ImageArray = <MockRenderer as ryujinx_graphics_gal::BackendRenderer>::ImageArray;
            type TextureArray =
                <MockRenderer as ryujinx_graphics_gal::BackendRenderer>::TextureArray;
            type InterruptAction =
                <MockRenderer as ryujinx_graphics_gal::BackendRenderer>::InterruptAction;

            fn prefer_threading(&self) -> bool {
                self.inner.prefer_threading()
            }
            fn pipeline(&self) -> &Self::Pipeline {
                self.inner.pipeline()
            }
            fn window(&self) -> &Self::Window {
                self.inner.window()
            }
            fn program_count(&self) -> u32 {
                self.inner.program_count()
            }
            fn initialize(&mut self, log_level: ryujinx_graphics_gal::GraphicsDebugLevel) {
                self.inner.initialize(log_level);
            }
            fn background_context_action(
                &self,
                action: Box<dyn FnOnce() + Send>,
                always_background: bool,
            ) {
                self.inner
                    .background_context_action(action, always_background);
            }
            fn create_buffer(
                &self,
                size: i32,
                access: ryujinx_graphics_gal::BufferAccess,
            ) -> ryujinx_graphics_gal::BufferHandle {
                self.inner.create_buffer(size, access)
            }
            fn create_buffer_from_host(
                &self,
                pointer: *const u8,
                size: i32,
            ) -> ryujinx_graphics_gal::BufferHandle {
                self.inner.create_buffer_from_host(pointer, size)
            }
            fn create_buffer_sparse(
                &self,
                storage_buffers: &[ryujinx_graphics_gal::BufferRange],
            ) -> ryujinx_graphics_gal::BufferHandle {
                self.inner.create_buffer_sparse(storage_buffers)
            }
            fn create_image_array(&self, size: i32, is_buffer: bool) -> Self::ImageArray {
                self.inner.create_image_array(size, is_buffer)
            }
            fn create_program(
                &self,
                shaders: &[ryujinx_graphics_gal::ShaderSource],
                info: ryujinx_graphics_gal::ShaderInfo,
            ) -> Self::Program {
                self.inner.create_program(shaders, info)
            }
            fn create_sampler(
                &self,
                info: ryujinx_graphics_gal::SamplerCreateInfo,
            ) -> Self::Sampler {
                self.inner.create_sampler(info)
            }
            fn create_texture(
                &self,
                info: ryujinx_graphics_gal::TextureCreateInfo,
            ) -> Self::Texture {
                self.inner.create_texture(info)
            }
            fn create_texture_with_caps(
                &self,
                info: ryujinx_graphics_gal::TextureCreateInfo,
                is_sampled: bool,
                caps: ryujinx_graphics_gal::TextureHostCaps,
            ) -> Self::Texture {
                self.inner.create_texture_with_caps(info, is_sampled, caps)
            }
            fn create_texture_array(&self, size: i32, is_buffer: bool) -> Self::TextureArray {
                self.inner.create_texture_array(size, is_buffer)
            }
            fn prepare_host_mapping(&self, address: usize, size: u64) -> bool {
                self.inner.prepare_host_mapping(address, size)
            }
            fn create_sync(&self, id: u64, strict: bool) {
                self.inner.create_sync(id, strict);
            }
            fn delete_buffer(&self, buffer: ryujinx_graphics_gal::BufferHandle) {
                self.inner.delete_buffer(buffer);
            }
            fn get_buffer_data(
                &self,
                buffer: ryujinx_graphics_gal::BufferHandle,
                offset: i32,
                size: i32,
            ) -> Vec<u8> {
                self.inner.get_buffer_data(buffer, offset, size)
            }
            fn get_capabilities(&self) -> ryujinx_graphics_gal::Capabilities {
                ryujinx_graphics_gal::Capabilities {
                    supports_system_memory_textures: true,
                    ..self.inner.get_capabilities()
                }
            }
            fn get_current_sync(&self) -> u64 {
                self.inner.get_current_sync()
            }
            fn get_hardware_info(&self) -> ryujinx_graphics_gal::HardwareInfo {
                self.inner.get_hardware_info()
            }
            fn load_program_binary(
                &self,
                program_binary: &[u8],
                has_fragment_shader: bool,
                info: ryujinx_graphics_gal::ShaderInfo,
            ) -> Self::Program {
                self.inner
                    .load_program_binary(program_binary, has_fragment_shader, info)
            }
            fn set_buffer_data(
                &self,
                buffer: ryujinx_graphics_gal::BufferHandle,
                offset: i32,
                data: &[u8],
            ) {
                self.inner.set_buffer_data(buffer, offset, data);
            }
            fn update_counters(&self) {
                self.inner.update_counters();
            }
            fn pre_frame(&self) {
                self.inner.pre_frame();
            }
            fn report_counter(
                &self,
                counter_type: ryujinx_graphics_gal::CounterType,
                divisor: f32,
                host_reserved: bool,
            ) -> Self::CounterEvent {
                self.inner
                    .report_counter(counter_type, divisor, host_reserved)
            }
            fn reset_counter(&self, counter_type: ryujinx_graphics_gal::CounterType) {
                self.inner.reset_counter(counter_type);
            }
            fn wait_sync(&self, id: u64) {
                self.inner.wait_sync(id);
            }
            fn set_interrupt_action(&self, action: Box<Self::InterruptAction>) {
                self.inner.set_interrupt_action(action);
            }
            fn screenshot(&self) -> Option<ryujinx_graphics_gal::ScreenCaptureImageInfo> {
                self.inner.screenshot()
            }
        }

        const POOL_ADDR: u64 = 0x1000;
        const VA_BASE: u64 = 0x2000_0000;
        let ctx = Arc::new(crate::gpu_context::GpuContext::new(
            PoolSysramRenderer {
                inner: MockRenderer::new(),
            },
            crate::graphics_config::GraphicsConfig::default(),
            ryujinx_common::configuration::DirtyHacks::default(),
        ));
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x8_0000));
        let mm = MemoryManager::new(Box::new(Arc::clone(&pm)));
        mm.map(0x1_0000, VA_BASE, 0x4_0000, PteKind::Pitch);

        let write_desc = |slot: usize, va: u64| {
            let words: [u32; 8] = [
                0x08 | (2 << 7) | (2 << 10) | (2 << 13) | (2 << 16),
                va as u32,
                ((va >> 32) as u32) & 0xFFFF,
                0,
                63 | (1 << 23),
                63,
                0,
                0,
            ];
            let mut bytes = [0u8; 32];
            for (i, w) in words.iter().enumerate() {
                bytes[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
            }
            pm.write(POOL_ADDR + (slot as u64) * 0x20, &bytes);
        };
        write_desc(3, VA_BASE);
        write_desc(7, VA_BASE + 0x1_0000);

        let mut pool = super::TexturePool::new(Arc::clone(&ctx), Arc::clone(&pm), POOL_ADDR, 31);
        let mut cache = TextureCache::new(Arc::clone(&ctx), Arc::clone(&pm));

        ctx.advance_frame();
        ctx.advance_sequence();
        let populated = pool.scan_populated_direct_ref(32, u16::MAX, &mm, &mut cache);
        assert_eq!(populated.len(), 2);
        let tex3 = Arc::clone(pool.direct_texture(3).expect("slot 3 populated"));
        let tex7 = Arc::clone(pool.direct_texture(7).expect("slot 7 populated"));
        let seq0 = pool.modified_sequence_number();
        let last_frame_before = tex3.last_used_frame();

        // Advance frame so any accidental `touch_used_frame` would be observable.
        for _ in 0..10 {
            ctx.advance_frame();
        }
        let oob_before = direct_bindless_oob_dispose_gen();

        // Demoting slot 3's live texture replaces its host image in-place and queues
        // a host swap on the live pool without bumping `DIRECT_BINDLESS_OOB_DISPOSE_GEN`.
        assert!(tex3.demote_to_system_memory(false, false) > 0);
        assert!(tex3.is_in_system_memory());
        assert_eq!(
            direct_bindless_oob_dispose_gen(),
            oob_before,
            "host swap with live pool owners must NOT bump DIRECT_BINDLESS_OOB_DISPOSE_GEN"
        );
        assert!(pool.has_pending_invalidations_or_remaps());

        // `check_modified` drains `pending_host_swaps`, updates `direct_deltas`, and
        // bumps `modified_sequence_number` without dropping slot 3, dirtying
        // `direct_dirty_bitmap`, or touching `last_used_frame`.
        let seq1 = pool.check_modified(&mut cache);
        assert!(seq1 > seq0);
        assert!(!pool.has_pending_invalidations_or_remaps());
        assert!(!pool.direct_dirty_any);
        assert!(Arc::ptr_eq(
            pool.get_cached_texture(3)
                .expect("slot 3 must stay installed"),
            &tex3
        ));
        assert_eq!(
            tex3.last_used_frame(),
            last_frame_before,
            "host swap delta must not call touch_used_frame on demoted textures"
        );
        let mut delta_slots = Vec::new();
        assert!(pool.direct_delta_since(seq0, &mut delta_slots));
        assert_eq!(delta_slots, vec![3]);
        assert_eq!(pool.slot_bucket_bloom_since(seq0, seq1), Some(1u64 << 3));

        // Subsequent presynced scan hits O(1) fast path and keeps `direct_texture(3)` live.
        let _ = pool.scan_populated_direct_ref_presynced(
            32,
            u16::MAX,
            ctx.guest_tex_pool_barrier_gen(),
            mm.remap_generation(),
            &mm,
            &mut cache,
        );
        assert!(pool.direct_delta_since(seq0, &mut delta_slots));
        assert_eq!(delta_slots, vec![3]);
        assert!(Arc::ptr_eq(pool.direct_texture(3).unwrap(), &tex3));

        // `remove_from_pools` with a live pool owner also avoids bumping OOB gen
        // because the live pool receives `inv.push(7)`.
        let oob_before_rm = direct_bindless_oob_dispose_gen();
        tex7.remove_from_pools();
        assert_eq!(
            direct_bindless_oob_dispose_gen(),
            oob_before_rm,
            "remove_from_pools with live pool owners must NOT bump DIRECT_BINDLESS_OOB_DISPOSE_GEN"
        );
        assert!(pool.has_pending_invalidations_or_remaps());
        let seq2 = pool.check_modified(&mut cache);
        assert!(seq2 > seq1);
        assert!(pool.get_cached_texture(7).is_none());

        // When no live pool owner exists (after pool drop while texture stays alive),
        // host swap DOES fall back to bumping `DIRECT_BINDLESS_OOB_DISPOSE_GEN`.
        tex3.increment_reference_count();
        pool.dispose();
        drop(pool);
        tex3.mark_direct_bindless();
        let oob_before_orphan = direct_bindless_oob_dispose_gen();
        assert!(tex3.ensure_vram_resident(false));
        assert!(
            direct_bindless_oob_dispose_gen() > oob_before_orphan,
            "host swap without live pool owners must bump DIRECT_BINDLESS_OOB_DISPOSE_GEN"
        );
    }

    #[test]
    fn finalize_sync_changes_preserves_idle_age_and_placeholder_swap_keeps_slot_live() {
        use crate::gpu_context::tests::make_test_gpu_context;
        use crate::image::texture::direct_bindless_oob_dispose_gen;
        use crate::image::texture_cache::TextureCache;
        use crate::memory::physical_memory::tests::make_test_physical_memory;
        use crate::memory::{MemoryManager, PteKind};
        use std::sync::Arc;

        const POOL_ADDR: u64 = 0x1000;
        const VA_BASE: u64 = 0x3000_0000;
        let ctx = Arc::new(make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x10_0000));
        let mm = MemoryManager::new(Box::new(Arc::clone(&pm)));
        mm.map(0x1_0000, VA_BASE, 0x8_0000, PteKind::Pitch);

        let write_desc = |slot: usize, va: u64| {
            let words: [u32; 8] = [
                0x08 | (2 << 7) | (2 << 10) | (2 << 13) | (2 << 16),
                va as u32,
                ((va >> 32) as u32) & 0xFFFF,
                0,
                63 | (1 << 23),
                63,
                0,
                0,
            ];
            let mut bytes = [0u8; 32];
            for (i, w) in words.iter().enumerate() {
                bytes[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
            }
            pm.write(POOL_ADDR + (slot as u64) * 0x20, &bytes);
        };
        write_desc(2, VA_BASE);
        write_desc(5, VA_BASE + 0x1_0000);

        let mut pool = super::TexturePool::new(Arc::clone(&ctx), Arc::clone(&pm), POOL_ADDR, 31);
        let mut cache = TextureCache::new(Arc::clone(&ctx), Arc::clone(&pm));

        ctx.advance_frame(); // frame 1
        ctx.advance_sequence();
        let populated = pool.scan_populated_direct_ref(32, u16::MAX, &mm, &mut cache);
        assert_eq!(populated.len(), 2);
        let tex2 = Arc::clone(pool.direct_texture(2).expect("slot 2 populated"));
        let tex5 = Arc::clone(pool.direct_texture(5).expect("slot 5 populated"));
        assert_eq!(tex2.last_used_frame(), 1);
        assert_eq!(tex5.last_used_frame(), 1);

        // Advance 500 frames so both textures are genuinely cold (`age == 500`).
        for _ in 0..500 {
            ctx.advance_frame();
        }
        assert_eq!(ctx.frame_number(), 501);

        // 1. Overwriting slot 2's TIC descriptor triggers `finalize_sync_changes` ->
        //    `lift_batch_preserving_age`: `tex2` enters `AutoDeleteCache` while
        //    PRESERVING `last_used_frame == 1` (NOT reset to 501!).
        write_desc(2, VA_BASE + 0x2_0000);
        ctx.advance_sequence();
        let _seq_after_overwrite = pool.check_modified(&mut cache);
        assert!(
            tex2.cache_node().is_some(),
            "overwritten TIC texture is lifted into AutoDeleteCache"
        );
        assert_eq!(
            tex2.last_used_frame(),
            1,
            "TIC-slot overwrite must preserve idle age (1) instead of stamping cur_frame (501)"
        );

        // Settle the overwritten slot 2 into `direct_populated` before testing
        // slot 5's O(swapped) host-swap delta path.
        let _ = pool.scan_populated_direct_ref(32, u16::MAX, &mm, &mut cache);
        let seq_settled = pool.modified_sequence_number();

        // 2. Placeholder-evicting live direct-bindless slot 5 swaps host texture in-place
        //    via `direct_deltas` with 0 OOB gen bump, preserves `last_used_frame == 1`,
        //    and explicit `pool.get_synced(5, ...)` restores full-res VRAM on demand.
        let oob_before = direct_bindless_oob_dispose_gen();
        assert!(tex5.evict_to_placeholder(true) > 0);
        assert!(tex5.is_evicted_placeholder());
        assert_eq!(direct_bindless_oob_dispose_gen(), oob_before);
        let seq_after_ph = pool.check_modified(&mut cache);
        assert!(seq_after_ph > seq_settled);
        assert_eq!(tex5.last_used_frame(), 1);
        let mut deltas = Vec::new();
        assert!(pool.direct_delta_since(seq_settled, &mut deltas));
        assert_eq!(deltas, vec![5]);

        let fetched = pool
            .get_synced(5, &mm, &mut cache)
            .expect("explicit non-direct sampler lookup of slot 5");
        assert!(Arc::ptr_eq(&fetched, &tex5));
        assert!(
            !tex5.is_evicted_placeholder(),
            "explicit TexturePool::get_synced must restore placeholder-evicted texture to full-res VRAM"
        );
    }

    #[test]
    fn unmapped_sparse_slots_l0_stamp_skips_unrelated_remaps_and_drains_on_own_l0_remap() {
        use crate::gpu_context::tests::make_test_gpu_context;
        use crate::image::texture_cache::TextureCache;
        use crate::memory::physical_memory::tests::make_test_physical_memory;
        use crate::memory::{MemoryManager, PteKind};
        use std::sync::Arc;

        const POOL: u64 = 0x1000;
        // Distinct 64 MiB L0 slots: L0=4 (0x1000_0000), L0=8 (0x2000_0000), L0=20 (0x5000_0000).
        const VA_L0_4: u64 = 4u64 << 26;
        const VA_L0_8: u64 = 8u64 << 26;
        const VA_UNRELATED_L0_20: u64 = 20u64 << 26;

        let ctx = Arc::new(make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x10_0000));
        let mm = MemoryManager::new(Box::new(Arc::clone(&pm)));

        let desc_2d = |va: u64| TextureDescriptor {
            word0: 0x08 | (2 << 7) | (2 << 10) | (2 << 13) | (2 << 16),
            word1: va as u32,
            word2: ((va >> 32) as u32) | (3 << 21),
            word4: 7 | (1 << 23),
            word5: 7,
            ..make_descriptor()
        };
        let write_slot = |slot: u64, d: TextureDescriptor| {
            let words = super::descriptor_words(&d);
            pm.write(POOL + slot * 0x20, &words.map(u64::to_le_bytes).concat());
            ctx.advance_sequence();
        };

        write_slot(2, desc_2d(VA_L0_4));
        write_slot(5, desc_2d(VA_L0_8));

        let mut pool = super::TexturePool::new(Arc::clone(&ctx), Arc::clone(&pm), POOL, 31);
        let mut cache = TextureCache::new(Arc::clone(&ctx), Arc::clone(&pm));
        let mask_2d = super::direct_wanted_mask_for_array(Target::Texture2D);

        // Both slots point to unmapped VAs -> marked invalid and tracked with L0 stamps.
        assert!(
            pool.scan_populated_direct_ref(32, mask_2d, &mm, &mut cache)
                .is_empty()
        );
        assert!(pool.is_invalid_slot(2));
        assert!(pool.is_invalid_slot(5));
        assert_eq!(pool.unmapped_sparse_slots.len(), 2);

        let seq_before = pool.modified_sequence_number();
        // Remapping an unrelated L0 slot (L0=20) bumps `remap_generation()` but
        // must SKIP both unmapped slots without clearing `invalid_map`, dirtying
        // `direct_dirty_bitmap`, or bumping `modified_sequence_number`.
        mm.map(0x2_0000, VA_UNRELATED_L0_20, 0x1_0000, PteKind::Pitch);
        assert!(
            !pool.sync_remaps(&mm, &mut cache),
            "unrelated L0 remap must not invalidate unmapped sparse slots"
        );
        assert_eq!(pool.modified_sequence_number(), seq_before);
        assert!(pool.is_invalid_slot(2));
        assert!(pool.is_invalid_slot(5));
        assert_eq!(pool.unmapped_sparse_slots.len(), 2);
        assert!(!pool.direct_dirty_any);

        // Remapping ONLY L0=4 drains slot 2 while keeping slot 5 skipped & invalid.
        mm.map(0x4_0000, VA_L0_4, 0x1_0000, PteKind::Pitch);
        assert!(
            pool.sync_remaps(&mm, &mut cache),
            "remapping slot 2's own L0 must clear slot 2"
        );
        assert!(pool.modified_sequence_number() > seq_before);
        assert!(!pool.is_invalid_slot(2));
        assert!(pool.is_invalid_slot(5));
        assert_eq!(pool.unmapped_sparse_slots.len(), 1);
        assert_eq!(pool.unmapped_sparse_slots[0].0, 5);
        assert_eq!(pool.direct_dirty_slots_vec(), [2]);

        let populated = pool.scan_populated_direct_ref(32, mask_2d, &mm, &mut cache);
        assert_eq!(populated.iter().map(|(s, _)| *s).collect::<Vec<_>>(), [2]);

        // Also verify MultiL0 (> 128 MiB) stamp skips unrelated L0 remaps and detects
        // changes in interior L0 slots (e.g. L0=11 inside [10..=13]).
        let multi_va = 10u64 << 26;
        let multi_size = 4u64 << 26; // 256 MiB across L0 10..=13
        let multi_stamp = super::VaMappingStamp::snapshot(&mm, multi_va, multi_size);
        mm.map(0x5_0000, 21u64 << 26, 0x1_0000, PteKind::Pitch);
        assert!(multi_stamp.is_unchanged(&mm, multi_va, multi_size));
        mm.map(0x6_0000, 11u64 << 26, 0x1_0000, PteKind::Pitch);
        assert!(!multi_stamp.is_unchanged(&mm, multi_va, multi_size));
    }

    #[test]
    fn incremental_wanted_targets_mask_expansion_preserves_direct_populated_and_deltas() {
        use crate::gpu_context::tests::make_test_gpu_context;
        use crate::image::texture_cache::TextureCache;
        use crate::memory::physical_memory::tests::make_test_physical_memory;
        use crate::memory::{MemoryManager, PteKind};
        use std::sync::Arc;

        const POOL: u64 = 0x1000;
        const VA_BASE: u64 = 0x2000_0000;

        let ctx = Arc::new(make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x8_0000));
        let mm = MemoryManager::new(Box::new(Arc::clone(&pm)));
        mm.map(0x1_0000, VA_BASE, 0x4_0000, PteKind::Pitch);

        let desc_2d = |va: u64| TextureDescriptor {
            word0: 0x08 | (2 << 7) | (2 << 10) | (2 << 13) | (2 << 16),
            word1: va as u32,
            word2: ((va >> 32) as u32) | (3 << 21),
            word4: 7 | (1 << 23),
            word5: 7,
            ..make_descriptor()
        };
        let desc_tbo = |va: u64| TextureDescriptor {
            word0: 0x08 | (2 << 7) | (2 << 10) | (2 << 13) | (2 << 16),
            word1: va as u32,
            word2: (va >> 32) as u32,
            word4: 63 | (6 << 23),
            word5: 0,
            ..make_descriptor()
        };
        let write_slot = |slot: u64, d: TextureDescriptor| {
            let words = super::descriptor_words(&d);
            pm.write(POOL + slot * 0x20, &words.map(u64::to_le_bytes).concat());
            ctx.advance_sequence();
        };

        write_slot(2, desc_2d(VA_BASE));
        write_slot(4, desc_2d(VA_BASE + 0x4000));
        write_slot(7, desc_tbo(VA_BASE + 0x8000));
        write_slot(11, desc_tbo(VA_BASE + 0xC000));

        let mut pool = super::TexturePool::new(Arc::clone(&ctx), Arc::clone(&pm), POOL, 31);
        let mut cache = TextureCache::new(Arc::clone(&ctx), Arc::clone(&pm));

        let mask_2d = super::direct_wanted_mask_for_array(Target::Texture2D);
        let mask_tbo = super::direct_wanted_mask_for_array(Target::TextureBuffer);

        let initial = pool.scan_populated_direct_ref(16, mask_2d, &mm, &mut cache);
        assert_eq!(initial.iter().map(|(s, _)| *s).collect::<Vec<_>>(), [2, 4]);
        let tex2 = Arc::clone(pool.direct_texture(2).expect("slot 2"));
        let tex4 = Arc::clone(pool.direct_texture(4).expect("slot 4"));
        let seq_after_2d = pool.modified_sequence_number();

        // Mutate slot 4 so there is already a live delta history entry before widening.
        write_slot(4, desc_2d(VA_BASE + 0x1_0000));
        let _ = pool.scan_populated_direct_ref(16, mask_2d, &mm, &mut cache);
        let tex4_new = Arc::clone(pool.direct_texture(4).expect("slot 4 updated"));
        assert!(!Arc::ptr_eq(&tex4, &tex4_new));
        let seq_before_expand = pool.modified_sequence_number();

        // Widening wanted_targets_mask to include TextureBuffer must NOT trigger a
        // full rebuild or reset `direct_deltas` (sibling 2D arrays stay on `can_delta`).
        let expanded_slots: Vec<i32> = pool
            .scan_populated_direct_ref(16, mask_tbo, &mm, &mut cache)
            .iter()
            .map(|(s, _)| *s)
            .collect();
        assert!(!pool.direct_dirty_full_rebuild);
        assert_eq!(expanded_slots, [2, 4, 7, 11]);
        assert!(Arc::ptr_eq(&tex2, pool.direct_texture(2).unwrap()));
        assert!(Arc::ptr_eq(&tex4_new, pool.direct_texture(4).unwrap()));
        assert_eq!(
            pool.direct_texture(7).unwrap().info().target,
            Target::TextureBuffer
        );
        assert_eq!(
            pool.direct_texture(11).unwrap().info().target,
            Target::TextureBuffer
        );

        let mut delta_from_expand = Vec::new();
        assert!(
            pool.direct_delta_since(seq_before_expand, &mut delta_from_expand),
            "widening wanted_targets_mask must preserve direct_deltas"
        );
        assert_eq!(delta_from_expand, [7, 11]);

        let mut delta_from_2d = Vec::new();
        assert!(
            pool.direct_delta_since(seq_after_2d, &mut delta_from_2d),
            "earlier delta history must survive wanted_targets_mask expansion"
        );
        assert_eq!(delta_from_2d, [4, 7, 11]);
    }

    #[test]
    fn evicted_unpinned_slot_and_placeholder_swap_avoid_eager_direct_reload() {
        use crate::gpu_context::tests::make_test_gpu_context;
        use crate::image::texture_cache::TextureCache;
        use crate::memory::physical_memory::tests::make_test_physical_memory;
        use crate::memory::{MemoryManager, PteKind};
        use std::sync::Arc;

        const POOL: u64 = 0x1000;
        const VA_BASE: u64 = 0x2000_0000;

        let ctx = Arc::new(make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x8_0000));
        let mm = MemoryManager::new(Box::new(Arc::clone(&pm)));
        mm.map(0x1_0000, VA_BASE, 0x4_0000, PteKind::Pitch);

        let desc_2d = |va: u64| TextureDescriptor {
            word0: 0x08 | (2 << 7) | (2 << 10) | (2 << 13) | (2 << 16),
            word1: va as u32,
            word2: ((va >> 32) as u32) | (3 << 21),
            word4: 63 | (1 << 23),
            word5: 63,
            ..make_descriptor()
        };
        let write_slot = |slot: u64, d: TextureDescriptor| {
            let words = super::descriptor_words(&d);
            pm.write(POOL + slot * 0x20, &words.map(u64::to_le_bytes).concat());
            ctx.advance_sequence();
        };

        write_slot(2, desc_2d(VA_BASE));
        write_slot(5, desc_2d(VA_BASE + 0x1_0000));
        write_slot(8, desc_2d(VA_BASE + 0x2_0000));

        let mut pool = super::TexturePool::new(Arc::clone(&ctx), Arc::clone(&pm), POOL, 31);
        let mut cache = TextureCache::new(Arc::clone(&ctx), Arc::clone(&pm));
        let mask_2d = super::direct_wanted_mask_for_array(Target::Texture2D);

        let init = pool.scan_populated_direct_ref(32, mask_2d, &mm, &mut cache);
        assert_eq!(init.len(), 3);
        let tex2 = Arc::clone(pool.direct_texture(2).unwrap());
        let tex5 = Arc::clone(pool.direct_texture(5).unwrap());
        let tex8 = Arc::clone(pool.direct_texture(8).unwrap());

        // Pin slot 8 (simulating active live direct-bindless array ownership).
        tex8.inc_direct_bindless_ref();
        let seq0 = pool.modified_sequence_number();

        // 1. Placeholder swap on slot 2 keeps the lightweight placeholder in-place
        //    across subsequent direct scans without promoting or re-creating it.
        assert!(tex2.evict_to_placeholder(true) > 0);
        assert!(tex2.is_evicted_placeholder());
        let after_ph = pool.scan_populated_direct_ref(32, mask_2d, &mm, &mut cache);
        assert_eq!(after_ph.len(), 3);
        let slot2 = pool.direct_texture(2).expect("slot 2 stays placeholder");
        assert!(Arc::ptr_eq(&tex2, slot2));
        assert!(slot2.is_evicted_placeholder());

        // 2. Evicting unpinned slot 5 via `remove_from_pools()` removes it from
        //    `direct_populated` + emits a delta WITHOUT immediately re-creating it
        //    on the next direct scan; explicit `pool.get(5)` still resolves on demand.
        let seq_before_evict = pool.modified_sequence_number();
        tex5.remove_from_pools();
        let after_evict = pool.scan_populated_direct_ref(32, mask_2d, &mm, &mut cache);
        assert_eq!(after_evict.len(), 2);
        assert!(pool.direct_texture(5).is_none());
        assert!(pool.get_cached_texture(5).is_none());
        let mut deltas = Vec::new();
        assert!(pool.direct_delta_since(seq_before_evict, &mut deltas));
        assert_eq!(deltas, [5]);
        assert!(pool.get(5, &mm, &mut cache).is_some());

        // 3. Removing a direct-bindless pinned slot (slot 8, `direct_bindless_refs > 0`)
        //    via `remove_from_pools()` also removes it from `direct_populated` + emits a
        //    delta WITHOUT dirtying `direct_dirty_bitmap` / resurrecting it on the next
        //    direct scan; explicit `pool.get(8)` still resolves on demand.
        tex8.remove_from_pools();
        let after_pinned_rm = pool.scan_populated_direct_ref(32, mask_2d, &mm, &mut cache);
        assert_eq!(after_pinned_rm.len(), 1);
        assert!(pool.direct_texture(8).is_none());
        assert!(pool.get_cached_texture(8).is_none());
        assert!(!pool.direct_dirty_any);
        let mut all_deltas = Vec::new();
        assert!(pool.direct_delta_since(seq0, &mut all_deltas));
        assert!(all_deltas.contains(&2));
        assert!(all_deltas.contains(&5));
        assert!(all_deltas.contains(&8));
        assert!(pool.get(8, &mm, &mut cache).is_some());
    }

    #[test]
    fn remove_from_pools_on_pinned_direct_bindless_slot_emits_delta_without_dirty_resurrection() {
        use crate::gpu_context::tests::make_test_gpu_context;
        use crate::image::texture_cache::TextureCache;
        use crate::memory::physical_memory::tests::make_test_physical_memory;
        use crate::memory::{MemoryManager, PteKind};
        use std::sync::Arc;

        const POOL: u64 = 0x1000;
        const VA_BASE: u64 = 0x2000_0000;

        let ctx = Arc::new(make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x8_0000));
        let mm = MemoryManager::new(Box::new(Arc::clone(&pm)));
        mm.map(0x1_0000, VA_BASE, 0x4_0000, PteKind::Pitch);

        let desc_2d = |va: u64| TextureDescriptor {
            word0: 0x08 | (2 << 7) | (2 << 10) | (2 << 13) | (2 << 16),
            word1: va as u32,
            word2: ((va >> 32) as u32) | (3 << 21),
            word4: 63 | (1 << 23),
            word5: 63,
            ..make_descriptor()
        };
        let write_slot = |slot: u64, d: TextureDescriptor| {
            let words = super::descriptor_words(&d);
            pm.write(POOL + slot * 0x20, &words.map(u64::to_le_bytes).concat());
            ctx.advance_sequence();
        };

        write_slot(3, desc_2d(VA_BASE));
        write_slot(7, desc_2d(VA_BASE + 0x1_0000));

        let mut pool = super::TexturePool::new(Arc::clone(&ctx), Arc::clone(&pm), POOL, 31);
        let mut cache = TextureCache::new(Arc::clone(&ctx), Arc::clone(&pm));
        let mask_2d = super::direct_wanted_mask_for_array(Target::Texture2D);

        let init = pool.scan_populated_direct_ref(32, mask_2d, &mm, &mut cache);
        assert_eq!(init.len(), 2);
        let tex7 = Arc::clone(pool.direct_texture(7).expect("slot 7 populated"));
        tex7.inc_direct_bindless_ref();
        assert!(tex7.is_direct_bindless_pinned());

        let seq_before = pool.modified_sequence_number();
        tex7.remove_from_pools();
        let seq_after = pool.check_modified(&mut cache);
        assert!(seq_after > seq_before);
        assert!(
            !pool.direct_dirty_any,
            "remove_from_pools on a direct-bindless pinned texture must NOT set direct_dirty_any"
        );
        assert_eq!(pool.direct_dirty_slots_vec(), Vec::<usize>::new());
        assert!(
            pool.direct_texture(7).is_none(),
            "removed pinned slot must leave direct_populated"
        );
        assert!(pool.get_cached_texture(7).is_none());
        let mut deltas = Vec::new();
        assert!(
            pool.direct_delta_since(seq_before, &mut deltas),
            "direct_removed_ids must record slot 7 in direct_deltas"
        );
        assert_eq!(deltas, [7]);

        // Subsequent direct scan must NOT resurrect slot 7.
        let after_scan = pool.scan_populated_direct_ref(32, mask_2d, &mm, &mut cache);
        assert_eq!(after_scan.len(), 1);
        assert!(pool.direct_texture(7).is_none());
        assert!(pool.direct_texture(3).is_some());

        // Writing a new TIC descriptor to slot 7 marks it dirty via `invalidate_range_impl`
        // and resolves it cleanly on the next direct scan.
        write_slot(7, desc_2d(VA_BASE + 0x2_0000));
        let after_rewrite = pool.scan_populated_direct_ref(32, mask_2d, &mm, &mut cache);
        assert_eq!(after_rewrite.len(), 2);
        let tex7_reborn = Arc::clone(
            pool.direct_texture(7)
                .expect("newly written TIC descriptor must resolve"),
        );
        assert!(!Arc::ptr_eq(&tex7, &tex7_reborn));

        // Explicit `get_synced` resolves on demand even after `remove_from_pools()`.
        tex7_reborn.inc_direct_bindless_ref();
        tex7_reborn.remove_from_pools();
        let _ = pool.check_modified(&mut cache);
        assert!(pool.direct_texture(7).is_none());
        assert!(!pool.direct_dirty_any);
        assert!(pool.get_synced(7, &mm, &mut cache).is_some());
    }

    #[test]
    fn direct_suppressed_map_blocks_sibling_resurrection_and_clears_on_new_descriptor() {
        use crate::gpu_context::tests::make_test_gpu_context;
        use crate::image::texture_cache::TextureCache;
        use crate::memory::physical_memory::tests::make_test_physical_memory;
        use crate::memory::{MemoryManager, PteKind};
        use std::sync::Arc;

        const POOL: u64 = 0x1000;
        const VA_BASE: u64 = 0x2000_0000;

        let ctx = Arc::new(make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x8_0000));
        let mm = MemoryManager::new(Box::new(Arc::clone(&pm)));
        mm.map(0x1_0000, VA_BASE, 0x4_0000, PteKind::Pitch);

        let desc_2d = |va: u64| TextureDescriptor {
            word0: 0x08 | (2 << 7) | (2 << 10) | (2 << 13) | (2 << 16),
            word1: va as u32,
            word2: ((va >> 32) as u32) | (3 << 21),
            word4: 63 | (1 << 23),
            word5: 63,
            ..make_descriptor()
        };
        let write_slot = |slot: u64, d: TextureDescriptor| {
            let words = super::descriptor_words(&d);
            pm.write(POOL + slot * 0x20, &words.map(u64::to_le_bytes).concat());
            ctx.advance_sequence();
        };

        // Slots 2, 3, 4 all live in the SAME 512B sub-page (slots 0..16) of page 0.
        let d2 = desc_2d(VA_BASE);
        let d3 = desc_2d(VA_BASE + 0x1_0000);
        let d4 = desc_2d(VA_BASE + 0x2_0000);
        write_slot(2, d2);
        write_slot(3, d3);
        write_slot(4, d4);

        let mut pool = super::TexturePool::new(Arc::clone(&ctx), Arc::clone(&pm), POOL, 31);
        let mut cache = TextureCache::new(Arc::clone(&ctx), Arc::clone(&pm));
        let mask_2d = super::direct_wanted_mask_for_array(Target::Texture2D);

        let init = pool.scan_populated_direct_ref(32, mask_2d, &mm, &mut cache);
        assert_eq!(init.len(), 3);
        let tex2 = Arc::clone(pool.direct_texture(2).unwrap());
        let tex4 = Arc::clone(pool.direct_texture(4).unwrap());

        // Evict slot 2 via `remove_from_pools()` (`drop_invalidated_slots`) and
        // slot 4 via `dispose_for_shutdown()` (`process_disposed`).
        tex2.remove_from_pools();
        tex4.dispose_for_shutdown();
        cache.remove_texture_from_cache(&tex4);
        let _ = pool.check_modified(&mut cache);
        assert!(super::TexturePool::<crate::engine::test_utils::MockRenderer>::is_direct_suppressed_slot(
            &pool.direct_suppressed_map,
            2,
        ));
        assert!(super::TexturePool::<crate::engine::test_utils::MockRenderer>::is_direct_suppressed_slot(
            &pool.direct_suppressed_map,
            4,
        ));
        assert_eq!(
            super::descriptor_words(&pool.pool.descriptor_cache()[2]),
            super::descriptor_words(&d2),
            "descriptor_cache[2] must be preserved while suppressed"
        );
        assert_eq!(
            super::descriptor_words(&pool.pool.descriptor_cache()[4]),
            super::descriptor_words(&d4),
            "descriptor_cache[4] must be preserved while suppressed"
        );

        // Mutating sibling slot 3 on the SAME 512B sub-page triggers
        // `invalidate_range_impl` over slots 0..16, which MUST NOT dirty or
        // resurrect suppressed slots 2 and 4 while their descriptor words match.
        write_slot(3, desc_2d(VA_BASE + 0x3_0000));
        let _ = pool.check_modified(&mut cache);
        assert_eq!(
            pool.direct_dirty_slots_vec(),
            vec![3],
            "sibling write must dirty ONLY slot 3, never suppressed slots 2 or 4"
        );
        let after_sibling = pool.scan_populated_direct_ref(32, mask_2d, &mm, &mut cache);
        assert_eq!(after_sibling.len(), 1);
        assert!(pool.direct_texture(3).is_some());
        assert!(pool.direct_texture(2).is_none());
        assert!(pool.direct_texture(4).is_none());

        // Writing genuinely NEW descriptor words to slot 2 clears its
        // suppression bit, dirties slot 2, and resolves cleanly on direct scan.
        write_slot(2, desc_2d(VA_BASE + 0x2_8000));
        let _ = pool.check_modified(&mut cache);
        assert!(!super::TexturePool::<crate::engine::test_utils::MockRenderer>::is_direct_suppressed_slot(
            &pool.direct_suppressed_map,
            2,
        ));
        assert_eq!(pool.direct_dirty_slots_vec(), vec![2]);
        let after_new_desc = pool.scan_populated_direct_ref(32, mask_2d, &mm, &mut cache);
        assert_eq!(after_new_desc.len(), 2);
        assert!(pool.direct_texture(2).is_some());
        assert!(pool.direct_texture(4).is_none());

        // Explicit `get_synced(4)` resolves suppressed slot 4 on demand and
        // clears its suppression bit via `install_texture`.
        let on_demand = pool.get_synced(4, &mm, &mut cache);
        assert!(on_demand.is_some());
        assert!(!super::TexturePool::<crate::engine::test_utils::MockRenderer>::is_direct_suppressed_slot(
            &pool.direct_suppressed_map,
            4,
        ));

        // `dispose()` clears `direct_suppressed_map`.
        on_demand.unwrap().remove_from_pools();
        let _ = pool.check_modified(&mut cache);
        assert!(super::TexturePool::<crate::engine::test_utils::MockRenderer>::is_direct_suppressed_slot(
            &pool.direct_suppressed_map,
            4,
        ));
        pool.dispose();
        assert!(pool.direct_suppressed_map.iter().all(|&w| w == 0));
    }

    /// A pool with 32 slots, and 2D textures of 64x64 RGBA8 texels to put into them.
    struct DirectPoolFixture {
        ctx:
            std::sync::Arc<crate::gpu_context::GpuContext<crate::engine::test_utils::MockRenderer>>,
        pm: std::sync::Arc<crate::memory::PhysicalMemory>,
        mm: crate::memory::MemoryManager,
        cache: crate::image::texture_cache::TextureCache<crate::engine::test_utils::MockRenderer>,
        pool: super::TexturePool<crate::engine::test_utils::MockRenderer>,
    }

    impl DirectPoolFixture {
        const POOL: u64 = 0x1000;
        const VA_BASE: u64 = 0x2000_0000;
        const PA_BASE: u64 = 0x1_0000;

        fn new() -> Self {
            use std::sync::Arc;

            let ctx = Arc::new(crate::gpu_context::GpuContext::new(
                crate::engine::test_utils::MockRenderer,
                crate::graphics_config::GraphicsConfig::default(),
                ryujinx_common::configuration::DirtyHacks::default(),
            ));
            ctx.set_gpu_thread();
            let pm = Arc::new(
                crate::memory::physical_memory::tests::make_test_physical_memory(0x8_0000),
            );
            let mm = crate::memory::MemoryManager::new(Box::new(Arc::clone(&pm)));
            mm.map(
                Self::PA_BASE,
                Self::VA_BASE,
                0x6_0000,
                crate::memory::PteKind::Pitch,
            );
            Self {
                cache: crate::image::texture_cache::TextureCache::new(
                    Arc::clone(&ctx),
                    Arc::clone(&pm),
                ),
                pool: super::TexturePool::new(Arc::clone(&ctx), Arc::clone(&pm), Self::POOL, 31),
                ctx,
                pm,
                mm,
            }
        }

        fn descriptor(offset: u64, target: u32, width: u32, height: u32) -> TextureDescriptor {
            const TEXTURE_BUFFER: u32 = 6;
            TextureDescriptor {
                word0: 0x08 | (2 << 7) | (2 << 10) | (2 << 13) | (2 << 16),
                word1: (Self::VA_BASE + offset) as u32,
                word2: if target == TEXTURE_BUFFER { 0 } else { 3 << 21 },
                word4: (width - 1) | (target << 23),
                word5: height - 1,
                ..make_descriptor()
            }
        }

        fn write_slot(&self, slot: u64, descriptor: TextureDescriptor) {
            let words = super::descriptor_words(&descriptor);
            self.pm.write(
                Self::POOL + slot * 0x20,
                &words.map(u64::to_le_bytes).concat(),
            );
            self.ctx.advance_sequence();
        }

        /// The slots that a direct scan for 2D textures finds.
        fn scan(&mut self) -> Vec<i32> {
            let mask = super::direct_wanted_mask_for_array(Target::Texture2D);
            let mut slots: Vec<i32> = self
                .pool
                .scan_populated_direct_ref(32, mask, &self.mm, &mut self.cache)
                .iter()
                .map(|(slot, _)| *slot)
                .collect();
            slots.sort_unstable();
            slots
        }

        fn assert_positions_match(&self) {
            for (slot, &pos) in self.pool.direct_slot_to_pos.iter().enumerate() {
                let found = self
                    .pool
                    .direct_populated
                    .iter()
                    .position(|(s, _)| *s as usize == slot);
                assert_eq!(found, (pos != u32::MAX).then_some(pos as usize), "{slot}");
            }
        }
    }

    #[test]
    fn evicted_direct_slots_come_back_after_a_few_frames() {
        let mut fx = DirectPoolFixture::new();
        for slot in 1..4 {
            let d = DirectPoolFixture::descriptor(slot * 0x1_0000, 1, 64, 64);
            fx.write_slot(slot, d);
        }
        assert_eq!(fx.scan(), [1, 2, 3]);

        let mut expected_delay = super::SUPPRESSED_RETRY_MIN_FRAMES;
        for _ in 0..3 {
            let evicted = std::sync::Arc::clone(fx.pool.direct_texture(2).unwrap());
            evicted.remove_from_pools();
            assert_eq!(fx.scan(), [1, 3]);
            let seq = fx.pool.modified_sequence_number();
            for _ in 1..expected_delay {
                fx.ctx.advance_frame();
                assert_eq!(fx.pool.check_modified(&mut fx.cache), seq);
                assert_eq!(fx.scan(), [1, 3]);
            }

            // Arrays only look at the pool again if its sequence number changes.
            fx.ctx.advance_frame();
            assert!(fx.pool.check_modified(&mut fx.cache) > seq);
            assert_eq!(fx.scan(), [1, 2, 3]);
            let mut deltas = Vec::new();
            assert!(fx.pool.direct_delta_since(seq, &mut deltas));
            assert_eq!(deltas, [2]);
            fx.assert_positions_match();
            expected_delay *= 2;
        }
    }

    #[test]
    fn rewritten_direct_descriptors_restore_evicted_textures() {
        let descriptor = |i: u64| DirectPoolFixture::descriptor(i * 0x1_0000, 1, 64, 64);
        let mut fx = DirectPoolFixture::new();
        fx.write_slot(1, descriptor(1));
        assert_eq!(fx.scan(), [1]);
        let texture = std::sync::Arc::clone(fx.pool.direct_texture(1).unwrap());
        assert!(texture.evict_to_placeholder(true) > 0);
        fx.ctx.advance_frame();
        assert_eq!(fx.scan(), [1]);
        assert!(texture.is_evicted_placeholder(), "nothing uses it");

        // Another slot gets the same texture.
        fx.write_slot(2, descriptor(1));
        assert_eq!(fx.scan(), [1, 2]);
        let second = fx.pool.direct_texture(2).unwrap();
        assert!(std::sync::Arc::ptr_eq(second, &texture));
        assert!(!texture.is_evicted_placeholder());

        // A slot gets its former texture back.
        fx.write_slot(1, descriptor(2));
        assert_eq!(fx.scan(), [1, 2]);
        assert!(texture.evict_to_placeholder(true) > 0);
        fx.ctx.advance_frame();
        let seq = fx.pool.check_modified(&mut fx.cache);
        fx.write_slot(1, descriptor(1));
        assert_eq!(fx.scan(), [1, 2]);
        let first = fx.pool.direct_texture(1).unwrap();
        assert!(std::sync::Arc::ptr_eq(first, &texture));
        assert!(!texture.is_evicted_placeholder());

        // Arrays need the new host texture for both.
        fx.pool.check_modified(&mut fx.cache);
        let mut deltas = Vec::new();
        assert!(fx.pool.direct_delta_since(seq, &mut deltas));
        deltas.sort_unstable();
        deltas.dedup();
        assert_eq!(deltas, [1, 2]);
    }

    #[test]
    fn disposed_direct_slots_come_back_after_a_few_frames() {
        let mut fx = DirectPoolFixture::new();
        fx.write_slot(4, DirectPoolFixture::descriptor(0, 1, 64, 64));
        assert_eq!(fx.scan(), [4]);
        let texture = std::sync::Arc::clone(fx.pool.direct_texture(4).unwrap());
        texture.dispose_for_shutdown();
        fx.cache.remove_texture_from_cache(&texture);
        assert_eq!(fx.scan(), []);

        for _ in 0..super::SUPPRESSED_RETRY_MIN_FRAMES {
            fx.ctx.advance_frame();
        }
        // The scan alone is enough, without `check_modified`.
        assert_eq!(fx.scan(), [4]);
        assert!(!fx.pool.direct_texture(4).unwrap().is_disposed());
    }

    #[test]
    fn suppressed_retries_back_off_and_are_limited_per_frame() {
        use super::{
            MAX_SUPPRESSED_RETRIES_PER_FRAME, SUPPRESSED_RETRY_MAX_FRAMES,
            SUPPRESSED_RETRY_MIN_FRAMES, SUPPRESSED_RETRY_SETTLE_FRAMES, SuppressedRetries,
        };

        let mut retries = SuppressedRetries::default();
        let mut frame = 10;
        let mut next_delay = |retries: &mut SuppressedRetries| {
            retries.schedule(7, frame);
            let start = frame;
            while !retries.is_due(frame) {
                frame += 1;
            }
            assert_eq!(retries.pop_due(frame), Some(7));
            assert_eq!(retries.pop_due(frame), None);
            frame - start
        };
        let mut expected = SUPPRESSED_RETRY_MIN_FRAMES;
        while expected < SUPPRESSED_RETRY_MAX_FRAMES {
            assert_eq!(next_delay(&mut retries), expected);
            expected *= 2;
        }
        assert_eq!(next_delay(&mut retries), SUPPRESSED_RETRY_MAX_FRAMES);
        assert_eq!(next_delay(&mut retries), SUPPRESSED_RETRY_MAX_FRAMES);

        // It stayed for long, so the next eviction has nothing to do with these.
        let frame = frame + SUPPRESSED_RETRY_SETTLE_FRAMES;
        retries.schedule(7, frame);
        assert!(!retries.is_due(frame + SUPPRESSED_RETRY_MIN_FRAMES - 1));
        assert!(retries.is_due(frame + SUPPRESSED_RETRY_MIN_FRAMES));
        // Scheduling it again neither delays it nor queues it twice.
        retries.schedule(7, frame + 1);
        let due = frame + SUPPRESSED_RETRY_MIN_FRAMES;
        assert_eq!(retries.pop_due(due), Some(7));
        assert_eq!(retries.pop_due(due + 100), None);

        // Several slots in one frame.
        let count = MAX_SUPPRESSED_RETRIES_PER_FRAME + 3;
        let mut fx = DirectPoolFixture::new();
        for slot in 0..count as u64 {
            let d = DirectPoolFixture::descriptor(slot * 0x4000, 1, 64, 64);
            fx.write_slot(slot, d);
        }
        assert_eq!(fx.scan().len(), count);
        for slot in 0..count as i32 {
            let texture = std::sync::Arc::clone(fx.pool.direct_texture(slot).unwrap());
            texture.remove_from_pools();
        }
        assert_eq!(fx.scan(), []);
        for _ in 0..SUPPRESSED_RETRY_MIN_FRAMES {
            fx.ctx.advance_frame();
        }
        assert_eq!(fx.scan().len(), MAX_SUPPRESSED_RETRIES_PER_FRAME);
        assert_eq!(fx.scan().len(), MAX_SUPPRESSED_RETRIES_PER_FRAME);
        fx.ctx.advance_frame();
        assert_eq!(fx.scan().len(), count);
        assert!(fx.pool.suppressed_retries.queue.is_empty());
    }

    #[test]
    fn full_scan_leaves_out_textures_that_it_evicts() {
        let mut fx = DirectPoolFixture::new();
        for slot in [3u64, 5] {
            fx.write_slot(
                slot,
                DirectPoolFixture::descriptor(0x2_0000 * (slot - 3), 1, 64, 64),
            );
            assert!(fx.pool.get(slot as i32, &fx.mm, &mut fx.cache).is_some());
        }
        // The guest replaces the texture of slot 3 by another one, which slot 9 has.
        fx.pm.write(DirectPoolFixture::PA_BASE, &vec![0x5a; 0x8000]);
        fx.ctx.advance_sequence();
        fx.write_slot(9, DirectPoolFixture::descriptor(0, 1, 128, 32));
        assert_eq!(fx.pool.direct_populated_seq, i32::MIN);

        assert_eq!(fx.scan(), [5, 9]);
        assert!(fx.pool.get_cached_texture(3).is_none());
        fx.assert_positions_match();
        let seq = fx.pool.modified_sequence_number();
        assert_eq!(fx.pool.direct_populated_seq, seq);
        assert_eq!(fx.scan(), [5, 9]);
        assert_eq!(fx.pool.modified_sequence_number(), seq);
    }

    #[test]
    fn removals_during_the_first_full_scan_apply_to_it() {
        let mut fx = DirectPoolFixture::new();
        for slot in 1..5 {
            let d = DirectPoolFixture::descriptor(slot * 0x1_0000, 1, 64, 64);
            fx.write_slot(slot, d);
        }
        assert_eq!(fx.scan(), [1, 2, 3, 4]);
        let evicted = std::sync::Arc::clone(fx.pool.direct_texture(1).unwrap());
        let disposed = std::sync::Arc::clone(fx.pool.direct_texture(3).unwrap());

        // As while the scan that fills `direct_populated` is running.
        fx.pool.direct_populated_seq = i32::MIN;
        evicted.remove_from_pools();
        fx.pool.process_invalidations(&mut fx.cache);
        disposed.dispose_for_shutdown();
        fx.pool.process_disposed();
        assert_eq!(fx.pool.direct_populated.len(), 2);
        assert!(fx.pool.direct_texture(1).is_none());
        assert!(fx.pool.direct_texture(3).is_none());
        fx.assert_positions_match();
    }

    #[test]
    fn slots_that_were_empty_are_published_for_any_target() {
        const TEXTURE_3D: u32 = 2;
        const TEXTURE_BUFFER: u32 = 6;

        for wants_2d in [false, true] {
            let mut fx = DirectPoolFixture::new();
            if wants_2d {
                assert_eq!(fx.scan(), []);
            }
            for (slot, target) in [(4, TEXTURE_3D), (6, TEXTURE_BUFFER)] {
                assert!(fx.pool.get(slot, &fx.mm, &mut fx.cache).is_none());
                assert!(fx.pool.is_slot_empty_fast(slot));
                let seq = fx.pool.check_modified(&mut fx.cache);

                let d = DirectPoolFixture::descriptor(slot as u64 * 0x8000, target, 8, 1);
                fx.write_slot(slot as u64, d);
                let new_seq = fx.pool.check_modified(&mut fx.cache);
                assert!(new_seq > seq, "{target} {wants_2d}");
                let bloom = fx.pool.slot_bucket_bloom_since(seq, new_seq).unwrap();
                assert_ne!(bloom & (1 << slot), 0);
                assert!(!fx.pool.is_slot_empty_fast(slot));
                assert_eq!(fx.pool.direct_dirty_slots_vec(), []);

                let texture = fx.pool.get(slot, &fx.mm, &mut fx.cache).unwrap();
                let expected = if target == TEXTURE_3D {
                    Target::Texture3D
                } else {
                    Target::TextureBuffer
                };
                assert_eq!(texture.info().target, expected);
            }

            // Volatile pages are checked slot by slot.
            for (slot, target) in [(10usize, TEXTURE_3D), (12, TEXTURE_BUFFER)] {
                let d = DirectPoolFixture::descriptor(slot as u64 * 0x8000, target, 8, 1);
                let words = super::descriptor_words(&d);
                let zero = TextureDescriptor::default();
                fx.pool.set_invalid_slot_with_descriptor(slot, zero);
                let mut update = || {
                    fx.pool.invalidate_volatile_slot_words_inner(
                        slot,
                        words,
                        true,
                        false,
                        None,
                        &mut fx.cache,
                    )
                };
                assert!(update(), "{target} {wants_2d}");
                assert!(!fx.pool.is_slot_empty_fast(slot as i32));
                assert_eq!(fx.pool.direct_dirty_slots_vec(), []);
            }
        }
    }

    #[test]
    fn wave_21_77_direct_bindless_placeholder_mask_inplace_vol_and_precise_fast_sync() {
        use crate::engine::test_utils::MockRenderer;
        use crate::gpu_context::GpuContext;
        use crate::graphics_config::GraphicsConfig;
        use crate::image::TextureSearchFlags;
        use crate::image::texture_cache::TextureCache;
        use crate::memory::physical_memory::tests::make_test_physical_memory;
        use crate::memory::{MemoryManager, PteKind};
        use ryujinx_common::configuration::DirtyHacks;
        use std::sync::Arc;

        // 1) `direct_wanted_mask_for_array` must NOT include Texture2D for
        //    Cubemap / CubemapArray (matching `direct_array_accepts_texture`).
        let cube_mask = super::direct_wanted_mask_for_array(Target::Cubemap);
        let cube_arr_mask = super::direct_wanted_mask_for_array(Target::CubemapArray);
        assert_eq!(cube_mask, cube_arr_mask);
        assert_eq!(
            cube_mask & super::direct_target_bit(Target::Texture2D),
            0,
            "Cubemap direct mask must exclude Texture2D"
        );
        assert_ne!(cube_mask & super::direct_target_bit(Target::Cubemap), 0);
        assert_ne!(
            cube_mask & super::direct_target_bit(Target::CubemapArray),
            0
        );
        assert_ne!(
            cube_mask & super::direct_target_bit(Target::Texture2DArray),
            0
        );

        // 2) `FOR_DIRECT_BINDLESS` resolve_slot_from_descriptor must NOT
        //    resurrect or synchronize an evicted 1x1x1 placeholder.
        const POOL: u64 = 0x1000;
        const VA_BASE: u64 = 0x1000_0000;
        let ctx = Arc::new(GpuContext::new(
            MockRenderer,
            GraphicsConfig::default(),
            DirtyHacks::default(),
        ));
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x10_0000));
        let mm = MemoryManager::new(Box::new(Arc::clone(&pm)));
        mm.map(0x2_0000, VA_BASE, 0x8_0000, PteKind::Pitch);

        let desc_2d = |va: u64| TextureDescriptor {
            word0: 0x08 | (2 << 7) | (2 << 10) | (2 << 13) | (2 << 16),
            word1: va as u32,
            word2: ((va >> 32) as u32) | (3 << 21),
            word4: 63 | (1 << 23),
            word5: 63,
            ..make_descriptor()
        };
        let write_slot = |slot: u64, d: TextureDescriptor| {
            let words = super::descriptor_words(&d);
            pm.write(POOL + slot * 0x20, &words.map(u64::to_le_bytes).concat());
            ctx.advance_sequence();
        };

        let d0 = desc_2d(VA_BASE);
        let d1 = desc_2d(VA_BASE + 0x1_0000);
        write_slot(0, d0);
        write_slot(1, d1);

        let mut pool = super::TexturePool::new(Arc::clone(&ctx), Arc::clone(&pm), POOL, 255);
        let mut cache = TextureCache::new(Arc::clone(&ctx), Arc::clone(&pm));

        let tex0 = pool.get_synced(0, &mm, &mut cache).expect("tex0");
        assert!(tex0.evict_to_placeholder(true) > 0);
        assert!(tex0.is_evicted_placeholder());
        let _ = tex0.with_group(crate::image::texture_group::TextureGroup::signal_all_dirty);
        assert!(tex0.check_modified(false));

        // Resolve the SAME evicted texture into slot 2 with FOR_DIRECT_BINDLESS
        // (hits `find_matching_texture_fast`).
        let resolved_db = pool.resolve_slot_from_descriptor(
            2,
            d0,
            &mm,
            &mut cache,
            TextureSearchFlags::FOR_SAMPLER | TextureSearchFlags::FOR_DIRECT_BINDLESS,
        );
        assert!(resolved_db);
        assert!(
            tex0.is_evicted_placeholder(),
            "resolve_slot_from_descriptor(FOR_DIRECT_BINDLESS) must NOT resurrect evicted placeholder"
        );
        assert!(
            tex0.check_modified(false),
            "resolve_slot_from_descriptor(FOR_DIRECT_BINDLESS) must skip synchronize_memory() on evicted placeholder"
        );

        // 3) Promote page 0 to volatile, then verify BOTH:
        //    (a) `try_sync_precise_volatile_fast` handles tracked precise writes
        //        on volatile pages without full-page `sync_with_cache_capped`.
        //    (b) `sync_volatile_for_direct` handles untracked volatile slot edits
        //        in-place via `try_fast_sync_volatile_in_place`.
        let mask_2d = super::direct_wanted_mask_for_array(Target::Texture2D);
        let _ = pool.scan_populated_direct_ref(128, mask_2d, &mm, &mut cache);
        for step in 0..32u64 {
            write_slot(10, desc_2d(VA_BASE + 0x2_0000 + (step % 4) * 0x4000));
            let _ = pool.check_modified(&mut cache);
            if pool.pool.is_page_volatile(0) {
                break;
            }
        }
        assert!(pool.pool.is_page_volatile(0));
        ctx.advance_frame();
        ctx.bump_guest_tex_pool_barrier_gen();
        let _ = pool.check_modified(&mut cache);
        let _ = pool.sync_volatile_for_direct(
            ctx.guest_tex_pool_barrier_gen(),
            128,
            ctx.frame_number(),
            &mut cache,
        );
        let _ = pool.get_synced(1, &mm, &mut cache).expect("tex1");

        // (a) Precise write to ONLY slot 1 on volatile page 0 must hit
        //     `try_sync_precise_volatile_fast`, invalidate slot 1, and keep slot 0.
        let pv_before = pool.fast_precise_vol_hits;
        let seq_before = pool.modified_sequence_number();
        let d1_precise = desc_2d(VA_BASE + 0x4_0000);
        let words_precise = super::descriptor_words(&d1_precise);
        pm.write_tracked_resource(POOL + 0x20, &words_precise.map(u64::to_le_bytes).concat());
        ctx.advance_sequence();
        let seq_after = pool.check_modified(&mut cache);
        assert_eq!(
            pool.fast_precise_vol_hits,
            pv_before + 1,
            "precise write on volatile page must take try_sync_precise_volatile_fast"
        );
        assert_ne!(seq_after, seq_before);
        assert!(
            pool.get_cached_texture(1).is_none(),
            "slot 1 must be invalidated"
        );
        assert!(
            pool.get_cached_texture(0).is_some(),
            "sibling slot 0 must survive"
        );

        // Re-populate slot 1 and drain direct_dirty_bitmap before step 3(b).
        let _ = pool.scan_populated_direct_ref(128, mask_2d, &mm, &mut cache);
        assert_eq!(pool.direct_dirty_slots_vec(), [] as [usize; 0]);
        let _ = pool.get_synced(1, &mm, &mut cache).expect("tex1_new");

        // (b) Untracked guest write to slot 1 + barrier gen bump on same frame:
        //     `sync_volatile_for_direct` MUST diff & invalidate in-place via
        //     `try_fast_sync_volatile_in_place` without falling back to `sync_with_cache_capped`.
        let inplace_before = pool.fast_vol_direct_inplace_hits;
        let d1_alt = desc_2d(VA_BASE + 0x5_0000);
        let words_alt = super::descriptor_words(&d1_alt);
        pm.write_untracked(POOL + 0x20, &words_alt.map(u64::to_le_bytes).concat());
        ctx.bump_guest_tex_pool_barrier_gen();
        let changed = pool.sync_volatile_for_direct(
            ctx.guest_tex_pool_barrier_gen(),
            128,
            ctx.frame_number(),
            &mut cache,
        );
        assert!(
            changed,
            "in-place direct volatile sync must report descriptor change"
        );
        assert_eq!(
            pool.fast_vol_direct_inplace_hits,
            inplace_before + 1,
            "changed volatile page in sync_volatile_for_direct must be handled in-place"
        );
        assert!(
            pool.get_cached_texture(1).is_none(),
            "edited slot 1 must be invalidated"
        );
        assert!(
            pool.get_cached_texture(0).is_some(),
            "unedited slot 0 must survive"
        );
        assert!(
            pool.direct_dirty_slots_vec().contains(&1),
            "in-place direct volatile sync must mark edited slot 1 in direct_dirty_bitmap"
        );
    }

    #[test]
    fn non_volatile_precise_writes_sync_exact_slots_zero_dirty_and_keep_cpu_faults_working() {
        use super::TexturePool;
        use crate::engine::test_utils::MockRenderer;
        use crate::gpu_context::GpuContext;
        use crate::graphics_config::GraphicsConfig;
        use crate::image::texture_cache::TextureCache;
        use crate::memory::physical_memory::tests::make_test_physical_memory;
        use crate::memory::{MemoryManager, PteKind};
        use ryujinx_common::configuration::DirtyHacks;
        use std::sync::Arc;

        assert_eq!(super::TEXTURE_POOL_VOLATILE_THRESHOLD, 4);

        const POOL: u64 = 0x1000;
        const VA_BASE: u64 = 0x1000_0000;
        const PA_BASE: u64 = 0x2_0000;

        let ctx = Arc::new(GpuContext::new(
            MockRenderer,
            GraphicsConfig::default(),
            DirtyHacks::default(),
        ));
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x10_0000));
        let mm = MemoryManager::new(Box::new(Arc::clone(&pm)));
        mm.map(PA_BASE, VA_BASE, 0x8_0000, PteKind::Pitch);

        let desc_2d = |va: u64| TextureDescriptor {
            word0: 0x08 | (2 << 7) | (2 << 10) | (2 << 13) | (2 << 16),
            word1: va as u32,
            word2: ((va >> 32) as u32) | (3 << 21),
            word4: 63 | (1 << 23),
            word5: 63,
            ..make_descriptor()
        };

        let mut cache = TextureCache::new(Arc::clone(&ctx), Arc::clone(&pm));
        let mut pool = TexturePool::new(Arc::clone(&ctx), Arc::clone(&pm), POOL, 255);

        let write_cpu_slot = |slot: usize, desc: TextureDescriptor| {
            let words = super::descriptor_words(&desc);
            pm.write(
                POOL + (slot as u64) * 0x20,
                &words.map(u64::to_le_bytes).concat(),
            );
            ctx.advance_sequence();
        };
        write_cpu_slot(0, desc_2d(VA_BASE));
        write_cpu_slot(1, desc_2d(VA_BASE + 0x4000));
        write_cpu_slot(20, desc_2d(VA_BASE + 0x8000));
        let _ = pool.check_modified(&mut cache);
        assert!(!pool.pool.is_page_volatile(0));
        assert!(!pool.pool.is_dirty_relaxed());

        let _ = pool.get_synced(0, &mm, &mut cache).expect("slot 0");
        let _ = pool.get_synced(1, &mm, &mut cache).expect("slot 1");
        let _ = pool.get_synced(20, &mm, &mut cache).expect("slot 20");
        // Seed page hashes with a non-zero sentinel on page 0 and subpages 0 and 1.
        pool.full_page_hashes[0] = 0xDEAD_BEEF;
        pool.page_hashes[0] = 0x1111_2222;
        pool.page_hashes[1] = 0x3333_4444;

        // 1) Precise write to slot 1 on NON-VOLATILE page 0:
        //    - `is_dirty_relaxed()` MUST remain false (zero tracking_lock / mprotect!)
        //    - `try_sync_precise_volatile_fast` MUST handle it
        //    - Slot 1 is invalidated while sibling slot 0 and subpage-1 slot 20 survive
        //    - `full_page_hashes[0]` and `page_hashes[0]` are cleared while `page_hashes[1]` stays!
        let pv_before = pool.fast_precise_vol_hits;
        let seq_before = pool.modified_sequence_number();
        let d1_new = desc_2d(VA_BASE + 0xC000);
        let words_new = super::descriptor_words(&d1_new);
        pm.write_tracked_resource(POOL + 0x20, &words_new.map(u64::to_le_bytes).concat());
        assert!(
            !pool.pool.is_dirty_relaxed(),
            "precise write to non-volatile pool page must NOT dirty MultiRegionHandle"
        );
        ctx.advance_sequence();
        let seq_after = pool.check_modified(&mut cache);
        assert_eq!(
            pool.fast_precise_vol_hits,
            pv_before + 1,
            "non-volatile precise write must take try_sync_precise_volatile_fast"
        );
        assert_ne!(seq_after, seq_before);
        assert!(
            pool.get_cached_texture(1).is_none(),
            "slot 1 must be invalidated"
        );
        assert!(pool.get_cached_texture(0).is_some(), "slot 0 must survive");
        assert!(
            pool.get_cached_texture(20).is_some(),
            "slot 20 must survive"
        );
        assert_eq!(pool.full_page_hashes[0], 0);
        assert_eq!(pool.page_hashes[0], 0);
        assert_eq!(
            pool.page_hashes[1], 0x3333_4444,
            "unrelated subpage 1 hash must stay intact"
        );
        assert!(!pool.pool.is_page_volatile(0));

        // 2) Subsequent non-precise guest CPU writes MUST still fault normally
        //    (`is_dirty_relaxed() == true`) and promote at threshold 4.
        write_cpu_slot(0, desc_2d(VA_BASE + 0x1_0000));
        assert!(
            pool.pool.is_dirty_relaxed(),
            "non-precise CPU write to non-volatile page must still fault normally"
        );
        let _ = pool.check_modified(&mut cache);
        assert!(
            pool.get_cached_texture(0).is_none(),
            "CPU-written slot 0 invalidated"
        );
    }

    #[test]
    fn is_known_invalid_slot_and_cpu_dirty_lift_and_target_deferred_patch() {
        use super::TexturePool;
        use crate::engine::test_utils::MockRenderer;
        use crate::gpu_context::GpuContext;
        use crate::graphics_config::GraphicsConfig;
        use crate::image::texture_cache::TextureCache;
        use crate::memory::physical_memory::tests::make_test_physical_memory;
        use crate::memory::{MemoryManager, PteKind};
        use ryujinx_common::configuration::DirtyHacks;
        use std::sync::Arc;

        const POOL: u64 = 0x1000;
        const SLOTS: i32 = 64;
        const VA_BASE: u64 = 0x1000_0000;
        const PA_BASE: u64 = 0x2_0000;

        let ctx = Arc::new(GpuContext::new(
            MockRenderer,
            GraphicsConfig::default(),
            DirtyHacks::default(),
        ));
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x20_0000));
        let mm = MemoryManager::new(Box::new(Arc::clone(&pm)));
        mm.map(PA_BASE, VA_BASE, 0x8_0000, PteKind::Pitch);

        // `target_kind`: 1 = Texture2D, 2 = Texture3D.
        let desc_with_target = |va: u64, target_kind: u32| TextureDescriptor {
            word0: 0x08 | (2 << 7) | (2 << 10) | (2 << 13) | (2 << 16),
            word1: va as u32,
            word2: ((va >> 32) as u32) | (3 << 21),
            word4: 7 | (target_kind << 23),
            word5: 7,
            ..make_descriptor()
        };
        let encode =
            |d: TextureDescriptor| super::descriptor_words(&d).map(u64::to_le_bytes).concat();

        let mut pool = TexturePool::new(Arc::clone(&ctx), Arc::clone(&pm), POOL, SLOTS - 1);
        let mut cache = TextureCache::new(Arc::clone(&ctx), Arc::clone(&pm));

        let mask_2d = super::direct_wanted_mask_for_array(Target::Texture2D);
        let mask_3d = super::direct_wanted_mask_for_array(Target::Texture3D);

        // 1) Initial scan marks zero slots invalid -> `is_known_invalid_slot` works & bounds-checks.
        pm.write(
            POOL + 2 * 0x20,
            &encode(desc_with_target(VA_BASE + 0x1000, 1)),
        );
        ctx.advance_sequence();
        let init = pool.scan_populated_direct_ref(32, mask_2d, &mm, &mut cache);
        assert_eq!(init.len(), 1);
        assert!(pool.is_known_invalid_slot(0));
        assert!(!pool.is_known_invalid_slot(2));
        assert!(!pool.is_known_invalid_slot(9999));

        // 2) Add Texture3D to wanted mask so both 2D and 3D are in `direct_wanted_targets_mask`.
        let _ = pool.scan_populated_direct_ref(32, mask_3d, &mm, &mut cache);

        // Write a new Texture3D (`target_kind = 2`) into slot 5 and scan for 2D ONLY:
        // slot 5 must stay deferred in `direct_dirty_bitmap` without creating a texture!
        pm.write(
            POOL + 5 * 0x20,
            &encode(desc_with_target(VA_BASE + 0x4000, 2)),
        );
        ctx.advance_sequence();
        let after_2d = pool.scan_populated_direct_ref_presynced(
            32,
            mask_2d,
            ctx.guest_tex_pool_barrier_gen(),
            mm.remap_generation(),
            &mm,
            &mut cache,
        );
        assert!(
            after_2d.iter().all(|&(slot, _)| slot != 5),
            "2D scan must not eagerly create a Texture3D slot"
        );
        assert!(pool.get_cached_texture(5).is_none());
        assert_ne!(
            pool.direct_deferred_targets_mask & mask_3d,
            0,
            "3D target bit must be tracked as deferred"
        );

        // Now a 3D bindless scan resolves slot 5 lazily and clears the deferred bit.
        let prev_seq = pool.modified_sequence_number();
        let after_3d = pool.scan_populated_direct_ref_presynced(
            32,
            mask_3d,
            ctx.guest_tex_pool_barrier_gen(),
            mm.remap_generation(),
            &mm,
            &mut cache,
        );
        assert!(
            after_3d.iter().any(|&(slot, _)| slot == 5),
            "3D scan must lazily resolve deferred slot 5"
        );
        assert_eq!(pool.direct_deferred_targets_mask & mask_3d, 0);
        let mut deltas = Vec::new();
        assert!(pool.direct_delta_since(prev_seq, &mut deltas));
        assert!(deltas.contains(&5));

        // 3) Overwriting a CPU-dirty, non-GPU-modified sole-ref slot lifts it into
        //    AutoDeleteCache while leaving tracking dirty instead of destroying it.
        let tex2 = pool.get_cached_texture(2).cloned().expect("slot 2 texture");
        assert!(!tex2.is_gpu_modified());
        pm.write_tracked_resource(PA_BASE + 0x1000, &[0xAB; 16]);
        assert!(tex2.has_tracking_dirty_fast());
        pm.write(
            POOL + 2 * 0x20,
            &encode(desc_with_target(VA_BASE + 0x8000, 1)),
        );
        ctx.advance_sequence();
        let _ = pool.check_modified(&mut cache);
        assert!(
            !tex2.is_disposed(),
            "CPU-dirty non-GPU-modified texture must be lifted instead of destroyed"
        );
        assert!(
            tex2.cache_node().is_some(),
            "lifted CPU-dirty texture must live in AutoDeleteCache"
        );
        assert!(
            tex2.has_tracking_dirty_fast(),
            "CPU tracking must remain dirty so next bind synchronizes in-place"
        );
    }

    #[test]
    fn direct_deferred_slots_isolate_target_groups_without_redirtying_bitmap() {
        use super::TexturePool;
        use crate::engine::test_utils::MockRenderer;
        use crate::gpu_context::GpuContext;
        use crate::graphics_config::GraphicsConfig;
        use crate::image::texture_cache::TextureCache;
        use crate::memory::physical_memory::tests::make_test_physical_memory;
        use crate::memory::{MemoryManager, PteKind};
        use ryujinx_common::configuration::DirtyHacks;
        use std::sync::Arc;

        const POOL: u64 = 0x1000;
        const PA_BASE: u64 = 0x2_0000;
        const VA_BASE: u64 = 0x1000_0000;

        let ctx = Arc::new(GpuContext::new(
            MockRenderer,
            GraphicsConfig::default(),
            DirtyHacks::default(),
        ));
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x20_0000));
        let mm = MemoryManager::new(Box::new(Arc::clone(&pm)));
        mm.map(PA_BASE, VA_BASE, 0x8_0000, PteKind::Pitch);
        let mut cache = TextureCache::new(Arc::clone(&ctx), Arc::clone(&pm));
        let mut pool = TexturePool::new(Arc::clone(&ctx), Arc::clone(&pm), POOL, 63);

        // `target_kind`: 1 = Texture2D, 2 = Texture3D, 6 = TextureBuffer.
        let desc_with_target = |va: u64, target_kind: u32| TextureDescriptor {
            word0: 0x08 | (2 << 7) | (2 << 10) | (2 << 13) | (2 << 16),
            word1: va as u32,
            word2: ((va >> 32) as u32) | if target_kind == 6 { 0 } else { 3 << 21 },
            word4: 7 | (target_kind << 23),
            word5: 7,
            ..make_descriptor()
        };
        let encode =
            |d: TextureDescriptor| super::descriptor_words(&d).map(u64::to_le_bytes).concat();

        let mask_2d = super::direct_wanted_mask_for_array(Target::Texture2D);
        let mask_3d = super::direct_wanted_mask_for_array(Target::Texture3D);
        let mask_tbo = super::direct_wanted_mask_for_array(Target::TextureBuffer);

        // Register 2D, 3D, and TextureBuffer as wanted targets.
        pm.write(POOL + 0x20, &encode(desc_with_target(VA_BASE + 0x1000, 1)));
        ctx.advance_sequence();
        let _ = pool.scan_populated_direct_ref(32, mask_2d, &mm, &mut cache);
        let _ = pool.scan_populated_direct_ref(32, mask_3d, &mm, &mut cache);
        let _ = pool.scan_populated_direct_ref(32, mask_tbo, &mm, &mut cache);

        // Write a 3D descriptor (slot 5) and a TextureBuffer descriptor (slot 7)
        // on the SAME 512B subpage, then run a 2D-only scan.
        pm.write(
            POOL + 5 * 0x20,
            &encode(desc_with_target(VA_BASE + 0x4000, 2)),
        );
        pm.write(
            POOL + 7 * 0x20,
            &encode(desc_with_target(VA_BASE + 0x8000, 6)),
        );
        ctx.advance_sequence();
        let _ = pool.check_modified(&mut cache);
        let _ = pool.scan_populated_direct_ref_presynced(
            32,
            mask_2d,
            ctx.guest_tex_pool_barrier_gen(),
            mm.remap_generation(),
            &mm,
            &mut cache,
        );
        // Deferred slots MUST NOT be written back into `direct_dirty_bitmap`!
        assert!(!pool.direct_dirty_any);
        assert_eq!(pool.direct_dirty_slots_vec(), Vec::<usize>::new());
        assert_eq!(pool.direct_deferred_slots[1], vec![5]);
        assert_eq!(pool.direct_deferred_slots[2], vec![7]);
        assert_ne!(pool.direct_deferred_targets_mask & mask_3d, 0);
        assert_ne!(pool.direct_deferred_targets_mask & mask_tbo, 0);

        // Mutating a sibling slot (slot 6, 2D) on the SAME 512B subpage MUST NOT
        // re-dirty unchanged deferred slots 5 and 7 in `direct_dirty_bitmap`.
        pm.write(
            POOL + 6 * 0x20,
            &encode(desc_with_target(VA_BASE + 0xC000, 1)),
        );
        ctx.advance_sequence();
        let _ = pool.check_modified(&mut cache);
        assert_eq!(
            pool.direct_dirty_slots_vec(),
            vec![6],
            "sibling 512B write must not re-dirty deferred 3D/TBO slots"
        );

        // Scanning 2D resolves slot 6 while leaving 3D/TBO deferred untouched.
        let _ = pool.scan_populated_direct_ref_presynced(
            32,
            mask_2d,
            ctx.guest_tex_pool_barrier_gen(),
            mm.remap_generation(),
            &mm,
            &mut cache,
        );
        assert!(!pool.direct_dirty_any);
        assert!(pool.get_cached_texture(6).is_some());
        assert!(pool.get_cached_texture(5).is_none());
        assert!(pool.get_cached_texture(7).is_none());

        // Scanning 3D drains ONLY group 1 (slot 5) and leaves group 2 (slot 7) deferred.
        let _ = pool.scan_populated_direct_ref_presynced(
            32,
            mask_3d,
            ctx.guest_tex_pool_barrier_gen(),
            mm.remap_generation(),
            &mm,
            &mut cache,
        );
        assert!(pool.get_cached_texture(5).is_some());
        assert!(pool.get_cached_texture(7).is_none());
        assert_eq!(pool.direct_deferred_targets_mask & mask_3d, 0);
        assert_ne!(pool.direct_deferred_targets_mask & mask_tbo, 0);
        assert_eq!(pool.direct_deferred_slots[2], vec![7]);

        // Scanning TBO drains group 2 (slot 7) and clears the remaining deferred mask.
        let _ = pool.scan_populated_direct_ref_presynced(
            32,
            mask_tbo,
            ctx.guest_tex_pool_barrier_gen(),
            mm.remap_generation(),
            &mm,
            &mut cache,
        );
        assert!(pool.get_cached_texture(7).is_some());
        assert_eq!(pool.direct_deferred_targets_mask, 0);
    }
}
