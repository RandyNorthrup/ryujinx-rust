// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! GPU cached texture.
//!
//! Corresponds to C# `Ryujinx.Graphics.Gpu.Image.Texture`.
//!
//! A `Texture` wraps a host GPU texture and manages guest-to-host memory
//! synchronization, scaling, view management, and reference counting.
//!
//! # Ownership model
//!
//! In Rust, `Texture` is held behind `Arc` since multiple systems
//! reference it (TexturePool, TextureCache, views, TextureGroup).
//! Interior mutability is provided through `RwLock` on mutable state.
//!
//! # Incomplete
//!
//! Methods that depend on `TextureGroup`, `TextureCache`, and `TexturePool`
//! are documented but not yet implemented. Those types have a circular
//! dependency with `Texture` that must be resolved together.

use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering};
use std::sync::{Arc, Weak};

/// Monotonic generation bumped whenever any texture's guest memory is written
/// or a deferred GPU-to-GPU alias copy is queued. Lets `TextureBindingsManager`
/// skip scanning hundreds of clean bindless textures on every draw in O(1).
static GLOBAL_TEXTURE_DIRTY_GEN: AtomicU64 = AtomicU64::new(1);

/// Monotonic generation bumped ONLY when a texture exposed in a direct-from-pool
/// bindless array is dirtied or receives a deferred copy, so unrelated render
/// target / single-texture writes never trigger O(3,600) bindless array scans.
static GLOBAL_DIRECT_BINDLESS_DIRTY_GEN: AtomicU64 = AtomicU64::new(1);

/// Monotonic generation bumped whenever any texture is disposed, unmapped,
/// removed from pools, or swaps its host storage handle.
static GLOBAL_TEXTURE_INVALIDATE_GEN: AtomicU64 = AtomicU64::new(1);

/// Read the current global texture dirty generation.
#[inline]
#[must_use]
pub(crate) fn global_texture_dirty_gen() -> u64 {
    GLOBAL_TEXTURE_DIRTY_GEN.load(Ordering::Acquire)
}

/// Bump the global texture dirty generation (called on CPU page writes or
/// deferred slice copies).
#[inline]
pub(crate) fn bump_global_texture_dirty_gen() {
    GLOBAL_TEXTURE_DIRTY_GEN.fetch_add(1, Ordering::Release);
}

/// Read the current direct-bindless texture dirty generation.
#[inline]
#[must_use]
pub(crate) fn global_direct_bindless_dirty_gen() -> u64 {
    GLOBAL_DIRECT_BINDLESS_DIRTY_GEN.load(Ordering::Acquire)
}

/// Bump the direct-bindless texture dirty generation.
#[inline]
pub(crate) fn bump_global_direct_bindless_dirty_gen() {
    GLOBAL_DIRECT_BINDLESS_DIRTY_GEN.fetch_add(1, Ordering::Release);
}

#[derive(Default)]
struct DiagTexUploadStats {
    total_calls: u64,
    total_bytes: u64,
    total_ns: u64,
    by_key: std::collections::HashMap<(u64, i32, i32, i32, i32, bool, Format), (u64, u64, u64)>,
}

#[allow(clippy::too_many_arguments)]
fn record_diag_texture_upload(
    addr: u64,
    width: i32,
    height: i32,
    layers: i32,
    levels: i32,
    linear: bool,
    format: Format,
    bytes: u64,
    ns: u64,
) {
    static STATS: std::sync::OnceLock<Mutex<DiagTexUploadStats>> = std::sync::OnceLock::new();
    let lock = STATS.get_or_init(|| Mutex::new(DiagTexUploadStats::default()));
    let mut s = lock.lock();
    s.total_calls += 1;
    s.total_bytes = s.total_bytes.saturating_add(bytes);
    s.total_ns = s.total_ns.saturating_add(ns);
    let entry = s
        .by_key
        .entry((addr, width, height, layers, levels, linear, format))
        .or_insert((0, 0, 0));
    entry.0 += 1;
    entry.1 = entry.1.saturating_add(bytes);
    entry.2 = entry.2.saturating_add(ns);
    if s.total_calls % 500 == 0 || ns > 50_000_000 {
        let mut top: Vec<_> = s.by_key.iter().map(|(&k, &v)| (k, v)).collect();
        top.sort_unstable_by_key(|a| std::cmp::Reverse(a.1.2));
        let top_s: Vec<String> = top
            .into_iter()
            .take(5)
            .map(|((a, w, h, ly, lv, lin, f), (c, b, t))| {
                format!(
                    "{a:#x}({w}x{h}x{ly}m{lv} {} {f:?}):{c}x/{:.1}MiB/{:.1}ms",
                    if lin { "lin" } else { "bl" },
                    b as f64 / (1024.0 * 1024.0),
                    t as f64 / 1e6,
                )
            })
            .collect();
        eprintln!(
            "[diag-tup] calls={} total={:.1}MiB {:.1}ms | top=[{}]",
            s.total_calls,
            s.total_bytes as f64 / (1024.0 * 1024.0),
            s.total_ns as f64 / 1e6,
            top_s.join(", "),
        );
    }
}

/// Read the current global texture invalidation generation.
#[inline]
#[must_use]
pub(crate) fn global_texture_invalidate_gen() -> u64 {
    GLOBAL_TEXTURE_INVALIDATE_GEN.load(Ordering::Acquire)
}

/// Bump the global texture invalidation generation (called on disposal,
/// pool removal, or host texture replacement).
#[inline]
pub(crate) fn bump_global_texture_invalidate_gen() {
    GLOBAL_TEXTURE_INVALIDATE_GEN.fetch_add(1, Ordering::Release);
}

use parking_lot::{MappedRwLockReadGuard, Mutex, RwLock, RwLockReadGuard};
use ryujinx_graphics_gal::Texture as _;
use ryujinx_graphics_gal::{
    BufferAccess, BufferHandle, BufferRange, Capabilities, Extents2D, Format, Renderer, Target,
    TextureCreateInfo,
};
use ryujinx_graphics_texture::decoders::{astc, bc6, bc7, bcn, etc2};
use ryujinx_graphics_texture::layout_converter::{
    convert_block_linear_to_linear_multilevel_with_order, convert_linear_strided_to_linear,
    convert_linear_to_block_linear_multilevel_with_order, convert_linear_to_linear_strided,
};
use ryujinx_graphics_texture::pixel_converter::{
    convert_a1b5g5r5_to_r8g8b8a8, convert_b5g5r5a1_to_r8g8b8a8, convert_b5g6r5_to_r8g8b8a8,
    convert_multilevel, convert_r4g4_to_r4g4b4a4, convert_r4g4b4a4_to_r8g8b8a8,
    convert_r5g5b5_to_r8g8b8a8, convert_r5g6b5_to_r8g8b8a8,
};
use ryujinx_graphics_texture::size_info::SizeInfo;
use ryujinx_memory::range::MultiRange;

use crate::gpu_context::GpuContext;
use crate::image::host_data_cache::{self, HostDataKey};
use crate::image::lru_list::NodeId;
use crate::image::texture_compatibility;
use crate::image::texture_create_info_factory::get_create_info_with_recompression;
use crate::image::texture_group::TextureGroup;
use crate::image::texture_group_handle::{
    FLUSH_BALANCE_INCREMENT, FLUSH_BALANCE_MAX, FLUSH_BALANCE_MIN, FLUSH_BALANCE_THRESHOLD,
    FLUSH_BALANCE_WRITE_COST,
};
use crate::image::{
    TextureInfo, TextureMatchQuality, TextureScaleMode, TextureSearchFlags,
    TextureViewCompatibility,
};
use crate::memory::{PTE_UNMAPPED, PhysicalMemory};
use crate::synchronization::HostSyncFlags;
use crate::synchronization::SyncActionHandler;

// -- Constants --

/// Number of memory updates before switching to byte-by-byte comparison.
#[allow(dead_code)]
const BYTE_COMPARISON_SWITCH_THRESHOLD: i32 = 4;

/// Weight added per scaled `SetData` call.
#[allow(dead_code)]
const SCALED_SET_WEIGHT: i32 = 10;

/// Threshold above which texture gets blacklisted from scaling.
#[allow(dead_code)]
const SCALED_SET_THRESHOLD: i32 = 30;

/// Minimum mip levels to enable forced anisotropy.
const MIN_LEVELS_FOR_FORCE_ANISOTROPY: i32 = 5;

// -- Host-incompatible format conversion --

/// Parameters describing a deswizzled mip level for host-format conversion.
///
/// All dimensions are for the single mip `level` already selected by
/// [`Texture::convert_to_host_compatible_format`]; `slice_depth` is the depth of
/// the region being converted (1 for a single slice).
struct HostFormatConversion {
    format: Format,
    target: Target,
    block_width: i32,
    block_height: i32,
    width: i32,
    height: i32,
    slice_depth: i32,
    levels: i32,
    layers: i32,
}

/// Decodes/converts deswizzled `linear` texel data whose `format` the host GPU
/// cannot sample natively, into the uncompressed format that
/// [`texture_compatibility::to_host_compatible_format`] selects for the host
/// texture. Formats the host supports pass through unchanged.
///
/// Faithful port of the format-conversion tail of C#
/// `Texture.ConvertToHostCompatibleFormat`: ASTC / ETC2 / `BCn` are CPU-decoded,
/// and the narrow packed formats (R4G4, R5G6B5, …) are expanded via the pixel
/// converters. Branch order and conditions mirror the C# `else if` chain (the
/// format sets are disjoint, so each branch's early return is equivalent).
/// Returns `true` if `convert_host_incompatible_format` must transform `format`
/// on the CPU before handing bytes to the host backend.
#[inline]
pub(crate) fn needs_host_tile_conversion(
    format: Format,
    target: Target,
    caps: &Capabilities,
) -> bool {
    needs_host_format_conversion(format, target, caps)
}

pub(crate) fn convert_host_tile_if_needed(
    linear: Vec<u8>,
    info: &TextureInfo,
    width: i32,
    height: i32,
    caps: &Capabilities,
    enable_texture_recompression: bool,
) -> Vec<u8> {
    convert_host_incompatible_format(
        linear,
        &HostFormatConversion {
            format: info.format_info.format,
            target: info.target,
            block_width: i32::from(info.format_info.block_width),
            block_height: i32::from(info.format_info.block_height),
            width,
            height,
            slice_depth: 1,
            levels: 1,
            layers: 1,
        },
        caps,
        enable_texture_recompression,
    )
}

#[inline]
fn needs_host_format_conversion(format: Format, target: Target, caps: &Capabilities) -> bool {
    if !caps.supports_astc_compression && format.is_astc() {
        return true;
    }
    if !caps.supports_etc2_compression && format.is_etc2() {
        return true;
    }
    if !texture_compatibility::host_supports_bc_format(format, target, caps) {
        return true;
    }
    if !caps.supports_r4g4_format && format == Format::R4G4Unorm {
        return true;
    }
    if format == Format::R4G4B4A4Unorm && !caps.supports_r4g4b4a4_format {
        return true;
    }
    if format != Format::R4G4B4A4Unorm
        && !caps.supports_5bit_component_format
        && format.is_16_bit_packed()
    {
        return true;
    }
    false
}

fn convert_host_incompatible_format(
    linear: Vec<u8>,
    params: &HostFormatConversion,
    caps: &Capabilities,
    enable_texture_recompression: bool,
) -> Vec<u8> {
    let HostFormatConversion {
        format,
        target,
        block_width,
        block_height,
        width,
        height,
        slice_depth,
        levels,
        layers,
    } = *params;

    // Decoder dimensions (all positive, >= 1).
    let w = width as usize;
    let h = height as usize;
    let d = slice_depth as usize;
    let lv = levels as usize;
    let ly = layers as usize;

    // ASTC is unsupported on essentially all desktop GPUs.
    if !caps.supports_astc_compression && format.is_astc() {
        let block = astc::BlockSize {
            width: block_width as usize,
            height: block_height as usize,
        };

        if texture_compatibility::can_recompress_astc_to_bc7(
            target,
            caps,
            enable_texture_recompression,
        ) {
            return astc::decode_to_bc7(&linear, block, w, h, d, lv, ly);
        }

        return astc::decode_to_rgba8(&linear, block, w, h, d, lv, ly).data;
    }

    // ETC2 is likewise unsupported on desktop GPUs.
    if !caps.supports_etc2_compression && format.is_etc2() {
        return match format {
            Format::Etc2RgbaSrgb | Format::Etc2RgbaUnorm => {
                etc2::decode_rgba(&linear, w, h, d, lv, ly)
            }
            Format::Etc2RgbPtaSrgb | Format::Etc2RgbPtaUnorm => {
                etc2::decode_pta(&linear, w, h, d, lv, ly)
            }
            // Etc2RgbSrgb | Etc2RgbUnorm
            _ => etc2::decode_rgb(&linear, w, h, d, lv, ly),
        };
    }

    // BC1..BC7 — e.g. BC4/BC5/BC6/BC7 are unsupported on 3D textures.
    if !texture_compatibility::host_supports_bc_format(format, target, caps) {
        match format {
            Format::Bc1RgbaSrgb | Format::Bc1RgbaUnorm => {
                return bcn::decode_bc1(&linear, w, h, d, lv, ly);
            }
            Format::Bc2Srgb | Format::Bc2Unorm => return bcn::decode_bc2(&linear, w, h, d, lv, ly),
            Format::Bc3Srgb | Format::Bc3Unorm => return bcn::decode_bc3(&linear, w, h, d, lv, ly),
            Format::Bc4Snorm | Format::Bc4Unorm => {
                return bcn::decode_bc4(&linear, w, h, d, lv, ly, format == Format::Bc4Snorm);
            }
            Format::Bc5Snorm | Format::Bc5Unorm => {
                return bcn::decode_bc5(&linear, w, h, d, lv, ly, format == Format::Bc5Snorm);
            }
            Format::Bc6HSfloat | Format::Bc6HUfloat => {
                return bc6::decode_bc6(&linear, w, h, d, lv, ly, format == Format::Bc6HSfloat);
            }
            Format::Bc7Srgb | Format::Bc7Unorm => return bc7::decode_bc7(&linear, w, h, d, lv, ly),
            _ => {}
        }
    }

    // R4G4 -> R4G4B4A4 (or R8G8B8A8 when even that is unsupported).
    let depth = slice_depth;
    if !caps.supports_r4g4_format && format == Format::R4G4Unorm {
        let converted = convert_multilevel(
            &linear,
            width,
            height,
            depth,
            levels,
            layers,
            1,
            convert_r4g4_to_r4g4b4a4,
        );
        return if caps.supports_r4g4b4a4_format {
            converted
        } else {
            convert_multilevel(
                &converted,
                width,
                height,
                depth,
                levels,
                layers,
                2,
                convert_r4g4b4a4_to_r8g8b8a8,
            )
        };
    }

    if format == Format::R4G4B4A4Unorm && !caps.supports_r4g4b4a4_format {
        return convert_multilevel(
            &linear,
            width,
            height,
            depth,
            levels,
            layers,
            2,
            convert_r4g4b4a4_to_r8g8b8a8,
        );
    }

    // Other 16-bit packed formats when the host lacks 5-bit component support.
    if format != Format::R4G4B4A4Unorm
        && !caps.supports_5bit_component_format
        && format.is_16_bit_packed()
    {
        match format {
            Format::R5G6B5Unorm => {
                return convert_multilevel(
                    &linear,
                    width,
                    height,
                    depth,
                    levels,
                    layers,
                    2,
                    convert_r5g6b5_to_r8g8b8a8,
                );
            }
            Format::B5G6R5Unorm => {
                return convert_multilevel(
                    &linear,
                    width,
                    height,
                    depth,
                    levels,
                    layers,
                    2,
                    convert_b5g6r5_to_r8g8b8a8,
                );
            }
            Format::R5G5B5X1Unorm | Format::R5G5B5A1Unorm => {
                let force_a = format == Format::R5G5B5X1Unorm;
                return convert_multilevel(
                    &linear,
                    width,
                    height,
                    depth,
                    levels,
                    layers,
                    2,
                    |d, w| convert_r5g5b5_to_r8g8b8a8(d, w, force_a),
                );
            }
            Format::B5G5R5A1Unorm => {
                return convert_multilevel(
                    &linear,
                    width,
                    height,
                    depth,
                    levels,
                    layers,
                    2,
                    convert_b5g5r5a1_to_r8g8b8a8,
                );
            }
            Format::A1B5G5R5Unorm => {
                return convert_multilevel(
                    &linear,
                    width,
                    height,
                    depth,
                    levels,
                    layers,
                    2,
                    convert_a1b5g5r5_to_r8g8b8a8,
                );
            }
            Format::R4G4B4A4Unorm => {
                return convert_multilevel(
                    &linear,
                    width,
                    height,
                    depth,
                    levels,
                    layers,
                    2,
                    convert_r4g4b4a4_to_r8g8b8a8,
                );
            }
            _ => {}
        }
    }

    linear
}

// -- Texture struct --

/// Mutable state of a texture (behind `RwLock`).
#[allow(dead_code)]
struct TextureState<R: Renderer> {
    /// Texture information.
    info: TextureInfo,
    /// Host texture handle.
    host_texture: Option<R::Texture>,
    /// Texture target.
    target: Target,
    /// Texture width.
    width: i32,
    /// Texture height.
    height: i32,
    /// Real texture depth.
    depth: i32,
    /// Layer count.
    layers: i32,
    /// Whether the texture can have anisotropic filtering forced.
    can_force_anisotropy: bool,
    /// Scale factor for resolution scaling.
    scale_factor: f32,
    /// Scale mode (Undesired, Scaled, Blacklisted).
    scale_mode: TextureScaleMode,
    /// Whether texture has been loaded with data.
    has_data: bool,
    /// Whether the texture data is potentially stale.
    dirty: bool,
    /// Count of synchronizations for ASTC byte comparison threshold.
    update_count: i32,
    /// Cached current data bytes (for ASTC byte comparison).
    current_data: Option<Vec<u8>>,
    /// Whether the modified flag is stale.
    modified_stale: bool,
    /// Score for scaled set-data blacklisting.
    scaled_set_score: i32,
    /// Host texture used for array-view target conversion.
    array_view_texture: Option<R::Texture>,
    /// Target of the array-view texture.
    array_view_target: Target,
    /// Host texture used for format-override view conversion (e.g. non-sRGB sampler
    /// sampling an sRGB texture descriptor).
    format_view_texture: Option<(Target, Format, R::Texture)>,
    /// Host texture used for flushing at 1x scale.
    flush_host_texture: Option<R::Texture>,
    /// Host texture used for set-data at 1x scale.
    set_host_texture: Option<R::Texture>,
    /// Whether the range has been partly/fully unmapped.
    changed_mapping: bool,
    /// Whether data must be flushed on any overlap.
    always_flush_on_overlap: bool,
    /// Increments when the host texture is swapped or removed from pools.
    invalidated_sequence: i32,
    /// If the most recent GPU write to this storage texture occurred through a
    /// format-reinterpreted child view (e.g. `R11G11B10Float` rendered over an
    /// `R16G16Float` backing image), records that view's guest format so scaled
    /// blits (`copy_slice_to`, `set_scale`, `flush`) reinterpret the raw bits in
    /// the written format instead of converting from the backing format.
    last_written_format: Option<Format>,
}

/// A bidirectional copy-dependency link from one slice of this storage texture
/// to a slice of another overlapping storage texture.
struct SliceCopyLink<R: Renderer> {
    self_layer: i32,
    self_level: i32,
    peer: Weak<Texture<R>>,
    peer_layer: i32,
    peer_level: i32,
}

/// A deferred GPU-to-GPU slice copy that must execute before this storage
/// texture is next used.
struct DeferredSliceCopy<R: Renderer> {
    dst_layer: i32,
    dst_level: i32,
    src: Weak<Texture<R>>,
    src_layer: i32,
    src_level: i32,
}

/// Copy-dependency state owned by a storage texture.
struct CopyDependencyState<R: Renderer> {
    links: Vec<SliceCopyLink<R>>,
    deferred: Vec<DeferredSliceCopy<R>>,
}

impl<R: Renderer> Default for CopyDependencyState<R> {
    fn default() -> Self {
        Self {
            links: Vec::new(),
            deferred: Vec::new(),
        }
    }
}

/// GPU-to-CPU linear texture readback state.
struct TextureReadbackState {
    /// Cached host-visible staging buffer populated on the GPU thread at sync time.
    flush_buffer: BufferHandle,
    /// Byte size of `flush_buffer`.
    flush_buffer_size: u64,
    /// Whether a [`TextureLinearReadbackSyncAction`] is currently queued with `GpuContext`.
    sync_action_registered: bool,
    /// Host sync number at which `flush_buffer` contains the latest GPU write.
    flushed_sync: u64,
    /// Balance of CPU reads to copies into `flush_buffer`, following the flush
    /// balance of texture group handles.
    flush_balance: i32,
}

impl TextureReadbackState {
    fn modify_flush_balance(&mut self, modifier: i32) {
        self.flush_balance =
            (self.flush_balance + modifier).clamp(FLUSH_BALANCE_MIN, FLUSH_BALANCE_MAX);
    }

    /// Whether the CPU reads the texture often enough to make its content
    /// available as soon as possible.
    const fn is_read_often(&self) -> bool {
        self.flush_balance - FLUSH_BALANCE_WRITE_COST > FLUSH_BALANCE_THRESHOLD
    }
}

impl Default for TextureReadbackState {
    fn default() -> Self {
        Self {
            flush_buffer: BufferHandle::NULL,
            flush_buffer_size: 0,
            sync_action_registered: false,
            flushed_sync: 0,
            // Linear textures are presumed to be used for readback initially.
            flush_balance: FLUSH_BALANCE_THRESHOLD + FLUSH_BALANCE_INCREMENT,
        }
    }
}

/// [`SyncActionHandler`] that copies a GPU-modified linear texture into its
/// host-visible staging buffer before a host sync and arms CPU read-fault
/// flushing on its memory tracking handles immediately after.
struct TextureLinearReadbackSyncAction<R: Renderer + 'static>(Weak<Texture<R>>);

impl<R: Renderer + 'static> SyncActionHandler for TextureLinearReadbackSyncAction<R> {
    fn sync_pre_action(&mut self, _syncpoint: bool) -> bool {
        let Some(tex) = self.0.upgrade() else {
            return true;
        };
        if tex.is_disposed() {
            return true;
        }
        tex.copy_linear_to_flush_buffer();
        // Retain for `sync_action` after `renderer.create_sync(...)`.
        false
    }

    fn sync_action(&mut self, _syncpoint: bool) -> bool {
        let Some(tex) = self.0.upgrade() else {
            return true;
        };
        let sync_num = tex.context.sync_number().wrapping_sub(1);
        let has_buf = {
            let mut rb = tex.readback.lock();
            rb.sync_action_registered = false;
            if rb.flush_buffer != BufferHandle::NULL && rb.flush_buffer_size > 0 {
                rb.flushed_sync = sync_num;
                true
            } else {
                false
            }
        };
        if has_buf && !tex.is_disposed() {
            tex.arm_linear_readback_action();
        }
        true
    }
}

/// A cached GPU texture.
///
/// Shared ownership via `Arc<Texture<R>>`. Call [`Texture::new`] or
/// `Texture::new_with_scale` to create instances.
#[allow(dead_code)]
pub struct Texture<R: Renderer> {
    // -- Immutable identity --
    /// GPU context.
    context: Arc<GpuContext<R>>,
    /// Physical memory manager.
    physical_memory: Arc<PhysicalMemory>,
    /// Size information (mip offsets, layer sizes).
    size_info: SizeInfo,
    /// Physical memory ranges.
    range: RwLock<MultiRange>,
    /// First layer (for views).
    first_layer: i32,
    /// First mip level (for views).
    first_level: i32,
    /// Immutable flag distinguishing a view texture from a root storage texture.
    is_view_texture: bool,
    /// Immutable flag caching `info.is_linear` at creation for lock-free fast-path checks.
    is_linear_hint: bool,
    /// Immutable flag caching `info.target == Target::TextureBuffer` at creation
    /// so binding commits classify slots without locking or copying `TextureInfo`.
    is_buffer_hint: bool,

    // -- Mutable state --
    state: RwLock<TextureState<R>>,

    // -- Reference counting --
    reference_count: AtomicI32,
    /// Set once `decrement_reference_count` reaches zero and releases host
    /// resources so stale cache/pool lookups never hand back a dead texture.
    disposed: AtomicBool,
    /// Lock-free dirty flag shared with this texture's [`TextureGroup`]; `false`
    /// means all CPU tracking handles are clean so `synchronize_memory` exits in ~1 ns.
    group_dirty: Arc<AtomicBool>,
    /// Lock-free mirror of `!copy_deps.deferred.is_empty()`.
    has_deferred_copies: Arc<AtomicBool>,
    /// Lock-free mirror of `!copy_deps.links.is_empty()` for root storage textures.
    has_copy_links: AtomicBool,
    /// Lock-free hint that `signal_modified()` has already marked this root
    /// storage texture's group GPU-modified since creation or last flush/clear.
    gpu_modified_fast: AtomicBool,

    // -- View hierarchy --
    /// Self weak reference (set on construction so `&self` methods can hand out
    /// weak handles to peers without raw pointers).
    self_weak: RwLock<Weak<Self>>,
    /// The storage (root) texture for this view. Points to self if not a view.
    view_storage: RwLock<*const Self>,
    /// Strong reference to the root storage texture when this texture is a view,
    /// guaranteeing the storage outlives its views and allowing group delegation.
    parent_storage: RwLock<Option<Arc<Self>>>,
    /// Child views of this texture.
    views: RwLock<Vec<Arc<Self>>>,

    // -- Pool ownership --
    /// Pool owners referencing this texture.
    pool_owners: RwLock<Vec<TexturePoolOwner>>,
    /// Whether a pool has ever owned this texture.
    had_pool_owner: RwLock<bool>,
    // -- TextureGroup --
    /// The texture group that tracks this storage's guest memory. Set by the
    /// texture cache after creation; remains `None` for view textures, which
    /// defer to their storage's group.
    group: RwLock<Option<Box<TextureGroup<R>>>>,
    /// Active modifying bind count on this storage texture (render targets).
    active_bind_count: AtomicI32,
    /// Bidirectional copy links and pending deferred copies with overlapping
    /// storage textures.
    copy_deps: Mutex<CopyDependencyState<R>>,
    /// GPU-to-CPU linear texture readback staging state.
    readback: Mutex<TextureReadbackState>,
    /// This texture's node in the `AutoDeleteCache` LRU list, if currently
    /// cached there (used for O(1) lift/removal).
    cache_node: RwLock<Option<NodeId>>,
    /// Actual host GPU allocation size in bytes (accounts for ASTC -> BC7/RGBA8
    /// format conversion, resolution scaling, and MSAA; `0` for views/buffers).
    host_memory_bytes: AtomicU64,
    /// Snapshot of the byte weight charged to `AutoDeleteCache::total_size` when
    /// added, preventing accounting drift if `set_scale` later reallocates.
    cached_accounting_bytes: AtomicU64,
    /// Last `GpuContext::sequence_number()` at which this texture was bound/used.
    last_used_seq: AtomicI32,
    /// Last `GpuContext::frame_number()` at which this texture was bound, lifted,
    /// presented, or sampled (immune to intra-frame `sequence_number` churn).
    last_used_frame: AtomicU64,
    /// Whether this texture uses a guest ASTC format (expensive CPU re-decode on
    /// hosts without native ASTC support).
    is_astc_format: bool,
    /// Whether this texture was exposed in a direct-from-pool bindless table
    /// (shared with its `TextureGroup` so dirty callbacks only bump the
    /// direct-bindless dirty generation when actually exposed).
    in_direct_bindless: Arc<AtomicBool>,
    /// Sparse virtual texture tile tracking state (`Some` only for native
    /// `SPARSE_BINDING | SPARSE_RESIDENCY` multi-GiB virtual textures).
    sparse_vt: Option<Mutex<super::sparse_virtual_texture::SparseVirtualTextureState>>,
    /// Lock-free GPU VA page-table generation stamp `(remap_gen, start_l0_gen, end_l0_gen)`
    /// captured right before `get_physical_regions`, enabling O(1) exact cache
    /// hits without re-walking thousands of 4 KiB PTEs on ring-buffer TIC binds.
    va_stamp_valid: AtomicBool,
    va_stamp_remap: AtomicU64,
    va_stamp_l0_start: AtomicU64,
    va_stamp_l0_end: AtomicU64,
    /// Whether ASTC data is re-encoded to BC7 for this texture. Fixed before the
    /// host texture is created and shared by its views, so that a decision made
    /// under VRAM pressure never applies to textures that already exist.
    recompress_astc: AtomicBool,
    /// Presented frame at which a 1x staging texture was last needed.
    staging_used_frame: AtomicU64,
    /// Whether `TextureCache` already tracks this texture for VRAM pressure
    /// eviction independently of the `AutoDeleteCache`.
    pressure_tracked: AtomicBool,
    /// Whether this texture was created to be sampled, with content from guest
    /// memory, rather than as a render target or copy destination.
    sampler_owned: AtomicBool,
}

impl<R: Renderer> Drop for Texture<R> {
    fn drop(&mut self) {
        let fb = self.readback.get_mut().flush_buffer;
        if fb != BufferHandle::NULL {
            self.context.renderer().delete_buffer(fb);
        }
    }
}

// SAFETY: The raw pointer in view_storage always points to a live Arc<Texture>
// and is only dereferenced while the view hierarchy is intact.
unsafe impl<R: Renderer> Send for Texture<R> {}
unsafe impl<R: Renderer> Sync for Texture<R> {}

/// Shared cross-thread invalidation queue owned by a [`TexturePool`](crate::image::texture_pool::TexturePool).
///
/// Mirrors the thread-safe side of C# `TexturePool.ForceRemove` (`pending_ids`)
/// and `TexturePool.QueueUpdateMapping` (`pending_remaps`):
/// `TextureCache::memory_unmapped_handler` and overlap eviction push pool slot
/// IDs here without needing exclusive access to the channel's
/// `TexturePoolCache`.
#[derive(Default)]
pub(crate) struct TexturePoolInvalidator {
    /// Slots whose texture must be dropped unconditionally.
    pending_ids: Mutex<Vec<i32>>,
    has_pending: AtomicBool,
    /// Slots whose GPU VA mapping may have changed and must be compared against
    /// the texture's physical range before deciding whether to drop it.
    pending_remaps: Mutex<Vec<i32>>,
    has_pending_remaps: AtomicBool,
}

impl TexturePoolInvalidator {
    /// Queue pool entry `id` for invalidation/re-resolution on next pool use.
    pub(crate) fn push(&self, id: i32) {
        self.pending_ids.lock().push(id);
        self.has_pending.store(true, Ordering::Release);
    }

    /// Fast-path lock-free check for pending invalidations.
    #[inline]
    pub(crate) fn has_pending(&self) -> bool {
        self.has_pending.load(Ordering::Acquire)
    }

    /// Drain all queued slot IDs.
    pub(crate) fn take_pending(&self) -> Vec<i32> {
        if !self.has_pending.swap(false, Ordering::AcqRel) {
            return Vec::new();
        }
        std::mem::take(&mut *self.pending_ids.lock())
    }

    /// Queue pool entry `id` for a mapping check on next pool use.
    pub(crate) fn push_remap(&self, id: i32) {
        self.pending_remaps.lock().push(id);
        self.has_pending_remaps.store(true, Ordering::Release);
    }

    /// Fast-path lock-free check for pending mapping checks.
    #[inline]
    pub(crate) fn has_pending_remaps(&self) -> bool {
        self.has_pending_remaps.load(Ordering::Acquire)
    }

    /// Drain all slot IDs queued for a mapping check.
    pub(crate) fn take_pending_remaps(&self) -> Vec<i32> {
        if !self.has_pending_remaps.swap(false, Ordering::AcqRel) {
            return Vec::new();
        }
        std::mem::take(&mut *self.pending_remaps.lock())
    }
}

/// Tracks which pool references this texture.
#[allow(dead_code)]
struct TexturePoolOwner {
    /// Pool address.
    pool_address: u64,
    /// Pool entry ID.
    id: i32,
    /// GPU virtual address of the pool reference.
    gpu_address: u64,
    /// Weak handle to the owning pool's invalidation queue.
    invalidator: Weak<TexturePoolInvalidator>,
}

impl<R: Renderer> Texture<R> {
    /// Creates a new texture (public constructor, scale = 1.0).
    pub fn new(
        context: Arc<GpuContext<R>>,
        physical_memory: Arc<PhysicalMemory>,
        info: TextureInfo,
        size_info: SizeInfo,
        range: MultiRange,
        scale_mode: TextureScaleMode,
    ) -> Arc<Self> {
        let depth = info.get_depth();
        let layers = info.get_layers();
        let can_force_aniso = can_texture_force_anisotropy(&info);
        let scale_factor = if scale_mode == TextureScaleMode::Scaled {
            context.effective_res_scale()
        } else {
            1.0
        };

        let recompress_astc = AtomicBool::new(context.config().enable_texture_recompression);
        let tex = Arc::new(Self {
            context,
            physical_memory,
            size_info,
            range: RwLock::new(range),
            first_layer: 0,
            first_level: 0,
            is_view_texture: false,
            is_linear_hint: info.is_linear,
            is_buffer_hint: info.target == Target::TextureBuffer,
            state: RwLock::new(TextureState {
                info,
                host_texture: None,
                target: info.target,
                width: info.width,
                height: info.height,
                depth,
                layers,
                can_force_anisotropy: can_force_aniso,
                scale_factor,
                scale_mode,
                has_data: false,
                dirty: true,
                update_count: 0,
                current_data: None,
                modified_stale: true,
                scaled_set_score: 0,
                array_view_texture: None,
                array_view_target: Target::Texture2D,
                format_view_texture: None,
                flush_host_texture: None,
                set_host_texture: None,
                changed_mapping: false,
                always_flush_on_overlap: false,
                invalidated_sequence: 0,
                last_written_format: None,
            }),
            reference_count: AtomicI32::new(0),
            disposed: AtomicBool::new(false),
            group_dirty: Arc::new(AtomicBool::new(true)),
            has_deferred_copies: Arc::new(AtomicBool::new(false)),
            has_copy_links: AtomicBool::new(false),
            gpu_modified_fast: AtomicBool::new(false),
            self_weak: RwLock::new(Weak::new()),
            view_storage: RwLock::new(std::ptr::null()),
            parent_storage: RwLock::new(None),
            views: RwLock::new(Vec::new()),
            pool_owners: RwLock::new(Vec::new()),
            had_pool_owner: RwLock::new(false),
            group: RwLock::new(None),
            active_bind_count: AtomicI32::new(0),
            copy_deps: Mutex::new(CopyDependencyState::default()),
            readback: Mutex::new(TextureReadbackState::default()),
            cache_node: RwLock::new(None),
            host_memory_bytes: AtomicU64::new(0),
            cached_accounting_bytes: AtomicU64::new(0),
            last_used_seq: AtomicI32::new(0),
            last_used_frame: AtomicU64::new(0),
            is_astc_format: info.format_info.format.is_astc(),
            in_direct_bindless: Arc::new(AtomicBool::new(false)),
            sparse_vt: None,
            va_stamp_valid: AtomicBool::new(false),
            va_stamp_remap: AtomicU64::new(0),
            va_stamp_l0_start: AtomicU64::new(0),
            va_stamp_l0_end: AtomicU64::new(0),
            recompress_astc,
            staging_used_frame: AtomicU64::new(0),
            pressure_tracked: AtomicBool::new(false),
            sampler_owned: AtomicBool::new(false),
        });

        // Self-referential: storage points to self.
        *tex.self_weak.write() = Arc::downgrade(&tex);
        *tex.view_storage.write() = Arc::as_ptr(&tex);

        tex
    }

    /// Creates a native sparse virtual texture backed by on-demand 64 KiB
    /// Vulkan sparse pages (`SPARSE_BINDING | SPARSE_RESIDENCY`), avoiding
    /// multi-GiB upfront host RAM/VRAM allocation.
    pub fn new_sparse(
        context: Arc<GpuContext<R>>,
        physical_memory: Arc<PhysicalMemory>,
        info: TextureInfo,
        size_info: SizeInfo,
    ) -> Arc<Self> {
        let depth = info.get_depth();
        let layers = info.get_layers();
        let can_force_aniso = can_texture_force_anisotropy(&info);
        let sparse_state = super::sparse_virtual_texture::SparseVirtualTextureState::new(
            info,
            &size_info,
            Arc::clone(&physical_memory),
        );

        let recompress_astc = AtomicBool::new(context.config().enable_texture_recompression);
        let tex = Arc::new(Self {
            context,
            physical_memory,
            size_info,
            range: RwLock::new(MultiRange::new(Vec::new())),
            first_layer: 0,
            first_level: 0,
            is_view_texture: false,
            is_linear_hint: info.is_linear,
            is_buffer_hint: info.target == Target::TextureBuffer,
            state: RwLock::new(TextureState {
                info,
                host_texture: None,
                target: info.target,
                width: info.width,
                height: info.height,
                depth,
                layers,
                can_force_anisotropy: can_force_aniso,
                scale_factor: 1.0,
                scale_mode: TextureScaleMode::Blacklisted,
                has_data: true,
                dirty: false,
                update_count: 0,
                current_data: None,
                modified_stale: false,
                scaled_set_score: 0,
                array_view_texture: None,
                array_view_target: Target::Texture2D,
                format_view_texture: None,
                flush_host_texture: None,
                set_host_texture: None,
                changed_mapping: false,
                always_flush_on_overlap: false,
                invalidated_sequence: 0,
                last_written_format: None,
            }),
            reference_count: AtomicI32::new(0),
            disposed: AtomicBool::new(false),
            group_dirty: Arc::new(AtomicBool::new(false)),
            has_deferred_copies: Arc::new(AtomicBool::new(false)),
            has_copy_links: AtomicBool::new(false),
            gpu_modified_fast: AtomicBool::new(false),
            self_weak: RwLock::new(Weak::new()),
            view_storage: RwLock::new(std::ptr::null()),
            parent_storage: RwLock::new(None),
            views: RwLock::new(Vec::new()),
            pool_owners: RwLock::new(Vec::new()),
            had_pool_owner: RwLock::new(false),
            group: RwLock::new(None),
            active_bind_count: AtomicI32::new(0),
            copy_deps: Mutex::new(CopyDependencyState::default()),
            readback: Mutex::new(TextureReadbackState::default()),
            cache_node: RwLock::new(None),
            host_memory_bytes: AtomicU64::new(0),
            cached_accounting_bytes: AtomicU64::new(0),
            last_used_seq: AtomicI32::new(0),
            last_used_frame: AtomicU64::new(0),
            is_astc_format: info.format_info.format.is_astc(),
            in_direct_bindless: Arc::new(AtomicBool::new(false)),
            sparse_vt: Some(Mutex::new(sparse_state)),
            va_stamp_valid: AtomicBool::new(false),
            va_stamp_remap: AtomicU64::new(0),
            va_stamp_l0_start: AtomicU64::new(0),
            va_stamp_l0_end: AtomicU64::new(0),
            recompress_astc,
            staging_used_frame: AtomicU64::new(0),
            pressure_tracked: AtomicBool::new(false),
            sampler_owned: AtomicBool::new(false),
        });

        *tex.self_weak.write() = Arc::downgrade(&tex);
        *tex.view_storage.write() = Arc::as_ptr(&tex);

        tex
    }

    /// Creates a view texture (private, used by `CreateView`).
    #[allow(dead_code)]
    fn new_view(
        context: Arc<GpuContext<R>>,
        physical_memory: Arc<PhysicalMemory>,
        info: TextureInfo,
        size_info: SizeInfo,
        range: MultiRange,
        first_layer: i32,
        first_level: i32,
        scale_factor: f32,
        scale_mode: TextureScaleMode,
        group_dirty: Arc<AtomicBool>,
        has_deferred_copies: Arc<AtomicBool>,
    ) -> Arc<Self> {
        let depth = info.get_depth();
        let layers = info.get_layers();
        let can_force_aniso = can_texture_force_anisotropy(&info);

        let recompress_astc = AtomicBool::new(context.config().enable_texture_recompression);
        let tex = Arc::new(Self {
            context,
            physical_memory,
            size_info,
            range: RwLock::new(range),
            first_layer,
            first_level,
            is_view_texture: true,
            is_linear_hint: info.is_linear,
            is_buffer_hint: info.target == Target::TextureBuffer,
            state: RwLock::new(TextureState {
                info,
                host_texture: None,
                target: info.target,
                width: info.width,
                height: info.height,
                depth,
                layers,
                can_force_anisotropy: can_force_aniso,
                scale_factor,
                scale_mode,
                has_data: false,
                dirty: true,
                update_count: 0,
                current_data: None,
                modified_stale: true,
                scaled_set_score: 0,
                array_view_texture: None,
                array_view_target: Target::Texture2D,
                format_view_texture: None,
                flush_host_texture: None,
                set_host_texture: None,
                changed_mapping: false,
                always_flush_on_overlap: false,
                invalidated_sequence: 0,
                last_written_format: None,
            }),
            reference_count: AtomicI32::new(0),
            disposed: AtomicBool::new(false),
            group_dirty,
            has_deferred_copies,
            has_copy_links: AtomicBool::new(false),
            gpu_modified_fast: AtomicBool::new(false),
            self_weak: RwLock::new(Weak::new()),
            view_storage: RwLock::new(std::ptr::null()),
            parent_storage: RwLock::new(None),
            views: RwLock::new(Vec::new()),
            pool_owners: RwLock::new(Vec::new()),
            had_pool_owner: RwLock::new(false),
            group: RwLock::new(None),
            active_bind_count: AtomicI32::new(0),
            copy_deps: Mutex::new(CopyDependencyState::default()),
            readback: Mutex::new(TextureReadbackState::default()),
            cache_node: RwLock::new(None),
            host_memory_bytes: AtomicU64::new(0),
            cached_accounting_bytes: AtomicU64::new(0),
            last_used_seq: AtomicI32::new(0),
            last_used_frame: AtomicU64::new(0),
            is_astc_format: info.format_info.format.is_astc(),
            in_direct_bindless: Arc::new(AtomicBool::new(false)),
            sparse_vt: None,
            va_stamp_valid: AtomicBool::new(false),
            va_stamp_remap: AtomicU64::new(0),
            va_stamp_l0_start: AtomicU64::new(0),
            va_stamp_l0_end: AtomicU64::new(0),
            recompress_astc,
            staging_used_frame: AtomicU64::new(0),
            pressure_tracked: AtomicBool::new(false),
            sampler_owned: AtomicBool::new(false),
        });

        *tex.self_weak.write() = Arc::downgrade(&tex);
        *tex.view_storage.write() = Arc::as_ptr(&tex);

        tex
    }

    // -- Accessors --

    /// Returns the texture format.
    pub fn format(&self) -> Format {
        self.state.read().info.format_info.format
    }

    /// Returns the texture target.
    pub fn target(&self) -> Target {
        self.state.read().target
    }

    /// Returns the texture width.
    pub fn width(&self) -> i32 {
        self.state.read().width
    }

    /// Returns the texture height.
    pub fn height(&self) -> i32 {
        self.state.read().height
    }

    /// Returns the texture info.
    pub fn info(&self) -> TextureInfo {
        self.state.read().info
    }

    /// Whether anisotropic filtering can be forced.
    pub fn can_force_anisotropy(&self) -> bool {
        self.state.read().can_force_anisotropy
    }

    /// Host scale factor.
    pub fn scale_factor(&self) -> f32 {
        self.state.read().scale_factor
    }

    /// Scale mode.
    pub fn scale_mode(&self) -> TextureScaleMode {
        self.state.read().scale_mode
    }

    /// Whether the texture range has been modified by unmapping.
    pub fn changed_mapping(&self) -> bool {
        self.state.read().changed_mapping
    }

    /// Whether data must always be flushed on overlap.
    pub fn always_flush_on_overlap(&self) -> bool {
        self.state.read().always_flush_on_overlap
    }

    /// Invalidated sequence number.
    pub fn invalidated_sequence(&self) -> i32 {
        self.state.read().invalidated_sequence
    }

    /// Physical memory ranges.
    pub fn range(&self) -> MultiRange {
        self.range.read().clone()
    }

    /// Whether this texture's physical `MultiRange` equals `range`, without
    /// cloning (heap-allocating) the stored range.
    #[inline]
    #[must_use]
    pub fn range_equals(&self, range: &MultiRange) -> bool {
        *self.range.read() == *range
    }

    /// Returns `true` if any sub-range in this texture's physical `MultiRange`
    /// is unmapped (`PTE_UNMAPPED`), without cloning the range.
    #[inline]
    #[must_use]
    pub fn is_partially_mapped(&self) -> bool {
        use ryujinx_memory::range::AddressRange as _;
        let guard = self.range.read();
        (0..guard.count()).any(|i| guard.get_sub_range(i).address() == crate::memory::PTE_UNMAPPED)
    }

    /// Records the GPU page-table mapping generation stamp captured before
    /// computing this texture's physical `MultiRange`.
    #[inline]
    pub fn set_va_mapping_stamp(&self, stamp: (u64, u64, u64)) {
        self.va_stamp_remap.store(stamp.0, Ordering::Relaxed);
        self.va_stamp_l0_start.store(stamp.1, Ordering::Relaxed);
        self.va_stamp_l0_end.store(stamp.2, Ordering::Relaxed);
        self.va_stamp_valid.store(true, Ordering::Release);
    }

    /// Clears `changed_mapping` after a caller compared the live GPU page table
    /// at this texture's `gpu_address` with its physical range and found them
    /// equal, making the texture eligible for the O(1) lookup path again.
    ///
    /// Safe against a concurrent unmap: that thread bumps the page-table
    /// generations after this point (so any stamp recorded here stops matching)
    /// and then sets `changed_mapping` again from [`Self::update_pool_mappings`].
    pub(crate) fn note_mapping_verified(&self) {
        if self.changed_mapping() {
            self.state.write().changed_mapping = false;
        }
    }

    /// Returns `true` if `memory_manager`'s GPU VA page-table mapping over this
    /// texture's `[gpu_address, gpu_address + size)` is guaranteed unchanged
    /// since [`set_va_mapping_stamp`](Self::set_va_mapping_stamp) was recorded.
    #[inline]
    #[must_use]
    pub fn is_va_mapping_unchanged(&self, memory_manager: &crate::memory::MemoryManager) -> bool {
        if !self.va_stamp_valid.load(Ordering::Acquire) {
            return false;
        }
        let stamp = (
            self.va_stamp_remap.load(Ordering::Relaxed),
            self.va_stamp_l0_start.load(Ordering::Relaxed),
            self.va_stamp_l0_end.load(Ordering::Relaxed),
        );
        memory_manager.is_va_mapping_unchanged(self.info().gpu_address, self.size(), stamp)
    }

    /// Layer size in bytes.
    pub const fn layer_size(&self) -> i32 {
        self.size_info.layer_size
    }

    /// Total texture size in bytes (exact 64-bit size for multi-GiB sparse textures).
    pub const fn size(&self) -> u64 {
        self.size_info.total_size_u64
    }

    /// Actual host GPU backing allocation size in bytes (`0` for views,
    /// buffer textures, or before host allocation).
    #[inline]
    #[must_use]
    pub fn host_memory_size(&self) -> u64 {
        self.host_memory_bytes.load(Ordering::Acquire)
    }

    /// Byte size used for VRAM cache accounting: prefers the real host GPU
    /// allocation size (capturing ASTC expansion/BC7 compression and scaling)
    /// and falls back to guest [`Self::size`] when no host image exists yet.
    #[inline]
    #[must_use]
    pub fn cache_accounting_size(&self) -> u64 {
        // Buffer textures are views over `BufferCache` storage and own no memory.
        if self.is_view_texture || self.is_buffer_hint || self.is_sparse_virtual() {
            return 0;
        }
        let host = self.host_memory_bytes.load(Ordering::Acquire);
        if host > 0 { host } else { self.size() }
    }

    #[inline]
    pub(crate) fn set_cached_accounting_size(&self, bytes: u64) {
        self.cached_accounting_bytes.store(bytes, Ordering::Release);
    }

    #[inline]
    pub(crate) fn take_cached_accounting_size(&self) -> u64 {
        self.cached_accounting_bytes.swap(0, Ordering::AcqRel)
    }

    /// Stamp the GPU sequence number at which this texture was last used.
    #[inline]
    pub fn touch_used_seq(&self, seq: i32) {
        if self.last_used_seq.load(Ordering::Relaxed) != seq {
            self.last_used_seq.store(seq, Ordering::Relaxed);
        }
    }

    /// Last GPU sequence number at which this texture was bound/used.
    #[inline]
    #[must_use]
    pub fn last_used_seq(&self) -> i32 {
        self.last_used_seq.load(Ordering::Relaxed)
    }

    /// Stamp the presented frame number at which this texture was last used.
    ///
    /// Using a view also stamps its root storage: only storage textures are
    /// tracked by the VRAM budgets, and they must not look idle while sampled
    /// exclusively through views.
    #[inline]
    pub fn touch_used_frame(&self, frame: u64) {
        if self.last_used_frame.load(Ordering::Relaxed) != frame {
            self.last_used_frame.store(frame, Ordering::Relaxed);
            if self.is_view_texture {
                if let Some(storage) = self.parent_storage.read().as_ref() {
                    storage.last_used_frame.store(frame, Ordering::Relaxed);
                }
            }
        }
    }

    /// Last presented frame number at which this texture was bound/lifted/sampled.
    #[inline]
    #[must_use]
    pub fn last_used_frame(&self) -> u64 {
        self.last_used_frame.load(Ordering::Relaxed)
    }

    /// Returns `true` if this texture uses a guest ASTC compressed format.
    #[inline]
    #[must_use]
    pub const fn is_astc(&self) -> bool {
        self.is_astc_format
    }

    /// Whether ASTC data of this texture is re-encoded to BC7 for the host.
    #[inline]
    #[must_use]
    pub fn recompresses_astc(&self) -> bool {
        self.recompress_astc.load(Ordering::Relaxed)
    }

    /// Choose whether ASTC data of this texture is re-encoded to BC7. Has to be
    /// called before the host texture is created, whose format depends on it.
    pub(crate) fn set_recompress_astc(&self, recompress: bool) {
        debug_assert!(!self.host_texture_present());
        self.recompress_astc.store(recompress, Ordering::Relaxed);
    }

    /// Mark this texture as tracked for VRAM pressure eviction, or not. Returns
    /// the previous state.
    pub(crate) fn set_pressure_tracked(&self, tracked: bool) -> bool {
        self.pressure_tracked.swap(tracked, Ordering::Relaxed)
    }

    /// Mark this texture as created for sampling.
    pub(crate) fn mark_sampler_owned(&self) {
        self.sampler_owned.store(true, Ordering::Relaxed);
    }

    /// Whether this texture was created for sampling.
    #[must_use]
    pub(crate) fn is_sampler_owned(&self) -> bool {
        self.sampler_owned.load(Ordering::Relaxed)
    }

    /// Whether the current content could be loaded again from guest memory after
    /// [`Self::flush_if_modified`], so that dropping the host texture loses nothing.
    #[must_use]
    pub fn is_restorable(&self) -> bool {
        let info = self.info();
        if !texture_compatibility::can_texture_flush(
            &info,
            self.context.capabilities(),
            self.recompresses_astc(),
        ) {
            return false;
        }
        // A pending copy clears the modified flag of every slice, including those
        // it does not overwrite.
        if self.has_deferred_copies() && info.get_slices() * info.levels > 1 {
            return false;
        }
        // GPU data is not flushed over newer CPU writes, not even next to them.
        !(self.is_gpu_modified() && self.check_modified(false))
    }

    /// Returns `true` if this is a `Target::TextureBuffer` texture (lock-free).
    #[inline]
    #[must_use]
    pub const fn is_buffer_texture(&self) -> bool {
        self.is_buffer_hint
    }

    /// Reads `(scale_factor, invalidated_sequence)` under a single lock.
    #[inline]
    #[must_use]
    pub(crate) fn binding_state(&self) -> (f32, i32) {
        let state = self.state.read();
        (state.scale_factor, state.invalidated_sequence)
    }

    /// Mark this texture (and its root storage, if a view) as referenced by a
    /// direct-from-pool bindless table.
    #[inline]
    pub fn mark_direct_bindless(&self) {
        if !self.in_direct_bindless.load(Ordering::Relaxed) {
            self.in_direct_bindless.store(true, Ordering::Release);
            if self.is_view_texture {
                if let Some(storage) = self.parent_storage.read().as_ref() {
                    storage.in_direct_bindless.store(true, Ordering::Release);
                }
            }
        }
    }

    /// Whether this texture is referenced by a direct-from-pool bindless table.
    #[inline]
    #[must_use]
    pub fn is_direct_bindless(&self) -> bool {
        self.in_direct_bindless.load(Ordering::Acquire)
    }

    /// Whether this texture is managed as a native sparse virtual texture.
    #[inline]
    #[must_use]
    pub const fn is_sparse_virtual(&self) -> bool {
        self.sparse_vt.is_some()
    }

    /// Synchronize any newly mapped, remapped, DMA-written, GPU-alias-modified,
    /// or CPU-written sparse tiles into the backing Vulkan sparse image in place.
    pub fn sync_sparse(
        &self,
        memory_manager: &crate::memory::MemoryManager,
        gpu_mod_pas: &[(u64, u64)],
        flush_pa_range: &mut impl FnMut(u64, u64),
    ) {
        let Some(ref sparse_mtx) = self.sparse_vt else {
            return;
        };
        let enable_recompression = self.recompresses_astc();
        let uploads = {
            let mut sparse = sparse_mtx.lock();
            sparse.sync(
                memory_manager,
                self.context.capabilities(),
                enable_recompression,
                gpu_mod_pas,
                flush_pa_range,
            )
        };
        if !uploads.is_empty() {
            let state = self.state.read();
            if let Some(ref host) = state.host_texture {
                host.upload_sparse_regions(uploads);
            }
        }
    }

    /// Record a DMA write over `[gpu_va, gpu_va + size)` if it overlaps this
    /// sparse virtual texture's GPU VA span.
    pub fn mark_sparse_va_dirty(&self, gpu_va: u64, size: u64) {
        if let Some(ref sparse_mtx) = self.sparse_vt {
            sparse_mtx.lock().mark_dma_va_dirty(gpu_va, size);
        }
    }

    /// Return `(gpu_va, pa)` pairs for mapped contiguous 64 KiB pages of a sparse texture.
    pub fn sparse_mapped_pas(&self) -> Vec<(u64, u64)> {
        self.sparse_vt
            .as_ref()
            .map_or_else(Vec::new, |m| m.lock().mapped_page_pas())
    }

    /// Whether this is a view (has a different storage texture).
    pub fn is_view(&self) -> bool {
        let storage = *self.view_storage.read();
        !std::ptr::eq(storage, std::ptr::from_ref(self))
    }

    /// Whether this texture has child views.
    pub fn has_views(&self) -> bool {
        !self.views.read().is_empty()
    }

    /// First layer offset for view textures.
    pub const fn first_layer(&self) -> i32 {
        self.first_layer
    }

    /// First mip level offset for view textures.
    pub const fn first_level(&self) -> i32 {
        self.first_level
    }

    /// Whether a pool has ever owned this texture.
    pub fn had_pool_owner(&self) -> bool {
        *self.had_pool_owner.read()
    }

    /// Reference to the GPU context.
    pub const fn context(&self) -> &Arc<GpuContext<R>> {
        &self.context
    }

    /// Reference to the host texture.
    pub fn host_texture(&self) -> Option<R::Texture>
    where
        R::Texture: Clone,
    {
        self.state.read().host_texture.clone()
    }

    /// Whether a host (backend) texture has been allocated. Does not require
    /// `R::Texture: Clone` (unlike [`host_texture`](Self::host_texture)).
    pub fn host_texture_present(&self) -> bool {
        self.state.read().host_texture.is_some()
    }

    /// [`Self::invalidated_sequence`] of the current host texture, or `None` if
    /// there is no host texture.
    #[must_use]
    pub fn host_texture_sequence(&self) -> Option<i32> {
        let state = self.state.read();
        state
            .host_texture
            .is_some()
            .then_some(state.invalidated_sequence)
    }

    /// Run `f` with a reference to the host texture (or `None` if not yet
    /// allocated), holding the state read-lock for the call. This is how the
    /// binding layer passes the host texture to the backend pipeline without
    /// requiring `R::Texture: Clone` (the host texture is owned by the cache).
    pub fn with_host_texture<T>(&self, f: impl FnOnce(Option<&R::Texture>) -> T) -> T {
        let state = self.state.read();
        f(state.host_texture.as_ref())
    }

    /// Run `f` with a host texture view matching `target`, creating and caching
    /// an array/non-array view when `target` differs from this texture's target
    /// but has compatible dimensionality (e.g. `Texture2D` <-> `Texture2DArray`,
    /// `Cubemap` <-> `CubemapArray`). Mirrors C# `Texture.GetTargetTexture`.
    pub fn with_target_host_texture<T>(
        &self,
        target: Target,
        f: impl FnOnce(Option<&R::Texture>) -> T,
    ) -> T {
        {
            let state = self.state.read();
            if state.target == target {
                return f(state.host_texture.as_ref());
            }
            if state.array_view_texture.is_some() && state.array_view_target == target {
                return f(state.array_view_texture.as_ref());
            }
            if state.host_texture.is_none()
                || !Self::is_same_dimensions_target(state.info.target, target)
            {
                return f(None);
            }
        }

        let mut state = self.state.write();
        if state.target == target {
            let state = parking_lot::RwLockWriteGuard::downgrade(state);
            return f(state.host_texture.as_ref());
        }
        if state.array_view_texture.is_some() && state.array_view_target == target {
            let state = parking_lot::RwLockWriteGuard::downgrade(state);
            return f(state.array_view_texture.as_ref());
        }
        if state.array_view_texture.is_none()
            && Self::is_same_dimensions_target(state.info.target, target)
        {
            if let Some(host) = state.host_texture.as_ref() {
                let caps = self.context.capabilities();
                let recomp = self.recompresses_astc();
                let mut create_info = get_create_info_with_recompression(
                    &state.info,
                    caps,
                    state.scale_factor,
                    recomp,
                );
                create_info.target = target;
                create_info.depth = match target {
                    Target::Cubemap | Target::CubemapArray => 6,
                    _ => 1,
                };
                let view = ryujinx_graphics_gal::Texture::create_view(host, create_info, 0, 0);
                state.array_view_texture = Some(view);
                state.array_view_target = target;
                // Downgrade before invoking `f` so closures that read `texture.info()`
                // or `texture.range()` can never self-deadlock on `self.state`.
                let state = parking_lot::RwLockWriteGuard::downgrade(state);
                return f(state.array_view_texture.as_ref());
            }
        }
        drop(state);
        f(None)
    }

    /// Like [`with_target_host_texture`](Self::with_target_host_texture), but
    /// also honors an optional host [`Format`] override (for example, when a
    /// Maxwell sampler clears its sRGB bit while sampling an sRGB texture
    /// descriptor, matching C# `TexturePool.GetForBinding`).
    pub fn with_target_and_format_host_texture<T>(
        &self,
        target: Target,
        format_override: Option<Format>,
        f: impl FnOnce(Option<&R::Texture>) -> T,
    ) -> T {
        let Some(override_fmt) = format_override else {
            return self.with_target_host_texture(target, f);
        };
        {
            let state = self.state.read();
            if state.info.format_info.format == override_fmt {
                drop(state);
                return self.with_target_host_texture(target, f);
            }
            if let Some((cached_target, cached_fmt, ref view)) = state.format_view_texture {
                if cached_target == target && cached_fmt == override_fmt {
                    return f(Some(view));
                }
            }
            if state.host_texture.is_none()
                || (state.target != target
                    && !Self::is_same_dimensions_target(state.info.target, target))
            {
                return f(None);
            }
        }

        let mut old_view: Option<R::Texture> = None;
        let result = {
            let mut state = self.state.write();
            if state.info.format_info.format == override_fmt {
                drop(state);
                return self.with_target_host_texture(target, f);
            }
            let hit = state
                .format_view_texture
                .as_ref()
                .is_some_and(|(ct, cf, _)| *ct == target && *cf == override_fmt);
            if !hit {
                if let Some(host) = state.host_texture.as_ref() {
                    let caps = self.context.capabilities();
                    let recomp = self.recompresses_astc();
                    // Translate raw guest override format (e.g. `Astc4x4Unorm`) through
                    // `to_host_compatible_format` so desktop GPUs without native ASTC
                    // create a compatible `Bc7Unorm` / `R8G8B8A8Unorm` view.
                    let mut override_info = state.info;
                    override_info.format_info.format = override_fmt;
                    let host_override_fmt = texture_compatibility::to_host_compatible_format(
                        &override_info,
                        caps,
                        recomp,
                    )
                    .format;
                    let mut create_info = get_create_info_with_recompression(
                        &state.info,
                        caps,
                        state.scale_factor,
                        recomp,
                    );
                    create_info.format = host_override_fmt;
                    if state.target != target {
                        create_info.target = target;
                        create_info.depth = match target {
                            Target::Cubemap | Target::CubemapArray => 6,
                            _ => 1,
                        };
                    }
                    let view = ryujinx_graphics_gal::Texture::create_view(host, create_info, 0, 0);
                    old_view = state
                        .format_view_texture
                        .replace((target, override_fmt, view))
                        .map(|(_, _, old)| old);
                }
            }
            let state = parking_lot::RwLockWriteGuard::downgrade(state);
            f(state.format_view_texture.as_ref().map(|(_, _, v)| v))
        };
        if let Some(old) = old_view {
            ryujinx_graphics_gal::Texture::release(&old);
        }
        result
    }

    /// A read guard mapped to the host texture, or `None` if no host texture
    /// has been allocated. Unlike [`with_host_texture`](Self::with_host_texture)
    /// this lets a caller collect host-texture references from *several*
    /// textures at once (e.g. all bound render targets) and pass them to the
    /// backend pipeline in a single call, without requiring `R::Texture: Clone`.
    pub fn host_texture_guard(&self) -> Option<MappedRwLockReadGuard<'_, R::Texture>> {
        RwLockReadGuard::try_map(self.state.read(), |s| s.host_texture.as_ref()).ok()
    }

    // -- Reference counting --

    /// Increments the reference count.
    pub fn increment_reference_count(&self) {
        self.reference_count.fetch_add(1, Ordering::Relaxed);
    }

    /// Records a [`TexturePool`] slot owning a reference to this texture and
    /// increments its reference count (mirrors C#
    /// `Texture.IncrementReferenceCount(TexturePool, int, ulong)`).
    pub(crate) fn increment_pool_reference(
        &self,
        pool_address: u64,
        id: i32,
        gpu_address: u64,
        invalidator: Weak<TexturePoolInvalidator>,
    ) {
        *self.had_pool_owner.write() = true;
        self.pool_owners.write().push(TexturePoolOwner {
            pool_address,
            id,
            gpu_address,
            invalidator,
        });
        self.reference_count.fetch_add(1, Ordering::Relaxed);
    }

    /// Removes a specific `(pool_address, id)` owner record (if still present)
    /// and decrements the reference count (mirrors C#
    /// `Texture.DecrementReferenceCount(TexturePool, int)`).
    pub(crate) fn decrement_pool_reference(&self, pool_address: u64, id: i32) -> bool {
        {
            let mut owners = self.pool_owners.write();
            if let Some(pos) = owners
                .iter()
                .position(|o| o.pool_address == pool_address && o.id == id)
            {
                owners.swap_remove(pos);
            }
            if owners.is_empty() {
                self.in_direct_bindless.store(false, Ordering::Release);
            }
        }
        self.decrement_reference_count()
    }

    /// Removes all pool-owner entries belonging to `pool_address` (used when an
    /// evicted `TexturePool` is disposed), clearing `in_direct_bindless` once no
    /// live pool owns this texture so VRAM pressure eviction can reclaim it.
    pub(crate) fn clear_pool_owners_for(&self, pool_address: u64) {
        let mut owners = self.pool_owners.write();
        owners.retain(|o| o.pool_address != pool_address);
        if owners.is_empty() {
            self.in_direct_bindless.store(false, Ordering::Release);
        }
    }

    /// Forcibly queues removal of this texture from every pool slot that
    /// references it and bumps `invalidated_sequence` so cached bindless arrays
    /// refresh (mirrors C# `Texture.RemoveFromPools`).
    pub fn remove_from_pools(&self) {
        let owners = std::mem::take(&mut *self.pool_owners.write());
        self.in_direct_bindless.store(false, Ordering::Release);
        for owner in owners {
            if let Some(inv) = owner.invalidator.upgrade() {
                inv.push(owner.id);
            }
        }
        let mut state = self.state.write();
        state.invalidated_sequence = state.invalidated_sequence.wrapping_add(1);
        bump_global_texture_invalidate_gen();
    }

    /// [`Self::remove_from_pools`] for this storage texture and all of its views,
    /// each of which keeps the host image alive.
    pub(crate) fn remove_family_from_pools(&self) {
        for view in self.child_views() {
            view.remove_from_pools();
        }
        self.remove_from_pools();
    }

    /// The views created over this storage texture.
    pub(crate) fn child_views(&self) -> Vec<Arc<Self>> {
        self.views.read().clone()
    }

    /// Release the 1x staging textures of a resolution-scaled texture if they were
    /// not needed for `min_idle_frames` frames, and return their size in bytes.
    ///
    /// They only hold data during an upload or a flush and are created again on
    /// demand, so this never loses content.
    pub(crate) fn release_idle_staging(&self, cur_frame: u64, min_idle_frames: u64) -> u64 {
        if cur_frame.saturating_sub(self.staging_used_frame.load(Ordering::Relaxed))
            < min_idle_frames
        {
            return 0;
        }
        {
            let state = self.state.read();
            if state.flush_host_texture.is_none() && state.set_host_texture.is_none() {
                return 0;
            }
        }
        let (staging, info) = {
            let mut state = self.state.write();
            (
                [
                    state.flush_host_texture.take(),
                    state.set_host_texture.take(),
                ],
                state.info,
            )
        };
        let caps = self.context.capabilities();
        let create_info =
            get_create_info_with_recompression(&info, caps, 1.0, self.recompresses_astc());
        let mut released = 0u64;
        for texture in staging.into_iter().flatten() {
            ryujinx_graphics_gal::Texture::release(&texture);
            released = released.saturating_add(compute_host_memory_bytes(&create_info));
        }
        released
    }

    /// Note that a 1x staging texture is about to be used.
    fn touch_staging(&self) {
        self.staging_used_frame
            .store(self.context.frame_number(), Ordering::Relaxed);
    }

    /// Called from non-GPU threads when any physical pages backing this texture
    /// are being unmapped/remapped (mirrors C# `Texture.Unmapped`).
    pub fn unmapped(&self, unmap_range: &MultiRange) {
        self.va_stamp_valid.store(false, Ordering::Release);
        {
            let mut state = self.state.write();
            state.changed_mapping = true;
            state.invalidated_sequence = state.invalidated_sequence.wrapping_add(1);
        }
        bump_global_texture_invalidate_gen();
        if !self.is_view() {
            self.gpu_modified_fast.store(false, Ordering::Release);
            let _ = self.with_group(|g| {
                g.unmapped();
                g.clear_modified_range(unmap_range);
            });
        }
    }

    /// Queue a mapping check for every pool slot that references this texture
    /// after a GPU VA unmap/remap completes (mirrors C#
    /// `Texture.UpdatePoolMappings`).
    ///
    /// The pools keep the texture when its pages turn out not to have moved.
    /// Unmapped ranges are matched by *physical* address, so remapping one
    /// sparse tile also reports every dense texture aliasing the same memory;
    /// dropping those outright would destroy, reload and (for ASTC) re-decode
    /// them on every remap.
    pub fn update_pool_mappings(&self) {
        self.state.write().changed_mapping = true;
        for owner in self.pool_owners.read().iter() {
            if let Some(inv) = owner.invalidator.upgrade() {
                inv.push_remap(owner.id);
            }
        }
    }

    /// Returns true if exactly one reference remains.
    pub fn has_one_reference(&self) -> bool {
        self.reference_count.load(Ordering::Relaxed) == 1
    }

    /// Returns the current reference count.
    pub fn reference_count(&self) -> i32 {
        self.reference_count.load(Ordering::Relaxed)
    }

    /// Returns `true` if this texture has been disposed (its reference count
    /// reached zero and host resources were released).
    pub fn is_disposed(&self) -> bool {
        self.disposed.load(Ordering::Acquire)
    }

    /// Releases all owned host texture handles (main, array-view, format-view, flush, set).
    fn release_host_textures(&self) {
        let (host, array_view, format_view, flush_tex, set_tex) = {
            let mut state = self.state.write();
            state.invalidated_sequence = state.invalidated_sequence.wrapping_add(1);
            state.current_data = None;
            state.update_count = 0;
            bump_global_texture_invalidate_gen();
            (
                state.host_texture.take(),
                state.array_view_texture.take(),
                state.format_view_texture.take().map(|(_, _, v)| v),
                state.flush_host_texture.take(),
                state.set_host_texture.take(),
            )
        };
        if let Some(tex) = host {
            ryujinx_graphics_gal::Texture::release(&tex);
        }
        if let Some(tex) = array_view {
            ryujinx_graphics_gal::Texture::release(&tex);
        }
        if let Some(tex) = format_view {
            ryujinx_graphics_gal::Texture::release(&tex);
        }
        if let Some(tex) = flush_tex {
            ryujinx_graphics_gal::Texture::release(&tex);
        }
        if let Some(tex) = set_tex {
            ryujinx_graphics_gal::Texture::release(&tex);
        }
    }

    /// Unconditionally releases owned host textures and breaks all strong
    /// `Arc<Texture<R>>` ownership cycles (`views`, `parent_storage`,
    /// `copy_deps`, `group`, `pool_owners`, `sparse_vt`) during session
    /// teardown so `GpuContext` and `VulkanDevice` always drop before `exit()`.
    pub fn dispose_for_shutdown(&self) {
        if self.disposed.swap(true, Ordering::AcqRel) {
            // Still break any remaining cyclic links in case a view or parent
            // was left attached when disposed via normal refcount teardown.
            self.pool_owners.write().clear();
            *self.group.write() = None;
            {
                let mut deps = self.copy_deps.lock();
                deps.links.clear();
                deps.deferred.clear();
            }
            let views = std::mem::take(&mut *self.views.write());
            *self.parent_storage.write() = None;
            for view in views {
                view.dispose_for_shutdown();
            }
            return;
        }
        self.set_cache_node(None);
        self.pool_owners.write().clear();
        if let Some(ref sparse_mtx) = self.sparse_vt {
            sparse_mtx.lock().clear_all_handles();
        }
        self.release_host_textures();
        *self.group.write() = None;
        {
            let mut deps = self.copy_deps.lock();
            deps.links.clear();
            deps.deferred.clear();
        }
        let views = std::mem::take(&mut *self.views.write());
        *self.parent_storage.write() = None;
        for view in views {
            view.dispose_for_shutdown();
        }
    }

    /// Decrements the reference count, disposing host textures and detaching
    /// from any parent view storage when it reaches zero. Returns `true` if
    /// disposed (so the cache can also drop the texture from its range index).
    /// Mirrors C# `Texture.DecrementReferenceCount`.
    pub fn decrement_reference_count(&self) -> bool {
        let new_count = self.reference_count.fetch_sub(1, Ordering::AcqRel) - 1;
        debug_assert!(new_count >= 0, "texture reference count underflow");
        if new_count <= 0 {
            if !self.is_view() && !self.check_modified(false) {
                self.synchronize_dependents();
            }
            self.disposed.store(true, Ordering::Release);
            bump_global_texture_invalidate_gen();
            if let Some(ref sparse_mtx) = self.sparse_vt {
                sparse_mtx.lock().clear_all_handles();
            }
            self.release_host_textures();
            *self.group.write() = None;
            {
                let mut deps = self.copy_deps.lock();
                deps.links.clear();
                deps.deferred.clear();
            }
            if let Some(parent) = self.parent_storage.write().take() {
                parent
                    .views
                    .write()
                    .retain(|v| !std::ptr::eq(Arc::as_ptr(v), std::ptr::from_ref(self)));
                let _ = parent.decrement_reference_count();
            }
            true
        } else {
            false
        }
    }

    /// Creates a view texture sharing this storage texture's host backing and
    /// tracking group. Mirrors C# `Texture.CreateView`.
    #[must_use]
    pub fn create_view(
        self: &Arc<Self>,
        info: TextureInfo,
        size_info: SizeInfo,
        range: MultiRange,
        first_layer: i32,
        first_level: i32,
    ) -> Option<Arc<Self>> {
        let storage = self
            .parent_storage
            .read()
            .clone()
            .unwrap_or_else(|| Arc::clone(self));
        let scale_factor = storage.scale_factor();
        let scale_mode = storage.scale_mode();
        let view = Self::new_view(
            Arc::clone(&self.context),
            Arc::clone(&self.physical_memory),
            info,
            size_info,
            range,
            first_layer,
            first_level,
            scale_factor,
            scale_mode,
            Arc::clone(&storage.group_dirty),
            Arc::clone(&storage.has_deferred_copies),
        );
        view.set_recompress_astc(storage.recompresses_astc());
        let create_info = view.make_create_info();
        let host_view = storage.with_host_texture(|host| {
            host.map(|h| {
                ryujinx_graphics_gal::Texture::create_view(h, create_info, first_layer, first_level)
            })
        })?;
        view.state.write().host_texture = Some(host_view);
        *view.view_storage.write() = Arc::as_ptr(&storage);
        *view.parent_storage.write() = Some(Arc::clone(&storage));
        storage.increment_reference_count();
        storage.views.write().push(Arc::clone(&view));
        Some(view)
    }

    // -- TextureGroup connection --

    /// Attach the texture group that tracks this storage's guest memory. Called
    /// by the texture cache once the storage texture and its group are created.
    pub fn set_group(&self, group: Box<TextureGroup<R>>) {
        *self.group.write() = Some(group);
    }

    /// Whether a texture group has been attached (directly or via view storage).
    pub fn has_group(&self) -> bool {
        if self.group.read().is_some() {
            return true;
        }
        self.parent_storage
            .read()
            .as_ref()
            .is_some_and(|p| p.group.read().is_some())
    }

    /// Run `f` with this texture's group (or its parent storage's group for
    /// view textures). Returns `None` when no group is attached.
    pub fn with_group<T>(&self, f: impl FnOnce(&TextureGroup<R>) -> T) -> Option<T> {
        if let Some(group) = self.group.read().as_deref() {
            return Some(f(group));
        }
        let parent = self.parent_storage.read().clone()?;
        let guard = parent.group.read();
        guard.as_deref().map(f)
    }

    /// Discards pending guest-memory dirty state on this texture's slices (used
    /// when a render target is about to be completely overwritten/cleared,
    /// avoiding a pointless guest -> host upload). Mirrors C# `Texture.DiscardData`.
    pub fn discard_data(&self) {
        let info = self.info();
        let slices = info.get_slices();
        let levels = info.levels;
        if let Some(storage) = self.storage_texture_from_ref() {
            let mut deps = storage.copy_deps.lock();
            deps.deferred.retain(|d| {
                !(d.dst_layer >= self.first_layer
                    && d.dst_layer < self.first_layer + slices
                    && d.dst_level >= self.first_level
                    && d.dst_level < self.first_level + levels)
            });
        }
        let _ = self.with_group(|g| {
            g.check_dirty_range(self.first_layer, self.first_level, slices, levels, true)
        });
    }

    /// Returns the root storage texture backing this texture (either `self` or
    /// its parent storage for views).
    #[must_use]
    pub fn storage_texture(self: &Arc<Self>) -> Arc<Self> {
        self.parent_storage
            .read()
            .clone()
            .unwrap_or_else(|| Arc::clone(self))
    }

    /// Returns the root storage texture from `&self` via the weak self-reference.
    fn storage_texture_from_ref(&self) -> Option<Arc<Self>> {
        self.parent_storage
            .read()
            .clone()
            .or_else(|| self.self_weak.read().upgrade())
    }

    /// Whether any tracking handle in this texture's group is currently marked
    /// GPU-modified.
    #[must_use]
    pub fn is_gpu_modified(&self) -> bool {
        self.with_group(TextureGroup::any_modified).unwrap_or(false)
    }

    /// Whether this texture's storage is currently bound as a GPU write target.
    #[must_use]
    pub fn is_actively_bound(&self) -> bool {
        self.storage_texture_from_ref()
            .is_some_and(|s| s.active_bind_count.load(Ordering::Acquire) > 0)
    }

    /// Copies a single layer/level slice from `self`'s host texture to `dest`'s
    /// host texture on the GPU. Returns `true` if both host textures existed.
    pub fn copy_slice_to(
        &self,
        dest: &Self,
        src_layer: i32,
        dst_layer: i32,
        src_level: i32,
        dst_level: i32,
    ) -> bool {
        if std::ptr::eq(self, dest) {
            return false;
        }
        if self.is_astc_format
            && dest.is_astc_format
            && self.recompresses_astc() != dest.recompresses_astc()
        {
            // One is BC7 and the other RGBA8, which cannot be copied into each
            // other. The GPU never writes ASTC data, so guest memory has it too.
            dest.synchronize_full();
            return true;
        }
        let src_scale = self.scale_factor();
        let dst_scale = dest.scale_factor();
        let src_info = self.info();
        let dst_info = dest.info();
        let src_written_fmt = self.state.read().last_written_format;
        let needs_scale_blit = (src_scale - dst_scale).abs() > f32::EPSILON
            && can_scale_blit_info(&src_info)
            && can_scale_blit_info(&dst_info)
            && src_info.format_info.format.is_depth_or_stencil()
                == dst_info.format_info.format.is_depth_or_stencil();
        if needs_scale_blit {
            let caps = self.context.capabilities();
            let recomp = self.recompresses_astc();
            let src_ci = get_create_info_with_recompression(&src_info, caps, src_scale, recomp);
            let dst_ci = get_create_info_with_recompression(&dst_info, caps, dst_scale, recomp);
            let override_format = resolve_blit_format(&src_ci, &dst_ci, src_written_fmt);
            let eff_fmt = override_format.unwrap_or(src_ci.format);
            let linear_filter = !eff_fmt.is_depth_or_stencil() && !eff_fmt.is_int();
            let copied = self.with_host_texture(|src_host| {
                let Some(src_host) = src_host else {
                    return false;
                };
                dest.with_host_texture(|dst_host| {
                    let Some(dst_host) = dst_host else {
                        return false;
                    };
                    blit_single_slice(
                        src_host,
                        &src_ci,
                        src_layer,
                        src_level,
                        dst_host,
                        &dst_ci,
                        dst_layer,
                        dst_level,
                        linear_filter,
                        override_format,
                    );
                    true
                })
            });
            if copied {
                let dst_written = override_format.filter(|&f| f != dst_ci.format);
                let mut ds = dest.state.write();
                if ds.last_written_format != dst_written {
                    ds.last_written_format = dst_written;
                }
            }
            return copied;
        }
        let copied = self.with_host_texture(|src_host| {
            let Some(src_host) = src_host else {
                return false;
            };
            dest.with_host_texture(|dst_host| {
                let Some(dst_host) = dst_host else {
                    return false;
                };
                ryujinx_graphics_gal::Texture::copy_to_layer(
                    src_host, dst_host, src_layer, dst_layer, src_level, dst_level,
                );
                true
            })
        });
        if copied {
            let eff = src_written_fmt.unwrap_or(src_info.format_info.format);
            let dst_written = (eff != dst_info.format_info.format
                && src_info.format_info.bytes_per_pixel == dst_info.format_info.bytes_per_pixel
                && !eff.is_depth_or_stencil()
                && !dst_info.format_info.is_compressed())
            .then_some(eff);
            let mut ds = dest.state.write();
            if ds.last_written_format != dst_written {
                ds.last_written_format = dst_written;
            }
        }
        copied
    }

    /// Record a deferred copy from `src` onto `(dst_layer, dst_level)` of this
    /// storage texture. Mirrors C# `TextureGroupHandle.DeferCopy`.
    fn defer_slice_copy(
        &self,
        dst_layer: i32,
        dst_level: i32,
        src: Weak<Self>,
        src_layer: i32,
        src_level: i32,
    ) {
        self.gpu_modified_fast.store(false, Ordering::Release);
        self.with_group(|g| {
            g.clear_modified_all();
            g.reprotect_all();
        });
        {
            let mut deps = self.copy_deps.lock();
            deps.deferred.retain(|d| {
                d.src.strong_count() > 0 && !(d.dst_layer == dst_layer && d.dst_level == dst_level)
            });
            deps.deferred.push(DeferredSliceCopy {
                dst_layer,
                dst_level,
                src,
                src_layer,
                src_level,
            });
            self.has_deferred_copies.store(true, Ordering::Release);
            bump_global_texture_dirty_gen();
            if self.in_direct_bindless.load(Ordering::Acquire) {
                bump_global_direct_bindless_dirty_gen();
            }
        }
        self.signal_group_dirty();
    }

    /// Notify all copy-dependent peer textures whose linked slices overlap the
    /// modified range of this texture.
    fn notify_copy_dependents(&self, first_layer: i32, first_level: i32, slices: i32, levels: i32) {
        let Some(storage) = self.storage_texture_from_ref() else {
            return;
        };
        if !storage.has_copy_links.load(Ordering::Acquire)
            && !storage.has_deferred_copies.load(Ordering::Acquire)
        {
            return;
        }
        let end_layer = first_layer + slices;
        let end_level = first_level + levels;
        let targets: Vec<(Arc<Self>, i32, i32, i32, i32)> = {
            let mut deps = storage.copy_deps.lock();
            // Clear any obsolete deferred copy targeting the range we are now writing.
            deps.deferred.retain(|d| {
                !(d.dst_layer >= first_layer
                    && d.dst_layer < end_layer
                    && d.dst_level >= first_level
                    && d.dst_level < end_level)
            });
            deps.links.retain(|l| l.peer.strong_count() > 0);
            if deps.links.is_empty() {
                storage.has_copy_links.store(false, Ordering::Release);
            }
            deps.links
                .iter()
                .filter_map(|l| {
                    if l.self_layer >= first_layer
                        && l.self_layer < end_layer
                        && l.self_level >= first_level
                        && l.self_level < end_level
                    {
                        l.peer
                            .upgrade()
                            .map(|p| (p, l.peer_layer, l.peer_level, l.self_layer, l.self_level))
                    } else {
                        None
                    }
                })
                .collect()
        };
        let src_weak = Arc::downgrade(&storage);
        for (peer, peer_layer, peer_level, self_layer, self_level) in targets {
            peer.defer_slice_copy(
                peer_layer,
                peer_level,
                Weak::clone(&src_weak),
                self_layer,
                self_level,
            );
        }
    }

    /// Add one side of a slice copy link if not already present. Returns `true`
    /// if a new link was inserted.
    fn insert_slice_link(
        &self,
        self_layer: i32,
        self_level: i32,
        peer: &Arc<Self>,
        peer_layer: i32,
        peer_level: i32,
    ) -> bool {
        let mut deps = self.copy_deps.lock();
        deps.links.retain(|l| l.peer.strong_count() > 0);
        let already = deps.links.iter().any(|l| {
            l.self_layer == self_layer
                && l.self_level == self_level
                && l.peer_layer == peer_layer
                && l.peer_level == peer_level
                && l.peer.upgrade().is_some_and(|p| Arc::ptr_eq(&p, peer))
        });
        if already {
            return false;
        }
        deps.links.push(SliceCopyLink {
            self_layer,
            self_level,
            peer: Arc::downgrade(peer),
            peer_layer,
            peer_level,
        });
        self.has_copy_links.store(true, Ordering::Release);
        true
    }

    /// Link a bidirectional slice copy dependency between `(a, a_layer, a_level)`
    /// and `(b, b_layer, b_level)`, and execute the initial GPU-to-GPU copy in
    /// the direction selected by `copy_a_to_b`. Returns `true` if an initial GPU
    /// copy was performed. Mirrors C# `TextureGroupHandle.CreateCopyDependency` +
    /// `Copy`.
    #[allow(clippy::too_many_arguments)]
    pub fn link_slice_copy_dependency(
        a: &Arc<Self>,
        a_layer: i32,
        a_level: i32,
        b: &Arc<Self>,
        b_layer: i32,
        b_level: i32,
        copy_a_to_b: bool,
    ) -> bool {
        Self::link_slice_copy_dependency_opt(
            a,
            a_layer,
            a_level,
            b,
            b_layer,
            b_level,
            copy_a_to_b,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn link_slice_copy_dependency_opt(
        a: &Arc<Self>,
        a_layer: i32,
        a_level: i32,
        b: &Arc<Self>,
        b_layer: i32,
        b_level: i32,
        copy_a_to_b: bool,
        copy_initial: bool,
    ) -> bool {
        let sa = a.storage_texture();
        let sb = b.storage_texture();
        if Arc::ptr_eq(&sa, &sb) {
            return false;
        }
        let la = a.first_layer + a_layer;
        let lvla = a.first_level + a_level;
        let lb = b.first_layer + b_layer;
        let lvlb = b.first_level + b_level;

        let inserted = sa.insert_slice_link(la, lvla, &sb, lb, lvlb);
        sb.insert_slice_link(lb, lvlb, &sa, la, lvla);

        if inserted {
            // Propagate transitive dependencies so 3-way overlapping aliases stay coherent.
            let a_peers: Vec<(Arc<Self>, i32, i32)> = sa
                .copy_deps
                .lock()
                .links
                .iter()
                .filter(|l| l.self_layer == la && l.self_level == lvla)
                .filter_map(|l| l.peer.upgrade().map(|p| (p, l.peer_layer, l.peer_level)))
                .filter(|(p, _, _)| !Arc::ptr_eq(p, &sb))
                .collect();
            for (peer, pl, plvl) in a_peers {
                peer.insert_slice_link(pl, plvl, &sb, lb, lvlb);
                sb.insert_slice_link(lb, lvlb, &peer, pl, plvl);
            }
            let b_peers: Vec<(Arc<Self>, i32, i32)> = sb
                .copy_deps
                .lock()
                .links
                .iter()
                .filter(|l| l.self_layer == lb && l.self_level == lvlb)
                .filter_map(|l| l.peer.upgrade().map(|p| (p, l.peer_layer, l.peer_level)))
                .filter(|(p, _, _)| !Arc::ptr_eq(p, &sa))
                .collect();
            for (peer, pl, plvl) in b_peers {
                peer.insert_slice_link(pl, plvl, &sa, la, lvla);
                sa.insert_slice_link(la, lvla, &peer, pl, plvl);
                if copy_a_to_b && sa.is_gpu_modified() {
                    peer.defer_slice_copy(pl, plvl, Arc::downgrade(&sa), la, lvla);
                }
            }
        }

        let (src, sl, slvl, dst, dl, dlvl) = if copy_a_to_b {
            (&sa, la, lvla, &sb, lb, lvlb)
        } else {
            (&sb, lb, lvlb, &sa, la, lvla)
        };

        // Upgrade an `Eligible` peer texture (such as a multi-mip post-process
        // sampler created without `WITH_UPSCALE`) to match its scaled render-target
        // source at mip 0 so slice copies execute 1:1 at full 4K detail.
        if slvl == 0
            && dlvl == 0
            && src.scale_mode() == TextureScaleMode::Scaled
            && dst.scale_mode() == TextureScaleMode::Eligible
            && (dst.scale_factor() - src.scale_factor()).abs() > f32::EPSILON
        {
            dst.set_scale(src.scale_factor());
        }

        if !copy_initial {
            return false;
        }

        src.synchronize_memory();
        let src_modified = src.is_gpu_modified();
        let should_copy = !src.check_modified(false) && (src_modified || !dst.is_gpu_modified());
        if should_copy && src.copy_slice_to(dst, sl, dl, slvl, dlvl) {
            if src_modified {
                dst.with_group(|g| g.signal_modified_range(dl, dlvl, 1, 1));
            }
            dst.state.write().has_data = true;
            if src.is_actively_bound() {
                let mut deps = dst.copy_deps.lock();
                deps.deferred
                    .retain(|d| !(d.dst_layer == dl && d.dst_level == dlvl));
                deps.deferred.push(DeferredSliceCopy {
                    dst_layer: dl,
                    dst_level: dlvl,
                    src: Arc::downgrade(src),
                    src_layer: sl,
                    src_level: slvl,
                });
                drop(deps);
                dst.has_deferred_copies.store(true, Ordering::Release);
                bump_global_texture_dirty_gen();
                if dst.in_direct_bindless.load(Ordering::Acquire) {
                    bump_global_direct_bindless_dirty_gen();
                }
            }
            return true;
        }
        false
    }

    /// Link all slices of `child` against `(first_layer, first_level)` inside
    /// `parent`. Mirrors C# `TextureGroup.CreateCopyDependency(Texture, int, int, bool)`.
    pub fn link_view_copy_dependency(
        parent: &Arc<Self>,
        child: &Arc<Self>,
        first_layer: i32,
        first_level: i32,
        copy_parent_to_child: bool,
    ) -> bool {
        Self::link_view_copy_dependency_opt(
            parent,
            child,
            first_layer,
            first_level,
            copy_parent_to_child,
            true,
        )
    }

    /// Like [`Self::link_view_copy_dependency`], optionally skipping the
    /// initial pixel copy when the newly created target is about to be fully
    /// overwritten (`TextureSearchFlags::DISCARD_DATA`).
    pub fn link_view_copy_dependency_opt(
        parent: &Arc<Self>,
        child: &Arc<Self>,
        first_layer: i32,
        first_level: i32,
        copy_parent_to_child: bool,
        copy_initial: bool,
    ) -> bool {
        let child_info = child.info();
        let slices = child_info.get_slices().max(1);
        let levels = child_info.levels.max(1);
        let mut any_copied = false;
        for layer in 0..slices {
            for level in 0..levels {
                any_copied |= Self::link_slice_copy_dependency_opt(
                    parent,
                    first_layer + layer,
                    first_level + level,
                    child,
                    layer,
                    level,
                    copy_parent_to_child,
                    copy_initial,
                );
            }
        }
        any_copied
    }

    /// Map a flat slice index (`0..size_info.all_offsets.len()`) to `(layer, level)`.
    fn layer_level_for_slice(&self, index: i32) -> (i32, i32) {
        let info = self.info();
        if info.target == Target::Texture3D {
            let mut base_level = 0;
            let mut level_layers = info.get_slices().max(1);
            let mut remaining = index;
            while remaining >= level_layers {
                remaining -= level_layers;
                base_level += 1;
                level_layers = 1.max(level_layers >> 1);
            }
            (remaining, base_level)
        } else {
            let levels = info.levels.max(1);
            (index / levels, index % levels)
        }
    }

    /// Scan all slices of `a` and `b` for matching physical base addresses with
    /// copy-compatible layout and aligned dimensions (e.g. a `1280x768` GOB-aligned
    /// render target overlapped by a `1280x720` swapchain presentation buffer) and
    /// create bidirectional copy dependencies for every matching slice pair.
    ///
    /// Returns `(any_linked, any_copied)`. Mirrors C#
    /// `TextureGroup.CreateCopyDependency(TextureGroup, bool)`.
    pub fn link_layout_incompatible_copy_dependencies(
        a: &Arc<Self>,
        b: &Arc<Self>,
        copy_a_to_b: bool,
    ) -> (bool, bool) {
        Self::link_layout_incompatible_copy_dependencies_opt(a, b, copy_a_to_b, true)
    }

    /// Like [`Self::link_layout_incompatible_copy_dependencies`], optionally
    /// skipping the initial pixel copy when the newly created target is about
    /// to be fully overwritten (`TextureSearchFlags::DISCARD_DATA`).
    pub fn link_layout_incompatible_copy_dependencies_opt(
        a: &Arc<Self>,
        b: &Arc<Self>,
        copy_a_to_b: bool,
        copy_initial: bool,
    ) -> (bool, bool) {
        let sa = a.storage_texture();
        let sb = b.storage_texture();
        if Arc::ptr_eq(&sa, &sb) {
            return (false, false);
        }
        let info_a = sa.info();
        let info_b = sb.info();
        let range_a = sa.range();
        let range_b = sb.range();
        let mut any_linked = false;
        let mut any_copied = false;

        for (i, &off_a) in sa.size_info.all_offsets.iter().enumerate() {
            let (layer_a, level_a) = sa.layer_level_for_slice(i as i32);
            let base_a = range_a.slice(off_a as u64, 1).base_address();
            if base_a == PTE_UNMAPPED {
                continue;
            }
            for (j, &off_b) in sb.size_info.all_offsets.iter().enumerate() {
                let (layer_b, level_b) = sb.layer_level_for_slice(j as i32);
                let base_b = range_b.slice(off_b as u64, 1).base_address();
                if base_a != base_b {
                    continue;
                }
                if texture_compatibility::view_layout_compatible_two_levels(
                    &info_a, &info_b, level_a, level_b,
                ) && texture_compatibility::copy_size_matches(&info_a, &info_b, level_a, level_b)
                {
                    any_linked = true;
                    any_copied |= Self::link_slice_copy_dependency_opt(
                        &sa,
                        layer_a,
                        level_a,
                        &sb,
                        layer_b,
                        level_b,
                        copy_a_to_b,
                        copy_initial,
                    );
                }
            }
        }
        (any_linked, any_copied)
    }

    /// Synchronize any peer textures that have pending deferred GPU-to-GPU
    /// slice copies sourced from this texture before this texture is evicted or
    /// disposed. Mirrors C# `TextureGroup.SynchronizeDependents` /
    /// `TextureGroupHandle.SynchronizeDependents`.
    pub fn synchronize_dependents(&self) {
        let Some(storage) = self.storage_texture_from_ref() else {
            return;
        };
        let peers: Vec<Arc<Self>> = {
            let mut deps = storage.copy_deps.lock();
            deps.links.retain(|l| l.peer.strong_count() > 0);
            if deps.links.is_empty() {
                storage.has_copy_links.store(false, Ordering::Release);
            }
            let mut unique: Vec<Arc<Self>> = Vec::new();
            for l in &deps.links {
                if let Some(p) = l.peer.upgrade() {
                    if !Arc::ptr_eq(&p, &storage)
                        && !p.is_disposed()
                        && !unique.iter().any(|u| Arc::ptr_eq(u, &p))
                    {
                        unique.push(p);
                    }
                }
            }
            unique
        };
        for peer in peers {
            let has_pending_from_self = {
                let deps = peer.copy_deps.lock();
                deps.deferred
                    .iter()
                    .any(|d| d.src.upgrade().is_some_and(|s| Arc::ptr_eq(&s, &storage)))
            };
            if has_pending_from_self {
                peer.synchronize_memory();
            }
        }
    }

    /// Flushes this texture back to guest memory if its tracking group records
    /// GPU modifications (mirrors C# `Texture.FlushModified(false)` before
    /// eviction, overlap replacement, or DMA readback).
    ///
    /// Uses untracked guest-memory writes so flushing a sub-page texture does
    /// not falsely mark unrelated sibling textures sharing the same 4 KiB OS
    /// page as CPU-dirty.
    pub fn flush_if_modified(&self) {
        self.flush_if_modified_tracked(false);
    }

    /// Flushes this texture back to guest memory if its tracking group records
    /// GPU modifications, optionally firing write-tracking notifications
    /// (`tracked = true` mirrors C# `Texture.FlushModified(true)`).
    ///
    /// If guest memory was already overwritten by the CPU after the GPU
    /// modification (`check_modified(false)`), flushing stale GPU pixels would
    /// clobber the newer CPU data; in that case clear the GPU-modified flag
    /// without writing back so subsequent uses reload from guest memory.
    pub fn flush_if_modified_tracked(&self, tracked: bool) {
        let is_modified = self.with_group(TextureGroup::any_modified).unwrap_or(false);
        if is_modified {
            self.gpu_modified_fast.store(false, Ordering::Release);
            if self.check_modified(false) {
                self.with_group(TextureGroup::clear_modified_all);
                return;
            }
            self.flush_tracked(tracked);
            self.with_group(|g| {
                g.clear_modified_all();
                g.reprotect_all();
            });
        }
    }

    /// Whether the storage has been modified (the group's dirty state). When
    /// `consume` is set, observed dirty handles are reprotected. Returns `false`
    /// if no group is attached (e.g. a view, which defers to its storage).
    /// Mirrors C# `Texture.CheckModified`.
    pub fn check_modified(&self, consume: bool) -> bool {
        self.with_group(|g| g.check_dirty_all(consume))
            .unwrap_or(false)
    }

    /// Whether this texture currently has pending deferred alias copies.
    #[inline]
    #[must_use]
    pub fn has_deferred_copies(&self) -> bool {
        self.has_deferred_copies.load(Ordering::Acquire)
    }

    /// Reload any dirty regions of this texture from guest memory or fulfill
    /// pending deferred GPU-to-GPU slice copies from overlapping alias textures.
    /// Mirrors C# `Texture.SynchronizeMemory`. No-op if no group is attached.
    pub fn synchronize_memory(&self) {
        // Lock-free ~1 ns fast path for BOTH root storage textures and view
        // textures (views share their parent storage's `group_dirty` and
        // `has_deferred_copies` atomics).
        if !self.group_dirty.load(Ordering::Acquire)
            && !self.has_deferred_copies.load(Ordering::Acquire)
        {
            return;
        }
        if self.is_view_texture {
            let storage_opt = self.parent_storage.read().clone();
            if let Some(storage) = storage_opt {
                storage.synchronize_memory();
                return;
            }
        }
        let info = self.info();
        let slices = info.get_slices();
        let levels = info.levels;

        // Only inspect deferred copy queue when a copy is actually pending.
        if self.has_deferred_copies.load(Ordering::Acquire) {
            let cpu_dirty = self
                .with_group(|g| {
                    !g.any_modified()
                        && g.check_dirty_range(
                            self.first_layer,
                            self.first_level,
                            slices,
                            levels,
                            false,
                        )
                })
                .unwrap_or(false);

            if cpu_dirty {
                // A fresh CPU write supersedes any earlier deferred GPU copy.
                self.copy_deps.lock().deferred.clear();
                self.has_deferred_copies.store(false, Ordering::Release);
            } else {
                let pending: Vec<(i32, i32, Arc<Self>, i32, i32)> = {
                    let mut deps = self.copy_deps.lock();
                    if deps.deferred.is_empty() {
                        self.has_deferred_copies.store(false, Ordering::Release);
                        Vec::new()
                    } else {
                        let mut to_run = Vec::with_capacity(deps.deferred.len());
                        let mut keep = Vec::new();
                        for item in deps.deferred.drain(..) {
                            if let Some(src) = item.src.upgrade() {
                                if src.is_actively_bound() {
                                    keep.push(DeferredSliceCopy {
                                        dst_layer: item.dst_layer,
                                        dst_level: item.dst_level,
                                        src: Arc::downgrade(&src),
                                        src_layer: item.src_layer,
                                        src_level: item.src_level,
                                    });
                                }
                                to_run.push((
                                    item.dst_layer,
                                    item.dst_level,
                                    src,
                                    item.src_layer,
                                    item.src_level,
                                ));
                            }
                        }
                        let still_pending = !keep.is_empty();
                        deps.deferred = keep;
                        self.has_deferred_copies
                            .store(still_pending, Ordering::Release);
                        to_run
                    }
                };

                if !pending.is_empty() {
                    let mut any_copied = false;
                    for (dst_layer, dst_level, src, src_layer, src_level) in pending {
                        if src.copy_slice_to(self, src_layer, dst_layer, src_level, dst_level) {
                            any_copied = true;
                            if src.is_gpu_modified() {
                                self.with_group(|g| {
                                    g.signal_modified_range(dst_layer, dst_level, 1, 1);
                                });
                            }
                        }
                    }
                    if any_copied {
                        self.state.write().has_data = true;
                        self.with_group(TextureGroup::reprotect_all);
                        return;
                    }
                }
            }
        }

        let needs_load = self.with_group(|g| {
            g.synchronize_memory_range(self.first_layer, self.first_level, slices, levels)
        });
        if needs_load.unwrap_or(false) {
            // The C# per-handle `SynchronizePartial` optimization is not yet
            // implemented: this port always performs the full (correct) upload
            // when any tracking handle is dirty.
            self.synchronize_full();
        }
    }

    /// Uploads 1x host-compatible texel bytes to the host texture, routing
    /// through a 1x staging texture and GPU scale blit whenever this texture
    /// is resolution-scaled (`scale_factor != 1.0`).
    fn upload_1x_host_data(&self, host_data: Vec<u8>) -> bool {
        let mut state = self.state.write();
        if state.host_texture.is_none() {
            return false;
        }
        let scale = state.scale_factor;
        state.last_written_format = None;
        if (scale - 1.0).abs() <= f32::EPSILON {
            if let Some(host_texture) = state.host_texture.as_ref() {
                host_texture.set_data(host_data);
                return true;
            }
            return false;
        }
        let info = state.info;
        let caps = self.context.capabilities();
        let recomp = self.recompresses_astc();
        let src_ci = get_create_info_with_recompression(&info, caps, 1.0, recomp);
        let dst_ci = get_create_info_with_recompression(&info, caps, scale, recomp);
        self.touch_staging();
        if state.set_host_texture.is_none() {
            state.set_host_texture = Some(self.context.renderer().create_texture(src_ci));
        }
        let TextureState {
            host_texture,
            set_host_texture,
            ..
        } = &*state;
        if let (Some(host_tex), Some(staging)) = (host_texture.as_ref(), set_host_texture.as_ref())
        {
            staging.set_data(host_data);
            if can_scale_blit_info(&info) {
                blit_host_texture_scaled(staging, &src_ci, host_tex, &dst_ci, &info, None);
            }
            true
        } else {
            false
        }
    }

    /// Uploads already-deswizzled linear texel bytes from a borrowed slice,
    /// avoiding temporary `Vec<u8>` allocations when the format is natively
    /// host-compatible (e.g. NV12 `R8Unorm`/`R8G8Unorm` video streams).
    pub fn set_data_linear_slice(&self, linear_data: &[u8]) -> bool {
        let info = self.info();
        let caps = self.context.capabilities();
        if needs_host_format_conversion(info.format_info.format, info.target, caps) {
            return self.set_data_linear(linear_data.to_vec());
        }
        let uploaded = self.upload_1x_host_data_slice(linear_data);
        if uploaded {
            let mut state = self.state.write();
            state.has_data = true;
            state.current_data = None;
        }
        uploaded
    }

    /// Borrowed-slice counterpart of [`Self::upload_1x_host_data`].
    fn upload_1x_host_data_slice(&self, host_data: &[u8]) -> bool {
        let mut state = self.state.write();
        if state.host_texture.is_none() {
            return false;
        }
        let scale = state.scale_factor;
        state.last_written_format = None;
        if (scale - 1.0).abs() <= f32::EPSILON {
            if let Some(host_texture) = state.host_texture.as_ref() {
                host_texture.set_data_slice(host_data);
                return true;
            }
            return false;
        }
        let info = state.info;
        let caps = self.context.capabilities();
        let recomp = self.recompresses_astc();
        let src_ci = get_create_info_with_recompression(&info, caps, 1.0, recomp);
        let dst_ci = get_create_info_with_recompression(&info, caps, scale, recomp);
        self.touch_staging();
        if state.set_host_texture.is_none() {
            state.set_host_texture = Some(self.context.renderer().create_texture(src_ci));
        }
        let TextureState {
            host_texture,
            set_host_texture,
            ..
        } = &*state;
        if let (Some(host_tex), Some(staging)) = (host_texture.as_ref(), set_host_texture.as_ref())
        {
            staging.set_data_slice(host_data);
            if can_scale_blit_info(&info) {
                blit_host_texture_scaled(staging, &src_ci, host_tex, &dst_ci, &info, None);
            }
            true
        } else {
            false
        }
    }

    /// Uploads already-deswizzled linear texel bytes for this texture,
    /// converting host-incompatible formats (e.g. R5G6B5/R4G4B4A4/BCn/ASTC)
    /// before handing the bytes to the host texture (mirrors C#
    /// `Texture.SetData` called by `DmaClass`).
    pub fn set_data_linear(&self, linear_data: Vec<u8>) -> bool {
        let info = self.info();
        let fmt = info.format_info;
        let host_data = convert_host_incompatible_format(
            linear_data,
            &HostFormatConversion {
                format: fmt.format,
                target: info.target,
                block_width: i32::from(fmt.block_width),
                block_height: i32::from(fmt.block_height),
                width: info.width,
                height: info.height,
                slice_depth: info.get_depth(),
                levels: info.levels,
                layers: info.get_layers(),
            },
            self.context.capabilities(),
            self.recompresses_astc(),
        );
        let uploaded = self.upload_1x_host_data(host_data);
        if uploaded {
            let mut state = self.state.write();
            state.has_data = true;
            state.current_data = None;
        }
        uploaded
    }

    /// Reprotects guest pages and clears any pending CPU-dirty / deferred-copy
    /// flags without performing a guest->host upload. Used by `DmaClass` when a
    /// full single-mip, single-layer overwrite is about to upload fresh bytes
    /// directly via `set_data_linear*`.
    pub fn reprotect_without_upload(&self) {
        if self.has_deferred_copies.swap(false, Ordering::AcqRel) {
            self.copy_deps.lock().deferred.clear();
        }
        if self.group_dirty.load(Ordering::Acquire) {
            self.group_dirty.store(false, Ordering::Release);
            self.with_group(TextureGroup::reprotect_all);
        }
        if !self.state.read().has_data {
            self.state.write().has_data = true;
        }
    }

    /// Fully synchronizes guest -> host memory: reads the texture's guest data,
    /// deswizzles it into the host layout, and uploads it to the host texture.
    /// Mirrors C# `Texture.SynchronizeFull`, routing through a 1x staging
    /// texture + GPU scale blit when `scale_factor != 1.0`.
    ///
    /// Once a texture has been updated from CPU memory at least
    /// `BYTE_COMPARISON_SWITCH_THRESHOLD` times (up to 64 MiB), switches to
    /// byte-by-byte comparison against `current_data`:
    /// - Skips deswizzle + host upload completely when guest bytes are unchanged.
    /// - For single-level, single-layer uncompressed 2D linear textures, uploads
    ///   only the modified `[min_y..max_y)` row band via `set_data_region`
    ///   (cutting multi-megabyte per-frame UI/atlas uploads by 10-50x).
    pub fn synchronize_full(&self) {
        const MAX_BYTE_CMP_BYTES_BL: usize = 64 * 1024 * 1024;
        const MAX_BYTE_CMP_BYTES_LINEAR: usize = 128 * 1024 * 1024;
        const GPU_CLEAR_ZERO_MIN_BYTES: usize = 256 * 1024;
        let diag_t0 =
            ryujinx_common::performance_counter::perf_prof::enabled().then(std::time::Instant::now);
        let range = self.range();
        let total_bytes = range.total_size() as usize;

        // Zero-allocation GPU clear fast path for freshly zero-initialized
        // multi-MiB uncompressed render targets, depth buffers, and shadow
        // atlases: verifies guest bytes via a 64 KiB stack scan and clears the
        // host image on GPU via `vkCmdClearColorImage`/`vkCmdClearDepthStencilImage`
        // (eliminating 2x multi-MiB CPU Vec allocations, deswizzle, and Vulkan
        // staging buffer transfers).
        if total_bytes >= GPU_CLEAR_ZERO_MIN_BYTES {
            let can_try_gpu_zero = {
                let state = self.state.read();
                let next_count = state.update_count.saturating_add(1);
                let max_cmp_bytes = if state.info.is_linear {
                    MAX_BYTE_CMP_BYTES_LINEAR
                } else {
                    MAX_BYTE_CMP_BYTES_BL
                };
                let needs_cmp_history =
                    next_count >= BYTE_COMPARISON_SWITCH_THRESHOLD && total_bytes <= max_cmp_bytes;
                !needs_cmp_history
                    && !state.info.format_info.is_compressed()
                    && !needs_host_format_conversion(
                        state.info.format_info.format,
                        state.info.target,
                        self.context.capabilities(),
                    )
                    && state
                        .host_texture
                        .as_ref()
                        .is_some_and(ryujinx_graphics_gal::Texture::supports_clear_zero)
            };
            if can_try_gpu_zero && self.physical_memory.is_range_all_zero_multi(&range) {
                let cleared_info = {
                    let mut state = self.state.write();
                    let cleared = state
                        .host_texture
                        .as_ref()
                        .is_some_and(ryujinx_graphics_gal::Texture::clear_zero);
                    if cleared {
                        state.update_count = state.update_count.saturating_add(1);
                        state.last_written_format = None;
                        state.current_data = None;
                        state.has_data = true;
                        Some(state.info)
                    } else {
                        None
                    }
                };
                if let Some(info) = cleared_info {
                    if let Some(t0) = diag_t0 {
                        let ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(0);
                        let addr =
                            ryujinx_memory::range::AddressRange::address(&range.get_sub_range(0));
                        record_diag_texture_upload(
                            addr,
                            info.width,
                            info.height,
                            info.get_layers(),
                            info.levels,
                            info.is_linear,
                            info.format_info.format,
                            total_bytes as u64,
                            ns,
                        );
                    }
                    return;
                }
            }
        }

        let data = self.physical_memory.get_span_multi(&range, false);

        let (info, scale, prev_data_opt, should_store_cmp) = {
            let mut state = self.state.write();
            state.update_count = state.update_count.saturating_add(1);
            let max_cmp_bytes = if state.info.is_linear {
                MAX_BYTE_CMP_BYTES_LINEAR
            } else {
                MAX_BYTE_CMP_BYTES_BL
            };
            let use_cmp = state.update_count >= BYTE_COMPARISON_SWITCH_THRESHOLD
                && data.len() <= max_cmp_bytes
                && !data.is_empty();
            let prev = if use_cmp {
                state.current_data.take()
            } else {
                state.current_data = None;
                None
            };
            (state.info, state.scale_factor, prev, use_cmp)
        };

        let mut uploaded_bytes = data.len() as u64;
        let mut did_partial_or_skip = false;
        if let Some(mut prev) = prev_data_opt {
            if prev.len() == data.len() {
                if prev == data {
                    // Guest memory bytes are identical to last upload: skip
                    // deswizzle and Vulkan staging transfer completely.
                    let mut state = self.state.write();
                    state.current_data = Some(prev);
                    state.has_data = true;
                    return;
                }
                if !info.is_linear && data.len() >= 1024 * 1024 {
                    static BL_DIAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                    if *BL_DIAG.get_or_init(|| std::env::var_os("RYUJINX_DIAG_STATS").is_some()) {
                        static BL_CNT: AtomicU64 = AtomicU64::new(0);
                        let n = BL_CNT.fetch_add(1, Ordering::Relaxed);
                        if n < 12 {
                            let mut diff_pages = 0usize;
                            let mut first_pg = usize::MAX;
                            let mut last_pg = 0usize;
                            let total_pages = data.len().div_ceil(4096);
                            for (pg, (a, b)) in prev.chunks(4096).zip(data.chunks(4096)).enumerate()
                            {
                                if a != b {
                                    diff_pages += 1;
                                    if first_pg == usize::MAX {
                                        first_pg = pg;
                                    }
                                    last_pg = pg;
                                }
                            }
                            let addr = ryujinx_memory::range::AddressRange::address(
                                &self.range().get_sub_range(0),
                            );
                            eprintln!(
                                "[diag-tup-bl] #{n} addr={addr:#x} {}x{} {:?} diff_pages={diff_pages}/{total_pages} span=[{first_pg}..={last_pg}]",
                                info.width, info.height, info.format_info.format,
                            );
                        }
                    }
                }
                // Linear 2D single-mip, single-layer host-compatible unscaled
                // fast path: upload only the changed row band `[min_y, max_y)`.
                let caps = self.context.capabilities();
                let fmt = info.format_info;
                let bpp = usize::from(fmt.bytes_per_pixel.max(1));
                let row_bytes = (info.width.max(0) as usize).saturating_mul(bpp);
                let stride = usize::try_from(info.stride).unwrap_or(0);
                if info.is_linear
                    && info.target == Target::Texture2D
                    && info.levels == 1
                    && info.get_layers() == 1
                    && info.height > 1
                    && row_bytes > 0
                    && stride >= row_bytes
                    && (scale - 1.0).abs() <= f32::EPSILON
                    && !needs_host_format_conversion(fmt.format, info.target, caps)
                    && stride.saturating_mul(info.height as usize) <= data.len()
                {
                    let h = info.height as usize;
                    let mut min_y = h;
                    let mut max_y = 0usize;
                    for y in 0..h {
                        let off = y * stride;
                        if prev[off..off + row_bytes] != data[off..off + row_bytes] {
                            if min_y == h {
                                min_y = y;
                            }
                            max_y = y + 1;
                        }
                    }
                    if min_y < max_y {
                        let band_h = max_y - min_y;
                        // Only take partial band path when it actually saves upload work.
                        if band_h * 4 <= h * 3 {
                            let band_bytes = band_h * row_bytes;
                            let mut band = Vec::with_capacity(band_bytes);
                            for y in min_y..max_y {
                                let off = y * stride;
                                band.extend_from_slice(&data[off..off + row_bytes]);
                                prev[off..off + row_bytes]
                                    .copy_from_slice(&data[off..off + row_bytes]);
                            }
                            let region = ryujinx_graphics_gal::Rectangle::new(
                                0,
                                min_y as i32,
                                info.width,
                                band_h as i32,
                            );
                            let mut state = self.state.write();
                            if let Some(host_texture) = state.host_texture.as_ref() {
                                host_texture.set_data_region(band, 0, 0, region);
                                state.has_data = true;
                                state.current_data = Some(prev);
                                uploaded_bytes = band_bytes as u64;
                                did_partial_or_skip = true;
                            }
                        }
                    } else {
                        // Only stride padding differed; all live pixels unchanged.
                        let mut state = self.state.write();
                        state.current_data = Some(data);
                        state.has_data = true;
                        return;
                    }
                } else if !info.is_linear
                    && info.target == Target::Texture2D
                    && info.levels == 1
                    && info.get_layers() == 1
                    && info.samples() == 1
                    && info.gob_blocks_in_z == 1
                    && info.gob_blocks_in_tile_x == 1
                    && fmt.block_width == 1
                    && fmt.block_height == 1
                    && !fmt.format.is_depth_or_stencil()
                    && info.width > 0
                    && info.height > 0
                    && matches!(bpp, 1 | 2 | 4 | 8 | 16)
                    && (scale - 1.0).abs() <= f32::EPSILON
                    && !needs_host_format_conversion(fmt.format, info.target, caps)
                {
                    // Block-linear 2D single-mip, single-layer host-compatible unscaled
                    // partial dirty-GOB-tile upload: compares 512B*gob_y blocks against
                    // `prev`, coalesces dirty horizontal spans per block row, tightens
                    // to 8-pixel GOB vertical bounds, and batches ONLY the changed
                    // sub-rectangles via `upload_sparse_regions` (10-15x faster on 4K
                    // partial UI/HUD textures like Switch 2 Welcome Tour).
                    let mut eff_gob_y = info.gob_blocks_in_y.max(1);
                    while info.height <= (eff_gob_y >> 1) * 8 && eff_gob_y != 1 {
                        eff_gob_y >>= 1;
                    }
                    let bpp_i32 = bpp as i32;
                    let blocks_x = ((info.width * bpp_i32) + 63) / 64;
                    let block_h_px = eff_gob_y * 8;
                    let blocks_y = (info.height + block_h_px - 1) / block_h_px;
                    let block_bytes = 512usize * (eff_gob_y as usize);
                    let rob_size = (blocks_x as usize) * block_bytes;
                    let total_blocks = (blocks_x as usize) * (blocks_y as usize);
                    if total_blocks > 0 && (blocks_y as usize) * rob_size <= data.len() {
                        const MAX_CLEAN_GAP_BLOCKS: i32 = 4;
                        let mut dirty_runs: Vec<(i32, i32, i32)> = Vec::new();
                        let mut dirty_blocks = 0usize;
                        let mut too_dirty = false;
                        'scan_rows: for by in 0..blocks_y {
                            let row_off = (by as usize) * rob_size;
                            let mut run_start: Option<i32> = None;
                            let mut run_end: i32 = 0;
                            let mut clean_gap: i32 = 0;
                            for bx in 0..blocks_x {
                                let off = row_off + (bx as usize) * block_bytes;
                                if prev[off..off + block_bytes] != data[off..off + block_bytes] {
                                    dirty_blocks += 1;
                                    if dirty_blocks * 4 > total_blocks * 3 {
                                        too_dirty = true;
                                        break 'scan_rows;
                                    }
                                    if run_start.is_none() {
                                        run_start = Some(bx);
                                    }
                                    run_end = bx;
                                    clean_gap = 0;
                                } else if let Some(rs) = run_start {
                                    clean_gap += 1;
                                    if clean_gap > MAX_CLEAN_GAP_BLOCKS {
                                        dirty_runs.push((by, rs, run_end));
                                        run_start = None;
                                        clean_gap = 0;
                                    }
                                }
                            }
                            if let Some(rs) = run_start {
                                dirty_runs.push((by, rs, run_end));
                            }
                        }
                        if !too_dirty && dirty_blocks == 0 {
                            // Only tail alignment padding beyond `blocks_y * rob_size` differed.
                            let mut state = self.state.write();
                            state.current_data = Some(data);
                            state.has_data = true;
                            return;
                        }
                        if !too_dirty && !dirty_runs.is_empty() {
                            let px_per_gob = 64 / bpp_i32;
                            let mut batch: Vec<(
                                i32,
                                i32,
                                ryujinx_graphics_gal::Rectangle<i32>,
                                Vec<u8>,
                            )> = Vec::with_capacity(dirty_runs.len());
                            let mut batch_bytes = 0u64;
                            for (by, bx0, bx1) in dirty_runs {
                                let row_off = (by as usize) * rob_size;
                                let mut gy_min = eff_gob_y;
                                let mut gy_max = 0i32;
                                for bx in bx0..=bx1 {
                                    let b_off = row_off + (bx as usize) * block_bytes;
                                    for gy in 0..eff_gob_y {
                                        let g_off = b_off + (gy as usize) * 512;
                                        if prev[g_off..g_off + 512] != data[g_off..g_off + 512] {
                                            if gy < gy_min {
                                                gy_min = gy;
                                            }
                                            if gy > gy_max {
                                                gy_max = gy;
                                            }
                                        }
                                    }
                                    prev[b_off..b_off + block_bytes]
                                        .copy_from_slice(&data[b_off..b_off + block_bytes]);
                                }
                                if gy_min <= gy_max {
                                    let x0 = bx0 * px_per_gob;
                                    let x1 = ((bx1 + 1) * px_per_gob).min(info.width);
                                    let y0 = by * block_h_px + gy_min * 8;
                                    let y1 = (by * block_h_px + (gy_max + 1) * 8).min(info.height);
                                    if x0 < x1 && y0 < y1 {
                                        let rw = x1 - x0;
                                        let rh = y1 - y0;
                                        let pixels = ryujinx_graphics_texture::layout_converter::deswizzle_block_linear_rect(
                                            info.width,
                                            info.height,
                                            x0,
                                            y0,
                                            rw,
                                            rh,
                                            bpp_i32,
                                            eff_gob_y,
                                            &data,
                                            info.ampere_gob,
                                        );
                                        batch_bytes =
                                            batch_bytes.saturating_add(pixels.len() as u64);
                                        batch.push((
                                            0,
                                            0,
                                            ryujinx_graphics_gal::Rectangle::new(x0, y0, rw, rh),
                                            pixels,
                                        ));
                                    }
                                }
                            }
                            if batch.is_empty() {
                                // Only clipped edge-GOB padding bytes changed.
                                let mut state = self.state.write();
                                state.current_data = Some(prev);
                                state.has_data = true;
                                return;
                            }
                            let mut state = self.state.write();
                            if let Some(host_texture) = state.host_texture.as_ref() {
                                host_texture.upload_sparse_regions(batch);
                                state.has_data = true;
                                state.current_data = Some(prev);
                                uploaded_bytes = batch_bytes;
                                did_partial_or_skip = true;
                            }
                        }
                    }
                }
            }
        }

        if !did_partial_or_skip {
            let host_data = self.convert_full_to_host_data(&data);
            let _ = self.upload_1x_host_data(host_data);
            let mut state = self.state.write();
            state.has_data = true;
            if should_store_cmp {
                state.current_data = Some(data);
            }
        }
        if let Some(t0) = diag_t0 {
            let ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(0);
            let addr = ryujinx_memory::range::AddressRange::address(&self.range().get_sub_range(0));
            record_diag_texture_upload(
                addr,
                info.width,
                info.height,
                info.get_layers(),
                info.levels,
                info.is_linear,
                info.format_info.format,
                uploaded_bytes,
                ns,
            );
        }
    }

    /// Converts the complete guest contents to host format, reusing a previous
    /// CPU ASTC decode of identical guest bytes when one is still cached.
    fn convert_full_to_host_data(&self, data: &[u8]) -> Vec<u8> {
        let info = self.info();
        let caps = self.context.capabilities();
        if caps.supports_astc_compression
            || !self.is_astc_format
            || data.len() < host_data_cache::MIN_GUEST_BYTES
        {
            return self.convert_to_host_compatible_format(data, 0, false);
        }
        let recompress = texture_compatibility::can_recompress_astc_to_bc7(
            info.target,
            caps,
            self.recompresses_astc(),
        );
        let key = HostDataKey::for_texture(&info, &self.size_info, data, recompress);
        host_data_cache::get_or_convert(key, || {
            self.convert_to_host_compatible_format(data, 0, false)
        })
    }

    /// Whether the texture has had its data loaded from guest memory.
    #[must_use]
    pub fn has_data(&self) -> bool {
        self.state.read().has_data
    }

    /// Deswizzles guest texel `data` into the host-compatible linear layout for
    /// mip `level` (`single` = only that one level/layer), then CPU-decodes or
    /// -converts any format the host GPU cannot sample natively. Mirrors C#
    /// `Texture.ConvertToHostCompatibleFormat` in full.
    ///
    /// Linear textures are de-strided; block-linear textures are converted
    /// through the multi-level GOB layout converter. The deswizzled data is then
    /// passed through `convert_host_incompatible_format`, which decodes ASTC /
    /// ETC2 / `BCn` and converts the narrow packed formats (R4G4, R5G6B5, …) to the
    /// uncompressed format that [`texture_compatibility::to_host_compatible_format`]
    /// selects for the host texture, keeping the data and host format consistent.
    #[must_use]
    pub fn convert_to_host_compatible_format(
        &self,
        data: &[u8],
        level: i32,
        single: bool,
    ) -> Vec<u8> {
        let info = self.info();

        let width = (info.width >> level).max(1);
        let height = (info.height >> level).max(1);
        let depth = (info.get_depth() >> level).max(1);
        let layers = if single { 1 } else { info.get_layers() };
        let levels = if single { 1 } else { info.levels - level };
        let slice_depth = if single { 1 } else { depth };

        let fmt = info.format_info;
        let block_width = i32::from(fmt.block_width);
        let block_height = i32::from(fmt.block_height);
        let bytes_per_pixel = i32::from(fmt.bytes_per_pixel);

        let linear = if info.is_linear {
            convert_linear_strided_to_linear(
                width,
                height,
                block_width,
                block_height,
                info.stride,
                info.stride,
                bytes_per_pixel,
                data,
            )
        } else {
            convert_block_linear_to_linear_multilevel_with_order(
                width,
                height,
                depth,
                slice_depth,
                levels,
                layers,
                block_width,
                block_height,
                bytes_per_pixel,
                info.gob_blocks_in_y,
                info.gob_blocks_in_z,
                info.gob_blocks_in_tile_x,
                &self.size_info,
                data,
                info.ampere_gob,
            )
        };

        convert_host_incompatible_format(
            linear,
            &HostFormatConversion {
                format: fmt.format,
                target: info.target,
                block_width,
                block_height,
                width,
                height,
                slice_depth,
                levels,
                layers,
            },
            self.context.capabilities(),
            self.recompresses_astc(),
        )
    }

    /// Re-swizzles host-linear `data` back into the texture's guest memory
    /// layout, writing the result into `output`, for mip `level` (`single` =
    /// only that one level/layer). Mirrors C#
    /// `Texture.ConvertFromHostCompatibleFormat` — the inverse of
    /// [`Self::convert_to_host_compatible_format`].
    ///
    /// Linear textures are re-strided; block-linear textures are re-tiled
    /// through the multi-level GOB layout converter. Texture-buffer targets are
    /// not swizzled (their host and guest layouts are identical), so `output` is
    /// left untouched for them, matching C#.
    ///
    /// `output` must be pre-sized to the texture's guest range; the converter
    /// writes into it at the computed swizzled offsets. Padding regions not
    /// covered by pixel data keep their prior `output` contents.
    pub fn convert_from_host_compatible_format(
        &self,
        output: &mut Vec<u8>,
        data: &[u8],
        level: i32,
        single: bool,
    ) {
        let info = self.info();

        if info.target == Target::TextureBuffer {
            return;
        }

        let fmt = info.format_info;
        let block_width = i32::from(fmt.block_width);
        let block_height = i32::from(fmt.block_height);
        let bytes_per_pixel = i32::from(fmt.bytes_per_pixel);

        if info.is_linear {
            // The linear branch re-strides against the full (unshifted)
            // dimensions, matching C# (linear textures carry no mip chain here).
            convert_linear_to_linear_strided(
                output,
                info.width,
                info.height,
                block_width,
                block_height,
                info.stride,
                bytes_per_pixel,
                data,
            );
        } else {
            let width = (info.width >> level).max(1);
            let height = (info.height >> level).max(1);
            let depth = (info.get_depth() >> level).max(1);
            let layers = if single { 1 } else { info.get_layers() };
            let levels = if single { 1 } else { info.levels - level };
            let slice_depth = if single { 1 } else { depth };

            convert_linear_to_block_linear_multilevel_with_order(
                output,
                width,
                height,
                depth,
                slice_depth,
                levels,
                layers,
                block_width,
                block_height,
                bytes_per_pixel,
                info.gob_blocks_in_y,
                info.gob_blocks_in_z,
                info.gob_blocks_in_tile_x,
                &self.size_info,
                data,
                info.ampere_gob,
            );
        }
    }

    /// Reads the host texture's pixels and re-swizzles them into the texture's
    /// guest memory layout, returning the guest-layout bytes. Mirrors C#
    /// `Texture.GetTextureDataFromGpu`, down/up-blitting through a cached 1x
    /// flush texture whenever `scale_factor != 1.0`. If no host texture is
    /// allocated, the zero-filled guest buffer is returned unchanged.
    #[must_use]
    pub fn get_texture_data_from_gpu(&self) -> Vec<u8> {
        let info = self.info();
        let range = self.range();
        let preserve_gob_padding = !info.is_linear
            && info.target != Target::TextureBuffer
            && (info
                .width
                .saturating_mul(i32::from(info.format_info.bytes_per_pixel)))
                % 64
                != 0;
        let mut output = if preserve_gob_padding {
            self.physical_memory.get_span_multi(&range, false)
        } else {
            vec![0u8; range.total_size() as usize]
        };
        let data = {
            let mut state = self.state.write();
            if state.host_texture.is_none() {
                Vec::new()
            } else if (state.scale_factor - 1.0).abs() <= f32::EPSILON {
                state
                    .host_texture
                    .as_ref()
                    .map_or_else(Vec::new, ryujinx_graphics_gal::Texture::get_data)
            } else {
                let info = state.info;
                let scale = state.scale_factor;
                let caps = self.context.capabilities();
                let recomp = self.recompresses_astc();
                let src_ci = get_create_info_with_recompression(&info, caps, scale, recomp);
                let dst_ci = get_create_info_with_recompression(&info, caps, 1.0, recomp);
                self.touch_staging();
                if state.flush_host_texture.is_none() {
                    state.flush_host_texture = Some(self.context.renderer().create_texture(dst_ci));
                }
                let TextureState {
                    host_texture,
                    flush_host_texture,
                    last_written_format,
                    ..
                } = &*state;
                if let (Some(host_tex), Some(flush_tex)) =
                    (host_texture.as_ref(), flush_host_texture.as_ref())
                {
                    if can_scale_blit_info(&info) {
                        let override_fmt =
                            resolve_blit_format(&src_ci, &dst_ci, *last_written_format);
                        blit_host_texture_scaled(
                            host_tex,
                            &src_ci,
                            flush_tex,
                            &dst_ci,
                            &info,
                            override_fmt,
                        );
                    }
                    flush_tex.get_data()
                } else {
                    Vec::new()
                }
            }
        };
        if !data.is_empty() {
            if self.info().target == Target::TextureBuffer {
                let copy_len = output.len().min(data.len());
                output[..copy_len].copy_from_slice(&data[..copy_len]);
            } else {
                self.convert_from_host_compatible_format(&mut output, &data, 0, false);
            }
        }
        output
    }

    /// Writes the texture's GPU-side data back to guest memory without
    /// triggering write-tracking notifications (mirrors C#
    /// `Texture.FlushTextureDataToGuest(tracked: false)`).
    pub fn flush_texture_data_to_guest(&self) {
        self.flush_texture_data_to_guest_tracked(false);
    }

    /// Writes the texture's GPU-side data back to guest memory. Mirrors C#
    /// `Texture.FlushTextureDataToGuest(tracked)` — the host pixels are read,
    /// re-swizzled into the guest layout, and written ONLY across the texture's
    /// active subresource regions so inter-layer mip gaps in guest memory are
    /// never clobbered.
    ///
    /// When `tracked` is `false` (eviction, DMA readback), writes use
    /// `write_untracked_multi` so sub-page sibling textures sharing the same
    /// 4 KiB page are not falsely marked CPU-dirty.
    pub fn flush_texture_data_to_guest_tracked(&self, tracked: bool) {
        let output = self.get_texture_data_from_gpu();
        let range = self.range();
        let regions = self.size_info.all_regions();
        let write_slice = |sub_range: &MultiRange, bytes: &[u8]| {
            if tracked {
                self.physical_memory.write_multi(sub_range, bytes);
            } else {
                self.physical_memory.write_untracked_multi(sub_range, bytes);
            }
        };

        if let [only] = regions.as_slice() {
            if only.offset == 0 && usize::try_from(only.size).ok() == Some(output.len()) {
                write_slice(&range, &output);
                return;
            }
        }

        for region in regions {
            let Ok(start) = usize::try_from(region.offset) else {
                continue;
            };
            let Ok(size) = usize::try_from(region.size) else {
                continue;
            };
            let end = start.saturating_add(size).min(output.len());
            if start < end {
                let sub_range = range.slice(start as u64, (end - start) as u64);
                write_slice(&sub_range, &output[start..end]);
            }
        }
    }

    /// Flushes the texture's data back to guest memory without write tracking
    /// if the format permits it. Mirrors C# `Texture.Flush(false)`.
    pub fn flush(&self) {
        self.flush_tracked(false);
    }

    /// Flushes the texture's data back to guest memory if the format permits it.
    /// Mirrors C# `Texture.Flush(tracked)`: gated on
    /// [`can_texture_flush`](crate::image::texture_compatibility::can_texture_flush)
    /// (host-incompatible and multisample textures cannot be flushed).
    pub fn flush_tracked(&self, tracked: bool) {
        let info = self.info();
        let enable_recompression = self.recompresses_astc();
        if crate::image::texture_compatibility::can_texture_flush(
            &info,
            self.context.capabilities(),
            enable_recompression,
        ) {
            self.flush_texture_data_to_guest_tracked(tracked);
        }
    }

    /// Records the guest format of the most recent GPU write on this texture's
    /// root storage so scaled blits preserve raw bits across format-aliased views
    /// (e.g. `R11G11B10Float` rendered over an `R16G16Float` backing image).
    fn record_storage_written_format(&self, info: &TextureInfo) {
        if self.is_view_texture {
            if let Some(storage) = self.parent_storage.read().clone() {
                let mut ss = storage.state.write();
                let s_fmt = ss.info.format_info;
                let v_fmt = info.format_info;
                let next = (v_fmt.format != s_fmt.format
                    && v_fmt.bytes_per_pixel == s_fmt.bytes_per_pixel
                    && !v_fmt.is_compressed()
                    && !s_fmt.is_compressed()
                    && !v_fmt.format.is_depth_or_stencil()
                    && !s_fmt.format.is_depth_or_stencil())
                .then_some(v_fmt.format);
                if ss.last_written_format != next {
                    ss.last_written_format = next;
                }
            }
        } else if self.state.read().last_written_format.is_some() {
            self.state.write().last_written_format = None;
        }
    }

    /// Signal that the GPU modified this texture's region. Mirrors C#
    /// `Texture.SignalModified`. No-op if no group is attached.
    pub fn signal_modified(&self)
    where
        R: 'static,
    {
        let info = {
            let mut state = self.state.write();
            state.current_data = None;
            if !self.is_view_texture {
                state.last_written_format = None;
            }
            state.info
        };
        if self.is_view_texture {
            self.record_storage_written_format(&info);
        }
        let slices = info.get_slices();
        let levels = info.levels;
        self.with_group(|g| {
            g.signal_modified_range(self.first_layer, self.first_level, slices, levels);
        });
        if !self.is_view_texture {
            self.gpu_modified_fast.store(true, Ordering::Release);
        }
        if self.has_copy_links.load(Ordering::Acquire) || self.is_view_texture {
            self.notify_copy_dependents(self.first_layer, self.first_level, slices, levels);
        }
        if self.is_linear_hint {
            if let Some(storage) = self.storage_texture_from_ref() {
                storage.schedule_linear_readback(false);
            }
        }
        if !self.is_sparse_virtual() && super::sparse_virtual_texture::has_active_sparse_pages() {
            super::sparse_virtual_texture::notify_gpu_modified_range(&self.range.read());
        }
    }

    /// Lock-free fast-path [`Self::signal_modified`] for direct-from-pool
    /// bindless `IMAGE_STORE` arrays (which expose all compatible pool textures
    /// on every dispatch). Avoids repeated multi-lock sweeps across thousands of
    /// static textures when the texture is already marked GPU-modified, has no
    /// dirty CPU pages, no alias copy links, is not a linear readback target,
    /// and no sparse virtual textures are active.
    #[inline]
    pub fn signal_modified_bindless(&self)
    where
        R: 'static,
    {
        if !self.is_view_texture
            && self.gpu_modified_fast.load(Ordering::Acquire)
            && !self.group_dirty.load(Ordering::Acquire)
            && !self.has_copy_links.load(Ordering::Acquire)
            && !self.is_linear_hint
            && !super::sparse_virtual_texture::has_active_sparse_pages()
        {
            return;
        }
        self.signal_modified();
    }

    /// Signal that this texture is being bound (or unbound) as a GPU write
    /// target. Mirrors C# `Texture.SignalModifying`. No-op if no group.
    pub fn signal_modifying(&self, bound: bool)
    where
        R: 'static,
    {
        let info = self.info();
        let slices = info.get_slices();
        let levels = info.levels;
        if bound {
            self.record_storage_written_format(&info);
        }
        if let Some(storage) = self.storage_texture_from_ref() {
            if bound {
                storage.active_bind_count.fetch_add(1, Ordering::AcqRel);
            } else {
                let mut cur = storage.active_bind_count.load(Ordering::Acquire);
                while let Err(next) = storage.active_bind_count.compare_exchange_weak(
                    cur,
                    (cur - 1).max(0),
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    cur = next;
                }
            }
        }
        self.with_group(|g| {
            g.signal_modifying_range(self.first_layer, self.first_level, slices, levels, bound);
        });
        self.notify_copy_dependents(self.first_layer, self.first_level, slices, levels);
        if let Some(storage) = self.storage_texture_from_ref() {
            storage.schedule_linear_readback(!bound);
        }
        if !bound && !self.is_sparse_virtual() {
            super::sparse_virtual_texture::notify_gpu_modified_range(&self.range.read());
        }
    }

    /// Whether this texture can be copied directly into a host linear buffer
    /// via `GalTexture::copy_to_buffer` without CPU format conversion or
    /// resolution down-blitting (single-mip, single-slice, 1x-scaled,
    /// uncompressed, non-depth/stencil 2D texture with native host layout).
    #[must_use]
    pub fn supports_direct_buffer_copy(&self) -> bool {
        if self.is_disposed() {
            return false;
        }
        let state = self.state.read();
        if state.host_texture.is_none() || (state.scale_factor - 1.0).abs() > f32::EPSILON {
            return false;
        }
        let info = state.info;
        info.target == Target::Texture2D
            && info.levels == 1
            && info.get_slices() == 1
            && info.samples_in_x == 1
            && info.samples_in_y == 1
            && !info.format_info.is_compressed()
            && !info.format_info.format.is_depth_or_stencil()
            && !needs_host_format_conversion(
                info.format_info.format,
                info.target,
                self.context.capabilities(),
            )
    }

    /// Returns true if this root storage texture is a linear color render target
    /// eligible for asynchronous host-visible staging readback on CPU reads.
    fn supports_linear_readback(&self) -> bool {
        if self.is_view_texture || self.is_disposed() {
            return false;
        }
        let state = self.state.read();
        let info = state.info;
        state.host_texture.is_some()
            && info.is_linear
            && info.target != Target::TextureBuffer
            && !info.format_info.is_compressed()
            && !info.format_info.format.is_depth_or_stencil()
            && info.samples_in_x == 1
            && info.samples_in_y == 1
            && info.width > 0
            && info.height > 0
    }

    /// Queue a GPU-to-CPU linear readback sync action.
    ///
    /// On `unbind` from being a render target, a texture that the CPU reads often
    /// gets its host sync right away (C# `TextureGroupHandle.SignalModifying`).
    /// Any other is copied along with the next host sync, which the guest has to
    /// wait for before reading anyway: forcing one for each unbind would split up
    /// the frame for nothing.
    fn schedule_linear_readback(&self, unbind: bool)
    where
        R: 'static,
    {
        if !self.supports_linear_readback() {
            return;
        }
        let (need_register, force_sync) = {
            let mut rb = self.readback.lock();
            let need_register = !rb.sync_action_registered;
            rb.sync_action_registered = true;
            (need_register, unbind && rb.is_read_often())
        };
        if need_register {
            let weak = self.self_weak.read().clone();
            self.context
                .register_sync_action(Box::new(TextureLinearReadbackSyncAction(weak)), false);
        }
        if force_sync {
            self.context
                .create_host_sync_if_needed(HostSyncFlags::FORCE);
        }
    }

    /// GPU-thread step: copy linear texture pixels into our host-visible staging
    /// buffer so CPU read faults can read them lock-free after `wait_sync`.
    fn copy_linear_to_flush_buffer(&self) {
        if !self.supports_linear_readback() {
            return;
        }
        let (info, scale) = {
            let state = self.state.read();
            (state.info, state.scale_factor)
        };
        let row_bytes =
            (info.width as u64).saturating_mul(u64::from(info.format_info.bytes_per_pixel.max(1)));
        let stride_u = u64::try_from(info.stride).unwrap_or(0).max(row_bytes);
        let needed = stride_u
            .saturating_mul(info.height as u64)
            .max(self.range().total_size())
            .max(4);
        if needed > 64 * 1024 * 1024 || needed > i32::MAX as u64 {
            return;
        }
        let fb = {
            let mut rb = self.readback.lock();
            if rb.flush_buffer == BufferHandle::NULL || rb.flush_buffer_size < needed {
                let old = rb.flush_buffer;
                let new_fb = self
                    .context
                    .renderer()
                    .create_buffer(needed as i32, BufferAccess::STREAM);
                if new_fb == BufferHandle::NULL {
                    return;
                }
                rb.flush_buffer = new_fb;
                rb.flush_buffer_size = needed;
                if old != BufferHandle::NULL {
                    self.context.renderer().delete_buffer(old);
                }
            }
            rb.modify_flush_balance(-FLUSH_BALANCE_WRITE_COST);
            rb.flush_buffer
        };
        let buf_range = BufferRange::new(fb, 0, needed as i32);
        if (scale - 1.0).abs() <= f32::EPSILON {
            let state = self.state.read();
            if let Some(host) = state.host_texture.as_ref() {
                host.copy_to_buffer(buf_range, 0, 0, info.stride);
            }
        } else {
            let mut state = self.state.write();
            let caps = self.context.capabilities();
            let recomp = self.recompresses_astc();
            let src_ci = get_create_info_with_recompression(&info, caps, scale, recomp);
            let dst_ci = get_create_info_with_recompression(&info, caps, 1.0, recomp);
            self.touch_staging();
            if state.flush_host_texture.is_none() {
                state.flush_host_texture = Some(self.context.renderer().create_texture(dst_ci));
            }
            let TextureState {
                host_texture,
                flush_host_texture,
                last_written_format,
                ..
            } = &*state;
            if let (Some(host), Some(flush_tex)) =
                (host_texture.as_ref(), flush_host_texture.as_ref())
            {
                if can_scale_blit_info(&info) {
                    let override_fmt = resolve_blit_format(&src_ci, &dst_ci, *last_written_format);
                    blit_host_texture_scaled(
                        host,
                        &src_ci,
                        flush_tex,
                        &dst_ci,
                        &info,
                        override_fmt,
                    );
                }
                flush_tex.copy_to_buffer(buf_range, 0, 0, info.stride);
            }
        }
    }

    /// Arm CPU read-fault callbacks on every memory tracking handle of this
    /// texture's group so guest CPU reads flush the staging buffer into RAM.
    fn arm_linear_readback_action(&self)
    where
        R: 'static,
    {
        let weak = self.self_weak.read().clone();
        let cb: Arc<dyn Fn(u64, u64) + Send + Sync> = Arc::new(move |_addr, _sz| {
            if let Some(tex) = weak.upgrade() {
                tex.external_flush_linear();
            }
        });
        let _ = self.with_group(|g| g.register_read_action_all(&cb));
    }

    /// CPU-thread read-fault handler: wait for the GPU staging copy sync and
    /// write the linear texture bytes into guest physical memory untracked.
    fn external_flush_linear(&self) {
        if self.is_disposed() {
            return;
        }
        let (fb, fb_size, sync) = {
            let mut rb = self.readback.lock();
            rb.modify_flush_balance(FLUSH_BALANCE_INCREMENT);
            (rb.flush_buffer, rb.flush_buffer_size, rb.flushed_sync)
        };
        if fb == BufferHandle::NULL || fb_size == 0 {
            return;
        }
        self.context.renderer().wait_sync(sync);
        let data = self
            .context
            .renderer()
            .get_buffer_data_synced(fb, 0, fb_size as i32);
        if data.is_empty() {
            return;
        }
        let range = self.range();
        let write_len = data.len().min(range.total_size() as usize);
        if write_len > 0 {
            let sub = range.slice(0, write_len as u64);
            self.physical_memory
                .write_untracked_multi(&sub, &data[..write_len]);
        }
    }

    /// This texture's node in the `AutoDeleteCache` LRU list, if cached.
    pub fn cache_node(&self) -> Option<NodeId> {
        *self.cache_node.read()
    }

    /// Set (or clear) this texture's `AutoDeleteCache` LRU node.
    pub fn set_cache_node(&self, node: Option<NodeId>) {
        *self.cache_node.write() = node;
    }

    // -- Texture matching --

    /// Strict comparison: checks if this texture matches the given info.
    pub fn is_exact_match(
        &self,
        info: &TextureInfo,
        flags: TextureSearchFlags,
    ) -> TextureMatchQuality {
        let state = self.state.read();
        let for_sampler = flags.contains(TextureSearchFlags::FOR_SAMPLER);

        let match_quality = texture_compatibility::format_matches(
            &state.info,
            info,
            for_sampler,
            flags.contains(TextureSearchFlags::DEPTH_ALIAS),
        );

        if match_quality == TextureMatchQuality::NoMatch {
            return match_quality;
        }

        if !texture_compatibility::layout_matches(&state.info, info) {
            return TextureMatchQuality::NoMatch;
        }

        if !texture_compatibility::size_matches(&state.info, info, for_sampler) {
            return TextureMatchQuality::NoMatch;
        }

        if flags.contains(TextureSearchFlags::FOR_SAMPLER)
            && !texture_compatibility::sampler_params_matches(&state.info, info)
        {
            return TextureMatchQuality::NoMatch;
        }

        if flags.contains(TextureSearchFlags::FOR_COPY) {
            let ms_target_compatible = state.info.target == Target::Texture2DMultisample
                && info.target == Target::Texture2D;

            if !ms_target_compatible
                && !texture_compatibility::target_and_samples_compatible(&state.info, info)
            {
                return TextureMatchQuality::NoMatch;
            }
        } else if !texture_compatibility::target_and_samples_compatible(&state.info, info) {
            return TextureMatchQuality::NoMatch;
        }

        if state.info.levels == info.levels {
            match_quality
        } else {
            TextureMatchQuality::NoMatch
        }
    }

    /// Checks if a view can be created from this texture with the given parameters.
    pub fn is_view_compatible(
        &self,
        info: &TextureInfo,
        range: &MultiRange,
        exact_size: bool,
        layer_size: i32,
        caps: &Capabilities,
        flags: TextureSearchFlags,
    ) -> (TextureViewCompatibility, i32, i32) {
        let state = self.state.read();
        let mut result = TextureViewCompatibility::Full;

        let enable_recompression = self.recompresses_astc();
        result = texture_compatibility::propagate_view_compatibility(
            result,
            texture_compatibility::view_format_compatible(
                &state.info,
                info,
                caps,
                flags,
                enable_recompression,
            ),
        );

        if result != TextureViewCompatibility::Incompatible {
            result = texture_compatibility::propagate_view_compatibility(
                result,
                texture_compatibility::view_target_compatible(&state.info, info, caps),
            );

            let both_ms = state.info.target.is_multisample() && info.target.is_multisample();
            if both_ms
                && (state.info.samples_in_x != info.samples_in_x
                    || state.info.samples_in_y != info.samples_in_y)
            {
                result = TextureViewCompatibility::Incompatible;
            }

            if result == TextureViewCompatibility::Full
                && state.info.format_info.format != info.format_info.format
                && !self.context.capabilities().supports_mismatching_view_format
            {
                result = TextureViewCompatibility::CopyOnly;
            }
        }

        if result == TextureViewCompatibility::Incompatible {
            return (TextureViewCompatibility::Incompatible, 0, 0);
        }

        let self_range = self.range.read();
        let offset = self_range.find_offset(range);

        if offset < 0 {
            return (TextureViewCompatibility::LayoutIncompatible, 0, 0);
        }

        let (first_layer, first_level) = match self.size_info.find_view(offset) {
            Some((layer, level)) => (layer, level),
            None => return (TextureViewCompatibility::LayoutIncompatible, 0, 0),
        };

        if !texture_compatibility::view_layout_compatible(&state.info, info, first_level) {
            return (TextureViewCompatibility::LayoutIncompatible, 0, 0);
        }

        if info.get_slices() > 1 && self.size_info.layer_size != layer_size {
            return (TextureViewCompatibility::LayoutIncompatible, 0, 0);
        }

        result = texture_compatibility::propagate_view_compatibility(
            result,
            texture_compatibility::view_size_matches(&state.info, info, exact_size, first_level),
        );
        result = texture_compatibility::propagate_view_compatibility(
            result,
            texture_compatibility::view_sub_images_in_bounds(
                &state.info,
                info,
                first_layer,
                first_level,
            ),
        );

        (result, first_layer, first_level)
    }

    /// Checks if two targets have the same dimensionality.
    fn is_same_dimensions_target(info_target: Target, target: Target) -> bool {
        match info_target {
            Target::Texture1D | Target::Texture1DArray => {
                matches!(target, Target::Texture1D | Target::Texture1DArray)
            }
            Target::Texture2D | Target::Texture2DArray => {
                matches!(target, Target::Texture2D | Target::Texture2DArray)
            }
            Target::Cubemap | Target::CubemapArray => {
                matches!(target, Target::Cubemap | Target::CubemapArray)
            }
            Target::Texture2DMultisample | Target::Texture2DMultisampleArray => {
                matches!(
                    target,
                    Target::Texture2DMultisample | Target::Texture2DMultisampleArray
                )
            }
            Target::Texture3D => target == Target::Texture3D,
            _ => false,
        }
    }

    /// Checks if any data from this texture overlaps with another texture.
    pub fn data_overlaps(&self, other: &Self, compatibility: TextureViewCompatibility) -> bool {
        let state = self.state.read();
        let other_state = other.state.read();

        if compatibility == TextureViewCompatibility::LayoutIncompatible
            && state.info.gob_blocks_in_z > 1
            && state.info.gob_blocks_in_z == other_state.info.gob_blocks_in_z
        {
            return false;
        }

        let self_range = self.range.read();
        let other_range = other.range.read();

        if self.size_info.all_offsets.len() == 1 && other.size_info.all_offsets.len() == 1 {
            return self_range.overlaps_with(&other_range);
        }

        let self_regions = self.size_info.all_regions();
        let other_regions = other.size_info.all_regions();

        for region in &self_regions {
            let r = self_range.slice(region.offset as u64, region.size as u64);
            for other_region in &other_regions {
                let or = other_range.slice(other_region.offset as u64, other_region.size as u64);
                if r.overlaps_with(&or) {
                    return true;
                }
            }
        }

        false
    }

    /// Sets internal texture information.
    #[allow(dead_code)]
    fn set_info(state: &mut TextureState<R>, info: TextureInfo) {
        state.target = info.target;
        state.width = info.width;
        state.height = info.height;
        state.can_force_anisotropy = can_texture_force_anisotropy(&info);
        state.depth = info.get_depth();
        state.layers = info.get_layers();
        state.info = info;
    }

    /// Blacklists this texture from scaling and resets scale to 1. Mirrors C#
    /// `Texture.BlacklistScale`.
    pub fn blacklist_scale(&self) {
        // Blacklisting is permanent and `set_scale` mirrors it onto every view,
        // so repeat calls (one per storage-image bind) have nothing to do.
        {
            let state = self.state.read();
            if state.scale_mode == TextureScaleMode::Blacklisted
                && (state.scale_factor - 1.0).abs() <= f32::EPSILON
            {
                return;
            }
        }
        if let Some(parent) = self.parent_storage.read().clone() {
            parent.blacklist_scale();
            return;
        }
        self.state.write().scale_mode = TextureScaleMode::Blacklisted;
        self.set_scale(1.0);
    }

    /// Propagates resolution scaling state between two textures (e.g. MSAA
    /// copies or DMA texture-to-texture copies). Mirrors C#
    /// `Texture.PropagateScale`.
    pub fn propagate_scale(&self, other: &Self) {
        let self_mode = self.scale_mode();
        let other_mode = other.scale_mode();
        if self_mode == TextureScaleMode::Blacklisted {
            other.blacklist_scale();
        } else if other_mode == TextureScaleMode::Blacklisted {
            self.blacklist_scale();
        } else if self_mode == TextureScaleMode::Scaled {
            other.set_scale(self.scale_factor());
        } else if other_mode == TextureScaleMode::Scaled {
            self.set_scale(other.scale_factor());
        }
    }

    /// Sets the resolution scale of this texture and its views, reallocating
    /// the backing host texture at the new scaled dimensions and copying any
    /// existing pixel contents via GPU blit. Mirrors C# `Texture.SetScale`
    /// (`GetScaledHostTexture` + `ReplaceStorage`).
    pub fn set_scale(&self, scale: f32) {
        if let Some(parent) = self.parent_storage.read().clone() {
            parent.set_scale(scale);
            return;
        }

        let gpu_modified = self.is_gpu_modified();
        let mut old_textures: Vec<R::Texture> = Vec::new();
        let (effective_scale, new_scale_mode, recreated_host) = {
            let mut state = self.state.write();
            let effective_scale = if state.scale_mode == TextureScaleMode::Blacklisted {
                1.0
            } else {
                scale
            };
            let unscaled = state.scale_mode == TextureScaleMode::Blacklisted
                || (state.scale_mode == TextureScaleMode::Undesired
                    && (effective_scale - 1.0).abs() <= f32::EPSILON);
            let new_scale_mode = if unscaled {
                state.scale_mode
            } else {
                TextureScaleMode::Scaled
            };
            let old_scale = state.scale_factor;
            let scale_changed = (old_scale - effective_scale).abs() > f32::EPSILON;
            state.scale_mode = new_scale_mode;
            state.scale_factor = effective_scale;

            let mut recreated = false;
            if scale_changed && state.host_texture.is_some() {
                let info = state.info;
                let caps = self.context.capabilities();
                let recomp = self.recompresses_astc();
                let old_ci = get_create_info_with_recompression(&info, caps, old_scale, recomp);
                let new_ci =
                    get_create_info_with_recompression(&info, caps, effective_scale, recomp);
                self.host_memory_bytes
                    .store(compute_host_memory_bytes(&new_ci), Ordering::Release);
                let new_host = self.context.renderer().create_texture(new_ci);
                if (state.has_data || gpu_modified) && can_scale_blit_info(&info) {
                    if let Some(old_host) = state.host_texture.as_ref() {
                        let override_fmt =
                            resolve_blit_format(&old_ci, &new_ci, state.last_written_format);
                        blit_host_texture_scaled(
                            old_host,
                            &old_ci,
                            &new_host,
                            &new_ci,
                            &info,
                            override_fmt,
                        );
                    }
                }
                if let Some(old) = state.host_texture.replace(new_host) {
                    old_textures.push(old);
                }
                if let Some(old_av) = state.array_view_texture.take() {
                    old_textures.push(old_av);
                }
                if let Some((_, _, old_fv)) = state.format_view_texture.take() {
                    old_textures.push(old_fv);
                }
                if (effective_scale - 1.0).abs() <= f32::EPSILON {
                    if let Some(old_flush) = state.flush_host_texture.take() {
                        old_textures.push(old_flush);
                    }
                    if let Some(old_set) = state.set_host_texture.take() {
                        old_textures.push(old_set);
                    }
                }
                state.invalidated_sequence = state.invalidated_sequence.wrapping_add(1);
                bump_global_texture_invalidate_gen();
                recreated = true;
            }
            (effective_scale, new_scale_mode, recreated)
        };

        for old in old_textures {
            ryujinx_graphics_gal::Texture::release(&old);
        }

        // C#: views follow the storage's new scale factor, scale mode, and host backing.
        let views_snapshot: Vec<Arc<Self>> = self.views.read().clone();
        if views_snapshot.is_empty() {
            return;
        }
        let caps = recreated_host.then(|| self.context.capabilities());
        for view in views_snapshot {
            let view_info = view.info();
            let new_view_host = if let Some(caps_ref) = caps {
                let recomp = self.recompresses_astc();
                let view_ci = get_create_info_with_recompression(
                    &view_info,
                    caps_ref,
                    effective_scale,
                    recomp,
                );
                self.with_host_texture(|host| {
                    host.map(|h| {
                        ryujinx_graphics_gal::Texture::create_view(
                            h,
                            view_ci,
                            view.first_layer,
                            view.first_level,
                        )
                    })
                })
            } else {
                None
            };
            let mut old_view_textures: Vec<R::Texture> = Vec::new();
            {
                let mut view_state = view.state.write();
                view_state.scale_factor = effective_scale;
                view_state.scale_mode = new_scale_mode;
                if let Some(new_vh) = new_view_host {
                    if let Some(old_vh) = view_state.host_texture.replace(new_vh) {
                        old_view_textures.push(old_vh);
                    }
                    if let Some(old_av) = view_state.array_view_texture.take() {
                        old_view_textures.push(old_av);
                    }
                    if let Some((_, _, old_fv)) = view_state.format_view_texture.take() {
                        old_view_textures.push(old_fv);
                    }
                    if (effective_scale - 1.0).abs() <= f32::EPSILON {
                        if let Some(old_flush) = view_state.flush_host_texture.take() {
                            old_view_textures.push(old_flush);
                        }
                        if let Some(old_set) = view_state.set_host_texture.take() {
                            old_view_textures.push(old_set);
                        }
                    }
                    view_state.invalidated_sequence =
                        view_state.invalidated_sequence.wrapping_add(1);
                    bump_global_texture_invalidate_gen();
                }
            }
            for old in old_view_textures {
                ryujinx_graphics_gal::Texture::release(&old);
            }
        }
    }

    /// Marks the texture data as potentially stale.
    pub fn signal_group_dirty(&self) {
        self.state.write().dirty = true;
    }

    /// Marks the modified state as stale.
    pub fn signal_modified_dirty(&self) {
        self.state.write().modified_stale = true;
    }

    /// Creates a `TextureCreateInfo` for the host GPU from this texture's info.
    pub fn make_create_info(&self) -> TextureCreateInfo {
        let state = self.state.read();
        let caps = self.context.capabilities();
        let recomp = self.recompresses_astc();
        get_create_info_with_recompression(&state.info, caps, state.scale_factor, recomp)
    }

    /// Create the backing host texture from this texture's create info, storing
    /// it for use by binding/flush paths. The analogue of C# `Texture` host
    /// allocation (`CreateDefaultTexture`); call once after construction.
    ///
    /// # Panics
    ///
    /// Panics if GPU capabilities are unavailable (see [`Self::make_create_info`]).
    pub fn create_default_host_texture(&self) {
        let create_info = self.make_create_info();
        if !self.is_view_texture {
            self.host_memory_bytes
                .store(compute_host_memory_bytes(&create_info), Ordering::Release);
        }
        let host = self.context.renderer().create_texture(create_info);
        self.state.write().host_texture = Some(host);
    }

    /// Create the backing sparse virtual host texture (`SPARSE_BINDING | SPARSE_RESIDENCY`).
    pub fn create_sparse_host_texture(&self) {
        let create_info = self.make_create_info();
        let host = self.context.renderer().create_texture_sparse(create_info);
        self.state.write().host_texture = Some(host);
    }

    /// Create and attach this texture's [`TextureGroup`], generating its memory
    /// tracking handles from the size info. Mirrors C# `Texture.InitializeGroup`.
    ///
    /// # Panics
    ///
    /// Panics if GPU capabilities are unavailable (see [`Self::make_create_info`]).
    pub fn initialize_group(&self, has_layer_views: bool, has_mip_views: bool) {
        let mut group = TextureGroup::new_with_dirty_flag(
            Arc::clone(&self.context),
            Arc::clone(&self.physical_memory),
            self.info(),
            self.target(),
            self.range(),
            self.size(),
            self.context.capabilities(),
            Vec::new(),
            Arc::clone(&self.group_dirty),
            Arc::clone(&self.in_direct_bindless),
        );
        group.initialize(
            self.size_info.all_offsets.clone(),
            self.size_info.slice_sizes.clone(),
            has_layer_views,
            has_mip_views,
        );
        self.set_group(Box::new(group));
    }
}

/// Compute the host GPU allocation size in bytes for `ci` across all mip
/// levels, array layers/depth slices, and MSAA samples.
#[must_use]
fn compute_host_memory_bytes(ci: &TextureCreateInfo) -> u64 {
    if ci.target == Target::TextureBuffer {
        return 0;
    }
    let bw = u64::try_from(ci.block_width.max(1)).unwrap_or(1);
    let bh = u64::try_from(ci.block_height.max(1)).unwrap_or(1);
    let bpb = u64::try_from(ci.bytes_per_pixel.max(1)).unwrap_or(1);
    let samples = u64::try_from(ci.samples.max(1)).unwrap_or(1);
    let levels = u32::try_from(ci.levels.max(1)).unwrap_or(1);
    let base_w = u64::try_from(ci.width.max(1)).unwrap_or(1);
    let base_h = u64::try_from(ci.height.max(1)).unwrap_or(1);
    let is_3d = ci.target == Target::Texture3D;
    let base_d = u64::try_from(ci.depth.max(1)).unwrap_or(1);
    let mut total = 0u64;
    for lvl in 0..levels {
        let w = (base_w >> lvl).max(1);
        let h = (base_h >> lvl).max(1);
        let d = if is_3d {
            (base_d >> lvl).max(1)
        } else {
            base_d
        };
        let bx = w.div_ceil(bw);
        let by = h.div_ceil(bh);
        total = total.saturating_add(
            bx.saturating_mul(by)
                .saturating_mul(d)
                .saturating_mul(bpb)
                .saturating_mul(samples),
        );
    }
    total
}

/// Returns whether a texture's target/format/sample count supports GPU
/// region-blitting when rescaling between 1x and scaled host storage.
fn can_scale_blit_info(info: &TextureInfo) -> bool {
    info.samples() == 1
        && !info.format_info.is_compressed()
        && matches!(
            info.target,
            Target::Texture2D | Target::Texture2DArray | Target::Cubemap | Target::CubemapArray
        )
}

/// Chooses a common uncompressed color format for scaled blits when `src_ci`
/// and `dst_ci` alias different same-bpp formats or when `src` was most recently
/// written through a format-reinterpreted view (`preferred`).
///
/// Prevents `vkCmdBlitImage` from converting raw aliased bits across unrelated
/// formats (for example decoding `R11G11B10Float` pixels as `R16G16Float`, which
/// zeroes Blue and injects `NaN`/huge Green values on 2x->1x rescaling).
fn resolve_blit_format(
    src_ci: &TextureCreateInfo,
    dst_ci: &TextureCreateInfo,
    preferred: Option<Format>,
) -> Option<Format> {
    let compatible_color = src_ci.block_width == 1
        && src_ci.block_height == 1
        && dst_ci.block_width == 1
        && dst_ci.block_height == 1
        && src_ci.bytes_per_pixel == dst_ci.bytes_per_pixel
        && !src_ci.format.is_depth_or_stencil()
        && !dst_ci.format.is_depth_or_stencil();
    if !compatible_color {
        return None;
    }
    if let Some(pref) = preferred {
        if !pref.is_depth_or_stencil() && (pref != src_ci.format || pref != dst_ci.format) {
            return Some(pref);
        }
    }
    (src_ci.format != dst_ci.format).then_some(dst_ci.format)
}

/// Blits a single `(layer, level)` slice from `src` to `dst`, using direct
/// `copy_to_region` for `(0, 0)` without format reinterpretation and lightweight
/// single-slice (optionally format-reinterpreted) views otherwise.
#[allow(clippy::too_many_arguments)]
fn blit_single_slice<T: ryujinx_graphics_gal::Texture>(
    src: &T,
    src_ci: &TextureCreateInfo,
    src_layer: i32,
    src_level: i32,
    dst: &T,
    dst_ci: &TextureCreateInfo,
    dst_layer: i32,
    dst_level: i32,
    linear_filter: bool,
    override_format: Option<Format>,
) {
    let sw = (src_ci.width >> src_level.max(0)).max(1);
    let sh = (src_ci.height >> src_level.max(0)).max(1);
    let dw = (dst_ci.width >> dst_level.max(0)).max(1);
    let dh = (dst_ci.height >> dst_level.max(0)).max(1);
    let src_ext = Extents2D::new(0, 0, sw, sh);
    let dst_ext = Extents2D::new(0, 0, dw, dh);
    let src_fmt = override_format.unwrap_or(src_ci.format);
    let dst_fmt = override_format.unwrap_or(dst_ci.format);
    let linear_filter = linear_filter
        && !src_fmt.is_depth_or_stencil()
        && !dst_fmt.is_depth_or_stencil()
        && !src_fmt.is_int()
        && !dst_fmt.is_int();
    let need_src_view = src_layer != 0 || src_level != 0 || src_fmt != src_ci.format;
    let need_dst_view = dst_layer != 0 || dst_level != 0 || dst_fmt != dst_ci.format;
    if !need_src_view && !need_dst_view {
        src.copy_to_region(dst, src_ext, dst_ext, linear_filter);
        return;
    }
    let s_view = need_src_view.then(|| {
        let mut s_info = *src_ci;
        s_info.target = Target::Texture2D;
        s_info.width = sw;
        s_info.height = sh;
        s_info.depth = 1;
        s_info.levels = 1;
        s_info.format = src_fmt;
        src.create_view(s_info, src_layer, src_level)
    });
    let d_view = need_dst_view.then(|| {
        let mut d_info = *dst_ci;
        d_info.target = Target::Texture2D;
        d_info.width = dw;
        d_info.height = dh;
        d_info.depth = 1;
        d_info.levels = 1;
        d_info.format = dst_fmt;
        dst.create_view(d_info, dst_layer, dst_level)
    });
    let s_ref = s_view.as_ref().unwrap_or(src);
    let d_ref = d_view.as_ref().unwrap_or(dst);
    s_ref.copy_to_region(d_ref, src_ext, dst_ext, linear_filter);
    if let Some(v) = s_view {
        v.release();
    }
    if let Some(v) = d_view {
        v.release();
    }
}

/// Blits all common layers and mip levels from `src` to `dst` when rescaling a
/// host texture (1x <-> scaled).
fn blit_host_texture_scaled<T: ryujinx_graphics_gal::Texture>(
    src: &T,
    src_ci: &TextureCreateInfo,
    dst: &T,
    dst_ci: &TextureCreateInfo,
    info: &TextureInfo,
    override_format: Option<Format>,
) {
    let eff_fmt = override_format.unwrap_or(info.format_info.format);
    let linear_filter = !eff_fmt.is_depth_or_stencil() && !eff_fmt.is_int();
    let levels = src_ci.levels.min(dst_ci.levels).max(1);
    let layers = info.get_layers().max(1);
    for level in 0..levels {
        for layer in 0..layers {
            blit_single_slice(
                src,
                src_ci,
                layer,
                level,
                dst,
                dst_ci,
                layer,
                level,
                linear_filter,
                override_format,
            );
        }
    }
}

/// Returns whether forced anisotropic filtering is appropriate for the given info.
fn can_texture_force_anisotropy(info: &TextureInfo) -> bool {
    if !matches!(info.target, Target::Texture2D | Target::Texture2DArray) {
        return false;
    }

    let max_size = info.width.max(info.height);
    let max_levels = (max_size as u32).checked_ilog2().unwrap_or(0) as i32 + 1;

    info.levels >= MIN_LEVELS_FOR_FORCE_ANISOTROPY.min(max_levels)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu_context::tests as gpu_tests;
    use crate::image::FormatInfo;
    use crate::memory::physical_memory::tests::make_test_physical_memory;
    use ryujinx_graphics_gal::{DepthStencilMode, SwizzleComponent};
    use ryujinx_graphics_texture::size_calculator::get_block_linear_texture_size;

    fn make_info(width: i32, height: i32, target: Target) -> TextureInfo {
        TextureInfo {
            gpu_address: 0x1000,
            width,
            height,
            depth_or_layers: 1,
            levels: 1,
            samples_in_x: 1,
            samples_in_y: 1,
            stride: 0,
            is_linear: false,
            gob_blocks_in_y: 1,
            gob_blocks_in_z: 1,
            gob_blocks_in_tile_x: 1,
            ampere_gob: false,
            target,
            format_info: FormatInfo::new(Format::R8G8B8A8Unorm, 1, 1, 4, 4),
            depth_stencil_mode: DepthStencilMode::Depth,
            swizzle_r: SwizzleComponent::Red,
            swizzle_g: SwizzleComponent::Green,
            swizzle_b: SwizzleComponent::Blue,
            swizzle_a: SwizzleComponent::Alpha,
        }
    }

    /// A linear texture's deswizzle removes the per-line stride padding,
    /// packing each row's pixel bytes contiguously (mirrors the linear branch of
    /// C# `Texture.ConvertToHostCompatibleFormat`).
    #[test]
    fn convert_to_host_compatible_format_destrides_a_linear_texture() {
        let ctx = Arc::new(gpu_tests::make_test_gpu_context());
        ctx.set_gpu_thread(); // populate host capabilities (queried during conversion)
        let pm = Arc::new(make_test_physical_memory(0x10000));

        // 2x2 RGBA8 (8 bytes of pixels per row) with a 16-byte stride: 8 bytes
        // of padding per row.
        let mut info = make_info(2, 2, Target::Texture2D);
        info.is_linear = true;
        info.stride = 16;
        let size_info = SizeInfo::new_linear(16 * 2);
        let range = MultiRange::single(0x1000, 16 * 2);
        let tex = Texture::new(ctx, pm, info, size_info, range, TextureScaleMode::Undesired);

        // Two 16-byte rows: 8 data bytes + 8 padding bytes each.
        let mut data = vec![0u8; 32];
        for (i, b) in data.iter_mut().enumerate().take(8) {
            *b = i as u8 + 1; // row 0 pixels
        }
        for (i, b) in data.iter_mut().enumerate().skip(16).take(8) {
            *b = (i - 16) as u8 + 100; // row 1 pixels
        }

        let linear = tex.convert_to_host_compatible_format(&data, 0, false);

        // The padding is dropped: 2 rows x 8 pixel-bytes = 16 bytes, contiguous.
        assert_eq!(linear.len(), 16);
        assert_eq!(&linear[0..8], &[1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(&linear[8..16], &[100, 101, 102, 103, 104, 105, 106, 107]);
    }

    /// A host-incompatible compressed format is CPU-decoded during the
    /// conversion (mirrors the decoder tail of C#
    /// `Texture.ConvertToHostCompatibleFormat`). The mock host reports no BC
    /// support, so a `BC1` texture is decoded to `RGBA8`.
    #[test]
    fn convert_to_host_compatible_format_decodes_bc1() {
        let ctx = Arc::new(gpu_tests::make_test_gpu_context());
        ctx.set_gpu_thread(); // default caps report no BC support -> CPU decode
        let pm = Arc::new(make_test_physical_memory(0x10000));

        // 4x4 BC1 = one 8-byte block, laid out linear and tightly strided so the
        // deswizzle passes the block through unchanged and the BC1 decode runs.
        let mut info = make_info(4, 4, Target::Texture2D);
        info.is_linear = true;
        info.stride = 8;
        info.format_info = FormatInfo::new(Format::Bc1RgbaUnorm, 4, 4, 8, 4);
        let size_info = SizeInfo::new_linear(8);
        let range = MultiRange::single(0x1000, 8);
        let tex = Texture::new(ctx, pm, info, size_info, range, TextureScaleMode::Undesired);

        // Solid-red BC1 block: color0 = color1 = RGB565 0xF800 (R = 31), and all
        // 16 texel indices are 0, so every texel decodes to opaque red.
        let data = [0x00, 0xF8, 0x00, 0xF8, 0x00, 0x00, 0x00, 0x00];
        let decoded = tex.convert_to_host_compatible_format(&data, 0, false);

        // The 8-byte block expanded to 4x4 RGBA8 (64 bytes) of opaque red.
        assert_eq!(decoded.len(), 4 * 4 * 4);
        for texel in decoded.chunks_exact(4) {
            assert_eq!(texel, [255, 0, 0, 255]);
        }
    }

    #[test]
    fn texture_basic_properties() {
        let ctx = Arc::new(gpu_tests::make_test_gpu_context());
        let pm = Arc::new(make_test_physical_memory(0x10000));
        let info = make_info(256, 128, Target::Texture2D);
        let size_info = SizeInfo::new_linear(256 * 128 * 4);
        let range = MultiRange::single(0x1000, 256 * 128 * 4);

        let tex = Texture::new(ctx, pm, info, size_info, range, TextureScaleMode::Undesired);

        assert_eq!(tex.width(), 256);
        assert_eq!(tex.height(), 128);
        assert_eq!(tex.target(), Target::Texture2D);
        assert_eq!(tex.format(), Format::R8G8B8A8Unorm);
        assert!(!tex.is_view());
        assert!(!tex.has_views());
        assert_eq!(tex.reference_count(), 0);
    }

    #[test]
    fn texture_reference_counting() {
        let ctx = Arc::new(gpu_tests::make_test_gpu_context());
        let pm = Arc::new(make_test_physical_memory(0x10000));
        let info = make_info(64, 64, Target::Texture2D);
        let size_info = SizeInfo::new_linear(64 * 64 * 4);
        let range = MultiRange::single(0x1000, 64 * 64 * 4);

        let tex = Texture::new(ctx, pm, info, size_info, range, TextureScaleMode::Undesired);

        tex.increment_reference_count();
        assert_eq!(tex.reference_count(), 1);
        assert!(tex.has_one_reference());

        tex.increment_reference_count();
        assert_eq!(tex.reference_count(), 2);
        assert!(!tex.has_one_reference());

        // Decrement reports `true` only when the count reaches zero.
        assert!(
            !tex.decrement_reference_count(),
            "still referenced (count 1)"
        );
        assert_eq!(tex.reference_count(), 1);
        assert!(tex.decrement_reference_count(), "last reference released");
        assert_eq!(tex.reference_count(), 0);
    }

    #[test]
    fn texture_group_connection_and_cache_node() {
        let ctx = Arc::new(gpu_tests::make_test_gpu_context());
        let pm = Arc::new(make_test_physical_memory(0x10000));
        let info = make_info(64, 64, Target::Texture2D);
        let size_info = SizeInfo::new_linear(64 * 64 * 4);
        let range = MultiRange::single(0x1000, 64 * 64 * 4);
        let tex = Texture::new(
            ctx.clone(),
            pm.clone(),
            info,
            size_info,
            range.clone(),
            TextureScaleMode::Undesired,
        );

        // A fresh texture has no group and no LRU cache node.
        assert!(!tex.has_group());
        assert_eq!(tex.cache_node(), None);

        // Attaching a group makes it observable through `with_group`.
        let group = crate::image::texture_group::TextureGroup::new(
            ctx,
            pm,
            info,
            Target::Texture2D,
            range,
            64 * 64 * 4,
            &Capabilities::default(),
            Vec::new(),
        );
        tex.set_group(Box::new(group));
        assert!(tex.has_group());
        assert_eq!(
            tex.with_group(super::TextureGroup::has_incompatible_overlaps),
            Some(false)
        );

        // The AutoDeleteCache LRU node round-trips.
        let mut lru = crate::image::lru_list::LruList::<u32>::default();
        let node = lru.push_back(7);
        tex.set_cache_node(Some(node));
        assert_eq!(tex.cache_node(), Some(node));
        tex.set_cache_node(None);
        assert_eq!(tex.cache_node(), None);
    }

    #[test]
    fn create_default_host_texture_allocates_backing() {
        let ctx = Arc::new(gpu_tests::make_test_gpu_context());
        ctx.set_gpu_thread(); // populate capabilities for make_create_info
        let pm = Arc::new(make_test_physical_memory(0x10000));
        let info = make_info(64, 64, Target::Texture2D);
        let size_info = SizeInfo::new_linear(64 * 64 * 4);
        let range = MultiRange::single(0x1000, 64 * 64 * 4);
        let tex = Texture::new(ctx, pm, info, size_info, range, TextureScaleMode::Undesired);

        assert!(tex.host_texture().is_none(), "no backing before allocation");
        tex.create_default_host_texture();
        assert!(tex.host_texture().is_some(), "host texture allocated");
    }

    /// `synchronize_full` reads the texture's guest memory, deswizzles it, and
    /// uploads it to the host texture, marking the texture loaded.
    #[test]
    fn synchronize_full_uploads_guest_data_and_marks_loaded() {
        let ctx = Arc::new(gpu_tests::make_test_gpu_context());
        ctx.set_gpu_thread(); // capabilities for the host-texture allocation
        let pm = Arc::new(make_test_physical_memory(0x10000));

        // A 16x16 linear RGBA8 texture (stride = width*bpp, no padding).
        let size = 16 * 16 * 4;
        let mut info = make_info(16, 16, Target::Texture2D);
        info.is_linear = true;
        info.stride = 16 * 4;
        let size_info = SizeInfo::new_linear(size);
        let range = MultiRange::single(0x1000, size as u64);
        let tex = Texture::new(ctx, pm, info, size_info, range, TextureScaleMode::Undesired);
        tex.create_default_host_texture();

        assert!(!tex.has_data(), "not loaded before synchronize");
        tex.synchronize_full();
        assert!(tex.has_data(), "synchronize_full marks the texture loaded");
    }

    /// `convert_from_host_compatible_format` is the exact inverse of
    /// `convert_to_host_compatible_format` for a block-linear texture: a
    /// host-linear buffer re-swizzled to the guest layout and deswizzled back
    /// reproduces the original bytes.
    #[test]
    fn convert_from_host_compatible_format_round_trips_a_block_linear_texture() {
        let ctx = Arc::new(gpu_tests::make_test_gpu_context());
        ctx.set_gpu_thread(); // capabilities queried during the deswizzle-back conversion
        let pm = Arc::new(make_test_physical_memory(0x10000));

        // 64x8 block-linear RGBA8, single level/layer, gobBlocksInY = 1.
        let (width, height, bpp) = (64, 8, 4);
        let mut info = make_info(width, height, Target::Texture2D);
        info.gob_blocks_in_y = 1;
        let size_info =
            get_block_linear_texture_size(width, height, 1, 1, 1, 1, 1, bpp, 1, 1, 1, 0);
        let total = size_info.total_size as usize;
        let range = MultiRange::single(0x1000, total as u64);
        let tex = Texture::new(ctx, pm, info, size_info, range, TextureScaleMode::Undesired);

        // Host-linear input: stride = align_up(64*4, 16) = 256, height 8 -> 2048.
        let host_linear: Vec<u8> = (0..2048).map(|i| (i & 0xFF) as u8).collect();

        let mut guest = vec![0u8; total];
        tex.convert_from_host_compatible_format(&mut guest, &host_linear, 0, false);
        let host_out = tex.convert_to_host_compatible_format(&guest, 0, false);

        assert_eq!(
            host_linear, host_out,
            "block-linear re-swizzle is not the exact inverse of deswizzle"
        );
    }

    /// The linear branch of `convert_from_host_compatible_format` re-strides a
    /// packed host-linear texture back into the guest stride, placing each row
    /// at its stride offset and leaving the padding gaps untouched.
    #[test]
    fn convert_from_host_compatible_format_restrides_a_linear_texture() {
        let ctx = Arc::new(gpu_tests::make_test_gpu_context());
        let pm = Arc::new(make_test_physical_memory(0x10000));

        // 2x2 RGBA8: 8 packed pixel-bytes/row -> guest with a 16-byte stride.
        let mut info = make_info(2, 2, Target::Texture2D);
        info.is_linear = true;
        info.stride = 16;
        let size_info = SizeInfo::new_linear(16 * 2);
        let range = MultiRange::single(0x1000, 16 * 2);
        let tex = Texture::new(ctx, pm, info, size_info, range, TextureScaleMode::Undesired);

        let host_linear = vec![
            1u8, 2, 3, 4, 5, 6, 7, 8, 100, 101, 102, 103, 104, 105, 106, 107,
        ];
        let mut guest = vec![0u8; 32];
        tex.convert_from_host_compatible_format(&mut guest, &host_linear, 0, false);

        // Each 8-byte row sits at the start of its 16-byte stride; padding is 0.
        assert_eq!(&guest[0..8], &[1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(&guest[8..16], &[0, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(&guest[16..24], &[100, 101, 102, 103, 104, 105, 106, 107]);
        assert_eq!(&guest[24..32], &[0, 0, 0, 0, 0, 0, 0, 0]);
    }

    /// End-to-end texture data round-trip: guest memory is uploaded to the host
    /// texture (`synchronize_full`), then flushed back to guest memory
    /// (`flush`). For a host-native format with an identity layout the bytes
    /// must survive the full guest -> host -> guest journey unchanged. This
    /// exercises both directions of the upload/flush pipeline together.
    #[test]
    fn flush_round_trips_guest_data_through_the_host_texture() {
        let ctx = Arc::new(gpu_tests::make_test_gpu_context());
        ctx.set_gpu_thread(); // capabilities for allocation + flush gating
        let pm = Arc::new(make_test_physical_memory(0x10000));

        // 8x8 linear RGBA8 with no stride padding: deswizzle/reswizzle are
        // identity, so the round-trip is byte-exact.
        let size = 8 * 8 * 4;
        let mut info = make_info(8, 8, Target::Texture2D);
        info.is_linear = true;
        info.stride = 8 * 4;
        let size_info = SizeInfo::new_linear(size);
        let range = MultiRange::single(0x1000, size as u64);
        let tex = Texture::new(
            ctx,
            pm.clone(),
            info,
            size_info,
            range.clone(),
            TextureScaleMode::Undesired,
        );
        tex.create_default_host_texture();

        // Seed guest memory and upload it to the host texture.
        let original: Vec<u8> = (0..size).map(|i| (i & 0xFF) as u8).collect();
        pm.write(0x1000, &original);
        tex.synchronize_full();

        // Wipe guest memory, then flush the host data back over it.
        pm.write(0x1000, &vec![0u8; size as usize]);
        tex.flush();

        let read_back = pm.get_span_multi(&range, false);
        assert_eq!(
            read_back, original,
            "flush did not restore the guest data round-trip"
        );
    }

    /// Regression test for MK8D 8x8x8 3D color-grading LUT slices:
    /// flushing a sub-page texture (`512B` at `0x1000`) via `flush_if_modified`
    /// MUST use untracked writes so sibling textures packed on the same 4 KiB
    /// page (`512B` at `0x1200`) are not falsely marked CPU-dirty and skipped
    /// during eviction.
    #[test]
    fn sub_page_untracked_flush_does_not_dirty_sibling_texture() {
        let ctx = Arc::new(gpu_tests::make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x10000));

        let size = 8 * 8 * 4; // 256 bytes, both fit on the same 4 KiB page 0x1000..0x2000
        let make_rt = |addr: u64, fill: u8| {
            let mut info = make_info(8, 8, Target::Texture2D);
            info.is_linear = true;
            info.stride = 8 * 4;
            let tex = Texture::new(
                ctx.clone(),
                pm.clone(),
                info,
                SizeInfo::new_linear(size),
                MultiRange::single(addr, size as u64),
                TextureScaleMode::Undesired,
            );
            tex.create_default_host_texture();
            tex.initialize_group(false, false);
            // Upload GPU-rendered data directly to host texture and mark GPU-modified.
            tex.with_host_texture(|h| h.expect("host texture").set_data(vec![fill; size as usize]));
            tex.with_group(super::super::texture_group::TextureGroup::reprotect_all);
            tex.signal_modified();
            tex
        };

        let rt0 = make_rt(0x1000, 0xAA);
        let rt1 = make_rt(0x1200, 0xBB);

        // Evicting rt0 must flush rt0 without dirtying rt1 on the same 4 KiB page.
        rt0.flush_if_modified();
        assert!(
            !rt1.check_modified(false),
            "flushing rt0 falsely dirtied sibling rt1 on the same 4 KiB page"
        );
        rt1.flush_if_modified();

        assert_eq!(
            pm.get_span(0x1000, size as usize, false),
            vec![0xAA; size as usize]
        );
        assert_eq!(
            pm.get_span(0x1200, size as usize, false),
            vec![0xBB; size as usize]
        );
    }

    /// Regression test for interleaved-mip layered textures (such as cubemap
    /// face arrays rendered one mip level at a time): flushing must write only
    /// active subresource regions and preserve guest RAM in inter-layer gaps.
    #[test]
    fn region_flush_preserves_inter_layer_gaps() {
        let ctx = Arc::new(gpu_tests::make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x10000));

        // 2-layer 8x8 RGBA8 Texture2DArray (512B per layer) with explicit
        // 4096B layer stride, leaving a 3584B inter-layer gap at [0x1200..0x2000).
        let mut info = make_info(8, 8, Target::Texture2DArray);
        info.depth_or_layers = 2;
        info.gob_blocks_in_y = 1;
        info.gob_blocks_in_z = 1;
        let size_info = get_block_linear_texture_size(8, 8, 1, 1, 2, 1, 1, 4, 1, 1, 1, 4096);
        let total = size_info.total_size as u64;
        let range = MultiRange::single(0x1000, total);
        let tex = Texture::new(
            ctx,
            pm.clone(),
            info,
            size_info,
            range,
            TextureScaleMode::Undesired,
        );
        tex.create_default_host_texture();

        // Fill the inter-layer gap [0x1200..0x2000) with a sentinel pattern.
        let sentinel = vec![0x5Au8; 3584];
        pm.write_untracked(0x1200, &sentinel);

        tex.flush();

        assert_eq!(
            pm.get_span(0x1200, 3584, false),
            sentinel,
            "flushing a padded layered texture clobbered inter-layer guest RAM"
        );
    }

    #[test]
    fn texture_sync_and_signal_wrappers() {
        let ctx = Arc::new(gpu_tests::make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x10000));
        let info = make_info(64, 64, Target::Texture2D);
        let size_info = SizeInfo::new_linear(64 * 64 * 4);
        let range = MultiRange::single(0x1000, 64 * 64 * 4);
        let tex = Texture::new(ctx, pm, info, size_info, range, TextureScaleMode::Undesired);

        // Without a group, the wrappers are no-ops (no panic).
        tex.synchronize_memory();
        tex.signal_modified();
        tex.signal_modifying(true);

        // With a group attached, they delegate to it without panicking.
        tex.initialize_group(false, false);
        tex.signal_modifying(true);
        tex.signal_modified();
        tex.synchronize_memory();
        assert!(tex.has_group());
    }

    #[test]
    fn texture_force_anisotropy() {
        // 256x256 with 9 levels (log2(256) + 1) should allow forced anisotropy.
        let mut info = make_info(256, 256, Target::Texture2D);
        info.levels = 9;
        assert!(can_texture_force_anisotropy(&info));

        // 1 level should not.
        info.levels = 1;
        assert!(!can_texture_force_anisotropy(&info));

        // 3D textures never force anisotropy.
        let mut info_3d = make_info(256, 256, Target::Texture3D);
        info_3d.levels = 9;
        assert!(!can_texture_force_anisotropy(&info_3d));
    }

    #[test]
    fn texture_same_dimensions_target() {
        assert!(
            Texture::<gpu_tests::MockRenderer>::is_same_dimensions_target(
                Target::Texture2D,
                Target::Texture2DArray,
            )
        );
        assert!(
            !Texture::<gpu_tests::MockRenderer>::is_same_dimensions_target(
                Target::Texture2D,
                Target::Texture3D,
            )
        );
        assert!(
            Texture::<gpu_tests::MockRenderer>::is_same_dimensions_target(
                Target::Cubemap,
                Target::CubemapArray,
            )
        );
    }

    #[test]
    fn texture_blacklist_scale() {
        let ctx = Arc::new(gpu_tests::make_test_gpu_context());
        let pm = Arc::new(make_test_physical_memory(0x10000));
        let info = make_info(64, 64, Target::Texture2D);
        let size_info = SizeInfo::new_linear(64 * 64 * 4);
        let range = MultiRange::single(0x1000, 64 * 64 * 4);

        let tex = Texture::new(ctx, pm, info, size_info, range, TextureScaleMode::Scaled);
        assert_eq!(tex.scale_mode(), TextureScaleMode::Scaled);

        tex.blacklist_scale();
        assert_eq!(tex.scale_mode(), TextureScaleMode::Blacklisted);
    }

    #[test]
    fn set_scale_reallocates_host_texture_and_views_and_bumps_sequence() {
        let ctx = Arc::new(gpu_tests::make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x40000));
        let info = make_info(160, 90, Target::Texture2D);
        let size_info = SizeInfo::new_linear(160 * 90 * 4);
        let range = MultiRange::single(0x1000, 160 * 90 * 4);

        let tex = Texture::new(
            Arc::clone(&ctx),
            Arc::clone(&pm),
            info,
            size_info.clone(),
            range.clone(),
            TextureScaleMode::Eligible,
        );
        tex.create_default_host_texture();
        let view = tex
            .create_view(info, size_info, range, 0, 0)
            .expect("child view created");

        assert_eq!(
            tex.with_host_texture(|h| h.map(|t| (t.width(), t.height()))),
            Some((160, 90))
        );
        let seq0 = tex.invalidated_sequence();
        let view_seq0 = view.invalidated_sequence();

        // Upscaling via the child view delegates to storage and reallocates both at 2x.
        view.set_scale(2.0);
        assert_eq!(tex.scale_factor(), 2.0);
        assert_eq!(view.scale_factor(), 2.0);
        assert_eq!(
            tex.with_host_texture(|h| h.map(|t| (t.width(), t.height()))),
            Some((320, 180))
        );
        assert_eq!(
            view.with_host_texture(|h| h.map(|t| (t.width(), t.height()))),
            Some((320, 180))
        );
        assert_ne!(tex.invalidated_sequence(), seq0);
        assert_ne!(view.invalidated_sequence(), view_seq0);

        // Fractional downscale to 0.75x reallocates host texture to 120x68 (ceil).
        tex.set_scale(0.75);
        assert_eq!(
            tex.with_host_texture(|h| h.map(|t| (t.width(), t.height()))),
            Some((120, 68))
        );
        assert_eq!(
            view.with_host_texture(|h| h.map(|t| (t.width(), t.height()))),
            Some((120, 68))
        );

        // Blacklisting reverts storage + view back to 1.0x.
        view.blacklist_scale();
        assert_eq!(tex.scale_mode(), TextureScaleMode::Blacklisted);
        assert_eq!(tex.scale_factor(), 1.0);
        assert_eq!(
            tex.with_host_texture(|h| h.map(|t| (t.width(), t.height()))),
            Some((160, 90))
        );
        assert_eq!(
            view.with_host_texture(|h| h.map(|t| (t.width(), t.height()))),
            Some((160, 90))
        );
    }

    /// Textures created before and after recompression turned on have different
    /// host formats, so their data has to come from guest memory.
    #[test]
    fn astc_copies_between_different_host_formats_reload_from_guest() {
        let ctx = Arc::new(gpu_tests::make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x10000));
        let mut info = make_info(32, 32, Target::Texture2D);
        info.format_info = FormatInfo::new(Format::Astc4x4Unorm, 4, 4, 16, 4);
        let make = |recompress: bool| {
            let tex = Texture::new(
                Arc::clone(&ctx),
                Arc::clone(&pm),
                info,
                info.calculate_size_info(0),
                MultiRange::single(0x1000, 32 * 32),
                TextureScaleMode::Blacklisted,
            );
            tex.set_recompress_astc(recompress);
            tex.create_default_host_texture();
            tex
        };
        let (bc7, rgba8) = (make(true), make(false));
        assert!(bc7.recompresses_astc() && !rgba8.recompresses_astc());

        assert!(!rgba8.has_data());
        assert!(bc7.copy_slice_to(&rgba8, 0, 0, 0, 0));
        assert!(rgba8.has_data());
        let decoded = rgba8.with_host_texture(|h| h.map(ryujinx_graphics_gal::Texture::get_data));
        assert_eq!(decoded.map(|d| d.len()), Some(32 * 32 * 4));
    }

    #[test]
    fn propagate_scale_and_scaled_upload_readback_paths() {
        let ctx = Arc::new(gpu_tests::make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x40000));
        let info = make_info(32, 16, Target::Texture2D);
        let size_info = SizeInfo::new_linear(32 * 16 * 4);
        let range_a = MultiRange::single(0x1000, 32 * 16 * 4);
        let range_b = MultiRange::single(0x8000, 32 * 16 * 4);

        let a = Texture::new(
            Arc::clone(&ctx),
            Arc::clone(&pm),
            info,
            size_info.clone(),
            range_a,
            TextureScaleMode::Eligible,
        );
        let b = Texture::new(
            Arc::clone(&ctx),
            Arc::clone(&pm),
            info,
            size_info,
            range_b,
            TextureScaleMode::Eligible,
        );
        a.create_default_host_texture();
        b.create_default_host_texture();

        a.set_scale(2.0);
        a.propagate_scale(&b);
        assert_eq!(b.scale_factor(), 2.0);
        assert_eq!(
            b.with_host_texture(|h| h.map(|t| (t.width(), t.height()))),
            Some((64, 32))
        );

        // Scaled upload & readback allocate 1x staging/flush textures without panicking.
        a.synchronize_full();
        let readback = a.get_texture_data_from_gpu();
        assert_eq!(readback.len(), 32 * 16 * 4);

        // Both can be released once idle, and come back when needed.
        assert_eq!(a.release_idle_staging(3, 4), 0, "used too recently");
        assert_eq!(a.release_idle_staging(4, 4), 2 * 32 * 16 * 4);
        assert_eq!(a.release_idle_staging(4, 4), 0, "nothing left");
        assert_eq!(a.get_texture_data_from_gpu(), readback);
        assert_eq!(a.release_idle_staging(4, 4), 32 * 16 * 4);

        // Blacklist propagation reverts peer back to 1.0x.
        b.blacklist_scale();
        a.propagate_scale(&b);
        assert_eq!(a.scale_mode(), TextureScaleMode::Blacklisted);
        assert_eq!(a.scale_factor(), 1.0);
        assert_eq!(
            a.with_host_texture(|h| h.map(|t| (t.width(), t.height()))),
            Some((32, 16))
        );
    }

    #[test]
    fn with_target_and_format_host_texture_creates_and_caches_linear_view() {
        let ctx = Arc::new(gpu_tests::make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x40000));
        let mut info = make_info(16, 16, Target::Texture2D);
        info.format_info = FormatInfo::new(Format::R8G8B8A8Srgb, 1, 1, 4, 4);
        let size_info = SizeInfo::new_linear(16 * 16 * 4);
        let tex = Texture::new(
            ctx,
            pm,
            info,
            size_info,
            MultiRange::single(0x1000, 16 * 16 * 4),
            TextureScaleMode::Eligible,
        );
        tex.create_default_host_texture();

        // No override keeps the original sRGB format.
        let orig_fmt = tex.with_target_and_format_host_texture(Target::Texture2D, None, |h| {
            h.map(gpu_tests::MockTexture::format)
        });
        assert_eq!(orig_fmt, Some(Format::R8G8B8A8Srgb));

        // Linear override (non-sRGB Maxwell sampler) creates & caches an Unorm view.
        let linear_fmt = tex.with_target_and_format_host_texture(
            Target::Texture2D,
            Some(Format::R8G8B8A8Unorm),
            |h| h.map(gpu_tests::MockTexture::format),
        );
        assert_eq!(linear_fmt, Some(Format::R8G8B8A8Unorm));

        // Repeated call hits the cached view cleanly.
        let cached_fmt = tex.with_target_and_format_host_texture(
            Target::Texture2D,
            Some(Format::R8G8B8A8Unorm),
            |h| h.map(gpu_tests::MockTexture::format),
        );
        assert_eq!(cached_fmt, Some(Format::R8G8B8A8Unorm));
    }

    #[test]
    fn resolve_blit_format_preserves_view_and_cross_format_aliases() {
        let mut src_ci = TextureCreateInfo {
            width: 1920,
            height: 1080,
            depth: 1,
            levels: 1,
            samples: 1,
            block_width: 1,
            block_height: 1,
            bytes_per_pixel: 4,
            format: Format::R16G16Float,
            depth_stencil_mode: DepthStencilMode::Depth,
            target: Target::Texture2D,
            swizzle_r: SwizzleComponent::Red,
            swizzle_g: SwizzleComponent::Green,
            swizzle_b: SwizzleComponent::Blue,
            swizzle_a: SwizzleComponent::Alpha,
        };
        let dst_ci = TextureCreateInfo {
            width: 960,
            height: 540,
            format: Format::R11G11B10Float,
            ..src_ci
        };

        // Cross-format same-bpp alias (R16G16Float -> R11G11B10Float) picks R11G11B10Float.
        assert_eq!(
            resolve_blit_format(&src_ci, &dst_ci, None),
            Some(Format::R11G11B10Float)
        );
        // View-written R11G11B10Float on R16G16Float storage -> R16G16Float peer preserves R11G11B10Float.
        let same_backing_dst = TextureCreateInfo {
            width: 960,
            height: 540,
            format: Format::R16G16Float,
            ..src_ci
        };
        assert_eq!(
            resolve_blit_format(&src_ci, &same_backing_dst, Some(Format::R11G11B10Float)),
            Some(Format::R11G11B10Float)
        );
        // Same format with no view override takes the zero-view fast path.
        src_ci.format = Format::R11G11B10Float;
        assert_eq!(resolve_blit_format(&src_ci, &dst_ci, None), None);
    }

    #[test]
    fn view_write_records_storage_written_format_and_upgrades_eligible_copy_peer() {
        let ctx = Arc::new(gpu_tests::make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x80000));
        let mut storage_info = make_info(64, 32, Target::Texture2D);
        storage_info.format_info = FormatInfo::new(Format::R16G16Float, 1, 1, 4, 2);
        let size_info = SizeInfo::new_linear(64 * 32 * 4);

        let storage = Texture::new(
            Arc::clone(&ctx),
            Arc::clone(&pm),
            storage_info,
            size_info.clone(),
            MultiRange::single(0x1000, 64 * 32 * 4),
            TextureScaleMode::Eligible,
        );
        storage.create_default_host_texture();
        storage.initialize_group(false, false);
        storage.set_scale(2.0);

        let mut view_info = storage_info;
        view_info.format_info = FormatInfo::new(Format::R11G11B10Float, 1, 1, 4, 3);
        let view = storage
            .create_view(
                view_info,
                size_info.clone(),
                MultiRange::single(0x1000, 64 * 32 * 4),
                0,
                0,
            )
            .expect("create R11G11B10Float view over R16G16Float storage");
        view.signal_modified();
        assert_eq!(
            storage.state.read().last_written_format,
            Some(Format::R11G11B10Float)
        );

        let peer_eligible = Texture::new(
            Arc::clone(&ctx),
            Arc::clone(&pm),
            view_info,
            size_info.clone(),
            MultiRange::single(0x1000, 64 * 32 * 4),
            TextureScaleMode::Eligible,
        );
        peer_eligible.create_default_host_texture();
        peer_eligible.initialize_group(false, false);

        let _ = Texture::link_slice_copy_dependency(&storage, 0, 0, &peer_eligible, 0, 0, true);
        assert_eq!(peer_eligible.scale_mode(), TextureScaleMode::Scaled);
        assert_eq!(peer_eligible.scale_factor(), 2.0);
        // Peer has R11G11B10Float backing matching the view-written format -> no extra override needed.
        assert_eq!(peer_eligible.state.read().last_written_format, None);

        // An `Undesired` peer stays 1.0x and still receives a format-safe scaled blit.
        let peer_undesired = Texture::new(
            ctx,
            pm,
            view_info,
            size_info,
            MultiRange::single(0x1000, 64 * 32 * 4),
            TextureScaleMode::Undesired,
        );
        peer_undesired.create_default_host_texture();
        peer_undesired.initialize_group(false, false);
        let _ = Texture::link_slice_copy_dependency(&storage, 0, 0, &peer_undesired, 0, 0, true);
        assert_eq!(peer_undesired.scale_mode(), TextureScaleMode::Undesired);
        assert_eq!(peer_undesired.scale_factor(), 1.0);
        assert_eq!(peer_undesired.state.read().last_written_format, None);
    }

    #[test]
    fn linear_readback_is_only_rushed_while_the_cpu_reads() {
        let mut readback = TextureReadbackState::default();
        assert!(readback.is_read_often(), "presumed for linear textures");

        for _ in 0..FLUSH_BALANCE_INCREMENT {
            readback.modify_flush_balance(-FLUSH_BALANCE_WRITE_COST);
        }
        assert!(!readback.is_read_often(), "copied in vain a few times");

        readback.modify_flush_balance(FLUSH_BALANCE_INCREMENT);
        assert!(readback.is_read_often(), "read again");
    }
}
