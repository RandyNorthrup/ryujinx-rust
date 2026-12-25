// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The draw-time texture/sampler binding layer.
//!
//! `TextureBindingsManager` holds the texture bindings a shader declares (per
//! stage) and, on commit, resolves each one -- unpacking the Maxwell handle into
//! a texture-pool id + sampler-pool id, resolving the guest-programmed pool
//! addresses through the channel's `TexturePoolCache`/`SamplerPoolCache`
//! (the C# `GetPools` flow), fetching the `Texture` and
//! `Sampler` from the resolved pools, and binding their
//! host (backend) objects to the renderer pipeline. Mirrors C#
//! `Ryujinx.Graphics.Gpu.Image.TextureBindingsManager`.

use std::collections::{HashMap, HashSet};
use std::marker::PhantomData;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Arc, OnceLock};

fn ctex_diag_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RYUJINX_DIAG_STATS").is_some())
}

static CTEX_POOL_SYNC_NS: AtomicU64 = AtomicU64::new(0);
static CTEX_TEX_ARR_HIT: AtomicU64 = AtomicU64::new(0);
static CTEX_TEX_ARR_HIT_NS: AtomicU64 = AtomicU64::new(0);
static CTEX_TEX_ARR_DELTA: AtomicU64 = AtomicU64::new(0);
static CTEX_TEX_ARR_DELTA_NS: AtomicU64 = AtomicU64::new(0);
static CTEX_TEX_ARR_FULL: AtomicU64 = AtomicU64::new(0);
static CTEX_TEX_ARR_FULL_NS: AtomicU64 = AtomicU64::new(0);
static CTEX_TEX_SINGLE_HIT: AtomicU64 = AtomicU64::new(0);
static CTEX_TEX_SINGLE_MISS: AtomicU64 = AtomicU64::new(0);
static CTEX_TEX_SINGLE_NS: AtomicU64 = AtomicU64::new(0);
static CTEX_TEX_SINGLE_POOL_NS: AtomicU64 = AtomicU64::new(0);
static CTEX_TEX_SINGLE_SYNC_NS: AtomicU64 = AtomicU64::new(0);
static CTEX_TEX_SINGLE_SAMP_NS: AtomicU64 = AtomicU64::new(0);
static CTEX_TEX_SINGLE_BIND_NS: AtomicU64 = AtomicU64::new(0);
static CTEX_IMG_ARR_HIT: AtomicU64 = AtomicU64::new(0);
static CTEX_IMG_ARR_DELTA: AtomicU64 = AtomicU64::new(0);
static CTEX_IMG_ARR_FULL: AtomicU64 = AtomicU64::new(0);
static CTEX_IMG_ARR_NS: AtomicU64 = AtomicU64::new(0);
static CTEX_IMG_SINGLE_HIT: AtomicU64 = AtomicU64::new(0);
static CTEX_IMG_SINGLE_MISS: AtomicU64 = AtomicU64::new(0);
static CTEX_IMG_SINGLE_NS: AtomicU64 = AtomicU64::new(0);
static CTEX_PHASE2_NS: AtomicU64 = AtomicU64::new(0);

/// Emit `commit_bindings` (`ctex`) timing breakdown when `RYUJINX_DIAG_STATS=1`.
pub(crate) fn dump_ctex_diag() {
    if !ctex_diag_enabled() {
        return;
    }
    let ps = CTEX_POOL_SYNC_NS.swap(0, AtomicOrdering::Relaxed);
    let tah = CTEX_TEX_ARR_HIT.swap(0, AtomicOrdering::Relaxed);
    let tah_ns = CTEX_TEX_ARR_HIT_NS.swap(0, AtomicOrdering::Relaxed);
    let tad = CTEX_TEX_ARR_DELTA.swap(0, AtomicOrdering::Relaxed);
    let tad_ns = CTEX_TEX_ARR_DELTA_NS.swap(0, AtomicOrdering::Relaxed);
    let taf = CTEX_TEX_ARR_FULL.swap(0, AtomicOrdering::Relaxed);
    let taf_ns = CTEX_TEX_ARR_FULL_NS.swap(0, AtomicOrdering::Relaxed);
    let tsh = CTEX_TEX_SINGLE_HIT.swap(0, AtomicOrdering::Relaxed);
    let tsm = CTEX_TEX_SINGLE_MISS.swap(0, AtomicOrdering::Relaxed);
    let ts_ns = CTEX_TEX_SINGLE_NS.swap(0, AtomicOrdering::Relaxed);
    let ts_pool = CTEX_TEX_SINGLE_POOL_NS.swap(0, AtomicOrdering::Relaxed);
    let ts_sync = CTEX_TEX_SINGLE_SYNC_NS.swap(0, AtomicOrdering::Relaxed);
    let ts_samp = CTEX_TEX_SINGLE_SAMP_NS.swap(0, AtomicOrdering::Relaxed);
    let ts_bind = CTEX_TEX_SINGLE_BIND_NS.swap(0, AtomicOrdering::Relaxed);
    let iah = CTEX_IMG_ARR_HIT.swap(0, AtomicOrdering::Relaxed);
    let iad = CTEX_IMG_ARR_DELTA.swap(0, AtomicOrdering::Relaxed);
    let iaf = CTEX_IMG_ARR_FULL.swap(0, AtomicOrdering::Relaxed);
    let ia_ns = CTEX_IMG_ARR_NS.swap(0, AtomicOrdering::Relaxed);
    let ish = CTEX_IMG_SINGLE_HIT.swap(0, AtomicOrdering::Relaxed);
    let ism = CTEX_IMG_SINGLE_MISS.swap(0, AtomicOrdering::Relaxed);
    let is_ns = CTEX_IMG_SINGLE_NS.swap(0, AtomicOrdering::Relaxed);
    let p2 = CTEX_PHASE2_NS.swap(0, AtomicOrdering::Relaxed);
    if ps + tah_ns + tad_ns + taf_ns + ts_ns + ia_ns + is_ns + p2 > 0 {
        eprintln!(
            "[diag-ctex] pool_sync={:.1}ms | tex_arr[hit={tah}({:.1}ms) delta={tad}({:.1}ms) full={taf}({:.1}ms)] | tex_s[hit={tsh} miss={tsm} ({:.1}ms: pool={:.1} sync={:.1} samp={:.1} bind={:.1})] | img_arr[hit={iah} delta={iad} full={iaf} ({:.1}ms)] | img_s[hit={ish} miss={ism} ({:.1}ms)] | p2={:.1}ms",
            ps as f64 / 1e6,
            tah_ns as f64 / 1e6,
            tad_ns as f64 / 1e6,
            taf_ns as f64 / 1e6,
            ts_ns as f64 / 1e6,
            ts_pool as f64 / 1e6,
            ts_sync as f64 / 1e6,
            ts_samp as f64 / 1e6,
            ts_bind as f64 / 1e6,
            ia_ns as f64 / 1e6,
            is_ns as f64 / 1e6,
            p2 as f64 / 1e6,
        );
    }
}

use ryujinx_graphics_gal::{
    ImageArray, Pipeline, Renderer, ShaderStage, Target, Texture as _, TextureArray,
};
use ryujinx_graphics_shader::constants::RENDER_SCALE_MAX_COUNT;
use ryujinx_graphics_shader::enums::{TextureHandleType, TextureUsageFlags};
use ryujinx_graphics_shader::texture_handle;

use crate::constants::TEXTURE_HANDLE_SIZE_IN_BYTES;

use super::ITextureDescriptor;
use super::format_table;
use super::sampler::Sampler;
use super::sampler_pool::SamplerPool;
use super::sampler_pool_cache::SamplerPoolCache;
use super::texture::Texture;
use super::texture_binding_info::TextureBindingInfo;
use super::texture_cache::TextureCache;
use super::texture_pool::TexturePool;
use super::texture_pool_cache::TexturePoolCache;
use crate::engine::types::SamplerIndex;
use crate::memory::memory_manager::PTE_UNMAPPED;
use crate::memory::support_buffer_updater::SupportBufferUpdater;
use crate::memory::{BufferCache, BufferStage, MemoryManager, PhysicalMemory};
use crate::shader::ShaderSpecializationState;

/// Number of shader stages tracked (`Compute` .. `Fragment`).
pub const STAGE_COUNT: usize = 6;

/// The bits a Maxwell combined texture/sampler handle is packed from: the low 20
/// bits select the texture pool entry, the next 12 the sampler pool entry.
const TEXTURE_ID_MASK: i32 = 0x000f_ffff;
const SAMPLER_ID_SHIFT: i32 = 20;
const SAMPLER_ID_MASK: i32 = 0x0000_0fff;

/// Reader for 32-bit packed texture/sampler handles stored in guest constant
/// buffers (or the Ampere hardware root table).
///
/// Any `Fn(usize, i32, i32) -> i32` closure implements this trait automatically;
/// callers on hot graphics/compute draw paths can additionally override
/// [`Self::read_words_strided`] to bulk-read an entire texture-array handle
/// table in one physical-memory slice instead of one 4-byte lookup per slot.
pub trait CbufWordReader {
    /// Read a single 32-bit word at `(stage_index, cbuf_slot, word_offset)`.
    fn read_word(&self, stage_index: usize, cbuf_slot: i32, word_offset: i32) -> i32;

    /// Read `out.len()` words starting at `start_word` with stride `word_stride`.
    fn read_words_strided(
        &self,
        stage_index: usize,
        cbuf_slot: i32,
        start_word: i32,
        word_stride: i32,
        out: &mut [i32],
    ) {
        for (i, dst) in out.iter_mut().enumerate() {
            *dst = self.read_word(
                stage_index,
                cbuf_slot,
                start_word + (i as i32) * word_stride,
            );
        }
    }
}

impl<F: Fn(usize, i32, i32) -> i32> CbufWordReader for F {
    #[inline]
    fn read_word(&self, stage_index: usize, cbuf_slot: i32, word_offset: i32) -> i32 {
        self(stage_index, cbuf_slot, word_offset)
    }
}

/// Unpack the texture-pool id from a combined handle.
#[must_use]
pub const fn unpack_texture_id(handle: i32) -> i32 {
    handle & TEXTURE_ID_MASK
}

/// Unpack the sampler-pool id from a combined handle.
#[must_use]
pub const fn unpack_sampler_id(handle: i32) -> i32 {
    (handle >> SAMPLER_ID_SHIFT) & SAMPLER_ID_MASK
}

/// Map a stage index (`0 = Compute`, `1 = Vertex` .. `5 = Fragment`) to its
/// [`ShaderStage`].
const fn stage_from_index(index: usize) -> ShaderStage {
    match index {
        0 => ShaderStage::Compute,
        1 => ShaderStage::Vertex,
        2 => ShaderStage::TessellationControl,
        3 => ShaderStage::TessellationEvaluation,
        4 => ShaderStage::Geometry,
        _ => ShaderStage::Fragment,
    }
}

/// Clear `slot` in all OTHER graphics stages (`1..STAGE_COUNT`) whenever a
/// graphics stage writes `slot` into `cached`, because `VulkanPipeline` shares
/// one `binding`-keyed descriptor namespace across all graphics stages.
#[inline]
fn clear_other_graphics_single_slot<T>(
    cached: &mut [Vec<Option<T>>],
    stage_index: usize,
    slot: usize,
) {
    if stage_index != 0 {
        for (other, entries) in cached.iter_mut().enumerate().skip(1) {
            if other != stage_index {
                if let Some(entry) = entries.get_mut(slot) {
                    *entry = None;
                }
            }
        }
    }
}

/// Clear cached single-slot entries covered by an inline (non-separate) array
/// binding `base_binding .. base_binding + array_length` on the matching
/// pipeline bind point (`0` for compute, `1..STAGE_COUNT` for graphics).
#[inline]
fn clear_inline_array_single_slots<T>(
    cached: &mut [Vec<Option<T>>],
    is_compute: bool,
    base_binding: i32,
    array_length: i32,
) {
    let Ok(start) = usize::try_from(base_binding) else {
        return;
    };
    let Ok(len) = usize::try_from(array_length) else {
        return;
    };
    let end = start.saturating_add(len).min(256);
    if start >= end {
        return;
    }
    if is_compute {
        if let Some(v) = cached.first_mut() {
            let limit = end.min(v.len());
            for entry in &mut v[start..limit] {
                *entry = None;
            }
        }
    } else {
        for v in cached.iter_mut().skip(1) {
            let limit = end.min(v.len());
            for entry in &mut v[start..limit] {
                *entry = None;
            }
        }
    }
}

/// Host pipeline place of an array binding, which either has a descriptor set of
/// its own (`is_separate`) or uses the binding slots starting at `binding`.
const fn array_place(
    stage: ShaderStage,
    set: i32,
    binding: i32,
    array_length: i32,
    is_separate: bool,
) -> ArrayPlace {
    let is_compute = matches!(stage, ShaderStage::Compute);
    if is_separate {
        ArrayPlace::Set { is_compute, set }
    } else {
        ArrayPlace::Slots {
            is_compute,
            first: binding,
            count: array_length,
        }
    }
}

/// Returns `true` if a pool texture with `tex_target` is compatible with a
/// direct-from-pool bindless array declared for `array_target`.
///
/// Crucially keeps `Target::TextureBuffer` entries strictly isolated from
/// image-backed arrays (`Texture2D`, `Texture3D`, `Cubemap`, etc.) so image
/// arrays never incur per-draw `BufferCache` merges or `VkBufferView` churn.
const fn direct_array_accepts_texture(array_target: Target, tex_target: Target) -> bool {
    match array_target {
        Target::TextureBuffer => matches!(tex_target, Target::TextureBuffer),
        Target::Texture1D | Target::Texture1DArray => {
            matches!(tex_target, Target::Texture1D | Target::Texture1DArray)
        }
        Target::Texture2D | Target::Texture2DArray | Target::Cubemap | Target::CubemapArray => {
            matches!(
                tex_target,
                Target::Texture2D | Target::Texture2DArray | Target::Cubemap | Target::CubemapArray
            )
        }
        Target::Texture2DMultisample | Target::Texture2DMultisampleArray => {
            matches!(
                tex_target,
                Target::Texture2DMultisample | Target::Texture2DMultisampleArray
            )
        }
        Target::Texture3D => matches!(tex_target, Target::Texture3D),
    }
}

/// Returns `true` if `texture` can validly occupy a direct-from-pool storage
/// image array slot (excludes block-compressed and depth/stencil formats that
/// cannot be bound as storage images or written by `imageStore`).
fn direct_storage_image_compatible<R: Renderer + 'static>(
    texture: &Texture<R>,
    array_target: Target,
) -> bool {
    let ti = texture.info();
    if !direct_array_accepts_texture(array_target, ti.target) {
        return false;
    }
    if ti.target == Target::TextureBuffer {
        return true;
    }
    !ti.format_info.is_compressed() && !ti.format_info.format.is_depth_or_stencil()
}

/// Result of [`TextureBindingsManager::commit_bindings`]: the number of
/// bindings bound plus the C# `CommitBindings` return value (whether every
/// checked texture descriptor still matches the shader specialization state).
#[derive(Debug, Clone, Copy)]
pub struct BindingsCommit {
    /// Number of bindings successfully bound (those whose texture and sampler
    /// both resolved and whose texture has a host allocation).
    pub bound: usize,
    /// `false` if any bound texture's guest descriptor no longer matches the
    /// specialization state the shader was compiled against. Mirrors the C#
    /// `TextureBindingsManager.CommitBindings` return value.
    pub spec_state_matches: bool,
    /// `true` if the texture or sampler pool contents changed since the
    /// previous commit (the C# `poolModified` local). C# uses it to skip
    /// re-resolving handles whose per-binding cached state is still valid;
    /// this port re-resolves every declared binding on each commit, so the
    /// flag is reported for observability instead of gating a fast path.
    pub pool_modified: bool,
}

/// Key identifying a cached bindless texture or image array slot.
///
/// For direct-from-pool arrays (`is_direct == true`), `stage_index`, `set`,
/// `binding`, `handle`, and `cbuf_slot` are normalized to `0` so all shaders
/// sampling the same direct pool with the same `(target, array_length,
/// is_sampler_only)` share a single backend array and Vulkan descriptor set
/// (mirroring C# `TextureBindingsArrayCache.CacheEntryFromPoolKey`).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct ArrayCacheKey {
    is_direct: bool,
    stage_index: usize,
    set: i32,
    binding: i32,
    handle: i32,
    cbuf_slot: i32,
    target: Target,
    array_length: i32,
    is_sampler_only: bool,
}

/// Where an array is bound on the host pipeline. Compute and graphics have their
/// own bindings there, while all graphics stages share theirs.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ArrayPlace {
    /// A descriptor set of its own.
    Set { is_compute: bool, set: i32 },
    /// Consecutive binding slots, which single bindings may use as well.
    Slots {
        is_compute: bool,
        first: i32,
        count: i32,
    },
}

impl ArrayPlace {
    /// Whether binding an array at one place replaces the one at the other.
    const fn overlaps(&self, other: &Self) -> bool {
        match (*self, *other) {
            (
                Self::Set { is_compute, set },
                Self::Set {
                    is_compute: other_is_compute,
                    set: other_set,
                },
            ) => is_compute == other_is_compute && set == other_set,
            (
                Self::Slots {
                    is_compute,
                    first,
                    count,
                },
                Self::Slots {
                    is_compute: other_is_compute,
                    first: other_first,
                    count: other_count,
                },
            ) => {
                is_compute == other_is_compute
                    && first < other_first.saturating_add(other_count)
                    && other_first < first.saturating_add(count)
            }
            _ => false,
        }
    }
}

/// An array as it was last bound on the host pipeline.
#[derive(Clone, Copy, PartialEq, Eq)]
struct BoundArray {
    place: ArrayPlace,
    key: ArrayCacheKey,
    /// [`CachedArrayEntry::content_gen`] of the array at that time.
    content_gen: u64,
}

/// The arrays currently bound on the host pipeline, to not bind them again for
/// every draw.
#[derive(Default)]
struct BoundArrays(Vec<BoundArray>);

impl BoundArrays {
    /// Records that `array` is being bound. Returns `false` if it already is, with
    /// the same content.
    fn bind(&mut self, array: BoundArray) -> bool {
        if self.0.contains(&array) {
            return false;
        }
        self.0.retain(|bound| !bound.place.overlaps(&array.place));
        self.0.push(array);
        true
    }

    /// Records that a single texture or image is being bound (or unbound), which
    /// replaces one slot of any array bound there.
    fn replace_slot(&mut self, stage: ShaderStage, binding: i32) {
        if !self.0.is_empty() {
            let slot = ArrayPlace::Slots {
                is_compute: stage == ShaderStage::Compute,
                first: binding,
                count: 1,
            };
            self.0.retain(|bound| !bound.place.overlaps(&slot));
        }
    }
}

/// Cached populated backend texture/image array + invalidation stamps.
struct CachedArrayEntry<R: Renderer + 'static, A> {
    texture_pool_address: Option<u64>,
    sampler_pool_address: Option<u64>,
    texture_pool_seq: i32,
    sampler_pool_seq: i32,
    elem_count: i32,
    handles: Vec<i32>,
    /// Populated `(slot_idx, texture, invalidated_sequence)` entries for
    /// direct-from-pool arrays, mirroring C# `TextureBindingsArrayCache.CacheEntry.Textures`
    /// so cache-hit draws detect texture invalidations and run `synchronize_memory()`
    /// without rescanning the entire bindless pool.
    textures: Vec<(i32, Arc<Texture<R>>, i32)>,
    /// Per-slot cached `(packed_handle, texture, invalidated_sequence, is_buffer)`
    /// entries for indirect (`!is_direct`) arrays so pool or partial-handle updates
    /// patch ONLY genuinely changed slots without re-resolving or re-binding
    /// hundreds of unchanged textures and samplers.
    indirect_slots: Vec<Option<(i32, Arc<Texture<R>>, i32, bool)>>,
    /// Subset of `textures` whose target is `Target::TextureBuffer`.
    buffer_textures: Vec<(i32, Arc<Texture<R>>)>,
    /// Last installed sorted `(slot_idx, Arc::as_ptr(tex), invalidated_sequence)`
    /// stamps for zero-hash, zero-allocation incremental direct-pool updates.
    slot_stamps: Vec<(i32, usize, i32)>,
    /// Last installed `BufferRange` `(handle, offset, size)` per `TextureBuffer`
    /// slot so unchanged buffer views skip `set_storage` and `set_textures`.
    bound_buf_ranges: HashMap<i32, (ryujinx_graphics_gal::BufferHandle, i32, i32)>,
    /// Snapshot of `global_texture_invalidate_gen()` when `textures` was last validated.
    last_inv_gen: u64,
    /// Snapshot of `global_texture_dirty_gen()` when `textures` was last synced.
    last_dirty_gen: u64,
    /// Snapshot of `BufferCache::generation()` when `buffer_textures` were last synced.
    last_buf_gen: u64,
    /// Snapshot of `global_force_dirty_gen()` when `buffer_textures` were last synced.
    last_buf_fdg: u64,
    /// Snapshot of `GpuContext::sequence_number()` when `buffer_textures` were last synced.
    last_buf_seq: i32,
    /// Snapshot of `GpuContext::sequence_number()` when `IMAGE_STORE` last signaled modified.
    last_store_seq: i32,
    /// Presented frame in which the textures of an indirect array were last
    /// stamped as used.
    last_touch_frame: u64,
    /// Changes whenever anything in `array` might have. Unique among all arrays
    /// of one [`TextureBindingsManager`].
    content_gen: u64,
    array: A,
}

/// Per-binding-slot cached resolution for a non-array image-backed texture binding.
///
/// Indexed by `info.binding` (not shader declaration order) so slots whose
/// `(target, packed, pool, sampler, texture)` match survive shader switches
/// without re-resolving or re-calling `pipeline.set_texture_and_sampler`.
struct CachedSingleTexture<R: Renderer + 'static> {
    target: Target,
    packed: i32,
    texture: Arc<Texture<R>>,
    inv_seq: i32,
    inv_gen: u64,
    dirty_gen: u64,
    tex_pool_addr: Option<u64>,
    tex_pool_seq: i32,
    samp_pool_addr: Option<u64>,
    samp_pool_seq: i32,
    sampler_index: SamplerIndex,
    sampler_id: i32,
    /// Whether the texture was bound through a format-override view.
    format_overridden: bool,
    spec_ptr: usize,
    binding_index: usize,
    spec_matches: bool,
    scale_factor: f32,
    /// Presented frame in which `texture` was last stamped as used.
    touch_frame: u64,
    bound: bool,
}

/// Cached empty/unbound single texture or storage-image slot so shaders with
/// sparse or zero-handle slots skip `pool.get()` and `pipeline.unbind_texture()`
/// on every draw.
struct CachedEmptySingleSlot {
    packed: i32,
    tex_pool_addr: Option<u64>,
    tex_pool_seq: i32,
}

/// Per-binding-slot cached resolution for a single `Target::TextureBuffer`
/// texture or storage-image binding, avoiding repeated `pool.get()`,
/// `BufferCache` merges, and `VkBufferView` rebuilds across draws.
struct CachedSingleBufferSlot<R: Renderer + 'static> {
    target: Target,
    format: ryujinx_graphics_gal::Format,
    format_bpp: u8,
    packed: i32,
    texture: Arc<Texture<R>>,
    inv_seq: i32,
    inv_gen: u64,
    dirty_gen: u64,
    tex_pool_addr: Option<u64>,
    tex_pool_seq: i32,
    spec_ptr: usize,
    binding_index: usize,
    spec_matches: bool,
    scale_factor: f32,
    bound_range: Option<(ryujinx_graphics_gal::BufferHandle, i32, i32)>,
    last_buf_gen: u64,
    last_buf_fdg: u64,
    last_buf_seq: i32,
    bound: bool,
}

/// Per-binding-slot cached state for a non-array texture binding (`array_length == 1`).
enum CachedSingleTextureSlot<R: Renderer + 'static> {
    Image(CachedSingleTexture<R>),
    Buffer(CachedSingleBufferSlot<R>),
    Empty(CachedEmptySingleSlot),
}

/// Per-binding-slot cached resolution for a non-array storage image binding (`array_length == 1`).
struct CachedSingleImage<R: Renderer + 'static> {
    target: Target,
    format: ryujinx_graphics_gal::Format,
    format_bpp: u8,
    packed: i32,
    texture: Arc<Texture<R>>,
    inv_seq: i32,
    inv_gen: u64,
    dirty_gen: u64,
    tex_pool_addr: Option<u64>,
    tex_pool_seq: i32,
    spec_ptr: usize,
    binding_index: usize,
    spec_matches: bool,
    scale_factor: f32,
    /// Presented frame in which `texture` was last stamped as used.
    touch_frame: u64,
    bound: bool,
}

/// Per-binding-slot cached state for a non-array storage-image binding (`array_length == 1`).
enum CachedSingleImageSlot<R: Renderer + 'static> {
    Image(CachedSingleImage<R>),
    Buffer(CachedSingleBufferSlot<R>),
    Empty(CachedEmptySingleSlot),
}

/// Deferred Phase-2 binding record for a single `Target::TextureBuffer` slot.
struct PendingSingleBufTex<R: Renderer + 'static> {
    stage_index: usize,
    stage: ShaderStage,
    binding: i32,
    cache_slot: Option<usize>,
    target: Target,
    is_image: bool,
    is_store: bool,
    range: ryujinx_memory::range::MultiRange,
    texture: Arc<Texture<R>>,
}

/// Manages texture/sampler bindings for one binding context (compute or
/// graphics), committing them to the pipeline per draw/dispatch.
pub struct TextureBindingsManager<R: Renderer + 'static> {
    /// Declared texture bindings, indexed by stage.
    texture_bindings: Vec<Vec<TextureBindingInfo>>,
    /// Declared image bindings, indexed by stage (committed via `pipeline.set_image`).
    image_bindings: Vec<Vec<TextureBindingInfo>>,
    /// Start GPU virtual address of the current texture pool (C#
    /// `_texturePoolGpuVa`).
    texture_pool_gpu_va: u64,
    /// Maximum ID of the current texture pool (C# `_texturePoolMaximumId`).
    texture_pool_maximum_id: i32,
    /// Physical address the current texture pool GPU VA resolved to, cached
    /// until the pool registers change or the pools are reloaded. Stands in
    /// for the C# `_texturePool` cached pool reference: pools are owned by
    /// the channel's [`TexturePoolCache`] in this port, so the resolved pool
    /// is re-borrowed from the cache by this address on each commit instead
    /// of holding the object.
    texture_pool: Option<u64>,
    /// Start GPU virtual address of the current sampler pool (C#
    /// `_samplerPoolGpuVa`).
    sampler_pool_gpu_va: u64,
    /// Maximum ID of the current sampler pool (C# `_samplerPoolMaximumId`).
    sampler_pool_maximum_id: i32,
    /// Physical address the current sampler pool GPU VA resolved to (the C#
    /// `_samplerPool` cached pool reference; same note as
    /// [`Self::texture_pool`]).
    sampler_pool: Option<u64>,
    /// Indexing mode of the sampler pool (C# `_samplerIndex`).
    sampler_index: SamplerIndex,
    /// Texture pool the last commit bound against, by resolved address (C#
    /// `_cachedTexturePool`).
    cached_texture_pool_address: Option<u64>,
    /// Sampler pool the last commit bound against, by resolved address (C#
    /// `_cachedSamplerPool`).
    cached_sampler_pool_address: Option<u64>,
    /// Modified-sequence number of the texture pool at the last commit (C#
    /// `_texturePoolSequence`).
    texture_pool_sequence: i32,
    /// Modified-sequence number of the sampler pool at the last commit (C#
    /// `_samplerPoolSequence`).
    sampler_pool_sequence: i32,
    /// Constant buffer slot holding the texture handles (C#
    /// `_textureBufferIndex`).
    texture_buffer_index: i32,
    /// Cached `(extra_set_base_index, maximum_extra_sets)` from renderer
    /// capabilities to avoid querying `renderer.get_capabilities()` per draw.
    extra_set_caps: Option<(i32, i32)>,
    /// Cached populated `TextureArray`s for `array_length > 1` bindless arrays.
    cached_texture_arrays: HashMap<ArrayCacheKey, CachedArrayEntry<R, R::TextureArray>>,
    /// Cached populated `ImageArray`s for `array_length > 1` bindless arrays.
    cached_image_arrays: HashMap<ArrayCacheKey, CachedArrayEntry<R, R::ImageArray>>,
    /// Last [`CachedArrayEntry::content_gen`] handed out.
    array_content_gen: u64,
    /// Texture arrays bound on the host pipeline.
    bound_texture_arrays: BoundArrays,
    /// Image arrays bound on the host pipeline.
    bound_image_arrays: BoundArrays,
    /// Per-stage cached resolution for single-texture bindings (`array_length == 1`).
    cached_single_textures: Vec<Vec<Option<CachedSingleTextureSlot<R>>>>,
    /// Per-stage cached resolution for single-image bindings (`array_length == 1`).
    cached_single_images: Vec<Vec<Option<CachedSingleImageSlot<R>>>>,
    /// Reusable scratch buffer for indirect bindless array handles (zero allocs per draw).
    scratch_handles: Vec<i32>,
    /// Reusable scratch buffer for separate-sampler indirect handles (zero allocs per draw).
    scratch_sampler_handles: Vec<i32>,
    /// Reusable scratch buffer for direct-pool bindless array slot stamps (zero allocs).
    scratch_slot_stamps: Vec<(i32, usize, i32)>,
    /// Storage images bound with `IMAGE_STORE` on the last compute/dump commit.
    last_written_images: Vec<Arc<Texture<R>>>,
    /// Read-only storage images bound without `IMAGE_STORE` on the last compute commit.
    last_read_images: Vec<Arc<Texture<R>>>,
    _marker: PhantomData<R>,
}

impl<R: Renderer + 'static> Default for TextureBindingsManager<R> {
    fn default() -> Self {
        Self::new()
    }
}

impl<R: Renderer + 'static> TextureBindingsManager<R> {
    /// Create an empty binding manager.
    #[must_use]
    pub fn new() -> Self {
        Self {
            texture_bindings: (0..STAGE_COUNT).map(|_| Vec::new()).collect(),
            image_bindings: (0..STAGE_COUNT).map(|_| Vec::new()).collect(),
            texture_pool_gpu_va: 0,
            texture_pool_maximum_id: 0,
            texture_pool: None,
            sampler_pool_gpu_va: 0,
            sampler_pool_maximum_id: 0,
            sampler_pool: None,
            sampler_index: SamplerIndex::Independently,
            cached_texture_pool_address: None,
            cached_sampler_pool_address: None,
            texture_pool_sequence: 0,
            sampler_pool_sequence: 0,
            texture_buffer_index: 0,
            extra_set_caps: None,
            cached_texture_arrays: HashMap::new(),
            cached_image_arrays: HashMap::new(),
            array_content_gen: 0,
            bound_texture_arrays: BoundArrays::default(),
            bound_image_arrays: BoundArrays::default(),
            cached_single_textures: (0..STAGE_COUNT).map(|_| Vec::new()).collect(),
            cached_single_images: (0..STAGE_COUNT).map(|_| Vec::new()).collect(),
            scratch_handles: Vec::new(),
            scratch_sampler_handles: Vec::new(),
            scratch_slot_stamps: Vec::new(),
            last_written_images: Vec::new(),
            last_read_images: Vec::new(),
            _marker: PhantomData,
        }
    }

    /// Takes the storage images bound with `IMAGE_STORE` on the last commit.
    pub fn take_last_written_images(&mut self) -> Vec<Arc<Texture<R>>> {
        std::mem::take(&mut self.last_written_images)
    }

    /// Borrows the storage images bound with `IMAGE_STORE` on the last commit.
    #[must_use]
    pub fn last_written_images(&self) -> &[Arc<Texture<R>>] {
        &self.last_written_images
    }

    /// Borrows the read-only storage images bound on the last compute commit.
    #[must_use]
    pub fn last_read_images(&self) -> &[Arc<Texture<R>>] {
        &self.last_read_images
    }

    /// Collects the resolved single-texture bindings for `stage` (`0` = Compute).
    #[must_use]
    pub fn bound_single_textures(&self, stage: usize) -> Vec<Arc<Texture<R>>> {
        let Some(singles) = self.cached_single_textures.get(stage) else {
            return Vec::new();
        };
        let mut out = Vec::with_capacity(singles.len());
        for entry in singles.iter().flatten() {
            match entry {
                CachedSingleTextureSlot::Image(c) if c.bound => {
                    out.push(Arc::clone(&c.texture));
                }
                CachedSingleTextureSlot::Buffer(c) if c.bound => {
                    out.push(Arc::clone(&c.texture));
                }
                _ => {}
            }
        }
        out
    }

    /// Set the texture bindings declared by `stage`'s shader.
    pub fn set_texture_bindings(&mut self, stage: usize, bindings: Vec<TextureBindingInfo>) {
        if stage < STAGE_COUNT && self.texture_bindings[stage] != bindings {
            self.texture_bindings[stage] = bindings;
        }
    }

    /// Set the texture bindings declared by `stage`'s shader from a borrowed
    /// slice, preserving per-binding-slot single-texture caches across shader
    /// switches so unchanged `(stage, binding)` slots skip re-binding.
    pub fn set_texture_bindings_slice(&mut self, stage: usize, bindings: &[TextureBindingInfo]) {
        if stage < STAGE_COUNT && self.texture_bindings[stage].as_slice() != bindings {
            self.texture_bindings[stage].clear();
            self.texture_bindings[stage].extend_from_slice(bindings);
        }
    }

    /// Invalidate everything known about current host bindings (e.g. when
    /// switching between channels that share the host pipeline).
    pub fn invalidate_binding_cache(&mut self) {
        self.bound_texture_arrays.0.clear();
        self.bound_image_arrays.0.clear();
        for stage_cache in &mut self.cached_single_textures {
            stage_cache.clear();
        }
        for stage_cache in &mut self.cached_single_images {
            stage_cache.clear();
        }
    }

    /// Set the image bindings declared by `stage`'s shader.
    pub fn set_image_bindings(&mut self, stage: usize, bindings: Vec<TextureBindingInfo>) {
        if stage < STAGE_COUNT && self.image_bindings[stage] != bindings {
            self.image_bindings[stage] = bindings;
        }
    }

    /// Set the image bindings declared by `stage`'s shader from a borrowed
    /// slice, skipping heap allocation when unchanged.
    pub fn set_image_bindings_slice(&mut self, stage: usize, bindings: &[TextureBindingInfo]) {
        if stage < STAGE_COUNT && self.image_bindings[stage].as_slice() != bindings {
            self.image_bindings[stage].clear();
            self.image_bindings[stage].extend_from_slice(bindings);
        }
    }

    /// The number of texture bindings declared for `stage`.
    #[must_use]
    pub fn binding_count(&self, stage: usize) -> usize {
        self.texture_bindings.get(stage).map_or(0, Vec::len)
    }

    /// The number of image bindings declared for `stage`.
    #[must_use]
    pub fn image_binding_count(&self, stage: usize) -> usize {
        self.image_bindings.get(stage).map_or(0, Vec::len)
    }

    /// Clear all declared bindings.
    pub fn clear(&mut self) {
        for bindings in &mut self.texture_bindings {
            bindings.clear();
        }
        for bindings in &mut self.image_bindings {
            bindings.clear();
        }
        self.invalidate_binding_cache();
    }

    /// Sets the constant buffer slot that holds the texture handles. Mirrors
    /// C# `TextureBindingsManager.SetTextureBufferIndex`.
    pub const fn set_texture_buffer_index(&mut self, index: i32) {
        self.texture_buffer_index = index;
    }

    /// The constant buffer slot that holds the texture handles.
    #[must_use]
    pub const fn texture_buffer_index(&self) -> i32 {
        self.texture_buffer_index
    }

    /// Sets the current texture sampler pool to be used, dropping the cached
    /// resolved pool so the next use re-resolves it from the pool cache.
    /// Mirrors C# `TextureBindingsManager.SetSamplerPool` (including the
    /// `_samplerPool = null`).
    ///
    /// * `gpu_va` - Start GPU virtual address of the pool.
    /// * `maximum_id` - Maximum ID of the pool (total count minus one).
    /// * `sampler_index` - Type of the sampler pool indexing used for bound
    ///   samplers.
    pub const fn set_sampler_pool(
        &mut self,
        gpu_va: u64,
        maximum_id: i32,
        sampler_index: SamplerIndex,
    ) {
        if self.sampler_pool_gpu_va != gpu_va || self.sampler_pool_maximum_id != maximum_id {
            self.sampler_pool_gpu_va = gpu_va;
            self.sampler_pool_maximum_id = maximum_id;
            self.sampler_pool = None;
        }
        self.sampler_index = sampler_index;
    }

    /// Sets the current texture pool to be used, dropping the cached resolved
    /// pool so the next use re-resolves it from the pool cache. Mirrors C#
    /// `TextureBindingsManager.SetTexturePool` (including the
    /// `_texturePool = null`).
    ///
    /// * `gpu_va` - Start GPU virtual address of the pool.
    /// * `maximum_id` - Maximum ID of the pool (total count minus one).
    pub const fn set_texture_pool(&mut self, gpu_va: u64, maximum_id: i32) {
        if self.texture_pool_gpu_va != gpu_va || self.texture_pool_maximum_id != maximum_id {
            self.texture_pool_gpu_va = gpu_va;
            self.texture_pool_maximum_id = maximum_id;
            self.texture_pool = None;
        }
    }

    /// Forces the texture and sampler pools to be re-resolved from the pool
    /// caches on next use. Mirrors C# `TextureBindingsManager.ReloadPools`.
    ///
    /// This should be called if the memory mappings change, to ensure the
    /// correct pools are being used.
    pub const fn reload_pools(&mut self) {
        self.sampler_pool = None;
        self.texture_pool = None;
    }

    /// Start GPU virtual address of the current texture pool.
    #[must_use]
    pub const fn texture_pool_gpu_va(&self) -> u64 {
        self.texture_pool_gpu_va
    }

    /// Maximum ID of the current texture pool.
    #[must_use]
    pub const fn texture_pool_maximum_id(&self) -> i32 {
        self.texture_pool_maximum_id
    }

    /// Start GPU virtual address of the current sampler pool.
    #[must_use]
    pub const fn sampler_pool_gpu_va(&self) -> u64 {
        self.sampler_pool_gpu_va
    }

    /// Maximum ID of the current sampler pool.
    #[must_use]
    pub const fn sampler_pool_maximum_id(&self) -> i32 {
        self.sampler_pool_maximum_id
    }

    /// Indexing mode of the current sampler pool.
    #[must_use]
    pub const fn sampler_index(&self) -> SamplerIndex {
        self.sampler_index
    }

    /// Gets the texture and sampler pool for the GPU virtual addresses that
    /// are currently set, resolving them from the channel pool caches.
    /// Mirrors C# `TextureBindingsManager.GetPools`: an unresolved pool is
    /// translated through `memory_manager` and, if the address is mapped,
    /// looked up (or created) in its pool cache; a pool whose GPU VA is
    /// unmapped stays unresolved (`None`), so binds against it skip
    /// gracefully.
    ///
    /// Where C# caches the resolved pool object reference, this port caches
    /// the translated physical address and re-borrows the cache-owned pool
    /// from it on every call (a `find_or_create` address hit returns the same
    /// pool; the extra lookup also refreshes the pool's LRU timestamp, which
    /// C# only does when re-resolving).
    fn get_pools<'t, 's>(
        &mut self,
        memory_manager: &MemoryManager,
        physical_memory: &Arc<PhysicalMemory>,
        texture_pool_cache: &'t mut TexturePoolCache<R>,
        sampler_pool_cache: &'s mut SamplerPoolCache<R>,
    ) -> (
        Option<&'t mut TexturePool<R>>,
        Option<&'s mut SamplerPool<R>>,
    ) {
        if self.texture_pool.is_none() {
            let pool_address = memory_manager.translate(self.texture_pool_gpu_va);

            if pool_address != PTE_UNMAPPED {
                self.texture_pool = Some(pool_address);
            }
        }

        if self.sampler_pool.is_none() {
            let pool_address = memory_manager.translate(self.sampler_pool_gpu_va);

            if pool_address != PTE_UNMAPPED {
                self.sampler_pool = Some(pool_address);
            }
        }

        // C# hands the pool caches its `TextureBindingsArrayCache` so evicted
        // pools drop their array bindings; the array-bindings cache is not
        // ported yet, so eviction has nothing to clear here.
        let texture_pool = self.texture_pool.map(|pool_address| {
            texture_pool_cache.find_or_create_ref(
                physical_memory,
                pool_address,
                self.texture_pool_maximum_id,
                &mut |_| {},
            )
        });
        let sampler_pool = self.sampler_pool.map(|pool_address| {
            sampler_pool_cache.find_or_create_ref(
                physical_memory,
                pool_address,
                self.sampler_pool_maximum_id,
                &mut |_| {},
            )
        });

        (texture_pool, sampler_pool)
    }

    /// Gets a texture and a sampler from their respective pools from a
    /// texture ID and a sampler ID, resolving the pools from the channel pool
    /// caches. Mirrors C# `TextureBindingsManager.GetTextureAndSampler`
    /// (where C# would throw on an unset texture pool, an unresolved pool or
    /// ID yields `None` here).
    pub fn get_texture_and_sampler<'s>(
        &mut self,
        texture_id: i32,
        sampler_id: i32,
        memory_manager: &MemoryManager,
        physical_memory: &Arc<PhysicalMemory>,
        texture_pool_cache: &mut TexturePoolCache<R>,
        sampler_pool_cache: &'s mut SamplerPoolCache<R>,
        texture_cache: &mut TextureCache<R>,
    ) -> (Option<Arc<Texture<R>>>, Option<&'s Sampler<R>>) {
        let (texture_pool, sampler_pool) = self.get_pools(
            memory_manager,
            physical_memory,
            texture_pool_cache,
            sampler_pool_cache,
        );

        let texture =
            texture_pool.and_then(|pool| pool.get(texture_id, memory_manager, texture_cache));
        let sampler = sampler_pool.and_then(|pool| pool.get(sampler_id));

        (texture, sampler)
    }

    /// Resolve a Maxwell combined or separate-sampler handle from the stage's
    /// constant buffer(s) with an extra word stride `extra_words` (used for
    /// constant-buffer-backed texture/image arrays), matching C#
    /// `TextureBindingsManager.ReadPackedId` / `TextureBindingsArrayCache.UpdateFromBuffer`.
    fn resolve_packed_id_at(
        &self,
        stage_index: usize,
        info: &TextureBindingInfo,
        extra_words: i32,
        read_cbuf_word: &impl CbufWordReader,
    ) -> i32 {
        let (tex_slot, samp_slot) =
            texture_handle::unpack_slots(info.cbuf_slot, self.texture_buffer_index);
        let (tex_off, samp_off, handle_type) = texture_handle::unpack_offsets(info.handle);

        let mut packed = read_cbuf_word.read_word(stage_index, tex_slot, tex_off + extra_words);
        if handle_type != TextureHandleType::CombinedSampler {
            let mut sampler_handle =
                if handle_type == TextureHandleType::SeparateConstantSamplerHandle {
                    samp_off
                } else {
                    read_cbuf_word.read_word(stage_index, samp_slot, samp_off + extra_words)
                };
            if matches!(
                handle_type,
                TextureHandleType::SeparateSamplerId
                    | TextureHandleType::SeparateConstantSamplerHandle
            ) {
                sampler_handle <<= SAMPLER_ID_SHIFT;
            }
            packed |= sampler_handle;
        }
        packed
    }

    /// Bulk-resolve `elem_count` indirect texture/sampler handles into `out`
    /// using at most two contiguous constant-buffer slice reads instead of
    /// `elem_count` individual 4-byte lookups.
    fn resolve_packed_ids_bulk(
        &self,
        stage_index: usize,
        info: &TextureBindingInfo,
        elem_count: i32,
        words_per_handle: i32,
        read_cbuf_word: &impl CbufWordReader,
        out: &mut Vec<i32>,
        scratch_samp: &mut Vec<i32>,
    ) {
        let count = elem_count.max(0) as usize;
        out.resize(count, 0);
        if count == 0 {
            return;
        }
        let (tex_slot, samp_slot) =
            texture_handle::unpack_slots(info.cbuf_slot, self.texture_buffer_index);
        let (tex_off, samp_off, handle_type) = texture_handle::unpack_offsets(info.handle);

        read_cbuf_word.read_words_strided(stage_index, tex_slot, tex_off, words_per_handle, out);
        match handle_type {
            TextureHandleType::CombinedSampler => {}
            TextureHandleType::SeparateConstantSamplerHandle => {
                let shifted = samp_off << SAMPLER_ID_SHIFT;
                for p in out.iter_mut() {
                    *p |= shifted;
                }
            }
            TextureHandleType::SeparateSamplerId => {
                scratch_samp.resize(count, 0);
                read_cbuf_word.read_words_strided(
                    stage_index,
                    samp_slot,
                    samp_off,
                    words_per_handle,
                    scratch_samp,
                );
                for (p, &s) in out.iter_mut().zip(scratch_samp.iter()) {
                    *p |= s << SAMPLER_ID_SHIFT;
                }
            }
            _ => {
                scratch_samp.resize(count, 0);
                read_cbuf_word.read_words_strided(
                    stage_index,
                    samp_slot,
                    samp_off,
                    words_per_handle,
                    scratch_samp,
                );
                for (p, &s) in out.iter_mut().zip(scratch_samp.iter()) {
                    *p |= s;
                }
            }
        }
    }

    /// Resolve a Maxwell combined or separate-sampler handle from the stage's
    /// constant buffer(s), matching C# `TextureBindingsManager.ReadPackedId`.
    fn resolve_packed_id(
        &self,
        stage_index: usize,
        info: &TextureBindingInfo,
        read_cbuf_word: &impl CbufWordReader,
    ) -> i32 {
        self.resolve_packed_id_at(stage_index, info, 0, read_cbuf_word)
    }

    /// Resolve and bind every declared texture+sampler and storage image to
    /// `renderer.pipeline()`, updating render-scale slots in `support_buffer_updater`.
    ///
    /// Mirrors C# `TextureBindingsManager.CommitBindings` (`CommitTextureBindings`,
    /// `CommitImageBindings`, and `CommitRenderScale`) and `TextureBindingsArrayCache`
    /// for array descriptors (`array_length > 1`, including separate extra sets 4+).
    ///
    /// `read_cbuf_word(stage_index, cbuf_slot, word_offset)` reads a 32-bit word
    /// from the constant buffer bound at `(stage_index, cbuf_slot)` (where
    /// `stage_index` is `0` for Compute and `1..=5` for Vertex..Fragment).
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn commit_bindings(
        &mut self,
        renderer: &R,
        read_cbuf_word: impl CbufWordReader,
        memory_manager: &MemoryManager,
        physical_memory: &Arc<PhysicalMemory>,
        texture_pool_cache: &mut TexturePoolCache<R>,
        sampler_pool_cache: &mut SamplerPoolCache<R>,
        texture_cache: &mut TextureCache<R>,
        mut buffer_cache: Option<&mut BufferCache>,
        spec_state: &ShaderSpecializationState,
        mut support_buffer_updater: Option<&mut SupportBufferUpdater>,
    ) -> BindingsCommit {
        let pipeline = renderer.pipeline();
        let (mut texture_pool, mut sampler_pool) = self.get_pools(
            memory_manager,
            physical_memory,
            texture_pool_cache,
            sampler_pool_cache,
        );

        let texture_pool_address = texture_pool.as_deref().map(TexturePool::address);
        let sampler_pool_address = sampler_pool.as_deref().map(SamplerPool::address);

        if self.cached_texture_pool_address != texture_pool_address
            || self.cached_sampler_pool_address != sampler_pool_address
        {
            self.cached_texture_pool_address = texture_pool_address;
            self.cached_sampler_pool_address = sampler_pool_address;
        }

        let diag = ctex_diag_enabled();
        let t_pool = diag.then(std::time::Instant::now);
        let mut pool_modified = false;

        if let Some(pool) = texture_pool.as_deref_mut() {
            pool.sync_remaps(memory_manager, texture_cache);
            texture_cache.sync_sparse_textures(memory_manager, buffer_cache.as_deref());
            let texture_pool_sequence = pool.check_modified(texture_cache);
            if self.texture_pool_sequence != texture_pool_sequence {
                pool_modified = true;
                self.texture_pool_sequence = texture_pool_sequence;
            }
        }

        if let Some(pool) = sampler_pool.as_deref_mut() {
            let sampler_pool_sequence = pool.check_modified();
            if self.sampler_pool_sequence != sampler_pool_sequence {
                pool_modified = true;
                self.sampler_pool_sequence = sampler_pool_sequence;
            }
        }
        if let Some(t0) = t_pool {
            CTEX_POOL_SYNC_NS.fetch_add(
                u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                AtomicOrdering::Relaxed,
            );
        }

        let mut bound = 0usize;
        let mut spec_state_matches = true;
        let mut scale_slot = 0usize;
        let mut fragment_scale_count = 0i32;
        let push_render_scale = |updater: &mut Option<&mut SupportBufferUpdater>,
                                 scale_slot: &mut usize,
                                 fragment_scale_count: &mut i32,
                                 stage: ShaderStage,
                                 scale: f32,
                                 flags: TextureUsageFlags| {
            if !stage.supports_render_scale() {
                return;
            }
            if let Some(u) = updater.as_deref_mut() {
                if *scale_slot + 1 < RENDER_SCALE_MAX_COUNT {
                    // Fragment `TexelFetchScale` uses negative scale values to add
                    // `mod(gl_FragCoord, -scale)` so 4K fragment passes sample exact
                    // corresponding 4K subpixels instead of duplicating even pixels 2x2.
                    let rt_scale = u.render_target_scale();
                    let encoded = if stage == ShaderStage::Fragment
                        && scale > 1.0
                        && rt_scale > 1.0
                        && (scale - rt_scale).abs() <= f32::EPSILON
                        && !flags.contains(TextureUsageFlags::IMAGE_STORE)
                    {
                        -scale
                    } else {
                        scale
                    };
                    u.update_render_scale(*scale_slot, encoded);
                    *scale_slot += 1;
                    if stage == ShaderStage::Fragment {
                        *fragment_scale_count += 1;
                    }
                }
            }
        };
        let mut extra_set_caps = self.extra_set_caps;
        let mut cached_tex_arrays = std::mem::take(&mut self.cached_texture_arrays);
        let mut cached_img_arrays = std::mem::take(&mut self.cached_image_arrays);
        let mut array_content_gen = self.array_content_gen;
        let mut bound_tex_arrays = std::mem::take(&mut self.bound_texture_arrays);
        let mut bound_img_arrays = std::mem::take(&mut self.bound_image_arrays);
        let mut cached_singles = std::mem::take(&mut self.cached_single_textures);
        let mut cached_single_imgs = std::mem::take(&mut self.cached_single_images);
        let mut scratch_handles = std::mem::take(&mut self.scratch_handles);
        let mut scratch_sampler_handles = std::mem::take(&mut self.scratch_sampler_handles);
        let mut scratch_slot_stamps = std::mem::take(&mut self.scratch_slot_stamps);
        let dump_active = crate::frame_dump::is_active();
        if !self.last_written_images.is_empty() {
            self.last_written_images.clear();
        }
        if !self.last_read_images.is_empty() {
            self.last_read_images.clear();
        }
        let mut written_images: Vec<Arc<Texture<R>>> = Vec::new();
        let mut read_images: Vec<Arc<Texture<R>>> = Vec::new();
        let cur_inv_gen = super::texture::global_texture_invalidate_gen();
        let cur_dirty_gen = super::texture::global_texture_dirty_gen();
        let cur_db_dirty_gen = super::texture::global_direct_bindless_dirty_gen();
        let cur_buf_gen = buffer_cache.as_deref().map_or(0, BufferCache::generation);
        let cur_buf_fdg = crate::memory::buffer::global_force_dirty_gen();
        let cur_seq = texture_cache.context().sequence_number();
        // Cache hits below bypass the texture pool, which otherwise stamps
        // textures as used. They have to do it themselves (once per frame), or
        // the VRAM budgets take permanently bound textures for idle ones and
        // evict them mid-use.
        let cur_frame = texture_cache.context().frame_number();
        let spec_ptr = std::ptr::from_ref(spec_state) as usize;
        if cached_tex_arrays.len() > 512 {
            cached_tex_arrays.clear();
        }
        if cached_img_arrays.len() > 512 {
            cached_img_arrays.clear();
        }
        let words_per_handle = (TEXTURE_HANDLE_SIZE_IN_BYTES / 4) as i32;
        // Two-phase `Target::TextureBuffer` binding (mirrors Ryubing C#
        // `BufferManager.CommitBufferTextureBindings`): Phase 1 calls
        // `bc.create_buffer_from_range` for every buffer texture across all
        // stages/arrays so all `BufferCache` merges settle first; Phase 2 then
        // resolves every `BufferRange`, updates `host.set_storage`, and binds
        // live `VkBufferView`s so no binding ever holds a deleted pre-merge handle.
        let mut pending_single_buf_tex: Vec<PendingSingleBufTex<R>> = Vec::new();
        let mut pending_tex_array_bufs: Vec<(
            ArrayCacheKey,
            ShaderStage,
            Target,
            i32,
            ryujinx_memory::range::MultiRange,
            Arc<Texture<R>>,
        )> = Vec::new();
        let mut pending_tex_array_commits: Vec<(ArrayCacheKey, ShaderStage, i32, i32)> = Vec::new();
        let mut pending_img_array_bufs: Vec<(
            ArrayCacheKey,
            ShaderStage,
            Target,
            bool,
            i32,
            ryujinx_memory::range::MultiRange,
            Arc<Texture<R>>,
        )> = Vec::new();
        let mut pending_img_array_commits: Vec<(ArrayCacheKey, ShaderStage, i32, i32)> = Vec::new();

        // HelperFunctionManager::get_scale_index lays out `render_scale[1..]` with
        // Fragment bindings FIRST (`0..fragment_render_scale_count`) and Vertex
        // bindings SECOND (`fragment_render_scale_count..`), while Compute uses
        // stage 0 exclusively. Stages 2..=4 (Tess/Geom) do not support render scale.
        const STAGE_ORDER: [usize; STAGE_COUNT] = [0, 5, 1, 2, 3, 4];
        for stage_index in STAGE_ORDER {
            let stage = stage_from_index(stage_index);
            let tex_bindings = &self.texture_bindings[stage_index];
            let img_bindings = &self.image_bindings[stage_index];

            // --- Texture & sampler bindings ---
            if !tex_bindings.is_empty() {
                let has_non_sampler = tex_bindings.iter().any(|b| !b.is_sampler_only);
                if has_non_sampler && texture_pool.is_none() {
                    tracing::error!(
                        target: "gpu",
                        "Shader stage \"{stage:?}\" uses textures, but texture pool was not set."
                    );
                    continue;
                }
                for (index, info) in tex_bindings.iter().enumerate() {
                    if info.array_length > 1 {
                        let t_arr = diag.then(std::time::Instant::now);
                        let (_, _, handle_type) = texture_handle::unpack_offsets(info.handle);
                        let is_direct = handle_type == TextureHandleType::Direct;
                        let is_buffer = info.target == Target::TextureBuffer;
                        let cache_key = ArrayCacheKey {
                            is_direct,
                            stage_index: if is_direct { 0 } else { stage_index },
                            set: if is_direct { 0 } else { info.set },
                            binding: if is_direct { 0 } else { info.binding },
                            handle: if is_direct { 0 } else { info.handle },
                            cbuf_slot: if is_direct { 0 } else { info.cbuf_slot },
                            target: info.target,
                            array_length: info.array_length,
                            is_sampler_only: info.is_sampler_only,
                        };
                        let elem_count = if is_direct && info.is_sampler_only {
                            (self.sampler_pool_maximum_id + 1)
                                .max(0)
                                .min(info.array_length)
                        } else if is_direct {
                            (self.texture_pool_maximum_id + 1)
                                .max(0)
                                .min(info.array_length)
                        } else {
                            info.array_length
                        };
                        scratch_handles.clear();
                        if !is_direct {
                            self.resolve_packed_ids_bulk(
                                stage_index,
                                info,
                                elem_count,
                                words_per_handle,
                                &read_cbuf_word,
                                &mut scratch_handles,
                                &mut scratch_sampler_handles,
                            );
                        }

                        let entry = cached_tex_arrays.entry(cache_key).or_insert_with(|| {
                            CachedArrayEntry {
                                texture_pool_address: None,
                                sampler_pool_address: None,
                                texture_pool_seq: i32::MIN,
                                sampler_pool_seq: i32::MIN,
                                elem_count: -1,
                                handles: Vec::new(),
                                textures: Vec::new(),
                                indirect_slots: Vec::new(),
                                buffer_textures: Vec::new(),
                                slot_stamps: Vec::new(),
                                bound_buf_ranges: HashMap::new(),
                                last_inv_gen: 0,
                                last_dirty_gen: 0,
                                last_buf_gen: u64::MAX,
                                last_buf_fdg: u64::MAX,
                                last_buf_seq: i32::MIN,
                                last_store_seq: i32::MIN,
                                last_touch_frame: u64::MAX,
                                content_gen: 0,
                                array: renderer.create_texture_array(info.array_length, is_buffer),
                            }
                        });

                        let pools_changed = if is_direct && info.is_sampler_only {
                            entry.sampler_pool_address != sampler_pool_address
                                || entry.sampler_pool_seq != self.sampler_pool_sequence
                                || entry.elem_count != elem_count
                        } else if is_direct {
                            entry.texture_pool_address != texture_pool_address
                                || entry.texture_pool_seq != self.texture_pool_sequence
                                || entry.elem_count != elem_count
                        } else {
                            entry.texture_pool_address != texture_pool_address
                                || entry.sampler_pool_address != sampler_pool_address
                                || entry.texture_pool_seq != self.texture_pool_sequence
                                || entry.sampler_pool_seq != self.sampler_pool_sequence
                                || entry.elem_count != elem_count
                        };
                        let handles_changed = !is_direct && entry.handles != scratch_handles;
                        let textures_valid = if entry.last_inv_gen == cur_inv_gen {
                            true
                        } else {
                            let ok = if is_direct {
                                entry.textures.iter().all(|(_, tex, seq)| {
                                    !tex.is_disposed() && tex.invalidated_sequence() == *seq
                                })
                            } else {
                                entry
                                    .indirect_slots
                                    .iter()
                                    .flatten()
                                    .all(|(_, tex, seq, _)| {
                                        !tex.is_disposed() && tex.invalidated_sequence() == *seq
                                    })
                            };
                            if ok {
                                entry.last_inv_gen = cur_inv_gen;
                            }
                            ok
                        };

                        if pools_changed || handles_changed || !textures_valid {
                            array_content_gen += 1;
                            entry.content_gen = array_content_gen;
                            let can_delta = is_direct
                                && !info.is_sampler_only
                                && textures_valid
                                && entry.texture_pool_address == texture_pool_address
                                && entry.elem_count == elem_count
                                && entry.texture_pool_seq != i32::MIN;
                            let mut patched_via_delta = false;
                            if can_delta {
                                if let Some(pool) = texture_pool.as_deref_mut() {
                                    let _ = pool.scan_populated_direct_ref(
                                        elem_count,
                                        memory_manager,
                                        texture_cache,
                                    );
                                    self.texture_pool_sequence = pool.modified_sequence_number();
                                    if let Some(deltas) =
                                        pool.direct_delta_since(entry.texture_pool_seq)
                                    {
                                        let prev_seq = entry.texture_pool_seq;
                                        for &(d_seq, slot_idx, ref new_tex) in deltas {
                                            if d_seq <= prev_seq || slot_idx >= elem_count {
                                                continue;
                                            }
                                            let accept = new_tex.as_ref().filter(|t| {
                                                direct_array_accepts_texture(
                                                    info.target,
                                                    t.info().target,
                                                )
                                            });
                                            if let Some(texture) = accept {
                                                texture.synchronize_memory();
                                                let inv_seq = texture.invalidated_sequence();
                                                let ptr = Arc::as_ptr(texture) as usize;
                                                let stamp = (slot_idx, ptr, inv_seq);
                                                let unchanged = match entry
                                                    .slot_stamps
                                                    .binary_search_by_key(&slot_idx, |s| s.0)
                                                {
                                                    Ok(pos) => {
                                                        let same = entry.slot_stamps[pos] == stamp;
                                                        entry.slot_stamps[pos] = stamp;
                                                        same
                                                    }
                                                    Err(pos) => {
                                                        entry.slot_stamps.insert(pos, stamp);
                                                        false
                                                    }
                                                };
                                                match entry
                                                    .textures
                                                    .binary_search_by_key(&slot_idx, |t| t.0)
                                                {
                                                    Ok(pos) => {
                                                        entry.textures[pos] = (
                                                            slot_idx,
                                                            Arc::clone(texture),
                                                            inv_seq,
                                                        );
                                                    }
                                                    Err(pos) => {
                                                        entry.textures.insert(
                                                            pos,
                                                            (
                                                                slot_idx,
                                                                Arc::clone(texture),
                                                                inv_seq,
                                                            ),
                                                        );
                                                    }
                                                }
                                                if texture.info().target == Target::TextureBuffer {
                                                    if !unchanged {
                                                        entry.bound_buf_ranges.remove(&slot_idx);
                                                    }
                                                    match entry
                                                        .buffer_textures
                                                        .binary_search_by_key(&slot_idx, |t| t.0)
                                                    {
                                                        Ok(pos) => {
                                                            entry.buffer_textures[pos] =
                                                                (slot_idx, Arc::clone(texture));
                                                        }
                                                        Err(pos) => {
                                                            entry.buffer_textures.insert(
                                                                pos,
                                                                (slot_idx, Arc::clone(texture)),
                                                            );
                                                        }
                                                    }
                                                    let range = texture.range();
                                                    if let Some(bc) = buffer_cache.as_deref_mut() {
                                                        let buf_stage =
                                                            BufferStage::from_u8(stage as u8);
                                                        bc.create_buffer_from_range(
                                                            &range, buf_stage,
                                                        );
                                                    }
                                                    pending_tex_array_bufs.push((
                                                        cache_key,
                                                        stage,
                                                        info.target,
                                                        slot_idx,
                                                        range,
                                                        Arc::clone(texture),
                                                    ));
                                                } else {
                                                    if let Ok(bpos) = entry
                                                        .buffer_textures
                                                        .binary_search_by_key(&slot_idx, |t| t.0)
                                                    {
                                                        entry.buffer_textures.remove(bpos);
                                                        entry.bound_buf_ranges.remove(&slot_idx);
                                                    }
                                                    if !unchanged {
                                                        texture.with_target_host_texture(
                                                            info.target,
                                                            |host| {
                                                                if let Some(host) = host {
                                                                    entry.array.set_textures(
                                                                        slot_idx,
                                                                        &[host],
                                                                    );
                                                                }
                                                            },
                                                        );
                                                    }
                                                }
                                            } else {
                                                if let Ok(pos) = entry
                                                    .slot_stamps
                                                    .binary_search_by_key(&slot_idx, |s| s.0)
                                                {
                                                    entry.slot_stamps.remove(pos);
                                                }
                                                if let Ok(pos) = entry
                                                    .textures
                                                    .binary_search_by_key(&slot_idx, |t| t.0)
                                                {
                                                    entry.textures.remove(pos);
                                                }
                                                if let Ok(pos) = entry
                                                    .buffer_textures
                                                    .binary_search_by_key(&slot_idx, |t| t.0)
                                                {
                                                    entry.buffer_textures.remove(pos);
                                                    entry.bound_buf_ranges.remove(&slot_idx);
                                                }
                                            }
                                        }
                                        if entry.last_dirty_gen != cur_db_dirty_gen {
                                            for (_, tex, _) in &entry.textures {
                                                tex.synchronize_memory();
                                            }
                                        }
                                        patched_via_delta = true;
                                    }
                                }
                            }
                            if !patched_via_delta {
                                if is_direct && info.is_sampler_only {
                                    entry.textures.clear();
                                    entry.buffer_textures.clear();
                                    if let Some(sp) = sampler_pool.as_deref_mut() {
                                        for slot_idx in 0..elem_count {
                                            if let Some(sampler) = sp.get_synced(slot_idx) {
                                                let host_sampler = sampler.get_host_sampler(false);
                                                entry.array.set_samplers(slot_idx, &[host_sampler]);
                                            }
                                        }
                                    }
                                } else if is_direct {
                                    entry.textures.clear();
                                    entry.buffer_textures.clear();
                                    let need_sync_unchanged =
                                        entry.last_dirty_gen != cur_db_dirty_gen;
                                    if let Some(pool) = texture_pool.as_deref_mut() {
                                        let populated = pool.scan_populated_direct_ref(
                                            elem_count,
                                            memory_manager,
                                            texture_cache,
                                        );
                                        scratch_slot_stamps.clear();
                                        let old_stamps = &entry.slot_stamps;
                                        let mut old_i = 0usize;
                                        for (slot_idx, texture) in populated {
                                            let slot_idx = *slot_idx;
                                            if slot_idx >= elem_count {
                                                break;
                                            }
                                            let tex_target = texture.info().target;
                                            if !direct_array_accepts_texture(
                                                info.target,
                                                tex_target,
                                            ) {
                                                continue;
                                            }
                                            let inv_seq = texture.invalidated_sequence();
                                            let ptr = Arc::as_ptr(texture) as usize;
                                            while old_i < old_stamps.len()
                                                && old_stamps[old_i].0 < slot_idx
                                            {
                                                old_i += 1;
                                            }
                                            let unchanged = old_i < old_stamps.len()
                                                && old_stamps[old_i] == (slot_idx, ptr, inv_seq);
                                            if !unchanged || need_sync_unchanged {
                                                texture.synchronize_memory();
                                            }
                                            scratch_slot_stamps.push((slot_idx, ptr, inv_seq));
                                            entry.textures.push((
                                                slot_idx,
                                                Arc::clone(texture),
                                                inv_seq,
                                            ));
                                            if tex_target == Target::TextureBuffer {
                                                if !unchanged {
                                                    entry.bound_buf_ranges.remove(&slot_idx);
                                                }
                                                entry
                                                    .buffer_textures
                                                    .push((slot_idx, Arc::clone(texture)));
                                                let range = texture.range();
                                                if let Some(bc) = buffer_cache.as_deref_mut() {
                                                    let buf_stage =
                                                        BufferStage::from_u8(stage as u8);
                                                    bc.create_buffer_from_range(&range, buf_stage);
                                                }
                                                pending_tex_array_bufs.push((
                                                    cache_key,
                                                    stage,
                                                    info.target,
                                                    slot_idx,
                                                    range,
                                                    Arc::clone(texture),
                                                ));
                                            } else if !unchanged {
                                                texture.with_target_host_texture(
                                                    info.target,
                                                    |host| {
                                                        if let Some(host) = host {
                                                            entry
                                                                .array
                                                                .set_textures(slot_idx, &[host]);
                                                        }
                                                    },
                                                );
                                            }
                                        }
                                        std::mem::swap(
                                            &mut entry.slot_stamps,
                                            &mut scratch_slot_stamps,
                                        );
                                        self.texture_pool_sequence =
                                            pool.modified_sequence_number();
                                    }
                                } else if let Some(pool) = texture_pool.as_deref_mut() {
                                    let count_usize = elem_count.max(0) as usize;
                                    let same_tex_pool =
                                        entry.texture_pool_address == texture_pool_address;
                                    let tex_pool_seq_same = same_tex_pool
                                        && entry.texture_pool_seq == self.texture_pool_sequence;
                                    let same_samp_pool = entry.sampler_pool_address
                                        == sampler_pool_address
                                        && entry.sampler_pool_seq == self.sampler_pool_sequence;
                                    let need_sync_dirty = entry.last_dirty_gen != cur_dirty_gen;
                                    let need_buf_resync = entry.last_buf_gen != cur_buf_gen
                                        || entry.last_buf_fdg != cur_buf_fdg
                                        || entry.last_buf_seq != cur_seq;
                                    if !same_tex_pool || entry.indirect_slots.len() != count_usize {
                                        entry.indirect_slots.clear();
                                        entry.indirect_slots.resize(count_usize, None);
                                        entry.buffer_textures.clear();
                                        entry.bound_buf_ranges.clear();
                                    }
                                    let mut any_buf_changed = false;
                                    for slot_idx in 0..elem_count {
                                        let s_idx = slot_idx as usize;
                                        let packed = scratch_handles[s_idx];
                                        let texture_id = unpack_texture_id(packed);
                                        let old_packed = entry.handles.get(s_idx).copied();
                                        if let Some((
                                            ref cached_packed,
                                            ref cached_tex,
                                            cached_inv_seq,
                                            cached_is_buf,
                                        )) = entry.indirect_slots[s_idx]
                                        {
                                            if *cached_packed == packed
                                                && same_samp_pool
                                                && !cached_tex.is_disposed()
                                                && cached_tex.invalidated_sequence()
                                                    == cached_inv_seq
                                                && (tex_pool_seq_same
                                                    || pool.is_slot_unchanged_synced(
                                                        texture_id,
                                                        cached_tex,
                                                        texture_cache,
                                                    ))
                                            {
                                                if need_sync_dirty
                                                    || cached_tex.has_deferred_copies()
                                                {
                                                    cached_tex.synchronize_memory();
                                                }
                                                if cached_is_buf && need_buf_resync {
                                                    let range = cached_tex.range();
                                                    if let Some(bc) = buffer_cache.as_deref_mut() {
                                                        let buf_stage =
                                                            BufferStage::from_u8(stage as u8);
                                                        bc.create_buffer_from_range(
                                                            &range, buf_stage,
                                                        );
                                                    }
                                                    pending_tex_array_bufs.push((
                                                        cache_key,
                                                        stage,
                                                        info.target,
                                                        slot_idx,
                                                        range,
                                                        Arc::clone(cached_tex),
                                                    ));
                                                }
                                                continue;
                                            }
                                            if cached_is_buf {
                                                any_buf_changed = true;
                                                entry.bound_buf_ranges.remove(&slot_idx);
                                            }
                                        } else if old_packed == Some(packed)
                                            && same_tex_pool
                                            && same_samp_pool
                                            && (tex_pool_seq_same
                                                || pool.is_slot_empty_unchanged_synced(
                                                    texture_id,
                                                    texture_cache,
                                                ))
                                        {
                                            continue;
                                        }

                                        let sampler_id =
                                            if self.sampler_index == SamplerIndex::ViaHeaderIndex {
                                                texture_id
                                            } else {
                                                unpack_sampler_id(packed)
                                            };
                                        let sampler_opt = if is_buffer {
                                            None
                                        } else {
                                            sampler_pool
                                                .as_deref_mut()
                                                .and_then(|sp| sp.get_synced(sampler_id))
                                        };
                                        let allow_srgb = sampler_opt.is_none_or(Sampler::is_srgb);

                                        if let Some(texture) = pool.get_synced(
                                            texture_id,
                                            memory_manager,
                                            texture_cache,
                                        ) {
                                            if info.flags.intersects(
                                                TextureUsageFlags::RES_SCALE_UNSUPPORTED
                                                    | TextureUsageFlags::IMAGE_STORE,
                                            ) {
                                                texture.blacklist_scale();
                                            }
                                            texture.synchronize_memory();
                                            let inv_seq = texture.invalidated_sequence();
                                            let tex_is_buf =
                                                texture.info().target == Target::TextureBuffer;
                                            if tex_is_buf {
                                                any_buf_changed = true;
                                                entry.bound_buf_ranges.remove(&slot_idx);
                                                let range = texture.range();
                                                if let Some(bc) = buffer_cache.as_deref_mut() {
                                                    let buf_stage =
                                                        BufferStage::from_u8(stage as u8);
                                                    bc.create_buffer_from_range(&range, buf_stage);
                                                }
                                                pending_tex_array_bufs.push((
                                                    cache_key,
                                                    stage,
                                                    info.target,
                                                    slot_idx,
                                                    range,
                                                    Arc::clone(&texture),
                                                ));
                                            } else {
                                                // Honor Maxwell sampler `!is_srgb()` (`GL_SKIP_DECODE_EXT`)
                                                // on texture-array slots just like single textures so
                                                // sRGB UI/font atlases are never double-linearized.
                                                let format_override = if allow_srgb {
                                                    None
                                                } else {
                                                    let d = pool.get_cached_descriptor(texture_id);
                                                    if d.unpack_srgb() {
                                                        format_table::try_get_texture_format(
                                                            d.unpack_format(),
                                                            false,
                                                        )
                                                        .map(|fi| fi.format)
                                                    } else {
                                                        None
                                                    }
                                                };
                                                texture.with_target_and_format_host_texture(
                                                    info.target,
                                                    format_override,
                                                    |host| {
                                                        if let Some(host) = host {
                                                            entry
                                                                .array
                                                                .set_textures(slot_idx, &[host]);
                                                        }
                                                    },
                                                );
                                            }
                                            entry.indirect_slots[s_idx] =
                                                Some((packed, texture, inv_seq, tex_is_buf));
                                        } else {
                                            entry.indirect_slots[s_idx] = None;
                                        }

                                        if let Some(sampler) = sampler_opt {
                                            let host_sampler = sampler.get_host_sampler(false);
                                            entry.array.set_samplers(slot_idx, &[host_sampler]);
                                        }
                                    }
                                    if any_buf_changed {
                                        entry.buffer_textures.clear();
                                        for (s_idx, slot) in entry.indirect_slots.iter().enumerate()
                                        {
                                            if let Some((_, ref tex, _, true)) = *slot {
                                                entry
                                                    .buffer_textures
                                                    .push((s_idx as i32, Arc::clone(tex)));
                                            }
                                        }
                                    }
                                    patched_via_delta = true;
                                }
                            }

                            entry.texture_pool_address = texture_pool_address;
                            entry.sampler_pool_address = sampler_pool_address;
                            entry.texture_pool_seq = self.texture_pool_sequence;
                            entry.sampler_pool_seq = self.sampler_pool_sequence;
                            entry.elem_count = elem_count;
                            entry.handles.clear();
                            entry.handles.extend_from_slice(&scratch_handles);
                            entry.last_inv_gen = cur_inv_gen;
                            entry.last_dirty_gen = if is_direct {
                                cur_db_dirty_gen
                            } else {
                                cur_dirty_gen
                            };
                            entry.last_buf_gen = buffer_cache
                                .as_deref()
                                .map_or(cur_buf_gen, BufferCache::generation);
                            entry.last_buf_fdg = cur_buf_fdg;
                            entry.last_buf_seq = cur_seq;
                            if let Some(t0) = t_arr {
                                let ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
                                if patched_via_delta {
                                    CTEX_TEX_ARR_DELTA.fetch_add(1, AtomicOrdering::Relaxed);
                                    CTEX_TEX_ARR_DELTA_NS.fetch_add(ns, AtomicOrdering::Relaxed);
                                } else {
                                    CTEX_TEX_ARR_FULL.fetch_add(1, AtomicOrdering::Relaxed);
                                    CTEX_TEX_ARR_FULL_NS.fetch_add(ns, AtomicOrdering::Relaxed);
                                }
                            }
                        } else {
                            let target_dirty_gen = if is_direct {
                                cur_db_dirty_gen
                            } else {
                                cur_dirty_gen
                            };
                            if entry.last_dirty_gen != target_dirty_gen {
                                if is_direct {
                                    for (_, tex, _) in &entry.textures {
                                        tex.synchronize_memory();
                                    }
                                } else {
                                    for (_, tex, _, _) in entry.indirect_slots.iter().flatten() {
                                        tex.synchronize_memory();
                                    }
                                }
                                entry.last_dirty_gen = target_dirty_gen;
                            }
                            if !entry.buffer_textures.is_empty()
                                && (entry.last_buf_gen != cur_buf_gen
                                    || entry.last_buf_fdg != cur_buf_fdg
                                    || entry.last_buf_seq != cur_seq)
                            {
                                for (slot_idx, tex) in &entry.buffer_textures {
                                    let range = tex.range();
                                    if let Some(bc) = buffer_cache.as_deref_mut() {
                                        let buf_stage = BufferStage::from_u8(stage as u8);
                                        bc.create_buffer_from_range(&range, buf_stage);
                                    }
                                    pending_tex_array_bufs.push((
                                        cache_key,
                                        stage,
                                        info.target,
                                        *slot_idx,
                                        range,
                                        Arc::clone(tex),
                                    ));
                                }
                                entry.last_buf_gen = buffer_cache
                                    .as_deref()
                                    .map_or(cur_buf_gen, BufferCache::generation);
                                entry.last_buf_fdg = cur_buf_fdg;
                                entry.last_buf_seq = cur_seq;
                            }
                            if let Some(t0) = t_arr {
                                CTEX_TEX_ARR_HIT.fetch_add(1, AtomicOrdering::Relaxed);
                                CTEX_TEX_ARR_HIT_NS.fetch_add(
                                    u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                                    AtomicOrdering::Relaxed,
                                );
                            }
                        }

                        // Direct-from-pool arrays are exempt from eviction.
                        if !is_direct && entry.last_touch_frame != cur_frame {
                            entry.last_touch_frame = cur_frame;
                            for (_, tex, _, _) in entry.indirect_slots.iter().flatten() {
                                tex.touch_used_frame(cur_frame);
                            }
                        }

                        pending_tex_array_commits.push((cache_key, stage, info.set, info.binding));
                        bound += 1;
                        continue;
                    }

                    if info.is_sampler_only {
                        push_render_scale(
                            &mut support_buffer_updater,
                            &mut scale_slot,
                            &mut fragment_scale_count,
                            stage,
                            1.0,
                            info.flags,
                        );
                        continue;
                    }
                    let Some(pool) = texture_pool.as_deref_mut() else {
                        push_render_scale(
                            &mut support_buffer_updater,
                            &mut scale_slot,
                            &mut fragment_scale_count,
                            stage,
                            1.0,
                            info.flags,
                        );
                        continue;
                    };
                    let blacklist_scale = info.flags.intersects(
                        TextureUsageFlags::RES_SCALE_UNSUPPORTED | TextureUsageFlags::IMAGE_STORE,
                    );
                    let t_single = diag.then(std::time::Instant::now);
                    let packed = self.resolve_packed_id(stage_index, info, &read_cbuf_word);

                    // Fast path: reuse resolved single texture/buffer/empty binding indexed
                    // by `info.binding` so unchanged slots survive shader switches without
                    // calling `pool.get()` or `pipeline.set_texture_and_sampler()`.
                    let cache_slot = usize::try_from(info.binding).ok().filter(|&b| b < 256);
                    if let Some(slot) = cache_slot {
                        if cached_singles[stage_index].len() <= slot {
                            cached_singles[stage_index].resize_with(slot + 1, || None);
                        }
                    }
                    let mut single_hit = false;
                    if let Some(cached_slot) = if dump_active {
                        None
                    } else {
                        cache_slot.and_then(|slot| cached_singles[stage_index][slot].as_mut())
                    } {
                        match cached_slot {
                            CachedSingleTextureSlot::Image(cached) => {
                                if cached.target == info.target
                                    && cached.packed == packed
                                    && cached.tex_pool_addr == texture_pool_address
                                    && cached.samp_pool_addr == sampler_pool_address
                                    && cached.samp_pool_seq == self.sampler_pool_sequence
                                    && cached.sampler_index == self.sampler_index
                                    && (cached.tex_pool_seq == self.texture_pool_sequence
                                        || pool.is_slot_unchanged_synced(
                                            unpack_texture_id(packed),
                                            &cached.texture,
                                            texture_cache,
                                        ))
                                {
                                    cached.tex_pool_seq = self.texture_pool_sequence;
                                    if blacklist_scale
                                        && cached.texture.scale_mode()
                                            != super::TextureScaleMode::Blacklisted
                                    {
                                        cached.texture.blacklist_scale();
                                    }
                                    let still_valid = if cached.inv_gen == cur_inv_gen
                                        && (!blacklist_scale
                                            || (cached.scale_factor - 1.0).abs() <= f32::EPSILON)
                                    {
                                        true
                                    } else if !cached.texture.is_disposed()
                                        && cached.texture.invalidated_sequence() == cached.inv_seq
                                        && (!blacklist_scale
                                            || (cached.scale_factor - 1.0).abs() <= f32::EPSILON)
                                    {
                                        cached.inv_gen = cur_inv_gen;
                                        true
                                    } else {
                                        false
                                    };
                                    if still_valid {
                                        if cached.dirty_gen != cur_dirty_gen
                                            || cached.texture.has_deferred_copies()
                                        {
                                            cached.texture.synchronize_memory();
                                            cached.dirty_gen = cur_dirty_gen;
                                        }
                                        if cached.spec_ptr != spec_ptr
                                            || cached.binding_index != index
                                        {
                                            let descriptor = pool
                                                .get_cached_descriptor(unpack_texture_id(packed));
                                            cached.spec_matches = spec_state.matches_texture(
                                                stage_index,
                                                index,
                                                &descriptor,
                                            );
                                            cached.spec_ptr = spec_ptr;
                                            cached.binding_index = index;
                                        }
                                        if cached.touch_frame != cur_frame {
                                            cached.touch_frame = cur_frame;
                                            cached.texture.touch_used_frame(cur_frame);
                                        }
                                        spec_state_matches &= cached.spec_matches;
                                        push_render_scale(
                                            &mut support_buffer_updater,
                                            &mut scale_slot,
                                            &mut fragment_scale_count,
                                            stage,
                                            cached.scale_factor,
                                            info.flags,
                                        );
                                        if cached.bound {
                                            bound += 1;
                                        }
                                        single_hit = true;
                                    }
                                }
                            }
                            CachedSingleTextureSlot::Empty(cached) => {
                                if cached.packed == packed
                                    && cached.tex_pool_addr == texture_pool_address
                                    && (cached.tex_pool_seq == self.texture_pool_sequence
                                        || pool.is_slot_empty_unchanged_synced(
                                            unpack_texture_id(packed),
                                            texture_cache,
                                        ))
                                {
                                    cached.tex_pool_seq = self.texture_pool_sequence;
                                    push_render_scale(
                                        &mut support_buffer_updater,
                                        &mut scale_slot,
                                        &mut fragment_scale_count,
                                        stage,
                                        1.0,
                                        info.flags,
                                    );
                                    single_hit = true;
                                }
                            }
                            CachedSingleTextureSlot::Buffer(cached) => {
                                if cached.target == info.target
                                    && cached.packed == packed
                                    && cached.tex_pool_addr == texture_pool_address
                                    && (cached.tex_pool_seq == self.texture_pool_sequence
                                        || pool.is_slot_unchanged_synced(
                                            unpack_texture_id(packed),
                                            &cached.texture,
                                            texture_cache,
                                        ))
                                {
                                    cached.tex_pool_seq = self.texture_pool_sequence;
                                    let still_valid = if cached.inv_gen == cur_inv_gen {
                                        true
                                    } else if !cached.texture.is_disposed()
                                        && cached.texture.invalidated_sequence() == cached.inv_seq
                                    {
                                        cached.inv_gen = cur_inv_gen;
                                        true
                                    } else {
                                        false
                                    };
                                    if still_valid {
                                        if cached.dirty_gen != cur_dirty_gen
                                            || cached.texture.has_deferred_copies()
                                        {
                                            cached.texture.synchronize_memory();
                                            cached.dirty_gen = cur_dirty_gen;
                                        }
                                        if cached.spec_ptr != spec_ptr
                                            || cached.binding_index != index
                                        {
                                            let descriptor = pool
                                                .get_cached_descriptor(unpack_texture_id(packed));
                                            cached.spec_matches = spec_state.matches_texture(
                                                stage_index,
                                                index,
                                                &descriptor,
                                            );
                                            cached.spec_ptr = spec_ptr;
                                            cached.binding_index = index;
                                        }
                                        spec_state_matches &= cached.spec_matches;
                                        push_render_scale(
                                            &mut support_buffer_updater,
                                            &mut scale_slot,
                                            &mut fragment_scale_count,
                                            stage,
                                            cached.scale_factor,
                                            info.flags,
                                        );
                                        let buf_dirty = !cached.bound
                                            || cached.bound_range.is_none()
                                            || cached.last_buf_gen != cur_buf_gen
                                            || cached.last_buf_fdg != cur_buf_fdg
                                            || cached.last_buf_seq != cur_seq;
                                        if buf_dirty {
                                            let range = cached.texture.range();
                                            if let Some(bc) = buffer_cache.as_deref_mut() {
                                                let buf_stage = BufferStage::from_u8(stage as u8);
                                                bc.create_buffer_from_range(&range, buf_stage);
                                            }
                                            pending_single_buf_tex.push(PendingSingleBufTex {
                                                stage_index,
                                                stage,
                                                binding: info.binding,
                                                cache_slot,
                                                target: info.target,
                                                is_image: false,
                                                is_store: false,
                                                range,
                                                texture: Arc::clone(&cached.texture),
                                            });
                                        } else {
                                            bound += 1;
                                        }
                                        single_hit = true;
                                    }
                                }
                            }
                        }
                    }
                    if single_hit {
                        if let Some(t0) = t_single {
                            CTEX_TEX_SINGLE_HIT.fetch_add(1, AtomicOrdering::Relaxed);
                            CTEX_TEX_SINGLE_NS.fetch_add(
                                u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                                AtomicOrdering::Relaxed,
                            );
                        }
                        continue;
                    }
                    if diag {
                        CTEX_TEX_SINGLE_MISS.fetch_add(1, AtomicOrdering::Relaxed);
                    }

                    let texture_id = unpack_texture_id(packed);
                    let sampler_id = if self.sampler_index == SamplerIndex::ViaHeaderIndex {
                        texture_id
                    } else {
                        unpack_sampler_id(packed)
                    };

                    let t_pool = diag.then(std::time::Instant::now);
                    let Some(texture) = pool.get_synced(texture_id, memory_manager, texture_cache)
                    else {
                        if crate::frame_dump::is_active()
                            && std::env::var_os("RYUJINX_SKY_DIAG").is_some()
                        {
                            let pass = crate::frame_dump::current_pass();
                            if (74..=90).contains(&pass) || pass >= 115 {
                                let d = pool.get_descriptor(texture_id);
                                eprintln!(
                                    "[tex-miss] pass={pass} stage={stage:?} bind={} tid={texture_id} va={:#x} fmt={:#x} srgb={} {}x{}x{} tgt={:?} w0={:#x} w2={:#x} w3={:#x} w4={:#x} w5={:#x}",
                                    info.binding,
                                    d.unpack_address(),
                                    d.unpack_format(),
                                    d.unpack_srgb(),
                                    d.unpack_width(),
                                    d.unpack_height(),
                                    d.unpack_depth(),
                                    d.unpack_texture_target(),
                                    d.word0,
                                    d.word2,
                                    d.word3,
                                    d.word4,
                                    d.word5,
                                );
                            }
                        }
                        if let Some(slot) = cache_slot {
                            cached_singles[stage_index][slot] =
                                Some(CachedSingleTextureSlot::Empty(CachedEmptySingleSlot {
                                    packed,
                                    tex_pool_addr: texture_pool_address,
                                    tex_pool_seq: self.texture_pool_sequence,
                                }));
                            clear_other_graphics_single_slot(
                                &mut cached_singles,
                                stage_index,
                                slot,
                            );
                        }
                        bound_tex_arrays.replace_slot(stage, info.binding);
                        pipeline.unbind_texture(stage, info.binding);
                        push_render_scale(
                            &mut support_buffer_updater,
                            &mut scale_slot,
                            &mut fragment_scale_count,
                            stage,
                            1.0,
                            info.flags,
                        );
                        if let Some(t0) = t_single {
                            CTEX_TEX_SINGLE_NS.fetch_add(
                                u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                                AtomicOrdering::Relaxed,
                            );
                        }
                        continue;
                    };
                    if blacklist_scale {
                        texture.blacklist_scale();
                    }
                    if let Some(t0) = t_pool {
                        CTEX_TEX_SINGLE_POOL_NS.fetch_add(
                            u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                            AtomicOrdering::Relaxed,
                        );
                    }
                    let t_sync = diag.then(std::time::Instant::now);
                    texture.synchronize_memory();
                    if let Some(t0) = t_sync {
                        CTEX_TEX_SINGLE_SYNC_NS.fetch_add(
                            u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                            AtomicOrdering::Relaxed,
                        );
                    }

                    let descriptor = pool.get_cached_descriptor(texture_id);
                    static GSV_TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                    if descriptor.unpack_address() >= 0xc0_0000_0000
                        && *GSV_TRACE
                            .get_or_init(|| std::env::var_os("RYUJINX_GSV_TRACE").is_some())
                    {
                        static GSV_TEX_CNT: std::sync::atomic::AtomicU32 =
                            std::sync::atomic::AtomicU32::new(0);
                        let n = GSV_TEX_CNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if n < 16 || n % 120 == 0 {
                            let ti = texture.info();
                            eprintln!(
                                "[gsv-tic] #{n} stage={stage:?} bind={} tid={texture_id} va={:#x} phys={:#x} {}x{}x{} fmt={:?} linear={} stride={} gob_y={} gob_z={} tile_x={} amp={} raw_w=[{:#x},{:#x},{:#x},{:#x},{:#x},{:#x},{:#x},{:#x}]",
                                info.binding,
                                ti.gpu_address,
                                texture.range().base_address(),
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
                    let this_spec_matches =
                        spec_state.matches_texture(stage_index, index, &descriptor);
                    spec_state_matches &= this_spec_matches;

                    // Sampled before binding: a change in between then shows up
                    // as a mismatch on the next commit instead of being missed.
                    let (scale_factor, inv_seq) = texture.binding_state();
                    push_render_scale(
                        &mut support_buffer_updater,
                        &mut scale_slot,
                        &mut fragment_scale_count,
                        stage,
                        scale_factor,
                        info.flags,
                    );

                    if texture.is_buffer_texture() {
                        if let Some(slot) = cache_slot {
                            cached_singles[stage_index][slot] =
                                Some(CachedSingleTextureSlot::Buffer(CachedSingleBufferSlot {
                                    target: info.target,
                                    format: info.format_info.format,
                                    format_bpp: info.format_info.bytes_per_pixel,
                                    packed,
                                    inv_seq,
                                    inv_gen: cur_inv_gen,
                                    dirty_gen: cur_dirty_gen,
                                    texture: Arc::clone(&texture),
                                    tex_pool_addr: texture_pool_address,
                                    tex_pool_seq: self.texture_pool_sequence,
                                    spec_ptr,
                                    binding_index: index,
                                    spec_matches: this_spec_matches,
                                    scale_factor,
                                    bound_range: None,
                                    last_buf_gen: u64::MAX,
                                    last_buf_fdg: u64::MAX,
                                    last_buf_seq: i32::MIN,
                                    bound: false,
                                }));
                            clear_other_graphics_single_slot(
                                &mut cached_singles,
                                stage_index,
                                slot,
                            );
                        }
                        let range = texture.range();
                        if let Some(bc) = buffer_cache.as_deref_mut() {
                            let buf_stage = BufferStage::from_u8(stage as u8);
                            bc.create_buffer_from_range(&range, buf_stage);
                        }
                        pending_single_buf_tex.push(PendingSingleBufTex {
                            stage_index,
                            stage,
                            binding: info.binding,
                            cache_slot,
                            target: info.target,
                            is_image: false,
                            is_store: false,
                            range,
                            texture: Arc::clone(&texture),
                        });
                        if let Some(t0) = t_single {
                            CTEX_TEX_SINGLE_NS.fetch_add(
                                u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                                AtomicOrdering::Relaxed,
                            );
                        }
                        continue;
                    }

                    // Sampler is optional (matches C# `TextureBindingsManager`:
                    // `texelFetch`/`TLD` and buffer textures may have no valid
                    // sampler entry; the backend binds a default/dummy sampler).
                    let t_samp = diag.then(std::time::Instant::now);
                    let sampler_opt = sampler_pool
                        .as_deref_mut()
                        .and_then(|sp| sp.get_synced(sampler_id));
                    let allow_srgb = sampler_opt.is_none_or(Sampler::is_srgb);
                    let host_sampler = sampler_opt.map(|s| s.get_host_sampler(false));
                    if let Some(t0) = t_samp {
                        CTEX_TEX_SINGLE_SAMP_NS.fetch_add(
                            u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                            AtomicOrdering::Relaxed,
                        );
                    }

                    // Maxwell samplers can disable sRGB decoding on an sRGB TIC via
                    // Word0 bit 13 (`!sampler.is_srgb()`). Match C# `TexturePool.GetForBinding`
                    // by binding a non-sRGB format view when sRGB decoding is cleared.
                    let format_override = if !allow_srgb && descriptor.unpack_srgb() {
                        format_table::try_get_texture_format(descriptor.unpack_format(), false)
                            .map(|fi| fi.format)
                    } else {
                        None
                    };

                    if crate::frame_dump::is_active()
                        && (info.target == Target::Cubemap
                            || texture.info().target == Target::Cubemap
                            || (std::env::var_os("RYUJINX_SKY_DIAG").is_some()
                                && ((79..=86).contains(&crate::frame_dump::current_pass())
                                    || crate::frame_dump::current_pass() >= 115)))
                    {
                        let pass = crate::frame_dump::current_pass();
                        let ti = texture.info();
                        let va = ti.gpu_address;
                        let sample_str = if info.target == Target::Cubemap
                            || texture.info().target == Target::Cubemap
                            || (80..=85).contains(&pass)
                            || pass >= 115
                        {
                            let host_s = texture.with_host_texture(|h| {
                                if let Some(h) = h {
                                    let d = h.get_data();
                                    let non_zero = d.iter().filter(|&&b| b != 0).count();
                                    format!("host_bytes={} host_nz={non_zero}", d.len())
                                } else {
                                    "no-host".to_string()
                                }
                            });
                            if pass >= 115 {
                                let r = texture.range();
                                let sz = (r.total_size() as usize).min(4 * 1024 * 1024);
                                let gbuf = if sz > 0 {
                                    physical_memory.get_span_multi(&r.slice(0, sz as u64), false)
                                } else {
                                    Vec::new()
                                };
                                let gnz = gbuf.iter().filter(|&&b| b != 0).count();
                                format!(
                                    "{host_s} guest_bytes={sz} guest_nz={gnz} dirty={}",
                                    texture.check_modified(false)
                                )
                            } else {
                                host_s
                            }
                        } else {
                            String::new()
                        };
                        eprintln!(
                            "[tex-cube] pass={pass} stage={stage:?} bind={} tid={texture_id} req={:?} act={:?} {}x{}x{} mips={} fmt={:?} va={va:#x} {sample_str}",
                            info.binding,
                            info.target,
                            ti.target,
                            ti.width,
                            ti.height,
                            ti.depth_or_layers,
                            ti.levels,
                            ti.format_info.format
                        );
                    }

                    // Games that rebuild descriptors in a ring give the same
                    // texture and sampler a new handle on every draw. The host
                    // slot already holds that pair, so only refresh the cache.
                    // (Format-override views can be replaced behind the slot's
                    // back and are always rebound.)
                    let already_bound = !dump_active
                        && format_override.is_none()
                        && cache_slot
                            .and_then(|slot| cached_singles[stage_index][slot].as_ref())
                            .is_some_and(|prev| match prev {
                                CachedSingleTextureSlot::Image(c) => {
                                    c.bound
                                        && !c.format_overridden
                                        && Arc::ptr_eq(&c.texture, &texture)
                                        && c.inv_seq == inv_seq
                                        && c.target == info.target
                                        && c.sampler_id == sampler_id
                                        && c.samp_pool_addr == sampler_pool_address
                                        && c.samp_pool_seq == self.sampler_pool_sequence
                                }
                                _ => false,
                            });

                    let t_bind = diag.then(std::time::Instant::now);
                    if !already_bound {
                        bound_tex_arrays.replace_slot(stage, info.binding);
                    }
                    let did_bind = already_bound
                        || texture.with_target_and_format_host_texture(
                            info.target,
                            format_override,
                            |host| {
                                if let Some(host) = host {
                                    pipeline.set_texture_and_sampler(
                                        stage,
                                        info.binding,
                                        host,
                                        host_sampler,
                                    );
                                    true
                                } else {
                                    pipeline.unbind_texture(stage, info.binding);
                                    false
                                }
                            },
                        );
                    if let Some(t0) = t_bind {
                        CTEX_TEX_SINGLE_BIND_NS.fetch_add(
                            u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                            AtomicOrdering::Relaxed,
                        );
                    }
                    if let Some(slot) = cache_slot {
                        cached_singles[stage_index][slot] =
                            Some(CachedSingleTextureSlot::Image(CachedSingleTexture {
                                target: info.target,
                                packed,
                                inv_seq,
                                inv_gen: cur_inv_gen,
                                dirty_gen: cur_dirty_gen,
                                texture,
                                tex_pool_addr: texture_pool_address,
                                tex_pool_seq: self.texture_pool_sequence,
                                samp_pool_addr: sampler_pool_address,
                                samp_pool_seq: self.sampler_pool_sequence,
                                sampler_index: self.sampler_index,
                                sampler_id,
                                format_overridden: format_override.is_some(),
                                spec_ptr,
                                binding_index: index,
                                spec_matches: this_spec_matches,
                                scale_factor,
                                touch_frame: cur_frame,
                                bound: did_bind,
                            }));
                        clear_other_graphics_single_slot(&mut cached_singles, stage_index, slot);
                    }
                    if did_bind {
                        bound += 1;
                    }
                    if let Some(t0) = t_single {
                        CTEX_TEX_SINGLE_NS.fetch_add(
                            u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                            AtomicOrdering::Relaxed,
                        );
                    }
                }
            }

            // --- Storage image bindings (C# CommitImageBindings) ---
            if !img_bindings.is_empty() {
                let Some(pool) = texture_pool.as_deref_mut() else {
                    tracing::error!(
                        target: "gpu",
                        "Shader stage \"{stage:?}\" uses images, but texture pool was not set."
                    );
                    continue;
                };
                for (index, info) in img_bindings.iter().enumerate() {
                    if info.array_length > 1 {
                        let t_iarr = diag.then(std::time::Instant::now);
                        let (_, _, handle_type) = texture_handle::unpack_offsets(info.handle);
                        let is_direct = handle_type == TextureHandleType::Direct;
                        let is_buffer = info.target == Target::TextureBuffer;
                        let cache_key = ArrayCacheKey {
                            is_direct,
                            stage_index: if is_direct { 0 } else { stage_index },
                            set: if is_direct { 0 } else { info.set },
                            binding: if is_direct { 0 } else { info.binding },
                            handle: if is_direct { 0 } else { info.handle },
                            cbuf_slot: if is_direct { 0 } else { info.cbuf_slot },
                            target: info.target,
                            array_length: info.array_length,
                            is_sampler_only: false,
                        };
                        let elem_count = if is_direct {
                            (self.texture_pool_maximum_id + 1)
                                .max(0)
                                .min(info.array_length)
                        } else {
                            info.array_length
                        };
                        scratch_handles.clear();
                        if !is_direct {
                            self.resolve_packed_ids_bulk(
                                stage_index,
                                info,
                                elem_count,
                                words_per_handle,
                                &read_cbuf_word,
                                &mut scratch_handles,
                                &mut scratch_sampler_handles,
                            );
                        }
                        let entry = cached_img_arrays.entry(cache_key).or_insert_with(|| {
                            CachedArrayEntry {
                                texture_pool_address: None,
                                sampler_pool_address: None,
                                texture_pool_seq: i32::MIN,
                                sampler_pool_seq: i32::MIN,
                                elem_count: -1,
                                handles: Vec::new(),
                                textures: Vec::new(),
                                indirect_slots: Vec::new(),
                                buffer_textures: Vec::new(),
                                slot_stamps: Vec::new(),
                                bound_buf_ranges: HashMap::new(),
                                last_inv_gen: 0,
                                last_dirty_gen: 0,
                                last_buf_gen: u64::MAX,
                                last_buf_fdg: u64::MAX,
                                last_buf_seq: i32::MIN,
                                last_store_seq: i32::MIN,
                                last_touch_frame: u64::MAX,
                                content_gen: 0,
                                array: renderer.create_image_array(info.array_length, is_buffer),
                            }
                        });
                        let pools_changed = entry.texture_pool_address != texture_pool_address
                            || entry.texture_pool_seq != self.texture_pool_sequence
                            || entry.elem_count != elem_count;
                        let handles_changed = !is_direct && entry.handles != scratch_handles;
                        let textures_valid = if entry.last_inv_gen == cur_inv_gen {
                            true
                        } else {
                            let ok = entry.textures.iter().all(|(_, tex, seq)| {
                                !tex.is_disposed() && tex.invalidated_sequence() == *seq
                            });
                            if ok {
                                entry.last_inv_gen = cur_inv_gen;
                            }
                            ok
                        };
                        let is_store = info.flags.contains(TextureUsageFlags::IMAGE_STORE);

                        if pools_changed || handles_changed || !textures_valid {
                            array_content_gen += 1;
                            entry.content_gen = array_content_gen;
                            let can_delta = is_direct
                                && textures_valid
                                && entry.texture_pool_address == texture_pool_address
                                && entry.elem_count == elem_count
                                && entry.texture_pool_seq != i32::MIN;
                            let mut patched_via_delta = false;
                            if can_delta {
                                let _ = pool.scan_populated_direct_ref(
                                    elem_count,
                                    memory_manager,
                                    texture_cache,
                                );
                                self.texture_pool_sequence = pool.modified_sequence_number();
                                if let Some(deltas) =
                                    pool.direct_delta_since(entry.texture_pool_seq)
                                {
                                    let prev_seq = entry.texture_pool_seq;
                                    for &(d_seq, slot_idx, ref new_tex) in deltas {
                                        if d_seq <= prev_seq || slot_idx >= elem_count {
                                            continue;
                                        }
                                        let accept = new_tex.as_ref().filter(|t| {
                                            direct_storage_image_compatible(t, info.target)
                                        });
                                        if let Some(texture) = accept {
                                            texture.synchronize_memory();
                                            if is_store {
                                                texture.signal_modified_bindless();
                                            }
                                            let inv_seq = texture.invalidated_sequence();
                                            let ptr = Arc::as_ptr(texture) as usize;
                                            let stamp = (slot_idx, ptr, inv_seq);
                                            let unchanged = match entry
                                                .slot_stamps
                                                .binary_search_by_key(&slot_idx, |s| s.0)
                                            {
                                                Ok(pos) => {
                                                    let same = entry.slot_stamps[pos] == stamp;
                                                    entry.slot_stamps[pos] = stamp;
                                                    same
                                                }
                                                Err(pos) => {
                                                    entry.slot_stamps.insert(pos, stamp);
                                                    false
                                                }
                                            };
                                            match entry
                                                .textures
                                                .binary_search_by_key(&slot_idx, |t| t.0)
                                            {
                                                Ok(pos) => {
                                                    entry.textures[pos] =
                                                        (slot_idx, Arc::clone(texture), inv_seq);
                                                }
                                                Err(pos) => {
                                                    entry.textures.insert(
                                                        pos,
                                                        (slot_idx, Arc::clone(texture), inv_seq),
                                                    );
                                                }
                                            }
                                            if texture.info().target == Target::TextureBuffer {
                                                if !unchanged {
                                                    entry.bound_buf_ranges.remove(&slot_idx);
                                                }
                                                match entry
                                                    .buffer_textures
                                                    .binary_search_by_key(&slot_idx, |t| t.0)
                                                {
                                                    Ok(pos) => {
                                                        entry.buffer_textures[pos] =
                                                            (slot_idx, Arc::clone(texture));
                                                    }
                                                    Err(pos) => {
                                                        entry.buffer_textures.insert(
                                                            pos,
                                                            (slot_idx, Arc::clone(texture)),
                                                        );
                                                    }
                                                }
                                                let range = texture.range();
                                                if let Some(bc) = buffer_cache.as_deref_mut() {
                                                    let buf_stage =
                                                        BufferStage::from_u8(stage as u8);
                                                    bc.create_buffer_from_range(&range, buf_stage);
                                                }
                                                pending_img_array_bufs.push((
                                                    cache_key,
                                                    stage,
                                                    info.target,
                                                    is_store,
                                                    slot_idx,
                                                    range,
                                                    Arc::clone(texture),
                                                ));
                                            } else {
                                                if let Ok(bpos) = entry
                                                    .buffer_textures
                                                    .binary_search_by_key(&slot_idx, |t| t.0)
                                                {
                                                    entry.buffer_textures.remove(bpos);
                                                    entry.bound_buf_ranges.remove(&slot_idx);
                                                }
                                                if !unchanged {
                                                    let fmt_override =
                                                        (info.format_info.bytes_per_pixel != 0
                                                            && info.format_info.bytes_per_pixel
                                                                == texture
                                                                    .info()
                                                                    .format_info
                                                                    .bytes_per_pixel)
                                                            .then_some(info.format_info.format);
                                                    texture.with_target_and_format_host_texture(
                                                        info.target,
                                                        fmt_override,
                                                        |host| {
                                                            if let Some(host) = host {
                                                                entry
                                                                    .array
                                                                    .set_images(slot_idx, &[host]);
                                                            }
                                                        },
                                                    );
                                                }
                                            }
                                        } else {
                                            if let Ok(pos) = entry
                                                .slot_stamps
                                                .binary_search_by_key(&slot_idx, |s| s.0)
                                            {
                                                entry.slot_stamps.remove(pos);
                                            }
                                            if let Ok(pos) = entry
                                                .textures
                                                .binary_search_by_key(&slot_idx, |t| t.0)
                                            {
                                                entry.textures.remove(pos);
                                            }
                                            if let Ok(pos) = entry
                                                .buffer_textures
                                                .binary_search_by_key(&slot_idx, |t| t.0)
                                            {
                                                entry.buffer_textures.remove(pos);
                                                entry.bound_buf_ranges.remove(&slot_idx);
                                            }
                                        }
                                    }
                                    let dirty_changed = entry.last_dirty_gen != cur_db_dirty_gen;
                                    let signal_store = is_store && entry.last_store_seq != cur_seq;
                                    if dirty_changed || signal_store {
                                        for (_, tex, _) in &entry.textures {
                                            if dirty_changed {
                                                tex.synchronize_memory();
                                            }
                                            if signal_store {
                                                tex.signal_modified_bindless();
                                            }
                                        }
                                    }
                                    patched_via_delta = true;
                                }
                            }
                            if !patched_via_delta {
                                entry.textures.clear();
                                entry.buffer_textures.clear();
                                let mut synced_textures: HashSet<i32> = HashSet::new();
                                let need_sync_unchanged = entry.last_dirty_gen != cur_db_dirty_gen;
                                let need_store_unchanged =
                                    is_store && entry.last_store_seq != cur_seq;
                                if is_direct {
                                    let populated = pool.scan_populated_direct_ref(
                                        elem_count,
                                        memory_manager,
                                        texture_cache,
                                    );
                                    scratch_slot_stamps.clear();
                                    let old_stamps = &entry.slot_stamps;
                                    let mut old_i = 0usize;
                                    for (slot_idx, texture) in populated {
                                        let slot_idx = *slot_idx;
                                        if slot_idx >= elem_count {
                                            break;
                                        }
                                        if !direct_storage_image_compatible(texture, info.target) {
                                            continue;
                                        }
                                        let inv_seq = texture.invalidated_sequence();
                                        let ptr = Arc::as_ptr(texture) as usize;
                                        while old_i < old_stamps.len()
                                            && old_stamps[old_i].0 < slot_idx
                                        {
                                            old_i += 1;
                                        }
                                        let unchanged = old_i < old_stamps.len()
                                            && old_stamps[old_i] == (slot_idx, ptr, inv_seq);
                                        if !unchanged || need_sync_unchanged {
                                            texture.synchronize_memory();
                                        }
                                        if is_store && (!unchanged || need_store_unchanged) {
                                            texture.signal_modified_bindless();
                                        }
                                        scratch_slot_stamps.push((slot_idx, ptr, inv_seq));
                                        entry.textures.push((
                                            slot_idx,
                                            Arc::clone(texture),
                                            inv_seq,
                                        ));
                                        if texture.info().target == Target::TextureBuffer {
                                            if !unchanged {
                                                entry.bound_buf_ranges.remove(&slot_idx);
                                            }
                                            entry
                                                .buffer_textures
                                                .push((slot_idx, Arc::clone(texture)));
                                            let range = texture.range();
                                            if let Some(bc) = buffer_cache.as_deref_mut() {
                                                let buf_stage = BufferStage::from_u8(stage as u8);
                                                bc.create_buffer_from_range(&range, buf_stage);
                                            }
                                            pending_img_array_bufs.push((
                                                cache_key,
                                                stage,
                                                info.target,
                                                is_store,
                                                slot_idx,
                                                range,
                                                Arc::clone(texture),
                                            ));
                                        } else if !unchanged {
                                            let fmt_override = (info.format_info.bytes_per_pixel
                                                != 0
                                                && info.format_info.bytes_per_pixel
                                                    == texture.info().format_info.bytes_per_pixel)
                                                .then_some(info.format_info.format);
                                            texture.with_target_and_format_host_texture(
                                                info.target,
                                                fmt_override,
                                                |host| {
                                                    if let Some(host) = host {
                                                        entry.array.set_images(slot_idx, &[host]);
                                                    }
                                                },
                                            );
                                        }
                                    }
                                    std::mem::swap(
                                        &mut entry.slot_stamps,
                                        &mut scratch_slot_stamps,
                                    );
                                    self.texture_pool_sequence = pool.modified_sequence_number();
                                } else {
                                    for slot_idx in 0..elem_count {
                                        let texture_id =
                                            unpack_texture_id(scratch_handles[slot_idx as usize]);
                                        let slot_unchanged = !pools_changed
                                            && textures_valid
                                            && entry.handles.get(slot_idx as usize).copied()
                                                == Some(scratch_handles[slot_idx as usize]);
                                        if let Some(texture) = pool.get_synced(
                                            texture_id,
                                            memory_manager,
                                            texture_cache,
                                        ) {
                                            if is_store
                                                || info.flags.contains(
                                                    TextureUsageFlags::RES_SCALE_UNSUPPORTED,
                                                )
                                            {
                                                texture.blacklist_scale();
                                            }
                                            if synced_textures.insert(texture_id) {
                                                texture.synchronize_memory();
                                                if is_store {
                                                    texture.signal_modified();
                                                }
                                            }
                                            let inv_seq = texture.invalidated_sequence();
                                            entry.textures.push((
                                                slot_idx,
                                                Arc::clone(&texture),
                                                inv_seq,
                                            ));
                                            if texture.info().target == Target::TextureBuffer {
                                                if !slot_unchanged {
                                                    entry.bound_buf_ranges.remove(&slot_idx);
                                                }
                                                entry
                                                    .buffer_textures
                                                    .push((slot_idx, Arc::clone(&texture)));
                                                let range = texture.range();
                                                if let Some(bc) = buffer_cache.as_deref_mut() {
                                                    let buf_stage =
                                                        BufferStage::from_u8(stage as u8);
                                                    bc.create_buffer_from_range(&range, buf_stage);
                                                }
                                                pending_img_array_bufs.push((
                                                    cache_key,
                                                    stage,
                                                    info.target,
                                                    is_store,
                                                    slot_idx,
                                                    range,
                                                    Arc::clone(&texture),
                                                ));
                                            } else if !slot_unchanged {
                                                let fmt_override =
                                                    (info.format_info.bytes_per_pixel != 0
                                                        && info.format_info.bytes_per_pixel
                                                            == texture
                                                                .info()
                                                                .format_info
                                                                .bytes_per_pixel)
                                                        .then_some(info.format_info.format);
                                                texture.with_target_and_format_host_texture(
                                                    info.target,
                                                    fmt_override,
                                                    |host| {
                                                        if let Some(host) = host {
                                                            entry
                                                                .array
                                                                .set_images(slot_idx, &[host]);
                                                        }
                                                    },
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                            entry.texture_pool_address = texture_pool_address;
                            entry.texture_pool_seq = self.texture_pool_sequence;
                            entry.elem_count = elem_count;
                            entry.handles.clear();
                            entry.handles.extend_from_slice(&scratch_handles);
                            entry.last_inv_gen = cur_inv_gen;
                            entry.last_dirty_gen = if is_direct {
                                cur_db_dirty_gen
                            } else {
                                cur_dirty_gen
                            };
                            entry.last_buf_gen = buffer_cache
                                .as_deref()
                                .map_or(cur_buf_gen, BufferCache::generation);
                            entry.last_buf_fdg = cur_buf_fdg;
                            entry.last_buf_seq = cur_seq;
                            if is_store {
                                entry.last_store_seq = cur_seq;
                            }
                            if let Some(t0) = t_iarr {
                                if patched_via_delta {
                                    CTEX_IMG_ARR_DELTA.fetch_add(1, AtomicOrdering::Relaxed);
                                } else {
                                    CTEX_IMG_ARR_FULL.fetch_add(1, AtomicOrdering::Relaxed);
                                }
                                CTEX_IMG_ARR_NS.fetch_add(
                                    u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                                    AtomicOrdering::Relaxed,
                                );
                            }
                        } else {
                            let target_dirty_gen = if is_direct {
                                cur_db_dirty_gen
                            } else {
                                cur_dirty_gen
                            };
                            let dirty_changed = entry.last_dirty_gen != target_dirty_gen;
                            let signal_store = is_store && entry.last_store_seq != cur_seq;
                            if dirty_changed || signal_store {
                                for (_, tex, _) in &entry.textures {
                                    if dirty_changed {
                                        tex.synchronize_memory();
                                    }
                                    if signal_store {
                                        if is_direct {
                                            tex.signal_modified_bindless();
                                        } else {
                                            tex.signal_modified();
                                        }
                                    }
                                }
                                if dirty_changed {
                                    entry.last_dirty_gen = target_dirty_gen;
                                }
                                if signal_store {
                                    entry.last_store_seq = cur_seq;
                                }
                            }
                            if !entry.buffer_textures.is_empty()
                                && (signal_store
                                    || entry.last_buf_gen != cur_buf_gen
                                    || entry.last_buf_fdg != cur_buf_fdg
                                    || entry.last_buf_seq != cur_seq)
                            {
                                for (slot_idx, tex) in &entry.buffer_textures {
                                    let range = tex.range();
                                    if let Some(bc) = buffer_cache.as_deref_mut() {
                                        let buf_stage = BufferStage::from_u8(stage as u8);
                                        bc.create_buffer_from_range(&range, buf_stage);
                                    }
                                    pending_img_array_bufs.push((
                                        cache_key,
                                        stage,
                                        info.target,
                                        is_store,
                                        *slot_idx,
                                        range,
                                        Arc::clone(tex),
                                    ));
                                }
                                entry.last_buf_gen = buffer_cache
                                    .as_deref()
                                    .map_or(cur_buf_gen, BufferCache::generation);
                                entry.last_buf_fdg = cur_buf_fdg;
                                entry.last_buf_seq = cur_seq;
                            }
                            if let Some(t0) = t_iarr {
                                CTEX_IMG_ARR_HIT.fetch_add(1, AtomicOrdering::Relaxed);
                                CTEX_IMG_ARR_NS.fetch_add(
                                    u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                                    AtomicOrdering::Relaxed,
                                );
                            }
                        }
                        if dump_active && is_store {
                            for (_, tex, _) in &entry.textures {
                                if !written_images.iter().any(|t| Arc::ptr_eq(t, tex)) {
                                    written_images.push(Arc::clone(tex));
                                }
                            }
                        }
                        if !is_direct && entry.last_touch_frame != cur_frame {
                            entry.last_touch_frame = cur_frame;
                            for (_, tex, _) in &entry.textures {
                                tex.touch_used_frame(cur_frame);
                            }
                        }
                        pending_img_array_commits.push((cache_key, stage, info.set, info.binding));
                        bound += 1;
                        continue;
                    }

                    let t_isingle = diag.then(std::time::Instant::now);
                    let packed = self.resolve_packed_id(stage_index, info, &read_cbuf_word);
                    let is_store = info.flags.contains(TextureUsageFlags::IMAGE_STORE);
                    let img_cache_slot = usize::try_from(info.binding).ok().filter(|&b| b < 256);
                    if let Some(slot) = img_cache_slot {
                        if cached_single_imgs[stage_index].len() <= slot {
                            cached_single_imgs[stage_index].resize_with(slot + 1, || None);
                        }
                    }
                    let mut img_single_hit = false;
                    if let Some(cached_slot) = if dump_active {
                        None
                    } else {
                        img_cache_slot
                            .and_then(|slot| cached_single_imgs[stage_index][slot].as_mut())
                    } {
                        match cached_slot {
                            CachedSingleImageSlot::Image(cached) => {
                                if cached.target == info.target
                                    && cached.format == info.format_info.format
                                    && cached.format_bpp == info.format_info.bytes_per_pixel
                                    && cached.packed == packed
                                    && cached.tex_pool_addr == texture_pool_address
                                    && (cached.tex_pool_seq == self.texture_pool_sequence
                                        || pool.is_slot_unchanged_synced(
                                            unpack_texture_id(packed),
                                            &cached.texture,
                                            texture_cache,
                                        ))
                                {
                                    let blacklist_scale = is_store
                                        || info
                                            .flags
                                            .contains(TextureUsageFlags::RES_SCALE_UNSUPPORTED);
                                    cached.tex_pool_seq = self.texture_pool_sequence;
                                    if blacklist_scale
                                        && cached.texture.scale_mode()
                                            != super::TextureScaleMode::Blacklisted
                                    {
                                        cached.texture.blacklist_scale();
                                    }
                                    let still_valid = if cached.inv_gen == cur_inv_gen
                                        && (!blacklist_scale
                                            || (cached.scale_factor - 1.0).abs() <= f32::EPSILON)
                                    {
                                        true
                                    } else if !cached.texture.is_disposed()
                                        && cached.texture.invalidated_sequence() == cached.inv_seq
                                        && (!blacklist_scale
                                            || (cached.scale_factor - 1.0).abs() <= f32::EPSILON)
                                    {
                                        cached.inv_gen = cur_inv_gen;
                                        true
                                    } else {
                                        false
                                    };
                                    if still_valid {
                                        if cached.dirty_gen != cur_dirty_gen
                                            || cached.texture.has_deferred_copies()
                                        {
                                            cached.texture.synchronize_memory();
                                            cached.dirty_gen = cur_dirty_gen;
                                        }
                                        if cached.spec_ptr != spec_ptr
                                            || cached.binding_index != index
                                        {
                                            let descriptor = pool
                                                .get_cached_descriptor(unpack_texture_id(packed));
                                            cached.spec_matches = spec_state.matches_image(
                                                stage_index,
                                                index,
                                                &descriptor,
                                            );
                                            cached.spec_ptr = spec_ptr;
                                            cached.binding_index = index;
                                        }
                                        if cached.touch_frame != cur_frame {
                                            cached.touch_frame = cur_frame;
                                            cached.texture.touch_used_frame(cur_frame);
                                        }
                                        spec_state_matches &= cached.spec_matches;
                                        if is_store {
                                            cached.texture.signal_modified();
                                            if stage_index == 0
                                                && !written_images
                                                    .iter()
                                                    .any(|t| Arc::ptr_eq(t, &cached.texture))
                                            {
                                                written_images.push(Arc::clone(&cached.texture));
                                            }
                                        } else if stage_index == 0
                                            && !read_images
                                                .iter()
                                                .any(|t| Arc::ptr_eq(t, &cached.texture))
                                        {
                                            read_images.push(Arc::clone(&cached.texture));
                                        }
                                        push_render_scale(
                                            &mut support_buffer_updater,
                                            &mut scale_slot,
                                            &mut fragment_scale_count,
                                            stage,
                                            cached.scale_factor,
                                            info.flags,
                                        );
                                        if cached.bound {
                                            bound += 1;
                                        }
                                        img_single_hit = true;
                                    }
                                }
                            }
                            CachedSingleImageSlot::Empty(cached) => {
                                if cached.packed == packed
                                    && cached.tex_pool_addr == texture_pool_address
                                    && (cached.tex_pool_seq == self.texture_pool_sequence
                                        || pool.is_slot_empty_unchanged_synced(
                                            unpack_texture_id(packed),
                                            texture_cache,
                                        ))
                                {
                                    cached.tex_pool_seq = self.texture_pool_sequence;
                                    push_render_scale(
                                        &mut support_buffer_updater,
                                        &mut scale_slot,
                                        &mut fragment_scale_count,
                                        stage,
                                        1.0,
                                        info.flags,
                                    );
                                    img_single_hit = true;
                                }
                            }
                            CachedSingleImageSlot::Buffer(cached) => {
                                if cached.target == info.target
                                    && cached.format == info.format_info.format
                                    && cached.format_bpp == info.format_info.bytes_per_pixel
                                    && cached.packed == packed
                                    && cached.tex_pool_addr == texture_pool_address
                                    && (cached.tex_pool_seq == self.texture_pool_sequence
                                        || pool.is_slot_unchanged_synced(
                                            unpack_texture_id(packed),
                                            &cached.texture,
                                            texture_cache,
                                        ))
                                {
                                    cached.tex_pool_seq = self.texture_pool_sequence;
                                    let still_valid = if cached.inv_gen == cur_inv_gen {
                                        true
                                    } else if !cached.texture.is_disposed()
                                        && cached.texture.invalidated_sequence() == cached.inv_seq
                                    {
                                        cached.inv_gen = cur_inv_gen;
                                        true
                                    } else {
                                        false
                                    };
                                    if still_valid {
                                        if cached.dirty_gen != cur_dirty_gen
                                            || cached.texture.has_deferred_copies()
                                        {
                                            cached.texture.synchronize_memory();
                                            cached.dirty_gen = cur_dirty_gen;
                                        }
                                        if cached.spec_ptr != spec_ptr
                                            || cached.binding_index != index
                                        {
                                            let descriptor = pool
                                                .get_cached_descriptor(unpack_texture_id(packed));
                                            cached.spec_matches = spec_state.matches_image(
                                                stage_index,
                                                index,
                                                &descriptor,
                                            );
                                            cached.spec_ptr = spec_ptr;
                                            cached.binding_index = index;
                                        }
                                        spec_state_matches &= cached.spec_matches;
                                        if is_store {
                                            cached.texture.signal_modified();
                                            if stage_index == 0
                                                && !written_images
                                                    .iter()
                                                    .any(|t| Arc::ptr_eq(t, &cached.texture))
                                            {
                                                written_images.push(Arc::clone(&cached.texture));
                                            }
                                        } else if stage_index == 0
                                            && !read_images
                                                .iter()
                                                .any(|t| Arc::ptr_eq(t, &cached.texture))
                                        {
                                            read_images.push(Arc::clone(&cached.texture));
                                        }
                                        push_render_scale(
                                            &mut support_buffer_updater,
                                            &mut scale_slot,
                                            &mut fragment_scale_count,
                                            stage,
                                            cached.scale_factor,
                                            info.flags,
                                        );
                                        let buf_dirty = is_store
                                            || !cached.bound
                                            || cached.bound_range.is_none()
                                            || cached.last_buf_gen != cur_buf_gen
                                            || cached.last_buf_fdg != cur_buf_fdg
                                            || cached.last_buf_seq != cur_seq;
                                        if buf_dirty {
                                            let range = cached.texture.range();
                                            if let Some(bc) = buffer_cache.as_deref_mut() {
                                                let buf_stage = BufferStage::from_u8(stage as u8);
                                                bc.create_buffer_from_range(&range, buf_stage);
                                            }
                                            pending_single_buf_tex.push(PendingSingleBufTex {
                                                stage_index,
                                                stage,
                                                binding: info.binding,
                                                cache_slot: img_cache_slot,
                                                target: info.target,
                                                is_image: true,
                                                is_store,
                                                range,
                                                texture: Arc::clone(&cached.texture),
                                            });
                                        } else {
                                            bound += 1;
                                        }
                                        img_single_hit = true;
                                    }
                                }
                            }
                        }
                    }
                    if img_single_hit {
                        if let Some(t0) = t_isingle {
                            CTEX_IMG_SINGLE_HIT.fetch_add(1, AtomicOrdering::Relaxed);
                            CTEX_IMG_SINGLE_NS.fetch_add(
                                u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                                AtomicOrdering::Relaxed,
                            );
                        }
                        continue;
                    }
                    if diag {
                        CTEX_IMG_SINGLE_MISS.fetch_add(1, AtomicOrdering::Relaxed);
                    }
                    let texture_id = unpack_texture_id(packed);

                    let Some(texture) = pool.get_synced(texture_id, memory_manager, texture_cache)
                    else {
                        if let Some(slot) = img_cache_slot {
                            cached_single_imgs[stage_index][slot] =
                                Some(CachedSingleImageSlot::Empty(CachedEmptySingleSlot {
                                    packed,
                                    tex_pool_addr: texture_pool_address,
                                    tex_pool_seq: self.texture_pool_sequence,
                                }));
                            clear_other_graphics_single_slot(
                                &mut cached_single_imgs,
                                stage_index,
                                slot,
                            );
                        }
                        push_render_scale(
                            &mut support_buffer_updater,
                            &mut scale_slot,
                            &mut fragment_scale_count,
                            stage,
                            1.0,
                            info.flags,
                        );
                        if let Some(t0) = t_isingle {
                            CTEX_IMG_SINGLE_NS.fetch_add(
                                u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                                AtomicOrdering::Relaxed,
                            );
                        }
                        continue;
                    };
                    if is_store
                        || info
                            .flags
                            .contains(TextureUsageFlags::RES_SCALE_UNSUPPORTED)
                    {
                        texture.blacklist_scale();
                    }
                    texture.synchronize_memory();

                    let descriptor = pool.get_cached_descriptor(texture_id);
                    static GSV_TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                    if descriptor.unpack_address() >= 0xc0_0000_0000
                        && *GSV_TRACE
                            .get_or_init(|| std::env::var_os("RYUJINX_GSV_TRACE").is_some())
                    {
                        static GSV_TEX_CNT: std::sync::atomic::AtomicU32 =
                            std::sync::atomic::AtomicU32::new(0);
                        let n = GSV_TEX_CNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if n < 16 || n % 120 == 0 {
                            let ti = texture.info();
                            eprintln!(
                                "[gsv-tic] #{n} stage={stage:?} bind={} tid={texture_id} va={:#x} phys={:#x} {}x{}x{} fmt={:?} linear={} stride={} gob_y={} gob_z={} tile_x={} amp={} raw_w=[{:#x},{:#x},{:#x},{:#x},{:#x},{:#x},{:#x},{:#x}]",
                                info.binding,
                                ti.gpu_address,
                                texture.range().base_address(),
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
                    let this_img_spec_matches =
                        spec_state.matches_image(stage_index, index, &descriptor);
                    spec_state_matches &= this_img_spec_matches;

                    if info.flags.contains(TextureUsageFlags::IMAGE_STORE) {
                        static SPARSE_IMG_DIAG: std::sync::OnceLock<bool> =
                            std::sync::OnceLock::new();
                        static SPARSE_IMG_CNT: std::sync::atomic::AtomicU32 =
                            std::sync::atomic::AtomicU32::new(0);
                        if *SPARSE_IMG_DIAG
                            .get_or_init(|| std::env::var_os("RYUJINX_SPARSE_DIAG").is_some())
                            && (texture.is_sparse_virtual()
                                || (0x81_b4c3_0000..0x86_b000_0000)
                                    .contains(&texture.info().gpu_address))
                        {
                            let n =
                                SPARSE_IMG_CNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if n < 30 {
                                let ti = texture.info();
                                eprintln!(
                                    "[sparse-img] #{n} stage={stage:?} tid={texture_id} sparse={} va={:#x} {}x{}x{} {:?} img_fmt={:?}",
                                    texture.is_sparse_virtual(),
                                    ti.gpu_address,
                                    ti.width,
                                    ti.height,
                                    ti.depth_or_layers,
                                    ti.format_info.format,
                                    info.format_info.format,
                                );
                            }
                        }
                        texture.signal_modified();
                        if (stage_index == 0 || dump_active)
                            && !written_images.iter().any(|t| Arc::ptr_eq(t, &texture))
                        {
                            written_images.push(Arc::clone(&texture));
                        }
                    } else if stage_index == 0
                        && !read_images.iter().any(|t| Arc::ptr_eq(t, &texture))
                    {
                        read_images.push(Arc::clone(&texture));
                    }

                    let (scale_factor, inv_seq) = texture.binding_state();
                    push_render_scale(
                        &mut support_buffer_updater,
                        &mut scale_slot,
                        &mut fragment_scale_count,
                        stage,
                        scale_factor,
                        info.flags,
                    );

                    if texture.is_buffer_texture() {
                        if let Some(slot) = img_cache_slot {
                            cached_single_imgs[stage_index][slot] =
                                Some(CachedSingleImageSlot::Buffer(CachedSingleBufferSlot {
                                    target: info.target,
                                    format: info.format_info.format,
                                    format_bpp: info.format_info.bytes_per_pixel,
                                    packed,
                                    inv_seq,
                                    inv_gen: cur_inv_gen,
                                    dirty_gen: cur_dirty_gen,
                                    texture: Arc::clone(&texture),
                                    tex_pool_addr: texture_pool_address,
                                    tex_pool_seq: self.texture_pool_sequence,
                                    spec_ptr,
                                    binding_index: index,
                                    spec_matches: this_img_spec_matches,
                                    scale_factor,
                                    bound_range: None,
                                    last_buf_gen: u64::MAX,
                                    last_buf_fdg: u64::MAX,
                                    last_buf_seq: i32::MIN,
                                    bound: false,
                                }));
                            clear_other_graphics_single_slot(
                                &mut cached_single_imgs,
                                stage_index,
                                slot,
                            );
                        }
                        let range = texture.range();
                        if let Some(bc) = buffer_cache.as_deref_mut() {
                            let buf_stage = BufferStage::from_u8(stage as u8);
                            bc.create_buffer_from_range(&range, buf_stage);
                        }
                        pending_single_buf_tex.push(PendingSingleBufTex {
                            stage_index,
                            stage,
                            binding: info.binding,
                            cache_slot: img_cache_slot,
                            target: info.target,
                            is_image: true,
                            is_store,
                            range,
                            texture: Arc::clone(&texture),
                        });
                        if let Some(t0) = t_isingle {
                            CTEX_IMG_SINGLE_NS.fetch_add(
                                u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                                AtomicOrdering::Relaxed,
                            );
                        }
                        continue;
                    }

                    let fmt_override = (info.format_info.bytes_per_pixel != 0
                        && info.format_info.bytes_per_pixel
                            == texture.info().format_info.bytes_per_pixel)
                        .then_some(info.format_info.format);
                    if crate::frame_dump::is_active()
                        && (info.target == Target::Cubemap
                            || texture.info().target == Target::Cubemap
                            || (std::env::var_os("RYUJINX_SKY_DIAG").is_some()
                                && ((79..=86).contains(&crate::frame_dump::current_pass())
                                    || crate::frame_dump::current_pass() >= 115)))
                    {
                        let pass = crate::frame_dump::current_pass();
                        let ti = texture.info();
                        let va = ti.gpu_address;
                        let sample_str = if info.target == Target::Cubemap
                            || texture.info().target == Target::Cubemap
                            || (80..=85).contains(&pass)
                            || pass >= 115
                        {
                            let host_s = texture.with_host_texture(|h| {
                                if let Some(h) = h {
                                    let d = h.get_data();
                                    let non_zero = d.iter().filter(|&&b| b != 0).count();
                                    format!("host_bytes={} host_nz={non_zero}", d.len())
                                } else {
                                    "no-host".to_string()
                                }
                            });
                            if pass >= 115 {
                                let r = texture.range();
                                let sz = (r.total_size() as usize).min(4 * 1024 * 1024);
                                let gbuf = if sz > 0 {
                                    physical_memory.get_span_multi(&r.slice(0, sz as u64), false)
                                } else {
                                    Vec::new()
                                };
                                let gnz = gbuf.iter().filter(|&&b| b != 0).count();
                                format!(
                                    "{host_s} guest_bytes={sz} guest_nz={gnz} dirty={}",
                                    texture.check_modified(false)
                                )
                            } else {
                                host_s
                            }
                        } else {
                            String::new()
                        };
                        eprintln!(
                            "[tex-cube] pass={pass} stage={stage:?} bind={} tid={texture_id} req={:?} act={:?} {}x{}x{} mips={} fmt={:?} va={va:#x} {sample_str}",
                            info.binding,
                            info.target,
                            ti.target,
                            ti.width,
                            ti.height,
                            ti.depth_or_layers,
                            ti.levels,
                            ti.format_info.format
                        );
                    }

                    bound_img_arrays.replace_slot(stage, info.binding);
                    let did_bind = texture.with_target_and_format_host_texture(
                        info.target,
                        fmt_override,
                        |host| {
                            if let Some(host) = host {
                                pipeline.set_image(stage, info.binding, host);
                                true
                            } else {
                                false
                            }
                        },
                    );
                    if let Some(slot) = img_cache_slot {
                        cached_single_imgs[stage_index][slot] =
                            Some(CachedSingleImageSlot::Image(CachedSingleImage {
                                target: info.target,
                                format: info.format_info.format,
                                format_bpp: info.format_info.bytes_per_pixel,
                                packed,
                                inv_seq,
                                inv_gen: cur_inv_gen,
                                dirty_gen: cur_dirty_gen,
                                texture,
                                tex_pool_addr: texture_pool_address,
                                tex_pool_seq: self.texture_pool_sequence,
                                spec_ptr,
                                binding_index: index,
                                spec_matches: this_img_spec_matches,
                                scale_factor,
                                touch_frame: cur_frame,
                                bound: did_bind,
                            }));
                        clear_other_graphics_single_slot(
                            &mut cached_single_imgs,
                            stage_index,
                            slot,
                        );
                    }
                    if did_bind {
                        bound += 1;
                    }
                    if let Some(t0) = t_isingle {
                        CTEX_IMG_SINGLE_NS.fetch_add(
                            u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                            AtomicOrdering::Relaxed,
                        );
                    }
                }
            }
        }

        let t_p2 = diag.then(std::time::Instant::now);
        // Phase 2: All `BufferCache::create_buffer_from_range` merges for this
        // commit have finished; now resolve live `BufferRange`s, update
        // `VkBufferView`s via `set_storage`, and bind all deferred buffer
        // textures and texture/image arrays.
        let final_buf_gen = buffer_cache
            .as_deref()
            .map_or(cur_buf_gen, BufferCache::generation);
        for item in pending_single_buf_tex {
            let PendingSingleBufTex {
                stage_index,
                stage,
                binding,
                cache_slot,
                target,
                is_image,
                is_store,
                range,
                texture,
            } = item;
            let prev_bound_range = if dump_active {
                None
            } else {
                cache_slot.and_then(|slot| {
                    if is_image {
                        match cached_single_imgs[stage_index]
                            .get(slot)
                            .and_then(Option::as_ref)
                        {
                            Some(CachedSingleImageSlot::Buffer(c)) if c.bound => c.bound_range,
                            _ => None,
                        }
                    } else {
                        match cached_singles[stage_index]
                            .get(slot)
                            .and_then(Option::as_ref)
                        {
                            Some(CachedSingleTextureSlot::Buffer(c)) if c.bound => c.bound_range,
                            _ => None,
                        }
                    }
                })
            };
            let mut new_key: Option<(ryujinx_graphics_gal::BufferHandle, i32, i32)> = None;
            let did_bind = texture.with_target_host_texture(target, |host| {
                if let Some(host) = host {
                    let mut range_changed = true;
                    if let Some(bc) = buffer_cache.as_deref_mut() {
                        let buf_stage = BufferStage::from_u8(stage as u8);
                        bc.synchronize_buffer_range_from_multi(&range);
                        let br = bc.get_buffer_range_from_multi(&range, buf_stage, is_store);
                        let key = (br.handle, br.offset, br.size);
                        new_key = Some(key);
                        if prev_bound_range == Some(key) {
                            range_changed = false;
                        } else {
                            host.set_storage(br);
                        }
                    }
                    if range_changed {
                        if is_image {
                            bound_img_arrays.replace_slot(stage, binding);
                            pipeline.set_image(stage, binding, host);
                        } else {
                            bound_tex_arrays.replace_slot(stage, binding);
                            pipeline.set_texture_and_sampler(stage, binding, host, None);
                        }
                    }
                    true
                } else {
                    if !is_image {
                        bound_tex_arrays.replace_slot(stage, binding);
                        pipeline.unbind_texture(stage, binding);
                    }
                    false
                }
            });
            if let Some(slot) = cache_slot {
                if is_image {
                    if let Some(Some(CachedSingleImageSlot::Buffer(c))) =
                        cached_single_imgs[stage_index].get_mut(slot)
                    {
                        c.bound_range = new_key;
                        c.last_buf_gen = final_buf_gen;
                        c.last_buf_fdg = cur_buf_fdg;
                        c.last_buf_seq = cur_seq;
                        c.bound = did_bind;
                    }
                } else if let Some(Some(CachedSingleTextureSlot::Buffer(c))) =
                    cached_singles[stage_index].get_mut(slot)
                {
                    c.bound_range = new_key;
                    c.last_buf_gen = final_buf_gen;
                    c.last_buf_fdg = cur_buf_fdg;
                    c.last_buf_seq = cur_seq;
                    c.bound = did_bind;
                }
            }
            if did_bind {
                bound += 1;
            }
        }

        for (cache_key, stage, target, slot_idx, range, texture) in pending_tex_array_bufs {
            if let Some(entry) = cached_tex_arrays.get_mut(&cache_key) {
                texture.with_target_host_texture(target, |host| {
                    if let Some(host) = host {
                        let mut range_changed = true;
                        if let Some(bc) = buffer_cache.as_deref_mut() {
                            let buf_stage = BufferStage::from_u8(stage as u8);
                            bc.synchronize_buffer_range_from_multi(&range);
                            let br = bc.get_buffer_range_from_multi(&range, buf_stage, false);
                            let key = (br.handle, br.offset, br.size);
                            if entry.bound_buf_ranges.get(&slot_idx) == Some(&key) {
                                range_changed = false;
                            } else {
                                host.set_storage(br);
                                entry.bound_buf_ranges.insert(slot_idx, key);
                            }
                        }
                        if range_changed {
                            array_content_gen += 1;
                            entry.content_gen = array_content_gen;
                            entry.array.set_textures(slot_idx, &[host]);
                        }
                    }
                });
            }
        }
        for (cache_key, stage, set, binding) in pending_tex_array_commits {
            if let Some(entry) = cached_tex_arrays.get(&cache_key) {
                let (extra_base, max_extra) = *extra_set_caps.get_or_insert_with(|| {
                    let caps = renderer.get_capabilities();
                    (caps.extra_set_base_index, caps.maximum_extra_sets)
                });
                let is_separate = max_extra != 0 && set >= extra_base;
                let is_new = bound_tex_arrays.bind(BoundArray {
                    place: array_place(stage, set, binding, cache_key.array_length, is_separate),
                    key: cache_key,
                    content_gen: entry.content_gen,
                });
                if !is_new && !dump_active {
                    continue;
                }
                if is_separate {
                    pipeline.set_texture_array_separate(stage, set, &entry.array);
                } else {
                    pipeline.set_texture_array(stage, binding, &entry.array);
                    clear_inline_array_single_slots(
                        &mut cached_singles,
                        stage == ShaderStage::Compute,
                        binding,
                        cache_key.array_length,
                    );
                }
            }
        }

        for (cache_key, stage, target, is_store, slot_idx, range, texture) in pending_img_array_bufs
        {
            if let Some(entry) = cached_img_arrays.get_mut(&cache_key) {
                texture.with_target_host_texture(target, |host| {
                    if let Some(host) = host {
                        let mut range_changed = true;
                        if let Some(bc) = buffer_cache.as_deref_mut() {
                            let buf_stage = BufferStage::from_u8(stage as u8);
                            bc.synchronize_buffer_range_from_multi(&range);
                            let br = bc.get_buffer_range_from_multi(&range, buf_stage, is_store);
                            let key = (br.handle, br.offset, br.size);
                            if entry.bound_buf_ranges.get(&slot_idx) == Some(&key) {
                                range_changed = false;
                            } else {
                                host.set_storage(br);
                                entry.bound_buf_ranges.insert(slot_idx, key);
                            }
                        }
                        if range_changed {
                            array_content_gen += 1;
                            entry.content_gen = array_content_gen;
                            entry.array.set_images(slot_idx, &[host]);
                        }
                    }
                });
            }
        }
        for (cache_key, stage, set, binding) in pending_img_array_commits {
            if let Some(entry) = cached_img_arrays.get(&cache_key) {
                let (extra_base, max_extra) = *extra_set_caps.get_or_insert_with(|| {
                    let caps = renderer.get_capabilities();
                    (caps.extra_set_base_index, caps.maximum_extra_sets)
                });
                let is_separate = max_extra != 0 && set >= extra_base;
                let is_new = bound_img_arrays.bind(BoundArray {
                    place: array_place(stage, set, binding, cache_key.array_length, is_separate),
                    key: cache_key,
                    content_gen: entry.content_gen,
                });
                if !is_new && !dump_active {
                    continue;
                }
                if is_separate {
                    pipeline.set_image_array_separate(stage, set, &entry.array);
                } else {
                    pipeline.set_image_array(stage, binding, &entry.array);
                    clear_inline_array_single_slots(
                        &mut cached_single_imgs,
                        stage == ShaderStage::Compute,
                        binding,
                        cache_key.array_length,
                    );
                }
            }
        }

        if let Some(t0) = t_p2 {
            CTEX_PHASE2_NS.fetch_add(
                u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                AtomicOrdering::Relaxed,
            );
        }

        self.extra_set_caps = extra_set_caps;
        self.cached_texture_arrays = cached_tex_arrays;
        self.cached_image_arrays = cached_img_arrays;
        self.array_content_gen = array_content_gen;
        self.bound_texture_arrays = bound_tex_arrays;
        self.bound_image_arrays = bound_img_arrays;
        self.cached_single_textures = cached_singles;
        self.cached_single_images = cached_single_imgs;
        self.scratch_handles = scratch_handles;
        self.scratch_sampler_handles = scratch_sampler_handles;
        self.scratch_slot_stamps = scratch_slot_stamps;
        self.last_written_images = written_images;
        self.last_read_images = read_images;

        if let Some(updater) = support_buffer_updater {
            updater.update_render_scale_fragment_count(scale_slot as i32, fragment_scale_count);
        }

        BindingsCommit {
            bound,
            spec_state_matches,
            pool_modified,
        }
    }

    /// Temporary diagnostic: log bound fragment single textures during `RYUJINX_FRAME_DUMP`.
    pub fn dump_bound_fragment_textures(&self, draw_n: u32) {
        let stage_idx = 5usize; // ShaderStage::Fragment
        let bindings = &self.texture_bindings[stage_idx];
        let singles = &self.cached_single_textures[stage_idx];
        for (i, info) in bindings.iter().enumerate() {
            if info.array_length > 1 {
                eprintln!(
                    "  [fd-1080p-tex] draw #{draw_n} bind={} ARRAY len={}",
                    info.binding, info.array_length
                );
                continue;
            }
            if let Some(Some(slot_entry)) = singles.get(i) {
                let (packed, texture) = match slot_entry {
                    CachedSingleTextureSlot::Image(c) => (c.packed, &c.texture),
                    CachedSingleTextureSlot::Buffer(c) => (c.packed, &c.texture),
                    CachedSingleTextureSlot::Empty(_) => continue,
                };
                let ti = texture.info();
                eprintln!(
                    "  [fd-1080p-tex] draw #{draw_n} bind={} packed={:#x} va={:#x} phys={:#x} {}x{}x{} fmt={:?} lin={} gob_y={} swz=({:?},{:?},{:?},{:?})",
                    info.binding,
                    packed,
                    ti.gpu_address,
                    texture.range().base_address(),
                    ti.width,
                    ti.height,
                    ti.depth_or_layers,
                    ti.format_info.format,
                    ti.is_linear,
                    ti.gob_blocks_in_y,
                    ti.swizzle_r,
                    ti.swizzle_g,
                    ti.swizzle_b,
                    ti.swizzle_a,
                );
                if (2..=12).contains(&draw_n) && ti.width <= 2048 && ti.height <= 2048 {
                    crate::frame_dump::dump_texture(
                        950 + u64::from(draw_n) * 4 + (i as u64),
                        &format!("d{draw_n}_t{}", info.binding),
                        texture,
                        draw_n == 8 || draw_n == 6 || ti.width <= 1024,
                    );
                }
            } else {
                eprintln!(
                    "  [fd-1080p-tex] draw #{draw_n} bind={} <none>",
                    info.binding
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        STAGE_COUNT, TextureBindingsManager, stage_from_index, unpack_sampler_id, unpack_texture_id,
    };
    use crate::engine::test_utils::MockRenderer;
    use crate::image::FormatInfo;
    use crate::image::texture_binding_info::TextureBindingInfo;
    use ryujinx_graphics_gal::{ShaderStage, Target};
    use ryujinx_graphics_shader::enums::TextureUsageFlags;

    #[test]
    fn unpacks_combined_handles() {
        // Texture id in the low 20 bits, sampler id in the next 12.
        let handle = (0x123 << 20) | 0x456;
        assert_eq!(unpack_texture_id(handle), 0x456);
        assert_eq!(unpack_sampler_id(handle), 0x123);
        assert_eq!(unpack_texture_id(0), 0);
        assert_eq!(unpack_sampler_id(0), 0);
    }

    #[test]
    fn maps_stage_indices() {
        assert_eq!(stage_from_index(0), ShaderStage::Compute);
        assert_eq!(stage_from_index(1), ShaderStage::Vertex);
        assert_eq!(stage_from_index(5), ShaderStage::Fragment);
    }

    #[test]
    fn tracks_per_stage_bindings() {
        let mut mgr = TextureBindingsManager::<MockRenderer>::new();
        assert_eq!(mgr.binding_count(1), 0);

        let binding = TextureBindingInfo::new(
            Target::Texture2D,
            FormatInfo::INVALID,
            0,
            3,
            1,
            0,
            (0x2 << 20) | 0x5,
            TextureUsageFlags::empty(),
        );
        mgr.set_texture_bindings(1, vec![binding.clone(), binding]);
        assert_eq!(mgr.binding_count(1), 2);
        assert_eq!(mgr.binding_count(5), 0);
        assert_eq!(mgr.binding_count(STAGE_COUNT + 1), 0);

        mgr.clear();
        assert_eq!(mgr.binding_count(1), 0);
    }

    #[test]
    fn tracks_pool_specification_state() {
        use crate::engine::types::SamplerIndex;

        let mut mgr = TextureBindingsManager::<MockRenderer>::new();
        assert_eq!(mgr.texture_pool_gpu_va(), 0);
        assert_eq!(mgr.sampler_index(), SamplerIndex::Independently);
        assert_eq!(mgr.texture_buffer_index(), 0);

        mgr.set_texture_pool(0x1_0000, 255);
        mgr.set_sampler_pool(0x2_0000, 31, SamplerIndex::ViaHeaderIndex);
        mgr.set_texture_buffer_index(3);

        assert_eq!(mgr.texture_pool_gpu_va(), 0x1_0000);
        assert_eq!(mgr.texture_pool_maximum_id(), 255);
        assert_eq!(mgr.sampler_pool_gpu_va(), 0x2_0000);
        assert_eq!(mgr.sampler_pool_maximum_id(), 31);
        assert_eq!(mgr.sampler_index(), SamplerIndex::ViaHeaderIndex);
        assert_eq!(mgr.texture_buffer_index(), 3);
    }

    /// Everything a `commit_bindings` test needs: a guest memory with a
    /// GPU-VA mapping at [`CommitFx::VA_BASE`], the channel pool caches, the
    /// texture cache, and an empty specialization state.
    struct CommitFx {
        mm: crate::memory::MemoryManager,
        phys: std::sync::Arc<crate::memory::PhysicalMemory>,
        texture_pool_cache: crate::image::texture_pool_cache::TexturePoolCache<MockRenderer>,
        sampler_pool_cache: crate::image::sampler_pool_cache::SamplerPoolCache<MockRenderer>,
        texture_cache: crate::image::texture_cache::TextureCache<MockRenderer>,
        spec_state: crate::shader::ShaderSpecializationState,
    }

    impl CommitFx {
        /// GPU VA base of the identity-style mapping (VA = PA + `VA_BASE`).
        const VA_BASE: u64 = 0x10000;
        /// Size of the mapped/backed region.
        const MEM_SIZE: u64 = 0x10000;

        fn new() -> Self {
            use crate::gpu_context::GpuContext;
            use crate::graphics_config::GraphicsConfig;
            use crate::image::sampler_pool_cache::SamplerPoolCache;
            use crate::image::texture_cache::TextureCache;
            use crate::image::texture_pool_cache::TexturePoolCache;
            use crate::memory::physical_memory::tests::make_test_physical_memory;
            use crate::memory::{MemoryManager, PteKind};
            use crate::shader::{GpuChannelGraphicsState, ShaderSpecializationState};
            use ryujinx_common::configuration::DirtyHacks;
            use std::sync::Arc;

            let ctx = Arc::new(GpuContext::new(
                MockRenderer,
                GraphicsConfig::default(),
                DirtyHacks::default(),
            ));
            // Sampler creation reads the host capabilities, which are
            // populated by the GPU-thread initialization.
            ctx.set_gpu_thread();
            let phys = Arc::new(make_test_physical_memory(Self::MEM_SIZE as usize));
            let mm = MemoryManager::new(Box::new(Arc::clone(&phys)));
            mm.map(0, Self::VA_BASE, Self::MEM_SIZE, PteKind::Pitch);

            Self {
                mm,
                texture_pool_cache: TexturePoolCache::new(Arc::clone(&ctx)),
                sampler_pool_cache: SamplerPoolCache::new(Arc::clone(&ctx)),
                texture_cache: TextureCache::new(Arc::clone(&ctx), Arc::clone(&phys)),
                spec_state: ShaderSpecializationState::new_graphics(
                    &GpuChannelGraphicsState::default(),
                    None,
                    None,
                ),
                phys,
            }
        }
    }

    /// A binding whose handle is word offset 7 in constant-buffer slot 2.
    fn cbuf_slot_2_binding() -> TextureBindingInfo {
        TextureBindingInfo::new(
            Target::Texture2D,
            FormatInfo::INVALID,
            0,
            4,
            1,
            2,
            7,
            TextureUsageFlags::empty(),
        )
    }

    #[test]
    fn commit_reads_the_handle_from_the_constant_buffer() {
        use std::cell::RefCell;

        let mut fx = CommitFx::new();
        let mut mgr = TextureBindingsManager::<MockRenderer>::new();
        mgr.set_texture_bindings(1, vec![cbuf_slot_2_binding()]);

        // Tiny pools (maximum id 3) programmed at mapped guest addresses.
        mgr.set_texture_pool(CommitFx::VA_BASE + 0x1000, 3);
        mgr.set_sampler_pool(
            CommitFx::VA_BASE + 0x2000,
            3,
            crate::engine::types::SamplerIndex::Independently,
        );

        // Record which (stage, cbuf_slot, word_offset) the manager reads; return a packed
        // id (texture 0x9, sampler 0x3) that is out of range of the small pools.
        let reads = RefCell::new(Vec::new());
        let read_packed_id = |stage: usize, cbuf_slot: i32, word: i32| {
            reads.borrow_mut().push((stage, cbuf_slot, word));
            (0x3 << 20) | 0x9
        };

        let commit = mgr.commit_bindings(
            &MockRenderer,
            read_packed_id,
            &fx.mm,
            &fx.phys,
            &mut fx.texture_pool_cache,
            &mut fx.sampler_pool_cache,
            &mut fx.texture_cache,
            None,
            &fx.spec_state,
            None,
        );

        assert_eq!(commit.bound, 0, "out-of-range pool id binds nothing");
        assert!(
            commit.spec_state_matches,
            "no descriptor checked -> matches"
        );
        assert!(
            !commit.pool_modified,
            "freshly resolved pools are unmodified"
        );
        assert_eq!(
            reads.into_inner(),
            vec![(1, 2, 7)],
            "read the packed id from stage 1, cbuf slot 2, word offset 7",
        );
    }

    /// The C# `GetPools` flow: the guest-programmed pool VA is translated and
    /// resolved through the pool cache once, later commits reuse the cached
    /// pool, and reprogramming the pool registers resolves a new pool.
    #[test]
    fn commit_resolves_pools_from_the_cache_and_reuses_them() {
        use crate::engine::types::SamplerIndex;
        use std::sync::Arc;

        let mut fx = CommitFx::new();
        let mut mgr = TextureBindingsManager::<MockRenderer>::new();
        mgr.set_texture_bindings(1, vec![cbuf_slot_2_binding()]);
        mgr.set_texture_pool(CommitFx::VA_BASE + 0x1000, 3);
        mgr.set_sampler_pool(CommitFx::VA_BASE + 0x2000, 3, SamplerIndex::Independently);

        let commit = |mgr: &mut TextureBindingsManager<MockRenderer>, fx: &mut CommitFx| {
            mgr.commit_bindings(
                &MockRenderer,
                |_, _, _| (0x3 << 20) | 0x9,
                &fx.mm,
                &fx.phys,
                &mut fx.texture_pool_cache,
                &mut fx.sampler_pool_cache,
                &mut fx.texture_cache,
                None,
                &fx.spec_state,
                None,
            )
        };

        commit(&mut mgr, &mut fx);
        assert_eq!(
            fx.texture_pool_cache.pool_count(),
            1,
            "texture pool created"
        );
        assert_eq!(
            fx.sampler_pool_cache.pool_count(),
            1,
            "sampler pool created"
        );

        // Same address again: the cached pools are found, not re-created.
        commit(&mut mgr, &mut fx);
        assert_eq!(fx.texture_pool_cache.pool_count(), 1, "texture pool reused");
        assert_eq!(fx.sampler_pool_cache.pool_count(), 1, "sampler pool reused");

        // The resolved pool sits at the translated physical address.
        let pool =
            fx.texture_pool_cache
                .find_or_create(Arc::clone(&fx.phys), 0x1000, 3, &mut |_| {});
        assert_eq!(pool.address(), 0x1000, "pool keyed by translated address");
        assert_eq!(
            fx.texture_pool_cache.pool_count(),
            1,
            "lookup did not create"
        );

        // Reprogramming the texture pool registers resolves the new pool on
        // the next commit (the C# `SetTexturePool` nulls the cached pool).
        mgr.set_texture_pool(CommitFx::VA_BASE + 0x3000, 3);
        commit(&mut mgr, &mut fx);
        assert_eq!(
            fx.texture_pool_cache.pool_count(),
            2,
            "new texture pool address resolved into the cache",
        );
        assert_eq!(
            fx.sampler_pool_cache.pool_count(),
            1,
            "untouched sampler pool state keeps its single pool",
        );
    }

    /// An unmapped pool GPU VA stays unresolved, so binds skip gracefully
    /// (the C# `GetPools` `PteUnmapped` path + the null-pool check in
    /// `CommitTextureBindings`).
    #[test]
    fn commit_skips_gracefully_when_pool_va_is_unmapped() {
        use crate::engine::types::SamplerIndex;
        use std::cell::RefCell;

        let mut fx = CommitFx::new();
        let mut mgr = TextureBindingsManager::<MockRenderer>::new();
        mgr.set_texture_bindings(1, vec![cbuf_slot_2_binding()]);

        // Pool VAs outside the mapped region translate to `PTE_UNMAPPED`.
        mgr.set_texture_pool(CommitFx::VA_BASE + CommitFx::MEM_SIZE + 0x1000, 3);
        mgr.set_sampler_pool(
            CommitFx::VA_BASE + CommitFx::MEM_SIZE + 0x2000,
            3,
            SamplerIndex::Independently,
        );

        let reads = RefCell::new(Vec::new());
        let commit = mgr.commit_bindings(
            &MockRenderer,
            |stage, cbuf_slot, word| {
                reads.borrow_mut().push((stage, cbuf_slot, word));
                0
            },
            &fx.mm,
            &fx.phys,
            &mut fx.texture_pool_cache,
            &mut fx.sampler_pool_cache,
            &mut fx.texture_cache,
            None,
            &fx.spec_state,
            None,
        );

        assert_eq!(commit.bound, 0, "no pool -> nothing bound");
        assert!(
            commit.spec_state_matches,
            "skipped stage counts as matching"
        );
        assert_eq!(fx.texture_pool_cache.pool_count(), 0, "no pool created");
        assert_eq!(fx.sampler_pool_cache.pool_count(), 0, "no pool created");
        assert!(
            reads.into_inner().is_empty(),
            "the stage is skipped before any handle is read (C# null-pool early out)",
        );
    }

    /// `get_texture_and_sampler` resolves through the pool caches and yields
    /// `None` for unresolved pools or out-of-range ids (where C# would throw
    /// on a null texture pool).
    #[test]
    fn get_texture_and_sampler_resolves_through_the_caches() {
        use crate::engine::types::SamplerIndex;

        let mut fx = CommitFx::new();
        let mut mgr = TextureBindingsManager::<MockRenderer>::new();

        // Unmapped pools: nothing resolves, nothing is created.
        let (texture, sampler) = mgr.get_texture_and_sampler(
            0,
            0,
            &fx.mm,
            &fx.phys,
            &mut fx.texture_pool_cache,
            &mut fx.sampler_pool_cache,
            &mut fx.texture_cache,
        );
        assert!(texture.is_none());
        assert!(sampler.is_none());
        assert_eq!(fx.texture_pool_cache.pool_count(), 0);

        // Mapped pools: the sampler resolves from the cached pool (id 1 is in
        // range); the texture id is out of range and stays `None`.
        mgr.set_texture_pool(CommitFx::VA_BASE + 0x1000, 3);
        mgr.set_sampler_pool(CommitFx::VA_BASE + 0x2000, 3, SamplerIndex::Independently);

        // Give sampler descriptor 1 valid filter fields (a zeroed guest
        // descriptor has an invalid filter bit pattern): word1 = mag Nearest
        // (1) | min Nearest (1 << 4) | mip None (1 << 6).
        let word1: u32 = 1 | (1 << 4) | (1 << 6);
        fx.mm
            .write(CommitFx::VA_BASE + 0x2000 + 0x20 + 4, &word1.to_le_bytes());

        let (texture, sampler) = mgr.get_texture_and_sampler(
            0x9,
            1,
            &fx.mm,
            &fx.phys,
            &mut fx.texture_pool_cache,
            &mut fx.sampler_pool_cache,
            &mut fx.texture_cache,
        );
        assert!(texture.is_none(), "out-of-range texture id");
        assert!(sampler.is_some(), "in-range sampler id resolves");
        assert_eq!(fx.texture_pool_cache.pool_count(), 1);
        assert_eq!(fx.sampler_pool_cache.pool_count(), 1);
    }

    /// A texture bound through an unchanged slot never goes through the pool
    /// again, so the cache-hit path itself has to keep it from looking idle to
    /// the VRAM budgets. A new handle for the same descriptor keeps the texture.
    #[test]
    fn cache_hits_mark_bound_textures_as_used() {
        use crate::engine::types::SamplerIndex;
        use std::cell::Cell;
        use std::sync::Arc;

        let mut fx = CommitFx::new();
        let mut mgr = TextureBindingsManager::<MockRenderer>::new();
        mgr.set_texture_bindings(1, vec![cbuf_slot_2_binding()]);
        mgr.set_texture_pool(CommitFx::VA_BASE + 0x1000, 3);
        mgr.set_sampler_pool(CommitFx::VA_BASE + 0x2000, 3, SamplerIndex::Independently);

        // The same 8x8 RGBA8 texture in texture pool slots 1 and 2.
        let tex_va = CommitFx::VA_BASE + 0x4000;
        let words: [u32; 8] = [
            0x08 | (2 << 7) | (2 << 10) | (2 << 13) | (2 << 16),
            tex_va as u32,
            ((tex_va >> 32) as u32) & 0xFFFF,
            0,
            7 | (1 << 23),
            7,
            0,
            0,
        ];
        for slot in 1..=2u64 {
            for (i, w) in words.iter().enumerate() {
                let va = CommitFx::VA_BASE + 0x1000 + slot * 0x20 + (i as u64) * 4;
                fx.mm.write(va, &w.to_le_bytes());
            }
        }
        // Sampler 1: nearest filtering, no mips.
        let word1: u32 = 1 | (1 << 4) | (1 << 6);
        fx.mm
            .write(CommitFx::VA_BASE + 0x2000 + 0x20 + 4, &word1.to_le_bytes());

        let handle = Cell::new((1 << 20) | 1);
        let commit = |mgr: &mut TextureBindingsManager<MockRenderer>, fx: &mut CommitFx| {
            mgr.commit_bindings(
                &MockRenderer,
                |_, _, _| handle.get(),
                &fx.mm,
                &fx.phys,
                &mut fx.texture_pool_cache,
                &mut fx.sampler_pool_cache,
                &mut fx.texture_cache,
                None,
                &fx.spec_state,
                None,
            )
        };

        assert_eq!(commit(&mut mgr, &mut fx).bound, 1);
        let tex = Arc::clone(&mgr.bound_single_textures(1)[0]);
        let ctx = Arc::clone(fx.texture_cache.context());

        for _ in 0..3 {
            let frame = ctx.advance_frame();
            assert_eq!(commit(&mut mgr, &mut fx).bound, 1);
            assert_eq!(tex.last_used_frame(), frame);
        }

        handle.set((1 << 20) | 2);
        assert_eq!(commit(&mut mgr, &mut fx).bound, 1);
        assert!(Arc::ptr_eq(&tex, &mgr.bound_single_textures(1)[0]));
        // The refreshed entry is used from here on.
        let frame = ctx.advance_frame();
        assert_eq!(commit(&mut mgr, &mut fx).bound, 1);
        assert_eq!(tex.last_used_frame(), frame);
    }

    #[test]
    fn commit_binds_texture_buffer_without_sampler_and_attaches_storage() {
        use crate::engine::types::SamplerIndex;
        use crate::memory::BufferCache;

        let mut fx = CommitFx::new();
        let mut mgr = TextureBindingsManager::<MockRenderer>::new();

        // Write a valid Maxwell 1D TextureBuffer descriptor at texture pool id 0:
        // format 0x0002_4908 (R8G8B8A8Unorm) with target = TextureBuffer (word4 bits 23..27 = 6)
        // and address = VA_BASE + 0x4000.
        let buf_va = CommitFx::VA_BASE + 0x4000;
        let tex_desc: [u32; 8] = [
            0x0002_4908,
            buf_va as u32,
            ((buf_va >> 32) as u32) & 0xFFFF, // header_version = 0 (OneDBuffer)
            0,
            63 | (6 << 23), // width-1 = 63 => 64 texels, target = 6 (TextureBuffer)
            0,
            0,
            0,
        ];
        let mut desc_bytes = [0u8; 32];
        for (i, w) in tex_desc.iter().enumerate() {
            desc_bytes[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        fx.mm.write(CommitFx::VA_BASE + 0x1000, &desc_bytes);

        let binding = TextureBindingInfo::new(
            Target::TextureBuffer,
            FormatInfo::INVALID,
            0,
            0,
            1,
            0,
            0,
            TextureUsageFlags::empty(),
        );
        mgr.set_texture_bindings(1, vec![binding]);
        mgr.set_texture_pool(CommitFx::VA_BASE + 0x1000, 3);
        // Sampler pool intentionally left unmapped (sampler_id lookup yields None):
        // TextureBuffer / TLD bindings must STILL bind with `sampler = None`.
        mgr.set_sampler_pool(0, 0, SamplerIndex::Independently);

        let mut buffer_cache = BufferCache::new(
            std::sync::Arc::new(crate::memory::buffer::tests_support::MockRendererOps::new()),
            std::sync::Arc::clone(&fx.phys),
            std::sync::Arc::new(crate::memory::buffer::tests_support::MockContextOps::new()),
        );

        let commit = mgr.commit_bindings(
            &MockRenderer,
            |_, _, _| 0, // texture_id = 0, sampler_id = 0 (missing)
            &fx.mm,
            &fx.phys,
            &mut fx.texture_pool_cache,
            &mut fx.sampler_pool_cache,
            &mut fx.texture_cache,
            Some(&mut buffer_cache),
            &fx.spec_state,
            None,
        );

        assert_eq!(
            commit.bound, 1,
            "TextureBuffer must bind even when sampler pool is missing"
        );
        assert!(
            buffer_cache.buffer_count() >= 1,
            "TextureBuffer commit must populate backing storage in BufferCache"
        );
    }

    #[test]
    fn direct_texture_buffer_array_caches_and_shares_across_shaders() {
        use crate::engine::types::SamplerIndex;
        use crate::memory::BufferCache;
        use ryujinx_graphics_shader::enums::TextureHandleType;

        let mut fx = CommitFx::new();
        let mut mgr = TextureBindingsManager::<MockRenderer>::new();

        let buf_va = CommitFx::VA_BASE + 0x4000;
        let tex_desc: [u32; 8] = [
            0x0002_4908,
            buf_va as u32,
            ((buf_va >> 32) as u32) & 0xFFFF,
            0,
            63 | (6 << 23), // 64 texels, TextureBuffer
            0,
            0,
            0,
        ];
        let mut desc_bytes = [0u8; 32];
        for (i, w) in tex_desc.iter().enumerate() {
            desc_bytes[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        fx.mm
            .write(CommitFx::VA_BASE + 0x1000 + 3 * 0x20, &desc_bytes);

        let direct_handle =
            ryujinx_graphics_shader::texture_handle::pack_offsets(0, 0, TextureHandleType::Direct);
        // Two different stages/sets binding the same direct TextureBuffer array share one entry.
        let binding_compute = TextureBindingInfo::new(
            Target::TextureBuffer,
            FormatInfo::INVALID,
            4,
            0,
            256,
            0,
            direct_handle,
            TextureUsageFlags::empty(),
        );
        let binding_frag = TextureBindingInfo::new(
            Target::TextureBuffer,
            FormatInfo::INVALID,
            5,
            1,
            256,
            0,
            direct_handle,
            TextureUsageFlags::empty(),
        );
        mgr.set_texture_bindings(0, vec![binding_compute]);
        mgr.set_texture_bindings(5, vec![binding_frag]);
        mgr.set_texture_pool(CommitFx::VA_BASE + 0x1000, 255);
        mgr.set_sampler_pool(0, 0, SamplerIndex::Independently);

        let mut buffer_cache = BufferCache::new(
            std::sync::Arc::new(crate::memory::buffer::tests_support::MockRendererOps::new()),
            std::sync::Arc::clone(&fx.phys),
            std::sync::Arc::new(crate::memory::buffer::tests_support::MockContextOps::new()),
        );

        let commit1 = mgr.commit_bindings(
            &MockRenderer,
            |_, _, _| 0,
            &fx.mm,
            &fx.phys,
            &mut fx.texture_pool_cache,
            &mut fx.sampler_pool_cache,
            &mut fx.texture_cache,
            Some(&mut buffer_cache),
            &fx.spec_state,
            None,
        );
        assert_eq!(commit1.bound, 2);
        assert_eq!(
            mgr.cached_texture_arrays.len(),
            1,
            "Direct arrays with identical (target, array_length, is_sampler_only) must share one cached array"
        );

        // Second commit hits the fast path without rescanning and keeps buffer storage live.
        let commit2 = mgr.commit_bindings(
            &MockRenderer,
            |_, _, _| 0,
            &fx.mm,
            &fx.phys,
            &mut fx.texture_pool_cache,
            &mut fx.sampler_pool_cache,
            &mut fx.texture_cache,
            Some(&mut buffer_cache),
            &fx.spec_state,
            None,
        );
        assert_eq!(commit2.bound, 2);
        assert_eq!(mgr.cached_texture_arrays.len(), 1);
        assert!(buffer_cache.buffer_count() >= 1);
    }

    #[test]
    fn direct_arrays_isolate_texture_buffers_and_incompatible_storage_formats() {
        use super::direct_array_accepts_texture;
        use crate::engine::types::SamplerIndex;
        use crate::memory::BufferCache;
        use ryujinx_graphics_shader::enums::TextureHandleType;

        assert!(direct_array_accepts_texture(
            Target::TextureBuffer,
            Target::TextureBuffer
        ));
        assert!(!direct_array_accepts_texture(
            Target::Texture2D,
            Target::TextureBuffer
        ));
        assert!(!direct_array_accepts_texture(
            Target::TextureBuffer,
            Target::Texture2D
        ));
        assert!(direct_array_accepts_texture(
            Target::Texture2D,
            Target::Cubemap
        ));
        assert!(direct_array_accepts_texture(
            Target::Texture3D,
            Target::Texture3D
        ));
        assert!(!direct_array_accepts_texture(
            Target::Texture3D,
            Target::Texture2D
        ));

        let mut fx = CommitFx::new();
        let mut mgr = TextureBindingsManager::<MockRenderer>::new();

        let write_desc = |mm: &crate::memory::MemoryManager, slot: u64, words: [u32; 8]| {
            let mut bytes = [0u8; 32];
            for (i, w) in words.iter().enumerate() {
                bytes[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
            }
            mm.write(CommitFx::VA_BASE + 0x1000 + slot * 0x20, &bytes);
        };

        // Slot 0: TextureBuffer (RGBA8)
        let buf_va = CommitFx::VA_BASE + 0x4000;
        write_desc(
            &fx.mm,
            0,
            [
                0x0002_4908,
                buf_va as u32,
                ((buf_va >> 32) as u32) & 0xFFFF,
                0,
                63 | (6 << 23), // target = TextureBuffer
                0,
                0,
                0,
            ],
        );
        // Slot 1: 2D RGBA8 linear texture (valid for both sampled 2D and storage 2D)
        let rgba_va = CommitFx::VA_BASE + 0x5000;
        write_desc(
            &fx.mm,
            1,
            [
                0x0002_4908,
                rgba_va as u32,
                (((rgba_va >> 32) as u32) & 0xFFFF) | (2 << 21), // Linear
                1,                                               // stride = 32 bytes
                7 | (1 << 23),                                   // 8x8 Texture2D
                7,
                0,
                0,
            ],
        );
        // Slot 2: 2D BC1 compressed texture (valid for sampled 2D, excluded from storage 2D)
        let bc1_va = CommitFx::VA_BASE + 0x6000;
        write_desc(
            &fx.mm,
            2,
            [
                0x0002_4924,
                bc1_va as u32,
                (((bc1_va >> 32) as u32) & 0xFFFF) | (3 << 21), // BlockLinear
                0,
                7 | (1 << 23),
                7,
                0,
                0,
            ],
        );
        // Slot 3: 2D D32Float depth texture (valid for sampled 2D, excluded from storage 2D)
        let depth_va = CommitFx::VA_BASE + 0x7000;
        write_desc(
            &fx.mm,
            3,
            [
                0x0007_ffaf,
                depth_va as u32,
                (((depth_va >> 32) as u32) & 0xFFFF) | (3 << 21), // BlockLinear
                0,
                7 | (1 << 23),
                7,
                0,
                0,
            ],
        );

        let direct_handle =
            ryujinx_graphics_shader::texture_handle::pack_offsets(0, 0, TextureHandleType::Direct);
        let tex2d_binding = TextureBindingInfo::new(
            Target::Texture2D,
            FormatInfo::INVALID,
            4,
            0,
            64,
            0,
            direct_handle,
            TextureUsageFlags::empty(),
        );
        let img2d_binding = TextureBindingInfo::new(
            Target::Texture2D,
            FormatInfo::INVALID,
            5,
            0,
            64,
            0,
            direct_handle,
            TextureUsageFlags::IMAGE_STORE,
        );
        mgr.set_texture_bindings(5, vec![tex2d_binding]);
        mgr.set_image_bindings(0, vec![img2d_binding]);
        mgr.set_texture_pool(CommitFx::VA_BASE + 0x1000, 15);
        mgr.set_sampler_pool(0, 0, SamplerIndex::Independently);

        let mut buffer_cache = BufferCache::new(
            std::sync::Arc::new(crate::memory::buffer::tests_support::MockRendererOps::new()),
            std::sync::Arc::clone(&fx.phys),
            std::sync::Arc::new(crate::memory::buffer::tests_support::MockContextOps::new()),
        );

        let commit = mgr.commit_bindings(
            &MockRenderer,
            |_, _, _| 0,
            &fx.mm,
            &fx.phys,
            &mut fx.texture_pool_cache,
            &mut fx.sampler_pool_cache,
            &mut fx.texture_cache,
            Some(&mut buffer_cache),
            &fx.spec_state,
            None,
        );
        assert_eq!(commit.bound, 2);
        assert_eq!(
            buffer_cache.buffer_count(),
            0,
            "Direct Texture2D arrays must never pull TextureBuffer slots into BufferCache"
        );

        let tex_entry = mgr.cached_texture_arrays.values().next().unwrap();
        assert!(tex_entry.buffer_textures.is_empty());
        assert_eq!(
            tex_entry.textures.len(),
            3,
            "Sampled 2D array should include RGBA8, BC1, and D32Float but exclude TextureBuffer"
        );

        let img_entry = mgr.cached_image_arrays.values().next().unwrap();
        assert!(img_entry.buffer_textures.is_empty());
        assert_eq!(
            img_entry.textures.len(),
            1,
            "Storage 2D array must include only uncompressed color 2D textures (RGBA8)"
        );
        assert_eq!(img_entry.textures[0].0, 1);
    }

    #[test]
    fn bound_arrays_skip_only_unchanged_undisturbed_arrays() {
        use super::{ArrayCacheKey, ArrayPlace, BoundArray, BoundArrays, array_place};
        let key = |binding: i32| ArrayCacheKey {
            is_direct: false,
            stage_index: 5,
            set: 0,
            binding,
            handle: 0,
            cbuf_slot: 0,
            target: Target::Texture2D,
            array_length: 4,
            is_sampler_only: false,
        };
        let array = |place: ArrayPlace, binding: i32, content_gen: u64| BoundArray {
            place,
            key: key(binding),
            content_gen,
        };
        let inline = |first: i32| array_place(ShaderStage::Fragment, 2, first, 4, false);
        let separate = |stage: ShaderStage, set: i32| array_place(stage, set, 0, 4, true);
        let mut bound = BoundArrays::default();

        // Same array and content: bound once. New content: bound again.
        assert!(bound.bind(array(inline(8), 8, 1)));
        assert!(!bound.bind(array(inline(8), 8, 1)));
        assert!(bound.bind(array(inline(8), 8, 2)));

        // Arrays in their own sets do not disturb it, nor does compute.
        assert!(bound.bind(array(separate(ShaderStage::Fragment, 4), 0, 3)));
        assert!(bound.bind(array(separate(ShaderStage::Compute, 4), 0, 3)));
        bound.replace_slot(ShaderStage::Compute, 9);
        bound.replace_slot(ShaderStage::Vertex, 7);
        bound.replace_slot(ShaderStage::Vertex, 12);
        assert!(!bound.bind(array(inline(8), 8, 2)));
        assert!(!bound.bind(array(separate(ShaderStage::Vertex, 4), 0, 3)));

        // A single binding of any graphics stage replaces one of its slots.
        bound.replace_slot(ShaderStage::Vertex, 11);
        assert!(bound.bind(array(inline(8), 8, 2)));

        // So does an overlapping array, or another one in the same set.
        assert!(bound.bind(array(inline(10), 10, 5)));
        assert!(bound.bind(array(inline(8), 8, 2)));
        assert!(bound.bind(array(separate(ShaderStage::Fragment, 4), 0, 6)));
        assert!(bound.bind(array(separate(ShaderStage::Fragment, 4), 0, 3)));
    }

    #[test]
    fn cross_stage_single_binding_and_inline_array_clear_peer_graphics_cache() {
        let mut cached: Vec<Vec<Option<u32>>> = (0..STAGE_COUNT).map(|_| vec![None; 8]).collect();
        cached[0][2] = Some(99); // Compute binding 2 (separate bind point)
        cached[1][2] = Some(10); // Vertex binding 2
        cached[5][2] = Some(50); // Fragment binding 2

        // Fragment overwriting binding 2 must invalidate Vertex binding 2
        // without touching Compute binding 2.
        super::clear_other_graphics_single_slot(&mut cached, 5, 2);
        assert_eq!(cached[0][2], Some(99));
        assert_eq!(cached[1][2], None);
        assert_eq!(cached[5][2], Some(50));

        // Inline graphics array at binding 1..5 must invalidate all graphics
        // stages in [1..5) without touching Compute.
        cached[1][3] = Some(11);
        cached[5][4] = Some(55);
        cached[5][5] = Some(56);
        super::clear_inline_array_single_slots(&mut cached, false, 1, 4);
        assert_eq!(cached[0][2], Some(99));
        assert_eq!(cached[1][3], None);
        assert_eq!(cached[5][2], None);
        assert_eq!(cached[5][4], None);
        assert_eq!(cached[5][5], Some(56));
    }
}
