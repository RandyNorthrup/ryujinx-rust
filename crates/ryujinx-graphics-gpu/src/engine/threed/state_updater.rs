// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! GPU state updater -- the register-to-host-pipeline translation layer.
//!
//! Tracks 28 dirty groups of `ThreedClassState` registers and, per draw,
//! re-reads the dirty groups from the raw register file and programs the GAL
//! pipeline, the buffer/texture managers, and the shader specialization state
//! accordingly. Mirrors C# `Ryujinx.Graphics.Gpu.Engine.Threed.StateUpdater`.
//!
//! The C# class holds `GpuContext`/`GpuChannel` back-references; this port
//! threads those dependencies through the [`StateUpdaterDeps`] bundle instead
//! (matching the rest of the crate). The register file is read through
//! [`DeviceStateWithShadow`] by byte offset: plain-data register structs are
//! read by value (they implement `RegisterField`), while registers typed as
//! Rust enums (which have invalid bit patterns the guest could write) are read
//! as raw `u32` words and converted through checked `*_from_raw` helpers.

use std::sync::{Arc, Weak};

use ryujinx_graphics_gal::enums::{
    BlendFactor, BlendOp, CompareOp, DepthMode, Face, FrontFace, IndexType, LogicalOp, Origin,
    PolygonMode, PolygonModeMask, StencilOp, Target, ViewportSwizzle,
};
use ryujinx_graphics_gal::types::{
    BlendDescriptor, BufferPipelineDescriptor, Capabilities, DepthTestDescriptor,
    MultisampleDescriptor, ProgramPipelineState, Rectangle, StencilTestDescriptor,
    VertexAttribDescriptor, Viewport,
};
use ryujinx_graphics_gal::{ColorF, Format, Pipeline, Renderer, TargetApi};
use ryujinx_graphics_shader::enums::TextureHandleType;
use ryujinx_graphics_shader::texture_handle;
use ryujinx_graphics_shader::translation::handle_expr::HandleExpr;
use ryujinx_memory::range::AddressRange;

use crate::constants::{
    DRIVER_RESERVED_UNIFORM_BUFFER, MAX_UNKNOWN_STORAGE_SIZE, SHADER_STAGES, TOTAL_CLIP_DISTANCES,
    TOTAL_GP_STORAGE_BUFFERS, TOTAL_GP_UNIFORM_BUFFERS, TOTAL_RENDER_TARGETS,
    TOTAL_TRANSFORM_FEEDBACK_BUFFERS, TOTAL_VERTEX_ATTRIBS, TOTAL_VERTEX_BUFFERS, TOTAL_VIEWPORTS,
};
use crate::engine::DeviceStateWithShadow;
use crate::engine::guest_write_journal::GuestWriteJournal;
use crate::engine::mapped_size_cache::MappedSizeCache;
use crate::engine::types::{ColorFormat, GpuVa, SamplerIndex, SbDescriptor, ZetaFormat};
use crate::gpu_context::GpuContext;
use crate::image::format_table::try_get_attrib_format;
use crate::image::sampler_pool_cache::SamplerPoolCache;
use crate::image::texture::{Texture, global_texture_cpu_dirty_gen, global_texture_invalidate_gen};
use crate::image::texture_bindings_manager::CbufHostWindow;
use crate::image::texture_cache::{TextureCache, get_minimum_width_in_gob};
use crate::image::texture_manager::{GraphicsBindingsCommit, TextureManager};
use crate::image::texture_pool_cache::TexturePoolCache;
use crate::image::{
    FormatInfo, TextureInfo, TextureMsaaMode, TextureMsaaModeConverter, TextureSearchFlags,
};
use crate::memory::buffer::{Buffer, global_force_dirty_gen};
use crate::memory::buffer_manager::{IbL0Binding, VbCachedRegionHint};
use crate::memory::support_buffer_updater::{
    RT_WORDS_ALL, RT_WORDS_NONE, RtWordMask, SupportBufferUpdater, fold_rt_word_indices,
    fold_rt_word_stamp, rt_word_is_zero, rt_word_or, rt_word_range,
};
use crate::memory::{BufferCache, BufferManager, MemoryManager, PhysicalMemory};
#[cfg(test)]
use crate::shader::CachedShaderBindings;
use crate::shader::{
    CachedShaderProgram, CachedShaderStage, GpuChannelGraphicsState, GpuChannelPoolState,
    ShaderAddresses, ShaderCache, ShaderSpecializationState, TessMode as ShaderTessMode,
    TransformFeedbackDescriptor,
};

use super::blender::advanced_blend_manager::{AdvancedBlendManager, AdvancedBlendUcodeState};
use super::draw_state::DrawState;
use super::render_target_update_flags::RenderTargetUpdateFlags;
use super::specialization_state_updater::SpecializationStateUpdater;
use super::state_enums::{ViewVolumeClipControl, YControl};
use super::state_gal_structs::RtColorState;
use super::state_structs::{
    DepthBiasState, PoolState, PrimitiveRestartState, RgbHalf, RtColorMask, RtControl,
    ScissorState, ScreenScissorState, Size3D, StencilBackMasks, TfBufferState, TfState,
    VertexAttribState, VertexBufferState, ViewportExtents, ViewportTransform,
};
use super::state_update_tracker::{FieldRange, StateUpdateTracker};
use super::threed_class_state::ThreedClassState;

/// The 3D engine register file the updater reads from.
type State = DeviceStateWithShadow<ThreedClassState>;

/// Number of MRU verified mapped GPU VA spans cached for explicit-size
/// graphics storage buffers.
const GP_MAPPED_SPAN_WAYS: usize = 16;
/// Number of sets in [`StateUpdater::ib_l0_cache`] (256 sets x 2 ways = 512 entries, heap-boxed,
/// strictly for multi-range and out-of-pool index buffers behind `try_set_index_buffer_pool_inline`).
const IB_L0_CACHE_SETS: usize = 256;
/// Associativity of [`StateUpdater::ib_l0_cache`].
const IB_L0_CACHE_WAYS: usize = 2;

#[inline]
const fn ib_l0_set(gpu_va: u64) -> usize {
    const { assert!(IB_L0_CACHE_SETS == 256) };
    (((gpu_va >> 8) ^ (gpu_va >> 16)) & 255) as usize
}

/// Entry in [`StateUpdater::ib_l0_cache`] mapping `(gpu_va, index_type)` to a
/// resolved contiguous or multi-range [`IbL0Binding`] with per-entry
/// `cache_gen` validation so unrelated `BufferCache::removal_generation` bumps
/// revalidate lazily instead of wiping all 64 entries.
#[derive(Clone)]
struct IbL0CacheEntry {
    gpu_va: u64,
    index_type: u32,
    cache_gen: u64,
    binding: IbL0Binding,
}

/// Number of direct-mapped `(CachedShaderProgram, texture_buffer_index)`
/// entries in [`StateUpdater::tex_cb_masks_cache`].
const TEX_CB_MASKS_CACHE_LEN: usize = 64;

#[inline]
const fn tex_cb_masks_slot(prog_ptr: usize, tbi: i32) -> usize {
    const { assert!(TEX_CB_MASKS_CACHE_LEN == 64) };
    let h = (prog_ptr as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (tbi as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    ((h ^ (h >> 32)).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 58) as usize
}

/// Cached [`GraphicsTexCbMasks`] entry keyed by `(Weak<CachedShaderProgram>, tbi)`
/// so repeated shader switches skip `compute_graphics_tex_cb_slot_masks`.
struct TexCbMasksCacheEntry {
    program: Weak<CachedShaderProgram>,
    tbi: i32,
    masks: GraphicsTexCbMasks,
}

/// Zero-overhead 1-in-64 sampled per-draw phase profiler (`[diag-draw-break]`),
/// active only when `RYUJINX_DIAG_STATS` is set in the environment.
pub(crate) mod draw_diag {
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Instant;

    /// Indirect draw VA translation + `resolve_modified_indirect_buffer`.
    pub const IND_RESOLVE: usize = 0;
    /// `ConstantBufferUpdater::flush_ubo_dirty` ahead of `StateUpdater::update`.
    pub const FLUSH_UBO: usize = 1;
    /// Render-target register read + specialization check in `StateUpdater::update`.
    pub const RT_SPEC: usize = 2;
    /// `StateUpdater::run_dirty_groups_noted`.
    pub const GROUPS: usize = 3;
    /// `StateUpdater::update_storage_buffers`.
    pub const SSBO: usize = 4;
    /// `StateUpdater::commit_texture_bindings`.
    pub const CTEX: usize = 5;
    /// Pending lazy graphics UBO resolution (`resolve_active_pending_gp_ubos`).
    pub const RESOLVE_UBO: usize = 6;
    /// `BufferManager::commit_graphics_bindings`.
    pub const CBUF: usize = 7;
    /// Post-group and post-texture shader specialization checks/reloads.
    pub const POST_SPEC: usize = 8;
    /// Host GAL draw submission (`pipeline.draw*`).
    pub const GAL_DRAW: usize = 9;
    /// Graphics BDA page-table sync inside `commit_bindings`.
    pub const BDA: usize = 10;
    /// Entire `StateUpdater::update` duration (used to compute `update_other`).
    pub const UPDATE_TOTAL: usize = 11;

    const STAGE_COUNT: usize = 12;
    /// Single-sample durations exceeding 20 ms (e.g. one-time cold `tex_arr[full]`
    /// or cold PSO compile) are added at 1x actual duration instead of 64x so a
    /// one-time cold-init spike cannot inject phantom seconds into totals.
    const OUTLIER_THRESHOLD_NS: u64 = 20_000_000;

    static ENABLED: OnceLock<bool> = OnceLock::new();
    static STAGE_CALLS: [AtomicU64; STAGE_COUNT] = [const { AtomicU64::new(0) }; STAGE_COUNT];
    static STAGE_NS: [AtomicU64; STAGE_COUNT] = [const { AtomicU64::new(0) }; STAGE_COUNT];
    static OUTLIER_CNT: [AtomicU64; STAGE_COUNT] = [const { AtomicU64::new(0) }; STAGE_COUNT];
    static OUTLIER_NS: [AtomicU64; STAGE_COUNT] = [const { AtomicU64::new(0) }; STAGE_COUNT];
    static GP_SB_SNAP_HITS: AtomicU64 = AtomicU64::new(0);
    static GP_SB_SNAP_MISSES: AtomicU64 = AtomicU64::new(0);

    /// Scales a 1-in-64 sampled duration `ns` by `64x` for normal draws, or
    /// keeps `1x` actual `ns` when `ns > OUTLIER_THRESHOLD_NS` (recording it in
    /// `OUTLIER_CNT` / `OUTLIER_NS`).
    #[inline]
    pub(super) fn scale_sampled_ns(stage: usize, ns: u64) -> u64 {
        if ns > OUTLIER_THRESHOLD_NS {
            OUTLIER_CNT[stage].fetch_add(1, Ordering::Relaxed);
            OUTLIER_NS[stage].fetch_add(ns, Ordering::Relaxed);
            ns
        } else {
            ns.saturating_mul(64)
        }
    }

    /// Returns `true` when `RYUJINX_DIAG_STATS` is enabled in the environment.
    #[inline]
    pub fn enabled() -> bool {
        *ENABLED.get_or_init(|| std::env::var_os("RYUJINX_DIAG_STATS").is_some())
    }

    /// Starts a 1-in-64 sampled timer for `stage` when diagnostics are enabled
    /// (offset to call #31 so call #0's cold init is never amplified 64x).
    #[inline]
    pub fn sample_start(stage: usize) -> Option<Instant> {
        if !enabled() {
            return None;
        }
        let n = STAGE_CALLS[stage].fetch_add(1, Ordering::Relaxed);
        ((n & 63) == 31).then(Instant::now)
    }

    /// Records a sampled timer started by [`sample_start`], scaling normal
    /// samples by 64x and cold outliers (> 20 ms) by 1x.
    #[inline]
    pub fn sample_end(stage: usize, t0: Option<Instant>) {
        if let Some(t0) = t0 {
            let ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
            STAGE_NS[stage].fetch_add(scale_sampled_ns(stage, ns), Ordering::Relaxed);
        }
    }

    /// Records an already-sampled 1-in-64 draw duration `ns` for `stage`,
    /// scaling normal samples by 64x and cold outliers (> 20 ms) by 1x.
    #[inline]
    pub fn record_sampled_ns(stage: usize, ns: u64) {
        STAGE_CALLS[stage].fetch_add(64, Ordering::Relaxed);
        STAGE_NS[stage].fetch_add(scale_sampled_ns(stage, ns), Ordering::Relaxed);
    }

    /// Records a 1-in-64 sampled timer started at `t0` for `stage`.
    #[inline]
    pub fn record_sampled_instant(stage: usize, t0: Option<Instant>) {
        if let Some(t0) = t0 {
            let ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
            record_sampled_ns(stage, ns);
        }
    }

    /// Records a graphics SSBO bulk-snapshot hit or miss.
    #[inline]
    pub fn record_gp_sb_snap(hit: bool) {
        if hit {
            GP_SB_SNAP_HITS.fetch_add(1, Ordering::Relaxed);
        } else {
            GP_SB_SNAP_MISSES.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Emits `[diag-draw-break]` summary line when `RYUJINX_DIAG_STATS` is enabled.
    #[allow(clippy::cast_precision_loss)]
    pub fn dump() {
        if !enabled() {
            return;
        }
        let draws = STAGE_CALLS[UPDATE_TOTAL].load(Ordering::Relaxed);
        let gal_draws = STAGE_CALLS[GAL_DRAW].load(Ordering::Relaxed);
        if draws == 0 && gal_draws == 0 {
            return;
        }
        let ns = |s: usize| STAGE_NS[s].load(Ordering::Relaxed);
        let ms = |s: usize| ns(s) as f64 / 1e6;
        let update_total = ns(UPDATE_TOTAL);
        let accounted = ns(RT_SPEC)
            .saturating_add(ns(GROUPS))
            .saturating_add(ns(SSBO))
            .saturating_add(ns(CTEX))
            .saturating_add(ns(RESOLVE_UBO))
            .saturating_add(ns(CBUF))
            .saturating_add(ns(POST_SPEC))
            .saturating_add(ns(BDA));
        let update_other = update_total.saturating_sub(accounted);
        let sb_hits = GP_SB_SNAP_HITS.load(Ordering::Relaxed);
        let sb_misses = GP_SB_SNAP_MISSES.load(Ordering::Relaxed);
        let ctex_out_cnt = OUTLIER_CNT[CTEX].load(Ordering::Relaxed);
        let ctex_out_ms = OUTLIER_NS[CTEX].load(Ordering::Relaxed) as f64 / 1e6;
        let total_out_cnt = OUTLIER_CNT[UPDATE_TOTAL].load(Ordering::Relaxed);
        let total_out_ms = OUTLIER_NS[UPDATE_TOTAL].load(Ordering::Relaxed) as f64 / 1e6;
        eprintln!(
            "[diag-draw-break] draws={draws} gal_draws={gal_draws} | ind_resolve={:.1}ms flush_ubo={:.1}ms rt_spec={:.1}ms groups={:.1}ms ssbo={:.1}ms ctex={:.1}ms resolve_ubo={:.1}ms cbuf={:.1}ms post_spec={:.1}ms bda={:.1}ms gal_draw={:.1}ms | update_total={:.1}ms update_other={:.1}ms | gp_sb_snap={sb_hits}/{sb_misses} | outliers=ctex:{ctex_out_cnt}({ctex_out_ms:.1}ms),total:{total_out_cnt}({total_out_ms:.1}ms)",
            ms(IND_RESOLVE),
            ms(FLUSH_UBO),
            ms(RT_SPEC),
            ms(GROUPS),
            ms(SSBO),
            ms(CTEX),
            ms(RESOLVE_UBO),
            ms(CBUF),
            ms(POST_SPEC),
            ms(BDA),
            ms(GAL_DRAW),
            update_total as f64 / 1e6,
            update_other as f64 / 1e6,
        );
    }
}

/// Metadata identifying the exact graphics SSBO descriptors cached in one way
/// of [`StateUpdater::last_gp_sb_snaps`].
#[derive(Clone, Copy, PartialEq, Eq)]
struct GpSbSnapStamp {
    remap_gen: u64,
    buf_cache_gen: u64,
    rebind_gen: u64,
    len: u8,
}

impl GpSbSnapStamp {
    const EMPTY: Self = Self {
        remap_gen: u64::MAX,
        buf_cache_gen: u64::MAX,
        rebind_gen: u64::MAX,
        len: 0,
    };
}

/// One way of the 2-way MRU graphics SSBO descriptor snapshot cache
/// ([`StateUpdater::last_gp_sb_snaps`]).
struct GpSbSnap {
    /// Graphics program whose SSBO descriptors are snapshotted (ABA-safe via [`Weak`]).
    program: Option<Weak<CachedShaderProgram>>,
    /// Generation and count stamp paired with `descs`.
    stamp: GpSbSnapStamp,
    /// Decoded `(sb_va, explicit_raw)` values of the snapshotted shader's SSBO
    /// descriptors (ignoring unrelated uniforms sitting between CB offsets).
    descs: Box<[(u64, u64); CachedShaderProgram::MAX_GP_SB_SNAP]>,
}

impl GpSbSnap {
    fn empty() -> Self {
        Self {
            program: None,
            stamp: GpSbSnapStamp::EMPTY,
            descs: Box::new([(0, 0); CachedShaderProgram::MAX_GP_SB_SNAP]),
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.program = None;
        self.stamp = GpSbSnapStamp::EMPTY;
    }

    #[inline]
    fn matches_program(&self, stamp: GpSbSnapStamp, shader: &Arc<CachedShaderProgram>) -> bool {
        self.stamp == stamp && self.is_program(shader)
    }

    #[inline]
    fn is_program(&self, shader: &Arc<CachedShaderProgram>) -> bool {
        self.program.as_ref().is_some_and(|prev| {
            prev.strong_count() > 0 && std::ptr::eq(prev.as_ptr(), Arc::as_ptr(shader))
        })
    }
}

/// Reusable heap-allocated scratch buffers for [`StateUpdater::update_storage_buffers`],
/// avoiding 2.5 KiB of per-call stack zeroing on every SSBO refresh.
struct GpSbScratch {
    bulk0: [u8; CachedShaderProgram::GP_SB_BULK_CAP],
    bulk1: [u8; CachedShaderProgram::GP_SB_BULK_CAP],
    cur_descs: [(u64, u64); CachedShaderProgram::MAX_GP_SB_SNAP],
}

impl GpSbScratch {
    fn new() -> Box<Self> {
        Box::new(Self {
            bulk0: [0u8; CachedShaderProgram::GP_SB_BULK_CAP],
            bulk1: [0u8; CachedShaderProgram::GP_SB_BULK_CAP],
            cur_descs: [(0, 0); CachedShaderProgram::MAX_GP_SB_SNAP],
        })
    }
}

/// Folds the per-buffer `force_dirty_gen` counters of the tracked CB backing
/// buffers holding a shader's graphics SSBO descriptors.
#[inline]
fn fold_tracked_buf_fdg(bufs: &[Arc<Buffer>]) -> u64 {
    let mut h = 0x517C_C1B7_2722_0A95u64;
    for buf in bufs {
        h = (h ^ buf.force_dirty_gen()).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= h >> 27;
    }
    h
}

/// Looks up `[sb_va, sb_va + len)` in the 16-way MRU verified mapped-span
/// cache, promoting hits to way 0.
#[inline]
fn lookup_gp_mapped_span(
    spans: &mut [(u64, u64, u64); GP_MAPPED_SPAN_WAYS],
    sb_va: u64,
    len: u64,
    remap_gen: u64,
) -> bool {
    let Some(req_end) = sb_va.checked_add(len) else {
        return false;
    };
    if spans[0].2 == remap_gen && sb_va >= spans[0].0 && req_end <= spans[0].1 {
        return true;
    }
    if let Some(rel) = spans[1..]
        .iter()
        .position(|&(s, e, g)| g == remap_gen && sb_va >= s && req_end <= e)
    {
        spans[..=rel + 1].rotate_right(1);
        return true;
    }
    false
}

/// Records a verified 4 KiB page-granular mapped GPU VA span covering
/// `[sb_va, sb_va + len)`, coalescing adjacent or overlapping entries.
#[inline]
fn record_gp_mapped_span(
    spans: &mut [(u64, u64, u64); GP_MAPPED_SPAN_WAYS],
    sb_va: u64,
    len: u64,
    remap_gen: u64,
) {
    if len == 0 {
        return;
    }
    let va_start = sb_va & !0xFFF;
    let Some(raw_end) = sb_va.checked_add(len) else {
        return;
    };
    let va_end = raw_end
        .checked_add(0xFFF)
        .map_or(raw_end, |rounded| rounded & !0xFFF);
    if let Some(pos) = spans
        .iter()
        .position(|&(s, e, g)| g == remap_gen && va_start <= e && va_end >= s)
    {
        spans[pos].0 = spans[pos].0.min(va_start);
        spans[pos].1 = spans[pos].1.max(va_end);
        if pos != 0 {
            spans[..=pos].rotate_right(1);
        }
        return;
    }
    spans.rotate_right(1);
    spans[0] = (va_start, va_end, remap_gen);
}

use core::mem::{offset_of, size_of};

/// Index of the shader state group (C# `StateUpdater.ShaderStateIndex`).
pub const SHADER_STATE_INDEX: usize = 26;
/// Index of the render target color mask group (C# `RtColorMaskIndex`).
pub const RT_COLOR_MASK_INDEX: usize = 14;
/// Index of the rasterizer state group (C# `RasterizerStateIndex`).
pub const RASTERIZER_STATE_INDEX: usize = 15;
/// Index of the scissor state group (C# `ScissorStateIndex`).
pub const SCISSOR_STATE_INDEX: usize = 16;
/// Index of the vertex buffer state group (C# `VertexBufferStateIndex`).
pub const VERTEX_BUFFER_STATE_INDEX: usize = 0;
/// Index of the vertex attribute state group (C# `VertexAttribStateIndex`).
pub const VERTEX_ATTRIB_STATE_INDEX: usize = 1;
/// Index of the blend state group (C# `BlendStateIndex`).
pub const BLEND_STATE_INDEX: usize = 2;
/// Index of the index buffer state group (C# `IndexBufferStateIndex`).
pub const INDEX_BUFFER_STATE_INDEX: usize = 23;
/// Index of the primitive restart state group (C# `PrimitiveRestartStateIndex`).
pub const PRIMITIVE_RESTART_STATE_INDEX: usize = 12;
/// Index of the render target state group (C# `RenderTargetStateIndex`).
pub const RENDER_TARGET_STATE_INDEX: usize = 27;

/// Total number of registered state groups.
const STATE_GROUP_COUNT: usize = 28;
/// Bitmask covering the 28 dispatchable state groups (`0..STATE_GROUP_COUNT`).
const STATE_GROUPS_MASK: u64 = (1u64 << STATE_GROUP_COUNT) - 1;

/// Base tracker group for per-slot vertex-buffer registers (`28..44`, one group
/// per slot so modifying a single slot marks only that slot dirty in
/// [`StateUpdater::vb_dirty_slot_mask`], including native MME JIT writes).
const VB_SLOT_GROUP_BASE: usize = STATE_GROUP_COUNT;
/// Bitmask of the 16 per-slot vertex-buffer tracker groups (`28..44`).
const VB_SLOT_GROUPS_MASK: u64 = ((1u64 << TOTAL_VERTEX_BUFFERS) - 1) << VB_SLOT_GROUP_BASE;

/// Tracker group for the render-target registers read by [`RtRegisters::read`]
/// (`rt_color_state`, `rt_depth_stencil_state`, `rt_control`,
/// `rt_depth_stencil_size`, `rt_depth_stencil_enable`), kept separate from
/// [`RENDER_TARGET_STATE_INDEX`] (`rt_layer` / res-scale / shader layer-write
/// invalidations) so unchanged RT registers skip [`RtRegisters::read`].
const RT_REGISTERS_GROUP: usize = VB_SLOT_GROUP_BASE + TOTAL_VERTEX_BUFFERS;
/// Bitmask of [`RT_REGISTERS_GROUP`].
const RT_REGISTERS_GROUP_MASK: u64 = 1u64 << RT_REGISTERS_GROUP;

/// Tracker group for rare shader stages (`shader_state[0, 2, 3, 4]`) and Ampere
/// mesh-shader registers (`mesh_control`, `mesh_shader_a/b`, `mesh_init_shader`)
/// so VS/FS-only shader switches skip reading those registers when unchanged.
const RARE_SHADER_GROUP: usize = RT_REGISTERS_GROUP + 1;
/// Bitmask of [`RARE_SHADER_GROUP`].
const RARE_SHADER_GROUP_MASK: u64 = 1u64 << RARE_SHADER_GROUP;

const _: () = assert!(RARE_SHADER_GROUP < 64 && TOTAL_VERTEX_BUFFERS == 16);

/// Per-slot [`FieldRange`] definitions for [`VB_SLOT_GROUP_BASE`]..`+16`.
const VB_SLOT_FIELD_RANGES: [[FieldRange; 4]; TOTAL_VERTEX_BUFFERS] = {
    let mut arr = [[FieldRange { offset: 0, size: 0 }; 4]; TOTAL_VERTEX_BUFFERS];
    let mut slot = 0;
    while slot < TOTAL_VERTEX_BUFFERS {
        arr[slot] = [
            FieldRange {
                offset: offset_of!(ThreedClassState, vertex_buffer_instanced)
                    + slot * size_of::<crate::engine::types::Boolean32>(),
                size: size_of::<crate::engine::types::Boolean32>(),
            },
            FieldRange {
                offset: offset_of!(ThreedClassState, vertex_buffer_state)
                    + slot * size_of::<VertexBufferState>(),
                size: size_of::<VertexBufferState>(),
            },
            FieldRange {
                offset: offset_of!(ThreedClassState, vertex_buffer_end_address)
                    + slot * size_of::<GpuVa>(),
                size: size_of::<GpuVa>(),
            },
            FieldRange {
                offset: offset_of!(ThreedClassState, vertex_buffer_size)
                    + slot * size_of::<GpuVa>(),
                size: size_of::<GpuVa>(),
            },
        ];
        slot += 1;
    }
    arr
};

// Bits of `StateUpdater::host_synced`, for the state that is only sent to the host pipeline
// when it differs from what was last sent.
const SYNC_BLEND: u16 = 1 << 0;
const SYNC_COLOR_MASK: u16 = 1 << 1;
const SYNC_DEPTH_TEST: u16 = 1 << 2;
const SYNC_DEPTH_MODE: u16 = 1 << 3;
const SYNC_STENCIL: u16 = 1 << 4;
const SYNC_FACE_CULL: u16 = 1 << 5;
const SYNC_FRONT_FACE: u16 = 1 << 6;
const SYNC_VIEWPORTS: u16 = 1 << 7;
const SYNC_SCISSORS: u16 = 1 << 8;
const SYNC_USER_CLIP: u16 = 1 << 9;
const SYNC_VERTEX_ATTRIBS: u16 = 1 << 10;

/// Short diagnostic labels for the 28 state groups (matches registration order).
const STATE_GROUP_NAMES: [&str; STATE_GROUP_COUNT] = [
    "VB",
    "VAttrib",
    "Blend",
    "Face",
    "Stencil",
    "Depth",
    "Tess",
    "Viewport",
    "LogicOp",
    "DepthClamp",
    "PolyMode",
    "DepthBias",
    "PrimRst",
    "Line",
    "RtMask",
    "Rast",
    "Scissor",
    "TF",
    "Clip",
    "AlphaTest",
    "SampPool",
    "TexPool",
    "Point",
    "IB",
    "MSAA",
    "EarlyZ",
    "Shader",
    "RT",
];

/// Whether per-group state updater diagnostics are enabled (`RYUJINX_DIAG_STATS=1`).
fn diag_groups_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RYUJINX_DIAG_STATS").is_some())
}

/// How draws found their render targets, with `RYUJINX_DIAG_STATS=1`.
#[derive(Default)]
struct RtDiag {
    /// Setups found in [`RtPassCache`], and those of them that were already set.
    hits: u64,
    bound_hits: u64,
    hit_ns: u64,
    /// Time of hits spent on loading guest memory.
    hit_sync_ns: u64,
    misses: u64,
    miss_ns: u64,
    /// Hashes of all setups that missed so far.
    seen: std::collections::HashSet<u64>,
    /// Misses for a setup that had missed before. Compare with what [`RtPassCache`]
    /// counts and with `incomplete` to tell why it was not found.
    repeated_misses: u64,
    /// Misses that could not be cached because a render target was not found.
    incomplete: u64,
    /// Time of misses spent on setting the textures, and on what depends on them.
    miss_set_ns: u64,
    miss_finish_ns: u64,
    /// Lookups in the texture cache.
    lookups: u64,
    lookup_ns: u64,
    /// Those that took more than 100 us.
    slow_lookups: u64,
    slow_lookup_ns: u64,
}

impl RtDiag {
    fn elapsed_ns(start: std::time::Instant) -> u64 {
        u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX)
    }

    fn add_lookup(&mut self, start: Option<std::time::Instant>) {
        let Some(start) = start else {
            return;
        };
        let ns = Self::elapsed_ns(start);
        self.lookups += 1;
        self.lookup_ns += ns;
        if ns > 100_000 {
            self.slow_lookups += 1;
            self.slow_lookup_ns += ns;
        }
    }
}

/// How often vertex buffers had to be set, with `RYUJINX_DIAG_STATS=1`.
#[derive(Default)]
struct VbDiag {
    /// Enabled slots looked at, and those that changed.
    slots: u64,
    changed: u64,
    changed_ns: u64,
}

/// Breakdown of `update_shader_state` (`g26`) hits/misses under `RYUJINX_DIAG_STATS=1`.
#[derive(Default)]
struct ShaderDiag {
    sample_calls: u64,
    top_hit: u64,
    same_spec_hit: u64,
    mru_hit: u64,
    direct_hit: u64,
    set_hit: u64,
    va_hit: u64,
    resolve_used: u64,
    compile: u64,
    /// Pool states that were replaced by others in [`ProgramLookupCache`].
    pool_evict: u64,
    clear_all: u64,
    lookup_ns: u64,
    tex_ns: u64,
    buf_ns: u64,
    host_ns: u64,
}

/// Vertex buffers larger than this size will be clamped to the mapped size.
/// (C# `StateUpdater.VertexBufferSizeToMappedSizeThreshold`, 256 MB.)
const VERTEX_BUFFER_SIZE_TO_MAPPED_SIZE_THRESHOLD: u64 = 256 * 1024 * 1024;

// ---------------------------------------------------------------------------
// Dependency bundle
// ---------------------------------------------------------------------------

/// The channel/context resources a state update needs, threaded per call.
///
/// In C# these are reached through the `GpuContext`/`GpuChannel` references
/// the `StateUpdater` captures at construction; this port passes them
/// explicitly, matching the crate convention.
pub struct StateUpdaterDeps<'a, R: Renderer + 'static> {
    /// Shared GPU context (renderer pipeline, capabilities, graphics config).
    pub context: &'a Arc<GpuContext<R>>,
    /// The channel's GPU memory manager (C# `_channel.MemoryManager`). Held as
    /// an `Arc` reference because shader translation shares it.
    pub memory_manager: &'a Arc<MemoryManager>,
    /// The physical memory the channel translates into (C#
    /// `memoryManager.Physical`); pool creation inside the pool caches keeps
    /// an owning reference.
    pub physical_memory: &'a Arc<PhysicalMemory>,
    /// The channel's buffer manager (C# `_channel.BufferManager`).
    pub buffer_manager: &'a mut BufferManager,
    /// The buffer cache backing the buffer manager's bindings.
    pub buffer_cache: &'a mut BufferCache,
    /// The channel's texture manager (C# `_channel.TextureManager`).
    pub texture_manager: &'a mut TextureManager<R>,
    /// The texture cache render targets are resolved against
    /// (C# `memoryManager.Physical.TextureCache`).
    pub texture_cache: &'a mut TextureCache<R>,
    /// The channel's texture pool cache, which binding commits resolve the
    /// guest-programmed texture pool from (C# `TextureManager`'s
    /// `_texturePoolCache`).
    pub texture_pool_cache: &'a mut TexturePoolCache<R>,
    /// The channel's sampler pool cache (C# `TextureManager`'s
    /// `_samplerPoolCache`; same role as
    /// [`Self::texture_pool_cache`]).
    pub sampler_pool_cache: &'a mut SamplerPoolCache<R>,
    /// The shader cache (C# `memoryManager.Physical.ShaderCache`).
    pub shader_cache: &'a mut ShaderCache<R>,
    /// The support buffer updater (C# `_context.SupportBufferUpdater`).
    pub support_buffer_updater: &'a mut SupportBufferUpdater,
    /// Journal of engine writes that `buffer_cache` has not been searched for.
    pub guest_writes: &'a GuestWriteJournal,
}

impl<R: Renderer + 'static> StateUpdaterDeps<'_, R> {
    /// Makes sure that a BDA page table which lacks addresses for the memory of a texture
    /// that is gone is synchronized by the next draw or dispatch to use it, see
    /// [`BufferCache::check_excluded_bl_ranges`].
    #[inline]
    pub(crate) fn check_excluded_bl_ranges(&mut self) {
        let texture_cache = &*self.texture_cache;
        self.buffer_cache
            .check_excluded_bl_ranges(texture_cache.large_block_linear_generation(), || {
                texture_cache.collect_large_block_linear_pa_ranges()
            });
    }
}

// ---------------------------------------------------------------------------
// StateUpdater
// ---------------------------------------------------------------------------

/// Associativity of [`StateUpdater::rt_color_cache`] and [`StateUpdater::rt_ds_cache`].
const RT_LOOKUP_WAYS: usize = 4;
/// Number of 4-way sets in the per-channel color render-target lookup cache (`512 x 4 = 2048`).
const RT_COLOR_CACHE_SETS: usize = 512;
/// Number of 4-way sets in the per-channel depth-stencil lookup cache (`512 x 4 = 2048`).
const RT_DS_CACHE_SETS: usize = 512;

/// Heap-allocates a fixed-size boxed array initialized to `None` without
/// staging a large array on the stack.
fn boxed_none_array<T, const N: usize>() -> Box<[Option<T>; N]> {
    boxed_array_with(|| None)
}

fn boxed_array_with<T, const N: usize>(init: impl FnMut() -> T) -> Box<[T; N]> {
    let mut vec = Vec::with_capacity(N);
    vec.resize_with(N, init);
    let Ok(boxed) = vec.into_boxed_slice().try_into() else {
        unreachable!("vec length matches N");
    };
    boxed
}

/// Full register key for a color render-target lookup in [`StateUpdater`].
#[derive(Clone, Copy, PartialEq, Eq)]
struct RtColorLookupKey {
    gpu_address: u64,
    resolved_width: i32,
    height: i32,
    depth: i32,
    format_raw: u32,
    layout_packed: u32,
    layer_size: i32,
    layered: bool,
    fixed_layer: i32,
    samples_in_x: i32,
    samples_in_y: i32,
}

/// Full register key for a depth-stencil render-target lookup in [`StateUpdater`].
#[derive(Clone, Copy, PartialEq, Eq)]
struct RtDsLookupKey {
    gpu_address: u64,
    resolved_width: i32,
    height: i32,
    depth: u16,
    ds_is_layered: bool,
    format_raw: u32,
    layout_packed: u32,
    ds_layer_size: i32,
    layered: bool,
    fixed_layer: i32,
    samples_in_x: i32,
    samples_in_y: i32,
}

/// A render target that was found for `key`, in a direct-mapped cache of [`StateUpdater`].
struct RtLookup<K, R: Renderer + 'static> {
    key: K,
    texture: Arc<Texture<R>>,
    /// Invalidated sequence number of `texture` when it was looked up.
    sequence: i32,
    /// [`MemoryManager::remap_generation`] that `slice_va` was last checked at.
    validated_remap_gen: u64,
    /// GPU virtual address of the bound slice.
    slice_va: u64,
    /// What `slice_va` was mapped to before `texture` was looked up.
    slice_pa: u64,
}

impl<K: PartialEq, R: Renderer + 'static> RtLookup<K, R> {
    /// Returns the texture and its `slice_pa` if looking `key` up again would find the
    /// same one. `remap_gen` has to be from before the call.
    fn find(
        &mut self,
        key: &K,
        remap_gen: u64,
        memory_manager: &MemoryManager,
    ) -> Option<(Arc<Texture<R>>, u64)> {
        if self.key != *key
            || self.texture.is_disposed()
            || self.texture.invalidated_sequence() != self.sequence
        {
            return None;
        }
        if self.validated_remap_gen != remap_gen {
            let texture = Some(&*self.texture);
            if !is_rt_mapping_unchanged(memory_manager, self.slice_va, self.slice_pa, texture) {
                return None;
            }
            self.validated_remap_gen = remap_gen;
        }
        Some((Arc::clone(&self.texture), self.slice_pa))
    }
}

/// Probes a 4-way MRU render-target lookup set, rotating a matching way to way 0.
#[inline]
fn find_rt_lookup_way<K: PartialEq, R: Renderer + 'static>(
    set: &mut [Option<RtLookup<K, R>>; RT_LOOKUP_WAYS],
    key: &K,
    remap_gen: u64,
    memory_manager: &MemoryManager,
) -> Option<(Arc<Texture<R>>, u64)> {
    for way in 0..RT_LOOKUP_WAYS {
        if let Some(found) = set[way]
            .as_mut()
            .and_then(|entry| entry.find(key, remap_gen, memory_manager))
        {
            if way != 0 {
                set[..=way].rotate_right(1);
            }
            return Some(found);
        }
    }
    None
}

/// Inserts `entry` into way 0 of a 4-way MRU render-target lookup set, replacing
/// an existing matching key or an empty slot before evicting way 3 (LRU).
#[inline]
fn insert_rt_lookup_way<K: PartialEq, R: Renderer + 'static>(
    set: &mut [Option<RtLookup<K, R>>; RT_LOOKUP_WAYS],
    entry: RtLookup<K, R>,
) {
    let replace = set
        .iter()
        .position(|slot| slot.as_ref().is_none_or(|e| e.key == entry.key))
        .unwrap_or(RT_LOOKUP_WAYS - 1);
    if replace != 0 {
        set[..=replace].rotate_right(1);
    }
    set[0] = Some(entry);
}

/// Empties the ways of a render-target lookup set whose texture was disposed.
fn remove_disposed_rt_lookups<K, R: Renderer + 'static>(
    set: &mut [Option<RtLookup<K, R>>; RT_LOOKUP_WAYS],
) {
    for way in set {
        if way
            .as_ref()
            .is_some_and(|entry| entry.texture.is_disposed())
        {
            *way = None;
        }
    }
}

/// Whether a render target slice at `va` is still mapped to `pa`, and `texture`, which
/// was found there, still covers the same memory.
///
/// Unmapping any page of a texture invalidates it, so comparing the first page is enough
/// for those that are mapped completely. Pages that get mapped for the first time do not
/// invalidate anything.
fn is_rt_mapping_unchanged<R: Renderer + 'static>(
    memory_manager: &MemoryManager,
    va: u64,
    pa: u64,
    texture: Option<&Texture<R>>,
) -> bool {
    memory_manager.translate(va) == pa
        && texture.is_none_or(|texture| {
            !texture.changed_mapping()
                && (!texture.is_partially_mapped()
                    || (texture.info().gpu_address == va
                        && texture.is_va_mapping_unchanged(memory_manager)))
        })
}

/// Number of sets in the render-target pass cache.
const RT_PASS_CACHE_SETS: usize = 128;
/// Associativity of [`RtPassCache`]. The tags of a set take up two cache lines.
const RT_PASS_CACHE_WAYS: usize = 32;
/// Number of render target setups remembered by [`StateUpdater`] (`128 × 32 = 4096`).
///
/// Games go through more of them than those of a single frame: `s2_mkw` updates a few
/// of its hundreds of light probes and shadow map layers per frame, in turns. Whatever
/// goes around in circles like that has to fit as a whole, or else the least recently
/// used setup is always the one that is needed next.
const RT_PASS_CACHE_LEN: usize = RT_PASS_CACHE_SETS * RT_PASS_CACHE_WAYS;

/// Number of frames over which [`StateUpdater::sweep_render_targets`] goes through all
/// sets of the render target caches.
const RT_SWEEP_STEPS: usize = 64;

const _: () = assert!(
    RT_PASS_CACHE_SETS % RT_SWEEP_STEPS == 0
        && RT_COLOR_CACHE_SETS % RT_SWEEP_STEPS == 0
        && RT_DS_CACHE_SETS % RT_SWEEP_STEPS == 0
);

/// Bit in `RtPassKey::packed_flags` indicating a layered pass.
const RT_PASS_FLAG_LAYERED: u32 = 1 << 16;
/// Bit in `RtPassKey::packed_flags` indicating depth-stencil is enabled.
const RT_PASS_FLAG_DS_ENABLE: u32 = 1 << 17;

/// Packs `fixed_layer`, `layered`, `ds_enable`, and `msaa_mode` into a single `u32`.
#[inline]
const fn pack_rt_pass_flags(
    fixed_layer: i32,
    layered: bool,
    ds_enable: bool,
    msaa_mode: TextureMsaaMode,
) -> u32 {
    let msaa_bits = match msaa_mode {
        TextureMsaaMode::Ms1x1 => 0u32,
        TextureMsaaMode::Ms2x1 => 1,
        TextureMsaaMode::Ms2x2 => 2,
        TextureMsaaMode::Ms4x2 => 3,
        TextureMsaaMode::Ms4x4 => 4,
    };
    ((fixed_layer as u32) & 0xFFFF)
        | if layered { RT_PASS_FLAG_LAYERED } else { 0 }
        | if ds_enable { RT_PASS_FLAG_DS_ENABLE } else { 0 }
        | (msaa_bits << 18)
}

/// The raw depth-stencil target registers.
#[derive(Clone, Copy, PartialEq, Eq)]
struct RtDepthStencilRegisters {
    address: GpuVa,
    format_raw: u32,
    memory_layout: u32,
    layer_size: i32,
    size: Size3D,
}

/// All registers that the render targets of draws are described by.
#[derive(Clone, Copy)]
struct RtRegisters {
    control: RtControl,
    /// Those of the output slots that are in use, all zero for the others.
    colors: [RtColorRegisters; TOTAL_RENDER_TARGETS],
    /// `None` if the depth-stencil target is disabled.
    depth_stencil: Option<RtDepthStencilRegisters>,
}

impl RtRegisters {
    fn read(state: &State) -> Self {
        let control = state.field::<RtControl>(offset_of!(ThreedClassState, rt_control));
        let mut registers = Self {
            control,
            colors: [RtColorRegisters::default(); TOTAL_RENDER_TARGETS],
            depth_stencil: read_bool(state, offset_of!(ThreedClassState, rt_depth_stencil_enable))
                .then(|| read_rt_depth_stencil_registers(state)),
        };
        let count = registers.count();
        for (index, color) in registers.colors[..count].iter_mut().enumerate() {
            let rt_index = control.unpack_permutation_index(index as i32) as usize;
            *color = read_rt_color_registers(state, rt_index);
        }
        registers
    }

    /// Number of output slots that are in use.
    #[inline]
    fn count(&self) -> usize {
        (self.control.unpack_count() as usize).min(TOTAL_RENDER_TARGETS)
    }

    /// The raw formats of the enabled output slots, zero for the others.
    fn color_formats(&self) -> [u32; TOTAL_RENDER_TARGETS] {
        self.colors.map(|color| {
            if is_rt_enabled_raw(color.format_raw, color.width_or_stride) {
                color.format_raw
            } else {
                0
            }
        })
    }

    #[inline]
    fn matches(&self, other: &Self) -> bool {
        let count = self.count();
        self.control == other.control
            && self.depth_stencil == other.depth_stencil
            && self.colors[..count] == other.colors[..count]
    }

    /// Minimum explicit block-linear width across active color and depth-stencil
    /// render targets, or `0` if any active target had `width_or_stride <= 0`.
    #[inline]
    fn min_explicit_width(&self) -> i32 {
        let mut min_w = i32::MAX;
        let count = self.count();
        for regs in &self.colors[..count] {
            if is_rt_enabled_raw(regs.format_raw, regs.width_or_stride) {
                if regs.memory_layout.unpack_is_linear() {
                    continue;
                }
                if regs.width_or_stride <= 0 {
                    return 0;
                }
                min_w = min_w.min(regs.width_or_stride);
            }
        }
        if let Some(ds) = &self.depth_stencil {
            if ds.size.width <= 0 {
                return 0;
            }
            min_w = min_w.min(ds.size.width);
        }
        min_w
    }
}

/// Snapshot of all state that affects the BDA page table for a graphics draw
/// (matching `ComputeClass`'s `BdaSyncKey`), allowing clean consecutive BDA
/// draws on the same channel to skip `sync_bda_page_table` in O(1) and only
/// run `synchronize_bda_buffers` when `has_pending_bda_sync` is true.
#[derive(Clone, Copy, PartialEq, Eq)]
struct BdaSyncKey {
    cache_id: u64,
    remap_gen: u64,
    buf_gen: u64,
    backing_gen: u64,
    eviction_gen: u64,
    delta_cursor: u64,
    tex_gen_bucket: u64,
    frame_bucket: u64,
    divergence_gen: u64,
    bda_evict_gen: u64,
    hole_slab_dirty_gen: u64,
    bl_range_removed_gen: u64,
}

impl BdaSyncKey {
    #[inline]
    fn capture<R: Renderer>(deps: &StateUpdaterDeps<'_, R>) -> Self {
        Self {
            cache_id: deps.buffer_cache.id(),
            remap_gen: deps.memory_manager.remap_generation(),
            buf_gen: deps.buffer_cache.generation(),
            backing_gen: deps.buffer_cache.backing_generation(),
            eviction_gen: deps.buffer_cache.eviction_generation(),
            delta_cursor: deps.buffer_cache.physical_delta_cursor(),
            // Matches `TEX_EVICT_GEN_INTERVAL = 64` so single block-linear
            // texture changes do not trigger full page-table sync checks, unless
            // the page table needs them (`bl_range_removed_gen`).
            tex_gen_bucket: deps.texture_cache.large_block_linear_generation() >> 6,
            frame_bucket: deps.context.frame_number() >> 6,
            divergence_gen: crate::memory::buffer::global_gpu_divergence_gen(),
            bda_evict_gen: deps.support_buffer_updater.bda_evict_generation(),
            hole_slab_dirty_gen: crate::memory::bda_page_table::linux_hole_slab_dirty_gen(),
            bl_range_removed_gen: crate::memory::bda_page_table::bl_range_removed_gen(),
        }
    }
}

/// Everything besides the registers in [`RtRegisters`] that decides which textures the
/// render targets of a draw are, and what has to be done for them.
#[derive(Clone, Copy, PartialEq, Eq)]
struct RtConditions {
    /// See [`pack_rt_pass_flags`].
    packed_flags: u32,
    /// Bits of the resolution scale.
    res_scale: u32,
    size_hint_width: i32,
    /// Textures are marked as used once per frame.
    frame: u64,
    remap_gen: u64,
    /// The [`global_texture_invalidate_gen`] from before the textures were looked at.
    invalidate_gen: u64,
}

/// What the bound [`RtPass`] was set from. As long as that stays the same, there is
/// nothing to do for the render targets but to load what the guest wrote to them.
struct ActiveRtPass {
    registers: RtRegisters,
    conditions: RtConditions,
    /// `StateUpdater::rt_reg_gen` at which `registers` was read, letting
    /// unchanged RT draws skip copying and comparing `RtRegisters`.
    rt_reg_gen: u64,
    /// Minimum explicit block-linear width across active color/DS targets (`0` if any
    /// target had `width_or_stride <= 0`), allowing `keep_active_rt_pass` to ignore
    /// scissor-driven `size_hint_width` changes when `min_explicit_width >= size_hint_width`.
    min_explicit_width: i32,
    /// The [`global_texture_cpu_dirty_gen`] that all of its textures are synchronized with,
    /// or `None` if they have to be synchronized for every draw.
    synced_dirty_gen: Option<u64>,
}

/// Compact GOB-resolved color render-target key for one output slot in [`RtPassKey`].
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct RtColorPassKey {
    address: u64,
    /// Exact stride when `memory_layout` is linear, or GOB-resolved width
    /// (`get_minimum_width_in_gob`) when block-linear.
    resolved_width_or_stride: i32,
    height: i32,
    format_raw: u32,
    memory_layout: u32,
    depth: i32,
    layer_size: i32,
}

/// Compact GOB-resolved depth-stencil key in [`RtPassKey`].
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct RtDsPassKey {
    address: u64,
    resolved_width: i32,
    height: i32,
    format_raw: u32,
    memory_layout: u32,
    layer_size: i32,
    depth: u16,
    /// Masked to bit 0 (`Size3D::unpack_is_layered`).
    ds_flags: u16,
}

/// Everything the render targets of a draw are looked up from, using
/// GOB-resolved widths so scissor changes that resolve to the same GOB width
/// continue hitting the cache.
#[derive(Clone, Copy, PartialEq, Eq)]
struct RtPassKey {
    /// GOB-resolved keys of the enabled output slots, all zero for disabled/unused slots.
    colors: [RtColorPassKey; TOTAL_RENDER_TARGETS],
    /// GOB-resolved key of the depth-stencil target (all zero when disabled).
    depth_stencil: RtDsPassKey,
    rt_control: RtControl,
    /// Bits of the resolution scale.
    res_scale: u32,
    /// Packed `fixed_layer`, `layered`, `ds_enable`, and `msaa_mode`.
    packed_flags: u32,
}

impl RtPassKey {
    /// Computes a non-zero 64-bit hash over the active slots and scalar fields.
    #[inline]
    fn fast_hash(&self) -> u64 {
        const K1: u64 = 0x9E37_79B9_7F4A_7C15;
        const K2: u64 = 0xBF58_476D_1CE4_E5B9;

        let mut h = (u64::from(self.rt_control.packed) | (u64::from(self.packed_flags) << 32))
            .wrapping_mul(K1)
            ^ u64::from(self.res_scale).wrapping_mul(K2);

        let count = (self.rt_control.unpack_count() as usize).min(TOTAL_RENDER_TARGETS);
        for c in &self.colors[..count] {
            if c.format_raw != 0 {
                let w0 = c.address.rotate_right(12) ^ c.address;
                let w1 = u64::from(c.resolved_width_or_stride as u32)
                    | (u64::from(c.height as u32) << 32);
                let w2 = u64::from(c.format_raw) | (u64::from(c.memory_layout) << 32);
                let w3 = u64::from(c.depth as u32) | (u64::from(c.layer_size as u32) << 32);
                h = (h ^ w0).wrapping_mul(K1);
                h = (h ^ w1).wrapping_mul(K2);
                h = (h ^ w2 ^ w3.rotate_left(23)).wrapping_mul(K1);
            }
        }

        if (self.packed_flags & RT_PASS_FLAG_DS_ENABLE) != 0 {
            let d = &self.depth_stencil;
            let w0 = d.address.rotate_right(12) ^ d.address;
            let w1 = u64::from(d.resolved_width as u32) | (u64::from(d.height as u32) << 32);
            let w2 = u64::from(d.format_raw) | (u64::from(d.memory_layout) << 32);
            let w3 = u64::from(d.layer_size as u32)
                | (u64::from(d.depth) << 32)
                | (u64::from(d.ds_flags) << 48);
            h = (h ^ w0).wrapping_mul(K2);
            h = (h ^ w1).wrapping_mul(K1);
            h = (h ^ w2 ^ w3.rotate_left(19)).wrapping_mul(K2);
        }

        h ^= h >> 30;
        h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= h >> 27;
        h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
        h ^= h >> 31;
        // Reserve 0 as the empty-slot tag sentinel.
        if h == 0 { 1 } else { h }
    }

    /// Compares scalar fields, active depth-stencil, and active color slots `0..count`.
    #[inline]
    fn matches(&self, other: &Self) -> bool {
        if self.rt_control != other.rt_control
            || self.packed_flags != other.packed_flags
            || self.res_scale != other.res_scale
        {
            return false;
        }
        if (self.packed_flags & RT_PASS_FLAG_DS_ENABLE) != 0
            && self.depth_stencil != other.depth_stencil
        {
            return false;
        }
        let count = (self.rt_control.unpack_count() as usize).min(TOTAL_RENDER_TARGETS);
        self.colors[..count] == other.colors[..count]
    }
}

/// A render target and its invalidated sequence number when it was looked up.
type RtPassTexture<R> = (Arc<Texture<R>>, i32);

/// Slice address of the slots that an [`RtPass`] does not use. It is never mapped.
const NO_RT_SLICE_VA: u64 = u64::MAX;

/// The render targets found for an [`RtPassKey`], along with precomputed
/// metadata so cache hits skip register re-decoding and lock acquisitions.
struct RtPass<R: Renderer + 'static> {
    key: RtPassKey,
    colors: [Option<RtPassTexture<R>>; TOTAL_RENDER_TARGETS],
    depth_stencil: Option<RtPassTexture<R>>,
    /// [`MemoryManager::remap_generation`] that the slice addresses below were last
    /// checked at. Most remaps concern other memory, and do not invalidate the pass.
    validated_remap_gen: u64,
    /// GPU virtual address of the bound slice of each enabled output slot, also of those
    /// that are not mapped, or [`NO_RT_SLICE_VA`].
    color_slice_vas: [u64; TOTAL_RENDER_TARGETS],
    /// What `color_slice_vas` were mapped to before the textures were looked up.
    color_slice_pas: [u64; TOTAL_RENDER_TARGETS],
    ds_slice_va: u64,
    ds_slice_pa: u64,
    /// Raw `ColorFormat` per output slot (`0` for disabled/unused slots).
    rt_color_formats: [u32; TOTAL_RENDER_TARGETS],
    clip_region_width: i32,
    clip_region_height: i32,
    rt_no_alpha_mask: u32,
    /// Settled render-target scale for this pass (including `1.0` for unscaled
    /// `Undesired`/`Blacklisted` passes under `res_scale != 1.0`), or `f32::NAN`
    /// if a transient scale promotion is still pending.
    expected_scale: f32,
    /// Bitmask of enabled output slots whose color format is floating-point
    /// (for `update_blend_zero_mask` without re-decoding RT registers).
    rt_float_mask: u8,
    /// Bitmask of enabled output slots whose resolved texture format is BGR
    /// (for `set_render_target_is_bgra` without locking `Texture::state`).
    rt_bgra_mask: u8,
    /// [`global_texture_cpu_dirty_gen`] at which [`Self::synchronize`] last confirmed
    /// all render targets clean (with no pending deferred copies or active alias
    /// copy links), or `None`.
    last_synced_dirty_gen: Option<u64>,
}

impl<R: Renderer + 'static> RtPass<R> {
    fn textures(&self) -> impl Iterator<Item = &Arc<Texture<R>>> {
        self.colors
            .iter()
            .chain([&self.depth_stencil])
            .flatten()
            .map(|(texture, _)| texture)
    }

    /// Whether any render target in this pass has active GPU-to-GPU alias copy
    /// links or pending deferred slice copies (which do not bump
    /// [`global_texture_cpu_dirty_gen`]).
    #[inline]
    fn has_copy_links_or_deferred(&self) -> bool {
        self.textures()
            .any(|texture| texture.has_copy_links_fast() || texture.has_deferred_copies())
    }

    /// Loads what the guest wrote to the render targets. Returns the
    /// [`global_texture_cpu_dirty_gen`] up to which nothing is left to load, or
    /// `None` if any target still needs synchronization or has active alias
    /// copy links.
    fn synchronize(&self) -> Option<u64> {
        // From before looking at them, so that later writes advance it again.
        let dirty_gen = global_texture_cpu_dirty_gen();
        let mut is_clean = true;
        for texture in self.textures() {
            texture.synchronize_memory();
            // Copies are repeated for as long as their source is bound, and
            // copy-linked targets can receive GPU-to-GPU alias flushes without
            // bumping `global_texture_cpu_dirty_gen`.
            is_clean &= !texture.needs_synchronize()
                && !texture.has_copy_links_fast()
                && !texture.has_deferred_copies();
        }
        is_clean.then_some(dirty_gen)
    }

    /// Whether all render targets have the scale `scale`, which is the one that the pass
    /// was set with.
    fn is_settled(&self, scale: f32) -> bool {
        scale == self.expected_scale
            && self
                .textures()
                .all(|texture| texture.scale_factor() == scale)
    }

    /// Whether looking the render targets up again would find the same textures.
    fn is_valid(&self) -> bool {
        self.colors
            .iter()
            .chain([&self.depth_stencil])
            .flatten()
            .all(|(texture, sequence)| {
                !texture.is_disposed() && texture.invalidated_sequence() == *sequence
            })
    }

    /// Whether the render targets, including those that were not mapped, are still
    /// mapped to the same memory. `remap_gen` has to be from before the call, and is
    /// remembered so that nothing has to be translated until the next remap.
    fn revalidate_mappings(&mut self, remap_gen: u64, memory_manager: &MemoryManager) -> bool {
        if self.validated_remap_gen == remap_gen {
            return true;
        }
        let color_slices = self.color_slice_vas.iter().zip(&self.color_slice_pas);
        let is_unchanged = self
            .colors
            .iter()
            .zip(color_slices)
            .chain([(&self.depth_stencil, (&self.ds_slice_va, &self.ds_slice_pa))])
            .all(|(target, (&va, &pa))| {
                let texture = target.as_ref().map(|(texture, _)| &**texture);
                is_rt_mapping_unchanged(memory_manager, va, pa, texture)
            });
        if is_unchanged {
            self.validated_remap_gen = remap_gen;
        }
        is_unchanged
    }
}

/// Tags of the setups in one set of [`RtPassCache`], zero for empty ways.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct RtPassTags([u32; RT_PASS_CACHE_WAYS]);

const _: () = assert!(size_of::<RtPassTags>() == 128, "two cache lines");

impl RtPassTags {
    const EMPTY: Self = Self([0; RT_PASS_CACHE_WAYS]);

    /// Returns a bitmask of the ways that hold `tag`.
    #[inline]
    fn ways_with(&self, tag: u32) -> u32 {
        // Without an early exit, this compiles to a handful of vector instructions.
        self.0.iter().enumerate().fold(0, |ways, (way, &other)| {
            ways | (u32::from(other == tag) << way)
        })
    }
}

/// Set-associative hash-indexed cache of recent render target setups, with
/// [`RT_PASS_CACHE_LEN`] entries that are only allocated once they are needed.
///
/// Setups are checked when they are found, so they outlive everything that only
/// changes what is set on the texture manager, such as a switch to another channel.
struct RtPassCache<R: Renderer + 'static> {
    passes: Box<[Option<Box<RtPass<R>>>]>,
    tags: Box<[RtPassTags]>,
    /// Value of `uses` when each setup was last found or added.
    last_uses: Box<[u64]>,
    /// The slot index that is currently set on the texture manager.
    bound: Option<usize>,
    uses: u64,
    /// Setups that were replaced by others while they were still valid.
    evicted: u64,
    /// Setups that were found, but had a texture that was invalidated or remapped.
    invalidated: u64,
}

impl<R: Renderer + 'static> RtPassCache<R> {
    fn new() -> Self {
        Self {
            passes: (0..RT_PASS_CACHE_LEN).map(|_| None).collect(),
            tags: vec![RtPassTags::EMPTY; RT_PASS_CACHE_SETS].into_boxed_slice(),
            last_uses: vec![0; RT_PASS_CACHE_LEN].into_boxed_slice(),
            bound: None,
            uses: 0,
            evicted: 0,
            invalidated: 0,
        }
    }

    fn clear(&mut self) {
        self.passes.fill_with(|| None);
        self.tags.fill(RtPassTags::EMPTY);
        self.bound = None;
    }

    /// Returns the set for a [`RtPassKey::fast_hash`].
    #[inline]
    const fn set_of(hash: u64) -> usize {
        (hash as usize) & (RT_PASS_CACHE_SETS - 1)
    }

    /// Returns the non-zero tag for a [`RtPassKey::fast_hash`], which shares no bits
    /// with [`Self::set_of`].
    #[inline]
    const fn tag_of(hash: u64) -> u32 {
        (hash >> 32) as u32 | 1
    }

    /// Returns the slot index of the setup for `key`, unless one of its
    /// textures was invalidated or remapped in the meantime.
    fn find(
        &mut self,
        key: &RtPassKey,
        hash: u64,
        remap_gen: u64,
        memory_manager: &MemoryManager,
    ) -> Option<usize> {
        let set = Self::set_of(hash);
        let mut ways = self.tags[set].ways_with(Self::tag_of(hash));
        while ways != 0 {
            let way = ways.trailing_zeros() as usize;
            ways &= ways - 1;
            let index = set * RT_PASS_CACHE_WAYS + way;
            let Some(pass) = self.passes[index].as_mut() else {
                continue;
            };
            if !pass.key.matches(key) {
                continue;
            }
            if !pass.is_valid() || !pass.revalidate_mappings(remap_gen, memory_manager) {
                self.passes[index] = None;
                self.tags[set].0[way] = 0;
                self.invalidated += 1;
                return None;
            }
            self.uses += 1;
            self.last_uses[index] = self.uses;
            return Some(index);
        }
        None
    }

    /// Removes the setups in `set` that have a disposed texture. None may be bound.
    fn remove_disposed(&mut self, set: usize) {
        debug_assert!(self.bound.is_none());
        let base = set * RT_PASS_CACHE_WAYS;
        let passes = &mut self.passes[base..base + RT_PASS_CACHE_WAYS];
        for (pass, tag) in passes.iter_mut().zip(&mut self.tags[set].0) {
            let is_disposed = pass
                .as_ref()
                .is_some_and(|pass| pass.textures().any(|texture| texture.is_disposed()));
            if is_disposed {
                *pass = None;
                *tag = 0;
            }
        }
    }

    /// Adds a setup that [`Self::find`] did not find into its set,
    /// replacing an empty slot or the least recently used way. Returns its index.
    fn insert(&mut self, hash: u64, pass: RtPass<R>) -> usize {
        let set = Self::set_of(hash);
        let base = set * RT_PASS_CACHE_WAYS;
        let empty_ways = self.tags[set].ways_with(0);
        let way = if empty_ways == 0 {
            self.evicted += 1;
            let last_uses = &self.last_uses[base..base + RT_PASS_CACHE_WAYS];
            (0..RT_PASS_CACHE_WAYS)
                .min_by_key(|&way| last_uses[way])
                .unwrap_or(0)
        } else {
            empty_ways.trailing_zeros() as usize
        };
        let index = base + way;
        self.uses += 1;
        self.last_uses[index] = self.uses;
        self.tags[set].0[way] = Self::tag_of(hash);
        match &mut self.passes[index] {
            Some(existing) => **existing = pass,
            empty => *empty = Some(Box::new(pass)),
        }
        index
    }
}

/// Progress of [`StateUpdater::sweep_render_targets`].
#[derive(Default)]
struct RtSweep {
    /// The frame that the last step was taken in.
    frame: u64,
    /// The [`global_texture_invalidate_gen`] from before the first step.
    invalidate_gen: u64,
    /// The next step, zero if all of them are done.
    step: usize,
}

/// Computes the settled `expected_scale` for a cached [`RtPass`].
///
/// Returns `resolved_scale` when it matches `res_scale` or when every bound
/// texture in the pass is `Blacklisted`/`Undesired` (so `scale_needs_updated`
/// is guaranteed `false` while textures remain at `1.0`). Returns `f32::NAN`
/// if a texture is still eligible/scaled at a non-`res_scale` factor so the
/// next draw re-runs scale resolution.
fn compute_pass_expected_scale<R: Renderer + 'static>(
    resolved_scale: f32,
    res_scale: f32,
    colors: &[Option<RtPassTexture<R>>; TOTAL_RENDER_TARGETS],
    depth_stencil: &Option<RtPassTexture<R>>,
) -> f32 {
    if resolved_scale == res_scale {
        return resolved_scale;
    }
    let all_unscaled = colors
        .iter()
        .chain([depth_stencil])
        .flatten()
        .all(|(tex, _)| {
            matches!(
                tex.scale_mode(),
                crate::image::TextureScaleMode::Blacklisted
                    | crate::image::TextureScaleMode::Undesired
            )
        });
    if all_unscaled {
        resolved_scale
    } else {
        f32::NAN
    }
}

/// Number of sets in [`StateUpdater::shader_mru`] (`256 * 2 = 512` entries,
/// heap-boxed, 0 B on stack).
const SHADER_MRU_SETS: usize = 256;

/// Associativity (ways per set) of [`StateUpdater::shader_mru`].
const SHADER_MRU_WAYS: usize = 2;

/// Number of distinct [`GpuChannelPoolState`]s tracked simultaneously in
/// [`ProgramLookupCache`]. One more replaces the least recently used one.
const POOL_STATES_CAPACITY: usize = 16;

/// Number of recently displaced base specialization keys cached ahead of
/// [`ProgramLookupCache::generation_slow_base`] (heap-boxed).
const RECENT_BASE_MRU_LEN: usize = 8;

/// Maps `(vs_va, fs_va, spec_gen, mesh_control)` to a set index in
/// `0..SHADER_MRU_SETS` for O(1) 2-way [`StateUpdater::shader_mru`] lookup.
#[inline]
#[allow(clippy::cast_lossless)]
const fn shader_mru_set(vs_va: u64, fs_va: u64, spec_gen: u64, mesh_control: u32) -> usize {
    const { assert!(SHADER_MRU_SETS == 256) };
    let mut h = (vs_va >> 6).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (fs_va >> 6).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ spec_gen.wrapping_mul(0x94D0_49BB_1331_11EB)
        ^ (mesh_control as u64).wrapping_mul(0x517C_C1B7_2722_0A95);
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    (h >> 56) as usize
}

/// One entry in [`StateUpdater`]'s 512-entry (`256 x 2`) 2-way shader-switch cache.
///
/// Holds recently active shaders displaced from `current_shader` so
/// alternating shader passes move `Arc<CachedShaderProgram>` directly
/// without `program_cache` hashing or atomic `Arc::clone`/`Arc::drop`.
struct ShaderMruEntry {
    addresses: [u64; 6],
    spec_gen: u64,
    mesh_control: u32,
    mesh_regs: (u32, u32, u32),
    ubo_spec_stages: u8,
    program: Arc<CachedShaderProgram>,
}

/// All of the state that graphics programs are specialized for (see
/// [`ShaderSpecializationState::matches_graphics`]). Programs found for equal
/// keys are interchangeable.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct GraphicsSpecKey {
    flags: u32,
    /// `Always` if the alpha test is disabled.
    alpha_test_compare: CompareOp,
    /// Bits of the alpha test reference, zero if the test is disabled.
    alpha_test_reference: u32,
    attribute_types: [u8; 32],
    /// All zero if programs do not depend on them on this host.
    fragment_output_types: [u8; TOTAL_RENDER_TARGETS],
    constant_buffer_use: [u32; SHADER_STAGES],
}

impl GraphicsSpecKey {
    #[inline]
    fn pack_flags(graphics_state: &GpuChannelGraphicsState) -> u32 {
        u32::from(graphics_state.viewport_transform_disable)
            | (u32::from(
                graphics_state.alpha_to_coverage_enable
                    && graphics_state.alpha_to_coverage_dither_enable,
            ) << 1)
            | (u32::from(graphics_state.depth_mode) << 2)
            | (u32::from(graphics_state.alpha_test_enable) << 3)
            | (u32::from(graphics_state.has_constant_buffer_draw_parameters) << 4)
            | (u32::from(graphics_state.has_unaligned_storage_buffer) << 5)
            | (u32::from(graphics_state.dual_source_blend_enable) << 6)
            | (u32::from(graphics_state.y_negate_enabled) << 7)
            | ((graphics_state.tessellation_mode.packed & 0x133) << 8)
            | ((graphics_state.patch_control_points.clamp(1, 32) & 0x3F) << 18)
    }

    fn new(
        capabilities: &Capabilities,
        graphics_state: &GpuChannelGraphicsState,
        cb_use_mask_provider: impl Fn(bool, usize) -> u32,
    ) -> Self {
        let flags = Self::pack_flags(graphics_state);
        let (alpha_test_compare, alpha_test_reference) = if graphics_state.alpha_test_enable {
            (
                graphics_state.alpha_test_compare,
                graphics_state.alpha_test_reference.to_bits(),
            )
        } else {
            (CompareOp::Always, 0)
        };

        Self {
            flags,
            alpha_test_compare,
            alpha_test_reference,
            attribute_types: graphics_state.attribute_types.map(|ty| ty.bits()),
            fragment_output_types: if capabilities.needs_fragment_output_specialization {
                graphics_state.fragment_output_types.map(|ty| ty.bits())
            } else {
                [0; TOTAL_RENDER_TARGETS]
            },
            constant_buffer_use: std::array::from_fn(|stage| cb_use_mask_provider(false, stage)),
        }
    }

    fn new_mesh(
        capabilities: &Capabilities,
        graphics_state: &GpuChannelGraphicsState,
        cb_use_mask_provider: impl Fn(bool, usize) -> u32,
    ) -> Self {
        let mut key = Self::new(capabilities, graphics_state, cb_use_mask_provider);
        key.attribute_types = [0; 32];
        key
    }

    /// Packs [`Self::pack_flags`] together with `pool_idx` (`0..16`) into unused
    /// bits `24..28` of `flags` so programs from up to 16 coexisting
    /// [`GpuChannelPoolState`]s receive distinct spec generations with zero
    /// cache-clear thrashing.
    #[inline]
    fn pack_flags_with_pool(graphics_state: &GpuChannelGraphicsState, pool_idx: u8) -> u32 {
        const { assert!(POOL_STATES_CAPACITY == 16) };
        Self::pack_flags(graphics_state) | ((u32::from(pool_idx) & 0xF) << 24)
    }

    /// The `pool_idx` that [`Self::new_base`] or [`Self::new_mesh_base`] was called with.
    #[inline]
    const fn pool_idx(&self) -> usize {
        ((self.flags >> 24) & 0xF) as usize
    }

    /// UBO-mask-independent variant of [`Self::new`] (`constant_buffer_use = [0; SHADER_STAGES]`)
    /// so programs that do not specialize on constant-buffer enable masks share
    /// one [`ProgramLookupCache`] generation across UBO-mask flips.
    fn new_base(
        capabilities: &Capabilities,
        graphics_state: &GpuChannelGraphicsState,
        pool_idx: u8,
    ) -> Self {
        let mut key = Self::new(capabilities, graphics_state, |_, _| 0);
        key.flags = Self::pack_flags_with_pool(graphics_state, pool_idx);
        key
    }

    /// UBO-mask-independent variant of [`Self::new_mesh`].
    fn new_mesh_base(
        capabilities: &Capabilities,
        graphics_state: &GpuChannelGraphicsState,
        pool_idx: u8,
    ) -> Self {
        let mut key = Self::new_mesh(capabilities, graphics_state, |_, _| 0);
        key.flags = Self::pack_flags_with_pool(graphics_state, pool_idx);
        key
    }

    /// Zero-copy equivalence check against the live specialization state
    /// ignoring `constant_buffer_use` (checked per-program via `ubo_spec_stages`).
    #[inline]
    fn matches_base(
        &self,
        capabilities: &Capabilities,
        graphics_state: &GpuChannelGraphicsState,
        is_mesh: bool,
        pool_idx: u8,
    ) -> bool {
        if self.flags != Self::pack_flags_with_pool(graphics_state, pool_idx) {
            return false;
        }
        if graphics_state.alpha_test_enable
            && (self.alpha_test_compare != graphics_state.alpha_test_compare
                || self.alpha_test_reference != graphics_state.alpha_test_reference.to_bits())
        {
            return false;
        }
        if is_mesh {
            if self.attribute_types != [0; 32] {
                return false;
            }
        } else {
            for (i, &b) in self.attribute_types.iter().enumerate() {
                if b != graphics_state.attribute_types[i].bits() {
                    return false;
                }
            }
        }
        if capabilities.needs_fragment_output_specialization {
            for (i, &b) in self.fragment_output_types.iter().enumerate() {
                if b != graphics_state.fragment_output_types[i].bits() {
                    return false;
                }
            }
        } else if self.fragment_output_types != [0; TOTAL_RENDER_TARGETS] {
            return false;
        }
        true
    }

    /// Zero-copy equivalence check against the live specialization state and
    /// constant-buffer use masks, avoiding constructing a 76-byte
    /// [`GraphicsSpecKey`] on the stack when the active state is unchanged.
    #[cfg(test)]
    #[inline]
    fn matches(
        &self,
        capabilities: &Capabilities,
        graphics_state: &GpuChannelGraphicsState,
        buffer_manager: &BufferManager,
        is_mesh: bool,
    ) -> bool {
        if self.flags != Self::pack_flags(graphics_state) {
            return false;
        }
        if graphics_state.alpha_test_enable
            && (self.alpha_test_compare != graphics_state.alpha_test_compare
                || self.alpha_test_reference != graphics_state.alpha_test_reference.to_bits())
        {
            return false;
        }
        for stage in 0..SHADER_STAGES {
            if self.constant_buffer_use[stage]
                != buffer_manager.get_graphics_uniform_buffer_use_mask(stage)
            {
                return false;
            }
        }
        if is_mesh {
            if self.attribute_types != [0; 32] {
                return false;
            }
        } else {
            for (i, &b) in self.attribute_types.iter().enumerate() {
                if b != graphics_state.attribute_types[i].bits() {
                    return false;
                }
            }
        }
        if capabilities.needs_fragment_output_specialization {
            for (i, &b) in self.fragment_output_types.iter().enumerate() {
                if b != graphics_state.fragment_output_types[i].bits() {
                    return false;
                }
            }
        } else if self.fragment_output_types != [0; TOTAL_RENDER_TARGETS] {
            return false;
        }
        true
    }
}

/// Associativity of [`ProgramSets`].
const PROGRAM_CACHE_WAYS: usize = 4;
/// Number of sets of programs in [`ProgramLookupCache`].
const PROGRAM_CACHE_SETS: usize = 512;
/// Number of sets of Ampere mesh programs in [`ProgramLookupCache`].
const MESH_PROGRAM_CACHE_SETS: usize = 256;
/// Number of 4-way associative sets of specialization states in
/// [`ProgramLookupCache`] (`512 * 4 = 2048` entries, eliminating direct-mapped
/// birthday-paradox generation collisions).
const SPEC_GENERATION_SETS: usize = 512;
/// Associativity of [`ProgramLookupCache::generations`].
const SPEC_GENERATION_WAYS: usize = 4;
/// Total entries in [`ProgramLookupCache::generations`].
const SPEC_GENERATION_CACHE_LEN: usize = SPEC_GENERATION_SETS * SPEC_GENERATION_WAYS;

/// What is looked at first of one set of [`ProgramSets`].
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct ProgramTags {
    /// Hashes of the keys, zero for empty ways.
    hashes: [u64; PROGRAM_CACHE_WAYS],
    /// All ways, starting with the one that was used last.
    by_last_use: [u8; PROGRAM_CACHE_WAYS],
}

const _: () = assert!(size_of::<ProgramTags>() == 64, "a single cache line");

impl ProgramTags {
    const EMPTY: Self = Self {
        hashes: [0; PROGRAM_CACHE_WAYS],
        by_last_use: [0, 1, 2, 3],
    };

    /// Makes `way` the one that was used last.
    #[inline]
    fn touch(&mut self, way: usize) {
        let position = self
            .by_last_use
            .iter()
            .position(|&other| usize::from(other) == way)
            .unwrap_or(0);
        self.by_last_use[..=position].rotate_right(1);
    }
}

/// Extracts the bitmask of graphics stages (`0..SHADER_STAGES`) whose
/// constant-buffer use mask `spec` actually specializes on. Computed once per
/// cached program insertion rather than on every shader switch.
fn extract_ubo_spec_stages(spec: &ShaderSpecializationState) -> u8 {
    let gs = &spec.graphics_state;
    if gs.alpha_test_enable && gs.alpha_test_reference.is_nan() {
        return (1u8 << SHADER_STAGES) - 1;
    }
    let caps = Capabilities::default();
    let pool = GpuChannelPoolState::new(0, 0, 0);
    let queried = std::cell::Cell::new(0u8);
    let matched = spec.matches_graphics(
        &caps,
        &pool,
        gs,
        true,
        false,
        false,
        false,
        &|_is_compute, stage| {
            if stage < SHADER_STAGES {
                queried.set(queried.get() | (1u8 << stage));
                spec.constant_buffer_use[stage]
            } else {
                0
            }
        },
    );
    if matched {
        queried.get()
    } else {
        (1u8 << SHADER_STAGES) - 1
    }
}

/// Returns `true` when every graphics stage in `ubo_spec_stages` has the same
/// constant-buffer use mask in `program` and `buffer_manager`.
#[inline]
fn ubo_masks_match(
    program: &CachedShaderProgram,
    ubo_spec_stages: u8,
    buffer_manager: &BufferManager,
) -> bool {
    let mut mask = ubo_spec_stages;
    while mask != 0 {
        let stage = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        if program.specialization_state.constant_buffer_use[stage]
            != buffer_manager.get_graphics_uniform_buffer_use_mask(stage)
        {
            return false;
        }
    }
    true
}

/// Returns `true` when two cached programs agree on all UBO enable masks that
/// either specializes on.
#[inline]
fn same_program_ubo_spec(
    a: &CachedShaderProgram,
    a_stages: u8,
    b: &CachedShaderProgram,
    b_stages: u8,
) -> bool {
    if a_stages != b_stages {
        return false;
    }
    let mut mask = a_stages;
    while mask != 0 {
        let stage = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        if a.specialization_state.constant_buffer_use[stage]
            != b.specialization_state.constant_buffer_use[stage]
        {
            return false;
        }
    }
    true
}

/// Number of 4-way associative sets kept for the common VS+FS-only graphics
/// path (`512 * 4 = 2048` entries — eliminates birthday-paradox direct-mapped
/// ping-pong in heavy Ampere scenes while keeping O(1) lookups).
const VS_FS_DIRECT_SETS: usize = 512;
/// Associativity of [`ProgramLookupCache::vs_fs_direct_tags`].
const VS_FS_DIRECT_WAYS: usize = 4;

/// Number of lazily-allocated 4-way associative fast-cache sets for Ampere
/// Task+Mesh pipelines (`64 x 4 = 256` entries).
const MESH_DIRECT_SETS: usize = 64;
/// Associativity of [`ProgramLookupCache::mesh_direct`].
const MESH_DIRECT_WAYS: usize = 4;

/// Number of 4-way associative sets kept for VA-only (generation-independent)
/// VS+FS lookup fallback (`512 * 4 = 2048` entries), avoiding `ShaderCache`
/// probes when unrelated `GraphicsSpecKey` or texture-spec fields change.
const VS_FS_BY_VA_SETS: usize = 512;
/// Associativity of [`ProgramLookupCache::vs_fs_by_va_tags`].
const VS_FS_BY_VA_WAYS: usize = 4;
/// Number of 4-way associative sets kept for VA-only Ampere Task+Mesh fallback.
const MESH_BY_VA_SETS: usize = 256;
/// Associativity of [`ProgramLookupCache::mesh_by_va`].
const MESH_BY_VA_WAYS: usize = 4;

/// Cached VA-only Ampere Task+Mesh program entry.
type MeshVaEntry = Option<(crate::shader::AmpereMeshKey, Arc<CachedShaderProgram>, u8)>;

/// Cached direct-mapped Ampere Task+Mesh program entry.
type MeshDirectEntry = Option<(
    crate::shader::AmpereMeshKey,
    u64,
    Arc<CachedShaderProgram>,
    u8,
)>;

/// Key, specialization state generation, program, and precomputed UBO-spec
/// stage mask of an entry of [`ProgramSets`].
type ProgramEntry<K> = (K, u64, Arc<CachedShaderProgram>, u8);

/// Set-associative cache of programs that replaces the least recently used one of a set.
struct ProgramSets<K> {
    tags: Box<[ProgramTags]>,
    programs: Box<[Option<ProgramEntry<K>>]>,
}

impl<K: Copy + PartialEq> ProgramSets<K> {
    /// `sets` has to be a power of two.
    fn new(sets: usize) -> Self {
        debug_assert!(sets.is_power_of_two());
        Self {
            tags: vec![ProgramTags::EMPTY; sets].into_boxed_slice(),
            programs: vec![None; sets * PROGRAM_CACHE_WAYS].into_boxed_slice(),
        }
    }

    fn clear(&mut self) {
        let sets = self.programs.chunks_exact_mut(PROGRAM_CACHE_WAYS);
        for (tags, programs) in self.tags.iter_mut().zip(sets) {
            if tags.hashes != [0; PROGRAM_CACHE_WAYS] {
                *tags = ProgramTags::EMPTY;
                programs.fill(None);
            }
        }
    }

    /// Returns the set and the tag for `hash`. The tag is never that of an empty way.
    #[inline]
    const fn locate(&self, hash: u64) -> (usize, u64) {
        let set = hash as usize & (self.tags.len() - 1);
        (set, if hash == 0 { 1 } else { hash })
    }

    /// Finds the program and its cached UBO-spec stage mask that were inserted
    /// for the same arguments (for tests without a [`BufferManager`]).
    #[cfg(test)]
    #[inline]
    fn find(
        &mut self,
        hash: u64,
        key: &K,
        generation: u64,
    ) -> Option<(&Arc<CachedShaderProgram>, u8)> {
        let (set, tag) = self.locate(hash);
        let tags = &mut self.tags[set];
        let base = set * PROGRAM_CACHE_WAYS;
        let programs = &self.programs[base..base + PROGRAM_CACHE_WAYS];
        for (way, entry) in programs.iter().enumerate() {
            if tags.hashes[way] != tag {
                continue;
            }
            if let Some((known, known_generation, program, ubo_spec_stages)) = entry {
                if *known_generation == generation && known == key {
                    tags.touch(way);
                    return Some((program, *ubo_spec_stages));
                }
            }
        }
        None
    }

    /// Finds the program and its cached UBO-spec stage mask matching
    /// `(key, generation)` and, whenever `ubo_spec_stages != 0`, matching the
    /// live constant-buffer use masks in `buffer_manager`.
    #[inline]
    fn find_matching(
        &mut self,
        hash: u64,
        key: &K,
        generation: u64,
        buffer_manager: &BufferManager,
    ) -> Option<(&Arc<CachedShaderProgram>, u8)> {
        let (set, tag) = self.locate(hash);
        let tags = &mut self.tags[set];
        let base = set * PROGRAM_CACHE_WAYS;
        let programs = &self.programs[base..base + PROGRAM_CACHE_WAYS];
        for (way, entry) in programs.iter().enumerate() {
            if tags.hashes[way] != tag {
                continue;
            }
            if let Some((known, known_generation, program, ubo_spec_stages)) = entry {
                if *known_generation == generation
                    && known == key
                    && (*ubo_spec_stages == 0
                        || ubo_masks_match(program, *ubo_spec_stages, buffer_manager))
                {
                    tags.touch(way);
                    return Some((program, *ubo_spec_stages));
                }
            }
        }
        None
    }

    /// Adds a program that [`Self::find_matching`] did not find.
    fn insert(&mut self, hash: u64, entry: ProgramEntry<K>) {
        let (set, tag) = self.locate(hash);
        let tags = &mut self.tags[set];
        let base = set * PROGRAM_CACHE_WAYS;
        let way = self.programs[base..base + PROGRAM_CACHE_WAYS]
            .iter()
            .enumerate()
            .find_map(|(w, existing)| {
                if tags.hashes[w] != tag {
                    return None;
                }
                let (known, known_gen, known_prog, known_ubo) = existing.as_ref()?;
                (known == &entry.0
                    && *known_gen == entry.1
                    && same_program_ubo_spec(known_prog, *known_ubo, &entry.2, entry.3))
                .then_some(w)
            })
            .or_else(|| tags.hashes.iter().position(|&other| other == 0))
            .unwrap_or_else(|| usize::from(tags.by_last_use[PROGRAM_CACHE_WAYS - 1]));
        tags.hashes[way] = tag;
        tags.touch(way);
        self.programs[base + way] = Some(entry);
    }
}

/// The graphics programs that were used last, by their addresses and the state
/// they are specialized for. That saves comparing the state with the one of every
/// program that was ever used at the same addresses.
struct ProgramLookupCache {
    /// The state [`Self::generation_for_base`] was last called with.
    current: Option<(GraphicsSpecKey, u64)>,
    /// The [`StateUpdater::base_spec_stamp`] of `current`, zero if it is not known.
    current_stamp: u64,
    /// 8-way MRU of recently displaced `(key, generation, last_stamp)` base
    /// specialization states probed ahead of [`Self::generation_slow_base`],
    /// boxed to keep `StateUpdater` compact.
    recent_base: Box<[Option<(GraphicsSpecKey, u64, u64)>; RECENT_BASE_MRU_LEN]>,
    /// Up to 16 active texture/sampler pool states (`pool_idx: 0..16`), boxed so
    /// [`StateUpdater`] stack size stays compact while alternating descriptor
    /// pools keep `vs_fs_direct` and `shader_mru` warm without clearing.
    pool_states: Box<[Option<GpuChannelPoolState>; POOL_STATES_CAPACITY]>,
    /// Value of `pool_uses` when each slot of `pool_states` was last looked up.
    pool_last_uses: Box<[u64; POOL_STATES_CAPACITY]>,
    pool_uses: u64,
    /// Number of occupied slots in `pool_states` (`0..=16`).
    pool_states_len: u8,
    /// Pool index (`0..16`) active on the most recent `generation_for_base` call.
    last_pool_idx: u8,
    /// 4-way set-associative generations of the most recent states (`512 * 4`).
    generations: Box<[Option<(GraphicsSpecKey, u64)>]>,
    /// Never reused, so programs of forgotten states are not found anymore.
    next_generation: u64,
    /// 512-set 4-way associative fast cache tags `(vertex_b_va, fragment_va, spec_gen)`
    /// for the common VS+FS-only case (`vertex_a == tess_control ==
    /// tess_evaluation == geometry == 0`), stored densely ahead of
    /// `vs_fs_direct_progs` so lookups do not touch `Arc` pointers on miss.
    vs_fs_direct_tags: Box<[[(u64, u64, u64); VS_FS_DIRECT_WAYS]; VS_FS_DIRECT_SETS]>,
    /// Programs + precomputed `ubo_spec_stages` corresponding to `vs_fs_direct_tags`.
    vs_fs_direct_progs:
        Box<[[Option<(Arc<CachedShaderProgram>, u8)>; VS_FS_DIRECT_WAYS]; VS_FS_DIRECT_SETS]>,
    /// 512-set 4-way associative VA-only tags `(vertex_b_va, fragment_va)`
    /// surviving `spec_gen` churn, channel switches (`set_all_dirty`), and
    /// texture-spec mismatches (`!commit.spec_state_matches`) because hits
    /// verify `matches_graphics` directly.
    vs_fs_by_va_tags: Box<[[(u64, u64); VS_FS_BY_VA_WAYS]; VS_FS_BY_VA_SETS]>,
    /// Programs + precomputed `ubo_spec_stages` corresponding to `vs_fs_by_va_tags`.
    vs_fs_by_va_progs:
        Box<[[Option<(Arc<CachedShaderProgram>, u8)>; VS_FS_BY_VA_WAYS]; VS_FS_BY_VA_SETS]>,
    programs: ProgramSets<ShaderAddresses>,
    /// Lazily allocated 64-set 4-way (`256`-entry) fast cache for Ampere Task+Mesh
    /// pipelines so Switch 1 titles incur zero allocation overhead.
    mesh_direct: Option<Box<[[MeshDirectEntry; MESH_DIRECT_WAYS]; MESH_DIRECT_SETS]>>,
    /// Lazily allocated 256-set 4-way VA-only fallback for Ampere Task+Mesh
    /// pipelines so Switch 1 titles incur zero allocation overhead.
    mesh_by_va: Option<Box<[[MeshVaEntry; MESH_BY_VA_WAYS]; MESH_BY_VA_SETS]>>,
    /// Lazily allocated cache for Ampere Task+Mesh pipelines so Switch 1 titles
    /// incur zero allocation overhead.
    mesh_programs: Option<ProgramSets<crate::shader::AmpereMeshKey>>,
}

impl ProgramLookupCache {
    fn new() -> Self {
        Self {
            current: None,
            current_stamp: 0,
            recent_base: Box::new([None; RECENT_BASE_MRU_LEN]),
            pool_states: Box::new([None; POOL_STATES_CAPACITY]),
            pool_last_uses: Box::new([0; POOL_STATES_CAPACITY]),
            pool_uses: 0,
            pool_states_len: 0,
            last_pool_idx: 0,
            generations: vec![None; SPEC_GENERATION_CACHE_LEN].into_boxed_slice(),
            next_generation: 0,
            vs_fs_direct_tags: boxed_array_with(|| [(0, 0, 0); VS_FS_DIRECT_WAYS]),
            vs_fs_direct_progs: boxed_array_with(|| [const { None }; VS_FS_DIRECT_WAYS]),
            vs_fs_by_va_tags: boxed_array_with(|| [(0, 0); VS_FS_BY_VA_WAYS]),
            vs_fs_by_va_progs: boxed_array_with(|| [const { None }; VS_FS_BY_VA_WAYS]),
            programs: ProgramSets::new(PROGRAM_CACHE_SETS),
            mesh_direct: None,
            mesh_by_va: None,
            mesh_programs: None,
        }
    }

    /// Returns the index (`0..16`) of `pool_state` in `pool_states`, and whether it had
    /// to replace the least recently used one there, see [`Self::forget_pool_state`].
    #[inline]
    fn pool_state_index(&mut self, pool_state: GpuChannelPoolState) -> (u8, bool) {
        let len = usize::from(self.pool_states_len);
        let known = self.pool_states[..len]
            .iter()
            .position(|&known| known == Some(pool_state));
        let is_replaced = known.is_none() && len == POOL_STATES_CAPACITY;
        let index = known.unwrap_or_else(|| {
            if is_replaced {
                self.forget_pool_state()
            } else {
                self.pool_states_len += 1;
                len
            }
        });
        self.pool_states[index] = Some(pool_state);
        self.pool_uses += 1;
        self.pool_last_uses[index] = self.pool_uses;
        (index as u8, is_replaced)
    }

    /// Returns the least recently used slot of `pool_states` after forgetting the
    /// generations of the states it was part of, as another pool state would be taken for
    /// it otherwise. Their programs are not found anymore without them, and get replaced
    /// over time. Those of the other pool states are kept.
    #[cold]
    #[inline(never)]
    fn forget_pool_state(&mut self) -> usize {
        let index = (0..POOL_STATES_CAPACITY)
            .min_by_key(|&index| self.pool_last_uses[index])
            .unwrap_or(0);
        if self.current.is_some_and(|(key, _)| key.pool_idx() == index) {
            self.current = None;
            self.current_stamp = 0;
        }
        for slot in &mut *self.recent_base {
            if slot.is_some_and(|(key, ..)| key.pool_idx() == index) {
                *slot = None;
            }
        }
        for slot in &mut *self.generations {
            if slot.is_some_and(|(key, _)| key.pool_idx() == index) {
                *slot = None;
            }
        }
        index
    }

    /// Returns whether `pool_state` matches the most recently active `pool_idx`.
    #[inline]
    fn matches_last_pool_state(&self, pool_state: GpuChannelPoolState) -> bool {
        let idx = usize::from(self.last_pool_idx);
        idx < usize::from(self.pool_states_len) && self.pool_states[idx] == Some(pool_state)
    }

    /// Clears generation-keyed program caches while preserving VA-only fallback
    /// tables (`vs_fs_by_va_*` / `mesh_by_va`), which verify full
    /// `matches_graphics` (including `pool_state` and `graphics_state`) on
    /// every hit.
    fn clear_spec_caches(&mut self) {
        self.current = None;
        self.current_stamp = 0;
        *self.recent_base = [None; RECENT_BASE_MRU_LEN];
        *self.pool_states = [None; POOL_STATES_CAPACITY];
        self.pool_states_len = 0;
        self.last_pool_idx = 0;
        self.generations.fill(None);
        self.vs_fs_direct_tags.fill([(0, 0, 0); VS_FS_DIRECT_WAYS]);
        for ways in &mut *self.vs_fs_direct_progs {
            for slot in ways {
                *slot = None;
            }
        }
        self.programs.clear();
        if let Some(mesh_direct) = &mut self.mesh_direct {
            for ways in &mut **mesh_direct {
                for slot in ways {
                    *slot = None;
                }
            }
        }
        if let Some(mesh_programs) = &mut self.mesh_programs {
            mesh_programs.clear();
        }
    }

    fn clear(&mut self) {
        self.clear_spec_caches();
        self.vs_fs_by_va_tags.fill([(0, 0); VS_FS_BY_VA_WAYS]);
        for ways in &mut *self.vs_fs_by_va_progs {
            for slot in ways {
                *slot = None;
            }
        }
        if let Some(mesh_by_va) = &mut self.mesh_by_va {
            for ways in &mut **mesh_by_va {
                for slot in ways {
                    *slot = None;
                }
            }
        }
    }

    /// Records a displaced `(key, generation, stamp)` entry at MRU way 0 of
    /// `recent_base`, deduplicating by `generation`.
    #[inline]
    fn push_recent_base(&mut self, key: GraphicsSpecKey, generation: u64, stamp: u64) {
        if let Some(pos) = self
            .recent_base
            .iter()
            .position(|slot| slot.is_some_and(|(_, g, _)| g == generation))
        {
            self.recent_base[pos] = Some((key, generation, stamp));
            if pos != 0 {
                self.recent_base[..=pos].rotate_right(1);
            }
            return;
        }
        self.recent_base.rotate_right(1);
        self.recent_base[0] = Some((key, generation, stamp));
    }

    /// Returns the number that stands for the live UBO-mask-independent
    /// specialization state, skipping key construction and hashing when
    /// `self.current` or the 8-way `self.recent_base` MRU matches.
    #[inline]
    fn generation_for_base<R: Renderer + 'static>(
        &mut self,
        stamp: u64,
        capabilities: &Capabilities,
        graphics_state: &GpuChannelGraphicsState,
        is_mesh: bool,
        pool_idx: u8,
    ) -> u64 {
        if let Some((current, generation)) = &self.current {
            let is_same_stamp = self.current_stamp == stamp && stamp != 0;
            debug_assert!(
                !is_same_stamp
                    || current.matches_base(capabilities, graphics_state, is_mesh, pool_idx),
                "the base specialization state changed without a new stamp"
            );
            if is_same_stamp
                || ((self.current_stamp == 0 || stamp == 0)
                    && current.matches_base(capabilities, graphics_state, is_mesh, pool_idx))
            {
                self.current_stamp = stamp;
                return *generation;
            }
        }
        for way in 0..RECENT_BASE_MRU_LEN {
            if let Some((known, generation, known_stamp)) = self.recent_base[way] {
                let is_same_stamp = known_stamp == stamp && stamp != 0;
                debug_assert!(
                    !is_same_stamp
                        || known.matches_base(capabilities, graphics_state, is_mesh, pool_idx),
                    "the base specialization state changed without a new stamp"
                );
                if is_same_stamp
                    || ((known_stamp == 0 || stamp == 0)
                        && known.matches_base(capabilities, graphics_state, is_mesh, pool_idx))
                {
                    let displaced = self.current.map(|(k, g)| (k, g, self.current_stamp));
                    self.recent_base[way] = displaced;
                    if way != 0 {
                        self.recent_base[..=way].rotate_right(1);
                    }
                    self.current = Some((known, generation));
                    self.current_stamp = stamp;
                    return generation;
                }
            }
        }
        let displaced = self.current.map(|(k, g)| (k, g, self.current_stamp));
        let generation =
            self.generation_slow_base::<R>(capabilities, graphics_state, is_mesh, pool_idx);
        if let Some((dk, dg, ds)) = displaced {
            if dg != generation {
                self.push_recent_base(dk, dg, ds);
            }
        }
        self.current_stamp = stamp;
        generation
    }

    #[cold]
    #[inline(never)]
    fn generation_slow_base<R: Renderer + 'static>(
        &mut self,
        capabilities: &Capabilities,
        graphics_state: &GpuChannelGraphicsState,
        is_mesh: bool,
        pool_idx: u8,
    ) -> u64 {
        let key = if is_mesh {
            GraphicsSpecKey::new_mesh_base(capabilities, graphics_state, pool_idx)
        } else {
            GraphicsSpecKey::new_base(capabilities, graphics_state, pool_idx)
        };
        self.generation_insert::<R>(&key)
    }

    /// Inserts or looks up `key` in the 4-way set-associative `self.generations`
    /// table and updates `self.current`.
    fn generation_insert<R: Renderer + 'static>(&mut self, key: &GraphicsSpecKey) -> u64 {
        let set = ShaderCache::<R>::fast_hash(key) as usize & (SPEC_GENERATION_SETS - 1);
        let base = set * SPEC_GENERATION_WAYS;
        let bucket = &mut self.generations[base..base + SPEC_GENERATION_WAYS];
        if let Some(way) = bucket
            .iter()
            .position(|slot| slot.is_some_and(|(known, _)| known == *key))
        {
            let entry = bucket[way].expect("matched way is occupied");
            if way != 0 {
                bucket[..=way].rotate_right(1);
            }
            self.current = Some(entry);
            self.current_stamp = 0;
            return entry.1;
        }
        self.next_generation += 1;
        let entry = (*key, self.next_generation);
        let empty_way = bucket.iter().position(Option::is_none);
        bucket[..=empty_way.unwrap_or(SPEC_GENERATION_WAYS - 1)].rotate_right(1);
        bucket[0] = Some(entry);
        self.current = Some(entry);
        self.current_stamp = 0;
        entry.1
    }

    /// Returns the number that stands for `key` in the other functions.
    #[cfg(test)]
    fn generation<R: Renderer + 'static>(&mut self, key: &GraphicsSpecKey) -> u64 {
        if let Some((current, generation)) = &self.current {
            if current == key {
                return *generation;
            }
        }
        self.generation_insert::<R>(key)
    }

    #[inline]
    const fn is_vs_fs_only(addresses: &ShaderAddresses) -> bool {
        addresses.vertex_a == 0
            && addresses.tess_control == 0
            && addresses.tess_evaluation == 0
            && addresses.geometry == 0
    }

    #[inline]
    const fn vs_fs_set(vertex_b: u64, fragment: u64, generation: u64) -> usize {
        const { assert!(VS_FS_DIRECT_SETS == 512) };
        let h = (vertex_b >> 6).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (fragment >> 6).wrapping_mul(0xBF58_476D_1CE4_E5B9)
            ^ generation.wrapping_mul(0x94D0_49BB_1331_11EB);
        (h >> 55) as usize
    }

    #[inline]
    const fn mesh_direct_set(key: &crate::shader::AmpereMeshKey, generation: u64) -> usize {
        const { assert!(MESH_DIRECT_SETS == 64) };
        let h = (key.mesh_va >> 6).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (key.frag_va >> 6).wrapping_mul(0xBF58_476D_1CE4_E5B9)
            ^ (key.task_va >> 6).wrapping_mul(0x94D0_49BB_1331_11EB)
            ^ generation.wrapping_mul(0xD6E8_FEB8_6659_FD93);
        (h >> 58) as usize
    }

    #[inline]
    fn store_mesh_direct(
        mesh_direct: &mut Option<Box<[[MeshDirectEntry; MESH_DIRECT_WAYS]; MESH_DIRECT_SETS]>>,
        key: &crate::shader::AmpereMeshKey,
        generation: u64,
        program: &Arc<CachedShaderProgram>,
        ubo_spec_stages: u8,
    ) {
        let set = Self::mesh_direct_set(key, generation);
        let table = mesh_direct
            .get_or_insert_with(|| boxed_array_with(|| [const { None }; MESH_DIRECT_WAYS]));
        let ways = &mut table[set];
        if let Some(way) = (0..MESH_DIRECT_WAYS).find(|&w| {
            ways[w]
                .as_ref()
                .is_some_and(|(known_key, known_gen, existing, existing_ubo)| {
                    *known_gen == generation
                        && known_key == key
                        && Arc::ptr_eq(existing, program)
                        && *existing_ubo == ubo_spec_stages
                })
        }) {
            if way != 0 {
                ways[..=way].rotate_right(1);
            }
            return;
        }
        ways.rotate_right(1);
        ways[0] = Some((*key, generation, Arc::clone(program), ubo_spec_stages));
    }

    #[inline]
    const fn vs_fs_va_set(vertex_b: u64, fragment: u64) -> usize {
        const { assert!(VS_FS_BY_VA_SETS == 512) };
        let h = (vertex_b >> 6).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (fragment >> 6).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        (h >> 55) as usize
    }

    #[inline]
    const fn mesh_va_set(key: &crate::shader::AmpereMeshKey) -> usize {
        const { assert!(MESH_BY_VA_SETS == 256) };
        let h = (key.mesh_va >> 6).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (key.frag_va >> 6).wrapping_mul(0xBF58_476D_1CE4_E5B9)
            ^ (key.task_va >> 6).wrapping_mul(0x94D0_49BB_1331_11EB);
        (h >> 56) as usize
    }

    #[inline]
    fn store_vs_fs_by_va(
        &mut self,
        vertex_b: u64,
        fragment: u64,
        program: &Arc<CachedShaderProgram>,
        ubo_spec_stages: u8,
    ) {
        let key = (vertex_b, fragment);
        let set = Self::vs_fs_va_set(vertex_b, fragment);
        let tags = &mut self.vs_fs_by_va_tags[set];
        let progs = &mut self.vs_fs_by_va_progs[set];
        if let Some(way) = (0..VS_FS_BY_VA_WAYS).find(|&w| {
            tags[w] == key
                && progs[w]
                    .as_ref()
                    .is_some_and(|(existing, _)| Arc::ptr_eq(existing, program))
        }) {
            if way != 0 {
                tags[..=way].rotate_right(1);
                progs[..=way].rotate_right(1);
            }
            return;
        }
        tags.rotate_right(1);
        progs.rotate_right(1);
        tags[0] = key;
        progs[0] = Some((Arc::clone(program), ubo_spec_stages));
    }

    #[inline]
    fn store_mesh_by_va(
        &mut self,
        key: &crate::shader::AmpereMeshKey,
        program: &Arc<CachedShaderProgram>,
        ubo_spec_stages: u8,
    ) {
        let set = Self::mesh_va_set(key);
        let table = self
            .mesh_by_va
            .get_or_insert_with(|| boxed_array_with(|| [const { None }; MESH_BY_VA_WAYS]));
        let ways = &mut table[set];
        if let Some(way) = (0..MESH_BY_VA_WAYS).find(|&w| {
            ways[w].as_ref().is_some_and(|(known_key, existing, _)| {
                known_key == key && Arc::ptr_eq(existing, program)
            })
        }) {
            if way != 0 {
                ways[..=way].rotate_right(1);
            }
            return;
        }
        ways.rotate_right(1);
        ways[0] = Some((*key, Arc::clone(program), ubo_spec_stages));
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn find_vs_fs_by_va<R: Renderer + 'static>(
        &mut self,
        vertex_b: u64,
        fragment: u64,
        generation: u64,
        capabilities: &Capabilities,
        pool_state: &GpuChannelPoolState,
        graphics_state: &GpuChannelGraphicsState,
        buffer_manager: &BufferManager,
    ) -> Option<(&Arc<CachedShaderProgram>, u8)> {
        let key = (vertex_b, fragment);
        let set = Self::vs_fs_va_set(vertex_b, fragment);
        let may_convert = ShaderCache::<R>::may_convert_vtg_to_compute(capabilities);
        let tags = &mut self.vs_fs_by_va_tags[set];
        let progs = &mut self.vs_fs_by_va_progs[set];
        let mut matched_way = None;
        for w in 0..VS_FS_BY_VA_WAYS {
            if tags[w] != key {
                continue;
            }
            if let Some((prog, _)) = &progs[w] {
                if prog.specialization_state.matches_graphics(
                    capabilities,
                    pool_state,
                    graphics_state,
                    prog.vertex_as_compute.is_some(),
                    prog.switch_summary.vs_uses_draw_parameters,
                    true,
                    may_convert,
                    &|is_compute, stage| {
                        constant_buffer_use_mask(buffer_manager, is_compute, stage)
                    },
                ) {
                    matched_way = Some(w);
                    break;
                }
            }
        }
        let w = matched_way?;
        if w != 0 {
            tags[..=w].rotate_right(1);
            progs[..=w].rotate_right(1);
        }
        let (prog, ubo_spec) = progs[0].as_ref()?;
        Self::store_vs_fs_direct_fields(
            &mut self.vs_fs_direct_tags,
            &mut self.vs_fs_direct_progs,
            vertex_b,
            fragment,
            generation,
            prog,
            *ubo_spec,
        );
        Some((prog, *ubo_spec))
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn find_mesh_by_va(
        &mut self,
        key: &crate::shader::AmpereMeshKey,
        generation: u64,
        capabilities: &Capabilities,
        pool_state: &GpuChannelPoolState,
        graphics_state: &GpuChannelGraphicsState,
        buffer_manager: &BufferManager,
    ) -> Option<(&Arc<CachedShaderProgram>, u8)> {
        let set = Self::mesh_va_set(key);
        let mut mesh_gs = *graphics_state;
        mesh_gs.attribute_types = Default::default();
        let mesh_by_va = self.mesh_by_va.as_mut()?;
        let ways = &mut mesh_by_va[set];
        let mut matched_way = None;
        for w in 0..MESH_BY_VA_WAYS {
            if let Some((known_key, prog, _)) = &ways[w] {
                if known_key == key
                    && prog.specialization_state.matches_graphics(
                        capabilities,
                        pool_state,
                        &mesh_gs,
                        prog.vertex_as_compute.is_some(),
                        prog.switch_summary.vs_uses_draw_parameters,
                        true,
                        false,
                        &|is_compute, stage| {
                            constant_buffer_use_mask(buffer_manager, is_compute, stage)
                        },
                    )
                {
                    matched_way = Some(w);
                    break;
                }
            }
        }
        let w = matched_way?;
        if w != 0 {
            ways[..=w].rotate_right(1);
        }
        let (_, prog, ubo_spec) = ways[0].as_ref()?;
        Self::store_mesh_direct(&mut self.mesh_direct, key, generation, prog, *ubo_spec);
        Some((prog, *ubo_spec))
    }

    #[inline]
    fn store_vs_fs_direct(
        &mut self,
        vertex_b: u64,
        fragment: u64,
        generation: u64,
        program: &Arc<CachedShaderProgram>,
        ubo_spec_stages: u8,
    ) {
        Self::store_vs_fs_direct_fields(
            &mut self.vs_fs_direct_tags,
            &mut self.vs_fs_direct_progs,
            vertex_b,
            fragment,
            generation,
            program,
            ubo_spec_stages,
        );
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn store_vs_fs_direct_fields(
        all_tags: &mut [[(u64, u64, u64); VS_FS_DIRECT_WAYS]; VS_FS_DIRECT_SETS],
        all_progs: &mut [[Option<(Arc<CachedShaderProgram>, u8)>; VS_FS_DIRECT_WAYS];
                 VS_FS_DIRECT_SETS],
        vertex_b: u64,
        fragment: u64,
        generation: u64,
        program: &Arc<CachedShaderProgram>,
        ubo_spec_stages: u8,
    ) {
        let key = (vertex_b, fragment, generation);
        let set = Self::vs_fs_set(vertex_b, fragment, generation);
        let tags = &mut all_tags[set];
        let progs = &mut all_progs[set];
        if let Some(way) = (0..VS_FS_DIRECT_WAYS).find(|&w| {
            tags[w] == key
                && progs[w].as_ref().is_some_and(|(existing, existing_ubo)| {
                    Arc::ptr_eq(existing, program) && *existing_ubo == ubo_spec_stages
                })
        }) {
            if way != 0 {
                tags[..=way].rotate_right(1);
                progs[..=way].rotate_right(1);
            }
            return;
        }
        tags.rotate_right(1);
        progs.rotate_right(1);
        tags[0] = key;
        progs[0] = Some((Arc::clone(program), ubo_spec_stages));
    }

    #[cfg(test)]
    #[inline]
    fn find<R: Renderer + 'static>(
        &mut self,
        addresses: &ShaderAddresses,
        generation: u64,
    ) -> Option<&Arc<CachedShaderProgram>> {
        if Self::is_vs_fs_only(addresses) {
            let key = (addresses.vertex_b, addresses.fragment, generation);
            let set = Self::vs_fs_set(addresses.vertex_b, addresses.fragment, generation);
            let tags = &mut self.vs_fs_direct_tags[set];
            let progs = &mut self.vs_fs_direct_progs[set];
            if let Some(way) =
                (0..VS_FS_DIRECT_WAYS).find(|&w| tags[w] == key && progs[w].is_some())
            {
                if way != 0 {
                    tags[..=way].rotate_right(1);
                    progs[..=way].rotate_right(1);
                }
                return progs[0].as_ref().map(|(p, _)| p);
            }
            let hash = ShaderCache::<R>::fast_hash(&(*addresses, generation));
            let (prog, ubo_spec) = self
                .programs
                .find(hash, addresses, generation)
                .map(|(p, u)| (Arc::clone(p), u))?;
            tags.rotate_right(1);
            progs.rotate_right(1);
            tags[0] = key;
            progs[0] = Some((prog, ubo_spec));
            return progs[0].as_ref().map(|(p, _)| p);
        }
        let hash = ShaderCache::<R>::fast_hash(&(*addresses, generation));
        self.programs
            .find(hash, addresses, generation)
            .map(|(p, _)| p)
    }

    #[inline]
    fn find_vs_fs_direct_with_ubo_spec<R: Renderer + 'static>(
        &mut self,
        vertex_b: u64,
        fragment: u64,
        generation: u64,
        buffer_manager: &BufferManager,
    ) -> Option<(&Arc<CachedShaderProgram>, u8, bool)> {
        let key = (vertex_b, fragment, generation);
        let set = Self::vs_fs_set(vertex_b, fragment, generation);
        let tags = &mut self.vs_fs_direct_tags[set];
        let progs = &mut self.vs_fs_direct_progs[set];
        let hit0 = tags[0] == key
            && progs[0].as_ref().is_some_and(|(prog, ubo_spec)| {
                *ubo_spec == 0 || ubo_masks_match(prog, *ubo_spec, buffer_manager)
            });
        if hit0 {
            return progs[0].as_ref().map(|(p, u)| (p, *u, true));
        }
        if let Some(way) = (1..VS_FS_DIRECT_WAYS).find(|&w| {
            tags[w] == key
                && progs[w].as_ref().is_some_and(|(prog, ubo_spec)| {
                    *ubo_spec == 0 || ubo_masks_match(prog, *ubo_spec, buffer_manager)
                })
        }) {
            tags[..=way].rotate_right(1);
            progs[..=way].rotate_right(1);
            return progs[0].as_ref().map(|(p, u)| (p, *u, true));
        }
        let addresses = ShaderAddresses {
            vertex_a: 0,
            vertex_b,
            tess_control: 0,
            tess_evaluation: 0,
            geometry: 0,
            fragment,
        };
        let hash = ShaderCache::<R>::fast_hash(&(addresses, generation));
        let (prog, ubo_spec) = self
            .programs
            .find_matching(hash, &addresses, generation, buffer_manager)
            .map(|(p, u)| (Arc::clone(p), u))?;
        tags.rotate_right(1);
        progs.rotate_right(1);
        tags[0] = key;
        progs[0] = Some((prog, ubo_spec));
        progs[0].as_ref().map(|(p, u)| (p, *u, false))
    }

    #[inline]
    fn find_with_ubo_spec<R: Renderer + 'static>(
        &mut self,
        addresses: &ShaderAddresses,
        generation: u64,
        buffer_manager: &BufferManager,
    ) -> Option<(&Arc<CachedShaderProgram>, u8, bool)> {
        if Self::is_vs_fs_only(addresses) {
            return self.find_vs_fs_direct_with_ubo_spec::<R>(
                addresses.vertex_b,
                addresses.fragment,
                generation,
                buffer_manager,
            );
        }
        let hash = ShaderCache::<R>::fast_hash(&(*addresses, generation));
        self.programs
            .find_matching(hash, addresses, generation, buffer_manager)
            .map(|(p, u)| (p, u, false))
    }

    fn insert<R: Renderer + 'static>(
        &mut self,
        addresses: &ShaderAddresses,
        generation: u64,
        program: &Arc<CachedShaderProgram>,
    ) -> u8 {
        let ubo_spec_stages = extract_ubo_spec_stages(&program.specialization_state);
        if Self::is_vs_fs_only(addresses) {
            self.store_vs_fs_direct(
                addresses.vertex_b,
                addresses.fragment,
                generation,
                program,
                ubo_spec_stages,
            );
            self.store_vs_fs_by_va(
                addresses.vertex_b,
                addresses.fragment,
                program,
                ubo_spec_stages,
            );
        }
        let hash = ShaderCache::<R>::fast_hash(&(*addresses, generation));
        self.programs.insert(
            hash,
            (*addresses, generation, Arc::clone(program), ubo_spec_stages),
        );
        ubo_spec_stages
    }

    #[inline]
    fn find_mesh_with_ubo_spec<R: Renderer + 'static>(
        &mut self,
        key: &crate::shader::AmpereMeshKey,
        generation: u64,
        buffer_manager: &BufferManager,
    ) -> Option<(&Arc<CachedShaderProgram>, u8, bool)> {
        let set = Self::mesh_direct_set(key, generation);
        let mesh_direct = self.mesh_direct.as_mut()?;
        let ways = &mut mesh_direct[set];
        if let Some(way) = (0..MESH_DIRECT_WAYS).find(|&w| {
            ways[w]
                .as_ref()
                .is_some_and(|(known_key, known_gen, prog, ubo_spec)| {
                    *known_gen == generation
                        && known_key == key
                        && (*ubo_spec == 0 || ubo_masks_match(prog, *ubo_spec, buffer_manager))
                })
        }) {
            if way != 0 {
                ways[..=way].rotate_right(1);
            }
            return ways[0].as_ref().map(|(_, _, p, u)| (p, *u, true));
        }
        let hash = ShaderCache::<R>::fast_hash(&(*key, generation));
        let (prog, ubo_spec) = self
            .mesh_programs
            .as_mut()?
            .find_matching(hash, key, generation, buffer_manager)
            .map(|(p, u)| (Arc::clone(p), u))?;
        ways.rotate_right(1);
        ways[0] = Some((*key, generation, prog, ubo_spec));
        ways[0].as_ref().map(|(_, _, p, u)| (p, *u, false))
    }

    fn insert_mesh<R: Renderer + 'static>(
        &mut self,
        key: &crate::shader::AmpereMeshKey,
        generation: u64,
        program: &Arc<CachedShaderProgram>,
    ) -> u8 {
        let ubo_spec_stages = extract_ubo_spec_stages(&program.specialization_state);
        Self::store_mesh_direct(
            &mut self.mesh_direct,
            key,
            generation,
            program,
            ubo_spec_stages,
        );
        self.store_mesh_by_va(key, program, ubo_spec_stages);
        let hash = ShaderCache::<R>::fast_hash(&(*key, generation));
        self.mesh_programs
            .get_or_insert_with(|| ProgramSets::new(MESH_PROGRAM_CACHE_SETS))
            .insert(
                hash,
                (*key, generation, Arc::clone(program), ubo_spec_stages),
            );
        ubo_spec_stages
    }
}

/// Whether programs that are looked up for `a` are those for `b` too, at least with
/// the same constant buffers (see [`GraphicsSpecKey`]).
fn is_same_spec_state(a: &GpuChannelGraphicsState, b: &GpuChannelGraphicsState) -> bool {
    GraphicsSpecKey::pack_flags(a) == GraphicsSpecKey::pack_flags(b)
        && a.alpha_test_compare == b.alpha_test_compare
        && a.alpha_test_reference.to_bits() == b.alpha_test_reference.to_bits()
        && a.attribute_types == b.attribute_types
        && a.fragment_output_types == b.fragment_output_types
}

/// Number of frames at the start during which draws always wait for their shaders.
/// Lookup tables, font atlases and the like are often only drawn once then.
const SYNC_SHADER_FRAMES: u64 = 5;

/// Draws of up to this many vertices always wait for their shaders. They are most
/// likely part of the user interface, or copy or post-process an image, where a
/// missing draw is far more visible than for a single object of a scene.
const MAX_SYNC_SHADER_VERTICES: i32 = 6;

/// Whether `RYUJINX_SYNC_SHADERS` asks for all draws to wait for their shaders.
fn sync_shaders_forced() -> bool {
    static FORCED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FORCED.get_or_init(|| std::env::var_os("RYUJINX_SYNC_SHADERS").is_some())
}

/// What decides whether a draw may be skipped while its shaders are compiled on
/// another thread, instead of waiting for them.
#[derive(Debug, Clone, Copy)]
#[allow(clippy::struct_excessive_bools)]
struct AsyncShaderConditions {
    /// Whether it is enabled and supported by the host at all.
    enabled: bool,
    frame_number: u64,
    /// The output of transform feedback may be used at any later time.
    transform_feedback: bool,
    /// Without rasterization, draws are only made for their side effects.
    rasterizer_discard: bool,
    /// Whether vertex stages may be converted to compute shaders.
    vtg_to_compute: bool,
    /// Whether the draw is indexed or indirect.
    indexed_or_indirect: bool,
    /// Vertex count, only valid if the draw is neither indexed nor indirect.
    vertex_count: i32,
    samples: i32,
    /// Whether the draws of this frame are being dumped.
    frame_dump: bool,
}

impl AsyncShaderConditions {
    const fn allow_async(&self) -> bool {
        self.enabled
            && self.frame_number >= SYNC_SHADER_FRAMES
            && !self.transform_feedback
            && !self.rasterizer_discard
            && !self.vtg_to_compute
            && (self.indexed_or_indirect || self.vertex_count > MAX_SYNC_SHADER_VERTICES)
            && self.samples <= 1
            && !self.frame_dump
    }
}

/// Bit mask of `stride` (`0..=4095`) inside [`CachedVbSlot::Enabled::packed_meta`].
const VB_META_STRIDE_MASK: u16 = 0x0fff;
/// Bit flag of `instanced` inside [`CachedVbSlot::Enabled::packed_meta`].
const VB_META_INSTANCED: u16 = 1 << 12;
/// Bit mask of `(stride, instanced)` raw key bits inside [`CachedVbSlot::Enabled::packed_meta`].
const VB_META_KEY_MASK: u16 = VB_META_STRIDE_MASK | VB_META_INSTANCED;
/// Bit flag of `is_mapped` inside [`CachedVbSlot::Enabled::packed_meta`].
const VB_META_MAPPED: u16 = 1 << 13;
/// Bit flag inside [`CachedVbSlot::Enabled::packed_meta`] for sizes that no draw needs
/// more than, even if it can read any vertex ([`VbWindow::Unlimited`]).
const VB_META_UNLIMITED: u16 = 1 << 14;
/// Sentinel `draw_key` for instanced or stride-0 slots whose size depends only
/// on `(address, vb_size, remap_gen)` and never on draw/index parameters.
const VB_DRAW_KEY_INDEPENDENT: u64 = u64::MAX;

/// The binding last programmed for a vertex-buffer slot, so that
/// `update_vertex_buffer_state` can skip `index_type_size_limit`,
/// `compute_vertex_buffer_size_with_limit`, `is_mapped`, and `set_vertex_buffer`
/// when the raw registers and draw-wide parameters did not change. Kept compact
/// (`40 B` including `Option` niche) to minimize L1 cache footprint across the
/// 16 vertex-buffer slots; the shared `(remap_gen, buf_cache_gen)` lives once on
/// [`StateUpdater`].
#[derive(Clone, Copy)]
enum CachedVbSlot {
    Disabled,
    Enabled {
        address: u64,
        vb_size: u64,
        size: u64,
        draw_key: u64,
        divisor: i32,
        packed_meta: u16,
    },
}

impl CachedVbSlot {
    /// What the binding covers, regardless of what draw it was sized for.
    #[inline]
    fn cover(&self) -> VbCover {
        let Self::Enabled {
            vb_size,
            size,
            packed_meta,
            ..
        } = *self
        else {
            return VbCover::ALL;
        };
        let stride = u64::from(packed_meta & VB_META_STRIDE_MASK);
        let is_whole = size == vb_size && size <= VERTEX_BUFFER_SIZE_TO_MAPPED_SIZE_THRESHOLD;
        if stride == 0 || (packed_meta & VB_META_INSTANCED) != 0 || is_whole {
            return VbCover::ALL;
        }
        VbCover {
            vertices: size / stride,
            unlimited: (packed_meta & VB_META_UNLIMITED) != 0,
        }
    }
}

/// The vertices that a draw can read from vertex buffers that are neither instanced nor
/// have a stride of zero. What these are bound with only depends on that and on their
/// registers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VbWindow {
    /// Those in front of this one, which is less than [`Self::END`].
    Vertices(u64),
    /// Any vertex, as nothing is known about the indices.
    Unlimited,
    /// Too many to calculate with, for which sizes wrap around.
    Overflowing,
}

impl VbWindow {
    /// Vertex counts below this one can be multiplied with any stride.
    const END: i32 = i32::MAX / VB_META_STRIDE_MASK as i32;

    /// Agrees with [`index_type_size_limit`] and [`compute_vertex_buffer_size_with_limit`].
    #[inline]
    fn of_draw(
        index_type_raw: u32,
        first_vertex: u32,
        first_instance: u32,
        draw_state: &DrawState,
    ) -> Self {
        if draw_state.draw_indexed || draw_state.ib_streamer.has_inline_index_data() {
            return match index_type_raw {
                _ if !draw_state.draw_indexed || draw_state.draw_indirect => Self::Unlimited,
                0 => Self::Vertices(0x100 + u64::from(first_vertex)),
                1 => Self::Vertices(0x10000 + u64::from(first_vertex)),
                _ => Self::Unlimited,
            };
        }
        let end = (first_instance as i32)
            .wrapping_add(draw_state.draw_first_vertex)
            .wrapping_add(draw_state.draw_vertex_count);
        if (0..Self::END).contains(&end) {
            Self::Vertices(u64::from(end as u32))
        } else {
            Self::Overflowing
        }
    }
}

/// The draws that vertex buffer bindings are large enough for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct VbCover {
    /// Number of vertices that are bound.
    vertices: u64,
    /// Whether [`VbWindow::Unlimited`] is covered.
    unlimited: bool,
}

impl VbCover {
    /// Everything there is.
    const ALL: Self = Self {
        vertices: u64::MAX,
        unlimited: true,
    };

    #[inline]
    const fn covers(self, window: VbWindow) -> bool {
        match window {
            VbWindow::Vertices(end) => end <= self.vertices,
            VbWindow::Unlimited => self.unlimited,
            VbWindow::Overflowing => false,
        }
    }

    /// What both cover.
    fn intersect(self, other: Self) -> Self {
        Self {
            vertices: self.vertices.min(other.vertices),
            unlimited: self.unlimited && other.unlimited,
        }
    }
}

/// Losslessly packs the draw-wide parameters that can influence
/// [`index_type_size_limit`] or [`compute_vertex_buffer_size_with_limit`] into a
/// single `u64` (always disjoint from [`VB_DRAW_KEY_INDEPENDENT`]).
#[inline]
fn pack_vb_draw_key(
    index_type_raw: u32,
    first_vertex: u32,
    first_instance: u32,
    draw_state: &DrawState,
) -> u64 {
    if draw_state.draw_indexed || draw_state.ib_streamer.has_inline_index_data() {
        let small_idx_mode: u64 = if draw_state.draw_indexed && !draw_state.draw_indirect {
            match index_type_raw {
                0 => 1,
                1 => 2,
                _ => 0,
            }
        } else {
            0
        };
        let eff_first_vertex = if small_idx_mode != 0 {
            u64::from(first_vertex)
        } else {
            0
        };
        (1u64 << 63) | (small_idx_mode << 61) | eff_first_vertex
    } else {
        let vertex_end = (first_instance as i32)
            .wrapping_add(draw_state.draw_first_vertex)
            .wrapping_add(draw_state.draw_vertex_count) as u32;
        u64::from(vertex_end)
    }
}

/// Registers of one vertex buffer slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct VbSlotRegisters {
    state: VertexBufferState,
    end_address: GpuVa,
    /// Zero before Ampere.
    size: GpuVa,
    instanced: u32,
}

impl VbSlotRegisters {
    #[inline]
    fn read_with_state(
        state: &State,
        index: usize,
        is_ampere: bool,
        vb_state: VertexBufferState,
    ) -> Self {
        const END_ADDRESS: usize = offset_of!(ThreedClassState, vertex_buffer_end_address);
        const SIZE: usize = offset_of!(ThreedClassState, vertex_buffer_size);
        const INSTANCED: usize = offset_of!(ThreedClassState, vertex_buffer_instanced);
        let size = if is_ampere {
            state.field(SIZE + index * size_of::<GpuVa>())
        } else {
            GpuVa::default()
        };
        let end_address = if is_ampere && size.pack() != 0 {
            GpuVa::default()
        } else {
            state.field(END_ADDRESS + index * size_of::<GpuVa>())
        };
        Self {
            state: vb_state,
            end_address,
            size,
            instanced: state.field(INSTANCED + index * size_of::<u32>()),
        }
    }
}

/// Verified contiguous GPU-VA -> CPU-PA vertex-buffer arena cached per VB slot
/// parallel to [`StateUpdater::vb_slot_cache`] (keeping `Option<CachedVbSlot>`
/// compact at `<= 40 B`), keyed on `vb_epoch` (and wiped on `vb_l0_invalidation_gen`
/// advances), enabling O(1) sub-mesh offset updates across unrelated global
/// `remap_gen` bumps without `compute_vertex_buffer_size_with_limit` or
/// `probe_vb_clean_full_span_or_hint`.
#[derive(Clone, Copy)]
struct VbContigArena {
    va_base: u64,
    va_end: u64,
    pa_base: u64,
    vb_epoch: u64,
}

impl VbContigArena {
    const EMPTY: Self = Self {
        va_base: 0,
        va_end: 0,
        pa_base: 0,
        vb_epoch: u64::MAX,
    };
}

/// Number of recently used contiguous IB arenas cached on [`StateUpdater`]
/// ahead of `try_set_index_buffer_pool_inline_with_refresh` (heap-boxed).
const IB_ARENA_MRU_WAYS: usize = 8;

/// Number of verified contiguous VB arenas retained per vertex buffer slot
/// (heap-boxed).
const VB_SLOT_CONTIG_ARENA_WAYS: usize = 8;

/// What the host index buffer was last programmed from.
#[derive(Clone, Copy, PartialEq, Eq)]
struct IndexBufferSource {
    gpu_va: u64,
    first_index: i32,
    index_count: i32,
    index_type: u32,
    remap_gen: u64,
    /// Resolved `BufferManager::resolve_ib_epoch` paired with `remap_gen` so
    /// unrelated texture/staging remaps skip `set_index_buffer_fast` without
    /// per-draw `l0_generation` loads.
    ib_epoch: u64,
    /// Snapshot of `BufferManager::ib_l0_invalidation_gen` paired with
    /// `(ib_epoch, contig_va_base)` so surgical L0 invalidations (which keep
    /// `ib_epoch` unchanged) never reuse stale contiguous IB arenas.
    ib_l0_inv_gen: u64,
    buf_cache_gen: u64,
    /// Verified contiguous byte size already bound & synced at `gpu_va`,
    /// sourced from `BufferManager::index_buffer_covered_size`.
    covered_size: u64,
    /// Snapshot of `BufferManager::index_buffer_override_gen` so any
    /// `set_index_buffer_range` inline override invalidates this source.
    ib_override_gen: u64,
    /// Enclosing contiguous IB arena `(va_base, va_end, pa_base)` (`va_end == 0`
    /// when non-contiguous), enabling O(1) sub-mesh `gpu_va` advances ahead of
    /// `resolve_ib_epoch`.
    contig_va_base: u64,
    contig_va_end: u64,
    contig_pa_base: u64,
    /// Enclosing multi-range IB slab base VA (`multi_slab_size == 0` when
    /// non-multi or detached), letting sub-mesh `gpu_va` advances inside the
    /// same multi-range arena update only offset/size in O(1).
    multi_va_base: u64,
    /// Byte length of the enclosing multi-range IB slab (`0` = none).
    multi_slab_size: u32,
    /// Per-slot generation matching `BufferManager::ib_multi_slot_gen[multi_pool_idx]`.
    multi_slot_gen: u32,
    /// Stable slot index into `BufferManager::ib_multi_pools`.
    multi_pool_idx: u16,
}

impl IndexBufferSource {
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn new(
        gpu_va: u64,
        first_index: i32,
        index_count: i32,
        index_type: u32,
        remap_gen: u64,
        ib_epoch: u64,
        ib_l0_inv_gen: u64,
        buf_cache_gen: u64,
        covered_size: u64,
        ib_override_gen: u64,
        contig_hint: Option<(u64, u64, u64)>,
        multi_hint: Option<(u64, u32, u16, u32)>,
    ) -> Self {
        let (contig_va_base, contig_va_end, contig_pa_base) = contig_hint.unwrap_or((0, 0, 0));
        let (multi_va_base, multi_slab_size, multi_pool_idx, multi_slot_gen) =
            multi_hint.unwrap_or((0, 0, 0, 0));
        Self {
            gpu_va,
            first_index,
            index_count,
            index_type,
            remap_gen,
            ib_epoch,
            ib_l0_inv_gen,
            buf_cache_gen,
            covered_size,
            ib_override_gen,
            contig_va_base,
            contig_va_end,
            contig_pa_base,
            multi_va_base,
            multi_slab_size,
            multi_slot_gen,
            multi_pool_idx,
        }
    }
}

/// Sentinel entry for [`StateUpdater::ssbo_slot_cache`] that never matches
/// any real storage-buffer binding (explicit sizes are capped at 64 MiB).
const SSBO_SLOT_EMPTY: (u64, u64, u64, bool) = (u64::MAX, u64::MAX, u64::MAX, false);

/// Everything the storage buffer bindings of a shader are derived from: the
/// descriptors, which are in guest memory or the root table, and what their
/// addresses are mapped to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct StorageBuffersSource {
    /// Generation of the uniform buffer bindings the descriptors are read from
    /// (or `rebind_gen` for root-table-only SSBO shaders).
    ubo_gen: u64,
    /// Folded 4-byte word generation stamp of the Ampere root-table words
    /// holding SSBO descriptors, if any descriptor is read from the root table.
    root_table_stamp: Option<u64>,
    /// Write sequence guarding CB memory contents: `guest_cpu_write_gen()`
    /// when `uses_cpu_write_gen` is `true` (all tracked CB backing buffers
    /// have `!has_non_ubo_gpu_write()`), `sequence_number() as u64` otherwise
    /// (or `0` for root-table-only SSBO shaders).
    write_seq: u64,
    /// Whether `write_seq` tracks `guest_cpu_write_gen()` instead of
    /// `sequence_number()`, letting GPU-internal sequence advances stay on the
    /// Tier-1 fast path when descriptor CBs are CPU-written only.
    uses_cpu_write_gen: bool,
    /// Exact folded per-buffer `force_dirty_gen` across tracked CB backing
    /// buffers (when `force_dirty_exact`), global `global_force_dirty_gen()`
    /// fallback (when `!force_dirty_exact`), or `0` for root-table-only SSBOs.
    force_dirty_gen: u64,
    /// Distinguishes exact per-buffer `force_dirty_gen` from global fallback.
    force_dirty_exact: bool,
    remap_gen: u64,
    buf_cache_gen: u64,
}

/// Keeps a render target alive in the texture cache.
///
/// Once per frame is enough: eviction skips textures that are bound or were
/// used within the last few frames, while every further lift would scan the
/// eviction list again whenever the cache is over budget.
fn lift_render_target<R: Renderer + 'static>(
    texture_cache: &mut TextureCache<R>,
    texture: &Arc<Texture<R>>,
    frame: u64,
) {
    if texture.last_used_frame() != frame || texture.cache_node().is_none() {
        texture_cache.lift(texture);
    }
}

#[inline]
const fn rt_addr_hash(addr: u64, extra: u32, mask: usize) -> usize {
    let h = addr.wrapping_shr(12).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (extra as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    ((h ^ (h >> 32)) as usize) & mask
}

/// Hash input that tells apart render targets of different shapes at the same address,
/// which would replace each other in the lookup caches otherwise. That is the case for
/// draws and clears that differ in the scissor or in being layered.
#[inline]
const fn rt_shape_bits(width: i32, height: i32, depth: i32, layered: bool) -> u32 {
    (width as u32).rotate_left(8)
        ^ (height as u32).rotate_left(16)
        ^ (depth as u32).rotate_left(25)
        ^ ((layered as u32) << 31)
}

/// Whether two colors have the same bits. Unlike `==`, this tells `-0.0` from `0.0`, and
/// finds a NaN equal to itself.
#[inline]
const fn color_bits_eq(a: &ColorF, b: &ColorF) -> bool {
    a.red.to_bits() == b.red.to_bits()
        && a.green.to_bits() == b.green.to_bits()
        && a.blue.to_bits() == b.blue.to_bits()
        && a.alpha.to_bits() == b.alpha.to_bits()
}

/// Whether two blend descriptors are the same, with the constant compared by its bits.
#[inline]
fn blend_bits_eq(a: &BlendDescriptor, b: &BlendDescriptor) -> bool {
    a.enable == b.enable
        && a.color_op == b.color_op
        && a.color_src_factor == b.color_src_factor
        && a.color_dst_factor == b.color_dst_factor
        && a.alpha_op == b.alpha_op
        && a.alpha_src_factor == b.alpha_src_factor
        && a.alpha_dst_factor == b.alpha_dst_factor
        && color_bits_eq(&a.blend_constant, &b.blend_constant)
}

/// Whether two viewports are the same, with all coordinates compared by their bits.
#[inline]
fn viewport_bits_eq(a: &Viewport, b: &Viewport) -> bool {
    a.region.x.to_bits() == b.region.x.to_bits()
        && a.region.y.to_bits() == b.region.y.to_bits()
        && a.region.width.to_bits() == b.region.width.to_bits()
        && a.region.height.to_bits() == b.region.height.to_bits()
        && a.depth_near.to_bits() == b.depth_near.to_bits()
        && a.depth_far.to_bits() == b.depth_far.to_bits()
        && a.swizzle_x == b.swizzle_x
        && a.swizzle_y == b.swizzle_y
        && a.swizzle_z == b.swizzle_z
        && a.swizzle_w == b.swizzle_w
}

/// Lookup key for [`StateUpdater::cached_rt_pass_key`].
#[derive(Clone, Copy, PartialEq, Eq)]
struct RtPassKeyCacheKey {
    rt_reg_gen: u64,
    size_hint_width: i32,
    packed_flags: u32,
    res_scale: u32,
    rt_control: RtControl,
    count: usize,
}

/// GPU state updater. Mirrors C# `StateUpdater`.
pub struct StateUpdater<R: Renderer + 'static> {
    /// Maps register offsets to the 28 state groups and tracks dirtiness.
    update_tracker: StateUpdateTracker,
    /// The pipeline-state mirror handed to shader compilation
    /// (C# `_pipeline`).
    pipeline: ProgramPipelineState,
    /// `SYNC_*` bits of the state that the host pipeline has from this updater, which is what
    /// the fields of `pipeline` and the `last_*` ones below have. Sending it again would only
    /// take up space in the command stream.
    host_synced: u16,
    /// Viewports that the host has, given `SYNC_VIEWPORTS`.
    last_viewports: [Viewport; TOTAL_VIEWPORTS],
    /// Scissors that the host has, given `SYNC_SCISSORS`.
    last_scissors: [Rectangle<i32>; TOTAL_VIEWPORTS],
    /// Clip distances that are enabled on the host, given `SYNC_USER_CLIP`.
    last_user_clip_mask: u8,
    /// The currently bound cached shader program. Its specialization state is
    /// the C# `_shaderSpecState`.
    current_shader: Option<Arc<CachedShaderProgram>>,
    /// Whether a compute dispatch replaced the host program of `current_shader`.
    program_replaced: bool,
    /// The [`GpuContext::guest_barrier_generation`] as of the last draw that reads memory
    /// through raw addresses.
    published_guest_barriers: u64,

    /// Whether the fragment shader reads `gl_FragCoord` (C# `_fsReadsFragCoord`).
    fs_reads_frag_coord: bool,
    /// Whether the vertex shader uses draw parameters (C# `_vsUsesDrawParameters`).
    vs_uses_draw_parameters: bool,
    /// Whether any vertex/tess/geometry stage writes `gl_Layer`
    /// (C# `_vtgWritesRtLayer`).
    vtg_writes_rt_layer: bool,
    /// Clip distances written by the vertex shader (C# `_vsClipDistancesWritten`).
    vs_clip_distances_written: u8,
    /// Mask of vertex buffers whose address is mapped (C# `_vbEnableMask`).
    vb_enable_mask: u32,

    /// Previous draw's indexed flag (C# `_prevDrawIndexed`).
    prev_draw_indexed: bool,
    /// Previous draw's indirect flag (C# `_prevDrawIndirect`).
    prev_draw_indirect: bool,
    /// Previous draw's uses-engine-state flag (C# `_prevDrawUsesEngineState`).
    prev_draw_uses_engine_state: bool,
    /// Whether transform feedback was begun on the host (C# `_prevTfEnable`).
    prev_tf_enable: bool,
    /// Guest `tf_enable` state from the previous draw (tracked independently of
    /// `caps.supports_transform_feedback` so emulated TF on hosts without native
    /// transform feedback inserts a barrier on `true -> false` transitions).
    prev_raw_tf_enable: bool,
    /// Previous no-alpha render target mask (C# `_prevRtNoAlphaMask`).
    prev_rt_no_alpha_mask: u32,
    /// Whether this channel bound an Ampere (`0xC797`) 3D class (uses 64-bit
    /// `SET_PIPELINE_PROGRAM_ADDRESS_A/B` instead of Maxwell `base + offset`).
    is_ampere: bool,
    /// Last bound `(vs_or_mesh_va, fs_va)` for `RYUJINX_FRAME_DUMP`.
    last_shader_vas: (u64, u64),
    /// Raw `f32::to_bits()` of the last effective resolution scale observed
    /// during `update()`, so dynamic `target_4k` updates re-evaluate bound
    /// render targets using an integer compare.
    last_res_scale_bits: u32,
    /// Per-channel non-atomic draw counter for 1-in-64 `[diag-draw-break]`
    /// sampling (used only when `RYUJINX_DIAG_STATS=1`).
    diag_draw_sample: u64,
    /// Per-group cumulative time (ns) when `RYUJINX_DIAG_STATS=1`.
    diag_group_ns: [u64; STATE_GROUP_COUNT],
    /// Per-group invocation count when `RYUJINX_DIAG_STATS=1`.
    diag_group_calls: [u64; STATE_GROUP_COUNT],
    /// Render target lookups when `RYUJINX_DIAG_STATS=1`.
    diag_rt: Box<RtDiag>,
    diag_vb: VbDiag,
    diag_shader: Box<ShaderDiag>,
    /// 4-way set-associative cache (`256 x 4 = 1024`) for color render target
    /// lookups (avoids per-clear/per-pass page-table walks and `TextureCache`
    /// range searches when rebinding RTs). Heap-boxed so `StateUpdater` stays compact.
    rt_color_cache:
        Box<[[Option<RtLookup<RtColorLookupKey, R>>; RT_LOOKUP_WAYS]; RT_COLOR_CACHE_SETS]>,
    /// 4-way set-associative cache (`256 x 4 = 1024`) for depth-stencil render
    /// target lookups (eliminating conflict misses across hundreds of shadow/depth RTs).
    rt_ds_cache: Box<[[Option<RtLookup<RtDsLookupKey, R>>; RT_LOOKUP_WAYS]; RT_DS_CACHE_SETS]>,
    /// The most recent render target setups of draws.
    rt_passes: RtPassCache<R>,
    /// Progress of [`Self::sweep_render_targets`].
    rt_sweep: RtSweep,
    /// What the bound one of `rt_passes` was set from, if doing that again would not
    /// change anything.
    active_rt_pass: Option<ActiveRtPass>,
    /// The render target registers, while [`Self::update`] still has to use them.
    rt_registers: Option<RtRegisters>,
    /// Persistent snapshot of [`RtRegisters`] from `last_rt_reg_gen`, reused
    /// whenever [`RENDER_TARGET_STATE_INDEX`] is dirtied without any write to
    /// [`RT_REGISTERS_GROUP`].
    cached_rt_registers: Option<RtRegisters>,
    /// Bumped whenever any register in [`RT_REGISTERS_GROUP`] is written or
    /// [`RENDER_TARGET_STATE_INDEX`] is externally forced dirty.
    rt_reg_gen: u64,
    /// The `rt_reg_gen` at which `cached_rt_registers` was read.
    last_rt_reg_gen: u64,
    /// Cached `(RtPassKey, fast_hash)` computed from `cached_rt_registers`,
    /// keyed on `(rt_reg_gen, size_hint_width, packed_flags, res_scale, rt_control, count)`.
    cached_rt_pass_key: Option<(RtPassKeyCacheKey, RtPassKey, u64)>,
    /// Last `(rt_control, rt_color_formats)` applied to fragment-output
    /// specialization so unchanged RT formats skip `set_fragment_output_types`.
    prev_rt_spec: Option<(RtControl, [u32; TOTAL_RENDER_TARGETS])>,
    /// Number of color target slots that may be set on the texture manager.
    prev_rt_count: usize,
    /// The most recent graphics programs.
    program_cache: ProgramLookupCache,
    /// 512-entry (`256 x 2`) 2-way shader-switch cache holding recently displaced
    /// programs directly on `StateUpdater` (heap-boxed, O(1) indexed lookup,
    /// zero `Arc::clone`/`Arc::drop` on alternating shader passes).
    shader_mru: Box<[[Option<ShaderMruEntry>; SHADER_MRU_WAYS]; SHADER_MRU_SETS]>,
    /// Monotonic counter bumped whenever `update_texture_pool_state` changes
    /// `spec.pool_state()`, guarding `program_cache.pool_state_index` scans.
    pool_state_gen: u64,
    /// Last `pool_state_gen` resolved into `program_cache.last_pool_idx`.
    last_pool_state_gen: u64,
    /// Specialization generation paired with `current_shader` when lookup
    /// caching was active (`None` for TF/dumping or after spec-cache clear).
    current_shader_spec_gen: Option<u64>,
    /// Precomputed graphics buffer-bindings layout hash last installed into
    /// `BufferManager` via `set_graphics_program_buffer_bindings_precomputed`.
    prev_gp_buf_layout_hash: (u64, u64),
    /// `BufferManager::rebind_generation()` paired with `prev_gp_buf_layout_hash`.
    prev_gp_buf_rebind_gen: u64,
    /// Address of the `BufferManager` paired with `prev_gp_buf_layout_hash`.
    prev_gp_buf_bm_ptr: usize,
    /// Advances with every change to what programs are specialized for, other than
    /// what [`Self::base_spec_stamp`] adds to it.
    spec_state_gen: u64,
    /// Packed `(needs_frag_out << 63) | (is_mesh << 62) | (spec_state_gen & ..)`
    /// paired with [`Self::cached_spec_content_hash`] (`0` = uncached).
    cached_spec_content_gen: u64,
    /// Cached 64-bit content hash of `(pack_flags_without_draw_params,
    /// alpha_test, attribute_types, fragment_output_types)` at
    /// [`Self::cached_spec_content_gen`].
    cached_spec_content_hash: u64,
    /// Constant buffers in use as of the last change of `spec_state_gen`, and the
    /// generation of the bindings when they were last looked at.
    #[cfg(test)]
    spec_ubo_masks: [u32; SHADER_STAGES],
    #[cfg(test)]
    spec_ubo_gen: u64,
    /// Bitmask of graphics stages (`0..SHADER_STAGES`) whose constant-buffer
    /// use mask `current_shader` actually specializes on (`0` when the active
    /// shader does not depend on UBO enable masks).
    current_shader_ubo_spec_stages: u8,
    /// Fast-hit key cached for [`Self::update_shader_state`]; `last_spec_state_gen == 0`
    /// marks the cache invalid.
    last_shader_vas_all: [u64; 6],
    /// [`MemoryManager::id`] and [`MemoryManager::graphics_code_generation`] that the
    /// programs in `program_cache`, `shader_mru` and the one of `last_shader_vas_all`
    /// were looked up with. They only are good for the same guest code.
    last_graphics_code_gen: (u64, u64),
    /// Transform feedback that `current_shader` was last looked up for.
    tf_descriptors: Option<Vec<TransformFeedbackDescriptor>>,
    /// [`MemoryManager::id`] that everything in [`Self::forget_translations`] was
    /// translated with.
    translations_mm_id: u64,
    last_mesh_control: u32,
    last_mesh_regs: (u32, u32, u32),
    last_spec_state_gen: u64,
    last_spec_ubo_gen: u64,
    last_has_draw_params: bool,
    /// Cached `(base_spec_stamp, generation)` from `program_cache.generation_for_base`
    /// (`last_base_spec_stamp == 0` when invalidated), skipping pool-state
    /// copies and `generation_for_base` lookups when `!spec.is_changed()`.
    last_base_spec_stamp: u64,
    last_base_spec_gen: u64,
    /// Whether any register in [`RARE_SHADER_GROUP`] (stages `0, 2, 3, 4` or
    /// mesh shader regs) changed since the last `update_shader_state`.
    rare_shader_regs_dirty: bool,
    /// Cached result of `(rare_ctrl & 1) == 0` when `rare_shader_regs_dirty` is false.
    cached_rare_stages_disabled: bool,
    /// Cached `mesh_control` register when `rare_shader_regs_dirty` is false.
    cached_mesh_control: u32,
    /// Last programmed binding of each vertex buffer slot.
    vb_slot_cache: [Option<CachedVbSlot>; TOTAL_VERTEX_BUFFERS],
    /// Snapshot of [`BufferManager::vb_l0_invalidation_gen`] that `vb_slot_cache`
    /// belongs to, replacing per-draw `vb_l0_slots` scans with a single `u64` check.
    vb_cache_l0_inv_gen: u64,
    /// Per-slot [`BufferCache::removal_generation`] that each entry of
    /// `vb_slot_cache` was last validated against (avoids wiping all 16 slots on
    /// unrelated `buf_cache_gen` bumps).
    vb_slot_buf_gen: [u64; TOTAL_VERTEX_BUFFERS],
    /// Per-slot 2-way verified contiguous VB arenas `(va_base, va_end, pa_base, remap_gen)`
    /// for O(1) sub-mesh offset fast paths across alternating geometry pools.
    vb_slot_contig_arena: Box<[[VbContigArena; VB_SLOT_CONTIG_ARENA_WAYS]; TOTAL_VERTEX_BUFFERS]>,
    /// 8-way MRU of recently used contiguous IB arenas `(va_base, va_end, pa_base, ib_epoch)`
    /// probed ahead of `try_set_index_buffer_pool_inline_with_refresh`, heap-boxed to keep
    /// `StateUpdater` compact.
    ib_arena_mru: Box<[(u64, u64, u64, u64); IB_ARENA_MRU_WAYS]>,
    /// `BufferManager::ib_l0_invalidation_gen` paired with `ib_arena_mru`.
    ib_arena_mru_l0_inv_gen: u64,
    /// Watermark [`BufferCache::removal_generation`] when every slot in
    /// `enabled_vb_mask` is known to match `vb_slot_buf_gen[idx]`, letting
    /// `update_vertex_buffer_state` skip the `enabled_vb_mask` stale-gen loop
    /// in one compare (`u64::MAX` when unknown / mixed).
    vb_all_slots_buf_gen: u64,
    /// Bitmask of vertex buffer slots that were enabled (or unknown after
    /// `new`/`set_all_dirty`) on the last `update_vertex_buffer_state`, so
    /// subsequent calls iterate only active and newly-disabled slots.
    enabled_vb_mask: u16,
    /// Bitmask of vertex buffer slots whose registers were written since the
    /// last `update_vertex_buffer_state` (`u16::MAX` forces a full scan).
    vb_dirty_slot_mask: u16,
    /// Bitmask of enabled vertex buffer slots currently programmed with
    /// `divisor != 0`, preserved across partial per-slot updates so
    /// `DrawState::is_any_vb_instanced` stays exact without visiting clean slots.
    vb_instanced_mask: u16,
    /// Bitmask of enabled vertex buffer slots whose cached `VbCover` covers
    /// [`VbWindow::Unlimited`], allowing non-partial unlimited-window visits to
    /// skip clean unlimited slots in O(1).
    vb_unlimited_mask: u16,
    /// Bitmask of enabled vertex buffer slots whose cached `VbCover` equals
    /// [`VbCover::ALL`], allowing growing `VbWindow::Vertices(_)` non-partial
    /// visits to skip clean all-covering slots in O(1).
    vb_all_cover_mask: u16,
    /// Registers that each enabled slot of `vb_slot_cache` was derived from.
    vb_slot_registers: Box<[Option<VbSlotRegisters>; TOTAL_VERTEX_BUFFERS]>,
    /// Advances whenever a register that is part of `vb_slot_registers` changes.
    vb_reg_gen: u64,
    /// The `vb_reg_gen` that the slots were last updated at.
    vb_synced_reg_gen: u64,
    /// The draws that all bindings are large enough for, or `None` if some of them were
    /// lost since they were made.
    vb_cover: Option<VbCover>,
    /// Attribute registers and vertex buffer enable mask the host vertex
    /// attributes were last programmed from.
    vertex_attribs_source: Option<([VertexAttribState; 32], u32)>,
    /// Masked `(size | type)` format bits (`unpack_format()`) last passed to
    /// `SpecializationStateUpdater::set_attribute_types`, so offset/buffer-only
    /// vertex-attribute updates skip `change_spec` + 32-slot specialization work.
    last_attrib_format_words: [u32; TOTAL_VERTEX_ATTRIBS],
    /// Whether `last_attrib_format_words` matches `spec.graphics_state().attribute_types`.
    last_attrib_formats_valid: bool,
    /// Bitmask of `vertex_attrib_state[0..32]` slots written since the last
    /// [`Self::update_vertex_attrib_state`] call (`0` when invoked via an
    /// untracked MME JIT window write, which conservatively scans all 32 slots).
    va_dirty_mask: u32,
    /// Boxed reverse map `vb_slot -> bitmask of vertex_attrib_state[0..32]`
    /// referencing that VB slot so `mask_diff != 0` visits only affected
    /// attribute bits instead of scanning all 32 slots.
    va_by_vb_mask: Box<[u32; TOTAL_VERTEX_BUFFERS]>,
    /// What the host index buffer was last programmed from.
    index_buffer_source: Option<IndexBufferSource>,
    /// 256-set 2-way (512-entry, ~24 KiB) L0 `(gpu_va, index_type)` cache
    /// covering both contiguous and multi-range IBs, validated by `ib_l0_cache_gens`.
    ib_l0_cache: Box<[[Option<IbL0CacheEntry>; IB_L0_CACHE_WAYS]; IB_L0_CACHE_SETS]>,
    /// `(ib_epoch, ib_l0_invalidation_gen)` guarding every entry in
    /// `ib_l0_cache` (each entry carries its own `cache_gen` for lazy
    /// revalidation across unrelated `BufferCache::removal_generation` bumps,
    /// and inline index overrides bump `index_buffer_source.ib_override_gen`
    /// without wiping valid guest VA->PA bindings cached here).
    ib_l0_cache_gens: (u64, u64),
    /// `true` when every slot in `ib_l0_cache` is `None`, avoiding double-wipes
    /// across `set_all_dirty()` + first `g23` and skipping probes when empty.
    ib_l0_cache_empty: bool,
    /// What the storage buffer bindings of `current_shader` were last set from.
    storage_buffers_source: Option<StorageBuffersSource>,
    /// Last programmed `(sb_va, explicit_raw_size, remap_gen, is_write)` per
    /// graphics `(stage, slot)`, allowing [`Self::update_storage_buffers`] to
    /// skip `mapped_sizes.get_mapped_size` and `set_graphics_storage_buffer`
    /// for unchanged slots when `storage_buffers_source` misses.
    ssbo_slot_cache: [[(u64, u64, u64, bool); TOTAL_GP_STORAGE_BUFFERS]; SHADER_STAGES],
    /// Shared [`BufferCache::removal_generation`] that `ssbo_slot_cache`
    /// belongs to.
    ssbo_slot_cache_buf_gen: u64,
    /// 2-way MRU graphics SSBO descriptor snapshots.
    last_gp_sb_snaps: [GpSbSnap; 2],
    /// Reusable scratch buffers for `update_storage_buffers` bulk CB reads.
    gp_sb_scratch: Box<GpSbScratch>,
    /// Physical backing buffers for CB slots holding graphics SSBO descriptors
    /// of `current_shader`, enabling exact per-buffer `force_dirty_gen` checks.
    ssbo_cb_track_bufs: Vec<Arc<Buffer>>,
    /// Whether `ssbo_cb_track_bufs` is valid for `(ssbo_cb_track_cb_masks, ssbo_cb_track_ubo_gen, ssbo_cb_track_buf_gen)`.
    ssbo_cb_track_valid: bool,
    ssbo_cb_track_cb_masks: [u32; SHADER_STAGES],
    ssbo_cb_track_ubo_gen: u64,
    ssbo_cb_track_buf_gen: u64,
    /// Last `(cb_masks, ubo_gen, buf_cache_gen)` where `collect_ssbo_cb_track_bufs`
    /// returned `false`, preventing repeated failed collection retries.
    ssbo_cb_track_failed: Option<([u32; SHADER_STAGES], u64, u64)>,
    /// Previous `graphics_ssbo_cb_slot_mask` observed by the 2-draw dynamic-CB
    /// detector in `update_storage_buffers`.
    ssbo_cb_last_masks: [u32; SHADER_STAGES],
    /// Previous `ubo_gen` observed by the 2-draw dynamic-CB detector.
    ssbo_cb_last_ubo_gen: u64,
    /// Consecutive `update_storage_buffers` misses with the same CB slot masks
    /// where `ubo_gen` changed every draw (saturates at `2` to skip futile CB
    /// tracking and jump straight to `resolve_sb_direct_span` + `last_gp_sb_snaps`).
    ssbo_cb_ubo_churn_streak: u8,
    /// Cached folded graphics-SSBO Ampere root-table stamp keyed on
    /// `(cached_ssbo_rt_program, cached_ssbo_rt_gen)`.
    cached_ssbo_rt_program: Option<Weak<CachedShaderProgram>>,
    cached_ssbo_rt_gen: u64,
    cached_ssbo_rt_stamp: u64,
    /// 16-way MRU verified mapped GPU VA spans `(va_start, va_end, remap_gen)`
    /// for explicit-size graphics SSBOs (boxed to keep `StateUpdater` compact).
    gp_mapped_spans: Box<[(u64, u64, u64); GP_MAPPED_SPAN_WAYS]>,
    /// Whether a texture or image of the installed bindings explicitly has its
    /// handle in the Ampere root table.
    texture_handles_in_root_table: bool,
    /// Cached per-stage bitmasks of graphics constant-buffer slots and Ampere
    /// root-table 4-byte words referenced by `current_tex_cb_program` at
    /// `current_tex_cb_tbi`, split across single textures, images, and union.
    current_tex_cb_masks: GraphicsTexCbMasks,
    /// Texture buffer index paired with `current_tex_cb_masks`.
    current_tex_cb_tbi: i32,
    /// Shader program paired with `current_tex_cb_masks` (ABA-safe via [`Weak`]).
    current_tex_cb_program: Option<Weak<CachedShaderProgram>>,
    /// 64-entry direct-mapped cache of [`GraphicsTexCbMasks`] keyed by
    /// `(Weak<CachedShaderProgram>, texture_buffer_index)` so alternating
    /// shader switches reuse precomputed masks without rescanning bindings.
    tex_cb_masks_cache: Box<[Option<TexCbMasksCacheEntry>; TEX_CB_MASKS_CACHE_LEN]>,
    /// Cached Ampere root-table snapshot keyed by `root_table_generation`,
    /// avoiding per-draw `Arc::clone`/`Arc::drop` traffic in `commit_texture_bindings`.
    cached_rt_snapshot: Option<(u64, Arc<[u8; crate::constants::AMPERE_ROOT_TABLE_BYTES]>)>,
    /// Cached `root_table_generation` paired with `cached_rt_tex_stamps` and
    /// `cached_rt_img_stamps` (`u64::MAX` = uncached / invalidated).
    cached_rt_stamps_gen: u64,
    /// Pre-folded per-stage single-texture root-table stamps for
    /// `current_tex_cb_program` at `cached_rt_stamps_gen`.
    cached_rt_tex_stamps: [u64; SHADER_STAGES],
    /// Pre-folded per-stage storage-image root-table stamps for
    /// `current_tex_cb_program` at `cached_rt_stamps_gen`.
    cached_rt_img_stamps: [u64; SHADER_STAGES],
    /// Cached `MemoryManager::id()` paired with `cbuf_backing_base`/`cbuf_backing_size`.
    cbuf_backing_mm_id: u64,
    /// Cached `PhysicalMemory::cpu_remap_generation()` paired with `cbuf_backing_base`
    /// (`0` when uncached or unsupported).
    cbuf_backing_cpu_remap_gen: u64,
    /// Cached linear DRAM host backing base address for [`GraphicsCbufReader`].
    cbuf_backing_base: usize,
    /// Cached linear DRAM host backing size in bytes for [`GraphicsCbufReader`].
    cbuf_backing_size: usize,
    /// Cached `BdaSyncKey` from the last `sync_bda_page_table` on this channel.
    last_bda_sync_key: Option<BdaSyncKey>,
    /// Whether the sync recorded in `last_bda_sync_key` ran with `writes_raw = true`.
    last_bda_writes_raw: bool,
    /// `bda_unoverlaid_gen_for_mm(mm_id)` captured when `last_bda_writes_raw` was recorded.
    last_bda_unoverlaid_gen: u64,
    /// Cached L1 BDA page-table device address from the last sync (`0` = none).
    last_bda_l1_addr: u64,
    /// Whether the next BDA draw must re-publish `last_bda_l1_addr` to
    /// `SupportBufferUpdater` after a channel switch.
    bda_l1_needs_rebind: bool,
    /// Address of the last `BufferManager` used for BDA sync caching.
    last_bda_bm_ptr: usize,
    /// Last observed `BufferManager::channel_rebind_generation` for BDA L1 rebind.
    last_bda_channel_rebind_gen: u64,
    /// Persistent per-`(stage, cbuf_slot)` DRAM page cache passed into
    /// [`GraphicsCbufReader`] across commits.
    cbuf_page_cache: Box<PersistentCbufPageCache>,
    /// Memoized mapped sizes behind storage and vertex buffer addresses.
    mapped_sizes: MappedSizeCache,
    /// Test-only counter of `g0(VB)` slot-cache fast-hits (raw + resolved).
    #[cfg(test)]
    vb_fast_hits: u64,
    /// Test-only counter of `g0(VB)` raw-register fast-hits (skipping size
    /// calculation and `is_mapped` altogether).
    #[cfg(test)]
    vb_raw_fast_hits: u64,
    /// Test-only counter of `compute_vertex_buffer_size_with_limit` invocations.
    #[cfg(test)]
    vb_size_computations: u64,
    /// Test-only counter of `memory_manager.is_mapped` invocations inside `g0(VB)`.
    #[cfg(test)]
    vb_is_mapped_calls: u64,
    /// Test-only counter of `g0(VB)` updates that did not have to look at any slot.
    #[cfg(test)]
    vb_window_skips: u64,
    /// Test-only counter of vertex buffer slots whose registers were read.
    #[cfg(test)]
    vb_register_reads: u64,
    /// Test-only counter of `g23(IB)` updates for a range that was set already.
    #[cfg(test)]
    ib_skips: u64,
    /// Test-only counter of `g26(Shader)` same-shader `Arc::ptr_eq` fast-hits.
    #[cfg(test)]
    shader_fast_hits: u64,
    /// Test-only counter of `g27(RT)` `RtPassCache` hits.
    #[cfg(test)]
    rt_pass_hits: u64,
    /// Test-only counter of `g27(RT)` `is_set` fast-path hits.
    #[cfg(test)]
    rt_pass_is_set_hits: u64,
    /// Test-only counter of `g27(RT)` updates that kept the active pass.
    #[cfg(test)]
    rt_active_hits: u64,
    /// Test-only counter of those that had to synchronize its textures.
    #[cfg(test)]
    rt_active_syncs: u64,
    /// Test-only counter of `update_render_target_specialization` fast skips.
    #[cfg(test)]
    rt_spec_skips: u64,

    /// The updater itself stores no renderer objects; `R` only flows through
    /// the per-call [`StateUpdaterDeps`].
    _renderer: core::marker::PhantomData<fn() -> R>,
}

impl<R: Renderer + 'static> Drop for StateUpdater<R> {
    fn drop(&mut self) {
        if !diag_groups_enabled() {
            return;
        }
        let total_ns: u64 = self.diag_group_ns.iter().sum();
        if total_ns == 0 {
            return;
        }
        let mut items: Vec<(usize, u64, u64)> = (0..STATE_GROUP_COUNT)
            .filter_map(|i| {
                let ns = self.diag_group_ns[i];
                (ns > 0).then_some((i, ns, self.diag_group_calls[i]))
            })
            .collect();
        items.sort_unstable_by_key(|a| std::cmp::Reverse(a.1));
        let mut summary = String::new();
        for (idx, ns, calls) in items.iter().take(12) {
            use core::fmt::Write as _;
            let _ = write!(
                summary,
                " g{idx}({})={:.1}ms({calls})",
                STATE_GROUP_NAMES[*idx],
                *ns as f64 / 1e6,
            );
        }
        eprintln!(
            "[diag-groups] total={:.1}ms{summary}",
            total_ns as f64 / 1e6
        );
        let rt = &self.diag_rt;
        eprintln!(
            "[diag-rt] hit={} bound={} ({:.1}ms, sync {:.1}ms) miss={} ({:.1}ms: set={:.1} finish={:.1}) [repeated={} evicted={} invalid={} incomplete={}] | lookup={} ({:.1}ms) slow={} ({:.1}ms)",
            rt.hits,
            rt.bound_hits,
            rt.hit_ns as f64 / 1e6,
            rt.hit_sync_ns as f64 / 1e6,
            rt.misses,
            rt.miss_ns as f64 / 1e6,
            rt.miss_set_ns as f64 / 1e6,
            rt.miss_finish_ns as f64 / 1e6,
            rt.repeated_misses,
            self.rt_passes.evicted,
            self.rt_passes.invalidated,
            rt.incomplete,
            rt.lookups,
            rt.lookup_ns as f64 / 1e6,
            rt.slow_lookups,
            rt.slow_lookup_ns as f64 / 1e6,
        );
        let vb = &self.diag_vb;
        eprintln!(
            "[diag-vb] slots={} changed={} ({:.1}ms)",
            vb.slots,
            vb.changed,
            vb.changed_ns as f64 / 1e6,
        );
        let sh = &self.diag_shader;
        if sh.top_hit
            + sh.same_spec_hit
            + sh.mru_hit
            + sh.direct_hit
            + sh.set_hit
            + sh.va_hit
            + sh.resolve_used
            + sh.compile
            > 0
        {
            eprintln!(
                "[diag-shader] top={} same_spec={} mru={} direct={} set={} va={} used={} compile={} clr[pool={} all={}] t[lk={:.1}ms tex={:.1}ms buf={:.1}ms host={:.1}ms]",
                sh.top_hit,
                sh.same_spec_hit,
                sh.mru_hit,
                sh.direct_hit,
                sh.set_hit,
                sh.va_hit,
                sh.resolve_used,
                sh.compile,
                sh.pool_evict,
                sh.clear_all,
                sh.lookup_ns as f64 / 1e6,
                sh.tex_ns as f64 / 1e6,
                sh.buf_ns as f64 / 1e6,
                sh.host_ns as f64 / 1e6,
            );
        }
    }
}

impl<R: Renderer + 'static> Default for StateUpdater<R> {
    fn default() -> Self {
        Self::new()
    }
}

/// Builds one `FieldRange` for a named `ThreedClassState` field.
macro_rules! field_range {
    ($field:ident, $ty:ty) => {
        FieldRange {
            offset: offset_of!(ThreedClassState, $field),
            size: size_of::<$ty>(),
        }
    };
}

impl<R: Renderer + 'static> StateUpdater<R>
where
    R::Program: 'static,
{
    /// Creates a new instance of the state updater.
    ///
    /// The group registration order matches the C# constructor exactly (the
    /// group indices are the `*_INDEX` constants above): `ShaderState` must be
    /// updated after other state, render target state after shader state, and
    /// the rasterizer/scissor/vertex-buffer/primitive-restart groups sit at
    /// their published indices because the draw/clear paths force them dirty.
    #[must_use]
    pub fn new() -> Self {
        let update_tracker = StateUpdateTracker::new(&[
            // 0: UpdateVertexBufferState, which also has the per-slot registers
            // of `VB_SLOT_GROUP_BASE..+16`.
            &[field_range!(
                vertex_buffer_draw_state,
                super::state_structs::VertexBufferDrawState
            )],
            // 1: UpdateVertexAttribState (must be after vertex buffer updates).
            &[field_range!(vertex_attrib_state, [VertexAttribState; 32])],
            // 2: UpdateBlendState
            &[
                field_range!(blend_ucode_enable, u32),
                field_range!(blend_ucode_size, u32),
                field_range!(blend_independent, u32),
                field_range!(blend_constant, ColorF),
                field_range!(
                    blend_state_common,
                    super::state_gal_structs::BlendStateCommon
                ),
                field_range!(blend_enable_common, u32),
                field_range!(blend_enable, [u32; 8]),
                field_range!(blend_state, [super::state_gal_structs::BlendState; 8]),
                field_range!(blend_float_option, u32),
            ],
            // 3: UpdateFaceState
            &[field_range!(
                face_state,
                super::state_gal_structs::FaceState
            )],
            // 4: UpdateStencilTestState
            &[
                field_range!(stencil_back_masks, StencilBackMasks),
                field_range!(
                    stencil_test_state,
                    super::state_gal_structs::StencilTestState
                ),
                field_range!(
                    stencil_back_test_state,
                    super::state_gal_structs::StencilBackTestState
                ),
            ],
            // 5: UpdateDepthTestState
            &[
                field_range!(depth_test_enable, u32),
                field_range!(depth_write_enable, u32),
                field_range!(depth_test_func, u32),
            ],
            // 6: UpdateTessellationState
            &[
                field_range!(tess_mode, u32),
                field_range!(tess_outer_level, [f32; 4]),
                field_range!(tess_inner_level, [f32; 2]),
                field_range!(patch_vertices, i32),
            ],
            // 7: UpdateViewportTransform
            &[
                field_range!(depth_mode, u32),
                field_range!(viewport_transform, [ViewportTransform; 16]),
                field_range!(viewport_extents, [ViewportExtents; 16]),
                field_range!(y_control, u32),
                field_range!(viewport_transform_enable, u32),
            ],
            // 8: UpdateLogicOpState
            &[field_range!(
                logic_op_state,
                super::state_gal_structs::LogicalOpState
            )],
            // 9: UpdateDepthClampState
            &[field_range!(view_volume_clip_control, u32)],
            // 10: UpdatePolygonMode
            &[
                field_range!(polygon_mode_front, u32),
                field_range!(polygon_mode_back, u32),
            ],
            // 11: UpdateDepthBiasState
            &[
                field_range!(depth_bias_state, DepthBiasState),
                field_range!(depth_bias_factor, f32),
                field_range!(depth_bias_units, f32),
                field_range!(depth_bias_clamp, f32),
            ],
            // 12: UpdatePrimitiveRestartState
            &[field_range!(primitive_restart_state, PrimitiveRestartState)],
            // 13: UpdateLineState
            &[
                field_range!(line_width_smooth, f32),
                field_range!(line_smooth_enable, u32),
            ],
            // 14: UpdateRtColorMask
            &[
                field_range!(rt_color_mask_shared, u32),
                field_range!(rt_color_mask, [RtColorMask; 8]),
            ],
            // 15: UpdateRasterizerState
            &[field_range!(rasterize_enable, u32)],
            // 16: UpdateScissorState
            &[
                field_range!(scissor_state, [ScissorState; 16]),
                field_range!(screen_scissor_state, ScreenScissorState),
            ],
            // 17: UpdateTfBufferState
            &[field_range!(tf_buffer_state, [TfBufferState; 4])],
            // 18: UpdateUserClipState
            &[field_range!(clip_distance_enable, u32)],
            // 19: UpdateAlphaTestState
            &[
                field_range!(alpha_test_enable, u32),
                field_range!(alpha_test_ref, f32),
                field_range!(alpha_test_func, u32),
            ],
            // 20: UpdateSamplerPoolState
            &[
                field_range!(sampler_pool_state, PoolState),
                field_range!(sampler_index, u32),
            ],
            // 21: UpdateTexturePoolState
            &[field_range!(texture_pool_state, PoolState)],
            // 22: UpdatePointState
            &[
                field_range!(point_size, f32),
                field_range!(vertex_program_point_size, u32),
                field_range!(point_sprite_enable, u32),
                field_range!(point_coord_replace, u32),
            ],
            // 23: UpdateIndexBufferState. Track only `address`, `end_address`, and
            // `index_type` (`0x17c8..0x17dc`), omitting `first` (`0x17dc`) just like
            // `index_buffer_count`: `update` calls `require_index_range` whenever
            // group 23 is clean so growing `first_index + index_count` still dirties
            // group 23 on demand without dispatching g23 on covered sub-mesh draws.
            &[FieldRange {
                offset: offset_of!(ThreedClassState, index_buffer_state),
                size: offset_of!(super::state_gal_structs::IndexBufferState, first),
            }],
            // 24: UpdateMultisampleState
            &[
                field_range!(alpha_to_coverage_dither_enable, u32),
                field_range!(multisample_control, u32),
            ],
            // 25: UpdateEarlyZState
            &[field_range!(early_z_force, u32)],
            // 26: UpdateShaderState (hot VS/FS + base address; rare stages 0, 2, 3, 4
            // and mesh registers live in `RARE_SHADER_GROUP`).
            &[
                field_range!(shader_base_address, GpuVa),
                FieldRange {
                    offset: offset_of!(ThreedClassState, shader_state)
                        + size_of::<super::state_structs::ShaderState>(),
                    size: size_of::<super::state_structs::ShaderState>(),
                },
                FieldRange {
                    offset: offset_of!(ThreedClassState, shader_state)
                        + 5 * size_of::<super::state_structs::ShaderState>(),
                    size: size_of::<super::state_structs::ShaderState>(),
                },
            ],
            // 27: UpdateRenderTargetState (`rt_layer` only; the surface/control
            // registers read by `RtRegisters::read` live in `RT_REGISTERS_GROUP`).
            &[field_range!(rt_layer, u32)],
            // 28..44: per-slot vertex-buffer registers (`VB_SLOT_GROUP_BASE..+16`).
            &VB_SLOT_FIELD_RANGES[0],
            &VB_SLOT_FIELD_RANGES[1],
            &VB_SLOT_FIELD_RANGES[2],
            &VB_SLOT_FIELD_RANGES[3],
            &VB_SLOT_FIELD_RANGES[4],
            &VB_SLOT_FIELD_RANGES[5],
            &VB_SLOT_FIELD_RANGES[6],
            &VB_SLOT_FIELD_RANGES[7],
            &VB_SLOT_FIELD_RANGES[8],
            &VB_SLOT_FIELD_RANGES[9],
            &VB_SLOT_FIELD_RANGES[10],
            &VB_SLOT_FIELD_RANGES[11],
            &VB_SLOT_FIELD_RANGES[12],
            &VB_SLOT_FIELD_RANGES[13],
            &VB_SLOT_FIELD_RANGES[14],
            &VB_SLOT_FIELD_RANGES[15],
            // 44: `RT_REGISTERS_GROUP` (all registers read by `RtRegisters::read`).
            &[
                field_range!(rt_color_state, [RtColorState; 8]),
                field_range!(
                    rt_depth_stencil_state,
                    super::state_gal_structs::RtDepthStencilState
                ),
                field_range!(rt_control, RtControl),
                field_range!(rt_depth_stencil_size, Size3D),
                field_range!(rt_depth_stencil_enable, u32),
            ],
            // 45: `RARE_SHADER_GROUP` (rare shader stages 0, 2, 3, 4 and Ampere mesh regs).
            &[
                FieldRange {
                    offset: offset_of!(ThreedClassState, shader_state),
                    size: size_of::<super::state_structs::ShaderState>(),
                },
                FieldRange {
                    offset: offset_of!(ThreedClassState, shader_state)
                        + 2 * size_of::<super::state_structs::ShaderState>(),
                    size: 3 * size_of::<super::state_structs::ShaderState>(),
                },
                field_range!(mesh_control, u32),
                field_range!(mesh_shader_a, u32),
                field_range!(mesh_shader_b, u32),
                field_range!(mesh_init_shader, u32),
            ],
        ]);

        Self {
            update_tracker,
            pipeline: default_pipeline_state(),
            host_synced: 0,
            last_viewports: [Viewport::new(
                Rectangle::new(0.0, 0.0, 0.0, 0.0),
                ViewportSwizzle::PositiveX,
                ViewportSwizzle::PositiveY,
                ViewportSwizzle::PositiveZ,
                ViewportSwizzle::PositiveW,
                0.0,
                1.0,
            ); TOTAL_VIEWPORTS],
            last_scissors: [Rectangle::new(0, 0, 0, 0); TOTAL_VIEWPORTS],
            last_user_clip_mask: 0,
            current_shader: None,
            program_replaced: false,
            published_guest_barriers: 0,
            fs_reads_frag_coord: false,
            vs_uses_draw_parameters: false,
            vtg_writes_rt_layer: false,
            vs_clip_distances_written: 0,
            vb_enable_mask: 0,
            prev_draw_indexed: false,
            prev_draw_indirect: false,
            prev_draw_uses_engine_state: false,
            prev_tf_enable: false,
            prev_raw_tf_enable: false,
            prev_rt_no_alpha_mask: 0,
            is_ampere: false,
            last_shader_vas: (0, 0),
            last_res_scale_bits: 0.0f32.to_bits(),
            diag_draw_sample: 31,
            diag_group_ns: [0; STATE_GROUP_COUNT],
            diag_group_calls: [0; STATE_GROUP_COUNT],
            diag_rt: Box::default(),
            diag_vb: VbDiag::default(),
            diag_shader: Box::default(),
            rt_color_cache: boxed_array_with(|| [const { None }; RT_LOOKUP_WAYS]),
            rt_ds_cache: boxed_array_with(|| [const { None }; RT_LOOKUP_WAYS]),
            rt_passes: RtPassCache::new(),
            rt_sweep: RtSweep::default(),
            active_rt_pass: None,
            rt_registers: None,
            cached_rt_registers: None,
            rt_reg_gen: 1,
            last_rt_reg_gen: 0,
            cached_rt_pass_key: None,
            prev_rt_spec: None,
            prev_rt_count: TOTAL_RENDER_TARGETS,
            program_cache: ProgramLookupCache::new(),
            shader_mru: boxed_array_with(|| [const { None }; SHADER_MRU_WAYS]),
            pool_state_gen: 1,
            last_pool_state_gen: 0,
            current_shader_spec_gen: None,
            prev_gp_buf_layout_hash: (0, 0),
            prev_gp_buf_rebind_gen: u64::MAX,
            prev_gp_buf_bm_ptr: 0,
            spec_state_gen: 1,
            cached_spec_content_gen: 0,
            cached_spec_content_hash: 0,
            #[cfg(test)]
            spec_ubo_masks: [0; SHADER_STAGES],
            #[cfg(test)]
            spec_ubo_gen: 0,
            current_shader_ubo_spec_stages: 0,
            last_shader_vas_all: [0; 6],
            last_graphics_code_gen: (u64::MAX, 0),
            tf_descriptors: None,
            translations_mm_id: u64::MAX,
            last_mesh_control: 0,
            last_mesh_regs: (0, 0, 0),
            last_spec_state_gen: 0,
            last_spec_ubo_gen: 0,
            last_has_draw_params: false,
            last_base_spec_stamp: 0,
            last_base_spec_gen: 0,
            rare_shader_regs_dirty: true,
            cached_rare_stages_disabled: false,
            cached_mesh_control: 0,
            vb_slot_cache: [None; TOTAL_VERTEX_BUFFERS],
            vb_cache_l0_inv_gen: u64::MAX,
            vb_slot_buf_gen: [u64::MAX; TOTAL_VERTEX_BUFFERS],
            vb_slot_contig_arena: Box::new(
                [[VbContigArena::EMPTY; VB_SLOT_CONTIG_ARENA_WAYS]; TOTAL_VERTEX_BUFFERS],
            ),
            ib_arena_mru: Box::new([(0, 0, 0, u64::MAX); IB_ARENA_MRU_WAYS]),
            ib_arena_mru_l0_inv_gen: u64::MAX,
            vb_all_slots_buf_gen: u64::MAX,
            enabled_vb_mask: u16::MAX,
            vb_dirty_slot_mask: u16::MAX,
            vb_instanced_mask: 0,
            vb_unlimited_mask: 0,
            vb_all_cover_mask: 0,
            vb_slot_registers: boxed_none_array(),
            vb_reg_gen: 1,
            vb_synced_reg_gen: 0,
            vb_cover: None,
            vertex_attribs_source: None,
            last_attrib_format_words: [0; TOTAL_VERTEX_ATTRIBS],
            last_attrib_formats_valid: false,
            va_dirty_mask: u32::MAX,
            va_by_vb_mask: Box::new([0u32; TOTAL_VERTEX_BUFFERS]),
            index_buffer_source: None,
            ib_l0_cache: boxed_array_with(|| [None, None]),
            ib_l0_cache_gens: (u64::MAX, u64::MAX),
            ib_l0_cache_empty: true,
            storage_buffers_source: None,
            ssbo_slot_cache: [[SSBO_SLOT_EMPTY; TOTAL_GP_STORAGE_BUFFERS]; SHADER_STAGES],
            ssbo_slot_cache_buf_gen: u64::MAX,
            last_gp_sb_snaps: [GpSbSnap::empty(), GpSbSnap::empty()],
            gp_sb_scratch: GpSbScratch::new(),
            ssbo_cb_track_bufs: Vec::new(),
            ssbo_cb_track_valid: false,
            ssbo_cb_track_cb_masks: [0; SHADER_STAGES],
            ssbo_cb_track_ubo_gen: u64::MAX,
            ssbo_cb_track_buf_gen: u64::MAX,
            ssbo_cb_track_failed: None,
            ssbo_cb_last_masks: [0; SHADER_STAGES],
            ssbo_cb_last_ubo_gen: u64::MAX,
            ssbo_cb_ubo_churn_streak: 0,
            cached_ssbo_rt_program: None,
            cached_ssbo_rt_gen: u64::MAX,
            cached_ssbo_rt_stamp: 0,
            gp_mapped_spans: Box::new([(u64::MAX, 0, u64::MAX); GP_MAPPED_SPAN_WAYS]),
            texture_handles_in_root_table: false,
            current_tex_cb_masks: GraphicsTexCbMasks::CONSERVATIVE,
            current_tex_cb_tbi: i32::MIN,
            current_tex_cb_program: None,
            tex_cb_masks_cache: boxed_none_array(),
            cached_rt_snapshot: None,
            cached_rt_stamps_gen: u64::MAX,
            cached_rt_tex_stamps: [0; SHADER_STAGES],
            cached_rt_img_stamps: [0; SHADER_STAGES],
            cbuf_backing_mm_id: u64::MAX,
            cbuf_backing_cpu_remap_gen: 0,
            cbuf_backing_base: 0,
            cbuf_backing_size: 0,
            last_bda_sync_key: None,
            last_bda_writes_raw: false,
            last_bda_unoverlaid_gen: 0,
            last_bda_l1_addr: 0,
            bda_l1_needs_rebind: false,
            last_bda_bm_ptr: 0,
            last_bda_channel_rebind_gen: 0,
            cbuf_page_cache: Box::new(PersistentCbufPageCache::new()),
            mapped_sizes: MappedSizeCache::new(),
            #[cfg(test)]
            vb_fast_hits: 0,
            #[cfg(test)]
            vb_raw_fast_hits: 0,
            #[cfg(test)]
            vb_size_computations: 0,
            #[cfg(test)]
            vb_is_mapped_calls: 0,
            #[cfg(test)]
            vb_window_skips: 0,
            #[cfg(test)]
            vb_register_reads: 0,
            #[cfg(test)]
            ib_skips: 0,
            #[cfg(test)]
            shader_fast_hits: 0,
            #[cfg(test)]
            rt_pass_hits: 0,
            #[cfg(test)]
            rt_pass_is_set_hits: 0,
            #[cfg(test)]
            rt_active_hits: 0,
            #[cfg(test)]
            rt_active_syncs: 0,
            #[cfg(test)]
            rt_spec_skips: 0,
            _renderer: core::marker::PhantomData,
        }
    }

    /// Returns the last bound `(vs_or_mesh_va, fs_va)` for frame-dump diagnostics.
    #[must_use]
    pub const fn last_shader_vas(&self) -> (u64, u64) {
        self.last_shader_vas
    }

    /// Enables or disables Ampere (`0xC797`) 3D register decoding.
    pub fn set_ampere_mode(&mut self, enabled: bool) {
        if self.is_ampere != enabled {
            self.is_ampere = enabled;
            self.set_all_dirty();
            // Textures and buffers at the same registers have another layout now.
            self.forget_translations();
        }
    }

    /// Whether this channel is operating in Ampere (`0xC797`) mode.
    #[must_use]
    pub const fn is_ampere(&self) -> bool {
        self.is_ampere
    }

    // -----------------------------------------------------------------------
    // Public dirty tracking API
    // -----------------------------------------------------------------------

    /// Sets a register at a specific offset as dirty. This must be called if
    /// the register value was modified. Mirrors C# `StateUpdater.SetDirty`.
    #[inline]
    pub fn set_dirty(&mut self, offset: i32) {
        const VA_START: usize = offset_of!(ThreedClassState, vertex_attrib_state);
        const VA_BYTES: usize = size_of::<[VertexAttribState; TOTAL_VERTEX_ATTRIBS]>();
        let off = offset as usize;
        if (VA_START..VA_START + VA_BYTES).contains(&off) {
            self.va_dirty_mask |= 1u32 << ((off - VA_START) >> 2);
        }
        self.update_tracker.set_dirty(offset);
    }

    /// Marks specific vertex-attribute register slots (`bit i = slot i`) dirty
    /// for incremental [`Self::update_vertex_attrib_state`] updates.
    #[inline]
    pub(crate) const fn mark_va_dirty_mask(&mut self, mask: u32) {
        self.va_dirty_mask |= mask;
    }

    /// Returns whether any tracked vertex-attribute slot bits are currently
    /// pending in [`Self::va_dirty_mask`].
    #[inline]
    #[must_use]
    pub(crate) const fn has_va_dirty(&self) -> bool {
        self.va_dirty_mask != 0
    }

    /// Direct pointers to the register-to-group table and dirty bitmask, for
    /// native MME JIT register windows.
    #[inline]
    #[must_use]
    pub(crate) fn window_pointers(&mut self) -> (*const u8, *mut u64) {
        self.update_tracker.window_pointers()
    }

    /// Forces all the guest state to be marked as dirty. The next call to
    /// [`update`](Self::update) will update all the host state. Mirrors C#
    /// `StateUpdater.SetAllDirty`.
    ///
    /// This only is about what the host was last told. Games switch channels several
    /// times per frame, so what was looked up for the addresses in the registers is
    /// kept, as it depends on the address space (see `sync_address_space`) and
    /// is checked against the generations of the mappings and buffers anyway.
    pub fn set_all_dirty(&mut self) {
        self.update_tracker.set_all_dirty();
        // Another channel may have programmed the host pipeline meanwhile.
        self.host_synced = 0;
        // Clearing `current_shader` ensures the next `update_shader_state`
        // re-installs shader texture/buffer bindings after a channel switch or
        // `TextureManager::rebind` / `BufferManager::rebind` cleared them.
        self.current_shader = None;
        self.current_shader_spec_gen = None;
        self.clear_shader_mru();
        self.prev_gp_buf_layout_hash = (0, 0);
        self.prev_gp_buf_rebind_gen = u64::MAX;
        self.prev_gp_buf_bm_ptr = 0;
        self.current_shader_ubo_spec_stages = 0;
        self.current_tex_cb_program = None;
        self.current_tex_cb_tbi = i32::MIN;
        self.cached_rt_snapshot = None;
        self.cached_rt_stamps_gen = u64::MAX;
        self.storage_buffers_source = None;
        self.clear_gp_sb_snaps();
        // Binding everything again advances the generation of the constant buffers,
        // which does not mean that they are streamed.
        self.ssbo_cb_last_masks = [0; SHADER_STAGES];
        self.ssbo_cb_last_ubo_gen = u64::MAX;
        self.ssbo_cb_ubo_churn_streak = 0;
        self.cached_ssbo_rt_program = None;
        self.cached_ssbo_rt_gen = u64::MAX;
        self.index_buffer_source = None;
        self.bda_l1_needs_rebind = true;
        self.enabled_vb_mask = u16::MAX;
        self.vb_dirty_slot_mask = u16::MAX;
        self.vb_instanced_mask = 0;
        self.vb_unlimited_mask = 0;
        self.vb_all_cover_mask = 0;
        self.vb_reg_gen += 1;
        self.vb_cover = None;
        // Another channel may have programmed its own attributes meanwhile.
        self.vertex_attribs_source = None;
        self.last_attrib_formats_valid = false;
        self.va_dirty_mask = u32::MAX;
        *self.va_by_vb_mask = [0u32; TOTAL_VERTEX_BUFFERS];
        // The render targets have to be set again, but looking them up would still
        // find the same ones. Games switch channels several times per frame.
        self.rt_passes.bound = None;
        self.active_rt_pass = None;
        self.cached_rt_registers = None;
        self.rt_reg_gen += 1;
        self.cached_rt_pass_key = None;
        self.prev_rt_spec = None;
        self.prev_rt_count = TOTAL_RENDER_TARGETS;
        // Keep `program_cache` warm across channel switches: `current_shader`
        // is cleared above so host program & bindings are reinstalled, while
        // `update_shader_state` validates `pool_states` and
        // `commit_texture_bindings` clears spec caches on any texture-spec
        // change.
        self.last_spec_state_gen = 0;
        self.last_base_spec_stamp = 0;
        self.cached_spec_content_gen = 0;
        self.last_pool_state_gen = 0;
        self.rare_shader_regs_dirty = true;
        self.cached_rare_stages_disabled = false;
        self.cached_mesh_control = 0;
    }

    /// Calls [`Self::forget_translations`] if `memory_manager` is not the one that was
    /// used so far, as the generations of different ones can not be compared.
    #[inline]
    fn sync_address_space(&mut self, memory_manager: &MemoryManager) {
        let id = memory_manager.id();
        if self.translations_mm_id != id {
            self.translations_mm_id = id;
            self.forget_translations();
        }
    }

    /// Drops everything that was looked up by GPU virtual address. The programs are
    /// dropped separately, see `last_graphics_code_gen`.
    #[cold]
    fn forget_translations(&mut self) {
        self.cbuf_backing_mm_id = u64::MAX;
        self.cbuf_backing_cpu_remap_gen = 0;
        self.cbuf_backing_base = 0;
        self.cbuf_backing_size = 0;
        self.cbuf_page_cache.clear();
        self.mapped_sizes = MappedSizeCache::new();
        self.gp_mapped_spans.fill((u64::MAX, 0, u64::MAX));
        self.storage_buffers_source = None;
        self.clear_gp_sb_snaps();
        self.ssbo_cb_track_bufs.clear();
        self.ssbo_cb_track_valid = false;
        self.ssbo_cb_track_cb_masks = [0; SHADER_STAGES];
        self.ssbo_cb_track_failed = None;
        self.ssbo_slot_cache = [[SSBO_SLOT_EMPTY; TOTAL_GP_STORAGE_BUFFERS]; SHADER_STAGES];
        self.ssbo_slot_cache_buf_gen = u64::MAX;
        self.index_buffer_source = None;
        self.ib_arena_mru.fill((0, 0, 0, u64::MAX));
        self.ib_arena_mru_l0_inv_gen = u64::MAX;
        if !self.ib_l0_cache_empty {
            self.ib_l0_cache.fill([None, None]);
            self.ib_l0_cache_empty = true;
        }
        self.ib_l0_cache_gens = (u64::MAX, u64::MAX);
        self.vb_slot_cache = [None; TOTAL_VERTEX_BUFFERS];
        self.vb_cache_l0_inv_gen = u64::MAX;
        self.vb_slot_buf_gen = [u64::MAX; TOTAL_VERTEX_BUFFERS];
        self.vb_slot_contig_arena
            .fill([VbContigArena::EMPTY; VB_SLOT_CONTIG_ARENA_WAYS]);
        self.vb_all_slots_buf_gen = u64::MAX;
        self.rt_passes.clear();
        self.rt_color_cache
            .fill_with(|| [const { None }; RT_LOOKUP_WAYS]);
        self.rt_ds_cache
            .fill_with(|| [const { None }; RT_LOOKUP_WAYS]);
    }

    /// Whether the guest code may have changed since the programs were looked up.
    #[inline]
    fn has_graphics_code_changed(&self, memory_manager: &MemoryManager) -> bool {
        self.last_graphics_code_gen
            != (
                memory_manager.id(),
                memory_manager.graphics_code_generation(),
            )
    }

    /// Whether the state of `bit` has to be sent to the host pipeline, which is assumed to be
    /// done then. `unchanged` tells if it is the same as what was last sent.
    #[inline]
    const fn needs_host_update(&mut self, bit: u16, unchanged: bool) -> bool {
        let synced = self.host_synced & bit != 0;
        self.host_synced |= bit;
        !(synced && unchanged)
    }

    /// Clears all sets of the boxed 2-way [`Self::shader_mru`] cache.
    #[inline]
    fn clear_shader_mru(&mut self) {
        for set in &mut *self.shader_mru {
            set[0] = None;
            set[1] = None;
        }
    }

    /// Forces the shaders to be rebound on the next draw. Mirrors C#
    /// `StateUpdater.ForceShaderUpdate`.
    pub fn force_shader_update(&mut self) {
        self.update_tracker.force_dirty(SHADER_STATE_INDEX);
        self.current_shader = None;
        self.current_shader_spec_gen = None;
        self.clear_shader_mru();
        self.prev_gp_buf_layout_hash = (0, 0);
        self.prev_gp_buf_rebind_gen = u64::MAX;
        self.prev_gp_buf_bm_ptr = 0;
        self.current_shader_ubo_spec_stages = 0;
        self.current_tex_cb_program = None;
        self.current_tex_cb_tbi = i32::MIN;
        self.tex_cb_masks_cache.fill_with(|| None);
        self.cached_rt_snapshot = None;
        self.cached_rt_stamps_gen = u64::MAX;
        self.cbuf_backing_mm_id = u64::MAX;
        self.cbuf_backing_cpu_remap_gen = 0;
        self.cbuf_backing_base = 0;
        self.cbuf_backing_size = 0;
        self.cbuf_page_cache.clear();
        self.storage_buffers_source = None;
        self.clear_gp_sb_snaps();
        self.ssbo_cb_track_bufs.clear();
        self.ssbo_cb_track_valid = false;
        self.ssbo_cb_track_cb_masks = [0; SHADER_STAGES];
        self.ssbo_cb_track_failed = None;
        self.ssbo_cb_last_masks = [0; SHADER_STAGES];
        self.ssbo_cb_last_ubo_gen = u64::MAX;
        self.ssbo_cb_ubo_churn_streak = 0;
        self.cached_ssbo_rt_program = None;
        self.cached_ssbo_rt_gen = u64::MAX;
        self.ssbo_slot_cache = [[SSBO_SLOT_EMPTY; TOTAL_GP_STORAGE_BUFFERS]; SHADER_STAGES];
        self.ssbo_slot_cache_buf_gen = u64::MAX;
        self.program_cache.clear();
        if diag_groups_enabled() {
            self.diag_shader.clear_all += 1;
        }
        self.last_spec_state_gen = 0;
        self.last_base_spec_stamp = 0;
        self.cached_spec_content_gen = 0;
        self.last_pool_state_gen = 0;
        self.rare_shader_regs_dirty = true;
        self.cached_rare_stages_disabled = false;
        self.cached_mesh_control = 0;
    }

    /// Notes that a compute dispatch bound its own program on the host pipeline.
    ///
    /// The graphics shaders did not change with that, so the next draw only has
    /// to bind their program again. A [`Self::force_shader_update`] (what C# does
    /// here) would look all of them up and set their bindings again instead.
    pub const fn notify_compute_dispatch(&mut self) {
        self.program_replaced = true;
    }

    /// Marks the index buffer state dirty, unless the index buffer was last
    /// programmed for a range that has all of these indices.
    #[inline]
    pub fn require_index_range(
        &mut self,
        state: &State,
        first_index: i32,
        index_count: i32,
        deps: &StateUpdaterDeps<'_, R>,
    ) {
        if !self.update_tracker.is_dirty(INDEX_BUFFER_STATE_INDEX)
            && !self.is_index_range_set(state, first_index, index_count, deps)
        {
            self.update_tracker.force_dirty(INDEX_BUFFER_STATE_INDEX);
        }
    }

    #[inline]
    fn require_index_range_with_gens(
        &mut self,
        state: &State,
        first_index: i32,
        index_count: i32,
        deps: &StateUpdaterDeps<'_, R>,
        remap_gen: u64,
        buf_cache_gen: u64,
    ) {
        if !self.update_tracker.is_dirty(INDEX_BUFFER_STATE_INDEX) {
            let gpu_va = state
                .field::<GpuVa>(offset_of!(ThreedClassState, index_buffer_state))
                .pack();
            let index_type = read_index_type_raw(state);
            if !self.is_index_range_set_with_gens(
                gpu_va,
                index_type,
                first_index,
                index_count,
                remap_gen,
                buf_cache_gen,
                deps.buffer_manager.index_buffer_override_gen(),
            ) {
                self.update_tracker.force_dirty(INDEX_BUFFER_STATE_INDEX);
            }
        }
    }

    /// Whether the index buffer that is set has all of these indices, and the registers
    /// still describe the same one.
    fn is_index_range_set(
        &self,
        state: &State,
        first_index: i32,
        index_count: i32,
        deps: &StateUpdaterDeps<'_, R>,
    ) -> bool {
        let gpu_va = state
            .field::<GpuVa>(offset_of!(ThreedClassState, index_buffer_state))
            .pack();
        let index_type = read_index_type_raw(state);
        self.is_index_range_set_with_regs(gpu_va, index_type, first_index, index_count, deps)
    }

    /// Same as [`Self::is_index_range_set`], using caller-read `(gpu_va, index_type)`.
    #[inline]
    fn is_index_range_set_with_regs(
        &self,
        gpu_va: u64,
        index_type: u32,
        first_index: i32,
        index_count: i32,
        deps: &StateUpdaterDeps<'_, R>,
    ) -> bool {
        let remap_gen = deps.memory_manager.remap_generation();
        let buf_cache_gen = deps.buffer_cache.removal_generation();
        self.is_index_range_set_with_gens(
            gpu_va,
            index_type,
            first_index,
            index_count,
            remap_gen,
            buf_cache_gen,
            deps.buffer_manager.index_buffer_override_gen(),
        )
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn is_index_range_set_with_gens(
        &self,
        gpu_va: u64,
        index_type: u32,
        first_index: i32,
        index_count: i32,
        remap_gen: u64,
        buf_cache_gen: u64,
        ib_override_gen: u64,
    ) -> bool {
        let Some(prev) = &self.index_buffer_source else {
            return false;
        };
        if prev.gpu_va != gpu_va
            || prev.index_type != index_type
            || prev.remap_gen != remap_gen
            || prev.buf_cache_gen != buf_cache_gen
            || prev.ib_override_gen != ib_override_gen
        {
            return false;
        }
        if prev.first_index == first_index && prev.index_count == index_count {
            return true;
        }
        let needed = compute_index_buffer_size(first_index, index_count, index_type);
        needed != 0 && needed <= prev.covered_size
    }

    /// Notes which registers were written since the last update, where the state groups
    /// do not tell that by themselves.
    ///
    /// This relies on the tracker, because the native code of macros writes registers
    /// without calling anything here.
    #[inline]
    fn note_register_writes(&mut self) {
        const EXTRA_MASK: u64 =
            VB_SLOT_GROUPS_MASK | RT_REGISTERS_GROUP_MASK | RARE_SHADER_GROUP_MASK;
        let (_, dirty_mask_ptr) = self.update_tracker.window_pointers();
        // SAFETY: `dirty_mask_ptr` points to the live `StateUpdateTracker::dirty_mask`
        // exclusively owned by `&mut self`.
        let extra = unsafe {
            let bits = *dirty_mask_ptr & EXTRA_MASK;
            if bits != 0 {
                *dirty_mask_ptr &= !EXTRA_MASK;
            }
            bits
        };
        let vb_slots = ((extra & VB_SLOT_GROUPS_MASK) >> VB_SLOT_GROUP_BASE) as u16;
        if vb_slots != 0 {
            self.vb_dirty_slot_mask |= vb_slots;
            self.vb_reg_gen += 1;
            self.update_tracker.force_dirty(VERTEX_BUFFER_STATE_INDEX);
        }
        if (extra & RT_REGISTERS_GROUP_MASK) != 0 {
            self.rt_reg_gen += 1;
            self.update_tracker.force_dirty(RENDER_TARGET_STATE_INDEX);
        }
        if (extra & RARE_SHADER_GROUP_MASK) != 0 {
            self.rare_shader_regs_dirty = true;
            self.update_tracker.force_dirty(SHADER_STATE_INDEX);
        }
    }

    /// Returns the current draw render-target registers, reusing the cached
    /// snapshot whenever no register in [`RT_REGISTERS_GROUP`] was written since
    /// the last read.
    #[inline]
    fn read_or_reuse_rt_registers(&mut self, state: &State) -> RtRegisters {
        if let Some(cached) = self
            .cached_rt_registers
            .filter(|_| self.rt_reg_gen == self.last_rt_reg_gen)
        {
            return cached;
        }
        let registers = RtRegisters::read(state);
        self.cached_rt_registers = Some(registers);
        self.last_rt_reg_gen = self.rt_reg_gen;
        registers
    }

    /// Runs `change`, and notes if programs are specialized for anything that it changed.
    fn change_spec(
        &mut self,
        spec: &mut SpecializationStateUpdater<R>,
        change: impl FnOnce(&mut SpecializationStateUpdater<R>),
    ) {
        let before = *spec.graphics_state();
        change(spec);
        if !is_same_spec_state(&before, spec.graphics_state()) {
            self.spec_state_gen += 1;
        }
    }

    /// Recomputes the content hash of `(pack_flags_without_draw_params,
    /// alpha_test, attribute_types, fragment_output_types)` only when
    /// `(self.spec_state_gen, needs_frag_out, is_mesh)` changes.
    #[cold]
    #[inline(never)]
    fn compute_spec_content_hash(
        graphics_state: &GpuChannelGraphicsState,
        needs_frag_out: bool,
        is_mesh: bool,
    ) -> u64 {
        const fn mix64(mut x: u64) -> u64 {
            x ^= x >> 30;
            x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x ^= x >> 27;
            x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
            x ^ (x >> 31)
        }
        // Mask out `has_constant_buffer_draw_parameters` (bit 4), which can
        // toggle per draw without bumping `spec_state_gen` and is mixed live
        // in `base_spec_stamp`.
        let flags_no_draw_params = GraphicsSpecKey::pack_flags(graphics_state) & !(1u32 << 4);
        let (alpha_cmp, alpha_ref) = if graphics_state.alpha_test_enable {
            (
                graphics_state.alpha_test_compare as u32,
                graphics_state.alpha_test_reference.to_bits(),
            )
        } else {
            (CompareOp::Always as u32, 0u32)
        };
        let frag_word = if needs_frag_out {
            const { assert!(TOTAL_RENDER_TARGETS == 8) };
            let mut bytes = [0u8; 8];
            for (dst, src) in bytes.iter_mut().zip(&graphics_state.fragment_output_types) {
                *dst = src.bits();
            }
            u64::from_le_bytes(bytes)
        } else {
            0u64
        };
        let packed_head = u64::from(flags_no_draw_params) | (u64::from(alpha_cmp) << 32);
        let mut h = mix64(packed_head ^ u64::from(alpha_ref).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        h = mix64(h ^ frag_word.wrapping_mul(0x94D0_49BB_1331_11EB));
        if !is_mesh {
            const MUL: [u64; 4] = [
                0x9E37_79B9_7F4A_7C15,
                0xBF58_476D_1CE4_E5B9,
                0x94D0_49BB_1331_11EB,
                0xD6E8_FEB8_6659_FD93,
            ];
            let mut attrs = 0u64;
            for (chunk_idx, chunk) in graphics_state.attribute_types.chunks_exact(8).enumerate() {
                let mut word = 0u64;
                for (b_idx, ty) in chunk.iter().enumerate() {
                    word |= u64::from(ty.bits()) << (b_idx * 8);
                }
                attrs ^= word.wrapping_mul(MUL[chunk_idx]);
            }
            h = mix64(h ^ mix64(attrs).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        }
        h
    }

    /// Returns a deterministic non-zero content-key hash for the
    /// UBO-mask-independent specialization state `(pack_flags, alpha_test,
    /// attribute_types, fragment_output_types, pool_idx, is_mesh)` so toggling
    /// `State A -> State B -> State A` hits `ProgramLookupCache::recent_base`
    /// in 1 compare without re-scanning `attribute_types`.
    #[inline]
    fn base_spec_stamp(
        &mut self,
        capabilities: &Capabilities,
        graphics_state: &GpuChannelGraphicsState,
        is_mesh: bool,
        pool_idx: u8,
    ) -> u64 {
        const { assert!(POOL_STATES_CAPACITY == 16) };
        let needs_frag_out = capabilities.needs_fragment_output_specialization;
        let key_gen = (self.spec_state_gen & ((1u64 << 62) - 1))
            | (u64::from(needs_frag_out) << 63)
            | (u64::from(is_mesh) << 62);
        if self.cached_spec_content_gen != key_gen {
            self.cached_spec_content_hash =
                Self::compute_spec_content_hash(graphics_state, needs_frag_out, is_mesh);
            self.cached_spec_content_gen = key_gen;
        }
        let has_draw_parameters = graphics_state.has_constant_buffer_draw_parameters;
        let tail = (u64::from(pool_idx & 0xF) << 2)
            | (u64::from(is_mesh) << 1)
            | u64::from(has_draw_parameters);
        let mut h = self.cached_spec_content_hash ^ tail.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= h >> 30;
        h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= h >> 27;
        h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
        h ^= h >> 31;
        if h == 0 { 1 } else { h }
    }

    /// Returns a number that stands for the state that programs are specialized for. The
    /// state is the same if the number is, but may also be if it is not. It is never zero.
    #[cfg(test)]
    fn spec_stamp(
        &mut self,
        graphics_state: &GpuChannelGraphicsState,
        buffer_manager: &BufferManager,
        is_mesh: bool,
    ) -> u64 {
        let ubo_gen = buffer_manager.graphics_ubo_enable_mask_gen();
        if self.spec_ubo_gen != ubo_gen {
            self.spec_ubo_gen = ubo_gen;
            let masks = std::array::from_fn(|stage| {
                buffer_manager.get_graphics_uniform_buffer_use_mask(stage)
            });
            if self.spec_ubo_masks != masks {
                self.spec_ubo_masks = masks;
                self.spec_state_gen += 1;
            }
        }
        // Whatever starts the draw sets this one.
        let has_draw_parameters = graphics_state.has_constant_buffer_draw_parameters;
        (self.spec_state_gen << 2) | (u64::from(is_mesh) << 1) | u64::from(has_draw_parameters)
    }

    /// Forces a register group as dirty, by index. Mirrors C#
    /// `StateUpdater.ForceDirty`.
    ///
    /// The next update of the group does not assume that the host still has what was last
    /// set, or that the registers are still the same.
    ///
    /// # Panics
    ///
    /// Panics if `group_index` is out of range (matches the C# behavior of
    /// `StateUpdateTracker.ForceDirty`).
    pub fn force_dirty(&mut self, group_index: usize) {
        match group_index {
            VERTEX_BUFFER_STATE_INDEX => {
                self.vb_reg_gen += 1;
                self.vb_dirty_slot_mask = u16::MAX;
            }
            VERTEX_ATTRIB_STATE_INDEX => self.va_dirty_mask = u32::MAX,
            INDEX_BUFFER_STATE_INDEX => self.index_buffer_source = None,
            SHADER_STATE_INDEX => self.rare_shader_regs_dirty = true,
            RENDER_TARGET_STATE_INDEX => {
                self.active_rt_pass = None;
                self.rt_reg_gen += 1;
            }
            _ => {}
        }
        self.update_tracker.force_dirty(group_index);
    }

    /// Whether the given state group is currently marked dirty (exposed for
    /// integration/testing; the C# tracker exposes the same via `IsDirty`).
    #[must_use]
    pub const fn is_group_dirty(&self, group_index: usize) -> bool {
        if self.update_tracker.is_dirty(group_index) {
            return true;
        }
        match group_index {
            VERTEX_BUFFER_STATE_INDEX => {
                let mut slot = 0;
                while slot < TOTAL_VERTEX_BUFFERS {
                    if self.update_tracker.is_dirty(VB_SLOT_GROUP_BASE + slot) {
                        return true;
                    }
                    slot += 1;
                }
                false
            }
            SHADER_STATE_INDEX => self.update_tracker.is_dirty(RARE_SHADER_GROUP),
            RENDER_TARGET_STATE_INDEX => self.update_tracker.is_dirty(RT_REGISTERS_GROUP),
            _ => false,
        }
    }

    /// Read access to the pipeline-state mirror handed to shader compilation
    /// (C# `_pipeline`).
    #[must_use]
    pub const fn pipeline_state(&self) -> &ProgramPipelineState {
        &self.pipeline
    }

    // -----------------------------------------------------------------------
    // Update
    // -----------------------------------------------------------------------

    /// Updates host state for any modified guest state since the last time
    /// this function was called. Mirrors C# `StateUpdater.Update()` in full:
    /// the previous-draw force-dirty logic, transform feedback end/begin, the
    /// render-target specialization check, the tracker dispatch, the
    /// specialization-driven shader reload check, and `CommitBindings`.
    pub fn update(
        &mut self,
        state: &State,
        draw_state: &mut DrawState,
        spec: &mut SpecializationStateUpdater<R>,
        blend_manager: &AdvancedBlendManager,
        deps: &mut StateUpdaterDeps<'_, R>,
    ) {
        let sample_draw = draw_diag::enabled() && {
            let n = self.diag_draw_sample;
            self.diag_draw_sample = n.wrapping_add(1);
            (n & 63) == 0
        };
        let t_update_total = sample_draw.then(std::time::Instant::now);
        self.sync_address_space(deps.memory_manager);
        // Hoist `remap_gen` and `cache_gen` once per `StateUpdater::update` so
        // IB, VB, RT, and SSBO stages avoid redundant atomic loads.
        let remap_gen = deps.memory_manager.remap_generation();
        let mut cache_gen = deps.buffer_cache.removal_generation();

        if self.is_ampere {
            deps.support_buffer_updater.ensure_root_table_initialized();
        }
        let cur_res_scale_bits = deps.context.effective_res_scale().to_bits();
        if cur_res_scale_bits != self.last_res_scale_bits {
            self.last_res_scale_bits = cur_res_scale_bits;
            self.update_tracker.force_dirty(RENDER_TARGET_STATE_INDEX);
        }
        let caps = deps.context.capabilities();

        // The vertex buffer size is calculated using a different method when
        // doing indexed draws, so we need to make sure to update the vertex
        // buffers if we are doing a regular draw after an indexed one and
        // vice-versa. Some draws also do not update the engine state, so it is
        // possible for it to not be dirty even if the vertex counts or other
        // state changed. We need to force it to be dirty in this case.
        if draw_state.draw_indexed != self.prev_draw_indexed
            || draw_state.draw_uses_engine_state != self.prev_draw_uses_engine_state
        {
            self.update_tracker.force_dirty(VERTEX_BUFFER_STATE_INDEX);

            // If PrimitiveRestartDrawArrays is false and this is a non-indexed
            // draw, we need to ensure primitive restart is disabled. If
            // PrimitiveRestartDrawArrays is false and this is an indexed draw,
            // we need to ensure primitive restart enable matches GPU state. If
            // PrimitiveRestartDrawArrays is true, then primitive restart
            // enable should always match GPU state. That is because
            // "PrimitiveRestartDrawArrays" is not configurable on the backend,
            // it is always true on OpenGL and always false on Vulkan.
            let primitive_restart_draw_arrays = read_bool(
                state,
                offset_of!(ThreedClassState, primitive_restart_draw_arrays),
            );
            let primitive_restart = state.field::<PrimitiveRestartState>(offset_of!(
                ThreedClassState,
                primitive_restart_state
            ));

            if !primitive_restart_draw_arrays && bool::from(primitive_restart.enable) {
                self.update_tracker
                    .force_dirty(PRIMITIVE_RESTART_STATE_INDEX);
            }

            self.prev_draw_indexed = draw_state.draw_indexed;
            self.prev_draw_uses_engine_state = draw_state.draw_uses_engine_state;
        }

        // Some draw parameters are used to restrict the vertex buffer size,
        // but they can't be used on indirect draws because their values are
        // unknown in this case. When switching between indirect and
        // non-indirect draw, we need to make sure the vertex buffer sizes are
        // still correct.
        if draw_state.draw_indirect != self.prev_draw_indirect {
            self.update_tracker.force_dirty(VERTEX_BUFFER_STATE_INDEX);

            self.prev_draw_indirect = draw_state.draw_indirect;
        }

        // Fold pending per-slot VB and RT register-group bits before checking
        // `is_dirty(VERTEX_BUFFER_STATE_INDEX)` so draws that wrote a VB slot
        // skip `VbWindow::of_draw` completely.
        self.note_register_writes();

        if draw_state.draw_indexed {
            // The index type and the first vertex are also used to guess the vertex
            // buffer size (see `index_type_size_limit`), so we must update it if it
            // has to grow.
            if !self.update_tracker.is_dirty(VERTEX_BUFFER_STATE_INDEX) {
                let window = if draw_state.draw_indirect {
                    VbWindow::Unlimited
                } else {
                    VbWindow::of_draw(
                        read_index_type_raw(state),
                        state.field::<u32>(offset_of!(ThreedClassState, first_vertex)),
                        0,
                        draw_state,
                    )
                };
                if !self.vb_cover.is_some_and(|cover| cover.covers(window)) {
                    self.update_tracker.force_dirty(VERTEX_BUFFER_STATE_INDEX);
                }
            }

            // The number of indices does not make the index buffer state dirty, neither
            // from the register nor from an argument.
            if draw_state.index_count != 0
                && !self.update_tracker.is_dirty(INDEX_BUFFER_STATE_INDEX)
            {
                self.require_index_range_with_gens(
                    state,
                    draw_state.first_index,
                    draw_state.index_count,
                    deps,
                    remap_gen,
                    cache_gen,
                );
            }
        }

        let raw_tf_enable = read_bool(state, offset_of!(ThreedClassState, tf_enable));
        let tf_enable = raw_tf_enable && caps.supports_transform_feedback;

        if !raw_tf_enable && self.prev_raw_tf_enable && !caps.supports_transform_feedback {
            // Order vertex-stage emulated transform-feedback SSBO writes before
            // subsequent vertex-buffer reads on hosts without native TF (e.g. MoltenVK).
            deps.context.renderer().pipeline().barrier();
        }
        // Programs are translated for the transform feedback that they are used with.
        if raw_tf_enable != self.prev_raw_tf_enable
            || (raw_tf_enable
                && !ShaderCache::<R>::is_transform_feedback_equal(
                    self.tf_descriptors.as_deref(),
                    get_transform_feedback_descriptors(state).as_deref(),
                ))
            || (self.has_graphics_code_changed(deps.memory_manager)
                // Before the first lookup, that is up to the registers.
                && self.last_graphics_code_gen.0 != u64::MAX)
        {
            self.update_tracker.force_dirty(SHADER_STATE_INDEX);
        }
        self.prev_raw_tf_enable = raw_tf_enable;

        if !tf_enable && self.prev_tf_enable {
            deps.context.renderer().pipeline().end_transform_feedback();
            self.prev_tf_enable = false;
        }

        // The shaders depend on the formats, but are updated before the render targets,
        // which take what was read here.
        if self.update_tracker.is_dirty(RENDER_TARGET_STATE_INDEX) {
            let same_rt_gen = self
                .active_rt_pass
                .as_ref()
                .is_some_and(|active| active.rt_reg_gen == self.rt_reg_gen);
            if !same_rt_gen {
                let t_rt_spec = sample_draw.then(std::time::Instant::now);
                let registers = self.read_or_reuse_rt_registers(state);
                let is_active = self
                    .active_rt_pass
                    .as_ref()
                    .is_some_and(|active| active.registers.matches(&registers));
                if !is_active {
                    self.specialize_for_render_targets(&registers, spec);
                }
                self.rt_registers = Some(registers);
                draw_diag::record_sampled_instant(draw_diag::RT_SPEC, t_rt_spec);
            }
        }

        let prof = ryujinx_common::performance_counter::perf_prof::enabled();
        let t_groups = (prof || sample_draw).then(std::time::Instant::now);
        self.run_dirty_groups_noted_with_gens(
            u64::MAX,
            state,
            draw_state,
            spec,
            blend_manager,
            deps,
            remap_gen,
            &mut cache_gen,
        );
        if self.update_tracker.is_dirty(RENDER_TARGET_STATE_INDEX) {
            self.run_dirty_groups_noted_with_gens(
                1u64 << RENDER_TARGET_STATE_INDEX,
                state,
                draw_state,
                spec,
                blend_manager,
                deps,
                remap_gen,
                &mut cache_gen,
            );
        }
        if let Some(t0) = t_groups {
            let ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
            if prof {
                ryujinx_common::performance_counter::perf_prof::record_gpu_state_groups(ns);
            }
            if sample_draw {
                draw_diag::record_sampled_ns(draw_diag::GROUPS, ns);
            }
        }

        // If any state that the shader depends on changed, then we may need to
        // compile/bind a different version of the shader for the new state.
        let program_replaced = std::mem::take(&mut self.program_replaced);
        if let Some(shader) = &self.current_shader {
            if spec.has_changed() || program_replaced {
                let t_post = (prof || sample_draw).then(std::time::Instant::now);
                let matches = {
                    let buffer_manager: &BufferManager = deps.buffer_manager;
                    let cb_use_mask = |is_compute: bool, stage: usize| {
                        constant_buffer_use_mask(buffer_manager, is_compute, stage)
                    };
                    shader.specialization_state.matches_graphics(
                        caps,
                        spec.pool_state(),
                        spec.graphics_state(),
                        draw_state.vertex_as_compute.is_some(),
                        self.vs_uses_draw_parameters,
                        false,
                        ShaderCache::<R>::may_convert_vtg_to_compute(caps),
                        &cb_use_mask,
                    )
                };

                if !matches {
                    // Shader must be reloaded. vtg_writes_rt_layer should not change.
                    self.program_replaced = program_replaced;
                    self.last_spec_state_gen = 0;
                    self.update_shader_state_with_cache_gen(
                        state,
                        draw_state,
                        spec,
                        deps,
                        Some(&mut cache_gen),
                    );
                } else if program_replaced {
                    Self::bind_host_program(shader, deps);
                }
                if let Some(t0) = t_post {
                    let ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
                    if prof {
                        ryujinx_common::performance_counter::perf_prof::record_gpu_m_post(ns);
                    }
                    if sample_draw {
                        draw_diag::record_sampled_ns(draw_diag::POST_SPEC, ns);
                    }
                }
            }
        }

        self.commit_bindings_with_gens(
            state,
            draw_state,
            spec,
            blend_manager,
            deps,
            prof,
            sample_draw,
            remap_gen,
            cache_gen,
        );

        if tf_enable && !self.prev_tf_enable {
            deps.context
                .renderer()
                .pipeline()
                .begin_transform_feedback(draw_state.topology);
            self.prev_tf_enable = true;
        }

        draw_diag::record_sampled_instant(draw_diag::UPDATE_TOTAL, t_update_total);
    }

    /// Updates the host state for any modified guest state group with the
    /// respective bit set on `mask`. Mirrors C# `StateUpdater.Update(ulong)`.
    pub fn update_mask(
        &mut self,
        mask: u64,
        state: &State,
        draw_state: &mut DrawState,
        spec: &mut SpecializationStateUpdater<R>,
        blend_manager: &AdvancedBlendManager,
        deps: &mut StateUpdaterDeps<'_, R>,
    ) {
        self.sync_address_space(deps.memory_manager);
        self.run_dirty_groups(mask, state, draw_state, spec, blend_manager, deps);
    }

    /// Collects the dirty groups selected by `check_mask` from the tracker
    /// (clearing them) and dispatches each group's update callback, in
    /// ascending group order like the C# `StateUpdateTracker.Update`.
    fn run_dirty_groups(
        &mut self,
        check_mask: u64,
        state: &State,
        draw_state: &mut DrawState,
        spec: &mut SpecializationStateUpdater<R>,
        blend_manager: &AdvancedBlendManager,
        deps: &mut StateUpdaterDeps<'_, R>,
    ) {
        self.note_register_writes();
        self.run_dirty_groups_noted(check_mask, state, draw_state, spec, blend_manager, deps);
    }

    /// Same as [`Self::run_dirty_groups`] when the caller has already called
    /// [`Self::note_register_writes`].
    fn run_dirty_groups_noted(
        &mut self,
        check_mask: u64,
        state: &State,
        draw_state: &mut DrawState,
        spec: &mut SpecializationStateUpdater<R>,
        blend_manager: &AdvancedBlendManager,
        deps: &mut StateUpdaterDeps<'_, R>,
    ) {
        let remap_gen = deps.memory_manager.remap_generation();
        let mut cache_gen = deps.buffer_cache.removal_generation();
        self.run_dirty_groups_noted_with_gens(
            check_mask,
            state,
            draw_state,
            spec,
            blend_manager,
            deps,
            remap_gen,
            &mut cache_gen,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn run_dirty_groups_noted_with_gens(
        &mut self,
        check_mask: u64,
        state: &State,
        draw_state: &mut DrawState,
        spec: &mut SpecializationStateUpdater<R>,
        blend_manager: &AdvancedBlendManager,
        deps: &mut StateUpdaterDeps<'_, R>,
        remap_gen: u64,
        cache_gen: &mut u64,
    ) {
        let mask = check_mask & STATE_GROUPS_MASK;
        let (_, dirty_mask_ptr) = self.update_tracker.window_pointers();
        // SAFETY: `dirty_mask_ptr` points to `self.update_tracker.dirty_mask`,
        // exclusively owned by `&mut self`; the pointer is not held across
        // `dispatch_group_with_gens`.
        let mut dirty = unsafe {
            let bits = *dirty_mask_ptr & mask;
            if bits != 0 {
                *dirty_mask_ptr &= !mask;
            }
            bits
        };
        while dirty != 0 {
            let group_index = dirty.trailing_zeros() as usize;
            dirty &= dirty - 1;
            self.dispatch_group_with_gens(
                group_index,
                state,
                draw_state,
                spec,
                blend_manager,
                deps,
                remap_gen,
                cache_gen,
            );
        }
    }

    /// Scales a 1-in-64 sampled group / VB diagnostic duration by 64x for
    /// normal calls and keeps 1x actual duration above 2 ms to eliminate 64x
    /// cold-miss / shader-compile inflation.
    #[inline]
    fn scale_group_sampled_ns(ns: u64) -> u64 {
        const DIAG_GROUP_SAMPLE_OUTLIER_NS: u64 = 2_000_000;
        if ns > DIAG_GROUP_SAMPLE_OUTLIER_NS {
            ns
        } else {
            ns.saturating_mul(64)
        }
    }

    /// Runs the update callback registered for `group_index`. This is the C#
    /// callback table, expressed as a match over the registration order.
    #[allow(clippy::too_many_arguments)]
    fn dispatch_group_with_gens(
        &mut self,
        group_index: usize,
        state: &State,
        draw_state: &mut DrawState,
        spec: &mut SpecializationStateUpdater<R>,
        blend_manager: &AdvancedBlendManager,
        deps: &mut StateUpdaterDeps<'_, R>,
        remap_gen: u64,
        cache_gen: &mut u64,
    ) {
        let t0 = if diag_groups_enabled() && group_index < STATE_GROUP_COUNT {
            let calls = self.diag_group_calls[group_index];
            self.diag_group_calls[group_index] = calls + 1;
            ((calls & 63) == 31).then(std::time::Instant::now)
        } else {
            None
        };
        match group_index {
            0 => self.update_vertex_buffer_state_with_gens(
                state, draw_state, spec, deps, remap_gen, cache_gen,
            ),
            1 => self.update_vertex_attrib_state(state, spec, deps),
            2 => self.update_blend_state(state, spec, blend_manager, deps),
            3 => self.update_face_state(state, deps),
            4 => self.update_stencil_test_state(state, deps),
            5 => self.update_depth_test_state(state, deps),
            6 => self.update_tessellation_state(state, spec, deps),
            7 => self.update_viewport_transform(state, spec, deps),
            8 => self.update_logic_op_state(state, deps),
            9 => self.update_depth_clamp_state(state, deps),
            10 => self.update_polygon_mode(state, deps),
            11 => self.update_depth_bias_state(state, deps),
            12 => self.update_primitive_restart_state(state, draw_state, deps),
            13 => self.update_line_state(state, deps),
            14 => self.update_rt_color_mask(state, deps),
            15 => self.update_rasterizer_state(state, deps),
            16 => self.update_changed_scissor_state(state, deps),
            17 => {
                Self::update_tf_buffer_state(state, deps);
                *cache_gen = deps.buffer_cache.removal_generation();
            }
            18 => self.update_user_clip_state(state, deps),
            19 => self.update_alpha_test_state(state, spec, deps),
            20 => Self::update_sampler_pool_state(state, deps),
            21 => self.update_texture_pool_state(state, spec, deps),
            22 => Self::update_point_state(state, spec, deps),
            23 => self
                .update_index_buffer_state_with_gens(state, draw_state, deps, remap_gen, cache_gen),
            24 => self.update_multisample_state(state, spec, deps),
            25 => Self::update_early_z_state(state, spec),
            26 => self.update_shader_state_with_cache_gen(
                state,
                draw_state,
                spec,
                deps,
                Some(cache_gen),
            ),
            27 => self.update_render_target_state_with_remap(
                state,
                spec,
                blend_manager,
                deps,
                RenderTargetUpdateFlags::UPDATE_ALL,
                None,
                remap_gen,
            ),
            // The tracker registers exactly STATE_GROUP_COUNT groups, so no
            // other index can be dispatched.
            _ => unreachable!("state group index {group_index} out of range"),
        }
        if let Some(t0) = t0 {
            if group_index < STATE_GROUP_COUNT {
                let ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(0);
                self.diag_group_ns[group_index] += Self::scale_group_sampled_ns(ns);
            }
        }
    }

    // -----------------------------------------------------------------------
    // CommitBindings + storage buffers
    // -----------------------------------------------------------------------

    /// Ensures that the bindings are visible to the host GPU. Note: this
    /// actually performs the binding using the host graphics API. Mirrors C#
    /// `StateUpdater.CommitBindings`.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn commit_bindings(
        &mut self,
        state: &State,
        draw_state: &mut DrawState,
        spec: &mut SpecializationStateUpdater<R>,
        blend_manager: &AdvancedBlendManager,
        deps: &mut StateUpdaterDeps<'_, R>,
        prof: bool,
        sample_draw: bool,
    ) {
        let remap_gen = deps.memory_manager.remap_generation();
        let cache_gen = deps.buffer_cache.removal_generation();
        self.commit_bindings_with_gens(
            state,
            draw_state,
            spec,
            blend_manager,
            deps,
            prof,
            sample_draw,
            remap_gen,
            cache_gen,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn commit_bindings_with_gens(
        &mut self,
        state: &State,
        draw_state: &mut DrawState,
        spec: &mut SpecializationStateUpdater<R>,
        blend_manager: &AdvancedBlendManager,
        deps: &mut StateUpdaterDeps<'_, R>,
        prof: bool,
        sample_draw: bool,
        remap_gen: u64,
        cache_gen: u64,
    ) {
        if draw_state.shader_compiling {
            // The draw is skipped.
            return;
        }
        deps.buffer_manager.enable_lazy_gp_ubos();
        let pre_struct_gen = deps.buffer_cache.structure_generation();

        if self
            .current_shader
            .as_ref()
            .is_some_and(|s| s.graphics_has_ssbos)
        {
            let t_ssbo = (prof || sample_draw).then(std::time::Instant::now);
            self.update_storage_buffers_with_gens(deps, remap_gen, cache_gen);
            if let Some(t0) = t_ssbo {
                let ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
                if prof {
                    ryujinx_common::performance_counter::perf_prof::record_gpu_m_ssbo(ns);
                }
                if sample_draw {
                    draw_diag::record_sampled_ns(draw_diag::SSBO, ns);
                }
            }
        }

        let unaligned_changed = spec
            .set_has_unaligned_storage_buffer(deps.buffer_manager.has_unaligned_storage_buffers());
        self.spec_state_gen += u64::from(unaligned_changed);

        let mut any_scale_mismatch = false;
        loop {
            let t_tex = (prof || sample_draw).then(std::time::Instant::now);
            let commit = self.commit_texture_bindings_with_remap(deps, remap_gen);
            if let Some(t0) = t_tex {
                let ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
                if prof {
                    ryujinx_common::performance_counter::perf_prof::record_gpu_commit_tex(ns);
                }
                if sample_draw {
                    draw_diag::record_sampled_ns(draw_diag::CTEX, ns);
                }
            }

            if commit.scale_mismatch {
                any_scale_mismatch = true;
                // The render targets have to be looked at again, whether or not anything
                // that they were found by changed.
                self.active_rt_pass = None;
            }

            let t_post = ((prof || sample_draw) && (unaligned_changed || commit.scale_mismatch))
                .then(std::time::Instant::now);
            if unaligned_changed {
                // Shader must be reloaded. vtg_writes_rt_layer should not change.
                self.update_shader_state(state, draw_state, spec, deps);

                if draw_state.shader_compiling {
                    if commit.scale_mismatch {
                        // Left to the next draw.
                        self.update_tracker.force_dirty(RENDER_TARGET_STATE_INDEX);
                    }
                    if let Some(t0) = t_post {
                        let ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
                        if prof {
                            ryujinx_common::performance_counter::perf_prof::record_gpu_m_post(ns);
                        }
                        if sample_draw {
                            draw_diag::record_sampled_ns(draw_diag::POST_SPEC, ns);
                        }
                    }
                    return;
                }
            }

            if commit.scale_mismatch {
                // Binding textures changed scale of the bound render targets,
                // correct the render target scale and rebind.
                self.update_render_target_state_with_remap(
                    state,
                    spec,
                    blend_manager,
                    deps,
                    RenderTargetUpdateFlags::UPDATE_ALL,
                    None,
                    remap_gen,
                );
                if let Some(t0) = t_post {
                    let ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
                    if prof {
                        ryujinx_common::performance_counter::perf_prof::record_gpu_m_post(ns);
                    }
                    if sample_draw {
                        draw_diag::record_sampled_ns(draw_diag::POST_SPEC, ns);
                    }
                }
            } else {
                if let Some(t0) = t_post {
                    let ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
                    if prof {
                        ryujinx_common::performance_counter::perf_prof::record_gpu_m_post(ns);
                    }
                    if sample_draw {
                        draw_diag::record_sampled_ns(draw_diag::POST_SPEC, ns);
                    }
                }
                break;
            }
        }

        let mut cur_cache_gen = if !unaligned_changed
            && !any_scale_mismatch
            && deps.buffer_cache.structure_generation() == pre_struct_gen
        {
            cache_gen
        } else {
            deps.buffer_cache.removal_generation()
        };
        let capabilities = deps.context.capabilities();
        let (uses_bda, writes_raw) = self.current_shader.as_ref().map_or((false, false), |s| {
            (s.uses_global_bda, s.uses_global_bda_write)
        });
        let reads_raw = uses_bda && capabilities.supports_buffer_device_address;
        static DRAW_TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let force_all_ubos = *DRAW_TRACE
            .get_or_init(|| std::env::var_os("RYUJINX_DRAW_TRACE").is_some())
            || crate::frame_dump::is_active();
        let fuse_ubo_resolve = !reads_raw && !force_all_ubos;
        if !fuse_ubo_resolve {
            let t_resolve_ubo = sample_draw.then(std::time::Instant::now);
            if force_all_ubos {
                deps.buffer_manager
                    .resolve_all_pending_gp_ubos(deps.buffer_cache, deps.memory_manager);
            } else {
                cur_cache_gen = deps
                    .buffer_manager
                    .resolve_active_pending_gp_ubos_with_gens(
                        deps.buffer_cache,
                        deps.memory_manager,
                        remap_gen,
                        cur_cache_gen,
                    );
            }
            draw_diag::record_sampled_instant(draw_diag::RESOLVE_UBO, t_resolve_ubo);
        }
        let mut searches = false;
        if reads_raw {
            let t_bda = (prof || sample_draw).then(std::time::Instant::now);
            deps.buffer_manager
                .restore_evicted_graphics_buffers(deps.buffer_cache);
            let sequence = deps
                .guest_writes
                .prepare_bda_sync(deps.context, deps.buffer_cache);
            searches = deps.buffer_cache.is_bda_search_due(sequence);
            let bm_ptr = std::ptr::from_ref(deps.buffer_manager) as usize;
            if self.last_bda_bm_ptr != bm_ptr {
                self.last_bda_bm_ptr = bm_ptr;
                self.last_bda_sync_key = None;
                self.last_bda_writes_raw = false;
                self.last_bda_l1_addr = 0;
            }
            let channel_rebind_gen = deps.buffer_manager.channel_rebind_generation();
            if self.last_bda_channel_rebind_gen != channel_rebind_gen {
                self.last_bda_channel_rebind_gen = channel_rebind_gen;
                self.bda_l1_needs_rebind = true;
            }
            deps.check_excluded_bl_ranges();
            let bda_key = BdaSyncKey::capture(deps);
            let cur_unoverlaid_gen =
                crate::memory::bda_page_table::bda_unoverlaid_gen_for_mm(deps.memory_manager.id());
            let write_overlay_ok = !writes_raw
                || (self.last_bda_writes_raw && self.last_bda_unoverlaid_gen == cur_unoverlaid_gen);
            let page_table_clean = self.last_bda_l1_addr != 0
                && self.last_bda_sync_key == Some(bda_key)
                && write_overlay_ok;
            if page_table_clean {
                if self.bda_l1_needs_rebind
                    || deps.support_buffer_updater.bda_page_table_address() != self.last_bda_l1_addr
                {
                    deps.support_buffer_updater
                        .set_bda_page_table_address(self.last_bda_l1_addr);
                    self.bda_l1_needs_rebind = false;
                }
                if deps.buffer_cache.has_pending_bda_sync(sequence) {
                    deps.buffer_cache.synchronize_bda_buffers(sequence);
                }
            } else {
                deps.support_buffer_updater.sync_bda_page_table(
                    deps.context.renderer(),
                    deps.buffer_cache,
                    deps.texture_cache,
                    deps.memory_manager,
                    sequence,
                    writes_raw,
                );
                let l1_addr = deps.support_buffer_updater.bda_page_table_address();
                self.last_bda_l1_addr = l1_addr;
                self.bda_l1_needs_rebind = false;
                if l1_addr == 0 {
                    self.last_bda_sync_key = None;
                    self.last_bda_writes_raw = false;
                } else {
                    self.last_bda_sync_key = Some(BdaSyncKey::capture(deps));
                    let after_unoverlaid_gen =
                        crate::memory::bda_page_table::bda_unoverlaid_gen_for_mm(
                            deps.memory_manager.id(),
                        );
                    if writes_raw {
                        self.last_bda_writes_raw = true;
                        self.last_bda_unoverlaid_gen = after_unoverlaid_gen;
                    } else if !(self.last_bda_writes_raw
                        && self.last_bda_unoverlaid_gen == after_unoverlaid_gen)
                    {
                        self.last_bda_writes_raw = false;
                    }
                }
            }
            if let Some(t0) = t_bda {
                let ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
                if prof {
                    ryujinx_common::performance_counter::perf_prof::record_gpu_m_bda(ns);
                }
                if sample_draw {
                    draw_diag::record_sampled_ns(draw_diag::BDA, ns);
                }
            }
        }
        let t_buf = (prof || sample_draw).then(std::time::Instant::now);
        let pre_commit_cache_gen = fuse_ubo_resolve.then_some(cur_cache_gen);
        let pending_ubo_ctx = fuse_ubo_resolve.then_some((deps.memory_manager.as_ref(), remap_gen));
        deps.buffer_manager.commit_graphics_bindings_with_cache_gen(
            deps.context.renderer(),
            deps.buffer_cache,
            capabilities,
            draw_state.draw_indexed,
            deps.support_buffer_updater,
            pre_commit_cache_gen,
            pending_ubo_ctx,
        );
        if reads_raw {
            // Only now is everything uploaded that the guest wrote before its barriers.
            deps.context
                .publish_guest_writes(&mut self.published_guest_barriers, searches);
        }
        if writes_raw {
            // The draw is about to write to anything that was exposed above.
            deps.context.bump_bda_write_epoch();
        }
        if let Some(t0) = t_buf {
            let ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
            if prof {
                ryujinx_common::performance_counter::perf_prof::record_gpu_commit_buf(ns);
            }
            if sample_draw {
                draw_diag::record_sampled_ns(draw_diag::CBUF, ns);
            }
        }
    }

    /// Returns the cached linear DRAM backing `(base, size)` for
    /// [`GraphicsCbufReader`], refreshed once whenever `memory_manager.id()` or
    /// `physical_memory.cpu_remap_generation()` changes (and returning `None`
    /// when `cpu_remap_generation() == 0` so callers query lazily per commit).
    #[inline]
    fn cached_cbuf_backing(
        &mut self,
        memory_manager: &MemoryManager,
        physical_memory: &PhysicalMemory,
    ) -> Option<(usize, usize)> {
        refresh_cbuf_backing(
            &mut self.cbuf_backing_mm_id,
            &mut self.cbuf_backing_cpu_remap_gen,
            &mut self.cbuf_backing_base,
            &mut self.cbuf_backing_size,
            &mut self.cbuf_page_cache,
            memory_manager,
            physical_memory,
        )
    }

    /// Commits the texture manager's graphics bindings, resolving packed
    /// texture handles out of each stage's bound constant buffer(s) (mirrors C#
    /// `TextureManager.CommitGraphicsBindings`).
    #[cfg(test)]
    fn commit_texture_bindings(
        &mut self,
        deps: &mut StateUpdaterDeps<'_, R>,
    ) -> GraphicsBindingsCommit {
        let remap_gen = deps.memory_manager.remap_generation();
        self.commit_texture_bindings_with_remap(deps, remap_gen)
    }

    fn commit_texture_bindings_with_remap(
        &mut self,
        deps: &mut StateUpdaterDeps<'_, R>,
        remap_gen: u64,
    ) -> GraphicsBindingsCommit {
        // Handles without an explicit slot are in the default one.
        let default_slot = deps.texture_manager.graphics().texture_buffer_index();
        let has_current_shader = self.current_shader.is_some();
        if let Some(shader) = &self.current_shader {
            let shader_ptr = Arc::as_ptr(shader);
            let same_prog = self.current_tex_cb_tbi == default_slot
                && self.current_tex_cb_program.as_ref().is_some_and(|prev| {
                    prev.strong_count() > 0 && std::ptr::eq(prev.as_ptr(), shader_ptr)
                });
            if !same_prog {
                let cache_slot = tex_cb_masks_slot(shader_ptr as usize, default_slot);
                let cached = self.tex_cb_masks_cache[cache_slot]
                    .as_ref()
                    .filter(|entry| {
                        entry.tbi == default_slot
                            && entry.program.strong_count() > 0
                            && std::ptr::eq(entry.program.as_ptr(), shader_ptr)
                    })
                    .map(|entry| entry.masks);
                let masks = cached.unwrap_or_else(|| {
                    let computed = compute_graphics_tex_cb_slot_masks(shader, default_slot);
                    self.tex_cb_masks_cache[cache_slot] = Some(TexCbMasksCacheEntry {
                        program: Arc::downgrade(shader),
                        tbi: default_slot,
                        masks: computed,
                    });
                    computed
                });
                self.current_tex_cb_masks = masks;
                self.current_tex_cb_tbi = default_slot;
                self.current_tex_cb_program = Some(Arc::downgrade(shader));
                self.cached_rt_stamps_gen = u64::MAX;
            }
            deps.buffer_manager.resolve_pending_gp_ubo_masks(
                deps.buffer_cache,
                deps.memory_manager,
                &self.current_tex_cb_masks.all_cb_slots,
            );
        } else {
            self.cached_rt_stamps_gen = u64::MAX;
        }

        let cached_backing = self.cached_cbuf_backing(deps.memory_manager, deps.physical_memory);
        let masks = if has_current_shader {
            self.current_tex_cb_masks
        } else {
            let rt_all = if self.texture_handles_in_root_table
                || default_slot == crate::constants::AMPERE_ROOT_TABLE_SLOT
            {
                [RT_WORDS_ALL; SHADER_STAGES]
            } else {
                [RT_WORDS_NONE; SHADER_STAGES]
            };
            GraphicsTexCbMasks {
                all_cb_slots: [u32::MAX; SHADER_STAGES],
                single_tex_cb_slots: [u32::MAX; SHADER_STAGES],
                single_tex_rt_words: rt_all,
                img_cb_slots: [u32::MAX; SHADER_STAGES],
                img_rt_words: rt_all,
                any_uses_root_table: !rt_word_is_zero(rt_all[0]),
            }
        };
        let tex_uses_root_table = masks.any_uses_root_table;
        let (root_table_gen, stage_rt_stamps, image_rt_stamps) = if tex_uses_root_table {
            let rt_gen = deps.support_buffer_updater.root_table_generation();
            let snap_hit = self
                .cached_rt_snapshot
                .as_ref()
                .is_some_and(|&(cached_gen, _)| cached_gen == rt_gen);
            if !snap_hit {
                self.cached_rt_snapshot = deps
                    .support_buffer_updater
                    .root_table_snapshot()
                    .map(|arc| (rt_gen, arc));
            }
            if has_current_shader && self.cached_rt_stamps_gen == rt_gen {
                (rt_gen, self.cached_rt_tex_stamps, self.cached_rt_img_stamps)
            } else {
                let word_gens = Some(deps.support_buffer_updater.root_table_word_generations());
                let mut tex_stamps = [0u64; SHADER_STAGES];
                let mut img_stamps = [0u64; SHADER_STAGES];
                for s in 0..SHADER_STAGES {
                    tex_stamps[s] =
                        fold_rt_word_stamp(masks.single_tex_rt_words[s], rt_gen, word_gens);
                    img_stamps[s] = fold_rt_word_stamp(masks.img_rt_words[s], rt_gen, word_gens);
                }
                if has_current_shader {
                    self.cached_rt_stamps_gen = rt_gen;
                    self.cached_rt_tex_stamps = tex_stamps;
                    self.cached_rt_img_stamps = img_stamps;
                }
                (rt_gen, tex_stamps, img_stamps)
            }
        } else {
            (0, [0u64; SHADER_STAGES], [0u64; SHADER_STAGES])
        };

        let default_spec;
        let spec_state: &ShaderSpecializationState = if let Some(shader) = &self.current_shader {
            &shader.specialization_state
        } else {
            default_spec = ShaderSpecializationState::new_graphics(
                &GpuChannelGraphicsState::default(),
                None,
                None,
            );
            &default_spec
        };

        let buffer_manager: &BufferManager = deps.buffer_manager;
        let memory_manager: &MemoryManager = deps.memory_manager;
        let root_table = if tex_uses_root_table {
            self.cached_rt_snapshot.as_ref().map(|(_, arc)| &**arc)
        } else {
            None
        };
        let mut reader = GraphicsCbufReader::new(
            buffer_manager,
            memory_manager,
            root_table,
            root_table_gen,
            self.current_shader
                .as_ref()
                .map_or(&[], |shader| &shader.shaders),
            masks.single_tex_cb_slots,
        )
        .with_precomputed_rt_stamps(stage_rt_stamps, masks.img_cb_slots, image_rt_stamps)
        .with_all_cb_slot_masks(masks.all_cb_slots)
        .with_gpu_remap_gen(remap_gen);
        if let Some((base, size)) = cached_backing {
            reader = reader.with_cached_backing(base, size);
            if has_current_shader {
                reader = reader.with_persistent_page_cache(&mut self.cbuf_page_cache);
            }
        }

        deps.texture_manager.commit_graphics_bindings(
            deps.context.renderer(),
            reader,
            memory_manager,
            deps.physical_memory,
            deps.texture_pool_cache,
            deps.sampler_pool_cache,
            deps.texture_cache,
            Some(deps.buffer_cache),
            spec_state,
            Some(deps.support_buffer_updater),
        )
    }

    /// Invalidates both ways of [`Self::last_gp_sb_snaps`].
    #[inline]
    fn clear_gp_sb_snaps(&mut self) {
        self.last_gp_sb_snaps[0].clear();
        self.last_gp_sb_snaps[1].clear();
    }

    /// Lock-free zero-`Arc` check for whether every active mapped CB sub-range
    /// in `cb_slot_masks` is already `fully_contains`-covered by `track_bufs`,
    /// letting [`Self::update_storage_buffers`] reuse `ssbo_cb_track_bufs`
    /// across streaming UBO offset advances inside the same physical ring buffer.
    #[inline]
    fn ssbo_cb_track_bufs_cover_masks(
        buffer_manager: &BufferManager,
        cb_slot_masks: &[u32; SHADER_STAGES],
        track_bufs: &[Arc<Buffer>],
    ) -> bool {
        for (stage, &stage_mask) in cb_slot_masks.iter().enumerate() {
            let mut mask = stage_mask;
            if mask == 0 {
                continue;
            }
            let use_mask = buffer_manager.get_graphics_uniform_buffer_use_mask(stage);
            while mask != 0 {
                let cb_slot = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                if cb_slot >= TOTAL_GP_UNIFORM_BUFFERS {
                    return false;
                }
                if (use_mask & (1u32 << cb_slot)) == 0 {
                    continue;
                }
                let bounds = buffer_manager.get_uniform_buffer_bounds(false, stage, cb_slot);
                for i in 0..bounds.range.count() {
                    let sub = bounds.range.get_sub_range(i);
                    let sub_addr = sub.address();
                    let sub_size = sub.size();
                    if sub_addr == crate::memory::PTE_UNMAPPED || sub_size == 0 {
                        continue;
                    }
                    if !track_bufs
                        .iter()
                        .any(|existing| existing.fully_contains(sub_addr, sub_size))
                    {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// Collects and deduplicates the physical [`Buffer`]s backing every
    /// graphics CB slot selected by `cb_slot_masks` for exact per-buffer
    /// `force_dirty_gen` and `has_non_ubo_gpu_write()` tracking, reusing any
    /// already-held enclosing `Arc<Buffer>` in `out_bufs` or lock-free
    /// `BufferManager::cached_graphics_ubo_buffer` at `cache_gen` before
    /// querying `buffer_cache.find_buffer_arc`. Returns `false` if any mapped
    /// slot is uncached or partially covered (requiring global fallback).
    fn collect_ssbo_cb_track_bufs(
        buffer_manager: &BufferManager,
        buffer_cache: &BufferCache,
        cache_gen: u64,
        cb_slot_masks: &[u32; SHADER_STAGES],
        out_bufs: &mut Vec<Arc<Buffer>>,
    ) -> bool {
        let mut used_len = 0usize;
        for (stage, &stage_mask) in cb_slot_masks.iter().enumerate() {
            let mut mask = stage_mask;
            if mask == 0 {
                continue;
            }
            let use_mask = buffer_manager.get_graphics_uniform_buffer_use_mask(stage);
            while mask != 0 {
                let cb_slot = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                if cb_slot >= TOTAL_GP_UNIFORM_BUFFERS {
                    out_bufs.clear();
                    return false;
                }
                if (use_mask & (1u32 << cb_slot)) == 0 {
                    continue;
                }
                let bounds = buffer_manager.get_uniform_buffer_bounds(false, stage, cb_slot);
                for i in 0..bounds.range.count() {
                    let sub = bounds.range.get_sub_range(i);
                    let sub_addr = sub.address();
                    let sub_size = sub.size();
                    if sub_addr == crate::memory::PTE_UNMAPPED || sub_size == 0 {
                        continue;
                    }
                    if out_bufs[..used_len]
                        .iter()
                        .any(|existing| existing.fully_contains(sub_addr, sub_size))
                    {
                        continue;
                    }
                    if let Some(rel_pos) = out_bufs[used_len..]
                        .iter()
                        .position(|existing| existing.fully_contains(sub_addr, sub_size))
                    {
                        out_bufs.swap(used_len, used_len + rel_pos);
                        used_len += 1;
                        continue;
                    }
                    let buf = if let Some(cached) = buffer_manager
                        .cached_graphics_ubo_buffer(stage, cb_slot, cache_gen, sub_addr, sub_size)
                    {
                        Arc::clone(cached)
                    } else {
                        let Some(found) = buffer_cache.find_buffer_arc(sub_addr, sub_size) else {
                            out_bufs.clear();
                            return false;
                        };
                        if !found.fully_contains(sub_addr, sub_size) {
                            out_bufs.clear();
                            return false;
                        }
                        found
                    };
                    out_bufs.push(buf);
                    let last = out_bufs.len() - 1;
                    out_bufs.swap(used_len, last);
                    used_len += 1;
                }
            }
        }
        out_bufs.truncate(used_len);
        true
    }

    /// Resolves the mapped byte size for a graphics storage buffer binding,
    /// using the 16-way MRU verified mapped-span cache when an explicit size
    /// is present.
    #[inline]
    fn resolve_gp_storage_size(
        mapped_sizes: &mut MappedSizeCache,
        gp_mapped_spans: &mut [(u64, u64, u64); GP_MAPPED_SPAN_WAYS],
        memory_manager: &MemoryManager,
        sb_va: u64,
        explicit_raw: u64,
        remap_gen: u64,
    ) -> u32 {
        if explicit_raw != 0 {
            if sb_va != 0 && lookup_gp_mapped_span(gp_mapped_spans, sb_va, explicit_raw, remap_gen)
            {
                explicit_raw as u32
            } else if mapped_sizes.get_mapped_size(memory_manager, sb_va, explicit_raw)
                == explicit_raw
            {
                record_gp_mapped_span(gp_mapped_spans, sb_va, explicit_raw, remap_gen);
                explicit_raw as u32
            } else {
                mapped_sizes.get_mapped_size(memory_manager, sb_va, MAX_UNKNOWN_STORAGE_SIZE) as u32
            }
        } else {
            // TODO: Use full mapped size and somehow speed up buffer sync.
            mapped_sizes.get_mapped_size(memory_manager, sb_va, MAX_UNKNOWN_STORAGE_SIZE) as u32
        }
    }

    /// Updates storage buffer bindings. Mirrors C#
    /// `StateUpdater.UpdateStorageBuffers`.
    #[cfg(test)]
    fn update_storage_buffers(&mut self, deps: &mut StateUpdaterDeps<'_, R>) {
        let remap_gen = deps.memory_manager.remap_generation();
        let buf_cache_gen = deps.buffer_cache.removal_generation();
        self.update_storage_buffers_with_gens(deps, remap_gen, buf_cache_gen);
    }

    fn update_storage_buffers_with_gens(
        &mut self,
        deps: &mut StateUpdaterDeps<'_, R>,
        remap_gen: u64,
        buf_cache_gen: u64,
    ) {
        let Some(shader) = &self.current_shader else {
            return;
        };
        if !shader.graphics_has_ssbos {
            return;
        }

        let uses_cb = shader.graphics_ssbo_uses_cb;
        let root_table_stamp = shader.graphics_ssbo_uses_root_table.then(|| {
            let rt_gen = deps.support_buffer_updater.root_table_generation();
            let hit = self.cached_ssbo_rt_gen == rt_gen
                && self.cached_ssbo_rt_program.as_ref().is_some_and(|prev| {
                    prev.strong_count() > 0 && std::ptr::eq(prev.as_ptr(), Arc::as_ptr(shader))
                });
            if hit {
                self.cached_ssbo_rt_stamp
            } else {
                let stamp = fold_rt_word_indices(
                    &shader.graphics_ssbo_rt_word_indices,
                    rt_gen,
                    deps.support_buffer_updater.root_table_word_generations(),
                );
                self.cached_ssbo_rt_program = Some(Arc::downgrade(shader));
                self.cached_ssbo_rt_gen = rt_gen;
                self.cached_ssbo_rt_stamp = stamp;
                stamp
            }
        });
        let (ubo_gen, write_seq, uses_cpu_write_gen, force_dirty_gen, force_dirty_exact) =
            if uses_cb {
                let ubo_gen = if shader.graphics_ssbo_has_overflow_cb_slot {
                    deps.buffer_manager.graphics_uniform_buffer_generation()
                } else {
                    deps.buffer_manager
                        .graphics_ubo_slots_signature(&shader.graphics_ssbo_cb_slot_mask)
                };
                if self.ssbo_cb_track_valid
                    && self.ssbo_cb_track_ubo_gen == ubo_gen
                    && self.ssbo_cb_track_buf_gen == buf_cache_gen
                    && self.ssbo_cb_track_cb_masks == shader.graphics_ssbo_cb_slot_mask
                {
                    let all_cpu_only = self
                        .ssbo_cb_track_bufs
                        .iter()
                        .all(|b| !b.has_non_ubo_gpu_write());
                    let seq = if all_cpu_only {
                        deps.context.guest_cpu_write_gen()
                    } else {
                        deps.context.sequence_number() as u64
                    };
                    (
                        ubo_gen,
                        seq,
                        all_cpu_only,
                        fold_tracked_buf_fdg(&self.ssbo_cb_track_bufs),
                        true,
                    )
                } else {
                    (
                        ubo_gen,
                        deps.context.sequence_number() as u64,
                        false,
                        global_force_dirty_gen(),
                        false,
                    )
                }
            } else {
                (deps.buffer_manager.rebind_generation(), 0, false, 0, true)
            };

        let mut source = StorageBuffersSource {
            ubo_gen,
            root_table_stamp,
            write_seq,
            uses_cpu_write_gen,
            force_dirty_gen,
            force_dirty_exact,
            remap_gen,
            buf_cache_gen,
        };
        if self.storage_buffers_source == Some(source) {
            return;
        }

        let mut cur_buf_gen = buf_cache_gen;
        if self.ssbo_slot_cache_buf_gen != cur_buf_gen {
            self.ssbo_slot_cache = [[SSBO_SLOT_EMPTY; TOTAL_GP_STORAGE_BUFFERS]; SHADER_STAGES];
            self.ssbo_slot_cache_buf_gen = cur_buf_gen;
            self.last_gp_sb_snaps[0].clear();
            self.last_gp_sb_snaps[1].clear();
            self.ssbo_cb_track_bufs.clear();
            self.ssbo_cb_track_valid = false;
            self.ssbo_cb_track_failed = None;
        }

        // Eagerly arm exact per-buffer CB tracking (lock-free via
        // `cached_graphics_ubo_buffer`) so CPU-only descriptor CBs immediately
        // qualify for Tier-1 `guest_cpu_write_gen` skips across GPU-internal
        // sequence advances and ignore unrelated buffer `force_dirty` bumps.
        //
        // When a 2-draw dynamic-CB detector sees the SSBO-descriptor CB's
        // `ubo_gen` changing every draw (streaming ring-buffer CB), skip the
        // futile tracking/signature block and jump straight to
        // `resolve_sb_direct_span` + `last_gp_sb_snaps`.
        let mut resolved_all_cb_masks = false;
        if uses_cb && !shader.graphics_ssbo_has_overflow_cb_slot {
            let same_masks = self.ssbo_cb_last_masks == shader.graphics_ssbo_cb_slot_mask;
            if same_masks {
                if ubo_gen == self.ssbo_cb_last_ubo_gen {
                    self.ssbo_cb_ubo_churn_streak = 0;
                } else {
                    self.ssbo_cb_ubo_churn_streak =
                        self.ssbo_cb_ubo_churn_streak.saturating_add(1).min(2);
                }
            } else {
                self.ssbo_cb_last_masks = shader.graphics_ssbo_cb_slot_mask;
                self.ssbo_cb_ubo_churn_streak = 0;
            }
            self.ssbo_cb_last_ubo_gen = ubo_gen;
            let is_dynamic_cb = self.ssbo_cb_ubo_churn_streak >= 2;
            if is_dynamic_cb {
                self.ssbo_cb_track_valid = false;
            } else {
                let track_current = self.ssbo_cb_track_valid
                    && self.ssbo_cb_track_ubo_gen == ubo_gen
                    && self.ssbo_cb_track_buf_gen == cur_buf_gen
                    && self.ssbo_cb_track_cb_masks == shader.graphics_ssbo_cb_slot_mask;
                if !track_current {
                    let already_failed = self.ssbo_cb_track_failed
                        == Some((shader.graphics_ssbo_cb_slot_mask, ubo_gen, cur_buf_gen));
                    if !already_failed {
                        deps.buffer_manager.resolve_pending_gp_ubo_masks(
                            deps.buffer_cache,
                            deps.memory_manager,
                            &shader.graphics_ssbo_cb_slot_mask,
                        );
                        resolved_all_cb_masks = true;
                        let resolved_ubo_gen = deps
                            .buffer_manager
                            .graphics_ubo_slots_signature(&shader.graphics_ssbo_cb_slot_mask);
                        source.ubo_gen = resolved_ubo_gen;
                        self.ssbo_cb_last_ubo_gen = resolved_ubo_gen;
                        let post_resolve_gen = deps.buffer_cache.removal_generation();
                        if post_resolve_gen != cur_buf_gen {
                            cur_buf_gen = post_resolve_gen;
                            self.ssbo_slot_cache =
                                [[SSBO_SLOT_EMPTY; TOTAL_GP_STORAGE_BUFFERS]; SHADER_STAGES];
                            self.ssbo_slot_cache_buf_gen = cur_buf_gen;
                            self.last_gp_sb_snaps[0].clear();
                            self.last_gp_sb_snaps[1].clear();
                            self.ssbo_cb_track_bufs.clear();
                            self.ssbo_cb_track_valid = false;
                            self.ssbo_cb_track_failed = None;
                        }
                        let reused_track = self.ssbo_cb_track_valid
                            && self.ssbo_cb_track_buf_gen == cur_buf_gen
                            && self.ssbo_cb_track_cb_masks == shader.graphics_ssbo_cb_slot_mask
                            && Self::ssbo_cb_track_bufs_cover_masks(
                                deps.buffer_manager,
                                &shader.graphics_ssbo_cb_slot_mask,
                                &self.ssbo_cb_track_bufs,
                            );
                        let ok = reused_track
                            || Self::collect_ssbo_cb_track_bufs(
                                deps.buffer_manager,
                                deps.buffer_cache,
                                cur_buf_gen,
                                &shader.graphics_ssbo_cb_slot_mask,
                                &mut self.ssbo_cb_track_bufs,
                            );
                        if ok {
                            self.ssbo_cb_track_valid = true;
                            self.ssbo_cb_track_cb_masks = shader.graphics_ssbo_cb_slot_mask;
                            self.ssbo_cb_track_ubo_gen = resolved_ubo_gen;
                            self.ssbo_cb_track_buf_gen = cur_buf_gen;
                            self.ssbo_cb_track_failed = None;
                            let all_cpu_only = self
                                .ssbo_cb_track_bufs
                                .iter()
                                .all(|b| !b.has_non_ubo_gpu_write());
                            source.force_dirty_gen = fold_tracked_buf_fdg(&self.ssbo_cb_track_bufs);
                            source.force_dirty_exact = true;
                            source.uses_cpu_write_gen = all_cpu_only;
                            source.write_seq = if all_cpu_only {
                                deps.context.guest_cpu_write_gen()
                            } else {
                                deps.context.sequence_number() as u64
                            };
                        } else {
                            self.ssbo_cb_track_valid = false;
                            self.ssbo_cb_track_failed = Some((
                                shader.graphics_ssbo_cb_slot_mask,
                                resolved_ubo_gen,
                                cur_buf_gen,
                            ));
                            source.force_dirty_gen = global_force_dirty_gen();
                            source.force_dirty_exact = false;
                            source.uses_cpu_write_gen = false;
                            source.write_seq = deps.context.sequence_number() as u64;
                        }
                    }
                }
            }
        }
        let mut pre_read_buf_gen = cur_buf_gen;

        let layout = &shader.gp_sb_layout;
        static SB_TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let sb_trace = *SB_TRACE.get_or_init(|| std::env::var_os("RYUJINX_DRAW_TRACE").is_some());
        let capabilities = deps.context.capabilities();

        if !layout.overflow {
            // Read up to two graphics CB descriptor spans directly from the
            // linear DRAM backing via `cbuf_page_cache.tlb` (zero bulk copies),
            // falling back to batched `physical().read()` into heap scratch
            // when a span crosses a 4 KiB page or linear backing is unavailable,
            // and compare each decoded `(sb_va, explicit_raw)` inline against
            // `last_gp_sb_descs`.
            let n = layout.entries.len();
            let cached_backing = if sb_trace {
                None
            } else {
                refresh_cbuf_backing(
                    &mut self.cbuf_backing_mm_id,
                    &mut self.cbuf_backing_cpu_remap_gen,
                    &mut self.cbuf_backing_base,
                    &mut self.cbuf_backing_size,
                    &mut self.cbuf_page_cache,
                    deps.memory_manager,
                    deps.physical_memory,
                )
            };
            let scratch = &mut *self.gp_sb_scratch;
            let mut s0_pa = crate::memory::PTE_UNMAPPED;
            let mut s1_pa = crate::memory::PTE_UNMAPPED;
            let mut s0_direct: Option<*const u8> = None;
            let mut bulk0_ok = false;
            if layout.s0_stage != u8::MAX {
                let stg = usize::from(layout.s0_stage);
                let cb = usize::from(layout.s0_slot);
                if !resolved_all_cb_masks {
                    deps.buffer_manager.resolve_pending_gp_ubo_slot(
                        deps.buffer_cache,
                        deps.memory_manager,
                        stg,
                        cb,
                    );
                }
                let bounds = deps
                    .buffer_manager
                    .get_uniform_buffer_bounds(false, stg, cb);
                if bounds.range.count() == 1 {
                    let sub = bounds.range.get_sub_range(0);
                    let sub_addr = sub.address();
                    let sub_size = sub.size();
                    if sub_addr != crate::memory::PTE_UNMAPPED && layout.s0_end <= sub_size {
                        s0_direct = cached_backing.and_then(|(b_base, b_size)| {
                            resolve_sb_direct_span(
                                b_base,
                                b_size,
                                deps.memory_manager,
                                &mut self.cbuf_page_cache.tlb,
                                sub_addr,
                                sub_size,
                                layout.s0_min,
                                layout.s0_end,
                            )
                        });
                        if s0_direct.is_none() {
                            let len = (layout.s0_end - layout.s0_min) as usize;
                            let pa = sub_addr.wrapping_add(layout.s0_min);
                            deps.memory_manager
                                .physical()
                                .read(pa, &mut scratch.bulk0[..len]);
                            s0_pa = sub_addr;
                            bulk0_ok = true;
                        }
                    }
                }
            }
            let mut s1_direct: Option<*const u8> = None;
            let mut bulk1_ok = false;
            if layout.s1_stage != u8::MAX {
                let stg = usize::from(layout.s1_stage);
                let cb = usize::from(layout.s1_slot);
                if !resolved_all_cb_masks {
                    deps.buffer_manager.resolve_pending_gp_ubo_slot(
                        deps.buffer_cache,
                        deps.memory_manager,
                        stg,
                        cb,
                    );
                }
                let bounds = deps
                    .buffer_manager
                    .get_uniform_buffer_bounds(false, stg, cb);
                if bounds.range.count() == 1 {
                    let sub = bounds.range.get_sub_range(0);
                    let sub_addr = sub.address();
                    let sub_size = sub.size();
                    if sub_addr != crate::memory::PTE_UNMAPPED && layout.s1_end <= sub_size {
                        s1_direct = cached_backing.and_then(|(b_base, b_size)| {
                            resolve_sb_direct_span(
                                b_base,
                                b_size,
                                deps.memory_manager,
                                &mut self.cbuf_page_cache.tlb,
                                sub_addr,
                                sub_size,
                                layout.s1_min,
                                layout.s1_end,
                            )
                        });
                        if s1_direct.is_none() {
                            let len = (layout.s1_end - layout.s1_min) as usize;
                            let pa = sub_addr.wrapping_add(layout.s1_min);
                            deps.memory_manager
                                .physical()
                                .read(pa, &mut scratch.bulk1[..len]);
                            s1_pa = sub_addr;
                            bulk1_ok = true;
                        }
                    }
                }
            }

            let pre_loop_gp_stamp = GpSbSnapStamp {
                remap_gen: source.remap_gen,
                buf_cache_gen: pre_read_buf_gen,
                rebind_gen: deps.buffer_manager.rebind_generation(),
                len: n as u8,
            };
            let mut inline_snap_way = if sb_trace {
                None
            } else if self.last_gp_sb_snaps[0].matches_program(pre_loop_gp_stamp, shader) {
                Some(0usize)
            } else if self.last_gp_sb_snaps[1].matches_program(pre_loop_gp_stamp, shader) {
                Some(1usize)
            } else {
                None
            };

            for (idx, entry) in layout.entries.iter().copied().enumerate() {
                let pair = if sb_trace {
                    let (sb_desc_address, sb_descriptor) = match entry.source_kind {
                        0 if bulk0_ok => {
                            let desc_off = u64::from(entry.sb_cb_offset) * 4;
                            (
                                s0_pa.wrapping_add(desc_off),
                                decode_sb_descriptor_le(
                                    &scratch.bulk0[(desc_off - layout.s0_min) as usize..],
                                ),
                            )
                        }
                        1 if bulk1_ok => {
                            let desc_off = u64::from(entry.sb_cb_offset) * 4;
                            (
                                s1_pa.wrapping_add(desc_off),
                                decode_sb_descriptor_le(
                                    &scratch.bulk1[(desc_off - layout.s1_min) as usize..],
                                ),
                            )
                        }
                        2 => (
                            0u64,
                            deps.support_buffer_updater
                                .read_root_table_sb_descriptor(i32::from(entry.sb_cb_offset)),
                        ),
                        _ => {
                            let stage = usize::from(entry.stage);
                            let cb_slot = usize::from(entry.cb_slot);
                            let desc_off = u64::from(entry.sb_cb_offset) * 4;
                            if !resolved_all_cb_masks {
                                deps.buffer_manager.resolve_pending_gp_ubo_slot(
                                    deps.buffer_cache,
                                    deps.memory_manager,
                                    stage,
                                    cb_slot,
                                );
                            }
                            let addr = deps
                                .buffer_manager
                                .get_graphics_uniform_buffer_address(stage, cb_slot)
                                .wrapping_add(desc_off);
                            (addr, read_sb_descriptor(deps.memory_manager, addr))
                        }
                    };
                    static SB_CNT: std::sync::atomic::AtomicU32 =
                        std::sync::atomic::AtomicU32::new(0);
                    let c = SB_CNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if c < 12 {
                        let sb_va = sb_descriptor.pack_address();
                        let sb_cpu = deps.memory_manager.translate(sb_va);
                        let mut sbb = [0u8; 64];
                        if sb_va != 0 && deps.memory_manager.is_mapped(sb_va) {
                            deps.memory_manager.read_bytes_into(sb_va, &mut sbb, false);
                        }
                        let sbf: [f32; 16] = core::array::from_fn(|k| {
                            f32::from_le_bytes([
                                sbb[k * 4],
                                sbb[k * 4 + 1],
                                sbb[k * 4 + 2],
                                sbb[k * 4 + 3],
                            ])
                        });
                        eprintln!(
                            "[sb-trace] #{c} stg={} slot={} cb=({},off={:#x}) desc_phys={sb_desc_address:#x} -> va={sb_va:#x}->cpu={sb_cpu:#x} sz={:#x} f={sbf:?}",
                            entry.stage,
                            entry.slot_idx,
                            entry.cb_slot,
                            entry.sb_cb_offset,
                            sb_descriptor.size
                        );
                    }
                    decode_sb_pair(sb_descriptor, entry.cb_slot)
                } else {
                    match (entry.source_kind, s0_direct, s1_direct) {
                        (0, Some(ptr), _) => {
                            let desc_off = u64::from(entry.sb_cb_offset) * 4;
                            // SAFETY: `s0_direct` covers `[s0_min, s0_end)` inside
                            // validated contiguous 4 KiB DRAM backing page(s) and
                            // `desc_off + 16 <= s0_end`.
                            unsafe {
                                decode_sb_pair_direct(
                                    ptr,
                                    (desc_off - layout.s0_min) as usize,
                                    entry.cb_slot,
                                )
                            }
                        }
                        (0, None, _) if bulk0_ok => {
                            let desc_off = u64::from(entry.sb_cb_offset) * 4;
                            decode_sb_pair(
                                decode_sb_descriptor_le(
                                    &scratch.bulk0[(desc_off - layout.s0_min) as usize..],
                                ),
                                entry.cb_slot,
                            )
                        }
                        (1, _, Some(ptr)) => {
                            let desc_off = u64::from(entry.sb_cb_offset) * 4;
                            // SAFETY: `s1_direct` covers `[s1_min, s1_end)` inside
                            // validated contiguous 4 KiB DRAM backing page(s) and
                            // `desc_off + 16 <= s1_end`.
                            unsafe {
                                decode_sb_pair_direct(
                                    ptr,
                                    (desc_off - layout.s1_min) as usize,
                                    entry.cb_slot,
                                )
                            }
                        }
                        (1, _, None) if bulk1_ok => {
                            let desc_off = u64::from(entry.sb_cb_offset) * 4;
                            decode_sb_pair(
                                decode_sb_descriptor_le(
                                    &scratch.bulk1[(desc_off - layout.s1_min) as usize..],
                                ),
                                entry.cb_slot,
                            )
                        }
                        (2, _, _) => decode_sb_pair(
                            deps.support_buffer_updater
                                .read_root_table_sb_descriptor(i32::from(entry.sb_cb_offset)),
                            entry.cb_slot,
                        ),
                        _ => {
                            let stage = usize::from(entry.stage);
                            let cb_slot = usize::from(entry.cb_slot);
                            let desc_off = u64::from(entry.sb_cb_offset) * 4;
                            if !resolved_all_cb_masks {
                                deps.buffer_manager.resolve_pending_gp_ubo_slot(
                                    deps.buffer_cache,
                                    deps.memory_manager,
                                    stage,
                                    cb_slot,
                                );
                            }
                            let direct_ptr = cached_backing.and_then(|(b_base, b_size)| {
                                let bounds = deps
                                    .buffer_manager
                                    .get_uniform_buffer_bounds(false, stage, cb_slot);
                                if bounds.range.count() != 1 {
                                    return None;
                                }
                                let sub = bounds.range.get_sub_range(0);
                                resolve_sb_direct_span(
                                    b_base,
                                    b_size,
                                    deps.memory_manager,
                                    &mut self.cbuf_page_cache.tlb,
                                    sub.address(),
                                    sub.size(),
                                    desc_off,
                                    desc_off.saturating_add(16),
                                )
                            });
                            direct_ptr.map_or_else(
                                || {
                                    let addr = deps
                                        .buffer_manager
                                        .get_graphics_uniform_buffer_address(stage, cb_slot)
                                        .wrapping_add(desc_off);
                                    decode_sb_pair(
                                        read_sb_descriptor(deps.memory_manager, addr),
                                        entry.cb_slot,
                                    )
                                },
                                |ptr| {
                                    // SAFETY: `direct_ptr` covers 16 bytes inside validated
                                    // contiguous 4 KiB DRAM backing page(s).
                                    unsafe { decode_sb_pair_direct(ptr, 0, entry.cb_slot) }
                                },
                            )
                        }
                    }
                };

                if let Some(snap_way) = inline_snap_way {
                    if self.last_gp_sb_snaps[snap_way].descs[idx] != pair {
                        scratch.cur_descs[..idx]
                            .copy_from_slice(&self.last_gp_sb_snaps[snap_way].descs[..idx]);
                        scratch.cur_descs[idx] = pair;
                        inline_snap_way = None;
                    }
                } else {
                    scratch.cur_descs[idx] = pair;
                }
            }

            if !resolved_all_cb_masks {
                let post_read_gen = deps.buffer_cache.removal_generation();
                if post_read_gen != cur_buf_gen {
                    if let Some(snap_way) = inline_snap_way.take() {
                        scratch.cur_descs[..n]
                            .copy_from_slice(&self.last_gp_sb_snaps[snap_way].descs[..n]);
                    }
                    cur_buf_gen = post_read_gen;
                    pre_read_buf_gen = post_read_gen;
                    self.ssbo_slot_cache =
                        [[SSBO_SLOT_EMPTY; TOTAL_GP_STORAGE_BUFFERS]; SHADER_STAGES];
                    self.ssbo_slot_cache_buf_gen = post_read_gen;
                    self.last_gp_sb_snaps[0].clear();
                    self.last_gp_sb_snaps[1].clear();
                    if uses_cb
                        && self.ssbo_cb_track_valid
                        && self.ssbo_cb_track_bufs.iter().all(|b| !b.is_disposed())
                    {
                        self.ssbo_cb_track_buf_gen = post_read_gen;
                    } else {
                        self.ssbo_cb_track_bufs.clear();
                        self.ssbo_cb_track_valid = false;
                        self.ssbo_cb_track_failed = None;
                        if uses_cb {
                            source.force_dirty_gen = global_force_dirty_gen();
                            source.force_dirty_exact = false;
                            source.uses_cpu_write_gen = false;
                            source.write_seq = deps.context.sequence_number() as u64;
                        }
                    }
                }
            }

            if let Some(snap_way) = inline_snap_way {
                let way_bound_ok = snap_way == 0
                    || layout.entries.iter().enumerate().all(|(idx, entry)| {
                        let stage = usize::from(entry.stage);
                        let slot_idx = usize::from(entry.slot_idx);
                        if slot_idx >= TOTAL_GP_STORAGE_BUFFERS {
                            return false;
                        }
                        let (sb_va, explicit_raw) = self.last_gp_sb_snaps[1].descs[idx];
                        let is_write = entry
                            .flags
                            .contains(ryujinx_graphics_shader::enums::BufferUsageFlags::WRITE);
                        self.ssbo_slot_cache[stage][slot_idx]
                            == (sb_va, explicit_raw, source.remap_gen, is_write)
                    });
                if way_bound_ok {
                    if snap_way == 1 {
                        self.last_gp_sb_snaps.swap(0, 1);
                    }
                    if draw_diag::enabled() {
                        draw_diag::record_gp_sb_snap(true);
                    }
                    source.buf_cache_gen = pre_read_buf_gen;
                    self.storage_buffers_source = Some(source);
                    return;
                }
                scratch.cur_descs[..n].copy_from_slice(&self.last_gp_sb_snaps[snap_way].descs[..n]);
            }
            if draw_diag::enabled() {
                draw_diag::record_gp_sb_snap(false);
            }
            let gp_stamp = GpSbSnapStamp {
                remap_gen: source.remap_gen,
                buf_cache_gen: pre_read_buf_gen,
                rebind_gen: deps.buffer_manager.rebind_generation(),
                len: n as u8,
            };

            for (idx, entry) in layout.entries.iter().copied().enumerate() {
                let (sb_va, explicit_raw) = scratch.cur_descs[idx];
                let stage = usize::from(entry.stage);
                let slot_idx = usize::from(entry.slot_idx);
                let is_write = entry
                    .flags
                    .contains(ryujinx_graphics_shader::enums::BufferUsageFlags::WRITE);
                let slot_key = (sb_va, explicit_raw, source.remap_gen, is_write);
                if slot_idx < TOTAL_GP_STORAGE_BUFFERS
                    && self.ssbo_slot_cache[stage][slot_idx] == slot_key
                {
                    continue;
                }

                let size = Self::resolve_gp_storage_size(
                    &mut self.mapped_sizes,
                    &mut self.gp_mapped_spans,
                    deps.memory_manager,
                    sb_va,
                    explicit_raw,
                    source.remap_gen,
                );

                deps.buffer_manager.set_graphics_storage_buffer(
                    deps.buffer_cache,
                    deps.memory_manager,
                    capabilities,
                    stage,
                    slot_idx,
                    sb_va,
                    u64::from(size),
                    entry.flags,
                );

                let post_buf_gen = deps.buffer_cache.removal_generation();
                if post_buf_gen != cur_buf_gen {
                    cur_buf_gen = post_buf_gen;
                    self.ssbo_slot_cache =
                        [[SSBO_SLOT_EMPTY; TOTAL_GP_STORAGE_BUFFERS]; SHADER_STAGES];
                    self.ssbo_slot_cache_buf_gen = post_buf_gen;
                }
                if slot_idx < TOTAL_GP_STORAGE_BUFFERS {
                    self.ssbo_slot_cache[stage][slot_idx] = slot_key;
                }
            }

            if cur_buf_gen == pre_read_buf_gen {
                if !self.last_gp_sb_snaps[0].is_program(shader) {
                    self.last_gp_sb_snaps.swap(0, 1);
                }
                let snap0 = &mut self.last_gp_sb_snaps[0];
                if !snap0.is_program(shader) {
                    snap0.program = Some(Arc::downgrade(shader));
                }
                snap0.stamp = gp_stamp;
                snap0.descs[..n].copy_from_slice(&scratch.cur_descs[..n]);
            } else {
                self.last_gp_sb_snaps[0].clear();
                self.last_gp_sb_snaps[1].clear();
                if uses_cb {
                    if self.ssbo_cb_track_valid
                        && self.ssbo_cb_track_bufs.iter().all(|b| !b.is_disposed())
                    {
                        self.ssbo_cb_track_buf_gen = cur_buf_gen;
                    } else {
                        self.ssbo_cb_track_bufs.clear();
                        self.ssbo_cb_track_valid = false;
                        self.ssbo_cb_track_failed = None;
                        source.force_dirty_gen = global_force_dirty_gen();
                        source.force_dirty_exact = false;
                        source.uses_cpu_write_gen = false;
                        source.write_seq = deps.context.sequence_number() as u64;
                    }
                }
            }
            // Includes the buffers created for the bindings themselves.
            source.buf_cache_gen = cur_buf_gen;
            self.storage_buffers_source = Some(source);
            return;
        }

        if draw_diag::enabled() {
            draw_diag::record_gp_sb_snap(false);
        }
        self.last_gp_sb_snaps[0].clear();
        self.last_gp_sb_snaps[1].clear();

        for stage in 0..SHADER_STAGES {
            if shader.graphics_ssbo_stage_mask & (1u8 << stage) == 0 {
                continue;
            }
            let Some(info) = shader
                .shaders
                .get(stage + 1)
                .and_then(Option::as_ref)
                .and_then(|s| s.info.as_ref())
            else {
                continue;
            };

            for sb in &info.s_buffers {
                let sb_descriptor =
                    if i32::from(sb.sb_cb_slot) == crate::constants::AMPERE_ROOT_TABLE_SLOT {
                        deps.support_buffer_updater
                            .read_root_table_sb_descriptor(i32::from(sb.sb_cb_offset))
                    } else {
                        let cb_slot = usize::from(sb.sb_cb_slot);
                        let desc_off = u64::from(sb.sb_cb_offset) * 4;
                        if !resolved_all_cb_masks {
                            deps.buffer_manager.resolve_pending_gp_ubo_slot(
                                deps.buffer_cache,
                                deps.memory_manager,
                                stage,
                                cb_slot,
                            );
                        }
                        let addr = deps
                            .buffer_manager
                            .get_graphics_uniform_buffer_address(stage, cb_slot)
                            .wrapping_add(desc_off);
                        read_sb_descriptor(deps.memory_manager, addr)
                    };

                let (sb_va, explicit_raw) = decode_sb_pair(sb_descriptor, sb.sb_cb_slot);
                let slot_idx = usize::from(sb.slot);
                let is_write = sb
                    .flags
                    .contains(ryujinx_graphics_shader::enums::BufferUsageFlags::WRITE);
                let slot_key = (sb_va, explicit_raw, source.remap_gen, is_write);
                if slot_idx < TOTAL_GP_STORAGE_BUFFERS
                    && self.ssbo_slot_cache[stage][slot_idx] == slot_key
                {
                    continue;
                }

                let size = Self::resolve_gp_storage_size(
                    &mut self.mapped_sizes,
                    &mut self.gp_mapped_spans,
                    deps.memory_manager,
                    sb_va,
                    explicit_raw,
                    source.remap_gen,
                );

                deps.buffer_manager.set_graphics_storage_buffer(
                    deps.buffer_cache,
                    deps.memory_manager,
                    capabilities,
                    stage,
                    slot_idx,
                    sb_va,
                    u64::from(size),
                    sb.flags,
                );

                let post_buf_gen = deps.buffer_cache.removal_generation();
                if post_buf_gen != cur_buf_gen {
                    cur_buf_gen = post_buf_gen;
                    self.ssbo_slot_cache =
                        [[SSBO_SLOT_EMPTY; TOTAL_GP_STORAGE_BUFFERS]; SHADER_STAGES];
                    self.ssbo_slot_cache_buf_gen = post_buf_gen;
                }
                if slot_idx < TOTAL_GP_STORAGE_BUFFERS {
                    self.ssbo_slot_cache[stage][slot_idx] = slot_key;
                }
            }
        }

        if uses_cb && cur_buf_gen != pre_read_buf_gen {
            if self.ssbo_cb_track_valid && self.ssbo_cb_track_bufs.iter().all(|b| !b.is_disposed())
            {
                self.ssbo_cb_track_buf_gen = cur_buf_gen;
            } else {
                self.ssbo_cb_track_bufs.clear();
                self.ssbo_cb_track_valid = false;
                self.ssbo_cb_track_failed = None;
                source.force_dirty_gen = global_force_dirty_gen();
                source.force_dirty_exact = false;
                source.uses_cpu_write_gen = false;
                source.write_seq = deps.context.sequence_number() as u64;
            }
        }
        // Recompute `source.ubo_gen` after any lazy CB slots were resolved so
        // the next draw hits `storage_buffers_source` on its resolved stamp.
        if uses_cb && !shader.graphics_ssbo_has_overflow_cb_slot {
            source.ubo_gen = deps
                .buffer_manager
                .graphics_ubo_slots_signature(&shader.graphics_ssbo_cb_slot_mask);
            if self.ssbo_cb_track_valid {
                self.ssbo_cb_track_ubo_gen = source.ubo_gen;
            }
        }
        // Includes the buffers created for the bindings themselves.
        source.buf_cache_gen = cur_buf_gen;
        self.storage_buffers_source = Some(source);
    }

    // -----------------------------------------------------------------------
    // Simple state updaters
    // -----------------------------------------------------------------------

    /// Updates tessellation state based on the guest GPU state. Mirrors C#
    /// `StateUpdater.UpdateTessellationState`.
    fn update_tessellation_state(
        &mut self,
        state: &State,
        spec: &mut SpecializationStateUpdater<R>,
        deps: &mut StateUpdaterDeps<'_, R>,
    ) {
        let patch_vertices = state.field::<i32>(offset_of!(ThreedClassState, patch_vertices));
        let outer = state.field::<[f32; 4]>(offset_of!(ThreedClassState, tess_outer_level));
        let inner = state.field::<[f32; 2]>(offset_of!(ThreedClassState, tess_inner_level));
        let tess_mode = state.field::<u32>(offset_of!(ThreedClassState, tess_mode));

        self.pipeline.patch_control_points = patch_vertices as u32;

        deps.support_buffer_updater
            .set_tessellation_levels(outer, inner);

        deps.context
            .renderer()
            .pipeline()
            .set_patch_parameters(patch_vertices, &outer, &inner);

        self.change_spec(spec, |spec| {
            spec.set_tessellation_mode(ShaderTessMode { packed: tess_mode });
            spec.set_patch_control_points(patch_vertices.clamp(1, 32) as u32);
        });
    }

    /// Updates transform feedback buffer state based on the guest GPU state.
    /// Mirrors C# `StateUpdater.UpdateTfBufferState`.
    fn update_tf_buffer_state(state: &State, deps: &mut StateUpdaterDeps<'_, R>) {
        for index in 0..TOTAL_TRANSFORM_FEEDBACK_BUFFERS {
            let tfb = state.field::<TfBufferState>(
                offset_of!(ThreedClassState, tf_buffer_state) + index * size_of::<TfBufferState>(),
            );

            if !bool::from(tfb.enable) {
                deps.buffer_manager.set_transform_feedback_buffer(
                    deps.buffer_cache,
                    deps.memory_manager,
                    index,
                    0,
                    0,
                );

                continue;
            }

            deps.buffer_manager.set_transform_feedback_buffer(
                deps.buffer_cache,
                deps.memory_manager,
                index,
                tfb.address.pack(),
                u64::from(tfb.size as u32),
            );
        }
    }

    /// Updates rasterizer primitive discard state based on guest GPU state.
    /// Mirrors C# `StateUpdater.UpdateRasterizerState`.
    fn update_rasterizer_state(&mut self, state: &State, deps: &mut StateUpdaterDeps<'_, R>) {
        let enable = read_bool(state, offset_of!(ThreedClassState, rasterize_enable));
        self.pipeline.rasterizer_discard = !enable;
        deps.context
            .renderer()
            .pipeline()
            .set_rasterizer_discard(!enable);
    }

    /// Updates host depth clamp state based on current GPU state. Mirrors C#
    /// `StateUpdater.UpdateDepthClampState`.
    fn update_depth_clamp_state(&mut self, state: &State, deps: &mut StateUpdaterDeps<'_, R>) {
        let clip = ViewVolumeClipControl::from_bits_retain(
            state.field::<u32>(offset_of!(ThreedClassState, view_volume_clip_control)),
        );
        let clamp = !clip.contains(ViewVolumeClipControl::DEPTH_CLAMP_DISABLED);

        self.pipeline.depth_clamp_enable = clamp;
        deps.context.renderer().pipeline().set_depth_clamp(clamp);
    }

    /// Updates host alpha test state based on current GPU state. Mirrors C#
    /// `StateUpdater.UpdateAlphaTestState`.
    fn update_alpha_test_state(
        &mut self,
        state: &State,
        spec: &mut SpecializationStateUpdater<R>,
        deps: &mut StateUpdaterDeps<'_, R>,
    ) {
        let enable = read_bool(state, offset_of!(ThreedClassState, alpha_test_enable));
        let reference = state.field::<f32>(offset_of!(ThreedClassState, alpha_test_ref));
        let func =
            compare_op_from_raw(state.field::<u32>(offset_of!(ThreedClassState, alpha_test_func)));

        deps.context
            .renderer()
            .pipeline()
            .set_alpha_test(enable, reference, func);

        let gs = spec.graphics_state();
        if gs.alpha_test_enable != enable
            || gs.alpha_test_reference.to_bits() != reference.to_bits()
            || gs.alpha_test_compare != func
        {
            self.change_spec(spec, |spec| spec.set_alpha_test(enable, reference, func));
        }
    }

    /// Updates host depth test state based on current GPU state. Mirrors C#
    /// `StateUpdater.UpdateDepthTestState`.
    fn update_depth_test_state(&mut self, state: &State, deps: &mut StateUpdaterDeps<'_, R>) {
        let descriptor = DepthTestDescriptor {
            test_enable: read_bool(state, offset_of!(ThreedClassState, depth_test_enable)),
            write_enable: read_bool(state, offset_of!(ThreedClassState, depth_write_enable)),
            func: compare_op_from_raw(
                state.field::<u32>(offset_of!(ThreedClassState, depth_test_func)),
            ),
        };

        let unchanged = self.pipeline.depth_test == descriptor;
        if self.needs_host_update(SYNC_DEPTH_TEST, unchanged) {
            self.pipeline.depth_test = descriptor;
            deps.context
                .renderer()
                .pipeline()
                .set_depth_test(descriptor);
        }
    }

    /// Updates host viewport transform and clipping state based on current
    /// GPU state. Mirrors C# `StateUpdater.UpdateViewportTransform`.
    fn update_viewport_transform(
        &mut self,
        state: &State,
        spec: &mut SpecializationStateUpdater<R>,
        deps: &mut StateUpdaterDeps<'_, R>,
    ) {
        let y_control =
            YControl::from_bits_retain(state.field::<u32>(offset_of!(ThreedClassState, y_control)));
        let front_face_raw = state.field::<u32>(
            offset_of!(ThreedClassState, face_state)
                + offset_of!(super::state_gal_structs::FaceState, front_face),
        );

        let disable_transform =
            state.field::<u32>(offset_of!(ThreedClassState, viewport_transform_enable)) == 0;
        let y_negate = y_control.contains(YControl::NEGATE_Y);

        self.update_front_face(y_control, front_face_raw, deps);
        self.update_depth_mode(state, deps);

        let capabilities = deps.context.capabilities();
        let scale = deps.texture_manager.render_target_scale();
        let viewports =
            Self::compute_viewports(state, scale, capabilities.supports_viewport_swizzle);

        let unchanged = self
            .last_viewports
            .iter()
            .zip(&viewports)
            .all(|(last, new)| viewport_bits_eq(last, new));
        if self.needs_host_update(SYNC_VIEWPORTS, unchanged) {
            self.last_viewports = viewports;
            deps.context.renderer().pipeline().set_viewports(&viewports);
        }

        deps.support_buffer_updater.set_viewport_transform_disable(
            viewports[0].region.width,
            viewports[0].region.height,
            scale,
            disable_transform,
        );

        // Viewport size is only used on the shader when YNegate is enabled,
        // and if the fragment shader accesses gl_FragCoord, so there's no need
        // to update it in other cases.
        if y_negate && self.fs_reads_frag_coord {
            Self::update_support_buffer_viewport_size(state, deps);
        }

        let depth_mode = self.pipeline.depth_mode == DepthMode::MinusOneToOne;
        self.change_spec(spec, |spec| {
            spec.set_viewport_transform_disable(disable_transform);
            spec.set_depth_mode(depth_mode);
            spec.set_y_negate_enabled(y_negate);
        });
    }

    /// Computes the host viewports for all 16 viewport slots from the guest
    /// registers (the loop body of C# `UpdateViewportTransform`).
    fn compute_viewports(
        state: &State,
        render_target_scale: f32,
        supports_viewport_swizzle: bool,
    ) -> [Viewport; TOTAL_VIEWPORTS] {
        let y_control =
            YControl::from_bits_retain(state.field::<u32>(offset_of!(ThreedClassState, y_control)));
        let disable_transform =
            state.field::<u32>(offset_of!(ThreedClassState, viewport_transform_enable)) == 0;
        let y_negate = y_control.contains(YControl::NEGATE_Y);

        std::array::from_fn(|index| {
            if disable_transform {
                let scissor = state.field::<ScreenScissorState>(offset_of!(
                    ThreedClassState,
                    screen_scissor_state
                ));

                let r_scale = render_target_scale;
                let scissor_rect = Rectangle::new(
                    0.0,
                    0.0,
                    f32::from(scissor.x + scissor.width) * r_scale,
                    f32::from(scissor.y + scissor.height) * r_scale,
                );

                return Viewport::new(
                    scissor_rect,
                    ViewportSwizzle::PositiveX,
                    ViewportSwizzle::PositiveY,
                    ViewportSwizzle::PositiveZ,
                    ViewportSwizzle::PositiveW,
                    0.0,
                    1.0,
                );
            }

            let transform = state.field::<ViewportTransform>(
                offset_of!(ThreedClassState, viewport_transform)
                    + index * size_of::<ViewportTransform>(),
            );
            let extents = state.field::<ViewportExtents>(
                offset_of!(ThreedClassState, viewport_extents)
                    + index * size_of::<ViewportExtents>(),
            );

            let scale_x = transform.scale_x.abs();
            let mut scale_y = transform.scale_y;

            if y_negate {
                scale_y = -scale_y;
            }

            if !supports_viewport_swizzle
                && transform.unpack_swizzle_y() == ViewportSwizzle::NegativeY
            {
                scale_y = -scale_y;
            }

            let mut x = transform.translate_x - scale_x;
            let mut y = transform.translate_y - scale_y;

            let mut width = scale_x * 2.0;
            let mut height = scale_y * 2.0;

            let scale = render_target_scale;
            if scale != 1.0 {
                x *= scale;
                y *= scale;
                width *= scale;
                height *= scale;
            }

            let region = Rectangle::new(x, y, width, height);

            let swizzle_x = transform.unpack_swizzle_x();
            let swizzle_y = transform.unpack_swizzle_y();
            let swizzle_z = transform.unpack_swizzle_z();
            let swizzle_w = transform.unpack_swizzle_w();

            let mut depth_near = extents.depth_near;
            let mut depth_far = extents.depth_far;

            if transform.scale_z < 0.0 {
                core::mem::swap(&mut depth_near, &mut depth_far);
            }

            Viewport::new(
                region, swizzle_x, swizzle_y, swizzle_z, swizzle_w, depth_near, depth_far,
            )
        })
    }

    /// Updates the depth mode (0 to 1 or -1 to 1) based on the current
    /// viewport and depth mode register state. Mirrors C#
    /// `StateUpdater.UpdateDepthMode`.
    fn update_depth_mode(&mut self, state: &State, deps: &mut StateUpdaterDeps<'_, R>) {
        let mode = get_depth_mode(state);

        let unchanged = self.pipeline.depth_mode == mode;
        if self.needs_host_update(SYNC_DEPTH_MODE, unchanged) {
            self.pipeline.depth_mode = mode;
            deps.context.renderer().pipeline().set_depth_mode(mode);
        }
    }

    /// Updates polygon mode state based on current GPU state. Mirrors C#
    /// `StateUpdater.UpdatePolygonMode`.
    fn update_polygon_mode(&mut self, state: &State, deps: &mut StateUpdaterDeps<'_, R>) {
        let front = polygon_mode_from_raw(
            state.field::<u32>(offset_of!(ThreedClassState, polygon_mode_front)),
        );
        let back = polygon_mode_from_raw(
            state.field::<u32>(offset_of!(ThreedClassState, polygon_mode_back)),
        );

        deps.context
            .renderer()
            .pipeline()
            .set_polygon_mode(front, back);
    }

    /// Updates host depth bias (also called polygon offset) state based on
    /// current GPU state. Mirrors C# `StateUpdater.UpdateDepthBiasState`.
    fn update_depth_bias_state(&mut self, state: &State, deps: &mut StateUpdaterDeps<'_, R>) {
        let depth_bias =
            state.field::<DepthBiasState>(offset_of!(ThreedClassState, depth_bias_state));

        let factor = state.field::<f32>(offset_of!(ThreedClassState, depth_bias_factor));
        let units = state.field::<f32>(offset_of!(ThreedClassState, depth_bias_units));
        let clamp = state.field::<f32>(offset_of!(ThreedClassState, depth_bias_clamp));

        let mut enables = PolygonModeMask::empty();
        if bool::from(depth_bias.point_enable) {
            enables |= PolygonModeMask::POINT;
        }
        if bool::from(depth_bias.line_enable) {
            enables |= PolygonModeMask::LINE;
        }
        if bool::from(depth_bias.fill_enable) {
            enables |= PolygonModeMask::FILL;
        }

        self.pipeline.bias_enable = enables;
        deps.context
            .renderer()
            .pipeline()
            .set_depth_bias(enables, factor, units / 2.0, clamp);
    }

    /// Updates host stencil test state based on current GPU state. Mirrors C#
    /// `StateUpdater.UpdateStencilTestState`.
    fn update_stencil_test_state(&mut self, state: &State, deps: &mut StateUpdaterDeps<'_, R>) {
        const TEST: usize = offset_of!(ThreedClassState, stencil_test_state);
        const BACK: usize = offset_of!(ThreedClassState, stencil_back_test_state);
        type TestState = super::state_gal_structs::StencilTestState;
        type BackState = super::state_gal_structs::StencilBackTestState;

        let back_masks =
            state.field::<StencilBackMasks>(offset_of!(ThreedClassState, stencil_back_masks));

        let test_enable = state.field::<u32>(TEST + offset_of!(TestState, enable)) & 1 != 0;
        let front_s_fail =
            stencil_op_from_raw(state.field::<u32>(TEST + offset_of!(TestState, front_s_fail)));
        let front_dp_fail =
            stencil_op_from_raw(state.field::<u32>(TEST + offset_of!(TestState, front_dp_fail)));
        let front_dp_pass =
            stencil_op_from_raw(state.field::<u32>(TEST + offset_of!(TestState, front_dp_pass)));
        let front_func =
            compare_op_from_raw(state.field::<u32>(TEST + offset_of!(TestState, front_func)));
        let front_func_ref = state.field::<i32>(TEST + offset_of!(TestState, front_func_ref));
        let front_func_mask = state.field::<i32>(TEST + offset_of!(TestState, front_func_mask));
        let front_mask = state.field::<i32>(TEST + offset_of!(TestState, front_mask));

        let two_sided = state.field::<u32>(BACK + offset_of!(BackState, two_sided)) & 1 != 0;

        let (
            back_func,
            back_s_fail,
            back_dp_pass,
            back_dp_fail,
            back_func_ref,
            back_func_mask,
            back_mask,
        );

        if two_sided {
            back_func =
                compare_op_from_raw(state.field::<u32>(BACK + offset_of!(BackState, back_func)));
            back_s_fail =
                stencil_op_from_raw(state.field::<u32>(BACK + offset_of!(BackState, back_s_fail)));
            back_dp_pass =
                stencil_op_from_raw(state.field::<u32>(BACK + offset_of!(BackState, back_dp_pass)));
            back_dp_fail =
                stencil_op_from_raw(state.field::<u32>(BACK + offset_of!(BackState, back_dp_fail)));
            back_func_ref = back_masks.func_ref;
            back_func_mask = back_masks.func_mask;
            back_mask = back_masks.mask;
        } else {
            back_func = front_func;
            back_s_fail = front_s_fail;
            back_dp_pass = front_dp_pass;
            back_dp_fail = front_dp_fail;
            back_func_ref = front_func_ref;
            back_func_mask = front_func_mask;
            back_mask = front_mask;
        }

        let descriptor = StencilTestDescriptor {
            test_enable,
            front_func,
            front_s_fail,
            front_dp_pass,
            front_dp_fail,
            front_func_ref,
            front_func_mask,
            front_mask,
            back_func,
            back_s_fail,
            back_dp_pass,
            back_dp_fail,
            back_func_ref,
            back_func_mask,
            back_mask,
        };

        let unchanged = self.pipeline.stencil_test == descriptor;
        if self.needs_host_update(SYNC_STENCIL, unchanged) {
            self.pipeline.stencil_test = descriptor;
            deps.context
                .renderer()
                .pipeline()
                .set_stencil_test(descriptor);
        }
    }

    /// Updates user-defined clipping based on the guest GPU state. Mirrors C#
    /// `StateUpdater.UpdateUserClipState`, but also passes the mask to the shaders, as hosts
    /// without such a state clip against all planes that are written.
    fn update_user_clip_state(&mut self, state: &State, deps: &mut StateUpdaterDeps<'_, R>) {
        const { assert!(TOTAL_CLIP_DISTANCES == u8::BITS as usize) };

        let clip_enable = state.field::<u32>(offset_of!(ThreedClassState, clip_distance_enable));
        let clip_mask = clip_enable as u8 & self.vs_clip_distances_written;

        // Later vertex stages may write planes that the vertex shader does not.
        deps.support_buffer_updater
            .set_user_clip_mask(u32::from(clip_enable as u8));

        let synced = self.host_synced & SYNC_USER_CLIP != 0;
        let mut changed = if synced {
            self.last_user_clip_mask ^ clip_mask
        } else {
            u8::MAX
        };
        self.last_user_clip_mask = clip_mask;
        self.host_synced |= SYNC_USER_CLIP;

        while changed != 0 {
            let i = changed.trailing_zeros();
            changed &= changed - 1;
            deps.context
                .renderer()
                .pipeline()
                .set_user_clip_distance(i as i32, clip_mask & (1 << i) != 0);
        }
    }

    /// Updates current sampler pool address and size based on guest GPU state.
    /// Mirrors C# `StateUpdater.UpdateSamplerPoolState`.
    fn update_sampler_pool_state(state: &State, deps: &mut StateUpdaterDeps<'_, R>) {
        let texture_pool =
            state.field::<PoolState>(offset_of!(ThreedClassState, texture_pool_state));
        let sampler_pool =
            state.field::<PoolState>(offset_of!(ThreedClassState, sampler_pool_state));

        let sampler_index = read_sampler_index(state);

        let maximum_id = if sampler_index == SamplerIndex::ViaHeaderIndex {
            texture_pool.maximum_id
        } else {
            sampler_pool.maximum_id
        };

        deps.texture_manager.set_graphics_sampler_pool(
            sampler_pool.address.pack(),
            maximum_id,
            sampler_index,
        );
    }

    /// Updates current texture pool address and size based on guest GPU
    /// state. Mirrors C# `StateUpdater.UpdateTexturePoolState`.
    fn update_texture_pool_state(
        &mut self,
        state: &State,
        spec: &mut SpecializationStateUpdater<R>,
        deps: &mut StateUpdaterDeps<'_, R>,
    ) {
        let texture_pool =
            state.field::<PoolState>(offset_of!(ThreedClassState, texture_pool_state));
        let tbi = effective_texture_buffer_index(state, self.is_ampere);

        deps.texture_manager
            .set_graphics_texture_pool(texture_pool.address.pack(), texture_pool.maximum_id);
        deps.texture_manager.set_graphics_texture_buffer_index(tbi);

        let new_pool = get_pool_state(state, self.is_ampere);
        if *spec.pool_state() != new_pool {
            spec.set_pool_state(new_pool);
            self.pool_state_gen = self.pool_state_gen.wrapping_add(1);
        }
    }

    /// Updates host vertex attributes based on guest GPU state. Mirrors C#
    /// `StateUpdater.UpdateVertexAttribState`.
    #[inline]
    fn update_vertex_attrib_state(
        &mut self,
        state: &State,
        spec: &mut SpecializationStateUpdater<R>,
        deps: &mut StateUpdaterDeps<'_, R>,
    ) {
        self.update_vertex_attrib_state_inner(state, spec, deps, false);
    }

    fn update_vertex_attrib_state_inner(
        &mut self,
        state: &State,
        spec: &mut SpecializationStateUpdater<R>,
        deps: &mut StateUpdaterDeps<'_, R>,
        from_vb_mask_change: bool,
    ) {
        const VA_BASE: usize = offset_of!(ThreedClassState, vertex_attrib_state);
        const VA_MASK_ALL: u32 = (1u32 << TOTAL_VERTEX_ATTRIBS) - 1;
        let vb_enable_mask = self.vb_enable_mask;
        let raw_dirty_va = std::mem::take(&mut self.va_dirty_mask);
        let mut dirty_va = raw_dirty_va & VA_MASK_ALL;
        if !from_vb_mask_change && raw_dirty_va == 0 {
            // Group 1 was marked dirty via an untracked path (e.g. native MME
            // JIT register window): conservatively inspect all host-backed slots
            // (`0..TOTAL_VERTEX_ATTRIBS`).
            dirty_va = VA_MASK_ALL;
        }

        if self.last_attrib_formats_valid && (self.host_synced & SYNC_VERTEX_ATTRIBS) != 0 {
            if let Some((ref mut prev_attribs, ref mut prev_mask_slot)) = self.vertex_attribs_source
            {
                let prev_mask = *prev_mask_slot;
                let mask_diff = prev_mask ^ vb_enable_mask;
                if dirty_va == 0 && mask_diff == 0 {
                    return;
                }
                *prev_mask_slot = vb_enable_mask;
                let supports_scaled = deps.context.capabilities().supports_scaled_vertex_formats;
                let mut host_changed = false;
                let mut formats_changed = false;
                let mut visit_va = dirty_va;
                if mask_diff != 0 && visit_va != VA_MASK_ALL {
                    let mut md = mask_diff & ((1u32 << TOTAL_VERTEX_BUFFERS) - 1);
                    while md != 0 {
                        let vb = md.trailing_zeros() as usize;
                        md &= md - 1;
                        visit_va |= self.va_by_vb_mask[vb];
                    }
                }
                visit_va &= VA_MASK_ALL;
                let mut m = visit_va;
                while m != 0 {
                    let i = m.trailing_zeros() as usize;
                    let attr_bit = 1u32 << i;
                    m &= m - 1;
                    let slot_dirty = (dirty_va & attr_bit) != 0;
                    let prev = prev_attribs[i];
                    let cur = if slot_dirty {
                        state.field::<VertexAttribState>(VA_BASE + i * 4)
                    } else {
                        prev
                    };
                    let reg_changed = slot_dirty && cur != prev;
                    if !reg_changed
                        && (mask_diff == 0
                            || (mask_diff & (1u32 << cur.unpack_buffer_index())) == 0)
                    {
                        continue;
                    }
                    if reg_changed {
                        let old_vb = prev.unpack_buffer_index() as usize;
                        let new_vb = cur.unpack_buffer_index() as usize;
                        if old_vb != new_vb {
                            if old_vb < TOTAL_VERTEX_BUFFERS {
                                self.va_by_vb_mask[old_vb] &= !attr_bit;
                            }
                            if new_vb < TOTAL_VERTEX_BUFFERS {
                                self.va_by_vb_mask[new_vb] |= attr_bit;
                            }
                        }
                        prev_attribs[i] = cur;
                    }
                    let desc =
                        Self::compute_one_vertex_attrib(cur, vb_enable_mask, supports_scaled);
                    if self.pipeline.vertex_attribs[i] != desc {
                        self.pipeline.vertex_attribs[i] = desc;
                        host_changed = true;
                    }
                    if reg_changed {
                        let fmt = cur.unpack_format();
                        if self.last_attrib_format_words[i] != fmt {
                            self.last_attrib_format_words[i] = fmt;
                            if spec.set_attribute_type_at(i, cur) {
                                formats_changed = true;
                            }
                        }
                    }
                }
                if host_changed {
                    self.pipeline.vertex_attrib_count = TOTAL_VERTEX_ATTRIBS as i32;
                    deps.context
                        .renderer()
                        .pipeline()
                        .set_vertex_attribs(&self.pipeline.vertex_attribs[..TOTAL_VERTEX_ATTRIBS]);
                }
                if formats_changed {
                    self.spec_state_gen += 1;
                }
                return;
            }
        }

        let attrib_state = state.field::<[VertexAttribState; 32]>(VA_BASE);
        let source = Some((attrib_state, vb_enable_mask));
        if self.vertex_attribs_source == source {
            return;
        }
        self.vertex_attribs_source = source;
        let mut by_vb = [0u32; TOTAL_VERTEX_BUFFERS];
        for (i, &attr) in attrib_state[..TOTAL_VERTEX_ATTRIBS].iter().enumerate() {
            let vb = attr.unpack_buffer_index() as usize;
            if vb < TOTAL_VERTEX_BUFFERS {
                by_vb[vb] |= 1u32 << i;
            }
        }
        *self.va_by_vb_mask = by_vb;

        let supports_scaled = deps.context.capabilities().supports_scaled_vertex_formats;
        let vertex_attribs =
            Self::compute_vertex_attribs_from_slice(&attrib_state, vb_enable_mask, supports_scaled);

        let unchanged = self.pipeline.vertex_attribs[..TOTAL_VERTEX_ATTRIBS] == vertex_attribs;
        if self.needs_host_update(SYNC_VERTEX_ATTRIBS, unchanged) {
            self.pipeline.vertex_attribs[..TOTAL_VERTEX_ATTRIBS].copy_from_slice(&vertex_attribs);
            self.pipeline.vertex_attrib_count = TOTAL_VERTEX_ATTRIBS as i32;
            deps.context
                .renderer()
                .pipeline()
                .set_vertex_attribs(&vertex_attribs);
        }

        let format_words: [u32; TOTAL_VERTEX_ATTRIBS] =
            std::array::from_fn(|i| attrib_state[i].unpack_format());
        if !self.last_attrib_formats_valid || self.last_attrib_format_words != format_words {
            self.last_attrib_format_words = format_words;
            self.last_attrib_formats_valid = true;
            self.change_spec(spec, |spec| spec.set_attribute_types(&attrib_state));
        }
    }

    /// Computes one host vertex attribute descriptor from a guest attribute
    /// register and the enabled vertex-buffer mask.
    #[inline]
    fn compute_one_vertex_attrib(
        vertex_attrib: VertexAttribState,
        vb_enable_mask: u32,
        supports_scaled_formats: bool,
    ) -> VertexAttribDescriptor {
        let buffer_index = vertex_attrib.unpack_buffer_index();

        if (vb_enable_mask & (1u32 << buffer_index)) == 0 {
            // Using a vertex buffer that doesn't exist is invalid, so
            // let's use a dummy attribute for those cases.
            return VertexAttribDescriptor {
                buffer_index: 0,
                offset: 0,
                is_zero: true,
                format: Format::R32G32B32A32Float,
            };
        }

        let mut packed_format = vertex_attrib.unpack_format();

        // The raw component type bits (C# reads them as the open
        // `VertexAttribType` enum): 3 = Sint, 4 = Uint, 5 = Uscaled,
        // 6 = Sscaled.
        let type_raw = (vertex_attrib.attribute >> 27) & 7;

        if !supports_scaled_formats {
            packed_format = match type_raw {
                5 => (4u32 << 27) | (packed_format & (0x3f << 21)), // Uscaled -> Uint
                6 => (3u32 << 27) | (packed_format & (0x3f << 21)), // Sscaled -> Sint
                _ => packed_format,
            };
        }

        let format = try_get_attrib_format(packed_format).unwrap_or_else(|| {
            tracing::debug!(
                target: "gpu",
                "Invalid attribute format 0x{:X}.",
                vertex_attrib.unpack_format()
            );

            match type_raw {
                3 => Format::R32G32B32A32Sint,
                4 => Format::R32G32B32A32Uint,
                _ => Format::R32G32B32A32Float,
            }
        });

        VertexAttribDescriptor {
            buffer_index,
            offset: vertex_attrib.unpack_offset(),
            is_zero: vertex_attrib.unpack_is_constant(),
            format,
        }
    }

    /// Computes the host vertex attribute descriptors (the loop body of C#
    /// `UpdateVertexAttribState`).
    #[cfg(test)]
    fn compute_vertex_attribs(
        state: &State,
        vb_enable_mask: u32,
        supports_scaled_formats: bool,
    ) -> [VertexAttribDescriptor; TOTAL_VERTEX_ATTRIBS] {
        let attrib_state = state
            .field::<[VertexAttribState; 32]>(offset_of!(ThreedClassState, vertex_attrib_state));
        Self::compute_vertex_attribs_from_slice(
            &attrib_state,
            vb_enable_mask,
            supports_scaled_formats,
        )
    }

    /// Computes the host vertex attribute descriptors from an already-read
    /// `[VertexAttribState; 32]` snapshot.
    fn compute_vertex_attribs_from_slice(
        attrib_state: &[VertexAttribState; 32],
        vb_enable_mask: u32,
        supports_scaled_formats: bool,
    ) -> [VertexAttribDescriptor; TOTAL_VERTEX_ATTRIBS] {
        std::array::from_fn(|index| {
            Self::compute_one_vertex_attrib(
                attrib_state[index],
                vb_enable_mask,
                supports_scaled_formats,
            )
        })
    }

    /// Updates host line width based on guest GPU state. Mirrors C#
    /// `StateUpdater.UpdateLineState`.
    fn update_line_state(&mut self, state: &State, deps: &mut StateUpdaterDeps<'_, R>) {
        let smooth = read_bool(state, offset_of!(ThreedClassState, line_smooth_enable));
        let width = if smooth {
            state.field::<f32>(offset_of!(ThreedClassState, line_width_smooth))
        } else {
            state.field::<f32>(offset_of!(ThreedClassState, line_width_aliased))
        };

        self.pipeline.line_width = width;
        deps.context
            .renderer()
            .pipeline()
            .set_line_parameters(width, smooth);
    }

    /// Updates host point size based on guest GPU state. Mirrors C#
    /// `StateUpdater.UpdatePointState`.
    fn update_point_state(
        state: &State,
        spec: &mut SpecializationStateUpdater<R>,
        deps: &mut StateUpdaterDeps<'_, R>,
    ) {
        let size = state.field::<f32>(offset_of!(ThreedClassState, point_size));
        let is_program_point_size = read_bool(
            state,
            offset_of!(ThreedClassState, vertex_program_point_size),
        );
        let enable_point_sprite =
            read_bool(state, offset_of!(ThreedClassState, point_sprite_enable));

        // TODO: Need to figure out a way to map PointCoordReplace enable bit.
        let origin =
            if state.field::<u32>(offset_of!(ThreedClassState, point_coord_replace)) & 4 == 0 {
                Origin::LowerLeft
            } else {
                Origin::UpperLeft
            };

        deps.context.renderer().pipeline().set_point_parameters(
            size,
            is_program_point_size,
            enable_point_sprite,
            origin,
        );

        spec.set_program_point_size_enable(is_program_point_size);
        spec.set_point_size(size);
    }

    /// Updates host primitive restart based on guest GPU state. Mirrors C#
    /// `StateUpdater.UpdatePrimitiveRestartState`.
    fn update_primitive_restart_state(
        &mut self,
        state: &State,
        draw_state: &DrawState,
        deps: &mut StateUpdaterDeps<'_, R>,
    ) {
        let primitive_restart = state
            .field::<PrimitiveRestartState>(offset_of!(ThreedClassState, primitive_restart_state));
        let draw_arrays = read_bool(
            state,
            offset_of!(ThreedClassState, primitive_restart_draw_arrays),
        );
        let enable =
            bool::from(primitive_restart.enable) && (draw_state.draw_indexed || draw_arrays);

        self.pipeline.primitive_restart_enable = enable;
        deps.context
            .renderer()
            .pipeline()
            .set_primitive_restart(enable, primitive_restart.index);
    }

    /// Records a verified contiguous IB arena `(va_base, va_end, pa_base)` at
    /// `ib_epoch` into the 4-way [`Self::ib_arena_mru`], resetting the MRU if
    /// `ib_l0_inv_gen` advanced (including surgical L0 invalidations).
    #[inline]
    fn record_ib_arena_mru(
        &mut self,
        contig_hint: Option<(u64, u64, u64)>,
        ib_epoch: u64,
        ib_l0_inv_gen: u64,
    ) {
        let Some((va_base, va_end, pa_base)) = contig_hint else {
            return;
        };
        if va_end <= va_base {
            return;
        }
        if self.ib_arena_mru_l0_inv_gen != ib_l0_inv_gen {
            self.ib_arena_mru.fill((0, 0, 0, u64::MAX));
            self.ib_arena_mru_l0_inv_gen = ib_l0_inv_gen;
        }
        let entry = (va_base, va_end, pa_base, ib_epoch);
        if let Some(pos) = self.ib_arena_mru.iter().position(|&e| e == entry) {
            if pos != 0 {
                self.ib_arena_mru[..=pos].rotate_right(1);
            }
            return;
        }
        self.ib_arena_mru.rotate_right(1);
        self.ib_arena_mru[0] = entry;
    }

    /// Updates host index buffer binding based on guest GPU state. Mirrors C#
    /// `StateUpdater.UpdateIndexBufferState`.
    fn update_index_buffer_state_with_gens(
        &mut self,
        state: &State,
        draw_state: &DrawState,
        deps: &mut StateUpdaterDeps<'_, R>,
        remap_gen: u64,
        cache_gen_slot: &mut u64,
    ) {
        if draw_state.index_count == 0 {
            return;
        }
        let gpu_va = state
            .field::<GpuVa>(offset_of!(ThreedClassState, index_buffer_state))
            .pack();
        let index_type = read_index_type_raw(state);
        let cache_gen = *cache_gen_slot;
        let ib_override_gen = deps.buffer_manager.index_buffer_override_gen();
        // The registers may have been written without selecting another index buffer, or
        // only changed what does not matter, such as the end address.
        let mut ib_range_set = self.is_index_range_set_with_gens(
            gpu_va,
            index_type,
            draw_state.first_index,
            draw_state.index_count,
            remap_gen,
            cache_gen,
            ib_override_gen,
        );
        let mut pre_ib_epoch: Option<u64> = None;
        if !ib_range_set {
            if let Some(prev) = self.index_buffer_source.as_mut() {
                if prev.gpu_va == gpu_va
                    && prev.index_type == index_type
                    && prev.ib_override_gen == ib_override_gen
                {
                    let epoch_ok = if prev.remap_gen == remap_gen {
                        true
                    } else {
                        let ib_epoch = deps
                            .buffer_manager
                            .resolve_ib_epoch(deps.memory_manager, remap_gen);
                        pre_ib_epoch = Some(ib_epoch);
                        prev.ib_epoch == ib_epoch
                    };
                    if epoch_ok {
                        if prev.buf_cache_gen == cache_gen {
                            let range_ok = if gpu_va == 0 {
                                prev.first_index == draw_state.first_index
                                    && prev.index_count == draw_state.index_count
                            } else {
                                let needed = compute_index_buffer_size(
                                    draw_state.first_index,
                                    draw_state.index_count,
                                    index_type,
                                );
                                let live_covered = deps
                                    .buffer_manager
                                    .index_buffer_covered_size(gpu_va, remap_gen, cache_gen);
                                needed != 0 && needed <= prev.covered_size && needed <= live_covered
                            };
                            if range_ok {
                                prev.remap_gen = remap_gen;
                                ib_range_set = true;
                            }
                        } else if gpu_va != 0 {
                            let cur_inv_gen = deps.buffer_manager.ib_l0_invalidation_gen();
                            if prev.ib_l0_inv_gen == cur_inv_gen {
                                let needed = compute_index_buffer_size(
                                    draw_state.first_index,
                                    draw_state.index_count,
                                    index_type,
                                );
                                if needed != 0 && needed <= prev.covered_size {
                                    let cur_frame = deps.context.frame_number();
                                    if let Some(covered) =
                                        deps.buffer_manager.try_revalidate_current_ib_live(
                                            gpu_va,
                                            needed,
                                            prev.ib_epoch,
                                            cache_gen,
                                            cur_frame,
                                        )
                                    {
                                        prev.buf_cache_gen = cache_gen;
                                        prev.remap_gen = remap_gen;
                                        prev.covered_size = covered;
                                        ib_range_set = true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if ib_range_set {
            #[cfg(test)]
            {
                self.ib_skips += 1;
            }
            return;
        }

        // Do not use the end address to calculate the size, because the
        // result may be much larger than the real size of the index buffer.
        // Pass the declared guest `end_address` limit separately so
        // `set_index_buffer_fast` can expand whole-buffer-clean enclosing IB
        // pools up to the guest's limit (skipping repeat re-binds on growing
        // `first_index + index_count` draws while keeping OOB reads clamped).
        let size =
            compute_index_buffer_size(draw_state.first_index, draw_state.index_count, index_type);
        let end_va = state
            .field::<GpuVa>(
                offset_of!(ThreedClassState, index_buffer_state)
                    + offset_of!(super::state_gal_structs::IndexBufferState, end_address),
            )
            .pack();
        let max_limit = if end_va >= gpu_va {
            (end_va - gpu_va).saturating_add(1).max(size)
        } else {
            size
        };

        // Probe `try_set_index_buffer_pool_inline` FIRST so contiguous mesh IBs
        // resolve directly from the compact L1d pool/hash without touching or
        // polluting the 32x2 (4 KiB) `ib_l0_cache` reserved for multi-range and
        // out-of-pool IBs.
        let cur_frame = deps.context.frame_number();
        if gpu_va != 0 && size != 0 {
            // O(1) sub-mesh `gpu_va` advance inside the already-bound enclosing
            // contiguous IB arena ahead of `resolve_ib_epoch` and pool/hash probes
            // (surviving unrelated `cache_gen` and `remap_gen` bumps when
            // `(ib_epoch, ib_l0_inv_gen)` remain unchanged).
            if let Some(prev) = self.index_buffer_source.as_mut() {
                if prev.contig_va_end != 0
                    && prev.ib_override_gen == ib_override_gen
                    && gpu_va >= prev.contig_va_base
                    && gpu_va
                        .checked_add(size)
                        .is_some_and(|req_end| req_end <= prev.contig_va_end)
                {
                    let contig_epoch_ok = if prev.remap_gen == remap_gen {
                        true
                    } else {
                        let ib_epoch = pre_ib_epoch.unwrap_or_else(|| {
                            let epoch = deps
                                .buffer_manager
                                .resolve_ib_epoch(deps.memory_manager, remap_gen);
                            pre_ib_epoch = Some(epoch);
                            epoch
                        });
                        prev.ib_epoch == ib_epoch
                            && prev.ib_l0_inv_gen == deps.buffer_manager.ib_l0_invalidation_gen()
                    };
                    if contig_epoch_ok {
                        if let Some(covered_size) =
                            deps.buffer_manager.try_update_ib_contig_arena_offset(
                                gpu_va,
                                size,
                                max_limit,
                                prev.contig_va_base,
                                prev.contig_va_end,
                                prev.contig_pa_base,
                                index_type_from_raw(index_type),
                                prev.ib_epoch,
                                cache_gen,
                                cur_frame,
                            )
                        {
                            prev.gpu_va = gpu_va;
                            prev.first_index = draw_state.first_index;
                            prev.index_count = draw_state.index_count;
                            prev.index_type = index_type;
                            prev.remap_gen = remap_gen;
                            prev.buf_cache_gen = cache_gen;
                            prev.covered_size = covered_size;
                            return;
                        }
                    }
                }
                // O(1) sub-mesh `gpu_va` advance inside the already-bound enclosing
                // multi-range IB slab: updates only offset/size on `BufferManager`
                // without probing pool/hash caches.
                if prev.multi_slab_size != 0
                    && prev.buf_cache_gen == cache_gen
                    && prev.ib_override_gen == ib_override_gen
                    && gpu_va >= prev.multi_va_base
                    && gpu_va.checked_add(size).is_some_and(|req_end| {
                        req_end
                            <= prev
                                .multi_va_base
                                .saturating_add(u64::from(prev.multi_slab_size))
                    })
                {
                    let ib_epoch_ok = if prev.remap_gen == remap_gen {
                        true
                    } else {
                        let ib_epoch = pre_ib_epoch.unwrap_or_else(|| {
                            let epoch = deps
                                .buffer_manager
                                .resolve_ib_epoch(deps.memory_manager, remap_gen);
                            pre_ib_epoch = Some(epoch);
                            epoch
                        });
                        if prev.ib_epoch == ib_epoch {
                            prev.remap_gen = remap_gen;
                            true
                        } else {
                            false
                        }
                    };
                    if ib_epoch_ok {
                        if let Some(covered_size) =
                            deps.buffer_manager.try_update_ib_multi_slot_offset(
                                prev.multi_pool_idx,
                                prev.multi_slot_gen,
                                gpu_va,
                                size,
                                max_limit,
                                index_type_from_raw(index_type),
                                prev.ib_epoch,
                                cache_gen,
                            )
                        {
                            prev.gpu_va = gpu_va;
                            prev.first_index = draw_state.first_index;
                            prev.index_count = draw_state.index_count;
                            prev.index_type = index_type;
                            prev.covered_size = covered_size;
                            return;
                        }
                    }
                }
            }

            let ib_epoch = pre_ib_epoch.unwrap_or_else(|| {
                let epoch = deps
                    .buffer_manager
                    .resolve_ib_epoch(deps.memory_manager, remap_gen);
                pre_ib_epoch = Some(epoch);
                epoch
            });
            let cur_ib_l0_inv_gen = deps.buffer_manager.ib_l0_invalidation_gen();

            // 8-way contiguous IB arena MRU ahead of pool/hash probes: handles
            // alternating geometry arenas in O(1) without touching `ib_region_hash`.
            if self.ib_arena_mru_l0_inv_gen == cur_ib_l0_inv_gen {
                if let Some(req_end) = gpu_va.checked_add(size) {
                    for way in 0..IB_ARENA_MRU_WAYS {
                        let (va_base, va_end, pa_base, entry_epoch) = self.ib_arena_mru[way];
                        if va_end != 0
                            && entry_epoch == ib_epoch
                            && gpu_va >= va_base
                            && req_end <= va_end
                        {
                            if let Some(covered_size) =
                                deps.buffer_manager.try_update_ib_contig_arena_offset(
                                    gpu_va,
                                    size,
                                    max_limit,
                                    va_base,
                                    va_end,
                                    pa_base,
                                    index_type_from_raw(index_type),
                                    ib_epoch,
                                    cache_gen,
                                    cur_frame,
                                )
                            {
                                if way != 0 {
                                    self.ib_arena_mru[..=way].rotate_right(1);
                                }
                                self.index_buffer_source = Some(IndexBufferSource::new(
                                    gpu_va,
                                    draw_state.first_index,
                                    draw_state.index_count,
                                    index_type,
                                    remap_gen,
                                    ib_epoch,
                                    cur_ib_l0_inv_gen,
                                    cache_gen,
                                    covered_size,
                                    ib_override_gen,
                                    Some((va_base, va_end, pa_base)),
                                    None,
                                ));
                                return;
                            }
                            break;
                        }
                    }
                }
            } else {
                self.ib_arena_mru.fill((0, 0, 0, u64::MAX));
                self.ib_arena_mru_l0_inv_gen = cur_ib_l0_inv_gen;
            }

            if let Some((post_cache_gen, covered_size)) = deps
                .buffer_manager
                .try_set_index_buffer_pool_inline_with_refresh(
                    deps.buffer_cache,
                    gpu_va,
                    size,
                    max_limit,
                    index_type_from_raw(index_type),
                    ib_epoch,
                    cache_gen,
                    cur_frame,
                )
            {
                let multi_hint = deps
                    .buffer_manager
                    .current_ib_multi_slab_hint(ib_epoch, post_cache_gen);
                let contig_hint = if multi_hint.is_none() {
                    deps.buffer_manager.current_ib_contig_arena_hint(ib_epoch)
                } else {
                    None
                };
                self.record_ib_arena_mru(contig_hint, ib_epoch, cur_ib_l0_inv_gen);
                *cache_gen_slot = post_cache_gen;
                self.index_buffer_source = Some(IndexBufferSource::new(
                    gpu_va,
                    draw_state.first_index,
                    draw_state.index_count,
                    index_type,
                    remap_gen,
                    ib_epoch,
                    cur_ib_l0_inv_gen,
                    post_cache_gen,
                    covered_size,
                    ib_override_gen,
                    contig_hint,
                    multi_hint,
                ));
                return;
            }

            let cache_gen = deps.buffer_cache.removal_generation();
            *cache_gen_slot = cache_gen;
            let l0_gens = (ib_epoch, cur_ib_l0_inv_gen);
            if self.ib_l0_cache_gens == l0_gens {
                if !self.ib_l0_cache_empty {
                    let set_idx = ib_l0_set(gpu_va);
                    let set = &mut self.ib_l0_cache[set_idx];
                    let hit_way = if set[0].as_ref().is_some_and(|e| {
                        e.gpu_va == gpu_va
                            && e.index_type == index_type
                            && e.binding.covers(size, max_limit)
                    }) {
                        Some(0)
                    } else if set[1].as_ref().is_some_and(|e| {
                        e.gpu_va == gpu_va
                            && e.index_type == index_type
                            && e.binding.covers(size, max_limit)
                    }) {
                        Some(1)
                    } else {
                        None
                    };
                    if let Some(way) = hit_way {
                        if way != 0 {
                            set.swap(0, 1);
                        }
                        let mut hit_valid = None;
                        if let Some(ref mut entry) = set[0] {
                            let valid_gen = if entry.cache_gen == cache_gen {
                                Some(cache_gen)
                            } else {
                                deps.buffer_manager.try_revalidate_ib_l0_binding(
                                    deps.buffer_cache,
                                    &entry.binding,
                                    cache_gen,
                                    cur_frame,
                                )
                            };
                            if let Some(valid_gen) = valid_gen {
                                entry.cache_gen = valid_gen;
                                deps.buffer_manager.apply_ib_l0_binding(
                                    &entry.binding,
                                    gpu_va,
                                    size,
                                    index_type_from_raw(index_type),
                                    ib_epoch,
                                    valid_gen,
                                );
                                hit_valid = Some((valid_gen, entry.binding.covered_size()));
                            }
                        }
                        if let Some((valid_gen, covered_size)) = hit_valid {
                            *cache_gen_slot = valid_gen;
                            let multi_hint = deps
                                .buffer_manager
                                .current_ib_multi_slab_hint(ib_epoch, valid_gen);
                            let contig_hint = if multi_hint.is_none() {
                                deps.buffer_manager.current_ib_contig_arena_hint(ib_epoch)
                            } else {
                                None
                            };
                            self.record_ib_arena_mru(contig_hint, ib_epoch, cur_ib_l0_inv_gen);
                            self.index_buffer_source = Some(IndexBufferSource::new(
                                gpu_va,
                                draw_state.first_index,
                                draw_state.index_count,
                                index_type,
                                remap_gen,
                                ib_epoch,
                                cur_ib_l0_inv_gen,
                                valid_gen,
                                covered_size,
                                ib_override_gen,
                                contig_hint,
                                multi_hint,
                            ));
                            return;
                        }
                    }
                }
            } else {
                if !self.ib_l0_cache_empty {
                    self.ib_l0_cache.fill([None, None]);
                    self.ib_l0_cache_empty = true;
                }
                self.ib_l0_cache_gens = l0_gens;
            }
        }

        let resolved_ib_epoch = pre_ib_epoch.unwrap_or_else(|| {
            deps.buffer_manager
                .resolve_ib_epoch(deps.memory_manager, remap_gen)
        });

        let live_cache_gen = deps.buffer_cache.removal_generation();
        let (post_cache_gen, covered_size, ib_epoch) =
            deps.buffer_manager.set_index_buffer_after_inline_miss(
                deps.buffer_cache,
                deps.memory_manager,
                gpu_va,
                size,
                max_limit,
                index_type_from_raw(index_type),
                remap_gen,
                resolved_ib_epoch,
                live_cache_gen,
                cur_frame,
            );
        let post_ib_l0_inv_gen = deps.buffer_manager.ib_l0_invalidation_gen();

        if gpu_va != 0 && size != 0 {
            if let Some(binding) =
                deps.buffer_manager
                    .current_ib_l0_binding(gpu_va, ib_epoch, post_cache_gen)
            {
                let post_gens = (ib_epoch, post_ib_l0_inv_gen);
                if self.ib_l0_cache_gens != post_gens {
                    if !self.ib_l0_cache_empty {
                        self.ib_l0_cache.fill([None, None]);
                    }
                    self.ib_l0_cache_gens = post_gens;
                }
                let set_idx = ib_l0_set(gpu_va);
                let set = &mut self.ib_l0_cache[set_idx];
                let entry = Some(IbL0CacheEntry {
                    gpu_va,
                    index_type,
                    cache_gen: post_cache_gen,
                    binding,
                });
                if set[0]
                    .as_ref()
                    .is_some_and(|e| e.gpu_va == gpu_va && e.index_type == index_type)
                {
                    set[0] = entry;
                } else {
                    set[1] = set[0].take();
                    set[0] = entry;
                }
                self.ib_l0_cache_empty = false;
            }
        }

        *cache_gen_slot = post_cache_gen;
        let multi_hint = deps
            .buffer_manager
            .current_ib_multi_slab_hint(ib_epoch, post_cache_gen);
        let contig_hint = if multi_hint.is_none() {
            deps.buffer_manager.current_ib_contig_arena_hint(ib_epoch)
        } else {
            None
        };
        self.record_ib_arena_mru(contig_hint, ib_epoch, post_ib_l0_inv_gen);
        self.index_buffer_source = Some(IndexBufferSource::new(
            gpu_va,
            draw_state.first_index,
            draw_state.index_count,
            index_type,
            remap_gen,
            ib_epoch,
            post_ib_l0_inv_gen,
            post_cache_gen,
            covered_size,
            ib_override_gen,
            contig_hint,
            multi_hint,
        ));
    }

    /// Updates host vertex buffer bindings based on guest GPU state. Mirrors
    /// C# `StateUpdater.UpdateVertexBufferState`.
    #[allow(clippy::too_many_arguments)]
    fn update_vertex_buffer_state_with_gens(
        &mut self,
        state: &State,
        draw_state: &mut DrawState,
        spec: &mut SpecializationStateUpdater<R>,
        deps: &mut StateUpdaterDeps<'_, R>,
        remap_gen: u64,
        cache_gen_slot: &mut u64,
    ) {
        const VB_STATE: usize = offset_of!(ThreedClassState, vertex_buffer_state);
        let index_type_raw = read_index_type_raw(state);

        let first_vertex = state.field::<u32>(offset_of!(ThreedClassState, first_vertex));
        let first_instance = state.field::<u32>(offset_of!(ThreedClassState, first_instance));
        let buf_cache_gen = *cache_gen_slot;
        let same_registers = self.vb_synced_reg_gen == self.vb_reg_gen;
        let window = VbWindow::of_draw(index_type_raw, first_vertex, first_instance, draw_state);
        let vb_epoch = deps
            .buffer_manager
            .resolve_vb_epoch(deps.memory_manager, remap_gen);
        let cur_vb_l0_inv_gen = deps.buffer_manager.vb_l0_invalidation_gen();
        let l0_invalidated = self.vb_cache_l0_inv_gen != cur_vb_l0_inv_gen;
        let mut stale_buf_gen_mask = 0u16;
        if l0_invalidated {
            self.vb_slot_cache = [None; TOTAL_VERTEX_BUFFERS];
            self.vb_slot_buf_gen = [u64::MAX; TOTAL_VERTEX_BUFFERS];
            self.vb_slot_contig_arena
                .fill([VbContigArena::EMPTY; VB_SLOT_CONTIG_ARENA_WAYS]);
            self.vb_all_slots_buf_gen = u64::MAX;
            self.vb_cache_l0_inv_gen = cur_vb_l0_inv_gen;
            self.vb_unlimited_mask = 0;
            self.vb_all_cover_mask = 0;
            self.vb_cover = None;
        } else {
            if self.vb_all_slots_buf_gen != buf_cache_gen {
                let clean_for_reval = if same_registers {
                    self.enabled_vb_mask
                } else if self.vb_dirty_slot_mask == u16::MAX {
                    0
                } else {
                    self.enabled_vb_mask & !self.vb_dirty_slot_mask
                };
                let mut reval_mask = 0u16;
                let mut m = self.enabled_vb_mask;
                while m != 0 {
                    let idx = m.trailing_zeros() as usize;
                    m &= m - 1;
                    if self.vb_slot_buf_gen[idx] != buf_cache_gen {
                        let bit = 1u16 << idx;
                        stale_buf_gen_mask |= bit;
                        if (clean_for_reval & bit) != 0
                            && matches!(
                                self.vb_slot_cache[idx],
                                Some(CachedVbSlot::Enabled { packed_meta, .. })
                                    if (packed_meta & VB_META_MAPPED) != 0
                            )
                        {
                            reval_mask |= bit;
                        }
                    }
                }
                if reval_mask != 0 {
                    let cur_frame = deps.context.frame_number();
                    let failed_mask = deps.buffer_manager.try_revalidate_enabled_vb_slots_live(
                        reval_mask,
                        vb_epoch,
                        buf_cache_gen,
                        cur_frame,
                    );
                    let revalidated_mask = reval_mask & !failed_mask;
                    let mut rev = revalidated_mask;
                    while rev != 0 {
                        let idx = rev.trailing_zeros() as usize;
                        rev &= rev - 1;
                        self.vb_slot_buf_gen[idx] = buf_cache_gen;
                    }
                    stale_buf_gen_mask &= !revalidated_mask;
                    if stale_buf_gen_mask == 0 {
                        self.vb_all_slots_buf_gen = buf_cache_gen;
                    }
                }
            }
            if same_registers
                && stale_buf_gen_mask == 0
                && self.vb_cover.is_some_and(|cover| cover.covers(window))
            {
                // Other vertices of the same buffers, which are bound already.
                #[cfg(test)]
                {
                    self.vb_window_skips += 1;
                }
                return;
            }
        }
        let mut cur_buf_cache_gen = buf_cache_gen;
        let dirty_slots = if same_registers {
            0
        } else {
            std::mem::take(&mut self.vb_dirty_slot_mask)
        };
        let draw_key = pack_vb_draw_key(index_type_raw, first_vertex, first_instance, draw_state);
        let cur_frame = deps.context.frame_number();
        let frame_tag = (cur_frame & 0x7FFF_FFFF) as u32;
        let is_diag_enabled = diag_groups_enabled();

        // When no L0 remap invalidation occurred and every clean, non-stale
        // slot's cached binding already covers `window`, visit ONLY dirty or
        // stale-`buf_cache_gen` slots and preserve `vb_enable_mask` /
        // `vb_instanced_mask` / `vb_cover` for clean slots. Even on non-partial
        // visits (e.g. growing `window`), skip clean non-stale slots tracked in
        // `vb_unlimited_mask` / `vb_all_cover_mask` that already cover `window`
        // unconditionally.
        let prev_enabled_mask = self.enabled_vb_mask;
        let prev_cover = self.vb_cover;
        let partial_visit = !l0_invalidated
            && dirty_slots != u16::MAX
            && prev_cover.is_some_and(|cover| cover.covers(window));
        let skip_clean_mask = if l0_invalidated || dirty_slots == u16::MAX {
            0u16
        } else if partial_visit {
            prev_enabled_mask & !dirty_slots & !stale_buf_gen_mask
        } else {
            match window {
                VbWindow::Unlimited => {
                    self.vb_unlimited_mask & prev_enabled_mask & !dirty_slots & !stale_buf_gen_mask
                }
                VbWindow::Vertices(_) => {
                    self.vb_all_cover_mask & prev_enabled_mask & !dirty_slots & !stale_buf_gen_mask
                }
                VbWindow::Overflowing => 0u16,
            }
        };
        let mut current_enabled_mask = if dirty_slots == u16::MAX {
            0u16
        } else {
            prev_enabled_mask
        };
        let keep_mask32 = u32::from(skip_clean_mask);
        let mut vb_enable_mask = self.vb_enable_mask & keep_mask32;
        let mut vb_instanced_mask = self.vb_instanced_mask & skip_clean_mask;
        let mut visit_mask = (dirty_slots | prev_enabled_mask) & !skip_clean_mask;
        let mut incremental_cover = partial_visit.then(|| prev_cover.unwrap_or(VbCover::ALL));
        let mut need_full_cover_recompute = !partial_visit;

        while visit_mask != 0 {
            let index = visit_mask.trailing_zeros() as usize;
            let bit16 = 1u16 << index;
            let bit32 = 1u32 << index;
            visit_mask &= visit_mask - 1;

            let slot_dirty = (dirty_slots & bit16) != 0;
            let slot_buf_gen_ok = self.vb_slot_buf_gen[index] == cur_buf_cache_gen;
            let known_registers = self.vb_slot_registers[index];
            let old_slot_cover = self.vb_slot_cache[index].as_ref().map(CachedVbSlot::cover);
            let registers = if slot_dirty {
                let vb_state = state
                    .field::<VertexBufferState>(VB_STATE + index * size_of::<VertexBufferState>());
                let enabled = ((vb_state.control >> 12) & 1) != 0;
                if enabled {
                    current_enabled_mask |= bit16;
                } else {
                    current_enabled_mask &= !bit16;
                    vb_enable_mask &= !bit32;
                    vb_instanced_mask &= !bit16;
                    self.vb_unlimited_mask &= !bit16;
                    self.vb_all_cover_mask &= !bit16;
                    if !need_full_cover_recompute
                        && (prev_enabled_mask & bit16) != 0
                        && incremental_cover.is_some_and(|c| c != VbCover::ALL)
                    {
                        need_full_cover_recompute = true;
                    }
                    if matches!(self.vb_slot_cache[index], Some(CachedVbSlot::Disabled)) {
                        continue;
                    }
                    self.pipeline.vertex_buffers[index] = BufferPipelineDescriptor {
                        enable: false,
                        stride: 0,
                        divisor: 0,
                    };
                    deps.buffer_manager.set_vertex_buffer(
                        deps.buffer_cache,
                        deps.memory_manager,
                        index,
                        0,
                        0,
                        0,
                        0,
                    );
                    self.vb_slot_cache[index] = Some(CachedVbSlot::Disabled);
                    self.vb_slot_buf_gen[index] = cur_buf_cache_gen;
                    self.vb_slot_contig_arena[index] =
                        [VbContigArena::EMPTY; VB_SLOT_CONTIG_ARENA_WAYS];
                    continue;
                }
                #[cfg(test)]
                {
                    self.vb_register_reads += 1;
                }
                VbSlotRegisters::read_with_state(state, index, self.is_ampere, vb_state)
            } else {
                // Clean slot in a non-partial visit (`prev_enabled_mask & bit16 != 0`).
                if let Some(known) = known_registers {
                    known
                } else {
                    #[cfg(test)]
                    {
                        self.vb_register_reads += 1;
                    }
                    let vb_state = state.field::<VertexBufferState>(
                        VB_STATE + index * size_of::<VertexBufferState>(),
                    );
                    VbSlotRegisters::read_with_state(state, index, self.is_ampere, vb_state)
                }
            };

            // Meshes often have a dozen buffers, of which one or two change between
            // draws. The others do not have to be bound again as long as they cover
            // the vertices of this draw as well.
            if slot_buf_gen_ok && known_registers == Some(registers) {
                if let Some(
                    slot @ CachedVbSlot::Enabled {
                        divisor,
                        packed_meta,
                        ..
                    },
                ) = self.vb_slot_cache[index]
                {
                    if slot.cover().covers(window) {
                        if (packed_meta & VB_META_MAPPED) != 0 {
                            vb_enable_mask |= bit32;
                        } else {
                            vb_enable_mask &= !bit32;
                        }
                        if divisor != 0 {
                            vb_instanced_mask |= bit16;
                        } else {
                            vb_instanced_mask &= !bit16;
                        }
                        #[cfg(test)]
                        {
                            self.vb_fast_hits += 1;
                            self.vb_raw_fast_hits += 1;
                        }
                        continue;
                    }
                }
            }
            self.vb_slot_registers[index] = Some(registers);

            let address = registers.state.address.pack();
            let stride = (registers.state.control & 0xfff) as i32;

            let instanced = registers.instanced & 1 != 0;
            let divisor = if instanced {
                registers.state.divisor
            } else {
                0
            };
            if divisor != 0 {
                vb_instanced_mask |= bit16;
            } else {
                vb_instanced_mask &= !bit16;
            }

            // Ampere (`0xC797`) replaces `SET_VERTEX_STREAM_LIMIT` (`0x1f00`) with
            // direct 40-bit byte sizes in `SET_VERTEX_STREAM_SIZE_A/B` (`0x0600`).
            // On Maxwell (or when Ampere size is 0), fall back to the unchecked
            // `end_address - address + 1` calculation matching C# `StateUpdater`.
            let stream_size = registers.size.pack();
            let vb_size = if stream_size != 0 {
                stream_size
            } else {
                let end_address = registers.end_address.pack();
                end_address.wrapping_sub(address).wrapping_add(1)
            };

            let raw_meta = (stride as u16) | if instanced { VB_META_INSTANCED } else { 0 };
            let size_meta = if window == VbWindow::Unlimited {
                VB_META_UNLIMITED
            } else {
                0
            };
            let eff_draw_key = if instanced || stride == 0 {
                VB_DRAW_KEY_INDEPENDENT
            } else {
                draw_key
            };

            // Stage 1: raw-register & full-bound (`bound_size == vb_size`) fast-path
            // before `index_type_size_limit`, `compute_vertex_buffer_size_with_limit`,
            // and `probe_vb_clean_full_span_or_hint`. When only `vb_slot_buf_gen[index]`
            // is stale (unrelated `buf_cache_gen` bump), reuse `bound_size` directly
            // into `set_vertex_buffer_fast_with_hint` (which reuses live way-0 buffers).
            let mut reused_stale_size = None;
            if let Some(CachedVbSlot::Enabled {
                address: bound_address,
                vb_size: bound_vb_size,
                size: bound_size,
                draw_key: bound_draw_key,
                divisor: bound_divisor,
                packed_meta,
            }) = self.vb_slot_cache[index]
            {
                if bound_address == address
                    && bound_vb_size == vb_size
                    && bound_divisor == divisor
                    && (packed_meta & VB_META_KEY_MASK) == raw_meta
                    && ((bound_size == vb_size
                        && bound_size <= VERTEX_BUFFER_SIZE_TO_MAPPED_SIZE_THRESHOLD)
                        || bound_draw_key == eff_draw_key)
                {
                    if slot_buf_gen_ok {
                        if (packed_meta & VB_META_MAPPED) != 0 {
                            vb_enable_mask |= bit32;
                        } else {
                            vb_enable_mask &= !bit32;
                        }
                        #[cfg(test)]
                        {
                            self.vb_fast_hits += 1;
                            self.vb_raw_fast_hits += 1;
                        }
                        continue;
                    }
                    reused_stale_size = Some(bound_size);
                }
            }

            // Stage 1b: O(1) 8-way contiguous-arena sub-mesh `address` fast path:
            // when `address` moves inside any verified contiguous arena for
            // this slot and `effective_req = draw_size.min(vb_size)` satisfies
            // `0 < effective_req <= 256 MiB` and `address + effective_req <= arena.va_end`,
            // skip `compute_vertex_buffer_size_with_limit`,
            // `probe_vb_clean_full_span_or_hint`, and pool/hash probes (even when
            // raw `vb_size > 256 MiB` or `!slot_buf_gen_ok`, preserving `VbCover`
            // for `effective_req`).
            if reused_stale_size.is_none()
                && address != 0
                && vb_size != 0
                && !matches!(window, VbWindow::Overflowing)
                && !matches!(
                    self.vb_slot_cache[index],
                    Some(CachedVbSlot::Enabled {
                        address: bound_addr,
                        ..
                    }) if bound_addr == address
                )
            {
                let arenas = self.vb_slot_contig_arena[index];
                let any_arena_valid = arenas
                    .iter()
                    .any(|a| a.va_end != 0 && a.vb_epoch == vb_epoch);
                if any_arena_valid {
                    let draw_size = if draw_state.ib_streamer.has_inline_index_data()
                        || draw_state.draw_indexed
                        || stride == 0
                        || instanced
                    {
                        index_type_size_limit(
                            stride,
                            index_type_raw,
                            first_vertex,
                            draw_state,
                            instanced,
                        )
                        .map_or(vb_size, |lim| vb_size.min(lim))
                    } else {
                        let guessed = i64::from(
                            (first_instance as i32)
                                .wrapping_add(draw_state.draw_first_vertex)
                                .wrapping_add(draw_state.draw_vertex_count)
                                .wrapping_mul(stride),
                        ) as u64;
                        vb_size.min(guessed)
                    };
                    let effective_req = draw_size.min(vb_size);
                    if effective_req > 0
                        && effective_req <= VERTEX_BUFFER_SIZE_TO_MAPPED_SIZE_THRESHOLD
                    {
                        if let Some(req_end) = address.checked_add(effective_req) {
                            let matched_way = (0..VB_SLOT_CONTIG_ARENA_WAYS).find(|&w| {
                                let a = arenas[w];
                                a.va_end != 0
                                    && a.vb_epoch == vb_epoch
                                    && address >= a.va_base
                                    && req_end <= a.va_end
                            });
                            if let Some(way) = matched_way {
                                let arena = arenas[way];
                                let arena_vb_size = if vb_size
                                    <= VERTEX_BUFFER_SIZE_TO_MAPPED_SIZE_THRESHOLD
                                    && address
                                        .checked_add(vb_size)
                                        .is_some_and(|end| end <= arena.va_end)
                                {
                                    vb_size
                                } else {
                                    effective_req
                                };
                                if let Some(bound_size) =
                                    deps.buffer_manager.try_update_vb_contig_arena_offset(
                                        index,
                                        address,
                                        effective_req,
                                        arena_vb_size,
                                        stride,
                                        divisor,
                                        arena.va_base,
                                        arena.va_end,
                                        arena.pa_base,
                                        vb_epoch,
                                        cur_buf_cache_gen,
                                        cur_frame,
                                    )
                                {
                                    if way != 0 {
                                        self.vb_slot_contig_arena[index][..=way].rotate_right(1);
                                    }
                                    vb_enable_mask |= bit32;
                                    self.pipeline.vertex_buffers[index] =
                                        BufferPipelineDescriptor {
                                            enable: true,
                                            stride,
                                            divisor,
                                        };
                                    let updated = CachedVbSlot::Enabled {
                                        address,
                                        vb_size,
                                        size: bound_size,
                                        draw_key: eff_draw_key,
                                        divisor,
                                        packed_meta: raw_meta | size_meta | VB_META_MAPPED,
                                    };
                                    let new_cover = updated.cover();
                                    if new_cover.unlimited {
                                        self.vb_unlimited_mask |= bit16;
                                    } else {
                                        self.vb_unlimited_mask &= !bit16;
                                    }
                                    if new_cover == VbCover::ALL {
                                        self.vb_all_cover_mask |= bit16;
                                    } else {
                                        self.vb_all_cover_mask &= !bit16;
                                    }
                                    if !need_full_cover_recompute {
                                        if let Some(ref mut acc) = incremental_cover {
                                            if (prev_enabled_mask & bit16) == 0
                                                || *acc == VbCover::ALL
                                                || old_slot_cover.is_some_and(|old| {
                                                    new_cover.vertices <= old.vertices
                                                        && (!new_cover.unlimited || old.unlimited)
                                                })
                                            {
                                                *acc = acc.intersect(new_cover);
                                            } else {
                                                need_full_cover_recompute = true;
                                            }
                                        }
                                    }
                                    self.vb_slot_cache[index] = Some(updated);
                                    self.vb_slot_buf_gen[index] = cur_buf_cache_gen;
                                    continue;
                                }
                            }
                        }
                    }
                }
            }

            let (size, vb_region_hint) = if let Some(stale_size) = reused_stale_size {
                (stale_size, None)
            } else {
                let index_limit = index_type_size_limit(
                    stride,
                    index_type_raw,
                    first_vertex,
                    draw_state,
                    instanced,
                );

                #[cfg(test)]
                {
                    self.vb_size_computations += 1;
                }
                let (mut computed_size, mut region_hint) = compute_vertex_buffer_size_with_limit(
                    deps.memory_manager,
                    &mut self.mapped_sizes,
                    Some((
                        deps.buffer_manager,
                        index,
                        remap_gen,
                        vb_epoch,
                        cur_buf_cache_gen,
                        frame_tag,
                    )),
                    address,
                    vb_size,
                    stride,
                    first_instance,
                    draw_state,
                    instanced,
                    index_limit,
                );
                // When the draw-derived `size < vb_size` and the VB's cached
                // contiguous pool already maps and cleanly backs the entire
                // `vb_size` (`<= 256 MiB`), bind `vb_size` once (`VbCover::ALL`)
                // so growing `first_vertex` / `draw_vertex_count` stops re-binding.
                // Fused with `region_hint` so non-clean or shorter pools still
                // pass their resolved hint straight to `set_vertex_buffer_fast_with_hint`.
                if computed_size > 0
                    && computed_size < vb_size
                    && vb_size <= VERTEX_BUFFER_SIZE_TO_MAPPED_SIZE_THRESHOLD
                {
                    let skip_expand = region_hint.as_ref().is_some_and(|h| {
                        !h.can_cover_full_span(address, vb_size)
                            || deps.buffer_manager.vb_slot_way0_known_dirty_for_expand(
                                index,
                                h,
                                vb_size,
                                cur_buf_cache_gen,
                            )
                    });
                    if !skip_expand {
                        let (expanded, fused_hint) =
                            deps.buffer_manager.probe_vb_clean_full_span_or_hint(
                                index,
                                address,
                                computed_size,
                                vb_size,
                                remap_gen,
                                vb_epoch,
                                cur_buf_cache_gen,
                                frame_tag,
                                region_hint,
                            );
                        if expanded {
                            computed_size = vb_size;
                        }
                        if fused_hint.is_some() {
                            region_hint = fused_hint;
                        }
                    }
                }
                (computed_size, region_hint)
            };

            // Stage 2: resolved-size fast-path when draw-wide parameters moved
            // without altering the effective clamped size.
            if slot_buf_gen_ok {
                if let Some(CachedVbSlot::Enabled {
                    address: bound_address,
                    size: bound_size,
                    divisor: bound_divisor,
                    packed_meta,
                    ..
                }) = self.vb_slot_cache[index]
                {
                    if bound_address == address
                        && bound_size == size
                        && bound_divisor == divisor
                        && (packed_meta & VB_META_STRIDE_MASK) == (stride as u16)
                    {
                        let is_mapped = (packed_meta & VB_META_MAPPED) != 0;
                        if is_mapped {
                            vb_enable_mask |= bit32;
                        } else {
                            vb_enable_mask &= !bit32;
                        }
                        let updated = CachedVbSlot::Enabled {
                            address,
                            vb_size,
                            size,
                            draw_key: eff_draw_key,
                            divisor,
                            packed_meta: raw_meta
                                | size_meta
                                | if is_mapped { VB_META_MAPPED } else { 0 },
                        };
                        let new_cover = updated.cover();
                        if new_cover.unlimited {
                            self.vb_unlimited_mask |= bit16;
                        } else {
                            self.vb_unlimited_mask &= !bit16;
                        }
                        if new_cover == VbCover::ALL {
                            self.vb_all_cover_mask |= bit16;
                        } else {
                            self.vb_all_cover_mask &= !bit16;
                        }
                        if !need_full_cover_recompute {
                            if let Some(ref mut acc) = incremental_cover {
                                if (prev_enabled_mask & bit16) == 0
                                    || *acc == VbCover::ALL
                                    || old_slot_cover.is_some_and(|old| {
                                        new_cover.vertices <= old.vertices
                                            && (!new_cover.unlimited || old.unlimited)
                                    })
                                {
                                    *acc = acc.intersect(new_cover);
                                } else {
                                    need_full_cover_recompute = true;
                                }
                            }
                        }
                        self.vb_slot_cache[index] = Some(updated);
                        self.vb_slot_buf_gen[index] = cur_buf_cache_gen;
                        #[cfg(test)]
                        {
                            self.vb_fast_hits += 1;
                        }
                        continue;
                    }
                }
            }

            let changed_start = if is_diag_enabled {
                let n = self.diag_vb.changed;
                self.diag_vb.changed = n + 1;
                ((n & 63) == 31).then(std::time::Instant::now)
            } else {
                None
            };
            // Inline O(1) pool fast path (with inline `BufferCache` refresh
            // mirroring IB) when `size <= VERTEX_BUFFER_SIZE_TO_MAPPED_SIZE_THRESHOLD`;
            // on pool/hash miss, jump straight to `set_vertex_buffer_after_inline_miss`
            // without re-probing `vertex_buffers_pool` / `vb_region_hash` /
            // `vb_coarse_region_hash` / `vb_shared_pools` a second time.
            let (is_mapped, post_buf_cache_gen) =
                if size <= VERTEX_BUFFER_SIZE_TO_MAPPED_SIZE_THRESHOLD {
                    if let Some(post_gen) = deps
                        .buffer_manager
                        .try_set_vertex_buffer_pool_inline_with_refresh(
                            deps.buffer_cache,
                            index,
                            address,
                            size,
                            stride,
                            divisor,
                            vb_epoch,
                            cur_buf_cache_gen,
                            cur_frame,
                            vb_region_hint,
                        )
                    {
                        (true, post_gen)
                    } else {
                        let live_cache_gen = deps.buffer_cache.removal_generation();
                        deps.buffer_manager.set_vertex_buffer_after_inline_miss(
                            deps.buffer_cache,
                            deps.memory_manager,
                            index,
                            address,
                            size,
                            stride,
                            divisor,
                            remap_gen,
                            vb_epoch,
                            live_cache_gen,
                            cur_frame,
                        )
                    }
                } else {
                    // Reuses any region-cache hit from `compute_vertex_buffer_size_with_limit`
                    // so large VB changes probe `vb_region_hash` / `vb_shared_pools` once.
                    deps.buffer_manager.set_vertex_buffer_fast_with_hint(
                        deps.buffer_cache,
                        deps.memory_manager,
                        index,
                        address,
                        size,
                        stride,
                        divisor,
                        remap_gen,
                        vb_epoch,
                        cur_buf_cache_gen,
                        cur_frame,
                        vb_region_hint,
                    )
                };

            if is_mapped {
                vb_enable_mask |= bit32;
            } else {
                vb_enable_mask &= !bit32;
            }

            self.pipeline.vertex_buffers[index] = BufferPipelineDescriptor {
                enable: is_mapped,
                stride,
                divisor,
            };
            cur_buf_cache_gen = post_buf_cache_gen;
            if address != 0 {
                if !is_mapped {
                    deps.buffer_manager.track_vb_l0_span(
                        deps.memory_manager,
                        address,
                        address.saturating_add(1),
                        remap_gen,
                    );
                } else if size < vb_size {
                    let stop_va = address.saturating_add(size);
                    if size == 0 || (stop_va >> 26) != (address.saturating_add(size - 1) >> 26) {
                        deps.buffer_manager.track_vb_l0_span(
                            deps.memory_manager,
                            stop_va,
                            stop_va.saturating_add(1),
                            remap_gen,
                        );
                    }
                }
            }
            let updated = CachedVbSlot::Enabled {
                address,
                vb_size,
                size,
                draw_key: eff_draw_key,
                divisor,
                packed_meta: raw_meta | size_meta | if is_mapped { VB_META_MAPPED } else { 0 },
            };
            let new_cover = updated.cover();
            if new_cover.unlimited {
                self.vb_unlimited_mask |= bit16;
            } else {
                self.vb_unlimited_mask &= !bit16;
            }
            if new_cover == VbCover::ALL {
                self.vb_all_cover_mask |= bit16;
            } else {
                self.vb_all_cover_mask &= !bit16;
            }
            if !need_full_cover_recompute {
                if let Some(ref mut acc) = incremental_cover {
                    if (prev_enabled_mask & bit16) == 0
                        || *acc == VbCover::ALL
                        || old_slot_cover.is_some_and(|old| {
                            new_cover.vertices <= old.vertices
                                && (!new_cover.unlimited || old.unlimited)
                        })
                    {
                        *acc = acc.intersect(new_cover);
                    } else {
                        need_full_cover_recompute = true;
                    }
                }
            }
            self.vb_slot_cache[index] = Some(updated);
            self.vb_slot_buf_gen[index] = post_buf_cache_gen;
            if is_mapped {
                if let Some((va_base, va_end, pa_base)) = deps
                    .buffer_manager
                    .current_vb_contig_arena_hint(index, vb_epoch)
                {
                    let next = VbContigArena {
                        va_base,
                        va_end,
                        pa_base,
                        vb_epoch,
                    };
                    let ways = &mut self.vb_slot_contig_arena[index];
                    if let Some(pos) = ways.iter().position(|a| {
                        a.va_base == va_base && a.va_end == va_end && a.pa_base == pa_base
                    }) {
                        if pos != 0 {
                            ways[..=pos].rotate_right(1);
                        }
                        ways[0] = next;
                    } else {
                        ways.rotate_right(1);
                        ways[0] = next;
                    }
                }
            } else {
                self.vb_slot_contig_arena[index] =
                    [VbContigArena::EMPTY; VB_SLOT_CONTIG_ARENA_WAYS];
            }
            if let Some(start) = changed_start {
                self.diag_vb.changed_ns += Self::scale_group_sampled_ns(RtDiag::elapsed_ns(start));
            }
        }
        if is_diag_enabled {
            self.diag_vb.slots += u64::from(current_enabled_mask.count_ones());
        }

        *cache_gen_slot = cur_buf_cache_gen;
        self.enabled_vb_mask = current_enabled_mask;
        self.vb_all_slots_buf_gen = if cur_buf_cache_gen == buf_cache_gen {
            cur_buf_cache_gen
        } else {
            u64::MAX
        };
        self.vb_instanced_mask = vb_instanced_mask;
        self.vb_synced_reg_gen = self.vb_reg_gen;
        // Maintain `vb_cover` incrementally on `partial_visit` unless a dirty
        // slot widened coverage, disabled a constraining slot, or invalidated
        // `vb_slot_cache` mid-loop.
        self.vb_cover = if need_full_cover_recompute {
            let mut cover = Some(VbCover::ALL);
            let mut cover_mask = current_enabled_mask;
            while cover_mask != 0 {
                let index = cover_mask.trailing_zeros() as usize;
                cover_mask &= cover_mask - 1;
                if let Some(slot) = self.vb_slot_cache[index].as_ref() {
                    if let Some(ref mut acc) = cover {
                        *acc = acc.intersect(slot.cover());
                    }
                } else {
                    cover = None;
                    break;
                }
            }
            cover
        } else {
            incremental_cover
        };
        draw_state.is_any_vb_instanced = vb_instanced_mask != 0;

        if self.vb_enable_mask != vb_enable_mask {
            self.vb_enable_mask = vb_enable_mask;
            self.update_vertex_attrib_state_inner(state, spec, deps, true);
        }
    }

    /// Updates host face culling and orientation based on guest GPU state.
    /// Mirrors C# `StateUpdater.UpdateFaceState`.
    fn update_face_state(&mut self, state: &State, deps: &mut StateUpdaterDeps<'_, R>) {
        type FaceStateRegs = super::state_gal_structs::FaceState;
        const FACE: usize = offset_of!(ThreedClassState, face_state);

        let y_control =
            YControl::from_bits_retain(state.field::<u32>(offset_of!(ThreedClassState, y_control)));
        let cull_enable =
            state.field::<u32>(FACE + offset_of!(FaceStateRegs, cull_enable)) & 1 != 0;
        let front_face_raw = state.field::<u32>(FACE + offset_of!(FaceStateRegs, front_face));
        let cull_face =
            face_from_raw(state.field::<u32>(FACE + offset_of!(FaceStateRegs, cull_face)));

        let unchanged =
            self.pipeline.cull_enable == cull_enable && self.pipeline.cull_mode == cull_face;
        if self.needs_host_update(SYNC_FACE_CULL, unchanged) {
            self.pipeline.cull_enable = cull_enable;
            self.pipeline.cull_mode = cull_face;
            deps.context
                .renderer()
                .pipeline()
                .set_face_culling(cull_enable, cull_face);
        }

        self.update_front_face(y_control, front_face_raw, deps);
    }

    /// Updates the front face based on the current front face and the origin.
    /// Mirrors C# `StateUpdater.UpdateFrontFace`.
    fn update_front_face(
        &mut self,
        y_control: YControl,
        front_face_raw: u32,
        deps: &mut StateUpdaterDeps<'_, R>,
    ) {
        let is_upper_left_origin = !y_control.contains(YControl::TRIANGLE_RAST_FLIP);

        let mut front_face = front_face_from_raw(front_face_raw);

        if is_upper_left_origin {
            front_face = if front_face == FrontFace::CounterClockwise {
                FrontFace::Clockwise
            } else {
                FrontFace::CounterClockwise
            };
        }

        let unchanged = self.pipeline.front_face == front_face;
        if self.needs_host_update(SYNC_FRONT_FACE, unchanged) {
            self.pipeline.front_face = front_face;
            deps.context
                .renderer()
                .pipeline()
                .set_front_face(front_face);
        }
    }

    /// Updates host render target color masks, based on guest GPU state.
    /// This defines which color channels are written to each color buffer.
    /// Mirrors C# `StateUpdater.UpdateRtColorMask`.
    fn update_rt_color_mask(&mut self, state: &State, deps: &mut StateUpdaterDeps<'_, R>) {
        let rt_color_mask_shared =
            read_bool(state, offset_of!(ThreedClassState, rt_color_mask_shared));
        let masks = state.field::<[RtColorMask; 8]>(offset_of!(ThreedClassState, rt_color_mask));

        let mut component_masks = [0u32; TOTAL_RENDER_TARGETS];

        for index in 0..TOTAL_RENDER_TARGETS {
            let color_mask = masks[if rt_color_mask_shared { 0 } else { index }];

            let mut component_mask = u32::from(color_mask.unpack_red());
            component_mask |= if color_mask.unpack_green() { 2 } else { 0 };
            component_mask |= if color_mask.unpack_blue() { 4 } else { 0 };
            component_mask |= if color_mask.unpack_alpha() { 8 } else { 0 };

            component_masks[index] = component_mask;
        }

        let unchanged = self.pipeline.color_write_mask == component_masks;
        if self.needs_host_update(SYNC_COLOR_MASK, unchanged) {
            self.pipeline.color_write_mask = component_masks;
            deps.context
                .renderer()
                .pipeline()
                .set_render_target_color_masks(&component_masks);
        }
    }

    // -----------------------------------------------------------------------
    // Blend state
    // -----------------------------------------------------------------------

    /// Updates host render target color buffer blending state, based on guest
    /// state. Mirrors C# `StateUpdater.UpdateBlendState` (including the
    /// advanced-blend HLE path through [`AdvancedBlendManager`]).
    fn update_blend_state(
        &mut self,
        state: &State,
        spec: &mut SpecializationStateUpdater<R>,
        blend_manager: &AdvancedBlendManager,
        deps: &mut StateUpdaterDeps<'_, R>,
    ) {
        type BlendRegs = super::state_gal_structs::BlendState;
        type BlendCommonRegs = super::state_gal_structs::BlendStateCommon;
        const COMMON: usize = offset_of!(ThreedClassState, blend_state_common);

        if state.field::<u32>(offset_of!(ThreedClassState, blend_ucode_enable)) != 0 {
            let capabilities = deps.context.capabilities();
            let ucode_state = AdvancedBlendUcodeState {
                blend_ucode_size: state
                    .field::<u32>(offset_of!(ThreedClassState, blend_ucode_size)),
                blend_ucode_constants: state
                    .field::<[RgbHalf; 8]>(offset_of!(ThreedClassState, blend_ucode_constants)),
                blend_ucode_enable: state
                    .field::<u32>(offset_of!(ThreedClassState, blend_ucode_enable)),
                alpha_op: state.field::<u32>(COMMON + offset_of!(BlendCommonRegs, alpha_op)),
                alpha_src_factor: state
                    .field::<u32>(COMMON + offset_of!(BlendCommonRegs, alpha_src_factor)),
                alpha_dst_factor: state
                    .field::<u32>(COMMON + offset_of!(BlendCommonRegs, alpha_dst_factor)),
            };

            if capabilities.supports_blend_equation_advanced {
                if let Some(blend_descriptor) = blend_manager.try_get_advanced_blend(&ucode_state) {
                    // Try to HLE it using advanced blend on the host if we can.
                    deps.context
                        .renderer()
                        .pipeline()
                        .set_blend_state_advanced(blend_descriptor);
                    // That replaced the regular blend state of the host.
                    self.host_synced &= !SYNC_BLEND;
                    return;
                }
            }
            // TODO: Blend emulation fallback.
        }

        let blend_independent = read_bool(state, offset_of!(ThreedClassState, blend_independent));
        let blend_constant = read_color_f(state, offset_of!(ThreedClassState, blend_constant));

        let mut dual_source_blend_enabled = false;

        if blend_independent {
            for index in 0..TOTAL_RENDER_TARGETS {
                let enable = read_bool(
                    state,
                    offset_of!(ThreedClassState, blend_enable) + index * 4,
                );
                let base =
                    offset_of!(ThreedClassState, blend_state) + index * size_of::<BlendRegs>();
                let separate_alpha = read_bool(state, base + offset_of!(BlendRegs, separate_alpha));

                let color_op =
                    blend_op_from_raw(state.field::<u32>(base + offset_of!(BlendRegs, color_op)));
                let color_src = blend_factor_from_raw(
                    state.field::<u32>(base + offset_of!(BlendRegs, color_src_factor)),
                );
                let color_dst = blend_factor_from_raw(
                    state.field::<u32>(base + offset_of!(BlendRegs, color_dst_factor)),
                );
                // On Maxwell/Ampere hardware, when `separate_alpha == false`, the RGB
                // blend op/factors apply to alpha as well (stale `alpha_*` regs are ignored).
                let (alpha_op, alpha_src, alpha_dst) = if separate_alpha {
                    (
                        blend_op_from_raw(
                            state.field::<u32>(base + offset_of!(BlendRegs, alpha_op)),
                        ),
                        blend_factor_from_raw(
                            state.field::<u32>(base + offset_of!(BlendRegs, alpha_src_factor)),
                        ),
                        blend_factor_from_raw(
                            state.field::<u32>(base + offset_of!(BlendRegs, alpha_dst_factor)),
                        ),
                    )
                } else {
                    (color_op, color_src, color_dst)
                };

                let descriptor = BlendDescriptor {
                    enable,
                    blend_constant,
                    color_op,
                    color_src_factor: filter_blend_factor(state, color_src, index),
                    color_dst_factor: filter_blend_factor(state, color_dst, index),
                    alpha_op,
                    alpha_src_factor: filter_blend_factor(state, alpha_src, index),
                    alpha_dst_factor: filter_blend_factor(state, alpha_dst, index),
                };

                if enable
                    && (color_src.is_dual_source()
                        || color_dst.is_dual_source()
                        || alpha_src.is_dual_source()
                        || alpha_dst.is_dual_source())
                {
                    dual_source_blend_enabled = true;
                }

                self.set_host_blend_state(index, descriptor, deps);
            }
        } else {
            let separate_alpha =
                read_bool(state, COMMON + offset_of!(BlendCommonRegs, separate_alpha));
            let color_op = blend_op_from_raw(
                state.field::<u32>(COMMON + offset_of!(BlendCommonRegs, color_op)),
            );
            let color_src = blend_factor_from_raw(
                state.field::<u32>(COMMON + offset_of!(BlendCommonRegs, color_src_factor)),
            );
            let color_dst = blend_factor_from_raw(
                state.field::<u32>(COMMON + offset_of!(BlendCommonRegs, color_dst_factor)),
            );
            let (alpha_op, alpha_src, alpha_dst) = if separate_alpha {
                (
                    blend_op_from_raw(
                        state.field::<u32>(COMMON + offset_of!(BlendCommonRegs, alpha_op)),
                    ),
                    blend_factor_from_raw(
                        state.field::<u32>(COMMON + offset_of!(BlendCommonRegs, alpha_src_factor)),
                    ),
                    blend_factor_from_raw(
                        state.field::<u32>(COMMON + offset_of!(BlendCommonRegs, alpha_dst_factor)),
                    ),
                )
            } else {
                (color_op, color_src, color_dst)
            };

            let uses_dual_src = color_src.is_dual_source()
                || color_dst.is_dual_source()
                || alpha_src.is_dual_source()
                || alpha_dst.is_dual_source();

            for index in 0..TOTAL_RENDER_TARGETS {
                // On Maxwell/Ampere, `SET_BLEND[index]` (`blend_enable[index]`) is
                // per-render-target even when blend equations are shared via
                // `blend_state_common`.
                let enable = read_bool(
                    state,
                    offset_of!(ThreedClassState, blend_enable) + index * 4,
                );
                if enable && uses_dual_src {
                    dual_source_blend_enabled = true;
                }
                let descriptor = BlendDescriptor {
                    enable,
                    blend_constant,
                    color_op,
                    color_src_factor: filter_blend_factor(state, color_src, index),
                    color_dst_factor: filter_blend_factor(state, color_dst, index),
                    alpha_op,
                    alpha_src_factor: filter_blend_factor(state, alpha_src, index),
                    alpha_dst_factor: filter_blend_factor(state, alpha_dst, index),
                };
                self.set_host_blend_state(index, descriptor, deps);
            }
        }

        self.host_synced |= SYNC_BLEND;

        self.change_spec(spec, |spec| {
            spec.set_dual_source_blend_enabled(dual_source_blend_enabled);
        });
        self.update_blend_zero_mask(state, deps);
    }

    /// Sets the blend state of a render target on the host, unless it already has it.
    #[inline]
    fn set_host_blend_state(
        &mut self,
        index: usize,
        descriptor: BlendDescriptor,
        deps: &StateUpdaterDeps<'_, R>,
    ) {
        if self.host_synced & SYNC_BLEND != 0
            && blend_bits_eq(&self.pipeline.blend_descriptors[index], &descriptor)
        {
            return;
        }
        self.pipeline.blend_descriptors[index] = descriptor;
        deps.context
            .renderer()
            .pipeline()
            .set_blend_state(index as i32, descriptor);
    }

    /// Computes the per-RT 2-bit `SET_BLEND_FLOAT_OPTION` (`ZERO_TIMES_ANYTHING_IS_ZERO`)
    /// guard mask and pushes it to `SupportBuffer.bda_page_table_addr.z`.
    fn update_blend_zero_mask(&self, state: &State, deps: &mut StateUpdaterDeps<'_, R>) {
        if (state.field::<u32>(offset_of!(ThreedClassState, blend_float_option)) & 1) == 0 {
            deps.support_buffer_updater.set_blend_zero_mask(0);
            return;
        }
        let rt_control = state.field::<RtControl>(offset_of!(ThreedClassState, rt_control));
        let count = (rt_control.unpack_count() as usize).min(TOTAL_RENDER_TARGETS);
        let mut mask = 0u32;
        for index in 0..count {
            let bits = blend_zero_bits(&self.pipeline.blend_descriptors[index]);
            if bits == 0 {
                continue;
            }
            let rt_index = rt_control.unpack_permutation_index(index as i32) as usize;
            let color_regs = read_rt_color_registers(state, rt_index);
            if !is_rt_enabled_raw(color_regs.format_raw, color_regs.width_or_stride) {
                continue;
            }
            if is_float_format(color_format_info(color_regs.format_raw).format) {
                mask |= bits << (index * 2);
            }
        }
        deps.support_buffer_updater.set_blend_zero_mask(mask);
    }

    /// Fast counterpart of [`Self::update_blend_zero_mask`] using a precomputed
    /// `rt_float_mask` bitmask so [`RtPassCache`] hits skip RT register decoding.
    fn update_blend_zero_mask_with_float_mask(
        &self,
        state: &State,
        deps: &mut StateUpdaterDeps<'_, R>,
        rt_float_mask: u8,
    ) {
        if rt_float_mask == 0
            || (state.field::<u32>(offset_of!(ThreedClassState, blend_float_option)) & 1) == 0
        {
            deps.support_buffer_updater.set_blend_zero_mask(0);
            return;
        }
        let mut mask = 0u32;
        let mut active = rt_float_mask;
        while active != 0 {
            let index = active.trailing_zeros() as usize;
            active &= active - 1;
            let bits = blend_zero_bits(&self.pipeline.blend_descriptors[index]);
            if bits != 0 {
                mask |= bits << (index * 2);
            }
        }
        deps.support_buffer_updater.set_blend_zero_mask(mask);
    }

    /// Updates host logical operation state, based on guest state. Mirrors C#
    /// `StateUpdater.UpdateLogicOpState`.
    fn update_logic_op_state(&mut self, state: &State, deps: &mut StateUpdaterDeps<'_, R>) {
        type LogicRegs = super::state_gal_structs::LogicalOpState;
        const LOGIC: usize = offset_of!(ThreedClassState, logic_op_state);

        let enable = state.field::<u32>(LOGIC + offset_of!(LogicRegs, enable)) & 1 != 0;
        let op = logical_op_from_raw(state.field::<u32>(LOGIC + offset_of!(LogicRegs, logical_op)));

        // The C# `_pipeline.SetLogicOpState(enable, op)` helper.
        self.pipeline.logic_op_enable = enable;
        self.pipeline.logic_op = op;
        deps.context
            .renderer()
            .pipeline()
            .set_logic_op_state(enable, op);
    }

    /// Updates multisample state, based on guest state. Mirrors C#
    /// `StateUpdater.UpdateMultisampleState`.
    fn update_multisample_state(
        &mut self,
        state: &State,
        spec: &mut SpecializationStateUpdater<R>,
        deps: &mut StateUpdaterDeps<'_, R>,
    ) {
        let multisample_control =
            state.field::<u32>(offset_of!(ThreedClassState, multisample_control));
        let alpha_to_coverage_enable = (multisample_control & 1) != 0;
        let alpha_to_one_enable = (multisample_control & 0x10) != 0;
        let dither = read_bool(
            state,
            offset_of!(ThreedClassState, alpha_to_coverage_dither_enable),
        );

        deps.context
            .renderer()
            .pipeline()
            .set_multisample_state(MultisampleDescriptor {
                alpha_to_coverage_enable,
                alpha_to_coverage_dither_enable: dither,
                alpha_to_one_enable,
            });

        let gs = spec.graphics_state();
        if gs.alpha_to_coverage_enable != alpha_to_coverage_enable
            || gs.alpha_to_coverage_dither_enable != dither
        {
            self.change_spec(spec, |spec| {
                spec.set_alpha_to_coverage_enable(alpha_to_coverage_enable, dither);
            });
        }
    }

    /// Updates the early z flag, based on guest state. Mirrors C#
    /// `StateUpdater.UpdateEarlyZState`.
    fn update_early_z_state(state: &State, spec: &mut SpecializationStateUpdater<R>) {
        let early_z_force = read_bool(state, offset_of!(ThreedClassState, early_z_force));
        if spec.graphics_state().early_z_force != early_z_force {
            spec.set_early_z_force(early_z_force);
        }
    }

    // -----------------------------------------------------------------------
    // Scissors
    // -----------------------------------------------------------------------

    /// Updates host scissor test state based on current GPU state. Mirrors C#
    /// `StateUpdater.UpdateScissorState` (public: the render target clear path
    /// calls it).
    ///
    /// That path calls it to undo a scissor that it set on the host pipeline by itself, so
    /// this always sets all of them.
    pub fn update_scissor_state(&mut self, state: &State, deps: &mut StateUpdaterDeps<'_, R>) {
        self.host_synced &= !SYNC_SCISSORS;
        self.update_changed_scissor_state(state, deps);
    }

    /// Like [`Self::update_scissor_state`], for when nothing else set the scissors of the host
    /// pipeline since the last update.
    fn update_changed_scissor_state(&mut self, state: &State, deps: &mut StateUpdaterDeps<'_, R>) {
        let regions = Self::compute_scissors(state, deps.texture_manager.render_target_scale());
        let unchanged = self.last_scissors == regions;
        if self.needs_host_update(SYNC_SCISSORS, unchanged) {
            self.last_scissors = regions;
            deps.context.renderer().pipeline().set_scissors(&regions);
        }
    }

    /// Computes the host scissor rectangles for all 16 viewports from the
    /// guest registers (the loop body of C# `UpdateScissorState`).
    fn compute_scissors(
        state: &State,
        render_target_scale: f32,
    ) -> [Rectangle<i32>; TOTAL_VIEWPORTS] {
        const MIN_X: i32 = 0;
        const MIN_Y: i32 = 0;
        const MAX_W: i32 = 0xffff;
        const MAX_H: i32 = 0xffff;

        let screen_scissor =
            state.field::<ScreenScissorState>(offset_of!(ThreedClassState, screen_scissor_state));
        let has_screen_scissor = screen_scissor.width > 0 && screen_scissor.height > 0;
        let ss_x1 = i32::from(screen_scissor.x);
        let ss_y1 = i32::from(screen_scissor.y);
        let ss_x2 = ss_x1.saturating_add(i32::from(screen_scissor.width));
        let ss_y2 = ss_y1.saturating_add(i32::from(screen_scissor.height));
        let y_control =
            YControl::from_bits_retain(state.field::<u32>(offset_of!(ThreedClassState, y_control)));

        std::array::from_fn(|index| {
            let scissor = state.field::<ScissorState>(
                offset_of!(ThreedClassState, scissor_state) + index * size_of::<ScissorState>(),
            );

            let enable = bool::from(scissor.enable)
                && (i32::from(scissor.x1) != MIN_X
                    || i32::from(scissor.y1) != MIN_Y
                    || i32::from(scissor.x2) != MAX_W
                    || i32::from(scissor.y2) != MAX_H);

            if enable {
                let mut x = i32::from(scissor.x1);
                let mut y = i32::from(scissor.y1);
                let mut width = (i32::from(scissor.x2) - x).max(0);
                let mut height = (i32::from(scissor.y2) - y).max(0);

                if y_control.contains(YControl::NEGATE_Y) {
                    y = i32::from(screen_scissor.height) - height - y;

                    if y < 0 {
                        height = (height + y).max(0);
                        y = 0;
                    }
                }

                // Maxwell `SET_SCREEN_SCISSOR` clips all rasterization even when
                // per-viewport scissor is active; intersect cleanly via endpoints.
                if has_screen_scissor {
                    let x2 = (x + width).min(ss_x2);
                    let y2 = (y + height).min(ss_y2);
                    x = x.max(ss_x1);
                    y = y.max(ss_y1);
                    width = (x2 - x).max(0);
                    height = (y2 - y).max(0);
                }

                let scale = render_target_scale;
                if scale != 1.0 {
                    x = (x as f32 * scale) as i32;
                    y = (y as f32 * scale) as i32;
                    width = (width as f32 * scale).ceil() as i32;
                    height = (height as f32 * scale).ceil() as i32;
                }

                Rectangle::new(x, y, width, height)
            } else if has_screen_scissor
                && (ss_x1 != MIN_X
                    || ss_y1 != MIN_Y
                    || i32::from(screen_scissor.width) != MAX_W
                    || i32::from(screen_scissor.height) != MAX_H)
            {
                let mut x = ss_x1;
                let mut y = ss_y1;
                let mut width = i32::from(screen_scissor.width);
                let mut height = i32::from(screen_scissor.height);
                let scale = render_target_scale;
                if scale != 1.0 {
                    x = (x as f32 * scale) as i32;
                    y = (y as f32 * scale) as i32;
                    width = (width as f32 * scale).ceil() as i32;
                    height = (height as f32 * scale).ceil() as i32;
                }
                Rectangle::new(x, y, width, height)
            } else {
                Rectangle::new(MIN_X, MIN_Y, MAX_W, MAX_H)
            }
        })
    }

    // -----------------------------------------------------------------------
    // Render targets
    // -----------------------------------------------------------------------

    /// Updates render targets (color and depth-stencil buffers) based on
    /// current render target state. Mirrors C# `UpdateRenderTargetState(
    /// RenderTargetUpdateFlags, int singleUse)` (public: the draw/clear paths
    /// call it; `single_use` of `Some(index)` is the C# non-negative
    /// `singleUse`).
    pub fn update_render_target_state(
        &mut self,
        state: &State,
        spec: &mut SpecializationStateUpdater<R>,
        blend_manager: &AdvancedBlendManager,
        deps: &mut StateUpdaterDeps<'_, R>,
        update_flags: RenderTargetUpdateFlags,
        single_use: Option<usize>,
    ) {
        let remap_gen = deps.memory_manager.remap_generation();
        self.update_render_target_state_with_remap(
            state,
            spec,
            blend_manager,
            deps,
            update_flags,
            single_use,
            remap_gen,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn update_render_target_state_with_remap(
        &mut self,
        state: &State,
        spec: &mut SpecializationStateUpdater<R>,
        blend_manager: &AdvancedBlendManager,
        deps: &mut StateUpdaterDeps<'_, R>,
        update_flags: RenderTargetUpdateFlags,
        single_use: Option<usize>,
        remap_gen: u64,
    ) {
        let is_full_draw_pass =
            update_flags == RenderTargetUpdateFlags::UPDATE_ALL && single_use.is_none();
        let diag_start = (is_full_draw_pass && diag_groups_enabled()).then(std::time::Instant::now);
        let res_scale = deps.context.effective_res_scale();
        let frame = deps.context.frame_number();
        let invalidate_gen = global_texture_invalidate_gen();
        let known_registers = self.rt_registers.take();

        // Hoist the `g27(RT)` `keep_active_rt_pass_inner` fast-exit check ahead
        // of redundant `rt_control`, `capabilities`, `samples_in_y`, and
        // `ds_enable` register reads (and ahead of `rt_layer`/`msaa`/`scissor`
        // when cheap generation/scale fields do not match `active_rt_pass`).
        if is_full_draw_pass
            && known_registers.is_none()
            && !self.update_tracker.is_dirty(RT_REGISTERS_GROUP)
        {
            let res_scale_bits = res_scale.to_bits();
            if let Some((
                active_packed_flags,
                active_size_hint_w,
                min_explicit_w,
                active_ds_enable,
            )) = self.active_rt_pass.as_ref().and_then(|active| {
                (active.rt_reg_gen == self.rt_reg_gen
                    && active.conditions.res_scale == res_scale_bits
                    && active.conditions.frame == frame
                    && active.conditions.remap_gen == remap_gen)
                    .then_some((
                        active.conditions.packed_flags,
                        active.conditions.size_hint_width,
                        active.min_explicit_width,
                        active.registers.depth_stencil.is_some(),
                    ))
            }) {
                let fixed_layer = if self.vtg_writes_rt_layer {
                    0
                } else {
                    let rt_layer_reg = state.field::<u32>(offset_of!(ThreedClassState, rt_layer));
                    if (rt_layer_reg & (1 << 16)) == 0 {
                        (rt_layer_reg & 0xFFFF) as i32
                    } else {
                        0
                    }
                };
                let msaa_mode = read_msaa_mode(state);
                let packed_flags = pack_rt_pass_flags(
                    fixed_layer,
                    self.vtg_writes_rt_layer,
                    active_ds_enable,
                    msaa_mode,
                );
                if packed_flags == active_packed_flags {
                    let samples_in_x = TextureMsaaModeConverter::samples_in_x(msaa_mode) as i32;
                    let scissor = state.field::<ScreenScissorState>(offset_of!(
                        ThreedClassState,
                        screen_scissor_state
                    ));
                    let size_hint_width = i32::from(scissor.x + scissor.width) * samples_in_x;
                    if size_hint_width == active_size_hint_w
                        || (min_explicit_w > 0
                            && size_hint_width >= 0
                            && min_explicit_w >= size_hint_width)
                    {
                        let conditions = RtConditions {
                            packed_flags,
                            res_scale: res_scale_bits,
                            size_hint_width,
                            frame,
                            remap_gen,
                            invalidate_gen,
                        };
                        let scale = deps.texture_manager.render_target_scale();
                        if self.keep_active_rt_pass_inner(None, &conditions, scale) {
                            if let Some(start) = diag_start {
                                self.diag_rt.hits += 1;
                                self.diag_rt.bound_hits += 1;
                                self.diag_rt.hit_ns += RtDiag::elapsed_ns(start);
                            }
                            return;
                        }
                    }
                }
            }
        }

        let capabilities = deps.context.capabilities();
        let rt_control = state.field::<RtControl>(offset_of!(ThreedClassState, rt_control));

        let use_control = update_flags.contains(RenderTargetUpdateFlags::USE_CONTROL);
        let layered = update_flags.contains(RenderTargetUpdateFlags::LAYERED);
        let single_color = update_flags.contains(RenderTargetUpdateFlags::SINGLE_COLOR);
        let discard = update_flags.contains(RenderTargetUpdateFlags::DISCARD_CLIP);

        // Maxwell `SET_RENDER_TARGET_LAYER` (0x15cc): bits 0..16 hold the fixed
        // target slice index and bit 16 selects control mode (0 = register
        // selects layer, 1 = geometry/vertex shader `gl_Layer` selects layer).
        // Only applies to draw calls (`use_control`), not explicit `Clear`
        // commands which carry their own layer index in the method argument.
        let rt_layer_reg = state.field::<u32>(offset_of!(ThreedClassState, rt_layer));
        let fixed_layer = if use_control
            && !self.vtg_writes_rt_layer
            && !layered
            && (rt_layer_reg & (1 << 16)) == 0
        {
            (rt_layer_reg & 0xFFFF) as i32
        } else {
            0
        };

        let msaa_mode = read_msaa_mode(state);
        let samples_in_x = TextureMsaaModeConverter::samples_in_x(msaa_mode) as i32;
        let samples_in_y = TextureMsaaModeConverter::samples_in_y(msaa_mode) as i32;

        let scissor =
            state.field::<ScreenScissorState>(offset_of!(ThreedClassState, screen_scissor_state));
        // C# builds a full 3D size hint; the Rust texture-cache lookup only
        // consumes the width component (see `get_minimum_width_in_gob`).
        let size_hint_width = i32::from(scissor.x + scissor.width) * samples_in_x;

        let rt_layered = self.vtg_writes_rt_layer || layered;
        let ds_enable = read_bool(state, offset_of!(ThreedClassState, rt_depth_stencil_enable));

        let conditions = RtConditions {
            packed_flags: pack_rt_pass_flags(fixed_layer, rt_layered, ds_enable, msaa_mode),
            res_scale: res_scale.to_bits(),
            size_hint_width,
            frame,
            remap_gen,
            invalidate_gen,
        };
        let registers = is_full_draw_pass
            .then(|| known_registers.unwrap_or_else(|| self.read_or_reuse_rt_registers(state)));
        if let Some(registers) = &registers {
            let scale = deps.texture_manager.render_target_scale();
            if self.keep_active_rt_pass(registers, &conditions, scale) {
                if let Some(start) = diag_start {
                    self.diag_rt.hits += 1;
                    self.diag_rt.bound_hits += 1;
                    self.diag_rt.hit_ns += RtDiag::elapsed_ns(start);
                }
                return;
            }
        }
        self.active_rt_pass = None;

        let mut changed_scale = false;
        let mut clip_region_width = i32::MAX;
        let mut clip_region_height = i32::MAX;

        let count = if use_control {
            (rt_control.unpack_count() as usize).min(TOTAL_RENDER_TARGETS)
        } else {
            TOTAL_RENDER_TARGETS
        };
        // Slots past both this and the previous count are empty already.
        let slot_count = count.max(std::mem::replace(&mut self.prev_rt_count, count));

        // Whatever is set below replaces the render targets of the bound pass.
        let bound_pass = self.rt_passes.bound.take();
        self.sweep_render_targets(frame, invalidate_gen);

        let pass_key_and_hash = registers.as_ref().map(|registers| {
            let can_cache = self.rt_reg_gen == self.last_rt_reg_gen;
            let cache_key = RtPassKeyCacheKey {
                rt_reg_gen: self.rt_reg_gen,
                size_hint_width,
                packed_flags: conditions.packed_flags,
                res_scale: conditions.res_scale,
                rt_control,
                count,
            };
            if let Some((_, key, hash)) = self
                .cached_rt_pass_key
                .filter(|(k, _, _)| can_cache && *k == cache_key)
            {
                return (key, hash);
            }

            let mut colors = [RtColorPassKey::default(); TOTAL_RENDER_TARGETS];
            for (index, regs) in registers.colors[..count].iter().enumerate() {
                if is_rt_enabled_raw(regs.format_raw, regs.width_or_stride) {
                    let is_linear = regs.memory_layout.unpack_is_linear();
                    let resolved_width_or_stride = if is_linear {
                        regs.width_or_stride
                    } else {
                        let bpp = i32::from(color_format_info(regs.format_raw).bytes_per_pixel);
                        get_minimum_width_in_gob(regs.width_or_stride, size_hint_width, bpp, false)
                    };
                    colors[index] = RtColorPassKey {
                        address: regs.address.pack(),
                        resolved_width_or_stride,
                        height: regs.height,
                        format_raw: regs.format_raw,
                        memory_layout: regs.memory_layout.packed,
                        depth: regs.depth,
                        layer_size: regs.layer_size,
                    };
                }
            }

            let depth_stencil = if let Some(regs) = &registers.depth_stencil {
                let ds_bpp = i32::from(zeta_format_info(regs.format_raw).bytes_per_pixel);
                let resolved_width =
                    get_minimum_width_in_gob(regs.size.width, size_hint_width, ds_bpp, false);
                RtDsPassKey {
                    address: regs.address.pack(),
                    resolved_width,
                    height: regs.size.height,
                    format_raw: regs.format_raw,
                    memory_layout: regs.memory_layout,
                    layer_size: regs.layer_size,
                    depth: regs.size.depth,
                    ds_flags: regs.size.flags & 1,
                }
            } else {
                RtDsPassKey::default()
            };

            let key = RtPassKey {
                colors,
                depth_stencil,
                rt_control,
                res_scale: conditions.res_scale,
                packed_flags: conditions.packed_flags,
            };
            let hash = key.fast_hash();
            if can_cache {
                self.cached_rt_pass_key = Some((cache_key, key, hash));
            }
            (key, hash)
        });

        let known_pass = pass_key_and_hash.as_ref().and_then(|(key, hash)| {
            self.rt_passes
                .find(key, *hash, remap_gen, deps.memory_manager)
        });
        if let Some(pass_index) = known_pass {
            let Some((
                clip_region,
                rt_no_alpha_mask,
                rt_float_mask,
                rt_color_formats,
                rt_control_key,
                is_set,
                synced_dirty_gen,
            )) = (|| {
                let pass = self.rt_passes.passes[pass_index].as_mut()?;

                let sync_start = diag_start.map(|_| std::time::Instant::now());
                let cur_dirty_gen = global_texture_cpu_dirty_gen();
                let synced_dirty_gen = if pass.last_synced_dirty_gen == Some(cur_dirty_gen)
                    && !pass.has_copy_links_or_deferred()
                {
                    Some(cur_dirty_gen)
                } else {
                    let synced = pass.synchronize();
                    pass.last_synced_dirty_gen = synced;
                    synced
                };
                self.diag_rt.hit_sync_ns += sync_start.map_or(0, RtDiag::elapsed_ns);
                for texture in pass.textures() {
                    if texture.last_used_frame() != frame {
                        lift_render_target(deps.texture_cache, texture, frame);
                    }
                }

                // Setting the same textures again only has an effect if the active
                // pass or one of its textures' scales differs from this pass's
                // settled scale (including 1.0 for unscaled passes when res_scale != 1.0).
                let is_set = bound_pass == Some(pass_index)
                    && pass.is_settled(deps.texture_manager.render_target_scale());
                if !is_set {
                    for (index, color) in pass.colors[..slot_count].iter().enumerate() {
                        let color = color.as_ref().map(|(texture, _)| texture);
                        changed_scale |= deps
                            .texture_manager
                            .set_render_target_color_ref_deferred_presynced(
                                index, color, res_scale,
                            );
                    }
                    let depth_stencil = pass.depth_stencil.as_ref().map(|(texture, _)| texture);
                    changed_scale |= deps
                        .texture_manager
                        .set_render_target_depth_stencil_ref_deferred_presynced(
                            depth_stencil,
                            res_scale,
                        );
                    deps.texture_manager.flush_pending_rt_unbind_sync();
                }

                if !capabilities.supports_bgra_format {
                    for (index, color) in pass.colors[..count].iter().enumerate() {
                        if color.is_some() {
                            deps.support_buffer_updater.set_render_target_is_bgra(
                                index,
                                (pass.rt_bgra_mask & (1u8 << index)) != 0,
                            );
                        }
                    }
                }

                Some((
                    (pass.clip_region_width, pass.clip_region_height),
                    pass.rt_no_alpha_mask,
                    pass.rt_float_mask,
                    pass.rt_color_formats,
                    pass.key.rt_control,
                    is_set,
                    synced_dirty_gen,
                ))
            })()
            else {
                unreachable!("validated pass index");
            };

            self.rt_passes.bound = Some(pass_index);
            self.finish_render_target_update(
                state,
                spec,
                blend_manager,
                deps,
                changed_scale,
                single_use,
                clip_region,
                Some(rt_no_alpha_mask),
                Some(rt_float_mask),
            );

            if !is_set {
                if let Some(pass) = self.rt_passes.passes[pass_index].as_mut() {
                    let resolved_scale = deps.texture_manager.render_target_scale();
                    if changed_scale || pass.expected_scale != resolved_scale {
                        pass.expected_scale = compute_pass_expected_scale(
                            resolved_scale,
                            res_scale,
                            &pass.colors,
                            &pass.depth_stencil,
                        );
                    }
                }
            }

            let spec_key = (rt_control_key, rt_color_formats);
            if self.prev_rt_spec != Some(spec_key) {
                self.prev_rt_spec = Some(spec_key);
                self.change_spec(spec, |spec| {
                    Self::apply_render_target_specialization(
                        rt_control_key,
                        &rt_color_formats,
                        spec,
                    );
                });
            }
            if let Some(registers) = registers {
                let scale = deps.texture_manager.render_target_scale();
                self.activate_rt_pass(registers, conditions, scale, synced_dirty_gen);
            }

            if let Some(start) = diag_start {
                self.diag_rt.hits += 1;
                self.diag_rt.bound_hits += u64::from(is_set);
                self.diag_rt.hit_ns += RtDiag::elapsed_ns(start);
            }
            #[cfg(test)]
            {
                self.rt_pass_hits += 1;
                if is_set {
                    self.rt_pass_is_set_hits += 1;
                }
            }
            return;
        }

        if let Some((_, hash)) = pass_key_and_hash.as_ref().filter(|_| diag_start.is_some()) {
            let was_seen = !self.diag_rt.seen.insert(*hash);
            self.diag_rt.repeated_misses += u64::from(was_seen);
        }

        let mut rt_no_alpha_mask = 0u32;
        let mut rt_float_mask = 0u8;
        let mut rt_bgra_mask = 0u8;
        let mut rt_color_formats = [0u32; TOTAL_RENDER_TARGETS];
        let mut pass_colors: [Option<Arc<Texture<R>>>; TOTAL_RENDER_TARGETS] =
            [const { None }; TOTAL_RENDER_TARGETS];
        let mut pass_depth_stencil: Option<Arc<Texture<R>>> = None;
        let mut color_slice_vas = [NO_RT_SLICE_VA; TOTAL_RENDER_TARGETS];
        let mut color_slice_pas = [crate::memory::PTE_UNMAPPED; TOTAL_RENDER_TARGETS];
        let mut ds_slice_va = NO_RT_SLICE_VA;
        let mut ds_slice_pa = crate::memory::PTE_UNMAPPED;
        // Whether the next lookup would have the same result: All enabled render
        // targets were found, or are not mapped (see `RtPass::revalidate_mappings`).
        let mut pass_complete = true;

        for index in 0..slot_count {
            if index >= count || (single_color && single_use != Some(index)) {
                changed_scale |= deps
                    .texture_manager
                    .set_render_target_color_deferred(index, None, res_scale);

                continue;
            }

            let color_regs = if let Some(registers) = &registers {
                registers.colors[index]
            } else {
                let rt_index = if use_control {
                    rt_control.unpack_permutation_index(index as i32) as usize
                } else {
                    index
                };
                read_rt_color_registers(state, rt_index)
            };

            if !is_rt_enabled_raw(color_regs.format_raw, color_regs.width_or_stride) {
                changed_scale |= deps
                    .texture_manager
                    .set_render_target_color_deferred(index, None, res_scale);

                continue;
            }

            if color_format_no_alpha(color_regs.format_raw) {
                rt_no_alpha_mask |= 1u32 << index;
            }
            rt_color_formats[index] = color_regs.format_raw;

            let color_fmt_info = color_format_info(color_regs.format_raw);
            if is_float_format(color_fmt_info.format) {
                rt_float_mask |= 1u8 << index;
            }

            let color_is_linear = color_regs.memory_layout.unpack_is_linear();
            let color_bpp = i32::from(color_fmt_info.bytes_per_pixel);
            let resolved_width = if color_is_linear {
                color_regs.width_or_stride / color_bpp
            } else if let Some((ref key, _)) = pass_key_and_hash {
                key.colors[index].resolved_width_or_stride
            } else {
                get_minimum_width_in_gob(
                    color_regs.width_or_stride,
                    size_hint_width,
                    color_bpp,
                    false,
                )
            };
            let color_key = RtColorLookupKey {
                gpu_address: color_regs.address.pack(),
                resolved_width,
                height: color_regs.height,
                depth: color_regs.depth,
                format_raw: color_regs.format_raw,
                layout_packed: color_regs.memory_layout.packed,
                layer_size: color_regs.layer_size,
                layered: rt_layered,
                fixed_layer,
                samples_in_x,
                samples_in_y,
            };
            let color_slot = rt_addr_hash(
                color_key.gpu_address,
                color_key.format_raw
                    ^ (fixed_layer as u32)
                    ^ rt_shape_bits(
                        color_key.resolved_width,
                        color_key.height,
                        color_key.depth,
                        rt_layered,
                    ),
                RT_COLOR_CACHE_SETS - 1,
            );
            let cached_color = find_rt_lookup_way(
                &mut self.rt_color_cache[color_slot],
                &color_key,
                remap_gen,
                deps.memory_manager,
            );
            let slice_va = color_target_slice(&color_regs, rt_layered, fixed_layer).0;
            let (color, slice_pa) = if let Some((tex, slice_pa)) = cached_color {
                if discard {
                    tex.discard_data();
                } else {
                    tex.synchronize_memory();
                }
                if tex.last_used_frame() != frame {
                    lift_render_target(deps.texture_cache, &tex, frame);
                }
                (Some(tex), slice_pa)
            } else {
                // Before the lookup, so that a remap in the meantime makes the result
                // outdated.
                let slice_pa = deps.memory_manager.translate(slice_va);
                let lookup_start = diag_groups_enabled().then(std::time::Instant::now);
                let found = find_or_create_rt_color(
                    deps.texture_cache,
                    deps.memory_manager,
                    &color_regs,
                    rt_layered,
                    fixed_layer,
                    discard,
                    samples_in_x,
                    samples_in_y,
                    size_hint_width,
                    frame,
                );
                self.diag_rt.add_lookup(lookup_start);
                if let Some(ref tex) = found {
                    insert_rt_lookup_way(
                        &mut self.rt_color_cache[color_slot],
                        RtLookup {
                            key: color_key,
                            texture: Arc::clone(tex),
                            sequence: tex.invalidated_sequence(),
                            validated_remap_gen: remap_gen,
                            slice_va,
                            slice_pa,
                        },
                    );
                }
                (found, slice_pa)
            };

            if is_full_draw_pass {
                pass_complete &= color.is_some() || slice_pa == crate::memory::PTE_UNMAPPED;
                pass_colors[index] = color.as_ref().map(Arc::clone);
                color_slice_vas[index] = slice_va;
                color_slice_pas[index] = slice_pa;
            }

            if let Some(color_ref) = &color {
                if clip_region_width > color_ref.width() / samples_in_x {
                    clip_region_width = color_ref.width() / samples_in_x;
                }

                if clip_region_height > color_ref.height() / samples_in_y {
                    clip_region_height = color_ref.height() / samples_in_y;
                }

                let is_bgr = color_ref.format().is_bgr();
                if is_bgr {
                    rt_bgra_mask |= 1u8 << index;
                }
                if !capabilities.supports_bgra_format {
                    deps.support_buffer_updater
                        .set_render_target_is_bgra(index, is_bgr);
                }
            }

            let set_start = diag_start.map(|_| std::time::Instant::now());
            changed_scale |= deps
                .texture_manager
                .set_render_target_color_deferred(index, color, res_scale);
            self.diag_rt.miss_set_ns += set_start.map_or(0, RtDiag::elapsed_ns);
        }

        let mut depth_stencil: Option<Arc<Texture<R>>> = None;

        if ds_enable && update_flags.contains(RenderTargetUpdateFlags::UPDATE_DEPTH_STENCIL) {
            let ds_regs = registers
                .as_ref()
                .and_then(|registers| registers.depth_stencil)
                .unwrap_or_else(|| read_rt_depth_stencil_registers(state));
            let ds_size = ds_regs.size;
            let ds_addr = ds_regs.address.pack();
            let ds_fmt = ds_regs.format_raw;
            let ds_resolved_width = if let Some((ref key, _)) = pass_key_and_hash {
                key.depth_stencil.resolved_width
            } else {
                let ds_bpp = i32::from(zeta_format_info(ds_fmt).bytes_per_pixel);
                get_minimum_width_in_gob(ds_size.width, size_hint_width, ds_bpp, false)
            };
            let ds_key = RtDsLookupKey {
                gpu_address: ds_addr,
                resolved_width: ds_resolved_width,
                height: ds_size.height,
                depth: ds_size.depth,
                ds_is_layered: ds_size.unpack_is_layered(),
                format_raw: ds_fmt,
                layout_packed: ds_regs.memory_layout,
                ds_layer_size: ds_regs.layer_size,
                layered: rt_layered,
                fixed_layer,
                samples_in_x,
                samples_in_y,
            };
            let ds_slot = rt_addr_hash(
                ds_addr,
                ds_fmt
                    ^ (fixed_layer as u32)
                    ^ rt_shape_bits(
                        ds_key.resolved_width,
                        ds_key.height,
                        i32::from(ds_key.depth),
                        rt_layered,
                    ),
                RT_DS_CACHE_SETS - 1,
            );
            let cached_ds = find_rt_lookup_way(
                &mut self.rt_ds_cache[ds_slot],
                &ds_key,
                remap_gen,
                deps.memory_manager,
            );
            let slice_va = depth_stencil_target_slice(&ds_regs, rt_layered, fixed_layer).0;
            let (found_ds, slice_pa) = if let Some((tex, slice_pa)) = cached_ds {
                if discard {
                    tex.discard_data();
                } else {
                    tex.synchronize_memory();
                }
                if tex.last_used_frame() != frame {
                    lift_render_target(deps.texture_cache, &tex, frame);
                }
                (Some(tex), slice_pa)
            } else {
                // Before the lookup, like for the color targets.
                let slice_pa = deps.memory_manager.translate(slice_va);
                let lookup_start = diag_groups_enabled().then(std::time::Instant::now);
                let found = find_or_create_rt_depth_stencil(
                    deps.texture_cache,
                    deps.memory_manager,
                    &ds_regs,
                    rt_layered,
                    fixed_layer,
                    discard,
                    samples_in_x,
                    samples_in_y,
                    size_hint_width,
                    frame,
                );
                self.diag_rt.add_lookup(lookup_start);
                if let Some(ref tex) = found {
                    insert_rt_lookup_way(
                        &mut self.rt_ds_cache[ds_slot],
                        RtLookup {
                            key: ds_key,
                            texture: Arc::clone(tex),
                            sequence: tex.invalidated_sequence(),
                            validated_remap_gen: remap_gen,
                            slice_va,
                            slice_pa,
                        },
                    );
                }
                (found, slice_pa)
            };
            depth_stencil = found_ds;

            if is_full_draw_pass {
                pass_complete &= depth_stencil.is_some() || slice_pa == crate::memory::PTE_UNMAPPED;
                pass_depth_stencil = depth_stencil.as_ref().map(Arc::clone);
                ds_slice_va = slice_va;
                ds_slice_pa = slice_pa;
            }

            if let Some(depth_stencil) = &depth_stencil {
                if clip_region_width > depth_stencil.width() / samples_in_x {
                    clip_region_width = depth_stencil.width() / samples_in_x;
                }

                if clip_region_height > depth_stencil.height() / samples_in_y {
                    clip_region_height = depth_stencil.height() / samples_in_y;
                }
            }
        }

        let set_start = diag_start.map(|_| std::time::Instant::now());
        changed_scale |= deps
            .texture_manager
            .set_render_target_depth_stencil_deferred(depth_stencil, res_scale);
        deps.texture_manager.flush_pending_rt_unbind_sync();
        self.diag_rt.miss_set_ns += set_start.map_or(0, RtDiag::elapsed_ns);

        let finish_start = diag_start.map(|_| std::time::Instant::now());
        self.finish_render_target_update(
            state,
            spec,
            blend_manager,
            deps,
            changed_scale,
            single_use,
            (clip_region_width, clip_region_height),
            use_control.then_some(rt_no_alpha_mask),
            (use_control && !single_color).then_some(rt_float_mask),
        );
        self.diag_rt.miss_finish_ns += finish_start.map_or(0, RtDiag::elapsed_ns);

        // Insert into `RtPassCache` *after* `finish_render_target_update` so
        // `expected_scale` and each texture's `invalidated_sequence()` reflect
        // any scale change performed by `update_render_target_scale`.
        self.diag_rt.incomplete += u64::from(is_full_draw_pass && !pass_complete);
        if let Some((key, hash)) = pass_key_and_hash.filter(|_| pass_complete) {
            let pass_colors = pass_colors.map(|opt| {
                opt.map(|tex| {
                    let seq = tex.invalidated_sequence();
                    (tex, seq)
                })
            });
            let pass_depth_stencil = pass_depth_stencil.map(|tex| {
                let seq = tex.invalidated_sequence();
                (tex, seq)
            });
            let expected_scale = compute_pass_expected_scale(
                deps.texture_manager.render_target_scale(),
                res_scale,
                &pass_colors,
                &pass_depth_stencil,
            );
            let index = self.rt_passes.insert(
                hash,
                RtPass {
                    key,
                    colors: pass_colors,
                    depth_stencil: pass_depth_stencil,
                    validated_remap_gen: remap_gen,
                    color_slice_vas,
                    color_slice_pas,
                    ds_slice_va,
                    ds_slice_pa,
                    rt_color_formats,
                    clip_region_width,
                    clip_region_height,
                    rt_no_alpha_mask,
                    expected_scale,
                    rt_float_mask,
                    rt_bgra_mask,
                    last_synced_dirty_gen: None,
                },
            );
            self.rt_passes.bound = Some(index);
            // Programs have to be specialized for these formats too, which is not the case
            // yet if only the render targets are updated.
            let spec_key = (rt_control, rt_color_formats);
            if let Some(registers) = registers.filter(|_| self.prev_rt_spec == Some(spec_key)) {
                let scale = deps.texture_manager.render_target_scale();
                self.activate_rt_pass(registers, conditions, scale, None);
            }
        }
        if let Some(start) = diag_start {
            self.diag_rt.misses += 1;
            self.diag_rt.miss_ns += RtDiag::elapsed_ns(start);
        }
    }

    /// Lets go of disposed textures in the render target caches, which would only notice
    /// them if the guest used the same registers again. That happens over
    /// [`RT_SWEEP_STEPS`] frames after any texture was invalidated. No pass may be bound.
    #[inline]
    fn sweep_render_targets(&mut self, frame: u64, invalidate_gen: u64) {
        let sweep = &self.rt_sweep;
        if sweep.frame != frame && (sweep.step != 0 || sweep.invalidate_gen != invalidate_gen) {
            self.sweep_render_targets_step(frame, invalidate_gen);
        }
    }

    #[cold]
    #[inline(never)]
    fn sweep_render_targets_step(&mut self, frame: u64, invalidate_gen: u64) {
        const fn sets_of(step: usize, set_count: usize) -> std::ops::Range<usize> {
            let count = set_count / RT_SWEEP_STEPS;
            step * count..(step + 1) * count
        }

        let step = self.rt_sweep.step;
        self.rt_sweep.frame = frame;
        if step == 0 {
            self.rt_sweep.invalidate_gen = invalidate_gen;
        }
        self.rt_sweep.step = (step + 1) % RT_SWEEP_STEPS;

        for set in sets_of(step, RT_PASS_CACHE_SETS) {
            self.rt_passes.remove_disposed(set);
        }
        for set in &mut self.rt_color_cache[sets_of(step, RT_COLOR_CACHE_SETS)] {
            remove_disposed_rt_lookups(set);
        }
        for set in &mut self.rt_ds_cache[sets_of(step, RT_DS_CACHE_SETS)] {
            remove_disposed_rt_lookups(set);
        }
    }

    /// Remembers what the bound pass was set from, for [`Self::keep_active_rt_pass`].
    /// `scale` is that of the render targets, and `synced_dirty_gen` what
    /// [`RtPass::synchronize`] returned, if that was called.
    fn activate_rt_pass(
        &mut self,
        registers: RtRegisters,
        conditions: RtConditions,
        scale: f32,
        synced_dirty_gen: Option<u64>,
    ) {
        let bound = self.rt_passes.bound.and_then(|index| {
            // Its scale may still have to be changed by the next draw.
            self.rt_passes.passes[index]
                .as_ref()
                .filter(|pass| pass.is_settled(scale))
        });
        if bound.is_some() {
            let min_explicit_width = registers.min_explicit_width();
            let rt_reg_gen = if !self.update_tracker.is_dirty(RT_REGISTERS_GROUP)
                && self.rt_reg_gen == self.last_rt_reg_gen
            {
                self.rt_reg_gen
            } else {
                0
            };
            self.active_rt_pass = Some(ActiveRtPass {
                registers,
                conditions,
                rt_reg_gen,
                min_explicit_width,
                synced_dirty_gen,
            });
        }
    }

    /// Whether the render targets that are set are those of `registers`, in which case
    /// they are ready for the next draw. `scale` is the one that is set.
    fn keep_active_rt_pass(
        &mut self,
        registers: &RtRegisters,
        conditions: &RtConditions,
        scale: f32,
    ) -> bool {
        self.keep_active_rt_pass_inner(Some(registers), conditions, scale)
    }

    /// Shared implementation of [`Self::keep_active_rt_pass`]; when `registers`
    /// is `None`, `active.rt_reg_gen == self.rt_reg_gen` already proved the RT
    /// registers did not change.
    fn keep_active_rt_pass_inner(
        &mut self,
        registers: Option<&RtRegisters>,
        conditions: &RtConditions,
        scale: f32,
    ) -> bool {
        let Some(active) = self.active_rt_pass.as_mut() else {
            return false;
        };
        let conditions_match = active.conditions.packed_flags == conditions.packed_flags
            && active.conditions.res_scale == conditions.res_scale
            && active.conditions.frame == conditions.frame
            && active.conditions.remap_gen == conditions.remap_gen
            && (active.conditions.size_hint_width == conditions.size_hint_width
                || (active.min_explicit_width > 0
                    && conditions.size_hint_width >= 0
                    && active.min_explicit_width >= conditions.size_hint_width));
        if !conditions_match {
            return false;
        }
        if let Some(registers) = registers {
            if !active.registers.matches(registers) {
                return false;
            }
        }
        let Some(index) = self.rt_passes.bound else {
            return false;
        };
        let Some(pass) = &mut self.rt_passes.passes[index] else {
            return false;
        };
        if active.conditions.invalidate_gen != conditions.invalidate_gen {
            // `global_texture_invalidate_gen()` advanced; verify the 1..9
            // currently bound RT textures directly. If none were disposed or
            // had their `invalidated_sequence()` bumped, advance the cached
            // global gen and keep `active_rt_pass` without invalidating.
            if !pass.is_valid() {
                return false;
            }
            active.conditions.invalidate_gen = conditions.invalidate_gen;
        }
        // The scale of a texture that has no host texture yet can change without advancing
        // the generation in `conditions`.
        if !pass.is_settled(scale) {
            return false;
        }
        // Everything that invalidates a texture does advance it.
        #[cfg(test)]
        assert!(pass.is_valid());

        let cur_dirty_gen = global_texture_cpu_dirty_gen();
        let needs_alias_sync = pass.has_copy_links_or_deferred();
        if active.synced_dirty_gen != Some(cur_dirty_gen) || needs_alias_sync {
            let synced = if !needs_alias_sync && pass.last_synced_dirty_gen == Some(cur_dirty_gen) {
                Some(cur_dirty_gen)
            } else {
                let synced = pass.synchronize();
                pass.last_synced_dirty_gen = synced;
                synced
            };
            active.synced_dirty_gen = synced;
            #[cfg(test)]
            {
                self.rt_active_syncs += 1;
            }
        }
        self.rt_passes.uses += 1;
        self.rt_passes.last_uses[index] = self.rt_passes.uses;
        #[cfg(test)]
        {
            self.rt_active_hits += 1;
        }
        true
    }

    /// Updates the state that depends on the render targets, after those were set
    /// on the texture manager.
    ///
    /// `rt_no_alpha_mask` has the slots whose format lacks an alpha channel, unless
    /// the render targets are not for a draw.
    /// `rt_float_mask` has the enabled slots with floating-point formats when
    /// precomputed from draw-pass RT registers.
    #[allow(clippy::too_many_arguments)]
    fn finish_render_target_update(
        &mut self,
        state: &State,
        spec: &mut SpecializationStateUpdater<R>,
        blend_manager: &AdvancedBlendManager,
        deps: &mut StateUpdaterDeps<'_, R>,
        changed_scale: bool,
        single_use: Option<usize>,
        clip_region: (i32, i32),
        rt_no_alpha_mask: Option<u32>,
        rt_float_mask: Option<u8>,
    ) {
        if changed_scale {
            let res_scale = deps.context.effective_res_scale();
            let old_scale = deps.texture_manager.render_target_scale();
            deps.texture_manager
                .update_render_target_scale(single_use, res_scale);

            if old_scale != deps.texture_manager.render_target_scale() {
                deps.support_buffer_updater
                    .set_render_target_scale(deps.texture_manager.render_target_scale());

                self.update_viewport_transform(state, spec, deps);
                self.update_changed_scissor_state(state, deps);
            }
        }

        deps.texture_manager
            .set_clip_region(clip_region.0, clip_region.1);

        match rt_no_alpha_mask {
            Some(mask) if self.prev_rt_no_alpha_mask != mask => {
                self.prev_rt_no_alpha_mask = mask;

                self.update_blend_state(state, spec, blend_manager, deps);
            }
            _ => match rt_float_mask {
                Some(float_mask) => {
                    self.update_blend_zero_mask_with_float_mask(state, deps, float_mask);
                }
                None => self.update_blend_zero_mask(state, deps),
            },
        }
    }

    /// Applies precomputed `(rt_control, color_formats)` to fragment output
    /// specialization, skipping `RtColorState` construction when all active
    /// slots already match `spec.graphics_state().fragment_output_types`.
    fn apply_render_target_specialization(
        rt_control: RtControl,
        color_formats: &[u32; TOTAL_RENDER_TARGETS],
        spec: &mut SpecializationStateUpdater<R>,
    ) {
        let count = (rt_control.unpack_count() as usize).min(TOTAL_RENDER_TARGETS);
        let current_types = &spec.graphics_state().fragment_output_types;
        let mut any_diff = false;
        for (index, &format_raw) in color_formats.iter().take(count).enumerate() {
            if format_raw != 0 && current_types[index] != color_format_attr_type(format_raw) {
                any_diff = true;
                break;
            }
        }
        if !any_diff {
            return;
        }

        let mut colors = [EMPTY_RT_COLOR_STATE; TOTAL_RENDER_TARGETS];
        for (index, &format_raw) in color_formats.iter().take(count).enumerate() {
            if format_raw != 0 {
                let rt_index = rt_control.unpack_permutation_index(index as i32) as usize;
                colors[rt_index].format =
                    ColorFormat::try_from(format_raw).unwrap_or(ColorFormat::R8G8B8A8Unorm);
                colors[rt_index].width_or_stride = 1;
            }
        }
        spec.set_fragment_output_types(rt_control, &colors);
    }

    /// Updates specialization state based on render target state. Mirrors C#
    /// `StateUpdater.UpdateRenderTargetSpecialization` (public: `Update` and
    /// the draw path call it).
    pub fn update_render_target_specialization(
        &mut self,
        state: &State,
        spec: &mut SpecializationStateUpdater<R>,
    ) {
        self.specialize_for_render_targets(&RtRegisters::read(state), spec);
    }

    /// Updates the specialization state for render targets with these registers.
    fn specialize_for_render_targets(
        &mut self,
        registers: &RtRegisters,
        spec: &mut SpecializationStateUpdater<R>,
    ) {
        let color_formats = registers.color_formats();
        let spec_key = (registers.control, color_formats);
        if self.prev_rt_spec == Some(spec_key) {
            #[cfg(test)]
            {
                self.rt_spec_skips += 1;
            }
            return;
        }
        self.prev_rt_spec = Some(spec_key);

        self.change_spec(spec, |spec| {
            Self::apply_render_target_specialization(registers.control, &color_formats, spec);
        });
    }

    // -----------------------------------------------------------------------
    // Shader state
    // -----------------------------------------------------------------------

    /// Updates host shaders based on the guest GPU state. Mirrors C#
    /// `StateUpdater.UpdateShaderState`, including the pipeline-info update
    /// and transform feedback descriptor collection C# performs inside
    /// `ShaderCache.GetGraphicsShader`.
    fn update_shader_state(
        &mut self,
        state: &State,
        draw_state: &mut DrawState,
        spec: &mut SpecializationStateUpdater<R>,
        deps: &mut StateUpdaterDeps<'_, R>,
    ) {
        self.update_shader_state_with_cache_gen(state, draw_state, spec, deps, None);
    }

    fn update_shader_state_with_cache_gen(
        &mut self,
        state: &State,
        draw_state: &mut DrawState,
        spec: &mut SpecializationStateUpdater<R>,
        deps: &mut StateUpdaterDeps<'_, R>,
        cache_gen: Option<&mut u64>,
    ) {
        type ShaderStateRegs = super::state_structs::ShaderState;

        draw_state.shader_compiling = false;

        if self.has_graphics_code_changed(deps.memory_manager) {
            // Before looking up any program, to notice what changes meanwhile.
            self.last_graphics_code_gen = (
                deps.memory_manager.id(),
                deps.memory_manager.graphics_code_generation(),
            );
            self.program_cache.clear();
            self.clear_shader_mru();
            self.last_shader_vas_all = [u64::MAX; 6];
        }

        let s0 = offset_of!(ThreedClassState, shader_state);
        const SHADER_STRIDE: usize = size_of::<ShaderStateRegs>();
        const CTRL_OFF: usize = offset_of!(ShaderStateRegs, control);
        const PROG_OFF: usize = offset_of!(ShaderStateRegs, program_address);
        const CODE_OFF: usize = offset_of!(ShaderStateRegs, offset);

        let (mesh_control, mesh_enabled, fast_vs_fs) = if !self.rare_shader_regs_dirty
            && self.cached_rare_stages_disabled
            && (!self.is_ampere || (self.cached_mesh_control & 1) == 0)
        {
            (self.cached_mesh_control, false, true)
        } else {
            let mc = if self.is_ampere {
                state.field::<u32>(offset_of!(ThreedClassState, mesh_control))
            } else {
                0
            };
            let me = self.is_ampere && (mc & 1) != 0;
            let rare_ctrl = state.field::<u32>(s0 + CTRL_OFF)
                | state.field::<u32>(s0 + 2 * SHADER_STRIDE + CTRL_OFF)
                | state.field::<u32>(s0 + 3 * SHADER_STRIDE + CTRL_OFF)
                | state.field::<u32>(s0 + 4 * SHADER_STRIDE + CTRL_OFF);
            let rare_disabled = (rare_ctrl & 1) == 0;
            self.cached_mesh_control = mc;
            self.cached_rare_stages_disabled = rare_disabled;
            self.rare_shader_regs_dirty = false;
            (mc, me, rare_disabled && !me)
        };
        let mut addresses_array = [0u64; 6];
        if fast_vs_fs {
            let fs_enabled = (state.field::<u32>(s0 + 5 * SHADER_STRIDE + CTRL_OFF) & 1) != 0;
            if self.is_ampere {
                let vs_prog = state.field::<GpuVa>(s0 + SHADER_STRIDE + PROG_OFF).pack();
                let fs_prog = if fs_enabled {
                    state
                        .field::<GpuVa>(s0 + 5 * SHADER_STRIDE + PROG_OFF)
                        .pack()
                } else {
                    0
                };
                if vs_prog == 0 || (fs_enabled && fs_prog == 0) {
                    let base = state
                        .field::<GpuVa>(offset_of!(ThreedClassState, shader_base_address))
                        .pack();
                    addresses_array[1] = if vs_prog == 0 {
                        base.wrapping_add(u64::from(
                            state.field::<u32>(s0 + SHADER_STRIDE + CODE_OFF),
                        ))
                    } else {
                        vs_prog
                    };
                    if fs_enabled {
                        addresses_array[5] = if fs_prog == 0 {
                            base.wrapping_add(u64::from(
                                state.field::<u32>(s0 + 5 * SHADER_STRIDE + CODE_OFF),
                            ))
                        } else {
                            fs_prog
                        };
                    }
                } else {
                    addresses_array[1] = vs_prog;
                    addresses_array[5] = fs_prog;
                }
            } else {
                let base = state
                    .field::<GpuVa>(offset_of!(ThreedClassState, shader_base_address))
                    .pack();
                addresses_array[1] =
                    base.wrapping_add(u64::from(state.field::<u32>(s0 + SHADER_STRIDE + CODE_OFF)));
                if fs_enabled {
                    addresses_array[5] = base.wrapping_add(u64::from(
                        state.field::<u32>(s0 + 5 * SHADER_STRIDE + CODE_OFF),
                    ));
                }
            }
        } else {
            let mut base_address: Option<u64> = None;
            for (index, address) in addresses_array.iter_mut().enumerate() {
                let shader_offset = s0 + index * SHADER_STRIDE;
                let control = state.field::<u32>(shader_offset + CTRL_OFF);

                if (control & 1) == 0 && index != 1 {
                    continue;
                }

                if self.is_ampere {
                    let prog_addr = state.field::<GpuVa>(shader_offset + PROG_OFF).pack();
                    if prog_addr != 0 {
                        *address = prog_addr;
                        continue;
                    }
                }

                let base = *base_address.get_or_insert_with(|| {
                    state
                        .field::<GpuVa>(offset_of!(ThreedClassState, shader_base_address))
                        .pack()
                });
                let offset = state.field::<u32>(shader_offset + CODE_OFF);
                *address = base.wrapping_add(u64::from(offset));
            }
        }

        let mesh_regs = if mesh_enabled && addresses_array[1] != 0 {
            (
                state.field::<u32>(offset_of!(ThreedClassState, mesh_shader_a)),
                state.field::<u32>(offset_of!(ThreedClassState, mesh_shader_b)),
                state.field::<u32>(offset_of!(ThreedClassState, mesh_init_shader)),
            )
        } else {
            (0, 0, 0)
        };

        let diag_sh = diag_groups_enabled();
        let sample_sh = if diag_sh {
            let calls = self.diag_shader.sample_calls;
            self.diag_shader.sample_calls = calls + 1;
            (calls & 63) == 31
        } else {
            false
        };
        let t_lk = sample_sh.then(std::time::Instant::now);

        let tf_enable = read_bool(state, offset_of!(ThreedClassState, tf_enable));
        let dumping_glsl = ShaderCache::<R>::is_dumping_glsl();

        // Dumping happens in the shader cache, so all programs have to be requested
        // from it then. Transform feedback programs bypass the lookup cache so TF
        // variants never alias non-TF variants at the same addresses.
        let use_lookup_cache = !dumping_glsl && !tf_enable;
        let cur_spec_ubo_gen = deps.buffer_manager.graphics_ubo_enable_mask_gen();
        let has_draw_params = spec.graphics_state().has_constant_buffer_draw_parameters;
        let same_shader_addrs = use_lookup_cache
            && !self.program_replaced
            && self.last_shader_vas_all == addresses_array
            && self.last_mesh_control == mesh_control
            && self.last_mesh_regs == mesh_regs
            && (self.last_spec_ubo_gen == cur_spec_ubo_gen
                || self.current_shader_ubo_spec_stages == 0
                || self.current_shader.as_ref().is_some_and(|cur| {
                    let mut mask = self.current_shader_ubo_spec_stages;
                    while mask != 0 {
                        let stage = mask.trailing_zeros() as usize;
                        mask &= mask - 1;
                        if cur.specialization_state.constant_buffer_use[stage]
                            != deps
                                .buffer_manager
                                .get_graphics_uniform_buffer_use_mask(stage)
                        {
                            return false;
                        }
                    }
                    true
                }));
        if same_shader_addrs
            && !spec.is_changed()
            && self.current_shader.is_some()
            && self.last_spec_state_gen == self.spec_state_gen
            && self.last_has_draw_params == has_draw_params
        {
            self.last_spec_ubo_gen = cur_spec_ubo_gen;
            if diag_sh {
                self.diag_shader.top_hit += 1;
                if let Some(t) = t_lk {
                    self.diag_shader.lookup_ns += Self::scale_group_sampled_ns(
                        u64::try_from(t.elapsed().as_nanos()).unwrap_or(0),
                    );
                }
            }
            #[cfg(test)]
            {
                self.shader_fast_hits += 1;
            }
            return;
        }
        let capabilities = deps.context.capabilities();
        if same_shader_addrs {
            if let Some(cur) = &self.current_shader {
                let buffer_manager: &BufferManager = deps.buffer_manager;
                let matches = if mesh_enabled {
                    let mut mesh_gs = *spec.graphics_state();
                    mesh_gs.attribute_types = Default::default();
                    cur.specialization_state.matches_graphics(
                        capabilities,
                        spec.pool_state(),
                        &mesh_gs,
                        cur.vertex_as_compute.is_some(),
                        cur.switch_summary.vs_uses_draw_parameters,
                        true,
                        false,
                        &|is_compute, stage| {
                            constant_buffer_use_mask(buffer_manager, is_compute, stage)
                        },
                    )
                } else {
                    cur.specialization_state.matches_graphics(
                        capabilities,
                        spec.pool_state(),
                        spec.graphics_state(),
                        cur.vertex_as_compute.is_some(),
                        cur.switch_summary.vs_uses_draw_parameters,
                        true,
                        ShaderCache::<R>::may_convert_vtg_to_compute(capabilities),
                        &|is_compute, stage| {
                            constant_buffer_use_mask(buffer_manager, is_compute, stage)
                        },
                    )
                };
                if matches {
                    if spec.is_changed() {
                        self.last_base_spec_stamp = 0;
                        if !self
                            .program_cache
                            .matches_last_pool_state(*spec.pool_state())
                        {
                            self.current_shader_spec_gen = None;
                        }
                    }
                    spec.set_shader(cur);
                    self.last_spec_state_gen = self.spec_state_gen;
                    self.last_spec_ubo_gen = cur_spec_ubo_gen;
                    self.last_has_draw_params = has_draw_params;
                    if diag_sh {
                        self.diag_shader.same_spec_hit += 1;
                        if let Some(t) = t_lk {
                            self.diag_shader.lookup_ns += Self::scale_group_sampled_ns(
                                u64::try_from(t.elapsed().as_nanos()).unwrap_or(0),
                            );
                        }
                    }
                    #[cfg(test)]
                    {
                        self.shader_fast_hits += 1;
                    }
                    return;
                }
            }
        }
        let mesh_key = (mesh_enabled && addresses_array[1] != 0).then(|| {
            let (task_va, mesh_va) = if addresses_array[3] != 0 {
                (addresses_array[1], addresses_array[3])
            } else {
                (0, addresses_array[1])
            };
            crate::shader::AmpereMeshKey {
                task_va,
                mesh_va,
                gs_sph_va: addresses_array[4],
                frag_va: addresses_array[5],
                mesh_shader_a: mesh_regs.0,
                mesh_shader_b: mesh_regs.1,
                mesh_init_shader: mesh_regs.2,
            }
        });

        let is_mesh = mesh_key.is_some();
        let vs_fs_only = fast_vs_fs
            || (!is_mesh
                && addresses_array[0] == 0
                && addresses_array[2] == 0
                && addresses_array[3] == 0
                && addresses_array[4] == 0);
        let spec_gen = if use_lookup_cache {
            let fast_stamp = self.base_spec_stamp(
                capabilities,
                spec.graphics_state(),
                is_mesh,
                self.program_cache.last_pool_idx,
            );
            if self.last_base_spec_stamp == fast_stamp
                && self.last_base_spec_stamp != 0
                && !spec.is_changed()
            {
                Some(self.last_base_spec_gen)
            } else {
                let cur_pool_state = *spec.pool_state();
                let pool_idx = if self.last_pool_state_gen == self.pool_state_gen
                    && self.program_cache.matches_last_pool_state(cur_pool_state)
                {
                    self.program_cache.last_pool_idx
                } else {
                    let (idx, is_replaced) = self.program_cache.pool_state_index(cur_pool_state);
                    if diag_sh && is_replaced {
                        self.diag_shader.pool_evict += 1;
                    }
                    self.last_pool_state_gen = self.pool_state_gen;
                    idx
                };
                self.program_cache.last_pool_idx = pool_idx;
                let stamp =
                    self.base_spec_stamp(capabilities, spec.graphics_state(), is_mesh, pool_idx);
                let generation = self.program_cache.generation_for_base::<R>(
                    stamp,
                    capabilities,
                    spec.graphics_state(),
                    is_mesh,
                    pool_idx,
                );
                self.last_base_spec_stamp = stamp;
                self.last_base_spec_gen = generation;
                Some(generation)
            }
        } else {
            self.last_spec_state_gen = 0;
            self.last_base_spec_stamp = 0;
            None
        };

        self.last_shader_vas = mesh_key
            .as_ref()
            .map_or((addresses_array[1], addresses_array[5]), |key| {
                (key.mesh_va, key.frag_va)
            });

        // Probe the 32-entry (`16 x 2`) 2-way shader-switch cache ahead of
        // `program_cache` when `use_lookup_cache && !self.program_replaced`,
        // moving the matched `Arc<CachedShaderProgram>` directly (O(1) set
        // index, zero linear `[u64; 6]` scan, zero `Arc::clone`).
        let mru_hit = if self.program_replaced {
            None
        } else {
            spec_gen.and_then(|generation| {
                let set_idx = shader_mru_set(
                    addresses_array[1],
                    addresses_array[5],
                    generation,
                    mesh_control,
                );
                let set = &self.shader_mru[set_idx];
                let matches_entry = |entry: &ShaderMruEntry| -> bool {
                    entry.addresses[1] == addresses_array[1]
                        && entry.addresses[5] == addresses_array[5]
                        && entry.spec_gen == generation
                        && entry.addresses == addresses_array
                        && entry.mesh_control == mesh_control
                        && entry.mesh_regs == mesh_regs
                        && (entry.ubo_spec_stages == 0
                            || ubo_masks_match(
                                &entry.program,
                                entry.ubo_spec_stages,
                                deps.buffer_manager,
                            ))
                };
                if set[0].as_ref().is_some_and(matches_entry) {
                    Some((set_idx, 0usize))
                } else if set[1].as_ref().is_some_and(matches_entry) {
                    Some((set_idx, 1usize))
                } else {
                    None
                }
            })
        };

        let (gs, ubo_spec_stages) = if let Some((set_idx, hit_way)) = mru_hit {
            if diag_sh {
                self.diag_shader.mru_hit += 1;
            }
            let same_cur = self.current_shader.as_ref().is_some_and(|cur| {
                self.shader_mru[set_idx][hit_way]
                    .as_ref()
                    .is_some_and(|entry| Arc::ptr_eq(cur, &entry.program))
            });
            if same_cur {
                if hit_way == 1 {
                    self.shader_mru[set_idx].swap(0, 1);
                }
                if let Some(cur) = &self.current_shader {
                    spec.set_shader(cur);
                }
                #[cfg(test)]
                {
                    self.shader_fast_hits += 1;
                }
                self.last_shader_vas_all = addresses_array;
                self.last_mesh_control = mesh_control;
                self.last_mesh_regs = mesh_regs;
                self.last_spec_state_gen = self.spec_state_gen;
                self.last_spec_ubo_gen = cur_spec_ubo_gen;
                self.last_has_draw_params = has_draw_params;
                self.current_shader_spec_gen = spec_gen;
                if let Some(t) = t_lk {
                    self.diag_shader.lookup_ns += Self::scale_group_sampled_ns(
                        u64::try_from(t.elapsed().as_nanos()).unwrap_or(0),
                    );
                }
                return;
            }
            let entry = self.shader_mru[set_idx][hit_way]
                .take()
                .expect("matched MRU slot");
            (entry.program, entry.ubo_spec_stages)
        } else {
            let recent_ref = spec_gen.and_then(|generation| {
                if vs_fs_only {
                    self.program_cache.find_vs_fs_direct_with_ubo_spec::<R>(
                        addresses_array[1],
                        addresses_array[5],
                        generation,
                        deps.buffer_manager,
                    )
                } else if let Some(key) = &mesh_key {
                    self.program_cache.find_mesh_with_ubo_spec::<R>(
                        key,
                        generation,
                        deps.buffer_manager,
                    )
                } else {
                    let addresses = ShaderAddresses {
                        vertex_a: addresses_array[0],
                        vertex_b: addresses_array[1],
                        tess_control: addresses_array[2],
                        tess_evaluation: addresses_array[3],
                        geometry: addresses_array[4],
                        fragment: addresses_array[5],
                    };
                    self.program_cache.find_with_ubo_spec::<R>(
                        &addresses,
                        generation,
                        deps.buffer_manager,
                    )
                }
            });

            if let Some((recent_prog, cached_ubo_spec, was_direct)) = recent_ref {
                if diag_sh {
                    if was_direct {
                        self.diag_shader.direct_hit += 1;
                    } else {
                        self.diag_shader.set_hit += 1;
                    }
                }
                if let Some(cur) = &self.current_shader {
                    if Arc::ptr_eq(cur, recent_prog) {
                        spec.set_shader(cur);
                        #[cfg(test)]
                        {
                            self.shader_fast_hits += 1;
                        }
                        if std::mem::take(&mut self.program_replaced) {
                            Self::bind_host_program(cur, deps);
                        }
                        self.last_shader_vas_all = addresses_array;
                        self.last_mesh_control = mesh_control;
                        self.last_mesh_regs = mesh_regs;
                        self.last_spec_state_gen = self.spec_state_gen;
                        self.last_spec_ubo_gen = cur_spec_ubo_gen;
                        self.last_has_draw_params = has_draw_params;
                        self.current_shader_spec_gen = spec_gen;
                        if let Some(t) = t_lk {
                            self.diag_shader.lookup_ns += Self::scale_group_sampled_ns(
                                u64::try_from(t.elapsed().as_nanos()).unwrap_or(0),
                            );
                        }
                        return;
                    }
                }
                (Arc::clone(recent_prog), cached_ubo_spec)
            } else {
                let va_hit = spec_gen.and_then(|generation| {
                    if let Some(key) = &mesh_key {
                        self.program_cache.find_mesh_by_va(
                            key,
                            generation,
                            capabilities,
                            spec.pool_state(),
                            spec.graphics_state(),
                            deps.buffer_manager,
                        )
                    } else if vs_fs_only {
                        self.program_cache.find_vs_fs_by_va::<R>(
                            addresses_array[1],
                            addresses_array[5],
                            generation,
                            capabilities,
                            spec.pool_state(),
                            spec.graphics_state(),
                            deps.buffer_manager,
                        )
                    } else {
                        None
                    }
                });
                if let Some((va_prog, va_ubo_spec)) = va_hit {
                    if diag_sh {
                        self.diag_shader.va_hit += 1;
                    }
                    if let Some(cur) = &self.current_shader {
                        if Arc::ptr_eq(cur, va_prog) {
                            spec.set_shader(cur);
                            if std::mem::take(&mut self.program_replaced) {
                                Self::bind_host_program(cur, deps);
                            }
                            self.last_shader_vas_all = addresses_array;
                            self.last_mesh_control = mesh_control;
                            self.last_mesh_regs = mesh_regs;
                            self.last_spec_state_gen = self.spec_state_gen;
                            self.last_spec_ubo_gen = cur_spec_ubo_gen;
                            self.last_has_draw_params = has_draw_params;
                            self.current_shader_spec_gen = spec_gen;
                            if let Some(t) = t_lk {
                                self.diag_shader.lookup_ns += Self::scale_group_sampled_ns(
                                    u64::try_from(t.elapsed().as_nanos()).unwrap_or(0),
                                );
                            }
                            return;
                        }
                    }
                    (Arc::clone(va_prog), va_ubo_spec)
                } else {
                    let addresses = ShaderAddresses {
                        vertex_a: addresses_array[0],
                        vertex_b: addresses_array[1],
                        tess_control: addresses_array[2],
                        tess_evaluation: addresses_array[3],
                        geometry: addresses_array[4],
                        fragment: addresses_array[5],
                    };
                    let Some((gs, computed_ubo_spec)) = self.resolve_or_compile_shader(
                        state,
                        draw_state,
                        spec,
                        deps,
                        &addresses,
                        mesh_key,
                        spec_gen,
                        use_lookup_cache,
                        cache_gen,
                    ) else {
                        if let Some(t) = t_lk {
                            self.diag_shader.lookup_ns += Self::scale_group_sampled_ns(
                                u64::try_from(t.elapsed().as_nanos()).unwrap_or(0),
                            );
                        }
                        return;
                    };

                    let same_shader = self
                        .current_shader
                        .as_ref()
                        .is_some_and(|cur| Arc::ptr_eq(cur, &gs));
                    if same_shader {
                        spec.set_shader(&gs);
                        if std::mem::take(&mut self.program_replaced) {
                            Self::bind_host_program(&gs, deps);
                        }
                        if use_lookup_cache {
                            self.last_shader_vas_all = addresses_array;
                            self.last_mesh_control = mesh_control;
                            self.last_mesh_regs = mesh_regs;
                            self.last_spec_state_gen = self.spec_state_gen;
                            self.last_spec_ubo_gen = cur_spec_ubo_gen;
                            self.last_has_draw_params = has_draw_params;
                            self.current_shader_spec_gen = spec_gen;
                        } else {
                            self.last_shader_vas_all = [u64::MAX; 6];
                            self.current_shader_spec_gen = None;
                        }
                        if let Some(t) = t_lk {
                            self.diag_shader.lookup_ns += Self::scale_group_sampled_ns(
                                u64::try_from(t.elapsed().as_nanos()).unwrap_or(0),
                            );
                        }
                        return;
                    }
                    (gs, computed_ubo_spec)
                }
            }
        };
        if let Some(t) = t_lk {
            self.diag_shader.lookup_ns +=
                Self::scale_group_sampled_ns(u64::try_from(t.elapsed().as_nanos()).unwrap_or(0));
        }

        // Consume the modified flag for spec state so that it isn't checked again.
        spec.set_shader(&gs);
        // Capture whether another engine replaced the host program before deciding
        // whether `bind_host_program` can be skipped when the host program matches.
        let was_program_replaced = std::mem::take(&mut self.program_replaced);

        let summary = gs.switch_summary;

        let old_vtg_writes_rt_layer = self.vtg_writes_rt_layer;
        let old_has_ssbos = self
            .current_shader
            .as_ref()
            .is_some_and(|s| s.graphics_has_ssbos);
        if old_has_ssbos || gs.graphics_has_ssbos {
            self.storage_buffers_source = None;
            if !gs.graphics_has_ssbos || !gs.graphics_ssbo_uses_cb {
                self.ssbo_cb_track_bufs.clear();
                self.ssbo_cb_track_valid = false;
            }
        }
        self.vtg_writes_rt_layer = summary.vtg_writes_rt_layer;

        let old_vs_clip_distances_written = self.vs_clip_distances_written;

        draw_state.vs_uses_instance_id = summary.vs_uses_instance_id;
        self.vs_uses_draw_parameters = summary.vs_uses_draw_parameters;
        self.vs_clip_distances_written = summary.vs_clip_distances_written;

        if summary.has_transform_feedback != deps.buffer_manager.has_transform_feedback_outputs {
            if !capabilities.supports_transform_feedback {
                // If host does not support transform feedback, and the shader
                // changed, we might need to update bindings as transform
                // feedback emulation uses storage buffer bindings that might
                // have been used for something else in a previous draw.
                deps.buffer_manager
                    .force_transform_feedback_and_storage_buffers_dirty();
                self.clear_gp_sb_snaps();
                self.prev_gp_buf_layout_hash = (0, 0);
            }

            deps.buffer_manager.has_transform_feedback_outputs = summary.has_transform_feedback;
        }

        if old_vs_clip_distances_written != self.vs_clip_distances_written {
            self.update_user_clip_state(state, deps);
        }

        // UpdateShaderBindings(gs.Bindings).
        let t_tex = sample_sh.then(std::time::Instant::now);
        if let Some(ref shared) = gs.shared_graphics_bindings {
            let same_tex_bindings = self.current_shader.as_ref().is_some_and(|cur| {
                cur.shared_graphics_bindings
                    .as_ref()
                    .is_some_and(|prev| Arc::ptr_eq(prev, shared))
            });
            if !same_tex_bindings {
                deps.texture_manager.set_graphics_bindings_arc(shared);
            }
        } else {
            deps.texture_manager.set_graphics_bindings(&gs.bindings);
        }
        if let Some(t) = t_tex {
            self.diag_shader.tex_ns +=
                Self::scale_group_sampled_ns(u64::try_from(t.elapsed().as_nanos()).unwrap_or(0));
        }
        self.texture_handles_in_root_table = summary.texture_handles_in_root_table;
        let t_buf = sample_sh.then(std::time::Instant::now);
        let layout_hash = gs.gp_buf_bindings.layout_hash;
        let bm_ptr = std::ptr::from_ref(deps.buffer_manager) as usize;
        let cur_rebind_gen = deps.buffer_manager.rebind_generation();
        let same_buf_bindings = layout_hash != (0, 0)
            && self.prev_gp_buf_layout_hash == layout_hash
            && self.prev_gp_buf_rebind_gen == cur_rebind_gen
            && self.prev_gp_buf_bm_ptr == bm_ptr;
        if !same_buf_bindings {
            deps.buffer_manager
                .set_graphics_program_buffer_bindings_precomputed(&gs);
            self.prev_gp_buf_layout_hash = layout_hash;
            self.prev_gp_buf_rebind_gen = cur_rebind_gen;
            self.prev_gp_buf_bm_ptr = bm_ptr;
        }
        if let Some(t) = t_buf {
            self.diag_shader.buf_ns +=
                Self::scale_group_sampled_ns(u64::try_from(t.elapsed().as_nanos()).unwrap_or(0));
        }

        if old_vtg_writes_rt_layer != self.vtg_writes_rt_layer {
            self.update_tracker.force_dirty(RENDER_TARGET_STATE_INDEX);
        }

        if summary.fs_uses_frag_coord {
            // Make sure we update the viewport size on the support buffer if
            // it will be consumed on the new shader.
            if !self.fs_reads_frag_coord {
                let y_control = YControl::from_bits_retain(
                    state.field::<u32>(offset_of!(ThreedClassState, y_control)),
                );
                if y_control.contains(YControl::NEGATE_Y) {
                    Self::update_support_buffer_viewport_size(state, deps);
                }
                self.fs_reads_frag_coord = true;
            }
        } else {
            self.fs_reads_frag_coord = false;
        }

        if !summary.is_compute_emulated_graphics {
            if draw_state.vertex_passthrough.is_some() {
                draw_state.vertex_as_compute = None;
                draw_state.geometry_as_compute = None;
                draw_state.ampere_mesh = None;
                draw_state.vertex_passthrough = None;
            }
        } else if gs.ampere_mesh.is_some() {
            draw_state.vertex_as_compute = None;
            draw_state.geometry_as_compute = None;
            draw_state.ampere_mesh = gs.ampere_mesh.clone();
            draw_state.vertex_passthrough = Some(Arc::clone(&gs.host_program));
        } else {
            draw_state.vertex_as_compute = gs.vertex_as_compute.clone();
            draw_state.geometry_as_compute = gs.geometry_as_compute.clone();
            draw_state.ampere_mesh = None;
            draw_state.vertex_passthrough = Some(Arc::clone(&gs.host_program));
        }

        let same_host_program = !was_program_replaced
            && self
                .current_shader
                .as_ref()
                .is_some_and(|cur| Arc::ptr_eq(&cur.host_program, &gs.host_program));
        if !same_host_program {
            let t_host = sample_sh.then(std::time::Instant::now);
            Self::bind_host_program(&gs, deps);
            if let Some(t) = t_host {
                self.diag_shader.host_ns += Self::scale_group_sampled_ns(
                    u64::try_from(t.elapsed().as_nanos()).unwrap_or(0),
                );
            }
        }
        let old_shader = self.current_shader.replace(gs);
        let old_spec_gen = self.current_shader_spec_gen;
        let old_ubo_spec_stages = self.current_shader_ubo_spec_stages;
        if let (Some(old_prog), Some(prev_spec_gen)) = (old_shader, old_spec_gen) {
            let displaced = ShaderMruEntry {
                addresses: self.last_shader_vas_all,
                spec_gen: prev_spec_gen,
                mesh_control: self.last_mesh_control,
                mesh_regs: self.last_mesh_regs,
                ubo_spec_stages: old_ubo_spec_stages,
                program: old_prog,
            };
            let set_idx = shader_mru_set(
                displaced.addresses[1],
                displaced.addresses[5],
                displaced.spec_gen,
                displaced.mesh_control,
            );
            let set = &mut self.shader_mru[set_idx];
            if set[0].is_none() {
                set[0] = Some(displaced);
            } else {
                set[1] = set[0].take();
                set[0] = Some(displaced);
            }
        }
        self.current_shader_ubo_spec_stages = ubo_spec_stages;
        if use_lookup_cache {
            self.last_shader_vas_all = addresses_array;
            self.last_mesh_control = mesh_control;
            self.last_mesh_regs = mesh_regs;
            self.last_spec_state_gen = self.spec_state_gen;
            self.last_spec_ubo_gen = cur_spec_ubo_gen;
            self.last_has_draw_params = has_draw_params;
            self.current_shader_spec_gen = spec_gen;
        } else {
            self.last_shader_vas_all = [u64::MAX; 6];
            self.current_shader_spec_gen = None;
        }
    }

    /// Cold path for [`Self::update_shader_state`]: probes [`ShaderCache`] for
    /// previously compiled variants and compiles missing shaders synchronously
    /// or asynchronously. Outlined so the hot lookup path keeps a minimal stack
    /// frame and instruction-cache footprint.
    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn resolve_or_compile_shader(
        &mut self,
        state: &State,
        draw_state: &mut DrawState,
        spec: &mut SpecializationStateUpdater<R>,
        deps: &mut StateUpdaterDeps<'_, R>,
        addresses: &ShaderAddresses,
        mesh_key: Option<crate::shader::AmpereMeshKey>,
        spec_gen: Option<u64>,
        use_lookup_cache: bool,
        cache_gen: Option<&mut u64>,
    ) -> Option<(Arc<CachedShaderProgram>, u8)> {
        let capabilities = deps.context.capabilities();
        // C# collects these inside ShaderCache.GetGraphicsShader; the Rust
        // cache takes them as parameters.
        let transform_feedback_descriptors = get_transform_feedback_descriptors(state);
        self.tf_descriptors
            .clone_from(&transform_feedback_descriptors);

        // Programs used before are found without the state that is only needed to
        // compile one.
        let used = {
            let buffer_manager: &BufferManager = deps.buffer_manager;
            let cb_use_mask = |is_compute: bool, stage: usize| {
                constant_buffer_use_mask(buffer_manager, is_compute, stage)
            };
            if let Some(key) = &mesh_key {
                deps.shader_cache.find_used_ampere_mesh_shader(
                    capabilities,
                    spec.pool_state(),
                    spec.graphics_state(),
                    key,
                    deps.memory_manager,
                    &cb_use_mask,
                )
            } else {
                deps.shader_cache.find_used_graphics_shader(
                    capabilities,
                    spec.pool_state(),
                    spec.graphics_state(),
                    addresses,
                    transform_feedback_descriptors.as_deref(),
                    deps.memory_manager,
                    &cb_use_mask,
                )
            }
        };

        let gs = if let Some(gs) = used {
            if diag_groups_enabled() {
                self.diag_shader.resolve_used += 1;
            }
            gs
        } else {
            if diag_groups_enabled() {
                self.diag_shader.compile += 1;
            }
            // Only read on a compile miss (not needed for cached program hits).
            let sampler_pool_maximum_id =
                if read_sampler_index(state) == SamplerIndex::ViaHeaderIndex {
                    state
                        .field::<PoolState>(offset_of!(ThreedClassState, texture_pool_state))
                        .maximum_id
                } else {
                    state
                        .field::<PoolState>(offset_of!(ThreedClassState, sampler_pool_state))
                        .maximum_id
                };

            self.update_pipeline_info(state, spec, deps);
            deps.buffer_manager
                .resolve_all_pending_gp_ubos(deps.buffer_cache, deps.memory_manager);
            if let Some(cg) = cache_gen {
                *cg = deps.buffer_cache.removal_generation();
            }

            let buffer_manager: &BufferManager = deps.buffer_manager;
            let cb_use_mask = |is_compute: bool, stage: usize| {
                constant_buffer_use_mask(buffer_manager, is_compute, stage)
            };

            if let Some(key) = mesh_key {
                if use_lookup_cache
                    && (AsyncShaderConditions {
                        enabled: deps.context.config().enable_async_shader_compile
                            && deps.context.config().skip_draw_while_compiling
                            && !sync_shaders_forced()
                            && capabilities.api == TargetApi::Vulkan,
                        frame_number: deps.context.frame_number(),
                        transform_feedback: transform_feedback_descriptors.is_some(),
                        rasterizer_discard: self.pipeline.rasterizer_discard,
                        vtg_to_compute: false,
                        indexed_or_indirect: true,
                        vertex_count: draw_state.draw_vertex_count,
                        samples: self.pipeline.samples_count,
                        frame_dump: crate::frame_dump::is_active(),
                    })
                    .allow_async()
                {
                    let spec_key =
                        GraphicsSpecKey::new_mesh(capabilities, spec.graphics_state(), |_, s| {
                            buffer_manager.get_graphics_uniform_buffer_use_mask(s)
                        });
                    let gs = deps.shader_cache.try_get_ampere_mesh_shader_async(
                        capabilities,
                        spec.pool_state(),
                        spec.graphics_state(),
                        key,
                        ShaderCache::<R>::fast_hash(&spec_key),
                        sampler_pool_maximum_id,
                        Some(self.pipeline),
                        buffer_manager,
                        deps.memory_manager,
                        &cb_use_mask,
                        deps.support_buffer_updater.root_table_snapshot(),
                    );
                    let Some(gs) = gs else {
                        draw_state.shader_compiling = true;
                        self.current_shader = None;
                        self.current_shader_spec_gen = None;
                        self.current_shader_ubo_spec_stages = 0;
                        self.last_spec_state_gen = 0;
                        self.update_tracker.force_dirty(SHADER_STATE_INDEX);
                        return None;
                    };
                    gs
                } else {
                    deps.shader_cache.get_ampere_mesh_shader(
                        capabilities,
                        spec.pool_state(),
                        spec.graphics_state(),
                        key,
                        sampler_pool_maximum_id,
                        Some(self.pipeline),
                        buffer_manager,
                        deps.memory_manager,
                        &cb_use_mask,
                        deps.support_buffer_updater.root_table_snapshot(),
                    )
                }
            } else if use_lookup_cache
                && (AsyncShaderConditions {
                    enabled: deps.context.config().enable_async_shader_compile
                        && deps.context.config().skip_draw_while_compiling
                        && !sync_shaders_forced()
                        && capabilities.api == TargetApi::Vulkan,
                    frame_number: deps.context.frame_number(),
                    transform_feedback: transform_feedback_descriptors.is_some(),
                    rasterizer_discard: self.pipeline.rasterizer_discard,
                    vtg_to_compute: ShaderCache::<R>::may_convert_vtg_to_compute(capabilities),
                    indexed_or_indirect: draw_state.draw_indirect
                        || (draw_state.draw_indexed
                            && (draw_state.index_count <= 0
                                || draw_state.index_count > MAX_SYNC_SHADER_VERTICES)),
                    vertex_count: draw_state.draw_vertex_count,
                    samples: self.pipeline.samples_count,
                    frame_dump: crate::frame_dump::is_active(),
                })
                .allow_async()
            {
                let spec_key = GraphicsSpecKey::new(capabilities, spec.graphics_state(), |_, s| {
                    buffer_manager.get_graphics_uniform_buffer_use_mask(s)
                });
                let gs = deps.shader_cache.try_get_graphics_shader_async(
                    capabilities,
                    spec.pool_state(),
                    spec.graphics_state(),
                    *addresses,
                    ShaderCache::<R>::fast_hash(&spec_key),
                    sampler_pool_maximum_id,
                    Some(self.pipeline),
                    buffer_manager,
                    deps.memory_manager,
                    &cb_use_mask,
                    self.is_ampere,
                    deps.support_buffer_updater.root_table_snapshot(),
                );
                let Some(gs) = gs else {
                    // Draws are skipped until the program is there. The next one
                    // looks for it again.
                    draw_state.shader_compiling = true;
                    self.current_shader = None;
                    self.current_shader_spec_gen = None;
                    self.current_shader_ubo_spec_stages = 0;
                    self.last_spec_state_gen = 0;
                    self.update_tracker.force_dirty(SHADER_STATE_INDEX);
                    return None;
                };
                gs
            } else {
                deps.shader_cache.get_graphics_shader(
                    capabilities,
                    spec.pool_state(),
                    spec.graphics_state(),
                    *addresses,
                    sampler_pool_maximum_id,
                    Some(self.pipeline),
                    transform_feedback_descriptors,
                    buffer_manager,
                    deps.memory_manager,
                    &cb_use_mask,
                    self.is_ampere,
                    deps.support_buffer_updater.root_table_snapshot(),
                )
            }
        };

        let ubo_spec_stages = if let Some(generation) = spec_gen {
            if let Some(key) = &mesh_key {
                self.program_cache.insert_mesh::<R>(key, generation, &gs)
            } else {
                self.program_cache.insert::<R>(addresses, generation, &gs)
            }
        } else {
            extract_ubo_spec_stages(&gs.specialization_state)
        };

        Some((gs, ubo_spec_stages))
    }

    /// Binds the host program of `shader` on the pipeline.
    ///
    /// The shader cache hands the host program back type-erased; the
    /// backend pipeline binds the renderer's concrete program type (the
    /// same `Program::as_any` bridge `ThreeDClass::resolve_host_program`
    /// uses). The downcast cannot fail in practice, since the same
    /// renderer both compiles and binds the program.
    fn bind_host_program(shader: &CachedShaderProgram, deps: &StateUpdaterDeps<'_, R>) {
        if let Some(program) = shader.host_program.as_any().downcast_ref::<R::Program>() {
            deps.context.renderer().pipeline().set_program(program);
        } else {
            tracing::debug!(target: "gpu", "Host program type does not match the renderer backend.");
        }
    }

    /// Updates the pipeline-state mirror from the render target registers
    /// before shader compilation. Mirrors C# `ShaderCache.UpdatePipelineInfo`
    /// (which the C# `GetGraphicsShader` runs; the Rust cache takes the
    /// pipeline state as a parameter, so the updater does it here).
    fn update_pipeline_info(
        &mut self,
        state: &State,
        spec: &mut SpecializationStateUpdater<R>,
        deps: &mut StateUpdaterDeps<'_, R>,
    ) {
        // C# `channel.TextureManager.UpdateRenderTargets()`; the scale
        // mismatch result is ignored here just as in C#.
        let _ = deps
            .texture_manager
            .update_render_targets(deps.context.renderer().pipeline());

        let rt_control = state.field::<RtControl>(offset_of!(ThreedClassState, rt_control));
        let msaa_mode = read_msaa_mode(state);

        self.pipeline.samples_count = (TextureMsaaModeConverter::samples_in_x(msaa_mode)
            * TextureMsaaModeConverter::samples_in_y(msaa_mode))
            as i32;

        let count = rt_control.unpack_count() as usize;

        for index in 0..TOTAL_RENDER_TARGETS {
            let rt_index = rt_control.unpack_permutation_index(index as i32) as usize;

            let color_regs = read_rt_color_registers(state, rt_index);

            if index >= count || color_regs.format_raw == 0 || color_regs.width_or_stride == 0 {
                self.pipeline.attachment_enable[index] = false;
                self.pipeline.attachment_formats[index] = Format::R8G8B8A8Unorm;
            } else {
                self.pipeline.attachment_enable[index] = true;
                self.pipeline.attachment_formats[index] =
                    color_format_info(color_regs.format_raw).format;
            }
        }

        self.pipeline.depth_stencil_enable =
            read_bool(state, offset_of!(ThreedClassState, rt_depth_stencil_enable));
        self.pipeline.depth_stencil_format = if self.pipeline.depth_stencil_enable {
            let format_raw = state.field::<u32>(
                offset_of!(ThreedClassState, rt_depth_stencil_state)
                    + offset_of!(super::state_gal_structs::RtDepthStencilState, format),
            );
            zeta_format_info(format_raw).format
        } else {
            Format::D24UnormS8Uint
        };

        self.pipeline.vertex_buffer_count = TOTAL_VERTEX_BUFFERS as i32;
        self.pipeline.topology = spec.graphics_state().topology;
    }

    /// Updates the viewport size on the support buffer for fragment shader
    /// access. Mirrors C# `StateUpdater.UpdateSupportBufferViewportSize`.
    fn update_support_buffer_viewport_size(state: &State, deps: &mut StateUpdaterDeps<'_, R>) {
        let transform =
            state.field::<ViewportTransform>(offset_of!(ThreedClassState, viewport_transform));

        let scale_x = transform.scale_x.abs();
        let scale_y = transform.scale_y;

        let width = scale_x * 2.0;
        let height = scale_y * 2.0;

        deps.support_buffer_updater
            .set_viewport_size(width, height.abs());
    }
}

// ---------------------------------------------------------------------------
// Register file readers
// ---------------------------------------------------------------------------

/// Reads a `Boolean32` register: bit 0 decides truthiness, like the C#
/// `Boolean32` implicit bool conversion.
fn read_bool(state: &State, offset: usize) -> bool {
    state.field::<u32>(offset) & 1 != 0
}

/// Reads the raw `IndexBufferState.Type` register value
/// (0 = `UByte`, 1 = `UShort`, 2 = `UInt`).
fn read_index_type_raw(state: &State) -> u32 {
    state.field::<u32>(
        offset_of!(ThreedClassState, index_buffer_state)
            + offset_of!(super::state_gal_structs::IndexBufferState, index_type),
    )
}

/// Reads the `SamplerIndex` register. Any raw value other than 1 behaves as
/// `Independently`, matching the C# equality comparison against
/// `ViaHeaderIndex`.
fn read_sampler_index(state: &State) -> SamplerIndex {
    if state.field::<u32>(offset_of!(ThreedClassState, sampler_index)) == 1 {
        SamplerIndex::ViaHeaderIndex
    } else {
        SamplerIndex::Independently
    }
}

/// Reads the `RtMsaaMode` register. Unknown raw values behave as `Ms1x1`,
/// matching the C# `SamplesInX/Y` switch defaults of 1.
fn read_msaa_mode(state: &State) -> TextureMsaaMode {
    match state.field::<u32>(offset_of!(ThreedClassState, rt_msaa_mode)) {
        2 => TextureMsaaMode::Ms2x2,
        4 => TextureMsaaMode::Ms4x2,
        5 => TextureMsaaMode::Ms2x1,
        6 => TextureMsaaMode::Ms4x4,
        _ => TextureMsaaMode::Ms1x1,
    }
}

/// Reads a `ColorF` register block (4 consecutive `f32` registers).
fn read_color_f(state: &State, offset: usize) -> ColorF {
    let components = state.field::<[f32; 4]>(offset);
    ColorF::new(components[0], components[1], components[2], components[3])
}

/// The raw color render target registers for one target, as read from the
/// register file (the enum-typed fields stay raw).
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct RtColorRegisters {
    address: GpuVa,
    width_or_stride: i32,
    height: i32,
    format_raw: u32,
    memory_layout: crate::engine::types::MemoryLayout,
    depth: i32,
    layer_size: i32,
}

/// Reads the raw color render target registers for target `index`.
fn read_rt_color_registers(state: &State, index: usize) -> RtColorRegisters {
    let base = offset_of!(ThreedClassState, rt_color_state) + index * size_of::<RtColorState>();

    RtColorRegisters {
        address: state.field::<GpuVa>(base + offset_of!(RtColorState, address)),
        width_or_stride: state.field::<i32>(base + offset_of!(RtColorState, width_or_stride)),
        height: state.field::<i32>(base + offset_of!(RtColorState, height)),
        format_raw: state.field::<u32>(base + offset_of!(RtColorState, format)),
        memory_layout: crate::engine::types::MemoryLayout {
            packed: state.field::<u32>(base + offset_of!(RtColorState, memory_layout)),
        },
        depth: state.field::<i32>(base + offset_of!(RtColorState, depth)),
        layer_size: state.field::<i32>(base + offset_of!(RtColorState, layer_size)),
    }
}

/// Reads the raw depth-stencil target registers.
fn read_rt_depth_stencil_registers(state: &State) -> RtDepthStencilRegisters {
    type DsRegs = super::state_gal_structs::RtDepthStencilState;
    const DS: usize = offset_of!(ThreedClassState, rt_depth_stencil_state);

    RtDepthStencilRegisters {
        address: state.field::<GpuVa>(DS + offset_of!(DsRegs, address)),
        format_raw: state.field::<u32>(DS + offset_of!(DsRegs, format)),
        memory_layout: state.field::<u32>(DS + offset_of!(DsRegs, memory_layout)),
        layer_size: state.field::<i32>(DS + offset_of!(DsRegs, layer_size)),
        size: state.field::<Size3D>(offset_of!(ThreedClassState, rt_depth_stencil_size)),
    }
}

/// Zeroed disabled [`RtColorState`] sentinel for minimal specialization updates.
const EMPTY_RT_COLOR_STATE: RtColorState = RtColorState {
    address: GpuVa { high: 0, low: 0 },
    width_or_stride: 0,
    height: 0,
    format: ColorFormat::R8G8B8A8Unorm,
    memory_layout: crate::engine::types::MemoryLayout { packed: 0 },
    depth: 0,
    layer_size: 0,
    base_layer: 0,
    unknown_0x24: 0,
    padding: [0; 6],
};

/// Returns the fragment output [`ryujinx_graphics_shader::enums::AttributeType`]
/// corresponding to a raw Maxwell color format register value.
#[inline]
fn color_format_attr_type(format_raw: u32) -> ryujinx_graphics_shader::enums::AttributeType {
    use ryujinx_graphics_shader::enums::AttributeType;

    let format = color_format_info(format_raw).format;
    if format.is_int() {
        if format.is_signed_int() {
            AttributeType::SINT
        } else {
            AttributeType::UINT
        }
    } else {
        AttributeType::FLOAT
    }
}

/// Whether `fmt` is a floating-point color format subject to Maxwell's
/// `SET_BLEND_FLOAT_OPTION` (`ZERO_TIMES_ANYTHING_IS_ZERO`) guard.
#[inline]
const fn is_float_format(fmt: Format) -> bool {
    matches!(
        fmt,
        Format::R16Float
            | Format::R32Float
            | Format::R16G16Float
            | Format::R32G32Float
            | Format::R16G16B16Float
            | Format::R32G32B32Float
            | Format::R16G16B16A16Float
            | Format::R32G32B32A32Float
            | Format::R11G11B10Float
    )
}

/// Returns the 2-bit `SET_BLEND_FLOAT_OPTION` guard code for one blend slot.
#[inline]
const fn blend_zero_bits(desc: &BlendDescriptor) -> u32 {
    if !desc.enable {
        return 0;
    }
    let additive = matches!(
        desc.color_op,
        BlendOp::Add
            | BlendOp::AddGl
            | BlendOp::Subtract
            | BlendOp::SubtractGl
            | BlendOp::ReverseSubtract
            | BlendOp::ReverseSubtractGl
    );
    if !additive {
        return 0;
    }
    let dst_reads_src_color = matches!(
        desc.color_dst_factor,
        BlendFactor::SrcColor
            | BlendFactor::SrcColorGl
            | BlendFactor::OneMinusSrcColor
            | BlendFactor::OneMinusSrcColorGl
    );
    if dst_reads_src_color {
        return 0;
    }
    match desc.color_src_factor {
        BlendFactor::SrcAlpha | BlendFactor::SrcAlphaGl => 1,
        BlendFactor::OneMinusSrcAlpha | BlendFactor::OneMinusSrcAlphaGl => 2,
        _ => 0,
    }
}

/// Checks if a render target color buffer is used. Colors are disabled by
/// writing 0 to the format. Mirrors C# `StateUpdater.IsRtEnabled`, on the raw
/// register values.
const fn is_rt_enabled_raw(format_raw: u32, width_or_stride: i32) -> bool {
    format_raw != 0 && width_or_stride != 0
}

/// `ColorFormat.NoAlpha()` on the raw register value; unknown formats have no
/// `NoAlpha` classification in C# either (the extension returns false).
fn color_format_no_alpha(format_raw: u32) -> bool {
    ColorFormat::try_from(format_raw).is_ok_and(ColorFormat::no_alpha)
}

/// `ColorFormat.Convert()` on the raw register value; unknown formats map to
/// `FormatInfo.Default`, matching the C# switch default.
fn color_format_info(format_raw: u32) -> FormatInfo {
    ColorFormat::try_from(format_raw).map_or(FormatInfo::DEFAULT, ColorFormat::convert)
}

/// `ZetaFormat.Convert()` on the raw register value; unknown formats map to
/// `FormatInfo.Default`, matching the C# switch default. `pub(crate)`: the
/// draw manager's clear path shares it for the full-clear detection
/// (C# `_state.State.RtDepthStencilState.Format.Convert()`).
pub(crate) const fn zeta_format_info(format_raw: u32) -> FormatInfo {
    match format_raw {
        0xa => ZetaFormat::Zf32.convert(),
        0x13 => ZetaFormat::Z16.convert(),
        0x14 => ZetaFormat::Z24S8.convert(),
        0x15 => ZetaFormat::X8Z24.convert(),
        0x16 => ZetaFormat::S8Z24.convert(),
        0x17 => ZetaFormat::S8Uint.convert(),
        0x19 => ZetaFormat::Zf32X24S8.convert(),
        _ => FormatInfo::DEFAULT,
    }
}

/// Resolves the texture constant-buffer slot index.
///
/// On Maxwell (`0xB197`), the guest writes `SET_BINDLESS_TEXTURE` (`0x2608`,
/// typically `2` under NVN). On Ampere (`0xC797`), texture instructions encode
/// the constant-buffer bank directly (`c[2]` for NVN2's texture handle table,
/// mapped to `DEFAULT_CBUF_SLOT` in the Ampere decoder) and `0x2608` is not
/// written, leaving `texture_buffer_index == 0`. Defaulting an unset `0` to
/// `2` on Ampere aligns `TextureBindingsManager` and `GpuChannelPoolState`
/// with NVN2's `c[2]` handle table.
fn effective_texture_buffer_index(state: &State, is_ampere: bool) -> i32 {
    let raw = state.field::<u32>(offset_of!(ThreedClassState, texture_buffer_index)) as i32;
    if is_ampere && raw == 0 { 2 } else { raw }
}

/// Gets the current texture pool state. Mirrors C# `StateUpdater.GetPoolState`.
fn get_pool_state(state: &State, is_ampere: bool) -> GpuChannelPoolState {
    let texture_pool = state.field::<PoolState>(offset_of!(ThreedClassState, texture_pool_state));

    GpuChannelPoolState::new(
        texture_pool.address.pack(),
        texture_pool.maximum_id,
        effective_texture_buffer_index(state, is_ampere),
    )
}

/// Gets the depth mode that is currently being used (zero to one or minus one
/// to one). Mirrors C# `StateUpdater.GetDepthMode`.
fn get_depth_mode(state: &State) -> DepthMode {
    let transform =
        state.field::<ViewportTransform>(offset_of!(ThreedClassState, viewport_transform));
    let extents = state.field::<ViewportExtents>(offset_of!(ThreedClassState, viewport_extents));

    if !extents.depth_near.is_infinite()
        && !extents.depth_far.is_infinite()
        && (extents.depth_far - extents.depth_near) != 0.0
    {
        // Try to guess the depth mode being used on the high level API based
        // on current transform. It is setup like so by said APIs:
        // If depth mode is ZeroToOne:
        //  TranslateZ = Near
        //  ScaleZ = Far - Near
        // If depth mode is MinusOneToOne:
        //  TranslateZ = (Near + Far) / 2
        //  ScaleZ = (Far - Near) / 2
        // DepthNear/Far are sorted such as that Near is always less than Far.
        if extents.depth_near != transform.translate_z && extents.depth_far != transform.translate_z
        {
            DepthMode::MinusOneToOne
        } else {
            DepthMode::ZeroToOne
        }
    } else {
        // If we can't guess from the viewport transform, then just use the
        // depth mode register.
        if state.field::<u32>(offset_of!(ThreedClassState, depth_mode)) & 1 == 0 {
            DepthMode::MinusOneToOne
        } else {
            DepthMode::ZeroToOne
        }
    }
}

/// Builds the transform feedback descriptors from the guest registers when
/// transform feedback is enabled. Mirrors C#
/// `ShaderCache.GetTransformFeedbackDescriptors`.
fn get_transform_feedback_descriptors(state: &State) -> Option<Vec<TransformFeedbackDescriptor>> {
    if !read_bool(state, offset_of!(ThreedClassState, tf_enable)) {
        return None;
    }

    let mut descriptors = Vec::with_capacity(TOTAL_TRANSFORM_FEEDBACK_BUFFERS);

    for index in 0..TOTAL_TRANSFORM_FEEDBACK_BUFFERS {
        let tf = state.field::<TfState>(
            offset_of!(ThreedClassState, tf_state) + index * size_of::<TfState>(),
        );
        let varying_locations = state.field::<[u32; 32]>(
            offset_of!(ThreedClassState, tf_varying_locations) + index * size_of::<[u32; 32]>(),
        );

        descriptors.push(TransformFeedbackDescriptor::new(
            tf.buffer_index,
            tf.stride,
            tf.varyings_count,
            varying_locations,
        ));
    }

    Some(descriptors)
}

// ---------------------------------------------------------------------------
// Size heuristics (pure, unit tested)
// ---------------------------------------------------------------------------

/// Whether the raw index type register value stands for less than 32 bits
/// (0 = `UByte`, 1 = `UShort`).
const fn is_small_index_type(index_type_raw: u32) -> bool {
    index_type_raw == 0 || index_type_raw == 1
}

/// The size that covers the whole range of a small index type, for draws where
/// that limits how much of a vertex buffer can be read.
fn index_type_size_limit(
    stride: i32,
    index_type_raw: u32,
    first_vertex: u32,
    draw_state: &DrawState,
    instanced: bool,
) -> Option<u64> {
    let limited = stride > 0
        && is_small_index_type(index_type_raw)
        && draw_state.draw_indexed
        && !draw_state.draw_indirect
        && !instanced;

    limited.then(|| {
        let index_range: u64 = if index_type_raw == 0 { 0x100 } else { 0x10000 };

        (index_range + u64::from(first_vertex)) * u64::from(stride as u32)
    })
}

/// Computes the bound size of one vertex buffer (the size heuristics of C#
/// `UpdateVertexBufferState`): indexed and inline-index draws start from the
/// end-address size, optionally clamped by the small-index-type maximum or the
/// mapped size past the 256 MB threshold; non-indexed draws derive the size
/// from the vertex count and stride.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn compute_vertex_buffer_size(
    memory_manager: &MemoryManager,
    mapped_sizes: &mut MappedSizeCache,
    address: u64,
    vb_size: u64,
    stride: i32,
    index_type_raw: u32,
    first_vertex: u32,
    first_instance: u32,
    draw_state: &DrawState,
    instanced: bool,
) -> u64 {
    let index_limit =
        index_type_size_limit(stride, index_type_raw, first_vertex, draw_state, instanced);
    compute_vertex_buffer_size_with_limit(
        memory_manager,
        mapped_sizes,
        None,
        address,
        vb_size,
        stride,
        first_instance,
        draw_state,
        instanced,
        index_limit,
    )
    .0
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn compute_vertex_buffer_size_with_limit(
    memory_manager: &MemoryManager,
    mapped_sizes: &mut MappedSizeCache,
    vb_cache_ctx: Option<(&mut BufferManager, usize, u64, u64, u64, u32)>,
    address: u64,
    vb_size: u64,
    stride: i32,
    first_instance: u32,
    draw_state: &DrawState,
    instanced: bool,
    index_limit: Option<u64>,
) -> (u64, Option<VbCachedRegionHint>) {
    if draw_state.ib_streamer.has_inline_index_data()
        || draw_state.draw_indexed
        || stride == 0
        || instanced
    {
        // This size may be (much) larger than the real vertex buffer size.
        // Avoid calculating it this way, unless we don't have any other option.
        let mut size = vb_size;
        let mut hint = None;

        if let Some(limit) = index_limit {
            // If the index type is a small integer type, then we might be
            // still able to reduce the vertex buffer size based on the maximum
            // possible index value.
            size = size.min(limit);
        } else if size > VERTEX_BUFFER_SIZE_TO_MAPPED_SIZE_THRESHOLD {
            hint = vb_cache_ctx.and_then(|(bm, slot_idx, remap_gen, vb_epoch, cache_gen, ftag)| {
                bm.probe_vb_region_cached_slot(
                    slot_idx, address, size, remap_gen, vb_epoch, cache_gen, ftag,
                )
            });
            if hint.is_none() {
                // Make sure we have a sane vertex buffer size, since in some cases
                // applications might set the "end address" of the vertex buffer to
                // the end of the GPU address space, which would result in a
                // several GBs large buffer.
                size = mapped_sizes.get_mapped_size(memory_manager, address, size);
            }
        }

        (size, hint)
    } else {
        // For non-indexed draws, we can guess the size from the vertex count
        // and stride, matching C# `StateUpdater.UpdateVertexBufferState`:
        // `size = Math.Min(vbSize, (ulong)((firstInstance + drawFirstVertex + drawVertexCount) * stride));`
        let guessed = i64::from(
            (first_instance as i32)
                .wrapping_add(draw_state.draw_first_vertex)
                .wrapping_add(draw_state.draw_vertex_count)
                .wrapping_mul(stride),
        ) as u64;

        let mut size = vb_size.min(guessed);
        let mut hint = None;
        if size > VERTEX_BUFFER_SIZE_TO_MAPPED_SIZE_THRESHOLD {
            hint = vb_cache_ctx.and_then(|(bm, slot_idx, remap_gen, vb_epoch, cache_gen, ftag)| {
                bm.probe_vb_region_cached_slot(
                    slot_idx, address, size, remap_gen, vb_epoch, cache_gen, ftag,
                )
            });
            if hint.is_none() {
                size = mapped_sizes.get_mapped_size(memory_manager, address, size);
            }
        }
        (size, hint)
    }
}

/// Computes the bound size of the index buffer from the draw parameters (the
/// size logic of C# `UpdateIndexBufferState`): `first + count` elements, times
/// the element size of the raw index type (unknown types multiply by 1, like
/// the C# switch).
const fn compute_index_buffer_size(first_index: i32, index_count: i32, index_type_raw: u32) -> u64 {
    // C# casts the (unchecked) int sum to ulong, sign-extending.
    let size = first_index.wrapping_add(index_count) as i64 as u64;

    match index_type_raw {
        1 => size * 2, // UShort
        2 => size * 4, // UInt
        _ => size,
    }
}

// ---------------------------------------------------------------------------
// Blend factor filtering
// ---------------------------------------------------------------------------

/// Gets a blend factor for the color target currently. This will return
/// `factor` unless the target format has no alpha component, in which case it
/// will replace destination alpha factor with a constant factor of one or
/// zero. Mirrors C# `StateUpdater.FilterBlendFactor`.
fn filter_blend_factor(state: &State, factor: BlendFactor, index: usize) -> BlendFactor {
    // Honor `rt_control` RT permutation (matching `update_render_target_state`
    // and `update_blend_zero_mask`) so permuted UI/deferred passes inspect the
    // right render target's format when clamping RGBX `DstAlpha` factors.
    let rt_control = state.field::<RtControl>(offset_of!(ThreedClassState, rt_control));
    let rt_index = if rt_control.unpack_count() > 0 {
        usize::try_from(rt_control.unpack_permutation_index(index as i32))
            .unwrap_or(index)
            .min(TOTAL_RENDER_TARGETS - 1)
    } else {
        index.min(TOTAL_RENDER_TARGETS - 1)
    };
    let format_raw = state.field::<u32>(
        offset_of!(ThreedClassState, rt_color_state)
            + rt_index * size_of::<RtColorState>()
            + offset_of!(RtColorState, format),
    );

    if color_format_no_alpha(format_raw) {
        match factor {
            BlendFactor::DstAlpha | BlendFactor::DstAlphaGl => BlendFactor::One,
            BlendFactor::OneMinusDstAlpha | BlendFactor::OneMinusDstAlphaGl => BlendFactor::Zero,
            _ => factor,
        }
    } else {
        factor
    }
}

// ---------------------------------------------------------------------------
// Bindings support
// ---------------------------------------------------------------------------

/// The constant-buffer-use mask provider handed to the shader cache
/// (C# reads it through `channel.BufferManager`).
fn constant_buffer_use_mask(buffer_manager: &BufferManager, is_compute: bool, stage: usize) -> u32 {
    if is_compute {
        buffer_manager.get_compute_uniform_buffer_use_mask()
    } else {
        buffer_manager.get_graphics_uniform_buffer_use_mask(stage)
    }
}

/// Whether any texture or image explicitly has its handle in the Ampere root
/// table, rather than in the default slot for them.
#[cfg(test)]
fn has_handles_in_root_table(bindings: &CachedShaderBindings) -> bool {
    bindings
        .texture_bindings
        .iter()
        .chain(&bindings.image_bindings)
        .flatten()
        .any(|info| {
            let (texture, sampler) = texture_handle::unpack_slots(info.cbuf_slot, -1);
            texture == crate::constants::AMPERE_ROOT_TABLE_SLOT
                || sampler == crate::constants::AMPERE_ROOT_TABLE_SLOT
        })
}

/// Guest CPU VA / physical backing page size for direct constant-buffer reads.
const CBUF_PAGE_SIZE: u64 = 4096;
/// Sentinel `(stage, cbuf_slot)` tag indicating an empty [`CachedCbufPage`] slot.
const EMPTY_CBUF_TAG: u16 = u16::MAX;
/// Backing-host query state: not yet queried from `PhysicalMemoryOps`.
const BACKING_STATE_UNQUERIED: u8 = 0;
/// Backing-host query state: linear DRAM backing view is available.
const BACKING_STATE_AVAILABLE: u8 = 1;
/// Backing-host query state: no linear DRAM backing view; fall back to `read`.
const BACKING_STATE_UNAVAILABLE: u8 = 2;

/// Single 4 KiB host-mapped page window for one `(stage, cbuf_slot)`.
#[derive(Clone, Copy)]
struct CachedCbufPage {
    /// Packed `((stage as u16) << 8) | (cbuf_slot as u16)`, or `EMPTY_CBUF_TAG`.
    tag: u16,
    /// Maximum byte delta (`slice_len - 4`) readable as a 4-byte word from
    /// `host_ptr`. Only populated when `slice_len >= 4`.
    max_delta: u32,
    /// Constant-buffer byte offset corresponding to `host_ptr`.
    cbuf_min_off: u64,
    /// Host pointer into the unprotected RW linear DRAM backing view.
    host_ptr: *const u8,
}

impl CachedCbufPage {
    const EMPTY: Self = Self {
        tag: EMPTY_CBUF_TAG,
        max_delta: 0,
        cbuf_min_off: 0,
        host_ptr: core::ptr::null(),
    };
}

/// Number of `(stage, cbuf_slot)` sets in [`PersistentCbufPageCache`].
const PERSISTENT_CBUF_PAGE_SLOTS: usize = SHADER_STAGES * TOTAL_GP_UNIFORM_BUFFERS;
/// Associativity of [`PersistentCbufPageCache::slots`] (2 ways per `(stage, cbuf_slot)`).
const PERSISTENT_CBUF_PAGE_WAYS: usize = 2;
/// Number of direct-mapped 4 KiB CPU-VA page entries in [`PersistentCbufPageCache::tlb`].
const CBUF_BACKING_TLB_LEN: usize = 256;
/// Number of direct-mapped contiguous multi-page VA span entries in
/// [`PersistentCbufPageCache::multi_page_spans`].
const CBUF_MULTI_PAGE_SPAN_LEN: usize = 256;
/// Number of MRU `slot_gen`-independent contiguous linear-DRAM backing spans in
/// [`PersistentCbufPageCache::linear_spans`] for dynamic ring-buffer CBs.
const CBUF_LINEAR_SPAN_WAYS: usize = 32;

#[inline]
const fn cbuf_backing_tlb_slot(cpu_va_page: u64) -> usize {
    const { assert!(CBUF_BACKING_TLB_LEN == 256) };
    (((cpu_va_page >> 12).wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 56) as usize
}

#[inline]
const fn cbuf_multi_page_span_slot(first_va_page: u64) -> usize {
    const { assert!(CBUF_MULTI_PAGE_SPAN_LEN == 256) };
    (((first_va_page >> 12).wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 56) as usize
}

/// Verified contiguous linear-DRAM CPU-VA backing span `[va_start, va_end)` ->
/// `[host_base, host_base + (va_end - va_start))` valid for
/// [`PersistentCbufPageCache::cached_remap_gen`], automatically coalesced as a
/// dynamic ring-buffer CB steps across consecutive 4 KiB pages.
#[derive(Clone, Copy)]
struct LinearCbufSpan {
    va_start: u64,
    va_end: u64,
    host_base: usize,
}

impl LinearCbufSpan {
    const EMPTY: Self = Self {
        va_start: 0,
        va_end: 0,
        host_base: 0,
    };
}

/// Page-keyed `(cpu_va_page -> page_host_addr)` TLB entry valid for
/// [`PersistentCbufPageCache::cached_remap_gen`].
#[derive(Clone, Copy)]
struct CbufBackingTlbEntry {
    cpu_va_page: u64,
    page_host_addr: usize,
}

impl CbufBackingTlbEntry {
    const EMPTY: Self = Self {
        cpu_va_page: u64::MAX,
        page_host_addr: 0,
    };
}

/// Verified contiguous multi-page linear-DRAM backing span
/// `[first_va_page, first_va_page + num_pages * CBUF_PAGE_SIZE)`, keyed by
/// `(first_va_page, num_pages, remap_gen)` so consecutive dynamic ring-UBO
/// advances within the same multi-page VA span resolve in O(1) without
/// per-page TLB/translate loops.
#[derive(Clone, Copy)]
struct MultiPageSpanEntry {
    first_va_page: u64,
    remap_gen: u64,
    first_page_host_addr: usize,
    num_pages: u8,
}

impl MultiPageSpanEntry {
    const EMPTY: Self = Self {
        first_va_page: u64::MAX,
        remap_gen: 0,
        first_page_host_addr: 0,
        num_pages: 0,
    };
}

/// Direct-mapped persistent DRAM backing page for one graphics `(stage, cbuf_slot)`,
/// validated across commits via `BufferManager::graphics_uniform_slot_generation`
/// AND page-keyed `(cpu_va_page, cpu_remap_gen)` so +256B dynamic ring-buffer
/// CB advances within the same 4 KiB page resolve in O(1) without calling
/// `translate_to_backing_pa`.
#[derive(Clone, Copy)]
struct PersistentCbufPage {
    slot_gen: u64,
    cbuf_min_off: u64,
    max_delta: u32,
    /// Non-zero host pointer address (`*const u8 as usize`) into the linear DRAM
    /// backing view corresponding to `cbuf_min_off`, or `0` when empty.
    host_addr: usize,
    /// 4 KiB-aligned CPU VA page (`cpu_va & !(CBUF_PAGE_SIZE - 1)`), or
    /// `u64::MAX` when no page-aligned backing mapping is cached.
    cpu_va_page: u64,
    /// Base host pointer address of the full 4 KiB backing page for `cpu_va_page`,
    /// or `0` when uncached.
    page_host_addr: usize,
}

impl PersistentCbufPage {
    const EMPTY: Self = Self {
        slot_gen: 0,
        cbuf_min_off: 0,
        max_delta: 0,
        host_addr: 0,
        cpu_va_page: u64::MAX,
        page_host_addr: 0,
    };
}

/// Persistent 2-way per-`(stage, cbuf_slot)` + 64-entry page-keyed
/// `CbufBackingTlb` stored on [`StateUpdater`] so repeated
/// `commit_texture_bindings` calls, alternating 2-page CB reads, verified
/// contiguous multi-page windows, and +256B dynamic CB ring advances within
/// the same 4 KiB page skip `translate_to_backing_pa` whenever
/// `(mm_id, cpu_remap_gen)` did not change.
/// 1-entry per-`(stage, slot)` direct GPU-VA -> linear-DRAM arena MRU so
/// bump-pointer CB0 advances compute `host_ptr = host_base + (gpu_va - va_base)`
/// in O(1) without `MultiRange` or `linear_spans` scans.
#[derive(Clone, Copy)]
struct DirectCbufArena {
    va_base: u64,
    va_end: u64,
    host_base: usize,
    remap_gen: u64,
}

impl DirectCbufArena {
    const EMPTY: Self = Self {
        va_base: 0,
        va_end: 0,
        host_base: 0,
        remap_gen: u64::MAX,
    };
}

/// Associativity (ways per `(stage, cbuf_slot)`) of
/// [`PersistentCbufPageCache::direct_arenas`].
const DIRECT_CBUF_ARENA_WAYS: usize = 2;

struct PersistentCbufPageCache {
    cached_remap_gen: u64,
    cached_mm_id: u64,
    slots: Box<[PersistentCbufPage; PERSISTENT_CBUF_PAGE_SLOTS * PERSISTENT_CBUF_PAGE_WAYS]>,
    tlb: Box<[CbufBackingTlbEntry; CBUF_BACKING_TLB_LEN]>,
    multi_page_spans: Box<[MultiPageSpanEntry; CBUF_MULTI_PAGE_SPAN_LEN]>,
    linear_spans: [LinearCbufSpan; CBUF_LINEAR_SPAN_WAYS],
    direct_arenas: Box<[DirectCbufArena; PERSISTENT_CBUF_PAGE_SLOTS * DIRECT_CBUF_ARENA_WAYS]>,
}

impl PersistentCbufPageCache {
    fn new() -> Self {
        Self {
            cached_remap_gen: 0,
            cached_mm_id: u64::MAX,
            slots: boxed_array_with(|| PersistentCbufPage::EMPTY),
            tlb: Box::new([CbufBackingTlbEntry::EMPTY; CBUF_BACKING_TLB_LEN]),
            multi_page_spans: Box::new([MultiPageSpanEntry::EMPTY; CBUF_MULTI_PAGE_SPAN_LEN]),
            linear_spans: [LinearCbufSpan::EMPTY; CBUF_LINEAR_SPAN_WAYS],
            direct_arenas: boxed_array_with(|| DirectCbufArena::EMPTY),
        }
    }

    #[inline]
    fn clear(&mut self) {
        if self.cached_remap_gen != 0 {
            self.slots.fill(PersistentCbufPage::EMPTY);
            self.tlb.fill(CbufBackingTlbEntry::EMPTY);
            self.multi_page_spans.fill(MultiPageSpanEntry::EMPTY);
            self.linear_spans.fill(LinearCbufSpan::EMPTY);
            self.direct_arenas.fill(DirectCbufArena::EMPTY);
            self.cached_remap_gen = 0;
            self.cached_mm_id = u64::MAX;
        }
    }

    /// Validates `(mm_id, cpu_remap_gen)`, clearing cached pages, TLB entries,
    /// multi-page VA spans, coalesced linear ring spans, and direct arenas if
    /// either changed.
    #[inline]
    fn sync_remap(&mut self, mm_id: u64, cpu_remap_gen: u64) {
        if cpu_remap_gen == 0 {
            self.clear();
        } else if self.cached_remap_gen != cpu_remap_gen || self.cached_mm_id != mm_id {
            if self.cached_remap_gen != 0 {
                self.slots.fill(PersistentCbufPage::EMPTY);
                self.tlb.fill(CbufBackingTlbEntry::EMPTY);
                self.multi_page_spans.fill(MultiPageSpanEntry::EMPTY);
                self.linear_spans.fill(LinearCbufSpan::EMPTY);
                self.direct_arenas.fill(DirectCbufArena::EMPTY);
            }
            self.cached_remap_gen = cpu_remap_gen;
            self.cached_mm_id = mm_id;
        }
    }
}

/// Split graphics constant-buffer slot and Ampere root-table 4-byte word masks
/// for a compiled graphics shader program.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GraphicsTexCbMasks {
    /// Union of all texture (single + array) and image CB slots, used to
    /// resolve pending deferred graphics UBOs before committing bindings.
    all_cb_slots: [u32; SHADER_STAGES],
    /// Single-texture (`array_length <= 1 && !is_sampler_only`) CB slots only.
    single_tex_cb_slots: [u32; SHADER_STAGES],
    /// Single-texture Ampere root-table 4-byte word masks only.
    single_tex_rt_words: [RtWordMask; SHADER_STAGES],
    /// Storage-image CB slots only.
    img_cb_slots: [u32; SHADER_STAGES],
    /// Storage-image Ampere root-table 4-byte word masks only.
    img_rt_words: [RtWordMask; SHADER_STAGES],
    /// Whether any binding (single texture, bindless array, or image) reads
    /// from the Ampere hardware root table.
    any_uses_root_table: bool,
}

impl GraphicsTexCbMasks {
    const CONSERVATIVE: Self = Self {
        all_cb_slots: [u32::MAX; SHADER_STAGES],
        single_tex_cb_slots: [u32::MAX; SHADER_STAGES],
        single_tex_rt_words: [RT_WORDS_ALL; SHADER_STAGES],
        img_cb_slots: [u32::MAX; SHADER_STAGES],
        img_rt_words: [RT_WORDS_ALL; SHADER_STAGES],
        any_uses_root_table: true,
    };
}

/// Reads a little-endian `i32` from a validated pointer into live guest DRAM.
///
/// # Safety
///
/// `ptr..ptr.add(4)` must lie inside a committed, unprotected linear DRAM
/// backing page valid for the duration of the call.
#[inline]
unsafe fn read_le_i32_from_host_ptr(ptr: *const u8) -> i32 {
    if (ptr as usize) & 3 == 0 {
        // SAFETY: `ptr` is 4-byte aligned and valid for a 4-byte read. A
        // relaxed atomic load compiles to a single 1-cycle load instruction
        // while staying data-race-free against concurrent guest CPU writes.
        #[allow(clippy::cast_ptr_alignment)]
        let atom = unsafe { &*ptr.cast::<std::sync::atomic::AtomicU32>() };
        u32::from_le(atom.load(std::sync::atomic::Ordering::Relaxed)) as i32
    } else {
        let mut bytes = [0u8; 4];
        for (i, dst) in bytes.iter_mut().enumerate() {
            // SAFETY: `ptr.add(i)` is within the validated 4-byte span.
            let atom = unsafe { &*ptr.add(i).cast::<std::sync::atomic::AtomicU8>() };
            *dst = atom.load(std::sync::atomic::Ordering::Relaxed);
        }
        i32::from_le_bytes(bytes)
    }
}

/// Reads a 32-bit word out of the Ampere hardware root table.
#[inline]
fn read_root_table_word(
    root_table: Option<&[u8; crate::constants::AMPERE_ROOT_TABLE_BYTES]>,
    word_offset: i32,
) -> i32 {
    let Some(rt) = root_table else {
        return 0;
    };
    let Ok(word_idx) = usize::try_from(word_offset) else {
        return 0;
    };
    let byte_off = word_idx.saturating_mul(4);
    if byte_off + 4 > rt.len() {
        return 0;
    }
    i32::from_le_bytes([
        rt[byte_off],
        rt[byte_off + 1],
        rt[byte_off + 2],
        rt[byte_off + 3],
    ])
}

/// Zero-allocation constant-buffer reader for graphics texture/image binding
/// commits, caching direct host pointers into the unprotected linear DRAM
/// backing view so repeated word reads within a stage's constant buffer turn
/// into 1-cycle L1 loads with zero virtual dispatch.
struct GraphicsCbufReader<'a> {
    buffer_manager: &'a BufferManager,
    memory_manager: &'a MemoryManager,
    root_table: Option<&'a [u8; crate::constants::AMPERE_ROOT_TABLE_BYTES]>,
    /// Generation of `root_table`.
    root_table_gen: u64,
    /// Stages of the bound program, for handles that they compute.
    shaders: &'a [Option<CachedShaderStage>],
    /// Union per-stage bitmasks of all graphics CB slots referenced by texture
    /// (single + array) and image handles (used for whole-program fallback stamp).
    all_cb_slot_masks: [u32; SHADER_STAGES],
    /// Per-stage bitmasks of graphics CB slots referenced by single-texture
    /// handles (`u32::MAX` falls back to global `graphics_uniform_buffer_generation`).
    cb_slot_masks: [u32; SHADER_STAGES],
    /// Pre-folded per-stage Ampere root-table 4-byte word generation stamps
    /// for single-texture handles (`0` when the stage does not read the root table).
    stage_rt_stamps: [u64; SHADER_STAGES],
    /// Per-stage bitmasks of graphics CB slots referenced by storage-image handles.
    image_cb_slot_masks: [u32; SHADER_STAGES],
    /// Pre-folded per-stage Ampere root-table 4-byte word generation stamps
    /// for storage-image handles.
    image_rt_stamps: [u64; SHADER_STAGES],
    /// Optional persistent per-`(stage, cbuf_slot)` host-page cache from
    /// [`StateUpdater::cbuf_page_cache`], validated via per-slot UBO generation
    /// and page-keyed `(cpu_va_page, cpu_remap_gen)` across commits.
    persistent_pages: Option<&'a [std::cell::Cell<PersistentCbufPage>]>,
    /// Optional 64-entry page-keyed `(cpu_va_page -> page_host_addr)` TLB from
    /// [`StateUpdater::cbuf_page_cache`], valid for the current `cpu_remap_gen`.
    backing_tlb: Option<&'a [std::cell::Cell<CbufBackingTlbEntry>]>,
    /// Optional 32-entry verified multi-page contiguous VA span cache from
    /// [`StateUpdater::cbuf_page_cache`], keyed by `(first_va_page, num_pages,
    /// cached_remap_gen)`.
    multi_page_spans: Option<&'a [std::cell::Cell<MultiPageSpanEntry>]>,
    /// Optional 8-entry `slot_gen`-independent contiguous linear-DRAM span cache
    /// from [`StateUpdater::cbuf_page_cache`] for dynamic ring-buffer CBs.
    linear_spans: Option<&'a [std::cell::Cell<LinearCbufSpan>]>,
    /// Optional 2-way per-`(stage, slot)` direct GPU-VA -> linear-DRAM arena
    /// MRU from [`StateUpdater::cbuf_page_cache`] for bump-pointer CB0 advances.
    direct_arenas: Option<&'a [std::cell::Cell<DirectCbufArena>]>,
    /// Hoisted `MemoryManager::remap_generation()` (`u64::MAX` when unset,
    /// populated lazily on first direct-arena access).
    gpu_remap_gen: std::cell::Cell<u64>,
    /// Validated `cpu_remap_gen` from [`PersistentCbufPageCache`] (`0` when unavailable).
    cached_remap_gen: u64,
    /// 4-entry host-page cache (handles multi-CB-slot and multi-page handle
    /// reads while keeping slot 0 a single compare for 1-CB games and staying
    /// compact at 96 bytes).
    cached_pages: [std::cell::Cell<CachedCbufPage>; 4],
    /// Number of valid entries currently populated in `cached_pages` (`0..=4`).
    filled: std::cell::Cell<u8>,
    /// Round-robin eviction cursor (`0..4`) once `filled == 4`.
    next_evict: std::cell::Cell<u8>,
    /// Lazy query state for `memory_manager.physical().backing_host_info()`.
    backing_state: std::cell::Cell<u8>,
    /// Cached linear DRAM backing `(base_ptr, size)` when `backing_state == AVAILABLE`.
    backing_base: std::cell::Cell<usize>,
    backing_size: std::cell::Cell<usize>,
    /// 1-entry cached `(tag, sub_addr, sub_size)` for single-range dynamic-CB
    /// stale-`slot_gen` reads within this commit (`tag == u16::MAX` when empty).
    last_slot_bounds: std::cell::Cell<(u16, u64, u64)>,
}

/// Returns the 512-bit mask of 4-byte Ampere root-table words covered by a
/// handle (or indirect handle array of length `array_length`) starting at
/// 32-bit word offset `word_offset`, or `RT_WORDS_ALL` if out of range.
#[inline]
fn root_table_word_mask(word_offset: i32, array_length: i32) -> RtWordMask {
    let Ok(start_word) = usize::try_from(word_offset) else {
        return RT_WORDS_ALL;
    };
    let word_count = if array_length <= 1 {
        1usize
    } else {
        let words_per_handle = crate::constants::TEXTURE_HANDLE_SIZE_IN_BYTES / 4;
        usize::try_from(array_length)
            .ok()
            .and_then(|n| n.checked_mul(words_per_handle))
            .unwrap_or(usize::MAX)
    };
    rt_word_range(start_word, word_count)
}

/// Accumulates the graphics CB slot mask and Ampere root-table 4-byte word mask
/// referenced by a single binding descriptor. Returns `false` if overflow forced
/// conservative fallback.
fn accumulate_binding_cb_masks(
    info: &crate::image::TextureBindingInfo,
    stage_shader: Option<&CachedShaderStage>,
    texture_buffer_index: i32,
    mask: &mut u32,
    rt_words: &mut RtWordMask,
) -> bool {
    let (tex_off, samp_off, handle_type) = texture_handle::unpack_offsets(info.handle);
    match handle_type {
        TextureHandleType::Direct => true,
        TextureHandleType::Computed => {
            let Some(expr) = stage_shader
                .and_then(|s| s.info.as_ref())
                .and_then(|si| si.handle_expr(tex_off))
            else {
                *mask = u32::MAX;
                *rt_words = RT_WORDS_ALL;
                return false;
            };
            for slot in expr.cbuf_slots() {
                if i32::from(slot) == crate::constants::AMPERE_ROOT_TABLE_SLOT {
                    *rt_words = RT_WORDS_ALL;
                    continue;
                }
                if usize::from(slot) < TOTAL_GP_UNIFORM_BUFFERS {
                    *mask |= 1u32 << slot;
                } else {
                    *mask = u32::MAX;
                    *rt_words = RT_WORDS_ALL;
                    return false;
                }
            }
            true
        }
        TextureHandleType::CombinedSampler | TextureHandleType::SeparateConstantSamplerHandle => {
            let (tex_slot, _) = texture_handle::unpack_slots(info.cbuf_slot, texture_buffer_index);
            if tex_slot == crate::constants::AMPERE_ROOT_TABLE_SLOT {
                *rt_words = rt_word_or(*rt_words, root_table_word_mask(tex_off, info.array_length));
                return true;
            }
            if let Ok(slot) = usize::try_from(tex_slot) {
                if slot < TOTAL_GP_UNIFORM_BUFFERS {
                    *mask |= 1u32 << slot;
                } else {
                    *mask = u32::MAX;
                    *rt_words = RT_WORDS_ALL;
                    return false;
                }
            }
            true
        }
        TextureHandleType::SeparateSamplerHandle | TextureHandleType::SeparateSamplerId => {
            let (tex_slot, samp_slot) =
                texture_handle::unpack_slots(info.cbuf_slot, texture_buffer_index);
            for (raw_slot, word_off) in [(tex_slot, tex_off), (samp_slot, samp_off)] {
                if raw_slot == crate::constants::AMPERE_ROOT_TABLE_SLOT {
                    *rt_words =
                        rt_word_or(*rt_words, root_table_word_mask(word_off, info.array_length));
                    continue;
                }
                if let Ok(slot) = usize::try_from(raw_slot) {
                    if slot < TOTAL_GP_UNIFORM_BUFFERS {
                        *mask |= 1u32 << slot;
                    } else {
                        *mask = u32::MAX;
                        *rt_words = RT_WORDS_ALL;
                        return false;
                    }
                }
            }
            true
        }
    }
}

/// Collects split per-stage graphics CB slot masks and Ampere root-table 4-byte
/// word masks for `program` at `texture_buffer_index`, isolating single-slot
/// textures (`array_length <= 1 && !is_sampler_only`) from bindless arrays and
/// storage images while keeping their union for pending UBO resolution.
fn compute_graphics_tex_cb_slot_masks(
    program: &CachedShaderProgram,
    texture_buffer_index: i32,
) -> GraphicsTexCbMasks {
    let mut all_cb_slots = [0u32; SHADER_STAGES];
    let mut single_tex_cb_slots = [0u32; SHADER_STAGES];
    let mut single_tex_rt_words = [RT_WORDS_NONE; SHADER_STAGES];
    let mut img_cb_slots = [0u32; SHADER_STAGES];
    let mut img_rt_words = [RT_WORDS_NONE; SHADER_STAGES];
    let mut any_uses_root_table = false;

    for stage in 0..SHADER_STAGES {
        let stage_shader = program.shaders.get(stage + 1).and_then(Option::as_ref);
        let mut single_mask = 0u32;
        let mut single_rt = RT_WORDS_NONE;
        let mut arr_mask = 0u32;
        let mut arr_rt = RT_WORDS_NONE;
        let mut single_ok = true;
        let mut arr_ok = true;
        if let Some(tex_bindings) = program.bindings.texture_bindings.get(stage) {
            for info in tex_bindings {
                if info.array_length > 1 {
                    if arr_ok {
                        arr_ok = accumulate_binding_cb_masks(
                            info,
                            stage_shader,
                            texture_buffer_index,
                            &mut arr_mask,
                            &mut arr_rt,
                        );
                    }
                } else if !info.is_sampler_only && single_ok {
                    single_ok = accumulate_binding_cb_masks(
                        info,
                        stage_shader,
                        texture_buffer_index,
                        &mut single_mask,
                        &mut single_rt,
                    );
                }
            }
        }
        let mut img_mask = 0u32;
        let mut img_rt = RT_WORDS_NONE;
        if let Some(img_bindings) = program.bindings.image_bindings.get(stage) {
            for info in img_bindings {
                if !accumulate_binding_cb_masks(
                    info,
                    stage_shader,
                    texture_buffer_index,
                    &mut img_mask,
                    &mut img_rt,
                ) {
                    break;
                }
            }
        }
        single_tex_cb_slots[stage] = single_mask;
        single_tex_rt_words[stage] = single_rt;
        img_cb_slots[stage] = img_mask;
        img_rt_words[stage] = img_rt;
        all_cb_slots[stage] = single_mask | arr_mask | img_mask;
        if !rt_word_is_zero(rt_word_or(rt_word_or(single_rt, arr_rt), img_rt)) {
            any_uses_root_table = true;
        }
    }

    GraphicsTexCbMasks {
        all_cb_slots,
        single_tex_cb_slots,
        single_tex_rt_words,
        img_cb_slots,
        img_rt_words,
        any_uses_root_table,
    }
}

impl<'a> GraphicsCbufReader<'a> {
    #[inline]
    const fn new(
        buffer_manager: &'a BufferManager,
        memory_manager: &'a MemoryManager,
        root_table: Option<&'a [u8; crate::constants::AMPERE_ROOT_TABLE_BYTES]>,
        root_table_gen: u64,
        shaders: &'a [Option<CachedShaderStage>],
        cb_slot_masks: [u32; SHADER_STAGES],
    ) -> Self {
        let default_rt_stamps = [root_table_gen; SHADER_STAGES];
        Self {
            buffer_manager,
            memory_manager,
            root_table,
            root_table_gen,
            shaders,
            all_cb_slot_masks: cb_slot_masks,
            cb_slot_masks,
            stage_rt_stamps: default_rt_stamps,
            image_cb_slot_masks: cb_slot_masks,
            image_rt_stamps: default_rt_stamps,
            persistent_pages: None,
            backing_tlb: None,
            multi_page_spans: None,
            linear_spans: None,
            direct_arenas: None,
            gpu_remap_gen: std::cell::Cell::new(u64::MAX),
            cached_remap_gen: 0,
            cached_pages: [const { std::cell::Cell::new(CachedCbufPage::EMPTY) }; 4],
            filled: std::cell::Cell::new(0),
            next_evict: std::cell::Cell::new(0),
            backing_state: std::cell::Cell::new(BACKING_STATE_UNQUERIED),
            backing_base: std::cell::Cell::new(0),
            backing_size: std::cell::Cell::new(0),
            last_slot_bounds: std::cell::Cell::new((u16::MAX, 0, 0)),
        }
    }

    #[inline]
    const fn with_precomputed_rt_stamps(
        mut self,
        stage_rt_stamps: [u64; SHADER_STAGES],
        image_cb_slot_masks: [u32; SHADER_STAGES],
        image_rt_stamps: [u64; SHADER_STAGES],
    ) -> Self {
        self.stage_rt_stamps = stage_rt_stamps;
        self.image_cb_slot_masks = image_cb_slot_masks;
        self.image_rt_stamps = image_rt_stamps;
        self
    }

    #[cfg(test)]
    #[inline]
    const fn with_root_table_words(
        mut self,
        root_table_word_masks: [RtWordMask; SHADER_STAGES],
        root_table_word_gens: Option<
            &[u32; crate::memory::support_buffer_updater::ROOT_TABLE_GEN_WORDS],
        >,
    ) -> Self {
        let mut stamps = [0u64; SHADER_STAGES];
        let mut s = 0usize;
        while s < SHADER_STAGES {
            stamps[s] = fold_rt_word_stamp(
                root_table_word_masks[s],
                self.root_table_gen,
                root_table_word_gens,
            );
            s += 1;
        }
        self.stage_rt_stamps = stamps;
        self.image_rt_stamps = stamps;
        self
    }

    #[cfg(test)]
    #[inline]
    const fn with_image_masks(
        mut self,
        image_cb_slot_masks: [u32; SHADER_STAGES],
        image_root_table_word_masks: [RtWordMask; SHADER_STAGES],
        root_table_word_gens: Option<
            &[u32; crate::memory::support_buffer_updater::ROOT_TABLE_GEN_WORDS],
        >,
    ) -> Self {
        self.image_cb_slot_masks = image_cb_slot_masks;
        let mut stamps = [0u64; SHADER_STAGES];
        let mut s = 0usize;
        while s < SHADER_STAGES {
            stamps[s] = fold_rt_word_stamp(
                image_root_table_word_masks[s],
                self.root_table_gen,
                root_table_word_gens,
            );
            s += 1;
        }
        self.image_rt_stamps = stamps;
        self
    }

    #[inline]
    const fn with_all_cb_slot_masks(mut self, all_cb_slot_masks: [u32; SHADER_STAGES]) -> Self {
        self.all_cb_slot_masks = all_cb_slot_masks;
        self
    }

    #[inline]
    const fn with_gpu_remap_gen(mut self, gpu_remap_gen: u64) -> Self {
        self.gpu_remap_gen = std::cell::Cell::new(gpu_remap_gen);
        self
    }

    #[inline]
    fn gpu_remap_gen(&self) -> u64 {
        let g = self.gpu_remap_gen.get();
        if g != u64::MAX {
            return g;
        }
        let live = self.memory_manager.remap_generation();
        self.gpu_remap_gen.set(live);
        live
    }

    #[inline]
    const fn with_cached_backing(mut self, base: usize, size: usize) -> Self {
        self.backing_base = std::cell::Cell::new(base);
        self.backing_size = std::cell::Cell::new(size);
        self.backing_state = std::cell::Cell::new(BACKING_STATE_AVAILABLE);
        self
    }

    #[inline]
    fn with_persistent_page_cache(mut self, cache: &'a mut PersistentCbufPageCache) -> Self {
        self.persistent_pages =
            Some(std::cell::Cell::from_mut(&mut cache.slots[..]).as_slice_of_cells());
        self.backing_tlb = Some(std::cell::Cell::from_mut(&mut cache.tlb[..]).as_slice_of_cells());
        self.multi_page_spans =
            Some(std::cell::Cell::from_mut(&mut cache.multi_page_spans[..]).as_slice_of_cells());
        self.linear_spans =
            Some(std::cell::Cell::from_mut(&mut cache.linear_spans[..]).as_slice_of_cells());
        self.direct_arenas =
            Some(std::cell::Cell::from_mut(&mut cache.direct_arenas[..]).as_slice_of_cells());
        self.cached_remap_gen = cache.cached_remap_gen;
        self
    }

    #[inline]
    fn backing_host(&self) -> Option<(usize, usize)> {
        match self.backing_state.get() {
            BACKING_STATE_AVAILABLE => Some((self.backing_base.get(), self.backing_size.get())),
            BACKING_STATE_UNAVAILABLE => None,
            _ => self.init_backing_host(),
        }
    }

    #[cold]
    #[inline(never)]
    fn init_backing_host(&self) -> Option<(usize, usize)> {
        if let Some((base, size)) = self
            .memory_manager
            .physical()
            .backing_host_info()
            .filter(|&(base, size)| base != 0 && size >= CBUF_PAGE_SIZE as usize)
        {
            self.backing_base.set(base);
            self.backing_size.set(size);
            self.backing_state.set(BACKING_STATE_AVAILABLE);
            Some((base, size))
        } else {
            self.backing_state.set(BACKING_STATE_UNAVAILABLE);
            None
        }
    }

    #[inline]
    fn lookup_page_tlb(&self, cpu_va_page: u64) -> usize {
        let Some(tlb) = self.backing_tlb else {
            return 0;
        };
        let entry = tlb[cbuf_backing_tlb_slot(cpu_va_page)].get();
        if entry.cpu_va_page == cpu_va_page {
            entry.page_host_addr
        } else {
            0
        }
    }

    #[inline]
    fn persistent_page_window(
        &self,
        p: PersistentCbufPage,
        cur_slot_gen: u64,
        min_off: u64,
        max_off: u64,
        max_word: i32,
        tag: u16,
    ) -> (Option<CbufHostWindow<'_>>, Option<CachedCbufPage>) {
        if p.host_addr != 0
            && p.slot_gen == cur_slot_gen
            && min_off >= p.cbuf_min_off
            && (min_off - p.cbuf_min_off) <= u64::from(p.max_delta)
        {
            if max_off >= p.cbuf_min_off
                && (max_off - p.cbuf_min_off) <= u64::from(p.max_delta)
                && (p.host_addr & 3) == 0
                && (p.cbuf_min_off & 3) == 0
            {
                if let Ok(base_word) = i32::try_from(p.cbuf_min_off >> 2) {
                    let word_count = ((u64::from(p.max_delta) + 4) >> 2) as usize;
                    if (max_word.wrapping_sub(base_word) as usize) < word_count {
                        // SAFETY: `p.host_addr` is 4-byte aligned and covers
                        // `word_count` verified consecutive 32-bit words inside
                        // committed linear DRAM backing valid for `(mm_id,
                        // cpu_remap_gen, cur_slot_gen)` outliving `&self`.
                        #[allow(clippy::cast_ptr_alignment)]
                        let slice = unsafe {
                            std::slice::from_raw_parts(
                                (p.host_addr as *const u8).cast::<std::sync::atomic::AtomicU32>(),
                                word_count,
                            )
                        };
                        return (Some(CbufHostWindow::Dram(slice, base_word)), None);
                    }
                }
            }
            return (
                None,
                Some(CachedCbufPage {
                    tag,
                    max_delta: p.max_delta,
                    cbuf_min_off: p.cbuf_min_off,
                    host_ptr: p.host_addr as *const u8,
                }),
            );
        }
        (None, None)
    }

    #[cfg(test)]
    #[inline]
    fn lookup_linear_span(&self, cpu_va_start: u64, cpu_va_end: u64) -> usize {
        self.lookup_linear_span_entry(cpu_va_start, cpu_va_end)
            .map_or(0, |(addr, _)| addr)
    }

    #[inline]
    fn lookup_linear_span_entry(
        &self,
        cpu_va_start: u64,
        cpu_va_end: u64,
    ) -> Option<(usize, LinearCbufSpan)> {
        if self.cached_remap_gen == 0 {
            return None;
        }
        let spans = self.linear_spans?;
        let s0 = spans[0].get();
        if s0.host_base != 0 && cpu_va_start >= s0.va_start && cpu_va_end <= s0.va_end {
            return Some((
                s0.host_base
                    .wrapping_add((cpu_va_start - s0.va_start) as usize),
                s0,
            ));
        }
        for i in 1..spans.len() {
            let s = spans[i].get();
            if s.host_base == 0 {
                break;
            }
            if cpu_va_start >= s.va_start && cpu_va_end <= s.va_end {
                // Promote hit to MRU way 0.
                let mut prev = s;
                for cell in &spans[..=i] {
                    prev = cell.replace(prev);
                }
                return Some((
                    s.host_base
                        .wrapping_add((cpu_va_start - s.va_start) as usize),
                    s,
                ));
            }
        }
        None
    }

    #[inline]
    fn seed_direct_arena(&self, stage: usize, cbuf_slot: usize, span: LinearCbufSpan) {
        if span.host_base == 0 || span.va_end <= span.va_start {
            return;
        }
        let Some(arenas) = self.direct_arenas else {
            return;
        };
        let arena_base = (stage * TOTAL_GP_UNIFORM_BUFFERS + cbuf_slot) * DIRECT_CBUF_ARENA_WAYS;
        let Some(pair) = arenas.get(arena_base..arena_base + DIRECT_CBUF_ARENA_WAYS) else {
            return;
        };
        let Some((gpu_va, cb_size)) = self
            .buffer_manager
            .graphics_uniform_slot_va_and_size(stage, cbuf_slot)
        else {
            return;
        };
        let Some(req_end) = gpu_va.checked_add(cb_size) else {
            return;
        };
        let gpu_remap_gen = self.gpu_remap_gen();
        let Some((pool_va_base, pool_va_end, pool_pa_base)) = self
            .buffer_manager
            .graphics_uniform_slot_contig_pool(stage, cbuf_slot, gpu_va, req_end, gpu_remap_gen)
        else {
            return;
        };
        let Some(pool_pa_end) = pool_pa_base.checked_add(pool_va_end - pool_va_base) else {
            return;
        };
        let ov_pa_start = pool_pa_base.max(span.va_start);
        let ov_pa_end = pool_pa_end.min(span.va_end);
        if ov_pa_end <= ov_pa_start {
            return;
        }
        let va_base = pool_va_base + (ov_pa_start - pool_pa_base);
        let va_end = pool_va_base + (ov_pa_end - pool_pa_base);
        let host_base = span
            .host_base
            .wrapping_add((ov_pa_start - span.va_start) as usize);
        let new_arena = DirectCbufArena {
            va_base,
            va_end,
            host_base,
            remap_gen: gpu_remap_gen,
        };
        let a0 = pair[0].get();
        if a0.host_base != 0
            && a0.remap_gen == gpu_remap_gen
            && (a0.va_base != new_arena.va_base || a0.va_end != new_arena.va_end)
        {
            pair[1].set(a0);
        }
        pair[0].set(new_arena);
    }

    #[inline]
    fn record_linear_span(&self, va_start: u64, byte_len: u64, host_base: usize) {
        if self.cached_remap_gen == 0 || host_base == 0 || byte_len == 0 {
            return;
        }
        let Some(va_end) = va_start.checked_add(byte_len) else {
            return;
        };
        let Some(spans) = self.linear_spans else {
            return;
        };
        let mut merged_idx: Option<usize> = None;
        let mut merged_span = LinearCbufSpan {
            va_start,
            va_end,
            host_base,
        };
        let mut i = 0usize;
        while i < spans.len() {
            let s = spans[i].get();
            if s.host_base == 0 {
                if merged_idx.is_none() {
                    spans[i].set(merged_span);
                    if i != 0 {
                        let mut prev = merged_span;
                        for c in &spans[..=i] {
                            prev = c.replace(prev);
                        }
                    }
                    return;
                }
                break;
            }
            // Already fully covered?
            if merged_idx.is_none() && va_start >= s.va_start && va_end <= s.va_end {
                return;
            }
            // Adjacent or overlapping with identical `(host_base - va_start)` linear delta?
            let s_len = (s.va_end - s.va_start) as usize;
            let cur_len = (merged_span.va_end - merged_span.va_start) as usize;
            let extends_right = s.va_end == merged_span.va_start
                && s.host_base.wrapping_add(s_len) == merged_span.host_base;
            let extends_left = merged_span.va_end == s.va_start
                && merged_span.host_base.wrapping_add(cur_len) == s.host_base;
            let overlaps_linear = merged_span.va_start <= s.va_end
                && s.va_start <= merged_span.va_end
                && if merged_span.va_start >= s.va_start {
                    s.host_base
                        .wrapping_add((merged_span.va_start - s.va_start) as usize)
                        == merged_span.host_base
                } else {
                    merged_span
                        .host_base
                        .wrapping_add((s.va_start - merged_span.va_start) as usize)
                        == s.host_base
                };
            if extends_right || extends_left || overlaps_linear {
                let new_start = s.va_start.min(merged_span.va_start);
                let new_end = s.va_end.max(merged_span.va_end);
                let new_host = if s.va_start <= merged_span.va_start {
                    s.host_base
                } else {
                    merged_span.host_base
                };
                merged_span = LinearCbufSpan {
                    va_start: new_start,
                    va_end: new_end,
                    host_base: new_host,
                };
                if let Some(first_i) = merged_idx {
                    spans[first_i].set(merged_span);
                    // Compact `spans[i + 1..]` left by 1 so no `host_base == 0`
                    // hole ever prematurely terminates `lookup_linear_span` /
                    // `record_linear_span` ahead of live spans.
                    let mut j = i;
                    while j + 1 < spans.len() {
                        let next = spans[j + 1].get();
                        spans[j].set(next);
                        if next.host_base == 0 {
                            break;
                        }
                        j += 1;
                    }
                    if j + 1 == spans.len() {
                        spans[j].set(LinearCbufSpan::EMPTY);
                    }
                    continue;
                }
                spans[i].set(merged_span);
                merged_idx = Some(i);
            }
            i += 1;
        }
        if let Some(idx) = merged_idx {
            if idx != 0 {
                let mut prev = merged_span;
                for c in &spans[..=idx] {
                    prev = c.replace(prev);
                }
            }
            return;
        }
        // Evict LRU way (last) and insert at MRU way 0.
        let mut prev = merged_span;
        for c in spans {
            prev = c.replace(prev);
        }
    }

    #[inline]
    fn insert_page_tlb(&self, cpu_va_page: u64, page_host_addr: usize) {
        if let Some(tlb) = self.backing_tlb {
            tlb[cbuf_backing_tlb_slot(cpu_va_page)].set(CbufBackingTlbEntry {
                cpu_va_page,
                page_host_addr,
            });
        }
        self.record_linear_span(cpu_va_page, CBUF_PAGE_SIZE, page_host_addr);
    }

    #[inline]
    fn lookup_multi_page_span(&self, first_va_page: u64, num_pages: u8) -> usize {
        let remap_gen = self.cached_remap_gen;
        if remap_gen == 0 {
            return 0;
        }
        let Some(spans) = self.multi_page_spans else {
            return 0;
        };
        let entry = spans[cbuf_multi_page_span_slot(first_va_page)].get();
        if entry.first_va_page == first_va_page
            && entry.remap_gen == remap_gen
            && entry.num_pages >= num_pages
        {
            entry.first_page_host_addr
        } else {
            0
        }
    }

    #[inline]
    fn insert_multi_page_span(
        &self,
        first_va_page: u64,
        num_pages: u8,
        first_page_host_addr: usize,
    ) {
        let remap_gen = self.cached_remap_gen;
        if remap_gen == 0 {
            return;
        }
        if let Some(spans) = self.multi_page_spans {
            let slot = cbuf_multi_page_span_slot(first_va_page);
            let prev = spans[slot].get();
            if prev.first_va_page == first_va_page
                && prev.remap_gen == remap_gen
                && prev.num_pages >= num_pages
            {
                return;
            }
            spans[slot].set(MultiPageSpanEntry {
                first_va_page,
                remap_gen,
                first_page_host_addr,
                num_pages,
            });
        }
        self.record_linear_span(
            first_va_page,
            u64::from(num_pages) * CBUF_PAGE_SIZE,
            first_page_host_addr,
        );
    }

    #[inline]
    fn insert_cached_page(&self, entry: CachedCbufPage) {
        let filled = self.filled.get();
        let evict = if filled < 4 {
            self.filled.set(filled + 1);
            usize::from(filled)
        } else {
            let cur = self.next_evict.get() & 3;
            self.next_evict.set((cur + 1) & 3);
            usize::from(cur)
        };
        self.cached_pages[evict].set(entry);
    }

    /// Stores `entry` into way 0 of the 2-way `persistent_pages` set for
    /// `(stage, cbuf_slot)`, demoting the prior way 0 into way 1 unless way 0
    /// is empty or already starts at the same `(slot_gen, cbuf_min_off)`.
    #[inline]
    fn store_persistent_page(&self, stage: usize, cbuf_slot: usize, entry: PersistentCbufPage) {
        if let Some(persistent) = self.persistent_pages {
            let p_base = (stage * TOTAL_GP_UNIFORM_BUFFERS + cbuf_slot) * PERSISTENT_CBUF_PAGE_WAYS;
            if let Some(cells) = persistent.get(p_base..p_base + PERSISTENT_CBUF_PAGE_WAYS) {
                Self::store_persistent_cells(cells, cells[0].get(), entry);
            }
        }
    }

    #[inline]
    fn store_persistent_cells(
        cells: &[std::cell::Cell<PersistentCbufPage>],
        p0: PersistentCbufPage,
        entry: PersistentCbufPage,
    ) {
        let replace_way0 = p0.host_addr == 0
            || (p0.slot_gen == entry.slot_gen && p0.cbuf_min_off == entry.cbuf_min_off);
        if !replace_way0 {
            cells[1].set(p0);
        }
        cells[0].set(entry);
    }

    /// Fused 2-way `persistent_pages` + `CbufBackingTlb` lookup combining exact
    /// way-0/way-1 checks, optional local `cached_pages` check, and single-fetch
    /// `get_uniform_buffer_bounds` dynamic-CB / TLB resolution.
    ///
    /// When `CACHE_LOCAL` is `false` (used by `single_cb_host_window` /
    /// `single_cb_host_window_at`, which consume the returned backing slice
    /// directly), avoids mutating `cached_pages`.
    #[inline]
    fn lookup_page_fast<const CACHE_LOCAL: bool>(
        &self,
        stage: usize,
        cbuf_slot: usize,
        tag: u16,
        byte_off: u64,
    ) -> Option<CachedCbufPage> {
        let p_base = (stage * TOTAL_GP_UNIFORM_BUFFERS + cbuf_slot) * PERSISTENT_CBUF_PAGE_WAYS;
        let p_cells = self
            .persistent_pages
            .and_then(|persistent| persistent.get(p_base..p_base + PERSISTENT_CBUF_PAGE_WAYS));
        if let Some(cells) = p_cells {
            let p0 = cells[0].get();
            let cur_slot_gen = self
                .buffer_manager
                .graphics_uniform_slot_generation(stage, cbuf_slot);
            if p0.host_addr != 0
                && p0.slot_gen == cur_slot_gen
                && byte_off >= p0.cbuf_min_off
                && (byte_off - p0.cbuf_min_off) <= u64::from(p0.max_delta)
            {
                return Some(CachedCbufPage {
                    tag,
                    max_delta: p0.max_delta,
                    cbuf_min_off: p0.cbuf_min_off,
                    host_ptr: p0.host_addr as *const u8,
                });
            }
            let p1 = cells[1].get();
            if p1.host_addr != 0
                && p1.slot_gen == cur_slot_gen
                && byte_off >= p1.cbuf_min_off
                && (byte_off - p1.cbuf_min_off) <= u64::from(p1.max_delta)
            {
                return Some(CachedCbufPage {
                    tag,
                    max_delta: p1.max_delta,
                    cbuf_min_off: p1.cbuf_min_off,
                    host_ptr: p1.host_addr as *const u8,
                });
            }
            // Check the 4-entry `cached_pages` before touching `BufferManager`
            // bounds so alternating word reads across pages stay L1-resident.
            if self.filled.get() != 0 {
                if let Some(page) = self.lookup_cached_page(tag, byte_off) {
                    return Some(page);
                }
            }
            // Fused dynamic-CB / `CbufBackingTlb` resolution in ONE
            // `get_uniform_buffer_bounds` call: checks `p0.cpu_va_page`,
            // `p1.cpu_va_page`, AND `self.lookup_page_tlb(va_page)`.
            let (sub_addr, sub_size) = {
                let cached = self.last_slot_bounds.get();
                if cached.0 == tag {
                    (cached.1, cached.2)
                } else if (self
                    .buffer_manager
                    .get_graphics_uniform_buffer_use_mask(stage)
                    & (1u32 << cbuf_slot))
                    != 0
                {
                    use ryujinx_memory::range::AddressRange as _;
                    let bounds = self
                        .buffer_manager
                        .get_uniform_buffer_bounds(false, stage, cbuf_slot);
                    if bounds.range.count() == 1 {
                        let sub = bounds.range.get_sub_range(0);
                        let addr = sub.address();
                        let sz = sub.size();
                        if addr == crate::memory::memory_manager::PTE_UNMAPPED {
                            (crate::memory::memory_manager::PTE_UNMAPPED, 0)
                        } else {
                            self.last_slot_bounds.set((tag, addr, sz));
                            (addr, sz)
                        }
                    } else {
                        (crate::memory::memory_manager::PTE_UNMAPPED, 0)
                    }
                } else {
                    (crate::memory::memory_manager::PTE_UNMAPPED, 0)
                }
            };
            if sub_addr != crate::memory::memory_manager::PTE_UNMAPPED && byte_off < sub_size {
                let cpu_va = sub_addr.wrapping_add(byte_off);
                let va_page = cpu_va & !(CBUF_PAGE_SIZE - 1);
                let (page_host_addr, from_persistent_way) =
                    if p0.page_host_addr != 0 && p0.cpu_va_page == va_page {
                        (p0.page_host_addr, true)
                    } else if p1.page_host_addr != 0 && p1.cpu_va_page == va_page {
                        (p1.page_host_addr, true)
                    } else {
                        let tlb_addr = self.lookup_page_tlb(va_page);
                        if tlb_addr == 0 {
                            return None;
                        }
                        (tlb_addr, false)
                    };
                let page_off = cpu_va & (CBUF_PAGE_SIZE - 1);
                let back = byte_off.min(page_off);
                let cbuf_min_off = byte_off - back;
                let start_page_off = cpu_va.wrapping_sub(back) & (CBUF_PAGE_SIZE - 1);
                let page_rem = CBUF_PAGE_SIZE - start_page_off;
                let cbuf_max_off = cbuf_min_off.saturating_add(page_rem).min(sub_size);
                let slice_len = cbuf_max_off - cbuf_min_off;
                if (4..=CBUF_PAGE_SIZE).contains(&slice_len)
                    && (byte_off - cbuf_min_off) <= slice_len - 4
                {
                    let max_delta = (slice_len - 4) as u32;
                    let host_addr = page_host_addr.wrapping_add(start_page_off as usize);
                    let entry = CachedCbufPage {
                        tag,
                        max_delta,
                        cbuf_min_off,
                        host_ptr: host_addr as *const u8,
                    };
                    if CACHE_LOCAL {
                        self.insert_cached_page(entry);
                    }
                    if !from_persistent_way {
                        Self::store_persistent_cells(
                            cells,
                            p0,
                            PersistentCbufPage {
                                slot_gen: cur_slot_gen,
                                cbuf_min_off,
                                max_delta,
                                host_addr,
                                cpu_va_page: va_page,
                                page_host_addr,
                            },
                        );
                    }
                    return Some(entry);
                }
            }
            return None;
        }

        if self.filled.get() != 0 {
            return self.lookup_cached_page(tag, byte_off);
        }
        None
    }

    #[inline]
    fn lookup_or_resolve_page<const CACHE_LOCAL: bool>(
        &self,
        stage: usize,
        cbuf_slot: usize,
        tag: u16,
        byte_off: u64,
    ) -> Option<CachedCbufPage> {
        if let Some(page) = self.lookup_page_fast::<CACHE_LOCAL>(stage, cbuf_slot, tag, byte_off) {
            return Some(page);
        }
        if self
            .buffer_manager
            .get_graphics_uniform_buffer_use_mask(stage)
            & (1u32 << cbuf_slot)
            == 0
        {
            return None;
        }
        let (backing_base, backing_size) = self.backing_host()?;
        let bounds = self
            .buffer_manager
            .get_uniform_buffer_bounds(false, stage, cbuf_slot);
        self.resolve_and_cache_page::<CACHE_LOCAL>(
            stage,
            cbuf_slot,
            tag,
            bounds,
            byte_off,
            backing_base,
            backing_size,
        )
    }

    #[inline]
    fn lookup_cached_page(&self, tag: u16, byte_off: u64) -> Option<CachedCbufPage> {
        let filled = usize::from(self.filled.get());
        if filled == 0 {
            return None;
        }
        let c0 = self.cached_pages[0].get();
        if c0.tag == tag
            && byte_off >= c0.cbuf_min_off
            && (byte_off - c0.cbuf_min_off) <= u64::from(c0.max_delta)
        {
            return Some(c0);
        }
        for slot in &self.cached_pages[1..filled] {
            let page = slot.get();
            if page.tag == tag
                && byte_off >= page.cbuf_min_off
                && (byte_off - page.cbuf_min_off) <= u64::from(page.max_delta)
            {
                return Some(page);
            }
        }
        None
    }

    fn resolve_and_cache_page<const CACHE_LOCAL: bool>(
        &self,
        stage: usize,
        cbuf_slot: usize,
        tag: u16,
        bounds: &crate::memory::BufferBounds,
        byte_off: u64,
        backing_base: usize,
        backing_size: usize,
    ) -> Option<CachedCbufPage> {
        use ryujinx_memory::range::AddressRange as _;

        let mut rem = byte_off;
        for i in 0..bounds.range.count() {
            let sub = bounds.range.get_sub_range(i);
            if rem < sub.size() {
                let sub_addr = sub.address();
                if sub_addr == crate::memory::memory_manager::PTE_UNMAPPED {
                    return None;
                }
                let cpu_va = sub_addr.wrapping_add(rem);
                let page_off = cpu_va & (CBUF_PAGE_SIZE - 1);
                let sub_cbuf_start = byte_off - rem;
                let sub_cbuf_end = sub_cbuf_start.saturating_add(sub.size());

                // Intersect the single 4 KiB CPU-VA page containing `cpu_va`
                // with `[sub_cbuf_start, sub_cbuf_end)` so every byte in the
                // cached window is guaranteed contiguous in the backing view.
                let back = rem.min(page_off);
                let cbuf_min_off = byte_off - back;
                let cpu_va_at_min = cpu_va.wrapping_sub(back);
                let start_page_off = cpu_va_at_min & (CBUF_PAGE_SIZE - 1);
                let page_rem = CBUF_PAGE_SIZE - start_page_off;
                let cbuf_max_off = cbuf_min_off.saturating_add(page_rem).min(sub_cbuf_end);

                let slice_len = cbuf_max_off - cbuf_min_off;
                if !(4..=CBUF_PAGE_SIZE).contains(&slice_len)
                    || (byte_off - cbuf_min_off) > slice_len - 4
                {
                    return None;
                }

                let va_page = cpu_va_at_min & !(CBUF_PAGE_SIZE - 1);
                let (host_ptr, cached_va_page, cached_page_host_addr) = {
                    let tlb_addr = self.lookup_page_tlb(va_page);
                    if tlb_addr != 0 {
                        // SAFETY: `tlb_addr` is a validated 4 KiB-aligned backing page
                        // valid for the current `(mm_id, cpu_remap_gen)`, and
                        // `start_page_off + slice_len <= CBUF_PAGE_SIZE`.
                        let ptr = unsafe { (tlb_addr as *const u8).add(start_page_off as usize) };
                        (ptr, va_page, tlb_addr)
                    } else if let Some(page_pa) = self
                        .memory_manager
                        .physical()
                        .translate_to_backing_pa(va_page)
                        .filter(|&pa| {
                            (pa & (CBUF_PAGE_SIZE - 1)) == 0
                                && usize::try_from(pa)
                                    .ok()
                                    .and_then(|p| p.checked_add(CBUF_PAGE_SIZE as usize))
                                    .is_some_and(|end| end <= backing_size)
                        })
                    {
                        let page_pa_usize = page_pa as usize;
                        // SAFETY: `[backing_base + page_pa_usize, +CBUF_PAGE_SIZE)` is
                        // a committed 4 KiB page of the linear DRAM backing view.
                        let page_ptr = unsafe { (backing_base as *const u8).add(page_pa_usize) };
                        let page_host_addr = page_ptr as usize;
                        self.insert_page_tlb(va_page, page_host_addr);
                        // SAFETY: `start_page_off + slice_len <= CBUF_PAGE_SIZE`.
                        let ptr = unsafe { page_ptr.add(start_page_off as usize) };
                        (ptr, va_page, page_host_addr)
                    } else {
                        let backing_pa = self
                            .memory_manager
                            .physical()
                            .translate_to_backing_pa(cpu_va_at_min)?;
                        let backing_page_off = backing_pa & (CBUF_PAGE_SIZE - 1);
                        if backing_page_off + slice_len > CBUF_PAGE_SIZE {
                            return None;
                        }
                        let backing_pa_usize = usize::try_from(backing_pa).ok()?;
                        let slice_len_usize = slice_len as usize;
                        let backing_end = backing_pa_usize.checked_add(slice_len_usize)?;
                        if backing_end > backing_size {
                            return None;
                        }
                        // SAFETY: `[backing_base + backing_pa, +slice_len)` lies inside
                        // a single committed 4 KiB page of the unprotected linear DRAM
                        // view that outlives `&self.memory_manager`.
                        let ptr = unsafe { (backing_base as *const u8).add(backing_pa_usize) };
                        (ptr, u64::MAX, 0usize)
                    }
                };
                let entry = CachedCbufPage {
                    tag,
                    max_delta: (slice_len - 4) as u32,
                    cbuf_min_off,
                    host_ptr,
                };
                if CACHE_LOCAL {
                    self.insert_cached_page(entry);
                }
                self.store_persistent_page(
                    stage,
                    cbuf_slot,
                    PersistentCbufPage {
                        slot_gen: self
                            .buffer_manager
                            .graphics_uniform_slot_generation(stage, cbuf_slot),
                        cbuf_min_off,
                        max_delta: entry.max_delta,
                        host_addr: host_ptr as usize,
                        cpu_va_page: cached_va_page,
                        page_host_addr: cached_page_host_addr,
                    },
                );
                return Some(entry);
            }
            rem -= sub.size();
        }
        None
    }

    #[inline(never)]
    fn read_word_slow(&self, stage: usize, cbuf_slot: usize, tag: u16, byte_off: u64) -> i32 {
        if self
            .buffer_manager
            .get_graphics_uniform_buffer_use_mask(stage)
            & (1u32 << cbuf_slot)
            == 0
        {
            return 0;
        }
        let bounds = self
            .buffer_manager
            .get_uniform_buffer_bounds(false, stage, cbuf_slot);
        if let Some((backing_base, backing_size)) = self.backing_host() {
            if let Some(entry) = self.resolve_and_cache_page::<true>(
                stage,
                cbuf_slot,
                tag,
                bounds,
                byte_off,
                backing_base,
                backing_size,
            ) {
                let delta = (byte_off - entry.cbuf_min_off) as usize;
                // SAFETY: `resolve_and_cache_page` validated `delta <= max_delta`
                // within the committed 4 KiB DRAM backing page.
                return unsafe { read_le_i32_from_host_ptr(entry.host_ptr.add(delta)) };
            }
        }
        read_packed_texture_id_from_bounds(self.memory_manager, bounds, byte_off)
    }

    fn stage_stamp_for_masks(
        &self,
        stage_index: usize,
        cb_masks: &[u32; SHADER_STAGES],
        rt_stamps: &[u64; SHADER_STAGES],
    ) -> Option<(u64, u64)> {
        let Some(stage) = stage_index.checked_sub(1) else {
            return crate::image::texture_bindings_manager::CbufWordReader::bindings_stamp(self);
        };
        if stage >= SHADER_STAGES {
            return crate::image::texture_bindings_manager::CbufWordReader::bindings_stamp(self);
        }
        let mask = cb_masks[stage];
        let ubo_stamp = if mask == u32::MAX {
            self.buffer_manager.graphics_uniform_buffer_generation()
        } else {
            self.buffer_manager
                .graphics_ubo_stage_slots_signature(stage, mask)
        };
        Some((ubo_stamp, rt_stamps[stage]))
    }

    fn collect_ubos_for_masks(
        &self,
        stage_index: usize,
        cb_masks: &[u32; SHADER_STAGES],
        buffer_cache: &crate::memory::BufferCache,
        out_bufs: &mut Vec<(std::sync::Weak<crate::memory::buffer::Buffer>, u64)>,
    ) -> Option<u64> {
        use ryujinx_memory::range::AddressRange as _;

        out_bufs.clear();
        let stage = stage_index.checked_sub(1)?;
        if stage >= SHADER_STAGES {
            return None;
        }
        let mut mask = cb_masks[stage];
        if mask == u32::MAX {
            return None;
        }
        if mask == 0 {
            return Some(0);
        }
        let use_mask = self
            .buffer_manager
            .get_graphics_uniform_buffer_use_mask(stage);
        let mut bloom = 0u64;
        while mask != 0 {
            let slot = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if slot >= TOTAL_GP_UNIFORM_BUFFERS {
                return None;
            }
            if (use_mask & (1u32 << slot)) == 0 {
                continue;
            }
            let bounds = self
                .buffer_manager
                .get_uniform_buffer_bounds(false, stage, slot);
            for i in 0..bounds.range.count() {
                let sub = bounds.range.get_sub_range(i);
                let sub_addr = sub.address();
                if sub_addr == crate::memory::memory_manager::PTE_UNMAPPED || sub.size() == 0 {
                    continue;
                }
                let buf = buffer_cache.find_buffer_arc(sub_addr, sub.size())?;
                if buf.address() > sub_addr || buf.end_address() < sub.end_address() {
                    return None;
                }
                buf.mark_bound_kind(crate::memory::buffer::BOUND_KIND_UBO);
                let uid = buf.uid();
                bloom |= 1u64 << (uid & 63);
                let ptr = Arc::as_ptr(&buf);
                if !out_bufs.iter().any(|(w, _)| std::ptr::eq(w.as_ptr(), ptr)) {
                    out_bufs.push((Arc::downgrade(&buf), buf.force_dirty_gen()));
                }
            }
        }
        Some(bloom)
    }

    /// Resolves a multi-page contiguous linear-DRAM [`CbufHostWindow`] covering
    /// `[min_word, max_word]` when `[min_off, max_off + 4)` crosses a 4 KiB
    /// page boundary and all backing physical pages are contiguous in linear
    /// DRAM (`pa[i] == pa[0] + i * PAGE_SIZE`).
    fn single_cb_multi_page_host_window(
        &self,
        stage: usize,
        cbuf_slot: usize,
        min_word: i32,
        max_word: i32,
        min_off: u64,
        max_off: u64,
    ) -> Option<CbufHostWindow<'_>> {
        use ryujinx_memory::range::AddressRange as _;

        // Hardware constant buffers are at most 64 KiB (16 x 4 KiB pages).
        const MAX_MULTI_PAGE_WINDOW_PAGES: u64 = 16;

        let max_end = max_off.checked_add(4)?;
        let span_bytes = max_end.checked_sub(min_off)?;
        if span_bytes == 0 || span_bytes > MAX_MULTI_PAGE_WINDOW_PAGES * CBUF_PAGE_SIZE {
            return None;
        }
        let cur_slot_gen = self
            .buffer_manager
            .graphics_uniform_slot_generation(stage, cbuf_slot);
        let mut persistent_ways = [PersistentCbufPage::EMPTY; PERSISTENT_CBUF_PAGE_WAYS];
        if let Some(persistent) = self.persistent_pages {
            let p_base = (stage * TOTAL_GP_UNIFORM_BUFFERS + cbuf_slot) * PERSISTENT_CBUF_PAGE_WAYS;
            if let Some(cells) = persistent.get(p_base..p_base + PERSISTENT_CBUF_PAGE_WAYS) {
                for (slot_p, cell) in persistent_ways.iter_mut().zip(cells.iter()) {
                    let p = cell.get();
                    *slot_p = p;
                    if p.host_addr != 0
                        && p.slot_gen == cur_slot_gen
                        && min_off >= p.cbuf_min_off
                        && max_off >= p.cbuf_min_off
                        && (max_off - p.cbuf_min_off) <= u64::from(p.max_delta)
                        && (p.host_addr & 3) == 0
                        && (p.cbuf_min_off & 3) == 0
                    {
                        if let Ok(base_word) = i32::try_from(p.cbuf_min_off >> 2) {
                            let word_count = ((u64::from(p.max_delta) + 4) >> 2) as usize;
                            if (max_word.wrapping_sub(base_word) as usize) < word_count {
                                // SAFETY: `p.host_addr` is 4-byte aligned and covers
                                // `word_count` verified consecutive 32-bit words inside
                                // committed linear DRAM backing valid for `(mm_id,
                                // cpu_remap_gen, cur_slot_gen)` outliving `&self`.
                                #[allow(clippy::cast_ptr_alignment)]
                                let slice = unsafe {
                                    std::slice::from_raw_parts(
                                        (p.host_addr as *const u8)
                                            .cast::<std::sync::atomic::AtomicU32>(),
                                        word_count,
                                    )
                                };
                                return Some(CbufHostWindow::Dram(slice, base_word));
                            }
                        }
                    }
                }
            }
        }
        let (backing_base, backing_size) = self.backing_host()?;
        let tag = ((stage as u16) << 8) | (cbuf_slot as u16);
        let cached_bounds = self.last_slot_bounds.get();
        let cpu_va_start = if cached_bounds.0 == tag {
            let (sub_addr, sub_size) = (cached_bounds.1, cached_bounds.2);
            if sub_addr == crate::memory::memory_manager::PTE_UNMAPPED || max_end > sub_size {
                return None;
            }
            sub_addr.checked_add(min_off)?
        } else {
            if self
                .buffer_manager
                .get_graphics_uniform_buffer_use_mask(stage)
                & (1u32 << cbuf_slot)
                == 0
            {
                return None;
            }
            let bounds = self
                .buffer_manager
                .get_uniform_buffer_bounds(false, stage, cbuf_slot);
            if bounds.range.count() == 1 {
                let sub = bounds.range.get_sub_range(0);
                let sub_addr = sub.address();
                let sub_size = sub.size();
                if sub_addr == crate::memory::memory_manager::PTE_UNMAPPED {
                    return None;
                }
                self.last_slot_bounds.set((tag, sub_addr, sub_size));
                if max_end > sub_size {
                    return None;
                }
                sub_addr.checked_add(min_off)?
            } else {
                let mut sub_cbuf_start = 0u64;
                let mut found = None;
                for i in 0..bounds.range.count() {
                    let sub = bounds.range.get_sub_range(i);
                    let sub_cbuf_end = sub_cbuf_start.saturating_add(sub.size());
                    if min_off >= sub_cbuf_start && max_end <= sub_cbuf_end {
                        let sub_addr = sub.address();
                        if sub_addr == crate::memory::memory_manager::PTE_UNMAPPED {
                            return None;
                        }
                        found = sub_addr.checked_add(min_off - sub_cbuf_start);
                        break;
                    }
                    sub_cbuf_start = sub_cbuf_end;
                }
                found?
            }
        };
        let cpu_va_end = cpu_va_start.checked_add(span_bytes)?;
        let first_va_page = cpu_va_start & !(CBUF_PAGE_SIZE - 1);
        let last_va_page = (cpu_va_end - 1) & !(CBUF_PAGE_SIZE - 1);
        let num_pages = ((last_va_page - first_va_page) >> 12) + 1;
        if !(2..=MAX_MULTI_PAGE_WINDOW_PAGES).contains(&num_pages) {
            return None;
        }

        let num_pages_u8 = num_pages as u8;
        let cached_first_host = self.lookup_multi_page_span(first_va_page, num_pages_u8);
        let first_page_host_addr = if cached_first_host != 0 {
            cached_first_host
        } else {
            let p0 = persistent_ways[0];
            let p1 = persistent_ways[1];
            let mut first_host = 0usize;
            for p in 0..num_pages {
                let va_page = first_va_page + p * CBUF_PAGE_SIZE;
                let page_host_addr = if p0.page_host_addr != 0 && p0.cpu_va_page == va_page {
                    p0.page_host_addr
                } else if p1.page_host_addr != 0 && p1.cpu_va_page == va_page {
                    p1.page_host_addr
                } else {
                    let tlb_addr = self.lookup_page_tlb(va_page);
                    if tlb_addr == 0 {
                        let page_pa = self
                            .memory_manager
                            .physical()
                            .translate_to_backing_pa(va_page)
                            .filter(|&pa| {
                                (pa & (CBUF_PAGE_SIZE - 1)) == 0
                                    && usize::try_from(pa)
                                        .ok()
                                        .and_then(|off| off.checked_add(CBUF_PAGE_SIZE as usize))
                                        .is_some_and(|end| end <= backing_size)
                            })?;
                        // SAFETY: `[backing_base + page_pa, +CBUF_PAGE_SIZE)` is a
                        // committed 4 KiB page of the linear DRAM backing view.
                        let addr =
                            unsafe { (backing_base as *const u8).add(page_pa as usize) as usize };
                        self.insert_page_tlb(va_page, addr);
                        addr
                    } else {
                        tlb_addr
                    }
                };
                if p == 0 {
                    first_host = page_host_addr;
                } else {
                    let expected =
                        first_host.checked_add((p as usize) * (CBUF_PAGE_SIZE as usize))?;
                    if page_host_addr != expected {
                        return None;
                    }
                }
            }
            self.insert_multi_page_span(first_va_page, num_pages_u8, first_host);
            first_host
        };

        let start_page_off = (cpu_va_start & (CBUF_PAGE_SIZE - 1)) as usize;
        let host_addr = first_page_host_addr.checked_add(start_page_off)?;
        if (host_addr & 3) != 0 || (min_off & 3) != 0 {
            return None;
        }
        let span_usize = usize::try_from(span_bytes).ok()?;
        let rel_backing = host_addr.checked_sub(backing_base)?;
        if rel_backing
            .checked_add(span_usize)
            .is_none_or(|e| e > backing_size)
        {
            return None;
        }
        let word_count = span_usize >> 2;
        if max_word.wrapping_sub(min_word) as usize >= word_count {
            return None;
        }
        // SAFETY: `host_addr` is 4-byte aligned and `[host_addr, host_addr + word_count * 4)`
        // spans `num_pages` verified consecutive committed 4 KiB pages of the
        // unprotected linear DRAM backing view outliving `&self`.
        #[allow(clippy::cast_ptr_alignment)]
        let slice = unsafe {
            std::slice::from_raw_parts(
                (host_addr as *const u8).cast::<std::sync::atomic::AtomicU32>(),
                word_count,
            )
        };
        self.store_persistent_page(
            stage,
            cbuf_slot,
            PersistentCbufPage {
                slot_gen: cur_slot_gen,
                cbuf_min_off: min_off,
                max_delta: (span_bytes - 4) as u32,
                host_addr,
                cpu_va_page: first_va_page,
                page_host_addr: first_page_host_addr,
            },
        );
        Some(CbufHostWindow::Dram(slice, min_word))
    }
}

impl crate::image::texture_bindings_manager::CbufWordReader for GraphicsCbufReader<'_> {
    fn word_address(&self, stage_index: usize, cbuf_slot: i32, word_offset: i32) -> Option<u64> {
        graphics_cbuf_word_address(self.buffer_manager, stage_index, cbuf_slot, word_offset)
    }

    fn handle_expr(&self, stage_index: usize, index: i32) -> Option<&HandleExpr> {
        let stage = self.shaders.get(stage_index)?.as_ref()?;
        stage.info.as_ref()?.handle_expr(index)
    }

    fn bindings_stamp(&self) -> Option<(u64, u64)> {
        let ubo_stamp = if self.all_cb_slot_masks.contains(&u32::MAX) {
            self.buffer_manager.graphics_uniform_buffer_generation()
        } else {
            self.buffer_manager
                .graphics_ubo_slots_signature(&self.all_cb_slot_masks)
        };
        Some((ubo_stamp, self.root_table_gen))
    }

    fn bindings_stamp_for_stage(&self, stage_index: usize) -> Option<(u64, u64)> {
        self.stage_stamp_for_masks(stage_index, &self.cb_slot_masks, &self.stage_rt_stamps)
    }

    fn bindings_stamp_for_image_stage(&self, stage_index: usize) -> Option<(u64, u64)> {
        self.stage_stamp_for_masks(
            stage_index,
            &self.image_cb_slot_masks,
            &self.image_rt_stamps,
        )
    }

    fn collect_handle_ubos(
        &self,
        stage_index: usize,
        buffer_cache: &crate::memory::BufferCache,
        out_bufs: &mut Vec<(std::sync::Weak<crate::memory::buffer::Buffer>, u64)>,
    ) -> Option<u64> {
        self.collect_ubos_for_masks(stage_index, &self.cb_slot_masks, buffer_cache, out_bufs)
    }

    fn collect_image_handle_ubos(
        &self,
        stage_index: usize,
        buffer_cache: &crate::memory::BufferCache,
        out_bufs: &mut Vec<(std::sync::Weak<crate::memory::buffer::Buffer>, u64)>,
    ) -> Option<u64> {
        self.collect_ubos_for_masks(
            stage_index,
            &self.image_cb_slot_masks,
            buffer_cache,
            out_bufs,
        )
    }

    #[inline]
    fn cb_slot_generation(&self, stage_index: usize, cbuf_slot: i32) -> Option<u64> {
        if cbuf_slot == crate::constants::AMPERE_ROOT_TABLE_SLOT {
            return Some(self.root_table_gen);
        }
        if cbuf_slot < 0 || (cbuf_slot as usize) >= crate::constants::TOTAL_GP_UNIFORM_BUFFERS {
            return None;
        }
        let stage = stage_index.checked_sub(1)?;
        if stage >= SHADER_STAGES {
            return None;
        }
        Some(
            self.buffer_manager
                .graphics_uniform_slot_generation(stage, cbuf_slot as usize),
        )
    }

    #[inline]
    fn single_cb_host_window(
        &self,
        stage_index: usize,
        cbuf_slot: i32,
        min_word: i32,
        max_word: i32,
    ) -> Option<CbufHostWindow<'_>> {
        if min_word < 0 || max_word < min_word {
            return None;
        }
        if cbuf_slot == crate::constants::AMPERE_ROOT_TABLE_SLOT {
            if (max_word as usize) < crate::memory::support_buffer_updater::ROOT_TABLE_GEN_WORDS {
                return self.root_table.map(CbufHostWindow::RootTable);
            }
            return None;
        }
        if cbuf_slot < 0 || (cbuf_slot as usize) >= crate::constants::TOTAL_GP_UNIFORM_BUFFERS {
            return None;
        }
        let stage = stage_index.checked_sub(1)?;
        if stage >= SHADER_STAGES {
            return None;
        }
        let cbuf_slot_usize = cbuf_slot as usize;
        let min_off = u64::from(min_word as u32) * 4;
        let max_off = u64::from(max_word as u32) * 4;
        let tag = ((stage as u16) << 8) | (cbuf_slot_usize as u16);
        // Fast path for static vs dynamic ring-buffer CBs:
        // - When `p0.slot_gen == cur_slot_gen` (static CB), check `persistent_pages`
        //   first (instant hit without touching `linear_spans`).
        // - When `p0.slot_gen != cur_slot_gen` (dynamic ring-buffer CB), skip
        //   `persistent_pages` and probe the 32-entry `slot_gen`-independent
        //   coalesced `linear_spans` FIRST, lazily checking way 1 of
        //   `persistent_pages` only if `linear_spans` misses.
        let page = if self.linear_spans.is_some() && self.cached_remap_gen != 0 {
            let p_base =
                (stage * TOTAL_GP_UNIFORM_BUFFERS + cbuf_slot_usize) * PERSISTENT_CBUF_PAGE_WAYS;
            let p_cells = self
                .persistent_pages
                .and_then(|p| p.get(p_base..p_base + PERSISTENT_CBUF_PAGE_WAYS));
            let cur_slot_gen = self
                .buffer_manager
                .graphics_uniform_slot_generation(stage, cbuf_slot_usize);
            let p0_val = p_cells.map_or(PersistentCbufPage::EMPTY, |cells| cells[0].get());
            let mut p1_val = PersistentCbufPage::EMPTY;
            let mut p1_loaded = false;
            let mut persistent_min_hit: Option<CachedCbufPage> = None;
            if p0_val.host_addr != 0 && p0_val.slot_gen == cur_slot_gen {
                let (win, min_hit) = self.persistent_page_window(
                    p0_val,
                    cur_slot_gen,
                    min_off,
                    max_off,
                    max_word,
                    tag,
                );
                if win.is_some() {
                    return win;
                }
                persistent_min_hit = min_hit;
                if persistent_min_hit.is_none() {
                    if let Some(cells) = p_cells {
                        p1_val = cells[1].get();
                        p1_loaded = true;
                        let (win1, min_hit1) = self.persistent_page_window(
                            p1_val,
                            cur_slot_gen,
                            min_off,
                            max_off,
                            max_word,
                            tag,
                        );
                        if win1.is_some() {
                            return win1;
                        }
                        persistent_min_hit = min_hit1;
                    }
                }
            }
            // O(1) 2-way per-`(stage, slot)` direct arena MRU: bump-pointer CB0
            // advances compute `host_ptr = host_base + (gpu_va - va_base)`
            // directly without `MultiRange` bounds or `linear_spans` scans.
            if let Some(arenas) = self.direct_arenas {
                let arena_base =
                    (stage * TOTAL_GP_UNIFORM_BUFFERS + cbuf_slot_usize) * DIRECT_CBUF_ARENA_WAYS;
                let pair = &arenas[arena_base..arena_base + DIRECT_CBUF_ARENA_WAYS];
                let a0 = pair[0].get();
                let a1 = pair[1].get();
                if a0.host_base != 0 || a1.host_base != 0 {
                    let gpu_remap_gen = self.gpu_remap_gen();
                    if (a0.host_base != 0 && a0.remap_gen == gpu_remap_gen)
                        || (a1.host_base != 0 && a1.remap_gen == gpu_remap_gen)
                    {
                        if let Some((gpu_va, cb_size)) = self
                            .buffer_manager
                            .graphics_uniform_slot_va_and_size(stage, cbuf_slot_usize)
                        {
                            if let Some(max_end) = max_off.checked_add(4) {
                                if max_end <= cb_size {
                                    if let (Some(va_start), Some(va_end)) =
                                        (gpu_va.checked_add(min_off), gpu_va.checked_add(max_end))
                                    {
                                        let hit = if a0.host_base != 0
                                            && a0.remap_gen == gpu_remap_gen
                                            && va_start >= a0.va_base
                                            && va_end <= a0.va_end
                                        {
                                            Some((a0, false))
                                        } else if a1.host_base != 0
                                            && a1.remap_gen == gpu_remap_gen
                                            && va_start >= a1.va_base
                                            && va_end <= a1.va_end
                                        {
                                            Some((a1, true))
                                        } else {
                                            None
                                        };
                                        if let Some((arena, promote)) = hit {
                                            if promote {
                                                pair[1].set(a0);
                                                pair[0].set(arena);
                                            }
                                            let host_addr = arena
                                                .host_base
                                                .wrapping_add((va_start - arena.va_base) as usize);
                                            if (host_addr & 3) == 0 {
                                                let span_bytes = (max_end - min_off) as usize;
                                                let word_count = span_bytes >> 2;
                                                if (max_word.wrapping_sub(min_word) as usize)
                                                    < word_count
                                                {
                                                    // SAFETY: `arena` was seeded by intersecting a
                                                    // verified contiguous GPU-VA -> PA pool at
                                                    // `gpu_remap_gen` with a verified linear DRAM
                                                    // span at `cached_remap_gen`, so
                                                    // `[host_addr, host_addr + span_bytes)` lies
                                                    // inside committed linear DRAM outliving `&self`.
                                                    #[allow(clippy::cast_ptr_alignment)]
                                                    let slice = unsafe {
                                                        std::slice::from_raw_parts(
                                                            (host_addr as *const u8)
                                                                .cast::<std::sync::atomic::AtomicU32>(),
                                                            word_count,
                                                        )
                                                    };
                                                    return Some(CbufHostWindow::Dram(
                                                        slice, min_word,
                                                    ));
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            let (sub_addr, sub_size) = {
                let cached = self.last_slot_bounds.get();
                if cached.0 == tag {
                    (cached.1, cached.2)
                } else if (self
                    .buffer_manager
                    .get_graphics_uniform_buffer_use_mask(stage)
                    & (1u32 << cbuf_slot_usize))
                    != 0
                {
                    use ryujinx_memory::range::AddressRange as _;
                    let bounds = self.buffer_manager.get_uniform_buffer_bounds(
                        false,
                        stage,
                        cbuf_slot_usize,
                    );
                    if bounds.range.count() == 1 {
                        let sub = bounds.range.get_sub_range(0);
                        let addr = sub.address();
                        let sz = sub.size();
                        if addr == crate::memory::memory_manager::PTE_UNMAPPED {
                            (crate::memory::memory_manager::PTE_UNMAPPED, 0)
                        } else {
                            self.last_slot_bounds.set((tag, addr, sz));
                            (addr, sz)
                        }
                    } else {
                        (crate::memory::memory_manager::PTE_UNMAPPED, 0)
                    }
                } else {
                    (crate::memory::memory_manager::PTE_UNMAPPED, 0)
                }
            };
            if sub_addr != crate::memory::memory_manager::PTE_UNMAPPED {
                if let Some(max_end) = max_off.checked_add(4) {
                    if max_end <= sub_size {
                        if let (Some(cpu_va_start), Some(cpu_va_end)) =
                            (sub_addr.checked_add(min_off), sub_addr.checked_add(max_end))
                        {
                            if let Some((host_addr, matched_span)) =
                                self.lookup_linear_span_entry(cpu_va_start, cpu_va_end)
                            {
                                self.seed_direct_arena(stage, cbuf_slot_usize, matched_span);
                                if host_addr != 0 && (host_addr & 3) == 0 {
                                    let span_bytes = (max_end - min_off) as usize;
                                    let word_count = span_bytes >> 2;
                                    if (max_word.wrapping_sub(min_word) as usize) < word_count {
                                        // SAFETY: `lookup_linear_span` guarantees
                                        // `[host_addr, host_addr + span_bytes)` lies inside
                                        // verified contiguous committed linear DRAM pages
                                        // valid for `(mm_id, cpu_remap_gen)` outliving `&self`.
                                        #[allow(clippy::cast_ptr_alignment)]
                                        let slice = unsafe {
                                            std::slice::from_raw_parts(
                                                (host_addr as *const u8)
                                                    .cast::<std::sync::atomic::AtomicU32>(),
                                                word_count,
                                            )
                                        };
                                        return Some(CbufHostWindow::Dram(slice, min_word));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if !p1_loaded {
                if let Some(cells) = p_cells {
                    p1_val = cells[1].get();
                    if persistent_min_hit.is_none() {
                        let (win1, min_hit1) = self.persistent_page_window(
                            p1_val,
                            cur_slot_gen,
                            min_off,
                            max_off,
                            max_word,
                            tag,
                        );
                        if win1.is_some() {
                            return win1;
                        }
                        persistent_min_hit = min_hit1;
                    }
                }
            }
            if (max_off - min_off) >= CBUF_PAGE_SIZE {
                return self.single_cb_multi_page_host_window(
                    stage,
                    cbuf_slot_usize,
                    min_word,
                    max_word,
                    min_off,
                    max_off,
                );
            }
            if let Some(hit) = persistent_min_hit {
                hit
            } else if let Some(hit) = (self.filled.get() != 0)
                .then(|| self.lookup_cached_page(tag, min_off))
                .flatten()
            {
                hit
            } else {
                let mut tlb_page = None;
                if let Some(cells) = p_cells {
                    if sub_addr != crate::memory::memory_manager::PTE_UNMAPPED && min_off < sub_size
                    {
                        let cpu_va = sub_addr.wrapping_add(min_off);
                        let va_page = cpu_va & !(CBUF_PAGE_SIZE - 1);
                        let resolved =
                            if p0_val.page_host_addr != 0 && p0_val.cpu_va_page == va_page {
                                Some((p0_val.page_host_addr, true))
                            } else if p1_val.page_host_addr != 0 && p1_val.cpu_va_page == va_page {
                                Some((p1_val.page_host_addr, true))
                            } else {
                                let tlb_addr = self.lookup_page_tlb(va_page);
                                (tlb_addr != 0).then_some((tlb_addr, false))
                            };
                        if let Some((page_host_addr, from_persistent_way)) = resolved {
                            let page_off = cpu_va & (CBUF_PAGE_SIZE - 1);
                            let back = min_off.min(page_off);
                            let cbuf_min_off = min_off - back;
                            let start_page_off = cpu_va.wrapping_sub(back) & (CBUF_PAGE_SIZE - 1);
                            let page_rem = CBUF_PAGE_SIZE - start_page_off;
                            let cbuf_max_off = cbuf_min_off.saturating_add(page_rem).min(sub_size);
                            let slice_len = cbuf_max_off - cbuf_min_off;
                            if (4..=CBUF_PAGE_SIZE).contains(&slice_len)
                                && (min_off - cbuf_min_off) <= slice_len - 4
                            {
                                let max_delta = (slice_len - 4) as u32;
                                let host_addr =
                                    page_host_addr.wrapping_add(start_page_off as usize);
                                if !from_persistent_way {
                                    Self::store_persistent_cells(
                                        cells,
                                        p0_val,
                                        PersistentCbufPage {
                                            slot_gen: cur_slot_gen,
                                            cbuf_min_off,
                                            max_delta,
                                            host_addr,
                                            cpu_va_page: va_page,
                                            page_host_addr,
                                        },
                                    );
                                }
                                tlb_page = Some(CachedCbufPage {
                                    tag,
                                    max_delta,
                                    cbuf_min_off,
                                    host_ptr: host_addr as *const u8,
                                });
                            }
                        }
                    }
                }
                if let Some(hit) = tlb_page {
                    hit
                } else {
                    if (self
                        .buffer_manager
                        .get_graphics_uniform_buffer_use_mask(stage)
                        & (1u32 << cbuf_slot_usize))
                        == 0
                    {
                        return None;
                    }
                    let (backing_base, backing_size) = self.backing_host()?;
                    let bounds = self.buffer_manager.get_uniform_buffer_bounds(
                        false,
                        stage,
                        cbuf_slot_usize,
                    );
                    let resolved = self.resolve_and_cache_page::<false>(
                        stage,
                        cbuf_slot_usize,
                        tag,
                        bounds,
                        min_off,
                        backing_base,
                        backing_size,
                    )?;
                    if let Some(spans) = self.linear_spans {
                        self.seed_direct_arena(stage, cbuf_slot_usize, spans[0].get());
                    }
                    resolved
                }
            }
        } else {
            if (max_off - min_off) >= CBUF_PAGE_SIZE {
                return self.single_cb_multi_page_host_window(
                    stage,
                    cbuf_slot_usize,
                    min_word,
                    max_word,
                    min_off,
                    max_off,
                );
            }
            self.lookup_or_resolve_page::<false>(stage, cbuf_slot_usize, tag, min_off)?
        };
        if min_off < page.cbuf_min_off
            || max_off < page.cbuf_min_off
            || ((page.host_ptr as usize) & 3) != 0
            || (page.cbuf_min_off & 3) != 0
        {
            return None;
        }
        if (max_off - page.cbuf_min_off) > u64::from(page.max_delta) {
            return self.single_cb_multi_page_host_window(
                stage,
                cbuf_slot_usize,
                min_word,
                max_word,
                min_off,
                max_off,
            );
        }
        let base_word = i32::try_from(page.cbuf_min_off >> 2).ok()?;
        let word_count = ((u64::from(page.max_delta) + 4) >> 2) as usize;
        if max_word.wrapping_sub(base_word) as usize >= word_count {
            return None;
        }
        // SAFETY: `page.host_ptr` is 4-byte aligned and points to `word_count`
        // consecutive 32-bit words within a single committed 4 KiB page of the
        // unprotected linear DRAM backing view outliving `&self`.
        #[allow(clippy::cast_ptr_alignment)]
        let slice = unsafe {
            std::slice::from_raw_parts(
                page.host_ptr.cast::<std::sync::atomic::AtomicU32>(),
                word_count,
            )
        };
        Some(CbufHostWindow::Dram(slice, base_word))
    }

    #[inline]
    fn single_cb_host_window_at(
        &self,
        stage_index: usize,
        cbuf_slot: i32,
        word_off: usize,
    ) -> Option<CbufHostWindow<'_>> {
        if cbuf_slot == crate::constants::AMPERE_ROOT_TABLE_SLOT {
            if word_off < crate::memory::support_buffer_updater::ROOT_TABLE_GEN_WORDS {
                return self.root_table.map(CbufHostWindow::RootTable);
            }
            return None;
        }
        if cbuf_slot < 0 || (cbuf_slot as usize) >= crate::constants::TOTAL_GP_UNIFORM_BUFFERS {
            return None;
        }
        let stage = stage_index.checked_sub(1)?;
        if stage >= SHADER_STAGES {
            return None;
        }
        let cbuf_slot_usize = cbuf_slot as usize;
        let byte_off = u64::try_from(word_off).ok()?.checked_mul(4)?;
        let tag = ((stage as u16) << 8) | (cbuf_slot_usize as u16);
        let page = self.lookup_or_resolve_page::<false>(stage, cbuf_slot_usize, tag, byte_off)?;
        if byte_off < page.cbuf_min_off
            || ((page.host_ptr as usize) & 3) != 0
            || (page.cbuf_min_off & 3) != 0
        {
            return None;
        }
        let base_word = i32::try_from(page.cbuf_min_off >> 2).ok()?;
        let base_word_usize = usize::try_from(base_word).ok()?;
        let word_count = ((u64::from(page.max_delta) + 4) >> 2) as usize;
        if word_off.checked_sub(base_word_usize)? >= word_count {
            return None;
        }
        // SAFETY: `page.host_ptr` is 4-byte aligned and points to `word_count`
        // consecutive 32-bit words within a single committed 4 KiB page of the
        // unprotected linear DRAM backing view outliving `&self`.
        #[allow(clippy::cast_ptr_alignment)]
        let slice = unsafe {
            std::slice::from_raw_parts(
                page.host_ptr.cast::<std::sync::atomic::AtomicU32>(),
                word_count,
            )
        };
        Some(CbufHostWindow::Dram(slice, base_word))
    }

    #[inline]
    fn read_word(&self, stage_index: usize, cbuf_slot: i32, word_offset: i32) -> i32 {
        if cbuf_slot == crate::constants::AMPERE_ROOT_TABLE_SLOT {
            return read_root_table_word(self.root_table, word_offset);
        }
        if cbuf_slot < 0 || (cbuf_slot as usize) >= crate::constants::TOTAL_GP_UNIFORM_BUFFERS {
            return 0;
        }
        let stage = stage_index.saturating_sub(1);
        if stage >= SHADER_STAGES {
            return 0;
        }
        let cbuf_slot_usize = cbuf_slot as usize;
        let byte_off = u64::from(word_offset as u32) * 4;
        let tag = ((stage as u16) << 8) | (cbuf_slot_usize as u16);

        if let Some(page) = self.lookup_page_fast::<true>(stage, cbuf_slot_usize, tag, byte_off) {
            let delta = (byte_off - page.cbuf_min_off) as usize;
            // SAFETY: `page` was validated with `delta <= max_delta = slice_len - 4`
            // inside the committed 4 KiB DRAM backing page.
            return unsafe { read_le_i32_from_host_ptr(page.host_ptr.add(delta)) };
        }

        self.read_word_slow(stage, cbuf_slot_usize, tag, byte_off)
    }

    fn read_words_strided(
        &self,
        stage_index: usize,
        cbuf_slot: i32,
        start_word: i32,
        word_stride: i32,
        out: &mut [i32],
    ) {
        if out.is_empty() {
            return;
        }
        if cbuf_slot == crate::constants::AMPERE_ROOT_TABLE_SLOT {
            let Some(rt) = self.root_table else {
                out.fill(0);
                return;
            };
            for (i, dst) in out.iter_mut().enumerate() {
                let w = start_word.wrapping_add((i as i32).wrapping_mul(word_stride));
                *dst = read_root_table_word(Some(rt), w);
            }
            return;
        }
        if cbuf_slot < 0 || (cbuf_slot as usize) >= crate::constants::TOTAL_GP_UNIFORM_BUFFERS {
            out.fill(0);
            return;
        }
        let stage = stage_index.saturating_sub(1);
        if stage >= SHADER_STAGES
            || self
                .buffer_manager
                .get_graphics_uniform_buffer_use_mask(stage)
                & (1u32 << cbuf_slot)
                == 0
        {
            out.fill(0);
            return;
        }
        if start_word < 0 || word_stride <= 0 {
            for (i, dst) in out.iter_mut().enumerate() {
                *dst = self.read_word(
                    stage_index,
                    cbuf_slot,
                    start_word.wrapping_add((i as i32).wrapping_mul(word_stride)),
                );
            }
            return;
        }

        use ryujinx_memory::range::AddressRange as _;
        let bounds =
            self.buffer_manager
                .get_uniform_buffer_bounds(false, stage, cbuf_slot as usize);

        // Direct-slice path: stream every 4 KiB page directly out of the
        // linear DRAM backing view with zero thread-local scratch copy or
        // per-word virtual dispatch.
        if let Some((backing_base, backing_size)) = self.backing_host() {
            let tag = ((stage as u16) << 8) | (cbuf_slot as u16);
            let total_size = bounds.range.total_size();
            let byte_step = (word_stride as u64) * 4;
            let mut byte_off = (start_word as u64) * 4;
            let len = out.len();
            let mut i = 0usize;

            while i < len {
                if byte_off >= total_size {
                    out[i..].fill(0);
                    break;
                }
                let cbuf_slot_usize = cbuf_slot as usize;
                let page = self
                    .lookup_page_fast::<true>(stage, cbuf_slot_usize, tag, byte_off)
                    .or_else(|| {
                        self.resolve_and_cache_page::<true>(
                            stage,
                            cbuf_slot_usize,
                            tag,
                            bounds,
                            byte_off,
                            backing_base,
                            backing_size,
                        )
                    });
                if let Some(page) = page {
                    let mut delta = byte_off - page.cbuf_min_off;
                    let max_delta = u64::from(page.max_delta);
                    while i < len && delta <= max_delta {
                        // SAFETY: `delta <= max_delta = slice_len - 4`, so
                        // `host_ptr + delta .. + 4` lies within the validated
                        // committed 4 KiB DRAM backing page.
                        out[i] =
                            unsafe { read_le_i32_from_host_ptr(page.host_ptr.add(delta as usize)) };
                        i += 1;
                        delta += byte_step;
                        let Some(next) = byte_off.checked_add(byte_step) else {
                            out[i..].fill(0);
                            return;
                        };
                        byte_off = next;
                    }
                } else {
                    out[i] =
                        read_packed_texture_id_from_bounds(self.memory_manager, bounds, byte_off);
                    i += 1;
                    let Some(next) = byte_off.checked_add(byte_step) else {
                        out[i..].fill(0);
                        break;
                    };
                    byte_off = next;
                }
            }
            return;
        }

        let stride_u = word_stride as usize;
        let span_words = (out.len() - 1).saturating_mul(stride_u).saturating_add(1);
        let span_bytes = span_words.saturating_mul(4);
        if span_bytes > 262_144 {
            for (i, dst) in out.iter_mut().enumerate() {
                *dst = self.read_word(
                    stage_index,
                    cbuf_slot,
                    start_word.wrapping_add((i as i32).wrapping_mul(word_stride)),
                );
            }
            return;
        }

        let byte_off = (start_word as u64) * 4;
        thread_local! {
            static CBUF_BULK_SCRATCH: std::cell::RefCell<Vec<u8>> =
                const { std::cell::RefCell::new(Vec::new()) };
        }
        CBUF_BULK_SCRATCH.with(|cell| {
            let mut raw = cell.borrow_mut();
            if raw.len() < span_bytes {
                raw.resize(span_bytes, 0);
            }
            let buf = &mut raw[..span_bytes];
            buf.fill(0);
            let mut rem = byte_off;
            let mut written = 0usize;
            for i in 0..bounds.range.count() {
                let sub = bounds.range.get_sub_range(i);
                if rem >= sub.size() {
                    rem -= sub.size();
                    continue;
                }
                let avail = (sub.size() - rem) as usize;
                let take = avail.min(span_bytes - written);
                if sub.address() != crate::memory::memory_manager::PTE_UNMAPPED {
                    self.memory_manager.physical().read(
                        sub.address().wrapping_add(rem),
                        &mut buf[written..written + take],
                    );
                }
                written += take;
                rem = 0;
                if written == span_bytes {
                    break;
                }
            }
            let byte_stride = stride_u * 4;
            for (i, dst) in out.iter_mut().enumerate() {
                let off = i * byte_stride;
                *dst = i32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]);
            }
        });
    }
}

/// Reads a 32-bit word from a pre-resolved constant-buffer
/// [`crate::memory::BufferBounds`] via `PhysicalMemoryOps::read` (fallback
/// when linear backing is unavailable or a word straddles a page/sub-range
/// boundary).
fn read_packed_texture_id_from_bounds(
    memory_manager: &MemoryManager,
    bounds: &crate::memory::BufferBounds,
    byte_off: u64,
) -> i32 {
    use ryujinx_memory::range::AddressRange as _;
    let mut rem = byte_off;
    let mut phys_addr = crate::memory::memory_manager::PTE_UNMAPPED;
    for i in 0..bounds.range.count() {
        let sub = bounds.range.get_sub_range(i);
        if rem < sub.size() {
            if sub.address() != crate::memory::memory_manager::PTE_UNMAPPED {
                phys_addr = sub.address().wrapping_add(rem);
            }
            break;
        }
        rem -= sub.size();
    }
    if phys_addr == crate::memory::memory_manager::PTE_UNMAPPED {
        return 0;
    }
    let mut bytes = [0u8; 4];
    memory_manager.physical().read(phys_addr, &mut bytes);
    i32::from_le_bytes(bytes)
}

/// Uncached reference reader for packed texture/sampler handles out of bound
/// constant buffers (used in tests to verify [`GraphicsCbufReader`] parity).
#[cfg(test)]
fn read_packed_texture_id(
    buffer_manager: &BufferManager,
    memory_manager: &MemoryManager,
    root_table: Option<&[u8; crate::constants::AMPERE_ROOT_TABLE_BYTES]>,
    stage_index: usize,
    cbuf_slot: i32,
    word_offset: i32,
) -> i32 {
    if cbuf_slot == crate::constants::AMPERE_ROOT_TABLE_SLOT {
        return read_root_table_word(root_table, word_offset);
    }
    let Some(phys_addr) =
        graphics_cbuf_word_address(buffer_manager, stage_index, cbuf_slot, word_offset)
    else {
        return 0;
    };
    let mut bytes = [0u8; 4];
    memory_manager.physical().read(phys_addr, &mut bytes);
    i32::from_le_bytes(bytes)
}

/// The physical address of the word at `word_offset` in the constant buffer that is bound
/// to `cbuf_slot` of the stage, if there is any.
fn graphics_cbuf_word_address(
    buffer_manager: &BufferManager,
    stage_index: usize,
    cbuf_slot: i32,
    word_offset: i32,
) -> Option<u64> {
    if cbuf_slot < 0 || (cbuf_slot as usize) >= crate::constants::TOTAL_GP_UNIFORM_BUFFERS {
        return None;
    }
    let stage = stage_index.saturating_sub(1);
    if stage >= SHADER_STAGES {
        return None;
    }
    if buffer_manager.get_graphics_uniform_buffer_use_mask(stage) & (1u32 << cbuf_slot) == 0 {
        return None;
    }

    use ryujinx_memory::range::AddressRange as _;

    let bounds = buffer_manager.get_uniform_buffer_bounds(false, stage, cbuf_slot as usize);
    let mut rem = u64::from(word_offset as u32) * 4;
    for i in 0..bounds.range.count() {
        let sub = bounds.range.get_sub_range(i);
        if rem < sub.size() {
            return (sub.address() != crate::memory::memory_manager::PTE_UNMAPPED)
                .then(|| sub.address().wrapping_add(rem));
        }
        rem -= sub.size();
    }
    None
}

/// Refreshes the cached linear DRAM backing view and synchronizes
/// `cbuf_page_cache` against `(memory_manager.id(), physical_memory.cpu_remap_generation())`.
///
/// Split out from [`StateUpdater::cached_cbuf_backing`] so callers borrowing
/// `self.current_shader` can refresh the backing fields without conflicting
/// with `&self.current_shader`.
#[inline]
fn refresh_cbuf_backing(
    cbuf_backing_mm_id: &mut u64,
    cbuf_backing_cpu_remap_gen: &mut u64,
    cbuf_backing_base: &mut usize,
    cbuf_backing_size: &mut usize,
    cbuf_page_cache: &mut PersistentCbufPageCache,
    memory_manager: &MemoryManager,
    physical_memory: &PhysicalMemory,
) -> Option<(usize, usize)> {
    let cpu_remap_gen = physical_memory.cpu_remap_generation();
    if cpu_remap_gen == 0 {
        *cbuf_backing_cpu_remap_gen = 0;
        *cbuf_backing_base = 0;
        *cbuf_backing_size = 0;
        cbuf_page_cache.clear();
        return None;
    }
    let mm_id = memory_manager.id();
    cbuf_page_cache.sync_remap(mm_id, cpu_remap_gen);
    if *cbuf_backing_mm_id != mm_id || *cbuf_backing_cpu_remap_gen != cpu_remap_gen {
        *cbuf_backing_mm_id = mm_id;
        *cbuf_backing_cpu_remap_gen = cpu_remap_gen;
        if let Some((base, size)) = memory_manager
            .physical()
            .backing_host_info()
            .filter(|&(base, size)| base != 0 && size >= CBUF_PAGE_SIZE as usize)
        {
            *cbuf_backing_base = base;
            *cbuf_backing_size = size;
        } else {
            *cbuf_backing_base = 0;
            *cbuf_backing_size = 0;
            cbuf_page_cache.clear();
        }
    }
    (*cbuf_backing_base != 0).then_some((*cbuf_backing_base, *cbuf_backing_size))
}

/// Resolves a direct linear DRAM backing pointer for `[min_off, end_off)`
/// inside a single-subrange constant buffer `[sub_addr, sub_addr + sub_size)`
/// when every spanned 4 KiB backing page is contiguous in linear DRAM,
/// reusing and populating `tlb`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn resolve_sb_direct_span(
    backing_base: usize,
    backing_size: usize,
    memory_manager: &MemoryManager,
    tlb: &mut [CbufBackingTlbEntry; CBUF_BACKING_TLB_LEN],
    sub_addr: u64,
    sub_size: u64,
    min_off: u64,
    end_off: u64,
) -> Option<*const u8> {
    // Hardware constant buffers are at most 64 KiB (16 x 4 KiB pages).
    const MAX_SPAN_PAGES: u64 = 16;

    if sub_addr == crate::memory::PTE_UNMAPPED || end_off <= min_off || end_off > sub_size {
        return None;
    }
    let span_len = end_off - min_off;
    let pa_start = sub_addr.checked_add(min_off)?;
    let page_off = pa_start & (CBUF_PAGE_SIZE - 1);
    let first_va_page = pa_start & !(CBUF_PAGE_SIZE - 1);
    let resolve_page =
        |va_page: u64, tlb: &mut [CbufBackingTlbEntry; CBUF_BACKING_TLB_LEN]| -> Option<usize> {
            let slot = cbuf_backing_tlb_slot(va_page);
            let entry = tlb[slot];
            if entry.cpu_va_page == va_page && entry.page_host_addr != 0 {
                return Some(entry.page_host_addr);
            }
            let page_pa = memory_manager.physical().translate_to_backing_pa(va_page)?;
            if (page_pa & (CBUF_PAGE_SIZE - 1)) != 0 {
                return None;
            }
            let page_pa_usize = usize::try_from(page_pa).ok()?;
            let page_end = page_pa_usize.checked_add(CBUF_PAGE_SIZE as usize)?;
            if page_end > backing_size {
                return None;
            }
            let host_addr = backing_base.checked_add(page_pa_usize)?;
            tlb[slot] = CbufBackingTlbEntry {
                cpu_va_page: va_page,
                page_host_addr: host_addr,
            };
            Some(host_addr)
        };
    let first_host_addr = resolve_page(first_va_page, tlb)?;
    if page_off.saturating_add(span_len) <= CBUF_PAGE_SIZE {
        return Some(first_host_addr.wrapping_add(page_off as usize) as *const u8);
    }
    let pa_end = pa_start.checked_add(span_len)?;
    let last_va_page = (pa_end - 1) & !(CBUF_PAGE_SIZE - 1);
    let num_pages = ((last_va_page - first_va_page) >> 12) + 1;
    if num_pages > MAX_SPAN_PAGES {
        return None;
    }
    for p in 1..num_pages {
        let va_page = first_va_page.checked_add(p * CBUF_PAGE_SIZE)?;
        let host_addr = resolve_page(va_page, tlb)?;
        let expected = first_host_addr.checked_add((p as usize) * (CBUF_PAGE_SIZE as usize))?;
        if host_addr != expected {
            return None;
        }
    }
    let host_start = first_host_addr.checked_add(page_off as usize)?;
    let rel_backing = host_start.checked_sub(backing_base)?;
    let span_usize = usize::try_from(span_len).ok()?;
    if rel_backing
        .checked_add(span_usize)
        .is_none_or(|e| e > backing_size)
    {
        return None;
    }
    Some(host_start as *const u8)
}

/// Extracts `(sb_va, explicit_raw)` from a decoded [`SbDescriptor`] for
/// constant buffer `cb_slot`.
#[inline]
fn decode_sb_pair(sb_descriptor: SbDescriptor, cb_slot: u8) -> (u64, u64) {
    let sb_va = sb_descriptor.pack_address();
    let explicit_raw = if usize::from(cb_slot) == DRIVER_RESERVED_UNIFORM_BUFFER
        && sb_descriptor.padding == 0
        && sb_descriptor.size > 0
    {
        // Only trust the SbDescriptor size if it comes from slot 0 and
        // carries Maxwell's zero padding word. Ampere NVN2 `c[0]` packs
        // 8-byte raw GPU pointers where word +2/+3 is the next pointer
        // (non-zero upper half or bogus hundreds-of-MiB low word).
        let raw = u64::from(sb_descriptor.size as u32);
        if raw <= 64 * 1024 * 1024 { raw } else { 0 }
    } else {
        0
    };
    (sb_va, explicit_raw)
}

/// Decodes `(sb_va, explicit_raw)` directly from a validated host backing
/// pointer (`base_ptr + rel_off`), reading 8 bytes for non-slot-0 descriptors
/// and 16 bytes for `DRIVER_RESERVED_UNIFORM_BUFFER` (slot 0).
///
/// # Safety
/// Caller must guarantee `[base_ptr + rel_off, base_ptr + rel_off + 16)` lies
/// within a committed 4 KiB page of the linear DRAM backing view.
#[inline]
unsafe fn decode_sb_pair_direct(base_ptr: *const u8, rel_off: usize, cb_slot: u8) -> (u64, u64) {
    // SAFETY: Guaranteed by caller contract.
    let p = unsafe { base_ptr.add(rel_off) };
    // SAFETY: Unaligned read of 8 bytes inside validated 16-byte descriptor span.
    let sb_va = u64::from_le(unsafe { std::ptr::read_unaligned(p.cast::<u64>()) });
    let explicit_raw = if usize::from(cb_slot) == DRIVER_RESERVED_UNIFORM_BUFFER {
        // SAFETY: Bytes +8..+16 lie inside validated 16-byte descriptor span.
        let size_i32 =
            u32::from_le(unsafe { std::ptr::read_unaligned(p.add(8).cast::<u32>()) }) as i32;
        let pad_u32 = u32::from_le(unsafe { std::ptr::read_unaligned(p.add(12).cast::<u32>()) });
        if pad_u32 == 0 && size_i32 > 0 {
            let raw = u64::from(size_i32 as u32);
            if raw <= 64 * 1024 * 1024 { raw } else { 0 }
        } else {
            0
        }
    } else {
        0
    };
    (sb_va, explicit_raw)
}

/// Decodes a little-endian 16-byte [`SbDescriptor`] from `bytes` (`len >= 16`).
#[inline]
fn decode_sb_descriptor_le(bytes: &[u8]) -> SbDescriptor {
    let word = |index: usize| -> u32 {
        let start = index * 4;
        u32::from_le_bytes([
            bytes[start],
            bytes[start + 1],
            bytes[start + 2],
            bytes[start + 3],
        ])
    };
    SbDescriptor {
        address_low: word(0),
        address_high: word(1),
        size: word(2) as i32,
        padding: word(3) as i32,
    }
}

/// Reads a storage buffer descriptor from physical memory
/// (C# `_channel.MemoryManager.Physical.Read<SbDescriptor>`).
fn read_sb_descriptor(memory_manager: &MemoryManager, address: u64) -> SbDescriptor {
    let mut bytes = [0u8; size_of::<SbDescriptor>()];
    memory_manager.physical().read(address, &mut bytes);
    decode_sb_descriptor_le(&bytes)
}

// ---------------------------------------------------------------------------
// Render target texture lookup
// ---------------------------------------------------------------------------

/// The GPU address and the depth or layer count of a color render target.
///
/// When Maxwell's `SET_RENDER_TARGET_LAYER` register selects a fixed non-zero
/// slice of a layered 2D/cubemap/MSAA render target, that slice is bound directly
/// at `base_address + fixed_layer * layer_size`.
fn color_target_slice(regs: &RtColorRegisters, layered: bool, fixed_layer: i32) -> (u64, i32) {
    let address = regs.address.pack();
    let layer_size = regs.layer_size * 4;
    if !regs.memory_layout.unpack_is_linear()
        && !regs.memory_layout.unpack_is_target_3d()
        && !layered
        && fixed_layer > 0
        && fixed_layer < regs.depth
        && layer_size > 0
    {
        (
            address.wrapping_add((fixed_layer as u64) * (layer_size as u64)),
            1,
        )
    } else {
        (address, regs.depth)
    }
}

/// [`color_target_slice`] for the depth-stencil render target.
fn depth_stencil_target_slice(
    regs: &RtDepthStencilRegisters,
    layered: bool,
    fixed_layer: i32,
) -> (u64, i32) {
    let address = regs.address.pack();
    let depth = i32::from(regs.size.depth);
    let layer_size = regs.layer_size * 4;
    let is_layered = regs.size.unpack_is_layered();
    if is_layered && !layered && fixed_layer > 0 && fixed_layer < depth && layer_size > 0 {
        (
            address.wrapping_add((fixed_layer as u64) * (layer_size as u64)),
            1,
        )
    } else {
        (address, depth)
    }
}

/// Finds or creates the texture for a color render target. Mirrors the C#
/// `TextureCache.FindOrCreateTexture(MemoryManager, RtColorState, ...)`
/// overload, built on the crate's generic `find_or_create_texture`.
#[allow(clippy::too_many_arguments)]
fn find_or_create_rt_color<R: Renderer + 'static>(
    texture_cache: &mut TextureCache<R>,
    memory_manager: &MemoryManager,
    color_regs: &RtColorRegisters,
    layered: bool,
    fixed_layer: i32,
    discard: bool,
    samples_in_x: i32,
    samples_in_y: i32,
    size_hint_width: i32,
    frame: u64,
) -> Option<Arc<Texture<R>>> {
    let is_linear = color_regs.memory_layout.unpack_is_linear();

    let gob_blocks_in_y = color_regs.memory_layout.unpack_gob_blocks_in_y() as i32;
    let gob_blocks_in_z = color_regs.memory_layout.unpack_gob_blocks_in_z() as i32;

    let target = if color_regs.memory_layout.unpack_is_target_3d() {
        Target::Texture3D
    } else if (samples_in_x | samples_in_y) != 1 {
        if color_regs.depth > 1 && layered {
            Target::Texture2DMultisampleArray
        } else {
            Target::Texture2DMultisample
        }
    } else if color_regs.depth > 1 && layered {
        Target::Texture2DArray
    } else {
        Target::Texture2D
    };

    let format_info = color_format_info(color_regs.format_raw);

    // For linear textures, the width value is actually the stride. We can
    // easily get the width by dividing the stride by the bpp, since the
    // stride is the total number of bytes occupied by a line. The stride
    // should also meet alignment constraints however, so the width we get
    // here is the aligned width.
    let (width, stride) = if is_linear {
        (
            color_regs.width_or_stride / i32::from(format_info.bytes_per_pixel),
            color_regs.width_or_stride,
        )
    } else {
        (color_regs.width_or_stride, 0)
    };

    let layer_size = if is_linear {
        0
    } else {
        color_regs.layer_size * 4
    };
    let (gpu_address, depth_or_layers) = color_target_slice(color_regs, layered, fixed_layer);

    let info = TextureInfo {
        gpu_address,
        width: get_minimum_width_in_gob(
            width,
            size_hint_width,
            i32::from(format_info.bytes_per_pixel),
            is_linear,
        ),
        height: color_regs.height,
        depth_or_layers,
        levels: 1,
        samples_in_x,
        samples_in_y,
        stride,
        is_linear,
        gob_blocks_in_y,
        gob_blocks_in_z,
        gob_blocks_in_tile_x: 1,
        ampere_gob: texture_cache.is_ampere(),
        target,
        format_info,
        ..TextureInfo::default()
    };

    let mut flags = TextureSearchFlags::WITH_UPSCALE;

    if discard {
        flags |= TextureSearchFlags::DISCARD_DATA;
    }

    let cpu_va = memory_manager.translate(info.gpu_address);
    if cpu_va == crate::memory::PTE_UNMAPPED {
        return None;
    }
    if let Some(existing) =
        texture_cache.find_matching_texture_fast(cpu_va, &info, flags, memory_manager)
    {
        if discard {
            existing.discard_data();
        } else {
            existing.synchronize_memory();
        }
        lift_render_target(texture_cache, &existing, frame);
        return Some(existing);
    }
    let size_info = info.calculate_size_info(layer_size);
    let map_stamp =
        memory_manager.snapshot_va_mapping_stamp(info.gpu_address, size_info.total_size as u64);
    let range = memory_manager.get_physical_regions(info.gpu_address, size_info.total_size as u64);

    let texture =
        texture_cache.find_or_create_texture(cpu_va, info, flags, Some(range), layer_size)?;
    if texture.info().gpu_address == info.gpu_address && !texture.changed_mapping() {
        texture.set_va_mapping_stamp(map_stamp);
    }
    if !discard {
        texture.synchronize_memory();
    }
    Some(texture)
}

/// Finds or creates the texture for the depth-stencil render target. Mirrors
/// the C# `TextureCache.FindOrCreateTexture(MemoryManager,
/// RtDepthStencilState, Size3D, ...)` overload.
#[allow(clippy::too_many_arguments)]
fn find_or_create_rt_depth_stencil<R: Renderer + 'static>(
    texture_cache: &mut TextureCache<R>,
    memory_manager: &MemoryManager,
    ds_regs: &RtDepthStencilRegisters,
    layered: bool,
    fixed_layer: i32,
    discard: bool,
    samples_in_x: i32,
    samples_in_y: i32,
    size_hint_width: i32,
    frame: u64,
) -> Option<Arc<Texture<R>>> {
    let format_raw = ds_regs.format_raw;
    let memory_layout = crate::engine::types::MemoryLayout {
        packed: ds_regs.memory_layout,
    };
    let ds_layer_size = ds_regs.layer_size;
    let size = ds_regs.size;

    let gob_blocks_in_y = memory_layout.unpack_gob_blocks_in_y() as i32;
    let gob_blocks_in_z = memory_layout.unpack_gob_blocks_in_z() as i32;

    let ds_is_layered = size.unpack_is_layered();
    let layered = layered && ds_is_layered;

    let target = if (samples_in_x | samples_in_y) != 1 {
        if i32::from(size.depth) > 1 && layered {
            Target::Texture2DMultisampleArray
        } else {
            Target::Texture2DMultisample
        }
    } else if i32::from(size.depth) > 1 && layered {
        Target::Texture2DArray
    } else {
        Target::Texture2D
    };

    let format_info = zeta_format_info(format_raw);
    let layer_size = ds_layer_size * 4;

    let (gpu_address, depth_or_layers) = depth_stencil_target_slice(ds_regs, layered, fixed_layer);

    let info = TextureInfo {
        gpu_address,
        width: get_minimum_width_in_gob(
            size.width,
            size_hint_width,
            i32::from(format_info.bytes_per_pixel),
            false,
        ),
        height: size.height,
        depth_or_layers,
        levels: 1,
        samples_in_x,
        samples_in_y,
        stride: 0,
        is_linear: false,
        gob_blocks_in_y,
        gob_blocks_in_z,
        gob_blocks_in_tile_x: 1,
        ampere_gob: texture_cache.is_ampere(),
        target,
        format_info,
        ..TextureInfo::default()
    };

    let mut flags = TextureSearchFlags::WITH_UPSCALE;

    if discard {
        flags |= TextureSearchFlags::DISCARD_DATA;
    }

    let cpu_va = memory_manager.translate(info.gpu_address);
    if cpu_va == crate::memory::PTE_UNMAPPED {
        return None;
    }
    if let Some(existing) =
        texture_cache.find_matching_texture_fast(cpu_va, &info, flags, memory_manager)
    {
        if discard {
            existing.discard_data();
        } else {
            existing.synchronize_memory();
        }
        lift_render_target(texture_cache, &existing, frame);
        return Some(existing);
    }
    let size_info = info.calculate_size_info(layer_size);
    let map_stamp =
        memory_manager.snapshot_va_mapping_stamp(info.gpu_address, size_info.total_size as u64);
    let range = memory_manager.get_physical_regions(info.gpu_address, size_info.total_size as u64);

    let texture =
        texture_cache.find_or_create_texture(cpu_va, info, flags, Some(range), layer_size)?;
    if texture.info().gpu_address == info.gpu_address && !texture.changed_mapping() {
        texture.set_va_mapping_stamp(map_stamp);
    }
    if !discard {
        texture.synchronize_memory();
    }
    Some(texture)
}

// ---------------------------------------------------------------------------
// Raw register -> GAL enum conversion
// ---------------------------------------------------------------------------
//
// The guest writes GL/Vulkan-style discriminants into these registers; C#
// forwards the raw value on its open enums and lets the host backend's
// conversion switch handle anything unknown. Rust enums cannot carry unknown
// discriminants, so each converter maps the known values exactly and falls
// back to the documented default for anything else (the same value the C#
// backend's conversion default arm would effectively produce). The fallbacks
// are only reachable for register values no real guest driver writes.

/// Converts a raw `CompareOp` register value. Unknown values fall back to
/// `Always` (pass-through comparison).
const fn compare_op_from_raw(raw: u32) -> CompareOp {
    match raw {
        1 => CompareOp::Never,
        2 => CompareOp::Less,
        3 => CompareOp::Equal,
        4 => CompareOp::LessOrEqual,
        5 => CompareOp::Greater,
        6 => CompareOp::NotEqual,
        7 => CompareOp::GreaterOrEqual,
        8 => CompareOp::Always,
        0x200 => CompareOp::NeverGl,
        0x201 => CompareOp::LessGl,
        0x202 => CompareOp::EqualGl,
        0x203 => CompareOp::LessOrEqualGl,
        0x204 => CompareOp::GreaterGl,
        0x205 => CompareOp::NotEqualGl,
        0x206 => CompareOp::GreaterOrEqualGl,
        0x207 => CompareOp::AlwaysGl,
        _ => CompareOp::Always,
    }
}

/// Converts a raw `StencilOp` register value. Unknown values fall back to
/// `Keep` (no-op stencil operation). Raw `0` is the valid `ZeroGl` value.
const fn stencil_op_from_raw(raw: u32) -> StencilOp {
    match raw {
        0 => StencilOp::ZeroGl,
        1 => StencilOp::Keep,
        2 => StencilOp::Zero,
        3 => StencilOp::Replace,
        4 => StencilOp::IncrementAndClamp,
        5 => StencilOp::DecrementAndClamp,
        6 => StencilOp::Invert,
        7 => StencilOp::IncrementAndWrap,
        8 => StencilOp::DecrementAndWrap,
        0x150a => StencilOp::InvertGl,
        0x1e00 => StencilOp::KeepGl,
        0x1e01 => StencilOp::ReplaceGl,
        0x1e02 => StencilOp::IncrementAndClampGl,
        0x1e03 => StencilOp::DecrementAndClampGl,
        0x8507 => StencilOp::IncrementAndWrapGl,
        0x8508 => StencilOp::DecrementAndWrapGl,
        _ => StencilOp::Keep,
    }
}

/// Converts a raw `BlendFactor` register value. Unknown values fall back to
/// `One` (blend disabled targets never observe the value).
const fn blend_factor_from_raw(raw: u32) -> BlendFactor {
    match raw {
        1 => BlendFactor::Zero,
        2 => BlendFactor::One,
        3 => BlendFactor::SrcColor,
        4 => BlendFactor::OneMinusSrcColor,
        5 => BlendFactor::SrcAlpha,
        6 => BlendFactor::OneMinusSrcAlpha,
        7 => BlendFactor::DstAlpha,
        8 => BlendFactor::OneMinusDstAlpha,
        9 => BlendFactor::DstColor,
        10 => BlendFactor::OneMinusDstColor,
        11 => BlendFactor::SrcAlphaSaturate,
        0x10 => BlendFactor::Src1Color,
        0x11 => BlendFactor::OneMinusSrc1Color,
        0x12 => BlendFactor::Src1Alpha,
        0x13 => BlendFactor::OneMinusSrc1Alpha,
        0xc001 => BlendFactor::ConstantColor,
        0xc002 => BlendFactor::OneMinusConstantColor,
        0xc003 => BlendFactor::ConstantAlpha,
        0xc004 => BlendFactor::OneMinusConstantAlpha,
        0x4000 => BlendFactor::ZeroGl,
        0x4001 => BlendFactor::OneGl,
        0x4300 => BlendFactor::SrcColorGl,
        0x4301 => BlendFactor::OneMinusSrcColorGl,
        0x4302 => BlendFactor::SrcAlphaGl,
        0x4303 => BlendFactor::OneMinusSrcAlphaGl,
        0x4304 => BlendFactor::DstAlphaGl,
        0x4305 => BlendFactor::OneMinusDstAlphaGl,
        0x4306 => BlendFactor::DstColorGl,
        0x4307 => BlendFactor::OneMinusDstColorGl,
        0x4308 => BlendFactor::SrcAlphaSaturateGl,
        0xc900 => BlendFactor::Src1ColorGl,
        0xc901 => BlendFactor::OneMinusSrc1ColorGl,
        0xc902 => BlendFactor::Src1AlphaGl,
        0xc903 => BlendFactor::OneMinusSrc1AlphaGl,
        _ => BlendFactor::One,
    }
}

/// Converts a raw `BlendOp` register value. Unknown values fall back to `Add`.
const fn blend_op_from_raw(raw: u32) -> BlendOp {
    match raw {
        1 => BlendOp::Add,
        2 => BlendOp::Subtract,
        3 => BlendOp::ReverseSubtract,
        4 => BlendOp::Minimum,
        5 => BlendOp::Maximum,
        0x8006 => BlendOp::AddGl,
        0x8007 => BlendOp::MinimumGl,
        0x8008 => BlendOp::MaximumGl,
        0x800a => BlendOp::SubtractGl,
        0x800b => BlendOp::ReverseSubtractGl,
        _ => BlendOp::Add,
    }
}

/// Converts a raw `LogicalOp` register value. Unknown values fall back to
/// `Copy` (the GL default logic op).
const fn logical_op_from_raw(raw: u32) -> LogicalOp {
    match raw {
        0x1500 => LogicalOp::Clear,
        0x1501 => LogicalOp::And,
        0x1502 => LogicalOp::AndReverse,
        0x1504 => LogicalOp::AndInverted,
        0x1505 => LogicalOp::Noop,
        0x1506 => LogicalOp::Xor,
        0x1507 => LogicalOp::Or,
        0x1508 => LogicalOp::Nor,
        0x1509 => LogicalOp::Equiv,
        0x150A => LogicalOp::Invert,
        0x150B => LogicalOp::OrReverse,
        0x150C => LogicalOp::CopyInverted,
        0x150D => LogicalOp::OrInverted,
        0x150E => LogicalOp::Nand,
        0x150F => LogicalOp::Set,
        _ => LogicalOp::Copy,
    }
}

/// Converts a raw `FrontFace` register value. Unknown values fall back to
/// `CounterClockwise` (the GL default).
const fn front_face_from_raw(raw: u32) -> FrontFace {
    match raw {
        0x900 => FrontFace::Clockwise,
        _ => FrontFace::CounterClockwise,
    }
}

/// Converts a raw `Face` register value. Unknown values fall back to `Back`
/// (the GL default cull face).
const fn face_from_raw(raw: u32) -> Face {
    match raw {
        0x404 => Face::Front,
        0x408 => Face::FrontAndBack,
        _ => Face::Back,
    }
}

/// Converts a raw `PolygonMode` register value. Unknown values fall back to
/// `Fill` (the GL default).
const fn polygon_mode_from_raw(raw: u32) -> PolygonMode {
    match raw {
        0x1b00 => PolygonMode::Point,
        0x1b01 => PolygonMode::Line,
        _ => PolygonMode::Fill,
    }
}

/// Converts a raw `IndexType` register value. Unknown values fall back to
/// `UByte`, matching the size arithmetic of the C# switch default.
const fn index_type_from_raw(raw: u32) -> IndexType {
    match raw {
        1 => IndexType::UShort,
        2 => IndexType::UInt,
        _ => IndexType::UByte,
    }
}

// ---------------------------------------------------------------------------
// Pipeline state default
// ---------------------------------------------------------------------------

/// The initial pipeline-state mirror. C# zero-initializes the struct
/// (`default(ProgramPipelineState)`); Rust enums have no zero value, so the
/// enum-typed fields start at their C#-backend-default equivalents. Every
/// field is overwritten by the first full state update before it is consumed.
pub(crate) fn default_pipeline_state() -> ProgramPipelineState {
    let blend = BlendDescriptor {
        enable: false,
        blend_constant: ColorF::new(0.0, 0.0, 0.0, 0.0),
        color_op: BlendOp::Add,
        color_src_factor: BlendFactor::One,
        color_dst_factor: BlendFactor::Zero,
        alpha_op: BlendOp::Add,
        alpha_src_factor: BlendFactor::One,
        alpha_dst_factor: BlendFactor::Zero,
    };

    let attrib = VertexAttribDescriptor {
        buffer_index: 0,
        offset: 0,
        is_zero: false,
        format: Format::R32G32B32A32Float,
    };

    let buffer = BufferPipelineDescriptor {
        enable: false,
        stride: 0,
        divisor: 0,
    };

    let stencil = StencilTestDescriptor {
        test_enable: false,
        front_func: CompareOp::Always,
        front_s_fail: StencilOp::Keep,
        front_dp_pass: StencilOp::Keep,
        front_dp_fail: StencilOp::Keep,
        front_func_ref: 0,
        front_func_mask: 0,
        front_mask: 0,
        back_func: CompareOp::Always,
        back_s_fail: StencilOp::Keep,
        back_dp_pass: StencilOp::Keep,
        back_dp_fail: StencilOp::Keep,
        back_func_ref: 0,
        back_func_mask: 0,
        back_mask: 0,
    };

    ProgramPipelineState {
        samples_count: 0,
        attachment_enable: [false; 8],
        attachment_formats: [Format::R8G8B8A8Unorm; 8],
        depth_stencil_enable: false,
        depth_stencil_format: Format::D24UnormS8Uint,
        logic_op_enable: false,
        logic_op: LogicalOp::Copy,
        blend_descriptors: [blend; 8],
        color_write_mask: [0; 8],
        vertex_attrib_count: 0,
        vertex_attribs: [attrib; 32],
        vertex_buffer_count: 0,
        vertex_buffers: [buffer; 32],
        depth_test: DepthTestDescriptor {
            test_enable: false,
            write_enable: false,
            func: CompareOp::Always,
        },
        stencil_test: stencil,
        front_face: FrontFace::CounterClockwise,
        cull_mode: Face::Back,
        cull_enable: false,
        bias_enable: PolygonModeMask::empty(),
        line_width: 0.0,
        depth_clamp_enable: false,
        rasterizer_discard: false,
        topology: ryujinx_graphics_gal::PrimitiveTopology::Points,
        primitive_restart_enable: false,
        patch_control_points: 0,
        depth_mode: DepthMode::MinusOneToOne,
    }
}

// ===========================================================================
// Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::test_utils::MockRenderer;
    use crate::engine::threed::state_gal_structs::{
        BlendState as BlendStateRegs, BlendStateCommon as BlendCommonRegs,
        FaceState as FaceStateRegs, IndexBufferState as IndexBufferRegs,
        StencilBackTestState as StencilBackRegs, StencilTestState as StencilTestRegs,
    };
    use crate::graphics_config::GraphicsConfig;
    use crate::image::texture_bindings_manager::tests::bind_recording::{
        HostStateOp, RecordingRenderer,
    };
    use crate::memory::PteKind;
    use crate::memory::buffer::tests_support::make_test_deps;
    use ryujinx_common::configuration::DirtyHacks;

    /// Everything a state update needs, owned by the test.
    struct Fx<R: Renderer + 'static = MockRenderer> {
        ctx: Arc<GpuContext<R>>,
        phys: Arc<crate::memory::PhysicalMemory>,
        mm: Arc<MemoryManager>,
        bm: BufferManager,
        bc: BufferCache,
        tm: TextureManager<R>,
        tc: TextureCache<R>,
        tpc: TexturePoolCache<R>,
        spc: SamplerPoolCache<R>,
        sc: ShaderCache<R>,
        sbu: SupportBufferUpdater,
        spec: SpecializationStateUpdater<R>,
        blend: AdvancedBlendManager,
        state: State,
        draw: DrawState,
        updater: StateUpdater<R>,
        guest_writes: GuestWriteJournal,
    }

    fn make_fx() -> Fx {
        make_fx_with_config(GraphicsConfig::default())
    }

    fn make_fx_with_config(config: GraphicsConfig) -> Fx {
        let ctx = Arc::new(GpuContext::new(MockRenderer, config, DirtyHacks::default()));
        let (buffer_renderer, phys, buffer_ctx) = make_test_deps(0x100000);
        let bc = BufferCache::new(buffer_renderer, Arc::clone(&phys), buffer_ctx);
        make_fx_with(ctx, Arc::new(MockRenderer), phys, bc)
    }

    fn make_fx_async_skip_draw() -> Fx {
        let config = GraphicsConfig {
            skip_draw_while_compiling: true,
            ..GraphicsConfig::default()
        };
        make_fx_with_config(config)
    }

    /// Like [`make_fx`], for any renderer.
    fn make_fx_with<R: Renderer + 'static>(
        ctx: Arc<GpuContext<R>>,
        cache_renderer: Arc<R>,
        phys: Arc<crate::memory::PhysicalMemory>,
        bc: BufferCache,
    ) -> Fx<R>
    where
        R::Program: 'static,
    {
        ctx.set_gpu_thread();
        let mm = Arc::new(MemoryManager::new(Box::new(Arc::clone(&phys))));

        Fx {
            tm: TextureManager::new(),
            tc: TextureCache::new(Arc::clone(&ctx), Arc::clone(&phys)),
            tpc: TexturePoolCache::new(Arc::clone(&ctx)),
            spc: SamplerPoolCache::new(Arc::clone(&ctx)),
            sc: ShaderCache::new(Arc::clone(&ctx), cache_renderer),
            sbu: SupportBufferUpdater::new(),
            spec: SpecializationStateUpdater::new(Arc::clone(&ctx)),
            blend: AdvancedBlendManager::new(),
            state: State::new(),
            draw: DrawState::new(),
            updater: StateUpdater::new(),
            bm: BufferManager::new(),
            guest_writes: GuestWriteJournal::default(),
            ctx,
            phys,
            mm,
            bc,
        }
    }

    /// Builds a [`StateUpdaterDeps`] borrowing the fixture's fields.
    macro_rules! deps {
        ($fx:ident) => {
            StateUpdaterDeps {
                context: &$fx.ctx,
                memory_manager: &$fx.mm,
                physical_memory: &$fx.phys,
                buffer_manager: &mut $fx.bm,
                buffer_cache: &mut $fx.bc,
                texture_manager: &mut $fx.tm,
                texture_cache: &mut $fx.tc,
                texture_pool_cache: &mut $fx.tpc,
                sampler_pool_cache: &mut $fx.spc,
                shader_cache: &mut $fx.sc,
                support_buffer_updater: &mut $fx.sbu,
                guest_writes: &$fx.guest_writes,
            }
        };
    }

    /// Like [`make_fx`], with a renderer that records the state that is set.
    fn make_recording_fx() -> Fx<RecordingRenderer> {
        let ctx = Arc::new(GpuContext::new(
            RecordingRenderer::new(),
            GraphicsConfig::default(),
            DirtyHacks::default(),
        ));
        let (buffer_renderer, phys, buffer_ctx) = make_test_deps(0x100000);
        let bc = BufferCache::new(buffer_renderer, Arc::clone(&phys), buffer_ctx);
        let cache_renderer = ctx.renderer_arc();
        make_fx_with(ctx, cache_renderer, phys, bc)
    }

    /// Updates `group`, and returns the state that the host got from that.
    fn host_ops_of_group(fx: &mut Fx<RecordingRenderer>, group: usize) -> Vec<HostStateOp> {
        let _ = fx.ctx.renderer().take_state_ops();
        run_group(fx, group);
        fx.ctx.renderer().take_state_ops()
    }

    /// Force-dirties `group` and dispatches it through `update_mask`.
    fn run_group<R: Renderer + 'static>(fx: &mut Fx<R>, group: usize) {
        fx.updater.force_dirty(group);
        let mut deps = deps!(fx);
        fx.updater.update_mask(
            1 << group,
            &fx.state,
            &mut fx.draw,
            &mut fx.spec,
            &fx.blend,
            &mut deps,
        );
    }

    /// Runs the full `Update()` flow.
    fn run_update(fx: &mut Fx) {
        let mut deps = deps!(fx);
        fx.updater
            .update(&fx.state, &mut fx.draw, &mut fx.spec, &fx.blend, &mut deps);
    }

    fn wr(state: &mut State, offset: usize, value: u32) {
        state.write(i32::try_from(offset).unwrap(), value as i32);
    }

    fn wrf(state: &mut State, offset: usize, value: f32) {
        wr(state, offset, value.to_bits());
    }

    /// Packs two 16-bit register halves (low | high << 16).
    const fn pack_u16x2(low: u16, high: u16) -> u32 {
        ((high as u32) << 16) | low as u32
    }

    // -----------------------------------------------------------------------
    // Tracker registration
    // -----------------------------------------------------------------------

    #[test]
    fn group_registration_order_matches_the_csharp_constructor() {
        // One representative register per group, in C# registration order.
        let cases: [(usize, usize); STATE_GROUP_COUNT] = [
            (offset_of!(ThreedClassState, vertex_buffer_draw_state), 0),
            (offset_of!(ThreedClassState, vertex_attrib_state), 1),
            (offset_of!(ThreedClassState, blend_ucode_enable), 2),
            (offset_of!(ThreedClassState, face_state), 3),
            (offset_of!(ThreedClassState, stencil_back_masks), 4),
            (offset_of!(ThreedClassState, depth_test_enable), 5),
            (offset_of!(ThreedClassState, tess_mode), 6),
            (offset_of!(ThreedClassState, viewport_transform), 7),
            (offset_of!(ThreedClassState, logic_op_state), 8),
            (offset_of!(ThreedClassState, view_volume_clip_control), 9),
            (offset_of!(ThreedClassState, polygon_mode_front), 10),
            (offset_of!(ThreedClassState, depth_bias_state), 11),
            (offset_of!(ThreedClassState, primitive_restart_state), 12),
            (offset_of!(ThreedClassState, line_width_smooth), 13),
            (offset_of!(ThreedClassState, rt_color_mask_shared), 14),
            (offset_of!(ThreedClassState, rasterize_enable), 15),
            (offset_of!(ThreedClassState, scissor_state), 16),
            (offset_of!(ThreedClassState, tf_buffer_state), 17),
            (offset_of!(ThreedClassState, clip_distance_enable), 18),
            (offset_of!(ThreedClassState, alpha_test_enable), 19),
            (offset_of!(ThreedClassState, sampler_pool_state), 20),
            (offset_of!(ThreedClassState, texture_pool_state), 21),
            (offset_of!(ThreedClassState, point_size), 22),
            (offset_of!(ThreedClassState, index_buffer_state), 23),
            (
                offset_of!(ThreedClassState, alpha_to_coverage_dither_enable),
                24,
            ),
            (offset_of!(ThreedClassState, early_z_force), 25),
            (offset_of!(ThreedClassState, shader_base_address), 26),
            (offset_of!(ThreedClassState, rt_color_state), 27),
        ];

        for (offset, expected_group) in cases {
            let mut updater = StateUpdater::<MockRenderer>::new();
            updater.set_dirty(i32::try_from(offset).unwrap());

            for group in 0..STATE_GROUP_COUNT {
                assert_eq!(
                    updater.is_group_dirty(group),
                    group == expected_group,
                    "register offset {offset:#x} should dirty exactly group {expected_group}, \
                     but group {group} dirtiness diverged",
                );
            }
        }

        // The published constants match the registration order.
        assert_eq!(VERTEX_BUFFER_STATE_INDEX, 0);
        assert_eq!(BLEND_STATE_INDEX, 2);
        assert_eq!(PRIMITIVE_RESTART_STATE_INDEX, 12);
        assert_eq!(RT_COLOR_MASK_INDEX, 14);
        assert_eq!(RASTERIZER_STATE_INDEX, 15);
        assert_eq!(SCISSOR_STATE_INDEX, 16);
        assert_eq!(INDEX_BUFFER_STATE_INDEX, 23);
        assert_eq!(SHADER_STATE_INDEX, 26);
        assert_eq!(RENDER_TARGET_STATE_INDEX, 27);
    }

    // -----------------------------------------------------------------------
    // State that the host already has
    // -----------------------------------------------------------------------

    /// Groups whose state is only sent when it differs.
    const DIFFED_GROUPS: [usize; 8] = [
        BLEND_STATE_INDEX,
        3,
        4,
        5,
        7,
        RT_COLOR_MASK_INDEX,
        SCISSOR_STATE_INDEX,
        18,
    ];

    #[test]
    fn update_blend_state_emits_only_changed_rt_slots() {
        fn slots(ops: &[HostStateOp]) -> Vec<i32> {
            let slot = |op: &HostStateOp| match op {
                HostStateOp::Blend(index, _) => *index,
                _ => panic!("unexpected {op:?}"),
            };
            ops.iter().map(slot).collect()
        }

        const ENABLE: usize = offset_of!(ThreedClassState, blend_enable);
        const CONSTANT: usize = offset_of!(ThreedClassState, blend_constant);
        let all: Vec<i32> = (0..TOTAL_RENDER_TARGETS as i32).collect();

        for independent in [0, 1] {
            let mut fx = make_recording_fx();
            let offset = offset_of!(ThreedClassState, blend_independent);
            wr(&mut fx.state, offset, independent);

            let ops = host_ops_of_group(&mut fx, BLEND_STATE_INDEX);
            assert_eq!(slots(&ops), all);
            assert_eq!(host_ops_of_group(&mut fx, BLEND_STATE_INDEX), []);

            wr(&mut fx.state, ENABLE + 2 * 4, 1);
            wr(&mut fx.state, ENABLE + 5 * 4, 1);
            let ops = host_ops_of_group(&mut fx, BLEND_STATE_INDEX);
            assert_eq!(slots(&ops), [2, 5]);
            for op in ops {
                assert!(matches!(op, HostStateOp::Blend(_, blend) if blend.enable));
            }
            assert_eq!(host_ops_of_group(&mut fx, BLEND_STATE_INDEX), []);

            // All of them have the constant, which is compared by its bits.
            wrf(&mut fx.state, CONSTANT, -0.0);
            let ops = host_ops_of_group(&mut fx, BLEND_STATE_INDEX);
            assert_eq!(slots(&ops), all);
            wrf(&mut fx.state, CONSTANT, f32::NAN);
            let ops = host_ops_of_group(&mut fx, BLEND_STATE_INDEX);
            assert_eq!(slots(&ops), all);
            assert_eq!(host_ops_of_group(&mut fx, BLEND_STATE_INDEX), []);
        }
    }

    #[test]
    fn update_viewport_transform_emits_depth_mode_once_and_skips_unchanged_viewports() {
        const TRANSFORM: usize = offset_of!(ThreedClassState, viewport_transform);
        let is_viewports = |op: &HostStateOp| matches!(op, HostStateOp::Viewports(_));
        let is_depth_mode = |op: &HostStateOp| matches!(op, HostStateOp::DepthMode(_));

        let mut fx = make_recording_fx();
        let offset = offset_of!(ThreedClassState, viewport_transform_enable);
        wr(&mut fx.state, offset, 1);
        for (offset, value) in [
            (offset_of!(ViewportTransform, scale_x), 640.0),
            (offset_of!(ViewportTransform, scale_y), 360.0),
            (offset_of!(ViewportTransform, translate_x), 640.0),
            (offset_of!(ViewportTransform, translate_y), 360.0),
        ] {
            wrf(&mut fx.state, TRANSFORM + offset, value);
        }

        let ops = host_ops_of_group(&mut fx, 7);
        assert_eq!(ops.iter().filter(|op| is_depth_mode(op)).count(), 1);
        assert_eq!(ops.iter().filter(|op| is_viewports(op)).count(), 1);
        assert_eq!(host_ops_of_group(&mut fx, 7), []);

        // Only the viewports, even if it is not the first one that differs.
        let second = TRANSFORM + size_of::<ViewportTransform>();
        let offset = second + offset_of!(ViewportTransform, scale_x);
        wrf(&mut fx.state, offset, 100.0);
        let ops = host_ops_of_group(&mut fx, 7);
        assert_eq!(ops.len(), 1, "{ops:?}");
        assert!(is_viewports(&ops[0]));

        // Only the depth mode.
        let previous = fx.updater.pipeline_state().depth_mode;
        let offset = offset_of!(ThreedClassState, depth_mode);
        let value = fx.state.field::<u32>(offset);
        wr(&mut fx.state, offset, value ^ 1);
        let mode = get_depth_mode(&fx.state);
        assert_ne!(mode, previous);
        let ops = host_ops_of_group(&mut fx, 7);
        assert_eq!(ops, [HostStateOp::DepthMode(mode)]);
        assert_eq!(fx.updater.pipeline_state().depth_mode, mode);
        assert_eq!(host_ops_of_group(&mut fx, 7), []);
    }

    #[test]
    fn update_user_clip_state_skips_unchanged_zero_mask() {
        const ENABLE: usize = offset_of!(ThreedClassState, clip_distance_enable);
        let clip = HostStateOp::UserClipDistance;

        // What the host has is not known at first.
        let mut fx = make_recording_fx();
        let ops = host_ops_of_group(&mut fx, 18);
        assert_eq!(
            ops,
            std::array::from_fn::<_, 8, _>(|i| clip(i as i32, false))
        );
        assert_eq!(host_ops_of_group(&mut fx, 18), []);

        // The vertex shader does not write any, but a later stage may.
        assert_eq!(fx.sbu.user_clip_mask(), 0);
        wr(&mut fx.state, ENABLE, 0b1010_0001);
        assert_eq!(host_ops_of_group(&mut fx, 18), []);
        assert_eq!(fx.sbu.user_clip_mask(), 0b1010_0001);

        fx.updater.vs_clip_distances_written = 0b1000_1111;
        let ops = host_ops_of_group(&mut fx, 18);
        assert_eq!(ops, [clip(0, true), clip(7, true)]);
        assert_eq!(host_ops_of_group(&mut fx, 18), []);

        wr(&mut fx.state, ENABLE, 0b0000_0011);
        let ops = host_ops_of_group(&mut fx, 18);
        assert_eq!(ops, [clip(1, true), clip(7, false)]);
        assert_eq!(fx.sbu.user_clip_mask(), 0b0000_0011);
    }

    #[test]
    fn set_all_dirty_resets_host_synced_and_reemits_all_state() {
        let mut fx = make_recording_fx();
        let initial = DIFFED_GROUPS.map(|group| host_ops_of_group(&mut fx, group));
        for group in DIFFED_GROUPS {
            assert_eq!(host_ops_of_group(&mut fx, group), [], "group {group}");
        }

        // Another channel may have set all of it.
        fx.updater.set_all_dirty();
        assert_eq!(fx.updater.host_synced, 0);
        for (group, initial) in DIFFED_GROUPS.into_iter().zip(initial) {
            let ops = host_ops_of_group(&mut fx, group);
            assert!(!ops.is_empty(), "group {group}");
            // The front face is part of two groups.
            assert_eq!(ops, initial, "group {group}");
        }
        assert_eq!(fx.updater.host_synced, (1 << 10) - 1);
        for group in DIFFED_GROUPS {
            assert_eq!(host_ops_of_group(&mut fx, group), [], "group {group}");
        }
    }

    #[test]
    fn scissors_are_restored_after_the_clear_path_set_its_own() {
        use ryujinx_graphics_gal::BackendRenderer as _;

        let mut fx = make_recording_fx();
        let all = HostStateOp::Scissors(TOTAL_VIEWPORTS);
        assert_eq!(host_ops_of_group(&mut fx, SCISSOR_STATE_INDEX), [all]);
        assert_eq!(host_ops_of_group(&mut fx, SCISSOR_STATE_INDEX), []);

        let scissor = Rectangle::new(0, 0, 16, 16);
        fx.ctx.renderer().pipeline().set_scissors(&[scissor]);
        let mut deps = deps!(fx);
        fx.updater.update_scissor_state(&fx.state, &mut deps);
        let ops = fx.ctx.renderer().take_state_ops();
        assert_eq!(ops, [HostStateOp::Scissors(1), all]);
        assert_eq!(host_ops_of_group(&mut fx, SCISSOR_STATE_INDEX), []);
    }

    // -----------------------------------------------------------------------
    // Depth / stencil
    // -----------------------------------------------------------------------

    #[test]
    fn depth_test_descriptor_propagates_to_the_pipeline_mirror() {
        let mut fx = make_fx();

        wr(
            &mut fx.state,
            offset_of!(ThreedClassState, depth_test_enable),
            1,
        );
        wr(
            &mut fx.state,
            offset_of!(ThreedClassState, depth_write_enable),
            1,
        );
        wr(
            &mut fx.state,
            offset_of!(ThreedClassState, depth_test_func),
            0x201,
        ); // LessGl

        run_group(&mut fx, 5);

        let descriptor = fx.updater.pipeline_state().depth_test;
        assert!(descriptor.test_enable);
        assert!(descriptor.write_enable);
        assert_eq!(descriptor.func, CompareOp::LessGl);
    }

    #[test]
    fn stencil_two_sided_uses_back_registers_and_masks() {
        let mut fx = make_fx();
        const TEST: usize = offset_of!(ThreedClassState, stencil_test_state);
        const BACK: usize = offset_of!(ThreedClassState, stencil_back_test_state);
        const MASKS: usize = offset_of!(ThreedClassState, stencil_back_masks);

        wr(&mut fx.state, TEST + offset_of!(StencilTestRegs, enable), 1);
        wr(
            &mut fx.state,
            TEST + offset_of!(StencilTestRegs, front_s_fail),
            3,
        ); // Replace
        wr(
            &mut fx.state,
            TEST + offset_of!(StencilTestRegs, front_dp_fail),
            4,
        );
        wr(
            &mut fx.state,
            TEST + offset_of!(StencilTestRegs, front_dp_pass),
            5,
        );
        wr(
            &mut fx.state,
            TEST + offset_of!(StencilTestRegs, front_func),
            2,
        ); // Less
        wr(
            &mut fx.state,
            TEST + offset_of!(StencilTestRegs, front_func_ref),
            0x11,
        );
        wr(
            &mut fx.state,
            TEST + offset_of!(StencilTestRegs, front_func_mask),
            0x22,
        );
        wr(
            &mut fx.state,
            TEST + offset_of!(StencilTestRegs, front_mask),
            0x33,
        );

        wr(
            &mut fx.state,
            BACK + offset_of!(StencilBackRegs, two_sided),
            1,
        );
        wr(
            &mut fx.state,
            BACK + offset_of!(StencilBackRegs, back_s_fail),
            6,
        ); // Invert
        wr(
            &mut fx.state,
            BACK + offset_of!(StencilBackRegs, back_dp_fail),
            7,
        );
        wr(
            &mut fx.state,
            BACK + offset_of!(StencilBackRegs, back_dp_pass),
            8,
        );
        wr(
            &mut fx.state,
            BACK + offset_of!(StencilBackRegs, back_func),
            5,
        ); // Greater

        wr(
            &mut fx.state,
            MASKS + offset_of!(StencilBackMasks, func_ref),
            0x44,
        );
        wr(
            &mut fx.state,
            MASKS + offset_of!(StencilBackMasks, mask),
            0x55,
        );
        wr(
            &mut fx.state,
            MASKS + offset_of!(StencilBackMasks, func_mask),
            0x66,
        );

        run_group(&mut fx, 4);

        let descriptor = fx.updater.pipeline_state().stencil_test;
        assert!(descriptor.test_enable);
        assert_eq!(descriptor.front_func, CompareOp::Less);
        assert_eq!(descriptor.front_s_fail, StencilOp::Replace);
        assert_eq!(descriptor.front_func_ref, 0x11);
        // Two-sided: the back face comes from the back registers + masks.
        assert_eq!(descriptor.back_func, CompareOp::Greater);
        assert_eq!(descriptor.back_s_fail, StencilOp::Invert);
        assert_eq!(descriptor.back_dp_pass, StencilOp::DecrementAndWrap);
        assert_eq!(descriptor.back_dp_fail, StencilOp::IncrementAndWrap);
        assert_eq!(descriptor.back_func_ref, 0x44);
        assert_eq!(descriptor.back_func_mask, 0x66);
        assert_eq!(descriptor.back_mask, 0x55);
    }

    #[test]
    fn stencil_single_sided_mirrors_the_front_face_to_the_back() {
        let mut fx = make_fx();
        const TEST: usize = offset_of!(ThreedClassState, stencil_test_state);

        wr(&mut fx.state, TEST + offset_of!(StencilTestRegs, enable), 1);
        wr(
            &mut fx.state,
            TEST + offset_of!(StencilTestRegs, front_s_fail),
            3,
        );
        wr(
            &mut fx.state,
            TEST + offset_of!(StencilTestRegs, front_dp_fail),
            4,
        );
        wr(
            &mut fx.state,
            TEST + offset_of!(StencilTestRegs, front_dp_pass),
            5,
        );
        wr(
            &mut fx.state,
            TEST + offset_of!(StencilTestRegs, front_func),
            2,
        );
        wr(
            &mut fx.state,
            TEST + offset_of!(StencilTestRegs, front_func_ref),
            0x11,
        );
        wr(
            &mut fx.state,
            TEST + offset_of!(StencilTestRegs, front_func_mask),
            0x22,
        );
        wr(
            &mut fx.state,
            TEST + offset_of!(StencilTestRegs, front_mask),
            0x33,
        );
        // two_sided stays 0.

        run_group(&mut fx, 4);

        let descriptor = fx.updater.pipeline_state().stencil_test;
        assert_eq!(descriptor.back_func, descriptor.front_func);
        assert_eq!(descriptor.back_s_fail, descriptor.front_s_fail);
        assert_eq!(descriptor.back_dp_pass, descriptor.front_dp_pass);
        assert_eq!(descriptor.back_dp_fail, descriptor.front_dp_fail);
        assert_eq!(descriptor.back_func_ref, 0x11);
        assert_eq!(descriptor.back_func_mask, 0x22);
        assert_eq!(descriptor.back_mask, 0x33);
    }

    // -----------------------------------------------------------------------
    // Viewports
    // -----------------------------------------------------------------------

    #[test]
    fn viewport_transform_scale_translate_becomes_the_host_region() {
        let mut fx = make_fx();
        const VP: usize = offset_of!(ThreedClassState, viewport_transform);

        wr(
            &mut fx.state,
            offset_of!(ThreedClassState, viewport_transform_enable),
            1,
        );
        wrf(
            &mut fx.state,
            VP + offset_of!(ViewportTransform, scale_x),
            -100.0,
        ); // abs()
        wrf(
            &mut fx.state,
            VP + offset_of!(ViewportTransform, scale_y),
            50.0,
        );
        wrf(
            &mut fx.state,
            VP + offset_of!(ViewportTransform, scale_z),
            1.0,
        );
        wrf(
            &mut fx.state,
            VP + offset_of!(ViewportTransform, translate_x),
            100.0,
        );
        wrf(
            &mut fx.state,
            VP + offset_of!(ViewportTransform, translate_y),
            50.0,
        );
        const EXT: usize = offset_of!(ThreedClassState, viewport_extents);
        wrf(
            &mut fx.state,
            EXT + offset_of!(ViewportExtents, depth_near),
            0.25,
        );
        wrf(
            &mut fx.state,
            EXT + offset_of!(ViewportExtents, depth_far),
            0.75,
        );

        let viewports = StateUpdater::<MockRenderer>::compute_viewports(&fx.state, 1.0, true);

        let vp = viewports[0];
        assert_eq!(vp.region.x, 0.0); // 100 - |−100|
        assert_eq!(vp.region.y, 0.0); // 50 - 50
        assert_eq!(vp.region.width, 200.0);
        assert_eq!(vp.region.height, 100.0);
        assert_eq!(vp.depth_near, 0.25);
        assert_eq!(vp.depth_far, 0.75);
    }

    #[test]
    fn viewport_y_negate_flips_the_y_scale() {
        let mut fx = make_fx();
        const VP: usize = offset_of!(ThreedClassState, viewport_transform);

        wr(
            &mut fx.state,
            offset_of!(ThreedClassState, viewport_transform_enable),
            1,
        );
        wr(
            &mut fx.state,
            offset_of!(ThreedClassState, y_control),
            YControl::NEGATE_Y.bits(),
        );
        wrf(
            &mut fx.state,
            VP + offset_of!(ViewportTransform, scale_x),
            100.0,
        );
        wrf(
            &mut fx.state,
            VP + offset_of!(ViewportTransform, scale_y),
            50.0,
        );
        wrf(
            &mut fx.state,
            VP + offset_of!(ViewportTransform, translate_x),
            100.0,
        );
        wrf(
            &mut fx.state,
            VP + offset_of!(ViewportTransform, translate_y),
            50.0,
        );

        let viewports = StateUpdater::<MockRenderer>::compute_viewports(&fx.state, 1.0, true);

        // scaleY negated: y = 50 - (-50) = 100, height = -100.
        assert_eq!(viewports[0].region.y, 100.0);
        assert_eq!(viewports[0].region.height, -100.0);
    }

    #[test]
    fn viewport_negative_scale_z_swaps_depth_near_and_far() {
        let mut fx = make_fx();
        const VP: usize = offset_of!(ThreedClassState, viewport_transform);
        const EXT: usize = offset_of!(ThreedClassState, viewport_extents);

        wr(
            &mut fx.state,
            offset_of!(ThreedClassState, viewport_transform_enable),
            1,
        );
        wrf(
            &mut fx.state,
            VP + offset_of!(ViewportTransform, scale_z),
            -1.0,
        );
        wrf(
            &mut fx.state,
            EXT + offset_of!(ViewportExtents, depth_near),
            0.25,
        );
        wrf(
            &mut fx.state,
            EXT + offset_of!(ViewportExtents, depth_far),
            0.75,
        );

        let viewports = StateUpdater::<MockRenderer>::compute_viewports(&fx.state, 1.0, true);

        assert_eq!(viewports[0].depth_near, 0.75);
        assert_eq!(viewports[0].depth_far, 0.25);
    }

    #[test]
    fn viewport_disable_transform_uses_the_screen_scissor_region() {
        let mut fx = make_fx();
        const SCISSOR: usize = offset_of!(ThreedClassState, screen_scissor_state);

        // viewport_transform_enable stays 0 (disabled).
        wr(&mut fx.state, SCISSOR, pack_u16x2(0, 100)); // x = 0, width = 100
        wr(&mut fx.state, SCISSOR + 4, pack_u16x2(0, 50)); // y = 0, height = 50

        let viewports = StateUpdater::<MockRenderer>::compute_viewports(&fx.state, 2.0, true);

        for vp in &viewports {
            assert_eq!(vp.region.x, 0.0);
            assert_eq!(vp.region.y, 0.0);
            assert_eq!(vp.region.width, 200.0); // (0 + 100) * 2.0
            assert_eq!(vp.region.height, 100.0); // (0 + 50) * 2.0
            assert_eq!(vp.swizzle_x, ViewportSwizzle::PositiveX);
            assert_eq!(vp.swizzle_y, ViewportSwizzle::PositiveY);
            assert_eq!(vp.depth_near, 0.0);
            assert_eq!(vp.depth_far, 1.0);
        }
    }

    // -----------------------------------------------------------------------
    // Scissors
    // -----------------------------------------------------------------------

    #[test]
    fn scissor_enable_produces_the_guest_rectangle() {
        let mut fx = make_fx();
        const SCISSOR: usize = offset_of!(ThreedClassState, scissor_state);

        wr(&mut fx.state, SCISSOR + offset_of!(ScissorState, enable), 1);
        wr(&mut fx.state, SCISSOR + 4, pack_u16x2(10, 110)); // x1 = 10, x2 = 110
        wr(&mut fx.state, SCISSOR + 8, pack_u16x2(20, 120)); // y1 = 20, y2 = 120

        let regions = StateUpdater::<MockRenderer>::compute_scissors(&fx.state, 1.0);

        assert_eq!(regions[0], Rectangle::new(10, 20, 100, 100));
        // Disabled slots use the full range.
        assert_eq!(regions[1], Rectangle::new(0, 0, 0xffff, 0xffff));
    }

    #[test]
    fn scissor_y_negate_flips_and_clamps_against_the_screen_scissor() {
        let mut fx = make_fx();
        const SCISSOR: usize = offset_of!(ThreedClassState, scissor_state);
        const SCREEN: usize = offset_of!(ThreedClassState, screen_scissor_state);

        wr(
            &mut fx.state,
            offset_of!(ThreedClassState, y_control),
            YControl::NEGATE_Y.bits(),
        );
        wr(&mut fx.state, SCREEN + 4, pack_u16x2(0, 200)); // screen height = 200

        wr(&mut fx.state, SCISSOR + offset_of!(ScissorState, enable), 1);
        wr(&mut fx.state, SCISSOR + 4, pack_u16x2(10, 110));
        wr(&mut fx.state, SCISSOR + 8, pack_u16x2(20, 120)); // y = 20, height = 100

        let regions = StateUpdater::<MockRenderer>::compute_scissors(&fx.state, 1.0);
        // y = 200 - 100 - 20 = 80.
        assert_eq!(regions[0], Rectangle::new(10, 80, 100, 100));

        // A rectangle that flips below zero is clamped to y = 0.
        wr(&mut fx.state, SCISSOR + 8, pack_u16x2(150, 250)); // y = 150, height = 100
        let regions = StateUpdater::<MockRenderer>::compute_scissors(&fx.state, 1.0);
        // y = 200 - 100 - 150 = -50 -> height 50, y 0.
        assert_eq!(regions[0], Rectangle::new(10, 0, 100, 50));
    }

    #[test]
    fn scissor_render_target_scale_scales_and_ceils() {
        let mut fx = make_fx();
        const SCISSOR: usize = offset_of!(ThreedClassState, scissor_state);

        wr(&mut fx.state, SCISSOR + offset_of!(ScissorState, enable), 1);
        wr(&mut fx.state, SCISSOR + 4, pack_u16x2(3, 8)); // x1 = 3, x2 = 8 -> width 5
        wr(&mut fx.state, SCISSOR + 8, pack_u16x2(1, 4)); // y1 = 1, y2 = 4 -> height 3

        let regions = StateUpdater::<MockRenderer>::compute_scissors(&fx.state, 1.5);
        // x = (3 * 1.5) as int = 4, y = 1, width = ceil(7.5) = 8, height = ceil(4.5) = 5.
        assert_eq!(regions[0], Rectangle::new(4, 1, 8, 5));
    }

    // -----------------------------------------------------------------------
    // Blend
    // -----------------------------------------------------------------------

    #[test]
    fn blend_independent_reads_per_target_registers_and_filters_no_alpha() {
        let mut fx = make_fx();
        const BLEND0: usize = offset_of!(ThreedClassState, blend_state);

        wr(
            &mut fx.state,
            offset_of!(ThreedClassState, blend_independent),
            1,
        );
        wr(&mut fx.state, offset_of!(ThreedClassState, blend_enable), 1); // target 0
        wr(
            &mut fx.state,
            BLEND0 + offset_of!(BlendStateRegs, color_op),
            1,
        ); // Add
        wr(
            &mut fx.state,
            BLEND0 + offset_of!(BlendStateRegs, color_src_factor),
            7,
        ); // DstAlpha
        wr(
            &mut fx.state,
            BLEND0 + offset_of!(BlendStateRegs, color_dst_factor),
            8,
        ); // OneMinusDstAlpha
        wr(
            &mut fx.state,
            BLEND0 + offset_of!(BlendStateRegs, alpha_op),
            1,
        );
        wr(
            &mut fx.state,
            BLEND0 + offset_of!(BlendStateRegs, alpha_src_factor),
            2,
        ); // One
        wr(
            &mut fx.state,
            BLEND0 + offset_of!(BlendStateRegs, alpha_dst_factor),
            1,
        ); // Zero

        // Target 0 uses an RGBX format (R8G8B8X8Unorm = 0xf9): destination
        // alpha factors must be rewritten to constants.
        wr(
            &mut fx.state,
            offset_of!(ThreedClassState, rt_color_state) + offset_of!(RtColorState, format),
            0xf9,
        );

        run_group(&mut fx, BLEND_STATE_INDEX);

        let descriptor = fx.updater.pipeline_state().blend_descriptors[0];
        assert!(descriptor.enable);
        assert_eq!(descriptor.color_op, BlendOp::Add);
        assert_eq!(descriptor.color_src_factor, BlendFactor::One); // DstAlpha rewritten
        assert_eq!(descriptor.color_dst_factor, BlendFactor::Zero); // OneMinusDstAlpha rewritten
        assert_eq!(descriptor.alpha_src_factor, BlendFactor::One);
        assert_eq!(descriptor.alpha_dst_factor, BlendFactor::Zero);

        // Target 1 was not enabled.
        assert!(!fx.updater.pipeline_state().blend_descriptors[1].enable);
    }

    #[test]
    fn blend_common_replicates_one_descriptor_across_all_targets() {
        let mut fx = make_fx();
        const COMMON: usize = offset_of!(ThreedClassState, blend_state_common);

        // blend_independent stays 0; enable all targets except target 1 to verify
        // shared equations honor per-RT `blend_enable[index]`.
        for index in 0..TOTAL_RENDER_TARGETS {
            wr(
                &mut fx.state,
                offset_of!(ThreedClassState, blend_enable) + index * 4,
                u32::from(index != 1),
            );
        }
        wr(
            &mut fx.state,
            COMMON + offset_of!(BlendCommonRegs, color_op),
            2,
        ); // Subtract
        wr(
            &mut fx.state,
            COMMON + offset_of!(BlendCommonRegs, color_src_factor),
            5,
        ); // SrcAlpha
        wr(
            &mut fx.state,
            COMMON + offset_of!(BlendCommonRegs, color_dst_factor),
            6,
        ); // OneMinusSrcAlpha
        wr(
            &mut fx.state,
            COMMON + offset_of!(BlendCommonRegs, alpha_op),
            1,
        );
        wr(
            &mut fx.state,
            COMMON + offset_of!(BlendCommonRegs, alpha_src_factor),
            2,
        );
        wr(
            &mut fx.state,
            COMMON + offset_of!(BlendCommonRegs, alpha_dst_factor),
            1,
        );

        run_group(&mut fx, BLEND_STATE_INDEX);

        for index in 0..TOTAL_RENDER_TARGETS {
            let descriptor = fx.updater.pipeline_state().blend_descriptors[index];
            assert_eq!(descriptor.enable, index != 1, "target {index}");
            assert_eq!(descriptor.color_op, BlendOp::Subtract);
            assert_eq!(descriptor.color_src_factor, BlendFactor::SrcAlpha);
            assert_eq!(descriptor.color_dst_factor, BlendFactor::OneMinusSrcAlpha);
            // `separate_alpha == 0` -> alpha factors mirror RGB factors.
            assert_eq!(descriptor.alpha_op, BlendOp::Subtract);
            assert_eq!(descriptor.alpha_src_factor, BlendFactor::SrcAlpha);
            assert_eq!(descriptor.alpha_dst_factor, BlendFactor::OneMinusSrcAlpha);
        }
    }

    // -----------------------------------------------------------------------
    // Vertex attributes
    // -----------------------------------------------------------------------

    #[test]
    fn vertex_attrib_disabled_buffer_becomes_a_dummy_attribute() {
        let mut fx = make_fx();

        // Attribute 0 references vertex buffer 0, which is not enabled.
        wr(
            &mut fx.state,
            offset_of!(ThreedClassState, vertex_attrib_state),
            0x2ba0_0000, // R8Uscaled at buffer 0
        );

        let attribs = StateUpdater::<MockRenderer>::compute_vertex_attribs(&fx.state, 0, true);

        assert_eq!(
            attribs[0],
            VertexAttribDescriptor {
                buffer_index: 0,
                offset: 0,
                is_zero: true,
                format: Format::R32G32B32A32Float,
            },
        );
    }

    #[test]
    fn vertex_attrib_scaled_format_is_rewritten_when_unsupported() {
        let mut fx = make_fx();

        wr(
            &mut fx.state,
            offset_of!(ThreedClassState, vertex_attrib_state),
            0x2ba0_0000 | (0x10 << 7), // R8Uscaled, offset 0x10, buffer 0
        );

        // Host supports scaled formats: passthrough.
        let attribs = StateUpdater::<MockRenderer>::compute_vertex_attribs(&fx.state, 1, true);
        assert_eq!(attribs[0].format, Format::R8Uscaled);
        assert_eq!(attribs[0].offset, 0x10);
        assert!(!attribs[0].is_zero);

        // Host does not: Uscaled is rewritten to the Uint equivalent.
        let attribs = StateUpdater::<MockRenderer>::compute_vertex_attribs(&fx.state, 1, false);
        assert_eq!(attribs[0].format, Format::R8Uint);
    }

    // -----------------------------------------------------------------------
    // Vertex buffers
    // -----------------------------------------------------------------------

    #[test]
    fn vertex_buffer_size_indexed_small_index_type_clamps_the_size() {
        let fx = make_fx();
        let mut sizes = MappedSizeCache::new();
        let mut draw = DrawState::new();
        draw.draw_indexed = true;

        // UShort (raw 1): max = (0x10000 + first_vertex) * stride.
        let size = compute_vertex_buffer_size(
            &fx.mm,
            &mut sizes,
            0x1000,
            0x10_0000_0000,
            4,
            1,
            2,
            0,
            &draw,
            false,
        );
        assert_eq!(size, (0x10000 + 2) * 4);

        // UByte (raw 0): max = 0x100 * stride.
        let size = compute_vertex_buffer_size(
            &fx.mm,
            &mut sizes,
            0x1000,
            0x10_0000_0000,
            4,
            0,
            0,
            0,
            &draw,
            false,
        );
        assert_eq!(size, 0x100 * 4);

        // UInt (raw 2) is not small: no clamp below the mapped-size threshold.
        let size = compute_vertex_buffer_size(
            &fx.mm, &mut sizes, 0x1000, 0x1000, 4, 2, 0, 0, &draw, false,
        );
        assert_eq!(size, 0x1000);
    }

    #[test]
    fn vertex_buffer_size_above_threshold_clamps_to_the_mapped_size() {
        let fx = make_fx();
        let mut sizes = MappedSizeCache::new();
        let mut draw = DrawState::new();
        draw.draw_indexed = true;

        // Map a single page; a UInt-indexed 512 MB buffer clamps to it.
        fx.mm.map(0x2000, 0x1000, 0x1000, PteKind::Pitch);
        let size = compute_vertex_buffer_size(
            &fx.mm,
            &mut sizes,
            0x1000,
            512 * 1024 * 1024,
            4,
            2,
            0,
            0,
            &draw,
            false,
        );
        assert_eq!(size, 0x1000);
    }

    #[test]
    fn vertex_buffer_size_non_indexed_uses_count_times_stride() {
        let fx = make_fx();
        let mut sizes = MappedSizeCache::new();
        let mut draw = DrawState::new();
        draw.draw_first_vertex = 2;
        draw.draw_vertex_count = 3;

        // (first_instance + first_vertex + count) * stride = (1+2+3)*16 = 96.
        let size = compute_vertex_buffer_size(
            &fx.mm, &mut sizes, 0x1000, 0x1000, 16, 2, 0, 1, &draw, false,
        );
        assert_eq!(size, 96);

        // Clamped by the end-address size when smaller.
        let size =
            compute_vertex_buffer_size(&fx.mm, &mut sizes, 0x1000, 64, 16, 2, 0, 1, &draw, false);
        assert_eq!(size, 64);
    }

    #[test]
    fn vertex_buffer_update_tracks_the_enable_mask_and_pipeline_mirror() {
        let mut fx = make_fx();
        const VB0: usize = offset_of!(ThreedClassState, vertex_buffer_state);

        // Vertex buffer 0: enabled, stride 64, mapped at GPU VA 0x1000.
        fx.mm.map(0x2000, 0x1000, 0x1000, PteKind::Pitch);
        wr(
            &mut fx.state,
            VB0 + offset_of!(VertexBufferState, control),
            64 | (1 << 12),
        );
        wr(
            &mut fx.state,
            VB0 + offset_of!(VertexBufferState, address) + 4,
            0x1000,
        ); // low
        wr(
            &mut fx.state,
            offset_of!(ThreedClassState, vertex_buffer_end_address) + 4,
            0x1FFF,
        );
        fx.draw.draw_vertex_count = 4;

        run_group(&mut fx, VERTEX_BUFFER_STATE_INDEX);

        assert_eq!(fx.updater.vb_enable_mask, 1);
        assert_eq!(
            fx.updater.pipeline_state().vertex_buffers[0],
            BufferPipelineDescriptor {
                enable: true,
                stride: 64,
                divisor: 0,
            },
        );
        // Buffer 1 is disabled.
        assert!(!fx.updater.pipeline_state().vertex_buffers[1].enable);
        // The enable-mask change re-ran the vertex attribute update.
        assert_eq!(fx.updater.pipeline_state().vertex_attrib_count, 16);
    }

    /// Slot deduplication compares effective bindings: a slot is only skipped
    /// while the range it would bind is unchanged.
    #[test]
    fn vertex_buffer_slots_rebind_exactly_when_the_effective_binding_changes() {
        const VB0: usize = offset_of!(ThreedClassState, vertex_buffer_state);
        const LOW: usize = VB0 + offset_of!(VertexBufferState, address) + 4;

        fn bound(fx: &Fx) -> (u64, u64) {
            use ryujinx_memory::range::AddressRange as _;
            let sub = fx.bm.vertex_buffer_range(0).get_sub_range(0);
            (sub.address(), sub.size())
        }

        let mut fx = make_fx();
        fx.mm.map(0x2000, 0x1000, 0x2000, PteKind::Pitch);
        wr(
            &mut fx.state,
            VB0 + offset_of!(VertexBufferState, control),
            16 | (1 << 12),
        );
        wr(&mut fx.state, LOW, 0x1000);
        wr(
            &mut fx.state,
            offset_of!(ThreedClassState, vertex_buffer_end_address) + 4,
            0x2FFF,
        );
        fx.draw.draw_vertex_count = 4;
        run_group(&mut fx, VERTEX_BUFFER_STATE_INDEX);
        assert_eq!(bound(&fx), (0x2000, 64));

        // Same registers, more vertices: the bound size must grow.
        fx.draw.draw_vertex_count = 8;
        run_group(&mut fx, VERTEX_BUFFER_STATE_INDEX);
        assert_eq!(bound(&fx), (0x2000, 128));

        // Different inputs that still add up to the same range.
        fx.draw.draw_first_vertex = 3;
        fx.draw.draw_vertex_count = 5;
        run_group(&mut fx, VERTEX_BUFFER_STATE_INDEX);
        assert_eq!(bound(&fx), (0x2000, 128));

        // Address change.
        wr(&mut fx.state, LOW, 0x1100);
        run_group(&mut fx, VERTEX_BUFFER_STATE_INDEX);
        assert_eq!(bound(&fx), (0x2100, 128));

        // Same registers, remapped to other physical memory.
        fx.mm.map(0x8000, 0x1000, 0x2000, PteKind::Pitch);
        run_group(&mut fx, VERTEX_BUFFER_STATE_INDEX);
        assert_eq!(bound(&fx), (0x8100, 128));

        // Disabled, then enabled again with the original binding.
        wr(
            &mut fx.state,
            VB0 + offset_of!(VertexBufferState, control),
            16,
        );
        run_group(&mut fx, VERTEX_BUFFER_STATE_INDEX);
        assert_eq!(fx.updater.vb_enable_mask, 0);
        assert!(!fx.updater.pipeline_state().vertex_buffers[0].enable);
        wr(
            &mut fx.state,
            VB0 + offset_of!(VertexBufferState, control),
            16 | (1 << 12),
        );
        run_group(&mut fx, VERTEX_BUFFER_STATE_INDEX);
        assert_eq!(fx.updater.vb_enable_mask, 1);
        assert_eq!(bound(&fx), (0x8100, 128));
    }

    /// Only sizes that were limited by a small index type depend on the first
    /// vertex, and those only have to be updated if they become too small.
    #[test]
    fn first_vertex_only_updates_vertex_buffers_that_have_to_grow() {
        const VB0: usize = offset_of!(ThreedClassState, vertex_buffer_state);
        const FIRST_VERTEX: usize = offset_of!(ThreedClassState, first_vertex);
        const INDEX_TYPE: usize = offset_of!(ThreedClassState, index_buffer_state)
            + offset_of!(IndexBufferRegs, index_type);

        fn bound_size(fx: &Fx) -> u64 {
            use ryujinx_memory::range::AddressRange as _;
            fx.bm.vertex_buffer_range(0).get_sub_range(0).size()
        }

        /// Updates for a draw and returns whether the vertex buffers were updated.
        fn draw(fx: &mut Fx, first_vertex: u32) -> bool {
            // Clear the active slot's cache entry; it is repopulated iff g0 runs.
            fx.updater.vb_slot_cache[0] = None;
            wr(&mut fx.state, FIRST_VERTEX, first_vertex);
            run_update(fx);
            fx.updater.vb_slot_cache[0].is_some()
        }

        let mut fx = make_fx();
        fx.mm.map(0x2000, 0x1000, 0x2000, PteKind::Pitch);
        wr(
            &mut fx.state,
            VB0 + offset_of!(VertexBufferState, control),
            4 | (1 << 12),
        );
        wr(
            &mut fx.state,
            VB0 + offset_of!(VertexBufferState, address) + 4,
            0x1000,
        );
        wr(
            &mut fx.state,
            offset_of!(ThreedClassState, vertex_buffer_end_address) + 4,
            0x2FFF,
        );
        wr(&mut fx.state, INDEX_TYPE, 0); // UByte
        fx.draw.draw_indexed = true;

        assert!(draw(&mut fx, 8));
        assert_eq!(bound_size(&fx), (0x100 + 8) * 4);
        assert!(!draw(&mut fx, 8));
        assert!(!draw(&mut fx, 0));
        assert_eq!(bound_size(&fx), (0x100 + 8) * 4);
        assert!(draw(&mut fx, 9));
        assert_eq!(bound_size(&fx), (0x100 + 9) * 4);

        // The whole buffer is bound, so nothing is missing for any first vertex.
        assert!(draw(&mut fx, 0x1000));
        assert_eq!(bound_size(&fx), 0x2000);
        assert!(!draw(&mut fx, 0x2000));

        // Neither for other index types, whether they limit the size or not.
        for index_type in [2, 1, 0] {
            wr(&mut fx.state, INDEX_TYPE, index_type);
            assert!(!draw(&mut fx, 0));
            assert!(!draw(&mut fx, 100));
        }
        assert_eq!(bound_size(&fx), 0x2000);

        // That starts over with other buffers.
        fx.updater.set_all_dirty();
        assert!(draw(&mut fx, 100));
        assert_eq!(bound_size(&fx), (0x100 + 100) * 4);
        assert!(!draw(&mut fx, 0));
        wr(&mut fx.state, INDEX_TYPE, 2);
        assert!(draw(&mut fx, 0));
        assert_eq!(bound_size(&fx), 0x2000);
    }

    /// Writes a register like the engine does.
    fn write_register<R: Renderer + 'static>(fx: &mut Fx<R>, offset: usize, value: u32) {
        let offset = i32::try_from(offset).unwrap();
        if fx.state.write_with_redundancy_check(offset, value as i32) {
            fx.updater.set_dirty(offset);
        }
    }

    /// Updates `group` only if it is dirty, unlike [`run_group`].
    fn run_dirty_group(fx: &mut Fx, group: usize) {
        let mut deps = deps!(fx);
        fx.updater.update_mask(
            1 << group,
            &fx.state,
            &mut fx.draw,
            &mut fx.spec,
            &fx.blend,
            &mut deps,
        );
    }

    /// As long as no register of a vertex buffer changes, draws only have to look at the
    /// buffers that they need more of than what is bound.
    #[test]
    fn vertex_windows_that_are_covered_do_not_read_registers() {
        const COUNT: usize = offset_of!(ThreedClassState, vertex_buffer_draw_state)
            + offset_of!(super::super::state_structs::VertexBufferDrawState, count);
        const VERTEX_SIZE: usize = size_of::<VertexBufferState>();
        const VB0: usize = offset_of!(ThreedClassState, vertex_buffer_state);
        const END0: usize = offset_of!(ThreedClassState, vertex_buffer_end_address);
        const INSTANCED0: usize = offset_of!(ThreedClassState, vertex_buffer_instanced);

        fn bound_sizes(fx: &Fx) -> [u64; 3] {
            use ryujinx_memory::range::AddressRange as _;
            std::array::from_fn(|slot| fx.bm.vertex_buffer_range(slot).get_sub_range(0).size())
        }
        /// Registers read, sizes computed and updates skipped by a non-indexed draw.
        fn draw(fx: &mut Fx, first: i32, count: i32) -> [u64; 3] {
            let counters = |fx: &Fx| {
                [
                    fx.updater.vb_register_reads,
                    fx.updater.vb_size_computations,
                    fx.updater.vb_window_skips,
                ]
            };
            let before = counters(fx);
            // What the draw manager and the register writes do.
            write_register(fx, COUNT, count as u32);
            fx.updater.set_dirty(i32::try_from(COUNT).unwrap());
            fx.draw.draw_first_vertex = first;
            fx.draw.draw_vertex_count = count;
            run_dirty_group(fx, VERTEX_BUFFER_STATE_INDEX);
            assert!(!fx.updater.is_group_dirty(VERTEX_BUFFER_STATE_INDEX));
            let after = counters(fx);
            std::array::from_fn(|index| after[index] - before[index])
        }

        let mut fx = make_fx();
        fx.mm.map(0x2000, 0x1_0000, 0x8000, PteKind::Pitch);
        fx.bc
            .create_buffer(0x2000, 0x8000, crate::memory::BufferStage::VertexBuffer);
        // Two buffers with a stride of 16, the second of which only has 32 vertices, and
        // one for instances.
        for (slot, size) in [0x1000, 0x200, 0x100].into_iter().enumerate() {
            let address = 0x1_0000 + slot as u32 * 0x2000;
            let regs = VB0 + slot * VERTEX_SIZE;
            let address_low = regs + offset_of!(VertexBufferState, address) + 4;
            write_register(&mut fx, regs, 16 | (1 << 12));
            write_register(&mut fx, address_low, address);
            write_register(&mut fx, END0 + slot * 8 + 4, address + size - 1);
        }
        write_register(&mut fx, INSTANCED0 + 2 * 4, 1);
        assert!(fx.updater.is_group_dirty(VERTEX_BUFFER_STATE_INDEX));

        assert_eq!(draw(&mut fx, 0, 8), [3, 3, 0]);
        assert_eq!(bound_sizes(&fx), [128, 128, 0x100]);
        // The same vertices, fewer, and others in front of the last one.
        for (first, count) in [(0, 8), (0, 4), (5, 3), (0, 0)] {
            assert_eq!(draw(&mut fx, first, count), [0, 0, 1]);
        }
        assert_eq!(bound_sizes(&fx), [128, 128, 0x100]);

        // More of them, for which the instances still do not matter.
        assert_eq!(draw(&mut fx, 8, 24), [0, 2, 0]);
        assert_eq!(bound_sizes(&fx), [0x200, 0x200, 0x100]);
        // The second buffer has no more than that.
        assert_eq!(draw(&mut fx, 0, 64), [0, 1, 0]);
        assert_eq!(bound_sizes(&fx), [0x400, 0x200, 0x100]);

        // Indices could be anything.
        fx.draw.draw_indexed = true;
        write_register(
            &mut fx,
            offset_of!(ThreedClassState, index_buffer_state)
                + offset_of!(IndexBufferRegs, index_type),
            2,
        );
        assert_eq!(draw(&mut fx, 0, 0), [0, 1, 0]);
        assert_eq!(bound_sizes(&fx), [0x1000, 0x200, 0x100]);
        assert_eq!(draw(&mut fx, 0, 0), [0, 0, 1]);
        fx.draw.draw_indexed = false;
        assert_eq!(draw(&mut fx, 100, 5000), [0, 0, 1]);

        // Sizes would wrap around, so `VbCover::ALL` does not short-circuit the
        // window check, but every non-instanced slot is already bound at its full
        // `vb_size` (Stage 1 `bound_size == vb_size` fast-path -> 0 recomputations)
        // and `vb_cover` remains `Some(VbCover::ALL)` so the next draw skips cleanly.
        assert_eq!(draw(&mut fx, i32::MAX, 1), [0, 0, 0]);
        assert_eq!(draw(&mut fx, 0, 8), [0, 0, 1]);

        // Written, but not changed.
        write_register(&mut fx, VB0, 16 | (1 << 12));
        assert_eq!(draw(&mut fx, 0, 8), [0, 0, 1]);
        // Writing a single slot only reads and updates that slot.
        write_register(&mut fx, VB0 + VERTEX_SIZE, 32 | (1 << 12));
        assert_eq!(draw(&mut fx, 0, 8), [1, 1, 0]);
        assert_eq!(bound_sizes(&fx)[1], 8 * 32);

        // They do not have to be if only the memory is another.
        fx.mm.map(0x2_0000, 0x1_0000, 0x8000, PteKind::Pitch);
        let [reads, sizes, skips] = draw(&mut fx, 0, 8);
        assert_eq!((reads, skips), (0, 0));
        assert_ne!(sizes, 0);
        {
            use ryujinx_memory::range::AddressRange as _;
            let range = fx.bm.vertex_buffer_range(0).get_sub_range(0);
            assert_eq!(range.address(), 0x2_0000);
        }

        fx.updater.force_dirty(VERTEX_BUFFER_STATE_INDEX);
        assert_eq!(draw(&mut fx, 0, 8)[0], 3);
    }

    /// Vertex attributes are reprogrammed when a register, the enable mask, or
    /// the active channel changed, and only then.
    #[test]
    fn vertex_attribs_are_reprogrammed_only_when_their_source_changes() {
        const ATTRIB0: usize = offset_of!(ThreedClassState, vertex_attrib_state);
        const VERTEX_ATTRIB_INDEX: usize = 1;

        let mut fx = make_fx();
        fx.updater.vb_enable_mask = 1;
        // R32Float at offset 0, then at offset 4.
        wr(&mut fx.state, ATTRIB0, 0x3a40_0000);
        run_group(&mut fx, VERTEX_ATTRIB_INDEX);
        assert_eq!(fx.updater.pipeline_state().vertex_attribs[0].offset, 0);
        wr(&mut fx.state, ATTRIB0, 0x3a40_0000 | (4 << 7));
        run_group(&mut fx, VERTEX_ATTRIB_INDEX);
        assert_eq!(fx.updater.pipeline_state().vertex_attribs[0].offset, 4);

        // Unchanged source: the mirror is left alone.
        fx.updater.pipeline.vertex_attribs[0].offset = 99;
        run_group(&mut fx, VERTEX_ATTRIB_INDEX);
        assert_eq!(fx.updater.pipeline_state().vertex_attribs[0].offset, 99);

        // The enable mask decides between a real and a dummy attribute.
        fx.updater.vb_enable_mask = 0;
        run_group(&mut fx, VERTEX_ATTRIB_INDEX);
        assert!(fx.updater.pipeline_state().vertex_attribs[0].is_zero);

        // A channel switch invalidates whatever the host currently has.
        fx.updater.pipeline.vertex_attribs[0].offset = 99;
        fx.updater.set_all_dirty();
        run_group(&mut fx, VERTEX_ATTRIB_INDEX);
        assert_eq!(fx.updater.pipeline_state().vertex_attribs[0].offset, 0);
    }

    #[test]
    fn vertex_attrib_high_slot_16_plus_never_panics_on_incremental_update() {
        const ATTRIB0: usize = offset_of!(ThreedClassState, vertex_attrib_state);
        const VERTEX_ATTRIB_INDEX: usize = 1;

        let mut fx = make_fx();
        fx.updater.vb_enable_mask = 1;
        wr(&mut fx.state, ATTRIB0, 0x3a40_0000);
        run_group(&mut fx, VERTEX_ATTRIB_INDEX);
        assert_eq!(fx.updater.pipeline_state().vertex_attribs[0].offset, 0);

        // Writing slot 16 (and triggering an untracked full-group dirty path)
        // must stay bounded to `0..TOTAL_VERTEX_ATTRIBS` (16) without panicking.
        wr(&mut fx.state, ATTRIB0 + 16 * 4, 0x3a40_0000 | (8 << 7));
        fx.updater.va_dirty_mask = 1u32 << 16;
        run_group(&mut fx, VERTEX_ATTRIB_INDEX);
        fx.updater.va_dirty_mask = 0;
        run_group(&mut fx, VERTEX_ATTRIB_INDEX);
        assert_eq!(fx.updater.pipeline_state().vertex_attribs[0].offset, 0);
    }

    #[test]
    fn vertex_buffer_update_end_address_below_start_matches_csharp_wrapping() {
        let mut fx = make_fx();
        const VB0: usize = offset_of!(ThreedClassState, vertex_buffer_state);

        // Map 2 pages at GPU VA 0x4000, but leave the end address at a stale
        // lower address (0x1FFF < 0x4000), as happens when switching a vertex
        // stream to a higher pool without rewriting VertexBufferEndAddress.
        fx.mm.map(0x2000, 0x4000, 0x2000, PteKind::Pitch);
        wr(
            &mut fx.state,
            VB0 + offset_of!(VertexBufferState, control),
            8 | (1 << 12),
        );
        wr(
            &mut fx.state,
            VB0 + offset_of!(VertexBufferState, address) + 4,
            0x4000,
        );
        wr(
            &mut fx.state,
            offset_of!(ThreedClassState, vertex_buffer_end_address) + 4,
            0x1FFF,
        );

        // 1. Small-index (UShort, raw 1) indexed draw: wraps vb_size, clamps
        //    to `0x10000 * stride`, and trims trailing unmapped GPU pages to
        //    the 2 mapped pages (`0x2000`), keeping the vertex stream
        //    synchronized without extending past mapped physical memory.
        wr(
            &mut fx.state,
            offset_of!(ThreedClassState, index_buffer_state)
                + offset_of!(IndexBufferRegs, index_type),
            1,
        );
        fx.draw.draw_indexed = true;
        run_group(&mut fx, VERTEX_BUFFER_STATE_INDEX);
        assert_eq!(
            ryujinx_memory::range::AddressRange::size(
                &fx.bm.vertex_buffer_range(0).get_sub_range(0)
            ),
            0x2000
        );

        // 2. Non-indexed draw: wraps vb_size and uses `count * stride`. That is less
        //    than what is bound, so it only matters once the binding is forgotten.
        fx.updater.forget_translations();
        fx.draw.draw_indexed = false;
        fx.draw.draw_vertex_count = 4;
        run_group(&mut fx, VERTEX_BUFFER_STATE_INDEX);
        assert_eq!(
            ryujinx_memory::range::AddressRange::size(
                &fx.bm.vertex_buffer_range(0).get_sub_range(0)
            ),
            32
        );

        // 3. UInt-indexed draw (raw 2) with `end_va < address`: `get_mapped_size`
        //    wraps back below `address` and returns 0 instead of scanning GBs.
        wr(
            &mut fx.state,
            offset_of!(ThreedClassState, index_buffer_state)
                + offset_of!(IndexBufferRegs, index_type),
            2,
        );
        fx.draw.draw_indexed = true;
        run_group(&mut fx, VERTEX_BUFFER_STATE_INDEX);
        assert_eq!(
            ryujinx_memory::range::AddressRange::size(
                &fx.bm.vertex_buffer_range(0).get_sub_range(0)
            ),
            0
        );
    }

    // -----------------------------------------------------------------------
    // Face / depth bias / primitive restart / index buffer
    // -----------------------------------------------------------------------

    #[test]
    fn front_face_flips_on_upper_left_origin() {
        let mut fx = make_fx();
        const FACE: usize = offset_of!(ThreedClassState, face_state);

        wr(
            &mut fx.state,
            FACE + offset_of!(FaceStateRegs, cull_enable),
            1,
        );
        wr(
            &mut fx.state,
            FACE + offset_of!(FaceStateRegs, front_face),
            0x901,
        ); // CCW
        wr(
            &mut fx.state,
            FACE + offset_of!(FaceStateRegs, cull_face),
            0x404,
        ); // Front

        // y_control = 0: TriangleRastFlip unset -> upper-left origin -> flip.
        run_group(&mut fx, 3);
        assert_eq!(fx.updater.pipeline_state().front_face, FrontFace::Clockwise);
        assert!(fx.updater.pipeline_state().cull_enable);
        assert_eq!(fx.updater.pipeline_state().cull_mode, Face::Front);

        // TriangleRastFlip set -> lower-left origin -> no flip.
        wr(
            &mut fx.state,
            offset_of!(ThreedClassState, y_control),
            YControl::TRIANGLE_RAST_FLIP.bits(),
        );
        run_group(&mut fx, 3);
        assert_eq!(
            fx.updater.pipeline_state().front_face,
            FrontFace::CounterClockwise,
        );
    }

    #[test]
    fn depth_bias_enables_reflect_the_per_primitive_registers() {
        let mut fx = make_fx();
        const BIAS: usize = offset_of!(ThreedClassState, depth_bias_state);

        wr(
            &mut fx.state,
            BIAS + offset_of!(DepthBiasState, point_enable),
            1,
        );
        wr(
            &mut fx.state,
            BIAS + offset_of!(DepthBiasState, fill_enable),
            1,
        );

        run_group(&mut fx, 11);

        assert_eq!(
            fx.updater.pipeline_state().bias_enable,
            PolygonModeMask::POINT | PolygonModeMask::FILL,
        );
    }

    #[test]
    fn primitive_restart_requires_an_indexed_draw_unless_draw_arrays_allows_it() {
        let mut fx = make_fx();
        const RESTART: usize = offset_of!(ThreedClassState, primitive_restart_state);

        wr(
            &mut fx.state,
            RESTART + offset_of!(PrimitiveRestartState, enable),
            1,
        );
        wr(
            &mut fx.state,
            RESTART + offset_of!(PrimitiveRestartState, index),
            0xFFFF,
        );

        // Non-indexed draw, PrimitiveRestartDrawArrays = false: disabled.
        run_group(&mut fx, PRIMITIVE_RESTART_STATE_INDEX);
        assert!(!fx.updater.pipeline_state().primitive_restart_enable);

        // Indexed draw: enabled.
        fx.draw.draw_indexed = true;
        run_group(&mut fx, PRIMITIVE_RESTART_STATE_INDEX);
        assert!(fx.updater.pipeline_state().primitive_restart_enable);

        // Non-indexed but PrimitiveRestartDrawArrays = true: enabled.
        fx.draw.draw_indexed = false;
        wr(
            &mut fx.state,
            offset_of!(ThreedClassState, primitive_restart_draw_arrays),
            1,
        );
        run_group(&mut fx, PRIMITIVE_RESTART_STATE_INDEX);
        assert!(fx.updater.pipeline_state().primitive_restart_enable);
    }

    #[test]
    fn index_buffer_size_scales_first_plus_count_by_the_element_size() {
        assert_eq!(compute_index_buffer_size(2, 3, 0), 5); // UByte
        assert_eq!(compute_index_buffer_size(2, 3, 1), 10); // UShort
        assert_eq!(compute_index_buffer_size(2, 3, 2), 20); // UInt
        // Unknown index types multiply by 1, like the C# switch default.
        assert_eq!(compute_index_buffer_size(2, 3, 7), 5);
    }

    // -----------------------------------------------------------------------
    // Full Update() flow
    // -----------------------------------------------------------------------

    #[test]
    fn update_forces_primitive_restart_dirty_on_indexed_draw_transitions() {
        let mut fx = make_fx();
        const RESTART: usize = offset_of!(ThreedClassState, primitive_restart_state);

        // Restart enabled in guest state, PrimitiveRestartDrawArrays = false.
        // No set_dirty: only the prev-draw transition can dirty the group.
        wr(
            &mut fx.state,
            RESTART + offset_of!(PrimitiveRestartState, enable),
            1,
        );
        wr(
            &mut fx.state,
            RESTART + offset_of!(PrimitiveRestartState, index),
            0xFF,
        );

        // Transition non-indexed -> indexed: both the vertex buffer and the
        // primitive restart groups are forced dirty and dispatched.
        fx.draw.draw_indexed = true;
        run_update(&mut fx);
        assert!(fx.updater.pipeline_state().primitive_restart_enable);
        assert!(!fx.updater.is_group_dirty(PRIMITIVE_RESTART_STATE_INDEX));
        assert!(!fx.updater.is_group_dirty(VERTEX_BUFFER_STATE_INDEX));

        // No transition: nothing is forced, host state stays as-is.
        run_update(&mut fx);
        assert!(fx.updater.pipeline_state().primitive_restart_enable);

        // Transition indexed -> non-indexed: restart must be disabled again.
        fx.draw.draw_indexed = false;
        run_update(&mut fx);
        assert!(!fx.updater.pipeline_state().primitive_restart_enable);
    }

    #[test]
    fn update_forces_vertex_buffers_dirty_on_indirect_transitions() {
        let mut fx = make_fx();

        // Give vertex buffer 0 a mapped address so the dispatched update has
        // an observable effect on the enable mask.
        const VB0: usize = offset_of!(ThreedClassState, vertex_buffer_state);
        fx.mm.map(0x2000, 0x1000, 0x1000, PteKind::Pitch);
        wr(
            &mut fx.state,
            VB0 + offset_of!(VertexBufferState, control),
            16 | (1 << 12),
        );
        wr(
            &mut fx.state,
            VB0 + offset_of!(VertexBufferState, address) + 4,
            0x1000,
        );
        wr(
            &mut fx.state,
            offset_of!(ThreedClassState, vertex_buffer_end_address) + 4,
            0x10FF,
        );

        assert_eq!(fx.updater.vb_enable_mask, 0);

        // The indirect flag transition forces the vertex buffer group.
        fx.draw.draw_indirect = true;
        run_update(&mut fx);
        assert_eq!(fx.updater.vb_enable_mask, 1);
    }

    // -----------------------------------------------------------------------
    // Render targets / misc groups
    // -----------------------------------------------------------------------

    #[test]
    fn render_target_state_with_no_targets_clears_to_an_unbounded_clip_region() {
        let mut fx = make_fx();

        {
            let mut deps = deps!(fx);
            fx.updater.update_render_target_state(
                &fx.state,
                &mut fx.spec,
                &fx.blend,
                &mut deps,
                RenderTargetUpdateFlags::UPDATE_ALL,
                None,
            );
        }

        assert_eq!(fx.tm.clip_region_width(), i32::MAX);
        assert_eq!(fx.tm.clip_region_height(), i32::MAX);
        assert!(fx.tm.get_any_render_target().is_none());
    }

    #[test]
    fn rt_color_mask_packs_the_component_bits() {
        let mut fx = make_fx();

        // Target 0: red + alpha. Target 1: green only.
        wr(
            &mut fx.state,
            offset_of!(ThreedClassState, rt_color_mask),
            0x1001,
        );
        wr(
            &mut fx.state,
            offset_of!(ThreedClassState, rt_color_mask) + 4,
            0x10,
        );

        run_group(&mut fx, RT_COLOR_MASK_INDEX);

        assert_eq!(fx.updater.pipeline_state().color_write_mask[0], 0b1001);
        assert_eq!(fx.updater.pipeline_state().color_write_mask[1], 0b0010);

        // Shared mask: every target uses mask 0.
        wr(
            &mut fx.state,
            offset_of!(ThreedClassState, rt_color_mask_shared),
            1,
        );
        run_group(&mut fx, RT_COLOR_MASK_INDEX);
        assert_eq!(fx.updater.pipeline_state().color_write_mask[1], 0b1001);
    }

    #[test]
    fn logic_op_and_rasterizer_discard_update_the_pipeline_mirror() {
        let mut fx = make_fx();
        const LOGIC: usize = offset_of!(ThreedClassState, logic_op_state);

        wr(&mut fx.state, LOGIC, 1);
        wr(&mut fx.state, LOGIC + 4, 0x1506); // Xor
        run_group(&mut fx, 8);
        assert!(fx.updater.pipeline_state().logic_op_enable);
        assert_eq!(fx.updater.pipeline_state().logic_op, LogicalOp::Xor);

        // RasterizeEnable = 0 -> rasterizer discard on.
        run_group(&mut fx, RASTERIZER_STATE_INDEX);
        assert!(fx.updater.pipeline_state().rasterizer_discard);

        wr(
            &mut fx.state,
            offset_of!(ThreedClassState, rasterize_enable),
            1,
        );
        run_group(&mut fx, RASTERIZER_STATE_INDEX);
        assert!(!fx.updater.pipeline_state().rasterizer_discard);
    }

    #[test]
    fn index_buffer_state_skips_empty_draws_and_binds_by_type() {
        let mut fx = make_fx();
        const IB: usize = offset_of!(ThreedClassState, index_buffer_state);

        fx.mm.map(0x2000, 0x1000, 0x1000, PteKind::Pitch);
        wr(
            &mut fx.state,
            IB + offset_of!(IndexBufferRegs, address) + 4,
            0x1000,
        );
        wr(
            &mut fx.state,
            IB + offset_of!(IndexBufferRegs, index_type),
            1,
        ); // UShort

        // index_count == 0: nothing bound (C# early-out).
        run_group(&mut fx, INDEX_BUFFER_STATE_INDEX);

        // With a count, the buffer is created over first+count elements.
        fx.draw.first_index = 2;
        fx.draw.index_count = 6;
        run_group(&mut fx, INDEX_BUFFER_STATE_INDEX);
        // The buffer cache now holds a buffer covering the translated range.
        // (Size checked separately by compute_index_buffer_size tests.)
    }

    #[test]
    fn depth_mode_guess_prefers_the_viewport_transform() {
        let mut fx = make_fx();
        const VP: usize = offset_of!(ThreedClassState, viewport_transform);
        const EXT: usize = offset_of!(ThreedClassState, viewport_extents);

        // TranslateZ == DepthNear: zero-to-one style transform.
        wrf(
            &mut fx.state,
            EXT + offset_of!(ViewportExtents, depth_near),
            0.0,
        );
        wrf(
            &mut fx.state,
            EXT + offset_of!(ViewportExtents, depth_far),
            1.0,
        );
        wrf(
            &mut fx.state,
            VP + offset_of!(ViewportTransform, translate_z),
            0.0,
        );
        assert_eq!(get_depth_mode(&fx.state), DepthMode::ZeroToOne);

        // TranslateZ strictly between: minus-one-to-one style transform.
        wrf(
            &mut fx.state,
            VP + offset_of!(ViewportTransform, translate_z),
            0.5,
        );
        assert_eq!(get_depth_mode(&fx.state), DepthMode::MinusOneToOne);

        // Degenerate extents: fall back to the depth mode register.
        wrf(
            &mut fx.state,
            EXT + offset_of!(ViewportExtents, depth_far),
            0.0,
        );
        wr(&mut fx.state, offset_of!(ThreedClassState, depth_mode), 1);
        assert_eq!(get_depth_mode(&fx.state), DepthMode::ZeroToOne);
        wr(&mut fx.state, offset_of!(ThreedClassState, depth_mode), 0);
        assert_eq!(get_depth_mode(&fx.state), DepthMode::MinusOneToOne);
    }

    #[test]
    fn rt_layer_register_selects_fixed_slice_for_draws_only() {
        let mut fx = make_fx();
        const RT0: usize = offset_of!(ThreedClassState, rt_color_state);
        const RT_LAYER: usize = offset_of!(ThreedClassState, rt_layer);
        const RT_CTRL: usize = offset_of!(ThreedClassState, rt_control);

        // Map 6 slices of 0x10000 bytes starting at GPU VA 0x10_0000 -> PA 0x0.
        let base_va: u64 = 0x10_0000;
        let slice_bytes: u64 = 0x1_0000;
        fx.mm.map(0x0, base_va, slice_bytes * 6, PteKind::Pitch);

        wr(&mut fx.state, RT_CTRL, 1); // count = 1, perm[0] = 0
        wr(
            &mut fx.state,
            RT0 + offset_of!(RtColorState, address) + 4,
            base_va as u32,
        );
        wr(
            &mut fx.state,
            RT0 + offset_of!(RtColorState, width_or_stride),
            16,
        );
        wr(&mut fx.state, RT0 + offset_of!(RtColorState, height), 16);
        wr(&mut fx.state, RT0 + offset_of!(RtColorState, format), 0xD5); // R8G8B8A8Unorm
        wr(&mut fx.state, RT0 + offset_of!(RtColorState, depth), 6);
        wr(
            &mut fx.state,
            RT0 + offset_of!(RtColorState, layer_size),
            (slice_bytes / 4) as u32,
        );

        // 1. rt_layer = 3 (control = 0 => register selects layer 3):
        //    Normal draw (`UPDATE_ALL` with `USE_CONTROL`) must bind slice 3.
        wr(&mut fx.state, RT_LAYER, 3);
        fx.updater.set_dirty(i32::try_from(RT_LAYER).unwrap());
        assert!(fx.updater.is_group_dirty(RENDER_TARGET_STATE_INDEX));
        run_group(&mut fx, RENDER_TARGET_STATE_INDEX);
        let bound = fx
            .tm
            .get_any_render_target()
            .expect("slice 3 color RT bound");
        assert_eq!(bound.info().gpu_address, base_va + 3 * slice_bytes);
        assert_eq!(bound.info().depth_or_layers, 1);

        // 2. rt_layer = (1 << 16) | 3 (control = 1 => shader selects layer):
        //    Must NOT offset GPU VA.
        wr(&mut fx.state, RT_LAYER, (1 << 16) | 3);
        run_group(&mut fx, RENDER_TARGET_STATE_INDEX);
        let bound_gs = fx
            .tm
            .get_any_render_target()
            .expect("base slice color RT bound when control=1");
        assert_eq!(bound_gs.info().gpu_address, base_va);

        // 3. Explicit Clear path (`SINGLE_COLOR` without `USE_CONTROL`):
        //    Must ignore rt_layer register even when control = 0 and layer = 3.
        wr(&mut fx.state, RT_LAYER, 3);
        {
            let mut deps = deps!(fx);
            fx.updater.update_render_target_state(
                &fx.state,
                &mut fx.spec,
                &fx.blend,
                &mut deps,
                RenderTargetUpdateFlags::SINGLE_COLOR,
                Some(0),
            );
        }
        let bound_clear = fx.tm.get_any_render_target().expect("clear color RT bound");
        assert_eq!(bound_clear.info().gpu_address, base_va);

        // 4. Stale rt_layer = 3 on a non-layered (depth == 1) 2D RT:
        //    Must NOT offset GPU VA.
        wr(&mut fx.state, RT0 + offset_of!(RtColorState, depth), 1);
        run_group(&mut fx, RENDER_TARGET_STATE_INDEX);
        let bound_2d = fx
            .tm
            .get_any_render_target()
            .expect("non-layered 2D color RT bound");
        assert_eq!(bound_2d.info().gpu_address, base_va);
    }

    /// Sets up `count` 16x16 color targets that start at GPU VA `address`.
    fn set_color_targets(fx: &mut Fx, address: u32, count: u32) {
        const RT: usize = offset_of!(ThreedClassState, rt_color_state);

        // Slot N uses the registers of target N.
        let permutation = (0..8).fold(0, |bits, index| bits | (index << (4 + index * 3)));
        wr(
            &mut fx.state,
            offset_of!(ThreedClassState, rt_control),
            count | permutation,
        );
        wr(
            &mut fx.state,
            offset_of!(ThreedClassState, screen_scissor_state),
            pack_u16x2(0, 16),
        );
        for index in 0..count {
            let regs = RT + index as usize * size_of::<RtColorState>();
            for (offset, value) in [
                (
                    offset_of!(RtColorState, address) + 4,
                    address + index * 0x1000,
                ),
                (offset_of!(RtColorState, width_or_stride), 16),
                (offset_of!(RtColorState, height), 16),
                (offset_of!(RtColorState, format), 0xD5), // R8G8B8A8Unorm
                (offset_of!(RtColorState, depth), 1),
            ] {
                wr(&mut fx.state, regs + offset, value);
            }
        }
    }

    /// Updates the render targets and returns the first one.
    fn update_color_targets(fx: &mut Fx, address: u32, count: u32) -> Arc<Texture<MockRenderer>> {
        set_color_targets(fx, address, count);
        run_group(fx, RENDER_TARGET_STATE_INDEX);
        let texture = fx.tm.get_any_render_target().expect("no render target");
        assert_eq!(texture.info().gpu_address, u64::from(address));
        Arc::clone(texture)
    }

    fn cached_passes(fx: &Fx) -> usize {
        fx.updater.rt_passes.passes.iter().flatten().count()
    }

    #[test]
    fn render_target_setups_are_found_again() {
        let mut fx = make_fx();
        fx.mm.map(0, 0x10_0000, 0x4_0000, PteKind::Pitch);

        let a = update_color_targets(&mut fx, 0x10_0000, 2);
        let a_index = fx.updater.rt_passes.bound;
        assert!(a_index.is_some());
        let clip_region = fx.updater.rt_passes.passes[a_index.unwrap()]
            .as_ref()
            .map(|pass| (pass.clip_region_width, pass.clip_region_height));
        assert_eq!(clip_region, Some((16, 16)));

        // Nothing changed.
        assert!(Arc::ptr_eq(
            &a,
            &update_color_targets(&mut fx, 0x10_0000, 2)
        ));
        assert_eq!(fx.updater.rt_passes.bound, a_index);
        assert_eq!(cached_passes(&fx), 1);

        // Alternate with another setup.
        let b = update_color_targets(&mut fx, 0x11_0000, 1);
        assert!(!Arc::ptr_eq(&a, &b));
        assert_ne!(fx.updater.rt_passes.bound, a_index);
        assert!(Arc::ptr_eq(
            &a,
            &update_color_targets(&mut fx, 0x10_0000, 2)
        ));
        assert_eq!(fx.updater.rt_passes.bound, a_index);
        assert_eq!(cached_passes(&fx), 2);

        // Clears set their target without the cache. The next draw has to set the
        // ones of its setup again.
        set_color_targets(&mut fx, 0x11_0000, 1);
        {
            let mut deps = deps!(fx);
            fx.updater.update_render_target_state(
                &fx.state,
                &mut fx.spec,
                &fx.blend,
                &mut deps,
                RenderTargetUpdateFlags::SINGLE_COLOR,
                Some(0),
            );
        }
        assert_eq!(fx.updater.rt_passes.bound, None);
        assert!(Arc::ptr_eq(&b, fx.tm.get_any_render_target().unwrap()));
        assert!(Arc::ptr_eq(
            &a,
            &update_color_targets(&mut fx, 0x10_0000, 2)
        ));
        assert_eq!(cached_passes(&fx), 2);

        // Other GPU classes read the registers differently.
        fx.updater.set_ampere_mode(true);
        assert_eq!(cached_passes(&fx), 0);
        assert_eq!(fx.updater.rt_passes.bound, None);
        assert!(
            fx.updater
                .rt_color_cache
                .iter()
                .flatten()
                .all(Option::is_none)
        );
    }

    /// Draws that keep the render targets only look at them again if something was
    /// written to any texture.
    #[test]
    fn active_render_targets_are_only_synchronized_after_writes() {
        /// Has the registers written with the same values, and returns whether that kept
        /// the active setup and whether its textures were synchronized.
        fn draw(fx: &mut Fx) -> (bool, bool) {
            let offset = offset_of!(ThreedClassState, rt_color_state);
            fx.updater.set_dirty(i32::try_from(offset).unwrap());
            let before = (fx.updater.rt_active_hits, fx.updater.rt_active_syncs);
            run_dirty_group(fx, RENDER_TARGET_STATE_INDEX);
            (
                fx.updater.rt_active_hits != before.0,
                fx.updater.rt_active_syncs != before.1,
            )
        }

        let mut fx = make_fx();
        fx.mm.map(0, 0x10_0000, 0x4_0000, PteKind::Pitch);
        let other = update_color_targets(&mut fx, 0x12_0000, 1);
        set_color_targets(&mut fx, 0x10_0000, 2);
        // The first draw finds the setup, and the second one that nothing changed.
        run_group(&mut fx, RENDER_TARGET_STATE_INDEX);
        run_group(&mut fx, RENDER_TARGET_STATE_INDEX);
        let texture = Arc::clone(fx.tm.get_any_render_target().unwrap());
        let bound = fx.updater.rt_passes.bound;
        assert!(bound.is_some());

        // Tests that run at the same time write to their own textures.
        let without_other_writes = |fx: &mut Fx| {
            loop {
                let dirty_gen = global_texture_cpu_dirty_gen();
                let result = draw(fx);
                if dirty_gen == global_texture_cpu_dirty_gen() {
                    return result;
                }
            }
        };
        let _ = without_other_writes(&mut fx);
        for _ in 0..3 {
            assert_eq!(without_other_writes(&mut fx), (true, false));
        }

        // A CPU write to any texture.
        other.with_group(crate::image::texture_group::TextureGroup::signal_all_dirty);
        assert_eq!(draw(&mut fx), (true, true));
        // A write to this one.
        texture.with_group(crate::image::texture_group::TextureGroup::signal_all_dirty);
        assert!(texture.needs_synchronize());
        assert_eq!(draw(&mut fx), (true, true));
        assert!(!texture.needs_synchronize());
        assert_eq!(without_other_writes(&mut fx), (true, false));
        assert_eq!(fx.updater.rt_passes.bound, bound);

        // Everything else that the setup depends on.
        let changes: [fn(&mut Fx); 7] = [
            |fx| set_color_targets(fx, 0x11_0000, 2),
            |fx| set_color_targets(fx, 0x11_0000, 1),
            |fx| fx.updater.vtg_writes_rt_layer = true,
            |fx| fx.mm.map(0x5_0000, 0x100_0000, 0x1000, PteKind::Pitch),
            |fx| {
                let texture = fx.tm.get_any_render_target().unwrap();
                texture.remove_from_pools();
            },
            |fx| fx.updater.set_all_dirty(),
            // A clear, which sets its own.
            |fx| {
                let mut deps = deps!(fx);
                fx.updater.update_render_target_state(
                    &fx.state,
                    &mut fx.spec,
                    &fx.blend,
                    &mut deps,
                    RenderTargetUpdateFlags::SINGLE_COLOR,
                    Some(0),
                );
            },
        ];
        for (index, change) in changes.into_iter().enumerate() {
            change(&mut fx);
            assert!(!draw(&mut fx).0, "change {index}");
            // It may take one more draw for the scale to settle.
            draw(&mut fx);
            assert!(draw(&mut fx).0, "change {index}");
        }
    }

    /// Changing the scale of a render target has it set again, even if there was no host
    /// texture to replace, in which case the invalidation generation stays the same.
    #[test]
    fn active_render_targets_are_set_again_after_scale_changes() {
        fn is_kept_by_draw(fx: &mut Fx) -> bool {
            let offset = offset_of!(ThreedClassState, rt_color_state);
            fx.updater.set_dirty(i32::try_from(offset).unwrap());
            let before = fx.updater.rt_active_hits;
            run_dirty_group(fx, RENDER_TARGET_STATE_INDEX);
            fx.updater.rt_active_hits != before
        }

        let mut fx = make_fx();
        fx.mm.map(0, 0x10_0000, 0x4_0000, PteKind::Pitch);
        set_color_targets(&mut fx, 0x10_0000, 1);
        run_group(&mut fx, RENDER_TARGET_STATE_INDEX);
        run_group(&mut fx, RENDER_TARGET_STATE_INDEX);
        assert!(is_kept_by_draw(&mut fx));

        let texture = Arc::clone(fx.tm.get_any_render_target().unwrap());
        texture.set_scale(2.0);
        let active = fx.updater.active_rt_pass.as_mut().unwrap();
        active.conditions.invalidate_gen = global_texture_invalidate_gen();
        assert!(!is_kept_by_draw(&mut fx));
        // It may take one more draw for the scale to settle.
        is_kept_by_draw(&mut fx);
        assert!(is_kept_by_draw(&mut fx));
    }

    #[test]
    fn active_rt_pass_survives_unrelated_global_texture_invalidate_gen_bumps() {
        let mut fx = make_fx();
        fx.mm.map(0, 0x10_0000, 0x4_0000, PteKind::Pitch);
        let unrelated = update_color_targets(&mut fx, 0x12_0000, 1);
        set_color_targets(&mut fx, 0x10_0000, 2);
        run_group(&mut fx, RENDER_TARGET_STATE_INDEX);
        run_group(&mut fx, RENDER_TARGET_STATE_INDEX);
        assert!(fx.updater.active_rt_pass.is_some());

        // Bumping `global_texture_invalidate_gen()` via an unrelated texture
        // must keep `active_rt_pass` alive on both the hoisted fast-exit path
        // (RT_REGISTERS_GROUP clean) and the dirty-register path.
        let gen_before = fx
            .updater
            .active_rt_pass
            .as_ref()
            .unwrap()
            .conditions
            .invalidate_gen;
        unrelated.remove_from_pools();
        assert!(global_texture_invalidate_gen() > gen_before);

        let rt_layer_offset = i32::try_from(offset_of!(ThreedClassState, rt_layer)).unwrap();
        let hits_before = fx.updater.rt_active_hits;
        fx.updater.set_dirty(rt_layer_offset);
        run_dirty_group(&mut fx, RENDER_TARGET_STATE_INDEX);
        assert_eq!(
            fx.updater.rt_active_hits,
            hits_before + 1,
            "hoisted active_rt_pass fast path must survive unrelated global_texture_invalidate_gen bumps"
        );
        assert!(
            fx.updater
                .active_rt_pass
                .as_ref()
                .unwrap()
                .conditions
                .invalidate_gen
                > gen_before,
            "cached invalidate_gen must advance once bound RTs are verified unchanged"
        );

        // Same when RT_REGISTERS_GROUP is marked dirty with unchanged register values.
        let gen_before_dirty = fx
            .updater
            .active_rt_pass
            .as_ref()
            .unwrap()
            .conditions
            .invalidate_gen;
        crate::image::texture::bump_global_texture_invalidate_gen();
        let offset = offset_of!(ThreedClassState, rt_color_state);
        fx.updater.set_dirty(i32::try_from(offset).unwrap());
        let hits_before_dirty = fx.updater.rt_active_hits;
        run_dirty_group(&mut fx, RENDER_TARGET_STATE_INDEX);
        assert_eq!(
            fx.updater.rt_active_hits,
            hits_before_dirty + 1,
            "keep_active_rt_pass must survive unrelated global_texture_invalidate_gen bumps"
        );
        assert!(
            fx.updater
                .active_rt_pass
                .as_ref()
                .unwrap()
                .conditions
                .invalidate_gen
                > gen_before_dirty
        );

        // Invalidating one of the actually bound RTs MUST invalidate `active_rt_pass`.
        let bound_rt = Arc::clone(fx.tm.get_any_render_target().unwrap());
        bound_rt.remove_from_pools();
        let hits_before_bound = fx.updater.rt_active_hits;
        fx.updater.set_dirty(rt_layer_offset);
        run_dirty_group(&mut fx, RENDER_TARGET_STATE_INDEX);
        assert_eq!(
            fx.updater.rt_active_hits, hits_before_bound,
            "invalidating a bound RT must drop active_rt_pass"
        );
    }

    /// The registers are only read once for the specialization and the render targets, and
    /// the shaders that are looked up in between see the new formats.
    #[test]
    fn render_target_formats_are_specialized_for_before_shaders_are_updated() {
        use ryujinx_graphics_shader::enums::AttributeType;

        const FORMAT0: usize =
            offset_of!(ThreedClassState, rt_color_state) + offset_of!(RtColorState, format);

        let mut fx = make_fx();
        fx.mm.map(0, 0x10_0000, 0x4_0000, PteKind::Pitch);
        set_color_targets(&mut fx, 0x10_0000, 1);
        let mut skips = 0;
        for (format, expected) in [
            (0xE4, AttributeType::UINT),
            (0xD5, AttributeType::FLOAT),
            (0xE4, AttributeType::UINT),
        ] {
            write_register(&mut fx, FORMAT0, format);
            run_update(&mut fx);
            assert!(fx.updater.rt_registers.is_none(), "used by the update");
            let types = fx.spec.graphics_state().fragment_output_types;
            assert_eq!(types[0], expected);
            assert_eq!(fx.updater.rt_spec_skips, skips);

            // Written again, without a change.
            fx.updater.set_dirty(i32::try_from(FORMAT0).unwrap());
            run_update(&mut fx);
            skips = fx.updater.rt_spec_skips;
            assert_eq!(types, fx.spec.graphics_state().fragment_output_types);
        }
    }

    #[test]
    fn render_target_setups_are_kept_when_the_channel_is_switched() {
        let mut fx = make_fx();
        fx.mm.map(0, 0x10_0000, 0x4_0000, PteKind::Pitch);

        let a = update_color_targets(&mut fx, 0x10_0000, 2);
        let b = update_color_targets(&mut fx, 0x11_0000, 1);
        assert_eq!((fx.updater.rt_pass_hits, cached_passes(&fx)), (0, 2));

        for switches in 1..=3 {
            // What `GPFifoProcessor::force_all_dirty` does.
            fx.updater.set_all_dirty();
            fx.tm.rebind();
            assert_eq!(fx.updater.rt_passes.bound, None);

            // The one that was set last has to be set again too.
            assert!(Arc::ptr_eq(
                &b,
                &update_color_targets(&mut fx, 0x11_0000, 1)
            ));
            assert_eq!(fx.updater.rt_pass_is_set_hits, 0);
            assert!(Arc::ptr_eq(
                &a,
                &update_color_targets(&mut fx, 0x10_0000, 2)
            ));
            assert!(Arc::ptr_eq(
                &b,
                &update_color_targets(&mut fx, 0x11_0000, 1)
            ));
            assert_eq!(fx.updater.rt_pass_hits, switches * 3);
        }
        assert_eq!(cached_passes(&fx), 2);

        // What happened to the textures on the other channel is still noticed.
        fx.updater.set_all_dirty();
        b.remove_from_pools();
        update_color_targets(&mut fx, 0x11_0000, 1);
        assert_eq!(fx.updater.rt_pass_hits, 9);
        fx.updater.set_all_dirty();
        fx.mm.map(0x4_0000, 0x10_0000, 0x4_0000, PteKind::Pitch);
        assert!(!Arc::ptr_eq(
            &a,
            &update_color_targets(&mut fx, 0x10_0000, 2)
        ));
        assert_eq!(fx.updater.rt_pass_hits, 9);
    }

    /// Setups that the guest does not use again would keep them forever otherwise.
    #[test]
    fn disposed_render_targets_are_not_kept_by_setups() {
        /// Uses another render target than the last frame in each of the next ones.
        fn draw_frames(fx: &mut Fx, count: usize) {
            for frame in 0..count as u32 {
                fx.ctx.advance_frame();
                update_color_targets(fx, 0x12_0000 + (frame & 1) * 0x1000, 1);
            }
        }

        let mut fx = make_fx();
        fx.mm.map(0, 0x10_0000, 0x4_0000, PteKind::Pitch);
        let removed = Arc::downgrade(&update_color_targets(&mut fx, 0x10_0000, 2));
        draw_frames(&mut fx, RT_SWEEP_STEPS * 2);
        assert_eq!(cached_passes(&fx), 3, "nothing was disposed");
        assert_eq!(fx.updater.rt_sweep.step, 0);

        // A sweep is going on already when the textures are disposed.
        crate::image::texture::bump_global_texture_invalidate_gen();
        draw_frames(&mut fx, RT_SWEEP_STEPS / 2);
        assert_eq!(fx.updater.rt_sweep.step, RT_SWEEP_STEPS / 2);
        fx.tc.dispose();
        let kept = update_color_targets(&mut fx, 0x11_0000, 1);
        assert!(
            removed
                .upgrade()
                .is_some_and(|texture| texture.is_disposed())
        );
        assert_eq!(cached_passes(&fx), 4);
        draw_frames(&mut fx, RT_SWEEP_STEPS * 2);
        assert!(removed.upgrade().is_none());
        assert_eq!(cached_passes(&fx), 3);
        let mut lookups = fx.updater.rt_color_cache.iter().flatten().flatten();
        assert!(lookups.all(|entry| !entry.texture.is_disposed()));
        assert_eq!(fx.updater.rt_sweep.step, 0, "nothing is left to do");

        // The others are still found.
        let hits = fx.updater.rt_pass_hits;
        let found = update_color_targets(&mut fx, 0x11_0000, 1);
        assert!(Arc::ptr_eq(&found, &kept));
        assert_eq!(fx.updater.rt_pass_hits, hits + 1);
    }

    #[test]
    fn render_target_setups_with_unmapped_targets_are_found_again() {
        let mut fx = make_fx();
        // Only the first one of two targets is mapped.
        fx.mm.map(0, 0x10_0000, 0x1000, PteKind::Pitch);
        let first = update_color_targets(&mut fx, 0x10_0000, 2);
        let bound_colors = |fx: &Fx| {
            let pass = fx.updater.rt_passes.passes[fx.updater.rt_passes.bound?].as_ref()?;
            Some(pass.colors.iter().flatten().count())
        };
        assert_eq!(bound_colors(&fx), Some(1));
        for _ in 0..2 {
            assert!(Arc::ptr_eq(
                &first,
                &update_color_targets(&mut fx, 0x10_0000, 2)
            ));
        }
        assert_eq!(fx.updater.rt_pass_hits, 2);

        // The second one is used as soon as it is mapped.
        fx.mm.map(0x1000, 0x10_1000, 0x1000, PteKind::Pitch);
        update_color_targets(&mut fx, 0x10_0000, 2);
        assert_eq!(fx.updater.rt_pass_hits, 2);
        assert_eq!(bound_colors(&fx), Some(2));
    }

    #[test]
    fn render_targets_of_different_shapes_do_not_share_a_slot() {
        const ADDRESS: u64 = 0x12_3456_0000;
        const FORMAT: u32 = 0xD5;
        let slot = |width, height, depth, layered| {
            rt_addr_hash(
                ADDRESS,
                FORMAT ^ rt_shape_bits(width, height, depth, layered),
                RT_COLOR_CACHE_SETS - 1,
            )
        };
        let slots: std::collections::HashSet<_> = [
            slot(1920, 1080, 1, false),
            slot(1280, 1080, 1, false),
            slot(1920, 720, 1, false),
            slot(1920, 1080, 6, false),
            slot(1920, 1080, 6, true),
        ]
        .into();
        assert_eq!(slots.len(), 5);
    }

    #[test]
    fn render_target_setups_are_looked_up_again_once_they_are_invalid() {
        let mut fx = make_fx();
        fx.mm.map(0, 0x10_0000, 0x4_0000, PteKind::Pitch);

        let texture = update_color_targets(&mut fx, 0x10_0000, 1);
        let cached_sequence = |fx: &Fx| {
            let pass = fx.updater.rt_passes.passes[fx.updater.rt_passes.bound?].as_ref()?;
            Some(pass.colors[0].as_ref()?.1)
        };
        assert_eq!(cached_sequence(&fx), Some(texture.invalidated_sequence()));

        texture.remove_from_pools();
        assert_ne!(cached_sequence(&fx), Some(texture.invalidated_sequence()));
        update_color_targets(&mut fx, 0x10_0000, 1);
        assert_eq!(cached_sequence(&fx), Some(texture.invalidated_sequence()));
        assert_eq!(cached_passes(&fx), 1);

        // The same address, but other memory.
        let old_gen = validated_remap_gen(&fx);
        fx.mm.map(0x4_0000, 0x10_0000, 0x4_0000, PteKind::Pitch);
        let remapped = update_color_targets(&mut fx, 0x10_0000, 1);
        assert_ne!(validated_remap_gen(&fx), old_gen);
        assert!(!Arc::ptr_eq(&texture, &remapped));
        assert_eq!(fx.updater.rt_passes.invalidated, 2);
    }

    /// [`MemoryManager::remap_generation`] that the bound setup was last checked at.
    fn validated_remap_gen(fx: &Fx) -> Option<u64> {
        let pass = fx.updater.rt_passes.passes[fx.updater.rt_passes.bound?].as_ref()?;
        Some(pass.validated_remap_gen)
    }

    /// Games map and unmap unrelated memory all the time. `BotW` missed 140,619 times
    /// while each of those remaps invalidated all setups at once.
    #[test]
    fn render_target_setups_survive_remaps_of_other_memory() {
        let mut fx = make_fx();
        fx.mm.map(0, 0x10_0000, 0x4_0000, PteKind::Pitch);
        // The second target of `b` is not mapped.
        fx.mm.map(0x8_0000, 0x20_0000, 0x1000, PteKind::Pitch);
        let a = update_color_targets(&mut fx, 0x10_0000, 2);
        let b = update_color_targets(&mut fx, 0x20_0000, 2);
        assert_eq!(cached_passes(&fx), 2);

        for round in 1..=8_u64 {
            fx.mm.map(0x9_0000, 0x100_0000, 0x1000, PteKind::Pitch);
            fx.mm.unmap(0x100_0000, 0x1000);
            let remap_gen = fx.mm.remap_generation();
            for (texture, address) in [(&a, 0x10_0000), (&b, 0x20_0000)] {
                let found = update_color_targets(&mut fx, address, 2);
                assert!(Arc::ptr_eq(texture, &found));
                assert_eq!(validated_remap_gen(&fx), Some(remap_gen));
            }
            assert_eq!(fx.updater.rt_pass_hits, round * 2);
        }
        let passes = &fx.updater.rt_passes;
        assert_eq!((passes.evicted, passes.invalidated), (0, 0));
        assert_eq!(cached_passes(&fx), 2);

        // Only the setup whose own target moved is looked up again.
        fx.mm.map(0xA_0000, 0x10_1000, 0x1000, PteKind::Pitch);
        update_color_targets(&mut fx, 0x20_0000, 2);
        assert_eq!(fx.updater.rt_pass_hits, 17);
        update_color_targets(&mut fx, 0x10_0000, 2);
        assert_eq!(fx.updater.rt_pass_hits, 17);
        let passes = &fx.updater.rt_passes;
        assert_eq!((passes.evicted, passes.invalidated), (0, 1));
    }

    #[test]
    fn depth_stencil_target_setups_follow_their_own_memory_only() {
        const DS: usize = offset_of!(ThreedClassState, rt_depth_stencil_state);
        const DS_SIZE: usize = offset_of!(ThreedClassState, rt_depth_stencil_size);
        type DsRegs = crate::engine::threed::state_gal_structs::RtDepthStencilState;

        let mut fx = make_fx();
        fx.mm.map(0, 0x10_0000, 0x1000, PteKind::Pitch);
        fx.mm.map(0x1_0000, 0x20_0000, 0x1000, PteKind::Pitch);
        for (offset, value) in [
            (DS + offset_of!(DsRegs, address) + 4, 0x20_0000),
            (DS + offset_of!(DsRegs, format), 0x14), // Z24S8
            (DS_SIZE, 16),
            (DS_SIZE + 4, 16),
            (DS_SIZE + 8, 1),
            (offset_of!(ThreedClassState, rt_depth_stencil_enable), 1),
        ] {
            wr(&mut fx.state, offset, value);
        }
        let depth_stencil = |fx: &Fx| {
            let pass = fx.updater.rt_passes.passes[fx.updater.rt_passes.bound?].as_ref()?;
            Some(Arc::clone(&pass.depth_stencil.as_ref()?.0))
        };

        update_color_targets(&mut fx, 0x10_0000, 1);
        let original = depth_stencil(&fx).expect("depth-stencil target");
        assert_eq!(original.info().gpu_address, 0x20_0000);

        fx.mm.map(0x3_0000, 0x100_0000, 0x1000, PteKind::Pitch);
        update_color_targets(&mut fx, 0x10_0000, 1);
        assert_eq!(fx.updater.rt_pass_hits, 1);
        assert!(Arc::ptr_eq(&original, &depth_stencil(&fx).unwrap()));

        fx.mm.map(0x2_0000, 0x20_0000, 0x1000, PteKind::Pitch);
        update_color_targets(&mut fx, 0x10_0000, 1);
        assert_eq!(fx.updater.rt_pass_hits, 1);
        assert!(!Arc::ptr_eq(&original, &depth_stencil(&fx).unwrap()));
        assert_eq!(fx.updater.rt_passes.invalidated, 1);
    }

    #[test]
    fn render_target_lookups_are_checked_again_after_remaps() {
        let mut fx = make_fx();
        fx.mm.map(0, 0x10_0000, 0x1000, PteKind::Pitch);
        let texture = update_color_targets(&mut fx, 0x10_0000, 1);
        let is_found = |fx: &mut Fx| {
            let remap_gen = fx.mm.remap_generation();
            let mut entries = fx.updater.rt_color_cache.iter_mut().flatten().flatten();
            let entry = entries.next().expect("a lookup");
            assert!(entries.next().is_none());
            let key = entry.key;
            let found = entry.find(&key, remap_gen, &fx.mm);
            found.is_some_and(|(found, pa)| Arc::ptr_eq(&found, &texture) && pa == 0)
        };
        assert!(is_found(&mut fx));
        fx.mm.map(0x3_0000, 0x100_0000, 0x1000, PteKind::Pitch);
        assert!(is_found(&mut fx));
        fx.mm.map(0x2_0000, 0x10_0000, 0x1000, PteKind::Pitch);
        assert!(!is_found(&mut fx));
        // Back to the memory that the texture was found in.
        fx.mm.map(0, 0x10_0000, 0x1000, PteKind::Pitch);
        assert!(is_found(&mut fx));
        texture.remove_from_pools();
        assert!(!is_found(&mut fx));
    }

    /// GPU VA of small render target `index`, of which the test memory holds 1024.
    const fn small_target_address(index: usize) -> u32 {
        0x10_0000 + index as u32 * 0x400
    }

    #[test]
    fn least_recently_used_render_target_setup_is_replaced() {
        let mut fx = make_fx();
        for chunk in 0..8u64 {
            fx.mm
                .map(0, 0x10_0000 + chunk * 0x10_0000, 0x10_0000, PteKind::Pitch);
        }
        update_color_targets(&mut fx, small_target_address(0), 1);
        let mut key = fx.updater.rt_passes.passes[fx.updater.rt_passes.bound.unwrap()]
            .as_ref()
            .unwrap()
            .key;
        fx.updater.rt_passes.clear();
        let is_cached = |fx: &Fx, index: usize| {
            let address = u64::from(small_target_address(index));
            let mut passes = fx.updater.rt_passes.passes.iter().flatten();
            passes.any(|known| known.key.colors[0].address == address)
        };

        // Find a set that more targets map to than it has ways.
        let mut sets = vec![Vec::new(); RT_PASS_CACHE_SETS];
        for index in 0..8192 {
            key.colors[0].address = u64::from(small_target_address(index));
            sets[RtPassCache::<MockRenderer>::set_of(key.fast_hash())].push(index);
        }
        let same_set = sets.iter().find(|set| set.len() > RT_PASS_CACHE_WAYS);
        let same_set = &same_set.expect("a set with many targets")[..=RT_PASS_CACHE_WAYS];
        let [p0, p1, others @ .., newest] = same_set else {
            panic!("expected more passes hashing to the same set");
        };
        assert_eq!(others.len() + 2, RT_PASS_CACHE_WAYS);

        // Fill all ways of the set, touch p0 so p1 becomes LRU, then insert the
        // newest: p1 must be evicted while the others remain resident.
        for &pass in [p0, p1].into_iter().chain(others).chain([p0]) {
            update_color_targets(&mut fx, small_target_address(pass), 1);
        }
        assert_eq!(cached_passes(&fx), RT_PASS_CACHE_WAYS);
        assert_eq!(fx.updater.rt_passes.evicted, 0);
        update_color_targets(&mut fx, small_target_address(*newest), 1);
        assert_eq!(fx.updater.rt_passes.evicted, 1);

        assert!(!is_cached(&fx, *p1), "LRU way in set must be evicted");
        for &pass in others.iter().chain([p0, newest]) {
            assert!(is_cached(&fx, pass), "the others must remain cached");
        }
    }

    /// `s2_mkw` missed 382,934 times for setups it had used before, most of whose
    /// textures the smaller lookup caches had lost as well. Going around in circles, a
    /// cache that is only a little too small never finds anything.
    #[test]
    fn hundreds_of_render_target_setups_in_turns_are_found_again() {
        const SETUPS: usize = 480;
        let mut fx = make_fx();
        fx.mm.map(0, 0x10_0000, 0x10_0000, PteKind::Pitch);

        let mut run = |round: usize| {
            for index in 0..SETUPS {
                update_color_targets(&mut fx, small_target_address(index), 1);
            }
            assert_eq!(fx.updater.rt_pass_hits as usize, round * SETUPS);
        };
        for round in 0..3 {
            run(round);
        }
        let passes = &fx.updater.rt_passes;
        assert_eq!((passes.evicted, passes.invalidated), (0, 0));
        assert_eq!(cached_passes(&fx), SETUPS);
    }

    /// Each layer of a shadow map array is a setup of its own if they are drawn one by
    /// one. That of `s2_mkw` has 101 layers.
    #[test]
    fn separately_drawn_layers_are_found_again() {
        const LAYERS: u32 = 101;
        const RT0: usize = offset_of!(ThreedClassState, rt_color_state);
        let mut fx = make_fx();
        fx.mm.map(0, 0x10_0000, 0x10_0000, PteKind::Pitch);
        for round in 0..2 {
            for layer in 0..LAYERS {
                set_color_targets(&mut fx, 0x10_0000, 1);
                wr(&mut fx.state, RT0 + offset_of!(RtColorState, depth), LAYERS);
                wr(
                    &mut fx.state,
                    RT0 + offset_of!(RtColorState, layer_size),
                    0x400 / 4,
                );
                wr(&mut fx.state, offset_of!(ThreedClassState, rt_layer), layer);
                run_group(&mut fx, RENDER_TARGET_STATE_INDEX);
                let bound = fx.tm.get_any_render_target().expect("render target");
                assert_eq!(
                    bound.info().gpu_address,
                    u64::from(small_target_address(layer as usize))
                );
            }
            assert_eq!(fx.updater.rt_pass_hits, round * u64::from(LAYERS));
        }
    }

    #[test]
    fn invalidated_render_target_setups_are_told_apart_from_evicted_ones() {
        let mut fx = make_fx();
        fx.mm.map(0, 0x10_0000, 0x4_0000, PteKind::Pitch);
        let texture = update_color_targets(&mut fx, 0x10_0000, 1);
        update_color_targets(&mut fx, 0x11_0000, 1);
        texture.remove_from_pools();
        update_color_targets(&mut fx, 0x10_0000, 1);
        let passes = &fx.updater.rt_passes;
        assert_eq!((passes.evicted, passes.invalidated), (0, 1));
        assert_eq!(fx.updater.rt_pass_hits, 0);
        assert_eq!(cached_passes(&fx), 2, "it took its own place again");
    }

    #[test]
    fn render_target_setup_tags_are_never_empty_and_independent_of_the_set() {
        type Cache = RtPassCache<MockRenderer>;
        for hash in [1, 0xFFFF_FFFF, 1 << 32, u64::MAX, 0x1234_5678_9ABC_DEF0] {
            assert_ne!(Cache::tag_of(hash), 0);
            assert!(Cache::set_of(hash) < RT_PASS_CACHE_SETS);
            assert_eq!(Cache::tag_of(hash), Cache::tag_of(hash ^ 0x3F));
            assert_eq!(Cache::set_of(hash), Cache::set_of(hash ^ (0xFF << 40)));
        }

        let mut tags = RtPassTags::EMPTY;
        assert_eq!(tags.ways_with(0), u32::MAX);
        assert_eq!(tags.ways_with(7), 0);
        tags.0[0] = 7;
        tags.0[5] = 9;
        tags.0[15] = 7;
        tags.0[31] = 7;
        assert_eq!(tags.ways_with(7), 1 | (1 << 15) | (1 << 31));
        assert_eq!(tags.ways_with(9), 1 << 5);
        assert_eq!(
            tags.ways_with(0),
            !(1u32 | (1 << 5) | (1 << 15) | (1 << 31))
        );
    }

    #[test]
    fn rt_pass_cache_hits_across_32_plus_passes_and_survives_scissor_changes() {
        let mut fx = make_fx();
        // Map enough address space for 40 distinct 128x16 RGBA8 render targets.
        fx.mm.map(0, 0x10_0000, 0x10_0000, PteKind::Pitch);
        const RT0: usize = offset_of!(ThreedClassState, rt_color_state);
        const SCISSOR: usize = offset_of!(ThreedClassState, screen_scissor_state);

        let permutation = (0..8).fold(0, |bits, index| bits | (index << (4 + index * 3)));
        wr(
            &mut fx.state,
            offset_of!(ThreedClassState, rt_control),
            1 | permutation,
        );

        let bind_pass = |fx: &mut Fx, addr: u32, scissor_w: u16| {
            wr(&mut fx.state, SCISSOR, pack_u16x2(0, scissor_w));
            wr(
                &mut fx.state,
                RT0 + offset_of!(RtColorState, address) + 4,
                addr,
            );
            wr(
                &mut fx.state,
                RT0 + offset_of!(RtColorState, width_or_stride),
                128,
            );
            wr(&mut fx.state, RT0 + offset_of!(RtColorState, height), 16);
            wr(&mut fx.state, RT0 + offset_of!(RtColorState, format), 0xD5); // R8G8B8A8Unorm (4bpp -> GOB align = 16)
            wr(&mut fx.state, RT0 + offset_of!(RtColorState, depth), 1);
            run_group(fx, RENDER_TARGET_STATE_INDEX);
        };

        // 1. Scissor-width invariance within a GOB:
        //    For width=128, 4bpp (alignment=16), any scissor width <= 113 resolves
        //    to the same GOB minimum width (113). Changing scissor width from 32 -> 64 -> 96
        //    must hit the cached RtPass every time!
        bind_pass(&mut fx, 0x10_0000, 32);
        let initial_hits = fx.updater.rt_pass_hits;
        assert_eq!(initial_hits, 0);
        for sw in [48u16, 64, 96, 112, 113] {
            bind_pass(&mut fx, 0x10_0000, sw);
        }
        assert_eq!(
            fx.updater.rt_pass_hits, 5,
            "scissor changes resolving to the same GOB width must hit RtPassCache"
        );
        assert_eq!(
            fx.updater.rt_pass_is_set_hits, 5,
            "repeated same-pass draws under scissor changes must hit is_set fast-path"
        );
        assert_eq!(cached_passes(&fx), 1);

        // 2. The hash-indexed cache holds 32+ distinct passes with high hit rate
        //    (the old 8-entry LRU cache would get 0 hits on a 36-pass cycle!).
        // Pick 36 distinct addresses that fit into the ways of their sets (verified
        // deterministically against the live hash) to simulate 36 passes/frame.
        let mut addrs = Vec::with_capacity(36);
        let mut set_counts = [0usize; RT_PASS_CACHE_SETS];
        bind_pass(&mut fx, 0x10_0000, 128);
        let template_key = fx.updater.rt_passes.passes[fx.updater.rt_passes.bound.unwrap()]
            .as_ref()
            .unwrap()
            .key;
        fx.updater.rt_passes.clear();

        for i in 0u32..512 {
            let addr = 0x10_0000 + i * 0x1000;
            let mut k = template_key;
            k.colors[0].address = u64::from(addr);
            let set = RtPassCache::<MockRenderer>::set_of(k.fast_hash());
            if set_counts[set] < RT_PASS_CACHE_WAYS {
                set_counts[set] += 1;
                addrs.push(addr);
                if addrs.len() == 36 {
                    break;
                }
            }
        }
        assert_eq!(addrs.len(), 36);

        let hits_before_prime = fx.updater.rt_pass_hits;
        for &addr in &addrs {
            bind_pass(&mut fx, addr, 128);
        }
        assert_eq!(cached_passes(&fx), 36);
        assert_eq!(fx.updater.rt_pass_hits, hits_before_prime);

        // Replay all 36 passes in cycle: every single pass must hit RtPassCache!
        for &addr in &addrs {
            bind_pass(&mut fx, addr, 128);
        }
        assert_eq!(
            fx.updater.rt_pass_hits,
            hits_before_prime + 36,
            "all 36 distinct passes must hit RtPassCache on replay"
        );
    }

    #[test]
    fn rt_pass_cache_unscaled_pass_hits_is_set_fast_path_at_non_unit_res_scale() {
        let mut fx = make_fx();
        fx.ctx.set_effective_res_scale(0.75);
        fx.mm.map(0, 0x10_0000, 0x4_0000, PteKind::Pitch);

        // Bind a 16x16 color RT (too small for upscaling -> TextureScaleMode::Undesired,
        // so TextureManager settles render_target_scale = 1.0 even while res_scale = 0.75).
        let tex = update_color_targets(&mut fx, 0x10_0000, 1);
        assert_eq!(tex.scale_factor(), 1.0);
        assert_eq!(fx.tm.render_target_scale(), 1.0);
        assert_eq!(fx.updater.rt_pass_hits, 0);
        assert_eq!(fx.updater.rt_pass_is_set_hits, 0);

        let bound_idx = fx.updater.rt_passes.bound.expect("pass cached");
        assert_eq!(
            fx.updater.rt_passes.passes[bound_idx]
                .as_ref()
                .unwrap()
                .expected_scale,
            1.0
        );

        // Repeated binds of the same unscaled pass under res_scale = 0.75 must hit
        // both RtPassCache AND the `is_set` fast-path (skipping set_render_target_*).
        for i in 1..=3 {
            let again = update_color_targets(&mut fx, 0x10_0000, 1);
            assert!(Arc::ptr_eq(&tex, &again));
            assert_eq!(fx.updater.rt_pass_hits, i);
            assert_eq!(
                fx.updater.rt_pass_is_set_hits, i,
                "unscaled pass must hit is_set fast-path when res_scale == 0.75"
            );
        }

        // Changing res_scale invalidates the RtPassKey (cache miss) and re-evaluates.
        fx.ctx.set_effective_res_scale(2.0);
        let after_scale_change = update_color_targets(&mut fx, 0x10_0000, 1);
        assert!(Arc::ptr_eq(&tex, &after_scale_change));
        assert_eq!(
            fx.updater.rt_pass_hits, 3,
            "new res_scale must miss old key"
        );
        let after_scale_hit = update_color_targets(&mut fx, 0x10_0000, 1);
        assert!(Arc::ptr_eq(&tex, &after_scale_hit));
        assert_eq!(fx.updater.rt_pass_hits, 4);
        assert_eq!(fx.updater.rt_pass_is_set_hits, 4);
    }

    #[test]
    fn rt_pass_cache_precomputed_float_mask_and_spec_skip_preserve_semantics() {
        use ryujinx_graphics_shader::enums::AttributeType;

        let mut fx = make_fx();
        fx.mm.map(0, 0x10_0000, 0x4_0000, PteKind::Pitch);
        const RT0: usize = offset_of!(ThreedClassState, rt_color_state);
        const BLEND0: usize = offset_of!(ThreedClassState, blend_state);

        // Configure a float RT (R16G16B16A16Float = 0xCA) with SrcAlpha additive blending
        // and `blend_float_option = 1`.
        let permutation = (0..8).fold(0, |bits, index| bits | (index << (4 + index * 3)));
        wr(
            &mut fx.state,
            offset_of!(ThreedClassState, rt_control),
            1 | permutation,
        );
        wr(
            &mut fx.state,
            offset_of!(ThreedClassState, screen_scissor_state),
            pack_u16x2(0, 16),
        );
        wr(
            &mut fx.state,
            RT0 + offset_of!(RtColorState, address) + 4,
            0x10_0000,
        );
        wr(
            &mut fx.state,
            RT0 + offset_of!(RtColorState, width_or_stride),
            16,
        );
        wr(&mut fx.state, RT0 + offset_of!(RtColorState, height), 16);
        wr(&mut fx.state, RT0 + offset_of!(RtColorState, format), 0xCA); // R16G16B16A16Float
        wr(&mut fx.state, RT0 + offset_of!(RtColorState, depth), 1);

        wr(
            &mut fx.state,
            offset_of!(ThreedClassState, blend_independent),
            1,
        );
        wr(&mut fx.state, offset_of!(ThreedClassState, blend_enable), 1);
        wr(
            &mut fx.state,
            BLEND0 + offset_of!(BlendStateRegs, color_op),
            1, // Add
        );
        wr(
            &mut fx.state,
            BLEND0 + offset_of!(BlendStateRegs, color_src_factor),
            5, // SrcAlpha
        );
        wr(
            &mut fx.state,
            BLEND0 + offset_of!(BlendStateRegs, color_dst_factor),
            6, // OneMinusSrcAlpha
        );
        wr(
            &mut fx.state,
            offset_of!(ThreedClassState, blend_float_option),
            1,
        );

        run_group(&mut fx, BLEND_STATE_INDEX);
        fx.updater
            .update_render_target_specialization(&fx.state, &mut fx.spec);
        assert_eq!(
            fx.spec.graphics_state().fragment_output_types[0],
            AttributeType::FLOAT
        );
        assert_eq!(fx.updater.rt_spec_skips, 0);

        // Identical rt_control + format must hit the specialization fast-skip.
        fx.updater
            .update_render_target_specialization(&fx.state, &mut fx.spec);
        assert_eq!(fx.updater.rt_spec_skips, 1);

        // Prime RtPassCache -> verify precomputed rt_float_mask bit 0 is set.
        run_group(&mut fx, RENDER_TARGET_STATE_INDEX);
        let idx = fx.updater.rt_passes.bound.expect("float pass cached");
        assert_eq!(
            fx.updater.rt_passes.passes[idx]
                .as_ref()
                .unwrap()
                .rt_float_mask,
            1
        );

        // Switch to integer format (R32Uint = 0xE4): specialization must update
        // to UINT (not skip) and rt_float_mask must be 0.
        wr(&mut fx.state, RT0 + offset_of!(RtColorState, format), 0xE4);
        fx.updater
            .update_render_target_specialization(&fx.state, &mut fx.spec);
        assert_eq!(fx.updater.rt_spec_skips, 1);
        assert_eq!(
            fx.spec.graphics_state().fragment_output_types[0],
            AttributeType::UINT
        );

        run_group(&mut fx, RENDER_TARGET_STATE_INDEX);
        let uint_idx = fx.updater.rt_passes.bound.expect("uint pass cached");
        assert_eq!(
            fx.updater.rt_passes.passes[uint_idx]
                .as_ref()
                .unwrap()
                .rt_float_mask,
            0
        );

        // Verify boxed caches keep StateUpdater compact (no inline 14 KiB bloat).
        assert!(
            size_of::<RtPassKey>() <= 320,
            "RtPassKey should remain compact, got {} bytes",
            size_of::<RtPassKey>()
        );
        assert!(
            size_of::<StateUpdater<MockRenderer>>() <= 10240,
            "StateUpdater should stay compact with boxed RT caches, got {} bytes",
            size_of::<StateUpdater<MockRenderer>>()
        );
    }

    /// Only the slots that are or were in use are updated, which has to include
    /// those that are not used anymore.
    #[test]
    fn unused_render_target_slots_are_cleared() {
        let mut fx = make_fx();
        fx.mm.map(0, 0x10_0000, 0x4_0000, PteKind::Pitch);
        assert_eq!(fx.updater.prev_rt_count, TOTAL_RENDER_TARGETS);

        // Only finds the first target, so the others are covered by the count.
        let is_empty = |fx: &Fx| fx.tm.get_any_render_target().is_none();

        // First without, then with a cached setup.
        for _ in 0..2 {
            update_color_targets(&mut fx, 0x10_0000, 3);
            assert_eq!(fx.updater.prev_rt_count, 3);
            set_color_targets(&mut fx, 0x10_0000, 0);
            run_group(&mut fx, RENDER_TARGET_STATE_INDEX);
            assert!(is_empty(&fx));
            assert_eq!(fx.updater.prev_rt_count, 0);
        }
        assert_eq!(cached_passes(&fx), 2);
    }

    // -----------------------------------------------------------------------
    // Shaders
    // -----------------------------------------------------------------------

    #[test]
    fn draws_only_skip_compiling_shaders_if_nobody_will_miss_them() {
        const SCENE_DRAW: AsyncShaderConditions = AsyncShaderConditions {
            enabled: true,
            frame_number: SYNC_SHADER_FRAMES,
            transform_feedback: false,
            rasterizer_discard: false,
            vtg_to_compute: false,
            indexed_or_indirect: true,
            vertex_count: 0,
            samples: 1,
            frame_dump: false,
        };
        assert!(SCENE_DRAW.allow_async());

        let draw_arrays = |vertex_count| AsyncShaderConditions {
            indexed_or_indirect: false,
            vertex_count,
            ..SCENE_DRAW
        };
        for vertex_count in [0, 3, 4, 6] {
            assert!(!draw_arrays(vertex_count).allow_async(), "{vertex_count}");
        }
        assert!(draw_arrays(7).allow_async());

        for conditions in [
            AsyncShaderConditions {
                enabled: false,
                ..SCENE_DRAW
            },
            AsyncShaderConditions {
                frame_number: 4,
                ..SCENE_DRAW
            },
            AsyncShaderConditions {
                transform_feedback: true,
                ..SCENE_DRAW
            },
            AsyncShaderConditions {
                rasterizer_discard: true,
                ..SCENE_DRAW
            },
            AsyncShaderConditions {
                vtg_to_compute: true,
                ..SCENE_DRAW
            },
            AsyncShaderConditions {
                samples: 2,
                ..SCENE_DRAW
            },
            AsyncShaderConditions {
                frame_dump: true,
                ..SCENE_DRAW
            },
        ] {
            assert!(!conditions.allow_async(), "{conditions:?}");
        }
    }

    /// The key may tell apart more states than the shader cache does, but never
    /// fewer.
    #[test]
    fn specialization_key_covers_everything_that_programs_are_matched_by() {
        use ryujinx_graphics_shader::enums::AttributeType;

        type Change = fn(&mut GpuChannelGraphicsState);

        let capabilities = Capabilities {
            needs_fragment_output_specialization: true,
            ..Capabilities::default()
        };
        let key =
            |state: &GpuChannelGraphicsState| GraphicsSpecKey::new(&capabilities, state, |_, _| 0);
        let base = GpuChannelGraphicsState {
            alpha_test_enable: true,
            alpha_to_coverage_enable: true,
            ..Default::default()
        };
        let program = ShaderSpecializationState::new_graphics(&base, None, None);
        let is_match = |state: &GpuChannelGraphicsState| {
            program.matches_graphics(
                &capabilities,
                &GpuChannelPoolState::new(0, 0, 0),
                state,
                false,
                true,
                false,
                false,
                &|_, _| 0,
            )
        };
        assert!(is_match(&base));

        let relevant: [Change; 11] = [
            |state| state.viewport_transform_disable = true,
            |state| state.alpha_to_coverage_dither_enable = true,
            |state| state.depth_mode = true,
            |state| state.alpha_test_enable = false,
            |state| state.alpha_test_compare = CompareOp::Less,
            |state| state.alpha_test_reference = 0.5,
            |state| state.attribute_types[31] = AttributeType::SINT,
            |state| state.has_constant_buffer_draw_parameters = true,
            |state| state.has_unaligned_storage_buffer = true,
            |state| state.fragment_output_types[7] = AttributeType::SINT,
            |state| state.dual_source_blend_enable = true,
        ];
        for (index, change) in relevant.into_iter().enumerate() {
            let mut state = base;
            change(&mut state);
            assert!(!is_match(&state), "change {index}");
            assert!(key(&state) != key(&base), "change {index}");
        }

        let irrelevant: [Change; 2] = [
            |state| state.early_z_force = true,
            |state| state.point_size = 2.0,
        ];
        for (index, change) in irrelevant.into_iter().enumerate() {
            let mut state = base;
            change(&mut state);
            assert!(is_match(&state), "change {index}");
            assert!(key(&state) == key(&base), "change {index}");
        }

        // The alpha test function does not matter while the test is disabled.
        let disabled = GpuChannelGraphicsState::default();
        let other_function = GpuChannelGraphicsState {
            alpha_test_compare: CompareOp::Less,
            alpha_test_reference: 0.5,
            ..disabled
        };
        assert!(key(&disabled) == key(&other_function));

        let other_buffers =
            GraphicsSpecKey::new(&capabilities, &base, |_, stage| u32::from(stage == 4));
        assert!(other_buffers != key(&base));
    }

    #[test]
    fn recent_programs_are_found_by_address_and_state() {
        use crate::engine::test_utils::MockProgram;

        let program = || {
            let state = GpuChannelGraphicsState::default();
            Arc::new(CachedShaderProgram::new(
                Arc::new(MockProgram),
                ShaderSpecializationState::new_graphics(&state, None, None),
                vec![None, None, None, None, None, None],
            ))
        };
        let addresses = |vertex_b| ShaderAddresses {
            vertex_b,
            ..ShaderAddresses::default()
        };
        let key = |depth_mode| {
            GraphicsSpecKey::new(
                &Capabilities::default(),
                &GpuChannelGraphicsState {
                    depth_mode,
                    ..Default::default()
                },
                |_, _| 0,
            )
        };
        let find = |cache: &mut ProgramLookupCache, vertex_b, generation| {
            cache
                .find::<MockRenderer>(&addresses(vertex_b), generation)
                .cloned()
        };

        let mut cache = ProgramLookupCache::new();
        let first = cache.generation::<MockRenderer>(&key(false));
        assert_eq!(cache.generation::<MockRenderer>(&key(false)), first);
        assert!(find(&mut cache, 0x1000, first).is_none());

        let a = program();
        cache.insert::<MockRenderer>(&addresses(0x1000), first, &a);
        assert!(find(&mut cache, 0x1000, first).is_some_and(|found| Arc::ptr_eq(&found, &a)));
        assert!(find(&mut cache, 0x2000, first).is_none());

        let second = cache.generation::<MockRenderer>(&key(true));
        assert_ne!(first, second);
        assert!(find(&mut cache, 0x1000, second).is_none());
        let b = program();
        cache.insert::<MockRenderer>(&addresses(0x1000), second, &b);
        assert!(find(&mut cache, 0x1000, second).is_some_and(|found| Arc::ptr_eq(&found, &b)));

        // Going back to a state leads to its programs again.
        assert_eq!(cache.generation::<MockRenderer>(&key(false)), first);

        cache.clear();
        assert!(find(&mut cache, 0x1000, first).is_none());
        let third = cache.generation::<MockRenderer>(&key(false));
        assert!(third != first && third != second);
    }

    #[test]
    fn programs_with_colliding_hashes_are_kept_until_the_set_is_full() {
        use crate::engine::test_utils::MockProgram;

        let programs: [Arc<CachedShaderProgram>; 6] = std::array::from_fn(|_| {
            let state = GpuChannelGraphicsState::default();
            Arc::new(CachedShaderProgram::new(
                Arc::new(MockProgram),
                ShaderSpecializationState::new_graphics(&state, None, None),
                vec![None, None, None, None, None, None],
            ))
        });
        let found = |cache: &mut ProgramSets<u32>, hash, key| {
            let (program, _) = cache.find(hash, &key, 1)?;
            programs
                .iter()
                .position(|other| Arc::ptr_eq(other, program))
        };

        // The same set, and even the same hash. Zero must not be taken for an empty way.
        let sets = PROGRAM_CACHE_SETS as u64;
        for hashes in [
            [7, 7 + sets, 7 + 2 * sets, 7 + 9 * sets, 7 + 5 * sets],
            [0; 5],
        ] {
            let mut cache = ProgramSets::new(PROGRAM_CACHE_SETS);
            let insert = |cache: &mut ProgramSets<u32>, key: usize| {
                let entry = (key as u32, 1, Arc::clone(&programs[key]), 0);
                cache.insert(hashes[key], entry);
            };
            for key in 0..PROGRAM_CACHE_WAYS {
                assert_eq!(found(&mut cache, hashes[key], key as u32), None);
                insert(&mut cache, key);
            }
            for key in 0..PROGRAM_CACHE_WAYS {
                assert_eq!(found(&mut cache, hashes[key], key as u32), Some(key));
                assert!(cache.find(hashes[key], &(key as u32), 2).is_none());
            }

            // One more replaces the one that was not used for the longest time.
            assert_eq!(found(&mut cache, hashes[0], 0), Some(0));
            insert(&mut cache, 4);
            for (key, expected) in [
                (0, Some(0)),
                (1, None),
                (2, Some(2)),
                (3, Some(3)),
                (4, Some(4)),
            ] {
                assert_eq!(found(&mut cache, hashes[key], key as u32), expected);
            }

            cache.clear();
            for key in 0..5 {
                assert_eq!(found(&mut cache, hashes[key], key as u32), None);
            }
            assert!(cache.programs.iter().all(Option::is_none));
        }
    }

    /// The stamp must change with everything that is part of [`GraphicsSpecKey`], and
    /// should not with anything else.
    #[test]
    fn specialization_stamps_follow_what_programs_are_specialized_for() {
        fn stamp(fx: &mut Fx) -> u64 {
            let graphics_state = fx.spec.graphics_state();
            fx.updater.spec_stamp(graphics_state, &fx.bm, false)
        }

        let mut fx = make_fx();
        fx.mm.map(0x2_0000, 0x20_0000, 0x1000, PteKind::Pitch);
        run_update(&mut fx);
        run_update(&mut fx);
        let mut last = stamp(&mut fx);
        assert_ne!(last, 0);

        let attribute_type = 4 << 27; // Uint
        for (offset, value, is_relevant) in [
            (offset_of!(ThreedClassState, alpha_test_enable), 1, true),
            (offset_of!(ThreedClassState, alpha_test_func), 2, true),
            (offset_of!(ThreedClassState, alpha_test_func), 2, false),
            (offset_of!(ThreedClassState, y_control), 1, true),
            (
                offset_of!(ThreedClassState, vertex_attrib_state),
                attribute_type,
                true,
            ),
            (offset_of!(ThreedClassState, patch_vertices), 4, true),
            (offset_of!(ThreedClassState, tess_mode), 1, true),
            (offset_of!(ThreedClassState, line_width_smooth), 4, false),
            (offset_of!(ThreedClassState, blend_enable), 1, false),
        ] {
            write_register(&mut fx, offset, value);
            run_update(&mut fx);
            let new = stamp(&mut fx);
            assert_eq!(new != last, is_relevant, "register {offset:#x}");
            last = new;
        }

        // Only which buffers are used matters, not what they are.
        for (address, is_relevant) in [(0x20_0000, true), (0x20_0100, false), (0, true)] {
            fx.bm
                .set_graphics_uniform_buffer(&mut fx.bc, &fx.mm, 0, 1, address, 0x100);
            let new = stamp(&mut fx);
            assert_eq!(new != last, is_relevant, "address {address:#x}");
            last = new;
        }

        // The draw manager sets this one by itself.
        fx.spec.set_has_constant_buffer_draw_parameters(true);
        assert_ne!(stamp(&mut fx), last);
        fx.spec.set_has_constant_buffer_draw_parameters(false);
        assert_eq!(stamp(&mut fx), last);
        let graphics_state = *fx.spec.graphics_state();
        assert_ne!(fx.updater.spec_stamp(&graphics_state, &fx.bm, true), last);
    }

    /// Points the vertex shader to a program that does nothing.
    fn set_guest_shader(fx: &mut Fx) {
        const SCHEDULING: u64 = 0x001f_c400_fe20_07f6;
        const EXIT: u64 = 0xe300_0000_0007_000f;
        const PA: u64 = 0x4_0000;
        const VA: u32 = 0x40_0000;

        let mut code = [0u64; 14];
        code[0] = 1 | (1 << 10); // Vertex shader header
        code[10..].copy_from_slice(&[SCHEDULING, EXIT, EXIT, EXIT]);
        fx.mm.map(PA, u64::from(VA), 0x1000, PteKind::Pitch);
        fx.phys
            .write_untracked(PA, &code.map(u64::to_le_bytes).concat());
        wr(
            &mut fx.state,
            offset_of!(ThreedClassState, shader_base_address) + 4,
            VA,
        );
    }

    /// Updates the shader for an indexed draw.
    fn update_shader(fx: &mut Fx) {
        fx.draw.draw_indexed = true;
        run_group(fx, SHADER_STATE_INDEX);
    }

    /// Code of a program that does nothing either, but is not that of
    /// [`set_guest_shader`].
    fn other_guest_code() -> Vec<u8> {
        const SCHEDULING: u64 = 0x001f_c400_fe20_07f6;
        const NOP: u64 = 0x50b0_0000_0007_0f00;
        const EXIT: u64 = 0xe300_0000_0007_000f;

        let mut code = [0u64; 14];
        code[0] = 1 | (1 << 10); // Vertex shader header
        code[10..].copy_from_slice(&[SCHEDULING, NOP, EXIT, EXIT]);
        code.map(u64::to_le_bytes).concat()
    }

    /// The program that a draw with the current state gets.
    fn program_of_draw(fx: &mut Fx) -> Arc<CachedShaderProgram> {
        run_update(fx);
        fx.updater.current_shader.clone().expect("program is bound")
    }

    /// No register tells that the guest loaded another shader to the same address.
    #[test]
    fn programs_are_not_used_for_other_code_at_the_same_address() {
        const PA: u64 = 0x4_0000;
        const OTHER_PA: u64 = 0x5_0000;
        const VA: u64 = 0x40_0000;

        let mut fx = make_fx();
        set_guest_shader(&mut fx);
        let mut original = vec![0; other_guest_code().len()];
        crate::memory::memory_manager::PhysicalMemoryOps::read(&*fx.phys, PA, &mut original);

        fx.updater.force_dirty(SHADER_STATE_INDEX);
        let first = program_of_draw(&mut fx);
        assert!(Arc::ptr_eq(&program_of_draw(&mut fx), &first));
        assert!(!fx.updater.is_group_dirty(SHADER_STATE_INDEX));

        // Overwritten by an engine, and then by the guest.
        fx.phys.write_untracked(PA, &other_guest_code());
        let second = program_of_draw(&mut fx);
        assert!(!Arc::ptr_eq(&second, &first));
        fx.phys.write_tracked_resource(PA, &original);
        assert!(Arc::ptr_eq(&program_of_draw(&mut fx), &first));
        fx.phys.write_tracked_resource(PA, &other_guest_code());
        assert!(Arc::ptr_eq(&program_of_draw(&mut fx), &second));
        fx.phys.write_tracked_resource(PA, &original);
        assert!(Arc::ptr_eq(&program_of_draw(&mut fx), &first));

        // Replaced by mapping something else.
        fx.phys.write_untracked(OTHER_PA, &other_guest_code());
        assert!(Arc::ptr_eq(&program_of_draw(&mut fx), &first));
        fx.mm.map(OTHER_PA, VA, 0x1000, PteKind::Pitch);
        assert!(Arc::ptr_eq(&program_of_draw(&mut fx), &second));
        fx.mm.map(PA, VA, 0x1000, PteKind::Pitch);
        assert!(Arc::ptr_eq(&program_of_draw(&mut fx), &first));

        // Draws after that go by the registers again.
        let hits = fx.updater.shader_fast_hits;
        run_update(&mut fx);
        assert_eq!(fx.updater.shader_fast_hits, hits, "nothing is dirty");
        update_shader(&mut fx);
        assert_eq!(fx.updater.shader_fast_hits, hits + 1);
    }

    /// Only the code of the programs in use matters.
    #[test]
    fn unrelated_changes_do_not_invalidate_programs() {
        let mut fx = make_fx();
        set_guest_shader(&mut fx);
        fx.updater.force_dirty(SHADER_STATE_INDEX);
        let _ = program_of_draw(&mut fx);

        let generation = fx.mm.graphics_code_generation();
        fx.phys.write_untracked(0x6_0000, &[1; 0x100]);
        fx.phys.write_tracked_resource(0x6_0000, &[2; 0x100]);
        fx.mm.map(0x6_0000, 0x60_0000, 0x1000, PteKind::Pitch);
        fx.mm.unmap(0x60_0000, 0x1000);
        assert_eq!(fx.mm.graphics_code_generation(), generation);
        assert!(!fx.updater.has_graphics_code_changed(&fx.mm));
    }

    #[test]
    fn transform_feedback_programs_are_only_used_for_the_same_transform_feedback() {
        const ENABLE: usize = offset_of!(ThreedClassState, tf_enable);
        const TF_STATE: usize = offset_of!(ThreedClassState, tf_state);
        const COUNT: usize = TF_STATE + offset_of!(TfState, varyings_count);
        const STRIDE: usize = TF_STATE + offset_of!(TfState, stride);
        const LOCATIONS: usize = offset_of!(ThreedClassState, tf_varying_locations);

        let mut fx = make_fx();
        set_guest_shader(&mut fx);
        wr(&mut fx.state, COUNT, 4);
        wr(&mut fx.state, STRIDE, 16);
        wr(&mut fx.state, LOCATIONS, 0x1F1E_1D1C); // Position
        fx.updater.force_dirty(SHADER_STATE_INDEX);
        let normal = program_of_draw(&mut fx);

        wr(&mut fx.state, ENABLE, 1);
        let feedback = program_of_draw(&mut fx);
        assert!(!Arc::ptr_eq(&feedback, &normal));
        assert!(Arc::ptr_eq(&program_of_draw(&mut fx), &feedback));

        wr(&mut fx.state, STRIDE, 32);
        let wider = program_of_draw(&mut fx);
        assert!(!Arc::ptr_eq(&wider, &feedback));
        assert!(!Arc::ptr_eq(&wider, &normal));

        // All of them are still there.
        wr(&mut fx.state, ENABLE, 0);
        assert!(Arc::ptr_eq(&program_of_draw(&mut fx), &normal));
        wr(&mut fx.state, ENABLE, 1);
        assert!(Arc::ptr_eq(&program_of_draw(&mut fx), &wider));
        wr(&mut fx.state, STRIDE, 16);
        assert!(Arc::ptr_eq(&program_of_draw(&mut fx), &feedback));
    }

    /// Games switch between the channels of an address space several times per frame.
    #[test]
    fn channel_switches_only_forget_translations_of_other_address_spaces() {
        const PA: u64 = 0x8000;
        const VA: u32 = 0x1_0000;
        const VB_ADDRESS: usize = offset_of!(ThreedClassState, vertex_buffer_state)
            + offset_of!(VertexBufferState, address)
            + 4;
        const VB_END: usize = offset_of!(ThreedClassState, vertex_buffer_end_address) + 4;
        const IB_STATE: usize = offset_of!(ThreedClassState, index_buffer_state);
        const IB_ADDRESS: usize = IB_STATE + offset_of!(IndexBufferRegs, address) + 4;
        const IB_END: usize = IB_STATE + offset_of!(IndexBufferRegs, end_address) + 4;
        const IB_TYPE: usize = IB_STATE + offset_of!(IndexBufferRegs, index_type);

        let mut fx = make_fx();
        set_guest_shader(&mut fx);
        fx.mm.map(PA, u64::from(VA), 0x4000, PteKind::Pitch);
        let vb_control = offset_of!(ThreedClassState, vertex_buffer_state);
        wr(&mut fx.state, vb_control, 16 | (1 << 12));
        wr(&mut fx.state, VB_ADDRESS, VA);
        wr(&mut fx.state, VB_END, VA + 0xFFF);
        wr(&mut fx.state, IB_ADDRESS, VA + 0x2000);
        wr(&mut fx.state, IB_END, VA + 0x2FFF);
        wr(&mut fx.state, IB_TYPE, 1);
        fx.draw.draw_indexed = true;
        fx.draw.index_count = 64;
        fx.updater.set_all_dirty();
        let _ = program_of_draw(&mut fx);

        let has_translations = |fx: &Fx| {
            (
                fx.updater.vb_slot_cache[0].is_some(),
                !fx.updater.ib_l0_cache_empty,
            )
        };
        assert_eq!(has_translations(&fx), (true, true));

        // The host has other state now, but everything is where it was.
        fx.updater.set_all_dirty();
        assert!(fx.updater.current_shader.is_none());
        assert_eq!(fx.updater.host_synced, 0);
        assert!(fx.updater.is_group_dirty(VERTEX_BUFFER_STATE_INDEX));
        assert!(fx.updater.is_group_dirty(SHADER_STATE_INDEX));
        assert_eq!(has_translations(&fx), (true, true));
        let hits = fx.updater.vb_fast_hits;
        let _ = program_of_draw(&mut fx);
        assert!(fx.updater.vb_fast_hits > hits);
        assert_eq!(has_translations(&fx), (true, true));

        // Nothing is at the same address in another address space, until it is mapped.
        fx.mm = Arc::new(MemoryManager::new(Box::new(Arc::clone(&fx.phys))));
        set_guest_shader(&mut fx);
        fx.updater.set_all_dirty();
        let hits = fx.updater.vb_fast_hits;
        run_update(&mut fx);
        assert_eq!(fx.updater.vb_fast_hits, hits);
        assert_eq!(fx.updater.translations_mm_id, fx.mm.id());
    }

    #[test]
    fn default_async_config_does_not_skip_cold_indexed_draws() {
        let mut fx = make_fx();
        set_guest_shader(&mut fx);
        for _ in 0..SYNC_SHADER_FRAMES {
            fx.ctx.advance_frame();
        }
        fx.draw.index_count = 36;
        update_shader(&mut fx);
        assert!(!fx.draw.shader_compiling);
        assert!(fx.updater.current_shader.is_some());
    }

    #[test]
    fn first_frames_wait_for_their_shaders() {
        let mut fx = make_fx_async_skip_draw();
        set_guest_shader(&mut fx);
        for _ in 1..SYNC_SHADER_FRAMES {
            fx.ctx.advance_frame();
        }
        fx.draw.index_count = 36;
        update_shader(&mut fx);
        assert!(!fx.draw.shader_compiling);
        assert!(fx.updater.current_shader.is_some());
    }

    #[test]
    fn shader_stays_dirty_until_it_was_compiled_in_the_background() {
        let mut fx = make_fx_async_skip_draw();
        set_guest_shader(&mut fx);
        for _ in 0..SYNC_SHADER_FRAMES {
            fx.ctx.advance_frame();
        }
        fx.draw.index_count = 36;

        update_shader(&mut fx);
        assert!(fx.draw.shader_compiling);
        assert!(fx.updater.current_shader.is_none());
        assert!(fx.updater.is_group_dirty(SHADER_STATE_INDEX));

        // What the next draws do.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
        while fx.draw.shader_compiling {
            assert!(std::time::Instant::now() < deadline, "never compiled");
            std::thread::sleep(std::time::Duration::from_millis(1));
            let mut deps = deps!(fx);
            fx.updater.update_mask(
                1 << SHADER_STATE_INDEX,
                &fx.state,
                &mut fx.draw,
                &mut fx.spec,
                &fx.blend,
                &mut deps,
            );
        }
        let compiled = fx.updater.current_shader.clone().expect("no program");
        assert!(!fx.updater.is_group_dirty(SHADER_STATE_INDEX));

        // It is there right away from now on, even for draws that would wait for it.
        update_shader(&mut fx);
        assert!(!fx.draw.shader_compiling);
        fx.draw.draw_indexed = false;
        fx.draw.draw_vertex_count = 3;
        fx.updater.force_shader_update();
        run_group(&mut fx, SHADER_STATE_INDEX);
        assert!(
            fx.updater
                .current_shader
                .as_ref()
                .is_some_and(|current| Arc::ptr_eq(current, &compiled))
        );
    }

    #[test]
    fn small_draws_wait_for_their_shaders() {
        let mut fx = make_fx_async_skip_draw();
        set_guest_shader(&mut fx);
        for _ in 0..SYNC_SHADER_FRAMES {
            fx.ctx.advance_frame();
        }
        fx.draw.draw_vertex_count = MAX_SYNC_SHADER_VERTICES;
        run_group(&mut fx, SHADER_STATE_INDEX);
        assert!(!fx.draw.shader_compiling);
        assert!(fx.updater.current_shader.is_some());
    }

    #[test]
    fn small_indexed_draws_wait_for_their_shaders_even_with_skip_draw() {
        let mut fx = make_fx_async_skip_draw();
        set_guest_shader(&mut fx);
        for _ in 0..SYNC_SHADER_FRAMES {
            fx.ctx.advance_frame();
        }
        fx.draw.index_count = MAX_SYNC_SHADER_VERTICES;
        update_shader(&mut fx);
        assert!(!fx.draw.shader_compiling);
        assert!(fx.updater.current_shader.is_some());
    }

    #[test]
    fn set_all_dirty_and_force_shader_update_clear_current_shader() {
        let mut fx = make_fx();
        fx.updater.force_shader_update();
        assert!(fx.updater.is_group_dirty(SHADER_STATE_INDEX));
        assert!(fx.updater.current_shader.is_none());

        fx.updater.set_all_dirty();
        assert!(fx.updater.is_group_dirty(SHADER_STATE_INDEX));
        assert!(fx.updater.is_group_dirty(RENDER_TARGET_STATE_INDEX));
        assert!(fx.updater.current_shader.is_none());
    }

    #[test]
    fn compute_dispatch_only_marks_the_program_as_replaced() {
        let mut fx = make_fx();
        fx.updater.update_tracker.update(u64::MAX, |_| {});
        fx.updater.notify_compute_dispatch();
        assert!(fx.updater.program_replaced);
        assert!(!fx.updater.is_group_dirty(SHADER_STATE_INDEX));
    }

    #[test]
    fn index_range_only_dirties_the_index_buffer_when_it_changes() {
        const IB: usize = offset_of!(ThreedClassState, index_buffer_state);
        const ADDRESS_LOW: usize = IB + offset_of!(IndexBufferRegs, address) + 4;
        const INDEX_TYPE: usize = IB + offset_of!(IndexBufferRegs, index_type);

        fn requires_update(fx: &mut Fx, first_index: i32, index_count: i32) -> bool {
            let deps = deps!(fx);
            fx.updater
                .require_index_range(&fx.state, first_index, index_count, &deps);
            fx.updater.is_group_dirty(INDEX_BUFFER_STATE_INDEX)
        }

        let mut fx = make_fx();
        fx.mm.map(0x2000, 0x1000, 0x2000, PteKind::Pitch);
        wr(&mut fx.state, ADDRESS_LOW, 0x1000);
        wr(&mut fx.state, INDEX_TYPE, 1); // UShort
        fx.updater.update_tracker.update(u64::MAX, |_| {});

        // Nothing programmed yet.
        assert!(requires_update(&mut fx, 2, 6));
        fx.draw.first_index = 2;
        fx.draw.index_count = 6;
        run_group(&mut fx, INDEX_BUFFER_STATE_INDEX);
        assert!(!requires_update(&mut fx, 2, 6));

        assert!(requires_update(&mut fx, 2, 9));
        fx.draw.index_count = 9;
        run_group(&mut fx, INDEX_BUFFER_STATE_INDEX);
        assert!(!requires_update(&mut fx, 2, 9));
        // Smaller range within the already-bound covering size (22 B) stays clean.
        assert!(!requires_update(&mut fx, 0, 9));
        // Extending past the covering size (26 B > 22 B) marks dirty.
        assert!(requires_update(&mut fx, 4, 9));
        fx.draw.first_index = 4;
        run_group(&mut fx, INDEX_BUFFER_STATE_INDEX);
        assert!(!requires_update(&mut fx, 4, 9));

        wr(&mut fx.state, INDEX_TYPE, 2); // UInt
        assert!(requires_update(&mut fx, 2, 9));
        run_group(&mut fx, INDEX_BUFFER_STATE_INDEX);
        assert!(!requires_update(&mut fx, 2, 9));

        wr(&mut fx.state, ADDRESS_LOW, 0x1800);
        assert!(requires_update(&mut fx, 2, 9));
        run_group(&mut fx, INDEX_BUFFER_STATE_INDEX);

        // The address may translate to something else now.
        fx.mm.map(0x8000, 0x1000, 0x2000, PteKind::Pitch);
        assert!(requires_update(&mut fx, 2, 9));
        run_group(&mut fx, INDEX_BUFFER_STATE_INDEX);
        assert!(!requires_update(&mut fx, 2, 9));

        // Another channel may have programmed the host since.
        fx.updater.set_all_dirty();
        fx.updater.update_tracker.update(u64::MAX, |_| {});
        assert!(requires_update(&mut fx, 2, 9));
    }

    /// Installs a program whose vertex shader reads a storage buffer, with its
    /// descriptor at word `cb_offset` of constant buffer `cb_slot`.
    fn install_program_with_ssbo(fx: &mut Fx, cb_slot: u8, cb_offset: u16) {
        use crate::engine::test_utils::MockProgram;
        use crate::shader::CachedShaderStage;
        use ryujinx_graphics_shader::descriptors::BufferDescriptor;
        use ryujinx_graphics_shader::enums::{BufferUsageFlags, ShaderStage};
        use ryujinx_graphics_shader::program::ShaderProgramInfo;

        let vertex = CachedShaderStage {
            info: Some(ShaderProgramInfo {
                c_buffers: Vec::new(),
                s_buffers: vec![BufferDescriptor::with_storage(
                    0,
                    0,
                    0,
                    cb_slot,
                    cb_offset,
                    BufferUsageFlags::empty(),
                )],
                textures: Vec::new(),
                images: Vec::new(),
                stage: ShaderStage::Vertex,
                geometry_vertices_per_primitive: 0,
                geometry_max_output_vertices: 0,
                threads_per_input_primitive: 0,
                uses_frag_coord: false,
                uses_instance_id: false,
                uses_draw_parameters: false,
                uses_rt_layer: false,
                clip_distances_written: 0,
                fragment_output_map: 0,
                uses_global_bda: false,
                uses_global_bda_write: false,
                uses_hmma: false,
            }),
            code: None,
            cb1_data: None,
        };
        let gs = GpuChannelGraphicsState::default();
        let spec = ShaderSpecializationState::new_graphics(&gs, None, None);
        let shaders = vec![None, Some(vertex), None, None, None, None];
        fx.updater.current_shader = Some(Arc::new(CachedShaderProgram::new(
            Arc::new(MockProgram),
            spec,
            shaders,
        )));
        fx.updater.storage_buffers_source = None;
        fx.updater.ssbo_cb_track_bufs.clear();
        fx.updater.ssbo_cb_track_valid = false;
        fx.updater.ssbo_cb_track_failed = None;
    }

    /// Updates the storage buffers and returns the address of the first one.
    fn update_ssbo(fx: &mut Fx) -> u64 {
        let mut deps = deps!(fx);
        fx.updater.update_storage_buffers(&mut deps);
        fx.bm.get_graphics_storage_buffer_address(0, 0)
    }

    #[test]
    fn storage_buffer_descriptors_are_only_read_again_when_they_may_differ() {
        const CB: u64 = 0x4000;
        const CB_SLOT: u8 = 2;

        fn write_descriptor(fx: &Fx, cb_pa: u64, gpu_va: u32) {
            let mut bytes = [0u8; 16];
            bytes[..4].copy_from_slice(&gpu_va.to_le_bytes());
            bytes[8..12].copy_from_slice(&0x100u32.to_le_bytes());
            fx.phys.write_untracked(cb_pa + 0x20, &bytes);
        }

        let mut fx = make_fx();
        fx.mm.map(CB, 0x1000, 0x2000, PteKind::Pitch);
        fx.mm.map(0x10000, 0x10000, 0x10000, PteKind::Pitch);
        fx.bm.set_graphics_uniform_buffer(
            &mut fx.bc,
            &fx.mm,
            0,
            usize::from(CB_SLOT),
            0x1000,
            0x100,
        );
        install_program_with_ssbo(&mut fx, CB_SLOT, 8);

        write_descriptor(&fx, CB, 0x10000);
        assert_eq!(update_ssbo(&mut fx), 0x10000);

        // Nothing announced the change. Eager CB tracking tracks CPU-only CBs
        // by `guest_cpu_write_gen`, so GPU-internal `advance_sequence()` alone
        // stays on the Tier-1 fast path until a CPU write boundary is announced.
        write_descriptor(&fx, CB, 0x11000);
        assert_eq!(update_ssbo(&mut fx), 0x10000);
        fx.ctx.advance_sequence();
        assert_eq!(update_ssbo(&mut fx), 0x10000);

        // Announcing a guest CPU write boundary invalidates Tier-1 immediately.
        fx.ctx.bump_guest_cpu_write_gen();
        assert_eq!(update_ssbo(&mut fx), 0x11000);

        // Another constant buffer.
        write_descriptor(&fx, CB + 0x1000, 0x12000);
        fx.bm.set_graphics_uniform_buffer(
            &mut fx.bc,
            &fx.mm,
            0,
            usize::from(CB_SLOT),
            0x2000,
            0x100,
        );
        assert_eq!(update_ssbo(&mut fx), 0x12000);

        // Another mapping.
        fx.mm.map(0x20000, 0x10000, 0x10000, PteKind::Pitch);
        assert_eq!(update_ssbo(&mut fx), 0x22000);
    }

    /// The handle comes from the program that is bound for the draw, along with the constant
    /// buffers and the storage buffer that it needs.
    #[test]
    fn computed_texture_handles_are_evaluated_for_the_bound_program() {
        use crate::engine::test_utils::MockProgram;
        use crate::shader::CachedShaderStage;
        use ryujinx_graphics_shader::descriptors::TextureDescriptor;
        use ryujinx_graphics_shader::enums::{
            SamplerType, ShaderStage, TextureFormat, TextureHandleType, TextureUsageFlags,
        };
        use ryujinx_graphics_shader::program::ShaderProgramInfo;
        use ryujinx_graphics_shader::translation::handle_expr::{
            HandleArg, HandleNode, HandleStorage,
        };

        const POOL: u64 = 0x20000;
        const SAMPLERS: u64 = 0x22000;
        const TABLE: u64 = 0x24000;

        /// Installs a program with a texture whose handle is at the word of the table
        /// that `c4[word]` selects.
        fn install(fx: &mut Fx, word: u16) {
            let expr = HandleExpr::new(vec![
                HandleNode::Cbuf {
                    slot: 4,
                    offset: word,
                },
                HandleNode::Storage {
                    buffer: HandleStorage {
                        cbuf_slot: 0,
                        cbuf_offset: 8,
                        base_mask: -1,
                    },
                    word_offset: HandleArg::Node(0),
                },
            ]);
            let texture = TextureDescriptor {
                handle_expr: Some(Arc::new(expr.unwrap())),
                ..TextureDescriptor::new(
                    2,
                    0,
                    SamplerType::TEXTURE_2D,
                    TextureFormat::Unknown,
                    0,
                    texture_handle::pack_offsets(0, 0, TextureHandleType::Computed),
                    1,
                    false,
                    TextureUsageFlags::empty(),
                )
            };
            let fragment = ShaderProgramInfo {
                textures: vec![texture],
                stage: ShaderStage::Fragment,
                ..ShaderProgramInfo::default()
            };
            let gs = GpuChannelGraphicsState::default();
            let mut shaders: Vec<_> = (0..5).map(|_| None).collect();
            shaders.push(Some(CachedShaderStage::new(Some(fragment), None, None)));
            let program = CachedShaderProgram::new(
                Arc::new(MockProgram),
                ShaderSpecializationState::new_graphics(&gs, None, None),
                shaders,
            );
            fx.tm.set_graphics_bindings(&program.bindings);
            fx.updater.current_shader = Some(Arc::new(program));
        }

        /// The addresses of the textures that a draw uses.
        fn commit(fx: &mut Fx) -> Vec<u64> {
            fx.ctx.advance_sequence();
            let mut deps = deps!(fx);
            fx.updater.commit_texture_bindings(&mut deps);
            let textures = fx.tm.graphics().bound_single_textures(5);
            textures.iter().map(|t| t.info().gpu_address).collect()
        }

        let mut fx = make_fx();
        fx.mm.map(0x1000, 0x1000, 0x40000, PteKind::Pitch);
        let write = |fx: &Fx, address: u64, words: &[u32]| {
            for (i, word) in (0..).zip(words) {
                fx.phys
                    .write_untracked(address + i * 4, &word.to_le_bytes());
            }
        };
        // 8x8 RGBA8 textures for the handles 1 to 3.
        let texture_address = |id: u64| 0x28000 + id * 0x1000;
        for id in 1..4 {
            let format = 0x08 | (2 << 7) | (2 << 10) | (2 << 13) | (2 << 16);
            let words = [format, texture_address(id) as u32, 0, 0, 7 | (1 << 23), 7];
            write(&fx, POOL + id * 0x20, &words);
        }
        write(&fx, TABLE, &[1, 2, 3, 1]);
        // Only the first three words of the table are in bounds.
        write(&fx, 0x4000 + 8 * 4, &[TABLE as u32, 0, 0xc, 0]);
        write(&fx, 0x5000, &[0, 1, 2, 3]);
        for (slot, address) in [(0, 0x4000), (4, 0x5000)] {
            fx.bm
                .set_graphics_uniform_buffer(&mut fx.bc, &fx.mm, 4, slot, address, 0x100);
        }
        fx.tm.set_graphics_texture_pool(POOL, 63);
        fx.tm
            .set_graphics_sampler_pool(SAMPLERS, 63, SamplerIndex::Independently);

        for (word, id) in [(0, 1), (1, 2), (2, 3), (1, 2)] {
            install(&mut fx, word);
            assert_eq!(commit(&mut fx), [texture_address(id)]);
        }
        // Not in the table, which gives a handle for a texture that does not exist.
        install(&mut fx, 3);
        assert_ne!(commit(&mut fx), [texture_address(1)]);

        // Without the constant buffer that has the descriptor.
        install(&mut fx, 0);
        assert_eq!(commit(&mut fx), [texture_address(1)]);
        let address =
            |fx: &Fx, stage, slot, word| graphics_cbuf_word_address(&fx.bm, stage, slot, word);
        assert_eq!(address(&fx, 5, 0, 8), Some(0x4020));
        assert_eq!(address(&fx, 5, 4, 0x3f), Some(0x50fc));
        for (stage, slot, word) in [(5, 4, 0x40), (5, 4, -1), (5, 3, 0), (5, -1, 0), (5, 18, 0)] {
            assert_eq!(address(&fx, stage, slot, word), None);
        }
        assert_eq!(address(&fx, 1, 0, 8), None);
        assert_eq!(address(&fx, 6, 0, 8), None);
    }

    /// The bindings of the previous program would be updated otherwise.
    #[test]
    fn bindings_are_not_committed_while_the_shader_is_compiling() {
        fn commit(fx: &mut Fx) -> u64 {
            let mut deps = deps!(fx);
            fx.updater.commit_bindings(
                &fx.state,
                &mut fx.draw,
                &mut fx.spec,
                &fx.blend,
                &mut deps,
                false,
                false,
            );
            fx.bm.get_graphics_storage_buffer_address(0, 0)
        }

        let mut fx = make_fx();
        fx.mm.map(0x4000, 0x1000, 0x1000, PteKind::Pitch);
        fx.mm.map(0x10000, 0x10000, 0x10000, PteKind::Pitch);
        fx.bm
            .set_graphics_uniform_buffer(&mut fx.bc, &fx.mm, 0, 2, 0x1000, 0x100);
        install_program_with_ssbo(&mut fx, 2, 8);
        fx.phys.write_untracked(0x4020, &0x10000u32.to_le_bytes());
        fx.phys.write_untracked(0x4028, &0x100u32.to_le_bytes());

        fx.draw.shader_compiling = true;
        assert_ne!(commit(&mut fx), 0x10000);
        fx.draw.shader_compiling = false;
        assert_eq!(commit(&mut fx), 0x10000);
    }

    /// Draws that read memory through raw addresses see what the guest wrote ahead of a
    /// barrier, although it is only uploaded after that. Without a barrier, they do not
    /// ask for it, so that backends need not end the render pass.
    #[test]
    fn raw_reads_see_guest_writes_from_before_the_last_barrier() {
        use crate::engine::channel_context::RendererBufferOps;
        use crate::gpu_context::GuestBarrier;
        use crate::gpu_context::tests::{
            BufferCall, MockProgram as Program, MockRenderer as Recorder, make_test_gpu_context,
            take_buffer_calls,
        };
        use crate::shader::CachedShaderStage;
        use ryujinx_graphics_shader::enums::ShaderStage;
        use ryujinx_graphics_shader::program::ShaderProgramInfo;

        const PA: u64 = 0x2000;
        const VA: u64 = 0x4000;

        fn install_program(fx: &mut Fx<Recorder>, uses_global_bda: bool) {
            let vertex = CachedShaderStage {
                info: Some(ShaderProgramInfo {
                    c_buffers: Vec::new(),
                    s_buffers: Vec::new(),
                    textures: Vec::new(),
                    images: Vec::new(),
                    stage: ShaderStage::Vertex,
                    geometry_vertices_per_primitive: 0,
                    geometry_max_output_vertices: 0,
                    threads_per_input_primitive: 0,
                    uses_frag_coord: false,
                    uses_instance_id: false,
                    uses_draw_parameters: false,
                    uses_rt_layer: false,
                    clip_distances_written: 0,
                    fragment_output_map: 0,
                    uses_global_bda,
                    uses_global_bda_write: false,
                    uses_hmma: false,
                }),
                code: None,
                cb1_data: None,
            };
            let gs = GpuChannelGraphicsState::default();
            fx.updater.current_shader = Some(Arc::new(CachedShaderProgram::new(
                Arc::new(Program),
                ShaderSpecializationState::new_graphics(&gs, None, None),
                vec![None, Some(vertex), None, None, None, None],
            )));
        }

        /// Prepares a draw, and returns what the renderer got, other than uploads of
        /// the emulator itself.
        fn commit(fx: &mut Fx<Recorder>) -> Vec<BufferCall> {
            let _ = take_buffer_calls();
            let mut deps = deps!(fx);
            fx.updater.commit_bindings(
                &fx.state,
                &mut fx.draw,
                &mut fx.spec,
                &fx.blend,
                &mut deps,
                false,
                false,
            );
            let mut calls = take_buffer_calls();
            calls.retain(|&call| call != BufferCall::HostWrite);
            calls
        }

        /// Like a constant buffer update: to guest memory, and uploaded later.
        fn engine_write(fx: &mut Fx<Recorder>, value: u8) {
            fx.phys.write_untracked(PA, &[value; 4]);
            fx.guest_writes.record_gpu_va(&fx.mm, VA, 4);
            fx.bc.force_dirty_gpu_va(&fx.mm, VA, 4);
        }

        let ctx = Arc::new(make_test_gpu_context());
        ctx.renderer().set_exposing_addresses();
        let (_, phys, buffer_ctx) = make_test_deps(0x100000);
        let buffer_renderer = Arc::new(RendererBufferOps(Arc::clone(&ctx)));
        let bc = BufferCache::new(buffer_renderer, Arc::clone(&phys), buffer_ctx);
        let cache_renderer = ctx.renderer_arc();
        let mut fx = make_fx_with(Arc::clone(&ctx), cache_renderer, phys, bc);
        fx.mm.map(PA, VA, 0x1000, PteKind::Pitch);
        fx.bc
            .create_buffer(PA, 0x1000, crate::memory::BufferStage::None);
        let buffer = fx.bc.find_buffer_arc(PA, 0x1000).expect("buffer");
        fx.bc.expose_buffer_to_bda(&buffer);
        install_program(&mut fx, true);

        assert_eq!(commit(&mut fx).last(), Some(&BufferCall::Publish));
        assert_eq!(commit(&mut fx), []);

        engine_write(&mut fx, 1);
        let calls = commit(&mut fx);
        assert_eq!(calls.len(), 1, "uploaded: {calls:?}");
        assert_ne!(calls[0], BufferCall::Publish, "but no barrier yet");
        ctx.note_guest_barrier(GuestBarrier::CacheInvalidate);
        assert_eq!(commit(&mut fx), [BufferCall::Publish]);

        // The barrier comes before the upload, which must not be left out.
        engine_write(&mut fx, 2);
        ctx.note_guest_barrier(GuestBarrier::CacheInvalidate);
        let calls = commit(&mut fx);
        assert_eq!(calls.len(), 2, "{calls:?}");
        assert_ne!(calls[0], BufferCall::Publish);
        assert_eq!(calls[1], BufferCall::Publish);
        assert_eq!(commit(&mut fx), []);

        // Draws that are skipped, or do not read through raw addresses, leave the barrier
        // to the next one that does.
        ctx.note_guest_barrier(GuestBarrier::CacheInvalidate);
        fx.draw.shader_compiling = true;
        assert_eq!(commit(&mut fx), []);
        fx.draw.shader_compiling = false;
        install_program(&mut fx, false);
        assert_eq!(commit(&mut fx), []);
        install_program(&mut fx, true);
        assert_eq!(commit(&mut fx), [BufferCall::Publish]);

        // A search may find what the guest CPU wrote before a barrier that was already
        // accounted for.
        fx.guest_writes.invalidate();
        ctx.advance_sequence();
        assert_eq!(commit(&mut fx).last(), Some(&BufferCall::Publish));
        assert_eq!(commit(&mut fx), []);
    }

    /// What a draw wrote through raw addresses is only noticed if it is told apart from what
    /// was written before.
    #[test]
    fn graphics_bda_write_bumps_epoch_every_draw() {
        use crate::engine::channel_context::RendererBufferOps;
        use crate::gpu_context::tests::{
            MockProgram as Program, MockRenderer as Recorder, make_test_gpu_context,
        };
        use crate::memory::BufferStage;
        use crate::memory::bda_page_table::tests::ImportedDram;
        use crate::memory::buffer::BufferContextOps;
        use crate::memory::buffer_migration::BufferMigration;
        use crate::shader::CachedShaderStage;
        use crate::synchronization::SyncActionHandler;
        use ryujinx_graphics_shader::enums::ShaderStage;
        use ryujinx_graphics_shader::program::ShaderProgramInfo;

        const PA: u64 = 0x2000;
        const VA: u64 = 0x4000;

        /// Has the buffers see the epochs of the context.
        struct ContextOps(Arc<GpuContext<Recorder>>);

        impl BufferContextOps for ContextOps {
            fn sync_number(&self) -> u64 {
                self.0.sync_number()
            }
            fn sequence_number(&self) -> i32 {
                self.0.sequence_number()
            }
            fn register_sync_action(&self, _action: Box<dyn SyncActionHandler + Send>) {}
            fn register_buffer_migration(&self, _migration: Arc<BufferMigration>) {}
            fn bda_write_epoch(&self) -> u64 {
                self.0.bda_write_epoch()
            }
        }

        fn install_program(fx: &mut Fx<Recorder>, uses_global_bda_write: bool) {
            let vertex = ShaderProgramInfo {
                stage: ShaderStage::Vertex,
                uses_global_bda: true,
                uses_global_bda_write,
                ..ShaderProgramInfo::default()
            };
            let vertex = CachedShaderStage::new(Some(vertex), None, None);
            let gs = GpuChannelGraphicsState::default();
            fx.updater.current_shader = Some(Arc::new(CachedShaderProgram::new(
                Arc::new(Program),
                ShaderSpecializationState::new_graphics(&gs, None, None),
                vec![None, Some(vertex), None, None, None, None],
            )));
        }

        /// Prepares a draw, and returns the epoch it is in.
        fn commit(fx: &mut Fx<Recorder>) -> u64 {
            let mut deps = deps!(fx);
            fx.updater.commit_bindings(
                &fx.state,
                &mut fx.draw,
                &mut fx.spec,
                &fx.blend,
                &mut deps,
                false,
                false,
            );
            fx.ctx.bda_write_epoch()
        }

        let ctx = Arc::new(make_test_gpu_context());
        ctx.renderer().set_exposing_addresses();
        let (_, phys, _) = make_test_deps(0x100000);
        let bc = BufferCache::new(
            Arc::new(RendererBufferOps(Arc::clone(&ctx))),
            Arc::clone(&phys),
            Arc::new(ContextOps(Arc::clone(&ctx))),
        );
        let cache_renderer = ctx.renderer_arc();
        let mut fx = make_fx_with(Arc::clone(&ctx), cache_renderer, phys, bc);
        // Shaders can reach guest memory itself.
        fx.mm = Arc::new(MemoryManager::new(Box::new(ImportedDram)));
        fx.mm.map(PA, VA, 0x2000, PteKind::Pitch);
        let create_buffer = |fx: &mut Fx<Recorder>, address| {
            fx.bc.create_buffer(address, 0x1000, BufferStage::None);
            fx.bc.find_buffer_arc(address, 0x1000).expect("buffer")
        };

        install_program(&mut fx, false);
        let first = create_buffer(&mut fx, PA);
        assert_eq!([commit(&mut fx), commit(&mut fx)], [0, 0]);
        assert!(!first.is_bda_exposed());

        // The buffer is within reach before it is written to.
        install_program(&mut fx, true);
        for epoch in 1..4 {
            assert_eq!(commit(&mut fx), epoch);
            assert!(first.is_bda_exposed());
            assert!(!first.is_safe_to_evict());
        }

        // Neither reading nor a draw that is skipped changes anything.
        let second = create_buffer(&mut fx, PA + 0x1000);
        fx.draw.shader_compiling = true;
        assert_eq!(commit(&mut fx), 3);
        fx.draw.shader_compiling = false;
        install_program(&mut fx, false);
        assert_eq!(commit(&mut fx), 3);
        assert!(!second.is_bda_exposed());
        install_program(&mut fx, true);
        assert_eq!(commit(&mut fx), 4);
        assert!(second.is_bda_exposed());
        assert!(!second.is_safe_to_evict());
    }

    #[test]
    fn root_table_loads_update_the_storage_buffers_read_from_it() {
        const WORD_OFFSET: u16 = 8;

        fn load_address(fx: &mut Fx, gpu_va: u32) {
            fx.sbu
                .set_root_table_selector((u32::from(WORD_OFFSET) * 4) << 8);
            fx.sbu.load_root_table_word(gpu_va);
        }

        let mut fx = make_fx();
        fx.mm.map(0x10000, 0x10000, 0x10000, PteKind::Pitch);
        let slot = u8::try_from(crate::constants::AMPERE_ROOT_TABLE_SLOT).unwrap();
        install_program_with_ssbo(&mut fx, slot, WORD_OFFSET);

        load_address(&mut fx, 0x10000);
        assert_eq!(update_ssbo(&mut fx), 0x10000);
        load_address(&mut fx, 0x13000);
        assert_eq!(update_ssbo(&mut fx), 0x13000);
    }

    // -----------------------------------------------------------------------
    // Lean fast-paths: g0(VB), g23(IB), g26(Shader) & direct GraphicsCbufReader
    // -----------------------------------------------------------------------

    #[test]
    fn vb_fast_skip_hits_on_identical_state_and_tracks_enabled_vb_mask() {
        const VB_SIZE: usize = size_of::<VertexBufferState>();
        const VB0: usize = offset_of!(ThreedClassState, vertex_buffer_state);
        const CTRL0: usize = VB0 + offset_of!(VertexBufferState, control);
        const ADDR0_LOW: usize = VB0 + offset_of!(VertexBufferState, address) + 4;
        const END0_LOW: usize = offset_of!(ThreedClassState, vertex_buffer_end_address) + 4;
        const VB3: usize = VB0 + 3 * VB_SIZE;
        const CTRL3: usize = VB3 + offset_of!(VertexBufferState, control);
        const ADDR3_LOW: usize = VB3 + offset_of!(VertexBufferState, address) + 4;
        const END3_LOW: usize =
            offset_of!(ThreedClassState, vertex_buffer_end_address) + 3 * size_of::<GpuVa>() + 4;
        const FIRST_VERTEX: usize = offset_of!(ThreedClassState, first_vertex);
        const FIRST_INSTANCE: usize = offset_of!(ThreedClassState, first_instance);
        const INDEX_TYPE: usize = offset_of!(ThreedClassState, index_buffer_state)
            + offset_of!(IndexBufferRegs, index_type);

        // `Option<CachedVbSlot>` must remain compact (<= 48 B) to keep L1 footprint tight.
        assert!(size_of::<Option<CachedVbSlot>>() <= 48);

        fn bound(fx: &Fx, slot: usize) -> (u64, u64) {
            use ryujinx_memory::range::AddressRange as _;
            let sub = fx.bm.vertex_buffer_range(slot).get_sub_range(0);
            (sub.address(), sub.size())
        }

        let mut fx = make_fx();
        fx.mm.map(0x2000, 0x1000, 0x4000, PteKind::Pitch);
        fx.mm.map(0x12000, 0x11000, 0x4000, PteKind::Pitch);
        fx.mm.map(0x40000, 0x40000, 0x2000, PteKind::Pitch);
        wr(&mut fx.state, CTRL0, 16 | (1 << 12));
        wr(&mut fx.state, ADDR0_LOW, 0x1000);
        wr(&mut fx.state, END0_LOW, 0x4FFF);
        fx.draw.draw_vertex_count = 4;

        // First call populates slot 0 (miss) and narrows `enabled_vb_mask` to slot 0.
        run_group(&mut fx, VERTEX_BUFFER_STATE_INDEX);
        assert_eq!(fx.updater.vb_fast_hits, 0);
        assert_eq!(fx.updater.enabled_vb_mask, 1);
        assert_eq!(bound(&fx, 0), (0x2000, 64));

        // Poison pipeline mirror stride; an identical call must fast-hit and leave it intact.
        fx.updater.pipeline.vertex_buffers[0].stride = 9999;
        run_group(&mut fx, VERTEX_BUFFER_STATE_INDEX);
        assert_eq!(fx.updater.vb_fast_hits, 1);
        assert_eq!(fx.updater.pipeline.vertex_buffers[0].stride, 9999);
        assert_eq!(fx.updater.vb_enable_mask, 1);

        // Enable slot 3 directly in register state (simulating MME JIT window write):
        // slot 0 hits while slot 3 binds, and `enabled_vb_mask` gains bit 3.
        wr(&mut fx.state, CTRL3, 16 | (1 << 12));
        wr(&mut fx.state, ADDR3_LOW, 0x11000);
        wr(&mut fx.state, END3_LOW, 0x14FFF);
        run_group(&mut fx, VERTEX_BUFFER_STATE_INDEX);
        assert_eq!(fx.updater.vb_fast_hits, 2);
        assert_eq!(fx.updater.enabled_vb_mask, (1 << 0) | (1 << 3));
        assert_eq!(bound(&fx, 3), (0x12000, 64));

        // Disable slot 3: visited once as newly-disabled, cleared on host & cache,
        // then removed from `enabled_vb_mask`.
        wr(&mut fx.state, CTRL3, 0);
        run_group(&mut fx, VERTEX_BUFFER_STATE_INDEX);
        assert_eq!(fx.updater.vb_fast_hits, 3);
        assert_eq!(fx.updater.enabled_vb_mask, 1);
        assert!(!fx.updater.pipeline.vertex_buffers[3].enable);
        assert!(matches!(
            fx.updater.vb_slot_cache[3],
            Some(CachedVbSlot::Disabled)
        ));

        // `draw_vertex_count` change invalidates slot 0.
        fx.draw.draw_vertex_count = 8;
        run_group(&mut fx, VERTEX_BUFFER_STATE_INDEX);
        assert_eq!(fx.updater.vb_fast_hits, 3);
        assert_eq!(fx.updater.pipeline.vertex_buffers[0].stride, 16);
        assert_eq!(bound(&fx, 0), (0x2000, 128));

        // Identical again -> fast-hit.
        run_group(&mut fx, VERTEX_BUFFER_STATE_INDEX);
        assert_eq!(fx.updater.vb_fast_hits, 4);

        // `first_instance` change invalidates non-indexed size.
        wr(&mut fx.state, FIRST_INSTANCE, 2);
        run_group(&mut fx, VERTEX_BUFFER_STATE_INDEX);
        assert_eq!(fx.updater.vb_fast_hits, 4);
        assert_eq!(bound(&fx, 0), (0x2000, 160));

        // `stride` change invalidates.
        wr(&mut fx.state, CTRL0, 32 | (1 << 12));
        run_group(&mut fx, VERTEX_BUFFER_STATE_INDEX);
        assert_eq!(fx.updater.vb_fast_hits, 4);
        assert_eq!(fx.updater.pipeline.vertex_buffers[0].stride, 32);
        assert_eq!(bound(&fx, 0), (0x2000, 320));

        // VA change invalidates.
        wr(&mut fx.state, ADDR0_LOW, 0x1100);
        run_group(&mut fx, VERTEX_BUFFER_STATE_INDEX);
        assert_eq!(fx.updater.vb_fast_hits, 4);
        assert_eq!(bound(&fx, 0), (0x2100, 320));

        // `remap_gen` change invalidates.
        fx.mm.map(0x8000, 0x1000, 0x4000, PteKind::Pitch);
        run_group(&mut fx, VERTEX_BUFFER_STATE_INDEX);
        assert_eq!(fx.updater.vb_fast_hits, 4);
        assert_eq!(bound(&fx, 0), (0x8100, 320));

        // `buf_cache_gen` change (triggered by a buffer merge in `BufferCache`)
        // invalidates cached VB slots.
        let _ = fx.bc.translate_and_create_multi_buffers(
            &fx.mm,
            0x40000,
            0x1000,
            crate::memory::BufferStage::None,
        );
        let old_bc_gen = fx.bc.removal_generation();
        let _ = fx.bc.translate_and_create_multi_buffers(
            &fx.mm,
            0x40000,
            0x2000,
            crate::memory::BufferStage::None,
        );
        assert_ne!(fx.bc.removal_generation(), old_bc_gen);
        fx.updater.pipeline.vertex_buffers[0].stride = 9999;
        run_group(&mut fx, VERTEX_BUFFER_STATE_INDEX);
        assert_eq!(fx.updater.vb_fast_hits, 4);
        assert_eq!(fx.updater.pipeline.vertex_buffers[0].stride, 32);

        // Small-index-type indexed draw: `first_vertex` invalidates, while an
        // identical call hits and knows that the bindings are limited by it.
        wr(&mut fx.state, ADDR0_LOW, 0x1000);
        wr(&mut fx.state, END0_LOW, 0x4FFF); // vb_size = 0x4000 > 0x100 * 32 = 0x2000
        wr(&mut fx.state, INDEX_TYPE, 0); // UByte
        wr(&mut fx.state, FIRST_VERTEX, 0);
        fx.draw.draw_indexed = true;
        run_group(&mut fx, VERTEX_BUFFER_STATE_INDEX);
        assert_eq!(fx.updater.vb_fast_hits, 4);
        assert!(fx.updater.vb_cover.is_some_and(|cover| !cover.unlimited));
        assert_eq!(bound(&fx, 0), (0x8000, 0x100 * 32));

        // Identical indexed draw hits.
        run_group(&mut fx, VERTEX_BUFFER_STATE_INDEX);
        assert_eq!(fx.updater.vb_fast_hits, 5);
        assert!(fx.updater.vb_cover.is_some_and(|cover| !cover.unlimited));

        // `first_vertex` change invalidates the UByte-clamped slot.
        wr(&mut fx.state, FIRST_VERTEX, 4);
        run_group(&mut fx, VERTEX_BUFFER_STATE_INDEX);
        assert_eq!(fx.updater.vb_fast_hits, 5);
        assert_eq!(bound(&fx, 0), (0x8000, (0x100 + 4) * 32));

        // `set_all_dirty` resets `enabled_vb_mask`, but keeps the slot cache.
        fx.updater.set_all_dirty();
        assert_eq!(fx.updater.enabled_vb_mask, u16::MAX);
        run_group(&mut fx, VERTEX_BUFFER_STATE_INDEX);
        assert_eq!(fx.updater.vb_fast_hits, 6);
        assert_eq!(fx.updater.enabled_vb_mask, 1);

        // Another address space invalidates that as well.
        fx.updater.forget_translations();
        run_group(&mut fx, VERTEX_BUFFER_STATE_INDEX);
        assert_eq!(fx.updater.vb_fast_hits, 6);
    }

    /// Results that depend on all slots have to include those that were skipped.
    #[test]
    fn unchanged_vertex_buffers_are_skipped_but_still_count() {
        const BUFFERS: usize = 3;
        const FIRST_VERTEX: usize = offset_of!(ThreedClassState, first_vertex);
        const INDEX_TYPE: usize = offset_of!(ThreedClassState, index_buffer_state)
            + offset_of!(IndexBufferRegs, index_type);

        fn set_address(fx: &mut Fx, slot: usize, address: u32) {
            let regs = offset_of!(ThreedClassState, vertex_buffer_state)
                + slot * size_of::<VertexBufferState>();
            let end =
                offset_of!(ThreedClassState, vertex_buffer_end_address) + slot * size_of::<GpuVa>();
            wr(&mut fx.state, regs, 16 | (1 << 12));
            let address_low = regs + offset_of!(VertexBufferState, address) + 4;
            wr(&mut fx.state, address_low, address);
            // Slot 2 is larger than what 8-bit indices can reach.
            let size = if slot == 2 { 0x1800 } else { 0x800 };
            wr(&mut fx.state, end + 4, address + size - 1);
        }
        fn address_of(fx: &Fx, slot: usize) -> u64 {
            use ryujinx_memory::range::AddressRange as _;
            fx.bm.vertex_buffer_range(slot).get_sub_range(0).address()
        }
        /// Updates, and returns how many slots were skipped.
        fn update(fx: &mut Fx) -> u64 {
            let before = fx.updater.vb_fast_hits;
            run_group(fx, VERTEX_BUFFER_STATE_INDEX);
            assert_eq!(fx.updater.vb_enable_mask, 0b111);
            assert_eq!(fx.updater.enabled_vb_mask, 0b111);
            assert!(fx.draw.is_any_vb_instanced, "slot 1 is");
            let cover = fx.updater.vb_cover;
            assert!(cover.is_none_or(|cover| !cover.unlimited), "slot 2 is not");
            fx.updater.vb_fast_hits - before
        }

        let mut fx = make_fx();
        fx.mm.map(0x2000, 0x1_0000, 0xE000, PteKind::Pitch);
        for slot in 0..BUFFERS {
            set_address(&mut fx, slot, 0x1_0000 + slot as u32 * 0x2000);
        }
        let instanced = offset_of!(ThreedClassState, vertex_buffer_instanced) + 4;
        wr(&mut fx.state, instanced, 1);
        let divisor = offset_of!(ThreedClassState, vertex_buffer_state)
            + size_of::<VertexBufferState>()
            + offset_of!(VertexBufferState, divisor);
        wr(&mut fx.state, divisor, 1);
        wr(&mut fx.state, INDEX_TYPE, 0); // UByte
        fx.draw.draw_indexed = true;

        // The buffers are created by the first updates.
        while update(&mut fx) != BUFFERS as u64 {
            assert!(fx.updater.vb_fast_hits < 100);
        }
        fx.draw.is_any_vb_instanced = false;
        assert_eq!(update(&mut fx), 3);

        // Each of them on its own, within the buffer that exists already.
        for slot in 0..BUFFERS {
            let address = 0x1_0100 + slot as u32 * 0x2000;
            set_address(&mut fx, slot, address);
            assert_eq!(update(&mut fx), 2);
            assert_eq!(address_of(&fx, slot), u64::from(address) - 0xE000);
        }

        // Slot 2 needed a larger buffer, after which all of them are looked at again.
        while update(&mut fx) != BUFFERS as u64 {
            assert!(fx.updater.vb_fast_hits < 100);
        }

        // Vertex counts are irrelevant with indices, but the first vertex is not.
        fx.draw.draw_vertex_count += 100;
        assert_eq!(update(&mut fx), 3);
        wr(&mut fx.state, FIRST_VERTEX, 1);
        assert_eq!(update(&mut fx), 2, "only the size of slot 2 changes");
        fx.updater.set_all_dirty();
        assert_eq!(update(&mut fx), 3, "looked up already");
        fx.updater.forget_translations();
        assert_eq!(update(&mut fx), 0);
    }

    #[test]
    fn ib_require_index_range_skips_unchanged_and_marks_dirty_on_change() {
        const IB: usize = offset_of!(ThreedClassState, index_buffer_state);
        const ADDR_LOW: usize = IB + offset_of!(IndexBufferRegs, address) + 4;
        const INDEX_TYPE: usize = IB + offset_of!(IndexBufferRegs, index_type);

        fn check_dirty(fx: &mut Fx, first_index: i32, index_count: i32) -> bool {
            let deps = deps!(fx);
            fx.updater
                .require_index_range(&fx.state, first_index, index_count, &deps);
            fx.updater.is_group_dirty(INDEX_BUFFER_STATE_INDEX)
        }

        let mut fx = make_fx();
        fx.mm.map(0x2000, 0x1000, 0x2000, PteKind::Pitch);
        fx.mm.map(0x40000, 0x40000, 0x2000, PteKind::Pitch);
        wr(&mut fx.state, ADDR_LOW, 0x1000);
        wr(&mut fx.state, INDEX_TYPE, 1); // UShort
        fx.draw.first_index = 2;
        fx.draw.index_count = 6;
        fx.updater.update_tracker.update(u64::MAX, |_| {});

        // Unprogrammed -> dirties g23.
        assert!(check_dirty(&mut fx, 2, 6));
        run_group(&mut fx, INDEX_BUFFER_STATE_INDEX);

        // Identical state -> does NOT dirty g23.
        assert!(!check_dirty(&mut fx, 2, 6));

        // `index_count` change -> dirties g23.
        assert!(check_dirty(&mut fx, 2, 10));
        fx.draw.index_count = 10;
        run_group(&mut fx, INDEX_BUFFER_STATE_INDEX);
        assert!(!check_dirty(&mut fx, 2, 10));

        // `first_index` change -> dirties g23.
        assert!(check_dirty(&mut fx, 6, 10));
        fx.draw.first_index = 6;
        run_group(&mut fx, INDEX_BUFFER_STATE_INDEX);
        assert!(!check_dirty(&mut fx, 6, 10));

        // `index_type` change -> dirties g23.
        wr(&mut fx.state, INDEX_TYPE, 2); // UInt
        assert!(check_dirty(&mut fx, 6, 10));
        run_group(&mut fx, INDEX_BUFFER_STATE_INDEX);
        assert!(!check_dirty(&mut fx, 6, 10));

        // `gpu_va` change -> dirties g23.
        wr(&mut fx.state, ADDR_LOW, 0x1100);
        assert!(check_dirty(&mut fx, 6, 10));
        run_group(&mut fx, INDEX_BUFFER_STATE_INDEX);
        assert!(!check_dirty(&mut fx, 6, 10));

        // `remap_gen` change -> dirties g23.
        fx.mm.map(0x8000, 0x1000, 0x2000, PteKind::Pitch);
        assert!(check_dirty(&mut fx, 6, 10));
        run_group(&mut fx, INDEX_BUFFER_STATE_INDEX);
        assert!(!check_dirty(&mut fx, 6, 10));

        // `buf_cache_gen` change (triggered by a buffer merge in `BufferCache`)
        // invalidates `index_buffer_source`.
        let _ = fx.bc.translate_and_create_multi_buffers(
            &fx.mm,
            0x40000,
            0x1000,
            crate::memory::BufferStage::None,
        );
        let old_bc_gen = fx.bc.removal_generation();
        let _ = fx.bc.translate_and_create_multi_buffers(
            &fx.mm,
            0x40000,
            0x2000,
            crate::memory::BufferStage::None,
        );
        assert_ne!(fx.bc.removal_generation(), old_bc_gen);
        assert!(check_dirty(&mut fx, 6, 10));
        run_group(&mut fx, INDEX_BUFFER_STATE_INDEX);
        assert!(!check_dirty(&mut fx, 6, 10));

        // `set_all_dirty` invalidates `index_buffer_source`.
        fx.updater.set_all_dirty();
        fx.updater.update_tracker.update(u64::MAX, |_| {});
        assert!(check_dirty(&mut fx, 6, 10));
    }

    #[test]
    fn shader_fast_skip_hits_on_identical_state_and_invalidates_on_every_change() {
        use ryujinx_graphics_shader::enums::AttributeType;

        const SCHEDULING: u64 = 0x001f_c400_fe20_07f6;
        const EXIT: u64 = 0xe300_0000_0007_000f;
        const PA_A: u64 = 0x4_0000;
        const VA_A: u32 = 0x40_0000;
        const PA_B: u64 = 0x4_1000;
        const VA_B: u32 = 0x40_1000;

        let mut fx = make_fx();
        let mut code = [0u64; 14];
        code[0] = 1 | (1 << 10); // Vertex shader header
        code[10..].copy_from_slice(&[SCHEDULING, EXIT, EXIT, EXIT]);
        let bytes = code.map(u64::to_le_bytes).concat();
        fx.mm.map(PA_A, u64::from(VA_A), 0x1000, PteKind::Pitch);
        fx.mm.map(PA_B, u64::from(VA_B), 0x1000, PteKind::Pitch);
        fx.mm.map(0x2_0000, 0x20_0000, 0x1000, PteKind::Pitch);
        fx.phys.write_untracked(PA_A, &bytes);
        fx.phys.write_untracked(PA_B, &bytes);

        wr(
            &mut fx.state,
            offset_of!(ThreedClassState, shader_base_address) + 4,
            VA_A,
        );

        // Initial compile & bind (miss).
        update_shader(&mut fx);
        assert_eq!(fx.updater.shader_fast_hits, 0);
        let prog_a = fx.updater.current_shader.clone().expect("shader A bound");

        // Identical VAs + spec state -> zero-clone `Arc::ptr_eq` fast-hit.
        update_shader(&mut fx);
        assert_eq!(fx.updater.shader_fast_hits, 1);
        assert!(
            fx.updater
                .current_shader
                .as_ref()
                .is_some_and(|cur| Arc::ptr_eq(cur, &prog_a))
        );

        // Compute dispatch re-binds host program even on fast-hit and clears flag.
        fx.updater.notify_compute_dispatch();
        update_shader(&mut fx);
        assert_eq!(fx.updater.shader_fast_hits, 2);
        assert!(!fx.updater.program_replaced);

        // Shader VA change -> misses `program_cache` on first encounter, updates
        // `last_shader_vas`, and binds (or deduplicates) shader B.
        wr(
            &mut fx.state,
            offset_of!(ThreedClassState, shader_base_address) + 4,
            VA_B,
        );
        update_shader(&mut fx);
        assert_eq!(fx.updater.shader_fast_hits, 2);
        assert_eq!(fx.updater.last_shader_vas(), (u64::from(VA_B), 0));

        // Identical shader B -> fast-hit.
        update_shader(&mut fx);
        assert_eq!(fx.updater.shader_fast_hits, 3);

        // Switch back to VA_A -> already in `program_cache` (deduplicates to
        // `prog_a`, so `Arc::ptr_eq` fast-hits immediately with zero `Arc::clone`).
        wr(
            &mut fx.state,
            offset_of!(ThreedClassState, shader_base_address) + 4,
            VA_A,
        );
        update_shader(&mut fx);
        assert_eq!(fx.updater.last_shader_vas(), (u64::from(VA_A), 0));
        assert!(
            fx.updater
                .current_shader
                .as_ref()
                .is_some_and(|cur| Arc::ptr_eq(cur, &prog_a))
        );
        let hits_after_va_a = fx.updater.shader_fast_hits;
        assert!(hits_after_va_a >= 3);
        update_shader(&mut fx);
        assert_eq!(fx.updater.shader_fast_hits, hits_after_va_a + 1);

        // Spec state change (`depth_mode`) -> compiles distinct variant, then hits;
        // switching back exercises genuine distinct-`Arc` switch via `program_cache`.
        let mut hits = fx.updater.shader_fast_hits;
        fx.updater
            .change_spec(&mut fx.spec, |spec| spec.set_depth_mode(true));
        update_shader(&mut fx);
        assert_eq!(fx.updater.shader_fast_hits, hits);
        let prog_depth = fx
            .updater
            .current_shader
            .clone()
            .expect("depth variant bound");
        assert!(!Arc::ptr_eq(&prog_a, &prog_depth));
        update_shader(&mut fx);
        hits += 1;
        assert_eq!(fx.updater.shader_fast_hits, hits);

        // Switch back to `depth_mode = false` -> hits `program_cache` for `prog_a`
        // (distinct `Arc` switch, so `shader_fast_hits` stays unchanged), then hits.
        fx.updater
            .change_spec(&mut fx.spec, |spec| spec.set_depth_mode(false));
        update_shader(&mut fx);
        assert_eq!(fx.updater.shader_fast_hits, hits);
        assert!(
            fx.updater
                .current_shader
                .as_ref()
                .is_some_and(|cur| Arc::ptr_eq(cur, &prog_a))
        );
        update_shader(&mut fx);
        hits += 1;
        assert_eq!(fx.updater.shader_fast_hits, hits);

        // Attribute-type spec change -> miss, then identical hits.
        fx.updater.change_spec(&mut fx.spec, |spec| {
            spec.graphics_state_mut().attribute_types[0] = AttributeType::SINT;
        });
        update_shader(&mut fx);
        assert_eq!(fx.updater.shader_fast_hits, hits);
        update_shader(&mut fx);
        hits += 1;
        assert_eq!(fx.updater.shader_fast_hits, hits);

        // Constant-buffer use-mask change: `prog_a` does not specialize on UBO
        // enable masks, so flipping a UBO enable bit still fast-hits.
        fx.bm
            .set_graphics_uniform_buffer(&mut fx.bc, &fx.mm, 0, 1, 0x20_0000, 0x100);
        update_shader(&mut fx);
        hits += 1;
        assert_eq!(fx.updater.shader_fast_hits, hits);
        update_shader(&mut fx);
        hits += 1;
        assert_eq!(fx.updater.shader_fast_hits, hits);

        // Transform feedback enable -> bypasses lookup cache completely.
        let prog_without_tf = fx.updater.current_shader.clone().expect("shader bound");
        wr(&mut fx.state, offset_of!(ThreedClassState, tf_enable), 1);
        update_shader(&mut fx);
        assert_eq!(fx.updater.shader_fast_hits, hits);
        update_shader(&mut fx);
        assert_eq!(fx.updater.shader_fast_hits, hits);

        // Disabling TF -> switches back, then resumes lookup cache fast-hits.
        wr(&mut fx.state, offset_of!(ThreedClassState, tf_enable), 0);
        update_shader(&mut fx);
        assert_eq!(fx.updater.shader_fast_hits, hits);
        assert!(
            fx.updater
                .current_shader
                .as_ref()
                .is_some_and(|cur| Arc::ptr_eq(cur, &prog_without_tf))
        );
        update_shader(&mut fx);
        hits += 1;
        assert_eq!(fx.updater.shader_fast_hits, hits);

        // `force_shader_update` clears `program_cache` -> miss, then hit.
        fx.updater.force_shader_update();
        update_shader(&mut fx);
        assert_eq!(fx.updater.shader_fast_hits, hits);
        update_shader(&mut fx);
        hits += 1;
        assert_eq!(fx.updater.shader_fast_hits, hits);

        // Channel reset (`set_all_dirty`) clears `program_cache` -> miss, then hit.
        fx.updater.set_all_dirty();
        update_shader(&mut fx);
        assert_eq!(fx.updater.shader_fast_hits, hits);
        update_shader(&mut fx);
        hits += 1;
        assert_eq!(fx.updater.shader_fast_hits, hits);
    }

    #[test]
    fn graphics_spec_key_matches_agrees_with_new_across_all_fields() {
        use ryujinx_graphics_shader::enums::AttributeType;

        let caps = Capabilities {
            needs_fragment_output_specialization: true,
            ..Capabilities::default()
        };
        let bm = BufferManager::new();
        let base_gs = GpuChannelGraphicsState {
            alpha_test_enable: true,
            alpha_test_compare: CompareOp::Less,
            alpha_test_reference: 0.25,
            alpha_to_coverage_enable: true,
            ..Default::default()
        };

        let key = GraphicsSpecKey::new(&caps, &base_gs, |_, stage| {
            bm.get_graphics_uniform_buffer_use_mask(stage)
        });
        assert!(key.matches(&caps, &base_gs, &bm, false));

        // Every specialization-relevant mutation must reject in `matches`.
        let mutations: [fn(&mut GpuChannelGraphicsState); 12] = [
            |g| g.viewport_transform_disable = true,
            |g| g.alpha_to_coverage_dither_enable = true,
            |g| g.depth_mode = true,
            |g| g.alpha_test_enable = false,
            |g| g.alpha_test_compare = CompareOp::Greater,
            |g| g.alpha_test_reference = 0.75,
            |g| g.has_constant_buffer_draw_parameters = true,
            |g| g.has_unaligned_storage_buffer = true,
            |g| g.dual_source_blend_enable = true,
            |g| g.y_negate_enabled = true,
            |g| g.attribute_types[15] = AttributeType::UINT,
            |g| g.fragment_output_types[3] = AttributeType::SINT,
        ];
        for (i, mutate) in mutations.into_iter().enumerate() {
            let mut gs = base_gs;
            mutate(&mut gs);
            assert!(
                !key.matches(&caps, &gs, &bm, false),
                "mutation {i} should fail GraphicsSpecKey::matches",
            );
        }

        // Mesh keys ignore `attribute_types` while still rejecting other fields.
        let mut attr_gs = base_gs;
        attr_gs.attribute_types[0] = AttributeType::SINT;
        let mesh_key = GraphicsSpecKey::new_mesh(&caps, &attr_gs, |_, stage| {
            bm.get_graphics_uniform_buffer_use_mask(stage)
        });
        assert!(mesh_key.matches(&caps, &attr_gs, &bm, true));
        assert!(mesh_key.matches(&caps, &base_gs, &bm, true));
        assert!(!mesh_key.matches(&caps, &attr_gs, &bm, false));
        let mut depth_gs = attr_gs;
        depth_gs.depth_mode = true;
        assert!(!mesh_key.matches(&caps, &depth_gs, &bm, true));
    }

    #[test]
    fn graphics_cbuf_reader_direct_slice_matches_uncached_and_caches_pages() {
        use crate::image::texture_bindings_manager::CbufWordReader as _;
        use crate::memory::memory_manager::PhysicalMemoryOps;
        use std::collections::HashMap;
        use std::sync::atomic::{AtomicUsize, Ordering};

        /// Mock physical memory exposing a real linear backing buffer with
        /// non-contiguous page mappings and call counters for verification.
        struct LinearBackedPhys {
            backing: Box<[u8]>,
            /// Map from 4 KiB CPU-VA page index -> 4 KiB backing page index.
            page_map: HashMap<u64, u64>,
            expose_backing: bool,
            read_calls: AtomicUsize,
            translate_calls: AtomicUsize,
        }

        impl LinearBackedPhys {
            fn new(num_backing_pages: usize, expose_backing: bool) -> Self {
                let mut backing =
                    vec![0u8; num_backing_pages * (CBUF_PAGE_SIZE as usize)].into_boxed_slice();
                // Populate every 32-bit word with a distinct deterministic pattern.
                for (w, chunk) in backing.chunks_exact_mut(4).enumerate() {
                    let val = 0x1000_0000u32.wrapping_add((w as u32).wrapping_mul(0x9E37_79B1));
                    chunk.copy_from_slice(&val.to_le_bytes());
                }
                Self {
                    backing,
                    page_map: HashMap::new(),
                    expose_backing,
                    read_calls: AtomicUsize::new(0),
                    translate_calls: AtomicUsize::new(0),
                }
            }

            fn map_page(&mut self, cpu_va_page: u64, backing_page: u64) {
                self.page_map.insert(cpu_va_page, backing_page);
            }
        }

        impl PhysicalMemoryOps for LinearBackedPhys {
            fn read(&self, pa: u64, data: &mut [u8]) {
                self.read_calls.fetch_add(1, Ordering::Relaxed);
                let mut off = 0usize;
                while off < data.len() {
                    let cur = pa.wrapping_add(off as u64);
                    let page_off = (cur & (CBUF_PAGE_SIZE - 1)) as usize;
                    let chunk = ((CBUF_PAGE_SIZE as usize) - page_off).min(data.len() - off);
                    if let Some(&bp) = self.page_map.get(&(cur / CBUF_PAGE_SIZE)) {
                        let base = (bp as usize) * (CBUF_PAGE_SIZE as usize) + page_off;
                        data[off..off + chunk].copy_from_slice(&self.backing[base..base + chunk]);
                    } else {
                        data[off..off + chunk].fill(0);
                    }
                    off += chunk;
                }
            }
            fn read_tracked(&self, pa: u64, data: &mut [u8]) {
                self.read(pa, data);
            }
            fn get_span(&self, pa: u64, size: usize, _tracked: bool) -> Vec<u8> {
                let mut out = vec![0u8; size];
                self.read(pa, &mut out);
                out
            }
            fn write(&self, _pa: u64, _data: &[u8]) {}
            fn write_tracked_resource(&self, _pa: u64, _data: &[u8]) {}
            fn write_untracked(&self, _pa: u64, _data: &[u8]) {}
            fn write_with_redundancy_check(&self, _pa: u64, _data: &[u8]) -> bool {
                false
            }
            fn is_mapped(&self, pa: u64) -> bool {
                self.page_map.contains_key(&(pa / CBUF_PAGE_SIZE))
            }
            fn backing_host_info(&self) -> Option<(usize, usize)> {
                self.expose_backing
                    .then_some((self.backing.as_ptr() as usize, self.backing.len()))
            }
            fn translate_to_backing_pa(&self, pa: u64) -> Option<u64> {
                self.translate_calls.fetch_add(1, Ordering::Relaxed);
                let bp = *self.page_map.get(&(pa / CBUF_PAGE_SIZE))?;
                Some(bp * CBUF_PAGE_SIZE + (pa & (CBUF_PAGE_SIZE - 1)))
            }
        }

        // Run identical assertions both with direct linear backing AND with fallback-only.
        for expose_backing in [true, false] {
            let mut phys_inner = LinearBackedPhys::new(8, expose_backing);
            // Non-contiguous backing order: CPU VA page 0x10 -> backing 5,
            // CPU VA page 0x11 -> backing 2, CPU VA page 0x12 -> UNMAPPED,
            // CPU VA page 0x13 -> backing 7; second cbuf at page 0x20 -> backing 1;
            // mid-page cbuf at CPU VA 0x30_800..0x31_800 (pages 0x30->3, 0x31->6).
            phys_inner.map_page(0x10, 5);
            phys_inner.map_page(0x11, 2);
            // page 0x12 intentionally unmapped
            phys_inner.map_page(0x13, 7);
            phys_inner.map_page(0x20, 1);
            phys_inner.map_page(0x30, 3);
            phys_inner.map_page(0x31, 6);
            let phys = Arc::new(phys_inner);

            let (buffer_renderer, dummy_phys, buffer_ctx) = make_test_deps(0x40000);
            let mut bc = BufferCache::new(buffer_renderer, dummy_phys, buffer_ctx);
            let mm = MemoryManager::new(Box::new(Arc::clone(&phys)));

            // GPU VA 0x10_0000 (4 pages = 16 KiB) -> CPU VA 0x10_000..0x14_000
            // (with unmapped CPU page at +0x2000).
            mm.map(0x10_000, 0x10_0000, 0x4000, PteKind::Pitch);
            // GPU VA 0x20_0000 (1 page) -> CPU VA 0x20_000
            mm.map(0x20_000, 0x20_0000, 0x1000, PteKind::Pitch);
            // GPU VA 0x30_0000 (2 pages) -> CPU VA 0x30_000..0x32_000; bind at +0x800 (mid-page).
            mm.map(0x30_000, 0x30_0000, 0x2000, PteKind::Pitch);
            // Multi-range GPU VA 0x40_0000: page 0 mapped (CPU 0x10_000), page 1 unmapped in GPU PT,
            // page 2 mapped (CPU 0x20_000).
            mm.map(0x10_000, 0x40_0000, 0x1000, PteKind::Pitch);
            mm.map(0x20_000, 0x40_2000, 0x1000, PteKind::Pitch);

            let mut bm = BufferManager::new();
            // Fragment stage (stage = 4, stage_index = 5):
            // slot 2 = multi-page non-contiguous + unmapped hole
            // slot 3 = second cbuf (alternating sampler slot)
            // slot 4 = mid-page aligned cbuf crossing 4 KiB boundary
            // slot 5 = multi-subrange GPU cbuf with PTE_UNMAPPED hole
            bm.set_graphics_uniform_buffer(&mut bc, &mm, 4, 2, 0x10_0000, 0x4000);
            bm.set_graphics_uniform_buffer(&mut bc, &mm, 4, 3, 0x20_0000, 0x1000);
            bm.set_graphics_uniform_buffer(&mut bc, &mm, 4, 4, 0x30_0800, 0x1000);
            bm.set_graphics_uniform_buffer(&mut bc, &mm, 4, 5, 0x40_0000, 0x3000);

            let mut root_table = [0u8; crate::constants::AMPERE_ROOT_TABLE_BYTES];
            root_table[16..20].copy_from_slice(&0x1234_5678u32.to_le_bytes());

            let reader = GraphicsCbufReader::new(
                &bm,
                &mm,
                Some(&root_table),
                7,
                &[],
                [u32::MAX; SHADER_STAGES],
            );

            // 1) Same-page burst reads on slot 2: exact parity + 0 fallback reads + 1 translate.
            phys.read_calls.store(0, Ordering::Relaxed);
            phys.translate_calls.store(0, Ordering::Relaxed);
            for w in [0, 1, 7, 15, 511, 1022, 1023] {
                let got = reader.read_word(5, 2, w);
                let expected = read_packed_texture_id(&bm, &mm, Some(&root_table), 5, 2, w);
                assert_eq!(
                    got, expected,
                    "slot 2 page 0 word {w} (direct={expose_backing})"
                );
                assert_ne!(got, 0);
            }
            if expose_backing {
                // `read_packed_texture_id` itself calls `phys.read` 7 times above; verify
                // the cached reader itself does 0 fallback reads on a fresh pass.
                phys.read_calls.store(0, Ordering::Relaxed);
                phys.translate_calls.store(0, Ordering::Relaxed);
                for w in 0..16 {
                    let _ = reader.read_word(5, 2, w);
                }
                assert_eq!(phys.read_calls.load(Ordering::Relaxed), 0);
                assert_eq!(phys.translate_calls.load(Ordering::Relaxed), 0);
            }

            // 2) Alternating 2-slot reads (slot 2 & slot 3) must NOT thrash the 2-entry cache.
            let _ = reader.read_word(5, 3, 0);
            if expose_backing {
                phys.read_calls.store(0, Ordering::Relaxed);
                phys.translate_calls.store(0, Ordering::Relaxed);
                for w in 0..16 {
                    let a = reader.read_word(5, 2, w);
                    let b = reader.read_word(5, 3, w);
                    assert_ne!(a, b);
                }
                assert_eq!(phys.read_calls.load(Ordering::Relaxed), 0);
                assert_eq!(phys.translate_calls.load(Ordering::Relaxed), 0);
            }

            // 3) Cross-page non-contiguous reads (page 0 -> page 1 -> unmapped page 2 -> page 3),
            // mid-page boundary (slot 4), GPU-unmapped hole (slot 5), out-of-bounds, disabled slot,
            // negative offset, and root table slot must all match uncached reads bit-for-bit.
            let test_cases: &[(usize, i32, i32)] = &[
                (5, 2, 1023),                                      // last word of page 0 (backing 5)
                (5, 2, 1024), // first word of page 1 (backing 2 — non-contiguous!)
                (5, 2, 2047), // last word of page 1
                (5, 2, 2048), // unmapped CPU page 2 -> 0
                (5, 2, 3072), // first word of page 3 (backing 7)
                (5, 2, 4096), // past end of cbuf -> 0
                (5, 2, -1),   // negative offset -> 0
                (5, 4, 0),    // start of mid-page cbuf (+0x800 in page 0x30)
                (5, 4, 511),  // last word of page 0x30
                (5, 4, 512),  // first word of page 0x31 (backing 6)
                (5, 4, 1023), // last word of mid-page cbuf
                (5, 4, 1024), // past end -> 0
                (5, 5, 0),    // multi-subrange sub 0
                (5, 5, 1024), // multi-subrange PTE_UNMAPPED hole -> 0
                (5, 5, 2048), // multi-subrange sub 2
                (5, 7, 0),    // unbound slot -> 0
                (5, -1, 0),   // invalid negative slot -> 0
                (1, 2, 0),    // vertex stage (unbound) -> 0
                (5, crate::constants::AMPERE_ROOT_TABLE_SLOT, 4), // root table hit
                (5, crate::constants::AMPERE_ROOT_TABLE_SLOT, -1), // root table negative
            ];
            for &(stage_idx, slot, word) in test_cases {
                let got = reader.read_word(stage_idx, slot, word);
                let expected =
                    read_packed_texture_id(&bm, &mm, Some(&root_table), stage_idx, slot, word);
                assert_eq!(
                    got, expected,
                    "parity mismatch at stage={stage_idx} slot={slot} word={word} (direct={expose_backing})",
                );
            }

            // 4) `read_words_strided`: crossing page boundaries, unmapped holes,
            // mid-page offsets, stride=2, and extending past cbuf end.
            for &(slot, start, stride, count) in &[
                (2, 1020, 1, 12usize), // crosses page 0 -> page 1 (non-contiguous)
                (2, 2044, 1, 12usize), // crosses page 1 -> unmapped page 2
                (2, 3070, 2, 8usize),  // strided across unmapped page 2 -> page 3
                (4, 508, 1, 10usize),  // mid-page crossing page 0x30 -> 0x31
                (4, 1020, 1, 8usize),  // runs past end of cbuf -> trailing zeros
                (5, 1022, 1, 8usize),  // crosses GPU PTE_UNMAPPED hole
                (2, 10, -1, 4usize),   // negative stride fallback
            ] {
                let mut got = vec![-1i32; count];
                reader.read_words_strided(5, slot, start, stride, &mut got);
                let expected: Vec<i32> = (0..count)
                    .map(|i| {
                        read_packed_texture_id(
                            &bm,
                            &mm,
                            Some(&root_table),
                            5,
                            slot,
                            start.wrapping_add((i as i32).wrapping_mul(stride)),
                        )
                    })
                    .collect();
                assert_eq!(
                    got, expected,
                    "strided mismatch slot={slot} start={start} stride={stride} (direct={expose_backing})",
                );
            }

            // 5) The stamp tells about other constant buffers and root tables.
            let stamp = reader.bindings_stamp();
            assert_eq!(stamp, Some((bm.graphics_uniform_buffer_generation(), 7)));
            let other = GraphicsCbufReader::new(
                &bm,
                &mm,
                Some(&root_table),
                8,
                &[],
                [u32::MAX; SHADER_STAGES],
            );
            assert_ne!(other.bindings_stamp(), stamp);

            // 6) Direct `read_words_strided` inside a mapped page uses zero fallback reads.
            if expose_backing {
                let mut out = [0i32; 64];
                // Prime slot 3 page 0, then verify zero fallback reads and zero re-translates.
                let _ = reader.read_word(5, 3, 0);
                phys.read_calls.store(0, Ordering::Relaxed);
                phys.translate_calls.store(0, Ordering::Relaxed);
                reader.read_words_strided(5, 3, 0, 2, &mut out);
                assert_eq!(phys.read_calls.load(Ordering::Relaxed), 0);
                assert_eq!(phys.translate_calls.load(Ordering::Relaxed), 0);
                for (i, &got) in out.iter().enumerate() {
                    let expected =
                        read_packed_texture_id(&bm, &mm, Some(&root_table), 5, 3, (i as i32) * 2);
                    assert_eq!(got, expected);
                }
            }

            // 7) Per-slot masks isolate unrelated UBO binds from `bindings_stamp`.
            let slot2_mask = [0, 0, 0, 0, 1u32 << 2];
            let masked_before =
                GraphicsCbufReader::new(&bm, &mm, Some(&root_table), 7, &[], slot2_mask)
                    .bindings_stamp();
            // Changing unmasked fragment slot 6 must not alter the masked stamp.
            bm.set_graphics_uniform_buffer(&mut bc, &mm, 4, 6, 0x20_0000, 0x1000);
            let masked_after_unmasked =
                GraphicsCbufReader::new(&bm, &mm, Some(&root_table), 7, &[], slot2_mask)
                    .bindings_stamp();
            assert_eq!(masked_after_unmasked, masked_before);
            // Changing masked fragment slot 2 must alter the masked stamp.
            bm.set_graphics_uniform_buffer(&mut bc, &mm, 4, 2, 0x20_0000, 0x1000);
            let masked_after_masked =
                GraphicsCbufReader::new(&bm, &mm, Some(&root_table), 7, &[], slot2_mask)
                    .bindings_stamp();
            assert_ne!(masked_after_masked, masked_before);

            // 8) Per-stage stamps isolate Fragment from Vertex UBO and 4-byte word root-table churn.
            let vs_and_fs_masks = [1u32 << 0, 0, 0, 0, 1u32 << 2];
            let rt_word_masks = [
                crate::memory::support_buffer_updater::rt_word_bit(0),
                crate::memory::support_buffer_updater::RT_WORDS_NONE,
                crate::memory::support_buffer_updater::RT_WORDS_NONE,
                crate::memory::support_buffer_updater::RT_WORDS_NONE,
                crate::memory::support_buffer_updater::rt_word_bit(2),
            ];
            let mut word_gens = [0u32; crate::memory::support_buffer_updater::ROOT_TABLE_GEN_WORDS];
            word_gens[0] = 10;
            word_gens[2] = 20;
            let stage_reader_7 =
                GraphicsCbufReader::new(&bm, &mm, Some(&root_table), 7, &[], vs_and_fs_masks)
                    .with_root_table_words(rt_word_masks, Some(&word_gens));
            let fs_before = stage_reader_7.bindings_stamp_for_stage(5);
            let vs_before = stage_reader_7.bindings_stamp_for_stage(1);
            // Updating Vertex slot 0 changes Vertex's stamp but leaves Fragment untouched.
            bm.set_graphics_uniform_buffer(&mut bc, &mm, 0, 0, 0x20_0000, 0x1000);
            let stage_reader_vs_changed =
                GraphicsCbufReader::new(&bm, &mm, Some(&root_table), 7, &[], vs_and_fs_masks)
                    .with_root_table_words(rt_word_masks, Some(&word_gens));
            assert_eq!(
                stage_reader_vs_changed.bindings_stamp_for_stage(5),
                fs_before
            );
            assert_ne!(
                stage_reader_vs_changed.bindings_stamp_for_stage(1),
                vs_before
            );
            // Advancing word 0 changes Vertex (word 0) but leaves Fragment (word 2,
            // even inside the same 16-byte chunk!) completely untouched.
            word_gens[0] = 11;
            let stage_reader_word0 =
                GraphicsCbufReader::new(&bm, &mm, Some(&root_table), 8, &[], vs_and_fs_masks)
                    .with_root_table_words(rt_word_masks, Some(&word_gens));
            assert_eq!(stage_reader_word0.bindings_stamp_for_stage(5), fs_before);
            assert_ne!(
                stage_reader_word0.bindings_stamp_for_stage(1),
                stage_reader_vs_changed.bindings_stamp_for_stage(1)
            );
            // Advancing word 2 invalidates Fragment (word 2).
            word_gens[2] = 21;
            let stage_reader_word2 =
                GraphicsCbufReader::new(&bm, &mm, Some(&root_table), 9, &[], vs_and_fs_masks)
                    .with_root_table_words(rt_word_masks, Some(&word_gens));
            assert_ne!(stage_reader_word2.bindings_stamp_for_stage(5), fs_before);

            // 9) `collect_handle_ubos` tracks backing `Buffer` UIDs and returns
            // `Some(0)` for pure root-table stages (`cb_slot_mask == 0`).
            bm.resolve_pending_gp_ubo_masks(&mut bc, &mm, &vs_and_fs_masks);
            let stage_reader_track =
                GraphicsCbufReader::new(&bm, &mm, Some(&root_table), 9, &[], vs_and_fs_masks)
                    .with_root_table_words(rt_word_masks, Some(&word_gens));
            let mut handle_bufs = Vec::new();
            let bloom_fs = stage_reader_track
                .collect_handle_ubos(5, &bc, &mut handle_bufs)
                .expect("fragment slot 2 buffer must be tracked");
            assert_ne!(bloom_fs, 0);
            assert_eq!(handle_bufs.len(), 1);
            let pure_rt_reader =
                GraphicsCbufReader::new(&bm, &mm, Some(&root_table), 9, &[], [0; SHADER_STAGES])
                    .with_root_table_words(rt_word_masks, Some(&word_gens));
            let bloom_pure_rt = pure_rt_reader
                .collect_handle_ubos(5, &bc, &mut handle_bufs)
                .expect("pure root-table stage returns Some(0)");
            assert_eq!(bloom_pure_rt, 0);
            assert_eq!(handle_bufs.len(), 0);
        }
    }

    #[test]
    fn vb_raw_register_cache_skips_size_computation_and_invalidates_cleanly() {
        const VB0: usize = offset_of!(ThreedClassState, vertex_buffer_state);
        const CTRL0: usize = VB0 + offset_of!(VertexBufferState, control);
        const ADDR0_LOW: usize = VB0 + offset_of!(VertexBufferState, address) + 4;
        const DIV0: usize = VB0 + offset_of!(VertexBufferState, divisor);
        const END0_LOW: usize = offset_of!(ThreedClassState, vertex_buffer_end_address) + 4;
        const INST0: usize = offset_of!(ThreedClassState, vertex_buffer_instanced);
        const FIRST_VERTEX: usize = offset_of!(ThreedClassState, first_vertex);
        const FIRST_INSTANCE: usize = offset_of!(ThreedClassState, first_instance);
        const INDEX_TYPE: usize = offset_of!(ThreedClassState, index_buffer_state)
            + offset_of!(IndexBufferRegs, index_type);

        // `Option<CachedVbSlot>` shrinks to <= 40 B with generations hoisted.
        assert!(size_of::<Option<CachedVbSlot>>() <= 40);

        fn bound(fx: &Fx, slot: usize) -> (u64, u64) {
            use ryujinx_memory::range::AddressRange as _;
            let sub = fx.bm.vertex_buffer_range(slot).get_sub_range(0);
            (sub.address(), sub.size())
        }

        let mut fx = make_fx();
        fx.mm.map(0x2000, 0x1000, 0x4000, PteKind::Pitch);
        fx.mm.map(0x40000, 0x40000, 0x2000, PteKind::Pitch);

        // Configure a >256 MiB end-address window on a UInt indexed draw so that
        // `compute_vertex_buffer_size_with_limit` MUST populate `mapped_sizes`.
        wr(&mut fx.state, CTRL0, 16 | (1 << 12));
        wr(&mut fx.state, ADDR0_LOW, 0x1000);
        wr(&mut fx.state, END0_LOW, 0x2000_0FFF); // vb_size = 512 MiB
        wr(&mut fx.state, INDEX_TYPE, 2); // UInt
        fx.draw.draw_indexed = true;

        run_group(&mut fx, VERTEX_BUFFER_STATE_INDEX);
        assert_eq!(fx.updater.vb_raw_fast_hits, 0);
        assert_eq!(fx.updater.vb_size_computations, 1);
        assert_eq!(fx.updater.vb_is_mapped_calls, 0);
        assert_eq!(bound(&fx, 0), (0x2000, 0x4000));

        // Identical call must hit Stage 1 BEFORE `compute_vertex_buffer_size_with_limit`
        // and `is_mapped` (leaving both counters untouched!).
        run_group(&mut fx, VERTEX_BUFFER_STATE_INDEX);
        assert_eq!(fx.updater.vb_raw_fast_hits, 1);
        assert_eq!(fx.updater.vb_size_computations, 1);
        assert_eq!(fx.updater.vb_is_mapped_calls, 0);

        // Switching to a `vb_size` on `UByte` where `vb_size > index_limit`:
        // changing `vb_size` misses Stage 1 (computes size), hits Stage 2
        // (same resolved size -> skips `is_mapped`), then repeating hits Stage 1!
        wr(&mut fx.state, END0_LOW, 0x3FFF); // vb_size = 0x3000
        wr(&mut fx.state, INDEX_TYPE, 0); // UByte
        wr(&mut fx.state, FIRST_VERTEX, 0x100); // limit = 0x200 * 16 = 0x2000
        run_group(&mut fx, VERTEX_BUFFER_STATE_INDEX);
        let raw_before = fx.updater.vb_raw_fast_hits;
        let fast_before = fx.updater.vb_fast_hits;
        let size_before = fx.updater.vb_size_computations;
        let mapped_before = fx.updater.vb_is_mapped_calls;
        wr(&mut fx.state, END0_LOW, 0x37FF); // vb_size = 0x2800
        run_group(&mut fx, VERTEX_BUFFER_STATE_INDEX);
        assert_eq!(fx.updater.vb_raw_fast_hits, raw_before);
        assert_eq!(fx.updater.vb_fast_hits, fast_before + 1);
        assert_eq!(fx.updater.vb_size_computations, size_before + 1);
        assert_eq!(fx.updater.vb_is_mapped_calls, mapped_before);
        assert_eq!(bound(&fx, 0), (0x2000, 0x2000));
        // Repeating with the same `vb_size` now hits Stage 1 (0 size/is_mapped calls)!
        run_group(&mut fx, VERTEX_BUFFER_STATE_INDEX);
        assert_eq!(fx.updater.vb_raw_fast_hits, raw_before + 1);
        assert_eq!(fx.updater.vb_size_computations, size_before + 1);
        assert_eq!(fx.updater.vb_is_mapped_calls, mapped_before);

        // Toggling `instanced` (even with `divisor == 0`!) must invalidate Stage 1
        // on a non-indexed draw because instanced slots ignore vertex_count.
        wr(&mut fx.state, END0_LOW, 0x2FFF); // vb_size = 0x2000
        fx.draw.draw_indexed = false;
        fx.draw.draw_vertex_count = 4;
        wr(&mut fx.state, INST0, 0);
        wr(&mut fx.state, DIV0, 0);
        run_group(&mut fx, VERTEX_BUFFER_STATE_INDEX);
        assert_eq!(bound(&fx, 0), (0x2000, 64));
        let raw_before_inst = fx.updater.vb_raw_fast_hits;
        wr(&mut fx.state, INST0, 1);
        run_group(&mut fx, VERTEX_BUFFER_STATE_INDEX);
        assert_eq!(fx.updater.vb_raw_fast_hits, raw_before_inst);
        assert_eq!(bound(&fx, 0), (0x2000, 0x2000));

        // Once instanced, changing `draw_vertex_count` / `first_instance` / `draw_indexed`
        // STILL hits Stage 1 (`VB_DRAW_KEY_INDEPENDENT`)!
        fx.draw.draw_vertex_count = 128;
        wr(&mut fx.state, FIRST_INSTANCE, 7);
        fx.draw.draw_indexed = true;
        run_group(&mut fx, VERTEX_BUFFER_STATE_INDEX);
        assert_eq!(fx.updater.vb_raw_fast_hits, raw_before_inst + 1);

        // Changing `divisor` invalidates Stage 1 and sets `is_any_vb_instanced`.
        let raw_before_div = fx.updater.vb_raw_fast_hits;
        wr(&mut fx.state, DIV0, 2);
        run_group(&mut fx, VERTEX_BUFFER_STATE_INDEX);
        assert_eq!(fx.updater.vb_raw_fast_hits, raw_before_div);
        assert!(fx.draw.is_any_vb_instanced);
        // Identical instanced draw hits Stage 1 and still sets `is_any_vb_instanced`.
        fx.draw.is_any_vb_instanced = false;
        run_group(&mut fx, VERTEX_BUFFER_STATE_INDEX);
        assert_eq!(fx.updater.vb_raw_fast_hits, raw_before_div + 1);
        assert!(fx.draw.is_any_vb_instanced);

        // `remap_gen` and `buf_cache_gen` changes invalidate Stage 1 cleanly.
        let raw_before_gens = fx.updater.vb_raw_fast_hits;
        fx.mm.map(0x8000, 0x1000, 0x4000, PteKind::Pitch);
        run_group(&mut fx, VERTEX_BUFFER_STATE_INDEX);
        assert_eq!(fx.updater.vb_raw_fast_hits, raw_before_gens);
        assert_eq!(bound(&fx, 0), (0x8000, 0x2000));

        let _ = fx.bc.translate_and_create_multi_buffers(
            &fx.mm,
            0x40000,
            0x1000,
            crate::memory::BufferStage::None,
        );
        let _ = fx.bc.translate_and_create_multi_buffers(
            &fx.mm,
            0x40000,
            0x2000,
            crate::memory::BufferStage::None,
        );
        run_group(&mut fx, VERTEX_BUFFER_STATE_INDEX);
        assert_eq!(fx.updater.vb_raw_fast_hits, raw_before_gens);
    }

    #[test]
    fn g26_precomputed_root_table_flag_matches_binding_scan() {
        use crate::engine::test_utils::MockProgram;
        use crate::shader::CachedShaderStage;
        use ryujinx_graphics_shader::descriptors::TextureDescriptor;
        use ryujinx_graphics_shader::enums::{
            SamplerType, ShaderStage, TextureFormat, TextureUsageFlags,
        };
        use ryujinx_graphics_shader::program::ShaderProgramInfo;

        let gs = GpuChannelGraphicsState::default();
        for cbuf_slot in [2, crate::constants::AMPERE_ROOT_TABLE_SLOT] {
            let tex = TextureDescriptor::new(
                0,
                0,
                SamplerType::TEXTURE_2D,
                TextureFormat::Unknown,
                cbuf_slot,
                0,
                1,
                false,
                TextureUsageFlags::empty(),
            );
            let mut shaders: Vec<Option<CachedShaderStage>> = (0..6).map(|_| None).collect();
            shaders[5] = Some(CachedShaderStage::new(
                Some(ShaderProgramInfo {
                    stage: ShaderStage::Fragment,
                    textures: vec![tex],
                    ..ShaderProgramInfo::default()
                }),
                None,
                None,
            ));
            let prog = CachedShaderProgram::new(
                Arc::new(MockProgram),
                ShaderSpecializationState::new_graphics(&gs, None, None),
                shaders,
            );
            assert_eq!(
                prog.switch_summary.texture_handles_in_root_table,
                has_handles_in_root_table(&prog.bindings),
            );
        }
    }

    #[test]
    fn g23_ib_covering_fast_path_updates_offset_and_type_via_state_updater() {
        const IB: usize = offset_of!(ThreedClassState, index_buffer_state);
        const ADDR_LOW: usize = IB + offset_of!(IndexBufferRegs, address) + 4;
        const INDEX_TYPE: usize = IB + offset_of!(IndexBufferRegs, index_type);

        let mut fx = make_fx();
        fx.mm.map(0x10000, 0x8000_0000, 0x8000, PteKind::Pitch);
        fx.mm.map(0x28000, 0x8000_8000, 0x2000, PteKind::Pitch);
        fx.bc
            .create_buffer(0x10000, 0x8000, crate::memory::BufferStage::IndexBuffer);

        // Initial bind at 0x8000_0000 (UShort, 256 indices = 512 B).
        wr(&mut fx.state, ADDR_LOW, 0x8000_0000);
        wr(&mut fx.state, INDEX_TYPE, 1); // UShort
        fx.draw.first_index = 0;
        fx.draw.index_count = 256;
        run_group(&mut fx, INDEX_BUFFER_STATE_INDEX);
        assert_eq!(
            fx.updater
                .index_buffer_source
                .map(|s| (s.gpu_va, s.index_type)),
            Some((0x8000_0000, 1))
        );

        // Advance IB offset inside the covering buffer and switch to UInt.
        wr(&mut fx.state, ADDR_LOW, 0x8000_1200);
        wr(&mut fx.state, INDEX_TYPE, 2); // UInt
        fx.draw.index_count = 128;
        run_group(&mut fx, INDEX_BUFFER_STATE_INDEX);
        assert_eq!(
            fx.updater
                .index_buffer_source
                .map(|s| (s.gpu_va, s.index_type)),
            Some((0x8000_1200, 2))
        );

        // Commit and verify host pipeline received the exact offset and type.
        let deps = deps!(fx);
        deps.buffer_manager.commit_graphics_bindings(
            deps.context.renderer(),
            deps.buffer_cache,
            deps.context.capabilities(),
            true,
            deps.support_buffer_updater,
        );
        // Cross non-contiguous boundary and ensure g23 falls back cleanly.
        wr(&mut fx.state, ADDR_LOW, 0x8000_7800);
        wr(&mut fx.state, INDEX_TYPE, 1);
        fx.draw.index_count = 0x800; // 0x1000 bytes -> crosses 0x8000_8000 boundary
        run_group(&mut fx, INDEX_BUFFER_STATE_INDEX);
        assert_eq!(
            fx.updater
                .index_buffer_source
                .map(|s| (s.gpu_va, s.index_type)),
            Some((0x8000_7800, 1))
        );
    }

    #[test]
    fn ib_require_index_range_covered_size_skips_smaller_and_invalidates_on_override_and_gens() {
        const IB: usize = offset_of!(ThreedClassState, index_buffer_state);
        const ADDR_LOW: usize = IB + offset_of!(IndexBufferRegs, address) + 4;
        const INDEX_TYPE: usize = IB + offset_of!(IndexBufferRegs, index_type);

        fn check_dirty(fx: &mut Fx, first_index: i32, index_count: i32) -> bool {
            let deps = deps!(fx);
            fx.updater
                .require_index_range(&fx.state, first_index, index_count, &deps);
            fx.updater.is_group_dirty(INDEX_BUFFER_STATE_INDEX)
        }

        let mut fx = make_fx();
        fx.mm.map(0x2000, 0x1000, 0x4000, PteKind::Pitch);
        fx.mm.map(0x40000, 0x40000, 0x4000, PteKind::Pitch);
        wr(&mut fx.state, ADDR_LOW, 0x1000);
        wr(&mut fx.state, INDEX_TYPE, 1); // UShort (2B/index)
        fx.draw.first_index = 0;
        fx.draw.index_count = 100; // covered_size = 200 bytes
        fx.updater.update_tracker.update(u64::MAX, |_| {});

        run_group(&mut fx, INDEX_BUFFER_STATE_INDEX);
        assert_eq!(
            fx.updater.index_buffer_source.map(|s| s.covered_size),
            Some(200)
        );

        // Smaller or shifted ranges within `covered_size` (200B) skip g23 dirtying!
        assert!(!check_dirty(&mut fx, 0, 60)); // 120 <= 200
        assert!(!check_dirty(&mut fx, 20, 50)); // 140 <= 200
        assert!(!check_dirty(&mut fx, 40, 60)); // 200 <= 200

        // Growing past `covered_size` dirties g23.
        assert!(check_dirty(&mut fx, 0, 120)); // 240 > 200
        fx.draw.index_count = 120;
        run_group(&mut fx, INDEX_BUFFER_STATE_INDEX);
        assert_eq!(
            fx.updater.index_buffer_source.map(|s| s.covered_size),
            Some(240)
        );
        assert!(!check_dirty(&mut fx, 0, 100)); // 200 <= 240

        // `set_index_buffer_range` inline override MUST invalidate covered-size skip!
        use ryujinx_graphics_gal::BackendRenderer as _;
        fx.bm.set_index_buffer_range(
            fx.ctx.renderer().pipeline(),
            ryujinx_graphics_gal::BufferRange::EMPTY,
            IndexType::UInt,
        );
        assert!(
            check_dirty(&mut fx, 0, 60),
            "set_index_buffer_range override must force g23 dirty"
        );
        fx.draw.index_count = 100;
        run_group(&mut fx, INDEX_BUFFER_STATE_INDEX);
        assert!(!check_dirty(&mut fx, 0, 60));

        // `remap_gen` change invalidates covered-size skip even for smaller ranges.
        fx.mm.map(0x8000, 0x8000, 0x1000, PteKind::Pitch);
        assert!(check_dirty(&mut fx, 0, 60));
        run_group(&mut fx, INDEX_BUFFER_STATE_INDEX);
        assert!(!check_dirty(&mut fx, 0, 60));

        // `buf_cache_gen` change invalidates covered-size skip even for smaller ranges.
        let _ = fx.bc.translate_and_create_multi_buffers(
            &fx.mm,
            0x40000,
            0x1000,
            crate::memory::BufferStage::None,
        );
        let old_gen = fx.bc.removal_generation();
        let _ = fx.bc.translate_and_create_multi_buffers(
            &fx.mm,
            0x40000,
            0x2000,
            crate::memory::BufferStage::None,
        );
        assert_ne!(fx.bc.removal_generation(), old_gen);
        assert!(check_dirty(&mut fx, 0, 60));
    }

    /// The number of indices only matters if there are more than what is bound, no matter
    /// if it comes from the register or from an argument of the draw.
    #[test]
    fn index_count_does_not_dirty_the_index_buffer_while_it_is_covered() {
        const IB: usize = offset_of!(ThreedClassState, index_buffer_state);
        const COUNT: usize = offset_of!(ThreedClassState, index_buffer_count);

        /// Draws like `DrawEnd` does, and returns the size that is bound and the number of
        /// updates that found it to be sufficient.
        fn draw(fx: &mut Fx, count: u32) -> (u64, u64) {
            write_register(fx, COUNT, count);
            assert!(!fx.updater.is_group_dirty(INDEX_BUFFER_STATE_INDEX));
            fx.draw.draw_indexed = true;
            fx.draw.draw_uses_engine_state = true;
            fx.draw.index_count = count as i32;
            run_update(fx);
            assert!(!fx.updater.is_group_dirty(INDEX_BUFFER_STATE_INDEX));
            let source = fx.updater.index_buffer_source.expect("an index buffer");
            (source.covered_size, fx.updater.ib_skips)
        }

        let mut fx = make_fx();
        fx.mm.map(0x2000, 0x1000, 0x4000, PteKind::Pitch);
        write_register(
            &mut fx,
            IB + offset_of!(IndexBufferRegs, address) + 4,
            0x1000,
        );
        write_register(&mut fx, IB + offset_of!(IndexBufferRegs, index_type), 1); // UShort
        fx.updater.update_tracker.update(u64::MAX, |_| {});

        assert_eq!(draw(&mut fx, 100), (200, 0));
        for count in [100, 60, 3] {
            assert_eq!(draw(&mut fx, count), (200, 0));
            let source = fx.updater.index_buffer_source;
            assert_eq!(source.map(|source| source.index_count), Some(100));
        }
        assert_eq!(draw(&mut fx, 120), (240, 0));

        // These registers make the state dirty, but the same buffer is sufficient.
        let end_address_low = IB + offset_of!(IndexBufferRegs, end_address) + 4;
        for (skips, value) in [(1, 0x2FFF), (2, 0x3FFF)] {
            write_register(&mut fx, end_address_low, value);
            assert!(fx.updater.is_group_dirty(INDEX_BUFFER_STATE_INDEX));
            fx.draw.index_count = 50;
            run_update(&mut fx);
            assert_eq!(fx.updater.ib_skips, skips);
        }

        // Draws that were emulated with compute shaders replaced it on the host.
        fx.updater.force_dirty(INDEX_BUFFER_STATE_INDEX);
        run_update(&mut fx);
        assert_eq!(fx.updater.ib_skips, 2);
        assert!(fx.updater.index_buffer_source.is_some());

        // Another buffer that was not set because the first draw did not have any indices.
        write_register(
            &mut fx,
            IB + offset_of!(IndexBufferRegs, address) + 4,
            0x2000,
        );
        fx.draw.index_count = 0;
        run_update(&mut fx);
        assert_eq!(draw(&mut fx, 10), (20, 2));
        let source = fx.updater.index_buffer_source;
        assert_eq!(source.map(|source| source.gpu_va), Some(0x2000));
    }

    #[test]
    fn g0_vb_skips_is_mapped_when_offset_advances_inside_cached_pool() {
        const VB_BASE: usize = offset_of!(ThreedClassState, vertex_buffer_state);
        const VB_END_BASE: usize = offset_of!(ThreedClassState, vertex_buffer_end_address);

        let mut fx = make_fx();
        fx.mm.map(0x10000, 0x9000_0000, 0x8000, PteKind::Pitch);
        fx.bc
            .create_buffer(0x10000, 0x8000, crate::memory::BufferStage::VertexBuffer);
        fx.draw.draw_indexed = true;

        use ryujinx_memory::range::AddressRange as _;
        let bound_vb0 = |fx: &Fx| {
            let sub = fx.bm.vertex_buffer_range(0).get_sub_range(0);
            (sub.address(), sub.size())
        };

        // Bind slot 0 at 0x9000_0000 (size 0x200): `set_vertex_buffer_fast`
        // reports mapped status directly without calling `memory_manager.is_mapped`.
        wr(
            &mut fx.state,
            VB_BASE + offset_of!(VertexBufferState, control),
            (1 << 12) | 16,
        );
        wr(
            &mut fx.state,
            VB_BASE + offset_of!(VertexBufferState, address) + 4,
            0x9000_0000,
        );
        wr(&mut fx.state, VB_END_BASE + 4, 0x9000_01FF);
        run_group(&mut fx, VERTEX_BUFFER_STATE_INDEX);
        assert_eq!(fx.updater.vb_is_mapped_calls, 0);
        assert_eq!(bound_vb0(&fx), (0x10000, 0x200));

        // Advance VB address within the same verified 4 KiB page -> hits
        // `vb_contiguous_cache` with zero `is_mapped` calls.
        wr(
            &mut fx.state,
            VB_BASE + offset_of!(VertexBufferState, address) + 4,
            0x9000_0400,
        );
        wr(&mut fx.state, VB_END_BASE + 4, 0x9000_05FF);
        run_group(&mut fx, VERTEX_BUFFER_STATE_INDEX);
        assert_eq!(
            fx.updater.vb_is_mapped_calls, 0,
            "verified VB offset advance inside cached pool must skip is_mapped"
        );
        assert_eq!(bound_vb0(&fx), (0x10400, 0x200));

        // Remapping invalidates `vb_contiguous_cache` and still resolves cleanly
        // via `set_vertex_buffer_fast` with zero `is_mapped` calls.
        fx.mm.map(0x20000, 0x9001_0000, 0x1000, PteKind::Pitch);
        wr(
            &mut fx.state,
            VB_BASE + offset_of!(VertexBufferState, address) + 4,
            0x9000_0800,
        );
        wr(&mut fx.state, VB_END_BASE + 4, 0x9000_09FF);
        run_group(&mut fx, VERTEX_BUFFER_STATE_INDEX);
        assert_eq!(fx.updater.vb_is_mapped_calls, 0);
        assert_eq!(bound_vb0(&fx), (0x10800, 0x200));
    }

    #[test]
    fn compute_graphics_tex_cb_slot_masks_splits_single_array_and_image_masks() {
        use crate::engine::test_utils::MockProgram;
        use crate::image::texture_bindings_manager::CbufWordReader as _;
        use crate::shader::CachedShaderStage;
        use ryujinx_graphics_shader::descriptors::TextureDescriptor;
        use ryujinx_graphics_shader::enums::{
            SamplerType, ShaderStage, TextureFormat, TextureUsageFlags,
        };
        use ryujinx_graphics_shader::program::ShaderProgramInfo;

        let gs = GpuChannelGraphicsState::default();
        let rt_slot = crate::constants::AMPERE_ROOT_TABLE_SLOT;
        let single_tex = TextureDescriptor::new(
            0,
            0,
            SamplerType::TEXTURE_2D,
            TextureFormat::Unknown,
            1, // CB slot 1
            0,
            1,
            false,
            TextureUsageFlags::empty(),
        );
        let single_tex_rt = TextureDescriptor::new(
            0,
            1,
            SamplerType::TEXTURE_2D,
            TextureFormat::Unknown,
            rt_slot,
            2, // RT bank 0 (byte offset 8 >> 4)
            1,
            false,
            TextureUsageFlags::empty(),
        );
        let array_tex = TextureDescriptor::new(
            0,
            2,
            SamplerType::TEXTURE_2D,
            TextureFormat::Unknown,
            3, // CB slot 3 (bindless array)
            0,
            64,
            false,
            TextureUsageFlags::empty(),
        );
        let array_tex_rt = TextureDescriptor::new(
            0,
            3,
            SamplerType::TEXTURE_2D,
            TextureFormat::Unknown,
            rt_slot,
            32, // RT bank 2
            8,
            false,
            TextureUsageFlags::empty(),
        );
        let storage_img = TextureDescriptor::new(
            0,
            0,
            SamplerType::TEXTURE_2D,
            TextureFormat::Unknown,
            5, // CB slot 5
            0,
            1,
            false,
            TextureUsageFlags::IMAGE_STORE,
        );
        let storage_img_rt = TextureDescriptor::new(
            0,
            1,
            SamplerType::TEXTURE_2D,
            TextureFormat::Unknown,
            rt_slot,
            64, // RT bank 4
            1,
            false,
            TextureUsageFlags::IMAGE_STORE,
        );

        let mut shaders: Vec<Option<CachedShaderStage>> = (0..6).map(|_| None).collect();
        shaders[5] = Some(CachedShaderStage::new(
            Some(ShaderProgramInfo {
                stage: ShaderStage::Fragment,
                textures: vec![single_tex, single_tex_rt, array_tex, array_tex_rt],
                images: vec![storage_img, storage_img_rt],
                ..ShaderProgramInfo::default()
            }),
            None,
            None,
        ));
        let prog = CachedShaderProgram::new(
            Arc::new(MockProgram),
            ShaderSpecializationState::new_graphics(&gs, None, None),
            shaders,
        );

        let masks = super::compute_graphics_tex_cb_slot_masks(&prog, 2);
        // Fragment is stage index 4 in `SHADER_STAGES`.
        assert_eq!(masks.single_tex_cb_slots[4], 1u32 << 1);
        assert_eq!(
            masks.single_tex_rt_words[4],
            crate::memory::support_buffer_updater::rt_word_bit(2)
        );
        assert_eq!(masks.img_cb_slots[4], 1u32 << 5);
        assert_eq!(
            masks.img_rt_words[4],
            crate::memory::support_buffer_updater::rt_word_bit(64)
        );
        assert_eq!(
            masks.all_cb_slots[4],
            (1u32 << 1) | (1u32 << 3) | (1u32 << 5)
        );
        assert!(masks.any_uses_root_table);

        // Verify `GraphicsCbufReader` isolates single-texture vs image stamps at 4-byte word granularity.
        let mut fx = make_fx();
        fx.mm.map(0x1000, 0x10_0000, 0x8000, PteKind::Pitch);
        fx.bm
            .set_graphics_uniform_buffer(&mut fx.bc, &fx.mm, 4, 1, 0x10_0000, 0x1000);
        fx.bm
            .set_graphics_uniform_buffer(&mut fx.bc, &fx.mm, 4, 3, 0x10_1000, 0x1000);
        fx.bm
            .set_graphics_uniform_buffer(&mut fx.bc, &fx.mm, 4, 5, 0x10_2000, 0x1000);
        let mut word_gens = [1u32; crate::memory::support_buffer_updater::ROOT_TABLE_GEN_WORDS];
        let r0 = GraphicsCbufReader::new(&fx.bm, &fx.mm, None, 1, &[], masks.single_tex_cb_slots)
            .with_root_table_words(masks.single_tex_rt_words, Some(&word_gens))
            .with_image_masks(masks.img_cb_slots, masks.img_rt_words, Some(&word_gens))
            .with_all_cb_slot_masks(masks.all_cb_slots);
        let tex_s0 = r0.bindings_stamp_for_stage(5);
        let img_s0 = r0.bindings_stamp_for_image_stage(5);

        // Changing array CB slot 3, image CB slot 5, and sibling 4-byte word 3
        // (same 16B bank as word 2!) leaves single-texture word 2 stamp untouched.
        fx.bm
            .set_graphics_uniform_buffer(&mut fx.bc, &fx.mm, 4, 3, 0x10_3000, 0x1000);
        fx.bm
            .set_graphics_uniform_buffer(&mut fx.bc, &fx.mm, 4, 5, 0x10_4000, 0x1000);
        word_gens[3] = 9;
        word_gens[32] = 9;
        word_gens[64] = 9;
        let r1 = GraphicsCbufReader::new(&fx.bm, &fx.mm, None, 1, &[], masks.single_tex_cb_slots)
            .with_root_table_words(masks.single_tex_rt_words, Some(&word_gens))
            .with_image_masks(masks.img_cb_slots, masks.img_rt_words, Some(&word_gens))
            .with_all_cb_slot_masks(masks.all_cb_slots);
        assert_eq!(r1.bindings_stamp_for_stage(5), tex_s0);
        assert_ne!(r1.bindings_stamp_for_image_stage(5), img_s0);

        // Changing single-texture CB slot 1 and word 2 invalidates texture stamp
        // while leaving image stamp unchanged.
        let img_s1 = r1.bindings_stamp_for_image_stage(5);
        fx.bm
            .set_graphics_uniform_buffer(&mut fx.bc, &fx.mm, 4, 1, 0x10_5000, 0x1000);
        word_gens[2] = 9;
        let r2 = GraphicsCbufReader::new(&fx.bm, &fx.mm, None, 1, &[], masks.single_tex_cb_slots)
            .with_root_table_words(masks.single_tex_rt_words, Some(&word_gens))
            .with_image_masks(masks.img_cb_slots, masks.img_rt_words, Some(&word_gens))
            .with_all_cb_slot_masks(masks.all_cb_slots);
        assert_ne!(r2.bindings_stamp_for_stage(5), tex_s0);
        assert_eq!(r2.bindings_stamp_for_image_stage(5), img_s1);
    }

    #[test]
    fn state_updater_cached_cbuf_backing_reuses_and_invalidates_on_cpu_remap() {
        use parking_lot::RwLock;
        use ryujinx_memory::tracking::{
            MemoryTracking, MultiRegionHandle, RegionFlags, RegionHandle, SmartMultiRegionHandle,
            TrackableMemory,
        };
        use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

        use crate::image::texture_bindings_manager::CbufWordReader as _;
        use crate::memory::physical_memory::CpuMemoryBackend;
        use ryujinx_memory::range::HostMemoryRange;
        use ryujinx_memory::writable_region::WritableRegion;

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

        struct RingBackedMem {
            backing: Box<[u8]>,
            page_map: RwLock<Vec<u64>>,
            cpu_remap_gen: AtomicU64,
            report_remap_gen: AtomicBool,
            backing_info_calls: AtomicUsize,
            translate_calls: AtomicUsize,
            tracking: MemoryTracking,
        }

        impl RingBackedMem {
            fn new(guest_pages: usize, backing_pages: usize) -> Self {
                let mut backing = vec![0u8; backing_pages * 4096].into_boxed_slice();
                for page in 0..backing_pages {
                    for word in 0..1024usize {
                        let val = (((page as u32) + 1) << 20) | (word as u32);
                        let off = page * 4096 + word * 4;
                        backing[off..off + 4].copy_from_slice(&val.to_le_bytes());
                    }
                }
                let tracking = MemoryTracking::new(Box::new(NoopTrackable), 4096, false);
                tracking.map(0, (guest_pages as u64) * 4096);
                Self {
                    backing,
                    page_map: RwLock::new((0..guest_pages as u64).collect()),
                    cpu_remap_gen: AtomicU64::new(1),
                    report_remap_gen: AtomicBool::new(true),
                    backing_info_calls: AtomicUsize::new(0),
                    translate_calls: AtomicUsize::new(0),
                    tracking,
                }
            }

            fn remap_guest_page(&self, guest_page: usize, backing_page: u64) {
                self.page_map.write()[guest_page] = backing_page;
                self.cpu_remap_gen.fetch_add(1, Ordering::Release);
            }
        }

        struct SharedRingMem(Arc<RingBackedMem>);

        impl CpuMemoryBackend for SharedRingMem {
            fn read(&self, va: u64, data: &mut [u8]) {
                let map = self.0.page_map.read();
                let mut off = 0usize;
                while off < data.len() {
                    let cur = va + (off as u64);
                    let gp = (cur / 4096) as usize;
                    let page_off = (cur % 4096) as usize;
                    let chunk = (4096 - page_off).min(data.len() - off);
                    if let Some(&bp) = map.get(gp) {
                        let src = (bp as usize) * 4096 + page_off;
                        data[off..off + chunk].copy_from_slice(&self.0.backing[src..src + chunk]);
                    } else {
                        data[off..off + chunk].fill(0);
                    }
                    off += chunk;
                }
            }
            fn write(&self, _va: u64, _data: &[u8]) {}
            fn write_untracked(&self, _va: u64, _data: &[u8]) {}
            fn get_span(&self, va: u64, size: usize, _tracked: bool) -> Vec<u8> {
                let mut out = vec![0u8; size];
                self.read(va, &mut out);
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
                _va: u64,
                _size: u64,
                _write: bool,
                _precise: bool,
                _exempt_id: Option<i32>,
            ) {
            }
            fn get_writable_region(&self, va: u64, size: usize, _tracked: bool) -> WritableRegion {
                WritableRegion::unmanaged(self.get_span(va, size, false))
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
                self.0.backing_info_calls.fetch_add(1, Ordering::Relaxed);
                Some((self.0.backing.as_ptr() as usize, self.0.backing.len()))
            }
            fn translate_to_backing_pa(&self, va: u64) -> Option<u64> {
                self.0.translate_calls.fetch_add(1, Ordering::Relaxed);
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

        let mem = Arc::new(RingBackedMem::new(8, 12));
        let pm = Arc::new(PhysicalMemory::new(Box::new(SharedRingMem(Arc::clone(
            &mem,
        )))));
        let (buf_renderer, dummy_phys, buf_ctx) = make_test_deps(0x10_000);
        let mut bc = BufferCache::new(buf_renderer, dummy_phys, buf_ctx);
        let mm = MemoryManager::new(Box::new(Arc::clone(&pm)));
        mm.map(0x2000, 0x50_0000, 0x2000, PteKind::Pitch);
        let mut bm = BufferManager::new();
        let mut updater: StateUpdater<MockRenderer> = StateUpdater::new();

        // Draw 1: queries `backing_host_info()` once and populates persistent page cache + TLB.
        bm.set_graphics_uniform_buffer(&mut bc, &mm, 4, 0, 0x50_0000, 0x100);
        let (base1, size1) = updater
            .cached_cbuf_backing(&mm, &pm)
            .expect("backing available");
        {
            let reader1 =
                GraphicsCbufReader::new(&bm, &mm, None, 0, &[], [u32::MAX; SHADER_STAGES])
                    .with_cached_backing(base1, size1)
                    .with_persistent_page_cache(&mut updater.cbuf_page_cache);
            assert_eq!(reader1.read_word(5, 0, 3), (3 << 20) | 3);
            // Hoisted single-CB host window returns the exact same words!
            let win = reader1
                .single_cb_host_window(5, 0, 0, 5)
                .expect("single-page CB host window");
            assert_eq!(win.read_word(3), (3 << 20) | 3);
            assert_eq!(win.read_word(5), (3 << 20) | 5);
        }
        assert_eq!(mem.backing_info_calls.load(Ordering::Relaxed), 1);
        assert_eq!(mem.translate_calls.load(Ordering::Relaxed), 1);

        // Draw 1b: fresh `GraphicsCbufReader` on next commit hits persistent page cache
        // with ZERO `translate_to_backing_pa()` calls when slot gen is unchanged.
        {
            let reader1b =
                GraphicsCbufReader::new(&bm, &mm, None, 0, &[], [u32::MAX; SHADER_STAGES])
                    .with_cached_backing(base1, size1)
                    .with_persistent_page_cache(&mut updater.cbuf_page_cache);
            assert_eq!(reader1b.read_word(5, 0, 5), (3 << 20) | 5);
        }
        assert_eq!(
            mem.translate_calls.load(Ordering::Relaxed),
            1,
            "persistent page cache must skip translate_to_backing_pa across commits"
        );

        // Draw 2: dynamic UBO ring advances +256B within the SAME 4 KiB CPU-VA page.
        // Page-keyed `CbufBackingTlb` hits in O(1) with ZERO `translate_to_backing_pa()` calls!
        bm.set_graphics_uniform_buffer(&mut bc, &mm, 4, 0, 0x50_0100, 0x100);
        let (base2, size2) = updater
            .cached_cbuf_backing(&mm, &pm)
            .expect("backing cached");
        assert_eq!((base2, size2), (base1, size1));
        {
            let reader2 =
                GraphicsCbufReader::new(&bm, &mm, None, 0, &[], [u32::MAX; SHADER_STAGES])
                    .with_cached_backing(base2, size2)
                    .with_persistent_page_cache(&mut updater.cbuf_page_cache);
            assert_eq!(reader2.read_word(5, 0, 3), (3 << 20) | 0x43);
            let win2 = reader2
                .single_cb_host_window(5, 0, 0, 4)
                .expect("hoisted window across +256B advance");
            assert_eq!(win2.read_word(3), (3 << 20) | 0x43);
        }
        assert_eq!(mem.backing_info_calls.load(Ordering::Relaxed), 1);
        assert_eq!(
            mem.translate_calls.load(Ordering::Relaxed),
            1,
            "page-keyed CbufBackingTlb must skip translate_to_backing_pa across +256B ring advances on same 4 KiB page"
        );

        // Draw 2b: advancing into the NEXT 4 KiB page translates that new page once.
        bm.set_graphics_uniform_buffer(&mut bc, &mm, 4, 0, 0x50_1000, 0x100);
        {
            let reader2b =
                GraphicsCbufReader::new(&bm, &mm, None, 0, &[], [u32::MAX; SHADER_STAGES])
                    .with_cached_backing(base2, size2)
                    .with_persistent_page_cache(&mut updater.cbuf_page_cache);
            assert_eq!(reader2b.read_word(5, 0, 3), (4 << 20) | 3);
        }
        assert_eq!(mem.translate_calls.load(Ordering::Relaxed), 2);

        // Draw 3: `cpu_remap_generation()` bump clears persistent page cache + TLB and re-queries backing.
        bm.set_graphics_uniform_buffer(&mut bc, &mm, 4, 0, 0x50_0100, 0x100);
        mem.remap_guest_page(2, 9);
        let (base3, size3) = updater
            .cached_cbuf_backing(&mm, &pm)
            .expect("backing refreshed");
        {
            let reader3 =
                GraphicsCbufReader::new(&bm, &mm, None, 0, &[], [u32::MAX; SHADER_STAGES])
                    .with_cached_backing(base3, size3)
                    .with_persistent_page_cache(&mut updater.cbuf_page_cache);
            assert_eq!(reader3.read_word(5, 0, 3), (10 << 20) | 0x43);
        }
        assert_eq!(mem.backing_info_calls.load(Ordering::Relaxed), 2);
        assert_eq!(
            mem.translate_calls.load(Ordering::Relaxed),
            3,
            "cpu_remap_generation bump must clear persistent page cache and TLB"
        );

        // Draw 3b: multi-page contiguous vs non-contiguous `single_cb_host_window`
        // AND cross-page alternating `read_word` without thrashing `persistent_pages`.
        // Guest pages 4 and 5 map contiguously to backing pages 4 and 5, while
        // guest pages 2 and 3 map non-contiguously (backing pages 9 and 3).
        mm.map(0x4000, 0x51_0000, 0x2000, PteKind::Pitch);
        bm.set_graphics_uniform_buffer(&mut bc, &mm, 4, 0, 0x51_0000, 0x2000);
        {
            let reader3b =
                GraphicsCbufReader::new(&bm, &mm, None, 0, &[], [u32::MAX; SHADER_STAGES])
                    .with_cached_backing(base3, size3)
                    .with_persistent_page_cache(&mut updater.cbuf_page_cache);
            // Cross-page contiguous window covering end of page 0 + start of page 1.
            let win_multi = reader3b
                .single_cb_host_window(5, 0, 1020, 1030)
                .expect("contiguous multi-page CB host window");
            assert_eq!(win_multi.read_word(1020), (5 << 20) | 0x03FC);
            assert_eq!(win_multi.read_word(1024), (6 << 20));
            assert_eq!(win_multi.read_word(1030), (6 << 20) | 6);

            // Alternating reads across page 0 and page 1 populate both ways in
            // 2-way `persistent_pages`, so reading word 5 on page 0 hits without
            // overwriting `persistent_pages[p_idx]`.
            assert_eq!(reader3b.read_word(5, 0, 3), (5 << 20) | 3);
            assert_eq!(reader3b.read_word(5, 0, 1027), (6 << 20) | 3);
            let p_idx = (4 * TOTAL_GP_UNIFORM_BUFFERS) * PERSISTENT_CBUF_PAGE_WAYS;
            let snap_before = reader3b.persistent_pages.unwrap()[p_idx].get().cbuf_min_off;
            assert_eq!(reader3b.read_word(5, 0, 5), (5 << 20) | 5);
            assert_eq!(
                reader3b.persistent_pages.unwrap()[p_idx].get().cbuf_min_off,
                snap_before
            );
        }
        // Non-contiguous backing pages (guest page 2 -> backing 9, guest page 3 -> backing 3):
        // multi-page `single_cb_host_window` must return `None` safely.
        bm.set_graphics_uniform_buffer(&mut bc, &mm, 4, 0, 0x50_0000, 0x2000);
        {
            let reader_nc =
                GraphicsCbufReader::new(&bm, &mm, None, 0, &[], [u32::MAX; SHADER_STAGES])
                    .with_cached_backing(base3, size3)
                    .with_persistent_page_cache(&mut updater.cbuf_page_cache);
            assert!(
                reader_nc.single_cb_host_window(5, 0, 1020, 1030).is_none(),
                "non-contiguous backing pages must not return a multi-page DRAM window"
            );
            assert_eq!(reader_nc.read_word(5, 0, 1020), (10 << 20) | 0x03FC);
            assert_eq!(reader_nc.read_word(5, 0, 1030), (4 << 20) | 6);
        }

        // Draw 4: `cpu_remap_generation() == 0` returns `None` and clears cached
        // fields so `GraphicsCbufReader` falls back to per-commit lazy query.
        mem.report_remap_gen.store(false, Ordering::Release);
        assert_eq!(updater.cached_cbuf_backing(&mm, &pm), None);
        assert_eq!(updater.cbuf_backing_cpu_remap_gen, 0);
        assert_eq!(updater.cbuf_backing_base, 0);
        assert_eq!(updater.cbuf_page_cache.cached_remap_gen, 0);
    }

    #[test]
    fn ssbo_source_isolates_root_table_words_and_per_buffer_cb_force_dirty() {
        // 1) Root-table-only SSBO shader ignores unrelated root-table words (even in
        //    the same 16-byte chunk), `sequence_number`, and `global_force_dirty_gen`.
        let mut fx = make_fx();
        fx.mm.map(0x10000, 0x10000, 0x10000, PteKind::Pitch);
        fx.mm.map(0x20000, 0x20000, 0x10000, PteKind::Pitch);
        fx.bc
            .create_buffer(0x20000, 0x1000, crate::memory::BufferStage::Compute);
        let unrelated = fx
            .bc
            .find_buffer_arc(0x20000, 0x1000)
            .expect("unrelated buf");
        fx.sbu.set_root_table_selector(0);
        fx.sbu.load_root_table_words(&[0x10000, 0, 0xAAAA, 0]);
        install_program_with_ssbo(&mut fx, crate::constants::AMPERE_ROOT_TABLE_SLOT as u8, 0);

        assert_eq!(update_ssbo(&mut fx), 0x10000);
        let src_rt0 = fx.updater.storage_buffers_source.expect("rt source");
        assert_eq!(src_rt0.write_seq, 0);
        assert_eq!(src_rt0.force_dirty_gen, 0);

        // Write sibling word 2 (same 16B chunk as words 0..2), advance sequence_number,
        // and force_dirty an unrelated buffer: root-table-only source must match identically.
        fx.sbu.set_root_table_selector(8 << 8);
        fx.sbu.load_root_table_word(0xBBBB);
        fx.ctx.advance_sequence();
        unrelated.force_dirty(0x20000, 0x100);
        // Updating word 0..2 was not touched; `update_ssbo` keeps the exact same source.
        let src_before = fx.updater.storage_buffers_source;
        assert_eq!(update_ssbo(&mut fx), 0x10000);
        assert_eq!(fx.updater.storage_buffers_source, src_before);

        // Updating root-table word 0 (part of SSBO descriptor) refreshes immediately.
        fx.sbu.set_root_table_selector(0);
        fx.sbu.load_root_table_words(&[0x12000, 0]);
        assert_eq!(update_ssbo(&mut fx), 0x12000);

        // 2) CB-backed SSBO shader tracks its CB backing buffer's exact `force_dirty_gen`
        //    so unrelated buffer `force_dirty()` does not invalidate `storage_buffers_source`.
        const CB_PA: u64 = 0x4000;
        const OTHER_PA: u64 = 0x8000;
        const CB_SLOT: u8 = 2;
        let mut fx_cb = make_fx();
        fx_cb.mm.map(CB_PA, 0x1000, 0x1000, PteKind::Pitch);
        fx_cb.mm.map(OTHER_PA, 0x5000, 0x1000, PteKind::Pitch);
        fx_cb.mm.map(0x10000, 0x10000, 0x10000, PteKind::Pitch);
        fx_cb.bm.set_graphics_uniform_buffer(
            &mut fx_cb.bc,
            &fx_cb.mm,
            0,
            usize::from(CB_SLOT),
            0x1000,
            0x100,
        );
        fx_cb
            .bc
            .create_buffer(OTHER_PA, 0x1000, crate::memory::BufferStage::Vertex);
        let other_buf = fx_cb
            .bc
            .find_buffer_arc(OTHER_PA, 0x1000)
            .expect("other buffer");
        install_program_with_ssbo(&mut fx_cb, CB_SLOT, 8);

        let write_desc = |fx: &Fx, gpu_va: u32| {
            let mut bytes = [0u8; 16];
            bytes[..4].copy_from_slice(&gpu_va.to_le_bytes());
            bytes[8..12].copy_from_slice(&0x100u32.to_le_bytes());
            fx.phys.write_untracked(CB_PA + 0x20, &bytes);
        };
        write_desc(&fx_cb, 0x10000);
        // Draw 1: eagerly arms `ssbo_cb_track_bufs` (lock-free via
        // `cached_graphics_ubo_buffer`) and enables `guest_cpu_write_gen` Tier-1.
        assert_eq!(update_ssbo(&mut fx_cb), 0x10000);
        assert!(
            fx_cb.updater.ssbo_cb_track_valid,
            "initial miss must eagerly arm ssbo_cb_track_bufs"
        );
        let src1 = fx_cb.updater.storage_buffers_source.expect("cb source");
        assert!(src1.force_dirty_exact);
        assert!(src1.uses_cpu_write_gen);
        let cb_buf = fx_cb
            .bc
            .find_buffer_arc(CB_PA, 0x100)
            .expect("CB buffer created by UBO slot");

        // Draw 2: mutating CB memory untracked + unrelated `force_dirty` +
        // GPU-internal `advance_sequence()` stays on Tier-1 and skips re-reading!
        write_desc(&fx_cb, 0x11000);
        other_buf.force_dirty(OTHER_PA, 0x100);
        fx_cb.ctx.advance_sequence();
        assert_eq!(update_ssbo(&mut fx_cb), 0x10000);

        // Draw 3: calling `force_dirty` on the tracked CB buffer itself invalidates
        // immediately via per-buffer `force_dirty_gen` and marks it engine-written
        // (`!uses_cpu_write_gen`), so subsequent `advance_sequence()` alone re-reads.
        cb_buf.force_dirty(CB_PA, 0x100);
        assert_eq!(update_ssbo(&mut fx_cb), 0x11000);
        assert!(
            !fx_cb
                .updater
                .storage_buffers_source
                .expect("cb source")
                .uses_cpu_write_gen
        );
        write_desc(&fx_cb, 0x12000);
        fx_cb.ctx.advance_sequence();
        assert_eq!(update_ssbo(&mut fx_cb), 0x12000);

        // Draw 4: on a fresh CPU-only CB buffer, marking it GPU-written via
        // `signal_modified` immediately disables `uses_cpu_write_gen` and re-reads.
        let mut fx_sig = make_fx();
        fx_sig.mm.map(CB_PA, 0x1000, 0x1000, PteKind::Pitch);
        fx_sig.mm.map(0x10000, 0x10000, 0x10000, PteKind::Pitch);
        fx_sig.bm.set_graphics_uniform_buffer(
            &mut fx_sig.bc,
            &fx_sig.mm,
            0,
            usize::from(CB_SLOT),
            0x1000,
            0x100,
        );
        install_program_with_ssbo(&mut fx_sig, CB_SLOT, 8);
        write_desc(&fx_sig, 0x10000);
        assert_eq!(update_ssbo(&mut fx_sig), 0x10000);
        assert!(
            fx_sig
                .updater
                .storage_buffers_source
                .expect("sig cb source")
                .uses_cpu_write_gen
        );
        let sig_buf = fx_sig
            .bc
            .find_buffer_arc(CB_PA, 0x100)
            .expect("CB buffer created by UBO slot");
        sig_buf.signal_modified(CB_PA, 0x100, crate::memory::BufferStage::Compute);
        write_desc(&fx_sig, 0x12000);
        assert_eq!(update_ssbo(&mut fx_sig), 0x12000);
        assert!(
            !fx_sig
                .updater
                .storage_buffers_source
                .expect("sig cb source")
                .uses_cpu_write_gen
        );
        write_desc(&fx_sig, 0x13000);
        fx_sig.ctx.advance_sequence();
        assert_eq!(update_ssbo(&mut fx_sig), 0x13000);

        // Cached `ssbo_rt_stamp` stays warm across identical `(shader, rt_gen)` calls.
        assert_eq!(
            fx.updater.cached_ssbo_rt_gen,
            fx.sbu.root_table_generation()
        );
    }

    #[test]
    fn ib_l0_cache_covers_alternating_contiguous_and_multi_range_ibs() {
        use super::super::state_gal_structs::IndexBufferState as IndexBufferRegs;
        use ryujinx_memory::range::AddressRange as _;

        const IB_STATE: usize = offset_of!(ThreedClassState, index_buffer_state);
        const IB_ADDR_LO: usize = IB_STATE + offset_of!(IndexBufferRegs, address) + 4;
        const IB_END_LO: usize = IB_STATE + offset_of!(IndexBufferRegs, end_address) + 4;
        const IB_TYPE: usize = IB_STATE + offset_of!(IndexBufferRegs, index_type);

        let mut fx = make_fx();
        // Contiguous IB A at VA 0x1_0000 -> PA 0x4000 (4 KiB).
        fx.mm.map(0x4000, 0x1_0000, 0x1000, PteKind::Pitch);
        // Non-contiguous (multi-range) IB B at VA 0x2_0000 -> PA 0x8000 (4 KiB) + PA 0xC000 (4 KiB).
        fx.mm.map(0x8000, 0x2_0000, 0x1000, PteKind::Pitch);
        fx.mm.map(0xC000, 0x2_1000, 0x1000, PteKind::Pitch);
        fx.bc
            .create_buffer(0x4000, 0x1000, crate::memory::BufferStage::IndexBuffer);
        fx.bc
            .create_buffer(0x8000, 0x1000, crate::memory::BufferStage::IndexBuffer);
        fx.bc
            .create_buffer(0xC000, 0x1000, crate::memory::BufferStage::IndexBuffer);

        let bind_ib = |fx: &mut Fx, va: u32, end: u32, count: i32| {
            wr(&mut fx.state, IB_ADDR_LO, va);
            wr(&mut fx.state, IB_END_LO, end);
            wr(&mut fx.state, IB_TYPE, 1); // UShort
            fx.draw.first_index = 0;
            fx.draw.index_count = count;
            run_group(fx, INDEX_BUFFER_STATE_INDEX);
        };

        // Cold bind IB A (contiguous) and IB B (multi-range spanning 2 discontiguous pages).
        bind_ib(&mut fx, 0x1_0000, 0x1_0FFF, 128);
        assert_eq!(
            fx.bm.index_buffer_range().get_sub_range(0).address(),
            0x4000
        );
        bind_ib(&mut fx, 0x2_0000, 0x2_1FFF, 0xC00); // 0x1800 bytes across 2 pages
        assert_eq!(fx.bm.index_buffer_range().count(), 2);

        // Both entries must now reside in `ib_l0_cache`!
        let set_a = ib_l0_set(0x1_0000);
        let set_b = ib_l0_set(0x2_0000);
        assert_ne!(set_a, set_b);
        assert!(fx.updater.ib_l0_cache[set_a][0].is_some());
        assert!(fx.updater.ib_l0_cache[set_b][0].is_some());

        // Alternating back A -> B hits `ib_l0_cache` in O(1) and restores exact ranges.
        bind_ib(&mut fx, 0x1_0000, 0x1_0FFF, 128);
        assert_eq!(
            fx.bm.index_buffer_range().get_sub_range(0).address(),
            0x4000
        );
        bind_ib(&mut fx, 0x2_0000, 0x2_1FFF, 0xC00);
        assert_eq!(fx.bm.index_buffer_range().count(), 2);
        assert_eq!(
            fx.bm.index_buffer_range().get_sub_range(0).address(),
            0x8000
        );
        assert_eq!(
            fx.bm.index_buffer_range().get_sub_range(1).address(),
            0xC000
        );

        // Overriding index buffer externally bumps `ib_override_gen` (forcing
        // `index_buffer_source` to miss and `apply_ib_l0_binding` to re-dirty
        // the host IB) WITHOUT wiping valid entries in `ib_l0_cache`.
        use ryujinx_graphics_gal::BackendRenderer as _;
        fx.bm.set_index_buffer_range(
            fx.ctx.renderer().pipeline(),
            ryujinx_graphics_gal::BufferRange::EMPTY,
            ryujinx_graphics_gal::IndexType::UShort,
        );
        bind_ib(&mut fx, 0x1_0000, 0x1_0FFF, 128);
        assert_eq!(
            fx.bm.index_buffer_range().get_sub_range(0).address(),
            0x4000
        );
        assert!(
            fx.updater.ib_l0_cache[set_a][0].is_some()
                && fx.updater.ib_l0_cache[set_b][0].is_some(),
            "inline index override must not wipe valid guest entries in ib_l0_cache"
        );
        assert_eq!(
            fx.updater
                .index_buffer_source
                .as_ref()
                .expect("ib source")
                .ib_override_gen,
            fx.bm.index_buffer_override_gen()
        );
    }

    #[test]
    fn clean_vb_pool_expands_to_full_vb_size_and_sets_vb_cover_all() {
        const VB0: usize = offset_of!(ThreedClassState, vertex_buffer_state);
        const CTRL0: usize = VB0 + offset_of!(VertexBufferState, control);
        const ADDR0_LOW: usize = VB0 + offset_of!(VertexBufferState, address) + 4;
        const END0_LOW: usize = offset_of!(ThreedClassState, vertex_buffer_end_address) + 4;

        let mut fx = make_fx();
        // Map a 64 KiB contiguous vertex pool and mark its backing Buffer whole-clean.
        fx.mm.map(0x1_0000, 0x20_0000, 0x1_0000, PteKind::Pitch);
        fx.bc
            .create_buffer(0x1_0000, 0x1_0000, crate::memory::BufferStage::VertexBuffer);
        let buf = fx
            .bc
            .find_buffer_arc(0x1_0000, 0x1_0000)
            .expect("vb pool buffer");
        buf.synchronize_memory(0x1_0000, 0x1_0000);
        let seq = fx.bc.sequence_number();
        assert!(buf.try_mark_whole_clean_for_seq(seq, 0x1_0000));

        // Seed `vb_contiguous_cache` covering `[0x20_0000, 0x21_0000)` via a first
        // bind (simulating a warm geometry pool), then switch slot 0 to a small
        // non-indexed draw (`draw_vertex_count = 4`, `size = 64 < vb_size = 0x8000`).
        wr(&mut fx.state, CTRL0, 16 | (1 << 12));
        wr(&mut fx.state, ADDR0_LOW, 0x20_0000);
        wr(&mut fx.state, END0_LOW, 0x20_7FFF); // vb_size = 32 KiB
        fx.draw.draw_indexed = false;
        fx.draw.draw_vertex_count = 4;
        run_group(&mut fx, VERTEX_BUFFER_STATE_INDEX);
        // Cold draw seeded the full 64 KiB contiguous pool via `insert_with_lookahead`.
        // On the next growing draw (`draw_vertex_count = 8`), `probe_vb_clean_full_span`
        // sees the clean pool already covers `vb_size` (`0x8000`) and binds `0x8000`
        // once (`VbCover::ALL`).
        fx.draw.draw_vertex_count = 8;
        run_group(&mut fx, VERTEX_BUFFER_STATE_INDEX);
        {
            use ryujinx_memory::range::AddressRange as _;
            assert_eq!(
                fx.bm.vertex_buffer_range(0).get_sub_range(0).size(),
                0x8000,
                "clean contiguous VB pool must expand to full vb_size once"
            );
        }
        assert_eq!(fx.updater.vb_cover, Some(VbCover::ALL));
        assert_ne!(fx.updater.vb_all_cover_mask & 1, 0);

        // Subsequent growing vertex counts skip VB work completely (`VbCover::ALL`).
        let size_calcs_before = fx.updater.vb_size_computations;
        fx.draw.draw_vertex_count = 64;
        run_group(&mut fx, VERTEX_BUFFER_STATE_INDEX);
        assert_eq!(fx.updater.vb_size_computations, size_calcs_before);
    }

    #[test]
    fn ssbo_inline_descriptor_compare_skips_rebind_on_unchanged_cpu_gen_bump() {
        const CB_PA: u64 = 0x4000;
        const CB_SLOT: u8 = 0; // slot 0 tests both 8-byte VA and explicit size decoding

        let write_desc = |fx: &Fx, gpu_va: u32, explicit_size: u32| {
            let mut bytes = [0u8; 16];
            bytes[..4].copy_from_slice(&gpu_va.to_le_bytes());
            bytes[8..12].copy_from_slice(&explicit_size.to_le_bytes());
            fx.phys.write_untracked(CB_PA + 0x20, &bytes);
        };

        let mut fx = make_fx();
        fx.mm.map(CB_PA, 0x1000, 0x1000, PteKind::Pitch);
        fx.mm.map(0x10000, 0x10000, 0x10000, PteKind::Pitch);
        fx.bm.set_graphics_uniform_buffer(
            &mut fx.bc,
            &fx.mm,
            0,
            usize::from(CB_SLOT),
            0x1000,
            0x100,
        );
        install_program_with_ssbo(&mut fx, CB_SLOT, 8);

        write_desc(&fx, 0x10000, 0x200);
        assert_eq!(update_ssbo(&mut fx), 0x10000);
        assert_eq!(fx.updater.last_gp_sb_snaps[0].descs[0], (0x10000, 0x200));

        // Poison `gp_sb_scratch.cur_descs[0]` and bump `guest_cpu_write_gen`
        // without changing the CB descriptor: inline compare matches
        // `last_gp_sb_snaps[0].descs[0]` directly without overwriting `cur_descs[0]`.
        fx.updater.gp_sb_scratch.cur_descs[0] = (0xDEAD_BEEF, 0xBAD);
        fx.ctx.bump_guest_cpu_write_gen();
        assert_eq!(update_ssbo(&mut fx), 0x10000);
        assert_eq!(
            fx.updater.gp_sb_scratch.cur_descs[0],
            (0xDEAD_BEEF, 0xBAD),
            "unchanged inline descriptor compare must return without writing scratch.cur_descs"
        );

        // Changing the descriptor mismatches inline compare, writes `cur_descs[0]`,
        // and updates the bound storage buffer address immediately.
        write_desc(&fx, 0x12000, 0x400);
        fx.ctx.bump_guest_cpu_write_gen();
        assert_eq!(update_ssbo(&mut fx), 0x12000);
        assert_eq!(fx.updater.gp_sb_scratch.cur_descs[0], (0x12000, 0x400));
        assert_eq!(fx.updater.last_gp_sb_snaps[0].descs[0], (0x12000, 0x400));
    }

    #[test]
    fn ib_first_register_omitted_from_g23_and_ib_l0_cache_per_entry_cache_gen() {
        const IB: usize = offset_of!(ThreedClassState, index_buffer_state);
        const IB_ADDR_LO: usize = IB + offset_of!(IndexBufferRegs, address) + 4;
        const IB_END_LO: usize = IB + offset_of!(IndexBufferRegs, end_address) + 4;
        const IB_TYPE: usize = IB + offset_of!(IndexBufferRegs, index_type);
        const IB_FIRST: usize = IB + offset_of!(IndexBufferRegs, first);

        let mut fx = make_fx();
        // Contiguous IB A at VA `0x1_0000` -> PA `0x4000`, and multi-range IB B
        // at VA `0x2_0000` -> discontiguous PA `0x8000` + `0xC000`.
        fx.mm.map(0x4000, 0x1_0000, 0x2000, PteKind::Pitch);
        fx.mm.map(0x8000, 0x2_0000, 0x1000, PteKind::Pitch);
        fx.mm.map(0xC000, 0x2_1000, 0x1000, PteKind::Pitch);
        fx.bc
            .create_buffer(0x4000, 0x2000, crate::memory::BufferStage::IndexBuffer);
        fx.bc
            .create_buffer(0x8000, 0x1000, crate::memory::BufferStage::IndexBuffer);
        fx.bc
            .create_buffer(0xC000, 0x1000, crate::memory::BufferStage::IndexBuffer);

        // 1) Writing `index_buffer_state.first` (`0x17dc`) must NOT dirty group 23,
        //    while `address` / `end_address` / `index_type` still dirty group 23.
        fx.updater.update_tracker.update(u64::MAX, |_| {});
        write_register(&mut fx, IB_FIRST, 16);
        assert!(
            !fx.updater.is_group_dirty(INDEX_BUFFER_STATE_INDEX),
            "index_buffer_state.first must not dirty group 23"
        );
        write_register(&mut fx, IB_ADDR_LO, 0x1_0000);
        assert!(fx.updater.is_group_dirty(INDEX_BUFFER_STATE_INDEX));
        fx.updater.update_tracker.update(u64::MAX, |_| {});
        write_register(&mut fx, IB_END_LO, 0x1_1FFF);
        assert!(fx.updater.is_group_dirty(INDEX_BUFFER_STATE_INDEX));
        fx.updater.update_tracker.update(u64::MAX, |_| {});
        write_register(&mut fx, IB_TYPE, 1); // UShort
        assert!(fx.updater.is_group_dirty(INDEX_BUFFER_STATE_INDEX));

        // Bind IB A (`0x1_0000`) and multi-range IB B (`0x2_0000`, 0x1800 bytes
        // spanning 2 discontiguous pages) into `ib_l0_cache`.
        fx.draw.first_index = 0;
        fx.draw.index_count = 64;
        run_group(&mut fx, INDEX_BUFFER_STATE_INDEX);
        wr(&mut fx.state, IB_ADDR_LO, 0x2_0000);
        wr(&mut fx.state, IB_END_LO, 0x2_1FFF);
        fx.draw.index_count = 0xC00;
        run_group(&mut fx, INDEX_BUFFER_STATE_INDEX);

        let set_a = ib_l0_set(0x1_0000);
        let set_b = ib_l0_set(0x2_0000);
        assert_ne!(set_a, set_b);
        assert!(fx.updater.ib_l0_cache[set_a][0].is_some());
        assert!(fx.updater.ib_l0_cache[set_b][0].is_some());
        assert!(!fx.updater.ib_l0_cache_empty);

        // 2) Unrelated `buf_cache_gen` bump must NOT wipe all 64 entries of
        //    `ib_l0_cache`: revisiting multi-range IB B misses the contiguous
        //    pool inline fast path and revalidates its `cache_gen` in place in
        //    `ib_l0_cache` while IB A remains cached in `ib_l0_cache[set_a][0]`.
        fx.bc
            .create_buffer(0x3_0000, 0x2000, crate::memory::BufferStage::Compute);
        let old_cg = fx.bc.removal_generation();
        fx.bc
            .create_buffer(0x3_1000, 0x3000, crate::memory::BufferStage::Compute);
        let new_cg = fx.bc.removal_generation();
        assert_ne!(new_cg, old_cg);

        run_group(&mut fx, INDEX_BUFFER_STATE_INDEX);
        assert_eq!(
            fx.updater.ib_l0_cache[set_b][0]
                .as_ref()
                .expect("ib B retained")
                .cache_gen,
            new_cg
        );
        assert!(
            fx.updater.ib_l0_cache[set_a][0].is_some(),
            "unrelated buf_cache_gen bump must not wipe untouched ib_l0_cache entries"
        );
    }

    #[test]
    fn vb_per_slot_buf_gen_and_stage1_full_bound_shortcut() {
        const VB0: usize = offset_of!(ThreedClassState, vertex_buffer_state);
        const CTRL0: usize = VB0 + offset_of!(VertexBufferState, control);
        const ADDR0_LOW: usize = VB0 + offset_of!(VertexBufferState, address) + 4;
        const END0_LOW: usize = offset_of!(ThreedClassState, vertex_buffer_end_address) + 4;

        let mut fx = make_fx();
        fx.mm.map(0x1_0000, 0x20_0000, 0x4000, PteKind::Pitch);
        fx.bc
            .create_buffer(0x1_0000, 0x4000, crate::memory::BufferStage::VertexBuffer);
        wr(&mut fx.state, CTRL0, 16 | (1 << 12));
        wr(&mut fx.state, ADDR0_LOW, 0x20_0000);
        wr(&mut fx.state, END0_LOW, 0x20_03FF); // vb_size = 0x400
        fx.draw.draw_indexed = false;
        fx.draw.draw_vertex_count = 64; // 64 * 16 = 0x400 == vb_size (full-bound!)

        run_group(&mut fx, VERTEX_BUFFER_STATE_INDEX);
        assert_eq!(fx.updater.vb_slot_buf_gen[0], fx.bc.removal_generation());
        assert!(matches!(
            fx.updater.vb_slot_cache[1],
            Some(CachedVbSlot::Disabled)
        ));

        // 1) Stage-1 full-bound shortcut: changing `draw_vertex_count` when
        //    `bound_size == vb_size` must hit Stage 1 without recomputing size
        //    even when `vb_slot_registers[0]` is cleared (bypassing `known_registers`).
        let size_calcs_before = fx.updater.vb_size_computations;
        let raw_hits_before = fx.updater.vb_raw_fast_hits;
        fx.updater.vb_slot_registers[0] = None;
        fx.draw.draw_vertex_count = 16;
        run_group(&mut fx, VERTEX_BUFFER_STATE_INDEX);
        assert_eq!(fx.updater.vb_size_computations, size_calcs_before);
        assert_eq!(fx.updater.vb_raw_fast_hits, raw_hits_before + 1);

        // 2) Unrelated `buf_cache_gen` bump must NOT wipe disabled slots in
        //    `vb_slot_cache`, must skip recomputing size on slot 0, and must
        //    update `vb_slot_buf_gen[0]` lazily.
        fx.bc
            .create_buffer(0x3_0000, 0x2000, crate::memory::BufferStage::Compute);
        let old_cg = fx.bc.removal_generation();
        fx.bc
            .create_buffer(0x3_1000, 0x3000, crate::memory::BufferStage::Compute);
        let new_cg = fx.bc.removal_generation();
        assert_ne!(new_cg, old_cg);

        let size_calcs_pre_cg = fx.updater.vb_size_computations;
        run_group(&mut fx, VERTEX_BUFFER_STATE_INDEX);
        assert_eq!(fx.updater.vb_slot_buf_gen[0], new_cg);
        assert_eq!(
            fx.updater.vb_size_computations, size_calcs_pre_cg,
            "stale buf_cache_gen with unchanged registers must reuse bound_size"
        );
        assert!(
            matches!(fx.updater.vb_slot_cache[1], Some(CachedVbSlot::Disabled)),
            "unrelated buf_cache_gen bump must not wipe disabled slots in vb_slot_cache"
        );
    }

    #[test]
    fn persistent_cbuf_page_cache_two_way_and_cached_multi_page_window() {
        use crate::image::texture_bindings_manager::CbufWordReader as _;
        use crate::memory::PhysicalMemory;
        use crate::memory::physical_memory::CpuMemoryBackend;
        use parking_lot::RwLock;
        use ryujinx_memory::range::HostMemoryRange;
        use ryujinx_memory::tracking::{
            MemoryTracking, MultiRegionHandle, RegionFlags, RegionHandle, SmartMultiRegionHandle,
            TrackableMemory,
        };
        use ryujinx_memory::writable_region::WritableRegion;
        use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

        struct NoopTrack;
        impl TrackableMemory for NoopTrack {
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

        struct TwoWayBackingMem {
            backing: Box<[u8]>,
            page_map: RwLock<Vec<u64>>,
            cpu_remap_gen: AtomicU64,
            translate_calls: AtomicUsize,
            tracking: MemoryTracking,
        }

        impl TwoWayBackingMem {
            fn new(pages: usize) -> Self {
                let mut backing = vec![0u8; pages * 4096].into_boxed_slice();
                for p in 0..pages {
                    for w in 0..1024usize {
                        let val = (((p as u32) + 1) << 20) | (w as u32);
                        let off = p * 4096 + w * 4;
                        backing[off..off + 4].copy_from_slice(&val.to_le_bytes());
                    }
                }
                let tracking = MemoryTracking::new(Box::new(NoopTrack), 4096, false);
                tracking.map(0, (pages as u64) * 4096);
                Self {
                    backing,
                    page_map: RwLock::new((0..pages as u64).collect()),
                    cpu_remap_gen: AtomicU64::new(1),
                    translate_calls: AtomicUsize::new(0),
                    tracking,
                }
            }
        }

        struct SharedTwoWayMem(Arc<TwoWayBackingMem>);
        impl CpuMemoryBackend for SharedTwoWayMem {
            fn read(&self, va: u64, data: &mut [u8]) {
                let map = self.0.page_map.read();
                let mut off = 0usize;
                while off < data.len() {
                    let cur = va + (off as u64);
                    let gp = (cur / 4096) as usize;
                    let po = (cur % 4096) as usize;
                    let chunk = (4096 - po).min(data.len() - off);
                    if let Some(&bp) = map.get(gp) {
                        let src = (bp as usize) * 4096 + po;
                        data[off..off + chunk].copy_from_slice(&self.0.backing[src..src + chunk]);
                    } else {
                        data[off..off + chunk].fill(0);
                    }
                    off += chunk;
                }
            }
            fn write(&self, _va: u64, _data: &[u8]) {}
            fn write_untracked(&self, _va: u64, _data: &[u8]) {}
            fn get_span(&self, va: u64, size: usize, _tracked: bool) -> Vec<u8> {
                let mut out = vec![0u8; size];
                self.read(va, &mut out);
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
                _va: u64,
                _size: u64,
                _write: bool,
                _precise: bool,
                _exempt_id: Option<i32>,
            ) {
            }
            fn get_writable_region(&self, va: u64, size: usize, _tracked: bool) -> WritableRegion {
                WritableRegion::unmanaged(self.get_span(va, size, false))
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
                Some((self.0.backing.as_ptr() as usize, self.0.backing.len()))
            }
            fn translate_to_backing_pa(&self, va: u64) -> Option<u64> {
                self.0.translate_calls.fetch_add(1, Ordering::Relaxed);
                let gp = (va / 4096) as usize;
                let bp = *self.0.page_map.read().get(gp)?;
                Some(bp * 4096 + (va % 4096))
            }
            fn cpu_remap_generation(&self) -> u64 {
                self.0.cpu_remap_gen.load(Ordering::Acquire)
            }
        }

        let mem = Arc::new(TwoWayBackingMem::new(8));
        let pm = Arc::new(PhysicalMemory::new(Box::new(SharedTwoWayMem(Arc::clone(
            &mem,
        )))));
        let (buf_renderer, dummy_phys, buf_ctx) = make_test_deps(0x10_000);
        let mut bc = BufferCache::new(buf_renderer, dummy_phys, buf_ctx);
        let mm = MemoryManager::new(Box::new(Arc::clone(&pm)));
        mm.map(0x2000, 0x50_0000, 0x2000, PteKind::Pitch);
        let mut bm = BufferManager::new();
        let mut updater: StateUpdater<MockRenderer> = StateUpdater::new();
        bm.set_graphics_uniform_buffer(&mut bc, &mm, 4, 0, 0x50_0000, 0x2000);
        let (base, size) = updater
            .cached_cbuf_backing(&mm, &pm)
            .expect("backing available");

        // Commit 1: resolve single-page 0 and contiguous 2-page window [1020..=1030].
        {
            let r1 = GraphicsCbufReader::new(&bm, &mm, None, 0, &[], [u32::MAX; SHADER_STAGES])
                .with_cached_backing(base, size)
                .with_persistent_page_cache(&mut updater.cbuf_page_cache);
            assert_eq!(r1.read_word(5, 0, 3), (3 << 20) | 3);
            let win = r1
                .single_cb_host_window(5, 0, 1020, 1030)
                .expect("multi-page window");
            assert_eq!(win.read_word(1020), (3 << 20) | 0x03fc);
            assert_eq!(win.read_word(1024), 4 << 20);
            assert_eq!(win.read_word(1030), (4 << 20) | 6);
        }
        let translates_after_cold = mem.translate_calls.load(Ordering::Relaxed);

        // Clear TLB explicitly to prove Commit 2 hits BOTH ways (single-page 0
        // and cached multi-page window) directly in 2-way `PersistentCbufPageCache`!
        updater.cbuf_page_cache.tlb.fill(CbufBackingTlbEntry::EMPTY);
        {
            let r2 = GraphicsCbufReader::new(&bm, &mm, None, 0, &[], [u32::MAX; SHADER_STAGES])
                .with_cached_backing(base, size)
                .with_persistent_page_cache(&mut updater.cbuf_page_cache);
            assert_eq!(r2.read_word(5, 0, 5), (3 << 20) | 5);
            let win2 = r2
                .single_cb_host_window(5, 0, 1020, 1030)
                .expect("cached multi-page window");
            assert_eq!(win2.read_word(1020), (3 << 20) | 0x03fc);
            assert_eq!(win2.read_word(1030), (4 << 20) | 6);
        }
        assert_eq!(
            mem.translate_calls.load(Ordering::Relaxed),
            translates_after_cold,
            "2-way persistent page cache must serve both page 0 and cached multi-page window with zero TLB/translate probes"
        );

        // Commit 3: dynamic ring-UBO advances (+256B, bumping `slot_gen` on every draw)
        // across the same contiguous 2-page VA span must hit `multi_page_spans` in O(1)
        // with ZERO extra `translate_to_backing_pa` calls even when `tlb` is empty!
        mm.map(0x2000, 0x50_0000, 0x4000, PteKind::Pitch);
        bm.set_graphics_uniform_buffer(&mut bc, &mm, 4, 0, 0x50_0000, 0x3000);
        {
            let r_span_cold =
                GraphicsCbufReader::new(&bm, &mm, None, 0, &[], [u32::MAX; SHADER_STAGES])
                    .with_cached_backing(base, size)
                    .with_persistent_page_cache(&mut updater.cbuf_page_cache);
            let win = r_span_cold
                .single_cb_host_window(5, 0, 0, 1100)
                .expect("3-page/2-page span >= 4 KiB");
            assert_eq!(win.read_word(0), 3 << 20);
            assert_eq!(win.read_word(1024), 4 << 20);
            assert_eq!(win.read_word(1100), (4 << 20) | 0x4c);
        }
        let translates_after_span = mem.translate_calls.load(Ordering::Relaxed);
        updater.cbuf_page_cache.tlb.fill(CbufBackingTlbEntry::EMPTY);

        // Advance dynamic ring base by +0x100 and +0x200 (new `slot_gen` each draw)
        // inside the same 2-page VA span `[0x2000, 0x4000)`.
        for step in 1u64..=2 {
            let delta_bytes = step * 0x100;
            let delta_words = (delta_bytes / 4) as i32;
            bm.set_graphics_uniform_buffer(&mut bc, &mm, 4, 0, 0x50_0000 + delta_bytes, 0x3000);
            let r_dyn = GraphicsCbufReader::new(&bm, &mm, None, 0, &[], [u32::MAX; SHADER_STAGES])
                .with_cached_backing(base, size)
                .with_persistent_page_cache(&mut updater.cbuf_page_cache);
            let win = r_dyn
                .single_cb_host_window(5, 0, 0, 1100)
                .expect("dynamic ring multi-page hit");
            assert_eq!(win.read_word(0), (3 << 20) | delta_words);
            assert_eq!(win.read_word(1024), (4 << 20) | delta_words);
        }
        assert_eq!(
            mem.translate_calls.load(Ordering::Relaxed),
            translates_after_span,
            "dynamic ring-UBO advances within cached multi-page VA span must hit multi_page_spans with zero translates"
        );

        // Even when `multi_page_spans` misses (e.g. collision), `p0`/`p1` (`cpu_va_page`)
        // plus `lookup_page_tlb` must verify consecutive backing pages with ZERO
        // `translate_to_backing_pa` calls!
        {
            let r_warm_p1 =
                GraphicsCbufReader::new(&bm, &mm, None, 0, &[], [u32::MAX; SHADER_STAGES])
                    .with_cached_backing(base, size)
                    .with_persistent_page_cache(&mut updater.cbuf_page_cache);
            assert_eq!(
                r_warm_p1.read_word(5, 0, 1200),
                (4 << 20) | (1200 - 1024 + 128)
            );
        }
        let translates_before_tlb_fast = mem.translate_calls.load(Ordering::Relaxed);
        updater
            .cbuf_page_cache
            .multi_page_spans
            .fill(MultiPageSpanEntry::EMPTY);
        bm.set_graphics_uniform_buffer(&mut bc, &mm, 4, 0, 0x50_0000 + 0x300, 0x3000);
        {
            let r_tlb_fast =
                GraphicsCbufReader::new(&bm, &mm, None, 0, &[], [u32::MAX; SHADER_STAGES])
                    .with_cached_backing(base, size)
                    .with_persistent_page_cache(&mut updater.cbuf_page_cache);
            let win = r_tlb_fast
                .single_cb_host_window(5, 0, 0, 1100)
                .expect("persistent_ways + TLB multi-page fast path");
            assert_eq!(win.read_word(0), (3 << 20) | (0x300 / 4));
            assert_eq!(win.read_word(1024), (4 << 20) | (0x300 / 4));
        }
        assert_eq!(
            mem.translate_calls.load(Ordering::Relaxed),
            translates_before_tlb_fast,
            "persistent cpu_va_page + TLB fast path must resolve consecutive pages with zero translates"
        );
        bm.set_graphics_uniform_buffer(&mut bc, &mm, 4, 0, 0x50_0000 + 0x200, 0x3000);

        // Remapping page 3 to a non-contiguous backing page bumps `cpu_remap_gen`
        // and MUST invalidate `multi_page_spans` cleanly.
        {
            let mut map = mem.page_map.write();
            map[3] = 7; // non-contiguous with page 2 -> backing 2!
        }
        mem.cpu_remap_gen.fetch_add(1, Ordering::Release);
        let (base_remap, size_remap) = updater
            .cached_cbuf_backing(&mm, &pm)
            .expect("backing after remap");
        {
            let r_remap =
                GraphicsCbufReader::new(&bm, &mm, None, 0, &[], [u32::MAX; SHADER_STAGES])
                    .with_cached_backing(base_remap, size_remap)
                    .with_persistent_page_cache(&mut updater.cbuf_page_cache);
            assert!(
                r_remap.single_cb_host_window(5, 0, 0, 1100).is_none(),
                "cpu_remap_gen bump must invalidate stale multi_page_spans and reject non-contiguous pages"
            );
            assert_eq!(r_remap.read_word(5, 0, 1024), (8 << 20) | 128);
        }
    }

    #[test]
    fn shader_rare_stage_group_isolates_vs_fs_from_rare_stages() {
        type ShaderStateRegs = super::super::state_structs::ShaderState;
        const S0: usize = offset_of!(ThreedClassState, shader_state);
        const STRIDE: usize = size_of::<ShaderStateRegs>();

        let mut fx = make_fx();
        fx.updater.update_tracker.update(u64::MAX, |_| {});
        fx.updater.rare_shader_regs_dirty = false;

        // VS (`shader_state[1]`) and FS (`shader_state[5]`) dirty group 26
        // WITHOUT dirtying `RARE_SHADER_GROUP`!
        write_register(&mut fx, S0 + STRIDE, 1);
        fx.updater.note_register_writes();
        assert!(fx.updater.is_group_dirty(SHADER_STATE_INDEX));
        assert!(!fx.updater.rare_shader_regs_dirty);

        fx.updater.update_tracker.update(u64::MAX, |_| {});
        write_register(&mut fx, S0 + 5 * STRIDE, 1);
        fx.updater.note_register_writes();
        assert!(fx.updater.is_group_dirty(SHADER_STATE_INDEX));
        assert!(!fx.updater.rare_shader_regs_dirty);

        // Rare stage (`shader_state[2]`) and `mesh_control` dirty `RARE_SHADER_GROUP`,
        // which `note_register_writes` folds into `rare_shader_regs_dirty` + group 26.
        fx.updater.update_tracker.update(u64::MAX, |_| {});
        write_register(&mut fx, S0 + 2 * STRIDE, 1);
        assert!(fx.updater.is_group_dirty(SHADER_STATE_INDEX));
        fx.updater.note_register_writes();
        assert!(fx.updater.rare_shader_regs_dirty);
        assert!(fx.updater.is_group_dirty(SHADER_STATE_INDEX));
    }

    #[test]
    fn draw_diag_avoids_draw0_amplification_and_caps_cold_outliers() {
        let fx = make_fx();
        // Draw #0 starts at sample index 31 so `(31 & 63) != 0` and one-time
        // Draw #0 cold initialization is never deterministically amplified 64x.
        assert_eq!(fx.updater.diag_draw_sample, 31);
        assert_ne!(fx.updater.diag_draw_sample & 63, 0);

        // Normal draws (<= 20 ms) scale 64x; cold outliers (> 20 ms) keep 1x.
        assert_eq!(
            draw_diag::scale_sampled_ns(draw_diag::CTEX, 100_000),
            6_400_000
        );
        assert_eq!(
            draw_diag::scale_sampled_ns(draw_diag::CTEX, 20_000_000),
            20_000_000 * 64
        );
        assert_eq!(
            draw_diag::scale_sampled_ns(draw_diag::CTEX, 25_000_000),
            25_000_000
        );
        assert_eq!(
            draw_diag::scale_sampled_ns(draw_diag::UPDATE_TOTAL, 2_000_000_000),
            2_000_000_000
        );
    }

    #[test]
    fn wave_21_72_ib_l0_256_sets_ring_cb_linear_spans_and_4way_rt_caches() {
        // 1) Geometry constants (Wave 21.78: IB_L0_CACHE_SETS == 256, heap-boxed).
        const { assert!(IB_L0_CACHE_SETS == 256) };
        const { assert!(RT_PASS_CACHE_SETS == 128) };
        const { assert!(RT_COLOR_CACHE_SETS == 512) };
        const { assert!(RT_DS_CACHE_SETS == 512) };
        const { assert!(RT_LOOKUP_WAYS == 4) };
        const { assert!(CBUF_BACKING_TLB_LEN == 256) };
        const { assert!(CBUF_MULTI_PAGE_SPAN_LEN == 256) };

        // 2) 4-way `rt_color_cache` holds 4 colliding keys in the same set
        //    without evicting each other and rotates hits to MRU way 0.
        let mut fx = make_fx();
        for chunk in 0..16u64 {
            fx.mm
                .map(0, 0x10_0000 + chunk * 0x10_0000, 0x10_0000, PteKind::Pitch);
        }
        let mut colliding_addrs = Vec::new();
        let target_set = 7usize;
        for i in 0u32..4096 {
            let addr = 0x10_0000 + i * 0x1000;
            let s = rt_addr_hash(
                u64::from(addr),
                0xD5 ^ rt_shape_bits(16, 16, 1, false),
                RT_COLOR_CACHE_SETS - 1,
            );
            if s == target_set {
                colliding_addrs.push(addr);
                if colliding_addrs.len() == RT_LOOKUP_WAYS {
                    break;
                }
            }
        }
        assert_eq!(colliding_addrs.len(), RT_LOOKUP_WAYS);
        for &addr in &colliding_addrs {
            update_color_targets(&mut fx, addr, 1);
        }
        let populated = fx.updater.rt_color_cache[target_set]
            .iter()
            .filter(|e| e.is_some())
            .count();
        assert_eq!(
            populated, RT_LOOKUP_WAYS,
            "4-way rt_color_cache must retain all 4 colliding RTs in the same set"
        );
        // Bind a fresh 2-target pass whose slot 0 is the oldest colliding RT
        // (`colliding_addrs[0]`, currently in way 3): `rt_passes` misses on
        // `count = 2` while slot 0 hits `rt_color_cache[target_set]` way 3 and
        // rotates it to MRU way 0 without evicting any of the 4 entries.
        update_color_targets(&mut fx, colliding_addrs[0], 2);
        assert_eq!(
            fx.updater.rt_color_cache[target_set][0]
                .as_ref()
                .map(|e| e.key.gpu_address),
            Some(u64::from(colliding_addrs[0])),
            "4-way rt_color_cache hit must promote matched way to MRU slot 0"
        );
        assert_eq!(
            fx.updater.rt_color_cache[target_set]
                .iter()
                .filter(|e| e.is_some())
                .count(),
            RT_LOOKUP_WAYS,
        );

        // 3) Dynamic ring-CB coalesced `linear_spans` resolves 256B-aligned
        //    page-boundary-crossing ring advances with ZERO `translate_to_backing_pa`
        //    calls even after clearing both `tlb` and `multi_page_spans`!
        let mut cache = PersistentCbufPageCache::new();
        cache.sync_remap(42, 1);
        let backing_buf = vec![0x5Au8; 4 * (CBUF_PAGE_SIZE as usize)];
        let base_ptr = backing_buf.as_ptr() as usize;
        let mm = MemoryManager::new(Box::new(Arc::new(crate::memory::PhysicalMemory::new(
            Box::new(crate::memory::buffer::tests_support::MockCpuMemory::new(
                0x10000,
            )),
        ))));
        let bm = BufferManager::new();
        {
            let reader = GraphicsCbufReader::new(&bm, &mm, None, 0, &[], [0; SHADER_STAGES])
                .with_cached_backing(base_ptr, backing_buf.len())
                .with_persistent_page_cache(&mut cache);
            // Record 3 adjacent contiguous 4 KiB pages one by one: they must
            // automatically coalesce into ONE single 12 KiB linear span at way 0!
            reader.record_linear_span(0x40_0000, CBUF_PAGE_SIZE, base_ptr);
            reader.record_linear_span(
                0x40_1000,
                CBUF_PAGE_SIZE,
                base_ptr + CBUF_PAGE_SIZE as usize,
            );
            reader.record_linear_span(
                0x40_2000,
                CBUF_PAGE_SIZE,
                base_ptr + 2 * (CBUF_PAGE_SIZE as usize),
            );
            // Look up a 256B-aligned span crossing page 0 -> page 1 -> page 2.
            let host = reader.lookup_linear_span(0x40_0F00, 0x40_2100);
            assert_eq!(host, base_ptr + 0x0F00);
        }
        assert_eq!(cache.linear_spans[0].va_start, 0x40_0000);
        assert_eq!(cache.linear_spans[0].va_end, 0x40_3000);
        assert_eq!(cache.linear_spans[1].host_base, 0);

        // Bumping `cpu_remap_gen` clears `linear_spans` completely.
        cache.sync_remap(42, 2);
        assert_eq!(cache.linear_spans[0].host_base, 0);
    }

    #[test]
    fn wave_21_73_ib_pool_first_no_l0_writeback_and_linear_span_merge_compaction() {
        use super::super::state_gal_structs::IndexBufferState as IndexBufferRegs;

        const { assert!(IB_L0_CACHE_SETS == 256) };

        // 1) Contiguous pool hit resolves ahead of `ib_l0_cache` and does NOT
        //    write back to `ib_l0_cache` (`ib_l0_cache_empty` stays `true` after
        //    `forget_translations()`).
        const IB_STATE: usize = offset_of!(ThreedClassState, index_buffer_state);
        const IB_ADDR_LO: usize = IB_STATE + offset_of!(IndexBufferRegs, address) + 4;
        const IB_END_LO: usize = IB_STATE + offset_of!(IndexBufferRegs, end_address) + 4;
        const IB_TYPE: usize = IB_STATE + offset_of!(IndexBufferRegs, index_type);

        let mut fx = make_fx();
        fx.mm.map(0x4000, 0x1_0000, 0x4000, PteKind::Pitch);
        fx.bc
            .create_buffer(0x4000, 0x4000, crate::memory::BufferStage::IndexBuffer);
        wr(&mut fx.state, IB_ADDR_LO, 0x1_0000);
        wr(&mut fx.state, IB_END_LO, 0x1_3FFF);
        wr(&mut fx.state, IB_TYPE, 1);
        fx.draw.first_index = 0;
        fx.draw.index_count = 64;
        // Cold bind seeds `BufferManager` pool/hash and populates `ib_l0_cache`.
        run_group(&mut fx, INDEX_BUFFER_STATE_INDEX);
        assert!(!fx.updater.ib_l0_cache_empty);

        // Only `forget_translations()` clears `ib_l0_cache`.
        fx.updater.set_all_dirty();
        assert!(!fx.updater.ib_l0_cache_empty);
        fx.updater.forget_translations();
        assert!(fx.updater.ib_l0_cache_empty);

        // Subsequent contiguous bind at a new offset in the same pool hits
        // `try_set_index_buffer_pool_inline` FIRST without writing back to `ib_l0_cache`.
        wr(&mut fx.state, IB_ADDR_LO, 0x1_0800);
        run_group(&mut fx, INDEX_BUFFER_STATE_INDEX);
        assert!(
            fx.updater.ib_l0_cache_empty,
            "contiguous pool inline hit must not populate ib_l0_cache"
        );
        assert!(fx.updater.ib_l0_cache[ib_l0_set(0x1_0800)][0].is_none());

        // 2) `LinearCbufSpan` merge compaction: bridging two spans removes the
        //    merged duplicate by shifting `spans[i + 1..]` left with ZERO
        //    `host_base == 0` holes so higher live spans are never orphaned.
        let mut cache = PersistentCbufPageCache::new();
        cache.sync_remap(99, 1);
        let backing_buf = vec![0x3Cu8; 8 * (CBUF_PAGE_SIZE as usize)];
        let base_ptr = backing_buf.as_ptr() as usize;
        let mm = MemoryManager::new(Box::new(Arc::new(crate::memory::PhysicalMemory::new(
            Box::new(crate::memory::buffer::tests_support::MockCpuMemory::new(
                0x20000,
            )),
        ))));
        let bm = BufferManager::new();
        {
            let reader = GraphicsCbufReader::new(&bm, &mm, None, 0, &[], [0; SHADER_STAGES])
                .with_cached_backing(base_ptr, backing_buf.len())
                .with_persistent_page_cache(&mut cache);
            // Insert 3 disjoint spans:
            //   High span D at VA `0x80_0000` (will sit at tail after A and C)
            //   Left half A at VA `0x40_0000`
            //   Right half C at VA `0x40_2000` (gap at `0x40_1000`)
            reader.record_linear_span(
                0x80_0000,
                CBUF_PAGE_SIZE,
                base_ptr + 6 * (CBUF_PAGE_SIZE as usize),
            );
            reader.record_linear_span(0x40_0000, CBUF_PAGE_SIZE, base_ptr);
            reader.record_linear_span(
                0x40_2000,
                CBUF_PAGE_SIZE,
                base_ptr + 2 * (CBUF_PAGE_SIZE as usize),
            );
            // Now record the bridging middle page `0x40_1000`: merges C (way 0)
            // and A (way 1) while D sits at way 2!
            reader.record_linear_span(
                0x40_1000,
                CBUF_PAGE_SIZE,
                base_ptr + (CBUF_PAGE_SIZE as usize),
            );
            // Merged span covers `0x40_0000..0x40_3000`.
            assert_eq!(reader.lookup_linear_span(0x40_0000, 0x40_3000), base_ptr);
            // Higher span D MUST still be reachable (no `host_base == 0` hole!).
            assert_eq!(
                reader.lookup_linear_span(0x80_0000, 0x80_1000),
                base_ptr + 6 * (CBUF_PAGE_SIZE as usize),
                "LinearCbufSpan merge must compact tail without leaving host_base == 0 holes"
            );
        }
        // Verify contiguous non-zero prefix invariant in `cache.linear_spans`.
        let mut saw_empty = false;
        for span in &cache.linear_spans {
            if span.host_base == 0 {
                saw_empty = true;
            } else {
                assert!(
                    !saw_empty,
                    "live LinearCbufSpan found behind a host_base == 0 hole"
                );
            }
        }
    }

    #[test]
    fn program_lookup_cache_replaces_the_least_recently_used_pool_state() {
        /// Returns the index of texture pool `pool`, whether it replaced another one, and
        /// the generation of the current state with it.
        fn look_up(
            cache: &mut ProgramLookupCache,
            fx: &Fx,
            pool: u64,
            has_stamps: bool,
        ) -> (u8, bool, u64) {
            let pool_state = GpuChannelPoolState::new(0x1000 * (pool + 1), 255, 0);
            let (index, is_replaced) = cache.pool_state_index(pool_state);
            // Like those of `base_spec_stamp`, these only depend on the index.
            let stamp = if has_stamps { u64::from(index) + 1 } else { 0 };
            let generation = cache.generation_for_base::<MockRenderer>(
                stamp,
                fx.ctx.capabilities(),
                fx.spec.graphics_state(),
                false,
                index,
            );
            (index, is_replaced, generation)
        }

        let mut fx = make_fx();
        set_guest_shader(&mut fx);
        fx.updater.force_dirty(SHADER_STATE_INDEX);
        let program = program_of_draw(&mut fx);
        for has_stamps in [false, true] {
            let mut cache = ProgramLookupCache::new();
            // 16 distinct pool states are assigned indices 0..16.
            for pool in 0..16 {
                let expected = (pool as u8, false, pool + 1);
                assert_eq!(look_up(&mut cache, &fx, pool, has_stamps), expected);
                cache.store_vs_fs_direct(0x40_0000, 0, pool + 1, &program, 0);
            }
            // They keep them. The sixth one is not used anymore.
            for pool in (0..16).rev().filter(|&pool| pool != 5) {
                let expected = (pool as u8, false, pool + 1);
                assert_eq!(look_up(&mut cache, &fx, pool, has_stamps), expected);
            }
            // Others replace the ones that were not used for the longest time.
            assert_eq!(look_up(&mut cache, &fx, 16, has_stamps), (5, true, 17));
            assert_eq!(look_up(&mut cache, &fx, 17, has_stamps), (15, true, 18));
            // Nothing else was forgotten.
            for pool in (0..15).filter(|&pool| pool != 5) {
                let expected = (pool as u8, false, pool + 1);
                assert_eq!(look_up(&mut cache, &fx, pool, has_stamps), expected);
                let found = cache.find_vs_fs_direct_with_ubo_spec::<MockRenderer>(
                    0x40_0000,
                    0,
                    pool + 1,
                    &fx.bm,
                );
                assert!(found.is_some_and(|(found, ..)| Arc::ptr_eq(found, &program)));
            }
            assert_eq!(look_up(&mut cache, &fx, 16, has_stamps), (5, false, 17));
            // The ones that were replaced start over.
            assert_eq!(look_up(&mut cache, &fx, 5, has_stamps), (15, true, 19));
        }
    }

    /// Going through more texture pools than are tracked used to forget all programs.
    #[test]
    fn programs_of_other_pools_are_kept_when_there_is_one_more_than_tracked() {
        const POOL_ADDRESS: usize =
            offset_of!(ThreedClassState, texture_pool_state) + offset_of!(PoolState, address) + 4;
        const SHADER_BASE: usize = offset_of!(ThreedClassState, shader_base_address) + 4;
        const OTHER_PA: u64 = 0x5_0000;

        /// Draws with texture pool `pool` and the shader that the last draw did not use,
        /// and returns the number of specialization states that were new.
        fn draw(fx: &mut Fx, pool: u32) -> u64 {
            let shader_base = fx.state.read(i32::try_from(SHADER_BASE).unwrap()) ^ 0x90_0000;
            write_register(fx, SHADER_BASE, shader_base as u32);
            write_register(fx, POOL_ADDRESS, 0x200_0000 + pool * 0x1000);
            let before = fx.updater.program_cache.next_generation;
            let _ = program_of_draw(fx);
            fx.updater.program_cache.next_generation - before
        }

        let mut fx = make_fx();
        set_guest_shader(&mut fx); // At 0x40_0000
        fx.phys.write_untracked(OTHER_PA, &other_guest_code());
        fx.mm.map(OTHER_PA, 0xD0_0000, 0x1000, PteKind::Pitch);
        fx.mm.map(0, 0x200_0000, 0x4_0000, PteKind::Pitch);
        for _ in 0..3 {
            draw(&mut fx, 0);
        }

        assert_eq!((1..16).map(|pool| draw(&mut fx, pool)).sum::<u64>(), 15);
        assert_eq!((0..16).map(|pool| draw(&mut fx, pool)).sum::<u64>(), 0);
        // The second one was not used for the longest time after this.
        assert_eq!(draw(&mut fx, 0), 0);
        assert_eq!(draw(&mut fx, 16), 1);
        for pool in (2..=16).chain([0]) {
            assert_eq!(draw(&mut fx, pool), 0, "pool {pool}");
        }
        assert_eq!(draw(&mut fx, 1), 1);
    }

    #[test]
    fn enclosing_multi_range_ib_source_advances_submesh_in_place_and_size_invariant() {
        use crate::engine::threed::IndexBufferState;
        const IB_STATE: usize = offset_of!(ThreedClassState, index_buffer_state);
        const IB_ADDR_LO: usize = IB_STATE + offset_of!(IndexBufferState, address) + 4;
        const IB_END_LO: usize = IB_STATE + offset_of!(IndexBufferState, end_address) + 4;
        const IB_TYPE: usize = IB_STATE + offset_of!(IndexBufferState, index_type);

        assert!(
            size_of::<StateUpdater<MockRenderer>>() <= 10240,
            "StateUpdater must stay <= 10240 bytes, got {}",
            size_of::<StateUpdater<MockRenderer>>()
        );
        assert!(shader_mru_set(0x1000, 0x2000, 1, 0) < SHADER_MRU_SETS);

        let mut fx = make_fx();
        // Map a 12 KiB non-contiguous multi-range IB arena across 3 discontiguous 4 KiB pages.
        fx.mm.map(0x4000, 0x2_0000, 0x1000, PteKind::Pitch);
        fx.mm.map(0x8000, 0x2_1000, 0x1000, PteKind::Pitch);
        fx.mm.map(0xC000, 0x2_2000, 0x1000, PteKind::Pitch);
        fx.bc
            .create_buffer(0x4000, 0x1000, crate::memory::BufferStage::IndexBuffer);
        fx.bc
            .create_buffer(0x8000, 0x1000, crate::memory::BufferStage::IndexBuffer);
        fx.bc
            .create_buffer(0xC000, 0x1000, crate::memory::BufferStage::IndexBuffer);

        // Bind sub-mesh 0 spanning pages 0..2 inside the 12 KiB arena.
        wr(&mut fx.state, IB_ADDR_LO, 0x2_0000);
        wr(&mut fx.state, IB_END_LO, 0x2_2FFF);
        wr(&mut fx.state, IB_TYPE, 1); // UShort
        fx.draw.first_index = 0;
        fx.draw.index_count = 0x1400; // 0x2800 bytes across 3 pages
        run_group(&mut fx, INDEX_BUFFER_STATE_INDEX);

        let src0 = fx
            .updater
            .index_buffer_source
            .expect("multi-range ib source");
        assert_eq!(src0.multi_va_base, 0x2_0000);
        assert!(src0.multi_slab_size >= 0x2800);

        // Commit populates `enclosing_mb` on the resident `ib_multi_pools` entry.
        fx.bm.commit_graphics_bindings(
            fx.ctx.renderer(),
            &mut fx.bc,
            fx.ctx.capabilities(),
            true,
            &mut fx.sbu,
        );

        // Advance `gpu_va` to sub-mesh 1 inside the same enclosing multi-range slab:
        // updates `IndexBufferSource` offset/size in O(1) via `try_update_ib_multi_slot_offset`.
        wr(&mut fx.state, IB_ADDR_LO, 0x2_0800);
        wr(&mut fx.state, IB_END_LO, 0x2_17FF);
        fx.draw.first_index = 0;
        fx.draw.index_count = 0x800; // 0x1000 bytes spanning page 0 -> page 1
        run_group(&mut fx, INDEX_BUFFER_STATE_INDEX);

        let src1 = fx
            .updater
            .index_buffer_source
            .expect("updated multi-range ib source");
        assert_eq!(src1.gpu_va, 0x2_0800);
        assert_eq!(src1.multi_va_base, src0.multi_va_base);
        assert_eq!(src1.multi_pool_idx, src0.multi_pool_idx);
        assert_eq!(src1.multi_slot_gen, src0.multi_slot_gen);
        assert_eq!(fx.bm.index_buffer_range().count(), 2);
        assert_eq!(
            fx.bm.index_buffer_range().get_sub_range(0).address(),
            0x4800
        );
        assert_eq!(
            fx.bm.index_buffer_range().get_sub_range(1).address(),
            0x8000
        );
    }

    #[test]
    fn va_dirty_mask_incremental_update_handles_partial_writes_and_mme_fallback() {
        const ATTRIB0: usize = offset_of!(ThreedClassState, vertex_attrib_state);
        const VERTEX_ATTRIB_INDEX: usize = 1;

        let mut fx = make_fx();
        fx.updater.vb_enable_mask = 0b11;

        // Write slot 0 and slot 1 with explicit `va_dirty_mask` tracking.
        wr(&mut fx.state, ATTRIB0, 0x3a40_0000);
        wr(&mut fx.state, ATTRIB0 + 4, 0x3a40_0001 | (8 << 7));
        fx.updater.mark_va_dirty_mask(0b11);
        run_group(&mut fx, VERTEX_ATTRIB_INDEX);
        assert_eq!(fx.updater.pipeline_state().vertex_attribs[0].offset, 0);
        assert_eq!(fx.updater.pipeline_state().vertex_attribs[1].offset, 8);
        assert!(!fx.updater.has_va_dirty());

        // Mutate ONLY slot 1 in state and mark bit 1: slot 0 stays untouched
        // (verified by sentinel) while slot 1 updates incrementally!
        fx.updater.pipeline.vertex_attribs[0].offset = 77;
        wr(&mut fx.state, ATTRIB0 + 4, 0x3a40_0001 | (16 << 7));
        fx.updater.mark_va_dirty_mask(1 << 1);
        run_group(&mut fx, VERTEX_ATTRIB_INDEX);
        assert_eq!(fx.updater.pipeline_state().vertex_attribs[0].offset, 77);
        assert_eq!(fx.updater.pipeline_state().vertex_attribs[1].offset, 16);

        // Untracked MME JIT write (`va_dirty_mask == 0`, group dirtied directly):
        // falls back to full scan and updates slot 0 cleanly.
        wr(&mut fx.state, ATTRIB0, 0x3a40_0000 | (12 << 7));
        assert!(!fx.updater.has_va_dirty());
        run_group(&mut fx, VERTEX_ATTRIB_INDEX);
        assert_eq!(fx.updater.pipeline_state().vertex_attribs[0].offset, 12);
    }

    #[test]
    fn wave_21_81b_vb_stage1b_clamps_effective_req_when_vb_size_exceeds_256m_and_2way_arena() {
        use ryujinx_memory::range::AddressRange as _;
        const VB0: usize = offset_of!(ThreedClassState, vertex_buffer_state);
        const CTRL0: usize = VB0 + offset_of!(VertexBufferState, control);
        const ADDR0_HI: usize = VB0 + offset_of!(VertexBufferState, address);
        const ADDR0_LO: usize = VB0 + offset_of!(VertexBufferState, address) + 4;
        const END0_HI: usize = offset_of!(ThreedClassState, vertex_buffer_end_address);
        const END0_LO: usize = offset_of!(ThreedClassState, vertex_buffer_end_address) + 4;

        let mut fx = make_fx();
        // Two disjoint 16 KiB contiguous VB arenas for slot 0 (tests 2-way arena MRU).
        fx.mm.map(0x1_0000, 0x20_0000, 0x4000, PteKind::Pitch);
        fx.mm.map(0x2_0000, 0x40_0000, 0x4000, PteKind::Pitch);
        fx.bc
            .create_buffer(0x1_0000, 0x4000, crate::memory::BufferStage::VertexBuffer);
        fx.bc
            .create_buffer(0x2_0000, 0x4000, crate::memory::BufferStage::VertexBuffer);

        // Program sentinel end_address = 0xFF_FFFF_FFFF (`vb_size > 256 MiB`).
        wr(&mut fx.state, CTRL0, 16 | (1 << 12)); // stride = 16, enabled
        wr(&mut fx.state, ADDR0_HI, 0);
        wr(&mut fx.state, ADDR0_LO, 0x20_0000);
        wr(&mut fx.state, END0_HI, 0xFF);
        wr(&mut fx.state, END0_LO, 0xFFFF_FFFF);
        fx.draw.draw_indexed = false;
        fx.draw.draw_first_vertex = 0;
        fx.draw.draw_vertex_count = 64; // effective_req = 64 * 16 = 0x400

        // 1) Initial bind populates arena A in `vb_slot_contig_arena[0][0]`.
        run_group(&mut fx, VERTEX_BUFFER_STATE_INDEX);
        assert_eq!(fx.updater.vb_slot_contig_arena[0][0].va_base, 0x20_0000);
        assert_eq!(fx.bm.vertex_buffer_range(0).get_sub_range(0).size(), 0x400);

        // 2) Sub-mesh advance inside arena A with raw `vb_size > 256 MiB` MUST hit
        //    Stage 1b (`vb_size_computations` unchanged!), bind `effective_req = 0x200`,
        //    and preserve exact `VbCover { vertices: 32, unlimited: false }` (NOT `VbCover::ALL`).
        let calcs_before = fx.updater.vb_size_computations;
        wr(&mut fx.state, ADDR0_LO, 0x20_0400);
        fx.draw.draw_vertex_count = 32; // effective_req = 32 * 16 = 0x200
        run_group(&mut fx, VERTEX_BUFFER_STATE_INDEX);
        assert_eq!(
            fx.updater.vb_size_computations, calcs_before,
            "vb_size > 256 MiB with bounded effective_req inside arena must hit Stage 1b"
        );
        assert_eq!(
            fx.bm.vertex_buffer_range(0).get_sub_range(0).address(),
            0x1_0400
        );
        assert_eq!(fx.bm.vertex_buffer_range(0).get_sub_range(0).size(), 0x200);
        let cover = fx.updater.vb_slot_cache[0].expect("slot 0 enabled").cover();
        assert_ne!(
            cover,
            VbCover::ALL,
            "clamped effective_req must NOT claim VbCover::ALL"
        );
        assert_eq!(cover.vertices, 32);
        assert!(!cover.unlimited);

        // 3) Bind arena B (`0x40_0000`): populates way 0 with B and keeps A in way 1.
        wr(&mut fx.state, ADDR0_LO, 0x40_0000);
        fx.draw.draw_vertex_count = 64;
        run_group(&mut fx, VERTEX_BUFFER_STATE_INDEX);
        assert_eq!(fx.updater.vb_slot_contig_arena[0][0].va_base, 0x40_0000);
        assert_eq!(fx.updater.vb_slot_contig_arena[0][1].va_base, 0x20_0000);

        // 4) Unrelated `buf_cache_gen` bump + switch back to arena A (`0x20_0800`):
        //    Stage 1b hits way 1 even with `!slot_buf_gen_ok` AND swaps A back to way 0!
        fx.bc
            .create_buffer(0x3_0000, 0x2000, crate::memory::BufferStage::Compute);
        let old_cg = fx.bc.removal_generation();
        fx.bc
            .create_buffer(0x3_1000, 0x3000, crate::memory::BufferStage::Compute);
        let new_cg = fx.bc.removal_generation();
        assert_ne!(new_cg, old_cg);

        let calcs_before_swap = fx.updater.vb_size_computations;
        wr(&mut fx.state, ADDR0_LO, 0x20_0800);
        fx.draw.draw_vertex_count = 16; // effective_req = 0x100
        run_group(&mut fx, VERTEX_BUFFER_STATE_INDEX);
        assert_eq!(
            fx.updater.vb_size_computations, calcs_before_swap,
            "2-way Stage 1b must hit way 1 across unrelated buf_cache_gen bump"
        );
        assert_eq!(fx.updater.vb_slot_contig_arena[0][0].va_base, 0x20_0000);
        assert_eq!(fx.updater.vb_slot_buf_gen[0], new_cg);
        assert_eq!(
            fx.bm.vertex_buffer_range(0).get_sub_range(0).address(),
            0x1_0800
        );
        assert_eq!(fx.bm.vertex_buffer_range(0).get_sub_range(0).size(), 0x100);

        // 5) Unrelated `buf_cache_gen` bump with unchanged VB registers (`same_registers`):
        //    batch `try_revalidate_enabled_vb_slots_live` revalidates slot 0 in place
        //    and takes the `vb_window_skips` early return with zero slot-loop work.
        fx.bc
            .create_buffer(0x4_0000, 0x2000, crate::memory::BufferStage::Compute);
        fx.bc
            .create_buffer(0x4_1000, 0x3000, crate::memory::BufferStage::Compute);
        let new_cg2 = fx.bc.removal_generation();
        assert_ne!(new_cg2, new_cg);
        let skips_before = fx.updater.vb_window_skips;
        fx.updater
            .update_tracker
            .force_dirty(VERTEX_BUFFER_STATE_INDEX);
        {
            let mut deps = deps!(fx);
            fx.updater.update_mask(
                1 << VERTEX_BUFFER_STATE_INDEX,
                &fx.state,
                &mut fx.draw,
                &mut fx.spec,
                &fx.blend,
                &mut deps,
            );
        }
        assert_eq!(fx.updater.vb_window_skips, skips_before + 1);
        assert_eq!(fx.updater.vb_slot_buf_gen[0], new_cg2);
        assert_eq!(fx.updater.vb_all_slots_buf_gen, new_cg2);
    }

    #[test]
    fn wave_21_81b_ib_arena_mru_live_revalidation_and_program_cache_recent_base() {
        use crate::engine::threed::IndexBufferState;
        use ryujinx_memory::range::AddressRange as _;
        const IB_STATE: usize = offset_of!(ThreedClassState, index_buffer_state);
        const IB_ADDR_LO: usize = IB_STATE + offset_of!(IndexBufferState, address) + 4;
        const IB_END_LO: usize = IB_STATE + offset_of!(IndexBufferState, end_address) + 4;
        const IB_TYPE: usize = IB_STATE + offset_of!(IndexBufferState, index_type);

        assert!(
            size_of::<StateUpdater<MockRenderer>>() <= 10240,
            "StateUpdater must stay <= 10240 bytes, got {}",
            size_of::<StateUpdater<MockRenderer>>()
        );
        assert_eq!(SHADER_MRU_SETS, 256);
        assert!(shader_mru_set(0x1000, 0x2000, 1, 0) < SHADER_MRU_SETS);

        let mut fx = make_fx();
        // Map 3 distinct contiguous IB arenas.
        fx.mm.map(0x0_4000, 0x10_0000, 0x4000, PteKind::Pitch);
        fx.mm.map(0x1_0000, 0x20_0000, 0x4000, PteKind::Pitch);
        fx.mm.map(0x2_0000, 0x30_0000, 0x4000, PteKind::Pitch);
        fx.bc
            .create_buffer(0x0_4000, 0x4000, crate::memory::BufferStage::IndexBuffer);
        fx.bc
            .create_buffer(0x1_0000, 0x4000, crate::memory::BufferStage::IndexBuffer);
        fx.bc
            .create_buffer(0x2_0000, 0x4000, crate::memory::BufferStage::IndexBuffer);

        wr(&mut fx.state, IB_TYPE, 1); // UShort
        fx.draw.first_index = 0;
        fx.draw.index_count = 64;

        for base in [0x10_0000u32, 0x20_0000, 0x30_0000] {
            wr(&mut fx.state, IB_ADDR_LO, base);
            wr(&mut fx.state, IB_END_LO, base + 0x3FFF);
            run_group(&mut fx, INDEX_BUFFER_STATE_INDEX);
        }
        // All 3 arenas must be resident in `ib_arena_mru` (`0x30_0000` at way 0).
        assert_eq!(fx.updater.ib_arena_mru[0].0, 0x30_0000);
        assert_eq!(fx.updater.ib_arena_mru[1].0, 0x20_0000);
        assert_eq!(fx.updater.ib_arena_mru[2].0, 0x10_0000);

        // Unrelated `buf_cache_gen` bump: re-running same IB (`0x30_0000`) must
        // revalidate via `try_revalidate_current_ib_live` and increment `ib_skips`.
        fx.bc
            .create_buffer(0x3_0000, 0x2000, crate::memory::BufferStage::Compute);
        fx.bc
            .create_buffer(0x3_1000, 0x3000, crate::memory::BufferStage::Compute);
        let new_cg = fx.bc.removal_generation();
        let skips_before = fx.updater.ib_skips;
        fx.updater
            .update_tracker
            .force_dirty(INDEX_BUFFER_STATE_INDEX);
        {
            let mut deps = deps!(fx);
            fx.updater.update_mask(
                1 << INDEX_BUFFER_STATE_INDEX,
                &fx.state,
                &mut fx.draw,
                &mut fx.spec,
                &fx.blend,
                &mut deps,
            );
        }
        assert_eq!(fx.updater.ib_skips, skips_before + 1);
        assert_eq!(
            fx.updater
                .index_buffer_source
                .expect("ib source")
                .buf_cache_gen,
            new_cg
        );

        // Switch back to arena 0 (`0x10_0200`): hits `ib_arena_mru` way 2 and promotes it to way 0!
        wr(&mut fx.state, IB_ADDR_LO, 0x10_0200);
        wr(&mut fx.state, IB_END_LO, 0x10_3FFF);
        run_group(&mut fx, INDEX_BUFFER_STATE_INDEX);
        assert_eq!(fx.updater.ib_arena_mru[0].0, 0x10_0000);
        assert_eq!(
            fx.bm.index_buffer_range().get_sub_range(0).address(),
            0x0_4200
        );

        // Verify `ProgramLookupCache::recent_base` 4-way MRU cycles 4 distinct
        // base specialization states without allocating new generations.
        let mut pcache = ProgramLookupCache::new();
        let caps = Capabilities::default();
        let mut states = [GpuChannelGraphicsState::default(); 4];
        let mut gens = [0u64; 4];
        for i in 0..4 {
            states[i].early_z_force = (i & 1) != 0;
            states[i].alpha_to_coverage_enable = (i & 2) != 0;
            gens[i] = pcache.generation_for_base::<MockRenderer>(
                (i as u64 + 1) << 6,
                &caps,
                &states[i],
                false,
                i as u8,
            );
        }
        assert_eq!(pcache.next_generation, 4);
        for i in 0..4 {
            let g = pcache.generation_for_base::<MockRenderer>(
                (i as u64 + 1) << 6,
                &caps,
                &states[i],
                false,
                i as u8,
            );
            assert_eq!(g, gens[i], "4-way recent_base MRU must hit state {i}");
        }
        assert_eq!(pcache.next_generation, 4);
    }

    #[test]
    fn wave_21_81c_ib_src1_promotes_full_arena_vb_8way_survives_remap_and_shader_content_hash() {
        use crate::engine::threed::IndexBufferState;
        use ryujinx_memory::range::AddressRange as _;
        const IB_STATE: usize = offset_of!(ThreedClassState, index_buffer_state);
        const IB_ADDR_LO: usize = IB_STATE + offset_of!(IndexBufferState, address) + 4;
        const IB_END_LO: usize = IB_STATE + offset_of!(IndexBufferState, end_address) + 4;
        const IB_TYPE: usize = IB_STATE + offset_of!(IndexBufferState, index_type);
        const VB0: usize = offset_of!(ThreedClassState, vertex_buffer_state);
        const CTRL0: usize = VB0 + offset_of!(VertexBufferState, control);
        const ADDR0_HI: usize = VB0 + offset_of!(VertexBufferState, address);
        const ADDR0_LO: usize = VB0 + offset_of!(VertexBufferState, address) + 4;
        const END0_HI: usize = offset_of!(ThreedClassState, vertex_buffer_end_address);
        const END0_LO: usize = offset_of!(ThreedClassState, vertex_buffer_end_address) + 4;

        assert!(
            size_of::<StateUpdater<MockRenderer>>() <= 10240,
            "StateUpdater must stay <= 10240 bytes, got {}",
            size_of::<StateUpdater<MockRenderer>>()
        );
        assert_eq!(IB_ARENA_MRU_WAYS, 8);
        assert_eq!(VB_SLOT_CONTIG_ARENA_WAYS, 8);
        assert_eq!(RECENT_BASE_MRU_LEN, 8);

        // 1) g23(IB): bind 9 disjoint 16 KiB arenas so Arena 0 is evicted from
        //    both `index_buffer_pools[..4]` and 8-way `ib_arena_mru`, leaving
        //    Arena 0 only in `ib_region_hash` (`src == 1`). Binding a tiny 32B
        //    slice of Arena 0 must promote the FULL 16 KiB arena into
        //    `index_buffer_pools[0]` and `ib_arena_mru[0]`.
        let mut fx = make_fx();
        const ARENA_SZ: u64 = 0x4000;
        for i in 0..9u64 {
            let pa = 0x1_0000 + i * 0x1_0000;
            let va = 0x10_0000 + i * 0x10_0000;
            fx.mm.map(pa, va, ARENA_SZ, PteKind::Pitch);
            fx.bc
                .create_buffer(pa, ARENA_SZ, crate::memory::BufferStage::IndexBuffer);
        }
        wr(&mut fx.state, IB_TYPE, 1); // UShort (2 B/index)
        fx.draw.first_index = 0;
        fx.draw.index_count = (ARENA_SZ / 2) as i32; // full 16 KiB arena
        for i in 0..9u64 {
            let va = (0x10_0000 + i * 0x10_0000) as u32;
            wr(&mut fx.state, IB_ADDR_LO, va);
            wr(&mut fx.state, IB_END_LO, va + (ARENA_SZ as u32) - 1);
            run_group(&mut fx, INDEX_BUFFER_STATE_INDEX);
        }
        // Arenas 1..9 occupy all 8 ways of `ib_arena_mru` (Arena 0 evicted).
        assert!(
            !fx.updater
                .ib_arena_mru
                .iter()
                .any(|&(va, ..)| va == 0x10_0000),
            "Arena 0 must be evicted from 8-way ib_arena_mru after 9 arenas"
        );
        // Bind a tiny 32-byte sub-mesh inside Arena 0: hits `ib_region_hash` (`src == 1`)
        // and must promote the FULL 16 KiB Arena 0 `[0x10_0000, 0x10_4000)`!
        wr(&mut fx.state, IB_ADDR_LO, 0x10_0200);
        wr(&mut fx.state, IB_END_LO, 0x10_021F);
        fx.draw.index_count = 16; // 32 bytes
        run_group(&mut fx, INDEX_BUFFER_STATE_INDEX);
        assert_eq!(fx.updater.ib_arena_mru[0].0, 0x10_0000);
        assert_eq!(fx.updater.ib_arena_mru[0].1, 0x10_0000 + ARENA_SZ);
        let ib_src = fx.updater.index_buffer_source.expect("ib source");
        assert_eq!(ib_src.contig_va_base, 0x10_0000);
        assert_eq!(ib_src.contig_va_end, 0x10_0000 + ARENA_SZ);
        assert_eq!(
            fx.bm.index_buffer_range().get_sub_range(0).address(),
            0x1_0200
        );

        // 2) g0(VB): 8-way `vb_slot_contig_arena` keyed on `vb_epoch` survives
        //    an unrelated global `remap_gen` bump on a disjoint 64 MiB L0 slot.
        let mut vb_fx = make_fx();
        for i in 0..8u64 {
            let pa = 0x1_0000 + i * 0x1_0000;
            let va = 0x10_0000 + i * 0x10_0000;
            vb_fx.mm.map(pa, va, ARENA_SZ, PteKind::Pitch);
            vb_fx
                .bc
                .create_buffer(pa, ARENA_SZ, crate::memory::BufferStage::VertexBuffer);
        }
        wr(&mut vb_fx.state, CTRL0, 16 | (1 << 12)); // stride = 16, enabled
        wr(&mut vb_fx.state, ADDR0_HI, 0);
        wr(&mut vb_fx.state, END0_HI, 0);
        vb_fx.draw.draw_indexed = false;
        vb_fx.draw.draw_first_vertex = 0;
        vb_fx.draw.draw_vertex_count = (ARENA_SZ / 16) as i32;
        for i in 0..8u64 {
            let va = (0x10_0000 + i * 0x10_0000) as u32;
            wr(&mut vb_fx.state, ADDR0_LO, va);
            wr(&mut vb_fx.state, END0_LO, va + (ARENA_SZ as u32) - 1);
            run_group(&mut vb_fx, VERTEX_BUFFER_STATE_INDEX);
        }
        assert_eq!(vb_fx.updater.vb_slot_contig_arena[0][0].va_base, 0x80_0000);
        assert_eq!(vb_fx.updater.vb_slot_contig_arena[0][7].va_base, 0x10_0000);

        // Bump global `remap_gen` in a completely disjoint 64 MiB L0 slot (`L0 = 64`).
        let old_remap = vb_fx.mm.remap_generation();
        vb_fx
            .mm
            .map(0xA_0000, 0x1_0000_0000, 0x1000, PteKind::Pitch);
        assert_ne!(vb_fx.mm.remap_generation(), old_remap);

        // Cycle all 8 arenas at offset +0x400: every switch must hit Stage 1b
        // with zero `vb_size_computations` despite the global `remap_gen` bump!
        let calcs_before = vb_fx.updater.vb_size_computations;
        vb_fx.draw.draw_vertex_count = 16;
        for i in 0..8u64 {
            let va = (0x10_0000 + i * 0x10_0000) as u32;
            wr(&mut vb_fx.state, ADDR0_LO, va + 0x400);
            wr(&mut vb_fx.state, END0_LO, va + (ARENA_SZ as u32) - 1);
            run_group(&mut vb_fx, VERTEX_BUFFER_STATE_INDEX);
            assert_eq!(
                vb_fx.bm.vertex_buffer_range(0).get_sub_range(0).address(),
                0x1_0000 + i * 0x1_0000 + 0x400
            );
        }
        assert_eq!(
            vb_fx.updater.vb_size_computations, calcs_before,
            "all 8 VB arenas must survive unrelated global remap_gen bumps via vb_epoch"
        );

        // 3) g26(Shader): `base_spec_stamp` content-key hash repeats on A -> B -> A
        //    toggling (despite monotonic `spec_state_gen` incrementing), hitting
        //    `recent_base` in 1 compare across 8 distinct base states, and
        //    `ShaderDiag::mru_hit` is distinct from `direct_hit`.
        let mut sh_fx = make_fx();
        let caps = Capabilities::default();
        let stamp_a1 = sh_fx
            .updater
            .base_spec_stamp(&caps, sh_fx.spec.graphics_state(), false, 0);
        let gen_a1 = sh_fx
            .updater
            .program_cache
            .generation_for_base::<MockRenderer>(
                stamp_a1,
                &caps,
                sh_fx.spec.graphics_state(),
                false,
                0,
            );
        sh_fx.updater.change_spec(&mut sh_fx.spec, |spec| {
            spec.set_depth_mode(true);
            spec.set_alpha_test(true, 0.5, CompareOp::Greater);
        });
        let gen_after_b = sh_fx.updater.spec_state_gen;
        let stamp_b = sh_fx
            .updater
            .base_spec_stamp(&caps, sh_fx.spec.graphics_state(), false, 0);
        assert_ne!(stamp_b, stamp_a1);
        let gen_b = sh_fx
            .updater
            .program_cache
            .generation_for_base::<MockRenderer>(
                stamp_b,
                &caps,
                sh_fx.spec.graphics_state(),
                false,
                0,
            );
        assert_ne!(gen_b, gen_a1);

        sh_fx.updater.change_spec(&mut sh_fx.spec, |spec| {
            spec.set_depth_mode(false);
            spec.set_alpha_test(false, 0.0, CompareOp::Always);
        });
        assert!(
            sh_fx.updater.spec_state_gen > gen_after_b,
            "monotonic spec_state_gen must have incremented on B -> A"
        );
        let stamp_a2 = sh_fx
            .updater
            .base_spec_stamp(&caps, sh_fx.spec.graphics_state(), false, 0);
        assert_eq!(
            stamp_a2, stamp_a1,
            "content-key base_spec_stamp must repeat identically on A -> B -> A"
        );
        assert_eq!(
            sh_fx.updater.program_cache.recent_base[0].map(|(_, g, s)| (g, s)),
            Some((gen_a1, stamp_a1))
        );
        let gen_a2 = sh_fx
            .updater
            .program_cache
            .generation_for_base::<MockRenderer>(
                stamp_a2,
                &caps,
                sh_fx.spec.graphics_state(),
                false,
                0,
            );
        assert_eq!(gen_a2, gen_a1);
        assert_eq!(sh_fx.updater.program_cache.next_generation, 2);

        // Cycle 8 distinct pool indices through 8-way `recent_base` with zero
        // new generation allocations on the repeat pass.
        let mut p_gens = [0u64; 8];
        let mut p_stamps = [0u64; 8];
        for p in 0..8usize {
            let st =
                sh_fx
                    .updater
                    .base_spec_stamp(&caps, sh_fx.spec.graphics_state(), false, p as u8);
            p_stamps[p] = st;
            p_gens[p] = sh_fx
                .updater
                .program_cache
                .generation_for_base::<MockRenderer>(
                    st,
                    &caps,
                    sh_fx.spec.graphics_state(),
                    false,
                    p as u8,
                );
        }
        let gens_after_8 = sh_fx.updater.program_cache.next_generation;
        for p in 0..8usize {
            let g = sh_fx
                .updater
                .program_cache
                .generation_for_base::<MockRenderer>(
                    p_stamps[p],
                    &caps,
                    sh_fx.spec.graphics_state(),
                    false,
                    p as u8,
                );
            assert_eq!(g, p_gens[p], "8-way recent_base must hit pool state {p}");
        }
        assert_eq!(sh_fx.updater.program_cache.next_generation, gens_after_8);

        let diag = ShaderDiag {
            mru_hit: 3,
            ..ShaderDiag::default()
        };
        assert_eq!(diag.mru_hit, 3);
        assert_eq!(diag.direct_hit, 0);
    }
}
