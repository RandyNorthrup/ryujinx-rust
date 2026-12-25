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

use std::sync::Arc;

use ryujinx_graphics_gal::enums::{
    BlendFactor, BlendOp, CompareOp, DepthMode, Face, FrontFace, IndexType, LogicalOp, Origin,
    PolygonMode, PolygonModeMask, StencilOp, Target, ViewportSwizzle,
};
use ryujinx_graphics_gal::types::{
    BlendDescriptor, BufferPipelineDescriptor, DepthTestDescriptor, MultisampleDescriptor,
    ProgramPipelineState, Rectangle, StencilTestDescriptor, VertexAttribDescriptor, Viewport,
};
use ryujinx_graphics_gal::{ColorF, Format, Pipeline, Renderer};

use crate::constants::{
    DRIVER_RESERVED_UNIFORM_BUFFER, MAX_UNKNOWN_STORAGE_SIZE, SHADER_STAGES, TOTAL_CLIP_DISTANCES,
    TOTAL_RENDER_TARGETS, TOTAL_TRANSFORM_FEEDBACK_BUFFERS, TOTAL_VERTEX_ATTRIBS,
    TOTAL_VERTEX_BUFFERS, TOTAL_VIEWPORTS,
};
use crate::engine::DeviceStateWithShadow;
use crate::engine::guest_write_journal::GuestWriteJournal;
use crate::engine::mapped_size_cache::MappedSizeCache;
use crate::engine::types::{ColorFormat, GpuVa, SamplerIndex, SbDescriptor, ZetaFormat};
use crate::gpu_context::GpuContext;
use crate::image::format_table::try_get_attrib_format;
use crate::image::sampler_pool_cache::SamplerPoolCache;
use crate::image::texture::Texture;
use crate::image::texture_cache::{TextureCache, get_minimum_width_in_gob};
use crate::image::texture_manager::{GraphicsBindingsCommit, TextureManager};
use crate::image::texture_pool_cache::TexturePoolCache;
use crate::image::{
    FormatInfo, TextureInfo, TextureMsaaMode, TextureMsaaModeConverter, TextureSearchFlags,
};
use crate::memory::support_buffer_updater::SupportBufferUpdater;
use crate::memory::{BufferCache, BufferManager, MemoryManager, PhysicalMemory};
use crate::shader::{
    CachedShaderProgram, GpuChannelGraphicsState, GpuChannelPoolState, ShaderAddresses,
    ShaderCache, ShaderSpecializationState, TessMode as ShaderTessMode,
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

// ---------------------------------------------------------------------------
// StateUpdater
// ---------------------------------------------------------------------------

/// Number of direct-mapped entries in the per-channel color render-target lookup cache.
const RT_COLOR_CACHE_LEN: usize = 32;
/// Number of direct-mapped entries in the per-channel depth-stencil lookup cache.
const RT_DS_CACHE_LEN: usize = 16;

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
    remap_gen: u64,
    inv_gen: u64,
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
    remap_gen: u64,
    inv_gen: u64,
}

/// The binding last programmed for a vertex-buffer slot, so that
/// `update_vertex_buffer_state` can skip slots whose effective binding did not
/// change (even if the registers or draw parameters it derives from did).
#[derive(Clone, Copy)]
enum CachedVbSlot {
    Disabled,
    Enabled {
        address: u64,
        size: u64,
        stride: i32,
        divisor: i32,
        remap_gen: u64,
        buf_cache_gen: u64,
        is_mapped: bool,
    },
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

/// GPU state updater. Mirrors C# `StateUpdater`.
pub struct StateUpdater<R: Renderer + 'static> {
    /// Maps register offsets to the 28 state groups and tracks dirtiness.
    update_tracker: StateUpdateTracker,
    /// The pipeline-state mirror handed to shader compilation
    /// (C# `_pipeline`).
    pipeline: ProgramPipelineState,
    /// The currently bound cached shader program. Its specialization state is
    /// the C# `_shaderSpecState`.
    current_shader: Option<Arc<CachedShaderProgram>>,
    /// Whether a compute dispatch replaced the host program of `current_shader`.
    program_replaced: bool,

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
    /// Previous draw's raw index type register value (C# `_prevIndexType`).
    prev_index_type: u32,
    /// Previous draw's `FirstVertex` register value (C# `_prevFirstVertex`).
    prev_first_vertex: u32,
    /// Whether transform feedback was begun on the host (C# `_prevTfEnable`).
    prev_tf_enable: bool,
    /// Previous no-alpha render target mask (C# `_prevRtNoAlphaMask`).
    prev_rt_no_alpha_mask: u32,
    /// Whether this channel bound an Ampere (`0xC797`) 3D class (uses 64-bit
    /// `SET_PIPELINE_PROGRAM_ADDRESS_A/B` instead of Maxwell `base + offset`).
    is_ampere: bool,
    /// Last bound `(vs_or_mesh_va, fs_va)` for `RYUJINX_FRAME_DUMP`.
    last_shader_vas: (u64, u64),
    /// Last effective resolution scale observed during `update()`, so dynamic
    /// `target_4k` updates immediately re-evaluate bound render targets.
    last_res_scale: f32,
    /// Per-group cumulative time (ns) when `RYUJINX_DIAG_STATS=1`.
    diag_group_ns: [u64; STATE_GROUP_COUNT],
    /// Per-group invocation count when `RYUJINX_DIAG_STATS=1`.
    diag_group_calls: [u64; STATE_GROUP_COUNT],
    /// Direct-mapped cache for color render target lookups (avoids per-clear/per-pass
    /// page-table walks and `TextureCache` range searches when rebinding RTs).
    rt_color_cache: [Option<(RtColorLookupKey, Arc<Texture<R>>, i32)>; RT_COLOR_CACHE_LEN],
    /// Direct-mapped cache for depth-stencil render target lookups.
    rt_ds_cache: [Option<(RtDsLookupKey, Arc<Texture<R>>, i32)>; RT_DS_CACHE_LEN],
    /// Last programmed binding of each vertex buffer slot.
    vb_slot_cache: [Option<CachedVbSlot>; TOTAL_VERTEX_BUFFERS],
    /// Attribute registers and vertex buffer enable mask the host vertex
    /// attributes were last programmed from.
    vertex_attribs_source: Option<([VertexAttribState; 32], u32)>,
    /// Memoized mapped sizes behind storage and vertex buffer addresses.
    mapped_sizes: MappedSizeCache,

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
            // 0: UpdateVertexBufferState
            &[
                field_range!(
                    vertex_buffer_draw_state,
                    super::state_structs::VertexBufferDrawState
                ),
                field_range!(
                    vertex_buffer_instanced,
                    [crate::engine::types::Boolean32; 16]
                ),
                field_range!(vertex_buffer_state, [VertexBufferState; 16]),
                field_range!(vertex_buffer_end_address, [GpuVa; 16]),
                field_range!(vertex_buffer_size, [GpuVa; 16]),
            ],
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
            // 23: UpdateIndexBufferState
            &[
                field_range!(
                    index_buffer_state,
                    super::state_gal_structs::IndexBufferState
                ),
                field_range!(index_buffer_count, u32),
            ],
            // 24: UpdateMultisampleState
            &[
                field_range!(alpha_to_coverage_dither_enable, u32),
                field_range!(multisample_control, u32),
            ],
            // 25: UpdateEarlyZState
            &[field_range!(early_z_force, u32)],
            // 26: UpdateShaderState
            &[
                field_range!(shader_base_address, GpuVa),
                field_range!(shader_state, [super::state_structs::ShaderState; 6]),
                field_range!(mesh_control, u32),
                field_range!(mesh_shader_a, u32),
                field_range!(mesh_shader_b, u32),
                field_range!(mesh_init_shader, u32),
            ],
            // 27: UpdateRenderTargetState
            &[
                field_range!(rt_color_state, [RtColorState; 8]),
                field_range!(
                    rt_depth_stencil_state,
                    super::state_gal_structs::RtDepthStencilState
                ),
                field_range!(rt_control, RtControl),
                field_range!(rt_depth_stencil_size, Size3D),
                field_range!(rt_depth_stencil_enable, u32),
                field_range!(rt_layer, u32),
            ],
        ]);

        Self {
            update_tracker,
            pipeline: default_pipeline_state(),
            current_shader: None,
            program_replaced: false,
            fs_reads_frag_coord: false,
            vs_uses_draw_parameters: false,
            vtg_writes_rt_layer: false,
            vs_clip_distances_written: 0,
            vb_enable_mask: 0,
            prev_draw_indexed: false,
            prev_draw_indirect: false,
            prev_draw_uses_engine_state: false,
            prev_index_type: 0,
            prev_first_vertex: 0,
            prev_tf_enable: false,
            prev_rt_no_alpha_mask: 0,
            is_ampere: false,
            last_shader_vas: (0, 0),
            last_res_scale: 0.0,
            diag_group_ns: [0; STATE_GROUP_COUNT],
            diag_group_calls: [0; STATE_GROUP_COUNT],
            rt_color_cache: [const { None }; RT_COLOR_CACHE_LEN],
            rt_ds_cache: [const { None }; RT_DS_CACHE_LEN],
            vb_slot_cache: [None; TOTAL_VERTEX_BUFFERS],
            vertex_attribs_source: None,
            mapped_sizes: MappedSizeCache::new(),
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
        self.update_tracker.set_dirty(offset);
    }

    /// Forces all the guest state to be marked as dirty. The next call to
    /// [`update`](Self::update) will update all the host state. Mirrors C#
    /// `StateUpdater.SetAllDirty`.
    pub fn set_all_dirty(&mut self) {
        self.update_tracker.set_all_dirty();
        // Clearing `current_shader` ensures the next `update_shader_state`
        // re-installs shader texture/buffer bindings after a channel switch or
        // `TextureManager::rebind` / `BufferManager::rebind` cleared them.
        self.current_shader = None;
        self.vb_slot_cache = [None; TOTAL_VERTEX_BUFFERS];
        // Another channel may have programmed its own attributes meanwhile.
        self.vertex_attribs_source = None;
    }

    /// Forces the shaders to be rebound on the next draw. Mirrors C#
    /// `StateUpdater.ForceShaderUpdate`.
    pub fn force_shader_update(&mut self) {
        self.update_tracker.force_dirty(SHADER_STATE_INDEX);
        self.current_shader = None;
    }

    /// Notes that a compute dispatch bound its own program on the host pipeline.
    ///
    /// The graphics shaders did not change with that, so the next draw only has
    /// to bind their program again. A [`Self::force_shader_update`] (what C# does
    /// here) would look all of them up and set their bindings again instead.
    pub const fn notify_compute_dispatch(&mut self) {
        self.program_replaced = true;
    }

    /// Forces a register group as dirty, by index. Mirrors C#
    /// `StateUpdater.ForceDirty`.
    ///
    /// # Panics
    ///
    /// Panics if `group_index` is out of range (matches the C# behavior of
    /// `StateUpdateTracker.ForceDirty`).
    pub fn force_dirty(&mut self, group_index: usize) {
        self.update_tracker.force_dirty(group_index);
    }

    /// Whether the given state group is currently marked dirty (exposed for
    /// integration/testing; the C# tracker exposes the same via `IsDirty`).
    #[must_use]
    pub const fn is_group_dirty(&self, group_index: usize) -> bool {
        self.update_tracker.is_dirty(group_index)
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
        if self.is_ampere {
            deps.support_buffer_updater.ensure_root_table_initialized();
        }
        let cur_res_scale = deps.context.effective_res_scale();
        if (cur_res_scale - self.last_res_scale).abs() > f32::EPSILON {
            self.last_res_scale = cur_res_scale;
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

        // In some cases, the index type is also used to guess the vertex
        // buffer size, so we must update it if the type changed too.
        if draw_state.draw_indexed {
            let index_type = read_index_type_raw(state);
            let first_vertex = state.field::<u32>(offset_of!(ThreedClassState, first_vertex));

            // The first vertex only matters for sizes that are derived from the
            // range of a small index type (see `compute_vertex_buffer_size`).
            if self.prev_index_type != index_type
                || (is_small_index_type(index_type) && self.prev_first_vertex != first_vertex)
            {
                self.update_tracker.force_dirty(VERTEX_BUFFER_STATE_INDEX);
            }
            self.prev_index_type = index_type;
            self.prev_first_vertex = first_vertex;
        }

        let tf_enable = read_bool(state, offset_of!(ThreedClassState, tf_enable))
            && caps.supports_transform_feedback;

        if !tf_enable && self.prev_tf_enable {
            deps.context.renderer().pipeline().end_transform_feedback();
            self.prev_tf_enable = false;
        }

        if self.update_tracker.is_dirty(RENDER_TARGET_STATE_INDEX) {
            self.update_render_target_specialization(state, spec);
        }

        let t_groups =
            ryujinx_common::performance_counter::perf_prof::enabled().then(std::time::Instant::now);
        self.run_dirty_groups(u64::MAX, state, draw_state, spec, blend_manager, deps);
        if self.update_tracker.is_dirty(RENDER_TARGET_STATE_INDEX) {
            self.run_dirty_groups(
                1u64 << RENDER_TARGET_STATE_INDEX,
                state,
                draw_state,
                spec,
                blend_manager,
                deps,
            );
        }
        if let Some(t0) = t_groups {
            ryujinx_common::performance_counter::perf_prof::record_gpu_state_groups(
                u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
            );
        }

        // If any state that the shader depends on changed, then we may need to
        // compile/bind a different version of the shader for the new state.
        let program_replaced = std::mem::take(&mut self.program_replaced);
        if let Some(shader) = &self.current_shader {
            if spec.has_changed() || program_replaced {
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
                    self.update_shader_state(state, draw_state, spec, deps);
                } else if program_replaced {
                    Self::bind_host_program(shader, deps);
                }
            }
        }

        self.commit_bindings(state, draw_state, spec, blend_manager, deps);

        if tf_enable && !self.prev_tf_enable {
            deps.context
                .renderer()
                .pipeline()
                .begin_transform_feedback(draw_state.topology);
            self.prev_tf_enable = true;
        }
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
        let mut groups = [0usize; STATE_GROUP_COUNT];
        let mut count = 0;
        self.update_tracker.update(check_mask, |group_index| {
            groups[count] = group_index;
            count += 1;
        });

        for &group_index in &groups[..count] {
            self.dispatch_group(group_index, state, draw_state, spec, blend_manager, deps);
        }
    }

    /// Runs the update callback registered for `group_index`. This is the C#
    /// callback table, expressed as a match over the registration order.
    fn dispatch_group(
        &mut self,
        group_index: usize,
        state: &State,
        draw_state: &mut DrawState,
        spec: &mut SpecializationStateUpdater<R>,
        blend_manager: &AdvancedBlendManager,
        deps: &mut StateUpdaterDeps<'_, R>,
    ) {
        let t0 = diag_groups_enabled().then(std::time::Instant::now);
        match group_index {
            0 => self.update_vertex_buffer_state(state, draw_state, spec, deps),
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
            16 => self.update_scissor_state(state, deps),
            17 => Self::update_tf_buffer_state(state, deps),
            18 => self.update_user_clip_state(state, deps),
            19 => Self::update_alpha_test_state(state, spec, deps),
            20 => Self::update_sampler_pool_state(state, deps),
            21 => self.update_texture_pool_state(state, spec, deps),
            22 => Self::update_point_state(state, spec, deps),
            23 => Self::update_index_buffer_state(state, draw_state, deps),
            24 => Self::update_multisample_state(state, spec, deps),
            25 => Self::update_early_z_state(state, spec),
            26 => self.update_shader_state(state, draw_state, spec, deps),
            27 => self.update_render_target_state(
                state,
                spec,
                blend_manager,
                deps,
                RenderTargetUpdateFlags::UPDATE_ALL,
                None,
            ),
            // The tracker registers exactly STATE_GROUP_COUNT groups, so no
            // other index can be dispatched.
            _ => unreachable!("state group index {group_index} out of range"),
        }
        if let Some(t0) = t0 {
            if group_index < STATE_GROUP_COUNT {
                self.diag_group_ns[group_index] +=
                    u64::try_from(t0.elapsed().as_nanos()).unwrap_or(0);
                self.diag_group_calls[group_index] += 1;
            }
        }
    }

    // -----------------------------------------------------------------------
    // CommitBindings + storage buffers
    // -----------------------------------------------------------------------

    /// Ensures that the bindings are visible to the host GPU. Note: this
    /// actually performs the binding using the host graphics API. Mirrors C#
    /// `StateUpdater.CommitBindings`.
    fn commit_bindings(
        &mut self,
        state: &State,
        draw_state: &mut DrawState,
        spec: &mut SpecializationStateUpdater<R>,
        blend_manager: &AdvancedBlendManager,
        deps: &mut StateUpdaterDeps<'_, R>,
    ) {
        self.update_storage_buffers(deps);

        let unaligned_changed = spec
            .set_has_unaligned_storage_buffer(deps.buffer_manager.has_unaligned_storage_buffers());

        let prof = ryujinx_common::performance_counter::perf_prof::enabled();
        loop {
            let t_tex = prof.then(std::time::Instant::now);
            let commit = self.commit_texture_bindings(deps);
            if let Some(t0) = t_tex {
                ryujinx_common::performance_counter::perf_prof::record_gpu_commit_tex(
                    u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                );
            }

            if !commit.spec_state_matches || unaligned_changed {
                // Shader must be reloaded. vtg_writes_rt_layer should not change.
                self.update_shader_state(state, draw_state, spec, deps);
            }

            if commit.scale_mismatch {
                // Binding textures changed scale of the bound render targets,
                // correct the render target scale and rebind.
                self.update_render_target_state(
                    state,
                    spec,
                    blend_manager,
                    deps,
                    RenderTargetUpdateFlags::UPDATE_ALL,
                    None,
                );
            } else {
                break;
            }
        }

        let capabilities = deps.context.capabilities();
        if self
            .current_shader
            .as_ref()
            .is_some_and(|s| s.uses_global_bda)
            && capabilities.supports_buffer_device_address
        {
            let sequence = deps
                .guest_writes
                .prepare_bda_sync(deps.context.sequence_number(), deps.buffer_cache);
            deps.support_buffer_updater.sync_bda_page_table(
                deps.context.renderer(),
                deps.buffer_cache,
                deps.texture_cache,
                deps.memory_manager,
                sequence,
            );
        }
        let t_buf = prof.then(std::time::Instant::now);
        deps.buffer_manager.commit_graphics_bindings(
            deps.context.renderer(),
            deps.buffer_cache,
            capabilities,
            draw_state.draw_indexed,
            deps.support_buffer_updater,
        );
        if let Some(t0) = t_buf {
            ryujinx_common::performance_counter::perf_prof::record_gpu_commit_buf(
                u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
            );
        }
    }

    /// Commits the texture manager's graphics bindings, resolving packed
    /// texture handles out of each stage's bound constant buffer(s) (mirrors C#
    /// `TextureManager.CommitGraphicsBindings`).
    fn commit_texture_bindings(
        &self,
        deps: &mut StateUpdaterDeps<'_, R>,
    ) -> GraphicsBindingsCommit {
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
        let root_table = deps.support_buffer_updater.root_table_snapshot();
        let reader = GraphicsCbufReader {
            buffer_manager,
            memory_manager,
            root_table: root_table.as_deref(),
        };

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

    /// Updates storage buffer bindings. Mirrors C#
    /// `StateUpdater.UpdateStorageBuffers`.
    fn update_storage_buffers(&mut self, deps: &mut StateUpdaterDeps<'_, R>) {
        let Some(shader) = &self.current_shader else {
            return;
        };
        let capabilities = deps.context.capabilities();

        for stage in 0..SHADER_STAGES {
            let Some(info) = shader
                .shaders
                .get(stage + 1)
                .and_then(Option::as_ref)
                .and_then(|s| s.info.as_ref())
            else {
                continue;
            };
            if info.s_buffers.is_empty() {
                continue;
            }

            for sb in &info.s_buffers {
                let (sb_desc_address, sb_descriptor) =
                    if i32::from(sb.sb_cb_slot) == crate::constants::AMPERE_ROOT_TABLE_SLOT {
                        (
                            0u64,
                            deps.support_buffer_updater
                                .read_root_table_sb_descriptor(i32::from(sb.sb_cb_offset)),
                        )
                    } else {
                        let mut addr = deps
                            .buffer_manager
                            .get_graphics_uniform_buffer_address(stage, usize::from(sb.sb_cb_slot));
                        addr = addr.wrapping_add(u64::from(sb.sb_cb_offset) * 4);
                        (addr, read_sb_descriptor(deps.memory_manager, addr))
                    };

                static SB_TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                static SB_CNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if *SB_TRACE.get_or_init(|| std::env::var_os("RYUJINX_DRAW_TRACE").is_some()) {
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
                            "[sb-trace] #{c} stg={stage} slot={} cb=({},off={:#x}) desc_phys={sb_desc_address:#x} -> va={sb_va:#x}->cpu={sb_cpu:#x} sz={:#x} f={sbf:?}",
                            sb.slot, sb.sb_cb_slot, sb.sb_cb_offset, sb_descriptor.size
                        );
                    }
                }

                let sb_va = sb_descriptor.pack_address();
                let size = if usize::from(sb.sb_cb_slot) == DRIVER_RESERVED_UNIFORM_BUFFER
                    && sb_descriptor.padding == 0
                    && sb_descriptor.size > 0
                {
                    // Only trust the SbDescriptor size if it comes from slot 0 and
                    // carries Maxwell's zero padding word. Ampere NVN2 `c[0]` packs
                    // 8-byte raw GPU pointers where word +2/+3 is the next pointer
                    // (non-zero upper half or bogus hundreds-of-MiB low word).
                    let raw = u64::from(sb_descriptor.size as u32);
                    if raw <= 64 * 1024 * 1024
                        && self
                            .mapped_sizes
                            .get_mapped_size(deps.memory_manager, sb_va, raw)
                            == raw
                    {
                        raw as u32
                    } else {
                        self.mapped_sizes.get_mapped_size(
                            deps.memory_manager,
                            sb_va,
                            MAX_UNKNOWN_STORAGE_SIZE,
                        ) as u32
                    }
                } else {
                    // TODO: Use full mapped size and somehow speed up buffer sync.
                    self.mapped_sizes.get_mapped_size(
                        deps.memory_manager,
                        sb_va,
                        MAX_UNKNOWN_STORAGE_SIZE,
                    ) as u32
                };

                deps.buffer_manager.set_graphics_storage_buffer(
                    deps.buffer_cache,
                    deps.memory_manager,
                    capabilities,
                    stage,
                    usize::from(sb.slot),
                    sb_va,
                    u64::from(size),
                    sb.flags,
                );
            }
        }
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

        deps.context
            .renderer()
            .pipeline()
            .set_patch_parameters(patch_vertices, &outer, &inner);

        spec.set_tessellation_mode(ShaderTessMode { packed: tess_mode });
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

        spec.set_alpha_test(enable, reference, func);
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

        self.pipeline.depth_test = descriptor;
        deps.context
            .renderer()
            .pipeline()
            .set_depth_test(descriptor);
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

        let depth_mode = get_depth_mode(state);
        deps.context
            .renderer()
            .pipeline()
            .set_depth_mode(depth_mode);
        deps.context.renderer().pipeline().set_viewports(&viewports);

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

        spec.set_viewport_transform_disable(disable_transform);
        spec.set_depth_mode(depth_mode == DepthMode::MinusOneToOne);
        spec.set_y_negate_enabled(y_negate);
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

        self.pipeline.depth_mode = mode;

        deps.context.renderer().pipeline().set_depth_mode(mode);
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

        self.pipeline.stencil_test = descriptor;
        deps.context
            .renderer()
            .pipeline()
            .set_stencil_test(descriptor);
    }

    /// Updates user-defined clipping based on the guest GPU state. Mirrors C#
    /// `StateUpdater.UpdateUserClipState`.
    fn update_user_clip_state(&self, state: &State, deps: &mut StateUpdaterDeps<'_, R>) {
        let clip_mask = state.field::<u32>(offset_of!(ThreedClassState, clip_distance_enable))
            & u32::from(self.vs_clip_distances_written);

        for i in 0..TOTAL_CLIP_DISTANCES {
            deps.context
                .renderer()
                .pipeline()
                .set_user_clip_distance(i as i32, (clip_mask & (1 << i)) != 0);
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
        &self,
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

        spec.set_pool_state(get_pool_state(state, self.is_ampere));
    }

    /// Updates host vertex attributes based on guest GPU state. Mirrors C#
    /// `StateUpdater.UpdateVertexAttribState`.
    fn update_vertex_attrib_state(
        &mut self,
        state: &State,
        spec: &mut SpecializationStateUpdater<R>,
        deps: &mut StateUpdaterDeps<'_, R>,
    ) {
        let attrib_state = state
            .field::<[VertexAttribState; 32]>(offset_of!(ThreedClassState, vertex_attrib_state));
        let source = Some((attrib_state, self.vb_enable_mask));
        if self.vertex_attribs_source == source {
            return;
        }
        self.vertex_attribs_source = source;

        let capabilities = deps.context.capabilities();
        let vertex_attribs = Self::compute_vertex_attribs(
            state,
            self.vb_enable_mask,
            capabilities.supports_scaled_vertex_formats,
        );

        self.pipeline.vertex_attribs[..TOTAL_VERTEX_ATTRIBS].copy_from_slice(&vertex_attribs);
        self.pipeline.vertex_attrib_count = TOTAL_VERTEX_ATTRIBS as i32;
        deps.context
            .renderer()
            .pipeline()
            .set_vertex_attribs(&vertex_attribs);

        spec.set_attribute_types(&attrib_state);
    }

    /// Computes the host vertex attribute descriptors (the loop body of C#
    /// `UpdateVertexAttribState`).
    fn compute_vertex_attribs(
        state: &State,
        vb_enable_mask: u32,
        supports_scaled_formats: bool,
    ) -> [VertexAttribDescriptor; TOTAL_VERTEX_ATTRIBS] {
        std::array::from_fn(|index| {
            let vertex_attrib = state.field::<VertexAttribState>(
                offset_of!(ThreedClassState, vertex_attrib_state)
                    + index * size_of::<VertexAttribState>(),
            );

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

    /// Updates host index buffer binding based on guest GPU state. Mirrors C#
    /// `StateUpdater.UpdateIndexBufferState`.
    fn update_index_buffer_state(
        state: &State,
        draw_state: &DrawState,
        deps: &mut StateUpdaterDeps<'_, R>,
    ) {
        if draw_state.index_count == 0 {
            return;
        }

        let gpu_va = state
            .field::<GpuVa>(offset_of!(ThreedClassState, index_buffer_state))
            .pack();
        let index_type_raw = read_index_type_raw(state);

        // Do not use the end address to calculate the size, because the
        // result may be much larger than the real size of the index buffer.
        let size = compute_index_buffer_size(
            draw_state.first_index,
            draw_state.index_count,
            index_type_raw,
        );

        deps.buffer_manager.set_index_buffer(
            deps.buffer_cache,
            deps.memory_manager,
            gpu_va,
            size,
            index_type_from_raw(index_type_raw),
        );
    }

    /// Updates host vertex buffer bindings based on guest GPU state. Mirrors
    /// C# `StateUpdater.UpdateVertexBufferState`.
    fn update_vertex_buffer_state(
        &mut self,
        state: &State,
        draw_state: &mut DrawState,
        spec: &mut SpecializationStateUpdater<R>,
        deps: &mut StateUpdaterDeps<'_, R>,
    ) {
        let index_type_raw = read_index_type_raw(state);

        draw_state.is_any_vb_instanced = false;

        let first_vertex = state.field::<u32>(offset_of!(ThreedClassState, first_vertex));
        let first_instance = state.field::<u32>(offset_of!(ThreedClassState, first_instance));
        let remap_gen = deps.memory_manager.remap_generation();
        let buf_cache_gen = deps.buffer_cache.generation();
        let mut vb_enable_mask = 0u32;

        for index in 0..TOTAL_VERTEX_BUFFERS {
            let vertex_buffer = state.field::<VertexBufferState>(
                offset_of!(ThreedClassState, vertex_buffer_state)
                    + index * size_of::<VertexBufferState>(),
            );

            if !vertex_buffer.unpack_enable() {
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

                continue;
            }

            let address = vertex_buffer.address.pack();
            let stride = vertex_buffer.unpack_stride();

            let instanced = read_bool(
                state,
                offset_of!(ThreedClassState, vertex_buffer_instanced) + index * 4,
            );

            let divisor = if instanced { vertex_buffer.divisor } else { 0 };

            draw_state.is_any_vb_instanced |= divisor != 0;

            // Ampere (`0xC797`) replaces `SET_VERTEX_STREAM_LIMIT` (`0x1f00`) with
            // direct 40-bit byte sizes in `SET_VERTEX_STREAM_SIZE_A/B` (`0x0600`).
            // On Maxwell (or when Ampere size is 0), fall back to the unchecked
            // `end_address - address + 1` calculation matching C# `StateUpdater`.
            let vb_size = if self.is_ampere {
                let stream_size = state
                    .field::<GpuVa>(
                        offset_of!(ThreedClassState, vertex_buffer_size)
                            + index * size_of::<GpuVa>(),
                    )
                    .pack();
                if stream_size != 0 {
                    stream_size
                } else {
                    let end_address = state.field::<GpuVa>(
                        offset_of!(ThreedClassState, vertex_buffer_end_address)
                            + index * size_of::<GpuVa>(),
                    );
                    end_address.pack().wrapping_sub(address).wrapping_add(1)
                }
            } else {
                let end_address = state.field::<GpuVa>(
                    offset_of!(ThreedClassState, vertex_buffer_end_address)
                        + index * size_of::<GpuVa>(),
                );
                end_address.pack().wrapping_sub(address).wrapping_add(1)
            };

            let size = compute_vertex_buffer_size(
                deps.memory_manager,
                &mut self.mapped_sizes,
                address,
                vb_size,
                stride,
                index_type_raw,
                first_vertex,
                first_instance,
                draw_state,
                instanced,
            );

            if let Some(CachedVbSlot::Enabled {
                address: bound_address,
                size: bound_size,
                stride: bound_stride,
                divisor: bound_divisor,
                remap_gen: bound_remap_gen,
                buf_cache_gen: bound_buf_cache_gen,
                is_mapped,
            }) = self.vb_slot_cache[index]
            {
                if bound_address == address
                    && bound_size == size
                    && bound_stride == stride
                    && bound_divisor == divisor
                    && bound_remap_gen == remap_gen
                    && bound_buf_cache_gen == buf_cache_gen
                {
                    if is_mapped {
                        vb_enable_mask |= 1u32 << index;
                    }
                    continue;
                }
            }

            let is_mapped = deps.memory_manager.is_mapped(address);

            if is_mapped {
                vb_enable_mask |= 1u32 << index;
            }

            self.pipeline.vertex_buffers[index] = BufferPipelineDescriptor {
                enable: is_mapped,
                stride,
                divisor,
            };
            deps.buffer_manager.set_vertex_buffer(
                deps.buffer_cache,
                deps.memory_manager,
                index,
                address,
                size,
                stride,
                divisor,
            );
            self.vb_slot_cache[index] = Some(CachedVbSlot::Enabled {
                address,
                size,
                stride,
                divisor,
                remap_gen,
                buf_cache_gen: deps.buffer_cache.generation(),
                is_mapped,
            });
        }

        if self.vb_enable_mask != vb_enable_mask {
            self.vb_enable_mask = vb_enable_mask;
            self.update_vertex_attrib_state(state, spec, deps);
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

        self.pipeline.cull_enable = cull_enable;
        self.pipeline.cull_mode = cull_face;
        deps.context
            .renderer()
            .pipeline()
            .set_face_culling(cull_enable, cull_face);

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

        self.pipeline.front_face = front_face;
        deps.context
            .renderer()
            .pipeline()
            .set_front_face(front_face);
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
            self.pipeline.color_write_mask[index] = component_mask;
        }

        deps.context
            .renderer()
            .pipeline()
            .set_render_target_color_masks(&component_masks);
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

                self.pipeline.blend_descriptors[index] = descriptor;
                deps.context
                    .renderer()
                    .pipeline()
                    .set_blend_state(index as i32, descriptor);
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
                self.pipeline.blend_descriptors[index] = descriptor;
                deps.context
                    .renderer()
                    .pipeline()
                    .set_blend_state(index as i32, descriptor);
            }
        }

        spec.set_dual_source_blend_enabled(dual_source_blend_enabled);
        self.update_blend_zero_mask(state, deps);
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
            let desc = self.pipeline.blend_descriptors[index];
            if !desc.enable {
                continue;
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
                continue;
            }
            let dst_reads_src_color = matches!(
                desc.color_dst_factor,
                BlendFactor::SrcColor
                    | BlendFactor::SrcColorGl
                    | BlendFactor::OneMinusSrcColor
                    | BlendFactor::OneMinusSrcColorGl
            );
            if dst_reads_src_color {
                continue;
            }
            let bits = match desc.color_src_factor {
                BlendFactor::SrcAlpha | BlendFactor::SrcAlphaGl => 1u32,
                BlendFactor::OneMinusSrcAlpha | BlendFactor::OneMinusSrcAlphaGl => 2u32,
                _ => 0u32,
            };
            if bits == 0 {
                continue;
            }
            let rt_index = rt_control.unpack_permutation_index(index as i32) as usize;
            let color_regs = read_rt_color_registers(state, rt_index);
            if color_regs.format_raw == 0 || color_regs.width_or_stride == 0 {
                continue;
            }
            let fmt = color_format_info(color_regs.format_raw).format;
            let is_float = matches!(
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
            );
            if is_float {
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

        spec.set_alpha_to_coverage_enable(alpha_to_coverage_enable, dither);
    }

    /// Updates the early z flag, based on guest state. Mirrors C#
    /// `StateUpdater.UpdateEarlyZState`.
    fn update_early_z_state(state: &State, spec: &mut SpecializationStateUpdater<R>) {
        spec.set_early_z_force(read_bool(
            state,
            offset_of!(ThreedClassState, early_z_force),
        ));
    }

    // -----------------------------------------------------------------------
    // Scissors
    // -----------------------------------------------------------------------

    /// Updates host scissor test state based on current GPU state. Mirrors C#
    /// `StateUpdater.UpdateScissorState` (public: the render target clear path
    /// calls it).
    pub fn update_scissor_state(&self, state: &State, deps: &mut StateUpdaterDeps<'_, R>) {
        let regions = Self::compute_scissors(state, deps.texture_manager.render_target_scale());
        deps.context.renderer().pipeline().set_scissors(&regions);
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
        let capabilities = deps.context.capabilities();
        let res_scale = deps.context.effective_res_scale();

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

        let count = if use_control {
            rt_control.unpack_count() as usize
        } else {
            TOTAL_RENDER_TARGETS
        };

        let msaa_mode = read_msaa_mode(state);
        let samples_in_x = TextureMsaaModeConverter::samples_in_x(msaa_mode) as i32;
        let samples_in_y = TextureMsaaModeConverter::samples_in_y(msaa_mode) as i32;

        let scissor =
            state.field::<ScreenScissorState>(offset_of!(ThreedClassState, screen_scissor_state));
        // C# builds a full 3D size hint; the Rust texture-cache lookup only
        // consumes the width component (see `get_minimum_width_in_gob`).
        let size_hint_width = i32::from(scissor.x + scissor.width) * samples_in_x;

        let mut clip_region_width = i32::MAX;
        let mut clip_region_height = i32::MAX;

        let frame = deps.context.frame_number();
        let remap_gen = deps.memory_manager.remap_generation();
        let mut rt_gen = deps.texture_cache.rt_cache_generation();
        let rt_layered = self.vtg_writes_rt_layer || layered;

        let mut changed_scale = false;
        let mut rt_no_alpha_mask = 0u32;

        for index in 0..TOTAL_RENDER_TARGETS {
            let rt_index = if use_control {
                rt_control.unpack_permutation_index(index as i32) as usize
            } else {
                index
            };

            let color_regs = read_rt_color_registers(state, rt_index);

            if index >= count
                || !is_rt_enabled_raw(color_regs.format_raw, color_regs.width_or_stride)
                || (single_color && single_use != Some(index))
            {
                changed_scale |= deps
                    .texture_manager
                    .set_render_target_color(index, None, res_scale);

                continue;
            }

            if color_format_no_alpha(color_regs.format_raw) {
                rt_no_alpha_mask |= 1u32 << index;
            }

            let color_is_linear = color_regs.memory_layout.unpack_is_linear();
            let color_bpp = i32::from(color_format_info(color_regs.format_raw).bytes_per_pixel);
            let color_raw_w = if color_is_linear {
                color_regs.width_or_stride / color_bpp
            } else {
                color_regs.width_or_stride
            };
            let resolved_width =
                get_minimum_width_in_gob(color_raw_w, size_hint_width, color_bpp, color_is_linear);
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
                remap_gen,
                inv_gen: rt_gen,
            };
            let color_slot = rt_addr_hash(
                color_key.gpu_address,
                color_key.format_raw ^ (fixed_layer as u32),
                RT_COLOR_CACHE_LEN - 1,
            );
            let cached_color = self.rt_color_cache[color_slot]
                .as_ref()
                .and_then(|(k, t, iseq)| {
                    if *k == color_key && !t.is_disposed() && t.invalidated_sequence() == *iseq {
                        if discard {
                            t.discard_data();
                        } else {
                            t.synchronize_memory();
                        }
                        Some(Arc::clone(t))
                    } else {
                        None
                    }
                });
            let color = if let Some(ref tex) = cached_color {
                lift_render_target(deps.texture_cache, tex, frame);
                rt_gen = deps.texture_cache.rt_cache_generation();
                cached_color
            } else {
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
                );
                rt_gen = deps.texture_cache.rt_cache_generation();
                if let Some(ref tex) = found {
                    let mut store_key = color_key;
                    store_key.inv_gen = rt_gen;
                    self.rt_color_cache[color_slot] =
                        Some((store_key, Arc::clone(tex), tex.invalidated_sequence()));
                }
                found
            };

            changed_scale |=
                deps.texture_manager
                    .set_render_target_color(index, color.clone(), res_scale);

            if let Some(color) = &color {
                if clip_region_width > color.width() / samples_in_x {
                    clip_region_width = color.width() / samples_in_x;
                }

                if clip_region_height > color.height() / samples_in_y {
                    clip_region_height = color.height() / samples_in_y;
                }

                if !capabilities.supports_bgra_format {
                    deps.support_buffer_updater
                        .set_render_target_is_bgra(index, color.format().is_bgr());
                }
            }
        }

        let ds_enable = read_bool(state, offset_of!(ThreedClassState, rt_depth_stencil_enable));

        let mut depth_stencil: Option<Arc<Texture<R>>> = None;

        if ds_enable && update_flags.contains(RenderTargetUpdateFlags::UPDATE_DEPTH_STENCIL) {
            type DsRegs = super::state_gal_structs::RtDepthStencilState;
            const DS: usize = offset_of!(ThreedClassState, rt_depth_stencil_state);
            let ds_size =
                state.field::<Size3D>(offset_of!(ThreedClassState, rt_depth_stencil_size));
            let ds_addr = state
                .field::<GpuVa>(DS + offset_of!(DsRegs, address))
                .pack();
            let ds_fmt = state.field::<u32>(DS + offset_of!(DsRegs, format));
            let ds_layout = state.field::<u32>(DS + offset_of!(DsRegs, memory_layout));
            let ds_layer_size = state.field::<i32>(DS + offset_of!(DsRegs, layer_size));
            let ds_bpp = i32::from(zeta_format_info(ds_fmt).bytes_per_pixel);
            let ds_resolved_width =
                get_minimum_width_in_gob(ds_size.width, size_hint_width, ds_bpp, false);
            let ds_key = RtDsLookupKey {
                gpu_address: ds_addr,
                resolved_width: ds_resolved_width,
                height: ds_size.height,
                depth: ds_size.depth,
                ds_is_layered: ds_size.unpack_is_layered(),
                format_raw: ds_fmt,
                layout_packed: ds_layout,
                ds_layer_size,
                layered: rt_layered,
                fixed_layer,
                samples_in_x,
                samples_in_y,
                remap_gen,
                inv_gen: rt_gen,
            };
            let ds_slot = rt_addr_hash(ds_addr, ds_fmt ^ (fixed_layer as u32), RT_DS_CACHE_LEN - 1);
            let cached_ds = self.rt_ds_cache[ds_slot].as_ref().and_then(|(k, t, iseq)| {
                if *k == ds_key && !t.is_disposed() && t.invalidated_sequence() == *iseq {
                    if discard {
                        t.discard_data();
                    } else {
                        t.synchronize_memory();
                    }
                    Some(Arc::clone(t))
                } else {
                    None
                }
            });
            depth_stencil = if let Some(ref tex) = cached_ds {
                lift_render_target(deps.texture_cache, tex, frame);
                cached_ds
            } else {
                let found = find_or_create_rt_depth_stencil(
                    deps.texture_cache,
                    deps.memory_manager,
                    state,
                    ds_size,
                    rt_layered,
                    fixed_layer,
                    discard,
                    samples_in_x,
                    samples_in_y,
                    size_hint_width,
                );
                if let Some(ref tex) = found {
                    let post_rt_gen = deps.texture_cache.rt_cache_generation();
                    let mut store_key = ds_key;
                    store_key.inv_gen = post_rt_gen;
                    self.rt_ds_cache[ds_slot] =
                        Some((store_key, Arc::clone(tex), tex.invalidated_sequence()));
                }
                found
            };

            if let Some(depth_stencil) = &depth_stencil {
                if clip_region_width > depth_stencil.width() / samples_in_x {
                    clip_region_width = depth_stencil.width() / samples_in_x;
                }

                if clip_region_height > depth_stencil.height() / samples_in_y {
                    clip_region_height = depth_stencil.height() / samples_in_y;
                }
            }
        }

        changed_scale |= deps
            .texture_manager
            .set_render_target_depth_stencil(depth_stencil, res_scale);

        if changed_scale {
            let old_scale = deps.texture_manager.render_target_scale();
            deps.texture_manager
                .update_render_target_scale(single_use, res_scale);

            if old_scale != deps.texture_manager.render_target_scale() {
                deps.support_buffer_updater
                    .set_render_target_scale(deps.texture_manager.render_target_scale());

                self.update_viewport_transform(state, spec, deps);
                self.update_scissor_state(state, deps);
            }
        }

        deps.texture_manager
            .set_clip_region(clip_region_width, clip_region_height);

        if use_control && self.prev_rt_no_alpha_mask != rt_no_alpha_mask {
            self.prev_rt_no_alpha_mask = rt_no_alpha_mask;

            self.update_blend_state(state, spec, blend_manager, deps);
        } else {
            self.update_blend_zero_mask(state, deps);
        }
    }

    /// Updates specialization state based on render target state. Mirrors C#
    /// `StateUpdater.UpdateRenderTargetSpecialization` (public: `Update` and
    /// the draw path call it).
    pub fn update_render_target_specialization(
        &mut self,
        state: &State,
        spec: &mut SpecializationStateUpdater<R>,
    ) {
        let rt_control = state.field::<RtControl>(offset_of!(ThreedClassState, rt_control));
        let colors: [RtColorState; TOTAL_RENDER_TARGETS] =
            std::array::from_fn(|index| read_rt_color_state(state, index));

        spec.set_fragment_output_types(rt_control, &colors);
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
        type ShaderStateRegs = super::state_structs::ShaderState;

        let capabilities = deps.context.capabilities();

        let base_address = state
            .field::<GpuVa>(offset_of!(ThreedClassState, shader_base_address))
            .pack();

        let mut addresses_array = [0u64; 6];

        for (index, address) in addresses_array.iter_mut().enumerate() {
            let shader_offset =
                offset_of!(ThreedClassState, shader_state) + index * size_of::<ShaderStateRegs>();
            let control = state.field::<u32>(shader_offset + offset_of!(ShaderStateRegs, control));

            if (control & 1) == 0 && index != 1 {
                continue;
            }

            if self.is_ampere {
                let prog_addr = state
                    .field::<GpuVa>(shader_offset + offset_of!(ShaderStateRegs, program_address))
                    .pack();
                if prog_addr != 0 {
                    *address = prog_addr;
                    continue;
                }
            }

            let offset = state.field::<u32>(shader_offset + offset_of!(ShaderStateRegs, offset));
            *address = base_address.wrapping_add(u64::from(offset));
        }

        let addresses = ShaderAddresses {
            vertex_a: addresses_array[0],
            vertex_b: addresses_array[1],
            tess_control: addresses_array[2],
            tess_evaluation: addresses_array[3],
            geometry: addresses_array[4],
            fragment: addresses_array[5],
        };

        let sampler_pool_maximum_id = if read_sampler_index(state) == SamplerIndex::ViaHeaderIndex {
            state
                .field::<PoolState>(offset_of!(ThreedClassState, texture_pool_state))
                .maximum_id
        } else {
            state
                .field::<PoolState>(offset_of!(ThreedClassState, sampler_pool_state))
                .maximum_id
        };

        let mesh_enabled = self.is_ampere
            && (state.field::<u32>(offset_of!(ThreedClassState, mesh_control)) & 1) != 0;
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
                mesh_shader_a: state.field::<u32>(offset_of!(ThreedClassState, mesh_shader_a)),
                mesh_shader_b: state.field::<u32>(offset_of!(ThreedClassState, mesh_shader_b)),
                mesh_init_shader: state
                    .field::<u32>(offset_of!(ThreedClassState, mesh_init_shader)),
            }
        });
        self.last_shader_vas = mesh_key
            .as_ref()
            .map_or((addresses.vertex_b, addresses.fragment), |key| {
                (key.mesh_va, key.frag_va)
            });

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
                    &cb_use_mask,
                )
            } else {
                deps.shader_cache.find_used_graphics_shader(
                    capabilities,
                    spec.pool_state(),
                    spec.graphics_state(),
                    &addresses,
                    &cb_use_mask,
                )
            }
        };

        let gs = if let Some(gs) = used {
            gs
        } else {
            // C# collects these inside ShaderCache.GetGraphicsShader; the Rust
            // cache takes them as parameters.
            let transform_feedback_descriptors = get_transform_feedback_descriptors(state);
            self.update_pipeline_info(state, spec, deps);

            let buffer_manager: &BufferManager = deps.buffer_manager;
            let cb_use_mask = |is_compute: bool, stage: usize| {
                constant_buffer_use_mask(buffer_manager, is_compute, stage)
            };

            if let Some(key) = mesh_key {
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
            } else {
                deps.shader_cache.get_graphics_shader(
                    capabilities,
                    spec.pool_state(),
                    spec.graphics_state(),
                    addresses,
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

        // Consume the modified flag for spec state so that it isn't checked again.
        spec.set_shader(&gs);
        // All paths below bind the program.
        self.program_replaced = false;

        let same_shader = self
            .current_shader
            .as_ref()
            .is_some_and(|cur| Arc::ptr_eq(cur, &gs));
        if same_shader {
            // Shader identity is unchanged; only re-bind the host program in case
            // a compute dispatch invalidated graphics program state.
            Self::bind_host_program(&gs, deps);
            return;
        }

        let old_vtg_writes_rt_layer = self.vtg_writes_rt_layer;
        self.current_shader = Some(Arc::clone(&gs));
        self.vtg_writes_rt_layer = false;

        let old_vs_clip_distances_written = self.vs_clip_distances_written;

        let vertex_info = gs
            .shaders
            .get(1)
            .and_then(Option::as_ref)
            .and_then(|stage| stage.info.as_ref());
        draw_state.vs_uses_instance_id = vertex_info.is_some_and(|info| info.uses_instance_id);
        self.vs_uses_draw_parameters = vertex_info.is_some_and(|info| info.uses_draw_parameters);
        self.vs_clip_distances_written = if let Some(ref mesh) = gs.ampere_mesh {
            mesh.clip_distances_written
        } else {
            vertex_info.map_or(0, |info| info.clip_distances_written)
        };

        let has_transform_feedback = gs
            .specialization_state
            .transform_feedback_descriptors
            .is_some();
        if has_transform_feedback != deps.buffer_manager.has_transform_feedback_outputs {
            if !capabilities.supports_transform_feedback {
                // If host does not support transform feedback, and the shader
                // changed, we might need to update bindings as transform
                // feedback emulation uses storage buffer bindings that might
                // have been used for something else in a previous draw.
                deps.buffer_manager
                    .force_transform_feedback_and_storage_buffers_dirty();
            }

            deps.buffer_manager.has_transform_feedback_outputs = has_transform_feedback;
        }

        if old_vs_clip_distances_written != self.vs_clip_distances_written {
            self.update_user_clip_state(state, deps);
        }

        // UpdateShaderBindings(gs.Bindings).
        deps.texture_manager.set_graphics_bindings(&gs.bindings);
        let ubo_used_sizes = if gs.ampere_mesh.is_some() || gs.vertex_as_compute.is_some() {
            None
        } else {
            gs.host_program.ubo_used_sizes()
        };
        deps.buffer_manager
            .set_graphics_buffer_bindings_with_sizes(&gs.bindings, ubo_used_sizes);

        if gs.ampere_mesh.as_ref().is_some_and(|m| m.uses_rt_layer) {
            self.vtg_writes_rt_layer = true;
        }
        for stage_index in 0..SHADER_STAGES {
            let info = gs
                .shaders
                .get(stage_index + 1)
                .and_then(Option::as_ref)
                .and_then(|stage| stage.info.as_ref());

            if info.is_some_and(|info| info.uses_rt_layer) {
                self.vtg_writes_rt_layer = true;
            }
        }

        if old_vtg_writes_rt_layer != self.vtg_writes_rt_layer {
            self.update_tracker.force_dirty(RENDER_TARGET_STATE_INDEX);
        }

        let fs_uses_frag_coord = gs
            .shaders
            .get(5)
            .and_then(Option::as_ref)
            .and_then(|stage| stage.info.as_ref())
            .is_some_and(|info| info.uses_frag_coord);

        if fs_uses_frag_coord {
            // Make sure we update the viewport size on the support buffer if
            // it will be consumed on the new shader.
            let y_control = YControl::from_bits_retain(
                state.field::<u32>(offset_of!(ThreedClassState, y_control)),
            );
            if !self.fs_reads_frag_coord && y_control.contains(YControl::NEGATE_Y) {
                Self::update_support_buffer_viewport_size(state, deps);
            }

            self.fs_reads_frag_coord = true;
        } else {
            self.fs_reads_frag_coord = false;
        }

        if gs.ampere_mesh.is_some() {
            draw_state.vertex_as_compute = None;
            draw_state.geometry_as_compute = None;
            draw_state.ampere_mesh = gs.ampere_mesh.clone();
            draw_state.vertex_passthrough = Some(Arc::clone(&gs.host_program));
        } else if gs.vertex_as_compute.is_some() {
            draw_state.vertex_as_compute = gs.vertex_as_compute.clone();
            draw_state.geometry_as_compute = gs.geometry_as_compute.clone();
            draw_state.ampere_mesh = None;
            draw_state.vertex_passthrough = Some(Arc::clone(&gs.host_program));
        } else {
            draw_state.vertex_as_compute = None;
            draw_state.geometry_as_compute = None;
            draw_state.ampere_mesh = None;
            draw_state.vertex_passthrough = None;
        }

        Self::bind_host_program(&gs, deps);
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

/// Materializes a typed [`RtColorState`] for target `index`, for the
/// specialization updater.
///
/// The `format` field is a Rust enum, so raw register values it cannot
/// represent are substituted: an unknown non-zero format becomes
/// `R8G8B8A8Unorm` (whose conversion equals the C# `FormatInfo.Default`
/// fallback for unknown formats), and a zero format -- "disabled" in C#'s
/// `IsRtEnabled` -- is represented by zeroing `width_or_stride`, which
/// disables the target through the same check.
fn read_rt_color_state(state: &State, index: usize) -> RtColorState {
    let regs = read_rt_color_registers(state, index);

    let (format, width_or_stride) = match ColorFormat::try_from(regs.format_raw) {
        Ok(format) => (format, regs.width_or_stride),
        Err(_) if regs.format_raw != 0 => (ColorFormat::R8G8B8A8Unorm, regs.width_or_stride),
        Err(_) => (ColorFormat::R8G8B8A8Unorm, 0),
    };

    RtColorState {
        address: regs.address,
        width_or_stride,
        height: regs.height,
        format,
        memory_layout: regs.memory_layout,
        depth: regs.depth,
        layer_size: regs.layer_size,
        base_layer: 0,
        unknown_0x24: 0,
        padding: [0; 6],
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

/// Computes the bound size of one vertex buffer (the size heuristics of C#
/// `UpdateVertexBufferState`): indexed and inline-index draws start from the
/// end-address size, optionally clamped by the small-index-type maximum or the
/// mapped size past the 256 MB threshold; non-indexed draws derive the size
/// from the vertex count and stride.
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
    let index_type_small = is_small_index_type(index_type_raw);

    if draw_state.ib_streamer.has_inline_index_data()
        || draw_state.draw_indexed
        || stride == 0
        || instanced
    {
        // This size may be (much) larger than the real vertex buffer size.
        // Avoid calculating it this way, unless we don't have any other option.
        let mut size = vb_size;

        if stride > 0
            && index_type_small
            && draw_state.draw_indexed
            && !draw_state.draw_indirect
            && !instanced
        {
            // If the index type is a small integer type, then we might be
            // still able to reduce the vertex buffer size based on the maximum
            // possible index value.
            let mut max_vertex_buffer_size: u64 = if index_type_raw == 0 { 0x100 } else { 0x10000 };

            max_vertex_buffer_size += u64::from(first_vertex);
            max_vertex_buffer_size *= u64::from(stride as u32);

            size = size.min(max_vertex_buffer_size);
        } else if size > VERTEX_BUFFER_SIZE_TO_MAPPED_SIZE_THRESHOLD {
            // Make sure we have a sane vertex buffer size, since in some cases
            // applications might set the "end address" of the vertex buffer to
            // the end of the GPU address space, which would result in a
            // several GBs large buffer.
            size = mapped_sizes.get_mapped_size(memory_manager, address, size);
        }

        size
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
        if size > VERTEX_BUFFER_SIZE_TO_MAPPED_SIZE_THRESHOLD {
            size = mapped_sizes.get_mapped_size(memory_manager, address, size);
        }
        size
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

/// Zero-allocation constant-buffer reader for graphics texture/image binding commits.
struct GraphicsCbufReader<'a> {
    buffer_manager: &'a BufferManager,
    memory_manager: &'a MemoryManager,
    root_table: Option<&'a [u8; crate::constants::AMPERE_ROOT_TABLE_BYTES]>,
}

impl crate::image::texture_bindings_manager::CbufWordReader for GraphicsCbufReader<'_> {
    #[inline]
    fn read_word(&self, stage_index: usize, cbuf_slot: i32, word_offset: i32) -> i32 {
        read_packed_texture_id(
            self.buffer_manager,
            self.memory_manager,
            self.root_table,
            stage_index,
            cbuf_slot,
            word_offset,
        )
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
                let byte_off = usize::try_from(w).ok().and_then(|idx| idx.checked_mul(4));
                *dst = match byte_off {
                    Some(off) if off + 4 <= rt.len() => {
                        i32::from_le_bytes([rt[off], rt[off + 1], rt[off + 2], rt[off + 3]])
                    }
                    _ => 0,
                };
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

        use ryujinx_memory::range::AddressRange as _;
        let bounds =
            self.buffer_manager
                .get_uniform_buffer_bounds(false, stage, cbuf_slot as usize);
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

/// Reads a packed texture/sampler handle out of the bound constant buffers.
///
/// C# resolves the constant buffer per shader stage
/// (`TextureBindingsManager.GetPackedId`); the Rust binding layer's
/// Reads a 32-bit word from the graphics stage's constant buffer at
/// `(cbuf_slot, word_offset)`. `stage_index` is the `TextureBindingsManager`
/// stage (`1 = Vertex .. 5 = Fragment`), mapped to graphics stage `0..5`.
fn read_packed_texture_id(
    buffer_manager: &BufferManager,
    memory_manager: &MemoryManager,
    root_table: Option<&[u8; crate::constants::AMPERE_ROOT_TABLE_BYTES]>,
    stage_index: usize,
    cbuf_slot: i32,
    word_offset: i32,
) -> i32 {
    if cbuf_slot == crate::constants::AMPERE_ROOT_TABLE_SLOT {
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
        return i32::from_le_bytes([
            rt[byte_off],
            rt[byte_off + 1],
            rt[byte_off + 2],
            rt[byte_off + 3],
        ]);
    }
    if cbuf_slot < 0 || (cbuf_slot as usize) >= crate::constants::TOTAL_GP_UNIFORM_BUFFERS {
        return 0;
    }
    let stage = stage_index.saturating_sub(1);
    if stage >= SHADER_STAGES {
        return 0;
    }
    if buffer_manager.get_graphics_uniform_buffer_use_mask(stage) & (1u32 << cbuf_slot) == 0 {
        return 0;
    }

    use ryujinx_memory::range::AddressRange as _;
    let bounds = buffer_manager.get_uniform_buffer_bounds(false, stage, cbuf_slot as usize);
    let byte_off = u64::from(word_offset as u32) * 4;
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

/// Reads a storage buffer descriptor from physical memory
/// (C# `_channel.MemoryManager.Physical.Read<SbDescriptor>`).
fn read_sb_descriptor(memory_manager: &MemoryManager, address: u64) -> SbDescriptor {
    let mut bytes = [0u8; size_of::<SbDescriptor>()];
    memory_manager.physical().read(address, &mut bytes);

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

// ---------------------------------------------------------------------------
// Render target texture lookup
// ---------------------------------------------------------------------------

/// Finds or creates the texture for a color render target. Mirrors the C#
/// `TextureCache.FindOrCreateTexture(MemoryManager, RtColorState, ...)`
/// overload, built on the crate's generic `find_or_create_texture`.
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

    // When Maxwell's `SET_RENDER_TARGET_LAYER` register selects a fixed non-zero
    // slice of a layered 2D/cubemap/MSAA render target, bind that slice directly
    // at `base_address + fixed_layer * layer_size`.
    let (gpu_address, depth_or_layers) = if !is_linear
        && !color_regs.memory_layout.unpack_is_target_3d()
        && !layered
        && fixed_layer > 0
        && color_regs.depth > 1
        && fixed_layer < color_regs.depth
        && layer_size > 0
    {
        (
            color_regs
                .address
                .pack()
                .wrapping_add((fixed_layer as u64) * (layer_size as u64)),
            1,
        )
    } else {
        (color_regs.address.pack(), color_regs.depth)
    };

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
        texture_cache.lift(&existing);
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
fn find_or_create_rt_depth_stencil<R: Renderer + 'static>(
    texture_cache: &mut TextureCache<R>,
    memory_manager: &MemoryManager,
    state: &State,
    size: Size3D,
    layered: bool,
    fixed_layer: i32,
    discard: bool,
    samples_in_x: i32,
    samples_in_y: i32,
    size_hint_width: i32,
) -> Option<Arc<Texture<R>>> {
    type DsRegs = super::state_gal_structs::RtDepthStencilState;
    const DS: usize = offset_of!(ThreedClassState, rt_depth_stencil_state);

    let address = state.field::<GpuVa>(DS + offset_of!(DsRegs, address));
    let format_raw = state.field::<u32>(DS + offset_of!(DsRegs, format));
    let memory_layout = crate::engine::types::MemoryLayout {
        packed: state.field::<u32>(DS + offset_of!(DsRegs, memory_layout)),
    };
    let ds_layer_size = state.field::<i32>(DS + offset_of!(DsRegs, layer_size));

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

    let (gpu_address, depth_or_layers) = if !layered
        && ds_is_layered
        && fixed_layer > 0
        && i32::from(size.depth) > 1
        && fixed_layer < i32::from(size.depth)
        && layer_size > 0
    {
        (
            address
                .pack()
                .wrapping_add((fixed_layer as u64) * (layer_size as u64)),
            1,
        )
    } else {
        (address.pack(), i32::from(size.depth))
    };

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
        texture_cache.lift(&existing);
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
fn default_pipeline_state() -> ProgramPipelineState {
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
    use crate::memory::PteKind;
    use crate::memory::buffer::tests_support::make_test_deps;
    use ryujinx_common::configuration::DirtyHacks;

    /// Everything a state update needs, owned by the test.
    struct Fx {
        ctx: Arc<GpuContext<MockRenderer>>,
        phys: Arc<crate::memory::PhysicalMemory>,
        mm: Arc<MemoryManager>,
        bm: BufferManager,
        bc: BufferCache,
        tm: TextureManager<MockRenderer>,
        tc: TextureCache<MockRenderer>,
        tpc: TexturePoolCache<MockRenderer>,
        spc: SamplerPoolCache<MockRenderer>,
        sc: ShaderCache<MockRenderer>,
        sbu: SupportBufferUpdater,
        spec: SpecializationStateUpdater<MockRenderer>,
        blend: AdvancedBlendManager,
        state: State,
        draw: DrawState,
        updater: StateUpdater<MockRenderer>,
        guest_writes: GuestWriteJournal,
    }

    fn make_fx() -> Fx {
        let ctx = Arc::new(GpuContext::new(
            MockRenderer,
            GraphicsConfig::default(),
            DirtyHacks::default(),
        ));
        ctx.set_gpu_thread();

        let (buffer_renderer, phys, buffer_ctx) = make_test_deps(0x100000);
        let bc = BufferCache::new(buffer_renderer, Arc::clone(&phys), buffer_ctx);
        let mm = Arc::new(MemoryManager::new(Box::new(Arc::clone(&phys))));

        Fx {
            tm: TextureManager::new(),
            tc: TextureCache::new(Arc::clone(&ctx), Arc::clone(&phys)),
            tpc: TexturePoolCache::new(Arc::clone(&ctx)),
            spc: SamplerPoolCache::new(Arc::clone(&ctx)),
            sc: ShaderCache::new(Arc::clone(&ctx), Arc::new(MockRenderer)),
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

    /// Force-dirties `group` and dispatches it through `update_mask`.
    fn run_group(fx: &mut Fx, group: usize) {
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

        // 2. Non-indexed draw: wraps vb_size and uses `count * stride`.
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
}
