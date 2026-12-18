// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Draw manager -- the 3D engine's draw orchestration.
//!
//! Mirrors C# `Ryujinx.Graphics.Gpu.Engine.Threed.DrawManager` in full: the
//! `DrawEnd`/`DrawBegin` register path, the small inline draws
//! (`DrawIndexBuffer*`/`DrawVertexArray*`), inline index buffer streaming,
//! instanced-draw deferral, the MME/HLE `Draw`/`DrawIndirect` entry points,
//! `DrawTexture`, and `Clear`.
//!
//! Design note: the C# class captures `GpuContext`, `GpuChannel`,
//! `DeviceStateWithShadow<ThreedClassState>`, `DrawState` and
//! `SpecializationStateUpdater` references at construction, and receives the
//! owning `ThreedClass` per call. The Rust port owns only the C# *private
//! fields* (deferral bookkeeping plus the [`VtgAsCompute`] instance) and
//! receives everything shared per call: the engine-owned objects arrive
//! bundled in [`EngineContext`] (the stand-in for the C# `ThreedClass engine`
//! parameter -- its methods mirror the `ThreedClass` methods the C# draw
//! manager calls back into), while the channel/context resources arrive in
//! [`StateUpdaterDeps`], exactly like the state updater itself.

use ryujinx_graphics_gal::enums::IndexType;
use ryujinx_graphics_gal::types::{BufferRange, ColorF, Extents2DF, Rectangle};
use ryujinx_graphics_gal::{Pipeline, PrimitiveTopology, Renderer};
use ryujinx_memory::range::MultiRange;

use core::mem::offset_of;

use crate::engine::conditional_render_enabled::ConditionalRenderEnabled;
use crate::engine::device_state_with_shadow::DeviceStateWithShadow;
use crate::engine::gpfifo::gpfifo_class::GPFifoClass;
use crate::engine::types::{GpuVa, PrimitiveType, PrimitiveTypeConverter, PrimitiveTypeOverride};
use crate::memory::{BufferStage, MemoryManager};
use crate::synchronization::HostSyncFlags;

use super::blender::advanced_blend_manager::AdvancedBlendManager;
use super::compute_draw::{ForcedDirtyState, VtgAsCompute};
use super::conditional_rendering;
use super::constant_buffer_updater::ConstantBufferUpdater;
use super::draw_state::DrawState;
use super::indirect_draw_type::IndirectDrawType;
use super::render_target_update_flags::RenderTargetUpdateFlags;
use super::specialization_state_updater::SpecializationStateUpdater;
use super::state_enums::{Condition, YControl};
use super::state_gal_structs::{IndexBufferState, RtDepthStencilState, StencilTestState};
use super::state_structs::{ScissorState, ScreenScissorState, VertexBufferDrawState};
use super::state_updater::{
    INDEX_BUFFER_STATE_INDEX, PRIMITIVE_RESTART_STATE_INDEX, RASTERIZER_STATE_INDEX,
    SCISSOR_STATE_INDEX, SHADER_STATE_INDEX, StateUpdater, StateUpdaterDeps, zeta_format_info,
};
use super::threed_class_state::ThreedClassState;

/// The 3D engine register file the draw manager reads from.
type State = DeviceStateWithShadow<ThreedClassState>;

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Minimum assumed index count for indirect draws (C#
/// `DrawManager.MinIndirectIndexCount`). Since the index buffer size for
/// indirect draws is unknown, a minimum and maximum are assumed for buffer
/// data update purposes.
const MIN_INDIRECT_INDEX_COUNT: i32 = 0x10000;
/// Maximum assumed index count for indirect draws (C#
/// `DrawManager.MaxIndirectIndexCount`).
const MAX_INDIRECT_INDEX_COUNT: i32 = 0x4000000;

/// Method (word) offset of `VertexBufferDrawState.First` (C#
/// `DrawManager.VertexBufferFirstMethodOffset`).
const VERTEX_BUFFER_FIRST_METHOD_OFFSET: i32 = 0x35d;
/// Method (word) offset of `IndexBufferCount` (C#
/// `DrawManager.IndexBufferCountMethodOffset`).
const INDEX_BUFFER_COUNT_METHOD_OFFSET: i32 = 0x5f8;

// ---------------------------------------------------------------------------
// EngineContext
// ---------------------------------------------------------------------------

/// The engine-owned state a draw operates on -- the Rust stand-in for the C#
/// `ThreedClass engine` parameter (plus the `_state`/`_drawState`/
/// `_currentSpecState` references the C# `DrawManager` captures at
/// construction). [`ThreeDClass`](super::threed_class::ThreeDClass) builds one
/// per dispatched register callback from disjoint borrows of its own fields.
pub struct EngineContext<'a, R: Renderer + 'static> {
    /// The 3D engine register file (C# `_state`).
    pub state: &'a mut DeviceStateWithShadow<ThreedClassState>,
    /// The per-draw state (C# `_drawState`).
    pub draw_state: &'a mut DrawState,
    /// The specialization state updater (C# `_currentSpecState`).
    pub spec: &'a mut SpecializationStateUpdater<R>,
    /// The advanced blend manager (consumed by state updates).
    pub blend_manager: &'a AdvancedBlendManager,
    /// The state updater (C# `engine.UpdateState`/`ForceStateDirty` target).
    pub state_updater: &'a mut StateUpdater<R>,
    /// The channel's GPFIFO class, for `UpdateState`'s `CreatePendingSyncs`
    /// (C# `ThreedClass._fifoClass`). `None` only where the reference is
    /// unreachable in the Rust ownership graph: during MME macro execution
    /// (`GPFifoClass::call_mme` holds the exclusive borrow) and in
    /// `PerformDeferredDraws` (whose C# path never touches the FIFO class).
    pub fifo_class: Option<&'a mut GPFifoClass>,
    /// The constant buffer updater, for `UpdateState`'s `FlushUboDirty`
    /// (C# `ThreedClass._cbUpdater`).
    pub cb_updater: &'a mut ConstantBufferUpdater,
}

impl<R: Renderer + 'static> EngineContext<'_, R>
where
    R::Program: 'static,
{
    /// Updates current host state for all registers modified since the last
    /// call. Mirrors C# `ThreedClass.UpdateState()`: create pending
    /// `WaitForIdle` syncs, flush queued UBO data, then run the state updater.
    pub fn update_state(&mut self, deps: &mut StateUpdaterDeps<'_, R>) {
        if let Some(fifo_class) = self.fifo_class.as_deref_mut() {
            // C# `GPFifoClass.CreatePendingSyncs`: the pending flag lives on
            // the FIFO class, the host sync is created through the context.
            if fifo_class.create_pending_syncs() {
                deps.context.create_host_sync_if_needed(HostSyncFlags::NONE);
            }
        }
        {
            let StateUpdaterDeps {
                memory_manager,
                buffer_cache,
                ..
            } = &mut *deps;
            self.cb_updater
                .flush_ubo_dirty(memory_manager, buffer_cache);
        }
        self.state_updater.update(
            self.state,
            self.draw_state,
            self.spec,
            self.blend_manager,
            deps,
        );
    }

    /// Updates host state for the state groups selected by `mask`. Mirrors C#
    /// `ThreedClass.UpdateState(ulong mask)`.
    pub fn update_state_mask(&mut self, mask: u64, deps: &mut StateUpdaterDeps<'_, R>) {
        self.state_updater.update_mask(
            mask,
            self.state,
            self.draw_state,
            self.spec,
            self.blend_manager,
            deps,
        );
    }

    /// Updates render targets based on current render target state. Mirrors
    /// C# `ThreedClass.UpdateRenderTargetState(flags, singleUse)` (the C#
    /// `singleUse: -1` is `None` here).
    pub fn update_render_target_state(
        &mut self,
        deps: &mut StateUpdaterDeps<'_, R>,
        update_flags: RenderTargetUpdateFlags,
        single_use: Option<usize>,
    ) {
        self.state_updater.update_render_target_state(
            self.state,
            self.spec,
            self.blend_manager,
            deps,
            update_flags,
            single_use,
        );
    }

    /// Updates the host scissor state. Mirrors C#
    /// `ThreedClass.UpdateScissorState`.
    pub fn update_scissor_state(&mut self, deps: &mut StateUpdaterDeps<'_, R>) {
        self.state_updater.update_scissor_state(self.state, deps);
    }

    /// Marks the register at `offset` dirty, forcing the associated state
    /// group to update on the next draw. Mirrors C#
    /// `ThreedClass.ForceStateDirty(int offset)`.
    pub fn force_state_dirty(&mut self, offset: i32) {
        self.state_updater.set_dirty(offset);
    }
}

// ---------------------------------------------------------------------------
// Register-file readers
// ---------------------------------------------------------------------------

/// Evaluates the conditional rendering registers. Mirrors the C#
/// `ConditionalRendering.GetRenderEnable(context, memoryManager,
/// _state.State.RenderEnableAddress, _state.State.RenderEnableCondition)`
/// call, including the C# default arm (an unknown raw condition value logs a
/// warning and renders).
fn get_render_enable<P: Pipeline>(
    pipeline: &P,
    state: &State,
    memory_manager: &MemoryManager,
) -> ConditionalRenderEnabled {
    let address = state.field::<GpuVa>(offset_of!(ThreedClassState, render_enable_address));
    let raw = state.field::<u32>(offset_of!(ThreedClassState, render_enable_condition));

    let condition = match raw {
        0 => Condition::Never,
        1 => Condition::Always,
        2 => Condition::ResultNonZero,
        3 => Condition::Equal,
        4 => Condition::NotEqual,
        _ => {
            tracing::warn!(target: "gpu", "Invalid conditional render condition \"{raw}\".");
            return ConditionalRenderEnabled::True;
        }
    };

    conditional_rendering::get_render_enable_with_pipeline(
        pipeline,
        memory_manager,
        address,
        condition,
    )
}

/// Converts a raw `PrimitiveType` register value to a host topology, matching
/// the C# open-enum cast + `Convert()` switch (unknown values fall back to
/// `Triangles`).
fn primitive_type_topology(raw: u32) -> PrimitiveTopology {
    let ty = match raw {
        0 => PrimitiveType::Points,
        1 => PrimitiveType::Lines,
        2 => PrimitiveType::LineLoop,
        3 => PrimitiveType::LineStrip,
        4 => PrimitiveType::Triangles,
        5 => PrimitiveType::TriangleStrip,
        6 => PrimitiveType::TriangleFan,
        7 => PrimitiveType::Quads,
        8 => PrimitiveType::QuadStrip,
        9 => PrimitiveType::Polygon,
        10 => PrimitiveType::LinesAdjacency,
        11 => PrimitiveType::LineStripAdjacency,
        12 => PrimitiveType::TrianglesAdjacency,
        13 => PrimitiveType::TriangleStripAdjacency,
        14 => PrimitiveType::Patches,
        _ => return PrimitiveTopology::Triangles,
    };
    PrimitiveTypeConverter::convert(ty)
}

/// Converts a raw `PrimitiveTypeOverride` register value to a host topology,
/// matching the C# open-enum cast + `Convert()` switch (unknown values fall
/// back to `Triangles`).
fn primitive_type_override_topology(raw: u32) -> PrimitiveTopology {
    let ty = match raw {
        1 => PrimitiveTypeOverride::Points,
        2 => PrimitiveTypeOverride::Lines,
        3 => PrimitiveTypeOverride::LineStrip,
        4 => PrimitiveTypeOverride::Triangles,
        5 => PrimitiveTypeOverride::TriangleStrip,
        0x1015 => PrimitiveTypeOverride::TriangleFan,
        10 => PrimitiveTypeOverride::LinesAdjacency,
        11 => PrimitiveTypeOverride::LineStripAdjacency,
        12 => PrimitiveTypeOverride::TrianglesAdjacency,
        13 => PrimitiveTypeOverride::TriangleStripAdjacency,
        14 => PrimitiveTypeOverride::Patches,
        _ => return PrimitiveTopology::Triangles,
    };
    PrimitiveTypeConverter::convert_override(ty)
}

/// Reads `_state.State.FirstVertex` (C# direct field read).
fn read_first_vertex(state: &State) -> i32 {
    state.field::<u32>(offset_of!(ThreedClassState, first_vertex)) as i32
}

/// Reads `_state.State.FirstInstance` (C# direct field read).
fn read_first_instance(state: &State) -> i32 {
    state.field::<u32>(offset_of!(ThreedClassState, first_instance)) as i32
}

/// Reads `_state.State.StencilTestState.FrontMask` (C# direct field read).
fn read_stencil_front_mask(state: &State) -> i32 {
    state.field::<i32>(
        offset_of!(ThreedClassState, stencil_test_state) + offset_of!(StencilTestState, front_mask),
    )
}

/// Computes the render-target update flags for a clear -- the C#
/// `DrawManager.Clear` block from `updateFlags = SingleColor` through the
/// full-clear (`DiscardClip`) detection.
fn compute_clear_update_flags(
    state: &State,
    argument: i32,
    layer_count: i32,
) -> RenderTargetUpdateFlags {
    let clear_depth = (argument & 1) != 0;
    let clear_stencil = (argument & 2) != 0;
    let component_mask = ((argument >> 2) & 0xf) as u32;
    let layer = (argument >> 10) & 0x3ff;

    let mut update_flags = RenderTargetUpdateFlags::SINGLE_COLOR;

    if layer != 0 || layer_count > 1 {
        update_flags |= RenderTargetUpdateFlags::LAYERED;
    }

    let clear_ds = clear_depth || clear_stencil;

    if clear_ds {
        update_flags |= RenderTargetUpdateFlags::UPDATE_DEPTH_STENCIL;
    }

    let screen_scissor =
        state.field::<ScreenScissorState>(offset_of!(ThreedClassState, screen_scissor_state));
    let scissor0 = state.field::<ScissorState>(offset_of!(ThreedClassState, scissor_state));

    let clear_flags = state.field::<u32>(offset_of!(ThreedClassState, clear_flags));
    let clear_affected_by_stencil_mask = (clear_flags & 1) != 0;
    let clear_affected_by_scissor = (clear_flags & 0x100) != 0;

    if clear_ds || component_mask == 15 {
        // A full clear if scissor is disabled, or it matches the screen
        // scissor state.
        let mut full_clear = screen_scissor.x == 0 && screen_scissor.y == 0;

        if full_clear && clear_affected_by_scissor && bool::from(scissor0.enable) {
            full_clear = i32::from(scissor0.x1) == i32::from(screen_scissor.x)
                && i32::from(scissor0.y1) == i32::from(screen_scissor.y)
                && i32::from(scissor0.x2)
                    >= i32::from(screen_scissor.x) + i32::from(screen_scissor.width)
                && i32::from(scissor0.y2)
                    >= i32::from(screen_scissor.y) + i32::from(screen_scissor.height);
        }

        if full_clear && clear_ds {
            // Must clear all aspects of the depth-stencil format.
            let ds_format_raw = state.field::<u32>(
                offset_of!(ThreedClassState, rt_depth_stencil_state)
                    + offset_of!(RtDepthStencilState, format),
            );
            let ds_format = zeta_format_info(ds_format_raw);

            let has_depth = ds_format.format.has_depth();
            let has_stencil = ds_format.format.has_stencil();

            // The C# `if`/`else if` pair both demote to a partial clear;
            // folded into one condition here (identical semantics).
            let stencil_partial = has_stencil
                && (!clear_stencil
                    || (clear_affected_by_stencil_mask && read_stencil_front_mask(state) != 0xff));
            let depth_partial = has_depth && !clear_depth;

            if stencil_partial || depth_partial {
                full_clear = false;
            }
        }

        if full_clear {
            update_flags |= RenderTargetUpdateFlags::DISCARD_CLIP;
        }
    }

    update_flags
}

// ---------------------------------------------------------------------------
// DrawManager
// ---------------------------------------------------------------------------

/// Draw manager. Mirrors C# `DrawManager` (see the module docs for the
/// per-call dependency mapping).
pub struct DrawManager<R: Renderer + 'static> {
    /// Vertex/tessellation/geometry-as-compute draw fallback
    /// (C# `_vtgAsCompute`).
    vtg_as_compute: VtgAsCompute<R>,
    /// Whether the host primitive topology has been set (C# `_topologySet`).
    topology_set: bool,

    /// Whether an instanced draw is deferred (C# `_instancedDrawPending`).
    instanced_draw_pending: bool,
    /// Whether the deferred draw is indexed (C# `_instancedIndexed`).
    instanced_indexed: bool,
    /// Whether the deferred draw uses an inline index buffer
    /// (C# `_instancedIndexedInline`).
    instanced_indexed_inline: bool,

    /// Deferred draw's first index (C# `_instancedFirstIndex`).
    instanced_first_index: i32,
    /// Deferred draw's first vertex (C# `_instancedFirstVertex`).
    instanced_first_vertex: i32,
    /// Deferred draw's first instance (C# `_instancedFirstInstance`).
    instanced_first_instance: i32,
    /// Deferred draw's index count (C# `_instancedIndexCount`).
    instanced_index_count: i32,
    /// Deferred non-indexed draw's first vertex (C# `_instancedDrawStateFirst`).
    instanced_draw_state_first: i32,
    /// Deferred non-indexed draw's vertex count (C# `_instancedDrawStateCount`).
    instanced_draw_state_count: i32,

    /// Current instance index (C# `_instanceIndex`).
    instance_index: i32,
}

impl<R: Renderer + 'static> Default for DrawManager<R> {
    fn default() -> Self {
        Self::new()
    }
}

impl<R: Renderer + 'static> DrawManager<R>
where
    R::Program: 'static,
{
    /// Creates a new instance of the draw manager. Mirrors the C# constructor
    /// (the shared references it captures are threaded per call instead; see
    /// the module docs).
    #[must_use]
    pub fn new() -> Self {
        Self {
            vtg_as_compute: VtgAsCompute::new(),
            topology_set: false,
            instanced_draw_pending: false,
            instanced_indexed: false,
            instanced_indexed_inline: false,
            instanced_first_index: 0,
            instanced_first_vertex: 0,
            instanced_first_instance: 0,
            instanced_index_count: 0,
            instanced_draw_state_first: 0,
            instanced_draw_state_count: 0,
            instance_index: 0,
        }
    }

    /// Marks the entire state as dirty, forcing a full host state update
    /// before the next draw. Mirrors C# `DrawManager.ForceStateDirty`.
    pub const fn force_state_dirty(&mut self) {
        self.topology_set = false;
    }

    /// Pushes four 8-bit index buffer elements. Mirrors C#
    /// `DrawManager.VbElementU8`.
    pub fn vb_element_u8(
        &mut self,
        engine: &mut EngineContext<'_, R>,
        deps: &mut StateUpdaterDeps<'_, R>,
        argument: i32,
    ) {
        engine
            .draw_state
            .ib_streamer
            .vb_element_u8(deps.context.renderer(), argument);
    }

    /// Pushes two 16-bit index buffer elements. Mirrors C#
    /// `DrawManager.VbElementU16`.
    pub fn vb_element_u16(
        &mut self,
        engine: &mut EngineContext<'_, R>,
        deps: &mut StateUpdaterDeps<'_, R>,
        argument: i32,
    ) {
        engine
            .draw_state
            .ib_streamer
            .vb_element_u16(deps.context.renderer(), argument);
    }

    /// Pushes one 32-bit index buffer element. Mirrors C#
    /// `DrawManager.VbElementU32`.
    pub fn vb_element_u32(
        &mut self,
        engine: &mut EngineContext<'_, R>,
        deps: &mut StateUpdaterDeps<'_, R>,
        argument: i32,
    ) {
        engine
            .draw_state
            .ib_streamer
            .vb_element_u32(deps.context.renderer(), argument);
    }

    /// Finishes the draw call: draws geometry on the bound buffers based on
    /// the current GPU state. Mirrors C# `DrawManager.DrawEnd(engine,
    /// argument)`.
    pub fn draw_end(
        &mut self,
        engine: &mut EngineContext<'_, R>,
        deps: &mut StateUpdaterDeps<'_, R>,
        _argument: i32,
    ) {
        engine.draw_state.draw_uses_engine_state = true;

        let first_index = engine.state.field::<i32>(
            offset_of!(ThreedClassState, index_buffer_state) + offset_of!(IndexBufferState, first),
        );
        let index_count = engine
            .state
            .field::<u32>(offset_of!(ThreedClassState, index_buffer_count))
            as i32;
        let draw_state = engine
            .state
            .field::<VertexBufferDrawState>(offset_of!(ThreedClassState, vertex_buffer_draw_state));

        self.draw_end_params(
            engine,
            deps,
            first_index,
            index_count,
            draw_state.first,
            draw_state.count,
        );
    }

    /// Finishes the draw call with explicit index/vertex parameters. Mirrors
    /// the private C# `DrawManager.DrawEnd(engine, firstIndex, indexCount,
    /// drawFirstVertex, drawVertexCount)`.
    fn draw_end_params(
        &mut self,
        engine: &mut EngineContext<'_, R>,
        deps: &mut StateUpdaterDeps<'_, R>,
        first_index: i32,
        index_count: i32,
        draw_first_vertex: i32,
        draw_vertex_count: i32,
    ) {
        let render_enable = get_render_enable(
            deps.context.renderer().pipeline(),
            engine.state,
            deps.memory_manager,
        );

        if render_enable == ConditionalRenderEnabled::False || self.instanced_draw_pending {
            if render_enable == ConditionalRenderEnabled::False {
                self.perform_deferred_draws(engine, deps);
            }

            engine.draw_state.draw_indexed = false;

            if render_enable == ConditionalRenderEnabled::Host {
                deps.context
                    .renderer()
                    .pipeline()
                    .end_host_conditional_rendering();
            }

            return;
        }

        engine.draw_state.first_index = first_index;
        engine.draw_state.index_count = index_count;
        engine.draw_state.draw_first_vertex = draw_first_vertex;
        engine.draw_state.draw_vertex_count = draw_vertex_count;
        engine.spec.set_has_constant_buffer_draw_parameters(false);

        engine.update_state(deps);

        let instanced =
            engine.draw_state.vs_uses_instance_id || engine.draw_state.is_any_vb_instanced;

        if instanced {
            self.instanced_draw_pending = true;

            let ib_count = engine.draw_state.ib_streamer.inline_index_count();

            self.instanced_indexed = engine.draw_state.draw_indexed;
            self.instanced_indexed_inline = ib_count != 0;

            self.instanced_first_index = first_index;
            self.instanced_first_vertex = read_first_vertex(engine.state);
            self.instanced_first_instance = read_first_instance(engine.state);

            self.instanced_index_count = if ib_count != 0 { ib_count } else { index_count };

            self.instanced_draw_state_first = draw_first_vertex;
            self.instanced_draw_state_count = draw_vertex_count;

            engine.draw_state.draw_indexed = false;

            if render_enable == ConditionalRenderEnabled::Host {
                deps.context
                    .renderer()
                    .pipeline()
                    .end_host_conditional_rendering();
            }

            return;
        }

        let first_instance = read_first_instance(engine.state);

        let inline_index_count = engine
            .draw_state
            .ib_streamer
            .get_and_reset_inline_index_count(deps.context.renderer());

        if inline_index_count != 0 {
            let first_vertex = read_first_vertex(engine.state);

            let br = BufferRange::new(
                engine.draw_state.ib_streamer.get_inline_index_buffer(),
                0,
                inline_index_count * 4,
            );

            deps.buffer_manager.set_index_buffer_range(
                deps.context.renderer().pipeline(),
                br,
                IndexType::UInt,
            );

            self.draw_impl(
                engine,
                deps,
                inline_index_count,
                1,
                first_index,
                first_vertex,
                first_instance,
                true,
            );
        } else if engine.draw_state.draw_indexed {
            let first_vertex = read_first_vertex(engine.state);

            self.draw_impl(
                engine,
                deps,
                index_count,
                1,
                first_index,
                first_vertex,
                first_instance,
                true,
            );
        } else {
            self.draw_impl(
                engine,
                deps,
                draw_vertex_count,
                1,
                0,
                draw_first_vertex,
                first_instance,
                false,
            );
        }

        engine.draw_state.draw_indexed = false;

        if render_enable == ConditionalRenderEnabled::Host {
            deps.context
                .renderer()
                .pipeline()
                .end_host_conditional_rendering();
        }
    }

    /// Starts a draw: sets the primitive type and instanced draw parameters.
    /// Mirrors C# `DrawManager.DrawBegin(engine, argument)`.
    pub fn draw_begin(
        &mut self,
        engine: &mut EngineContext<'_, R>,
        deps: &mut StateUpdaterDeps<'_, R>,
        argument: i32,
    ) {
        let increment_instance = (argument & (1 << 26)) != 0;
        let reset_instance = (argument & (1 << 27)) == 0;

        let type_raw = (argument & 0xffff) as u32;
        self.draw_begin_inner(engine, deps, increment_instance, reset_instance, type_raw);
    }

    /// Starts a draw with unpacked instance flags. Mirrors the private C#
    /// `DrawManager.DrawBegin(engine, incrementInstance, resetInstance,
    /// primitiveType)`; `primitive_type_raw` is the open C# `PrimitiveType`
    /// cast.
    fn draw_begin_inner(
        &mut self,
        engine: &mut EngineContext<'_, R>,
        deps: &mut StateUpdaterDeps<'_, R>,
        increment_instance: bool,
        reset_instance: bool,
        primitive_type_raw: u32,
    ) {
        if increment_instance {
            self.instance_index += 1;
        } else if reset_instance {
            self.perform_deferred_draws(engine, deps);

            self.instance_index = 0;
        }

        let override_enable = engine
            .state
            .field::<u32>(offset_of!(ThreedClassState, primitive_type_override_enable))
            & 1
            != 0;

        let topology = if override_enable {
            let override_raw = engine
                .state
                .field::<u32>(offset_of!(ThreedClassState, primitive_type_override));
            primitive_type_override_topology(override_raw)
        } else {
            primitive_type_topology(primitive_type_raw)
        };

        self.update_topology(engine, deps, topology);
    }

    /// Updates the current primitive topology if needed. Mirrors C#
    /// `DrawManager.UpdateTopology`.
    fn update_topology(
        &mut self,
        engine: &mut EngineContext<'_, R>,
        deps: &mut StateUpdaterDeps<'_, R>,
        topology: PrimitiveTopology,
    ) {
        if engine.draw_state.topology != topology || !self.topology_set {
            deps.context
                .renderer()
                .pipeline()
                .set_primitive_topology(topology);
            engine.spec.set_topology(topology);
            engine.draw_state.topology = topology;
            self.topology_set = true;
        }
    }

    /// Sets the index buffer count, marking the next draw as indexed. Mirrors
    /// C# `DrawManager.SetIndexBufferCount` (the argument is unused there
    /// too).
    pub fn set_index_buffer_count(
        &mut self,
        engine: &mut EngineContext<'_, R>,
        _deps: &mut StateUpdaterDeps<'_, R>,
        _argument: i32,
    ) {
        engine.draw_state.draw_indexed = true;
    }

    /// Performs an indexed draw with 8-bit index buffer elements. Mirrors C#
    /// `DrawManager.DrawIndexBuffer8BeginEndInstanceFirst`.
    pub fn draw_index_buffer_8_begin_end_instance_first(
        &mut self,
        engine: &mut EngineContext<'_, R>,
        deps: &mut StateUpdaterDeps<'_, R>,
        argument: i32,
    ) {
        self.draw_index_buffer_begin_end_instance(engine, deps, argument, false);
    }

    /// Performs an indexed draw with 16-bit index buffer elements. Mirrors C#
    /// `DrawManager.DrawIndexBuffer16BeginEndInstanceFirst`.
    pub fn draw_index_buffer_16_begin_end_instance_first(
        &mut self,
        engine: &mut EngineContext<'_, R>,
        deps: &mut StateUpdaterDeps<'_, R>,
        argument: i32,
    ) {
        self.draw_index_buffer_begin_end_instance(engine, deps, argument, false);
    }

    /// Performs an indexed draw with 32-bit index buffer elements. Mirrors C#
    /// `DrawManager.DrawIndexBuffer32BeginEndInstanceFirst`.
    pub fn draw_index_buffer_32_begin_end_instance_first(
        &mut self,
        engine: &mut EngineContext<'_, R>,
        deps: &mut StateUpdaterDeps<'_, R>,
        argument: i32,
    ) {
        self.draw_index_buffer_begin_end_instance(engine, deps, argument, false);
    }

    /// Performs an indexed draw with 8-bit index buffer elements, while also
    /// pre-incrementing the current instance value. Mirrors C#
    /// `DrawManager.DrawIndexBuffer8BeginEndInstanceSubsequent`.
    pub fn draw_index_buffer_8_begin_end_instance_subsequent(
        &mut self,
        engine: &mut EngineContext<'_, R>,
        deps: &mut StateUpdaterDeps<'_, R>,
        argument: i32,
    ) {
        self.draw_index_buffer_begin_end_instance(engine, deps, argument, true);
    }

    /// Performs an indexed draw with 16-bit index buffer elements, while also
    /// pre-incrementing the current instance value. Mirrors C#
    /// `DrawManager.DrawIndexBuffer16BeginEndInstanceSubsequent`.
    pub fn draw_index_buffer_16_begin_end_instance_subsequent(
        &mut self,
        engine: &mut EngineContext<'_, R>,
        deps: &mut StateUpdaterDeps<'_, R>,
        argument: i32,
    ) {
        self.draw_index_buffer_begin_end_instance(engine, deps, argument, true);
    }

    /// Performs an indexed draw with 32-bit index buffer elements, while also
    /// pre-incrementing the current instance value. Mirrors C#
    /// `DrawManager.DrawIndexBuffer32BeginEndInstanceSubsequent`.
    pub fn draw_index_buffer_32_begin_end_instance_subsequent(
        &mut self,
        engine: &mut EngineContext<'_, R>,
        deps: &mut StateUpdaterDeps<'_, R>,
        argument: i32,
    ) {
        self.draw_index_buffer_begin_end_instance(engine, deps, argument, true);
    }

    /// Performs an indexed draw with a low number of index buffer elements.
    /// Mirrors the private C# `DrawManager.DrawIndexBufferBeginEndInstance`,
    /// including the bit-exact argument unpack (topology in bits 28-31, first
    /// index in bits 0-15, index count in bits 16-27).
    fn draw_index_buffer_begin_end_instance(
        &mut self,
        engine: &mut EngineContext<'_, R>,
        deps: &mut StateUpdaterDeps<'_, R>,
        argument: i32,
        instanced: bool,
    ) {
        self.draw_begin_inner(
            engine,
            deps,
            instanced,
            !instanced,
            ((argument >> 28) & 0xf) as u32,
        );

        let first_index = argument & 0xffff;
        let index_count = (argument >> 16) & 0xfff;

        let old_draw_indexed = engine.draw_state.draw_indexed;

        engine.draw_state.draw_indexed = true;
        engine.draw_state.draw_uses_engine_state = false;
        engine.force_state_dirty(INDEX_BUFFER_COUNT_METHOD_OFFSET * 4);

        self.draw_end_params(engine, deps, first_index, index_count, 0, 0);

        engine.draw_state.draw_indexed = old_draw_indexed;
    }

    /// Performs a non-indexed draw with the specified topology, index and
    /// count. Mirrors C# `DrawManager.DrawVertexArrayBeginEndInstanceFirst`.
    pub fn draw_vertex_array_begin_end_instance_first(
        &mut self,
        engine: &mut EngineContext<'_, R>,
        deps: &mut StateUpdaterDeps<'_, R>,
        argument: i32,
    ) {
        self.draw_vertex_array_begin_end_instance(engine, deps, argument, false);
    }

    /// Performs a non-indexed draw with the specified topology, index and
    /// count, while incrementing the current instance. Mirrors C#
    /// `DrawManager.DrawVertexArrayBeginEndInstanceSubsequent`.
    pub fn draw_vertex_array_begin_end_instance_subsequent(
        &mut self,
        engine: &mut EngineContext<'_, R>,
        deps: &mut StateUpdaterDeps<'_, R>,
        argument: i32,
    ) {
        self.draw_vertex_array_begin_end_instance(engine, deps, argument, true);
    }

    /// Performs a non-indexed draw with a low vertex count. Mirrors the
    /// private C# `DrawManager.DrawVertexArrayBeginEndInstance` (topology in
    /// bits 28-31, first vertex in bits 0-15, vertex count in bits 16-27).
    fn draw_vertex_array_begin_end_instance(
        &mut self,
        engine: &mut EngineContext<'_, R>,
        deps: &mut StateUpdaterDeps<'_, R>,
        argument: i32,
        instanced: bool,
    ) {
        self.draw_begin_inner(
            engine,
            deps,
            instanced,
            !instanced,
            ((argument >> 28) & 0xf) as u32,
        );

        let first_vertex = argument & 0xffff;
        let vertex_count = (argument >> 16) & 0xfff;

        let old_draw_indexed = engine.draw_state.draw_indexed;

        engine.draw_state.draw_indexed = false;
        engine.draw_state.draw_uses_engine_state = false;
        engine.force_state_dirty(VERTEX_BUFFER_FIRST_METHOD_OFFSET * 4);

        self.draw_end_params(engine, deps, 0, 0, first_vertex, vertex_count);

        engine.draw_state.draw_indexed = old_draw_indexed;
    }

    /// Performs a texture draw with a source texture and sampler ID, along
    /// with source and destination coordinates and sizes. Mirrors C#
    /// `DrawManager.DrawTexture` (including the 1/4096 fixed-point unpack and
    /// the `DuDx`/`DvDy` 32.32 fixed-point scale).
    pub fn draw_texture(
        &mut self,
        engine: &mut EngineContext<'_, R>,
        deps: &mut StateUpdaterDeps<'_, R>,
        _argument: i32,
    ) {
        fn fixed_to_float(fixed_value: i32) -> f32 {
            fixed_value as f32 * (1.0 / 4096.0)
        }

        let state = &*engine.state;

        let mut dst_x0 =
            fixed_to_float(state.field::<i32>(offset_of!(ThreedClassState, draw_texture_dst_x)));
        let mut dst_y0 =
            fixed_to_float(state.field::<i32>(offset_of!(ThreedClassState, draw_texture_dst_y)));
        let dst_width = fixed_to_float(
            state.field::<i32>(offset_of!(ThreedClassState, draw_texture_dst_width)),
        );
        let dst_height = fixed_to_float(
            state.field::<i32>(offset_of!(ThreedClassState, draw_texture_dst_height)),
        );

        // TODO (C#): Confirm behaviour on hardware. When this is active, the
        // origin appears to be on the bottom.
        let y_control = state.field::<u32>(offset_of!(ThreedClassState, y_control));
        if y_control & YControl::NEGATE_Y.bits() != 0 {
            dst_y0 -= dst_height;
        }

        let mut dst_x1 = dst_x0 + dst_width;
        let mut dst_y1 = dst_y0 + dst_height;

        let mut src_x0 =
            fixed_to_float(state.field::<i32>(offset_of!(ThreedClassState, draw_texture_src_x)));
        let mut src_y0 =
            fixed_to_float(state.field::<i32>(offset_of!(ThreedClassState, draw_texture_src_y)));

        let du_dx = state.field::<i64>(offset_of!(ThreedClassState, draw_texture_du_dx));
        let dv_dy = state.field::<i64>(offset_of!(ThreedClassState, draw_texture_dv_dy));

        // C#: `(float)DuDx / (1UL << 32)` -- a 32.32 fixed-point scale.
        // `suboptimal_flops` wants `mul_add`, but a fused multiply-add rounds
        // once where the C# `a * b + c` rounds twice; keep the C# arithmetic
        // bit-exact.
        #[allow(clippy::suboptimal_flops)]
        let mut src_x1 = (du_dx as f32 / (1u64 << 32) as f32) * dst_width + src_x0;
        #[allow(clippy::suboptimal_flops)]
        let mut src_y1 = (dv_dy as f32 / (1u64 << 32) as f32) * dst_height + src_y0;

        let texture_id = state.field::<i32>(offset_of!(ThreedClassState, draw_texture_texture_id));
        let sampler_id = state.field::<i32>(offset_of!(ThreedClassState, draw_texture_sampler_id));

        // C#: `UpdateState(ulong.MaxValue & ~(1UL << ShaderStateIndex))`.
        engine.update_state_mask(!(1u64 << SHADER_STATE_INDEX), deps);

        let StateUpdaterDeps {
            context,
            memory_manager,
            physical_memory,
            texture_manager,
            texture_cache,
            texture_pool_cache,
            sampler_pool_cache,
            ..
        } = &mut *deps;
        let pipeline = context.renderer().pipeline();

        let _ = texture_manager.update_render_targets(pipeline);

        let (texture, sampler) = texture_manager.get_graphics_texture_and_sampler(
            texture_id,
            sampler_id,
            memory_manager,
            physical_memory,
            texture_pool_cache,
            sampler_pool_cache,
            texture_cache,
        );

        // C# dereferences the texture unconditionally (`texture.ScaleFactor`);
        // an unresolved id there would throw. Skip the draw instead.
        let (Some(texture), Some(sampler)) = (texture, sampler) else {
            tracing::warn!(
                target: "gpu",
                "DrawTexture with unresolved texture {texture_id} / sampler {sampler_id}; skipped."
            );
            return;
        };

        let scale = texture.scale_factor();
        src_x0 *= scale;
        src_y0 *= scale;
        src_x1 *= scale;
        src_y1 *= scale;

        let dst_scale = texture_manager.render_target_scale();

        dst_x0 *= dst_scale;
        dst_y0 *= dst_scale;
        dst_x1 *= dst_scale;
        dst_y1 *= dst_scale;

        let host_sampler = sampler.get_host_sampler(texture.can_force_anisotropy());

        texture.with_host_texture(|host| {
            if let Some(host) = host {
                pipeline.draw_texture(
                    host,
                    host_sampler,
                    Extents2DF {
                        x1: src_x0,
                        y1: src_y0,
                        x2: src_x1,
                        y2: src_y1,
                    },
                    Extents2DF {
                        x1: dst_x0,
                        y1: dst_y0,
                        x2: dst_x1,
                        y2: dst_y1,
                    },
                );
            }
        });
    }

    /// Performs an indexed or non-indexed draw. Mirrors C#
    /// `DrawManager.Draw` (the public MME/HLE entry point).
    ///
    /// `#[allow(clippy::too_many_arguments)]`: bit-exact port of the C#
    /// eight-parameter signature (plus the engine/deps bundles the C# class
    /// captures as references).
    #[allow(clippy::too_many_arguments)]
    pub fn draw(
        &mut self,
        engine: &mut EngineContext<'_, R>,
        deps: &mut StateUpdaterDeps<'_, R>,
        topology: PrimitiveTopology,
        count: i32,
        instance_count: i32,
        first_index: i32,
        first_vertex: i32,
        first_instance: i32,
        indexed: bool,
    ) {
        self.update_topology(engine, deps, topology);

        let render_enable = get_render_enable(
            deps.context.renderer().pipeline(),
            engine.state,
            deps.memory_manager,
        );

        if render_enable == ConditionalRenderEnabled::False {
            engine.draw_state.draw_indexed = false;
            return;
        }

        if indexed {
            engine.draw_state.first_index = first_index;
            engine.draw_state.index_count = count;
            *engine
                .state
                .field_mut::<u32>(offset_of!(ThreedClassState, first_vertex)) = first_vertex as u32;
            engine.force_state_dirty(INDEX_BUFFER_COUNT_METHOD_OFFSET * 4);
        } else {
            engine.draw_state.draw_first_vertex = first_vertex;
            engine.draw_state.draw_vertex_count = count;
            engine.force_state_dirty(VERTEX_BUFFER_FIRST_METHOD_OFFSET * 4);
        }

        *engine
            .state
            .field_mut::<u32>(offset_of!(ThreedClassState, first_instance)) = first_instance as u32;

        engine.draw_state.draw_indexed = indexed;
        engine.draw_state.draw_uses_engine_state = true;
        engine.spec.set_has_constant_buffer_draw_parameters(true);

        engine.update_state(deps);

        self.draw_impl(
            engine,
            deps,
            count,
            instance_count,
            first_index,
            first_vertex,
            first_instance,
            indexed,
        );

        if indexed {
            *engine
                .state
                .field_mut::<u32>(offset_of!(ThreedClassState, first_vertex)) = 0;
        }

        *engine
            .state
            .field_mut::<u32>(offset_of!(ThreedClassState, first_instance)) = 0;

        engine.draw_state.draw_indexed = false;

        if render_enable == ConditionalRenderEnabled::Host {
            deps.context
                .renderer()
                .pipeline()
                .end_host_conditional_rendering();
        }
    }

    /// Performs an indexed or non-indexed draw on the host. Mirrors the
    /// private C# `DrawManager.DrawImpl`, including the
    /// vertex-as-compute branch.
    ///
    /// `#[allow(clippy::too_many_arguments)]`: bit-exact port of the C#
    /// seven-parameter signature (plus the engine/deps bundles).
    #[allow(clippy::too_many_arguments)]
    fn draw_impl(
        &mut self,
        engine: &mut EngineContext<'_, R>,
        deps: &mut StateUpdaterDeps<'_, R>,
        count: i32,
        instance_count: i32,
        first_index: i32,
        first_vertex: i32,
        first_instance: i32,
        indexed: bool,
    ) {
        let context = deps.context;

        if instance_count > 1 {
            deps.buffer_manager
                .set_instanced_draw_vertex_count(context, count);
        }

        if engine.draw_state.vertex_as_compute.is_some() {
            let capabilities = context.capabilities();
            let memory_manager = deps.memory_manager;

            // Disjoint field borrows of the engine context: the register file
            // and draw state are read, the state updater is written through
            // the force-dirty callback.
            let state = &*engine.state;
            let draw_state = &*engine.draw_state;
            let state_updater = &mut *engine.state_updater;

            // The shader cache sets `vertex_passthrough` together with
            // `vertex_as_compute` (see `StateUpdater::update_shader_state`),
            // exactly as C# sets `VertexPassthrough` alongside
            // `VertexAsCompute`.
            let vertex_as_compute = draw_state
                .vertex_as_compute
                .as_ref()
                .expect("checked above");
            let vertex_passthrough = draw_state
                .vertex_passthrough
                .as_ref()
                .expect("vertex_passthrough is set together with vertex_as_compute");

            // C# `engine.ForceStateDirtyByIndex` calls surface through this
            // callback (see `ForcedDirtyState`).
            let mut force_state_dirty = |dirty: ForcedDirtyState| {
                let group_index = match dirty {
                    ForcedDirtyState::IndexBuffer => INDEX_BUFFER_STATE_INDEX,
                    ForcedDirtyState::PrimitiveRestart => PRIMITIVE_RESTART_STATE_INDEX,
                };
                state_updater.force_dirty(group_index);
            };

            self.vtg_as_compute.draw_as_compute(
                context.renderer(),
                &capabilities,
                state,
                memory_manager,
                deps.buffer_cache,
                &mut force_state_dirty,
                vertex_as_compute,
                draw_state.geometry_as_compute.as_ref(),
                vertex_passthrough.as_ref(),
                draw_state.topology,
                count,
                instance_count,
                first_index,
                first_vertex,
                first_instance,
                indexed,
            );

            if engine.draw_state.geometry_as_compute.is_some() {
                // Geometry draws need to change the topology, so we need to
                // set it here again if we are going to do a regular draw.
                self.force_state_dirty();
            }
        } else if indexed {
            context.renderer().pipeline().draw_indexed(
                count,
                instance_count,
                first_index,
                first_vertex,
                first_instance,
            );
        } else {
            context
                .renderer()
                .pipeline()
                .draw(count, instance_count, first_vertex, first_instance);
        }
    }

    /// Performs an indirect draw, with parameters from a GPU buffer. Mirrors
    /// C# `DrawManager.DrawIndirect`.
    ///
    /// `#[allow(clippy::too_many_arguments)]`: bit-exact port of the C#
    /// eight-parameter signature (plus the engine/deps bundles).
    #[allow(clippy::too_many_arguments)]
    pub fn draw_indirect(
        &mut self,
        engine: &mut EngineContext<'_, R>,
        deps: &mut StateUpdaterDeps<'_, R>,
        topology: PrimitiveTopology,
        indirect_buffer_range: &MultiRange,
        parameter_buffer_range: &MultiRange,
        max_draw_count: i32,
        stride: i32,
        index_count: i32,
        draw_type: IndirectDrawType,
    ) {
        self.update_topology(engine, deps, topology);

        let render_enable = get_render_enable(
            deps.context.renderer().pipeline(),
            engine.state,
            deps.memory_manager,
        );

        if render_enable == ConditionalRenderEnabled::False {
            engine.draw_state.draw_indexed = false;
            return;
        }

        let has_count = draw_type.contains(IndirectDrawType::COUNT);
        let indexed = draw_type.contains(IndirectDrawType::INDEXED);

        if indexed {
            let index_count = index_count.clamp(MIN_INDIRECT_INDEX_COUNT, MAX_INDIRECT_INDEX_COUNT);
            engine.draw_state.first_index = 0;
            engine.draw_state.index_count = index_count;
            engine.force_state_dirty(INDEX_BUFFER_COUNT_METHOD_OFFSET * 4);
        }

        engine.draw_state.draw_indexed = indexed;
        engine.draw_state.draw_indirect = true;
        engine.draw_state.draw_uses_engine_state = true;
        engine.spec.set_has_constant_buffer_draw_parameters(true);

        engine.update_state(deps);

        // C# reaches the buffer cache through
        // `_channel.MemoryManager.Physical.BufferCache`.
        let context = deps.context;
        let pipeline = context.renderer().pipeline();

        if has_count {
            let indirect_buffer = deps.buffer_cache.get_buffer_range_from_multi(
                indirect_buffer_range,
                BufferStage::Indirect,
                false,
            );
            let parameter_buffer = deps.buffer_cache.get_buffer_range_from_multi(
                parameter_buffer_range,
                BufferStage::Indirect,
                false,
            );

            if indexed {
                pipeline.draw_indexed_indirect_count(
                    indirect_buffer,
                    parameter_buffer,
                    max_draw_count,
                    stride,
                );
            } else {
                pipeline.draw_indirect_count(
                    indirect_buffer,
                    parameter_buffer,
                    max_draw_count,
                    stride,
                );
            }
        } else {
            let indirect_buffer = deps.buffer_cache.get_buffer_range_from_multi(
                indirect_buffer_range,
                BufferStage::Indirect,
                false,
            );

            if indexed {
                pipeline.draw_indexed_indirect(indirect_buffer);
            } else {
                pipeline.draw_indirect(indirect_buffer);
            }
        }

        engine.draw_state.draw_indexed = false;
        engine.draw_state.draw_indirect = false;

        if render_enable == ConditionalRenderEnabled::Host {
            pipeline.end_host_conditional_rendering();
        }
    }

    /// Whether an instanced draw is currently deferred awaiting flush.
    #[must_use]
    pub const fn has_deferred_draws(&self) -> bool {
        self.instanced_draw_pending
    }

    /// Performs any deferred draws. Since each instance of an instanced draw
    /// arrives as a separate draw, the draw is deferred and the instance count
    /// accumulated; once the last instanced draw is detected, the host
    /// instanced draw runs with the accumulated count. Mirrors C#
    /// `DrawManager.PerformDeferredDraws`.
    pub fn perform_deferred_draws(
        &mut self,
        engine: &mut EngineContext<'_, R>,
        deps: &mut StateUpdaterDeps<'_, R>,
    ) {
        // Perform any pending instanced draw.
        if self.instanced_draw_pending {
            self.instanced_draw_pending = false;

            let instance_count = self.instance_index + 1;
            let first_instance = self.instanced_first_instance;
            let indexed_inline = self.instanced_indexed_inline;

            if self.instanced_indexed || indexed_inline {
                let mut index_count = self.instanced_index_count;

                if indexed_inline {
                    let inline_index_count = engine
                        .draw_state
                        .ib_streamer
                        .get_and_reset_inline_index_count(deps.context.renderer());
                    let br = BufferRange::new(
                        engine.draw_state.ib_streamer.get_inline_index_buffer(),
                        0,
                        inline_index_count * 4,
                    );

                    deps.buffer_manager.set_index_buffer_range(
                        deps.context.renderer().pipeline(),
                        br,
                        IndexType::UInt,
                    );
                    index_count = inline_index_count;
                }

                let first_index = self.instanced_first_index;
                let first_vertex = self.instanced_first_vertex;

                self.draw_impl(
                    engine,
                    deps,
                    index_count,
                    instance_count,
                    first_index,
                    first_vertex,
                    first_instance,
                    true,
                );
            } else {
                let vertex_count = self.instanced_draw_state_count;
                let first_vertex = self.instanced_draw_state_first;

                self.draw_impl(
                    engine,
                    deps,
                    vertex_count,
                    instance_count,
                    0,
                    first_vertex,
                    first_instance,
                    false,
                );
            }
        }
    }

    /// Clears the current color and depth-stencil buffers. Which buffers are
    /// cleared and how many layers are given by the argument and
    /// `layer_count`. Mirrors C# `DrawManager.Clear(engine, argument,
    /// layerCount)` (the single-argument C# overload is `layer_count == 1`).
    pub fn clear(
        &mut self,
        engine: &mut EngineContext<'_, R>,
        deps: &mut StateUpdaterDeps<'_, R>,
        argument: i32,
        layer_count: i32,
    ) {
        let render_enable = get_render_enable(
            deps.context.renderer().pipeline(),
            engine.state,
            deps.memory_manager,
        );

        if render_enable == ConditionalRenderEnabled::False {
            return;
        }

        let clear_depth = (argument & 1) != 0;
        let clear_stencil = (argument & 2) != 0;
        let component_mask = ((argument >> 2) & 0xf) as u32;
        let index = (argument >> 6) & 0xf;
        let layer = (argument >> 10) & 0x3ff;

        let update_flags = compute_clear_update_flags(engine.state, argument, layer_count);

        // If there is a mismatch on the host clip region and the one
        // explicitly defined by the guest on the screen scissor state, then we
        // need to force only one texture to be bound to avoid host clipping.
        let single_use = if component_mask != 0 {
            Some(index as usize)
        } else {
            None
        };
        engine.update_render_target_state(deps, update_flags, single_use);

        let screen_scissor = engine
            .state
            .field::<ScreenScissorState>(offset_of!(ThreedClassState, screen_scissor_state));
        let clear_flags = engine
            .state
            .field::<u32>(offset_of!(ThreedClassState, clear_flags));
        let clear_affected_by_stencil_mask = (clear_flags & 1) != 0;
        let clear_affected_by_scissor = (clear_flags & 0x100) != 0;

        // Must happen after UpdateRenderTargetState to have up-to-date clip
        // region values.
        let clip_mismatch = (i32::from(screen_scissor.x) | i32::from(screen_scissor.y)) != 0
            || i32::from(screen_scissor.width) != deps.texture_manager.clip_region_width()
            || i32::from(screen_scissor.height) != deps.texture_manager.clip_region_height();

        let needs_custom_scissor = !clear_affected_by_scissor || clip_mismatch;

        // Scissor and rasterizer discard also affect clears.
        let mut update_mask = 1u64 << RASTERIZER_STATE_INDEX;

        if !needs_custom_scissor {
            update_mask |= 1u64 << SCISSOR_STATE_INDEX;
        }

        engine.update_state_mask(update_mask, deps);

        if needs_custom_scissor {
            let mut scissor_x = i32::from(screen_scissor.x);
            let mut scissor_y = i32::from(screen_scissor.y);
            let mut scissor_w = i32::from(screen_scissor.width);
            let mut scissor_h = i32::from(screen_scissor.height);

            let scissor0 = engine
                .state
                .field::<ScissorState>(offset_of!(ThreedClassState, scissor_state));

            if clear_affected_by_scissor && bool::from(scissor0.enable) {
                scissor_x = scissor_x.max(i32::from(scissor0.x1));
                scissor_y = scissor_y.max(i32::from(scissor0.y1));
                scissor_w = scissor_w.min(i32::from(scissor0.x2) - i32::from(scissor0.x1));
                scissor_h = scissor_h.min(i32::from(scissor0.y2) - i32::from(scissor0.y1));
            }

            let scale = deps.texture_manager.render_target_scale();
            if scale != 1.0 {
                scissor_x = (scissor_x as f32 * scale) as i32;
                scissor_y = (scissor_y as f32 * scale) as i32;
                scissor_w = (scissor_w as f32 * scale).ceil() as i32;
                scissor_h = (scissor_h as f32 * scale).ceil() as i32;
            }

            deps.context
                .renderer()
                .pipeline()
                .set_scissors(&[Rectangle::new(scissor_x, scissor_y, scissor_w, scissor_h)]);
        }

        {
            let StateUpdaterDeps {
                context,
                texture_manager,
                ..
            } = &mut *deps;
            let _ = texture_manager.update_render_targets(context.renderer().pipeline());
        }

        if component_mask != 0 {
            let clear_color = engine
                .state
                .field::<[f32; 4]>(offset_of!(ThreedClassState, clear_colors));

            let color = ColorF::new(
                clear_color[0],
                clear_color[1],
                clear_color[2],
                clear_color[3],
            );

            deps.context
                .renderer()
                .pipeline()
                .clear_render_target_color(index, layer, layer_count, component_mask, color);
        }

        if clear_depth || clear_stencil {
            let depth_value = engine
                .state
                .field::<f32>(offset_of!(ThreedClassState, clear_depth_value));
            let stencil_value = engine
                .state
                .field::<u32>(offset_of!(ThreedClassState, clear_stencil_value))
                as i32;

            let mut stencil_mask = 0;

            if clear_stencil {
                stencil_mask = if clear_affected_by_stencil_mask {
                    read_stencil_front_mask(engine.state)
                } else {
                    0xff
                };
            }

            if clip_mismatch {
                let StateUpdaterDeps {
                    context,
                    texture_manager,
                    ..
                } = &mut *deps;
                texture_manager.update_render_target_depth_stencil(context.renderer().pipeline());
            }

            deps.context
                .renderer()
                .pipeline()
                .clear_render_target_depth_stencil(
                    layer,
                    layer_count,
                    depth_value,
                    clear_depth,
                    stencil_value,
                    stencil_mask,
                );
        }

        if needs_custom_scissor {
            engine.update_scissor_state(deps);
        }

        engine.update_render_target_state(deps, RenderTargetUpdateFlags::UPDATE_ALL, None);

        if render_enable == ConditionalRenderEnabled::Host {
            deps.context
                .renderer()
                .pipeline()
                .end_host_conditional_rendering();
        }
    }

    /// Releases the host resources owned by the vertex-as-compute fallback.
    /// Mirrors C# `DrawManager.Dispose` (which disposes `_vtgAsCompute`).
    pub fn dispose(&mut self, renderer: &R) {
        self.vtg_as_compute.dispose(renderer);
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use ryujinx_common::configuration::DirtyHacks;
    use ryujinx_graphics_gal::PrimitiveTopology;
    use ryujinx_graphics_gal::enums::IndexType;

    use super::*;
    use crate::engine::test_utils::MockRenderer;
    use crate::gpu_context::GpuContext;
    use crate::graphics_config::GraphicsConfig;
    use crate::image::sampler_pool_cache::SamplerPoolCache;
    use crate::image::texture_cache::TextureCache;
    use crate::image::texture_manager::TextureManager;
    use crate::image::texture_pool_cache::TexturePoolCache;
    use crate::memory::buffer::tests_support::make_test_deps;
    use crate::memory::support_buffer_updater::SupportBufferUpdater;
    use crate::memory::{BufferCache, BufferManager, MemoryManager, PhysicalMemory};
    use crate::null_renderer::recording::{self, PipelineCall};
    use crate::shader::ShaderCache;

    /// Everything a draw needs, owned by the test (the same shape as the
    /// state updater's test fixture, plus the draw manager itself).
    struct Fx {
        ctx: Arc<GpuContext<MockRenderer>>,
        phys: Arc<PhysicalMemory>,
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
        cb: ConstantBufferUpdater,
        updater: StateUpdater<MockRenderer>,
        state: State,
        draw: DrawState,
        dm: DrawManager<MockRenderer>,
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
            cb: ConstantBufferUpdater::new(),
            updater: StateUpdater::new(),
            state: State::new(),
            draw: DrawState::new(),
            dm: DrawManager::new(),
            bm: BufferManager::new(),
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
            }
        };
    }

    /// Builds an [`EngineContext`] borrowing the fixture's fields (fifo-less,
    /// like C# paths that never reach the FIFO class).
    macro_rules! engine {
        ($fx:ident) => {
            EngineContext {
                state: &mut $fx.state,
                draw_state: &mut $fx.draw,
                spec: &mut $fx.spec,
                blend_manager: &$fx.blend,
                state_updater: &mut $fx.updater,
                fifo_class: None,
                cb_updater: &mut $fx.cb,
            }
        };
    }

    /// Writes a raw register word.
    fn wr(state: &mut State, offset: usize, value: u32) {
        state.write(i32::try_from(offset).unwrap(), value as i32);
    }

    /// Programs `RenderEnableCondition = Always`, as the `ThreeDClass`
    /// constructor does (the raw fixture state defaults to 0 = `Never`).
    fn enable_rendering(state: &mut State) {
        wr(
            state,
            offset_of!(ThreedClassState, render_enable_condition),
            Condition::Always as u32,
        );
    }

    /// Filters the recording down to draw calls.
    fn draws(calls: &[PipelineCall]) -> Vec<PipelineCall> {
        calls
            .iter()
            .filter(|call| {
                matches!(
                    call,
                    PipelineCall::Draw { .. } | PipelineCall::DrawIndexed { .. }
                )
            })
            .cloned()
            .collect()
    }

    #[test]
    fn method_offset_constants_match_the_register_layout() {
        // The C# magic method offsets (0x35d / 0x5f8) must land on the
        // registers the draw paths force dirty.
        assert_eq!(
            (VERTEX_BUFFER_FIRST_METHOD_OFFSET * 4) as usize,
            offset_of!(ThreedClassState, vertex_buffer_draw_state)
                + offset_of!(VertexBufferDrawState, first),
        );
        assert_eq!(
            (INDEX_BUFFER_COUNT_METHOD_OFFSET * 4) as usize,
            offset_of!(ThreedClassState, index_buffer_count),
        );
    }

    #[test]
    fn draw_end_emits_a_non_indexed_draw_from_engine_state() {
        let mut fx = make_fx();
        enable_rendering(&mut fx.state);

        // VertexBufferDrawState: first = 2, count = 9.
        let vbds = offset_of!(ThreedClassState, vertex_buffer_draw_state);
        wr(
            &mut fx.state,
            vbds + offset_of!(VertexBufferDrawState, first),
            2,
        );
        wr(
            &mut fx.state,
            vbds + offset_of!(VertexBufferDrawState, count),
            9,
        );

        let _ = recording::take();
        {
            let mut deps = deps!(fx);
            let mut engine = engine!(fx);
            fx.dm.draw_begin(&mut engine, &mut deps, 4); // Triangles
            fx.dm.draw_end(&mut engine, &mut deps, 0);
        }

        let calls = recording::take();
        assert!(
            calls.contains(&PipelineCall::SetPrimitiveTopology(
                PrimitiveTopology::Triangles
            )),
            "DrawBegin programs the host topology: {calls:?}",
        );
        assert_eq!(
            draws(&calls),
            vec![PipelineCall::Draw {
                vertex_count: 9,
                instance_count: 1,
                first_vertex: 2,
                first_instance: 0,
            }],
        );
    }

    #[test]
    fn draw_begin_respects_the_primitive_type_override() {
        let mut fx = make_fx();
        enable_rendering(&mut fx.state);

        wr(
            &mut fx.state,
            offset_of!(ThreedClassState, primitive_type_override_enable),
            1,
        );
        wr(
            &mut fx.state,
            offset_of!(ThreedClassState, primitive_type_override),
            4, // PrimitiveTypeOverride::Triangles
        );

        let _ = recording::take();
        {
            let mut deps = deps!(fx);
            let mut engine = engine!(fx);
            // The DrawBegin argument selects Points; the override must win.
            fx.dm.draw_begin(&mut engine, &mut deps, 0);
        }

        let calls = recording::take();
        assert_eq!(
            calls,
            vec![PipelineCall::SetPrimitiveTopology(
                PrimitiveTopology::Triangles
            )],
        );
        assert_eq!(fx.draw.topology, PrimitiveTopology::Triangles);
    }

    #[test]
    fn conditional_render_false_skips_the_draw() {
        let mut fx = make_fx();
        // RenderEnableCondition stays 0 = Never.

        let vbds = offset_of!(ThreedClassState, vertex_buffer_draw_state);
        wr(
            &mut fx.state,
            vbds + offset_of!(VertexBufferDrawState, count),
            3,
        );
        fx.draw.draw_indexed = true;

        let _ = recording::take();
        {
            let mut deps = deps!(fx);
            let mut engine = engine!(fx);
            fx.dm.draw_end(&mut engine, &mut deps, 0);
        }

        assert!(
            draws(&recording::take()).is_empty(),
            "Never condition draws nothing"
        );
        assert!(
            !fx.draw.draw_indexed,
            "DrawIndexed is cleared even when skipped"
        );
    }

    #[test]
    fn inline_index_buffer_draw_binds_the_streamed_buffer_and_draws_indexed() {
        let mut fx = make_fx();
        enable_rendering(&mut fx.state);

        let _ = recording::take();
        {
            let mut deps = deps!(fx);
            let mut engine = engine!(fx);
            fx.dm.draw_begin(&mut engine, &mut deps, 4);
            fx.dm.vb_element_u32(&mut engine, &mut deps, 0);
            fx.dm.vb_element_u32(&mut engine, &mut deps, 1);
            fx.dm.vb_element_u32(&mut engine, &mut deps, 2);
            fx.dm.draw_end(&mut engine, &mut deps, 0);
        }

        let calls = recording::take();
        assert!(
            calls.contains(&PipelineCall::SetIndexBuffer {
                size: 12,
                index_type: IndexType::UInt,
            }),
            "the inline index buffer is bound with count * 4 bytes: {calls:?}",
        );
        assert_eq!(
            draws(&calls),
            vec![PipelineCall::DrawIndexed {
                index_count: 3,
                instance_count: 1,
                first_index: 0,
                first_vertex: 0,
                first_instance: 0,
            }],
        );
        assert_eq!(
            fx.draw.ib_streamer.inline_index_count(),
            0,
            "streamer reset"
        );
    }

    #[test]
    fn draw_index_buffer_16_unpacks_the_small_draw_argument() {
        let mut fx = make_fx();
        enable_rendering(&mut fx.state);

        // topology = Triangles (bits 28-31), count = 5 (bits 16-27),
        // first index = 7 (bits 0-15).
        let argument = (4 << 28) | (5 << 16) | 7;

        let _ = recording::take();
        {
            let mut deps = deps!(fx);
            let mut engine = engine!(fx);
            fx.dm
                .draw_index_buffer_16_begin_end_instance_first(&mut engine, &mut deps, argument);
        }

        let calls = recording::take();
        assert!(calls.contains(&PipelineCall::SetPrimitiveTopology(
            PrimitiveTopology::Triangles
        )));
        assert_eq!(
            draws(&calls),
            vec![PipelineCall::DrawIndexed {
                index_count: 5,
                instance_count: 1,
                first_index: 7,
                first_vertex: 0,
                first_instance: 0,
            }],
        );
        assert!(
            !fx.draw.draw_indexed,
            "the pre-call DrawIndexed value is restored"
        );
    }

    #[test]
    fn instanced_draws_defer_and_accumulate_the_instance_count() {
        let mut fx = make_fx();
        enable_rendering(&mut fx.state);

        // The vertex shader reads gl_InstanceID -> instanced draws defer.
        fx.draw.vs_uses_instance_id = true;

        let vbds = offset_of!(ThreedClassState, vertex_buffer_draw_state);
        wr(
            &mut fx.state,
            vbds + offset_of!(VertexBufferDrawState, count),
            6,
        );

        let _ = recording::take();
        {
            let mut deps = deps!(fx);
            let mut engine = engine!(fx);

            // First instance: DrawBegin (reset) + DrawEnd -> deferred.
            fx.dm.draw_begin(&mut engine, &mut deps, 4);
            fx.dm.draw_end(&mut engine, &mut deps, 0);

            // Two subsequent instances: DrawBegin (increment, bit 26).
            for _ in 0..2 {
                fx.dm.draw_begin(&mut engine, &mut deps, 4 | (1 << 26));
                fx.dm.draw_end(&mut engine, &mut deps, 0);
            }
        }
        assert!(
            draws(&recording::take()).is_empty(),
            "all instanced draws are deferred",
        );

        {
            let mut deps = deps!(fx);
            let mut engine = engine!(fx);
            fx.dm.perform_deferred_draws(&mut engine, &mut deps);
        }

        assert_eq!(
            draws(&recording::take()),
            vec![PipelineCall::Draw {
                vertex_count: 6,
                instance_count: 3,
                first_vertex: 0,
                first_instance: 0,
            }],
            "the deferred draw carries the accumulated instance count",
        );
    }

    #[test]
    fn clear_update_flags_detect_a_full_color_clear() {
        let mut fx = make_fx();
        // Screen scissor at the origin; component mask = 0xf (argument bits
        // 2-5), no depth-stencil.
        let argument = 0xf << 2;
        assert_eq!(
            compute_clear_update_flags(&fx.state, argument, 1),
            RenderTargetUpdateFlags::SINGLE_COLOR | RenderTargetUpdateFlags::DISCARD_CLIP,
        );

        // A partial component mask is not a full clear.
        let argument = 0x3 << 2;
        assert_eq!(
            compute_clear_update_flags(&fx.state, argument, 1),
            RenderTargetUpdateFlags::SINGLE_COLOR,
        );

        // Layered clears set the Layered flag.
        let argument = 0xf << 2;
        assert_eq!(
            compute_clear_update_flags(&fx.state, argument, 4),
            RenderTargetUpdateFlags::SINGLE_COLOR
                | RenderTargetUpdateFlags::LAYERED
                | RenderTargetUpdateFlags::DISCARD_CLIP,
        );

        // Depth-only clear of a depth+stencil format is not a full clear (the
        // stencil aspect is preserved), but still updates depth-stencil.
        wr(
            &mut fx.state,
            offset_of!(ThreedClassState, rt_depth_stencil_state)
                + offset_of!(RtDepthStencilState, format),
            0x14, // Z24S8: depth + stencil
        );
        assert_eq!(
            compute_clear_update_flags(&fx.state, 1, 1),
            RenderTargetUpdateFlags::SINGLE_COLOR | RenderTargetUpdateFlags::UPDATE_DEPTH_STENCIL,
        );

        // Clearing both aspects is a full clear again.
        assert_eq!(
            compute_clear_update_flags(&fx.state, 3, 1),
            RenderTargetUpdateFlags::SINGLE_COLOR
                | RenderTargetUpdateFlags::UPDATE_DEPTH_STENCIL
                | RenderTargetUpdateFlags::DISCARD_CLIP,
        );
    }

    #[test]
    fn clear_emits_color_and_depth_stencil_clears() {
        let mut fx = make_fx();
        enable_rendering(&mut fx.state);

        // Clear colors + depth + stencil values.
        let cc = offset_of!(ThreedClassState, clear_colors);
        wr(&mut fx.state, cc, 1.0f32.to_bits());
        wr(&mut fx.state, cc + 4, 0.5f32.to_bits());
        wr(&mut fx.state, cc + 8, 0.25f32.to_bits());
        wr(&mut fx.state, cc + 12, 1.0f32.to_bits());
        wr(
            &mut fx.state,
            offset_of!(ThreedClassState, clear_depth_value),
            1.0f32.to_bits(),
        );
        wr(
            &mut fx.state,
            offset_of!(ThreedClassState, clear_stencil_value),
            0xa5,
        );

        // depth (bit 0) + stencil (bit 1) + component mask 0xf (bits 2-5).
        let argument = 1 | 2 | (0xf << 2);

        let _ = recording::take();
        {
            let mut deps = deps!(fx);
            let mut engine = engine!(fx);
            fx.dm.clear(&mut engine, &mut deps, argument, 1);
        }

        let calls = recording::take();
        assert!(
            calls.contains(&PipelineCall::ClearColor {
                index: 0,
                layer: 0,
                layer_count: 1,
                component_mask: 0xf,
                color: ColorF::new(1.0, 0.5, 0.25, 1.0),
            }),
            "color clear reaches the pipeline: {calls:?}",
        );
        assert!(
            calls.contains(&PipelineCall::ClearDepthStencil {
                layer: 0,
                layer_count: 1,
                depth_value: 1.0,
                depth_mask: true,
                stencil_value: 0xa5,
                stencil_mask: 0xff,
            }),
            "depth-stencil clear reaches the pipeline: {calls:?}",
        );
    }

    #[test]
    fn clear_with_conditional_render_false_is_skipped() {
        let mut fx = make_fx();
        // Never condition.
        let _ = recording::take();
        {
            let mut deps = deps!(fx);
            let mut engine = engine!(fx);
            fx.dm.clear(&mut engine, &mut deps, 0xf << 2, 1);
        }
        assert_eq!(
            recording::take(),
            [] as [crate::null_renderer::recording::PipelineCall; 0]
        );
    }
}
