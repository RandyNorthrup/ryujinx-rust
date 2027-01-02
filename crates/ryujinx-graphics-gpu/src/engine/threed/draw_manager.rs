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
use ryujinx_memory::range::{AddressRange, MultiRange};

use core::mem::offset_of;

use crate::engine::conditional_render_enabled::ConditionalRenderEnabled;
use crate::engine::device_state_with_shadow::DeviceStateWithShadow;
use crate::engine::gpfifo::gpfifo_class::GPFifoClass;
use crate::engine::guest_write_journal::GuestWriteJournal;
use crate::engine::types::{GpuVa, PrimitiveType, PrimitiveTypeConverter, PrimitiveTypeOverride};
use crate::memory::{BufferStage, MemoryManager};
use crate::synchronization::HostSyncFlags;

use super::blender::advanced_blend_manager::AdvancedBlendManager;
use super::compute_draw::{AmpereMeshDraw, ForcedDirtyState, VtgAsCompute};
use super::conditional_rendering;
use super::constant_buffer_updater::ConstantBufferUpdater;
use super::draw_state::DrawState;
use super::indirect_draw_type::IndirectDrawType;
use super::render_target_update_flags::RenderTargetUpdateFlags;
use super::semaphore_updater::CounterData;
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

/// Zero-overhead RAII profiler guard for `perf_prof::record_gpu_m_draw`.
struct DrawProfGuard(Option<std::time::Instant>);

impl DrawProfGuard {
    #[inline]
    fn start() -> Self {
        Self(
            ryujinx_common::performance_counter::perf_prof::enabled().then(std::time::Instant::now),
        )
    }
}

impl Drop for DrawProfGuard {
    #[inline]
    fn drop(&mut self) {
        if let Some(t0) = self.0 {
            ryujinx_common::performance_counter::perf_prof::record_gpu_m_draw(
                u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
            );
        }
    }
}

/// Whether tessellation draw tracing is enabled (`RYUJINX_GTS_TRACE`).
///
/// Cached: this is checked on every draw, and an environment lookup costs
/// hundreds of nanoseconds on Windows.
fn gts_trace_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RYUJINX_GTS_TRACE").is_some())
}

/// Records on each thread what mesh draws come down to, as the null renderer drops their
/// dispatches.
#[cfg(test)]
pub(crate) mod mesh_probe {
    use std::cell::RefCell;

    use ryujinx_graphics_gal::types::BufferRange;

    #[derive(Debug, Clone, PartialEq, Eq)]
    pub enum MeshCall {
        /// [`EngineContext::update_state`](super::EngineContext::update_state), for any draw.
        UpdateState,
        /// `AmpereMeshDraw::draw` with the first task and the task count of each draw.
        Draw(Vec<(i32, i32)>),
        /// `AmpereMeshDraw::draw_indirect`.
        DrawIndirect {
            commands: BufferRange,
            count: Option<BufferRange>,
            max_draw_count: i32,
            stride: i32,
            /// Whether it needed no readback.
            on_gpu: bool,
        },
    }

    thread_local! {
        static CALLS: RefCell<Vec<MeshCall>> = const { RefCell::new(Vec::new()) };
    }

    pub fn push(call: MeshCall) {
        CALLS.with(|calls| calls.borrow_mut().push(call));
    }

    /// Returns the calls since the last time.
    pub fn take() -> Vec<MeshCall> {
        CALLS.with(RefCell::take)
    }
}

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
        #[cfg(test)]
        mesh_probe::push(mesh_probe::MeshCall::UpdateState);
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
                texture_cache,
                ..
            } = &mut *deps;
            let t_flush = super::state_updater::draw_diag::sample_start(
                super::state_updater::draw_diag::FLUSH_UBO,
            );
            let tex_cache = &**texture_cache;
            let tex_gen = tex_cache.generation();
            let mut has_tex_overlap = |p: u64| tex_cache.has_overlap_range(p, 0x1000);
            self.cb_updater.flush_ubo_dirty_with_tex(
                memory_manager,
                buffer_cache,
                Some((tex_gen, &mut has_tex_overlap)),
            );
            super::state_updater::draw_diag::sample_end(
                super::state_updater::draw_diag::FLUSH_UBO,
                t_flush,
            );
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

    /// Has the next draw update the index buffer, unless it already covers the
    /// given indices.
    #[inline]
    fn require_index_range(
        &mut self,
        deps: &StateUpdaterDeps<'_, R>,
        first_index: i32,
        index_count: i32,
    ) {
        self.state_updater
            .require_index_range(self.state, first_index, index_count, deps);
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
///
/// CPU-evaluated conditions write back the evaluated counter address(es) to
/// guest memory and report those writes to `guest_writes`. Host-evaluated
/// conditions (`ConditionalRenderEnabled::Host`) perform zero writeback sweeps.
#[inline]
fn get_render_enable<P: Pipeline>(
    pipeline: &P,
    state: &State,
    memory_manager: &MemoryManager,
    guest_writes: &GuestWriteJournal,
) -> ConditionalRenderEnabled {
    let raw = state.field::<u32>(offset_of!(ThreedClassState, render_enable_condition));
    if raw == 1 {
        return ConditionalRenderEnabled::True;
    }
    if raw == 0 {
        return ConditionalRenderEnabled::False;
    }
    get_render_enable_slow(pipeline, state, memory_manager, guest_writes, raw)
}

/// Out-of-line conditional rendering evaluation for counter-dependent
/// conditions (`ResultNonZero`, `Equal`, `NotEqual`, or invalid values).
#[inline(never)]
fn get_render_enable_slow<P: Pipeline>(
    pipeline: &P,
    state: &State,
    memory_manager: &MemoryManager,
    guest_writes: &GuestWriteJournal,
    raw: u32,
) -> ConditionalRenderEnabled {
    let address = state.field::<GpuVa>(offset_of!(ThreedClassState, render_enable_address));

    let condition = match raw {
        2 => Condition::ResultNonZero,
        3 => Condition::Equal,
        4 => Condition::NotEqual,
        _ => {
            tracing::warn!(target: "gpu", "Invalid conditional render condition \"{raw}\".");
            return ConditionalRenderEnabled::True;
        }
    };

    let mut record_counter_write = |gpu_va: u64| {
        guest_writes.record_gpu_va(memory_manager, gpu_va, size_of::<CounterData>() as u64);
    };
    conditional_rendering::get_render_enable_with_pipeline(
        pipeline,
        memory_manager,
        address,
        condition,
        &mut record_counter_write,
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

/// Looks up the host buffers with the commands and the count of an indirect draw.
///
/// Looking up the count can replace the buffer that the commands were found in. If
/// `removal_generation` tells so, they are looked up again.
fn resolve_commands_and_count(
    removal_generation: impl Fn() -> u64,
    commands: impl Fn() -> BufferRange,
    count: impl FnOnce() -> BufferRange,
) -> (BufferRange, BufferRange) {
    let mut command_buffer = commands();
    let generation = removal_generation();
    let count_buffer = count();
    if removal_generation() != generation {
        command_buffer = commands();
    }
    (command_buffer, count_buffer)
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
    /// Ampere (`NVC797`) Task + Mesh compute-emulated draw executor.
    ampere_mesh_draw: AmpereMeshDraw,
    /// Whether the host primitive topology has been set (C# `_topologySet`).
    topology_set: bool,
    /// Host primitive topology currently bound when `topology_set == true`,
    /// enabling a single-compare fast skip in [`Self::update_topology`].
    last_topology: Option<PrimitiveTopology>,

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
            ampere_mesh_draw: AmpereMeshDraw::new(),
            topology_set: false,
            last_topology: None,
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
        self.last_topology = None;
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
            deps.guest_writes,
        );

        if render_enable == ConditionalRenderEnabled::False || self.instanced_draw_pending {
            if render_enable == ConditionalRenderEnabled::False && crate::frame_dump::is_active() {
                let cond = engine
                    .state
                    .field::<u32>(offset_of!(ThreedClassState, render_enable_condition));
                let addr = engine
                    .state
                    .field::<GpuVa>(offset_of!(ThreedClassState, render_enable_address))
                    .pack();
                eprintln!(
                    "[frame-dump] SKIP-COND draw_end cond={cond} addr={addr:#x} idx_cnt={index_count} vtx_cnt={draw_vertex_count}"
                );
            }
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

        if gts_trace_enabled()
            && (engine.state.field::<u32>(
                offset_of!(ThreedClassState, shader_state)
                    + 3 * core::mem::size_of::<super::state_structs::ShaderState>(),
            ) & 1)
                != 0
        {
            static DCNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if DCNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 12 {
                let ov_raw = engine
                    .state
                    .field::<u32>(offset_of!(ThreedClassState, primitive_type_override));
                let sh_ctrl3 = engine.state.field::<u32>(
                    offset_of!(ThreedClassState, shader_state)
                        + 3 * core::mem::size_of::<super::state_structs::ShaderState>(),
                );
                let sh_ctrl2 = engine.state.field::<u32>(
                    offset_of!(ThreedClassState, shader_state)
                        + 2 * core::mem::size_of::<super::state_structs::ShaderState>(),
                );
                let mesh_ctrl = engine.state.field::<u32>(0x114c);
                let mesh_a = engine.state.field::<u32>(0x1150);
                eprintln!(
                    "[tess-draw] draw_begin raw={primitive_type_raw:#x} ov_en={override_enable} ov_raw={ov_raw:#x} topo={topology:?} ctrl2={sh_ctrl2:#x} ctrl3={sh_ctrl3:#x} mesh_ctrl={mesh_ctrl:#x} mesh_a={mesh_a:#x}"
                );
            }
        }
        self.update_topology(engine, deps, topology);
    }

    /// Updates the current primitive topology if needed. Mirrors C#
    /// `DrawManager.UpdateTopology`.
    ///
    /// Mesh draws rasterize with a topology of their own, so if the last draw was one, the
    /// host only gets this one from [`Self::set_host_topology`], once it is known that the
    /// next draw uses it.
    #[inline]
    fn update_topology(
        &mut self,
        engine: &mut EngineContext<'_, R>,
        deps: &mut StateUpdaterDeps<'_, R>,
        topology: PrimitiveTopology,
    ) {
        if self.last_topology == Some(topology) {
            return;
        }
        if engine.draw_state.topology != topology || !self.topology_set {
            engine.spec.set_topology(topology);
            engine.draw_state.topology = topology;
            self.topology_set = false;
            self.last_topology = None;
            if engine.draw_state.ampere_mesh.is_none() {
                self.set_host_topology(engine.draw_state, deps);
            }
        }
    }

    /// Sets the topology of the last [`Self::update_topology`] on the host, unless that
    /// was done already.
    #[inline]
    fn set_host_topology(&mut self, draw_state: &DrawState, deps: &StateUpdaterDeps<'_, R>) {
        if !self.topology_set {
            let pipeline = deps.context.renderer().pipeline();
            pipeline.set_primitive_topology(draw_state.topology);
            self.topology_set = true;
            self.last_topology = Some(draw_state.topology);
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
        if index_count != 0 {
            engine.require_index_range(deps, first_index, index_count);
        }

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
        if gts_trace_enabled()
            && (engine.state.field::<u32>(
                offset_of!(ThreedClassState, shader_state)
                    + 3 * core::mem::size_of::<super::state_structs::ShaderState>(),
            ) & 1)
                != 0
        {
            static DCNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if DCNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 12 {
                let sh_ctrl3 = engine.state.field::<u32>(
                    offset_of!(ThreedClassState, shader_state)
                        + 3 * core::mem::size_of::<super::state_structs::ShaderState>(),
                );
                let sh_ctrl2 = engine.state.field::<u32>(
                    offset_of!(ThreedClassState, shader_state)
                        + 2 * core::mem::size_of::<super::state_structs::ShaderState>(),
                );
                eprintln!(
                    "[tess-draw] draw(MME) topo={topology:?} count={count} indexed={indexed} ctrl2={sh_ctrl2:#x} ctrl3={sh_ctrl3:#x}"
                );
            }
        }
        self.update_topology(engine, deps, topology);

        let cond_raw = engine
            .state
            .field::<u32>(offset_of!(ThreedClassState, render_enable_condition));
        let render_enable = if cond_raw == 1 {
            ConditionalRenderEnabled::True
        } else {
            let _prof = DrawProfGuard::start();
            get_render_enable(
                deps.context.renderer().pipeline(),
                engine.state,
                deps.memory_manager,
                deps.guest_writes,
            )
        };

        if render_enable == ConditionalRenderEnabled::False {
            if crate::frame_dump::is_active() {
                let cond = engine
                    .state
                    .field::<u32>(offset_of!(ThreedClassState, render_enable_condition));
                let addr = engine
                    .state
                    .field::<GpuVa>(offset_of!(ThreedClassState, render_enable_address))
                    .pack();
                eprintln!(
                    "[frame-dump] SKIP-COND draw cond={cond} addr={addr:#x} cnt={count} inst={instance_count}"
                );
            }
            engine.draw_state.draw_indexed = false;
            return;
        }

        if indexed {
            engine.draw_state.first_index = first_index;
            engine.draw_state.index_count = count;
            *engine
                .state
                .field_mut::<u32>(offset_of!(ThreedClassState, first_vertex)) = first_vertex as u32;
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
        if crate::frame_dump::is_active() {
            deps.texture_manager.frame_dump_probe_rt0("after-draw");
        }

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
        // The program is still being translated in the background.
        if engine.draw_state.shader_compiling {
            return;
        }

        let _prof = DrawProfGuard::start();

        let context = deps.context;

        if instance_count > 1 {
            deps.buffer_manager
                .set_instanced_draw_vertex_count(context, count);
        }

        if engine.draw_state.ampere_mesh.is_some() {
            self.draw_mesh_tasks(engine, deps, &[(first_vertex, count)]);
            return;
        }
        // The last draw may have been a mesh draw, but this one is not.
        self.set_host_topology(engine.draw_state, deps);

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
                capabilities,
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
            // The emulation assigns its own uniform and storage buffers.
            deps.buffer_manager.rebind_compute();

            if engine.draw_state.geometry_as_compute.is_some() {
                // Geometry draws need to change the topology, so we need to
                // set it here again if we are going to do a regular draw.
                self.force_state_dirty();
            }
        } else {
            static DRAW_TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            if *DRAW_TRACE.get_or_init(|| std::env::var_os("RYUJINX_DRAW_TRACE").is_some()) {
                Self::trace_draw_impl(
                    engine,
                    deps,
                    count,
                    instance_count,
                    first_index,
                    first_vertex,
                    indexed,
                );
            }
            let t_gal = super::state_updater::draw_diag::sample_start(
                super::state_updater::draw_diag::GAL_DRAW,
            );
            if indexed {
                context.renderer().pipeline().draw_indexed(
                    count,
                    instance_count,
                    first_index,
                    first_vertex,
                    first_instance,
                );
            } else {
                context.renderer().pipeline().draw(
                    count,
                    instance_count,
                    first_vertex,
                    first_instance,
                );
            }
            super::state_updater::draw_diag::sample_end(
                super::state_updater::draw_diag::GAL_DRAW,
                t_gal,
            );
            if crate::frame_dump::is_active() {
                Self::frame_dump_after_draw_impl(
                    engine,
                    deps,
                    count,
                    instance_count,
                    first_index,
                    first_vertex,
                    indexed,
                );
            }
        }
    }

    /// Cold out-of-line `RYUJINX_DRAW_TRACE` logging helper for [`Self::draw_impl`].
    #[cold]
    #[inline(never)]
    fn trace_draw_impl(
        engine: &EngineContext<'_, R>,
        deps: &StateUpdaterDeps<'_, R>,
        count: i32,
        instance_count: i32,
        first_index: i32,
        first_vertex: i32,
        indexed: bool,
    ) {
        static DRAW_CNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        static BIG_CNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let n = DRAW_CNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let is_big = count != 6 && BIG_CNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4;
        if n >= 15 && !is_big && (n % 500) >= 18 {
            return;
        }
        let rt0_addr = engine
            .state
            .field::<crate::engine::types::GpuVa>(offset_of!(ThreedClassState, rt_color_state))
            .pack();
        let rt0_cpu = deps.memory_manager.translate(rt0_addr);
        let rt0_w = engine
            .state
            .field::<u32>(offset_of!(ThreedClassState, rt_color_state) + 8);
        let rt0_h = engine
            .state
            .field::<u32>(offset_of!(ThreedClassState, rt_color_state) + 12);
        let rt0_fmt = engine
            .state
            .field::<u32>(offset_of!(ThreedClassState, rt_color_state) + 16);
        let tbi = deps.texture_manager.graphics().texture_buffer_index() as usize;
        let tcb_va = deps
            .buffer_manager
            .get_graphics_uniform_buffer_address(4, tbi);
        let mut h8 = 0u32;
        let mut h1c = 0u32;
        if tcb_va != 0 && deps.memory_manager.is_mapped(tcb_va) {
            let mut b = [0u8; 128];
            deps.memory_manager.read_bytes_into(tcb_va, &mut b, false);
            h8 = u32::from_le_bytes([b[32], b[33], b[34], b[35]]);
            h1c = u32::from_le_bytes([b[112], b[113], b[114], b[115]]);
        }
        let vs_cb3 = deps
            .buffer_manager
            .get_graphics_uniform_buffer_address(0, 3);
        let mut cb3_f = [0.0f32; 4];
        if vs_cb3 != 0 && deps.memory_manager.is_mapped(vs_cb3) {
            let mut b = [0u8; 64];
            deps.memory_manager.read_bytes_into(vs_cb3, &mut b, false);
            for i in 0..4 {
                cb3_f[i] = f32::from_le_bytes([
                    b[32 + i * 4],
                    b[33 + i * 4],
                    b[34 + i * 4],
                    b[35 + i * 4],
                ]);
            }
        }
        let ps = engine.state_updater.pipeline_state();
        let kind = if indexed { "IDX" } else { "ARR" };
        eprintln!(
            "[draw-trace] #{n} {kind} cnt={count} inst={instance_count} fi={first_index} fv={first_vertex} rt0=(gpu={rt0_addr:#x}->cpu={rt0_cpu:#x},{rt0_w}x{rt0_h},fmt={rt0_fmt:#x}) cull=({},{:?},{:?}) mask={:#x} tbi={tbi} h8={h8:#x} h1c={h1c:#x} cb3[8..12]={cb3_f:?}",
            ps.cull_enable, ps.cull_mode, ps.front_face, ps.color_write_mask[0],
        );
        if matches!(n, 0 | 10 | 11 | 12 | 400 | 401) || is_big {
            let y_ctl = engine
                .state
                .field::<u32>(offset_of!(ThreedClassState, y_control));
            let vp_en = engine
                .state
                .field::<u32>(offset_of!(ThreedClassState, viewport_transform_enable));
            let vp0 = engine
                .state
                .field::<super::state_structs::ViewportTransform>(offset_of!(
                    ThreedClassState,
                    viewport_transform
                ));
            let sc0 = engine
                .state
                .field::<ScissorState>(offset_of!(ThreedClassState, scissor_state));
            let ssc = engine
                .state
                .field::<ScreenScissorState>(offset_of!(ThreedClassState, screen_scissor_state));
            eprintln!(
                "  [detail #{n}] topo={:?} rast_disc={} depth=({},{},{:?}) blend0=({},{:?},{:?}) y_ctl={y_ctl:#x} vp_en={vp_en} vp0=({},{},{}|{},{},{}) sc0=({},{},{},{},{}) ssc=({},{},{},{})",
                ps.topology,
                ps.rasterizer_discard,
                ps.depth_test.test_enable,
                ps.depth_test.write_enable,
                ps.depth_test.func,
                ps.blend_descriptors[0].enable,
                ps.blend_descriptors[0].color_src_factor,
                ps.blend_descriptors[0].color_dst_factor,
                vp0.scale_x,
                vp0.scale_y,
                vp0.scale_z,
                vp0.translate_x,
                vp0.translate_y,
                vp0.translate_z,
                bool::from(sc0.enable),
                sc0.x1,
                sc0.y1,
                sc0.x2,
                sc0.y2,
                ssc.x,
                ssc.y,
                ssc.width,
                ssc.height,
            );
            let ib_va = engine
                .state
                .field::<crate::engine::types::GpuVa>(offset_of!(
                    ThreedClassState,
                    index_buffer_state
                ))
                .pack();
            let ib_ty = engine.state.field::<u32>(
                offset_of!(ThreedClassState, index_buffer_state)
                    + offset_of!(super::state_gal_structs::IndexBufferState, index_type),
            );
            let mut ib_bytes = [0u8; 32];
            if ib_va != 0 && deps.memory_manager.is_mapped(ib_va) {
                deps.memory_manager
                    .read_bytes_into(ib_va, &mut ib_bytes, false);
            }
            eprintln!(
                "  [ib #{n}] va={ib_va:#x} ty={ib_ty} bytes={:02x?}",
                &ib_bytes[..16]
            );
            for vi in 0..3usize {
                let vb = engine
                    .state
                    .field::<super::state_structs::VertexBufferState>(
                        offset_of!(ThreedClassState, vertex_buffer_state)
                            + vi * core::mem::size_of::<super::state_structs::VertexBufferState>(),
                    );
                if vb.unpack_enable() {
                    let vba = vb.address.pack();
                    let vbsz = engine
                        .state
                        .field::<crate::engine::types::GpuVa>(
                            offset_of!(ThreedClassState, vertex_buffer_size) + vi * 8,
                        )
                        .pack();
                    let mut vbb = [0u8; 64];
                    if vba != 0 && deps.memory_manager.is_mapped(vba) {
                        deps.memory_manager.read_bytes_into(vba, &mut vbb, false);
                    }
                    let vf: [f32; 16] = core::array::from_fn(|k| {
                        f32::from_le_bytes([
                            vbb[k * 4],
                            vbb[k * 4 + 1],
                            vbb[k * 4 + 2],
                            vbb[k * 4 + 3],
                        ])
                    });
                    eprintln!(
                        "  [vb{vi} #{n}] va={vba:#x} stride={} sz={vbsz:#x} f={vf:?}",
                        vb.unpack_stride()
                    );
                }
            }
            for ai in 0..4usize {
                let a = ps.vertex_attribs[ai];
                if !a.is_zero {
                    eprintln!(
                        "  [attr{ai} #{n}] buf={} off={} fmt={:?}",
                        a.buffer_index, a.offset, a.format
                    );
                }
            }
            for (label, stg, slot) in [
                ("vs_c0", 0usize, 0usize),
                ("vs_c3", 0, 3),
                ("vs_c4", 0, 4),
                ("fs_c7", 4, 7),
            ] {
                let mask = deps
                    .buffer_manager
                    .get_graphics_uniform_buffer_use_mask(stg);
                let phys = deps
                    .buffer_manager
                    .get_graphics_uniform_buffer_address(stg, slot);
                let sz = deps
                    .buffer_manager
                    .get_graphics_uniform_buffer_size(stg, slot);
                if (mask & (1 << slot)) != 0 && phys != crate::memory::PTE_UNMAPPED && sz > 0 {
                    let mut cb = [0u8; 96];
                    let rlen = (sz as usize).min(96);
                    deps.memory_manager.physical().read(phys, &mut cb[..rlen]);
                    let cf: [f32; 24] = core::array::from_fn(|k| {
                        f32::from_le_bytes([cb[k * 4], cb[k * 4 + 1], cb[k * 4 + 2], cb[k * 4 + 3]])
                    });
                    eprintln!(
                        "  [{label} #{n}] phys={phys:#x} sz={sz:#x} f={:?}",
                        &cf[..(rlen / 4).min(24)]
                    );
                }
            }
            let tpool = engine
                .state
                .field::<super::state_structs::PoolState>(offset_of!(
                    ThreedClassState,
                    texture_pool_state
                ));
            let tic_id = h8 & 0x000f_ffff;
            let tic_va = tpool.address.pack().wrapping_add(u64::from(tic_id) * 32);
            if tpool.address.pack() != 0 && deps.memory_manager.is_mapped(tic_va) {
                let mut tb = [0u8; 32];
                deps.memory_manager.read_bytes_into(tic_va, &mut tb, false);
                let tw: [u32; 8] = core::array::from_fn(|k| {
                    u32::from_le_bytes([tb[k * 4], tb[k * 4 + 1], tb[k * 4 + 2], tb[k * 4 + 3]])
                });
                let tex_va = u64::from(tw[1]) | (u64::from(tw[2] & 0xffff) << 32);
                let tex_cpu = deps.memory_manager.translate(tex_va);
                eprintln!(
                    "  [tic #{n}] pool={:#x} id={tic_id:#x} words={tw:#x?} tex_va={tex_va:#x}->cpu={tex_cpu:#x}",
                    tpool.address.pack()
                );
            }
        }
    }

    /// Cold out-of-line `RYUJINX_FRAME_DUMP` post-draw recording helper for [`Self::draw_impl`].
    #[cold]
    #[inline(never)]
    fn frame_dump_after_draw_impl(
        engine: &EngineContext<'_, R>,
        deps: &mut StateUpdaterDeps<'_, R>,
        count: i32,
        instance_count: i32,
        first_index: i32,
        first_vertex: i32,
        indexed: bool,
    ) {
        let context = deps.context;
        let (v_va, f_va) = engine.state_updater.last_shader_vas();
        let ps = engine.state_updater.pipeline_state();
        if std::env::var_os("RYUJINX_SKY_DIAG").is_some() {
            let pass = crate::frame_dump::current_pass();
            let is_hdr = ps.attachment_formats[0] == ryujinx_graphics_gal::Format::R11G11B10Float;
            let is_gbuf = ps.attachment_formats[0] == ryujinx_graphics_gal::Format::R8G8B8A8Srgb;
            if is_gbuf && (70..=82).contains(&pass) {
                static GBUF_SEEN: std::sync::OnceLock<
                    std::sync::Mutex<std::collections::HashSet<(u64, u64)>>,
                > = std::sync::OnceLock::new();
                let set = GBUF_SEEN.get_or_init(Default::default);
                if set.lock().unwrap().insert((v_va, f_va)) {
                    eprintln!(
                        "[gbuf-sh] pass={pass} V:{v_va:#x} F:{f_va:#x} idx={indexed} cnt={count} inst={instance_count} depth=({},{},{:?}) clamp={} cull=({},{:?},{:?}) st=({},{:?},ref={}) blend0={}",
                        ps.depth_test.test_enable,
                        ps.depth_test.write_enable,
                        ps.depth_test.func,
                        ps.depth_clamp_enable,
                        ps.cull_enable,
                        ps.cull_mode,
                        ps.front_face,
                        ps.stencil_test.test_enable,
                        ps.stencil_test.front_func,
                        ps.stencil_test.front_func_ref,
                        ps.blend_descriptors[0].enable,
                    );
                }
            }
            if pass >= 115
                || (is_hdr && (78..=145).contains(&pass))
                || (is_gbuf
                    && (70..=82).contains(&pass)
                    && (!ps.depth_test.write_enable
                        || ps.depth_clamp_enable
                        || ps.cull_mode == ryujinx_graphics_gal::enums::Face::Front
                        || (ps.stencil_test.front_func_ref != 1
                            && ps.stencil_test.front_func_ref != 65)))
            {
                static DRAW_DIAG_CNT: std::sync::atomic::AtomicU32 =
                    std::sync::atomic::AtomicU32::new(0);
                if pass >= 115
                    || DRAW_DIAG_CNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 160
                {
                    crate::shader::ShaderCache::<R>::add_dump_glsl_va(v_va);
                    crate::shader::ShaderCache::<R>::add_dump_glsl_va(f_va);
                    let sc0 = engine
                        .state
                        .field::<super::state_structs::ScissorState>(offset_of!(
                            ThreedClassState,
                            scissor_state
                        ));
                    let ss = engine
                        .state
                        .field::<super::state_structs::ScreenScissorState>(offset_of!(
                            ThreedClassState,
                            screen_scissor_state
                        ));
                    eprintln!(
                        "[draw-diag] pass={pass} V:{v_va:#x} F:{f_va:#x} idx={indexed} cnt={count} inst={instance_count} topo={:?} cwm0={:#x} att0={:?} ds={:?} dmode={:?} depth=({},{},{:?}) clamp={} cull=({},{:?},{:?}) st=({},{:?},ref={},fmask={:#x},wmask={:#x}) blend0=({},{:?},{:?},{:?}) sc0=({},{},{},{},en={}) ss=({},{},{}x{})",
                        ps.topology,
                        ps.color_write_mask[0],
                        ps.attachment_formats[0],
                        ps.depth_stencil_format,
                        ps.depth_mode,
                        ps.depth_test.test_enable,
                        ps.depth_test.write_enable,
                        ps.depth_test.func,
                        ps.depth_clamp_enable,
                        ps.cull_enable,
                        ps.cull_mode,
                        ps.front_face,
                        ps.stencil_test.test_enable,
                        ps.stencil_test.front_func,
                        ps.stencil_test.front_func_ref,
                        ps.stencil_test.front_func_mask,
                        ps.stencil_test.front_mask,
                        ps.blend_descriptors[0].enable,
                        ps.blend_descriptors[0].color_op,
                        ps.blend_descriptors[0].color_src_factor,
                        ps.blend_descriptors[0].color_dst_factor,
                        sc0.x1,
                        sc0.y1,
                        sc0.x2,
                        sc0.y2,
                        bool::from(sc0.enable),
                        ss.x,
                        ss.y,
                        ss.width,
                        ss.height,
                    );
                    if pass >= 115 && (12..=120).contains(&count) && !indexed {
                        for vi in 0..3usize {
                            let vb = engine
                                .state
                                .field::<super::state_structs::VertexBufferState>(
                                    offset_of!(ThreedClassState, vertex_buffer_state)
                                        + vi * core::mem::size_of::<
                                            super::state_structs::VertexBufferState,
                                        >(),
                                );
                            if vb.unpack_enable() {
                                let stride = vb.unpack_stride() as u64;
                                let vba = vb
                                    .address
                                    .pack()
                                    .wrapping_add((first_vertex.max(0) as u64) * stride);
                                let phys = deps.memory_manager.translate(vba);
                                if phys != crate::memory::PTE_UNMAPPED {
                                    let rlen = ((count.min(6) as usize) * (stride as usize).max(4))
                                        .min(96);
                                    let mut gb = vec![0u8; rlen];
                                    deps.memory_manager.physical().read(phys, &mut gb);
                                    let (hbr, _) =
                                        deps.buffer_cache.get_buffer_range_with_arc_sync(
                                            phys,
                                            rlen as u64,
                                            0,
                                            BufferStage::None,
                                            false,
                                            false,
                                        );
                                    let hb = context.renderer().get_buffer_data(
                                        hbr.handle,
                                        hbr.offset,
                                        rlen as i32,
                                    );
                                    let same = hb == gb;
                                    let gf: Vec<f32> = gb
                                        .chunks_exact(4)
                                        .take(12)
                                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                                        .collect();
                                    let hf: Vec<f32> = hb
                                        .chunks_exact(4)
                                        .take(12)
                                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                                        .collect();
                                    eprintln!(
                                        "  [hud-vb{vi}] va={vba:#x} phys={phys:#x} fv={first_vertex} stride={stride} same={same} g={gf:?}{}",
                                        if same {
                                            String::new()
                                        } else {
                                            format!(" H={hf:?}")
                                        }
                                    );
                                }
                            }
                        }
                        for (lbl, stg, slot) in
                            [("vs_c3", 0usize, 3usize), ("fs_c3", 4usize, 3usize)]
                        {
                            let phys = deps
                                .buffer_manager
                                .get_graphics_uniform_buffer_address(stg, slot);
                            let sz = deps
                                .buffer_manager
                                .get_graphics_uniform_buffer_size(stg, slot);
                            if phys != crate::memory::PTE_UNMAPPED && sz >= 256 {
                                let rlen = (sz as usize).min(288);
                                let mut gb = vec![0u8; rlen];
                                deps.memory_manager.physical().read(phys, &mut gb);
                                let (hbr, _) = deps.buffer_cache.get_buffer_range_with_arc_sync(
                                    phys,
                                    rlen as u64,
                                    0,
                                    BufferStage::None,
                                    false,
                                    false,
                                );
                                let hb = context.renderer().get_buffer_data(
                                    hbr.handle,
                                    hbr.offset,
                                    rlen as i32,
                                );
                                let same = hb == gb;
                                let g12: Vec<f32> = gb[192..224]
                                    .chunks_exact(4)
                                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                                    .collect();
                                let h12: Vec<f32> = hb[192..224]
                                    .chunks_exact(4)
                                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                                    .collect();
                                let g0: Vec<f32> = gb[0..16]
                                    .chunks_exact(4)
                                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                                    .collect();
                                eprintln!(
                                    "  [hud-{lbl}] phys={phys:#x} sz={sz:#x} same={same} g0={g0:?} g12_13={g12:?}{}",
                                    if same {
                                        String::new()
                                    } else {
                                        format!(" H12_13={h12:?}")
                                    }
                                );
                            }
                        }
                    }
                }
            }
        }
        deps.texture_manager.frame_dump_record_draw_state(
            v_va,
            f_va,
            false,
            ps.color_write_mask[0],
            ps.depth_test.test_enable,
            ps.depth_test.write_enable,
            ps.depth_test.func,
            ps.blend_descriptors[0].enable,
        );
        let is_1080p = deps.texture_manager.frame_dump_1080p_draw(
            v_va,
            f_va,
            count,
            indexed,
            &ps.blend_descriptors[0],
            ps.color_write_mask[0],
        );
        if is_1080p && count <= 24 {
            for slot in 0..4usize {
                let phys = deps
                    .buffer_manager
                    .get_graphics_uniform_buffer_address(4, slot);
                let sz = deps
                    .buffer_manager
                    .get_graphics_uniform_buffer_size(4, slot);
                if phys != crate::memory::PTE_UNMAPPED && sz > 0 {
                    let rlen = (sz as usize).min(128);
                    let mut gb = vec![0u8; rlen];
                    deps.memory_manager.physical().read(phys, &mut gb);
                    let gf: Vec<f32> = gb
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect();
                    let gu: Vec<u32> = gb
                        .chunks_exact(4)
                        .take(16)
                        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect();
                    eprintln!(
                        "  [fd-1080p-fs-cb{slot}] phys={phys:#x} sz={sz:#x} f={gf:.3?} u={gu:#x?}"
                    );
                }
            }
            let vb_state = engine
                .state
                .field::<super::state_structs::VertexBufferState>(offset_of!(
                    ThreedClassState,
                    vertex_buffer_state
                ));
            let vba = vb_state.address.pack();
            let stride = vb_state.unpack_stride().max(0) as u64;
            if vba != 0 && stride > 0 {
                let phys = deps.memory_manager.translate(
                    vba.wrapping_add((first_vertex.max(0) as u64).saturating_mul(stride)),
                );
                if phys != crate::memory::PTE_UNMAPPED {
                    let rlen = ((stride as usize) * 4).min(256);
                    let mut gb = vec![0u8; rlen];
                    deps.memory_manager.physical().read(phys, &mut gb);
                    let gf: Vec<f32> = gb
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect();
                    let gu: Vec<u32> = gb
                        .chunks_exact(4)
                        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect();
                    eprintln!(
                        "  [fd-1080p-vb0] va={vba:#x} fv={first_vertex} fi={first_index} stride={stride} f={gf:.3?} u={gu:#x?}"
                    );
                }
            }
        }
    }

    /// Runs Ampere mesh draws with the state that is set now. `draws` has the first task
    /// and the number of tasks of each.
    fn draw_mesh_tasks(
        &mut self,
        engine: &mut EngineContext<'_, R>,
        deps: &mut StateUpdaterDeps<'_, R>,
        draws: &[(i32, i32)],
    ) {
        let Some(ref ampere_mesh) = engine.draw_state.ampere_mesh else {
            return;
        };
        let passthrough = engine
            .draw_state
            .vertex_passthrough
            .as_ref()
            .expect("vertex_passthrough is set together with ampere_mesh");
        let rasterize_enable = engine
            .state
            .field::<u32>(offset_of!(ThreedClassState, rasterize_enable))
            != 0;
        #[cfg(test)]
        mesh_probe::push(mesh_probe::MeshCall::Draw(draws.to_vec()));
        self.ampere_mesh_draw.draw(
            deps.context.renderer(),
            ampere_mesh,
            passthrough.as_ref(),
            draws,
            rasterize_enable,
        );
        if crate::frame_dump::is_active() {
            let (v_va, f_va) = engine.state_updater.last_shader_vas();
            let ps = engine.state_updater.pipeline_state();
            for _ in draws {
                deps.texture_manager.frame_dump_record_draw_state(
                    v_va,
                    f_va,
                    true,
                    ps.color_write_mask[0],
                    ps.depth_test.test_enable,
                    ps.depth_test.write_enable,
                    ps.depth_test.func,
                    ps.blend_descriptors[0].enable,
                );
            }
        }
        // The mesh draws left their own buffers, program and topology bound.
        AmpereMeshDraw::forget_host_bindings(ampere_mesh, deps.buffer_manager);
        engine.state_updater.notify_compute_dispatch();
        self.topology_set = false;
        self.last_topology = None;
    }

    /// Performs Ampere mesh draws that follow each other without any state changes, with
    /// a single state update. `draws` has the first task and the number of tasks of each.
    ///
    /// Has the same effect as a `DrawBegin` and `DrawEnd` for each of them, with these
    /// numbers in the registers of non-indexed draws.
    pub fn draw_mesh_tasks_batch(
        &mut self,
        engine: &mut EngineContext<'_, R>,
        deps: &mut StateUpdaterDeps<'_, R>,
        draws: &[(i32, i32)],
    ) {
        let Some(&(first_task, task_count)) = draws.first() else {
            return;
        };
        self.draw_begin_inner(engine, deps, false, true, PrimitiveType::Points as u32);

        let render_enable = get_render_enable(
            deps.context.renderer().pipeline(),
            engine.state,
            deps.memory_manager,
            deps.guest_writes,
        );
        engine.draw_state.draw_indexed = false;
        if render_enable == ConditionalRenderEnabled::False {
            return;
        }

        engine.draw_state.draw_uses_engine_state = true;
        engine.draw_state.draw_first_vertex = first_task;
        engine.draw_state.draw_vertex_count = task_count;
        engine.spec.set_has_constant_buffer_draw_parameters(false);
        engine.update_state(deps);

        if !engine.draw_state.shader_compiling {
            self.draw_mesh_tasks(engine, deps, draws);
        }

        if render_enable == ConditionalRenderEnabled::Host {
            deps.context
                .renderer()
                .pipeline()
                .end_host_conditional_rendering();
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
        self.draw_indirect_with_resolved(
            engine,
            deps,
            topology,
            indirect_buffer_range,
            parameter_buffer_range,
            max_draw_count,
            stride,
            index_count,
            draw_type,
            None,
        );
    }

    /// Like [`Self::draw_indirect`], optionally reusing a host indirect
    /// [`BufferRange`] pre-resolved before state updates (validated against
    /// `BufferCache::removal_generation()`, no pending UBO flush, and
    /// unconditional render-enable).
    #[allow(clippy::too_many_arguments)]
    pub fn draw_indirect_with_resolved(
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
        pre_resolved: Option<(BufferRange, u64)>,
    ) {
        if gts_trace_enabled()
            && (engine.state.field::<u32>(
                offset_of!(ThreedClassState, shader_state)
                    + 3 * core::mem::size_of::<super::state_structs::ShaderState>(),
            ) & 1)
                != 0
        {
            static DCNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if DCNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 12 {
                let sh_ctrl3 = engine.state.field::<u32>(
                    offset_of!(ThreedClassState, shader_state)
                        + 3 * core::mem::size_of::<super::state_structs::ShaderState>(),
                );
                let sh_ctrl2 = engine.state.field::<u32>(
                    offset_of!(ThreedClassState, shader_state)
                        + 2 * core::mem::size_of::<super::state_structs::ShaderState>(),
                );
                eprintln!(
                    "[tess-draw] draw_indirect topo={topology:?} idx_cnt={index_count} dt={draw_type:?} ctrl2={sh_ctrl2:#x} ctrl3={sh_ctrl3:#x}"
                );
            }
        }
        self.update_topology(engine, deps, topology);

        let cond_raw = engine
            .state
            .field::<u32>(offset_of!(ThreedClassState, render_enable_condition));
        let render_enable = if cond_raw == 1 {
            ConditionalRenderEnabled::True
        } else {
            let _prof = DrawProfGuard::start();
            get_render_enable(
                deps.context.renderer().pipeline(),
                engine.state,
                deps.memory_manager,
                deps.guest_writes,
            )
        };

        if render_enable == ConditionalRenderEnabled::False {
            if crate::frame_dump::is_active() {
                let cond = engine
                    .state
                    .field::<u32>(offset_of!(ThreedClassState, render_enable_condition));
                let addr = engine
                    .state
                    .field::<GpuVa>(offset_of!(ThreedClassState, render_enable_address))
                    .pack();
                eprintln!(
                    "[frame-dump] SKIP-COND draw_indirect cond={cond} addr={addr:#x} max={max_draw_count} dt={draw_type:?}"
                );
            }
            engine.draw_state.draw_indexed = false;
            return;
        }

        let has_count = draw_type.contains(IndirectDrawType::COUNT);
        let indexed = draw_type.contains(IndirectDrawType::INDEXED);

        if indexed {
            let index_count = index_count.clamp(MIN_INDIRECT_INDEX_COUNT, MAX_INDIRECT_INDEX_COUNT);
            engine.draw_state.first_index = 0;
            engine.draw_state.index_count = index_count;
        }

        engine.draw_state.draw_indexed = indexed;
        engine.draw_state.draw_indirect = true;
        engine.draw_state.draw_uses_engine_state = true;
        engine.spec.set_has_constant_buffer_draw_parameters(true);

        let had_ubo_dirty = engine.cb_updater.has_pending_dirty();
        engine.update_state(deps);

        // The program is still being translated in the background.
        if engine.draw_state.shader_compiling {
            engine.draw_state.draw_indexed = false;
            engine.draw_state.draw_indirect = false;
            if render_enable == ConditionalRenderEnabled::Host {
                deps.context
                    .renderer()
                    .pipeline()
                    .end_host_conditional_rendering();
            }
            return;
        }

        // Ampere Task+Mesh indirect draw: buffer holds `{ u32 count, u32 first }`.
        let _prof = DrawProfGuard::start();
        if let Some(ref ampere_mesh) = engine.draw_state.ampere_mesh {
            let passthrough = engine
                .draw_state
                .vertex_passthrough
                .as_ref()
                .expect("vertex_passthrough is set together with ampere_mesh");
            let rasterize_enable = engine
                .state
                .field::<u32>(offset_of!(ThreedClassState, rasterize_enable))
                != 0;
            let drawn_on_gpu = {
                let command_buffer = || {
                    deps.buffer_cache.get_buffer_range_from_multi(
                        indirect_buffer_range,
                        BufferStage::Indirect,
                        false,
                    )
                };
                // Creating the buffer of one range can replace the buffer of the
                // other, so look up the commands again after the count.
                let mut commands = command_buffer();
                let count = has_count.then(|| {
                    let count = deps.buffer_cache.get_buffer_range_from_multi(
                        parameter_buffer_range,
                        BufferStage::Indirect,
                        false,
                    );
                    commands = command_buffer();
                    count
                });
                let on_gpu = self.ampere_mesh_draw.draw_indirect(
                    deps.context.renderer(),
                    deps.context.capabilities(),
                    ampere_mesh,
                    passthrough.as_ref(),
                    commands,
                    count,
                    max_draw_count,
                    stride,
                    rasterize_enable,
                );
                #[cfg(test)]
                mesh_probe::push(mesh_probe::MeshCall::DrawIndirect {
                    commands,
                    count,
                    max_draw_count,
                    stride,
                    on_gpu,
                });
                on_gpu
            };
            let draw_count = if drawn_on_gpu {
                0
            } else if has_count {
                let mut cnt_bytes = [0u8; 4];
                if parameter_buffer_range.count() > 0 {
                    let sub = parameter_buffer_range.get_sub_range(0);
                    if sub.address() != crate::memory::PTE_UNMAPPED && sub.size() >= 4 {
                        let t0 = crate::engine::mme::macro_hle::flush_range_diag::enabled()
                            .then(std::time::Instant::now);
                        deps.buffer_cache.flush_range(sub.address(), 4);
                        if let Some(t0) = t0 {
                            crate::engine::mme::macro_hle::flush_range_diag::record(
                                crate::engine::mme::macro_hle::flush_range_diag::Site::DmMeshCnt,
                                u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                            );
                        }
                        deps.memory_manager
                            .physical()
                            .read(sub.address(), &mut cnt_bytes);
                    }
                }
                i32::try_from(u32::from_le_bytes(cnt_bytes))
                    .unwrap_or(0)
                    .min(max_draw_count)
            } else {
                1
            };
            if crate::frame_dump::is_active() {
                let (v_va, f_va) = engine.state_updater.last_shader_vas();
                eprintln!(
                    "[frame-dump] IND-MESH gpu={drawn_on_gpu} has_count={has_count} draw_cnt={draw_count} max={max_draw_count} stride={stride} M:{v_va:#x}/F:{f_va:#x}"
                );
                if drawn_on_gpu {
                    deps.texture_manager
                        .frame_dump_record_draw(v_va, f_va, true);
                }
            }
            let step = if stride > 0 {
                u64::from(stride as u32)
            } else {
                8
            };
            // The commands of one call share their state, so they can run as a batch.
            let mut draws = Vec::new();
            if indirect_buffer_range.count() > 0 {
                let sub = indirect_buffer_range.get_sub_range(0);
                if sub.address() != crate::memory::PTE_UNMAPPED {
                    let total_ind = u64::from(draw_count.max(0) as u32)
                        .saturating_mul(step)
                        .min(sub.size());
                    if total_ind > 0 {
                        let t0 = crate::engine::mme::macro_hle::flush_range_diag::enabled()
                            .then(std::time::Instant::now);
                        deps.buffer_cache.flush_range(sub.address(), total_ind);
                        if let Some(t0) = t0 {
                            crate::engine::mme::macro_hle::flush_range_diag::record(
                                crate::engine::mme::macro_hle::flush_range_diag::Site::DmMeshInd,
                                u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                            );
                        }
                    }
                    for d in 0..draw_count.max(0) {
                        let off = u64::from(d as u32) * step;
                        if off + 8 > sub.size() {
                            break;
                        }
                        let mut cmd = [0u8; 8];
                        deps.memory_manager
                            .physical()
                            .read(sub.address().wrapping_add(off), &mut cmd);
                        let task_count =
                            u32::from_le_bytes([cmd[0], cmd[1], cmd[2], cmd[3]]) as i32;
                        let first_task =
                            u32::from_le_bytes([cmd[4], cmd[5], cmd[6], cmd[7]]) as i32;
                        draws.push((first_task, task_count));
                        if crate::frame_dump::is_active() {
                            let (v_va, f_va) = engine.state_updater.last_shader_vas();
                            deps.texture_manager
                                .frame_dump_record_draw(v_va, f_va, true);
                        }
                    }
                }
            }
            self.ampere_mesh_draw.draw(
                deps.context.renderer(),
                ampere_mesh,
                passthrough.as_ref(),
                &draws,
                rasterize_enable,
            );
            // The mesh draws left their own buffers, program and topology bound.
            AmpereMeshDraw::forget_host_bindings(ampere_mesh, deps.buffer_manager);
            engine.state_updater.notify_compute_dispatch();
            self.topology_set = false;
            self.last_topology = None;
            engine.draw_state.draw_indexed = false;
            engine.draw_state.draw_indirect = false;
            if render_enable == ConditionalRenderEnabled::Host {
                deps.context
                    .renderer()
                    .pipeline()
                    .end_host_conditional_rendering();
            }
            return;
        }

        // The last draw may have been a mesh draw, but this one is not.
        self.set_host_topology(engine.draw_state, deps);

        // C# reaches the buffer cache through
        // `_channel.MemoryManager.Physical.BufferCache`.
        let context = deps.context;
        let pipeline = context.renderer().pipeline();

        if has_count {
            let cache = &*deps.buffer_cache;
            let buffer = |range: &MultiRange| {
                cache.get_buffer_range_from_multi(range, BufferStage::Indirect, false)
            };
            let (indirect_buffer, parameter_buffer) = resolve_commands_and_count(
                || cache.removal_generation(),
                || buffer(indirect_buffer_range),
                || buffer(parameter_buffer_range),
            );

            let t_gal = super::state_updater::draw_diag::sample_start(
                super::state_updater::draw_diag::GAL_DRAW,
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
            super::state_updater::draw_diag::sample_end(
                super::state_updater::draw_diag::GAL_DRAW,
                t_gal,
            );
        } else {
            let indirect_buffer = pre_resolved
                .and_then(|(resolved, resolved_gen)| {
                    (cond_raw == 1
                        && !had_ubo_dirty
                        && deps.buffer_cache.removal_generation() == resolved_gen)
                        .then_some(resolved)
                })
                .unwrap_or_else(|| {
                    deps.buffer_cache.get_buffer_range_from_multi(
                        indirect_buffer_range,
                        BufferStage::Indirect,
                        false,
                    )
                });

            let t_gal = super::state_updater::draw_diag::sample_start(
                super::state_updater::draw_diag::GAL_DRAW,
            );
            if indexed {
                static IND_TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                static IND_CNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if *IND_TRACE.get_or_init(|| std::env::var_os("RYUJINX_DRAW_TRACE").is_some())
                    && IND_CNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 20
                {
                    eprintln!("[draw-ind-trace] IDX max={max_draw_count} stride={stride}");
                }
                pipeline.draw_indexed_indirect(indirect_buffer);
            } else {
                static IND_TRACE2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                static IND_CNT2: std::sync::atomic::AtomicU32 =
                    std::sync::atomic::AtomicU32::new(0);
                if *IND_TRACE2.get_or_init(|| std::env::var_os("RYUJINX_DRAW_TRACE").is_some())
                    && IND_CNT2.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 20
                {
                    eprintln!("[draw-ind-trace] ARR max={max_draw_count} stride={stride}");
                }
                pipeline.draw_indirect(indirect_buffer);
            }
            super::state_updater::draw_diag::sample_end(
                super::state_updater::draw_diag::GAL_DRAW,
                t_gal,
            );
        }
        if crate::frame_dump::is_active() {
            let (v_va, f_va) = engine.state_updater.last_shader_vas();
            eprintln!(
                "[frame-dump] IND-GFX indexed={indexed} has_count={has_count} max={max_draw_count} stride={stride} V:{v_va:#x}/F:{f_va:#x}"
            );
            let ps = engine.state_updater.pipeline_state();
            deps.texture_manager.frame_dump_record_draw_state(
                v_va,
                f_va,
                false,
                ps.color_write_mask[0],
                ps.depth_test.test_enable,
                ps.depth_test.write_enable,
                ps.depth_test.func,
                ps.blend_descriptors[0].enable,
            );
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
            deps.guest_writes,
        );

        if render_enable == ConditionalRenderEnabled::False {
            if crate::frame_dump::is_active() {
                eprintln!("[frame-dump] SKIP-COND clear arg={argument:#x}");
            }
            return;
        }
        if crate::frame_dump::is_active() {
            let rt0_addr = engine
                .state
                .field::<crate::engine::types::GpuVa>(offset_of!(ThreedClassState, rt_color_state))
                .pack();
            let ss = engine
                .state
                .field::<ScreenScissorState>(offset_of!(ThreedClassState, screen_scissor_state));
            let sc0 = engine
                .state
                .field::<ScissorState>(offset_of!(ThreedClassState, scissor_state));
            let cf = engine
                .state
                .field::<u32>(offset_of!(ThreedClassState, clear_flags));
            let cc = engine
                .state
                .field::<[f32; 4]>(offset_of!(ThreedClassState, clear_colors));
            eprintln!(
                "[frame-dump] CLEAR arg={argument:#x} mask={:#x} depth={} stencil={} rt0={rt0_addr:#x} ss=({},{},{}x{}) sc0=({},{},{},{},en={}) cf={cf:#x} rgba={cc:?}",
                (argument >> 2) & 0xf,
                (argument & 1) != 0,
                (argument & 2) != 0,
                ss.x,
                ss.y,
                ss.width,
                ss.height,
                sc0.x1,
                sc0.y1,
                sc0.x2,
                sc0.y2,
                bool::from(sc0.enable),
            );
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
                let x2 = (scissor_x + scissor_w).min(i32::from(scissor0.x2));
                let y2 = (scissor_y + scissor_h).min(i32::from(scissor0.y2));
                scissor_x = scissor_x.max(i32::from(scissor0.x1));
                scissor_y = scissor_y.max(i32::from(scissor0.y1));
                scissor_w = (x2 - scissor_x).max(0);
                scissor_h = (y2 - scissor_y).max(0);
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

            static CLR_TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            static CLR_CNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if *CLR_TRACE.get_or_init(|| std::env::var_os("RYUJINX_DRAW_TRACE").is_some()) {
                let n = CLR_CNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if n < 25 {
                    let rt0_addr = engine
                        .state
                        .field::<crate::engine::types::GpuVa>(offset_of!(
                            ThreedClassState,
                            rt_color_state
                        ))
                        .pack();
                    let rt0_cpu = deps.memory_manager.translate(rt0_addr);
                    eprintln!(
                        "[clear-trace] #{n} rt[{index}] gpu={rt0_addr:#x}->cpu={rt0_cpu:#x} mask={component_mask:#x} rgba={clear_color:?}"
                    );
                }
            }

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
            if crate::frame_dump::is_active() {
                deps.texture_manager.frame_dump_probe_rt0("after-clear");
            }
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
        self.ampere_mesh_draw.dispose(renderer);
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
        guest_writes: GuestWriteJournal,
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
        make_fx_with_config(GraphicsConfig::default())
    }

    fn make_fx_async_skip_draw() -> Fx {
        make_fx_with_config(GraphicsConfig {
            skip_draw_while_compiling: true,
            ..GraphicsConfig::default()
        })
    }

    fn make_fx_with_config(config: GraphicsConfig) -> Fx {
        let ctx = Arc::new(GpuContext::new(MockRenderer, config, DirtyHacks::default()));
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
    fn method_offset_constant_matches_the_register_layout() {
        // The C# magic method offset (0x35d) must land on the register the
        // draw paths force dirty.
        assert_eq!(
            (VERTEX_BUFFER_FIRST_METHOD_OFFSET * 4) as usize,
            offset_of!(ThreedClassState, vertex_buffer_draw_state)
                + offset_of!(VertexBufferDrawState, first),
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

    /// Has draws run a mesh shader, and rasterize what it emits. State updates leave that
    /// alone, as long as the registers of the shaders do not change.
    fn set_mesh_shader(fx: &mut Fx, enabled: bool) {
        use crate::engine::test_utils::MockProgram;
        use crate::shader::{AmpereMeshProgram, ShaderAsCompute};
        use ryujinx_graphics_shader::program::ShaderProgramInfo;
        use ryujinx_graphics_shader::translation::resource_reservations::ResourceReservations;

        wr(
            &mut fx.state,
            offset_of!(ThreedClassState, rasterize_enable),
            1,
        );
        fx.draw.vertex_passthrough = enabled.then(|| Arc::new(MockProgram) as _);
        fx.draw.ampere_mesh = enabled.then(|| AmpereMeshProgram {
            task_as_compute: None,
            mesh_as_compute: ShaderAsCompute::new(
                Arc::new(MockProgram),
                ShaderProgramInfo::default(),
                ResourceReservations::new(false, true),
            ),
            out_topology: PrimitiveTopology::Lines,
            max_vertices: 64,
            max_primitives: 64,
            indices_per_prim: 2,
            record_words: 4,
            payload_stride_words: 0,
            clip_distances_written: 0,
            uses_rt_layer: false,
        });
    }

    /// Returns the topologies in `calls`, and `None` for each draw.
    fn topologies(calls: &[PipelineCall]) -> Vec<Option<PrimitiveTopology>> {
        calls
            .iter()
            .filter_map(|call| match call {
                PipelineCall::SetPrimitiveTopology(topology) => Some(Some(*topology)),
                PipelineCall::Draw { .. } | PipelineCall::DrawIndexed { .. } => Some(None),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn topology_is_only_set_for_draws_that_use_it() {
        const POINTS: Option<PrimitiveTopology> = Some(PrimitiveTopology::Points);
        const TRIANGLES: Option<PrimitiveTopology> = Some(PrimitiveTopology::Triangles);
        // What the mesh shader has.
        const LINES: Option<PrimitiveTopology> = Some(PrimitiveTopology::Lines);

        let mut fx = make_fx();
        enable_rendering(&mut fx.state);
        let vbds = offset_of!(ThreedClassState, vertex_buffer_draw_state);
        wr(
            &mut fx.state,
            vbds + offset_of!(VertexBufferDrawState, count),
            3,
        );

        // Draws, and has the shaders change right before the end of the draw.
        let draw = |fx: &mut Fx, primitive: i32, mesh_shader: Option<bool>| {
            let _ = recording::take();
            {
                let mut deps = deps!(fx);
                let mut engine = engine!(fx);
                fx.dm.draw_begin(&mut engine, &mut deps, primitive);
            }
            if let Some(enabled) = mesh_shader {
                set_mesh_shader(fx, enabled);
            }
            let mut deps = deps!(fx);
            let mut engine = engine!(fx);
            fx.dm.draw_end(&mut engine, &mut deps, 0);
            topologies(&recording::take())
        };

        // Without mesh shaders, it is set right away, but only if it changes.
        assert_eq!(draw(&mut fx, 4, None), [TRIANGLES, None]);
        assert_eq!(draw(&mut fx, 4, None), [None]);
        assert_eq!(draw(&mut fx, 0, None), [POINTS, None]);
        // Nothing is known about the first mesh draw at its beginning.
        assert_eq!(draw(&mut fx, 4, Some(true)), [TRIANGLES, LINES]);
        // The ones after it do without.
        assert_eq!(draw(&mut fx, 0, None), [LINES]);
        assert_eq!(draw(&mut fx, 0, None), [LINES]);
        // A draw that turns out to be none gets it before it runs.
        assert_eq!(draw(&mut fx, 4, Some(false)), [TRIANGLES, None]);
        assert_eq!(draw(&mut fx, 4, None), [None]);
        assert_eq!(draw(&mut fx, 4, Some(true)), [LINES]);

        // So do those with other ways to start.
        let _ = recording::take();
        {
            set_mesh_shader(&mut fx, false);
            let mut deps = deps!(fx);
            let mut engine = engine!(fx);
            fx.dm.draw(
                &mut engine,
                &mut deps,
                PrimitiveTopology::Triangles,
                3,
                1,
                0,
                0,
                0,
                false,
            );
        }
        assert_eq!(topologies(&recording::take()), [TRIANGLES, None]);
    }

    #[test]
    fn mesh_draw_batches_update_the_state_once() {
        use super::mesh_probe::{self, MeshCall};

        let mut fx = make_fx();
        enable_rendering(&mut fx.state);
        let run = |fx: &mut Fx, draws: &[(i32, i32)]| {
            let _ = (recording::take(), mesh_probe::take());
            let mut deps = deps!(fx);
            let mut engine = engine!(fx);
            fx.dm.draw_mesh_tasks_batch(&mut engine, &mut deps, draws);
            mesh_probe::take()
        };
        // The first state update sets the shaders.
        run(&mut fx, &[(0, 1)]);
        set_mesh_shader(&mut fx, true);

        let draws: Vec<(i32, i32)> = (0..64).map(|n| (n, 1)).collect();
        assert_eq!(
            run(&mut fx, &draws),
            [MeshCall::UpdateState, MeshCall::Draw(draws)]
        );
        // The outputs of all draws were rasterized together.
        assert_eq!(
            topologies(&recording::take()),
            [Some(PrimitiveTopology::Lines)]
        );
        assert_eq!(run(&mut fx, &[]), []);

        // Draws that wait for more instances come first, with their own topology.
        set_mesh_shader(&mut fx, false);
        fx.draw.vs_uses_instance_id = true;
        {
            let mut deps = deps!(fx);
            let mut engine = engine!(fx);
            fx.dm.draw_begin(&mut engine, &mut deps, 4);
            fx.dm.draw_end(&mut engine, &mut deps, 0);
        }
        assert!(fx.dm.has_deferred_draws());
        run(&mut fx, &[(0, 1)]);
        assert!(!fx.dm.has_deferred_draws());
        assert_eq!(draws_and_points(&recording::take()), [false, true]);
    }

    /// Returns for each draw (`false`) and change of the topology to points (`true`)
    /// where it is in `calls`.
    fn draws_and_points(calls: &[PipelineCall]) -> Vec<bool> {
        topologies(calls)
            .into_iter()
            .map(|topology| topology == Some(PrimitiveTopology::Points))
            .collect()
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

    /// Points the vertex shader to a program that does nothing, in a frame that
    /// does not wait for shaders anymore.
    fn set_background_shader(fx: &mut Fx) {
        const SCHEDULING: u64 = 0x001f_c400_fe20_07f6;
        const EXIT: u64 = 0xe300_0000_0007_000f;
        const PA: u64 = 0x4_0000;
        const VA: u32 = 0x40_0000;

        let mut code = [0u64; 14];
        code[0] = 1 | (1 << 10); // Vertex shader header
        code[10..].copy_from_slice(&[SCHEDULING, EXIT, EXIT, EXIT]);
        fx.mm
            .map(PA, u64::from(VA), 0x1000, crate::memory::PteKind::Pitch);
        fx.phys
            .write_untracked(PA, &code.map(u64::to_le_bytes).concat());
        wr(
            &mut fx.state,
            offset_of!(ThreedClassState, shader_base_address) + 4,
            VA,
        );
        wr(
            &mut fx.state,
            offset_of!(ThreedClassState, rasterize_enable),
            1,
        );
        // `wr` does not mark anything as dirty.
        fx.updater.force_shader_update();
        for _ in 0..10 {
            fx.ctx.advance_frame();
        }
    }

    /// Repeats `draw`, which has to be skipped the first time, until its shader
    /// was compiled. Returns what was drawn in the end.
    fn draw_until_compiled(fx: &mut Fx, mut draw: impl FnMut(&mut Fx)) -> Vec<PipelineCall> {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
        let mut skipped = 0;
        loop {
            let _ = recording::take();
            draw(fx);
            let drawn = draws(&recording::take());
            // The next draw must not take over what this one was.
            assert!(!fx.draw.draw_indexed);
            assert!(!fx.draw.draw_indirect);
            if !fx.draw.shader_compiling {
                assert_ne!(skipped, 0);
                return drawn;
            }
            assert_eq!(drawn, []);
            skipped += 1;
            assert!(std::time::Instant::now() < deadline, "never compiled");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    #[test]
    fn draws_are_skipped_while_their_shader_is_compiling() {
        let mut fx = make_fx_async_skip_draw();
        enable_rendering(&mut fx.state);
        set_background_shader(&mut fx);

        let drawn = draw_until_compiled(&mut fx, |fx| {
            let mut deps = deps!(fx);
            let mut engine = engine!(fx);
            fx.dm.draw(
                &mut engine,
                &mut deps,
                PrimitiveTopology::Triangles,
                36,
                1,
                0,
                0,
                0,
                true,
            );
        });
        assert!(
            matches!(
                drawn[..],
                [PipelineCall::DrawIndexed {
                    index_count: 36,
                    ..
                }]
            ),
            "{drawn:?}",
        );
    }

    #[test]
    fn small_draws_are_never_skipped() {
        let mut fx = make_fx_async_skip_draw();
        enable_rendering(&mut fx.state);
        set_background_shader(&mut fx);

        let _ = recording::take();
        {
            let mut deps = deps!(fx);
            let mut engine = engine!(fx);
            fx.dm.draw(
                &mut engine,
                &mut deps,
                PrimitiveTopology::Triangles,
                6,
                1,
                0,
                0,
                0,
                false,
            );
        }
        assert_eq!(draws(&recording::take()).len(), 1);
        assert_eq!(fx.sc.graphics_programs().len(), 1);
    }

    #[test]
    fn indirect_draws_are_skipped_while_their_shader_is_compiling() {
        let mut fx = make_fx_async_skip_draw();
        enable_rendering(&mut fx.state);
        set_background_shader(&mut fx);
        fx.mm
            .map(0x8_0000, 0x80_0000, 0x1000, crate::memory::PteKind::Pitch);
        let indirect = fx.bc.translate_and_create_multi_buffers(
            &fx.mm,
            0x80_0000,
            0x14,
            BufferStage::Indirect,
        );

        draw_until_compiled(&mut fx, |fx| {
            let mut deps = deps!(fx);
            let mut engine = engine!(fx);
            fx.dm.draw_indirect(
                &mut engine,
                &mut deps,
                PrimitiveTopology::Triangles,
                &indirect,
                &indirect,
                1,
                0x14,
                36,
                IndirectDrawType::INDEXED,
            );
        });
    }

    #[test]
    fn commands_are_looked_up_again_if_the_count_replaces_their_buffer() {
        use std::cell::{Cell, RefCell};

        const COMMANDS: u64 = 0x3000;
        const COUNT: u64 = 0x1000;

        // Returns both ranges, and how often the commands were looked up.
        let resolve = |merged_size: Option<u64>| {
            let (renderer, phys, ctx) = make_test_deps(0x10000);
            let cache = RefCell::new(BufferCache::new(renderer, phys, ctx));
            for address in [COMMANDS, COUNT] {
                let mut cache = cache.borrow_mut();
                cache.create_buffer(address, 0x1000, BufferStage::Indirect);
            }
            let range = |address, size| {
                let cache = cache.borrow();
                cache.get_buffer_range(address, size, BufferStage::Indirect, false)
            };
            let lookups = Cell::new(0);
            let (commands, count) = resolve_commands_and_count(
                || cache.borrow().removal_generation(),
                || {
                    lookups.set(lookups.get() + 1);
                    range(COMMANDS, 0x14)
                },
                || {
                    if let Some(size) = merged_size {
                        let mut cache = cache.borrow_mut();
                        cache.create_buffer(COUNT, size, BufferStage::Indirect);
                    }
                    range(COUNT, 4)
                },
            );
            assert_eq!(commands, range(COMMANDS, 0x14), "is up to date");
            assert_eq!(count, range(COUNT, 4), "is up to date");
            (commands, count, lookups.get())
        };

        for merged_size in [None, Some(0x1000)] {
            let (commands, count, lookups) = resolve(merged_size);
            assert_ne!(commands.handle, count.handle);
            assert_eq!((commands.offset, count.offset, lookups), (0, 0, 1));
        }
        // From the count to the end of the commands.
        let (commands, count, lookups) = resolve(Some(0x3000));
        assert_eq!(commands.handle, count.handle);
        assert_eq!((commands.offset, count.offset, lookups), (0x2000, 0, 2));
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
