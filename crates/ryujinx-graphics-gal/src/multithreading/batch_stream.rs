// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Zero-allocation batched command stream over [`RenderThread`].
//!
//! Accumulates hot-path GAL pipeline, buffer, texture, sync, and presentation
//! commands into a recycled [`CommandBatch`] with contiguous typed arenas so
//! steady-state draws perform zero per-command heap allocations and ship whole
//! batches (up to 512 commands or 256 KiB of inline buffer/texture bytes) across
//! the render-thread channel in one lock-free send.

#![allow(clippy::wildcard_imports)]

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use crossbeam::queue::ArrayQueue;
use parking_lot::{Condvar, Mutex};

use super::render_thread::{RenderBatch, RenderThread};
use crate::enums::*;
use crate::traits::*;
use crate::types::*;

/// Auto-flush threshold in commands per batch (~50-80 draws). Syncs, presents,
/// and synchronous calls flush earlier, so this only bounds uninterrupted runs.
const BATCH_CMD_FLUSH_THRESHOLD: usize = 512;
/// Auto-flush threshold in inline upload bytes per batch.
const BATCH_BYTE_FLUSH_THRESHOLD: usize = 256 * 1024;
/// Maximum byte-arena capacity retained when recycling a batch (prevents one-off
/// multi-MiB texture uploads from pinning excessive slab memory, while keeping
/// steady-state 1080p NV12 video planes up to ~2.1 MiB + UBO slack resident
/// without per-frame OS zero-page fault churn).
const MAX_RECYCLED_BYTE_CAP: usize = 4 * 1024 * 1024;
/// Maximum number of frames queued ahead of the render thread before `present`
/// applies backpressure.
const MAX_QUEUED_PRESENTS: u64 = 2;
/// Number of recycled command batches held in the lock-free slab pool.
const RECYCLE_POOL_CAPACITY: usize = 32;

/// Slice descriptor (`start`, `len`) into one of [`CommandBatch`]'s typed arenas.
#[derive(Clone, Copy)]
pub struct ArenaSlice {
    pub start: u32,
    pub len: u32,
}

impl ArenaSlice {
    #[inline]
    fn new(start: usize, len: usize) -> Self {
        Self {
            start: u32::try_from(start).unwrap_or(u32::MAX),
            len: u32::try_from(len).unwrap_or(0),
        }
    }

    #[inline]
    const fn range(self) -> std::ops::Range<usize> {
        let s = self.start as usize;
        s..s + (self.len as usize)
    }
}

/// Shared async counter slot populated on the render thread when
/// `report_counter` executes, allowing `report_counter` to return immediately
/// without a synchronous round-trip.
pub type AsyncCounterSlot<R> = Arc<OnceLock<Arc<<R as BackendRenderer>::CounterEvent>>>;

/// Typed command enum executed sequentially on the render thread.
pub enum RenderCmd<R: BackendRenderer + 'static> {
    // -- Draws & compute --
    Draw {
        vertex_count: i32,
        instance_count: i32,
        first_vertex: i32,
        first_instance: i32,
    },
    DrawIndexed {
        index_count: i32,
        instance_count: i32,
        first_index: i32,
        first_vertex: i32,
        first_instance: i32,
    },
    DrawIndirect(BufferRange),
    DrawIndirectCount {
        indirect_buffer: BufferRange,
        parameter_buffer: BufferRange,
        max_draw_count: i32,
        stride: i32,
    },
    DrawIndexedIndirect(BufferRange),
    DrawIndexedIndirectCount {
        indirect_buffer: BufferRange,
        parameter_buffer: BufferRange,
        max_draw_count: i32,
        stride: i32,
    },
    DrawTexture {
        texture: Arc<R::Texture>,
        sampler: Arc<R::Sampler>,
        src_region: Extents2DF,
        dst_region: Extents2DF,
    },
    DispatchCompute {
        groups_x: i32,
        groups_y: i32,
        groups_z: i32,
    },
    DispatchComputeIndirect(BufferRange),

    // -- Clears & buffer operations --
    ClearRenderTargetColor {
        index: i32,
        layer: i32,
        layer_count: i32,
        component_mask: u32,
        color: ColorF,
    },
    ClearRenderTargetDepthStencil {
        layer: i32,
        layer_count: i32,
        depth_value: f32,
        depth_mask: bool,
        stencil_value: i32,
        stencil_mask: i32,
    },
    ClearBuffer {
        dest: BufferHandle,
        offset: i32,
        size: i32,
        value: u32,
    },
    CopyBuffer {
        src: BufferHandle,
        dst: BufferHandle,
        src_offset: i32,
        dst_offset: i32,
        size: i32,
    },
    SetBufferData {
        buffer: BufferHandle,
        offset: i32,
        bytes: ArenaSlice,
    },
    DeleteBuffer(BufferHandle),

    // -- Program, render targets, resource bindings --
    SetProgram(Arc<R::Program>),
    SetRenderTargets {
        colors: ArenaSlice,
        depth_stencil: Option<Arc<R::Texture>>,
    },
    SetImage {
        stage: ShaderStage,
        binding: i32,
        texture: Arc<R::Texture>,
    },
    SetImageArray {
        stage: ShaderStage,
        binding: i32,
        array: Arc<R::ImageArray>,
    },
    SetImageArraySeparate {
        stage: ShaderStage,
        set_index: i32,
        array: Arc<R::ImageArray>,
    },
    SetTextureAndSampler {
        stage: ShaderStage,
        binding: i32,
        texture: Arc<R::Texture>,
        sampler: Option<Arc<R::Sampler>>,
    },
    UnbindTexture {
        stage: ShaderStage,
        binding: i32,
    },
    SetTextureArray {
        stage: ShaderStage,
        binding: i32,
        array: Arc<R::TextureArray>,
    },
    SetTextureArraySeparate {
        stage: ShaderStage,
        set_index: i32,
        array: Arc<R::TextureArray>,
    },
    ImageArraySetImages {
        array: Arc<R::ImageArray>,
        index: i32,
        images: ArenaSlice,
    },
    TextureArraySetSamplers {
        array: Arc<R::TextureArray>,
        index: i32,
        samplers: ArenaSlice,
    },
    TextureArraySetTextures {
        array: Arc<R::TextureArray>,
        index: i32,
        textures: ArenaSlice,
    },
    SetStorageBuffers(ArenaSlice),
    SetUniformBuffers(ArenaSlice),
    SetTransformFeedbackBuffers(ArenaSlice),
    SetIndexBuffer {
        buffer: BufferRange,
        index_type: IndexType,
    },
    SetVertexAttribs(ArenaSlice),
    SetVertexBuffers(ArenaSlice),

    // -- Fixed-function pipeline state --
    SetPrimitiveTopology(PrimitiveTopology),
    SetBlendState {
        index: i32,
        blend: BlendDescriptor,
    },
    SetBlendStateAdvanced(AdvancedBlendDescriptor),
    SetDepthBias {
        enables: PolygonModeMask,
        factor: f32,
        units: f32,
        clamp: f32,
    },
    SetDepthClamp(bool),
    SetDepthMode(DepthMode),
    SetDepthTest(DepthTestDescriptor),
    SetFaceCulling {
        enable: bool,
        face: Face,
    },
    SetFrontFace(FrontFace),
    SetAlphaTest {
        enable: bool,
        reference: f32,
        op: CompareOp,
    },
    SetLineParameters {
        width: f32,
        smooth: bool,
    },
    SetLogicOpState {
        enable: bool,
        op: LogicalOp,
    },
    SetMultisampleState(MultisampleDescriptor),
    SetPatchParameters {
        vertices: i32,
        outer: ArenaSlice,
        inner: ArenaSlice,
    },
    SetPointParameters {
        size: f32,
        is_program_point_size: bool,
        enable_point_sprite: bool,
        origin: Origin,
    },
    SetPolygonMode {
        front_mode: PolygonMode,
        back_mode: PolygonMode,
    },
    SetPrimitiveRestart {
        enable: bool,
        index: i32,
    },
    SetRasterizerDiscard(bool),
    SetRenderTargetColorMasks(ArenaSlice),
    SetScissors(ArenaSlice),
    SetStencilTest(StencilTestDescriptor),
    SetUserClipDistance {
        index: i32,
        enable_clip: bool,
    },
    SetViewports(ArenaSlice),

    // -- Barriers, transform feedback, conditional rendering --
    Barrier,
    CommandBufferBarrier,
    TextureBarrier,
    TextureBarrierTiled,
    BeginTransformFeedback(PrimitiveTopology),
    EndTransformFeedback,
    BeginHostConditionalRenderingValue {
        value: AsyncCounterSlot<R>,
        compare: u64,
        is_equal: bool,
    },
    BeginHostConditionalRenderingEvent {
        value: AsyncCounterSlot<R>,
        compare: AsyncCounterSlot<R>,
        is_equal: bool,
    },
    EndHostConditionalRendering,

    // -- Sync, counters, presentation --
    CreateSync {
        id: u64,
        strict: bool,
    },
    UpdateCounters,
    PreFrame,
    ResetCounter(CounterType),
    ReportCounter {
        slot: AsyncCounterSlot<R>,
        counter_type: CounterType,
        divisor: f32,
        host_reserved: bool,
    },
    CounterSetInvalid {
        slot: AsyncCounterSlot<R>,
        value: bool,
    },
    Present {
        texture: Arc<R::Texture>,
        crop: ImageCrop,
        swap_buffers: Box<dyn FnOnce() + Send>,
        seq: u64,
    },

    // -- Texture operations & deferred backend drops --
    TextureSetData {
        texture: Arc<R::Texture>,
        data: Vec<u8>,
    },
    TextureSetDataSlice {
        texture: Arc<R::Texture>,
        bytes: ArenaSlice,
    },
    TextureClearZero(Arc<R::Texture>),
    TextureCopyTo {
        src: Arc<R::Texture>,
        dst: Arc<R::Texture>,
        first_layer: i32,
        first_level: i32,
    },
    TextureCopyToLayer {
        src: Arc<R::Texture>,
        dst: Arc<R::Texture>,
        src_layer: i32,
        dst_layer: i32,
        src_level: i32,
        dst_level: i32,
    },
    TextureCopyToRegion {
        src: Arc<R::Texture>,
        dst: Arc<R::Texture>,
        src_region: Extents2D,
        dst_region: Extents2D,
        linear_filter: bool,
    },
    TextureCopyToRegionSrgbToLinear {
        src: Arc<R::Texture>,
        dst: Arc<R::Texture>,
        src_region: Extents2D,
        dst_region: Extents2D,
        linear_filter: bool,
    },
    TextureCopyToBuffer {
        src: Arc<R::Texture>,
        range: BufferRange,
        layer: i32,
        level: i32,
        stride: i32,
    },
    TextureSetStorage {
        texture: Arc<R::Texture>,
        buffer: BufferRange,
    },
    TextureRelease(Arc<R::Texture>),
    DropTexture(Arc<R::Texture>),
    DropSampler(Arc<R::Sampler>),
    DropProgram(Arc<R::Program>),
    DropCounter(AsyncCounterSlot<R>),
    DropImageArray(Arc<R::ImageArray>),
    DropTextureArray(Arc<R::TextureArray>),

    // -- Fallback for infrequent commands --
    Custom(Box<dyn FnOnce(&mut R) + Send>),
}

/// A reusable slab of batched GAL commands and their inline slice arenas.
pub struct CommandBatch<R: BackendRenderer + 'static> {
    pub cmds: Vec<RenderCmd<R>>,
    pub bytes: Vec<u8>,
    pub buf_assigns: Vec<BufferAssignment>,
    pub vb_descs: Vec<VertexBufferDescriptor>,
    pub va_descs: Vec<VertexAttribDescriptor>,
    pub scissors: Vec<Rectangle<i32>>,
    pub viewports: Vec<Viewport>,
    pub color_masks: Vec<u32>,
    pub buf_ranges: Vec<BufferRange>,
    pub rt_colors: Vec<Option<Arc<R::Texture>>>,
    pub textures: Vec<Arc<R::Texture>>,
    pub samplers: Vec<Arc<R::Sampler>>,
    pub f32s: Vec<f32>,
    /// Stream to signal and recycle into. Set only while the batch is in flight:
    /// a pooled batch holding it would form a reference cycle with the pool.
    shared: Option<Arc<StreamShared<R>>>,
}

/// Invoke `f` with borrowed references to every `Arc` in `items`, without
/// allocating for the short runs array updates are made of.
fn with_refs<T>(items: &[Arc<T>], f: impl FnOnce(&[&T])) {
    const INLINE: usize = 16;
    let Some(last) = items.last() else {
        return;
    };
    if items.len() <= INLINE {
        let refs: [&T; INLINE] =
            std::array::from_fn(|i| items.get(i).map_or(&**last, |item| &**item));
        f(&refs[..items.len()]);
    } else {
        let refs: Vec<&T> = items.iter().map(AsRef::as_ref).collect();
        f(&refs);
    }
}

impl<R: BackendRenderer + 'static> CommandBatch<R> {
    fn new() -> Self {
        Self {
            cmds: Vec::with_capacity(BATCH_CMD_FLUSH_THRESHOLD + 8),
            bytes: Vec::new(),
            buf_assigns: Vec::new(),
            vb_descs: Vec::new(),
            va_descs: Vec::new(),
            scissors: Vec::new(),
            viewports: Vec::new(),
            color_masks: Vec::new(),
            buf_ranges: Vec::new(),
            rt_colors: Vec::new(),
            textures: Vec::new(),
            samplers: Vec::new(),
            f32s: Vec::new(),
            shared: None,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.cmds.is_empty()
    }

    #[inline]
    pub fn should_flush(&self) -> bool {
        self.cmds.len() >= BATCH_CMD_FLUSH_THRESHOLD
            || self.bytes.len() >= BATCH_BYTE_FLUSH_THRESHOLD
    }

    #[inline]
    pub(crate) fn push_bytes(&mut self, data: &[u8]) -> ArenaSlice {
        let start = self.bytes.len();
        self.bytes.extend_from_slice(data);
        ArenaSlice::new(start, data.len())
    }

    #[inline]
    pub(crate) fn push_buf_assigns(&mut self, data: &[BufferAssignment]) -> ArenaSlice {
        let start = self.buf_assigns.len();
        self.buf_assigns.extend_from_slice(data);
        ArenaSlice::new(start, data.len())
    }

    #[inline]
    pub(crate) fn push_vb_descs(&mut self, data: &[VertexBufferDescriptor]) -> ArenaSlice {
        let start = self.vb_descs.len();
        self.vb_descs.extend_from_slice(data);
        ArenaSlice::new(start, data.len())
    }

    #[inline]
    pub(crate) fn push_va_descs(&mut self, data: &[VertexAttribDescriptor]) -> ArenaSlice {
        let start = self.va_descs.len();
        self.va_descs.extend_from_slice(data);
        ArenaSlice::new(start, data.len())
    }

    #[inline]
    pub(crate) fn push_scissors(&mut self, data: &[Rectangle<i32>]) -> ArenaSlice {
        let start = self.scissors.len();
        self.scissors.extend_from_slice(data);
        ArenaSlice::new(start, data.len())
    }

    #[inline]
    pub(crate) fn push_viewports(&mut self, data: &[Viewport]) -> ArenaSlice {
        let start = self.viewports.len();
        self.viewports.extend_from_slice(data);
        ArenaSlice::new(start, data.len())
    }

    #[inline]
    pub(crate) fn push_color_masks(&mut self, data: &[u32]) -> ArenaSlice {
        let start = self.color_masks.len();
        self.color_masks.extend_from_slice(data);
        ArenaSlice::new(start, data.len())
    }

    #[inline]
    pub(crate) fn push_buf_ranges(&mut self, data: &[BufferRange]) -> ArenaSlice {
        let start = self.buf_ranges.len();
        self.buf_ranges.extend_from_slice(data);
        ArenaSlice::new(start, data.len())
    }

    #[inline]
    pub(crate) fn push_f32s(&mut self, data: &[f32]) -> ArenaSlice {
        let start = self.f32s.len();
        self.f32s.extend_from_slice(data);
        ArenaSlice::new(start, data.len())
    }

    #[inline]
    pub(crate) fn push_rt_colors(&mut self, colors: &[Option<&Arc<R::Texture>>]) -> ArenaSlice {
        let start = self.rt_colors.len();
        self.rt_colors
            .extend(colors.iter().map(|slot| slot.map(Arc::clone)));
        ArenaSlice::new(start, colors.len())
    }

    #[inline]
    pub(crate) fn push_textures<'a>(
        &mut self,
        textures: impl ExactSizeIterator<Item = &'a Arc<R::Texture>>,
    ) -> ArenaSlice {
        let slice = ArenaSlice::new(self.textures.len(), textures.len());
        self.textures.extend(textures.map(Arc::clone));
        slice
    }

    #[inline]
    pub(crate) fn push_samplers<'a>(
        &mut self,
        samplers: impl ExactSizeIterator<Item = &'a Arc<R::Sampler>>,
    ) -> ArenaSlice {
        let slice = ArenaSlice::new(self.samplers.len(), samplers.len());
        self.samplers.extend(samplers.map(Arc::clone));
        slice
    }

    fn clear(&mut self) {
        self.cmds.clear();
        self.bytes.clear();
        if self.bytes.capacity() > MAX_RECYCLED_BYTE_CAP {
            self.bytes.shrink_to(MAX_RECYCLED_BYTE_CAP);
        }
        self.buf_assigns.clear();
        self.vb_descs.clear();
        self.va_descs.clear();
        self.scissors.clear();
        self.viewports.clear();
        self.color_masks.clear();
        self.buf_ranges.clear();
        self.rt_colors.clear();
        self.textures.clear();
        self.samplers.clear();
        self.f32s.clear();
    }

    #[allow(clippy::too_many_lines)]
    fn execute(&mut self, r: &mut R, shared: &StreamShared<R>) {
        for cmd in self.cmds.drain(..) {
            match cmd {
                RenderCmd::Draw {
                    vertex_count,
                    instance_count,
                    first_vertex,
                    first_instance,
                } => r
                    .pipeline()
                    .draw(vertex_count, instance_count, first_vertex, first_instance),
                RenderCmd::DrawIndexed {
                    index_count,
                    instance_count,
                    first_index,
                    first_vertex,
                    first_instance,
                } => r.pipeline().draw_indexed(
                    index_count,
                    instance_count,
                    first_index,
                    first_vertex,
                    first_instance,
                ),
                RenderCmd::DrawIndirect(buf) => r.pipeline().draw_indirect(buf),
                RenderCmd::DrawIndirectCount {
                    indirect_buffer,
                    parameter_buffer,
                    max_draw_count,
                    stride,
                } => r.pipeline().draw_indirect_count(
                    indirect_buffer,
                    parameter_buffer,
                    max_draw_count,
                    stride,
                ),
                RenderCmd::DrawIndexedIndirect(buf) => r.pipeline().draw_indexed_indirect(buf),
                RenderCmd::DrawIndexedIndirectCount {
                    indirect_buffer,
                    parameter_buffer,
                    max_draw_count,
                    stride,
                } => r.pipeline().draw_indexed_indirect_count(
                    indirect_buffer,
                    parameter_buffer,
                    max_draw_count,
                    stride,
                ),
                RenderCmd::DrawTexture {
                    texture,
                    sampler,
                    src_region,
                    dst_region,
                } => r
                    .pipeline()
                    .draw_texture(&texture, &sampler, src_region, dst_region),
                RenderCmd::DispatchCompute {
                    groups_x,
                    groups_y,
                    groups_z,
                } => r.pipeline().dispatch_compute(groups_x, groups_y, groups_z),
                RenderCmd::DispatchComputeIndirect(buf) => {
                    r.pipeline().dispatch_compute_indirect(buf);
                }
                RenderCmd::ClearRenderTargetColor {
                    index,
                    layer,
                    layer_count,
                    component_mask,
                    color,
                } => r.pipeline().clear_render_target_color(
                    index,
                    layer,
                    layer_count,
                    component_mask,
                    color,
                ),
                RenderCmd::ClearRenderTargetDepthStencil {
                    layer,
                    layer_count,
                    depth_value,
                    depth_mask,
                    stencil_value,
                    stencil_mask,
                } => r.pipeline().clear_render_target_depth_stencil(
                    layer,
                    layer_count,
                    depth_value,
                    depth_mask,
                    stencil_value,
                    stencil_mask,
                ),
                RenderCmd::ClearBuffer {
                    dest,
                    offset,
                    size,
                    value,
                } => r.pipeline().clear_buffer(dest, offset, size, value),
                RenderCmd::CopyBuffer {
                    src,
                    dst,
                    src_offset,
                    dst_offset,
                    size,
                } => r
                    .pipeline()
                    .copy_buffer(src, dst, src_offset, dst_offset, size),
                RenderCmd::SetBufferData {
                    buffer,
                    offset,
                    bytes,
                } => r.set_buffer_data(buffer, offset, &self.bytes[bytes.range()]),
                RenderCmd::DeleteBuffer(buffer) => r.delete_buffer(buffer),
                RenderCmd::SetProgram(program) => r.pipeline().set_program(&program),
                RenderCmd::SetRenderTargets {
                    colors,
                    depth_stencil,
                } => {
                    let slots = &self.rt_colors[colors.range()];
                    let mut inline: [Option<&R::Texture>; 8] = [None; 8];
                    if let Some(refs) = inline.get_mut(..slots.len()) {
                        for (dst, slot) in refs.iter_mut().zip(slots) {
                            *dst = slot.as_deref();
                        }
                        r.pipeline()
                            .set_render_targets(refs, depth_stencil.as_deref());
                    } else {
                        let refs: Vec<Option<&R::Texture>> =
                            slots.iter().map(Option::as_deref).collect();
                        r.pipeline()
                            .set_render_targets(&refs, depth_stencil.as_deref());
                    }
                }
                RenderCmd::SetImage {
                    stage,
                    binding,
                    texture,
                } => r.pipeline().set_image(stage, binding, &texture),
                RenderCmd::SetImageArray {
                    stage,
                    binding,
                    array,
                } => r.pipeline().set_image_array(stage, binding, &array),
                RenderCmd::SetImageArraySeparate {
                    stage,
                    set_index,
                    array,
                } => r
                    .pipeline()
                    .set_image_array_separate(stage, set_index, &array),
                RenderCmd::SetTextureAndSampler {
                    stage,
                    binding,
                    texture,
                    sampler,
                } => r.pipeline().set_texture_and_sampler(
                    stage,
                    binding,
                    &texture,
                    sampler.as_deref(),
                ),
                RenderCmd::UnbindTexture { stage, binding } => {
                    r.pipeline().unbind_texture(stage, binding);
                }
                RenderCmd::SetTextureArray {
                    stage,
                    binding,
                    array,
                } => r.pipeline().set_texture_array(stage, binding, &array),
                RenderCmd::SetTextureArraySeparate {
                    stage,
                    set_index,
                    array,
                } => r
                    .pipeline()
                    .set_texture_array_separate(stage, set_index, &array),
                RenderCmd::ImageArraySetImages {
                    array,
                    index,
                    images,
                } => with_refs(&self.textures[images.range()], |refs| {
                    array.set_images(index, refs);
                }),
                RenderCmd::TextureArraySetSamplers {
                    array,
                    index,
                    samplers,
                } => with_refs(&self.samplers[samplers.range()], |refs| {
                    array.set_samplers(index, refs);
                }),
                RenderCmd::TextureArraySetTextures {
                    array,
                    index,
                    textures,
                } => with_refs(&self.textures[textures.range()], |refs| {
                    array.set_textures(index, refs);
                }),
                RenderCmd::SetStorageBuffers(s) => {
                    r.pipeline()
                        .set_storage_buffers(&self.buf_assigns[s.range()]);
                }
                RenderCmd::SetUniformBuffers(s) => {
                    r.pipeline()
                        .set_uniform_buffers(&self.buf_assigns[s.range()]);
                }
                RenderCmd::SetTransformFeedbackBuffers(s) => {
                    r.pipeline()
                        .set_transform_feedback_buffers(&self.buf_ranges[s.range()]);
                }
                RenderCmd::SetIndexBuffer { buffer, index_type } => {
                    r.pipeline().set_index_buffer(buffer, index_type);
                }
                RenderCmd::SetVertexAttribs(s) => {
                    r.pipeline().set_vertex_attribs(&self.va_descs[s.range()]);
                }
                RenderCmd::SetVertexBuffers(s) => {
                    r.pipeline().set_vertex_buffers(&self.vb_descs[s.range()]);
                }
                RenderCmd::SetPrimitiveTopology(t) => r.pipeline().set_primitive_topology(t),
                RenderCmd::SetBlendState { index, blend } => {
                    r.pipeline().set_blend_state(index, blend);
                }
                RenderCmd::SetBlendStateAdvanced(b) => r.pipeline().set_blend_state_advanced(b),
                RenderCmd::SetDepthBias {
                    enables,
                    factor,
                    units,
                    clamp,
                } => r.pipeline().set_depth_bias(enables, factor, units, clamp),
                RenderCmd::SetDepthClamp(c) => r.pipeline().set_depth_clamp(c),
                RenderCmd::SetDepthMode(m) => r.pipeline().set_depth_mode(m),
                RenderCmd::SetDepthTest(dt) => r.pipeline().set_depth_test(dt),
                RenderCmd::SetFaceCulling { enable, face } => {
                    r.pipeline().set_face_culling(enable, face);
                }
                RenderCmd::SetFrontFace(ff) => r.pipeline().set_front_face(ff),
                RenderCmd::SetAlphaTest {
                    enable,
                    reference,
                    op,
                } => r.pipeline().set_alpha_test(enable, reference, op),
                RenderCmd::SetLineParameters { width, smooth } => {
                    r.pipeline().set_line_parameters(width, smooth);
                }
                RenderCmd::SetLogicOpState { enable, op } => {
                    r.pipeline().set_logic_op_state(enable, op);
                }
                RenderCmd::SetMultisampleState(ms) => r.pipeline().set_multisample_state(ms),
                RenderCmd::SetPatchParameters {
                    vertices,
                    outer,
                    inner,
                } => r.pipeline().set_patch_parameters(
                    vertices,
                    &self.f32s[outer.range()],
                    &self.f32s[inner.range()],
                ),
                RenderCmd::SetPointParameters {
                    size,
                    is_program_point_size,
                    enable_point_sprite,
                    origin,
                } => r.pipeline().set_point_parameters(
                    size,
                    is_program_point_size,
                    enable_point_sprite,
                    origin,
                ),
                RenderCmd::SetPolygonMode {
                    front_mode,
                    back_mode,
                } => r.pipeline().set_polygon_mode(front_mode, back_mode),
                RenderCmd::SetPrimitiveRestart { enable, index } => {
                    r.pipeline().set_primitive_restart(enable, index);
                }
                RenderCmd::SetRasterizerDiscard(d) => r.pipeline().set_rasterizer_discard(d),
                RenderCmd::SetRenderTargetColorMasks(s) => r
                    .pipeline()
                    .set_render_target_color_masks(&self.color_masks[s.range()]),
                RenderCmd::SetScissors(s) => r.pipeline().set_scissors(&self.scissors[s.range()]),
                RenderCmd::SetStencilTest(st) => r.pipeline().set_stencil_test(st),
                RenderCmd::SetUserClipDistance { index, enable_clip } => {
                    r.pipeline().set_user_clip_distance(index, enable_clip);
                }
                RenderCmd::SetViewports(s) => {
                    r.pipeline().set_viewports(&self.viewports[s.range()]);
                }
                RenderCmd::Barrier => r.pipeline().barrier(),
                RenderCmd::CommandBufferBarrier => r.pipeline().command_buffer_barrier(),
                RenderCmd::TextureBarrier => r.pipeline().texture_barrier(),
                RenderCmd::TextureBarrierTiled => r.pipeline().texture_barrier_tiled(),
                RenderCmd::BeginTransformFeedback(t) => r.pipeline().begin_transform_feedback(t),
                RenderCmd::EndTransformFeedback => r.pipeline().end_transform_feedback(),
                // The slots are filled: `ReportCounter` was queued ahead of any use of
                // the counter it returned.
                RenderCmd::BeginHostConditionalRenderingValue {
                    value,
                    compare,
                    is_equal,
                } => {
                    if let Some(value) = value.get() {
                        r.pipeline()
                            .begin_host_conditional_rendering_value(value, compare, is_equal);
                    }
                }
                RenderCmd::BeginHostConditionalRenderingEvent {
                    value,
                    compare,
                    is_equal,
                } => {
                    if let (Some(value), Some(compare)) = (value.get(), compare.get()) {
                        r.pipeline()
                            .begin_host_conditional_rendering_event(value, compare, is_equal);
                    }
                }
                RenderCmd::EndHostConditionalRendering => {
                    r.pipeline().end_host_conditional_rendering();
                }
                RenderCmd::CreateSync { id, strict } => {
                    r.create_sync(id, strict);
                    shared.sync_sig.notify_created(id);
                }
                RenderCmd::UpdateCounters => r.update_counters(),
                RenderCmd::PreFrame => r.pre_frame(),
                RenderCmd::ResetCounter(ct) => r.reset_counter(ct),
                RenderCmd::ReportCounter {
                    slot,
                    counter_type,
                    divisor,
                    host_reserved,
                } => {
                    let ev = r.report_counter(counter_type, divisor, host_reserved);
                    shared
                        .host_predicates
                        .note(ev.supports_host_conditional_rendering());
                    let _ = slot.set(Arc::new(ev));
                }
                RenderCmd::CounterSetInvalid { slot, value } => {
                    if let Some(ev) = slot.get() {
                        ev.set_invalid(value);
                    }
                }
                RenderCmd::Present {
                    texture,
                    crop,
                    swap_buffers,
                    seq,
                } => {
                    r.window().present(&texture, crop, swap_buffers);
                    shared.present_sig.notify_done(seq);
                }
                RenderCmd::TextureSetData { texture, data } => texture.set_data(data),
                RenderCmd::TextureSetDataSlice { texture, bytes } => {
                    texture.set_data_slice(&self.bytes[bytes.range()]);
                }
                RenderCmd::TextureClearZero(texture) => {
                    let _ = texture.clear_zero();
                }
                RenderCmd::TextureCopyTo {
                    src,
                    dst,
                    first_layer,
                    first_level,
                } => src.copy_to(&dst, first_layer, first_level),
                RenderCmd::TextureCopyToLayer {
                    src,
                    dst,
                    src_layer,
                    dst_layer,
                    src_level,
                    dst_level,
                } => src.copy_to_layer(&dst, src_layer, dst_layer, src_level, dst_level),
                RenderCmd::TextureCopyToRegion {
                    src,
                    dst,
                    src_region,
                    dst_region,
                    linear_filter,
                } => src.copy_to_region(&dst, src_region, dst_region, linear_filter),
                RenderCmd::TextureCopyToRegionSrgbToLinear {
                    src,
                    dst,
                    src_region,
                    dst_region,
                    linear_filter,
                } => src.copy_to_region_srgb_to_linear(&dst, src_region, dst_region, linear_filter),
                RenderCmd::TextureCopyToBuffer {
                    src,
                    range,
                    layer,
                    level,
                    stride,
                } => src.copy_to_buffer(range, layer, level, stride),
                RenderCmd::TextureSetStorage { texture, buffer } => texture.set_storage(buffer),
                RenderCmd::TextureRelease(texture) => texture.release(),
                RenderCmd::DropTexture(t) => drop(t),
                RenderCmd::DropSampler(s) => drop(s),
                RenderCmd::DropProgram(p) => drop(p),
                RenderCmd::DropCounter(c) => drop(c),
                RenderCmd::DropImageArray(a) => drop(a),
                RenderCmd::DropTextureArray(a) => drop(a),
                RenderCmd::Custom(f) => f(r),
            }
        }
    }
}

impl<R: BackendRenderer + 'static> RenderBatch<R> for CommandBatch<R> {
    fn run(mut self: Box<Self>, renderer: &mut R) {
        let Some(shared) = self.shared.take() else {
            return;
        };
        self.execute(renderer, &shared);
        self.clear();
        let _ = shared.recycle.push(self);
    }
}

/// Tracks the highest `create_sync(id)` processed by the render thread so
/// external threads calling `wait_sync(id)` can wait only for sync creation
/// and then wait on the GPU timeline semaphore directly without blocking
/// the render thread.
struct SyncSignal {
    /// Highest `id + 1` queued by producer (`0` = none).
    queued_max: AtomicU64,
    /// Highest `id + 1` created on the render thread (`0` = none).
    done_fast: AtomicU64,
    /// Shutdown flag to wake any waiters.
    closed: AtomicBool,
    /// Condition variable paired with `done_fast`.
    cv: (Mutex<u64>, Condvar),
}

impl SyncSignal {
    const fn new() -> Self {
        Self {
            queued_max: AtomicU64::new(0),
            done_fast: AtomicU64::new(0),
            closed: AtomicBool::new(false),
            cv: (Mutex::new(0), Condvar::new()),
        }
    }

    #[inline]
    fn note_queued(&self, id: u64) {
        self.queued_max
            .fetch_max(id.saturating_add(1), Ordering::Release);
    }

    #[inline]
    fn notify_created(&self, id: u64) {
        let next = id.saturating_add(1);
        let mut guard = self.cv.0.lock();
        if next > *guard {
            *guard = next;
            self.done_fast.store(next, Ordering::Release);
            drop(guard);
            self.cv.1.notify_all();
        }
    }

    fn wait_created(&self, id: u64) {
        let target = id
            .saturating_add(1)
            .min(self.queued_max.load(Ordering::Acquire));
        if target == 0 || self.done_fast.load(Ordering::Acquire) >= target {
            return;
        }
        let mut guard = self.cv.0.lock();
        while *guard < target && !self.closed.load(Ordering::Acquire) {
            self.cv.1.wait(&mut guard);
        }
    }

    fn close(&self) {
        self.closed.store(true, Ordering::Release);
        let _guard = self.cv.0.lock();
        self.cv.1.notify_all();
    }
}

/// Tracks presented frames completed on the render thread for bounded
/// producer backpressure (`<= MAX_QUEUED_PRESENTS` frames ahead).
struct PresentSignal {
    queued: AtomicU64,
    done_fast: AtomicU64,
    closed: AtomicBool,
    cv: (Mutex<u64>, Condvar),
}

impl PresentSignal {
    const fn new() -> Self {
        Self {
            queued: AtomicU64::new(0),
            done_fast: AtomicU64::new(0),
            closed: AtomicBool::new(false),
            cv: (Mutex::new(0), Condvar::new()),
        }
    }

    #[inline]
    fn next_seq(&self) -> u64 {
        self.queued.fetch_add(1, Ordering::AcqRel).saturating_add(1)
    }

    #[inline]
    fn notify_done(&self, seq: u64) {
        let mut guard = self.cv.0.lock();
        if seq > *guard {
            *guard = seq;
            self.done_fast.store(seq, Ordering::Release);
            drop(guard);
            self.cv.1.notify_all();
        }
    }

    fn wait_backpressure(&self, seq: u64) {
        let min_done = seq.saturating_sub(MAX_QUEUED_PRESENTS);
        if min_done == 0 || self.done_fast.load(Ordering::Acquire) >= min_done {
            return;
        }
        let mut guard = self.cv.0.lock();
        while *guard < min_done && !self.closed.load(Ordering::Acquire) {
            self.cv.1.wait(&mut guard);
        }
    }

    fn close(&self) {
        self.closed.store(true, Ordering::Release);
        let _guard = self.cv.0.lock();
        self.cv.1.notify_all();
    }
}

/// Whether the backend can predicate draws on its counters, learned from the ones
/// reported so far. Lets a predicate be queued for a counter that is itself still
/// waiting in the stream.
struct HostPredicateSupport(AtomicU8);

impl HostPredicateSupport {
    const UNKNOWN: u8 = 0;
    const SUPPORTED: u8 = 1;
    /// Final: one counter without support means the others cannot vouch for it.
    const UNSUPPORTED: u8 = 2;

    const fn new() -> Self {
        Self(AtomicU8::new(Self::UNKNOWN))
    }

    /// Note whether a newly reported counter supports predication.
    #[inline]
    fn note(&self, supported: bool) {
        self.0.fetch_max(
            if supported {
                Self::SUPPORTED
            } else {
                Self::UNSUPPORTED
            },
            Ordering::AcqRel,
        );
    }

    /// Whether every counter so far (and at least one) supports predication.
    #[inline]
    fn get(&self) -> bool {
        self.0.load(Ordering::Acquire) == Self::SUPPORTED
    }
}

/// State shared between the producer side of a [`BatchStream`] and its batches
/// executing on the render thread.
struct StreamShared<R: BackendRenderer + 'static> {
    recycle: ArrayQueue<Box<CommandBatch<R>>>,
    sync_sig: SyncSignal,
    present_sig: PresentSignal,
    host_predicates: HostPredicateSupport,
}

/// Batched command stream shared by [`super::ThreadedRenderer`],
/// [`super::ThreadedPipeline`], [`super::ThreadedWindow`], and all `Threaded*`
/// resource proxies.
pub struct BatchStream<R: BackendRenderer + 'static> {
    thread: Arc<RenderThread<R>>,
    current: Mutex<Box<CommandBatch<R>>>,
    shared: Arc<StreamShared<R>>,
    direct_reads_safe: bool,
}

impl<R: BackendRenderer + 'static> BatchStream<R> {
    pub(crate) fn new(thread: Arc<RenderThread<R>>, direct_reads_safe: bool) -> Self {
        Self {
            thread,
            current: Mutex::new(Box::new(CommandBatch::new())),
            shared: Arc::new(StreamShared {
                recycle: ArrayQueue::new(RECYCLE_POOL_CAPACITY),
                sync_sig: SyncSignal::new(),
                present_sig: PresentSignal::new(),
                host_predicates: HostPredicateSupport::new(),
            }),
            direct_reads_safe,
        }
    }

    #[inline]
    pub(crate) const fn thread(&self) -> &Arc<RenderThread<R>> {
        &self.thread
    }

    #[inline]
    pub(crate) const fn direct_reads_safe(&self) -> bool {
        self.direct_reads_safe
    }

    /// Whether draws can be predicated on the counter in `slot`, without waiting for
    /// the render thread to create it. `false` if that is not known yet.
    #[inline]
    pub(crate) fn supports_host_predicate(&self, slot: &AsyncCounterSlot<R>) -> bool {
        slot.get().map_or_else(
            || self.shared.host_predicates.get(),
            |counter| counter.supports_host_conditional_rendering(),
        )
    }

    fn take_recycled(&self) -> Box<CommandBatch<R>> {
        self.shared
            .recycle
            .pop()
            .unwrap_or_else(|| Box::new(CommandBatch::new()))
    }

    fn ship_batch(&self, mut batch: Box<CommandBatch<R>>) {
        if batch.is_empty() {
            let _ = self.shared.recycle.push(batch);
            return;
        }
        batch.shared = Some(Arc::clone(&self.shared));
        self.thread.run_batch(batch);
    }

    /// Push a single command into the active batch, auto-flushing if the batch
    /// reaches its command or byte threshold.
    #[inline]
    #[allow(clippy::significant_drop_tightening)]
    pub(crate) fn push(&self, cmd: RenderCmd<R>) {
        if self.thread.is_closed() {
            return;
        }
        let mut batch = self.current.lock();
        batch.cmds.push(cmd);
        if batch.should_flush() {
            let full = std::mem::replace(&mut *batch, self.take_recycled());
            // Ship while still holding `current` so concurrent flush/invoke
            // callers can never overtake this batch in the channel.
            self.ship_batch(full);
        }
    }

    /// Mutate the active batch to append inline arena data + command(s),
    /// auto-flushing if the batch reaches its threshold.
    #[inline]
    #[allow(clippy::significant_drop_tightening)]
    pub(crate) fn with_batch(&self, f: impl FnOnce(&mut CommandBatch<R>)) {
        if self.thread.is_closed() {
            return;
        }
        let mut batch = self.current.lock();
        f(&mut batch);
        if batch.should_flush() {
            let full = std::mem::replace(&mut *batch, self.take_recycled());
            self.ship_batch(full);
        }
    }

    /// Queue a `CreateSync` command and flush immediately so external threads
    /// calling `wait_sync` observe it with minimal latency.
    #[allow(clippy::significant_drop_tightening)]
    pub(crate) fn push_create_sync(&self, id: u64, strict: bool) {
        if self.thread.is_closed() {
            return;
        }
        self.shared.sync_sig.note_queued(id);
        let mut cur = self.current.lock();
        cur.cmds.push(RenderCmd::CreateSync { id, strict });
        let batch = std::mem::replace(&mut *cur, self.take_recycled());
        self.ship_batch(batch);
    }

    /// Flush any pending batch and wait until `CreateSync(id)` has executed on
    /// the render thread (without blocking the render thread on the GPU wait).
    pub(crate) fn wait_sync_created(&self, id: u64) {
        self.flush();
        self.shared.sync_sig.wait_created(id);
    }

    /// Queue a `Present` command, flush immediately, and apply bounded
    /// frame-in-flight backpressure.
    #[allow(clippy::significant_drop_tightening)]
    pub(crate) fn push_present(
        &self,
        texture: Arc<R::Texture>,
        crop: ImageCrop,
        swap_buffers: Box<dyn FnOnce() + Send>,
    ) {
        if self.thread.is_closed() {
            return;
        }
        let seq = self.shared.present_sig.next_seq();
        {
            let mut cur = self.current.lock();
            cur.cmds.push(RenderCmd::Present {
                texture,
                crop,
                swap_buffers,
                seq,
            });
            let batch = std::mem::replace(&mut *cur, self.take_recycled());
            self.ship_batch(batch);
        }
        self.shared.present_sig.wait_backpressure(seq);
    }

    /// Flush all buffered commands to the render thread without blocking.
    #[allow(clippy::significant_drop_tightening)]
    pub(crate) fn flush(&self) {
        let mut cur = self.current.lock();
        if cur.is_empty() {
            return;
        }
        let batch = std::mem::replace(&mut *cur, self.take_recycled());
        self.ship_batch(batch);
    }

    /// Queue a custom closure onto the batch stream (preserves strict FIFO
    /// ordering relative to typed batched commands).
    #[inline]
    pub(crate) fn run<F>(&self, command: F)
    where
        F: FnOnce(&mut R) + Send + 'static,
    {
        self.push(RenderCmd::Custom(Box::new(command)));
    }

    /// Flush all buffered commands, then execute `command` synchronously on
    /// the render thread and return its result.
    #[allow(clippy::significant_drop_tightening)]
    pub(crate) fn invoke<T, F>(&self, command: F) -> T
    where
        F: FnOnce(&mut R) -> T + Send + 'static,
        T: Send + 'static,
    {
        let (result_tx, result_rx) = crossbeam::channel::bounded::<T>(1);
        {
            let mut cur = self.current.lock();
            if !cur.is_empty() {
                let batch = std::mem::replace(&mut *cur, self.take_recycled());
                self.ship_batch(batch);
            }
            self.thread.run(move |renderer| {
                let _ = result_tx.send(command(renderer));
            });
        }
        result_rx
            .recv()
            .expect("render thread dropped before producing a result")
    }

    /// Flush pending commands, wake any blocked waiters, and shut down the
    /// render thread.
    pub(crate) fn shutdown(&self) {
        self.flush();
        self.shared.sync_sig.close();
        self.shared.present_sig.close();
        self.thread.shutdown();
    }
}

impl<R: BackendRenderer + 'static> Drop for BatchStream<R> {
    fn drop(&mut self) {
        self.flush();
        self.shared.sync_sig.close();
        self.shared.present_sig.close();
    }
}

#[cfg(test)]
mod tests {
    use super::{HostPredicateSupport, with_refs};
    use std::sync::Arc;

    #[test]
    fn host_predicates_need_every_counter_to_support_them() {
        let support = HostPredicateSupport::new();
        assert!(!support.get(), "no counter seen yet");
        support.note(true);
        assert!(support.get());
        support.note(false);
        support.note(true);
        assert!(!support.get(), "one counter cannot be predicated on");
    }

    #[test]
    fn with_refs_passes_every_item_once_and_in_order() {
        for len in [1usize, 2, 16, 17, 40] {
            let items: Vec<Arc<usize>> = (0..len).map(Arc::new).collect();
            let mut seen = Vec::new();
            with_refs(&items, |refs| seen.extend(refs.iter().map(|&&n| n)));
            assert_eq!(seen, (0..len).collect::<Vec<_>>());
        }
        with_refs::<usize>(&[], |_| panic!("nothing to bind"));
    }
}
