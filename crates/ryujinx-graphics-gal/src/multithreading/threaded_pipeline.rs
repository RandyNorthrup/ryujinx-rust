// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The `Send + Sync` pipeline proxy over the batched `BatchStream` /
//! [`RenderThread`].
//!
//! Every GAL [`Pipeline`] call is appended into the recycled batched command
//! stream (zero per-command heap allocations on the hot path) and executed in
//! submission order against the backend pipeline (`r.pipeline()`) on the
//! dedicated render thread. Mirrors C#
//! `Ryujinx.Graphics.GAL.Multithreading.ThreadedPipeline`.

#![allow(clippy::wildcard_imports)] // The GAL Pipeline trait references many types.

use std::sync::Arc;

use super::batch_stream::{BatchStream, RenderCmd};
use super::render_thread::RenderThread;
use super::threaded_resources::{
    ThreadedCounterEvent, ThreadedImageArray, ThreadedProgram, ThreadedSampler, ThreadedTexture,
    ThreadedTextureArray,
};
use crate::enums::*;
use crate::traits::*;
use crate::types::*;

/// A render-thread-backed pipeline proxy.
pub struct ThreadedPipeline<R: BackendRenderer + 'static> {
    stream: Arc<BatchStream<R>>,
}

impl<R: BackendRenderer + 'static> ThreadedPipeline<R> {
    /// Create a pipeline proxy bound directly to `thread`.
    #[must_use]
    pub fn new(thread: Arc<RenderThread<R>>) -> Self {
        Self {
            stream: Arc::new(BatchStream::new(thread, false)),
        }
    }

    /// Create a pipeline proxy sharing `stream` with [`super::ThreadedRenderer`].
    #[must_use]
    pub(crate) const fn with_stream(stream: Arc<BatchStream<R>>) -> Self {
        Self { stream }
    }
}

impl<R: BackendRenderer + 'static> Pipeline for ThreadedPipeline<R> {
    type Texture = ThreadedTexture<R>;
    type Sampler = ThreadedSampler<R>;
    type Program = ThreadedProgram<R>;
    type CounterEvent = ThreadedCounterEvent<R>;
    type ImageArray = ThreadedImageArray<R>;
    type TextureArray = ThreadedTextureArray<R>;

    // -- Draws --

    fn draw(&self, vertex_count: i32, instance_count: i32, first_vertex: i32, first_instance: i32) {
        self.stream.push(RenderCmd::Draw {
            vertex_count,
            instance_count,
            first_vertex,
            first_instance,
        });
    }

    fn draw_indexed(
        &self,
        index_count: i32,
        instance_count: i32,
        first_index: i32,
        first_vertex: i32,
        first_instance: i32,
    ) {
        self.stream.push(RenderCmd::DrawIndexed {
            index_count,
            instance_count,
            first_index,
            first_vertex,
            first_instance,
        });
    }

    fn draw_indirect(&self, indirect_buffer: BufferRange) {
        self.stream.push(RenderCmd::DrawIndirect(indirect_buffer));
    }

    fn draw_indirect_count(
        &self,
        indirect_buffer: BufferRange,
        parameter_buffer: BufferRange,
        max_draw_count: i32,
        stride: i32,
    ) {
        self.stream.push(RenderCmd::DrawIndirectCount {
            indirect_buffer,
            parameter_buffer,
            max_draw_count,
            stride,
        });
    }

    fn draw_indexed_indirect(&self, indirect_buffer: BufferRange) {
        self.stream
            .push(RenderCmd::DrawIndexedIndirect(indirect_buffer));
    }

    fn draw_indexed_indirect_count(
        &self,
        indirect_buffer: BufferRange,
        parameter_buffer: BufferRange,
        max_draw_count: i32,
        stride: i32,
    ) {
        self.stream.push(RenderCmd::DrawIndexedIndirectCount {
            indirect_buffer,
            parameter_buffer,
            max_draw_count,
            stride,
        });
    }

    fn draw_texture(
        &self,
        texture: &Self::Texture,
        sampler: &Self::Sampler,
        src_region: Extents2DF,
        dst_region: Extents2DF,
    ) {
        self.stream.push(RenderCmd::DrawTexture {
            texture: Arc::clone(texture.inner()),
            sampler: Arc::clone(sampler.inner()),
            src_region,
            dst_region,
        });
    }

    fn dispatch_compute(&self, groups_x: i32, groups_y: i32, groups_z: i32) {
        self.stream.push(RenderCmd::DispatchCompute {
            groups_x,
            groups_y,
            groups_z,
        });
    }

    fn dispatch_compute_indirect(&self, indirect_buffer: BufferRange) {
        self.stream
            .push(RenderCmd::DispatchComputeIndirect(indirect_buffer));
    }

    // -- Clears + buffer ops --

    fn clear_render_target_color(
        &self,
        index: i32,
        layer: i32,
        layer_count: i32,
        component_mask: u32,
        color: ColorF,
    ) {
        self.stream.push(RenderCmd::ClearRenderTargetColor {
            index,
            layer,
            layer_count,
            component_mask,
            color,
        });
    }

    fn clear_render_target_depth_stencil(
        &self,
        layer: i32,
        layer_count: i32,
        depth_value: f32,
        depth_mask: bool,
        stencil_value: i32,
        stencil_mask: i32,
    ) {
        self.stream.push(RenderCmd::ClearRenderTargetDepthStencil {
            layer,
            layer_count,
            depth_value,
            depth_mask,
            stencil_value,
            stencil_mask,
        });
    }

    fn clear_buffer(&self, dest: BufferHandle, offset: i32, size: i32, value: u32) {
        self.stream.push(RenderCmd::ClearBuffer {
            dest,
            offset,
            size,
            value,
        });
    }

    fn copy_buffer(
        &self,
        src: BufferHandle,
        dst: BufferHandle,
        src_offset: i32,
        dst_offset: i32,
        size: i32,
    ) {
        self.stream.push(RenderCmd::CopyBuffer {
            src,
            dst,
            src_offset,
            dst_offset,
            size,
        });
    }

    // -- Program / render targets / resource bindings --

    fn set_program(&self, program: &Self::Program) {
        self.stream
            .push(RenderCmd::SetProgram(Arc::clone(program.inner())));
    }

    fn set_render_targets(
        &self,
        colors: &[Option<&Self::Texture>],
        depth_stencil: Option<&Self::Texture>,
    ) {
        let mut color_refs: [Option<&Arc<R::Texture>>; 8] = [None; 8];
        let depth_inner = depth_stencil.map(|t| Arc::clone(t.inner()));
        if colors.len() <= color_refs.len() {
            for (dst, src) in color_refs.iter_mut().zip(colors.iter()) {
                *dst = src.map(ThreadedTexture::inner);
            }
            let slice = &color_refs[..colors.len()];
            self.stream.with_batch(|batch| {
                let colors_slice = batch.push_rt_colors(slice);
                batch.cmds.push(RenderCmd::SetRenderTargets {
                    colors: colors_slice,
                    depth_stencil: depth_inner,
                });
            });
        } else {
            let color_vec: Vec<Option<&Arc<R::Texture>>> = colors
                .iter()
                .map(|slot| slot.map(ThreadedTexture::inner))
                .collect();
            self.stream.with_batch(|batch| {
                let colors_slice = batch.push_rt_colors(&color_vec);
                batch.cmds.push(RenderCmd::SetRenderTargets {
                    colors: colors_slice,
                    depth_stencil: depth_inner,
                });
            });
        }
    }

    fn set_image(&self, stage: ShaderStage, binding: i32, texture: &Self::Texture) {
        self.stream.push(RenderCmd::SetImage {
            stage,
            binding,
            texture: Arc::clone(texture.inner()),
        });
    }

    fn set_image_array(&self, stage: ShaderStage, binding: i32, array: &Self::ImageArray) {
        self.stream.push(RenderCmd::SetImageArray {
            stage,
            binding,
            array: Arc::clone(array.inner()),
        });
    }

    fn set_image_array_separate(
        &self,
        stage: ShaderStage,
        set_index: i32,
        array: &Self::ImageArray,
    ) {
        self.stream.push(RenderCmd::SetImageArraySeparate {
            stage,
            set_index,
            array: Arc::clone(array.inner()),
        });
    }

    fn set_texture_and_sampler(
        &self,
        stage: ShaderStage,
        binding: i32,
        texture: &Self::Texture,
        sampler: Option<&Self::Sampler>,
    ) {
        self.stream.push(RenderCmd::SetTextureAndSampler {
            stage,
            binding,
            texture: Arc::clone(texture.inner()),
            sampler: sampler.map(|s| Arc::clone(s.inner())),
        });
    }

    fn unbind_texture(&self, stage: ShaderStage, binding: i32) {
        self.stream
            .push(RenderCmd::UnbindTexture { stage, binding });
    }

    fn set_texture_array(&self, stage: ShaderStage, binding: i32, array: &Self::TextureArray) {
        self.stream.push(RenderCmd::SetTextureArray {
            stage,
            binding,
            array: Arc::clone(array.inner()),
        });
    }

    fn set_texture_array_separate(
        &self,
        stage: ShaderStage,
        set_index: i32,
        array: &Self::TextureArray,
    ) {
        self.stream.push(RenderCmd::SetTextureArraySeparate {
            stage,
            set_index,
            array: Arc::clone(array.inner()),
        });
    }

    fn set_storage_buffers(&self, buffers: &[BufferAssignment]) {
        self.stream.with_batch(|batch| {
            let s = batch.push_buf_assigns(buffers);
            batch.cmds.push(RenderCmd::SetStorageBuffers(s));
        });
    }

    fn set_uniform_buffers(&self, buffers: &[BufferAssignment]) {
        self.stream.with_batch(|batch| {
            let s = batch.push_buf_assigns(buffers);
            batch.cmds.push(RenderCmd::SetUniformBuffers(s));
        });
    }

    fn set_transform_feedback_buffers(&self, buffers: &[BufferRange]) {
        self.stream.with_batch(|batch| {
            let s = batch.push_buf_ranges(buffers);
            batch.cmds.push(RenderCmd::SetTransformFeedbackBuffers(s));
        });
    }

    fn set_index_buffer(&self, buffer: BufferRange, index_type: IndexType) {
        self.stream
            .push(RenderCmd::SetIndexBuffer { buffer, index_type });
    }

    fn set_vertex_attribs(&self, vertex_attribs: &[VertexAttribDescriptor]) {
        self.stream.with_batch(|batch| {
            let s = batch.push_va_descs(vertex_attribs);
            batch.cmds.push(RenderCmd::SetVertexAttribs(s));
        });
    }

    fn set_vertex_buffers(&self, vertex_buffers: &[VertexBufferDescriptor]) {
        self.stream.with_batch(|batch| {
            let s = batch.push_vb_descs(vertex_buffers);
            batch.cmds.push(RenderCmd::SetVertexBuffers(s));
        });
    }

    // -- Fixed-function state (value args) --

    fn set_primitive_topology(&self, topology: PrimitiveTopology) {
        self.stream.push(RenderCmd::SetPrimitiveTopology(topology));
    }

    fn set_blend_state(&self, index: i32, blend: BlendDescriptor) {
        self.stream.push(RenderCmd::SetBlendState { index, blend });
    }

    fn set_blend_state_advanced(&self, blend: AdvancedBlendDescriptor) {
        self.stream.push(RenderCmd::SetBlendStateAdvanced(blend));
    }

    fn set_depth_bias(&self, enables: PolygonModeMask, factor: f32, units: f32, clamp: f32) {
        self.stream.push(RenderCmd::SetDepthBias {
            enables,
            factor,
            units,
            clamp,
        });
    }

    fn set_depth_clamp(&self, clamp: bool) {
        self.stream.push(RenderCmd::SetDepthClamp(clamp));
    }

    fn set_depth_mode(&self, mode: DepthMode) {
        self.stream.push(RenderCmd::SetDepthMode(mode));
    }

    fn set_depth_test(&self, depth_test: DepthTestDescriptor) {
        self.stream.push(RenderCmd::SetDepthTest(depth_test));
    }

    fn set_face_culling(&self, enable: bool, face: Face) {
        self.stream.push(RenderCmd::SetFaceCulling { enable, face });
    }

    fn set_front_face(&self, front_face: FrontFace) {
        self.stream.push(RenderCmd::SetFrontFace(front_face));
    }

    fn set_alpha_test(&self, enable: bool, reference: f32, op: CompareOp) {
        self.stream.push(RenderCmd::SetAlphaTest {
            enable,
            reference,
            op,
        });
    }

    fn set_line_parameters(&self, width: f32, smooth: bool) {
        self.stream
            .push(RenderCmd::SetLineParameters { width, smooth });
    }

    fn set_logic_op_state(&self, enable: bool, op: LogicalOp) {
        self.stream.push(RenderCmd::SetLogicOpState { enable, op });
    }

    fn set_multisample_state(&self, multisample: MultisampleDescriptor) {
        self.stream
            .push(RenderCmd::SetMultisampleState(multisample));
    }

    fn set_patch_parameters(&self, vertices: i32, outer_level: &[f32], inner_level: &[f32]) {
        self.stream.with_batch(|batch| {
            let outer = batch.push_f32s(outer_level);
            let inner = batch.push_f32s(inner_level);
            batch.cmds.push(RenderCmd::SetPatchParameters {
                vertices,
                outer,
                inner,
            });
        });
    }

    fn set_point_parameters(
        &self,
        size: f32,
        is_program_point_size: bool,
        enable_point_sprite: bool,
        origin: Origin,
    ) {
        self.stream.push(RenderCmd::SetPointParameters {
            size,
            is_program_point_size,
            enable_point_sprite,
            origin,
        });
    }

    fn set_polygon_mode(&self, front_mode: PolygonMode, back_mode: PolygonMode) {
        self.stream.push(RenderCmd::SetPolygonMode {
            front_mode,
            back_mode,
        });
    }

    fn set_primitive_restart(&self, enable: bool, index: i32) {
        self.stream
            .push(RenderCmd::SetPrimitiveRestart { enable, index });
    }

    fn set_rasterizer_discard(&self, discard: bool) {
        self.stream.push(RenderCmd::SetRasterizerDiscard(discard));
    }

    fn set_render_target_color_masks(&self, component_mask: &[u32]) {
        self.stream.with_batch(|batch| {
            let s = batch.push_color_masks(component_mask);
            batch.cmds.push(RenderCmd::SetRenderTargetColorMasks(s));
        });
    }

    fn set_scissors(&self, regions: &[Rectangle<i32>]) {
        self.stream.with_batch(|batch| {
            let s = batch.push_scissors(regions);
            batch.cmds.push(RenderCmd::SetScissors(s));
        });
    }

    fn set_stencil_test(&self, stencil_test: StencilTestDescriptor) {
        self.stream.push(RenderCmd::SetStencilTest(stencil_test));
    }

    fn set_user_clip_distance(&self, index: i32, enable_clip: bool) {
        self.stream
            .push(RenderCmd::SetUserClipDistance { index, enable_clip });
    }

    fn set_viewports(&self, viewports: &[Viewport]) {
        self.stream.with_batch(|batch| {
            let s = batch.push_viewports(viewports);
            batch.cmds.push(RenderCmd::SetViewports(s));
        });
    }

    // -- Barriers --

    fn barrier(&self) {
        self.stream.push(RenderCmd::Barrier);
    }

    fn command_buffer_barrier(&self) {
        self.stream.push(RenderCmd::CommandBufferBarrier);
    }

    fn texture_barrier(&self) {
        self.stream.push(RenderCmd::TextureBarrier);
    }

    fn texture_barrier_tiled(&self) {
        self.stream.push(RenderCmd::TextureBarrierTiled);
    }

    // -- Transform feedback --

    fn begin_transform_feedback(&self, topology: PrimitiveTopology) {
        self.stream
            .push(RenderCmd::BeginTransformFeedback(topology));
    }

    fn end_transform_feedback(&self) {
        self.stream.push(RenderCmd::EndTransformFeedback);
    }

    // -- Host conditional rendering --
    //
    // Never waits for the render thread. The backend evaluates a queued predicate
    // exactly even if the GPU cannot, and a counter reported earlier exists by the time
    // the predicate executes. Without support (or before the first counter has shown
    // whether there is any), the caller resolves the condition on the CPU.

    fn try_host_conditional_rendering_value(
        &self,
        value: &Self::CounterEvent,
        compare: u64,
        is_equal: bool,
    ) -> bool {
        let supported = self.stream.supports_host_predicate(value.slot());
        if supported {
            self.stream
                .push(RenderCmd::BeginHostConditionalRenderingValue {
                    value: Arc::clone(value.slot()),
                    compare,
                    is_equal,
                });
        }
        supported
    }

    fn try_host_conditional_rendering_event(
        &self,
        value: &Self::CounterEvent,
        compare: &Self::CounterEvent,
        is_equal: bool,
    ) -> bool {
        let supported = self.stream.supports_host_predicate(value.slot())
            && self.stream.supports_host_predicate(compare.slot());
        if supported {
            self.stream
                .push(RenderCmd::BeginHostConditionalRenderingEvent {
                    value: Arc::clone(value.slot()),
                    compare: Arc::clone(compare.slot()),
                    is_equal,
                });
        }
        supported
    }

    fn end_host_conditional_rendering(&self) {
        self.stream.push(RenderCmd::EndHostConditionalRendering);
    }

    fn try_host_conditional_rendering_dyn_value(
        &self,
        value: &dyn crate::traits::CounterEvent,
        compare: u64,
        is_equal: bool,
    ) -> bool {
        let Some(evt) = value
            .as_any()
            .and_then(|a| a.downcast_ref::<ThreadedCounterEvent<R>>())
        else {
            return false;
        };
        self.try_host_conditional_rendering_value(evt, compare, is_equal)
    }

    fn try_host_conditional_rendering_dyn_event(
        &self,
        value: &dyn crate::traits::CounterEvent,
        compare: &dyn crate::traits::CounterEvent,
        is_equal: bool,
    ) -> bool {
        let (Some(v), Some(c)) = (
            value
                .as_any()
                .and_then(|a| a.downcast_ref::<ThreadedCounterEvent<R>>()),
            compare
                .as_any()
                .and_then(|a| a.downcast_ref::<ThreadedCounterEvent<R>>()),
        ) else {
            return false;
        };
        self.try_host_conditional_rendering_event(v, c, is_equal)
    }
}
