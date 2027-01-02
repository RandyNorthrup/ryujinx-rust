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

use super::batch_stream::{
    BatchStream, CopyBufferArgs, DrawTextureArgs, IndirectCountArgs, RenderCmd,
};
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
    ///
    /// Binding the same program again does nothing, so nothing else may bind programs on
    /// the pipeline of that thread.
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

    #[inline]
    fn draw(&self, vertex_count: i32, instance_count: i32, first_vertex: i32, first_instance: i32) {
        self.stream.push_packed(RenderCmd::Draw {
            vertex_count,
            instance_count,
            first_vertex,
            first_instance,
        });
    }

    #[inline]
    fn draw_indexed(
        &self,
        index_count: i32,
        instance_count: i32,
        first_index: i32,
        first_vertex: i32,
        first_instance: i32,
    ) {
        self.stream.push_packed(RenderCmd::DrawIndexed {
            index_count,
            instance_count,
            first_index,
            first_vertex,
            first_instance,
        });
    }

    #[inline]
    fn draw_indirect(&self, indirect_buffer: BufferRange) {
        self.stream
            .push_packed(RenderCmd::DrawIndirect(indirect_buffer.into()));
    }

    fn draw_indirect_count(
        &self,
        indirect_buffer: BufferRange,
        parameter_buffer: BufferRange,
        max_draw_count: i32,
        stride: i32,
    ) {
        self.stream.with_batch(|batch| {
            let args = batch.push_indirect_count(IndirectCountArgs {
                indirect_buffer,
                parameter_buffer,
                max_draw_count,
                stride,
            });
            batch.cmds.push(RenderCmd::DrawIndirectCount(args));
        });
    }

    #[inline]
    fn draw_indexed_indirect(&self, indirect_buffer: BufferRange) {
        self.stream
            .push_packed(RenderCmd::DrawIndexedIndirect(indirect_buffer.into()));
    }

    fn draw_indexed_indirect_count(
        &self,
        indirect_buffer: BufferRange,
        parameter_buffer: BufferRange,
        max_draw_count: i32,
        stride: i32,
    ) {
        self.stream.with_batch(|batch| {
            let args = batch.push_indirect_count(IndirectCountArgs {
                indirect_buffer,
                parameter_buffer,
                max_draw_count,
                stride,
            });
            batch.cmds.push(RenderCmd::DrawIndexedIndirectCount(args));
        });
    }

    fn draw_texture(
        &self,
        texture: &Self::Texture,
        sampler: &Self::Sampler,
        src_region: Extents2DF,
        dst_region: Extents2DF,
    ) {
        self.stream.with_batch(|batch| {
            let args = batch.push_draw_texture(DrawTextureArgs {
                texture: Arc::clone(texture.inner()),
                sampler: Arc::clone(sampler.inner()),
                src_region,
                dst_region,
            });
            batch.cmds.push(RenderCmd::DrawTexture(args));
        });
    }

    #[inline]
    fn dispatch_compute(&self, groups_x: i32, groups_y: i32, groups_z: i32) {
        self.stream.push_packed(RenderCmd::DispatchCompute {
            groups_x,
            groups_y,
            groups_z,
        });
    }

    fn dispatch_compute_indirect(&self, indirect_buffer: BufferRange) {
        self.stream
            .push_packed(RenderCmd::DispatchComputeIndirect(indirect_buffer.into()));
    }

    fn begin_independent_compute_batch(&self) {
        self.stream
            .push_packed(RenderCmd::BeginIndependentComputeBatch);
    }

    fn end_independent_compute_batch(&self) {
        self.stream
            .push_packed(RenderCmd::EndIndependentComputeBatch);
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
        self.stream.with_batch(|batch| {
            let color = batch.push_color(color);
            batch.cmds.push(RenderCmd::ClearRenderTargetColor {
                index,
                layer,
                layer_count,
                component_mask,
                color,
            });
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
        self.stream
            .push_packed(RenderCmd::ClearRenderTargetDepthStencil {
                layer,
                layer_count,
                depth_value,
                depth_mask,
                stencil_value,
                stencil_mask,
            });
    }

    fn clear_buffer(&self, dest: BufferHandle, offset: i32, size: i32, value: u32) {
        self.stream.push_packed(RenderCmd::ClearBuffer {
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
        self.stream.with_batch(|batch| {
            let args = batch.push_buffer_copy(CopyBufferArgs {
                src,
                dst,
                src_offset,
                dst_offset,
                size,
            });
            batch.cmds.push(RenderCmd::CopyBuffer(args));
        });
    }

    // -- Program / render targets / resource bindings --

    #[inline]
    fn set_program(&self, program: &Self::Program) {
        self.stream.push_set_program(program.id(), program.inner());
    }

    #[inline]
    fn set_render_targets(
        &self,
        colors: &[Option<&Self::Texture>],
        depth_stencil: Option<&Self::Texture>,
    ) {
        self.stream.push_set_render_targets(colors, depth_stencil);
    }

    #[inline]
    fn set_image(&self, stage: ShaderStage, binding: i32, texture: &Self::Texture) {
        self.stream.push_set_image(stage, binding, texture.inner());
    }

    #[inline]
    fn set_images(&self, stage: ShaderStage, bindings: &[(i32, &Self::Texture)]) {
        self.stream.push_set_images(stage, bindings);
    }

    fn set_image_array(&self, stage: ShaderStage, binding: i32, array: &Self::ImageArray) {
        self.stream
            .push_set_image_array(stage, binding, array.inner());
    }

    fn set_image_array_separate(
        &self,
        stage: ShaderStage,
        set_index: i32,
        array: &Self::ImageArray,
    ) {
        self.stream.push_set_image_array_separate(
            stage,
            set_index,
            array.inner(),
            array.mutation_seq(),
        );
    }

    #[inline]
    fn set_texture_and_sampler(
        &self,
        stage: ShaderStage,
        binding: i32,
        texture: &Self::Texture,
        sampler: Option<&Self::Sampler>,
    ) {
        self.stream.push_set_texture_and_sampler(
            stage,
            binding,
            texture.inner(),
            sampler.map(ThreadedSampler::inner),
        );
    }

    #[inline]
    fn set_textures_and_samplers(
        &self,
        stage: ShaderStage,
        binds: &[(i32, &Self::Texture, Option<&Self::Sampler>)],
    ) {
        self.stream.push_set_textures_and_samplers(stage, binds);
    }

    fn unbind_texture(&self, stage: ShaderStage, binding: i32) {
        self.stream.push_unbind_texture(stage, binding);
    }

    fn set_texture_array(&self, stage: ShaderStage, binding: i32, array: &Self::TextureArray) {
        self.stream
            .push_set_texture_array(stage, binding, array.inner());
    }

    fn set_texture_array_separate(
        &self,
        stage: ShaderStage,
        set_index: i32,
        array: &Self::TextureArray,
    ) {
        self.stream.push_set_texture_array_separate(
            stage,
            set_index,
            array.inner(),
            array.mutation_seq(),
        );
    }

    #[inline]
    fn set_storage_buffers(&self, buffers: &[BufferAssignment]) {
        self.stream.push_set_storage_buffers(buffers);
    }

    #[inline]
    fn set_uniform_buffers(&self, buffers: &[BufferAssignment]) {
        self.stream.push_set_uniform_buffers(buffers);
    }

    fn set_transform_feedback_buffers(&self, buffers: &[BufferRange]) {
        self.stream.with_batch(|batch| {
            let s = batch.push_buf_ranges(buffers);
            batch.cmds.push(RenderCmd::SetTransformFeedbackBuffers(s));
        });
    }

    #[inline]
    fn set_index_buffer(&self, buffer: BufferRange, index_type: IndexType) {
        self.stream.push_set_index_buffer(buffer, index_type);
    }

    #[inline]
    fn set_vertex_attribs(&self, vertex_attribs: &[VertexAttribDescriptor]) {
        self.stream.push_set_vertex_attribs(vertex_attribs);
    }

    #[inline]
    fn set_vertex_buffers(&self, vertex_buffers: &[VertexBufferDescriptor]) {
        self.stream.push_set_vertex_buffers(vertex_buffers);
    }

    #[inline]
    fn commit_graphics_draw_buffers(
        &self,
        index_buffer: Option<(BufferRange, IndexType)>,
        vertex_buffers: Option<&[VertexBufferDescriptor]>,
        storage_buffers: &[BufferAssignment],
        uniform_buffers: &[BufferAssignment],
    ) {
        self.stream.push_commit_graphics_draw_buffers(
            index_buffer,
            vertex_buffers,
            storage_buffers,
            uniform_buffers,
        );
    }

    // -- Fixed-function state (value args) --

    #[inline]
    fn set_primitive_topology(&self, topology: PrimitiveTopology) {
        self.stream.push_set_primitive_topology(topology);
    }

    fn set_blend_state(&self, index: i32, blend: BlendDescriptor) {
        self.stream.push_set_blend_state(index, blend);
    }

    fn set_blend_state_advanced(&self, blend: AdvancedBlendDescriptor) {
        self.stream
            .push_packed(RenderCmd::SetBlendStateAdvanced(blend));
    }

    fn set_depth_bias(&self, enables: PolygonModeMask, factor: f32, units: f32, clamp: f32) {
        self.stream
            .push_set_depth_bias(enables, factor, units, clamp);
    }

    fn set_depth_clamp(&self, clamp: bool) {
        self.stream.push_set_depth_clamp(clamp);
    }

    fn set_depth_mode(&self, mode: DepthMode) {
        self.stream.push_set_depth_mode(mode);
    }

    fn set_depth_test(&self, depth_test: DepthTestDescriptor) {
        self.stream.push_set_depth_test(depth_test);
    }

    fn set_face_culling(&self, enable: bool, face: Face) {
        self.stream.push_set_face_culling(enable, face);
    }

    fn set_front_face(&self, front_face: FrontFace) {
        self.stream.push_set_front_face(front_face);
    }

    fn set_alpha_test(&self, enable: bool, reference: f32, op: CompareOp) {
        self.stream.push_set_alpha_test(enable, reference, op);
    }

    fn set_line_parameters(&self, width: f32, smooth: bool) {
        self.stream.push_set_line_parameters(width, smooth);
    }

    fn set_logic_op_state(&self, enable: bool, op: LogicalOp) {
        self.stream.push_set_logic_op_state(enable, op);
    }

    fn set_multisample_state(&self, multisample: MultisampleDescriptor) {
        self.stream.push_set_multisample_state(multisample);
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
        self.stream.push_set_point_parameters(
            size,
            is_program_point_size,
            enable_point_sprite,
            origin,
        );
    }

    fn set_polygon_mode(&self, front_mode: PolygonMode, back_mode: PolygonMode) {
        self.stream.push_set_polygon_mode(front_mode, back_mode);
    }

    fn set_primitive_restart(&self, enable: bool, index: i32) {
        self.stream.push_set_primitive_restart(enable, index);
    }

    fn set_rasterizer_discard(&self, discard: bool) {
        self.stream.push_set_rasterizer_discard(discard);
    }

    fn set_render_target_color_masks(&self, component_mask: &[u32]) {
        self.stream
            .push_set_render_target_color_masks(component_mask);
    }

    #[inline]
    fn set_scissors(&self, regions: &[Rectangle<i32>]) {
        self.stream.push_set_scissors(regions);
    }

    fn set_stencil_test(&self, stencil_test: StencilTestDescriptor) {
        self.stream.push_set_stencil_test(stencil_test);
    }

    fn set_user_clip_distance(&self, index: i32, enable_clip: bool) {
        self.stream.push_set_user_clip_distance(index, enable_clip);
    }

    #[inline]
    fn set_viewports(&self, viewports: &[Viewport]) {
        self.stream.push_set_viewports(viewports);
    }

    // -- Barriers --

    fn barrier(&self) {
        self.stream.push_packed(RenderCmd::Barrier);
    }

    fn command_buffer_barrier(&self) {
        self.stream.push_packed(RenderCmd::CommandBufferBarrier);
    }

    fn texture_barrier(&self) {
        self.stream.push_packed(RenderCmd::TextureBarrier);
    }

    fn texture_barrier_tiled(&self) {
        self.stream.push_packed(RenderCmd::TextureBarrierTiled);
    }

    fn publish_buffer_writes(&self) {
        self.stream.push_packed(RenderCmd::PublishBufferWrites);
    }

    fn invalidate_shader_data_cache(&self) {
        self.stream
            .push_packed(RenderCmd::InvalidateShaderDataCache);
    }

    // -- Transform feedback --

    fn begin_transform_feedback(&self, topology: PrimitiveTopology) {
        self.stream
            .push_packed(RenderCmd::BeginTransformFeedback(topology));
    }

    fn end_transform_feedback(&self) {
        self.stream.push_packed(RenderCmd::EndTransformFeedback);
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
                .push_packed(RenderCmd::BeginHostConditionalRenderingValue {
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
                .push_packed(RenderCmd::BeginHostConditionalRenderingEvent {
                    value: Arc::clone(value.slot()),
                    compare: Arc::clone(compare.slot()),
                    is_equal,
                });
        }
        supported
    }

    fn end_host_conditional_rendering(&self) {
        self.stream
            .push_packed(RenderCmd::EndHostConditionalRendering);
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
