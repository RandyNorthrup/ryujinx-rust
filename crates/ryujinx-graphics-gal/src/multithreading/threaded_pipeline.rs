// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The `Send + Sync` pipeline proxy over the [`RenderThread`].
//!
//! Every GAL [`Pipeline`] call is shipped to the render thread and run against
//! the backend pipeline (`r.pipeline()`); resource arguments (textures, programs,
//! arrays, counters) are unwrapped to their backend handles first. Mirrors C#
//! `Ryujinx.Graphics.GAL.Multithreading.ThreadedPipeline`.

#![allow(clippy::wildcard_imports)] // The GAL Pipeline trait references many types.

use std::sync::Arc;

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
    thread: Arc<RenderThread<R>>,
}

impl<R: BackendRenderer + 'static> ThreadedPipeline<R> {
    /// Create a pipeline proxy bound to `thread`.
    #[must_use]
    pub const fn new(thread: Arc<RenderThread<R>>) -> Self {
        Self { thread }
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
        self.thread.run(move |r| {
            r.pipeline()
                .draw(vertex_count, instance_count, first_vertex, first_instance);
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
        self.thread.run(move |r| {
            r.pipeline().draw_indexed(
                index_count,
                instance_count,
                first_index,
                first_vertex,
                first_instance,
            );
        });
    }

    fn draw_indirect(&self, indirect_buffer: BufferRange) {
        self.thread
            .run(move |r| r.pipeline().draw_indirect(indirect_buffer));
    }

    fn draw_indirect_count(
        &self,
        indirect_buffer: BufferRange,
        parameter_buffer: BufferRange,
        max_draw_count: i32,
        stride: i32,
    ) {
        self.thread.run(move |r| {
            r.pipeline().draw_indirect_count(
                indirect_buffer,
                parameter_buffer,
                max_draw_count,
                stride,
            );
        });
    }

    fn draw_indexed_indirect(&self, indirect_buffer: BufferRange) {
        self.thread
            .run(move |r| r.pipeline().draw_indexed_indirect(indirect_buffer));
    }

    fn draw_indexed_indirect_count(
        &self,
        indirect_buffer: BufferRange,
        parameter_buffer: BufferRange,
        max_draw_count: i32,
        stride: i32,
    ) {
        self.thread.run(move |r| {
            r.pipeline().draw_indexed_indirect_count(
                indirect_buffer,
                parameter_buffer,
                max_draw_count,
                stride,
            );
        });
    }

    fn draw_texture(
        &self,
        texture: &Self::Texture,
        sampler: &Self::Sampler,
        src_region: Extents2DF,
        dst_region: Extents2DF,
    ) {
        let tex = Arc::clone(texture.inner());
        let smp = Arc::clone(sampler.inner());
        self.thread.run(move |r| {
            r.pipeline()
                .draw_texture(&tex, &smp, src_region, dst_region);
        });
    }

    fn dispatch_compute(&self, groups_x: i32, groups_y: i32, groups_z: i32) {
        self.thread
            .run(move |r| r.pipeline().dispatch_compute(groups_x, groups_y, groups_z));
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
        self.thread.run(move |r| {
            r.pipeline().clear_render_target_color(
                index,
                layer,
                layer_count,
                component_mask,
                color,
            );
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
        self.thread.run(move |r| {
            r.pipeline().clear_render_target_depth_stencil(
                layer,
                layer_count,
                depth_value,
                depth_mask,
                stencil_value,
                stencil_mask,
            );
        });
    }

    fn clear_buffer(&self, dest: BufferHandle, offset: i32, size: i32, value: u32) {
        self.thread
            .run(move |r| r.pipeline().clear_buffer(dest, offset, size, value));
    }

    fn copy_buffer(
        &self,
        src: BufferHandle,
        dst: BufferHandle,
        src_offset: i32,
        dst_offset: i32,
        size: i32,
    ) {
        self.thread.run(move |r| {
            r.pipeline()
                .copy_buffer(src, dst, src_offset, dst_offset, size);
        });
    }

    // -- Program / render targets / resource bindings --

    fn set_program(&self, program: &Self::Program) {
        let inner = Arc::clone(program.inner());
        self.thread.run(move |r| r.pipeline().set_program(&inner));
    }

    fn set_render_targets(
        &self,
        colors: &[Option<&Self::Texture>],
        depth_stencil: Option<&Self::Texture>,
    ) {
        let color_inners: Vec<Option<Arc<R::Texture>>> = colors
            .iter()
            .map(|slot| slot.map(|t| Arc::clone(t.inner())))
            .collect();
        let depth_inner = depth_stencil.map(|t| Arc::clone(t.inner()));
        self.thread.run(move |r| {
            let refs: Vec<Option<&R::Texture>> =
                color_inners.iter().map(|slot| slot.as_deref()).collect();
            r.pipeline()
                .set_render_targets(&refs, depth_inner.as_deref());
        });
    }

    fn set_image(&self, stage: ShaderStage, binding: i32, texture: &Self::Texture) {
        let inner = Arc::clone(texture.inner());
        self.thread
            .run(move |r| r.pipeline().set_image(stage, binding, &inner));
    }

    fn set_image_array(&self, stage: ShaderStage, binding: i32, array: &Self::ImageArray) {
        let inner = Arc::clone(array.inner());
        self.thread
            .run(move |r| r.pipeline().set_image_array(stage, binding, &inner));
    }

    fn set_image_array_separate(
        &self,
        stage: ShaderStage,
        set_index: i32,
        array: &Self::ImageArray,
    ) {
        let inner = Arc::clone(array.inner());
        self.thread.run(move |r| {
            r.pipeline()
                .set_image_array_separate(stage, set_index, &inner);
        });
    }

    fn set_texture_and_sampler(
        &self,
        stage: ShaderStage,
        binding: i32,
        texture: &Self::Texture,
        sampler: Option<&Self::Sampler>,
    ) {
        let tex = Arc::clone(texture.inner());
        let smp = sampler.map(|s| Arc::clone(s.inner()));
        self.thread.run(move |r| {
            r.pipeline()
                .set_texture_and_sampler(stage, binding, &tex, smp.as_deref());
        });
    }

    fn unbind_texture(&self, stage: ShaderStage, binding: i32) {
        self.thread.run(move |r| {
            r.pipeline().unbind_texture(stage, binding);
        });
    }

    fn set_texture_array(&self, stage: ShaderStage, binding: i32, array: &Self::TextureArray) {
        let inner = Arc::clone(array.inner());
        self.thread
            .run(move |r| r.pipeline().set_texture_array(stage, binding, &inner));
    }

    fn set_texture_array_separate(
        &self,
        stage: ShaderStage,
        set_index: i32,
        array: &Self::TextureArray,
    ) {
        let inner = Arc::clone(array.inner());
        self.thread.run(move |r| {
            r.pipeline()
                .set_texture_array_separate(stage, set_index, &inner);
        });
    }

    fn set_storage_buffers(&self, buffers: &[BufferAssignment]) {
        let owned = buffers.to_vec();
        self.thread
            .run(move |r| r.pipeline().set_storage_buffers(&owned));
    }

    fn set_uniform_buffers(&self, buffers: &[BufferAssignment]) {
        let owned = buffers.to_vec();
        self.thread
            .run(move |r| r.pipeline().set_uniform_buffers(&owned));
    }

    fn set_transform_feedback_buffers(&self, buffers: &[BufferRange]) {
        let owned = buffers.to_vec();
        self.thread
            .run(move |r| r.pipeline().set_transform_feedback_buffers(&owned));
    }

    fn set_index_buffer(&self, buffer: BufferRange, index_type: IndexType) {
        self.thread
            .run(move |r| r.pipeline().set_index_buffer(buffer, index_type));
    }

    fn set_vertex_attribs(&self, vertex_attribs: &[VertexAttribDescriptor]) {
        let owned = vertex_attribs.to_vec();
        self.thread
            .run(move |r| r.pipeline().set_vertex_attribs(&owned));
    }

    fn set_vertex_buffers(&self, vertex_buffers: &[VertexBufferDescriptor]) {
        let owned = vertex_buffers.to_vec();
        self.thread
            .run(move |r| r.pipeline().set_vertex_buffers(&owned));
    }

    // -- Fixed-function state (value args) --

    fn set_primitive_topology(&self, topology: PrimitiveTopology) {
        self.thread
            .run(move |r| r.pipeline().set_primitive_topology(topology));
    }

    fn set_blend_state(&self, index: i32, blend: BlendDescriptor) {
        self.thread
            .run(move |r| r.pipeline().set_blend_state(index, blend));
    }

    fn set_blend_state_advanced(&self, blend: AdvancedBlendDescriptor) {
        self.thread
            .run(move |r| r.pipeline().set_blend_state_advanced(blend));
    }

    fn set_depth_bias(&self, enables: PolygonModeMask, factor: f32, units: f32, clamp: f32) {
        self.thread
            .run(move |r| r.pipeline().set_depth_bias(enables, factor, units, clamp));
    }

    fn set_depth_clamp(&self, clamp: bool) {
        self.thread
            .run(move |r| r.pipeline().set_depth_clamp(clamp));
    }

    fn set_depth_mode(&self, mode: DepthMode) {
        self.thread.run(move |r| r.pipeline().set_depth_mode(mode));
    }

    fn set_depth_test(&self, depth_test: DepthTestDescriptor) {
        self.thread
            .run(move |r| r.pipeline().set_depth_test(depth_test));
    }

    fn set_face_culling(&self, enable: bool, face: Face) {
        self.thread
            .run(move |r| r.pipeline().set_face_culling(enable, face));
    }

    fn set_front_face(&self, front_face: FrontFace) {
        self.thread
            .run(move |r| r.pipeline().set_front_face(front_face));
    }

    fn set_alpha_test(&self, enable: bool, reference: f32, op: CompareOp) {
        self.thread
            .run(move |r| r.pipeline().set_alpha_test(enable, reference, op));
    }

    fn set_line_parameters(&self, width: f32, smooth: bool) {
        self.thread
            .run(move |r| r.pipeline().set_line_parameters(width, smooth));
    }

    fn set_logic_op_state(&self, enable: bool, op: LogicalOp) {
        self.thread
            .run(move |r| r.pipeline().set_logic_op_state(enable, op));
    }

    fn set_multisample_state(&self, multisample: MultisampleDescriptor) {
        self.thread
            .run(move |r| r.pipeline().set_multisample_state(multisample));
    }

    fn set_patch_parameters(&self, vertices: i32, outer_level: &[f32], inner_level: &[f32]) {
        let outer = outer_level.to_vec();
        let inner = inner_level.to_vec();
        self.thread
            .run(move |r| r.pipeline().set_patch_parameters(vertices, &outer, &inner));
    }

    fn set_point_parameters(
        &self,
        size: f32,
        is_program_point_size: bool,
        enable_point_sprite: bool,
        origin: Origin,
    ) {
        self.thread.run(move |r| {
            r.pipeline().set_point_parameters(
                size,
                is_program_point_size,
                enable_point_sprite,
                origin,
            );
        });
    }

    fn set_polygon_mode(&self, front_mode: PolygonMode, back_mode: PolygonMode) {
        self.thread
            .run(move |r| r.pipeline().set_polygon_mode(front_mode, back_mode));
    }

    fn set_primitive_restart(&self, enable: bool, index: i32) {
        self.thread
            .run(move |r| r.pipeline().set_primitive_restart(enable, index));
    }

    fn set_rasterizer_discard(&self, discard: bool) {
        self.thread
            .run(move |r| r.pipeline().set_rasterizer_discard(discard));
    }

    fn set_render_target_color_masks(&self, component_mask: &[u32]) {
        let owned = component_mask.to_vec();
        self.thread
            .run(move |r| r.pipeline().set_render_target_color_masks(&owned));
    }

    fn set_scissors(&self, regions: &[Rectangle<i32>]) {
        let owned = regions.to_vec();
        self.thread.run(move |r| r.pipeline().set_scissors(&owned));
    }

    fn set_stencil_test(&self, stencil_test: StencilTestDescriptor) {
        self.thread
            .run(move |r| r.pipeline().set_stencil_test(stencil_test));
    }

    fn set_user_clip_distance(&self, index: i32, enable_clip: bool) {
        self.thread
            .run(move |r| r.pipeline().set_user_clip_distance(index, enable_clip));
    }

    fn set_viewports(&self, viewports: &[Viewport]) {
        let owned = viewports.to_vec();
        self.thread.run(move |r| r.pipeline().set_viewports(&owned));
    }

    // -- Barriers --

    fn barrier(&self) {
        self.thread.run(|r| r.pipeline().barrier());
    }

    fn command_buffer_barrier(&self) {
        self.thread.run(|r| r.pipeline().command_buffer_barrier());
    }

    fn texture_barrier(&self) {
        self.thread.run(|r| r.pipeline().texture_barrier());
    }

    fn texture_barrier_tiled(&self) {
        self.thread.run(|r| r.pipeline().texture_barrier_tiled());
    }

    // -- Transform feedback --

    fn begin_transform_feedback(&self, topology: PrimitiveTopology) {
        self.thread
            .run(move |r| r.pipeline().begin_transform_feedback(topology));
    }

    fn end_transform_feedback(&self) {
        self.thread.run(|r| r.pipeline().end_transform_feedback());
    }

    // -- Host conditional rendering (return values -> invoke) --

    fn try_host_conditional_rendering_value(
        &self,
        value: &Self::CounterEvent,
        compare: u64,
        is_equal: bool,
    ) -> bool {
        let inner = Arc::clone(value.inner());
        self.thread.invoke(move |r| {
            r.pipeline()
                .try_host_conditional_rendering_value(&inner, compare, is_equal)
        })
    }

    fn try_host_conditional_rendering_event(
        &self,
        value: &Self::CounterEvent,
        compare: &Self::CounterEvent,
        is_equal: bool,
    ) -> bool {
        let value_inner = Arc::clone(value.inner());
        let compare_inner = Arc::clone(compare.inner());
        self.thread.invoke(move |r| {
            r.pipeline().try_host_conditional_rendering_event(
                &value_inner,
                &compare_inner,
                is_equal,
            )
        })
    }

    fn end_host_conditional_rendering(&self) {
        self.thread
            .run(|r| r.pipeline().end_host_conditional_rendering());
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
