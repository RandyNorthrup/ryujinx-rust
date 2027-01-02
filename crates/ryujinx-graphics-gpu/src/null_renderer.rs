// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Record-not-render host backend (`NullRenderer`).
//!
//! This is **not** a C# construct: it is the bring-up backend for the GPU
//! command-processing arc. The full Maxwell engine stack (FIFO, 3D, compute,
//! 2D, DMA, MME) executes real guest pushbuffers against it -- every guest
//! *memory* effect (semaphore releases, syncpoint increments, DMA and
//! inline-to-memory copies) happens for real, while every *host rendering*
//! effect (buffer/texture/program creation, draws, barriers, presentation)
//! is accepted and discarded. It is the analogue of running the C# GPU stack
//! headless; a real renderer (Vulkan) replaces it in a later arc.
//!
//! Behavioral contract:
//!
//! * `BackendRenderer::get_capabilities` returns fixed, plausible
//!   GM20B-on-Vulkan values (nonzero alignments, real per-stage limits) so
//!   capability-driven engine paths never divide by zero or allocate
//!   zero-sized pools.
//! * Counter queries (`BackendRenderer::report_counter`) complete
//!   immediately with a result of `0` (`NullCounterEvent::poll_result`
//!   returns `Some(0)`), so `ReportCounter` semaphore writes are written back
//!   to guest memory on the next flush instead of hanging.
//! * Sync objects (`BackendRenderer::create_sync` /
//!   `BackendRenderer::wait_sync`) and all pipeline state/draw calls are
//!   no-ops.

use ryujinx_graphics_gal::enums::{
    BufferAccess, CompareOp, CounterType, DepthMode, Face, FrontFace, IndexType, LogicalOp, Origin,
    PolygonMode, PolygonModeMask, PrimitiveTopology, ProgramLinkStatus,
};
use ryujinx_graphics_gal::traits::{
    AntiAliasing, BackendRenderer, CounterEvent, GraphicsDebugLevel, ImageArray, Pipeline, Program,
    Sampler, ScalingFilter, ShaderInfo, ShaderSource, ShaderStage, Texture, TextureArray,
    VSyncMode, Window,
};
use ryujinx_graphics_gal::types::{
    AdvancedBlendDescriptor, BlendDescriptor, BufferAssignment, BufferHandle, BufferRange,
    Capabilities, ColorF, DepthTestDescriptor, Extents2D, Extents2DF, HardwareInfo, ImageCrop,
    MultisampleDescriptor, Rectangle, SamplerCreateInfo, ScreenCaptureImageInfo,
    StencilTestDescriptor, TargetApi, TextureCreateInfo, VertexAttribDescriptor,
    VertexBufferDescriptor, Viewport,
};

// ---------------------------------------------------------------------------
// Test-build call recording
// ---------------------------------------------------------------------------

/// Thread-local recording of the draw-path pipeline calls, compiled only into
/// this crate's test build (`cfg(test)`): the engine tests drive real guest
/// register writes against the `NullRenderer` and assert that a draw/clear
/// actually reached the backend pipeline. Thread-local storage keeps parallel
/// tests isolated (each test thread records only its own calls); production
/// builds of the crate carry none of this.
#[cfg(test)]
pub(crate) mod recording {
    use std::cell::RefCell;

    use ryujinx_graphics_gal::enums::{IndexType, PrimitiveTopology};
    use ryujinx_graphics_gal::types::ColorF;

    /// One recorded draw-path pipeline call.
    #[derive(Debug, Clone, PartialEq)]
    pub enum PipelineCall {
        /// `Pipeline::draw`.
        Draw {
            /// Vertex count.
            vertex_count: i32,
            /// Instance count.
            instance_count: i32,
            /// First vertex.
            first_vertex: i32,
            /// First instance.
            first_instance: i32,
        },
        /// `Pipeline::draw_indexed`.
        DrawIndexed {
            /// Index count.
            index_count: i32,
            /// Instance count.
            instance_count: i32,
            /// First index.
            first_index: i32,
            /// First vertex.
            first_vertex: i32,
            /// First instance.
            first_instance: i32,
        },
        /// `Pipeline::set_index_buffer` (size of the bound range + type).
        SetIndexBuffer {
            /// Byte size of the bound range.
            size: i32,
            /// Index element type.
            index_type: IndexType,
        },
        /// `Pipeline::set_primitive_topology`.
        SetPrimitiveTopology(PrimitiveTopology),
        /// `Pipeline::clear_render_target_color`.
        ClearColor {
            /// Render target index.
            index: i32,
            /// First layer.
            layer: i32,
            /// Layer count.
            layer_count: i32,
            /// RGBA component mask.
            component_mask: u32,
            /// Clear color.
            color: ColorF,
        },
        /// `Pipeline::clear_render_target_depth_stencil`.
        ClearDepthStencil {
            /// First layer.
            layer: i32,
            /// Layer count.
            layer_count: i32,
            /// Depth clear value.
            depth_value: f32,
            /// Whether depth is cleared.
            depth_mask: bool,
            /// Stencil clear value.
            stencil_value: i32,
            /// Stencil write mask.
            stencil_mask: i32,
        },
    }

    thread_local! {
        static CALLS: RefCell<Vec<PipelineCall>> = const { RefCell::new(Vec::new()) };
    }

    /// Records one call (invoked by the `NullPipeline` draw-path methods).
    pub fn push(call: PipelineCall) {
        CALLS.with(|calls| calls.borrow_mut().push(call));
    }

    /// Drains and returns every call recorded on this thread so far.
    pub fn take() -> Vec<PipelineCall> {
        CALLS.with(|calls| calls.borrow_mut().drain(..).collect())
    }
}

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

/// Record-not-render host renderer (see the module documentation).
pub struct NullRenderer;

/// No-op pipeline: accepts all state/draw/dispatch calls and discards them.
pub struct NullPipeline;

/// No-op presentation window.
pub struct NullWindow;

/// Inert host texture: data uploads are discarded, downloads return empty.
pub struct NullTexture;

/// Inert host program: always reports a successful link.
pub struct NullProgram;

/// Inert host sampler.
pub struct NullSampler;

/// Counter event that completes immediately with a value of `0`, so counter
/// report semaphore writes never stall the engine (see the module docs).
pub struct NullCounterEvent;

/// Inert image array.
pub struct NullImageArray;

/// Inert texture array.
pub struct NullTextureArray;

// ---------------------------------------------------------------------------
// Capabilities
// ---------------------------------------------------------------------------

/// Fixed capabilities for the record-not-render backend.
///
/// Shaped like C# `Ryujinx.Graphics.Vulkan.VulkanRenderer.GetCapabilities` on
/// a well-featured device: descriptor set indices 0-3
/// (`PipelineBase.UniformSetIndex`..`ImageSetIndex`), per-stage limits from
/// `Ryujinx.Graphics.Vulkan.Constants` (18/16/64/16), and nonzero alignments
/// so downstream size/alignment arithmetic is well-defined. Feature bits are
/// broadly `true` so the engines take their native paths instead of host
/// emulation fallbacks; the precise values do not matter for a backend that
/// discards rendering work.
fn null_capabilities() -> Capabilities {
    Capabilities {
        api: TargetApi::Vulkan,
        vendor_name: "NullRenderer".to_owned(),

        // Format support.
        supports_astc_compression: true,
        supports_bc123_compression: true,
        supports_bc45_compression: true,
        supports_bc67_compression: true,
        supports_etc2_compression: true,
        supports_3d_texture_compression: true,
        supports_bgra_format: true,
        supports_r4g4b4a4_format: true,
        supports_scaled_vertex_formats: true,
        supports_snorm_buffer_texture_format: true,
        supports_5bit_component_format: true,

        // Feature support.
        supports_blend_equation_advanced: true,
        supports_fragment_shader_interlock: true,
        supports_geometry_shader: true,
        supports_geometry_shader_passthrough: true,
        supports_transform_feedback: true,
        supports_image_load_formatted: true,
        supports_layer_vertex_tessellation: true,
        supports_mismatching_view_format: true,
        supports_cubemap_view: true,
        supports_non_constant_texture_offset: true,
        supports_quads: true,
        supports_separate_sampler: true,
        supports_shader_ballot: true,
        supports_shader_barrier_divergence: true,
        supports_shader_float16: false,
        supports_demote_to_helper_invocation: false,
        supports_subgroup_quad: false,
        supports_subgroup_arithmetic: false,
        supports_shader_float64: true,
        supports_shader_non_uniform_indexing: false,
        supports_texture_gather_offsets: true,
        supports_texture_shadow_lod: true,
        supports_vertex_store_and_atomics: true,
        supports_viewport_index_vertex_tessellation: true,
        supports_viewport_mask: true,
        supports_viewport_swizzle: true,
        supports_indirect_parameters: true,
        supports_depth_clip_control: true,
        supports_buffer_device_address: false,

        // Descriptor set indices (C# `PipelineBase` constants).
        uniform_buffer_set_index: 0,
        storage_buffer_set_index: 1,
        texture_set_index: 2,
        image_set_index: 3,
        extra_set_base_index: 4,
        maximum_extra_sets: 8,

        // Per-stage limits (C# `Ryujinx.Graphics.Vulkan.Constants`).
        maximum_uniform_buffers_per_stage: 18,
        maximum_storage_buffers_per_stage: 16,
        maximum_textures_per_stage: 64,
        maximum_images_per_stage: 16,

        // Misc limits: GM20B-plausible, and crucially nonzero where the
        // engines use them as divisors or alignments.
        maximum_compute_shared_memory_size: 0xC000,
        maximum_supported_anisotropy: 16.0,
        shader_subgroup_size: 32,
        storage_buffer_offset_alignment: 256,
        texture_buffer_offset_alignment: 16,
        gather_bias_precision: 0,
        maximum_gpu_memory: 4 * 1024 * 1024 * 1024,

        // Driver quirks: a backend with no driver has no quirks.
        ..Capabilities::default()
    }
}

// ---------------------------------------------------------------------------
// Renderer
// ---------------------------------------------------------------------------

impl BackendRenderer for NullRenderer {
    type Pipeline = NullPipeline;
    type Window = NullWindow;
    type Texture = NullTexture;
    type Program = NullProgram;
    type Sampler = NullSampler;
    type CounterEvent = NullCounterEvent;
    type ImageArray = NullImageArray;
    type TextureArray = NullTextureArray;
    type InterruptAction = dyn Fn(Box<dyn FnOnce() + Send>) + Send + Sync;

    fn prefer_threading(&self) -> bool {
        false
    }
    fn pipeline(&self) -> &Self::Pipeline {
        &NullPipeline
    }
    fn window(&self) -> &Self::Window {
        &NullWindow
    }
    fn program_count(&self) -> u32 {
        0
    }
    fn initialize(&mut self, _log_level: GraphicsDebugLevel) {}
    fn background_context_action(
        &self,
        action: Box<dyn FnOnce() + Send>,
        _always_background: bool,
    ) {
        // Run inline: there is no background host context to defer to.
        action();
    }
    fn create_buffer(&self, _size: i32, _access: BufferAccess) -> BufferHandle {
        BufferHandle::NULL
    }
    fn create_buffer_from_host(&self, _pointer: *const u8, _size: i32) -> BufferHandle {
        BufferHandle::NULL
    }
    fn create_buffer_sparse(&self, _storage_buffers: &[BufferRange]) -> BufferHandle {
        BufferHandle::NULL
    }
    fn create_image_array(&self, _size: i32, _is_buffer: bool) -> Self::ImageArray {
        NullImageArray
    }
    fn create_program(&self, _shaders: &[ShaderSource], _info: ShaderInfo) -> Self::Program {
        NullProgram
    }
    fn create_sampler(&self, _info: SamplerCreateInfo) -> Self::Sampler {
        NullSampler
    }
    fn create_texture(&self, _info: TextureCreateInfo) -> Self::Texture {
        NullTexture
    }
    fn create_texture_array(&self, _size: i32, _is_buffer: bool) -> Self::TextureArray {
        NullTextureArray
    }
    fn prepare_host_mapping(&self, _address: usize, _size: u64) -> bool {
        false
    }
    fn create_sync(&self, _id: u64, _strict: bool) {}
    fn delete_buffer(&self, _buffer: BufferHandle) {}
    fn get_buffer_data(&self, _buffer: BufferHandle, _offset: i32, _size: i32) -> Vec<u8> {
        Vec::new()
    }
    fn get_capabilities(&self) -> Capabilities {
        null_capabilities()
    }
    fn get_current_sync(&self) -> u64 {
        // All syncs are considered reached immediately (create_sync is a
        // no-op), so pending sync-gated cleanups always run.
        u64::MAX
    }
    fn get_hardware_info(&self) -> HardwareInfo {
        HardwareInfo {
            gpu_vendor: "Ryujinx".to_owned(),
            gpu_model: "NullRenderer".to_owned(),
            gpu_driver: "record-not-render".to_owned(),
        }
    }
    fn load_program_binary(
        &self,
        _program_binary: &[u8],
        _has_fragment_shader: bool,
        _info: ShaderInfo,
    ) -> Self::Program {
        NullProgram
    }
    fn set_buffer_data(&self, _buffer: BufferHandle, _offset: i32, _data: &[u8]) {}
    fn update_counters(&self) {}
    fn pre_frame(&self) {}
    fn report_counter(
        &self,
        _counter_type: CounterType,
        _divisor: f32,
        _host_reserved: bool,
    ) -> Self::CounterEvent {
        NullCounterEvent
    }
    fn reset_counter(&self, _counter_type: CounterType) {}
    fn wait_sync(&self, _id: u64) {}
    fn set_interrupt_action(&self, _action: Box<Self::InterruptAction>) {}
    fn screenshot(&self) -> Option<ScreenCaptureImageInfo> {
        None
    }
}

// ---------------------------------------------------------------------------
// Pipeline
// ---------------------------------------------------------------------------

impl Pipeline for NullPipeline {
    type Texture = NullTexture;
    type Sampler = NullSampler;
    type Program = NullProgram;
    type CounterEvent = NullCounterEvent;
    type ImageArray = NullImageArray;
    type TextureArray = NullTextureArray;

    fn barrier(&self) {}
    fn begin_transform_feedback(&self, _topology: PrimitiveTopology) {}
    fn clear_buffer(&self, _dest: BufferHandle, _offset: i32, _size: i32, _value: u32) {}
    fn clear_render_target_color(
        &self,
        index: i32,
        layer: i32,
        layer_count: i32,
        component_mask: u32,
        color: ColorF,
    ) {
        #[cfg(test)]
        recording::push(recording::PipelineCall::ClearColor {
            index,
            layer,
            layer_count,
            component_mask,
            color,
        });
        #[cfg(not(test))]
        let _ = (index, layer, layer_count, component_mask, color);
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
        #[cfg(test)]
        recording::push(recording::PipelineCall::ClearDepthStencil {
            layer,
            layer_count,
            depth_value,
            depth_mask,
            stencil_value,
            stencil_mask,
        });
        #[cfg(not(test))]
        let _ = (
            layer,
            layer_count,
            depth_value,
            depth_mask,
            stencil_value,
            stencil_mask,
        );
    }
    fn command_buffer_barrier(&self) {}
    fn copy_buffer(
        &self,
        _src: BufferHandle,
        _dst: BufferHandle,
        _src_offset: i32,
        _dst_offset: i32,
        _size: i32,
    ) {
    }
    fn dispatch_compute(&self, _groups_x: i32, _groups_y: i32, _groups_z: i32) {}
    fn draw(&self, vertex_count: i32, instance_count: i32, first_vertex: i32, first_instance: i32) {
        #[cfg(test)]
        recording::push(recording::PipelineCall::Draw {
            vertex_count,
            instance_count,
            first_vertex,
            first_instance,
        });
        #[cfg(not(test))]
        let _ = (vertex_count, instance_count, first_vertex, first_instance);
    }
    fn draw_indexed(
        &self,
        index_count: i32,
        instance_count: i32,
        first_index: i32,
        first_vertex: i32,
        first_instance: i32,
    ) {
        #[cfg(test)]
        recording::push(recording::PipelineCall::DrawIndexed {
            index_count,
            instance_count,
            first_index,
            first_vertex,
            first_instance,
        });
        #[cfg(not(test))]
        let _ = (
            index_count,
            instance_count,
            first_index,
            first_vertex,
            first_instance,
        );
    }
    fn draw_indexed_indirect(&self, _indirect_buffer: BufferRange) {}
    fn draw_indexed_indirect_count(
        &self,
        _indirect_buffer: BufferRange,
        _parameter_buffer: BufferRange,
        _max_draw_count: i32,
        _stride: i32,
    ) {
    }
    fn draw_indirect(&self, _indirect_buffer: BufferRange) {}
    fn draw_indirect_count(
        &self,
        _indirect_buffer: BufferRange,
        _parameter_buffer: BufferRange,
        _max_draw_count: i32,
        _stride: i32,
    ) {
    }
    fn draw_texture(
        &self,
        _texture: &Self::Texture,
        _sampler: &Self::Sampler,
        _src_region: Extents2DF,
        _dst_region: Extents2DF,
    ) {
    }
    fn end_transform_feedback(&self) {}
    fn set_alpha_test(&self, _enable: bool, _reference: f32, _op: CompareOp) {}
    fn set_blend_state_advanced(&self, _blend: AdvancedBlendDescriptor) {}
    fn set_blend_state(&self, _index: i32, _blend: BlendDescriptor) {}
    fn set_depth_bias(&self, _enables: PolygonModeMask, _factor: f32, _units: f32, _clamp: f32) {}
    fn set_depth_clamp(&self, _clamp: bool) {}
    fn set_depth_mode(&self, _mode: DepthMode) {}
    fn set_depth_test(&self, _depth_test: DepthTestDescriptor) {}
    fn set_face_culling(&self, _enable: bool, _face: Face) {}
    fn set_front_face(&self, _front_face: FrontFace) {}
    fn set_index_buffer(&self, buffer: BufferRange, index_type: IndexType) {
        #[cfg(test)]
        recording::push(recording::PipelineCall::SetIndexBuffer {
            size: buffer.size,
            index_type,
        });
        #[cfg(not(test))]
        let _ = (buffer, index_type);
    }
    fn set_image(&self, _stage: ShaderStage, _binding: i32, _texture: &Self::Texture) {}
    fn set_image_array(&self, _stage: ShaderStage, _binding: i32, _array: &Self::ImageArray) {}
    fn set_image_array_separate(
        &self,
        _stage: ShaderStage,
        _set_index: i32,
        _array: &Self::ImageArray,
    ) {
    }
    fn set_line_parameters(&self, _width: f32, _smooth: bool) {}
    fn set_logic_op_state(&self, _enable: bool, _op: LogicalOp) {}
    fn set_multisample_state(&self, _multisample: MultisampleDescriptor) {}
    fn set_patch_parameters(&self, _vertices: i32, _outer_level: &[f32], _inner_level: &[f32]) {}
    fn set_point_parameters(
        &self,
        _size: f32,
        _is_program_point_size: bool,
        _enable_point_sprite: bool,
        _origin: Origin,
    ) {
    }
    fn set_polygon_mode(&self, _front_mode: PolygonMode, _back_mode: PolygonMode) {}
    fn set_primitive_restart(&self, _enable: bool, _index: i32) {}
    fn set_primitive_topology(&self, topology: PrimitiveTopology) {
        #[cfg(test)]
        recording::push(recording::PipelineCall::SetPrimitiveTopology(topology));
        #[cfg(not(test))]
        let _ = topology;
    }
    fn set_program(&self, _program: &Self::Program) {}
    fn set_rasterizer_discard(&self, _discard: bool) {}
    fn set_render_target_color_masks(&self, _component_mask: &[u32]) {}
    fn set_render_targets(
        &self,
        _colors: &[Option<&Self::Texture>],
        _depth_stencil: Option<&Self::Texture>,
    ) {
    }
    fn set_scissors(&self, _regions: &[Rectangle<i32>]) {}
    fn set_stencil_test(&self, _stencil_test: StencilTestDescriptor) {}
    fn set_storage_buffers(&self, _buffers: &[BufferAssignment]) {}
    fn set_texture_and_sampler(
        &self,
        _stage: ShaderStage,
        _binding: i32,
        _texture: &Self::Texture,
        _sampler: Option<&Self::Sampler>,
    ) {
    }
    fn set_texture_array(&self, _stage: ShaderStage, _binding: i32, _array: &Self::TextureArray) {}
    fn set_texture_array_separate(
        &self,
        _stage: ShaderStage,
        _set_index: i32,
        _array: &Self::TextureArray,
    ) {
    }
    fn set_transform_feedback_buffers(&self, _buffers: &[BufferRange]) {}
    fn set_uniform_buffers(&self, _buffers: &[BufferAssignment]) {}
    fn set_user_clip_distance(&self, _index: i32, _enable_clip: bool) {}
    fn set_vertex_attribs(&self, _vertex_attribs: &[VertexAttribDescriptor]) {}
    fn set_vertex_buffers(&self, _vertex_buffers: &[VertexBufferDescriptor]) {}
    fn set_viewports(&self, _viewports: &[Viewport]) {}
    fn texture_barrier(&self) {}
    fn texture_barrier_tiled(&self) {}
    fn try_host_conditional_rendering_value(
        &self,
        _value: &Self::CounterEvent,
        _compare: u64,
        _is_equal: bool,
    ) -> bool {
        false
    }
    fn try_host_conditional_rendering_event(
        &self,
        _value: &Self::CounterEvent,
        _compare: &Self::CounterEvent,
        _is_equal: bool,
    ) -> bool {
        false
    }
    fn end_host_conditional_rendering(&self) {}
}

// ---------------------------------------------------------------------------
// Window
// ---------------------------------------------------------------------------

impl Window for NullWindow {
    type Texture = NullTexture;

    fn present(
        &self,
        _texture: &Self::Texture,
        _crop: ImageCrop,
        swap_buffers: Box<dyn FnOnce() + Send>,
    ) {
        // Complete the presentation immediately so frame pacing never stalls
        // on a backend with no real swapchain.
        swap_buffers();
    }
    fn set_size(&self, _width: i32, _height: i32) {}
    fn change_vsync_mode(&self, _mode: VSyncMode) {}
    fn set_anti_aliasing(&self, _anti_aliasing: AntiAliasing) {}
    fn set_scaling_filter(&self, _filter_type: ScalingFilter) {}
    fn set_scaling_filter_level(&self, _level: f32) {}
    fn set_color_space_passthrough(&self, _enabled: bool) {}
}

// ---------------------------------------------------------------------------
// Resources
// ---------------------------------------------------------------------------

impl Texture for NullTexture {
    fn width(&self) -> i32 {
        0
    }
    fn height(&self) -> i32 {
        0
    }
    fn copy_to(&self, _dest: &Self, _first_layer: i32, _first_level: i32) {}
    fn copy_to_layer(
        &self,
        _dest: &Self,
        _src_layer: i32,
        _dst_layer: i32,
        _src_level: i32,
        _dst_level: i32,
    ) {
    }
    fn copy_to_region(
        &self,
        _dest: &Self,
        _src_region: Extents2D,
        _dst_region: Extents2D,
        _linear_filter: bool,
    ) {
    }
    fn copy_to_buffer(&self, _range: BufferRange, _layer: i32, _level: i32, _stride: i32) {}
    fn create_view(&self, _info: TextureCreateInfo, _first_layer: i32, _first_level: i32) -> Self {
        Self
    }
    fn get_data(&self) -> Vec<u8> {
        Vec::new()
    }
    fn get_data_layer_level(&self, _layer: i32, _level: i32) -> Vec<u8> {
        Vec::new()
    }
    fn set_data(&self, _data: Vec<u8>) {}
    fn set_data_layer_level(&self, _data: Vec<u8>, _layer: i32, _level: i32) {}
    fn set_data_region(&self, _data: Vec<u8>, _layer: i32, _level: i32, _region: Rectangle<i32>) {}
    fn set_storage(&self, _buffer: BufferRange) {}
    fn release(&self) {}
}

impl Program for NullProgram {
    fn check_program_link(&self, _blocking: bool) -> ProgramLinkStatus {
        ProgramLinkStatus::Success
    }
    fn get_binary(&self) -> Vec<u8> {
        Vec::new()
    }
    fn as_any(&self) -> &dyn core::any::Any {
        self
    }
}

impl Sampler for NullSampler {}

impl CounterEvent for NullCounterEvent {
    fn invalid(&self) -> bool {
        false
    }
    fn set_invalid(&self, _value: bool) {}
    fn reserve_for_host_access(&self) -> bool {
        true
    }
    fn flush(&self) {}
    fn poll_result(&self) -> Option<u64> {
        // Counter queries complete immediately with 0: the guest-visible
        // `CounterData` write-back always lands (see the module docs).
        Some(0)
    }
}

impl ImageArray for NullImageArray {
    type Texture = NullTexture;
    fn set_images(&self, _index: i32, _images: &[&Self::Texture]) {}
}

impl TextureArray for NullTextureArray {
    type Texture = NullTexture;
    type Sampler = NullSampler;
    fn set_samplers(&self, _index: i32, _samplers: &[&Self::Sampler]) {}
    fn set_textures(&self, _index: i32, _textures: &[&Self::Texture]) {}
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graphics_config::GraphicsConfig;
    use ryujinx_common::configuration::DirtyHacks;

    #[test]
    fn gpu_context_constructs_over_null_renderer() {
        let ctx = crate::gpu_context::GpuContext::new(
            NullRenderer,
            GraphicsConfig::default(),
            DirtyHacks::default(),
        );
        ctx.set_gpu_thread();
        let caps = ctx.capabilities();
        assert_eq!(caps.api, TargetApi::Vulkan);
    }

    #[test]
    fn capabilities_have_nonzero_limits_and_alignments() {
        let caps = null_capabilities();
        assert!(caps.storage_buffer_offset_alignment > 0);
        assert!(caps.texture_buffer_offset_alignment > 0);
        assert!(caps.maximum_compute_shared_memory_size > 0);
        assert!(caps.maximum_supported_anisotropy > 0.0);
        assert!(caps.shader_subgroup_size > 0);
        assert!(caps.maximum_uniform_buffers_per_stage > 0);
        assert!(caps.maximum_storage_buffers_per_stage > 0);
        assert!(caps.maximum_textures_per_stage > 0);
        assert!(caps.maximum_images_per_stage > 0);
        assert!(caps.maximum_gpu_memory > 0);
    }

    #[test]
    fn counter_events_complete_immediately_with_zero() {
        let evt = NullRenderer.report_counter(CounterType::SamplesPassed, 1.0, false);
        assert_eq!(evt.poll_result(), Some(0));
        assert!(evt.reserve_for_host_access());
        assert!(!evt.invalid());
    }

    #[test]
    fn renderer_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<NullRenderer>();
    }
}
