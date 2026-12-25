// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Core GPU abstraction traits.
//!
//! Corresponds to the C# interfaces `IRenderer`, `IPipeline`, `ITexture`,
//! `IProgram`, `ISampler`, `IWindow`, `ICounterEvent`, `IImageArray`, and
//! `ITextureArray`.

use crate::enums::{
    BufferAccess, CompareOp, CounterType, DepthMode, Face, FrontFace, IndexType, LogicalOp, Origin,
    PolygonMode, PolygonModeMask, PrimitiveTopology, ProgramLinkStatus,
};
use crate::types::{
    AdvancedBlendDescriptor, BlendDescriptor, BufferAssignment, BufferHandle, BufferRange,
    Capabilities, ColorF, DepthTestDescriptor, Extents2DF, HardwareInfo, ImageCrop,
    MultisampleDescriptor, ProgramPipelineState, Rectangle, ResourceLayout, SamplerCreateInfo,
    ScreenCaptureImageInfo, StencilTestDescriptor, TextureCreateInfo, VertexAttribDescriptor,
    VertexBufferDescriptor, Viewport,
};

// We re-use the descriptors from enums via the type aliases below to keep
// the trait signatures readable.  The descriptor types live in `types` but
// are re-exported from the crate root.

/// Shader source for program creation.
#[derive(Debug, Clone)]
pub struct ShaderSource {
    /// GLSL or HLSL source code (if any).
    pub code: Option<String>,
    /// SPIR-V or pre-compiled binary (if any).
    pub binary_code: Option<Vec<u8>>,
    /// Shader stage.
    pub stage: ShaderStage,
    /// Target language.
    pub language: TargetLanguage,
}

/// Shader pipeline stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum ShaderStage {
    /// Compute shader.
    #[default]
    Compute = 0,
    /// Vertex shader.
    Vertex = 1,
    /// Tessellation control (hull) shader.
    TessellationControl = 2,
    /// Tessellation evaluation (domain) shader.
    TessellationEvaluation = 3,
    /// Geometry shader.
    Geometry = 4,
    /// Fragment (pixel) shader.
    Fragment = 5,
}

/// Number of shader stages.
pub const SHADER_STAGE_COUNT: u8 = 6;

impl ShaderStage {
    /// Whether this stage supports render scale values.
    #[must_use]
    pub const fn supports_render_scale(self) -> bool {
        matches!(self, Self::Vertex | Self::Fragment | Self::Compute)
    }

    /// Whether this is a vertex, tessellation, or geometry stage.
    #[must_use]
    pub const fn is_vtg(self) -> bool {
        matches!(
            self,
            Self::Vertex
                | Self::TessellationControl
                | Self::TessellationEvaluation
                | Self::Geometry
        )
    }
}

/// Target shading language for code generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum TargetLanguage {
    /// GLSL text output.
    Glsl = 0,
    /// SPIR-V binary output.
    Spirv = 1,
    /// ARB assembly (legacy).
    Arb = 2,
}

/// Shader program metadata.
#[derive(Debug, Clone)]
pub struct ShaderInfo {
    /// Fragment output map.
    pub fragment_output_map: u32,
    /// Resource layout.
    pub resource_layout: ResourceLayout,
    /// Optional pipeline state for background shader compilation.
    pub pipeline_state: Option<ProgramPipelineState>,
    /// Whether this was loaded from cache.
    pub from_cache: bool,
}

// ---------------------------------------------------------------------------
// Core traits
// ---------------------------------------------------------------------------

/// GPU renderer backend -- the main entry point a graphics backend implements.
///
/// This carries no `Send + Sync` bound, so a backend whose GPU handle is
/// thread-affine (e.g. an OpenGL context) can implement it. The emulator core
/// consumes the `Send + Sync` [`Renderer`] (a `BackendRenderer` that is also
/// `Send + Sync`); a thread-affine backend is made into one by wrapping it in
/// [`crate::multithreading::ThreadedRenderer`].
///
/// Corresponds to C# `IRenderer : IDisposable`.
#[allow(clippy::too_many_arguments)]
pub trait BackendRenderer {
    /// The texture implementation.
    type Texture: Texture;
    /// The sampler implementation.
    type Sampler: Sampler;
    /// The program implementation.
    type Program: Program;
    /// The counter event implementation.
    type CounterEvent: CounterEvent;
    /// The image array implementation (over this renderer's textures).
    type ImageArray: ImageArray<Texture = Self::Texture>;
    /// The texture array implementation (over this renderer's textures/samplers).
    type TextureArray: TextureArray<Texture = Self::Texture, Sampler = Self::Sampler>;
    /// The window implementation (presents this renderer's textures).
    type Window: Window<Texture = Self::Texture>;
    /// The pipeline implementation (operates on this renderer's resource types).
    type Pipeline: Pipeline<
            Texture = Self::Texture,
            Sampler = Self::Sampler,
            Program = Self::Program,
            CounterEvent = Self::CounterEvent,
            ImageArray = Self::ImageArray,
            TextureArray = Self::TextureArray,
        >;

    /// Whether the backend prefers threaded rendering.
    fn prefer_threading(&self) -> bool;

    /// Get the pipeline.
    fn pipeline(&self) -> &Self::Pipeline;

    /// Get the window surface manager.
    fn window(&self) -> &Self::Window;

    /// Number of compiled programs.
    fn program_count(&self) -> u32;

    /// Initialize the renderer.
    fn initialize(&mut self, log_level: GraphicsDebugLevel);

    /// Run an action on a background GL/VK context.
    fn background_context_action(&self, action: Box<dyn FnOnce() + Send>, always_background: bool);

    /// Create a GPU buffer.
    fn create_buffer(&self, size: i32, access: BufferAccess) -> BufferHandle;

    /// Create a GPU buffer backed by host memory.
    fn create_buffer_from_host(&self, pointer: *const u8, size: i32) -> BufferHandle;

    /// Create a sparse buffer.
    fn create_buffer_sparse(&self, storage_buffers: &[BufferRange]) -> BufferHandle;

    /// Create an image array.
    fn create_image_array(&self, size: i32, is_buffer: bool) -> Self::ImageArray;

    /// Create a shader program.
    fn create_program(&self, shaders: &[ShaderSource], info: ShaderInfo) -> Self::Program;

    /// Create a sampler.
    fn create_sampler(&self, info: SamplerCreateInfo) -> Self::Sampler;

    /// Create a texture.
    fn create_texture(&self, info: TextureCreateInfo) -> Self::Texture;

    /// Create a sparse virtual texture (`SPARSE_BINDING | SPARSE_RESIDENCY`)
    /// backed by on-demand memory pages bound during
    /// [`Texture::upload_sparse_regions`]. Backends without sparse image
    /// residency fall back to [`Self::create_texture`].
    fn create_texture_sparse(&self, info: TextureCreateInfo) -> Self::Texture {
        self.create_texture(info)
    }

    /// Create a texture array.
    fn create_texture_array(&self, size: i32, is_buffer: bool) -> Self::TextureArray;

    /// Prepare host memory mapping for the given address range.
    fn prepare_host_mapping(&self, address: usize, size: u64) -> bool;

    /// Create a sync point.
    fn create_sync(&self, id: u64, strict: bool);

    /// Delete a buffer.
    fn delete_buffer(&self, buffer: BufferHandle);

    /// Read data from a buffer.
    fn get_buffer_data(&self, buffer: BufferHandle, offset: i32, size: i32) -> Vec<u8>;

    /// Read data from a buffer whose target GPU writes have already been
    /// synchronized via [`Self::wait_sync`]. Backends with thread-safe
    /// persistently mapped buffers can read directly off the render thread
    /// without stalling command recording or forcing a mid-frame flush.
    fn get_buffer_data_synced(&self, buffer: BufferHandle, offset: i32, size: i32) -> Vec<u8> {
        self.get_buffer_data(buffer, offset, size)
    }

    /// Query backend capabilities.
    fn get_capabilities(&self) -> Capabilities;

    /// Get the current sync point.
    fn get_current_sync(&self) -> u64;

    /// Get hardware info.
    fn get_hardware_info(&self) -> HardwareInfo;

    /// Load a pre-compiled program binary.
    fn load_program_binary(
        &self,
        program_binary: &[u8],
        has_fragment_shader: bool,
        info: ShaderInfo,
    ) -> Self::Program;

    /// Write data to a buffer.
    fn set_buffer_data(&self, buffer: BufferHandle, offset: i32, data: &[u8]);

    /// Returns the 64-bit GPU device address (`VkDeviceAddress`) of `buffer`,
    /// or `0` if buffer device addresses are unsupported or the handle is invalid.
    fn get_buffer_device_address(&self, _buffer: BufferHandle) -> u64 {
        0
    }

    /// Imports an existing aligned host memory slice zero-copy as a GPU buffer
    /// (e.g. via `VK_EXT_external_memory_host`), returning `BufferHandle::NULL`
    /// if unsupported or alignment/commit requirements are not met.
    fn create_buffer_from_host_memory(&self, _host_ptr: usize, _size: i32) -> BufferHandle {
        BufferHandle::NULL
    }

    /// Update performance counters.
    fn update_counters(&self);

    /// Per-frame setup.
    fn pre_frame(&self);

    /// Report a counter event.
    fn report_counter(
        &self,
        counter_type: CounterType,
        divisor: f32,
        host_reserved: bool,
    ) -> Self::CounterEvent;

    /// Reset a counter.
    fn reset_counter(&self, counter_type: CounterType);

    /// Wait for a sync point.
    fn wait_sync(&self, id: u64);

    /// Callback type for interrupt actions.
    type InterruptAction: Fn(Box<dyn FnOnce() + Send>) + Send + Sync + ?Sized;

    /// Set the interrupt action callback.
    fn set_interrupt_action(&self, action: Box<Self::InterruptAction>);

    /// Capture a screenshot.
    fn screenshot(&self) -> Option<ScreenCaptureImageInfo>;

    /// Persist any backend-level caches (e.g. Vulkan `VkPipelineCache`) to disk.
    /// May return before the data is written; [`Self::shutdown`] waits for it.
    /// Default implementation is a no-op.
    fn flush_caches(&self) {}

    /// Flush any buffered commands in a threaded command stream to the backend
    /// render thread without blocking. Default implementation is a no-op.
    fn flush_commands(&self) {}

    /// Emit backend memory/resource diagnostic summary to stderr (enabled when
    /// `RYUJINX_DIAG_STATS=1`). Default implementation is a no-op.
    fn dump_diag_stats(&self) {}

    /// Returns live `(used_vram_mib, budget_vram_mib)` for the primary
    /// device-local VRAM heap, or `(0, 0)` when unavailable.
    fn vram_usage_mib(&self) -> (u64, u64) {
        (0, 0)
    }

    /// Cumulative bytes spilled from `DEVICE_LOCAL` VRAM into system RAM on
    /// low-VRAM discrete GPUs, or `0` when no overflow spilling occurred.
    fn vram_spill_bytes(&self) -> u64 {
        0
    }

    /// Returns `true` while the foreground render thread is actively compiling
    /// a graphics/compute pipeline (or within a short post-compile cooldown),
    /// allowing background pre-warm workers to yield CPU and driver compiler
    /// memory cleanly.
    fn is_foreground_pso_compiling(&self) -> bool {
        false
    }

    /// Announce that the session is over, so nothing rendered from now on is ever
    /// shown. The backend may skip rendering commands (draws, dispatches, clears,
    /// uploads, presents, pipeline compiles), including those already queued, but
    /// still has to release resources.
    ///
    /// Must not block. Can be called early, from any thread, and more than once;
    /// [`Self::shutdown`] implies it. Default is a no-op.
    fn begin_shutdown(&self) {}

    /// Deterministically drains and joins any backend render thread before
    /// process exit so Vulkan/driver resources tear down cleanly. Default is a
    /// no-op.
    fn shutdown(&self) {}
}

/// A [`BackendRenderer`] that is also `Send + Sync`.
///
/// This is the renderer interface the emulator core consumes. Any `Send + Sync`
/// backend (e.g. Vulkan) is one automatically; a thread-affine backend becomes
/// one by wrapping it in [`crate::multithreading::ThreadedRenderer`].
pub trait Renderer: BackendRenderer + Send + Sync {}

impl<T: BackendRenderer + Send + Sync> Renderer for T {}

/// GPU command pipeline.
///
/// Corresponds to C# `IPipeline` (~50 methods).
#[allow(clippy::too_many_arguments)]
pub trait Pipeline: Send + Sync {
    /// Associated texture type for this pipeline.
    type Texture: Texture;
    /// Associated sampler type.
    type Sampler: Sampler;
    /// Associated program type.
    type Program: Program;
    /// Associated counter event type.
    type CounterEvent: CounterEvent;
    /// Associated image array type.
    type ImageArray: ImageArray;
    /// Associated texture array type.
    type TextureArray: TextureArray;

    /// Memory barrier.
    fn barrier(&self);
    /// Begin transform feedback.
    fn begin_transform_feedback(&self, topology: PrimitiveTopology);
    /// Clear a buffer to a value.
    fn clear_buffer(&self, dest: BufferHandle, offset: i32, size: i32, value: u32);
    /// Clear render target color.
    fn clear_render_target_color(
        &self,
        index: i32,
        layer: i32,
        layer_count: i32,
        component_mask: u32,
        color: ColorF,
    );
    /// Clear render target depth/stencil.
    fn clear_render_target_depth_stencil(
        &self,
        layer: i32,
        layer_count: i32,
        depth_value: f32,
        depth_mask: bool,
        stencil_value: i32,
        stencil_mask: i32,
    );
    /// Command buffer barrier.
    fn command_buffer_barrier(&self);
    /// Copy between buffers.
    fn copy_buffer(
        &self,
        src: BufferHandle,
        dst: BufferHandle,
        src_offset: i32,
        dst_offset: i32,
        size: i32,
    );
    /// Dispatch compute.
    fn dispatch_compute(&self, groups_x: i32, groups_y: i32, groups_z: i32);
    /// Dispatch compute indirectly from a 3x`u32` `{x, y, z}` command in `indirect_buffer`.
    fn dispatch_compute_indirect(&self, _indirect_buffer: BufferRange) {}
    /// Draw primitives.
    fn draw(&self, vertex_count: i32, instance_count: i32, first_vertex: i32, first_instance: i32);
    /// Draw indexed.
    fn draw_indexed(
        &self,
        index_count: i32,
        instance_count: i32,
        first_index: i32,
        first_vertex: i32,
        first_instance: i32,
    );
    /// Draw indexed indirect.
    fn draw_indexed_indirect(&self, indirect_buffer: BufferRange);
    /// Draw indexed indirect with count.
    fn draw_indexed_indirect_count(
        &self,
        indirect_buffer: BufferRange,
        parameter_buffer: BufferRange,
        max_draw_count: i32,
        stride: i32,
    );
    /// Draw indirect.
    fn draw_indirect(&self, indirect_buffer: BufferRange);
    /// Draw indirect with count.
    fn draw_indirect_count(
        &self,
        indirect_buffer: BufferRange,
        parameter_buffer: BufferRange,
        max_draw_count: i32,
        stride: i32,
    );
    /// Draw textured rectangle.
    fn draw_texture(
        &self,
        texture: &Self::Texture,
        sampler: &Self::Sampler,
        src_region: Extents2DF,
        dst_region: Extents2DF,
    );
    /// End transform feedback.
    fn end_transform_feedback(&self);
    /// Set alpha test state.
    fn set_alpha_test(&self, enable: bool, reference: f32, op: CompareOp);
    /// Set advanced blend.
    fn set_blend_state_advanced(&self, blend: AdvancedBlendDescriptor);
    /// Set per-target blend state.
    fn set_blend_state(&self, index: i32, blend: BlendDescriptor);
    /// Set depth bias.
    fn set_depth_bias(&self, enables: PolygonModeMask, factor: f32, units: f32, clamp: f32);
    /// Set depth clamp.
    fn set_depth_clamp(&self, clamp: bool);
    /// Set depth mode.
    fn set_depth_mode(&self, mode: DepthMode);
    /// Set depth test.
    fn set_depth_test(&self, depth_test: DepthTestDescriptor);
    /// Set face culling.
    fn set_face_culling(&self, enable: bool, face: Face);
    /// Set front face winding.
    fn set_front_face(&self, front_face: FrontFace);
    /// Set index buffer.
    fn set_index_buffer(&self, buffer: BufferRange, index_type: IndexType);
    /// Bind an image to a shader stage.
    fn set_image(&self, stage: ShaderStage, binding: i32, texture: &Self::Texture);
    /// Bind an image array.
    fn set_image_array(&self, stage: ShaderStage, binding: i32, array: &Self::ImageArray);
    /// Bind an image array (separate set).
    fn set_image_array_separate(
        &self,
        stage: ShaderStage,
        set_index: i32,
        array: &Self::ImageArray,
    );
    /// Set line parameters.
    fn set_line_parameters(&self, width: f32, smooth: bool);
    /// Set logical operation.
    fn set_logic_op_state(&self, enable: bool, op: LogicalOp);
    /// Set multisample state.
    fn set_multisample_state(&self, multisample: MultisampleDescriptor);
    /// Set tessellation patch parameters.
    fn set_patch_parameters(&self, vertices: i32, outer_level: &[f32], inner_level: &[f32]);
    /// Set point parameters.
    fn set_point_parameters(
        &self,
        size: f32,
        is_program_point_size: bool,
        enable_point_sprite: bool,
        origin: Origin,
    );
    /// Set polygon mode.
    fn set_polygon_mode(&self, front_mode: PolygonMode, back_mode: PolygonMode);
    /// Set primitive restart.
    fn set_primitive_restart(&self, enable: bool, index: i32);
    /// Set primitive topology.
    fn set_primitive_topology(&self, topology: PrimitiveTopology);
    /// Set the active shader program.
    fn set_program(&self, program: &Self::Program);
    /// Set rasterizer discard.
    fn set_rasterizer_discard(&self, discard: bool);
    /// Set render target color masks.
    fn set_render_target_color_masks(&self, component_mask: &[u32]);
    /// Set render targets (preserving sparse `None` slots for MRT `VK_ATTACHMENT_UNUSED` / `GL_NONE`).
    fn set_render_targets(
        &self,
        colors: &[Option<&Self::Texture>],
        depth_stencil: Option<&Self::Texture>,
    );
    /// Set scissor regions.
    fn set_scissors(&self, regions: &[Rectangle<i32>]);
    /// Set stencil test.
    fn set_stencil_test(&self, stencil_test: StencilTestDescriptor);
    /// Set storage buffers.
    fn set_storage_buffers(&self, buffers: &[BufferAssignment]);
    /// Bind a texture and optional sampler (null/dummy sampler when `None`,
    /// e.g. for `texelFetch`/`TLD` or buffer textures).
    fn set_texture_and_sampler(
        &self,
        stage: ShaderStage,
        binding: i32,
        texture: &Self::Texture,
        sampler: Option<&Self::Sampler>,
    );
    /// Clear a texture/sampler binding so draws sample the backend null/dummy
    /// texture rather than a stale texture from a previous draw.
    fn unbind_texture(&self, _stage: ShaderStage, _binding: i32) {}
    /// Bind a texture array.
    fn set_texture_array(&self, stage: ShaderStage, binding: i32, array: &Self::TextureArray);
    /// Bind a texture array (separate set).
    fn set_texture_array_separate(
        &self,
        stage: ShaderStage,
        set_index: i32,
        array: &Self::TextureArray,
    );
    /// Set transform feedback buffers.
    fn set_transform_feedback_buffers(&self, buffers: &[BufferRange]);
    /// Set uniform buffers.
    fn set_uniform_buffers(&self, buffers: &[BufferAssignment]);
    /// Set user clip distance.
    fn set_user_clip_distance(&self, index: i32, enable_clip: bool);
    /// Set vertex attributes.
    fn set_vertex_attribs(&self, vertex_attribs: &[VertexAttribDescriptor]);
    /// Set vertex buffers.
    fn set_vertex_buffers(&self, vertex_buffers: &[VertexBufferDescriptor]);
    /// Set viewports.
    fn set_viewports(&self, viewports: &[Viewport]);
    /// Texture memory barrier.
    fn texture_barrier(&self);
    /// Tiled texture memory barrier.
    fn texture_barrier_tiled(&self);
    /// Try host-accelerated conditional rendering.
    fn try_host_conditional_rendering_value(
        &self,
        value: &Self::CounterEvent,
        compare: u64,
        is_equal: bool,
    ) -> bool;
    /// Try host-accelerated conditional rendering with two counters.
    fn try_host_conditional_rendering_event(
        &self,
        value: &Self::CounterEvent,
        compare: &Self::CounterEvent,
        is_equal: bool,
    ) -> bool;
    /// Begin host conditional rendering against a constant value without
    /// reporting back whether the host could predicate it.
    ///
    /// Only called for counters whose
    /// [`CounterEvent::supports_host_conditional_rendering`] returned `true`, and
    /// by then the caller has already committed to host predication. A backend
    /// that opts in must therefore honor the condition even when
    /// [`Self::try_host_conditional_rendering_value`] would decline.
    fn begin_host_conditional_rendering_value(
        &self,
        value: &Self::CounterEvent,
        compare: u64,
        is_equal: bool,
    ) {
        let _ = self.try_host_conditional_rendering_value(value, compare, is_equal);
    }
    /// Two-counter variant of [`Self::begin_host_conditional_rendering_value`],
    /// with the same contract.
    fn begin_host_conditional_rendering_event(
        &self,
        value: &Self::CounterEvent,
        compare: &Self::CounterEvent,
        is_equal: bool,
    ) {
        let _ = self.try_host_conditional_rendering_event(value, compare, is_equal);
    }
    /// End host conditional rendering.
    fn end_host_conditional_rendering(&self);
    /// Dynamic-dispatch entry point for host-accelerated conditional rendering
    /// against a constant value (used by GPU engine code holding `dyn CounterEvent`).
    fn try_host_conditional_rendering_dyn_value(
        &self,
        value: &dyn CounterEvent,
        compare: u64,
        is_equal: bool,
    ) -> bool {
        let _ = (value, compare, is_equal);
        false
    }
    /// Dynamic-dispatch entry point for host-accelerated conditional rendering
    /// comparing two counter events (used by GPU engine code holding `dyn CounterEvent`).
    fn try_host_conditional_rendering_dyn_event(
        &self,
        value: &dyn CounterEvent,
        compare: &dyn CounterEvent,
        is_equal: bool,
    ) -> bool {
        let _ = (value, compare, is_equal);
        false
    }
}

/// GPU texture.
///
/// Corresponds to C# `ITexture`.
pub trait Texture: Send + Sync {
    /// Width in texels.
    fn width(&self) -> i32;
    /// Height in texels.
    fn height(&self) -> i32;
    /// Copy entire texture to another.
    fn copy_to(&self, dest: &Self, first_layer: i32, first_level: i32);
    /// Copy specific layer/level.
    fn copy_to_layer(
        &self,
        dest: &Self,
        src_layer: i32,
        dst_layer: i32,
        src_level: i32,
        dst_level: i32,
    );
    /// Copy with region blit.
    fn copy_to_region(
        &self,
        dest: &Self,
        src_region: crate::types::Extents2D,
        dst_region: crate::types::Extents2D,
        linear_filter: bool,
    );
    /// Copy with region blit, decoding sRGB-encoded source RGB values to linear
    /// light before writing to a linear destination image (used by accelerated
    /// Switch 2 neural upscalers that fuse sRGB -> Linear EOTF on `R10G10B10A2Unorm`
    /// outputs). Backends without a dedicated EOTF pass fall back to
    /// [`Self::copy_to_region`].
    fn copy_to_region_srgb_to_linear(
        &self,
        dest: &Self,
        src_region: crate::types::Extents2D,
        dst_region: crate::types::Extents2D,
        linear_filter: bool,
    ) {
        self.copy_to_region(dest, src_region, dst_region, linear_filter);
    }
    /// Copy to a buffer.
    fn copy_to_buffer(&self, range: BufferRange, layer: i32, level: i32, stride: i32);
    /// Create a view of this texture.
    #[must_use]
    fn create_view(&self, info: TextureCreateInfo, first_layer: i32, first_level: i32) -> Self
    where
        Self: Sized;
    /// Read texture data.
    fn get_data(&self) -> Vec<u8>;
    /// Read texture data for a specific layer/level.
    fn get_data_layer_level(&self, layer: i32, level: i32) -> Vec<u8>;
    /// Set texture data (taking ownership).
    fn set_data(&self, data: Vec<u8>);
    /// Whether this texture supports zero-copy GPU zero-clearing via
    /// [`Self::clear_zero`] (uncompressed, non-sparse, non-buffer images with
    /// `TRANSFER_DST` usage). Must be cheap and safe to call from any thread.
    fn supports_clear_zero(&self) -> bool {
        false
    }
    /// Clear all mip levels and layers of this texture to zero directly on the
    /// GPU without allocating a CPU buffer or staging upload. Returns `true` if
    /// cleared, or `false` if the caller must fall back to [`Self::set_data`].
    fn clear_zero(&self) -> bool {
        false
    }
    /// Set texture data from a borrowed slice (backends with a staging ring
    /// override this to upload directly without allocating a temporary `Vec`).
    fn set_data_slice(&self, data: &[u8]) {
        self.set_data(data.to_vec());
    }
    /// Set texture data for a specific layer/level.
    fn set_data_layer_level(&self, data: Vec<u8>, layer: i32, level: i32);
    /// Set texture data for a subregion.
    fn set_data_region(&self, data: Vec<u8>, layer: i32, level: i32, region: Rectangle<i32>);
    /// Bind on-demand sparse backing pages (if sparse) and upload a batch of
    /// `(layer, level, region, data)` subregions in one submission.
    fn upload_sparse_regions(&self, regions: Vec<(i32, i32, Rectangle<i32>, Vec<u8>)>) {
        for (layer, level, region, data) in regions {
            self.set_data_region(data, layer, level, region);
        }
    }
    /// Set buffer storage for buffer textures.
    fn set_storage(&self, buffer: BufferRange);
    /// Release this texture.
    fn release(&self);
}

/// Shader program.
///
/// Corresponds to C# `IProgram : IDisposable`.
pub trait Program: Send + Sync {
    /// Check the link status.
    fn check_program_link(&self, blocking: bool) -> ProgramLinkStatus;
    /// Get the compiled binary for caching.
    fn get_binary(&self) -> Vec<u8>;
    /// Optional tight per-binding maximum byte sizes statically accessed in
    /// set-0 uniform buffers (`0` or `>= 65536` means unbounded).
    fn ubo_used_sizes(&self) -> Option<&[u32]> {
        None
    }
    /// Pre-compile the backend compute pipeline (`VkPipeline`) during disk
    /// shader cache loading so first runtime dispatch incurs zero PSO stall.
    /// Default implementation is a no-op for graphics programs and backends
    /// that do not lazily compile compute pipelines.
    fn prewarm_compute_pipeline(&self) {}
    /// Background variant of [`Self::prewarm_compute_pipeline`] that uses a
    /// dedicated secondary `VkPipelineCache` so post-startup async pre-warming
    /// never contends on the driver's foreground pipeline-cache mutex with
    /// active rendering.
    fn prewarm_compute_pipeline_background(&self) {
        self.prewarm_compute_pipeline();
    }
    /// Access the concrete type for downcasting. The shader cache stores host
    /// programs type-erased as `dyn Program`; the draw path downcasts back to the
    /// renderer's concrete `Program` to bind it on the pipeline. Implementors
    /// return `self`.
    fn as_any(&self) -> &dyn core::any::Any;
}

/// Texture sampler.
///
/// Corresponds to C# `ISampler : IDisposable` (empty marker interface).
pub trait Sampler: Send + Sync {}

/// Performance counter event.
///
/// Corresponds to C# `ICounterEvent : IDisposable`.
pub trait CounterEvent: Send + Sync {
    /// Whether this counter is invalid.
    fn invalid(&self) -> bool;
    /// Mark this counter as invalid.
    fn set_invalid(&self, value: bool);
    /// Reserve for host-side access.
    fn reserve_for_host_access(&self) -> bool;
    /// Flush the counter.
    fn flush(&self);
    /// The resolved counter value, if available (a non-consuming poll).
    ///
    /// Returns `Some(value)` once the GPU has produced the counter result, and
    /// `None` while it is still in flight. This is the poll equivalent of C#
    /// `ICounterEvent`'s `OnResult` callback: the GPU engine reads it after
    /// [`BackendRenderer::update_counters`] and writes
    /// the value back to guest memory. Backends without real query support
    /// return `None`.
    fn poll_result(&self) -> Option<u64>;
    /// Whether the backend guarantees host conditional rendering on this counter
    /// through [`Pipeline::begin_host_conditional_rendering_value`] and
    /// [`Pipeline::begin_host_conditional_rendering_event`], so a threaded
    /// command stream can queue the predicate without waiting for the render
    /// thread. Must be cheap and safe to call from any thread.
    fn supports_host_conditional_rendering(&self) -> bool {
        false
    }
    /// Optional downcast hook for backends that implement hardware conditional
    /// rendering (`VK_EXT_conditional_rendering`) from a type-erased `dyn CounterEvent`.
    fn as_any(&self) -> Option<&dyn std::any::Any> {
        None
    }
}

/// Windowing / presentation surface.
///
/// Corresponds to C# `IWindow`.
pub trait Window: Send + Sync {
    /// Associated texture type.
    type Texture: Texture;

    /// Present a texture to the screen.
    fn present(
        &self,
        texture: &Self::Texture,
        crop: ImageCrop,
        swap_buffers: Box<dyn FnOnce() + Send>,
    );
    /// Set the window size.
    fn set_size(&self, width: i32, height: i32);
    /// Change `VSync` mode.
    fn change_vsync_mode(&self, mode: VSyncMode);
    /// Set anti-aliasing method.
    fn set_anti_aliasing(&self, anti_aliasing: AntiAliasing);
    /// Set scaling filter type.
    fn set_scaling_filter(&self, filter_type: ScalingFilter);
    /// Set scaling filter level.
    fn set_scaling_filter_level(&self, level: f32);
    /// Set color space passthrough mode.
    fn set_color_space_passthrough(&self, enabled: bool);
}

/// Image array.
///
/// Corresponds to C# `IImageArray : IDisposable`.
pub trait ImageArray: Send + Sync {
    /// Associated texture type.
    type Texture: Texture;
    /// Bind images to array slots.
    fn set_images(&self, index: i32, images: &[&Self::Texture]);
}

/// Texture array.
///
/// Corresponds to C# `ITextureArray : IDisposable`.
pub trait TextureArray: Send + Sync {
    /// Associated texture type.
    type Texture: Texture;
    /// Associated sampler type.
    type Sampler: Sampler;
    /// Bind samplers to array slots.
    fn set_samplers(&self, index: i32, samplers: &[&Self::Sampler]);
    /// Bind textures to array slots.
    fn set_textures(&self, index: i32, textures: &[&Self::Texture]);
}

// ---------------------------------------------------------------------------
// Re-used configuration types (placeholders; full defs in ryujinx-common)
// ---------------------------------------------------------------------------

/// Graphics debug logging level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum GraphicsDebugLevel {
    /// No debug output.
    None,
    /// Errors only.
    Error,
    /// Performance warnings.
    Slowdowns,
    /// All messages.
    All,
}

/// `VSync` mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum VSyncMode {
    /// `VSync` aligned to Switch cadence (FIFO/Mailbox).
    Switch,
    /// `VSync` disabled (Immediate/Unbounded).
    Unbounded,
}

pub use ryujinx_common::configuration::{AntiAliasing, ScalingFilter};
