// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Value types -- handles, ranges, descriptors, geometry, and info structs.
//!
//! Corresponds to the C# readonly structs in `Ryujinx.Graphics.GAL`.

use crate::enums::{
    AddressMode, AdvancedBlendOp, AdvancedBlendOverlap, BlendFactor, BlendOp, CompareMode,
    CompareOp, DepthMode, DepthStencilMode, Face, FrontFace, LogicalOp, MagFilter, MinFilter,
    PolygonModeMask, PrimitiveTopology, ResourceStages, ResourceType, StencilOp, SwizzleComponent,
    SystemMemoryType, Target, ViewportSwizzle,
};
use crate::format::Format;
use std::hash::{Hash, Hasher};

// ---------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------

/// Generic axis-aligned rectangle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Rectangle<T> {
    /// X coordinate of the origin.
    pub x: T,
    /// Y coordinate of the origin.
    pub y: T,
    /// Width.
    pub width: T,
    /// Height.
    pub height: T,
}

impl<T> Rectangle<T> {
    /// Create a new rectangle.
    #[must_use]
    pub const fn new(x: T, y: T, width: T, height: T) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }
}

/// Integer 2D extents (region defined by two corners).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Extents2D {
    /// First X coordinate.
    pub x1: i32,
    /// First Y coordinate.
    pub y1: i32,
    /// Second X coordinate.
    pub x2: i32,
    /// Second Y coordinate.
    pub y2: i32,
}

impl Extents2D {
    /// Create new extents.
    #[must_use]
    pub const fn new(x1: i32, y1: i32, x2: i32, y2: i32) -> Self {
        Self { x1, y1, x2, y2 }
    }

    /// Reduce extents by a mip level.
    #[must_use]
    pub const fn reduce(self, level: i32) -> Self {
        let div = 1_i32 << level;
        Self {
            x1: self.x1 >> level,
            y1: self.y1 >> level,
            x2: (self.x2 + div - 1) / div,
            y2: (self.y2 + div - 1) / div,
        }
    }
}

/// Floating-point 2D extents.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Extents2DF {
    /// First X coordinate.
    pub x1: f32,
    /// First Y coordinate.
    pub y1: f32,
    /// Second X coordinate.
    pub x2: f32,
    /// Second Y coordinate.
    pub y2: f32,
}

impl Extents2DF {
    /// Create new float extents.
    #[must_use]
    pub const fn new(x1: f32, y1: f32, x2: f32, y2: f32) -> Self {
        Self { x1, y1, x2, y2 }
    }
}

/// RGBA floating-point color.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ColorF {
    /// Red channel.
    pub red: f32,
    /// Green channel.
    pub green: f32,
    /// Blue channel.
    pub blue: f32,
    /// Alpha channel.
    pub alpha: f32,
}

impl ColorF {
    /// Create a new color.
    #[must_use]
    pub const fn new(red: f32, green: f32, blue: f32, alpha: f32) -> Self {
        Self {
            red,
            green,
            blue,
            alpha,
        }
    }
}

// ---------------------------------------------------------------------------
// Buffer types
// ---------------------------------------------------------------------------

/// Opaque handle to a GPU buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(transparent)]
pub struct BufferHandle(u64);

impl BufferHandle {
    /// Null/invalid handle.
    pub const NULL: Self = Self(0);

    /// Create a handle from a raw value.
    #[must_use]
    pub const fn from_raw(value: u64) -> Self {
        Self(value)
    }

    /// Get the raw value of this handle.
    #[must_use]
    pub const fn as_raw(self) -> u64 {
        self.0
    }

    /// Convert to `i32` index (matches C# implicit `operator int`).
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub const fn as_index(self) -> i32 {
        self.0 as i32
    }
}

/// A sub-range of a GPU buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BufferRange {
    /// Buffer handle.
    pub handle: BufferHandle,
    /// Byte offset into the buffer.
    pub offset: i32,
    /// Byte size of the range.
    pub size: i32,
    /// Whether this range is used for writing.
    pub write: bool,
}

impl BufferRange {
    /// Empty / null range.
    pub const EMPTY: Self = Self {
        handle: BufferHandle::NULL,
        offset: 0,
        size: 0,
        write: false,
    };

    /// Create a new buffer range.
    #[must_use]
    pub const fn new(handle: BufferHandle, offset: i32, size: i32) -> Self {
        Self {
            handle,
            offset,
            size,
            write: false,
        }
    }

    /// Create a new buffer range with write flag.
    #[must_use]
    pub const fn with_write(handle: BufferHandle, offset: i32, size: i32, write: bool) -> Self {
        Self {
            handle,
            offset,
            size,
            write,
        }
    }
}

impl Default for BufferRange {
    fn default() -> Self {
        Self::EMPTY
    }
}

/// Buffer binding assignment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BufferAssignment {
    /// Binding slot index.
    pub binding: i32,
    /// Buffer range to bind.
    pub range: BufferRange,
}

impl BufferAssignment {
    /// Create a new assignment.
    #[must_use]
    pub const fn new(binding: i32, range: BufferRange) -> Self {
        Self { binding, range }
    }
}

// ---------------------------------------------------------------------------
// Viewport
// ---------------------------------------------------------------------------

/// GPU viewport with swizzle and depth range.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Viewport {
    /// Viewport region.
    pub region: Rectangle<f32>,
    /// X swizzle.
    pub swizzle_x: ViewportSwizzle,
    /// Y swizzle.
    pub swizzle_y: ViewportSwizzle,
    /// Z swizzle.
    pub swizzle_z: ViewportSwizzle,
    /// W swizzle.
    pub swizzle_w: ViewportSwizzle,
    /// Near depth.
    pub depth_near: f32,
    /// Far depth.
    pub depth_far: f32,
}

impl Viewport {
    /// Create a new viewport.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub const fn new(
        region: Rectangle<f32>,
        swizzle_x: ViewportSwizzle,
        swizzle_y: ViewportSwizzle,
        swizzle_z: ViewportSwizzle,
        swizzle_w: ViewportSwizzle,
        depth_near: f32,
        depth_far: f32,
    ) -> Self {
        Self {
            region,
            swizzle_x,
            swizzle_y,
            swizzle_z,
            swizzle_w,
            depth_near,
            depth_far,
        }
    }
}

// ---------------------------------------------------------------------------
// Descriptors
// ---------------------------------------------------------------------------

/// Blend state descriptor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlendDescriptor {
    /// Whether blending is enabled.
    pub enable: bool,
    /// Blend constant color.
    pub blend_constant: ColorF,
    /// Color blend operation.
    pub color_op: BlendOp,
    /// Color source factor.
    pub color_src_factor: BlendFactor,
    /// Color destination factor.
    pub color_dst_factor: BlendFactor,
    /// Alpha blend operation.
    pub alpha_op: BlendOp,
    /// Alpha source factor.
    pub alpha_src_factor: BlendFactor,
    /// Alpha destination factor.
    pub alpha_dst_factor: BlendFactor,
}

/// Advanced blend descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AdvancedBlendDescriptor {
    /// Advanced blend operation.
    pub op: AdvancedBlendOp,
    /// Overlap mode.
    pub overlap: AdvancedBlendOverlap,
    /// Whether source is pre-multiplied.
    pub src_pre_multiplied: bool,
}

/// Depth test descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DepthTestDescriptor {
    /// Whether depth testing is enabled.
    pub test_enable: bool,
    /// Whether depth writing is enabled.
    pub write_enable: bool,
    /// Depth comparison function.
    pub func: CompareOp,
}

/// Stencil test descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[allow(missing_docs)]
pub struct StencilTestDescriptor {
    pub test_enable: bool,
    pub front_func: CompareOp,
    pub front_s_fail: StencilOp,
    pub front_dp_pass: StencilOp,
    pub front_dp_fail: StencilOp,
    pub front_func_ref: i32,
    pub front_func_mask: i32,
    pub front_mask: i32,
    pub back_func: CompareOp,
    pub back_s_fail: StencilOp,
    pub back_dp_pass: StencilOp,
    pub back_dp_fail: StencilOp,
    pub back_func_ref: i32,
    pub back_func_mask: i32,
    pub back_mask: i32,
}

/// Multisample state descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MultisampleDescriptor {
    /// Alpha-to-coverage enabled.
    pub alpha_to_coverage_enable: bool,
    /// Alpha-to-coverage dithering enabled.
    pub alpha_to_coverage_dither_enable: bool,
    /// Alpha-to-one enabled.
    pub alpha_to_one_enable: bool,
}

/// Image crop/presentation parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImageCrop {
    /// Left crop boundary.
    pub left: i32,
    /// Right crop boundary.
    pub right: i32,
    /// Top crop boundary.
    pub top: i32,
    /// Bottom crop boundary.
    pub bottom: i32,
    /// Flip horizontally.
    pub flip_x: bool,
    /// Flip vertically.
    pub flip_y: bool,
    /// Whether aspect is stretched.
    pub is_stretched: bool,
    /// Aspect ratio X component.
    pub aspect_ratio_x: f32,
    /// Aspect ratio Y component.
    pub aspect_ratio_y: f32,
}

/// Vertex attribute descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VertexAttribDescriptor {
    /// Index of the vertex buffer this attribute reads from.
    pub buffer_index: i32,
    /// Byte offset within the vertex.
    pub offset: i32,
    /// Whether this attribute is forced to zero.
    pub is_zero: bool,
    /// Attribute format.
    pub format: Format,
}

/// Vertex buffer binding descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VertexBufferDescriptor {
    /// Buffer range.
    pub buffer: BufferRange,
    /// Byte stride between vertices.
    pub stride: i32,
    /// Instance divisor (0 = per-vertex).
    pub divisor: i32,
}

// ---------------------------------------------------------------------------
// Create info
// ---------------------------------------------------------------------------

/// Sampler creation parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplerCreateInfo {
    /// Minification filter.
    pub min_filter: MinFilter,
    /// Magnification filter.
    pub mag_filter: MagFilter,
    /// Enable seamless cubemap filtering.
    pub seamless_cubemap: bool,
    /// U (S) address mode.
    pub address_u: AddressMode,
    /// V (T) address mode.
    pub address_v: AddressMode,
    /// P (R) address mode.
    pub address_p: AddressMode,
    /// Comparison mode.
    pub compare_mode: CompareMode,
    /// Comparison operation.
    pub compare_op: CompareOp,
    /// Border color.
    pub border_color: ColorF,
    /// Minimum LOD.
    pub min_lod: f32,
    /// Maximum LOD.
    pub max_lod: f32,
    /// Mip LOD bias.
    pub mip_lod_bias: f32,
    /// Maximum anisotropy.
    pub max_anisotropy: f32,
}

impl SamplerCreateInfo {
    /// Create a simple sampler with the given filters and default state.
    #[must_use]
    pub const fn create(min_filter: MinFilter, mag_filter: MagFilter) -> Self {
        Self {
            min_filter,
            mag_filter,
            seamless_cubemap: false,
            address_u: AddressMode::ClampToEdge,
            address_v: AddressMode::ClampToEdge,
            address_p: AddressMode::ClampToEdge,
            compare_mode: CompareMode::None,
            compare_op: CompareOp::Always,
            border_color: ColorF::new(0.0, 0.0, 0.0, 0.0),
            min_lod: 0.0,
            max_lod: 0.0,
            mip_lod_bias: 0.0,
            max_anisotropy: 1.0,
        }
    }
}

/// Texture creation parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TextureCreateInfo {
    /// Width in texels.
    pub width: i32,
    /// Height in texels.
    pub height: i32,
    /// Depth (or array layers depending on target).
    pub depth: i32,
    /// Number of mip levels.
    pub levels: i32,
    /// Number of MSAA samples.
    pub samples: i32,
    /// Block width (>1 for compressed formats).
    pub block_width: i32,
    /// Block height (>1 for compressed formats).
    pub block_height: i32,
    /// Bytes per pixel (or per block for compressed).
    pub bytes_per_pixel: i32,
    /// Texture format.
    pub format: Format,
    /// Depth/stencil sampling mode.
    pub depth_stencil_mode: DepthStencilMode,
    /// Texture target.
    pub target: Target,
    /// Red swizzle.
    pub swizzle_r: SwizzleComponent,
    /// Green swizzle.
    pub swizzle_g: SwizzleComponent,
    /// Blue swizzle.
    pub swizzle_b: SwizzleComponent,
    /// Alpha swizzle.
    pub swizzle_a: SwizzleComponent,
}

/// What a texture has to support right from its creation, where a backend would
/// otherwise leave it out to keep the framebuffer compression of the hardware.
///
/// See [`crate::Texture::has_storage_usage`] and
/// [`crate::Texture::has_unrestricted_views`] for what a texture ended up with.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct TextureHostCaps {
    /// It can be bound as a storage image.
    pub force_storage_usage: bool,
    /// Its views can have any format with texels of the same size.
    pub force_unrestricted_mutable: bool,
    /// Prefer allocating the backing image in GPU-accessible system memory
    /// rather than `DEVICE_LOCAL` VRAM (used for in-place demotion of cold
    /// textures).
    pub prefer_system_memory: bool,
}

impl TextureCreateInfo {
    /// Whether this format is block-compressed.
    #[must_use]
    pub const fn is_compressed(&self) -> bool {
        (self.block_width | self.block_height) != 1
    }

    /// Byte size of a mip level (3D or layered).
    #[must_use]
    pub const fn mip_size(&self, level: i32) -> i32 {
        self.mip_stride(level) * self.level_height(level) * self.level_depth(level)
    }

    /// Byte size of a 2D slice of a mip level.
    #[must_use]
    pub const fn mip_size_2d(&self, level: i32) -> i32 {
        self.mip_stride(level) * self.level_height(level)
    }

    /// Row stride in bytes for a mip level, aligned to 4.
    #[must_use]
    pub const fn mip_stride(&self, level: i32) -> i32 {
        let w = self.level_width(level) * self.bytes_per_pixel;
        (w + 3) & !3
    }

    /// Depth or layer count.
    #[must_use]
    pub const fn depth_or_layers(&self) -> i32 {
        if matches!(self.target, Target::Texture3D) {
            self.depth
        } else {
            self.layers()
        }
    }

    /// Layer count.
    #[must_use]
    pub const fn layers(&self) -> i32 {
        match self.target {
            Target::Texture2DArray | Target::Texture2DMultisampleArray | Target::CubemapArray => {
                self.depth
            }
            Target::Cubemap => 6,
            _ => 1,
        }
    }

    const fn level_width(&self, level: i32) -> i32 {
        let w = Self::level_size(self.width, level);
        (w + self.block_width - 1) / self.block_width
    }

    const fn level_height(&self, level: i32) -> i32 {
        let h = Self::level_size(self.height, level);
        (h + self.block_height - 1) / self.block_height
    }

    const fn level_depth(&self, level: i32) -> i32 {
        if matches!(self.target, Target::Texture3D) {
            Self::level_size(self.depth, level)
        } else {
            self.layers()
        }
    }

    const fn level_size(size: i32, level: i32) -> i32 {
        let s = size >> level;
        if s < 1 { 1 } else { s }
    }
}

// ---------------------------------------------------------------------------
// Resource layout
// ---------------------------------------------------------------------------

/// Describes a shader resource binding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ResourceDescriptor {
    /// Binding slot.
    pub binding: i32,
    /// Descriptor count (for arrays).
    pub count: i32,
    /// Resource type.
    pub resource_type: ResourceType,
    /// Visible shader stages.
    pub stages: ResourceStages,
}

/// Describes a shader resource usage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ResourceUsage {
    /// Binding slot.
    pub binding: i32,
    /// Array length.
    pub array_length: i32,
    /// Resource type.
    pub resource_type: ResourceType,
    /// Visible shader stages.
    pub stages: ResourceStages,
    /// Whether the resource is written.
    pub write: bool,
}

/// Collection of resource descriptors for a descriptor set.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResourceDescriptorCollection {
    /// Descriptors in this set.
    pub descriptors: Vec<ResourceDescriptor>,
}

impl Hash for ResourceDescriptorCollection {
    fn hash<H: Hasher>(&self, state: &mut H) {
        for d in &self.descriptors {
            d.hash(state);
        }
    }
}

/// Collection of resource usages for a descriptor set.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResourceUsageCollection {
    /// Usages in this set.
    pub usages: Vec<ResourceUsage>,
}

/// Describes the full resource layout for a shader program.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResourceLayout {
    /// Descriptor sets.
    pub sets: Vec<ResourceDescriptorCollection>,
    /// Usage sets.
    pub set_usages: Vec<ResourceUsageCollection>,
}

// ---------------------------------------------------------------------------
// Pipeline state
// ---------------------------------------------------------------------------

/// Descriptor for a pipeline buffer binding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BufferPipelineDescriptor {
    /// Whether the buffer binding is enabled.
    pub enable: bool,
    /// Byte stride between vertices.
    pub stride: i32,
    /// Instance divisor.
    pub divisor: i32,
}

/// State required for a program to compile shaders.
///
/// Captures the full pipeline configuration at the time a shader is compiled.
#[derive(Debug, Clone, Copy, PartialEq)]
#[allow(missing_docs)]
// Mirrors the C# GAL `ProgramPipelineState`; per-attachment enable flags are an
// array plus discrete pipeline toggles, not a state machine to be refactored.
#[allow(clippy::struct_excessive_bools)]
pub struct ProgramPipelineState {
    pub samples_count: i32,
    pub attachment_enable: [bool; 8],
    pub attachment_formats: [Format; 8],
    pub depth_stencil_enable: bool,
    pub depth_stencil_format: Format,

    pub logic_op_enable: bool,
    pub logic_op: LogicalOp,
    pub blend_descriptors: [BlendDescriptor; 8],
    pub color_write_mask: [u32; 8],

    pub vertex_attrib_count: i32,
    pub vertex_attribs: [VertexAttribDescriptor; 32],

    pub vertex_buffer_count: i32,
    pub vertex_buffers: [BufferPipelineDescriptor; 32],

    pub depth_test: DepthTestDescriptor,
    pub stencil_test: StencilTestDescriptor,
    pub front_face: FrontFace,
    pub cull_mode: Face,
    pub cull_enable: bool,

    pub bias_enable: PolygonModeMask,

    pub line_width: f32,
    pub depth_clamp_enable: bool,
    pub rasterizer_discard: bool,
    pub topology: PrimitiveTopology,
    pub primitive_restart_enable: bool,
    pub patch_control_points: u32,

    pub depth_mode: DepthMode,
}

// ---------------------------------------------------------------------------
// Hardware / Capabilities
// ---------------------------------------------------------------------------

/// GPU hardware identification.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[allow(clippy::struct_field_names)]
pub struct HardwareInfo {
    /// GPU vendor string.
    pub gpu_vendor: String,
    /// GPU model string.
    pub gpu_model: String,
    /// GPU driver string.
    pub gpu_driver: String,
}

/// Enumerated GPU device information.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct DeviceInfo {
    /// Device ID.
    pub id: String,
    /// Vendor string.
    pub vendor: String,
    /// Device name.
    pub name: String,
    /// Whether this is a discrete GPU.
    pub is_discrete: bool,
}

/// Screenshot capture data.
#[derive(Debug, Clone)]
pub struct ScreenCaptureImageInfo {
    /// Image width.
    pub width: i32,
    /// Image height.
    pub height: i32,
    /// Whether pixel data is BGRA (vs RGBA).
    pub is_bgra: bool,
    /// Raw pixel data.
    pub data: Vec<u8>,
    /// Flip horizontally.
    pub flip_x: bool,
    /// Flip vertically.
    pub flip_y: bool,
}

/// GPU backend capabilities.
///
/// Reports supported features, limits, and driver quirks.
#[derive(Debug, Clone, Default, PartialEq)]
#[allow(missing_docs)]
#[allow(clippy::struct_excessive_bools)]
pub struct Capabilities {
    pub api: TargetApi,
    pub vendor_name: String,
    pub memory_type: SystemMemoryType,

    // Driver quirks
    pub has_front_facing_bug: bool,
    pub has_vector_indexing_bug: bool,
    pub needs_fragment_output_specialization: bool,
    pub reduce_shader_precision: bool,

    // Format support
    pub supports_astc_compression: bool,
    pub supports_bc123_compression: bool,
    pub supports_bc45_compression: bool,
    pub supports_bc67_compression: bool,
    pub supports_etc2_compression: bool,
    pub supports_3d_texture_compression: bool,
    pub supports_bgra_format: bool,
    pub supports_r4g4_format: bool,
    pub supports_r4g4b4a4_format: bool,
    pub supports_scaled_vertex_formats: bool,
    pub supports_snorm_buffer_texture_format: bool,
    pub supports_5bit_component_format: bool,
    pub supports_sparse_buffer: bool,
    pub supports_sparse_image_2d: bool,
    /// Whether the backend can allocate `OPTIMAL` textures in GPU-accessible
    /// non-`DEVICE_LOCAL` system memory (e.g. discrete NVIDIA/AMD GPUs).
    pub supports_system_memory_textures: bool,

    // Feature support
    pub supports_blend_equation_advanced: bool,
    pub supports_fragment_shader_interlock: bool,
    pub supports_fragment_shader_ordering_intel: bool,
    pub supports_geometry_shader: bool,
    pub supports_geometry_shader_passthrough: bool,
    pub supports_transform_feedback: bool,
    pub supports_image_load_formatted: bool,
    pub supports_layer_vertex_tessellation: bool,
    pub supports_mismatching_view_format: bool,
    pub supports_cubemap_view: bool,
    pub supports_non_constant_texture_offset: bool,
    pub supports_quads: bool,
    pub supports_separate_sampler: bool,
    pub supports_shader_ballot: bool,
    pub supports_shader_barrier_divergence: bool,
    pub supports_shader_float16: bool,
    pub supports_demote_to_helper_invocation: bool,
    /// Whether fragment shaders can use subgroup quad operations.
    pub supports_subgroup_quad: bool,
    /// Whether compute and fragment shaders can use subgroup arithmetic.
    pub supports_subgroup_arithmetic: bool,
    pub supports_shader_float64: bool,
    pub supports_shader_non_uniform_indexing: bool,
    pub supports_texture_gather_offsets: bool,
    pub supports_texture_shadow_lod: bool,
    pub supports_vertex_store_and_atomics: bool,
    pub supports_viewport_index_vertex_tessellation: bool,
    pub supports_viewport_mask: bool,
    pub supports_viewport_swizzle: bool,
    pub supports_indirect_parameters: bool,
    pub supports_depth_clip_control: bool,
    pub supports_buffer_device_address: bool,

    // Descriptor set indices
    pub uniform_buffer_set_index: i32,
    pub storage_buffer_set_index: i32,
    pub texture_set_index: i32,
    pub image_set_index: i32,
    pub extra_set_base_index: i32,
    pub maximum_extra_sets: i32,

    // Per-stage limits
    pub maximum_uniform_buffers_per_stage: u32,
    pub maximum_storage_buffers_per_stage: u32,
    pub maximum_textures_per_stage: u32,
    pub maximum_images_per_stage: u32,

    // Misc limits
    pub maximum_compute_shared_memory_size: i32,
    pub maximum_supported_anisotropy: f32,
    pub shader_subgroup_size: i32,
    pub storage_buffer_offset_alignment: i32,
    pub texture_buffer_offset_alignment: i32,
    pub gather_bias_precision: i32,
    pub maximum_gpu_memory: u64,
}

/// Target graphics API.
///
/// Placeholder -- the full definition lives in the shader crate.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum TargetApi {
    /// OpenGL backend.
    #[default]
    OpenGl,
    /// Vulkan backend.
    Vulkan,
}
