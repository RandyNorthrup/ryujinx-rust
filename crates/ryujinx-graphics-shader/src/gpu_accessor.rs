// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! GPU state access trait for the shader translator.
//!
//! Provides host capability queries and resource binding allocation used by
//! the translation pipeline. Most methods have sensible defaults; only the
//! resource-creation and code-access methods are required.

use crate::descriptors::SetBindingPair;
use crate::enums::{SamplerType, TextureFormat};
use crate::program::GpuGraphicsState;

/// Trait for accessing GPU state during shader translation.
///
/// The C# codebase defines this as `IGpuAccessor : ILogger`.
pub trait GpuAccessor {
    /// Logs a diagnostic message.
    fn log(&self, _message: &str) {}

    /// Reads a 32-bit value from constant buffer 1.
    fn constant_buffer_1_read(&self, _offset: i32) -> u32 {
        0
    }

    /// Returns the byte size of constant buffer 1 (used for Ampere BRX jump table bounds).
    fn query_constant_buffer_1_size(&self) -> i32 {
        0x10000
    }

    /// Returns the Ampere NVN2 compute `c[0]` layout if available (`[ubos, ssbos, textures, size, push0, ...]`).
    fn query_ampere_compute_c0_layout(&self) -> Option<&[i32]> {
        None
    }

    /// Returns Ampere task/mesh stage memory offsets `[workgroup_id_off, in_off, attr_off, prim_off]` if in a task/mesh shader.
    fn query_ampere_stage_memory(&self) -> Option<&[i32]> {
        None
    }

    /// Returns shader code starting at `address` with at least `minimum_size` bytes.
    fn get_code(&self, address: u64, minimum_size: i32) -> &[u64];

    // -- Resource creation (required) --

    /// Allocates a constant buffer binding.
    fn create_constant_buffer_binding(&self, index: i32) -> SetBindingPair;

    /// Allocates an image binding.
    fn create_image_binding(&self, count: i32, is_buffer: bool) -> SetBindingPair;

    /// Allocates a storage buffer binding.
    fn create_storage_buffer_binding(&self, index: i32) -> SetBindingPair;

    /// Allocates a texture binding.
    fn create_texture_binding(&self, count: i32, is_buffer: bool) -> SetBindingPair;

    /// Returns an extra descriptor set index, or -1 if unavailable.
    fn create_extra_set(&self) -> i32 {
        -1
    }

    // -- Compute queries --

    /// Compute local size X.
    fn query_compute_local_size_x(&self) -> i32 {
        1
    }
    /// Compute local size Y.
    fn query_compute_local_size_y(&self) -> i32 {
        1
    }
    /// Compute local size Z.
    fn query_compute_local_size_z(&self) -> i32 {
        1
    }
    /// Compute local memory size in bytes.
    fn query_compute_local_memory_size(&self) -> i32 {
        0x1000
    }
    /// Compute shared memory size in bytes.
    fn query_compute_shared_memory_size(&self) -> i32 {
        0xc000
    }

    // -- Buffer/state queries --

    /// Constant buffer usage bitmask.
    fn query_constant_buffer_use(&self) -> u32 {
        0
    }

    /// Current GPU graphics state.
    fn query_graphics_state(&self) -> GpuGraphicsState {
        GpuGraphicsState::default()
    }

    /// Whether base vertex/instance are in CB0.
    fn query_has_constant_buffer_draw_parameters(&self) -> bool {
        false
    }

    /// Whether any storage buffer address is unaligned.
    fn query_has_unaligned_storage_buffer(&self) -> bool {
        false
    }

    // -- Host capability queries --

    /// Gather bias precision bits (0 = no bias).
    fn query_host_gather_bias_precision(&self) -> i32 {
        0
    }
    /// Reduce precision for performance.
    fn query_host_reduced_precision(&self) -> bool {
        false
    }
    /// Front-facing built-in bug present.
    fn query_host_has_front_facing_bug(&self) -> bool {
        false
    }
    /// Vector indexing bug present.
    fn query_host_has_vector_indexing_bug(&self) -> bool {
        false
    }
    /// Storage buffer offset alignment.
    fn query_host_storage_buffer_offset_alignment(&self) -> i32 {
        16
    }
    /// Shader subgroup size.
    fn query_host_subgroup_size(&self) -> i32 {
        32
    }
    /// Host maximum compute workgroup shared memory size in bytes.
    fn query_host_maximum_compute_shared_memory_size(&self) -> i32 {
        i32::MAX
    }
    /// BGRA format support.
    fn query_host_supports_bgra_format(&self) -> bool {
        true
    }
    /// Fragment shader interlock support.
    fn query_host_supports_fragment_shader_interlock(&self) -> bool {
        true
    }
    /// Intel fragment shader ordering support.
    fn query_host_supports_fragment_shader_ordering_intel(&self) -> bool {
        false
    }
    /// Geometry shader support.
    fn query_host_supports_geometry_shader(&self) -> bool {
        true
    }
    /// Geometry shader passthrough support.
    fn query_host_supports_geometry_shader_passthrough(&self) -> bool {
        true
    }
    /// Formatted image load support (`shaderStorageImageReadWithoutFormat`).
    fn query_host_supports_image_load_formatted(&self) -> bool {
        true
    }
    /// Formatless storage image store support (`shaderStorageImageWriteWithoutFormat`).
    fn query_host_supports_image_store_without_format(&self) -> bool {
        true
    }
    /// Layer output from vertex/tessellation support.
    fn query_host_supports_layer_vertex_tessellation(&self) -> bool {
        true
    }
    /// Non-constant texture offset support.
    fn query_host_supports_non_constant_texture_offset(&self) -> bool {
        true
    }
    /// Scaled vertex format support.
    fn query_host_supports_scaled_vertex_formats(&self) -> bool {
        true
    }
    /// Separate sampler support.
    fn query_host_supports_separate_sampler(&self) -> bool {
        true
    }
    /// Shader ballot support.
    fn query_host_supports_shader_ballot(&self) -> bool {
        true
    }
    /// Barrier on divergent control flow support.
    fn query_host_supports_shader_barrier_divergence(&self) -> bool {
        true
    }
    /// Native Float16 (`shaderFloat16`) support.
    fn query_host_supports_shader_float16(&self) -> bool {
        false
    }
    /// `shaderDemoteToHelperInvocation` support.
    fn query_host_supports_demote_to_helper_invocation(&self) -> bool {
        false
    }
    /// Subgroup quad operations (`GroupNonUniformQuad`) in fragment shaders support.
    fn query_host_supports_subgroup_quad(&self) -> bool {
        false
    }
    /// Subgroup arithmetic (`GroupNonUniformArithmetic`) support, in all stages that have
    /// subgroup operations.
    fn query_host_supports_subgroup_arithmetic(&self) -> bool {
        false
    }
    /// Vulkan 1.2 `bufferDeviceAddress` (`PhysicalStorageBuffer64`) support.
    fn query_host_supports_buffer_device_address(&self) -> bool {
        false
    }
    /// Float64 (double) support.
    fn query_host_supports_shader_float64(&self) -> bool {
        true
    }
    /// Non-uniform descriptor array indexing (`SPV_EXT_descriptor_indexing`) support.
    fn query_host_supports_shader_non_uniform_indexing(&self) -> bool {
        false
    }
    /// Signed normalized buffer texture format support.
    fn query_host_supports_snorm_buffer_texture_format(&self) -> bool {
        true
    }
    /// Texture gather offsets support.
    fn query_host_supports_texture_gather_offsets(&self) -> bool {
        true
    }
    /// Texture shadow LOD support.
    fn query_host_supports_texture_shadow_lod(&self) -> bool {
        true
    }
    /// Transform feedback support.
    fn query_host_supports_transform_feedback(&self) -> bool {
        true
    }
    /// Viewport index from vertex/tessellation support.
    fn query_host_supports_viewport_index_vertex_tessellation(&self) -> bool {
        true
    }
    /// Viewport mask support.
    fn query_host_supports_viewport_mask(&self) -> bool {
        true
    }
    /// Depth clip control support.
    fn query_host_supports_depth_clip_control(&self) -> bool {
        true
    }

    // -- Texture queries --

    /// Maximum sampler count from pool.
    fn query_sampler_array_length_from_pool(&self) -> i32;

    /// Sampler type for a given handle.
    fn query_sampler_type(&self, _handle: i32, _cbuf_slot: i32) -> SamplerType {
        SamplerType::TEXTURE_2D
    }

    /// Texture array length from a buffer slot.
    fn query_texture_array_length_from_buffer(&self, slot: i32) -> i32;

    /// Maximum texture count from pool.
    fn query_texture_array_length_from_pool(&self) -> i32;

    /// Whether texture coordinates are normalized.
    fn query_texture_coord_normalized(&self, _handle: i32, _cbuf_slot: i32) -> bool {
        true
    }

    /// Texture format for image load/store.
    fn query_texture_format(&self, _handle: i32, _cbuf_slot: i32) -> TextureFormat {
        TextureFormat::R8G8B8A8Unorm
    }

    // -- Transform feedback queries --

    /// Whether transform feedback is enabled.
    fn query_transform_feedback_enabled(&self) -> bool {
        false
    }

    /// Varying locations for a transform feedback buffer.
    fn query_transform_feedback_varying_locations(&self, _buffer_index: i32) -> &[u8] {
        &[]
    }

    /// Stride of a transform feedback buffer.
    fn query_transform_feedback_stride(&self, _buffer_index: i32) -> i32 {
        0
    }

    /// Registers a texture handle used by the shader.
    fn register_texture(&self, _handle: i32, _cbuf_slot: i32) {}
}

/// Stub GPU accessor for testing.
///
/// Returns defaults for everything; resource bindings use incrementing indices.
pub struct NullGpuAccessor;

impl GpuAccessor for NullGpuAccessor {
    fn get_code(&self, _address: u64, _minimum_size: i32) -> &[u64] {
        &[]
    }

    fn create_constant_buffer_binding(&self, index: i32) -> SetBindingPair {
        SetBindingPair::new(0, index)
    }

    fn create_image_binding(&self, _count: i32, _is_buffer: bool) -> SetBindingPair {
        SetBindingPair::new(0, 0)
    }

    fn create_storage_buffer_binding(&self, index: i32) -> SetBindingPair {
        SetBindingPair::new(0, index)
    }

    fn create_texture_binding(&self, _count: i32, _is_buffer: bool) -> SetBindingPair {
        SetBindingPair::new(0, 0)
    }

    fn query_sampler_array_length_from_pool(&self) -> i32 {
        0
    }

    fn query_texture_array_length_from_buffer(&self, _slot: i32) -> i32 {
        0
    }

    fn query_texture_array_length_from_pool(&self) -> i32 {
        0
    }
}
