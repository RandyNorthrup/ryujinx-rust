// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Host GPU capability flags used during shader code generation.

/// Cached host GPU capability flags.
///
/// These are queried once from the [`GpuAccessor`](crate::gpu_accessor::GpuAccessor)
/// and passed into codegen so that per-instruction queries are cheap.
#[derive(Debug, Clone, Default)]
#[allow(clippy::struct_excessive_bools)]
pub struct HostCapabilities {
    /// Use reduced (mediump) precision where possible.
    pub reduced_precision: bool,
    /// `GL_ARB_fragment_shader_interlock` / `VK_EXT_fragment_shader_interlock`.
    pub supports_fragment_shader_interlock: bool,
    /// `GL_INTEL_fragment_shader_ordering`.
    pub supports_fragment_shader_ordering_intel: bool,
    /// `VK_NV_geometry_shader_passthrough` / `GL_NV_geometry_shader_passthrough`.
    pub supports_geometry_shader_passthrough: bool,
    /// `GL_ARB_shader_ballot` / VK subgroup ballot.
    pub supports_shader_ballot: bool,
    /// Whether barriers in divergent control flow are allowed.
    pub supports_shader_barrier_divergence: bool,
    /// `VK_KHR_shader_float16_int8` / Vulkan 1.2 `shaderFloat16`.
    pub supports_shader_float16: bool,
    /// `VK_EXT_shader_demote_to_helper_invocation` / Vulkan 1.3
    /// `shaderDemoteToHelperInvocation`.
    pub supports_demote_to_helper_invocation: bool,
    /// Subgroup quad operations (`GroupNonUniformQuad`) in fragment shaders.
    pub supports_subgroup_quad: bool,
    /// Vulkan 1.2 `bufferDeviceAddress` (`PhysicalStorageBuffer64`).
    pub supports_buffer_device_address: bool,
    /// `GL_ARB_gpu_shader_fp64` / VK `shaderFloat64`.
    pub supports_shader_float64: bool,
    /// `SPV_EXT_descriptor_indexing` sampled/storage image array non-uniform indexing.
    pub supports_shader_non_uniform_indexing: bool,
    /// `GL_EXT_texture_shadow_lod`.
    pub supports_texture_shadow_lod: bool,
    /// `VK_NV_viewport_array2` layer/viewport mask output.
    pub supports_viewport_mask: bool,
    /// Host GPU subgroup size (e.g. `32` on Intel/NVIDIA, `64` on AMD Wave64).
    pub subgroup_size: i32,
    /// Host GPU maximum compute workgroup shared memory size in bytes (e.g. `32768` on Intel Iris Xe).
    pub maximum_compute_shared_memory_size: i32,
}

impl HostCapabilities {
    /// Creates capabilities with all flags set to `false`.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}
