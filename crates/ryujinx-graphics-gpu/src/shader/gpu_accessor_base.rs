// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! GPU accessor base -- shared binding allocation and host query logic.
//!
//! Provides binding allocation for constant/storage buffers, textures, and
//! images, plus forwarding methods for host capability queries.
//! Concrete accessor types (per-stage, compute) embed this and delegate to it.

use std::cell::RefCell;

use ryujinx_graphics_gal::Format;
use ryujinx_graphics_gal::types::{Capabilities, TargetApi};
use ryujinx_graphics_shader::descriptors::SetBindingPair;
use ryujinx_graphics_shader::enums::TextureFormat;

use crate::constants::SHADER_STAGES;
use crate::image::format_table;
use crate::shader::ResourceCounts;

/// Shared binding-allocation state used by GPU shader accessors.
///
/// In C# this is an abstract base class (`GpuAccessorBase`). In Rust we use
/// composition: concrete accessor types embed this struct.
///
/// Shares [`ResourceCounts`] across all stages of a program via interior
/// synchronization (matching C# reference semantics where `ResourceCounts` is a
/// class shared by reference).
pub struct GpuAccessorBase {
    capabilities: Capabilities,
    resource_counts: ResourceCounts,
    stage_index: i32,

    static_textures_count: RefCell<i32>,
    static_images_count: RefCell<i32>,
}

impl GpuAccessorBase {
    /// Creates a new GPU accessor base.
    #[must_use]
    pub const fn new(
        capabilities: Capabilities,
        resource_counts: ResourceCounts,
        stage_index: i32,
    ) -> Self {
        Self {
            capabilities,
            resource_counts,
            stage_index,
            static_textures_count: RefCell::new(0),
            static_images_count: RefCell::new(0),
        }
    }

    /// Creates a new GPU accessor base with shared resource counts.
    ///
    /// Clones of [`ResourceCounts`] share the same underlying counters and
    /// reservation offsets across shader stages.
    #[must_use]
    pub const fn with_shared_counts(
        capabilities: Capabilities,
        resource_counts: ResourceCounts,
        stage_index: i32,
    ) -> Self {
        Self::new(capabilities, resource_counts, stage_index)
    }

    /// Initializes reserved binding counts for emulator-used resources.
    pub fn initialize_reserved_counts(&mut self, tf_enabled: bool, vertex_as_compute: bool) {
        self.resource_counts.initialize_reserved_counts(
            self.capabilities.supports_transform_feedback,
            tf_enabled,
            vertex_as_compute,
        );
    }

    /// Returns a handle to the shared resource counts.
    #[must_use]
    pub fn resource_counts(&self) -> ResourceCounts {
        self.resource_counts.clone()
    }

    /// Creates a constant buffer binding pair.
    #[must_use]
    pub fn create_constant_buffer_binding(&self, index: i32) -> SetBindingPair {
        if index == crate::constants::AMPERE_ROOT_TABLE_SLOT
            && self.capabilities.api == TargetApi::Vulkan
        {
            return SetBindingPair::new(
                self.capabilities.uniform_buffer_set_index,
                crate::constants::ampere_root_table_binding(
                    self.capabilities.maximum_uniform_buffers_per_stage,
                ),
            );
        }

        let mut rc = self.resource_counts.lock();
        let reserved = rc.reserved_constant_buffers;
        let binding = if self.capabilities.api == TargetApi::Vulkan {
            self.get_binding_from_index(index, self.capabilities.maximum_uniform_buffers_per_stage)
        } else {
            let b = rc.uniform_buffers_count;
            rc.uniform_buffers_count += 1;
            b
        };
        drop(rc);

        SetBindingPair::new(
            self.capabilities.uniform_buffer_set_index,
            binding + reserved,
        )
    }

    /// Creates a storage buffer binding pair.
    #[must_use]
    pub fn create_storage_buffer_binding(&self, index: i32) -> SetBindingPair {
        let mut rc = self.resource_counts.lock();
        let reserved = rc.reserved_storage_buffers;
        let binding = if self.capabilities.api == TargetApi::Vulkan {
            self.get_binding_from_index(index, self.capabilities.maximum_storage_buffers_per_stage)
        } else {
            let b = rc.storage_buffers_count;
            rc.storage_buffers_count += 1;
            b
        };
        drop(rc);

        SetBindingPair::new(
            self.capabilities.storage_buffer_set_index,
            binding + reserved,
        )
    }

    /// Creates a texture binding pair.
    #[must_use]
    #[allow(clippy::cast_possible_wrap)]
    pub fn create_texture_binding(&self, count: i32, is_buffer: bool) -> SetBindingPair {
        let mut rc = self.resource_counts.lock();
        let reserved = rc.reserved_textures;
        let binding = if self.capabilities.api == TargetApi::Vulkan {
            if count == 1 {
                let mut stc = self.static_textures_count.borrow_mut();
                let mut index = *stc;
                *stc += 1;

                if is_buffer {
                    index += self.capabilities.maximum_textures_per_stage as i32;
                }

                self.get_binding_from_index(index, self.capabilities.maximum_textures_per_stage * 2)
            } else {
                let base =
                    get_dynamic_base_index_dual(self.capabilities.maximum_textures_per_stage);
                let b = base as i32 + rc.textures_count;
                rc.textures_count += 1;
                b
            }
        } else {
            let b = rc.textures_count;
            rc.textures_count += count;
            b
        };
        drop(rc);

        SetBindingPair::new(self.capabilities.texture_set_index, binding + reserved)
    }

    /// Creates an image binding pair.
    #[must_use]
    #[allow(clippy::cast_possible_wrap)]
    pub fn create_image_binding(&self, count: i32, is_buffer: bool) -> SetBindingPair {
        let mut rc = self.resource_counts.lock();
        let reserved = rc.reserved_images;
        let binding = if self.capabilities.api == TargetApi::Vulkan {
            if count == 1 {
                let mut sic = self.static_images_count.borrow_mut();
                let mut index = *sic;
                *sic += 1;

                if is_buffer {
                    index += self.capabilities.maximum_images_per_stage as i32;
                }

                self.get_binding_from_index(index, self.capabilities.maximum_images_per_stage * 2)
            } else {
                let base = get_dynamic_base_index_dual(self.capabilities.maximum_images_per_stage);
                let b = base as i32 + rc.images_count;
                rc.images_count += 1;
                b
            }
        } else {
            let b = rc.images_count;
            rc.images_count += count;
            b
        };
        drop(rc);

        SetBindingPair::new(self.capabilities.image_set_index, binding + reserved)
    }

    /// Creates an extra descriptor set index, if available.
    ///
    /// Returns -1 if no more extra sets are available.
    #[must_use]
    pub fn create_extra_set(&self) -> i32 {
        let mut rc = self.resource_counts.lock();
        if rc.sets_count >= self.capabilities.maximum_extra_sets {
            return -1;
        }

        let result = self.capabilities.extra_set_base_index + rc.sets_count;
        rc.sets_count += 1;
        result
    }

    /// Remaps a shader stage index to prioritize frequently-used stages.
    ///
    /// Most common stages get lower binding numbers so systems with low
    /// binding limits can still run most games.
    #[must_use]
    pub const fn get_stage_index(stage_index: i32) -> i32 {
        match stage_index {
            4 => 1, // Fragment
            3 => 2, // Geometry
            1 => 3, // Tessellation control
            2 => 4, // Tessellation evaluation
            _ => 0, // Vertex / Compute
        }
    }

    // -- Host capability queries --

    /// Gather bias precision.
    #[must_use]
    pub const fn query_host_gather_bias_precision(&self) -> i32 {
        self.capabilities.gather_bias_precision
    }

    /// Whether the host reduces shader precision.
    #[must_use]
    pub const fn query_host_reduced_precision(&self) -> bool {
        self.capabilities.reduce_shader_precision
    }

    /// Whether the host has the front-facing bug.
    #[must_use]
    pub const fn query_host_has_front_facing_bug(&self) -> bool {
        self.capabilities.has_front_facing_bug
    }

    /// Whether the host has the vector indexing bug.
    #[must_use]
    pub const fn query_host_has_vector_indexing_bug(&self) -> bool {
        self.capabilities.has_vector_indexing_bug
    }

    /// Host storage buffer offset alignment.
    #[must_use]
    pub const fn query_host_storage_buffer_offset_alignment(&self) -> i32 {
        self.capabilities.storage_buffer_offset_alignment
    }

    /// Host subgroup size.
    #[must_use]
    pub const fn query_host_subgroup_size(&self) -> i32 {
        self.capabilities.shader_subgroup_size
    }

    /// Host maximum compute workgroup shared memory size in bytes.
    #[must_use]
    pub const fn query_host_maximum_compute_shared_memory_size(&self) -> i32 {
        self.capabilities.maximum_compute_shared_memory_size
    }

    /// Whether the host supports BGRA format.
    #[must_use]
    pub const fn query_host_supports_bgra_format(&self) -> bool {
        self.capabilities.supports_bgra_format
    }

    /// Whether the host supports fragment shader interlock.
    #[must_use]
    pub const fn query_host_supports_fragment_shader_interlock(&self) -> bool {
        self.capabilities.supports_fragment_shader_interlock
    }

    /// Whether the host supports Intel fragment shader ordering.
    #[must_use]
    pub const fn query_host_supports_fragment_shader_ordering_intel(&self) -> bool {
        self.capabilities.supports_fragment_shader_ordering_intel
    }

    /// Whether the host supports geometry shaders.
    #[must_use]
    pub const fn query_host_supports_geometry_shader(&self) -> bool {
        self.capabilities.supports_geometry_shader
    }

    /// Whether the host supports geometry shader passthrough.
    #[must_use]
    pub const fn query_host_supports_geometry_shader_passthrough(&self) -> bool {
        self.capabilities.supports_geometry_shader_passthrough
    }

    /// Whether the host supports formatted image loads.
    #[must_use]
    pub const fn query_host_supports_image_load_formatted(&self) -> bool {
        self.capabilities.supports_image_load_formatted
    }

    /// Whether the host supports layer output from vertex/tessellation shaders.
    #[must_use]
    pub const fn query_host_supports_layer_vertex_tessellation(&self) -> bool {
        self.capabilities.supports_layer_vertex_tessellation
    }

    /// Whether the host supports non-constant texture offsets.
    #[must_use]
    pub const fn query_host_supports_non_constant_texture_offset(&self) -> bool {
        self.capabilities.supports_non_constant_texture_offset
    }

    /// Whether the host supports scaled vertex formats.
    #[must_use]
    pub const fn query_host_supports_scaled_vertex_formats(&self) -> bool {
        self.capabilities.supports_scaled_vertex_formats
    }

    /// Whether the host supports separate samplers.
    #[must_use]
    pub const fn query_host_supports_separate_sampler(&self) -> bool {
        self.capabilities.supports_separate_sampler
    }

    /// Whether the host supports shader ballot.
    #[must_use]
    pub const fn query_host_supports_shader_ballot(&self) -> bool {
        self.capabilities.supports_shader_ballot
    }

    /// Whether the host supports shader barrier divergence.
    #[must_use]
    pub const fn query_host_supports_shader_barrier_divergence(&self) -> bool {
        self.capabilities.supports_shader_barrier_divergence
    }

    /// Whether the host supports native float16 in shaders.
    #[must_use]
    pub const fn query_host_supports_shader_float16(&self) -> bool {
        self.capabilities.supports_shader_float16
    }

    /// Whether the host supports demoting fragments to helper invocations.
    #[must_use]
    pub const fn query_host_supports_demote_to_helper_invocation(&self) -> bool {
        self.capabilities.supports_demote_to_helper_invocation
    }

    /// Whether the host supports subgroup quad operations in fragment shaders.
    #[must_use]
    pub const fn query_host_supports_subgroup_quad(&self) -> bool {
        self.capabilities.supports_subgroup_quad
    }

    /// Whether the host supports subgroup arithmetic operations in compute and fragment shaders.
    #[must_use]
    pub const fn query_host_supports_subgroup_arithmetic(&self) -> bool {
        self.capabilities.supports_subgroup_arithmetic
    }

    /// Whether the host supports Vulkan 1.2 `bufferDeviceAddress` (`PhysicalStorageBuffer`).
    #[must_use]
    pub const fn query_host_supports_buffer_device_address(&self) -> bool {
        self.capabilities.supports_buffer_device_address
    }

    /// Whether the host supports float64 in shaders.
    #[must_use]
    pub const fn query_host_supports_shader_float64(&self) -> bool {
        self.capabilities.supports_shader_float64
    }

    /// Whether the host supports non-uniform descriptor array indexing.
    #[must_use]
    pub const fn query_host_supports_shader_non_uniform_indexing(&self) -> bool {
        self.capabilities.supports_shader_non_uniform_indexing
    }

    /// Whether the host supports snorm buffer-texture formats.
    #[must_use]
    pub const fn query_host_supports_snorm_buffer_texture_format(&self) -> bool {
        self.capabilities.supports_snorm_buffer_texture_format
    }

    /// Whether the host supports texture gather offsets.
    #[must_use]
    pub const fn query_host_supports_texture_gather_offsets(&self) -> bool {
        self.capabilities.supports_texture_gather_offsets
    }

    /// Whether the host supports texture shadow LOD.
    #[must_use]
    pub const fn query_host_supports_texture_shadow_lod(&self) -> bool {
        self.capabilities.supports_texture_shadow_lod
    }

    /// Whether the host supports transform feedback.
    #[must_use]
    pub const fn query_host_supports_transform_feedback(&self) -> bool {
        self.capabilities.supports_transform_feedback
    }

    /// Whether the host supports viewport index from vertex/tessellation.
    #[must_use]
    pub const fn query_host_supports_viewport_index_vertex_tessellation(&self) -> bool {
        self.capabilities
            .supports_viewport_index_vertex_tessellation
    }

    /// Whether the host supports viewport mask.
    #[must_use]
    pub const fn query_host_supports_viewport_mask(&self) -> bool {
        self.capabilities.supports_viewport_mask
    }

    /// Whether the host supports depth clip control.
    #[must_use]
    pub const fn query_host_supports_depth_clip_control(&self) -> bool {
        self.capabilities.supports_depth_clip_control
    }

    /// Returns the host capabilities.
    #[must_use]
    pub const fn capabilities(&self) -> &Capabilities {
        &self.capabilities
    }

    // -- Private helpers --

    #[allow(clippy::cast_possible_wrap)]
    fn get_binding_from_index(&self, index: i32, max_per_stage: u32) -> i32 {
        if index as u32 >= max_per_stage {
            tracing::error!(
                "Resource index {} exceeds per stage limit of {}.",
                index,
                max_per_stage
            );
        }

        Self::get_stage_index(self.stage_index) * max_per_stage as i32 + index
    }

    /// Converts a GAL [`Format`] to the shader [`TextureFormat`].
    #[must_use]
    pub const fn convert_format_to_texture_format(format: Format) -> TextureFormat {
        match format {
            Format::R8Unorm => TextureFormat::R8Unorm,
            Format::R8Snorm => TextureFormat::R8Snorm,
            Format::R8Uint => TextureFormat::R8Uint,
            Format::R8Sint => TextureFormat::R8Sint,
            Format::R16Float => TextureFormat::R16Float,
            Format::R16Unorm => TextureFormat::R16Unorm,
            Format::R16Snorm => TextureFormat::R16Snorm,
            Format::R16Uint => TextureFormat::R16Uint,
            Format::R16Sint => TextureFormat::R16Sint,
            Format::R32Float => TextureFormat::R32Float,
            Format::R32Uint => TextureFormat::R32Uint,
            Format::R32Sint => TextureFormat::R32Sint,
            Format::R8G8Unorm => TextureFormat::R8G8Unorm,
            Format::R8G8Snorm => TextureFormat::R8G8Snorm,
            Format::R8G8Uint => TextureFormat::R8G8Uint,
            Format::R8G8Sint => TextureFormat::R8G8Sint,
            Format::R16G16Float => TextureFormat::R16G16Float,
            Format::R16G16Unorm => TextureFormat::R16G16Unorm,
            Format::R16G16Snorm => TextureFormat::R16G16Snorm,
            Format::R16G16Uint => TextureFormat::R16G16Uint,
            Format::R16G16Sint => TextureFormat::R16G16Sint,
            Format::R32G32Float => TextureFormat::R32G32Float,
            Format::R32G32Uint => TextureFormat::R32G32Uint,
            Format::R32G32Sint => TextureFormat::R32G32Sint,
            Format::R8G8B8A8Unorm
            | Format::R8G8B8A8Srgb
            | Format::B8G8R8A8Unorm
            | Format::B8G8R8A8Srgb => TextureFormat::R8G8B8A8Unorm,
            Format::R8G8B8A8Snorm => TextureFormat::R8G8B8A8Snorm,
            Format::R8G8B8A8Uint => TextureFormat::R8G8B8A8Uint,
            Format::R8G8B8A8Sint => TextureFormat::R8G8B8A8Sint,
            Format::R16G16B16A16Float => TextureFormat::R16G16B16A16Float,
            Format::R16G16B16A16Unorm => TextureFormat::R16G16B16A16Unorm,
            Format::R16G16B16A16Snorm => TextureFormat::R16G16B16A16Snorm,
            Format::R16G16B16A16Uint => TextureFormat::R16G16B16A16Uint,
            Format::R16G16B16A16Sint => TextureFormat::R16G16B16A16Sint,
            Format::R32G32B32A32Float => TextureFormat::R32G32B32A32Float,
            Format::R32G32B32A32Uint => TextureFormat::R32G32B32A32Uint,
            Format::R32G32B32A32Sint => TextureFormat::R32G32B32A32Sint,
            Format::R10G10B10A2Unorm => TextureFormat::R10G10B10A2Unorm,
            Format::R10G10B10A2Uint => TextureFormat::R10G10B10A2Uint,
            Format::R11G11B10Float => TextureFormat::R11G11B10Float,
            _ => TextureFormat::Unknown,
        }
    }

    /// Converts a packed Maxwell texture format to the shader texture format.
    #[must_use]
    pub fn convert_to_texture_format(format: u32, format_srgb: bool) -> TextureFormat {
        let Some(format_info) = format_table::try_get_texture_format(format, format_srgb) else {
            return TextureFormat::Unknown;
        };

        Self::convert_format_to_texture_format(format_info.format)
    }
}

/// Computes the dynamic binding base index for dual-layout resources.
const fn get_dynamic_base_index_dual(max_per_stage: u32) -> u32 {
    get_dynamic_base_index(max_per_stage) * 2
}

/// Computes the dynamic binding base index.
#[allow(clippy::cast_possible_truncation)]
const fn get_dynamic_base_index(max_per_stage: u32) -> u32 {
    max_per_stage * SHADER_STAGES as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn default_caps() -> Capabilities {
        Capabilities {
            api: TargetApi::Vulkan,
            maximum_uniform_buffers_per_stage: 18,
            maximum_storage_buffers_per_stage: 16,
            maximum_textures_per_stage: 32,
            maximum_images_per_stage: 8,
            uniform_buffer_set_index: 0,
            storage_buffer_set_index: 1,
            texture_set_index: 2,
            image_set_index: 3,
            extra_set_base_index: 4,
            maximum_extra_sets: 4,
            ..Capabilities::default()
        }
    }

    #[test]
    fn stage_index_remapping() {
        assert_eq!(GpuAccessorBase::get_stage_index(0), 0); // Vertex/Compute
        assert_eq!(GpuAccessorBase::get_stage_index(4), 1); // Fragment
        assert_eq!(GpuAccessorBase::get_stage_index(3), 2); // Geometry
        assert_eq!(GpuAccessorBase::get_stage_index(1), 3); // TessCtrl
        assert_eq!(GpuAccessorBase::get_stage_index(2), 4); // TessEval
    }

    #[test]
    fn create_constant_buffer_vulkan() {
        let caps = default_caps();
        let rc = ResourceCounts::default();
        let base = GpuAccessorBase::new(caps, rc, 0); // stage 0 = vertex

        let pair = base.create_constant_buffer_binding(0);
        assert_eq!(pair.set_index, 0); // uniform_buffer_set_index
        assert_eq!(pair.binding, 0); // stage 0 remapped to 0, index 0, no reserved
    }

    #[test]
    fn create_constant_buffer_opengl() {
        let mut caps = default_caps();
        caps.api = TargetApi::OpenGl;
        let rc = ResourceCounts::default();
        let base = GpuAccessorBase::new(caps, rc, 0);

        let pair1 = base.create_constant_buffer_binding(0);
        assert_eq!(pair1.binding, 0);

        let pair2 = base.create_constant_buffer_binding(1);
        assert_eq!(pair2.binding, 1);
        assert_eq!(base.resource_counts().lock().uniform_buffers_count, 2);
    }

    #[test]
    fn create_texture_binding_static_vulkan() {
        let caps = default_caps();
        let rc = ResourceCounts::default();
        let base = GpuAccessorBase::new(caps, rc, 0);

        let pair = base.create_texture_binding(1, false);
        assert_eq!(pair.set_index, 2); // texture_set_index
        // stage 0 * 64 + 0 = 0 (max_per_stage * 2 = 64)
        assert_eq!(pair.binding, 0);
    }

    #[test]
    fn create_texture_binding_buffer_vulkan() {
        let caps = default_caps();
        let rc = ResourceCounts::default();
        let base = GpuAccessorBase::new(caps, rc, 0);

        let pair = base.create_texture_binding(1, true);
        // buffer textures get index + max_per_stage = 0 + 32 = 32
        // stage 0 * 64 + 32 = 32
        assert_eq!(pair.binding, 32);
    }

    #[test]
    fn create_extra_set() {
        let caps = default_caps();
        let rc = ResourceCounts::default();
        let base = GpuAccessorBase::new(caps, rc, 0);

        assert_eq!(base.create_extra_set(), 4); // extra_set_base_index
        assert_eq!(base.create_extra_set(), 5);
        assert_eq!(base.create_extra_set(), 6);
        assert_eq!(base.create_extra_set(), 7);
        assert_eq!(base.create_extra_set(), -1); // max 4 exceeded
    }

    #[test]
    fn reserved_counts_offset_bindings() {
        let mut caps = default_caps();
        caps.supports_transform_feedback = false;
        let rc = ResourceCounts::default();
        let mut base = GpuAccessorBase::new(caps, rc, 0);
        base.initialize_reserved_counts(true, false); // TFE on

        let pair = base.create_storage_buffer_binding(0);
        // Binding should be offset by reserved_storage_buffers
        assert!(pair.binding > 0, "should be offset by TFE reservations");
    }

    #[test]
    fn convert_to_texture_format_r32_float() {
        // format value for R32F is looked up via format_table
        assert_eq!(
            GpuAccessorBase::convert_to_texture_format(0x0007_ff8f, false),
            TextureFormat::R32Float,
        );
        // We test the fallback path
        assert_eq!(
            GpuAccessorBase::convert_to_texture_format(0xFFFF_FFFF, false),
            TextureFormat::Unknown,
        );
    }

    #[test]
    fn convert_format_maps_bgra8_to_rgba8_unorm() {
        assert_eq!(
            GpuAccessorBase::convert_format_to_texture_format(Format::B8G8R8A8Unorm),
            TextureFormat::R8G8B8A8Unorm,
        );
        assert_eq!(
            GpuAccessorBase::convert_format_to_texture_format(Format::B8G8R8A8Srgb),
            TextureFormat::R8G8B8A8Unorm,
        );
        assert_eq!(
            GpuAccessorBase::convert_format_to_texture_format(Format::R8G8B8A8Unorm),
            TextureFormat::R8G8B8A8Unorm,
        );
        assert_eq!(
            GpuAccessorBase::convert_format_to_texture_format(Format::R8G8B8A8Srgb),
            TextureFormat::R8G8B8A8Unorm,
        );
    }

    #[test]
    fn host_capability_queries() {
        let mut caps = default_caps();
        caps.supports_transform_feedback = true;
        caps.gather_bias_precision = 8;
        let rc = ResourceCounts::default();
        let base = GpuAccessorBase::new(caps, rc, 0);

        assert!(base.query_host_supports_transform_feedback());
        assert_eq!(base.query_host_gather_bias_precision(), 8);
    }
}
