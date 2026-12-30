// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Shader info structure builder.
//!
//! Collects resource descriptors and usages from shader stages and produces
//! a [`ShaderInfo`] that describes the full resource layout of a program.

use ryujinx_graphics_gal::{
    ProgramPipelineState, ResourceDescriptor, ResourceDescriptorCollection, ResourceLayout,
    ResourceStages, ResourceType, ResourceUsage, ResourceUsageCollection, ShaderInfo,
};

use ryujinx_graphics_shader::{
    descriptors::{BufferDescriptor, TextureDescriptor},
    enums::{BufferUsageFlags, SamplerType, ShaderStage, TextureUsageFlags},
    program::ShaderProgramInfo,
    resource_reservation_counts::ResourceReservationCounts,
};

use ryujinx_graphics_gal::types::Capabilities;

use super::cached_shader_stage::CachedShaderStage;
use super::gpu_accessor_base::GpuAccessorBase;

/// Shader info structure builder.
///
/// Collects resource descriptors and usages from one or more shader stages,
/// then produces a [`ShaderInfo`] via [`build`](Self::build).
pub struct ShaderInfoBuilder {
    capabilities: Capabilities,
    fragment_output_map: i32,
    uses_hmma: bool,
    reserved_constant_buffers: i32,
    reserved_storage_buffers: i32,
    reserved_textures: i32,
    reserved_images: i32,
    resource_descriptors: Vec<Vec<ResourceDescriptor>>,
    resource_usages: Vec<Vec<ResourceUsage>>,
}

impl ShaderInfoBuilder {
    // -- stage flag helpers --------------------------------------------------

    /// Support buffer stages (all graphics + compute stages so BDA page-table lookups work everywhere).
    fn support_buffer_stages() -> ResourceStages {
        ResourceStages::COMPUTE
            | ResourceStages::VERTEX
            | ResourceStages::TESSELLATION_CONTROL
            | ResourceStages::TESSELLATION_EVALUATION
            | ResourceStages::GEOMETRY
            | ResourceStages::FRAGMENT
    }

    /// VTG stages (Vertex, `TessCtrl`, `TessEval`, Geometry).
    fn vtg_stages() -> ResourceStages {
        ResourceStages::VERTEX
            | ResourceStages::TESSELLATION_CONTROL
            | ResourceStages::TESSELLATION_EVALUATION
            | ResourceStages::GEOMETRY
    }

    // -- constructor ---------------------------------------------------------

    /// Creates a new shader info builder.
    ///
    /// * `capabilities` - GPU capabilities.
    /// * `tf_enabled` - Whether transform feedback is enabled for this program.
    /// * `vertex_as_compute` - Whether the vertex shader will be emulated on compute.
    #[must_use]
    pub fn new(capabilities: Capabilities, tf_enabled: bool, vertex_as_compute: bool) -> Self {
        let uniform_set = capabilities.uniform_buffer_set_index as usize;
        let storage_set = capabilities.storage_buffer_set_index as usize;
        let texture_set = capabilities.texture_set_index as usize;
        let image_set = capabilities.image_set_index as usize;

        let total_sets = uniform_set.max(storage_set).max(texture_set).max(image_set) + 1;

        let mut descriptors: Vec<Vec<ResourceDescriptor>> =
            (0..total_sets).map(|_| Vec::new()).collect();
        let mut usages: Vec<Vec<ResourceUsage>> = (0..total_sets).map(|_| Vec::new()).collect();

        // Support buffer (CB slot 0) for Compute + Vertex + Fragment.
        let support_stages = Self::support_buffer_stages();
        Self::push_descriptors(
            &mut descriptors,
            support_stages,
            ResourceType::UniformBuffer,
            uniform_set,
            0,
            1,
        );
        Self::push_usages(
            &mut usages,
            support_stages,
            ResourceType::UniformBuffer,
            uniform_set,
            0,
            1,
            false,
        );

        let rrc = ResourceReservationCounts::new(
            !capabilities.supports_transform_feedback && tf_enabled,
            vertex_as_compute,
        );

        let stages = if vertex_as_compute {
            ResourceStages::COMPUTE | ResourceStages::VERTEX
        } else {
            Self::vtg_stages()
        };

        // Reserved resources for TFE / vertex-as-compute.
        Self::populate(
            &mut descriptors,
            &mut usages,
            stages,
            ResourceType::UniformBuffer,
            uniform_set,
            1,
            rrc.reserved_constant_buffers - 1,
            false,
        );
        Self::populate(
            &mut descriptors,
            &mut usages,
            stages,
            ResourceType::StorageBuffer,
            storage_set,
            0,
            rrc.reserved_storage_buffers,
            true,
        );
        Self::populate(
            &mut descriptors,
            &mut usages,
            stages,
            ResourceType::BufferTexture,
            texture_set,
            0,
            rrc.reserved_textures,
            false,
        );
        Self::populate(
            &mut descriptors,
            &mut usages,
            stages,
            ResourceType::BufferImage,
            image_set,
            0,
            rrc.reserved_images,
            true,
        );

        Self {
            capabilities,
            fragment_output_map: -1,
            uses_hmma: false,
            reserved_constant_buffers: rrc.reserved_constant_buffers,
            reserved_storage_buffers: rrc.reserved_storage_buffers,
            reserved_textures: rrc.reserved_textures,
            reserved_images: rrc.reserved_images,
            resource_descriptors: descriptors,
            resource_usages: usages,
        }
    }

    // -- add stage info ------------------------------------------------------

    /// Adds information from a shader stage.
    pub fn add_stage_info(&mut self, info: &ShaderProgramInfo, vertex_as_compute: bool) {
        if info.stage == ShaderStage::Fragment {
            self.fragment_output_map = info.fragment_output_map;
        }
        self.uses_hmma |= info.uses_hmma;

        let stage_index = GpuAccessorBase::get_stage_index(match info.stage {
            ShaderStage::TessellationControl => 1,
            ShaderStage::TessellationEvaluation => 2,
            ShaderStage::Geometry => 3,
            ShaderStage::Fragment => 4,
            _ => 0,
        });

        let stages = if vertex_as_compute {
            ResourceStages::COMPUTE
        } else {
            match info.stage {
                ShaderStage::Compute => ResourceStages::COMPUTE,
                ShaderStage::Vertex => ResourceStages::VERTEX,
                ShaderStage::TessellationControl => ResourceStages::TESSELLATION_CONTROL,
                ShaderStage::TessellationEvaluation => ResourceStages::TESSELLATION_EVALUATION,
                ShaderStage::Geometry => ResourceStages::GEOMETRY,
                ShaderStage::Fragment => ResourceStages::FRAGMENT,
            }
        };

        let uniforms_per_stage = self.capabilities.maximum_uniform_buffers_per_stage as i32;
        let storages_per_stage = self.capabilities.maximum_storage_buffers_per_stage as i32;
        let textures_per_stage = self.capabilities.maximum_textures_per_stage as i32;
        let images_per_stage = self.capabilities.maximum_images_per_stage as i32;

        let uniform_binding = self.reserved_constant_buffers + stage_index * uniforms_per_stage;
        let storage_binding = self.reserved_storage_buffers + stage_index * storages_per_stage;
        let texture_binding = self.reserved_textures + stage_index * textures_per_stage * 2;
        let image_binding = self.reserved_images + stage_index * images_per_stage * 2;

        let uniform_set = self.capabilities.uniform_buffer_set_index as usize;
        let storage_set = self.capabilities.storage_buffer_set_index as usize;
        let texture_set = self.capabilities.texture_set_index as usize;
        let image_set = self.capabilities.image_set_index as usize;

        self.add_descriptor(
            stages,
            ResourceType::UniformBuffer,
            uniform_set,
            uniform_binding,
            uniforms_per_stage,
        );
        if info
            .c_buffers
            .iter()
            .any(|b| i32::from(b.slot) == crate::constants::AMPERE_ROOT_TABLE_SLOT)
        {
            let root_binding = crate::constants::ampere_root_table_binding(
                self.capabilities.maximum_uniform_buffers_per_stage,
            );
            Self::ensure_sets(&mut self.resource_descriptors, uniform_set);
            if let Some(existing) = self.resource_descriptors[uniform_set]
                .iter_mut()
                .find(|d| d.binding == root_binding)
            {
                existing.stages |= stages;
            } else {
                self.resource_descriptors[uniform_set].push(ResourceDescriptor {
                    binding: root_binding,
                    count: 1,
                    resource_type: ResourceType::UniformBuffer,
                    stages,
                });
            }
        }
        self.add_descriptor(
            stages,
            ResourceType::StorageBuffer,
            storage_set,
            storage_binding,
            storages_per_stage,
        );
        self.add_dual_descriptor(
            stages,
            ResourceType::TextureAndSampler,
            ResourceType::BufferTexture,
            texture_set,
            texture_binding,
            textures_per_stage,
        );
        self.add_dual_descriptor(
            stages,
            ResourceType::Image,
            ResourceType::BufferImage,
            image_set,
            image_binding,
            images_per_stage,
        );

        self.add_array_descriptors(&info.textures, stages, false);
        self.add_array_descriptors(&info.images, stages, true);

        self.add_buffer_usage(&info.c_buffers, stages, false);
        self.add_buffer_usage(&info.s_buffers, stages, true);
        self.add_texture_usage(&info.textures, stages, false);
        self.add_texture_usage(&info.images, stages, true);
    }

    // -- descriptor helpers --------------------------------------------------

    /// Adds resource descriptors (instance method).
    fn add_descriptor(
        &mut self,
        stages: ResourceStages,
        resource_type: ResourceType,
        set_index: usize,
        binding: i32,
        count: i32,
    ) {
        Self::push_descriptors(
            &mut self.resource_descriptors,
            stages,
            resource_type,
            set_index,
            binding,
            count,
        );
    }

    /// Adds two interleaved groups of resource descriptors.
    fn add_dual_descriptor(
        &mut self,
        stages: ResourceStages,
        type1: ResourceType,
        type2: ResourceType,
        set_index: usize,
        binding: i32,
        count: i32,
    ) {
        self.add_descriptor(stages, type1, set_index, binding, count);
        self.add_descriptor(stages, type2, set_index, binding + count, count);
    }

    /// Adds array descriptors for textures with `array_length > 1`.
    fn add_array_descriptors(
        &mut self,
        textures: &[TextureDescriptor],
        stages: ResourceStages,
        is_image: bool,
    ) {
        for texture in textures {
            if texture.array_length > 1 {
                let resource_type = Self::get_texture_resource_type(texture, is_image);
                let set_index = texture.set as usize;
                Self::ensure_sets(&mut self.resource_descriptors, set_index);
                self.resource_descriptors[set_index].push(ResourceDescriptor {
                    binding: texture.binding,
                    count: texture.array_length,
                    resource_type,
                    stages,
                });
            }
        }
    }

    /// Push descriptors into the vec, auto-resizing sets if needed.
    fn push_descriptors(
        descriptors: &mut Vec<Vec<ResourceDescriptor>>,
        stages: ResourceStages,
        resource_type: ResourceType,
        set_index: usize,
        binding: i32,
        count: i32,
    ) {
        Self::ensure_sets(descriptors, set_index);
        for i in 0..count {
            descriptors[set_index].push(ResourceDescriptor {
                binding: binding + i,
                count: 1,
                resource_type,
                stages,
            });
        }
    }

    // -- usage helpers -------------------------------------------------------

    /// Push usages into the vec, auto-resizing sets if needed.
    fn push_usages(
        usages: &mut Vec<Vec<ResourceUsage>>,
        stages: ResourceStages,
        resource_type: ResourceType,
        set_index: usize,
        binding: i32,
        count: i32,
        write: bool,
    ) {
        Self::ensure_sets(usages, set_index);
        for i in 0..count {
            usages[set_index].push(ResourceUsage {
                binding: binding + i,
                array_length: 1,
                resource_type,
                stages,
                write,
            });
        }
    }

    /// Adds buffer usage information.
    fn add_buffer_usage(
        &mut self,
        buffers: &[BufferDescriptor],
        stages: ResourceStages,
        is_storage: bool,
    ) {
        for buffer in buffers {
            let set_index = buffer.set as usize;
            Self::ensure_sets(&mut self.resource_usages, set_index);
            self.resource_usages[set_index].push(ResourceUsage {
                binding: buffer.binding,
                array_length: 1,
                resource_type: if is_storage {
                    ResourceType::StorageBuffer
                } else {
                    ResourceType::UniformBuffer
                },
                stages,
                write: buffer.flags.contains(BufferUsageFlags::WRITE),
            });
        }
    }

    /// Adds texture usage information.
    fn add_texture_usage(
        &mut self,
        textures: &[TextureDescriptor],
        stages: ResourceStages,
        is_image: bool,
    ) {
        for texture in textures {
            let resource_type = Self::get_texture_resource_type(texture, is_image);
            let set_index = texture.set as usize;
            Self::ensure_sets(&mut self.resource_usages, set_index);
            self.resource_usages[set_index].push(ResourceUsage {
                binding: texture.binding,
                array_length: texture.array_length,
                resource_type,
                stages,
                write: texture.flags.contains(TextureUsageFlags::IMAGE_STORE),
            });
        }
    }

    // -- shared helpers ------------------------------------------------------

    /// Populates both descriptors and usages for reserved resources.
    fn populate(
        descriptors: &mut Vec<Vec<ResourceDescriptor>>,
        usages: &mut Vec<Vec<ResourceUsage>>,
        stages: ResourceStages,
        resource_type: ResourceType,
        set_index: usize,
        start: i32,
        count: i32,
        write: bool,
    ) {
        Self::push_descriptors(descriptors, stages, resource_type, set_index, start, count);
        Self::push_usages(
            usages,
            stages,
            resource_type,
            set_index,
            start,
            count,
            write,
        );
    }

    /// Ensures vec has entries up to (and including) `set_index`.
    fn ensure_sets<T>(sets: &mut Vec<Vec<T>>, set_index: usize) {
        while sets.len() <= set_index {
            sets.push(Vec::new());
        }
    }

    /// Gets a resource type from a texture descriptor.
    fn get_texture_resource_type(texture: &TextureDescriptor, is_image: bool) -> ResourceType {
        let is_buffer = texture.sampler_type.base_type() == SamplerType::TEXTURE_BUFFER.bits();

        if is_buffer {
            if is_image {
                ResourceType::BufferImage
            } else {
                ResourceType::BufferTexture
            }
        } else if is_image {
            ResourceType::Image
        } else if texture.sampler_type == SamplerType::NONE {
            ResourceType::Sampler
        } else if texture.separate {
            ResourceType::Texture
        } else {
            ResourceType::TextureAndSampler
        }
    }

    // -- build ---------------------------------------------------------------

    /// Consumes the builder and produces a [`ShaderInfo`].
    #[must_use]
    pub fn build(self, pipeline: Option<ProgramPipelineState>, from_cache: bool) -> ShaderInfo {
        let descriptor_collections: Vec<ResourceDescriptorCollection> = self
            .resource_descriptors
            .into_iter()
            .map(|d| ResourceDescriptorCollection { descriptors: d })
            .collect();

        let usage_collections: Vec<ResourceUsageCollection> = self
            .resource_usages
            .into_iter()
            .map(|u| ResourceUsageCollection { usages: u })
            .collect();

        ShaderInfo {
            fragment_output_map: self.fragment_output_map as u32,
            resource_layout: ResourceLayout {
                sets: descriptor_collections,
                set_usages: usage_collections,
            },
            pipeline_state: pipeline,
            from_cache,
            uses_hmma: self.uses_hmma,
        }
    }

    // -- static builders -----------------------------------------------------

    /// Builds shader information for shaders from the disk cache.
    #[must_use]
    pub fn build_for_cache(
        capabilities: Capabilities,
        programs: &[Option<&CachedShaderStage>],
        pipeline: Option<ProgramPipelineState>,
        tf_enabled: bool,
    ) -> ShaderInfo {
        let mut builder = Self::new(capabilities, tf_enabled, false);

        for stage in programs.iter().flatten() {
            if let Some(info) = &stage.info {
                builder.add_stage_info(info, false);
            }
        }

        builder.build(pipeline, true)
    }

    /// Builds shader information for a compute shader.
    #[must_use]
    pub fn build_for_compute(
        capabilities: Capabilities,
        info: &ShaderProgramInfo,
        from_cache: bool,
    ) -> ShaderInfo {
        let mut builder = Self::new(capabilities, false, false);
        builder.add_stage_info(info, false);
        builder.build(None, from_cache)
    }

    /// Builds shader information for a vertex/geometry shader converted to compute.
    #[must_use]
    pub fn build_for_vertex_as_compute(
        capabilities: Capabilities,
        info: &ShaderProgramInfo,
        tf_enabled: bool,
        from_cache: bool,
    ) -> ShaderInfo {
        let mut builder = Self::new(capabilities, tf_enabled, true);
        builder.add_stage_info(info, true);
        builder.build(None, from_cache)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ryujinx_graphics_gal::types::TargetApi;
    use ryujinx_graphics_shader::enums::TextureFormat;

    fn test_caps() -> Capabilities {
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
            supports_transform_feedback: true,
            ..Capabilities::default()
        }
    }

    fn compute_info() -> ShaderProgramInfo {
        ShaderProgramInfo {
            stage: ShaderStage::Compute,
            ..Default::default()
        }
    }

    fn vertex_info() -> ShaderProgramInfo {
        ShaderProgramInfo {
            stage: ShaderStage::Vertex,
            fragment_output_map: 0,
            ..Default::default()
        }
    }

    fn fragment_info_with_output_map(map: i32) -> ShaderProgramInfo {
        ShaderProgramInfo {
            stage: ShaderStage::Fragment,
            fragment_output_map: map,
            ..Default::default()
        }
    }

    #[test]
    fn constructor_creates_correct_set_count() {
        let caps = test_caps();
        let builder = ShaderInfoBuilder::new(caps, false, false);
        // max set index is 3 (image_set_index) => 4 sets
        assert_eq!(builder.resource_descriptors.len(), 4);
        assert_eq!(builder.resource_usages.len(), 4);
    }

    #[test]
    fn constructor_adds_support_buffer() {
        let caps = test_caps();
        let builder = ShaderInfoBuilder::new(caps, false, false);
        // First descriptor in set 0 should be the support buffer (binding 0, UniformBuffer).
        let desc = &builder.resource_descriptors[0][0];
        assert_eq!(desc.binding, 0);
        assert_eq!(desc.count, 1);
        assert_eq!(desc.resource_type, ResourceType::UniformBuffer);
        assert!(desc.stages.contains(ResourceStages::COMPUTE));
        assert!(desc.stages.contains(ResourceStages::VERTEX));
        assert!(desc.stages.contains(ResourceStages::FRAGMENT));
    }

    #[test]
    fn build_for_compute_produces_valid_info() {
        let caps = test_caps();
        let info = compute_info();
        let shader_info = ShaderInfoBuilder::build_for_compute(caps, &info, false);
        assert!(!shader_info.from_cache);
        assert!(shader_info.pipeline_state.is_none());
        // Should have 4 sets.
        assert_eq!(shader_info.resource_layout.sets.len(), 4);
        assert_eq!(shader_info.resource_layout.set_usages.len(), 4);
    }

    #[test]
    fn build_from_cache_flag() {
        let caps = test_caps();
        let info = compute_info();
        let shader_info = ShaderInfoBuilder::build_for_compute(caps, &info, true);
        assert!(shader_info.from_cache);
    }

    #[test]
    fn hmma_is_reported_if_any_stage_uses_it() {
        for uses_hmma in [false, true] {
            let info = ShaderProgramInfo {
                uses_hmma,
                ..compute_info()
            };
            let shader_info = ShaderInfoBuilder::build_for_compute(test_caps(), &info, false);
            assert_eq!(shader_info.uses_hmma, uses_hmma);

            let mut builder = ShaderInfoBuilder::new(test_caps(), false, false);
            builder.add_stage_info(&info, false);
            builder.add_stage_info(&fragment_info_with_output_map(0xF), false);
            assert_eq!(builder.build(None, false).uses_hmma, uses_hmma);
        }
    }

    #[test]
    fn fragment_output_map_captured() {
        let caps = test_caps();
        let mut builder = ShaderInfoBuilder::new(caps, false, false);
        builder.add_stage_info(&fragment_info_with_output_map(0xAB), false);
        let shader_info = builder.build(None, false);
        assert_eq!(shader_info.fragment_output_map, 0xAB);
    }

    #[test]
    fn default_fragment_output_map_is_max() {
        let caps = test_caps();
        let builder = ShaderInfoBuilder::new(caps, false, false);
        let shader_info = builder.build(None, false);
        // -1i32 as u32 = u32::MAX
        assert_eq!(shader_info.fragment_output_map, u32::MAX);
    }

    #[test]
    fn add_stage_info_adds_descriptors() {
        let caps = test_caps();
        let mut builder = ShaderInfoBuilder::new(caps, false, false);
        let initial_set0 = builder.resource_descriptors[0].len();
        builder.add_stage_info(&vertex_info(), false);
        // Should have added uniform descriptors to set 0.
        assert!(builder.resource_descriptors[0].len() > initial_set0);
    }

    #[test]
    fn add_stage_info_adds_usages_for_buffers() {
        let caps = test_caps();
        let mut builder = ShaderInfoBuilder::new(caps, false, false);
        let info = ShaderProgramInfo {
            stage: ShaderStage::Vertex,
            c_buffers: vec![
                BufferDescriptor::new(0, 5, 1),
                BufferDescriptor::new(0, 6, 2),
            ],
            s_buffers: vec![BufferDescriptor::with_storage(
                1,
                0,
                0,
                0,
                0,
                BufferUsageFlags::WRITE,
            )],
            ..Default::default()
        };
        let initial_usages_set0 = builder.resource_usages[0].len();
        let initial_usages_set1 = builder.resource_usages[1].len();
        builder.add_stage_info(&info, false);
        // 2 uniform buffer usages in set 0.
        assert!(builder.resource_usages[0].len() >= initial_usages_set0 + 2);
        // 1 storage buffer usage in set 1.
        assert!(builder.resource_usages[1].len() > initial_usages_set1);
        // The storage buffer write flag should be set.
        let sb_usage = builder.resource_usages[1]
            .iter()
            .find(|u| u.resource_type == ResourceType::StorageBuffer && u.binding == 0);
        assert!(sb_usage.is_some());
        assert!(sb_usage.unwrap().write);
    }

    #[test]
    fn texture_resource_type_buffer() {
        let tex = TextureDescriptor::new(
            0,
            0,
            SamplerType::TEXTURE_BUFFER,
            TextureFormat::Unknown,
            0,
            0,
            1,
            false,
            TextureUsageFlags::empty(),
        );
        assert_eq!(
            ShaderInfoBuilder::get_texture_resource_type(&tex, false),
            ResourceType::BufferTexture
        );
        assert_eq!(
            ShaderInfoBuilder::get_texture_resource_type(&tex, true),
            ResourceType::BufferImage
        );
    }

    #[test]
    fn texture_resource_type_sampler_only() {
        let tex = TextureDescriptor::new(
            0,
            0,
            SamplerType::NONE,
            TextureFormat::Unknown,
            0,
            0,
            1,
            false,
            TextureUsageFlags::empty(),
        );
        assert_eq!(
            ShaderInfoBuilder::get_texture_resource_type(&tex, false),
            ResourceType::Sampler
        );
    }

    #[test]
    fn texture_resource_type_separate() {
        let tex = TextureDescriptor::new(
            0,
            0,
            SamplerType::TEXTURE_2D,
            TextureFormat::Unknown,
            0,
            0,
            1,
            true,
            TextureUsageFlags::empty(),
        );
        assert_eq!(
            ShaderInfoBuilder::get_texture_resource_type(&tex, false),
            ResourceType::Texture
        );
    }

    #[test]
    fn texture_resource_type_combined() {
        let tex = TextureDescriptor::new(
            0,
            0,
            SamplerType::TEXTURE_2D,
            TextureFormat::Unknown,
            0,
            0,
            1,
            false,
            TextureUsageFlags::empty(),
        );
        assert_eq!(
            ShaderInfoBuilder::get_texture_resource_type(&tex, false),
            ResourceType::TextureAndSampler
        );
    }

    #[test]
    fn texture_resource_type_image() {
        let tex = TextureDescriptor::new(
            0,
            0,
            SamplerType::TEXTURE_2D,
            TextureFormat::Unknown,
            0,
            0,
            1,
            false,
            TextureUsageFlags::IMAGE_STORE,
        );
        assert_eq!(
            ShaderInfoBuilder::get_texture_resource_type(&tex, true),
            ResourceType::Image
        );
    }

    #[test]
    fn array_descriptors_added_for_large_arrays() {
        let caps = test_caps();
        let mut builder = ShaderInfoBuilder::new(caps, false, false);
        let info = ShaderProgramInfo {
            stage: ShaderStage::Fragment,
            textures: vec![TextureDescriptor::new(
                2,
                100,
                SamplerType::TEXTURE_2D,
                TextureFormat::Unknown,
                0,
                0,
                4,
                false,
                TextureUsageFlags::empty(),
            )],
            ..Default::default()
        };
        builder.add_stage_info(&info, false);
        // Should find an array descriptor with binding=100, count=4 in set 2.
        let array_desc = builder.resource_descriptors[2]
            .iter()
            .find(|d| d.binding == 100 && d.count == 4);
        assert!(array_desc.is_some());
    }

    #[test]
    fn build_for_cache_iterates_programs() {
        let caps = test_caps();
        let stage = CachedShaderStage {
            info: Some(ShaderProgramInfo {
                stage: ShaderStage::Vertex,
                ..Default::default()
            }),
            code: None,
            cb1_data: None,
        };
        let programs: Vec<Option<&CachedShaderStage>> = vec![Some(&stage), None];
        let shader_info = ShaderInfoBuilder::build_for_cache(caps, &programs, None, false);
        assert!(shader_info.from_cache);
        assert_eq!(shader_info.resource_layout.sets.len(), 4);
    }

    #[test]
    fn build_for_vertex_as_compute() {
        let caps = test_caps();
        let info = vertex_info();
        let shader_info = ShaderInfoBuilder::build_for_vertex_as_compute(caps, &info, false, false);
        assert!(!shader_info.from_cache);
        assert!(shader_info.pipeline_state.is_none());
        assert_eq!(shader_info.resource_layout.sets.len(), 4);
    }
}
