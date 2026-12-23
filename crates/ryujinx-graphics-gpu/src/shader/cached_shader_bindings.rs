// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Pre-built shader binding tables for texture and buffer managers.

use ryujinx_graphics_gal::Target;
use ryujinx_graphics_shader::descriptors::{BufferDescriptor, TextureDescriptor};
use ryujinx_graphics_shader::enums::SamplerType;

use crate::constants;
use crate::engine::shader_texture;
use crate::image::TextureBindingInfo;
use crate::shader::CachedShaderStage;

/// A collection of shader bindings ready for insertion into the buffer and
/// texture managers.
pub struct CachedShaderBindings {
    /// Per-stage texture binding info arrays.
    pub texture_bindings: Vec<Vec<TextureBindingInfo>>,
    /// Per-stage image binding info arrays.
    pub image_bindings: Vec<Vec<TextureBindingInfo>>,
    /// Per-stage constant buffer descriptor arrays.
    pub constant_buffer_bindings: Vec<Vec<BufferDescriptor>>,
    /// Per-stage storage buffer descriptor arrays.
    pub storage_buffer_bindings: Vec<Vec<BufferDescriptor>>,
    /// Per-stage non-array texture counts.
    pub texture_counts: Vec<i32>,
    /// Maximum texture binding index across all stages.
    pub max_texture_binding: i32,
    /// Maximum image binding index across all stages.
    pub max_image_binding: i32,
}

impl CachedShaderBindings {
    /// Creates new cached shader bindings from shader stages.
    ///
    /// * `is_compute` - Whether the shader is for compute (1 stage) or graphics.
    /// * `stages` - Shader stages. For graphics, index 0 is vertex-A (skipped),
    ///   indices 1..=5 are the 5 active stages.
    #[must_use]
    pub fn new(is_compute: bool, stages: &[Option<CachedShaderStage>]) -> Self {
        let stage_count = if is_compute {
            1
        } else {
            constants::SHADER_STAGES
        };

        let mut texture_bindings = Vec::with_capacity(stage_count);
        let mut image_bindings = Vec::with_capacity(stage_count);
        let mut constant_buffer_bindings = Vec::with_capacity(stage_count);
        let mut storage_buffer_bindings = Vec::with_capacity(stage_count);
        let mut texture_counts = vec![0i32; stage_count];

        let mut max_texture_binding: i32 = -1;
        let mut max_image_binding: i32 = -1;
        let offset = usize::from(!is_compute);

        for i in 0..stage_count {
            let stage = &stages[i + offset];

            let Some(stage) = stage else {
                texture_bindings.push(Vec::new());
                image_bindings.push(Vec::new());
                constant_buffer_bindings.push(Vec::new());
                storage_buffer_bindings.push(Vec::new());
                continue;
            };

            let info = if let Some(ref info) = stage.info {
                info
            } else {
                texture_bindings.push(Vec::new());
                image_bindings.push(Vec::new());
                constant_buffer_bindings.push(Vec::new());
                storage_buffer_bindings.push(Vec::new());
                continue;
            };

            // Build texture bindings.
            let tex_binds: Vec<TextureBindingInfo> = info
                .textures
                .iter()
                .map(|desc| {
                    let result = build_texture_binding(desc);

                    if desc.array_length <= 1 {
                        if desc.binding > max_texture_binding {
                            max_texture_binding = desc.binding;
                        }
                        texture_counts[i] += 1;
                    }

                    result
                })
                .collect();
            texture_bindings.push(tex_binds);

            // Build image bindings.
            let img_binds: Vec<TextureBindingInfo> = info
                .images
                .iter()
                .map(|desc| {
                    let result = build_image_binding(desc);

                    if desc.array_length <= 1 && desc.binding > max_image_binding {
                        max_image_binding = desc.binding;
                    }

                    result
                })
                .collect();
            image_bindings.push(img_binds);

            constant_buffer_bindings.push(info.c_buffers.clone());
            storage_buffer_bindings.push(info.s_buffers.clone());
        }

        Self {
            texture_bindings,
            image_bindings,
            constant_buffer_bindings,
            storage_buffer_bindings,
            texture_counts,
            max_texture_binding,
            max_image_binding,
        }
    }
}

/// Converts a texture descriptor to a texture binding info entry.
fn build_texture_binding(desc: &TextureDescriptor) -> TextureBindingInfo {
    if desc.sampler_type == SamplerType::NONE {
        TextureBindingInfo::new_sampler_only(
            Target::Texture2D, // default target for sampler-only
            desc.set,
            desc.binding,
            desc.array_length,
            desc.cbuf_slot,
            desc.handle_index,
            desc.flags,
        )
    } else {
        let target = shader_texture::get_target(desc.sampler_type);
        TextureBindingInfo::new(
            target,
            crate::image::FormatInfo::INVALID,
            desc.set,
            desc.binding,
            desc.array_length,
            desc.cbuf_slot,
            desc.handle_index,
            desc.flags,
        )
    }
}

/// Converts an image descriptor to a texture binding info entry.
fn build_image_binding(desc: &TextureDescriptor) -> TextureBindingInfo {
    let target = shader_texture::get_target(desc.sampler_type);
    let format_info = shader_texture::get_format_info(desc.format);
    TextureBindingInfo::new(
        target,
        format_info,
        desc.set,
        desc.binding,
        desc.array_length,
        desc.cbuf_slot,
        desc.handle_index,
        desc.flags,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use ryujinx_graphics_shader::descriptors::TextureDescriptor;
    use ryujinx_graphics_shader::enums::ShaderStage;
    use ryujinx_graphics_shader::enums::{TextureFormat, TextureUsageFlags};
    use ryujinx_graphics_shader::program::ShaderProgramInfo;

    fn make_stage(
        textures: Vec<TextureDescriptor>,
        images: Vec<TextureDescriptor>,
    ) -> CachedShaderStage {
        CachedShaderStage {
            info: Some(ShaderProgramInfo {
                c_buffers: Vec::new(),
                s_buffers: Vec::new(),
                textures,
                images,
                stage: ShaderStage::Vertex,
                geometry_vertices_per_primitive: 0,
                geometry_max_output_vertices: 0,
                threads_per_input_primitive: 0,
                uses_frag_coord: false,
                uses_instance_id: false,
                uses_draw_parameters: false,
                uses_rt_layer: false,
                clip_distances_written: 0,
                fragment_output_map: 0,
                uses_global_bda: false,
                uses_global_bda_write: false,
                uses_hmma: false,
            }),
            code: None,
            cb1_data: None,
        }
    }

    #[test]
    fn compute_single_stage() {
        let tex = TextureDescriptor::new(
            0,
            5,
            SamplerType::TEXTURE_2D,
            TextureFormat::Unknown,
            -1,
            0,
            1,
            false,
            TextureUsageFlags::NONE,
        );
        let stages = vec![Some(make_stage(vec![tex], Vec::new()))];
        let bindings = CachedShaderBindings::new(true, &stages);

        assert_eq!(bindings.texture_bindings.len(), 1);
        assert_eq!(bindings.texture_bindings[0].len(), 1);
        assert_eq!(bindings.texture_bindings[0][0].binding, 5);
        assert_eq!(bindings.max_texture_binding, 5);
        assert_eq!(bindings.texture_counts[0], 1);
    }

    #[test]
    fn graphics_skips_stage_zero() {
        // Graphics: 6 stages, index 0 = vertex-A (skipped), 1..=5 active.
        let tex = TextureDescriptor::new(
            0,
            3,
            SamplerType::TEXTURE_2D,
            TextureFormat::Unknown,
            -1,
            0,
            1,
            false,
            TextureUsageFlags::NONE,
        );
        let stages = vec![
            None,                                    // vertex-A (skipped)
            Some(make_stage(vec![tex], Vec::new())), // stage 0 (vertex-B)
            None,                                    // stage 1
            None,                                    // stage 2
            None,                                    // stage 3
            None,                                    // stage 4
        ];
        let bindings = CachedShaderBindings::new(false, &stages);

        assert_eq!(bindings.texture_bindings.len(), constants::SHADER_STAGES);
        assert_eq!(bindings.texture_bindings[0].len(), 1);
        assert_eq!(bindings.texture_bindings[0][0].binding, 3);
        assert_eq!(bindings.max_texture_binding, 3);
    }

    #[test]
    fn sampler_only_binding() {
        let tex = TextureDescriptor::new(
            0,
            7,
            SamplerType::NONE,
            TextureFormat::Unknown,
            -1,
            0,
            1,
            false,
            TextureUsageFlags::NONE,
        );
        let stages = vec![Some(make_stage(vec![tex], Vec::new()))];
        let bindings = CachedShaderBindings::new(true, &stages);

        assert!(bindings.texture_bindings[0][0].is_sampler_only);
    }

    #[test]
    fn image_binding_with_format() {
        let img = TextureDescriptor::new(
            0,
            2,
            SamplerType::TEXTURE_2D,
            TextureFormat::R32Float,
            -1,
            0,
            1,
            false,
            TextureUsageFlags::NONE,
        );
        let stages = vec![Some(make_stage(Vec::new(), vec![img]))];
        let bindings = CachedShaderBindings::new(true, &stages);

        assert_eq!(bindings.image_bindings[0].len(), 1);
        assert_eq!(bindings.image_bindings[0][0].binding, 2);
        assert_eq!(bindings.max_image_binding, 2);
    }

    #[test]
    fn null_stage_produces_empty() {
        let stages = vec![None, None, None, None, None, None];
        let bindings = CachedShaderBindings::new(false, &stages);

        for i in 0..constants::SHADER_STAGES {
            assert_eq!(bindings.texture_bindings[i], [] as [TextureBindingInfo; 0]);
            assert_eq!(bindings.image_bindings[i], [] as [TextureBindingInfo; 0]);
            assert_eq!(
                bindings.constant_buffer_bindings[i],
                [] as [ryujinx_graphics_shader::descriptors::BufferDescriptor; 0]
            );
            assert_eq!(
                bindings.storage_buffer_bindings[i],
                [] as [ryujinx_graphics_shader::descriptors::BufferDescriptor; 0]
            );
        }
        assert_eq!(bindings.max_texture_binding, -1);
        assert_eq!(bindings.max_image_binding, -1);
    }

    #[test]
    fn array_texture_does_not_count() {
        let tex = TextureDescriptor::new(
            0,
            10,
            SamplerType::TEXTURE_2D,
            TextureFormat::Unknown,
            -1,
            0,
            4,
            false,
            TextureUsageFlags::NONE,
        );
        let stages = vec![Some(make_stage(vec![tex], Vec::new()))];
        let bindings = CachedShaderBindings::new(true, &stages);

        // Array textures (array_length > 1) should not count.
        assert_eq!(bindings.texture_counts[0], 0);
        // Should not update max binding.
        assert_eq!(bindings.max_texture_binding, -1);
    }
}
