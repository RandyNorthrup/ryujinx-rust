//! Utility for creating host `TextureCreateInfo` from guest [`TextureInfo`].
//!
//! Extracted from C# `TextureCache.GetCreateInfo()`.

use ryujinx_graphics_gal::{Capabilities, Format, Target, TextureCreateInfo};

use super::FormatInfo;
use super::TextureInfo;
use super::texture_compatibility;

/// Builds a host-side `TextureCreateInfo` from a guest [`TextureInfo`],
/// applying host compatibility fixups and scaling.
#[must_use]
pub fn get_create_info(info: &TextureInfo, caps: &Capabilities, scale: f32) -> TextureCreateInfo {
    let mut format_info = texture_compatibility::to_host_compatible_format(info, caps, false);

    // If the host does not support signed normalized buffer texture formats,
    // substitute signed integer formats. The shader compensates with conversion code.
    if info.target == Target::TextureBuffer && !caps.supports_snorm_buffer_texture_format {
        format_info = snorm_to_sint_fallback(format_info);
    }

    let mut width = info.width / info.samples_in_x;
    let mut height = info.height / info.samples_in_y;
    let depth = info.get_depth() * info.get_layers();

    if scale != 1.0 {
        width = (width as f32 * scale).ceil() as i32;
        height = (height as f32 * scale).ceil() as i32;
    }

    TextureCreateInfo {
        width,
        height,
        depth,
        levels: info.levels,
        samples: info.samples(),
        block_width: i32::from(format_info.block_width),
        block_height: i32::from(format_info.block_height),
        bytes_per_pixel: i32::from(format_info.bytes_per_pixel),
        format: format_info.format,
        depth_stencil_mode: info.depth_stencil_mode,
        target: info.target,
        swizzle_r: info.swizzle_r,
        swizzle_g: info.swizzle_g,
        swizzle_b: info.swizzle_b,
        swizzle_a: info.swizzle_a,
    }
}

/// Replaces signed normalized formats with signed integer equivalents
/// for buffer textures when Snorm buffer format is unsupported.
const fn snorm_to_sint_fallback(format_info: FormatInfo) -> FormatInfo {
    match format_info.format {
        Format::R8Snorm => FormatInfo::new(Format::R8Sint, 1, 1, 1, 1),
        Format::R16Snorm => FormatInfo::new(Format::R16Sint, 1, 1, 2, 1),
        Format::R8G8Snorm => FormatInfo::new(Format::R8G8Sint, 1, 1, 2, 2),
        Format::R16G16Snorm => FormatInfo::new(Format::R16G16Sint, 1, 1, 4, 2),
        Format::R8G8B8A8Snorm => FormatInfo::new(Format::R8G8B8A8Sint, 1, 1, 4, 4),
        Format::R16G16B16A16Snorm => FormatInfo::new(Format::R16G16B16A16Sint, 1, 1, 8, 4),
        _ => format_info,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ryujinx_graphics_gal::{DepthStencilMode, SwizzleComponent, Target};

    fn default_caps() -> Capabilities {
        Capabilities {
            api: ryujinx_graphics_gal::TargetApi::OpenGl,
            vendor_name: String::new(),
            memory_type: ryujinx_graphics_gal::SystemMemoryType::BackendManaged,
            has_front_facing_bug: false,
            has_vector_indexing_bug: false,
            needs_fragment_output_specialization: false,
            reduce_shader_precision: false,
            supports_astc_compression: false,
            supports_bc123_compression: false,
            supports_bc45_compression: false,
            supports_bc67_compression: false,
            supports_etc2_compression: false,
            supports_3d_texture_compression: false,
            supports_bgra_format: false,
            supports_r4g4_format: false,
            supports_r4g4b4a4_format: false,
            supports_scaled_vertex_formats: false,
            supports_snorm_buffer_texture_format: false,
            supports_5bit_component_format: false,
            supports_sparse_buffer: false,
            supports_blend_equation_advanced: false,
            supports_fragment_shader_interlock: false,
            supports_fragment_shader_ordering_intel: false,
            supports_geometry_shader: false,
            supports_geometry_shader_passthrough: false,
            supports_transform_feedback: false,
            supports_image_load_formatted: false,
            supports_layer_vertex_tessellation: false,
            supports_mismatching_view_format: false,
            supports_cubemap_view: false,
            supports_non_constant_texture_offset: false,
            supports_quads: false,
            supports_separate_sampler: false,
            supports_shader_ballot: false,
            supports_shader_barrier_divergence: false,
            supports_shader_float64: false,
            supports_shader_non_uniform_indexing: false,
            supports_texture_gather_offsets: false,
            supports_texture_shadow_lod: false,
            supports_vertex_store_and_atomics: false,
            supports_viewport_index_vertex_tessellation: false,
            supports_viewport_mask: false,
            supports_viewport_swizzle: false,
            supports_indirect_parameters: false,
            supports_depth_clip_control: false,
            uniform_buffer_set_index: 0,
            storage_buffer_set_index: 0,
            texture_set_index: 0,
            image_set_index: 0,
            extra_set_base_index: 0,
            maximum_extra_sets: 0,
            maximum_uniform_buffers_per_stage: 0,
            maximum_storage_buffers_per_stage: 0,
            maximum_textures_per_stage: 0,
            maximum_images_per_stage: 0,
            maximum_compute_shared_memory_size: 0,
            maximum_supported_anisotropy: 0.0,
            shader_subgroup_size: 0,
            storage_buffer_offset_alignment: 0,
            texture_buffer_offset_alignment: 0,
            gather_bias_precision: 0,
            maximum_gpu_memory: 0,
        }
    }

    fn make_info(width: i32, height: i32, target: Target, format: Format) -> TextureInfo {
        TextureInfo {
            width,
            height,
            depth_or_layers: 1,
            levels: 1,
            samples_in_x: 1,
            samples_in_y: 1,
            stride: 0,
            is_linear: false,
            gob_blocks_in_y: 1,
            gob_blocks_in_z: 1,
            gob_blocks_in_tile_x: 1,
            target,
            format_info: FormatInfo::new(format, 1, 1, 4, 4),
            depth_stencil_mode: DepthStencilMode::Depth,
            swizzle_r: SwizzleComponent::Red,
            swizzle_g: SwizzleComponent::Green,
            swizzle_b: SwizzleComponent::Blue,
            swizzle_a: SwizzleComponent::Alpha,
            gpu_address: 0,
        }
    }

    #[test]
    fn basic_create_info_no_scale() {
        let info = make_info(256, 128, Target::Texture2D, Format::R8G8B8A8Unorm);
        let caps = default_caps();
        let ci = get_create_info(&info, &caps, 1.0);

        assert_eq!(ci.width, 256);
        assert_eq!(ci.height, 128);
        assert_eq!(ci.depth, 1);
        assert_eq!(ci.levels, 1);
        assert_eq!(ci.target, Target::Texture2D);
    }

    #[test]
    fn create_info_with_scale() {
        let info = make_info(100, 50, Target::Texture2D, Format::R8G8B8A8Unorm);
        let caps = default_caps();
        let ci = get_create_info(&info, &caps, 2.0);

        assert_eq!(ci.width, 200);
        assert_eq!(ci.height, 100);
    }

    #[test]
    fn create_info_multisampled() {
        let mut info = make_info(
            256,
            256,
            Target::Texture2DMultisample,
            Format::R8G8B8A8Unorm,
        );
        info.samples_in_x = 2;
        info.samples_in_y = 2;
        let caps = default_caps();
        let ci = get_create_info(&info, &caps, 1.0);

        // Width/height divided by sample counts.
        assert_eq!(ci.width, 128);
        assert_eq!(ci.height, 128);
        assert_eq!(ci.samples, 4);
    }

    #[test]
    fn snorm_fallback_for_buffer_texture() {
        let mut info = make_info(64, 1, Target::TextureBuffer, Format::R8Snorm);
        info.format_info = FormatInfo::new(Format::R8Snorm, 1, 1, 1, 1);
        let mut caps = default_caps();
        caps.supports_snorm_buffer_texture_format = false;

        let ci = get_create_info(&info, &caps, 1.0);
        assert_eq!(ci.format, Format::R8Sint);
    }

    #[test]
    fn no_snorm_fallback_when_supported() {
        let mut info = make_info(64, 1, Target::TextureBuffer, Format::R8Snorm);
        info.format_info = FormatInfo::new(Format::R8Snorm, 1, 1, 1, 1);
        let mut caps = default_caps();
        caps.supports_snorm_buffer_texture_format = true;

        let ci = get_create_info(&info, &caps, 1.0);
        // Should NOT fall back to Sint when Snorm is supported.
        assert_ne!(ci.format, Format::R8Sint);
    }
}
