// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Table mapping macro code hashes to high-level implementations.
//!
//! Macro code uploaded by the game can be matched against known hash values
//! to select optimised HLE replacements instead of interpreting the code.

use ryujinx_common::hash::Hash128;
use ryujinx_graphics_gal::Capabilities;

use super::MacroHleFunctionName;

/// Internal table entry mapping a hash + length to a named HLE function.
struct TableEntry {
    name: MacroHleFunctionName,
    hash: Hash128,
    length: usize,
}

impl TableEntry {
    const fn new(name: MacroHleFunctionName, hash: Hash128, length: usize) -> Self {
        Self { name, hash, length }
    }
}

/// Known macro HLE function entries.
static TABLE: &[TableEntry] = &[
    TableEntry::new(
        MacroHleFunctionName::BindShaderProgram,
        Hash128::new(0x5d5efb912369f60b, 0x69131ed5019f08ef),
        0x68,
    ),
    TableEntry::new(
        MacroHleFunctionName::ClearColor,
        Hash128::new(0xA9FB28D1DC43645A, 0xB177E5D2EAE67FB0),
        0x28,
    ),
    TableEntry::new(
        MacroHleFunctionName::ClearDepthStencil,
        Hash128::new(0x1B96CB77D4879F4F, 0x8557032FE0C965FB),
        0x24,
    ),
    TableEntry::new(
        MacroHleFunctionName::DrawArraysInstanced,
        Hash128::new(0x197FB416269DBC26, 0x34288C01DDA82202),
        0x48,
    ),
    TableEntry::new(
        MacroHleFunctionName::DrawElements,
        Hash128::new(0x3D7F32AE6C2702A7, 0x9353C9F41C1A244D),
        0x20,
    ),
    TableEntry::new(
        MacroHleFunctionName::DrawElementsInstanced,
        Hash128::new(0x1A501FD3D54EC8E0, 0x6CF570CF79DA74D6),
        0x5c,
    ),
    TableEntry::new(
        MacroHleFunctionName::DrawElementsIndirect,
        Hash128::new(0x86A3E8E903AF8F45, 0xD35BBA07C23860A4),
        0x7c,
    ),
    TableEntry::new(
        MacroHleFunctionName::MultiDrawElementsIndirectCount,
        Hash128::new(0x890AF57ED3FB1C37, 0x35D0C95C61F5386F),
        0x19C,
    ),
    TableEntry::new(
        MacroHleFunctionName::UpdateBlendState,
        Hash128::new(0x40F6D4E7B08D7640, 0x82167BEEAECB959F),
        0x28,
    ),
    TableEntry::new(
        MacroHleFunctionName::UpdateColorMasks,
        Hash128::new(0x9EE32420B8441DFD, 0x6E7724759A57333E),
        0x24,
    ),
    TableEntry::new(
        MacroHleFunctionName::UpdateUniformBufferState,
        Hash128::new(0x8EE66706049CB0B0, 0x51C1CF906EC86F7C),
        0x20,
    ),
    TableEntry::new(
        MacroHleFunctionName::UpdateUniformBufferStateCbu,
        Hash128::new(0xA4592676A3E581A0, 0xA39E77FE19FE04AC),
        0x18,
    ),
    TableEntry::new(
        MacroHleFunctionName::UpdateUniformBufferStateCbuV2,
        Hash128::new(0x392FA750489983D4, 0x35BACE455155D2C3),
        0x18,
    ),
];

/// Returns whether the host supports the given HLE macro.
const fn is_macro_hle_supported(caps: &Capabilities, name: MacroHleFunctionName) -> bool {
    match name {
        MacroHleFunctionName::MultiDrawElementsIndirectCount => caps.supports_indirect_parameters,
        MacroHleFunctionName::None => false,
        _ => true,
    }
}

/// Tries to find a HLE implementation for the given macro code.
///
/// Returns `Some(name)` if a matching, supported HLE function exists,
/// or `None` otherwise.
#[must_use]
pub fn try_get_macro_hle_function(
    code: &[i32],
    caps: &Capabilities,
) -> Option<MacroHleFunctionName> {
    // Safety: i32 and u8 are both POD types, reinterpret is always valid.
    let mc = unsafe {
        std::slice::from_raw_parts(code.as_ptr().cast::<u8>(), std::mem::size_of_val(code))
    };

    for entry in TABLE {
        if entry.length <= mc.len() {
            let hash = Hash128::compute(&mc[..entry.length]);
            if hash == entry.hash {
                if is_macro_hle_supported(caps, entry.name) {
                    return Some(entry.name);
                }
                break;
            }
        }
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use ryujinx_graphics_gal::{SystemMemoryType, TargetApi};

    fn test_caps(supports_indirect_parameters: bool) -> Capabilities {
        Capabilities {
            api: TargetApi::Vulkan,
            vendor_name: String::new(),
            memory_type: SystemMemoryType::DedicatedMemory,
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
            supports_sparse_image_2d: false,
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
            supports_shader_float16: false,
            supports_shader_float64: false,
            supports_shader_non_uniform_indexing: false,
            supports_texture_gather_offsets: false,
            supports_texture_shadow_lod: false,
            supports_vertex_store_and_atomics: false,
            supports_viewport_index_vertex_tessellation: false,
            supports_viewport_mask: false,
            supports_viewport_swizzle: false,
            supports_indirect_parameters,
            supports_depth_clip_control: false,
            supports_buffer_device_address: false,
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

    #[test]
    fn table_entries_have_valid_lengths() {
        for entry in TABLE {
            assert!(entry.length > 0, "entry {:?} has zero length", entry.name);
            assert_eq!(
                entry.length % 4,
                0,
                "entry {:?} length not 4-byte aligned",
                entry.name
            );
        }
    }

    #[test]
    fn unsupported_multi_draw_without_indirect_params() {
        let caps = test_caps(false);
        assert!(!is_macro_hle_supported(
            &caps,
            MacroHleFunctionName::MultiDrawElementsIndirectCount
        ));
    }

    #[test]
    fn supported_regular_function() {
        let caps = test_caps(false);
        assert!(is_macro_hle_supported(
            &caps,
            MacroHleFunctionName::BindShaderProgram
        ));
        assert!(is_macro_hle_supported(
            &caps,
            MacroHleFunctionName::ClearColor
        ));
    }

    #[test]
    fn none_never_supported() {
        let caps = test_caps(true);
        assert!(!is_macro_hle_supported(&caps, MacroHleFunctionName::None));
    }
}
