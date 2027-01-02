// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Table mapping macro code hashes to high-level implementations.
//!
//! Macro code uploaded by the game can be matched against known hash values
//! to select optimised HLE replacements instead of interpreting the code.

use ryujinx_common::hash::Hash128;
use ryujinx_graphics_gal::Capabilities;

use super::MacroHleFunctionName;
use super::macro_hle_probe::{probe_mme1, probe_mme2};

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

/// Known Turing/Ampere `MMEv2` (96-bit VLIW, 12 bytes/inst) NVN2 macro HLE entries.
static AMPERE_TABLE: &[TableEntry] = &[
    // ClearColor (6 insts = 72 bytes): reads COLOR_LAYER_COUNT_OFFSET and clears all layers.
    TableEntry::new(
        MacroHleFunctionName::ClearColor,
        Hash128::new(0xb7ae5745dfa26b82, 0x18108ee0b19e586b),
        72,
    ),
    // ClearDepthStencil (5 insts = 60 bytes): reads ZETA_LAYER_COUNT_OFFSET (low 16 bits) and clears all layers.
    TableEntry::new(
        MacroHleFunctionName::ClearDepthStencil,
        Hash128::new(0x7a53d1199e7304e1, 0xf73f3aa380e2bf00),
        60,
    ),
    // DrawElements (4 insts = 48 bytes): binds index buffer & draws `count` indices.
    TableEntry::new(
        MacroHleFunctionName::DrawElements,
        Hash128::new(0x362ee38011a21291, 0x1035a34f183f7f89),
        48,
    ),
    // DrawElementsIndirect / DrawElementsInstancedBaseVertexBaseInstance (14 insts = 168 bytes):
    // NVN2 slots 0x28 & 0x50 — unlocks GPU-driven `vkCmdDrawIndexedIndirect` + `SkipFlush(1)`
    // and eliminates per-draw `c[0][0x640]` UBO uploads via `DrawParametersReplace`.
    TableEntry::new(
        MacroHleFunctionName::DrawElementsIndirect,
        Hash128::new(0xbc3308e172479c6e, 0x1bd3ef333cfc2ab5),
        168,
    ),
    // DrawElementsInstanced / DrawElementsIndirect (10 insts = 120 bytes):
    // NVN2 slot 0x29 — single instanced/indirect draw without per-instance MME2 looping.
    TableEntry::new(
        MacroHleFunctionName::DrawElementsIndirect,
        Hash128::new(0x5161753c1b8306f6, 0x7eb776ac420feeff),
        120,
    ),
    // ConditionalRenderCompare (9 insts = 108 bytes):
    // NVN2 slot 0x16 — software 64-bit report comparison at `[va]` vs `[va+16]` routed
    // directly into hardware `SET_RENDER_ENABLE_A/B/C` (`VK_EXT_conditional_rendering`).
    TableEntry::new(
        MacroHleFunctionName::ConditionalRenderCompare,
        Hash128::new(0x746962c10a8bc5fc, 0x8cf133828557fb1d),
        108,
    ),
    // DrawArraysInstanced (8 insts = 96 bytes):
    // NVN2 slot 0x27 — single instanced non-indexed draw without per-instance MME2 looping.
    TableEntry::new(
        MacroHleFunctionName::DrawArraysInstanced,
        Hash128::new(0x8fe310bad88eaffb, 0x3ce1fc4005de89a6),
        96,
    ),
    // SetComputeIndirectGrid (2 insts = 24 bytes):
    // NVN2 slot 0x3a — writes (grid_x, grid_y, grid_z) to MME2 DRAM 0x20..=0x22;
    // returns `SkipFlush(1)` so GPU-written 12-byte indirect dispatch buffers run
    // via `vkCmdDispatchIndirect` with zero `wait_sync` CPU readback stalls.
    TableEntry::new(
        MacroHleFunctionName::SetComputeIndirectGrid,
        Hash128::new(0xf39471b2112fbac0, 0xd4d2aa81771fd76a),
        24,
    ),
    // NoOp (2 insts = 24 bytes):
    // NVN2 slot 0x46 — `ZERO = ADD(LOAD0, ZERO); NOP` marker macro (~500k calls/run).
    TableEntry::new(
        MacroHleFunctionName::NoOp,
        Hash128::new(0x4e6c8d748975c594, 0x8e8763441c360b20),
        24,
    ),
    // UpdateBlendState (5 insts = 60 bytes):
    // NVN2 slot 0x0f — clears `LOGIC_OP_OFFSET` (0x19c4) and sets 8 blend enables (0x1360..0x137c).
    TableEntry::new(
        MacroHleFunctionName::UpdateBlendState,
        Hash128::new(0x10e953dffa6a8bd5, 0x45dedddfc8571c1b),
        60,
    ),
    // UpdateColorMasks (6 insts = 72 bytes):
    // NVN2 slot 0x10 — unpacks 4 words into 8 color write masks (0x1a00..0x1a1c).
    TableEntry::new(
        MacroHleFunctionName::UpdateColorMasks,
        Hash128::new(0x01904da49d6c905f, 0xfa6d8b3672acf1c3),
        72,
    ),
    // AmpereBindUniformBuffer (17 insts = 204 bytes):
    // NVN2 slot 0x01 — #1 hottest NVN2 macro across Switch 2 titles (stage CB bind + DRAM mirror).
    TableEntry::new(
        MacroHleFunctionName::AmpereBindUniformBuffer,
        Hash128::new(0x056183ce4f845900, 0x8b136e78e936cd98),
        204,
    ),
    // AmpereUpdateUniformBufferState (4 insts = 48 bytes):
    // NVN2 slot 0x0e — #2 hottest NVN2 macro (selector update from `dram[0x543]` & `dram[0x53c+arg0]`).
    TableEntry::new(
        MacroHleFunctionName::AmpereUpdateUniformBufferState,
        Hash128::new(0x7c4c6ca650fdfcf7, 0xa29952a7c49bc807),
        48,
    ),
    // AmpereBindShaderProgram (25 insts = 300 bytes):
    // NVN2 slot 0x04 — #1 hottest Tennis / #3 MKW macro (shader ID fast-skip + DRAM + stage bind).
    TableEntry::new(
        MacroHleFunctionName::AmpereBindShaderProgram,
        Hash128::new(0x7f22dbb3372466ac, 0x906c0015dcc57d1b),
        300,
    ),
    // AmpereUnbindShaderProgram (7 insts = 84 bytes):
    // NVN2 slot 0x1d — clears shader slot in `dram[0x500+4*idx]` and disables active stage.
    TableEntry::new(
        MacroHleFunctionName::AmpereUnbindShaderProgram,
        Hash128::new(0x689c3e08b57ad84a, 0x03e924dbd48cce7c),
        84,
    ),
    // AmpereUpdateUniformBufferStateCbu (3 insts = 36 bytes):
    // NVN2 slot 0x1b — updates CB selector (`size=0x900`, `dram[0x537]`, `offset=arg0<<2`).
    TableEntry::new(
        MacroHleFunctionName::AmpereUpdateUniformBufferStateCbu,
        Hash128::new(0x6b1468b40dc125d6, 0x3040a560ffb22c00),
        36,
    ),
    // AmpereUpdateMaskedStateFlag (14 insts = 168 bytes):
    // NVN2 slot 0x6b — masked update of `dram[0x545]` and bit select into `0x11f0`.
    TableEntry::new(
        MacroHleFunctionName::AmpereUpdateMaskedStateFlag,
        Hash128::new(0x363c899f4e89fbee, 0x237b368f202796f6),
        168,
    ),
    // AmpereSetVertexAttribs (9 insts = 108 bytes):
    // NVN2 slot 0x4b — uploads vertex attribute formats (`0x1160+`) and clears disabled tail.
    TableEntry::new(
        MacroHleFunctionName::AmpereSetVertexAttribs,
        Hash128::new(0xe4eba7dd9357e5e6, 0x9700aead144ab4be),
        108,
    ),
    // AmpereSetVertexBuffers (18 insts = 216 bytes):
    // NVN2 slot 0x4d — uploads vertex stream descriptors (`0x1c00`/`0x1c0c`/`0x1880`) and clears tail.
    TableEntry::new(
        MacroHleFunctionName::AmpereSetVertexBuffers,
        Hash128::new(0x656628d694e95a66, 0x263414ac79e1fb01),
        216,
    ),
    // AmpereSetRasterStateFlag (3 insts = 36 bytes):
    // NVN2 slot 0x49 — updates `dram[0x54b]` and conditionally emits `0x11f4 = 0`.
    TableEntry::new(
        MacroHleFunctionName::AmpereSetRasterStateFlag,
        Hash128::new(0x92328ada96e9b23a, 0xc29050cc9d2ada16),
        36,
    ),
    // AmpereSetRtControl (10 insts = 120 bytes):
    // NVN2 slot 0x2e — clamps `r4[31:24]` against `dram[0x53a]` and emits `0x360`/`0x364`.
    TableEntry::new(
        MacroHleFunctionName::AmpereSetRtControl,
        Hash128::new(0x037813bd5f21e643, 0xd866241094c945f6),
        120,
    ),
    // AmpereSetRenderEnableFlag (5 insts = 60 bytes):
    // NVN2 slot 0x67 — updates `dram[0x54f]` high 16 bits and emits `0x1534`.
    TableEntry::new(
        MacroHleFunctionName::AmpereSetRenderEnableFlag,
        Hash128::new(0xa11c966250196211, 0x4e9f9e2619d6925d),
        60,
    ),
    // AmpereSetScissorEnableAndBounds (9 insts = 108 bytes):
    // NVN2 slot 0x68 — updates scissor/clip enable & bounds (`0x2a00+idx*16`),
    // tracks bit `idx` in `dram[0x54f]` low 16 bits, and emits `0x1534`.
    TableEntry::new(
        MacroHleFunctionName::AmpereSetScissorEnableAndBounds,
        Hash128::new(0xa6bce6543540790e, 0x63e25bed7f728194),
        108,
    ),
    // AmpereSetClipDistances (18 insts = 216 bytes):
    // NVN2 slot 0x14 — updates `dram[0x52e..=0x536]` and emits `0x1240..` + `0x208`.
    TableEntry::new(
        MacroHleFunctionName::AmpereSetClipDistances,
        Hash128::new(0xba1b40dd7c2412dd, 0x5e57651d10949f91),
        216,
    ),
    // AmpereWriteDram1 (2 insts = 24 bytes):
    // NVN2 slot 0x34 — `dram[arg0] = arg1` (shared across 3D & Compute channels).
    TableEntry::new(
        MacroHleFunctionName::AmpereWriteDram1,
        Hash128::new(0xc0d1cb58298597eb, 0x87fa30706a0552c7),
        24,
    ),
    // AmpereWriteDram2 (2 insts = 24 bytes):
    // NVN2 slot 0x35 — `dram[arg0] = arg1; dram[arg0+1] = arg2` (shared across 3D & Compute channels).
    TableEntry::new(
        MacroHleFunctionName::AmpereWriteDram2,
        Hash128::new(0x0353678be5a6c8de, 0x91d15edc9e2e81c3),
        24,
    ),
    // AmpereWriteDramBulk (7 insts = 84 bytes):
    // NVN2 slot 0x53 — bulk writes `count` words into `dram[start..]` (shared across 3D & Compute).
    TableEntry::new(
        MacroHleFunctionName::AmpereWriteDramBulk,
        Hash128::new(0x2be23dcb3dc139f0, 0x10c4bb8857840e47),
        84,
    ),
    // AmpereUpdateTscCache (8 insts = 96 bytes):
    // NVN2 slot 0x08 — compares `dram[0x548..=0x54a]` and emits `0x12c8 = 0x19` on change.
    TableEntry::new(
        MacroHleFunctionName::AmpereUpdateTscCache,
        Hash128::new(0x52b1e1a4c0f2aa53, 0x4cc5a78824b2b5b1),
        96,
    ),
    // AmpereSetRenderEnableCondition (2 insts = 24 bytes):
    // NVN2 slot 0x15 — emits `0x1558 = arg0`.
    TableEntry::new(
        MacroHleFunctionName::AmpereSetRenderEnableCondition,
        Hash128::new(0x53d44f1847872dfa, 0xa9ab4bfdadeef62c),
        24,
    ),
    // AmpereDrawArraysIndirect (9 insts = 108 bytes):
    // NVN2 slot 0x26 — instanced non-indexed draw with `base_instance` (eliminates
    // per-instance MME2 draw loops & per-instance `c[0][0x644]` UBO updates). Its
    // parameters are laid out like an indirect draw, and drawn as such if the GPU
    // wrote them.
    TableEntry::new(
        MacroHleFunctionName::AmpereDrawArraysIndirect,
        Hash128::new(0x7276e0d59860acb9, 0x72786d03129dad97),
        108,
    ),
    // AmpereDrawArrays (2 insts = 24 bytes):
    // NVN2 slot 0x25 — single non-indexed draw (`topology, first_vertex, vertex_count`).
    TableEntry::new(
        MacroHleFunctionName::AmpereDrawArrays,
        Hash128::new(0x7aae76b880230611, 0x3923ef80d904f8f7),
        24,
    ),
    // AmpereDrawMeshTasksIndirect (2 insts = 24 bytes):
    // NVN2 slot 0x51 — `Begin(Points); first = arg1; count = arg0; End`, which is the
    // layout of an indirect mesh draw.
    TableEntry::new(
        MacroHleFunctionName::AmpereDrawMeshTasksIndirect,
        Hash128::new(0x227568f270730fb5, 0x6f4efb5304f37632),
        24,
    ),
    // AmpereClearSurfaceLayered (7 insts = 84 bytes):
    // NVN2 slot 0x06 — clears `layer_count` consecutive layers starting at `arg0` in one call.
    TableEntry::new(
        MacroHleFunctionName::AmpereClearSurfaceLayered,
        Hash128::new(0xbbcbd5ab691f371a, 0x12b60e01a0e0a158),
        84,
    ),
    // AmpereSetBlendSwizzle (6 insts = 72 bytes):
    // NVN2 slot 0x17 — unpacks 8 nibbles into `0x1380..0x1390` + `0x1598..0x15a4`.
    TableEntry::new(
        MacroHleFunctionName::AmpereSetBlendSwizzle,
        Hash128::new(0x26b1b97a28535fce, 0x061c15aac8fc6c92),
        72,
    ),
    // AmpereSetClearBlitState (5 insts = 60 bytes):
    // NVN2 slot 0x1a — fixed 7-register clear/blit setup (`0xff4..0x1a00`).
    TableEntry::new(
        MacroHleFunctionName::AmpereSetClearBlitState,
        Hash128::new(0xa54b864eb28d1b5f, 0xaf20db77321fc597),
        60,
    ),
    // AmpereDispatchInlineQmd (35 insts = 420 bytes):
    // NVN2 slot 0x3b — every direct compute dispatch: 64 QMD words with the grid spliced in.
    TableEntry::new(
        MacroHleFunctionName::AmpereDispatchInlineQmd,
        Hash128::new(0x3ab2074cd5eee836, 0xf363cf788dc1dcd4),
        420,
    ),
    // AmpereComputeUploadInlineUbo (11 insts = 132 bytes):
    // NVN2 slot 0x3d — bulk compute Inline-to-Memory UBO upload splicing `dram[0x20..=0x22]`.
    TableEntry::new(
        MacroHleFunctionName::AmpereComputeUploadInlineUbo,
        Hash128::new(0x73c7d0803d3deb89, 0x8f61eaca9025bc73),
        132,
    ),
    // AmpereComputePatchAndScheduleQmd (17 insts = 204 bytes):
    // NVN2 slot 0x44 — patch QMD at `dram[0x27]+delta` via two I2M writes, schedule
    // `r3` (`0x2c0=3`), record `dram[0x390]=r3`, and decrement dependence on `r4` (`0x2c0=7`).
    TableEntry::new(
        MacroHleFunctionName::AmpereComputePatchAndScheduleQmd,
        Hash128::new(0x487eb744e7f3299f, 0x08c8346fbe325563),
        204,
    ),
    // AmpereMultiDrawElementsIndirectCount (28 insts = 336 bytes):
    // NVN2 slot 0x2c — indexed multi-draw indirect count with per-draw base-vertex/
    // base-instance/draw-id UBO updates (`c[0][0x640..0x64C]`) and `0x1118` mirror
    // register; routes directly to `vkCmdDrawIndexedIndirectCount` with `SkipFlush(2)`.
    TableEntry::new(
        MacroHleFunctionName::AmpereMultiDrawElementsIndirectCount,
        Hash128::new(0x1a402e081dfb4b61, 0x21a5bc07b73c9bcc),
        336,
    ),
];

/// Returns whether the host supports the given HLE macro.
const fn is_macro_hle_supported(caps: &Capabilities, name: MacroHleFunctionName) -> bool {
    match name {
        MacroHleFunctionName::MultiDrawElementsIndirectCount
        | MacroHleFunctionName::MultiDrawArraysIndirectCount
        | MacroHleFunctionName::AmpereMultiDrawElementsIndirectCount => {
            caps.supports_indirect_parameters
        }
        MacroHleFunctionName::None => false,
        _ => true,
    }
}

/// Tries to find a HLE implementation for the given Maxwell `MMEv1` macro code.
///
/// Returns `Some(name)` if a matching, supported HLE function exists,
/// or `None` otherwise.
#[must_use]
pub fn try_get_macro_hle_function(
    code: &[i32],
    caps: &Capabilities,
) -> Option<MacroHleFunctionName> {
    try_match_table(code, caps, TABLE, probe_mme1)
}

/// Tries to find a HLE implementation for the given Ampere `MMEv2` macro code
/// (sliced starting at `position * 3`).
#[must_use]
pub fn try_get_ampere_macro_hle_function(
    code: &[i32],
    caps: &Capabilities,
) -> Option<MacroHleFunctionName> {
    try_match_table(code, caps, AMPERE_TABLE, probe_mme2)
}

/// Looks for the hash of `code` in `table`. If it is not there, `probe` gets to find out
/// whether the macro is a variant of a known one.
fn try_match_table(
    code: &[i32],
    caps: &Capabilities,
    table: &[TableEntry],
    probe: fn(&[i32]) -> Option<MacroHleFunctionName>,
) -> Option<MacroHleFunctionName> {
    // Safety: i32 and u8 are both POD types, reinterpret is always valid.
    let mc = unsafe {
        std::slice::from_raw_parts(code.as_ptr().cast::<u8>(), std::mem::size_of_val(code))
    };

    for entry in table {
        if entry.length <= mc.len() {
            let hash = Hash128::compute(&mc[..entry.length]);
            if hash == entry.hash {
                return is_macro_hle_supported(caps, entry.name).then_some(entry.name);
            }
        }
    }

    probe(code).filter(|&name| is_macro_hle_supported(caps, name))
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
            supports_system_memory_textures: false,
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
            supports_demote_to_helper_invocation: false,
            supports_subgroup_quad: false,
            supports_subgroup_arithmetic: false,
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
