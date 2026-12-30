// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! 3D class register state.
//!
//! Auto-generated from NVIDIA official Maxwell definitions.

use super::state_enums::{BlendUcodeEnable, Condition, ViewVolumeClipControl, YControl};
use super::state_gal_structs::{
    BlendState, BlendStateCommon, FaceState, IndexBufferState, LogicalOpState, RtColorState,
    RtDepthStencilState, StencilBackTestState, StencilTestState,
};
use super::state_structs::{
    ClearColors, DepthBiasState, PoolState, PrimitiveRestartState, RgbHalf, RtColorMask, RtControl,
    ScissorState, ScreenScissorState, ShaderState, Size3D, StencilBackMasks, TessMode,
    TfBufferState, TfState, UniformBufferState, VertexAttribState, VertexBufferDrawState,
    VertexBufferState, ViewportExtents, ViewportTransform,
};
use crate::engine::inline_to_memory::{
    LaunchDmaCompletionType, LaunchDmaDstMemoryLayout, LaunchDmaInterruptType,
    LaunchDmaReductionFormat, LaunchDmaReductionOp, LaunchDmaSemaphoreStructSize,
    SetDstBlockSizeDepth, SetDstBlockSizeHeight, SetDstBlockSizeWidth,
};
use crate::engine::shadow_state::IShadowState;
use crate::engine::types::{Boolean32, GpuVa, PrimitiveTypeOverride, SamplerIndex};
use ryujinx_graphics_gal::ColorF;
use ryujinx_graphics_gal::enums::{CompareOp, PolygonMode};

/// 3D class state.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct ThreedClassState {
    /// Set object.
    pub set_object: u32,
    /// Reserved (63 words).
    pub reserved_04: [u32; 63],
    /// No-operation.
    pub no_operation: u32,
    /// Set notify A.
    pub set_notify_a: u32,
    /// Set notify B.
    pub set_notify_b: u32,
    /// Notify.
    pub notify: u32,
    /// Wait for idle.
    pub wait_for_idle: u32,
    /// Load MME instruction RAM pointer.
    pub load_mme_instruction_ram_pointer: u32,
    /// Load MME instruction RAM.
    pub load_mme_instruction_ram: u32,
    /// Load MME start address RAM pointer.
    pub load_mme_start_address_ram_pointer: u32,
    /// Load MME start address RAM.
    pub load_mme_start_address_ram: u32,
    /// Set MME shadow RAM control.
    pub set_mme_shadow_ram_control: u32,
    /// Reserved (2 words).
    pub reserved_128: [u32; 2],
    /// Set global render enable A.
    pub set_global_render_enable_a: u32,
    /// Set global render enable B.
    pub set_global_render_enable_b: u32,
    /// Set global render enable C.
    pub set_global_render_enable_c: u32,
    /// Send go idle.
    pub send_go_idle: u32,
    /// PM trigger.
    pub pm_trigger: u32,
    /// PM trigger WFI.
    pub pm_trigger_wfi: u32,
    /// Reserved (2 words).
    pub reserved_148: [u32; 2],
    /// Set instrumentation method header.
    pub set_instrumentation_method_header: u32,
    /// Set instrumentation method data.
    pub set_instrumentation_method_data: u32,
    /// Reserved (10 words).
    pub reserved_158: [u32; 10],
    /// I2M line length in bytes.
    pub line_length_in: u32,
    /// I2M line count.
    pub line_count: u32,
    /// I2M destination offset upper.
    pub offset_out_upper: u32,
    /// I2M destination offset lower.
    pub offset_out: u32,
    /// I2M pitch out.
    pub pitch_out: u32,
    /// I2M destination block size.
    pub set_dst_block_size: u32,
    /// I2M destination width.
    pub set_dst_width: u32,
    /// I2M destination height.
    pub set_dst_height: u32,
    /// I2M destination depth.
    pub set_dst_depth: u32,
    /// I2M destination layer.
    pub set_dst_layer: u32,
    /// I2M destination origin bytes X.
    pub set_dst_origin_bytes_x: u32,
    /// I2M destination origin samples Y.
    pub set_dst_origin_samples_y: u32,
    /// I2M launch DMA.
    pub launch_dma: u32,
    /// I2M load inline data.
    pub load_inline_data: u32,
    /// Reserved (22 words).
    pub reserved_1b8: [u32; 22],
    /// Early Z force.
    pub early_z_force: Boolean32,
    /// Reserved (2 words).
    pub reserved_214: [u32; 2],
    /// Invalidate shader caches.
    pub invalidate_shader_caches: u32,
    /// Reserved (42 words).
    pub reserved_220: [u32; 42],
    /// Syncpoint action.
    pub syncpoint_action: u32,
    /// Reserved (10 words).
    pub reserved_2cc: [u32; 10],
    /// Blend microcode uses normalized destination.
    pub blend_ucode_normalized_dst: u32,
    /// Reserved (10 words).
    pub reserved_2f8: [u32; 10],
    /// Tessellation mode.
    pub tess_mode: TessMode,
    /// Tessellation outer levels (4 floats).
    pub tess_outer_level: [f32; 4],
    /// Tessellation inner levels (2 floats).
    pub tess_inner_level: [f32; 2],
    /// Reserved (16 words).
    pub reserved_33c: [u32; 16],
    /// Rasterize enable.
    pub rasterize_enable: Boolean32,
    /// Transform feedback buffer state (4 entries).
    pub tf_buffer_state: [TfBufferState; 4],
    /// Reserved (128 words, `0x400..0x600`).
    pub reserved_400: [u32; 128],
    /// Ampere vertex buffer byte sizes (`NVC797_SET_VERTEX_STREAM_SIZE_A/B`, `0x600..0x680`, 16 entries).
    pub vertex_buffer_size: [GpuVa; 16],
    /// Reserved (32 words, `0x680..0x700`).
    pub reserved_680: [u32; 32],
    /// Transform feedback state (4 entries).
    pub tf_state: [TfState; 4],
    /// Reserved (1 word).
    pub reserved_740: [u32; 1],
    /// Transform feedback enable.
    pub tf_enable: Boolean32,
    /// Reserved (46 words).
    pub reserved_748: [u32; 46],
    /// Render target color state (8 entries).
    pub rt_color_state: [RtColorState; 8],
    /// Viewport transform (16 entries).
    pub viewport_transform: [ViewportTransform; 16],
    /// Viewport extents (16 entries).
    pub viewport_extents: [ViewportExtents; 16],
    /// Reserved (29 words).
    pub reserved_d00: [u32; 29],
    /// Vertex buffer draw state.
    pub vertex_buffer_draw_state: VertexBufferDrawState,
    /// Depth mode.
    pub depth_mode: u32,
    /// Clear colors.
    pub clear_colors: ClearColors,
    /// Clear depth value.
    pub clear_depth_value: f32,
    /// Reserved (3 words).
    pub reserved_d94: [u32; 3],
    /// Clear stencil value.
    pub clear_stencil_value: u32,
    /// Invalidate shader caches (no WFI), at the offset that the 3D classes
    /// define (`NVB197_INVALIDATE_SHADER_CACHES_NO_WFI`, `0xda4`).
    pub threed_invalidate_shader_caches_no_wfi: u32,
    /// Reserved (1 word).
    pub reserved_da8: [u32; 1],
    /// Polygon mode front.
    pub polygon_mode_front: PolygonMode,
    /// Polygon mode back.
    pub polygon_mode_back: PolygonMode,
    /// Polygon smooth enable.
    pub polygon_smooth_enable: Boolean32,
    /// Reserved (2 words).
    pub reserved_db8: [u32; 2],
    /// Depth bias state.
    pub depth_bias_state: DepthBiasState,
    /// Patch vertices.
    pub patch_vertices: i32,
    /// Blend microcode enable.
    pub blend_ucode_enable: BlendUcodeEnable,
    /// Blend microcode size.
    pub blend_ucode_size: u32,
    /// Reserved (2 words).
    pub reserved_dd8: [u32; 2],
    /// Texture barrier.
    pub texture_barrier: u32,
    /// Watchdog timer.
    pub watchdog_timer: u32,
    /// Primitive restart draw arrays.
    pub primitive_restart_draw_arrays: Boolean32,
    /// Reserved (1 word).
    pub reserved_dec: u32,
    /// Load blend microcode start.
    pub load_blend_ucode_start: u32,
    /// Load blend microcode instruction.
    pub load_blend_ucode_instruction: u32,
    /// Reserved (2 words).
    pub reserved_df8: [u32; 2],
    /// Scissor state (16 entries).
    pub scissor_state: [ScissorState; 16],
    /// Reserved (21 words).
    pub reserved_f00: [u32; 21],
    /// Stencil back masks.
    pub stencil_back_masks: StencilBackMasks,
    /// Reserved (5 words).
    pub reserved_f60: [u32; 5],
    /// Invalidate textures.
    pub invalidate_textures: u32,
    /// Reserved (1 word).
    pub reserved_f78: [u32; 1],
    /// Texture barrier tiled.
    pub texture_barrier_tiled: u32,
    /// Reserved (4 words).
    pub reserved_f80: [u32; 4],
    /// RT color mask shared.
    pub rt_color_mask_shared: Boolean32,
    /// Reserved (19 words).
    pub reserved_f94: [u32; 19],
    /// Render target depth-stencil state.
    pub rt_depth_stencil_state: RtDepthStencilState,
    /// Screen scissor state.
    pub screen_scissor_state: ScreenScissorState,
    /// Reserved (33 words).
    pub reserved_ffc: [u32; 33],
    /// Draw texture dst X.
    pub draw_texture_dst_x: i32,
    /// Draw texture dst Y.
    pub draw_texture_dst_y: i32,
    /// Draw texture dst width.
    pub draw_texture_dst_width: i32,
    /// Draw texture dst height.
    pub draw_texture_dst_height: i32,
    /// Draw texture du/dx.
    pub draw_texture_du_dx: i64,
    /// Draw texture dv/dy.
    pub draw_texture_dv_dy: i64,
    /// Draw texture sampler ID.
    pub draw_texture_sampler_id: i32,
    /// Draw texture texture ID.
    pub draw_texture_texture_id: i32,
    /// Draw texture src X.
    pub draw_texture_src_x: i32,
    /// Draw texture src Y.
    pub draw_texture_src_y: i32,
    /// Reserved (18 words).
    pub reserved_10b0: [u32; 18],
    /// Clear flags.
    pub clear_flags: u32,
    /// Reserved (20 words: `0x10fc..0x114c`).
    pub reserved_10fc: [u32; 20],
    /// Ampere mesh control (`NVC797_SET_MESH_CONTROL`, `0x114c`, bit 0 = enable).
    pub mesh_control: u32,
    /// Ampere mesh shader A (`NVC797_SET_MESH_SHADER_A`, `0x1150`: `topology/max_vertex/max_primitive`).
    pub mesh_shader_a: u32,
    /// Ampere mesh shader B (`NVC797_SET_MESH_SHADER_B`, `0x1154`: `shared_mem_lines/thread_count`).
    pub mesh_shader_b: u32,
    /// Ampere mesh init (task) shader (`NVC797_SET_MESH_INIT_SHADER`, `0x1158`).
    pub mesh_init_shader: u32,
    /// Reserved (1 word: `0x115c`).
    pub reserved_115c: u32,
    /// Vertex attribute state (32 entries).
    pub vertex_attrib_state: [VertexAttribState; 32],
    /// Reserved (13 words).
    pub reserved_11e0: [u32; 13],
    /// Draw vertex array begin/end instance first.
    pub draw_vertex_array_begin_end_instance_first: u32,
    /// Draw vertex array begin/end instance subsequent.
    pub draw_vertex_array_begin_end_instance_subsequent: u32,
    /// Render target control.
    pub rt_control: RtControl,
    /// Reserved (2 words).
    pub reserved_1220: [u32; 2],
    /// Render target depth-stencil size.
    pub rt_depth_stencil_size: Size3D,
    /// Sampler index.
    pub sampler_index: SamplerIndex,
    /// Reserved (37 words).
    pub reserved_1238: [u32; 37],
    /// Depth test enable.
    pub depth_test_enable: Boolean32,
    /// Reserved (4 words).
    pub reserved_12d0: [u32; 4],
    /// Alpha to coverage dither enable.
    pub alpha_to_coverage_dither_enable: Boolean32,
    /// Blend independent.
    pub blend_independent: Boolean32,
    /// Depth write enable.
    pub depth_write_enable: Boolean32,
    /// Alpha test enable.
    pub alpha_test_enable: Boolean32,
    /// Reserved (5 words).
    pub reserved_12f0: [u32; 5],
    /// VB element U8.
    pub vb_element_u8: u32,
    /// Reserved (1 word).
    pub reserved_1308: u32,
    /// Depth test function.
    pub depth_test_func: CompareOp,
    /// Alpha test reference.
    pub alpha_test_ref: f32,
    /// Alpha test function.
    pub alpha_test_func: CompareOp,
    /// Reserved (1 word).
    pub reserved_1318: u32,
    /// Blend constant color.
    pub blend_constant: ColorF,
    /// Reserved (4 words).
    pub reserved_132c: [u32; 4],
    /// Blend state common.
    pub blend_state_common: BlendStateCommon,
    /// Blend enable common.
    pub blend_enable_common: Boolean32,
    /// Blend enable per-target (8 entries).
    pub blend_enable: [Boolean32; 8],
    /// Stencil test state.
    pub stencil_test_state: StencilTestState,
    /// Reserved (3 words).
    pub reserved_13a0: [u32; 3],
    /// Y control.
    pub y_control: YControl,
    /// Line width smooth.
    pub line_width_smooth: f32,
    /// Line width aliased.
    pub line_width_aliased: f32,
    /// Reserved (27 words).
    pub reserved_13b8: [u32; 27],
    /// Invalidate sampler cache no WFI.
    pub invalidate_sampler_cache_no_wfi: u32,
    /// Invalidate texture header cache no WFI.
    pub invalidate_texture_header_cache_no_wfi: u32,
    /// Reserved (2 words).
    pub reserved_142c: [u32; 2],
    /// First vertex.
    pub first_vertex: u32,
    /// First instance.
    pub first_instance: u32,
    /// Reserved (17 words).
    pub reserved_143c: [u32; 17],
    /// Blend microcode constants (8 entries).
    pub blend_ucode_constants: [RgbHalf; 8],
    /// Reserved (4 words).
    pub reserved_1500: [u32; 4],
    /// Clip distance enable.
    pub clip_distance_enable: u32,
    /// Reserved (1 word).
    pub reserved_1514: u32,
    /// Point size.
    pub point_size: f32,
    /// Reserved (1 word).
    pub reserved_151c: u32,
    /// Point sprite enable.
    pub point_sprite_enable: Boolean32,
    /// Reserved (3 words).
    pub reserved_1524: [u32; 3],
    /// Reset counter.
    pub reset_counter: u32,
    /// Multisample enable.
    pub multisample_enable: Boolean32,
    /// Render target depth-stencil enable.
    pub rt_depth_stencil_enable: Boolean32,
    /// Multisample control.
    pub multisample_control: u32,
    /// Reserved (4 words).
    pub reserved_1540: [u32; 4],
    /// Render enable address.
    pub render_enable_address: GpuVa,
    /// Render enable condition.
    pub render_enable_condition: Condition,
    /// Sampler pool state.
    pub sampler_pool_state: PoolState,
    /// Reserved (1 word).
    pub reserved_1568: u32,
    /// Depth bias factor.
    pub depth_bias_factor: f32,
    /// Line smooth enable.
    pub line_smooth_enable: Boolean32,
    /// Texture pool state.
    pub texture_pool_state: PoolState,
    /// Reserved (5 words).
    pub reserved_1580: [u32; 5],
    /// Stencil back test state.
    pub stencil_back_test_state: StencilBackTestState,
    /// Reserved (5 words).
    pub reserved_15a8: [u32; 5],
    /// Depth bias units.
    pub depth_bias_units: f32,
    /// Reserved (3 words: 0x15c0, 0x15c4, 0x15c8).
    pub reserved_15c0: [u32; 3],
    /// Render target layer selection (`NVB197_SET_RENDER_TARGET_LAYER`, 0x15cc).
    ///
    /// Bits `0..16` select the fixed render target slice index; bit `16` is the
    /// control mode (`0` = register selects layer, `1` = shader `gl_Layer`
    /// selects layer).
    pub rt_layer: u32,
    /// Render target MSAA mode (`TextureMsaaMode`, placeholder u32).
    pub rt_msaa_mode: u32,
    /// Reserved (5 words).
    pub reserved_15d4: [u32; 5],
    /// VB element U32.
    pub vb_element_u32: u32,
    /// Reserved (1 word).
    pub reserved_15ec: u32,
    /// VB element U16.
    pub vb_element_u16: u32,
    /// Reserved (4 words).
    pub reserved_15f4: [u32; 4],
    /// Point coord replace.
    pub point_coord_replace: u32,
    /// Shader base address.
    pub shader_base_address: GpuVa,
    /// Reserved (1 word).
    pub reserved_1610: u32,
    /// Draw end.
    pub draw_end: u32,
    /// Draw begin.
    pub draw_begin: u32,
    /// Reserved (10 words).
    pub reserved_161c: [u32; 10],
    /// Primitive restart state.
    pub primitive_restart_state: PrimitiveRestartState,
    /// Reserved (19 words).
    pub reserved_164c: [u32; 19],
    /// Invalidate shader caches (no WFI), at the offset that the compute
    /// classes define (`NVB1C0_INVALIDATE_SHADER_CACHES_NO_WFI`, `0x1698`).
    pub invalidate_shader_caches_no_wfi: u32,
    /// Reserved (75 words).
    pub reserved_169c: [u32; 75],
    /// Index buffer state.
    pub index_buffer_state: IndexBufferState,
    /// Index buffer count.
    pub index_buffer_count: u32,
    /// Draw index buffer 32-bit begin/end instance first.
    pub draw_index_buffer_32_begin_end_instance_first: u32,
    /// Draw index buffer 16-bit begin/end instance first.
    pub draw_index_buffer_16_begin_end_instance_first: u32,
    /// Draw index buffer 8-bit begin/end instance first.
    pub draw_index_buffer_8_begin_end_instance_first: u32,
    /// Draw index buffer 32-bit begin/end instance subsequent.
    pub draw_index_buffer_32_begin_end_instance_subsequent: u32,
    /// Draw index buffer 16-bit begin/end instance subsequent.
    pub draw_index_buffer_16_begin_end_instance_subsequent: u32,
    /// Draw index buffer 8-bit begin/end instance subsequent.
    pub draw_index_buffer_8_begin_end_instance_subsequent: u32,
    /// Reserved (32 words).
    pub reserved_17fc: [u32; 32],
    /// Depth bias clamp.
    pub depth_bias_clamp: f32,
    /// Vertex buffer instanced (16 entries).
    pub vertex_buffer_instanced: [Boolean32; 16],
    /// Reserved (20 words).
    pub reserved_18c0: [u32; 20],
    /// Vertex program point size.
    pub vertex_program_point_size: Boolean32,
    /// Reserved (1 word).
    pub reserved_1914: u32,
    /// Face state.
    pub face_state: FaceState,
    /// Reserved (2 words).
    pub reserved_1924: [u32; 2],
    /// Viewport transform enable.
    pub viewport_transform_enable: u32,
    /// Reserved (3 words).
    pub reserved_1930: [u32; 3],
    /// View volume clip control.
    pub view_volume_clip_control: ViewVolumeClipControl,
    /// Reserved (2 words).
    pub reserved_1940: [u32; 2],
    /// Primitive type override enable.
    pub primitive_type_override_enable: Boolean32,
    /// Reserved (9 words).
    pub reserved_194c: [u32; 9],
    /// Primitive type override.
    pub primitive_type_override: PrimitiveTypeOverride,
    /// Reserved (19 words: `0x1974..0x19c0`).
    pub reserved_1974: [u32; 19],
    /// NVIDIA float blend option (`NVC797_SET_BLEND_FLOAT_OPTION`, `0x19c0`,
    /// bit 0 = `ZERO_TIMES_ANYTHING_IS_ZERO`).
    pub blend_float_option: u32,
    /// Logic op state.
    pub logic_op_state: LogicalOpState,
    /// Reserved (1 word).
    pub reserved_19cc: u32,
    /// Clear.
    pub clear: u32,
    /// Reserved (11 words).
    pub reserved_19d4: [u32; 11],
    /// Render target color mask (8 entries).
    pub rt_color_mask: [RtColorMask; 8],
    /// Reserved (56 words).
    pub reserved_1a20: [u32; 56],
    /// Semaphore address.
    pub semaphore_address: GpuVa,
    /// Semaphore payload.
    pub semaphore_payload: i32,
    /// Semaphore control.
    pub semaphore_control: u32,
    /// Reserved (60 words).
    pub reserved_1b10: [u32; 60],
    /// Vertex buffer state (16 entries).
    pub vertex_buffer_state: [VertexBufferState; 16],
    /// Reserved (64 words).
    pub reserved_1d00: [u32; 64],
    /// Blend state (8 entries).
    pub blend_state: [BlendState; 8],
    /// Vertex buffer end address (16 entries).
    pub vertex_buffer_end_address: [GpuVa; 16],
    /// Reserved (32 words).
    pub reserved_1f80: [u32; 32],
    /// Shader state (6 entries).
    pub shader_state: [ShaderState; 6],
    /// Reserved (96 words).
    pub reserved_2180: [u32; 96],
    /// Set falcon 00.
    pub set_falcon_00: u32,
    /// Set falcon 01.
    pub set_falcon_01: u32,
    /// Set falcon 02.
    pub set_falcon_02: u32,
    /// Set falcon 03.
    pub set_falcon_03: u32,
    /// Set falcon 04.
    pub set_falcon_04: u32,
    /// Set falcon 05.
    pub set_falcon_05: u32,
    /// Set falcon 06.
    pub set_falcon_06: u32,
    /// Set falcon 07.
    pub set_falcon_07: u32,
    /// Set falcon 08.
    pub set_falcon_08: u32,
    /// Set falcon 09.
    pub set_falcon_09: u32,
    /// Set falcon 10.
    pub set_falcon_10: u32,
    /// Set falcon 11.
    pub set_falcon_11: u32,
    /// Set falcon 12.
    pub set_falcon_12: u32,
    /// Set falcon 13.
    pub set_falcon_13: u32,
    /// Set falcon 14.
    pub set_falcon_14: u32,
    /// Set falcon 15.
    pub set_falcon_15: u32,
    /// Set falcon 16.
    pub set_falcon_16: u32,
    /// Set falcon 17.
    pub set_falcon_17: u32,
    /// Set falcon 18.
    pub set_falcon_18: u32,
    /// Set falcon 19.
    pub set_falcon_19: u32,
    /// Set falcon 20.
    pub set_falcon_20: u32,
    /// Set falcon 21.
    pub set_falcon_21: u32,
    /// Set falcon 22.
    pub set_falcon_22: u32,
    /// Set falcon 23.
    pub set_falcon_23: u32,
    /// Set falcon 24.
    pub set_falcon_24: u32,
    /// Set falcon 25.
    pub set_falcon_25: u32,
    /// Set falcon 26.
    pub set_falcon_26: u32,
    /// Set falcon 27.
    pub set_falcon_27: u32,
    /// Set falcon 28.
    pub set_falcon_28: u32,
    /// Set falcon 29.
    pub set_falcon_29: u32,
    /// Set falcon 30.
    pub set_falcon_30: u32,
    /// Set falcon 31.
    pub set_falcon_31: u32,
    /// Uniform buffer state.
    pub uniform_buffer_state: UniformBufferState,
    /// Uniform buffer update data (16 entries).
    pub uniform_buffer_update_data: [u32; 16],
    /// Reserved (16 words).
    pub reserved_23d0: [u32; 16],
    /// Uniform buffer bind vertex.
    pub uniform_buffer_bind_vertex: u32,
    /// Reserved (7 words).
    pub reserved_2414: [u32; 7],
    /// Uniform buffer bind tessellation control.
    pub uniform_buffer_bind_tess_control: u32,
    /// Reserved (7 words).
    pub reserved_2434: [u32; 7],
    /// Uniform buffer bind tessellation evaluation.
    pub uniform_buffer_bind_tess_evaluation: u32,
    /// Reserved (7 words).
    pub reserved_2454: [u32; 7],
    /// Uniform buffer bind geometry.
    pub uniform_buffer_bind_geometry: u32,
    /// Reserved (7 words).
    pub reserved_2474: [u32; 7],
    /// Uniform buffer bind fragment.
    pub uniform_buffer_bind_fragment: u32,
    /// Reserved (93 words).
    pub reserved_2494: [u32; 93],
    /// Texture buffer index.
    pub texture_buffer_index: u32,
    /// Reserved (125 words).
    pub reserved_260c: [u32; 125],
    /// Transform feedback varying locations (4 x 32 entries).
    pub tf_varying_locations: [[u32; 32]; 4],
    /// Reserved (640 words).
    pub reserved_2a00: [u32; 640],
    /// Set MME shadow scratch (256 entries).
    pub set_mme_shadow_scratch: [u32; 256],
}

impl ThreedClassState {
    // -- Object ID accessors --

    /// Class ID from `SetObject`.
    #[must_use]
    pub const fn set_object_class_id(&self) -> i32 {
        (self.set_object & 0xFFFF) as i32
    }

    /// Engine ID from `SetObject`.
    #[must_use]
    pub const fn set_object_engine_id(&self) -> i32 {
        ((self.set_object >> 16) & 0x1F) as i32
    }

    // -- Notify --

    /// Address upper from `SetNotifyA`.
    #[must_use]
    pub const fn set_notify_a_address_upper(&self) -> i32 {
        (self.set_notify_a & 0xFF) as i32
    }

    // -- Global render enable --

    /// Offset upper from `SetGlobalRenderEnableA`.
    #[must_use]
    pub const fn set_global_render_enable_a_offset_upper(&self) -> i32 {
        (self.set_global_render_enable_a & 0xFF) as i32
    }

    /// Mode from `SetGlobalRenderEnableC`.
    #[must_use]
    pub const fn set_global_render_enable_c_mode(&self) -> i32 {
        (self.set_global_render_enable_c & 0x7) as i32
    }

    // -- I2M accessors --

    /// Offset out upper value.
    #[must_use]
    pub const fn offset_out_upper_value(&self) -> i32 {
        (self.offset_out_upper & 0xFF) as i32
    }

    /// Destination block size width.
    #[must_use]
    pub const fn set_dst_block_size_width(&self) -> SetDstBlockSizeWidth {
        unsafe { core::mem::transmute((self.set_dst_block_size & 0xF) as u8) }
    }

    /// Destination block size height.
    #[must_use]
    pub const fn set_dst_block_size_height(&self) -> SetDstBlockSizeHeight {
        unsafe { core::mem::transmute(((self.set_dst_block_size >> 4) & 0xF) as u8) }
    }

    /// Destination block size depth.
    #[must_use]
    pub const fn set_dst_block_size_depth(&self) -> SetDstBlockSizeDepth {
        unsafe { core::mem::transmute(((self.set_dst_block_size >> 8) & 0xF) as u8) }
    }

    /// Destination origin bytes X value.
    #[must_use]
    pub const fn set_dst_origin_bytes_x_v(&self) -> i32 {
        (self.set_dst_origin_bytes_x & 0xFFFFF) as i32
    }

    /// Destination origin samples Y value.
    #[must_use]
    pub const fn set_dst_origin_samples_y_v(&self) -> i32 {
        (self.set_dst_origin_samples_y & 0xFFFF) as i32
    }

    // -- Launch DMA accessors --

    /// Launch DMA destination memory layout.
    #[must_use]
    pub const fn launch_dma_dst_memory_layout(&self) -> LaunchDmaDstMemoryLayout {
        unsafe { core::mem::transmute((self.launch_dma & 0x1) as u8) }
    }

    /// Launch DMA completion type.
    #[must_use]
    pub const fn launch_dma_completion_type(&self) -> LaunchDmaCompletionType {
        unsafe { core::mem::transmute(((self.launch_dma >> 4) & 0x3) as u8) }
    }

    /// Launch DMA interrupt type.
    #[must_use]
    pub const fn launch_dma_interrupt_type(&self) -> LaunchDmaInterruptType {
        unsafe { core::mem::transmute(((self.launch_dma >> 8) & 0x3) as u8) }
    }

    /// Launch DMA semaphore struct size.
    #[must_use]
    pub const fn launch_dma_semaphore_struct_size(&self) -> LaunchDmaSemaphoreStructSize {
        unsafe { core::mem::transmute(((self.launch_dma >> 12) & 0x1) as u8) }
    }

    /// Launch DMA reduction enable.
    #[must_use]
    pub const fn launch_dma_reduction_enable(&self) -> bool {
        (self.launch_dma & 0x2) != 0
    }

    /// Launch DMA reduction op.
    #[must_use]
    pub const fn launch_dma_reduction_op(&self) -> LaunchDmaReductionOp {
        unsafe { core::mem::transmute(((self.launch_dma >> 13) & 0x7) as u8) }
    }

    /// Launch DMA reduction format.
    #[must_use]
    pub const fn launch_dma_reduction_format(&self) -> LaunchDmaReductionFormat {
        unsafe { core::mem::transmute(((self.launch_dma >> 2) & 0x3) as u8) }
    }

    /// Launch DMA sysmembar disable.
    #[must_use]
    pub const fn launch_dma_sysmembar_disable(&self) -> bool {
        (self.launch_dma & 0x40) != 0
    }
}

impl IShadowState for ThreedClassState {
    const SHADOW_RAM_CONTROL_OFFSET: usize =
        core::mem::offset_of!(Self, set_mme_shadow_ram_control);
}

#[cfg(test)]
mod tests {
    use super::{GpuVa, ThreedClassState};
    use crate::engine::device_state_with_shadow::DeviceStateWithShadow;
    use core::mem;

    #[test]
    fn threed_class_state_size() {
        assert_eq!(mem::size_of::<ThreedClassState>(), 0x3800);
        assert_eq!(mem::offset_of!(ThreedClassState, vertex_buffer_size), 0x600);
        assert_eq!(mem::offset_of!(ThreedClassState, mesh_control), 0x114c);
        assert_eq!(mem::offset_of!(ThreedClassState, mesh_shader_a), 0x1150);
        assert_eq!(mem::offset_of!(ThreedClassState, mesh_shader_b), 0x1154);
        assert_eq!(mem::offset_of!(ThreedClassState, mesh_init_shader), 0x1158);
        assert_eq!(mem::offset_of!(ThreedClassState, rt_layer), 0x15cc);
        assert_eq!(mem::offset_of!(ThreedClassState, rt_msaa_mode), 0x15d0);
        assert_eq!(
            mem::offset_of!(ThreedClassState, blend_float_option),
            0x19c0
        );
        assert_eq!(mem::offset_of!(ThreedClassState, wait_for_idle), 0x110);
        assert_eq!(
            mem::offset_of!(ThreedClassState, invalidate_shader_caches),
            0x21c
        );
        assert_eq!(
            mem::offset_of!(ThreedClassState, threed_invalidate_shader_caches_no_wfi),
            0xda4
        );
        assert_eq!(
            mem::offset_of!(ThreedClassState, invalidate_shader_caches_no_wfi),
            0x1698
        );
    }

    /// `ThreedClassState` contains Rust `enum` register fields with no valid
    /// zero discriminant (e.g. `PrimitiveTypeOverride`), so it can only live in
    /// a register file backed by raw zeroed bytes -- never as a materialized
    /// `T` value. This proves `DeviceStateWithShadow<ThreedClassState>` can be
    /// constructed soundly and that the semaphore registers (the module-162
    /// fence path: `SemaphoreControl` write -> report reads
    /// `SemaphoreAddress`/`SemaphorePayload`) round-trip through it.
    #[test]
    fn threed_state_with_shadow_round_trips_semaphore_registers() {
        let mut state = DeviceStateWithShadow::<ThreedClassState>::new();

        let addr_off = mem::offset_of!(ThreedClassState, semaphore_address);
        let payload_off = mem::offset_of!(ThreedClassState, semaphore_payload);
        let control_off = mem::offset_of!(ThreedClassState, semaphore_control);

        // Registers start zero-initialized (matching the C# `int[]` backing).
        assert_eq!(state.field::<GpuVa>(addr_off), GpuVa { high: 0, low: 0 });
        assert_eq!(state.field::<i32>(payload_off), 0);

        // `SemaphoreAddress` is a `GpuVa` spanning two 32-bit registers.
        let addr_reg = i32::try_from(addr_off).unwrap();
        state.write(addr_reg, 0xAABB_CCDDu32 as i32); // high
        state.write(addr_reg + 4, 0x1122_3344u32 as i32); // low
        state.write(i32::try_from(payload_off).unwrap(), 0x5566_7788u32 as i32);
        state.write(i32::try_from(control_off).unwrap(), 0x1);

        assert_eq!(
            state.field::<GpuVa>(addr_off),
            GpuVa {
                high: 0xAABB_CCDD,
                low: 0x1122_3344,
            }
        );
        assert_eq!(state.field::<GpuVa>(addr_off).pack(), 0xAABB_CCDD_1122_3344);
        assert_eq!(state.field::<i32>(payload_off), 0x5566_7788u32 as i32);
        assert_eq!(state.read(i32::try_from(control_off).unwrap()), 0x1);
    }
}
