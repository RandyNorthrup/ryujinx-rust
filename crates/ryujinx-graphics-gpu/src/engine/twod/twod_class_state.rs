// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! 2D class register state.
//!
//! Auto-generated from NVIDIA official Maxwell definitions.

use super::twod_class_state_enums::{
    MmeDmaReductionReductionFormat, MmeDmaReductionReductionOp, MmeDmaReductionReductionSize,
    NotifyType, RenderSolidPrimModeV, SetColorKeyFormatV, SetDstBlockSizeDepth,
    SetDstBlockSizeHeight, SetDstFormatV, SetDstMemoryLayoutV, SetMmeDataFifoConfigFifoSize,
    SetMonochromePatternColorFormatV, SetMonochromePatternFormatV, SetNumProcessingClustersV,
    SetOperationV, SetPatternSelectV, SetPixelsFromCpuColorFormatV, SetPixelsFromCpuDataTypeV,
    SetPixelsFromCpuIndexFormatV, SetPixelsFromCpuMonoFormatV, SetPixelsFromCpuMonoOpacityV,
    SetPixelsFromCpuWrapV, SetPixelsFromMemoryBlockShapeV, SetPixelsFromMemoryDirectionHorizontal,
    SetPixelsFromMemoryDirectionVertical, SetPixelsFromMemorySampleModeFilter,
    SetPixelsFromMemorySampleModeOrigin, SetPixelsFromMemorySectorPromotionV,
    SetRenderEnableOverrideMode, SetRenderSolidPrimColorFormatV, SetSrcBlockSizeDepth,
    SetSrcBlockSizeHeight, SetSrcFormatV, SetSrcMemoryLayoutV, TwodInvalidateTextureDataCacheV,
};
use crate::engine::SetMmeShadowRamControlMode;
use crate::engine::shadow_state::IShadowState;
use crate::engine::twod::TwodTexture;
use crate::engine::types::{Boolean32, ColorFormat, GpuVa, MemoryLayout};

/// Render solid primitive point coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct RenderSolidPrimPoint {
    /// X coordinate.
    pub set_x: u32,
    /// Y coordinate.
    pub y: u32,
}

/// 2D class state.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct TwodClassState {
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
    /// Reserved (3 words).
    pub reserved_144: [u32; 3],
    /// Set instrumentation method header.
    pub set_instrumentation_method_header: u32,
    /// Set instrumentation method data.
    pub set_instrumentation_method_data: u32,
    /// Reserved (37 words).
    pub reserved_158: [u32; 37],
    /// Set MME switch state.
    pub set_mme_switch_state: u32,
    /// Reserved (4 words).
    pub reserved_1f0: [u32; 4],
    /// Set destination format.
    pub set_dst_format: u32,
    /// Set destination memory layout.
    pub set_dst_memory_layout: u32,
    /// Set destination block size.
    pub set_dst_block_size: u32,
    /// Set destination depth.
    pub set_dst_depth: u32,
    /// Set destination layer.
    pub set_dst_layer: u32,
    /// Set destination pitch.
    pub set_dst_pitch: u32,
    /// Set destination width.
    pub set_dst_width: u32,
    /// Set destination height.
    pub set_dst_height: u32,
    /// Set destination offset upper.
    pub set_dst_offset_upper: u32,
    /// Set destination offset lower.
    pub set_dst_offset_lower: u32,
    /// Flush and invalidate ROP mini cache.
    pub flush_and_invalidate_rop_mini_cache: u32,
    /// Spare no-op 06.
    pub set_spare_noop_06: u32,
    /// Set source format.
    pub set_src_format: u32,
    /// Set source memory layout.
    pub set_src_memory_layout: u32,
    /// Set source block size.
    pub set_src_block_size: u32,
    /// Set source depth.
    pub set_src_depth: u32,
    /// Invalidate texture data cache.
    pub twod_invalidate_texture_data_cache: u32,
    /// Set source pitch.
    pub set_src_pitch: u32,
    /// Set source width.
    pub set_src_width: u32,
    /// Set source height.
    pub set_src_height: u32,
    /// Set source offset upper.
    pub set_src_offset_upper: u32,
    /// Set source offset lower.
    pub set_src_offset_lower: u32,
    /// Pixels from memory sector promotion.
    pub set_pixels_from_memory_sector_promotion: u32,
    /// Spare no-op 12.
    pub set_spare_noop_12: u32,
    /// Set number of processing clusters.
    pub set_num_processing_clusters: u32,
    /// Set render enable A.
    pub set_render_enable_a: u32,
    /// Set render enable B.
    pub set_render_enable_b: u32,
    /// Set render enable C.
    pub set_render_enable_c: u32,
    /// Spare no-op 08.
    pub set_spare_noop_08: u32,
    /// Spare no-op 01.
    pub set_spare_noop_01: u32,
    /// Spare no-op 11.
    pub set_spare_noop_11: u32,
    /// Spare no-op 07.
    pub set_spare_noop_07: u32,
    /// Set clip X0.
    pub set_clip_x0: u32,
    /// Set clip Y0.
    pub set_clip_y0: u32,
    /// Set clip width.
    pub set_clip_width: u32,
    /// Set clip height.
    pub set_clip_height: u32,
    /// Set clip enable.
    pub set_clip_enable: u32,
    /// Set color key format.
    pub set_color_key_format: u32,
    /// Set color key.
    pub set_color_key: u32,
    /// Set color key enable.
    pub set_color_key_enable: u32,
    /// Set ROP.
    pub set_rop: u32,
    /// Set beta1.
    pub set_beta1: u32,
    /// Set beta4.
    pub set_beta4: u32,
    /// Set operation.
    pub set_operation: u32,
    /// Set pattern offset.
    pub set_pattern_offset: u32,
    /// Set pattern select.
    pub set_pattern_select: u32,
    /// Set destination color render to zeta surface.
    pub set_dst_color_render_to_zeta_surface: u32,
    /// Spare no-op 04.
    pub set_spare_noop_04: u32,
    /// Spare no-op 15.
    pub set_spare_noop_15: u32,
    /// Spare no-op 13.
    pub set_spare_noop_13: u32,
    /// Spare no-op 03.
    pub set_spare_noop_03: u32,
    /// Spare no-op 14.
    pub set_spare_noop_14: u32,
    /// Spare no-op 02.
    pub set_spare_noop_02: u32,
    /// Set compression.
    pub set_compression: u32,
    /// Spare no-op 09.
    pub set_spare_noop_09: u32,
    /// Set render enable override.
    pub set_render_enable_override: u32,
    /// Set pixels from memory direction.
    pub set_pixels_from_memory_direction: u32,
    /// Spare no-op 10.
    pub set_spare_noop_10: u32,
    /// Set monochrome pattern color format.
    pub set_monochrome_pattern_color_format: u32,
    /// Set monochrome pattern format.
    pub set_monochrome_pattern_format: u32,
    /// Set monochrome pattern color 0.
    pub set_monochrome_pattern_color0: u32,
    /// Set monochrome pattern color 1.
    pub set_monochrome_pattern_color1: u32,
    /// Set monochrome pattern 0.
    pub set_monochrome_pattern0: u32,
    /// Set monochrome pattern 1.
    pub set_monochrome_pattern1: u32,
    /// Color pattern X8R8G8B8 (64 words).
    pub color_pattern_x8r8g8b8: [u32; 64],
    /// Color pattern R5G6B5 (32 words).
    pub color_pattern_r5g6b5: [u32; 32],
    /// Color pattern X1R5G5B5 (32 words).
    pub color_pattern_x1r5g5b5: [u32; 32],
    /// Color pattern Y8 (16 words).
    pub color_pattern_y8: [u32; 16],
    /// Set render solid prim color 0.
    pub set_render_solid_prim_color0: u32,
    /// Set render solid prim color 1.
    pub set_render_solid_prim_color1: u32,
    /// Set render solid prim color 2.
    pub set_render_solid_prim_color2: u32,
    /// Set render solid prim color 3.
    pub set_render_solid_prim_color3: u32,
    /// Set MME mem address A.
    pub set_mme_mem_address_a: u32,
    /// Set MME mem address B.
    pub set_mme_mem_address_b: u32,
    /// Set MME data RAM address.
    pub set_mme_data_ram_address: u32,
    /// MME DMA read.
    pub mme_dma_read: u32,
    /// MME DMA read `FIFOed`.
    pub mme_dma_read_fifoed: u32,
    /// MME DMA write.
    pub mme_dma_write: u32,
    /// MME DMA reduction.
    pub mme_dma_reduction: u32,
    /// MME DMA sysmembar.
    pub mme_dma_sysmembar: u32,
    /// MME DMA sync.
    pub mme_dma_sync: u32,
    /// Set MME data FIFO config.
    pub set_mme_data_fifo_config: u32,
    /// Reserved (2 words).
    pub reserved_578: [u32; 2],
    /// Render solid prim mode.
    pub render_solid_prim_mode: u32,
    /// Set render solid prim color format.
    pub set_render_solid_prim_color_format: u32,
    /// Set render solid prim color.
    pub set_render_solid_prim_color: u32,
    /// Set render solid line tie-break bits.
    pub set_render_solid_line_tie_break_bits: u32,
    /// Reserved (20 words).
    pub reserved_590: [u32; 20],
    /// Render solid prim point XY.
    pub render_solid_prim_point_xy: u32,
    /// Reserved (7 words).
    pub reserved_5e4: [u32; 7],
    /// Render solid prim point array (64 entries).
    pub render_solid_prim_point: [RenderSolidPrimPoint; 64],
    /// Set pixels from CPU data type.
    pub set_pixels_from_cpu_data_type: u32,
    /// Set pixels from CPU color format.
    pub set_pixels_from_cpu_color_format: u32,
    /// Set pixels from CPU index format.
    pub set_pixels_from_cpu_index_format: u32,
    /// Set pixels from CPU mono format.
    pub set_pixels_from_cpu_mono_format: u32,
    /// Set pixels from CPU wrap.
    pub set_pixels_from_cpu_wrap: u32,
    /// Set pixels from CPU color 0.
    pub set_pixels_from_cpu_color0: u32,
    /// Set pixels from CPU color 1.
    pub set_pixels_from_cpu_color1: u32,
    /// Set pixels from CPU mono opacity.
    pub set_pixels_from_cpu_mono_opacity: u32,
    /// Reserved (6 words).
    pub reserved_820: [u32; 6],
    /// Set pixels from CPU src width.
    pub set_pixels_from_cpu_src_width: u32,
    /// Set pixels from CPU src height.
    pub set_pixels_from_cpu_src_height: u32,
    /// Set pixels from CPU dx/du frac.
    pub set_pixels_from_cpu_dx_du_frac: u32,
    /// Set pixels from CPU dx/du int.
    pub set_pixels_from_cpu_dx_du_int: u32,
    /// Set pixels from CPU dy/dv frac.
    pub set_pixels_from_cpu_dy_dv_frac: u32,
    /// Set pixels from CPU dy/dv int.
    pub set_pixels_from_cpu_dy_dv_int: u32,
    /// Set pixels from CPU dst X0 frac.
    pub set_pixels_from_cpu_dst_x0_frac: u32,
    /// Set pixels from CPU dst X0 int.
    pub set_pixels_from_cpu_dst_x0_int: u32,
    /// Set pixels from CPU dst Y0 frac.
    pub set_pixels_from_cpu_dst_y0_frac: u32,
    /// Set pixels from CPU dst Y0 int.
    pub set_pixels_from_cpu_dst_y0_int: u32,
    /// Pixels from CPU data.
    pub pixels_from_cpu_data: u32,
    /// Reserved (3 words).
    pub reserved_864: [u32; 3],
    /// Set big endian control.
    pub set_big_endian_control: u32,
    /// Reserved (3 words).
    pub reserved_874: [u32; 3],
    /// Set pixels from memory block shape.
    pub set_pixels_from_memory_block_shape: u32,
    /// Set pixels from memory corral size.
    pub set_pixels_from_memory_corral_size: u32,
    /// Set pixels from memory safe overlap.
    pub set_pixels_from_memory_safe_overlap: u32,
    /// Set pixels from memory sample mode.
    pub set_pixels_from_memory_sample_mode: u32,
    /// Reserved (8 words).
    pub reserved_890: [u32; 8],
    /// Set pixels from memory dst X0.
    pub set_pixels_from_memory_dst_x0: u32,
    /// Set pixels from memory dst Y0.
    pub set_pixels_from_memory_dst_y0: u32,
    /// Set pixels from memory dst width.
    pub set_pixels_from_memory_dst_width: u32,
    /// Set pixels from memory dst height.
    pub set_pixels_from_memory_dst_height: u32,
    /// Set pixels from memory du/dx frac.
    pub set_pixels_from_memory_du_dx_frac: u32,
    /// Set pixels from memory du/dx int.
    pub set_pixels_from_memory_du_dx_int: u32,
    /// Set pixels from memory dv/dy frac.
    pub set_pixels_from_memory_dv_dy_frac: u32,
    /// Set pixels from memory dv/dy int.
    pub set_pixels_from_memory_dv_dy_int: u32,
    /// Set pixels from memory src X0 frac.
    pub set_pixels_from_memory_src_x0_frac: u32,
    /// Set pixels from memory src X0 int.
    pub set_pixels_from_memory_src_x0_int: u32,
    /// Set pixels from memory src Y0 frac.
    pub set_pixels_from_memory_src_y0_frac: u32,
    /// Pixels from memory src Y0 int.
    pub pixels_from_memory_src_y0_int: u32,
    /// Set falcon 00..31.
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
    /// Reserved (291 words).
    pub reserved_960: [u32; 291],
    /// MME DMA write method barrier.
    pub mme_dma_write_method_barrier: u32,
    /// Reserved (2436 words).
    pub reserved_df0: [u32; 2436],
    /// MME shadow scratch registers (256 words).
    pub set_mme_shadow_scratch: [u32; 256],
}

impl Default for TwodClassState {
    fn default() -> Self {
        // SAFETY: every field is a `u32`, `[u32; N]`, or a POD struct of `u32`s
        // (`RenderSolidPrimPoint`), so an all-zero bit pattern is a valid value.
        unsafe { core::mem::zeroed() }
    }
}

// SAFETY: every field of `TwodClassState` is a `u32`, `[u32; N]`, or a POD struct
// of `u32`s, none of which has an invalid bit pattern, so the whole struct is
// valid for any byte contents the guest may write into the register file.
unsafe impl ryujinx_graphics_device::RegisterField for TwodClassState {}

impl TwodClassState {
    /// Reconstructs the destination [`TwodTexture`] copy descriptor from the
    /// `SetDst*` register block.
    ///
    /// Mirrors the C# `Unsafe.As<uint, TwodTexture>(ref _state.State.SetDstFormat)`
    /// reinterpret, but builds the descriptor field-by-field from the named
    /// registers (the layouts coincide) and *validates* the colour format rather
    /// than transmuting it -- an unknown format code yields `None`.
    #[must_use]
    pub fn dst_texture(&self) -> Option<TwodTexture> {
        Some(TwodTexture {
            format: ColorFormat::try_from(self.set_dst_format).ok()?,
            linear_layout: Boolean32::new(self.set_dst_memory_layout),
            memory_layout: MemoryLayout {
                packed: self.set_dst_block_size,
            },
            depth: self.set_dst_depth as i32,
            layer: self.set_dst_layer as i32,
            stride: self.set_dst_pitch as i32,
            width: self.set_dst_width as i32,
            height: self.set_dst_height as i32,
            address: GpuVa {
                high: self.set_dst_offset_upper,
                low: self.set_dst_offset_lower,
            },
        })
    }

    /// Reconstructs the source [`TwodTexture`] copy descriptor from the `SetSrc*`
    /// register block (mirrors C# `Unsafe.As<uint, TwodTexture>(ref SetSrcFormat)`).
    ///
    /// The register at the `Layer` field's offset is the source block's
    /// `TwodInvalidateTextureDataCache` (the source block has no layer register);
    /// reproducing the raw reinterpret faithfully it lands in `layer`, which the
    /// blit does not consume.
    #[must_use]
    pub fn src_texture(&self) -> Option<TwodTexture> {
        Some(TwodTexture {
            format: ColorFormat::try_from(self.set_src_format).ok()?,
            linear_layout: Boolean32::new(self.set_src_memory_layout),
            memory_layout: MemoryLayout {
                packed: self.set_src_block_size,
            },
            depth: self.set_src_depth as i32,
            layer: self.twod_invalidate_texture_data_cache as i32,
            stride: self.set_src_pitch as i32,
            width: self.set_src_width as i32,
            height: self.set_src_height as i32,
            address: GpuVa {
                high: self.set_src_offset_upper,
                low: self.set_src_offset_lower,
            },
        })
    }

    // -- SetObject --

    /// Object class ID (bits 15:0).
    #[must_use]
    pub const fn set_object_class_id(&self) -> i32 {
        (self.set_object & 0xFFFF) as i32
    }

    /// Object engine ID (bits 20:16).
    #[must_use]
    pub const fn set_object_engine_id(&self) -> i32 {
        ((self.set_object >> 16) & 0x1F) as i32
    }

    // -- Notify --

    /// Set notify A address upper (bits 24:0).
    #[must_use]
    pub const fn set_notify_a_address_upper(&self) -> i32 {
        (self.set_notify_a & 0x1FF_FFFF) as i32
    }

    /// Notify type.
    ///
    /// Mirrors C# `NotifyType => (NotifyType)(Notify)`, which reinterprets the
    /// whole `Notify` register: only the exact value `1` requests a wakeup, so
    /// any other value (including `0`) is a plain write. Decoded with a total
    /// `match` rather than transmuting the low byte into this two-variant
    /// `#[repr(u8)]` enum -- the raw register can hold any value, and
    /// transmuting an out-of-range discriminant would be undefined behaviour.
    #[must_use]
    pub const fn notify_type(&self) -> NotifyType {
        match self.notify {
            1 => NotifyType::WriteThenAwaken,
            _ => NotifyType::WriteOnly,
        }
    }

    // -- Shadow RAM control --

    /// MME shadow RAM control mode (bits 1:0).
    #[must_use]
    pub const fn set_mme_shadow_ram_control_mode_value(&self) -> SetMmeShadowRamControlMode {
        unsafe { core::mem::transmute(self.set_mme_shadow_ram_control & 0x3) }
    }

    // -- Render enable --

    /// Set global render enable A offset upper (bits 7:0).
    #[must_use]
    pub const fn set_global_render_enable_a_offset_upper(&self) -> i32 {
        (self.set_global_render_enable_a & 0xFF) as i32
    }

    /// Set global render enable C mode (bits 2:0).
    #[must_use]
    pub const fn set_global_render_enable_c_mode(&self) -> i32 {
        (self.set_global_render_enable_c & 0x7) as i32
    }

    // -- MME switch state --

    /// Set MME switch state valid (bit 0).
    #[must_use]
    pub const fn set_mme_switch_state_valid(&self) -> bool {
        (self.set_mme_switch_state & 0x1) != 0
    }

    /// Set MME switch state save macro (bits 11:4).
    #[must_use]
    pub const fn set_mme_switch_state_save_macro(&self) -> i32 {
        ((self.set_mme_switch_state >> 4) & 0xFF) as i32
    }

    /// Set MME switch state restore macro (bits 19:12).
    #[must_use]
    pub const fn set_mme_switch_state_restore_macro(&self) -> i32 {
        ((self.set_mme_switch_state >> 12) & 0xFF) as i32
    }

    // -- Destination --

    /// Set destination format V (bits 7:0).
    #[must_use]
    pub const fn set_dst_format_v(&self) -> SetDstFormatV {
        unsafe { core::mem::transmute((self.set_dst_format & 0xFF) as u16) }
    }

    /// Set destination memory layout V (bit 0).
    #[must_use]
    pub const fn set_dst_memory_layout_v(&self) -> SetDstMemoryLayoutV {
        unsafe { core::mem::transmute((self.set_dst_memory_layout & 0x1) as u8) }
    }

    /// Set destination block size height (bits 6:4).
    #[must_use]
    pub const fn set_dst_block_size_height(&self) -> SetDstBlockSizeHeight {
        unsafe { core::mem::transmute(((self.set_dst_block_size >> 4) & 0x7) as u8) }
    }

    /// Set destination block size depth (bits 10:8).
    #[must_use]
    pub const fn set_dst_block_size_depth(&self) -> SetDstBlockSizeDepth {
        unsafe { core::mem::transmute(((self.set_dst_block_size >> 8) & 0x7) as u8) }
    }

    /// Set destination offset upper V (bits 7:0).
    #[must_use]
    pub const fn set_dst_offset_upper_v(&self) -> i32 {
        (self.set_dst_offset_upper & 0xFF) as i32
    }

    /// Flush and invalidate ROP mini cache V (bit 0).
    #[must_use]
    pub const fn flush_and_invalidate_rop_mini_cache_v(&self) -> bool {
        (self.flush_and_invalidate_rop_mini_cache & 0x1) != 0
    }

    // -- Source --

    /// Set source format V (bits 7:0).
    #[must_use]
    pub const fn set_src_format_v(&self) -> SetSrcFormatV {
        unsafe { core::mem::transmute((self.set_src_format & 0xFF) as u16) }
    }

    /// Set source memory layout V (bit 0).
    #[must_use]
    pub const fn set_src_memory_layout_v(&self) -> SetSrcMemoryLayoutV {
        unsafe { core::mem::transmute((self.set_src_memory_layout & 0x1) as u8) }
    }

    /// Set source block size height (bits 6:4).
    #[must_use]
    pub const fn set_src_block_size_height(&self) -> SetSrcBlockSizeHeight {
        unsafe { core::mem::transmute(((self.set_src_block_size >> 4) & 0x7) as u8) }
    }

    /// Set source block size depth (bits 10:8).
    #[must_use]
    pub const fn set_src_block_size_depth(&self) -> SetSrcBlockSizeDepth {
        unsafe { core::mem::transmute(((self.set_src_block_size >> 8) & 0x7) as u8) }
    }

    /// Invalidate texture data cache V (bits 1:0).
    #[must_use]
    pub const fn twod_invalidate_texture_data_cache_v(&self) -> TwodInvalidateTextureDataCacheV {
        unsafe { core::mem::transmute((self.twod_invalidate_texture_data_cache & 0x3) as u8) }
    }

    /// Set source offset upper V (bits 7:0).
    #[must_use]
    pub const fn set_src_offset_upper_v(&self) -> i32 {
        (self.set_src_offset_upper & 0xFF) as i32
    }

    // -- Pixels from memory sector promotion --

    /// Pixels from memory sector promotion V (bits 1:0).
    #[must_use]
    pub const fn set_pixels_from_memory_sector_promotion_v(
        &self,
    ) -> SetPixelsFromMemorySectorPromotionV {
        unsafe { core::mem::transmute((self.set_pixels_from_memory_sector_promotion & 0x3) as u8) }
    }

    // -- Num processing clusters --

    /// Number of processing clusters V (bit 0).
    #[must_use]
    pub const fn set_num_processing_clusters_v(&self) -> SetNumProcessingClustersV {
        unsafe { core::mem::transmute((self.set_num_processing_clusters & 0x1) as u8) }
    }

    // -- Render enable --

    /// Set render enable A offset upper (bits 7:0).
    #[must_use]
    pub const fn set_render_enable_a_offset_upper(&self) -> i32 {
        (self.set_render_enable_a & 0xFF) as i32
    }

    /// Set render enable C mode (bits 2:0).
    #[must_use]
    pub const fn set_render_enable_c_mode(&self) -> i32 {
        (self.set_render_enable_c & 0x7) as i32
    }

    // -- Clip --

    /// Set clip enable V (bit 0).
    #[must_use]
    pub const fn set_clip_enable_v(&self) -> bool {
        (self.set_clip_enable & 0x1) != 0
    }

    // -- Color key --

    /// Set color key format V (bits 2:0).
    #[must_use]
    pub const fn set_color_key_format_v(&self) -> SetColorKeyFormatV {
        unsafe { core::mem::transmute((self.set_color_key_format & 0x7) as u8) }
    }

    /// Set color key enable V (bit 0).
    #[must_use]
    pub const fn set_color_key_enable_v(&self) -> bool {
        (self.set_color_key_enable & 0x1) != 0
    }

    // -- ROP --

    /// Set ROP V (bits 7:0).
    #[must_use]
    pub const fn set_rop_v(&self) -> i32 {
        (self.set_rop & 0xFF) as i32
    }

    // -- Beta4 --

    /// Set beta4 B (bits 7:0).
    #[must_use]
    pub const fn set_beta4_b(&self) -> i32 {
        (self.set_beta4 & 0xFF) as i32
    }

    /// Set beta4 G (bits 15:8).
    #[must_use]
    pub const fn set_beta4_g(&self) -> i32 {
        ((self.set_beta4 >> 8) & 0xFF) as i32
    }

    /// Set beta4 R (bits 23:16).
    #[must_use]
    pub const fn set_beta4_r(&self) -> i32 {
        ((self.set_beta4 >> 16) & 0xFF) as i32
    }

    /// Set beta4 A (bits 31:24).
    #[must_use]
    pub const fn set_beta4_a(&self) -> i32 {
        ((self.set_beta4 >> 24) & 0xFF) as i32
    }

    // -- Operation --

    /// Set operation V (bits 2:0).
    #[must_use]
    pub const fn set_operation_v(&self) -> SetOperationV {
        unsafe { core::mem::transmute((self.set_operation & 0x7) as u8) }
    }

    // -- Pattern offset --

    /// Set pattern offset X (bits 5:0).
    #[must_use]
    pub const fn set_pattern_offset_x(&self) -> i32 {
        (self.set_pattern_offset & 0x3F) as i32
    }

    /// Set pattern offset Y (bits 13:8).
    #[must_use]
    pub const fn set_pattern_offset_y(&self) -> i32 {
        ((self.set_pattern_offset >> 8) & 0x3F) as i32
    }

    // -- Pattern select --

    /// Set pattern select V (bits 1:0).
    #[must_use]
    pub const fn set_pattern_select_v(&self) -> SetPatternSelectV {
        unsafe { core::mem::transmute((self.set_pattern_select & 0x3) as u8) }
    }

    // -- Dst color render to zeta --

    /// Set destination color render to zeta surface V (bit 0).
    #[must_use]
    pub const fn set_dst_color_render_to_zeta_surface_v(&self) -> bool {
        (self.set_dst_color_render_to_zeta_surface & 0x1) != 0
    }

    // -- Compression --

    /// Set compression enable (bit 0).
    #[must_use]
    pub const fn set_compression_enable(&self) -> bool {
        (self.set_compression & 0x1) != 0
    }

    // -- Render enable override --

    /// Set render enable override mode (bits 1:0).
    #[must_use]
    pub const fn set_render_enable_override_mode(&self) -> SetRenderEnableOverrideMode {
        unsafe { core::mem::transmute((self.set_render_enable_override & 0x3) as u8) }
    }

    // -- Pixels from memory direction --

    /// Pixels from memory direction horizontal (bits 1:0).
    #[must_use]
    pub const fn set_pixels_from_memory_direction_horizontal(
        &self,
    ) -> SetPixelsFromMemoryDirectionHorizontal {
        unsafe { core::mem::transmute((self.set_pixels_from_memory_direction & 0x3) as u8) }
    }

    /// Pixels from memory direction vertical (bits 5:4).
    #[must_use]
    pub const fn set_pixels_from_memory_direction_vertical(
        &self,
    ) -> SetPixelsFromMemoryDirectionVertical {
        unsafe { core::mem::transmute(((self.set_pixels_from_memory_direction >> 4) & 0x3) as u8) }
    }

    // -- Monochrome pattern --

    /// Set monochrome pattern color format V (bits 2:0).
    #[must_use]
    pub const fn set_monochrome_pattern_color_format_v(&self) -> SetMonochromePatternColorFormatV {
        unsafe { core::mem::transmute((self.set_monochrome_pattern_color_format & 0x7) as u8) }
    }

    /// Set monochrome pattern format V (bit 0).
    #[must_use]
    pub const fn set_monochrome_pattern_format_v(&self) -> SetMonochromePatternFormatV {
        unsafe { core::mem::transmute((self.set_monochrome_pattern_format & 0x1) as u8) }
    }

    // -- Color pattern indexed accessors --

    /// Color pattern X8R8G8B8 B0 (bits 7:0) for index `i`.
    #[must_use]
    pub const fn color_pattern_x8r8g8b8_b0(&self, i: usize) -> i32 {
        (self.color_pattern_x8r8g8b8[i] & 0xFF) as i32
    }

    /// Color pattern X8R8G8B8 G0 (bits 15:8) for index `i`.
    #[must_use]
    pub const fn color_pattern_x8r8g8b8_g0(&self, i: usize) -> i32 {
        ((self.color_pattern_x8r8g8b8[i] >> 8) & 0xFF) as i32
    }

    /// Color pattern X8R8G8B8 R0 (bits 23:16) for index `i`.
    #[must_use]
    pub const fn color_pattern_x8r8g8b8_r0(&self, i: usize) -> i32 {
        ((self.color_pattern_x8r8g8b8[i] >> 16) & 0xFF) as i32
    }

    /// Color pattern X8R8G8B8 Ignore0 (bits 31:24) for index `i`.
    #[must_use]
    pub const fn color_pattern_x8r8g8b8_ignore0(&self, i: usize) -> i32 {
        ((self.color_pattern_x8r8g8b8[i] >> 24) & 0xFF) as i32
    }

    /// Color pattern R5G6B5 B0 (bits 4:0) for index `i`.
    #[must_use]
    pub const fn color_pattern_r5g6b5_b0(&self, i: usize) -> i32 {
        (self.color_pattern_r5g6b5[i] & 0x1F) as i32
    }

    /// Color pattern R5G6B5 G0 (bits 10:5) for index `i`.
    #[must_use]
    pub const fn color_pattern_r5g6b5_g0(&self, i: usize) -> i32 {
        ((self.color_pattern_r5g6b5[i] >> 5) & 0x3F) as i32
    }

    /// Color pattern R5G6B5 R0 (bits 15:11) for index `i`.
    #[must_use]
    pub const fn color_pattern_r5g6b5_r0(&self, i: usize) -> i32 {
        ((self.color_pattern_r5g6b5[i] >> 11) & 0x1F) as i32
    }

    /// Color pattern R5G6B5 B1 (bits 20:16) for index `i`.
    #[must_use]
    pub const fn color_pattern_r5g6b5_b1(&self, i: usize) -> i32 {
        ((self.color_pattern_r5g6b5[i] >> 16) & 0x1F) as i32
    }

    /// Color pattern R5G6B5 G1 (bits 26:21) for index `i`.
    #[must_use]
    pub const fn color_pattern_r5g6b5_g1(&self, i: usize) -> i32 {
        ((self.color_pattern_r5g6b5[i] >> 21) & 0x3F) as i32
    }

    /// Color pattern R5G6B5 R1 (bits 31:27) for index `i`.
    #[must_use]
    pub const fn color_pattern_r5g6b5_r1(&self, i: usize) -> i32 {
        ((self.color_pattern_r5g6b5[i] >> 27) & 0x1F) as i32
    }

    /// Color pattern X1R5G5B5 B0 (bits 4:0) for index `i`.
    #[must_use]
    pub const fn color_pattern_x1r5g5b5_b0(&self, i: usize) -> i32 {
        (self.color_pattern_x1r5g5b5[i] & 0x1F) as i32
    }

    /// Color pattern X1R5G5B5 G0 (bits 9:5) for index `i`.
    #[must_use]
    pub const fn color_pattern_x1r5g5b5_g0(&self, i: usize) -> i32 {
        ((self.color_pattern_x1r5g5b5[i] >> 5) & 0x1F) as i32
    }

    /// Color pattern X1R5G5B5 R0 (bits 14:10) for index `i`.
    #[must_use]
    pub const fn color_pattern_x1r5g5b5_r0(&self, i: usize) -> i32 {
        ((self.color_pattern_x1r5g5b5[i] >> 10) & 0x1F) as i32
    }

    /// Color pattern X1R5G5B5 Ignore0 (bit 15) for index `i`.
    #[must_use]
    pub const fn color_pattern_x1r5g5b5_ignore0(&self, i: usize) -> bool {
        (self.color_pattern_x1r5g5b5[i] & 0x8000) != 0
    }

    /// Color pattern X1R5G5B5 B1 (bits 20:16) for index `i`.
    #[must_use]
    pub const fn color_pattern_x1r5g5b5_b1(&self, i: usize) -> i32 {
        ((self.color_pattern_x1r5g5b5[i] >> 16) & 0x1F) as i32
    }

    /// Color pattern X1R5G5B5 G1 (bits 25:21) for index `i`.
    #[must_use]
    pub const fn color_pattern_x1r5g5b5_g1(&self, i: usize) -> i32 {
        ((self.color_pattern_x1r5g5b5[i] >> 21) & 0x1F) as i32
    }

    /// Color pattern X1R5G5B5 R1 (bits 30:26) for index `i`.
    #[must_use]
    pub const fn color_pattern_x1r5g5b5_r1(&self, i: usize) -> i32 {
        ((self.color_pattern_x1r5g5b5[i] >> 26) & 0x1F) as i32
    }

    /// Color pattern X1R5G5B5 Ignore1 (bit 31) for index `i`.
    #[must_use]
    pub const fn color_pattern_x1r5g5b5_ignore1(&self, i: usize) -> bool {
        (self.color_pattern_x1r5g5b5[i] & 0x8000_0000) != 0
    }

    /// Color pattern Y8 Y0 (bits 7:0) for index `i`.
    #[must_use]
    pub const fn color_pattern_y8_y0(&self, i: usize) -> i32 {
        (self.color_pattern_y8[i] & 0xFF) as i32
    }

    /// Color pattern Y8 Y1 (bits 15:8) for index `i`.
    #[must_use]
    pub const fn color_pattern_y8_y1(&self, i: usize) -> i32 {
        ((self.color_pattern_y8[i] >> 8) & 0xFF) as i32
    }

    /// Color pattern Y8 Y2 (bits 23:16) for index `i`.
    #[must_use]
    pub const fn color_pattern_y8_y2(&self, i: usize) -> i32 {
        ((self.color_pattern_y8[i] >> 16) & 0xFF) as i32
    }

    /// Color pattern Y8 Y3 (bits 31:24) for index `i`.
    #[must_use]
    pub const fn color_pattern_y8_y3(&self, i: usize) -> i32 {
        ((self.color_pattern_y8[i] >> 24) & 0xFF) as i32
    }

    // -- MME mem address --

    /// Set MME mem address A upper (bits 24:0).
    #[must_use]
    pub const fn set_mme_mem_address_a_upper(&self) -> i32 {
        (self.set_mme_mem_address_a & 0x1FF_FFFF) as i32
    }

    // -- MME DMA reduction --

    /// MME DMA reduction op (bits 2:0).
    #[must_use]
    pub const fn mme_dma_reduction_reduction_op(&self) -> MmeDmaReductionReductionOp {
        unsafe { core::mem::transmute((self.mme_dma_reduction & 0x7) as u8) }
    }

    /// MME DMA reduction format (bits 5:4).
    #[must_use]
    pub const fn mme_dma_reduction_reduction_format(&self) -> MmeDmaReductionReductionFormat {
        unsafe { core::mem::transmute(((self.mme_dma_reduction >> 4) & 0x3) as u8) }
    }

    /// MME DMA reduction size (bit 8).
    #[must_use]
    pub const fn mme_dma_reduction_reduction_size(&self) -> MmeDmaReductionReductionSize {
        unsafe { core::mem::transmute(((self.mme_dma_reduction >> 8) & 0x1) as u8) }
    }

    // -- MME DMA sysmembar --

    /// MME DMA sysmembar V (bit 0).
    #[must_use]
    pub const fn mme_dma_sysmembar_v(&self) -> bool {
        (self.mme_dma_sysmembar & 0x1) != 0
    }

    // -- MME data FIFO config --

    /// Set MME data FIFO config size (bits 2:0).
    #[must_use]
    pub const fn set_mme_data_fifo_config_fifo_size(&self) -> SetMmeDataFifoConfigFifoSize {
        unsafe { core::mem::transmute((self.set_mme_data_fifo_config & 0x7) as u8) }
    }

    // -- Render solid prim --

    /// Render solid prim mode V (bits 2:0).
    #[must_use]
    pub const fn render_solid_prim_mode_v(&self) -> RenderSolidPrimModeV {
        unsafe { core::mem::transmute((self.render_solid_prim_mode & 0x7) as u8) }
    }

    /// Set render solid prim color format V (bits 7:0).
    #[must_use]
    pub const fn set_render_solid_prim_color_format_v(&self) -> SetRenderSolidPrimColorFormatV {
        unsafe { core::mem::transmute((self.set_render_solid_prim_color_format & 0xFF) as u16) }
    }

    // -- Render solid line tie break bits --

    /// Render solid line tie break bits: X-major X-inc Y-inc (bit 0).
    #[must_use]
    pub const fn set_render_solid_line_tie_break_bits_xmaj_xinc_yinc(&self) -> bool {
        (self.set_render_solid_line_tie_break_bits & 0x1) != 0
    }

    /// Render solid line tie break bits: X-major X-dec Y-inc (bit 4).
    #[must_use]
    pub const fn set_render_solid_line_tie_break_bits_xmaj_xdec_yinc(&self) -> bool {
        (self.set_render_solid_line_tie_break_bits & 0x10) != 0
    }

    /// Render solid line tie break bits: Y-major X-inc Y-inc (bit 8).
    #[must_use]
    pub const fn set_render_solid_line_tie_break_bits_ymaj_xinc_yinc(&self) -> bool {
        (self.set_render_solid_line_tie_break_bits & 0x100) != 0
    }

    /// Render solid line tie break bits: Y-major X-dec Y-inc (bit 12).
    #[must_use]
    pub const fn set_render_solid_line_tie_break_bits_ymaj_xdec_yinc(&self) -> bool {
        (self.set_render_solid_line_tie_break_bits & 0x1000) != 0
    }

    // -- Render solid prim point XY --

    /// Render solid prim point XY X (bits 15:0).
    #[must_use]
    pub const fn render_solid_prim_point_xy_x(&self) -> i32 {
        (self.render_solid_prim_point_xy & 0xFFFF) as i32
    }

    /// Render solid prim point XY Y (bits 31:16).
    #[must_use]
    pub const fn render_solid_prim_point_xy_y(&self) -> i32 {
        ((self.render_solid_prim_point_xy >> 16) & 0xFFFF) as i32
    }

    // -- Pixels from CPU --

    /// Pixels from CPU data type V (bit 0).
    #[must_use]
    pub const fn set_pixels_from_cpu_data_type_v(&self) -> SetPixelsFromCpuDataTypeV {
        unsafe { core::mem::transmute((self.set_pixels_from_cpu_data_type & 0x1) as u8) }
    }

    /// Pixels from CPU color format V (bits 7:0).
    #[must_use]
    pub const fn set_pixels_from_cpu_color_format_v(&self) -> SetPixelsFromCpuColorFormatV {
        unsafe { core::mem::transmute((self.set_pixels_from_cpu_color_format & 0xFF) as u16) }
    }

    /// Pixels from CPU index format V (bits 1:0).
    #[must_use]
    pub const fn set_pixels_from_cpu_index_format_v(&self) -> SetPixelsFromCpuIndexFormatV {
        unsafe { core::mem::transmute((self.set_pixels_from_cpu_index_format & 0x3) as u8) }
    }

    /// Pixels from CPU mono format V (bit 0).
    #[must_use]
    pub const fn set_pixels_from_cpu_mono_format_v(&self) -> SetPixelsFromCpuMonoFormatV {
        unsafe { core::mem::transmute((self.set_pixels_from_cpu_mono_format & 0x1) as u8) }
    }

    /// Pixels from CPU wrap V (bits 1:0).
    #[must_use]
    pub const fn set_pixels_from_cpu_wrap_v(&self) -> SetPixelsFromCpuWrapV {
        unsafe { core::mem::transmute((self.set_pixels_from_cpu_wrap & 0x3) as u8) }
    }

    /// Pixels from CPU mono opacity V (bit 0).
    #[must_use]
    pub const fn set_pixels_from_cpu_mono_opacity_v(&self) -> SetPixelsFromCpuMonoOpacityV {
        unsafe { core::mem::transmute((self.set_pixels_from_cpu_mono_opacity & 0x1) as u8) }
    }

    // -- Big endian control --

    /// Set big endian control X32 swap 1 (bit 0).
    #[must_use]
    pub const fn set_big_endian_control_x32_swap1(&self) -> bool {
        (self.set_big_endian_control & 0x1) != 0
    }

    /// Set big endian control X32 swap 4 (bit 1).
    #[must_use]
    pub const fn set_big_endian_control_x32_swap4(&self) -> bool {
        (self.set_big_endian_control & 0x2) != 0
    }

    /// Set big endian control X32 swap 8 (bit 2).
    #[must_use]
    pub const fn set_big_endian_control_x32_swap8(&self) -> bool {
        (self.set_big_endian_control & 0x4) != 0
    }

    /// Set big endian control X32 swap 16 (bit 3).
    #[must_use]
    pub const fn set_big_endian_control_x32_swap16(&self) -> bool {
        (self.set_big_endian_control & 0x8) != 0
    }

    /// Set big endian control X16 swap 1 (bit 4).
    #[must_use]
    pub const fn set_big_endian_control_x16_swap1(&self) -> bool {
        (self.set_big_endian_control & 0x10) != 0
    }

    /// Set big endian control X16 swap 4 (bit 5).
    #[must_use]
    pub const fn set_big_endian_control_x16_swap4(&self) -> bool {
        (self.set_big_endian_control & 0x20) != 0
    }

    /// Set big endian control X16 swap 8 (bit 6).
    #[must_use]
    pub const fn set_big_endian_control_x16_swap8(&self) -> bool {
        (self.set_big_endian_control & 0x40) != 0
    }

    /// Set big endian control X16 swap 16 (bit 7).
    #[must_use]
    pub const fn set_big_endian_control_x16_swap16(&self) -> bool {
        (self.set_big_endian_control & 0x80) != 0
    }

    /// Set big endian control X8 swap 1 (bit 8).
    #[must_use]
    pub const fn set_big_endian_control_x8_swap1(&self) -> bool {
        (self.set_big_endian_control & 0x100) != 0
    }

    /// Set big endian control X8 swap 4 (bit 9).
    #[must_use]
    pub const fn set_big_endian_control_x8_swap4(&self) -> bool {
        (self.set_big_endian_control & 0x200) != 0
    }

    /// Set big endian control X8 swap 8 (bit 10).
    #[must_use]
    pub const fn set_big_endian_control_x8_swap8(&self) -> bool {
        (self.set_big_endian_control & 0x400) != 0
    }

    /// Set big endian control X8 swap 16 (bit 11).
    #[must_use]
    pub const fn set_big_endian_control_x8_swap16(&self) -> bool {
        (self.set_big_endian_control & 0x800) != 0
    }

    /// Set big endian control I1X8 CGA6 swap 1 (bit 12).
    #[must_use]
    pub const fn set_big_endian_control_i1x8_cga6_swap1(&self) -> bool {
        (self.set_big_endian_control & 0x1000) != 0
    }

    /// Set big endian control I1X8 CGA6 swap 4 (bit 13).
    #[must_use]
    pub const fn set_big_endian_control_i1x8_cga6_swap4(&self) -> bool {
        (self.set_big_endian_control & 0x2000) != 0
    }

    /// Set big endian control I1X8 CGA6 swap 8 (bit 14).
    #[must_use]
    pub const fn set_big_endian_control_i1x8_cga6_swap8(&self) -> bool {
        (self.set_big_endian_control & 0x4000) != 0
    }

    /// Set big endian control I1X8 CGA6 swap 16 (bit 15).
    #[must_use]
    pub const fn set_big_endian_control_i1x8_cga6_swap16(&self) -> bool {
        (self.set_big_endian_control & 0x8000) != 0
    }

    /// Set big endian control I1X8 LE swap 1 (bit 16).
    #[must_use]
    pub const fn set_big_endian_control_i1x8_le_swap1(&self) -> bool {
        (self.set_big_endian_control & 0x1_0000) != 0
    }

    /// Set big endian control I1X8 LE swap 4 (bit 17).
    #[must_use]
    pub const fn set_big_endian_control_i1x8_le_swap4(&self) -> bool {
        (self.set_big_endian_control & 0x2_0000) != 0
    }

    /// Set big endian control I1X8 LE swap 8 (bit 18).
    #[must_use]
    pub const fn set_big_endian_control_i1x8_le_swap8(&self) -> bool {
        (self.set_big_endian_control & 0x4_0000) != 0
    }

    /// Set big endian control I1X8 LE swap 16 (bit 19).
    #[must_use]
    pub const fn set_big_endian_control_i1x8_le_swap16(&self) -> bool {
        (self.set_big_endian_control & 0x8_0000) != 0
    }

    /// Set big endian control I4 swap 1 (bit 20).
    #[must_use]
    pub const fn set_big_endian_control_i4_swap1(&self) -> bool {
        (self.set_big_endian_control & 0x10_0000) != 0
    }

    /// Set big endian control I4 swap 4 (bit 21).
    #[must_use]
    pub const fn set_big_endian_control_i4_swap4(&self) -> bool {
        (self.set_big_endian_control & 0x20_0000) != 0
    }

    /// Set big endian control I4 swap 8 (bit 22).
    #[must_use]
    pub const fn set_big_endian_control_i4_swap8(&self) -> bool {
        (self.set_big_endian_control & 0x40_0000) != 0
    }

    /// Set big endian control I4 swap 16 (bit 23).
    #[must_use]
    pub const fn set_big_endian_control_i4_swap16(&self) -> bool {
        (self.set_big_endian_control & 0x80_0000) != 0
    }

    /// Set big endian control I8 swap 1 (bit 24).
    #[must_use]
    pub const fn set_big_endian_control_i8_swap1(&self) -> bool {
        (self.set_big_endian_control & 0x100_0000) != 0
    }

    /// Set big endian control I8 swap 4 (bit 25).
    #[must_use]
    pub const fn set_big_endian_control_i8_swap4(&self) -> bool {
        (self.set_big_endian_control & 0x200_0000) != 0
    }

    /// Set big endian control I8 swap 8 (bit 26).
    #[must_use]
    pub const fn set_big_endian_control_i8_swap8(&self) -> bool {
        (self.set_big_endian_control & 0x400_0000) != 0
    }

    /// Set big endian control I8 swap 16 (bit 27).
    #[must_use]
    pub const fn set_big_endian_control_i8_swap16(&self) -> bool {
        (self.set_big_endian_control & 0x800_0000) != 0
    }

    /// Set big endian control override (bit 28).
    #[must_use]
    pub const fn set_big_endian_control_override(&self) -> bool {
        (self.set_big_endian_control & 0x1000_0000) != 0
    }

    // -- Pixels from memory --

    /// Pixels from memory block shape V (bits 2:0).
    #[must_use]
    pub const fn set_pixels_from_memory_block_shape_v(&self) -> SetPixelsFromMemoryBlockShapeV {
        unsafe { core::mem::transmute((self.set_pixels_from_memory_block_shape & 0x7) as u8) }
    }

    /// Pixels from memory corral size V (bits 9:0).
    #[must_use]
    pub const fn set_pixels_from_memory_corral_size_v(&self) -> i32 {
        (self.set_pixels_from_memory_corral_size & 0x3FF) as i32
    }

    /// Pixels from memory safe overlap V (bit 0).
    #[must_use]
    pub const fn set_pixels_from_memory_safe_overlap_v(&self) -> bool {
        (self.set_pixels_from_memory_safe_overlap & 0x1) != 0
    }

    /// Pixels from memory sample mode origin (bit 0).
    #[must_use]
    pub const fn set_pixels_from_memory_sample_mode_origin(
        &self,
    ) -> SetPixelsFromMemorySampleModeOrigin {
        unsafe { core::mem::transmute((self.set_pixels_from_memory_sample_mode & 0x1) as u8) }
    }

    /// Pixels from memory sample mode filter (bit 4).
    #[must_use]
    pub const fn set_pixels_from_memory_sample_mode_filter(
        &self,
    ) -> SetPixelsFromMemorySampleModeFilter {
        unsafe {
            core::mem::transmute(((self.set_pixels_from_memory_sample_mode >> 4) & 0x1) as u8)
        }
    }

    // -- MME DMA write method barrier --

    /// MME DMA write method barrier V (bit 0).
    #[must_use]
    pub const fn mme_dma_write_method_barrier_v(&self) -> bool {
        (self.mme_dma_write_method_barrier & 0x1) != 0
    }
}

impl IShadowState for TwodClassState {
    const SHADOW_RAM_CONTROL_OFFSET: usize =
        core::mem::offset_of!(Self, set_mme_shadow_ram_control);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `notify_type` decodes the raw `Notify` register with a total match (no
    /// transmute): only the exact value `1` is `WriteThenAwaken`, everything
    /// else -- including out-of-range bytes and values with high bits set -- is
    /// `WriteOnly`, and no input is undefined behaviour. Matching the whole
    /// register (not the low byte) mirrors C# `(NotifyType)(Notify)`.
    #[test]
    fn notify_type_decodes_soundly() {
        let mut state = TwodClassState::default();

        state.notify = 1;
        assert_eq!(state.notify_type(), NotifyType::WriteThenAwaken);

        state.notify = 0;
        assert_eq!(state.notify_type(), NotifyType::WriteOnly);

        // High bits set: C# reinterprets 0x101 (257) as not-WriteThenAwaken, so
        // the low-byte mask the old code used (-> 1 -> WriteThenAwaken) was both
        // a faithfulness divergence and an out-of-range-discriminant transmute.
        state.notify = 0x101;
        assert_eq!(state.notify_type(), NotifyType::WriteOnly);

        // Any low-byte value in 2..=255 would be UB to transmute into the
        // two-variant enum; the match decodes it safely to WriteOnly.
        state.notify = 2;
        assert_eq!(state.notify_type(), NotifyType::WriteOnly);
        state.notify = 0xFF;
        assert_eq!(state.notify_type(), NotifyType::WriteOnly);
    }

    /// The destination/source `TwodTexture` readers reconstruct the copy
    /// descriptor from the register block (the C# `Unsafe.As` reinterpret),
    /// validating the colour format.
    #[test]
    fn twod_texture_readers_reconstruct_the_copy_descriptors() {
        let mut state = TwodClassState::default();

        // Destination: linear RGBA8 (0xcf = R8G8B8A8Unorm code), 64x32, stride
        // 256, depth 1, layer 3, GPU VA 0x1_0000_2000.
        state.set_dst_format = ColorFormat::R8G8B8A8Unorm as u32;
        state.set_dst_memory_layout = 1; // bit 0 set -> linear (Pitch)
        state.set_dst_block_size = 0x10;
        state.set_dst_depth = 1;
        state.set_dst_layer = 3;
        state.set_dst_pitch = 256;
        state.set_dst_width = 64;
        state.set_dst_height = 32;
        state.set_dst_offset_upper = 1;
        state.set_dst_offset_lower = 0x2000;

        let dst = state.dst_texture().expect("valid dst format");
        assert_eq!(dst.format, ColorFormat::R8G8B8A8Unorm);
        assert!(bool::from(dst.linear_layout));
        assert_eq!(dst.memory_layout.packed, 0x10);
        assert_eq!(dst.depth, 1);
        assert_eq!(dst.layer, 3);
        assert_eq!(dst.stride, 256);
        assert_eq!(dst.width, 64);
        assert_eq!(dst.height, 32);
        assert_eq!(dst.address.pack(), 0x1_0000_2000);

        // Source: block-linear, 128x128 at GPU VA 0x4000.
        state.set_src_format = ColorFormat::R8G8B8A8Unorm as u32;
        state.set_src_memory_layout = 0; // block-linear
        state.set_src_width = 128;
        state.set_src_height = 128;
        state.set_src_offset_lower = 0x4000;
        let src = state.src_texture().expect("valid src format");
        assert!(!bool::from(src.linear_layout));
        assert_eq!(src.width, 128);
        assert_eq!(src.address.pack(), 0x4000);

        // An unknown format code is rejected rather than producing UB.
        state.set_dst_format = 0xDEAD_BEEF;
        assert!(state.dst_texture().is_none());
    }

    #[test]
    fn struct_size() {
        // TwodClassState ends at SetMmeShadowScratch[256] offset
        // Last field before scratch: MmeDmaWriteMethodBarrier at 0xDEC
        // Reserved_DF0: 2436 words = 0x2610 bytes -> 0xDF0 + 0x2610 = 0x3400
        // SetMmeShadowScratch: 256 words = 0x400 -> 0x3400 + 0x400 = 0x3800
        assert_eq!(core::mem::size_of::<TwodClassState>(), 0x3800);
    }
}
