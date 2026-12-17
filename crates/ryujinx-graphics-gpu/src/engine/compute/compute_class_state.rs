// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Compute class register state.
//!
//! Auto-generated from NVIDIA official Maxwell definitions.

use super::compute_class_state_enums::{
    InvalidateCacheLines, NotifyType, SetCwdControlSmSelection, SetGwcScgTypeScgType,
    SetRenderEnableOverrideMode, SetReportSemaphoreDOperation, SetReportSemaphoreDReductionFormat,
    SetReportSemaphoreDReductionOp, SetReportSemaphoreDStructureSize,
};
use crate::engine::inline_to_memory::{
    LaunchDmaCompletionType, LaunchDmaDstMemoryLayout, LaunchDmaInterruptType,
    LaunchDmaReductionFormat, LaunchDmaReductionOp, LaunchDmaSemaphoreStructSize,
    SetDstBlockSizeDepth, SetDstBlockSizeHeight, SetDstBlockSizeWidth,
};

/// Compute class state.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct ComputeClassState {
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
    /// Reserved (7 words).
    pub reserved_114: [u32; 7],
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
    /// Line length in bytes.
    pub line_length_in: u32,
    /// Line count.
    pub line_count: u32,
    /// Offset out upper.
    pub offset_out_upper: u32,
    /// Offset out lower.
    pub offset_out: u32,
    /// Pitch out.
    pub pitch_out: u32,
    /// Set destination block size.
    pub set_dst_block_size: u32,
    /// Set destination width.
    pub set_dst_width: u32,
    /// Set destination height.
    pub set_dst_height: u32,
    /// Set destination depth.
    pub set_dst_depth: u32,
    /// Set destination layer.
    pub set_dst_layer: u32,
    /// Set destination origin bytes X.
    pub set_dst_origin_bytes_x: u32,
    /// Set destination origin samples Y.
    pub set_dst_origin_samples_y: u32,
    /// Launch DMA.
    pub launch_dma: u32,
    /// Load inline data.
    pub load_inline_data: u32,
    /// Reserved (9 words).
    pub reserved_1b8: [u32; 9],
    /// Set I2M semaphore A.
    pub set_i2m_semaphore_a: u32,
    /// Set I2M semaphore B.
    pub set_i2m_semaphore_b: u32,
    /// Set I2M semaphore C.
    pub set_i2m_semaphore_c: u32,
    /// Reserved (2 words).
    pub reserved_1e8: [u32; 2],
    /// Spare no-op 00.
    pub set_i2m_spare_noop_00: u32,
    /// Spare no-op 01.
    pub set_i2m_spare_noop_01: u32,
    /// Spare no-op 02.
    pub set_i2m_spare_noop_02: u32,
    /// Spare no-op 03.
    pub set_i2m_spare_noop_03: u32,
    /// Set valid span overflow area A.
    pub set_valid_span_overflow_area_a: u32,
    /// Set valid span overflow area B.
    pub set_valid_span_overflow_area_b: u32,
    /// Set valid span overflow area C.
    pub set_valid_span_overflow_area_c: u32,
    /// Set coalesce waiting period unit.
    pub set_coalesce_waiting_period_unit: u32,
    /// Perfmon transfer.
    pub perfmon_transfer: u32,
    /// Set shader shared memory window.
    pub set_shader_shared_memory_window: u32,
    /// Set select maxwell texture headers.
    pub set_select_maxwell_texture_headers: u32,
    /// Invalidate shader caches.
    pub invalidate_shader_caches: u32,
    /// Set reserved SW method 00..07.
    pub set_reserved_sw_method_00: u32,
    /// Set reserved SW method 01.
    pub set_reserved_sw_method_01: u32,
    /// Set reserved SW method 02.
    pub set_reserved_sw_method_02: u32,
    /// Set reserved SW method 03.
    pub set_reserved_sw_method_03: u32,
    /// Set reserved SW method 04.
    pub set_reserved_sw_method_04: u32,
    /// Set reserved SW method 05.
    pub set_reserved_sw_method_05: u32,
    /// Set reserved SW method 06.
    pub set_reserved_sw_method_06: u32,
    /// Set reserved SW method 07.
    pub set_reserved_sw_method_07: u32,
    /// Set CWD control.
    pub set_cwd_control: u32,
    /// Invalidate texture header cache (no WFI).
    pub invalidate_texture_header_cache_no_wfi: u32,
    /// Set CWD ref counter.
    pub set_cwd_ref_counter: u32,
    /// Set reserved SW method 08..15.
    pub set_reserved_sw_method_08: u32,
    /// Set reserved SW method 09.
    pub set_reserved_sw_method_09: u32,
    /// Set reserved SW method 10.
    pub set_reserved_sw_method_10: u32,
    /// Set reserved SW method 11.
    pub set_reserved_sw_method_11: u32,
    /// Set reserved SW method 12.
    pub set_reserved_sw_method_12: u32,
    /// Set reserved SW method 13.
    pub set_reserved_sw_method_13: u32,
    /// Set reserved SW method 14.
    pub set_reserved_sw_method_14: u32,
    /// Set reserved SW method 15.
    pub set_reserved_sw_method_15: u32,
    /// Set GWC SCG type.
    pub set_gwc_scg_type: u32,
    /// Set SCG control.
    pub set_scg_control: u32,
    /// Invalidate constant buffer cache A.
    pub invalidate_constant_buffer_cache_a: u32,
    /// Invalidate constant buffer cache B.
    pub invalidate_constant_buffer_cache_b: u32,
    /// Invalidate constant buffer cache C.
    pub invalidate_constant_buffer_cache_c: u32,
    /// Set compute class version.
    pub set_compute_class_version: u32,
    /// Check compute class version.
    pub check_compute_class_version: u32,
    /// Set QMD version.
    pub set_qmd_version: u32,
    /// Set WFI config.
    pub set_wfi_config: u32,
    /// Check QMD version.
    pub check_qmd_version: u32,
    /// Wait for idle SCG type.
    pub wait_for_idle_scg_type: u32,
    /// Invalidate SKED caches.
    pub invalidate_sked_caches: u32,
    /// Set SCG render enable control.
    pub set_scg_render_enable_control: u32,
    /// Reserved (4 words).
    pub reserved_2a0: [u32; 4],
    /// Set CWD slot count.
    pub set_cwd_slot_count: u32,
    /// Send PCAS A.
    pub send_pcas_a: u32,
    /// Send PCAS B.
    pub send_pcas_b: u32,
    /// Send signaling PCAS B.
    pub send_signaling_pcas_b: u32,
    /// Reserved (9 words).
    pub reserved_2c0: [u32; 9],
    /// Set shader local memory non-throttled A.
    pub set_shader_local_memory_non_throttled_a: u32,
    /// Set shader local memory non-throttled B.
    pub set_shader_local_memory_non_throttled_b: u32,
    /// Set shader local memory non-throttled C.
    pub set_shader_local_memory_non_throttled_c: u32,
    /// Set shader local memory throttled A.
    pub set_shader_local_memory_throttled_a: u32,
    /// Set shader local memory throttled B.
    pub set_shader_local_memory_throttled_b: u32,
    /// Set shader local memory throttled C.
    pub set_shader_local_memory_throttled_c: u32,
    /// Reserved (5 words).
    pub reserved_2fc: [u32; 5],
    /// Set SPA version.
    pub set_spa_version: u32,
    /// Reserved (123 words).
    pub reserved_314: [u32; 123],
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
    /// Reserved (127 words).
    pub reserved_580: [u32; 127],
    /// Set shader local memory window.
    pub set_shader_local_memory_window: u32,
    /// Reserved (4 words).
    pub reserved_780: [u32; 4],
    /// Set shader local memory A.
    pub set_shader_local_memory_a: u32,
    /// Set shader local memory B.
    pub set_shader_local_memory_b: u32,
    /// Reserved (383 words).
    pub reserved_798: [u32; 383],
    /// Set shader cache control.
    pub set_shader_cache_control: u32,
    /// Reserved (19 words).
    pub reserved_d98: [u32; 19],
    /// Set SM timeout interval.
    pub set_sm_timeout_interval: u32,
    /// Reserved (87 words).
    pub reserved_de8: [u32; 87],
    /// Spare no-op 12.
    pub set_spare_noop_12: u32,
    /// Spare no-op 13.
    pub set_spare_noop_13: u32,
    /// Spare no-op 14.
    pub set_spare_noop_14: u32,
    /// Spare no-op 15.
    pub set_spare_noop_15: u32,
    /// Reserved (59 words).
    pub reserved_f54: [u32; 59],
    /// Spare no-op 00..11.
    pub set_spare_noop_00: u32,
    /// Spare no-op 01.
    pub set_spare_noop_01: u32,
    /// Spare no-op 02.
    pub set_spare_noop_02: u32,
    /// Spare no-op 03.
    pub set_spare_noop_03: u32,
    /// Spare no-op 04.
    pub set_spare_noop_04: u32,
    /// Spare no-op 05.
    pub set_spare_noop_05: u32,
    /// Spare no-op 06.
    pub set_spare_noop_06: u32,
    /// Spare no-op 07.
    pub set_spare_noop_07: u32,
    /// Spare no-op 08.
    pub set_spare_noop_08: u32,
    /// Spare no-op 09.
    pub set_spare_noop_09: u32,
    /// Spare no-op 10.
    pub set_spare_noop_10: u32,
    /// Spare no-op 11.
    pub set_spare_noop_11: u32,
    /// Reserved (103 words).
    pub reserved_1070: [u32; 103],
    /// Invalidate sampler cache all.
    pub invalidate_sampler_cache_all: u32,
    /// Invalidate texture header cache all.
    pub invalidate_texture_header_cache_all: u32,
    /// Reserved (29 words).
    pub reserved_1214: [u32; 29],
    /// Invalidate texture data cache (no WFI).
    pub invalidate_texture_data_cache_no_wfi: u32,
    /// Reserved (7 words).
    pub reserved_128c: [u32; 7],
    /// Activate perf settings for compute context.
    pub activate_perf_settings_for_compute_context: u32,
    /// Reserved (33 words).
    pub reserved_12ac: [u32; 33],
    /// Invalidate sampler cache.
    pub invalidate_sampler_cache: u32,
    /// Invalidate texture header cache.
    pub invalidate_texture_header_cache: u32,
    /// Invalidate texture data cache.
    pub invalidate_texture_data_cache: u32,
    /// Reserved (58 words).
    pub reserved_133c: [u32; 58],
    /// Invalidate sampler cache (no WFI).
    pub invalidate_sampler_cache_no_wfi: u32,
    /// Reserved (64 words).
    pub reserved_1428: [u32; 64],
    /// Set shader exceptions.
    pub set_shader_exceptions: u32,
    /// Reserved (9 words).
    pub reserved_152c: [u32; 9],
    /// Set render enable A.
    pub set_render_enable_a: u32,
    /// Set render enable B.
    pub set_render_enable_b: u32,
    /// Set render enable C.
    pub set_render_enable_c: u32,
    /// Set tex sampler pool A.
    pub set_tex_sampler_pool_a: u32,
    /// Set tex sampler pool B.
    pub set_tex_sampler_pool_b: u32,
    /// Set tex sampler pool C.
    pub set_tex_sampler_pool_c: u32,
    /// Reserved (3 words).
    pub reserved_1568: [u32; 3],
    /// Set tex header pool A.
    pub set_tex_header_pool_a: u32,
    /// Set tex header pool B.
    pub set_tex_header_pool_b: u32,
    /// Set tex header pool C.
    pub set_tex_header_pool_c: u32,
    /// Reserved (34 words).
    pub reserved_1580: [u32; 34],
    /// Set program region A.
    pub set_program_region_a: u32,
    /// Set program region B.
    pub set_program_region_b: u32,
    /// Reserved (34 words).
    pub reserved_1610: [u32; 34],
    /// Invalidate shader caches (no WFI).
    pub invalidate_shader_caches_no_wfi: u32,
    /// Reserved (170 words).
    pub reserved_169c: [u32; 170],
    /// Set render enable override.
    pub set_render_enable_override: u32,
    /// Reserved (57 words).
    pub reserved_1948: [u32; 57],
    /// Pipe NOP.
    pub pipe_nop: u32,
    /// Set spare 00..03.
    pub set_spare_00: u32,
    /// Set spare 01.
    pub set_spare_01: u32,
    /// Set spare 02.
    pub set_spare_02: u32,
    /// Set spare 03.
    pub set_spare_03: u32,
    /// Reserved (48 words).
    pub reserved_1a40: [u32; 48],
    /// Set report semaphore A.
    pub set_report_semaphore_a: u32,
    /// Set report semaphore B.
    pub set_report_semaphore_b: u32,
    /// Set report semaphore C.
    pub set_report_semaphore_c: u32,
    /// Set report semaphore D.
    pub set_report_semaphore_d: u32,
    /// Reserved (702 words).
    pub reserved_1b10: [u32; 702],
    /// Set bindless texture.
    pub set_bindless_texture: u32,
    /// Set trap handler.
    pub set_trap_handler: u32,
    /// Reserved (843 words).
    pub reserved_2610: [u32; 843],
    /// Shader performance counter value upper (8 words).
    pub set_shader_performance_counter_value_upper: [u32; 8],
    /// Shader performance counter value (8 words).
    pub set_shader_performance_counter_value: [u32; 8],
    /// Shader performance counter event (8 words).
    pub set_shader_performance_counter_event: [u32; 8],
    /// Shader performance counter control A (8 words).
    pub set_shader_performance_counter_control_a: [u32; 8],
    /// Shader performance counter control B (8 words).
    pub set_shader_performance_counter_control_b: [u32; 8],
    /// Shader performance counter trap control.
    pub set_shader_performance_counter_trap_control: u32,
    /// Start shader performance counter.
    pub start_shader_performance_counter: u32,
    /// Stop shader performance counter.
    pub stop_shader_performance_counter: u32,
    /// Reserved (6 words).
    pub reserved_33e8: [u32; 6],
    /// MME shadow scratch registers (256 words).
    pub set_mme_shadow_scratch: [u32; 256],
}

impl Default for ComputeClassState {
    fn default() -> Self {
        // SAFETY: every field is a `u32` or `[u32; N]`, so an all-zero bit
        // pattern is a valid value (matching the C# zeroed `int[]` backing).
        unsafe { core::mem::zeroed() }
    }
}

impl ComputeClassState {
    // -- SetObject accessors --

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

    // -- Notify accessors --

    /// Set notify A address upper (bits 7:0).
    #[must_use]
    pub const fn set_notify_a_address_upper(&self) -> i32 {
        (self.set_notify_a & 0xFF) as i32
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

    // -- Render enable accessors --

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

    // -- Inline-to-memory accessors --

    /// Offset out upper value (bits 7:0).
    #[must_use]
    pub const fn offset_out_upper_value(&self) -> i32 {
        (self.offset_out_upper & 0xFF) as i32
    }

    /// Set destination block size width (bits 3:0).
    #[must_use]
    pub const fn set_dst_block_size_width(&self) -> SetDstBlockSizeWidth {
        unsafe { core::mem::transmute((self.set_dst_block_size & 0xF) as u8) }
    }

    /// Set destination block size height (bits 7:4).
    #[must_use]
    pub const fn set_dst_block_size_height(&self) -> SetDstBlockSizeHeight {
        unsafe { core::mem::transmute(((self.set_dst_block_size >> 4) & 0xF) as u8) }
    }

    /// Set destination block size depth (bits 11:8).
    #[must_use]
    pub const fn set_dst_block_size_depth(&self) -> SetDstBlockSizeDepth {
        unsafe { core::mem::transmute(((self.set_dst_block_size >> 8) & 0xF) as u8) }
    }

    /// Set destination origin bytes X value (bits 19:0).
    #[must_use]
    pub const fn set_dst_origin_bytes_x_v(&self) -> i32 {
        (self.set_dst_origin_bytes_x & 0xF_FFFF) as i32
    }

    /// Set destination origin samples Y value (bits 15:0).
    #[must_use]
    pub const fn set_dst_origin_samples_y_v(&self) -> i32 {
        (self.set_dst_origin_samples_y & 0xFFFF) as i32
    }

    /// Launch DMA destination memory layout (bit 0).
    #[must_use]
    pub const fn launch_dma_dst_memory_layout(&self) -> LaunchDmaDstMemoryLayout {
        unsafe { core::mem::transmute((self.launch_dma & 0x1) as u8) }
    }

    /// Launch DMA completion type (bits 5:4).
    #[must_use]
    pub const fn launch_dma_completion_type(&self) -> LaunchDmaCompletionType {
        unsafe { core::mem::transmute(((self.launch_dma >> 4) & 0x3) as u8) }
    }

    /// Launch DMA interrupt type (bits 9:8).
    #[must_use]
    pub const fn launch_dma_interrupt_type(&self) -> LaunchDmaInterruptType {
        unsafe { core::mem::transmute(((self.launch_dma >> 8) & 0x3) as u8) }
    }

    /// Launch DMA semaphore struct size (bit 12).
    #[must_use]
    pub const fn launch_dma_semaphore_struct_size(&self) -> LaunchDmaSemaphoreStructSize {
        unsafe { core::mem::transmute(((self.launch_dma >> 12) & 0x1) as u8) }
    }

    /// Launch DMA reduction enable (bit 1).
    #[must_use]
    pub const fn launch_dma_reduction_enable(&self) -> bool {
        (self.launch_dma & 0x2) != 0
    }

    /// Launch DMA reduction operation (bits 15:13).
    #[must_use]
    pub const fn launch_dma_reduction_op(&self) -> LaunchDmaReductionOp {
        unsafe { core::mem::transmute(((self.launch_dma >> 13) & 0x7) as u8) }
    }

    /// Launch DMA reduction format (bits 3:2).
    #[must_use]
    pub const fn launch_dma_reduction_format(&self) -> LaunchDmaReductionFormat {
        unsafe { core::mem::transmute(((self.launch_dma >> 2) & 0x3) as u8) }
    }

    /// Launch DMA sysmembar disable (bit 6).
    #[must_use]
    pub const fn launch_dma_sysmembar_disable(&self) -> bool {
        (self.launch_dma & 0x40) != 0
    }

    /// Set I2M semaphore A offset upper (bits 7:0).
    #[must_use]
    pub const fn set_i2m_semaphore_a_offset_upper(&self) -> i32 {
        (self.set_i2m_semaphore_a & 0xFF) as i32
    }

    // -- Valid span overflow area --

    /// Set valid span overflow area A address upper (bits 7:0).
    #[must_use]
    pub const fn set_valid_span_overflow_area_a_address_upper(&self) -> i32 {
        (self.set_valid_span_overflow_area_a & 0xFF) as i32
    }

    // -- Texture headers --

    /// Set select maxwell texture headers V (bit 0).
    #[must_use]
    pub const fn set_select_maxwell_texture_headers_v(&self) -> bool {
        (self.set_select_maxwell_texture_headers & 0x1) != 0
    }

    // -- Invalidate shader caches --

    /// Invalidate shader caches instruction (bit 0).
    #[must_use]
    pub const fn invalidate_shader_caches_instruction(&self) -> bool {
        (self.invalidate_shader_caches & 0x1) != 0
    }

    /// Invalidate shader caches data (bit 4).
    #[must_use]
    pub const fn invalidate_shader_caches_data(&self) -> bool {
        (self.invalidate_shader_caches & 0x10) != 0
    }

    /// Invalidate shader caches constant (bit 12).
    #[must_use]
    pub const fn invalidate_shader_caches_constant(&self) -> bool {
        (self.invalidate_shader_caches & 0x1000) != 0
    }

    /// Invalidate shader caches locks (bit 1).
    #[must_use]
    pub const fn invalidate_shader_caches_locks(&self) -> bool {
        (self.invalidate_shader_caches & 0x2) != 0
    }

    /// Invalidate shader caches flush data (bit 2).
    #[must_use]
    pub const fn invalidate_shader_caches_flush_data(&self) -> bool {
        (self.invalidate_shader_caches & 0x4) != 0
    }

    // -- CWD control --

    /// CWD control SM selection (bit 0).
    #[must_use]
    pub const fn set_cwd_control_sm_selection(&self) -> SetCwdControlSmSelection {
        unsafe { core::mem::transmute((self.set_cwd_control & 0x1) as u8) }
    }

    // -- Texture header cache no WFI --

    /// Invalidate texture header cache no WFI lines (bit 0).
    #[must_use]
    pub const fn invalidate_texture_header_cache_no_wfi_lines(&self) -> InvalidateCacheLines {
        unsafe { core::mem::transmute((self.invalidate_texture_header_cache_no_wfi & 0x1) as u8) }
    }

    /// Invalidate texture header cache no WFI tag (bits 25:4).
    #[must_use]
    pub const fn invalidate_texture_header_cache_no_wfi_tag(&self) -> i32 {
        ((self.invalidate_texture_header_cache_no_wfi >> 4) & 0x3F_FFFF) as i32
    }

    // -- CWD ref counter --

    /// Set CWD ref counter select (bits 5:0).
    #[must_use]
    pub const fn set_cwd_ref_counter_select(&self) -> i32 {
        (self.set_cwd_ref_counter & 0x3F) as i32
    }

    /// Set CWD ref counter value (bits 23:8).
    #[must_use]
    pub const fn set_cwd_ref_counter_value(&self) -> i32 {
        ((self.set_cwd_ref_counter >> 8) & 0xFFFF) as i32
    }

    // -- GWC SCG type --

    /// GWC SCG type (bit 0).
    #[must_use]
    pub const fn set_gwc_scg_type_scg_type(&self) -> SetGwcScgTypeScgType {
        unsafe { core::mem::transmute((self.set_gwc_scg_type & 0x1) as u8) }
    }

    // -- SCG control --

    /// SCG control compute 1 max SM count (bits 8:0).
    #[must_use]
    pub const fn set_scg_control_compute1_max_sm_count(&self) -> i32 {
        (self.set_scg_control & 0x1FF) as i32
    }

    // -- Invalidate constant buffer cache --

    /// Invalidate constant buffer cache A address upper (bits 7:0).
    #[must_use]
    pub const fn invalidate_constant_buffer_cache_a_address_upper(&self) -> i32 {
        (self.invalidate_constant_buffer_cache_a & 0xFF) as i32
    }

    /// Invalidate constant buffer cache C byte count (bits 16:0).
    #[must_use]
    pub const fn invalidate_constant_buffer_cache_c_byte_count(&self) -> i32 {
        (self.invalidate_constant_buffer_cache_c & 0x1_FFFF) as i32
    }

    /// Invalidate constant buffer cache C thru L2 (bit 31).
    #[must_use]
    pub const fn invalidate_constant_buffer_cache_c_thru_l2(&self) -> bool {
        (self.invalidate_constant_buffer_cache_c & 0x8000_0000) != 0
    }

    // -- Class version --

    /// Compute class version current (bits 15:0).
    #[must_use]
    pub const fn set_compute_class_version_current(&self) -> i32 {
        (self.set_compute_class_version & 0xFFFF) as i32
    }

    /// Compute class version oldest supported (bits 31:16).
    #[must_use]
    pub const fn set_compute_class_version_oldest_supported(&self) -> i32 {
        ((self.set_compute_class_version >> 16) & 0xFFFF) as i32
    }

    /// Check compute class version current (bits 15:0).
    #[must_use]
    pub const fn check_compute_class_version_current(&self) -> i32 {
        (self.check_compute_class_version & 0xFFFF) as i32
    }

    /// Check compute class version oldest supported (bits 31:16).
    #[must_use]
    pub const fn check_compute_class_version_oldest_supported(&self) -> i32 {
        ((self.check_compute_class_version >> 16) & 0xFFFF) as i32
    }

    // -- QMD version --

    /// QMD version current (bits 15:0).
    #[must_use]
    pub const fn set_qmd_version_current(&self) -> i32 {
        (self.set_qmd_version & 0xFFFF) as i32
    }

    /// QMD version oldest supported (bits 31:16).
    #[must_use]
    pub const fn set_qmd_version_oldest_supported(&self) -> i32 {
        ((self.set_qmd_version >> 16) & 0xFFFF) as i32
    }

    /// Set WFI config enable SCG type WFI (bit 0).
    #[must_use]
    pub const fn set_wfi_config_enable_scg_type_wfi(&self) -> bool {
        (self.set_wfi_config & 0x1) != 0
    }

    /// Check QMD version current (bits 15:0).
    #[must_use]
    pub const fn check_qmd_version_current(&self) -> i32 {
        (self.check_qmd_version & 0xFFFF) as i32
    }

    /// Check QMD version oldest supported (bits 31:16).
    #[must_use]
    pub const fn check_qmd_version_oldest_supported(&self) -> i32 {
        ((self.check_qmd_version >> 16) & 0xFFFF) as i32
    }

    /// Invalidate SKED caches V (bit 0).
    #[must_use]
    pub const fn invalidate_sked_caches_v(&self) -> bool {
        (self.invalidate_sked_caches & 0x1) != 0
    }

    /// Set SCG render enable control compute 1 uses render enable (bit 0).
    #[must_use]
    pub const fn set_scg_render_enable_control_compute1_uses_render_enable(&self) -> bool {
        (self.set_scg_render_enable_control & 0x1) != 0
    }

    // -- CWD slot count --

    /// CWD slot count V (bits 7:0).
    #[must_use]
    pub const fn set_cwd_slot_count_v(&self) -> i32 {
        (self.set_cwd_slot_count & 0xFF) as i32
    }

    // -- Send PCAS B --

    /// Send PCAS B from (bits 23:0).
    #[must_use]
    pub const fn send_pcas_b_from(&self) -> i32 {
        (self.send_pcas_b & 0xFF_FFFF) as i32
    }

    /// Send PCAS B delta (bits 31:24).
    #[must_use]
    pub const fn send_pcas_b_delta(&self) -> i32 {
        ((self.send_pcas_b >> 24) & 0xFF) as i32
    }

    /// Send signaling PCAS B invalidate (bit 0).
    #[must_use]
    pub const fn send_signaling_pcas_b_invalidate(&self) -> bool {
        (self.send_signaling_pcas_b & 0x1) != 0
    }

    /// Send signaling PCAS B schedule (bit 1).
    #[must_use]
    pub const fn send_signaling_pcas_b_schedule(&self) -> bool {
        (self.send_signaling_pcas_b & 0x2) != 0
    }

    // -- Shader local memory --

    /// Shader local memory non-throttled A size upper (bits 7:0).
    #[must_use]
    pub const fn set_shader_local_memory_non_throttled_a_size_upper(&self) -> i32 {
        (self.set_shader_local_memory_non_throttled_a & 0xFF) as i32
    }

    /// Shader local memory non-throttled C max SM count (bits 8:0).
    #[must_use]
    pub const fn set_shader_local_memory_non_throttled_c_max_sm_count(&self) -> i32 {
        (self.set_shader_local_memory_non_throttled_c & 0x1FF) as i32
    }

    /// Shader local memory throttled A size upper (bits 7:0).
    #[must_use]
    pub const fn set_shader_local_memory_throttled_a_size_upper(&self) -> i32 {
        (self.set_shader_local_memory_throttled_a & 0xFF) as i32
    }

    /// Shader local memory throttled C max SM count (bits 8:0).
    #[must_use]
    pub const fn set_shader_local_memory_throttled_c_max_sm_count(&self) -> i32 {
        (self.set_shader_local_memory_throttled_c & 0x1FF) as i32
    }

    // -- SPA version --

    /// SPA version minor (bits 7:0).
    #[must_use]
    pub const fn set_spa_version_minor(&self) -> i32 {
        (self.set_spa_version & 0xFF) as i32
    }

    /// SPA version major (bits 15:8).
    #[must_use]
    pub const fn set_spa_version_major(&self) -> i32 {
        ((self.set_spa_version >> 8) & 0xFF) as i32
    }

    // -- Shader local memory --

    /// Shader local memory A address upper (bits 7:0).
    #[must_use]
    pub const fn set_shader_local_memory_a_address_upper(&self) -> i32 {
        (self.set_shader_local_memory_a & 0xFF) as i32
    }

    // -- Shader cache control --

    /// Shader cache control icache prefetch enable (bit 0).
    #[must_use]
    pub const fn set_shader_cache_control_icache_prefetch_enable(&self) -> bool {
        (self.set_shader_cache_control & 0x1) != 0
    }

    // -- SM timeout interval --

    /// SM timeout interval counter bit (bits 5:0).
    #[must_use]
    pub const fn set_sm_timeout_interval_counter_bit(&self) -> i32 {
        (self.set_sm_timeout_interval & 0x3F) as i32
    }

    // -- Invalidate sampler cache all --

    /// Invalidate sampler cache all V (bit 0).
    #[must_use]
    pub const fn invalidate_sampler_cache_all_v(&self) -> bool {
        (self.invalidate_sampler_cache_all & 0x1) != 0
    }

    /// Invalidate texture header cache all V (bit 0).
    #[must_use]
    pub const fn invalidate_texture_header_cache_all_v(&self) -> bool {
        (self.invalidate_texture_header_cache_all & 0x1) != 0
    }

    // -- Invalidate texture data cache no WFI --

    /// Invalidate texture data cache no WFI lines (bit 0).
    #[must_use]
    pub const fn invalidate_texture_data_cache_no_wfi_lines(&self) -> InvalidateCacheLines {
        unsafe { core::mem::transmute((self.invalidate_texture_data_cache_no_wfi & 0x1) as u8) }
    }

    /// Invalidate texture data cache no WFI tag (bits 25:4).
    #[must_use]
    pub const fn invalidate_texture_data_cache_no_wfi_tag(&self) -> i32 {
        ((self.invalidate_texture_data_cache_no_wfi >> 4) & 0x3F_FFFF) as i32
    }

    // -- Activate perf settings --

    /// Activate perf settings for compute context all (bit 0).
    #[must_use]
    pub const fn activate_perf_settings_for_compute_context_all(&self) -> bool {
        (self.activate_perf_settings_for_compute_context & 0x1) != 0
    }

    // -- Invalidate sampler/texture cache --

    /// Invalidate sampler cache lines (bit 0).
    #[must_use]
    pub const fn invalidate_sampler_cache_lines(&self) -> InvalidateCacheLines {
        unsafe { core::mem::transmute((self.invalidate_sampler_cache & 0x1) as u8) }
    }

    /// Invalidate sampler cache tag (bits 25:4).
    #[must_use]
    pub const fn invalidate_sampler_cache_tag(&self) -> i32 {
        ((self.invalidate_sampler_cache >> 4) & 0x3F_FFFF) as i32
    }

    /// Invalidate texture header cache lines (bit 0).
    #[must_use]
    pub const fn invalidate_texture_header_cache_lines(&self) -> InvalidateCacheLines {
        unsafe { core::mem::transmute((self.invalidate_texture_header_cache & 0x1) as u8) }
    }

    /// Invalidate texture header cache tag (bits 25:4).
    #[must_use]
    pub const fn invalidate_texture_header_cache_tag(&self) -> i32 {
        ((self.invalidate_texture_header_cache >> 4) & 0x3F_FFFF) as i32
    }

    /// Invalidate texture data cache lines (bit 0).
    #[must_use]
    pub const fn invalidate_texture_data_cache_lines(&self) -> InvalidateCacheLines {
        unsafe { core::mem::transmute((self.invalidate_texture_data_cache & 0x1) as u8) }
    }

    /// Invalidate texture data cache tag (bits 25:4).
    #[must_use]
    pub const fn invalidate_texture_data_cache_tag(&self) -> i32 {
        ((self.invalidate_texture_data_cache >> 4) & 0x3F_FFFF) as i32
    }

    // -- Invalidate sampler cache no WFI --

    /// Invalidate sampler cache no WFI lines (bit 0).
    #[must_use]
    pub const fn invalidate_sampler_cache_no_wfi_lines(&self) -> InvalidateCacheLines {
        unsafe { core::mem::transmute((self.invalidate_sampler_cache_no_wfi & 0x1) as u8) }
    }

    /// Invalidate sampler cache no WFI tag (bits 25:4).
    #[must_use]
    pub const fn invalidate_sampler_cache_no_wfi_tag(&self) -> i32 {
        ((self.invalidate_sampler_cache_no_wfi >> 4) & 0x3F_FFFF) as i32
    }

    // -- Shader exceptions --

    /// Set shader exceptions enable (bit 0).
    #[must_use]
    pub const fn set_shader_exceptions_enable(&self) -> bool {
        (self.set_shader_exceptions & 0x1) != 0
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

    // -- Tex sampler pool --

    /// Set tex sampler pool A offset upper (bits 7:0).
    #[must_use]
    pub const fn set_tex_sampler_pool_a_offset_upper(&self) -> i32 {
        (self.set_tex_sampler_pool_a & 0xFF) as i32
    }

    /// Set tex sampler pool C maximum index (bits 19:0).
    #[must_use]
    pub const fn set_tex_sampler_pool_c_maximum_index(&self) -> i32 {
        (self.set_tex_sampler_pool_c & 0xF_FFFF) as i32
    }

    // -- Tex header pool --

    /// Set tex header pool A offset upper (bits 7:0).
    #[must_use]
    pub const fn set_tex_header_pool_a_offset_upper(&self) -> i32 {
        (self.set_tex_header_pool_a & 0xFF) as i32
    }

    /// Set tex header pool C maximum index (bits 21:0).
    #[must_use]
    pub const fn set_tex_header_pool_c_maximum_index(&self) -> i32 {
        (self.set_tex_header_pool_c & 0x3F_FFFF) as i32
    }

    // -- Program region --

    /// Set program region A address upper (bits 7:0).
    #[must_use]
    pub const fn set_program_region_a_address_upper(&self) -> i32 {
        (self.set_program_region_a & 0xFF) as i32
    }

    // -- Invalidate shader caches no WFI --

    /// Invalidate shader caches no WFI instruction (bit 0).
    #[must_use]
    pub const fn invalidate_shader_caches_no_wfi_instruction(&self) -> bool {
        (self.invalidate_shader_caches_no_wfi & 0x1) != 0
    }

    /// Invalidate shader caches no WFI global data (bit 4).
    #[must_use]
    pub const fn invalidate_shader_caches_no_wfi_global_data(&self) -> bool {
        (self.invalidate_shader_caches_no_wfi & 0x10) != 0
    }

    /// Invalidate shader caches no WFI constant (bit 12).
    #[must_use]
    pub const fn invalidate_shader_caches_no_wfi_constant(&self) -> bool {
        (self.invalidate_shader_caches_no_wfi & 0x1000) != 0
    }

    // -- Render enable override --

    /// Render enable override mode (bits 1:0).
    #[must_use]
    pub const fn set_render_enable_override_mode(&self) -> SetRenderEnableOverrideMode {
        unsafe { core::mem::transmute((self.set_render_enable_override & 0x3) as u8) }
    }

    // -- Report semaphore D --

    /// Report semaphore A offset upper (bits 7:0).
    #[must_use]
    pub const fn set_report_semaphore_a_offset_upper(&self) -> i32 {
        (self.set_report_semaphore_a & 0xFF) as i32
    }

    /// Report semaphore D operation (bits 1:0).
    #[must_use]
    pub const fn set_report_semaphore_d_operation(&self) -> SetReportSemaphoreDOperation {
        unsafe { core::mem::transmute((self.set_report_semaphore_d & 0x3) as u8) }
    }

    /// Report semaphore D awaken enable (bit 20).
    #[must_use]
    pub const fn set_report_semaphore_d_awaken_enable(&self) -> bool {
        (self.set_report_semaphore_d & 0x10_0000) != 0
    }

    /// Report semaphore D structure size (bit 28).
    #[must_use]
    pub const fn set_report_semaphore_d_structure_size(&self) -> SetReportSemaphoreDStructureSize {
        unsafe { core::mem::transmute(((self.set_report_semaphore_d >> 28) & 0x1) as u8) }
    }

    /// Report semaphore D flush disable (bit 2).
    #[must_use]
    pub const fn set_report_semaphore_d_flush_disable(&self) -> bool {
        (self.set_report_semaphore_d & 0x4) != 0
    }

    /// Report semaphore D reduction enable (bit 3).
    #[must_use]
    pub const fn set_report_semaphore_d_reduction_enable(&self) -> bool {
        (self.set_report_semaphore_d & 0x8) != 0
    }

    /// Report semaphore D reduction op (bits 11:9).
    #[must_use]
    pub const fn set_report_semaphore_d_reduction_op(&self) -> SetReportSemaphoreDReductionOp {
        unsafe { core::mem::transmute(((self.set_report_semaphore_d >> 9) & 0x7) as u8) }
    }

    /// Report semaphore D reduction format (bits 18:17).
    #[must_use]
    pub const fn set_report_semaphore_d_reduction_format(
        &self,
    ) -> SetReportSemaphoreDReductionFormat {
        unsafe { core::mem::transmute(((self.set_report_semaphore_d >> 17) & 0x3) as u8) }
    }

    // -- Bindless texture --

    /// Bindless texture constant buffer slot select (bits 2:0).
    #[must_use]
    pub const fn set_bindless_texture_constant_buffer_slot_select(&self) -> i32 {
        (self.set_bindless_texture & 0x7) as i32
    }

    // -- Shader performance counter indexed accessors --

    /// Shader performance counter event (bits 7:0) for index `i`.
    #[must_use]
    pub const fn set_shader_performance_counter_event_event(&self, i: usize) -> i32 {
        (self.set_shader_performance_counter_event[i] & 0xFF) as i32
    }

    /// Shader performance counter control A event 0 (bits 1:0) for index `i`.
    #[must_use]
    pub const fn set_shader_performance_counter_control_a_event0(&self, i: usize) -> i32 {
        (self.set_shader_performance_counter_control_a[i] & 0x3) as i32
    }

    /// Shader performance counter control A bit select 0 (bits 4:2) for index `i`.
    #[must_use]
    pub const fn set_shader_performance_counter_control_a_bit_select0(&self, i: usize) -> i32 {
        ((self.set_shader_performance_counter_control_a[i] >> 2) & 0x7) as i32
    }

    /// Shader performance counter control A event 1 (bits 6:5) for index `i`.
    #[must_use]
    pub const fn set_shader_performance_counter_control_a_event1(&self, i: usize) -> i32 {
        ((self.set_shader_performance_counter_control_a[i] >> 5) & 0x3) as i32
    }

    /// Shader performance counter control A bit select 1 (bits 9:7) for index `i`.
    #[must_use]
    pub const fn set_shader_performance_counter_control_a_bit_select1(&self, i: usize) -> i32 {
        ((self.set_shader_performance_counter_control_a[i] >> 7) & 0x7) as i32
    }

    /// Shader performance counter control A event 2 (bits 11:10) for index `i`.
    #[must_use]
    pub const fn set_shader_performance_counter_control_a_event2(&self, i: usize) -> i32 {
        ((self.set_shader_performance_counter_control_a[i] >> 10) & 0x3) as i32
    }

    /// Shader performance counter control A bit select 2 (bits 14:12) for index `i`.
    #[must_use]
    pub const fn set_shader_performance_counter_control_a_bit_select2(&self, i: usize) -> i32 {
        ((self.set_shader_performance_counter_control_a[i] >> 12) & 0x7) as i32
    }

    /// Shader performance counter control A event 3 (bits 16:15) for index `i`.
    #[must_use]
    pub const fn set_shader_performance_counter_control_a_event3(&self, i: usize) -> i32 {
        ((self.set_shader_performance_counter_control_a[i] >> 15) & 0x3) as i32
    }

    /// Shader performance counter control A bit select 3 (bits 19:17) for index `i`.
    #[must_use]
    pub const fn set_shader_performance_counter_control_a_bit_select3(&self, i: usize) -> i32 {
        ((self.set_shader_performance_counter_control_a[i] >> 17) & 0x7) as i32
    }

    /// Shader performance counter control A event 4 (bits 21:20) for index `i`.
    #[must_use]
    pub const fn set_shader_performance_counter_control_a_event4(&self, i: usize) -> i32 {
        ((self.set_shader_performance_counter_control_a[i] >> 20) & 0x3) as i32
    }

    /// Shader performance counter control A bit select 4 (bits 24:22) for index `i`.
    #[must_use]
    pub const fn set_shader_performance_counter_control_a_bit_select4(&self, i: usize) -> i32 {
        ((self.set_shader_performance_counter_control_a[i] >> 22) & 0x7) as i32
    }

    /// Shader performance counter control A event 5 (bits 26:25) for index `i`.
    #[must_use]
    pub const fn set_shader_performance_counter_control_a_event5(&self, i: usize) -> i32 {
        ((self.set_shader_performance_counter_control_a[i] >> 25) & 0x3) as i32
    }

    /// Shader performance counter control A bit select 5 (bits 29:27) for index `i`.
    #[must_use]
    pub const fn set_shader_performance_counter_control_a_bit_select5(&self, i: usize) -> i32 {
        ((self.set_shader_performance_counter_control_a[i] >> 27) & 0x7) as i32
    }

    /// Shader performance counter control A spare (bits 31:30) for index `i`.
    #[must_use]
    pub const fn set_shader_performance_counter_control_a_spare(&self, i: usize) -> i32 {
        ((self.set_shader_performance_counter_control_a[i] >> 30) & 0x3) as i32
    }

    /// Shader performance counter control B edge (bit 0) for index `i`.
    #[must_use]
    pub const fn set_shader_performance_counter_control_b_edge(&self, i: usize) -> bool {
        (self.set_shader_performance_counter_control_b[i] & 0x1) != 0
    }

    /// Shader performance counter control B mode (bits 2:1) for index `i`.
    #[must_use]
    pub const fn set_shader_performance_counter_control_b_mode(&self, i: usize) -> i32 {
        ((self.set_shader_performance_counter_control_b[i] >> 1) & 0x3) as i32
    }

    /// Shader performance counter control B windowed (bit 3) for index `i`.
    #[must_use]
    pub const fn set_shader_performance_counter_control_b_windowed(&self, i: usize) -> bool {
        (self.set_shader_performance_counter_control_b[i] & 0x8) != 0
    }

    /// Shader performance counter control B func (bits 19:4) for index `i`.
    #[must_use]
    pub const fn set_shader_performance_counter_control_b_func(&self, i: usize) -> i32 {
        ((self.set_shader_performance_counter_control_b[i] >> 4) & 0xFFFF) as i32
    }

    /// Shader performance counter trap control mask (bits 7:0).
    #[must_use]
    pub const fn set_shader_performance_counter_trap_control_mask(&self) -> i32 {
        (self.set_shader_performance_counter_trap_control & 0xFF) as i32
    }

    /// Start shader performance counter mask (bits 7:0).
    #[must_use]
    pub const fn start_shader_performance_counter_counter_mask(&self) -> i32 {
        (self.start_shader_performance_counter & 0xFF) as i32
    }

    /// Stop shader performance counter mask (bits 7:0).
    #[must_use]
    pub const fn stop_shader_performance_counter_counter_mask(&self) -> i32 {
        (self.stop_shader_performance_counter & 0xFF) as i32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `notify_type` decodes the raw `Notify` register with a total match (no
    /// transmute): only the exact value `1` is `WriteThenAwaken`, everything
    /// else -- including out-of-range bytes and high-bit values -- is
    /// `WriteOnly`, and no input is undefined behaviour (mirrors C#
    /// `(NotifyType)(Notify)`).
    #[test]
    fn notify_type_decodes_soundly() {
        let mut state = ComputeClassState::default();

        state.notify = 1;
        assert_eq!(state.notify_type(), NotifyType::WriteThenAwaken);

        state.notify = 0;
        assert_eq!(state.notify_type(), NotifyType::WriteOnly);

        // High bits set and out-of-range low bytes decode safely to WriteOnly
        // (the old `& 0xFF` transmute would be UB for 2..=255).
        state.notify = 0x101;
        assert_eq!(state.notify_type(), NotifyType::WriteOnly);
        state.notify = 2;
        assert_eq!(state.notify_type(), NotifyType::WriteOnly);
        state.notify = 0xFF;
        assert_eq!(state.notify_type(), NotifyType::WriteOnly);
    }

    #[test]
    fn struct_size() {
        // ComputeClassState ends at SetMmeShadowScratch[256] = offset 0x3400 + 256*4 = 0x3800
        assert_eq!(core::mem::size_of::<ComputeClassState>(), 0x3800);
    }
}
