// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Inline-to-memory class register state.
//!
//! Auto-generated from NVIDIA official Maxwell definitions.

use super::{
    LaunchDmaCompletionType, LaunchDmaDstMemoryLayout, LaunchDmaInterruptType,
    LaunchDmaReductionFormat, LaunchDmaReductionOp, LaunchDmaSemaphoreStructSize, NotifyType,
    SetDstBlockSizeDepth, SetDstBlockSizeHeight, SetDstBlockSizeWidth,
};
use ryujinx_graphics_device::RegisterField;

// SAFETY: every field of `InlineToMemoryClassState` is a `u32` or `[u32; N]`,
// none of which has an invalid bit pattern, so the whole struct is valid for
// any byte contents the guest may write into the register file.
unsafe impl RegisterField for InlineToMemoryClassState {}

/// Inline-to-Memory class state.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct InlineToMemoryClassState {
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
    /// Reserved (3200 words).
    pub reserved_200: [u32; 3200],
    /// MME shadow scratch registers (256 words).
    pub set_mme_shadow_scratch: [u32; 256],
}

impl Default for InlineToMemoryClassState {
    fn default() -> Self {
        // SAFETY: All fields are u32, [u32; N], or repr(u8) enums where 0 is a
        // valid variant. All-zero memory is a valid InlineToMemoryClassState.
        unsafe { core::mem::zeroed() }
    }
}

impl InlineToMemoryClassState {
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
        let mut state = InlineToMemoryClassState::default();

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
}
