// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! GPU FIFO class register state.
//!
//! Auto-generated from NVIDIA official Maxwell definitions.

use super::gpfifo_class_state_enums::{
    MemOpCTlbInvalidateGpc, MemOpCTlbInvalidatePdb, MemOpCTlbInvalidateTarget, MemOpDOperation,
    SemaphoredAcquireSwitch, SemaphoredFormat, SemaphoredOperation, SemaphoredReduction,
    SemaphoredReleaseSize, SemaphoredReleaseWfi, SyncpointbOperation, SyncpointbWaitSwitch,
    WfiScope, YieldOp,
};
use ryujinx_graphics_device::RegisterField;

// SAFETY: every field of `GpFifoClassState` is a `u32` or `[u32; N]`, none of
// which has an invalid bit pattern, so the whole struct is valid for any byte
// contents the guest may write into the register file.
unsafe impl RegisterField for GpFifoClassState {}

/// General Purpose FIFO class state.
#[derive(Clone, Copy, Default)]
#[repr(C)]
pub struct GpFifoClassState {
    /// Set object.
    pub set_object: u32,
    /// Illegal operation.
    pub illegal: u32,
    /// No-operation.
    pub nop: u32,
    /// Reserved.
    pub reserved_0c: u32,
    /// Semaphore A (address upper).
    pub semaphore_a: u32,
    /// Semaphore B (address lower).
    pub semaphore_b: u32,
    /// Semaphore C (payload).
    pub semaphore_c: u32,
    /// Semaphore D (operation/flags).
    pub semaphore_d: u32,
    /// Non-stall interrupt handle.
    pub non_stall_interrupt: u32,
    /// Framebuffer flush handle.
    pub fb_flush: u32,
    /// Reserved.
    pub reserved_28: u32,
    /// Reserved.
    pub reserved_2c: u32,
    /// Memory operation C.
    pub mem_op_c: u32,
    /// Memory operation D.
    pub mem_op_d: u32,
    /// Reserved.
    pub reserved_38: u32,
    /// Reserved.
    pub reserved_3c: u32,
    /// Reserved.
    pub reserved_40: u32,
    /// Reserved.
    pub reserved_44: u32,
    /// Reserved.
    pub reserved_48: u32,
    /// Reserved.
    pub reserved_4c: u32,
    /// Set reference count.
    pub set_reference: u32,
    /// Reserved.
    pub reserved_54: u32,
    /// Reserved.
    pub reserved_58: u32,
    /// Reserved.
    pub reserved_5c: u32,
    /// Reserved.
    pub reserved_60: u32,
    /// Reserved.
    pub reserved_64: u32,
    /// Reserved.
    pub reserved_68: u32,
    /// Reserved.
    pub reserved_6c: u32,
    /// Syncpoint A (payload).
    pub syncpoint_a: u32,
    /// Syncpoint B (operation/index).
    pub syncpoint_b: u32,
    /// Wait-for-idle scope.
    pub wfi: u32,
    /// CRC check value.
    pub crc_check: u32,
    /// Yield operation.
    pub yield_op: u32,
    /// Reserved (31 words).
    pub reserved_84: [u32; 31],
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
    /// Load MME instruction RAM data.
    pub load_mme_instruction_ram: u32,
    /// Load MME start address RAM pointer.
    pub load_mme_start_address_ram_pointer: u32,
    /// Load MME start address RAM data.
    pub load_mme_start_address_ram: u32,
    /// Set MME shadow RAM control.
    pub set_mme_shadow_ram_control: u32,
}

impl GpFifoClassState {
    /// Object class ID (bits 15:0).
    #[must_use]
    pub const fn set_object_nv_class(&self) -> i32 {
        (self.set_object & 0xFFFF) as i32
    }

    /// Object engine ID (bits 20:16).
    #[must_use]
    pub const fn set_object_engine(&self) -> i32 {
        ((self.set_object >> 16) & 0x1F) as i32
    }

    /// Illegal operation handle.
    #[must_use]
    pub const fn illegal_handle(&self) -> i32 {
        self.illegal as i32
    }

    /// Nop handle.
    #[must_use]
    pub const fn nop_handle(&self) -> i32 {
        self.nop as i32
    }

    /// Semaphore A address upper (bits 7:0).
    #[must_use]
    pub const fn semaphore_a_offset_upper(&self) -> i32 {
        (self.semaphore_a & 0xFF) as i32
    }

    /// Semaphore B offset lower (bits 31:2).
    #[must_use]
    pub const fn semaphore_b_offset_lower(&self) -> i32 {
        ((self.semaphore_b >> 2) & 0x3FFF_FFFF) as i32
    }

    /// Semaphore C payload.
    #[must_use]
    pub const fn semaphore_c_payload(&self) -> i32 {
        self.semaphore_c as i32
    }

    /// Semaphore D operation (bits 4:0).
    #[must_use]
    pub const fn semaphore_d_operation(&self) -> SemaphoredOperation {
        unsafe { core::mem::transmute((self.semaphore_d & 0x1F) as u8) }
    }

    /// Semaphore D acquire switch (bit 12).
    #[must_use]
    pub const fn semaphore_d_acquire_switch(&self) -> SemaphoredAcquireSwitch {
        unsafe { core::mem::transmute(((self.semaphore_d >> 12) & 0x1) as u8) }
    }

    /// Semaphore D release WFI (bit 20).
    #[must_use]
    pub const fn semaphore_d_release_wfi(&self) -> SemaphoredReleaseWfi {
        unsafe { core::mem::transmute(((self.semaphore_d >> 20) & 0x1) as u8) }
    }

    /// Semaphore D release size (bit 24).
    #[must_use]
    pub const fn semaphore_d_release_size(&self) -> SemaphoredReleaseSize {
        unsafe { core::mem::transmute(((self.semaphore_d >> 24) & 0x1) as u8) }
    }

    /// Semaphore D reduction (bits 30:27).
    #[must_use]
    pub const fn semaphore_d_reduction(&self) -> SemaphoredReduction {
        unsafe { core::mem::transmute(((self.semaphore_d >> 27) & 0xF) as u8) }
    }

    /// Semaphore D format (bit 31).
    #[must_use]
    pub const fn semaphore_d_format(&self) -> SemaphoredFormat {
        unsafe { core::mem::transmute(((self.semaphore_d >> 31) & 0x1) as u8) }
    }

    /// Non-stall interrupt handle.
    #[must_use]
    pub const fn non_stall_interrupt_handle(&self) -> i32 {
        self.non_stall_interrupt as i32
    }

    /// Framebuffer flush handle.
    #[must_use]
    pub const fn fb_flush_handle(&self) -> i32 {
        self.fb_flush as i32
    }

    /// Memory operation C operand low (bits 31:2).
    #[must_use]
    pub const fn mem_op_c_operand_low(&self) -> i32 {
        ((self.mem_op_c >> 2) & 0x3FFF_FFFF) as i32
    }

    /// Memory operation C TLB invalidate PDB (bit 0).
    #[must_use]
    pub const fn mem_op_c_tlb_invalidate_pdb(&self) -> MemOpCTlbInvalidatePdb {
        unsafe { core::mem::transmute((self.mem_op_c & 0x1) as u8) }
    }

    /// Memory operation C TLB invalidate GPC (bit 1).
    #[must_use]
    pub const fn mem_op_c_tlb_invalidate_gpc(&self) -> MemOpCTlbInvalidateGpc {
        unsafe { core::mem::transmute(((self.mem_op_c >> 1) & 0x1) as u8) }
    }

    /// Memory operation C TLB invalidate target (bits 11:10).
    #[must_use]
    pub const fn mem_op_c_tlb_invalidate_target(&self) -> MemOpCTlbInvalidateTarget {
        unsafe { core::mem::transmute(((self.mem_op_c >> 10) & 0x3) as u8) }
    }

    /// Memory operation C TLB invalidate address low (bits 31:12).
    #[must_use]
    pub const fn mem_op_c_tlb_invalidate_addr_lo(&self) -> i32 {
        ((self.mem_op_c >> 12) & 0xF_FFFF) as i32
    }

    /// Memory operation D operand high (bits 7:0).
    #[must_use]
    pub const fn mem_op_d_operand_high(&self) -> i32 {
        (self.mem_op_d & 0xFF) as i32
    }

    /// Memory operation D operation (bits 31:27).
    #[must_use]
    pub const fn mem_op_d_operation(&self) -> MemOpDOperation {
        unsafe { core::mem::transmute(((self.mem_op_d >> 27) & 0x1F) as u8) }
    }

    /// Memory operation D TLB invalidate address high (bits 7:0).
    #[must_use]
    pub const fn mem_op_d_tlb_invalidate_addr_hi(&self) -> i32 {
        (self.mem_op_d & 0xFF) as i32
    }

    /// Set reference count.
    #[must_use]
    pub const fn set_reference_count(&self) -> i32 {
        self.set_reference as i32
    }

    /// Syncpoint A payload.
    #[must_use]
    pub const fn syncpoint_a_payload(&self) -> i32 {
        self.syncpoint_a as i32
    }

    /// Syncpoint B operation (bit 0).
    #[must_use]
    pub const fn syncpoint_b_operation(&self) -> SyncpointbOperation {
        unsafe { core::mem::transmute((self.syncpoint_b & 0x1) as u8) }
    }

    /// Syncpoint B wait switch (bit 4).
    #[must_use]
    pub const fn syncpoint_b_wait_switch(&self) -> SyncpointbWaitSwitch {
        unsafe { core::mem::transmute(((self.syncpoint_b >> 4) & 0x1) as u8) }
    }

    /// Syncpoint B syncpt index (bits 19:8).
    #[must_use]
    pub const fn syncpoint_b_syncpt_index(&self) -> i32 {
        ((self.syncpoint_b >> 8) & 0xFFF) as i32
    }

    /// WFI scope (bit 0).
    #[must_use]
    pub const fn wfi_scope(&self) -> WfiScope {
        unsafe { core::mem::transmute((self.wfi & 0x1) as u8) }
    }

    /// CRC check value.
    #[must_use]
    pub const fn crc_check_value(&self) -> i32 {
        self.crc_check as i32
    }

    /// Yield operation (bits 1:0).
    #[must_use]
    pub const fn yield_operation(&self) -> YieldOp {
        unsafe { core::mem::transmute((self.yield_op & 0x3) as u8) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpfifo_semaphore_d_unpack() {
        let mut state = unsafe { core::mem::zeroed::<GpFifoClassState>() };
        // operation=Acquire(1), acquire_switch=Enabled(1 << 12), release_size=FourBytes(1 << 24)
        state.semaphore_d = 1 | (1 << 12) | (1 << 24);
        assert_eq!(state.semaphore_d_operation(), SemaphoredOperation::Acquire);
        assert_eq!(
            state.semaphore_d_acquire_switch(),
            SemaphoredAcquireSwitch::Enabled
        );
        assert_eq!(
            state.semaphore_d_release_size(),
            SemaphoredReleaseSize::FourBytes
        );
    }

    #[test]
    fn gpfifo_syncpoint_b_unpack() {
        let mut state = unsafe { core::mem::zeroed::<GpFifoClassState>() };
        // operation=Incr(1), wait_switch=En(1 << 4), index=42(42 << 8)
        state.syncpoint_b = 1 | (1 << 4) | (42 << 8);
        assert_eq!(state.syncpoint_b_operation(), SyncpointbOperation::Incr);
        assert_eq!(state.syncpoint_b_wait_switch(), SyncpointbWaitSwitch::En);
        assert_eq!(state.syncpoint_b_syncpt_index(), 42);
    }
}
