// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! DMA copy class register state.
//!
//! Auto-generated from NVIDIA official Maxwell definitions.

use super::dma_class_state_enums::{
    LaunchDmaBypassL2, LaunchDmaDataTransferType, LaunchDmaInterruptType, LaunchDmaMemoryLayout,
    LaunchDmaSemaphoreReduction, LaunchDmaSemaphoreReductionSign, LaunchDmaSemaphoreType,
    LaunchDmaType, SetBlockSizeDepth, SetBlockSizeGobHeight, SetBlockSizeHeight, SetBlockSizeWidth,
    SetPhysModeTarget, SetRemapComponentsComponentSize, SetRemapComponentsDst,
    SetRemapComponentsNumComponents,
};
use ryujinx_graphics_device::RegisterField;

/// DMA copy class state.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct DmaClassState {
    /// Reserved (64 words).
    pub reserved_00: [u32; 64],
    /// No-operation.
    pub nop: u32,
    /// Reserved (15 words).
    pub reserved_104: [u32; 15],
    /// PM trigger.
    pub pm_trigger: u32,
    /// Reserved (63 words).
    pub reserved_144: [u32; 63],
    /// Set semaphore A.
    pub set_semaphore_a: u32,
    /// Set semaphore B.
    pub set_semaphore_b: u32,
    /// Set semaphore payload.
    pub set_semaphore_payload: u32,
    /// Reserved (2 words).
    pub reserved_24c: [u32; 2],
    /// Set render enable A.
    pub set_render_enable_a: u32,
    /// Set render enable B.
    pub set_render_enable_b: u32,
    /// Set render enable C.
    pub set_render_enable_c: u32,
    /// Set source physical mode.
    pub set_src_phys_mode: u32,
    /// Set destination physical mode.
    pub set_dst_phys_mode: u32,
    /// Reserved (38 words).
    pub reserved_268: [u32; 38],
    /// Launch DMA.
    pub launch_dma: u32,
    /// Reserved (63 words).
    pub reserved_304: [u32; 63],
    /// Offset in upper.
    pub offset_in_upper: u32,
    /// Offset in lower.
    pub offset_in_lower: u32,
    /// Offset out upper.
    pub offset_out_upper: u32,
    /// Offset out lower.
    pub offset_out_lower: u32,
    /// Pitch in.
    pub pitch_in: u32,
    /// Pitch out.
    pub pitch_out: u32,
    /// Line length in bytes.
    pub line_length_in: u32,
    /// Line count.
    pub line_count: u32,
    /// Reserved (184 words).
    pub reserved_420: [u32; 184],
    /// Set remap constant A.
    pub set_remap_const_a: u32,
    /// Set remap constant B.
    pub set_remap_const_b: u32,
    /// Set remap components.
    pub set_remap_components: u32,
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
    /// Set destination origin.
    pub set_dst_origin: u32,
    /// Reserved.
    pub reserved_724: u32,
    /// Set source block size.
    pub set_src_block_size: u32,
    /// Set source width.
    pub set_src_width: u32,
    /// Set source height.
    pub set_src_height: u32,
    /// Set source depth.
    pub set_src_depth: u32,
    /// Set source layer.
    pub set_src_layer: u32,
    /// Set source origin.
    pub set_src_origin: u32,
    /// Reserved (629 words).
    pub reserved_740: [u32; 629],
    /// PM trigger end.
    pub pm_trigger_end: u32,
    /// Reserved (2490 words).
    pub reserved_1118: [u32; 2490],
}

impl Default for DmaClassState {
    fn default() -> Self {
        // SAFETY: All fields are u32, [u32; N], or repr(u8/u32) enums where 0
        // is a valid variant. All-zero memory is a valid DmaClassState.
        unsafe { core::mem::zeroed() }
    }
}

// SAFETY: every field of `DmaClassState` is a `u32` or `[u32; N]`, none of
// which has an invalid bit pattern, so the whole struct is valid for any byte
// contents the guest may write into the register file.
unsafe impl RegisterField for DmaClassState {}

impl DmaClassState {
    /// Set semaphore A upper (bits 7:0).
    #[must_use]
    pub const fn set_semaphore_a_upper(&self) -> i32 {
        (self.set_semaphore_a & 0xFF) as i32
    }

    /// Set render enable A upper (bits 7:0).
    #[must_use]
    pub const fn set_render_enable_a_upper(&self) -> i32 {
        (self.set_render_enable_a & 0xFF) as i32
    }

    /// Set render enable C mode (bits 2:0).
    #[must_use]
    pub const fn set_render_enable_c_mode(&self) -> i32 {
        (self.set_render_enable_c & 0x7) as i32
    }

    /// Set source physical mode target (bits 1:0).
    #[must_use]
    pub const fn set_src_phys_mode_target(&self) -> SetPhysModeTarget {
        unsafe { core::mem::transmute((self.set_src_phys_mode & 0x3) as u8) }
    }

    /// Set destination physical mode target (bits 1:0).
    #[must_use]
    pub const fn set_dst_phys_mode_target(&self) -> SetPhysModeTarget {
        unsafe { core::mem::transmute((self.set_dst_phys_mode & 0x3) as u8) }
    }

    /// Launch DMA data transfer type (bits 1:0).
    #[must_use]
    pub const fn launch_dma_data_transfer_type(&self) -> LaunchDmaDataTransferType {
        unsafe { core::mem::transmute((self.launch_dma & 0x3) as u8) }
    }

    /// Launch DMA flush enable (bit 2).
    #[must_use]
    pub const fn launch_dma_flush_enable(&self) -> bool {
        (self.launch_dma & 0x4) != 0
    }

    /// Launch DMA semaphore type (bits 4:3).
    #[must_use]
    pub const fn launch_dma_semaphore_type(&self) -> LaunchDmaSemaphoreType {
        unsafe { core::mem::transmute(((self.launch_dma >> 3) & 0x3) as u8) }
    }

    /// Launch DMA interrupt type (bits 6:5).
    #[must_use]
    pub const fn launch_dma_interrupt_type(&self) -> LaunchDmaInterruptType {
        unsafe { core::mem::transmute(((self.launch_dma >> 5) & 0x3) as u8) }
    }

    /// Launch DMA source memory layout (bit 7).
    #[must_use]
    pub const fn launch_dma_src_memory_layout(&self) -> LaunchDmaMemoryLayout {
        unsafe { core::mem::transmute(((self.launch_dma >> 7) & 0x1) as u8) }
    }

    /// Launch DMA destination memory layout (bit 8).
    #[must_use]
    pub const fn launch_dma_dst_memory_layout(&self) -> LaunchDmaMemoryLayout {
        unsafe { core::mem::transmute(((self.launch_dma >> 8) & 0x1) as u8) }
    }

    /// Launch DMA multi-line enable (bit 9).
    #[must_use]
    pub const fn launch_dma_multi_line_enable(&self) -> bool {
        (self.launch_dma & 0x200) != 0
    }

    /// Launch DMA remap enable (bit 10).
    #[must_use]
    pub const fn launch_dma_remap_enable(&self) -> bool {
        (self.launch_dma & 0x400) != 0
    }

    /// Launch DMA force RMW disable (bit 11).
    #[must_use]
    pub const fn launch_dma_force_rmw_disable(&self) -> bool {
        (self.launch_dma & 0x800) != 0
    }

    /// Launch DMA source type (bit 12).
    #[must_use]
    pub const fn launch_dma_src_type(&self) -> LaunchDmaType {
        unsafe { core::mem::transmute(((self.launch_dma >> 12) & 0x1) as u8) }
    }

    /// Launch DMA destination type (bit 13).
    #[must_use]
    pub const fn launch_dma_dst_type(&self) -> LaunchDmaType {
        unsafe { core::mem::transmute(((self.launch_dma >> 13) & 0x1) as u8) }
    }

    /// Launch DMA semaphore reduction (bits 17:14).
    #[must_use]
    pub const fn launch_dma_semaphore_reduction(&self) -> LaunchDmaSemaphoreReduction {
        unsafe { core::mem::transmute((self.launch_dma >> 14) & 0xF) }
    }

    /// Launch DMA semaphore reduction sign (bit 18).
    #[must_use]
    pub const fn launch_dma_semaphore_reduction_sign(&self) -> LaunchDmaSemaphoreReductionSign {
        unsafe { core::mem::transmute(((self.launch_dma >> 18) & 0x1) as u8) }
    }

    /// Launch DMA semaphore reduction enable (bit 19).
    #[must_use]
    pub const fn launch_dma_semaphore_reduction_enable(&self) -> bool {
        (self.launch_dma & 0x80000) != 0
    }

    /// Launch DMA bypass L2 (bit 20).
    #[must_use]
    pub const fn launch_dma_bypass_l2(&self) -> LaunchDmaBypassL2 {
        unsafe { core::mem::transmute(((self.launch_dma >> 20) & 0x1) as u8) }
    }

    /// The high 8 bits of the source GPU VA (`OffsetInUpper & 0xFF`). GPU VAs are
    /// 40-bit, so only bits 7:0 of the upper register word are address bits 39:32;
    /// C# `OffsetInUpperUpper` masks the reserved high bits off.
    #[must_use]
    pub const fn offset_in_upper_upper(&self) -> u64 {
        (self.offset_in_upper & 0xFF) as u64
    }

    /// The high 8 bits of the destination GPU VA (`OffsetOutUpper & 0xFF`).
    /// C# `OffsetOutUpperUpper`.
    #[must_use]
    pub const fn offset_out_upper_upper(&self) -> u64 {
        (self.offset_out_upper & 0xFF) as u64
    }

    /// Set remap components destination X (bits 2:0).
    #[must_use]
    pub const fn set_remap_components_dst_x(&self) -> SetRemapComponentsDst {
        unsafe { core::mem::transmute((self.set_remap_components & 0x7) as u8) }
    }

    /// Set remap components destination Y (bits 6:4).
    #[must_use]
    pub const fn set_remap_components_dst_y(&self) -> SetRemapComponentsDst {
        unsafe { core::mem::transmute(((self.set_remap_components >> 4) & 0x7) as u8) }
    }

    /// Set remap components destination Z (bits 10:8).
    #[must_use]
    pub const fn set_remap_components_dst_z(&self) -> SetRemapComponentsDst {
        unsafe { core::mem::transmute(((self.set_remap_components >> 8) & 0x7) as u8) }
    }

    /// Set remap components destination W (bits 14:12).
    #[must_use]
    pub const fn set_remap_components_dst_w(&self) -> SetRemapComponentsDst {
        unsafe { core::mem::transmute(((self.set_remap_components >> 12) & 0x7) as u8) }
    }

    /// Set remap components component size (bits 17:16).
    #[must_use]
    pub const fn set_remap_components_component_size(&self) -> SetRemapComponentsComponentSize {
        unsafe { core::mem::transmute(((self.set_remap_components >> 16) & 0x3) as u8) }
    }

    /// Set remap components number of source components (bits 21:20).
    #[must_use]
    pub const fn set_remap_components_num_src_components(&self) -> SetRemapComponentsNumComponents {
        unsafe { core::mem::transmute(((self.set_remap_components >> 20) & 0x3) as u8) }
    }

    /// Set remap components number of destination components (bits 25:24).
    #[must_use]
    pub const fn set_remap_components_num_dst_components(&self) -> SetRemapComponentsNumComponents {
        unsafe { core::mem::transmute(((self.set_remap_components >> 24) & 0x3) as u8) }
    }

    /// Set destination block size width (bits 3:0).
    #[must_use]
    pub const fn set_dst_block_size_width(&self) -> SetBlockSizeWidth {
        unsafe { core::mem::transmute((self.set_dst_block_size & 0xF) as u8) }
    }

    /// Set destination block size height (bits 7:4).
    #[must_use]
    pub const fn set_dst_block_size_height(&self) -> SetBlockSizeHeight {
        unsafe { core::mem::transmute(((self.set_dst_block_size >> 4) & 0xF) as u8) }
    }

    /// Set destination block size depth (bits 11:8).
    #[must_use]
    pub const fn set_dst_block_size_depth(&self) -> SetBlockSizeDepth {
        unsafe { core::mem::transmute(((self.set_dst_block_size >> 8) & 0xF) as u8) }
    }

    /// Set destination block size GOB height (bits 15:12).
    #[must_use]
    pub const fn set_dst_block_size_gob_height(&self) -> SetBlockSizeGobHeight {
        unsafe { core::mem::transmute(((self.set_dst_block_size >> 12) & 0xF) as u8) }
    }

    /// Set destination origin X (bits 15:0).
    #[must_use]
    pub const fn set_dst_origin_x(&self) -> i32 {
        (self.set_dst_origin & 0xFFFF) as i32
    }

    /// Set destination origin Y (bits 31:16).
    #[must_use]
    pub const fn set_dst_origin_y(&self) -> i32 {
        ((self.set_dst_origin >> 16) & 0xFFFF) as i32
    }

    /// Set source block size width (bits 3:0).
    #[must_use]
    pub const fn set_src_block_size_width(&self) -> SetBlockSizeWidth {
        unsafe { core::mem::transmute((self.set_src_block_size & 0xF) as u8) }
    }

    /// Set source block size height (bits 7:4).
    #[must_use]
    pub const fn set_src_block_size_height(&self) -> SetBlockSizeHeight {
        unsafe { core::mem::transmute(((self.set_src_block_size >> 4) & 0xF) as u8) }
    }

    /// Set source block size depth (bits 11:8).
    #[must_use]
    pub const fn set_src_block_size_depth(&self) -> SetBlockSizeDepth {
        unsafe { core::mem::transmute(((self.set_src_block_size >> 8) & 0xF) as u8) }
    }

    /// Set source block size GOB height (bits 15:12).
    #[must_use]
    pub const fn set_src_block_size_gob_height(&self) -> SetBlockSizeGobHeight {
        unsafe { core::mem::transmute(((self.set_src_block_size >> 12) & 0xF) as u8) }
    }

    /// Set source origin X (bits 15:0).
    #[must_use]
    pub const fn set_src_origin_x(&self) -> i32 {
        (self.set_src_origin & 0xFFFF) as i32
    }

    /// Set source origin Y (bits 31:16).
    #[must_use]
    pub const fn set_src_origin_y(&self) -> i32 {
        ((self.set_src_origin >> 16) & 0xFFFF) as i32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dma_launch_dma_unpack() {
        let mut state = unsafe { core::mem::zeroed::<DmaClassState>() };
        // data_transfer_type=Pipelined(1), flush=1(bit 2), semaphore_type=ReleaseOneWord(1 << 3),
        // src_layout=Pitch(1 << 7), dst_layout=Blocklinear(0 << 8), multi_line=1(1 << 9)
        state.launch_dma = 1 | 0x4 | (1 << 3) | (1 << 7) | (1 << 9);
        assert_eq!(
            state.launch_dma_data_transfer_type(),
            LaunchDmaDataTransferType::Pipelined
        );
        assert!(state.launch_dma_flush_enable());
        assert_eq!(
            state.launch_dma_semaphore_type(),
            LaunchDmaSemaphoreType::ReleaseOneWordSemaphore
        );
        assert_eq!(
            state.launch_dma_src_memory_layout(),
            LaunchDmaMemoryLayout::Pitch
        );
        assert_eq!(
            state.launch_dma_dst_memory_layout(),
            LaunchDmaMemoryLayout::Blocklinear
        );
        assert!(state.launch_dma_multi_line_enable());
    }

    #[test]
    fn dma_remap_components_unpack() {
        let mut state = unsafe { core::mem::zeroed::<DmaClassState>() };
        // dst_x=SrcY(1), dst_y=SrcZ(2 << 4), component_size=Four(3 << 16), num_src=Three(2 << 20)
        state.set_remap_components = 1 | (2 << 4) | (3 << 16) | (2 << 20);
        assert_eq!(
            state.set_remap_components_dst_x(),
            SetRemapComponentsDst::SrcY
        );
        assert_eq!(
            state.set_remap_components_dst_y(),
            SetRemapComponentsDst::SrcZ
        );
        assert_eq!(
            state.set_remap_components_component_size(),
            SetRemapComponentsComponentSize::Four
        );
        assert_eq!(
            state.set_remap_components_num_src_components(),
            SetRemapComponentsNumComponents::Three
        );
    }
}
