// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! 3D engine GAL-dependent state structs from `ThreedClassState`.

use crate::engine::types::{Boolean32, ColorFormat, GpuVa, MemoryLayout, ZetaFormat};
use ryujinx_graphics_gal::enums::{
    BlendFactor, BlendOp, CompareOp, Face, FrontFace, IndexType, LogicalOp, StencilOp,
};

/// Stencil test state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct StencilTestState {
    /// Enable stencil test.
    pub enable: Boolean32,
    /// Front face stencil fail op.
    pub front_s_fail: StencilOp,
    /// Front face depth fail op.
    pub front_dp_fail: StencilOp,
    /// Front face depth pass op.
    pub front_dp_pass: StencilOp,
    /// Front face comparison function.
    pub front_func: CompareOp,
    /// Front face reference value.
    pub front_func_ref: i32,
    /// Front face read mask.
    pub front_func_mask: i32,
    /// Front face write mask.
    pub front_mask: i32,
}

/// Stencil back-face test state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct StencilBackTestState {
    /// Enable two-sided stencil test.
    pub two_sided: Boolean32,
    /// Back face stencil fail op.
    pub back_s_fail: StencilOp,
    /// Back face depth fail op.
    pub back_dp_fail: StencilOp,
    /// Back face depth pass op.
    pub back_dp_pass: StencilOp,
    /// Back face comparison function.
    pub back_func: CompareOp,
}

/// Face culling state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct FaceState {
    /// Enable face culling.
    pub cull_enable: Boolean32,
    /// Front face winding order.
    pub front_face: FrontFace,
    /// Which face to cull.
    pub cull_face: Face,
}

/// Logical operation state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct LogicalOpState {
    /// Enable logical operations.
    pub enable: Boolean32,
    /// Logical operation to apply.
    pub logical_op: LogicalOp,
}

/// Blend state common to all render targets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct BlendStateCommon {
    /// Whether alpha blend is configured separately.
    pub separate_alpha: Boolean32,
    /// Color blend operation.
    pub color_op: BlendOp,
    /// Color source factor.
    pub color_src_factor: BlendFactor,
    /// Color destination factor.
    pub color_dst_factor: BlendFactor,
    /// Alpha blend operation.
    pub alpha_op: BlendOp,
    /// Alpha source factor.
    pub alpha_src_factor: BlendFactor,
    /// Unknown field at offset 0x1354.
    pub unknown_0x1354: u32,
    /// Alpha destination factor.
    pub alpha_dst_factor: BlendFactor,
}

/// Per-render-target blend state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct BlendState {
    /// Whether alpha blend is configured separately.
    pub separate_alpha: Boolean32,
    /// Color blend operation.
    pub color_op: BlendOp,
    /// Color source factor.
    pub color_src_factor: BlendFactor,
    /// Color destination factor.
    pub color_dst_factor: BlendFactor,
    /// Alpha blend operation.
    pub alpha_op: BlendOp,
    /// Alpha source factor.
    pub alpha_src_factor: BlendFactor,
    /// Alpha destination factor.
    pub alpha_dst_factor: BlendFactor,
    /// Padding.
    pub padding: u32,
}

/// Index buffer state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct IndexBufferState {
    /// GPU virtual address of index buffer.
    pub address: GpuVa,
    /// GPU virtual address of buffer end.
    pub end_address: GpuVa,
    /// Index element type.
    pub index_type: IndexType,
    /// First index.
    pub first: i32,
}

/// Render target color buffer state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct RtColorState {
    /// GPU virtual address.
    pub address: GpuVa,
    /// Width or stride.
    pub width_or_stride: i32,
    /// Height.
    pub height: i32,
    /// Color format.
    pub format: ColorFormat,
    /// Memory layout.
    pub memory_layout: MemoryLayout,
    /// Depth (for 3D textures).
    pub depth: i32,
    /// Layer size in bytes.
    pub layer_size: i32,
    /// Base layer index.
    pub base_layer: i32,
    /// Unknown field.
    pub unknown_0x24: i32,
    /// Padding.
    pub padding: [i32; 6],
}

/// Render target depth-stencil buffer state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct RtDepthStencilState {
    /// GPU virtual address.
    pub address: GpuVa,
    /// Depth-stencil format.
    pub format: ZetaFormat,
    /// Memory layout.
    pub memory_layout: MemoryLayout,
    /// Layer size in bytes.
    pub layer_size: i32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stencil_test_state_size() {
        assert_eq!(
            core::mem::size_of::<StencilTestState>(),
            8 * 4, // 8 fields x 4 bytes
        );
    }

    #[test]
    fn blend_state_size() {
        assert_eq!(
            core::mem::size_of::<BlendState>(),
            8 * 4, // 8 fields x 4 bytes
        );
    }

    #[test]
    fn rt_color_state_size() {
        // GpuVa(8) + 8*i32(32) + 6*padding(24) = 64
        assert_eq!(core::mem::size_of::<RtColorState>(), 64);
    }
}
