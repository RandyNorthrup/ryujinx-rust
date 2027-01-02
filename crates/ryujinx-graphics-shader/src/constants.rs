// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Shader constants and support buffer layout.

use crate::structured_ir::definitions::{StructureField, StructureType};
use crate::translation::aggregate_type::AggregateType;

/// Maximum constant buffer size in bytes.
pub const CONSTANT_BUFFER_SIZE: u32 = 0x1_0000;

/// Maximum number of vertex attributes.
pub const MAX_ATTRIBUTES: u32 = 16;

/// Bitmask for all attributes.
pub const ALL_ATTRIBUTES_MASK: u32 = 0xFFFF;

/// NVN base vertex byte offset in the constant buffer.
pub const NVN_BASE_VERTEX_BYTE_OFFSET: u32 = 0x640;

/// NVN base instance byte offset in the constant buffer.
pub const NVN_BASE_INSTANCE_BYTE_OFFSET: u32 = 0x644;

/// NVN draw index byte offset in the constant buffer.
pub const NVN_DRAW_INDEX_BYTE_OFFSET: u32 = 0x648;

/// Support buffer binding index.
pub const SUPPORT_BUFFER_BINDING: u32 = 0;

/// Support buffer field indices (must match struct field order).
pub mod support_buffer_field {
    /// Alpha test parameters field index.
    pub const FRAGMENT_ALPHA_TEST: i32 = 0;
    /// Per-target BGRA flag array field index.
    pub const FRAGMENT_IS_BGRA: i32 = 1;
    /// Inverse viewport dimensions field index.
    pub const VIEWPORT_INVERSE: i32 = 2;
    /// Viewport size field index.
    pub const VIEWPORT_SIZE: i32 = 3;
    /// Fragment render scale count field index.
    pub const FRAGMENT_RENDER_SCALE_COUNT: i32 = 4;
    /// Render scale array field index.
    pub const RENDER_SCALE: i32 = 5;
    /// Transform feedback offset field index.
    pub const TFE_OFFSET: i32 = 6;
    /// Transform feedback vertex count field index.
    pub const TFE_VERTEX_COUNT: i32 = 7;
    /// 64-bit host `VkDeviceAddress` of the BDA 2-level page table L1 directory, with the masks
    /// of zero blend weights and enabled clip distances `(lo, hi, blend_zero, user_clip)`.
    pub const BDA_PAGE_TABLE_ADDR: i32 = 8;
    /// 64-bit host `VkDeviceAddress` of the compute shared-memory overflow scratch buffer `(lo, hi, max_wgs, 0)`.
    pub const SHARED_MEM_SCRATCH_ADDR: i32 = 9;
    /// Default outer tessellation levels `(outer[0], outer[1], outer[2], outer[3])` for passthrough TCS.
    pub const TESS_OUTER_LEVEL: i32 = 10;
    /// Default inner tessellation levels `(inner[0], inner[1], 0.0, 0.0)` for passthrough TCS.
    pub const TESS_INNER_LEVEL: i32 = 11;
}

/// Number of `FragmentIsBgra` entries.
pub const FRAGMENT_IS_BGRA_COUNT: usize = 8;

/// Maximum number of render scale entries (1 + 64 textures + 8 images).
pub const RENDER_SCALE_MAX_COUNT: usize = 73;

/// Size of one field slot (vec4 = 16 bytes).
pub const FIELD_SIZE: usize = 16;

/// 4-component vector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct Vector4<T> {
    /// X component.
    pub x: T,
    /// Y component.
    pub y: T,
    /// Z component.
    pub z: T,
    /// W component.
    pub w: T,
}

/// Support buffer layout matching the GPU UBO.
#[derive(Debug, Clone)]
#[repr(C)]
pub struct SupportBuffer {
    /// Alpha test parameters (compare op, reference, pad, pad).
    pub fragment_alpha_test: Vector4<i32>,
    /// Per-RT BGRA swizzle flags.
    pub fragment_is_bgra: [Vector4<i32>; FRAGMENT_IS_BGRA_COUNT],
    /// Viewport inverse dimensions.
    pub viewport_inverse: Vector4<f32>,
    /// Viewport size.
    pub viewport_size: Vector4<f32>,
    /// Fragment render scale count.
    pub fragment_render_scale_count: Vector4<i32>,
    /// Render scale values.
    pub render_scale: [Vector4<f32>; RENDER_SCALE_MAX_COUNT],
    /// Transform feedback offset.
    pub tfe_offset: Vector4<i32>,
    /// Transform feedback vertex count.
    pub tfe_vertex_count: Vector4<i32>,
    /// Host `VkDeviceAddress` of the 2-level BDA page-table L1 directory (`x=lo, y=hi`), with
    /// the blend zero mask in `z` and the enabled clip distances in `w`.
    pub bda_page_table_addr: Vector4<u32>,
    /// Host `VkDeviceAddress` of the compute shared-memory overflow scratch buffer (`x=lo, y=hi, z=max_wgs`).
    pub shared_mem_scratch_addr: Vector4<u32>,
    /// Default outer tessellation levels (`outer[0..4]`) for passthrough TCS.
    pub tess_outer_level: Vector4<f32>,
    /// Default inner tessellation levels (`inner[0..2], 0, 0`) for passthrough TCS.
    pub tess_inner_level: Vector4<f32>,
}

/// Byte offset constants for [`SupportBuffer`] fields.
impl SupportBuffer {
    /// UBO binding index for the support buffer.
    pub const BINDING: u32 = 0;

    /// Byte offset of `fragment_alpha_test`.
    pub const FRAGMENT_ALPHA_TEST_OFFSET: usize = core::mem::offset_of!(Self, fragment_alpha_test);
    /// Byte offset of `fragment_is_bgra`.
    pub const FRAGMENT_IS_BGRA_OFFSET: usize = core::mem::offset_of!(Self, fragment_is_bgra);
    /// Byte offset of `viewport_inverse`.
    pub const VIEWPORT_INVERSE_OFFSET: usize = core::mem::offset_of!(Self, viewport_inverse);
    /// Byte offset of `viewport_size`.
    pub const VIEWPORT_SIZE_OFFSET: usize = core::mem::offset_of!(Self, viewport_size);
    /// Byte offset of `fragment_render_scale_count`.
    pub const FRAGMENT_RENDER_SCALE_COUNT_OFFSET: usize =
        core::mem::offset_of!(Self, fragment_render_scale_count);
    /// Byte offset of `render_scale` (graphics render scale starts here).
    pub const GRAPHICS_RENDER_SCALE_OFFSET: usize = core::mem::offset_of!(Self, render_scale);
    /// Byte offset of compute render scale (graphics + one field).
    pub const COMPUTE_RENDER_SCALE_OFFSET: usize = Self::GRAPHICS_RENDER_SCALE_OFFSET + FIELD_SIZE;
    /// Byte offset of `tfe_offset`.
    pub const TFE_OFFSET_OFFSET: usize = core::mem::offset_of!(Self, tfe_offset);
    /// Byte offset of `tfe_vertex_count`.
    pub const TFE_VERTEX_COUNT_OFFSET: usize = core::mem::offset_of!(Self, tfe_vertex_count);
    /// Byte offset of `bda_page_table_addr`.
    pub const BDA_PAGE_TABLE_ADDR_OFFSET: usize = core::mem::offset_of!(Self, bda_page_table_addr);
    /// Byte offset of `shared_mem_scratch_addr`.
    pub const SHARED_MEM_SCRATCH_ADDR_OFFSET: usize =
        core::mem::offset_of!(Self, shared_mem_scratch_addr);
    /// Byte offset of `tess_outer_level`.
    pub const TESS_OUTER_LEVEL_OFFSET: usize = core::mem::offset_of!(Self, tess_outer_level);
    /// Byte offset of `tess_inner_level`.
    pub const TESS_INNER_LEVEL_OFFSET: usize = core::mem::offset_of!(Self, tess_inner_level);
}

impl SupportBuffer {
    /// Returns the structure type layout matching the GPU UBO.
    #[must_use]
    pub fn get_structure_type() -> StructureType {
        StructureType::new(vec![
            StructureField::new(AggregateType::U32, "alpha_test".to_owned(), 1),
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            StructureField::new(
                AggregateType::ARRAY.union(AggregateType::U32),
                "is_bgra".to_owned(),
                FRAGMENT_IS_BGRA_COUNT as i32,
            ),
            StructureField::new(
                AggregateType::VECTOR4.union(AggregateType::FP32),
                "viewport_inverse".to_owned(),
                1,
            ),
            StructureField::new(
                AggregateType::VECTOR4.union(AggregateType::FP32),
                "viewport_size".to_owned(),
                1,
            ),
            StructureField::new(AggregateType::S32, "frag_scale_count".to_owned(), 1),
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            StructureField::new(
                AggregateType::ARRAY.union(AggregateType::FP32),
                "render_scale".to_owned(),
                RENDER_SCALE_MAX_COUNT as i32,
            ),
            StructureField::new(
                AggregateType::VECTOR4.union(AggregateType::S32),
                "tfe_offset".to_owned(),
                1,
            ),
            StructureField::new(AggregateType::S32, "tfe_vertex_count".to_owned(), 1),
            StructureField::new(
                AggregateType::VECTOR4.union(AggregateType::U32),
                "bda_page_table_addr".to_owned(),
                1,
            ),
            StructureField::new(
                AggregateType::VECTOR4.union(AggregateType::U32),
                "shared_mem_scratch_addr".to_owned(),
                1,
            ),
            StructureField::new(
                AggregateType::VECTOR4.union(AggregateType::FP32),
                "tess_outer_level".to_owned(),
                1,
            ),
            StructureField::new(
                AggregateType::VECTOR4.union(AggregateType::FP32),
                "tess_inner_level".to_owned(),
                1,
            ),
        ])
    }
}

/// Vertex info buffer layout.
#[derive(Debug, Clone)]
#[repr(C)]
pub struct VertexInfoBuffer {
    /// Vertex counts (base vertex, base instance, vertex count, etc.).
    pub vertex_counts: Vector4<i32>,
    /// Geometry counts.
    pub geometry_counts: Vector4<i32>,
    /// Per-attribute vertex strides.
    pub vertex_strides: [Vector4<i32>; 32],
    /// Per-attribute vertex offsets.
    pub vertex_offsets: [Vector4<i32>; 32],
}

/// Byte offset constants for [`VertexInfoBuffer`] fields.
impl VertexInfoBuffer {
    /// Size in bytes of the whole buffer (C# `VertexInfoBuffer.RequiredSize`).
    pub const REQUIRED_SIZE: usize = core::mem::size_of::<Self>();
    /// Byte offset of `vertex_counts`.
    pub const VERTEX_COUNTS_OFFSET: usize = core::mem::offset_of!(Self, vertex_counts);
    /// Byte offset of `geometry_counts`.
    pub const GEOMETRY_COUNTS_OFFSET: usize = core::mem::offset_of!(Self, geometry_counts);
    /// Byte offset of `vertex_strides`.
    pub const VERTEX_STRIDES_OFFSET: usize = core::mem::offset_of!(Self, vertex_strides);
    /// Byte offset of `vertex_offsets`.
    pub const VERTEX_OFFSETS_OFFSET: usize = core::mem::offset_of!(Self, vertex_offsets);
}

impl VertexInfoBuffer {
    /// Returns the structure type descriptor matching the C# layout.
    #[must_use]
    pub fn get_structure_type() -> StructureType {
        use crate::translation::resource_reservations::MAX_VERTEX_BUFFER_TEXTURES;

        StructureType::new(vec![
            StructureField::new(
                AggregateType::VECTOR4.union(AggregateType::U32),
                "vertex_counts".to_owned(),
                1,
            ),
            StructureField::new(
                AggregateType::VECTOR4.union(AggregateType::U32),
                "geometry_counts".to_owned(),
                1,
            ),
            StructureField::new(
                AggregateType::ARRAY
                    .union(AggregateType::VECTOR4)
                    .union(AggregateType::U32),
                "vertex_strides".to_owned(),
                MAX_VERTEX_BUFFER_TEXTURES,
            ),
            StructureField::new(
                AggregateType::ARRAY
                    .union(AggregateType::VECTOR4)
                    .union(AggregateType::U32),
                "vertex_offsets".to_owned(),
                MAX_VERTEX_BUFFER_TEXTURES,
            ),
        ])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn support_buffer_layout_and_tess_level_offsets() {
        assert_eq!(core::mem::size_of::<SupportBuffer>(), 1456);
        assert_eq!(SupportBuffer::FRAGMENT_ALPHA_TEST_OFFSET, 0);
        assert_eq!(SupportBuffer::FRAGMENT_IS_BGRA_OFFSET, 16);
        assert_eq!(SupportBuffer::VIEWPORT_INVERSE_OFFSET, 144);
        assert_eq!(SupportBuffer::VIEWPORT_SIZE_OFFSET, 160);
        assert_eq!(SupportBuffer::FRAGMENT_RENDER_SCALE_COUNT_OFFSET, 176);
        assert_eq!(SupportBuffer::GRAPHICS_RENDER_SCALE_OFFSET, 192);
        assert_eq!(SupportBuffer::TFE_OFFSET_OFFSET, 1360);
        assert_eq!(SupportBuffer::TFE_VERTEX_COUNT_OFFSET, 1376);
        assert_eq!(SupportBuffer::BDA_PAGE_TABLE_ADDR_OFFSET, 1392);
        assert_eq!(SupportBuffer::SHARED_MEM_SCRATCH_ADDR_OFFSET, 1408);
        assert_eq!(SupportBuffer::TESS_OUTER_LEVEL_OFFSET, 1424);
        assert_eq!(SupportBuffer::TESS_INNER_LEVEL_OFFSET, 1440);

        let st = SupportBuffer::get_structure_type();
        assert_eq!(st.fields.len(), 12);
        assert_eq!(
            st.fields[support_buffer_field::TESS_OUTER_LEVEL as usize].name,
            "tess_outer_level"
        );
        assert_eq!(
            st.fields[support_buffer_field::TESS_INNER_LEVEL as usize].name,
            "tess_inner_level"
        );
    }
}
