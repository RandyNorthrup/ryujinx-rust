// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! 3D engine state data structs -- small types from `ThreedClassState`.

use super::state_enums::{ShaderType, VertexAttribSize, VertexAttribType};
use crate::engine::types::{Boolean32, GpuVa};
use ryujinx_graphics_gal::enums::ViewportSwizzle;

/// Viewport transform parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct ViewportTransform {
    /// X axis scale.
    pub scale_x: f32,
    /// Y axis scale.
    pub scale_y: f32,
    /// Z axis scale.
    pub scale_z: f32,
    /// X axis translation.
    pub translate_x: f32,
    /// Y axis translation.
    pub translate_y: f32,
    /// Z axis translation.
    pub translate_z: f32,
    /// Packed swizzle bits.
    pub swizzle: u32,
    /// Subpixel precision bias.
    pub subpixel_precision_bias: u32,
}

impl ViewportTransform {
    /// Unpacks viewport swizzle of position X.
    #[must_use]
    pub const fn unpack_swizzle_x(&self) -> ViewportSwizzle {
        unsafe { core::mem::transmute((self.swizzle & 7) as u8) }
    }

    /// Unpacks viewport swizzle of position Y.
    #[must_use]
    pub const fn unpack_swizzle_y(&self) -> ViewportSwizzle {
        unsafe { core::mem::transmute(((self.swizzle >> 4) & 7) as u8) }
    }

    /// Unpacks viewport swizzle of position Z.
    #[must_use]
    pub const fn unpack_swizzle_z(&self) -> ViewportSwizzle {
        unsafe { core::mem::transmute(((self.swizzle >> 8) & 7) as u8) }
    }

    /// Unpacks viewport swizzle of position W.
    #[must_use]
    pub const fn unpack_swizzle_w(&self) -> ViewportSwizzle {
        unsafe { core::mem::transmute(((self.swizzle >> 12) & 7) as u8) }
    }
}

// SAFETY: every field is `f32` or `u32`, none of which has an invalid bit
// pattern, so the whole struct is valid for any byte contents -- it can be
// read by value from the register file via `DeviceState::field`.
unsafe impl ryujinx_graphics_device::RegisterField for ViewportTransform {}

/// Viewport extents for clipping + depth range.
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct ViewportExtents {
    /// X offset.
    pub x: u16,
    /// Width.
    pub width: u16,
    /// Y offset.
    pub y: u16,
    /// Height.
    pub height: u16,
    /// Near depth plane.
    pub depth_near: f32,
    /// Far depth plane.
    pub depth_far: f32,
}

// SAFETY: every field is `u16` or `f32`, none of which has an invalid bit pattern, so the whole
// struct is valid for any byte contents -- it can be read by value from the
// register file via `DeviceState::field`.
unsafe impl ryujinx_graphics_device::RegisterField for ViewportExtents {}

/// Vertex buffer attribute state (packed u32).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct VertexAttribState {
    /// Packed attribute descriptor.
    pub attribute: u32,
}

impl VertexAttribState {
    /// Unpacks the vertex buffer index this attribute belongs to.
    #[must_use]
    pub const fn unpack_buffer_index(&self) -> i32 {
        (self.attribute & 0x1f) as i32
    }

    /// Returns `true` if the attribute is constant.
    #[must_use]
    pub const fn unpack_is_constant(&self) -> bool {
        (self.attribute & 0x40) != 0
    }

    /// Unpacks the byte offset within the vertex buffer.
    #[must_use]
    pub const fn unpack_offset(&self) -> i32 {
        ((self.attribute >> 7) & 0x3fff) as i32
    }

    /// Unpacks the raw Maxwell format integer.
    #[must_use]
    pub const fn unpack_format(&self) -> u32 {
        self.attribute & 0x3fe0_0000
    }

    /// Unpacks the attribute size enum.
    ///
    /// The guest can write size codes with no enum equivalent; those fall back
    /// to `Size32x4`, which matches none of the size-specific checks -- the
    /// same outcome the C# open enum produces for unknown codes.
    #[must_use]
    pub const fn unpack_size(&self) -> VertexAttribSize {
        match (self.attribute >> 21) & 0x3f {
            0x01 => VertexAttribSize::Size32x4,
            0x02 => VertexAttribSize::Size32x3,
            0x03 => VertexAttribSize::Size16x4,
            0x04 => VertexAttribSize::Size32x2,
            0x05 => VertexAttribSize::Size16x3,
            0x0a => VertexAttribSize::Size8x4,
            0x0f => VertexAttribSize::Size16x2,
            0x12 => VertexAttribSize::Size32,
            0x13 => VertexAttribSize::Size8x3,
            0x18 => VertexAttribSize::Size8x2,
            0x1b => VertexAttribSize::Size16,
            0x1d => VertexAttribSize::Size8,
            0x30 => VertexAttribSize::Rgb10A2,
            0x31 => VertexAttribSize::Rg11B10,
            _ => VertexAttribSize::Size32x4,
        }
    }

    /// Unpacks the attribute component type.
    ///
    /// The guest can write type codes with no enum equivalent (e.g. 0); those
    /// fall back to `Float`, which matches none of the integer/scaled-specific
    /// checks -- the same outcome the C# open enum produces for unknown codes.
    #[must_use]
    pub const fn unpack_type(&self) -> VertexAttribType {
        match (self.attribute >> 27) & 7 {
            1 => VertexAttribType::Snorm,
            2 => VertexAttribType::Unorm,
            3 => VertexAttribType::Sint,
            4 => VertexAttribType::Uint,
            5 => VertexAttribType::Uscaled,
            6 => VertexAttribType::Sscaled,
            _ => VertexAttribType::Float,
        }
    }
}

// SAFETY: the struct is a transparent wrapper over a single `u32`, which has
// no invalid bit pattern, so a `VertexAttribState` is valid for any byte
// contents -- it may be read by value from the register file via
// `DeviceState::field`.
unsafe impl ryujinx_graphics_device::RegisterField for VertexAttribState {}

/// Non-indexed draw state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct VertexBufferDrawState {
    /// First vertex index.
    pub first: i32,
    /// Number of vertices.
    pub count: i32,
}

// SAFETY: every field is `i32`, none of which has an invalid bit pattern, so the whole
// struct is valid for any byte contents -- it can be read by value from the
// register file via `DeviceState::field`.
unsafe impl ryujinx_graphics_device::RegisterField for VertexBufferDrawState {}

/// Clear color components.
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct ClearColors {
    /// Red.
    pub red: f32,
    /// Green.
    pub green: f32,
    /// Blue.
    pub blue: f32,
    /// Alpha.
    pub alpha: f32,
}

/// Depth bias (polygon offset) enable flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct DepthBiasState {
    /// Enable depth bias for point primitives.
    pub point_enable: Boolean32,
    /// Enable depth bias for line primitives.
    pub line_enable: Boolean32,
    /// Enable depth bias for filled primitives.
    pub fill_enable: Boolean32,
}

// SAFETY: every field is `Boolean32` (a transparent `u32`), none of which has an invalid bit pattern, so the whole
// struct is valid for any byte contents -- it can be read by value from the
// register file via `DeviceState::field`.
unsafe impl ryujinx_graphics_device::RegisterField for DepthBiasState {}

/// Scissor test state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct ScissorState {
    /// Enable scissor test.
    pub enable: Boolean32,
    /// Left X coordinate.
    pub x1: u16,
    /// Right X coordinate.
    pub x2: u16,
    /// Top Y coordinate.
    pub y1: u16,
    /// Bottom Y coordinate.
    pub y2: u16,
    /// Padding.
    pub padding: u32,
}

// SAFETY: every field is `Boolean32`, `u16`, or `u32`, none of which has an invalid bit pattern, so the whole
// struct is valid for any byte contents -- it can be read by value from the
// register file via `DeviceState::field`.
unsafe impl ryujinx_graphics_device::RegisterField for ScissorState {}

/// Screen scissor state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct ScreenScissorState {
    /// X offset.
    pub x: u16,
    /// Width.
    pub width: u16,
    /// Y offset.
    pub y: u16,
    /// Height.
    pub height: u16,
}

// SAFETY: every field is `u16`, none of which has an invalid bit pattern, so the whole
// struct is valid for any byte contents -- it can be read by value from the
// register file via `DeviceState::field`.
unsafe impl ryujinx_graphics_device::RegisterField for ScreenScissorState {}

/// Stencil back test masks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct StencilBackMasks {
    /// Reference value.
    pub func_ref: i32,
    /// Read mask.
    pub mask: i32,
    /// Write mask.
    pub func_mask: i32,
}

// SAFETY: every field is `i32`, none of which has an invalid bit pattern, so the whole
// struct is valid for any byte contents -- it can be read by value from the
// register file via `DeviceState::field`.
unsafe impl ryujinx_graphics_device::RegisterField for StencilBackMasks {}

/// 3D texture size with layered flag.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct Size3D {
    /// Width.
    pub width: i32,
    /// Height.
    pub height: i32,
    /// Depth.
    pub depth: u16,
    /// Flags (bit 0: non-layered if set).
    pub flags: u16,
}

// SAFETY: every field is `i32` or `u16`, none of which has an invalid bit pattern, so the whole
// struct is valid for any byte contents -- it can be read by value from the
// register file via `DeviceState::field`.
unsafe impl ryujinx_graphics_device::RegisterField for Size3D {}

impl Size3D {
    /// Returns `true` if the texture is layered.
    #[must_use]
    pub const fn unpack_is_layered(&self) -> bool {
        (self.flags & 1) == 0
    }
}

/// Render target draw buffer control (packed u32).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct RtControl {
    /// Packed bits.
    pub packed: u32,
}

// SAFETY: the struct is a transparent wrapper over a single `u32`, none of which has an invalid bit pattern, so the whole
// struct is valid for any byte contents -- it can be read by value from the
// register file via `DeviceState::field`.
unsafe impl ryujinx_graphics_device::RegisterField for RtControl {}

impl RtControl {
    /// Unpacks the number of active draw buffers.
    #[must_use]
    pub const fn unpack_count(&self) -> i32 {
        (self.packed & 0xf) as i32
    }

    /// Unpacks the color attachment index for draw buffer `index`.
    #[must_use]
    pub const fn unpack_permutation_index(&self, index: i32) -> i32 {
        ((self.packed >> (4 + index * 3)) & 7) as i32
    }
}

/// Render target color channel write mask (packed u32).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct RtColorMask {
    /// Packed mask bits.
    pub packed: u32,
}

// SAFETY: the struct is a transparent wrapper over a single `u32`, none of which has an invalid bit pattern, so the whole
// struct is valid for any byte contents -- it can be read by value from the
// register file via `DeviceState::field`.
unsafe impl ryujinx_graphics_device::RegisterField for RtColorMask {}

impl RtColorMask {
    /// Creates from packed value.
    #[must_use]
    pub const fn new(packed: u32) -> Self {
        Self { packed }
    }

    /// Red channel write enabled.
    #[must_use]
    pub const fn unpack_red(&self) -> bool {
        (self.packed & 0x1) != 0
    }

    /// Green channel write enabled.
    #[must_use]
    pub const fn unpack_green(&self) -> bool {
        (self.packed & 0x10) != 0
    }

    /// Blue channel write enabled.
    #[must_use]
    pub const fn unpack_blue(&self) -> bool {
        (self.packed & 0x100) != 0
    }

    /// Alpha channel write enabled.
    #[must_use]
    pub const fn unpack_alpha(&self) -> bool {
        (self.packed & 0x1000) != 0
    }
}

/// RGB color components as half-precision floats packed in u32.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct RgbHalf {
    /// Red component (lower 16 bits are f16).
    pub r: u32,
    /// Green component (lower 16 bits are f16).
    pub g: u32,
    /// Blue component (lower 16 bits are f16).
    pub b: u32,
    /// Padding.
    pub padding: u32,
}

// SAFETY: every field is `u32`, none of which has an invalid bit pattern, so the whole
// struct is valid for any byte contents -- it can be read by value from the
// register file via `DeviceState::field`.
unsafe impl ryujinx_graphics_device::RegisterField for RgbHalf {}

impl RgbHalf {
    /// Unpacks the red component as `f16` bits.
    #[must_use]
    pub const fn unpack_r_bits(&self) -> u16 {
        self.r as u16
    }

    /// Unpacks the green component as `f16` bits.
    #[must_use]
    pub const fn unpack_g_bits(&self) -> u16 {
        self.g as u16
    }

    /// Unpacks the blue component as `f16` bits.
    #[must_use]
    pub const fn unpack_b_bits(&self) -> u16 {
        self.b as u16
    }
}

/// Texture or sampler pool state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct PoolState {
    /// GPU virtual address of the pool.
    pub address: GpuVa,
    /// Maximum entry ID.
    pub maximum_id: i32,
}

// SAFETY: every field is `GpuVa` (two `u32`s) or `i32`, none of which has an invalid bit pattern, so the whole
// struct is valid for any byte contents -- it can be read by value from the
// register file via `DeviceState::field`.
unsafe impl ryujinx_graphics_device::RegisterField for PoolState {}

/// Primitive restart state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct PrimitiveRestartState {
    /// Enable primitive restart.
    pub enable: Boolean32,
    /// Restart index value.
    pub index: i32,
}

// SAFETY: every field is `Boolean32` (a transparent `u32`) or `i32`, none of which has an invalid bit pattern, so the whole
// struct is valid for any byte contents -- it can be read by value from the
// register file via `DeviceState::field`.
unsafe impl ryujinx_graphics_device::RegisterField for PrimitiveRestartState {}

/// Vertex buffer state (control word + address + divisor).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct VertexBufferState {
    /// Packed control (stride in bits 0..12, enable in bit 12).
    pub control: u32,
    /// GPU virtual address.
    pub address: GpuVa,
    /// Instance divisor.
    pub divisor: i32,
}

impl VertexBufferState {
    /// Unpacks the stride in bytes per vertex.
    #[must_use]
    pub const fn unpack_stride(&self) -> i32 {
        (self.control & 0xfff) as i32
    }

    /// Returns `true` if this vertex buffer is enabled.
    #[must_use]
    pub const fn unpack_enable(&self) -> bool {
        (self.control & (1 << 12)) != 0
    }
}

// SAFETY: every field is `u32`, `GpuVa` (two `u32`s), or `i32`, none of which
// has an invalid bit pattern, so the whole struct is valid for any byte
// contents -- it can be read by value from the register file via
// `DeviceState::field`.
unsafe impl ryujinx_graphics_device::RegisterField for VertexBufferState {}

/// Graphics shader stage state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct ShaderState {
    /// Packed control (bit 0 = enable).
    pub control: u32,
    /// Offset from shader base address.
    pub offset: u32,
    /// Unknown field.
    pub unknown_0x8: u32,
    /// Maximum register count.
    pub max_registers: i32,
    /// Shader stage type.
    pub shader_type: ShaderType,
    /// Ampere 64-bit shader program GPU virtual address (`0x2014`/`0x2018`:
    /// `NVC797_SET_PIPELINE_PROGRAM_ADDRESS_A/B`).
    pub program_address: GpuVa,
    /// Padding to 64 bytes.
    _pad: [u32; 9],
}

impl ShaderState {
    /// Returns `true` if the shader stage is enabled.
    /// Must be ignored for vertex shaders (always enabled).
    #[must_use]
    pub const fn unpack_enable(&self) -> bool {
        (self.control & 1) != 0
    }
}

/// Uniform buffer state for the currently active UBO.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct UniformBufferState {
    /// Buffer size.
    pub size: i32,
    /// GPU virtual address.
    pub address: GpuVa,
    /// Write offset.
    pub offset: i32,
}

// SAFETY: every field is `i32` or `GpuVa` (two `u32`s), none of which has an
// invalid bit pattern, so the whole struct is valid for any byte contents --
// it can be read by value from the register file via `DeviceState::field`.
unsafe impl ryujinx_graphics_device::RegisterField for UniformBufferState {}

/// Transform feedback buffer state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct TfBufferState {
    /// Enable flag.
    pub enable: Boolean32,
    /// GPU virtual address.
    pub address: GpuVa,
    /// Buffer size.
    pub size: i32,
    /// Write offset.
    pub offset: i32,
    /// Padding.
    _pad: [u32; 3],
}

// SAFETY: every field is `Boolean32`, `GpuVa`, `i32`, or `u32` padding, none of which has an invalid bit pattern, so the whole
// struct is valid for any byte contents -- it can be read by value from the
// register file via `DeviceState::field`.
unsafe impl ryujinx_graphics_device::RegisterField for TfBufferState {}

/// Transform feedback state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct TfState {
    /// Buffer index.
    pub buffer_index: i32,
    /// Number of varyings.
    pub varyings_count: i32,
    /// Stride.
    pub stride: i32,
    /// Padding.
    pub padding: u32,
}

// SAFETY: every field is `i32` or `u32`, none of which has an invalid bit pattern, so the whole
// struct is valid for any byte contents -- it can be read by value from the
// register file via `DeviceState::field`.
unsafe impl ryujinx_graphics_device::RegisterField for TfState {}

/// Tessellation mode packed register.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(C)]
pub struct TessMode {
    /// Packed u32.
    pub packed: u32,
}

// SAFETY: the struct wraps a single `u32`, none of which has an invalid bit pattern, so the whole
// struct is valid for any byte contents -- it can be read by value from the
// register file via `DeviceState::field`.
unsafe impl ryujinx_graphics_device::RegisterField for TessMode {}

impl TessMode {
    /// Unpacks tessellation abstract patch type.
    #[must_use]
    pub const fn unpack_patch_type(&self) -> ryujinx_graphics_shader::enums::TessPatchType {
        unsafe { core::mem::transmute((self.packed & 3) as u8) }
    }

    /// Unpacks spacing between tessellated vertices.
    #[must_use]
    pub const fn unpack_spacing(&self) -> ryujinx_graphics_shader::enums::TessSpacing {
        unsafe { core::mem::transmute(((self.packed >> 4) & 3) as u8) }
    }

    /// Unpacks primitive winding order. True = clockwise.
    #[must_use]
    pub const fn unpack_cw(&self) -> bool {
        (self.packed & (1 << 8)) != 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vertex_attrib_state_unpack() {
        // buffer_index=5, is_constant=true, offset=0x100, size=Size32x2(4), type=Float(7)
        let packed = 5 | (1 << 6) | (0x100 << 7) | (4u32 << 21) | (7u32 << 27);
        let state = VertexAttribState { attribute: packed };
        assert_eq!(state.unpack_buffer_index(), 5);
        assert!(state.unpack_is_constant());
        assert_eq!(state.unpack_offset(), 0x100);
        assert_eq!(state.unpack_size(), VertexAttribSize::Size32x2);
        assert_eq!(state.unpack_type(), VertexAttribType::Float);
    }

    #[test]
    fn rt_control_unpack() {
        // count=4, permutation: [1, 2, 3, 0]
        let packed = 4 | (1 << 4) | (2 << 7) | (3 << 10);
        let rc = RtControl { packed };
        assert_eq!(rc.unpack_count(), 4);
        assert_eq!(rc.unpack_permutation_index(0), 1);
        assert_eq!(rc.unpack_permutation_index(1), 2);
        assert_eq!(rc.unpack_permutation_index(2), 3);
        assert_eq!(rc.unpack_permutation_index(3), 0);
    }

    #[test]
    fn rt_color_mask_unpack() {
        let mask = RtColorMask::new(0x1111); // all channels
        assert!(mask.unpack_red());
        assert!(mask.unpack_green());
        assert!(mask.unpack_blue());
        assert!(mask.unpack_alpha());

        let mask2 = RtColorMask::new(0x0100); // blue only
        assert!(!mask2.unpack_red());
        assert!(!mask2.unpack_green());
        assert!(mask2.unpack_blue());
        assert!(!mask2.unpack_alpha());
    }

    #[test]
    fn viewport_transform_swizzle() {
        // X=PositiveX(0), Y=NegativeY(3), Z=PositiveZ(4), W=PositiveW(6)
        let swizzle = (3 << 4) | (4 << 8) | (6 << 12);
        let vp = ViewportTransform {
            scale_x: 1.0,
            scale_y: 1.0,
            scale_z: 1.0,
            translate_x: 0.0,
            translate_y: 0.0,
            translate_z: 0.0,
            swizzle,
            subpixel_precision_bias: 0,
        };
        assert_eq!(vp.unpack_swizzle_x(), ViewportSwizzle::PositiveX);
        assert_eq!(vp.unpack_swizzle_y(), ViewportSwizzle::NegativeY);
        assert_eq!(vp.unpack_swizzle_z(), ViewportSwizzle::PositiveZ);
        assert_eq!(vp.unpack_swizzle_w(), ViewportSwizzle::PositiveW);
    }

    #[test]
    fn vertex_buffer_state_unpack() {
        let vb = VertexBufferState {
            control: 64 | (1 << 12), // stride=64, enabled
            address: GpuVa {
                high: 0,
                low: 0x1000,
            },
            divisor: 1,
        };
        assert_eq!(vb.unpack_stride(), 64);
        assert!(vb.unpack_enable());
    }

    #[test]
    fn size3d_layered() {
        let s = Size3D {
            width: 256,
            height: 256,
            depth: 6,
            flags: 0, // layered (bit 0 == 0)
        };
        assert!(s.unpack_is_layered());

        let s2 = Size3D { flags: 1, ..s }; // not layered
        assert!(!s2.unpack_is_layered());
    }
}
