// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! 3D engine state enums -- small zero-dependency enums from `ThreedClassState`.

/// Shader stage name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ShaderType {
    /// Vertex shader.
    Vertex = 0,
    /// Tessellation control shader.
    TessellationControl = 1,
    /// Tessellation evaluation shader.
    TessellationEvaluation = 2,
    /// Geometry shader.
    Geometry = 3,
    /// Fragment shader.
    Fragment = 4,
}

/// Condition for conditional rendering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Condition {
    /// Never render.
    Never = 0,
    /// Always render.
    Always = 1,
    /// Render if result is non-zero.
    ResultNonZero = 2,
    /// Render if equal.
    Equal = 3,
    /// Render if not equal.
    NotEqual = 4,
}

bitflags::bitflags! {
    /// Screen Y control flags.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct YControl: u32 {
        /// Negate the Y axis.
        const NEGATE_Y = 1 << 0;
        /// Flip triangle rasterization direction.
        const TRIANGLE_RAST_FLIP = 1 << 4;
    }
}

bitflags::bitflags! {
    /// View volume clip control flags.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct ViewVolumeClipControl: u32 {
        /// Force depth range to [0, 1].
        const FORCE_DEPTH_RANGE_ZERO_TO_ONE = 1 << 0;
        /// Disable depth clamp.
        const DEPTH_CLAMP_DISABLED = 1 << 11;
    }
}

/// Vertex attribute vector and component size.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum VertexAttribSize {
    /// 4x 32-bit components.
    Size32x4 = 0x01,
    /// 3x 32-bit components.
    Size32x3 = 0x02,
    /// 4x 16-bit components.
    Size16x4 = 0x03,
    /// 2x 32-bit components.
    Size32x2 = 0x04,
    /// 3x 16-bit components.
    Size16x3 = 0x05,
    /// 4x 8-bit components.
    Size8x4 = 0x0a,
    /// 2x 16-bit components.
    Size16x2 = 0x0f,
    /// 1x 32-bit component.
    Size32 = 0x12,
    /// 3x 8-bit components.
    Size8x3 = 0x13,
    /// 2x 8-bit components.
    Size8x2 = 0x18,
    /// 1x 16-bit component.
    Size16 = 0x1b,
    /// 1x 8-bit component.
    Size8 = 0x1d,
    /// Packed RGB10 A2 format.
    Rgb10A2 = 0x30,
    /// Packed RG11 B10 format.
    Rg11B10 = 0x31,
}

/// Vertex attribute component data type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum VertexAttribType {
    /// Signed normalized.
    Snorm = 1,
    /// Unsigned normalized.
    Unorm = 2,
    /// Signed integer.
    Sint = 3,
    /// Unsigned integer.
    Uint = 4,
    /// Unsigned scaled.
    Uscaled = 5,
    /// Signed scaled.
    Sscaled = 6,
    /// Floating point.
    Float = 7,
}

/// Blend microcode component enable flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum BlendUcodeEnable {
    /// Blend microcode disabled.
    Disabled = 0,
    /// Blend microcode enabled for RGB.
    EnableRgb = 1,
    /// Blend microcode enabled for alpha.
    EnableAlpha = 2,
    /// Blend microcode enabled for RGBA.
    EnableRgba = 3,
}
