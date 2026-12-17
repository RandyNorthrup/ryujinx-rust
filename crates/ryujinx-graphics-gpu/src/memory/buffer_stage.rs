// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

use ryujinx_graphics_shader::enums::ShaderStage;
use ryujinx_graphics_shader::enums::{BufferUsageFlags, TextureUsageFlags};

/// Pipeline stages that can modify buffer data, plus storage usage flags.
///
/// Must match [`ShaderStage`] for the shader stages (compute=0, vertex=1, etc.).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum BufferStage {
    /// Compute stage.
    Compute = 0,
    /// Vertex stage.
    Vertex = 1,
    /// Tessellation control stage.
    TessellationControl = 2,
    /// Tessellation evaluation stage.
    TessellationEvaluation = 3,
    /// Geometry stage.
    Geometry = 4,
    /// Fragment stage.
    Fragment = 5,
    /// Indirect dispatch/draw.
    Indirect = 6,
    /// Vertex buffer binding.
    VertexBuffer = 7,
    /// Index buffer binding.
    IndexBuffer = 8,
    /// Copy operation.
    Copy = 9,
    /// Transform feedback.
    TransformFeedback = 10,
    /// Internal use.
    Internal = 11,
    /// No stage.
    None = 12,
}

impl BufferStage {
    /// Convert a raw `u8` to a [`BufferStage`].
    ///
    /// Values that do not correspond to a known variant map to [`BufferStage::None`].
    #[must_use]
    pub const fn from_u8(val: u8) -> Self {
        match val {
            0 => Self::Compute,
            1 => Self::Vertex,
            2 => Self::TessellationControl,
            3 => Self::TessellationEvaluation,
            4 => Self::Geometry,
            5 => Self::Fragment,
            6 => Self::Indirect,
            7 => Self::VertexBuffer,
            8 => Self::IndexBuffer,
            9 => Self::Copy,
            10 => Self::TransformFeedback,
            11 => Self::Internal,
            _ => Self::None,
        }
    }

    /// Convert a 0-based graphics stage index to a [`BufferStage`].
    ///
    /// Index 0 = Vertex, 1 = `TessellationControl`, 2 = `TessellationEvaluation`,
    /// 3 = Geometry, 4 = Fragment.
    #[must_use]
    pub const fn from_graphics_stage_index(index: usize) -> Self {
        Self::from_u8((index as u8).wrapping_add(1))
    }
}

/// Bitmask constants for [`BufferStage`].
pub mod buffer_stage_masks {
    /// Mask for the stage portion.
    pub const STAGE_MASK: u8 = 0x3f;
    /// Mask for the storage portion.
    pub const STORAGE_MASK: u8 = 0xc0;
    /// Storage read flag.
    pub const STORAGE_READ: u8 = 0x40;
    /// Storage write flag.
    pub const STORAGE_WRITE: u8 = 0x80;
    /// Storage atomic flag (read | write).
    #[allow(dead_code)]
    pub const STORAGE_ATOMIC: u8 = 0xc0;
}

/// Utility methods to convert shader stages and binding flags into buffer stages.
pub struct BufferStageUtils;

impl BufferStageUtils {
    /// Converts a [`ShaderStage`] to a [`BufferStage`] raw value.
    #[must_use]
    pub const fn from_shader_stage(stage: ShaderStage) -> u8 {
        stage as u8
    }

    /// Converts a shader stage index (0-based) to a [`BufferStage`] raw value.
    #[must_use]
    pub const fn from_shader_stage_index(stage_index: u8) -> u8 {
        stage_index + 1
    }

    /// Derives storage flags from buffer usage flags.
    #[must_use]
    pub const fn from_buffer_usage(flags: BufferUsageFlags) -> u8 {
        if flags.contains(BufferUsageFlags::WRITE) {
            buffer_stage_masks::STORAGE_WRITE
        } else {
            buffer_stage_masks::STORAGE_READ
        }
    }

    /// Derives storage flags from texture usage flags.
    #[must_use]
    pub const fn from_texture_usage(flags: TextureUsageFlags) -> u8 {
        if flags.contains(TextureUsageFlags::IMAGE_STORE) {
            buffer_stage_masks::STORAGE_WRITE
        } else {
            buffer_stage_masks::STORAGE_READ
        }
    }

    /// Computes the combined stage + storage byte for a texture buffer binding.
    #[must_use]
    pub const fn texture_buffer(shader_stage: ShaderStage, flags: TextureUsageFlags) -> u8 {
        Self::from_shader_stage(shader_stage) | Self::from_texture_usage(flags)
    }

    /// Computes the combined stage + storage byte for a graphics storage buffer.
    #[must_use]
    pub const fn graphics_storage(stage_index: u8, flags: BufferUsageFlags) -> u8 {
        Self::from_shader_stage_index(stage_index) | Self::from_buffer_usage(flags)
    }

    /// Computes the combined stage + storage byte for a compute storage buffer.
    #[must_use]
    pub const fn compute_storage(flags: BufferUsageFlags) -> u8 {
        BufferStage::Compute as u8 | Self::from_buffer_usage(flags)
    }
}
