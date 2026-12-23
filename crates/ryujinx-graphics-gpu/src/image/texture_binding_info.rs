// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

use super::FormatInfo;
use ryujinx_graphics_gal::Target;
use ryujinx_graphics_shader::enums::TextureUsageFlags;

/// Texture binding information for shader access.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextureBindingInfo {
    /// Shader sampler target type.
    pub target: Target,
    /// For images, the format specified on the shader.
    pub format_info: FormatInfo,
    /// Shader texture host set index.
    pub set: i32,
    /// Shader texture host binding point.
    pub binding: i32,
    /// Array length (1 = not an array).
    pub array_length: i32,
    /// Constant buffer slot with the texture handle.
    pub cbuf_slot: i32,
    /// Index of the texture handle on the constant buffer.
    pub handle: i32,
    /// Texture usage flags.
    pub flags: TextureUsageFlags,
    /// If `true`, this binding is for a sampler only.
    pub is_sampler_only: bool,
}

impl TextureBindingInfo {
    /// Creates a new texture binding info.
    #[must_use]
    pub const fn new(
        target: Target,
        format_info: FormatInfo,
        set: i32,
        binding: i32,
        array_length: i32,
        cbuf_slot: i32,
        handle: i32,
        flags: TextureUsageFlags,
    ) -> Self {
        Self {
            target,
            format_info,
            set,
            binding,
            array_length,
            cbuf_slot,
            handle,
            flags,
            is_sampler_only: false,
        }
    }

    /// Creates a new sampler-only binding info.
    #[must_use]
    pub const fn new_sampler_only(
        target: Target,
        set: i32,
        binding: i32,
        array_length: i32,
        cbuf_slot: i32,
        handle: i32,
        flags: TextureUsageFlags,
    ) -> Self {
        Self {
            target,
            format_info: FormatInfo::INVALID,
            set,
            binding,
            array_length,
            cbuf_slot,
            handle,
            flags,
            is_sampler_only: true,
        }
    }
}
