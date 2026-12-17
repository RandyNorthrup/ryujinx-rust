// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

/// Texture descriptor type -- specifies the texture memory layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum TextureDescriptorType {
    /// Buffer texture.
    Buffer = 0,
    /// Linear with color key.
    LinearColorKey = 1,
    /// Linear layout.
    Linear = 2,
    /// Block linear layout.
    BlockLinear = 3,
    /// Block linear with color key.
    BlockLinearColorKey = 4,
}
