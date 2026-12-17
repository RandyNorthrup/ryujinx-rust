// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

/// Scale mode for a texture.
///
/// Blacklisted textures cannot be scaled, eligible textures have not been
/// scaled yet, scaled textures have been scaled, and undesired textures
/// stay at 1x until they must match a scaled texture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum TextureScaleMode {
    /// Eligible for scaling but not yet scaled.
    Eligible = 0,
    /// Already scaled.
    Scaled = 1,
    /// Cannot be scaled.
    Blacklisted = 2,
    /// Will stay at 1x unless forced.
    Undesired = 3,
}
