// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

/// Multisampled texture sample count mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum TextureMsaaMode {
    /// 1x1 (no MSAA).
    Ms1x1 = 0,
    /// 2x2 (4 samples).
    Ms2x2 = 2,
    /// 4x2 (8 samples).
    Ms4x2 = 4,
    /// 2x1 (2 samples).
    Ms2x1 = 5,
    /// 4x4 (16 samples).
    Ms4x4 = 6,
}

/// MSAA mode conversion utilities.
pub struct TextureMsaaModeConverter;

impl TextureMsaaModeConverter {
    /// Returns the total number of samples.
    #[must_use]
    pub const fn samples_count(mode: TextureMsaaMode) -> u32 {
        match mode {
            TextureMsaaMode::Ms2x1 => 2,
            TextureMsaaMode::Ms2x2 => 4,
            TextureMsaaMode::Ms4x2 => 8,
            TextureMsaaMode::Ms4x4 => 16,
            TextureMsaaMode::Ms1x1 => 1,
        }
    }

    /// Returns the number of samples in the X direction.
    #[must_use]
    pub const fn samples_in_x(mode: TextureMsaaMode) -> u32 {
        match mode {
            TextureMsaaMode::Ms2x1 | TextureMsaaMode::Ms2x2 => 2,
            TextureMsaaMode::Ms4x2 | TextureMsaaMode::Ms4x4 => 4,
            TextureMsaaMode::Ms1x1 => 1,
        }
    }

    /// Returns the number of samples in the Y direction.
    #[must_use]
    pub const fn samples_in_y(mode: TextureMsaaMode) -> u32 {
        match mode {
            TextureMsaaMode::Ms2x1 | TextureMsaaMode::Ms1x1 => 1,
            TextureMsaaMode::Ms2x2 | TextureMsaaMode::Ms4x2 => 2,
            TextureMsaaMode::Ms4x4 => 4,
        }
    }
}
