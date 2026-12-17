// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

/// 12-byte pixel type for formats with 12 bytes per pixel (e.g. RGB32F).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct Bpp12Pixel {
    /// First 4-byte element.
    pub elem1: u32,
    /// Second 4-byte element.
    pub elem2: u32,
    /// Third 4-byte element.
    pub elem3: u32,
}
