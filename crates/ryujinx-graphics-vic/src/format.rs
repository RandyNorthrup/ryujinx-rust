// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! VIC pixel formats. Port of the subset of C#
//! `Ryujinx.Graphics.Vic.Types.PixelFormat` the reader/writer support.
//!
//! The full hardware enum has 75 entries; the VIC implementation only handles
//! NV12 input and the RGBA / NV12 outputs (others are logged as unsupported).
//! The discriminants are the hardware format indices (the 7-bit `SlotPixelFormat`
//! / `OutPixelFormat` field).

/// A VIC pixel format the reader or writer supports.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum PixelFormat {
    /// 8-bit RGBA, byte order `R, G, B, A`.
    A8B8G8R8 = 31,
    /// 8-bit BGRA, byte order `B, G, R, A`.
    A8R8G8B8 = 32,
    /// 8-bit RGBX, byte order `R, G, B, X`.
    X8B8G8R8 = 35,
    /// 8-bit BGRX, byte order `B, G, R, X`.
    X8R8G8B8 = 36,
    /// NV21: full-resolution Y plane + half-resolution interleaved V, U plane.
    Y8U8V8N420 = 67,
    /// NV12: full-resolution Y plane + half-resolution interleaved U, V plane.
    Y8V8U8N420 = 68,
    /// I420: full-resolution Y plane + separate half-resolution U and V planes.
    Y8U8V8P420 = 72,
}

impl PixelFormat {
    /// Maps a hardware format index to a supported [`PixelFormat`], or `None` if
    /// the format is not supported.
    #[must_use]
    pub const fn from_u32(value: u32) -> Option<Self> {
        match value {
            31 => Some(Self::A8B8G8R8),
            32 => Some(Self::A8R8G8B8),
            35 => Some(Self::X8B8G8R8),
            36 => Some(Self::X8R8G8B8),
            67 => Some(Self::Y8U8V8N420),
            68 => Some(Self::Y8V8U8N420),
            72 => Some(Self::Y8U8V8P420),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::PixelFormat;

    #[test]
    fn maps_supported_format_indices() {
        assert_eq!(PixelFormat::from_u32(68), Some(PixelFormat::Y8V8U8N420));
        assert_eq!(PixelFormat::from_u32(67), Some(PixelFormat::Y8U8V8N420));
        assert_eq!(PixelFormat::from_u32(72), Some(PixelFormat::Y8U8V8P420));
        assert_eq!(PixelFormat::from_u32(31), Some(PixelFormat::A8B8G8R8));
        assert_eq!(PixelFormat::from_u32(32), Some(PixelFormat::A8R8G8B8));
        assert_eq!(PixelFormat::from_u32(35), Some(PixelFormat::X8B8G8R8));
        assert_eq!(PixelFormat::from_u32(36), Some(PixelFormat::X8R8G8B8));
        assert_eq!(PixelFormat::from_u32(0), None); // A8, unsupported
    }

    #[test]
    fn discriminants_are_hardware_indices() {
        assert_eq!(PixelFormat::Y8V8U8N420 as u32, 68);
        assert_eq!(PixelFormat::Y8U8V8N420 as u32, 67);
        assert_eq!(PixelFormat::Y8U8V8P420 as u32, 72);
        assert_eq!(PixelFormat::A8B8G8R8 as u32, 31);
        assert_eq!(PixelFormat::X8R8G8B8 as u32, 36);
    }
}
