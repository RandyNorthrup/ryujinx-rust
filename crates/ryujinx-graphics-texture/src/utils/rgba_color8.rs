// SPDX-License-Identifier: MIT
//! 8-bit-per-channel RGBA color, packed as 4 bytes in RGBA order.
//!
//! Ported from C# `Ryujinx.Graphics.Texture.Utils.RgbaColor8`.

use super::rgba_color32::RgbaColor32;

/// An RGBA color with 8 bits per channel (one byte each).
///
/// Memory layout is `[R, G, B, A]` (little-endian u32: `A<<24 | B<<16 | G<<8 | R`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[repr(C)]
pub struct RgbaColor8 {
    /// Red channel.
    pub r: u8,
    /// Green channel.
    pub g: u8,
    /// Blue channel.
    pub b: u8,
    /// Alpha channel.
    pub a: u8,
}

impl RgbaColor8 {
    /// Creates a new color from individual channel values.
    pub const fn new(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self { r, g, b, a }
    }

    /// Re-interprets a little-endian `u32` as an `RgbaColor8`.
    ///
    /// Byte 0 = R, byte 1 = G, byte 2 = B, byte 3 = A.
    pub const fn from_u32(color: u32) -> Self {
        Self {
            r: color as u8,
            g: (color >> 8) as u8,
            b: (color >> 16) as u8,
            a: (color >> 24) as u8,
        }
    }

    /// Packs back into a little-endian `u32`.
    pub const fn to_u32(self) -> u32 {
        (self.r as u32) | ((self.g as u32) << 8) | ((self.b as u32) << 16) | ((self.a as u32) << 24)
    }

    /// Returns channel by index: 0=R, 1=G, 2=B, 3=A.
    ///
    /// # Panics
    /// Panics if `index > 3`.
    pub const fn get_component(self, index: usize) -> u8 {
        match index {
            0 => self.r,
            1 => self.g,
            2 => self.b,
            3 => self.a,
            _ => panic!("RgbaColor8::get_component index out of range"),
        }
    }

    /// Widens each channel to `i32`, producing an `RgbaColor32`.
    pub const fn get_color32(self) -> RgbaColor32 {
        RgbaColor32::new(self.r as i32, self.g as i32, self.b as i32, self.a as i32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_u32_roundtrip() {
        let c = RgbaColor8::new(10, 20, 30, 40);
        let packed = c.to_u32();
        let c2 = RgbaColor8::from_u32(packed);
        assert_eq!(c, c2);
    }

    #[test]
    fn from_u32_known_value() {
        // 0xFF804020 -> A=0xFF, B=0x80, G=0x40, R=0x20
        let c = RgbaColor8::from_u32(0xFF804020);
        assert_eq!(c.r, 0x20);
        assert_eq!(c.g, 0x40);
        assert_eq!(c.b, 0x80);
        assert_eq!(c.a, 0xFF);
    }

    #[test]
    fn get_component_channels() {
        let c = RgbaColor8::new(1, 2, 3, 4);
        assert_eq!(c.get_component(0), 1);
        assert_eq!(c.get_component(1), 2);
        assert_eq!(c.get_component(2), 3);
        assert_eq!(c.get_component(3), 4);
    }

    #[test]
    fn get_color32_widens() {
        let c = RgbaColor8::new(100, 200, 50, 255);
        let c32 = c.get_color32();
        assert_eq!(c32.r, 100);
        assert_eq!(c32.g, 200);
        assert_eq!(c32.b, 50);
        assert_eq!(c32.a, 255);
    }

    #[test]
    fn zero_color() {
        assert_eq!(RgbaColor8::from_u32(0), RgbaColor8::default());
    }

    #[test]
    fn max_color_roundtrip() {
        let c = RgbaColor8::new(255, 255, 255, 255);
        assert_eq!(c.to_u32(), 0xFFFFFFFF);
        assert_eq!(RgbaColor8::from_u32(0xFFFFFFFF), c);
    }
}
