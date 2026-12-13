// SPDX-License-Identifier: MIT
//! 32-bit-per-channel RGBA color with component-wise arithmetic.
//!
//! Ported from C# `Ryujinx.Graphics.Texture.Utils.RgbaColor32`.
//! Uses scalar operations only (no SIMD intrinsics).

use super::rgba_color8::RgbaColor8;
use std::ops::{Add, Div, Mul, Shl, Shr, Sub};

/// An RGBA color with 32-bit signed integer channels.
///
/// Arithmetic operators (`+`, `-`, `*`, `/`, `<<`, `>>`) are component-wise.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[repr(C)]
pub struct RgbaColor32 {
    /// Red channel.
    pub r: i32,
    /// Green channel.
    pub g: i32,
    /// Blue channel.
    pub b: i32,
    /// Alpha channel.
    pub a: i32,
}

impl RgbaColor32 {
    /// Creates a new color from individual channel values.
    pub const fn new(r: i32, g: i32, b: i32, a: i32) -> Self {
        Self { r, g, b, a }
    }

    /// Creates a color with all four channels set to the same scalar.
    pub const fn splat(scalar: i32) -> Self {
        Self {
            r: scalar,
            g: scalar,
            b: scalar,
            a: scalar,
        }
    }

    /// Component-wise dot product: `x.r*y.r + x.g*y.g + x.b*y.b + x.a*y.a`.
    pub const fn dot(x: Self, y: Self) -> i32 {
        x.r * y.r + x.g * y.g + x.b * y.b + x.a * y.a
    }

    /// Component-wise maximum.
    pub fn max(x: Self, y: Self) -> Self {
        Self {
            r: x.r.max(y.r),
            g: x.g.max(y.g),
            b: x.b.max(y.b),
            a: x.a.max(y.a),
        }
    }

    /// Component-wise minimum.
    pub fn min(x: Self, y: Self) -> Self {
        Self {
            r: x.r.min(y.r),
            g: x.g.min(y.g),
            b: x.b.min(y.b),
            a: x.a.min(y.a),
        }
    }

    /// Component-wise division that returns `result_if_zero` for channels
    /// where the divisor is zero.
    pub const fn divide_guarded(x: Self, y: Self, result_if_zero: i32) -> Self {
        Self {
            r: divide_guarded_scalar(x.r, y.r, result_if_zero),
            g: divide_guarded_scalar(x.g, y.g, result_if_zero),
            b: divide_guarded_scalar(x.b, y.b, result_if_zero),
            a: divide_guarded_scalar(x.a, y.a, result_if_zero),
        }
    }

    /// Narrows each channel to `u8` (clamped to 0..255), returning an `RgbaColor8`.
    pub fn get_color8(self) -> RgbaColor8 {
        RgbaColor8::new(
            clamp_byte(self.r),
            clamp_byte(self.g),
            clamp_byte(self.b),
            clamp_byte(self.a),
        )
    }
}

// -- Arithmetic operator impls (component-wise) --

impl Add for RgbaColor32 {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self {
            r: self.r + rhs.r,
            g: self.g + rhs.g,
            b: self.b + rhs.b,
            a: self.a + rhs.a,
        }
    }
}

impl Sub for RgbaColor32 {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self {
            r: self.r - rhs.r,
            g: self.g - rhs.g,
            b: self.b - rhs.b,
            a: self.a - rhs.a,
        }
    }
}

impl Mul for RgbaColor32 {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self {
            r: self.r * rhs.r,
            g: self.g * rhs.g,
            b: self.b * rhs.b,
            a: self.a * rhs.a,
        }
    }
}

impl Div for RgbaColor32 {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        Self {
            r: self.r / rhs.r,
            g: self.g / rhs.g,
            b: self.b / rhs.b,
            a: self.a / rhs.a,
        }
    }
}

impl Shl<u8> for RgbaColor32 {
    type Output = Self;
    fn shl(self, shift: u8) -> Self {
        Self {
            r: self.r << shift,
            g: self.g << shift,
            b: self.b << shift,
            a: self.a << shift,
        }
    }
}

/// Component-wise **logical** (zero-filling) right shift.
///
/// This mirrors the C# `RgbaColor32` SSE path (`Sse2.ShiftRightLogical`), which is
/// the code path that runs on x64 -- the platform the reference texture decoders
/// were validated against (the C# scalar fallback uses an arithmetic shift, so the
/// two paths diverge for negative channels). BC7 and the encoders only ever shift
/// non-negative channels, where logical and arithmetic agree; BC6H signed
/// interpolation, however, produces negative intermediates, and its `>> 6` relies
/// on this logical behaviour for byte-for-byte parity with the reference.
impl Shr<u8> for RgbaColor32 {
    type Output = Self;
    fn shr(self, shift: u8) -> Self {
        Self {
            r: ((self.r as u32) >> shift) as i32,
            g: ((self.g as u32) >> shift) as i32,
            b: ((self.b as u32) >> shift) as i32,
            a: ((self.a as u32) >> shift) as i32,
        }
    }
}

// Also support i32 shifts for convenience (matches C# int-based shift).
impl Shl<i32> for RgbaColor32 {
    type Output = Self;
    fn shl(self, shift: i32) -> Self {
        Self {
            r: self.r << shift,
            g: self.g << shift,
            b: self.b << shift,
            a: self.a << shift,
        }
    }
}

/// Component-wise logical right shift; see [`Shr<u8> for RgbaColor32`](RgbaColor32).
impl Shr<i32> for RgbaColor32 {
    type Output = Self;
    fn shr(self, shift: i32) -> Self {
        Self {
            r: ((self.r as u32) >> shift) as i32,
            g: ((self.g as u32) >> shift) as i32,
            b: ((self.b as u32) >> shift) as i32,
            a: ((self.a as u32) >> shift) as i32,
        }
    }
}

/// Scalar divide-guarded: returns `result_if_zero` when `divisor == 0`.
const fn divide_guarded_scalar(dividend: i32, divisor: i32, result_if_zero: i32) -> i32 {
    if divisor == 0 {
        result_if_zero
    } else {
        dividend / divisor
    }
}

/// Clamps an `i32` to `0..=255` and truncates to `u8`.
fn clamp_byte(value: i32) -> u8 {
    value.clamp(0, 255) as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn add_components() {
        let a = RgbaColor32::new(1, 2, 3, 4);
        let b = RgbaColor32::new(10, 20, 30, 40);
        let c = a + b;
        assert_eq!(c, RgbaColor32::new(11, 22, 33, 44));
    }

    #[test]
    fn sub_components() {
        let a = RgbaColor32::new(10, 20, 30, 40);
        let b = RgbaColor32::new(1, 2, 3, 4);
        let c = a - b;
        assert_eq!(c, RgbaColor32::new(9, 18, 27, 36));
    }

    #[test]
    fn mul_components() {
        let a = RgbaColor32::new(2, 3, 4, 5);
        let b = RgbaColor32::new(10, 10, 10, 10);
        assert_eq!(a * b, RgbaColor32::new(20, 30, 40, 50));
    }

    #[test]
    fn div_components() {
        let a = RgbaColor32::new(20, 30, 40, 50);
        let b = RgbaColor32::new(10, 10, 10, 10);
        assert_eq!(a / b, RgbaColor32::new(2, 3, 4, 5));
    }

    #[test]
    fn shl_shr() {
        let a = RgbaColor32::new(1, 2, 3, 4);
        let shifted = a << 2u8;
        assert_eq!(shifted, RgbaColor32::new(4, 8, 12, 16));
        let back = shifted >> 2u8;
        assert_eq!(back, a);
    }

    #[test]
    fn dot_product() {
        let a = RgbaColor32::new(1, 2, 3, 4);
        let b = RgbaColor32::new(5, 6, 7, 8);
        // 1*5 + 2*6 + 3*7 + 4*8 = 5+12+21+32 = 70
        assert_eq!(RgbaColor32::dot(a, b), 70);
    }

    #[test]
    fn max_min() {
        let a = RgbaColor32::new(1, 20, 3, 40);
        let b = RgbaColor32::new(10, 2, 30, 4);
        assert_eq!(RgbaColor32::max(a, b), RgbaColor32::new(10, 20, 30, 40));
        assert_eq!(RgbaColor32::min(a, b), RgbaColor32::new(1, 2, 3, 4));
    }

    #[test]
    fn divide_guarded_zero() {
        let a = RgbaColor32::new(10, 20, 30, 40);
        let b = RgbaColor32::new(0, 5, 0, 10);
        let result = RgbaColor32::divide_guarded(a, b, -1);
        assert_eq!(result, RgbaColor32::new(-1, 4, -1, 4));
    }

    #[test]
    fn get_color8_clamps() {
        let c = RgbaColor32::new(-10, 300, 128, 0);
        let c8 = c.get_color8();
        assert_eq!(c8, RgbaColor8::new(0, 255, 128, 0));
    }

    #[test]
    fn splat_fills_all() {
        let c = RgbaColor32::splat(42);
        assert_eq!(c, RgbaColor32::new(42, 42, 42, 42));
    }

    #[test]
    fn get_color8_roundtrip() {
        let c8 = RgbaColor8::new(100, 200, 50, 255);
        let c32 = c8.get_color32();
        let back = c32.get_color8();
        assert_eq!(back, c8);
    }
}
