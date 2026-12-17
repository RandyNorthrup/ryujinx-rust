// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Blends one source surface into the output surface.
//!
//! Applies the slot's colour-conversion matrix and soft clamp. Scalar port of C#
//! `Ryujinx.Graphics.Vic.Blender.BlendOne` (the SIMD paths are optimisations of
//! this exact mapping).
//!
//! For each pixel in the target rectangle the input R/G/B (Y/U/V for YUV inputs)
//! are run through the [`ColorMatrix`], clamped to `[clamp_low, clamp_high]`, and
//! written to the output; alpha is copied through unchanged.

use crate::matrix::ColorMatrix;
use crate::surface::{Pixel, Rectangle, Surface};

/// Blends `src` into `dst` over `rect`, applying `matrix` and clamping each
/// output component to `[clamp_low, clamp_high]`.
pub fn blend_one(
    dst: &mut Surface,
    src: &Surface,
    matrix: &ColorMatrix,
    clamp_low: u16,
    clamp_high: u16,
    rect: Rectangle,
) {
    let x1 = usize::try_from(rect.x.max(0)).unwrap_or(0);
    let y1 = usize::try_from(rect.y.max(0)).unwrap_or(0);
    let width = usize::try_from(rect.width.max(0)).unwrap_or(0);
    let height = usize::try_from(rect.height.max(0)).unwrap_or(0);

    let x2 = (x1 + width).min(src.width()).min(dst.width());
    let y2 = (y1 + height).min(src.height()).min(dst.height());

    for y in y1..y2 {
        for x in x1..x2 {
            let input = src.pixel(x, y);
            let (r, g, b) =
                matrix.multiply(i32::from(input.r), i32::from(input.g), i32::from(input.b));
            *dst.pixel_mut(x, y) = Pixel {
                r: clamp_component(r, clamp_low, clamp_high),
                g: clamp_component(g, clamp_low, clamp_high),
                b: clamp_component(b, clamp_low, clamp_high),
                a: input.a,
            };
        }
    }
}

/// Clamps `value` to `[low, high]` and narrows to `u16` (both bounds are 10-bit).
fn clamp_component(value: i32, low: u16, high: u16) -> u16 {
    let clamped = value.max(i32::from(low)).min(i32::from(high));
    u16::try_from(clamped).unwrap_or(high)
}

#[cfg(test)]
mod tests {
    use super::blend_one;
    use crate::matrix::ColorMatrix;
    use crate::surface::{Pixel, Rectangle, Surface};

    /// An enabled `MatrixStruct` with the given coefficients (`rshift = 0`).
    fn matrix(coeff: [[i32; 4]; 3]) -> ColorMatrix {
        let mut words = [0u64; 4];
        for (row, shift) in [(0usize, 0u32), (1, 20), (2, 40)] {
            for (col, word) in (0..4).map(|c| (c, c)) {
                let bits = u64::from(u32::from_ne_bytes(coeff[row][col].to_ne_bytes())) & 0xf_ffff;
                words[word] |= bits << shift;
            }
        }
        words[1] |= 1 << 63; // enable
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        ColorMatrix::parse(&bytes).unwrap()
    }

    fn filled(width: usize, height: usize, p: Pixel) -> Surface {
        let mut s = Surface::new(width, height);
        for pixel in s.pixels_mut() {
            *pixel = p;
        }
        s
    }

    #[test]
    fn identity_blend_copies_components_and_alpha() {
        let identity = matrix([[256, 0, 0, 0], [0, 256, 0, 0], [0, 0, 256, 0]]);
        let src = filled(
            4,
            4,
            Pixel {
                r: 100,
                g: 200,
                b: 300,
                a: 1023,
            },
        );
        let mut dst = Surface::new(4, 4);
        blend_one(
            &mut dst,
            &src,
            &identity,
            0,
            1023,
            Rectangle::new(0, 0, 4, 4),
        );
        assert!(dst.pixels().iter().all(|&p| p
            == Pixel {
                r: 100,
                g: 200,
                b: 300,
                a: 1023
            }));
    }

    #[test]
    fn blend_only_touches_the_target_rect() {
        let scale2 = matrix([[512, 0, 0, 0], [0, 512, 0, 0], [0, 0, 512, 0]]);
        let src = filled(
            4,
            4,
            Pixel {
                r: 10,
                g: 20,
                b: 30,
                a: 7,
            },
        );
        let mut dst = Surface::new(4, 4);
        // Only the 2x2 top-left block is blended.
        blend_one(&mut dst, &src, &scale2, 0, 1023, Rectangle::new(0, 0, 2, 2));
        assert_eq!(
            dst.pixel(0, 0),
            Pixel {
                r: 20,
                g: 40,
                b: 60,
                a: 7
            }
        );
        assert_eq!(
            dst.pixel(1, 1),
            Pixel {
                r: 20,
                g: 40,
                b: 60,
                a: 7
            }
        );
        // Outside the rect is untouched.
        assert_eq!(dst.pixel(2, 0), Pixel::default());
        assert_eq!(dst.pixel(3, 3), Pixel::default());
    }

    #[test]
    fn components_are_clamped() {
        let scale = matrix([[4096, 0, 0, 0], [0, 4096, 0, 0], [0, 0, 4096, 0]]);
        let src = filled(
            2,
            2,
            Pixel {
                r: 100,
                g: 1,
                b: 100,
                a: 0,
            },
        );
        let mut dst = Surface::new(2, 2);
        // r = (4096*100) >> 8 = 1600, clamped to 1023; g = 16, above low 8 -> 16.
        blend_one(&mut dst, &src, &scale, 8, 1023, Rectangle::new(0, 0, 2, 2));
        assert_eq!(
            dst.pixel(0, 0),
            Pixel {
                r: 1023,
                g: 16,
                b: 1023,
                a: 0
            }
        );
    }
}
