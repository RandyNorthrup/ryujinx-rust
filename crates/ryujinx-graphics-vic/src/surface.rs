// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The VIC's internal pixel and surface types. Port of C#
//! `Ryujinx.Graphics.Vic.Image.Pixel` / `Surface` and `Ryujinx.Graphics.Vic.Rectangle`.
//!
//! VIC works internally in 16-bit-per-component RGBA (only the low 10 bits are
//! used). Reader stages decode the guest's pixel format into this representation
//! (carrying Y/U/V in the R/G/B components for YUV inputs); the blender applies
//! the colour-conversion matrix; the writer encodes it back to the output
//! format.

/// A single VIC pixel: 16-bit R, G, B, A components (10 bits significant).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Pixel {
    /// Red (or Y for YUV inputs).
    pub r: u16,
    /// Green (or U/Cb).
    pub g: u16,
    /// Blue (or V/Cr).
    pub b: u16,
    /// Alpha.
    pub a: u16,
}

/// An axis-aligned rectangle. Port of C# `Rectangle`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rectangle {
    /// Left edge.
    pub x: i32,
    /// Top edge.
    pub y: i32,
    /// Width.
    pub width: i32,
    /// Height.
    pub height: i32,
}

impl Rectangle {
    /// Creates a rectangle.
    #[must_use]
    pub const fn new(x: i32, y: i32, width: i32, height: i32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }
}

/// A 2D RGBA16 pixel buffer. Port of C# `Surface` (without the buffer pool).
#[derive(Debug, Clone)]
pub struct Surface {
    width: usize,
    height: usize,
    data: Vec<Pixel>,
}

impl Surface {
    /// Allocates a `width` x `height` surface of zeroed pixels.
    #[must_use]
    pub fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            data: vec![Pixel::default(); width * height],
        }
    }

    /// Surface width in pixels.
    #[must_use]
    pub const fn width(&self) -> usize {
        self.width
    }

    /// Surface height in pixels.
    #[must_use]
    pub const fn height(&self) -> usize {
        self.height
    }

    /// The pixel at (`x`, `y`).
    #[must_use]
    pub fn pixel(&self, x: usize, y: usize) -> Pixel {
        self.data[y * self.width + x]
    }

    /// A mutable reference to the pixel at (`x`, `y`).
    pub fn pixel_mut(&mut self, x: usize, y: usize) -> &mut Pixel {
        &mut self.data[y * self.width + x]
    }

    /// The raw pixel slice.
    #[must_use]
    pub fn pixels(&self) -> &[Pixel] {
        &self.data
    }

    /// The raw mutable pixel slice.
    pub fn pixels_mut(&mut self) -> &mut [Pixel] {
        &mut self.data
    }
}

#[cfg(test)]
mod tests {
    use super::{Pixel, Surface};

    #[test]
    fn surface_allocates_and_indexes() {
        let mut surface = Surface::new(4, 3);
        assert_eq!((surface.width(), surface.height()), (4, 3));
        assert_eq!(surface.pixels().len(), 12);
        assert_eq!(surface.pixel(1, 2), Pixel::default());

        *surface.pixel_mut(1, 2) = Pixel {
            r: 10,
            g: 20,
            b: 30,
            a: 1023,
        };
        assert_eq!(
            surface.pixel(1, 2),
            Pixel {
                r: 10,
                g: 20,
                b: 30,
                a: 1023
            }
        );
        // Row-major: (1, 2) is index 2 * 4 + 1 = 9.
        assert_eq!(surface.pixels()[9].r, 10);
    }
}
