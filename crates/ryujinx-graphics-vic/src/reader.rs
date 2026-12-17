// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Decodes a guest NV12 surface into the VIC's internal RGBA16 [`Surface`].
//! Scalar port of C# `Ryujinx.Graphics.Vic.Image.SurfaceReader.ReadNv12`.
//!
//! NV12 (`Y8___V8U8_N420`) is the format NVDEC writes: a full-resolution luma
//! (Y) plane and a half-resolution interleaved V/U chroma plane. The reader
//! upsamples to 10-bit and carries Y/U/V in the R/G/B components (the blender's
//! colour matrix later converts them to RGB); 4:2:0 chroma is upsampled to full
//! resolution by nearest-neighbour replication. Alpha is set opaque.
//!
//! The planes here are already linear (the block-linear de-swizzle and the guest
//! memory read are the engine's responsibility); `y_stride` / `uv_stride` are the
//! row pitches.

use crate::common::upsample;
use crate::surface::{Pixel, Surface};

/// Reads a `width` x `height` NV12 surface from its linear luma and chroma
/// planes into an RGBA16 surface (R = Y, G = U, B = V, A = opaque).
#[must_use]
pub fn read_nv12(
    y_plane: &[u8],
    y_stride: usize,
    uv_plane: &[u8],
    uv_stride: usize,
    width: usize,
    height: usize,
) -> Surface {
    let mut surface = Surface::new(width, height);
    for y in 0..height {
        let uv_base = (y >> 1) * uv_stride;
        for x in 0..width {
            // Chroma is half-resolution: a V/U pair every two luma columns.
            let uv_offset = uv_base + (x & !1);
            *surface.pixel_mut(x, y) = Pixel {
                r: upsample(y_plane[y * y_stride + x]),
                g: upsample(uv_plane[uv_offset]),
                b: upsample(uv_plane[uv_offset + 1]),
                a: 0x3ff,
            };
        }
    }
    surface
}

#[cfg(test)]
mod tests {
    use super::read_nv12;
    use crate::surface::Pixel;

    #[test]
    fn reads_uniform_nv12() {
        // 4x4 luma = 0x40; chroma (2x2 pairs) = U 0x80, V 0xC0.
        let y = vec![0x40u8; 4 * 4];
        let uv = [0x80u8, 0xC0].repeat(2 * 2); // [U, V] per chroma sample
        let surface = read_nv12(&y, 4, &uv, 4, 4, 4);
        let expected = Pixel {
            r: 0x40 << 2,
            g: 0x80 << 2,
            b: 0xC0 << 2,
            a: 0x3ff,
        };
        assert!(surface.pixels().iter().all(|&p| p == expected));
    }

    #[test]
    fn chroma_is_replicated_across_2x2_blocks() {
        // Distinct chroma per 2x2 block; luma counts up.
        let mut y = vec![0u8; 4 * 2];
        for (i, p) in y.iter_mut().enumerate() {
            *p = u8::try_from(i).unwrap();
        }
        // One chroma row (covers luma rows 0,1); two U/V pairs (cols 0-1, 2-3).
        let uv = vec![0x10u8, 0x20, 0x30, 0x40];
        let surface = read_nv12(&y, 4, &uv, 4, 4, 2);

        // Columns 0 and 1 share the first V/U pair; 2 and 3 the second.
        assert_eq!(surface.pixel(0, 0).g, 0x10 << 2);
        assert_eq!(surface.pixel(1, 0).g, 0x10 << 2);
        assert_eq!(surface.pixel(2, 0).g, 0x30 << 2);
        assert_eq!(surface.pixel(3, 1).b, 0x40 << 2);
        // Luma is per-pixel.
        assert_eq!(surface.pixel(3, 1).r, u16::from(7u8) << 2);
    }
}
