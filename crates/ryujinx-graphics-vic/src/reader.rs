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

/// What a YUV pixel whose samples lie beyond the end of their plane reads as.
const MISSING_YUV: Pixel = Pixel {
    r: 0,
    g: upsample(128),
    b: upsample(128),
    a: 0x3ff,
};

/// The `len` bytes of `plane` from `start`, or fewer where the plane ends.
fn plane_row(plane: &[u8], start: usize, len: usize) -> &[u8] {
    let rest = plane.get(start..).unwrap_or_default();
    &rest[..len.min(rest.len())]
}

/// Reads a `width` x `height` NV12 surface from its linear luma and chroma
/// planes into the RGBA16 `surface` (R = Y, G = U, B = V, A = opaque).
pub fn read_nv12(
    surface: &mut Surface,
    y_plane: &[u8],
    y_stride: usize,
    uv_plane: &[u8],
    uv_stride: usize,
    (width, height): (usize, usize),
) {
    surface.resize(width, height);
    for (y, pixels) in surface.rows_mut().enumerate() {
        read_luma(pixels, y_plane, y * y_stride);
        let uv_row = plane_row(uv_plane, (y >> 1) * uv_stride, width.next_multiple_of(2));
        for (pair, uv) in pixels.chunks_mut(2).zip(uv_row.chunks_exact(2)) {
            for pixel in pair {
                pixel.g = upsample(uv[0]);
                pixel.b = upsample(uv[1]);
            }
        }
    }
}

/// Reads a `width` x `height` NV21 surface (`Y8___U8V8_N420`, interleaved V, U)
/// into the RGBA16 `surface` (R = Y, G = U, B = V, A = opaque).
pub fn read_nv21(
    surface: &mut Surface,
    y_plane: &[u8],
    y_stride: usize,
    vu_plane: &[u8],
    vu_stride: usize,
    size: (usize, usize),
) {
    read_nv12(surface, y_plane, y_stride, vu_plane, vu_stride, size);
    for pixel in surface.pixels_mut() {
        std::mem::swap(&mut pixel.g, &mut pixel.b);
    }
}

/// Reads a 3-plane YUV 4:2:0 (`I420`, `Y8___U8___V8_N420`) surface into the
/// RGBA16 `surface` (R = Y, G = U, B = V, A = opaque). Both chroma planes are
/// `chroma_stride` bytes wide.
pub fn read_yuv420_3plane(
    surface: &mut Surface,
    y_plane: &[u8],
    y_stride: usize,
    u_plane: &[u8],
    v_plane: &[u8],
    chroma_stride: usize,
    (width, height): (usize, usize),
) {
    surface.resize(width, height);
    for (y, pixels) in surface.rows_mut().enumerate() {
        read_luma(pixels, y_plane, y * y_stride);
        let start = (y >> 1) * chroma_stride;
        let u_row = plane_row(u_plane, start, width.div_ceil(2));
        for (pair, &u) in pixels.chunks_mut(2).zip(u_row) {
            for pixel in pair {
                pixel.g = upsample(u);
            }
        }
        let v_row = plane_row(v_plane, start, width.div_ceil(2));
        for (pair, &v) in pixels.chunks_mut(2).zip(v_row) {
            for pixel in pair {
                pixel.b = upsample(v);
            }
        }
    }
}

/// Starts a row of `pixels` from the luma at `start`, with neutral chroma.
fn read_luma(pixels: &mut [Pixel], y_plane: &[u8], start: usize) {
    pixels.fill(MISSING_YUV);
    let luma = plane_row(y_plane, start, pixels.len());
    for (pixel, &y) in pixels.iter_mut().zip(luma) {
        pixel.r = upsample(y);
    }
}

/// Reads an 8-bit 4-channel RGBA/BGRA/RGBX/BGRX plane into the RGBA16 `surface`.
pub fn read_rgba(
    surface: &mut Surface,
    plane: &[u8],
    stride: usize,
    (width, height): (usize, usize),
    swap_rb: bool,
    opaque_alpha: bool,
) {
    let alpha = |a: u8| if opaque_alpha { 0x3ff } else { upsample(a) };
    let missing = Pixel {
        a: alpha(0xff),
        ..Pixel::default()
    };
    surface.resize(width, height);
    for (y, pixels) in surface.rows_mut().enumerate() {
        pixels.fill(missing);
        let row = plane_row(plane, y * stride, width * 4);
        for (pixel, bytes) in pixels.iter_mut().zip(row.chunks_exact(4)) {
            let (r, b) = if swap_rb {
                (bytes[2], bytes[0])
            } else {
                (bytes[0], bytes[2])
            };
            *pixel = Pixel {
                r: upsample(r),
                g: upsample(bytes[1]),
                b: upsample(b),
                a: alpha(bytes[3]),
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{read_nv12, read_rgba, read_yuv420_3plane};
    use crate::surface::{Pixel, Surface};

    #[test]
    fn reads_uniform_nv12() {
        // 4x4 luma = 0x40; chroma (2x2 pairs) = U 0x80, V 0xC0.
        let y = vec![0x40u8; 4 * 4];
        let uv = [0x80u8, 0xC0].repeat(2 * 2); // [U, V] per chroma sample
        let mut surface = Surface::default();
        read_nv12(&mut surface, &y, 4, &uv, 4, (4, 4));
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
        let mut surface = Surface::default();
        read_nv12(&mut surface, &y, 4, &uv, 4, (4, 2));

        // Columns 0 and 1 share the first V/U pair; 2 and 3 the second.
        assert_eq!(surface.pixel(0, 0).g, 0x10 << 2);
        assert_eq!(surface.pixel(1, 0).g, 0x10 << 2);
        assert_eq!(surface.pixel(2, 0).g, 0x30 << 2);
        assert_eq!(surface.pixel(3, 1).b, 0x40 << 2);
        // Luma is per-pixel.
        assert_eq!(surface.pixel(3, 1).r, u16::from(7u8) << 2);
    }

    #[test]
    fn samples_beyond_a_plane_do_not_come_from_the_reused_surface() {
        let stale = Pixel {
            r: 1,
            g: 2,
            b: 3,
            a: 4,
        };
        let stale_surface = || {
            let mut surface = Surface::new(3, 3);
            surface.pixels_mut().fill(stale);
            surface
        };
        let yuv = |r: u8, g: u8, b: u8| Pixel {
            r: u16::from(r) << 2,
            g: u16::from(g) << 2,
            b: u16::from(b) << 2,
            a: 0x3ff,
        };

        // Odd dimensions, with planes that end after the first row.
        let mut surface = stale_surface();
        read_nv12(&mut surface, &[10, 11, 12], 3, &[20, 30, 21, 31], 4, (3, 3));
        assert_eq!(
            surface.row(0),
            [yuv(10, 20, 30), yuv(11, 20, 30), yuv(12, 21, 31)]
        );
        assert_eq!(surface.row(1)[2], yuv(0, 21, 31));
        assert_eq!(surface.row(2), [yuv(0, 128, 128); 3]);

        let mut surface = stale_surface();
        read_yuv420_3plane(&mut surface, &[10, 11, 12], 3, &[20, 21], &[30], 2, (3, 3));
        assert_eq!(
            surface.row(0),
            [yuv(10, 20, 30), yuv(11, 20, 30), yuv(12, 21, 128)]
        );
        assert_eq!(surface.row(2), [yuv(0, 128, 128); 3]);

        for opaque in [false, true] {
            let mut surface = stale_surface();
            read_rgba(&mut surface, &[1, 2, 3, 4], 12, (3, 3), true, opaque);
            let alpha = |a: u16| if opaque { 0x3ff } else { a << 2 };
            let first = Pixel {
                a: alpha(4),
                ..yuv(3, 2, 1)
            };
            let missing = Pixel {
                a: alpha(0xff),
                ..Pixel::default()
            };
            assert_eq!(surface.row(0), [first, missing, missing]);
            assert_eq!(surface.row(2), [missing; 3]);
        }
    }
}
