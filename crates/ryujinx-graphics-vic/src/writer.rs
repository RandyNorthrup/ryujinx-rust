// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Encodes the VIC's internal RGBA16 [`Surface`] into a guest output format
//! (linear, 256-byte pitch). Scalar port of C#
//! `Ryujinx.Graphics.Vic.Image.SurfaceWriter` (the supported formats).
//!
//! Each component is downsampled from 10-bit to 8-bit. RGBA outputs are a single
//! plane; NV12 output is a luma plane plus a half-resolution interleaved U/V
//! plane. Writing the resulting linear buffer to guest memory (linear or
//! block-linear) is the engine's responsibility.

use crate::common::{downsample, pitch};
use crate::surface::{Pixel, Surface};

/// The `(width, height)` of an output's luma plane and of its chroma plane(s).
///
/// They come from the OUTPUT config's luma/chroma dimensions (`OutLumaWidth+1`/
/// `OutLumaHeight+1` and `OutChromaWidth+1`/`OutChromaHeight+1`), which are
/// independent of the composited surface size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlaneSizes {
    /// The luma plane.
    pub luma: (usize, usize),
    /// Each chroma plane, in chroma samples.
    pub chroma: (usize, usize),
}

/// Makes `plane` a `height`-row plane of `stride` bytes per row, reusing its
/// allocation. `encode` fills the first `used.0` bytes of each of the first
/// `used.1` rows; everything else is zeroed.
fn write_rows(
    plane: &mut Vec<u8>,
    stride: usize,
    height: usize,
    used: (usize, usize),
    mut encode: impl FnMut(usize, &mut [u8]),
) {
    plane.resize(height * stride, 0);
    for (y, row) in plane.chunks_exact_mut(stride).enumerate() {
        let used_bytes = if y < used.1 { used.0 } else { 0 };
        let (samples, padding) = row.split_at_mut(used_bytes);
        padding.fill(0);
        if y < used.1 {
            encode(y, samples);
        }
    }
}

/// Encodes `surface` as `A8B8G8R8` / `X8B8G8R8`: bytes `R, G, B, A` per pixel.
pub fn write_a8b8g8r8(surface: &Surface, plane: &mut Vec<u8>) {
    write_rgba(surface, plane, |p| [p.r, p.g, p.b, p.a]);
}

/// Encodes `surface` as `A8R8G8B8`: bytes `B, G, R, A` per pixel.
pub fn write_a8r8g8b8(surface: &Surface, plane: &mut Vec<u8>) {
    write_rgba(surface, plane, |p| [p.b, p.g, p.r, p.a]);
}

/// Encodes an RGBA surface to a single linear plane, with the components of each
/// pixel in the order `components` returns them.
fn write_rgba(surface: &Surface, plane: &mut Vec<u8>, components: impl Fn(&Pixel) -> [u16; 4]) {
    let (width, height) = (surface.width(), surface.height());
    write_rows(
        plane,
        pitch(width, 4),
        height,
        (width * 4, height),
        |y, row| {
            for (bytes, pixel) in row.chunks_exact_mut(4).zip(surface.row(y)) {
                bytes.copy_from_slice(&components(pixel).map(downsample));
            }
        },
    );
}

/// Encodes `surface` as `Y8___V8U8_N420` (NV12): a luma plane (from the R
/// component) and a half-resolution interleaved U/V chroma plane (from G/B).
///
/// The pixel copy is clamped to the smaller of the plane and the surface,
/// mirroring C# `SurfaceWriter.WriteNv12`
/// (`width = min(OutLumaWidth+1, input.Width)`, `yStride = GetPitch(OutLumaWidth+1, 1)`).
pub fn write_nv12(surface: &Surface, sizes: PlaneSizes, luma: &mut Vec<u8>, chroma: &mut Vec<u8>) {
    write_luma(surface, sizes, luma);
    write_chroma(surface, sizes, chroma, |p| [p.g, p.b]);
}

/// Encodes `surface` as `Y8___U8V8_N420` (NV21: Y plane + interleaved V, U plane).
pub fn write_nv21(surface: &Surface, sizes: PlaneSizes, luma: &mut Vec<u8>, chroma: &mut Vec<u8>) {
    write_luma(surface, sizes, luma);
    write_chroma(surface, sizes, chroma, |p| [p.b, p.g]);
}

/// Encodes `surface` as 3-plane YUV 4:2:0 (`I420`: separate Y, U, V planes).
pub fn write_yuv420_3plane(
    surface: &Surface,
    sizes: PlaneSizes,
    luma: &mut Vec<u8>,
    u_plane: &mut Vec<u8>,
    v_plane: &mut Vec<u8>,
) {
    write_luma(surface, sizes, luma);
    write_chroma(surface, sizes, u_plane, |p| [p.g]);
    write_chroma(surface, sizes, v_plane, |p| [p.b]);
}

/// The part of `surface` that lands in a luma plane of `sizes`.
fn copied_size(surface: &Surface, sizes: PlaneSizes) -> (usize, usize) {
    (
        sizes.luma.0.min(surface.width()),
        sizes.luma.1.min(surface.height()),
    )
}

/// Encodes the R component of `surface` to a full-resolution plane.
fn write_luma(surface: &Surface, sizes: PlaneSizes, plane: &mut Vec<u8>) {
    let (width, height) = sizes.luma;
    let used = copied_size(surface, sizes);
    write_rows(plane, pitch(width, 1), height, used, |y, row| {
        for (byte, pixel) in row.iter_mut().zip(surface.row(y)) {
            *byte = downsample(pixel.r);
        }
    });
}

/// Encodes the `N` interleaved components `select` picks to a half-resolution
/// plane, 2x2 box-averaged to match hardware 4:2:0 filtering. At an odd edge the
/// last column or row counts twice.
fn write_chroma<const N: usize>(
    surface: &Surface,
    sizes: PlaneSizes,
    plane: &mut Vec<u8>,
    select: impl Fn(&Pixel) -> [u16; N],
) {
    let (width, height) = sizes.chroma;
    let (copy_w, copy_h) = copied_size(surface, sizes);
    let used = (
        width.min(copy_w.div_ceil(2)) * N,
        height.min(copy_h.div_ceil(2)),
    );
    write_rows(plane, pitch(width, N), height, used, |y, row| {
        let top = &surface.row(y * 2)[..copy_w];
        let bottom = &surface.row((y * 2 + 1).min(copy_h - 1))[..copy_w];
        for ((samples, top), bottom) in row
            .chunks_exact_mut(N)
            .zip(top.chunks(2))
            .zip(bottom.chunks(2))
        {
            let last = top.len() - 1;
            let block = [&top[0], &top[last], &bottom[0], &bottom[last]].map(&select);
            for (i, sample) in samples.iter_mut().enumerate() {
                let sum: u32 = block.iter().map(|pixel| u32::from(pixel[i])).sum();
                *sample = downsample(u16::try_from((sum + 2) >> 2).unwrap_or(0x3ff));
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::{
        PlaneSizes, write_a8b8g8r8, write_a8r8g8b8, write_nv12, write_nv21, write_yuv420_3plane,
    };
    use crate::common::pitch;
    use crate::surface::{Pixel, Surface};

    fn filled(width: usize, height: usize, p: Pixel) -> Surface {
        let mut s = Surface::new(width, height);
        for pixel in s.pixels_mut() {
            *pixel = p;
        }
        s
    }

    #[test]
    fn a8b8g8r8_byte_order_and_downsample() {
        // 64 wide so the RGBA pitch (256) equals width*4 (no padding).
        let surface = filled(
            64,
            2,
            Pixel {
                r: 0x100,
                g: 0x200,
                b: 0x300,
                a: 0x3ff,
            },
        );
        let mut out = Vec::new();
        write_a8b8g8r8(&surface, &mut out);
        assert_eq!(out.len(), 2 * pitch(64, 4));
        assert_eq!(&out[0..4], &[0x40, 0x80, 0xC0, 0xFF]); // R, G, B, A
    }

    #[test]
    fn a8r8g8b8_swaps_red_and_blue() {
        let surface = filled(
            64,
            1,
            Pixel {
                r: 0x100,
                g: 0x200,
                b: 0x300,
                a: 0x3ff,
            },
        );
        let mut out = Vec::new();
        write_a8r8g8b8(&surface, &mut out);
        assert_eq!(&out[0..4], &[0xC0, 0x80, 0x40, 0xFF]); // B, G, R, A
    }

    #[test]
    fn nv12_luma_and_subsampled_chroma() {
        // Plane dims == surface dims (64x64 luma, 32x32 chroma).
        let surface = filled(
            64,
            64,
            Pixel {
                r: 0x100,
                g: 0x200,
                b: 0x300,
                a: 0x3ff,
            },
        );
        let sizes = PlaneSizes {
            luma: (64, 64),
            chroma: (32, 32),
        };
        let (mut luma, mut chroma) = (Vec::new(), Vec::new());
        write_nv12(&surface, sizes, &mut luma, &mut chroma);
        assert_eq!(luma.len(), 64 * pitch(64, 1));
        assert_eq!(chroma.len(), 32 * pitch(32, 2));
        assert_eq!(luma[0], 0x40); // Y = downsample(R)
        assert_eq!(&chroma[0..2], &[0x80, 0xC0]); // U = G, V = B
    }

    #[test]
    fn nv12_output_plane_sized_by_config_not_surface() {
        // C# `WriteNv12` sizes the luma/chroma planes from `OutLumaWidth/Height+1`
        // and `OutChromaWidth/Height+1`, clamping the pixel copy to the surface --
        // NOT from the composited surface dimensions. Here the surface is 4x4 but
        // the output luma plane is 2x2 (chroma 1x1): the plane length/stride follow
        // the config args, and only the top-left 2x2 luma is copied.
        let surface = filled(
            4,
            4,
            Pixel {
                r: 0x100,
                g: 0x200,
                b: 0x300,
                a: 0x3ff,
            },
        );
        let sizes = PlaneSizes {
            luma: (2, 2),
            chroma: (1, 1),
        };
        let (mut luma, mut chroma) = (Vec::new(), Vec::new());
        write_nv12(&surface, sizes, &mut luma, &mut chroma);
        // Plane size = config dims (2 luma rows, 1 chroma row), NOT the 4x4 surface
        // (which would give 4*pitch(4,1) luma and 2*pitch(2,2) chroma).
        assert_eq!(luma.len(), 2 * pitch(2, 1));
        assert_eq!(chroma.len(), pitch(1, 2));
        assert_eq!(luma[0], 0x40); // top-left copied
        // Column 2 is outside the 2-wide luma plane -> padding, not surface data.
        assert_eq!(luma[2], 0);
    }

    #[test]
    fn odd_sizes_are_averaged_over_the_edge_into_cleared_planes() {
        // A 3x3 surface in 5x4 luma and 3x3 chroma planes, all reused.
        let mut surface = Surface::new(3, 3);
        for (i, pixel) in (0u16..).zip(surface.pixels_mut()) {
            *pixel = Pixel {
                r: i << 2,
                g: (i * 2) << 2,
                b: (100 + i) << 2,
                a: 0,
            };
        }
        let sizes = PlaneSizes {
            luma: (5, 4),
            chroma: (3, 3),
        };
        let stale = || vec![0xAA; 5000];
        // `rows` at the start of otherwise empty 256-byte rows.
        let plane = |rows: &[&[u8]]| {
            let mut plane = vec![0; rows.len() * 256];
            for (padded, row) in plane.chunks_exact_mut(256).zip(rows) {
                padded[..row.len()].copy_from_slice(row);
            }
            plane
        };
        let expected_luma = plane(&[&[0, 1, 2], &[3, 4, 5], &[6, 7, 8], &[]]);

        let (mut luma, mut chroma) = (stale(), stale());
        write_nv12(&surface, sizes, &mut luma, &mut chroma);
        assert_eq!(luma, expected_luma);
        assert_eq!(
            chroma,
            plane(&[&[4, 102, 7, 103], &[13, 106, 16, 108], &[]])
        );

        let (mut luma, mut chroma) = (stale(), stale());
        write_nv21(&surface, sizes, &mut luma, &mut chroma);
        assert_eq!(luma, expected_luma);
        assert_eq!(
            chroma,
            plane(&[&[102, 4, 103, 7], &[106, 13, 108, 16], &[]])
        );

        let (mut luma, mut u, mut v) = (stale(), stale(), stale());
        write_yuv420_3plane(&surface, sizes, &mut luma, &mut u, &mut v);
        assert_eq!(luma, expected_luma);
        assert_eq!(u, plane(&[&[4, 7], &[13, 16], &[]]));
        assert_eq!(v, plane(&[&[102, 103], &[106, 108], &[]]));
    }
}
