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
use crate::surface::Surface;

/// Encodes `surface` as `A8B8G8R8` / `X8B8G8R8`: bytes `R, G, B, A` per pixel.
#[must_use]
pub fn write_a8b8g8r8(surface: &Surface) -> Vec<u8> {
    write_rgba(surface, false)
}

/// Encodes `surface` as `A8R8G8B8`: bytes `B, G, R, A` per pixel.
#[must_use]
pub fn write_a8r8g8b8(surface: &Surface) -> Vec<u8> {
    write_rgba(surface, true)
}

/// Encodes an RGBA surface to a single linear plane. `swap_rb` selects the
/// `B, G, R, A` byte order (`A8R8G8B8`) instead of `R, G, B, A` (`A8B8G8R8`).
fn write_rgba(surface: &Surface, swap_rb: bool) -> Vec<u8> {
    let (width, height) = (surface.width(), surface.height());
    let stride = pitch(width, 4);
    let mut out = vec![0u8; height * stride];

    for y in 0..height {
        for x in 0..width {
            let p = surface.pixel(x, y);
            let base = y * stride + x * 4;
            let (first, third) = if swap_rb { (p.b, p.r) } else { (p.r, p.b) };
            out[base] = downsample(first);
            out[base + 1] = downsample(p.g);
            out[base + 2] = downsample(third);
            out[base + 3] = downsample(p.a);
        }
    }
    out
}

/// Encodes `surface` as `Y8___V8U8_N420` (NV12): a luma plane (from the R
/// component) and a half-resolution interleaved V/U chroma plane (from G/B).
///
/// The output plane sizes/strides come from the OUTPUT config's luma/chroma
/// dimensions (`luma_w`/`luma_h` == `OutLumaWidth+1`/`OutLumaHeight+1`,
/// `chroma_w`/`chroma_h` == `OutChromaWidth+1`/`OutChromaHeight+1`), which are
/// independent of the composited surface size. The pixel copy is clamped to the
/// smaller of the plane and the surface, mirroring C# `SurfaceWriter.WriteNv12`
/// (`width = min(OutLumaWidth+1, input.Width)`, `yStride = GetPitch(OutLumaWidth+1, 1)`).
/// Returns `(luma, chroma)`.
#[must_use]
pub fn write_nv12(
    surface: &Surface,
    luma_w: usize,
    luma_h: usize,
    chroma_w: usize,
    chroma_h: usize,
) -> (Vec<u8>, Vec<u8>) {
    // Luma plane: stride/size from the config luma dims; copy clamped to the surface.
    let y_stride = pitch(luma_w, 1);
    let mut luma = vec![0u8; luma_h * y_stride];
    let copy_w = luma_w.min(surface.width());
    let copy_h = luma_h.min(surface.height());
    for y in 0..copy_h {
        for x in 0..copy_w {
            luma[y * y_stride + x] = downsample(surface.pixel(x, y).r);
        }
    }

    // Chroma plane: 2x2 box-averaged downsampling matching hardware 4:2:0 filtering.
    let uv_stride = pitch(chroma_w, 2);
    let mut chroma = vec![0u8; chroma_h * uv_stride];
    let uv_copy_w = chroma_w.min((copy_w + 1) >> 1);
    let uv_copy_h = chroma_h.min((copy_h + 1) >> 1);
    for y in 0..uv_copy_h {
        let y0 = y << 1;
        let y1 = (y0 + 1).min(copy_h.saturating_sub(1));
        for x in 0..uv_copy_w {
            let x0 = x << 1;
            let x1 = (x0 + 1).min(copy_w.saturating_sub(1));
            let p00 = surface.pixel(x0, y0);
            let p10 = surface.pixel(x1, y0);
            let p01 = surface.pixel(x0, y1);
            let p11 = surface.pixel(x1, y1);
            let avg_g =
                (u32::from(p00.g) + u32::from(p10.g) + u32::from(p01.g) + u32::from(p11.g) + 2)
                    >> 2;
            let avg_b =
                (u32::from(p00.b) + u32::from(p10.b) + u32::from(p01.b) + u32::from(p11.b) + 2)
                    >> 2;
            let offset = y * uv_stride + x * 2;
            chroma[offset] = downsample(u16::try_from(avg_g).unwrap_or(0x3ff));
            chroma[offset + 1] = downsample(u16::try_from(avg_b).unwrap_or(0x3ff));
        }
    }

    (luma, chroma)
}

/// Encodes `surface` as `Y8___U8V8_N420` (NV21: Y plane + interleaved V, U plane).
#[must_use]
pub fn write_nv21(
    surface: &Surface,
    luma_w: usize,
    luma_h: usize,
    chroma_w: usize,
    chroma_h: usize,
) -> (Vec<u8>, Vec<u8>) {
    let (luma, mut chroma) = write_nv12(surface, luma_w, luma_h, chroma_w, chroma_h);
    for pair in chroma.chunks_exact_mut(2) {
        pair.swap(0, 1);
    }
    (luma, chroma)
}

/// Encodes `surface` as 3-plane YUV 4:2:0 (`I420`: separate Y, U, V planes).
#[must_use]
pub fn write_yuv420_3plane(
    surface: &Surface,
    luma_w: usize,
    luma_h: usize,
    chroma_w: usize,
    chroma_h: usize,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let (luma, uv) = write_nv12(surface, luma_w, luma_h, chroma_w, chroma_h);
    let uv_stride = pitch(chroma_w, 2);
    let p_stride = pitch(chroma_w, 1);
    let mut u_plane = vec![0u8; chroma_h * p_stride];
    let mut v_plane = vec![0u8; chroma_h * p_stride];
    for y in 0..chroma_h {
        for x in 0..chroma_w {
            u_plane[y * p_stride + x] = uv[y * uv_stride + x * 2];
            v_plane[y * p_stride + x] = uv[y * uv_stride + x * 2 + 1];
        }
    }
    (luma, u_plane, v_plane)
}

#[cfg(test)]
mod tests {
    use super::{write_a8b8g8r8, write_a8r8g8b8, write_nv12};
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
        let out = write_a8b8g8r8(&surface);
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
        let out = write_a8r8g8b8(&surface);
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
        let (luma, chroma) = write_nv12(&surface, 64, 64, 32, 32);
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
        let (luma, chroma) = write_nv12(&surface, 2, 2, 1, 1);
        // Plane size = config dims (2 luma rows, 1 chroma row), NOT the 4x4 surface
        // (which would give 4*pitch(4,1) luma and 2*pitch(2,2) chroma).
        assert_eq!(luma.len(), 2 * pitch(2, 1));
        assert_eq!(chroma.len(), pitch(1, 2));
        assert_eq!(luma[0], 0x40); // top-left copied
        // Column 2 is outside the 2-wide luma plane -> padding, not surface data.
        assert_eq!(luma[2], 0);
    }
}
