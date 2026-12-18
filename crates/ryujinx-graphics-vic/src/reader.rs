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
    read_semiplanar_420(y_plane, y_stride, uv_plane, uv_stride, width, height, false)
}

/// Reads a `width` x `height` NV21 surface (`Y8___U8V8_N420`, interleaved V, U)
/// into an RGBA16 surface (R = Y, G = U, B = V, A = opaque).
#[must_use]
pub fn read_nv21(
    y_plane: &[u8],
    y_stride: usize,
    vu_plane: &[u8],
    vu_stride: usize,
    width: usize,
    height: usize,
) -> Surface {
    read_semiplanar_420(y_plane, y_stride, vu_plane, vu_stride, width, height, true)
}

fn read_semiplanar_420(
    y_plane: &[u8],
    y_stride: usize,
    uv_plane: &[u8],
    uv_stride: usize,
    width: usize,
    height: usize,
    swap_uv: bool,
) -> Surface {
    let mut surface = Surface::new(width, height);
    for y in 0..height {
        let uv_base = (y >> 1) * uv_stride;
        for x in 0..width {
            let uv_offset = uv_base + (x & !1);
            let c0 = uv_plane.get(uv_offset).copied().unwrap_or(128);
            let c1 = uv_plane.get(uv_offset + 1).copied().unwrap_or(128);
            let (u, v) = if swap_uv { (c1, c0) } else { (c0, c1) };
            *surface.pixel_mut(x, y) = Pixel {
                r: upsample(y_plane.get(y * y_stride + x).copied().unwrap_or(0)),
                g: upsample(u),
                b: upsample(v),
                a: 0x3ff,
            };
        }
    }
    surface
}

/// Reads a 3-plane YUV 4:2:0 (`I420`, `Y8___U8___V8_N420`) surface into an
/// RGBA16 surface (R = Y, G = U, B = V, A = opaque).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn read_yuv420_3plane(
    y_plane: &[u8],
    y_stride: usize,
    u_plane: &[u8],
    u_stride: usize,
    v_plane: &[u8],
    v_stride: usize,
    width: usize,
    height: usize,
) -> Surface {
    let mut surface = Surface::new(width, height);
    for y in 0..height {
        let cy = y >> 1;
        for x in 0..width {
            let cx = x >> 1;
            *surface.pixel_mut(x, y) = Pixel {
                r: upsample(y_plane.get(y * y_stride + x).copied().unwrap_or(0)),
                g: upsample(u_plane.get(cy * u_stride + cx).copied().unwrap_or(128)),
                b: upsample(v_plane.get(cy * v_stride + cx).copied().unwrap_or(128)),
                a: 0x3ff,
            };
        }
    }
    surface
}

/// Reads an 8-bit 4-channel RGBA/BGRA/RGBX/BGRX surface into an RGBA16 surface.
#[must_use]
pub fn read_rgba(
    plane: &[u8],
    stride: usize,
    width: usize,
    height: usize,
    swap_rb: bool,
    opaque_alpha: bool,
) -> Surface {
    let mut surface = Surface::new(width, height);
    for y in 0..height {
        let row = y * stride;
        for x in 0..width {
            let off = row + x * 4;
            let c0 = plane.get(off).copied().unwrap_or(0);
            let c1 = plane.get(off + 1).copied().unwrap_or(0);
            let c2 = plane.get(off + 2).copied().unwrap_or(0);
            let c3 = if opaque_alpha {
                0xff
            } else {
                plane.get(off + 3).copied().unwrap_or(0xff)
            };
            let (r, b) = if swap_rb { (c2, c0) } else { (c0, c2) };
            *surface.pixel_mut(x, y) = Pixel {
                r: upsample(r),
                g: upsample(c1),
                b: upsample(b),
                a: if opaque_alpha { 0x3ff } else { upsample(c3) },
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
