// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Writes a decoded YUV 4:2:0 surface back to guest memory in the GPU's
//! block-linear (GOB-swizzled) layout. Port of C#
//! `Ryujinx.Graphics.Nvdec.Image.SurfaceWriter` (+ `SurfaceCommon`).
//!
//! NVDEC output surfaces are not plain NV12: the luma plane is block-linear and
//! the chroma plane is block-linear *and* semi-planar (U/V interleaved). This
//! reuses the shared block-linear swizzle from `ryujinx-graphics-texture` (the
//! same layout used for GPU textures) for the luma plane, and a per-sample
//! interleave-then-swizzle for the chroma plane.

use ryujinx_graphics_texture::layout_converter::convert_linear_to_block_linear;
use ryujinx_graphics_texture::size_calculator::get_block_linear_texture_size;
use ryujinx_graphics_video::surface::Surface;

use crate::memory::DeviceMemory;

/// GOB blocks in Y used for all NVDEC surfaces (matches C# `SurfaceWriter`).
const GOB_BLOCKS_IN_Y: i32 = 2;

/// Converts a surface dimension to the `i32` the texture layout API uses. Video
/// dimensions are bounded well below `i32::MAX`; a larger value is a bug.
fn to_i32(value: usize) -> i32 {
    i32::try_from(value).expect("surface dimension fits in i32")
}

/// Converts a (non-negative) block-linear byte offset to `usize`.
fn to_usize(value: i32) -> usize {
    usize::try_from(value).expect("block-linear offset is non-negative")
}

/// The size in bytes of a block-linear plane of `width` x `height` pixels at
/// `bytes_per_pixel`. Port of `SurfaceCommon.GetBlockLinearSize`.
#[must_use]
pub fn block_linear_size(width: i32, height: i32, bytes_per_pixel: i32) -> usize {
    to_usize(
        get_block_linear_texture_size(
            width,
            height,
            1,
            1,
            1,
            1,
            1,
            bytes_per_pixel,
            GOB_BLOCKS_IN_Y,
            1,
            1,
            0,
        )
        .total_size,
    )
}

/// Writes `surface`'s luma plane to `luma_address` and its (interleaved) chroma
/// plane to `chroma_address`, both in block-linear layout. Port of
/// `SurfaceWriter.Write` (progressive frames).
pub fn write(
    mem: &dyn DeviceMemory,
    surface: &dyn Surface,
    luma_address: u64,
    chroma_address: u64,
) {
    let width = to_i32(surface.width());
    let height = to_i32(surface.height());
    let mut luma = vec![0u8; block_linear_size(width, height, 1)];
    convert_linear_to_block_linear(
        &mut luma,
        width,
        height,
        to_i32(surface.stride()),
        1,
        GOB_BLOCKS_IN_Y,
        surface.y_plane(),
    );
    mem.write(luma_address, &luma);

    let mut chroma =
        vec![0u8; block_linear_size(to_i32(surface.uv_width()), to_i32(surface.uv_height()), 2)];
    write_chroma(
        &mut chroma,
        surface.u_plane(),
        surface.v_plane(),
        surface.uv_stride(),
        surface.uv_width(),
        surface.uv_height(),
    );
    mem.write(chroma_address, &chroma);
}

/// Writes an interlaced `surface` to the four NVDEC field addresses.
///
/// Splits even rows (top field) and odd rows (bottom field) into half-height
/// block-linear luma & chroma surfaces for PAFF/MBAFF H.264 streams.
pub fn write_interlaced(
    mem: &dyn DeviceMemory,
    surface: &dyn Surface,
    luma_top: u64,
    luma_bottom: u64,
    chroma_top: u64,
    chroma_bottom: u64,
) {
    let width = surface.width();
    let full_h = surface.height();
    let field_h = full_h / 2;
    let stride = surface.stride();
    if width == 0 || field_h == 0 {
        return;
    }

    let y_src = surface.y_plane();
    let mut y_top = vec![0u8; width * field_h];
    let mut y_bot = vec![0u8; width * field_h];
    for row in 0..field_h {
        let t_off = (row * 2) * stride;
        let b_off = (row * 2 + 1) * stride;
        y_top[row * width..(row + 1) * width].copy_from_slice(&y_src[t_off..t_off + width]);
        y_bot[row * width..(row + 1) * width].copy_from_slice(&y_src[b_off..b_off + width]);
    }
    let mut luma_bl = vec![0u8; block_linear_size(to_i32(width), to_i32(field_h), 1)];
    convert_linear_to_block_linear(
        &mut luma_bl,
        to_i32(width),
        to_i32(field_h),
        to_i32(width),
        1,
        GOB_BLOCKS_IN_Y,
        &y_top,
    );
    mem.write(luma_top, &luma_bl);
    luma_bl.fill(0);
    convert_linear_to_block_linear(
        &mut luma_bl,
        to_i32(width),
        to_i32(field_h),
        to_i32(width),
        1,
        GOB_BLOCKS_IN_Y,
        &y_bot,
    );
    mem.write(luma_bottom, &luma_bl);

    let uv_w = surface.uv_width();
    let uv_field_h = surface.uv_height() / 2;
    let uv_stride = surface.uv_stride();
    if uv_w == 0 || uv_field_h == 0 {
        return;
    }
    let u_src = surface.u_plane();
    let v_src = surface.v_plane();
    let mut u_top = vec![0u8; uv_w * uv_field_h];
    let mut v_top = vec![0u8; uv_w * uv_field_h];
    let mut u_bot = vec![0u8; uv_w * uv_field_h];
    let mut v_bot = vec![0u8; uv_w * uv_field_h];
    for row in 0..uv_field_h {
        let t_off = (row * 2) * uv_stride;
        let b_off = (row * 2 + 1) * uv_stride;
        u_top[row * uv_w..(row + 1) * uv_w].copy_from_slice(&u_src[t_off..t_off + uv_w]);
        v_top[row * uv_w..(row + 1) * uv_w].copy_from_slice(&v_src[t_off..t_off + uv_w]);
        u_bot[row * uv_w..(row + 1) * uv_w].copy_from_slice(&u_src[b_off..b_off + uv_w]);
        v_bot[row * uv_w..(row + 1) * uv_w].copy_from_slice(&v_src[b_off..b_off + uv_w]);
    }
    let mut chroma_bl = vec![0u8; block_linear_size(to_i32(uv_w), to_i32(uv_field_h), 2)];
    write_chroma(&mut chroma_bl, &u_top, &v_top, uv_w, uv_w, uv_field_h);
    mem.write(chroma_top, &chroma_bl);
    chroma_bl.fill(0);
    write_chroma(&mut chroma_bl, &u_bot, &v_bot, uv_w, uv_w, uv_field_h);
    mem.write(chroma_bottom, &chroma_bl);
}

/// Interleaves the U and V planes (NV12 semi-planar: `U V U V ...`) into a
/// contiguous linear buffer and swizzles it into block-linear layout via
/// [`convert_linear_to_block_linear`].
fn write_chroma(
    dst: &mut [u8],
    src_u: &[u8],
    src_v: &[u8],
    src_stride: usize,
    width: usize,
    height: usize,
) {
    let linear_stride = width * 2;
    let mut linear_uv = vec![0u8; linear_stride * height];
    for y in 0..height {
        let src_base = y * src_stride;
        let u_row = &src_u[src_base..src_base + width];
        let v_row = &src_v[src_base..src_base + width];
        let dst_row = &mut linear_uv[y * linear_stride..(y + 1) * linear_stride];
        for ((pair, &u), &v) in dst_row.chunks_exact_mut(2).zip(u_row).zip(v_row) {
            pair[0] = u;
            pair[1] = v;
        }
    }
    convert_linear_to_block_linear(
        dst,
        to_i32(width),
        to_i32(height),
        to_i32(linear_stride),
        2,
        GOB_BLOCKS_IN_Y,
        &linear_uv,
    );
}

#[cfg(test)]
mod tests {
    use super::{GOB_BLOCKS_IN_Y, block_linear_size, to_i32, write};
    use crate::memory::DeviceMemory;
    use ryujinx_graphics_texture::layout_converter::convert_block_linear_to_linear;
    use ryujinx_graphics_video::surface::{FrameBuffer, Surface};
    use std::cell::RefCell;

    struct FlatMemory {
        bytes: RefCell<Vec<u8>>,
    }
    impl DeviceMemory for FlatMemory {
        fn read(&self, address: u64, buffer: &mut [u8]) {
            let bytes = self.bytes.borrow();
            let base = usize::try_from(address).expect("test address fits usize");
            for (i, out) in buffer.iter_mut().enumerate() {
                *out = bytes.get(base + i).copied().unwrap_or(0);
            }
        }
        fn write(&self, address: u64, data: &[u8]) {
            let mut bytes = self.bytes.borrow_mut();
            let base = usize::try_from(address).expect("test address fits usize");
            for (i, &b) in data.iter().enumerate() {
                if let Some(slot) = bytes.get_mut(base + i) {
                    *slot = b;
                }
            }
        }
    }

    /// A deterministic per-index byte value bounded to fit a `u8`.
    fn byte(index: usize, modulus: usize, base: usize) -> u8 {
        u8::try_from(index % modulus + base).expect("test value fits u8")
    }

    #[test]
    fn block_linear_writeback_round_trips() {
        // Build a 64x64 surface with deterministic, non-uniform planes.
        let (w, h) = (64usize, 64usize);
        let (uw, uh) = (w / 2, h / 2);
        let mut frame = FrameBuffer::new(w, h);
        for (i, p) in frame.y_plane_mut().iter_mut().enumerate() {
            *p = byte(i, 251, 0);
        }
        for (i, p) in frame.u_plane_mut().iter_mut().enumerate() {
            *p = byte(i, 200, 1);
        }
        for (i, p) in frame.v_plane_mut().iter_mut().enumerate() {
            *p = byte(i, 150, 100);
        }
        let expected = frame.clone();

        // Lay luma and chroma out at distinct, aligned guest addresses.
        let luma_addr = 0x1000u64;
        let chroma_addr = 0x20000u64;
        let mem = FlatMemory {
            bytes: RefCell::new(vec![0; 0x40000]),
        };
        write(&mem, &frame, luma_addr, chroma_addr);

        // De-swizzle luma and compare to the original Y plane.
        let mut bl_luma = vec![0u8; block_linear_size(to_i32(w), to_i32(h), 1)];
        mem.read(luma_addr, &mut bl_luma);
        let mut linear_y = vec![0u8; w * h];
        convert_block_linear_to_linear(
            &mut linear_y,
            to_i32(w),
            to_i32(h),
            to_i32(w),
            1,
            GOB_BLOCKS_IN_Y,
            &bl_luma,
        );
        assert_eq!(linear_y, expected.y_plane());

        // De-swizzle chroma (2 bpp) and de-interleave the NV12 U/V samples.
        let mut bl_chroma = vec![0u8; block_linear_size(to_i32(uw), to_i32(uh), 2)];
        mem.read(chroma_addr, &mut bl_chroma);
        let mut linear_uv = vec![0u8; uw * 2 * uh];
        convert_block_linear_to_linear(
            &mut linear_uv,
            to_i32(uw),
            to_i32(uh),
            to_i32(uw * 2),
            2,
            GOB_BLOCKS_IN_Y,
            &bl_chroma,
        );
        for y in 0..uh {
            for x in 0..uw {
                assert_eq!(
                    linear_uv[y * uw * 2 + x * 2],
                    expected.u_plane()[y * uw + x]
                );
                assert_eq!(
                    linear_uv[y * uw * 2 + x * 2 + 1],
                    expected.v_plane()[y * uw + x]
                );
            }
        }
    }
}
