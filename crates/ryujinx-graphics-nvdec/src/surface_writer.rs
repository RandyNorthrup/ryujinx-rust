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

/// Buffers [`write()`] and [`write_interlaced`] reuse from frame to frame.
#[derive(Default)]
pub struct SwizzleScratch {
    /// The block-linear plane last written to guest memory.
    block_linear: Vec<u8>,
    /// The chroma plane with its U and V samples interleaved.
    linear_uv: Vec<u8>,
}

/// A linear plane of a decoded surface, or the rows of it that make up a field.
#[derive(Clone, Copy)]
struct Plane<'a> {
    data: &'a [u8],
    width: usize,
    height: usize,
    stride: usize,
}

impl<'a> Plane<'a> {
    fn luma(surface: &'a dyn Surface) -> Self {
        Self {
            data: surface.y_plane(),
            width: surface.width(),
            height: surface.height(),
            stride: surface.stride(),
        }
    }

    /// The U and V planes.
    fn chroma(surface: &'a dyn Surface) -> [Self; 2] {
        [surface.u_plane(), surface.v_plane()].map(|data| Self {
            data,
            width: surface.uv_width(),
            height: surface.uv_height(),
            stride: surface.uv_stride(),
        })
    }

    /// The even rows (the top field) if `first_row` is 0, or the odd ones (the
    /// bottom field) if it is 1. A plane of fewer than two rows has neither.
    fn field(self, first_row: usize) -> Self {
        let height = self.height / 2;
        let start = if height == 0 {
            0
        } else {
            first_row * self.stride
        };
        Self {
            data: &self.data[start..],
            height,
            stride: self.stride * 2,
            ..self
        }
    }

    const fn is_empty(&self) -> bool {
        self.width == 0 || self.height == 0
    }
}

/// Writes `surface`'s luma plane to `luma_address` and its (interleaved) chroma
/// plane to `chroma_address`, both in block-linear layout. Port of
/// `SurfaceWriter.Write` (progressive frames).
pub fn write(
    mem: &dyn DeviceMemory,
    surface: &dyn Surface,
    luma_address: u64,
    chroma_address: u64,
    scratch: &mut SwizzleScratch,
) {
    write_luma(mem, luma_address, Plane::luma(surface), scratch);
    write_chroma(mem, chroma_address, Plane::chroma(surface), scratch);
}

/// Writes an interlaced `surface` to the four NVDEC field addresses.
///
/// Splits even rows (top field) and odd rows (bottom field) into half-height
/// block-linear luma & chroma surfaces for PAFF/MBAFF H.264 streams.
pub fn write_interlaced(
    mem: &dyn DeviceMemory,
    surface: &dyn Surface,
    [luma_top, luma_bottom]: [u64; 2],
    [chroma_top, chroma_bottom]: [u64; 2],
    scratch: &mut SwizzleScratch,
) {
    let luma = Plane::luma(surface);
    let chroma = Plane::chroma(surface);
    for (row, luma_address, chroma_address) in
        [(0, luma_top, chroma_top), (1, luma_bottom, chroma_bottom)]
    {
        write_luma(mem, luma_address, luma.field(row), scratch);
        let field = chroma.map(|plane| plane.field(row));
        write_chroma(mem, chroma_address, field, scratch);
    }
}

/// Swizzles `luma` into block-linear layout and writes it to `address`.
fn write_luma(mem: &dyn DeviceMemory, address: u64, luma: Plane<'_>, scratch: &mut SwizzleScratch) {
    if !luma.is_empty() {
        write_plane(mem, address, luma, 1, &mut scratch.block_linear);
    }
}

/// Interleaves the U and V planes (NV12 semi-planar: `U V U V ...`), swizzles the
/// result into block-linear layout and writes it to `address`.
fn write_chroma(
    mem: &dyn DeviceMemory,
    address: u64,
    [u, v]: [Plane<'_>; 2],
    scratch: &mut SwizzleScratch,
) {
    if u.is_empty() {
        return;
    }
    let linear_stride = u.width * 2;
    // Every sample is overwritten below.
    scratch.linear_uv.resize(linear_stride * u.height, 0);
    for (y, dst_row) in scratch
        .linear_uv
        .chunks_exact_mut(linear_stride)
        .enumerate()
    {
        let u_row = &u.data[y * u.stride..][..u.width];
        let v_row = &v.data[y * v.stride..][..v.width];
        for ((pair, &u), &v) in dst_row.chunks_exact_mut(2).zip(u_row).zip(v_row) {
            pair[0] = u;
            pair[1] = v;
        }
    }
    let interleaved = Plane {
        data: &scratch.linear_uv,
        stride: linear_stride,
        ..u
    };
    write_plane(mem, address, interleaved, 2, &mut scratch.block_linear);
}

/// Swizzles `plane` into `block_linear` via [`convert_linear_to_block_linear`] and
/// writes it to `address`.
fn write_plane(
    mem: &dyn DeviceMemory,
    address: u64,
    plane: Plane<'_>,
    bytes_per_pixel: i32,
    block_linear: &mut Vec<u8>,
) {
    let width = to_i32(plane.width);
    let height = to_i32(plane.height);
    // The swizzle skips the padding of partly covered blocks, so it must not find
    // the last plane there.
    block_linear.clear();
    block_linear.resize(block_linear_size(width, height, bytes_per_pixel), 0);
    convert_linear_to_block_linear(
        block_linear,
        width,
        height,
        to_i32(plane.stride),
        bytes_per_pixel,
        GOB_BLOCKS_IN_Y,
        plane.data,
    );
    mem.write(address, block_linear);
}

#[cfg(test)]
mod tests {
    use super::{
        GOB_BLOCKS_IN_Y, SwizzleScratch, block_linear_size, to_i32, write, write_interlaced,
    };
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
        write(
            &mem,
            &frame,
            luma_addr,
            chroma_addr,
            &mut SwizzleScratch::default(),
        );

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

    /// A surface whose rows all differ from one another.
    fn patterned_frame(width: usize, height: usize) -> FrameBuffer {
        let mut frame = FrameBuffer::new(width, height);
        for (i, p) in frame.y_plane_mut().iter_mut().enumerate() {
            *p = byte(i, 251, 1);
        }
        for (i, p) in frame.u_plane_mut().iter_mut().enumerate() {
            *p = byte(i, 199, 1);
        }
        for (i, p) in frame.v_plane_mut().iter_mut().enumerate() {
            *p = byte(i, 149, 100);
        }
        frame
    }

    /// The guest memory after `write` has filled some of it.
    fn written(write: impl FnOnce(&FlatMemory)) -> Vec<u8> {
        let mem = FlatMemory {
            bytes: RefCell::new(vec![0xAA; 0x40000]),
        };
        write(&mem);
        mem.bytes.into_inner()
    }

    #[test]
    fn reused_scratch_does_not_show_in_the_output() {
        let write_all = |frame: &FrameBuffer, scratch: &mut SwizzleScratch| {
            written(|mem| {
                write(mem, frame, 0, 0x10000, scratch);
                write_interlaced(mem, frame, [0x20000, 0x28000], [0x30000, 0x38000], scratch);
            })
        };
        let mut scratch = SwizzleScratch::default();
        write_all(&patterned_frame(128, 128), &mut scratch);
        let capacities = [
            scratch.block_linear.capacity(),
            scratch.linear_uv.capacity(),
        ];

        // None of the smaller sizes fill their last blocks.
        for (width, height) in [(50, 38), (33, 17), (2, 1), (0, 0), (128, 128)] {
            let frame = patterned_frame(width, height);
            assert!(
                write_all(&frame, &mut scratch)
                    == write_all(&frame, &mut SwizzleScratch::default()),
                "{width}x{height}"
            );
        }
        assert_eq!(
            [
                scratch.block_linear.capacity(),
                scratch.linear_uv.capacity()
            ],
            capacities
        );
    }

    #[test]
    fn interlaced_writeback_splits_the_fields() {
        let (width, height) = (50, 40);
        let frame = patterned_frame(width, height);
        let [top, bottom] = [0, 1].map(|first_row| {
            let copy_rows = |dst: &mut [u8], src: &[u8], width| {
                let rows = src.chunks_exact(width).skip(first_row).step_by(2);
                for (dst, src) in dst.chunks_exact_mut(width).zip(rows) {
                    dst.copy_from_slice(src);
                }
            };
            let mut field = FrameBuffer::new(width, height / 2);
            copy_rows(field.y_plane_mut(), frame.y_plane(), width);
            copy_rows(field.u_plane_mut(), frame.u_plane(), frame.uv_width());
            copy_rows(field.v_plane_mut(), frame.v_plane(), frame.uv_width());
            field
        });

        let scratch = &mut SwizzleScratch::default();
        let expected = written(|mem| {
            write(mem, &top, 0, 0x20000, scratch);
            write(mem, &bottom, 0x10000, 0x30000, scratch);
        });
        let fields = written(|mem| {
            write_interlaced(mem, &frame, [0, 0x10000], [0x20000, 0x30000], scratch);
        });
        assert!(fields == expected);
    }
}
