// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

use std::cmp;

use ryujinx_common::utilities::bit_utils::{align_down_i32, align_up_i32, div_round_up_i32};

use crate::block_linear_constants::{GOB_HEIGHT, GOB_STRIDE};
use crate::block_linear_layout::BlockLinearLayout;
use crate::size_info::SizeInfo;

/// Host stride alignment for linear texture data.
pub const HOST_STRIDE_ALIGNMENT: i32 = 4;

/// Minimum byte count before running [`is_all_zero`] ahead of CPU deswizzling.
/// Keeps tiny textures branch-free while turning freshly zero-initialized
/// multi-MiB render targets, depth buffers, and sparse tiles into ~30 GB/s
/// SIMD scans instead of 500+ ms single-threaded GOB gathers.
const ZERO_FAST_PATH_MIN_BYTES: usize = 16_384;

/// Minimum single-level output size before fanning block-linear deswizzling
/// across worker threads via `std::thread::scope`.
const PARALLEL_DESWIZZLE_MIN_BYTES: usize = 2 * 1024 * 1024;

/// Deswizzles rows `y_start..y_end` of slice `z` from `data[in_base..]` into
/// `dst` (starting at `out_offs`). Shared by both serial and parallel paths so
/// their output is guaranteed bit-identical.
#[allow(clippy::too_many_arguments)]
#[inline]
fn deswizzle_slice_rows(
    layout: &mut BlockLinearLayout,
    dst: &mut [u8],
    out_offs: &mut usize,
    data: &[u8],
    in_base: usize,
    z: i32,
    y_start: i32,
    y_end: i32,
    w: i32,
    stride_trunc64: i32,
    stride_trunc: i32,
    x_start: i32,
    bpp: usize,
    x4_stride: usize,
    out_stride_gap: usize,
) {
    layout.set_z(z);
    for y in y_start..y_end {
        layout.set_y(y);

        let mut x = 0i32;
        while x < stride_trunc64 {
            let offset = in_base + layout.get_offset_with_line_offset64(x) as usize;
            copy_16(dst, out_offs, data, offset);
            copy_16(dst, out_offs, data, offset + x4_stride);
            copy_16(dst, out_offs, data, offset + 0x100);
            copy_16(dst, out_offs, data, offset + 0x100 + x4_stride);
            x += 64;
        }

        while x < stride_trunc {
            let offset = in_base + layout.get_offset_with_line_offset16(x) as usize;
            copy_16(dst, out_offs, data, offset);
            x += 16;
        }

        for px in x_start..w {
            let offset = in_base + layout.get_offset(px) as usize;
            dst[*out_offs..*out_offs + bpp].copy_from_slice(&data[offset..offset + bpp]);
            *out_offs += bpp;
        }

        *out_offs += out_stride_gap;
    }
}

/// Fast 64-byte-unrolled all-zero check (auto-vectorizes to AVX2/NEON `or`).
#[inline]
fn is_all_zero(data: &[u8]) -> bool {
    let mut chunks64 = data.chunks_exact(64);
    for chunk in chunks64.by_ref() {
        let a = u64::from_ne_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        let b = u64::from_ne_bytes([
            chunk[8], chunk[9], chunk[10], chunk[11], chunk[12], chunk[13], chunk[14], chunk[15],
        ]);
        let c = u64::from_ne_bytes([
            chunk[16], chunk[17], chunk[18], chunk[19], chunk[20], chunk[21], chunk[22], chunk[23],
        ]);
        let d = u64::from_ne_bytes([
            chunk[24], chunk[25], chunk[26], chunk[27], chunk[28], chunk[29], chunk[30], chunk[31],
        ]);
        let e = u64::from_ne_bytes([
            chunk[32], chunk[33], chunk[34], chunk[35], chunk[36], chunk[37], chunk[38], chunk[39],
        ]);
        let f = u64::from_ne_bytes([
            chunk[40], chunk[41], chunk[42], chunk[43], chunk[44], chunk[45], chunk[46], chunk[47],
        ]);
        let g = u64::from_ne_bytes([
            chunk[48], chunk[49], chunk[50], chunk[51], chunk[52], chunk[53], chunk[54], chunk[55],
        ]);
        let h = u64::from_ne_bytes([
            chunk[56], chunk[57], chunk[58], chunk[59], chunk[60], chunk[61], chunk[62], chunk[63],
        ]);
        if (a | b | c | d | e | f | g | h) != 0 {
            return false;
        }
    }
    chunks64.remainder().iter().all(|&b| b == 0)
}

/// Convert a single 2D block-linear tile or mip slice into tightly-packed
/// linear layout (`width_blocks * bytes_per_pixel` bytes per row × `height_blocks`
/// rows).
///
/// Used by sparse virtual textures to deswizzle a single contiguous 64 KiB
/// guest tile (or a single mip-tail slice) without allocating or reading the
/// surrounding multi-GiB virtual texture.
///
/// * `width_blocks` - visible tile width in blocks/pixels (`<= aligned_width_blocks`)
/// * `height_blocks` - visible tile height in blocks/pixels
/// * `aligned_width_blocks` - GOB-aligned stride width in blocks/pixels of `data`
/// * `bytes_per_pixel` - bytes per pixel or compressed block (1, 2, 4, 8, or 16)
/// * `gob_blocks_in_y` - GOBs per block in Y for this mip level (`1..=32`, power of 2)
/// * `data` - swizzled guest tile bytes
/// * `ampere_gob` - `true` for Switch 2 / Ampere GOB sector order
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn deswizzle_block_linear_tile(
    width_blocks: i32,
    height_blocks: i32,
    aligned_width_blocks: i32,
    bytes_per_pixel: i32,
    gob_blocks_in_y: i32,
    data: &[u8],
    ampere_gob: bool,
) -> Vec<u8> {
    if width_blocks <= 0 || height_blocks <= 0 || bytes_per_pixel <= 0 {
        return Vec::new();
    }
    let row_bytes = (width_blocks * bytes_per_pixel) as usize;
    let mut dst = vec![0u8; row_bytes * (height_blocks as usize)];
    if data.len() >= ZERO_FAST_PATH_MIN_BYTES && is_all_zero(data) {
        return dst;
    }
    let stride_trunc64 = align_down_i32(width_blocks * bytes_per_pixel, 64);
    let stride_trunc = align_down_i32(width_blocks * bytes_per_pixel, 16);
    let x_start = stride_trunc / bytes_per_pixel;
    let bpp = bytes_per_pixel as usize;
    let x4_stride: usize = if ampere_gob { 0x40 } else { 0x20 };

    let mut layout = BlockLinearLayout::new_with_order(
        aligned_width_blocks.max(width_blocks),
        height_blocks,
        gob_blocks_in_y.max(1),
        1,
        bytes_per_pixel,
        ampere_gob,
    );

    let mut out_pos: usize = 0;
    for y in 0..height_blocks {
        layout.set_y(y);

        let mut x = 0i32;
        while x < stride_trunc64 {
            let offset = layout.get_offset_with_line_offset64(x) as usize;
            if offset + 0x100 + x4_stride + 16 <= data.len() {
                copy_16(&mut dst, &mut out_pos, data, offset);
                copy_16(&mut dst, &mut out_pos, data, offset + x4_stride);
                copy_16(&mut dst, &mut out_pos, data, offset + 0x100);
                copy_16(&mut dst, &mut out_pos, data, offset + 0x100 + x4_stride);
            } else {
                out_pos += 64;
            }
            x += 64;
        }

        while x < stride_trunc {
            let offset = layout.get_offset_with_line_offset16(x) as usize;
            if offset + 16 <= data.len() {
                copy_16(&mut dst, &mut out_pos, data, offset);
            } else {
                out_pos += 16;
            }
            x += 16;
        }

        for px in x_start..width_blocks {
            let offset = layout.get_offset(px) as usize;
            if offset + bpp <= data.len() {
                dst[out_pos..out_pos + bpp].copy_from_slice(&data[offset..offset + bpp]);
            }
            out_pos += bpp;
        }
    }

    dst
}

/// Convert a sub-rectangle `(x0..x0+rect_w, y0..y0+rect_h)` of a single-level,
/// single-layer 2D block-linear texture into tightly-packed linear bytes
/// (`rect_w * bytes_per_pixel` bytes per row × `rect_h` rows).
///
/// `x0` must be GOB-aligned (`(x0 * bytes_per_pixel) % 64 == 0`), matching the
/// block-linear GOB tile grid so interior 64-byte chunks copy via the fast
/// 4×16B path without touching unmodified regions of the texture.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn deswizzle_block_linear_rect(
    full_width: i32,
    full_height: i32,
    x0: i32,
    y0: i32,
    rect_w: i32,
    rect_h: i32,
    bytes_per_pixel: i32,
    gob_blocks_in_y: i32,
    data: &[u8],
    ampere_gob: bool,
) -> Vec<u8> {
    if rect_w <= 0 || rect_h <= 0 || bytes_per_pixel <= 0 {
        return Vec::new();
    }
    let bpp = bytes_per_pixel as usize;
    let row_bytes = (rect_w as usize) * bpp;
    let mut dst = vec![0u8; row_bytes * (rect_h as usize)];
    if data.len() >= ZERO_FAST_PATH_MIN_BYTES && is_all_zero(data) {
        return dst;
    }

    let alignment = GOB_STRIDE / bytes_per_pixel;
    let w_aligned = align_up_i32(full_width, alignment);
    let mut layout = BlockLinearLayout::new_with_order(
        w_aligned,
        full_height,
        gob_blocks_in_y.max(1),
        1,
        bytes_per_pixel,
        ampere_gob,
    );
    let x4_stride: usize = if ampere_gob { 0x40 } else { 0x20 };

    let x_byte_start = x0 * bytes_per_pixel;
    let x_byte_end = (x0 + rect_w) * bytes_per_pixel;
    let x_byte_trunc64 = x_byte_start + align_down_i32(x_byte_end - x_byte_start, 64);
    let x_byte_trunc16 = x_byte_start + align_down_i32(x_byte_end - x_byte_start, 16);
    let px_tail_start = x_byte_trunc16 / bytes_per_pixel;
    let px_end = x0 + rect_w;

    let mut out_pos = 0usize;
    for y in y0..(y0 + rect_h) {
        layout.set_y(y);
        let mut xb = x_byte_start;
        while xb < x_byte_trunc64 {
            let offset = layout.get_offset_with_line_offset64(xb) as usize;
            if offset + 0x100 + x4_stride + 16 <= data.len() {
                copy_16(&mut dst, &mut out_pos, data, offset);
                copy_16(&mut dst, &mut out_pos, data, offset + x4_stride);
                copy_16(&mut dst, &mut out_pos, data, offset + 0x100);
                copy_16(&mut dst, &mut out_pos, data, offset + 0x100 + x4_stride);
            } else {
                out_pos += 64;
            }
            xb += 64;
        }
        while xb < x_byte_trunc16 {
            let offset = layout.get_offset_with_line_offset16(xb) as usize;
            if offset + 16 <= data.len() {
                copy_16(&mut dst, &mut out_pos, data, offset);
            } else {
                out_pos += 16;
            }
            xb += 16;
        }
        for px in px_tail_start..px_end {
            let offset = layout.get_offset(px) as usize;
            if offset + bpp <= data.len() {
                dst[out_pos..out_pos + bpp].copy_from_slice(&data[offset..offset + bpp]);
            }
            out_pos += bpp;
        }
    }
    dst
}

/// Convert a single-level block-linear texture to linear layout (in-place into `dst`).
#[allow(clippy::too_many_arguments)]
pub fn convert_block_linear_to_linear(
    dst: &mut [u8],
    width: i32,
    height: i32,
    stride: i32,
    bytes_per_pixel: i32,
    gob_blocks_in_y: i32,
    data: &[u8],
) {
    let stride_trunc64 = align_down_i32(width * bytes_per_pixel, 64);
    let stride_trunc = align_down_i32(width * bytes_per_pixel, 16);
    let x_start = stride_trunc / bytes_per_pixel;
    let out_stride_gap = stride - width * bytes_per_pixel;
    if data.len() >= ZERO_FAST_PATH_MIN_BYTES && is_all_zero(data) {
        let row_bytes = (width * bytes_per_pixel) as usize;
        if out_stride_gap == 0 {
            dst[..row_bytes * (height as usize)].fill(0);
        } else {
            let mut out_pos = 0usize;
            for _ in 0..height {
                dst[out_pos..out_pos + row_bytes].fill(0);
                out_pos += stride as usize;
            }
        }
        return;
    }
    let alignment = GOB_STRIDE / bytes_per_pixel;
    let w_aligned = align_up_i32(width, alignment);

    let mut layout = BlockLinearLayout::new(w_aligned, height, gob_blocks_in_y, 1, bytes_per_pixel);

    let mut out_pos: usize = 0;

    for y in 0..height {
        layout.set_y(y);

        // 64-byte chunks
        let mut x = 0i32;
        while x < stride_trunc64 {
            let offset = layout.get_offset_with_line_offset64(x) as usize;
            // Copy 4 x 16B from non-contiguous GOB positions
            copy_16(dst, &mut out_pos, data, offset);
            copy_16(dst, &mut out_pos, data, offset + 0x20);
            copy_16(dst, &mut out_pos, data, offset + 0x100);
            copy_16(dst, &mut out_pos, data, offset + 0x120);
            x += 64;
        }

        // 16-byte chunks
        while x < stride_trunc {
            let offset = layout.get_offset_with_line_offset16(x) as usize;
            copy_16(dst, &mut out_pos, data, offset);
            x += 16;
        }

        // Remaining pixels
        for px in x_start..width {
            let offset = layout.get_offset(px) as usize;
            let bpp = bytes_per_pixel as usize;
            dst[out_pos..out_pos + bpp].copy_from_slice(&data[offset..offset + bpp]);
            out_pos += bpp;
        }

        out_pos += out_stride_gap as usize;
    }
}

/// Convert a multi-level, multi-layer block-linear texture to linear layout
/// using the default Tegra X1 (Maxwell) GOB order.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn convert_block_linear_to_linear_multilevel(
    width: i32,
    height: i32,
    depth: i32,
    slice_depth: i32,
    levels: i32,
    layers: i32,
    block_width: i32,
    block_height: i32,
    bytes_per_pixel: i32,
    gob_blocks_in_y: i32,
    gob_blocks_in_z: i32,
    gob_blocks_in_tile_x: i32,
    size_info: &SizeInfo,
    data: &[u8],
) -> Vec<u8> {
    convert_block_linear_to_linear_multilevel_with_order(
        width,
        height,
        depth,
        slice_depth,
        levels,
        layers,
        block_width,
        block_height,
        bytes_per_pixel,
        gob_blocks_in_y,
        gob_blocks_in_z,
        gob_blocks_in_tile_x,
        size_info,
        data,
        false,
    )
}

/// Convert a multi-level, multi-layer block-linear texture to linear layout
/// with explicit GOB order (`ampere_gob = true` for Switch 2 / Ampere textures).
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn convert_block_linear_to_linear_multilevel_with_order(
    width: i32,
    height: i32,
    depth: i32,
    slice_depth: i32,
    levels: i32,
    layers: i32,
    block_width: i32,
    block_height: i32,
    bytes_per_pixel: i32,
    gob_blocks_in_y: i32,
    gob_blocks_in_z: i32,
    gob_blocks_in_tile_x: i32,
    size_info: &SizeInfo,
    data: &[u8],
    ampere_gob: bool,
) -> Vec<u8> {
    convert_block_linear_to_linear_multilevel_from_level(
        width,
        height,
        depth,
        slice_depth,
        levels,
        0,
        layers,
        block_width,
        block_height,
        bytes_per_pixel,
        gob_blocks_in_y,
        gob_blocks_in_z,
        gob_blocks_in_tile_x,
        size_info,
        data,
        ampere_gob,
    )
}

/// Like [`convert_block_linear_to_linear_multilevel_with_order`], but leaves out the
/// levels before `start_level`. All dimensions, `levels` and `data` still are those of the
/// whole texture, as the memory layout of a level depends on the ones before it.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn convert_block_linear_to_linear_multilevel_from_level(
    width: i32,
    height: i32,
    depth: i32,
    slice_depth: i32,
    levels: i32,
    start_level: i32,
    layers: i32,
    block_width: i32,
    block_height: i32,
    bytes_per_pixel: i32,
    gob_blocks_in_y: i32,
    gob_blocks_in_z: i32,
    gob_blocks_in_tile_x: i32,
    size_info: &SizeInfo,
    data: &[u8],
    ampere_gob: bool,
) -> Vec<u8> {
    let start_level = start_level.min(levels - 1).max(0);
    let out_size = get_texture_size(
        (width >> start_level).max(1),
        (height >> start_level).max(1),
        (slice_depth >> start_level).max(1),
        levels - start_level,
        layers,
        block_width,
        block_height,
        bytes_per_pixel,
    );

    let mut output = vec![0u8; out_size as usize];
    if data.len() >= ZERO_FAST_PATH_MIN_BYTES && is_all_zero(data) {
        return output;
    }
    let mut out_offs: usize = 0;

    let mut mip_gob_blocks_in_y = gob_blocks_in_y;
    let mut mip_gob_blocks_in_z = gob_blocks_in_z;

    let gob_width = (GOB_STRIDE / bytes_per_pixel) * gob_blocks_in_tile_x;
    let gob_height = gob_blocks_in_y * GOB_HEIGHT;

    for level in 0..levels {
        let w = (width >> level).max(1);
        let h = (height >> level).max(1);
        let d = (depth >> level).max(1);

        let w = div_round_up_i32(w, block_width);
        let h = div_round_up_i32(h, block_height);

        while h <= (mip_gob_blocks_in_y >> 1) * GOB_HEIGHT && mip_gob_blocks_in_y != 1 {
            mip_gob_blocks_in_y >>= 1;
        }

        if level > 0 && d <= (mip_gob_blocks_in_z >> 1) && mip_gob_blocks_in_z != 1 {
            mip_gob_blocks_in_z >>= 1;
        }

        // Only now, as the block size of the next levels follows from this one.
        if level < start_level {
            continue;
        }

        let stride_trunc = align_down_i32(w * bytes_per_pixel, 16);
        let stride_trunc64 = align_down_i32(w * bytes_per_pixel, 64);
        let x_start = stride_trunc / bytes_per_pixel;
        let stride = align_up_i32(w * bytes_per_pixel, HOST_STRIDE_ALIGNMENT);
        let out_stride_gap = (stride - w * bytes_per_pixel) as usize;

        let alignment = if d < gob_blocks_in_z || w <= gob_width || h <= gob_height {
            GOB_STRIDE / bytes_per_pixel
        } else {
            gob_width
        };

        let w_aligned = align_up_i32(w, alignment);

        let mut layout = BlockLinearLayout::new_with_order(
            w_aligned,
            h,
            mip_gob_blocks_in_y,
            mip_gob_blocks_in_z,
            bytes_per_pixel,
            ampere_gob,
        );
        let x4_stride: usize = if ampere_gob { 0x40 } else { 0x20 };

        let sd = (slice_depth >> level).max(1);
        let bpp = bytes_per_pixel as usize;

        // The inner loops walk `out_offs` from the level's start; afterwards the
        // level advances by its full output size. C# tracks the walk pointer
        // (`outPtr`) and the level offset (`outOffs`) separately, advancing
        // `outOffs += stride * h * d * layers` so the advance stays correct
        // across all mip levels (and when `sliceDepth != depth`).
        let level_start = out_offs;
        let level_written = (stride as usize)
            .saturating_mul(h as usize)
            .saturating_mul(sd as usize)
            .saturating_mul(layers as usize);
        let mip_offset = size_info.get_mip_offset(level);
        let layer_stride = size_info.layer_size;

        let max_workers = if level_written >= PARALLEL_DESWIZZLE_MIN_BYTES {
            let n = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
            if n <= 6 {
                n.min(2)
            } else if n <= 8 {
                3
            } else {
                (n / 2).clamp(2, 6)
            }
        } else {
            1
        };

        if max_workers >= 2 && layers >= 2 {
            let workers = max_workers.min(layers as usize);
            let layers_per_chunk = (layers as usize).div_ceil(workers);
            let layer_out_bytes = (stride as usize) * (h as usize) * (sd as usize);
            let chunk_bytes = layers_per_chunk * layer_out_bytes;
            let level_slice = &mut output[level_start..level_start + level_written];
            std::thread::scope(|scope| {
                for (chunk_idx, dst_chunk) in level_slice.chunks_mut(chunk_bytes).enumerate() {
                    let layer_start = (chunk_idx * layers_per_chunk) as i32;
                    let layer_end =
                        ((chunk_idx + 1) * layers_per_chunk).min(layers as usize) as i32;
                    scope.spawn(move || {
                        let mut worker_layout = BlockLinearLayout::new_with_order(
                            w_aligned,
                            h,
                            mip_gob_blocks_in_y,
                            mip_gob_blocks_in_z,
                            bytes_per_pixel,
                            ampere_gob,
                        );
                        let mut local_offs = 0usize;
                        for layer in layer_start..layer_end {
                            let in_base = (layer * layer_stride + mip_offset) as usize;
                            for z in 0..sd {
                                deswizzle_slice_rows(
                                    &mut worker_layout,
                                    dst_chunk,
                                    &mut local_offs,
                                    data,
                                    in_base,
                                    z,
                                    0,
                                    h,
                                    w,
                                    stride_trunc64,
                                    stride_trunc,
                                    x_start,
                                    bpp,
                                    x4_stride,
                                    out_stride_gap,
                                );
                            }
                        }
                    });
                }
            });
        } else if max_workers >= 2 && layers == 1 && sd == 1 && h >= 64 {
            let workers = max_workers.min((h as usize) / 8);
            let rows_per_chunk = (h as usize).div_ceil(workers);
            let chunk_bytes = rows_per_chunk * (stride as usize);
            let in_base = mip_offset as usize;
            let level_slice = &mut output[level_start..level_start + level_written];
            std::thread::scope(|scope| {
                for (chunk_idx, dst_chunk) in level_slice.chunks_mut(chunk_bytes).enumerate() {
                    let y_start = (chunk_idx * rows_per_chunk) as i32;
                    let y_end = ((chunk_idx + 1) * rows_per_chunk).min(h as usize) as i32;
                    scope.spawn(move || {
                        let mut worker_layout = BlockLinearLayout::new_with_order(
                            w_aligned,
                            h,
                            mip_gob_blocks_in_y,
                            mip_gob_blocks_in_z,
                            bytes_per_pixel,
                            ampere_gob,
                        );
                        let mut local_offs = 0usize;
                        deswizzle_slice_rows(
                            &mut worker_layout,
                            dst_chunk,
                            &mut local_offs,
                            data,
                            in_base,
                            0,
                            y_start,
                            y_end,
                            w,
                            stride_trunc64,
                            stride_trunc,
                            x_start,
                            bpp,
                            x4_stride,
                            out_stride_gap,
                        );
                    });
                }
            });
        } else if max_workers >= 2 && layers == 1 && sd >= 2 {
            let workers = max_workers.min(sd as usize);
            let slices_per_chunk = (sd as usize).div_ceil(workers);
            let slice_out_bytes = (stride as usize) * (h as usize);
            let chunk_bytes = slices_per_chunk * slice_out_bytes;
            let in_base = mip_offset as usize;
            let level_slice = &mut output[level_start..level_start + level_written];
            std::thread::scope(|scope| {
                for (chunk_idx, dst_chunk) in level_slice.chunks_mut(chunk_bytes).enumerate() {
                    let z_start = (chunk_idx * slices_per_chunk) as i32;
                    let z_end = ((chunk_idx + 1) * slices_per_chunk).min(sd as usize) as i32;
                    scope.spawn(move || {
                        let mut worker_layout = BlockLinearLayout::new_with_order(
                            w_aligned,
                            h,
                            mip_gob_blocks_in_y,
                            mip_gob_blocks_in_z,
                            bytes_per_pixel,
                            ampere_gob,
                        );
                        let mut local_offs = 0usize;
                        for z in z_start..z_end {
                            deswizzle_slice_rows(
                                &mut worker_layout,
                                dst_chunk,
                                &mut local_offs,
                                data,
                                in_base,
                                z,
                                0,
                                h,
                                w,
                                stride_trunc64,
                                stride_trunc,
                                x_start,
                                bpp,
                                x4_stride,
                                out_stride_gap,
                            );
                        }
                    });
                }
            });
        } else {
            for layer in 0..layers {
                let in_base = (layer * layer_stride + mip_offset) as usize;
                for z in 0..sd {
                    deswizzle_slice_rows(
                        &mut layout,
                        &mut output,
                        &mut out_offs,
                        data,
                        in_base,
                        z,
                        0,
                        h,
                        w,
                        stride_trunc64,
                        stride_trunc,
                        x_start,
                        bpp,
                        x4_stride,
                        out_stride_gap,
                    );
                }
            }
        }

        out_offs = level_start + (stride * h * d * layers) as usize;
    }

    output
}

/// Convert a strided linear texture to host-aligned linear layout.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn convert_linear_strided_to_linear(
    width: i32,
    height: i32,
    block_width: i32,
    block_height: i32,
    line_size: i32,
    stride: i32,
    bytes_per_pixel: i32,
    data: &[u8],
) -> Vec<u8> {
    let w = div_round_up_i32(width, block_width);
    let h = div_round_up_i32(height, block_height);

    let out_stride = align_up_i32(w * bytes_per_pixel, HOST_STRIDE_ALIGNMENT);
    let line_size = cmp::min(line_size, out_stride);

    let mut output = vec![0u8; (h * out_stride) as usize];
    if data.len() >= ZERO_FAST_PATH_MIN_BYTES && is_all_zero(data) {
        return output;
    }

    let mut in_offs: usize = 0;
    let mut out_offs: usize = 0;

    for _y in 0..h {
        let ls = line_size as usize;
        output[out_offs..out_offs + ls].copy_from_slice(&data[in_offs..in_offs + ls]);
        in_offs += stride as usize;
        out_offs += out_stride as usize;
    }

    output
}

/// Convert a single-level linear texture to block-linear layout (in-place into `dst`).
#[allow(clippy::too_many_arguments)]
pub fn convert_linear_to_block_linear(
    dst: &mut [u8],
    width: i32,
    height: i32,
    stride: i32,
    bytes_per_pixel: i32,
    gob_blocks_in_y: i32,
    data: &[u8],
) {
    let stride_trunc64 = align_down_i32(width * bytes_per_pixel, 64);
    let stride_trunc = align_down_i32(width * bytes_per_pixel, 16);
    let x_start = stride_trunc / bytes_per_pixel;
    let in_stride_gap = (stride - width * bytes_per_pixel) as usize;
    let alignment = GOB_STRIDE / bytes_per_pixel;
    let w_aligned = align_up_i32(width, alignment);

    let mut layout = BlockLinearLayout::new(w_aligned, height, gob_blocks_in_y, 1, bytes_per_pixel);

    let mut in_pos: usize = 0;
    let bpp = bytes_per_pixel as usize;

    for y in 0..height {
        layout.set_y(y);

        let mut x = 0i32;
        while x < stride_trunc64 {
            let offset = layout.get_offset_with_line_offset64(x) as usize;
            copy_16_reverse(dst, offset, data, &mut in_pos);
            copy_16_reverse(dst, offset + 0x20, data, &mut in_pos);
            copy_16_reverse(dst, offset + 0x100, data, &mut in_pos);
            copy_16_reverse(dst, offset + 0x120, data, &mut in_pos);
            x += 64;
        }

        while x < stride_trunc {
            let offset = layout.get_offset_with_line_offset16(x) as usize;
            copy_16_reverse(dst, offset, data, &mut in_pos);
            x += 16;
        }

        for px in x_start..width {
            let offset = layout.get_offset(px) as usize;
            dst[offset..offset + bpp].copy_from_slice(&data[in_pos..in_pos + bpp]);
            in_pos += bpp;
        }

        in_pos += in_stride_gap;
    }
}

/// Convert a multi-level, multi-layer linear texture to block-linear layout
/// using the default Tegra X1 (Maxwell) GOB order.
#[allow(clippy::too_many_arguments)]
pub fn convert_linear_to_block_linear_multilevel(
    output: &mut Vec<u8>,
    width: i32,
    height: i32,
    depth: i32,
    slice_depth: i32,
    levels: i32,
    layers: i32,
    block_width: i32,
    block_height: i32,
    bytes_per_pixel: i32,
    gob_blocks_in_y: i32,
    gob_blocks_in_z: i32,
    gob_blocks_in_tile_x: i32,
    size_info: &SizeInfo,
    data: &[u8],
) {
    convert_linear_to_block_linear_multilevel_with_order(
        output,
        width,
        height,
        depth,
        slice_depth,
        levels,
        layers,
        block_width,
        block_height,
        bytes_per_pixel,
        gob_blocks_in_y,
        gob_blocks_in_z,
        gob_blocks_in_tile_x,
        size_info,
        data,
        false,
    );
}

/// Convert a multi-level, multi-layer linear texture to block-linear layout
/// with explicit GOB order (`ampere_gob = true` for Switch 2 / Ampere textures).
#[allow(clippy::too_many_arguments)]
pub fn convert_linear_to_block_linear_multilevel_with_order(
    output: &mut Vec<u8>,
    width: i32,
    height: i32,
    depth: i32,
    slice_depth: i32,
    levels: i32,
    layers: i32,
    block_width: i32,
    block_height: i32,
    bytes_per_pixel: i32,
    gob_blocks_in_y: i32,
    gob_blocks_in_z: i32,
    gob_blocks_in_tile_x: i32,
    size_info: &SizeInfo,
    data: &[u8],
    ampere_gob: bool,
) {
    if output.is_empty() {
        output.resize(size_info.total_size as usize, 0);
        if data.len() >= ZERO_FAST_PATH_MIN_BYTES && is_all_zero(data) {
            return;
        }
    }

    let mut in_offs: usize = 0;

    let mut mip_gob_blocks_in_y = gob_blocks_in_y;
    let mut mip_gob_blocks_in_z = gob_blocks_in_z;

    let gob_width = (GOB_STRIDE / bytes_per_pixel) * gob_blocks_in_tile_x;
    let gob_height = gob_blocks_in_y * GOB_HEIGHT;

    for level in 0..levels {
        let w = (width >> level).max(1);
        let h = (height >> level).max(1);
        let d = (depth >> level).max(1);

        let w = div_round_up_i32(w, block_width);
        let h = div_round_up_i32(h, block_height);

        while h <= (mip_gob_blocks_in_y >> 1) * GOB_HEIGHT && mip_gob_blocks_in_y != 1 {
            mip_gob_blocks_in_y >>= 1;
        }

        if level > 0 && d <= (mip_gob_blocks_in_z >> 1) && mip_gob_blocks_in_z != 1 {
            mip_gob_blocks_in_z >>= 1;
        }

        let stride_trunc = align_down_i32(w * bytes_per_pixel, 16);
        let stride_trunc64 = align_down_i32(w * bytes_per_pixel, 64);
        let x_start = stride_trunc / bytes_per_pixel;
        let stride = align_up_i32(w * bytes_per_pixel, HOST_STRIDE_ALIGNMENT);
        let in_stride_gap = (stride - w * bytes_per_pixel) as usize;

        let alignment = if d < gob_blocks_in_z || w <= gob_width || h <= gob_height {
            GOB_STRIDE / bytes_per_pixel
        } else {
            gob_width
        };

        let w_aligned = align_up_i32(w, alignment);

        let mut layout = BlockLinearLayout::new_with_order(
            w_aligned,
            h,
            mip_gob_blocks_in_y,
            mip_gob_blocks_in_z,
            bytes_per_pixel,
            ampere_gob,
        );
        let x4_stride: usize = if ampere_gob { 0x40 } else { 0x20 };

        let sd = (slice_depth >> level).max(1);
        let bpp = bytes_per_pixel as usize;

        // The inner loops walk `in_offs` from the level's start; afterwards the
        // level advances by its full input size. C# tracks the read pointer
        // (`inPtr`) and the level offset (`inOffs`) separately, advancing
        // `inOffs += stride * h * d * layers`.
        let level_start = in_offs;

        for layer in 0..layers {
            let out_base =
                (layer * size_info.layer_size + size_info.get_mip_offset(level)) as usize;

            for z in 0..sd {
                layout.set_z(z);
                for y in 0..h {
                    layout.set_y(y);

                    let mut x = 0i32;
                    while x < stride_trunc64 {
                        let offset = out_base + layout.get_offset_with_line_offset64(x) as usize;
                        copy_16_from_input(output, offset, data, &mut in_offs);
                        copy_16_from_input(output, offset + x4_stride, data, &mut in_offs);
                        copy_16_from_input(output, offset + 0x100, data, &mut in_offs);
                        copy_16_from_input(output, offset + 0x100 + x4_stride, data, &mut in_offs);
                        x += 64;
                    }

                    while x < stride_trunc {
                        let offset = out_base + layout.get_offset_with_line_offset16(x) as usize;
                        copy_16_from_input(output, offset, data, &mut in_offs);
                        x += 16;
                    }

                    for px in x_start..w {
                        let offset = out_base + layout.get_offset(px) as usize;
                        output[offset..offset + bpp].copy_from_slice(&data[in_offs..in_offs + bpp]);
                        in_offs += bpp;
                    }

                    in_offs += in_stride_gap;
                }
            }
        }

        in_offs = level_start + (stride * h * d * layers) as usize;
    }
}

/// Convert a host-aligned linear texture to strided linear layout.
#[allow(clippy::too_many_arguments)]
pub fn convert_linear_to_linear_strided(
    output: &mut Vec<u8>,
    width: i32,
    height: i32,
    block_width: i32,
    block_height: i32,
    stride: i32,
    bytes_per_pixel: i32,
    data: &[u8],
) {
    let w = div_round_up_i32(width, block_width);
    let h = div_round_up_i32(height, block_height);

    let in_stride = align_up_i32(w * bytes_per_pixel, HOST_STRIDE_ALIGNMENT);
    let line_size = w * bytes_per_pixel;

    if in_stride == stride {
        if output.is_empty() {
            output.extend_from_slice(data);
        } else {
            let len = data.len().min(output.len());
            output[..len].copy_from_slice(&data[..len]);
        }
        return;
    }

    if output.is_empty() {
        output.resize((h * stride) as usize, 0);
    }

    let mut in_offs: usize = 0;
    let mut out_offs: usize = 0;

    for _y in 0..h {
        let ls = line_size as usize;
        output[out_offs..out_offs + ls].copy_from_slice(&data[in_offs..in_offs + ls]);
        in_offs += in_stride as usize;
        out_offs += stride as usize;
    }
}

// --- 16-byte copy helpers ---

/// Copy 16 bytes from `src[src_offset..]` to `dst[*dst_pos..]`, advancing `dst_pos`.
#[inline(always)]
fn copy_16(dst: &mut [u8], dst_pos: &mut usize, src: &[u8], src_offset: usize) {
    dst[*dst_pos..*dst_pos + 16].copy_from_slice(&src[src_offset..src_offset + 16]);
    *dst_pos += 16;
}

/// Copy 16 bytes from `src[*src_pos..]` to `dst[dst_offset..]`, advancing `src_pos`.
#[inline(always)]
fn copy_16_reverse(dst: &mut [u8], dst_offset: usize, src: &[u8], src_pos: &mut usize) {
    dst[dst_offset..dst_offset + 16].copy_from_slice(&src[*src_pos..*src_pos + 16]);
    *src_pos += 16;
}

/// Copy 16 bytes from `src[*src_pos..]` to `dst[dst_offset..]`, advancing `src_pos`.
#[inline(always)]
fn copy_16_from_input(dst: &mut [u8], dst_offset: usize, src: &[u8], src_pos: &mut usize) {
    dst[dst_offset..dst_offset + 16].copy_from_slice(&src[*src_pos..*src_pos + 16]);
    *src_pos += 16;
}

#[allow(clippy::too_many_arguments)]
fn get_texture_size(
    width: i32,
    height: i32,
    depth: i32,
    levels: i32,
    layers: i32,
    block_width: i32,
    block_height: i32,
    bytes_per_pixel: i32,
) -> i32 {
    let mut layer_size = 0i32;

    for level in 0..levels {
        let w = (width >> level).max(1);
        let h = (height >> level).max(1);
        let d = (depth >> level).max(1);

        let w = div_round_up_i32(w, block_width);
        let h = div_round_up_i32(h, block_height);

        let stride = align_up_i32(w * bytes_per_pixel, HOST_STRIDE_ALIGNMENT);
        layer_size += stride * h * d;
    }

    layer_size * layers
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::size_calculator::get_block_linear_texture_size;

    #[test]
    fn multilevel_round_trip_three_levels() {
        // A 3-level mip chain: the per-level offset advance only misbehaves at
        // level >= 3 (the reset after the last level is harmless), so two levels
        // would not exercise it. Round-trips linear -> block-linear -> linear and
        // requires an exact match, which fails if any level lands at a wrong offset.
        let (width, height, depth, slice_depth) = (128, 128, 1, 1);
        let (levels, layers) = (3, 1);
        let (bw, bh, bpp) = (1, 1, 4);
        let (gob_y, gob_z, gob_tile_x) = (4, 1, 1);

        let size_info = get_block_linear_texture_size(
            width, height, depth, levels, layers, bw, bh, bpp, gob_y, gob_z, gob_tile_x, 0,
        );

        let linear_size = get_texture_size(width, height, slice_depth, levels, layers, bw, bh, bpp);
        let linear_src: Vec<u8> = (0..linear_size).map(|i| (i & 0xFF) as u8).collect();

        let mut block_linear = Vec::new();
        convert_linear_to_block_linear_multilevel(
            &mut block_linear,
            width,
            height,
            depth,
            slice_depth,
            levels,
            layers,
            bw,
            bh,
            bpp,
            gob_y,
            gob_z,
            gob_tile_x,
            &size_info,
            &linear_src,
        );

        let linear_dst = convert_block_linear_to_linear_multilevel(
            width,
            height,
            depth,
            slice_depth,
            levels,
            layers,
            bw,
            bh,
            bpp,
            gob_y,
            gob_z,
            gob_tile_x,
            &size_info,
            &block_linear,
        );

        assert_eq!(linear_src, linear_dst, "3-level round-trip mismatch");
    }

    #[test]
    fn round_trip_block_linear_64x8() {
        // 64x8 texture, 4 bpp, gobBlocksInY=1
        let width = 64;
        let height = 8;
        let bpp = 4;
        let gob_blocks_in_y = 1;
        let stride = width * bpp; // 256

        // Create linear source data
        let mut linear_src = vec![0u8; (stride * height) as usize];
        for (i, b) in linear_src.iter_mut().enumerate() {
            *b = (i & 0xFF) as u8;
        }

        // Linear -> Block-linear
        let alignment = GOB_STRIDE / bpp;
        let w_aligned = align_up_i32(width, alignment);
        // Block-linear buffer needs to be large enough
        let bl_layout = BlockLinearLayout::new(w_aligned, height, gob_blocks_in_y, 1, bpp);
        let _ = bl_layout;
        // Compute needed size: for 64x8 with gobBlocksInY=1, bpp=4:
        // widthInGobs = ceil(64*4/64) = 4, robSize = 4*1*1*512 = 2048
        // sliceSize = ceil(8/(1*8)) * 2048 = 2048
        let bl_size = 2048;
        let mut block_linear = vec![0u8; bl_size];

        convert_linear_to_block_linear(
            &mut block_linear,
            width,
            height,
            stride,
            bpp,
            gob_blocks_in_y,
            &linear_src,
        );

        // Block-linear -> Linear
        let mut linear_dst = vec![0u8; (stride * height) as usize];
        convert_block_linear_to_linear(
            &mut linear_dst,
            width,
            height,
            stride,
            bpp,
            gob_blocks_in_y,
            &block_linear,
        );

        assert_eq!(linear_src, linear_dst, "round-trip mismatch");
    }

    #[test]
    fn linear_strided_to_linear() {
        let data = vec![1u8, 2, 3, 4, 0, 0, 5, 6, 7, 8, 0, 0];
        let result = convert_linear_strided_to_linear(4, 2, 1, 1, 4, 6, 1, &data);
        assert_eq!(result.len(), 8); // 2 rows * 4 bytes aligned to HostStrideAlignment=4
        assert_eq!(&result[..4], &[1, 2, 3, 4]);
        assert_eq!(&result[4..8], &[5, 6, 7, 8]);
    }

    #[test]
    fn texture_size_single_level() {
        let size = get_texture_size(64, 64, 1, 1, 1, 1, 1, 4);
        assert_eq!(size, 256 * 64); // stride=64*4=256, height=64
    }

    #[test]
    fn deswizzle_block_linear_tile_matches_full_mip_ampere_and_maxwell() {
        // 1024x1024 ASTC 8x8 -> 128x128 blocks (16 B/blk), gob_y=8, gob_tile_x=16 -> 2x2 64 KiB tiles
        let (width, height) = (1024, 1024);
        let (bw, bh, bpp) = (8, 8, 16);
        let (gob_y, gob_z, gob_tile_x) = (8, 1, 16);
        let w_blks = width / bw;
        let h_blks = height / bh;
        let tile_blks = 64; // 16 GOBs * 4 blocks/GOB = 64 blocks wide; 8 GOBs * 8 rows/GOB = 64 blocks tall
        let rob_size = 2 * 65_536; // 2 tiles wide * 64 KiB

        let size_info = get_block_linear_texture_size(
            width, height, 1, 1, 1, bw, bh, bpp, gob_y, gob_z, gob_tile_x, 0,
        );
        assert_eq!(size_info.total_size_u64, 4 * 65_536);

        let linear_src: Vec<u8> = (0..(w_blks * h_blks * bpp))
            .map(|i| ((i.wrapping_mul(37) ^ (i >> 7)) & 0xFF) as u8)
            .collect();

        for ampere_gob in [false, true] {
            let mut swizzled = Vec::new();
            convert_linear_to_block_linear_multilevel_with_order(
                &mut swizzled,
                width,
                height,
                1,
                1,
                1,
                1,
                bw,
                bh,
                bpp,
                gob_y,
                gob_z,
                gob_tile_x,
                &size_info,
                &linear_src,
                ampere_gob,
            );
            assert_eq!(swizzled.len(), 4 * 65_536);

            for ty in 0..2 {
                for tx in 0..2 {
                    let tile_off = (ty * rob_size + tx * 65_536) as usize;
                    let tile_linear = deswizzle_block_linear_tile(
                        tile_blks,
                        tile_blks,
                        tile_blks,
                        bpp,
                        gob_y,
                        &swizzled[tile_off..tile_off + 65_536],
                        ampere_gob,
                    );
                    assert_eq!(tile_linear.len(), 65_536);
                    let row_bytes = (tile_blks * bpp) as usize;
                    let full_stride = (w_blks * bpp) as usize;
                    for row in 0..tile_blks as usize {
                        let full_y = (ty as usize) * (tile_blks as usize) + row;
                        let full_x = (tx as usize) * row_bytes;
                        let expected = &linear_src[full_y * full_stride + full_x
                            ..full_y * full_stride + full_x + row_bytes];
                        let got = &tile_linear[row * row_bytes..(row + 1) * row_bytes];
                        assert_eq!(
                            got, expected,
                            "tile ({tx},{ty}) row {row} mismatch (ampere_gob={ampere_gob})"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn deswizzle_block_linear_rect_matches_full_mip_ampere_and_maxwell() {
        for &(width, height, bpp, gob_y) in &[
            (256, 128, 4, 16),
            (300, 170, 4, 8),
            (192, 96, 1, 4),
            (111, 73, 2, 2),
        ] {
            let mut eff_gob_y = gob_y;
            while height <= (eff_gob_y >> 1) * 8 && eff_gob_y != 1 {
                eff_gob_y >>= 1;
            }
            let size_info =
                get_block_linear_texture_size(width, height, 1, 1, 1, 1, 1, bpp, gob_y, 1, 1, 0);
            let stride = align_up_i32(width * bpp, HOST_STRIDE_ALIGNMENT) as usize;
            let mut linear_src = vec![0u8; stride * (height as usize)];
            for y in 0..height as usize {
                for x in 0..(width * bpp) as usize {
                    linear_src[y * stride + x] =
                        ((x.wrapping_mul(17) ^ y.wrapping_mul(31) ^ (x >> 3)) & 0xFF) as u8;
                }
            }
            let px_per_gob = 64 / bpp;
            for ampere_gob in [false, true] {
                let mut swizzled = Vec::new();
                convert_linear_to_block_linear_multilevel_with_order(
                    &mut swizzled,
                    width,
                    height,
                    1,
                    1,
                    1,
                    1,
                    1,
                    1,
                    bpp,
                    gob_y,
                    1,
                    1,
                    &size_info,
                    &linear_src,
                    ampere_gob,
                );
                // Test interior, right-edge (clipped odd width), and bottom-edge rects.
                let rects = [
                    (0, 0, px_per_gob.min(width), 8.min(height)),
                    (
                        px_per_gob.min(width - 1) / px_per_gob * px_per_gob,
                        8.min(height - 1),
                        (px_per_gob * 2)
                            .min(width - px_per_gob.min(width - 1) / px_per_gob * px_per_gob),
                        24.min(height - 8.min(height - 1)),
                    ),
                    (
                        ((width - 1) / px_per_gob) * px_per_gob,
                        ((height - 1) / 8) * 8,
                        width - ((width - 1) / px_per_gob) * px_per_gob,
                        height - ((height - 1) / 8) * 8,
                    ),
                ];
                for &(x0, y0, rw, rh) in &rects {
                    if rw <= 0 || rh <= 0 {
                        continue;
                    }
                    let got = deswizzle_block_linear_rect(
                        width, height, x0, y0, rw, rh, bpp, eff_gob_y, &swizzled, ampere_gob,
                    );
                    let row_bytes = (rw * bpp) as usize;
                    assert_eq!(got.len(), row_bytes * (rh as usize));
                    for ry in 0..rh as usize {
                        let expected_off = (y0 as usize + ry) * stride + (x0 * bpp) as usize;
                        assert_eq!(
                            &got[ry * row_bytes..(ry + 1) * row_bytes],
                            &linear_src[expected_off..expected_off + row_bytes],
                            "rect ({x0},{y0},{rw},{rh}) row {ry} mismatch (w={width},h={height},bpp={bpp},gob_y={gob_y},amp={ampere_gob})"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn is_all_zero_and_zero_fast_paths_are_bit_exact() {
        let mut buf = vec![0u8; 32_768 + 13];
        assert!(is_all_zero(&buf));
        for &pos in &[0usize, 7, 63, 64, 16_384, 32_767, 32_768 + 12] {
            buf[pos] = 1;
            assert!(!is_all_zero(&buf), "must detect non-zero byte at {pos}");
            buf[pos] = 0;
        }

        // Odd-width multi-level block-linear texture (mirrors 8177-wide D32F
        // shadow atlas) over >= 16 KiB zero guest data for both Maxwell & Ampere.
        let (width, height, bpp, gob_y) = (257, 64, 4, 8);
        let size_info =
            get_block_linear_texture_size(width, height, 1, 2, 1, 1, 1, bpp, gob_y, 1, 1, 0);
        let zero_bl = vec![0u8; size_info.total_size as usize];
        assert!(zero_bl.len() >= ZERO_FAST_PATH_MIN_BYTES);

        for ampere_gob in [false, true] {
            let linear = convert_block_linear_to_linear_multilevel_with_order(
                width, height, 1, 1, 2, 1, 1, 1, bpp, gob_y, 1, 1, &size_info, &zero_bl, ampere_gob,
            );
            let expected_len = get_texture_size(width, height, 1, 2, 1, 1, 1, bpp) as usize;
            assert_eq!(linear.len(), expected_len);
            assert!(linear.iter().all(|&b| b == 0));
        }

        // In-place convert_block_linear_to_linear must zero active row bytes
        // while preserving out_stride_gap sentinel bytes.
        let (w, h, bpp2, stride) = (128, 64, 4, 128 * 4 + 16);
        let single_size = get_block_linear_texture_size(w, h, 1, 1, 1, 1, 1, bpp2, 8, 1, 1, 0);
        let zero_single = vec![0u8; single_size.total_size as usize];
        let mut dst = vec![0xAAu8; (stride * h) as usize];
        convert_block_linear_to_linear(&mut dst, w, h, stride, bpp2, 8, &zero_single);
        for row in 0..h as usize {
            let row_start = row * (stride as usize);
            let active_end = row_start + (w * bpp2) as usize;
            assert!(dst[row_start..active_end].iter().all(|&b| b == 0));
            assert!(
                dst[active_end..row_start + stride as usize]
                    .iter()
                    .all(|&b| b == 0xAA)
            );
        }
    }

    #[test]
    fn parallel_multilevel_deswizzle_matches_round_trip_for_large_2d_and_arrays() {
        // Case 1: Large odd-width single-layer 2D texture (> 2 MiB -> parallel row split)
        let (width, height, bpp, gob_y) = (1025, 640, 4, 16);
        let size_info =
            get_block_linear_texture_size(width, height, 1, 2, 1, 1, 1, bpp, gob_y, 1, 1, 0);
        let linear_size = get_texture_size(width, height, 1, 2, 1, 1, 1, bpp) as usize;
        assert!(linear_size >= PARALLEL_DESWIZZLE_MIN_BYTES);
        let linear_src: Vec<u8> = (0..linear_size)
            .map(|i| ((i.wrapping_mul(131) ^ (i >> 9) ^ 0x5A) & 0xFF) as u8)
            .collect();

        for ampere_gob in [false, true] {
            let mut swizzled = Vec::new();
            convert_linear_to_block_linear_multilevel_with_order(
                &mut swizzled,
                width,
                height,
                1,
                1,
                2,
                1,
                1,
                1,
                bpp,
                gob_y,
                1,
                1,
                &size_info,
                &linear_src,
                ampere_gob,
            );
            let roundtrip = convert_block_linear_to_linear_multilevel_with_order(
                width, height, 1, 1, 2, 1, 1, 1, bpp, gob_y, 1, 1, &size_info, &swizzled,
                ampere_gob,
            );
            assert_eq!(
                roundtrip, linear_src,
                "parallel 2D row-split mismatch (ampere_gob={ampere_gob})"
            );
        }

        // Case 2: Large multi-layer texture array (> 2 MiB -> parallel layer split)
        let (aw, ah, layers) = (256, 256, 12);
        let arr_info = get_block_linear_texture_size(aw, ah, 1, 2, layers, 1, 1, 4, 8, 1, 1, 0);
        let arr_linear_size = get_texture_size(aw, ah, 1, 2, layers, 1, 1, 4) as usize;
        assert!(arr_linear_size >= PARALLEL_DESWIZZLE_MIN_BYTES);
        let arr_src: Vec<u8> = (0..arr_linear_size)
            .map(|i| ((i.wrapping_mul(73) ^ (i >> 7) ^ 0xA5) & 0xFF) as u8)
            .collect();

        for ampere_gob in [false, true] {
            let mut swizzled = Vec::new();
            convert_linear_to_block_linear_multilevel_with_order(
                &mut swizzled,
                aw,
                ah,
                1,
                1,
                2,
                layers,
                1,
                1,
                4,
                8,
                1,
                1,
                &arr_info,
                &arr_src,
                ampere_gob,
            );
            let roundtrip = convert_block_linear_to_linear_multilevel_with_order(
                aw, ah, 1, 1, 2, layers, 1, 1, 4, 8, 1, 1, &arr_info, &swizzled, ampere_gob,
            );
            assert_eq!(
                roundtrip, arr_src,
                "parallel multi-layer split mismatch (ampere_gob={ampere_gob})"
            );
        }
    }

    #[test]
    fn strided_linear_rows_of_compressed_textures_are_measured_in_blocks() {
        // 16x8 texels are 4x2 blocks of 8 bytes, without space for 16 texels in a row.
        let (width, height, block, bpp) = (16, 8, 4, 8);
        let (row_bytes, stride) = (32, 48);
        let data: Vec<u8> = (1..=2 * row_bytes as u8).collect();
        let mut expected = vec![0u8; 2 * stride];
        for (output, input) in expected.chunks_mut(stride).zip(data.chunks(row_bytes)) {
            output[..row_bytes].copy_from_slice(input);
        }

        let mut output = Vec::new();
        let guest_stride = stride as i32;
        convert_linear_to_linear_strided(
            &mut output,
            width,
            height,
            block,
            block,
            guest_stride,
            bpp,
            &data,
        );
        assert_eq!(output, expected);

        // Bytes past the end of each row are kept.
        let mut output = vec![0xCC; 2 * stride];
        convert_linear_to_linear_strided(
            &mut output,
            width,
            height,
            block,
            block,
            guest_stride,
            bpp,
            &data,
        );
        for (output, expected) in output.chunks(stride).zip(expected.chunks(stride)) {
            assert_eq!(output[..row_bytes], expected[..row_bytes]);
            assert!(output[row_bytes..].iter().all(|&byte| byte == 0xCC));
        }
    }
}
