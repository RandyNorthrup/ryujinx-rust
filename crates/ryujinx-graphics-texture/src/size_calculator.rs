// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

use ryujinx_common::utilities::bit_utils::{align_up_i32, div_round_up_i32};

use crate::block_linear_constants::{GOB_HEIGHT, GOB_SIZE, GOB_STRIDE};
use crate::size::Size;
use crate::size_info::SizeInfo;

const STRIDE_ALIGNMENT: i32 = 32;

fn calculate_3d_offset_count(levels: i32, mut depth: i32) -> i32 {
    let mut offset_count = depth;
    let mut remaining = levels;
    while {
        remaining -= 1;
        remaining
    } > 0
    {
        depth = depth.wrapping_shr(1).max(1);
        offset_count += depth;
    }
    offset_count
}

/// Compute block-linear texture size information.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn get_block_linear_texture_size(
    width: i32,
    height: i32,
    depth: i32,
    levels: i32,
    layers: i32,
    block_width: i32,
    block_height: i32,
    bytes_per_pixel: i32,
    gob_blocks_in_y: i32,
    gob_blocks_in_z: i32,
    gob_blocks_in_tile_x: i32,
    gpu_layer_size: i32,
) -> SizeInfo {
    let is_3d = depth > 1 || gob_blocks_in_z > 1;

    let mut layer_size: i32 = 0;
    let mut layer_size_aligned: i32 = 0;

    let offset_count = if is_3d {
        calculate_3d_offset_count(levels, depth) as usize
    } else {
        (levels * layers * depth) as usize
    };

    let mut all_offsets = vec![0i32; offset_count];
    let mut mip_offsets = vec![0i32; levels as usize];
    let mut slice_sizes = vec![0i32; levels as usize];
    let mut level_sizes = vec![0i32; levels as usize];

    let mut mip_gob_blocks_in_y = gob_blocks_in_y;
    let mut mip_gob_blocks_in_z = gob_blocks_in_z;

    let gob_width = (GOB_STRIDE / bytes_per_pixel) * gob_blocks_in_tile_x;
    let gob_height = gob_blocks_in_y * GOB_HEIGHT;

    let mut depth_level_offset: usize = 0;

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

        let width_in_gobs = div_round_up_i32(w * bytes_per_pixel, GOB_STRIDE);

        let alignment = if d < gob_blocks_in_z || w <= gob_width || h <= gob_height {
            1
        } else {
            gob_blocks_in_tile_x
        };

        let width_in_gobs = align_up_i32(width_in_gobs, alignment);

        let total_blocks_of_gobs_in_z = div_round_up_i32(d, mip_gob_blocks_in_z);
        let total_blocks_of_gobs_in_y =
            div_round_up_i32(div_round_up_i32(h, GOB_HEIGHT), mip_gob_blocks_in_y);

        let rob_size = width_in_gobs * mip_gob_blocks_in_y * mip_gob_blocks_in_z * GOB_SIZE;

        let lu = level as usize;
        mip_offsets[lu] = layer_size;
        slice_sizes[lu] = total_blocks_of_gobs_in_y * rob_size;
        level_sizes[lu] = total_blocks_of_gobs_in_z * slice_sizes[lu];

        layer_size_aligned += level_sizes[lu];

        if is_3d {
            let gob_size = mip_gob_blocks_in_y * GOB_SIZE;
            let slice_size = total_blocks_of_gobs_in_y * width_in_gobs * gob_size;
            let base_offset = layer_size;
            let mask = gob_blocks_in_z - 1;

            for z in 0..d {
                let z_low = z & mask;
                let z_high = z & !mask;
                all_offsets[(z as usize) + depth_level_offset] =
                    base_offset + z_low * gob_size + z_high * slice_size;
            }

            let gob_remainder_z = d % mip_gob_blocks_in_z;
            if gob_remainder_z != 0 && level == levels - 1 {
                level_sizes[lu] -= gob_size * (mip_gob_blocks_in_z - gob_remainder_z);
                if slice_sizes[lu] > level_sizes[lu] {
                    slice_sizes[lu] = level_sizes[lu];
                }
            }
        }

        layer_size += level_sizes[lu];
        depth_level_offset += d as usize;
    }

    let total_size_u64: u64;
    let layer_size_u64: u64;

    if layers > 1 {
        layer_size_aligned = align_layer_size(
            layer_size_aligned,
            height,
            depth,
            block_height,
            gob_blocks_in_y,
            gob_blocks_in_z,
            gob_blocks_in_tile_x,
        );

        let aligned_u64 = u64::try_from(layer_size_aligned).unwrap_or(0);
        let gpu_layer_u64 = u64::try_from(gpu_layer_size).unwrap_or(0);
        let layers_u64 = u64::try_from(layers).unwrap_or(0);

        if layer_size_aligned < gpu_layer_size {
            total_size_u64 = (layers_u64.saturating_sub(1))
                .saturating_mul(gpu_layer_u64)
                .saturating_add(aligned_u64);
            layer_size_aligned = gpu_layer_size;
            layer_size_u64 = gpu_layer_u64;
        } else {
            total_size_u64 = aligned_u64.saturating_mul(layers_u64);
            layer_size_u64 = aligned_u64;
        }
    } else {
        layer_size_u64 = u64::try_from(layer_size).unwrap_or(0);
        total_size_u64 = layer_size_u64;
    }

    let total_size = total_size_u64.min(i32::MAX as u64) as i32;

    if !is_3d {
        for layer in 0..layers {
            let base_index = (layer * levels) as usize;
            let base_offset_u64 = (layer as u64).saturating_mul(layer_size_u64);

            for level in 0..levels as usize {
                let off_u64 =
                    base_offset_u64.saturating_add(u64::try_from(mip_offsets[level]).unwrap_or(0));
                all_offsets[base_index + level] = off_u64.min(i32::MAX as u64) as i32;
            }
        }
    }

    SizeInfo::new_with_u64(
        mip_offsets,
        all_offsets,
        slice_sizes,
        level_sizes,
        depth,
        levels,
        layer_size_aligned,
        total_size,
        layer_size_u64,
        total_size_u64,
        is_3d,
    )
}

/// Compute linear texture size information.
#[must_use]
pub fn get_linear_texture_size(stride: i32, height: i32, block_height: i32) -> SizeInfo {
    let total_size = stride * div_round_up_i32(height, block_height);
    SizeInfo::new_linear(total_size)
}

fn align_layer_size(
    mut size: i32,
    height: i32,
    depth: i32,
    block_height: i32,
    mut gob_blocks_in_y: i32,
    mut gob_blocks_in_z: i32,
    gob_blocks_in_tile_x: i32,
) -> i32 {
    if gob_blocks_in_tile_x < 2 {
        let height = div_round_up_i32(height, block_height);

        while height <= (gob_blocks_in_y >> 1) * GOB_HEIGHT && gob_blocks_in_y != 1 {
            gob_blocks_in_y >>= 1;
        }

        while depth <= (gob_blocks_in_z >> 1) && gob_blocks_in_z != 1 {
            gob_blocks_in_z >>= 1;
        }

        let block_of_gobs_size = gob_blocks_in_y * gob_blocks_in_z * GOB_SIZE;
        let size_in_block_of_gobs = size / block_of_gobs_size;

        if size != size_in_block_of_gobs * block_of_gobs_size {
            size = (size_in_block_of_gobs + 1) * block_of_gobs_size;
        }
    } else {
        let alignment = gob_blocks_in_tile_x * GOB_SIZE * gob_blocks_in_y * gob_blocks_in_z;
        size = align_up_i32(size, alignment);
    }

    size
}

/// Get the aligned dimensions of a block-linear texture.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn get_block_linear_aligned_size(
    width: i32,
    height: i32,
    depth: i32,
    block_width: i32,
    block_height: i32,
    bytes_per_pixel: i32,
    gob_blocks_in_y: i32,
    gob_blocks_in_z: i32,
    gob_blocks_in_tile_x: i32,
) -> Size {
    let mut width = div_round_up_i32(width, block_width);
    let mut height = div_round_up_i32(height, block_height);
    let mut depth = depth;

    let gob_width = (GOB_STRIDE / bytes_per_pixel) * gob_blocks_in_tile_x;
    let gob_height = gob_blocks_in_y * GOB_HEIGHT;

    let alignment = if depth < gob_blocks_in_z || width <= gob_width || height <= gob_height {
        GOB_STRIDE / bytes_per_pixel
    } else {
        gob_width
    };

    let (gob_blocks_in_y, gob_blocks_in_z) =
        get_mip_gob_block_sizes(height, depth, 1, gob_blocks_in_y, gob_blocks_in_z, i32::MAX);

    let block_of_gobs_height = gob_blocks_in_y * GOB_HEIGHT;
    let block_of_gobs_depth = gob_blocks_in_z;

    width = align_up_i32(width, alignment);
    height = align_up_i32(height, block_of_gobs_height);
    depth = align_up_i32(depth, block_of_gobs_depth);

    Size::new(width, height, depth)
}

/// Get the aligned dimensions of a linear texture.
#[must_use]
pub fn get_linear_aligned_size(
    width: i32,
    height: i32,
    block_width: i32,
    block_height: i32,
    bytes_per_pixel: i32,
) -> Size {
    let mut width = div_round_up_i32(width, block_width);
    let height = div_round_up_i32(height, block_height);

    let width_alignment = STRIDE_ALIGNMENT / bytes_per_pixel;
    width = align_up_i32(width, width_alignment);

    Size::new(width, height, 1)
}

/// Get the effective GOB block counts at a given mip level.
#[must_use]
pub fn get_mip_gob_block_sizes(
    height: i32,
    depth: i32,
    block_height: i32,
    mut gob_blocks_in_y: i32,
    mut gob_blocks_in_z: i32,
    mut level: i32,
) -> (i32, i32) {
    let height = div_round_up_i32(height, block_height);

    while height <= (gob_blocks_in_y >> 1) * GOB_HEIGHT && gob_blocks_in_y != 1 {
        gob_blocks_in_y >>= 1;
    }

    while {
        let cont = level > 0;
        level -= 1;
        cont
    } && depth <= (gob_blocks_in_z >> 1)
        && gob_blocks_in_z != 1
    {
        gob_blocks_in_z >>= 1;
    }

    (gob_blocks_in_y, gob_blocks_in_z)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_texture_size() {
        let si = get_linear_texture_size(256, 128, 1);
        assert_eq!(si.total_size, 256 * 128);
    }

    #[test]
    fn linear_texture_size_block_compressed() {
        // 4x4 block compressed, stride covers width in blocks
        let si = get_linear_texture_size(64, 64, 4);
        assert_eq!(si.total_size, 64 * 16); // 64 * (64/4)
    }

    #[test]
    fn block_linear_single_level() {
        let si = get_block_linear_texture_size(64, 64, 1, 1, 1, 1, 1, 4, 1, 1, 1, 0);
        assert!(si.total_size > 0);
        assert_eq!(si.get_mip_offset(0), 0);
    }

    #[test]
    fn block_linear_aligned_size_basic() {
        let s = get_block_linear_aligned_size(64, 64, 1, 1, 1, 4, 1, 1, 1);
        assert!(s.width >= 64);
        assert!(s.height >= 64);
        assert_eq!(s.depth, 1);
    }

    #[test]
    fn linear_aligned_size_basic() {
        let s = get_linear_aligned_size(100, 100, 1, 1, 4);
        // Width should be aligned to 32/4 = 8
        assert_eq!(s.width % 8, 0);
        assert!(s.width >= 100);
        assert_eq!(s.height, 100);
    }

    #[test]
    fn mip_gob_block_sizes_halving() {
        // With height=8 and gobBlocksInY=4, height <= (4>>1)*8 = 16, so halve to 2
        // then height=8 <= (2>>1)*8 = 8, halve to 1
        let (y, z) = get_mip_gob_block_sizes(8, 1, 1, 4, 1, i32::MAX);
        assert_eq!(y, 1);
        assert_eq!(z, 1);
    }

    #[test]
    fn block_linear_sparse_mega_texture_u64_no_overflow() {
        // 8192x8192x68 ASTC 8x8 (16 B/blk), 12 mips, gob_y=8, gob_tile_x=16 -> 1.42 GiB
        let astc = get_block_linear_texture_size(8192, 8192, 1, 12, 68, 8, 8, 16, 8, 1, 16, 0);
        assert_eq!(astc.layer_size_u64, 0x156_0000);
        assert_eq!(astc.total_size_u64, 68 * 0x156_0000);
        assert_eq!(astc.total_size_u64, 0x5AD8_0000);
        assert_eq!(astc.layer_level_offset_u64(67, 0), 67 * 0x156_0000);

        // 8192x8192x68 BC6H (4x4, 16 B/blk), 12 mips, gob_y=8, gob_tile_x=16 -> 5.67 GiB (> i32::MAX!)
        let bc6h = get_block_linear_texture_size(8192, 8192, 1, 12, 68, 4, 4, 16, 8, 1, 16, 0);
        assert_eq!(bc6h.layer_size_u64, 0x556_0000);
        assert_eq!(bc6h.total_size_u64, 68 * 0x556_0000);
        assert_eq!(bc6h.total_size_u64, 0x1_6AD8_0000);
        assert_eq!(bc6h.total_size, i32::MAX);
        assert_eq!(bc6h.layer_level_offset_u64(67, 0), 67 * 0x556_0000);
    }
}
