// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

use ryujinx_common::utilities::bit_utils::{align_up_i32, align_up_u64, div_round_up_i32};

use crate::block_linear_constants::{GOB_HEIGHT, GOB_SIZE, GOB_STRIDE};
use crate::size::Size;
use crate::size_info::{SizeInfo, saturate_to_i32};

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
///
/// Sizes are computed with 64 bits, as those of sparse textures and of invalid
/// descriptors can exceed 2 GiB.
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

    let mut layer_size: u64 = 0;
    let mut layer_size_aligned: u64 = 0;

    let offset_count = if is_3d {
        calculate_3d_offset_count(levels, depth) as usize
    } else {
        (levels * layers * depth) as usize
    };

    let mut all_offsets = vec![0i32; offset_count];
    let mut mip_offsets = vec![0u64; levels as usize];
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

        let row_size = w as u64 * bytes_per_pixel as u64;
        let width_in_gobs = row_size.div_ceil(GOB_STRIDE as u64);

        let alignment = if d < gob_blocks_in_z || w <= gob_width || h <= gob_height {
            1
        } else {
            gob_blocks_in_tile_x
        };

        let width_in_gobs = align_up_u64(width_in_gobs, alignment as u64);

        let total_blocks_of_gobs_in_z = div_round_up_i32(d, mip_gob_blocks_in_z);
        let total_blocks_of_gobs_in_y =
            div_round_up_i32(div_round_up_i32(h, GOB_HEIGHT), mip_gob_blocks_in_y);

        let gob_size = (mip_gob_blocks_in_y * GOB_SIZE) as u64;
        let slice_size = width_in_gobs
            .saturating_mul(gob_size)
            .saturating_mul(total_blocks_of_gobs_in_y as u64);

        let lu = level as usize;
        mip_offsets[lu] = layer_size;
        let mut slices_size = slice_size.saturating_mul(mip_gob_blocks_in_z as u64);
        let mut level_size = slices_size.saturating_mul(total_blocks_of_gobs_in_z as u64);

        layer_size_aligned = layer_size_aligned.saturating_add(level_size);

        if is_3d {
            let base_offset = layer_size;
            let mask = gob_blocks_in_z - 1;

            for z in 0..d {
                let z_low = (z & mask) as u64;
                let z_high = (z & !mask) as u64;
                let offset = base_offset
                    .saturating_add(z_low * gob_size)
                    .saturating_add(z_high.saturating_mul(slice_size));
                all_offsets[(z as usize) + depth_level_offset] = saturate_to_i32(offset);
            }

            let gob_remainder_z = d % mip_gob_blocks_in_z;
            if gob_remainder_z != 0 && level == levels - 1 {
                level_size -= gob_size * (mip_gob_blocks_in_z - gob_remainder_z) as u64;
                slices_size = slices_size.min(level_size);
            }
        }

        slice_sizes[lu] = saturate_to_i32(slices_size);
        level_sizes[lu] = saturate_to_i32(level_size);
        layer_size = layer_size.saturating_add(level_size);
        depth_level_offset += d as usize;
    }

    let total_size: u64;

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

        let gpu_layer_size = u64::try_from(gpu_layer_size).unwrap_or(0);

        if layer_size_aligned < gpu_layer_size {
            total_size = (layers as u64 - 1)
                .saturating_mul(gpu_layer_size)
                .saturating_add(layer_size_aligned);
            layer_size_aligned = gpu_layer_size;
        } else {
            total_size = layer_size_aligned.saturating_mul(layers as u64);
        }
        layer_size = layer_size_aligned;
    } else {
        total_size = layer_size;
    }

    if !is_3d {
        for layer in 0..layers {
            let base_index = (layer * levels) as usize;
            let base_offset = (layer as u64).saturating_mul(layer_size);

            for (level, &mip_offset) in mip_offsets.iter().enumerate() {
                all_offsets[base_index + level] =
                    saturate_to_i32(base_offset.saturating_add(mip_offset));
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
        saturate_to_i32(layer_size_aligned),
        saturate_to_i32(total_size),
        layer_size,
        total_size,
        is_3d,
    )
}

/// Compute linear texture size information.
#[must_use]
pub fn get_linear_texture_size(stride: i32, height: i32, block_height: i32) -> SizeInfo {
    let rows = u64::try_from(div_round_up_i32(height, block_height)).unwrap_or(0);
    let total_size = u64::try_from(stride).unwrap_or(0).saturating_mul(rows);
    let mut size_info = SizeInfo::new_linear(saturate_to_i32(total_size));
    size_info.layer_size_u64 = total_size;
    size_info.total_size_u64 = total_size;
    size_info
}

fn align_layer_size(
    size: u64,
    height: i32,
    depth: i32,
    block_height: i32,
    mut gob_blocks_in_y: i32,
    mut gob_blocks_in_z: i32,
    gob_blocks_in_tile_x: i32,
) -> u64 {
    if gob_blocks_in_tile_x < 2 {
        let height = div_round_up_i32(height, block_height);

        while height <= (gob_blocks_in_y >> 1) * GOB_HEIGHT && gob_blocks_in_y != 1 {
            gob_blocks_in_y >>= 1;
        }

        while depth <= (gob_blocks_in_z >> 1) && gob_blocks_in_z != 1 {
            gob_blocks_in_z >>= 1;
        }
    }

    let block_of_gobs_size = gob_blocks_in_y * gob_blocks_in_z * GOB_SIZE;
    let alignment = (gob_blocks_in_tile_x.max(1) * block_of_gobs_size) as u64;
    size.div_ceil(alignment).saturating_mul(alignment)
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

    #[test]
    fn textures_of_4_gib_or_more_do_not_overflow() {
        // Exactly 4 GiB, which is 0 when truncated to 32 bits.
        let size = 16384;
        let info = get_block_linear_texture_size(size, size, 1, 1, 1, 1, 1, 16, 16, 1, 1, 0);
        assert_eq!(info.total_size_u64, 1 << 32);
        assert_eq!(info.layer_size_u64, 1 << 32);
        assert_eq!((info.total_size, info.layer_size), (i32::MAX, i32::MAX));
        assert_eq!(info.slice_sizes, [i32::MAX]);
        assert_eq!(info.level_sizes, [i32::MAX]);
        assert_eq!(info.find_view(0), Some((0, 0)));

        // Levels and layers after the first one start beyond 4 GiB.
        let info = get_block_linear_texture_size(size, size, 1, 3, 2, 1, 1, 16, 16, 1, 1, 0);
        let offset = (1 << 32) + (1 << 30);
        assert_eq!(info.layer_level_offset_u64(0, 2), offset);
        assert_eq!(
            info.layer_level_offset_u64(1, 1),
            offset + (1 << 28) + (1 << 32)
        );
        assert_eq!(info.get_mip_offset(2), i32::MAX);
        assert_eq!(info.level_sizes, [i32::MAX, 1 << 30, 1 << 28]);
        assert_eq!(info.all_offsets[1..], [i32::MAX; 5]);

        // The largest 3D texture that a descriptor can have, which has over 1 PiB.
        let (width, height, depth) = (1 << 16, 1 << 16, 1 << 14);
        let info =
            get_block_linear_texture_size(width, height, depth, 15, 1, 1, 1, 16, 32, 32, 1, 0);
        assert!(info.total_size_u64 > 1 << 50);
        assert_eq!(info.total_size, i32::MAX);
        assert_eq!(info.all_offsets.len(), (1 << 15) - 1);
        for region in info.all_regions() {
            assert!(region.offset >= 0 && region.size >= 0);
        }

        let info = get_linear_texture_size(size * 16, size, 1);
        assert_eq!(info.total_size_u64, 1 << 32);
        assert_eq!(info.layer_size_u64, 1 << 32);
        assert_eq!(info.total_size, i32::MAX);
    }
}
