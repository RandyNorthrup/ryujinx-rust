// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

use ryujinx_common::utilities::bit_utils::div_round_up_i32;

use crate::block_linear_constants::{GOB_HEIGHT, GOB_SIZE, GOB_STRIDE};

struct RobAndSliceSizes {
    rob_size: i32,
    slice_size: i32,
}

/// Computes byte offsets within a block-linear (GOB-based) texture layout.
///
/// The Nintendo Switch GPU stores textures in a swizzled block-linear format.
/// This struct encodes the tiling parameters and provides fast offset computation
/// from (x, y, z) pixel coordinates to byte offsets in the swizzled buffer.
#[derive(Clone)]
pub struct BlockLinearLayout {
    tex_bpp: i32,

    bh_mask: i32,
    bd_mask: i32,

    bh_shift: i32,
    bd_shift: i32,
    bpp_shift: i32,

    x_shift: i32,

    rob_size: i32,
    slice_size: i32,
    /// When `true`, uses Turing/Ampere (`Switch 2` / `GA10B`) GOB sector order
    /// (bits 5 and 6 swapped relative to Tegra X1 / Maxwell: `x5 y2 x4 y1 y0`).
    ampere_gob: bool,

    // Mutable state for built-in iteration.
    y_part: i32,
    yz_part: i32,
    z_part: i32,
}

impl BlockLinearLayout {
    /// Create a new layout for the given texture parameters.
    ///
    /// * `width` - texture width in pixels (already aligned to GOB width)
    /// * `height` - texture height in pixels
    /// * `gob_blocks_in_y` - number of GOBs per block in Y (power of 2)
    /// * `gob_blocks_in_z` - number of GOBs per block in Z (power of 2)
    /// * `bpp` - bytes per pixel
    #[must_use]
    pub fn new(
        width: i32,
        height: i32,
        gob_blocks_in_y: i32,
        gob_blocks_in_z: i32,
        bpp: i32,
    ) -> Self {
        Self::new_with_order(width, height, gob_blocks_in_y, gob_blocks_in_z, bpp, false)
    }

    /// Create a new layout with explicit GOB intra-tile order (`ampere_gob = true`
    /// selects the Switch 2 / Ampere sector order with offset bits 5 and 6 swapped).
    #[must_use]
    pub fn new_with_order(
        width: i32,
        height: i32,
        gob_blocks_in_y: i32,
        gob_blocks_in_z: i32,
        bpp: i32,
        ampere_gob: bool,
    ) -> Self {
        let bpp_shift = (bpp as u32).trailing_zeros() as i32;

        let bh_mask = gob_blocks_in_y - 1;
        let bd_mask = gob_blocks_in_z - 1;

        let bh_shift = (gob_blocks_in_y as u32).trailing_zeros() as i32;
        let bd_shift = (gob_blocks_in_z as u32).trailing_zeros() as i32;

        // C# `_xShift = TrailingZeroCount(GobSize * gobBlocksInY * gobBlocksInZ)`.
        // Since all three are powers of two this is `9 + bh_shift + bd_shift`; the
        // `bd_shift` term is required for depth-tiled (3D) textures.
        let x_shift = (GOB_SIZE as u32).trailing_zeros() as i32 + bh_shift + bd_shift;

        let RobAndSliceSizes {
            rob_size,
            slice_size,
        } = get_rob_and_slice_sizes(width, height, gob_blocks_in_y, gob_blocks_in_z, bpp);

        Self {
            tex_bpp: bpp,
            bh_mask,
            bd_mask,
            bh_shift,
            bd_shift,
            bpp_shift,
            x_shift,
            rob_size,
            slice_size,
            ampere_gob,
            y_part: 0,
            yz_part: 0,
            z_part: 0,
        }
    }

    /// Compute the byte offset for pixel (x, y, z).
    #[inline]
    #[must_use]
    pub fn get_offset_xyz(&self, x: i32, y: i32, z: i32) -> i32 {
        self.get_offset_with_line_offset(x << self.bpp_shift, y, z)
    }

    /// Compute the byte offset given a line byte offset `x`, row `y`, slice `z`.
    #[inline]
    #[must_use]
    pub fn get_offset_with_line_offset(&self, x: i32, y: i32, z: i32) -> i32 {
        let yh = y / GOB_HEIGHT;

        let mut offset =
            (z >> self.bd_shift) * self.slice_size + (yh >> self.bh_shift) * self.rob_size;

        offset += (x / GOB_STRIDE) << self.x_shift;
        offset += (yh & self.bh_mask) * GOB_SIZE;
        offset += ((z & self.bd_mask) * GOB_SIZE) << self.bh_shift;

        offset += ((x & 0x3f) >> 5) << 8;
        if self.ampere_gob {
            offset += ((y & 0x07) >> 2) << 7;
            offset += ((x & 0x1f) >> 4) << 6;
            offset += ((y & 0x03) >> 1) << 5;
        } else {
            offset += ((y & 0x07) >> 1) << 6;
            offset += ((x & 0x1f) >> 4) << 5;
        }
        offset += (y & 0x01) << 4;
        offset += x & 0x0f;

        offset
    }

    /// Get the (start_offset, size) range covering a rectangle at slice `z = 0`.
    #[must_use]
    pub fn get_rectangle_range(&self, x: i32, y: i32, width: i32, height: i32) -> (i32, i32) {
        self.get_rectangle_range_xyz(x, y, 0, width, height)
    }

    /// Get the (start_offset, size) range covering a 2D rectangle at slice `z`.
    #[must_use]
    pub fn get_rectangle_range_xyz(
        &self,
        x: i32,
        y: i32,
        z: i32,
        width: i32,
        height: i32,
    ) -> (i32, i32) {
        let start = self.get_offset_xyz(x, y, z);
        let end = self.get_offset_xyz(x + width - 1, y + height - 1, z) + self.tex_bpp;
        (start, end - start)
    }

    /// Check if two layouts have identical tiling parameters.
    #[must_use]
    pub fn layout_matches(&self, other: &Self) -> bool {
        self.rob_size == other.rob_size
            && self.slice_size == other.slice_size
            && self.tex_bpp == other.tex_bpp
            && self.bh_mask == other.bh_mask
            && self.bd_mask == other.bd_mask
            && self.ampere_gob == other.ampere_gob
    }

    /// Set the Y coordinate for iterative offset computation.
    #[inline]
    pub fn set_y(&mut self, y: i32) {
        let yh = y / GOB_HEIGHT;
        let mut offset = (yh >> self.bh_shift) * self.rob_size;

        offset += (yh & self.bh_mask) * GOB_SIZE;
        if self.ampere_gob {
            offset += ((y & 0x07) >> 2) << 7;
            offset += ((y & 0x03) >> 1) << 5;
        } else {
            offset += ((y & 0x07) >> 1) << 6;
        }
        offset += (y & 0x01) << 4;

        self.y_part = offset;
        self.yz_part = offset + self.z_part;
    }

    /// Set the Z coordinate for iterative offset computation.
    #[inline]
    pub fn set_z(&mut self, z: i32) {
        let mut offset = (z >> self.bd_shift) * self.slice_size;
        offset += ((z & self.bd_mask) * GOB_SIZE) << self.bh_shift;

        self.z_part = offset;
        self.yz_part = offset + self.y_part;
    }

    /// Optimized offset for a line byte-offset `x` that is divisible by 16.
    /// Must call `set_y` and optionally `set_z` before using this.
    #[inline]
    #[must_use]
    pub fn get_offset_with_line_offset16(&self, x: i32) -> i32 {
        let mut offset = (x / GOB_STRIDE) << self.x_shift;

        offset += ((x & 0x3f) >> 5) << 8;
        offset += ((x & 0x1f) >> 4) << if self.ampere_gob { 6 } else { 5 };

        offset + self.yz_part
    }

    /// Optimized offset for a line byte-offset `x` that is divisible by 64.
    /// Must call `set_y` and optionally `set_z` before using this.
    #[inline]
    #[must_use]
    pub fn get_offset_with_line_offset64(&self, x: i32) -> i32 {
        let offset = (x / GOB_STRIDE) << self.x_shift;
        offset + self.yz_part
    }

    /// Optimized pixel-offset for iterative X scanning.
    /// Must call `set_y` / `set_z` first.
    #[inline]
    #[must_use]
    pub fn get_offset(&self, x: i32) -> i32 {
        let x = x << self.bpp_shift;
        let mut offset = (x / GOB_STRIDE) << self.x_shift;

        offset += ((x & 0x3f) >> 5) << 8;
        offset += ((x & 0x1f) >> 4) << if self.ampere_gob { 6 } else { 5 };
        offset += x & 0x0f;

        offset + self.yz_part
    }
}

fn get_rob_and_slice_sizes(
    width: i32,
    height: i32,
    gob_blocks_in_y: i32,
    gob_blocks_in_z: i32,
    bpp: i32,
) -> RobAndSliceSizes {
    let width_in_gobs = div_round_up_i32(width * bpp, GOB_STRIDE);
    let rob_size = width_in_gobs * gob_blocks_in_y * gob_blocks_in_z * GOB_SIZE;
    let slice_size = div_round_up_i32(height, gob_blocks_in_y * GOB_HEIGHT) * rob_size;
    RobAndSliceSizes {
        rob_size,
        slice_size,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basic_offset_at_origin() {
        let layout = BlockLinearLayout::new(64, 64, 1, 1, 4);
        assert_eq!(layout.get_offset_xyz(0, 0, 0), 0);
    }

    #[test]
    fn offset_increases_with_x() {
        let layout = BlockLinearLayout::new(64, 64, 1, 1, 4);
        let o0 = layout.get_offset_xyz(0, 0, 0);
        let o1 = layout.get_offset_xyz(1, 0, 0);
        assert!(o1 > o0, "offset should increase with x: {o0} vs {o1}");
    }

    #[test]
    fn iterative_matches_direct() {
        let mut layout = BlockLinearLayout::new(128, 128, 2, 1, 4);
        for y in 0..16 {
            layout.set_y(y);
            layout.set_z(0);
            for x in 0..16 {
                let direct = layout.get_offset_xyz(x, y, 0);
                let iterative = layout.get_offset(x);
                assert_eq!(
                    direct, iterative,
                    "mismatch at ({x},{y}): direct={direct} iter={iterative}"
                );
            }
        }
    }

    #[test]
    fn rectangle_range_covers_area() {
        let layout = BlockLinearLayout::new(64, 64, 1, 1, 4);
        let (offset, size) = layout.get_rectangle_range(0, 0, 16, 8);
        assert_eq!(offset, 0);
        assert!(size > 0);
    }

    #[test]
    fn layout_matches_same_params() {
        let a = BlockLinearLayout::new(128, 64, 2, 1, 4);
        let b = BlockLinearLayout::new(128, 64, 2, 1, 4);
        assert!(a.layout_matches(&b));
    }

    #[test]
    fn layout_differs_different_bpp() {
        let a = BlockLinearLayout::new(128, 64, 2, 1, 4);
        let b = BlockLinearLayout::new(128, 64, 2, 1, 2);
        assert!(!a.layout_matches(&b));
    }

    #[test]
    fn x_column_stride_includes_z_block_tiling() {
        // For a depth-tiled (3D) layout, advancing one GOB column in X must skip a
        // whole block (GOB_SIZE * gobBlocksInY * gobBlocksInZ), matching C# `_xShift`.
        // gob_blocks_in_z = 1 zeroes the bd_shift term, so only z-tiling exercises it.
        let layout = BlockLinearLayout::new(256, 64, 2, 2, 4);
        let base = layout.get_offset_with_line_offset(0, 0, 0);
        let next_col = layout.get_offset_with_line_offset(GOB_STRIDE, 0, 0);
        assert_eq!(next_col - base, GOB_SIZE * 2 * 2);
    }

    #[test]
    fn offset_with_line_offset_variants() {
        let mut layout = BlockLinearLayout::new(256, 64, 1, 1, 4);
        layout.set_y(4);
        layout.set_z(0);

        // Offset at x=64 (divisible by 64) should match both paths
        let off64 = layout.get_offset_with_line_offset64(64);
        let off16 = layout.get_offset_with_line_offset16(64);
        assert_eq!(off64, off16);
    }

    #[test]
    fn ampere_gob_swaps_bits_5_and_6() {
        let mut x1 = BlockLinearLayout::new_with_order(64, 16, 1, 1, 4, false);
        let mut amp = BlockLinearLayout::new_with_order(64, 16, 1, 1, 4, true);
        // Linear byte x=16, y=0 -> X1=0x20, Ampere=0x40.
        assert_eq!(x1.get_offset_with_line_offset(16, 0, 0), 0x20);
        assert_eq!(amp.get_offset_with_line_offset(16, 0, 0), 0x40);
        // Linear byte x=0, y=2 -> X1=0x40, Ampere=0x20.
        assert_eq!(x1.get_offset_with_line_offset(0, 2, 0), 0x40);
        assert_eq!(amp.get_offset_with_line_offset(0, 2, 0), 0x20);
        // Iterative access matches direct for every (x, y) inside a 64B x 8 GOB.
        for y in 0..8 {
            x1.set_y(y);
            amp.set_y(y);
            for x in 0..16 {
                assert_eq!(amp.get_offset_xyz(x, y, 0), amp.get_offset(x));
                let xo = x1.get_offset_xyz(x, y, 0);
                let ao = amp.get_offset_xyz(x, y, 0);
                let swapped = (xo & !0x60) | (((xo >> 5) & 1) << 6) | (((xo >> 6) & 1) << 5);
                assert_eq!(ao, swapped);
            }
        }
    }
}
