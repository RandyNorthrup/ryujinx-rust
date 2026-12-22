// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

use ryujinx_common::utilities::bit_utils::align_up_i32;

use crate::block_linear_constants::GOB_STRIDE;
use crate::block_linear_layout::BlockLinearLayout;

/// Computes byte offsets for both linear and block-linear texture layouts.
///
/// Acts as a facade: for linear textures it uses simple stride arithmetic,
/// for block-linear textures it delegates to [`BlockLinearLayout`].
#[derive(Clone)]
pub struct OffsetCalculator {
    width: i32,
    height: i32,
    stride: i32,
    is_linear: bool,
    bytes_per_pixel: i32,

    layout_converter: Option<BlockLinearLayout>,

    // Mutable state for built-in Y iteration (linear path).
    y_part: i32,
}

impl OffsetCalculator {
    /// Create an offset calculator using the default Tegra X1 (Maxwell) GOB order.
    #[must_use]
    pub fn new(
        width: i32,
        height: i32,
        stride: i32,
        is_linear: bool,
        gob_blocks_in_y: i32,
        gob_blocks_in_z: i32,
        bytes_per_pixel: i32,
    ) -> Self {
        Self::new_with_order(
            width,
            height,
            stride,
            is_linear,
            gob_blocks_in_y,
            gob_blocks_in_z,
            bytes_per_pixel,
            false,
        )
    }

    /// Create an offset calculator with explicit GOB sector order (`ampere_gob = true`
    /// for Switch 2 / Ampere `GA10B` layouts).
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn new_with_order(
        width: i32,
        height: i32,
        stride: i32,
        is_linear: bool,
        gob_blocks_in_y: i32,
        gob_blocks_in_z: i32,
        bytes_per_pixel: i32,
        ampere_gob: bool,
    ) -> Self {
        let w_alignment = GOB_STRIDE / bytes_per_pixel;
        let w_aligned = align_up_i32(width, w_alignment);

        let layout_converter = if is_linear {
            None
        } else {
            Some(BlockLinearLayout::new_with_order(
                w_aligned,
                height,
                gob_blocks_in_y,
                gob_blocks_in_z,
                bytes_per_pixel,
                ampere_gob,
            ))
        };

        Self {
            width,
            height,
            stride,
            is_linear,
            bytes_per_pixel,
            layout_converter,
            y_part: 0,
        }
    }

    /// Convenience constructor with `gob_blocks_in_z = 1`.
    #[must_use]
    pub fn new_2d(
        width: i32,
        height: i32,
        stride: i32,
        is_linear: bool,
        gob_blocks_in_y: i32,
        bytes_per_pixel: i32,
    ) -> Self {
        Self::new(
            width,
            height,
            stride,
            is_linear,
            gob_blocks_in_y,
            1,
            bytes_per_pixel,
        )
    }

    /// Set the Y coordinate for iterative scanning.
    pub fn set_y(&mut self, y: i32) {
        if self.is_linear {
            self.y_part = y * self.stride;
        } else {
            self.layout_converter.as_mut().unwrap().set_y(y);
        }
    }

    /// Set the Z slice coordinate for iterative scanning of 3D / array block-linear textures.
    pub fn set_z(&mut self, z: i32) {
        if !self.is_linear {
            self.layout_converter.as_mut().unwrap().set_z(z);
        }
    }

    /// Get byte offset for pixel (x, y).
    #[inline]
    #[must_use]
    pub fn get_offset_xy(&self, x: i32, y: i32) -> i32 {
        if self.is_linear {
            x * self.bytes_per_pixel + y * self.stride
        } else {
            self.layout_converter
                .as_ref()
                .unwrap()
                .get_offset_xyz(x, y, 0)
        }
    }

    /// Get byte offset for pixel at x (after calling `set_y`).
    #[inline]
    #[must_use]
    pub fn get_offset(&self, x: i32) -> i32 {
        if self.is_linear {
            x * self.bytes_per_pixel + self.y_part
        } else {
            self.layout_converter.as_ref().unwrap().get_offset(x)
        }
    }

    /// Get byte offset with a 64-byte-aligned line offset (after calling `set_y`).
    #[inline]
    #[must_use]
    pub fn get_offset_with_line_offset64(&self, x: i32) -> i32 {
        if self.is_linear {
            x + self.y_part
        } else {
            self.layout_converter
                .as_ref()
                .unwrap()
                .get_offset_with_line_offset64(x)
        }
    }

    /// Get the (start_offset, size) range covering a rectangle at slice `z = 0`.
    #[must_use]
    pub fn get_rectangle_range(&self, x: i32, y: i32, width: i32, height: i32) -> (i32, i32) {
        self.get_rectangle_range_z(x, y, 0, width, height)
    }

    /// Get the (start_offset, size) range covering a rectangle at slice `z`.
    #[must_use]
    pub fn get_rectangle_range_z(
        &self,
        x: i32,
        y: i32,
        z: i32,
        width: i32,
        height: i32,
    ) -> (i32, i32) {
        if !self.is_linear {
            return self
                .layout_converter
                .as_ref()
                .unwrap()
                .get_rectangle_range_xyz(x, y, z, width, height);
        }

        let start = y * self.stride.abs() + x * self.bytes_per_pixel;
        let end = (y + height - 1) * self.stride.abs() + (x + width) * self.bytes_per_pixel;
        (y * self.stride + x * self.bytes_per_pixel, end - start)
    }

    /// Check if two calculators produce identical offsets.
    #[must_use]
    pub fn layout_matches(&self, other: &Self) -> bool {
        if self.is_linear {
            return other.is_linear
                && self.width == other.width
                && self.height == other.height
                && self.stride == other.stride
                && self.bytes_per_pixel == other.bytes_per_pixel;
        }

        if other.is_linear {
            return false;
        }

        self.layout_converter
            .as_ref()
            .unwrap()
            .layout_matches(other.layout_converter.as_ref().unwrap())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_offset() {
        let calc = OffsetCalculator::new_2d(64, 64, 256, true, 1, 4);
        assert_eq!(calc.get_offset_xy(0, 0), 0);
        assert_eq!(calc.get_offset_xy(1, 0), 4);
        assert_eq!(calc.get_offset_xy(0, 1), 256);
    }

    #[test]
    fn linear_iterative() {
        let mut calc = OffsetCalculator::new_2d(64, 64, 256, true, 1, 4);
        calc.set_y(2);
        assert_eq!(calc.get_offset(0), 512);
        assert_eq!(calc.get_offset(1), 516);
    }

    #[test]
    fn block_linear_offset() {
        let calc = OffsetCalculator::new_2d(64, 64, 0, false, 1, 4);
        assert_eq!(calc.get_offset_xy(0, 0), 0);
        assert!(calc.get_offset_xy(1, 0) > 0);
    }

    #[test]
    fn layout_matches_same() {
        let a = OffsetCalculator::new_2d(64, 64, 256, true, 1, 4);
        let b = OffsetCalculator::new_2d(64, 64, 256, true, 1, 4);
        assert!(a.layout_matches(&b));
    }

    #[test]
    fn layout_mismatch_linear_vs_block() {
        let a = OffsetCalculator::new_2d(64, 64, 256, true, 1, 4);
        let b = OffsetCalculator::new_2d(64, 64, 0, false, 1, 4);
        assert!(!a.layout_matches(&b));
    }
}
