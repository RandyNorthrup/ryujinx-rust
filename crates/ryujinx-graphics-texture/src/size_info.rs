// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

use crate::region::Region;

/// Precomputed texture size information including per-mip offsets,
/// slice sizes, and layer layout.
#[derive(Debug, Clone)]
pub struct SizeInfo {
    mip_offsets: Vec<u64>,
    levels: i32,
    depth: i32,
    is_3d: bool,
    /// Per-offset table (one entry per layer*level for 2D, or per depth-slice
    /// across all mip levels for 3D).
    pub all_offsets: Vec<i32>,
    /// Per-level slice sizes.
    pub slice_sizes: Vec<i32>,
    /// Per-level total sizes (slice_size * depth_slices_at_that_level).
    pub level_sizes: Vec<i32>,
    /// Size of a single layer in bytes (aligned).
    pub layer_size: i32,
    /// Total texture size in bytes across all layers (saturated to `i32::MAX`
    /// when a virtual/sparse texture exceeds 2 GiB; use [`Self::total_size_u64`]
    /// for exact 64-bit byte sizes).
    pub total_size: i32,
    /// Exact 64-bit size of a single aligned layer in bytes.
    pub layer_size_u64: u64,
    /// Exact 64-bit total texture size in bytes across all layers (supports
    /// multi-GiB sparse virtual textures without `i32` overflow).
    pub total_size_u64: u64,
}

impl SizeInfo {
    /// Create a simple linear texture `SizeInfo` with a single level/layer.
    #[must_use]
    pub fn new_linear(size: i32) -> Self {
        let size_u64 = u64::try_from(size).unwrap_or(0);
        Self {
            mip_offsets: vec![0],
            all_offsets: vec![0],
            slice_sizes: vec![size],
            level_sizes: vec![size],
            depth: 1,
            levels: 1,
            layer_size: size,
            total_size: size,
            layer_size_u64: size_u64,
            total_size_u64: size_u64,
            is_3d: false,
        }
    }

    /// Create a fully specified `SizeInfo` (used by unit tests).
    #[cfg(test)]
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        mip_offsets: Vec<u64>,
        all_offsets: Vec<i32>,
        slice_sizes: Vec<i32>,
        level_sizes: Vec<i32>,
        depth: i32,
        levels: i32,
        layer_size: i32,
        total_size: i32,
        is_3d: bool,
    ) -> Self {
        Self::new_with_u64(
            mip_offsets,
            all_offsets,
            slice_sizes,
            level_sizes,
            depth,
            levels,
            layer_size,
            total_size,
            u64::try_from(layer_size).unwrap_or(0),
            u64::try_from(total_size).unwrap_or(0),
            is_3d,
        )
    }

    /// Create a fully specified `SizeInfo` with explicit 64-bit layer/total sizes.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_with_u64(
        mip_offsets: Vec<u64>,
        all_offsets: Vec<i32>,
        slice_sizes: Vec<i32>,
        level_sizes: Vec<i32>,
        depth: i32,
        levels: i32,
        layer_size: i32,
        total_size: i32,
        layer_size_u64: u64,
        total_size_u64: u64,
        is_3d: bool,
    ) -> Self {
        Self {
            mip_offsets,
            all_offsets,
            slice_sizes,
            level_sizes,
            depth,
            levels,
            layer_size,
            total_size,
            layer_size_u64,
            total_size_u64,
            is_3d,
        }
    }

    /// Number of mip levels.
    #[must_use]
    pub const fn levels(&self) -> i32 {
        self.levels
    }

    /// Exact 64-bit byte offset of `(layer, level)` within a 2D/2D-array texture.
    #[must_use]
    pub fn layer_level_offset_u64(&self, layer: i32, level: i32) -> u64 {
        u64::try_from(layer)
            .unwrap_or(0)
            .saturating_mul(self.layer_size_u64)
            .saturating_add(self.mip_offsets[level as usize])
    }

    /// Get the byte offset of a mip level within a layer (saturated to `i32::MAX`).
    ///
    /// # Panics
    /// Panics if `level` is out of range.
    #[must_use]
    pub fn get_mip_offset(&self, level: i32) -> i32 {
        saturate_to_i32(self.mip_offsets[level as usize])
    }

    /// Find which layer and level an absolute byte offset belongs to.
    ///
    /// Returns `Some((first_layer, first_level))` on exact match,
    /// `None` if the offset is not found.
    #[must_use]
    pub fn find_view(&self, offset: i32) -> Option<(i32, i32)> {
        let index = match self.all_offsets.binary_search(&offset) {
            Ok(i) => i as i32,
            Err(_) => return None,
        };

        if self.is_3d {
            let mut first_layer = index;
            let mut first_level: i32 = 0;
            let mut level_depth = self.depth;

            while first_layer >= level_depth {
                first_layer -= level_depth;
                first_level += 1;
                level_depth = (level_depth >> 1).max(1);
            }

            Some((first_layer, first_level))
        } else {
            let first_layer = index / self.levels;
            let first_level = index - first_layer * self.levels;
            Some((first_layer, first_level))
        }
    }

    /// Iterate over all regions (offset, size) covering the texture data.
    pub fn all_regions(&self) -> Vec<Region> {
        if self.is_3d {
            (0..self.mip_offsets.len())
                .map(|i| {
                    let offset = saturate_to_i32(self.mip_offsets[i]);
                    let max_size = self.total_size - offset;
                    Region::new(offset, max_size.min(self.level_sizes[i]))
                })
                .collect()
        } else {
            (0..self.all_offsets.len())
                .map(|i| {
                    Region::new(
                        self.all_offsets[i],
                        self.slice_sizes[i % self.levels as usize],
                    )
                })
                .collect()
        }
    }
}

/// Converts a size or offset to `i32`, using `i32::MAX` if it is 2 GiB or more.
pub(crate) const fn saturate_to_i32(value: u64) -> i32 {
    if value > i32::MAX as u64 {
        i32::MAX
    } else {
        value as i32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_size_info() {
        let si = SizeInfo::new_linear(4096);
        assert_eq!(si.total_size, 4096);
        assert_eq!(si.layer_size, 4096);
        assert_eq!(si.get_mip_offset(0), 0);
    }

    #[test]
    fn find_view_2d() {
        let si = SizeInfo::new(
            vec![0, 1024],
            vec![0, 1024, 4096, 5120],
            vec![1024, 256],
            vec![1024, 256],
            1,
            2,
            4096,
            8192,
            false,
        );
        // layer 0, level 0
        assert_eq!(si.find_view(0), Some((0, 0)));
        // layer 0, level 1
        assert_eq!(si.find_view(1024), Some((0, 1)));
        // layer 1, level 0
        assert_eq!(si.find_view(4096), Some((1, 0)));
        // not found
        assert_eq!(si.find_view(999), None);
    }

    #[test]
    fn all_regions_linear() {
        let si = SizeInfo::new_linear(512);
        let regions = si.all_regions();
        assert_eq!(regions.len(), 1);
        assert_eq!(regions[0], Region::new(0, 512));
    }
}
