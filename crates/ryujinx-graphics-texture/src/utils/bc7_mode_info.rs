// SPDX-License-Identifier: MIT
//! BC7 compression mode descriptor.
//!
//! Ported from C# `Ryujinx.Graphics.Texture.Utils.BC7ModeInfo`.

/// Describes the encoding parameters for one of the eight BC7 modes (0..7).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BC7ModeInfo {
    /// Number of subsets (1, 2, or 3).
    pub subset_count: i32,
    /// Number of bits used for the partition index.
    pub partition_bit_count: i32,
    /// P-bit configuration (0, 2, 4, or 6).
    pub p_bits: i32,
    /// Number of bits used for rotation.
    pub rotation_bit_count: i32,
    /// Number of bits used for index mode selection.
    pub index_mode_bit_count: i32,
    /// Number of bits per color index.
    pub color_index_bit_count: i32,
    /// Number of bits per alpha index (0 if alpha shares color index).
    pub alpha_index_bit_count: i32,
    /// Quantized color depth in bits.
    pub color_depth: i32,
    /// Quantized alpha depth in bits (0 if no separate alpha).
    pub alpha_depth: i32,
}

impl BC7ModeInfo {
    /// Creates a new mode info descriptor.
    // Mirrors the C# BC7 mode descriptor constructor field-for-field.
    #[allow(clippy::too_many_arguments)]
    pub const fn new(
        subset_count: i32,
        partition_bit_count: i32,
        p_bits: i32,
        rotation_bit_count: i32,
        index_mode_bit_count: i32,
        color_index_bit_count: i32,
        alpha_index_bit_count: i32,
        color_depth: i32,
        alpha_depth: i32,
    ) -> Self {
        Self {
            subset_count,
            partition_bit_count,
            p_bits,
            rotation_bit_count,
            index_mode_bit_count,
            color_index_bit_count,
            alpha_index_bit_count,
            color_depth,
            alpha_depth,
        }
    }
}
