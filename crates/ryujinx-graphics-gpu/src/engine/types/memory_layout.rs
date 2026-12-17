// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

/// Memory layout parameters for block linear textures.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
#[repr(transparent)]
pub struct MemoryLayout {
    /// Packed layout bits.
    pub packed: u32,
}

impl MemoryLayout {
    /// Unpacks the GOB blocks in X dimension (1 << field).
    #[must_use]
    pub const fn unpack_gob_blocks_in_x(self) -> u32 {
        1 << (self.packed & 0xf)
    }

    /// Unpacks the GOB blocks in Y dimension (1 << field).
    #[must_use]
    pub const fn unpack_gob_blocks_in_y(self) -> u32 {
        1 << ((self.packed >> 4) & 0xf)
    }

    /// Unpacks the GOB blocks in Z dimension (1 << field).
    #[must_use]
    pub const fn unpack_gob_blocks_in_z(self) -> u32 {
        1 << ((self.packed >> 8) & 0xf)
    }

    /// Returns `true` if the layout is linear.
    #[must_use]
    pub const fn unpack_is_linear(self) -> bool {
        (self.packed & 0x1000) != 0
    }

    /// Returns `true` if the target is 3D.
    #[must_use]
    pub const fn unpack_is_target_3d(self) -> bool {
        (self.packed & 0x1_0000) != 0
    }
}
