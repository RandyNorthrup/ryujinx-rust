// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! MME shadow scratch memory -- 256 x u32 temporary storage used by GPU macros.

use core::ops::{Index, IndexMut};

/// Temporary scratch storage used by GPU macros.
///
/// Provides indexed access to 256 `u32` entries, matching the hardware
/// `MmeShadowScratch` register block (1024 bytes).
#[derive(Clone)]
#[repr(C)]
pub struct MmeShadowScratch {
    data: [u32; Self::LEN],
}

impl MmeShadowScratch {
    /// Number of u32 entries.
    const LEN: usize = 256;

    /// Creates a new zeroed scratch buffer.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            data: [0u32; Self::LEN],
        }
    }

    /// Returns a slice over all 256 entries.
    #[must_use]
    pub const fn as_slice(&self) -> &[u32] {
        &self.data
    }

    /// Returns a mutable slice over all 256 entries.
    pub const fn as_mut_slice(&mut self) -> &mut [u32] {
        &mut self.data
    }
}

impl Default for MmeShadowScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl Index<usize> for MmeShadowScratch {
    type Output = u32;

    fn index(&self, index: usize) -> &u32 {
        &self.data[index]
    }
}

impl IndexMut<usize> for MmeShadowScratch {
    fn index_mut(&mut self, index: usize) -> &mut u32 {
        &mut self.data[index]
    }
}

impl core::fmt::Debug for MmeShadowScratch {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("MmeShadowScratch")
            .field("len", &Self::LEN)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zeroed_on_new() {
        let scratch = MmeShadowScratch::new();
        assert!(scratch.as_slice().iter().all(|&v| v == 0));
    }

    #[test]
    fn index_read_write() {
        let mut scratch = MmeShadowScratch::new();
        scratch[0] = 0xDEAD_BEEF;
        scratch[255] = 0xCAFE;
        assert_eq!(scratch[0], 0xDEAD_BEEF);
        assert_eq!(scratch[255], 0xCAFE);
        assert_eq!(scratch[128], 0);
    }

    #[test]
    #[should_panic(expected = "index out of bounds")]
    fn index_out_of_bounds() {
        let scratch = MmeShadowScratch::new();
        let _ = scratch[256];
    }
}
