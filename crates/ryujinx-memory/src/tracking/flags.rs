// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Region configuration flags.

bitflags::bitflags! {
    /// Configuration flags for tracked regions.
    ///
    /// Corresponds to C# `RegionFlags`.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct RegionFlags: u32 {
        /// No flags set.
        const NONE = 0;

        /// The resource may be accessed unaligned, requiring expanded
        /// guest protection into the previous page.
        const UNALIGNED_ACCESS = 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_is_none() {
        assert_eq!(RegionFlags::NONE.bits(), 0);
    }

    #[test]
    fn unaligned_flag() {
        let flags = RegionFlags::UNALIGNED_ACCESS;
        assert!(flags.contains(RegionFlags::UNALIGNED_ACCESS));
        assert_ne!(flags, RegionFlags::NONE);
    }
}
