// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! 64-bit address range for guest physical memory.
//!
//! Corresponds to C# `Ryujinx.Memory.Range.MemoryRange`.

use std::fmt;

use super::AddressRange;

/// Sentinel value marking unmapped regions.
pub const INVALID_ADDRESS: u64 = u64::MAX;

/// A contiguous 64-bit address range.
///
/// Ranges are half-open: `[address, address + size)`.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct MemoryRange {
    address: u64,
    size: u64,
}

impl MemoryRange {
    /// Create a new memory range.
    #[must_use]
    pub const fn new(address: u64, size: u64) -> Self {
        Self { address, size }
    }

    /// Create a range representing an unmapped hole.
    #[must_use]
    pub const fn unmapped(size: u64) -> Self {
        Self {
            address: INVALID_ADDRESS,
            size,
        }
    }

    /// Whether this range represents an unmapped hole.
    #[must_use]
    pub const fn is_unmapped(&self) -> bool {
        self.address == INVALID_ADDRESS
    }
}

impl AddressRange for MemoryRange {
    fn address(&self) -> u64 {
        self.address
    }

    fn size(&self) -> u64 {
        self.size
    }
}

impl fmt::Debug for MemoryRange {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_unmapped() {
            write!(f, "[Unmapped, size=0x{:X}]", self.size)
        } else {
            write!(
                f,
                "[0x{:X}, 0x{:X})",
                self.address,
                self.address + self.size
            )
        }
    }
}

impl fmt::Display for MemoryRange {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self, f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basic_range() {
        let r = MemoryRange::new(0x1000, 0x2000);
        assert_eq!(r.address(), 0x1000);
        assert_eq!(r.size(), 0x2000);
        assert_eq!(r.end_address(), 0x3000);
        assert!(!r.is_unmapped());
    }

    #[test]
    fn unmapped() {
        let r = MemoryRange::unmapped(0x1000);
        assert!(r.is_unmapped());
    }

    #[test]
    fn overlap() {
        let r = MemoryRange::new(0x1000, 0x2000);
        assert!(r.overlaps_with(0x2000, 0x3000));
        assert!(r.overlaps_with(0x0, 0x1001));
        assert!(!r.overlaps_with(0x3000, 0x4000));
        assert!(!r.overlaps_with(0x0, 0x1000));
    }

    #[test]
    fn display_format() {
        let r = MemoryRange::new(0x1000, 0x100);
        let s = format!("{r}");
        assert!(s.contains("0x1000"));
        assert!(s.contains("0x1100"));
    }

    #[test]
    fn display_unmapped() {
        let r = MemoryRange::unmapped(0x100);
        let s = format!("{r}");
        assert!(s.contains("Unmapped"));
    }

    #[test]
    fn equality_and_hash() {
        use std::collections::HashSet;
        let a = MemoryRange::new(0x1000, 0x100);
        let b = MemoryRange::new(0x1000, 0x100);
        let c = MemoryRange::new(0x2000, 0x100);
        assert_eq!(a, b);
        assert_ne!(a, c);
        let mut set = HashSet::new();
        set.insert(a);
        assert!(set.contains(&b));
        assert!(!set.contains(&c));
    }

    #[test]
    fn clone_and_copy() {
        let orig = MemoryRange::new(0x5000, 0x500);
        let cloned = orig;
        assert_eq!(cloned.address(), 0x5000);
        assert_eq!(cloned.size(), 0x500);
    }

    #[test]
    fn zero_size_range() {
        let r = MemoryRange::new(0x1000, 0);
        assert_eq!(r.end_address(), 0x1000);
        assert!(!r.overlaps_with(0x1000, 0x2000));
    }
}
