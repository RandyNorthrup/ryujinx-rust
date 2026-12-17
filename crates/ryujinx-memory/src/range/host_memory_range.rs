// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Host-native address range.
//!
//! Corresponds to C# `Ryujinx.Memory.Range.HostMemoryRange`.

use std::fmt;

/// A contiguous host-native address range.
///
/// Uses `usize` for the address to match host pointer width.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct HostMemoryRange {
    /// Start address (host pointer).
    pub address: usize,
    /// Size in bytes.
    pub size: u64,
}

impl HostMemoryRange {
    /// Create a new host memory range.
    #[must_use]
    pub const fn new(address: usize, size: u64) -> Self {
        Self { address, size }
    }

    /// Exclusive end address.
    #[must_use]
    pub const fn end_address(&self) -> usize {
        #[allow(clippy::cast_possible_truncation)]
        {
            self.address + self.size as usize
        }
    }

    /// Check if this range overlaps with another.
    #[must_use]
    pub const fn overlaps_with(&self, other: &Self) -> bool {
        self.address < other.end_address() && other.address < self.end_address()
    }
}

impl fmt::Debug for HostMemoryRange {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[0x{:X}, 0x{:X})", self.address, {
            #[allow(clippy::cast_possible_truncation)]
            {
                self.address + self.size as usize
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basic() {
        let r = HostMemoryRange::new(0x1000, 0x2000);
        assert_eq!(r.address, 0x1000);
        assert_eq!(r.size, 0x2000);
        assert_eq!(r.end_address(), 0x3000);
    }

    #[test]
    fn overlap() {
        let a = HostMemoryRange::new(0x1000, 0x2000);
        let b = HostMemoryRange::new(0x2000, 0x1000);
        assert!(a.overlaps_with(&b));
    }

    #[test]
    fn no_overlap() {
        let a = HostMemoryRange::new(0x1000, 0x1000);
        let b = HostMemoryRange::new(0x2000, 0x1000);
        assert!(!a.overlaps_with(&b));
    }

    #[test]
    fn debug_format() {
        let r = HostMemoryRange::new(0x1000, 0x100);
        let dbg = format!("{r:?}");
        assert!(dbg.contains("0x1000"));
        assert!(dbg.contains("0x1100"));
    }

    #[test]
    fn equality_and_hash() {
        use std::collections::HashSet;
        let a = HostMemoryRange::new(0x1000, 0x100);
        let b = HostMemoryRange::new(0x1000, 0x100);
        assert_eq!(a, b);
        let mut set = HashSet::new();
        set.insert(a);
        assert!(set.contains(&b));
    }

    #[test]
    fn self_overlap() {
        let r = HostMemoryRange::new(0x1000, 0x1000);
        assert!(r.overlaps_with(&r));
    }
}
