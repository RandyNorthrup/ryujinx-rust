// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Non-contiguous memory range composed of multiple sub-ranges.
//!
//! Corresponds to C# `Ryujinx.Memory.Range.MultiRange`.

use super::AddressRange;
use super::memory_range::{INVALID_ADDRESS, MemoryRange};

/// A potentially non-contiguous memory range composed of one or more sub-ranges.
///
/// When a virtual address range maps to multiple physical regions, this type
/// tracks all of them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MultiRange {
    ranges: Vec<MemoryRange>,
}

impl MultiRange {
    /// Create a `MultiRange` from a single contiguous region.
    #[must_use]
    pub fn single(address: u64, size: u64) -> Self {
        Self {
            ranges: vec![MemoryRange::new(address, size)],
        }
    }

    /// Create a `MultiRange` from multiple sub-ranges.
    #[must_use]
    pub const fn new(ranges: Vec<MemoryRange>) -> Self {
        Self { ranges }
    }

    /// Number of sub-ranges.
    #[must_use]
    pub fn count(&self) -> usize {
        self.ranges.len()
    }

    /// Whether the entire range is unmapped.
    #[must_use]
    pub fn is_unmapped(&self) -> bool {
        self.ranges.iter().all(MemoryRange::is_unmapped)
    }

    /// Get a sub-range by index.
    ///
    /// # Panics
    ///
    /// Panics if `index` is out of bounds.
    #[must_use]
    pub fn get_sub_range(&self, index: usize) -> MemoryRange {
        self.ranges[index]
    }

    /// Get the base address of the first mapped sub-range.
    #[must_use]
    pub fn base_address(&self) -> u64 {
        self.ranges
            .first()
            .map_or(INVALID_ADDRESS, super::AddressRange::address)
    }

    /// Total size across all sub-ranges.
    #[must_use]
    pub fn total_size(&self) -> u64 {
        self.ranges.iter().map(AddressRange::size).sum()
    }

    /// Slice a portion of this multi-range.
    ///
    /// Returns a new `MultiRange` covering `[offset, offset + size)` relative
    /// to the start of this range.
    #[must_use]
    pub fn slice(&self, mut offset: u64, mut size: u64) -> Self {
        let mut result = Vec::new();

        for r in &self.ranges {
            let r_size = r.size();
            if offset >= r_size {
                offset -= r_size;
                continue;
            }

            let take = size.min(r_size - offset);
            if r.is_unmapped() {
                result.push(MemoryRange::unmapped(take));
            } else {
                result.push(MemoryRange::new(r.address() + offset, take));
            }
            size -= take;
            offset = 0;

            if size == 0 {
                break;
            }
        }

        Self { ranges: result }
    }

    /// Check if this multi-range overlaps with another.
    #[must_use]
    pub fn overlaps_with(&self, other: &Self) -> bool {
        for a in &self.ranges {
            if a.is_unmapped() {
                continue;
            }
            for b in &other.ranges {
                if b.is_unmapped() {
                    continue;
                }
                if a.overlaps_with(b.address(), b.end_address()) {
                    return true;
                }
            }
        }
        false
    }

    /// Get a reference to the sub-ranges.
    #[must_use]
    pub fn ranges(&self) -> &[MemoryRange] {
        &self.ranges
    }

    /// Returns `true` if `other` is completely contained within `self`
    /// (preserving contiguous sub-range order).
    ///
    /// Corresponds to C# `MultiRange.Contains`.
    #[must_use]
    pub fn contains(&self, other: &Self) -> bool {
        self.find_offset(other) >= 0
    }

    /// Find the offset of another `MultiRange` within this one.
    ///
    /// Returns the byte offset of `other` inside `self`, or `-1` if it cannot
    /// be found. Corresponds to C# `MultiRange.FindOffset`.
    #[must_use]
    // Offsets are intra-range byte distances that fit in i32 in practice; the
    // truncating cast mirrors the C# `(int)` cast in `MultiRange.FindOffset`.
    #[allow(clippy::cast_possible_truncation)]
    pub fn find_offset(&self, other: &Self) -> i32 {
        let this_count = self.count();
        let other_count = other.count();

        if this_count == 0 || other_count == 0 {
            return -1;
        }

        if this_count == 1 && other_count == 1 {
            let other_first = other.get_sub_range(0);
            let current_first = self.get_sub_range(0);

            if other_first.address() >= current_first.address()
                && other_first.end_address() <= current_first.end_address()
            {
                return (other_first.address() - current_first.address()) as i32;
            }
        } else if this_count >= other_count {
            let other_first = other.get_sub_range(0);
            let other_last = other.get_sub_range(other_count - 1);

            let mut base_offset: u64 = 0;
            for i in 0..=(this_count - other_count) {
                let current_first = self.get_sub_range(i);
                let current_last = self.get_sub_range(i + other_count - 1);

                if other_count > 1 {
                    if other_first.address() < current_first.address()
                        || other_first.end_address() != current_first.end_address()
                    {
                        base_offset += current_first.size();
                        continue;
                    }

                    if other_last.address() != current_last.address()
                        || other_last.end_address() > current_last.end_address()
                    {
                        base_offset += current_first.size();
                        continue;
                    }

                    let mut full_match = true;
                    for j in 1..(other_count - 1) {
                        if self.get_sub_range(i + j) != other.get_sub_range(j) {
                            full_match = false;
                            break;
                        }
                    }

                    if !full_match {
                        base_offset += current_first.size();
                        continue;
                    }
                } else if current_first.address() > other_first.address()
                    || current_first.end_address() < other_first.end_address()
                {
                    base_offset += current_first.size();
                    continue;
                }

                return (base_offset + (other_first.address() - current_first.address())) as i32;
            }
        }

        -1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_range() {
        let mr = MultiRange::single(0x1000, 0x2000);
        assert_eq!(mr.count(), 1);
        assert_eq!(mr.base_address(), 0x1000);
        assert_eq!(mr.total_size(), 0x2000);
        assert!(!mr.is_unmapped());
    }

    #[test]
    fn multi_range_basics() {
        let mr = MultiRange::new(vec![
            MemoryRange::new(0x1000, 0x1000),
            MemoryRange::new(0x3000, 0x1000),
        ]);
        assert_eq!(mr.count(), 2);
        assert_eq!(mr.total_size(), 0x2000);
        assert_eq!(mr.get_sub_range(0).address(), 0x1000);
        assert_eq!(mr.get_sub_range(1).address(), 0x3000);
    }

    #[test]
    fn slice_single() {
        let mr = MultiRange::single(0x1000, 0x4000);
        let sliced = mr.slice(0x1000, 0x2000);
        assert_eq!(sliced.count(), 1);
        assert_eq!(sliced.get_sub_range(0).address(), 0x2000);
        assert_eq!(sliced.get_sub_range(0).size(), 0x2000);
    }

    #[test]
    fn slice_across_ranges() {
        let mr = MultiRange::new(vec![
            MemoryRange::new(0x1000, 0x1000),
            MemoryRange::new(0x3000, 0x1000),
        ]);
        let sliced = mr.slice(0x800, 0x1000);
        assert_eq!(sliced.count(), 2);
        assert_eq!(sliced.get_sub_range(0).address(), 0x1800);
        assert_eq!(sliced.get_sub_range(0).size(), 0x800);
        assert_eq!(sliced.get_sub_range(1).address(), 0x3000);
        assert_eq!(sliced.get_sub_range(1).size(), 0x800);
    }

    #[test]
    fn overlap_detection() {
        let a = MultiRange::single(0x1000, 0x2000);
        let b = MultiRange::single(0x2000, 0x2000);
        assert!(a.overlaps_with(&b));
    }

    #[test]
    fn no_overlap() {
        let a = MultiRange::single(0x1000, 0x1000);
        let b = MultiRange::single(0x2000, 0x1000);
        assert!(!a.overlaps_with(&b));
    }

    #[test]
    fn unmapped_range() {
        let mr = MultiRange::new(vec![MemoryRange::unmapped(0x1000)]);
        assert!(mr.is_unmapped());
    }

    #[test]
    fn empty_multi_range() {
        let mr = MultiRange::new(vec![]);
        assert_eq!(mr.count(), 0);
        assert_eq!(mr.total_size(), 0);
        assert!(mr.is_unmapped()); // All (vacuously) unmapped
    }

    #[test]
    fn base_address_of_empty() {
        let mr = MultiRange::new(vec![]);
        assert_eq!(mr.base_address(), super::INVALID_ADDRESS);
    }

    #[test]
    fn ranges_accessor() {
        let mr = MultiRange::new(vec![
            MemoryRange::new(0x1000, 0x100),
            MemoryRange::new(0x2000, 0x200),
        ]);
        assert_eq!(mr.ranges().len(), 2);
    }

    #[test]
    fn slice_skip_entire_first_range() {
        let mr = MultiRange::new(vec![
            MemoryRange::new(0x1000, 0x1000),
            MemoryRange::new(0x3000, 0x2000),
        ]);
        // Offset 0x1000 skips the first range entirely.
        let sliced = mr.slice(0x1000, 0x1000);
        assert_eq!(sliced.count(), 1);
        assert_eq!(sliced.get_sub_range(0).address(), 0x3000);
        assert_eq!(sliced.get_sub_range(0).size(), 0x1000);
    }

    #[test]
    fn unmapped_does_not_overlap() {
        let a = MultiRange::new(vec![MemoryRange::unmapped(0x1000)]);
        let b = MultiRange::single(0x0, 0x2000);
        assert!(!a.overlaps_with(&b));
    }
}
