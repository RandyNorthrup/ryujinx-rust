// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Non-contiguous memory range composed of multiple sub-ranges.
//!
//! Corresponds to C# `Ryujinx.Memory.Range.MultiRange`.

use std::fmt;

use super::AddressRange;
use super::memory_range::{INVALID_ADDRESS, MemoryRange};

/// Sub-ranges of a [`MultiRange`]. Nearly all of them have exactly one, which is
/// stored inline so that creating and cloning those does not allocate.
#[derive(Clone, Default, PartialEq, Eq, Hash)]
enum MultiRangeInner {
    #[default]
    Empty,
    Single(MemoryRange),
    /// Two or more sub-ranges. Fewer always use the variants above, which the
    /// derived comparison and hash rely on.
    Multi(Box<[MemoryRange]>),
}

/// A potentially non-contiguous memory range composed of one or more sub-ranges.
///
/// When a virtual address range maps to multiple physical regions, this type
/// tracks all of them.
#[derive(Clone, Default, PartialEq, Eq, Hash)]
pub struct MultiRange {
    inner: MultiRangeInner,
}

impl fmt::Debug for MultiRange {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MultiRange")
            .field("ranges", &self.ranges())
            .finish()
    }
}

impl MultiRange {
    /// Create a `MultiRange` from a single contiguous region.
    #[inline]
    #[must_use]
    pub const fn single(address: u64, size: u64) -> Self {
        Self::from_range(MemoryRange::new(address, size))
    }

    /// Overwrite this `MultiRange` in place with a single contiguous region.
    ///
    /// Avoids constructing a temporary `MultiRange` and checking the drop flag
    /// of `MultiRangeInner::Multi` on the common `Single -> Single` update path.
    #[inline]
    pub fn set_single(&mut self, address: u64, size: u64) {
        let range = MemoryRange::new(address, size);
        if let MultiRangeInner::Single(ref mut existing) = self.inner {
            *existing = range;
        } else {
            self.inner = MultiRangeInner::Single(range);
        }
    }

    #[inline]
    const fn from_range(range: MemoryRange) -> Self {
        Self {
            inner: MultiRangeInner::Single(range),
        }
    }

    /// Create a `MultiRange` from multiple sub-ranges.
    #[must_use]
    pub fn new(ranges: Vec<MemoryRange>) -> Self {
        let inner = match ranges.as_slice() {
            [] => MultiRangeInner::Empty,
            [range] => MultiRangeInner::Single(*range),
            _ => MultiRangeInner::Multi(ranges.into_boxed_slice()),
        };
        Self { inner }
    }

    /// Number of sub-ranges.
    #[inline]
    #[must_use]
    pub fn count(&self) -> usize {
        self.ranges().len()
    }

    /// Whether the entire range is unmapped.
    #[inline]
    #[must_use]
    pub fn is_unmapped(&self) -> bool {
        self.ranges().iter().all(MemoryRange::is_unmapped)
    }

    /// Get a sub-range by index.
    ///
    /// # Panics
    ///
    /// Panics if `index` is out of bounds.
    #[inline]
    #[must_use]
    pub fn get_sub_range(&self, index: usize) -> MemoryRange {
        self.ranges()[index]
    }

    /// Get the base address of the first mapped sub-range.
    #[must_use]
    pub fn base_address(&self) -> u64 {
        self.ranges()
            .first()
            .map_or(INVALID_ADDRESS, super::AddressRange::address)
    }

    /// Total size across all sub-ranges.
    #[must_use]
    pub fn total_size(&self) -> u64 {
        self.ranges().iter().map(AddressRange::size).sum()
    }

    /// Slice a portion of this multi-range.
    ///
    /// Returns a new `MultiRange` covering `[offset, offset + size)` relative
    /// to the start of this range.
    #[must_use]
    pub fn slice(&self, mut offset: u64, mut size: u64) -> Self {
        // Part of `r` starting at `offset`, which has to be inside of it.
        let part_of = |r: &MemoryRange, offset: u64, size: u64| {
            let take = size.min(r.size() - offset);
            if r.is_unmapped() {
                MemoryRange::unmapped(take)
            } else {
                MemoryRange::new(r.address() + offset, take)
            }
        };

        let ranges = match &self.inner {
            MultiRangeInner::Single(r) if offset < r.size() => {
                return Self::from_range(part_of(r, offset, size));
            }
            MultiRangeInner::Empty | MultiRangeInner::Single(_) => return Self::default(),
            MultiRangeInner::Multi(ranges) => ranges,
        };

        let mut result = Vec::new();

        for r in ranges {
            let r_size = r.size();
            if offset >= r_size {
                offset -= r_size;
                continue;
            }

            let part = part_of(r, offset, size);
            result.push(part);
            size -= part.size();
            offset = 0;

            if size == 0 {
                break;
            }
        }

        Self::new(result)
    }

    /// Check if this multi-range overlaps with another.
    #[must_use]
    pub fn overlaps_with(&self, other: &Self) -> bool {
        for a in self.ranges() {
            if a.is_unmapped() {
                continue;
            }
            for b in other.ranges() {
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
    #[inline]
    #[must_use]
    pub fn ranges(&self) -> &[MemoryRange] {
        match &self.inner {
            MultiRangeInner::Empty => &[],
            MultiRangeInner::Single(range) => std::slice::from_ref(range),
            MultiRangeInner::Multi(ranges) => ranges,
        }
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

    fn hash_of(mr: &MultiRange) -> u64 {
        use std::hash::{DefaultHasher, Hash, Hasher};

        let mut hasher = DefaultHasher::new();
        mr.hash(&mut hasher);
        hasher.finish()
    }

    #[test]
    fn one_sub_range_is_stored_inline() {
        assert!(size_of::<MultiRange>() <= 24);

        // `ranges()` points into the value itself, so nothing was allocated.
        let is_inline = |mr: &MultiRange| {
            let start = std::ptr::from_ref(mr) as usize;
            let ranges = mr.ranges().as_ptr() as usize;
            (start..start + size_of::<MultiRange>()).contains(&ranges)
        };
        let single = MultiRange::single(0x1000, 0x2000);
        let from_vec = MultiRange::new(vec![MemoryRange::new(0x1000, 0x2000)]);
        let cloned = single.clone();
        let sliced = single.slice(0x800, 0x100);
        for mr in [&single, &from_vec, &cloned, &sliced] {
            assert_eq!(mr.count(), 1);
            assert!(is_inline(mr));
        }

        let multi = MultiRange::new(vec![
            MemoryRange::new(0x1000, 0x1000),
            MemoryRange::new(0x3000, 0x1000),
        ]);
        assert!(!is_inline(&multi));
        assert!(is_inline(&multi.slice(0x1000, 0x800)));
    }

    #[test]
    fn equality_and_hash_do_not_depend_on_the_constructor() {
        let single = MultiRange::single(0x1000, 0x2000);
        let from_vec = MultiRange::new(vec![MemoryRange::new(0x1000, 0x2000)]);
        assert_eq!(single, from_vec);
        assert_eq!(hash_of(&single), hash_of(&from_vec));
        assert_ne!(single, MultiRange::single(0x1000, 0x1000));

        let empty = MultiRange::new(vec![]);
        assert_eq!(empty, MultiRange::default());
        assert_eq!(hash_of(&empty), hash_of(&MultiRange::default()));
        assert_ne!(empty, MultiRange::single(0, 0));

        // The same bytes in two pieces are a different range.
        let halves = MultiRange::new(vec![
            MemoryRange::new(0x1000, 0x1000),
            MemoryRange::new(0x2000, 0x1000),
        ]);
        assert_ne!(single, halves);
        assert_eq!(halves, halves.clone());
        // What is left of several sub-ranges can be equal to a single one.
        assert_eq!(halves.slice(0, 0x1000), MultiRange::single(0x1000, 0x1000));
        assert_eq!(halves.slice(0x2000, 1), MultiRange::default());
    }

    #[test]
    fn debug_output_lists_the_sub_ranges() {
        let range = MemoryRange::new(0x1000, 0x2000);
        assert_eq!(
            format!("{:?}", MultiRange::single(0x1000, 0x2000)),
            format!("MultiRange {{ ranges: [{range:?}] }}")
        );
        assert_eq!(
            format!("{:?}", MultiRange::default()),
            "MultiRange { ranges: [] }"
        );
    }

    #[test]
    fn slice_single_at_its_limits() {
        let mr = MultiRange::single(0x1000, 0x4000);
        assert_eq!(mr.slice(0, 0x4000), mr);
        assert_eq!(
            mr.slice(0x3000, u64::MAX),
            MultiRange::single(0x4000, 0x1000)
        );
        assert_eq!(mr.slice(0x1000, 0), MultiRange::single(0x2000, 0));
        assert_eq!(mr.slice(0x4000, 1), MultiRange::default());

        let unmapped = MultiRange::new(vec![MemoryRange::unmapped(0x1000)]);
        assert_eq!(
            unmapped.slice(0x800, 0x1000).ranges(),
            [MemoryRange::unmapped(0x800)]
        );
        assert_eq!(MultiRange::default().slice(0, 1), MultiRange::default());
    }
}
