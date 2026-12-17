// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Fixed-capacity bitmap backed by an array of `i64`.
//!
//! Corresponds to C# `Ryujinx.Common.Collections.BitMap`.

/// A bitmap storing `capacity` bits in a `Vec<i64>`.
#[derive(Debug, Clone)]
pub struct BitMap {
    masks: Vec<i64>,
    count: usize,
}

// 64 bits per word, shift by 6, mask with 63
const INT_SHIFT: u32 = 6;
const INT_MASK: usize = 63;

impl BitMap {
    /// Create a new bitmap that can hold at least `count` bits.
    #[must_use]
    pub fn new(count: usize) -> Self {
        let num_longs = (count + INT_MASK) >> INT_SHIFT;
        Self {
            masks: vec![0i64; num_longs],
            count,
        }
    }

    /// Returns `true` if any bit in the map is set.
    #[must_use]
    pub fn any_set(&self) -> bool {
        self.masks.iter().any(|&m| m != 0)
    }

    /// Test if a single bit is set.
    ///
    /// # Panics
    ///
    /// Panics if `bit >= count`.
    #[must_use]
    pub fn is_set(&self, bit: usize) -> bool {
        assert!(bit < self.count, "bit index {bit} out of range");
        let word = bit >> INT_SHIFT;
        let offset = bit & INT_MASK;
        (self.masks[word] & (1i64 << offset)) != 0
    }

    /// Test if all bits in the inclusive range `[start, end]` are set.
    ///
    /// # Panics
    ///
    /// Panics if `start > end` or `end >= count`.
    #[must_use]
    pub fn is_range_set(&self, start: usize, end: usize) -> bool {
        assert!(start <= end && end < self.count);
        for bit in start..=end {
            if !self.is_set(bit) {
                return false;
            }
        }
        true
    }

    /// Set a single bit. Returns `true` if the bit was previously clear.
    ///
    /// # Panics
    ///
    /// Panics if `bit >= count`.
    pub fn set(&mut self, bit: usize) -> bool {
        assert!(bit < self.count, "bit index {bit} out of range");
        let word = bit >> INT_SHIFT;
        let offset = bit & INT_MASK;
        let mask = 1i64 << offset;
        let was_clear = (self.masks[word] & mask) == 0;
        self.masks[word] |= mask;
        was_clear
    }

    /// Set all bits in the inclusive range `[start, end]`.
    ///
    /// # Panics
    ///
    /// Panics if `start > end` or `end >= count`.
    pub fn set_range(&mut self, start: usize, end: usize) {
        assert!(start <= end && end < self.count);
        for bit in start..=end {
            let word = bit >> INT_SHIFT;
            let offset = bit & INT_MASK;
            self.masks[word] |= 1i64 << offset;
        }
    }

    /// Clear a single bit.
    ///
    /// # Panics
    ///
    /// Panics if `bit >= count`.
    pub fn clear(&mut self, bit: usize) {
        assert!(bit < self.count, "bit index {bit} out of range");
        let word = bit >> INT_SHIFT;
        let offset = bit & INT_MASK;
        self.masks[word] &= !(1i64 << offset);
    }

    /// Total number of bits this map can hold.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.count
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_all_clear() {
        let bm = BitMap::new(128);
        assert!(!bm.any_set());
        assert_eq!(bm.capacity(), 128);
    }

    #[test]
    fn set_and_test() {
        let mut bm = BitMap::new(256);
        assert!(bm.set(0));
        assert!(bm.set(63));
        assert!(bm.set(64));
        assert!(bm.set(255));
        assert!(bm.is_set(0));
        assert!(bm.is_set(63));
        assert!(bm.is_set(64));
        assert!(bm.is_set(255));
        assert!(!bm.is_set(1));
    }

    #[test]
    fn set_returns_false_on_duplicate() {
        let mut bm = BitMap::new(64);
        assert!(bm.set(10));
        assert!(!bm.set(10));
    }

    #[test]
    fn clear_bit() {
        let mut bm = BitMap::new(64);
        bm.set(5);
        assert!(bm.is_set(5));
        bm.clear(5);
        assert!(!bm.is_set(5));
    }

    #[test]
    fn set_range_and_test_range() {
        let mut bm = BitMap::new(128);
        bm.set_range(10, 20);
        assert!(bm.is_range_set(10, 20));
        assert!(!bm.is_set(9));
        assert!(!bm.is_set(21));
    }

    #[test]
    fn any_set_after_operations() {
        let mut bm = BitMap::new(64);
        assert!(!bm.any_set());
        bm.set(32);
        assert!(bm.any_set());
        bm.clear(32);
        assert!(!bm.any_set());
    }

    #[test]
    #[should_panic(expected = "out of range")]
    fn out_of_range_panics() {
        let bm = BitMap::new(64);
        let _ = bm.is_set(64);
    }

    #[test]
    fn is_range_set_when_empty() {
        let bm = BitMap::new(64);
        assert!(!bm.is_range_set(0, 10));
    }

    #[test]
    fn set_range_cross_word_boundary() {
        let mut bm = BitMap::new(128);
        bm.set_range(60, 70);
        assert!(bm.is_range_set(60, 70));
        assert!(!bm.is_set(59));
        assert!(!bm.is_set(71));
    }

    #[test]
    fn clear_all_bits() {
        let mut bm = BitMap::new(128);
        bm.set_range(0, 127);
        assert!(bm.any_set());
        for bit in 0..128 {
            bm.clear(bit);
        }
        assert!(!bm.any_set());
    }

    #[test]
    fn single_bit_bitmap() {
        let mut bm = BitMap::new(1);
        assert_eq!(bm.capacity(), 1);
        assert!(!bm.is_set(0));
        bm.set(0);
        assert!(bm.is_set(0));
    }
}
