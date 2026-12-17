// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Thread-safe bitmap using atomic operations.
//!
//! Corresponds to C# `Ryujinx.Memory.Tracking.ConcurrentBitmap`.

use std::sync::atomic::{AtomicI64, Ordering};

/// Number of bits per word.
pub const WORD_SIZE: usize = 64;
/// Shift to convert bit index to word index.
pub const WORD_SHIFT: usize = 6;
/// Mask for bit position within a word.
pub const WORD_MASK: usize = WORD_SIZE - 1;

/// A bitmap that can be safely modified from multiple threads.
///
/// Each bit is stored in an `AtomicI64` word, using signed integers
/// to match the C# design (which uses `long`).
pub struct ConcurrentBitmap {
    masks: Vec<AtomicI64>,
}

impl ConcurrentBitmap {
    /// Create a new concurrent bitmap with `count` bits.
    ///
    /// If `set` is `true`, all bits are initialized to 1.
    #[must_use]
    pub fn new(count: usize, set: bool) -> Self {
        let num_words = (count + WORD_MASK) / WORD_SIZE;
        let init = if set { -1_i64 } else { 0_i64 };
        let masks: Vec<AtomicI64> = (0..num_words).map(|_| AtomicI64::new(init)).collect();
        Self { masks }
    }

    /// Number of words in this bitmap.
    #[must_use]
    pub fn word_count(&self) -> usize {
        self.masks.len()
    }

    /// Check if any bit is set.
    #[must_use]
    pub fn any_set(&self) -> bool {
        self.masks.iter().any(|m| m.load(Ordering::Acquire) != 0)
    }

    /// Check if a specific bit is set.
    #[must_use]
    pub fn is_set(&self, bit: usize) -> bool {
        let word_index = bit >> WORD_SHIFT;
        let word_bit = bit & WORD_MASK;
        let word_mask = 1_i64 << word_bit;
        (self.masks[word_index].load(Ordering::Acquire) & word_mask) != 0
    }

    /// Check if any bit in the inclusive range `[start, end]` is set.
    #[must_use]
    pub fn is_range_set(&self, start: usize, end: usize) -> bool {
        if start == end {
            return self.is_set(start);
        }

        let start_index = start >> WORD_SHIFT;
        let start_bit = start & WORD_MASK;
        #[allow(clippy::cast_possible_wrap)]
        let start_mask = -1_i64 << start_bit;

        let end_index = end >> WORD_SHIFT;
        let end_bit = end & WORD_MASK;
        #[allow(clippy::cast_possible_wrap)]
        let end_mask = (u64::MAX >> (WORD_MASK - end_bit)) as i64;

        let start_value = self.masks[start_index].load(Ordering::Acquire);

        if start_index == end_index {
            return (start_value & start_mask & end_mask) != 0;
        }

        if (start_value & start_mask) != 0 {
            return true;
        }

        for mask in &self.masks[(start_index + 1)..end_index] {
            if mask.load(Ordering::Acquire) != 0 {
                return true;
            }
        }

        let end_value = self.masks[end_index].load(Ordering::Acquire);
        (end_value & end_mask) != 0
    }

    /// Set or clear a specific bit.
    pub fn set(&self, bit: usize, value: bool) {
        let word_index = bit >> WORD_SHIFT;
        let word_bit = bit & WORD_MASK;
        let word_mask = 1_i64 << word_bit;

        if value {
            self.masks[word_index].fetch_or(word_mask, Ordering::Release);
        } else {
            self.masks[word_index].fetch_and(!word_mask, Ordering::Release);
        }
    }

    /// Clear all bits.
    pub fn clear(&self) {
        for mask in &self.masks {
            mask.store(0, Ordering::Release);
        }
    }

    /// Read a word at the given index.
    #[must_use]
    pub fn read_word(&self, index: usize) -> i64 {
        self.masks[index].load(Ordering::Acquire)
    }
}

// SAFETY: All operations use atomic access.
unsafe impl Send for ConcurrentBitmap {}
unsafe impl Sync for ConcurrentBitmap {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_cleared() {
        let bm = ConcurrentBitmap::new(128, false);
        assert!(!bm.any_set());
    }

    #[test]
    fn new_set() {
        let bm = ConcurrentBitmap::new(128, true);
        assert!(bm.any_set());
        assert!(bm.is_set(0));
        assert!(bm.is_set(127));
    }

    #[test]
    fn set_and_clear_bit() {
        let bm = ConcurrentBitmap::new(128, false);
        bm.set(42, true);
        assert!(bm.is_set(42));
        bm.set(42, false);
        assert!(!bm.is_set(42));
    }

    #[test]
    fn range_check() {
        let bm = ConcurrentBitmap::new(256, false);
        bm.set(100, true);
        assert!(bm.is_range_set(90, 110));
        assert!(!bm.is_range_set(0, 89));
    }

    #[test]
    fn clear_all() {
        let bm = ConcurrentBitmap::new(64, true);
        bm.clear();
        assert!(!bm.any_set());
    }

    #[test]
    fn word_count_matches() {
        assert_eq!(ConcurrentBitmap::new(64, false).word_count(), 1);
        assert_eq!(ConcurrentBitmap::new(65, false).word_count(), 2);
        assert_eq!(ConcurrentBitmap::new(128, false).word_count(), 2);
        assert_eq!(ConcurrentBitmap::new(1, false).word_count(), 1);
    }

    #[test]
    fn read_word() {
        let bm = ConcurrentBitmap::new(64, false);
        assert_eq!(bm.read_word(0), 0);
        bm.set(0, true);
        assert_eq!(bm.read_word(0), 1);
        bm.set(63, true);
        assert_ne!(bm.read_word(0), 1); // Now has bit 0 and 63 set
    }

    #[test]
    fn range_same_word_check() {
        let bm = ConcurrentBitmap::new(64, false);
        bm.set(5, true);
        assert!(bm.is_range_set(5, 5)); // Single-bit range
        assert!(bm.is_range_set(0, 10)); // Range containing the set bit
        assert!(!bm.is_range_set(6, 63)); // Range not containing it
    }

    #[test]
    fn range_cross_word_boundary() {
        let bm = ConcurrentBitmap::new(256, false);
        bm.set(130, true); // Word 2
        assert!(bm.is_range_set(64, 191)); // Spans words 1..2..3
        assert!(!bm.is_range_set(0, 63)); // Only word 0
    }

    #[test]
    fn concurrent_set_from_multiple_threads() {
        use std::sync::Arc;
        use std::thread;

        let bm = Arc::new(ConcurrentBitmap::new(256, false));
        let mut handles = Vec::new();

        for bit in 0..256_usize {
            let bm_clone = Arc::clone(&bm);
            handles.push(thread::spawn(move || {
                bm_clone.set(bit, true);
            }));
        }
        for handle in handles {
            handle.join().unwrap();
        }

        // All 256 bits should be set.
        for bit in 0..256_usize {
            assert!(bm.is_set(bit), "bit {bit} should be set");
        }
    }

    #[test]
    fn concurrent_set_and_clear() {
        use std::sync::Arc;
        use std::thread;

        let bm = Arc::new(ConcurrentBitmap::new(128, true));
        let mut handles = Vec::new();

        // Even threads clear, odd threads re-set.
        for idx in 0..128_usize {
            let bm_clone = Arc::clone(&bm);
            handles.push(thread::spawn(move || {
                if idx % 2 == 0 {
                    bm_clone.set(idx, false);
                } else {
                    bm_clone.set(idx, true);
                }
            }));
        }
        for handle in handles {
            handle.join().unwrap();
        }

        for idx in 0..128_usize {
            if idx % 2 == 0 {
                assert!(!bm.is_set(idx), "even bit {idx} should be clear");
            } else {
                assert!(bm.is_set(idx), "odd bit {idx} should be set");
            }
        }
    }
}
