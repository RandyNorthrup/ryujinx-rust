//! Non-concurrent bitmap (single-threaded usage).
//!
//! Corresponds to C# `Ryujinx.Memory.Tracking.BitMap`.

/// Number of bits per word.
const WORD_SIZE: usize = 64;
const WORD_SHIFT: usize = 6;
const WORD_MASK: usize = WORD_SIZE - 1;

/// A bitmap that supports efficient range operations.
///
/// This is **not** thread-safe. For concurrent use, see [`super::ConcurrentBitmap`].
#[derive(Debug, Clone)]
pub struct BitMap {
    masks: Vec<i64>,
}

impl BitMap {
    /// Create a new bitmap with `count` bits, all initially cleared.
    #[must_use]
    pub fn new(count: usize) -> Self {
        Self {
            masks: vec![0; (count + WORD_MASK) / WORD_SIZE],
        }
    }

    /// Number of 64-bit words in this bitmap.
    #[must_use]
    pub fn word_count(&self) -> usize {
        self.masks.len()
    }

    /// Return the underlying masks as a slice.
    #[must_use]
    pub fn masks(&self) -> &[i64] {
        &self.masks
    }

    /// Return the underlying masks as a mutable slice.
    pub fn masks_mut(&mut self) -> &mut [i64] {
        &mut self.masks
    }

    /// Check if any bit is set.
    #[must_use]
    pub fn any_set(&self) -> bool {
        self.masks.iter().any(|&m| m != 0)
    }

    /// Check if a specific bit is set.
    #[must_use]
    pub fn is_set(&self, bit: usize) -> bool {
        let word_index = bit >> WORD_SHIFT;
        let word_bit = bit & WORD_MASK;
        (self.masks[word_index] & (1_i64 << word_bit)) != 0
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

        if start_index == end_index {
            return (self.masks[start_index] & start_mask & end_mask) != 0;
        }

        if (self.masks[start_index] & start_mask) != 0 {
            return true;
        }

        for i in (start_index + 1)..end_index {
            if self.masks[i] != 0 {
                return true;
            }
        }

        (self.masks[end_index] & end_mask) != 0
    }

    /// Set a specific bit. Returns `true` if the bit was previously clear.
    pub fn set(&mut self, bit: usize) -> bool {
        let word_index = bit >> WORD_SHIFT;
        let word_bit = bit & WORD_MASK;
        let word_mask = 1_i64 << word_bit;

        if (self.masks[word_index] & word_mask) != 0 {
            return false;
        }
        self.masks[word_index] |= word_mask;
        true
    }

    /// Set all bits in the inclusive range `[start, end]`.
    pub fn set_range(&mut self, start: usize, end: usize) {
        if start == end {
            self.set(start);
            return;
        }

        let start_index = start >> WORD_SHIFT;
        let start_bit = start & WORD_MASK;
        #[allow(clippy::cast_possible_wrap)]
        let start_mask = -1_i64 << start_bit;

        let end_index = end >> WORD_SHIFT;
        let end_bit = end & WORD_MASK;
        #[allow(clippy::cast_possible_wrap)]
        let end_mask = (u64::MAX >> (WORD_MASK - end_bit)) as i64;

        if start_index == end_index {
            self.masks[start_index] |= start_mask & end_mask;
        } else {
            self.masks[start_index] |= start_mask;
            for i in (start_index + 1)..end_index {
                self.masks[i] = -1;
            }
            self.masks[end_index] |= end_mask;
        }
    }

    /// Clear a specific bit. Returns `true` if the bit was previously set.
    pub fn clear_bit(&mut self, bit: usize) -> bool {
        let word_index = bit >> WORD_SHIFT;
        let word_bit = bit & WORD_MASK;
        let word_mask = 1_i64 << word_bit;

        let was_set = (self.masks[word_index] & word_mask) != 0;
        self.masks[word_index] &= !word_mask;
        was_set
    }

    /// Clear all bits.
    pub fn clear(&mut self) {
        for mask in &mut self.masks {
            *mask = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_is_clear() {
        let bm = BitMap::new(128);
        assert!(!bm.any_set());
    }

    #[test]
    fn set_and_check() {
        let mut bm = BitMap::new(128);
        assert!(bm.set(0));
        assert!(bm.is_set(0));
        // Second set returns false
        assert!(!bm.set(0));
    }

    #[test]
    fn clear_bit() {
        let mut bm = BitMap::new(128);
        bm.set(42);
        assert!(bm.clear_bit(42));
        assert!(!bm.is_set(42));
        assert!(!bm.clear_bit(42));
    }

    #[test]
    fn set_range() {
        let mut bm = BitMap::new(256);
        bm.set_range(10, 200);
        assert!(bm.is_set(10));
        assert!(bm.is_set(100));
        assert!(bm.is_set(200));
        assert!(!bm.is_set(9));
        assert!(!bm.is_set(201));
    }

    #[test]
    fn is_range_set() {
        let mut bm = BitMap::new(128);
        bm.set(64);
        assert!(bm.is_range_set(60, 70));
        assert!(!bm.is_range_set(0, 59));
    }

    #[test]
    fn clear_all() {
        let mut bm = BitMap::new(128);
        bm.set(0);
        bm.set(127);
        bm.clear();
        assert!(!bm.any_set());
    }
}
