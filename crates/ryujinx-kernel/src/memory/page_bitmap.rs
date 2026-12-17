// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! A hierarchical free-block bitmap. Mirrors C# `KPageBitmap`.
//!
//! The deepest level has one bit per block (set = free). Each shallower level
//! has one summary bit per 64-bit word of the level below (set = "some block
//! free under here"), so finding a free block is an O(depth) descent picking a
//! set bit at each level. Used by [`super::page_heap::KPageHeap`] (one bitmap
//! per block-size order).
//!
//! Offsets here index into `u64` word arrays and are bounded by the heap size in
//! pages, so the `usize`/`u64` conversions below cannot truncate in practice.
#![allow(clippy::cast_possible_truncation)]

const WORD_BITS: u64 = 64;

/// A multi-level bitmap tracking which fixed-size blocks of a region are free.
#[derive(Debug, Clone)]
pub struct KPageBitmap {
    /// `bit_storages[0]` is the shallowest level, the last is the deepest
    /// (one bit per block).
    bit_storages: Vec<Vec<u64>>,
    bits_count: usize,
}

/// Number of levels needed to summarise `region_size` bits, dividing by 64 each
/// level until nothing remains.
const fn required_depth(mut region_size: u64) -> usize {
    let mut depth = 0;
    loop {
        region_size /= WORD_BITS;
        depth += 1;
        if region_size == 0 {
            break;
        }
    }
    depth
}

const fn div_round_up(value: u64, divisor: u64) -> u64 {
    value.div_ceil(divisor)
}

impl KPageBitmap {
    /// Creates a bitmap able to track `region_size` blocks (all initially
    /// clear, i.e. "not free").
    #[must_use]
    pub fn new(region_size: u64) -> Self {
        let depth = required_depth(region_size);
        // Word counts from deepest to shallowest.
        let mut sizes = Vec::with_capacity(depth);
        let mut size = region_size;
        for _ in 0..depth {
            let words = div_round_up(size, WORD_BITS);
            sizes.push(words.max(1) as usize);
            size = words;
        }
        sizes.reverse(); // index 0 == shallowest
        let bit_storages = sizes.into_iter().map(|w| vec![0u64; w]).collect();
        Self {
            bit_storages,
            bits_count: 0,
        }
    }

    /// Number of set (free) bits.
    #[must_use]
    pub const fn bits_count(&self) -> usize {
        self.bits_count
    }

    fn highest_depth(&self) -> usize {
        self.bit_storages.len() - 1
    }

    /// Finds the offset of a free block, or `None` if none are free.
    ///
    /// `random` exists for API parity with the kernel's ASLR hook; Ryujinx's
    /// RNG is an effective no-op, so selection is deterministic (lowest set
    /// bit), which this mirrors.
    #[must_use]
    pub fn find_free_block(&self, random: bool) -> Option<u64> {
        let _ = random;
        let mut offset: u64 = 0;
        for level in &self.bit_storages {
            let word = *level.get(offset as usize)?;
            if word == 0 {
                return None;
            }
            offset = offset * WORD_BITS + u64::from(word.trailing_zeros());
        }
        Some(offset)
    }

    /// Marks block `offset` as free.
    pub fn set_bit(&mut self, offset: u64) {
        self.set_bit_at(self.highest_depth(), offset);
        self.bits_count += 1;
    }

    /// Marks block `offset` as used.
    pub fn clear_bit(&mut self, offset: u64) {
        self.clear_bit_at(self.highest_depth(), offset);
        self.bits_count -= 1;
    }

    fn set_bit_at(&mut self, start_depth: usize, mut offset: u64) {
        let mut depth = start_depth;
        loop {
            let ind = (offset / WORD_BITS) as usize;
            let mask = 1u64 << (offset % WORD_BITS);
            let prev = self.bit_storages[depth][ind];
            self.bit_storages[depth][ind] = prev | mask;
            // Stop once the summary bit above was already set, or at the top.
            if prev != 0 || depth == 0 {
                break;
            }
            offset = ind as u64;
            depth -= 1;
        }
    }

    fn clear_bit_at(&mut self, start_depth: usize, mut offset: u64) {
        let mut depth = start_depth;
        loop {
            let ind = (offset / WORD_BITS) as usize;
            let mask = 1u64 << (offset % WORD_BITS);
            let next = self.bit_storages[depth][ind] & !mask;
            self.bit_storages[depth][ind] = next;
            // Stop while the word still has free blocks, or at the top.
            if next != 0 || depth == 0 {
                break;
            }
            offset = ind as u64;
            depth -= 1;
        }
    }

    /// Clears `count` consecutive bits starting at `offset` at the deepest
    /// level, returning `false` (and changing nothing) if any were already
    /// clear. Used to coalesce a run of free blocks into a larger one.
    pub fn clear_range(&mut self, offset: u64, count: usize) -> bool {
        let depth = self.highest_depth();
        let bit_ind = (offset / WORD_BITS) as usize;

        if (count as u64) < WORD_BITS {
            let shift = offset % WORD_BITS;
            let mask = ((1u64 << count) - 1) << shift;
            let word = self.bit_storages[depth][bit_ind];
            if word & mask != mask {
                return false;
            }
            let next = word & !mask;
            self.bit_storages[depth][bit_ind] = next;
            if next == 0 && depth > 0 {
                self.clear_bit_at(depth - 1, bit_ind as u64);
            }
        } else {
            let words = count / 64;
            for i in 0..words {
                if self.bit_storages[depth][bit_ind + i] != u64::MAX {
                    return false;
                }
            }
            for i in 0..words {
                self.bit_storages[depth][bit_ind + i] = 0;
                if depth > 0 {
                    self.clear_bit_at(depth - 1, (bit_ind + i) as u64);
                }
            }
        }

        self.bits_count -= count;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::KPageBitmap;

    #[test]
    fn set_find_clear_round_trip() {
        let mut bm = KPageBitmap::new(4096);
        assert_eq!(bm.find_free_block(false), None); // nothing free yet
        bm.set_bit(100);
        bm.set_bit(40);
        bm.set_bit(4000);
        assert_eq!(bm.bits_count(), 3);
        // Deterministic selection returns the lowest set bit.
        assert_eq!(bm.find_free_block(false), Some(40));
        bm.clear_bit(40);
        assert_eq!(bm.find_free_block(false), Some(100));
        bm.clear_bit(100);
        bm.clear_bit(4000);
        assert_eq!(bm.find_free_block(false), None);
        assert_eq!(bm.bits_count(), 0);
    }

    #[test]
    fn clear_range_requires_all_set() {
        let mut bm = KPageBitmap::new(256);
        for i in 0..8 {
            bm.set_bit(i);
        }
        // Bit 8 is not set, so clearing [4, 8) succeeds but [6, 12) ... here all
        // of [0,8) are set; clear [0,4).
        assert!(bm.clear_range(0, 4));
        assert_eq!(bm.bits_count(), 4);
        // [4,8) still set, [8,12) not -> clearing [4,12) must fail and no-op.
        assert!(!bm.clear_range(4, 8));
        assert_eq!(bm.bits_count(), 4);
    }
}
