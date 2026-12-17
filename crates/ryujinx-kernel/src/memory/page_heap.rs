// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! A buddy allocator over physical pages. Mirrors C# `KPageHeap`.
//!
//! Maintains one [`KPageBitmap`] per block-size order (4 KiB up to 1 GiB).
//! Allocation pops a free block of the requested order (splitting a larger one
//! and freeing the remainder if necessary); freeing pushes blocks back, merging
//! buddies into the next larger order when a full run becomes free.
//!
//! Offsets and page counts are bounded by the heap size, so the `usize`/`u64`
//! conversions cannot truncate in practice.
#![allow(clippy::cast_possible_truncation)]

use super::PAGE_SIZE;
use super::page_bitmap::KPageBitmap;

/// Block-size orders, as page shifts: 4 KiB, 64 KiB, 2 MiB, 4 MiB, 32 MiB,
/// 512 MiB, 1 GiB.
const MEMORY_BLOCK_PAGE_SHIFTS: [u32; 7] = [12, 16, 21, 22, 25, 29, 30];

const fn align_down(value: u64, align: u64) -> u64 {
    value & !(align - 1)
}

const fn align_up(value: u64, align: u64) -> u64 {
    (value + (align - 1)) & !(align - 1)
}

/// One block-size order: a bitmap of free blocks of size `1 << shift`.
#[derive(Debug, Clone)]
struct Block {
    bitmap: KPageBitmap,
    heap_address: u64,
    shift: u32,
    next_shift: u32,
}

impl Block {
    fn new(address: u64, size: u64, block_shift: u32, next_block_shift: u32) -> Self {
        let align = if next_block_shift != 0 {
            1u64 << next_block_shift
        } else {
            1u64 << block_shift
        };
        let start = align_down(address, align);
        let end = align_up(address + size, align);
        let end_offset = (end - start) >> block_shift;
        Self {
            bitmap: KPageBitmap::new(end_offset),
            heap_address: start,
            shift: block_shift,
            next_shift: next_block_shift,
        }
    }

    const fn size(&self) -> u64 {
        1u64 << self.shift
    }

    const fn pages_count(&self) -> u64 {
        self.size() / PAGE_SIZE
    }

    const fn free_pages_count(&self) -> u64 {
        self.bitmap.bits_count() as u64 * self.pages_count()
    }

    /// Marks the block at `address` free; if a full run of `next`-sized buddies
    /// is now free, clears them and returns the merged block's address (to be
    /// pushed into the next order), else 0.
    fn push_block(&mut self, address: u64) -> u64 {
        let mut offset = (address - self.heap_address) >> self.shift;
        self.bitmap.set_bit(offset);

        if self.next_shift != 0 {
            let diff = 1u64 << (self.next_shift - self.shift);
            offset = align_down(offset, diff);
            if self.bitmap.clear_range(offset, diff as usize) {
                return self.heap_address + (offset << self.shift);
            }
        }
        0
    }

    /// Pops a free block of this order, returning its address or 0 if none.
    fn pop_block(&mut self, random: bool) -> u64 {
        match self.bitmap.find_free_block(random) {
            Some(offset) => {
                self.bitmap.clear_bit(offset);
                self.heap_address + (offset << self.shift)
            }
            None => 0,
        }
    }
}

/// A buddy allocator for a contiguous physical region.
#[derive(Debug, Clone)]
pub struct KPageHeap {
    blocks: Vec<Block>,
}

impl KPageHeap {
    /// Creates a heap managing `[address, address + size)` with the default
    /// block orders.
    #[must_use]
    pub fn new(address: u64, size: u64) -> Self {
        Self::with_shifts(address, size, &MEMORY_BLOCK_PAGE_SHIFTS)
    }

    /// Creates a heap with custom block-size orders (ascending page shifts).
    #[must_use]
    pub fn with_shifts(address: u64, size: u64, block_shifts: &[u32]) -> Self {
        let blocks = block_shifts
            .iter()
            .enumerate()
            .map(|(i, &curr)| {
                let next = block_shifts.get(i + 1).copied().unwrap_or(0);
                Block::new(address, size, curr, next)
            })
            .collect();
        Self { blocks }
    }

    /// Total free pages across all orders.
    #[must_use]
    pub fn free_pages_count(&self) -> u64 {
        self.blocks.iter().map(Block::free_pages_count).sum()
    }

    /// Allocates a block of order `index`, splitting a larger one if needed.
    /// Returns the physical address, or 0 on failure.
    pub fn allocate_block(&mut self, index: usize, random: bool) -> u64 {
        let needed_size = self.blocks[index].size();

        for i in index..self.blocks.len() {
            let address = self.blocks[i].pop_block(random);
            if address != 0 {
                let allocated_size = self.blocks[i].size();
                if allocated_size > needed_size {
                    self.free(
                        address + needed_size,
                        (allocated_size - needed_size) / PAGE_SIZE,
                    );
                }
                return address;
            }
        }
        0
    }

    fn free_block(&mut self, mut block: u64, mut index: usize) {
        loop {
            block = self.blocks[index].push_block(block);
            index += 1;
            if block == 0 || index >= self.blocks.len() {
                break;
            }
        }
    }

    /// Frees `pages_count` pages starting at `address`, merging into larger
    /// orders where possible.
    pub fn free(&mut self, address: u64, pages_count: u64) {
        if pages_count == 0 {
            return;
        }

        let start = address;
        let end = address + pages_count * PAGE_SIZE;
        let mut before_end = start;
        let mut after_start = end;

        // Free the largest aligned blocks covering the middle of the range.
        let mut big_index = None;
        for index in (0..self.blocks.len()).rev() {
            let block_size = self.blocks[index].size();
            let big_start = align_up(start, block_size);
            let big_end = align_down(end, block_size);

            if big_start < big_end {
                let mut block = big_start;
                while block < big_end {
                    self.free_block(block, index);
                    block += block_size;
                }
                before_end = big_start;
                after_start = big_end;
                big_index = Some(index);
                break;
            }
        }

        // For a page-aligned, page-multiple range, order 0 always matches; if
        // somehow nothing did, there is nothing to free.
        let Some(big) = big_index else {
            return;
        };

        // Free the unaligned remainders before and after the middle, in
        // descending order below `big`.
        for index in (0..big).rev() {
            let block_size = self.blocks[index].size();
            while start + block_size <= before_end {
                before_end -= block_size;
                self.free_block(before_end, index);
            }
        }
        for index in (0..big).rev() {
            let block_size = self.blocks[index].size();
            while after_start + block_size <= end {
                self.free_block(after_start, index);
                after_start += block_size;
            }
        }
    }

    /// The order index whose block size is >= `max(pages_count, align_pages)`,
    /// or `None` if no order is large enough.
    #[must_use]
    pub fn aligned_block_index(pages_count: u64, align_pages: u64) -> Option<usize> {
        let target = pages_count.max(align_pages);
        (0..MEMORY_BLOCK_PAGE_SHIFTS.len()).find(|&i| target <= Self::block_pages_count(i))
    }

    /// The largest order index whose block size is <= `pages_count`, or `None`.
    #[must_use]
    pub fn block_index(pages_count: u64) -> Option<usize> {
        (0..MEMORY_BLOCK_PAGE_SHIFTS.len())
            .rev()
            .find(|&i| pages_count >= Self::block_pages_count(i))
    }

    /// Block size in bytes for order `index`.
    #[must_use]
    pub const fn block_size(index: usize) -> u64 {
        1u64 << MEMORY_BLOCK_PAGE_SHIFTS[index]
    }

    /// Block size in pages for order `index`.
    #[must_use]
    pub const fn block_pages_count(index: usize) -> u64 {
        Self::block_size(index) / PAGE_SIZE
    }
}

#[cfg(test)]
mod tests {
    use super::{KPageHeap, PAGE_SIZE};

    const HEAP_BASE: u64 = 0x8000_0000;

    #[test]
    fn allocate_and_free_round_trips_pages() {
        // 256 MiB heap.
        let size = 256 * 1024 * 1024;
        let mut heap = KPageHeap::new(HEAP_BASE, size);
        // Initially nothing is free until we seed it.
        assert_eq!(heap.free_pages_count(), 0);
        heap.free(HEAP_BASE, size / PAGE_SIZE);
        assert_eq!(heap.free_pages_count(), size / PAGE_SIZE);

        // Allocate one 4 KiB page (order 0).
        let addr = heap.allocate_block(0, false);
        assert_ne!(addr, 0);
        assert_eq!(addr & (PAGE_SIZE - 1), 0);
        assert_eq!(heap.free_pages_count(), size / PAGE_SIZE - 1);

        // Free it back; all pages free again.
        heap.free(addr, 1);
        assert_eq!(heap.free_pages_count(), size / PAGE_SIZE);
    }

    #[test]
    fn allocating_large_then_small_splits() {
        let size = 64 * 1024 * 1024;
        let mut heap = KPageHeap::new(HEAP_BASE, size);
        heap.free(HEAP_BASE, size / PAGE_SIZE);

        // Allocate a 2 MiB block (order 2: shift 21).
        let big = heap.allocate_block(2, false);
        assert_ne!(big, 0);
        assert_eq!(big & (KPageHeap::block_size(2) - 1), 0);
        let used = KPageHeap::block_pages_count(2);
        assert_eq!(heap.free_pages_count(), size / PAGE_SIZE - used);
    }

    #[test]
    fn block_index_helpers() {
        // 1 page -> order 0; exactly a 64 KiB block (16 pages) -> order 1.
        assert_eq!(KPageHeap::block_index(1), Some(0));
        assert_eq!(KPageHeap::block_index(16), Some(1));
        assert_eq!(KPageHeap::aligned_block_index(1, 1), Some(0));
        assert_eq!(KPageHeap::aligned_block_index(1, 16), Some(1));
        assert_eq!(KPageHeap::block_pages_count(0), 1);
        assert_eq!(KPageHeap::block_size(1), 0x10000);
    }
}
