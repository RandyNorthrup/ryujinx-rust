// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! First-fit free-list allocator for JIT cache regions.
//!
//! Maintains a sorted list of free memory blocks. Allocations use first-fit;
//! frees coalesce adjacent blocks. Mirrors the C# `CacheMemoryAllocator`.

/// A first-fit memory allocator with coalescing free.
pub struct CacheMemoryAllocator {
    blocks: Vec<MemoryBlock>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MemoryBlock {
    offset: i32,
    size: i32,
}

impl CacheMemoryAllocator {
    /// Create a new allocator covering `[0, capacity)`.
    #[must_use]
    pub fn new(capacity: i32) -> Self {
        Self {
            blocks: vec![MemoryBlock {
                offset: 0,
                size: capacity,
            }],
        }
    }

    /// Allocate a contiguous region of `size` bytes.
    ///
    /// Returns the offset within the cache, or `-1` if no block is large enough.
    pub fn allocate(&mut self, size: i32) -> i32 {
        for i in 0..self.blocks.len() {
            let block = self.blocks[i];
            if block.size > size {
                self.blocks[i] = MemoryBlock {
                    offset: block.offset + size,
                    size: block.size - size,
                };
                return block.offset;
            } else if block.size == size {
                self.blocks.remove(i);
                return block.offset;
            }
        }
        -1
    }

    /// Free a previously allocated region, coalescing with adjacent free blocks.
    pub fn free(&mut self, offset: i32, size: i32) {
        self.insert(MemoryBlock { offset, size });
    }

    fn insert(&mut self, mut block: MemoryBlock) {
        let index = self
            .blocks
            .binary_search_by_key(&block.offset, |b| b.offset)
            .unwrap_or_else(|i| i);

        // Coalesce with next block.
        if index < self.blocks.len() {
            let next = self.blocks[index];
            if block.offset + block.size == next.offset {
                block.size += next.size;
                self.blocks.remove(index);
            }
        }

        // Coalesce with previous block.
        if index > 0 {
            let prev = self.blocks[index - 1];
            if prev.offset + prev.size == block.offset {
                let merged = MemoryBlock {
                    offset: prev.offset,
                    size: prev.size + block.size,
                };
                self.blocks[index - 1] = merged;
                return;
            }
        }

        self.blocks.insert(index, block);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocate_full_capacity() {
        let mut alloc = CacheMemoryAllocator::new(1024);
        let off = alloc.allocate(1024);
        assert_eq!(off, 0);
        assert_eq!(alloc.allocate(1), -1);
    }

    #[test]
    fn allocate_sequential() {
        let mut alloc = CacheMemoryAllocator::new(100);
        assert_eq!(alloc.allocate(30), 0);
        assert_eq!(alloc.allocate(30), 30);
        assert_eq!(alloc.allocate(30), 60);
        assert_eq!(alloc.allocate(20), -1); // only 10 left
        assert_eq!(alloc.allocate(10), 90);
    }

    #[test]
    fn free_and_reuse() {
        let mut alloc = CacheMemoryAllocator::new(100);
        assert_eq!(alloc.allocate(50), 0);
        assert_eq!(alloc.allocate(50), 50);
        assert_eq!(alloc.allocate(1), -1);
        alloc.free(0, 50);
        assert_eq!(alloc.allocate(50), 0);
    }

    #[test]
    fn coalesce_adjacent_free() {
        let mut alloc = CacheMemoryAllocator::new(100);
        let a = alloc.allocate(25);
        let b = alloc.allocate(25);
        let c = alloc.allocate(25);
        let _d = alloc.allocate(25);

        // Free b, then a -- should coalesce.
        alloc.free(b, 25);
        alloc.free(a, 25);
        // Now 50 bytes free at offset 0.
        assert_eq!(alloc.allocate(50), 0);

        // Free c (25 bytes at offset 50).
        alloc.free(c, 25);
        assert_eq!(alloc.allocate(25), 50);
    }

    #[test]
    fn coalesce_three_blocks() {
        let mut alloc = CacheMemoryAllocator::new(90);
        let a = alloc.allocate(30);
        let b = alloc.allocate(30);
        let c = alloc.allocate(30);
        assert_eq!(a, 0);
        assert_eq!(b, 30);
        assert_eq!(c, 60);

        // Free in order: middle, left, right.
        alloc.free(b, 30);
        alloc.free(a, 30);
        alloc.free(c, 30);

        // All 90 bytes should be one block.
        assert_eq!(alloc.allocate(90), 0);
    }
}
