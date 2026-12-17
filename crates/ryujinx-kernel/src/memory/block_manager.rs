// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The per-process memory map: a sorted, gapless run of [`KMemoryBlock`]s
//! covering the whole address space. Mirrors C# `KMemoryBlockManager`.
//!
//! C# uses an intrusive red-black tree keyed by base address; this port keeps a
//! `Vec` sorted by base address. Lookups are a binary search; a state change
//! over a range splits the blocks at the range boundaries, mutates the covered
//! blocks, then coalesces neighbours with identical state.

use super::{KMemoryBlock, KMemoryPermission, MemoryAttribute, MemoryState, PAGE_SIZE};

/// Tracks the state of every page in a process address space as a set of
/// contiguous blocks.
#[derive(Debug, Clone)]
pub struct KMemoryBlockManager {
    blocks: Vec<KMemoryBlock>,
    addr_space_start: u64,
    addr_space_end: u64,
}

impl KMemoryBlockManager {
    /// Creates a manager covering `[addr_space_start, addr_space_end)` with a
    /// single unmapped block. Both bounds must be page-aligned.
    #[must_use]
    pub fn new(addr_space_start: u64, addr_space_end: u64) -> Self {
        let pages_count = (addr_space_end - addr_space_start) / PAGE_SIZE;
        let block = KMemoryBlock::new(
            addr_space_start,
            pages_count,
            MemoryState::UNMAPPED,
            KMemoryPermission::NONE,
            MemoryAttribute::NONE,
        );
        Self {
            blocks: vec![block],
            addr_space_start,
            addr_space_end,
        }
    }

    /// Number of blocks currently in the map.
    #[must_use]
    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }

    /// The blocks, in ascending address order.
    #[must_use]
    pub fn blocks(&self) -> &[KMemoryBlock] {
        &self.blocks
    }

    /// Finds the block containing `address`, or `None` if out of range.
    #[must_use]
    pub fn find_block(&self, address: u64) -> Option<&KMemoryBlock> {
        self.find_block_index(address).map(|i| &self.blocks[i])
    }

    fn find_block_index(&self, address: u64) -> Option<usize> {
        if address < self.addr_space_start || address >= self.addr_space_end {
            return None;
        }
        // First block whose base is strictly greater than `address`; the
        // containing block is the one before it.
        let after = self.blocks.partition_point(|b| b.base_address <= address);
        let index = after.checked_sub(1)?;
        if address < self.blocks[index].end_address() {
            Some(index)
        } else {
            None
        }
    }

    /// Splits the block at `index` so a boundary falls on `address`.
    fn split_at(&mut self, index: usize, address: u64) {
        let left = self.blocks[index].split_right_at_address(address);
        self.blocks.insert(index, left);
    }

    /// Applies `mutate` to every block in `[base_address, base_address + pages)`,
    /// splitting at the boundaries first and coalescing afterwards.
    pub fn insert_block_with(
        &mut self,
        base_address: u64,
        pages_count: u64,
        mut mutate: impl FnMut(&mut KMemoryBlock),
    ) {
        let end_address = base_address + pages_count * PAGE_SIZE;

        if let Some(index) = self.find_block_index(base_address) {
            if self.blocks[index].base_address < base_address {
                self.split_at(index, base_address);
            }
        }
        if end_address < self.addr_space_end {
            if let Some(index) = self.find_block_index(end_address) {
                if self.blocks[index].base_address < end_address {
                    self.split_at(index, end_address);
                }
            }
        }

        for block in &mut self.blocks {
            if block.base_address >= base_address && block.end_address() <= end_address {
                mutate(block);
            }
        }

        self.coalesce();
    }

    /// Sets the state/permission/attribute of `[base_address, base_address + pages)`.
    pub fn set_block_state(
        &mut self,
        base_address: u64,
        pages_count: u64,
        permission: KMemoryPermission,
        state: MemoryState,
        attribute: MemoryAttribute,
    ) {
        self.insert_block_with(base_address, pages_count, |block| {
            block.set_state(permission, state, attribute);
        });
    }

    /// Merges adjacent blocks that share identical state.
    fn coalesce(&mut self) {
        let mut i = 0;
        while i + 1 < self.blocks.len() {
            if self.blocks[i].state_equals(&self.blocks[i + 1]) {
                let next_pages = self.blocks[i + 1].pages_count;
                self.blocks[i].add_pages(next_pages);
                self.blocks.remove(i + 1);
            } else {
                i += 1;
            }
        }
    }

    /// Checks the map invariant: blocks are non-empty, contiguous, and exactly
    /// tile the address space.
    #[must_use]
    pub fn is_consistent(&self) -> bool {
        let mut expected = self.addr_space_start;
        for block in &self.blocks {
            if block.base_address != expected || block.pages_count == 0 {
                return false;
            }
            expected = block.end_address();
        }
        expected == self.addr_space_end
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const START: u64 = 0;
    const END: u64 = 0x10_000; // 16 pages

    fn state_at(mgr: &KMemoryBlockManager, address: u64) -> MemoryState {
        mgr.find_block(address).unwrap().state
    }

    #[test]
    fn starts_as_one_unmapped_block() {
        let mgr = KMemoryBlockManager::new(START, END);
        assert_eq!(mgr.block_count(), 1);
        assert_eq!(state_at(&mgr, 0x5000), MemoryState::UNMAPPED);
        assert!(mgr.is_consistent());
        assert!(mgr.find_block(END).is_none());
    }

    #[test]
    fn setting_a_sub_range_splits_into_three() {
        let mut mgr = KMemoryBlockManager::new(START, END);
        mgr.set_block_state(
            0x2000,
            3,
            KMemoryPermission::READ_AND_WRITE,
            MemoryState::HEAP,
            MemoryAttribute::NONE,
        );
        assert_eq!(mgr.block_count(), 3);
        assert_eq!(state_at(&mgr, 0x1000), MemoryState::UNMAPPED);
        assert_eq!(state_at(&mgr, 0x3000), MemoryState::HEAP);
        assert_eq!(state_at(&mgr, 0x4FFF), MemoryState::HEAP);
        assert_eq!(state_at(&mgr, 0x5000), MemoryState::UNMAPPED);
        assert_eq!(
            mgr.find_block(0x3000).unwrap().permission,
            KMemoryPermission::READ_AND_WRITE
        );
        assert!(mgr.is_consistent());
    }

    #[test]
    fn adjacent_equal_state_coalesces() {
        let mut mgr = KMemoryBlockManager::new(START, END);
        mgr.set_block_state(
            0x2000,
            3,
            KMemoryPermission::READ_AND_WRITE,
            MemoryState::HEAP,
            MemoryAttribute::NONE,
        );
        // Map the immediately-following range with the same state.
        mgr.set_block_state(
            0x5000,
            2,
            KMemoryPermission::READ_AND_WRITE,
            MemoryState::HEAP,
            MemoryAttribute::NONE,
        );
        // [0x2000, 0x7000) should be a single Heap block again.
        assert_eq!(mgr.block_count(), 3); // unmapped | heap | unmapped
        let heap = mgr.find_block(0x2000).unwrap();
        assert_eq!(heap.base_address, 0x2000);
        assert_eq!(heap.end_address(), 0x7000);
        assert!(mgr.is_consistent());
    }

    #[test]
    fn remapping_back_to_unmapped_coalesces_to_one() {
        let mut mgr = KMemoryBlockManager::new(START, END);
        mgr.set_block_state(
            0x2000,
            5,
            KMemoryPermission::READ_AND_WRITE,
            MemoryState::HEAP,
            MemoryAttribute::NONE,
        );
        assert_eq!(mgr.block_count(), 3);
        mgr.set_block_state(
            0x2000,
            5,
            KMemoryPermission::NONE,
            MemoryState::UNMAPPED,
            MemoryAttribute::NONE,
        );
        assert_eq!(mgr.block_count(), 1);
        assert_eq!(state_at(&mgr, 0x3000), MemoryState::UNMAPPED);
        assert!(mgr.is_consistent());
    }

    #[test]
    fn setting_entire_space_is_one_block() {
        let mut mgr = KMemoryBlockManager::new(START, END);
        mgr.set_block_state(
            START,
            (END - START) / PAGE_SIZE,
            KMemoryPermission::READ,
            MemoryState::CODE_STATIC,
            MemoryAttribute::NONE,
        );
        assert_eq!(mgr.block_count(), 1);
        assert_eq!(state_at(&mgr, 0x8000), MemoryState::CODE_STATIC);
        assert!(mgr.is_consistent());
    }

    #[test]
    fn set_state_preserves_ipc_and_device_attribute_bits() {
        let mut mgr = KMemoryBlockManager::new(START, END);
        mgr.set_block_state(
            0x2000,
            2,
            KMemoryPermission::READ_AND_WRITE,
            MemoryState::NORMAL,
            MemoryAttribute::DEVICE_MAPPED,
        );
        // A subsequent SetState must keep the device-mapped bit.
        mgr.set_block_state(
            0x2000,
            2,
            KMemoryPermission::READ,
            MemoryState::NORMAL,
            MemoryAttribute::NONE,
        );
        let block = mgr.find_block(0x2000).unwrap();
        assert!(block.attribute.contains(MemoryAttribute::DEVICE_MAPPED));
        assert!(mgr.is_consistent());
    }
}
