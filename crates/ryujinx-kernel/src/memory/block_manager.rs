// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The per-process memory map: a sorted, gapless run of [`KMemoryBlock`]s
//! covering the whole address space. Mirrors C# `KMemoryBlockManager`.
//!
//! Uses a [`BTreeMap`] keyed by base address so lookups, boundary splits, and
//! local coalescing all stay `O(log N)` even when virtual-memory-heavy engines
//! (such as UE5 `FMallocBinned2`) fragment the alias space into tens of
//! thousands of non-contiguous 4 KiB blocks.

use std::collections::BTreeMap;
use std::ops::Bound;

use super::{KMemoryBlock, KMemoryPermission, MemoryAttribute, MemoryState, PAGE_SIZE};

/// Tracks the state of every page in a process address space as a set of
/// contiguous blocks.
#[derive(Debug, Clone)]
pub struct KMemoryBlockManager {
    blocks: BTreeMap<u64, KMemoryBlock>,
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
        let mut blocks = BTreeMap::new();
        blocks.insert(addr_space_start, block);
        Self {
            blocks,
            addr_space_start,
            addr_space_end,
        }
    }

    /// Number of blocks currently in the map.
    #[must_use]
    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }

    /// Iterator over the blocks in ascending address order.
    pub fn blocks(&self) -> std::collections::btree_map::Values<'_, u64, KMemoryBlock> {
        self.blocks.values()
    }

    /// Finds the block containing `address`, or `None` if out of range.
    #[must_use]
    pub fn find_block(&self, address: u64) -> Option<&KMemoryBlock> {
        if address < self.addr_space_start || address >= self.addr_space_end {
            return None;
        }
        let (_, block) = self.blocks.range(..=address).next_back()?;
        (address < block.end_address()).then_some(block)
    }

    /// Calls `f(seg_start, seg_end, block)` for each block intersecting
    /// `[address, end_address)` in ascending address order using a single
    /// `BTreeMap` seek and linear cursor iteration. Stops early if `f` returns
    /// `false`.
    pub fn for_each_block_in(
        &self,
        address: u64,
        end_address: u64,
        mut f: impl FnMut(u64, u64, &KMemoryBlock) -> bool,
    ) {
        if address >= end_address
            || address < self.addr_space_start
            || end_address > self.addr_space_end
        {
            return;
        }
        let Some((&first_key, _)) = self.blocks.range(..=address).next_back() else {
            return;
        };
        for (_, block) in self.blocks.range(first_key..end_address) {
            let seg_start = block.base_address.max(address);
            let seg_end = block.end_address().min(end_address);
            if seg_start < seg_end && !f(seg_start, seg_end, block) {
                break;
            }
        }
    }

    /// Splits the block covering `address` so a block boundary falls on `address`.
    ///
    /// Mutates the existing left half's `pages_count` in place and inserts only
    /// the right half (1 `BTreeMap::insert` instead of `remove` + `2x insert`).
    fn split_at_address(&mut self, address: u64) {
        if address <= self.addr_space_start || address >= self.addr_space_end {
            return;
        }
        let right = {
            let Some((&key, block)) = self.blocks.range_mut(..=address).next_back() else {
                return;
            };
            if key >= address || address >= block.end_address() {
                return;
            }
            let left_pages = (address - block.base_address) / PAGE_SIZE;
            let right_pages = block.pages_count - left_pages;
            block.pages_count = left_pages;
            KMemoryBlock {
                base_address: address,
                pages_count: right_pages,
                state: block.state,
                permission: block.permission,
                attribute: block.attribute,
                source_permission: block.source_permission,
                ipc_ref_count: block.ipc_ref_count,
                device_ref_count: block.device_ref_count,
            }
        };
        self.blocks.insert(right.base_address, right);
    }

    /// Applies `mutate` to every block in `[base_address, base_address + pages)`,
    /// splitting at the boundaries first and coalescing adjacent blocks afterwards.
    ///
    /// # Panics
    ///
    /// Panics if the internal block map violates its invariant during adjacent
    /// block coalescing.
    pub fn insert_block_with(
        &mut self,
        base_address: u64,
        pages_count: u64,
        mut mutate: impl FnMut(&mut KMemoryBlock),
    ) {
        if pages_count == 0 {
            return;
        }
        let end_address = base_address + pages_count * PAGE_SIZE;

        self.split_at_address(base_address);
        self.split_at_address(end_address);

        for (_, block) in self.blocks.range_mut(base_address..end_address) {
            mutate(block);
        }

        // Coalesce only across `[prev(base_address) ..= next(end_address)]` —
        // blocks outside that neighborhood were not mutated and already satisfy
        // the invariant.
        let mut cur_key = self
            .blocks
            .range(..base_address)
            .next_back()
            .map_or(base_address, |(&k, _)| k);
        while cur_key < end_address {
            let Some(next_key) = self
                .blocks
                .range((Bound::Excluded(cur_key), Bound::Unbounded))
                .next()
                .map(|(&k, _)| k)
            else {
                break;
            };
            let can_merge = self.blocks[&cur_key].state_equals(&self.blocks[&next_key]);
            if can_merge {
                let next_pages = self
                    .blocks
                    .remove(&next_key)
                    .expect("next block exists")
                    .pages_count;
                self.blocks
                    .get_mut(&cur_key)
                    .expect("cur block exists")
                    .add_pages(next_pages);
            } else {
                cur_key = next_key;
            }
        }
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

    /// Checks the map invariant: blocks are non-empty, contiguous, and exactly
    /// tile the address space.
    #[must_use]
    pub fn is_consistent(&self) -> bool {
        let mut expected = self.addr_space_start;
        for (&key, block) in &self.blocks {
            if key != block.base_address || block.base_address != expected || block.pages_count == 0
            {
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

    #[test]
    fn btree_handles_heavy_fragmentation_and_full_coalesce() {
        let end = 100_000 * PAGE_SIZE;
        let mut mgr = KMemoryBlockManager::new(0, end);
        // Map every other page (20,000 non-contiguous 4 KiB blocks).
        for i in 0..20_000u64 {
            mgr.set_block_state(
                (i * 2) * PAGE_SIZE,
                1,
                KMemoryPermission::READ_AND_WRITE,
                MemoryState::HEAP,
                MemoryAttribute::NONE,
            );
        }
        assert_eq!(mgr.block_count(), 40_000);
        assert!(mgr.is_consistent());
        // Fill all alternating gaps; everything must coalesce to 2 blocks (HEAP + trailing UNMAPPED).
        for i in 0..20_000u64 {
            mgr.set_block_state(
                (i * 2 + 1) * PAGE_SIZE,
                1,
                KMemoryPermission::READ_AND_WRITE,
                MemoryState::HEAP,
                MemoryAttribute::NONE,
            );
        }
        assert_eq!(mgr.block_count(), 2);
        assert_eq!(mgr.find_block(0).unwrap().pages_count, 40_000);
        assert!(mgr.is_consistent());
    }

    #[test]
    fn split_at_address_in_place_preserves_metadata_and_boundaries() {
        let mut mgr = KMemoryBlockManager::new(START, END);
        mgr.insert_block_with(0x2000, 6, |block| {
            block.set_state(
                KMemoryPermission::READ_AND_WRITE,
                MemoryState::NORMAL,
                MemoryAttribute::DEVICE_MAPPED,
            );
            block.set_ipc_mapping_permission(KMemoryPermission::READ);
            block.device_ref_count = 3;
        });
        assert_eq!(mgr.block_count(), 3);

        // Splitting at address-space bounds or an existing block boundary is a no-op.
        mgr.split_at_address(START);
        mgr.split_at_address(END);
        mgr.split_at_address(0x2000);
        mgr.split_at_address(0x8000);
        assert_eq!(mgr.block_count(), 3);

        // Split strictly inside `[0x2000, 0x8000)` at `0x4000` (2 left + 4 right pages).
        let mut expected_right = mgr.find_block(0x2000).unwrap().clone();
        let expected_left = expected_right.split_right_at_address(0x4000);

        mgr.split_at_address(0x4000);
        assert_eq!(mgr.block_count(), 4);
        assert!(mgr.is_consistent());

        let left = mgr.find_block(0x2000).unwrap();
        let right = mgr.find_block(0x4000).unwrap();
        assert_eq!(*left, expected_left);
        assert_eq!(*right, expected_right);
        assert_eq!(mgr.find_block(0x3FFF), Some(left));
        assert_eq!(mgr.find_block(0x7FFF), Some(right));
    }
}
