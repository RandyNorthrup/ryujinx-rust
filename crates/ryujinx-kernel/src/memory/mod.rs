// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Kernel virtual-memory bookkeeping (M5.1).
//!
//! These types track, per process, the state/permission/attribute of every page
//! of the address space -- the data model the page table and SVC memory queries
//! operate on. Corresponds to the state-tracking half of C#
//! `Ryujinx.HLE.HOS.Kernel.Memory` (`KMemoryBlock(Manager)`, `KMemoryInfo`,
//! `MemoryState`, `KMemoryPermission`, `MemoryAttribute`).

pub mod address_space;
pub mod attribute;
pub mod block;
pub mod block_manager;
pub mod dram;
pub mod info;
pub mod memory_manager;
pub mod page_bitmap;
pub mod page_heap;
pub mod page_list;
pub mod page_table;
pub mod permission;
pub mod region_manager;
pub mod shared_memory;
pub mod slab_heap;
pub mod state;

pub use address_space::{
    AddressSpaceConfig, AddressSpaceLayout, AddressSpaceType, PROGRAM_ADDRESS_SPACE_END,
    PROGRAM_CODE_BASE, create_user_address_space, program_address_space_layout,
    program_address_space_layout_32, program_address_space_layout_64_deprecated,
    program_address_space_layout_64_deprecated_with_dram, program_address_space_layout_switch2,
    program_address_space_layout_with_dram,
};
pub use attribute::MemoryAttribute;
pub use block::KMemoryBlock;
pub use block_manager::KMemoryBlockManager;
pub use dram::{MemoryFillValue, MemoryRegion};
pub use info::KMemoryInfo;
pub use memory_manager::KMemoryManager;
pub use page_bitmap::KPageBitmap;
pub use page_heap::KPageHeap;
pub use page_list::{KPageList, KPageNode};
pub use page_table::{KPageTable, NullBackend, PageTableBackend};
pub use permission::KMemoryPermission;
pub use region_manager::KMemoryRegionManager;
pub use shared_memory::{KCodeMemory, KSharedMemory, KTransferMemory};
pub use slab_heap::KSlabHeap;
pub use state::MemoryState;

/// Kernel page size (4 KiB). Mirrors C# `KPageTableBase.PageSize`.
pub const PAGE_SIZE: u64 = 0x1000;
