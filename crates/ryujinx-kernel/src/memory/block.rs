// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! A contiguous run of pages sharing one state/permission/attribute. Mirrors C#
//! `KMemoryBlock`.

use super::{KMemoryInfo, KMemoryPermission, MemoryAttribute, MemoryState, PAGE_SIZE};

/// One node of the per-process memory map: a contiguous, page-aligned region
/// with a single state, permission, and attribute.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KMemoryBlock {
    /// Start address (page-aligned).
    pub base_address: u64,
    /// Number of pages in the block.
    pub pages_count: u64,
    /// Memory state.
    pub state: MemoryState,
    /// Access permission.
    pub permission: KMemoryPermission,
    /// Transient attributes.
    pub attribute: MemoryAttribute,
    /// Permission to restore when an IPC mapping is removed.
    pub source_permission: KMemoryPermission,
    /// Active IPC mapping count.
    pub ipc_ref_count: i32,
    /// Active device mapping count.
    pub device_ref_count: i32,
}

impl KMemoryBlock {
    /// Creates a block of `pages_count` pages at `base_address`.
    #[must_use]
    pub const fn new(
        base_address: u64,
        pages_count: u64,
        state: MemoryState,
        permission: KMemoryPermission,
        attribute: MemoryAttribute,
    ) -> Self {
        Self {
            base_address,
            pages_count,
            state,
            permission,
            attribute,
            source_permission: KMemoryPermission::NONE,
            ipc_ref_count: 0,
            device_ref_count: 0,
        }
    }

    /// Size of the block in bytes.
    #[must_use]
    pub const fn size(&self) -> u64 {
        self.pages_count * PAGE_SIZE
    }

    /// One-past-the-end address of the block.
    #[must_use]
    pub const fn end_address(&self) -> u64 {
        self.base_address + self.pages_count * PAGE_SIZE
    }

    /// Sets the block's state/permission/attribute. The IPC and device mapping
    /// attribute bits are preserved (the C# `SetState` semantics).
    pub fn set_state(
        &mut self,
        permission: KMemoryPermission,
        state: MemoryState,
        attribute: MemoryAttribute,
    ) {
        self.permission = permission;
        self.state = state;
        self.attribute &= MemoryAttribute::IPC_AND_DEVICE_MAPPED;
        self.attribute |= attribute;
    }

    /// Grows the block by `pages` pages (used when coalescing with a neighbor).
    pub const fn add_pages(&mut self, pages: u64) {
        self.pages_count += pages;
    }

    /// Splits this block at `address`: `self` keeps the right part
    /// `[address, end)` and the returned block is the left part
    /// `[base, address)`. `address` must lie strictly inside the block.
    #[must_use]
    pub const fn split_right_at_address(&mut self, address: u64) -> Self {
        let left_address = self.base_address;
        let left_pages_count = (address - left_address) / PAGE_SIZE;

        self.base_address = address;
        self.pages_count -= left_pages_count;

        Self {
            base_address: left_address,
            pages_count: left_pages_count,
            state: self.state,
            permission: self.permission,
            attribute: self.attribute,
            source_permission: self.source_permission,
            ipc_ref_count: self.ipc_ref_count,
            device_ref_count: self.device_ref_count,
        }
    }

    /// Applies an IPC mapping to this block, recording the source permission so
    /// it can be restored later. Mirrors C# `SetIpcMappingPermission`.
    pub fn set_ipc_mapping_permission(&mut self, new_permission: KMemoryPermission) {
        let old_ipc_ref_count = self.ipc_ref_count;
        self.ipc_ref_count += 1;

        if old_ipc_ref_count == 0 {
            self.source_permission = self.permission;
            self.permission &= !KMemoryPermission::READ_AND_WRITE;
            self.permission |= KMemoryPermission::READ_AND_WRITE & new_permission;
        }

        self.attribute |= MemoryAttribute::IPC_MAPPED;
    }

    /// Removes an IPC mapping, restoring the source permission when the last one
    /// is removed. Mirrors C# `RestoreIpcMappingPermission`.
    pub fn restore_ipc_mapping_permission(&mut self) {
        self.ipc_ref_count -= 1;

        if self.ipc_ref_count == 0 {
            self.permission = self.source_permission;
            self.source_permission = KMemoryPermission::NONE;
            self.attribute &= !MemoryAttribute::IPC_MAPPED;
        }
    }

    /// Returns `true` if `other` has identical state for coalescing purposes.
    #[must_use]
    pub fn state_equals(&self, other: &Self) -> bool {
        self.state == other.state
            && self.permission == other.permission
            && self.attribute == other.attribute
            && self.source_permission == other.source_permission
            && self.device_ref_count == other.device_ref_count
            && self.ipc_ref_count == other.ipc_ref_count
    }

    /// Produces an immutable snapshot of this block.
    #[must_use]
    pub const fn get_info(&self) -> KMemoryInfo {
        KMemoryInfo {
            address: self.base_address,
            size: self.pages_count * PAGE_SIZE,
            state: self.state,
            permission: self.permission,
            attribute: self.attribute,
            source_permission: self.source_permission,
            ipc_ref_count: self.ipc_ref_count,
            device_ref_count: self.device_ref_count,
        }
    }
}
