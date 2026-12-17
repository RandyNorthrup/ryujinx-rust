// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! A snapshot description of a memory region, returned by queries. Mirrors C#
//! `KMemoryInfo`.

use super::{KMemoryPermission, MemoryAttribute, MemoryState};

/// An immutable description of a contiguous memory region's state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KMemoryInfo {
    /// Start address.
    pub address: u64,
    /// Size in bytes.
    pub size: u64,
    /// Memory state.
    pub state: MemoryState,
    /// Current access permission.
    pub permission: KMemoryPermission,
    /// Transient attributes.
    pub attribute: MemoryAttribute,
    /// Permission to restore after IPC mapping ends.
    pub source_permission: KMemoryPermission,
    /// Number of active IPC mappings.
    pub ipc_ref_count: i32,
    /// Number of active device mappings.
    pub device_ref_count: i32,
}
