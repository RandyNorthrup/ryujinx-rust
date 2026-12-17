// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Memory manager mode selection.

use serde::{Deserialize, Serialize};

/// How guest memory is managed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum MemoryManagerMode {
    /// Software page table (safest, slowest).
    SoftwarePageTable,
    /// Host-mapped with bounds checking (default).
    #[default]
    HostMapped,
    /// Host-mapped without bounds checking (fastest, unsafe).
    HostMappedUnsafe,
}
