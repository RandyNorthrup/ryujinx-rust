// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Physical DRAM layout constants and memory-pool enums. Mirrors C#
//! `DramMemoryMap`, `MemoryRegion`, and `MemoryFillValue`.

/// Physical DRAM layout (addresses are physical).
pub mod dram_map {
    /// Base physical address of DRAM.
    pub const DRAM_BASE: u64 = 0x8000_0000;
    /// Start of the kernel's reserved region.
    pub const KERNEL_RESERVE_BASE: u64 = DRAM_BASE + 0x60000;
    /// Start of the kernel slab-heap region.
    pub const SLAB_HEAP_BASE: u64 = KERNEL_RESERVE_BASE + 0x85000;
    /// Size of the kernel slab-heap region.
    pub const SLAB_HEAP_SIZE: u64 = 0xa2_1000;
    /// One-past-the-end of the kernel slab-heap region.
    pub const SLAB_HEAP_END: u64 = SLAB_HEAP_BASE + SLAB_HEAP_SIZE;

    /// Returns `true` if `address` lies in the application/heap pool (past the
    /// kernel slab heap).
    #[must_use]
    pub const fn is_heap_physical_address(address: u64) -> bool {
        address >= SLAB_HEAP_END
    }
}

/// A physical memory pool a region belongs to. Mirrors C# `MemoryRegion`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryRegion {
    /// Application memory.
    Application = 0,
    /// Applet memory.
    Applet = 1,
    /// Service memory.
    Service = 2,
    /// NV-services memory.
    NvServices = 3,
}

/// The byte value freshly mapped memory is filled with, by purpose. Mirrors C#
/// `MemoryFillValue`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryFillValue {
    /// Zero-filled.
    Zero = 0,
    /// Stack fill pattern.
    Stack = 0x58,
    /// IPC fill pattern.
    Ipc = 0x59,
    /// Heap fill pattern.
    Heap = 0x5A,
}
