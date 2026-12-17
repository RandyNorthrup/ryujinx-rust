// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Enumerations for memory permissions, allocation flags, and mapping flags.
//!
//! Corresponds to C# `Ryujinx.Memory.MemoryPermission`,
//! `MemoryAllocationFlags`, and `MemoryMapFlags`.

use bitflags::bitflags;

bitflags! {
    /// Memory access permission flags.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct MemoryPermission: u8 {
        /// No access allowed.
        const NONE = 0;
        /// Read access.
        const READ = 1;
        /// Write access.
        const WRITE = 2;
        /// Execute access.
        const EXECUTE = 4;
        /// Read and write access.
        const READ_WRITE = Self::READ.bits() | Self::WRITE.bits();
        /// Read and execute access.
        const READ_EXECUTE = Self::READ.bits() | Self::EXECUTE.bits();
        /// Full access.
        const READ_WRITE_EXECUTE = Self::READ.bits() | Self::WRITE.bits() | Self::EXECUTE.bits();
        /// Invalid / sentinel value.
        const INVALID = 255;
    }
}

bitflags! {
    /// Flags controlling memory allocation behavior.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct MemoryAllocationFlags: u32 {
        /// No special flags.
        const NONE = 0;
        /// Reserve address space without committing physical pages.
        const RESERVE = 1;
        /// Enable memory tracking for dirty detection.
        const TRACKED = 1 << 1;
        /// Allow the block to be mirrored (aliased).
        const MIRRORABLE = 1 << 2;
        /// Enable view-compatible placeholders (Windows).
        const VIEW_COMPATIBLE = 1 << 3;
        /// Do not map physical pages on creation.
        const NO_MAP = 1 << 4;
        /// Allocate for JIT code execution.
        const JIT = 1 << 5;
    }
}

bitflags! {
    /// Flags for memory mapping operations.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct MemoryMapFlags: u32 {
        /// No special flags.
        const NONE = 0;
        /// Use private (copy-on-write) mapping.
        const PRIVATE = 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn permission_combos() {
        let rw = MemoryPermission::READ | MemoryPermission::WRITE;
        assert_eq!(rw, MemoryPermission::READ_WRITE);
        assert!(rw.contains(MemoryPermission::READ));
        assert!(rw.contains(MemoryPermission::WRITE));
        assert!(!rw.contains(MemoryPermission::EXECUTE));
    }

    #[test]
    fn allocation_flags_combine() {
        let flags = MemoryAllocationFlags::RESERVE | MemoryAllocationFlags::JIT;
        assert!(flags.contains(MemoryAllocationFlags::RESERVE));
        assert!(flags.contains(MemoryAllocationFlags::JIT));
        assert!(!flags.contains(MemoryAllocationFlags::TRACKED));
    }

    #[test]
    fn map_flags() {
        let flags = MemoryMapFlags::PRIVATE;
        assert!(flags.contains(MemoryMapFlags::PRIVATE));
    }

    #[test]
    fn permission_invalid() {
        let perm = MemoryPermission::INVALID;
        assert_eq!(perm.bits(), 255);
        assert!(perm.contains(MemoryPermission::READ));
        assert!(perm.contains(MemoryPermission::WRITE));
        assert!(perm.contains(MemoryPermission::EXECUTE));
    }

    #[test]
    fn permission_none_is_empty() {
        let perm = MemoryPermission::NONE;
        assert!(perm.is_empty());
        assert!(!perm.contains(MemoryPermission::READ));
    }

    #[test]
    fn permission_read_execute() {
        let perm = MemoryPermission::READ_EXECUTE;
        assert!(perm.contains(MemoryPermission::READ));
        assert!(perm.contains(MemoryPermission::EXECUTE));
        assert!(!perm.contains(MemoryPermission::WRITE));
    }

    #[test]
    fn permission_read_write_execute() {
        let rwx = MemoryPermission::READ_WRITE_EXECUTE;
        assert!(rwx.contains(MemoryPermission::READ));
        assert!(rwx.contains(MemoryPermission::WRITE));
        assert!(rwx.contains(MemoryPermission::EXECUTE));
    }

    #[test]
    fn allocation_flags_all_bits() {
        let all = MemoryAllocationFlags::RESERVE
            | MemoryAllocationFlags::TRACKED
            | MemoryAllocationFlags::MIRRORABLE
            | MemoryAllocationFlags::VIEW_COMPATIBLE
            | MemoryAllocationFlags::NO_MAP
            | MemoryAllocationFlags::JIT;
        assert!(all.contains(MemoryAllocationFlags::TRACKED));
        assert!(all.contains(MemoryAllocationFlags::MIRRORABLE));
        assert!(all.contains(MemoryAllocationFlags::VIEW_COMPATIBLE));
        assert!(all.contains(MemoryAllocationFlags::NO_MAP));
    }

    #[test]
    fn permission_debug_format() {
        let perm = MemoryPermission::READ_WRITE;
        let dbg = format!("{perm:?}");
        assert!(dbg.contains("READ"));
        assert!(dbg.contains("WRITE"));
    }
}
