// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Memory access permissions. Mirrors C# `KMemoryPermission`.

use bitflags::bitflags;

bitflags! {
    /// Access permissions for a kernel memory region.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct KMemoryPermission: u32 {
        /// No access.
        const NONE = 0;
        /// Readable.
        const READ = 1 << 0;
        /// Writable.
        const WRITE = 1 << 1;
        /// Executable.
        const EXECUTE = 1 << 2;
        /// "Don't care" -- permission is inherited/unchanged.
        const DONT_CARE = 1 << 28;

        /// Read + write.
        const READ_AND_WRITE = Self::READ.bits() | Self::WRITE.bits();
        /// Read + execute.
        const READ_AND_EXECUTE = Self::READ.bits() | Self::EXECUTE.bits();
        /// The user-settable bits (read/write/execute).
        const USER_MASK = Self::READ.bits() | Self::WRITE.bits() | Self::EXECUTE.bits();
    }
}
