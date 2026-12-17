// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Memory attributes (transient flags tracked per region). Mirrors C#
//! `MemoryAttribute`.

use bitflags::bitflags;

bitflags! {
    /// Per-region transient attributes (borrowing, IPC/device mapping, caching).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct MemoryAttribute: u8 {
        /// No attributes.
        const NONE = 0;
        /// Memory is borrowed (e.g. by a transfer memory object).
        const BORROWED = 1 << 0;
        /// Memory is mapped for IPC.
        const IPC_MAPPED = 1 << 1;
        /// Memory is mapped to a device (DMA).
        const DEVICE_MAPPED = 1 << 2;
        /// Memory is uncached.
        const UNCACHED = 1 << 3;
        /// Memory permission is locked and cannot be changed.
        const PERMISSION_LOCKED = 1 << 4;

        /// IPC + device mapped (preserved across `SetState`).
        const IPC_AND_DEVICE_MAPPED = Self::IPC_MAPPED.bits() | Self::DEVICE_MAPPED.bits();
        /// Borrowed + IPC mapped.
        const BORROWED_AND_IPC_MAPPED = Self::BORROWED.bits() | Self::IPC_MAPPED.bits();
        /// Device mapped + uncached.
        const DEVICE_MAPPED_AND_UNCACHED = Self::DEVICE_MAPPED.bits() | Self::UNCACHED.bits();
        /// All attribute bits.
        const MASK = 0xff;
    }
}
