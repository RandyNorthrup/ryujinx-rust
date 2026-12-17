// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Memory manager type enum.
//!
//! Controls the code generated for memory accesses in the JIT.

/// Indicates the type of memory manager and the method it uses for
/// memory mapping and address translation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum MemoryManagerType {
    /// Complete software MMU -- read/write methods are always called.
    SoftwareMmu = 0,

    /// Software flat page table for address translation.
    SoftwarePageTable = 1,

    /// Host-managed mappings using hardware page tables.
    HostMapped = 2,

    /// Host-mapped without address masking (faster, less safe).
    HostMappedUnsafe = 3,

    /// Software page table, no invalid/non-contiguous access support.
    HostTracked = 4,

    /// Host-tracked without address masking.
    HostTrackedUnsafe = 5,
}

impl MemoryManagerType {
    /// Returns `true` if this is a host-mapped type.
    #[must_use]
    pub const fn is_host_mapped(self) -> bool {
        matches!(self, Self::HostMapped | Self::HostMappedUnsafe)
    }

    /// Returns `true` if this is a host-tracked type.
    #[must_use]
    pub const fn is_host_tracked(self) -> bool {
        matches!(self, Self::HostTracked | Self::HostTrackedUnsafe)
    }

    /// Returns `true` if this is host-mapped or host-tracked.
    #[must_use]
    pub const fn is_host_mapped_or_tracked(self) -> bool {
        self.is_host_mapped() || self.is_host_tracked()
    }
}
