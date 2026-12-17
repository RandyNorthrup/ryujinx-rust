// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

bitflags::bitflags! {
    /// Modifier flags for creating host sync.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct HostSyncFlags: u32 {
        /// No flags.
        const NONE = 0;
        /// Sync is being created by a syncpoint.
        const SYNCPOINT = 1 << 0;
        /// Sync should signal as soon as possible.
        const STRICT = 1 << 1;
        /// Force sync creation even if no actions are eligible.
        const FORCE = 1 << 2;
        /// Strict syncpoint (combination).
        const STRICT_SYNCPOINT = Self::STRICT.bits() | Self::SYNCPOINT.bits();
    }
}
