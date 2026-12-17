// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! MME shadow RAM control mode.

/// MME shadow RAM control mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum SetMmeShadowRamControlMode {
    /// Method tracking (writes update shadow RAM).
    MethodTrack = 0,
    /// Method tracking with filter.
    MethodTrackWithFilter = 1,
    /// Method passthrough (shadow RAM not updated).
    MethodPassthrough = 2,
    /// Method replay (reads from shadow RAM).
    MethodReplay = 3,
}

impl SetMmeShadowRamControlMode {
    /// Returns `true` if the mode is a tracking mode.
    #[must_use]
    pub const fn is_track(self) -> bool {
        matches!(self, Self::MethodTrack | Self::MethodTrackWithFilter)
    }

    /// Returns `true` if the mode is passthrough.
    #[must_use]
    pub const fn is_passthrough(self) -> bool {
        matches!(self, Self::MethodPassthrough)
    }

    /// Returns `true` if the mode is replay.
    #[must_use]
    pub const fn is_replay(self) -> bool {
        matches!(self, Self::MethodReplay)
    }
}
