// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Process lifecycle state. Mirrors C# `ProcessState`.

/// The lifecycle state of a [`super::KProcess`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProcessState {
    /// Created but not yet attached or started.
    Created = 0,
    /// Created and attached to a debugger.
    CreatedAttached = 1,
    /// Running.
    Started = 2,
    /// Crashed.
    Crashed = 3,
    /// Attached to a debugger.
    Attached = 4,
    /// Exiting (threads winding down).
    Exiting = 5,
    /// Fully exited.
    Exited = 6,
    /// Suspended by a debugger.
    DebugSuspended = 7,
}
