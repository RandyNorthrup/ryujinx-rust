// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Conditional rendering enable state.

/// Conditional rendering enable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum ConditionalRenderEnabled {
    /// Conditional rendering disabled.
    False = 0,
    /// Conditional rendering enabled (GPU-evaluated).
    True = 1,
    /// Conditional rendering evaluated on host.
    Host = 2,
}
