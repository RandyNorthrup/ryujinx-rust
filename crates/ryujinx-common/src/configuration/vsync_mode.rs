// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! V-Sync mode.

use serde::{Deserialize, Serialize};

/// Vertical synchronization mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum VSyncMode {
    /// Match the Switch's native refresh rate (default).
    #[default]
    Switch,
    /// No V-Sync limit.
    Unbounded,
    /// Custom refresh rate.
    Custom,
}
