// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Backend threading mode.

use serde::{Deserialize, Serialize};

/// GPU backend threading mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum BackendThreading {
    /// Let the emulator choose.
    #[default]
    Auto,
    /// Disable threaded backend.
    Off,
    /// Force threaded backend.
    On,
}
