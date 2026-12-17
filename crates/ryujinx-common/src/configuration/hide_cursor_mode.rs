// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Cursor hiding behaviour.

use serde::{Deserialize, Serialize};

/// When to hide the mouse cursor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum HideCursorMode {
    /// Never hide the cursor.
    Never,
    /// Hide when idle (default).
    #[default]
    OnIdle,
    /// Always hide the cursor.
    Always,
}
