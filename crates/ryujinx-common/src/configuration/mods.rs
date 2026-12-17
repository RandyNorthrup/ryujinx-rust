// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Game modification metadata.

use serde::{Deserialize, Serialize};

/// A single game modification entry.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Mod {
    /// Display name.
    pub name: String,
    /// File-system path to the mod directory.
    pub path: String,
    /// Whether the mod is currently enabled.
    pub enabled: bool,
}
