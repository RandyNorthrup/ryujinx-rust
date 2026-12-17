// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Title update metadata.

use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Metadata tracking available and selected title updates for a game.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct TitleUpdateMetadata {
    /// Index of the currently selected update (0 = base game).
    pub selected: usize,
    /// Paths to available update files.
    pub paths: Vec<PathBuf>,
}
