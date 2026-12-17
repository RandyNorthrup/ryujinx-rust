// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Graphics backend selection.

use serde::{Deserialize, Serialize};

/// Which GPU rendering API to use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum GraphicsBackend {
    /// Vulkan (default, best performance).
    #[default]
    Vulkan,
    /// OpenGL (compatibility fallback).
    OpenGl,
}
