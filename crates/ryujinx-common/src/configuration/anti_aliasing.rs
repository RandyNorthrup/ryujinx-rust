// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Anti-aliasing mode.

use serde::{Deserialize, Serialize};

/// Anti-aliasing technique to apply during rendering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum AntiAliasing {
    /// No anti-aliasing.
    #[default]
    None,
    /// Fast approximate anti-aliasing.
    Fxaa,
    /// Sub-pixel morphological anti-aliasing (low quality).
    SmaaLow,
    /// Sub-pixel morphological anti-aliasing (medium quality).
    SmaaMedium,
    /// Sub-pixel morphological anti-aliasing (high quality).
    SmaaHigh,
    /// Sub-pixel morphological anti-aliasing (ultra quality).
    SmaaUltra,
}
