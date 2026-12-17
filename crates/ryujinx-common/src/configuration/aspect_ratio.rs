// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Aspect ratio modes.

use serde::{Deserialize, Serialize};

/// Display aspect ratio setting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum AspectRatio {
    /// 4:3 (classic).
    Fixed4x3,
    /// 16:9 (standard widescreen).
    #[default]
    Fixed16x9,
    /// 16:10 (laptop widescreen).
    Fixed16x10,
    /// 21:9 (ultra-wide).
    Fixed21x9,
    /// 32:9 (super ultra-wide).
    Fixed32x9,
    /// Stretch to fill the window.
    Stretched,
}
