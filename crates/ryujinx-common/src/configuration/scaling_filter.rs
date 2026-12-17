// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Scaling filter selection.

use serde::{Deserialize, Serialize};

/// Image upscaling / downscaling filter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum ScalingFilter {
    /// Bilinear interpolation (default).
    #[default]
    Bilinear,
    /// Nearest-neighbour (pixelated).
    Nearest,
    /// AMD `FidelityFX` Super Resolution.
    Fsr,
    /// Area-average downscale.
    Area,
}
