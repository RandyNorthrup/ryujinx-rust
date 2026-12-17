// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! I/O variable usage tracking across shader stages.

use super::feature_flags::FeatureFlags;

/// Tracks which I/O features and clip distances a shader program uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IoUsage {
    used_features: FeatureFlags,
    /// Bitmask of clip distances written by the shader.
    pub clip_distances_written: u8,
    /// Bitmask of user-defined I/O attributes used.
    pub user_defined_map: i32,
}

impl IoUsage {
    /// Creates a new I/O usage record.
    #[must_use]
    pub const fn new(
        used_features: FeatureFlags,
        clip_distances_written: u8,
        user_defined_map: i32,
    ) -> Self {
        Self {
            used_features,
            clip_distances_written,
            user_defined_map,
        }
    }

    /// Whether the shader writes the render-target layer.
    #[must_use]
    pub const fn uses_rt_layer(self) -> bool {
        self.used_features.contains(FeatureFlags::RT_LAYER)
    }

    /// Whether the shader uses the viewport index.
    #[must_use]
    pub const fn uses_viewport_index(self) -> bool {
        self.used_features.contains(FeatureFlags::VIEWPORT_INDEX)
    }

    /// Whether the shader uses the viewport mask.
    #[must_use]
    pub const fn uses_viewport_mask(self) -> bool {
        self.used_features.contains(FeatureFlags::VIEWPORT_MASK)
    }

    /// Combines two usage records (OR of all fields).
    #[must_use]
    pub const fn combine(self, other: Self) -> Self {
        Self {
            used_features: self.used_features.union(other.used_features),
            clip_distances_written: self.clip_distances_written | other.clip_distances_written,
            user_defined_map: self.user_defined_map | other.user_defined_map,
        }
    }
}
