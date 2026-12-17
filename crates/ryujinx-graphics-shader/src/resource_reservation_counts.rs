// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Resource reservation counts for shader compilation.
//!
//! Thin wrapper around [`ResourceReservations`] exposing only the 4 reserved
//! binding counts needed by the GPU layer for binding allocation.

use crate::translation::resource_reservations::ResourceReservations;

/// Pre-computed reservation counts for constant buffers, storage buffers,
/// textures, and images used by built-in features (TFE, vertex-as-compute).
#[derive(Debug, Clone, Copy)]
// Every field is a "reserved" binding count; the shared prefix is intentional.
#[allow(clippy::struct_field_names)]
pub struct ResourceReservationCounts {
    /// Number of reserved constant buffer bindings.
    pub reserved_constant_buffers: i32,
    /// Number of reserved storage buffer bindings.
    pub reserved_storage_buffers: i32,
    /// Number of reserved texture bindings.
    pub reserved_textures: i32,
    /// Number of reserved image bindings.
    pub reserved_images: i32,
}

impl ResourceReservationCounts {
    /// Creates reservation counts for the given feature flags.
    #[must_use]
    pub fn new(is_transform_feedback_emulated: bool, vertex_as_compute: bool) -> Self {
        let reservations =
            ResourceReservations::new(is_transform_feedback_emulated, vertex_as_compute);

        Self {
            reserved_constant_buffers: reservations.reserved_constant_buffers,
            reserved_storage_buffers: reservations.reserved_storage_buffers,
            reserved_textures: reservations.reserved_textures,
            reserved_images: reservations.reserved_images,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_features_has_one_reserved_cb() {
        let counts = ResourceReservationCounts::new(false, false);
        assert_eq!(counts.reserved_constant_buffers, 1);
        assert_eq!(counts.reserved_storage_buffers, 0);
        assert_eq!(counts.reserved_textures, 0);
        assert_eq!(counts.reserved_images, 0);
    }

    #[test]
    fn tfe_reserves_storage_buffers() {
        let counts = ResourceReservationCounts::new(true, false);
        assert!(counts.reserved_storage_buffers > 0);
    }

    #[test]
    fn vertex_as_compute_reserves_textures() {
        let counts = ResourceReservationCounts::new(false, true);
        assert!(counts.reserved_textures > 0);
    }
}
