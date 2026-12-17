// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

use std::sync::Arc;

use parking_lot::Mutex;
use ryujinx_graphics_shader::resource_reservation_counts::ResourceReservationCounts;

/// Inner counters shared across all stages of a single shader program.
#[derive(Debug, Default, Clone)]
pub struct ResourceCountsInner {
    /// Total uniform buffers used.
    pub uniform_buffers_count: i32,
    /// Total storage buffers used.
    pub storage_buffers_count: i32,
    /// Total textures used.
    pub textures_count: i32,
    /// Total images used.
    pub images_count: i32,
    /// Total extra sets used.
    pub sets_count: i32,
    /// Reserved constant buffer slots (e.g. `SupportBuffer` at binding 0).
    pub reserved_constant_buffers: i32,
    /// Reserved storage buffer slots (e.g. TFE / vertex-as-compute).
    pub reserved_storage_buffers: i32,
    /// Reserved texture slots.
    pub reserved_textures: i32,
    /// Reserved image slots.
    pub reserved_images: i32,
}

/// Shared resource counters and emulator reservation offsets for a shader
/// program (matches C# reference-type `ResourceCounts` shared across stages).
#[derive(Debug, Default, Clone)]
pub struct ResourceCounts {
    inner: Arc<Mutex<ResourceCountsInner>>,
}

impl ResourceCounts {
    /// Creates a fresh shared resource counter set.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Initializes reserved binding counts for emulator-used resources
    /// (`SupportBuffer`, TFE, vertex-as-compute), matching C#
    /// `GpuAccessorBase.InitializeReservedCounts`.
    pub fn initialize_reserved_counts(
        &self,
        supports_transform_feedback: bool,
        tf_enabled: bool,
        vertex_as_compute: bool,
    ) {
        let rrc = ResourceReservationCounts::new(
            !supports_transform_feedback && tf_enabled,
            vertex_as_compute,
        );
        let mut inner = self.inner.lock();
        inner.reserved_constant_buffers = rrc.reserved_constant_buffers;
        inner.reserved_storage_buffers = rrc.reserved_storage_buffers;
        inner.reserved_textures = rrc.reserved_textures;
        inner.reserved_images = rrc.reserved_images;
    }

    /// Locks the shared inner counters.
    pub fn lock(&self) -> parking_lot::MutexGuard<'_, ResourceCountsInner> {
        self.inner.lock()
    }
}
