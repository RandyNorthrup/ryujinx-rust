// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

/// Compute shader channel state used by the GPU accessor.
#[derive(Debug, Clone, Copy)]
pub struct GpuChannelComputeState {
    /// Local group size X of the compute shader.
    pub local_size_x: i32,
    /// Local group size Y of the compute shader.
    pub local_size_y: i32,
    /// Local group size Z of the compute shader.
    pub local_size_z: i32,
    /// Local memory size of the compute shader.
    pub local_memory_size: i32,
    /// Shared memory size of the compute shader.
    pub shared_memory_size: i32,
    /// Indicates that any storage buffer use is unaligned.
    pub has_unaligned_storage_buffer: bool,
}

impl GpuChannelComputeState {
    /// Creates a new GPU compute state.
    #[must_use]
    pub const fn new(
        local_size_x: i32,
        local_size_y: i32,
        local_size_z: i32,
        local_memory_size: i32,
        shared_memory_size: i32,
        has_unaligned_storage_buffer: bool,
    ) -> Self {
        Self {
            local_size_x,
            local_size_y,
            local_size_z,
            local_memory_size,
            shared_memory_size,
            has_unaligned_storage_buffer,
        }
    }
}

impl Default for GpuChannelComputeState {
    fn default() -> Self {
        Self::new(1, 1, 1, 0, 0, false)
    }
}
