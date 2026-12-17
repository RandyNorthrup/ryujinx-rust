// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

/// GPU texture pool state used by the GPU accessor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GpuChannelPoolState {
    /// GPU virtual address of the texture pool.
    pub texture_pool_gpu_va: u64,
    /// Maximum ID of the texture pool.
    pub texture_pool_maximum_id: i32,
    /// Constant buffer slot where texture handles are located.
    pub texture_buffer_index: i32,
}

impl GpuChannelPoolState {
    /// Creates a new GPU texture pool state.
    #[must_use]
    pub const fn new(
        texture_pool_gpu_va: u64,
        texture_pool_maximum_id: i32,
        texture_buffer_index: i32,
    ) -> Self {
        Self {
            texture_pool_gpu_va,
            texture_pool_maximum_id,
            texture_buffer_index,
        }
    }
}
