// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

use std::sync::Arc;

use parking_lot::Mutex;

use super::{
    GpuChannelComputeState, GpuChannelGraphicsState, GpuChannelPoolState, ResourceCounts,
    ShaderSpecializationState, TransformFeedbackDescriptor,
};

/// State used by the GPU accessor for shader translation.
#[derive(Debug, Clone)]
pub struct GpuAccessorState {
    /// Maximum ID that a sampler pool entry may have.
    pub sampler_pool_maximum_id: i32,
    /// GPU texture pool state.
    pub pool_state: GpuChannelPoolState,
    /// GPU compute state (for compute shaders).
    pub compute_state: GpuChannelComputeState,
    /// GPU graphics state (for vertex/tess/geometry/fragment shaders).
    pub graphics_state: GpuChannelGraphicsState,
    /// Shader specialization state (shared by all stages).
    ///
    /// Uses `Arc<Mutex<>>` for interior mutability since the `GpuAccessor` trait
    /// methods take `&self` but need to record specialization data.
    pub specialization_state: Option<Arc<Mutex<ShaderSpecializationState>>>,
    /// Transform feedback descriptors (if used).
    pub transform_feedback_descriptors: Option<Vec<TransformFeedbackDescriptor>>,
    /// Shader resource counts (shared by all stages).
    pub resource_counts: ResourceCounts,
    /// Optional snapshot of the Ampere (`NVC797`) hardware root table (`c[24..31]`)
    /// for shaders that read texture handles or descriptors from slot 24.
    pub ampere_root_table: Option<Arc<[u8; crate::constants::AMPERE_ROOT_TABLE_BYTES]>>,
}

impl GpuAccessorState {
    /// Creates a new GPU accessor state.
    #[must_use]
    pub fn new(
        sampler_pool_maximum_id: i32,
        pool_state: GpuChannelPoolState,
        compute_state: GpuChannelComputeState,
        graphics_state: GpuChannelGraphicsState,
        specialization_state: Option<Arc<Mutex<ShaderSpecializationState>>>,
        transform_feedback_descriptors: Option<Vec<TransformFeedbackDescriptor>>,
    ) -> Self {
        Self {
            sampler_pool_maximum_id,
            pool_state,
            compute_state,
            graphics_state,
            specialization_state,
            transform_feedback_descriptors,
            resource_counts: ResourceCounts::default(),
            ampere_root_table: None,
        }
    }
}
