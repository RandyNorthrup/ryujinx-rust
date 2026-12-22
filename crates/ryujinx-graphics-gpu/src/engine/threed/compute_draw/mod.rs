// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Vertex, tessellation and geometry as compute shader draw support.

mod ampere_mesh_draw;
mod vertex_info_buffer_updater;
mod vtg_as_compute;
mod vtg_as_compute_context;
mod vtg_as_compute_state;

pub use ampere_mesh_draw::AmpereMeshDraw;
pub use vertex_info_buffer_updater::VertexInfoBufferUpdater;
pub use vtg_as_compute::VtgAsCompute;
pub use vtg_as_compute_context::{VtgAsComputeContext, get_primitives_count};
pub use vtg_as_compute_state::{ForcedDirtyState, VtgAsComputeState};
