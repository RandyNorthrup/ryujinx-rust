// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! 3D engine draw state.

use std::sync::Arc;

use ryujinx_graphics_gal::{PrimitiveTopology, Program};

use super::ib_streamer::IbStreamer;
use crate::shader::{AmpereMeshProgram, ShaderAsCompute};

/// Holds mutable draw state for the 3D engine.
pub struct DrawState {
    /// Index of the first index in the index buffer.
    pub first_index: i32,
    /// Number of indices to draw.
    pub index_count: i32,
    /// First vertex for non-indexed draws.
    pub draw_first_vertex: i32,
    /// Vertex count for non-indexed draws.
    pub draw_vertex_count: i32,
    /// Whether the current draw is indexed.
    pub draw_indexed: bool,
    /// Whether the current draw is indirect.
    pub draw_indirect: bool,
    /// Whether the draw reads state from the engine registers.
    pub draw_uses_engine_state: bool,
    /// Whether the vertex shader uses `gl_InstanceID`.
    pub vs_uses_instance_id: bool,
    /// Whether any vertex buffer is instanced.
    pub is_any_vb_instanced: bool,
    /// Primitive topology for the current draw.
    pub topology: PrimitiveTopology,
    /// Inline index buffer streamer.
    pub ib_streamer: IbStreamer,
    /// Vertex shader compiled as compute, if applicable.
    pub vertex_as_compute: Option<ShaderAsCompute>,
    /// Geometry shader compiled as compute, if applicable.
    pub geometry_as_compute: Option<ShaderAsCompute>,
    /// Ampere Task/Mesh compute-emulated pipeline, if active.
    pub ampere_mesh: Option<AmpereMeshProgram>,
    /// Passthrough vertex shader program.
    pub vertex_passthrough: Option<Arc<dyn Program>>,
    /// True when the active graphics shader is compiling asynchronously and this
    /// draw should be skipped until compilation completes.
    pub shader_compiling: bool,
}

impl DrawState {
    /// Creates a new draw state with default values.
    #[must_use]
    pub fn new() -> Self {
        Self {
            first_index: 0,
            index_count: 0,
            draw_first_vertex: 0,
            draw_vertex_count: 0,
            draw_indexed: false,
            draw_indirect: false,
            draw_uses_engine_state: false,
            vs_uses_instance_id: false,
            is_any_vb_instanced: false,
            topology: PrimitiveTopology::Points,
            ib_streamer: IbStreamer::new(),
            vertex_as_compute: None,
            geometry_as_compute: None,
            ampere_mesh: None,
            vertex_passthrough: None,
            shader_compiling: false,
        }
    }
}

impl Default for DrawState {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_state_is_zeroed() {
        let s = DrawState::new();
        assert_eq!(s.first_index, 0);
        assert_eq!(s.index_count, 0);
        assert_eq!(s.draw_first_vertex, 0);
        assert_eq!(s.draw_vertex_count, 0);
        assert!(!s.draw_indexed);
        assert!(!s.draw_indirect);
        assert!(!s.draw_uses_engine_state);
        assert!(!s.vs_uses_instance_id);
        assert!(!s.is_any_vb_instanced);
        assert_eq!(s.topology, PrimitiveTopology::Points);
        assert!(!s.ib_streamer.has_inline_index_data());
        assert!(s.vertex_as_compute.is_none());
        assert!(s.geometry_as_compute.is_none());
        assert!(s.vertex_passthrough.is_none());
    }

    #[test]
    fn default_trait_matches_new() {
        let a = DrawState::new();
        let b = DrawState::default();
        assert_eq!(a.first_index, b.first_index);
        assert_eq!(a.topology, b.topology);
    }
}
