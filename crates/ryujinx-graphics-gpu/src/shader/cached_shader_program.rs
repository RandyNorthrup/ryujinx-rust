// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Cached shader program -- a compiled program with specialization state and bindings.

use std::sync::Arc;

use ryujinx_graphics_gal::{PrimitiveTopology, Program};

use crate::shader::{
    CachedShaderBindings, CachedShaderStage, ShaderAsCompute, ShaderSpecializationState,
};

/// Compiled Ampere (`NVC797`) Task + Mesh compute-emulated pipeline metadata.
#[derive(Clone)]
pub struct AmpereMeshProgram {
    /// Optional Task (Mesh Init) compute shader.
    pub task_as_compute: Option<ShaderAsCompute>,
    /// Mesh compute shader.
    pub mesh_as_compute: ShaderAsCompute,
    /// Rasterization primitive topology emitted to the passthrough VS.
    pub out_topology: PrimitiveTopology,
    /// Maximum vertices per Mesh workgroup.
    pub max_vertices: u32,
    /// Maximum primitives per Mesh workgroup.
    pub max_primitives: u32,
    /// Vertices per output primitive (`1`, `2`, or `3`).
    pub indices_per_prim: u32,
    /// Flat `u32` words per emitted corner vertex in `SB 0`.
    pub record_words: u32,
    /// Task -> Mesh payload stride in `u32` words in `SB 2`.
    pub payload_stride_words: u32,
    /// Clip distances written by the Mesh shader (`0..8`).
    pub clip_distances_written: u8,
    /// Whether the Mesh shader outputs `gl_Layer`.
    pub uses_rt_layer: bool,
}

/// A compiled shader program with its specialization state and cached bindings.
///
/// For graphics shaders, contains one or more shader stages.
/// For compute shaders, contains a single shader stage.
pub struct CachedShaderProgram {
    /// Host shader program object.
    pub host_program: Arc<dyn Program>,
    /// Optional vertex shader converted to compute.
    pub vertex_as_compute: Option<ShaderAsCompute>,
    /// Optional geometry shader converted to compute.
    pub geometry_as_compute: Option<ShaderAsCompute>,
    /// Optional Ampere Task+Mesh compute-emulated pipeline.
    pub ampere_mesh: Option<AmpereMeshProgram>,
    /// GPU state used to create this version of the shader.
    pub specialization_state: ShaderSpecializationState,
    /// Compiled shader for each shader stage.
    pub shaders: Vec<Option<CachedShaderStage>>,
    /// Cached shader bindings, ready for placing into the bindings manager.
    pub bindings: CachedShaderBindings,
    /// Whether any stage in this program uses BDA 2-level page-table global memory ops.
    pub uses_global_bda: bool,
}

impl CachedShaderProgram {
    /// Creates a new cached shader program.
    #[must_use]
    pub fn new(
        host_program: Arc<dyn Program>,
        specialization_state: ShaderSpecializationState,
        shaders: Vec<Option<CachedShaderStage>>,
    ) -> Self {
        let is_compute = shaders.len() == 1;
        let mut spec_state = specialization_state;
        spec_state.prepare(&shaders);
        let bindings = CachedShaderBindings::new(is_compute, &shaders);
        let uses_global_bda = shaders.iter().any(|stage| {
            stage
                .as_ref()
                .and_then(|s| s.info.as_ref())
                .is_some_and(|i| i.uses_global_bda)
        });

        Self {
            host_program,
            vertex_as_compute: None,
            geometry_as_compute: None,
            ampere_mesh: None,
            specialization_state: spec_state,
            shaders,
            bindings,
            uses_global_bda,
        }
    }

    /// Creates a new cached shader program with vertex/geometry as compute variants.
    #[must_use]
    pub fn with_compute_variants(
        host_program: Arc<dyn Program>,
        vertex_as_compute: Option<ShaderAsCompute>,
        geometry_as_compute: Option<ShaderAsCompute>,
        specialization_state: ShaderSpecializationState,
        shaders: Vec<Option<CachedShaderStage>>,
    ) -> Self {
        let mut program = Self::new(host_program, specialization_state, shaders);
        program.vertex_as_compute = vertex_as_compute;
        program.geometry_as_compute = geometry_as_compute;
        program
    }

    /// Creates a new cached shader program backed by an Ampere Task/Mesh compute pipeline.
    #[must_use]
    pub fn with_ampere_mesh(
        host_program: Arc<dyn Program>,
        ampere_mesh: AmpereMeshProgram,
        specialization_state: ShaderSpecializationState,
        shaders: Vec<Option<CachedShaderStage>>,
    ) -> Self {
        let mut program = Self::new(host_program, specialization_state, shaders);
        let mesh_bda = ampere_mesh.mesh_as_compute.info.uses_global_bda
            || ampere_mesh
                .task_as_compute
                .as_ref()
                .is_some_and(|t| t.info.uses_global_bda);
        program.uses_global_bda |= mesh_bda;
        program.ampere_mesh = Some(ampere_mesh);
        program
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shader::{GpuChannelComputeState, ShaderSpecializationState};

    /// Mock program for testing.
    struct MockProgram;
    impl Program for MockProgram {
        fn check_program_link(&self, _blocking: bool) -> ryujinx_graphics_gal::ProgramLinkStatus {
            ryujinx_graphics_gal::ProgramLinkStatus::Success
        }
        fn get_binary(&self) -> Vec<u8> {
            Vec::new()
        }
        fn as_any(&self) -> &dyn core::any::Any {
            self
        }
    }

    #[test]
    fn new_compute_program() {
        let host = Arc::new(MockProgram) as Arc<dyn Program>;
        let cs = GpuChannelComputeState::default();
        let spec = ShaderSpecializationState::new_compute(&cs);
        let shaders = vec![Some(CachedShaderStage::new(None, None, None))];

        let cached = CachedShaderProgram::new(host, spec, shaders);
        assert_eq!(cached.shaders.len(), 1);
        assert!(cached.vertex_as_compute.is_none());
        assert!(cached.geometry_as_compute.is_none());
    }

    #[test]
    fn new_graphics_program() {
        let host = Arc::new(MockProgram) as Arc<dyn Program>;
        let gs = crate::shader::GpuChannelGraphicsState::default();
        let spec = ShaderSpecializationState::new_graphics(&gs, None, None);
        // Graphics: 6 stages (VertexA, Vertex, TessCtrl, TessEval, Geometry, Fragment)
        let shaders = vec![
            None,
            Some(CachedShaderStage::new(None, None, None)),
            None,
            None,
            None,
            None,
        ];

        let cached = CachedShaderProgram::new(host, spec, shaders);
        assert_eq!(cached.shaders.len(), 6);
    }
}
