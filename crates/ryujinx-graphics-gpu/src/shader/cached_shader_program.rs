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
    /// Whether any stage in this program writes/atomics via BDA 2-level page-table global memory ops.
    pub uses_global_bda_write: bool,
    /// Whether any stage in this program uses Ampere Tensor-Core matrix ops (`HMMA` / `IMMA`).
    pub uses_hmma: bool,
    /// Whether this `HMMA` compute upscaler fuses an sRGB -> Linear EOTF onto
    /// its linear output image (e.g. Nintendo Switch 2 1.5x super-resolution on
    /// `R10G10B10A2Unorm`, where Vulkan has no hardware sRGB format).
    pub hmma_srgb_to_linear: bool,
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
        let uses_global_bda_write = shaders.iter().any(|stage| {
            stage
                .as_ref()
                .and_then(|s| s.info.as_ref())
                .is_some_and(|i| i.uses_global_bda_write)
        });
        let uses_hmma = shaders.iter().any(|stage| {
            let Some(s) = stage.as_ref() else {
                return false;
            };
            if s.info.as_ref().is_some_and(|i| i.uses_hmma) {
                return true;
            }
            // Fallback for shaders loaded from older disk caches before `uses_hmma`
            // was persisted: detect Ampere 128-bit `HMMA` (`0x23C`) / `IMMA` (`0x237`)
            // instruction opcodes directly in the cached guest binary.
            s.code.as_ref().is_some_and(|code| {
                is_compute
                    && code.chunks_exact(16).any(|inst| {
                        let op = u16::from_le_bytes([inst[0], inst[1]]) & 0x0FFF;
                        op == 0x23C || op == 0x237
                    })
            })
        });

        let hmma_srgb_to_linear = uses_hmma
            && is_compute
            && shaders.first().and_then(|s| s.as_ref()).is_some_and(|s| {
                s.code
                    .as_deref()
                    .is_some_and(Self::detect_ampere_srgb_to_linear)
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
            uses_global_bda_write,
            uses_hmma,
            hmma_srgb_to_linear,
        }
    }

    /// Scans an Ampere 128-bit compute shader binary for the IEEE sRGB -> Linear
    /// EOTF immediate constants (`0.04045`, `1/12.92`, `2.4`) used in FP16/FP32
    /// ALU instructions (`HSET2`/`HSETP2`/`HMUL2`/`HFMA2`/`FMUL`/`FFMA`/`FSETP`),
    /// returning `true` when at least two distinct sRGB -> Linear constants appear
    /// and no Linear -> sRGB inverse constants (`12.92`, `1/2.4`) appear.
    fn detect_ampere_srgb_to_linear(code: &[u8]) -> bool {
        let mut has_thresh = false;
        let mut has_inv1292 = false;
        let mut has_gamma24 = false;
        let mut has_lin_to_srgb = false;

        for inst in code.chunks_exact(16) {
            let lo = u64::from_le_bytes([
                inst[0], inst[1], inst[2], inst[3], inst[4], inst[5], inst[6], inst[7],
            ]);
            let op = (lo & 0x0fff) as u16;
            let form = (op >> 9) & 7;
            if !matches!(form, 2 | 4) {
                continue;
            }
            let alu_op = op & 0x01ff;
            let imm32 = (lo >> 32) as u32;
            match alu_op {
                // Packed FP16 ALU ops: HADD2, HFMA2, HMUL2, HSET2, HSETP2
                0x030..=0x035 => {
                    for half in [(imm32 & 0xffff) as u16, (imm32 >> 16) as u16] {
                        // Exact FP16 encodings (and ±1 ULP tolerance):
                        //   0.04043579 = 0x292D, 0.07745361 = 0x2CF5, 2.3984375 = 0x40CD
                        //   12.92 = 0x4A76, 1/2.4 = 0x36AB
                        if (0x292c..=0x292e).contains(&half) {
                            has_thresh = true;
                        } else if (0x2cf4..=0x2cf6).contains(&half) {
                            has_inv1292 = true;
                        } else if (0x40cc..=0x40ce).contains(&half) {
                            has_gamma24 = true;
                        } else if (0x4a75..=0x4a77).contains(&half)
                            || (0x36aa..=0x36ac).contains(&half)
                        {
                            has_lin_to_srgb = true;
                        }
                    }
                }
                // FP32 ALU ops: FSETP (0x00b), FMUL (0x020), FADD (0x021), FFMA (0x023)
                0x00b | 0x020 | 0x021 | 0x023 => {
                    let f = f32::from_bits(imm32);
                    if (0.0404..=0.0405).contains(&f) {
                        has_thresh = true;
                    } else if (0.0773..=0.0775).contains(&f) {
                        has_inv1292 = true;
                    } else if (2.395..=2.405).contains(&f) {
                        has_gamma24 = true;
                    } else if (12.91..=12.93).contains(&f) || (0.416..=0.4175).contains(&f) {
                        has_lin_to_srgb = true;
                    }
                }
                _ => {}
            }
        }

        let hits = u8::from(has_thresh) + u8::from(has_inv1292) + u8::from(has_gamma24);
        hits >= 2 && !has_lin_to_srgb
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
        let mesh_bda_write = ampere_mesh.mesh_as_compute.info.uses_global_bda_write
            || ampere_mesh
                .task_as_compute
                .as_ref()
                .is_some_and(|t| t.info.uses_global_bda_write);
        program.uses_global_bda |= mesh_bda;
        program.uses_global_bda_write |= mesh_bda_write;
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
