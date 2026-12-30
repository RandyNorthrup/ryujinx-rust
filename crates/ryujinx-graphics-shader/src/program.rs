// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! GPU state and shader program output types.

use crate::descriptors::{BufferDescriptor, TextureDescriptor};
use crate::enums::{
    AlphaTestOp, AttributeType, InputTopology, ShaderStage, TargetLanguage, TessPatchType,
    TessSpacing,
};
use crate::translation::handle_expr::HandleExpr;

/// Snapshot of GPU graphics pipeline state that affects shader compilation.
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)]
pub struct GpuGraphicsState {
    /// Force early Z test.
    pub early_z_force: bool,
    /// Input primitive topology.
    pub topology: InputTopology,
    /// Tessellation clockwise winding.
    pub tess_cw: bool,
    /// Tessellation patch type.
    pub tess_patch_type: TessPatchType,
    /// Tessellation spacing mode.
    pub tess_spacing: TessSpacing,
    /// Alpha-to-coverage enable.
    pub alpha_to_coverage_enable: bool,
    /// Alpha-to-coverage dither enable.
    pub alpha_to_coverage_dither_enable: bool,
    /// Viewport transform disabled.
    pub viewport_transform_disable: bool,
    /// Depth mode: true = `ZeroToOne`, false = `MinusOneToOne`.
    pub depth_mode: bool,
    /// Program point size enable.
    pub program_point_size_enable: bool,
    /// Point size.
    pub point_size: f32,
    /// Alpha test comparison operation.
    pub alpha_test_compare: AlphaTestOp,
    /// Alpha test reference value.
    pub alpha_test_reference: f32,
    /// Per-attribute types (up to 32).
    pub attribute_types: [AttributeType; 32],
    /// Whether constant buffer draw parameters are available.
    pub has_constant_buffer_draw_parameters: bool,
    /// Fragment output attribute types (up to 8).
    pub fragment_output_types: [AttributeType; 8],
    /// Dual source blend enable.
    pub dual_source_blend_enable: bool,
    /// Y-negate enabled.
    pub y_negate_enabled: bool,
    /// Origin is upper left.
    pub origin_upper_left: bool,
    /// Halve primitive ID.
    pub halve_primitive_id: bool,
}

impl Default for GpuGraphicsState {
    fn default() -> Self {
        Self {
            early_z_force: false,
            topology: InputTopology::default(),
            tess_cw: false,
            tess_patch_type: TessPatchType::default(),
            tess_spacing: TessSpacing::default(),
            alpha_to_coverage_enable: false,
            alpha_to_coverage_dither_enable: false,
            viewport_transform_disable: false,
            depth_mode: false,
            program_point_size_enable: false,
            point_size: 1.0,
            alpha_test_compare: AlphaTestOp::default(),
            alpha_test_reference: 0.0,
            attribute_types: [AttributeType::default(); 32],
            has_constant_buffer_draw_parameters: false,
            fragment_output_types: [AttributeType::default(); 8],
            dual_source_blend_enable: false,
            y_negate_enabled: false,
            origin_upper_left: false,
            halve_primitive_id: false,
        }
    }
}

/// Compiled shader program output.
#[derive(Debug, Clone)]
pub struct ShaderProgram {
    /// Program metadata.
    pub info: ShaderProgramInfo,
    /// Target language.
    pub language: TargetLanguage,
    /// GLSL source code (if language is GLSL).
    pub code: Option<String>,
    /// SPIR-V binary (if language is SPIR-V).
    pub binary_code: Option<Vec<u8>>,
}

impl ShaderProgram {
    /// Create from GLSL source.
    #[must_use]
    pub const fn from_glsl(info: ShaderProgramInfo, code: String) -> Self {
        Self {
            info,
            language: TargetLanguage::Glsl,
            code: Some(code),
            binary_code: None,
        }
    }

    /// Create from SPIR-V binary.
    #[must_use]
    pub const fn from_spirv(info: ShaderProgramInfo, binary: Vec<u8>) -> Self {
        Self {
            info,
            language: TargetLanguage::Spirv,
            code: None,
            binary_code: Some(binary),
        }
    }

    /// Prepend a line to the GLSL source code.
    pub fn prepend(&mut self, line: &str) {
        if let Some(ref mut code) = self.code {
            let mut new_code = String::with_capacity(line.len() + 1 + code.len());
            new_code.push_str(line);
            new_code.push('\n');
            new_code.push_str(code);
            *code = new_code;
        }
    }
}

/// Shader program metadata.
#[derive(Debug, Clone, Default)]
#[allow(clippy::struct_excessive_bools)]
pub struct ShaderProgramInfo {
    /// Constant buffer descriptors.
    pub c_buffers: Vec<BufferDescriptor>,
    /// Storage buffer descriptors.
    pub s_buffers: Vec<BufferDescriptor>,
    /// Texture descriptors.
    pub textures: Vec<TextureDescriptor>,
    /// Image descriptors.
    pub images: Vec<TextureDescriptor>,
    /// Shader stage.
    pub stage: ShaderStage,
    /// Geometry shader: vertices per input primitive.
    pub geometry_vertices_per_primitive: i32,
    /// Geometry shader: max output vertices.
    pub geometry_max_output_vertices: i32,
    /// Threads per input primitive.
    pub threads_per_input_primitive: i32,
    /// Whether `FragCoord` is used.
    pub uses_frag_coord: bool,
    /// Whether `InstanceId` is used.
    pub uses_instance_id: bool,
    /// Whether draw parameters are used.
    pub uses_draw_parameters: bool,
    /// Whether render target layer is used.
    pub uses_rt_layer: bool,
    /// Clip distances written bitmask.
    pub clip_distances_written: u8,
    /// Fragment output map.
    pub fragment_output_map: i32,
    /// Whether this stage uses `PhysicalStorageBuffer64` BDA page-table global memory ops.
    pub uses_global_bda: bool,
    /// Whether this stage writes or executes atomics via `PhysicalStorageBuffer64` BDA.
    pub uses_global_bda_write: bool,
    /// Whether this stage uses Ampere Tensor-Core matrix instructions (`HMMA` / `IMMA`).
    pub uses_hmma: bool,
}

impl ShaderProgramInfo {
    /// How the handles with type `TextureHandleType::Computed` and texture offset
    /// `index` are computed.
    #[must_use]
    pub fn handle_expr(&self, index: i32) -> Option<&HandleExpr> {
        self.textures
            .iter()
            .find(|texture| texture.handle_expr_index() == Some(index))
            .and_then(|texture| texture.handle_expr.as_deref())
    }
}
