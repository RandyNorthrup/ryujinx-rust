// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

use ryujinx_graphics_gal::{CompareOp, PrimitiveTopology};
use ryujinx_graphics_shader::enums::{
    AlphaTestOp, AttributeType, InputTopology, TessPatchType, TessSpacing,
};
use ryujinx_graphics_shader::program::GpuGraphicsState;

/// Tessellation mode (packed register value).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
#[repr(transparent)]
pub struct TessMode {
    /// Packed bits from the Maxwell register.
    pub packed: u32,
}

impl TessMode {
    /// Unpacks the abstract patch type.
    #[must_use]
    pub const fn unpack_patch_type(self) -> TessPatchType {
        match self.packed & 3 {
            0 => TessPatchType::Isolines,
            1 => TessPatchType::Triangles,
            _ => TessPatchType::Quads,
        }
    }

    /// Unpacks the spacing between tessellated vertices.
    #[must_use]
    pub const fn unpack_spacing(self) -> TessSpacing {
        match (self.packed >> 4) & 3 {
            0 => TessSpacing::EqualSpacing,
            1 => TessSpacing::FractionalOddSpacing,
            _ => TessSpacing::FractionalEvenSpacing,
        }
    }

    /// Unpacks the winding order. `true` = clockwise.
    #[must_use]
    pub const fn unpack_cw(self) -> bool {
        (self.packed & (1 << 8)) != 0
    }
}

/// Graphics shader channel state used by the GPU accessor.
#[derive(Debug, Clone, Copy)]
pub struct GpuChannelGraphicsState {
    /// Early Z force enable.
    pub early_z_force: bool,
    /// Primitive topology of current draw.
    pub topology: PrimitiveTopology,
    /// Tessellation mode.
    pub tessellation_mode: TessMode,
    /// Whether alpha-to-coverage is enabled.
    pub alpha_to_coverage_enable: bool,
    /// Whether alpha-to-coverage dithering is enabled.
    pub alpha_to_coverage_dither_enable: bool,
    /// Whether the viewport transform is disabled.
    pub viewport_transform_disable: bool,
    /// Depth mode: zero-to-one (`true`) or minus-one-to-one (`false`).
    pub depth_mode: bool,
    /// Whether the point size is set on the shader or is fixed.
    pub program_point_size_enable: bool,
    /// Point size used if `program_point_size_enable` is false.
    pub point_size: f32,
    /// Whether alpha test is enabled.
    pub alpha_test_enable: bool,
    /// Alpha test comparison operation.
    pub alpha_test_compare: CompareOp,
    /// Alpha test reference value.
    pub alpha_test_reference: f32,
    /// Type of vertex attributes consumed by the shader (up to 32).
    pub attribute_types: [AttributeType; 32],
    /// Whether the draw writes base vertex/instance/draw index to CB0.
    pub has_constant_buffer_draw_parameters: bool,
    /// Whether any storage buffer use is unaligned.
    pub has_unaligned_storage_buffer: bool,
    /// Type of fragment shader outputs (up to 8).
    pub fragment_output_types: [AttributeType; 8],
    /// Whether dual source blend is enabled.
    pub dual_source_blend_enable: bool,
    /// Whether Y negate of fragment coordinates is enabled.
    pub y_negate_enabled: bool,
    /// Number of patch control points (`1..=32`) for tessellation.
    pub patch_control_points: u32,
}

impl Default for GpuChannelGraphicsState {
    fn default() -> Self {
        Self {
            early_z_force: false,
            topology: PrimitiveTopology::Triangles,
            tessellation_mode: TessMode::default(),
            alpha_to_coverage_enable: false,
            alpha_to_coverage_dither_enable: false,
            viewport_transform_disable: false,
            depth_mode: false,
            program_point_size_enable: false,
            point_size: 1.0,
            alpha_test_enable: false,
            alpha_test_compare: CompareOp::Always,
            alpha_test_reference: 0.0,
            attribute_types: [AttributeType::empty(); 32],
            has_constant_buffer_draw_parameters: false,
            has_unaligned_storage_buffer: false,
            fragment_output_types: [AttributeType::empty(); 8],
            dual_source_blend_enable: false,
            y_negate_enabled: false,
            patch_control_points: 0,
        }
    }
}

impl GpuChannelGraphicsState {
    /// Creates a [`GpuGraphicsState`] for shader translation.
    #[must_use]
    pub const fn create_shader_graphics_state(
        &self,
        host_supports_alpha_test: bool,
        host_supports_quads: bool,
        has_geometry_shader: bool,
        origin_upper_left: bool,
    ) -> GpuGraphicsState {
        let alpha_test_op = if host_supports_alpha_test || !self.alpha_test_enable {
            AlphaTestOp::Always
        } else {
            convert_compare_op_to_alpha(self.alpha_test_compare)
        };

        let is_quad = matches!(
            self.topology,
            PrimitiveTopology::Quads | PrimitiveTopology::QuadStrip
        );
        let halve_primitive_id = !host_supports_quads && !has_geometry_shader && is_quad;

        GpuGraphicsState {
            early_z_force: self.early_z_force,
            topology: convert_to_input_topology(self.topology, self.tessellation_mode),
            tess_cw: self.tessellation_mode.unpack_cw(),
            tess_patch_type: self.tessellation_mode.unpack_patch_type(),
            tess_spacing: self.tessellation_mode.unpack_spacing(),
            alpha_to_coverage_enable: self.alpha_to_coverage_enable,
            alpha_to_coverage_dither_enable: self.alpha_to_coverage_dither_enable,
            viewport_transform_disable: self.viewport_transform_disable,
            depth_mode: self.depth_mode,
            program_point_size_enable: self.program_point_size_enable,
            point_size: self.point_size,
            alpha_test_compare: alpha_test_op,
            alpha_test_reference: self.alpha_test_reference,
            attribute_types: self.attribute_types,
            has_constant_buffer_draw_parameters: self.has_constant_buffer_draw_parameters,
            fragment_output_types: self.fragment_output_types,
            dual_source_blend_enable: self.dual_source_blend_enable,
            y_negate_enabled: self.y_negate_enabled,
            origin_upper_left,
            halve_primitive_id,
        }
    }
}

/// Converts a Maxwell primitive topology to the shader translator topology.
#[must_use]
const fn convert_to_input_topology(
    topology: PrimitiveTopology,
    tess_mode: TessMode,
) -> InputTopology {
    match topology {
        PrimitiveTopology::Points => InputTopology::Points,
        PrimitiveTopology::Lines | PrimitiveTopology::LineLoop | PrimitiveTopology::LineStrip => {
            InputTopology::Lines
        }
        PrimitiveTopology::LinesAdjacency | PrimitiveTopology::LineStripAdjacency => {
            InputTopology::LinesAdjacency
        }
        PrimitiveTopology::Triangles
        | PrimitiveTopology::TriangleStrip
        | PrimitiveTopology::TriangleFan
        | PrimitiveTopology::Polygon => InputTopology::Triangles,
        PrimitiveTopology::TrianglesAdjacency | PrimitiveTopology::TriangleStripAdjacency => {
            InputTopology::TrianglesAdjacency
        }
        PrimitiveTopology::Patches => match tess_mode.unpack_patch_type() {
            TessPatchType::Isolines => InputTopology::Lines,
            _ => InputTopology::Triangles,
        },
        _ => InputTopology::Points,
    }
}

/// Converts a GAL `CompareOp` to the shader `AlphaTestOp`.
const fn convert_compare_op_to_alpha(op: CompareOp) -> AlphaTestOp {
    match op {
        CompareOp::Never | CompareOp::NeverGl => AlphaTestOp::Never,
        CompareOp::Less | CompareOp::LessGl => AlphaTestOp::Less,
        CompareOp::Equal | CompareOp::EqualGl => AlphaTestOp::Equal,
        CompareOp::LessOrEqual | CompareOp::LessOrEqualGl => AlphaTestOp::LessOrEqual,
        CompareOp::Greater | CompareOp::GreaterGl => AlphaTestOp::Greater,
        CompareOp::NotEqual | CompareOp::NotEqualGl => AlphaTestOp::NotEqual,
        CompareOp::GreaterOrEqual | CompareOp::GreaterOrEqualGl => AlphaTestOp::GreaterOrEqual,
        _ => AlphaTestOp::Always,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn polygon_maps_to_triangles_input_topology() {
        assert_eq!(
            convert_to_input_topology(PrimitiveTopology::Polygon, TessMode::default()),
            InputTopology::Triangles
        );
    }
}
