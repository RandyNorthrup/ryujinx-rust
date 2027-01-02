// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Shader definitions describing the pipeline stage configuration.
//!
//! Carries per-stage metadata (topology, output maps, tessellation state,
//! transform-feedback setup) that instruction emitters consult during
//! translation.

#![allow(clippy::struct_excessive_bools, clippy::missing_const_for_fn)]

use std::collections::HashMap;

use crate::enums::{
    AlphaTestOp, AttributeType, InputTopology, OutputTopology, ShaderStage, TessPatchType,
    TessSpacing,
};
use crate::instructions::attribute_map;
use crate::ir::IoVariable;
use crate::program::GpuGraphicsState;
use crate::translation::aggregate_type::AggregateType;
use crate::translation::attribute_consts;
use crate::translation::shader_header::ImapPixelType;
use crate::translation::transform_feedback_output::TransformFeedbackOutput;

/// Describes the current shader pipeline stage and its properties.
///
/// This is the Rust equivalent of the C# `ShaderDefinitions` class.
#[derive(Clone)]
pub struct ShaderDefinitions {
    graphics_state: GpuGraphicsState,

    /// Pipeline stage.
    pub stage: ShaderStage,

    /// Compute local size X.
    pub compute_local_size_x: i32,
    /// Compute local size Y.
    pub compute_local_size_y: i32,
    /// Compute local size Z.
    pub compute_local_size_z: i32,

    /// Geometry shader passthrough.
    pub gp_passthrough: bool,
    /// Whether this is the last stage before fragment.
    pub last_in_vertex_pipeline: bool,

    /// Threads per input primitive (geometry shader).
    pub threads_per_input_primitive: i32,

    /// Output topology.
    pub output_topology: OutputTopology,
    /// Maximum output vertices (geometry shader).
    pub max_output_vertices: i32,

    /// Output map targets bitmask.
    pub omap_targets: i32,
    /// Whether the shader outputs sample mask.
    pub omap_sample_mask: bool,
    /// Whether the shader outputs depth.
    pub omap_depth: bool,

    /// Whether input attribute indexing is enabled.
    pub ia_indexing: bool,
    /// Whether output attribute indexing is enabled.
    pub oa_indexing: bool,

    /// Whether scaled vertex formats are supported.
    pub supports_scaled_vertex_formats: bool,

    /// Whether transform feedback is enabled.
    pub transform_feedback_enabled: bool,

    /// Transform-feedback outputs, indexed by Maxwell output word offset
    /// (`byte_offset / 4`). Empty when transform feedback is off.
    pub transform_feedback_outputs: Vec<TransformFeedbackOutput>,

    /// Resolved transform-feedback outputs keyed by `(io_variable, location, component)`
    /// (mirrors C# `_transformFeedbackDefinitions`).
    transform_feedback_definitions: HashMap<(IoVariable, i32, i32), TransformFeedbackOutput>,

    /// Per-attribute interpolation modes (fragment shader; populated from shader header).
    pub imap_types: Vec<ImapPixelType>,
}

impl ShaderDefinitions {
    /// Creates definitions for a compute shader.
    #[must_use]
    pub fn compute(
        stage: ShaderStage,
        local_size_x: i32,
        local_size_y: i32,
        local_size_z: i32,
    ) -> Self {
        Self {
            graphics_state: GpuGraphicsState::default(),
            stage,
            compute_local_size_x: local_size_x,
            compute_local_size_y: local_size_y,
            compute_local_size_z: local_size_z,
            gp_passthrough: false,
            last_in_vertex_pipeline: false,
            threads_per_input_primitive: 0,
            output_topology: OutputTopology::PointList,
            max_output_vertices: 0,
            omap_targets: 0,
            omap_sample_mask: false,
            omap_depth: false,
            ia_indexing: false,
            oa_indexing: false,
            supports_scaled_vertex_formats: false,
            transform_feedback_enabled: false,
            transform_feedback_outputs: Vec::new(),
            transform_feedback_definitions: HashMap::new(),
            imap_types: Vec::new(),
        }
    }

    /// Populates resolved transform-feedback definitions from Maxwell's
    /// attribute-word-offset array and vector bitmask (mirrors C#
    /// `PopulateTransformFeedbackDefinitions`).
    pub fn set_transform_feedback(&mut self, vec_map: u64, outputs: Vec<TransformFeedbackOutput>) {
        self.transform_feedback_enabled = !outputs.is_empty();
        self.transform_feedback_outputs = outputs;
        self.transform_feedback_definitions.clear();

        let mut remaining = vec_map;
        while remaining != 0 {
            let vec_index = remaining.trailing_zeros() as usize;
            for sub_index in 0..4usize {
                let word_offset = vec_index * 4 + sub_index;
                let Some(tfo) = self.transform_feedback_outputs.get(word_offset).copied() else {
                    continue;
                };
                if !tfo.valid {
                    continue;
                }
                let byte_offset = (word_offset * 4) as i32;
                let Some((io_variable, location)) = attribute_map::get_io_variable_for_output(
                    self.stage,
                    byte_offset,
                    |io, is_out| self.has_per_location_input_or_output(io, is_out),
                ) else {
                    continue;
                };
                let component = if self.has_per_location_input_or_output_component(
                    io_variable,
                    location,
                    sub_index as i32,
                    true,
                ) {
                    sub_index as i32
                } else {
                    0
                };
                self.transform_feedback_definitions
                    .entry((io_variable, location, component))
                    .or_insert(tfo);
            }
            remaining &= !(1u64 << vec_index);
        }
    }

    /// Looks up the transform-feedback descriptor for `(io_variable, location, component)`
    /// (mirrors C# `TryGetTransformFeedbackOutput`).
    #[must_use]
    pub fn try_get_transform_feedback_output(
        &self,
        io_variable: IoVariable,
        location: i32,
        component: i32,
    ) -> Option<TransformFeedbackOutput> {
        if !(self.transform_feedback_enabled
            && (self.last_in_vertex_pipeline || self.stage == ShaderStage::Fragment))
        {
            return None;
        }
        if let Some(&tfo) =
            self.transform_feedback_definitions
                .get(&(io_variable, location, component))
        {
            return Some(tfo);
        }
        // Fallback for callers that populate `transform_feedback_outputs` directly.
        if io_variable == IoVariable::UserDefined && component == 0 {
            return self.transform_feedback_at(location);
        }
        None
    }

    /// The transform-feedback descriptor for the `gl_ClipDistance` array, if any of its
    /// elements is captured.
    ///
    /// Only the whole array can be captured, so this has the offset of the first element,
    /// even if that is not captured itself.
    #[must_use]
    pub fn try_get_clip_distance_transform_feedback_output(
        &self,
    ) -> Option<TransformFeedbackOutput> {
        self.try_get_transform_feedback_output(IoVariable::ClipDistance, 0, 0)?;
        let first_word = attribute_consts::CLIP_DISTANCE_0 as usize / 4;
        self.transform_feedback_outputs
            .iter()
            .skip(first_word)
            .zip((0..8).map(|index| index * 4))
            .filter(|(tfo, _)| tfo.valid)
            .map(|(tfo, element_offset)| TransformFeedbackOutput {
                offset: tfo.offset - element_offset,
                ..*tfo
            })
            .find(|tfo| tfo.offset >= 0)
    }

    /// The transform-feedback descriptor for the `vec4` user-defined output at
    /// `location`, if captured.
    #[must_use]
    pub fn transform_feedback_at(&self, location: i32) -> Option<TransformFeedbackOutput> {
        if let Some(&tfo) =
            self.transform_feedback_definitions
                .get(&(IoVariable::UserDefined, location, 0))
        {
            return Some(tfo);
        }
        // Check Maxwell attribute word offset (0x80 / 4 + location * 4) first,
        // then direct location * 4 for unit tests that fill raw indices.
        let loc = usize::try_from(location).ok()?;
        let maxwell_word = 0x20usize.checked_add(loc.checked_mul(4)?)?;
        if let Some(tfo) = self
            .transform_feedback_outputs
            .get(maxwell_word)
            .copied()
            .filter(|o| o.valid)
        {
            return Some(tfo);
        }
        let raw_word = loc.checked_mul(4)?;
        self.transform_feedback_outputs
            .get(raw_word)
            .copied()
            .filter(|o| o.valid)
    }

    /// Creates definitions for a graphics stage.
    #[must_use]
    #[allow(clippy::too_many_arguments, clippy::cast_possible_wrap)]
    pub fn graphics(
        stage: ShaderStage,
        graphics_state: GpuGraphicsState,
        gp_passthrough: bool,
        threads_per_input_primitive: i32,
        output_topology: OutputTopology,
        max_output_vertices: i32,
    ) -> Self {
        let (effective_output_topology, effective_max_vertices) = if gp_passthrough {
            let derived_topology = match graphics_state.topology {
                InputTopology::Points => OutputTopology::PointList,
                InputTopology::Lines | InputTopology::LinesAdjacency => OutputTopology::LineStrip,
                InputTopology::Triangles | InputTopology::TrianglesAdjacency => {
                    OutputTopology::TriangleStrip
                }
            };
            (
                derived_topology,
                graphics_state.topology.input_vertex_count_no_adjacency() as i32,
            )
        } else {
            (output_topology, max_output_vertices)
        };
        Self {
            graphics_state,
            stage,
            compute_local_size_x: 0,
            compute_local_size_y: 0,
            compute_local_size_z: 0,
            gp_passthrough,
            last_in_vertex_pipeline: (stage as u8) < (ShaderStage::Fragment as u8),
            threads_per_input_primitive: threads_per_input_primitive.max(1),
            output_topology: effective_output_topology,
            max_output_vertices: effective_max_vertices,
            omap_targets: 0,
            omap_sample_mask: false,
            omap_depth: false,
            ia_indexing: false,
            oa_indexing: false,
            supports_scaled_vertex_formats: false,
            transform_feedback_enabled: false,
            transform_feedback_outputs: Vec::new(),
            transform_feedback_definitions: HashMap::new(),
            imap_types: Vec::new(),
        }
    }

    /// Computes the `(max_viewports_per_invocation, invocations)` budget plan for
    /// software `gp_passthrough` `ViewportMask` emulation within Vulkan's baseline
    /// `maxGeometryOutputVertices` (256), `maxGeometryTotalOutputComponents` (1024),
    /// and `maxGeometryShaderInvocations` (32) limits.
    #[must_use]
    pub fn gp_passthrough_viewport_mask_plan(&self, user_vec_outputs: u32) -> (i32, i32) {
        const MAX_VIEWPORTS: i32 = 16;
        const MAX_GEOM_OUTPUT_VERTICES: i32 = 256;
        const MAX_GEOM_TOTAL_OUTPUT_COMPONENTS: i32 = 1024;
        // `gl_PerVertex` (`Position` [4] + `PointSize` [1] + `ClipDistance` [8] = 13)
        // plus `ViewportIndex` (1) and `Layer` (1).
        const BUILTIN_COMPONENTS_PER_VERTEX: i32 = 15;

        let prim_verts = self
            .graphics_state
            .topology
            .input_vertex_count_no_adjacency()
            .max(1) as i32;
        let comps_per_vertex = BUILTIN_COMPONENTS_PER_VERTEX
            .saturating_add((user_vec_outputs as i32).saturating_mul(4));
        let max_verts_by_comps = (MAX_GEOM_TOTAL_OUTPUT_COMPONENTS / comps_per_vertex.max(1))
            .min(MAX_GEOM_OUTPUT_VERTICES);
        let max_viewports_per_inv = (max_verts_by_comps / prim_verts).clamp(1, MAX_VIEWPORTS);
        let invocations = (MAX_VIEWPORTS + max_viewports_per_inv - 1) / max_viewports_per_inv;
        (max_viewports_per_inv, invocations)
    }

    /// Expands `max_output_vertices` (and, when 16 viewports exceed one
    /// invocation's 1024-component output budget, `threads_per_input_primitive`)
    /// for software `gp_passthrough` `ViewportMask` emulation.
    ///
    /// Returns `(max_viewports_per_invocation, split_across_invocations)`.
    pub fn expand_gp_passthrough_viewport_mask_vertices(
        &mut self,
        user_vec_outputs: u32,
    ) -> (i32, bool) {
        let prim_verts = self
            .graphics_state
            .topology
            .input_vertex_count_no_adjacency()
            .max(1) as i32;
        let (max_viewports_per_inv, invocations) =
            self.gp_passthrough_viewport_mask_plan(user_vec_outputs);
        self.max_output_vertices = self
            .max_output_vertices
            .max(max_viewports_per_inv.saturating_mul(prim_verts));
        let split_across_invocations = if invocations > 1 && self.threads_per_input_primitive <= 1 {
            self.threads_per_input_primitive = invocations;
            true
        } else {
            self.threads_per_input_primitive = self.threads_per_input_primitive.max(1);
            false
        };
        (max_viewports_per_inv, split_across_invocations)
    }

    // -- Forwarded graphics state properties --

    /// Tessellation clockwise winding.
    #[must_use]
    pub fn tess_cw(&self) -> bool {
        self.graphics_state.tess_cw
    }

    /// Tessellation patch type.
    #[must_use]
    pub fn tess_patch_type(&self) -> TessPatchType {
        self.graphics_state.tess_patch_type
    }

    /// Tessellation spacing.
    #[must_use]
    pub fn tess_spacing(&self) -> TessSpacing {
        self.graphics_state.tess_spacing
    }

    /// Whether alpha-to-coverage dithering is enabled.
    #[must_use]
    pub fn alpha_to_coverage_dither_enable(&self) -> bool {
        self.graphics_state.alpha_to_coverage_enable
            && self.graphics_state.alpha_to_coverage_dither_enable
    }

    /// Whether the viewport transform is disabled.
    #[must_use]
    pub fn viewport_transform_disable(&self) -> bool {
        self.graphics_state.viewport_transform_disable
    }

    /// Depth mode.
    #[must_use]
    pub fn depth_mode(&self) -> bool {
        self.graphics_state.depth_mode
    }

    /// Point size.
    #[must_use]
    pub fn point_size(&self) -> f32 {
        self.graphics_state.point_size
    }

    /// Alpha test comparison operation.
    #[must_use]
    pub fn alpha_test_compare(&self) -> AlphaTestOp {
        self.graphics_state.alpha_test_compare
    }

    /// Alpha test reference value.
    #[must_use]
    pub fn alpha_test_reference(&self) -> f32 {
        self.graphics_state.alpha_test_reference
    }

    /// Input topology.
    #[must_use]
    pub fn input_topology(&self) -> InputTopology {
        self.graphics_state.topology
    }

    /// Whether dual-source blending is active.
    #[must_use]
    pub fn dual_source_blend(&self) -> bool {
        self.graphics_state.dual_source_blend_enable
    }

    /// Whether early-Z is forced.
    #[must_use]
    pub fn early_z_force(&self) -> bool {
        self.graphics_state.early_z_force
    }

    /// Whether Y-negate is enabled.
    #[must_use]
    pub fn y_negate_enabled(&self) -> bool {
        self.graphics_state.y_negate_enabled
    }

    /// Whether the origin is upper-left.
    #[must_use]
    pub fn origin_upper_left(&self) -> bool {
        self.graphics_state.origin_upper_left
    }

    /// Whether the primitive ID should be halved.
    #[must_use]
    pub fn halve_primitive_id(&self) -> bool {
        self.graphics_state.halve_primitive_id
    }

    /// Enable input attribute indexing.
    pub fn enable_input_indexing(&mut self) {
        self.ia_indexing = true;
    }

    /// Enable output attribute indexing.
    pub fn enable_output_indexing(&mut self) {
        self.oa_indexing = true;
    }

    /// Whether per-location input/output declarations are used.
    #[must_use]
    pub fn has_per_location_input_or_output(
        &self,
        io_variable: IoVariable,
        is_output: bool,
    ) -> bool {
        if io_variable == IoVariable::UserDefined {
            return (!is_output && !self.ia_indexing) || (is_output && !self.oa_indexing);
        }
        io_variable == IoVariable::FragmentOutputColor
    }

    /// Attribute type for a vertex input location.
    #[must_use]
    pub fn get_attribute_type(&self, location: usize) -> AttributeType {
        if location < self.graphics_state.attribute_types.len() {
            self.graphics_state.attribute_types[location]
        } else {
            AttributeType::FLOAT
        }
    }

    /// User-defined attribute aggregate type (mirrors C#
    /// `ShaderDefinitions.GetUserDefinedType`).
    ///
    /// For vertex shader inputs, respects per-location `attribute_types` (including
    /// `Sint`, `Uint`, and emulated `Sscaled`/`Uscaled` -> `S32`/`U32` when
    /// `!supports_scaled_vertex_formats`).
    #[must_use]
    pub fn get_user_defined_type(&self, location: usize, is_output: bool) -> AggregateType {
        if (!is_output && self.ia_indexing) || (is_output && self.oa_indexing) {
            return AggregateType::ARRAY | AggregateType::VECTOR4 | AggregateType::FP32;
        }
        let elem = if self.stage == ShaderStage::Vertex && !is_output {
            self.get_attribute_type(location)
                .as_aggregate(self.supports_scaled_vertex_formats)
        } else {
            AggregateType::FP32
        };
        AggregateType::VECTOR4 | elem
    }

    /// Fragment output color aggregate type (mirrors C#
    /// `ShaderDefinitions.GetFragmentOutputColorType`).
    #[must_use]
    pub fn get_fragment_output_color_type(&self, location: usize) -> AggregateType {
        let attr = self
            .graphics_state
            .fragment_output_types
            .get(location)
            .copied()
            .unwrap_or(AttributeType::FLOAT);
        AggregateType::VECTOR4 | attr.aggregate()
    }

    /// Geometry output index buffer stride per instance.
    #[must_use]
    pub fn get_geometry_output_index_buffer_stride_per_instance(&self) -> i32 {
        self.max_output_vertices
            + match self.output_topology {
                OutputTopology::LineStrip => self.max_output_vertices / 2,
                OutputTopology::TriangleStrip => self.max_output_vertices / 3,
                OutputTopology::PointList => self.max_output_vertices,
            }
    }

    /// Geometry output index buffer stride.
    #[must_use]
    pub fn get_geometry_output_index_buffer_stride(&self) -> i32 {
        self.get_geometry_output_index_buffer_stride_per_instance()
            * self.threads_per_input_primitive
    }

    /// Whether a per-location I/O variable needs **per-component** declarations
    /// (upstream splits an output into scalar components when transform feedback
    /// captures only some of them).
    ///
    /// Always `false`: the translator decorates whole `vec4` outputs with the
    /// `xfb_*` qualifiers / SPIR-V `Xfb` decorations (transform feedback is
    /// implemented for whole-output capture, the common case), so it never needs
    /// to split an output into per-component variables.
    #[must_use]
    #[allow(clippy::unused_self)]
    pub fn has_per_location_input_or_output_component(
        &self,
        _io_variable: IoVariable,
        _location: i32,
        _component: i32,
        _is_output: bool,
    ) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::ShaderDefinitions;
    use crate::enums::{OutputTopology, ShaderStage};
    use crate::program::GpuGraphicsState;
    use crate::translation::transform_feedback_output::TransformFeedbackOutput;

    #[test]
    fn transform_feedback_at_returns_captured_outputs_by_location() {
        let mut defs = ShaderDefinitions::graphics(
            ShaderStage::Vertex,
            GpuGraphicsState::default(),
            false,
            0,
            OutputTopology::TriangleStrip,
            0,
        );
        // No transform feedback -> nothing captured.
        assert!(defs.transform_feedback_at(0).is_none());

        // Capture the vec4 at location 1 (word offset 4) into buffer 2.
        let mut outputs = vec![TransformFeedbackOutput::default(); 0xc0];
        outputs[4] = TransformFeedbackOutput::new(2, 16, 32);
        defs.transform_feedback_outputs = outputs;

        let tf = defs
            .transform_feedback_at(1)
            .expect("location 1 is captured");
        assert_eq!((tf.buffer, tf.offset, tf.stride), (2, 16, 32));
        // Location 0 (word offset 0) is still default/invalid -> None.
        assert!(defs.transform_feedback_at(0).is_none());
        // A negative location is rejected without panicking.
        assert!(defs.transform_feedback_at(-1).is_none());
    }

    #[test]
    fn user_defined_and_fragment_output_types_honor_graphics_state() {
        use crate::enums::AttributeType;
        use crate::translation::aggregate_type::AggregateType;

        let mut gs = GpuGraphicsState::default();
        gs.attribute_types[0] = AttributeType::SSCALED;
        gs.attribute_types[1] = AttributeType::USCALED;
        gs.attribute_types[2] = AttributeType::SINT;
        gs.attribute_types[3] = AttributeType::UINT;
        gs.attribute_types[4] = AttributeType::FLOAT;
        gs.fragment_output_types[0] = AttributeType::SINT;
        gs.fragment_output_types[1] = AttributeType::UINT;
        gs.fragment_output_types[2] = AttributeType::FLOAT;

        let mut vs = ShaderDefinitions::graphics(
            ShaderStage::Vertex,
            gs.clone(),
            false,
            0,
            OutputTopology::TriangleStrip,
            0,
        );
        vs.supports_scaled_vertex_formats = false;
        assert_eq!(
            vs.get_user_defined_type(0, false),
            AggregateType::VECTOR4 | AggregateType::S32
        );
        assert_eq!(
            vs.get_user_defined_type(1, false),
            AggregateType::VECTOR4 | AggregateType::U32
        );
        assert_eq!(
            vs.get_user_defined_type(2, false),
            AggregateType::VECTOR4 | AggregateType::S32
        );
        assert_eq!(
            vs.get_user_defined_type(3, false),
            AggregateType::VECTOR4 | AggregateType::U32
        );
        assert_eq!(
            vs.get_user_defined_type(4, false),
            AggregateType::VECTOR4 | AggregateType::FP32
        );
        // Vertex outputs and non-vertex stages stay FP32.
        assert_eq!(
            vs.get_user_defined_type(0, true),
            AggregateType::VECTOR4 | AggregateType::FP32
        );
        vs.supports_scaled_vertex_formats = true;
        assert_eq!(
            vs.get_user_defined_type(0, false),
            AggregateType::VECTOR4 | AggregateType::FP32
        );
        assert_eq!(
            vs.get_user_defined_type(1, false),
            AggregateType::VECTOR4 | AggregateType::FP32
        );

        let fs = ShaderDefinitions::graphics(
            ShaderStage::Fragment,
            gs,
            false,
            0,
            OutputTopology::TriangleStrip,
            0,
        );
        assert_eq!(
            fs.get_fragment_output_color_type(0),
            AggregateType::VECTOR4 | AggregateType::S32
        );
        assert_eq!(
            fs.get_fragment_output_color_type(1),
            AggregateType::VECTOR4 | AggregateType::U32
        );
        assert_eq!(
            fs.get_fragment_output_color_type(2),
            AggregateType::VECTOR4 | AggregateType::FP32
        );
    }

    #[test]
    fn gp_passthrough_clamps_invocations_and_derives_output_topology() {
        use crate::enums::InputTopology;

        let cases = [
            (InputTopology::Points, OutputTopology::PointList, 1),
            (InputTopology::Lines, OutputTopology::LineStrip, 2),
            (InputTopology::LinesAdjacency, OutputTopology::LineStrip, 2),
            (InputTopology::Triangles, OutputTopology::TriangleStrip, 3),
            (
                InputTopology::TrianglesAdjacency,
                OutputTopology::TriangleStrip,
                3,
            ),
        ];

        for (in_topo, expected_out_topo, expected_verts) in cases {
            let gs = GpuGraphicsState {
                topology: in_topo,
                ..GpuGraphicsState::default()
            };
            // Simulate Maxwell/Ampere passthrough GS SPH where cw2 invocations == 0
            // and cw3 output_topology == 0 (parsed as PointList).
            let defs = ShaderDefinitions::graphics(
                ShaderStage::Geometry,
                gs,
                true,
                0,
                OutputTopology::PointList,
                0,
            );
            assert_eq!(defs.threads_per_input_primitive, 1);
            assert_eq!(defs.output_topology, expected_out_topo);
            assert_eq!(defs.max_output_vertices, expected_verts);
        }

        // Verify viewport-mask expansion still splits invocations cleanly from clamped 1.
        let gs = GpuGraphicsState {
            topology: InputTopology::Triangles,
            ..GpuGraphicsState::default()
        };
        let mut defs_single = ShaderDefinitions::graphics(
            ShaderStage::Geometry,
            gs.clone(),
            true,
            0,
            OutputTopology::PointList,
            0,
        );
        let (vp_per_inv_0, split_0) = defs_single.expand_gp_passthrough_viewport_mask_vertices(0);
        assert_eq!(vp_per_inv_0, 16);
        assert!(!split_0);
        assert_eq!(defs_single.threads_per_input_primitive, 1);
        assert_eq!(defs_single.max_output_vertices, 48);

        let mut defs_split = ShaderDefinitions::graphics(
            ShaderStage::Geometry,
            gs,
            true,
            0,
            OutputTopology::PointList,
            0,
        );
        let (vp_per_inv_4, split_4) = defs_split.expand_gp_passthrough_viewport_mask_vertices(4);
        assert_eq!(vp_per_inv_4, 11);
        assert!(split_4);
        assert_eq!(defs_split.threads_per_input_primitive, 2);
        assert_eq!(defs_split.max_output_vertices, 33);
    }
}
