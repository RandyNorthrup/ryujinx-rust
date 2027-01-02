// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Specialization state updater.
//!
//! Tracks the current shader specialization state and signals when it
//! changes meaningfully, so the shader cache can be queried for a new
//! program variant.
//!
//! Corresponds to C# `Ryujinx.Graphics.Gpu.Engine.Threed.SpecializationStateUpdater`.

use std::sync::Arc;

use ryujinx_graphics_gal::{CompareOp, Format, PrimitiveTopology, Renderer};
use ryujinx_graphics_shader::enums::AttributeType;

use crate::constants::TOTAL_RENDER_TARGETS;
use crate::gpu_context::GpuContext;
use crate::shader::{
    CachedShaderProgram, GpuChannelGraphicsState, GpuChannelPoolState, ShaderCache, TessMode,
};

use super::state_enums::{VertexAttribSize, VertexAttribType};
use super::state_gal_structs::RtColorState;
use super::state_structs::{RtControl, VertexAttribState};

/// Maintains current specialization state and tracks whether it has changed.
pub struct SpecializationStateUpdater<R: Renderer> {
    /// GPU context reference.
    context: Arc<GpuContext<R>>,
    /// Current graphics specialization state.
    graphics: GpuChannelGraphicsState,
    /// Current pool state.
    pool: GpuChannelPoolState,
    /// Whether the active shader uses draw parameters.
    uses_draw_parameters: bool,
    /// Whether the active shader queries topology.
    uses_topology: bool,
    /// Whether state has changed since last check.
    changed: bool,
}

impl<R: Renderer + 'static> SpecializationStateUpdater<R> {
    /// Creates a new specialization state updater.
    pub fn new(context: Arc<GpuContext<R>>) -> Self {
        Self {
            context,
            graphics: GpuChannelGraphicsState::default(),
            pool: GpuChannelPoolState::new(0, 0, 0),
            uses_draw_parameters: false,
            uses_topology: false,
            changed: false,
        }
    }

    /// Signals that the specialization state has changed.
    const fn signal(&mut self) {
        self.changed = true;
    }

    /// Checks if the specialization state changed since last check, resetting the flag.
    pub const fn has_changed(&mut self) -> bool {
        if self.changed {
            self.changed = false;
            true
        } else {
            false
        }
    }

    /// Returns whether the specialization state changed since the last shader bind
    /// or `has_changed()` check without clearing the flag.
    #[inline]
    #[must_use]
    pub const fn is_changed(&self) -> bool {
        self.changed
    }

    /// Sets the active shader, clearing dirty state and recording
    /// if certain specializations are noteworthy.
    #[inline]
    pub const fn set_shader(&mut self, gs: &CachedShaderProgram) {
        self.uses_draw_parameters = gs.switch_summary.vs_uses_draw_parameters;
        self.uses_topology = gs.switch_summary.is_primitive_topology_queried;
        self.changed = false;
    }

    /// Returns reference to current graphics state.
    #[must_use]
    pub const fn graphics_state(&self) -> &GpuChannelGraphicsState {
        &self.graphics
    }

    /// Returns mutable reference to current graphics state.
    pub const fn graphics_state_mut(&mut self) -> &mut GpuChannelGraphicsState {
        &mut self.graphics
    }

    /// Returns reference to current pool state.
    #[must_use]
    pub const fn pool_state(&self) -> &GpuChannelPoolState {
        &self.pool
    }

    /// Returns mutable reference to current pool state.
    pub const fn pool_state_mut(&mut self) -> &mut GpuChannelPoolState {
        &mut self.pool
    }

    /// Sets early Z force enable state.
    pub const fn set_early_z_force(&mut self, value: bool) {
        if value != self.graphics.early_z_force {
            self.graphics.early_z_force = value;
            self.signal();
        }
    }

    /// Sets primitive topology of current draw.
    pub fn set_topology(&mut self, value: PrimitiveTopology) {
        if value != self.graphics.topology {
            self.graphics.topology = value;
            if self.uses_topology {
                self.signal();
            }
        }
    }

    /// Sets tessellation mode.
    pub const fn set_tessellation_mode(&mut self, value: TessMode) {
        if value.packed != self.graphics.tessellation_mode.packed {
            self.graphics.tessellation_mode = value;
            self.signal();
        }
    }

    /// Sets tessellation patch control points count.
    pub const fn set_patch_control_points(&mut self, value: u32) {
        if value != self.graphics.patch_control_points {
            self.graphics.patch_control_points = value;
            self.signal();
        }
    }

    /// Updates alpha-to-coverage state.
    pub const fn set_alpha_to_coverage_enable(&mut self, enable: bool, dither_enable: bool) {
        if enable != self.graphics.alpha_to_coverage_enable
            || dither_enable != self.graphics.alpha_to_coverage_dither_enable
        {
            self.graphics.alpha_to_coverage_enable = enable;
            self.graphics.alpha_to_coverage_dither_enable = dither_enable;
            self.signal();
        }
    }

    /// Sets whether the viewport transform is disabled.
    pub const fn set_viewport_transform_disable(&mut self, value: bool) {
        if value != self.graphics.viewport_transform_disable {
            self.graphics.viewport_transform_disable = value;
            self.signal();
        }
    }

    /// Sets depth mode (zero-to-one vs minus-one-to-one).
    pub const fn set_depth_mode(&mut self, value: bool) {
        if value != self.graphics.depth_mode {
            self.graphics.depth_mode = value;
            self.signal();
        }
    }

    /// Sets whether the point size is controlled by the shader.
    pub const fn set_program_point_size_enable(&mut self, value: bool) {
        if value != self.graphics.program_point_size_enable {
            self.graphics.program_point_size_enable = value;
            self.signal();
        }
    }

    /// Sets the fixed point size.
    pub fn set_point_size(&mut self, value: f32) {
        if value != self.graphics.point_size {
            self.graphics.point_size = value;
            self.signal();
        }
    }

    /// Updates alpha test specialization state.
    pub fn set_alpha_test(&mut self, enable: bool, reference: f32, op: CompareOp) {
        if enable != self.graphics.alpha_test_enable
            || reference.to_bits() != self.graphics.alpha_test_reference.to_bits()
            || op != self.graphics.alpha_test_compare
        {
            self.graphics.alpha_test_enable = enable;
            self.graphics.alpha_test_reference = reference;
            self.graphics.alpha_test_compare = op;
            self.signal();
        }
    }

    #[inline]
    fn resolve_attribute_type(
        attrib: VertexAttribState,
        supports_scaled_formats: bool,
        may_convert_vtg_to_compute: bool,
    ) -> AttributeType {
        let attr_type = attrib.unpack_type();
        let attr_size = attrib.unpack_size();

        let mut value = if supports_scaled_formats {
            match attr_type {
                VertexAttribType::Sint => AttributeType::SINT,
                VertexAttribType::Uint => AttributeType::UINT,
                _ => AttributeType::FLOAT,
            }
        } else {
            match attr_type {
                VertexAttribType::Sint => AttributeType::SINT,
                VertexAttribType::Uint => AttributeType::UINT,
                VertexAttribType::Uscaled => AttributeType::USCALED,
                VertexAttribType::Sscaled => AttributeType::SSCALED,
                _ => AttributeType::FLOAT,
            }
        };

        if may_convert_vtg_to_compute
            && (attr_size == VertexAttribSize::Rgb10A2 || attr_size == VertexAttribSize::Rg11B10)
        {
            value |= AttributeType::PACKED;

            if matches!(
                attr_type,
                VertexAttribType::Snorm | VertexAttribType::Sint | VertexAttribType::Sscaled
            ) {
                value |= AttributeType::PACKED_RGB10A2_SIGNED;
            }
        }

        value
    }

    /// Updates a single vertex attribute specialization type at `location`,
    /// signaling and returning `true` only if the resolved [`AttributeType`]
    /// actually changed.
    #[inline]
    pub fn set_attribute_type_at(&mut self, location: usize, attrib: VertexAttribState) -> bool {
        if location >= self.graphics.attribute_types.len() {
            return false;
        }
        let capabilities = self.context.capabilities();
        let may_convert_vtg_to_compute = ShaderCache::<R>::may_convert_vtg_to_compute(capabilities);
        let supports_scaled_formats =
            capabilities.supports_scaled_vertex_formats && !may_convert_vtg_to_compute;
        let value = Self::resolve_attribute_type(
            attrib,
            supports_scaled_formats,
            may_convert_vtg_to_compute,
        );
        if self.graphics.attribute_types[location] == value {
            false
        } else {
            self.graphics.attribute_types[location] = value;
            self.signal();
            true
        }
    }

    /// Updates vertex attribute types consumed by the shader.
    pub fn set_attribute_types(&mut self, state: &[VertexAttribState]) {
        let mut changed = false;
        let capabilities = self.context.capabilities();
        let may_convert_vtg_to_compute = ShaderCache::<R>::may_convert_vtg_to_compute(capabilities);
        let supports_scaled_formats =
            capabilities.supports_scaled_vertex_formats && !may_convert_vtg_to_compute;

        for (location, attrib) in state.iter().enumerate() {
            if location >= self.graphics.attribute_types.len() {
                break;
            }

            let value = Self::resolve_attribute_type(
                *attrib,
                supports_scaled_formats,
                may_convert_vtg_to_compute,
            );

            if self.graphics.attribute_types[location] != value {
                self.graphics.attribute_types[location] = value;
                changed = true;
            }
        }

        if changed {
            self.signal();
        }
    }

    /// Updates fragment output types based on render target state.
    pub fn set_fragment_output_types(&mut self, rt_control: RtControl, state: &[RtColorState]) {
        let mut changed = false;
        let count = rt_control.unpack_count() as usize;

        for index in 0..TOTAL_RENDER_TARGETS {
            let rt_index = rt_control.unpack_permutation_index(index as i32) as usize;

            if rt_index >= state.len() {
                continue;
            }

            let color_state = state[rt_index];

            if index < count && is_rt_enabled(&color_state) {
                let format: Format = color_state.format.convert().format;

                let attr_type = if format.is_int() {
                    if format.is_signed_int() {
                        AttributeType::SINT
                    } else {
                        AttributeType::UINT
                    }
                } else {
                    AttributeType::FLOAT
                };

                if self.graphics.fragment_output_types[index] != attr_type {
                    self.graphics.fragment_output_types[index] = attr_type;
                    changed = true;
                }
            }
        }

        if changed {
            let capabilities = self.context.capabilities();
            if capabilities.needs_fragment_output_specialization {
                self.signal();
            }
        }
    }

    /// Sets whether the draw writes base vertex/instance/draw index to CB0.
    pub const fn set_has_constant_buffer_draw_parameters(&mut self, value: bool) {
        if value != self.graphics.has_constant_buffer_draw_parameters {
            self.graphics.has_constant_buffer_draw_parameters = value;
            if self.uses_draw_parameters {
                self.signal();
            }
        }
    }

    /// Sets whether any storage buffer use is unaligned.
    /// Returns `true` if the state actually changed.
    pub const fn set_has_unaligned_storage_buffer(&mut self, value: bool) -> bool {
        if value == self.graphics.has_unaligned_storage_buffer {
            false
        } else {
            self.graphics.has_unaligned_storage_buffer = value;
            self.signal();
            true
        }
    }

    /// Sets the GPU pool state.
    pub fn set_pool_state(&mut self, state: GpuChannelPoolState) {
        if state != self.pool {
            self.pool = state;
            self.signal();
        }
    }

    /// Sets dual-source blend enabled state.
    pub const fn set_dual_source_blend_enabled(&mut self, enabled: bool) {
        if enabled != self.graphics.dual_source_blend_enable {
            self.graphics.dual_source_blend_enable = enabled;
            self.signal();
        }
    }

    /// Sets Y negate enabled state.
    pub const fn set_y_negate_enabled(&mut self, enabled: bool) {
        if enabled != self.graphics.y_negate_enabled {
            self.graphics.y_negate_enabled = enabled;
            self.signal();
        }
    }
}

/// Checks if a render target color state is enabled.
///
/// Colors are disabled by writing 0 to the format.
/// Inlined from `StateUpdater.IsRtEnabled`.
#[must_use]
pub const fn is_rt_enabled(color_state: &RtColorState) -> bool {
    color_state.format as u32 != 0 && color_state.width_or_stride != 0
}

// ===========================================================================
// Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::test_utils::MockRenderer;
    use crate::graphics_config::GraphicsConfig;

    fn make_context() -> Arc<GpuContext<MockRenderer>> {
        let config = GraphicsConfig::default();
        Arc::new(GpuContext::new(MockRenderer, config, Default::default()))
    }

    #[test]
    fn new_updater_not_changed() {
        let ctx = make_context();
        let mut updater = SpecializationStateUpdater::<MockRenderer>::new(ctx);
        assert!(!updater.has_changed());
    }

    #[test]
    fn signal_sets_changed() {
        let ctx = make_context();
        let mut updater = SpecializationStateUpdater::<MockRenderer>::new(ctx);
        updater.set_early_z_force(true);
        assert!(updater.has_changed());
        // Second call returns false (flag cleared).
        assert!(!updater.has_changed());
    }

    #[test]
    fn topology_signals_only_when_uses_topology() {
        let ctx = make_context();
        let mut updater = SpecializationStateUpdater::<MockRenderer>::new(ctx);

        // uses_topology is false by default.
        updater.set_topology(PrimitiveTopology::Lines);
        assert!(!updater.has_changed());

        // Manually set uses_topology.
        updater.uses_topology = true;
        updater.set_topology(PrimitiveTopology::Points);
        assert!(updater.has_changed());
    }

    #[test]
    fn set_topology_no_change_no_signal() {
        let ctx = make_context();
        let mut updater = SpecializationStateUpdater::<MockRenderer>::new(ctx);
        updater.uses_topology = true;
        // Default is Triangles.
        updater.set_topology(PrimitiveTopology::Triangles);
        assert!(!updater.has_changed());
    }

    #[test]
    fn depth_mode_change_signals() {
        let ctx = make_context();
        let mut updater = SpecializationStateUpdater::<MockRenderer>::new(ctx);
        updater.set_depth_mode(true);
        assert!(updater.has_changed());
        // Same value -- no signal.
        updater.set_depth_mode(true);
        assert!(!updater.has_changed());
    }

    #[test]
    fn tessellation_mode_change_signals() {
        let ctx = make_context();
        let mut updater = SpecializationStateUpdater::<MockRenderer>::new(ctx);
        updater.set_tessellation_mode(TessMode { packed: 0x15 });
        assert!(updater.has_changed());
        // Same value -- no signal.
        updater.set_tessellation_mode(TessMode { packed: 0x15 });
        assert!(!updater.has_changed());
    }

    #[test]
    fn point_size_change_signals() {
        let ctx = make_context();
        let mut updater = SpecializationStateUpdater::<MockRenderer>::new(ctx);
        updater.set_point_size(2.0);
        assert!(updater.has_changed());
        // Same value -- no signal.
        updater.set_point_size(2.0);
        assert!(!updater.has_changed());
    }

    #[test]
    fn alpha_test_signals_only_on_change() {
        let ctx = make_context();
        let mut updater = SpecializationStateUpdater::<MockRenderer>::new(ctx);
        updater.set_alpha_test(true, 0.5, CompareOp::Less);
        assert!(updater.has_changed());
        // Same values must NOT spuriously signal.
        updater.set_alpha_test(true, 0.5, CompareOp::Less);
        assert!(!updater.has_changed());
        // Changing reference, compare op, or enable must signal.
        updater.set_alpha_test(true, 0.25, CompareOp::Less);
        assert!(updater.has_changed());
        updater.set_alpha_test(true, 0.25, CompareOp::Greater);
        assert!(updater.has_changed());
        updater.set_alpha_test(false, 0.25, CompareOp::Greater);
        assert!(updater.has_changed());
    }

    #[test]
    fn early_z_force_and_alpha_to_coverage_signal_only_on_change() {
        let ctx = make_context();
        let mut updater = SpecializationStateUpdater::<MockRenderer>::new(ctx);

        // Default early_z_force is false -> writing false must not signal.
        updater.set_early_z_force(false);
        assert!(!updater.has_changed());
        updater.set_early_z_force(true);
        assert!(updater.has_changed());
        updater.set_early_z_force(true);
        assert!(!updater.has_changed());

        // Default alpha_to_coverage is (false, false).
        updater.set_alpha_to_coverage_enable(false, false);
        assert!(!updater.has_changed());
        updater.set_alpha_to_coverage_enable(true, false);
        assert!(updater.has_changed());
        updater.set_alpha_to_coverage_enable(true, false);
        assert!(!updater.has_changed());
        updater.set_alpha_to_coverage_enable(true, true);
        assert!(updater.has_changed());
        updater.set_alpha_to_coverage_enable(true, true);
        assert!(!updater.has_changed());
    }

    #[test]
    fn set_attribute_type_at_signals_only_on_effective_type_change() {
        let ctx = make_context();
        ctx.set_gpu_thread();
        let mut updater = SpecializationStateUpdater::<MockRenderer>::new(ctx);
        // Float attribute (type = 7 in bits 27..30) matches default FLOAT -> no change.
        let float_attr = VertexAttribState {
            attribute: (VertexAttribType::Float as u32) << 27,
        };
        assert!(!updater.set_attribute_type_at(0, float_attr));
        assert!(!updater.has_changed());

        // Switch slot 0 to Sint (type = 3 in bits 27..30) -> signals and returns true.
        let sint_attr = VertexAttribState {
            attribute: (VertexAttribType::Sint as u32) << 27,
        };
        assert!(updater.set_attribute_type_at(0, sint_attr));
        assert!(updater.has_changed());
        assert_eq!(
            updater.graphics_state().attribute_types[0],
            AttributeType::SINT
        );

        // Repeating Sint at slot 0 must NOT signal again.
        assert!(!updater.set_attribute_type_at(0, sint_attr));
        assert!(!updater.has_changed());

        // Out-of-bounds location returns false cleanly.
        assert!(!updater.set_attribute_type_at(99, sint_attr));
        assert!(!updater.has_changed());
    }

    #[test]
    fn set_has_unaligned_storage_buffer_returns_changed() {
        let ctx = make_context();
        let mut updater = SpecializationStateUpdater::<MockRenderer>::new(ctx);
        assert!(updater.set_has_unaligned_storage_buffer(true));
        assert!(updater.has_changed());
        assert!(!updater.set_has_unaligned_storage_buffer(true));
    }

    #[test]
    fn pool_state_change_signals() {
        let ctx = make_context();
        let mut updater = SpecializationStateUpdater::<MockRenderer>::new(ctx);
        updater.set_pool_state(GpuChannelPoolState {
            texture_pool_gpu_va: 0x1000,
            texture_pool_maximum_id: 64,
            texture_buffer_index: 2,
        });
        assert!(updater.has_changed());
    }

    #[test]
    fn has_constant_buffer_draw_parameters_signals_when_used() {
        let ctx = make_context();
        let mut updater = SpecializationStateUpdater::<MockRenderer>::new(ctx);

        // uses_draw_parameters is false -- no signal.
        updater.set_has_constant_buffer_draw_parameters(true);
        assert!(!updater.has_changed());

        // Enable draw parameters usage.
        updater.uses_draw_parameters = true;
        updater.set_has_constant_buffer_draw_parameters(false);
        assert!(updater.has_changed());
    }

    #[test]
    fn dual_source_blend_change_signals() {
        let ctx = make_context();
        let mut updater = SpecializationStateUpdater::<MockRenderer>::new(ctx);
        updater.set_dual_source_blend_enabled(true);
        assert!(updater.has_changed());
    }

    #[test]
    fn y_negate_change_signals() {
        let ctx = make_context();
        let mut updater = SpecializationStateUpdater::<MockRenderer>::new(ctx);
        updater.set_y_negate_enabled(true);
        assert!(updater.has_changed());
    }

    #[test]
    fn is_rt_enabled_checks() {
        use crate::engine::types::ColorFormat;

        let enabled = RtColorState {
            address: Default::default(),
            width_or_stride: 256,
            height: 128,
            format: ColorFormat::R8G8B8A8Unorm,
            memory_layout: Default::default(),
            depth: 1,
            layer_size: 0,
            base_layer: 0,
            unknown_0x24: 0,
            padding: [0; 6],
        };
        assert!(is_rt_enabled(&enabled));

        // Stride zero -- disabled.
        let mut disabled = enabled;
        disabled.width_or_stride = 0;
        assert!(!is_rt_enabled(&disabled));
    }
}
