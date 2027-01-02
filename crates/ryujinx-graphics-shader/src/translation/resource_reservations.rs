// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Resource binding reservations for vertex-as-compute and transform feedback.
//!
//! Tracks reserved constant/storage buffer, texture, and image bindings
//! that are consumed by built-in features (TFE emulation, vertex-as-compute)
//! before user shader bindings are allocated.

use std::collections::HashMap;

use crate::descriptors::SetBindingPair;
use crate::gpu_accessor::GpuAccessor;
use crate::ir::{IoVariable, StorageKind};
use crate::structured_ir::IoDefinition;
use crate::translation::io_usage::IoUsage;

/// Number of transform-feedback emulation storage buffers.
pub const TFE_BUFFERS_COUNT: i32 = 4;

/// Maximum number of vertex buffer textures for vertex-as-compute.
pub const MAX_VERTEX_BUFFER_TEXTURES: i32 = 32;

/// Texture set index (TODO: get from GPU accessor).
const TEXTURE_SET_INDEX: i32 = 2;

/// Tracks reserved resource bindings for built-in features.
// `Clone` lets shader-as-compute variants be handed to the draw state by value
// (the C# side shares them by reference).
#[derive(Clone)]
#[allow(clippy::struct_excessive_bools)]
pub struct ResourceReservations {
    /// Constant buffer binding for `VertexInfoBuffer`.
    pub vertex_info_constant_buffer_binding: i32,
    /// Storage buffer binding for vertex output.
    pub vertex_output_storage_buffer_binding: i32,
    /// Storage buffer binding for geometry vertex output.
    pub geometry_vertex_output_storage_buffer_binding: i32,
    /// Storage buffer binding for geometry index output.
    pub geometry_index_output_storage_buffer_binding: i32,
    /// Texture binding for the index buffer.
    pub index_buffer_texture_binding: i32,
    /// Texture binding for the topology remap buffer.
    pub topology_remap_buffer_texture_binding: i32,
    /// Number of reserved constant buffers.
    pub reserved_constant_buffers: i32,
    /// Number of reserved storage buffers.
    pub reserved_storage_buffers: i32,
    /// Number of reserved textures.
    pub reserved_textures: i32,
    /// Number of reserved images.
    pub reserved_images: i32,
    /// Number of input elements per invocation (vertex-as-compute).
    pub input_size_per_invocation: i32,
    /// Number of output elements per invocation (vertex-as-compute).
    pub output_size_per_invocation: i32,

    tfe_buffer_sb_base_binding: i32,
    vertex_buffer_texture_base_binding: i32,
    offsets: HashMap<IoDefinition, i32>,
}

impl ResourceReservations {
    /// Creates reservations for TFE and/or vertex-as-compute features.
    #[must_use]
    #[allow(clippy::cast_possible_wrap)]
    pub fn new(is_transform_feedback_emulated: bool, vertex_as_compute: bool) -> Self {
        let mut r = Self {
            vertex_info_constant_buffer_binding: 0,
            vertex_output_storage_buffer_binding: 0,
            geometry_vertex_output_storage_buffer_binding: 0,
            geometry_index_output_storage_buffer_binding: 0,
            index_buffer_texture_binding: 0,
            topology_remap_buffer_texture_binding: 0,
            reserved_constant_buffers: 1,
            reserved_storage_buffers: 0,
            reserved_textures: 0,
            reserved_images: 0,
            input_size_per_invocation: 0,
            output_size_per_invocation: 0,
            tfe_buffer_sb_base_binding: 0,
            vertex_buffer_texture_base_binding: 0,
            offsets: HashMap::new(),
        };

        if is_transform_feedback_emulated {
            r.tfe_buffer_sb_base_binding = r.reserved_storage_buffers;
            r.reserved_storage_buffers = TFE_BUFFERS_COUNT;
        }

        if vertex_as_compute {
            r.vertex_info_constant_buffer_binding = r.reserved_constant_buffers;
            r.reserved_constant_buffers += 1;
            r.vertex_output_storage_buffer_binding = r.reserved_storage_buffers;
            r.reserved_storage_buffers += 1;
            r.geometry_vertex_output_storage_buffer_binding = r.reserved_storage_buffers;
            r.reserved_storage_buffers += 1;
            r.geometry_index_output_storage_buffer_binding = r.reserved_storage_buffers;
            r.reserved_storage_buffers += 1;
            r.index_buffer_texture_binding = r.reserved_textures;
            r.topology_remap_buffer_texture_binding = r.reserved_textures + 1;
            r.vertex_buffer_texture_base_binding = r.reserved_textures + 2;
            r.reserved_textures += 2 + MAX_VERTEX_BUFFER_TEXTURES;
        }

        r
    }

    /// Creates reservations with I/O offset maps for vertex-as-compute.
    #[must_use]
    pub fn with_io(
        gpu_accessor: &dyn GpuAccessor,
        is_transform_feedback_emulated: bool,
        vertex_as_compute: bool,
        vac_input: Option<IoUsage>,
        vac_output: IoUsage,
    ) -> Self {
        let mut r = Self::new(is_transform_feedback_emulated, vertex_as_compute);

        if vertex_as_compute {
            if let Some(input) = vac_input {
                r.input_size_per_invocation =
                    fill_io_offset_map(&mut r.offsets, gpu_accessor, StorageKind::Input, input);
            }
            r.output_size_per_invocation = fill_io_offset_map(
                &mut r.offsets,
                gpu_accessor,
                StorageKind::Output,
                vac_output,
            );
        }

        r
    }

    /// Output size in bytes per invocation.
    #[must_use]
    pub const fn output_size_in_bytes_per_invocation(&self) -> i32 {
        self.output_size_per_invocation * 4
    }

    /// Returns whether a variable is vector or array (position, clip distance).
    #[must_use]
    pub const fn is_vector_or_array_variable(variable: IoVariable) -> bool {
        matches!(variable, IoVariable::ClipDistance | IoVariable::Position)
    }

    /// Gets the storage buffer binding for a TFE buffer.
    #[must_use]
    pub const fn get_tfe_buffer_storage_buffer_binding(&self, buffer_index: i32) -> i32 {
        self.tfe_buffer_sb_base_binding + buffer_index
    }

    /// Gets the texture binding for a vertex buffer.
    #[must_use]
    pub const fn get_vertex_buffer_texture_binding(&self, va_location: i32) -> i32 {
        self.vertex_buffer_texture_base_binding + va_location
    }

    /// Gets the (set, binding) pair for a vertex buffer texture.
    #[must_use]
    pub const fn get_vertex_buffer_texture_set_and_binding(
        &self,
        va_location: i32,
    ) -> SetBindingPair {
        SetBindingPair::new(
            TEXTURE_SET_INDEX,
            self.get_vertex_buffer_texture_binding(va_location),
        )
    }

    /// Gets the (set, binding) pair for the index buffer texture.
    #[must_use]
    pub const fn get_index_buffer_texture_set_and_binding(&self) -> SetBindingPair {
        SetBindingPair::new(TEXTURE_SET_INDEX, self.index_buffer_texture_binding)
    }

    /// Gets the (set, binding) pair for the topology remap buffer texture.
    #[must_use]
    pub const fn get_topology_remap_buffer_texture_set_and_binding(&self) -> SetBindingPair {
        SetBindingPair::new(
            TEXTURE_SET_INDEX,
            self.topology_remap_buffer_texture_binding,
        )
    }

    /// Looks up the I/O offset for a user-defined variable.
    #[must_use]
    pub fn try_get_offset(
        &self,
        storage_kind: StorageKind,
        location: i32,
        component: i32,
    ) -> Option<i32> {
        self.offsets
            .get(&IoDefinition::new(
                storage_kind,
                IoVariable::UserDefined,
                location,
                component,
            ))
            .copied()
    }

    /// Looks up the I/O offset for a specific variable, location, and component.
    #[must_use]
    pub fn try_get_offset_var(
        &self,
        storage_kind: StorageKind,
        io_variable: IoVariable,
        location: i32,
        component: i32,
    ) -> Option<i32> {
        self.offsets
            .get(&IoDefinition::new(
                storage_kind,
                io_variable,
                location,
                component,
            ))
            .copied()
    }

    /// Looks up the I/O offset for a variable with only a component index.
    #[must_use]
    pub fn try_get_offset_component(
        &self,
        storage_kind: StorageKind,
        io_variable: IoVariable,
        component: i32,
    ) -> Option<i32> {
        self.offsets
            .get(&IoDefinition::new(storage_kind, io_variable, 0, component))
            .copied()
    }

    /// Looks up the I/O offset for a simple variable (no location/component).
    #[must_use]
    pub fn try_get_offset_simple(
        &self,
        storage_kind: StorageKind,
        io_variable: IoVariable,
    ) -> Option<i32> {
        self.offsets
            .get(&IoDefinition::simple(storage_kind, io_variable))
            .copied()
    }

    /// Returns a reference to the I/O offset map.
    #[must_use]
    pub const fn offsets(&self) -> &HashMap<IoDefinition, i32> {
        &self.offsets
    }
}

/// Fills the I/O offset map for a given storage kind and usage, returns total offset count.
#[allow(clippy::cast_possible_wrap)]
fn fill_io_offset_map(
    offsets: &mut HashMap<IoDefinition, i32>,
    gpu_accessor: &dyn GpuAccessor,
    storage_kind: StorageKind,
    vac_usage: IoUsage,
) -> i32 {
    let mut offset: i32 = 0;

    for c in 0..4 {
        offsets.insert(
            IoDefinition::new(storage_kind, IoVariable::Position, 0, c),
            offset,
        );
        offset += 1;
    }

    offsets.insert(
        IoDefinition::simple(storage_kind, IoVariable::PointSize),
        offset,
    );
    offset += 1;

    let mut clip_map = vac_usage.clip_distances_written;
    while clip_map != 0 {
        let index = clip_map.trailing_zeros();
        offsets.insert(
            IoDefinition::new(storage_kind, IoVariable::ClipDistance, 0, index as i32),
            offset,
        );
        offset += 1;
        clip_map &= !(1 << index);
    }

    if vac_usage.uses_rt_layer() {
        offsets.insert(
            IoDefinition::simple(storage_kind, IoVariable::Layer),
            offset,
        );
        offset += 1;
    }

    // Without host support, `generate_attribute_store` turns masks into indices.
    let supports_viewport_mask = gpu_accessor.query_host_supports_viewport_mask();
    let uses_viewport_index = vac_usage.uses_viewport_index()
        || (vac_usage.uses_viewport_mask() && !supports_viewport_mask);
    if uses_viewport_index && gpu_accessor.query_host_supports_viewport_index_vertex_tessellation()
    {
        offsets.insert(
            IoDefinition::simple(storage_kind, IoVariable::ViewportIndex),
            offset,
        );
        offset += 1;
    }

    if vac_usage.uses_viewport_mask() && supports_viewport_mask {
        offsets.insert(
            IoDefinition::simple(storage_kind, IoVariable::ViewportMask),
            offset,
        );
        offset += 1;
    }

    let mut ud_map = vac_usage.user_defined_map;
    while ud_map != 0 {
        let location = ud_map.trailing_zeros();
        for c in 0..4 {
            offsets.insert(
                IoDefinition::new(storage_kind, IoVariable::UserDefined, location as i32, c),
                offset,
            );
            offset += 1;
        }
        ud_map &= !(1 << location);
    }

    offset
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::translation::feature_flags::FeatureFlags;

    struct ViewportGpuAccessor {
        supports_index: bool,
        supports_mask: bool,
    }

    impl GpuAccessor for ViewportGpuAccessor {
        fn get_code(&self, _address: u64, _minimum_size: i32) -> &[u64] {
            &[]
        }

        fn create_constant_buffer_binding(&self, index: i32) -> SetBindingPair {
            SetBindingPair::new(0, index)
        }

        fn create_image_binding(&self, _count: i32, _is_buffer: bool) -> SetBindingPair {
            SetBindingPair::new(3, 0)
        }

        fn create_storage_buffer_binding(&self, index: i32) -> SetBindingPair {
            SetBindingPair::new(1, index)
        }

        fn create_texture_binding(&self, _count: i32, _is_buffer: bool) -> SetBindingPair {
            SetBindingPair::new(2, 0)
        }

        fn query_host_supports_viewport_index_vertex_tessellation(&self) -> bool {
            self.supports_index
        }

        fn query_host_supports_viewport_mask(&self) -> bool {
            self.supports_mask
        }

        fn query_sampler_array_length_from_pool(&self) -> i32 {
            0
        }

        fn query_texture_array_length_from_buffer(&self, _slot: i32) -> i32 {
            0
        }

        fn query_texture_array_length_from_pool(&self) -> i32 {
            0
        }
    }

    #[test]
    fn viewport_masks_reserve_what_the_host_supports() {
        // Whether the index and mask are supported, and then reserved.
        for (supported, reserved) in [
            ([false, false], [false, false]),
            ([false, true], [false, true]),
            ([true, false], [true, false]),
            ([true, true], [false, true]),
        ] {
            let accessor = ViewportGpuAccessor {
                supports_index: supported[0],
                supports_mask: supported[1],
            };
            let usage = IoUsage::new(FeatureFlags::VIEWPORT_MASK, 0, 0);
            let res = ResourceReservations::with_io(&accessor, false, true, None, usage);
            let variables = [IoVariable::ViewportIndex, IoVariable::ViewportMask];
            assert_eq!(
                variables.map(|variable| res
                    .try_get_offset_simple(StorageKind::Output, variable)
                    .is_some()),
                reserved
            );
        }
    }
}
