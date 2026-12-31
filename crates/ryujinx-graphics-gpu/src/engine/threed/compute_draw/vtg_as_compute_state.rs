// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Vertex, tessellation and geometry as compute shader state.
//!
//! Mirrors C# `Ryujinx.Graphics.Gpu.Engine.Threed.ComputeDraw.VtgAsComputeState`.
//!
//! Design notes (Rust divergences from the C# back-reference style):
//!
//! * Where C# holds `GpuContext`, `GpuChannel` and
//!   `DeviceStateWithShadow<ThreedClassState>` references, the Rust state
//!   borrows the renderer, host [`Capabilities`], device state,
//!   [`MemoryManager`] and [`BufferCache`] for the duration of the draw.
//! * C# `RunFragment` calls `engine.ForceStateDirtyByIndex` with
//!   `StateUpdater.IndexBufferStateIndex` / `PrimitiveRestartStateIndex`; the
//!   Rust port reports the same information through the
//!   [`ForcedDirtyState`] callback so the caller can invalidate whatever
//!   host-state tracking it owns.
//! * Host programs are pre-resolved to the renderer's concrete
//!   `R::Program` (via `Program::as_any`) by the caller, since the GAL
//!   pipeline binds concrete program types.

use core::mem::{offset_of, size_of};

use ryujinx_common::utilities::bit_utils;
use ryujinx_graphics_gal::{
    BufferAssignment, BufferRange, Capabilities, Format, IndexType, Pipeline, PrimitiveTopology,
    Renderer, ShaderStage, Texture,
};
use ryujinx_graphics_shader::constants::VertexInfoBuffer;
use ryujinx_graphics_shader::translation::resource_reservations::ResourceReservations;

use super::vtg_as_compute_context::{VtgAsComputeContext, get_primitives_count};
use crate::constants;
use crate::engine::device_state_with_shadow::DeviceStateWithShadow;
use crate::engine::threed::state_gal_structs::IndexBufferState;
use crate::engine::threed::state_structs::{VertexAttribState, VertexBufferState};
use crate::engine::threed::threed_class_state::ThreedClassState;
use crate::engine::types::{Boolean32, GpuVa};
use crate::image::format_table::try_get_single_component_attrib_format;
use crate::memory::BufferStage;
use crate::memory::buffer_cache::BufferCache;
use crate::memory::memory_manager::MemoryManager;
use crate::shader::ShaderAsCompute;

/// Compute shader local workgroup size used by the converted shaders.
///
/// Mirrors C# `VtgAsComputeState.ComputeLocalSize`.
const COMPUTE_LOCAL_SIZE: i32 = 32;

/// Host pipeline state that the compute-draw fragment stage overwrites
/// behind the engine's back and that must be re-applied before the next
/// regular draw.
///
/// Mirrors the C# `engine.ForceStateDirtyByIndex(StateUpdater.*Index)` calls
/// at the end of `VtgAsComputeState.RunFragment`: the caller receives one
/// callback per disturbed state group and forces the matching group dirty on
/// its state updater.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ForcedDirtyState {
    /// The index buffer binding was overwritten
    /// (C# `StateUpdater.IndexBufferStateIndex`).
    IndexBuffer,
    /// The primitive restart state was overwritten
    /// (C# `StateUpdater.PrimitiveRestartStateIndex`).
    PrimitiveRestart,
}

/// Vertex, tessellation and geometry as compute shader state.
///
/// Mirrors C# `Ryujinx.Graphics.Gpu.Engine.Threed.ComputeDraw.VtgAsComputeState`.
pub struct VtgAsComputeState<'a, R: Renderer> {
    renderer: &'a R,
    capabilities: &'a Capabilities,
    state: &'a DeviceStateWithShadow<ThreedClassState>,
    memory_manager: &'a MemoryManager,
    buffer_cache: &'a mut BufferCache,
    vac_context: &'a mut VtgAsComputeContext<R>,
    vertex_as_compute: &'a ShaderAsCompute,
    vertex_program: &'a R::Program,
    geometry_as_compute: Option<&'a ShaderAsCompute>,
    geometry_program: Option<&'a R::Program>,
    vertex_passthrough_program: &'a R::Program,
    topology: PrimitiveTopology,
    count: i32,
    instance_count: i32,
    first_index: i32,
    first_vertex: i32,
    first_instance: i32,
    indexed: bool,

    vertex_data_offset: i32,
    vertex_data_size: i32,
    geometry_vertex_data_offset: i32,
    geometry_vertex_data_size: i32,
    geometry_index_data_offset: i32,
    geometry_index_data_size: i32,
    geometry_index_data_count: i32,
}

impl<'a, R: Renderer> VtgAsComputeState<'a, R> {
    /// Creates a new vertex, tessellation and geometry as compute shader
    /// state, reserving the output buffer sub-regions for the draw.
    ///
    /// Mirrors the C# `VtgAsComputeState` constructor. `vertex_program`,
    /// `geometry_program` and `vertex_passthrough_program` are the host
    /// programs of `vertex_as_compute`, `geometry_as_compute` and the vertex
    /// passthrough shader, pre-resolved to the renderer's concrete program
    /// type.
    #[allow(clippy::similar_names)]
    pub fn new(
        renderer: &'a R,
        capabilities: &'a Capabilities,
        state: &'a DeviceStateWithShadow<ThreedClassState>,
        memory_manager: &'a MemoryManager,
        buffer_cache: &'a mut BufferCache,
        vac_context: &'a mut VtgAsComputeContext<R>,
        vertex_as_compute: &'a ShaderAsCompute,
        vertex_program: &'a R::Program,
        geometry_as_compute: Option<&'a ShaderAsCompute>,
        geometry_program: Option<&'a R::Program>,
        vertex_passthrough_program: &'a R::Program,
        topology: PrimitiveTopology,
        count: i32,
        instance_count: i32,
        first_index: i32,
        first_vertex: i32,
        first_instance: i32,
        indexed: bool,
    ) -> Self {
        // C# performs this arithmetic in an unchecked context; use wrapping
        // operations so pathological register values match its behavior.
        let vertex_data_size = vertex_as_compute
            .reservations
            .output_size_in_bytes_per_invocation()
            .wrapping_mul(count)
            .wrapping_mul(instance_count);

        let (vertex_data_offset, vertex_data_size) =
            vac_context.get_vertex_data_buffer(renderer, capabilities, vertex_data_size);

        let mut geometry_vertex_data_offset = 0;
        let mut geometry_vertex_data_size = 0;
        let mut geometry_index_data_offset = 0;
        let mut geometry_index_data_size = 0;
        let mut geometry_index_data_count = 0;

        if let Some(geometry) = geometry_as_compute {
            let total_primitives_count =
                get_primitives_count(topology, count).wrapping_mul(instance_count);
            let max_complete_strips = get_max_complete_strips(
                geometry.info.geometry_vertices_per_primitive,
                geometry.info.geometry_max_output_vertices,
            );
            let total_vertices_count = total_primitives_count
                .wrapping_mul(geometry.info.geometry_max_output_vertices)
                .wrapping_mul(geometry.info.threads_per_input_primitive);
            let geometry_vb_data_size = total_vertices_count
                .wrapping_mul(geometry.reservations.output_size_in_bytes_per_invocation());
            let geometry_ib_data_count = total_vertices_count
                .wrapping_add(total_primitives_count.wrapping_mul(max_complete_strips));
            let geometry_ib_data_size =
                geometry_ib_data_count.wrapping_mul(size_of::<u32>() as i32);

            (geometry_vertex_data_offset, geometry_vertex_data_size) = vac_context
                .get_geometry_vertex_data_buffer(renderer, capabilities, geometry_vb_data_size);
            (geometry_index_data_offset, geometry_index_data_size) = vac_context
                .get_geometry_index_data_buffer(renderer, capabilities, geometry_ib_data_size);

            geometry_index_data_count = geometry_ib_data_count;
        }

        Self {
            renderer,
            capabilities,
            state,
            memory_manager,
            buffer_cache,
            vac_context,
            vertex_as_compute,
            vertex_program,
            geometry_as_compute,
            geometry_program,
            vertex_passthrough_program,
            topology,
            count,
            instance_count,
            first_index,
            first_vertex,
            first_instance,
            indexed,
            vertex_data_offset,
            vertex_data_size,
            geometry_vertex_data_offset,
            geometry_vertex_data_size,
            geometry_index_data_offset,
            geometry_index_data_size,
            geometry_index_data_count,
        }
    }

    /// Emulates the vertex stage using compute.
    ///
    /// Mirrors C# `VtgAsComputeState.RunVertex`.
    pub fn run_vertex(&mut self) {
        self.renderer.pipeline().set_program(self.vertex_program);

        let primitives_count = get_primitives_count(self.topology, self.count);

        self.vac_context
            .vertex_info_buffer_updater
            .set_vertex_counts(
                self.count,
                self.instance_count,
                self.first_vertex,
                self.first_instance,
            );
        self.vac_context
            .vertex_info_buffer_updater
            .set_geometry_counts(primitives_count);

        let vertex_as_compute = self.vertex_as_compute;

        for index in 0..constants::TOTAL_VERTEX_ATTRIBS {
            let vertex_attrib: VertexAttribState = self.state.field(
                offset_of!(ThreedClassState, vertex_attrib_state)
                    + index * size_of::<VertexAttribState>(),
            );

            let (format, components_count) =
                try_get_single_component_attrib_format(vertex_attrib.unpack_format())
                    .unwrap_or_else(|| {
                        tracing::debug!(
                            target: "gpu",
                            "Invalid attribute format 0x{:X}.",
                            vertex_attrib.unpack_format()
                        );

                        // Matches C# `vertexAttrib.UnpackType()` on the raw
                        // type bits (`Sint` = 3, `Uint` = 4); matching the
                        // raw value avoids transmuting reserved encodings.
                        let format = match (vertex_attrib.attribute >> 27) & 7 {
                            3 => Format::R32Sint,
                            4 => Format::R32Uint,
                            _ => Format::R32Float,
                        };

                        (format, 4)
                    });

            if vertex_attrib.unpack_is_constant() {
                self.vac_context
                    .vertex_info_buffer_updater
                    .set_vertex_stride(index, 0, components_count);
                self.vac_context
                    .vertex_info_buffer_updater
                    .set_vertex_offset(index, 0, 0);
                self.set_dummy_buffer_texture(&vertex_as_compute.reservations, index, format);
                continue;
            }

            let buffer_index = vertex_attrib.unpack_buffer_index() as usize;

            let end_address: GpuVa = self.state.field(
                offset_of!(ThreedClassState, vertex_buffer_end_address)
                    + buffer_index * size_of::<GpuVa>(),
            );
            let vertex_buffer: VertexBufferState = self.state.field(
                offset_of!(ThreedClassState, vertex_buffer_state)
                    + buffer_index * size_of::<VertexBufferState>(),
            );
            let instanced = self.state.field::<u32>(
                offset_of!(ThreedClassState, vertex_buffer_instanced)
                    + buffer_index * size_of::<Boolean32>(),
            ) != 0;

            let address = vertex_buffer.address.pack();

            if !vertex_buffer.unpack_enable() || !self.memory_manager.is_mapped(address) {
                self.vac_context
                    .vertex_info_buffer_updater
                    .set_vertex_stride(index, 0, components_count);
                self.vac_context
                    .vertex_info_buffer_updater
                    .set_vertex_offset(index, 0, 0);
                self.set_dummy_buffer_texture(&vertex_as_compute.reservations, index, format);
                continue;
            }

            let vb_stride = vertex_buffer.unpack_stride();
            let vb_size = self.get_vertex_buffer_size(
                address,
                end_address.pack(),
                vb_stride,
                self.indexed,
                instanced,
                self.first_vertex,
                self.count,
            );

            let attribute_offset = vertex_attrib.unpack_offset() as u64;
            let component_size = format.scalar_size();

            let address = address.wrapping_add(attribute_offset);

            let misalign = address & (self.capabilities.texture_buffer_offset_alignment as u64 - 1);

            let vb_size = align(
                vb_size
                    .wrapping_sub(attribute_offset)
                    .wrapping_add(misalign),
                component_size,
            );

            self.set_buffer_texture(
                &vertex_as_compute.reservations,
                index,
                format,
                address - misalign,
                vb_size,
            );

            self.vac_context
                .vertex_info_buffer_updater
                .set_vertex_stride(index, vb_stride / component_size, components_count);
            self.vac_context
                .vertex_info_buffer_updater
                .set_vertex_offset(
                    index,
                    misalign as i32 / component_size,
                    if instanced { vertex_buffer.divisor } else { 0 },
                );
        }

        if self.indexed {
            let ib_offset = self.set_index_buffer_texture(
                &vertex_as_compute.reservations,
                self.first_index,
                self.count,
            );
            self.vac_context
                .vertex_info_buffer_updater
                .set_index_buffer_offset(ib_offset);
        } else {
            self.set_sequential_index_buffer_texture(&vertex_as_compute.reservations, self.count);
            self.vac_context
                .vertex_info_buffer_updater
                .set_index_buffer_offset(0);
        }

        let vertex_info_binding = vertex_as_compute
            .reservations
            .vertex_info_constant_buffer_binding;
        let vertex_info_range = BufferRange::new(
            self.vac_context.vertex_info_buffer_updater.handle(),
            0,
            VertexInfoBuffer::REQUIRED_SIZE as i32,
        );
        self.renderer
            .pipeline()
            .set_uniform_buffers(&[BufferAssignment::new(
                vertex_info_binding,
                vertex_info_range,
            )]);

        let vertex_data_binding = vertex_as_compute
            .reservations
            .vertex_output_storage_buffer_binding;
        let vertex_data_range = self.vac_context.get_vertex_data_buffer_range(
            self.vertex_data_offset,
            self.vertex_data_size,
            true,
        );
        self.renderer
            .pipeline()
            .set_storage_buffers(&[BufferAssignment::new(
                vertex_data_binding,
                vertex_data_range,
            )]);

        self.vac_context
            .vertex_info_buffer_updater
            .commit(self.renderer);

        self.renderer.pipeline().dispatch_compute(
            bit_utils::div_round_up_i32(self.count, COMPUTE_LOCAL_SIZE),
            bit_utils::div_round_up_i32(self.instance_count, COMPUTE_LOCAL_SIZE),
            1,
        );
    }

    /// Emulates the geometry stage using compute, if it exists, otherwise
    /// does nothing.
    ///
    /// Mirrors C# `VtgAsComputeState.RunGeometry`.
    pub fn run_geometry(&mut self) {
        let (Some(geometry_as_compute), Some(geometry_program)) =
            (self.geometry_as_compute, self.geometry_program)
        else {
            return;
        };

        let primitives_count = get_primitives_count(self.topology, self.count);

        self.vac_context
            .vertex_info_buffer_updater
            .set_vertex_counts(
                self.count,
                self.instance_count,
                self.first_vertex,
                self.first_instance,
            );
        self.vac_context
            .vertex_info_buffer_updater
            .set_geometry_counts(primitives_count);
        self.vac_context
            .vertex_info_buffer_updater
            .commit(self.renderer);

        let vertex_info_binding = self
            .vertex_as_compute
            .reservations
            .vertex_info_constant_buffer_binding;
        let vertex_info_range = BufferRange::new(
            self.vac_context.vertex_info_buffer_updater.handle(),
            0,
            VertexInfoBuffer::REQUIRED_SIZE as i32,
        );
        self.renderer
            .pipeline()
            .set_uniform_buffers(&[BufferAssignment::new(
                vertex_info_binding,
                vertex_info_range,
            )]);

        let vertex_data_binding = self
            .vertex_as_compute
            .reservations
            .vertex_output_storage_buffer_binding;

        // Wait until compute is done.
        // TODO: Batch compute and draw operations to avoid pipeline stalls.
        self.renderer.pipeline().barrier();
        self.renderer.pipeline().set_program(geometry_program);

        self.set_topology_remap_buffer_texture(
            &geometry_as_compute.reservations,
            self.topology,
            self.count,
        );

        let geometry_vb_binding = geometry_as_compute
            .reservations
            .geometry_vertex_output_storage_buffer_binding;
        let geometry_ib_binding = geometry_as_compute
            .reservations
            .geometry_index_output_storage_buffer_binding;

        let vertex_data_range = self.vac_context.get_vertex_data_buffer_range(
            self.vertex_data_offset,
            self.vertex_data_size,
            false,
        );
        let vertex_buffer = self.vac_context.get_geometry_vertex_data_buffer_range(
            self.geometry_vertex_data_offset,
            self.geometry_vertex_data_size,
            true,
        );
        let index_buffer = self.vac_context.get_geometry_index_data_buffer_range(
            self.geometry_index_data_offset,
            self.geometry_index_data_size,
            true,
        );

        self.renderer.pipeline().set_storage_buffers(&[
            BufferAssignment::new(vertex_data_binding, vertex_data_range),
            BufferAssignment::new(geometry_vb_binding, vertex_buffer),
            BufferAssignment::new(geometry_ib_binding, index_buffer),
        ]);

        self.renderer.pipeline().dispatch_compute(
            bit_utils::div_round_up_i32(primitives_count, COMPUTE_LOCAL_SIZE),
            bit_utils::div_round_up_i32(self.instance_count, COMPUTE_LOCAL_SIZE),
            geometry_as_compute.info.threads_per_input_primitive,
        );
    }

    /// Performs a draw using the data produced on the vertex, tessellation
    /// and geometry stages, if rasterizer discard is disabled.
    ///
    /// Mirrors C# `VtgAsComputeState.RunFragment`; `force_state_dirty`
    /// replaces the C# `engine.ForceStateDirtyByIndex` calls (see
    /// [`ForcedDirtyState`]).
    pub fn run_fragment(&mut self, force_state_dirty: &mut dyn FnMut(ForcedDirtyState)) {
        let tf_enabled = self
            .state
            .field::<u32>(offset_of!(ThreedClassState, tf_enable))
            != 0;
        let rasterize_enable = self
            .state
            .field::<u32>(offset_of!(ThreedClassState, rasterize_enable))
            != 0;

        if !rasterize_enable && (!tf_enabled || !self.capabilities.supports_transform_feedback) {
            // No need to run fragment if rasterizer discard is enabled,
            // and we are emulating transform feedback or transform feedback is disabled.

            // Note: We might skip geometry shader here, but right now, this is fine,
            // because the only cases that triggers VTG to compute are geometry shader
            // being not supported, or the vertex pipeline doing store operations.
            // If the geometry shader does not do any store and rasterizer discard is enabled, the geometry shader can be skipped.
            // If the geometry shader does have stores, it would have been converted to compute too if stores are not supported.

            return;
        }

        let vertex_data_binding = self
            .vertex_as_compute
            .reservations
            .vertex_output_storage_buffer_binding;

        self.renderer.pipeline().barrier();

        self.vac_context
            .vertex_info_buffer_updater
            .set_vertex_counts(
                self.count,
                self.instance_count,
                self.first_vertex,
                self.first_instance,
            );
        self.vac_context
            .vertex_info_buffer_updater
            .commit(self.renderer);

        if let Some(geometry_as_compute) = self.geometry_as_compute {
            let vertex_buffer = self.vac_context.get_geometry_vertex_data_buffer_range(
                self.geometry_vertex_data_offset,
                self.geometry_vertex_data_size,
                false,
            );
            let index_buffer = self.vac_context.get_geometry_index_data_buffer_range(
                self.geometry_index_data_offset,
                self.geometry_index_data_size,
                false,
            );

            let pipeline = self.renderer.pipeline();
            pipeline.set_program(self.vertex_passthrough_program);
            pipeline.set_index_buffer(index_buffer, IndexType::UInt);
            pipeline
                .set_storage_buffers(&[BufferAssignment::new(vertex_data_binding, vertex_buffer)]);

            let output_topology = get_geometry_output_topology(
                geometry_as_compute.info.geometry_vertices_per_primitive,
            );
            // Vulkan core forbids primitive restart on `POINT_LIST` without
            // `VK_EXT_primitive_topology_list_restart`; the geometry
            // passthrough VS explicitly guards `gl_VertexIndex == 0xFFFFFFFFu`.
            pipeline.set_primitive_restart(output_topology != PrimitiveTopology::Points, -1);
            pipeline.set_primitive_topology(output_topology);

            pipeline.draw_indexed(self.geometry_index_data_count, 1, 0, 0, 0);

            force_state_dirty(ForcedDirtyState::IndexBuffer);
            force_state_dirty(ForcedDirtyState::PrimitiveRestart);
        } else {
            let vertex_data_range = self.vac_context.get_vertex_data_buffer_range(
                self.vertex_data_offset,
                self.vertex_data_size,
                false,
            );

            let pipeline = self.renderer.pipeline();
            pipeline.set_program(self.vertex_passthrough_program);
            pipeline.set_storage_buffers(&[BufferAssignment::new(
                vertex_data_binding,
                vertex_data_range,
            )]);
            pipeline.draw(self.count, self.instance_count, 0, 0);
        }
    }

    /// Binds a dummy buffer as vertex buffer into a buffer texture.
    ///
    /// Mirrors C# `VtgAsComputeState.SetDummyBufferTexture`.
    fn set_dummy_buffer_texture(
        &mut self,
        reservations: &ResourceReservations,
        index: usize,
        format: Format,
    ) {
        let dummy_range = self.vac_context.get_dummy_buffer_range(self.renderer);

        let (buffer_texture, sampler) =
            self.vac_context
                .ensure_buffer_texture(self.renderer, index + 2, format);
        buffer_texture.set_storage(dummy_range);

        self.renderer.pipeline().set_texture_and_sampler(
            ShaderStage::Compute,
            reservations.get_vertex_buffer_texture_binding(index as i32),
            buffer_texture,
            Some(sampler),
        );
    }

    /// Binds a vertex buffer into a buffer texture.
    ///
    /// Mirrors C# `VtgAsComputeState.SetBufferTexture`.
    fn set_buffer_texture(
        &mut self,
        reservations: &ResourceReservations,
        index: usize,
        format: Format,
        address: u64,
        size: u64,
    ) {
        let physical_regions = self.memory_manager.get_physical_regions(address, size);
        self.buffer_cache
            .create_buffer_from_range(&physical_regions, BufferStage::VertexBuffer);
        let range = self.buffer_cache.get_buffer_range_from_multi(
            &physical_regions,
            BufferStage::VertexBuffer,
            false,
        );

        let (buffer_texture, sampler) =
            self.vac_context
                .ensure_buffer_texture(self.renderer, index + 2, format);
        buffer_texture.set_storage(range);

        self.renderer.pipeline().set_texture_and_sampler(
            ShaderStage::Compute,
            reservations.get_vertex_buffer_texture_binding(index as i32),
            buffer_texture,
            Some(sampler),
        );
    }

    /// Binds the index buffer into a buffer texture, returning the offset
    /// that should be added when accessing the buffer texture on the shader.
    ///
    /// Mirrors C# `VtgAsComputeState.SetIndexBufferTexture` (the state
    /// reading overload; the `misalignedOffset` out parameter becomes the
    /// return value).
    fn set_index_buffer_texture(
        &mut self,
        reservations: &ResourceReservations,
        first_index: i32,
        count: i32,
    ) -> i32 {
        let address = self
            .state
            .field::<GpuVa>(
                offset_of!(ThreedClassState, index_buffer_state)
                    + offset_of!(IndexBufferState, address),
            )
            .pack();
        let index_type_raw = self.state.field::<u32>(
            offset_of!(ThreedClassState, index_buffer_state)
                + offset_of!(IndexBufferState, index_type),
        );

        let (shift, format) = index_shift_and_format(index_type_raw);

        let (aligned_start, aligned_size, misaligned_offset) = compute_index_buffer_aligned_range(
            address,
            first_index,
            count,
            shift,
            self.capabilities.texture_buffer_offset_alignment as u64,
        );

        let physical_regions = self
            .memory_manager
            .get_physical_regions(aligned_start, aligned_size);
        self.buffer_cache
            .create_buffer_from_range(&physical_regions, BufferStage::IndexBuffer);
        let range = self.buffer_cache.get_buffer_range_from_multi(
            &physical_regions,
            BufferStage::IndexBuffer,
            false,
        );

        self.bind_index_buffer_texture(reservations, range, format);

        misaligned_offset
    }

    /// Sets the host buffer texture for the index buffer.
    ///
    /// Mirrors the C# `VtgAsComputeState.SetIndexBufferTexture` overload
    /// taking a buffer range and format.
    fn bind_index_buffer_texture(
        &mut self,
        reservations: &ResourceReservations,
        range: BufferRange,
        format: Format,
    ) {
        let (buffer_texture, sampler) =
            self.vac_context
                .ensure_buffer_texture(self.renderer, 0, format);
        buffer_texture.set_storage(range);

        self.renderer.pipeline().set_texture_and_sampler(
            ShaderStage::Compute,
            reservations.index_buffer_texture_binding,
            buffer_texture,
            Some(sampler),
        );
    }

    /// Sets the host buffer texture for the topology remap buffer.
    ///
    /// Mirrors C# `VtgAsComputeState.SetTopologyRemapBufferTexture`.
    fn set_topology_remap_buffer_texture(
        &mut self,
        reservations: &ResourceReservations,
        topology: PrimitiveTopology,
        count: i32,
    ) {
        let range =
            self.vac_context
                .get_or_create_topology_remap_buffer(self.renderer, topology, count);

        let (buffer_texture, sampler) =
            self.vac_context
                .ensure_buffer_texture(self.renderer, 1, Format::R32Uint);
        buffer_texture.set_storage(range);

        self.renderer.pipeline().set_texture_and_sampler(
            ShaderStage::Compute,
            reservations.topology_remap_buffer_texture_binding,
            buffer_texture,
            Some(sampler),
        );
    }

    /// Sets the host buffer texture to a generated sequential index buffer.
    ///
    /// Mirrors C# `VtgAsComputeState.SetSequentialIndexBufferTexture`.
    fn set_sequential_index_buffer_texture(
        &mut self,
        reservations: &ResourceReservations,
        count: i32,
    ) {
        let sequential_index_buffer = self
            .vac_context
            .get_sequential_index_buffer(self.renderer, count);

        let (buffer_texture, sampler) =
            self.vac_context
                .ensure_buffer_texture(self.renderer, 0, Format::R32Uint);
        buffer_texture.set_storage(BufferRange::new(
            sequential_index_buffer,
            0,
            count * size_of::<u32>() as i32,
        ));

        self.renderer.pipeline().set_texture_and_sampler(
            ShaderStage::Compute,
            reservations.index_buffer_texture_binding,
            buffer_texture,
            Some(sampler),
        );
    }

    /// Gets the size of a vertex buffer based on the current 3D engine
    /// state.
    ///
    /// Mirrors C# `VtgAsComputeState.GetVertexBufferSize`.
    #[allow(clippy::fn_params_excessive_bools)]
    fn get_vertex_buffer_size(
        &self,
        vb_address: u64,
        vb_end_address: u64,
        vb_stride: i32,
        indexed: bool,
        instanced: bool,
        first_vertex: i32,
        vertex_count: i32,
    ) -> u64 {
        let index_type_raw = self.state.field::<u32>(
            offset_of!(ThreedClassState, index_buffer_state)
                + offset_of!(IndexBufferState, index_type),
        );
        let state_first_vertex = self
            .state
            .field::<u32>(offset_of!(ThreedClassState, first_vertex));
        let state_first_instance = self
            .state
            .field::<u32>(offset_of!(ThreedClassState, first_instance));

        compute_vertex_buffer_size(
            vb_address,
            vb_end_address,
            vb_stride,
            indexed,
            instanced,
            first_vertex,
            vertex_count,
            index_type_raw,
            state_first_vertex,
            state_first_instance,
        )
    }
}

/// Gets a strip primitive topology from the vertices per primitive count.
///
/// Mirrors C# `VtgAsComputeState.GetGeometryOutputTopology`.
const fn get_geometry_output_topology(vertices_per_primitive: i32) -> PrimitiveTopology {
    match vertices_per_primitive {
        3 => PrimitiveTopology::TriangleStrip,
        2 => PrimitiveTopology::LineStrip,
        _ => PrimitiveTopology::Points,
    }
}

/// Gets the maximum number of complete primitive strips for a vertex count.
///
/// Mirrors C# `VtgAsComputeState.GetMaxCompleteStrips`.
const fn get_max_complete_strips(vertices_per_primitive: i32, max_output_vertices: i32) -> i32 {
    max_output_vertices / vertices_per_primitive
}

/// Returns the index size shift and the buffer texture format for a raw
/// index type register value.
///
/// Mirrors the C# `switch` on `IndexBufferState.Type` in
/// `SetIndexBufferTexture` (unknown encodings behave as `UByte`, exactly
/// like the C# `switch` without a default arm).
const fn index_shift_and_format(index_type_raw: u32) -> (u32, Format) {
    match index_type_raw {
        1 => (1, Format::R16Uint), // IndexType.UShort
        2 => (2, Format::R32Uint), // IndexType.UInt
        _ => (0, Format::R8Uint),  // IndexType.UByte
    }
}

/// Gets the size of a vertex buffer from the draw parameters and raw engine
/// state values.
///
/// Pure core of C# `VtgAsComputeState.GetVertexBufferSize`; the arithmetic
/// uses wrapping operations to match the C# unchecked context.
#[allow(clippy::fn_params_excessive_bools)]
const fn compute_vertex_buffer_size(
    vb_address: u64,
    vb_end_address: u64,
    vb_stride: i32,
    indexed: bool,
    instanced: bool,
    first_vertex: i32,
    vertex_count: i32,
    index_type_raw: u32,
    state_first_vertex: u32,
    state_first_instance: u32,
) -> u64 {
    // UByte (0) or UShort (1).
    let index_type_small = matches!(index_type_raw, 0 | 1);
    let vb_size = vb_end_address.wrapping_sub(vb_address).wrapping_add(1);

    if indexed || vb_stride == 0 || instanced {
        // This size may be (much) larger than the real vertex buffer size.
        // Avoid calculating it this way, unless we don't have any other option.

        let mut size = vb_size;

        if vb_stride > 0 && index_type_small && indexed && !instanced {
            // If the index type is a small integer type, then we might be still able
            // to reduce the vertex buffer size based on the maximum possible index value.

            let mut max_vertex_buffer_size: u64 = if index_type_raw == 0 { 0x100 } else { 0x10000 };

            max_vertex_buffer_size += state_first_vertex as u64;
            max_vertex_buffer_size = max_vertex_buffer_size.wrapping_mul(vb_stride as u32 as u64);

            if max_vertex_buffer_size < size {
                size = max_vertex_buffer_size;
            }
        }

        size
    } else {
        // For non-indexed draws, we can guess the size from the vertex count
        // and stride.

        let first_instance = state_first_instance as i32;

        // C# computes `(firstInstance + firstVertex + vertexCount) * vbStride`
        // as a (wrapping) `int` and then widens it to `ulong` with sign
        // extension; `as u64` on the `i32` product matches that exactly.
        let guessed = first_instance
            .wrapping_add(first_vertex)
            .wrapping_add(vertex_count)
            .wrapping_mul(vb_stride) as u64;

        if guessed < vb_size { guessed } else { vb_size }
    }
}

/// Aligns a size to a given alignment value.
///
/// Mirrors C# `VtgAsComputeState.Align`.
const fn align(size: u64, alignment: i32) -> u64 {
    let align = alignment as u64;

    let size = size.wrapping_add(align - 1);

    (size / align) * align
}

/// Computes the texel-buffer-aligned start address, byte size, and shader element
/// offset for an indexed draw starting at `address + (first_index << shift)`.
const fn compute_index_buffer_aligned_range(
    address: u64,
    first_index: i32,
    count: i32,
    shift: u32,
    alignment: u64,
) -> (u64, u64, i32) {
    let index_offset = (first_index as u32 as u64) << shift;
    let size = (count as u32 as u64) << shift;
    let align = if alignment == 0 { 1 } else { alignment };
    let start = address.wrapping_add(index_offset);
    let misalign = start & (align - 1);
    let aligned_start = start - misalign;
    let aligned_size = size + misalign;
    let misaligned_offset = (misalign as i32) >> shift;
    (aligned_start, aligned_size, misaligned_offset)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::test_utils::{MockProgram, MockRenderer};
    use crate::memory::buffer::tests_support::make_test_deps;
    use crate::memory::physical_memory::tests::make_test_physical_memory;
    use crate::memory::{PhysicalMemory, PteKind};
    use ryujinx_graphics_gal::BackendRenderer;
    use ryujinx_graphics_shader::program::ShaderProgramInfo;
    use std::sync::Arc;

    // -- Pure helpers --

    #[test]
    fn geometry_output_topology_by_vertices_per_primitive() {
        assert_eq!(
            get_geometry_output_topology(3),
            PrimitiveTopology::TriangleStrip
        );
        assert_eq!(
            get_geometry_output_topology(2),
            PrimitiveTopology::LineStrip
        );
        assert_eq!(get_geometry_output_topology(1), PrimitiveTopology::Points);
        assert_eq!(get_geometry_output_topology(0), PrimitiveTopology::Points);
        assert_eq!(get_geometry_output_topology(4), PrimitiveTopology::Points);
    }

    #[test]
    fn max_complete_strips_is_vertex_budget_per_strip() {
        assert_eq!(get_max_complete_strips(3, 3), 1);
        assert_eq!(get_max_complete_strips(3, 8), 2);
        assert_eq!(get_max_complete_strips(2, 5), 2);
        assert_eq!(get_max_complete_strips(1, 7), 7);
    }

    #[test]
    fn index_shift_and_format_matches_index_types() {
        assert_eq!(index_shift_and_format(0), (0, Format::R8Uint));
        assert_eq!(index_shift_and_format(1), (1, Format::R16Uint));
        assert_eq!(index_shift_and_format(2), (2, Format::R32Uint));
        // Unknown encodings fall back to the UByte behavior (C# switch
        // without a default arm leaves shift = 0, format = R8Uint).
        assert_eq!(index_shift_and_format(3), (0, Format::R8Uint));
        assert_eq!(index_shift_and_format(0xFFFF_FFFF), (0, Format::R8Uint));
    }

    #[test]
    fn align_rounds_up_to_multiple() {
        assert_eq!(align(0, 4), 0);
        assert_eq!(align(1, 4), 4);
        assert_eq!(align(4, 4), 4);
        assert_eq!(align(5, 4), 8);
        assert_eq!(align(12, 2), 12);
        assert_eq!(align(13, 2), 14);
        assert_eq!(align(100, 1), 100);
    }

    // -- compute_vertex_buffer_size --

    #[test]
    fn vertex_buffer_size_non_indexed_uses_vertex_count_and_stride() {
        // size = min(vbSize, (firstInstance + firstVertex + count) * stride).
        let size = compute_vertex_buffer_size(0x1000, 0x1FFF, 16, false, false, 2, 10, 0, 0, 1);
        // (1 + 2 + 10) * 16 = 208, vbSize = 0x1000.
        assert_eq!(size, 208);
    }

    #[test]
    fn vertex_buffer_size_non_indexed_clamps_to_buffer_size() {
        let size = compute_vertex_buffer_size(0x1000, 0x100F, 16, false, false, 0, 100, 0, 0, 0);
        // Guess (100 * 16 = 1600) exceeds vbSize (16).
        assert_eq!(size, 16);
    }

    #[test]
    fn vertex_buffer_size_indexed_uses_full_buffer_size() {
        // UInt indices: no small-index clamp is possible.
        let size = compute_vertex_buffer_size(0x1000, 0x4FFF, 16, true, false, 0, 3, 2, 0, 0);
        assert_eq!(size, 0x4000);
    }

    #[test]
    fn vertex_buffer_size_indexed_small_index_type_clamps() {
        // UByte indices: max 0x100 vertices (+ FirstVertex) * stride.
        let size = compute_vertex_buffer_size(
            0x1000,
            0xFFFF_FFFF,
            16,
            true,
            false,
            0,
            3,
            0, // UByte
            0,
            0,
        );
        assert_eq!(size, 0x100 * 16);

        // UShort indices: max 0x10000 vertices (+ FirstVertex) * stride.
        let size = compute_vertex_buffer_size(
            0x1000,
            0xFFFF_FFFF,
            16,
            true,
            false,
            0,
            3,
            1, // UShort
            4,
            0,
        );
        assert_eq!(size, (0x10000 + 4) * 16);
    }

    #[test]
    fn vertex_buffer_size_indexed_small_clamp_does_not_grow_buffer() {
        // The clamp only ever shrinks the size.
        let size = compute_vertex_buffer_size(0x1000, 0x10FF, 16, true, false, 0, 3, 0, 0, 0);
        assert_eq!(size, 0x100);
    }

    #[test]
    fn vertex_buffer_size_zero_stride_uses_buffer_size() {
        let size = compute_vertex_buffer_size(0x1000, 0x1FFF, 0, false, false, 0, 10, 2, 0, 0);
        assert_eq!(size, 0x1000);
    }

    #[test]
    fn vertex_buffer_size_instanced_uses_buffer_size() {
        // Instanced draws cannot use the small-index clamp.
        let size = compute_vertex_buffer_size(0x1000, 0x1FFF, 16, true, true, 0, 10, 0, 0, 0);
        assert_eq!(size, 0x1000);
    }

    // -- Constructor sizing --

    const VA_BASE: u64 = 0x10000;
    const MEM_SIZE: u64 = 0x40000;

    fn make_memory_manager() -> MemoryManager {
        let phys = Arc::new(make_test_physical_memory(MEM_SIZE as usize));
        let mm = MemoryManager::new(Box::new(Arc::<PhysicalMemory>::clone(&phys)));
        mm.map(0, VA_BASE, MEM_SIZE, PteKind::Pitch);
        mm
    }

    fn make_buffer_cache() -> BufferCache {
        let (renderer, phys, ctx) = make_test_deps(MEM_SIZE as usize);
        BufferCache::new(renderer, phys, ctx)
    }

    fn make_vertex_shader(output_size_per_invocation: i32) -> ShaderAsCompute {
        let mut reservations = ResourceReservations::new(false, true);
        reservations.output_size_per_invocation = output_size_per_invocation;
        ShaderAsCompute::new(
            Arc::new(MockProgram),
            ShaderProgramInfo::default(),
            reservations,
        )
    }

    fn make_geometry_shader(
        output_size_per_invocation: i32,
        vertices_per_primitive: i32,
        max_output_vertices: i32,
        threads_per_input_primitive: i32,
    ) -> ShaderAsCompute {
        let mut reservations = ResourceReservations::new(false, true);
        reservations.output_size_per_invocation = output_size_per_invocation;
        ShaderAsCompute::new(
            Arc::new(MockProgram),
            ShaderProgramInfo {
                geometry_vertices_per_primitive: vertices_per_primitive,
                geometry_max_output_vertices: max_output_vertices,
                threads_per_input_primitive,
                ..ShaderProgramInfo::default()
            },
            reservations,
        )
    }

    #[test]
    fn constructor_reserves_vertex_output_storage() {
        let renderer = MockRenderer;
        let capabilities = renderer.get_capabilities();
        let device_state = DeviceStateWithShadow::<ThreedClassState>::new();
        let memory_manager = make_memory_manager();
        let mut buffer_cache = make_buffer_cache();
        let mut vac_context = VtgAsComputeContext::<MockRenderer>::new();

        // 4 words per invocation = 16 bytes; 6 vertices * 2 instances.
        let vertex = make_vertex_shader(4);

        let state = VtgAsComputeState::new(
            &renderer,
            &capabilities,
            &device_state,
            &memory_manager,
            &mut buffer_cache,
            &mut vac_context,
            &vertex,
            &MockProgram,
            None,
            None,
            &MockProgram,
            PrimitiveTopology::Triangles,
            6,
            2,
            0,
            0,
            0,
            false,
        );

        assert_eq!(state.vertex_data_offset, 0);
        assert_eq!(state.vertex_data_size, 16 * 6 * 2);
        assert_eq!(state.geometry_vertex_data_size, 0);
        assert_eq!(state.geometry_index_data_size, 0);
        assert_eq!(state.geometry_index_data_count, 0);
    }

    #[test]
    fn constructor_reserves_geometry_output_storage() {
        let renderer = MockRenderer;
        let capabilities = renderer.get_capabilities();
        let device_state = DeviceStateWithShadow::<ThreedClassState>::new();
        let memory_manager = make_memory_manager();
        let mut buffer_cache = make_buffer_cache();
        let mut vac_context = VtgAsComputeContext::<MockRenderer>::new();

        let vertex = make_vertex_shader(4);
        // Triangles out, up to 6 output vertices, 1 thread per primitive,
        // 2 words (8 bytes) per output invocation.
        let geometry = make_geometry_shader(2, 3, 6, 1);

        let state = VtgAsComputeState::new(
            &renderer,
            &capabilities,
            &device_state,
            &memory_manager,
            &mut buffer_cache,
            &mut vac_context,
            &vertex,
            &MockProgram,
            Some(&geometry),
            Some(&MockProgram),
            &MockProgram,
            PrimitiveTopology::Triangles,
            6,
            2,
            0,
            0,
            0,
            false,
        );

        // total primitives = (6 * 2) / 3 = 4; max complete strips = 6 / 3 = 2;
        // total vertices = 4 * 6 * 1 = 24.
        assert_eq!(state.geometry_vertex_data_size, 24 * 8);
        // index count = 24 + 4 * 2 = 32; 4 bytes each.
        assert_eq!(state.geometry_index_data_count, 32);
        assert_eq!(state.geometry_index_data_size, 32 * 4);
    }

    #[test]
    fn constructor_computes_instanced_strip_primitives_per_instance() {
        let renderer = MockRenderer;
        let capabilities = renderer.get_capabilities();
        let device_state = DeviceStateWithShadow::<ThreedClassState>::new();
        let memory_manager = make_memory_manager();
        let mut buffer_cache = make_buffer_cache();
        let mut vac_context = VtgAsComputeContext::<MockRenderer>::new();

        let vertex = make_vertex_shader(4);
        // Triangles out, up to 3 output vertices, 1 thread per primitive,
        // 2 words (8 bytes) per output invocation.
        let geometry = make_geometry_shader(2, 3, 3, 1);

        // TriangleStrip with count=5 has 3 primitives per instance; with
        // instance_count=2 that is 3 * 2 = 6 primitives (not (5*2)-2 = 8).
        let state = VtgAsComputeState::new(
            &renderer,
            &capabilities,
            &device_state,
            &memory_manager,
            &mut buffer_cache,
            &mut vac_context,
            &vertex,
            &MockProgram,
            Some(&geometry),
            Some(&MockProgram),
            &MockProgram,
            PrimitiveTopology::TriangleStrip,
            5,
            2,
            0,
            0,
            0,
            false,
        );

        // total primitives = 3 * 2 = 6; max complete strips = 3 / 3 = 1;
        // total vertices = 6 * 3 * 1 = 18; index count = 18 + 6 * 1 = 24.
        assert_eq!(state.geometry_vertex_data_size, 18 * 8);
        assert_eq!(state.geometry_index_data_count, 24);
        assert_eq!(state.geometry_index_data_size, 24 * 4);
    }

    #[test]
    fn index_buffer_alignment_includes_first_index_offset() {
        // Aligned base (0x1000) + first_index=3 (UShort -> +6 bytes) with 256B align:
        // start = 0x1006 -> misalign = 6 -> aligned_start = 0x1000, size = 20 + 6, offset = 3.
        let (aligned_start, aligned_size, offset) =
            compute_index_buffer_aligned_range(0x1000, 3, 10, 1, 256);
        assert_eq!(aligned_start, 0x1000);
        assert_eq!(aligned_size, 26);
        assert_eq!(offset, 3);

        // Unaligned base (0x10F8) + first_index=4 (UInt -> +16 bytes) crosses 0x1100 boundary:
        // start = 0x1108 -> misalign = 8 -> aligned_start = 0x1100, size = 40 + 8, offset = 2.
        let (aligned_start2, aligned_size2, offset2) =
            compute_index_buffer_aligned_range(0x10F8, 4, 10, 2, 256);
        assert_eq!(aligned_start2, 0x1100);
        assert_eq!(aligned_size2, 48);
        assert_eq!(offset2, 2);
    }
}
