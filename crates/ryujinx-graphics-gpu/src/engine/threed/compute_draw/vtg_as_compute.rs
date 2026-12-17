// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Vertex, tessellation and geometry as compute shader draw manager.
//!
//! Mirrors C# `Ryujinx.Graphics.Gpu.Engine.Threed.ComputeDraw.VtgAsCompute`.
//!
//! Design note: where C# stores `GpuContext`, `GpuChannel` and
//! `DeviceStateWithShadow<ThreedClassState>` back-references at construction
//! time, the Rust port threads them (renderer, host capabilities, device
//! state, memory manager, buffer cache) as explicit arguments to
//! [`VtgAsCompute::draw_as_compute`], following the crate convention. The
//! C# `engine.ForceStateDirtyByIndex` calls surface through the
//! `force_state_dirty` callback (see [`ForcedDirtyState`]).

use ryujinx_graphics_gal::{Capabilities, PrimitiveTopology, Program, Renderer};

use super::vtg_as_compute_context::VtgAsComputeContext;
use super::vtg_as_compute_state::{ForcedDirtyState, VtgAsComputeState};
use crate::engine::device_state_with_shadow::DeviceStateWithShadow;
use crate::engine::threed::threed_class_state::ThreedClassState;
use crate::memory::buffer_cache::BufferCache;
use crate::memory::memory_manager::MemoryManager;
use crate::shader::ShaderAsCompute;

/// Vertex, tessellation and geometry as compute shader draw manager.
///
/// Mirrors C# `Ryujinx.Graphics.Gpu.Engine.Threed.ComputeDraw.VtgAsCompute`.
pub struct VtgAsCompute<R: Renderer> {
    vac_context: VtgAsComputeContext<R>,
}

impl<R: Renderer> VtgAsCompute<R> {
    /// Creates a new instance of the vertex, tessellation and geometry as
    /// compute shader draw manager.
    #[must_use]
    pub fn new() -> Self {
        Self {
            vac_context: VtgAsComputeContext::new(),
        }
    }

    /// Emulates the pre-rasterization stages of a draw operation using a
    /// compute shader.
    ///
    /// Mirrors C# `VtgAsCompute.DrawAsCompute`.
    ///
    /// * `renderer` - Host renderer (C# `_context.Renderer`)
    /// * `capabilities` - Host capabilities (C# `_context.Capabilities`)
    /// * `state` - 3D engine state (C# `_state`)
    /// * `memory_manager` - Channel memory manager (C# `_channel.MemoryManager`)
    /// * `buffer_cache` - Physical buffer cache (C# `MemoryManager.Physical.BufferCache`)
    /// * `force_state_dirty` - Invoked for each host state group the draw
    ///   disturbs (C# `engine.ForceStateDirtyByIndex`)
    /// * `vertex_as_compute` - Vertex shader converted to compute
    /// * `geometry_as_compute` - Optional geometry shader converted to compute
    /// * `vertex_passthrough_program` - Fragment shader with a vertex
    ///   passthrough shader to feed the compute output into the fragment stage
    /// * `topology` - Primitive topology of the draw
    /// * `count` - Index or vertex count of the draw
    /// * `instance_count` - Instance count
    /// * `first_index` - First index on the index buffer, for indexed draws
    /// * `first_vertex` - First vertex on the vertex buffer
    /// * `first_instance` - First instance
    /// * `indexed` - Whether the draw is indexed
    #[allow(clippy::too_many_arguments)]
    pub fn draw_as_compute(
        &mut self,
        renderer: &R,
        capabilities: &Capabilities,
        state: &DeviceStateWithShadow<ThreedClassState>,
        memory_manager: &MemoryManager,
        buffer_cache: &mut BufferCache,
        force_state_dirty: &mut dyn FnMut(ForcedDirtyState),
        vertex_as_compute: &ShaderAsCompute,
        geometry_as_compute: Option<&ShaderAsCompute>,
        vertex_passthrough_program: &dyn Program,
        topology: PrimitiveTopology,
        count: i32,
        instance_count: i32,
        first_index: i32,
        first_vertex: i32,
        first_instance: i32,
        indexed: bool,
    ) where
        R::Program: 'static,
    {
        // The shader cache stores host programs type-erased; resolve them to
        // this renderer's concrete program type (same bridge as
        // `ThreeDClass::resolve_host_program`). A failed downcast means the
        // program came from another backend, which never happens in practice.
        let Some(vertex_program) = vertex_as_compute
            .host_program
            .as_any()
            .downcast_ref::<R::Program>()
        else {
            tracing::warn!(
                target: "gpu",
                "Vertex-as-compute host program is not from this backend; skipping draw."
            );
            return;
        };

        let geometry_program = if let Some(geometry) = geometry_as_compute {
            let Some(program) = geometry.host_program.as_any().downcast_ref::<R::Program>() else {
                tracing::warn!(
                    target: "gpu",
                    "Geometry-as-compute host program is not from this backend; skipping draw."
                );
                return;
            };
            Some(program)
        } else {
            None
        };

        let Some(vertex_passthrough) = vertex_passthrough_program
            .as_any()
            .downcast_ref::<R::Program>()
        else {
            tracing::warn!(
                target: "gpu",
                "Vertex passthrough host program is not from this backend; skipping draw."
            );
            return;
        };

        let mut vtg_state = VtgAsComputeState::new(
            renderer,
            capabilities,
            state,
            memory_manager,
            buffer_cache,
            &mut self.vac_context,
            vertex_as_compute,
            vertex_program,
            geometry_as_compute,
            geometry_program,
            vertex_passthrough,
            topology,
            count,
            instance_count,
            first_index,
            first_vertex,
            first_instance,
            indexed,
        );

        vtg_state.run_vertex();
        vtg_state.run_geometry();
        vtg_state.run_fragment(force_state_dirty);

        self.vac_context.free_buffers();
    }

    /// Releases all host resources owned by the draw manager.
    ///
    /// Mirrors C# `VtgAsCompute.Dispose`.
    pub fn dispose(&mut self, renderer: &R) {
        self.vac_context.dispose(renderer);
    }
}

impl<R: Renderer> Default for VtgAsCompute<R> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::test_utils::{MockProgram, MockRenderer};
    use crate::memory::buffer::tests_support::make_test_deps;
    use crate::memory::physical_memory::tests::make_test_physical_memory;
    use crate::memory::{PhysicalMemory, PteKind};
    use core::mem::offset_of;
    use ryujinx_graphics_gal::BackendRenderer;
    use ryujinx_graphics_shader::program::ShaderProgramInfo;
    use ryujinx_graphics_shader::translation::resource_reservations::ResourceReservations;
    use std::sync::Arc;

    const VA_BASE: u64 = 0x10000;
    const MEM_SIZE: u64 = 0x40000;

    struct Harness {
        renderer: MockRenderer,
        capabilities: ryujinx_graphics_gal::Capabilities,
        state: DeviceStateWithShadow<ThreedClassState>,
        memory_manager: MemoryManager,
        buffer_cache: BufferCache,
        vtg: VtgAsCompute<MockRenderer>,
    }

    impl Harness {
        fn new() -> Self {
            let phys = Arc::new(make_test_physical_memory(MEM_SIZE as usize));
            let memory_manager = MemoryManager::new(Box::new(Arc::<PhysicalMemory>::clone(&phys)));
            memory_manager.map(0, VA_BASE, MEM_SIZE, PteKind::Pitch);

            let (renderer_ops, cache_phys, ctx_ops) = make_test_deps(MEM_SIZE as usize);
            let buffer_cache = BufferCache::new(renderer_ops, cache_phys, ctx_ops);

            Self {
                renderer: MockRenderer,
                capabilities: MockRenderer.get_capabilities(),
                state: DeviceStateWithShadow::new(),
                memory_manager,
                buffer_cache,
                vtg: VtgAsCompute::new(),
            }
        }

        /// Writes a `u32` register at `offset` in the 3D state.
        fn write_state(&mut self, offset: usize, value: u32) {
            self.state.write(offset as i32, value as i32);
        }

        #[allow(clippy::too_many_arguments)]
        fn draw(
            &mut self,
            vertex: &ShaderAsCompute,
            geometry: Option<&ShaderAsCompute>,
            topology: PrimitiveTopology,
            count: i32,
            instance_count: i32,
            indexed: bool,
        ) -> Vec<ForcedDirtyState> {
            let mut dirty = Vec::new();
            let passthrough: Arc<dyn Program> = Arc::new(MockProgram);

            self.vtg.draw_as_compute(
                &self.renderer,
                &self.capabilities,
                &self.state,
                &self.memory_manager,
                &mut self.buffer_cache,
                &mut |state| dirty.push(state),
                vertex,
                geometry,
                passthrough.as_ref(),
                topology,
                count,
                instance_count,
                0,
                0,
                0,
                indexed,
            );

            dirty
        }
    }

    fn make_vertex_shader() -> ShaderAsCompute {
        let mut reservations = ResourceReservations::new(false, true);
        reservations.output_size_per_invocation = 4;
        ShaderAsCompute::new(
            Arc::new(MockProgram),
            ShaderProgramInfo::default(),
            reservations,
        )
    }

    fn make_geometry_shader() -> ShaderAsCompute {
        let mut reservations = ResourceReservations::new(false, true);
        reservations.output_size_per_invocation = 2;
        ShaderAsCompute::new(
            Arc::new(MockProgram),
            ShaderProgramInfo {
                geometry_vertices_per_primitive: 3,
                geometry_max_output_vertices: 6,
                threads_per_input_primitive: 1,
                ..ShaderProgramInfo::default()
            },
            reservations,
        )
    }

    #[test]
    fn non_indexed_draw_without_geometry_completes() {
        let mut h = Harness::new();
        let vertex = make_vertex_shader();

        // Rasterization disabled (zeroed state): the fragment pass is
        // skipped and no host state is disturbed.
        let dirty = h.draw(&vertex, None, PrimitiveTopology::Triangles, 6, 1, false);
        assert_eq!(dirty, [] as [ForcedDirtyState; 0]);
    }

    #[test]
    fn fragment_pass_without_geometry_does_not_disturb_state() {
        let mut h = Harness::new();
        let vertex = make_vertex_shader();

        h.write_state(offset_of!(ThreedClassState, rasterize_enable), 1);

        let dirty = h.draw(&vertex, None, PrimitiveTopology::Triangles, 6, 1, false);
        assert_eq!(dirty, [] as [ForcedDirtyState; 0]);
    }

    #[test]
    fn fragment_pass_with_geometry_disturbs_index_buffer_and_primitive_restart() {
        let mut h = Harness::new();
        let vertex = make_vertex_shader();
        let geometry = make_geometry_shader();

        h.write_state(offset_of!(ThreedClassState, rasterize_enable), 1);

        let dirty = h.draw(
            &vertex,
            Some(&geometry),
            PrimitiveTopology::Triangles,
            6,
            2,
            false,
        );
        assert_eq!(
            dirty,
            vec![
                ForcedDirtyState::IndexBuffer,
                ForcedDirtyState::PrimitiveRestart
            ]
        );
    }

    #[test]
    fn rasterizer_discard_with_geometry_skips_fragment_pass() {
        let mut h = Harness::new();
        let vertex = make_vertex_shader();
        let geometry = make_geometry_shader();

        // rasterize_enable = 0, tf_enable = 0 (zeroed state).
        let dirty = h.draw(
            &vertex,
            Some(&geometry),
            PrimitiveTopology::TriangleStrip,
            5,
            1,
            false,
        );
        assert_eq!(dirty, [] as [ForcedDirtyState; 0]);
    }

    #[test]
    fn indexed_draw_reads_index_buffer_from_state() {
        let mut h = Harness::new();
        let vertex = make_vertex_shader();

        let ib_va = VA_BASE + 0x1000;
        let ib_state = offset_of!(ThreedClassState, index_buffer_state);
        h.write_state(ib_state, (ib_va >> 32) as u32); // address high
        h.write_state(ib_state + 4, (ib_va & 0xFFFF_FFFF) as u32); // address low
        h.write_state(ib_state + 16, 1); // index type = UShort

        let dirty = h.draw(&vertex, None, PrimitiveTopology::Triangles, 3, 1, true);
        assert_eq!(dirty, [] as [ForcedDirtyState; 0]);
    }

    #[test]
    fn draw_with_enabled_vertex_buffer_binds_buffer_texture() {
        let mut h = Harness::new();
        let vertex = make_vertex_shader();

        // Attribute 0: buffer 0, offset 0, format R32Float (0x3a400000).
        h.write_state(
            offset_of!(ThreedClassState, vertex_attrib_state),
            0x3a40_0000,
        );

        // Vertex buffer 0: enabled, stride 4, address VA_BASE, end address
        // VA_BASE + 0xFFF.
        let vb_state = offset_of!(ThreedClassState, vertex_buffer_state);
        h.write_state(vb_state, 4 | (1 << 12)); // control
        h.write_state(vb_state + 4, (VA_BASE >> 32) as u32); // address high
        h.write_state(vb_state + 8, (VA_BASE & 0xFFFF_FFFF) as u32); // address low

        let vb_end = offset_of!(ThreedClassState, vertex_buffer_end_address);
        let end_address = VA_BASE + 0xFFF;
        h.write_state(vb_end, (end_address >> 32) as u32);
        h.write_state(vb_end + 4, (end_address & 0xFFFF_FFFF) as u32);

        h.write_state(offset_of!(ThreedClassState, rasterize_enable), 1);

        let dirty = h.draw(&vertex, None, PrimitiveTopology::Triangles, 3, 1, false);
        assert_eq!(dirty, [] as [ForcedDirtyState; 0]);
    }

    #[test]
    fn repeated_draws_reset_buffer_allocations() {
        let mut h = Harness::new();
        let vertex = make_vertex_shader();

        // Each draw bump-allocates from the shared output buffer and frees
        // it afterwards; repeated draws must not grow unboundedly or panic.
        for _ in 0..4 {
            let dirty = h.draw(&vertex, None, PrimitiveTopology::Triangles, 6, 1, false);
            assert_eq!(dirty, [] as [ForcedDirtyState; 0]);
        }
    }

    #[test]
    fn dispose_can_be_called_after_draws() {
        let mut h = Harness::new();
        let vertex = make_vertex_shader();

        h.draw(&vertex, None, PrimitiveTopology::Triangles, 3, 1, false);

        let renderer = MockRenderer;
        h.vtg.dispose(&renderer);
    }
}
