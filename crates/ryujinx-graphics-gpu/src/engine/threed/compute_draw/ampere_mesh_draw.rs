// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Runtime execution of compute-emulated Ampere (`NVC797`) Task + Mesh draws.
//!
//! Uses persistent device buffers bound to the reserved `VtgAsCompute` slots:
//! - `CB 1` (`VertexInfoBuffer`): draw parameters (`first_task`, `task_count`,
//!   `max_out_verts`, `payload_stride_words`, `max_mesh_wgs_cap`).
//! - `SB 0`: flat emitted vertex records (`u32[]`) read by the passthrough VS.
//! - `SB 1`: `VkDrawIndirectCommand` (16 B) + `task_work_table` (`[task_wg, local_mesh_wg]`).
//! - `SB 2`: `VkDispatchIndirectCommand` (16 B) + `task_payload_buf`.
//!
//! Indirect headers are reset inline on the GPU via `Pipeline::clear_buffer`
//! (`vkCmdFillBuffer` on word 0 only; words 1..3 remain constant `[1, 0, 0]` /
//! `[1, 1, 0]`), avoiding any per-draw CPU/GPU synchronization stalls.

use ryujinx_graphics_gal::enums::BufferAccess;
use ryujinx_graphics_gal::{
    BufferAssignment, BufferHandle, BufferRange, Pipeline, Program, Renderer,
};
use ryujinx_graphics_shader::constants::VertexInfoBuffer;

use super::vertex_info_buffer_updater::VertexInfoBufferUpdater;
use crate::shader::AmpereMeshProgram;

/// Initial size of `SB 0` (flat emitted vertex record buffer): 16 MiB.
const INITIAL_SB0_BYTES: i32 = 16 * 1024 * 1024;
/// Maximum size of `SB 0`: 64 MiB.
const MAX_SB0_BYTES: i32 = 64 * 1024 * 1024;

/// Initial size of `SB 1` (draw indirect header + mesh work table): 2 MiB (~262k mesh WGs).
const INITIAL_SB1_BYTES: i32 = 2 * 1024 * 1024;
/// Maximum size of `SB 1`: 16 MiB.
const MAX_SB1_BYTES: i32 = 16 * 1024 * 1024;

/// Initial size of `SB 2` (dispatch indirect header + task payloads): 8 MiB.
const INITIAL_SB2_BYTES: i32 = 8 * 1024 * 1024;
/// Maximum size of `SB 2`: 32 MiB.
const MAX_SB2_BYTES: i32 = 32 * 1024 * 1024;

/// Executes Ampere Task + Mesh draws via compute dispatches + indirect draw.
pub struct AmpereMeshDraw {
    vertex_info_updater: VertexInfoBufferUpdater,
    sb0_vertex_out: BufferHandle,
    sb0_size: i32,
    sb1_indirect_work: BufferHandle,
    sb1_size: i32,
    sb2_task_payload: BufferHandle,
    sb2_size: i32,
}

impl AmpereMeshDraw {
    /// Creates an unallocated mesh draw executor (allocates zero GPU memory
    /// until the first Ampere mesh draw runs).
    #[must_use]
    pub fn new() -> Self {
        Self {
            vertex_info_updater: VertexInfoBufferUpdater::new(),
            sb0_vertex_out: BufferHandle::NULL,
            sb0_size: 0,
            sb1_indirect_work: BufferHandle::NULL,
            sb1_size: 0,
            sb2_task_payload: BufferHandle::NULL,
            sb2_size: 0,
        }
    }

    /// Ensures the three persistent scratch buffers exist and cover the required byte sizes.
    fn ensure_buffers<R: Renderer>(
        &mut self,
        renderer: &R,
        needed_sb0: i32,
        needed_sb1: i32,
        needed_sb2: i32,
    ) {
        let want0 = needed_sb0.clamp(INITIAL_SB0_BYTES, MAX_SB0_BYTES);
        if self.sb0_vertex_out == BufferHandle::NULL || self.sb0_size < want0 {
            if self.sb0_vertex_out != BufferHandle::NULL {
                renderer.delete_buffer(self.sb0_vertex_out);
            }
            let sz = (want0 as u32).next_power_of_two().min(MAX_SB0_BYTES as u32) as i32;
            self.sb0_vertex_out = renderer.create_buffer(sz, BufferAccess::DEFAULT);
            self.sb0_size = sz;
        }

        let want1 = needed_sb1.clamp(INITIAL_SB1_BYTES, MAX_SB1_BYTES);
        if self.sb1_indirect_work == BufferHandle::NULL || self.sb1_size < want1 {
            if self.sb1_indirect_work != BufferHandle::NULL {
                renderer.delete_buffer(self.sb1_indirect_work);
            }
            let sz = (want1 as u32).next_power_of_two().min(MAX_SB1_BYTES as u32) as i32;
            self.sb1_indirect_work = renderer.create_buffer(sz, BufferAccess::DEFAULT);
            // Constant tail of VkDrawIndirectCommand: { vertexCount=0, instanceCount=1, firstVertex=0, firstInstance=0 }.
            let init_draw: [u32; 4] = [0, 1, 0, 0];
            let init_bytes: [u8; 16] = unsafe { core::mem::transmute(init_draw) };
            renderer.set_buffer_data(self.sb1_indirect_work, 0, &init_bytes);
            self.sb1_size = sz;
        }

        let want2 = needed_sb2.clamp(INITIAL_SB2_BYTES, MAX_SB2_BYTES);
        if self.sb2_task_payload == BufferHandle::NULL || self.sb2_size < want2 {
            if self.sb2_task_payload != BufferHandle::NULL {
                renderer.delete_buffer(self.sb2_task_payload);
            }
            let sz = (want2 as u32).next_power_of_two().min(MAX_SB2_BYTES as u32) as i32;
            self.sb2_task_payload = renderer.create_buffer(sz, BufferAccess::DEFAULT);
            // Constant tail of VkDispatchIndirectCommand: { x=0, y=1, z=1, pad=0 }.
            let init_disp: [u32; 4] = [0, 1, 1, 0];
            let init_bytes: [u8; 16] = unsafe { core::mem::transmute(init_disp) };
            renderer.set_buffer_data(self.sb2_task_payload, 0, &init_bytes);
            self.sb2_size = sz;
        }
    }

    /// Executes one Ampere Task+Mesh (or Mesh-only) draw call.
    #[allow(clippy::too_many_arguments)]
    pub fn draw<R: Renderer>(
        &mut self,
        renderer: &R,
        mesh: &AmpereMeshProgram,
        passthrough_program: &dyn Program,
        first_task: i32,
        task_count: i32,
        rasterize_enable: bool,
    ) where
        R::Program: 'static,
    {
        if task_count <= 0 {
            return;
        }

        let Some(mesh_prog) = mesh
            .mesh_as_compute
            .host_program
            .as_any()
            .downcast_ref::<R::Program>()
        else {
            return;
        };
        let Some(passthrough_prog) = passthrough_program.as_any().downcast_ref::<R::Program>()
        else {
            return;
        };
        let task_prog = if let Some(ref task) = mesh.task_as_compute {
            let Some(p) = task.host_program.as_any().downcast_ref::<R::Program>() else {
                return;
            };
            Some(p)
        } else {
            None
        };

        let record_bytes = i64::from(mesh.record_words.max(1)) * 4;
        let payload_stride_words = mesh.payload_stride_words.max(32) as i32;

        // Estimate required buffer capacities (clamped safely to caps).
        let est_mesh_wgs = if task_prog.is_some() {
            (i64::from(task_count)).saturating_mul(16)
        } else {
            i64::from(task_count)
        };
        let est_verts = est_mesh_wgs
            .saturating_mul(i64::from(mesh.max_primitives.max(1)))
            .saturating_mul(i64::from(mesh.indices_per_prim.max(1)));
        let needed_sb0 = est_verts
            .saturating_mul(record_bytes)
            .clamp(i64::from(INITIAL_SB0_BYTES), i64::from(MAX_SB0_BYTES))
            as i32;
        let needed_sb1 = (16i64 + est_mesh_wgs.saturating_mul(8))
            .clamp(i64::from(INITIAL_SB1_BYTES), i64::from(MAX_SB1_BYTES))
            as i32;
        let needed_sb2 = if task_prog.is_some() {
            (16i64 + i64::from(task_count).saturating_mul(i64::from(payload_stride_words) * 4))
                .clamp(i64::from(INITIAL_SB2_BYTES), i64::from(MAX_SB2_BYTES)) as i32
        } else {
            INITIAL_SB2_BYTES
        };

        self.ensure_buffers(renderer, needed_sb0, needed_sb1, needed_sb2);

        let max_out_verts = ((i64::from(self.sb0_size)) / record_bytes).max(1) as i32;
        let max_mesh_wgs_cap = ((self.sb1_size - 16) / 8).max(1);
        let max_task_slots = if task_prog.is_some() {
            ((self.sb2_size - 16) / (payload_stride_words * 4)).max(1)
        } else {
            task_count
        };
        let clamped_tasks = task_count.min(max_task_slots);

        self.vertex_info_updater.set_vertex_counts(
            first_task,
            clamped_tasks,
            max_out_verts,
            payload_stride_words,
        );
        self.vertex_info_updater
            .set_geometry_counts(max_mesh_wgs_cap);
        self.vertex_info_updater.commit(renderer);

        let res = &mesh.mesh_as_compute.reservations;
        let cb1_binding = res.vertex_info_constant_buffer_binding;
        let sb0_binding = res.vertex_output_storage_buffer_binding;
        let sb1_binding = res.geometry_vertex_output_storage_buffer_binding;
        let sb2_binding = res.geometry_index_output_storage_buffer_binding;

        let pipeline = renderer.pipeline();

        // Reset indirect command word 0 via coalesced `vkCmdUpdateBuffer` batch
        // (avoids 4 separate `fill` barriers across sb1 + sb2).
        renderer.set_buffer_data(self.sb1_indirect_work, 0, &[0u8; 4]);
        if task_prog.is_some() {
            renderer.set_buffer_data(self.sb2_task_payload, 0, &[0u8; 4]);
        }

        pipeline.set_uniform_buffers(&[BufferAssignment::new(
            cb1_binding,
            BufferRange::new(
                self.vertex_info_updater.handle(),
                0,
                VertexInfoBuffer::REQUIRED_SIZE as i32,
            ),
        )]);
        pipeline.set_storage_buffers(&[
            BufferAssignment::new(
                sb0_binding,
                BufferRange::with_write(self.sb0_vertex_out, 0, self.sb0_size, true),
            ),
            BufferAssignment::new(
                sb1_binding,
                BufferRange::with_write(self.sb1_indirect_work, 0, self.sb1_size, true),
            ),
            BufferAssignment::new(
                sb2_binding,
                BufferRange::with_write(self.sb2_task_payload, 0, self.sb2_size, true),
            ),
        ]);

        static GTS_TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *GTS_TRACE.get_or_init(|| std::env::var_os("RYUJINX_GTS_TRACE").is_some()) {
            static DRAW_LOG: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            let n = DRAW_LOG.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if n < 24 {
                eprintln!(
                    "[ampere-mesh-draw] #{n} first={first_task} cnt={clamped_tasks} has_task={} rast={rasterize_enable} rec_w={} max_p={} topo={:?}",
                    task_prog.is_some(),
                    mesh.record_words,
                    mesh.max_primitives,
                    mesh.out_topology,
                );
            }
        }

        if let Some(tp) = task_prog {
            pipeline.set_program(tp);
            pipeline.dispatch_compute(clamped_tasks, 1, 1);
            pipeline.set_program(mesh_prog);
            pipeline.dispatch_compute_indirect(BufferRange::new(self.sb2_task_payload, 0, 16));
        } else {
            pipeline.set_program(mesh_prog);
            pipeline.dispatch_compute(clamped_tasks, 1, 1);
        }

        if rasterize_enable {
            pipeline.set_storage_buffers(&[BufferAssignment::new(
                sb0_binding,
                BufferRange::new(self.sb0_vertex_out, 0, self.sb0_size),
            )]);
            pipeline.set_program(passthrough_prog);
            pipeline.set_primitive_topology(mesh.out_topology);
            pipeline.draw_indirect(BufferRange::new(self.sb1_indirect_work, 0, 16));
        }
    }

    /// Destroys all owned GPU scratch buffers.
    pub fn dispose<R: Renderer>(&mut self, renderer: &R) {
        self.vertex_info_updater.dispose(renderer);
        if self.sb0_vertex_out != BufferHandle::NULL {
            renderer.delete_buffer(self.sb0_vertex_out);
            self.sb0_vertex_out = BufferHandle::NULL;
            self.sb0_size = 0;
        }
        if self.sb1_indirect_work != BufferHandle::NULL {
            renderer.delete_buffer(self.sb1_indirect_work);
            self.sb1_indirect_work = BufferHandle::NULL;
            self.sb1_size = 0;
        }
        if self.sb2_task_payload != BufferHandle::NULL {
            renderer.delete_buffer(self.sb2_task_payload);
            self.sb2_task_payload = BufferHandle::NULL;
            self.sb2_size = 0;
        }
    }
}

impl Default for AmpereMeshDraw {
    fn default() -> Self {
        Self::new()
    }
}
