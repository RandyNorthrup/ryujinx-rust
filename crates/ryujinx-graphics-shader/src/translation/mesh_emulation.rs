// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Ampere (`SM86`/`SM87`, `NVC797`) Task & Mesh shader compute emulation.
//!
//! Lowers NVIDIA Turing/Ampere `ISBERD`/`ISBEWR`-based Task and Mesh stages
//! to standard Vulkan 1.2 compute shaders + a passthrough vertex shader,
//! requiring zero vendor mesh-shader extensions and sharing the existing
//! `VtgAsCompute` reserved binding slots (`CB 1`, `SB 0`, `SB 1`, `SB 2`):
//!
//! - `CB 1` (`VertexInfoBuffer`):
//!   - `vertex_counts.x` = `first_task`
//!   - `vertex_counts.y` = `task_count` (payload slot cap)
//!   - `vertex_counts.z` = `max_out_verts` (`SB 0` vertex record cap)
//!   - `vertex_counts.w` = `payload_stride_words` (per-task payload stride in `SB 2`)
//!   - `geometry_counts.x` = `max_mesh_wgs_cap` (`SB 1` mesh work-table cap)
//!   - `geometry_counts.y` = word of `SB 1` at which `task_work_table` starts
//!   - `geometry_counts.z` = word of `SB 2` at which `task_payload_buf` starts
//!   - `geometry_counts.w` = `max_out_indices` (`SB 0` index cap)
//! - `SB 0`: `max_out_verts` vertex records (`u32[]`) of `record_words` each, followed
//!   by the index buffer with `max_out_indices` indices. Both have room for the same
//!   number of workgroups ([`MeshWorkgroupOutput`]).
//! - `SB 1`: words `0..5` = `VkDrawIndexedIndirectCommand { indexCount, 1, 0, 0, 0 }`;
//!   word `5` = vertices reserved so far ([`MESH_VERTEX_CURSOR_WORD`]);
//!   word `6` = workgroups that lost output ([`MESH_OVERFLOW_WORD`]);
//!   `task_work_table` = `[task_wg, local_mesh_wg]` pairs, where `task_wg` is
//!   [`NO_TASK_SLOT`] if there is nothing to do.
//! - `SB 2`: words `0..4` = `VkDispatchIndirectCommand { x, 1, 1, 0 }`;
//!   `task_payload_buf` = `[task_wg * payload_stride_words + i]`.
//!
//! The headers of `SB 1` and `SB 2` are apart from their tables, so that the headers of
//! many draws can be reset at once.
//!
//! The Mesh epilogue has two modes, and both are drawn with the index buffer:
//!
//! - **Indexed**: every vertex of a workgroup is written once, and the indices are those
//!   of the guest. The host reuses vertices it already transformed.
//! - **Flat**: every corner of a primitive is written as a vertex of its own, and the
//!   indices only count up. Needed for per-primitive outputs, which are copied to the
//!   corners ([`MeshRecordLayout::supports_indexed_emission`]).
//!
//! In both modes, the upper bits of an index are the viewport of its primitive if that
//! is selected with a `ViewportMask` ([`MeshRecordLayout::indices_have_viewport`]).
//!
//! There are also two ways to find the place of a workgroup in `SB 0`:
//!
//! - **Fixed slices**: without a Task shader, the index of a workgroup selects its slice,
//!   so triangles are always rasterized in the order of the guest. The indices that a
//!   workgroup doesn't need become degenerate triangles
//!   ([`AmpereStageMemoryLayout::fixed_output_slices`]).
//! - **Compaction**: otherwise, workgroups reserve what they need with atomic operations,
//!   in whichever order they get there.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::similar_names,
    clippy::too_many_lines
)]

use crate::ir::{Instruction, IoVariable, Operand, StorageKind};
use crate::translation::emitter_context::{EmitterContext, const_f, const_val, label, local};
use crate::translation::shader_header::MeshOutputComp;
use crate::translation::translator::initialize_clip_distances;

/// Word of `SB 1` that counts the vertices reserved by indexed emission.
pub const MESH_VERTEX_CURSOR_WORD: i32 = 5;

/// Word of `SB 1` that counts the workgroups with output that did not fit: primitives of a
/// Mesh workgroup, or Mesh workgroups of a Task workgroup.
pub const MESH_OVERFLOW_WORD: i32 = 6;

/// `task_wg` of an entry in `task_work_table` without a Mesh workgroup to run.
pub const NO_TASK_SLOT: u32 = u32::MAX;

/// Most primitives of a Mesh workgroup, as the guest counts them with a byte.
const MAX_WORKGROUP_PRIMITIVES: u32 = 255;

/// Most vertices of a Mesh workgroup, as primitives refer to them with a byte.
const MAX_WORKGROUP_VERTICES: u32 = 256;

/// First bit of the viewport in an index. `SB 0` has room for much fewer vertices.
const INDEX_VIEWPORT_SHIFT: i32 = 28;

/// Configuration for translating an Ampere Task or Mesh shader as compute.
#[derive(Debug, Clone)]
pub enum AmpereMeshStageKind {
    /// Task (Mesh Init) shader (`SET_MESH_INIT_SHADER`).
    Task {
        /// Workgroup X thread count (`1..=64`, typically `32`).
        thread_count: u32,
        /// Payload bytes handed to downstream Mesh workgroups (`output_to_m_s_lines * 128`).
        payload_bytes: u32,
        /// Local ISBE shared buffer bytes (`local_buffer_lines * 128`).
        local_buffer_bytes: u32,
    },
    /// Mesh shader (`SET_MESH_SHADER_A` + `SET_MESH_SHADER_B`).
    Mesh {
        /// Whether a Task shader precedes this Mesh shader.
        has_task_shader: bool,
        /// Workgroup X thread count (`1..=64`, typically `32`).
        thread_count: u32,
        /// Maximum output vertices per Mesh workgroup (`0..=511`).
        max_vertices: u32,
        /// Maximum output primitives per Mesh workgroup (`0..=1023`).
        max_primitives: u32,
        /// Vertices per emitted primitive (`1` Points, `2` Lines, `3` Triangles).
        indices_per_prim: u32,
        /// Input task payload bytes when `has_task_shader` is true.
        payload_bytes: u32,
        /// Non-skew ISBE shared scratch bytes (`shared_mem_lines * 128`).
        mesh_smem_bytes: u32,
        /// Per-vertex output components in ascending SPH OMAP order.
        vertex_comps: Vec<MeshOutputComp>,
        /// Per-primitive output components from optional GS SPH in ascending OMAP order.
        prim_comps: Vec<MeshOutputComp>,
    },
}

impl AmpereMeshStageKind {
    /// Returns the compute local workgroup X size for this stage.
    #[must_use]
    pub const fn thread_count(&self) -> u32 {
        match *self {
            Self::Task { thread_count, .. } | Self::Mesh { thread_count, .. } => thread_count,
        }
    }
}

/// Source of one 32-bit word in an emitted vertex record in `SB 0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MeshRecordSource {
    /// Per-vertex skew component index in `stage[2]` (`0..vertex_comps.len()`).
    VertexSkew(u32),
    /// Per-primitive skew component index in `stage[2]` (`0..prim_comps.len()`).
    PrimSkew(u32),
}

/// One scalar field packed into the `SB 0` vertex output record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MeshRecordField {
    /// Word offset inside the vertex record (`0..record_words`).
    pub record_offset: u32,
    /// Destination vertex output component forwarded by the passthrough VS.
    pub comp: MeshOutputComp,
    /// Where the mesh epilogue reads this 32-bit word from ISBE shared memory.
    pub source: MeshRecordSource,
}

/// `SB 0` output layout shared between a Mesh compute shader epilogue and
/// its paired passthrough vertex shader.
#[derive(Debug, Clone)]
pub struct MeshRecordLayout {
    /// Ordered list of fields packed into each output vertex.
    pub fields: Vec<MeshRecordField>,
    /// Total `u32` words per emitted vertex (`>= 1`).
    pub record_words: u32,
    /// Record word offset of `Position.x`, if present (used to emit NaN on culled prims).
    pub pos_x_record_offset: Option<u32>,
    /// Per-primitive skew index of `ViewportMask`, if present (value `0` culls primitive).
    pub prim_viewport_mask_skew: Option<u32>,
    /// Whether the upper bits of the indices are the viewport that `ViewportMask` selects.
    ///
    /// Unlike a field, this lets primitives with different viewports share vertices.
    pub indices_have_viewport: bool,
    /// Bitmask of `ClipDistance[0..8]` written.
    pub clip_distances_written: u8,
    /// Whether `gl_Layer` is written.
    pub uses_rt_layer: bool,
    /// Whether `gl_PointSize` is explicitly written.
    pub writes_point_size: bool,
    /// Bitmask of `Position` components (`0..4`) explicitly written.
    pub position_mask: u8,
}

impl MeshRecordLayout {
    /// Builds the packed `SB 0` vertex-record layout from vertex and primitive SPH components.
    #[must_use]
    pub fn build(
        vertex_comps: &[MeshOutputComp],
        prim_comps: &[MeshOutputComp],
        supports_layer_vs: bool,
        supports_viewport_vs: bool,
    ) -> Self {
        let mut fields = Vec::new();
        let mut record_words = 0u32;
        let mut pos_x_record_offset = None;
        let mut prim_viewport_mask_skew = None;
        let mut clip_distances_written = 0u8;
        let mut uses_rt_layer = false;
        let mut writes_point_size = false;
        let mut position_mask = 0u8;

        let mut push_comp = |comp: MeshOutputComp, source: MeshRecordSource| {
            let forward = match comp {
                MeshOutputComp::Position(c) => {
                    position_mask |= 1u8 << (c & 3);
                    if c == 0 {
                        pos_x_record_offset = Some(record_words);
                    }
                    true
                }
                MeshOutputComp::PointSize => {
                    writes_point_size = true;
                    true
                }
                MeshOutputComp::ClipDistance(i) => {
                    clip_distances_written |= 1u8 << (i & 7);
                    true
                }
                MeshOutputComp::Layer => {
                    if supports_layer_vs {
                        uses_rt_layer = true;
                        true
                    } else {
                        false
                    }
                }
                MeshOutputComp::ViewportIndex => supports_viewport_vs,
                MeshOutputComp::UserDefined { .. } => true,
                MeshOutputComp::ViewportMask => {
                    if let MeshRecordSource::PrimSkew(idx) = source {
                        prim_viewport_mask_skew = Some(idx);
                    }
                    false
                }
                MeshOutputComp::PrimitiveId | MeshOutputComp::Skip => false,
            };

            if forward {
                fields.push(MeshRecordField {
                    record_offset: record_words,
                    comp,
                    source,
                });
                record_words += 1;
            }
        };

        // Per-primitive components that aren't already written per-vertex get
        // replicated to all corners of the emitted primitive.
        let mut prim_candidates: Vec<(u32, MeshOutputComp)> = Vec::new();
        for (i, &comp) in prim_comps.iter().enumerate() {
            prim_candidates.push((i as u32, comp));
        }
        let mut vertex_set: Vec<MeshOutputComp> = Vec::with_capacity(vertex_comps.len());
        for (i, &comp) in vertex_comps.iter().enumerate() {
            vertex_set.push(comp);
            push_comp(comp, MeshRecordSource::VertexSkew(i as u32));
        }
        for (i, comp) in prim_candidates {
            let already_present = vertex_set.contains(&comp);
            if !already_present || matches!(comp, MeshOutputComp::ViewportMask) {
                push_comp(comp, MeshRecordSource::PrimSkew(i));
            }
        }

        // Ensure non-zero stride so buffer sizing and multiplication stay well-defined.
        let record_words = record_words.max(1);
        let has_viewport_field = fields
            .iter()
            .any(|field: &MeshRecordField| field.comp == MeshOutputComp::ViewportIndex);

        Self {
            fields,
            record_words,
            pos_x_record_offset,
            prim_viewport_mask_skew,
            indices_have_viewport: prim_viewport_mask_skew.is_some()
                && supports_viewport_vs
                && !has_viewport_field,
            clip_distances_written,
            uses_rt_layer,
            writes_point_size,
            position_mask,
        }
    }

    /// Whether primitives can share the vertices of this layout.
    ///
    /// They can't when a field has a value of its own for each primitive.
    #[must_use]
    pub fn supports_indexed_emission(&self) -> bool {
        !self
            .fields
            .iter()
            .any(|field| matches!(field.source, MeshRecordSource::PrimSkew(_)))
    }

    /// Whether a shader with `indices_per_prim` indices per primitive writes its vertices
    /// once, instead of once per corner.
    #[must_use]
    pub fn uses_indexed_emission(&self, indices_per_prim: u32) -> bool {
        // Points and lines don't vanish when all their indices are the same, so
        // primitives that may be culled need vertices of their own there.
        self.supports_indexed_emission()
            && (indices_per_prim >= 3 || self.prim_viewport_mask_skew.is_none())
    }
}

/// The most that a Mesh workgroup writes to `SB 0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MeshWorkgroupOutput {
    /// Number of vertex records.
    pub vertices: u32,
    /// Number of indices.
    pub indices: u32,
}

impl MeshWorkgroupOutput {
    /// Returns the output of a shader with these limits. `indexed` is whether it writes its
    /// vertices once ([`MeshRecordLayout::uses_indexed_emission`]).
    #[must_use]
    pub fn new(
        max_vertices: u32,
        max_primitives: u32,
        indices_per_prim: u32,
        indexed: bool,
    ) -> Self {
        let indices = max_primitives.min(MAX_WORKGROUP_PRIMITIVES) * indices_per_prim.max(1);
        let vertices = if indexed {
            max_vertices.clamp(1, MAX_WORKGROUP_VERTICES)
        } else {
            indices
        };
        Self { vertices, indices }
    }
}

/// Shared-memory partition for an Ampere Task or Mesh compute emulation shader.
#[derive(Debug, Clone, Copy)]
pub struct AmpereStageMemoryLayout {
    /// Byte offsets `[stage0_wg_id, stage1_in_payload, stage2_attr_or_out, stage3_prim_map]`
    /// returned by `GpuAccessor::query_ampere_stage_memory()`.
    pub offsets: [i32; 4],
    /// Total workgroup shared memory size in bytes.
    pub total_smem_bytes: i32,
    /// Number of 32-bit components per vertex in `stage[2]`.
    pub v_comp_count: u32,
    /// Total `u32` words occupied by the vertex skew region in `stage[2]`.
    pub v_total_words: u32,
    /// Number of 32-bit components per primitive in `stage[2]`.
    pub p_comp_count: u32,
    /// Number of `u32` words in the Task -> Mesh payload.
    pub payload_words: u32,
    /// Whether the index of a Mesh workgroup selects its slice of `SB 0`.
    ///
    /// Not with a Task shader, as most of the Mesh workgroups it may launch never run, and
    /// not for points and lines, as those can't be degenerate.
    pub fixed_output_slices: bool,
}

#[inline]
const fn align128(v: u32) -> u32 {
    (v + 127) & !127
}

/// Computes the workgroup shared-memory layout for an Ampere Task or Mesh shader.
#[must_use]
pub fn compute_stage_memory_layout(
    cfg: &AmpereMeshStageKind,
    has_lds_sts: bool,
) -> AmpereStageMemoryLayout {
    match *cfg {
        AmpereMeshStageKind::Task {
            payload_bytes,
            local_buffer_bytes,
            ..
        } => {
            let lds_base = if has_lds_sts {
                align128(local_buffer_bytes.max(1024))
            } else {
                0
            };
            let stage0 = lds_base;
            let stage2 = stage0 + 128;
            let pay_bytes = align128(payload_bytes.max(128));
            let s2_bytes = align128(pay_bytes.max(local_buffer_bytes));
            let total = (stage2 + s2_bytes).max(256);

            AmpereStageMemoryLayout {
                offsets: [stage0 as i32, stage0 as i32, stage2 as i32, stage2 as i32],
                total_smem_bytes: total as i32,
                v_comp_count: 0,
                v_total_words: 0,
                p_comp_count: 0,
                payload_words: pay_bytes / 4,
                fixed_output_slices: false,
            }
        }
        AmpereMeshStageKind::Mesh {
            has_task_shader,
            max_vertices,
            max_primitives,
            indices_per_prim,
            payload_bytes,
            mesh_smem_bytes,
            ref vertex_comps,
            ref prim_comps,
            ..
        } => {
            let lds_base = if has_lds_sts {
                align128(mesh_smem_bytes.max(1024))
            } else {
                0
            };
            let stage0 = lds_base;
            let pay_bytes = if has_task_shader {
                align128(payload_bytes.max(128))
            } else {
                0
            };
            let stage1 = if has_task_shader {
                stage0 + 128
            } else {
                stage0
            };
            let stage2 = if has_task_shader {
                stage1 + pay_bytes
            } else {
                stage0 + 128
            };

            let v_groups = max_vertices.max(1).div_ceil(32);
            let v_comp_count = vertex_comps.len() as u32;
            let v_total_bytes = v_groups * v_comp_count * 128;

            let p_groups = max_primitives.max(1).div_ceil(32);
            let p_comp_count = prim_comps.len() as u32;
            let p_total_bytes = p_groups * p_comp_count * 128;

            let scratch_bytes = align128(mesh_smem_bytes);
            let stage3 = stage2 + v_total_bytes + p_total_bytes + scratch_bytes;

            // Prim map: 4-byte header (byte 3 = prim_count) + 32-aligned prim blocks * idx/prim.
            let prim_map_bytes = align128(4 + p_groups * 32 * indices_per_prim.max(1));
            let total = (stage3 + prim_map_bytes).max(256);

            AmpereStageMemoryLayout {
                offsets: [stage0 as i32, stage1 as i32, stage2 as i32, stage3 as i32],
                total_smem_bytes: total as i32,
                v_comp_count,
                v_total_words: v_total_bytes / 4,
                p_comp_count,
                payload_words: pay_bytes / 4,
                fixed_output_slices: !has_task_shader && indices_per_prim >= 3,
            }
        }
    }
}

/// Emits atomic unsigned-min on a 4-source `StorageBuffer` element.
fn sb_atomic_min_u32(
    ctx: &mut EmitterContext,
    binding: i32,
    array_idx: Operand,
    value: Operand,
) -> Operand {
    let d = local();
    ctx.add_with_storage(
        Instruction::ATOMIC_MIN_U32,
        StorageKind::StorageBuffer,
        Some(d),
        &[const_val(binding), const_val(0), array_idx, value],
    );
    d
}

/// Counts a workgroup with output that did not fit ([`MESH_OVERFLOW_WORD`]).
fn count_overflow(ctx: &mut EmitterContext, sb1: i32) {
    let _ = ctx.atomic_add(
        StorageKind::StorageBuffer,
        sb1,
        const_val(0),
        const_val(MESH_OVERFLOW_WORD),
        const_val(1),
    );
}

/// Emits the Task shader compute prologue (sets `stage[0]` = `first_task + wg_id.x`
/// and zero-initializes `stage[2] + 4` = `mesh_wg_count`).
///
/// # Panics
///
/// Panics if `ctx.resource_manager().reservations` has not been populated.
pub fn emit_task_prologue(ctx: &mut EmitterContext, layout: &AmpereStageMemoryLayout) {
    let (smem_id, cb1) = {
        let rm = ctx.resource_manager();
        let res = rm
            .reservations
            .as_ref()
            .expect("reservations required for ampere task");
        (rm.shared_memory_id, res.vertex_info_constant_buffer_binding)
    };

    let tid = ctx.load_io_indexed(
        StorageKind::Input,
        &[const_val(IoVariable::ThreadId as i32), const_val(0)],
    );
    let is_t0 = ctx.i_compare_equal(tid, const_val(0));
    let lbl_sync = label();
    ctx.branch_if_false(lbl_sync, is_t0);

    let first_task =
        ctx.load_binding_2(StorageKind::ConstantBuffer, cb1, const_val(0), const_val(0));
    let wg_x = ctx.load_io_indexed(
        StorageKind::Input,
        &[const_val(IoVariable::CtaId as i32), const_val(0)],
    );
    let task_id = ctx.i_add(first_task, wg_x);
    ctx.store_3(
        StorageKind::SharedMemory,
        const_val(smem_id),
        const_val(layout.offsets[0] >> 2),
        task_id,
    );
    // Default mesh_wg_count = 0 so early-exiting task shaders emit zero mesh workgroups.
    ctx.store_3(
        StorageKind::SharedMemory,
        const_val(smem_id),
        const_val((layout.offsets[2] >> 2) + 1),
        const_val(0),
    );

    ctx.mark_label(lbl_sync);
    ctx.group_memory_barrier();
    ctx.barrier();
}

/// Emits the Task shader compute epilogue: atomically reserves Mesh workgroup
/// slots in `SB 2[0]`, copies payload words to `SB 2`, and writes
/// `{task_wg, local_mesh_wg}` entries to `SB 1`.
///
/// All reserved slots get an entry, as the Mesh dispatch covers them. They are empty
/// ([`NO_TASK_SLOT`]) if there is no room for the payload in `SB 2`.
///
/// # Panics
///
/// Panics if `ctx.resource_manager().reservations` has not been populated.
pub fn emit_task_epilogue(
    ctx: &mut EmitterContext,
    layout: &AmpereStageMemoryLayout,
    thread_count: u32,
    loop_var_id: i32,
) {
    let (smem_id, cb1, sb1, sb2) = {
        let rm = ctx.resource_manager();
        let res = rm
            .reservations
            .as_ref()
            .expect("reservations required for ampere task");
        (
            rm.shared_memory_id,
            res.vertex_info_constant_buffer_binding,
            res.geometry_vertex_output_storage_buffer_binding,
            res.geometry_index_output_storage_buffer_binding,
        )
    };

    ctx.group_memory_barrier();
    ctx.barrier();

    let s0_w = layout.offsets[0] >> 2;
    let s2_w = layout.offsets[2] >> 2;
    let tid = ctx.load_io_indexed(
        StorageKind::Input,
        &[const_val(IoVariable::ThreadId as i32), const_val(0)],
    );
    let wg_x = ctx.load_io_indexed(
        StorageKind::Input,
        &[const_val(IoVariable::CtaId as i32), const_val(0)],
    );

    // Whether the payload of the task workgroup fits in SB2.
    let task_cap = ctx.load_binding_2(StorageKind::ConstantBuffer, cb1, const_val(0), const_val(1));
    let slot_ok = ctx.i_compare_less_unsigned(wg_x, task_cap);

    // Thread 0 atomically allocates mesh workgroup slots.
    let is_t0 = ctx.i_compare_equal(tid, const_val(0));
    let lbl_after_alloc = label();
    ctx.branch_if_false(lbl_after_alloc, is_t0);

    ctx.store_3(
        StorageKind::SharedMemory,
        const_val(smem_id),
        const_val(s0_w + 1),
        const_val(0),
    );
    ctx.store_3(
        StorageKind::SharedMemory,
        const_val(smem_id),
        const_val(s0_w + 2),
        const_val(0),
    );

    let raw_cnt = ctx.load_2(
        StorageKind::SharedMemory,
        const_val(smem_id),
        const_val(s2_w + 1),
    );
    let has_work = ctx.i_compare_not_equal(raw_cnt, const_val(0));
    ctx.branch_if_false(lbl_after_alloc, has_work);

    // geometry_counts.x = max_mesh_wgs_cap.
    let max_wgs = ctx.load_binding_2(StorageKind::ConstantBuffer, cb1, const_val(1), const_val(0));
    let req_cnt = ctx.i_minimum_u32(raw_cnt, max_wgs);
    let base_wg = ctx.atomic_add(
        StorageKind::StorageBuffer,
        sb2,
        const_val(0),
        const_val(0),
        req_cnt,
    );

    let in_bounds = ctx.i_compare_less_unsigned(base_wg, max_wgs);
    let rem = ctx.i_subtract(max_wgs, base_wg);
    let fit = ctx.i_minimum_u32(req_cnt, rem);
    let safe_cnt = ctx.conditional_select(in_bounds, fit, const_val(0));

    // Clamp indirect dispatch X if overflow occurred so Mesh never dispatches past SB1.
    let all_fit = ctx.i_compare_equal(safe_cnt, raw_cnt);
    let complete = ctx.bitwise_and(all_fit, slot_ok);
    let lbl_no_ovf = label();
    ctx.branch_if_true(lbl_no_ovf, complete);
    let _ = sb_atomic_min_u32(ctx, sb2, const_val(0), max_wgs);
    count_overflow(ctx, sb1);
    ctx.mark_label(lbl_no_ovf);

    ctx.store_3(
        StorageKind::SharedMemory,
        const_val(smem_id),
        const_val(s0_w + 1),
        base_wg,
    );
    ctx.store_3(
        StorageKind::SharedMemory,
        const_val(smem_id),
        const_val(s0_w + 2),
        safe_cnt,
    );

    ctx.mark_label(lbl_after_alloc);
    ctx.group_memory_barrier();
    ctx.barrier();

    let safe_cnt = ctx.load_2(
        StorageKind::SharedMemory,
        const_val(smem_id),
        const_val(s0_w + 2),
    );
    let has_safe = ctx.i_compare_not_equal(safe_cnt, const_val(0));
    let lbl_done = label();
    ctx.branch_if_false(lbl_done, has_safe);

    // Cooperatively copy Task payload (stage[2] words 0..payload_words) to SB2.
    let payload_stride =
        ctx.load_binding_2(StorageKind::ConstantBuffer, cb1, const_val(0), const_val(3));
    let pay_off = ctx.i_multiply(wg_x, payload_stride);
    // geometry_counts.z = first word of the payloads.
    let pay_table =
        ctx.load_binding_2(StorageKind::ConstantBuffer, cb1, const_val(1), const_val(2));
    let pay_base = ctx.i_add(pay_table, pay_off);
    let all_words = ctx.i_minimum_u32(const_val(layout.payload_words as i32), payload_stride);
    let pay_words = ctx.conditional_select(slot_ok, all_words, const_val(0));

    ctx.store_binding(StorageKind::LocalMemory, loop_var_id, tid);
    let lbl_pay_loop = label();
    let lbl_pay_done = label();
    ctx.mark_label(lbl_pay_loop);
    let i = ctx.load_binding(StorageKind::LocalMemory, loop_var_id);
    let cont_pay = ctx.i_compare_less_unsigned(i, pay_words);
    ctx.branch_if_false(lbl_pay_done, cont_pay);

    let src_w = ctx.i_add(const_val(s2_w), i);
    let val = ctx.load_2(StorageKind::SharedMemory, const_val(smem_id), src_w);
    let dst_w = ctx.i_add(pay_base, i);
    ctx.store_binding_2(StorageKind::StorageBuffer, sb2, const_val(0), dst_w, val);

    let next_i = ctx.i_add(i, const_val(thread_count as i32));
    ctx.store_binding(StorageKind::LocalMemory, loop_var_id, next_i);
    ctx.branch(lbl_pay_loop);
    ctx.mark_label(lbl_pay_done);

    // Cooperatively populate SB1 work table: (task_wg, local_mesh_wg).
    let base_wg = ctx.load_2(
        StorageKind::SharedMemory,
        const_val(smem_id),
        const_val(s0_w + 1),
    );
    // geometry_counts.y = first word of the work table.
    let work_table =
        ctx.load_binding_2(StorageKind::ConstantBuffer, cb1, const_val(1), const_val(1));
    // Without an entry, a reserved slot would run what an earlier draw left there.
    let task_slot = ctx.conditional_select(slot_ok, wg_x, const_val(NO_TASK_SLOT as i32));
    ctx.store_binding(StorageKind::LocalMemory, loop_var_id, tid);
    let lbl_wt_loop = label();
    ctx.mark_label(lbl_wt_loop);
    let j = ctx.load_binding(StorageKind::LocalMemory, loop_var_id);
    let cont_wt = ctx.i_compare_less_unsigned(j, safe_cnt);
    ctx.branch_if_false(lbl_done, cont_wt);

    let entry = ctx.i_add(base_wg, j);
    let entry_x2 = ctx.shift_left(entry, const_val(1));
    let wt0 = ctx.i_add(work_table, entry_x2);
    let wt1 = ctx.i_add(wt0, const_val(1));
    ctx.store_binding_2(
        StorageKind::StorageBuffer,
        sb1,
        const_val(0),
        wt0,
        task_slot,
    );
    ctx.store_binding_2(StorageKind::StorageBuffer, sb1, const_val(0), wt1, j);

    let next_j = ctx.i_add(j, const_val(thread_count as i32));
    ctx.store_binding(StorageKind::LocalMemory, loop_var_id, next_j);
    ctx.branch(lbl_wt_loop);

    ctx.mark_label(lbl_done);
}

/// Emits the Mesh shader compute prologue:
/// - If preceded by a Task shader: copies parent Task payload into `stage[1]`
///   and writes `local_mesh_wg_id` into `stage[1] + 0` (and `stage[0] + 0`).
///   Returns from the shader if the work table entry is empty ([`NO_TASK_SLOT`]).
/// - Otherwise: writes `first_task + gl_WorkGroupID.x` into `stage[0] + 0`.
/// - Always zero-initializes `stage[3] + 0` (`prim_count = 0`).
///
/// # Panics
///
/// Panics if `ctx.resource_manager().reservations` has not been populated.
pub fn emit_mesh_prologue(
    ctx: &mut EmitterContext,
    layout: &AmpereStageMemoryLayout,
    has_task_shader: bool,
    thread_count: u32,
    loop_var_id: i32,
) {
    let (smem_id, cb1, sb1, sb2) = {
        let rm = ctx.resource_manager();
        let res = rm
            .reservations
            .as_ref()
            .expect("reservations required for ampere mesh");
        (
            rm.shared_memory_id,
            res.vertex_info_constant_buffer_binding,
            res.geometry_vertex_output_storage_buffer_binding,
            res.geometry_index_output_storage_buffer_binding,
        )
    };

    let s0_w = layout.offsets[0] >> 2;
    let s1_w = layout.offsets[1] >> 2;
    let s3_w = layout.offsets[3] >> 2;

    let tid = ctx.load_io_indexed(
        StorageKind::Input,
        &[const_val(IoVariable::ThreadId as i32), const_val(0)],
    );
    let wg_x = ctx.load_io_indexed(
        StorageKind::Input,
        &[const_val(IoVariable::CtaId as i32), const_val(0)],
    );

    if has_task_shader {
        let work_table =
            ctx.load_binding_2(StorageKind::ConstantBuffer, cb1, const_val(1), const_val(1));
        let entry_x2 = ctx.shift_left(wg_x, const_val(1));
        let wt0 = ctx.i_add(work_table, entry_x2);
        let wt1 = ctx.i_add(wt0, const_val(1));
        let task_slot = ctx.load_binding_2(StorageKind::StorageBuffer, sb1, const_val(0), wt0);
        let local_mesh_id = ctx.load_binding_2(StorageKind::StorageBuffer, sb1, const_val(0), wt1);

        let payload_stride =
            ctx.load_binding_2(StorageKind::ConstantBuffer, cb1, const_val(0), const_val(3));
        let pay_off = ctx.i_multiply(task_slot, payload_stride);
        let pay_table =
            ctx.load_binding_2(StorageKind::ConstantBuffer, cb1, const_val(1), const_val(2));
        let pay_base = ctx.i_add(pay_table, pay_off);
        let all_words = ctx.i_minimum_u32(const_val(layout.payload_words as i32), payload_stride);
        let task_cap =
            ctx.load_binding_2(StorageKind::ConstantBuffer, cb1, const_val(0), const_val(1));
        let has_task = ctx.i_compare_less_unsigned(task_slot, task_cap);
        let pay_words = ctx.conditional_select(has_task, all_words, const_val(0));

        // Cooperatively copy parent task payload into stage[1].
        ctx.store_binding(StorageKind::LocalMemory, loop_var_id, tid);
        let lbl_copy = label();
        let lbl_copy_done = label();
        ctx.mark_label(lbl_copy);
        let i = ctx.load_binding(StorageKind::LocalMemory, loop_var_id);
        let cont = ctx.i_compare_less_unsigned(i, pay_words);
        ctx.branch_if_false(lbl_copy_done, cont);

        let src_w = ctx.i_add(pay_base, i);
        let val = ctx.load_binding_2(StorageKind::StorageBuffer, sb2, const_val(0), src_w);
        let dst_w = ctx.i_add(const_val(s1_w), i);
        ctx.store_3(StorageKind::SharedMemory, const_val(smem_id), dst_w, val);

        let next_i = ctx.i_add(i, const_val(thread_count as i32));
        ctx.store_binding(StorageKind::LocalMemory, loop_var_id, next_i);
        ctx.branch(lbl_copy);
        ctx.mark_label(lbl_copy_done);

        ctx.group_memory_barrier();
        ctx.barrier();

        // Thread 0 overwrites stage[1] + 0 with local_mesh_id and clears prim_count.
        let is_t0 = ctx.i_compare_equal(tid, const_val(0));
        let lbl_t0_done = label();
        ctx.branch_if_false(lbl_t0_done, is_t0);
        ctx.store_3(
            StorageKind::SharedMemory,
            const_val(smem_id),
            const_val(s1_w),
            local_mesh_id,
        );
        ctx.store_3(
            StorageKind::SharedMemory,
            const_val(smem_id),
            const_val(s0_w),
            local_mesh_id,
        );
        ctx.store_3(
            StorageKind::SharedMemory,
            const_val(smem_id),
            const_val(s0_w + 1),
            task_slot,
        );
        ctx.store_3(
            StorageKind::SharedMemory,
            const_val(smem_id),
            const_val(s3_w),
            const_val(0),
        );
        ctx.mark_label(lbl_t0_done);
        ctx.group_memory_barrier();
        ctx.barrier();

        // The invocations have to agree on this for the barriers that follow. It is only
        // evident that they do if they get the slot from shared memory, not from SB1.
        let task_slot = ctx.load_2(
            StorageKind::SharedMemory,
            const_val(smem_id),
            const_val(s0_w + 1),
        );
        let has_task = ctx.i_compare_less_unsigned(task_slot, task_cap);
        let lbl_has_task = label();
        ctx.branch_if_true(lbl_has_task, has_task);
        ctx.return_void();
        ctx.mark_label(lbl_has_task);
    } else {
        let is_t0 = ctx.i_compare_equal(tid, const_val(0));
        let lbl_t0_done = label();
        ctx.branch_if_false(lbl_t0_done, is_t0);
        let first_task =
            ctx.load_binding_2(StorageKind::ConstantBuffer, cb1, const_val(0), const_val(0));
        let global_wg = ctx.i_add(first_task, wg_x);
        ctx.store_3(
            StorageKind::SharedMemory,
            const_val(smem_id),
            const_val(s0_w),
            global_wg,
        );
        ctx.store_3(
            StorageKind::SharedMemory,
            const_val(smem_id),
            const_val(s3_w),
            const_val(0),
        );
        ctx.mark_label(lbl_t0_done);
        ctx.group_memory_barrier();
        ctx.barrier();
    }
}

/// Adds a constant, which takes no instruction if it is `0`.
fn add_offset(ctx: &mut EmitterContext, base: Operand, offset: i32) -> Operand {
    if offset == 0 {
        base
    } else {
        ctx.i_add(base, const_val(offset))
    }
}

/// What the parts of the Mesh epilogue have in common.
struct MeshEpilogue<'a> {
    layout: &'a AmpereStageMemoryLayout,
    record: &'a MeshRecordLayout,
    smem_id: i32,
    cb1: i32,
    sb0: i32,
    sb1: i32,
    loop_var_id: i32,
    /// Index of the invocation in its workgroup.
    tid: Operand,
    thread_count: i32,
    max_vertices: i32,
    max_primitives: i32,
    /// Indices per primitive.
    ipp: i32,
    /// Whether vertices are written once, instead of once per corner.
    indexed: bool,
    /// The most that the workgroup writes.
    output: MeshWorkgroupOutput,
}

impl MeshEpilogue<'_> {
    fn load_shared(&self, ctx: &mut EmitterContext, word: Operand) -> Operand {
        ctx.load_2(StorageKind::SharedMemory, const_val(self.smem_id), word)
    }

    fn store_shared(&self, ctx: &mut EmitterContext, word: i32, value: Operand) {
        ctx.store_3(
            StorageKind::SharedMemory,
            const_val(self.smem_id),
            const_val(word),
            value,
        );
    }

    fn store_output(&self, ctx: &mut EmitterContext, word: Operand, value: Operand) {
        ctx.store_binding_2(
            StorageKind::StorageBuffer,
            self.sb0,
            const_val(0),
            word,
            value,
        );
    }

    /// Loads a component of `vertex_counts` (field 0) or `geometry_counts` (field 1).
    fn load_count(&self, ctx: &mut EmitterContext, field: i32, component: i32) -> Operand {
        ctx.load_binding_2(
            StorageKind::ConstantBuffer,
            self.cb1,
            const_val(field),
            const_val(component),
        )
    }

    /// Loads the most vertices that fit in `SB 0`.
    fn load_max_out_verts(&self, ctx: &mut EmitterContext) -> Operand {
        self.load_count(ctx, 0, 2)
    }

    /// Loads the most indices that fit in `SB 0`.
    fn load_max_out_indices(&self, ctx: &mut EmitterContext) -> Operand {
        self.load_count(ctx, 1, 3)
    }

    /// Returns the word of an index in `SB 0`, where they follow the vertex records.
    fn index_word(&self, ctx: &mut EmitterContext, index: Operand) -> Operand {
        let max_out_verts = self.load_max_out_verts(ctx);
        let index_table = ctx.i_multiply(max_out_verts, const_val(self.record.record_words as i32));
        ctx.i_add(index_table, index)
    }

    /// Loads how many primitives the guest wrote.
    fn load_prim_count(&self, ctx: &mut EmitterContext) -> Operand {
        let hdr_word = self.load_shared(ctx, const_val(self.layout.offsets[3] >> 2));
        let shifted = ctx.shift_right_u32(hdr_word, const_val(24));
        let raw_prims = ctx.bitwise_and(shifted, const_val(0xff));
        ctx.i_minimum_u32(raw_prims, const_val(self.max_primitives))
    }

    /// Starts a loop in which the invocations of the workgroup share the items below
    /// `end`, from the item `first` of this invocation on. Returns the label that repeats
    /// it, and the current item.
    fn begin_shared_loop(
        &self,
        ctx: &mut EmitterContext,
        first: Operand,
        end: Operand,
        lbl_exit: Operand,
    ) -> (Operand, Operand) {
        ctx.store_binding(StorageKind::LocalMemory, self.loop_var_id, first);
        let lbl_loop = label();
        ctx.mark_label(lbl_loop);
        let item = ctx.load_binding(StorageKind::LocalMemory, self.loop_var_id);
        let cont = ctx.i_compare_less_unsigned(item, end);
        ctx.branch_if_false(lbl_exit, cont);
        (lbl_loop, item)
    }

    /// Goes on with the next item of a loop from [`Self::begin_shared_loop`].
    fn end_shared_loop(&self, ctx: &mut EmitterContext, lbl_loop: Operand, item: Operand) {
        let next = ctx.i_add(item, const_val(self.thread_count));
        ctx.store_binding(StorageKind::LocalMemory, self.loop_var_id, next);
        ctx.branch(lbl_loop);
    }

    /// Returns the word of the first component of vertex `v` in `stage[2]`.
    fn vertex_word(&self, ctx: &mut EmitterContext, v: Operand) -> Operand {
        let grp = ctx.shift_right_u32(v, const_val(5));
        let lane = ctx.bitwise_and(v, const_val(31));
        let grp_words = (self.layout.v_comp_count * 32) as i32;
        let grp_off = ctx.i_multiply(grp, const_val(grp_words));
        let in_grp = ctx.i_add(grp_off, lane);
        ctx.i_add(const_val(self.layout.offsets[2] >> 2), in_grp)
    }

    /// Returns the word of the first component of primitive `p` in `stage[2]`.
    fn primitive_word(&self, ctx: &mut EmitterContext, p: Operand) -> Operand {
        let grp = ctx.shift_right_u32(p, const_val(5));
        let lane = ctx.bitwise_and(p, const_val(31));
        let grp_words = (self.layout.p_comp_count * 32) as i32;
        let grp_off = ctx.i_multiply(grp, const_val(grp_words));
        let in_grp = ctx.i_add(grp_off, lane);
        let base = (self.layout.offsets[2] >> 2) + self.layout.v_total_words as i32;
        ctx.i_add(const_val(base), in_grp)
    }

    /// Loads a component of the vertex or primitive that starts at `base_w`.
    fn load_component(&self, ctx: &mut EmitterContext, base_w: Operand, skew_idx: u32) -> Operand {
        let word = add_offset(ctx, base_w, (skew_idx * 32) as i32);
        self.load_shared(ctx, word)
    }

    /// Loads the `ViewportMask` of the primitive that starts at `p_base_w`, if the
    /// shader writes one. Returns whether it is empty, which culls the primitive, and
    /// the bits that select the viewport in its indices.
    fn load_viewport_mask(
        &self,
        ctx: &mut EmitterContext,
        p_base_w: Operand,
    ) -> (Option<Operand>, Option<Operand>) {
        let Some(skew_idx) = self.record.prim_viewport_mask_skew else {
            return (None, None);
        };
        let mask = self.load_component(ctx, p_base_w, skew_idx);
        let is_culled = ctx.i_compare_equal(mask, const_val(0));
        let viewport_bits = self.record.indices_have_viewport.then(|| {
            // Only the first viewport of the mask gets the primitive.
            let lsb = ctx.find_lsb(mask);
            let viewport = ctx.i_maximum_s32(lsb, const_val(0));
            ctx.shift_left(viewport, const_val(INDEX_VIEWPORT_SHIFT))
        });
        (Some(is_culled), viewport_bits)
    }

    /// Loads the vertex of a corner from the primitive map in `stage[3]`.
    fn load_corner(&self, ctx: &mut EmitterContext, first_corner: Operand, k: i32) -> Operand {
        let byte_pos = ctx.i_add(const_val(self.layout.offsets[3] + 4 + k), first_corner);
        let map_w = ctx.shift_right_u32(byte_pos, const_val(2));
        let byte_in_w = ctx.bitwise_and(byte_pos, const_val(3));
        let bit_shift = ctx.shift_left(byte_in_w, const_val(3));
        let packed = self.load_shared(ctx, map_w);
        let shifted_idx = ctx.shift_right_u32(packed, bit_shift);
        let raw_v = ctx.bitwise_and(shifted_idx, const_val(0xff));
        ctx.i_minimum_u32(raw_v, const_val(self.max_vertices - 1))
    }

    /// Emits what thread 0 does: reserves room for the primitives of the workgroup.
    ///
    /// Leaves in `stage[0]` the first index (word 1), the primitives that fit (word 2)
    /// and in indexed mode the first vertex (word 3). Goes to `lbl_none` with `0`
    /// primitives if there is nothing to emit.
    fn reserve_output(&self, ctx: &mut EmitterContext, lbl_none: Operand) {
        let s0_w = self.layout.offsets[0] >> 2;
        self.store_shared(ctx, s0_w + 1, const_val(0));
        self.store_shared(ctx, s0_w + 2, const_val(0));

        let prim_count = self.load_prim_count(ctx);
        let has_prims = ctx.i_compare_not_equal(prim_count, const_val(0));
        ctx.branch_if_false(lbl_none, has_prims);

        let max_out_verts = self.load_max_out_verts(ctx);
        let mut max_out_indices = self.load_max_out_indices(ctx);
        if self.indexed {
            // The guest doesn't tell how many vertices it wrote, so there has to be room
            // for all it may write. Without that no primitive is emitted, and the indices
            // must not be reserved either, as the draw would read them.
            let base_vert = ctx.atomic_add(
                StorageKind::StorageBuffer,
                self.sb1,
                const_val(0),
                const_val(MESH_VERTEX_CURSOR_WORD),
                const_val(self.max_vertices),
            );
            let end_vert = ctx.i_add(base_vert, const_val(self.max_vertices));
            let fits = ctx.i_compare_less_or_equal_unsigned(end_vert, max_out_verts);
            let lbl_fits = label();
            ctx.branch_if_true(lbl_fits, fits);
            count_overflow(ctx, self.sb1);
            ctx.branch(lbl_none);
            ctx.mark_label(lbl_fits);
            self.store_shared(ctx, s0_w + 3, base_vert);
        } else {
            // There is a vertex for each index.
            max_out_indices = ctx.i_minimum_u32(max_out_indices, max_out_verts);
        }

        let emit_indices = ctx.i_multiply(prim_count, const_val(self.ipp));
        let req_indices = ctx.i_minimum_u32(emit_indices, max_out_indices);
        let base_index = ctx.atomic_add(
            StorageKind::StorageBuffer,
            self.sb1,
            const_val(0),
            const_val(0),
            req_indices,
        );

        let in_bounds = ctx.i_compare_less_unsigned(base_index, max_out_indices);
        let rem_indices = ctx.i_subtract(max_out_indices, base_index);
        let fit_indices = ctx.i_minimum_u32(req_indices, rem_indices);
        let safe_indices = ctx.conditional_select(in_bounds, fit_indices, const_val(0));

        // Clamp VkDrawIndexedIndirectCommand.indexCount on overflow.
        let overflow = ctx.i_compare_less_unsigned(safe_indices, emit_indices);
        let lbl_no_ovf = label();
        ctx.branch_if_false(lbl_no_ovf, overflow);
        let _ = sb_atomic_min_u32(ctx, self.sb1, const_val(0), max_out_indices);
        count_overflow(ctx, self.sb1);
        ctx.mark_label(lbl_no_ovf);

        // Safe primitive count: if no overflow, use prim_count directly; else
        // floor(safe_indices / ipp).
        let safe_prims = if self.ipp == 1 {
            safe_indices
        } else if self.ipp == 2 {
            ctx.shift_right_u32(safe_indices, const_val(1))
        } else {
            // Exact integer division by 3 for small unsigned values (safe_indices < 2^28):
            // multiply_high_u32(x, 0x5555_5556) == floor(x / 3) for all x < 2^31.
            let div3 = ctx.multiply_high_u32(safe_indices, const_val(0x5555_5556u32 as i32));
            ctx.conditional_select(overflow, div3, prim_count)
        };

        self.store_shared(ctx, s0_w + 1, base_index);
        self.store_shared(ctx, s0_w + 2, safe_prims);
    }

    /// Emits the first loop of indexed mode: writes every vertex of the workgroup once.
    fn emit_vertices(&self, ctx: &mut EmitterContext, base_vert: Operand) {
        let lbl_exit = label();
        let (lbl_loop, v) =
            self.begin_shared_loop(ctx, self.tid, const_val(self.max_vertices), lbl_exit);

        let v_base_w = self.vertex_word(ctx, v);
        let out_vert = ctx.i_add(base_vert, v);
        let dst_base = ctx.i_multiply(out_vert, const_val(self.record.record_words as i32));
        for field in &self.record.fields {
            // There are no other fields in indexed mode.
            if let MeshRecordSource::VertexSkew(skew_idx) = field.source {
                let val = self.load_component(ctx, v_base_w, skew_idx);
                let dst_w = add_offset(ctx, dst_base, field.record_offset as i32);
                self.store_output(ctx, dst_w, val);
            }
        }

        self.end_shared_loop(ctx, lbl_loop, v);
        ctx.mark_label(lbl_exit);
    }

    /// Emits the second loop of indexed mode: writes the indices of the primitives from
    /// word `index_base_w` of `SB 0` on.
    fn emit_indices(
        &self,
        ctx: &mut EmitterContext,
        safe_prims: Operand,
        base_vert: Operand,
        index_base_w: Operand,
    ) {
        let lbl_exit = label();
        let (lbl_loop, p) = self.begin_shared_loop(ctx, self.tid, safe_prims, lbl_exit);

        let p_base_w = self.primitive_word(ctx, p);
        let (culled, viewport_bits) = self.load_viewport_mask(ctx, p_base_w);
        let first_corner = ctx.i_multiply(p, const_val(self.ipp));
        let dst_base = ctx.i_add(index_base_w, first_corner);
        for k in 0..self.ipp {
            let v = self.load_corner(ctx, first_corner, k);
            let mut index = ctx.i_add(base_vert, v);
            if let Some(viewport_bits) = viewport_bits {
                index = ctx.bitwise_or(index, viewport_bits);
            }
            if let Some(is_culled) = culled {
                // A triangle with three times the same vertex covers nothing.
                index = ctx.conditional_select(is_culled, const_val(0), index);
            }
            let dst_w = add_offset(ctx, dst_base, k);
            self.store_output(ctx, dst_w, index);
        }

        self.end_shared_loop(ctx, lbl_loop, p);
        ctx.mark_label(lbl_exit);
    }

    /// Emits the loop of flat mode: writes every corner of the primitives as a vertex,
    /// and an index that refers to it from word `index_base_w` of `SB 0` on.
    fn emit_corners(
        &self,
        ctx: &mut EmitterContext,
        safe_prims: Operand,
        base_vert: Operand,
        index_base_w: Operand,
    ) {
        let lbl_exit = label();
        let (lbl_loop, p) = self.begin_shared_loop(ctx, self.tid, safe_prims, lbl_exit);

        let p_base_w = self.primitive_word(ctx, p);
        let (culled, viewport_bits) = self.load_viewport_mask(ctx, p_base_w);
        let first_corner = ctx.i_multiply(p, const_val(self.ipp));
        let out_vert_base = ctx.i_add(base_vert, first_corner);
        let index_dst_base = ctx.i_add(index_base_w, first_corner);
        for k in 0..self.ipp {
            let v = self.load_corner(ctx, first_corner, k);
            let v_base_w = self.vertex_word(ctx, v);
            let out_vert = add_offset(ctx, out_vert_base, k);
            let dst_base = ctx.i_multiply(out_vert, const_val(self.record.record_words as i32));

            for field in &self.record.fields {
                let (base_w, skew_idx) = match field.source {
                    MeshRecordSource::VertexSkew(skew_idx) => (v_base_w, skew_idx),
                    MeshRecordSource::PrimSkew(skew_idx) => (p_base_w, skew_idx),
                };
                let mut val = self.load_component(ctx, base_w, skew_idx);
                if self.record.pos_x_record_offset == Some(field.record_offset) {
                    if let Some(is_culled) = culled {
                        // NaN Position.x causes hardware rasterizer to discard the primitive cleanly.
                        let nan = const_val(0x7fc0_0000u32 as i32);
                        val = ctx.conditional_select(is_culled, nan, val);
                    }
                }
                let dst_w = add_offset(ctx, dst_base, field.record_offset as i32);
                self.store_output(ctx, dst_w, val);
            }

            let index = viewport_bits.map_or(out_vert, |bits| ctx.bitwise_or(out_vert, bits));
            let index_dst_w = add_offset(ctx, index_dst_base, k);
            self.store_output(ctx, index_dst_w, index);
        }

        self.end_shared_loop(ctx, lbl_loop, p);
        ctx.mark_label(lbl_exit);
    }

    /// Emits the loops that write the primitives of the workgroup, with their indices from
    /// word `index_base_w` of `SB 0` on.
    fn emit_primitives(
        &self,
        ctx: &mut EmitterContext,
        safe_prims: Operand,
        base_vert: Operand,
        index_base_w: Operand,
    ) {
        if self.indexed {
            self.emit_vertices(ctx, base_vert);
            self.emit_indices(ctx, safe_prims, base_vert, index_base_w);
        } else {
            self.emit_corners(ctx, safe_prims, base_vert, index_base_w);
        }
    }

    /// Emits the output of a workgroup to where it can reserve room for it.
    fn emit_compacted(&self, ctx: &mut EmitterContext) {
        // Thread 0 extracts prim_count and reserves room in SB0.
        let is_t0 = ctx.i_compare_equal(self.tid, const_val(0));
        let lbl_after_alloc = label();
        ctx.branch_if_false(lbl_after_alloc, is_t0);
        self.reserve_output(ctx, lbl_after_alloc);
        ctx.mark_label(lbl_after_alloc);
        ctx.group_memory_barrier();
        ctx.barrier();

        let s0_w = self.layout.offsets[0] >> 2;
        let base_index = self.load_shared(ctx, const_val(s0_w + 1));
        let safe_prims = self.load_shared(ctx, const_val(s0_w + 2));
        let has_safe = ctx.i_compare_not_equal(safe_prims, const_val(0));
        let lbl_done = label();
        ctx.branch_if_false(lbl_done, has_safe);

        let index_base_w = self.index_word(ctx, base_index);
        let base_vert = if self.indexed {
            self.load_shared(ctx, const_val(s0_w + 3))
        } else {
            // There is a vertex for each index.
            base_index
        };
        self.emit_primitives(ctx, safe_prims, base_vert, index_base_w);

        ctx.mark_label(lbl_done);
    }

    /// Emits the output of a workgroup to the slice of `SB 0` that its index selects.
    ///
    /// The draw reads the slices of all workgroups, so each of them writes all its indices.
    fn emit_fixed_slice(&self, ctx: &mut EmitterContext) {
        let slice_verts = const_val(self.output.vertices as i32);
        let slice_indices = const_val(self.output.indices as i32);
        let wg_x = ctx.load_io_indexed(
            StorageKind::Input,
            &[const_val(IoVariable::CtaId as i32), const_val(0)],
        );
        let base_vert = ctx.i_multiply(wg_x, slice_verts);
        let base_index = ctx.i_multiply(wg_x, slice_indices);

        let max_out_verts = self.load_max_out_verts(ctx);
        let max_out_indices = self.load_max_out_indices(ctx);
        let end_vert = ctx.i_add(base_vert, slice_verts);
        let end_index = ctx.i_add(base_index, slice_indices);
        let verts_fit = ctx.i_compare_less_or_equal_unsigned(end_vert, max_out_verts);
        let indices_fit = ctx.i_compare_less_or_equal_unsigned(end_index, max_out_indices);
        let fits = ctx.bitwise_and(verts_fit, indices_fit);

        // The index count doesn't depend on what the workgroups write, so the first one
        // sets it for all.
        let is_t0 = ctx.i_compare_equal(self.tid, const_val(0));
        let lbl_header_done = label();
        ctx.branch_if_false(lbl_header_done, is_t0);
        let is_first = ctx.i_compare_equal(wg_x, const_val(0));
        let lbl_count_done = label();
        ctx.branch_if_false(lbl_count_done, is_first);
        let task_count = self.load_count(ctx, 0, 1);
        let all_indices = ctx.i_multiply(task_count, slice_indices);
        let index_count = ctx.i_minimum_u32(all_indices, max_out_indices);
        ctx.store_binding_2(
            StorageKind::StorageBuffer,
            self.sb1,
            const_val(0),
            const_val(0),
            index_count,
        );
        ctx.mark_label(lbl_count_done);
        ctx.branch_if_true(lbl_header_done, fits);
        count_overflow(ctx, self.sb1);
        ctx.mark_label(lbl_header_done);

        let lbl_done = label();
        ctx.branch_if_false(lbl_done, fits);

        let prim_count = self.load_prim_count(ctx);
        let index_base_w = self.index_word(ctx, base_index);
        let has_prims = ctx.i_compare_not_equal(prim_count, const_val(0));
        let lbl_pad = label();
        ctx.branch_if_false(lbl_pad, has_prims);
        self.emit_primitives(ctx, prim_count, base_vert, index_base_w);
        ctx.mark_label(lbl_pad);

        // A triangle with three times the same vertex covers nothing.
        let used_indices = ctx.i_multiply(prim_count, const_val(self.ipp));
        let first = ctx.i_add(used_indices, self.tid);
        let (lbl_loop, i) = self.begin_shared_loop(ctx, first, slice_indices, lbl_done);
        let dst_w = ctx.i_add(index_base_w, i);
        self.store_output(ctx, dst_w, const_val(0));
        self.end_shared_loop(ctx, lbl_loop, i);

        ctx.mark_label(lbl_done);
    }
}

/// Emits the Mesh shader compute epilogue into `SB 0` and `SB 1`.
///
/// Reads `prim_count` from `stage[3]` byte 3, finds room for the primitives
/// ([`AmpereStageMemoryLayout::fixed_output_slices`]), sets or atomically increments
/// `VkDrawIndexedIndirectCommand.indexCount` in `SB 1`, and cooperatively unpacks the
/// `SoA` attributes from `stage[2]` into vertex records and indices in `SB 0`.
///
/// # Panics
///
/// Panics if `ctx.resource_manager().reservations` has not been populated.
#[allow(clippy::too_many_arguments)]
pub fn emit_mesh_epilogue(
    ctx: &mut EmitterContext,
    layout: &AmpereStageMemoryLayout,
    record: &MeshRecordLayout,
    thread_count: u32,
    max_vertices: u32,
    max_primitives: u32,
    indices_per_prim: u32,
    loop_var_id: i32,
) {
    let (smem_id, cb1, sb0, sb1) = {
        let rm = ctx.resource_manager();
        let res = rm
            .reservations
            .as_ref()
            .expect("reservations required for ampere mesh");
        (
            rm.shared_memory_id,
            res.vertex_info_constant_buffer_binding,
            res.vertex_output_storage_buffer_binding,
            res.geometry_vertex_output_storage_buffer_binding,
        )
    };

    ctx.group_memory_barrier();
    ctx.barrier();

    let tid = ctx.load_io_indexed(
        StorageKind::Input,
        &[const_val(IoVariable::ThreadId as i32), const_val(0)],
    );
    let indexed = record.uses_indexed_emission(indices_per_prim);
    let epilogue = MeshEpilogue {
        layout,
        record,
        smem_id,
        cb1,
        sb0,
        sb1,
        loop_var_id,
        tid,
        thread_count: thread_count.max(1) as i32,
        max_vertices: max_vertices.clamp(1, MAX_WORKGROUP_VERTICES) as i32,
        max_primitives: max_primitives.min(MAX_WORKGROUP_PRIMITIVES) as i32,
        ipp: indices_per_prim.max(1) as i32,
        indexed,
        output: MeshWorkgroupOutput::new(max_vertices, max_primitives, indices_per_prim, indexed),
    };

    if layout.fixed_output_slices {
        epilogue.emit_fixed_slice(ctx);
    } else {
        epilogue.emit_compacted(ctx);
    }
}

/// Emits the IR body for the Mesh passthrough Vertex Shader that unpacks each
/// `gl_VertexIndex` record from `SB 0` into standard Vulkan vertex outputs.
///
/// `gl_VertexIndex` comes from the index buffer behind the records.
pub fn emit_mesh_passthrough_vs_ir(
    ctx: &mut EmitterContext,
    record: &MeshRecordLayout,
    sb0_binding: i32,
    use_opengl_vertex_id: bool,
    point_size: f32,
) {
    let mut vertex_index = if use_opengl_vertex_id {
        ctx.load_io(StorageKind::Input, IoVariable::VertexId as i32, None)
    } else {
        ctx.load_io(StorageKind::Input, IoVariable::VertexIndex as i32, None)
    };
    if record.indices_have_viewport {
        let viewport = ctx.shift_right_u32(vertex_index, const_val(INDEX_VIEWPORT_SHIFT));
        ctx.store_io(
            StorageKind::Output,
            IoVariable::ViewportIndex as i32,
            None,
            viewport,
        );
        vertex_index = ctx.bitwise_and(vertex_index, const_val((1 << INDEX_VIEWPORT_SHIFT) - 1));
    }

    let base_offset = ctx.i_multiply(vertex_index, const_val(record.record_words as i32));

    // Default unwritten Position components to (0, 0, 0, 1) and PointSize if needed.
    let pos_io = const_val(IoVariable::Position as i32);
    for c in 0..4u8 {
        if (record.position_mask & (1u8 << c)) == 0 {
            let def = if c == 3 { const_f(1.0) } else { const_f(0.0) };
            ctx.store_io_indexed(StorageKind::Output, &[pos_io, const_val(i32::from(c)), def]);
        }
    }
    if !record.writes_point_size {
        ctx.store_io(
            StorageKind::Output,
            IoVariable::PointSize as i32,
            None,
            const_f(point_size),
        );
    }
    if record.clip_distances_written != 0 {
        initialize_clip_distances(ctx, !record.clip_distances_written);
        ctx.clip_distances_written = record.clip_distances_written;
    }

    for field in &record.fields {
        let word_off = if field.record_offset == 0 {
            base_offset
        } else {
            ctx.i_add(base_offset, const_val(field.record_offset as i32))
        };
        let value = ctx.load_binding_2(
            StorageKind::StorageBuffer,
            sb0_binding,
            const_val(0),
            word_off,
        );

        match field.comp {
            MeshOutputComp::Position(c) => {
                ctx.store_io_indexed(
                    StorageKind::Output,
                    &[pos_io, const_val(i32::from(c)), value],
                );
            }
            MeshOutputComp::PointSize => {
                ctx.store_io(
                    StorageKind::Output,
                    IoVariable::PointSize as i32,
                    None,
                    value,
                );
            }
            MeshOutputComp::ClipDistance(idx) => {
                ctx.store_io_indexed(
                    StorageKind::Output,
                    &[
                        const_val(IoVariable::ClipDistance as i32),
                        const_val(i32::from(idx)),
                        value,
                    ],
                );
            }
            MeshOutputComp::Layer => {
                ctx.store_io(StorageKind::Output, IoVariable::Layer as i32, None, value);
            }
            MeshOutputComp::ViewportIndex => {
                ctx.store_io(
                    StorageKind::Output,
                    IoVariable::ViewportIndex as i32,
                    None,
                    value,
                );
            }
            MeshOutputComp::UserDefined {
                location,
                component,
            } => {
                ctx.store_io_indexed(
                    StorageKind::Output,
                    &[
                        const_val(IoVariable::UserDefined as i32),
                        const_val(i32::from(location)),
                        const_val(i32::from(component)),
                        value,
                    ],
                );
            }
            MeshOutputComp::PrimitiveId | MeshOutputComp::ViewportMask | MeshOutputComp::Skip => {}
        }
    }

    let _ = ctx.prepare_for_return();
    ctx.return_void();
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use super::*;
    use crate::constants::{SUPPORT_BUFFER_BINDING, support_buffer_field};
    use crate::descriptors::SetBindingPair;
    use crate::enums::ShaderStage;
    use crate::gpu_accessor::GpuAccessor;
    use crate::ir::interpreter::evaluate;
    use crate::ir::{IrNode, OperandType, Operation};
    use crate::translation::resource_manager::ResourceManager;
    use crate::translation::resource_reservations::ResourceReservations;
    use crate::translation::shader_header::ShaderHeader;
    use crate::translation::target::{TargetApi, TargetLanguage, TranslationFlags};
    use crate::translation::translation_options::TranslationOptions;
    use crate::translation::translator;

    struct MeshTestAccessor {
        words: Vec<u64>,
        stage_mem: Option<[i32; 4]>,
        reduced_precision: bool,
    }

    impl MeshTestAccessor {
        fn new(words: Vec<u64>, stage_mem: Option<[i32; 4]>) -> Self {
            Self {
                words,
                stage_mem,
                reduced_precision: false,
            }
        }
    }

    impl GpuAccessor for MeshTestAccessor {
        fn get_code(&self, address: u64, _minimum_size: i32) -> &[u64] {
            let idx = (address / 8) as usize;
            self.words.get(idx..).unwrap_or(&[])
        }
        fn query_host_reduced_precision(&self) -> bool {
            self.reduced_precision
        }
        fn query_ampere_stage_memory(&self) -> Option<&[i32]> {
            self.stage_mem.as_ref().map(<[i32; 4]>::as_slice)
        }
        fn create_constant_buffer_binding(&self, index: i32) -> SetBindingPair {
            SetBindingPair::new(0, 2 + index)
        }
        fn create_image_binding(&self, _count: i32, _is_buffer: bool) -> SetBindingPair {
            SetBindingPair::new(3, 0)
        }
        fn create_storage_buffer_binding(&self, index: i32) -> SetBindingPair {
            SetBindingPair::new(1, 3 + index)
        }
        fn create_texture_binding(&self, _count: i32, _is_buffer: bool) -> SetBindingPair {
            SetBindingPair::new(2, 34)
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

    fn make_sph_v4_with_omap(
        raw_stage: u32,
        omap_ab: u32,
        omap_gen: [u32; 4],
        omap_c: u16,
        omap_d: u8,
        insts: &[(u64, u64)],
    ) -> Vec<u64> {
        let mut h = [0u32; 32]; // 0x80 bytes SPH v4
        // sph_type=1 (VTG), version=4, stage=raw_stage
        h[0] = 1 | (4 << 5) | (raw_stage << 10);
        h[12] = omap_ab << 16;
        h[13] = (omap_ab >> 16) | (omap_gen[0] << 16);
        h[14] = (omap_gen[0] >> 16) | (omap_gen[1] << 16);
        h[15] = (omap_gen[1] >> 16) | (omap_gen[2] << 16);
        h[16] = (omap_gen[2] >> 16) | (omap_gen[3] << 16);
        h[17] = omap_gen[3] >> 16;
        h[18] = u32::from(omap_c);
        h[19] = u32::from(omap_d) << 24;

        let mut words = Vec::with_capacity(16 + insts.len() * 2);
        for chunk in h.chunks_exact(2) {
            words.push(u64::from(chunk[0]) | (u64::from(chunk[1]) << 32));
        }
        for &(lo, hi) in insts {
            words.push(lo);
            words.push(hi);
        }
        words
    }

    fn ampere_exit() -> (u64, u64) {
        // EXIT (0x94d), PT guard (bits 12..15 = 7), PT cond (bits 87..90 = 7).
        (0x94d | (7 << 12), 7u64 << (87 - 64))
    }

    fn ampere_isbewr(ra: u64, rb: u64, imm: u64, mode: u64) -> (u64, u64) {
        let lo = 0x927 | (7 << 12) | (ra << 24) | (rb << 32) | ((imm & 0xffff) << 40);
        let hi = mode << (72 - 64);
        (lo, hi)
    }

    fn ampere_s2r(
        rd: u64,
        sreg: u64,
        wr_bar: u64,
        wait_mask: u64,
        pred: u64,
        pred_inv: bool,
    ) -> (u64, u64) {
        let mut lo = 0x919 | ((pred & 7) << 12) | ((rd & 0xff) << 16);
        if pred_inv {
            lo |= 1 << 15;
        }
        let hi = ((sreg & 0xff) << (72 - 64))
            | ((wr_bar & 7) << (110 - 64))
            | ((wait_mask & 0x3f) << (116 - 64));
        (lo, hi)
    }

    /// Counts the instructions of a SPIR-V module that `matches` accepts, which gets
    /// all words of each.
    fn count_instructions(spv: &[u8], matches: impl Fn(&[u32]) -> bool) -> usize {
        assert_eq!(spv.len() % 4, 0);
        let words: Vec<u32> = spv
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let mut idx = 5;
        let mut count = 0;
        while idx < words.len() {
            let wc = (words[idx] >> 16) as usize;
            assert!(wc >= 1 && idx + wc <= words.len());
            if matches(&words[idx..idx + wc]) {
                count += 1;
            }
            idx += wc;
        }
        count
    }

    /// Counts `OpDecorate %id NoContraction` (opcode 71, decoration 42).
    fn count_no_contraction(spv: &[u8]) -> usize {
        count_instructions(spv, |inst| {
            inst[0] & 0xffff == 71 && inst.get(2) == Some(&42)
        })
    }

    /// Counts `OpAtomicIAdd` (opcode 234). Compaction has one for the indices, and with
    /// indexed emission another for the vertices. Anything that may not fit has one for
    /// the overflow counter.
    fn count_atomic_adds(spv: &[u8]) -> usize {
        count_instructions(spv, |inst| inst[0] & 0xffff == 234)
    }

    const POSITION_COMPS: [MeshOutputComp; 4] = [
        MeshOutputComp::Position(0),
        MeshOutputComp::Position(1),
        MeshOutputComp::Position(2),
        MeshOutputComp::Position(3),
    ];

    /// Per-primitive output that is forwarded to the fragment shader.
    const PRIM_USER_COMP: MeshOutputComp = MeshOutputComp::UserDefined {
        location: 1,
        component: 0,
    };

    /// Runs the IR of a compute stage with one invocation.
    struct IrMachine {
        /// `vertex_counts` and `geometry_counts` of `CB 1`.
        constants: [[u32; 4]; 2],
        /// Clip distances that the guest has enabled, from the support buffer.
        user_clip_mask: u32,
        /// Storage buffers by binding.
        storage: HashMap<u32, Vec<u32>>,
        shared: Vec<u32>,
        private: u32,
        /// Index of the workgroup.
        workgroup: u32,
        /// Any other input.
        input: u32,
        /// Outputs by their variable and element.
        outputs: HashMap<Vec<u32>, u32>,
    }

    impl IrMachine {
        /// Returns the word that is at the operands of a load or store.
        fn word(&mut self, kind: StorageKind, at: &[u32]) -> &mut u32 {
            match kind {
                StorageKind::ConstantBuffer if at[0] == SUPPORT_BUFFER_BINDING => {
                    let field = support_buffer_field::BDA_PAGE_TABLE_ADDR as u32;
                    assert_eq!(at[1..], [field, 3]);
                    &mut self.user_clip_mask
                }
                StorageKind::ConstantBuffer => &mut self.constants[at[1] as usize][at[2] as usize],
                StorageKind::StorageBuffer => {
                    let buffer = self.storage.get_mut(&at[0]).expect("bound buffer");
                    &mut buffer[at[2] as usize]
                }
                StorageKind::SharedMemory => &mut self.shared[at[1] as usize],
                StorageKind::LocalMemory => &mut self.private,
                StorageKind::Input if at[0] == IoVariable::CtaId as u32 => &mut self.workgroup,
                StorageKind::Input => &mut self.input,
                StorageKind::Output => self.outputs.entry(at.to_vec()).or_default(),
                _ => panic!("unexpected storage kind {kind:?}"),
            }
        }

        fn run(&mut self, code: &[IrNode]) {
            let ops: Vec<&Operation> = code
                .iter()
                .map(|node| match node {
                    IrNode::Op(op) => op,
                    _ => panic!("unexpected node {node:?}"),
                })
                .collect();
            let labels: HashMap<Operand, usize> = ops
                .iter()
                .enumerate()
                .filter(|(_, op)| op.inst == Instruction::MARK_LABEL)
                .map(|(index, op)| (op.dests[0], index))
                .collect();
            let mut locals: HashMap<Operand, u32> = HashMap::new();
            let mut next = 0;

            while let Some(op) = ops.get(next) {
                next += 1;
                let src: Vec<u32> = op
                    .sources
                    .iter()
                    .map(|operand| match operand.op_type {
                        OperandType::Constant => operand.value as u32,
                        _ => locals[operand],
                    })
                    .collect();

                let value = match op.inst {
                    Instruction::RETURN => return,
                    Instruction::MARK_LABEL
                    | Instruction::BARRIER
                    | Instruction::GROUP_MEMORY_BARRIER => continue,
                    Instruction::BRANCH => {
                        next = labels[&op.dests[0]];
                        continue;
                    }
                    Instruction::BRANCH_IF_FALSE => {
                        if src[0] == 0 {
                            next = labels[&op.dests[0]];
                        }
                        continue;
                    }
                    Instruction::BRANCH_IF_TRUE => {
                        if src[0] != 0 {
                            next = labels[&op.dests[0]];
                        }
                        continue;
                    }
                    Instruction::STORE => {
                        let (value, at) = src.split_last().expect("stored value");
                        *self.word(op.storage_kind, at) = *value;
                        continue;
                    }
                    Instruction::LOAD => *self.word(op.storage_kind, &src),
                    Instruction::ATOMIC_ADD => {
                        let (value, at) = src.split_last().expect("added value");
                        let word = self.word(op.storage_kind, at);
                        let old = *word;
                        *word = old.wrapping_add(*value);
                        old
                    }
                    Instruction::ATOMIC_MIN_U32 => {
                        let (value, at) = src.split_last().expect("limit");
                        let word = self.word(op.storage_kind, at);
                        let old = *word;
                        *word = old.min(*value);
                        old
                    }
                    inst => evaluate(inst, &src),
                };
                locals.insert(op.dests[0], value);
            }
        }

        /// Runs all invocations of a workgroup. The first one reserves output for the
        /// others, so it has to be done before they start.
        fn run_workgroup(&mut self, code: &[IrNode], workgroup: u32) {
            self.workgroup = workgroup;
            for thread in 0..TEST_THREADS {
                self.input = thread;
                self.run(code);
            }
        }
    }

    /// Word that no test writes.
    const UNWRITTEN: u32 = 0xdead_beef;
    /// Invocations in a workgroup of [`IrMachine::run_workgroup`].
    const TEST_THREADS: u32 = 3;
    /// Vertices the mesh shaders of the epilogue tests may write.
    const TEST_VERTICES: u32 = 4;
    /// Primitives the mesh shaders of the epilogue tests may write.
    const TEST_PRIMITIVES: u32 = 8;
    /// Indices in a fixed slice of the epilogue tests.
    const SLICE_INDICES: usize = TEST_PRIMITIVES as usize * 3;

    /// Vertices of a primitive, and the values of its per-primitive outputs.
    type TestPrim<'a> = (&'a [u8], &'a [u32]);

    /// What the epilogue tests expect as component `comp` of vertex `v`.
    const fn vertex_value(v: u32, comp: u32) -> u32 {
        0x100 + v * 16 + comp
    }

    /// Buffers after the mesh epilogue ran.
    struct EpilogueOutput {
        records: Vec<u32>,
        indices: Vec<u32>,
        /// Header of `SB 1`.
        header: Vec<u32>,
    }

    /// Creates a context for code that is run with [`IrMachine::run_workgroup`], and the
    /// variable for its loops.
    fn compute_context(layout: &AmpereStageMemoryLayout) -> (EmitterContext, i32) {
        let mut manager = ResourceManager::new(
            ShaderStage::Compute,
            Arc::new(MeshTestAccessor::new(Vec::new(), None)),
            Some(ResourceReservations::new(false, true)),
        );
        manager.set_current_shared_memory(layout.total_smem_bytes, true);
        let loop_var_id = manager.add_private_u32("mesh_loop_idx");
        let mut ctx = EmitterContext::new();
        ctx.set_resource_manager(manager);
        (ctx, loop_var_id)
    }

    /// Runs the epilogue for workgroups with the given indices and primitives, one after
    /// another. Their vertices have [`vertex_value`]s. `capacity` is what `SB 0` has room
    /// for.
    fn run_mesh_epilogue(
        has_task_shader: bool,
        p_comps: &[MeshOutputComp],
        workgroups: &[(u32, &[TestPrim])],
        capacity: MeshWorkgroupOutput,
    ) -> EpilogueOutput {
        let first_prim = workgroups.iter().find_map(|(_, prims)| prims.first());
        let ipp = first_prim.expect("primitive").0.len() as u32;
        let cfg = AmpereMeshStageKind::Mesh {
            has_task_shader,
            thread_count: TEST_THREADS,
            max_vertices: TEST_VERTICES,
            max_primitives: TEST_PRIMITIVES,
            indices_per_prim: ipp,
            payload_bytes: 0,
            mesh_smem_bytes: 0,
            vertex_comps: POSITION_COMPS.to_vec(),
            prim_comps: p_comps.to_vec(),
        };
        let layout = compute_stage_memory_layout(&cfg, false);
        let record = MeshRecordLayout::build(&POSITION_COMPS, p_comps, true, true);

        let reservations = ResourceReservations::new(false, true);
        let sb0 = reservations.vertex_output_storage_buffer_binding as u32;
        let sb1 = reservations.geometry_vertex_output_storage_buffer_binding as u32;
        let (mut ctx, loop_var_id) = compute_context(&layout);
        emit_mesh_epilogue(
            &mut ctx,
            &layout,
            &record,
            TEST_THREADS,
            TEST_VERTICES,
            TEST_PRIMITIVES,
            ipp,
            loop_var_id,
        );
        let code = ctx.get_operations();

        let record_words = capacity.vertices * record.record_words;
        let mut machine = IrMachine {
            user_clip_mask: 0,
            constants: [
                [0, workgroups.len() as u32, capacity.vertices, 0],
                [0, 0, 0, capacity.indices],
            ],
            storage: HashMap::from([
                (
                    sb0,
                    vec![UNWRITTEN; (record_words + capacity.indices) as usize],
                ),
                (sb1, vec![0, 1, 0, 0, 0, 0, 0]),
            ]),
            shared: Vec::new(),
            private: 0,
            workgroup: 0,
            input: 0,
            outputs: HashMap::new(),
        };
        for &(workgroup, prims) in workgroups {
            // Shared memory as the guest shader leaves it.
            let mut shared = vec![0u32; layout.total_smem_bytes as usize / 4];
            let attributes = layout.offsets[2] as usize / 4;
            for v in 0..TEST_VERTICES {
                for comp in 0..POSITION_COMPS.len() as u32 {
                    shared[attributes + (comp * 32 + v) as usize] = vertex_value(v, comp);
                }
            }
            let prim_attributes = attributes + layout.v_total_words as usize;
            let mut map = vec![0, 0, 0, prims.len() as u8];
            for (p, (corners, values)) in prims.iter().enumerate() {
                map.extend_from_slice(corners);
                for (comp, value) in values.iter().enumerate() {
                    shared[prim_attributes + comp * 32 + p] = *value;
                }
            }
            for (i, byte) in map.into_iter().enumerate() {
                shared[layout.offsets[3] as usize / 4 + i / 4] |= u32::from(byte) << (i % 4 * 8);
            }
            machine.shared = shared;
            machine.run_workgroup(&code, workgroup);
        }

        let mut records = machine.storage.remove(&sb0).expect("SB 0");
        let indices = records.split_off(record_words as usize);
        EpilogueOutput {
            records,
            indices,
            header: machine.storage.remove(&sb1).expect("SB 1"),
        }
    }

    const fn capacity(vertices: u32, indices: u32) -> MeshWorkgroupOutput {
        MeshWorkgroupOutput { vertices, indices }
    }

    /// Records of the vertices `0..TEST_VERTICES`, written once.
    fn unique_records() -> Vec<u32> {
        (0..TEST_VERTICES)
            .flat_map(|v| (0..4).map(move |comp| vertex_value(v, comp)))
            .collect()
    }

    #[test]
    fn only_primitive_fields_rule_out_indexed_emission() {
        let build = |p_comps: &[MeshOutputComp]| {
            MeshRecordLayout::build(&POSITION_COMPS, p_comps, true, true)
        };
        assert!(build(&[]).supports_indexed_emission());
        // The mask only decides whether the primitive is there.
        assert!(build(&[MeshOutputComp::ViewportMask]).supports_indexed_emission());
        // Vertices have this one already.
        assert!(build(&[MeshOutputComp::Position(0)]).supports_indexed_emission());
        assert!(!build(&[PRIM_USER_COMP]).supports_indexed_emission());
        assert!(
            !build(&[MeshOutputComp::ViewportMask, PRIM_USER_COMP]).supports_indexed_emission()
        );
    }

    #[test]
    fn indexed_epilogue_writes_each_vertex_once() {
        let prims: [TestPrim; 2] = [(&[0, 1, 2], &[]), (&[2, 1, 3], &[])];
        let out = run_mesh_epilogue(true, &[], &[(0, &prims), (1, &prims)], capacity(16, 16));

        assert_eq!(out.header, [12, 1, 0, 0, 0, 2 * TEST_VERTICES, 0]);
        assert_eq!(
            out.records[..32],
            [unique_records(), unique_records()].concat()
        );
        assert!(out.records[32..].iter().all(|&word| word == UNWRITTEN));
        assert_eq!(out.indices[..12], [0, 1, 2, 2, 1, 3, 4, 5, 6, 6, 5, 7]);
        assert!(out.indices[12..].iter().all(|&word| word == UNWRITTEN));
    }

    #[test]
    fn indexed_epilogue_makes_culled_triangles_degenerate() {
        let prims: [TestPrim; 3] = [(&[0, 1, 2], &[1]), (&[2, 1, 3], &[0]), (&[1, 2, 3], &[1])];
        let p_comps = [MeshOutputComp::ViewportMask];
        let out = run_mesh_epilogue(true, &p_comps, &[(0, &prims)], capacity(16, 16));

        assert_eq!(out.header, [9, 1, 0, 0, 0, TEST_VERTICES, 0]);
        assert_eq!(out.records[..16], unique_records());
        assert_eq!(out.indices[..9], [0, 1, 2, 0, 0, 0, 1, 2, 3]);
    }

    #[test]
    fn indexed_epilogue_only_emits_workgroups_with_room_for_their_vertices() {
        // Room for the vertices of one workgroup, but for the indices of two.
        let prims: [TestPrim; 1] = [(&[0, 1, 2], &[])];
        let out = run_mesh_epilogue(true, &[], &[(0, &prims), (1, &prims)], capacity(7, 6));

        // The second workgroup is counted as lost.
        assert_eq!(out.header, [3, 1, 0, 0, 0, 2 * TEST_VERTICES, 1]);
        assert_eq!(out.records[..16], unique_records());
        assert!(out.records[16..].iter().all(|&word| word == UNWRITTEN));
        assert_eq!(out.indices, [0, 1, 2, UNWRITTEN, UNWRITTEN, UNWRITTEN]);
    }

    #[test]
    fn vertices_and_indices_have_separate_capacities() {
        // Meshlets have more indices than vertices. This is just enough for two of them.
        let prims: [TestPrim; TEST_PRIMITIVES as usize] = [(&[0, 1, 2], &[]); 8];
        let workgroups: [(u32, &[TestPrim]); 2] = [(0, &prims), (1, &prims)];
        let out = run_mesh_epilogue(true, &[], &workgroups, capacity(8, 48));
        assert_eq!(out.header, [48, 1, 0, 0, 0, 8, 0]);
        assert_eq!(out.records, [unique_records(), unique_records()].concat());
        let indices = [[0, 1, 2].repeat(8), [4, 5, 6].repeat(8)].concat();
        assert_eq!(out.indices, indices);

        // Each of them is lost if either its vertices or its indices don't fit.
        for capacity in [capacity(7, 48), capacity(8, 24)] {
            let out = run_mesh_epilogue(true, &[], &workgroups, capacity);
            assert_eq!(out.header, [24, 1, 0, 0, 0, 8, 1]);
            assert_eq!(out.indices[..24], indices[..24]);
        }

        // There is a vertex for each index in flat mode.
        let prims: [TestPrim; 2] = [(&[0, 1, 2], &[7]), (&[2, 1, 3], &[7])];
        for (capacity, header) in [
            (capacity(6, 6), [6, 1, 0, 0, 0, 0, 0]),
            (capacity(3, 6), [3, 1, 0, 0, 0, 0, 1]),
            (capacity(6, 3), [3, 1, 0, 0, 0, 0, 1]),
        ] {
            let out = run_mesh_epilogue(true, &[PRIM_USER_COMP], &[(0, &prims)], capacity);
            assert_eq!(out.header, header);
        }
    }

    #[test]
    fn indexed_epilogue_only_emits_primitives_with_room_for_their_indices() {
        let prims: [TestPrim; 3] = [(&[0, 1, 2], &[]), (&[2, 1, 3], &[]), (&[1, 2, 3], &[])];
        let out = run_mesh_epilogue(true, &[], &[(0, &prims), (1, &prims)], capacity(8, 8));

        // The last two indices make no triangle. Both workgroups lost some.
        assert_eq!(out.header, [8, 1, 0, 0, 0, 2 * TEST_VERTICES, 2]);
        assert_eq!(out.indices, [0, 1, 2, 2, 1, 3, UNWRITTEN, UNWRITTEN]);
    }

    #[test]
    fn primitive_fields_make_the_epilogue_write_each_corner() {
        let p_comps = [PRIM_USER_COMP, MeshOutputComp::ViewportMask];
        let prims: [TestPrim; 2] = [(&[0, 1, 2], &[77, 1]), (&[2, 1, 3], &[88, 0])];
        let out = run_mesh_epilogue(true, &p_comps, &[(0, &prims)], capacity(16, 16));

        // No vertices are reserved apart from the indices.
        assert_eq!(out.header, [6, 1, 0, 0, 0, 0, 0]);
        assert_eq!(out.indices[..6], [0, 1, 2, 3, 4, 5]);
        let mut expected = Vec::new();
        for (v, prim, culled) in [
            (0, 77, false),
            (1, 77, false),
            (2, 77, false),
            (2, 88, true),
            (1, 88, true),
            (3, 88, true),
        ] {
            expected.push(if culled {
                0x7fc0_0000
            } else {
                vertex_value(v, 0)
            });
            expected.extend((1..4).map(|comp| vertex_value(v, comp)));
            expected.push(prim);
        }
        assert_eq!(out.records[..30], expected);
        assert!(out.records[30..].iter().all(|&word| word == UNWRITTEN));
    }

    #[test]
    fn lines_that_may_be_culled_keep_vertices_of_their_own() {
        let prims: [TestPrim; 2] = [(&[0, 1], &[1]), (&[1, 2], &[0])];
        let p_comps = [MeshOutputComp::ViewportMask];
        let out = run_mesh_epilogue(false, &p_comps, &[(0, &prims)], capacity(16, 16));

        assert_eq!(out.header, [4, 1, 0, 0, 0, 0, 0]);
        assert_eq!(out.indices[..4], [0, 1, 2, 3]);
        assert_eq!(out.records[0], vertex_value(0, 0));
        assert_eq!(out.records[4], vertex_value(1, 0));
        assert_eq!(out.records[8], 0x7fc0_0000);
        assert_eq!(out.records[12], 0x7fc0_0000);

        // Lines that are always drawn can share vertices.
        let prims: [TestPrim; 2] = [(&[0, 1], &[]), (&[1, 2], &[])];
        let out = run_mesh_epilogue(false, &[], &[(0, &prims)], capacity(16, 16));
        assert_eq!(out.header, [4, 1, 0, 0, 0, TEST_VERTICES, 0]);
        assert_eq!(out.indices[..4], [0, 1, 1, 2]);
    }

    #[test]
    fn fixed_slices_do_not_depend_on_the_order_of_workgroups() {
        for (p_comps, value, slice_vertices) in [
            (&[][..], &[][..], TEST_VERTICES),
            (&[PRIM_USER_COMP][..], &[7][..], SLICE_INDICES as u32),
        ] {
            let prims: [TestPrim; 2] = [(&[0, 1, 2], value), (&[2, 1, 3], value)];
            let workgroups: [(u32, &[TestPrim]); 3] = [(0, &prims), (1, &[]), (2, &prims[..1])];
            let capacity = capacity(3 * slice_vertices, 3 * SLICE_INDICES as u32);
            let out = run_mesh_epilogue(false, p_comps, &workgroups, capacity);

            // The vertex cursor isn't used.
            assert_eq!(out.header, [3 * SLICE_INDICES as u32, 1, 0, 0, 0, 0, 0]);
            let (first, rest) = out.indices.split_at(SLICE_INDICES);
            let (second, third) = rest.split_at(SLICE_INDICES);
            let base = 2 * slice_vertices;
            if p_comps.is_empty() {
                assert_eq!(first[..6], [0, 1, 2, 2, 1, 3]);
            } else {
                assert_eq!(first[..6], [0, 1, 2, 3, 4, 5]);
            }
            assert_eq!(third[..3], [base, base + 1, base + 2]);
            // All other triangles are degenerate.
            for padding in [&first[6..], second, &third[3..]] {
                assert!(padding.iter().all(|&index| index == 0));
            }
            let record_words = out.records.len() / capacity.vertices as usize;
            let slice_words = slice_vertices as usize * record_words;
            for (slice, is_written) in [true, false, true].into_iter().enumerate() {
                let word = out.records[slice * slice_words];
                assert_eq!(word != UNWRITTEN, is_written);
            }

            for order in [[2, 1, 0], [1, 2, 0], [2, 0, 1]] {
                let other =
                    run_mesh_epilogue(false, p_comps, &order.map(|i| workgroups[i]), capacity);
                assert_eq!(other.header, out.header);
                assert_eq!(other.indices, out.indices);
                assert_eq!(other.records, out.records);
            }
        }
    }

    #[test]
    fn fixed_slices_without_room_are_counted() {
        let prims: [TestPrim; 1] = [(&[0, 1, 2], &[])];
        let workgroups: [(u32, &[TestPrim]); 3] = [(0, &prims), (1, &prims), (2, &prims)];
        let indices = SLICE_INDICES as u32;
        for (capacity, count) in [
            (capacity(11, 3 * indices), 3 * indices),
            (capacity(12, 2 * indices), 2 * indices),
        ] {
            let out = run_mesh_epilogue(false, &[], &workgroups, capacity);
            assert_eq!(out.header, [count, 1, 0, 0, 0, 0, 1]);
            assert!(out.records[32..].iter().all(|&word| word == UNWRITTEN));
            let (written, lost) = out.indices.split_at(2 * SLICE_INDICES);
            assert!(written.iter().all(|&index| index < 2 * TEST_VERTICES));
            assert!(lost.iter().all(|&word| word == UNWRITTEN));
        }
    }

    #[test]
    fn workgroup_outputs_are_limited_by_their_byte_sized_counts() {
        let output = MeshWorkgroupOutput::new;
        assert_eq!(output(64, 126, 3, true), capacity(64, 378));
        assert_eq!(output(64, 126, 3, false), capacity(378, 378));
        assert_eq!(output(1000, 1000, 3, true), capacity(256, 765));
        assert_eq!(output(0, 1, 0, true), capacity(1, 1));
    }

    /// Word at which the work table and the payloads of the Task tests start.
    const TEST_TABLE: u32 = 8;
    /// Task workgroups with room for their payload in the Task tests.
    const TEST_TASKS: u32 = 2;
    /// Entry that an earlier draw left in the work table.
    const STALE_ENTRY: [u32; 2] = [1, 99];

    /// Bindings of `SB 0`, `SB 1` and `SB 2`.
    fn storage_bindings() -> [u32; 3] {
        let reservations = ResourceReservations::new(false, true);
        [
            reservations.vertex_output_storage_buffer_binding,
            reservations.geometry_vertex_output_storage_buffer_binding,
            reservations.geometry_index_output_storage_buffer_binding,
        ]
        .map(|binding| binding as u32)
    }

    /// Runs the Task epilogue for workgroups that launch the given number of Mesh
    /// workgroups, and returns `SB 1` and `SB 2`. Each payload is filled with the index of
    /// its workgroup.
    fn run_task_epilogue(mesh_counts: &[u32], max_mesh_wgs: u32) -> (Vec<u32>, Vec<u32>) {
        let cfg = AmpereMeshStageKind::Task {
            thread_count: TEST_THREADS,
            payload_bytes: 128,
            local_buffer_bytes: 128,
        };
        let layout = compute_stage_memory_layout(&cfg, false);
        let (mut ctx, loop_var_id) = compute_context(&layout);
        emit_task_epilogue(&mut ctx, &layout, TEST_THREADS, loop_var_id);
        let code = ctx.get_operations();

        let [_, sb1, sb2] = storage_bindings();
        let mut table = vec![0; TEST_TABLE as usize];
        table.extend(STALE_ENTRY.repeat(max_mesh_wgs as usize));
        let payloads = TEST_TABLE + TEST_TASKS * layout.payload_words;
        let mut dispatch = vec![UNWRITTEN; payloads as usize];
        dispatch[..4].copy_from_slice(&[0, 1, 1, 0]);
        let mut machine = IrMachine {
            user_clip_mask: 0,
            constants: [
                [0, TEST_TASKS, 0, layout.payload_words],
                [max_mesh_wgs, TEST_TABLE, TEST_TABLE, 0],
            ],
            storage: HashMap::from([(sb1, table), (sb2, dispatch)]),
            shared: Vec::new(),
            private: 0,
            workgroup: 0,
            input: 0,
            outputs: HashMap::new(),
        };
        for (workgroup, &mesh_count) in mesh_counts.iter().enumerate() {
            machine.shared = vec![workgroup as u32; layout.total_smem_bytes as usize / 4];
            machine.shared[layout.offsets[2] as usize / 4 + 1] = mesh_count;
            machine.run_workgroup(&code, workgroup as u32);
        }
        (
            machine.storage.remove(&sb1).expect("SB 1"),
            machine.storage.remove(&sb2).expect("SB 2"),
        )
    }

    #[test]
    fn task_epilogue_launches_all_mesh_workgroups_that_fit() {
        let (table, dispatch) = run_task_epilogue(&[2, 3], 5);
        assert_eq!(table[MESH_OVERFLOW_WORD as usize], 0);
        assert_eq!(table[TEST_TABLE as usize..], [0, 0, 0, 1, 1, 0, 1, 1, 1, 2]);
        assert_eq!(dispatch[..4], [5, 1, 1, 0]);

        // The second workgroup only gets two of the slots it wants.
        let (table, dispatch) = run_task_epilogue(&[2, 3], 4);
        assert_eq!(table[MESH_OVERFLOW_WORD as usize], 1);
        assert_eq!(table[TEST_TABLE as usize..], [0, 0, 0, 1, 1, 0, 1, 1]);
        assert_eq!(dispatch[..4], [4, 1, 1, 0]);

        // A single one with more than what fits.
        let (table, dispatch) = run_task_epilogue(&[9], 4);
        assert_eq!(table[MESH_OVERFLOW_WORD as usize], 1);
        assert_eq!(table[TEST_TABLE as usize..], [0, 0, 0, 1, 0, 2, 0, 3]);
        assert_eq!(dispatch[..4], [4, 1, 1, 0]);
    }

    #[test]
    fn task_epilogue_empties_the_slots_of_workgroups_without_payload() {
        // There is only room for the payloads of the first two.
        let (table, dispatch) = run_task_epilogue(&[1, 1, 2], 5);
        assert_eq!(table[MESH_OVERFLOW_WORD as usize], 1);
        let empty = NO_TASK_SLOT;
        let entries: Vec<&[u32]> = table[TEST_TABLE as usize..].chunks(2).collect();
        assert_eq!(
            entries,
            [[0, 0], [1, 0], [empty, 0], [empty, 1], STALE_ENTRY]
        );
        // The dispatch covers the empty slots, but not the stale one.
        assert_eq!(dispatch[..4], [4, 1, 1, 0]);
        let payloads = &dispatch[TEST_TABLE as usize..];
        let (first, second) = payloads.split_at(payloads.len() / 2);
        // The second word is the number of Mesh workgroups.
        assert_eq!((first[0], first[1], first[2]), (0, 1, 0));
        assert_eq!((second[0], second[1], second[2]), (1, 1, 1));
    }

    #[test]
    fn mesh_workgroups_with_an_empty_slot_do_nothing() {
        let cfg = AmpereMeshStageKind::Mesh {
            has_task_shader: true,
            thread_count: TEST_THREADS,
            max_vertices: TEST_VERTICES,
            max_primitives: TEST_PRIMITIVES,
            indices_per_prim: 3,
            payload_bytes: 128,
            mesh_smem_bytes: 0,
            vertex_comps: POSITION_COMPS.to_vec(),
            prim_comps: Vec::new(),
        };
        let layout = compute_stage_memory_layout(&cfg, false);
        let [sb0, sb1, sb2] = storage_bindings();
        let (mut ctx, loop_var_id) = compute_context(&layout);
        emit_mesh_prologue(&mut ctx, &layout, true, TEST_THREADS, loop_var_id);
        // Stands for the guest shader.
        ctx.store_binding_2(
            StorageKind::StorageBuffer,
            sb0 as i32,
            const_val(0),
            const_val(0),
            const_val(1),
        );
        let code = ctx.get_operations();

        for (entry, has_run) in [([1, 5], true), ([NO_TASK_SLOT, 5], false)] {
            let mut table = vec![0; TEST_TABLE as usize];
            table.extend(entry);
            let payload: Vec<u32> = (0..TEST_TABLE + TEST_TASKS * layout.payload_words).collect();
            let mut machine = IrMachine {
                user_clip_mask: 0,
                constants: [
                    [0, TEST_TASKS, 0, layout.payload_words],
                    [1, TEST_TABLE, TEST_TABLE, 0],
                ],
                storage: HashMap::from([(sb0, vec![0]), (sb1, table), (sb2, payload)]),
                shared: vec![0; layout.total_smem_bytes as usize / 4],
                private: 0,
                workgroup: 0,
                input: 0,
                outputs: HashMap::new(),
            };
            machine.run_workgroup(&code, 0);
            assert_eq!(machine.storage[&sb0], [u32::from(has_run)]);

            let payload = &machine.shared[layout.offsets[1] as usize / 4..];
            assert_eq!(payload[0], 5);
            let third = TEST_TABLE + layout.payload_words + TEST_THREADS;
            assert_eq!(payload[TEST_THREADS as usize], u32::from(has_run) * third);
        }
    }

    #[test]
    fn primitive_fields_make_the_mesh_shader_flat() {
        let mesh_words = make_sph_v4_with_omap(
            3,
            0xfu32 << 28,
            [0; 4],
            0,
            0,
            &[ampere_isbewr(255, 0, 3, 0x80), ampere_exit()],
        );
        let p_comps = vec![PRIM_USER_COMP];
        let record = MeshRecordLayout::build(&POSITION_COMPS, &p_comps, true, true);
        assert!(!record.supports_indexed_emission());
        let mesh_cfg = AmpereMeshStageKind::Mesh {
            has_task_shader: false,
            thread_count: 32,
            max_vertices: 64,
            max_primitives: 64,
            indices_per_prim: 3,
            payload_bytes: 0,
            mesh_smem_bytes: 0,
            vertex_comps: POSITION_COMPS.to_vec(),
            prim_comps: p_comps,
        };
        let mesh_layout = compute_stage_memory_layout(&mesh_cfg, false);
        let mesh_acc = MeshTestAccessor::new(mesh_words, Some(mesh_layout.offsets));
        let opts = TranslationOptions {
            target_language: TargetLanguage::Spirv,
            target_api: TargetApi::Vulkan,
            flags: TranslationFlags::AMPERE,
        };
        let mut mesh_ctx = translator::create_context(0, Box::new(mesh_acc), opts);
        let mesh_prog = mesh_ctx.translate_ampere_mesh(&mesh_cfg, &mesh_layout, Some(&record));
        let mesh_spv = mesh_prog.binary_code.as_ref().expect("mesh spirv");
        // Each primitive has three vertices of its own.
        assert_eq!(mesh_prog.info.geometry_max_output_vertices, 64 * 3);
        // Only for the overflow counter, as the slices are fixed.
        assert!(mesh_layout.fixed_output_slices);
        assert_eq!(count_atomic_adds(mesh_spv), 1);
    }

    #[test]
    fn sph_collect_vtg_output_components_order() {
        // Position.xyzw (bits 28..31) + Layer (bit 25) + UserDefined loc0.xy + ClipDistance[0] + ViewportMask
        let omap_ab = (1u32 << 25) | (0xfu32 << 28);
        let omap_gen = [0b0011u32, 0, 0, 0];
        let omap_c = 1u16 << 0;
        let omap_d = 1u8 << 0;
        let words = make_sph_v4_with_omap(3, omap_ab, omap_gen, omap_c, omap_d, &[ampere_exit()]);
        let acc = MeshTestAccessor::new(words, None);
        let hdr = ShaderHeader::new(&acc, 0);
        let comps = hdr.collect_vtg_output_components();
        assert_eq!(
            comps,
            vec![
                MeshOutputComp::Layer,
                MeshOutputComp::Position(0),
                MeshOutputComp::Position(1),
                MeshOutputComp::Position(2),
                MeshOutputComp::Position(3),
                MeshOutputComp::UserDefined {
                    location: 0,
                    component: 0,
                },
                MeshOutputComp::UserDefined {
                    location: 0,
                    component: 1,
                },
                MeshOutputComp::ClipDistance(0),
                MeshOutputComp::ViewportMask,
            ]
        );
    }

    #[test]
    fn task_mesh_and_passthrough_vs_generate_valid_spirv() {
        // Task shader: writes mesh_wg_count=1 via ISBEWR mode 0xb8 at offset 4, then EXIT.
        // MOV R0, 1 (0x802 imm) not needed: use S2R R0, VariableRate (0x84) then ISBEWR [RZ+4], R0, mode 0xb8.
        let task_words = make_sph_v4_with_omap(
            0,
            0,
            [0; 4],
            0,
            0,
            &[
                ampere_s2r(0, 0x84, 7, 0, 7, false),
                ampere_isbewr(255, 0, 4, 0xb8),
                ampere_exit(),
            ],
        );
        let task_cfg = AmpereMeshStageKind::Task {
            thread_count: 32,
            payload_bytes: 256,
            local_buffer_bytes: 256,
        };
        let task_layout = compute_stage_memory_layout(&task_cfg, false);
        let task_acc = MeshTestAccessor::new(task_words, Some(task_layout.offsets));
        let opts = TranslationOptions {
            target_language: TargetLanguage::Spirv,
            target_api: TargetApi::Vulkan,
            flags: TranslationFlags::AMPERE,
        };
        let mut task_ctx = translator::create_context(0, Box::new(task_acc), opts);
        let task_prog = task_ctx.translate_ampere_mesh(&task_cfg, &task_layout, None);
        let task_spv = task_prog.binary_code.as_ref().expect("task spirv");
        assert!(task_spv.len() >= 20 && task_spv[0..4] == [0x03, 0x02, 0x23, 0x07]);
        assert_eq!(task_prog.info.stage, crate::enums::ShaderStage::Vertex);

        // Mesh shader: Position.xyzw + UserDefined(0).xy, prim ViewportMask.
        let mesh_words = make_sph_v4_with_omap(
            3,
            0xfu32 << 28,
            [0b0011, 0, 0, 0],
            0,
            0,
            &[
                // ISBEWR.MAP.U8 [RZ+3], R0 (prim_count)
                ampere_isbewr(255, 0, 3, 0x80),
                ampere_exit(),
            ],
        );
        let v_comps = vec![
            MeshOutputComp::Position(0),
            MeshOutputComp::Position(1),
            MeshOutputComp::Position(2),
            MeshOutputComp::Position(3),
            MeshOutputComp::UserDefined {
                location: 0,
                component: 0,
            },
            MeshOutputComp::UserDefined {
                location: 0,
                component: 1,
            },
        ];
        let p_comps = vec![MeshOutputComp::ViewportMask];
        let record = MeshRecordLayout::build(&v_comps, &p_comps, true, true);
        assert_eq!(record.record_words, 6);
        assert_eq!(record.pos_x_record_offset, Some(0));
        assert_eq!(record.prim_viewport_mask_skew, Some(0));

        let mesh_cfg = AmpereMeshStageKind::Mesh {
            has_task_shader: true,
            thread_count: 32,
            max_vertices: 64,
            max_primitives: 126,
            indices_per_prim: 3,
            payload_bytes: 256,
            mesh_smem_bytes: 0,
            vertex_comps: v_comps,
            prim_comps: p_comps,
        };
        let mesh_layout = compute_stage_memory_layout(&mesh_cfg, false);
        assert!(mesh_layout.total_smem_bytes < 16384);
        let mesh_acc = MeshTestAccessor::new(mesh_words, Some(mesh_layout.offsets));
        let mut mesh_ctx = translator::create_context(0, Box::new(mesh_acc), opts);
        let mesh_prog = mesh_ctx.translate_ampere_mesh(&mesh_cfg, &mesh_layout, Some(&record));
        let mesh_spv = mesh_prog.binary_code.as_ref().expect("mesh spirv");
        assert!(mesh_spv.len() >= 20 && mesh_spv[0..4] == [0x03, 0x02, 0x23, 0x07]);
        assert_eq!(
            mesh_prog.info.stage,
            crate::enums::ShaderStage::TessellationEvaluation
        );
        // A primitive `ViewportMask` alone doesn't rule out indexed emission.
        assert!(record.supports_indexed_emission());
        assert_eq!(mesh_prog.info.geometry_max_output_vertices, 64);
        assert!(!mesh_layout.fixed_output_slices);
        assert_eq!(count_atomic_adds(mesh_spv), 4);
        assert_eq!(count_atomic_adds(task_spv), 2);

        let vs_prog = mesh_ctx.generate_mesh_passthrough_vs(&record);
        let vs_spv = vs_prog.binary_code.as_ref().expect("vs spirv");
        assert!(vs_spv.len() >= 20 && vs_spv[0..4] == [0x03, 0x02, 0x23, 0x07]);
        assert_eq!(vs_prog.info.stage, crate::enums::ShaderStage::Vertex);
    }

    #[test]
    fn defer_ampere_writes_handles_150_guarded_s2r_without_shadow_cap() {
        // 150 guarded S2R instructions (each allocates 2 shadow regs = 300 shadows)
        // followed by a wait on barrier 0 and EXIT.
        let mut insts = Vec::with_capacity(152);
        for i in 0..150u64 {
            insts.push(ampere_s2r(i % 64, 0x84, 0, 0, 0, false));
        }
        // Final wait on barrier 0 + EXIT.
        let (exit_lo, exit_hi) = ampere_exit();
        insts.push((exit_lo, exit_hi | (1u64 << (116 - 64))));

        let words = make_sph_v4_with_omap(0, 0, [0; 4], 0, 0, &insts);
        let acc = MeshTestAccessor::new(words, None);
        let opts = TranslationOptions {
            target_language: TargetLanguage::Spirv,
            target_api: TargetApi::Vulkan,
            flags: TranslationFlags::AMPERE,
        };
        let mut ctx = translator::create_context(0, Box::new(acc), opts);
        let prog = ctx.translate(false);
        let spv = prog.binary_code.as_ref().expect("spirv");
        assert!(spv.len() >= 20 && spv[0..4] == [0x03, 0x02, 0x23, 0x07]);
    }

    #[test]
    fn ampere_mesh_emits_no_contraction_even_with_reduced_precision() {
        // Load two runtime inputs via S2R (TID.X) -> I2F, compute FADD + FFMA, and
        // write the result to ISBEWR so the optimizer cannot fold or eliminate them.
        // Ampere register-form ALU: bits 0..12 = 0x200 | op9, guard = 7 (PT),
        // Rd = bits 16..24, Ra = bits 24..32, Rb = bits 32..40, Rc = bits 64..72,
        // wr_bar = 7 (bits 110..113 = no scoreboard barrier, immediate commit).
        let no_wr_bar: u64 = 7u64 << (110 - 64);
        let fadd_r2_r0_r1: (u64, u64) = (0x221 | (7 << 12) | (2 << 16) | (1 << 32), no_wr_bar);
        let ffma_r3_r2_r1_r0: (u64, u64) = (
            0x223 | (7 << 12) | (3 << 16) | (2 << 24) | (1 << 32),
            no_wr_bar, // Rc = R0
        );
        let mesh_words = make_sph_v4_with_omap(
            3,
            0xfu32 << 28,
            [0; 4],
            0,
            0,
            &[
                ampere_s2r(0, 0x21, 7, 0, 7, false), // R0 = TID.X (immediate)
                ampere_s2r(1, 0x25, 7, 0, 7, false), // R1 = CTAID.X (immediate)
                fadd_r2_r0_r1,
                ffma_r3_r2_r1_r0,
                // ISBEWR.B32 [RZ + 0], R3 (write Position.x to stage[2], mode 0xb8)
                ampere_isbewr(255, 3, 0, 0xb8),
                // ISBEWR.MAP.U8 [RZ + 3], R0 (prim_count)
                ampere_isbewr(255, 0, 3, 0x80),
                ampere_exit(),
            ],
        );

        let v_comps = vec![
            MeshOutputComp::Position(0),
            MeshOutputComp::Position(1),
            MeshOutputComp::Position(2),
            MeshOutputComp::Position(3),
        ];
        let record = MeshRecordLayout::build(&v_comps, &[], true, true);
        let mesh_cfg = AmpereMeshStageKind::Mesh {
            has_task_shader: false,
            thread_count: 32,
            max_vertices: 64,
            max_primitives: 64,
            indices_per_prim: 3,
            payload_bytes: 0,
            mesh_smem_bytes: 0,
            vertex_comps: v_comps,
            prim_comps: vec![],
        };
        let mesh_layout = compute_stage_memory_layout(&mesh_cfg, false);
        let mut mesh_acc = MeshTestAccessor::new(mesh_words, Some(mesh_layout.offsets));
        mesh_acc.reduced_precision = true;

        let opts = TranslationOptions {
            target_language: TargetLanguage::Spirv,
            target_api: TargetApi::Vulkan,
            flags: TranslationFlags::AMPERE,
        };
        let mut mesh_ctx = translator::create_context(0, Box::new(mesh_acc), opts);
        let mesh_prog = mesh_ctx.translate_ampere_mesh(&mesh_cfg, &mesh_layout, Some(&record));
        let mesh_spv = mesh_prog.binary_code.as_ref().expect("mesh spirv");

        // Both the FADD and the FFMA must carry `NoContraction` despite
        // `query_host_reduced_precision() == true`, because compute-emulated
        // mesh shaders cannot decorate `BuiltIn::Position` as `Invariant`.
        assert!(
            count_no_contraction(mesh_spv) >= 2,
            "expected >= 2 NoContraction decorations in Ampere mesh SPIR-V, got {}",
            count_no_contraction(mesh_spv),
        );
        // Also with indexed emission, which is what this shader gets.
        assert!(record.supports_indexed_emission());
        assert_eq!(mesh_prog.info.geometry_max_output_vertices, 64);
        assert_eq!(count_atomic_adds(mesh_spv), 1);
    }

    /// Runs the passthrough vertex shader for the vertex with the given index, and
    /// returns its outputs.
    fn run_passthrough(
        record: &MeshRecordLayout,
        records: &[u32],
        index: u32,
        user_clip_mask: u32,
    ) -> HashMap<Vec<u32>, u32> {
        let mut ctx = EmitterContext::new();
        ctx.definitions.stage = ShaderStage::Vertex;
        ctx.definitions.last_in_vertex_pipeline = true;
        ctx.set_gpu_accessor(Arc::new(MeshTestAccessor::new(Vec::new(), None)));
        emit_mesh_passthrough_vs_ir(&mut ctx, record, 0, false, 1.0);
        let mut machine = IrMachine {
            user_clip_mask,
            constants: [[0; 4]; 2],
            storage: HashMap::from([(0, records.to_vec())]),
            shared: Vec::new(),
            private: 0,
            workgroup: 0,
            input: index,
            outputs: HashMap::new(),
        };
        machine.run(&ctx.get_operations());
        machine.outputs
    }

    #[test]
    fn viewport_masks_select_the_viewport_of_each_primitive() {
        let prims: [TestPrim; 4] = [
            (&[0, 1, 2], &[1 << 2, 77]),
            (&[2, 1, 3], &[1, 77]),
            (&[1, 2, 3], &[0b1_1000, 77]),
            (&[0, 1, 2], &[1 << 15, 77]),
        ];
        let viewport_index = [IoVariable::ViewportIndex as u32];
        let position_x = [IoVariable::Position as u32, 0];
        let p_comps = [MeshOutputComp::ViewportMask, PRIM_USER_COMP];
        for p_comps in [&p_comps[..1], &p_comps] {
            let record = MeshRecordLayout::build(&POSITION_COMPS, p_comps, true, true);
            assert_eq!(record.supports_indexed_emission(), p_comps.len() == 1);
            let prims = prims.map(|(corners, values)| (corners, &values[..p_comps.len()]));
            let capacity = capacity(SLICE_INDICES as u32, SLICE_INDICES as u32);
            let out = run_mesh_epilogue(false, p_comps, &[(0, &prims)], capacity);

            for (p, viewport) in [2, 0, 3, 15].into_iter().enumerate() {
                for (k, &v) in prims[p].0.iter().enumerate() {
                    let index = out.indices[p * 3 + k];
                    let outputs = run_passthrough(&record, &out.records, index, 0);
                    assert_eq!(outputs[&viewport_index[..]], viewport);
                    assert_eq!(outputs[&position_x[..]], vertex_value(u32::from(v), 0));
                }
            }
        }

        // The viewport can't be selected without host support, and not twice.
        let p_comps = [MeshOutputComp::ViewportMask, MeshOutputComp::ViewportIndex];
        for (p_comps, supports_viewport) in [(&p_comps[..1], false), (&p_comps, true)] {
            let record = MeshRecordLayout::build(&POSITION_COMPS, p_comps, true, supports_viewport);
            assert_eq!(record.prim_viewport_mask_skew, Some(0));
            assert!(!record.indices_have_viewport);
        }
    }

    #[test]
    fn passthrough_writes_all_clip_distances_or_none() {
        for (comps, written, enabled) in [(4, 0, 0xff), (5, 8, 0xff), (5, 8, 0xfe)] {
            let mut v_comps = POSITION_COMPS.to_vec();
            v_comps.push(MeshOutputComp::ClipDistance(0));
            let record = MeshRecordLayout::build(&v_comps[..comps], &[], true, true);
            let outputs = run_passthrough(&record, &[10, 11, 12, 13, 14], 0, enabled);

            let clip_distances: Vec<u32> = (0..8)
                .filter_map(|i| outputs.get(&[IoVariable::ClipDistance as u32, i][..]))
                .copied()
                .collect();
            let first = if enabled & 1 != 0 { 14 } else { 0 };
            assert_eq!(clip_distances, [first, 0, 0, 0, 0, 0, 0, 0][..written]);
        }
    }
}
