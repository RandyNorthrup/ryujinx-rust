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
//! - `SB 0`: flat emitted vertex records (`u32[]`), `record_words` per corner vertex.
//! - `SB 1`: words `0..4` = `VkDrawIndirectCommand { vertexCount, 1, 0, 0 }`;
//!   words `4..` = `task_work_table` (`[task_wg, local_mesh_wg]` pairs).
//! - `SB 2`: words `0..4` = `VkDispatchIndirectCommand { x, 1, 1, 0 }`;
//!   words `4..` = `task_payload_buf` (`[task_wg * payload_stride_words + i]`).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_lines
)]

use crate::ir::{Instruction, IoVariable, Operand, StorageKind};
use crate::translation::emitter_context::{EmitterContext, const_f, const_val, label, local};
use crate::translation::shader_header::MeshOutputComp;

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

/// Source of one 32-bit word in an emitted corner-vertex record in `SB 0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MeshRecordSource {
    /// Per-vertex skew component index in `stage[2]` (`0..vertex_comps.len()`).
    VertexSkew(u32),
    /// Per-primitive skew component index in `stage[2]` (`0..prim_comps.len()`).
    PrimSkew(u32),
}

/// One scalar field packed into the flat `SB 0` vertex output record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MeshRecordField {
    /// Word offset inside the per-corner vertex record (`0..record_words`).
    pub record_offset: u32,
    /// Destination vertex output component forwarded by the passthrough VS.
    pub comp: MeshOutputComp,
    /// Where the mesh epilogue reads this 32-bit word from ISBE shared memory.
    pub source: MeshRecordSource,
}

/// Flat `SB 0` output layout shared between a Mesh compute shader epilogue and
/// its paired passthrough vertex shader.
#[derive(Debug, Clone)]
pub struct MeshRecordLayout {
    /// Ordered list of fields packed into each output corner vertex.
    pub fields: Vec<MeshRecordField>,
    /// Total `u32` words per emitted corner vertex (`>= 1`).
    pub record_words: u32,
    /// Record word offset of `Position.x`, if present (used to emit NaN on culled prims).
    pub pos_x_record_offset: Option<u32>,
    /// Per-primitive skew index of `ViewportMask`, if present (value `0` culls primitive).
    pub prim_viewport_mask_skew: Option<u32>,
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

        Self {
            fields,
            record_words,
            pos_x_record_offset,
            prim_viewport_mask_skew,
            clip_distances_written,
            uses_rt_layer,
            writes_point_size,
            position_mask,
        }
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
    let overflow = ctx.i_compare_less_unsigned(safe_cnt, req_cnt);
    let lbl_no_ovf = label();
    ctx.branch_if_false(lbl_no_ovf, overflow);
    let _ = sb_atomic_min_u32(ctx, sb2, const_val(0), max_wgs);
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

    // Ensure task workgroup fits in payload buffer slot range.
    let task_cap = ctx.load_binding_2(StorageKind::ConstantBuffer, cb1, const_val(0), const_val(1));
    let slot_ok = ctx.i_compare_less_unsigned(wg_x, task_cap);
    ctx.branch_if_false(lbl_done, slot_ok);

    // Cooperatively copy Task payload (stage[2] words 0..payload_words) to SB2.
    let payload_stride =
        ctx.load_binding_2(StorageKind::ConstantBuffer, cb1, const_val(0), const_val(3));
    let pay_off = ctx.i_multiply(wg_x, payload_stride);
    let pay_base = ctx.i_add(const_val(4), pay_off);
    let pay_words = ctx.i_minimum_u32(const_val(layout.payload_words as i32), payload_stride);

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
    ctx.store_binding(StorageKind::LocalMemory, loop_var_id, tid);
    let lbl_wt_loop = label();
    ctx.mark_label(lbl_wt_loop);
    let j = ctx.load_binding(StorageKind::LocalMemory, loop_var_id);
    let cont_wt = ctx.i_compare_less_unsigned(j, safe_cnt);
    ctx.branch_if_false(lbl_done, cont_wt);

    let entry = ctx.i_add(base_wg, j);
    let entry_x2 = ctx.shift_left(entry, const_val(1));
    let wt0 = ctx.i_add(const_val(4), entry_x2);
    let wt1 = ctx.i_add(wt0, const_val(1));
    ctx.store_binding_2(StorageKind::StorageBuffer, sb1, const_val(0), wt0, wg_x);
    ctx.store_binding_2(StorageKind::StorageBuffer, sb1, const_val(0), wt1, j);

    let next_j = ctx.i_add(j, const_val(thread_count as i32));
    ctx.store_binding(StorageKind::LocalMemory, loop_var_id, next_j);
    ctx.branch(lbl_wt_loop);

    ctx.mark_label(lbl_done);
}

/// Emits the Mesh shader compute prologue:
/// - If preceded by a Task shader: copies parent Task payload into `stage[1]`
///   and writes `local_mesh_wg_id` into `stage[1] + 0` (and `stage[0] + 0`).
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
        let entry_x2 = ctx.shift_left(wg_x, const_val(1));
        let wt0 = ctx.i_add(const_val(4), entry_x2);
        let wt1 = ctx.i_add(wt0, const_val(1));
        let task_slot = ctx.load_binding_2(StorageKind::StorageBuffer, sb1, const_val(0), wt0);
        let local_mesh_id = ctx.load_binding_2(StorageKind::StorageBuffer, sb1, const_val(0), wt1);

        let payload_stride =
            ctx.load_binding_2(StorageKind::ConstantBuffer, cb1, const_val(0), const_val(3));
        let pay_off = ctx.i_multiply(task_slot, payload_stride);
        let pay_base = ctx.i_add(const_val(4), pay_off);
        let pay_words = ctx.i_minimum_u32(const_val(layout.payload_words as i32), payload_stride);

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
            const_val(s3_w),
            const_val(0),
        );
        ctx.mark_label(lbl_t0_done);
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
    }

    ctx.group_memory_barrier();
    ctx.barrier();
}

/// Emits the Mesh shader compute epilogue into `SB 0` and `SB 1`.
///
/// Reads `prim_count` from `stage[3]` byte 3, atomically appends emitted vertex
/// corners into `SB 1[0]` (`VkDrawIndirectCommand.vertexCount`), and
/// cooperatively unpacks `SoA` vertex and per-primitive attributes from
/// `stage[2]` into flat vertex records in `SB 0`.
///
/// # Panics
///
/// Panics if `ctx.resource_manager().reservations` has not been populated.
#[allow(clippy::too_many_arguments, clippy::similar_names)]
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

    let s0_w = layout.offsets[0] >> 2;
    let s2_w = layout.offsets[2] >> 2;
    let s3_w = layout.offsets[3] >> 2;
    let s3_b = layout.offsets[3];
    let ipp = indices_per_prim.max(1) as i32;
    let max_v_idx = max_vertices.saturating_sub(1) as i32;

    let tid = ctx.load_io_indexed(
        StorageKind::Input,
        &[const_val(IoVariable::ThreadId as i32), const_val(0)],
    );

    // Thread 0 extracts prim_count and reserves vertex slots in SB1[0].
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

    let hdr_word = ctx.load_2(
        StorageKind::SharedMemory,
        const_val(smem_id),
        const_val(s3_w),
    );
    let shifted = ctx.shift_right_u32(hdr_word, const_val(24));
    let raw_prims = ctx.bitwise_and(shifted, const_val(0xff));
    let prim_count = ctx.i_minimum_u32(raw_prims, const_val(max_primitives as i32));
    let has_prims = ctx.i_compare_not_equal(prim_count, const_val(0));
    ctx.branch_if_false(lbl_after_alloc, has_prims);

    let max_out_verts =
        ctx.load_binding_2(StorageKind::ConstantBuffer, cb1, const_val(0), const_val(2));
    let emit_verts = ctx.i_multiply(prim_count, const_val(ipp));
    let req_verts = ctx.i_minimum_u32(emit_verts, max_out_verts);
    let base_vert = ctx.atomic_add(
        StorageKind::StorageBuffer,
        sb1,
        const_val(0),
        const_val(0),
        req_verts,
    );

    let in_bounds = ctx.i_compare_less_unsigned(base_vert, max_out_verts);
    let rem_verts = ctx.i_subtract(max_out_verts, base_vert);
    let fit_verts = ctx.i_minimum_u32(req_verts, rem_verts);
    let safe_verts = ctx.conditional_select(in_bounds, fit_verts, const_val(0));

    // Clamp VkDrawIndirectCommand.vertexCount on overflow.
    let overflow = ctx.i_compare_less_unsigned(safe_verts, req_verts);
    let lbl_no_ovf = label();
    ctx.branch_if_false(lbl_no_ovf, overflow);
    let _ = sb_atomic_min_u32(ctx, sb1, const_val(0), max_out_verts);
    ctx.mark_label(lbl_no_ovf);

    // Safe primitive count: if no overflow, use prim_count directly; else floor(safe_verts / ipp).
    let safe_prims = if ipp == 1 {
        safe_verts
    } else if ipp == 2 {
        ctx.shift_right_u32(safe_verts, const_val(1))
    } else {
        // Exact integer division by 3 for small unsigned values (safe_verts < 2^28):
        // multiply_high_u32(x, 0x5555_5556) == floor(x / 3) for all x < 2^31.
        let div3 = ctx.multiply_high_u32(safe_verts, const_val(0x5555_5556u32 as i32));
        ctx.conditional_select(overflow, div3, prim_count)
    };

    ctx.store_3(
        StorageKind::SharedMemory,
        const_val(smem_id),
        const_val(s0_w + 1),
        base_vert,
    );
    ctx.store_3(
        StorageKind::SharedMemory,
        const_val(smem_id),
        const_val(s0_w + 2),
        safe_prims,
    );

    ctx.mark_label(lbl_after_alloc);
    ctx.group_memory_barrier();
    ctx.barrier();

    let base_vert = ctx.load_2(
        StorageKind::SharedMemory,
        const_val(smem_id),
        const_val(s0_w + 1),
    );
    let safe_prims = ctx.load_2(
        StorageKind::SharedMemory,
        const_val(smem_id),
        const_val(s0_w + 2),
    );
    let has_safe = ctx.i_compare_not_equal(safe_prims, const_val(0));
    let lbl_done = label();
    ctx.branch_if_false(lbl_done, has_safe);

    // Cooperative loop: each thread emits primitives p = tid, tid + thread_count, ...
    ctx.store_binding(StorageKind::LocalMemory, loop_var_id, tid);
    let lbl_prim_loop = label();
    ctx.mark_label(lbl_prim_loop);
    let p = ctx.load_binding(StorageKind::LocalMemory, loop_var_id);
    let cont = ctx.i_compare_less_unsigned(p, safe_prims);
    ctx.branch_if_false(lbl_done, cont);

    let p_grp = ctx.shift_right_u32(p, const_val(5));
    let p_lane = ctx.bitwise_and(p, const_val(31));
    let p_grp_words = (layout.p_comp_count * 32) as i32;
    let p_grp_off = ctx.i_multiply(p_grp, const_val(p_grp_words));
    let p_in_grp = ctx.i_add(p_grp_off, p_lane);
    let p_base_w = ctx.i_add(const_val(s2_w + layout.v_total_words as i32), p_in_grp);

    // Optional per-primitive ViewportMask == 0 culling check.
    let culled = record.prim_viewport_mask_skew.map(|vpm_skew| {
        let vpm_w = ctx.i_add(p_base_w, const_val((vpm_skew * 32) as i32));
        let vpm = ctx.load_2(StorageKind::SharedMemory, const_val(smem_id), vpm_w);
        ctx.i_compare_equal(vpm, const_val(0))
    });

    let v_grp_words = (layout.v_comp_count * 32) as i32;
    let p_corner_base = ctx.i_multiply(p, const_val(ipp));
    let out_vert_base = ctx.i_add(base_vert, p_corner_base);
    let map_prim_byte = ctx.i_add(const_val(s3_b + 4), p_corner_base);

    for k in 0..ipp {
        let byte_pos = if k == 0 {
            map_prim_byte
        } else {
            ctx.i_add(map_prim_byte, const_val(k))
        };
        let map_w = ctx.shift_right_u32(byte_pos, const_val(2));
        let byte_in_w = ctx.bitwise_and(byte_pos, const_val(3));
        let bit_shift = ctx.shift_left(byte_in_w, const_val(3));
        let packed = ctx.load_2(StorageKind::SharedMemory, const_val(smem_id), map_w);
        let shifted_idx = ctx.shift_right_u32(packed, bit_shift);
        let raw_v = ctx.bitwise_and(shifted_idx, const_val(0xff));
        let v = ctx.i_minimum_u32(raw_v, const_val(max_v_idx));

        let v_grp = ctx.shift_right_u32(v, const_val(5));
        let v_lane = ctx.bitwise_and(v, const_val(31));
        let v_grp_off = ctx.i_multiply(v_grp, const_val(v_grp_words));
        let v_in_grp = ctx.i_add(v_grp_off, v_lane);
        let v_base_w = ctx.i_add(const_val(s2_w), v_in_grp);

        let out_vert = if k == 0 {
            out_vert_base
        } else {
            ctx.i_add(out_vert_base, const_val(k))
        };
        let dst_base = ctx.i_multiply(out_vert, const_val(record.record_words as i32));

        for field in &record.fields {
            let src_w = match field.source {
                MeshRecordSource::VertexSkew(skew_idx) => {
                    if skew_idx == 0 {
                        v_base_w
                    } else {
                        ctx.i_add(v_base_w, const_val((skew_idx * 32) as i32))
                    }
                }
                MeshRecordSource::PrimSkew(skew_idx) => {
                    if skew_idx == 0 {
                        p_base_w
                    } else {
                        ctx.i_add(p_base_w, const_val((skew_idx * 32) as i32))
                    }
                }
            };
            let mut val = ctx.load_2(StorageKind::SharedMemory, const_val(smem_id), src_w);
            if record.pos_x_record_offset == Some(field.record_offset) {
                if let Some(is_culled) = culled {
                    // NaN Position.x causes hardware rasterizer to discard the triangle cleanly.
                    val = ctx.conditional_select(is_culled, const_val(0x7fc0_0000u32 as i32), val);
                }
            }
            let dst_w = if field.record_offset == 0 {
                dst_base
            } else {
                ctx.i_add(dst_base, const_val(field.record_offset as i32))
            };
            ctx.store_binding_2(StorageKind::StorageBuffer, sb0, const_val(0), dst_w, val);
        }
    }

    let next_p = ctx.i_add(p, const_val(thread_count as i32));
    ctx.store_binding(StorageKind::LocalMemory, loop_var_id, next_p);
    ctx.branch(lbl_prim_loop);

    ctx.mark_label(lbl_done);
}

/// Emits the IR body for the Mesh passthrough Vertex Shader that unpacks each
/// `gl_VertexIndex` record from `SB 0` into standard Vulkan vertex outputs.
pub fn emit_mesh_passthrough_vs_ir(
    ctx: &mut EmitterContext,
    record: &MeshRecordLayout,
    sb0_binding: i32,
    use_opengl_vertex_id: bool,
    point_size: f32,
) {
    let vertex_index = if use_opengl_vertex_id {
        ctx.load_io(StorageKind::Input, IoVariable::VertexId as i32, None)
    } else {
        ctx.load_io(StorageKind::Input, IoVariable::VertexIndex as i32, None)
    };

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
    use super::*;
    use crate::descriptors::SetBindingPair;
    use crate::gpu_accessor::GpuAccessor;
    use crate::translation::shader_header::ShaderHeader;
    use crate::translation::target::{TargetApi, TargetLanguage, TranslationFlags};
    use crate::translation::translation_options::TranslationOptions;
    use crate::translation::translator;

    struct MeshTestAccessor {
        words: Vec<u64>,
        stage_mem: Option<[i32; 4]>,
    }

    impl GpuAccessor for MeshTestAccessor {
        fn get_code(&self, address: u64, _minimum_size: i32) -> &[u64] {
            let idx = (address / 8) as usize;
            self.words.get(idx..).unwrap_or(&[])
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

    #[test]
    fn sph_collect_vtg_output_components_order() {
        // Position.xyzw (bits 28..31) + Layer (bit 25) + UserDefined loc0.xy + ClipDistance[0] + ViewportMask
        let omap_ab = (1u32 << 25) | (0xfu32 << 28);
        let omap_gen = [0b0011u32, 0, 0, 0];
        let omap_c = 1u16 << 0;
        let omap_d = 1u8 << 0;
        let words = make_sph_v4_with_omap(3, omap_ab, omap_gen, omap_c, omap_d, &[ampere_exit()]);
        let acc = MeshTestAccessor {
            words,
            stage_mem: None,
        };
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
        let task_acc = MeshTestAccessor {
            words: task_words,
            stage_mem: Some(task_layout.offsets),
        };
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
        let mesh_acc = MeshTestAccessor {
            words: mesh_words,
            stage_mem: Some(mesh_layout.offsets),
        };
        let mut mesh_ctx = translator::create_context(0, Box::new(mesh_acc), opts);
        let mesh_prog = mesh_ctx.translate_ampere_mesh(&mesh_cfg, &mesh_layout, Some(&record));
        let mesh_spv = mesh_prog.binary_code.as_ref().expect("mesh spirv");
        assert!(mesh_spv.len() >= 20 && mesh_spv[0..4] == [0x03, 0x02, 0x23, 0x07]);
        assert_eq!(
            mesh_prog.info.stage,
            crate::enums::ShaderStage::TessellationEvaluation
        );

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
        let acc = MeshTestAccessor {
            words,
            stage_mem: None,
        };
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
}
