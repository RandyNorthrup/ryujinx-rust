// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Shader translation entry-point and instruction emission.
//!
//! Provides the top-level `create_context` API and the internal
//! `emit_shader` pipeline that decodes instructions, runs FSI pattern
//! matching, and emits IR operations.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::missing_const_for_fn
)]

use std::sync::Arc;

use crate::decoders::ampere_op::AmpereOp;
use crate::decoders::block::Block;
use crate::decoders::decoded_program::DecodedProgram;
use crate::decoders::inst_decoders::InstConditional;
use crate::decoders::inst_name::InstName;
use crate::decoders::inst_props::InstProps;
use crate::decoders::{decoder, decoder_ampere};
use crate::gpu_accessor::GpuAccessor;
use crate::instructions::{ampere, inst_emit};
use crate::ir::{Instruction, IrNode, Operand, OperandType, Operation, RegisterType, StorageKind};
use crate::translation::attribute_consts;
use crate::translation::attribute_usage::AttributeUsage;
use crate::translation::emitter_context::{
    EmitterContext, const_f, const_val, label, local, register,
};
use crate::translation::function_match;
use crate::translation::register_consts;
use crate::translation::resource_manager::ResourceManager;
use crate::translation::shader_definitions::ShaderDefinitions;
use crate::translation::shader_header::ShaderHeader;
use crate::translation::target::TranslationFlags;
use crate::translation::transform_feedback_output::TransformFeedbackOutput;
use crate::translation::translation_options::TranslationOptions;

use super::translator_context::TranslatorContext;

/// Number of threads in a warp.
const THREADS_PER_WARP: i32 = 32;
/// Byte size of the Maxwell shader binary header (SPH v3).
const HEADER_SIZE: u64 = 0x50;
/// Byte size of the Ampere shader binary header (SPH v4, Switch 2 / T239).
const AMPERE_HEADER_SIZE: u64 = 0x80;

/// Intermediate function representation before CFG construction.
pub struct FunctionCode {
    /// Flat list of IR nodes (plain operations and texture operations; the C#
    /// equivalent is an `Operation[]` where `TextureOperation` subclasses
    /// `Operation`).
    pub code: Vec<IrNode>,
}

impl FunctionCode {
    /// Wraps an operation list.
    #[must_use]
    pub const fn new(code: Vec<IrNode>) -> Self {
        Self { code }
    }
}

// ---------------------------------------------------------------------------
// Public entry point
// ---------------------------------------------------------------------------

/// Decodes a shader binary and returns a translation context.
#[must_use]
pub fn create_context(
    address: u64,
    gpu_accessor: Box<dyn GpuAccessor>,
    options: TranslationOptions,
) -> TranslatorContext {
    decode_shader(address, gpu_accessor, options)
}

// ---------------------------------------------------------------------------
// Decode
// ---------------------------------------------------------------------------

fn decode_shader(
    address: u64,
    gpu_accessor: Box<dyn GpuAccessor>,
    mut options: TranslationOptions,
) -> TranslatorContext {
    let local_memory_size;
    let mut definitions;
    let header_size: u64;

    let program = if options.flags.contains(TranslationFlags::COMPUTE) {
        header_size = 0;
        definitions = create_compute_definitions(gpu_accessor.as_ref());
        local_memory_size = gpu_accessor.query_compute_local_memory_size();
        if options.flags.contains(TranslationFlags::AMPERE) {
            decoder_ampere::decode_ampere(&mut definitions, gpu_accessor.as_ref(), address)
        } else {
            decoder::decode(&mut definitions, gpu_accessor.as_ref(), address)
        }
    } else {
        let header = ShaderHeader::new(gpu_accessor.as_ref(), address);
        let is_ampere = options.flags.contains(TranslationFlags::AMPERE) || header.version >= 4;
        if is_ampere {
            options.flags = options.flags | TranslationFlags::AMPERE;
            header_size = AMPERE_HEADER_SIZE;
        } else {
            header_size = HEADER_SIZE;
        }
        definitions = create_graphics_definitions(gpu_accessor.as_ref(), &header);
        local_memory_size = get_local_memory_size(&header);
        if is_ampere {
            decoder_ampere::decode_ampere(
                &mut definitions,
                gpu_accessor.as_ref(),
                address + header_size,
            )
        } else {
            decoder::decode(
                &mut definitions,
                gpu_accessor.as_ref(),
                address + header_size,
            )
        }
    };

    let mut max_end_address: u64 = 0;
    // `functions()` includes the main function.
    for function in program.functions() {
        if let Some(ref blocks) = function.blocks {
            for block in blocks {
                if max_end_address < block.end_address {
                    max_end_address = block.end_address;
                }
            }
        }
    }

    let size = max_end_address as i32 + header_size as i32;

    TranslatorContext::new(
        address,
        size,
        local_memory_size,
        definitions,
        gpu_accessor,
        options,
        program,
    )
}

fn create_compute_definitions(gpu_accessor: &dyn GpuAccessor) -> ShaderDefinitions {
    ShaderDefinitions::compute(
        crate::enums::ShaderStage::Compute,
        gpu_accessor.query_compute_local_size_x(),
        gpu_accessor.query_compute_local_size_y(),
        gpu_accessor.query_compute_local_size_z(),
    )
}

fn create_graphics_definitions(
    gpu_accessor: &dyn GpuAccessor,
    header: &ShaderHeader,
) -> ShaderDefinitions {
    let (tf_outputs, tf_vec_map) = get_transform_feedback_outputs(gpu_accessor);

    let mut defs = ShaderDefinitions::graphics(
        header.stage,
        gpu_accessor.query_graphics_state(),
        header.stage == crate::enums::ShaderStage::Geometry && header.gp_passthrough,
        header.threads_per_input_primitive as i32,
        header.output_topology,
        header.max_output_vertex_count as i32,
    );

    defs.imap_types = header.imap_types.to_vec();
    defs.omap_targets = header.omap_targets;
    defs.omap_sample_mask = header.omap_sample_mask;
    defs.omap_depth = header.omap_depth;
    defs.supports_scaled_vertex_formats = gpu_accessor.query_host_supports_scaled_vertex_formats();
    // Carry the transform-feedback capture map into codegen (drives the `xfb_*`
    // GLSL qualifiers / SPIR-V `Xfb` decorations on captured outputs).
    if let Some(outputs) = tf_outputs {
        defs.set_transform_feedback(tf_vec_map, outputs);
    }

    defs
}

/// Returns transform feedback outputs and the vector map.
///
/// The vector map is a bitmask where bit N means that 4-byte slot
/// `N*4..N*4+3` has at least one TFB output.
pub fn get_transform_feedback_outputs(
    gpu_accessor: &dyn GpuAccessor,
) -> (Option<Vec<TransformFeedbackOutput>>, u64) {
    let enabled = gpu_accessor.query_transform_feedback_enabled()
        && gpu_accessor.query_host_supports_transform_feedback();

    if !enabled {
        return (None, 0);
    }

    let mut outputs = vec![TransformFeedbackOutput::default(); 0xc0];
    let mut vec_map: u64 = 0;

    for tfb_index in 0..4 {
        let locations = gpu_accessor.query_transform_feedback_varying_locations(tfb_index);
        let stride = gpu_accessor.query_transform_feedback_stride(tfb_index);

        for (i, &word_offset) in locations.iter().enumerate() {
            let wo = word_offset as usize;
            if wo < 0xc0 {
                outputs[wo] = TransformFeedbackOutput::new(tfb_index, (i * 4) as i32, stride);
                vec_map |= 1u64 << (wo / 4);
            }
        }
    }

    (Some(outputs), vec_map)
}

fn get_local_memory_size(header: &ShaderHeader) -> i32 {
    (header.shader_local_memory_low_size
        + header.shader_local_memory_high_size
        + header.shader_local_memory_crs_size / THREADS_PER_WARP as u32) as i32
}

// ---------------------------------------------------------------------------
// Shader emission
// ---------------------------------------------------------------------------

/// Read-only parameters that `emit_shader` needs from the translation context.
///
/// This avoids borrowing `&TranslatorContext` while also mutably borrowing
/// its `program` field.
pub struct EmitShaderParams<'a> {
    /// Pipeline definitions (stage, topology, etc.).
    pub definitions: &'a ShaderDefinitions,
    /// Attribute usage collected during decode.
    pub attribute_usage: &'a AttributeUsage,
    /// GPU capability accessor (shared into each function's `EmitterContext`,
    /// mirroring the C# `EmitterContext(translatorContext, ...)` constructor).
    pub gpu_accessor: Arc<dyn GpuAccessor>,
    /// Shader stage.
    pub stage: crate::enums::ShaderStage,
    /// Translation options.
    pub options: &'a TranslationOptions,
    /// Bitmask of clip distances (bits 0..7) written by the vertex program(s).
    pub clip_distances_written: u8,
}

/// Emits IR for every function in the decoded program.
///
/// Takes ownership of the `ResourceManager` during emission so that
/// instruction emitters can allocate bindings through `EmitterContext`.
/// The resource manager is returned alongside the function codes.
///
/// # Panics
///
/// Panics if the `EmitterContext` does not hand the `ResourceManager` back
/// after emitting a function (an internal invariant that always holds).
pub fn emit_shader(
    params: &EmitShaderParams<'_>,
    mut resource_manager: ResourceManager,
    program: &mut DecodedProgram,
    vertex_as_compute: bool,
    initialize_outputs: bool,
) -> (Vec<FunctionCode>, i32, ResourceManager) {
    let mut init_ops: i32 = 0;

    function_match::run_pass(program);

    // Assign numeric ids to non-compiler-generated functions in address order.
    // `functions()` includes the main function (address 0), so it receives
    // id 0 and is emitted first -- as in the C# `EmitShader`.
    let mut addrs: Vec<u64> = program
        .functions()
        .filter(|f| !f.is_compiler_generated())
        .map(|f| f.address)
        .collect();
    addrs.sort_unstable();
    for addr in addrs {
        program.add_function_and_set_id(addr);
    }

    // Call-target table for `CAL` emission (address -> function type + id):
    // the program information the C# `EmitterContext` reads via its `Program`
    // reference.
    let call_targets: std::collections::HashMap<
        u64,
        (crate::decoders::decoded_program::FunctionType, i32),
    > = program
        .functions()
        .map(|f| (f.address, (f.function_type, f.id)))
        .collect();

    let func_count = program.functions_with_id_count();
    let mut functions = Vec::with_capacity(func_count);

    for index in 0..func_count {
        let mut context = EmitterContext::new();
        context.definitions = params.definitions.clone();
        context.options = *params.options;
        context.attribute_usage = params.attribute_usage.clone();
        context.vertex_as_compute = vertex_as_compute;
        context.is_non_main = index != 0;
        context.set_gpu_accessor(Arc::clone(&params.gpu_accessor));
        context.set_call_targets(call_targets.clone());
        context.set_resource_manager(resource_manager);

        // Mirrors C# `EmitterContext.EmitStart()`:
        // Vulkan requires the point size to be always written on the shader if
        // the primitive topology is points; OpenGL requires it if
        // PROGRAM_POINT_SIZE is set.
        if index == 0
            && !params
                .options
                .flags
                .contains(crate::translation::target::TranslationFlags::VERTEX_A)
            && params.definitions.stage == crate::enums::ShaderStage::Vertex
        {
            let point_size = context.definitions.point_size();
            context.store_io(
                StorageKind::Output,
                crate::ir::IoVariable::PointSize as i32,
                None,
                const_f(point_size),
            );
        }

        if initialize_outputs && index == 0 {
            emit_outputs_initialization(
                &mut context,
                params.attribute_usage,
                params.gpu_accessor.as_ref(),
                params.stage,
                params.clip_distances_written,
            );
            init_ops = context.operations_count() as i32;
        }

        let function = program.get_function_by_id(index);

        if let Some(ref blocks) = function.blocks {
            context.set_function_blocks(blocks.clone());
            for (block_index, block) in blocks.iter().enumerate() {
                context.curr_block = Some(block.clone());
                context.curr_block_index = block_index;
                context.enter_block(block.address);
                emit_ops(&mut context, block, *params.options);
            }
        }

        resource_manager = context
            .take_resource_manager()
            .expect("ResourceManager missing after emission");
        functions.push(FunctionCode::new(context.get_operations()));
    }

    (functions, init_ops, resource_manager)
}

/// Emits IR for an Ampere Task or Mesh shader lowered to compute.
///
/// Prepends the stage prologue before block 0, redirects all guest `EXIT`s in
/// `main` to a single convergent epilogue label, and appends the stage epilogue.
///
/// # Panics
///
/// Panics if the `ResourceManager` is missing after emission.
#[allow(clippy::too_many_arguments)]
pub fn emit_ampere_mesh_shader(
    params: &EmitShaderParams<'_>,
    mut resource_manager: ResourceManager,
    program: &mut DecodedProgram,
    cfg: &crate::translation::mesh_emulation::AmpereMeshStageKind,
    layout: &crate::translation::mesh_emulation::AmpereStageMemoryLayout,
    record: Option<&crate::translation::mesh_emulation::MeshRecordLayout>,
    loop_var_id: i32,
) -> (Vec<FunctionCode>, ResourceManager) {
    use crate::translation::mesh_emulation::{
        AmpereMeshStageKind, emit_mesh_epilogue, emit_mesh_prologue, emit_task_epilogue,
        emit_task_prologue,
    };

    function_match::run_pass(program);

    let mut addrs: Vec<u64> = program
        .functions()
        .filter(|f| !f.is_compiler_generated())
        .map(|f| f.address)
        .collect();
    addrs.sort_unstable();
    for addr in addrs {
        program.add_function_and_set_id(addr);
    }

    let call_targets: std::collections::HashMap<
        u64,
        (crate::decoders::decoded_program::FunctionType, i32),
    > = program
        .functions()
        .map(|f| (f.address, (f.function_type, f.id)))
        .collect();

    let func_count = program.functions_with_id_count();
    let mut functions = Vec::with_capacity(func_count);

    for index in 0..func_count {
        let mut context = EmitterContext::new();
        context.definitions = params.definitions.clone();
        context.options = *params.options;
        context.attribute_usage = params.attribute_usage.clone();
        context.vertex_as_compute = false;
        context.is_non_main = index != 0;
        context.set_gpu_accessor(Arc::clone(&params.gpu_accessor));
        context.set_call_targets(call_targets.clone());
        context.set_resource_manager(resource_manager);

        let epilogue_lbl = if index == 0 {
            match *cfg {
                AmpereMeshStageKind::Task { .. } => {
                    emit_task_prologue(&mut context, layout);
                }
                AmpereMeshStageKind::Mesh {
                    has_task_shader,
                    thread_count,
                    ..
                } => {
                    emit_mesh_prologue(
                        &mut context,
                        layout,
                        has_task_shader,
                        thread_count,
                        loop_var_id,
                    );
                }
            }
            let epi = label();
            context.ampere_mesh_epilogue = Some(epi);
            Some(epi)
        } else {
            None
        };

        let function = program.get_function_by_id(index);
        if let Some(ref blocks) = function.blocks {
            context.set_function_blocks(blocks.clone());
            for (block_index, block) in blocks.iter().enumerate() {
                context.curr_block = Some(block.clone());
                context.curr_block_index = block_index;
                context.enter_block(block.address);
                emit_ops(&mut context, block, *params.options);
            }
        }

        if let Some(epi) = epilogue_lbl {
            context.mark_label(epi);
            match *cfg {
                AmpereMeshStageKind::Task { thread_count, .. } => {
                    emit_task_epilogue(&mut context, layout, thread_count, loop_var_id);
                }
                AmpereMeshStageKind::Mesh {
                    thread_count,
                    max_vertices,
                    max_primitives,
                    indices_per_prim,
                    ..
                } => {
                    let rec = record.expect("MeshRecordLayout required for Mesh epilogue");
                    emit_mesh_epilogue(
                        &mut context,
                        layout,
                        rec,
                        thread_count,
                        max_vertices,
                        max_primitives,
                        indices_per_prim,
                        loop_var_id,
                    );
                }
            }
            context.return_void();
        }

        resource_manager = context
            .take_resource_manager()
            .expect("ResourceManager missing after emission");
        functions.push(FunctionCode::new(context.get_operations()));
    }

    (functions, resource_manager)
}

// ---------------------------------------------------------------------------
// Output initialization
// ---------------------------------------------------------------------------

fn emit_outputs_initialization(
    context: &mut EmitterContext,
    attribute_usage: &AttributeUsage,
    gpu_accessor: &dyn GpuAccessor,
    stage: crate::enums::ShaderStage,
    clip_distances_written: u8,
) {
    use crate::enums::ShaderStage;
    use crate::ir::IoVariable;

    if stage == ShaderStage::Compute {
        return;
    }

    if stage == ShaderStage::Fragment {
        let gs = gpu_accessor.query_graphics_state();
        if gs.dual_source_blend_enable {
            for i in 0..4 {
                // Mirrors the C# `context.Store(StorageKind.Output,
                // IoVariable.FragmentOutputColor, null, Const(1), Const(i), ConstF(0))`.
                context.store_io_indexed(
                    StorageKind::Output,
                    &[
                        const_val(IoVariable::FragmentOutputColor as i32),
                        const_val(1),
                        const_val(i),
                        const_f(0.0),
                    ],
                );
            }
        }
        return;
    }

    if stage == ShaderStage::Vertex {
        initialize_vertex_outputs(context, clip_distances_written);
    }

    // Initialize user-defined outputs that the next stage reads.
    let mut used = attribute_usage.next_input_attributes_components;
    while used != 0 {
        let index = used.trailing_zeros() as i32;
        let vec_index = index / 4;
        used &= !(1u128 << index);

        if (attribute_usage.passthrough_attributes & (1 << vec_index)) != 0 {
            continue;
        }

        initialize_output_component(context, vec_index, index & 3, false);
    }

    if !attribute_usage
        .next_used_input_attributes_per_patch
        .is_empty()
    {
        let mut sorted: Vec<i32> = attribute_usage
            .next_used_input_attributes_per_patch
            .iter()
            .copied()
            .collect();
        sorted.sort_unstable();
        for vec_index in sorted {
            initialize_output(context, vec_index, true);
        }
    }

    if attribute_usage.next_uses_fixed_func_attributes {
        let supports_layer = gpu_accessor.query_host_supports_layer_vertex_tessellation();
        let fixed_start = i32::from(!supports_layer);

        for i in fixed_start..fixed_start + 5 + attribute_consts::TEX_COORD_COUNT as i32 {
            let index = attribute_usage.get_free_user_attribute(true, i);
            if index < 0 {
                break;
            }
            initialize_output(context, index, false);
        }
    }
}

fn initialize_vertex_outputs(context: &mut EmitterContext, clip_distances_written: u8) {
    use crate::ir::IoVariable;

    for c in 0..4 {
        let val = if c == 3 { const_f(1.0) } else { const_f(0.0) };
        // Mirrors the C# `context.Store(StorageKind.Output, IoVariable.Position,
        // null, Const(c), val)`.
        context.store_io_indexed(
            StorageKind::Output,
            &[const_val(IoVariable::Position as i32), const_val(c), val],
        );
    }

    // Mirrors C# `Translator.InitializeVertexOutputs`: when any clip distance
    // is written, initialize all 8 `gl_ClipDistance[0..8]` slots to `0.0` so
    // unwritten elements do not leave undefined values for hardware clipping
    // (Vulkan enables clipping for all elements of the declared array).
    if clip_distances_written != 0 {
        for i in 0..8 {
            context.store_io_indexed(
                StorageKind::Output,
                &[
                    const_val(IoVariable::ClipDistance as i32),
                    const_val(i),
                    const_f(0.0),
                ],
            );
        }
    }
}

fn initialize_output(context: &mut EmitterContext, location: i32, per_patch: bool) {
    for c in 0..4 {
        initialize_output_component(context, location, c, per_patch);
    }
}

fn initialize_output_component(
    context: &mut EmitterContext,
    location: i32,
    c: i32,
    per_patch: bool,
) {
    use crate::ir::IoVariable;

    let storage_kind = if per_patch {
        StorageKind::OutputPerPatch
    } else {
        StorageKind::Output
    };

    let val = if c == 3 { const_f(1.0) } else { const_f(0.0) };

    // Mirrors the C# `context.Store(storageKind, IoVariable.UserDefined, null,
    // Const(location), Const(c), val)`.
    context.store_io_indexed(
        storage_kind,
        &[
            const_val(IoVariable::UserDefined as i32),
            const_val(location),
            const_val(c),
            val,
        ],
    );
}

// ---------------------------------------------------------------------------
// Instruction emission
// ---------------------------------------------------------------------------

/// Pending scoreboard-deferred Ampere register write.
struct DeferredAmpereWrite {
    wr_bar: u8,
    real_reg: Operand,
    shadow_val: Operand,
    /// Issue-time guard predicate `(shadow_guard_reg, pred_inv)` when the
    /// deferred instruction was predicated; `None` when unpredicated.
    guard: Option<(Operand, bool)>,
}

fn commit_deferred_ampere_write(context: &mut EmitterContext, dw: &DeferredAmpereWrite) {
    if let Some((guard_reg, pred_inv)) = dw.guard {
        let skip = label();
        if pred_inv {
            context.branch_if_true(skip, guard_reg);
        } else {
            context.branch_if_false(skip, guard_reg);
        }
        context.copy_to(dw.real_reg, dw.shadow_val);
        context.mark_label(skip);
    } else {
        context.copy_to(dw.real_reg, dw.shadow_val);
    }
}

fn flush_deferred_ampere_writes(
    context: &mut EmitterContext,
    pending: &mut Vec<DeferredAmpereWrite>,
    wait_mask: u8,
) {
    if pending.is_empty() || wait_mask == 0 {
        return;
    }
    let mut i = 0;
    while i < pending.len() {
        if (wait_mask & (1u8 << pending[i].wr_bar)) != 0 {
            let dw = pending.remove(i);
            commit_deferred_ampere_write(context, &dw);
        } else {
            i += 1;
        }
    }
}

const fn is_ampere_cf_or_barrier(opcode: u16) -> bool {
    matches!(
        opcode,
        ampere::ampere_opcodes::BRA
            | ampere::ampere_opcodes::BRX
            | ampere::ampere_opcodes::BRXU
            | ampere::ampere_opcodes::EXIT
            | ampere::ampere_opcodes::KILL
            | ampere::ampere_opcodes::RET
            | ampere::ampere_opcodes::CALL
            | 0x91a // DEPBAR
            | 0xb1d // BAR
            | 0x992 // MEMBAR
    )
}

fn emit_ops(context: &mut EmitterContext, block: &Block, _options: TranslationOptions) {
    let op_count = block.op_codes.len();
    let mut pending_ampere: Vec<DeferredAmpereWrite> = Vec::new();
    let mut next_shadow: i32 = 0;

    for op_index in 0..op_count {
        let op = &block.op_codes[op_index];

        if op.is_ampere {
            let a = AmpereOp::from_inst(op);
            let opcode = a.opcode();
            let pred_idx = a.pred() as u32;
            let pred_inv = a.pred_inv();
            let no_pred =
                op.props.contains(InstProps::NO_PRED) || opcode == ampere::ampere_opcodes::BRA;

            // Ampere scheduling control bits in the upper 64-bit word (`hi`):
            // - bits 110..113 (`hi[46..49]`): write barrier (`0..=5`, `7` = none)
            // - bits 116..122 (`hi[52..58]`): 6-bit barrier wait mask
            let wr_bar = ((a.hi >> 46) & 7) as u8;
            let wait_mask = ((a.hi >> 52) & 0x3f) as u8;

            // Wait masks execute before the instruction issues (even if predicated off).
            if wait_mask != 0 && !pending_ampere.is_empty() {
                flush_deferred_ampere_writes(context, &mut pending_ampere, wait_mask);
            }

            let is_cf_or_bar = is_ampere_cf_or_barrier(opcode);
            if is_cf_or_bar && !pending_ampere.is_empty() {
                flush_deferred_ampere_writes(context, &mut pending_ampere, 0x3f);
            }

            if !no_pred && pred_idx == register_consts::PREDICATE_TRUE_INDEX && pred_inv {
                continue;
            }

            let defer = wr_bar < 6 && !is_cf_or_bar;
            let has_guard = pred_idx != register_consts::PREDICATE_TRUE_INDEX && !no_pred;

            let mut pred_skip_lbl: Option<Operand> = None;
            let mut saved_guard: Option<(Operand, bool)> = None;
            let mut guard_init_pos: usize = 0;

            if has_guard {
                let reg_type = if ampere::has_uniform_guard(opcode) {
                    RegisterType::UniformPredicate
                } else {
                    RegisterType::Predicate
                };
                let pred = register(pred_idx as i32, reg_type);

                let guard_src = if defer {
                    let sg = register(next_shadow, RegisterType::Shadow);
                    next_shadow += 1;
                    context.copy_to(sg, pred);
                    saved_guard = Some((sg, pred_inv));
                    guard_init_pos = context.operations_count();
                    sg
                } else {
                    pred
                };

                // Never jump straight to `succ_addr` while deferred writes remain
                // pending (or this op itself creates one), or their commits at
                // block end would be skipped.
                let lbl = if op_index == op_count - 1
                    && block.has_next()
                    && !block.successors.is_empty()
                    && pending_ampere.is_empty()
                    && !defer
                {
                    let succ_addr = context.get_block_address(block.successors[0]);
                    context.get_label(succ_addr)
                } else {
                    let l = label();
                    pred_skip_lbl = Some(l);
                    l
                };

                if pred_inv {
                    context.branch_if_true(lbl, guard_src);
                } else {
                    context.branch_if_false(lbl, guard_src);
                }
            }

            let body_start = context.operations_count();
            context.curr_op = *op;
            ampere::dispatch(context, op);
            let body_end = context.operations_count();

            if defer && body_end > body_start {
                let mut per_inst_map: Vec<(Operand, Operand)> = Vec::new();
                for node in context.operations_slice_mut(body_start..body_end) {
                    if let Some(ir_op) = node.as_operation_mut() {
                        for dest in &mut ir_op.dests {
                            if dest.op_type == OperandType::Register
                                && dest.register().reg_type != RegisterType::Shadow
                            {
                                let real_reg = *dest;
                                let shadow_val = if let Some(&(_, existing)) =
                                    per_inst_map.iter().find(|&&(r, _)| r == real_reg)
                                {
                                    existing
                                } else {
                                    let s = register(next_shadow, RegisterType::Shadow);
                                    next_shadow += 1;
                                    per_inst_map.push((real_reg, s));
                                    s
                                };
                                *dest = shadow_val;
                            }
                        }
                    }
                }

                // Initialize guarded shadow value registers before the guard
                // branch so SSA phis never carry `OpUndef` into SPIR-V.
                if has_guard && !per_inst_map.is_empty() {
                    for (offset, &(_, shadow_val)) in per_inst_map.iter().enumerate() {
                        context.insert_operation(
                            guard_init_pos + offset,
                            Operation::with_dest(
                                Instruction::COPY,
                                Some(shadow_val),
                                vec![const_val(0)],
                            ),
                        );
                    }
                }

                for (real_reg, shadow_val) in per_inst_map {
                    pending_ampere.push(DeferredAmpereWrite {
                        wr_bar,
                        real_reg,
                        shadow_val,
                        guard: saved_guard,
                    });
                }
            }

            if let Some(skip_lbl) = pred_skip_lbl {
                context.mark_label(skip_lbl);
            }
            continue;
        }

        let op_cond = InstConditional::new(op.raw_op_code);
        let no_pred = op.props.contains(InstProps::NO_PRED);

        if !no_pred && op_cond.pred() == register_consts::PREDICATE_TRUE_INDEX && op_cond.pred_inv()
        {
            continue;
        }

        let mut pred_skip_lbl: Option<Operand> = None;
        let mut effective_no_pred = no_pred;

        if decoder::is_pop_branch(op.name) {
            effective_no_pred = block.sync_targets.len() <= 1;
        } else if op.name == InstName::Bra {
            effective_no_pred = true;
        }

        if op_cond.pred() != register_consts::PREDICATE_TRUE_INDEX && !effective_no_pred {
            let lbl = if op_index == op_count - 1 && block.has_next() {
                // C#: `context.GetLabel(block.Successors[0].Address)` -- the
                // label is keyed by the successor block's start address.
                let succ_addr = context.get_block_address(block.successors[0]);
                context.get_label(succ_addr)
            } else {
                let l = label();
                pred_skip_lbl = Some(l);
                l
            };

            let pred = register(op_cond.pred() as i32, RegisterType::Predicate);

            // Branch ops carry the label as destination and the condition as
            // the only source (C# `context.BranchIfTrue(label, pred)`).
            if op_cond.pred_inv() {
                context.branch_if_true(lbl, pred);
            } else {
                context.branch_if_false(lbl, pred);
            }
        }

        context.curr_op = *op;
        inst_emit::dispatch(context, op);

        if let Some(skip_lbl) = pred_skip_lbl {
            context.mark_label(skip_lbl);
        }
    }

    if !pending_ampere.is_empty() {
        flush_deferred_ampere_writes(context, &mut pending_ampere, 0x3f);
    }
}

// ---------------------------------------------------------------------------
// Combine (dual shader merge)
// ---------------------------------------------------------------------------

/// Merges two function code arrays for dual-vertex shader translation.
///
/// Shader A's user-attribute stores become temp copies, returns become
/// branches to shader B. Shader B's user-attribute loads read from those
/// temps.
pub fn combine(a: &[FunctionCode], b: &[FunctionCode], a_start: usize) -> Vec<FunctionCode> {
    let mut output = Vec::with_capacity(a.len() + b.len() - 1);
    let mut ops: Vec<IrNode> = Vec::new();
    let mut temps: Vec<Option<Operand>> =
        vec![None; attribute_consts::USER_ATTRIBUTES_COUNT as usize * 4];

    let lbl_b = label();

    // Shader A: rewrite stores and returns.
    for node in a[0].code.iter().skip(a_start) {
        if let Some(op) = node.as_operation() {
            if is_store_user_defined(op) && op.sources.len() >= 3 {
                let t_index = (op.sources[1].value * 4 + op.sources[2].value) as usize;
                if t_index < temps.len() {
                    let temp = *temps[t_index].get_or_insert_with(local);
                    let last_src = op.sources.last().copied().unwrap_or(const_val(0));
                    ops.push(IrNode::Op(Operation::with_dest(
                        Instruction::COPY,
                        Some(temp),
                        vec![last_src],
                    )));
                    continue;
                }
            }
            if op.inst == Instruction::RETURN {
                ops.push(IrNode::Op(Operation::with_dest(
                    Instruction::BRANCH,
                    Some(lbl_b),
                    vec![],
                )));
                continue;
            }
        }
        ops.push(node.clone());
    }

    ops.push(IrNode::Op(Operation::with_dest(
        Instruction::MARK_LABEL,
        Some(lbl_b),
        vec![],
    )));

    // Shader B: rewrite loads.
    for node in &b[0].code {
        if let Some(op) = node.as_operation() {
            if is_load_user_defined(op) && op.sources.len() >= 3 {
                let t_index = (op.sources[1].value * 4 + op.sources[2].value) as usize;
                if t_index < temps.len() {
                    if let Some(temp) = temps[t_index] {
                        ops.push(IrNode::Op(Operation::with_dest(
                            Instruction::COPY,
                            op.dests.first().copied(),
                            vec![temp],
                        )));
                        continue;
                    }
                }
            }
        }
        ops.push(node.clone());
    }

    output.push(FunctionCode::new(ops));

    for fc in a.iter().skip(1) {
        output.push(FunctionCode::new(fc.code.clone()));
    }
    for fc in b.iter().skip(1) {
        output.push(FunctionCode::new(fc.code.clone()));
    }

    output
}

fn is_load_user_defined(op: &Operation) -> bool {
    op.inst == Instruction::LOAD
        && !op.sources.is_empty()
        && op.sources[0].value == crate::ir::IoVariable::UserDefined as i32
}

fn is_store_user_defined(op: &Operation) -> bool {
    op.inst == Instruction::STORE
        && !op.sources.is_empty()
        && op.sources[0].value == crate::ir::IoVariable::UserDefined as i32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::IoVariable;

    #[test]
    fn initialize_vertex_outputs_zeroes_all_clip_distances_when_written() {
        let mut ctx = EmitterContext::new();
        initialize_vertex_outputs(&mut ctx, 0x01);
        let ops = ctx.get_operations();

        let clip_stores: Vec<(i32, i32)> = ops
            .iter()
            .filter_map(|n| n.as_operation())
            .filter(|op| {
                op.inst == Instruction::STORE
                    && op.storage_kind == StorageKind::Output
                    && op.sources.len() == 3
                    && op.sources[0].value == IoVariable::ClipDistance as i32
            })
            .map(|op| (op.sources[1].value, op.sources[2].value))
            .collect();

        assert_eq!(
            clip_stores,
            (0..8)
                .map(|i| (i, 0.0f32.to_bits() as i32))
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn initialize_vertex_outputs_skips_clip_distances_when_unused() {
        let mut ctx = EmitterContext::new();
        initialize_vertex_outputs(&mut ctx, 0);
        let ops = ctx.get_operations();

        let clip_count = ops
            .iter()
            .filter_map(|n| n.as_operation())
            .filter(|op| {
                op.inst == Instruction::STORE
                    && op.storage_kind == StorageKind::Output
                    && op.sources.first().map(|s| s.value) == Some(IoVariable::ClipDistance as i32)
            })
            .count();

        assert_eq!(clip_count, 0);
    }
}
