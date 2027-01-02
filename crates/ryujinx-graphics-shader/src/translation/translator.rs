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
    /// Bitmask of clip distances (bits 0..7) written by this program, or by any of the two
    /// for dual vertex programs.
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
        context.clip_distances_written = params.clip_distances_written;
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
        initialize_clip_distances(context, u8::MAX);
    }
}

/// Stores `0.0` to the clip distances in the bitmask `elements`.
pub(super) fn initialize_clip_distances(context: &mut EmitterContext, elements: u8) {
    for i in (0..8).filter(|i| elements & (1 << i) != 0) {
        context.store_io_indexed(
            StorageKind::Output,
            &[
                const_val(crate::ir::IoVariable::ClipDistance as i32),
                const_val(i),
                const_f(0.0),
            ],
        );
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
    /// Whether the deferred instruction was pure ALU (`pure_if_conv`) and safe
    /// to commit via branchless `CONDITIONAL_SELECT` without breaking CFG
    /// handle-provenance tracking for predicated `LDC`/`LDG` bindless loads.
    branchless_commit: bool,
}

fn commit_deferred_ampere_write(context: &mut EmitterContext, dw: &DeferredAmpereWrite) {
    if let Some((guard_reg, pred_inv)) = dw.guard {
        if dw.branchless_commit
            && dw.real_reg.op_type == OperandType::Register
            && matches!(
                dw.real_reg.register().reg_type,
                RegisterType::Gpr | RegisterType::Uniform
            )
        {
            let (t_val, f_val) = if pred_inv {
                (dw.real_reg, dw.shadow_val)
            } else {
                (dw.shadow_val, dw.real_reg)
            };
            context.add(
                Instruction::CONDITIONAL_SELECT,
                Some(dw.real_reg),
                &[guard_reg, t_val, f_val],
            );
            return;
        }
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

/// Returns `true` if `op` is a pure, trap-free, side-effect-free,
/// non-control-flow, non-subgroup-divergent scalar IR operation safe to
/// execute speculatively under branchless if-conversion (`CONDITIONAL_SELECT`).
const fn is_pure_if_convertible_op(op: &Operation) -> bool {
    if !matches!(op.storage_kind, StorageKind::None) {
        return false;
    }
    let opc = op.inst.opcode();
    opc == Instruction::COPY.opcode()
        || opc == Instruction::ADD.opcode()
        || opc == Instruction::SUBTRACT.opcode()
        || opc == Instruction::MULTIPLY.opcode()
        || opc == Instruction::FUSED_MULTIPLY_ADD.opcode()
        || opc == Instruction::MULTIPLY_HIGH_S32.opcode()
        || opc == Instruction::MULTIPLY_HIGH_U32.opcode()
        || opc == Instruction::NEGATE.opcode()
        || opc == Instruction::ABSOLUTE.opcode()
        || opc == Instruction::MINIMUM.opcode()
        || opc == Instruction::MINIMUM_U32.opcode()
        || opc == Instruction::MAXIMUM.opcode()
        || opc == Instruction::MAXIMUM_U32.opcode()
        || opc == Instruction::CLAMP.opcode()
        || opc == Instruction::CLAMP_U32.opcode()
        || opc == Instruction::BITWISE_AND.opcode()
        || opc == Instruction::BITWISE_OR.opcode()
        || opc == Instruction::BITWISE_EXCLUSIVE_OR.opcode()
        || opc == Instruction::BITWISE_NOT.opcode()
        || opc == Instruction::SHIFT_LEFT.opcode()
        || opc == Instruction::SHIFT_RIGHT_S32.opcode()
        || opc == Instruction::SHIFT_RIGHT_U32.opcode()
        || opc == Instruction::BITFIELD_EXTRACT_S32.opcode()
        || opc == Instruction::BITFIELD_EXTRACT_U32.opcode()
        || opc == Instruction::BITFIELD_INSERT.opcode()
        || opc == Instruction::BIT_COUNT.opcode()
        || opc == Instruction::BITFIELD_REVERSE.opcode()
        || opc == Instruction::FIND_LSB.opcode()
        || opc == Instruction::FIND_MSB_S32.opcode()
        || opc == Instruction::FIND_MSB_U32.opcode()
        || opc == Instruction::COMPARE_EQUAL.opcode()
        || opc == Instruction::COMPARE_NOT_EQUAL.opcode()
        || opc == Instruction::COMPARE_LESS.opcode()
        || opc == Instruction::COMPARE_LESS_U32.opcode()
        || opc == Instruction::COMPARE_LESS_OR_EQUAL.opcode()
        || opc == Instruction::COMPARE_LESS_OR_EQUAL_U32.opcode()
        || opc == Instruction::COMPARE_GREATER.opcode()
        || opc == Instruction::COMPARE_GREATER_U32.opcode()
        || opc == Instruction::COMPARE_GREATER_OR_EQUAL.opcode()
        || opc == Instruction::COMPARE_GREATER_OR_EQUAL_U32.opcode()
        || opc == Instruction::LOGICAL_AND.opcode()
        || opc == Instruction::LOGICAL_OR.opcode()
        || opc == Instruction::LOGICAL_EXCLUSIVE_OR.opcode()
        || opc == Instruction::LOGICAL_NOT.opcode()
        || opc == Instruction::CONDITIONAL_SELECT.opcode()
        || opc == Instruction::CONVERT_FP32_TO_FP64.opcode()
        || opc == Instruction::CONVERT_FP64_TO_FP32.opcode()
        || opc == Instruction::CONVERT_FP32_TO_S32.opcode()
        || opc == Instruction::CONVERT_FP32_TO_U32.opcode()
        || opc == Instruction::CONVERT_FP64_TO_S32.opcode()
        || opc == Instruction::CONVERT_FP64_TO_U32.opcode()
        || opc == Instruction::CONVERT_S32_TO_FP32.opcode()
        || opc == Instruction::CONVERT_S32_TO_FP64.opcode()
        || opc == Instruction::CONVERT_U32_TO_FP32.opcode()
        || opc == Instruction::CONVERT_U32_TO_FP64.opcode()
        || opc == Instruction::PACK_DOUBLE_2X32.opcode()
        || opc == Instruction::PACK_HALF_2X16.opcode()
        || opc == Instruction::UNPACK_DOUBLE_2X32.opcode()
        || opc == Instruction::UNPACK_HALF_2X16.opcode()
        || opc == Instruction::HALF2_ADD.opcode()
        || opc == Instruction::HALF2_MUL.opcode()
        || opc == Instruction::HALF2_FMA.opcode()
        || opc == Instruction::FLOOR.opcode()
        || opc == Instruction::CEILING.opcode()
        || opc == Instruction::TRUNCATE.opcode()
        || opc == Instruction::ROUND.opcode()
        || opc == Instruction::SQUARE_ROOT.opcode()
        || opc == Instruction::RECIPROCAL_SQUARE_ROOT.opcode()
        || opc == Instruction::SINE.opcode()
        || opc == Instruction::COSINE.opcode()
        || opc == Instruction::EXPONENT_B2.opcode()
        || opc == Instruction::LOGARITHM_B2.opcode()
        || opc == Instruction::IS_NAN.opcode()
}

/// Checks whether an emitted predicated instruction body (`body_start..body_end`)
/// can be lowered branchlessly with `CONDITIONAL_SELECT` instead of creating a
/// guarded CFG branch, phi node, and `OpVariable Function`.
fn can_if_convert_predicated_body(body: &[IrNode]) -> bool {
    if body.is_empty() || body.len() > 16 {
        return false;
    }
    let mut reg_dest_count = 0usize;
    for node in body {
        let IrNode::Op(op) = node else {
            return false;
        };
        if !is_pure_if_convertible_op(op) {
            return false;
        }
        // Keep CFG branches around predicated ConstantBuffer reads (e.g.
        // `@P0 MOV R4, c[2][off]` or `@P0 IOR R4, c[2][off], ...`): turning
        // them into `CONDITIONAL_SELECT` severs predicate correlation used by
        // `bindless_elimination` / `bindless_to_array` (`block_conditions_match`)
        // and speculatively loads guarded constant-buffer slots.
        if op
            .sources
            .iter()
            .any(|s| s.op_type == OperandType::ConstantBuffer)
        {
            return false;
        }
        for dest in &op.dests {
            match dest.op_type {
                OperandType::LocalVariable | OperandType::Undefined => {}
                OperandType::Register
                    if matches!(
                        dest.register().reg_type,
                        RegisterType::Gpr | RegisterType::Uniform
                    ) =>
                {
                    reg_dest_count += 1;
                }
                _ => return false,
            }
        }
    }
    reg_dest_count > 0
}

/// Rewrites register writes in `body_start..body_end` to fresh SSA temps and
/// appends branchless `CONDITIONAL_SELECT` commits guarded by `(pred, pred_inv)`.
fn apply_predicated_if_conversion(
    context: &mut EmitterContext,
    body_start: usize,
    body_end: usize,
    pred: Operand,
    pred_inv: bool,
) {
    let mut remapped: Vec<(Operand, Operand)> = Vec::new();
    for node in context.operations_slice_mut(body_start..body_end) {
        if let Some(ir_op) = node.as_operation_mut() {
            for src in &mut ir_op.sources {
                if src.op_type == OperandType::Register {
                    if let Some(&(_, tmp)) = remapped.iter().find(|&&(r, _)| r == *src) {
                        *src = tmp;
                    }
                }
            }
            for dest in &mut ir_op.dests {
                if dest.op_type == OperandType::Register {
                    let real_reg = *dest;
                    let tmp = local();
                    if let Some(entry) = remapped.iter_mut().find(|(r, _)| *r == real_reg) {
                        entry.1 = tmp;
                    } else {
                        remapped.push((real_reg, tmp));
                    }
                    *dest = tmp;
                }
            }
        }
    }
    for (real_reg, tmp) in remapped {
        let (t_val, f_val) = if pred_inv {
            (real_reg, tmp)
        } else {
            (tmp, real_reg)
        };
        context.add(
            Instruction::CONDITIONAL_SELECT,
            Some(real_reg),
            &[pred, t_val, f_val],
        );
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

            let mut saved_guard: Option<(Operand, bool)> = None;
            let mut guard_init_pos: usize = 0;
            let mut guard_src: Option<Operand> = None;

            if has_guard {
                let reg_type = if ampere::has_uniform_guard(opcode) {
                    RegisterType::UniformPredicate
                } else {
                    RegisterType::Predicate
                };
                let pred = register(pred_idx as i32, reg_type);

                if defer {
                    let sg = register(next_shadow, RegisterType::Shadow);
                    next_shadow += 1;
                    context.copy_to(sg, pred);
                    saved_guard = Some((sg, pred_inv));
                    guard_init_pos = context.operations_count();
                    guard_src = Some(sg);
                } else {
                    guard_src = Some(pred);
                }
            }

            let body_start = context.operations_count();
            context.curr_op = *op;
            ampere::dispatch(context, op);
            let body_end = context.operations_count();

            let pure_if_conv = has_guard
                && can_if_convert_predicated_body(context.operations_slice(body_start..body_end));

            if defer && body_end > body_start {
                let mut per_inst_map: Vec<(Operand, Operand)> = Vec::new();
                for node in context.operations_slice_mut(body_start..body_end) {
                    if let Some(ir_op) = node.as_operation_mut() {
                        // Remap sources before dests (matching
                        // `apply_predicated_if_conversion`) so multi-op
                        // emitters (`a_f2i`, `a_f2i64`, `a_f2f`) that write
                        // `Rd` and read it back within the same instruction
                        // read `shadow_val` instead of stale pre-instruction
                        // `Rd`.
                        for src in &mut ir_op.sources {
                            if src.op_type != OperandType::Register {
                                continue;
                            }
                            if let Some(&(_, shadow_val)) =
                                per_inst_map.iter().find(|&&(r, _)| r == *src)
                            {
                                *src = shadow_val;
                            }
                        }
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

                // Pure deferred instructions execute speculatively into their
                // fresh shadow register and commit via branchless
                // `CONDITIONAL_SELECT` at `wait_mask` time (zero branches!).
                if has_guard && !pure_if_conv {
                    let g = guard_src.expect("guard_src");
                    let skip_lbl = label();
                    let br_inst = if pred_inv {
                        Instruction::BRANCH_IF_TRUE
                    } else {
                        Instruction::BRANCH_IF_FALSE
                    };
                    context.insert_operation(
                        body_start,
                        Operation::with_dest(br_inst, Some(skip_lbl), vec![g]),
                    );
                    // Initialize guarded shadow value registers before the guard
                    // branch so SSA phis never carry `OpUndef` into SPIR-V.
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
                    context.mark_label(skip_lbl);
                }

                for (real_reg, shadow_val) in per_inst_map {
                    pending_ampere.push(DeferredAmpereWrite {
                        wr_bar,
                        real_reg,
                        shadow_val,
                        guard: saved_guard,
                        branchless_commit: pure_if_conv,
                    });
                }
            } else if has_guard {
                let g = guard_src.expect("guard_src");
                if pure_if_conv {
                    apply_predicated_if_conversion(context, body_start, body_end, g, pred_inv);
                } else {
                    let mut pred_skip_lbl: Option<Operand> = None;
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
                    let br_inst = if pred_inv {
                        Instruction::BRANCH_IF_TRUE
                    } else {
                        Instruction::BRANCH_IF_FALSE
                    };
                    context.insert_operation(
                        body_start,
                        Operation::with_dest(br_inst, Some(lbl), vec![g]),
                    );
                    if let Some(skip_lbl) = pred_skip_lbl {
                        context.mark_label(skip_lbl);
                    }
                }
            }
            continue;
        }

        let op_cond = InstConditional::new(op.raw_op_code);
        let no_pred = op.props.contains(InstProps::NO_PRED);

        if !no_pred && op_cond.pred() == register_consts::PREDICATE_TRUE_INDEX && op_cond.pred_inv()
        {
            continue;
        }

        let mut effective_no_pred = no_pred;

        if decoder::is_pop_branch(op.name) {
            effective_no_pred = block.sync_targets.len() <= 1;
        } else if op.name == InstName::Bra {
            effective_no_pred = true;
        }

        let has_guard =
            op_cond.pred() != register_consts::PREDICATE_TRUE_INDEX && !effective_no_pred;
        let body_start = context.operations_count();
        context.curr_op = *op;
        inst_emit::dispatch(context, op);
        let body_end = context.operations_count();

        if has_guard {
            let pred = register(op_cond.pred() as i32, RegisterType::Predicate);
            let pred_inv = op_cond.pred_inv();
            if can_if_convert_predicated_body(context.operations_slice(body_start..body_end)) {
                apply_predicated_if_conversion(context, body_start, body_end, pred, pred_inv);
            } else {
                let mut pred_skip_lbl: Option<Operand> = None;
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

                // Branch ops carry the label as destination and the condition as
                // the only source (C# `context.BranchIfTrue(label, pred)`).
                let br_inst = if pred_inv {
                    Instruction::BRANCH_IF_TRUE
                } else {
                    Instruction::BRANCH_IF_FALSE
                };
                context.insert_operation(
                    body_start,
                    Operation::with_dest(br_inst, Some(lbl), vec![pred]),
                );

                if let Some(skip_lbl) = pred_skip_lbl {
                    context.mark_label(skip_lbl);
                }
            }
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
/// temps. The remaining functions of shader B follow those of shader A, and its calls
/// are updated accordingly.
pub fn combine(a: &[FunctionCode], b: &[FunctionCode], a_start: usize) -> Vec<FunctionCode> {
    let mut output = Vec::with_capacity(a.len() + b.len() - 1);
    let mut ops: Vec<IrNode> = Vec::new();
    let mut temps: Vec<Option<Operand>> =
        vec![None; attribute_consts::USER_ATTRIBUTES_COUNT as usize * 4];

    let lbl_b = label();
    let b_function_offset = a.len() as i32 - 1;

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
        ops.push(offset_called_function(node, b_function_offset));
    }

    output.push(FunctionCode::new(ops));

    for fc in a.iter().skip(1) {
        output.push(FunctionCode::new(fc.code.clone()));
    }
    for fc in b.iter().skip(1) {
        let code = fc.code.iter();
        let code = code.map(|node| offset_called_function(node, b_function_offset));
        output.push(FunctionCode::new(code.collect()));
    }

    output
}

/// Clones `node`, and adds `offset` to the id of the called function if it is a call.
fn offset_called_function(node: &IrNode, offset: i32) -> IrNode {
    let mut node = node.clone();
    if let Some(op) = node
        .as_operation_mut()
        .filter(|op| op.inst == Instruction::CALL)
    {
        op.sources[0] = const_val(op.sources[0].value + offset);
    }
    node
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
    use crate::descriptors::SetBindingPair;
    use crate::ir::IoVariable;
    use crate::program::ShaderProgram;
    use crate::translation::target::{TargetApi, TargetLanguage};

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

    /// Accessor for two shaders with the given stage, each with the clip distance that it
    /// writes. The code of the second one starts at [`SECOND_SHADER`].
    struct ClipTestAccessor(Vec<u64>);

    const SECOND_SHADER: u64 = 0x100;

    impl ClipTestAccessor {
        fn new(stage: i32, planes: [u64; 2]) -> Self {
            const PT: u64 = 7 << 16;
            const RZ: u64 = 0xff;
            let mut code = Vec::new();
            for plane in planes {
                code.resize(code.len().next_multiple_of(SECOND_SHADER as usize / 8), 0);
                // One thread, triangle strips and up to three vertices.
                let header = [stage << 10, 0, 1 << 24, 7 << 24, 3];
                let header = header.map(|word| u64::from(word as u32));
                code.extend([header[0], header[2] | (header[3] << 32), header[4]]);
                code.extend([0; 7]);
                code.extend([
                    0,
                    // MOV32I R0, -1.0
                    (0x0100 << 48) | (u64::from((-1.0f32).to_bits()) << 20) | PT | (0xf << 12),
                    // AST a[0x2c0 + plane * 4], R0
                    (0xeff0 << 48) | (RZ << 39) | ((0x2c0 + plane * 4) << 20) | PT | (RZ << 8),
                    if stage == 4 {
                        // OUT.EMIT RZ, RZ, RZ
                        (0xfbe0 << 48) | (1 << 39) | (RZ << 20) | PT | (RZ << 8) | RZ
                    } else {
                        (0x50b0 << 48) | PT | (0xf << 8) // NOP
                    },
                    0,
                    (0xe300 << 48) | PT | 0xf, // EXIT
                    0,
                    0,
                ]);
            }
            Self(code)
        }
    }

    impl GpuAccessor for ClipTestAccessor {
        fn get_code(&self, address: u64, _minimum_size: i32) -> &[u64] {
            self.0.get(address as usize / 8..).unwrap_or_default()
        }

        fn create_constant_buffer_binding(&self, index: i32) -> SetBindingPair {
            SetBindingPair::new(0, index + 1)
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

        fn query_sampler_array_length_from_pool(&self) -> i32 {
            1
        }

        fn query_texture_array_length_from_buffer(&self, _slot: i32) -> i32 {
            1
        }

        fn query_texture_array_length_from_pool(&self) -> i32 {
            1
        }
    }

    #[test]
    fn last_vertex_stage_checks_which_clip_distances_are_enabled() {
        const MASK: &str = "support_buffer.bda_page_table_addr.w";

        let create_for = |target_language, target_api, stage, address, flags| {
            let options = TranslationOptions {
                target_language,
                target_api,
                flags,
            };
            let accessor = ClipTestAccessor::new(stage, [1, 6]);
            create_context(address, Box::new(accessor), options)
        };
        let create = |stage, address, flags| {
            create_for(
                TargetLanguage::Glsl,
                TargetApi::OpenGl,
                stage,
                address,
                flags,
            )
        };
        let create_spirv = |stage, address, flags| {
            create_for(
                TargetLanguage::Spirv,
                TargetApi::Vulkan,
                stage,
                address,
                flags,
            )
        };
        // Number of `OpSelect` in SPIR-V.
        let selects = |program: ShaderProgram| {
            let code = program.binary_code.expect("SPIR-V");
            let words: Vec<u32> = code
                .chunks_exact(4)
                .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
                .collect();
            let (mut at, mut count) = (5, 0);
            while at < words.len() {
                count += usize::from(words[at] & 0xffff == 169);
                at += (words[at] >> 16) as usize;
            }
            count
        };
        // Number of planes that are checked and stored with the result.
        let checked = |code: &str, plane: i32| {
            let target = format!("gl_ClipDistance[{plane}] = ");
            let is_checked = |line: &&str| line.contains(&target) && line.contains('?');
            code.lines().filter(is_checked).count()
        };

        // Vertex, tessellation evaluation and geometry shader.
        for stage in [1, 3, 4] {
            let code = create(stage, 0, TranslationFlags::NONE)
                .translate(false)
                .code;
            let code = code.expect("GLSL");
            assert!(code.contains(MASK), "{code}");
            assert_eq!([1, 6].map(|plane| checked(&code, plane)), [1, 0], "{code}");

            let program = create_spirv(stage, 0, TranslationFlags::NONE).translate(false);
            assert_eq!(selects(program), 1);
        }

        // The second of two vertex shaders has to check the planes of both.
        let mut first = create(1, 0, TranslationFlags::VERTEX_A);
        let mut second = create(1, SECOND_SHADER, TranslationFlags::NONE);
        let code = second.translate_dual(&mut first, false).code.expect("GLSL");
        assert_eq!([1, 6].map(|plane| checked(&code, plane)), [1, 1], "{code}");

        let mut first = create_spirv(1, 0, TranslationFlags::VERTEX_A);
        let mut second = create_spirv(1, SECOND_SHADER, TranslationFlags::NONE);
        assert_eq!(selects(second.translate_dual(&mut first, false)), 2);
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

    #[test]
    fn predicated_if_conversion_handles_raw_hazard_and_emits_no_branches() {
        let mut ctx = EmitterContext::new();
        let p0 = register(0, RegisterType::Predicate);
        let r1 = register(1, RegisterType::Gpr);
        let r2 = register(2, RegisterType::Gpr);
        let r3 = register(3, RegisterType::Gpr);

        let body_start = ctx.operations_count();
        // Simulate `@P0` body: `R1 = R1 + R2; R3 = R1 * 4` (RAW on R1).
        ctx.add(Instruction::ADD, Some(r1), &[r1, r2]);
        ctx.add(Instruction::MULTIPLY, Some(r3), &[r1, const_val(4)]);
        let body_end = ctx.operations_count();

        assert!(can_if_convert_predicated_body(
            ctx.operations_slice(body_start..body_end)
        ));
        apply_predicated_if_conversion(&mut ctx, body_start, body_end, p0, false);

        let ops = ctx.get_operations();
        assert_eq!(ops.len(), 4);
        // No branches or labels emitted.
        assert!(ops.iter().all(|n| {
            let op = n.as_operation().unwrap();
            op.inst != Instruction::BRANCH_IF_FALSE
                && op.inst != Instruction::BRANCH_IF_TRUE
                && op.inst != Instruction::MARK_LABEL
        }));
        // ADD writes fresh temp; MUL reads that temp, NOT the original R1.
        let add_dest = ops[0].as_operation().unwrap().dest().copied().unwrap();
        assert_eq!(add_dest.op_type, OperandType::LocalVariable);
        assert_eq!(ops[0].as_operation().unwrap().sources[0], r1);
        assert_eq!(ops[1].as_operation().unwrap().sources[0], add_dest);
        // Both R1 and R3 commit via CONDITIONAL_SELECT.
        let sel1 = ops[2].as_operation().unwrap();
        let sel3 = ops[3].as_operation().unwrap();
        assert_eq!(sel1.inst, Instruction::CONDITIONAL_SELECT);
        assert_eq!(sel1.dest().copied(), Some(r1));
        assert_eq!(sel1.sources, vec![p0, add_dest, r1]);
        assert_eq!(sel3.inst, Instruction::CONDITIONAL_SELECT);
        assert_eq!(sel3.dest().copied(), Some(r3));
    }

    #[test]
    fn predicated_if_conversion_rejects_memory_and_predicate_writes() {
        let mut ctx_mem = EmitterContext::new();
        let r1 = register(1, RegisterType::Gpr);
        ctx_mem.add_with_storage(
            Instruction::LOAD,
            StorageKind::GlobalMemory,
            Some(r1),
            &[const_val(0)],
        );
        assert!(!can_if_convert_predicated_body(
            ctx_mem.operations_slice(0..ctx_mem.operations_count())
        ));

        let mut ctx_pred = EmitterContext::new();
        let p1 = register(1, RegisterType::Predicate);
        ctx_pred.add(Instruction::COMPARE_EQUAL, Some(p1), &[r1, const_val(0)]);
        assert!(!can_if_convert_predicated_body(
            ctx_pred.operations_slice(0..ctx_pred.operations_count())
        ));
        let mut ctx_cbuf = EmitterContext::new();
        ctx_cbuf.add(Instruction::COPY, Some(r1), &[Operand::from_cbuf(2, 16)]);
        assert!(
            !can_if_convert_predicated_body(
                ctx_cbuf.operations_slice(0..ctx_cbuf.operations_count())
            ),
            "predicated ConstantBuffer reads must keep CFG guard for bindless handle tracking"
        );
    }

    #[test]
    fn deferred_ampere_commit_uses_branchless_select_for_gpr() {
        let mut ctx = EmitterContext::new();
        let r4 = register(4, RegisterType::Gpr);
        let sh = register(0, RegisterType::Shadow);
        let guard = register(1, RegisterType::Shadow);
        commit_deferred_ampere_write(
            &mut ctx,
            &DeferredAmpereWrite {
                wr_bar: 0,
                real_reg: r4,
                shadow_val: sh,
                guard: Some((guard, true)),
                branchless_commit: true,
            },
        );
        let ops = ctx.get_operations();
        assert_eq!(ops.len(), 1);
        let op = ops[0].as_operation().unwrap();
        assert_eq!(op.inst, Instruction::CONDITIONAL_SELECT);
        assert_eq!(op.dest().copied(), Some(r4));
        // pred_inv = true -> keep r4 when guard is true, else sh.
        assert_eq!(op.sources, vec![guard, r4, sh]);
    }

    #[test]
    fn deferred_ampere_write_remaps_same_instruction_self_reads() {
        // `F2I.S8.F64` (`0x311` = form 1 `a_f2i64`, src_size=3 F64, dst_size=0 S8, signed=1)
        // with write barrier `wr_bar = 0` (`hi[46..49] = 0`) followed by a `NOP` waiting
        // on barrier 0 (`hi[52..58] = 1`). `a_f2i64` writes `Rd` (`R4`) via `emit_f2i`,
        // then reads `R4` back to clamp to `-128..=127` and writes `R4` again.
        // Without source remapping, the clamp would read stale `R4` instead of `Shadow(0)`.
        let rd = 4u64;
        let rb = 6u64;
        let f2i64_lo = 0x311u64 | (7u64 << 12) | (rd << 16) | (rb << 32);
        // hi bits: bit 72 (hi bit 8) = signed = 1, bits 75..77 (hi bits 11..13) = dst_size = 0,
        // bits 84..86 (hi bits 20..22) = src_size = 3, wr_bar = 0 (hi bits 46..49 = 0).
        let f2i64_hi = (1u64 << 8) | (3u64 << 20);
        let f2i64_op = ampere::get_op(0, f2i64_lo, f2i64_hi);

        // `NOP` (`0x918`) with `wr_bar = 7` (none) and `wait_mask = 1` (flush barrier 0).
        let nop_lo = 0x918u64 | (7u64 << 12);
        let nop_hi = (7u64 << 46) | (1u64 << 52);
        let nop_op = ampere::get_op(16, nop_lo, nop_hi);

        let mut blk = Block::new(0);
        blk.op_codes.push(f2i64_op);
        blk.op_codes.push(nop_op);

        let mut ctx = EmitterContext::new();
        emit_ops(&mut ctx, &blk, TranslationOptions::default());

        let ops = ctx.get_operations();
        let r4 = register(4, RegisterType::Gpr);
        let shadow0 = register(0, RegisterType::Shadow);

        // Before the final commit `COPY R4, Shadow(0)`, no op inside `a_f2i64`
        // should read `R4` directly; the clamp must read `Shadow(0)`.
        let commit_idx = ops
            .iter()
            .position(|n| {
                n.as_operation().is_some_and(|op| {
                    op.inst == Instruction::COPY
                        && op.dest().copied() == Some(r4)
                        && op.sources == vec![shadow0]
                })
            })
            .expect("deferred write must commit Shadow(0) to R4 on wait_mask");

        let clamp_reads_shadow = ops[..commit_idx].iter().any(|n| {
            n.as_operation()
                .is_some_and(|op| op.inst == Instruction::CLAMP && op.sources.contains(&shadow0))
        });
        assert!(
            clamp_reads_shadow,
            "multi-op deferred instruction must read Shadow(0) instead of stale R4"
        );
        let reads_stale_r4 = ops[..commit_idx]
            .iter()
            .any(|n| n.as_operation().is_some_and(|op| op.sources.contains(&r4)));
        assert!(
            !reads_stale_r4,
            "deferred instruction body must not read stale pre-instruction R4"
        );
    }

    #[test]
    fn combine_offsets_calls_of_shader_b() {
        // Each program has a main function and some subroutines. All of them call the
        // first subroutine, and the last one marks who is calling.
        let program = |mark: i32, subroutines_count: usize| -> Vec<FunctionCode> {
            let function = |index: usize| {
                let mut ctx = EmitterContext::new();
                ctx.add(Instruction::COPY, Some(local()), &[const_val(mark)]);
                if index < subroutines_count {
                    let id = index as i32 + 1;
                    ctx.add(Instruction::CALL, None, &[const_val(id)]);
                }
                ctx.add(Instruction::RETURN, None, &[]);
                FunctionCode::new(ctx.get_operations())
            };
            (0..=subroutines_count).map(function).collect()
        };
        let find_sources = |function: &FunctionCode, inst| -> Vec<i32> {
            let operations = function.code.iter().filter_map(IrNode::as_operation);
            let operations = operations.filter(|op| op.inst == inst);
            operations.map(|op| op.sources[0].value).collect()
        };
        let (mark_a, mark_b) = (100, 200);

        let combined = combine(&program(mark_a, 1), &program(mark_b, 1), 0);
        let calls = find_sources(&combined[0], Instruction::CALL);
        assert_eq!(calls, [1, 2]);

        // The functions called by the subroutines of shader B are found as well.
        let combined = combine(&program(mark_a, 2), &program(mark_b, 3), 0);
        let marks = |function| find_sources(function, Instruction::COPY);
        assert_eq!(combined.len(), 6);
        assert_eq!(
            find_sources(&combined[0], Instruction::CALL),
            [1, 3],
            "the main functions call the first subroutines"
        );
        for (caller, callee, mark) in [(1, 2, mark_a), (3, 4, mark_b), (4, 5, mark_b)] {
            let calls = find_sources(&combined[caller], Instruction::CALL);
            assert_eq!(calls, [callee as i32]);
            assert_eq!(marks(&combined[caller]), [mark]);
            assert_eq!(marks(&combined[callee]), [mark]);
        }
    }
}
