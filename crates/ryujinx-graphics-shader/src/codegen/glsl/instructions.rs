// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! GLSL instruction generation.
//!
//! Table-driven dispatch matching the C# `InstGen` / `InstGenHelper` architecture.
//! Routes instructions through Call (function-style), Op (operator-style), or
//! Special (texture, memory, packing, etc.) handlers.

#![allow(
    clippy::missing_const_for_fn,
    clippy::missing_panics_doc,
    clippy::too_many_lines,
    clippy::cast_sign_loss
)]

use crate::descriptors::SetBindingPair;
use crate::enums::ShaderStage;
use crate::ir::{
    INSTRUCTION_MASK, Instruction, IoVariable, OperandType, StorageKind, TextureFlags,
};
use crate::structured_ir::ast_node::{AstArena, AstNodeData, AstTextureOperationData, NodeId};
use crate::translation::aggregate_type::AggregateType;

use std::fmt::Write as _;

use super::context::CodeGenContext;
use super::io_map;
use super::number_formatter;
use super::type_conversion;

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Returns a GLSL expression string for the given AST node.
///
/// Returns `None` for void operations (e.g. `Discard`) that emit
/// statements rather than expressions.
pub fn get_expression(
    context: &mut CodeGenContext<'_>,
    arena: &AstArena,
    node: NodeId,
) -> Option<String> {
    match arena.get(node) {
        AstNodeData::Operation {
            inst,
            sources,
            sources_count,
            ..
        }
        | AstNodeData::TextureOperation {
            inst,
            sources,
            sources_count,
            ..
        } => get_inst_expression(context, arena, node, *inst, sources, *sources_count),
        AstNodeData::Operand(_) => Some(context.operand_manager.get_expression(arena, node)),
        _ => None,
    }
}

/// Returns the destination aggregate type for an AST node.
#[must_use]
pub fn get_node_dest_type(
    context: &CodeGenContext<'_>,
    arena: &AstArena,
    node: NodeId,
) -> AggregateType {
    match arena.get(node) {
        AstNodeData::Operation {
            inst,
            storage_kind,
            sources,
            sources_count,
            ..
        } => {
            let masked = Instruction::from_bits_truncate(inst.bits() & INSTRUCTION_MASK);
            if masked == Instruction::LOAD || masked.is_atomic() {
                return resolve_load_var_type(
                    context,
                    arena,
                    *storage_kind,
                    sources,
                    *sources_count,
                );
            }
            if masked == Instruction::CALL && *sources_count >= 1 {
                if let AstNodeData::Operand(op) = arena.get(sources[0]) {
                    return context.get_function(op.value as usize).return_type;
                }
            }
            if masked == Instruction::VECTOR_EXTRACT && *sources_count >= 1 {
                return get_node_dest_type(context, arena, sources[0])
                    & !AggregateType::ELEMENT_COUNT_MASK;
            }
            crate::structured_ir::instruction_info::InstructionInfo::get_dest_var_type(*inst)
        }
        AstNodeData::TextureOperation {
            inst,
            tex_data,
            index,
            ..
        } => {
            let masked = Instruction::from_bits_truncate(inst.bits() & INSTRUCTION_MASK);
            if inst.is_image() {
                let base: AggregateType = tex_data.format.component_type().into();
                apply_tex_vector_type(base, *index)
            } else if masked == Instruction::TEXTURE_SAMPLE {
                let base =
                    crate::structured_ir::instruction_info::InstructionInfo::get_dest_var_type(
                        *inst,
                    );
                apply_tex_vector_type(base, *index)
            } else {
                crate::structured_ir::instruction_info::InstructionInfo::get_dest_var_type(*inst)
            }
        }
        AstNodeData::Operand(op) => {
            if op.op_type == crate::ir::OperandType::Argument {
                if let Some(func) = context.current_function {
                    return func.get_argument_type(op.value as usize);
                }
            }
            crate::structured_ir::operand_info::OperandInfo::get_var_type(arena, node)
        }
        _ => AggregateType::S32,
    }
}

fn apply_tex_vector_type(base: AggregateType, mask: i32) -> AggregateType {
    match (mask as u32 & 0xF).count_ones() {
        2 => base | AggregateType::VECTOR2,
        3 => base | AggregateType::VECTOR3,
        4 => base | AggregateType::VECTOR4,
        _ => base,
    }
}

fn resolve_load_var_type(
    context: &CodeGenContext<'_>,
    arena: &AstArena,
    storage_kind: StorageKind,
    sources: &[NodeId],
    sources_count: usize,
) -> AggregateType {
    let var_type = match storage_kind {
        StorageKind::ConstantBuffer | StorageKind::StorageBuffer => {
            if sources_count < 2 {
                return AggregateType::FP32;
            }
            let (AstNodeData::Operand(b), AstNodeData::Operand(f)) =
                (arena.get(sources[0]), arena.get(sources[1]))
            else {
                return AggregateType::FP32;
            };
            let buf = if storage_kind == StorageKind::ConstantBuffer {
                context.properties.constant_buffers().get(&b.value)
            } else {
                context.properties.storage_buffers().get(&b.value)
            };
            buf.and_then(|d| d.buffer_type.fields.get(f.value as usize))
                .map_or(AggregateType::FP32, |fld| fld.field_type)
        }
        StorageKind::LocalMemory | StorageKind::SharedMemory => {
            if sources_count < 1 {
                return AggregateType::U32;
            }
            let AstNodeData::Operand(id) = arena.get(sources[0]) else {
                return AggregateType::U32;
            };
            let mem = if storage_kind == StorageKind::LocalMemory {
                context.properties.local_memories().get(&id.value)
            } else {
                context.properties.shared_memories().get(&id.value)
            };
            mem.map_or(AggregateType::U32, |m| m.mem_type)
        }
        StorageKind::Input
        | StorageKind::InputPerPatch
        | StorageKind::Output
        | StorageKind::OutputPerPatch => {
            if sources_count < 1 {
                return AggregateType::FP32;
            }
            let AstNodeData::Operand(var_id) = arena.get(sources[0]) else {
                return AggregateType::FP32;
            };
            let Some(io_variable) = IoVariable::from_i32(var_id.value) else {
                return AggregateType::FP32;
            };
            let is_output = storage_kind.is_output();
            let is_per_patch = storage_kind.is_per_patch();
            let location = if context
                .definitions
                .has_per_location_input_or_output(io_variable, is_output)
                && sources_count >= 2
            {
                if let AstNodeData::Operand(loc) = arena.get(sources[1]) {
                    loc.value
                } else {
                    0
                }
            } else {
                -1
            };
            let (_, ty) = io_map::get_glsl_variable(
                context.definitions,
                context.host_capabilities,
                io_variable,
                location,
                0,
                is_output,
                is_per_patch,
            );
            ty
        }
        _ => AggregateType::FP32,
    };
    var_type & AggregateType::ELEMENT_TYPE_MASK
}

// ---------------------------------------------------------------------------
// Instruction info table types
// ---------------------------------------------------------------------------

/// Instruction type classification (mirrors C# `InstType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InstKind {
    /// Operator: nullary, unary, binary, ternary (e.g. `+`, `~`, `?:`)
    Op,
    /// Function call: `fn_name(args...)` (e.g. `abs`, `clamp`)
    Call,
    /// Atomic function call with storage offset prefix args
    Atomic,
    /// Needs a dedicated handler (texture, memory, packing, etc.)
    Special,
}

/// Info for one instruction -- what GLSL to emit.
#[derive(Debug, Clone)]
struct InstInfo {
    kind: InstKind,
    arity: u8,
    op_name: &'static str,
}

impl InstInfo {
    const fn call(arity: u8, name: &'static str) -> Self {
        Self {
            kind: InstKind::Call,
            arity,
            op_name: name,
        }
    }
    const fn op(arity: u8, name: &'static str) -> Self {
        Self {
            kind: InstKind::Op,
            arity,
            op_name: name,
        }
    }
    const fn atomic(arity: u8, name: &'static str) -> Self {
        Self {
            kind: InstKind::Atomic,
            arity,
            op_name: name,
        }
    }
    const fn special() -> Self {
        Self {
            kind: InstKind::Special,
            arity: 0,
            op_name: "",
        }
    }
}

/// Looks up instruction info for the given (masked) opcode.
fn get_instruction_info(inst: Instruction) -> InstInfo {
    let masked = Instruction::from_bits_truncate(inst.bits() & INSTRUCTION_MASK);
    match masked {
        // -- Atomics --
        Instruction::ATOMIC_ADD => InstInfo::atomic(3, "atomicAdd"),
        Instruction::ATOMIC_AND => InstInfo::atomic(3, "atomicAnd"),
        Instruction::ATOMIC_COMPARE_AND_SWAP => InstInfo::atomic(4, "atomicCompSwap"),
        Instruction::ATOMIC_MAX_U32 | Instruction::ATOMIC_MAX_S32 => {
            InstInfo::atomic(3, "atomicMax")
        }
        Instruction::ATOMIC_MIN_U32 | Instruction::ATOMIC_MIN_S32 => {
            InstInfo::atomic(3, "atomicMin")
        }
        Instruction::ATOMIC_OR => InstInfo::atomic(3, "atomicOr"),
        Instruction::ATOMIC_SWAP => InstInfo::atomic(3, "atomicExchange"),
        Instruction::ATOMIC_XOR => InstInfo::atomic(3, "atomicXor"),
        // -- Call (unary) --
        Instruction::ABSOLUTE => InstInfo::call(1, "abs"),
        Instruction::BIT_COUNT => InstInfo::call(1, "bitCount"),
        Instruction::BITFIELD_REVERSE => InstInfo::call(1, "bitfieldReverse"),
        Instruction::CEILING => InstInfo::call(1, "ceil"),
        Instruction::CONVERT_FP32_TO_FP64
        | Instruction::CONVERT_S32_TO_FP64
        | Instruction::CONVERT_U32_TO_FP64 => InstInfo::call(1, "double"),
        Instruction::CONVERT_FP64_TO_FP32
        | Instruction::CONVERT_S32_TO_FP32
        | Instruction::CONVERT_U32_TO_FP32 => InstInfo::call(1, "float"),
        Instruction::CONVERT_FP32_TO_S32 | Instruction::CONVERT_FP64_TO_S32 => {
            InstInfo::call(1, "int")
        }
        Instruction::CONVERT_FP32_TO_U32 | Instruction::CONVERT_FP64_TO_U32 => {
            InstInfo::call(1, "uint")
        }
        Instruction::COSINE => InstInfo::call(1, "cos"),
        Instruction::DDX => InstInfo::call(1, "dFdx"),
        Instruction::DDY => InstInfo::call(1, "dFdy"),
        Instruction::EXPONENT_B2 => InstInfo::call(1, "exp2"),
        Instruction::FIND_LSB => InstInfo::call(1, "findLSB"),
        Instruction::FIND_MSB_S32 | Instruction::FIND_MSB_U32 => InstInfo::call(1, "findMSB"),
        Instruction::FLOOR => InstInfo::call(1, "floor"),
        Instruction::IS_NAN => InstInfo::call(1, "isnan"),
        Instruction::LOGARITHM_B2 => InstInfo::call(1, "log2"),
        Instruction::RECIPROCAL_SQUARE_ROOT => InstInfo::call(1, "inversesqrt"),
        Instruction::ROUND => InstInfo::call(1, "roundEven"),
        Instruction::SINE => InstInfo::call(1, "sin"),
        Instruction::SQUARE_ROOT => InstInfo::call(1, "sqrt"),
        Instruction::TRUNCATE => InstInfo::call(1, "trunc"),
        Instruction::VOTE_ALL => InstInfo::call(1, "allInvocationsARB"),
        Instruction::VOTE_ALL_EQUAL => InstInfo::call(1, "allInvocationsEqualARB"),
        Instruction::VOTE_ANY => InstInfo::call(1, "anyInvocationARB"),
        // -- Call (binary) --
        Instruction::MAXIMUM | Instruction::MAXIMUM_U32 => InstInfo::call(2, "max"),
        Instruction::MINIMUM | Instruction::MINIMUM_U32 => InstInfo::call(2, "min"),
        Instruction::MODULO => InstInfo::call(2, "mod"),
        Instruction::MULTIPLY_HIGH_S32 => InstInfo::call(2, "Helper_MultiplyHighS32"),
        Instruction::MULTIPLY_HIGH_U32 => InstInfo::call(2, "Helper_MultiplyHighU32"),
        Instruction::SHUFFLE_DOWN => InstInfo::call(2, "subgroupShuffleDown"),
        Instruction::SHUFFLE_UP => InstInfo::call(2, "subgroupShuffleUp"),
        Instruction::SHUFFLE_XOR => InstInfo::call(2, "subgroupShuffleXor"),
        Instruction::SHUFFLE_QUAD_BROADCAST => InstInfo::call(2, "subgroupQuadBroadcast"),
        // -- Call (ternary) --
        Instruction::BITFIELD_EXTRACT_S32 | Instruction::BITFIELD_EXTRACT_U32 => {
            InstInfo::call(3, "bitfieldExtract")
        }
        Instruction::CLAMP | Instruction::CLAMP_U32 => InstInfo::call(3, "clamp"),
        Instruction::FUSED_MULTIPLY_ADD => InstInfo::call(3, "fma"),
        Instruction::SWIZZLE_ADD => InstInfo::call(3, "Helper_SwizzleAdd"),
        // -- Call (quaternary) --
        Instruction::BITFIELD_INSERT => InstInfo::call(4, "bitfieldInsert"),
        // -- Call (nullary) --
        Instruction::BARRIER => InstInfo::call(0, "barrier"),
        Instruction::SUBGROUP_BARRIER => InstInfo::call(0, "subgroupBarrier"),
        Instruction::EMIT_VERTEX => InstInfo::call(0, "EmitVertex"),
        Instruction::END_PRIMITIVE => InstInfo::call(0, "EndPrimitive"),
        Instruction::GROUP_MEMORY_BARRIER => InstInfo::call(0, "groupMemoryBarrier"),
        Instruction::MEMORY_BARRIER => InstInfo::call(0, "memoryBarrier"),
        // -- Operators --
        Instruction::ADD => InstInfo::op(2, "+"),
        Instruction::SUBTRACT => InstInfo::op(2, "-"),
        Instruction::MULTIPLY => InstInfo::op(2, "*"),
        Instruction::DIVIDE => InstInfo::op(2, "/"),
        Instruction::BITWISE_AND => InstInfo::op(2, "&"),
        Instruction::BITWISE_OR => InstInfo::op(2, "|"),
        Instruction::BITWISE_EXCLUSIVE_OR => InstInfo::op(2, "^"),
        Instruction::SHIFT_LEFT => InstInfo::op(2, "<<"),
        Instruction::SHIFT_RIGHT_S32 | Instruction::SHIFT_RIGHT_U32 => InstInfo::op(2, ">>"),
        Instruction::LOGICAL_AND => InstInfo::op(2, "&&"),
        Instruction::LOGICAL_OR => InstInfo::op(2, "||"),
        Instruction::LOGICAL_EXCLUSIVE_OR => InstInfo::op(2, "^^"),
        Instruction::COMPARE_EQUAL => InstInfo::op(2, "=="),
        Instruction::COMPARE_NOT_EQUAL => InstInfo::op(2, "!="),
        Instruction::COMPARE_GREATER | Instruction::COMPARE_GREATER_U32 => InstInfo::op(2, ">"),
        Instruction::COMPARE_GREATER_OR_EQUAL | Instruction::COMPARE_GREATER_OR_EQUAL_U32 => {
            InstInfo::op(2, ">=")
        }
        Instruction::COMPARE_LESS | Instruction::COMPARE_LESS_U32 => InstInfo::op(2, "<"),
        Instruction::COMPARE_LESS_OR_EQUAL | Instruction::COMPARE_LESS_OR_EQUAL_U32 => {
            InstInfo::op(2, "<=")
        }
        Instruction::CONDITIONAL_SELECT => InstInfo::op(3, "?:"),
        Instruction::BITWISE_NOT => InstInfo::op(1, "~"),
        Instruction::LOGICAL_NOT => InstInfo::op(1, "!"),
        Instruction::DISCARD => InstInfo::op(0, "discard"),
        Instruction::LOOP_BREAK => InstInfo::op(0, "break"),
        Instruction::LOOP_CONTINUE => InstInfo::op(0, "continue"),
        Instruction::RETURN => InstInfo::op(0, "return"),
        // -- Special (all use dedicated handlers) --
        _ => InstInfo::special(),
    }
}

// ---------------------------------------------------------------------------
// Core dispatcher
// ---------------------------------------------------------------------------

fn get_inst_expression(
    context: &mut CodeGenContext<'_>,
    arena: &AstArena,
    node: NodeId,
    inst: Instruction,
    sources: &[NodeId],
    sources_count: usize,
) -> Option<String> {
    let masked = Instruction::from_bits_truncate(inst.bits() & INSTRUCTION_MASK);
    let info = get_instruction_info(inst);

    match info.kind {
        InstKind::Call => Some(dispatch_call(
            context,
            arena,
            inst,
            &info,
            sources,
            sources_count,
        )),
        InstKind::Atomic => Some(dispatch_atomic(
            context,
            arena,
            node,
            &info,
            inst,
            sources,
            sources_count,
        )),
        InstKind::Op => dispatch_op(context, arena, inst, &info, masked, sources, sources_count),
        InstKind::Special => {
            dispatch_special(context, arena, node, inst, masked, sources, sources_count)
        }
    }
}

/// Dispatch Atomic: `atomicXxx(mem_expr, val[, compare])` (mirrors C# `InstGen` + `InstGenMemory`).
fn dispatch_atomic(
    context: &mut CodeGenContext<'_>,
    arena: &AstArena,
    node: NodeId,
    info: &InstInfo,
    inst: Instruction,
    sources: &[NodeId],
    sources_count: usize,
) -> String {
    let mem_expr = gen_load_or_store(context, arena, node, inst, sources, sources_count, false);
    let masked = Instruction::from_bits_truncate(inst.bits() & INSTRUCTION_MASK);
    let dst_type = if matches!(
        masked,
        Instruction::ATOMIC_MAX_S32 | Instruction::ATOMIC_MIN_S32
    ) {
        AggregateType::S32
    } else {
        AggregateType::U32
    };
    if masked == Instruction::ATOMIC_COMPARE_AND_SWAP && sources_count >= 2 {
        let mut idx = sources_count - 2;
        let cmp = get_src_typed(context, arena, sources, &mut idx, dst_type);
        let val = get_src_typed(context, arena, sources, &mut idx, dst_type);
        format!("{}({mem_expr}, {cmp}, {val})", info.op_name)
    } else if sources_count >= 1 {
        let mut idx = sources_count - 1;
        let val = get_src_typed(context, arena, sources, &mut idx, dst_type);
        format!("{}({mem_expr}, {val})", info.op_name)
    } else {
        format!("{}({mem_expr})", info.op_name)
    }
}

/// Dispatch Call: `fn_name(arg0, arg1, ...)`
fn dispatch_call(
    context: &mut CodeGenContext<'_>,
    arena: &AstArena,
    inst: Instruction,
    info: &InstInfo,
    sources: &[NodeId],
    sources_count: usize,
) -> String {
    let arity = info.arity as usize;
    let count = arity.min(sources_count);
    let mut args = Vec::with_capacity(count);
    for arg_idx in 0..count {
        let target_type = crate::structured_ir::instruction_info::InstructionInfo::get_src_var_type(
            inst, arg_idx,
        );
        let mut idx = arg_idx;
        args.push(get_src_typed(
            context,
            arena,
            sources,
            &mut idx,
            target_type,
        ));
    }
    format!("{}({})", info.op_name, args.join(", "))
}

/// Dispatch Op: operators with arity 0..3.
fn dispatch_op(
    context: &mut CodeGenContext<'_>,
    arena: &AstArena,
    inst: Instruction,
    info: &InstInfo,
    masked: Instruction,
    sources: &[NodeId],
    sources_count: usize,
) -> Option<String> {
    let op = info.op_name;

    // Return may optionally have a scalar or multi-component vector return value.
    if masked == Instruction::RETURN && sources_count != 0 {
        let ret_type = context
            .current_function
            .map_or(AggregateType::U32, |f| f.return_type);
        if sources_count > 1 {
            let elem_type = ret_type & !AggregateType::ELEMENT_COUNT_MASK;
            let mut idx = 0;
            let mut elems = Vec::with_capacity(sources_count);
            for _ in 0..sources_count {
                elems.push(get_src_typed(context, arena, sources, &mut idx, elem_type));
            }
            let ctor =
                crate::codegen::glsl::declarations::get_var_type_name(context, ret_type, false);
            return Some(format!("{op} {ctor}({})", elems.join(", ")));
        }
        let mut idx = 0;
        let src = get_src_typed(context, arena, sources, &mut idx, ret_type);
        return Some(format!("{op} {src}"));
    }

    match info.arity {
        0 => Some(op.to_owned()),
        1 => {
            let t0 =
                crate::structured_ir::instruction_info::InstructionInfo::get_src_var_type(inst, 0);
            let mut idx = 0;
            let expr = get_src_typed(context, arena, sources, &mut idx, t0);
            Some(format!("{op}({expr})"))
        }
        2 => {
            if sources_count < 2 {
                return None;
            }
            let t0 =
                crate::structured_ir::instruction_info::InstructionInfo::get_src_var_type(inst, 0);
            let t1 =
                crate::structured_ir::instruction_info::InstructionInfo::get_src_var_type(inst, 1);
            let mut idx = 0;
            let lhs = get_src_typed(context, arena, sources, &mut idx, t0);
            let rhs = get_src_typed(context, arena, sources, &mut idx, t1);
            Some(format!("({lhs} {op} {rhs})"))
        }
        3 => {
            // Ternary `?: ` operator: cond ? true : false
            if sources_count < 3 {
                return None;
            }
            let t0 =
                crate::structured_ir::instruction_info::InstructionInfo::get_src_var_type(inst, 0);
            let t1 =
                crate::structured_ir::instruction_info::InstructionInfo::get_src_var_type(inst, 1);
            let t2 =
                crate::structured_ir::instruction_info::InstructionInfo::get_src_var_type(inst, 2);
            let mut idx = 0;
            let a = get_src_typed(context, arena, sources, &mut idx, t0);
            let b = get_src_typed(context, arena, sources, &mut idx, t1);
            let c = get_src_typed(context, arena, sources, &mut idx, t2);
            Some(format!("({a} ? {b} : {c})"))
        }
        _ => None,
    }
}

/// Dispatch Special instructions.
fn dispatch_special(
    context: &mut CodeGenContext<'_>,
    arena: &AstArena,
    node: NodeId,
    full_inst: Instruction,
    inst: Instruction,
    sources: &[NodeId],
    sources_count: usize,
) -> Option<String> {
    // Extract tex_data and operation index.
    let (tex_data, op_index) = match arena.get(node) {
        AstNodeData::TextureOperation {
            tex_data, index, ..
        } => (Some((tex_data, *index)), *index),
        AstNodeData::Operation { index, .. } => (None, *index),
        _ => (None, 0),
    };

    match inst {
        Instruction::BALLOT => Some(gen_ballot(context, arena, sources, sources_count, op_index)),
        Instruction::CALL => Some(gen_call(context, arena, sources, sources_count)),
        Instruction::COPY => {
            if sources_count >= 1 {
                Some(get_src(context, arena, sources[0]))
            } else {
                None
            }
        }
        Instruction::FSI_BEGIN => gen_fsi_begin(context),
        Instruction::FSI_END => gen_fsi_end(context),
        Instruction::IMAGE_LOAD | Instruction::IMAGE_STORE | Instruction::IMAGE_ATOMIC => {
            let (td, index) = tex_data.expect("tex_data for image op");
            Some(gen_image_load_or_store(
                context,
                arena,
                inst,
                sources,
                sources_count,
                td,
                index,
            ))
        }
        Instruction::LOAD => Some(gen_load_or_store(
            context,
            arena,
            node,
            inst,
            sources,
            sources_count,
            false,
        )),
        Instruction::STORE => Some(gen_load_or_store(
            context,
            arena,
            node,
            inst,
            sources,
            sources_count,
            true,
        )),
        Instruction::LOD => {
            let (td, index) = tex_data.expect("tex_data for LOD");
            Some(gen_lod(context, arena, sources, sources_count, td, index))
        }
        Instruction::NEGATE => gen_negate(context, arena, full_inst, sources, sources_count),
        Instruction::PACK_DOUBLE_2X32 => {
            if sources_count >= 2 {
                let a = get_src(context, arena, sources[0]);
                let b = get_src(context, arena, sources[1]);
                Some(format!("packDouble2x32(uvec2({a}, {b}))"))
            } else {
                None
            }
        }
        Instruction::PACK_HALF_2X16 => {
            if sources_count >= 2 {
                let a = get_src(context, arena, sources[0]);
                let b = get_src(context, arena, sources[1]);
                Some(format!("packHalf2x16(vec2({a}, {b}))"))
            } else {
                None
            }
        }
        Instruction::SHUFFLE => Some(gen_shuffle(context, arena, sources, sources_count)),
        Instruction::TEXTURE_SAMPLE => {
            let (td, index) = tex_data.expect("tex_data for TextureSample");
            Some(gen_texture_sample(
                context,
                arena,
                sources,
                sources_count,
                td,
                index,
            ))
        }
        Instruction::TEXTURE_QUERY_SAMPLES => {
            let (td, _index) = tex_data.expect("tex_data for TextureQuerySamples");
            Some(gen_texture_query_samples(context, arena, sources, td))
        }
        Instruction::TEXTURE_QUERY_SIZE => {
            let (td, index) = tex_data.expect("tex_data for TextureQuerySize");
            Some(gen_texture_query_size(
                context,
                arena,
                inst,
                sources,
                sources_count,
                td,
                index,
            ))
        }
        Instruction::UNPACK_DOUBLE_2X32 => {
            if sources_count >= 1 {
                let src = get_src(context, arena, sources[0]);
                let comp = ["x", "y", "z", "w"][op_index as usize & 3];
                Some(format!("unpackDouble2x32({src}).{comp}"))
            } else {
                None
            }
        }
        Instruction::UNPACK_HALF_2X16 => {
            if sources_count >= 1 {
                let src = get_src(context, arena, sources[0]);
                let comp = ["x", "y", "z", "w"][op_index as usize & 3];
                Some(format!("unpackHalf2x16({src}).{comp}"))
            } else {
                None
            }
        }
        Instruction::VECTOR_EXTRACT => gen_vector_extract(context, arena, sources, sources_count),
        _ => Some(format!("/* TODO: {inst:?} */")),
    }
}

// ---------------------------------------------------------------------------
// Special instruction handlers
// ---------------------------------------------------------------------------

/// Subgroup ballot: `ballotARB(cond)` or `subgroupBallot(cond)`.
fn gen_ballot(
    context: &mut CodeGenContext<'_>,
    arena: &AstArena,
    sources: &[NodeId],
    sources_count: usize,
    index: i32,
) -> String {
    let arg = if sources_count >= 1 {
        get_src(context, arena, sources[0])
    } else {
        "true".to_owned()
    };
    let comp = ["x", "y", "z", "w"][index as usize & 3];
    if context.host_capabilities.supports_shader_ballot {
        format!("unpackUint2x32(ballotARB({arg})).{comp}")
    } else {
        format!("subgroupBallot({arg}).{comp}")
    }
}

/// Function call: first source is function ID, rest are args.
fn gen_call(
    context: &mut CodeGenContext<'_>,
    arena: &AstArena,
    sources: &[NodeId],
    sources_count: usize,
) -> String {
    if sources_count < 1 {
        return "/* Call: no func id */".to_owned();
    }
    // First source = function index (constant operand)
    let func_id = match arena.get(sources[0]) {
        AstNodeData::Operand(op) => op.value as usize,
        _ => 0,
    };
    // Extract function name and arg types before mutable borrow.
    let func = context.get_function(func_id);
    let func_name = func.name.clone();
    let total_args =
        (func.in_arguments.len() + func.out_arguments.len()).min(sources.len().saturating_sub(1));
    let arg_types: Vec<AggregateType> =
        (0..total_args).map(|i| func.get_argument_type(i)).collect();
    let in_count = func.in_arguments.len();
    let mut args = Vec::new();
    for (i, &arg_type) in arg_types.iter().enumerate() {
        let raw = get_src(context, arena, sources[i + 1]);
        if i >= in_count {
            args.push(raw);
        } else {
            let src_type = get_node_dest_type(context, arena, sources[i + 1]);
            let cast =
                type_conversion::reinterpret_cast(arena, &raw, sources[i + 1], src_type, arg_type);
            args.push(cast);
        }
    }
    format!("{func_name}({})", args.join(", "))
}

/// Fragment shader interlock begin.
fn gen_fsi_begin(context: &CodeGenContext<'_>) -> Option<String> {
    if context.host_capabilities.supports_fragment_shader_interlock {
        Some("beginInvocationInterlockARB()".to_owned())
    } else if context
        .host_capabilities
        .supports_fragment_shader_ordering_intel
    {
        Some("beginFragmentShaderOrderingINTEL()".to_owned())
    } else {
        None
    }
}

/// Fragment shader interlock end.
fn gen_fsi_end(context: &CodeGenContext<'_>) -> Option<String> {
    if context.host_capabilities.supports_fragment_shader_interlock {
        Some("endInvocationInterlockARB()".to_owned())
    } else {
        None
    }
}

/// Negate workaround: `0.0 - expr` / `0 - expr` instead of `-expr` (NVIDIA driver bug).
fn gen_negate(
    context: &mut CodeGenContext<'_>,
    arena: &AstArena,
    full_inst: Instruction,
    sources: &[NodeId],
    sources_count: usize,
) -> Option<String> {
    if sources_count < 1 {
        return None;
    }
    let src_type =
        crate::structured_ir::instruction_info::InstructionInfo::get_src_var_type(full_inst, 0);
    let mut idx = 0;
    let src = get_src_typed(context, arena, sources, &mut idx, src_type);
    let zero = if src_type == AggregateType::FP64 {
        "0.0".to_owned()
    } else {
        number_formatter::try_format(0, src_type).unwrap_or_else(|| "0".to_owned())
    };
    Some(format!("({zero} - ({src}))"))
}

/// Subgroup shuffle: `readInvocationARB(val, idx)` or `subgroupShuffle(val, idx)`.
fn gen_shuffle(
    context: &mut CodeGenContext<'_>,
    arena: &AstArena,
    sources: &[NodeId],
    sources_count: usize,
) -> String {
    let value = if sources_count >= 1 {
        get_src(context, arena, sources[0])
    } else {
        "0".to_owned()
    };
    let index = if sources_count >= 2 {
        get_src(context, arena, sources[1])
    } else {
        "0".to_owned()
    };
    if context.host_capabilities.supports_shader_ballot {
        format!("readInvocationARB({value}, {index})")
    } else {
        format!("subgroupShuffle({value}, {index})")
    }
}

/// Vector component extract: `.xyzw` for constant index, `[idx]` for dynamic.
fn gen_vector_extract(
    context: &mut CodeGenContext<'_>,
    arena: &AstArena,
    sources: &[NodeId],
    sources_count: usize,
) -> Option<String> {
    if sources_count < 2 {
        return None;
    }
    let vector = get_src(context, arena, sources[0]);
    // Check if index is a constant operand
    if let AstNodeData::Operand(op) = arena.get(sources[1]) {
        if op.op_type == crate::ir::OperandType::Constant {
            let elem = b"xyzw"[(op.value & 3) as usize] as char;
            return Some(format!("{vector}.{elem}"));
        }
    }
    let index = get_src(context, arena, sources[1]);
    Some(format!("{vector}[{index}]"))
}

// ---------------------------------------------------------------------------
// Memory / I/O Load & Store generation (mirrors C# InstGenMemory.GenerateLoadOrStore)
// ---------------------------------------------------------------------------

fn gen_load_or_store(
    context: &mut CodeGenContext<'_>,
    arena: &AstArena,
    node: NodeId,
    inst: Instruction,
    sources: &[NodeId],
    sources_count: usize,
    is_store: bool,
) -> String {
    let storage_kind = match arena.get(node) {
        AstNodeData::Operation { storage_kind, .. }
        | AstNodeData::TextureOperation { storage_kind, .. } => *storage_kind,
        _ => panic!("expected operation node for load/store"),
    };

    let masked = Instruction::from_bits_truncate(inst.bits() & INSTRUCTION_MASK);
    let is_store_or_atomic = masked == Instruction::STORE || masked.is_atomic();
    let mut inputs_count = if is_store_or_atomic {
        sources_count.saturating_sub(1)
    } else {
        sources_count
    };
    if masked == Instruction::ATOMIC_COMPARE_AND_SWAP {
        inputs_count = inputs_count.saturating_sub(1);
    }

    let mut src_index = 0usize;
    let (mut var_name, var_type) = match storage_kind {
        StorageKind::ConstantBuffer | StorageKind::StorageBuffer => {
            let binding = match arena.get(sources[src_index]) {
                AstNodeData::Operand(op) if op.op_type == OperandType::Constant => op.value,
                _ => panic!("First input of {inst:?} with {storage_kind:?} must be constant"),
            };
            src_index += 1;

            let field_idx = match arena.get(sources[src_index]) {
                AstNodeData::Operand(op) if op.op_type == OperandType::Constant => op.value,
                _ => panic!("Second input of {inst:?} with {storage_kind:?} must be constant"),
            };
            src_index += 1;

            let buffer = if storage_kind == StorageKind::ConstantBuffer {
                context
                    .properties
                    .constant_buffers()
                    .get(&binding)
                    .expect("constant buffer definition")
            } else {
                context
                    .properties
                    .storage_buffers()
                    .get(&binding)
                    .expect("storage buffer definition")
            };
            let field = &buffer.buffer_type.fields[field_idx as usize];
            (format!("{}.{}", buffer.name, field.name), field.field_type)
        }
        StorageKind::LocalMemory | StorageKind::SharedMemory => {
            let binding_id = match arena.get(sources[src_index]) {
                AstNodeData::Operand(op) if op.op_type == OperandType::Constant => op.value,
                _ => panic!("First input of {inst:?} with {storage_kind:?} must be constant"),
            };
            src_index += 1;

            let memory = if storage_kind == StorageKind::LocalMemory {
                context
                    .properties
                    .local_memories()
                    .get(&binding_id)
                    .expect("local memory definition")
            } else {
                context
                    .properties
                    .shared_memories()
                    .get(&binding_id)
                    .expect("shared memory definition")
            };
            (memory.name.clone(), memory.mem_type)
        }
        StorageKind::Input
        | StorageKind::InputPerPatch
        | StorageKind::Output
        | StorageKind::OutputPerPatch => {
            let var_id = match arena.get(sources[src_index]) {
                AstNodeData::Operand(op) if op.op_type == OperandType::Constant => op.value,
                _ => panic!("First input of {inst:?} with {storage_kind:?} must be constant"),
            };
            src_index += 1;

            let io_variable = IoVariable::from_i32(var_id).expect("valid IoVariable");
            let is_output = storage_kind.is_output();
            let is_per_patch = storage_kind.is_per_patch();
            let mut location = -1;
            let mut component = 0;

            if context
                .definitions
                .has_per_location_input_or_output(io_variable, is_output)
            {
                location = match arena.get(sources[src_index]) {
                    AstNodeData::Operand(op) if op.op_type == OperandType::Constant => op.value,
                    _ => panic!("Second input of {inst:?} with {storage_kind:?} must be constant"),
                };
                src_index += 1;

                if src_index < sources_count {
                    if let AstNodeData::Operand(elem) = arena.get(sources[src_index]) {
                        if elem.op_type == OperandType::Constant
                            && context
                                .definitions
                                .has_per_location_input_or_output_component(
                                    io_variable,
                                    location,
                                    elem.value,
                                    is_output,
                                )
                        {
                            component = elem.value;
                            src_index += 1;
                        }
                    }
                }
            }

            let (mut name, ty) = io_map::get_glsl_variable(
                context.definitions,
                context.host_capabilities,
                io_variable,
                location,
                component,
                is_output,
                is_per_patch,
            );

            if io_map::is_per_vertex_built_in(context.definitions.stage, io_variable, is_output) {
                let expr =
                    get_src_typed(context, arena, sources, &mut src_index, AggregateType::S32);
                if storage_kind == StorageKind::Input {
                    name = format!("gl_in[{expr}].{name}");
                } else if storage_kind == StorageKind::Output {
                    name = format!("gl_out[{expr}].{name}");
                }
            }

            (name, ty)
        }
        _ => panic!("Invalid storage kind {storage_kind:?} for {inst:?}"),
    };

    let first_src_index = src_index;
    while src_index < inputs_count {
        let src = sources[src_index];
        let is_const_elem = if let AstNodeData::Operand(op) = arena.get(src) {
            if op.op_type == OperandType::Constant {
                Some(op.value)
            } else {
                None
            }
        } else {
            None
        };

        if let Some(elem_val) = is_const_elem
            && !(var_type & AggregateType::ELEMENT_COUNT_MASK).is_empty()
            && src_index == inputs_count - 1
        {
            let comp = b"xyzw"[elem_val as usize & 3] as char;
            let _ = write!(var_name, ".{comp}");
            src_index += 1;
        } else if src_index == first_src_index
            && context.definitions.stage == ShaderStage::TessellationControl
            && storage_kind == StorageKind::Output
            && is_store
        {
            var_name.push_str("[gl_InvocationID]");
            src_index += 1;
        } else {
            let idx_expr =
                get_src_typed(context, arena, sources, &mut src_index, AggregateType::S32);
            let _ = write!(var_name, "[{idx_expr}]");
        }
    }

    if is_store {
        let elem_type = var_type & AggregateType::ELEMENT_TYPE_MASK;
        let val_expr = get_src_typed(context, arena, sources, &mut src_index, elem_type);
        format!("{var_name} = {val_expr}")
    } else {
        var_name
    }
}

// ---------------------------------------------------------------------------
// Texture / image instruction handlers
// ---------------------------------------------------------------------------

/// Image load, store, or atomic operation.
#[allow(clippy::too_many_arguments)]
fn gen_image_load_or_store(
    context: &mut CodeGenContext<'_>,
    arena: &AstArena,
    inst: Instruction,
    sources: &[NodeId],
    sources_count: usize,
    tex_data: &AstTextureOperationData,
    index: i32,
) -> String {
    let is_array = tex_data.sampler_type.is_array();
    let mut result = String::new();

    if inst == Instruction::IMAGE_ATOMIC {
        let atomic_name = match tex_data.flags & TextureFlags::ATOMIC_MASK {
            TextureFlags::MINIMUM => "imageAtomicMin",
            TextureFlags::MAXIMUM => "imageAtomicMax",
            TextureFlags::BITWISE_AND => "imageAtomicAnd",
            TextureFlags::BITWISE_OR => "imageAtomicOr",
            TextureFlags::BITWISE_XOR => "imageAtomicXor",
            TextureFlags::SWAP => "imageAtomicExchange",
            TextureFlags::CAS => "imageAtomicCompSwap",
            _ => "imageAtomicAdd",
        };
        result.push_str(atomic_name);
    } else if inst == Instruction::IMAGE_LOAD {
        result.push_str("imageLoad");
    } else {
        result.push_str("imageStore");
    }

    let mut src_index = 0;
    let image_name = get_image_name(context, arena, sources, &mut src_index, tex_data);

    result.push('(');
    result.push_str(&image_name);

    let coords_count = tex_data.sampler_type.dimensions() as usize;
    let p_count = coords_count + usize::from(is_array);

    if p_count > 1 {
        let mut elems = Vec::with_capacity(p_count);
        for _ in 0..p_count {
            elems.push(get_src_typed(
                context,
                arena,
                sources,
                &mut src_index,
                AggregateType::S32,
            ));
        }
        let _ = write!(result, ", ivec{p_count}({})", elems.join(", "));
    } else {
        let c = get_src_typed(context, arena, sources, &mut src_index, AggregateType::S32);
        let _ = write!(result, ", {c}");
    }

    if inst == Instruction::IMAGE_STORE {
        let comp_type: AggregateType = tex_data.format.component_type().into();
        let mut c_elems = Vec::with_capacity(4);
        for _ in 0..4 {
            if src_index < sources_count {
                c_elems.push(get_src_typed(
                    context,
                    arena,
                    sources,
                    &mut src_index,
                    comp_type,
                ));
            } else {
                c_elems.push(match comp_type {
                    AggregateType::S32 => number_formatter::format_int(0),
                    AggregateType::U32 => number_formatter::format_uint(0),
                    _ => number_formatter::format_float(0.0),
                });
            }
        }
        let prefix = match comp_type {
            AggregateType::S32 => "i",
            AggregateType::U32 => "u",
            _ => "",
        };
        let _ = write!(result, ", {prefix}vec4({})", c_elems.join(", "));
    }

    if inst == Instruction::IMAGE_ATOMIC {
        let comp_type: AggregateType = tex_data.format.component_type().into();

        if (tex_data.flags & TextureFlags::ATOMIC_MASK) == TextureFlags::CAS {
            let cmp = get_src_typed(context, arena, sources, &mut src_index, comp_type);
            let _ = write!(result, ", {cmp}");
        }

        let value = match tex_data.flags & TextureFlags::ATOMIC_MASK {
            TextureFlags::INCREMENT => number_formatter::format_int_typed(1, comp_type),
            TextureFlags::DECREMENT => number_formatter::format_int_typed(-1, comp_type),
            _ => get_src_typed(context, arena, sources, &mut src_index, comp_type),
        };

        let _ = write!(result, ", {value})");

        if comp_type != AggregateType::S32 {
            result = format!("int({result})");
        }
    } else {
        result.push(')');

        if inst == Instruction::IMAGE_LOAD {
            result.push_str(&get_mask_multi_dest(index));
        }
    }

    result
}

/// `textureQueryLod(sampler, coords).component`
fn gen_lod(
    context: &mut CodeGenContext<'_>,
    arena: &AstArena,
    sources: &[NodeId],
    _sources_count: usize,
    tex_data: &AstTextureOperationData,
    index: i32,
) -> String {
    let coords_count = tex_data.sampler_type.dimensions() as usize;
    let mut src_index = 0;
    let sampler_name = get_sampler_name(context, arena, sources, &mut src_index, tex_data);

    let coords_expr = assemble_vector(
        context,
        arena,
        sources,
        &mut src_index,
        coords_count,
        AggregateType::FP32,
        "vec",
    );

    format!(
        "textureQueryLod({sampler_name}, {coords_expr}){}",
        get_mask(index)
    )
}

/// Full texture sample with gather, derivatives, LOD, offsets, shadow, multisample.
#[allow(clippy::too_many_arguments)]
fn gen_texture_sample(
    context: &mut CodeGenContext<'_>,
    arena: &AstArena,
    sources: &[NodeId],
    _sources_count: usize,
    tex_data: &AstTextureOperationData,
    index: i32,
) -> String {
    let is_gather = tex_data.flags.contains(TextureFlags::GATHER);
    let has_derivatives = tex_data.flags.contains(TextureFlags::DERIVATIVES);
    let int_coords = tex_data.flags.contains(TextureFlags::INT_COORDS);
    let mut has_lod_bias = tex_data.flags.contains(TextureFlags::LOD_BIAS);
    let mut has_lod_level = tex_data.flags.contains(TextureFlags::LOD_LEVEL);
    let has_offset = tex_data.flags.contains(TextureFlags::OFFSET);
    let has_offsets = tex_data.flags.contains(TextureFlags::OFFSETS);

    let is_array = tex_data.sampler_type.is_array();
    let is_multisample = tex_data.sampler_type.is_multisample();
    let is_shadow = tex_data.sampler_type.is_shadow();

    let base = tex_data.sampler_type.base_type();
    let is_2d = base == crate::enums::SamplerType::TEXTURE_2D.base_type();
    let is_cube = base == crate::enums::SamplerType::TEXTURE_CUBE.base_type();

    // 2D Array and Cube shadow with LOD needs extension support.
    if is_array
        && is_shadow
        && (is_2d || is_cube)
        && !context.host_capabilities.supports_texture_shadow_lod
    {
        has_lod_bias = false;
        has_lod_level = false;
    }

    // Cube shadow with LOD needs extension support.
    if is_shadow && is_cube && !context.host_capabilities.supports_texture_shadow_lod {
        has_lod_level = false;
    }

    let mut tex_call = if int_coords {
        "texelFetch".to_owned()
    } else {
        "texture".to_owned()
    };

    if is_gather {
        tex_call.push_str("Gather");
    } else if has_derivatives {
        tex_call.push_str("Grad");
    } else if has_lod_level && !int_coords {
        tex_call.push_str("Lod");
    }

    if has_offset {
        tex_call.push_str("Offset");
    } else if has_offsets {
        tex_call.push_str("Offsets");
    }

    let mut src_index = 0;
    let sampler_name = get_sampler_name(context, arena, sources, &mut src_index, tex_data);

    tex_call.push('(');
    tex_call.push_str(&sampler_name);

    let coords_count = tex_data.sampler_type.dimensions() as usize;
    let mut p_count = coords_count;

    let mut array_index_elem: Option<usize> = None;
    if is_array {
        array_index_elem = Some(p_count);
        p_count += 1;
    }

    // 1D shadow: dummy element in the middle.
    let has_dummy_1d_shadow = tex_data.sampler_type.bits()
        == (crate::enums::SamplerType::TEXTURE_1D | crate::enums::SamplerType::SHADOW).bits();
    if has_dummy_1d_shadow {
        p_count += 1;
    }

    if is_shadow && !is_gather {
        p_count += 1;
    }

    // On textureGather, comparison value is always an extra argument.
    let has_extra_compare_arg = if p_count == 5 {
        p_count = 4;
        true
    } else {
        is_shadow && is_gather
    };

    let coord_type = if int_coords {
        AggregateType::S32
    } else {
        AggregateType::FP32
    };

    // Assemble the coordinate (p) vector.
    let p_vec = assemble_p_vector(
        context,
        arena,
        sources,
        &mut src_index,
        p_count,
        array_index_elem,
        has_dummy_1d_shadow,
        int_coords,
        coord_type,
    );
    let _ = write!(tex_call, ", {p_vec}");

    if has_extra_compare_arg {
        let c = get_src_typed(context, arena, sources, &mut src_index, AggregateType::FP32);
        let _ = write!(tex_call, ", {c}");
    }

    if has_derivatives {
        let grad_x = assemble_vector(
            context,
            arena,
            sources,
            &mut src_index,
            coords_count,
            AggregateType::FP32,
            "vec",
        );
        let grad_y = assemble_vector(
            context,
            arena,
            sources,
            &mut src_index,
            coords_count,
            AggregateType::FP32,
            "vec",
        );
        let _ = write!(tex_call, ", {grad_x}, {grad_y}");
    }

    if is_multisample {
        let ms = get_src_typed(context, arena, sources, &mut src_index, AggregateType::S32);
        let _ = write!(tex_call, ", {ms}");
    } else if has_lod_level {
        let lod = get_src_typed(context, arena, sources, &mut src_index, coord_type);
        let _ = write!(tex_call, ", {lod}");
    }

    if has_offset {
        let off = assemble_vector(
            context,
            arena,
            sources,
            &mut src_index,
            coords_count,
            AggregateType::S32,
            "ivec",
        );
        let _ = write!(tex_call, ", {off}");
    } else if has_offsets {
        let _ = write!(tex_call, ", ivec{coords_count}[4](");
        for i in 0..4 {
            if i > 0 {
                tex_call.push_str(", ");
            }
            let off = assemble_vector(
                context,
                arena,
                sources,
                &mut src_index,
                coords_count,
                AggregateType::S32,
                "ivec",
            );
            tex_call.push_str(&off);
        }
        tex_call.push(')');
    }

    if has_lod_bias {
        let bias = get_src_typed(context, arena, sources, &mut src_index, AggregateType::FP32);
        let _ = write!(tex_call, ", {bias}");
    }

    // Gather component index (non-shadow only).
    if is_gather && !is_shadow {
        let comp = get_src_typed(context, arena, sources, &mut src_index, AggregateType::S32);
        let _ = write!(tex_call, ", {comp}");
    }

    let color_is_vector = is_gather || !is_shadow;

    tex_call.push(')');
    if color_is_vector {
        tex_call.push_str(&get_mask_multi_dest(index));
    }

    tex_call
}

/// `textureSamples(samplerName)`
fn gen_texture_query_samples(
    context: &mut CodeGenContext<'_>,
    arena: &AstArena,
    sources: &[NodeId],
    tex_data: &AstTextureOperationData,
) -> String {
    let mut src_index = 0;
    let sampler_name = get_sampler_name(context, arena, sources, &mut src_index, tex_data);
    format!("textureSamples({sampler_name})")
}

/// `textureSize(sampler, lod).component` or `textureQueryLevels(sampler)`
#[allow(clippy::too_many_arguments)]
fn gen_texture_query_size(
    context: &mut CodeGenContext<'_>,
    arena: &AstArena,
    inst: Instruction,
    sources: &[NodeId],
    _sources_count: usize,
    tex_data: &AstTextureOperationData,
    index: i32,
) -> String {
    let mut src_index = 0;
    let sampler_name = get_sampler_name(context, arena, sources, &mut src_index, tex_data);

    if index == 3 {
        return format!("textureQueryLevels({sampler_name})");
    }

    let tex_binding = SetBindingPair::new(tex_data.set, tex_data.binding);
    let has_lod = context
        .properties
        .textures()
        .get(&tex_binding)
        .is_none_or(|def| {
            !def.sampler_type.is_multisample()
                && def.sampler_type.base_type()
                    != crate::enums::SamplerType::TEXTURE_BUFFER.base_type()
        });

    if has_lod {
        let var_type = crate::structured_ir::instruction_info::InstructionInfo::get_src_var_type(
            inst, src_index,
        );
        let lod_expr = get_src_typed(context, arena, sources, &mut src_index, var_type);
        format!("textureSize({sampler_name}, {lod_expr}){}", get_mask(index))
    } else {
        format!("textureSize({sampler_name}){}", get_mask(index))
    }
}

// ---------------------------------------------------------------------------
// Texture helpers
// ---------------------------------------------------------------------------

/// Resolve sampler name, advancing `src_index` for array indices.
fn get_sampler_name(
    context: &mut CodeGenContext<'_>,
    arena: &AstArena,
    sources: &[NodeId],
    src_index: &mut usize,
    tex_data: &AstTextureOperationData,
) -> String {
    let tex_binding = SetBindingPair::new(tex_data.set, tex_data.binding);
    let tex_def = context
        .properties
        .textures()
        .get(&tex_binding)
        .cloned()
        .expect("texture definition");

    let mut name = tex_def.name.clone();
    if tex_def.array_length != 1 {
        let idx = get_src_typed(context, arena, sources, src_index, AggregateType::S32);
        name = format!("{name}[{idx}]");
    }

    // Separate texture + sampler.
    let is_separate = tex_data.sampler_binding >= 0;
    if is_separate {
        let samp_binding = SetBindingPair::new(tex_data.sampler_set, tex_data.sampler_binding);
        let samp_def = context
            .properties
            .textures()
            .get(&samp_binding)
            .cloned()
            .expect("sampler definition");

        let mut sampler_name = samp_def.name.clone();
        if samp_def.array_length != 1 {
            let idx = get_src_typed(context, arena, sources, src_index, AggregateType::S32);
            sampler_name = format!("{sampler_name}[{idx}]");
        }

        let type_name = tex_data.sampler_type.glsl_sampler_type_name();
        name = format!("{type_name}({name}, {sampler_name})");
    }

    name
}

/// Resolve image name, advancing `src_index` for array indices.
fn get_image_name(
    context: &mut CodeGenContext<'_>,
    arena: &AstArena,
    sources: &[NodeId],
    src_index: &mut usize,
    tex_data: &AstTextureOperationData,
) -> String {
    let img_binding = SetBindingPair::new(tex_data.set, tex_data.binding);
    let img_def = context
        .properties
        .images()
        .get(&img_binding)
        .cloned()
        .expect("image definition");

    let mut name = img_def.name.clone();
    if img_def.array_length != 1 {
        let idx = get_src_typed(context, arena, sources, src_index, AggregateType::S32);
        name = format!("{name}[{idx}]");
    }

    name
}

/// Single-component swizzle mask: `.r`, `.g`, `.b`, or `.a`.
fn get_mask(index: i32) -> String {
    let ch = b"rgba"[index as usize & 3] as char;
    format!(".{ch}")
}

/// Multi-component swizzle mask from a bitmask (e.g. 0b0101 -> `.xz`).
fn get_mask_multi_dest(mask: i32) -> String {
    let mut s = String::with_capacity(5);
    s.push('.');
    for i in 0..4 {
        if mask & (1 << i) != 0 {
            s.push(b"xyzw"[i] as char);
        }
    }
    s
}

/// Assemble a vector expression from consecutive sources.
fn assemble_vector(
    context: &mut CodeGenContext<'_>,
    arena: &AstArena,
    sources: &[NodeId],
    src_index: &mut usize,
    count: usize,
    elem_type: AggregateType,
    prefix: &str,
) -> String {
    if count > 1 {
        let mut elems = Vec::with_capacity(count);
        for _ in 0..count {
            elems.push(get_src_typed(context, arena, sources, src_index, elem_type));
        }
        format!("{prefix}{count}({})", elems.join(", "))
    } else {
        get_src_typed(context, arena, sources, src_index, elem_type)
    }
}

/// Assemble the coordinate (p) vector for `TextureSample`, handling array
/// index insertion, 1D shadow dummy element, and int/float coords.
#[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
fn assemble_p_vector(
    context: &mut CodeGenContext<'_>,
    arena: &AstArena,
    sources: &[NodeId],
    src_index: &mut usize,
    count: usize,
    array_index_elem: Option<usize>,
    has_dummy_1d_shadow: bool,
    int_coords: bool,
    coord_type: AggregateType,
) -> String {
    if count > 1 {
        let mut elems = Vec::with_capacity(count);
        for i in 0..count {
            if Some(i) == array_index_elem {
                let mut e = get_src_typed(context, arena, sources, src_index, AggregateType::S32);
                if !int_coords {
                    e = format!("float({e})");
                }
                elems.push(e);
            } else if i == 1 && has_dummy_1d_shadow {
                elems.push(number_formatter::format_float(0.0));
            } else {
                elems.push(get_src_typed(
                    context, arena, sources, src_index, coord_type,
                ));
            }
        }
        let prefix = if int_coords { "i" } else { "" };
        format!("{prefix}vec{count}({})", elems.join(", "))
    } else {
        get_src_typed(context, arena, sources, src_index, coord_type)
    }
}

/// Get a source expression with type conversion, advancing `src_index`.
fn get_src_typed(
    context: &mut CodeGenContext<'_>,
    arena: &AstArena,
    sources: &[NodeId],
    src_index: &mut usize,
    target_type: AggregateType,
) -> String {
    let idx = *src_index;
    *src_index += 1;
    let node = sources[idx];
    if let Some(formatted) = type_conversion::try_format_constant(arena, node, target_type) {
        return formatted;
    }
    let raw = get_src(context, arena, node);
    let src_type = get_node_dest_type(context, arena, node);
    type_conversion::reinterpret_cast(arena, &raw, node, src_type, target_type)
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Source expression for a node (operand or recursive expression).
fn get_src(context: &mut CodeGenContext<'_>, arena: &AstArena, node: NodeId) -> String {
    match arena.get(node) {
        AstNodeData::Operand(_) => context.operand_manager.get_expression(arena, node),
        _ => get_expression(context, arena, node).unwrap_or_else(|| "0".to_owned()),
    }
}
