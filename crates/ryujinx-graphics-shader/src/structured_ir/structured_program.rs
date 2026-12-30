// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Converts the SSA IR into a structured AST.
//!
//! Entry point is [`make_structured_program`], which mirrors the C#
//! `StructuredProgram.MakeStructuredProgram` static method.

#![allow(
    clippy::missing_panics_doc,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_lines
)]

use crate::ir::{
    Instruction, IoVariable, IrFunction, IrNode, OperandType, StorageKind, TextureOperation,
};
use crate::structured_ir::ast_node::{AstArena, NodeId};
use crate::structured_ir::definitions::IoDefinition;
use crate::structured_ir::helper_functions_mask::HelperFunctionsMask;
use crate::structured_ir::instruction_info::InstructionInfo;
use crate::structured_ir::structured_program_context::StructuredProgramContext;
use crate::structured_ir::structured_program_info::StructuredProgramInfo;
use crate::structured_ir::{ast_optimizer, goto_elimination, phi_functions};
use crate::translation::aggregate_type::AggregateType;
use crate::translation::attribute_usage::AttributeUsage;
use crate::translation::resource_manager::ResourceManager;
use crate::translation::shader_definitions::ShaderDefinitions;
use crate::translation::target::TargetLanguage;

/// All function parameters use this type (matches C# `FuncParameterType = AggregateType.S32`).
const FUNC_PARAMETER_TYPE: AggregateType = AggregateType::S32;

// ---------------------------------------------------------------------------
// Public entry point
// ---------------------------------------------------------------------------

/// Converts a list of SSA IR functions into a [`StructuredProgramInfo`]
/// and the [`AstArena`] that owns every AST node.
///
/// Mirrors the C# `StructuredProgram.MakeStructuredProgram`.
pub fn make_structured_program(
    functions: &mut [IrFunction],
    attribute_usage: &AttributeUsage,
    definitions: ShaderDefinitions,
    resource_manager: &mut ResourceManager,
    target_language: TargetLanguage,
    debug_mode: bool,
) -> (StructuredProgramInfo, AstArena) {
    // Phase 1: Remove phi nodes (requires mutable blocks).
    for func in functions.iter_mut() {
        let mut next_local_id = max_local_id(&func.blocks);
        phi_functions::remove(&mut func.blocks, &mut next_local_id);
    }

    // Phase 2: Structure each function (requires only immutable block access).
    let mut ctx =
        StructuredProgramContext::new(attribute_usage, definitions, resource_manager, debug_mode);

    // Coerce &mut to & -- phi pass is done; no further mutation needed.
    let functions_ro: &[IrFunction] = functions;

    for func in functions_ro {
        let blocks_count = func.blocks.len();

        let return_type = match func.return_components {
            0 => AggregateType::VOID,
            1 => FUNC_PARAMETER_TYPE,
            2 => FUNC_PARAMETER_TYPE | AggregateType::VECTOR2,
            3 => FUNC_PARAMETER_TYPE | AggregateType::VECTOR3,
            _ => FUNC_PARAMETER_TYPE | AggregateType::VECTOR4,
        };

        let in_arguments = vec![FUNC_PARAMETER_TYPE; func.in_arguments_count as usize];
        let out_arguments = vec![FUNC_PARAMETER_TYPE; func.out_arguments_count as usize];

        ctx.enter_function(
            blocks_count,
            func.name.clone(),
            return_type,
            in_arguments,
            out_arguments,
        );

        for blk_idx in 0..func.blocks.len() {
            let block = &func.blocks[blk_idx];
            ctx.enter_block(block, &func.blocks);

            for op_idx in 0..func.blocks[blk_idx].operations.len() {
                let node = &func.blocks[blk_idx].operations[op_idx];
                if is_branch_node(node) {
                    if let Some(op) = node.as_operation() {
                        ctx.leave_block(block, op, &func.blocks);
                    }
                } else {
                    add_node_to_ast(&mut ctx, node, functions_ro);
                }
            }
        }

        let mut gotos = ctx.take_gotos();
        let current_function = ctx.current_function.as_mut().expect("function set");
        goto_elimination::eliminate(&mut ctx.arena, &mut gotos, &mut current_function.locals);
        ast_optimizer::optimize(
            &mut ctx.arena,
            current_function,
            ctx.debug_mode,
            target_language != TargetLanguage::Spirv,
        );
        ctx.leave_function();
    }

    (ctx.info, ctx.arena)
}

// ---------------------------------------------------------------------------
// IR-to-AST operation conversion
// ---------------------------------------------------------------------------

/// Converts a single non-branch IR node into one or more AST nodes and
/// appends them to the current block in `ctx`.
fn add_node_to_ast(
    ctx: &mut StructuredProgramContext<'_>,
    node: &IrNode,
    functions: &[IrFunction],
) {
    // Decompose by variant; texture ops provide extra fields via `tex_op`.
    let (op, tex_op): (&crate::ir::Operation, Option<&TextureOperation>) = match node {
        IrNode::Op(op) => (op, None),
        IrNode::TextureOp(t) => (&t.op, Some(t)),
        IrNode::Comment(c) => {
            let n = ctx.arena.alloc_comment(c.comment.clone());
            ctx.add_node(n);
            return;
        }
        IrNode::Phi(_) => return, // already removed by phi pass
    };

    let mut inst = op.inst;
    let storage_kind = op.storage_kind;

    // Track I/O definitions and constant-buffer usage.
    track_io_and_cb(ctx, op);

    let vector_dest = is_vector_dest_inst(inst)
        || (inst == Instruction::CALL
            && !op.sources.is_empty()
            && op.dests.len() > 1
            && functions[op.sources[0].value as usize].return_components > 1);
    let sources_count = op.sources.len();
    let out_dests_count = if !op.dests.is_empty() && !vector_dest {
        op.dests.len() - 1
    } else {
        0
    };

    // Build the sources vector (IR operands -> AST nodes).
    // Both SPIR-V and GLSL pass `in_arguments` by value, so no scratch
    // `arg_temp` locals are needed for call inputs (out-arguments are locals).
    let mut sources = vec![NodeId::INVALID; sources_count + out_dests_count];
    for i in 0..op.sources.len() {
        sources[i] = ctx.get_operand_or_cb_load(op.sources[i]);
    }

    // Append out-destination operands after the regular sources.
    for i in 0..out_dests_count {
        let oper = ctx.get_operand(op.dests[1 + i]);
        let var_type = InstructionInfo::get_src_var_type(inst, sources_count + i);
        ctx.arena.operand_mut(oper).var_type = var_type;
        sources[sources_count + i] = oper;
    }

    // -----------------------------------------------------------------------
    // Vector-destination case (TextureSample / ImageLoad / vector-return Call)
    // -----------------------------------------------------------------------
    let components_count = if inst == Instruction::CALL {
        op.dests.len()
    } else {
        op.index.count_ones() as usize
    };

    if vector_dest && components_count > 1 {
        let mut dest_type = InstructionInfo::get_dest_var_type(inst);

        let source = if let Some(t) = tex_op {
            if t.op.inst == Instruction::IMAGE_LOAD {
                dest_type = AggregateType::from(t.format.component_type());
            }
            ctx.arena.alloc_texture_operation(
                inst,
                t.sampler_type,
                t.format,
                t.flags,
                t.set,
                t.binding,
                t.sampler_set,
                t.sampler_binding,
                op.index,
                sources.clone(),
                sources_count,
            )
        } else {
            ctx.arena.alloc_operation(
                inst,
                storage_kind,
                op.force_precise,
                op.index,
                sources.clone(),
                sources_count,
            )
        };

        let dest_elem_type = dest_type;
        dest_type |= match components_count {
            2 => AggregateType::VECTOR2,
            3 => AggregateType::VECTOR3,
            _ => AggregateType::VECTOR4,
        };

        let dest_vec = ctx.new_temp(dest_type);
        let asg = ctx.arena.alloc_assignment(dest_vec, source);
        ctx.add_node(asg);

        for (i, &op_dest) in op.dests.iter().enumerate() {
            if op_dest.op_type == OperandType::Undefined {
                continue;
            }
            let dest = ctx.get_operand(op_dest);
            let idx = ctx.arena.alloc_operand(OperandType::Constant, i as i32);
            ctx.arena.operand_mut(dest).var_type = dest_elem_type;
            let v_ext = ctx.arena.alloc_operation(
                Instruction::VECTOR_EXTRACT,
                StorageKind::None,
                false,
                0,
                vec![dest_vec, idx],
                2,
            );
            let asg2 = ctx.arena.alloc_assignment(dest, v_ext);
            ctx.add_node(asg2);
        }
        update_helper_mask(ctx, op.inst);
        return;
    }

    // -----------------------------------------------------------------------
    // Single-destination case
    // -----------------------------------------------------------------------
    // Void subroutine `CALL` instructions place `Operand::undefined()` at
    // `dests[0]` when out-arguments occupy `dests[1..]`; skip assignment and
    // emit the bare call operation below.
    if let Some(&dest_operand) = op
        .dests
        .first()
        .filter(|d| d.op_type != OperandType::Undefined)
    {
        let dest = ctx.get_operand(dest_operand);

        // Promote bitwise ops to logical when all sources are bool.
        if is_bitwise_inst(inst) && all_sources_bool(&ctx.arena, &sources) {
            inst = bitwise_to_logical(inst);
        }

        let is_cond_sel = inst == Instruction::CONDITIONAL_SELECT;
        let is_copy = inst == Instruction::COPY;

        if is_cond_sel || is_copy {
            // For ConditionalSelect, infer FP32/FP64 when its value operands
            // already carry that type (avoiding S32<->FP32 bitcast churn);
            // otherwise fall back to S32 (matching C# fallback).
            let var_type = if is_cond_sel && sources.len() >= 3 {
                infer_select_var_type(&ctx.arena, sources[1], sources[2])
            } else {
                AggregateType::S32
            };
            if is_cond_sel && var_type == AggregateType::FP32 {
                inst |= Instruction::FP32;
            } else if is_cond_sel && var_type == AggregateType::FP64 {
                inst |= Instruction::FP64;
            }
            ctx.arena.operand_mut(dest).var_type = var_type;
        } else {
            ctx.arena.operand_mut(dest).var_type = InstructionInfo::get_dest_var_type(inst);
        }

        let source = if let Some(t) = tex_op {
            if t.op.inst == Instruction::IMAGE_LOAD {
                ctx.arena.operand_mut(dest).var_type =
                    AggregateType::from(t.format.component_type());
            }
            ctx.arena.alloc_texture_operation(
                inst,
                t.sampler_type,
                t.format,
                t.flags,
                t.set,
                t.binding,
                t.sampler_set,
                t.sampler_binding,
                op.index,
                sources,
                sources_count,
            )
        } else if !is_copy {
            ctx.arena.alloc_operation(
                inst,
                storage_kind,
                op.force_precise,
                op.index,
                sources,
                sources_count,
            )
        } else {
            sources[0]
        };

        let asg = ctx.arena.alloc_assignment(dest, source);
        ctx.add_node(asg);
        update_helper_mask(ctx, op.inst);
        return;
    }

    // -----------------------------------------------------------------------
    // No-destination case
    // -----------------------------------------------------------------------
    if let Some(t) = tex_op {
        let node = ctx.arena.alloc_texture_operation(
            inst,
            t.sampler_type,
            t.format,
            t.flags,
            t.set,
            t.binding,
            t.sampler_set,
            t.sampler_binding,
            op.index,
            sources,
            sources_count,
        );
        ctx.add_node(node);
    } else {
        let node = ctx.arena.alloc_operation(
            inst,
            storage_kind,
            op.force_precise,
            op.index,
            sources,
            sources_count,
        );
        ctx.add_node(node);
    }
    update_helper_mask(ctx, op.inst);
}

// ---------------------------------------------------------------------------
// I/O tracking
// ---------------------------------------------------------------------------

fn track_io_and_cb(ctx: &mut StructuredProgramContext<'_>, op: &crate::ir::Operation) {
    let inst = op.inst;
    let storage_kind = op.storage_kind;

    if inst == Instruction::LOAD || inst == Instruction::STORE {
        if storage_kind.is_input_or_output() {
            let io_variable = IoVariable::from_i32(op.sources[0].value).expect("valid IoVariable");
            let is_output = storage_kind.is_output();
            let mut location = 0i32;
            let mut component = 0i32;

            if ctx
                .definitions
                .has_per_location_input_or_output(io_variable, is_output)
            {
                location = op.sources[1].value;

                if op.sources.len() > 2
                    && op.sources[2].op_type == OperandType::Constant
                    && ctx.definitions.has_per_location_input_or_output_component(
                        io_variable,
                        location,
                        op.sources[2].value,
                        is_output,
                    )
                {
                    component = op.sources[2].value;
                }
            }

            ctx.info.io_definitions.insert(IoDefinition::new(
                storage_kind,
                io_variable,
                location,
                component,
            ));
        } else if storage_kind == StorageKind::ConstantBuffer
            && op.sources[0].op_type == OperandType::Constant
        {
            ctx.resource_manager
                .set_used_constant_buffer_binding(op.sources[0].value);
        }
    }
}

// ---------------------------------------------------------------------------
// Helper function mask updates
// ---------------------------------------------------------------------------

fn update_helper_mask(ctx: &mut StructuredProgramContext<'_>, inst: Instruction) {
    let mask = match inst {
        Instruction::MULTIPLY_HIGH_S32 => HelperFunctionsMask::MULTIPLY_HIGH_S32,
        Instruction::MULTIPLY_HIGH_U32 => HelperFunctionsMask::MULTIPLY_HIGH_U32,
        Instruction::SWIZZLE_ADD => HelperFunctionsMask::SWIZZLE_ADD,
        Instruction::FSI_BEGIN | Instruction::FSI_END => HelperFunctionsMask::FSI,
        _ => return,
    };
    ctx.info.helper_functions_mask |= mask;
}

// ---------------------------------------------------------------------------
// Instruction classification helpers
// ---------------------------------------------------------------------------

fn is_branch_node(node: &IrNode) -> bool {
    node.inst().is_some_and(is_branch_inst)
}

fn is_branch_inst(inst: Instruction) -> bool {
    inst == Instruction::BRANCH
        || inst == Instruction::BRANCH_IF_FALSE
        || inst == Instruction::BRANCH_IF_TRUE
}

fn is_vector_dest_inst(inst: Instruction) -> bool {
    inst == Instruction::IMAGE_LOAD || inst == Instruction::TEXTURE_SAMPLE
}

fn is_bitwise_inst(inst: Instruction) -> bool {
    inst == Instruction::BITWISE_AND
        || inst == Instruction::BITWISE_EXCLUSIVE_OR
        || inst == Instruction::BITWISE_NOT
        || inst == Instruction::BITWISE_OR
}

fn bitwise_to_logical(inst: Instruction) -> Instruction {
    if inst == Instruction::BITWISE_AND {
        Instruction::LOGICAL_AND
    } else if inst == Instruction::BITWISE_EXCLUSIVE_OR {
        Instruction::LOGICAL_EXCLUSIVE_OR
    } else if inst == Instruction::BITWISE_NOT {
        Instruction::LOGICAL_NOT
    } else {
        Instruction::LOGICAL_OR
    }
}

fn infer_select_var_type(arena: &AstArena, t_node: NodeId, f_node: NodeId) -> AggregateType {
    let node_ty = |id: NodeId| -> Option<AggregateType> {
        match arena.get(id) {
            crate::structured_ir::AstNodeData::Operand(o) => match o.op_type {
                OperandType::LocalVariable => Some(o.var_type),
                _ => None,
            },
            crate::structured_ir::AstNodeData::Operation { inst, .. } => {
                Some(InstructionInfo::get_dest_var_type(*inst))
            }
            _ => None,
        }
    };
    let is_const_or_undef = |id: NodeId| -> bool {
        matches!(
            arena.get(id),
            crate::structured_ir::AstNodeData::Operand(o)
                if matches!(o.op_type, OperandType::Constant | OperandType::Undefined)
        )
    };
    match (node_ty(t_node), node_ty(f_node)) {
        (Some(AggregateType::FP32), Some(AggregateType::FP32)) => AggregateType::FP32,
        (Some(AggregateType::FP32), None) if is_const_or_undef(f_node) => AggregateType::FP32,
        (None, Some(AggregateType::FP32)) if is_const_or_undef(t_node) => AggregateType::FP32,
        (Some(AggregateType::FP64), Some(AggregateType::FP64)) => AggregateType::FP64,
        _ => AggregateType::S32,
    }
}

fn all_sources_bool(arena: &AstArena, sources: &[NodeId]) -> bool {
    sources.iter().all(|&s| {
        if let crate::structured_ir::AstNodeData::Operand(o) = arena.get(s) {
            o.var_type == AggregateType::BOOL
        } else {
            false
        }
    })
}

// ---------------------------------------------------------------------------
// Local-variable scanning (for phi pass)
// ---------------------------------------------------------------------------

fn max_local_id(blocks: &[crate::ir::BasicBlock]) -> i32 {
    blocks
        .iter()
        .flat_map(|b| b.operations.iter())
        .filter_map(|n| match n {
            IrNode::Op(op) => op
                .sources
                .iter()
                .chain(op.dests.iter())
                .filter(|o| o.op_type == OperandType::LocalVariable)
                .map(|o| o.value)
                .max(),
            IrNode::TextureOp(tex) => tex
                .op
                .sources
                .iter()
                .chain(tex.op.dests.iter())
                .filter(|o| o.op_type == OperandType::LocalVariable)
                .map(|o| o.value)
                .max(),
            IrNode::Phi(phi) => (0..phi.sources_count())
                .map(|i| *phi.source(i))
                .chain(phi.dest)
                .filter(|o| o.op_type == OperandType::LocalVariable)
                .map(|o| o.value)
                .max(),
            IrNode::Comment(_) => None,
        })
        .max()
        .map_or(0, |m| m + 1)
}
