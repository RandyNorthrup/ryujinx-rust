// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! SPIR-V instruction generation.
//!
//! Translates AST operations into SPIR-V instructions via the code gen context.
//!
//! Each instruction opcode maps to a handler function. Generic helpers
//! (`gen_unary`, `gen_binary`, etc.) cover the common FP64/FP32/S32 dispatch
//! pattern used by most arithmetic and comparison instructions.

#![allow(
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::cognitive_complexity,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::items_after_statements
)]

use spv_generator::{Module, Operand, Word, spirv};

use crate::descriptors::SetBindingPair;
use crate::enums::SamplerType;
use crate::ir::{Instruction, IoVariable, OperandType, StorageKind, TextureFlags};
use crate::structured_ir::ast_node::{AstBlockType, AstNodeData, AstTextureOperationData, NodeId};
use crate::structured_ir::definitions::IoDefinition;
use crate::translation::aggregate_type::AggregateType;
use crate::translation::emitter_context::Half2Flags;

use super::bda::{self, BdaAccess, BdaGlobalKind};
use super::context::{CodeGenContext, FloatRange};
use super::io_map;
use super::operation_result::OperationResult;
use super::types::SamplerDeclaration;

// ---------------------------------------------------------------------------
// Default memory semantics for barriers/atomics
// ---------------------------------------------------------------------------

const DEFAULT_MEMORY_SEMANTICS: u32 = spirv::MemorySemantics::IMAGE_MEMORY.bits()
    | spirv::MemorySemantics::UNIFORM_MEMORY.bits()
    | spirv::MemorySemantics::ACQUIRE_RELEASE.bits();

/// Returns Vulkan-valid memory barrier semantics for `stage`.
///
/// Omits `AtomicCounterMemory` (requires OpenGL-only `AtomicStorage`
/// capability) and only includes `WorkgroupMemory` in `Compute` stages
/// (`VUID-StandaloneSpirv-OpMemoryBarrier-04732`).
const fn memory_barrier_semantics(stage: crate::enums::ShaderStage) -> u32 {
    if matches!(stage, crate::enums::ShaderStage::Compute) {
        DEFAULT_MEMORY_SEMANTICS | spirv::MemorySemantics::WORKGROUP_MEMORY.bits()
    } else {
        DEFAULT_MEMORY_SEMANTICS
    }
}

// ---------------------------------------------------------------------------
// Public entry point
// ---------------------------------------------------------------------------

/// Generate the SPIR-V instruction(s) for an AST operation node.
///
/// # Panics
///
/// Panics on unhandled opcodes (indicates a missing instruction handler).
pub fn generate(context: &mut CodeGenContext<'_>, node: NodeId) -> OperationResult {
    let data = context.arena.get(node).clone();
    match &data {
        AstNodeData::Operation {
            inst,
            sources,
            sources_count,
            storage_kind,
            force_precise,
            index,
        } => {
            if inst.opcode() == Instruction::BARRIER.opcode() {
                return gen_barrier(context, node);
            }
            if inst.opcode() == Instruction::SUBGROUP_BARRIER.opcode() {
                return gen_subgroup_barrier(context, node);
            }
            if inst.opcode() == Instruction::CALL.opcode() {
                return gen_call(context, node, sources);
            }
            dispatch(
                context,
                *inst,
                sources,
                *sources_count,
                *storage_kind,
                *force_precise,
                *index,
                None,
            )
        }
        AstNodeData::TextureOperation {
            inst,
            sources,
            sources_count,
            storage_kind,
            force_precise,
            index,
            tex_data,
        } => dispatch(
            context,
            *inst,
            sources,
            *sources_count,
            *storage_kind,
            *force_precise,
            *index,
            Some(tex_data),
        ),
        _ => OperationResult::INVALID,
    }
}

// ---------------------------------------------------------------------------
// Function pointer type aliases
// ---------------------------------------------------------------------------

type UnaryFn = fn(&mut Module, Word, Word) -> Result<Word, spv_generator::dr::Error>;
type BinaryFn = fn(&mut Module, Word, Word, Word) -> Result<Word, spv_generator::dr::Error>;
type TernaryFn = fn(&mut Module, Word, Word, Word, Word) -> Result<Word, spv_generator::dr::Error>;
type AtomicFn =
    fn(&mut Module, Word, Word, Word, Word, Word) -> Result<Word, spv_generator::dr::Error>;

// ---------------------------------------------------------------------------
// Main dispatch table
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn dispatch(
    ctx: &mut CodeGenContext<'_>,
    inst: Instruction,
    sources: &[NodeId],
    sources_count: usize,
    storage_kind: StorageKind,
    force_precise: bool,
    index: i32,
    tex_data: Option<&AstTextureOperationData>,
) -> OperationResult {
    let op = inst.opcode();

    if op == Instruction::ABSOLUTE.opcode() {
        gen_unary(ctx, inst, sources, Module::glsl_f_abs, Module::glsl_s_abs)
    } else if op == Instruction::ADD.opcode() {
        gen_binary(
            ctx,
            inst,
            sources,
            force_precise,
            Module::f_add,
            Module::i_add,
        )
    } else if op == Instruction::ATOMIC_ADD.opcode() {
        gen_atomic_mem(
            ctx,
            inst,
            sources,
            sources_count,
            storage_kind,
            index,
            Module::atomic_i_add,
        )
    } else if op == Instruction::ATOMIC_AND.opcode() {
        gen_atomic_mem(
            ctx,
            inst,
            sources,
            sources_count,
            storage_kind,
            index,
            Module::atomic_and,
        )
    } else if op == Instruction::ATOMIC_COMPARE_AND_SWAP.opcode() {
        gen_atomic_mem_cas(ctx, inst, sources, sources_count, storage_kind, index)
    } else if op == Instruction::ATOMIC_MIN_S32.opcode() {
        gen_atomic_mem(
            ctx,
            inst,
            sources,
            sources_count,
            storage_kind,
            index,
            Module::atomic_s_min,
        )
    } else if op == Instruction::ATOMIC_MIN_U32.opcode() {
        gen_atomic_mem(
            ctx,
            inst,
            sources,
            sources_count,
            storage_kind,
            index,
            Module::atomic_u_min,
        )
    } else if op == Instruction::ATOMIC_MAX_S32.opcode() {
        gen_atomic_mem(
            ctx,
            inst,
            sources,
            sources_count,
            storage_kind,
            index,
            Module::atomic_s_max,
        )
    } else if op == Instruction::ATOMIC_MAX_U32.opcode() {
        gen_atomic_mem(
            ctx,
            inst,
            sources,
            sources_count,
            storage_kind,
            index,
            Module::atomic_u_max,
        )
    } else if op == Instruction::ATOMIC_OR.opcode() {
        gen_atomic_mem(
            ctx,
            inst,
            sources,
            sources_count,
            storage_kind,
            index,
            Module::atomic_or,
        )
    } else if op == Instruction::ATOMIC_SWAP.opcode() {
        gen_atomic_mem(
            ctx,
            inst,
            sources,
            sources_count,
            storage_kind,
            index,
            Module::atomic_exchange,
        )
    } else if op == Instruction::ATOMIC_XOR.opcode() {
        gen_atomic_mem(
            ctx,
            inst,
            sources,
            sources_count,
            storage_kind,
            index,
            Module::atomic_xor,
        )
    } else if op == Instruction::BALLOT.opcode() {
        gen_ballot(ctx, sources, index)
    } else if op == Instruction::BARRIER.opcode() {
        gen_barrier(ctx, NodeId::INVALID)
    } else if op == Instruction::SUBGROUP_BARRIER.opcode() {
        gen_subgroup_barrier(ctx, NodeId::INVALID)
    } else if op == Instruction::BIT_COUNT.opcode() {
        gen_unary_s32(ctx, sources, Module::bit_count)
    } else if op == Instruction::BITFIELD_EXTRACT_S32.opcode() {
        gen_bitfield_extract_s32(ctx, sources)
    } else if op == Instruction::BITFIELD_EXTRACT_U32.opcode() {
        gen_ternary_u32(ctx, sources, Module::bit_field_u_extract)
    } else if op == Instruction::BITFIELD_INSERT.opcode() {
        gen_bitfield_insert(ctx, sources)
    } else if op == Instruction::BITFIELD_REVERSE.opcode() {
        gen_unary_s32(ctx, sources, Module::bit_reverse)
    } else if op == Instruction::BITWISE_AND.opcode() {
        gen_binary_s32(ctx, sources, Module::bitwise_and)
    } else if op == Instruction::BITWISE_EXCLUSIVE_OR.opcode() {
        gen_binary_s32(ctx, sources, Module::bitwise_xor)
    } else if op == Instruction::BITWISE_NOT.opcode() {
        gen_unary_s32(ctx, sources, Module::not)
    } else if op == Instruction::BITWISE_OR.opcode() {
        gen_binary_s32(ctx, sources, Module::bitwise_or)
    } else if op == Instruction::CALL.opcode() {
        gen_call(ctx, NodeId::INVALID, sources)
    } else if op == Instruction::CEILING.opcode() {
        gen_unary_fp(ctx, inst, sources, Module::glsl_ceil)
    } else if op == Instruction::CLAMP.opcode() {
        gen_clamp(ctx, inst, sources, force_precise)
    } else if op == Instruction::CLAMP_U32.opcode() {
        gen_clamp_u32(ctx, sources)
    } else if op == Instruction::COMMENT.opcode() {
        OperationResult::INVALID
    } else if op == Instruction::COMPARE_EQUAL.opcode() {
        gen_compare(ctx, inst, sources, Module::f_ord_equal, Module::i_equal)
    } else if op == Instruction::COMPARE_GREATER.opcode() {
        gen_compare(
            ctx,
            inst,
            sources,
            Module::f_ord_greater_than,
            Module::s_greater_than,
        )
    } else if op == Instruction::COMPARE_GREATER_OR_EQUAL.opcode() {
        gen_compare(
            ctx,
            inst,
            sources,
            Module::f_ord_greater_than_equal,
            Module::s_greater_than_equal,
        )
    } else if op == Instruction::COMPARE_GREATER_OR_EQUAL_U32.opcode() {
        gen_compare_u32(ctx, sources, Module::u_greater_than_equal)
    } else if op == Instruction::COMPARE_GREATER_U32.opcode() {
        gen_compare_u32(ctx, sources, Module::u_greater_than)
    } else if op == Instruction::COMPARE_LESS.opcode() {
        gen_compare(
            ctx,
            inst,
            sources,
            Module::f_ord_less_than,
            Module::s_less_than,
        )
    } else if op == Instruction::COMPARE_LESS_OR_EQUAL.opcode() {
        gen_compare(
            ctx,
            inst,
            sources,
            Module::f_ord_less_than_equal,
            Module::s_less_than_equal,
        )
    } else if op == Instruction::COMPARE_LESS_OR_EQUAL_U32.opcode() {
        gen_compare_u32(ctx, sources, Module::u_less_than_equal)
    } else if op == Instruction::COMPARE_LESS_U32.opcode() {
        gen_compare_u32(ctx, sources, Module::u_less_than)
    } else if op == Instruction::COMPARE_NOT_EQUAL.opcode() {
        gen_compare(
            ctx,
            inst,
            sources,
            Module::f_ord_not_equal,
            Module::i_not_equal,
        )
    } else if op == Instruction::CONDITIONAL_SELECT.opcode() {
        gen_conditional_select(ctx, inst, sources)
    } else if op == Instruction::CONVERT_FP32_TO_FP64.opcode() {
        let s = ctx.get_fp32(sources[0]);
        let rt = ctx.type_fp64();
        OperationResult::new(
            AggregateType::FP64,
            ctx.module.f_convert(rt, s).expect("f_convert"),
        )
    } else if op == Instruction::CONVERT_FP32_TO_S32.opcode() {
        let s = ctx.get_fp32(sources[0]);
        let rt = ctx.type_s32();
        OperationResult::new(
            AggregateType::S32,
            ctx.module.convert_f_to_s(rt, s).expect("convert"),
        )
    } else if op == Instruction::CONVERT_FP32_TO_U32.opcode() {
        let s = ctx.get_fp32(sources[0]);
        let rt = ctx.type_u32();
        OperationResult::new(
            AggregateType::U32,
            ctx.module.convert_f_to_u(rt, s).expect("convert"),
        )
    } else if op == Instruction::CONVERT_FP64_TO_FP32.opcode() {
        let s = ctx.get_fp64(sources[0]);
        let rt = ctx.type_fp32();
        OperationResult::new(
            AggregateType::FP32,
            ctx.module.f_convert(rt, s).expect("f_convert"),
        )
    } else if op == Instruction::CONVERT_FP64_TO_S32.opcode() {
        let s = ctx.get_fp64(sources[0]);
        let rt = ctx.type_s32();
        OperationResult::new(
            AggregateType::S32,
            ctx.module.convert_f_to_s(rt, s).expect("convert"),
        )
    } else if op == Instruction::CONVERT_FP64_TO_U32.opcode() {
        let s = ctx.get_fp64(sources[0]);
        let rt = ctx.type_u32();
        OperationResult::new(
            AggregateType::U32,
            ctx.module.convert_f_to_u(rt, s).expect("convert"),
        )
    } else if op == Instruction::CONVERT_S32_TO_FP32.opcode() {
        let s = ctx.get_s32(sources[0]);
        let rt = ctx.type_fp32();
        OperationResult::new(
            AggregateType::FP32,
            ctx.module.convert_s_to_f(rt, s).expect("convert"),
        )
    } else if op == Instruction::CONVERT_S32_TO_FP64.opcode() {
        let s = ctx.get_s32(sources[0]);
        let rt = ctx.type_fp64();
        OperationResult::new(
            AggregateType::FP64,
            ctx.module.convert_s_to_f(rt, s).expect("convert"),
        )
    } else if op == Instruction::CONVERT_U32_TO_FP32.opcode() {
        let s = ctx.get_u32(sources[0]);
        let rt = ctx.type_fp32();
        OperationResult::new(
            AggregateType::FP32,
            ctx.module.convert_u_to_f(rt, s).expect("convert"),
        )
    } else if op == Instruction::CONVERT_U32_TO_FP64.opcode() {
        let s = ctx.get_u32(sources[0]);
        let rt = ctx.type_fp64();
        OperationResult::new(
            AggregateType::FP64,
            ctx.module.convert_u_to_f(rt, s).expect("convert"),
        )
    } else if op == Instruction::COSINE.opcode() {
        gen_unary_fp(ctx, inst, sources, Module::glsl_cos)
    } else if op == Instruction::DDX.opcode() {
        gen_unary_fp32(ctx, sources, Module::d_pdx)
    } else if op == Instruction::DDY.opcode() {
        gen_unary_fp32(ctx, sources, Module::d_pdy)
    } else if op == Instruction::DISCARD.opcode() {
        gen_discard(ctx)
    } else if op == Instruction::DEMOTE.opcode() {
        ctx.module.demote_to_helper_invocation().expect("demote");
        OperationResult::INVALID
    } else if op == Instruction::DIVIDE.opcode() {
        gen_binary(
            ctx,
            inst,
            sources,
            force_precise,
            Module::f_div,
            Module::s_div,
        )
    } else if op == Instruction::EMIT_VERTEX.opcode() {
        ctx.module.emit_vertex().expect("emit_vertex");
        OperationResult::INVALID
    } else if op == Instruction::END_PRIMITIVE.opcode() {
        ctx.module.end_primitive().expect("end_primitive");
        OperationResult::INVALID
    } else if op == Instruction::EXPONENT_B2.opcode() {
        gen_unary_fp(ctx, inst, sources, Module::glsl_exp2)
    } else if op == Instruction::FSI_BEGIN.opcode() {
        if ctx.definitions.stage == crate::enums::ShaderStage::Fragment
            && ctx.host_capabilities.supports_fragment_shader_interlock
        {
            ctx.module
                .begin_invocation_interlock_ext()
                .expect("fsi_begin");
        }
        OperationResult::INVALID
    } else if op == Instruction::FSI_END.opcode() {
        if ctx.definitions.stage == crate::enums::ShaderStage::Fragment
            && ctx.host_capabilities.supports_fragment_shader_interlock
        {
            ctx.module.end_invocation_interlock_ext().expect("fsi_end");
        }
        OperationResult::INVALID
    } else if op == Instruction::FIND_LSB.opcode() {
        let s = ctx.get_u32(sources[0]);
        let rt = ctx.type_u32();
        OperationResult::new(
            AggregateType::U32,
            ctx.module.glsl_find_i_lsb(rt, s).expect("lsb"),
        )
    } else if op == Instruction::FIND_MSB_S32.opcode() {
        let s = ctx.get_s32(sources[0]);
        let rt = ctx.type_u32();
        OperationResult::new(
            AggregateType::U32,
            ctx.module.glsl_find_s_msb(rt, s).expect("msb"),
        )
    } else if op == Instruction::FIND_MSB_U32.opcode() {
        let s = ctx.get_u32(sources[0]);
        let rt = ctx.type_u32();
        OperationResult::new(
            AggregateType::U32,
            ctx.module.glsl_find_u_msb(rt, s).expect("msb"),
        )
    } else if op == Instruction::FLOOR.opcode() {
        gen_unary_fp(ctx, inst, sources, Module::glsl_floor)
    } else if op == Instruction::FUSED_MULTIPLY_ADD.opcode() {
        // `GLSL.std.450 Fma` is already a single-rounding fused multiply-add;
        // when `reduced_precision` is true, skipping `NoContraction` lets host
        // compilers fold `.sat`/sign modifiers and schedule FMA freely. When
        // full precision is required (e.g. compute-emulated mesh/geometry
        // stages), keep `NoContraction` so drivers cannot split or reassociate
        // FMA differently between Z-prepass and color pass.
        if ctx.host_capabilities.reduced_precision {
            gen_ternary_fp_unconstrained(ctx, inst, sources, Module::glsl_fma)
        } else {
            gen_ternary_fp(ctx, inst, sources, false, Module::glsl_fma)
        }
    } else if op == Instruction::HALF2_ADD.opcode() {
        gen_half2(ctx, sources, force_precise, |module, ty, v| {
            module.f_add(ty, v[0], v[1])
        })
    } else if op == Instruction::HALF2_MUL.opcode() {
        gen_half2(ctx, sources, force_precise, |module, ty, v| {
            module.f_mul(ty, v[0], v[1])
        })
    } else if op == Instruction::HALF2_FMA.opcode() {
        // `NoContraction` follows the same rule as for `FUSED_MULTIPLY_ADD`.
        gen_half2(ctx, sources, false, |module, ty, v| {
            module.glsl_fma(ty, v[0], v[1], v[2])
        })
    } else if op == Instruction::GROUP_MEMORY_BARRIER.opcode() {
        let u32_ty = ctx.type_u32();
        let scope_val = if ctx.definitions.stage == crate::enums::ShaderStage::Compute {
            spirv::Scope::Workgroup as u32
        } else {
            spirv::Scope::Device as u32
        };
        let scope = ctx.module.constant_bit32(u32_ty, scope_val);
        let sem = ctx
            .module
            .constant_bit32(u32_ty, memory_barrier_semantics(ctx.definitions.stage));
        ctx.module
            .memory_barrier(scope, sem)
            .expect("memory_barrier");
        OperationResult::INVALID
    } else if op == Instruction::IMAGE_ATOMIC.opcode() {
        gen_image_atomic(ctx, sources, sources_count, tex_data.expect("tex_data"))
    } else if op == Instruction::IMAGE_LOAD.opcode() {
        gen_image_load(ctx, sources, index, tex_data.expect("tex_data"))
    } else if op == Instruction::IMAGE_STORE.opcode() {
        gen_image_store(ctx, sources, sources_count, tex_data.expect("tex_data"))
    } else if op == Instruction::IS_NAN.opcode() {
        gen_is_nan(ctx, inst, sources)
    } else if op == Instruction::LOAD.opcode() {
        gen_load_or_store(ctx, inst, sources, sources_count, storage_kind, false)
    } else if op == Instruction::LOD.opcode() {
        gen_lod(ctx, sources, index, tex_data.expect("tex_data"))
    } else if op == Instruction::LOGARITHM_B2.opcode() {
        gen_unary_fp(ctx, inst, sources, Module::glsl_log2)
    } else if op == Instruction::LOGICAL_AND.opcode() {
        gen_binary_bool(ctx, sources, Module::logical_and)
    } else if op == Instruction::LOGICAL_EXCLUSIVE_OR.opcode() {
        gen_binary_bool(ctx, sources, Module::logical_not_equal)
    } else if op == Instruction::LOGICAL_NOT.opcode() {
        let a = ctx.get(AggregateType::BOOL, sources[0]);
        OperationResult::new(AggregateType::BOOL, ctx.emit_logical_not(a))
    } else if op == Instruction::LOGICAL_OR.opcode() {
        gen_binary_bool(ctx, sources, Module::logical_or)
    } else if op == Instruction::LOOP_BREAK.opcode() {
        gen_loop_break(ctx)
    } else if op == Instruction::LOOP_CONTINUE.opcode() {
        gen_loop_continue(ctx)
    } else if op == Instruction::MAXIMUM.opcode() {
        gen_binary_unconstrained(ctx, inst, sources, Module::glsl_n_max, Module::glsl_s_max)
    } else if op == Instruction::MAXIMUM_U32.opcode() {
        gen_binary_u32(ctx, sources, Module::glsl_u_max)
    } else if op == Instruction::MEMORY_BARRIER.opcode() {
        let u32_ty = ctx.type_u32();
        let scope = ctx
            .module
            .constant_bit32(u32_ty, spirv::Scope::Device as u32);
        let sem = ctx
            .module
            .constant_bit32(u32_ty, memory_barrier_semantics(ctx.definitions.stage));
        ctx.module
            .memory_barrier(scope, sem)
            .expect("memory_barrier");
        OperationResult::INVALID
    } else if op == Instruction::MINIMUM.opcode() {
        gen_binary_unconstrained(ctx, inst, sources, Module::glsl_n_min, Module::glsl_s_min)
    } else if op == Instruction::MINIMUM_U32.opcode() {
        gen_binary_u32(ctx, sources, Module::glsl_u_min)
    } else if op == Instruction::MODULO.opcode() {
        gen_binary_fp(ctx, inst, sources, force_precise, Module::f_mod)
    } else if op == Instruction::MULTIPLY.opcode() {
        gen_binary(
            ctx,
            inst,
            sources,
            force_precise,
            Module::f_mul,
            Module::i_mul,
        )
    } else if op == Instruction::MULTIPLY_HIGH_S32.opcode() {
        gen_multiply_high_s32(ctx, sources)
    } else if op == Instruction::MULTIPLY_HIGH_U32.opcode() {
        gen_multiply_high_u32(ctx, sources)
    } else if op == Instruction::NEGATE.opcode() {
        gen_unary(ctx, inst, sources, Module::f_negate, Module::s_negate)
    } else if op == Instruction::PACK_DOUBLE_2X32.opcode() {
        gen_pack_double2x32(ctx, sources)
    } else if op == Instruction::PACK_HALF_2X16.opcode() {
        gen_pack_half2x16(ctx, sources)
    } else if op == Instruction::RECIPROCAL_SQUARE_ROOT.opcode() {
        gen_unary_fp(ctx, inst, sources, Module::glsl_inverse_sqrt)
    } else if op == Instruction::RETURN.opcode() {
        gen_return(ctx, sources, sources_count)
    } else if op == Instruction::ROUND.opcode() {
        gen_unary_fp(ctx, inst, sources, Module::glsl_round_even)
    } else if op == Instruction::SHIFT_LEFT.opcode() {
        gen_binary_s32(ctx, sources, Module::shift_left_logical)
    } else if op == Instruction::SHIFT_RIGHT_S32.opcode() {
        gen_binary_s32(ctx, sources, Module::shift_right_arithmetic)
    } else if op == Instruction::SHIFT_RIGHT_U32.opcode() {
        gen_binary_s32(ctx, sources, Module::shift_right_logical)
    } else if op == Instruction::SHUFFLE.opcode() {
        let is_const_lane = matches!(
            ctx.arena.get(sources[1]),
            AstNodeData::Operand(o) if o.op_type == OperandType::Constant
        );
        if is_const_lane {
            gen_shuffle(ctx, sources, Module::group_non_uniform_broadcast)
        } else {
            gen_shuffle(ctx, sources, Module::group_non_uniform_shuffle)
        }
    } else if op == Instruction::SHUFFLE_DOWN.opcode() {
        gen_shuffle(ctx, sources, Module::group_non_uniform_shuffle_down)
    } else if op == Instruction::SHUFFLE_UP.opcode() {
        gen_shuffle(ctx, sources, Module::group_non_uniform_shuffle_up)
    } else if op == Instruction::SHUFFLE_XOR.opcode() {
        gen_shuffle(ctx, sources, Module::group_non_uniform_shuffle_xor)
    } else if op == Instruction::SHUFFLE_QUAD_BROADCAST.opcode() {
        gen_shuffle(ctx, sources, Module::group_non_uniform_quad_broadcast)
    } else if op == Instruction::SHUFFLE_QUAD_SWAP.opcode() {
        gen_shuffle(ctx, sources, Module::group_non_uniform_quad_swap)
    } else if op == Instruction::SINE.opcode() {
        gen_unary_fp(ctx, inst, sources, Module::glsl_sin)
    } else if op == Instruction::SQUARE_ROOT.opcode() {
        gen_unary_fp(ctx, inst, sources, Module::glsl_sqrt)
    } else if op == Instruction::STORE.opcode() {
        gen_load_or_store(ctx, inst, sources, sources_count, storage_kind, true)
    } else if op == Instruction::SUBGROUP_REDUCE.opcode() {
        gen_subgroup_reduce(ctx, sources, index)
    } else if op == Instruction::SUBTRACT.opcode() {
        gen_binary(
            ctx,
            inst,
            sources,
            force_precise,
            Module::f_sub,
            Module::i_sub,
        )
    } else if op == Instruction::SWIZZLE_ADD.opcode() {
        gen_swizzle_add(ctx, sources)
    } else if op == Instruction::TEXTURE_SAMPLE.opcode() {
        gen_texture_sample(
            ctx,
            sources,
            sources_count,
            index,
            tex_data.expect("tex_data"),
        )
    } else if op == Instruction::TEXTURE_QUERY_SAMPLES.opcode() {
        gen_texture_query_samples(ctx, sources, tex_data.expect("tex_data"))
    } else if op == Instruction::TEXTURE_QUERY_SIZE.opcode() {
        gen_texture_query_size(
            ctx,
            sources,
            sources_count,
            index,
            tex_data.expect("tex_data"),
        )
    } else if op == Instruction::TRUNCATE.opcode() {
        gen_unary_fp(ctx, inst, sources, Module::glsl_trunc)
    } else if op == Instruction::UNPACK_DOUBLE_2X32.opcode() {
        gen_unpack_double2x32(ctx, sources, index)
    } else if op == Instruction::UNPACK_HALF_2X16.opcode() {
        gen_unpack_half2x16(ctx, sources, index)
    } else if op == Instruction::VECTOR_EXTRACT.opcode() {
        gen_vector_extract(ctx, sources)
    } else if op == Instruction::VOTE_ALL.opcode() {
        gen_vote(ctx, sources, Module::group_non_uniform_all)
    } else if op == Instruction::VOTE_ALL_EQUAL.opcode() {
        gen_vote(ctx, sources, Module::group_non_uniform_all_equal)
    } else if op == Instruction::VOTE_ANY.opcode() {
        gen_vote(ctx, sources, Module::group_non_uniform_any)
    } else {
        panic!("unhandled SPIR-V opcode: {op}")
    }
}

// ---------------------------------------------------------------------------
// Generic helpers: unary / binary / ternary with FP64/FP32/S32 dispatch
// ---------------------------------------------------------------------------

fn gen_unary(
    ctx: &mut CodeGenContext<'_>,
    inst: Instruction,
    sources: &[NodeId],
    emit_f: UnaryFn,
    emit_i: UnaryFn,
) -> OperationResult {
    if inst.contains(Instruction::FP64) {
        let s = ctx.get_fp64(sources[0]);
        let rt = ctx.type_fp64();
        OperationResult::new(
            AggregateType::FP64,
            emit_f(&mut ctx.module, rt, s).expect("unary"),
        )
    } else if inst.contains(Instruction::FP32) {
        let s = ctx.get_fp32(sources[0]);
        let rt = ctx.type_fp32();
        OperationResult::new(
            AggregateType::FP32,
            emit_f(&mut ctx.module, rt, s).expect("unary"),
        )
    } else {
        let s = ctx.get_s32(sources[0]);
        let rt = ctx.type_s32();
        OperationResult::new(
            AggregateType::S32,
            emit_i(&mut ctx.module, rt, s).expect("unary"),
        )
    }
}

fn gen_unary_fp(
    ctx: &mut CodeGenContext<'_>,
    inst: Instruction,
    sources: &[NodeId],
    emit: UnaryFn,
) -> OperationResult {
    if inst.contains(Instruction::FP64) {
        let s = ctx.get_fp64(sources[0]);
        let rt = ctx.type_fp64();
        OperationResult::new(
            AggregateType::FP64,
            emit(&mut ctx.module, rt, s).expect("unary_fp"),
        )
    } else {
        let s = ctx.get_fp32(sources[0]);
        let rt = ctx.type_fp32();
        OperationResult::new(
            AggregateType::FP32,
            emit(&mut ctx.module, rt, s).expect("unary_fp"),
        )
    }
}

fn gen_unary_fp32(
    ctx: &mut CodeGenContext<'_>,
    sources: &[NodeId],
    emit: UnaryFn,
) -> OperationResult {
    let s = ctx.get_fp32(sources[0]);
    let rt = ctx.type_fp32();
    OperationResult::new(
        AggregateType::FP32,
        emit(&mut ctx.module, rt, s).expect("unary_fp32"),
    )
}

fn gen_unary_s32(
    ctx: &mut CodeGenContext<'_>,
    sources: &[NodeId],
    emit: UnaryFn,
) -> OperationResult {
    let s = ctx.get_s32(sources[0]);
    let rt = ctx.type_s32();
    OperationResult::new(
        AggregateType::S32,
        emit(&mut ctx.module, rt, s).expect("unary_s32"),
    )
}

fn gen_binary(
    ctx: &mut CodeGenContext<'_>,
    inst: Instruction,
    sources: &[NodeId],
    force_precise: bool,
    emit_f: BinaryFn,
    emit_i: BinaryFn,
) -> OperationResult {
    if inst.contains(Instruction::FP64) {
        let a = ctx.get_fp64(sources[0]);
        let b = ctx.get_fp64(sources[1]);
        let rt = ctx.type_fp64();
        let r = emit_f(&mut ctx.module, rt, a, b).expect("binary");
        maybe_no_contraction(ctx, r, force_precise);
        OperationResult::new(AggregateType::FP64, r)
    } else if inst.contains(Instruction::FP32) {
        let a = ctx.get_fp32(sources[0]);
        let b = ctx.get_fp32(sources[1]);
        let rt = ctx.type_fp32();
        let r = emit_f(&mut ctx.module, rt, a, b).expect("binary");
        maybe_no_contraction(ctx, r, force_precise);
        OperationResult::new(AggregateType::FP32, r)
    } else {
        let a = ctx.get_s32(sources[0]);
        let b = ctx.get_s32(sources[1]);
        let rt = ctx.type_s32();
        let r = emit_i(&mut ctx.module, rt, a, b).expect("binary");
        if ctx.uses_global_bda && inst.opcode() == Instruction::ADD.opcode() {
            let const_a = constant_value(ctx, sources[0]);
            let const_b = constant_value(ctx, sources[1]);
            ctx.record_int_add(r, (a, const_a), (b, const_b));
        }
        OperationResult::new(AggregateType::S32, r)
    }
}

/// Returns the value of `node` when it is a constant operand.
fn constant_value(ctx: &CodeGenContext<'_>, node: NodeId) -> Option<i32> {
    match ctx.arena.get(node) {
        AstNodeData::Operand(o) if o.op_type == OperandType::Constant => Some(o.value),
        _ => None,
    }
}

fn gen_binary_fp(
    ctx: &mut CodeGenContext<'_>,
    inst: Instruction,
    sources: &[NodeId],
    force_precise: bool,
    emit_f: BinaryFn,
) -> OperationResult {
    if inst.contains(Instruction::FP64) {
        let a = ctx.get_fp64(sources[0]);
        let b = ctx.get_fp64(sources[1]);
        let rt = ctx.type_fp64();
        let r = emit_f(&mut ctx.module, rt, a, b).expect("binary_fp");
        maybe_no_contraction(ctx, r, force_precise);
        OperationResult::new(AggregateType::FP64, r)
    } else {
        let a = ctx.get_fp32(sources[0]);
        let b = ctx.get_fp32(sources[1]);
        let rt = ctx.type_fp32();
        let r = emit_f(&mut ctx.module, rt, a, b).expect("binary_fp");
        maybe_no_contraction(ctx, r, force_precise);
        OperationResult::new(AggregateType::FP32, r)
    }
}

fn gen_binary_s32(
    ctx: &mut CodeGenContext<'_>,
    sources: &[NodeId],
    emit: BinaryFn,
) -> OperationResult {
    let a = ctx.get_s32(sources[0]);
    let b = ctx.get_s32(sources[1]);
    let rt = ctx.type_s32();
    OperationResult::new(
        AggregateType::S32,
        emit(&mut ctx.module, rt, a, b).expect("binary_s32"),
    )
}

fn gen_binary_u32(
    ctx: &mut CodeGenContext<'_>,
    sources: &[NodeId],
    emit: BinaryFn,
) -> OperationResult {
    let a = ctx.get_u32(sources[0]);
    let b = ctx.get_u32(sources[1]);
    let rt = ctx.type_u32();
    OperationResult::new(
        AggregateType::U32,
        emit(&mut ctx.module, rt, a, b).expect("binary_u32"),
    )
}

fn gen_binary_bool(
    ctx: &mut CodeGenContext<'_>,
    sources: &[NodeId],
    emit: BinaryFn,
) -> OperationResult {
    let a = ctx.get(AggregateType::BOOL, sources[0]);
    let b = ctx.get(AggregateType::BOOL, sources[1]);
    let rt = ctx.module.type_bool();
    OperationResult::new(
        AggregateType::BOOL,
        emit(&mut ctx.module, rt, a, b).expect("binary_bool"),
    )
}

/// Emits `clamp(x, lo, hi)` via explicit min/max pairs (`NMin(NMax(x, lo), hi)`
/// for floats, `SMax(SMin(x, hi), lo)` for signed integers).
///
/// Using `NMin`/`NMax` instead of `GLSL.std.450 FClamp` avoids Intel Windows
/// Vulkan driver miscompilations of `OpFClamp` AND matches Maxwell `.SAT`
/// IEEE-754 `minNum`/`maxNum` semantics (`saturate(NaN) == 0.0`).
fn gen_binary_unconstrained(
    ctx: &mut CodeGenContext<'_>,
    inst: Instruction,
    sources: &[NodeId],
    emit_f: BinaryFn,
    emit_i: BinaryFn,
) -> OperationResult {
    if inst.contains(Instruction::FP64) {
        let a = ctx.get_fp64(sources[0]);
        let b = ctx.get_fp64(sources[1]);
        let rt = ctx.type_fp64();
        let r = emit_f(&mut ctx.module, rt, a, b).expect("binary");
        OperationResult::new(AggregateType::FP64, r)
    } else if inst.contains(Instruction::FP32) {
        let a = ctx.get_fp32(sources[0]);
        let b = ctx.get_fp32(sources[1]);
        let rt = ctx.type_fp32();
        let r = emit_f(&mut ctx.module, rt, a, b).expect("binary");
        OperationResult::new(AggregateType::FP32, r)
    } else {
        let a = ctx.get_s32(sources[0]);
        let b = ctx.get_s32(sources[1]);
        let rt = ctx.type_s32();
        OperationResult::new(
            AggregateType::S32,
            emit_i(&mut ctx.module, rt, a, b).expect("binary"),
        )
    }
}

fn gen_ternary_fp_unconstrained(
    ctx: &mut CodeGenContext<'_>,
    inst: Instruction,
    sources: &[NodeId],
    emit_f: TernaryFn,
) -> OperationResult {
    if inst.contains(Instruction::FP64) {
        let a = ctx.get_fp64(sources[0]);
        let b = ctx.get_fp64(sources[1]);
        let c = ctx.get_fp64(sources[2]);
        let rt = ctx.type_fp64();
        let r = emit_f(&mut ctx.module, rt, a, b, c).expect("ternary_fp");
        OperationResult::new(AggregateType::FP64, r)
    } else {
        let a = ctx.get_fp32(sources[0]);
        let b = ctx.get_fp32(sources[1]);
        let c = ctx.get_fp32(sources[2]);
        let rt = ctx.type_fp32();
        let r = emit_f(&mut ctx.module, rt, a, b, c).expect("ternary_fp");
        OperationResult::new(AggregateType::FP32, r)
    }
}

fn gen_clamp(
    ctx: &mut CodeGenContext<'_>,
    inst: Instruction,
    sources: &[NodeId],
    force_precise: bool,
) -> OperationResult {
    let _ = force_precise;
    if inst.contains(Instruction::FP64) {
        let a = ctx.get_fp64(sources[0]);
        let lo = ctx.get_fp64(sources[1]);
        let hi = ctx.get_fp64(sources[2]);
        let rt = ctx.type_fp64();
        let clamped_lo = ctx.module.glsl_n_max(rt, a, lo).expect("n_max");
        let r = ctx.module.glsl_n_min(rt, clamped_lo, hi).expect("n_min");
        OperationResult::new(AggregateType::FP64, r)
    } else if inst.contains(Instruction::FP32) {
        let a = ctx.get_fp32(sources[0]);
        let lo = ctx.get_fp32(sources[1]);
        let hi = ctx.get_fp32(sources[2]);
        let rt = ctx.type_fp32();
        let clamped_lo = ctx.module.glsl_n_max(rt, a, lo).expect("n_max");
        let r = ctx.module.glsl_n_min(rt, clamped_lo, hi).expect("n_min");
        OperationResult::new(AggregateType::FP32, r)
    } else {
        let a = ctx.get_s32(sources[0]);
        let lo = ctx.get_s32(sources[1]);
        let hi = ctx.get_s32(sources[2]);
        let rt = ctx.type_s32();
        let clamped_hi = ctx.module.glsl_s_min(rt, a, hi).expect("s_min");
        let r = ctx.module.glsl_s_max(rt, clamped_hi, lo).expect("s_max");
        OperationResult::new(AggregateType::S32, r)
    }
}

/// Emits unsigned `clamp(x, lo, hi)` via `UMax(UMin(x, hi), lo)` to avoid
/// driver bugs in `GLSL.std.450 UClamp`.
fn gen_clamp_u32(ctx: &mut CodeGenContext<'_>, sources: &[NodeId]) -> OperationResult {
    let a = ctx.get_u32(sources[0]);
    let lo = ctx.get_u32(sources[1]);
    let hi = ctx.get_u32(sources[2]);
    let rt = ctx.type_u32();
    let clamped_hi = ctx.module.glsl_u_min(rt, a, hi).expect("u_min");
    let r = ctx.module.glsl_u_max(rt, clamped_hi, lo).expect("u_max");
    OperationResult::new(AggregateType::U32, r)
}

#[allow(dead_code)]
fn gen_ternary(
    ctx: &mut CodeGenContext<'_>,
    inst: Instruction,
    sources: &[NodeId],
    force_precise: bool,
    emit_f: TernaryFn,
    emit_i: TernaryFn,
) -> OperationResult {
    if inst.contains(Instruction::FP64) {
        let a = ctx.get_fp64(sources[0]);
        let b = ctx.get_fp64(sources[1]);
        let c = ctx.get_fp64(sources[2]);
        let rt = ctx.type_fp64();
        let r = emit_f(&mut ctx.module, rt, a, b, c).expect("ternary");
        maybe_no_contraction(ctx, r, force_precise);
        OperationResult::new(AggregateType::FP64, r)
    } else if inst.contains(Instruction::FP32) {
        let a = ctx.get_fp32(sources[0]);
        let b = ctx.get_fp32(sources[1]);
        let c = ctx.get_fp32(sources[2]);
        let rt = ctx.type_fp32();
        let r = emit_f(&mut ctx.module, rt, a, b, c).expect("ternary");
        maybe_no_contraction(ctx, r, force_precise);
        OperationResult::new(AggregateType::FP32, r)
    } else {
        let a = ctx.get_s32(sources[0]);
        let b = ctx.get_s32(sources[1]);
        let c = ctx.get_s32(sources[2]);
        let rt = ctx.type_s32();
        OperationResult::new(
            AggregateType::S32,
            emit_i(&mut ctx.module, rt, a, b, c).expect("ternary"),
        )
    }
}

fn gen_ternary_fp(
    ctx: &mut CodeGenContext<'_>,
    inst: Instruction,
    sources: &[NodeId],
    force_precise: bool,
    emit_f: TernaryFn,
) -> OperationResult {
    if inst.contains(Instruction::FP64) {
        let a = ctx.get_fp64(sources[0]);
        let b = ctx.get_fp64(sources[1]);
        let c = ctx.get_fp64(sources[2]);
        let rt = ctx.type_fp64();
        let r = emit_f(&mut ctx.module, rt, a, b, c).expect("ternary_fp");
        maybe_no_contraction(ctx, r, force_precise);
        OperationResult::new(AggregateType::FP64, r)
    } else {
        let a = ctx.get_fp32(sources[0]);
        let b = ctx.get_fp32(sources[1]);
        let c = ctx.get_fp32(sources[2]);
        let rt = ctx.type_fp32();
        let r = emit_f(&mut ctx.module, rt, a, b, c).expect("ternary_fp");
        maybe_no_contraction(ctx, r, force_precise);
        OperationResult::new(AggregateType::FP32, r)
    }
}

fn gen_ternary_u32(
    ctx: &mut CodeGenContext<'_>,
    sources: &[NodeId],
    emit: TernaryFn,
) -> OperationResult {
    let a = ctx.get_u32(sources[0]);
    let b = ctx.get_u32(sources[1]);
    let c = ctx.get_u32(sources[2]);
    let rt = ctx.type_u32();
    OperationResult::new(
        AggregateType::U32,
        emit(&mut ctx.module, rt, a, b, c).expect("ternary_u32"),
    )
}

fn gen_compare(
    ctx: &mut CodeGenContext<'_>,
    inst: Instruction,
    sources: &[NodeId],
    emit_f: BinaryFn,
    emit_i: BinaryFn,
) -> OperationResult {
    let bool_ty = ctx.module.type_bool();
    let r = if inst.contains(Instruction::FP64) {
        let a = ctx.get_fp64(sources[0]);
        let b = ctx.get_fp64(sources[1]);
        emit_f(&mut ctx.module, bool_ty, a, b).expect("compare")
    } else if inst.contains(Instruction::FP32) {
        let a = ctx.get_fp32(sources[0]);
        let b = ctx.get_fp32(sources[1]);
        emit_f(&mut ctx.module, bool_ty, a, b).expect("compare")
    } else {
        let a = ctx.get_s32(sources[0]);
        let b = ctx.get_s32(sources[1]);
        emit_i(&mut ctx.module, bool_ty, a, b).expect("compare")
    };
    OperationResult::new(AggregateType::BOOL, r)
}

fn gen_compare_u32(
    ctx: &mut CodeGenContext<'_>,
    sources: &[NodeId],
    emit: BinaryFn,
) -> OperationResult {
    let bool_ty = ctx.module.type_bool();
    let a = ctx.get_u32(sources[0]);
    let b = ctx.get_u32(sources[1]);
    OperationResult::new(
        AggregateType::BOOL,
        emit(&mut ctx.module, bool_ty, a, b).expect("cmp_u32"),
    )
}

/// Decorates FP arithmetic with `NoContraction` unless the host asked for reduced
/// precision.
///
/// This is guest semantics, not a missed optimization. The guest compiler already
/// emitted `FFMA` wherever it was allowed to fuse, so a separate multiply and add
/// is usually one it had to keep apart. In retail vertex shaders most such pairs
/// feed `gl_Position`, where fusing (or reassociating) in one pipeline but not in
/// another breaks depth-equal passes. `force_precise` does not cover that case:
/// `force_precise_enable` only runs for reduced-precision fragment shaders and only
/// marks the add in `1.0 / (x + c)`.
fn maybe_no_contraction(ctx: &mut CodeGenContext<'_>, result: Word, force_precise: bool) {
    if !ctx.host_capabilities.reduced_precision || force_precise {
        ctx.module
            .decorate(result, spirv::Decoration::NoContraction, [] as [Operand; 0]);
    }
}

// ---------------------------------------------------------------------------
// Specific instruction handlers
// ---------------------------------------------------------------------------

fn gen_ballot(ctx: &mut CodeGenContext<'_>, sources: &[NodeId], index: i32) -> OperationResult {
    let u32_ty = ctx.type_u32();
    let uvec4_ty = ctx.module.type_vector(u32_ty, 4);
    let execution = ctx
        .module
        .constant_bit32(u32_ty, spirv::Scope::Subgroup as u32);
    let pred = ctx.get(AggregateType::BOOL, sources[0]);
    let mask_vec = ctx
        .module
        .group_non_uniform_ballot(uvec4_ty, execution, pred)
        .expect("ballot");
    let result = ctx
        .module
        .composite_extract(u32_ty, mask_vec, [index as u32])
        .expect("extract");
    OperationResult::new(AggregateType::U32, result)
}

fn emit_divergent_barrier_memory_fallback(ctx: &mut CodeGenContext<'_>, label: &str) {
    match ctx.definitions.stage {
        crate::enums::ShaderStage::Compute => {
            let u32_ty = ctx.type_u32();
            if ctx.shared_mem_bda_stride_bytes > 0 {
                let dev = ctx
                    .module
                    .constant_bit32(u32_ty, spirv::Scope::Device as u32);
                let sem = ctx.module.constant_bit32(
                    u32_ty,
                    (spirv::MemorySemantics::WORKGROUP_MEMORY
                        | spirv::MemorySemantics::UNIFORM_MEMORY
                        | spirv::MemorySemantics::ACQUIRE_RELEASE)
                        .bits(),
                );
                ctx.module.memory_barrier(dev, sem).expect(label);
            } else {
                let wg = ctx
                    .module
                    .constant_bit32(u32_ty, spirv::Scope::Workgroup as u32);
                let sem = ctx.module.constant_bit32(
                    u32_ty,
                    (spirv::MemorySemantics::WORKGROUP_MEMORY
                        | spirv::MemorySemantics::ACQUIRE_RELEASE)
                        .bits(),
                );
                ctx.module.memory_barrier(wg, sem).expect(label);
            }
        }
        crate::enums::ShaderStage::TessellationControl => {
            // Vulkan forbids `WorkgroupMemory` semantics in TessellationControl
            // (`VUID-StandaloneSpirv-OpControlBarrier-04650` /
            // `VUID-StandaloneSpirv-OpMemoryBarrier-04732`).
        }
        crate::enums::ShaderStage::Vertex
        | crate::enums::ShaderStage::Geometry
        | crate::enums::ShaderStage::TessellationEvaluation
        | crate::enums::ShaderStage::Fragment => {
            // Non-compute graphics stages have no workgroup storage class:
            // `Scope::Workgroup` (`VUID-StandaloneSpirv-None-07321`) and
            // `WorkgroupMemory` (`VUID-StandaloneSpirv-OpMemoryBarrier-04732`)
            // are illegal. Use a device-scoped memory barrier with
            // `UNIFORM_MEMORY | IMAGE_MEMORY | ACQUIRE_RELEASE` (no
            // `Scope::Subgroup`, so `GroupNonUniform` capability is not needed).
            let u32_ty = ctx.type_u32();
            let dev = ctx
                .module
                .constant_bit32(u32_ty, spirv::Scope::Device as u32);
            let sem = ctx.module.constant_bit32(u32_ty, DEFAULT_MEMORY_SEMANTICS);
            ctx.module.memory_barrier(dev, sem).expect(label);
        }
    }
}

fn gen_barrier(ctx: &mut CodeGenContext<'_>, node: NodeId) -> OperationResult {
    // On hosts without divergent barrier support (e.g. Intel ANV), a divergent
    // `OpControlBarrier` can deadlock. Fall back to a memory-only fence unless
    // the barrier is proven workgroup-uniform in `main`.
    if !ctx.host_capabilities.supports_shader_barrier_divergence
        && (!ctx.is_main_function || !ctx.uniform_barriers.contains(&node))
    {
        emit_divergent_barrier_memory_fallback(ctx, "barrier_memory_fallback");
        return OperationResult::INVALID;
    }

    let u32_ty = ctx.type_u32();
    match ctx.definitions.stage {
        crate::enums::ShaderStage::Compute => {
            let wg = ctx
                .module
                .constant_bit32(u32_ty, spirv::Scope::Workgroup as u32);
            if ctx.shared_mem_bda_stride_bytes > 0 {
                let dev = ctx
                    .module
                    .constant_bit32(u32_ty, spirv::Scope::Device as u32);
                let sem = ctx.module.constant_bit32(
                    u32_ty,
                    (spirv::MemorySemantics::WORKGROUP_MEMORY
                        | spirv::MemorySemantics::UNIFORM_MEMORY
                        | spirv::MemorySemantics::ACQUIRE_RELEASE)
                        .bits(),
                );
                ctx.module
                    .control_barrier(wg, dev, sem)
                    .expect("control_barrier");
            } else {
                let sem = ctx.module.constant_bit32(
                    u32_ty,
                    (spirv::MemorySemantics::WORKGROUP_MEMORY
                        | spirv::MemorySemantics::ACQUIRE_RELEASE)
                        .bits(),
                );
                ctx.module
                    .control_barrier(wg, wg, sem)
                    .expect("control_barrier");
            }
        }
        crate::enums::ShaderStage::TessellationControl => {
            // Vulkan allows `Scope::Workgroup` execution control barriers in
            // TessellationControl but forbids `WorkgroupMemory` semantics
            // (`VUID-StandaloneSpirv-OpControlBarrier-04650`).
            let wg = ctx
                .module
                .constant_bit32(u32_ty, spirv::Scope::Workgroup as u32);
            let inv = ctx
                .module
                .constant_bit32(u32_ty, spirv::Scope::Invocation as u32);
            let none = ctx
                .module
                .constant_bit32(u32_ty, spirv::MemorySemantics::NONE.bits());
            ctx.module
                .control_barrier(wg, inv, none)
                .expect("control_barrier");
        }
        crate::enums::ShaderStage::Vertex
        | crate::enums::ShaderStage::Geometry
        | crate::enums::ShaderStage::TessellationEvaluation
        | crate::enums::ShaderStage::Fragment => {
            // `OpControlBarrier` with `Scope::Workgroup` is illegal in
            // Vertex/Geometry/TessellationEvaluation/Fragment
            // (`VUID-StandaloneSpirv-None-04637` /
            // `VUID-StandaloneSpirv-OpControlBarrier-04682`), and
            // `WorkgroupMemory` is illegal outside Compute. Emit a
            // device-scoped memory barrier with `UNIFORM_MEMORY | IMAGE_MEMORY`
            // (which does not require `GroupNonUniform` capability).
            let dev = ctx
                .module
                .constant_bit32(u32_ty, spirv::Scope::Device as u32);
            let sem = ctx.module.constant_bit32(u32_ty, DEFAULT_MEMORY_SEMANTICS);
            ctx.module
                .memory_barrier(dev, sem)
                .expect("non_compute_barrier_memory_fallback");
        }
    }
    OperationResult::INVALID
}

fn gen_subgroup_barrier(ctx: &mut CodeGenContext<'_>, node: NodeId) -> OperationResult {
    // On hosts without divergent barrier support (Intel and pre-Volta NVIDIA
    // lock-step warps), a divergent `OpControlBarrier` can deadlock. Fall back
    // to a memory-only fence unless the barrier is proven uniform in `main`.
    if !ctx.host_capabilities.supports_shader_barrier_divergence
        && (!ctx.is_main_function || !ctx.uniform_barriers.contains(&node))
    {
        emit_divergent_barrier_memory_fallback(ctx, "subgroup_memory_barrier");
        return OperationResult::INVALID;
    }

    let u32_ty = ctx.type_u32();
    let sg = ctx
        .module
        .constant_bit32(u32_ty, spirv::Scope::Subgroup as u32);
    match ctx.definitions.stage {
        crate::enums::ShaderStage::Compute => {
            if ctx.shared_mem_bda_stride_bytes > 0 {
                let dev = ctx
                    .module
                    .constant_bit32(u32_ty, spirv::Scope::Device as u32);
                let sem = ctx.module.constant_bit32(
                    u32_ty,
                    (spirv::MemorySemantics::WORKGROUP_MEMORY
                        | spirv::MemorySemantics::UNIFORM_MEMORY
                        | spirv::MemorySemantics::ACQUIRE_RELEASE)
                        .bits(),
                );
                ctx.module
                    .control_barrier(sg, dev, sem)
                    .expect("subgroup_control_barrier");
            } else {
                let wg = ctx
                    .module
                    .constant_bit32(u32_ty, spirv::Scope::Workgroup as u32);
                let sem = ctx.module.constant_bit32(
                    u32_ty,
                    (spirv::MemorySemantics::WORKGROUP_MEMORY
                        | spirv::MemorySemantics::ACQUIRE_RELEASE)
                        .bits(),
                );
                ctx.module
                    .control_barrier(sg, wg, sem)
                    .expect("subgroup_control_barrier");
            }
        }
        crate::enums::ShaderStage::TessellationControl => {
            let inv = ctx
                .module
                .constant_bit32(u32_ty, spirv::Scope::Invocation as u32);
            let none = ctx
                .module
                .constant_bit32(u32_ty, spirv::MemorySemantics::NONE.bits());
            ctx.module
                .control_barrier(sg, inv, none)
                .expect("subgroup_control_barrier");
        }
        crate::enums::ShaderStage::Vertex
        | crate::enums::ShaderStage::Geometry
        | crate::enums::ShaderStage::TessellationEvaluation
        | crate::enums::ShaderStage::Fragment => {
            // `OpControlBarrier` in Vertex/Geometry/TessellationEvaluation/Fragment
            // must use `Scope::Subgroup` execution scope (`04682`), must not use
            // `Scope::Workgroup` memory scope (`07321`), and must omit
            // `WorkgroupMemory` semantics (`04650`). `generator.rs` already
            // declares `GroupNonUniform` for `Instruction::SUBGROUP_BARRIER`.
            let sem = ctx.module.constant_bit32(u32_ty, DEFAULT_MEMORY_SEMANTICS);
            ctx.module
                .control_barrier(sg, sg, sem)
                .expect("subgroup_control_barrier");
        }
    }
    OperationResult::INVALID
}

fn gen_bitfield_extract_s32(ctx: &mut CodeGenContext<'_>, sources: &[NodeId]) -> OperationResult {
    let base = ctx.get_s32(sources[0]);
    let offset = ctx.get_u32(sources[1]);
    let count = ctx.get_u32(sources[2]);
    let rt = ctx.type_s32();
    OperationResult::new(
        AggregateType::S32,
        ctx.module
            .bit_field_s_extract(rt, base, offset, count)
            .expect("bfe_s32"),
    )
}

fn gen_bitfield_insert(ctx: &mut CodeGenContext<'_>, sources: &[NodeId]) -> OperationResult {
    let base = ctx.get_u32(sources[0]);
    let insert = ctx.get_u32(sources[1]);
    let offset = ctx.get_u32(sources[2]);
    let count = ctx.get_u32(sources[3]);
    let rt = ctx.type_u32();
    OperationResult::new(
        AggregateType::U32,
        ctx.module
            .bit_field_insert(rt, base, insert, offset, count)
            .expect("bfi"),
    )
}

fn gen_call(ctx: &mut CodeGenContext<'_>, node: NodeId, sources: &[NodeId]) -> OperationResult {
    let func_id_data = ctx.arena.operand(sources[0]);
    let func_index = func_id_data.value as usize;
    let (function, spv_func) = ctx.get_function(func_index).clone();

    let in_count = function.in_arguments.len();
    if let Some(kind) = BdaGlobalKind::from_name(&function.name) {
        let args: Vec<Word> = sources[1..=in_count]
            .iter()
            .map(|&source| ctx.get_u32(source))
            .collect();
        let is_coherent = ctx.bda_coherency.is_coherent(kind, &function.name, node);
        return bda::gen_call(ctx, BdaAccess { kind, is_coherent }, &args);
    }
    let total_args = (in_count + function.out_arguments.len()).min(sources.len().saturating_sub(1));
    let mut args: Vec<Word> = Vec::with_capacity(total_args);
    for (idx, source) in sources[1..=total_args].iter().enumerate() {
        if idx < in_count {
            let arg_type = function.in_arguments[idx];
            args.push(ctx.get(arg_type, *source));
        } else {
            args.push(ctx.get_local_pointer(*source));
        }
    }

    let ret_type = function.return_type;
    let rt = ctx.get_type(ret_type, 1);
    let result = ctx
        .module
        .function_call(rt, spv_func, &args)
        .expect("function_call");
    OperationResult::new(ret_type, result)
}

fn gen_conditional_select(
    ctx: &mut CodeGenContext<'_>,
    inst: Instruction,
    sources: &[NodeId],
) -> OperationResult {
    let cond = ctx.get(AggregateType::BOOL, sources[0]);
    if inst.contains(Instruction::FP64) {
        let t = ctx.get_fp64(sources[1]);
        let f = ctx.get_fp64(sources[2]);
        let rt = ctx.type_fp64();
        OperationResult::new(
            AggregateType::FP64,
            ctx.module.select(rt, cond, t, f).expect("sel"),
        )
    } else if inst.contains(Instruction::FP32) {
        let t = ctx.get_fp32(sources[1]);
        let f = ctx.get_fp32(sources[2]);
        let rt = ctx.type_fp32();
        OperationResult::new(
            AggregateType::FP32,
            ctx.module.select(rt, cond, t, f).expect("sel"),
        )
    } else {
        let t = ctx.get_s32(sources[1]);
        let f = ctx.get_s32(sources[2]);
        let rt = ctx.type_s32();
        OperationResult::new(
            AggregateType::S32,
            ctx.module.select(rt, cond, t, f).expect("sel"),
        )
    }
}

fn gen_is_nan(
    ctx: &mut CodeGenContext<'_>,
    inst: Instruction,
    sources: &[NodeId],
) -> OperationResult {
    let bool_ty = ctx.module.type_bool();
    let r = if inst.contains(Instruction::FP64) {
        let s = ctx.get_fp64(sources[0]);
        ctx.module.is_nan(bool_ty, s).expect("is_nan")
    } else {
        let s = ctx.get_fp32(sources[0]);
        ctx.module.is_nan(bool_ty, s).expect("is_nan")
    };
    OperationResult::new(AggregateType::BOOL, r)
}

fn gen_loop_break(ctx: &mut CodeGenContext<'_>) -> OperationResult {
    let mut block = ctx.current_block.expect("current_block");
    loop {
        if matches!(
            ctx.arena.block_type(block),
            AstBlockType::DoWhile | AstBlockType::While
        ) {
            break;
        }
        block = ctx.arena.parent(block).expect("parent");
    }
    let parent = ctx.arena.parent(block).expect("parent");
    let label = ctx.get_next_label(parent);
    ctx.module.branch(label).expect("branch");
    OperationResult::INVALID
}

fn gen_loop_continue(ctx: &mut CodeGenContext<'_>) -> OperationResult {
    let mut block = ctx.current_block.expect("current_block");
    loop {
        if matches!(
            ctx.arena.block_type(block),
            AstBlockType::DoWhile | AstBlockType::While
        ) {
            break;
        }
        block = ctx.arena.parent(block).expect("parent");
    }
    let (_, continue_target) = ctx.loop_targets[&block];
    ctx.module.branch(continue_target).expect("branch");
    OperationResult::INVALID
}

fn gen_multiply_high_s32(ctx: &mut CodeGenContext<'_>, sources: &[NodeId]) -> OperationResult {
    let a = ctx.get_s32(sources[0]);
    let b = ctx.get_s32(sources[1]);
    let s32_ty = ctx.type_s32();
    let struct_ty = ctx.module.type_struct([s32_ty, s32_ty]);
    let r = ctx
        .module
        .s_mul_extended(struct_ty, a, b)
        .expect("s_mul_extended");
    let high = ctx
        .module
        .composite_extract(s32_ty, r, [1_u32])
        .expect("extract");
    OperationResult::new(AggregateType::S32, high)
}

fn gen_multiply_high_u32(ctx: &mut CodeGenContext<'_>, sources: &[NodeId]) -> OperationResult {
    let a = ctx.get_u32(sources[0]);
    let b = ctx.get_u32(sources[1]);
    let u32_ty = ctx.type_u32();
    let struct_ty = ctx.module.type_struct([u32_ty, u32_ty]);
    let r = ctx
        .module
        .u_mul_extended(struct_ty, a, b)
        .expect("u_mul_extended");
    let high = ctx
        .module
        .composite_extract(u32_ty, r, [1_u32])
        .expect("extract");
    OperationResult::new(AggregateType::U32, high)
}

fn gen_pack_double2x32(ctx: &mut CodeGenContext<'_>, sources: &[NodeId]) -> OperationResult {
    let v0 = ctx.get_u32(sources[0]);
    let v1 = ctx.get_u32(sources[1]);
    let u32_ty = ctx.type_u32();
    let vec2_ty = ctx.module.type_vector(u32_ty, 2);
    let vector = ctx
        .module
        .composite_construct(vec2_ty, [v0, v1])
        .expect("cc");
    let fp64_ty = ctx.type_fp64();
    OperationResult::new(
        AggregateType::FP64,
        ctx.module
            .glsl_pack_double2x32(fp64_ty, vector)
            .expect("pack_double2x32"),
    )
}

fn gen_pack_half2x16(ctx: &mut CodeGenContext<'_>, sources: &[NodeId]) -> OperationResult {
    let v0 = ctx.get_fp32(sources[0]);
    let v1 = ctx.get_fp32(sources[1]);
    let fp32_ty = ctx.type_fp32();
    let vec2_ty = ctx.module.type_vector(fp32_ty, 2);
    let vector = ctx
        .module
        .composite_construct(vec2_ty, [v0, v1])
        .expect("cc");
    let u32_ty = ctx.type_u32();
    OperationResult::new(
        AggregateType::U32,
        ctx.module
            .glsl_pack_half2x16(u32_ty, vector)
            .expect("pack_half2x16"),
    )
}

/// Emits arithmetic on packed FP16 pairs, as `vec2<f16>` if the host has it and as
/// `vec2<f32>` otherwise.
///
/// The sources are the packed operands, followed by the constant [`Half2Flags`].
fn gen_half2(
    ctx: &mut CodeGenContext<'_>,
    sources: &[NodeId],
    force_precise: bool,
    emit: impl FnOnce(&mut Module, Word, &[Word]) -> Result<Word, spv_generator::dr::Error>,
) -> OperationResult {
    let (&flags, operands) = sources.split_last().expect("half2 flags");
    let flags = Half2Flags::from_bits(ctx.arena.operand(flags).value as u32);
    let native = ctx.host_capabilities.supports_shader_float16;
    let float_ty = if native {
        ctx.module.type_float(16)
    } else {
        ctx.type_fp32()
    };
    let vec2_ty = ctx.module.type_vector(float_ty, 2);
    let u32_ty = ctx.type_u32();

    let mut values = Vec::with_capacity(operands.len());
    for (index, &operand) in operands.iter().enumerate() {
        let mut raw = ctx.get_u32(operand);
        let mut v = if native {
            let v = ctx.module.bitcast(vec2_ty, raw).expect("bitcast");
            if flags.flush() {
                gen_half2_flush_native(ctx, v, raw)
            } else {
                v
            }
        } else {
            if flags.flush() {
                raw = gen_half2_flush_bits(ctx, raw);
            }
            ctx.module
                .glsl_unpack_half2x16(vec2_ty, raw)
                .expect("unpack")
        };
        let lanes = flags.lanes(index);
        if lanes != Half2Flags::PACKED {
            v = ctx
                .module
                .vector_shuffle(vec2_ty, v, v, lanes)
                .expect("shuffle");
        }
        if flags.absolute(index) {
            v = ctx.module.glsl_f_abs(vec2_ty, v).expect("f_abs");
        }
        if flags.negate(index) {
            v = ctx.module.f_negate(vec2_ty, v).expect("f_negate");
        }
        values.push(v);
    }

    let mut r = emit(&mut ctx.module, vec2_ty, &values).expect("half2");
    maybe_no_contraction(ctx, r, force_precise);

    if flags.saturate() {
        // `NMax` before `NMin`, like `gen_clamp`, so that NaN becomes zero.
        let one_bits = if native { 0x3c00 } else { 1.0f32.to_bits() };
        let zero = ctx.module.constant_bit32(float_ty, 0);
        let zeros = ctx.module.constant_composite(vec2_ty, [zero, zero]);
        let one = ctx.module.constant_bit32(float_ty, one_bits);
        let ones = ctx.module.constant_composite(vec2_ty, [one, one]);
        r = ctx.module.glsl_n_max(vec2_ty, r, zeros).expect("n_max");
        r = ctx.module.glsl_n_min(vec2_ty, r, ones).expect("n_min");
    }

    let packed = if native {
        let mut packed = ctx.module.bitcast(u32_ty, r).expect("bitcast");
        if flags.flush() {
            r = gen_half2_flush_native(ctx, r, packed);
            packed = ctx.module.bitcast(u32_ty, r).expect("bitcast");
        }
        packed
    } else {
        let packed = ctx.module.glsl_pack_half2x16(u32_ty, r).expect("pack");
        if flags.flush() {
            gen_half2_flush_bits(ctx, packed)
        } else {
            packed
        }
    };
    OperationResult::new(AggregateType::U32, packed)
}

/// Replaces the subnormal lanes of a `vec2<f16>`, which is `raw` as a word, with zeros of
/// the same sign.
///
/// The comparison also holds on hosts that flush subnormals before they compare.
fn gen_half2_flush_native(ctx: &mut CodeGenContext<'_>, value: Word, raw: Word) -> Word {
    let u32_ty = ctx.type_u32();
    let bool_ty = ctx.module.type_bool();
    let bvec2_ty = ctx.module.type_vector(bool_ty, 2);
    let f16_ty = ctx.module.type_float(16);
    let vec2_ty = ctx.module.type_vector(f16_ty, 2);

    let min_normal = ctx.module.constant_bit32(f16_ty, 0x0400);
    let min_normals = ctx
        .module
        .constant_composite(vec2_ty, [min_normal, min_normal]);
    let magnitude = ctx.module.glsl_f_abs(vec2_ty, value).expect("f_abs");
    let subnormal = ctx
        .module
        .f_ord_less_than(bvec2_ty, magnitude, min_normals)
        .expect("f_ord_less_than");

    let sign_mask = ctx.module.constant_bit32(u32_ty, 0x8000_8000);
    let signs = ctx.module.bitwise_and(u32_ty, raw, sign_mask).expect("and");
    let zeros = ctx.module.bitcast(vec2_ty, signs).expect("bitcast");
    ctx.module
        .select(vec2_ty, subnormal, zeros, value)
        .expect("select")
}

/// Replaces the subnormal halves of a packed pair with zeros of the same sign.
fn gen_half2_flush_bits(ctx: &mut CodeGenContext<'_>, packed: Word) -> Word {
    let u32_ty = ctx.type_u32();
    let exponents = ctx.module.constant_bit32(u32_ty, 0x7c00_7c00);
    let tops = ctx.module.constant_bit32(u32_ty, 0x8000_8000);
    let not_mantissas = ctx.module.constant_bit32(u32_ty, 0xfc00_fc00);
    let c_5 = ctx.module.constant_bit32(u32_ty, 5);
    let c_15 = ctx.module.constant_bit32(u32_ty, 15);
    let module = &mut ctx.module;

    // The sum carries into the top bit of each half whose exponent is not zero, and never
    // out of it. `(1 << 10) - 1` then makes the mantissa mask of those halves.
    let exponent = module.bitwise_and(u32_ty, packed, exponents).expect("and");
    let sum = module.i_add(u32_ty, exponent, exponents).expect("add");
    let normal = module.bitwise_and(u32_ty, sum, tops).expect("and");
    let bit_10 = module
        .shift_right_logical(u32_ty, normal, c_5)
        .expect("shr");
    let bit_0 = module
        .shift_right_logical(u32_ty, normal, c_15)
        .expect("shr");
    let mantissas = module.i_sub(u32_ty, bit_10, bit_0).expect("sub");
    let keep = module
        .bitwise_or(u32_ty, mantissas, not_mantissas)
        .expect("or");
    module.bitwise_and(u32_ty, packed, keep).expect("and")
}

/// Ends the invocation without writing its outputs.
///
/// `OpKill` leaves the derivatives of the rest of the quad undefined, so the main
/// function demotes and returns when the host can. A helper function cannot: its
/// caller would go on with values that the guest never computed.
fn gen_discard(ctx: &mut CodeGenContext<'_>) -> OperationResult {
    if ctx.uses_demote && ctx.is_main_function {
        ctx.module.demote_to_helper_invocation().expect("demote");
        ctx.may_have_returned = true;
        ctx.module.ret().expect("ret");
    } else {
        ctx.module.kill().expect("kill");
    }
    OperationResult::INVALID
}

fn gen_return(
    ctx: &mut CodeGenContext<'_>,
    sources: &[NodeId],
    sources_count: usize,
) -> OperationResult {
    ctx.may_have_returned = true;
    match sources_count {
        0 => {
            ctx.module.ret().expect("ret");
        }
        1 => {
            let ret_type = ctx
                .current_function
                .as_ref()
                .expect("current function")
                .return_type;
            let val = ctx.get(ret_type, sources[0]);
            ctx.module.ret_value(val).expect("ret_value");
        }
        _ => {
            let ret_type = ctx
                .current_function
                .as_ref()
                .expect("current function")
                .return_type;
            let elem_type = ret_type & !AggregateType::ELEMENT_COUNT_MASK;
            let mut elems = Vec::with_capacity(sources_count);
            for &src in &sources[..sources_count] {
                elems.push(ctx.get(elem_type, src));
            }
            let vec_ty = ctx.get_type(ret_type, 1);
            let vec_val = ctx
                .module
                .composite_construct(vec_ty, elems)
                .expect("ret_vec");
            ctx.module.ret_value(vec_val).expect("ret_value");
        }
    }
    OperationResult::INVALID
}

fn gen_shuffle(
    ctx: &mut CodeGenContext<'_>,
    sources: &[NodeId],
    emit: fn(&mut Module, Word, Word, Word, Word) -> Result<Word, spv_generator::dr::Error>,
) -> OperationResult {
    let value = ctx.get_fp32(sources[0]);
    let index = ctx.get_u32(sources[1]);
    let fp32_ty = ctx.type_fp32();
    let u32_ty = ctx.type_u32();
    let execution = ctx
        .module
        .constant_bit32(u32_ty, spirv::Scope::Subgroup as u32);
    let r = emit(&mut ctx.module, fp32_ty, execution, value, index).expect("shuffle");
    OperationResult::new(AggregateType::FP32, r)
}

fn gen_subgroup_reduce(
    ctx: &mut CodeGenContext<'_>,
    sources: &[NodeId],
    index: i32,
) -> OperationResult {
    let emit = match Instruction::from_bits_retain(index as u32) {
        Instruction::ADD => Module::group_non_uniform_i_add,
        Instruction::MINIMUM => Module::group_non_uniform_s_min,
        Instruction::MINIMUM_U32 => Module::group_non_uniform_u_min,
        Instruction::MAXIMUM => Module::group_non_uniform_s_max,
        Instruction::MAXIMUM_U32 => Module::group_non_uniform_u_max,
        Instruction::BITWISE_AND => Module::group_non_uniform_bitwise_and,
        Instruction::BITWISE_OR => Module::group_non_uniform_bitwise_or,
        Instruction::BITWISE_EXCLUSIVE_OR => Module::group_non_uniform_bitwise_xor,
        inst => panic!("unhandled subgroup reduction: {inst:?}"),
    };
    let value = ctx.get_u32(sources[0]);
    let u32_ty = ctx.type_u32();
    let execution = ctx
        .module
        .constant_bit32(u32_ty, spirv::Scope::Subgroup as u32);
    let reduce = spirv::GroupOperation::Reduce;
    let r = emit(&mut ctx.module, u32_ty, execution, reduce, value).expect("reduce");
    OperationResult::new(AggregateType::U32, r)
}

fn gen_swizzle_add(ctx: &mut CodeGenContext<'_>, sources: &[NodeId]) -> OperationResult {
    let x = ctx.get(AggregateType::FP32, sources[0]);
    let y = ctx.get(AggregateType::FP32, sources[1]);
    let mask = ctx.get(AggregateType::U32, sources[2]);

    let fp32_ty = ctx.type_fp32();
    let u32_ty = ctx.type_u32();
    let v4f = ctx.module.type_vector(fp32_ty, 4);

    let one = ctx.module.constant_bit32(fp32_ty, 1_f32.to_bits());
    let m_one = ctx.module.constant_bit32(fp32_ty, (-1_f32).to_bits());
    let zero_f = ctx.module.constant_bit32(fp32_ty, 0_f32.to_bits());

    let x_lut = ctx
        .module
        .constant_composite(v4f, [one, m_one, one, zero_f]);
    let y_lut = ctx.module.constant_composite(v4f, [one, one, m_one, one]);

    let three = ctx.module.constant_bit32(u32_ty, 3);
    let one_u = ctx.module.constant_bit32(u32_ty, 1);

    let thread_id = get_scalar_input(ctx, IoVariable::SubgroupLaneId);
    let shift = ctx
        .module
        .bitwise_and(u32_ty, thread_id, three)
        .expect("and");
    let shift = ctx
        .module
        .shift_left_logical(u32_ty, shift, one_u)
        .expect("shl");
    let lut_idx = ctx
        .module
        .shift_right_logical(u32_ty, mask, shift)
        .expect("shr");
    let lut_idx = ctx.module.bitwise_and(u32_ty, lut_idx, three).expect("and");

    let x_val = ctx
        .module
        .vector_extract_dynamic(fp32_ty, x_lut, lut_idx)
        .expect("ved");
    let y_val = ctx
        .module
        .vector_extract_dynamic(fp32_ty, y_lut, lut_idx)
        .expect("ved");

    let xr = ctx.module.f_mul(fp32_ty, x, x_val).expect("fmul");
    let yr = ctx.module.f_mul(fp32_ty, y, y_val).expect("fmul");
    let r = ctx.module.f_add(fp32_ty, xr, yr).expect("fadd");

    OperationResult::new(AggregateType::FP32, r)
}

fn gen_unpack_double2x32(
    ctx: &mut CodeGenContext<'_>,
    sources: &[NodeId],
    index: i32,
) -> OperationResult {
    let value = ctx.get_fp64(sources[0]);
    let u32_ty = ctx.type_u32();
    let vec2_ty = ctx.module.type_vector(u32_ty, 2);
    let vector = ctx
        .module
        .glsl_unpack_double2x32(vec2_ty, value)
        .expect("unpack");
    let r = ctx
        .module
        .composite_extract(u32_ty, vector, [index as u32])
        .expect("extract");
    OperationResult::new(AggregateType::U32, r)
}

fn gen_unpack_half2x16(
    ctx: &mut CodeGenContext<'_>,
    sources: &[NodeId],
    index: i32,
) -> OperationResult {
    let value = ctx.get_u32(sources[0]);
    let fp32_ty = ctx.type_fp32();
    let vec2_ty = ctx.module.type_vector(fp32_ty, 2);
    let vector = ctx
        .module
        .glsl_unpack_half2x16(vec2_ty, value)
        .expect("unpack");
    let r = ctx
        .module
        .composite_extract(fp32_ty, vector, [index as u32])
        .expect("extract");
    OperationResult::new(AggregateType::FP32, r)
}

fn gen_vector_extract(ctx: &mut CodeGenContext<'_>, sources: &[NodeId]) -> OperationResult {
    let (vector, vector_type) = ctx.get_with_type(sources[0]);
    let scalar_type = vector_type & !AggregateType::ELEMENT_COUNT_MASK;
    let result_type = ctx.get_type(scalar_type, 1);

    let index_data = ctx.arena.operand(sources[1]);
    let r = if index_data.op_type == OperandType::Constant {
        ctx.module
            .composite_extract(result_type, vector, [index_data.value as u32])
            .expect("ext")
    } else {
        let idx = ctx.get(AggregateType::S32, sources[1]);
        ctx.module
            .vector_extract_dynamic(result_type, vector, idx)
            .expect("ved")
    };
    OperationResult::new(scalar_type, r)
}

fn gen_vote(
    ctx: &mut CodeGenContext<'_>,
    sources: &[NodeId],
    emit: fn(&mut Module, Word, Word, Word) -> Result<Word, spv_generator::dr::Error>,
) -> OperationResult {
    let u32_ty = ctx.type_u32();
    let execution = ctx
        .module
        .constant_bit32(u32_ty, spirv::Scope::Subgroup as u32);
    let bool_ty = ctx.module.type_bool();
    let pred = ctx.get(AggregateType::BOOL, sources[0]);
    let r = emit(&mut ctx.module, bool_ty, execution, pred).expect("vote");
    OperationResult::new(AggregateType::BOOL, r)
}

// ---------------------------------------------------------------------------
// Load / Store
// ---------------------------------------------------------------------------

/// Resolves a 4-byte-aligned `PhysicalStorageBuffer` pointer into the current
/// workgroup's spilled shared-memory slice.
fn gen_shared_mem_bda_ptr(ctx: &mut CodeGenContext<'_>, binding_id: i32, word_idx: Word) -> Word {
    let wg_base = ctx
        .current_shared_mem_bda_base
        .expect("shared_mem_bda_base");
    let (base_off, word_count) = ctx.shared_mem_bda_layout[&binding_id];
    let (u32_block_ptr, u32_field_ptr) = ctx.ensure_bda_word_pointer_types(1, true);
    let u32_ty = ctx.type_u32();
    let s32_ty = ctx.type_s32();
    let u64_ty = ctx.module.type_int(64, 0);
    let max_idx = ctx
        .module
        .constant_bit32(u32_ty, word_count.saturating_sub(1));
    let clamped = ctx
        .module
        .glsl_u_min(u32_ty, word_idx, max_idx)
        .expect("smem clamp");
    let idx64 = ctx.module.u_convert(u64_ty, clamped).expect("smem idx64");
    let c2_u64 = ctx.module.constant_bit64(u64_ty, 2);
    let mut byte_off = ctx
        .module
        .shift_left_logical(u64_ty, idx64, c2_u64)
        .expect("smem byte_off");
    if base_off != 0 {
        let base_c = ctx.module.constant_bit64(u64_ty, base_off);
        byte_off = ctx
            .module
            .i_add(u64_ty, byte_off, base_c)
            .expect("smem base_off");
    }
    let elem_addr = ctx
        .module
        .i_add(u64_ty, wg_base, byte_off)
        .expect("smem addr");
    let blk_ptr = ctx
        .module
        .convert_u_to_ptr(u32_block_ptr, elem_addr)
        .expect("smem u2p");
    let c0_s32 = ctx.module.constant_bit32(s32_ty, 0);
    ctx.module
        .access_chain(u32_field_ptr, blk_ptr, [c0_s32])
        .expect("smem ac")
}

fn gen_load_or_store(
    ctx: &mut CodeGenContext<'_>,
    inst: Instruction,
    sources: &[NodeId],
    sources_count: usize,
    storage_kind: StorageKind,
    is_store: bool,
) -> OperationResult {
    if storage_kind == StorageKind::SharedMemory
        && ctx.current_shared_mem_bda_base.is_some()
        && ctx
            .shared_mem_bda_layout
            .contains_key(&ctx.arena.operand(sources[0]).value)
    {
        let binding_id = ctx.arena.operand(sources[0]).value;
        let var_type = ctx.properties.shared_memories()[&binding_id].mem_type
            & AggregateType::ELEMENT_TYPE_MASK;
        let min_indexed = if is_store { 3 } else { 2 };
        let word_idx = if sources_count >= min_indexed {
            ctx.get_u32(sources[1])
        } else {
            let u32_ty = ctx.type_u32();
            ctx.module.constant_bit32(u32_ty, 0)
        };
        let ptr = gen_shared_mem_bda_ptr(ctx, binding_id, word_idx);
        let u32_ty = ctx.type_u32();
        if is_store {
            let val = ctx.get_u32(sources[sources_count - 1]);
            ctx.module
                .store_aligned(ptr, val, 4)
                .expect("smem bda store");
            return OperationResult::INVALID;
        }
        let raw = ctx
            .module
            .load_aligned(u32_ty, ptr, 4)
            .expect("smem bda load");
        let typed = ctx.bitcast_if_needed(var_type, AggregateType::U32, raw);
        return OperationResult::new(var_type, typed);
    }

    let cb_cache_key = if !is_store
        && storage_kind == StorageKind::ConstantBuffer
        && (1..=4).contains(&sources_count)
    {
        let mut vals = [0i32; 4];
        let mut all_const = true;
        for (i, &src) in sources[..sources_count].iter().enumerate() {
            match ctx.arena.get(src) {
                AstNodeData::Operand(o) if o.op_type == OperandType::Constant => {
                    vals[i] = o.value;
                }
                _ => {
                    all_const = false;
                    break;
                }
            }
        }
        if all_const {
            Some((sources_count as u8, vals[0], vals[1], vals[2], vals[3]))
        } else {
            None
        }
    } else {
        None
    };

    if let Some(key) = cb_cache_key {
        if let Some((cached, cached_ty)) = ctx.get_cached_cb_load(key) {
            return OperationResult::new(cached_ty, cached);
        }
    }

    // `BuiltIn::HelperInvocation` keeps its initial value after a demote.
    if ctx.uses_demote
        && !is_store
        && storage_kind == StorageKind::Input
        && ctx.arena.operand(sources[0]).value == IoVariable::ThreadKill as i32
    {
        let bool_ty = ctx.module.type_bool();
        let r = ctx
            .module
            .is_helper_invocation_ext(bool_ty)
            .expect("is_helper_invocation_ext");
        return OperationResult::new(AggregateType::BOOL, r);
    }

    let (pointer, var_type) = get_storage_pointer(ctx, inst, sources, sources_count, storage_kind);
    if is_store {
        let val = ctx.get(var_type, sources[sources_count - 1]);
        ctx.module.store(pointer, val, None).expect("store");
        OperationResult::INVALID
    } else {
        let rt = ctx.get_type(var_type, 1);
        let r = ctx.module.load(rt, pointer, None).expect("load");
        if let Some(key) = cb_cache_key {
            ctx.cache_cb_load(key, r, var_type);
        }
        OperationResult::new(var_type, r)
    }
}

// ---------------------------------------------------------------------------
// Atomic memory operations
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn gen_atomic_mem(
    ctx: &mut CodeGenContext<'_>,
    inst: Instruction,
    sources: &[NodeId],
    sources_count: usize,
    storage_kind: StorageKind,
    index: i32,
    emit: AtomicFn,
) -> OperationResult {
    let _ = index;
    if storage_kind == StorageKind::SharedMemory
        && ctx.current_shared_mem_bda_base.is_some()
        && ctx
            .shared_mem_bda_layout
            .contains_key(&ctx.arena.operand(sources[0]).value)
    {
        let binding_id = ctx.arena.operand(sources[0]).value;
        let var_type = ctx.properties.shared_memories()[&binding_id].mem_type
            & AggregateType::ELEMENT_TYPE_MASK;
        let word_idx = if sources_count >= 3 {
            ctx.get_u32(sources[1])
        } else {
            let u32_ty = ctx.type_u32();
            ctx.module.constant_bit32(u32_ty, 0)
        };
        let ptr = gen_shared_mem_bda_ptr(ctx, binding_id, word_idx);
        let value = ctx.get_u32(sources[sources_count - 1]);
        let u32_ty = ctx.type_u32();
        let scope_dev = ctx
            .module
            .constant_bit32(u32_ty, spirv::Scope::Device as u32);
        let sem = ctx.module.constant_bit32(
            u32_ty,
            (spirv::MemorySemantics::ACQUIRE_RELEASE | spirv::MemorySemantics::UNIFORM_MEMORY)
                .bits(),
        );
        let raw = emit(&mut ctx.module, u32_ty, ptr, scope_dev, sem, value).expect("smem atomic");
        let typed = ctx.bitcast_if_needed(var_type, AggregateType::U32, raw);
        return OperationResult::new(var_type, typed);
    }

    let (ptr, var_type) = get_storage_pointer(ctx, inst, sources, sources_count, storage_kind);
    let value = ctx.get(var_type, sources[sources_count - 1]);
    let u32_ty = ctx.type_u32();
    let scope = if storage_kind == StorageKind::SharedMemory {
        spirv::Scope::Workgroup as u32
    } else {
        spirv::Scope::Device as u32
    };
    let scope_id = ctx.module.constant_bit32(u32_ty, scope);
    let zero = ctx
        .module
        .constant_bit32(u32_ty, spirv::MemorySemantics::NONE.bits());
    let rt = ctx.get_type(var_type, 1);
    OperationResult::new(
        var_type,
        emit(&mut ctx.module, rt, ptr, scope_id, zero, value).expect("atomic"),
    )
}

fn gen_atomic_mem_cas(
    ctx: &mut CodeGenContext<'_>,
    inst: Instruction,
    sources: &[NodeId],
    sources_count: usize,
    storage_kind: StorageKind,
    index: i32,
) -> OperationResult {
    let _ = index;
    if storage_kind == StorageKind::SharedMemory
        && ctx.current_shared_mem_bda_base.is_some()
        && ctx
            .shared_mem_bda_layout
            .contains_key(&ctx.arena.operand(sources[0]).value)
    {
        let binding_id = ctx.arena.operand(sources[0]).value;
        let var_type = ctx.properties.shared_memories()[&binding_id].mem_type
            & AggregateType::ELEMENT_TYPE_MASK;
        let word_idx = if sources_count >= 4 {
            ctx.get_u32(sources[1])
        } else {
            let u32_ty = ctx.type_u32();
            ctx.module.constant_bit32(u32_ty, 0)
        };
        let ptr = gen_shared_mem_bda_ptr(ctx, binding_id, word_idx);
        let value0 = ctx.get_u32(sources[sources_count - 2]);
        let value1 = ctx.get_u32(sources[sources_count - 1]);
        let u32_ty = ctx.type_u32();
        let scope_dev = ctx
            .module
            .constant_bit32(u32_ty, spirv::Scope::Device as u32);
        let eq_sem = ctx.module.constant_bit32(
            u32_ty,
            (spirv::MemorySemantics::ACQUIRE_RELEASE | spirv::MemorySemantics::UNIFORM_MEMORY)
                .bits(),
        );
        // `VUID-StandaloneSpirv-UnequalMemorySemantics-10875` forbids `Release`
        // or `AcquireRelease` on the unequal path of `OpAtomicCompareExchange`.
        let neq_sem = ctx.module.constant_bit32(
            u32_ty,
            (spirv::MemorySemantics::ACQUIRE | spirv::MemorySemantics::UNIFORM_MEMORY).bits(),
        );
        let raw = ctx
            .module
            .atomic_compare_exchange(u32_ty, ptr, scope_dev, eq_sem, neq_sem, value1, value0)
            .expect("smem cas");
        let typed = ctx.bitcast_if_needed(var_type, AggregateType::U32, raw);
        return OperationResult::new(var_type, typed);
    }

    let (ptr, var_type) = get_storage_pointer(ctx, inst, sources, sources_count, storage_kind);
    let value0 = ctx.get(var_type, sources[sources_count - 2]);
    let value1 = ctx.get(var_type, sources[sources_count - 1]);
    let u32_ty = ctx.type_u32();
    let scope = if storage_kind == StorageKind::SharedMemory {
        spirv::Scope::Workgroup as u32
    } else {
        spirv::Scope::Device as u32
    };
    let scope_id = ctx.module.constant_bit32(u32_ty, scope);
    let zero = ctx
        .module
        .constant_bit32(u32_ty, spirv::MemorySemantics::NONE.bits());
    let rt = ctx.get_type(var_type, 1);
    let r = ctx
        .module
        .atomic_compare_exchange(rt, ptr, scope_id, zero, zero, value1, value0)
        .expect("cas");
    OperationResult::new(var_type, r)
}

// ---------------------------------------------------------------------------
// Storage pointer resolution
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_lines)]
fn get_storage_pointer(
    ctx: &mut CodeGenContext<'_>,
    inst: Instruction,
    sources: &[NodeId],
    sources_count: usize,
    storage_kind: StorageKind,
) -> (Word, AggregateType) {
    let mut si: usize = 0;
    let mut per_vertex_built_in: Option<IoVariable> = None;
    let base_obj: Word;
    let var_type: AggregateType;
    let storage_class: spirv::StorageClass;

    match storage_kind {
        StorageKind::ConstantBuffer | StorageKind::StorageBuffer => {
            let binding_data = ctx.arena.operand(sources[si]);
            si += 1;
            let field_data = ctx.arena.operand(sources[si]);

            let buffer = if storage_kind == StorageKind::ConstantBuffer {
                &ctx.properties.constant_buffers()[&binding_data.value]
            } else {
                &ctx.properties.storage_buffers()[&binding_data.value]
            };
            let field = buffer
                .buffer_type
                .fields
                .get(field_data.value as usize)
                .unwrap_or_else(|| {
                    let srcs: Vec<_> = sources
                        .iter()
                        .take(sources_count)
                        .map(|&s| {
                            let d = ctx.arena.operand(s);
                            (d.op_type, d.value)
                        })
                        .collect();
                    panic!(
                        "{storage_kind:?} binding {} field {} out of range ({} fields declared); \
                         {inst:?} sources: {srcs:?}",
                        binding_data.value,
                        field_data.value,
                        buffer.buffer_type.fields.len()
                    )
                });

            storage_class = spirv::StorageClass::Uniform;
            var_type = field.field_type & AggregateType::ELEMENT_TYPE_MASK;
            base_obj = if storage_kind == StorageKind::ConstantBuffer {
                ctx.constant_buffers[&binding_data.value]
            } else {
                ctx.storage_buffers[&binding_data.value]
            };
        }
        StorageKind::LocalMemory | StorageKind::SharedMemory => {
            let binding_data = ctx.arena.operand(sources[si]);
            si += 1;

            if storage_kind == StorageKind::LocalMemory {
                storage_class = spirv::StorageClass::Private;
                var_type = ctx.properties.local_memories()[&binding_data.value].mem_type
                    & AggregateType::ELEMENT_TYPE_MASK;
                base_obj = ctx.local_memories[&binding_data.value];
            } else {
                storage_class = spirv::StorageClass::Workgroup;
                var_type = ctx.properties.shared_memories()[&binding_data.value].mem_type
                    & AggregateType::ELEMENT_TYPE_MASK;
                base_obj = ctx.shared_memories[&binding_data.value];
            }
        }
        StorageKind::Input
        | StorageKind::InputPerPatch
        | StorageKind::Output
        | StorageKind::OutputPerPatch => {
            let var_id_data = ctx.arena.operand(sources[si]);
            si += 1;
            let io_variable = IoVariable::from_i32(var_id_data.value).expect("valid IoVariable");
            let is_output = storage_kind.is_output();
            let is_per_patch = storage_kind.is_per_patch();
            let mut location: i32 = 0;
            let mut component: i32 = 0;

            if ctx
                .definitions
                .has_per_location_input_or_output(io_variable, is_output)
            {
                let vec_data = ctx.arena.operand(sources[si]);
                si += 1;
                location = vec_data.value;

                if si < sources_count {
                    let elem_data = ctx.arena.operand(sources[si]);
                    if elem_data.op_type == OperandType::Constant
                        && ctx.definitions.has_per_location_input_or_output_component(
                            io_variable,
                            location,
                            elem_data.value,
                            is_output,
                        )
                    {
                        component = elem_data.value;
                        si += 1;
                    }
                }
            }

            let actual_io_variable;
            let vt;
            let mut is_legacy_private = false;

            if io_variable == IoVariable::UserDefined {
                vt = ctx
                    .definitions
                    .get_user_defined_type(location as usize, is_output);
                actual_io_variable = io_variable;
            } else if io_variable == IoVariable::FragmentOutputColor {
                vt = ctx
                    .definitions
                    .get_fragment_output_color_type(location as usize);
                actual_io_variable = io_variable;
            } else if let Some((_, built_in_type)) = io_map::get_spirv_built_in(io_variable) {
                // Fragment shaders have no gl_PerVertex block, only separate variables.
                if ctx.definitions.stage.is_vtg() && io_map::is_per_vertex_built_in(io_variable) {
                    per_vertex_built_in = Some(io_variable);
                    actual_io_variable = IoVariable::Position;
                } else {
                    actual_io_variable = io_variable;
                }
                vt = built_in_type;
            } else {
                // Legacy OpenGL compatibility I/O variable emitted as Private in declarations.rs.
                is_legacy_private = true;
                actual_io_variable = io_variable;
                vt = match io_variable {
                    IoVariable::FogCoord => AggregateType::FP32,
                    _ => AggregateType::VECTOR4 | AggregateType::FP32,
                };
            }

            var_type = vt & AggregateType::ELEMENT_TYPE_MASK;
            storage_class = if is_legacy_private {
                spirv::StorageClass::Private
            } else if is_output {
                spirv::StorageClass::Output
            } else {
                spirv::StorageClass::Input
            };

            let io_def = IoDefinition::new(storage_kind, actual_io_variable, location, component);
            let dict = if is_per_patch {
                if is_output {
                    &ctx.outputs_per_patch
                } else {
                    &ctx.inputs_per_patch
                }
            } else if is_output {
                &ctx.outputs
            } else {
                &ctx.inputs
            };
            base_obj = dict[&io_def];
        }
        _ => panic!(
            "unsupported storage kind {storage_kind:?} on {inst:?} (sources_count={sources_count})"
        ),
    }

    let is_store_or_atomic = inst.opcode() == Instruction::STORE.opcode() || inst.is_atomic();
    let inputs_count = if is_store_or_atomic {
        sources_count - 1
    } else {
        sources_count
    } - si;

    // Handle per-vertex built-in access (gl_PerVertex struct)
    if let Some(pv_built_in) = per_vertex_built_in {
        let field_index = io_map::get_per_vertex_struct_field_index(pv_built_in);
        // The struct field index is an EXTRA index on top of the operand
        // indices (C# allocates `inputsCount + 1` and fills the rest from
        // the remaining sources).
        let mut indexes: Vec<Word> = Vec::with_capacity(inputs_count + 1);

        if io_map::is_per_vertex_array_built_in(storage_kind, ctx.definitions.stage) {
            indexes.push(ctx.get(AggregateType::S32, sources[si]));
            si += 1;
        }

        let s32_ty = ctx.type_s32();
        indexes.push(ctx.module.constant_bit32(s32_ty, field_index));

        while indexes.len() < inputs_count + 1 {
            indexes.push(ctx.get(AggregateType::S32, sources[si]));
            si += 1;
        }

        let vt = ctx.get_type(var_type, 1);
        let ptr_type = ctx.module.type_pointer(None, storage_class, vt);
        let pointer = ctx
            .module
            .access_chain(ptr_type, base_obj, &indexes)
            .expect("access_chain");
        return (pointer, var_type);
    }

    // Subtract CAS extra source
    let inputs_count = if inst.opcode() == Instruction::ATOMIC_COMPARE_AND_SWAP.opcode() {
        inputs_count - 1
    } else {
        inputs_count
    };

    let vt = ctx.get_type(var_type, 1);
    let ptr_type = ctx.module.type_pointer(None, storage_class, vt);

    let pointer = if inputs_count == 0 {
        base_obj
    } else {
        let mut indexes = Vec::with_capacity(inputs_count);
        for i in 0..inputs_count {
            indexes.push(ctx.get(AggregateType::S32, sources[si + i]));
        }
        ctx.module
            .access_chain(ptr_type, base_obj, &indexes)
            .expect("access_chain")
    };

    (pointer, var_type)
}

fn get_scalar_input(ctx: &mut CodeGenContext<'_>, io_variable: IoVariable) -> Word {
    let (_, var_type) = io_map::get_spirv_built_in(io_variable).expect("built-in");
    let vt = var_type & AggregateType::ELEMENT_TYPE_MASK;
    let io_def = IoDefinition::simple(StorageKind::Input, io_variable);
    let rt = ctx.get_type(vt, 1);
    ctx.module
        .load(rt, ctx.inputs[&io_def], None)
        .expect("load")
}

// ---------------------------------------------------------------------------
// Image / Texture operations
// ---------------------------------------------------------------------------

/// Decorates a descriptor-array access or load with `NonUniform` when the host
/// supports `SPV_EXT_descriptor_indexing` (mirrors Ryubing 1.4.8
/// `Instructions.MarkNonUniform`).
fn mark_non_uniform(
    ctx: &mut CodeGenContext<'_>,
    inst: Word,
    is_texel_buffer: bool,
    is_storage: bool,
) {
    if ctx.host_capabilities.supports_shader_non_uniform_indexing {
        if !ctx.was_non_uniform_access_declared {
            ctx.require_extension("SPV_EXT_descriptor_indexing");
            ctx.require_capability(spirv::Capability::ShaderNonUniform);
            ctx.require_capability(spirv::Capability::SampledImageArrayNonUniformIndexing);
            ctx.require_capability(spirv::Capability::StorageImageArrayNonUniformIndexing);
            ctx.was_non_uniform_access_declared = true;
        }
        if is_texel_buffer {
            let cap = if is_storage {
                spirv::Capability::StorageTexelBufferArrayNonUniformIndexing
            } else {
                spirv::Capability::UniformTexelBufferArrayNonUniformIndexing
            };
            ctx.require_capability(cap);
        }
        ctx.module.decorate(inst, spirv::Decoration::NonUniform, []);
    }
}

/// Returns a `NonUniform`-decorated copy of a dynamic descriptor-array index so
/// `SPV_EXT_descriptor_indexing` consumers (such as Intel's SPIR-V compiler)
/// treat both the index operand and resulting pointer/image as dynamically
/// non-uniform without mutating a shared SSA value.
fn make_non_uniform_index(
    ctx: &mut CodeGenContext<'_>,
    idx: Word,
    is_texel_buffer: bool,
    is_storage: bool,
) -> Word {
    if ctx.host_capabilities.supports_shader_non_uniform_indexing {
        let s32_ty = ctx.type_s32();
        let copy = ctx.module.copy_object(s32_ty, idx).expect("copy_object");
        mark_non_uniform(ctx, copy, is_texel_buffer, is_storage);
        copy
    } else {
        idx
    }
}

/// Instructions whose result depends only on their operands.
const UNIFORM_INDEX_OPS: [Instruction; 31] = [
    Instruction::ADD,
    Instruction::BITFIELD_EXTRACT_S32,
    Instruction::BITFIELD_EXTRACT_U32,
    Instruction::BITFIELD_INSERT,
    Instruction::BITWISE_AND,
    Instruction::BITWISE_EXCLUSIVE_OR,
    Instruction::BITWISE_NOT,
    Instruction::BITWISE_OR,
    Instruction::COMPARE_EQUAL,
    Instruction::COMPARE_GREATER,
    Instruction::COMPARE_GREATER_OR_EQUAL,
    Instruction::COMPARE_GREATER_OR_EQUAL_U32,
    Instruction::COMPARE_GREATER_U32,
    Instruction::COMPARE_LESS,
    Instruction::COMPARE_LESS_OR_EQUAL,
    Instruction::COMPARE_LESS_OR_EQUAL_U32,
    Instruction::COMPARE_LESS_U32,
    Instruction::COMPARE_NOT_EQUAL,
    Instruction::CONDITIONAL_SELECT,
    Instruction::LOGICAL_AND,
    Instruction::LOGICAL_NOT,
    Instruction::LOGICAL_OR,
    Instruction::MAXIMUM,
    Instruction::MAXIMUM_U32,
    Instruction::MINIMUM,
    Instruction::MINIMUM_U32,
    Instruction::MULTIPLY,
    Instruction::SHIFT_LEFT,
    Instruction::SHIFT_RIGHT_S32,
    Instruction::SHIFT_RIGHT_U32,
    Instruction::SUBTRACT,
];

/// Returns `true` only when `node` provably has the same value in every
/// invocation of the draw or dispatch: an expression over constants, constant
/// buffers, and storage buffers the shader never writes. Loop-carried and
/// multiply-assigned locals, stage inputs and helper calls are all rejected.
pub fn is_trivially_uniform_index(ctx: &CodeGenContext<'_>, node: NodeId) -> bool {
    match ctx.arena.get(node) {
        AstNodeData::Operand(o) => match o.op_type {
            OperandType::Constant => true,
            OperandType::LocalVariable => ctx.is_uniform_ssa_local(node),
            _ => false,
        },
        AstNodeData::Operation {
            inst,
            storage_kind,
            sources,
            sources_count,
            ..
        } => {
            let opc = inst.opcode();
            let is_pure = if opc == Instruction::LOAD.opcode() {
                match storage_kind {
                    StorageKind::ConstantBuffer => true,
                    StorageKind::StorageBuffer => !ctx.writes_buffers,
                    _ => false,
                }
            } else {
                UNIFORM_INDEX_OPS.iter().any(|op| op.opcode() == opc)
            };
            is_pure
                && *sources_count == sources.len()
                && sources.iter().all(|&s| is_trivially_uniform_index(ctx, s))
        }
        _ => false,
    }
}

/// Evaluates descriptor-array index `node`, returning it together with whether
/// everything derived from it must be decorated `NonUniform`.
///
/// `NonUniform` makes drivers wrap the access in a per-lane waterfall loop, so it
/// is skipped for indices proven dynamically uniform.
fn gen_descriptor_index(
    ctx: &mut CodeGenContext<'_>,
    node: NodeId,
    sampler_type: SamplerType,
    is_storage: bool,
) -> (Word, bool) {
    let index = ctx.get(AggregateType::S32, node);
    if !ctx.host_capabilities.supports_shader_non_uniform_indexing
        || constant_value(ctx, node).is_some()
    {
        return (index, false);
    }
    // Uniform dynamic indexing of texel buffer arrays needs a separate Vulkan 1.2
    // feature the backend does not enable, so those stay `NonUniform`.
    let is_texel_buffer = sampler_type.base_type() == SamplerType::TEXTURE_BUFFER.bits();
    if !is_texel_buffer && is_trivially_uniform_index(ctx, node) {
        let cap = if is_storage {
            spirv::Capability::StorageImageArrayDynamicIndexing
        } else {
            spirv::Capability::SampledImageArrayDynamicIndexing
        };
        if !ctx.dynamic_indexing_caps.contains(&cap) {
            ctx.dynamic_indexing_caps.push(cap);
            ctx.module.add_capability(cap);
        }
        return (index, false);
    }
    (
        make_non_uniform_index(ctx, index, is_texel_buffer, is_storage),
        true,
    )
}

fn gen_image_atomic(
    ctx: &mut CodeGenContext<'_>,
    sources: &[NodeId],
    sources_count: usize,
    tex_data: &AstTextureOperationData,
) -> OperationResult {
    let component_type: AggregateType = tex_data.format.component_type().into();
    let is_array = tex_data.sampler_type.is_array();
    let is_texel_buffer = tex_data.sampler_type.base_type() == SamplerType::TEXTURE_BUFFER.bits();
    let mut si: usize = 0;

    let pair = SetBindingPair::new(tex_data.set, tex_data.binding);
    let declaration = ctx.images[&pair];
    let mut image = declaration.image;
    let result_type_word = ctx.get_type(component_type, 1);
    let image_ptr_type =
        ctx.module
            .type_pointer(None, spirv::StorageClass::Image, result_type_word);

    if declaration.is_indexed {
        let (tex_index, non_uniform) =
            gen_descriptor_index(ctx, sources[si], tex_data.sampler_type, true);
        si += 1;
        image = ctx
            .module
            .access_chain(declaration.image_pointer_type, image, [tex_index])
            .expect("ac");
        if non_uniform {
            mark_non_uniform(ctx, image, is_texel_buffer, true);
        }
    }

    let coords_count = tex_data.sampler_type.dimensions() as usize;
    let p_count = coords_count + usize::from(is_array);

    let p_coords = assemble_int_coords(ctx, sources, &mut si, p_count);

    let value = ctx.get(component_type, sources[si]);
    si += 1;

    let u32_ty = ctx.type_u32();
    let zero_const = ctx.module.constant_bit32(u32_ty, 0);
    let pointer = ctx
        .module
        .image_texel_pointer(image_ptr_type, image, p_coords, zero_const)
        .expect("itp");
    let one = ctx.module.constant_bit32(u32_ty, 1);
    let zero = ctx.module.constant_bit32(u32_ty, 0);

    let atomic_flags = tex_data.flags & TextureFlags::ATOMIC_MASK;
    let result = if atomic_flags == TextureFlags::ADD {
        ctx.module
            .atomic_i_add(result_type_word, pointer, one, zero, value)
            .expect("atomic")
    } else if atomic_flags == TextureFlags::MINIMUM {
        if component_type == AggregateType::S32 {
            ctx.module
                .atomic_s_min(result_type_word, pointer, one, zero, value)
                .expect("atomic")
        } else {
            ctx.module
                .atomic_u_min(result_type_word, pointer, one, zero, value)
                .expect("atomic")
        }
    } else if atomic_flags == TextureFlags::MAXIMUM {
        if component_type == AggregateType::S32 {
            ctx.module
                .atomic_s_max(result_type_word, pointer, one, zero, value)
                .expect("atomic")
        } else {
            ctx.module
                .atomic_u_max(result_type_word, pointer, one, zero, value)
                .expect("atomic")
        }
    } else if atomic_flags == TextureFlags::INCREMENT {
        ctx.module
            .atomic_i_increment(result_type_word, pointer, one, zero)
            .expect("atomic")
    } else if atomic_flags == TextureFlags::DECREMENT {
        ctx.module
            .atomic_i_decrement(result_type_word, pointer, one, zero)
            .expect("atomic")
    } else if atomic_flags == TextureFlags::BITWISE_AND {
        ctx.module
            .atomic_and(result_type_word, pointer, one, zero, value)
            .expect("atomic")
    } else if atomic_flags == TextureFlags::BITWISE_OR {
        ctx.module
            .atomic_or(result_type_word, pointer, one, zero, value)
            .expect("atomic")
    } else if atomic_flags == TextureFlags::BITWISE_XOR {
        ctx.module
            .atomic_xor(result_type_word, pointer, one, zero, value)
            .expect("atomic")
    } else if atomic_flags == TextureFlags::SWAP {
        ctx.module
            .atomic_exchange(result_type_word, pointer, one, zero, value)
            .expect("atomic")
    } else if atomic_flags == TextureFlags::CAS {
        let comparator = ctx.get(component_type, sources[si]);
        let _ = sources_count;
        ctx.module
            .atomic_compare_exchange(
                result_type_word,
                pointer,
                one,
                zero,
                zero,
                comparator,
                value,
            )
            .expect("cas")
    } else {
        ctx.module
            .atomic_i_add(result_type_word, pointer, one, zero, value)
            .expect("atomic")
    };

    OperationResult::new(component_type, result)
}

fn gen_image_load(
    ctx: &mut CodeGenContext<'_>,
    sources: &[NodeId],
    index: i32,
    tex_data: &AstTextureOperationData,
) -> OperationResult {
    let component_type: AggregateType = tex_data.format.component_type().into();
    let is_array = tex_data.sampler_type.is_array();
    let is_texel_buffer = tex_data.sampler_type.base_type() == SamplerType::TEXTURE_BUFFER.bits();
    let mut si: usize = 0;

    let pair = SetBindingPair::new(tex_data.set, tex_data.binding);
    let declaration = ctx.images[&pair];
    let mut image = declaration.image;

    let mut non_uniform = false;
    if declaration.is_indexed {
        let (tex_index, needs_decoration) =
            gen_descriptor_index(ctx, sources[si], tex_data.sampler_type, true);
        non_uniform = needs_decoration;
        si += 1;
        image = ctx
            .module
            .access_chain(declaration.image_pointer_type, image, [tex_index])
            .expect("ac");
        if non_uniform {
            mark_non_uniform(ctx, image, is_texel_buffer, true);
        }
    }

    image = ctx
        .module
        .load(declaration.image_type, image, None)
        .expect("load");
    if non_uniform {
        mark_non_uniform(ctx, image, is_texel_buffer, true);
    }

    let coords_count = tex_data.sampler_type.dimensions() as usize;
    let p_count = coords_count + usize::from(is_array);
    let p_coords = assemble_int_coords(ctx, sources, &mut si, p_count);

    let img_comp_ty = ctx.get_type(component_type, 1);
    let vec4_ty = ctx.module.type_vector(img_comp_ty, 4);

    let texel = ctx
        .module
        .image_read(
            vec4_ty,
            image,
            p_coords,
            Some(spirv::ImageOperands::NONE),
            [] as [Operand; 0],
        )
        .expect("image_read");
    let swizzled_type = component_type.with_vector_count((index as u32).count_ones());
    let result = get_swizzled_result(ctx, texel, swizzled_type, index);

    OperationResult::new(swizzled_type, result)
}

fn gen_image_store(
    ctx: &mut CodeGenContext<'_>,
    sources: &[NodeId],
    sources_count: usize,
    tex_data: &AstTextureOperationData,
) -> OperationResult {
    let is_array = tex_data.sampler_type.is_array();
    let is_texel_buffer = tex_data.sampler_type.base_type() == SamplerType::TEXTURE_BUFFER.bits();
    let mut si: usize = 0;

    let pair = SetBindingPair::new(tex_data.set, tex_data.binding);
    let declaration = ctx.images[&pair];
    let mut image = declaration.image;

    let mut non_uniform = false;
    if declaration.is_indexed {
        let (tex_index, needs_decoration) =
            gen_descriptor_index(ctx, sources[si], tex_data.sampler_type, true);
        non_uniform = needs_decoration;
        si += 1;
        image = ctx
            .module
            .access_chain(declaration.image_pointer_type, image, [tex_index])
            .expect("ac");
        if non_uniform {
            mark_non_uniform(ctx, image, is_texel_buffer, true);
        }
    }

    image = ctx
        .module
        .load(declaration.image_type, image, None)
        .expect("load");
    if non_uniform {
        mark_non_uniform(ctx, image, is_texel_buffer, true);
    }

    let coords_count = tex_data.sampler_type.dimensions() as usize;
    let p_count = coords_count + usize::from(is_array);
    let p_coords = assemble_int_coords(ctx, sources, &mut si, p_count);

    let component_type: AggregateType = tex_data.format.component_type().into();
    const COMPONENTS_COUNT: usize = 4;

    let zero_value = {
        let ty = ctx.get_type(component_type, 1);
        let bits = if component_type == AggregateType::FP32 {
            0_f32.to_bits()
        } else {
            0
        };
        ctx.module.constant_bit32(ty, bits)
    };

    let mut c_elems = Vec::with_capacity(COMPONENTS_COUNT);
    for _ in 0..COMPONENTS_COUNT {
        if si < sources_count {
            c_elems.push(ctx.get(component_type, sources[si]));
            si += 1;
        } else {
            c_elems.push(zero_value);
        }
    }

    let comp_ty = ctx.get_type(component_type, 1);
    let vec4_ty = ctx.module.type_vector(comp_ty, COMPONENTS_COUNT as u32);
    let texel = ctx
        .module
        .composite_construct(vec4_ty, &c_elems)
        .expect("cc");

    ctx.module
        .image_write(
            image,
            p_coords,
            texel,
            Some(spirv::ImageOperands::NONE),
            [] as [Operand; 0],
        )
        .expect("image_write");
    OperationResult::INVALID
}

/// Maximum magnitude considered [`FloatRange::Bounded`] (`2^32`), chosen so
/// a single `+`, `-`, `*`, or `fma` of bounded operands (`<= 2^64 + 2^32`)
/// cannot overflow `f32::MAX` (`~3.4e38`) to `±Inf` or produce `NaN`.
const FINITE_BOUNDED_LIMIT: f32 = 4_294_967_296.0;

/// Returns `Some(range)` when `node` evaluated as FP32 is provably finite
/// (never `NaN` or `±Inf`). Conservative: returns `None` for arbitrary inputs,
/// buffer/texture loads, divisions, non-SSA locals, and function calls.
#[allow(clippy::too_many_lines)]
pub fn fp32_finite_bound(ctx: &CodeGenContext<'_>, node: NodeId) -> Option<FloatRange> {
    match ctx.arena.get(node) {
        AstNodeData::Operand(o) => match o.op_type {
            OperandType::Constant => {
                let f = f32::from_bits(o.value as u32);
                if !f.is_finite() {
                    None
                } else if f.abs() <= FINITE_BOUNDED_LIMIT {
                    Some(FloatRange::Bounded)
                } else {
                    Some(FloatRange::Finite)
                }
            }
            OperandType::Undefined => Some(FloatRange::Bounded),
            OperandType::LocalVariable => ctx.get_finite_fp32_ssa_local(node),
            _ => None,
        },
        AstNodeData::Operation {
            inst,
            storage_kind,
            sources,
            sources_count,
            ..
        } => {
            let opc = inst.opcode();
            let srcs = &sources[..(*sources_count).min(sources.len())];

            if opc == Instruction::CONVERT_S32_TO_FP32.opcode()
                || opc == Instruction::CONVERT_U32_TO_FP32.opcode()
            {
                return Some(FloatRange::Bounded);
            }

            if opc == Instruction::LOAD.opcode() && *storage_kind == StorageKind::Input {
                // `gl_FragCoord.x` / `.y` are hardware pixel centers in `[0.5, maxFbSize]`.
                // User-defined fragment inputs can carry NaN from vertex shaders and are rejected.
                if srcs.len() >= 2 {
                    let var_is_frag_coord = matches!(
                        ctx.arena.get(srcs[0]),
                        AstNodeData::Operand(o)
                            if o.op_type == OperandType::Constant
                                && o.value == IoVariable::FragmentCoord as i32
                    );
                    let comp_is_xy = matches!(
                        ctx.arena.get(srcs[1]),
                        AstNodeData::Operand(o)
                            if o.op_type == OperandType::Constant && (o.value == 0 || o.value == 1)
                    );
                    if var_is_frag_coord && comp_is_xy {
                        return Some(FloatRange::Bounded);
                    }
                }
                return None;
            }

            if !inst.contains(Instruction::FP32) {
                return None;
            }

            if opc == Instruction::CLAMP.opcode() && srcs.len() >= 3 {
                // `gen_clamp` emits `NMin(NMax(a, lo), hi)`, which turns NaN and
                // ±Inf into finite values whenever both bounds are finite.
                let lo = fp32_finite_bound(ctx, srcs[1])?;
                let hi = fp32_finite_bound(ctx, srcs[2])?;
                return Some(lo.min(hi));
            }

            if (opc == Instruction::ABSOLUTE.opcode()
                || opc == Instruction::NEGATE.opcode()
                || opc == Instruction::FLOOR.opcode()
                || opc == Instruction::CEILING.opcode()
                || opc == Instruction::ROUND.opcode()
                || opc == Instruction::TRUNCATE.opcode())
                && !srcs.is_empty()
            {
                return fp32_finite_bound(ctx, srcs[0]);
            }

            if (opc == Instruction::SINE.opcode() || opc == Instruction::COSINE.opcode())
                && !srcs.is_empty()
            {
                let _ = fp32_finite_bound(ctx, srcs[0])?;
                return Some(FloatRange::Bounded);
            }

            if (opc == Instruction::MINIMUM.opcode() || opc == Instruction::MAXIMUM.opcode())
                && srcs.len() >= 2
            {
                if let (Some(a), Some(b)) = (
                    fp32_finite_bound(ctx, srcs[0]),
                    fp32_finite_bound(ctx, srcs[1]),
                ) {
                    return Some(a.min(b));
                }
                // Recognize `NMin(NMax(x, lo), hi)` and `NMax(NMin(x, hi), lo)`.
                let other_opc = if opc == Instruction::MINIMUM.opcode() {
                    Instruction::MAXIMUM.opcode()
                } else {
                    Instruction::MINIMUM.opcode()
                };
                for (outer_bound_idx, inner_idx) in [(1usize, 0usize), (0usize, 1usize)] {
                    if let Some(outer_b) = fp32_finite_bound(ctx, srcs[outer_bound_idx]) {
                        if let AstNodeData::Operation {
                            inst: inner_inst,
                            sources: inner_srcs,
                            sources_count: inner_cnt,
                            ..
                        } = ctx.arena.get(srcs[inner_idx])
                        {
                            if inner_inst.contains(Instruction::FP32)
                                && inner_inst.opcode() == other_opc
                            {
                                let isrcs = &inner_srcs[..(*inner_cnt).min(inner_srcs.len())];
                                if isrcs.len() >= 2 {
                                    if let Some(inner_b) = fp32_finite_bound(ctx, isrcs[0])
                                        .or_else(|| fp32_finite_bound(ctx, isrcs[1]))
                                    {
                                        return Some(outer_b.min(inner_b));
                                    }
                                }
                            }
                        }
                    }
                }
                return None;
            }

            if opc == Instruction::CONDITIONAL_SELECT.opcode() && srcs.len() >= 3 {
                let t = fp32_finite_bound(ctx, srcs[1])?;
                let f = fp32_finite_bound(ctx, srcs[2])?;
                return Some(t.min(f));
            }

            if (opc == Instruction::ADD.opcode()
                || opc == Instruction::SUBTRACT.opcode()
                || opc == Instruction::MULTIPLY.opcode())
                && srcs.len() >= 2
            {
                let a = fp32_finite_bound(ctx, srcs[0])?;
                let b = fp32_finite_bound(ctx, srcs[1])?;
                if a == FloatRange::Bounded && b == FloatRange::Bounded {
                    return Some(FloatRange::Finite);
                }
                return None;
            }

            if opc == Instruction::FUSED_MULTIPLY_ADD.opcode() && srcs.len() >= 3 {
                let a = fp32_finite_bound(ctx, srcs[0])?;
                let b = fp32_finite_bound(ctx, srcs[1])?;
                let c = fp32_finite_bound(ctx, srcs[2])?;
                if a == FloatRange::Bounded && b == FloatRange::Bounded && c == FloatRange::Bounded
                {
                    return Some(FloatRange::Finite);
                }
                return None;
            }

            None
        }
        _ => None,
    }
}

fn gen_lod(
    ctx: &mut CodeGenContext<'_>,
    sources: &[NodeId],
    index: i32,
    tex_data: &AstTextureOperationData,
) -> OperationResult {
    let fp32_ty = ctx.type_fp32();
    if ctx.definitions.stage != crate::enums::ShaderStage::Fragment {
        // `OpImageQueryLod` needs the implicit derivatives of fragment shaders.
        let zero = ctx.module.constant_bit32(fp32_ty, 0_f32.to_bits());
        return OperationResult::new(AggregateType::FP32, zero);
    }

    let mut si: usize = 0;
    let pair = SetBindingPair::new(tex_data.set, tex_data.binding);
    let declaration = ctx.samplers[&pair];
    let (image, _) = load_sampled_image(ctx, tex_data, declaration, sources, &mut si);

    let p_count = tex_data.sampler_type.dimensions() as usize;

    let p_coords = assemble_fp_coords(ctx, sources, &mut si, p_count);

    ctx.require_capability(spirv::Capability::ImageQuery);
    let result_type = ctx.module.type_vector(fp32_ty, 2);
    let packed = ctx
        .module
        .image_query_lod(result_type, image, p_coords)
        .expect("lod");
    let r = ctx
        .module
        .composite_extract(fp32_ty, packed, [index as u32])
        .expect("extract");
    OperationResult::new(AggregateType::FP32, r)
}

#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn gen_texture_sample(
    ctx: &mut CodeGenContext<'_>,
    sources: &[NodeId],
    _sources_count: usize,
    index: i32,
    tex_data: &AstTextureOperationData,
) -> OperationResult {
    let is_gather = tex_data.flags.contains(TextureFlags::GATHER);
    let has_derivatives = tex_data.flags.contains(TextureFlags::DERIVATIVES);
    let int_coords = tex_data.flags.contains(TextureFlags::INT_COORDS);
    let has_lod_bias = tex_data.flags.contains(TextureFlags::LOD_BIAS);
    let mut has_lod_level = tex_data.flags.contains(TextureFlags::LOD_LEVEL);
    let has_offset = tex_data.flags.contains(TextureFlags::OFFSET);
    let has_offsets = tex_data.flags.contains(TextureFlags::OFFSETS);
    let is_array = tex_data.sampler_type.is_array();
    let is_multisample = tex_data.sampler_type.is_multisample();
    let is_shadow = tex_data.sampler_type.is_shadow();

    let mut si: usize = 0;
    let pair = SetBindingPair::new(tex_data.set, tex_data.binding);
    let declaration = ctx.samplers[&pair];
    let (mut image, non_uniform_image) =
        load_sampled_image(ctx, tex_data, declaration, sources, &mut si);

    let coords_count = tex_data.sampler_type.dimensions() as usize;
    let mut p_count = coords_count;
    let array_index_elem = if is_array {
        let idx = p_count;
        p_count += 1;
        Some(idx)
    } else {
        None
    };

    let fp32_ty = ctx.type_fp32();
    let s32_ty = ctx.type_s32();

    // Assemble coordinate vector and track provably-finite FP32 components so
    // we can skip redundant `OpIsNan` + `OpSelect` UV guards.
    let mut non_finite_count: usize = 0;
    let mut single_non_finite_idx: usize = 0;
    let mut p_coords = if p_count > 1 {
        let mut elems = Vec::with_capacity(p_count);
        for i in 0..p_count {
            if Some(i) == array_index_elem {
                let arr_idx = ctx.get(AggregateType::S32, sources[si]);
                si += 1;
                if int_coords {
                    elems.push(arr_idx);
                } else {
                    // `OpConvertSToF` from 32-bit int is always finite in `[-2^31, 2^31]`.
                    elems.push(ctx.module.convert_s_to_f(fp32_ty, arr_idx).expect("conv"));
                }
            } else if int_coords {
                elems.push(ctx.get(AggregateType::S32, sources[si]));
                si += 1;
            } else {
                let coord_node = sources[si];
                si += 1;
                if fp32_finite_bound(ctx, coord_node).is_none() {
                    non_finite_count += 1;
                    single_non_finite_idx = i;
                }
                elems.push(ctx.get(AggregateType::FP32, coord_node));
            }
        }
        if !int_coords && non_finite_count == 1 {
            let zero_scalar = ctx.module.constant_bit32(fp32_ty, 0_f32.to_bits());
            let bool_ty = ctx.module.type_bool();
            let raw = elems[single_non_finite_idx];
            let is_nan = ctx.module.is_nan(bool_ty, raw).expect("is_nan");
            elems[single_non_finite_idx] = ctx
                .module
                .select(fp32_ty, is_nan, zero_scalar, raw)
                .expect("select");
        }
        let coord_elem_ty = if int_coords { s32_ty } else { fp32_ty };
        let vec_type = ctx.module.type_vector(coord_elem_ty, p_count as u32);
        ctx.module
            .composite_construct(vec_type, &elems)
            .expect("cc")
    } else if int_coords {
        let v = ctx.get(AggregateType::S32, sources[si]);
        si += 1;
        v
    } else {
        let coord_node = sources[si];
        si += 1;
        if fp32_finite_bound(ctx, coord_node).is_none() {
            non_finite_count = 1;
        }
        ctx.get(AggregateType::FP32, coord_node)
    };

    // Sanitize NaN floating-point texture coordinates to 0.0 (mirrors Ryubing
    // 1.4.8 `Instructions.cs:1244-1259`, preventing undefined sampler NaN behavior).
    // Skip when all components are provably finite; when `p_count > 1` and only
    // a single lane may be NaN, that scalar lane was already sanitized above.
    let needs_vec_nan_guard =
        !int_coords && ((p_count == 1 && non_finite_count > 0) || non_finite_count >= 2);
    if needs_vec_nan_guard {
        let nf_type = if p_count > 1 {
            ctx.module.type_vector(fp32_ty, p_count as u32)
        } else {
            fp32_ty
        };
        let zero_scalar = ctx.module.constant_bit32(fp32_ty, 0_f32.to_bits());
        let nf_zero = if p_count > 1 {
            let elems = vec![zero_scalar; p_count];
            ctx.module.constant_composite(nf_type, elems)
        } else {
            zero_scalar
        };
        let bool_ty = ctx.module.type_bool();
        let nf_bool = if p_count > 1 {
            ctx.module.type_vector(bool_ty, p_count as u32)
        } else {
            bool_ty
        };
        let nan_mask = ctx.module.is_nan(nf_bool, p_coords).expect("is_nan");
        p_coords = ctx
            .module
            .select(nf_type, nan_mask, nf_zero, p_coords)
            .expect("select");
    }

    // Shadow depth reference
    let d_ref = if is_shadow {
        let v = ctx.get(AggregateType::FP32, sources[si]);
        si += 1;
        Some(v)
    } else {
        None
    };

    // Derivatives
    let derivatives: Option<(Word, Word)> = if has_derivatives {
        let dpdx = assemble_fp_coords(ctx, sources, &mut si, coords_count);
        let dpdy = assemble_fp_coords(ctx, sources, &mut si, coords_count);
        Some((dpdx, dpdy))
    } else {
        None
    };

    // Sample / LOD
    let mut sample: Option<Word> = None;
    let mut lod: Option<Word> = None;
    let mut lod_bias: Option<Word> = None;

    if is_multisample {
        sample = Some(ctx.get(AggregateType::S32, sources[si]));
        si += 1;
    } else if has_lod_level {
        let coord_type = if int_coords {
            AggregateType::S32
        } else {
            AggregateType::FP32
        };
        lod = Some(ctx.get(coord_type, sources[si]));
        si += 1;
    }

    // Offsets
    let (offsets, offsets_are_const, offsets_in_base_range): (Option<Vec<Word>>, bool, bool) =
        if has_offset {
            let (v, is_const, in_base) =
                assemble_int_offset_vector(ctx, sources, &mut si, coords_count);
            (Some(vec![v]), is_const, in_base)
        } else if has_offsets {
            let (o0, c0, b0) = assemble_int_offset_vector(ctx, sources, &mut si, coords_count);
            let (o1, c1, b1) = assemble_int_offset_vector(ctx, sources, &mut si, coords_count);
            let (o2, c2, b2) = assemble_int_offset_vector(ctx, sources, &mut si, coords_count);
            let (o3, c3, b3) = assemble_int_offset_vector(ctx, sources, &mut si, coords_count);
            (
                Some(vec![o0, o1, o2, o3]),
                c0 && c1 && c2 && c3,
                b0 && b1 && b2 && b3,
            )
        } else {
            (None, true, true)
        };

    // LOD bias
    if has_lod_bias {
        lod_bias = Some(ctx.get(AggregateType::FP32, sources[si]));
        si += 1;
    }

    // Implicit LOD fixup: only valid on fragment stage
    if !is_gather
        && !int_coords
        && !is_multisample
        && !has_lod_level
        && !has_derivatives
        && ctx.definitions.stage != crate::enums::ShaderStage::Fragment
    {
        lod = Some(lod_bias.unwrap_or_else(|| ctx.module.constant_bit32(fp32_ty, 0_f32.to_bits())));
        lod_bias = None;
        has_lod_level = true;
    }

    // Gather component index
    let comp_idx = if is_gather && !is_shadow {
        let v = ctx.get(AggregateType::S32, sources[si]);
        si += 1;
        let _ = si;
        Some(v)
    } else {
        None
    };

    // Build image operands
    let mut operands_mask = spirv::ImageOperands::NONE;
    let mut operands_list: Vec<Operand> = Vec::new();

    if let Some(bias) = lod_bias {
        operands_mask |= spirv::ImageOperands::BIAS;
        operands_list.push(Operand::IdRef(bias));
    }

    if !is_multisample && has_lod_level {
        if let Some(l) = lod {
            operands_mask |= spirv::ImageOperands::LOD;
            operands_list.push(Operand::IdRef(l));
        }
    }

    if let Some((dpdx, dpdy)) = derivatives {
        operands_mask |= spirv::ImageOperands::GRAD;
        operands_list.push(Operand::IdRef(dpdx));
        operands_list.push(Operand::IdRef(dpdy));
    }

    if has_offset {
        if let Some(ref off) = offsets {
            if offsets_are_const {
                operands_mask |= spirv::ImageOperands::CONST_OFFSET;
                if is_gather && !offsets_in_base_range {
                    ctx.require_capability(spirv::Capability::ImageGatherExtended);
                }
            } else {
                operands_mask |= spirv::ImageOperands::OFFSET;
                ctx.require_capability(spirv::Capability::ImageGatherExtended);
            }
            operands_list.push(Operand::IdRef(off[0]));
        }
    } else if has_offsets {
        if let Some(ref off) = offsets {
            operands_mask |= spirv::ImageOperands::CONST_OFFSETS;
            ctx.require_capability(spirv::Capability::ImageGatherExtended);
            let u32_ty = ctx.type_u32();
            let iv2 = ctx.module.type_vector(s32_ty, 2);
            let four = ctx.module.constant_bit32(u32_ty, 4);
            let arr_type = ctx.module.type_array(iv2, four);
            let composite = if offsets_are_const {
                ctx.module
                    .constant_composite(arr_type, [off[0], off[1], off[2], off[3]])
            } else {
                ctx.module
                    .composite_construct(arr_type, [off[0], off[1], off[2], off[3]])
                    .expect("cc_offsets")
            };
            operands_list.push(Operand::IdRef(composite));
        }
    }

    if is_multisample {
        if let Some(s) = sample {
            operands_mask |= spirv::ImageOperands::SAMPLE;
            operands_list.push(Operand::IdRef(s));
        }
    }

    let color_is_vector = is_gather || !is_shadow;
    let result_type = if color_is_vector {
        ctx.module.type_vector(fp32_ty, 4)
    } else {
        fp32_ty
    };

    if int_coords && (tex_data.sampler_binding >= 0 || !declaration.is_plain_image) {
        image = ctx
            .module
            .image(declaration.image_type, image)
            .expect("image");
        if non_uniform_image {
            let is_texel_buffer =
                tex_data.sampler_type.base_type() == SamplerType::TEXTURE_BUFFER.bits();
            mark_non_uniform(ctx, image, is_texel_buffer, false);
        }
    }

    // Emit the actual sampling instruction
    let result = if int_coords {
        let mask_opt = if operands_mask == spirv::ImageOperands::NONE {
            None
        } else {
            Some(operands_mask)
        };
        ctx.module
            .image_fetch(result_type, image, p_coords, mask_opt, &operands_list)
            .expect("fetch")
    } else if is_gather {
        if is_shadow {
            let d = d_ref.expect("dref for gather shadow");
            let mask_opt = if operands_mask == spirv::ImageOperands::NONE {
                None
            } else {
                Some(operands_mask)
            };
            ctx.module
                .image_dref_gather(result_type, image, p_coords, d, mask_opt, &operands_list)
                .expect("dref_gather")
        } else {
            let comp = comp_idx.expect("component for gather");
            let mask_opt = if operands_mask == spirv::ImageOperands::NONE {
                None
            } else {
                Some(operands_mask)
            };
            ctx.module
                .image_gather(result_type, image, p_coords, comp, mask_opt, &operands_list)
                .expect("gather")
        }
    } else if is_shadow {
        let d = d_ref.expect("dref for shadow sample");
        if has_lod_level || has_derivatives {
            ctx.module
                .image_sample_dref_explicit_lod(
                    result_type,
                    image,
                    p_coords,
                    d,
                    operands_mask,
                    &operands_list,
                )
                .expect("dref_explicit")
        } else {
            let mask_opt = if operands_mask == spirv::ImageOperands::NONE {
                None
            } else {
                Some(operands_mask)
            };
            ctx.module
                .image_sample_dref_implicit_lod(
                    result_type,
                    image,
                    p_coords,
                    d,
                    mask_opt,
                    &operands_list,
                )
                .expect("dref_implicit")
        }
    } else if has_derivatives || has_lod_level {
        ctx.module
            .image_sample_explicit_lod(result_type, image, p_coords, operands_mask, &operands_list)
            .expect("explicit")
    } else {
        let mask_opt = if operands_mask == spirv::ImageOperands::NONE {
            None
        } else {
            Some(operands_mask)
        };
        ctx.module
            .image_sample_implicit_lod(result_type, image, p_coords, mask_opt, &operands_list)
            .expect("implicit")
    };

    if color_is_vector {
        let swizzled_type = AggregateType::FP32.with_vector_count((index as u32).count_ones());
        let final_result = get_swizzled_result(ctx, result, swizzled_type, index);
        OperationResult::new(swizzled_type, final_result)
    } else {
        OperationResult::new(AggregateType::FP32, result)
    }
}

fn gen_texture_query_samples(
    ctx: &mut CodeGenContext<'_>,
    sources: &[NodeId],
    tex_data: &AstTextureOperationData,
) -> OperationResult {
    let mut si: usize = 0;
    let pair = SetBindingPair::new(tex_data.set, tex_data.binding);
    let declaration = ctx.samplers[&pair];
    let (mut image, non_uniform_image) =
        load_sampled_image(ctx, tex_data, declaration, sources, &mut si);
    if tex_data.sampler_binding >= 0 || !declaration.is_plain_image {
        image = ctx
            .module
            .image(declaration.image_type, image)
            .expect("image");
        if non_uniform_image {
            let is_texel_buffer =
                tex_data.sampler_type.base_type() == SamplerType::TEXTURE_BUFFER.bits();
            mark_non_uniform(ctx, image, is_texel_buffer, false);
        }
    }
    ctx.require_capability(spirv::Capability::ImageQuery);
    let s32_ty = ctx.type_s32();
    let r = ctx
        .module
        .image_query_samples(s32_ty, image)
        .expect("query_samples");
    OperationResult::new(AggregateType::S32, r)
}

#[allow(clippy::too_many_lines)]
fn gen_texture_query_size(
    ctx: &mut CodeGenContext<'_>,
    sources: &[NodeId],
    _sources_count: usize,
    index: i32,
    tex_data: &AstTextureOperationData,
) -> OperationResult {
    let pair = SetBindingPair::new(tex_data.set, tex_data.binding);
    let declaration = ctx.samplers[&pair];
    let sampler_type = ctx.samplers_types[&pair];
    let has_lod = !sampler_type.is_multisample()
        && sampler_type.base_type() != crate::enums::SamplerType::TEXTURE_BUFFER.bits();

    let base = crate::enums::SamplerType::from_bits(sampler_type.base_type());
    let dimensions = if base.bits() == crate::enums::SamplerType::TEXTURE_CUBE.bits() {
        2
    } else {
        sampler_type.dimensions() as i32
    };
    let dim_count = dimensions + i32::from(sampler_type.is_array());
    let s32_ty = ctx.type_s32();

    // Reuse dominating `OpImageQuerySize`/`OpImageQuerySizeLod` vector results
    // across coordinate axes (`.x`, `.y`, `.z`) for the same texture & LOD.
    let cache_key = if index == 3 {
        None
    } else {
        let is_separate_indexed = tex_data.sampler_binding >= 0
            && ctx.samplers[&SetBindingPair::new(tex_data.sampler_set, tex_data.sampler_binding)]
                .is_indexed;
        let idx_node = if declaration.is_indexed {
            Some(sources[0])
        } else {
            None
        };
        let lod_si = usize::from(declaration.is_indexed) + usize::from(is_separate_indexed);
        let lod_node = if has_lod { Some(sources[lod_si]) } else { None };
        let is_cheap = |n: NodeId| match ctx.arena.get(n) {
            AstNodeData::Operand(o) => {
                o.op_type == OperandType::Constant
                    || (o.op_type == OperandType::LocalVariable && ctx.is_ssa_local(n))
            }
            _ => false,
        };
        if idx_node.is_none_or(is_cheap) && lod_node.is_none_or(is_cheap) {
            let idx_word = idx_node.map(|n| ctx.get(AggregateType::S32, n));
            let lod_word = lod_node.map(|n| ctx.get_s32(n));
            Some((pair, idx_word, lod_word))
        } else {
            None
        }
    };

    if let Some(key) = cache_key {
        if let Some(cached) = ctx.get_cached_tex_size(key) {
            let final_result = if dim_count == 1 {
                cached
            } else {
                ctx.module
                    .composite_extract(s32_ty, cached, [index as u32])
                    .expect("extract")
            };
            return OperationResult::new(AggregateType::S32, final_result);
        }
    }

    let mut si: usize = 0;
    let (mut image, non_uniform_image) =
        load_sampled_image(ctx, tex_data, declaration, sources, &mut si);
    if tex_data.sampler_binding >= 0 || !declaration.is_plain_image {
        image = ctx
            .module
            .image(declaration.image_type, image)
            .expect("image");
        if non_uniform_image {
            let is_texel_buffer =
                tex_data.sampler_type.base_type() == SamplerType::TEXTURE_BUFFER.bits();
            mark_non_uniform(ctx, image, is_texel_buffer, false);
        }
    }

    ctx.require_capability(spirv::Capability::ImageQuery);

    // index == 3 => query levels count
    if index == 3 {
        let r = ctx
            .module
            .image_query_levels(s32_ty, image)
            .expect("levels");
        return OperationResult::new(AggregateType::S32, r);
    }

    let result_type = if dim_count == 1 {
        s32_ty
    } else {
        ctx.module.type_vector(s32_ty, dim_count as u32)
    };

    let result = if has_lod {
        let lod = ctx.get_s32(sources[si]);
        ctx.module
            .image_query_size_lod(result_type, image, lod)
            .expect("size_lod")
    } else {
        ctx.module
            .image_query_size(result_type, image)
            .expect("size")
    };

    if let Some(key) = cache_key {
        ctx.cache_tex_size(key, result);
    }

    let final_result = if dim_count == 1 {
        result
    } else {
        ctx.module
            .composite_extract(s32_ty, result, [index as u32])
            .expect("extract")
    };

    OperationResult::new(AggregateType::S32, final_result)
}

// ---------------------------------------------------------------------------
// Texture helpers
// ---------------------------------------------------------------------------

/// Loads the image or sampled image referenced by a texture operation, returning
/// it together with whether the image descriptor was selected non-uniformly.
fn load_sampled_image(
    ctx: &mut CodeGenContext<'_>,
    tex_data: &AstTextureOperationData,
    declaration: SamplerDeclaration,
    sources: &[NodeId],
    si: &mut usize,
) -> (Word, bool) {
    let mut image = declaration.image;
    let mut non_uniform_image = false;
    let is_texel_buffer = tex_data.sampler_type.base_type() == SamplerType::TEXTURE_BUFFER.bits();

    if declaration.is_indexed {
        let (tex_index, needs_decoration) =
            gen_descriptor_index(ctx, sources[*si], tex_data.sampler_type, false);
        non_uniform_image = needs_decoration;
        *si += 1;
        image = ctx
            .module
            .access_chain(declaration.sampled_image_pointer_type, image, [tex_index])
            .expect("ac");
        if non_uniform_image {
            mark_non_uniform(ctx, image, is_texel_buffer, false);
        }
    }

    let is_separate = tex_data.sampler_binding >= 0;

    if is_separate {
        image = ctx
            .module
            .load(declaration.image_type, image, None)
            .expect("load");
        if non_uniform_image {
            mark_non_uniform(ctx, image, is_texel_buffer, false);
        }

        let sampler_pair = SetBindingPair::new(tex_data.sampler_set, tex_data.sampler_binding);
        let sampler_decl = ctx.samplers[&sampler_pair];
        let mut sampler = sampler_decl.image;
        let mut non_uniform_sampler = false;

        if sampler_decl.is_indexed {
            let (sampler_index, needs_decoration) =
                gen_descriptor_index(ctx, sources[*si], SamplerType::NONE, false);
            non_uniform_sampler = needs_decoration;
            *si += 1;
            sampler = ctx
                .module
                .access_chain(
                    sampler_decl.sampled_image_pointer_type,
                    sampler,
                    [sampler_index],
                )
                .expect("ac");
            if non_uniform_sampler {
                mark_non_uniform(ctx, sampler, false, false);
            }
        }

        sampler = ctx
            .module
            .load(sampler_decl.image_type, sampler, None)
            .expect("load");
        if non_uniform_sampler {
            mark_non_uniform(ctx, sampler, false, false);
        }
        image = ctx
            .module
            .sampled_image(declaration.sampled_image_type, image, sampler)
            .expect("sampled_image");
        if non_uniform_image || non_uniform_sampler {
            mark_non_uniform(ctx, image, is_texel_buffer, false);
        }
    } else {
        let load_ty = if declaration.is_plain_image {
            declaration.image_type
        } else {
            declaration.sampled_image_type
        };
        image = ctx.module.load(load_ty, image, None).expect("load");
        if non_uniform_image {
            mark_non_uniform(ctx, image, is_texel_buffer, false);
        }
    }

    (image, non_uniform_image)
}

fn assemble_int_coords(
    ctx: &mut CodeGenContext<'_>,
    sources: &[NodeId],
    si: &mut usize,
    p_count: usize,
) -> Word {
    if p_count > 1 {
        let mut elems = Vec::with_capacity(p_count);
        for _ in 0..p_count {
            elems.push(ctx.get(AggregateType::S32, sources[*si]));
            *si += 1;
        }
        let s32_ty = ctx.type_s32();
        let vec_type = ctx.module.type_vector(s32_ty, p_count as u32);
        ctx.module
            .composite_construct(vec_type, &elems)
            .expect("cc")
    } else {
        let v = ctx.get(AggregateType::S32, sources[*si]);
        *si += 1;
        v
    }
}

fn assemble_fp_coords(
    ctx: &mut CodeGenContext<'_>,
    sources: &[NodeId],
    si: &mut usize,
    p_count: usize,
) -> Word {
    if p_count > 1 {
        let mut elems = Vec::with_capacity(p_count);
        for _ in 0..p_count {
            elems.push(ctx.get(AggregateType::FP32, sources[*si]));
            *si += 1;
        }
        let fp32_ty = ctx.type_fp32();
        let vec_type = ctx.module.type_vector(fp32_ty, p_count as u32);
        ctx.module
            .composite_construct(vec_type, &elems)
            .expect("cc")
    } else {
        let v = ctx.get(AggregateType::FP32, sources[*si]);
        *si += 1;
        v
    }
}

fn assemble_int_offset_vector(
    ctx: &mut CodeGenContext<'_>,
    sources: &[NodeId],
    si: &mut usize,
    count: usize,
) -> (Word, bool, bool) {
    if count > 1 {
        let mut elems = Vec::with_capacity(count);
        let mut all_const = true;
        let mut in_base_range = true;
        for _ in 0..count {
            let src = sources[*si];
            match ctx.arena.get(src) {
                AstNodeData::Operand(op) if op.op_type == OperandType::Constant => {
                    if !(-8..=7).contains(&op.value) {
                        in_base_range = false;
                    }
                }
                _ => {
                    all_const = false;
                    in_base_range = false;
                }
            }
            elems.push(ctx.get(AggregateType::S32, src));
            *si += 1;
        }
        let s32_ty = ctx.type_s32();
        let vec_type = ctx.module.type_vector(s32_ty, count as u32);
        let word = if all_const {
            ctx.module.constant_composite(vec_type, &elems)
        } else {
            ctx.module
                .composite_construct(vec_type, &elems)
                .expect("cc_offset")
        };
        (word, all_const, in_base_range)
    } else {
        let src = sources[*si];
        let (is_const, in_base_range) = match ctx.arena.get(src) {
            AstNodeData::Operand(op) if op.op_type == OperandType::Constant => {
                (true, (-8..=7).contains(&op.value))
            }
            _ => (false, false),
        };
        let v = ctx.get(AggregateType::S32, src);
        *si += 1;
        (v, is_const, in_base_range)
    }
}

fn get_swizzled_result(
    ctx: &mut CodeGenContext<'_>,
    vector: Word,
    swizzled_type: AggregateType,
    mask: i32,
) -> Word {
    if swizzled_type & AggregateType::ELEMENT_COUNT_MASK == AggregateType::empty() {
        // Single component extraction
        let component_index = (mask as u32).trailing_zeros();
        let rt = ctx.get_type(swizzled_type, 1);
        ctx.module
            .composite_extract(rt, vector, [component_index])
            .expect("extract")
    } else {
        // Multi-component extraction via shuffle
        let count = (mask as u32).count_ones() as usize;
        let mut components = Vec::with_capacity(count);
        for i in 0..4_u32 {
            if mask & (1 << i) != 0 {
                components.push(i);
            }
        }
        let rt = ctx.get_type(swizzled_type, 1);
        ctx.module
            .vector_shuffle(rt, vector, vector, &components)
            .expect("shuffle")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codegen::parameters::CodeGenParameters;
    use crate::enums::ShaderStage;
    use crate::structured_ir::ast_node::AstArena;
    use crate::structured_ir::shader_properties::ShaderProperties;
    use crate::structured_ir::structured_program_info::StructuredProgramInfo;
    use crate::translation::attribute_usage::AttributeUsage;
    use crate::translation::host_capabilities::HostCapabilities;
    use crate::translation::shader_definitions::ShaderDefinitions;
    use crate::translation::target::TargetApi;

    fn decode_spirv_ops(words: &[u32]) -> Vec<(u32, Vec<u32>)> {
        let mut ops = Vec::new();
        let mut i = 5;
        while i < words.len() {
            let len = (words[i] >> 16) as usize;
            ops.push((words[i] & 0xFFFF, words[i + 1..i + len].to_vec()));
            i += len;
        }
        ops
    }

    fn const_u32(ops: &[(u32, Vec<u32>)], id: u32) -> u32 {
        ops.iter()
            .find_map(|(op, args)| {
                (*op == spirv::Op::Constant as u32 && args.len() >= 3 && args[1] == id)
                    .then(|| args[2])
            })
            .expect("constant u32 operand")
    }

    fn emit_single_barrier_ops(
        stage: ShaderStage,
        is_uniform: bool,
        bda_stride_bytes: u64,
    ) -> Vec<(u32, Vec<u32>)> {
        let mut arena = AstArena::new();
        let barrier_node =
            arena.alloc_operation(Instruction::BARRIER, StorageKind::None, false, 0, vec![], 0);
        let info = StructuredProgramInfo::new();
        let usage = AttributeUsage::new();
        let defs = ShaderDefinitions::compute(stage, 1, 1, 1);
        let host = HostCapabilities {
            supports_shader_barrier_divergence: false,
            ..HostCapabilities::default()
        };
        let props = ShaderProperties::new();
        let params = CodeGenParameters {
            attribute_usage: &usage,
            definitions: &defs,
            properties: &props,
            host_capabilities: &host,
            target_api: TargetApi::Vulkan,
        };
        let mut ctx = CodeGenContext::new(&info, &arena, &params);
        ctx.is_main_function = true;
        ctx.shared_mem_bda_stride_bytes = bda_stride_bytes;
        if is_uniform {
            ctx.uniform_barriers.insert(barrier_node);
        }

        let void_ty = ctx.module.type_void();
        let fn_ty = ctx.module.type_function(void_ty, []);
        ctx.module
            .begin_function(void_ty, None, spirv::FunctionControl::NONE, fn_ty)
            .expect("begin_function");
        ctx.module.begin_block(None).expect("begin_block");
        let _ = gen_barrier(&mut ctx, barrier_node);
        ctx.module.ret().expect("ret");
        ctx.module.end_function().expect("end_function");

        decode_spirv_ops(&ctx.module.generate_words())
    }

    #[test]
    fn divergent_barrier_fallback_emits_workgroup_memory_barrier_for_onchip_smem() {
        let ops = emit_single_barrier_ops(ShaderStage::Compute, false, 0);
        assert!(
            !ops.iter()
                .any(|(op, _)| *op == spirv::Op::ControlBarrier as u32),
            "non-uniform BARRIER must not emit OpControlBarrier without barrier divergence support"
        );
        let mem_barriers: Vec<&[u32]> = ops
            .iter()
            .filter_map(|(op, args)| {
                (*op == spirv::Op::MemoryBarrier as u32).then_some(args.as_slice())
            })
            .collect();
        assert_eq!(mem_barriers.len(), 1);
        assert_eq!(
            const_u32(&ops, mem_barriers[0][0]),
            spirv::Scope::Workgroup as u32
        );
        assert_eq!(
            const_u32(&ops, mem_barriers[0][1]),
            (spirv::MemorySemantics::WORKGROUP_MEMORY | spirv::MemorySemantics::ACQUIRE_RELEASE)
                .bits()
        );
    }

    #[test]
    fn divergent_barrier_fallback_emits_device_memory_barrier_for_spilled_bda_smem() {
        let ops = emit_single_barrier_ops(ShaderStage::Compute, false, 49_152);
        assert!(
            !ops.iter()
                .any(|(op, _)| *op == spirv::Op::ControlBarrier as u32),
            "non-uniform BARRIER must not emit OpControlBarrier without barrier divergence support"
        );
        let mem_barriers: Vec<&[u32]> = ops
            .iter()
            .filter_map(|(op, args)| {
                (*op == spirv::Op::MemoryBarrier as u32).then_some(args.as_slice())
            })
            .collect();
        assert_eq!(mem_barriers.len(), 1);
        assert_eq!(
            const_u32(&ops, mem_barriers[0][0]),
            spirv::Scope::Device as u32
        );
        assert_eq!(
            const_u32(&ops, mem_barriers[0][1]),
            (spirv::MemorySemantics::WORKGROUP_MEMORY
                | spirv::MemorySemantics::UNIFORM_MEMORY
                | spirv::MemorySemantics::ACQUIRE_RELEASE)
                .bits()
        );
    }

    #[test]
    fn divergent_barrier_fallback_skips_memory_barrier_in_tessellation_control() {
        let ops = emit_single_barrier_ops(ShaderStage::TessellationControl, false, 0);
        assert!(
            !ops.iter()
                .any(|(op, _)| *op == spirv::Op::ControlBarrier as u32),
            "non-uniform TCS BARRIER must not emit OpControlBarrier"
        );
        assert!(
            !ops.iter()
                .any(|(op, _)| *op == spirv::Op::MemoryBarrier as u32),
            "TCS must not emit WorkgroupMemory OpMemoryBarrier (VUID-04732)"
        );
    }

    #[test]
    fn uniform_barrier_keeps_control_barrier_without_memory_fallback() {
        let ops = emit_single_barrier_ops(ShaderStage::Compute, true, 0);
        let ctrl_barriers = ops
            .iter()
            .filter(|(op, _)| *op == spirv::Op::ControlBarrier as u32)
            .count();
        assert_eq!(ctrl_barriers, 1);
        assert!(
            !ops.iter()
                .any(|(op, _)| *op == spirv::Op::MemoryBarrier as u32),
            "uniform BARRIER must emit OpControlBarrier directly, not fallback OpMemoryBarrier"
        );
    }

    fn emit_single_mem_barrier_ops(stage: ShaderStage, inst: Instruction) -> Vec<(u32, Vec<u32>)> {
        let mut arena = AstArena::new();
        let node = arena.alloc_operation(inst, StorageKind::None, false, 0, vec![], 0);
        let info = StructuredProgramInfo::new();
        let usage = AttributeUsage::new();
        let defs = if stage == ShaderStage::Compute {
            ShaderDefinitions::compute(stage, 1, 1, 1)
        } else {
            ShaderDefinitions::graphics(
                stage,
                crate::program::GpuGraphicsState::default(),
                false,
                1,
                crate::enums::OutputTopology::PointList,
                0,
            )
        };
        let host = HostCapabilities::default();
        let props = ShaderProperties::new();
        let params = CodeGenParameters {
            attribute_usage: &usage,
            definitions: &defs,
            properties: &props,
            host_capabilities: &host,
            target_api: TargetApi::Vulkan,
        };
        let mut ctx = CodeGenContext::new(&info, &arena, &params);
        let void_ty = ctx.module.type_void();
        let fn_ty = ctx.module.type_function(void_ty, []);
        ctx.module
            .begin_function(void_ty, None, spirv::FunctionControl::NONE, fn_ty)
            .expect("begin_function");
        ctx.module.begin_block(None).expect("begin_block");
        let _ = generate(&mut ctx, node);
        ctx.module.ret().expect("ret");
        ctx.module.end_function().expect("end_function");

        decode_spirv_ops(&ctx.module.generate_words())
    }

    #[test]
    fn memory_barrier_semantics_omit_atomic_counter_and_gate_workgroup_to_compute() {
        let gfx_sem = memory_barrier_semantics(ShaderStage::Fragment);
        assert_eq!(gfx_sem, DEFAULT_MEMORY_SEMANTICS);
        assert_eq!(
            gfx_sem & spirv::MemorySemantics::ATOMIC_COUNTER_MEMORY.bits(),
            0,
            "DEFAULT_MEMORY_SEMANTICS must omit ATOMIC_COUNTER_MEMORY"
        );
        assert_eq!(
            gfx_sem & spirv::MemorySemantics::WORKGROUP_MEMORY.bits(),
            0,
            "DEFAULT_MEMORY_SEMANTICS must omit WORKGROUP_MEMORY for graphics stages"
        );
        let compute_sem = memory_barrier_semantics(ShaderStage::Compute);
        assert_eq!(
            compute_sem & spirv::MemorySemantics::ATOMIC_COUNTER_MEMORY.bits(),
            0,
            "compute memory barrier semantics must omit ATOMIC_COUNTER_MEMORY"
        );
        assert_ne!(
            compute_sem & spirv::MemorySemantics::WORKGROUP_MEMORY.bits(),
            0,
            "compute memory barrier semantics must include WORKGROUP_MEMORY"
        );

        // Compute stage: GROUP_MEMORY_BARRIER uses Scope::Workgroup + WORKGROUP_MEMORY,
        // MEMORY_BARRIER uses Scope::Device + WORKGROUP_MEMORY, both without ATOMIC_COUNTER_MEMORY.
        for (inst, expected_scope) in [
            (Instruction::GROUP_MEMORY_BARRIER, spirv::Scope::Workgroup),
            (Instruction::MEMORY_BARRIER, spirv::Scope::Device),
        ] {
            let ops = emit_single_mem_barrier_ops(ShaderStage::Compute, inst);
            let (_, args) = ops
                .iter()
                .find(|(op, _)| *op == spirv::Op::MemoryBarrier as u32)
                .expect("OpMemoryBarrier");
            assert_eq!(const_u32(&ops, args[0]), expected_scope as u32);
            let sem = const_u32(&ops, args[1]);
            assert_eq!(
                sem & spirv::MemorySemantics::ATOMIC_COUNTER_MEMORY.bits(),
                0
            );
            assert_ne!(sem & spirv::MemorySemantics::WORKGROUP_MEMORY.bits(), 0);
        }

        // Graphics stages: both barriers use Scope::Device and omit WORKGROUP_MEMORY & ATOMIC_COUNTER_MEMORY.
        for stage in [
            ShaderStage::Vertex,
            ShaderStage::TessellationControl,
            ShaderStage::Fragment,
        ] {
            for inst in [
                Instruction::GROUP_MEMORY_BARRIER,
                Instruction::MEMORY_BARRIER,
            ] {
                let ops = emit_single_mem_barrier_ops(stage, inst);
                let (_, args) = ops
                    .iter()
                    .find(|(op, _)| *op == spirv::Op::MemoryBarrier as u32)
                    .expect("OpMemoryBarrier");
                assert_eq!(const_u32(&ops, args[0]), spirv::Scope::Device as u32);
                let sem = const_u32(&ops, args[1]);
                assert_eq!(
                    sem & spirv::MemorySemantics::ATOMIC_COUNTER_MEMORY.bits(),
                    0
                );
                assert_eq!(sem & spirv::MemorySemantics::WORKGROUP_MEMORY.bits(), 0);
            }
        }
    }

    #[test]
    fn mark_non_uniform_emits_texel_buffer_capabilities_when_requested() {
        let arena = AstArena::new();
        let info = StructuredProgramInfo::new();
        let usage = AttributeUsage::new();
        let defs = ShaderDefinitions::compute(ShaderStage::Compute, 1, 1, 1);
        let host = HostCapabilities {
            supports_shader_non_uniform_indexing: true,
            ..HostCapabilities::default()
        };
        let props = ShaderProperties::new();
        let params = CodeGenParameters {
            attribute_usage: &usage,
            definitions: &defs,
            properties: &props,
            host_capabilities: &host,
            target_api: TargetApi::Vulkan,
        };
        let mut ctx = CodeGenContext::new(&info, &arena, &params);
        let u32_ty = ctx.type_u32();
        let c0 = ctx.module.constant_bit32(u32_ty, 0);
        let c1 = ctx.module.constant_bit32(u32_ty, 1);

        mark_non_uniform(&mut ctx, c0, true, false);
        mark_non_uniform(&mut ctx, c1, true, true);

        let ops = decode_spirv_ops(&ctx.module.generate_words());
        let has_cap = |cap: spirv::Capability| {
            ops.iter().any(|(op, args)| {
                *op == spirv::Op::Capability as u32 && args.first().copied() == Some(cap as u32)
            })
        };
        assert!(has_cap(
            spirv::Capability::UniformTexelBufferArrayNonUniformIndexing
        ));
        assert!(has_cap(
            spirv::Capability::StorageTexelBufferArrayNonUniformIndexing
        ));
    }

    fn emit_single_barrier_inst_ops(
        stage: ShaderStage,
        inst: Instruction,
        is_uniform: bool,
        supports_divergence: bool,
    ) -> Vec<(u32, Vec<u32>)> {
        let mut arena = AstArena::new();
        let node = arena.alloc_operation(inst, StorageKind::None, false, 0, vec![], 0);
        let info = StructuredProgramInfo::new();
        let usage = AttributeUsage::new();
        let defs = if stage == ShaderStage::Compute {
            ShaderDefinitions::compute(stage, 1, 1, 1)
        } else {
            ShaderDefinitions::graphics(
                stage,
                crate::program::GpuGraphicsState::default(),
                false,
                1,
                crate::enums::OutputTopology::PointList,
                0,
            )
        };
        let host = HostCapabilities {
            supports_shader_barrier_divergence: supports_divergence,
            ..HostCapabilities::default()
        };
        let props = ShaderProperties::new();
        let params = CodeGenParameters {
            attribute_usage: &usage,
            definitions: &defs,
            properties: &props,
            host_capabilities: &host,
            target_api: TargetApi::Vulkan,
        };
        let mut ctx = CodeGenContext::new(&info, &arena, &params);
        ctx.is_main_function = true;
        if is_uniform {
            ctx.uniform_barriers.insert(node);
        }

        let void_ty = ctx.module.type_void();
        let fn_ty = ctx.module.type_function(void_ty, []);
        ctx.module
            .begin_function(void_ty, None, spirv::FunctionControl::NONE, fn_ty)
            .expect("begin_function");
        ctx.module.begin_block(None).expect("begin_block");
        let _ = generate(&mut ctx, node);
        ctx.module.ret().expect("ret");
        ctx.module.end_function().expect("end_function");

        decode_spirv_ops(&ctx.module.generate_words())
    }

    #[test]
    fn non_compute_barriers_never_emit_workgroup_scope_or_workgroup_memory() {
        let non_wg_stages = [
            ShaderStage::Vertex,
            ShaderStage::Geometry,
            ShaderStage::TessellationEvaluation,
            ShaderStage::Fragment,
        ];

        for stage in non_wg_stages {
            // `Instruction::BARRIER` in both uniform/divergence-supported and
            // divergent fallback paths must emit Device `OpMemoryBarrier` with
            // `DEFAULT_MEMORY_SEMANTICS` (no `OpControlBarrier`, no `Workgroup`,
            // no `WorkgroupMemory`).
            for (is_uniform, supports_div) in [(true, false), (false, true), (false, false)] {
                let ops = emit_single_barrier_inst_ops(
                    stage,
                    Instruction::BARRIER,
                    is_uniform,
                    supports_div,
                );
                assert!(
                    !ops.iter()
                        .any(|(op, _)| *op == spirv::Op::ControlBarrier as u32),
                    "{stage:?} BARRIER must not emit OpControlBarrier (VUID-04682)"
                );
                let mem_barriers: Vec<&[u32]> = ops
                    .iter()
                    .filter_map(|(op, args)| {
                        (*op == spirv::Op::MemoryBarrier as u32).then_some(args.as_slice())
                    })
                    .collect();
                assert_eq!(mem_barriers.len(), 1, "{stage:?} BARRIER memory barrier");
                assert_eq!(
                    const_u32(&ops, mem_barriers[0][0]),
                    spirv::Scope::Device as u32
                );
                let sem = const_u32(&ops, mem_barriers[0][1]);
                assert_eq!(sem, DEFAULT_MEMORY_SEMANTICS);
                assert_eq!(sem & spirv::MemorySemantics::WORKGROUP_MEMORY.bits(), 0);
            }

            // Uniform `Instruction::SUBGROUP_BARRIER` must emit
            // `OpControlBarrier(Subgroup, Subgroup, DEFAULT_MEMORY_SEMANTICS)`.
            let sg_ops =
                emit_single_barrier_inst_ops(stage, Instruction::SUBGROUP_BARRIER, true, false);
            let ctrl_barriers: Vec<&[u32]> = sg_ops
                .iter()
                .filter_map(|(op, args)| {
                    (*op == spirv::Op::ControlBarrier as u32).then_some(args.as_slice())
                })
                .collect();
            assert_eq!(ctrl_barriers.len(), 1, "{stage:?} uniform SUBGROUP_BARRIER");
            assert_eq!(
                const_u32(&sg_ops, ctrl_barriers[0][0]),
                spirv::Scope::Subgroup as u32
            );
            assert_eq!(
                const_u32(&sg_ops, ctrl_barriers[0][1]),
                spirv::Scope::Subgroup as u32
            );
            let sem = const_u32(&sg_ops, ctrl_barriers[0][2]);
            assert_eq!(sem, DEFAULT_MEMORY_SEMANTICS);
            assert_eq!(sem & spirv::MemorySemantics::WORKGROUP_MEMORY.bits(), 0);

            // Divergent `Instruction::SUBGROUP_BARRIER` fallback must emit
            // Device `OpMemoryBarrier` without `Workgroup` / `WorkgroupMemory`.
            let sg_div_ops =
                emit_single_barrier_inst_ops(stage, Instruction::SUBGROUP_BARRIER, false, false);
            assert!(
                !sg_div_ops
                    .iter()
                    .any(|(op, _)| *op == spirv::Op::ControlBarrier as u32)
            );
            let mem_barriers: Vec<&[u32]> = sg_div_ops
                .iter()
                .filter_map(|(op, args)| {
                    (*op == spirv::Op::MemoryBarrier as u32).then_some(args.as_slice())
                })
                .collect();
            assert_eq!(mem_barriers.len(), 1);
            assert_eq!(
                const_u32(&sg_div_ops, mem_barriers[0][0]),
                spirv::Scope::Device as u32
            );
            assert_eq!(
                const_u32(&sg_div_ops, mem_barriers[0][1]),
                DEFAULT_MEMORY_SEMANTICS
            );
        }

        // TessellationControl allows `Scope::Workgroup` control barrier with
        // `Invocation` memory scope and `NONE` semantics (no `WorkgroupMemory`).
        let tcs_ops = emit_single_barrier_inst_ops(
            ShaderStage::TessellationControl,
            Instruction::BARRIER,
            true,
            false,
        );
        let (_, args) = tcs_ops
            .iter()
            .find(|(op, _)| *op == spirv::Op::ControlBarrier as u32)
            .expect("TCS OpControlBarrier");
        assert_eq!(const_u32(&tcs_ops, args[0]), spirv::Scope::Workgroup as u32);
        assert_eq!(
            const_u32(&tcs_ops, args[1]),
            spirv::Scope::Invocation as u32
        );
        assert_eq!(
            const_u32(&tcs_ops, args[2]),
            spirv::MemorySemantics::NONE.bits()
        );
    }
}
