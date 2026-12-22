// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Optimization pass orchestrator.
//!
//! Drives all optimization sub-passes in the C# `Optimizer.RunPass` order:
//! XMAD pattern recognition, the iterated optimization round (constant
//! folding, simplification, dead-code elimination, copy/phi/pack propagation,
//! ddx/ddy recognition, branch elimination), global-to-storage, the
//! pattern-specific passes (bindless, fragment-coord-w elimination,
//! double-to-float), and a final optimization round.
//!
//! The C# original performs propagation and dead-code elimination through
//! live def-use back-references (`AsgOp` / `UseOps`) while walking a linked
//! list. This port has no back-references, so each round instead rebuilds the
//! use counts, applies the same rewrites through a substitution map, and
//! repeats until a round changes nothing -- the rewrites (copy/phi
//! propagation, DCE, folding) are confluent, so both formulations reach the
//! same fixpoint.

use std::collections::{HashMap, HashSet};

use crate::enums::ShaderStage;
use crate::ir::{
    BasicBlock, Instruction, IoVariable, IrNode, Operand, OperandType, Operation, PhiNode,
    StorageKind, TextureFlags,
};
use crate::translation::optimizations::{
    bindless_elimination, bindless_to_array, branch_elimination, constant_folding, double_to_float,
    global_to_storage, simplification, utils, xmad_optimizer,
};
use crate::translation::resource_manager::ResourceManager;
use crate::translation::target::TargetApi;
use crate::translation::transform_context::TransformContext;

/// Runs all optimization passes over the shader IR in `ctx`.
///
/// # Panics
///
/// This function does not panic under normal conditions.
pub fn run_pass(ctx: &mut TransformContext<'_>) {
    // XMAD pattern recognition.
    for block in ctx.blocks.iter_mut() {
        xmad_optimizer::run_pass(block);
    }

    run_optimization_passes(ctx.blocks, ctx.resource_manager);

    // Global-to-storage.
    global_to_storage::run_pass(
        ctx.hfm,
        ctx.blocks,
        ctx.resource_manager,
        ctx.gpu_accessor,
        ctx.target_language,
        ctx.is_ampere,
    );

    let host_supports_float64 = ctx.gpu_accessor.query_host_supports_shader_float64();

    // Build global phi/def maps ONCE if any block contains a bindless texture
    // operation (avoiding O(blocks * ops) rebuilds on large ubershaders).
    let has_any_bindless = ctx.blocks.iter().any(|b| {
        b.operations.iter().any(|n| {
            n.as_texture_op()
                .is_some_and(|t| t.flags.contains(TextureFlags::BINDLESS))
        })
    });
    let (phi_nodes, mut def_map) = if has_any_bindless {
        let phis: Vec<PhiNode> = ctx
            .blocks
            .iter()
            .flat_map(|b| b.operations.iter())
            .filter_map(|n| match n {
                IrNode::Phi(p) => Some(p.clone()),
                _ => None,
            })
            .collect();
        let defs = bindless_elimination::build_def_map(ctx.blocks);
        (phis, defs)
    } else {
        (Vec::new(), HashMap::new())
    };

    // Those passes are looking for specific patterns and only need to run once.
    for blk_index in 0..ctx.blocks.len() {
        if has_any_bindless {
            let changed = if ctx.target_api == TargetApi::OpenGl {
                bindless_to_array::run_pass_ogl_with_maps(
                    ctx.blocks,
                    blk_index,
                    &def_map,
                    ctx.resource_manager,
                )
            } else {
                bindless_to_array::run_pass_with_maps(
                    ctx.blocks,
                    blk_index,
                    &phi_nodes,
                    &def_map,
                    ctx.resource_manager,
                    ctx.gpu_accessor,
                )
            };
            if changed {
                bindless_elimination::update_def_map_block(&mut def_map, ctx.blocks, blk_index);
            }

            bindless_elimination::run_pass_with_maps(
                ctx.blocks,
                blk_index,
                &phi_nodes,
                &mut def_map,
                ctx.resource_manager,
                ctx.gpu_accessor,
            );
        }

        // FragmentCoord only exists on fragment shaders.
        if ctx.stage == ShaderStage::Fragment {
            eliminate_multiply_by_fragment_coord_w(&mut ctx.blocks[blk_index]);
        }

        if !host_supports_float64 {
            double_to_float::run_pass(ctx.hfm, &mut ctx.blocks[blk_index]);
        }
    }

    // Run optimizations one last time to remove any code that is now
    // optimizable after the above passes.
    run_optimization_passes(ctx.blocks, ctx.resource_manager);
}

/// One candidate for pack-to-unpack propagation: the destination local of a
/// `PackHalf2x16` plus its two packed sources.
struct PackCandidate {
    dest: i32,
    src0: Operand,
    src1: Operand,
}

/// One candidate for ddx/ddy recognition: the destination local of a
/// matching `ShuffleXor` plus its first source, per the C# `MatchDdxOrDdy`.
struct ShuffleCandidate {
    dest: i32,
    src0: Operand,
    is_ddx: bool,
}

/// The iterated optimization round (C# `RunOptimizationPasses`): constant
/// folding, simplification, dead-code elimination, copy/phi/pack propagation,
/// ddx/ddy recognition, and branch elimination, repeated until a full round
/// changes nothing.
fn run_optimization_passes(blocks: &mut [BasicBlock], resource_manager: &ResourceManager) {
    loop {
        let mut modified = false;

        // Track locals defined by comparison ops so `Simplification` can fold
        // `CompareNotEqual(cmp, 0)` -> `Copy(cmp)` (mirrors C# `TryEliminateCompareNotEqual`).
        let mut comparison_defs: HashSet<i32> = HashSet::new();
        for block in blocks.iter() {
            for node in &block.operations {
                if let Some(op) = node.as_operation() {
                    if op.inst.is_comparison() {
                        if let Some(dest) = op.dest() {
                            if dest.op_type == OperandType::LocalVariable {
                                comparison_defs.insert(dest.value);
                            }
                        }
                    }
                }
            }
        }

        // Constant folding + simplification (C# runs them per visited node).
        for block in blocks.iter_mut() {
            for node in &mut block.operations {
                // Includes texture operations (C# `TextureOperation : Operation`);
                // folding/simplification no-op on texture instructions.
                if let Some(op) = node.as_operation_mut() {
                    constant_folding::run_pass(resource_manager, op);
                    simplification::run_pass(op, &comparison_defs);
                }
            }
        }

        // Use counts drive both dead-code elimination and propagation.
        let uses = count_local_uses(blocks);

        let mut subst: HashMap<i32, Operand> = HashMap::new();
        let mut packs: Vec<PackCandidate> = Vec::new();
        let mut shuffles: Vec<ShuffleCandidate> = Vec::new();

        for blk_index in 0..blocks.len() {
            let block = &mut blocks[blk_index];
            block.operations.retain(|node| {
                if is_unused(node, &uses) {
                    modified = true;
                    return false;
                }

                match node {
                    IrNode::Phi(phi) => {
                        // If all phi sources are the same, we can propagate it
                        // and remove the phi.
                        if phi.sources_count() > 0 && all_phi_sources_same(phi) {
                            let first = *phi.source(0);
                            if let Some(dest) = phi.dest {
                                subst.insert(dest.value, first);
                            }
                            modified = true;
                            return false;
                        }
                    }
                    _ => {
                        if let Some(op) = node.as_operation() {
                            let dest_local = op
                                .dest()
                                .filter(|d| d.op_type == OperandType::LocalVariable)
                                .copied();
                            if op.inst == Instruction::COPY {
                                if let Some(dest) = dest_local {
                                    // Propagate copy source operand to all
                                    // uses of the destination operand.
                                    subst.insert(dest.value, *op.source(0));
                                    modified = true;
                                    return false;
                                }
                            } else if op.inst.opcode() == Instruction::PACK_HALF_2X16.opcode() {
                                if let Some(dest) = dest_local {
                                    packs.push(PackCandidate {
                                        dest: dest.value,
                                        src0: *op.source(0),
                                        src1: *op.source(1),
                                    });
                                }
                            } else if op.inst.opcode() == Instruction::SHUFFLE_XOR.opcode()
                                && op.sources_count() >= 3
                            {
                                let src2 = *op.source(1);
                                let src3 = *op.source(2);
                                if src2.op_type == OperandType::Constant
                                    && (src2.value == 1 || src2.value == 2)
                                    && src3.op_type == OperandType::Constant
                                    && src3.value == 0x1c03
                                {
                                    if let Some(dest) = dest_local {
                                        shuffles.push(ShuffleCandidate {
                                            dest: dest.value,
                                            src0: *op.source(0),
                                            is_ddx: src2.value == 1,
                                        });
                                    }
                                }
                            }
                        }
                    }
                }

                true
            });

            if branch_elimination::run_pass(blocks, blk_index) {
                blocks[blk_index].operations.pop();
                modified = true;
            }
        }

        // Pack propagation (C# `PropagatePack`): each `UnpackHalf2x16` use of
        // a pack destination becomes a copy of the packed source selected by
        // the unpack's component index. The copy is folded by the next round.
        if !packs.is_empty() {
            let by_dest: HashMap<i32, usize> =
                packs.iter().enumerate().map(|(i, p)| (p.dest, i)).collect();
            for block in blocks.iter_mut() {
                for node in &mut block.operations {
                    let Some(op) = node.as_operation_mut() else {
                        continue;
                    };
                    if op.inst.opcode() != Instruction::UNPACK_HALF_2X16.opcode()
                        || op.sources_count() == 0
                    {
                        continue;
                    }
                    let src = *op.source(0);
                    if src.op_type != OperandType::LocalVariable {
                        continue;
                    }
                    if let Some(&pi) = by_dest.get(&src.value) {
                        let pack = &packs[pi];
                        op.turn_into_copy(if op.index == 1 { pack.src1 } else { pack.src0 });
                        modified = true;
                    }
                }
            }
        }

        // Ddx/ddy recognition (C# `MatchDdxOrDdy`): a `SwizzleAdd` whose first
        // source is the shuffle output, second source is the shuffle input,
        // and mask matches the direction becomes a `Ddx`/`Ddy` of the input.
        if !shuffles.is_empty() {
            let by_dest: HashMap<i32, usize> = shuffles
                .iter()
                .enumerate()
                .map(|(i, s)| (s.dest, i))
                .collect();
            for block in blocks.iter_mut() {
                for node in &mut block.operations {
                    let Some(op) = node.as_operation_mut() else {
                        continue;
                    };
                    if op.inst.opcode() != Instruction::SWIZZLE_ADD.opcode()
                        || op.sources_count() < 3
                    {
                        continue;
                    }
                    let src1 = *op.source(0);
                    let src2 = *op.source(1);
                    let src3 = *op.source(2);
                    if src1.op_type != OperandType::LocalVariable {
                        continue;
                    }
                    let Some(&si) = by_dest.get(&src1.value) else {
                        continue;
                    };
                    let shuffle = &shuffles[si];
                    if !utils::is_same_operand(src2, shuffle.src0)
                        || src3.op_type != OperandType::Constant
                    {
                        continue;
                    }
                    let mask = src3.value;
                    if (shuffle.is_ddx && mask != 0b1001_1001)
                        || (!shuffle.is_ddx && mask != 0b1010_0101)
                    {
                        continue;
                    }
                    op.turn_into(
                        if shuffle.is_ddx {
                            Instruction::DDX
                        } else {
                            Instruction::DDY
                        },
                        src2,
                    );
                    modified = true;
                }
            }
        }

        if !subst.is_empty() {
            apply_substitutions(blocks, &subst);
        }

        if !modified {
            break;
        }
    }
}

/// Counts every use of each local variable across all blocks: operation and
/// texture-operation sources plus phi sources (the C# `Operand.UseOps` set).
fn count_local_uses(blocks: &[BasicBlock]) -> HashMap<i32, usize> {
    let mut uses: HashMap<i32, usize> = HashMap::new();
    for block in blocks {
        for node in &block.operations {
            if let Some(op) = node.as_operation() {
                for src in &op.sources {
                    if src.op_type == OperandType::LocalVariable {
                        *uses.entry(src.value).or_default() += 1;
                    }
                }
            } else if let IrNode::Phi(phi) = node {
                for i in 0..phi.sources_count() {
                    let src = *phi.source(i);
                    if src.op_type == OperandType::LocalVariable {
                        *uses.entry(src.value).or_default() += 1;
                    }
                }
            }
        }
    }
    uses
}

/// C# `IsUnused`: no side effects, every destination is a local variable, and
/// no destination has any use.
fn is_unused(node: &IrNode, uses: &HashMap<i32, usize>) -> bool {
    if has_side_effects(node) {
        return false;
    }
    let dests: &[Operand] = match node {
        IrNode::Phi(phi) => phi.dest.as_slice(),
        _ => match node.as_operation() {
            Some(op) => &op.dests,
            None => return false,
        },
    };
    if dests.is_empty() {
        return false;
    }
    dests.iter().all(|d| {
        d.op_type == OperandType::LocalVariable && uses.get(&d.value).copied().unwrap_or(0) == 0
    })
}

/// C# `HasSideEffects`: atomics, calls, and image atomics must never be
/// removed even when their results are unused.
fn has_side_effects(node: &IrNode) -> bool {
    node.as_operation().is_some_and(|op| {
        op.inst.is_atomic()
            || op.inst.opcode() == Instruction::CALL.opcode()
            || op.inst.opcode() == Instruction::IMAGE_ATOMIC.opcode()
    })
}

/// C# `Utils.AreAllSourcesTheSameOperand` applied to a phi node.
fn all_phi_sources_same(phi: &crate::ir::PhiNode) -> bool {
    let first = *phi.source(0);
    (1..phi.sources_count()).all(|i| utils::is_same_operand(first, *phi.source(i)))
}

/// Applies the round's copy/phi substitutions to every source operand,
/// resolving chains (a copy of a copy) to their final operand.
fn apply_substitutions(blocks: &mut [BasicBlock], subst: &HashMap<i32, Operand>) {
    let resolve = |mut operand: Operand| -> Operand {
        let mut hops = 0usize;
        while operand.op_type == OperandType::LocalVariable {
            match subst.get(&operand.value) {
                Some(&next) => {
                    operand = next;
                    // SSA copies cannot cycle; the guard is belt-and-braces.
                    hops += 1;
                    if hops > subst.len() {
                        break;
                    }
                }
                None => break,
            }
        }
        operand
    };

    for block in blocks.iter_mut() {
        for node in &mut block.operations {
            if let Some(op) = node.as_operation_mut() {
                for src in &mut op.sources {
                    if src.op_type == OperandType::LocalVariable && subst.contains_key(&src.value) {
                        *src = resolve(*src);
                    }
                }
            } else if let IrNode::Phi(phi) = node {
                for i in 0..phi.sources_count() {
                    let src = *phi.source(i);
                    if src.op_type == OperandType::LocalVariable && subst.contains_key(&src.value) {
                        phi.set_source(i, resolve(src));
                    }
                }
            }
        }
    }
}

/// C# `EliminateMultiplyByFragmentCoordW`: rewrites the perspective-correction
/// pattern `v = (x * gl_FragCoord.w) * (1.0 / gl_FragCoord.w)` into `v = x`.
fn eliminate_multiply_by_fragment_coord_w(block: &mut BasicBlock) {
    let fp_multiply = Instruction::FP32 | Instruction::MULTIPLY;
    let fp_divide = Instruction::FP32 | Instruction::DIVIDE;
    if !block
        .operations
        .iter()
        .any(|n| n.as_operation().is_some_and(|op| op.inst == fp_multiply))
    {
        return;
    }

    // The def snapshot serves as the C# `AsgOp` back-reference. A rewrite
    // turns the outer multiply into a copy, which cannot invalidate other
    // matches (the pattern never chains through another match's output
    // multiply -- it would no longer be a multiply by FragCoord.w).
    let mut defs: HashMap<i32, Operation> = HashMap::new();
    for node in &block.operations {
        if let Some(op) = node.as_operation() {
            for dest in &op.dests {
                if dest.op_type == OperandType::LocalVariable {
                    defs.insert(dest.value, op.clone());
                }
            }
        }
    }

    let def_of = |defs: &HashMap<i32, Operation>, operand: Operand| -> Option<Operation> {
        if operand.op_type != OperandType::LocalVariable {
            return None;
        }
        defs.get(&operand.value).cloned()
    };

    for node in &mut block.operations {
        let Some(op) = node.as_operation_mut() else {
            continue;
        };
        if op.inst != fp_multiply || op.sources_count() < 2 {
            continue;
        }

        let lhs = *op.source(0);
        let rhs = *op.source(1);

        // LHS: an input attribute multiplied by gl_FragCoord.w.
        let Some(attr_mul_op) = def_of(&defs, lhs) else {
            continue;
        };
        if attr_mul_op.inst != fp_multiply || attr_mul_op.sources_count() < 2 {
            continue;
        }
        let attr_mul_lhs = *attr_mul_op.source(0);
        let attr_mul_rhs = *attr_mul_op.source(1);
        if !def_of(&defs, attr_mul_lhs).is_some_and(|op| is_input_load(&op))
            || !def_of(&defs, attr_mul_rhs)
                .is_some_and(|op| is_input_load_of(&op, IoVariable::FragmentCoord, 3))
        {
            continue;
        }

        // RHS: the reciprocal 1.0 / gl_FragCoord.w.
        let Some(reciprocal_op) = def_of(&defs, rhs) else {
            continue;
        };
        if reciprocal_op.inst != fp_divide || reciprocal_op.sources_count() < 2 {
            continue;
        }
        let reciprocal_lhs = *reciprocal_op.source(0);
        let reciprocal_rhs = *reciprocal_op.source(1);
        // Bit-exact match of the constant 1.0f (the C# `AsFloat() != 1.0f`
        // comparison on an exact bit pattern).
        if reciprocal_lhs.op_type != OperandType::Constant
            || reciprocal_lhs.value as u32 != 1.0f32.to_bits()
        {
            continue;
        }
        if !def_of(&defs, reciprocal_rhs)
            .is_some_and(|op| is_input_load_of(&op, IoVariable::FragmentCoord, 3))
        {
            continue;
        }

        op.turn_into_copy(attr_mul_lhs);
    }
}

/// C# `Utils.IsInputLoad(node)`: a `Load` from the `Input` storage.
fn is_input_load(op: &Operation) -> bool {
    op.inst.opcode() == Instruction::LOAD.opcode() && op.storage_kind == StorageKind::Input
}

/// C# `Utils.IsInputLoad(node, ioVariable, elemIndex)`.
fn is_input_load_of(op: &Operation, io_variable: IoVariable, elem_index: i32) -> bool {
    if op.inst.opcode() != Instruction::LOAD.opcode()
        || op.storage_kind != StorageKind::Input
        || op.sources_count() != 2
    {
        return false;
    }
    let io_src = *op.source(0);
    if io_src.op_type != OperandType::Constant || io_src.value != io_variable as i32 {
        return false;
    }
    let elem_src = *op.source(1);
    elem_src.op_type == OperandType::Constant && elem_src.value == elem_index
}
