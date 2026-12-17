// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Workgroup-uniformity analysis for structured shader ASTs.
//!
//! Used when the host GPU does not support barriers on divergent control-flow
//! paths (`!host_capabilities.supports_shader_barrier_divergence`, e.g. Intel
//! Vulkan drivers). Rather than blindly dropping every `OpControlBarrier`
//! inside any non-`Main` block or after any early `return`—which breaks
//! workgroup-uniform compute loops and workgroup-uniform early-exit guards
//! (such as GPU radix sort and parallel prefix-sum kernels)—this pass
//! conservatively identifies which `Instruction::BARRIER` nodes in `main` are
//! provably workgroup-uniform.
//!
//! Any barrier whose control-flow path depends on per-invocation state (thread
//! ID, lane ID, memory/texture loads, atomics, subgroup ops, divergent
//! `break`/`continue`/`return`/`discard`, or helper function calls) is omitted
//! as before.

use std::collections::HashSet;

use crate::ir::{Instruction, IoVariable, OperandType, StorageKind};
use crate::structured_ir::{AstArena, AstBlockType, AstNodeData, NodeId};

/// Computes the set of `Instruction::BARRIER` statement [`NodeId`]s in
/// `main_block` that are provably workgroup-uniform.
///
/// Only barriers in this set are safe to emit on hosts with
/// `supports_shader_barrier_divergence == false`.
#[must_use]
pub fn analyze_uniform_barriers(arena: &AstArena, main_block: NodeId) -> HashSet<NodeId> {
    let mut non_uniform_locals: HashSet<NodeId> = HashSet::new();
    let mut non_uniform_loops: HashSet<NodeId> = HashSet::new();

    // Monotonic fixed-point iteration: each pass can only add to
    // `non_uniform_locals` and `non_uniform_loops`, both bounded by the
    // arena node count, so termination is guaranteed.
    loop {
        let prev_locals = non_uniform_locals.len();
        let prev_loops = non_uniform_loops.len();

        let _ = propagate_block(
            arena,
            main_block,
            true,
            false,
            &mut non_uniform_locals,
            &mut non_uniform_loops,
        );

        if non_uniform_locals.len() == prev_locals && non_uniform_loops.len() == prev_loops {
            break;
        }
    }

    let mut uniform_barriers = HashSet::new();
    collect_uniform_barriers(
        arena,
        main_block,
        true,
        false,
        &non_uniform_locals,
        &non_uniform_loops,
        &mut uniform_barriers,
    );
    uniform_barriers
}

/// Control-flow side effects observed while walking a block during fixed-point
/// taint propagation.
#[derive(Debug, Default, Clone, Copy)]
struct WalkEffects {
    /// A `return` or `discard` executed under a non-uniform control-flow path
    /// (so lanes may have diverged permanently after this block).
    divergent_exit: bool,
    /// A `break` or `continue` targeting an enclosing loop executed under a
    /// non-uniform control-flow path.
    divergent_loop_jump: bool,
}

impl WalkEffects {
    const fn merge(&mut self, other: Self) {
        self.divergent_exit |= other.divergent_exit;
        self.divergent_loop_jump |= other.divergent_loop_jump;
    }
}

/// Walks `block_id`, tainting any local variables assigned non-uniform values
/// (or assigned under non-uniform control flow) and any loops with non-uniform
/// conditions or divergent `break`/`continue`/`return`/`discard`.
fn propagate_block(
    arena: &AstArena,
    block_id: NodeId,
    enclosing_uniform: bool,
    mut divergently_exited: bool,
    non_uniform_locals: &mut HashSet<NodeId>,
    non_uniform_loops: &mut HashSet<NodeId>,
) -> WalkEffects {
    let mut effects = WalkEffects::default();
    let mut prev_if_chain_uniform = true;

    let children = arena.block_children(block_id);
    for child in children {
        let cur_uniform = enclosing_uniform && !divergently_exited;
        match arena.get(child) {
            AstNodeData::Block {
                block_type,
                condition,
                ..
            } => {
                let block_type = *block_type;
                let condition = *condition;
                let cond_uniform =
                    condition.is_none_or(|c| is_expr_uniform(arena, c, non_uniform_locals));

                match block_type {
                    AstBlockType::If => {
                        let child_uniform = cur_uniform && cond_uniform;
                        prev_if_chain_uniform = cond_uniform;
                        let sub = propagate_block(
                            arena,
                            child,
                            child_uniform,
                            divergently_exited,
                            non_uniform_locals,
                            non_uniform_loops,
                        );
                        if sub.divergent_exit {
                            divergently_exited = true;
                        }
                        effects.merge(sub);
                    }
                    AstBlockType::ElseIf => {
                        let chain_uniform = prev_if_chain_uniform && cond_uniform;
                        let child_uniform = cur_uniform && chain_uniform;
                        prev_if_chain_uniform = chain_uniform;
                        let sub = propagate_block(
                            arena,
                            child,
                            child_uniform,
                            divergently_exited,
                            non_uniform_locals,
                            non_uniform_loops,
                        );
                        if sub.divergent_exit {
                            divergently_exited = true;
                        }
                        effects.merge(sub);
                    }
                    AstBlockType::Else => {
                        let child_uniform = cur_uniform && prev_if_chain_uniform;
                        prev_if_chain_uniform = true;
                        let sub = propagate_block(
                            arena,
                            child,
                            child_uniform,
                            divergently_exited,
                            non_uniform_locals,
                            non_uniform_loops,
                        );
                        if sub.divergent_exit {
                            divergently_exited = true;
                        }
                        effects.merge(sub);
                    }
                    AstBlockType::DoWhile | AstBlockType::While => {
                        prev_if_chain_uniform = true;
                        if !cur_uniform || !cond_uniform {
                            non_uniform_loops.insert(child);
                        }
                        let loop_uniform =
                            cur_uniform && cond_uniform && !non_uniform_loops.contains(&child);
                        let sub = propagate_block(
                            arena,
                            child,
                            loop_uniform,
                            divergently_exited,
                            non_uniform_locals,
                            non_uniform_loops,
                        );
                        if sub.divergent_loop_jump || sub.divergent_exit {
                            non_uniform_loops.insert(child);
                        }
                        if sub.divergent_exit {
                            divergently_exited = true;
                            effects.divergent_exit = true;
                        }
                        // `break`/`continue` only target this loop, not outer loops.
                    }
                    AstBlockType::Main => {
                        prev_if_chain_uniform = true;
                        let sub = propagate_block(
                            arena,
                            child,
                            cur_uniform,
                            divergently_exited,
                            non_uniform_locals,
                            non_uniform_loops,
                        );
                        if sub.divergent_exit {
                            divergently_exited = true;
                        }
                        effects.merge(sub);
                    }
                }
            }
            AstNodeData::Assignment {
                destination,
                source,
            } => {
                prev_if_chain_uniform = true;
                let dst = *destination;
                let src = *source;
                if !cur_uniform || !is_expr_uniform(arena, src, non_uniform_locals) {
                    mark_operand_non_uniform(arena, dst, non_uniform_locals);
                }
            }
            AstNodeData::Operation { inst, sources, .. } => {
                prev_if_chain_uniform = true;
                let op = inst.opcode();
                if op == Instruction::RETURN.opcode() || op == Instruction::DISCARD.opcode() {
                    if !cur_uniform {
                        divergently_exited = true;
                        effects.divergent_exit = true;
                    }
                } else if op == Instruction::LOOP_BREAK.opcode()
                    || op == Instruction::LOOP_CONTINUE.opcode()
                {
                    if !cur_uniform {
                        effects.divergent_loop_jump = true;
                    }
                } else if op == Instruction::CALL.opcode() {
                    // Calls may write any local argument passed by pointer.
                    let srcs = sources.clone();
                    for arg in srcs.into_iter().skip(1) {
                        mark_operand_non_uniform(arena, arg, non_uniform_locals);
                    }
                }
            }
            AstNodeData::TextureOperation { .. }
            | AstNodeData::Comment(_)
            | AstNodeData::Operand(_) => {
                prev_if_chain_uniform = true;
            }
        }
    }

    effects
}

/// Final collection pass after fixed-point convergence: records every
/// `Instruction::BARRIER` reached under proven workgroup-uniform control flow
/// with no preceding divergent exit.
fn collect_uniform_barriers(
    arena: &AstArena,
    block_id: NodeId,
    enclosing_uniform: bool,
    mut divergently_exited: bool,
    non_uniform_locals: &HashSet<NodeId>,
    non_uniform_loops: &HashSet<NodeId>,
    out: &mut HashSet<NodeId>,
) -> bool {
    let mut any_divergent_exit = false;
    let mut prev_if_chain_uniform = true;

    let children = arena.block_children(block_id);
    for child in children {
        let cur_uniform = enclosing_uniform && !divergently_exited;
        match arena.get(child) {
            AstNodeData::Block {
                block_type,
                condition,
                ..
            } => {
                let block_type = *block_type;
                let condition = *condition;
                let cond_uniform =
                    condition.is_none_or(|c| is_expr_uniform(arena, c, non_uniform_locals));

                let child_uniform = match block_type {
                    AstBlockType::If => {
                        prev_if_chain_uniform = cond_uniform;
                        cur_uniform && cond_uniform
                    }
                    AstBlockType::ElseIf => {
                        let chain_uniform = prev_if_chain_uniform && cond_uniform;
                        prev_if_chain_uniform = chain_uniform;
                        cur_uniform && chain_uniform
                    }
                    AstBlockType::Else => {
                        let u = cur_uniform && prev_if_chain_uniform;
                        prev_if_chain_uniform = true;
                        u
                    }
                    AstBlockType::DoWhile | AstBlockType::While => {
                        prev_if_chain_uniform = true;
                        cur_uniform && cond_uniform && !non_uniform_loops.contains(&child)
                    }
                    AstBlockType::Main => {
                        prev_if_chain_uniform = true;
                        cur_uniform
                    }
                };

                let sub_exit = collect_uniform_barriers(
                    arena,
                    child,
                    child_uniform,
                    divergently_exited,
                    non_uniform_locals,
                    non_uniform_loops,
                    out,
                );
                if sub_exit {
                    divergently_exited = true;
                    any_divergent_exit = true;
                }
            }
            AstNodeData::Operation { inst, .. } => {
                prev_if_chain_uniform = true;
                let op = inst.opcode();
                if op == Instruction::BARRIER.opcode() {
                    if cur_uniform {
                        out.insert(child);
                    }
                } else if (op == Instruction::RETURN.opcode()
                    || op == Instruction::DISCARD.opcode())
                    && !cur_uniform
                {
                    divergently_exited = true;
                    any_divergent_exit = true;
                }
            }
            AstNodeData::Assignment { .. }
            | AstNodeData::TextureOperation { .. }
            | AstNodeData::Comment(_)
            | AstNodeData::Operand(_) => {
                prev_if_chain_uniform = true;
            }
        }
    }

    any_divergent_exit
}

fn mark_operand_non_uniform(
    arena: &AstArena,
    node: NodeId,
    non_uniform_locals: &mut HashSet<NodeId>,
) {
    if let AstNodeData::Operand(op) = arena.get(node) {
        if op.op_type == OperandType::LocalVariable {
            non_uniform_locals.insert(node);
        }
    }
}

/// Returns `true` iff `node` is provably workgroup-uniform given the current
/// set of tainted `non_uniform_locals`.
fn is_expr_uniform(arena: &AstArena, node: NodeId, non_uniform_locals: &HashSet<NodeId>) -> bool {
    match arena.get(node) {
        AstNodeData::Operand(op) => match op.op_type {
            OperandType::Constant | OperandType::ConstantBuffer | OperandType::Undefined => true,
            OperandType::LocalVariable => !non_uniform_locals.contains(&node),
            OperandType::Argument | OperandType::Label | OperandType::Register => false,
        },
        AstNodeData::Operation {
            inst,
            storage_kind,
            sources,
            sources_count,
            ..
        } => {
            let op = inst.opcode();
            if op == Instruction::LOAD.opcode() {
                return is_load_uniform(
                    arena,
                    *storage_kind,
                    &sources[..*sources_count],
                    non_uniform_locals,
                );
            }
            if !is_pure_uniform_op(op) {
                return false;
            }
            sources[..*sources_count]
                .iter()
                .all(|&s| is_expr_uniform(arena, s, non_uniform_locals))
        }
        AstNodeData::TextureOperation { .. }
        | AstNodeData::Block { .. }
        | AstNodeData::Assignment { .. }
        | AstNodeData::Comment(_) => false,
    }
}

/// Returns `true` iff a `LOAD` from `storage_kind` with `sources` produces a
/// workgroup-uniform value.
fn is_load_uniform(
    arena: &AstArena,
    storage_kind: StorageKind,
    sources: &[NodeId],
    non_uniform_locals: &HashSet<NodeId>,
) -> bool {
    match storage_kind {
        StorageKind::ConstantBuffer => sources
            .iter()
            .all(|&s| is_expr_uniform(arena, s, non_uniform_locals)),
        StorageKind::Input => {
            let Some(&var_node) = sources.first() else {
                return false;
            };
            let AstNodeData::Operand(var_op) = arena.get(var_node) else {
                return false;
            };
            if var_op.op_type != OperandType::Constant {
                return false;
            }
            let Some(io_var) = IoVariable::from_i32(var_op.value) else {
                return false;
            };
            let var_uniform = matches!(
                io_var,
                IoVariable::CtaId
                    | IoVariable::BaseInstance
                    | IoVariable::BaseVertex
                    | IoVariable::DrawIndex
                    | IoVariable::PatchVertices
            );
            var_uniform
                && sources[1..]
                    .iter()
                    .all(|&s| is_expr_uniform(arena, s, non_uniform_locals))
        }
        _ => false,
    }
}

/// Conservative allowlist of pure, lane-independent scalar instructions: if
/// every input operand is workgroup-uniform, the result is workgroup-uniform.
const fn is_pure_uniform_op(op: u32) -> bool {
    matches!(
        op,
        x if x == Instruction::ABSOLUTE.opcode()
            || x == Instruction::ADD.opcode()
            || x == Instruction::BITFIELD_EXTRACT_S32.opcode()
            || x == Instruction::BITFIELD_EXTRACT_U32.opcode()
            || x == Instruction::BITFIELD_INSERT.opcode()
            || x == Instruction::BITFIELD_REVERSE.opcode()
            || x == Instruction::BIT_COUNT.opcode()
            || x == Instruction::BITWISE_AND.opcode()
            || x == Instruction::BITWISE_EXCLUSIVE_OR.opcode()
            || x == Instruction::BITWISE_NOT.opcode()
            || x == Instruction::BITWISE_OR.opcode()
            || x == Instruction::CEILING.opcode()
            || x == Instruction::CLAMP.opcode()
            || x == Instruction::CLAMP_U32.opcode()
            || x == Instruction::COMPARE_EQUAL.opcode()
            || x == Instruction::COMPARE_GREATER.opcode()
            || x == Instruction::COMPARE_GREATER_OR_EQUAL.opcode()
            || x == Instruction::COMPARE_GREATER_OR_EQUAL_U32.opcode()
            || x == Instruction::COMPARE_GREATER_U32.opcode()
            || x == Instruction::COMPARE_LESS.opcode()
            || x == Instruction::COMPARE_LESS_OR_EQUAL.opcode()
            || x == Instruction::COMPARE_LESS_OR_EQUAL_U32.opcode()
            || x == Instruction::COMPARE_LESS_U32.opcode()
            || x == Instruction::COMPARE_NOT_EQUAL.opcode()
            || x == Instruction::CONDITIONAL_SELECT.opcode()
            || x == Instruction::CONVERT_FP32_TO_FP64.opcode()
            || x == Instruction::CONVERT_FP64_TO_FP32.opcode()
            || x == Instruction::CONVERT_FP32_TO_S32.opcode()
            || x == Instruction::CONVERT_FP32_TO_U32.opcode()
            || x == Instruction::CONVERT_FP64_TO_S32.opcode()
            || x == Instruction::CONVERT_FP64_TO_U32.opcode()
            || x == Instruction::CONVERT_S32_TO_FP32.opcode()
            || x == Instruction::CONVERT_S32_TO_FP64.opcode()
            || x == Instruction::CONVERT_U32_TO_FP32.opcode()
            || x == Instruction::CONVERT_U32_TO_FP64.opcode()
            || x == Instruction::COPY.opcode()
            || x == Instruction::COSINE.opcode()
            || x == Instruction::DIVIDE.opcode()
            || x == Instruction::EXPONENT_B2.opcode()
            || x == Instruction::FIND_LSB.opcode()
            || x == Instruction::FIND_MSB_S32.opcode()
            || x == Instruction::FIND_MSB_U32.opcode()
            || x == Instruction::FLOOR.opcode()
            || x == Instruction::FUSED_MULTIPLY_ADD.opcode()
            || x == Instruction::IS_NAN.opcode()
            || x == Instruction::LOGARITHM_B2.opcode()
            || x == Instruction::LOGICAL_AND.opcode()
            || x == Instruction::LOGICAL_EXCLUSIVE_OR.opcode()
            || x == Instruction::LOGICAL_NOT.opcode()
            || x == Instruction::LOGICAL_OR.opcode()
            || x == Instruction::MAXIMUM.opcode()
            || x == Instruction::MAXIMUM_U32.opcode()
            || x == Instruction::MINIMUM.opcode()
            || x == Instruction::MINIMUM_U32.opcode()
            || x == Instruction::MODULO.opcode()
            || x == Instruction::MULTIPLY.opcode()
            || x == Instruction::MULTIPLY_HIGH_S32.opcode()
            || x == Instruction::MULTIPLY_HIGH_U32.opcode()
            || x == Instruction::NEGATE.opcode()
            || x == Instruction::PACK_DOUBLE_2X32.opcode()
            || x == Instruction::PACK_HALF_2X16.opcode()
            || x == Instruction::RECIPROCAL_SQUARE_ROOT.opcode()
            || x == Instruction::ROUND.opcode()
            || x == Instruction::SHIFT_LEFT.opcode()
            || x == Instruction::SHIFT_RIGHT_S32.opcode()
            || x == Instruction::SHIFT_RIGHT_U32.opcode()
            || x == Instruction::SINE.opcode()
            || x == Instruction::SQUARE_ROOT.opcode()
            || x == Instruction::SUBTRACT.opcode()
            || x == Instruction::TRUNCATE.opcode()
            || x == Instruction::UNPACK_DOUBLE_2X32.opcode()
            || x == Instruction::UNPACK_HALF_2X16.opcode()
            || x == Instruction::VECTOR_EXTRACT.opcode()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn alloc_load_input(arena: &mut AstArena, io_var: IoVariable, comp: i32) -> NodeId {
        let var_node = arena.alloc_operand(OperandType::Constant, io_var as i32);
        let comp_node = arena.alloc_operand(OperandType::Constant, comp);
        arena.alloc_operation(
            Instruction::LOAD,
            StorageKind::Input,
            false,
            0,
            vec![var_node, comp_node],
            2,
        )
    }

    fn alloc_load_cbuf(arena: &mut AstArena, binding: i32, offset: i32) -> NodeId {
        let b = arena.alloc_operand(OperandType::Constant, binding);
        let o = arena.alloc_operand(OperandType::Constant, offset);
        arena.alloc_operation(
            Instruction::LOAD,
            StorageKind::ConstantBuffer,
            false,
            0,
            vec![b, o],
            2,
        )
    }

    fn alloc_barrier(arena: &mut AstArena) -> NodeId {
        arena.alloc_operation(Instruction::BARRIER, StorageKind::None, false, 0, vec![], 0)
    }

    fn alloc_return(arena: &mut AstArena) -> NodeId {
        arena.alloc_operation(Instruction::RETURN, StorageKind::None, false, 0, vec![], 0)
    }

    #[test]
    fn uniform_loop_and_uniform_early_return_preserve_barriers() {
        let mut arena = AstArena::new();
        let main = arena.alloc_block(AstBlockType::Main, None);

        // wg = CtaId.x; n = cbuf[3][4];
        let wg = arena.alloc_operand(OperandType::LocalVariable, 0);
        let load_wg = alloc_load_input(&mut arena, IoVariable::CtaId, 0);
        let a1 = arena.alloc_assignment(wg, load_wg);
        arena.block_add(main, a1);

        let n = arena.alloc_operand(OperandType::LocalVariable, 1);
        let load_n = alloc_load_cbuf(&mut arena, 3, 4);
        let a2 = arena.alloc_assignment(n, load_n);
        arena.block_add(main, a2);

        // do { barrier(); } while (wg < n);
        let cmp_loop = arena.alloc_operation(
            Instruction::COMPARE_LESS_U32,
            StorageKind::None,
            false,
            0,
            vec![wg, n],
            2,
        );
        let loop_blk = arena.alloc_block(AstBlockType::DoWhile, Some(cmp_loop));
        let b_loop = alloc_barrier(&mut arena);
        arena.block_add(loop_blk, b_loop);
        arena.block_add(main, loop_blk);

        // if (wg == n) { return; }
        let cmp_ret = arena.alloc_operation(
            Instruction::COMPARE_EQUAL,
            StorageKind::None,
            false,
            0,
            vec![wg, n],
            2,
        );
        let if_ret = arena.alloc_block(AstBlockType::If, Some(cmp_ret));
        let ret = alloc_return(&mut arena);
        arena.block_add(if_ret, ret);
        arena.block_add(main, if_ret);

        // barrier() after uniform early return
        let b_after = alloc_barrier(&mut arena);
        arena.block_add(main, b_after);

        let uniform = analyze_uniform_barriers(&arena, main);
        assert!(
            uniform.contains(&b_loop),
            "uniform DoWhile barrier preserved"
        );
        assert!(
            uniform.contains(&b_after),
            "barrier after uniform early return preserved"
        );
    }

    #[test]
    fn divergent_if_else_and_divergent_return_drop_barriers() {
        let mut arena = AstArena::new();
        let main = arena.alloc_block(AstBlockType::Main, None);

        let tid = arena.alloc_operand(OperandType::LocalVariable, 0);
        let load_tid = alloc_load_input(&mut arena, IoVariable::ThreadId, 0);
        let a1 = arena.alloc_assignment(tid, load_tid);
        arena.block_add(main, a1);

        let c16 = arena.alloc_operand(OperandType::Constant, 16);
        let cmp = arena.alloc_operation(
            Instruction::COMPARE_LESS_U32,
            StorageKind::None,
            false,
            0,
            vec![tid, c16],
            2,
        );

        let if_blk = arena.alloc_block(AstBlockType::If, Some(cmp));
        let b_if = alloc_barrier(&mut arena);
        arena.block_add(if_blk, b_if);
        arena.block_add(main, if_blk);

        let else_blk = arena.alloc_block(AstBlockType::Else, None);
        let b_else = alloc_barrier(&mut arena);
        arena.block_add(else_blk, b_else);
        let ret = alloc_return(&mut arena);
        arena.block_add(else_blk, ret);
        arena.block_add(main, else_blk);

        // Barrier in Main after divergent return must be dropped.
        let b_after = alloc_barrier(&mut arena);
        arena.block_add(main, b_after);

        let uniform = analyze_uniform_barriers(&arena, main);
        assert!(!uniform.contains(&b_if));
        assert!(!uniform.contains(&b_else));
        assert!(!uniform.contains(&b_after));
    }

    #[test]
    fn uniform_loop_with_divergent_break_drops_barrier() {
        let mut arena = AstArena::new();
        let main = arena.alloc_block(AstBlockType::Main, None);

        let tid = arena.alloc_operand(OperandType::LocalVariable, 0);
        let load_tid = alloc_load_input(&mut arena, IoVariable::ThreadId, 0);
        let a1 = arena.alloc_assignment(tid, load_tid);
        arena.block_add(main, a1);

        let c1 = arena.alloc_operand(OperandType::Constant, 1);
        let loop_blk = arena.alloc_block(AstBlockType::DoWhile, Some(c1));
        let b_before_break = alloc_barrier(&mut arena);
        arena.block_add(loop_blk, b_before_break);

        let cmp = arena.alloc_operation(
            Instruction::COMPARE_EQUAL,
            StorageKind::None,
            false,
            0,
            vec![tid, c1],
            2,
        );
        let if_break = arena.alloc_block(AstBlockType::If, Some(cmp));
        let brk = arena.alloc_operation(
            Instruction::LOOP_BREAK,
            StorageKind::None,
            false,
            0,
            vec![],
            0,
        );
        arena.block_add(if_break, brk);
        arena.block_add(loop_blk, if_break);
        arena.block_add(main, loop_blk);

        // Barrier AFTER loop reconverges is still uniform (no divergent return).
        let b_after_loop = alloc_barrier(&mut arena);
        arena.block_add(main, b_after_loop);

        let uniform = analyze_uniform_barriers(&arena, main);
        assert!(
            !uniform.contains(&b_before_break),
            "barrier inside loop with divergent break must be dropped"
        );
        assert!(
            uniform.contains(&b_after_loop),
            "barrier after reconverged loop remains uniform"
        );
    }

    #[test]
    fn loop_carried_taint_marks_loop_non_uniform() {
        let mut arena = AstArena::new();
        let main = arena.alloc_block(AstBlockType::Main, None);

        // x = 0; tid = ThreadId.x;
        let x = arena.alloc_operand(OperandType::LocalVariable, 0);
        let c0 = arena.alloc_operand(OperandType::Constant, 0);
        let a0 = arena.alloc_assignment(x, c0);
        arena.block_add(main, a0);

        let tid = arena.alloc_operand(OperandType::LocalVariable, 1);
        let load_tid = alloc_load_input(&mut arena, IoVariable::ThreadId, 0);
        let a1 = arena.alloc_assignment(tid, load_tid);
        arena.block_add(main, a1);

        // do { barrier(); x = x + tid; } while (x < 10);
        let c10 = arena.alloc_operand(OperandType::Constant, 10);
        let cmp = arena.alloc_operation(
            Instruction::COMPARE_LESS,
            StorageKind::None,
            false,
            0,
            vec![x, c10],
            2,
        );
        let loop_blk = arena.alloc_block(AstBlockType::DoWhile, Some(cmp));
        let b_in = alloc_barrier(&mut arena);
        arena.block_add(loop_blk, b_in);
        let add = arena.alloc_operation(
            Instruction::ADD,
            StorageKind::None,
            false,
            0,
            vec![x, tid],
            2,
        );
        let a2 = arena.alloc_assignment(x, add);
        arena.block_add(loop_blk, a2);
        arena.block_add(main, loop_blk);

        let uniform = analyze_uniform_barriers(&arena, main);
        assert!(
            !uniform.contains(&b_in),
            "fixed-point must detect loop-carried non-uniform induction variable"
        );
    }
}
