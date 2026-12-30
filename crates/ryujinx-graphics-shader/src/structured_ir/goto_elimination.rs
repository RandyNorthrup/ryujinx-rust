// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Goto elimination algorithm.
//!
//! Implements a modified version of the algorithm from the paper
//! "Taming Control Flow: A Structured Approach to Eliminating Goto

#![allow(
    clippy::missing_const_for_fn,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::missing_panics_doc
)]
//! Statements".  Converts unstructured gotos into structured control
//! flow (if/else, do-while) within the AST.

use std::collections::HashSet;
use std::hash::BuildHasher;

use crate::ir::{Instruction, OperandType, StorageKind, ir_consts};
use crate::translation::aggregate_type::AggregateType;

use super::ast_node::{AstArena, AstBlockType, AstNodeData, NodeId};
use super::goto_statement::GotoStatement;

/// Eliminates all goto statements by restructuring the AST.
///
/// Any fresh boolean local variables synthesized to propagate swallowed
/// outer-loop `break`/`continue` jumps across newly wrapped `DoWhile` loops
/// are inserted into `locals` so downstream SPIR-V and GLSL backends declare
/// them.
pub fn eliminate<S: BuildHasher>(
    arena: &mut AstArena,
    gotos: &mut [GotoStatement],
    locals: &mut HashSet<NodeId, S>,
) {
    for index in (0..gotos.len()).rev() {
        let stmt = &gotos[index];
        let goto_node = stmt.goto_node;
        let label_node = stmt.goto_temp_asg;

        let mut g_block = parent_block(arena, goto_node);
        let l_block = parent_block(arena, label_node);

        let mut g_level = level(arena, g_block);
        let l_level = level(arena, l_block);

        if indirectly_related(arena, g_block, l_block, g_level, l_level) {
            let mut dr_block = g_block;
            let mut dr_level = g_level;

            loop {
                dr_block = arena.parent(dr_block).expect("parent expected");
                dr_level -= 1;
                if directly_related(arena, dr_block, l_block, dr_level, l_level) {
                    break;
                }
            }

            move_outward(arena, &gotos[index], g_level, dr_level);

            g_block = dr_block;
            g_level = dr_level;

            // Check if the previous sibling is an else block.
            if let Some(prev) = arena.previous_sibling(gotos[index].goto_node) {
                if arena.is_block(prev) && arena.block_type(prev) == AstBlockType::Else {
                    let new_l_block = parent_block(arena, gotos[index].goto_temp_asg);
                    let new_l_level = level(arena, new_l_block);

                    if !indirectly_related(arena, prev, new_l_block, g_level + 1, new_l_level) {
                        gotos[index].is_loop = true;
                    }
                }
            }
        }

        // Reload in case moved.
        let _ = g_block;
        g_block = parent_block(arena, gotos[index].goto_node);
        let l_block = parent_block(arena, gotos[index].goto_temp_asg);
        g_level = level(arena, g_block);
        let l_level = level(arena, l_block);

        if directly_related(arena, g_block, l_block, g_level, l_level) {
            if g_level > l_level {
                move_outward(arena, &gotos[index], g_level, l_level);
            } else {
                if gotos[index].is_loop {
                    lift(arena, &mut gotos[index], locals);
                }
                move_inward(arena, &gotos[index]);
            }
        }

        let goto_node = gotos[index].goto_node;
        let label_node = gotos[index].goto_temp_asg;
        g_block = parent_block(arena, goto_node);

        if gotos[index].is_loop {
            enclose_do_while(arena, &gotos[index].clone(), g_block, label_node, locals);
        } else {
            let cond = gotos[index].condition(arena);
            let first = arena.next_sibling(goto_node);
            if let Some(first) = first {
                enclose(
                    arena,
                    g_block,
                    AstBlockType::If,
                    Some(cond),
                    first,
                    Some(label_node),
                );
            }
        }

        let goto_node = gotos[index].goto_node;
        let g_block = parent_block(arena, goto_node);
        arena.block_remove(g_block, goto_node);
    }
}

// ---------------------------------------------------------------------------
// Relationship checks
// ---------------------------------------------------------------------------

fn indirectly_related(
    arena: &AstArena,
    l_block: NodeId,
    r_block: NodeId,
    l_level: i32,
    r_level: i32,
) -> bool {
    l_block != r_block && !directly_related(arena, l_block, r_block, l_level, r_level)
}

fn directly_related(
    arena: &AstArena,
    l_block: NodeId,
    r_block: NodeId,
    l_level: i32,
    r_level: i32,
) -> bool {
    if l_level == r_level {
        return false;
    }

    let (mut block, mut block_lvl, other, other_lvl) = if l_level > r_level {
        (l_block, l_level, r_block, r_level)
    } else {
        (r_block, r_level, l_block, l_level)
    };

    while block_lvl >= other_lvl {
        if block == other {
            return true;
        }
        if let Some(p) = arena.parent(block) {
            block = p;
        } else {
            break;
        }
        block_lvl -= 1;
    }

    false
}

fn level(arena: &AstArena, mut node: NodeId) -> i32 {
    let mut lvl = 0;
    loop {
        lvl += 1;
        if let Some(p) = arena.parent(node) {
            node = p;
        } else {
            break;
        }
    }
    lvl
}

fn parent_block(arena: &AstArena, node: NodeId) -> NodeId {
    if arena.is_block(node) {
        return arena.parent(node).expect("block must have parent");
    }
    let mut n = node;
    loop {
        if let Some(p) = arena.parent(n) {
            if arena.is_block(p) {
                return p;
            }
            n = p;
        } else {
            return n;
        }
    }
}

// ---------------------------------------------------------------------------
// Tree transformations
// ---------------------------------------------------------------------------

fn lift<S: BuildHasher>(
    arena: &mut AstArena,
    stmt: &mut GotoStatement,
    locals: &mut HashSet<NodeId, S>,
) {
    let block = parent_block(arena, stmt.goto_node);
    let label_parent = parent_block(arena, stmt.goto_temp_asg);
    let path = backwards_path(arena, block, label_parent);

    let mut loop_first = *path.last().expect("path non-empty");

    if arena.is_block(loop_first) && arena.block_type(loop_first) == AstBlockType::Else {
        if let Some(prev) = arena.previous_sibling(loop_first) {
            if arena.is_block(prev) && arena.block_type(prev) == AstBlockType::If {
                loop_first = prev;
            } else {
                panic!("Found an else without a matching if.");
            }
        } else {
            panic!("Found an else without a matching if.");
        }
    }

    let stmt_clone = stmt.clone();
    let new_block = enclose_do_while(arena, &stmt_clone, block, loop_first, locals);

    let goto_node = stmt.goto_node;
    arena.block_remove(block, goto_node);

    if let Some(nb) = new_block {
        arena.block_add_first(nb, goto_node);
    }

    stmt.is_loop = false;
}

fn move_outward(arena: &mut AstArena, stmt: &GotoStatement, g_level: i32, l_level: i32) {
    let origin = parent_block(arena, stmt.goto_node);
    let mut block = origin;
    let mut current_g_level = g_level;

    // Handle loop breaks.
    let mut loop_block = origin;
    let mut loop_level = g_level;

    while loop_level > l_level {
        let child = loop_block;
        loop_block = arena.parent(loop_block).unwrap_or(loop_block);
        loop_level -= 1;

        if arena.is_block(child) && arena.block_type(child) == AstBlockType::DoWhile {
            enclose_single_inst(arena, stmt, Instruction::LOOP_BREAK);

            let goto_node = stmt.goto_node;
            arena.block_remove(block, goto_node);
            arena.block_add_after(loop_block, child, goto_node);

            block = loop_block;
            current_g_level = loop_level;
        }
    }

    let try_insert_else =
        stmt.is_unconditional(arena) && arena.block_type(origin) == AstBlockType::If;

    while current_g_level > l_level {
        let cond = stmt.condition(arena);
        let next = arena.next_sibling(stmt.goto_node);
        if let Some(next) = next {
            enclose(arena, block, AstBlockType::If, Some(cond), next, None);
        }

        let goto_node = stmt.goto_node;
        arena.block_remove(block, goto_node);

        let mut child = block;

        // Skip past else blocks.
        if let Some(next_sib) = arena.next_sibling(child) {
            if arena.is_block(next_sib) && arena.block_type(next_sib) == AstBlockType::Else {
                child = next_sib;
            }
        }

        block = arena.parent(block).unwrap_or(block);
        arena.block_add_after(block, child, goto_node);

        current_g_level -= 1;

        if try_insert_else && child == origin {
            let l_block = parent_block(arena, stmt.goto_temp_asg);
            let last = if block == l_block && !stmt.is_loop {
                Some(stmt.goto_temp_asg)
            } else {
                None
            };

            let next = arena.next_sibling(stmt.goto_node);
            if let Some(next) = next {
                let new_block = enclose(arena, block, AstBlockType::Else, None, next, last);

                if let Some(nb) = new_block {
                    let goto_node = stmt.goto_node;
                    arena.block_remove(block, goto_node);
                    arena.block_add_after(block, nb, goto_node);
                }
            }
        }
    }
}

fn move_inward(arena: &mut AstArena, stmt: &GotoStatement) {
    let block = parent_block(arena, stmt.goto_node);
    let label_parent = parent_block(arena, stmt.goto_temp_asg);
    let path = backwards_path(arena, block, label_parent);

    let mut current_block = block;

    for &child in path.iter().rev() {
        let mut last = child;

        if arena.is_block(child) && arena.block_type(child) == AstBlockType::If {
            let cond = stmt.condition(arena);
            if !arena
                .block_condition(child)
                .is_some_and(|c| contains_cond_comb(arena, c, Instruction::LOGICAL_OR, cond))
            {
                arena.or_block_condition(child, cond);
            }
        } else if arena.is_block(child) && arena.block_type(child) == AstBlockType::Else {
            if let Some(prev) = arena.previous_sibling(child) {
                assert!(
                    arena.is_block(prev) && arena.block_type(prev) == AstBlockType::If,
                    "Found an else without a matching if."
                );
                let cond = stmt.condition(arena);
                let inv_cond = inverse_cond(arena, cond);

                if !arena.block_condition(prev).is_some_and(|c| {
                    contains_cond_comb(arena, c, Instruction::LOGICAL_AND, inv_cond)
                }) {
                    arena.and_block_condition(prev, inv_cond);
                }
                last = prev;
            } else {
                panic!("Found an else without a matching if.");
            }
        }

        let cond = stmt.condition(arena);
        let next = arena.next_sibling(stmt.goto_node);
        if let Some(next) = next {
            enclose(
                arena,
                current_block,
                AstBlockType::If,
                Some(cond),
                next,
                Some(last),
            );
        }

        let goto_node = stmt.goto_node;
        arena.block_remove(current_block, goto_node);
        arena.block_add_first(child, goto_node);

        current_block = child;
    }
}

fn contains_cond_comb(
    arena: &AstArena,
    mut node: NodeId,
    inst: Instruction,
    new_cond: NodeId,
) -> bool {
    loop {
        match arena.get(node) {
            AstNodeData::Operation {
                inst: op_inst,
                sources,
                sources_count,
                ..
            } if *sources_count == 2 => {
                if *op_inst == inst && is_same_cond(arena, sources[1], new_cond) {
                    return true;
                }
                node = sources[0];
            }
            _ => return false,
        }
    }
}

fn enclose_do_while<S: BuildHasher>(
    arena: &mut AstArena,
    stmt: &GotoStatement,
    block: NodeId,
    first: NodeId,
    locals: &mut HashSet<NodeId, S>,
) -> Option<NodeId> {
    if arena.is_block(block) && arena.block_type(block) == AstBlockType::DoWhile {
        if let Some(first_child) = arena.block_first_child(block) {
            if first_child == first {
                let next = arena.next_sibling(stmt.goto_node);
                let block_cond = arena.block_condition(block);
                let stmt_cond = stmt.condition(arena);

                if next.is_some() || !block_cond.is_some_and(|c| is_same_cond(arena, c, stmt_cond))
                {
                    enclose_single_inst(arena, stmt, Instruction::LOOP_CONTINUE);
                }

                // Extend the do-while condition.
                let stmt_cond = stmt.condition(arena);
                if !arena.block_condition(block).is_some_and(|c| {
                    contains_cond_comb(arena, c, Instruction::LOGICAL_OR, stmt_cond)
                }) {
                    arena.or_block_condition(block, stmt_cond);
                }

                return Some(block);
            }
        }
    }

    let cond = stmt.condition(arena);
    let (new_block, created) = enclose_with_created(
        arena,
        block,
        AstBlockType::DoWhile,
        Some(cond),
        first,
        Some(stmt.goto_node),
    )?;
    if created {
        propagate_swallowed_loop_jumps(arena, locals, new_block);
    }
    Some(new_block)
}

/// When a newly created `DoWhile` block (`new_loop`) encloses statements that
/// already contain free `LOOP_BREAK` or `LOOP_CONTINUE` operations (emitted
/// earlier for an outer `DoWhile` loop), those unlabeled jumps would be
/// captured by `new_loop` and stop reaching the outer loop (turning an outer
/// `do { ... } while (true)` into an infinite GPU hang).
///
/// Conversely, hoisting an inner guard condition outside `new_loop` is unsound
/// whenever the jump sits under additional enclosing guards (such as
/// `if (cond1) { if (cond2) break; }`) or when the condition changes later
/// inside `new_loop`.
///
/// For each kind of free outer jump found anywhere inside `new_loop` (recursing
/// into `If`, `ElseIf`, and `Else`, while stopping at nested `DoWhile`/`While`
/// loops whose jumps target those inner loops):
/// 1. Allocate a fresh boolean local flag (registered in `locals`) and
///    initialize it to `false` at the function root (if nested) and right
///    before `new_loop` so every outer iteration starts clean.
/// 2. At each captured jump site inside `new_loop`, set `flag = true`
///    immediately before the jump and rewrite any `LOOP_CONTINUE` into
///    `LOOP_BREAK` so `new_loop` exits immediately without disturbing
///    enclosing branch guards or preceding statements.
/// 3. Immediately after `new_loop`, emit
///    `if (flag) { flag = false; <original_jump>; }` so control propagates to
///    the outer loop inductively across arbitrarily many nested passes.
fn propagate_swallowed_loop_jumps<S: BuildHasher>(
    arena: &mut AstArena,
    locals: &mut HashSet<NodeId, S>,
    new_loop: NodeId,
) {
    let mut free_breaks = Vec::new();
    let mut free_continues = Vec::new();
    collect_free_loop_jumps(arena, new_loop, &mut free_breaks, &mut free_continues);

    let mut anchor = new_loop;
    if !free_breaks.is_empty() {
        anchor = rewrite_swallowed_jumps(
            arena,
            locals,
            new_loop,
            anchor,
            &free_breaks,
            Instruction::LOOP_BREAK,
        );
    }
    if !free_continues.is_empty() {
        let _ = rewrite_swallowed_jumps(
            arena,
            locals,
            new_loop,
            anchor,
            &free_continues,
            Instruction::LOOP_CONTINUE,
        );
    }
}

fn rewrite_swallowed_jumps<S: BuildHasher>(
    arena: &mut AstArena,
    locals: &mut HashSet<NodeId, S>,
    new_loop: NodeId,
    anchor: NodeId,
    jumps: &[(NodeId, NodeId)],
    outer_inst: Instruction,
) -> NodeId {
    let parent_block = arena.parent(new_loop).expect("new_loop must have parent");
    let flag = arena.alloc_local(AggregateType::BOOL);
    locals.insert(flag);

    // Initialize at function entry so `flag` is always defined even if a later
    // `move_inward` skips statements preceding `new_loop`.
    let root = root_block(arena, parent_block);
    if root != parent_block && arena.is_block(root) && arena.block_type(root) == AstBlockType::Main
    {
        let root_false = alloc_bool_const(arena, false);
        let root_init = arena.alloc_assignment(flag, root_false);
        arena.block_add_first(root, root_init);
    }

    // Reset before entering `new_loop` on every iteration of the enclosing loop.
    let pre_false = alloc_bool_const(arena, false);
    let pre_init = arena.alloc_assignment(flag, pre_false);
    arena.block_add_before(parent_block, new_loop, pre_init);

    // Set `flag = true` right before each free jump inside `new_loop` and
    // ensure the jump exits `new_loop` immediately via `LOOP_BREAK`.
    for &(jump_block, jump_node) in jumps {
        let set_true = alloc_bool_const(arena, true);
        let set_asg = arena.alloc_assignment(flag, set_true);
        arena.block_add_before(jump_block, jump_node, set_asg);
        if let AstNodeData::Operation { inst, .. } = arena.get_mut(jump_node) {
            *inst = Instruction::LOOP_BREAK;
        }
    }

    // Propagate the jump to the enclosing loop right after `new_loop`, resetting
    // `flag` before leaving so subsequent outer iterations observe `false`.
    let guard = arena.alloc_block(AstBlockType::If, Some(flag));
    let reset_false = alloc_bool_const(arena, false);
    let reset_asg = arena.alloc_assignment(flag, reset_false);
    let outer_jump = arena.alloc_operation(outer_inst, StorageKind::None, false, 0, vec![], 0);
    arena.block_add(guard, reset_asg);
    arena.block_add(guard, outer_jump);
    arena.block_add_after(parent_block, anchor, guard);
    guard
}

fn collect_free_loop_jumps(
    arena: &AstArena,
    block: NodeId,
    free_breaks: &mut Vec<(NodeId, NodeId)>,
    free_continues: &mut Vec<(NodeId, NodeId)>,
) {
    for child in arena.iter_block_children(block) {
        match arena.get(child) {
            AstNodeData::Block { block_type, .. } => {
                // Jumps inside an already-nested loop target that inner loop.
                if !matches!(block_type, AstBlockType::DoWhile | AstBlockType::While) {
                    collect_free_loop_jumps(arena, child, free_breaks, free_continues);
                }
            }
            AstNodeData::Operation { inst, .. } => {
                if *inst == Instruction::LOOP_BREAK {
                    free_breaks.push((block, child));
                } else if *inst == Instruction::LOOP_CONTINUE {
                    free_continues.push((block, child));
                }
            }
            _ => {}
        }
    }
}

fn alloc_bool_const(arena: &mut AstArena, value: bool) -> NodeId {
    let raw = if value {
        ir_consts::TRUE
    } else {
        ir_consts::FALSE
    };
    arena.alloc_operand(OperandType::Constant, raw)
}

fn root_block(arena: &AstArena, mut block: NodeId) -> NodeId {
    while let Some(parent) = arena.parent(block) {
        block = parent;
    }
    block
}

fn enclose_single_inst(arena: &mut AstArena, stmt: &GotoStatement, inst: Instruction) {
    let block = parent_block(arena, stmt.goto_node);
    let cond = stmt.condition(arena);

    let new_block = arena.alloc_block(AstBlockType::If, Some(cond));
    arena.block_add_after(block, stmt.goto_node, new_block);

    let op = arena.alloc_operation(inst, StorageKind::None, false, 0, vec![], 0);
    arena.block_add(new_block, op);
}

fn enclose(
    arena: &mut AstArena,
    block: NodeId,
    block_type: AstBlockType,
    cond: Option<NodeId>,
    first: NodeId,
    last: Option<NodeId>,
) -> Option<NodeId> {
    enclose_with_created(arena, block, block_type, cond, first, last).map(|(id, _)| id)
}

fn enclose_with_created(
    arena: &mut AstArena,
    block: NodeId,
    block_type: AstBlockType,
    cond: Option<NodeId>,
    first: NodeId,
    last: Option<NodeId>,
) -> Option<(NodeId, bool)> {
    if Some(first) == last {
        return None;
    }

    let actual_cond = if block_type == AstBlockType::If {
        cond.map(|c| inverse_cond(arena, c))
    } else {
        cond
    };

    // Check if we can reuse an existing block.
    let next = arena.next_sibling(first);
    let has_single_node = next == last;

    if has_single_node
        && arena.is_block(first)
        && arena.block_type(first) == block_type
        && cond_matches(arena, arena.block_condition(first), actual_cond)
    {
        return Some((first, false));
    }

    let new_block = arena.alloc_block(block_type, actual_cond);
    arena.block_add_before(block, first, new_block);

    let mut current = first;
    loop {
        if Some(current) == last {
            break;
        }
        let next = arena.next_sibling(current);
        arena.block_remove(block, current);
        arena.block_add(new_block, current);
        match next {
            Some(n) => current = n,
            None => break,
        }
    }

    Some((new_block, true))
}

fn cond_matches(arena: &AstArena, a: Option<NodeId>, b: Option<NodeId>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(a), Some(b)) => is_same_cond(arena, a, b),
        _ => false,
    }
}

fn is_same_cond(arena: &AstArena, l: NodeId, r: NodeId) -> bool {
    // Unwrap LogicalNot on both sides.
    let (l_inner, l_is_not) = unwrap_not(arena, l);
    let (r_inner, r_is_not) = unwrap_not(arena, r);

    if l_is_not != r_is_not {
        return false;
    }

    l_inner == r_inner
}

fn unwrap_not(arena: &AstArena, node: NodeId) -> (NodeId, bool) {
    if let AstNodeData::Operation { inst, sources, .. } = arena.get(node) {
        if *inst == Instruction::LOGICAL_NOT && !sources.is_empty() {
            return (sources[0], true);
        }
    }
    (node, false)
}

/// Creates a `LogicalNot` wrapping the given condition.
pub fn inverse_cond(arena: &mut AstArena, cond: NodeId) -> NodeId {
    arena.alloc_operation(
        Instruction::LOGICAL_NOT,
        crate::ir::StorageKind::None,
        false,
        0,
        vec![cond],
        1,
    )
}

fn backwards_path(arena: &AstArena, top: NodeId, mut bottom: NodeId) -> Vec<NodeId> {
    let mut path = Vec::new();
    while bottom != top {
        path.push(bottom);
        bottom = arena.parent(bottom).expect("expected parent");
    }
    path
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Flow {
        Normal,
        Break,
        Continue,
    }

    fn eval_expr(arena: &AstArena, node: NodeId, env: &HashMap<NodeId, i32>) -> i32 {
        match arena.get(node) {
            AstNodeData::Operand(op) => match op.op_type {
                OperandType::Constant => op.value,
                OperandType::LocalVariable => *env
                    .get(&node)
                    .unwrap_or_else(|| panic!("local {node:?} read before initialization")),
                other => panic!("unexpected operand type {other:?}"),
            },
            AstNodeData::Operation { inst, sources, .. } => eval_op(arena, *inst, sources, env),
            other => panic!("unexpected expression node {other:?}"),
        }
    }

    fn eval_op(
        arena: &AstArena,
        inst: Instruction,
        sources: &[NodeId],
        env: &HashMap<NodeId, i32>,
    ) -> i32 {
        match inst {
            Instruction::LOGICAL_NOT => {
                if eval_expr(arena, sources[0], env) == 0 {
                    ir_consts::TRUE
                } else {
                    ir_consts::FALSE
                }
            }
            Instruction::LOGICAL_AND => {
                let lhs = eval_expr(arena, sources[0], env) != 0;
                let rhs = eval_expr(arena, sources[1], env) != 0;
                if lhs && rhs {
                    ir_consts::TRUE
                } else {
                    ir_consts::FALSE
                }
            }
            Instruction::LOGICAL_OR => {
                let lhs = eval_expr(arena, sources[0], env) != 0;
                let rhs = eval_expr(arena, sources[1], env) != 0;
                if lhs || rhs {
                    ir_consts::TRUE
                } else {
                    ir_consts::FALSE
                }
            }
            Instruction::ADD => {
                eval_expr(arena, sources[0], env).wrapping_add(eval_expr(arena, sources[1], env))
            }
            Instruction::COMPARE_EQUAL => {
                if eval_expr(arena, sources[0], env) == eval_expr(arena, sources[1], env) {
                    ir_consts::TRUE
                } else {
                    ir_consts::FALSE
                }
            }
            Instruction::COMPARE_LESS => {
                if eval_expr(arena, sources[0], env) < eval_expr(arena, sources[1], env) {
                    ir_consts::TRUE
                } else {
                    ir_consts::FALSE
                }
            }
            other => panic!("unsupported test op {other:?}"),
        }
    }

    fn eval_do_while(
        arena: &AstArena,
        block: NodeId,
        env: &mut HashMap<NodeId, i32>,
        budget: &mut usize,
    ) {
        loop {
            assert!(*budget > 0, "infinite loop detected while evaluating AST");
            *budget -= 1;

            match eval_block(arena, block, env, budget) {
                Flow::Break => break,
                Flow::Normal | Flow::Continue => {}
            }

            let keep_going = arena
                .block_condition(block)
                .is_some_and(|c| eval_expr(arena, c, env) != 0);
            if !keep_going {
                break;
            }
        }
    }

    fn eval_child_block(
        arena: &AstArena,
        child: NodeId,
        block_type: AstBlockType,
        prev_branch_taken: &mut bool,
        env: &mut HashMap<NodeId, i32>,
        budget: &mut usize,
    ) -> Flow {
        match block_type {
            AstBlockType::If => {
                let cond = arena
                    .block_condition(child)
                    .is_some_and(|c| eval_expr(arena, c, env) != 0);
                *prev_branch_taken = cond;
                if cond {
                    eval_block(arena, child, env, budget)
                } else {
                    Flow::Normal
                }
            }
            AstBlockType::ElseIf => {
                if *prev_branch_taken {
                    return Flow::Normal;
                }
                let cond = arena
                    .block_condition(child)
                    .is_some_and(|c| eval_expr(arena, c, env) != 0);
                *prev_branch_taken = cond;
                if cond {
                    eval_block(arena, child, env, budget)
                } else {
                    Flow::Normal
                }
            }
            AstBlockType::Else => {
                let run_else = !*prev_branch_taken;
                *prev_branch_taken = false;
                if run_else {
                    eval_block(arena, child, env, budget)
                } else {
                    Flow::Normal
                }
            }
            AstBlockType::DoWhile => {
                *prev_branch_taken = false;
                eval_do_while(arena, child, env, budget);
                Flow::Normal
            }
            AstBlockType::Main => {
                *prev_branch_taken = false;
                eval_block(arena, child, env, budget)
            }
            AstBlockType::While => panic!("unexpected While block in test"),
        }
    }

    fn eval_block(
        arena: &AstArena,
        block: NodeId,
        env: &mut HashMap<NodeId, i32>,
        budget: &mut usize,
    ) -> Flow {
        let mut prev_branch_taken = false;
        for child in arena.iter_block_children(block) {
            match arena.get(child) {
                AstNodeData::Block { block_type, .. } => {
                    let flow = eval_child_block(
                        arena,
                        child,
                        *block_type,
                        &mut prev_branch_taken,
                        env,
                        budget,
                    );
                    if flow != Flow::Normal {
                        return flow;
                    }
                }
                AstNodeData::Assignment {
                    destination,
                    source,
                } => {
                    prev_branch_taken = false;
                    let val = eval_expr(arena, *source, env);
                    env.insert(*destination, val);
                }
                AstNodeData::Operation { inst, .. } => {
                    prev_branch_taken = false;
                    if *inst == Instruction::LOOP_BREAK {
                        return Flow::Break;
                    }
                    if *inst == Instruction::LOOP_CONTINUE {
                        return Flow::Continue;
                    }
                }
                AstNodeData::Comment(_)
                | AstNodeData::Operand(_)
                | AstNodeData::TextureOperation { .. } => {
                    prev_branch_taken = false;
                }
            }
        }
        Flow::Normal
    }

    fn append_add_const(arena: &mut AstArena, block: NodeId, var: NodeId, delta: i32) {
        let delta_const = arena.alloc_operand(OperandType::Constant, delta);
        let add = arena.alloc_operation(
            Instruction::ADD,
            StorageKind::None,
            false,
            0,
            vec![var, delta_const],
            2,
        );
        let asg = arena.alloc_assignment(var, add);
        arena.block_add(block, asg);
    }

    fn append_break_when_eq(arena: &mut AstArena, block: NodeId, var: NodeId, limit: i32) {
        let limit_const = arena.alloc_operand(OperandType::Constant, limit);
        let cmp = arena.alloc_operation(
            Instruction::COMPARE_EQUAL,
            StorageKind::None,
            false,
            0,
            vec![var, limit_const],
            2,
        );
        let guard = arena.alloc_block(AstBlockType::If, Some(cmp));
        let brk = arena.alloc_operation(
            Instruction::LOOP_BREAK,
            StorageKind::None,
            false,
            0,
            vec![],
            0,
        );
        arena.block_add(guard, brk);
        arena.block_add(block, guard);
    }

    fn alloc_jump_op(arena: &mut AstArena, inst: Instruction) -> NodeId {
        arena.alloc_operation(inst, StorageKind::None, false, 0, vec![], 0)
    }

    fn has_direct_child_do_while(arena: &AstArena, block: NodeId) -> bool {
        arena
            .iter_block_children(block)
            .any(|c| arena.is_block(c) && arena.block_type(c) == AstBlockType::DoWhile)
    }

    #[test]
    fn move_inward_updates_if_block_condition_with_logical_or() {
        let mut arena = AstArena::new();
        let mut locals = HashSet::new();
        let main_block = arena.alloc_block(AstBlockType::Main, None);
        let orig_cond = arena.alloc_local(AggregateType::BOOL);
        let goto_var = arena.alloc_local(AggregateType::BOOL);
        let false_const = arena.alloc_operand(OperandType::Constant, 0);

        // Place goto_node in main_block before if_block, and label inside if_block.
        let goto_node = alloc_jump_op(&mut arena, Instruction::BRANCH_IF_TRUE);
        arena.block_add(main_block, goto_node);

        let if_block = arena.alloc_block(AstBlockType::If, Some(orig_cond));
        let label_asg = arena.alloc_assignment(goto_var, false_const);
        arena.block_add(if_block, label_asg);
        arena.block_add(main_block, if_block);

        let mut gotos = vec![GotoStatement::new(goto_node, label_asg, false)];
        eliminate(&mut arena, &mut gotos, &mut locals);

        let cond = arena
            .block_condition(if_block)
            .expect("if_block must keep a condition");
        match arena.get(cond) {
            AstNodeData::Operation { inst, sources, .. } => {
                assert_eq!(*inst, Instruction::LOGICAL_OR);
                assert_eq!(sources[0], orig_cond);
                assert_eq!(sources[1], goto_var);
            }
            other => panic!("expected LogicalOr condition, got {other:?}"),
        }
    }

    #[test]
    fn inner_do_while_propagates_swallowed_outer_loop_break() {
        let mut arena = AstArena::new();
        let mut locals = HashSet::new();
        let main_block = arena.alloc_block(AstBlockType::Main, None);
        let true_const = arena.alloc_operand(OperandType::Constant, ir_consts::TRUE);
        let false_const = arena.alloc_operand(OperandType::Constant, ir_consts::FALSE);
        let outer_exit_var = arena.alloc_local(AggregateType::BOOL);
        let inner_loop_var = arena.alloc_local(AggregateType::BOOL);
        let outer_iters = arena.alloc_local(AggregateType::S32);
        locals.extend([outer_exit_var, inner_loop_var, outer_iters]);

        // Outer `do { ... } while (true)` containing a preamble before
        // `inner_label` so `goto_inner` creates a synthetic inner `DoWhile`:
        //   outer_iters += 1;
        //   inner_label: inner_loop_var = false;
        //   goto_outer_exit (exits outer loop to `outer_label` after outer loop)
        //   goto_inner_back (backward loop goto to `inner_label`)
        let outer_loop = arena.alloc_block(AstBlockType::DoWhile, Some(true_const));
        append_add_const(&mut arena, outer_loop, outer_iters, 1);
        let inner_label = arena.alloc_assignment(inner_loop_var, false_const);
        let goto_outer = alloc_jump_op(&mut arena, Instruction::BRANCH_IF_TRUE);
        let goto_inner = alloc_jump_op(&mut arena, Instruction::BRANCH_IF_TRUE);
        arena.block_add(outer_loop, inner_label);
        arena.block_add(outer_loop, goto_outer);
        arena.block_add(outer_loop, goto_inner);
        arena.block_add(main_block, outer_loop);

        let outer_label = arena.alloc_assignment(outer_exit_var, false_const);
        arena.block_add(main_block, outer_label);

        let locals_before = locals.len();
        let mut gotos = vec![
            GotoStatement::new(goto_inner, inner_label, true),
            GotoStatement::new(goto_outer, outer_label, false),
        ];
        eliminate(&mut arena, &mut gotos, &mut locals);

        assert!(
            has_direct_child_do_while(&arena, outer_loop),
            "goto_inner must wrap the region in a synthetic inner DoWhile"
        );
        assert_eq!(
            locals.len(),
            locals_before + 1,
            "propagate_swallowed_loop_jumps must register the fresh outer_break flag"
        );

        let mut env = HashMap::from([
            (outer_exit_var, ir_consts::TRUE),
            (inner_loop_var, ir_consts::TRUE),
            (outer_iters, 0),
        ]);
        let mut budget = 32;
        assert_eq!(
            eval_block(&arena, main_block, &mut env, &mut budget),
            Flow::Normal
        );
        assert_eq!(env[&outer_iters], 1);
    }

    #[test]
    fn swallowed_break_in_multi_stmt_if_and_else_preserves_side_effects_and_exits() {
        let mut arena = AstArena::new();
        let mut locals = HashSet::new();
        let main_block = arena.alloc_block(AstBlockType::Main, None);
        let true_const = arena.alloc_operand(OperandType::Constant, ir_consts::TRUE);
        let false_const = arena.alloc_operand(OperandType::Constant, ir_consts::FALSE);

        let branch_sel = arena.alloc_local(AggregateType::BOOL);
        let else_break = arena.alloc_local(AggregateType::BOOL);
        let inner_loop_var = arena.alloc_local(AggregateType::BOOL);
        let outer_iters = arena.alloc_local(AggregateType::S32);
        let trace = arena.alloc_local(AggregateType::S32);
        let after_branch = arena.alloc_local(AggregateType::S32);
        let after_inner = arena.alloc_local(AggregateType::S32);
        locals.extend([
            branch_sel,
            else_break,
            inner_loop_var,
            outer_iters,
            trace,
            after_branch,
            after_inner,
        ]);

        // Outer `do { ... } while (true)` with a synthetic inner `DoWhile`
        // wrapping BOTH a multi-statement `If` break AND an `Else` break.
        let outer_loop = arena.alloc_block(AstBlockType::DoWhile, Some(true_const));
        append_add_const(&mut arena, outer_loop, outer_iters, 1);

        let inner_label = arena.alloc_assignment(inner_loop_var, false_const);
        arena.block_add(outer_loop, inner_label);

        let if_blk = arena.alloc_block(AstBlockType::If, Some(branch_sel));
        append_add_const(&mut arena, if_blk, trace, 10);
        let if_exit = alloc_jump_op(&mut arena, Instruction::LOOP_BREAK);
        arena.block_add(if_blk, if_exit);
        arena.block_add(outer_loop, if_blk);

        let else_blk = arena.alloc_block(AstBlockType::Else, None);
        append_add_const(&mut arena, else_blk, trace, 100);
        let else_if_brk = arena.alloc_block(AstBlockType::If, Some(else_break));
        append_add_const(&mut arena, else_if_brk, trace, 1000);
        let else_exit = alloc_jump_op(&mut arena, Instruction::LOOP_BREAK);
        arena.block_add(else_if_brk, else_exit);
        arena.block_add(else_blk, else_if_brk);
        arena.block_add(outer_loop, else_blk);

        append_add_const(&mut arena, outer_loop, after_branch, 1);
        let goto_inner = alloc_jump_op(&mut arena, Instruction::BRANCH_IF_TRUE);
        arena.block_add(outer_loop, goto_inner);

        append_add_const(&mut arena, outer_loop, after_inner, 1);
        append_break_when_eq(&mut arena, outer_loop, outer_iters, 3);
        arena.block_add(main_block, outer_loop);

        let locals_before = locals.len();
        let mut gotos = vec![GotoStatement::new(goto_inner, inner_label, true)];
        eliminate(&mut arena, &mut gotos, &mut locals);

        assert!(has_direct_child_do_while(&arena, outer_loop));
        assert_eq!(locals.len(), locals_before + 1);

        // 1) Multi-statement `If` takes side effect (+10) and exits outer loop.
        let mut env_if = HashMap::from([
            (branch_sel, ir_consts::TRUE),
            (else_break, ir_consts::FALSE),
            (inner_loop_var, ir_consts::TRUE),
            (outer_iters, 0),
            (trace, 0),
            (after_branch, 0),
            (after_inner, 0),
        ]);
        let mut budget = 64;
        assert_eq!(
            eval_block(&arena, main_block, &mut env_if, &mut budget),
            Flow::Normal
        );
        assert_eq!(env_if[&outer_iters], 1);
        assert_eq!(env_if[&trace], 10);
        assert_eq!(env_if[&after_branch], 0);
        assert_eq!(env_if[&after_inner], 0);

        // 2) `Else` branch takes both side effects (+100, +1000) and exits outer loop.
        let mut env_else = HashMap::from([
            (branch_sel, ir_consts::FALSE),
            (else_break, ir_consts::TRUE),
            (inner_loop_var, ir_consts::TRUE),
            (outer_iters, 0),
            (trace, 0),
            (after_branch, 0),
            (after_inner, 0),
        ]);
        let mut budget = 64;
        assert_eq!(
            eval_block(&arena, main_block, &mut env_else, &mut budget),
            Flow::Normal
        );
        assert_eq!(env_else[&outer_iters], 1);
        assert_eq!(env_else[&trace], 1100);
        assert_eq!(env_else[&after_branch], 0);
        assert_eq!(env_else[&after_inner], 0);

        // 3) Neither branch breaks -> outer loop runs all 3 bounded iterations.
        let mut env_none = HashMap::from([
            (branch_sel, ir_consts::FALSE),
            (else_break, ir_consts::FALSE),
            (inner_loop_var, ir_consts::FALSE),
            (outer_iters, 0),
            (trace, 0),
            (after_branch, 0),
            (after_inner, 0),
        ]);
        let mut budget = 64;
        assert_eq!(
            eval_block(&arena, main_block, &mut env_none, &mut budget),
            Flow::Normal
        );
        assert_eq!(env_none[&outer_iters], 3);
        assert_eq!(env_none[&trace], 300);
        assert_eq!(env_none[&after_branch], 3);
        assert_eq!(env_none[&after_inner], 3);
    }

    #[test]
    fn nested_if_break_is_not_hoisted_outside_outer_condition() {
        let mut arena = AstArena::new();
        let mut locals = HashSet::new();
        let main_block = arena.alloc_block(AstBlockType::Main, None);
        let true_const = arena.alloc_operand(OperandType::Constant, ir_consts::TRUE);
        let false_const = arena.alloc_operand(OperandType::Constant, ir_consts::FALSE);

        let outer_guard_cond = arena.alloc_local(AggregateType::BOOL);
        let inner_guard_cond = arena.alloc_local(AggregateType::BOOL);
        let inner_loop_var = arena.alloc_local(AggregateType::BOOL);
        let outer_iters = arena.alloc_local(AggregateType::S32);
        let after_inner = arena.alloc_local(AggregateType::S32);
        locals.extend([
            outer_guard_cond,
            inner_guard_cond,
            inner_loop_var,
            outer_iters,
            after_inner,
        ]);

        let outer_loop = arena.alloc_block(AstBlockType::DoWhile, Some(true_const));
        append_add_const(&mut arena, outer_loop, outer_iters, 1);

        let inner_label = arena.alloc_assignment(inner_loop_var, false_const);
        arena.block_add(outer_loop, inner_label);

        // Nested guard: `if (outer_guard_cond) { if (inner_guard_cond) { LOOP_BREAK; } }`
        let outer_if = arena.alloc_block(AstBlockType::If, Some(outer_guard_cond));
        let inner_if = arena.alloc_block(AstBlockType::If, Some(inner_guard_cond));
        let brk = alloc_jump_op(&mut arena, Instruction::LOOP_BREAK);
        arena.block_add(inner_if, brk);
        arena.block_add(outer_if, inner_if);
        arena.block_add(outer_loop, outer_if);

        let goto_inner = alloc_jump_op(&mut arena, Instruction::BRANCH_IF_TRUE);
        arena.block_add(outer_loop, goto_inner);

        append_add_const(&mut arena, outer_loop, after_inner, 1);
        append_break_when_eq(&mut arena, outer_loop, outer_iters, 3);
        arena.block_add(main_block, outer_loop);

        let mut gotos = vec![GotoStatement::new(goto_inner, inner_label, true)];
        eliminate(&mut arena, &mut gotos, &mut locals);

        assert!(has_direct_child_do_while(&arena, outer_loop));
        // `inner_guard_cond` must NEVER be hoisted directly onto `outer_loop`
        // outside `outer_guard_cond`.
        let hoisted_inner_cond = arena.iter_block_children(outer_loop).any(|c| {
            arena.is_block(c)
                && arena.block_type(c) == AstBlockType::If
                && arena.block_condition(c) == Some(inner_guard_cond)
        });
        assert!(
            !hoisted_inner_cond,
            "inner_guard_cond must not be hoisted outside enclosing if(outer_guard_cond)"
        );

        for (outer_val, inner_val, expected_iters, expected_after) in [
            (false, true, 3, 3),
            (true, false, 3, 3),
            (false, false, 3, 3),
            (true, true, 1, 0),
        ] {
            let mut env = HashMap::from([
                (
                    outer_guard_cond,
                    if outer_val {
                        ir_consts::TRUE
                    } else {
                        ir_consts::FALSE
                    },
                ),
                (
                    inner_guard_cond,
                    if inner_val {
                        ir_consts::TRUE
                    } else {
                        ir_consts::FALSE
                    },
                ),
                (inner_loop_var, ir_consts::FALSE),
                (outer_iters, 0),
                (after_inner, 0),
            ]);
            let mut budget = 64;
            assert_eq!(
                eval_block(&arena, main_block, &mut env, &mut budget),
                Flow::Normal
            );
            assert_eq!(
                env[&outer_iters], expected_iters,
                "outer_iters mismatch for outer_val={outer_val}, inner_val={inner_val}"
            );
            assert_eq!(
                env[&after_inner], expected_after,
                "after_inner mismatch for outer_val={outer_val}, inner_val={inner_val}"
            );
        }
    }

    #[test]
    fn swallowed_continue_in_else_mixed_with_break_and_nested_loop() {
        let mut arena = AstArena::new();
        let mut locals = HashSet::new();
        let main_block = arena.alloc_block(AstBlockType::Main, None);
        let false_const = arena.alloc_operand(OperandType::Constant, ir_consts::FALSE);

        let do_outer_break = arena.alloc_local(AggregateType::BOOL);
        let do_outer_continue = arena.alloc_local(AggregateType::BOOL);
        let nested_break = arena.alloc_local(AggregateType::BOOL);
        let nested_continue = arena.alloc_local(AggregateType::BOOL);
        let inner_loop_var = arena.alloc_local(AggregateType::BOOL);
        let outer_iters = arena.alloc_local(AggregateType::S32);
        let nested_iters = arena.alloc_local(AggregateType::S32);
        let break_hits = arena.alloc_local(AggregateType::S32);
        let continue_hits = arena.alloc_local(AggregateType::S32);
        let after_mixed = arena.alloc_local(AggregateType::S32);
        let after_inner = arena.alloc_local(AggregateType::S32);
        locals.extend([
            do_outer_break,
            do_outer_continue,
            nested_break,
            nested_continue,
            inner_loop_var,
            outer_iters,
            nested_iters,
            break_hits,
            continue_hits,
            after_mixed,
            after_inner,
        ]);

        // Outer `do { ... } while (outer_iters < 3)`
        let c3 = arena.alloc_operand(OperandType::Constant, 3);
        let outer_cond = arena.alloc_operation(
            Instruction::COMPARE_LESS,
            StorageKind::None,
            false,
            0,
            vec![outer_iters, c3],
            2,
        );
        let outer_loop = arena.alloc_block(AstBlockType::DoWhile, Some(outer_cond));
        append_add_const(&mut arena, outer_loop, outer_iters, 1);

        let inner_label = arena.alloc_assignment(inner_loop_var, false_const);
        arena.block_add(outer_loop, inner_label);

        // Pre-existing nested `DoWhile` whose own `LOOP_BREAK`/`LOOP_CONTINUE`
        // MUST stay bound to `nested_loop` and NOT be hijacked for `outer_loop`.
        let nested_step = arena.alloc_local(AggregateType::S32);
        locals.insert(nested_step);
        let c0 = arena.alloc_operand(OperandType::Constant, 0);
        let reset_nested = arena.alloc_assignment(nested_step, c0);
        arena.block_add(outer_loop, reset_nested);

        let c2 = arena.alloc_operand(OperandType::Constant, 2);
        let nested_cond = arena.alloc_operation(
            Instruction::COMPARE_LESS,
            StorageKind::None,
            false,
            0,
            vec![nested_step, c2],
            2,
        );
        let nested_loop = arena.alloc_block(AstBlockType::DoWhile, Some(nested_cond));
        append_add_const(&mut arena, nested_loop, nested_step, 1);
        append_add_const(&mut arena, nested_loop, nested_iters, 1);

        let nested_if_brk = arena.alloc_block(AstBlockType::If, Some(nested_break));
        let nested_brk_op = alloc_jump_op(&mut arena, Instruction::LOOP_BREAK);
        arena.block_add(nested_if_brk, nested_brk_op);
        arena.block_add(nested_loop, nested_if_brk);

        let nested_if_cont = arena.alloc_block(AstBlockType::If, Some(nested_continue));
        let nested_cont_reset = alloc_bool_const(&mut arena, false);
        let nested_cont_clear = arena.alloc_assignment(nested_continue, nested_cont_reset);
        let nested_cont_op = alloc_jump_op(&mut arena, Instruction::LOOP_CONTINUE);
        arena.block_add(nested_if_cont, nested_cont_clear);
        arena.block_add(nested_if_cont, nested_cont_op);
        arena.block_add(nested_loop, nested_if_cont);
        arena.block_add(outer_loop, nested_loop);

        // Mixed outer `LOOP_BREAK` (in `If`) and outer `LOOP_CONTINUE` (in `Else`).
        let mix_if = arena.alloc_block(AstBlockType::If, Some(do_outer_break));
        append_add_const(&mut arena, mix_if, break_hits, 1);
        let mix_brk = alloc_jump_op(&mut arena, Instruction::LOOP_BREAK);
        arena.block_add(mix_if, mix_brk);
        arena.block_add(outer_loop, mix_if);

        let mix_else = arena.alloc_block(AstBlockType::Else, None);
        let cont_if = arena.alloc_block(AstBlockType::If, Some(do_outer_continue));
        append_add_const(&mut arena, cont_if, continue_hits, 1);
        let clear_cont_c = alloc_bool_const(&mut arena, false);
        let clear_cont = arena.alloc_assignment(do_outer_continue, clear_cont_c);
        let mix_cont = alloc_jump_op(&mut arena, Instruction::LOOP_CONTINUE);
        arena.block_add(cont_if, clear_cont);
        arena.block_add(cont_if, mix_cont);
        arena.block_add(mix_else, cont_if);
        arena.block_add(outer_loop, mix_else);

        append_add_const(&mut arena, outer_loop, after_mixed, 1);
        let goto_inner = alloc_jump_op(&mut arena, Instruction::BRANCH_IF_TRUE);
        arena.block_add(outer_loop, goto_inner);

        append_add_const(&mut arena, outer_loop, after_inner, 1);
        arena.block_add(main_block, outer_loop);

        let locals_before = locals.len();
        let mut gotos = vec![GotoStatement::new(goto_inner, inner_label, true)];
        eliminate(&mut arena, &mut gotos, &mut locals);

        assert!(has_direct_child_do_while(&arena, outer_loop));
        // Exactly two new flags: one for outer break, one for outer continue.
        assert_eq!(locals.len(), locals_before + 2);

        // Case 1: Nested loop's own `LOOP_BREAK` stays local to `nested_loop`.
        let mut env_nested_brk = HashMap::from([
            (do_outer_break, ir_consts::FALSE),
            (do_outer_continue, ir_consts::FALSE),
            (nested_break, ir_consts::TRUE),
            (nested_continue, ir_consts::FALSE),
            (inner_loop_var, ir_consts::FALSE),
            (outer_iters, 0),
            (nested_iters, 0),
            (break_hits, 0),
            (continue_hits, 0),
            (after_mixed, 0),
            (after_inner, 0),
        ]);
        let mut budget = 128;
        assert_eq!(
            eval_block(&arena, main_block, &mut env_nested_brk, &mut budget),
            Flow::Normal
        );
        assert_eq!(env_nested_brk[&outer_iters], 3);
        assert_eq!(env_nested_brk[&nested_iters], 3);
        assert_eq!(env_nested_brk[&after_mixed], 3);
        assert_eq!(env_nested_brk[&after_inner], 3);

        // Case 2: Nested loop's own `LOOP_CONTINUE` stays local to `nested_loop`.
        let mut env_nested_cont = HashMap::from([
            (do_outer_break, ir_consts::FALSE),
            (do_outer_continue, ir_consts::FALSE),
            (nested_break, ir_consts::FALSE),
            (nested_continue, ir_consts::TRUE),
            (inner_loop_var, ir_consts::FALSE),
            (outer_iters, 0),
            (nested_iters, 0),
            (break_hits, 0),
            (continue_hits, 0),
            (after_mixed, 0),
            (after_inner, 0),
        ]);
        let mut budget = 128;
        assert_eq!(
            eval_block(&arena, main_block, &mut env_nested_cont, &mut budget),
            Flow::Normal
        );
        assert_eq!(env_nested_cont[&outer_iters], 3);
        assert_eq!(env_nested_cont[&nested_iters], 6);
        assert_eq!(env_nested_cont[&after_mixed], 3);
        assert_eq!(env_nested_cont[&after_inner], 3);

        // Case 3: Outer `LOOP_CONTINUE` inside `Else` skips rest of iteration 1,
        // resets flag, and lets iterations 2 and 3 complete normally.
        let mut env_cont = HashMap::from([
            (do_outer_break, ir_consts::FALSE),
            (do_outer_continue, ir_consts::TRUE),
            (nested_break, ir_consts::TRUE),
            (nested_continue, ir_consts::FALSE),
            (inner_loop_var, ir_consts::FALSE),
            (outer_iters, 0),
            (nested_iters, 0),
            (break_hits, 0),
            (continue_hits, 0),
            (after_mixed, 0),
            (after_inner, 0),
        ]);
        let mut budget = 128;
        assert_eq!(
            eval_block(&arena, main_block, &mut env_cont, &mut budget),
            Flow::Normal
        );
        assert_eq!(env_cont[&outer_iters], 3);
        assert_eq!(env_cont[&continue_hits], 1);
        assert_eq!(env_cont[&after_mixed], 2);
        assert_eq!(env_cont[&after_inner], 2);

        // Case 4: Outer `LOOP_BREAK` exits both synthetic inner and outer loops.
        let mut env_brk = HashMap::from([
            (do_outer_break, ir_consts::TRUE),
            (do_outer_continue, ir_consts::TRUE),
            (nested_break, ir_consts::TRUE),
            (nested_continue, ir_consts::FALSE),
            (inner_loop_var, ir_consts::FALSE),
            (outer_iters, 0),
            (nested_iters, 0),
            (break_hits, 0),
            (continue_hits, 0),
            (after_mixed, 0),
            (after_inner, 0),
        ]);
        let mut budget = 128;
        assert_eq!(
            eval_block(&arena, main_block, &mut env_brk, &mut budget),
            Flow::Normal
        );
        assert_eq!(env_brk[&outer_iters], 1);
        assert_eq!(env_brk[&break_hits], 1);
        assert_eq!(env_brk[&continue_hits], 0);
        assert_eq!(env_brk[&after_mixed], 0);
        assert_eq!(env_brk[&after_inner], 0);
    }

    #[test]
    fn synthesized_jump_flags_compile_in_spirv_and_glsl() {
        use crate::codegen::CodeGenParameters;
        use crate::enums::ShaderStage;
        use crate::structured_ir::shader_properties::ShaderProperties;
        use crate::structured_ir::structured_function::StructuredFunction;
        use crate::structured_ir::structured_program_info::StructuredProgramInfo;
        use crate::translation::attribute_usage::AttributeUsage;
        use crate::translation::host_capabilities::HostCapabilities;
        use crate::translation::shader_definitions::ShaderDefinitions;
        use crate::translation::target::TargetApi;

        let mut arena = AstArena::new();
        let main_block = arena.alloc_block(AstBlockType::Main, None);
        let mut func = StructuredFunction::new(
            main_block,
            "main".to_owned(),
            AggregateType::VOID,
            vec![],
            vec![],
        );

        let cond_brk = arena.alloc_local(AggregateType::BOOL);
        let cond_cont = arena.alloc_local(AggregateType::BOOL);
        let inner_loop_var = arena.alloc_local(AggregateType::BOOL);
        let counter = arena.alloc_local(AggregateType::S32);
        func.locals
            .extend([cond_brk, cond_cont, inner_loop_var, counter]);

        let init_brk_false = alloc_bool_const(&mut arena, false);
        let init_cont_false = alloc_bool_const(&mut arena, false);
        let init_zero = arena.alloc_operand(OperandType::Constant, 0);
        let asg_brk = arena.alloc_assignment(cond_brk, init_brk_false);
        let asg_cont = arena.alloc_assignment(cond_cont, init_cont_false);
        let asg_counter = arena.alloc_assignment(counter, init_zero);
        arena.block_add(main_block, asg_brk);
        arena.block_add(main_block, asg_cont);
        arena.block_add(main_block, asg_counter);

        let true_const = alloc_bool_const(&mut arena, true);
        let outer_loop = arena.alloc_block(AstBlockType::DoWhile, Some(true_const));
        append_add_const(&mut arena, outer_loop, counter, 1);

        let inner_false = alloc_bool_const(&mut arena, false);
        let inner_label = arena.alloc_assignment(inner_loop_var, inner_false);
        arena.block_add(outer_loop, inner_label);

        let brk_if = arena.alloc_block(AstBlockType::If, Some(cond_brk));
        let brk_op = alloc_jump_op(&mut arena, Instruction::LOOP_BREAK);
        arena.block_add(brk_if, brk_op);
        arena.block_add(outer_loop, brk_if);

        let cont_else = arena.alloc_block(AstBlockType::Else, None);
        let cont_if = arena.alloc_block(AstBlockType::If, Some(cond_cont));
        let cont_op = alloc_jump_op(&mut arena, Instruction::LOOP_CONTINUE);
        arena.block_add(cont_if, cont_op);
        arena.block_add(cont_else, cont_if);
        arena.block_add(outer_loop, cont_else);

        let goto_inner = alloc_jump_op(&mut arena, Instruction::BRANCH_IF_TRUE);
        arena.block_add(outer_loop, goto_inner);
        arena.block_add(main_block, outer_loop);

        let mut gotos = vec![GotoStatement::new(goto_inner, inner_label, true)];
        eliminate(&mut arena, &mut gotos, &mut func.locals);

        let mut info = StructuredProgramInfo::new();
        info.functions.push(func);
        let usage = AttributeUsage::new();
        let defs = ShaderDefinitions::compute(ShaderStage::Compute, 1, 1, 1);
        let host = HostCapabilities::default();
        let props = ShaderProperties::new();
        let params = CodeGenParameters {
            attribute_usage: &usage,
            definitions: &defs,
            properties: &props,
            host_capabilities: &host,
            target_api: TargetApi::Vulkan,
        };

        let spv = crate::codegen::spirv::generate(&mut info, &arena, &params);
        assert!(spv.len() >= 20, "SPIR-V output must contain header");
        assert_eq!(
            u32::from_le_bytes([spv[0], spv[1], spv[2], spv[3]]),
            0x0723_0203,
            "SPIR-V magic number mismatch"
        );

        let glsl = crate::codegen::glsl::generate(&info, &arena, &params);
        assert_ne!(glsl, "");
        assert_eq!(glsl.matches('{').count(), glsl.matches('}').count());
    }
}
