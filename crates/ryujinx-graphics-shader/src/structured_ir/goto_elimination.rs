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

use crate::ir::Instruction;

use super::ast_node::{AstArena, AstBlockType, AstNodeData, NodeId};
use super::goto_statement::GotoStatement;

/// Eliminates all goto statements by restructuring the AST.
pub fn eliminate(arena: &mut AstArena, gotos: &mut [GotoStatement]) {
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
                    lift(arena, &mut gotos[index]);
                }
                move_inward(arena, &gotos[index]);
            }
        }

        let goto_node = gotos[index].goto_node;
        let label_node = gotos[index].goto_temp_asg;
        g_block = parent_block(arena, goto_node);

        if gotos[index].is_loop {
            enclose_do_while(arena, &gotos[index].clone(), g_block, label_node);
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

fn lift(arena: &mut AstArena, stmt: &mut GotoStatement) {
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
    let new_block = enclose_do_while(arena, &stmt_clone, block, loop_first);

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

fn enclose_do_while(
    arena: &mut AstArena,
    stmt: &GotoStatement,
    block: NodeId,
    first: NodeId,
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
        propagate_swallowed_loop_jumps(arena, block, new_block);
    }
    Some(new_block)
}

/// When a newly created `DoWhile` block (`new_loop`) encloses statements that
/// already contain a free `if (cond) break;` or `if (cond) continue;` (emitted
/// earlier for an outer `DoWhile` loop), the unlabeled `break`/`continue` is
/// captured by `new_loop` and would no longer exit/continue the outer loop
/// (turning `do { ... } while (true)` loops into infinite GPU hangs).
///
/// Rewrites any captured free `LOOP_CONTINUE` inside `new_loop` into
/// `LOOP_BREAK` (so it exits `new_loop` immediately) and emits a matching
/// `if (cond) break;` / `if (cond) continue;` right after `new_loop` in
/// `parent_block` so control propagates all the way out to the target outer
/// loop (inductively across arbitrarily many nested `enclose_do_while` passes).
fn propagate_swallowed_loop_jumps(arena: &mut AstArena, parent_block: NodeId, new_loop: NodeId) {
    let mut jumps: Vec<(NodeId, Instruction)> = Vec::new();
    collect_free_loop_jumps(arena, new_loop, &mut jumps);
    for &(cond, inst) in jumps.iter().rev() {
        let guard = arena.alloc_block(AstBlockType::If, Some(cond));
        let op = arena.alloc_operation(inst, crate::ir::StorageKind::None, false, 0, vec![], 0);
        arena.block_add(guard, op);
        arena.block_add_after(parent_block, new_loop, guard);
    }
}

fn collect_free_loop_jumps(
    arena: &mut AstArena,
    block: NodeId,
    out: &mut Vec<(NodeId, Instruction)>,
) {
    let children = arena.block_children(block);
    for child in children {
        if !arena.is_block(child) {
            continue;
        }
        let bt = arena.block_type(child);
        if bt == AstBlockType::DoWhile {
            // Jumps inside an already-nested loop target that inner loop.
            continue;
        }
        if bt == AstBlockType::If {
            let sub = arena.block_children(child);
            if sub.len() == 1 {
                if let AstNodeData::Operation { inst, .. } = arena.get(sub[0]).clone() {
                    if inst == Instruction::LOOP_BREAK || inst == Instruction::LOOP_CONTINUE {
                        if let Some(cond) = arena.block_condition(child) {
                            if inst == Instruction::LOOP_CONTINUE {
                                if let AstNodeData::Operation { inst: op_inst, .. } =
                                    arena.get_mut(sub[0])
                                {
                                    *op_inst = Instruction::LOOP_BREAK;
                                }
                            }
                            if !out.iter().any(|&(c, i)| c == cond && i == inst) {
                                out.push((cond, inst));
                            }
                            continue;
                        }
                    }
                }
            }
        }
        collect_free_loop_jumps(arena, child, out);
    }
}

fn enclose_single_inst(arena: &mut AstArena, stmt: &GotoStatement, inst: Instruction) {
    let block = parent_block(arena, stmt.goto_node);
    let cond = stmt.condition(arena);

    let new_block = arena.alloc_block(AstBlockType::If, Some(cond));
    arena.block_add_after(block, stmt.goto_node, new_block);

    let op = arena.alloc_operation(inst, crate::ir::StorageKind::None, false, 0, vec![], 0);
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
    use super::*;
    use crate::ir::StorageKind;
    use crate::translation::aggregate_type::AggregateType;

    #[test]
    fn move_inward_updates_if_block_condition_with_logical_or() {
        let mut arena = AstArena::new();
        let main_block = arena.alloc_block(AstBlockType::Main, None);
        let orig_cond = arena.alloc_local(AggregateType::BOOL);
        let goto_var = arena.alloc_local(AggregateType::BOOL);
        let false_const = arena.alloc_operand(crate::ir::OperandType::Constant, 0);

        // Place goto_node in main_block before if_block, and label inside if_block.
        let goto_node = arena.alloc_operation(
            Instruction::BRANCH_IF_TRUE,
            StorageKind::None,
            false,
            0,
            vec![],
            0,
        );
        arena.block_add(main_block, goto_node);

        let if_block = arena.alloc_block(AstBlockType::If, Some(orig_cond));
        let label_asg = arena.alloc_assignment(goto_var, false_const);
        arena.block_add(if_block, label_asg);
        arena.block_add(main_block, if_block);

        let mut gotos = vec![GotoStatement::new(goto_node, label_asg, false)];
        eliminate(&mut arena, &mut gotos);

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
        let main_block = arena.alloc_block(AstBlockType::Main, None);
        let true_const = arena.alloc_operand(crate::ir::OperandType::Constant, -1);
        let false_const = arena.alloc_operand(crate::ir::OperandType::Constant, 0);
        let outer_exit_var = arena.alloc_local(AggregateType::BOOL);
        let inner_loop_var = arena.alloc_local(AggregateType::BOOL);

        // Outer `do { ... } while (true)` containing:
        //   inner_label: inner_loop_var = false;
        //   goto_outer_exit (exits outer loop to `outer_label` after outer loop)
        //   goto_inner_back (backward loop goto to `inner_label`)
        let outer_loop = arena.alloc_block(AstBlockType::DoWhile, Some(true_const));
        let inner_label = arena.alloc_assignment(inner_loop_var, false_const);
        let goto_outer = arena.alloc_operation(
            Instruction::BRANCH_IF_TRUE,
            StorageKind::None,
            false,
            0,
            vec![],
            0,
        );
        let goto_inner = arena.alloc_operation(
            Instruction::BRANCH_IF_TRUE,
            StorageKind::None,
            false,
            0,
            vec![],
            0,
        );
        arena.block_add(outer_loop, inner_label);
        arena.block_add(outer_loop, goto_outer);
        arena.block_add(outer_loop, goto_inner);
        arena.block_add(main_block, outer_loop);

        let outer_label = arena.alloc_assignment(outer_exit_var, false_const);
        arena.block_add(main_block, outer_label);

        // `goto_outer` has a higher index than `goto_inner`, so reverse elimination
        // processes `goto_outer` first (inserting `if (outer_exit_var) break;` inside
        // `outer_loop`), then `goto_inner` wraps it in a new inner `DoWhile` loop!
        let mut gotos = vec![
            GotoStatement::new(goto_inner, inner_label, true),
            GotoStatement::new(goto_outer, outer_label, false),
        ];
        eliminate(&mut arena, &mut gotos);

        // `outer_loop` MUST still contain a direct `If(outer_exit_var) { LOOP_BREAK }`
        // sibling after the newly created inner `DoWhile` so `outer_loop` can exit!
        let outer_children = arena.block_children(outer_loop);
        let has_outer_break = outer_children.iter().any(|&c| {
            arena.is_block(c)
                && arena.block_type(c) == AstBlockType::If
                && arena.block_condition(c) == Some(outer_exit_var)
                && arena.block_children(c).iter().any(|&op| {
                    matches!(
                        arena.get(op),
                        AstNodeData::Operation {
                            inst: Instruction::LOOP_BREAK,
                            ..
                        }
                    )
                })
        });
        assert!(
            has_outer_break,
            "outer DoWhile(true) must retain an exit break after inner DoWhile wraps its break"
        );
    }
}
