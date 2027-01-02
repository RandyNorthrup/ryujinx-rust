// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! AST optimizer -- expression propagation and empty block removal.

#![allow(clippy::missing_const_for_fn, clippy::missing_panics_doc)]

use std::collections::VecDeque;

use crate::ir::{Instruction, OperandType};

use super::ast_node::{AstArena, AstBlockType, AstNodeData, NodeId};
use super::goto_elimination::inverse_cond;
use super::instruction_info::InstructionInfo;
use super::structured_function::StructuredFunction;

/// Runs the AST optimizer on a structured function.
///
/// When `debug_mode` is true, expression propagation is skipped to ease
/// comparison with the disassembly.
pub fn optimize(
    arena: &mut AstArena,
    function: &mut StructuredFunction,
    debug_mode: bool,
    collapse_else_if: bool,
) {
    let main_block = function.main_block;

    if !debug_mode {
        propagate_expressions(arena, function, main_block);
    }

    remove_empty_blocks(arena, main_block, collapse_else_if);
}

/// Propagates single-def/single-use expressions inline.
fn propagate_expressions(
    arena: &mut AstArena,
    function: &mut StructuredFunction,
    main_block: NodeId,
) {
    // Iterative depth-first walk over the block tree, collecting
    // assignments eligible for propagation.
    let mut to_remove: Vec<(NodeId, NodeId)> = Vec::new(); // (block, assignment)
    let mut locals_to_remove: Vec<NodeId> = Vec::new();

    visit_blocks_for_propagation(arena, main_block, &mut to_remove, &mut locals_to_remove);

    // Apply removals.
    for (block, asg) in to_remove {
        arena.block_remove(block, asg);
    }
    for local in locals_to_remove {
        function.locals.remove(&local);
    }
}

fn visit_blocks_for_propagation(
    arena: &mut AstArena,
    block: NodeId,
    to_remove: &mut Vec<(NodeId, NodeId)>,
    locals_to_remove: &mut Vec<NodeId>,
) {
    let children = arena.block_children(block);

    for child in &children {
        // Recurse into child blocks first.
        if arena.is_block(*child) {
            visit_blocks_for_propagation(arena, *child, to_remove, locals_to_remove);
            continue;
        }

        // Check for propagatable assignments.
        if let AstNodeData::Assignment {
            destination,
            source,
        } = arena.get(*child).clone()
        {
            if !arena.is_operand(destination) {
                continue;
            }
            let op_data = arena.operand(destination);
            let prop_type = op_data.op_type;
            let def_count = op_data.defs.len();
            let use_count = op_data.uses.len();

            let is_worth = use_count == 1 || is_worth_propagating(arena, source);

            if def_count == 1 && is_worth && !reads_other_lanes(arena, source) {
                propagate_expression(arena, destination, source);
                // Re-check after propagation: only remove a single-def local once
                // every recorded use was actually substituted so out-dest operands
                // and multi-def locals are never stripped from `function.locals`.
                let op_data = arena.operand(destination);
                if prop_type == OperandType::LocalVariable && op_data.uses.is_empty() {
                    to_remove.push((block, *child));
                    locals_to_remove.push(destination);
                }
            }
        }
    }
}

/// Returns `true` for subgroup operations. Their result depends on the lanes that are active,
/// which can be others where it is used.
fn reads_other_lanes(arena: &AstArena, source: NodeId) -> bool {
    let AstNodeData::Operation { inst, .. } = arena.get(source) else {
        return false;
    };
    matches!(
        *inst,
        Instruction::BALLOT
            | Instruction::SHUFFLE
            | Instruction::SHUFFLE_DOWN
            | Instruction::SHUFFLE_UP
            | Instruction::SHUFFLE_XOR
            | Instruction::SHUFFLE_QUAD_BROADCAST
            | Instruction::SHUFFLE_QUAD_SWAP
            | Instruction::SUBGROUP_REDUCE
            | Instruction::VOTE_ALL
            | Instruction::VOTE_ALL_EQUAL
            | Instruction::VOTE_ANY
    )
}

fn is_worth_propagating(arena: &AstArena, source: NodeId) -> bool {
    match arena.get(source) {
        AstNodeData::Operation { inst, sources, .. } => {
            if !InstructionInfo::is_unary(*inst) {
                return false;
            }
            arena.is_operand(sources[0]) || *inst == Instruction::COPY
        }
        _ => false,
    }
}

fn propagate_expression(arena: &mut AstArena, prop_var: NodeId, source: NodeId) {
    let uses: Vec<NodeId> = arena.operand(prop_var).uses.iter().copied().collect();

    for use_node in uses {
        let mut replaced = false;
        match arena.get(use_node).clone() {
            AstNodeData::Block { condition, .. } => {
                if condition == Some(prop_var) {
                    arena.set_block_condition(use_node, Some(source));
                    replaced = true;
                }
            }
            AstNodeData::Operation {
                inst,
                sources,
                sources_count,
                ..
            } => {
                // Never propagate expressions or differently-typed locals into
                // CALL arguments: SPIR-V requires Function-storage S32 locals
                // for every OpFunctionCall parameter, and out-arguments must
                // stay addressable l-values in both SPIR-V and GLSL.
                if inst == Instruction::CALL {
                    continue;
                }
                let mut new_sources = sources;
                let limit = sources_count.min(new_sources.len());
                for s in &mut new_sources[..limit] {
                    if *s == prop_var {
                        *s = source;
                        replaced = true;
                    }
                }
                if replaced {
                    if let AstNodeData::Operation { sources: srcs, .. } = arena.get_mut(use_node) {
                        *srcs = new_sources;
                    }
                }
            }
            AstNodeData::TextureOperation {
                sources,
                sources_count,
                ..
            } => {
                let mut new_sources = sources;
                let limit = sources_count.min(new_sources.len());
                for s in &mut new_sources[..limit] {
                    if *s == prop_var {
                        *s = source;
                        replaced = true;
                    }
                }
                if replaced {
                    if let AstNodeData::TextureOperation { sources: srcs, .. } =
                        arena.get_mut(use_node)
                    {
                        *srcs = new_sources;
                    }
                }
            }
            AstNodeData::Assignment {
                source: asg_src, ..
            } if asg_src == prop_var => {
                arena.set_assignment_source(use_node, source);
                replaced = true;
            }
            _ => {}
        }

        // Update use tracking only when `prop_var` was actually substituted.
        if replaced {
            arena.remove_use(prop_var, use_node);
            arena.add_use(source, use_node);
        }
    }
}

/// Removes empty blocks, converting empty if+else pairs as needed.
fn remove_empty_blocks(arena: &mut AstArena, main_block: NodeId, collapse_else_if: bool) {
    let mut pending = VecDeque::new();
    pending.push_back(main_block);

    while let Some(block) = pending.pop_front() {
        let children = arena.block_children(block);

        for child in &children {
            if arena.is_block(*child) {
                pending.push_back(*child);
            }
        }

        let Some(parent) = arena.parent(block) else {
            continue;
        };

        let bt = arena.block_type(block);
        let next_block = arena.next_sibling(block);
        let has_else = next_block
            .is_some_and(|n| arena.is_block(n) && arena.block_type(n) == AstBlockType::Else);
        let is_if = bt == AstBlockType::If;
        let count = arena.block_child_count(block);

        if count == 0 {
            if is_if {
                if has_else {
                    let next = next_block.unwrap();
                    let cond = arena.block_condition(block);
                    if let Some(c) = cond {
                        let inv = inverse_cond(arena, c);
                        arena.turn_into_if(next, inv);
                    }
                }
                arena.block_remove(parent, block);
            } else if bt == AstBlockType::Else {
                arena.block_remove(parent, block);
            }
        } else if collapse_else_if
            && is_if
            && arena.block_type(parent) == AstBlockType::Else
            && arena.block_child_count(parent) == (if has_else { 2 } else { 1 })
        {
            let parent_of_parent = arena.parent(parent).expect("parent of parent");

            arena.block_remove(parent, block);
            arena.block_add_after(parent_of_parent, parent, block);

            if has_else {
                let next = next_block.unwrap();
                arena.block_remove(parent, next);
                arena.block_add_after(parent_of_parent, block, next);
            }

            arena.block_remove(parent_of_parent, parent);

            // Convert to else-if.
            if let Some(cond) = arena.block_condition(block) {
                arena.turn_into_else_if(block, cond);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::StorageKind;
    use crate::translation::aggregate_type::AggregateType;

    fn build_if_else_if_ast() -> (AstArena, StructuredFunction) {
        let mut arena = AstArena::new();
        let main_block = arena.alloc_block(AstBlockType::Main, None);
        let c1 = arena.alloc_local(AggregateType::BOOL);
        let c2 = arena.alloc_local(AggregateType::BOOL);
        let nop1 =
            arena.alloc_operation(Instruction::RETURN, StorageKind::None, false, 0, vec![], 0);
        let nop2 =
            arena.alloc_operation(Instruction::RETURN, StorageKind::None, false, 0, vec![], 0);

        let if1 = arena.alloc_block(AstBlockType::If, Some(c1));
        arena.block_add(if1, nop1);
        let else1 = arena.alloc_block(AstBlockType::Else, None);
        let if2 = arena.alloc_block(AstBlockType::If, Some(c2));
        arena.block_add(if2, nop2);
        arena.block_add(else1, if2);

        arena.block_add(main_block, if1);
        arena.block_add(main_block, else1);

        let func = StructuredFunction::new(
            main_block,
            "main".to_string(),
            AggregateType::VOID,
            vec![],
            vec![],
        );
        (arena, func)
    }

    #[test]
    fn subgroup_operations_stay_where_all_lanes_run_them() {
        for (inst, is_moved) in [
            (Instruction::BITWISE_NOT, true),
            (Instruction::BALLOT, false),
            (Instruction::SHUFFLE, false),
            (Instruction::SUBGROUP_REDUCE, false),
            (Instruction::VOTE_ANY, false),
        ] {
            let mut arena = AstArena::new();
            let main_block = arena.alloc_block(AstBlockType::Main, None);
            let value = arena.alloc_operand(OperandType::Constant, 1);
            let result = arena.alloc_local(AggregateType::U32);
            let op = arena.alloc_operation(inst, StorageKind::None, false, 0, vec![value; 2], 2);
            let assignment = arena.alloc_assignment(result, op);
            arena.block_add(main_block, assignment);

            // Only some of the lanes use the result.
            let condition = arena.alloc_local(AggregateType::BOOL);
            let if_block = arena.alloc_block(AstBlockType::If, Some(condition));
            let user = arena.alloc_operation(
                Instruction::RETURN,
                StorageKind::None,
                false,
                0,
                vec![result],
                1,
            );
            arena.block_add(if_block, user);
            arena.block_add(main_block, if_block);

            let mut func = StructuredFunction::new(
                main_block,
                "main".to_string(),
                AggregateType::VOID,
                vec![],
                vec![],
            );
            func.locals.insert(result);
            optimize(&mut arena, &mut func, false, false);
            let AstNodeData::Operation { sources, .. } = arena.get(user) else {
                panic!("{:?}", arena.get(user));
            };
            assert_eq!(sources[0], if is_moved { op } else { result }, "{inst:?}");
            assert_eq!(func.locals.contains(&result), !is_moved);
        }
    }

    #[test]
    fn spirv_mode_preserves_nested_else_if_without_collapsing() {
        let (mut arena, mut func) = build_if_else_if_ast();
        optimize(&mut arena, &mut func, true, false);
        let children = arena.block_children(func.main_block);
        assert_eq!(children.len(), 2);
        assert_eq!(arena.block_type(children[0]), AstBlockType::If);
        assert_eq!(arena.block_type(children[1]), AstBlockType::Else);
        let inner = arena.block_children(children[1]);
        assert_eq!(inner.len(), 1);
        assert_eq!(arena.block_type(inner[0]), AstBlockType::If);
    }

    #[test]
    fn glsl_mode_collapses_else_if() {
        let (mut arena, mut func) = build_if_else_if_ast();
        optimize(&mut arena, &mut func, true, true);
        let children = arena.block_children(func.main_block);
        assert_eq!(children.len(), 2);
        assert_eq!(arena.block_type(children[0]), AstBlockType::If);
        assert_eq!(arena.block_type(children[1]), AstBlockType::ElseIf);
    }
}
