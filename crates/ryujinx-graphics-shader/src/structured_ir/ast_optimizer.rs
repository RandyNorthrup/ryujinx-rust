//! AST optimizer -- expression propagation and empty block removal.

#![allow(clippy::missing_const_for_fn, clippy::missing_panics_doc)]

use crate::ir::{Instruction, OperandType};

use super::ast_node::{AstArena, AstBlockType, AstNodeData, NodeId};
use super::goto_elimination::inverse_cond;
use super::instruction_info::InstructionInfo;
use super::structured_function::StructuredFunction;

/// Runs the AST optimizer on a structured function.
///
/// When `debug_mode` is true, expression propagation is skipped to ease
/// comparison with the disassembly.
pub fn optimize(arena: &mut AstArena, function: &mut StructuredFunction, debug_mode: bool) {
    let main_block = function.main_block;

    if !debug_mode {
        propagate_expressions(arena, function, main_block);
    }

    remove_empty_blocks(arena, main_block);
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

            if def_count == 1 && is_worth {
                propagate_expression(arena, destination, source);
            }

            // Re-check after propagation.
            let op_data = arena.operand(destination);
            if prop_type == OperandType::LocalVariable && op_data.uses.is_empty() {
                to_remove.push((block, *child));
                locals_to_remove.push(destination);
            }
        }
    }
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
        match arena.get(use_node).clone() {
            AstNodeData::Block { condition, .. } => {
                if condition == Some(prop_var) {
                    arena.set_block_condition(use_node, Some(source));
                }
            }
            AstNodeData::Operation { sources, .. }
            | AstNodeData::TextureOperation { sources, .. } => {
                let mut new_sources = sources.clone();
                for s in &mut new_sources {
                    if *s == prop_var {
                        *s = source;
                    }
                }
                match arena.get_mut(use_node) {
                    AstNodeData::Operation { sources: srcs, .. }
                    | AstNodeData::TextureOperation { sources: srcs, .. } => {
                        *srcs = new_sources;
                    }
                    _ => {}
                }
            }
            AstNodeData::Assignment {
                source: asg_src, ..
            } => {
                if asg_src == prop_var {
                    arena.set_assignment_source(use_node, source);
                }
            }
            _ => {}
        }

        // Update use tracking.
        arena.remove_use(prop_var, use_node);
        arena.add_use(source, use_node);
    }
}

/// Removes empty blocks, converting empty if+else pairs as needed.
fn remove_empty_blocks(arena: &mut AstArena, main_block: NodeId) {
    let mut pending = vec![main_block];

    while let Some(block) = pending.pop() {
        let children = arena.block_children(block);

        for child in &children {
            if arena.is_block(*child) {
                pending.push(*child);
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
        } else if is_if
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
