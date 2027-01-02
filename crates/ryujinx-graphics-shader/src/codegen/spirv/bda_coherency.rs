// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Finds the global memory accesses that other invocations must be able to observe.
//!
//! `Coherent` accesses bypass the L1 cache of pre-Volta NVIDIA GPUs, so it is important
//! that loads do not use it when they do not need to:
//!
//! - Atomics, and sub-word stores which are made of them, always are `Coherent`.
//! - A device scope memory barrier orders all global memory accesses around it. Barriers
//!   with workgroup scope, and atomics on images or shared memory, do not affect global
//!   memory.
//! - Stores are `Coherent` if the shader has any of the above, as another invocation may be
//!   waiting for them.
//! - A loop can wait for another invocation. Without a memory barrier, only the loads that
//!   decide whether such a loop ends need to be `Coherent`. All loops that depend on loaded
//!   values are assumed to be waiting if the shader has atomics on buffers.

use std::collections::{HashMap, HashSet};

use crate::ir::{Instruction, StorageKind};
use crate::structured_ir::ast_node::{AstArena, AstBlockType, AstNodeData, NodeId};
use crate::structured_ir::structured_program_info::StructuredProgramInfo;

use super::bda::BdaGlobalKind;

/// Name of the helper that loads data which is constant for the whole draw or dispatch.
const CONST_LOAD_NAME: &str = "BdaGlobalConstLoad32";

/// The global memory accesses of a shader that need `Coherent`.
#[derive(Debug, Default)]
pub struct BdaCoherency {
    stores: bool,
    loads: bool,
    /// Calls of load helpers that decide whether a loop ends.
    polled_loads: HashSet<NodeId>,
}

impl BdaCoherency {
    /// Analyzes all functions of a shader.
    pub fn new(info: &StructuredProgramInfo, arena: &AstArena) -> Self {
        let kinds = info.functions.iter();
        let mut kinds = kinds.filter_map(|func| BdaGlobalKind::from_name(&func.name));
        let mut has_atomics = kinds.any(|kind| kind.is_atomic() || kind.is_subword_store());
        let mut has_memory_barrier = false;
        for func in &info.functions {
            visit_nodes(arena, func.main_block, &mut |node| {
                if let AstNodeData::Operation {
                    inst, storage_kind, ..
                } = arena.get(node)
                {
                    has_memory_barrier |= inst.opcode() == Instruction::MEMORY_BARRIER.opcode();
                    has_atomics |= inst.is_atomic() && *storage_kind == StorageKind::StorageBuffer;
                }
            });
        }

        let polled_loads = if has_atomics && !has_memory_barrier {
            find_polled_loads(info, arena)
        } else {
            HashSet::new()
        };
        Self {
            stores: has_atomics || has_memory_barrier,
            loads: has_memory_barrier,
            polled_loads,
        }
    }

    /// Whether the access of `kind` by the call `node` of helper `name` needs `Coherent`.
    pub fn is_coherent(&self, kind: BdaGlobalKind, name: &str, node: NodeId) -> bool {
        if kind.is_atomic() || kind.is_subword_store() {
            true
        } else if kind.returns_value() {
            name != CONST_LOAD_NAME && (self.loads || self.polled_loads.contains(&node))
        } else {
            self.stores
        }
    }
}

/// Calls `visit` for each node in the tree of `root`, except for destinations.
fn visit_nodes(arena: &AstArena, root: NodeId, visit: &mut impl FnMut(NodeId)) {
    let mut stack = vec![root];
    while let Some(node) = stack.pop() {
        if node == NodeId::INVALID {
            continue;
        }
        visit(node);
        match arena.get(node) {
            AstNodeData::Block { condition, .. } => {
                stack.extend(*condition);
                stack.extend(arena.iter_block_children(node));
            }
            AstNodeData::Assignment { source, .. } => stack.push(*source),
            AstNodeData::Operation { sources, .. }
            | AstNodeData::TextureOperation { sources, .. } => stack.extend_from_slice(sources),
            AstNodeData::Comment(_) | AstNodeData::Operand(_) => {}
        }
    }
}

/// Returns the function called by `node`, if it is a call.
fn called_function(arena: &AstArena, node: NodeId) -> Option<usize> {
    match arena.get(node) {
        AstNodeData::Operation { inst, sources, .. }
            if inst.opcode() == Instruction::CALL.opcode() =>
        {
            usize::try_from(arena.operand(*sources.first()?).value).ok()
        }
        _ => None,
    }
}

/// Returns whether `node` is a statement that can end or repeat a loop around it.
fn is_loop_exit(arena: &AstArena, node: NodeId) -> bool {
    matches!(
        arena.get(node),
        AstNodeData::Operation { inst, .. }
            if [
                Instruction::LOOP_BREAK,
                Instruction::LOOP_CONTINUE,
                Instruction::RETURN,
                Instruction::DISCARD,
            ]
            .iter()
            .any(|exit| exit.opcode() == inst.opcode())
    )
}

/// Maps each local variable of a function to the statements that write it, which includes
/// calls that take it as an output argument.
fn find_definitions(
    info: &StructuredProgramInfo,
    arena: &AstArena,
    main_block: NodeId,
) -> HashMap<NodeId, Vec<NodeId>> {
    let mut definitions: HashMap<NodeId, Vec<NodeId>> = HashMap::new();
    let mut define = |destination, statement| {
        definitions.entry(destination).or_default().push(statement);
    };
    visit_nodes(arena, main_block, &mut |block| {
        if !arena.is_block(block) {
            return;
        }
        for statement in arena.iter_block_children(block) {
            if arena.is_block(statement) {
                continue;
            }
            if let AstNodeData::Assignment { destination, .. } = arena.get(statement) {
                define(*destination, statement);
            }
            visit_nodes(arena, statement, &mut |node| {
                let Some(func) =
                    called_function(arena, node).and_then(|index| info.functions.get(index))
                else {
                    return;
                };
                let out_arguments = arena.operation_sources(node).iter();
                for &argument in out_arguments.skip(1 + func.in_arguments.len()) {
                    define(argument, statement);
                }
            });
        }
    });
    definitions
}

/// Returns the calls of global memory load helpers that decide whether a loop ends.
fn find_polled_loads(info: &StructuredProgramInfo, arena: &AstArena) -> HashSet<NodeId> {
    let mut polled_loads = HashSet::new();
    let mut called_functions = HashSet::new();
    let is_bda_helper = |index: usize| {
        let func = info.functions.get(index);
        func.is_some_and(|func| BdaGlobalKind::from_name(&func.name).is_some())
    };
    for func in &info.functions {
        let mut loops = Vec::new();
        visit_nodes(arena, func.main_block, &mut |node| {
            if arena.is_block(node)
                && matches!(
                    arena.block_type(node),
                    AstBlockType::DoWhile | AstBlockType::While
                )
            {
                loops.push(node);
            }
        });
        if loops.is_empty() {
            continue;
        }

        let definitions = find_definitions(info, arena, func.main_block);
        for loop_block in loops {
            let mut pending: Vec<NodeId> = arena.block_condition(loop_block).into_iter().collect();
            visit_nodes(arena, loop_block, &mut |node| {
                if is_loop_exit(arena, node) {
                    push_conditions(arena, loop_block, node, &mut pending);
                }
            });
            let mut visited = HashSet::new();
            while let Some(root) = pending.pop() {
                visit_nodes(arena, root, &mut |node| {
                    if !visited.insert(node) {
                        return;
                    }
                    if let Some(index) = called_function(arena, node) {
                        if is_bda_helper(index) {
                            polled_loads.insert(node);
                        } else {
                            called_functions.insert(index);
                        }
                    }
                    let statements = definitions.get(&node).into_iter().flatten();
                    for &statement in statements {
                        // Values from before the loop can not change while waiting.
                        if !visited.contains(&statement)
                            && push_conditions(arena, loop_block, statement, &mut pending)
                        {
                            pending.push(statement);
                        }
                    }
                });
            }
        }
    }

    // Other functions called by the loop may be doing the load.
    let mut pending: Vec<usize> = called_functions.iter().copied().collect();
    while let Some(func) = pending.pop().and_then(|index| info.functions.get(index)) {
        visit_nodes(arena, func.main_block, &mut |node| {
            let Some(index) = called_function(arena, node) else {
                return;
            };
            if is_bda_helper(index) {
                polled_loads.insert(node);
            } else if called_functions.insert(index) {
                pending.push(index);
            }
        });
    }
    polled_loads
}

/// Adds the conditions that decide whether `statement` is executed by an iteration of
/// `loop_block`. Returns `false`, without adding anything, if it is not in that loop.
fn push_conditions(
    arena: &AstArena,
    loop_block: NodeId,
    statement: NodeId,
    conditions: &mut Vec<NodeId>,
) -> bool {
    let first_added = conditions.len();
    let mut node = statement;
    while node != loop_block {
        // The conditions of an `if` chain are checked in order.
        let mut branch = Some(node).filter(|&node| arena.is_block(node));
        while let Some(block) = branch {
            conditions.extend(arena.block_condition(block));
            branch = match arena.block_type(block) {
                AstBlockType::Else | AstBlockType::ElseIf => arena.previous_sibling(block),
                _ => None,
            };
        }
        let Some(parent) = arena.parent(node) else {
            conditions.truncate(first_added);
            return false;
        };
        node = parent;
    }
    true
}
