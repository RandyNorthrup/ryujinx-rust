// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! AST block visitor -- depth-first traversal of the structured AST.
//!
//! Walks the AST tree, descending into child blocks and ascending when
//! they end.  Fires callbacks on block entry/exit and yields each
//! non-block node to the caller.

use super::ast_node::{AstArena, AstBlockType, NodeId};

/// Visits every non-block node in depth-first order under `main_block`.
///
/// # Callbacks
///
/// * `on_block_entered(block)` -- called when entering a child block.
/// * `on_block_left(block)` -- called when leaving a child block.
/// * `on_node(node, current_block)` -- called for each non-block node
///   (operations, assignments, comments).  `current_block` is the
///   innermost enclosing block.
pub fn visit(
    arena: &AstArena,
    main_block: NodeId,
    on_block_entered: &mut dyn FnMut(NodeId),
    on_block_left: &mut dyn FnMut(NodeId),
    on_node: &mut dyn FnMut(NodeId, NodeId),
) {
    let mut block = main_block;
    let mut node = arena.block_first_child(block);

    while let Some(current) = node {
        // Descend into child blocks.
        let mut n = current;
        while arena.is_block(n) {
            block = n;
            node = arena.block_first_child(n);
            on_block_entered(block);

            match node {
                Some(child) => n = child,
                None => break,
            }
        }

        // node may be None if the block was empty.
        if let Some(current_node) = node {
            let next = arena.next_sibling(current_node);
            on_node(current_node, block);
            node = next;
        }

        // Ascend to parent blocks when we reach the end.
        while node.is_none() && arena.block_type(block) != AstBlockType::Main {
            on_block_left(block);
            node = arena.next_sibling(block);
            block = arena.parent(block).unwrap_or(main_block);
        }
    }
}
