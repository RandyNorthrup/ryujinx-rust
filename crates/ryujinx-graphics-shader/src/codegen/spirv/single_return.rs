// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Structured single-return lowering for Geometry Shader entry points (`main`).
//!
//! Intel Windows `igc64.dll` (Iris Xe) deterministically corrupts the heap
//! during `vkCreateGraphicsPipelines` when a Geometry Shader `OpEntryPoint`
//! contains multiple `OpReturn` instructions where an earlier `OpReturn` emits
//! vertices (`OpStore` + `OpEmitVertex`) and a later reachable `OpReturn` emits
//! none (including early returns inside `OpSelectionMerge` or `OpLoopMerge`).
//!
//! This pass transforms a Geometry Shader `main` AST so that every reachable
//! `Instruction::RETURN` inside structured control flow is eliminated, leaving
//! `generate_function` to emit a single unified `OpReturn` at the end of `main`:
//! - Zero overhead when `main` already has no `RETURN` inside nested blocks.
//! - Tail returns with no following statements simply drop `RETURN` (zero extra
//!   variables or branches for patterns like `if (c) { emit; return; } return;`).
//! - Returns with following statements or inside nested loops lazily allocate a
//!   `Function`-scope `bool` `early_returned` flag (initialized to `false` at
//!   the top of `main`), emit `early_returned = true` (+ `LOOP_BREAK` inside
//!   loops), unwind enclosing loops with `if (early_returned) { break; }`, and
//!   guard remaining statements at loop depth 0 with `if (!early_returned)`.
//! - Because the pass runs on the structured AST before `declare_locals`,
//!   `compute_ssa_locals`, value-reuse scopes, and SPIR-V structured CFG
//!   emission (`OpSelectionMerge` / `OpLoopMerge`) automatically obey strict
//!   SPIR-V 1.3 Section 2.16.1 rules.

use std::collections::HashSet;

use crate::ir::{Instruction, OperandType, StorageKind};
use crate::structured_ir::ast_node::{AstArena, AstBlockType, AstNodeData, NodeId};
use crate::structured_ir::structured_function::StructuredFunction;
use crate::translation::aggregate_type::AggregateType;

/// Outcome of scanning a block for nested `Instruction::RETURN` operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScanResult {
    /// Block reached its end without a direct terminator or nested `RETURN`.
    Clean,
    /// Block hit a direct terminator (`RETURN`, `DISCARD`, `LOOP_BREAK`, or
    /// `LOOP_CONTINUE`) before encountering any nested `RETURN`.
    Terminated,
    /// Block contains a reachable `RETURN` inside a structured control-flow
    /// construct (`If`, `Else`, `ElseIf`, `DoWhile`, or `While`).
    NeedsLowering,
}

/// Returns `true` if `main_block` contains any reachable `Instruction::RETURN`
/// inside a nested control-flow block (`If`, `Else`, `ElseIf`, `DoWhile`, or
/// `While`), which would otherwise emit multiple `OpReturn` instructions in
/// SPIR-V `main`.
#[must_use]
pub fn needs_single_return_lowering(arena: &AstArena, main_block: NodeId) -> bool {
    scan_block(arena, main_block, false) == ScanResult::NeedsLowering
}

fn scan_block(arena: &AstArena, block: NodeId, inside_control_flow: bool) -> ScanResult {
    for child in arena.iter_block_children(block) {
        match arena.get(child) {
            AstNodeData::Operation { inst, .. } => {
                let op = inst.opcode();
                if op == Instruction::RETURN.opcode() {
                    return if inside_control_flow {
                        ScanResult::NeedsLowering
                    } else {
                        ScanResult::Terminated
                    };
                }
                if op == Instruction::DISCARD.opcode()
                    || op == Instruction::LOOP_BREAK.opcode()
                    || op == Instruction::LOOP_CONTINUE.opcode()
                {
                    return ScanResult::Terminated;
                }
            }
            AstNodeData::Block { block_type, .. } => match block_type {
                AstBlockType::Main => match scan_block(arena, child, inside_control_flow) {
                    ScanResult::Clean => {}
                    other => return other,
                },
                AstBlockType::If
                | AstBlockType::Else
                | AstBlockType::ElseIf
                | AstBlockType::DoWhile
                | AstBlockType::While => {
                    if scan_block(arena, child, true) == ScanResult::NeedsLowering {
                        return ScanResult::NeedsLowering;
                    }
                }
            },
            _ => {}
        }
    }
    ScanResult::Clean
}

/// Rewrites a Geometry Shader `main` function's AST in-place so that it
/// contains zero `Instruction::RETURN` nodes at any nesting depth, ensuring
/// SPIR-V codegen emits exactly one unified `OpReturn` at the end of `main`.
pub fn lower_geometry_main_single_return(arena: &mut AstArena, function: &mut StructuredFunction) {
    let main_block = function.main_block;
    let mut lowerer = SingleReturnLowerer {
        arena,
        main_locals: &mut function.locals,
        early_returned: None,
    };

    let _ = lowerer.lower_block_at_top(main_block, false);

    if let Some(flag) = lowerer.early_returned {
        let c_false = lowerer.alloc_bool_const(false);
        let init = lowerer.arena.alloc_assignment(flag, c_false);
        lowerer.arena.block_add_first(main_block, init);
    }

    debug_assert!(
        !block_contains_return(arena, main_block),
        "lower_geometry_main_single_return must eliminate all RETURN ops from GS main"
    );
}

/// A grouped statement item detached from its parent block.
///
/// Any `If / ElseIf* / Else?` chain is desugared right-to-left into nested
/// `If / Else` pairs so downstream SPIR-V codegen only ever sees binary
/// selections.
#[derive(Debug, Clone, Copy)]
enum LoweredItem {
    Single(NodeId),
    IfElse {
        if_block: NodeId,
        else_block: Option<NodeId>,
    },
}

/// Return-control-flow summary of lowering a block outside all loops
/// (`loop_depth == 0`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BlockEffect {
    /// No path through this block executed a `RETURN`.
    NoReturn,
    /// Some paths executed a `RETURN` (and set `early_returned = true` when
    /// subsequent work exists), while other paths fell through normally.
    MayReturn,
    /// Every path through this block executed a `RETURN`.
    AlwaysReturns,
}

struct SingleReturnLowerer<'a> {
    arena: &'a mut AstArena,
    main_locals: &'a mut HashSet<NodeId>,
    early_returned: Option<NodeId>,
}

impl SingleReturnLowerer<'_> {
    fn ensure_early_returned(&mut self) -> NodeId {
        if let Some(id) = self.early_returned {
            return id;
        }
        let id = self.arena.alloc_local(AggregateType::BOOL);
        self.main_locals.insert(id);
        self.early_returned = Some(id);
        id
    }

    fn alloc_bool_const(&mut self, value: bool) -> NodeId {
        let c = self
            .arena
            .alloc_operand(OperandType::Constant, i32::from(value));
        self.arena.operand_mut(c).var_type = AggregateType::BOOL;
        c
    }

    fn emit_set_early_returned(&mut self, block: NodeId) {
        let flag = self.ensure_early_returned();
        let c_true = self.alloc_bool_const(true);
        let asg = self.arena.alloc_assignment(flag, c_true);
        self.arena.block_add(block, asg);
    }

    fn emit_loop_break(&mut self, block: NodeId) {
        let brk = self.arena.alloc_operation(
            Instruction::LOOP_BREAK,
            StorageKind::None,
            false,
            0,
            Vec::new(),
            0,
        );
        self.arena.block_add(block, brk);
    }

    /// Lowers `block` when NOT enclosed by any loop (`loop_depth == 0`).
    ///
    /// `has_following_code` is `true` iff any enclosing block has reachable
    /// work (including another `RETURN` that itself has outer following code)
    /// after `block` completes.
    fn lower_block_at_top(&mut self, block: NodeId, has_following_code: bool) -> BlockEffect {
        let items = detach_and_group_children(self.arena, block);

        for (idx, &item) in items.iter().enumerate() {
            let rest = &items[idx + 1..];

            match item {
                LoweredItem::Single(node) => match self.arena.get(node) {
                    AstNodeData::Operation { inst, .. } => {
                        let op = inst.opcode();
                        if op == Instruction::RETURN.opcode() {
                            if has_following_code {
                                self.emit_set_early_returned(block);
                            }
                            // Drop `RETURN` and any unreachable trailing statements.
                            return BlockEffect::AlwaysReturns;
                        }
                        if op == Instruction::DISCARD.opcode()
                            || op == Instruction::LOOP_BREAK.opcode()
                            || op == Instruction::LOOP_CONTINUE.opcode()
                        {
                            self.arena.block_add(block, node);
                            // Drop unreachable trailing statements after terminator.
                            return BlockEffect::NoReturn;
                        }
                        self.arena.block_add(block, node);
                    }
                    AstNodeData::Block { block_type, .. } => match block_type {
                        AstBlockType::DoWhile | AstBlockType::While => {
                            let after_here = has_following_code
                                || tail_has_work(self.arena, rest, has_following_code);
                            let loop_returned = self.lower_block_in_loop(node, 1, after_here);
                            self.arena.block_add(block, node);
                            if loop_returned {
                                return self.finish_may_return_tail(
                                    block,
                                    rest,
                                    has_following_code,
                                );
                            }
                        }
                        AstBlockType::Main => {
                            let sub_always = block_always_returns(self.arena, node);
                            let after_here = if sub_always {
                                has_following_code
                            } else {
                                has_following_code
                                    || tail_has_work(self.arena, rest, has_following_code)
                            };
                            let eff = self.lower_block_at_top(node, after_here);
                            self.arena.block_add(block, node);
                            match eff {
                                BlockEffect::NoReturn => {}
                                BlockEffect::AlwaysReturns => return BlockEffect::AlwaysReturns,
                                BlockEffect::MayReturn => {
                                    debug_assert!(!sub_always);
                                    return self.finish_may_return_tail(
                                        block,
                                        rest,
                                        has_following_code,
                                    );
                                }
                            }
                        }
                        AstBlockType::If | AstBlockType::Else | AstBlockType::ElseIf => {
                            unreachable!("If/Else/ElseIf blocks are grouped into IfElse items");
                        }
                    },
                    _ => {
                        self.arena.block_add(block, node);
                    }
                },
                LoweredItem::IfElse {
                    if_block,
                    else_block,
                } => {
                    let chain_always = block_always_returns(self.arena, if_block)
                        && else_block.is_some_and(|eb| block_always_returns(self.arena, eb));
                    let after_here = if chain_always {
                        has_following_code
                    } else {
                        has_following_code || tail_has_work(self.arena, rest, has_following_code)
                    };

                    let then_eff = self.lower_block_at_top(if_block, after_here);
                    self.arena.block_add(block, if_block);

                    let chain_eff = if let Some(eb) = else_block {
                        let else_eff = self.lower_block_at_top(eb, after_here);
                        // Omit empty `Else` blocks (e.g. `else { return; }` at tail)
                        // so `If`'s false edge branches directly to the merge block.
                        if self.arena.block_child_count(eb) > 0 {
                            self.arena.block_add(block, eb);
                        }
                        match (then_eff, else_eff) {
                            (BlockEffect::NoReturn, BlockEffect::NoReturn) => BlockEffect::NoReturn,
                            (BlockEffect::AlwaysReturns, BlockEffect::AlwaysReturns) => {
                                BlockEffect::AlwaysReturns
                            }
                            _ => BlockEffect::MayReturn,
                        }
                    } else {
                        match then_eff {
                            BlockEffect::NoReturn => BlockEffect::NoReturn,
                            BlockEffect::MayReturn | BlockEffect::AlwaysReturns => {
                                BlockEffect::MayReturn
                            }
                        }
                    };

                    match chain_eff {
                        BlockEffect::NoReturn => {}
                        BlockEffect::AlwaysReturns => return BlockEffect::AlwaysReturns,
                        BlockEffect::MayReturn => {
                            debug_assert!(
                                !chain_always,
                                "exhaustive AlwaysReturns If/Else must lower to AlwaysReturns"
                            );
                            return self.finish_may_return_tail(block, rest, has_following_code);
                        }
                    }
                }
            }
        }

        BlockEffect::NoReturn
    }

    /// Handles remaining sibling statements `rest` after an item at
    /// `loop_depth == 0` returned `MayReturn`.
    fn finish_may_return_tail(
        &mut self,
        block: NodeId,
        rest: &[LoweredItem],
        has_following_code: bool,
    ) -> BlockEffect {
        if tail_has_work(self.arena, rest, has_following_code) {
            let flag = self.ensure_early_returned();
            let not_flag = self.arena.alloc_operation(
                Instruction::LOGICAL_NOT,
                StorageKind::None,
                false,
                0,
                vec![flag],
                1,
            );
            let guard = self.arena.alloc_block(AstBlockType::If, Some(not_flag));
            attach_items_to_block(self.arena, guard, rest);
            let rest_eff = self.lower_block_at_top(guard, has_following_code);
            self.arena.block_add(block, guard);
            match rest_eff {
                BlockEffect::AlwaysReturns => BlockEffect::AlwaysReturns,
                BlockEffect::NoReturn | BlockEffect::MayReturn => BlockEffect::MayReturn,
            }
        } else if tail_starts_with_return(self.arena, rest) {
            // `has_following_code` is guaranteed false here; every non-returning
            // path reaches the trailing `RETURN`, so every path returns.
            BlockEffect::AlwaysReturns
        } else {
            BlockEffect::MayReturn
        }
    }

    /// Lowers `block` inside at least one enclosing loop (`loop_depth >= 1`).
    ///
    /// Maintains the invariant that `early_returned` is `false` on every path
    /// that falls through past any lowered statement inside `block`:
    /// - Any direct `RETURN` sets `early_returned = true` (when needed) and
    ///   emits `LOOP_BREAK`, jumping straight to the innermost enclosing loop's
    ///   merge block without executing subsequent statements or the loop latch.
    /// - Any nested loop that may return is immediately followed by
    ///   `if (early_returned) { break; }` so outer loops unwind immediately.
    ///
    /// Returns `true` if any path inside `block` lowered a `RETURN`.
    fn lower_block_in_loop(
        &mut self,
        block: NodeId,
        loop_depth: usize,
        need_flag_after_outermost_loop: bool,
    ) -> bool {
        let items = detach_and_group_children(self.arena, block);
        let mut any_return = false;

        for item in items {
            match item {
                LoweredItem::Single(node) => match self.arena.get(node) {
                    AstNodeData::Operation { inst, .. } => {
                        let op = inst.opcode();
                        if op == Instruction::RETURN.opcode() {
                            if need_flag_after_outermost_loop || loop_depth > 1 {
                                self.emit_set_early_returned(block);
                            }
                            self.emit_loop_break(block);
                            // Drop `RETURN` and any unreachable trailing statements.
                            return true;
                        }
                        if op == Instruction::DISCARD.opcode()
                            || op == Instruction::LOOP_BREAK.opcode()
                            || op == Instruction::LOOP_CONTINUE.opcode()
                        {
                            self.arena.block_add(block, node);
                            // Drop unreachable trailing statements after terminator.
                            return any_return;
                        }
                        self.arena.block_add(block, node);
                    }
                    AstNodeData::Block { block_type, .. } => match block_type {
                        AstBlockType::DoWhile | AstBlockType::While => {
                            let inner_returned = self.lower_block_in_loop(
                                node,
                                loop_depth + 1,
                                need_flag_after_outermost_loop,
                            );
                            self.arena.block_add(block, node);
                            if inner_returned {
                                let flag = self.early_returned.expect(
                                    "inner loop at depth >= 2 must allocate early_returned",
                                );
                                let unwind_if =
                                    self.arena.alloc_block(AstBlockType::If, Some(flag));
                                self.emit_loop_break(unwind_if);
                                self.arena.block_add(block, unwind_if);
                                any_return = true;
                            }
                        }
                        AstBlockType::Main => {
                            let sub_returned = self.lower_block_in_loop(
                                node,
                                loop_depth,
                                need_flag_after_outermost_loop,
                            );
                            self.arena.block_add(block, node);
                            any_return |= sub_returned;
                        }
                        AstBlockType::If | AstBlockType::Else | AstBlockType::ElseIf => {
                            unreachable!("If/Else/ElseIf blocks are grouped into IfElse items");
                        }
                    },
                    _ => {
                        self.arena.block_add(block, node);
                    }
                },
                LoweredItem::IfElse {
                    if_block,
                    else_block,
                } => {
                    let then_ret = self.lower_block_in_loop(
                        if_block,
                        loop_depth,
                        need_flag_after_outermost_loop,
                    );
                    self.arena.block_add(block, if_block);
                    any_return |= then_ret;

                    if let Some(eb) = else_block {
                        let else_ret = self.lower_block_in_loop(
                            eb,
                            loop_depth,
                            need_flag_after_outermost_loop,
                        );
                        if self.arena.block_child_count(eb) > 0 {
                            self.arena.block_add(block, eb);
                        }
                        any_return |= else_ret;
                    }
                }
            }
        }

        any_return
    }
}

/// Detaches all direct children of `block`, groups `If / ElseIf* / Else?`
/// chains, and desugars any `ElseIf` into nested `Else { If ... }`.
fn detach_and_group_children(arena: &mut AstArena, block: NodeId) -> Vec<LoweredItem> {
    let children = arena.block_children(block);
    for &c in &children {
        arena.block_remove(block, c);
    }

    let mut items = Vec::with_capacity(children.len());
    let mut i = 0;
    while i < children.len() {
        let child = children[i];
        if arena.is_block(child) && arena.block_type(child) == AstBlockType::If {
            let mut chain = vec![child];
            i += 1;
            while i < children.len() && arena.is_block(children[i]) {
                let bt = arena.block_type(children[i]);
                if bt == AstBlockType::ElseIf {
                    chain.push(children[i]);
                    i += 1;
                } else if bt == AstBlockType::Else {
                    chain.push(children[i]);
                    i += 1;
                    break;
                } else {
                    break;
                }
            }

            let else_block = if chain.len() == 1 {
                None
            } else if chain.len() == 2 && arena.block_type(chain[1]) == AstBlockType::Else {
                Some(chain[1])
            } else {
                let mut cur_else: Option<NodeId> = None;
                for &branch in chain[1..].iter().rev() {
                    if arena.block_type(branch) == AstBlockType::Else {
                        cur_else = Some(branch);
                    } else {
                        // `ElseIf` -> nested `Else { If ... (optional Else) }`.
                        arena.set_block_type(branch, AstBlockType::If);
                        let wrapper_else = arena.alloc_block(AstBlockType::Else, None);
                        arena.block_add(wrapper_else, branch);
                        if let Some(eb) = cur_else {
                            arena.block_add(wrapper_else, eb);
                        }
                        cur_else = Some(wrapper_else);
                    }
                }
                cur_else
            };

            items.push(LoweredItem::IfElse {
                if_block: chain[0],
                else_block,
            });
        } else {
            items.push(LoweredItem::Single(child));
            i += 1;
        }
    }

    items
}

fn attach_items_to_block(arena: &mut AstArena, target: NodeId, items: &[LoweredItem]) {
    for &item in items {
        match item {
            LoweredItem::Single(node) => arena.block_add(target, node),
            LoweredItem::IfElse {
                if_block,
                else_block,
            } => {
                arena.block_add(target, if_block);
                if let Some(eb) = else_block {
                    arena.block_add(target, eb);
                }
            }
        }
    }
}

/// Returns `true` if `tail` contains any work that must execute when
/// `early_returned` is `false`.
fn tail_has_work(arena: &AstArena, tail: &[LoweredItem], has_following_code: bool) -> bool {
    for item in tail {
        match item {
            LoweredItem::Single(node) => match arena.get(*node) {
                AstNodeData::Operation { inst, .. }
                    if inst.opcode() == Instruction::RETURN.opcode() =>
                {
                    return has_following_code;
                }
                AstNodeData::Comment(_) | AstNodeData::Operand(_) => {}
                _ => return true,
            },
            LoweredItem::IfElse { .. } => return true,
        }
    }
    false
}

/// Returns `true` if the first non-comment/non-operand item in `tail` is a
/// direct `Instruction::RETURN`.
fn tail_starts_with_return(arena: &AstArena, tail: &[LoweredItem]) -> bool {
    for item in tail {
        match item {
            LoweredItem::Single(node) => match arena.get(*node) {
                AstNodeData::Operation { inst, .. }
                    if inst.opcode() == Instruction::RETURN.opcode() =>
                {
                    return true;
                }
                AstNodeData::Comment(_) | AstNodeData::Operand(_) => {}
                _ => return false,
            },
            LoweredItem::IfElse { .. } => return false,
        }
    }
    false
}

/// Conservative read-only check returning `true` only when every path through
/// `block` (at loop depth 0) is guaranteed to hit `Instruction::RETURN`.
fn block_always_returns(arena: &AstArena, block: NodeId) -> bool {
    let children = arena.block_children(block);
    let mut i = 0;
    while i < children.len() {
        let child = children[i];
        match arena.get(child) {
            AstNodeData::Operation { inst, .. } => {
                let op = inst.opcode();
                if op == Instruction::RETURN.opcode() {
                    return true;
                }
                if op == Instruction::DISCARD.opcode()
                    || op == Instruction::LOOP_BREAK.opcode()
                    || op == Instruction::LOOP_CONTINUE.opcode()
                {
                    return false;
                }
                i += 1;
            }
            AstNodeData::Block { block_type, .. } => match block_type {
                AstBlockType::Main => {
                    if block_always_returns(arena, child) {
                        return true;
                    }
                    i += 1;
                }
                AstBlockType::If => {
                    let mut all_return = block_always_returns(arena, child);
                    let mut has_else = false;
                    i += 1;
                    while i < children.len() && arena.is_block(children[i]) {
                        let bt = arena.block_type(children[i]);
                        if bt == AstBlockType::ElseIf {
                            all_return &= block_always_returns(arena, children[i]);
                            i += 1;
                        } else if bt == AstBlockType::Else {
                            all_return &= block_always_returns(arena, children[i]);
                            has_else = true;
                            i += 1;
                            break;
                        } else {
                            break;
                        }
                    }
                    if has_else && all_return {
                        return true;
                    }
                }
                AstBlockType::DoWhile
                | AstBlockType::While
                | AstBlockType::Else
                | AstBlockType::ElseIf => {
                    i += 1;
                }
            },
            _ => {
                i += 1;
            }
        }
    }
    false
}

/// Debug-only verification helper: returns `true` if any `Instruction::RETURN`
/// remains anywhere inside `node`.
fn block_contains_return(arena: &AstArena, node: NodeId) -> bool {
    match arena.get(node) {
        AstNodeData::Operation { inst, .. } => inst.opcode() == Instruction::RETURN.opcode(),
        AstNodeData::Block { .. } => arena
            .iter_block_children(node)
            .any(|child| block_contains_return(arena, child)),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{HashMap, HashSet, VecDeque};

    use spv_generator::dr;
    use spv_generator::spirv::{Op, StorageClass, Word};

    use crate::codegen::parameters::CodeGenParameters;
    use crate::codegen::spirv::generate;
    use crate::enums::{OutputTopology, ShaderStage};
    use crate::ir::{Instruction, IoVariable, OperandType, StorageKind};
    use crate::program::GpuGraphicsState;
    use crate::structured_ir::ast_node::{AstArena, AstBlockType, NodeId};
    use crate::structured_ir::definitions::{
        BufferDefinition, BufferLayout, IoDefinition, StructureField, StructureType,
    };
    use crate::structured_ir::shader_properties::ShaderProperties;
    use crate::structured_ir::structured_function::StructuredFunction;
    use crate::structured_ir::structured_program_info::StructuredProgramInfo;
    use crate::translation::aggregate_type::AggregateType;
    use crate::translation::attribute_usage::AttributeUsage;
    use crate::translation::host_capabilities::HostCapabilities;
    use crate::translation::shader_definitions::ShaderDefinitions;
    use crate::translation::target::TargetApi;

    fn alloc_const(arena: &mut AstArena, value: i32) -> NodeId {
        arena.alloc_operand(OperandType::Constant, value)
    }

    fn alloc_op(
        arena: &mut AstArena,
        inst: Instruction,
        storage_kind: StorageKind,
        sources: Vec<NodeId>,
    ) -> NodeId {
        let count = sources.len();
        arena.alloc_operation(inst, storage_kind, false, 0, sources, count)
    }

    /// Loads `cb0.f0[comp] != 0` as a boolean condition (cannot be constant-folded).
    fn cb0_bool_cond(arena: &mut AstArena, comp: i32) -> NodeId {
        let b = alloc_const(arena, 0);
        let f = alloc_const(arena, 0);
        let c = alloc_const(arena, comp);
        let ld = alloc_op(
            arena,
            Instruction::LOAD,
            StorageKind::ConstantBuffer,
            vec![b, f, c],
        );
        let zero = alloc_const(arena, 0);
        alloc_op(
            arena,
            Instruction::COMPARE_NOT_EQUAL,
            StorageKind::None,
            vec![ld, zero],
        )
    }

    /// Stores `marker` into `sb0.data[slot]` (an observable side effect for path checks).
    fn store_ssbo_marker(arena: &mut AstArena, slot: i32, marker: i32) -> NodeId {
        let b = alloc_const(arena, 0);
        let f = alloc_const(arena, 0);
        let idx = alloc_const(arena, slot);
        let val = alloc_const(arena, marker);
        alloc_op(
            arena,
            Instruction::STORE,
            StorageKind::StorageBuffer,
            vec![b, f, idx, val],
        )
    }

    fn emit_vertex_op(arena: &mut AstArena) -> NodeId {
        alloc_op(arena, Instruction::EMIT_VERTEX, StorageKind::None, vec![])
    }

    fn end_primitive_op(arena: &mut AstArena) -> NodeId {
        alloc_op(arena, Instruction::END_PRIMITIVE, StorageKind::None, vec![])
    }

    fn return_op(arena: &mut AstArena) -> NodeId {
        alloc_op(arena, Instruction::RETURN, StorageKind::None, vec![])
    }

    fn break_op(arena: &mut AstArena) -> NodeId {
        alloc_op(arena, Instruction::LOOP_BREAK, StorageKind::None, vec![])
    }

    fn continue_op(arena: &mut AstArena) -> NodeId {
        alloc_op(arena, Instruction::LOOP_CONTINUE, StorageKind::None, vec![])
    }

    fn geometry_defs() -> ShaderDefinitions {
        ShaderDefinitions::graphics(
            ShaderStage::Geometry,
            GpuGraphicsState::default(),
            false,
            1,
            OutputTopology::TriangleStrip,
            16,
        )
    }

    fn make_props_with_cb0_and_sb0() -> ShaderProperties {
        let mut props = ShaderProperties::new();
        props.add_or_update_constant_buffer(BufferDefinition::new(
            BufferLayout::Std140,
            0,
            0,
            "cb0".to_owned(),
            StructureType::new(vec![StructureField::new(
                AggregateType::VECTOR4 | AggregateType::U32,
                "f0".to_owned(),
                1,
            )]),
        ));
        props.add_or_update_storage_buffer(BufferDefinition::new(
            BufferLayout::Std430,
            1,
            0,
            "sb0".to_owned(),
            StructureType::new(vec![StructureField::new(
                AggregateType::ARRAY | AggregateType::U32,
                "data".to_owned(),
                0,
            )]),
        ));
        props
    }

    fn compile_stage(
        stage: ShaderStage,
        info: &mut StructuredProgramInfo,
        arena: &AstArena,
        props: &ShaderProperties,
    ) -> dr::Module {
        let defs = match stage {
            ShaderStage::Geometry => geometry_defs(),
            ShaderStage::Compute => ShaderDefinitions::compute(ShaderStage::Compute, 1, 1, 1),
            other => ShaderDefinitions::graphics(
                other,
                GpuGraphicsState::default(),
                false,
                0,
                OutputTopology::PointList,
                0,
            ),
        };
        let usage = AttributeUsage::new();
        let host = HostCapabilities::default();
        let params = CodeGenParameters {
            attribute_usage: &usage,
            definitions: &defs,
            properties: props,
            host_capabilities: &host,
            target_api: TargetApi::Vulkan,
        };
        let bytes = generate(info, arena, &params);
        assert!(bytes.len() >= 20 && bytes.len().is_multiple_of(4));
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
            .collect();
        let module = dr::load_words(&words).expect("valid SPIR-V binary");
        validate_structured_spirv(&module);
        module
    }

    /// Strict SPIR-V 1.3 Section 2.16.1 Structured Control Flow + SSA dominance
    /// validator run on every generated module in these tests.
    fn validate_structured_spirv(module: &dr::Module) {
        let header = module.header.as_ref().expect("SPIR-V header");
        assert_eq!(header.version(), (1, 3));

        let mut defs: HashMap<Word, &dr::Instruction> = HashMap::new();
        for inst in module.all_inst_iter() {
            if let Some(id) = inst.result_id {
                assert!(id < header.bound, "id %{id} >= bound {}", header.bound);
                assert!(defs.insert(id, inst).is_none(), "duplicate def %{id}");
            }
        }
        for inst in module.all_inst_iter() {
            for id in inst.operands.iter().filter_map(dr::Operand::id_ref_any) {
                assert!(defs.contains_key(&id), "undefined id %{id} in {inst:?}");
            }
        }

        for func in &module.functions {
            validate_function_cfg(func);
        }
    }

    fn validate_function_cfg(func: &dr::Function) {
        let blocks = &func.blocks;
        assert!(!blocks.is_empty(), "function has no blocks");

        let label_of = |b: &dr::Block| b.label.as_ref().expect("OpLabel").result_id.expect("id");
        let label_to_idx: HashMap<Word, usize> = blocks
            .iter()
            .enumerate()
            .map(|(i, b)| (label_of(b), i))
            .collect();

        let mut succs: Vec<Vec<usize>> = vec![Vec::new(); blocks.len()];
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); blocks.len()];
        let mut selection_merges: HashMap<usize, usize> = HashMap::new();
        let mut loop_merges: HashMap<usize, (usize, usize)> = HashMap::new();
        let mut merge_targets: HashSet<usize> = HashSet::new();

        for (bi, block) in blocks.iter().enumerate() {
            assert!(!block.instructions.is_empty(), "block {bi} is empty");

            // Check OpVariable placement: only at the top of block 0.
            let mut seen_non_var = false;
            for (ii, inst) in block.instructions.iter().enumerate() {
                let op = inst.class.opcode;
                let is_last = ii + 1 == block.instructions.len();
                let is_second_last = ii + 2 == block.instructions.len();

                if op == Op::Variable {
                    assert_eq!(bi, 0, "Function OpVariable must be in entry block");
                    assert!(
                        !seen_non_var,
                        "Function OpVariable must precede all non-OpVariable instructions"
                    );
                } else {
                    seen_non_var = true;
                }

                let is_term = matches!(
                    op,
                    Op::Branch
                        | Op::BranchConditional
                        | Op::Switch
                        | Op::Return
                        | Op::ReturnValue
                        | Op::Kill
                        | Op::Unreachable
                );
                assert_eq!(
                    is_term,
                    is_last,
                    "terminator {op:?} at index {ii}/{} in block {bi}",
                    block.instructions.len()
                );

                if op == Op::SelectionMerge {
                    assert!(
                        is_second_last,
                        "OpSelectionMerge must immediately precede terminator in block {bi}"
                    );
                    let merge_idx = label_to_idx[&inst.operands[0].unwrap_id_ref()];
                    assert_ne!(merge_idx, bi, "selection header cannot be its own merge");
                    assert!(
                        merge_targets.insert(merge_idx),
                        "block {merge_idx} is merge target of multiple headers"
                    );
                    selection_merges.insert(bi, merge_idx);
                } else if op == Op::LoopMerge {
                    assert!(
                        is_second_last,
                        "OpLoopMerge must immediately precede terminator in block {bi}"
                    );
                    let merge_idx = label_to_idx[&inst.operands[0].unwrap_id_ref()];
                    let cont_idx = label_to_idx[&inst.operands[1].unwrap_id_ref()];
                    assert_ne!(merge_idx, bi, "loop header cannot be its own merge");
                    assert_ne!(merge_idx, cont_idx, "loop merge cannot equal continue");
                    assert!(
                        merge_targets.insert(merge_idx),
                        "block {merge_idx} is merge target of multiple headers"
                    );
                    loop_merges.insert(bi, (merge_idx, cont_idx));
                }
            }

            let term = block.instructions.last().unwrap();
            if selection_merges.contains_key(&bi) {
                assert!(
                    matches!(term.class.opcode, Op::BranchConditional | Op::Switch),
                    "OpSelectionMerge must terminate with OpBranchConditional/OpSwitch"
                );
            }
            if loop_merges.contains_key(&bi) {
                assert!(
                    matches!(term.class.opcode, Op::Branch | Op::BranchConditional),
                    "OpLoopMerge must terminate with OpBranch/OpBranchConditional"
                );
            }

            let targets: Vec<usize> = match term.class.opcode {
                Op::Branch => vec![label_to_idx[&term.operands[0].unwrap_id_ref()]],
                Op::BranchConditional => vec![
                    label_to_idx[&term.operands[1].unwrap_id_ref()],
                    label_to_idx[&term.operands[2].unwrap_id_ref()],
                ],
                Op::Return | Op::ReturnValue | Op::Kill | Op::Unreachable => Vec::new(),
                other => panic!("unexpected terminator {other:?}"),
            };
            for t in targets {
                assert_ne!(t, 0, "entry block cannot be a branch target");
                if !succs[bi].contains(&t) {
                    succs[bi].push(t);
                    preds[t].push(bi);
                }
            }
        }

        // Reachability from entry block 0.
        let mut reachable = vec![false; blocks.len()];
        let mut queue = VecDeque::new();
        reachable[0] = true;
        queue.push_back(0usize);
        while let Some(u) = queue.pop_front() {
            for &v in &succs[u] {
                if !reachable[v] {
                    reachable[v] = true;
                    queue.push_back(v);
                }
            }
        }

        // Exact dominator sets for reachable blocks.
        let all_reach: HashSet<usize> = (0..blocks.len()).filter(|&i| reachable[i]).collect();
        let mut dom: Vec<HashSet<usize>> = (0..blocks.len())
            .map(|i| {
                if i == 0 {
                    HashSet::from([0])
                } else if reachable[i] {
                    all_reach.clone()
                } else {
                    HashSet::new()
                }
            })
            .collect();
        loop {
            let mut changed = false;
            for b in 1..blocks.len() {
                if !reachable[b] {
                    continue;
                }
                let mut new_dom = preds[b]
                    .iter()
                    .copied()
                    .filter(|&p| reachable[p])
                    .map(|p| dom[p].clone())
                    .reduce(|a, c| &a & &c)
                    .unwrap_or_default();
                new_dom.insert(b);
                if new_dom != dom[b] {
                    dom[b] = new_dom;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        // 1. Header must dominate its merge block (and continue target for loops)
        //    whenever reachable.
        for (&hdr, &merge) in &selection_merges {
            if reachable[hdr] && reachable[merge] {
                assert!(
                    dom[merge].contains(&hdr),
                    "selection header {hdr} must dominate merge {merge}"
                );
            }
        }
        for (&hdr, &(merge, cont)) in &loop_merges {
            if reachable[hdr] {
                if reachable[merge] {
                    assert!(
                        dom[merge].contains(&hdr),
                        "loop header {hdr} must dominate merge {merge}"
                    );
                }
                if reachable[cont] {
                    assert!(
                        dom[cont].contains(&hdr),
                        "loop header {hdr} must dominate continue target {cont}"
                    );
                }
            }
        }

        // 2. Back-edge check: every edge u -> v where v dominates u must target a
        //    loop header v, have at most one back-edge per loop header, and come
        //    from the continue construct (dominated by continue target).
        let mut back_edges_per_header: HashMap<usize, usize> = HashMap::new();
        for u in 0..blocks.len() {
            if !reachable[u] {
                continue;
            }
            for &v in &succs[u] {
                if dom[u].contains(&v) {
                    let &(_, cont) = loop_merges.get(&v).unwrap_or_else(|| {
                        panic!("back-edge {u} -> {v} not targeting loop header")
                    });
                    assert!(
                        dom[u].contains(&cont),
                        "back-edge {u} -> {v} must originate from continue construct (cont={cont})"
                    );
                    *back_edges_per_header.entry(v).or_insert(0) += 1;
                }
            }
        }
        for (hdr, count) in back_edges_per_header {
            assert_eq!(count, 1, "loop header {hdr} has {count} back-edges");
        }

        // 3. Construct entry & exit checks (SPIR-V 1.3 Section 2.16.1):
        //    - Loop construct `(lhdr, lmerge)`: blocks reachable from `lhdr`
        //      without passing through `lmerge` (excluding `lmerge`). Every
        //      block in the loop construct must be dominated by `lhdr` (single
        //      entry), and every edge leaving the construct must target `lmerge`.
        //    - Selection construct `(shdr, smerge)` inside innermost enclosing
        //      loop `(lmerge, lcont)`: blocks reachable from `shdr` without
        //      passing through `smerge`, `lmerge`, or `lcont`. Every block in
        //      the selection construct must be dominated by `shdr` (single
        //      entry), and every edge leaving the construct must target
        //      `smerge`, `lmerge`, or `lcont`.
        let collect_construct = |start: usize, stops: &[usize]| -> HashSet<usize> {
            let mut visited = HashSet::new();
            let mut q = VecDeque::new();
            visited.insert(start);
            q.push_back(start);
            while let Some(u) = q.pop_front() {
                for &v in &succs[u] {
                    if stops.contains(&v) {
                        continue;
                    }
                    if visited.insert(v) {
                        q.push_back(v);
                    }
                }
            }
            visited
        };

        let mut loop_constructs: HashMap<usize, HashSet<usize>> = HashMap::new();
        for (&lhdr, &(lmerge, _)) in &loop_merges {
            if !reachable[lhdr] {
                continue;
            }
            let construct = collect_construct(lhdr, &[lmerge]);
            for &b in &construct {
                assert!(
                    dom[b].contains(&lhdr),
                    "loop construct (hdr={lhdr}, merge={lmerge}): block {b} not dominated by header"
                );
                for &t in &succs[b] {
                    assert!(
                        construct.contains(&t) || t == lmerge,
                        "loop construct (hdr={lhdr}, merge={lmerge}): block {b} illegally exits to {t}"
                    );
                }
            }
            // Verify no edge from outside enters the loop construct except at `lhdr`.
            for u in 0..blocks.len() {
                if !reachable[u] || construct.contains(&u) {
                    continue;
                }
                for &v in &succs[u] {
                    assert!(
                        !construct.contains(&v) || v == lhdr,
                        "loop construct (hdr={lhdr}): illegal entry {u} -> {v}"
                    );
                }
            }
            loop_constructs.insert(lhdr, construct);
        }

        for (&shdr, &smerge) in &selection_merges {
            if !reachable[shdr] {
                continue;
            }
            // Find innermost enclosing loop containing `shdr` (the enclosing loop
            // header dominated by all other enclosing loop headers).
            let innermost_loop = loop_constructs
                .iter()
                .filter(|(_, construct)| construct.contains(&shdr))
                .max_by_key(|&(&lhdr, _)| dom[lhdr].len())
                .map(|(&lhdr, _)| loop_merges[&lhdr]);

            let mut stops = vec![smerge];
            if let Some((lm, lc)) = innermost_loop {
                stops.push(lm);
                stops.push(lc);
            }
            let construct = collect_construct(shdr, &stops);

            for &b in &construct {
                assert!(
                    dom[b].contains(&shdr),
                    "selection construct (hdr={shdr}, merge={smerge}): block {b} not dominated by header"
                );
                for &t in &succs[b] {
                    if construct.contains(&t) || t == smerge {
                        continue;
                    }
                    let legal_loop_exit = innermost_loop.is_some_and(|(lm, lc)| t == lm || t == lc);
                    assert!(
                        legal_loop_exit,
                        "selection construct (hdr={shdr}, merge={smerge}): block {b} illegally exits to {t} (innermost loop={innermost_loop:?})"
                    );
                }
            }
            // Verify no edge from outside enters the selection construct except at `shdr`.
            for u in 0..blocks.len() {
                if !reachable[u] || construct.contains(&u) {
                    continue;
                }
                for &v in &succs[u] {
                    assert!(
                        !construct.contains(&v) || v == shdr,
                        "selection construct (hdr={shdr}): illegal entry {u} -> {v}"
                    );
                }
            }
        }

        // 4. SSA dominance check across all reachable blocks.
        let mut func_local_defs: HashSet<Word> =
            func.parameters.iter().filter_map(|p| p.result_id).collect();
        let mut block_defs: Vec<HashSet<Word>> = Vec::with_capacity(blocks.len());
        for block in blocks {
            let mut bset = HashSet::new();
            for inst in &block.instructions {
                if let Some(id) = inst.result_id {
                    bset.insert(id);
                    func_local_defs.insert(id);
                }
            }
            block_defs.push(bset);
        }
        let param_ids: HashSet<Word> = func.parameters.iter().filter_map(|p| p.result_id).collect();

        for (bi, block) in blocks.iter().enumerate() {
            if !reachable[bi] {
                continue;
            }
            let mut avail = param_ids.clone();
            for &d in &dom[bi] {
                if d != bi {
                    avail.extend(&block_defs[d]);
                }
            }
            for inst in &block.instructions {
                if inst.class.opcode != Op::Phi {
                    for id in inst.operands.iter().filter_map(dr::Operand::id_ref_any) {
                        assert!(
                            !func_local_defs.contains(&id) || avail.contains(&id),
                            "SSA id %{id} does not dominate use in block {bi}: {inst:?}"
                        );
                    }
                }
                if let Some(id) = inst.result_id {
                    avail.insert(id);
                }
            }
        }
    }

    fn count_op_in_func(func: &dr::Function, op: Op) -> usize {
        func.blocks
            .iter()
            .flat_map(|b| &b.instructions)
            .filter(|i| i.class.opcode == op)
            .count()
    }

    fn count_function_vars(func: &dr::Function) -> usize {
        func.blocks
            .iter()
            .flat_map(|b| &b.instructions)
            .filter(|i| {
                i.class.opcode == Op::Variable
                    && i.operands.first()
                        == Some(&dr::Operand::StorageClass(StorageClass::Function))
            })
            .count()
    }

    /// Tiny SPIR-V interpreter for `main` in our unit tests.
    ///
    /// Evaluates `cb0.f0[0..4]` loads, `Function` bool/u32 variables, integer
    /// comparisons/arithmetic, logical ops, `OpEmitVertex`, `OpEndPrimitive`,
    /// `OpStore` to `sb0.data[slot]`, and structured branches, returning the exact
    /// ordered trace of observable events `(event_kind, value)`.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Event {
        EmitVertex,
        EndPrimitive,
        Store(u32, u32), // (slot, value)
    }

    fn run_main(module: &dr::Module, cb0: [u32; 4]) -> Vec<Event> {
        #[derive(Clone, Debug)]
        enum Ptr {
            Local(Word),
            Cb0Field(u32),
            Sb0Slot(u32),
        }

        let mut consts: HashMap<Word, u32> = HashMap::new();
        let mut globals_by_name: HashMap<Word, String> = HashMap::new();
        for inst in &module.debug_names {
            if inst.class.opcode == Op::Name && inst.operands.len() >= 2 {
                globals_by_name.insert(
                    inst.operands[0].unwrap_id_ref(),
                    inst.operands[1].unwrap_literal_string().to_owned(),
                );
            }
        }
        for inst in &module.types_global_values {
            match inst.class.opcode {
                Op::Constant => {
                    consts.insert(
                        inst.result_id.unwrap(),
                        inst.operands[0].unwrap_literal_bit32(),
                    );
                }
                Op::ConstantTrue => {
                    consts.insert(inst.result_id.unwrap(), 1);
                }
                Op::ConstantFalse => {
                    consts.insert(inst.result_id.unwrap(), 0);
                }
                _ => {}
            }
        }

        let func = &module.functions[0];
        let label_to_idx: HashMap<Word, usize> = func
            .blocks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.label.as_ref().unwrap().result_id.unwrap(), i))
            .collect();

        let mut vals: HashMap<Word, u32> = consts;
        let mut ptrs: HashMap<Word, Ptr> = HashMap::new();
        let mut local_mem: HashMap<Word, u32> = HashMap::new();
        let mut events: Vec<Event> = Vec::new();

        let mut cur = 0usize;
        let mut steps = 0usize;
        loop {
            steps += 1;
            assert!(steps < 10_000, "infinite loop in SPIR-V test interpreter");
            for inst in &func.blocks[cur].instructions {
                match inst.class.opcode {
                    Op::Variable => {
                        let id = inst.result_id.unwrap();
                        ptrs.insert(id, Ptr::Local(id));
                        local_mem.insert(id, 0);
                    }
                    Op::AccessChain => {
                        let id = inst.result_id.unwrap();
                        let base = inst.operands[0].unwrap_id_ref();
                        let name = globals_by_name.get(&base).map(String::as_str);
                        match name {
                            Some("cb0") => {
                                // AccessChain %cb0 %field(0) %comp
                                let comp = vals[&inst.operands[2].unwrap_id_ref()];
                                ptrs.insert(id, Ptr::Cb0Field(comp));
                            }
                            Some("sb0") => {
                                // AccessChain %sb0 %field(0) %slot
                                let slot = vals[&inst.operands[2].unwrap_id_ref()];
                                ptrs.insert(id, Ptr::Sb0Slot(slot));
                            }
                            other => panic!("unexpected AccessChain base {other:?}: {inst:?}"),
                        }
                    }
                    Op::Load => {
                        let id = inst.result_id.unwrap();
                        let ptr = &ptrs[&inst.operands[0].unwrap_id_ref()];
                        let v = match *ptr {
                            Ptr::Local(var) => local_mem[&var],
                            Ptr::Cb0Field(c) => cb0[c as usize],
                            Ptr::Sb0Slot(_) => panic!("unexpected SSBO load"),
                        };
                        vals.insert(id, v);
                    }
                    Op::Store => {
                        let ptr = &ptrs[&inst.operands[0].unwrap_id_ref()];
                        let v = vals[&inst.operands[1].unwrap_id_ref()];
                        match *ptr {
                            Ptr::Local(var) => {
                                local_mem.insert(var, v);
                            }
                            Ptr::Sb0Slot(slot) => {
                                events.push(Event::Store(slot, v));
                            }
                            Ptr::Cb0Field(_) => panic!("cannot store to cb0"),
                        }
                    }
                    Op::Bitcast => {
                        let id = inst.result_id.unwrap();
                        let v = vals[&inst.operands[0].unwrap_id_ref()];
                        vals.insert(id, v);
                    }
                    Op::IAdd => {
                        let id = inst.result_id.unwrap();
                        let a = vals[&inst.operands[0].unwrap_id_ref()];
                        let b = vals[&inst.operands[1].unwrap_id_ref()];
                        vals.insert(id, a.wrapping_add(b));
                    }
                    Op::IEqual => {
                        let id = inst.result_id.unwrap();
                        let a = vals[&inst.operands[0].unwrap_id_ref()];
                        let b = vals[&inst.operands[1].unwrap_id_ref()];
                        vals.insert(id, u32::from(a == b));
                    }
                    Op::INotEqual => {
                        let id = inst.result_id.unwrap();
                        let a = vals[&inst.operands[0].unwrap_id_ref()];
                        let b = vals[&inst.operands[1].unwrap_id_ref()];
                        vals.insert(id, u32::from(a != b));
                    }
                    Op::SLessThan => {
                        let id = inst.result_id.unwrap();
                        let a = vals[&inst.operands[0].unwrap_id_ref()] as i32;
                        let b = vals[&inst.operands[1].unwrap_id_ref()] as i32;
                        vals.insert(id, u32::from(a < b));
                    }
                    Op::ULessThan => {
                        let id = inst.result_id.unwrap();
                        let a = vals[&inst.operands[0].unwrap_id_ref()];
                        let b = vals[&inst.operands[1].unwrap_id_ref()];
                        vals.insert(id, u32::from(a < b));
                    }
                    Op::LogicalNot => {
                        let id = inst.result_id.unwrap();
                        let a = vals[&inst.operands[0].unwrap_id_ref()];
                        vals.insert(id, u32::from(a == 0));
                    }
                    Op::EmitVertex => events.push(Event::EmitVertex),
                    Op::EndPrimitive => events.push(Event::EndPrimitive),
                    Op::SelectionMerge | Op::LoopMerge => {}
                    Op::Branch => {
                        cur = label_to_idx[&inst.operands[0].unwrap_id_ref()];
                        break;
                    }
                    Op::BranchConditional => {
                        let cond = vals[&inst.operands[0].unwrap_id_ref()] != 0;
                        let tgt = if cond {
                            inst.operands[1].unwrap_id_ref()
                        } else {
                            inst.operands[2].unwrap_id_ref()
                        };
                        cur = label_to_idx[&tgt];
                        break;
                    }
                    Op::Return => return events,
                    other => panic!("unhandled opcode {other:?} in test interpreter"),
                }
            }
        }
    }

    #[test]
    fn gs_s2_dkb_149_if_emit_return_trailing_return_emits_single_return_without_flag() {
        // Exact `s2_dkb` #149 pattern:
        //   if (cb0.x != 0) { sb0[0] = 1; EmitVertex(); EndPrimitive(); return; }
        //   return;
        let mut arena = AstArena::new();
        let main_block = arena.alloc_block(AstBlockType::Main, None);
        let cond = cb0_bool_cond(&mut arena, 0);
        let if_block = arena.alloc_block(AstBlockType::If, Some(cond));
        let st = store_ssbo_marker(&mut arena, 0, 1);
        let ev = emit_vertex_op(&mut arena);
        let ep = end_primitive_op(&mut arena);
        let r1 = return_op(&mut arena);
        arena.block_add(if_block, st);
        arena.block_add(if_block, ev);
        arena.block_add(if_block, ep);
        arena.block_add(if_block, r1);
        arena.block_add(main_block, if_block);
        let r2 = return_op(&mut arena);
        arena.block_add(main_block, r2);

        let mut info = StructuredProgramInfo::new();
        info.functions.push(StructuredFunction::new(
            main_block,
            "main".to_owned(),
            AggregateType::VOID,
            vec![],
            vec![],
        ));
        let props = make_props_with_cb0_and_sb0();
        let module = compile_stage(ShaderStage::Geometry, &mut info, &arena, &props);
        let main_fn = &module.functions[0];

        assert_eq!(count_op_in_func(main_fn, Op::Return), 1);
        assert_eq!(count_op_in_func(main_fn, Op::Unreachable), 0);
        assert_eq!(count_op_in_func(main_fn, Op::EmitVertex), 1);
        assert_eq!(count_op_in_func(main_fn, Op::EndPrimitive), 1);
        // Tail early return needs zero `early_returned` local variable!
        assert_eq!(count_function_vars(main_fn), 0);

        assert_eq!(
            run_main(&module, [1, 0, 0, 0]),
            vec![Event::Store(0, 1), Event::EmitVertex, Event::EndPrimitive]
        );
        assert_eq!(run_main(&module, [0, 0, 0, 0]), vec![]);
    }

    #[test]
    fn gs_if_else_both_returning_emits_single_return_and_no_unreachable() {
        // Pattern (b):
        //   if (cb0.x != 0) { sb0[0] = 10; EmitVertex(); return; }
        //   else { return; }
        let mut arena = AstArena::new();
        let main_block = arena.alloc_block(AstBlockType::Main, None);
        let cond = cb0_bool_cond(&mut arena, 0);
        let if_block = arena.alloc_block(AstBlockType::If, Some(cond));
        let st = store_ssbo_marker(&mut arena, 0, 10);
        let ev = emit_vertex_op(&mut arena);
        let r1 = return_op(&mut arena);
        arena.block_add(if_block, st);
        arena.block_add(if_block, ev);
        arena.block_add(if_block, r1);
        let else_block = arena.alloc_block(AstBlockType::Else, None);
        let r2 = return_op(&mut arena);
        arena.block_add(else_block, r2);
        arena.block_add(main_block, if_block);
        arena.block_add(main_block, else_block);

        // Also add dead code after the exhaustive returning if/else: must be stripped!
        let dead = store_ssbo_marker(&mut arena, 1, 999);
        arena.block_add(main_block, dead);

        let mut info = StructuredProgramInfo::new();
        info.functions.push(StructuredFunction::new(
            main_block,
            "main".to_owned(),
            AggregateType::VOID,
            vec![],
            vec![],
        ));
        let props = make_props_with_cb0_and_sb0();
        let module = compile_stage(ShaderStage::Geometry, &mut info, &arena, &props);
        let main_fn = &module.functions[0];

        assert_eq!(count_op_in_func(main_fn, Op::Return), 1);
        assert_eq!(count_op_in_func(main_fn, Op::Unreachable), 0);
        assert_eq!(count_op_in_func(main_fn, Op::EmitVertex), 1);
        assert_eq!(count_function_vars(main_fn), 0);

        assert_eq!(
            run_main(&module, [1, 0, 0, 0]),
            vec![Event::Store(0, 10), Event::EmitVertex]
        );
        assert_eq!(run_main(&module, [0, 0, 0, 0]), vec![]);
    }

    #[test]
    fn gs_if_early_return_followed_by_trailing_work_guards_tail() {
        //   if (cb0.x != 0) { sb0[0] = 1; EmitVertex(); return; }
        //   sb0[0] = 2; EmitVertex(); EndPrimitive();
        //   return;
        let mut arena = AstArena::new();
        let main_block = arena.alloc_block(AstBlockType::Main, None);
        let cond = cb0_bool_cond(&mut arena, 0);
        let if_block = arena.alloc_block(AstBlockType::If, Some(cond));
        let st1 = store_ssbo_marker(&mut arena, 0, 1);
        let ev1 = emit_vertex_op(&mut arena);
        let r1 = return_op(&mut arena);
        arena.block_add(if_block, st1);
        arena.block_add(if_block, ev1);
        arena.block_add(if_block, r1);
        arena.block_add(main_block, if_block);

        let st2 = store_ssbo_marker(&mut arena, 0, 2);
        let ev2 = emit_vertex_op(&mut arena);
        let ep2 = end_primitive_op(&mut arena);
        let r2 = return_op(&mut arena);
        arena.block_add(main_block, st2);
        arena.block_add(main_block, ev2);
        arena.block_add(main_block, ep2);
        arena.block_add(main_block, r2);

        let mut info = StructuredProgramInfo::new();
        info.functions.push(StructuredFunction::new(
            main_block,
            "main".to_owned(),
            AggregateType::VOID,
            vec![],
            vec![],
        ));
        let props = make_props_with_cb0_and_sb0();
        let module = compile_stage(ShaderStage::Geometry, &mut info, &arena, &props);
        let main_fn = &module.functions[0];

        assert_eq!(count_op_in_func(main_fn, Op::Return), 1);
        assert_eq!(count_op_in_func(main_fn, Op::Unreachable), 0);
        assert_eq!(count_op_in_func(main_fn, Op::EmitVertex), 2);
        assert_eq!(count_op_in_func(main_fn, Op::EndPrimitive), 1);

        assert_eq!(
            run_main(&module, [1, 0, 0, 0]),
            vec![Event::Store(0, 1), Event::EmitVertex]
        );
        assert_eq!(
            run_main(&module, [0, 0, 0, 0]),
            vec![Event::Store(0, 2), Event::EmitVertex, Event::EndPrimitive]
        );
    }

    #[test]
    fn gs_early_return_inside_loop_with_trailing_work_and_return() {
        // Pattern (c):
        //   i = 0;
        //   do {
        //     if (i == cb0.x) { sb0[0] = 100; EmitVertex(); return; }
        //     sb0[1] = i;
        //     i = i + 1;
        //   } while (i < cb0.y);
        //   sb0[2] = 200;
        //   EndPrimitive();
        //   return;
        let mut arena = AstArena::new();
        let main_block = arena.alloc_block(AstBlockType::Main, None);
        let mut func = StructuredFunction::new(
            main_block,
            "main".to_owned(),
            AggregateType::VOID,
            vec![],
            vec![],
        );

        let i_var = arena.alloc_local(AggregateType::U32);
        func.locals.insert(i_var);
        let c0 = alloc_const(&mut arena, 0);
        let init_i = arena.alloc_assignment(i_var, c0);
        arena.block_add(main_block, init_i);

        let b0 = alloc_const(&mut arena, 0);
        let f0 = alloc_const(&mut arena, 0);
        let c_y = alloc_const(&mut arena, 1);
        let lim = alloc_op(
            &mut arena,
            Instruction::LOAD,
            StorageKind::ConstantBuffer,
            vec![b0, f0, c_y],
        );
        let loop_cond = alloc_op(
            &mut arena,
            Instruction::COMPARE_LESS_U32,
            StorageKind::None,
            vec![i_var, lim],
        );
        let lp = arena.alloc_block(AstBlockType::DoWhile, Some(loop_cond));

        let b0b = alloc_const(&mut arena, 0);
        let f0b = alloc_const(&mut arena, 0);
        let c_x = alloc_const(&mut arena, 0);
        let target = alloc_op(
            &mut arena,
            Instruction::LOAD,
            StorageKind::ConstantBuffer,
            vec![b0b, f0b, c_x],
        );
        let eq = alloc_op(
            &mut arena,
            Instruction::COMPARE_EQUAL,
            StorageKind::None,
            vec![i_var, target],
        );
        let if_ret = arena.alloc_block(AstBlockType::If, Some(eq));
        let st_ret = store_ssbo_marker(&mut arena, 0, 100);
        let ev = emit_vertex_op(&mut arena);
        let r1 = return_op(&mut arena);
        arena.block_add(if_ret, st_ret);
        arena.block_add(if_ret, ev);
        arena.block_add(if_ret, r1);
        arena.block_add(lp, if_ret);

        let sb = alloc_const(&mut arena, 0);
        let sf = alloc_const(&mut arena, 0);
        let s1 = alloc_const(&mut arena, 1);
        let st_iter = alloc_op(
            &mut arena,
            Instruction::STORE,
            StorageKind::StorageBuffer,
            vec![sb, sf, s1, i_var],
        );
        arena.block_add(lp, st_iter);

        let one = alloc_const(&mut arena, 1);
        let inc = alloc_op(
            &mut arena,
            Instruction::ADD,
            StorageKind::None,
            vec![i_var, one],
        );
        let upd = arena.alloc_assignment(i_var, inc);
        arena.block_add(lp, upd);
        arena.block_add(main_block, lp);

        let st_after = store_ssbo_marker(&mut arena, 2, 200);
        let ep = end_primitive_op(&mut arena);
        let r2 = return_op(&mut arena);
        arena.block_add(main_block, st_after);
        arena.block_add(main_block, ep);
        arena.block_add(main_block, r2);

        let mut info = StructuredProgramInfo::new();
        info.functions.push(func);
        let props = make_props_with_cb0_and_sb0();
        let module = compile_stage(ShaderStage::Geometry, &mut info, &arena, &props);
        let main_fn = &module.functions[0];

        assert_eq!(count_op_in_func(main_fn, Op::Return), 1);
        assert_eq!(count_op_in_func(main_fn, Op::Unreachable), 0);
        assert_eq!(count_op_in_func(main_fn, Op::EmitVertex), 1);
        assert_eq!(count_op_in_func(main_fn, Op::EndPrimitive), 1);

        // Early return on iteration 1 (target=1, lim=3): emits vertex, skips
        // remaining loop body/iterations AND skips trailing sb0[2]=200 + EndPrimitive.
        assert_eq!(
            run_main(&module, [1, 3, 0, 0]),
            vec![Event::Store(1, 0), Event::Store(0, 100), Event::EmitVertex]
        );
        // No early return (target=99, lim=3): runs 3 iterations, then trailing code.
        assert_eq!(
            run_main(&module, [99, 3, 0, 0]),
            vec![
                Event::Store(1, 0),
                Event::Store(1, 1),
                Event::Store(1, 2),
                Event::Store(2, 200),
                Event::EndPrimitive,
            ]
        );
    }

    #[test]
    fn gs_nested_loops_with_return_break_and_continue_unwind_cleanly() {
        // Outer loop (i = 0..2), inner loop (j = 0..2):
        //   if (cb0.x != 0 && j == 1) { EmitVertex(); return; }
        //   if (cb0.y != 0 && j == 0) { j = j + 1; continue; }
        //   if (cb0.z != 0 && j == 0) { break; }
        //   sb0[0] = i * 10 + j (encoded as i+1, j+1);
        // outer tail: sb0[1] = 77;
        // after outer: sb0[2] = 88;
        let mut arena = AstArena::new();
        let main_block = arena.alloc_block(AstBlockType::Main, None);
        let mut func = StructuredFunction::new(
            main_block,
            "main".to_owned(),
            AggregateType::VOID,
            vec![],
            vec![],
        );

        let i_var = arena.alloc_local(AggregateType::U32);
        let j_var = arena.alloc_local(AggregateType::U32);
        func.locals.insert(i_var);
        func.locals.insert(j_var);

        let c0 = alloc_const(&mut arena, 0);
        let init_i = arena.alloc_assignment(i_var, c0);
        arena.block_add(main_block, init_i);

        let c2_o = alloc_const(&mut arena, 2);
        let outer_cond = alloc_op(
            &mut arena,
            Instruction::COMPARE_LESS_U32,
            StorageKind::None,
            vec![i_var, c2_o],
        );
        let outer_lp = arena.alloc_block(AstBlockType::DoWhile, Some(outer_cond));

        let c0_j = alloc_const(&mut arena, 0);
        let init_j = arena.alloc_assignment(j_var, c0_j);
        arena.block_add(outer_lp, init_j);

        let c2_i = alloc_const(&mut arena, 2);
        let inner_cond = alloc_op(
            &mut arena,
            Instruction::COMPARE_LESS_U32,
            StorageKind::None,
            vec![j_var, c2_i],
        );
        let inner_lp = arena.alloc_block(AstBlockType::DoWhile, Some(inner_cond));

        // if (cb0.x != 0) { if (j == 1) { EmitVertex(); return; } }
        let cx = cb0_bool_cond(&mut arena, 0);
        let if_x = arena.alloc_block(AstBlockType::If, Some(cx));
        let c1_a = alloc_const(&mut arena, 1);
        let j_eq_1 = alloc_op(
            &mut arena,
            Instruction::COMPARE_EQUAL,
            StorageKind::None,
            vec![j_var, c1_a],
        );
        let if_j1 = arena.alloc_block(AstBlockType::If, Some(j_eq_1));
        let ev = emit_vertex_op(&mut arena);
        let r_inner = return_op(&mut arena);
        arena.block_add(if_j1, ev);
        arena.block_add(if_j1, r_inner);
        arena.block_add(if_x, if_j1);
        arena.block_add(inner_lp, if_x);

        // if (cb0.y != 0) { if (j == 0) { j = j + 1; continue; } }
        let cy = cb0_bool_cond(&mut arena, 1);
        let if_y = arena.alloc_block(AstBlockType::If, Some(cy));
        let c0_a = alloc_const(&mut arena, 0);
        let j_eq_0 = alloc_op(
            &mut arena,
            Instruction::COMPARE_EQUAL,
            StorageKind::None,
            vec![j_var, c0_a],
        );
        let if_j0_cont = arena.alloc_block(AstBlockType::If, Some(j_eq_0));
        let one_c = alloc_const(&mut arena, 1);
        let j_inc_c = alloc_op(
            &mut arena,
            Instruction::ADD,
            StorageKind::None,
            vec![j_var, one_c],
        );
        let j_upd_c = arena.alloc_assignment(j_var, j_inc_c);
        let cont = continue_op(&mut arena);
        arena.block_add(if_j0_cont, j_upd_c);
        arena.block_add(if_j0_cont, cont);
        arena.block_add(if_y, if_j0_cont);
        arena.block_add(inner_lp, if_y);

        // if (cb0.z != 0) { break; }
        let cz = cb0_bool_cond(&mut arena, 2);
        let if_z = arena.alloc_block(AstBlockType::If, Some(cz));
        let brk = break_op(&mut arena);
        arena.block_add(if_z, brk);
        arena.block_add(inner_lp, if_z);

        let st_in = store_ssbo_marker(&mut arena, 0, 1);
        arena.block_add(inner_lp, st_in);
        let one_j = alloc_const(&mut arena, 1);
        let j_inc = alloc_op(
            &mut arena,
            Instruction::ADD,
            StorageKind::None,
            vec![j_var, one_j],
        );
        let j_upd = arena.alloc_assignment(j_var, j_inc);
        arena.block_add(inner_lp, j_upd);
        arena.block_add(outer_lp, inner_lp);

        // Outer body after inner loop
        let st_out_body = store_ssbo_marker(&mut arena, 1, 77);
        arena.block_add(outer_lp, st_out_body);
        let one_i = alloc_const(&mut arena, 1);
        let i_inc = alloc_op(
            &mut arena,
            Instruction::ADD,
            StorageKind::None,
            vec![i_var, one_i],
        );
        let i_upd = arena.alloc_assignment(i_var, i_inc);
        arena.block_add(outer_lp, i_upd);
        arena.block_add(main_block, outer_lp);

        let st_after = store_ssbo_marker(&mut arena, 2, 88);
        arena.block_add(main_block, st_after);

        let mut info = StructuredProgramInfo::new();
        info.functions.push(func);
        let props = make_props_with_cb0_and_sb0();
        let module = compile_stage(ShaderStage::Geometry, &mut info, &arena, &props);
        let main_fn = &module.functions[0];

        assert_eq!(count_op_in_func(main_fn, Op::Return), 1);
        assert_eq!(count_op_in_func(main_fn, Op::Unreachable), 0);

        // Early return on inner iter j=1 (cb0=[1, 0, 0, 0]):
        // j=0 runs Store(0, 1), j=1 hits EmitVertex + return -> skips outer tail (77) AND after outer (88)!
        assert_eq!(
            run_main(&module, [1, 0, 0, 0]),
            vec![Event::Store(0, 1), Event::EmitVertex]
        );
        // Continue on j=0, then early return on j=1 (cb0=[1, 1, 0, 0]):
        // j=0 continues (skips Store(0,1)), j=1 hits EmitVertex + return!
        assert_eq!(run_main(&module, [1, 1, 0, 0]), vec![Event::EmitVertex]);
        // Break inner loop WITHOUT return (cb0=[0, 0, 1, 0]):
        // Must NOT trigger outer break or skip outer tail / after outer!
        assert_eq!(
            run_main(&module, [0, 0, 1, 0]),
            vec![
                Event::Store(1, 77),
                Event::Store(1, 77),
                Event::Store(2, 88),
            ]
        );
    }

    #[test]
    fn gs_nested_if_elseif_else_and_outer_return_preserve_exact_paths() {
        // Tests BOTH:
        //  - nested `if (cb0.x) { if (cb0.y) { emit; return; } return; }` followed by
        //    `sb0[2] = 50` (the adversarial case where inner `return;` MUST still
        //    set `early_returned = true` because `sb0[2] = 50` follows the outer `if`!),
        //  - AND `ElseIf` desugaring!
        let mut arena = AstArena::new();
        let main_block = arena.alloc_block(AstBlockType::Main, None);

        let cx = cb0_bool_cond(&mut arena, 0);
        let if_x = arena.alloc_block(AstBlockType::If, Some(cx));
        let cy = cb0_bool_cond(&mut arena, 1);
        let if_y = arena.alloc_block(AstBlockType::If, Some(cy));
        let st1 = store_ssbo_marker(&mut arena, 0, 1);
        let ev1 = emit_vertex_op(&mut arena);
        let r1 = return_op(&mut arena);
        arena.block_add(if_y, st1);
        arena.block_add(if_y, ev1);
        arena.block_add(if_y, r1);
        arena.block_add(if_x, if_y);
        let r2 = return_op(&mut arena);
        arena.block_add(if_x, r2);

        let cz = cb0_bool_cond(&mut arena, 2);
        let elseif_z = arena.alloc_block(AstBlockType::ElseIf, Some(cz));
        let st2 = store_ssbo_marker(&mut arena, 0, 2);
        let r3 = return_op(&mut arena);
        arena.block_add(elseif_z, st2);
        arena.block_add(elseif_z, r3);

        let else_blk = arena.alloc_block(AstBlockType::Else, None);
        let st3 = store_ssbo_marker(&mut arena, 0, 3);
        arena.block_add(else_blk, st3);

        arena.block_add(main_block, if_x);
        arena.block_add(main_block, elseif_z);
        arena.block_add(main_block, else_blk);

        let st_after = store_ssbo_marker(&mut arena, 2, 50);
        arena.block_add(main_block, st_after);

        let mut info = StructuredProgramInfo::new();
        info.functions.push(StructuredFunction::new(
            main_block,
            "main".to_owned(),
            AggregateType::VOID,
            vec![],
            vec![],
        ));
        let props = make_props_with_cb0_and_sb0();
        let module = compile_stage(ShaderStage::Geometry, &mut info, &arena, &props);
        let main_fn = &module.functions[0];

        assert_eq!(count_op_in_func(main_fn, Op::Return), 1);
        assert_eq!(count_op_in_func(main_fn, Op::Unreachable), 0);

        // x=1, y=1 -> Store(0, 1), EmitVertex, returns (skips Store(2, 50)).
        assert_eq!(
            run_main(&module, [1, 1, 0, 0]),
            vec![Event::Store(0, 1), Event::EmitVertex]
        );
        // x=1, y=0 -> hits `r2` inside `if_x`, MUST skip Store(2, 50)!
        assert_eq!(run_main(&module, [1, 0, 0, 0]), vec![]);
        // x=0, z=1 -> hits ElseIf: Store(0, 2), returns (skips Store(2, 50)).
        assert_eq!(run_main(&module, [0, 0, 1, 0]), vec![Event::Store(0, 2)]);
        // x=0, z=0 -> hits Else: Store(0, 3), falls through to Store(2, 50)!
        assert_eq!(
            run_main(&module, [0, 0, 0, 0]),
            vec![Event::Store(0, 3), Event::Store(2, 50)]
        );
    }

    #[test]
    fn gs_helper_function_and_non_gs_stages_stay_untouched() {
        // 1) Geometry shader with multi-return `main` AND multi-return helper:
        //    `main` is unified to 1 OpReturn; helper keeps its 2 OpReturns.
        let mut arena = AstArena::new();
        let main_block = arena.alloc_block(AstBlockType::Main, None);
        let cond_m = cb0_bool_cond(&mut arena, 0);
        let if_m = arena.alloc_block(AstBlockType::If, Some(cond_m));
        let ev = emit_vertex_op(&mut arena);
        let rm = return_op(&mut arena);
        arena.block_add(if_m, ev);
        arena.block_add(if_m, rm);
        arena.block_add(main_block, if_m);

        let helper_block = arena.alloc_block(AstBlockType::Main, None);
        let cond_h = cb0_bool_cond(&mut arena, 1);
        let if_h = arena.alloc_block(AstBlockType::If, Some(cond_h));
        let rh1 = return_op(&mut arena);
        arena.block_add(if_h, rh1);
        arena.block_add(helper_block, if_h);
        let rh2 = return_op(&mut arena);
        arena.block_add(helper_block, rh2);

        let mut info = StructuredProgramInfo::new();
        info.functions.push(StructuredFunction::new(
            main_block,
            "main".to_owned(),
            AggregateType::VOID,
            vec![],
            vec![],
        ));
        info.functions.push(StructuredFunction::new(
            helper_block,
            "helper".to_owned(),
            AggregateType::VOID,
            vec![],
            vec![],
        ));
        let props = make_props_with_cb0_and_sb0();
        let gs_mod = compile_stage(ShaderStage::Geometry, &mut info, &arena, &props);
        assert_eq!(count_op_in_func(&gs_mod.functions[0], Op::Return), 1);
        assert_eq!(count_op_in_func(&gs_mod.functions[1], Op::Return), 2);

        // 2) Compute shader with the same multi-return `main` is untouched (2 OpReturns).
        let mut info_cs = StructuredProgramInfo::new();
        let cs_main = arena.alloc_block(AstBlockType::Main, None);
        let cond_c = cb0_bool_cond(&mut arena, 0);
        let if_c = arena.alloc_block(AstBlockType::If, Some(cond_c));
        let rc1 = return_op(&mut arena);
        arena.block_add(if_c, rc1);
        arena.block_add(cs_main, if_c);
        let rc2 = return_op(&mut arena);
        arena.block_add(cs_main, rc2);
        info_cs.functions.push(StructuredFunction::new(
            cs_main,
            "main".to_owned(),
            AggregateType::VOID,
            vec![],
            vec![],
        ));
        let cs_mod = compile_stage(ShaderStage::Compute, &mut info_cs, &arena, &props);
        assert_eq!(count_op_in_func(&cs_mod.functions[0], Op::Return), 2);
    }

    #[test]
    fn gs_single_trailing_return_takes_zero_overhead_fast_path() {
        let mut arena = AstArena::new();
        let main_block = arena.alloc_block(AstBlockType::Main, None);
        let ev = emit_vertex_op(&mut arena);
        let ep = end_primitive_op(&mut arena);
        let ret = return_op(&mut arena);
        arena.block_add(main_block, ev);
        arena.block_add(main_block, ep);
        arena.block_add(main_block, ret);

        assert!(!super::needs_single_return_lowering(&arena, main_block));

        let mut info = StructuredProgramInfo::new();
        info.io_definitions.insert(IoDefinition::simple(
            StorageKind::Output,
            IoVariable::Position,
        ));
        info.functions.push(StructuredFunction::new(
            main_block,
            "main".to_owned(),
            AggregateType::VOID,
            vec![],
            vec![],
        ));
        let props = ShaderProperties::new();
        let module = compile_stage(ShaderStage::Geometry, &mut info, &arena, &props);
        assert_eq!(count_op_in_func(&module.functions[0], Op::Return), 1);
        assert_eq!(count_function_vars(&module.functions[0]), 0);
    }

    #[test]
    fn gs_loop_early_return_with_only_trailing_return_avoids_flag() {
        // Loop with early return followed ONLY by `return;` needs only `LOOP_BREAK`
        // (zero `early_returned` Function variable!).
        let mut arena = AstArena::new();
        let main_block = arena.alloc_block(AstBlockType::Main, None);
        let cond_lp = cb0_bool_cond(&mut arena, 1);
        let lp = arena.alloc_block(AstBlockType::DoWhile, Some(cond_lp));
        let cond_if = cb0_bool_cond(&mut arena, 0);
        let if_ret = arena.alloc_block(AstBlockType::If, Some(cond_if));
        let ev = emit_vertex_op(&mut arena);
        let r1 = return_op(&mut arena);
        arena.block_add(if_ret, ev);
        arena.block_add(if_ret, r1);
        arena.block_add(lp, if_ret);
        let st = store_ssbo_marker(&mut arena, 0, 7);
        arena.block_add(lp, st);
        arena.block_add(main_block, lp);
        let r2 = return_op(&mut arena);
        arena.block_add(main_block, r2);

        let mut info = StructuredProgramInfo::new();
        info.functions.push(StructuredFunction::new(
            main_block,
            "main".to_owned(),
            AggregateType::VOID,
            vec![],
            vec![],
        ));
        let props = make_props_with_cb0_and_sb0();
        let module = compile_stage(ShaderStage::Geometry, &mut info, &arena, &props);
        let main_fn = &module.functions[0];

        assert_eq!(count_op_in_func(main_fn, Op::Return), 1);
        assert_eq!(count_op_in_func(main_fn, Op::Unreachable), 0);
        assert_eq!(count_function_vars(main_fn), 0);
        assert_eq!(run_main(&module, [1, 1, 0, 0]), vec![Event::EmitVertex]);
        assert_eq!(run_main(&module, [0, 0, 0, 0]), vec![Event::Store(0, 7)]);
    }

    #[test]
    fn gs_sequential_early_returns_and_else_defined_local_preserve_ssa_dominance() {
        //   if (cb0.x != 0) { sb0[0] = 1; EmitVertex(); return; }
        //   else { x = cb0.y; }
        //   if (cb0.z != 0) { sb0[0] = 2; EmitVertex(); return; }
        //   sb0[1] = x; EmitVertex(); EndPrimitive();
        let mut arena = AstArena::new();
        let main_block = arena.alloc_block(AstBlockType::Main, None);
        let mut func = StructuredFunction::new(
            main_block,
            "main".to_owned(),
            AggregateType::VOID,
            vec![],
            vec![],
        );

        let x_local = arena.alloc_local(AggregateType::U32);
        func.locals.insert(x_local);

        let cx = cb0_bool_cond(&mut arena, 0);
        let if1 = arena.alloc_block(AstBlockType::If, Some(cx));
        let st1 = store_ssbo_marker(&mut arena, 0, 1);
        let ev1 = emit_vertex_op(&mut arena);
        let r1 = return_op(&mut arena);
        arena.block_add(if1, st1);
        arena.block_add(if1, ev1);
        arena.block_add(if1, r1);

        let else1 = arena.alloc_block(AstBlockType::Else, None);
        let b0 = alloc_const(&mut arena, 0);
        let f0 = alloc_const(&mut arena, 0);
        let cy = alloc_const(&mut arena, 1);
        let ld_y = alloc_op(
            &mut arena,
            Instruction::LOAD,
            StorageKind::ConstantBuffer,
            vec![b0, f0, cy],
        );
        let asg_x = arena.alloc_assignment(x_local, ld_y);
        arena.block_add(else1, asg_x);
        arena.block_add(main_block, if1);
        arena.block_add(main_block, else1);

        let cz = cb0_bool_cond(&mut arena, 2);
        let if2 = arena.alloc_block(AstBlockType::If, Some(cz));
        let st2 = store_ssbo_marker(&mut arena, 0, 2);
        let ev2 = emit_vertex_op(&mut arena);
        let r2 = return_op(&mut arena);
        arena.block_add(if2, st2);
        arena.block_add(if2, ev2);
        arena.block_add(if2, r2);
        arena.block_add(main_block, if2);

        let sb = alloc_const(&mut arena, 0);
        let sf = alloc_const(&mut arena, 0);
        let s1 = alloc_const(&mut arena, 1);
        let st_x = alloc_op(
            &mut arena,
            Instruction::STORE,
            StorageKind::StorageBuffer,
            vec![sb, sf, s1, x_local],
        );
        let ev3 = emit_vertex_op(&mut arena);
        let ep3 = end_primitive_op(&mut arena);
        arena.block_add(main_block, st_x);
        arena.block_add(main_block, ev3);
        arena.block_add(main_block, ep3);

        let mut info = StructuredProgramInfo::new();
        info.functions.push(func);
        let props = make_props_with_cb0_and_sb0();
        let module = compile_stage(ShaderStage::Geometry, &mut info, &arena, &props);
        let main_fn = &module.functions[0];

        assert_eq!(count_op_in_func(main_fn, Op::Return), 1);
        assert_eq!(count_op_in_func(main_fn, Op::Unreachable), 0);
        assert_eq!(count_op_in_func(main_fn, Op::EmitVertex), 3);
        assert_eq!(count_op_in_func(main_fn, Op::EndPrimitive), 1);

        assert_eq!(
            run_main(&module, [1, 42, 1, 0]),
            vec![Event::Store(0, 1), Event::EmitVertex]
        );
        assert_eq!(
            run_main(&module, [0, 42, 1, 0]),
            vec![Event::Store(0, 2), Event::EmitVertex]
        );
        assert_eq!(
            run_main(&module, [0, 42, 0, 0]),
            vec![Event::Store(1, 42), Event::EmitVertex, Event::EndPrimitive]
        );
    }

    #[test]
    fn gs_loop_inside_if_with_early_return_and_nested_exhaustive_return_dead_tail() {
        // Case 1: Loop inside `if (cb0.x)` followed by `sb0[1] = 11` inside `if`
        //         and `sb0[2] = 22` after `if`.
        let mut arena = AstArena::new();
        let main_block = arena.alloc_block(AstBlockType::Main, None);
        let cx = cb0_bool_cond(&mut arena, 0);
        let if_outer = arena.alloc_block(AstBlockType::If, Some(cx));
        let cond_zero = alloc_const(&mut arena, 0);
        arena.operand_mut(cond_zero).var_type = AggregateType::BOOL;
        let lp = arena.alloc_block(AstBlockType::DoWhile, Some(cond_zero));
        let cy = cb0_bool_cond(&mut arena, 1);
        let if_ret = arena.alloc_block(AstBlockType::If, Some(cy));
        let ev = emit_vertex_op(&mut arena);
        let r1 = return_op(&mut arena);
        arena.block_add(if_ret, ev);
        arena.block_add(if_ret, r1);
        arena.block_add(lp, if_ret);
        arena.block_add(if_outer, lp);
        let st_in_if = store_ssbo_marker(&mut arena, 1, 11);
        arena.block_add(if_outer, st_in_if);
        arena.block_add(main_block, if_outer);
        let st_after = store_ssbo_marker(&mut arena, 2, 22);
        arena.block_add(main_block, st_after);

        let mut info = StructuredProgramInfo::new();
        info.functions.push(StructuredFunction::new(
            main_block,
            "main".to_owned(),
            AggregateType::VOID,
            vec![],
            vec![],
        ));
        let props = make_props_with_cb0_and_sb0();
        let module = compile_stage(ShaderStage::Geometry, &mut info, &arena, &props);
        assert_eq!(count_op_in_func(&module.functions[0], Op::Return), 1);
        assert_eq!(count_op_in_func(&module.functions[0], Op::Unreachable), 0);

        assert_eq!(run_main(&module, [1, 1, 0, 0]), vec![Event::EmitVertex]);
        assert_eq!(
            run_main(&module, [1, 0, 0, 0]),
            vec![Event::Store(1, 11), Event::Store(2, 22)]
        );
        assert_eq!(run_main(&module, [0, 1, 0, 0]), vec![Event::Store(2, 22)]);

        // Case 2: Exhaustive nested return followed by dead store:
        //   if (cb0.x) { if (cb0.y) { EmitVertex(); return; } return; }
        //   else { return; }
        //   sb0[3] = 999; // dead!
        let mut arena2 = AstArena::new();
        let main2 = arena2.alloc_block(AstBlockType::Main, None);
        let cx2 = cb0_bool_cond(&mut arena2, 0);
        let if_x = arena2.alloc_block(AstBlockType::If, Some(cx2));
        let cy2 = cb0_bool_cond(&mut arena2, 1);
        let if_y = arena2.alloc_block(AstBlockType::If, Some(cy2));
        let ev2 = emit_vertex_op(&mut arena2);
        let r_y = return_op(&mut arena2);
        arena2.block_add(if_y, ev2);
        arena2.block_add(if_y, r_y);
        arena2.block_add(if_x, if_y);
        let r_x = return_op(&mut arena2);
        arena2.block_add(if_x, r_x);
        let else_x = arena2.alloc_block(AstBlockType::Else, None);
        let r_e = return_op(&mut arena2);
        arena2.block_add(else_x, r_e);
        arena2.block_add(main2, if_x);
        arena2.block_add(main2, else_x);
        let dead = store_ssbo_marker(&mut arena2, 3, 999);
        arena2.block_add(main2, dead);

        let mut info2 = StructuredProgramInfo::new();
        info2.functions.push(StructuredFunction::new(
            main2,
            "main".to_owned(),
            AggregateType::VOID,
            vec![],
            vec![],
        ));
        let module2 = compile_stage(ShaderStage::Geometry, &mut info2, &arena2, &props);
        assert_eq!(count_op_in_func(&module2.functions[0], Op::Return), 1);
        assert_eq!(count_op_in_func(&module2.functions[0], Op::Unreachable), 0);
        assert_eq!(count_function_vars(&module2.functions[0]), 0);
        assert_eq!(run_main(&module2, [1, 1, 0, 0]), vec![Event::EmitVertex]);
        assert_eq!(run_main(&module2, [1, 0, 0, 0]), vec![]);
        assert_eq!(run_main(&module2, [0, 0, 0, 0]), vec![]);
    }

    #[test]
    fn gs_unconditional_return_in_loop_body_with_trailing_work_emits_single_return() {
        //   do { EmitVertex(); return; } while (cb0.x != 0);
        //   sb0[0] = 55;
        let mut arena = AstArena::new();
        let main_block = arena.alloc_block(AstBlockType::Main, None);
        let cond = cb0_bool_cond(&mut arena, 0);
        let lp = arena.alloc_block(AstBlockType::DoWhile, Some(cond));
        let ev = emit_vertex_op(&mut arena);
        let r1 = return_op(&mut arena);
        arena.block_add(lp, ev);
        arena.block_add(lp, r1);
        arena.block_add(main_block, lp);
        let st = store_ssbo_marker(&mut arena, 0, 55);
        arena.block_add(main_block, st);

        let mut info = StructuredProgramInfo::new();
        info.functions.push(StructuredFunction::new(
            main_block,
            "main".to_owned(),
            AggregateType::VOID,
            vec![],
            vec![],
        ));
        let props = make_props_with_cb0_and_sb0();
        let module = compile_stage(ShaderStage::Geometry, &mut info, &arena, &props);
        let main_fn = &module.functions[0];

        assert_eq!(count_op_in_func(main_fn, Op::Return), 1);
        assert_eq!(count_op_in_func(main_fn, Op::Unreachable), 0);
        assert_eq!(count_op_in_func(main_fn, Op::EmitVertex), 1);
        assert_eq!(run_main(&module, [1, 0, 0, 0]), vec![Event::EmitVertex]);
        assert_eq!(run_main(&module, [0, 0, 0, 0]), vec![Event::EmitVertex]);
    }

    #[test]
    fn gs_full_ir_to_spirv_pipeline_unifies_multi_return_entry_point() {
        use std::sync::Arc;

        use crate::gpu_accessor::NullGpuAccessor;
        use crate::ir::IrFunction;
        use crate::structured_ir::structured_program::make_structured_program;
        use crate::translation::control_flow_graph::ControlFlowGraph;
        use crate::translation::emitter_context::{
            EmitterContext, cbuf, const_f, const_val, label,
        };
        use crate::translation::resource_manager::ResourceManager;
        use crate::translation::target::TargetLanguage;

        // Build a Geometry Shader IR with early emit+return branch and trailing return:
        //   if (cb0[0] == 0) goto L_exit;
        //   gl_Position.x = 1.0;
        //   EmitVertex();
        //   EndPrimitive();
        //   return;
        // L_exit:
        //   return;
        let defs = geometry_defs();
        let attr_usage = AttributeUsage::new();
        let mut rm = ResourceManager::new(ShaderStage::Geometry, Arc::new(NullGpuAccessor), None);
        let mut ctx = EmitterContext::new();
        ctx.definitions = defs.clone();
        ctx.attribute_usage = attr_usage.clone();
        ctx.set_gpu_accessor(Arc::new(NullGpuAccessor));
        ctx.set_resource_manager(rm);

        let l_exit = label();
        let c_val = ctx.i_compare_equal(cbuf(0, 0), const_val(0));
        ctx.branch_if_true(l_exit, c_val);
        ctx.store_io(
            StorageKind::Output,
            IoVariable::Position as i32,
            Some(const_val(0)),
            const_f(1.0),
        );
        ctx.emit_vertex();
        ctx.end_primitive();
        ctx.return_void();
        ctx.mark_label(l_exit);
        ctx.return_void();

        rm = ctx.take_resource_manager().expect("rm");
        let cfg = ControlFlowGraph::create(ctx.get_operations());
        let mut funcs = vec![IrFunction::new(cfg.blocks, "main".to_owned(), false, 0, 0)];

        let (mut info, arena) = make_structured_program(
            &mut funcs,
            &attr_usage,
            defs.clone(),
            &mut rm,
            TargetLanguage::Spirv,
            false,
        );
        let host = HostCapabilities::default();
        let params = CodeGenParameters {
            attribute_usage: &attr_usage,
            definitions: &defs,
            properties: &rm.properties,
            host_capabilities: &host,
            target_api: TargetApi::Vulkan,
        };
        let bytes = generate(&mut info, &arena, &params);
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
            .collect();
        let module = dr::load_words(&words).expect("valid SPIR-V");
        validate_structured_spirv(&module);

        let main_fn = &module.functions[0];
        assert_eq!(count_op_in_func(main_fn, Op::Return), 1);
        assert_eq!(count_op_in_func(main_fn, Op::Unreachable), 0);
        assert_eq!(count_op_in_func(main_fn, Op::EmitVertex), 1);
        assert_eq!(count_op_in_func(main_fn, Op::EndPrimitive), 1);
        // The single OpReturn must be the final instruction of the final block.
        let last_inst = main_fn
            .blocks
            .last()
            .and_then(|b| b.instructions.last())
            .expect("final terminator");
        assert_eq!(last_inst.class.opcode, Op::Return);
    }
}
