// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Context for building the structured IR from the SSA IR.
//!
//! Wraps all mutable state required while converting a sequence of
//! [`BasicBlock`]s into the AST representation used by codegen.

#![allow(
    clippy::missing_panics_doc,
    clippy::missing_const_for_fn,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap
)]

use std::collections::{HashMap, HashSet};

use crate::ir::{
    BasicBlock, Instruction, IoVariable, Operand, OperandType, Operation, StorageKind, ir_consts,
};
use crate::structured_ir::definitions::IoDefinition;
use crate::structured_ir::{
    AstArena, AstBlockType, GotoStatement, NodeId, StructuredFunction, StructuredProgramInfo,
};
use crate::translation::aggregate_type::AggregateType;
use crate::translation::attribute_usage::AttributeUsage;
use crate::translation::resource_manager::ResourceManager;
use crate::translation::shader_definitions::ShaderDefinitions;

// ---------------------------------------------------------------------------
// StructuredProgramContext
// ---------------------------------------------------------------------------

/// All state needed while structuring a single shader program.
///
/// Mirrors the C# `StructuredProgramContext` class.  The context owns the
/// [`AstArena`] so that all AST [`NodeId`]s produced here remain valid for
/// the lifetime of the context.
pub struct StructuredProgramContext<'rm> {
    /// Arena owning every AST node created during structuring.
    pub arena: AstArena,

    /// Block indices that are do-while loop tails; suppresses goto emission.
    loop_tails: HashSet<usize>,

    /// Saved (block, `curr_end`, `loop_end`) contexts for nested scopes.
    block_stack: Vec<(NodeId, i32, i32)>,

    /// Maps IR local-variable operands to their unique AST operand node.
    locals_map: HashMap<Operand, NodeId>,

    /// Pre-allocated goto-condition assignments, keyed by target block index.
    goto_temp_asgs: HashMap<i32, NodeId>,

    /// Gotos accumulated while processing the current function.
    gotos: Vec<GotoStatement>,

    /// Current block receiving `add_node` calls.
    curr_block: NodeId,

    /// Block index at which the current scope ends.
    curr_end_index: i32,

    /// Block index at which the enclosing loop ends.
    loop_end_index: i32,

    /// Function currently being structured.
    pub current_function: Option<StructuredFunction>,

    /// Accumulated program-level information (functions, I/O defs, helper masks).
    pub info: StructuredProgramInfo,

    /// Shader definitions (stage, feature flags, etc.).
    pub definitions: ShaderDefinitions,

    /// Whether to emit debug nodes.
    pub debug_mode: bool,

    /// Resource manager (binding allocation and usage tracking).
    pub resource_manager: &'rm mut ResourceManager,
}

impl<'rm> StructuredProgramContext<'rm> {
    // -- construction -------------------------------------------------------

    /// Creates a new context.
    ///
    /// If `definitions.gp_passthrough` is set the geometry-passthrough
    /// I/O definitions are pre-populated from `attribute_usage`.
    pub fn new(
        attribute_usage: &AttributeUsage,
        definitions: ShaderDefinitions,
        resource_manager: &'rm mut ResourceManager,
        debug_mode: bool,
    ) -> Self {
        let mut info = StructuredProgramInfo::new();

        if definitions.gp_passthrough {
            let mut passthrough = attribute_usage.passthrough_attributes;
            while passthrough != 0 {
                let index = passthrough.trailing_zeros() as i32;
                info.io_definitions.insert(IoDefinition::new(
                    StorageKind::Input,
                    IoVariable::UserDefined,
                    index,
                    0,
                ));
                passthrough &= !(1 << index);
            }
            info.io_definitions.insert(IoDefinition::simple(
                StorageKind::Input,
                IoVariable::Position,
            ));
            info.io_definitions.insert(IoDefinition::simple(
                StorageKind::Input,
                IoVariable::PointSize,
            ));
            info.io_definitions.insert(IoDefinition::simple(
                StorageKind::Input,
                IoVariable::ClipDistance,
            ));
        }

        Self {
            arena: AstArena::new(),
            loop_tails: HashSet::new(),
            block_stack: Vec::new(),
            locals_map: HashMap::new(),
            goto_temp_asgs: HashMap::new(),
            gotos: Vec::new(),
            curr_block: NodeId::INVALID,
            curr_end_index: 0,
            loop_end_index: 0,
            current_function: None,
            info,
            definitions,
            debug_mode,
            resource_manager,
        }
    }

    // -- function scope -----------------------------------------------------

    /// Begins a new function, resetting all per-function state.
    pub fn enter_function(
        &mut self,
        blocks_count: usize,
        name: String,
        return_type: AggregateType,
        in_arguments: Vec<AggregateType>,
        out_arguments: Vec<AggregateType>,
    ) {
        self.loop_tails = HashSet::new();
        self.block_stack = Vec::new();
        self.locals_map = HashMap::new();
        self.goto_temp_asgs = HashMap::new();
        self.gotos = Vec::new();

        let main_block = self.arena.alloc_block(AstBlockType::Main, None);
        self.curr_block = main_block;
        self.curr_end_index = blocks_count as i32;
        self.loop_end_index = blocks_count as i32;

        self.current_function = Some(StructuredFunction::new(
            main_block,
            name,
            return_type,
            in_arguments,
            out_arguments,
        ));
    }

    /// Finalises the current function and appends it to `info.functions`.
    pub fn leave_function(&mut self) {
        if let Some(func) = self.current_function.take() {
            self.info.functions.push(func);
        }
    }

    // -- block scope --------------------------------------------------------

    /// Called when entering basic block `block`.
    ///
    /// Pops scope frames whose end index matches the block, resets any
    /// pending goto-condition variable, and checks for do-while loops.
    pub fn enter_block(&mut self, block: &BasicBlock, blocks: &[BasicBlock]) {
        while self.curr_end_index == block.index as i32 {
            let (b, e, l) = self.block_stack.pop().expect("block stack not empty");
            self.curr_block = b;
            self.curr_end_index = e;
            self.loop_end_index = l;
        }

        if let Some(goto_temp_asg) = self.goto_temp_asgs.get(&(block.index as i32)).copied() {
            self.add_goto_temp_reset(block, goto_temp_asg);
        }

        self.look_for_do_while_statements(block, blocks);
    }

    /// Called when leaving `block` with its final branch operation.
    ///
    /// Checks whether an `if` block can be opened, or emits a goto instead.
    pub fn leave_block(
        &mut self,
        block: &BasicBlock,
        branch_op: &Operation,
        blocks: &[BasicBlock],
    ) {
        self.look_for_if_statements(block, branch_op, blocks);
    }

    // -- node insertion -----------------------------------------------------

    /// Appends `node` to the current AST block.
    pub fn add_node(&mut self, node: NodeId) {
        self.arena.block_add(self.curr_block, node);
    }

    // -- goto management ----------------------------------------------------

    /// Returns and removes the accumulated goto statements.
    pub fn take_gotos(&mut self) -> Vec<GotoStatement> {
        std::mem::take(&mut self.gotos)
    }

    // -- operand helpers ----------------------------------------------------

    /// Allocates a fresh local operand of `var_type` and registers it with
    /// the current function's locals set.
    pub fn new_temp(&mut self, var_type: AggregateType) -> NodeId {
        let node = self.arena.alloc_local(var_type);
        if let Some(func) = &mut self.current_function {
            func.locals.insert(node);
        }
        node
    }

    /// Converts an IR operand to an AST node, expanding constant-buffer
    /// references into explicit `Load(ConstantBuffer, ...)` operations.
    pub fn get_operand_or_cb_load(&mut self, operand: Operand) -> NodeId {
        if operand.op_type == OperandType::ConstantBuffer {
            let cbuf_slot = operand.cbuf_slot();
            let cbuf_offset = operand.cbuf_offset();
            let binding = self.resource_manager.get_constant_buffer_binding(cbuf_slot);
            let vec_index = cbuf_offset >> 2;
            let elem_index = cbuf_offset & 3;
            self.resource_manager
                .set_used_constant_buffer_binding(binding);

            let s0 = self.arena.alloc_operand(OperandType::Constant, binding);
            let s1 = self.arena.alloc_operand(OperandType::Constant, 0);
            let s2 = self.arena.alloc_operand(OperandType::Constant, vec_index);
            let s3 = self.arena.alloc_operand(OperandType::Constant, elem_index);
            self.arena.alloc_operation(
                Instruction::LOAD,
                StorageKind::ConstantBuffer,
                false,
                0,
                vec![s0, s1, s2, s3],
                4,
            )
        } else {
            self.get_operand(operand)
        }
    }

    /// Converts an IR local-variable operand to the canonical AST operand
    /// node (shared across all uses), or allocates a fresh node for other
    /// operand types.
    pub fn get_operand(&mut self, operand: Operand) -> NodeId {
        if operand.op_type != OperandType::LocalVariable {
            return self.arena.alloc_operand(operand.op_type, operand.value);
        }

        if let Some(&existing) = self.locals_map.get(&operand) {
            return existing;
        }

        let node = self
            .arena
            .alloc_operand(OperandType::LocalVariable, operand.value);
        self.locals_map.insert(operand, node);
        if let Some(func) = &mut self.current_function {
            func.locals.insert(node);
        }
        node
    }

    // -- private helpers ----------------------------------------------------

    fn look_for_do_while_statements(&mut self, block: &BasicBlock, blocks: &[BasicBlock]) {
        let mut done = false;

        // Sort predecessor indices descending by block index.
        let mut preds = block.predecessors.clone();
        preds.sort_unstable_by(|a, b| b.cmp(a));

        for pred_idx in preds {
            if pred_idx < block.index {
                break;
            }

            let pred_index_i32 = pred_idx as i32;

            if pred_index_i32 < self.curr_end_index && !done {
                // Create a do-while loop scope.
                let pred_block = &blocks[pred_idx];
                let branch_op = pred_block
                    .operations
                    .last()
                    .and_then(|n| n.as_operation())
                    .expect("do-while loop tail block must end in a branch operation");
                self.new_block(AstBlockType::DoWhile, branch_op, pred_index_i32 + 1);
                self.loop_tails.insert(pred_idx);
                done = true;
            } else {
                // Can't form a do-while here: emit a goto-temp reset.
                let block_index_i32 = block.index as i32;
                let goto_temp_asg = self.get_goto_temp_asg(block_index_i32);
                self.add_goto_temp_reset(block, goto_temp_asg);
                break;
            }
        }
    }

    /// Checks for if-block scope and goto emission.
    fn look_for_if_statements(
        &mut self,
        block: &BasicBlock,
        branch_op: &Operation,
        blocks: &[BasicBlock],
    ) {
        let Some(branch_idx) = block.branch() else {
            return;
        };
        let _ = blocks; // block.branch() is already the index; blocks not needed here
        let branch_index = branch_idx as i32;

        let in_range = branch_index < self.curr_end_index
            || (branch_index == self.curr_end_index && branch_index < self.loop_end_index);
        let is_loop = branch_index <= block.index as i32;

        if in_range && !is_loop {
            self.new_block(AstBlockType::If, branch_op, branch_index);
        } else if !self.loop_tails.contains(&block.index) {
            let goto_temp_asg = self.get_goto_temp_asg(branch_index);
            let cond = self.get_branch_cond(AstBlockType::DoWhile, branch_op);
            let dest = self.arena.assignment_destination(goto_temp_asg);
            let new_asg = self.arena.alloc_assignment(dest, cond);
            self.add_node(new_asg);

            // Bare branch node (the goto target placeholder).
            let branch_node =
                self.arena
                    .alloc_operation(branch_op.inst, StorageKind::None, false, 0, vec![], 0);
            self.add_node(branch_node);

            let goto_stmt = GotoStatement::new(branch_node, goto_temp_asg, is_loop);
            self.gotos.push(goto_stmt);
        }
    }

    fn get_goto_temp_asg(&mut self, index: i32) -> NodeId {
        if let Some(&existing) = self.goto_temp_asgs.get(&index) {
            return existing;
        }

        let goto_temp = self.new_temp(AggregateType::BOOL);
        let false_const = self
            .arena
            .alloc_operand(OperandType::Constant, ir_consts::FALSE);
        let asg = self.arena.alloc_assignment(goto_temp, false_const);
        self.goto_temp_asgs.insert(index, asg);
        asg
    }

    fn add_goto_temp_reset(&mut self, block: &BasicBlock, goto_temp_asg: NodeId) {
        // Already placed in a block -- nothing to do.
        if self.arena.parent(goto_temp_asg).is_some() {
            return;
        }

        self.add_node(goto_temp_asg);

        // For block 0 the reset at the start is redundant (it initialises inline).
        if block.index != 0 {
            let dest = self.arena.assignment_destination(goto_temp_asg);
            let false_const = self
                .arena
                .alloc_operand(OperandType::Constant, ir_consts::FALSE);
            let reset_asg = self.arena.alloc_assignment(dest, false_const);
            let main_block = self
                .current_function
                .as_ref()
                .expect("current function set")
                .main_block;
            self.arena.block_add_first(main_block, reset_asg);
        }
    }

    fn new_block(&mut self, block_type: AstBlockType, branch_op: &Operation, end_index: i32) {
        let cond = self.get_branch_cond(block_type, branch_op);
        self.new_block_with_cond(block_type, cond, end_index);
    }

    fn new_block_with_cond(&mut self, block_type: AstBlockType, cond: NodeId, end_index: i32) {
        let child = self.arena.alloc_block(block_type, Some(cond));
        self.add_node(child);
        self.block_stack
            .push((self.curr_block, self.curr_end_index, self.loop_end_index));
        self.curr_block = child;
        self.curr_end_index = end_index;
        if block_type == AstBlockType::DoWhile {
            self.loop_end_index = end_index;
        }
    }

    fn get_branch_cond(&mut self, block_type: AstBlockType, branch_op: &Operation) -> NodeId {
        if branch_op.inst == Instruction::BRANCH {
            let val = if block_type == AstBlockType::If {
                ir_consts::FALSE
            } else {
                ir_consts::TRUE
            };
            return self.arena.alloc_operand(OperandType::Constant, val);
        }

        let cond = self.get_operand(branch_op.sources[0]);

        let inv_inst = if block_type == AstBlockType::If {
            Instruction::BRANCH_IF_TRUE
        } else {
            Instruction::BRANCH_IF_FALSE
        };

        if branch_op.inst == inv_inst {
            self.arena.alloc_operation(
                Instruction::LOGICAL_NOT,
                StorageKind::None,
                false,
                0,
                vec![cond],
                1,
            )
        } else {
            cond
        }
    }
}
